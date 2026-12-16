/*
 * kernels_avx2.cpp — Isolated x86-64 Pure AVX2 SIMD Kernel Leaf.
 * Uses strictly VEX-encoded AVX2 (vpshufb); 0 GFNI, 0 EVEX, 0 ZMM,
 * 0 PCLMUL, 0 FMA, 0 COMDATs, 0 .init_array.
 */

#include "core/lynx_internal.hpp"

#include <cstring>
#include <immintrin.h>

namespace lynx_internal {

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define LYNX_AVX2_FORCEINLINE __attribute__((always_inline)) inline
#else
#define LYNX_AVX2_FORCEINLINE inline
#endif

inline uint8_t avx2_gf8_scalar_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        kGf8Tables.lo[c][x & 0x0Fu] ^ kGf8Tables.hi[c][x >> 4u]);
}

inline uint16_t avx2_gf16_mul_u16(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((a >> 8u) & 0xFFu);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((b >> 8u) & 0xFFu);
    const uint8_t p0 = avx2_gf8_scalar_byte(a0, b0);
    const uint8_t p1 = avx2_gf8_scalar_byte(a1, b1);
    const uint8_t pm = avx2_gf8_scalar_byte(
        static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    const uint8_t lo = static_cast<uint8_t>(p0 ^ kGf8Tables.x20[p1]);
    const uint8_t hi = static_cast<uint8_t>(pm ^ p0);
    return static_cast<uint16_t>(
        static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8u));
}

inline uint16_t avx2_gf16_x2000(uint16_t a) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((a >> 8u) & 0xFFu);
    const uint8_t lo = kGf8Tables.x20[kGf8Tables.x20[a1]];
    const uint8_t hi = kGf8Tables.x20[static_cast<uint8_t>(a0 ^ a1)];
    return static_cast<uint16_t>(
        static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8u));
}

inline uint16_t avx2_load_u16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

inline void avx2_store_u16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

inline __m256i avx2_load_lo256(uint8_t c) noexcept {
    const __m128i t = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.lo[c]));
    return _mm256_broadcastsi128_si256(t);
}

inline __m256i avx2_load_hi256(uint8_t c) noexcept {
    const __m128i t = _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.hi[c]));
    return _mm256_broadcastsi128_si256(t);
}

inline __m128i avx2_load_lo128(uint8_t c) noexcept {
    return _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.lo[c]));
}

inline __m128i avx2_load_hi128(uint8_t c) noexcept {
    return _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.hi[c]));
}

inline __m256i avx2_gf8_mul_vec256(
    __m256i x,
    __m256i lo_tbl,
    __m256i hi_tbl,
    __m256i mask_0f) noexcept {
    const __m256i lo = _mm256_and_si256(x, mask_0f);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);
    return _mm256_xor_si256(_mm256_shuffle_epi8(lo_tbl, lo), _mm256_shuffle_epi8(hi_tbl, hi));
}

inline __m256i avx2_gf8_mul_nib256(__m256i xl, __m256i xh, __m256i lo_tbl, __m256i hi_tbl) noexcept {
    return _mm256_xor_si256(_mm256_shuffle_epi8(lo_tbl, xl), _mm256_shuffle_epi8(hi_tbl, xh));
}

inline __m128i avx2_gf8_mul_vec128(
    __m128i x,
    __m128i lo_tbl,
    __m128i hi_tbl,
    __m128i mask_0f) noexcept {
    const __m128i lo = _mm_and_si128(x, mask_0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(x, 4), mask_0f);
    return _mm_xor_si128(_mm_shuffle_epi8(lo_tbl, lo), _mm_shuffle_epi8(hi_tbl, hi));
}

inline __m128i avx2_gf8_mul_nib128(__m128i xl, __m128i xh, __m128i lo_tbl, __m128i hi_tbl) noexcept {
    return _mm_xor_si128(_mm_shuffle_epi8(lo_tbl, xl), _mm_shuffle_epi8(hi_tbl, xh));
}

inline __m256i avx2_deint_mask256() noexcept {
    return _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
}

inline __m128i avx2_deint_mask128() noexcept {
    return _mm_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
}

inline __m256i avx2_deint4_mask256() noexcept {
    return _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
}

constexpr std::size_t kAvx2StripBytes      = 4096u;
constexpr std::size_t kAvx2XorStripBytes   = 4096u;
constexpr std::size_t kAvx2Gf16Strip       = 4096u;
constexpr std::size_t kAvx2Gf16AccStride   = 2080u; /* 65*32B -> 0 4K aliasing */
constexpr std::size_t kAvx2Gf16R1Strip     = 8192u;
constexpr std::size_t kAvx2Gf16R1Stride    = 4128u; /* 129*32B -> 0 4K aliasing */
constexpr std::size_t kAvx2Gf32LaneStrip   = 1024u;
constexpr std::size_t kAvx2Gf32LanePad     = 1056u; /* 33*32B -> 0 4K aliasing */

inline void avx2_gf16_tail(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        k0,
    uint8_t        k1b,
    uint8_t        k01,
    std::size_t    start,
    std::size_t    end,
    bool           add_to_dst) noexcept {
    std::size_t i = start;
    if (i + 32u <= end) {
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        const __m128i deint   = avx2_deint_mask128();
        const __m128i lo0  = avx2_load_lo128(k0);  const __m128i hi0  = avx2_load_hi128(k0);
        const __m128i lo1b = avx2_load_lo128(k1b); const __m128i hi1b = avx2_load_hi128(k1b);
        const __m128i lo01 = avx2_load_lo128(k01); const __m128i hi01 = avx2_load_hi128(k01);
        for (; i + 32u <= end; i += 32u) {
            const __m128i a0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)), deint);
            const __m128i a1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16u)), deint);
            const __m128i x0 = _mm_unpacklo_epi64(a0, a1);
            const __m128i x1 = _mm_unpackhi_epi64(a0, a1);
            const __m128i t0 = avx2_gf8_mul_vec128(x0, lo0, hi0, mask_0f);
            const __m128i t1 = avx2_gf8_mul_vec128(x1, lo1b, hi1b, mask_0f);
            const __m128i t2 = avx2_gf8_mul_vec128(_mm_xor_si128(x0, x1), lo01, hi01, mask_0f);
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
        }
    }
    if (i + 16u <= end) {
        const __m128i mask_0f = _mm_set1_epi8(0x0F);
        const __m128i deint   = avx2_deint_mask128();
        const __m128i a  = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)), deint);
        const __m128i x0 = a;
        const __m128i x1 = _mm_srli_si128(a, 8);
        const __m128i t0 = avx2_gf8_mul_vec128(x0, avx2_load_lo128(k0), avx2_load_hi128(k0), mask_0f);
        const __m128i t1 = avx2_gf8_mul_vec128(x1, avx2_load_lo128(k1b), avx2_load_hi128(k1b), mask_0f);
        const __m128i t2 = avx2_gf8_mul_vec128(_mm_xor_si128(x0, x1), avx2_load_lo128(k01), avx2_load_hi128(k01), mask_0f);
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
        const uint8_t t0 = avx2_gf8_scalar_byte(k0, x0);
        const uint8_t t1 = avx2_gf8_scalar_byte(k1b, x1);
        const uint8_t t2 = avx2_gf8_scalar_byte(k01, static_cast<uint8_t>(x0 ^ x1));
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

/* Compile-time specialized N-way XOR (CNT in 2..8, 2x32B unrolled, 0 spills). */
template <std::size_t CNT, bool Acc>
LYNX_AVX2_FORCEINLINE void avx2_xor_step32(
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
    __m256i v = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + idx)),
                                 _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + idx)));
    if constexpr (CNT >= 4u) {
        v = _mm256_xor_si256(v, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + idx)),
                                                 _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + idx))));
    } else if constexpr (CNT == 3u) {
        v = _mm256_xor_si256(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + idx)));
    }
    if constexpr (CNT >= 6u) {
        v = _mm256_xor_si256(v, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s4 + idx)),
                                                 _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s5 + idx))));
    } else if constexpr (CNT == 5u) {
        v = _mm256_xor_si256(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s4 + idx)));
    }
    if constexpr (CNT == 8u) {
        v = _mm256_xor_si256(v, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s6 + idx)),
                                                 _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s7 + idx))));
    } else if constexpr (CNT == 7u) {
        v = _mm256_xor_si256(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s6 + idx)));
    }
    if constexpr (Acc) {
        v = _mm256_xor_si256(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + idx)));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + idx), v);
}

template <std::size_t CNT, bool Acc>
LYNX_NOINLINE void avx2_xor_nway_impl(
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

    std::size_t i = 0u;
    for (; i + 64u <= len; i += 64u) {
        avx2_xor_step32<CNT, Acc>(dst, s0, s1, s2, s3, s4, s5, s6, s7, i);
        avx2_xor_step32<CNT, Acc>(dst, s0, s1, s2, s3, s4, s5, s6, s7, i + 32u);
    }
    if (i + 32u <= len) {
        avx2_xor_step32<CNT, Acc>(dst, s0, s1, s2, s3, s4, s5, s6, s7, i);
        i += 32u;
    }
    if (i + 16u <= len) {
        __m128i v = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s0 + i)),
                                  _mm_loadu_si128(reinterpret_cast<const __m128i*>(s1 + i)));
        if constexpr (CNT > 2u) v = _mm_xor_si128(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(s2 + i)));
        if constexpr (CNT > 3u) v = _mm_xor_si128(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(s3 + i)));
        if constexpr (CNT > 4u) v = _mm_xor_si128(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(s4 + i)));
        if constexpr (CNT > 5u) v = _mm_xor_si128(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(s5 + i)));
        if constexpr (CNT > 6u) v = _mm_xor_si128(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(s6 + i)));
        if constexpr (CNT > 7u) v = _mm_xor_si128(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(s7 + i)));
        if constexpr (Acc) v = _mm_xor_si128(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), v);
        i += 16u;
    }
    for (; i < len; ++i) {
        uint8_t v = static_cast<uint8_t>(s0[i] ^ s1[i]);
        if constexpr (CNT > 2u) v = static_cast<uint8_t>(v ^ s2[i]);
        if constexpr (CNT > 3u) v = static_cast<uint8_t>(v ^ s3[i]);
        if constexpr (CNT > 4u) v = static_cast<uint8_t>(v ^ s4[i]);
        if constexpr (CNT > 5u) v = static_cast<uint8_t>(v ^ s5[i]);
        if constexpr (CNT > 6u) v = static_cast<uint8_t>(v ^ s6[i]);
        if constexpr (CNT > 7u) v = static_cast<uint8_t>(v ^ s7[i]);
        dst[i] = Acc ? static_cast<uint8_t>(dst[i] ^ v) : v;
    }
}

inline void avx2_xor_multi_chunk(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    std::size_t           src_off,
    std::size_t           cnt,
    std::size_t           len,
    bool                  acc) noexcept {
    switch (cnt) {
        case 1u:
            if (acc) xor_avx2(dst, srcs[0] + src_off, len);
            else if (dst != srcs[0] + src_off) std::memmove(dst, srcs[0] + src_off, len);
            return;
        case 2u:
            if (acc) avx2_xor_nway_impl<2u, true>(dst, srcs, src_off, len);
            else     avx2_xor_nway_impl<2u, false>(dst, srcs, src_off, len);
            return;
        case 3u:
            if (acc) avx2_xor_nway_impl<3u, true>(dst, srcs, src_off, len);
            else     avx2_xor_nway_impl<3u, false>(dst, srcs, src_off, len);
            return;
        case 4u:
            if (acc) avx2_xor_nway_impl<4u, true>(dst, srcs, src_off, len);
            else     avx2_xor_nway_impl<4u, false>(dst, srcs, src_off, len);
            return;
        case 5u:
            if (acc) avx2_xor_nway_impl<5u, true>(dst, srcs, src_off, len);
            else     avx2_xor_nway_impl<5u, false>(dst, srcs, src_off, len);
            return;
        case 6u:
            if (acc) avx2_xor_nway_impl<6u, true>(dst, srcs, src_off, len);
            else     avx2_xor_nway_impl<6u, false>(dst, srcs, src_off, len);
            return;
        case 7u:
            if (acc) avx2_xor_nway_impl<7u, true>(dst, srcs, src_off, len);
            else     avx2_xor_nway_impl<7u, false>(dst, srcs, src_off, len);
            return;
        case 8u:
            if (acc) avx2_xor_nway_impl<8u, true>(dst, srcs, src_off, len);
            else     avx2_xor_nway_impl<8u, false>(dst, srcs, src_off, len);
            return;
        default:
            return;
    }
}

LYNX_NOINLINE void avx2_gf8_tile_tail(
    uint8_t* const* outs,
    std::size_t     rb,
    const uint8_t*  src,
    const uint8_t*  cm,
    std::size_t     start,
    std::size_t     len,
    bool            acc) noexcept {
    std::size_t i = start;
    if (i + 16u <= len) {
        const __m128i m128 = _mm_set1_epi8(0x0F);
        const __m128i x  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m128i xl = _mm_and_si128(x, m128);
        const __m128i xh = _mm_and_si128(_mm_srli_epi16(x, 4), m128);
        for (std::size_t r = 0u; r < rb; ++r) {
            __m128i a = avx2_gf8_mul_nib128(xl, xh, avx2_load_lo128(cm[r]), avx2_load_hi128(cm[r]));
            if (acc) a = _mm_xor_si128(a, _mm_loadu_si128(reinterpret_cast<const __m128i*>(outs[r] + i)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(outs[r] + i), a);
        }
        i += 16u;
    }
    for (; i < len; ++i) {
        const uint8_t b = src[i];
        for (std::size_t r = 0u; r < rb; ++r) {
            const uint8_t v = avx2_gf8_scalar_byte(cm[r], b);
            outs[r][i] = acc ? static_cast<uint8_t>(outs[r][i] ^ v) : v;
        }
    }
}

/* Compile-time specialized RB-row x 1-col pure AVX2 tile (RB in {2,3,4}, tail factored out -> 0 YMM spills). */
template <std::size_t RB, bool Acc>
LYNX_NOINLINE void avx2_gf8_tile_rx1_impl(
    uint8_t* const* outs,
    const uint8_t*  src,
    const uint8_t   cm[4],
    std::size_t     len) noexcept {
    const std::size_t vec_end = len & ~std::size_t(31u);
    if (vec_end > 0u) {
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i l0 = avx2_load_lo256(cm[0]); const __m256i h0 = avx2_load_hi256(cm[0]);
        const __m256i l1 = avx2_load_lo256(cm[1]); const __m256i h1 = avx2_load_hi256(cm[1]);
        const __m256i l2 = (RB >= 3u) ? avx2_load_lo256(cm[2]) : l0;
        const __m256i h2 = (RB >= 3u) ? avx2_load_hi256(cm[2]) : h0;
        const __m256i l3 = (RB >= 4u) ? avx2_load_lo256(cm[3]) : l0;
        const __m256i h3 = (RB >= 4u) ? avx2_load_hi256(cm[3]) : h0;
        uint8_t* const o0 = outs[0];
        uint8_t* const o1 = outs[1];
        uint8_t* const o2 = (RB >= 3u) ? outs[2] : o0;
        uint8_t* const o3 = (RB >= 4u) ? outs[3] : o0;

        for (std::size_t i = 0u; i < vec_end; i += 32u) {
            const __m256i x  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i xl = _mm256_and_si256(x, mask_0f);
            const __m256i xh = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask_0f);

            __m256i a0 = avx2_gf8_mul_nib256(xl, xh, l0, h0);
            if constexpr (Acc) a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(o0 + i)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(o0 + i), a0);

            __m256i a1 = avx2_gf8_mul_nib256(xl, xh, l1, h1);
            if constexpr (Acc) a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(o1 + i)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(o1 + i), a1);

            if constexpr (RB >= 3u) {
                __m256i a2 = avx2_gf8_mul_nib256(xl, xh, l2, h2);
                if constexpr (Acc) a2 = _mm256_xor_si256(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(o2 + i)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(o2 + i), a2);
            }
            if constexpr (RB >= 4u) {
                __m256i a3 = avx2_gf8_mul_nib256(xl, xh, l3, h3);
                if constexpr (Acc) a3 = _mm256_xor_si256(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(o3 + i)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(o3 + i), a3);
            }
        }
    }
    if (vec_end < len) {
        avx2_gf8_tile_tail(outs, RB, src, cm, vec_end, len, Acc);
    }
}

inline void avx2_gf8_tile_small(
    uint8_t* const* outs,
    std::size_t     rb,
    const uint8_t*  src,
    const uint8_t   cm[4],
    std::size_t     len,
    bool            acc) noexcept {
    if (rb == 4u) {
        if (acc) avx2_gf8_tile_rx1_impl<4u, true>(outs, src, cm, len);
        else     avx2_gf8_tile_rx1_impl<4u, false>(outs, src, cm, len);
    } else if (rb == 3u) {
        if (acc) avx2_gf8_tile_rx1_impl<3u, true>(outs, src, cm, len);
        else     avx2_gf8_tile_rx1_impl<3u, false>(outs, src, cm, len);
    } else if (rb == 2u) {
        if (acc) avx2_gf8_tile_rx1_impl<2u, true>(outs, src, cm, len);
        else     avx2_gf8_tile_rx1_impl<2u, false>(outs, src, cm, len);
    }
}

/* Factored <32 B tail so 4-way AVX2 lincomb stays <=13 YMMs (0 spills on GCC & Clang). */
LYNX_NOINLINE void avx2_gf8_lincomb_tail(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint8_t*        cf,
    std::size_t           cnt,
    std::size_t           start,
    std::size_t           len,
    bool                  acc) noexcept {
    std::size_t i = start;
    if (i + 16u <= len) {
        const __m128i m128 = _mm_set1_epi8(0x0F);
        __m128i v = avx2_gf8_mul_vec128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[0] + i)),
                                        _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.lo[cf[0]])),
                                        _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.hi[cf[0]])), m128);
        if (acc) v = _mm_xor_si128(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)));
        for (std::size_t k = 1u; k < cnt; ++k) {
            v = _mm_xor_si128(v, avx2_gf8_mul_vec128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[k] + i)),
                                                     _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.lo[cf[k]])),
                                                     _mm_load_si128(reinterpret_cast<const __m128i*>(kGf8Tables.hi[cf[k]])), m128));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), v);
        i += 16u;
    }
    for (; i < len; ++i) {
        uint8_t v = acc ? dst[i] : 0u;
        for (std::size_t k = 0u; k < cnt; ++k) {
            v = static_cast<uint8_t>(v ^ avx2_gf8_scalar_byte(cf[k], srcs[k][i]));
        }
        dst[i] = v;
    }
}

/* Compile-time specialized N-way pure AVX2 GF(2^8) lincomb (CNT in {1,2,3,4}, <= 13 YMMs -> 0 YMM spills). */
template <std::size_t CNT, bool Acc>
LYNX_NOINLINE void avx2_gf8_lincomb_nway_impl(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint8_t*        cf,
    std::size_t           len) noexcept {
    const std::size_t vec_end = len & ~std::size_t(31u);
    if (vec_end > 0u) {
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i l0 = avx2_load_lo256(cf[0]); const __m256i h0 = avx2_load_hi256(cf[0]);
        const __m256i l1 = (CNT > 1u) ? avx2_load_lo256(cf[1]) : l0;
        const __m256i h1 = (CNT > 1u) ? avx2_load_hi256(cf[1]) : h0;
        const __m256i l2 = (CNT > 2u) ? avx2_load_lo256(cf[2]) : l0;
        const __m256i h2 = (CNT > 2u) ? avx2_load_hi256(cf[2]) : h0;
        const __m256i l3 = (CNT > 3u) ? avx2_load_lo256(cf[3]) : l0;
        const __m256i h3 = (CNT > 3u) ? avx2_load_hi256(cf[3]) : h0;
        const uint8_t* const s0 = srcs[0];
        const uint8_t* const s1 = (CNT > 1u) ? srcs[1] : s0;
        const uint8_t* const s2 = (CNT > 2u) ? srcs[2] : s0;
        const uint8_t* const s3 = (CNT > 3u) ? srcs[3] : s0;

        for (std::size_t i = 0u; i < vec_end; i += 32u) {
            __m256i v = avx2_gf8_mul_vec256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i)), l0, h0, mask_0f);
            if constexpr (Acc) v = _mm256_xor_si256(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)));
            if constexpr (CNT > 1u) v = _mm256_xor_si256(v, avx2_gf8_mul_vec256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i)), l1, h1, mask_0f));
            if constexpr (CNT > 2u) v = _mm256_xor_si256(v, avx2_gf8_mul_vec256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + i)), l2, h2, mask_0f));
            if constexpr (CNT > 3u) v = _mm256_xor_si256(v, avx2_gf8_mul_vec256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + i)), l3, h3, mask_0f));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v);
        }
    }
    if (vec_end < len) {
        avx2_gf8_lincomb_tail(dst, srcs, cf, CNT, vec_end, len, Acc);
    }
}

inline void avx2_gf8_lincomb_chunk(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint8_t*        cf,
    std::size_t           cnt,
    std::size_t           len,
    bool                  acc) noexcept {
    switch (cnt) {
        case 1u:
            if (acc) avx2_gf8_lincomb_nway_impl<1u, true>(dst, srcs, cf, len);
            else     avx2_gf8_lincomb_nway_impl<1u, false>(dst, srcs, cf, len);
            return;
        case 2u:
            if (acc) avx2_gf8_lincomb_nway_impl<2u, true>(dst, srcs, cf, len);
            else     avx2_gf8_lincomb_nway_impl<2u, false>(dst, srcs, cf, len);
            return;
        case 3u:
            if (acc) avx2_gf8_lincomb_nway_impl<3u, true>(dst, srcs, cf, len);
            else     avx2_gf8_lincomb_nway_impl<3u, false>(dst, srcs, cf, len);
            return;
        case 4u:
            if (acc) avx2_gf8_lincomb_nway_impl<4u, true>(dst, srcs, cf, len);
            else     avx2_gf8_lincomb_nway_impl<4u, false>(dst, srcs, cf, len);
            return;
        default:
            return;
    }
}

/* Direct in-register 1-row x 1-col GF(2^16) pure AVX2 kernel (6 LUTs + mask + deint + 4 tmp = 12 YMMs, 0 spills). */
template <bool Acc>
LYNX_NOINLINE void avx2_gf16_row1_1col(
    uint8_t*       acc_lo,
    uint8_t*       acc_hi,
    const uint8_t* src0,
    uint16_t       cf0,
    std::size_t    vec_end) noexcept {
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i deint   = avx2_deint_mask256();
    const uint8_t a0 = static_cast<uint8_t>(cf0 & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((cf0 >> 8u) & 0xFFu);
    const uint8_t a1b = kGf8Tables.x20[a1];
    const uint8_t a01 = static_cast<uint8_t>(a0 ^ a1);
    const __m256i l0 = avx2_load_lo256(a0);  const __m256i h0 = avx2_load_hi256(a0);
    const __m256i l1 = avx2_load_lo256(a1b); const __m256i h1 = avx2_load_hi256(a1b);
    const __m256i l2 = avx2_load_lo256(a01); const __m256i h2 = avx2_load_hi256(a01);

    for (std::size_t i = 0u, li = 0u; i < vec_end; i += 64u, li += 32u) {
        const __m256i s0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i)), deint);
        const __m256i s1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i + 32u)), deint);
        const __m256i x0 = _mm256_unpacklo_epi64(s0, s1);
        const __m256i x1 = _mm256_unpackhi_epi64(s0, s1);
        const __m256i t0 = avx2_gf8_mul_vec256(x0, l0, h0, mask_0f);
        __m256i alo = _mm256_xor_si256(t0, avx2_gf8_mul_vec256(x1, l1, h1, mask_0f));
        __m256i ahi = _mm256_xor_si256(t0, avx2_gf8_mul_vec256(_mm256_xor_si256(x0, x1), l2, h2, mask_0f));
        if constexpr (Acc) {
            alo = _mm256_xor_si256(alo, _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_lo + li)));
            ahi = _mm256_xor_si256(ahi, _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_hi + li)));
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc_lo + li), alo);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc_hi + li), ahi);
    }
}

LYNX_NOINLINE void avx2_gf32_lane_mac(
    uint8_t*       a0,
    uint8_t*       a1,
    uint8_t*       a2,
    uint8_t*       a3,
    const uint8_t* x0,
    const uint8_t* x1,
    const uint8_t* x2,
    const uint8_t* x3,
    uint32_t       coeff,
    std::size_t    lane_bytes) noexcept {
    if (coeff == 1u) {
        for (std::size_t i = 0u; i < lane_bytes; i += 32u) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(a0 + i), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i)), _mm256_load_si256(reinterpret_cast<const __m256i*>(x0 + i))));
            _mm256_store_si256(reinterpret_cast<__m256i*>(a1 + i), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + i)), _mm256_load_si256(reinterpret_cast<const __m256i*>(x1 + i))));
            _mm256_store_si256(reinterpret_cast<__m256i*>(a2 + i), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(a2 + i)), _mm256_load_si256(reinterpret_cast<const __m256i*>(x2 + i))));
            _mm256_store_si256(reinterpret_cast<__m256i*>(a3 + i), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(a3 + i)), _mm256_load_si256(reinterpret_cast<const __m256i*>(x3 + i))));
        }
        return;
    }
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const uint16_t k0  = static_cast<uint16_t>(coeff & 0xFFFFu);
    const uint16_t k1  = static_cast<uint16_t>((coeff >> 16u) & 0xFFFFu);
    const uint16_t k1x = avx2_gf16_x2000(k1);
    const uint16_t k01 = static_cast<uint16_t>(k0 ^ k1);

    if (k0 != 0u) {
        const uint8_t c0 = static_cast<uint8_t>(k0 & 0xFFu);
        const uint8_t c1 = static_cast<uint8_t>((k0 >> 8u) & 0xFFu);
        const uint8_t c1b = kGf8Tables.x20[c1];
        const uint8_t c01 = static_cast<uint8_t>(c0 ^ c1);
        const __m256i l0  = avx2_load_lo256(c0);  const __m256i h0  = avx2_load_hi256(c0);
        const __m256i l1b = avx2_load_lo256(c1b); const __m256i h1b = avx2_load_hi256(c1b);
        const __m256i l01 = avx2_load_lo256(c01); const __m256i h01 = avx2_load_hi256(c01);
        for (std::size_t i = 0u; i < lane_bytes; i += 32u) {
            const __m256i vx0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x0 + i));
            const __m256i vx1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x1 + i));
            const __m256i p0  = avx2_gf8_mul_vec256(vx0, l0, h0, mask_0f);
            const __m256i y0  = _mm256_xor_si256(p0, avx2_gf8_mul_vec256(vx1, l1b, h1b, mask_0f));
            const __m256i y1  = _mm256_xor_si256(p0, avx2_gf8_mul_vec256(_mm256_xor_si256(vx0, vx1), l01, h01, mask_0f));
            _mm256_store_si256(reinterpret_cast<__m256i*>(a0 + i), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i)), y0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(a1 + i), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + i)), y1));
            _mm256_store_si256(reinterpret_cast<__m256i*>(a2 + i), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(a2 + i)), y0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(a3 + i), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(a3 + i)), y1));
        }
    }
    if (k1x != 0u) {
        const uint8_t c0 = static_cast<uint8_t>(k1x & 0xFFu);
        const uint8_t c1 = static_cast<uint8_t>((k1x >> 8u) & 0xFFu);
        const uint8_t c1b = kGf8Tables.x20[c1];
        const uint8_t c01 = static_cast<uint8_t>(c0 ^ c1);
        const __m256i l0  = avx2_load_lo256(c0);  const __m256i h0  = avx2_load_hi256(c0);
        const __m256i l1b = avx2_load_lo256(c1b); const __m256i h1b = avx2_load_hi256(c1b);
        const __m256i l01 = avx2_load_lo256(c01); const __m256i h01 = avx2_load_hi256(c01);
        for (std::size_t i = 0u; i < lane_bytes; i += 32u) {
            const __m256i vx2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x2 + i));
            const __m256i vx3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x3 + i));
            const __m256i p0  = avx2_gf8_mul_vec256(vx2, l0, h0, mask_0f);
            const __m256i y0  = _mm256_xor_si256(p0, avx2_gf8_mul_vec256(vx3, l1b, h1b, mask_0f));
            const __m256i y1  = _mm256_xor_si256(p0, avx2_gf8_mul_vec256(_mm256_xor_si256(vx2, vx3), l01, h01, mask_0f));
            _mm256_store_si256(reinterpret_cast<__m256i*>(a0 + i), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i)), y0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(a1 + i), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + i)), y1));
        }
    }
    if (k01 != 0u) {
        const uint8_t c0 = static_cast<uint8_t>(k01 & 0xFFu);
        const uint8_t c1 = static_cast<uint8_t>((k01 >> 8u) & 0xFFu);
        const uint8_t c1b = kGf8Tables.x20[c1];
        const uint8_t c01 = static_cast<uint8_t>(c0 ^ c1);
        const __m256i l0  = avx2_load_lo256(c0);  const __m256i h0  = avx2_load_hi256(c0);
        const __m256i l1b = avx2_load_lo256(c1b); const __m256i h1b = avx2_load_hi256(c1b);
        const __m256i l01 = avx2_load_lo256(c01); const __m256i h01 = avx2_load_hi256(c01);
        for (std::size_t i = 0u; i < lane_bytes; i += 32u) {
            const __m256i sx0 = _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(x0 + i)),
                                                 _mm256_load_si256(reinterpret_cast<const __m256i*>(x2 + i)));
            const __m256i sx1 = _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(x1 + i)),
                                                 _mm256_load_si256(reinterpret_cast<const __m256i*>(x3 + i)));
            const __m256i p0  = avx2_gf8_mul_vec256(sx0, l0, h0, mask_0f);
            const __m256i y0  = _mm256_xor_si256(p0, avx2_gf8_mul_vec256(sx1, l1b, h1b, mask_0f));
            const __m256i y1  = _mm256_xor_si256(p0, avx2_gf8_mul_vec256(_mm256_xor_si256(sx0, sx1), l01, h01, mask_0f));
            _mm256_store_si256(reinterpret_cast<__m256i*>(a2 + i), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(a2 + i)), y0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(a3 + i), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(a3 + i)), y1));
        }
    }
}

LYNX_NOINLINE void avx2_gf16_matvec_tail(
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
                else { xor_avx2(out, inp, rem_len); }
            } else if ((cf >> 8u) == 0u) {
                const uint8_t k0 = static_cast<uint8_t>(cf & 0xFFu);
                if (!init) { gf8_mul_avx2(out, inp, k0, rem_len); init = true; }
                else { gf8_muladd_avx2(out, inp, k0, rem_len); }
            } else {
                const uint8_t k0 = static_cast<uint8_t>(cf & 0xFFu);
                const uint8_t k1 = static_cast<uint8_t>((cf >> 8u) & 0xFFu);
                avx2_gf16_tail(out, inp, k0, kGf8Tables.x20[k1], static_cast<uint8_t>(k0 ^ k1), 0u, rem_len, init);
                init = true;
            }
        }
        if (!init) std::memset(out, 0, rem_len);
    }
}

LYNX_AVX2_FORCEINLINE void avx2_t8_s123(
    __m256i& r0, __m256i& r1, __m256i& r2, __m256i& r3,
    __m256i& r4, __m256i& r5, __m256i& r6, __m256i& r7) noexcept {
    __m256i u, v, w, z;
    u = _mm256_unpacklo_epi8(r0, r1); v = _mm256_unpackhi_epi8(r0, r1); r0 = u; r1 = v;
    u = _mm256_unpacklo_epi8(r2, r3); v = _mm256_unpackhi_epi8(r2, r3); r2 = u; r3 = v;
    u = _mm256_unpacklo_epi8(r4, r5); v = _mm256_unpackhi_epi8(r4, r5); r4 = u; r5 = v;
    u = _mm256_unpacklo_epi8(r6, r7); v = _mm256_unpackhi_epi8(r6, r7); r6 = u; r7 = v;

    u = _mm256_unpacklo_epi16(r0, r2); v = _mm256_unpackhi_epi16(r0, r2);
    w = _mm256_unpacklo_epi16(r1, r3); z = _mm256_unpackhi_epi16(r1, r3);
    r0 = u; r1 = v; r2 = w; r3 = z;
    u = _mm256_unpacklo_epi16(r4, r6); v = _mm256_unpackhi_epi16(r4, r6);
    w = _mm256_unpacklo_epi16(r5, r7); z = _mm256_unpackhi_epi16(r5, r7);
    r4 = u; r5 = v; r6 = w; r7 = z;

    u = _mm256_unpacklo_epi32(r0, r4); v = _mm256_unpackhi_epi32(r0, r4);
    w = _mm256_unpacklo_epi32(r1, r5); z = _mm256_unpackhi_epi32(r1, r5);
    r0 = u; r1 = v; r4 = w; r5 = z;
    u = _mm256_unpacklo_epi32(r2, r6); v = _mm256_unpackhi_epi32(r2, r6);
    w = _mm256_unpacklo_epi32(r3, r7); z = _mm256_unpackhi_epi32(r3, r7);
    r2 = r4; r3 = r5; r4 = u; r5 = v; r6 = w; r7 = z;
}

LYNX_AVX2_FORCEINLINE void avx2_t8_s123_128(
    __m128i& r0, __m128i& r1, __m128i& r2, __m128i& r3,
    __m128i& r4, __m128i& r5, __m128i& r6, __m128i& r7) noexcept {
    __m128i u, v, w, z;
    u = _mm_unpacklo_epi8(r0, r1); v = _mm_unpackhi_epi8(r0, r1); r0 = u; r1 = v;
    u = _mm_unpacklo_epi8(r2, r3); v = _mm_unpackhi_epi8(r2, r3); r2 = u; r3 = v;
    u = _mm_unpacklo_epi8(r4, r5); v = _mm_unpackhi_epi8(r4, r5); r4 = u; r5 = v;
    u = _mm_unpacklo_epi8(r6, r7); v = _mm_unpackhi_epi8(r6, r7); r6 = u; r7 = v;

    u = _mm_unpacklo_epi16(r0, r2); v = _mm_unpackhi_epi16(r0, r2);
    w = _mm_unpacklo_epi16(r1, r3); z = _mm_unpackhi_epi16(r1, r3);
    r0 = u; r1 = v; r2 = w; r3 = z;
    u = _mm_unpacklo_epi16(r4, r6); v = _mm_unpackhi_epi16(r4, r6);
    w = _mm_unpacklo_epi16(r5, r7); z = _mm_unpackhi_epi16(r5, r7);
    r4 = u; r5 = v; r6 = w; r7 = z;

    u = _mm_unpacklo_epi32(r0, r4); v = _mm_unpackhi_epi32(r0, r4);
    w = _mm_unpacklo_epi32(r1, r5); z = _mm_unpackhi_epi32(r1, r5);
    r0 = u; r1 = v; r4 = w; r5 = z;
    u = _mm_unpacklo_epi32(r2, r6); v = _mm_unpackhi_epi32(r2, r6);
    w = _mm_unpacklo_epi32(r3, r7); z = _mm_unpackhi_epi32(r3, r7);
    r2 = r4; r3 = r5; r4 = u; r5 = v; r6 = w; r7 = z;
}

LYNX_AVX2_FORCEINLINE __m256i avx2_load_2x16(const uint8_t* src, std::size_t s, std::size_t row) noexcept {
    const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + row) * 16u));
    const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 16u + row) * 16u));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

LYNX_AVX2_FORCEINLINE void avx2_store_2x16(uint8_t* dst, std::size_t s, std::size_t row, __m256i v) noexcept {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + row) * 16u), _mm256_castsi256_si128(v));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 16u + row) * 16u), _mm256_extracti128_si256(v, 1));
}

} // namespace

/* ========================================================================== */
/* Exported Pure AVX2 (vpshufb, 0 GFNI, 0 EVEX) Leaf Kernels                  */
/* ========================================================================== */

LYNX_NOINLINE void xor_avx2(
    uint8_t*       dst,
    const uint8_t* src,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
    for (; i + 128u <= bytes; i += 128u) {
        const __m256i d0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)),
                                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
        const __m256i d1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u)),
                                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)));
        const __m256i d2 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 64u)),
                                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u)));
        const __m256i d3 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 96u)),
                                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), d0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), d1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u), d2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u), d3);
    }
    for (; i + 32u <= bytes; i += 32u) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)),
                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i))));
    }
    if (i + 16u <= bytes) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
            _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)),
                          _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
        i += 16u;
    }
    for (; i < bytes; ++i) dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
}

LYNX_NOINLINE void xor_diff_avx2(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
    for (; i + 128u <= bytes; i += 128u) {
        const __m256i d0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
                                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
        const __m256i d1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 32u)),
                                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 32u)));
        const __m256i d2 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 64u)),
                                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 64u)));
        const __m256i d3 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 96u)),
                                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 96u)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), d0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), d1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u), d2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u), d3);
    }
    for (; i + 32u <= bytes; i += 32u) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i))));
    }
    if (i + 16u <= bytes) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
            _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)),
                          _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i))));
        i += 16u;
    }
    for (; i < bytes; ++i) dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
}

LYNX_NOINLINE void gf8_mul_avx2(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) return;
    if (coeff == 0u) { std::memset(dst, 0, bytes); return; }
    if (coeff == 1u) { if (dst != src) std::memmove(dst, src, bytes); return; }
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i lo_tbl  = avx2_load_lo256(coeff);
    const __m256i hi_tbl  = avx2_load_hi256(coeff);
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const __m256i p0 = avx2_gf8_mul_vec256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), lo_tbl, hi_tbl, mask_0f);
        const __m256i p1 = avx2_gf8_mul_vec256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)), lo_tbl, hi_tbl, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), p0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), p1);
    }
    for (; i + 32u <= bytes; i += 32u) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
            avx2_gf8_mul_vec256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), lo_tbl, hi_tbl, mask_0f));
    }
    if (i + 16u <= bytes) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
            avx2_gf8_mul_vec128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)),
                                _mm256_castsi256_si128(lo_tbl), _mm256_castsi256_si128(hi_tbl), _mm256_castsi256_si128(mask_0f)));
        i += 16u;
    }
    for (; i < bytes; ++i) dst[i] = avx2_gf8_scalar_byte(coeff, src[i]);
}

LYNX_NOINLINE void gf8_muladd_avx2(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    if (bytes == 0u || coeff == 0u) return;
    if (coeff == 1u) { xor_avx2(dst, src, bytes); return; }
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i lo_tbl  = avx2_load_lo256(coeff);
    const __m256i hi_tbl  = avx2_load_hi256(coeff);
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const __m256i p0 = avx2_gf8_mul_vec256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), lo_tbl, hi_tbl, mask_0f);
        const __m256i p1 = avx2_gf8_mul_vec256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)), lo_tbl, hi_tbl, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), p0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u)), p1));
    }
    for (; i + 32u <= bytes; i += 32u) {
        const __m256i p = avx2_gf8_mul_vec256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), lo_tbl, hi_tbl, mask_0f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), p));
    }
    if (i + 16u <= bytes) {
        const __m128i p = avx2_gf8_mul_vec128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)),
            _mm256_castsi256_si128(lo_tbl), _mm256_castsi256_si128(hi_tbl), _mm256_castsi256_si128(mask_0f));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)), p));
        i += 16u;
    }
    for (; i < bytes; ++i) dst[i] = static_cast<uint8_t>(dst[i] ^ avx2_gf8_scalar_byte(coeff, src[i]));
}

LYNX_NOINLINE void gf8_muladd_2way_avx2(
    uint8_t*       dst,
    const uint8_t* src0, uint8_t c0,
    const uint8_t* src1, uint8_t c1,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) return;
    if (c0 == 0u && c1 == 0u) return;
    if (c0 == 0u) { gf8_muladd_avx2(dst, src1, c1, bytes); return; }
    if (c1 == 0u) { gf8_muladd_avx2(dst, src0, c0, bytes); return; }
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i l0 = avx2_load_lo256(c0); const __m256i h0 = avx2_load_hi256(c0);
    const __m256i l1 = avx2_load_lo256(c1); const __m256i h1 = avx2_load_hi256(c1);
    std::size_t i = 0u;
    for (; i + 32u <= bytes; i += 32u) {
        const __m256i p = _mm256_xor_si256(
            avx2_gf8_mul_vec256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i)), l0, h0, mask_0f),
            avx2_gf8_mul_vec256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i)), l1, h1, mask_0f));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), p));
    }
    if (i + 16u <= bytes) {
        const __m128i m128 = _mm256_castsi256_si128(mask_0f);
        const __m128i p = _mm_xor_si128(
            avx2_gf8_mul_vec128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src0 + i)), _mm256_castsi256_si128(l0), _mm256_castsi256_si128(h0), m128),
            avx2_gf8_mul_vec128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src1 + i)), _mm256_castsi256_si128(l1), _mm256_castsi256_si128(h1), m128));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)), p));
        i += 16u;
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ avx2_gf8_scalar_byte(c0, src0[i]) ^ avx2_gf8_scalar_byte(c1, src1[i]));
    }
}

LYNX_NOINLINE void gf8_muladd_4way_avx2(
    uint8_t*       dst,
    const uint8_t* src0, uint8_t c0,
    const uint8_t* src1, uint8_t c1,
    const uint8_t* src2, uint8_t c2,
    const uint8_t* src3, uint8_t c3,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) return;
    uint8_t c_self = 1u;
    bool has_self = false;
    if (src0 == dst) { c_self = static_cast<uint8_t>(c_self ^ c0); c0 = 0u; has_self = true; }
    if (src1 == dst) { c_self = static_cast<uint8_t>(c_self ^ c1); c1 = 0u; has_self = true; }
    if (src2 == dst) { c_self = static_cast<uint8_t>(c_self ^ c2); c2 = 0u; has_self = true; }
    if (src3 == dst) { c_self = static_cast<uint8_t>(c_self ^ c3); c3 = 0u; has_self = true; }
    if (has_self) {
        gf8_mul_avx2(dst, dst, c_self, bytes);
    }
    if (c0 == 0u && c1 == 0u && c2 == 0u && c3 == 0u) return;
    /* Split into L1D-hot 2-way passes to guarantee 0 YMM spills on 16-reg x86-64. */
    constexpr std::size_t kStrip = 8192u;
    for (std::size_t off = 0u; off < bytes; off += kStrip) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kStrip) ? rem : kStrip;
        if ((c0 | c1) != 0u) gf8_muladd_2way_avx2(dst + off, src0 + off, c0, src1 + off, c1, len);
        if ((c2 | c3) != 0u) gf8_muladd_2way_avx2(dst + off, src2 + off, c2, src3 + off, c3, len);
    }
}

LYNX_NOINLINE void xor_multi_region_avx2(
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
        if (accumulate) xor_avx2(dst, srcs[0], bytes);
        else if (dst != srcs[0]) std::memmove(dst, srcs[0], bytes);
        return;
    }
    if (src_count == 2u && !accumulate) {
        xor_diff_avx2(srcs[0], srcs[1], dst, bytes);
        return;
    }
    if (src_count <= 8u && bytes <= kAvx2XorStripBytes) {
        avx2_xor_multi_chunk(dst, srcs, 0u, src_count, bytes, accumulate);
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
    for (std::size_t off = 0u; off < bytes; off += kAvx2XorStripBytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kAvx2XorStripBytes) ? rem : kAvx2XorStripBytes;
        bool acc = eff_acc;
        std::size_t k = 0u;
        while (k < src_count) {
            if (self_cnt == 0u) {
                const std::size_t cnt = (src_count - k >= 8u) ? 8u : (src_count - k);
                avx2_xor_multi_chunk(dst + off, srcs + k, off, cnt, len, acc);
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
                avx2_xor_multi_chunk(dst + off, batch, off, cnt, len, acc);
                acc = true;
            }
        }
    }
}

LYNX_NOINLINE void gf8_lincomb_avx2(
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
        if (c_self > 1u) gf8_mul_avx2(dst, dst, c_self, bytes);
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
        bool acc = accumulate;
        if (split_ones && ones_n > 0u) {
            std::size_t k = 0u;
            while (k < src_count) {
                const uint8_t* ones[8];
                std::size_t oc = 0u;
                while (k < src_count && oc < 8u) {
                    if (coeffs[k] == 1u && (!has_self || srcs[k] != dst)) ones[oc++] = srcs[k];
                    ++k;
                }
                if (oc > 0u) {
                    avx2_xor_multi_chunk(d, ones, off, oc, len, acc);
                    acc = true;
                }
            }
        }
        if (mul_n > 0u) {
            const uint8_t* ptrs[4];
            uint8_t cf[4];
            std::size_t cnt = 0u;
            for (std::size_t k = 0u; k < src_count; ++k) {
                const uint8_t c = coeffs[k];
                const bool keep = split_ones ? (c > 1u) : (c != 0u);
                if (!keep || (has_self && srcs[k] == dst)) continue;
                ptrs[cnt] = srcs[k] + off;
                cf[cnt]   = c;
                ++cnt;
                if (cnt == 4u) {
                    avx2_gf8_lincomb_chunk(d, ptrs, cf, 4u, len, acc);
                    acc = true;
                    cnt = 0u;
                }
            }
            if (cnt > 0u) {
                avx2_gf8_lincomb_chunk(d, ptrs, cf, cnt, len, acc);
                acc = true;
            }
        }
        if (!acc) std::memset(d, 0, len);
    }
}

LYNX_NOINLINE void gf8_mul_add_batch_avx2(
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
        gf8_lincomb_avx2(outputs[0], inputs, matrix, cols, bytes, accumulate);
        return;
    }
    const std::size_t strip_bytes = (rows <= 2u && cols < 32u) ? 8192u : kAvx2StripBytes;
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
                const uint8_t* ptrs[4];
                uint8_t cf[4];
                std::size_t cnt = 0u;
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint8_t v = row_m[c];
                    if (v == 0u) continue;
                    ptrs[cnt] = inputs[c] + off;
                    cf[cnt]   = v;
                    ++cnt;
                    if (cnt == 4u) {
                        avx2_gf8_lincomb_chunk(d, ptrs, cf, 4u, len, acc);
                        acc = true;
                        cnt = 0u;
                    }
                }
                if (cnt > 0u) {
                    avx2_gf8_lincomb_chunk(d, ptrs, cf, cnt, len, acc);
                    acc = true;
                }
                if (!acc) std::memset(d, 0, len);
                r += 1u;
                continue;
            }
            uint8_t* outs[4] = {nullptr, nullptr, nullptr, nullptr};
            for (std::size_t j = 0u; j < rb; ++j) outs[j] = outputs[r + j] + off;

            bool acc = accumulate;
            for (std::size_t c = 0u; c < cols; ++c) {
                uint8_t cm[4] = {0u, 0u, 0u, 0u};
                uint8_t any = 0u;
                for (std::size_t j = 0u; j < rb; ++j) {
                    cm[j] = matrix[(r + j) * cols + c];
                    any   = static_cast<uint8_t>(any | cm[j]);
                }
                if (any == 0u) continue;
                avx2_gf8_tile_small(outs, rb, inputs[c] + off, cm, len, acc);
                acc = true;
            }
            if (!acc) {
                for (std::size_t j = 0u; j < rb; ++j) std::memset(outs[j], 0, len);
            }
            r += rb;
        }
    }
}

LYNX_NOINLINE void gf8_matvec_avx2(
    const uint8_t*        matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    gf8_mul_add_batch_avx2(matrix, rows, cols, inputs, outputs, bytes, accumulate);
}

LYNX_NOINLINE void gf16_mul_avx2(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u) return;
    if (coeff == 0u) { std::memset(dst, 0, n); return; }
    if (coeff == 1u) { if (dst != src) std::memmove(dst, src, n); return; }
    if ((coeff >> 8u) == 0u) {
        gf8_mul_avx2(dst, src, static_cast<uint8_t>(coeff & 0xFFu), n);
        return;
    }
    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
    std::size_t i = 0u;
    if (n >= 64u) {
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i deint   = avx2_deint_mask256();
        const __m256i l0  = avx2_load_lo256(k0);  const __m256i h0  = avx2_load_hi256(k0);
        const __m256i l1b = avx2_load_lo256(k1b); const __m256i h1b = avx2_load_hi256(k1b);
        const __m256i l01 = avx2_load_lo256(k01); const __m256i h01 = avx2_load_hi256(k01);
        for (; i + 64u <= n; i += 64u) {
            const __m256i a0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), deint);
            const __m256i a1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)), deint);
            const __m256i x0 = _mm256_unpacklo_epi64(a0, a1);
            const __m256i x1 = _mm256_unpackhi_epi64(a0, a1);
            const __m256i t0 = avx2_gf8_mul_vec256(x0, l0, h0, mask_0f);
            const __m256i t1 = avx2_gf8_mul_vec256(x1, l1b, h1b, mask_0f);
            const __m256i t2 = avx2_gf8_mul_vec256(_mm256_xor_si256(x0, x1), l01, h01, mask_0f);
            const __m256i y0 = _mm256_xor_si256(t0, t1);
            const __m256i y1 = _mm256_xor_si256(t2, t0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_unpacklo_epi8(y0, y1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), _mm256_unpackhi_epi8(y0, y1));
        }
    }
    avx2_gf16_tail(dst, src, k0, k1b, k01, i, n, false);
}

LYNX_NOINLINE void gf16_muladd_avx2(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u || coeff == 0u) return;
    if (coeff == 1u) { xor_avx2(dst, src, n); return; }
    if ((coeff >> 8u) == 0u) {
        gf8_muladd_avx2(dst, src, static_cast<uint8_t>(coeff & 0xFFu), n);
        return;
    }
    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
    std::size_t i = 0u;
    if (n >= 64u) {
        const __m256i mask_0f = _mm256_set1_epi8(0x0F);
        const __m256i deint   = avx2_deint_mask256();
        const __m256i l0  = avx2_load_lo256(k0);  const __m256i h0  = avx2_load_hi256(k0);
        const __m256i l1b = avx2_load_lo256(k1b); const __m256i h1b = avx2_load_hi256(k1b);
        const __m256i l01 = avx2_load_lo256(k01); const __m256i h01 = avx2_load_hi256(k01);
        for (; i + 64u <= n; i += 64u) {
            const __m256i a0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), deint);
            const __m256i a1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)), deint);
            const __m256i x0 = _mm256_unpacklo_epi64(a0, a1);
            const __m256i x1 = _mm256_unpackhi_epi64(a0, a1);
            const __m256i t0 = avx2_gf8_mul_vec256(x0, l0, h0, mask_0f);
            const __m256i t1 = avx2_gf8_mul_vec256(x1, l1b, h1b, mask_0f);
            const __m256i t2 = avx2_gf8_mul_vec256(_mm256_xor_si256(x0, x1), l01, h01, mask_0f);
            const __m256i y0 = _mm256_xor_si256(t0, t1);
            const __m256i y1 = _mm256_xor_si256(t2, t0);
            const __m256i r0 = _mm256_unpacklo_epi8(y0, y1);
            const __m256i r1 = _mm256_unpackhi_epi8(y0, y1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), r0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u)), r1));
        }
    }
    avx2_gf16_tail(dst, src, k0, k1b, k01, i, n, true);
}

LYNX_NOINLINE void gf16_mul_add_batch_avx2(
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
        gf16_lincomb_avx2(outputs[0], inputs, matrix, cols, n, accumulate);
        return;
    }
    if (n < 64u) {
        avx2_gf16_matvec_tail(matrix, 0u, rows, cols, inputs, outputs, 0u, n, accumulate);
        return;
    }

    alignas(32) uint8_t acc_lo[4][kAvx2Gf16AccStride];
    alignas(32) uint8_t acc_hi[4][kAvx2Gf16AccStride];
    alignas(32) uint8_t x_lo[kAvx2Gf16AccStride];
    alignas(32) uint8_t x_hi[kAvx2Gf16AccStride];
    alignas(32) uint8_t x_01[kAvx2Gf16AccStride];

    for (std::size_t off = 0u; off < n; off += kAvx2Gf16Strip) {
        const std::size_t rem     = n - off;
        const std::size_t len     = (rem < kAvx2Gf16Strip) ? rem : kAvx2Gf16Strip;
        const std::size_t vec_end = len & ~std::size_t(63u);
        const std::size_t lane_b  = vec_end / 2u;

        std::size_t r = 0u;
        while (r < rows) {
            const std::size_t rb = (rows - r >= 4u) ? 4u : (rows - r);
            if (lane_b > 0u) {
                for (std::size_t j = 0u; j < rb; ++j) {
                    std::memset(acc_lo[j], 0, lane_b);
                    std::memset(acc_hi[j], 0, lane_b);
                }
                const __m256i mask_0f = _mm256_set1_epi8(0x0F);
                const __m256i deint   = avx2_deint_mask256();
                for (std::size_t c = 0u; c < cols; ++c) {
                    uint16_t cf[4];
                    uint16_t mask_nz = 0u;
                    bool need_x01 = false;
                    for (std::size_t j = 0u; j < rb; ++j) {
                        cf[j]   = matrix[(r + j) * cols + c];
                        mask_nz = static_cast<uint16_t>(mask_nz | cf[j]);
                        if ((cf[j] >> 8u) != 0u) need_x01 = true;
                    }
                    if (mask_nz == 0u) continue;
                    const uint8_t* const inp = inputs[c] + off;
                    if (need_x01) {
                        for (std::size_t i = 0u, li = 0u; i < vec_end; i += 64u, li += 32u) {
                            const __m256i a0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(inp + i)), deint);
                            const __m256i a1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(inp + i + 32u)), deint);
                            const __m256i xl = _mm256_unpacklo_epi64(a0, a1);
                            const __m256i xh = _mm256_unpackhi_epi64(a0, a1);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(x_lo + li), xl);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(x_hi + li), xh);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(x_01 + li), _mm256_xor_si256(xl, xh));
                        }
                    } else {
                        for (std::size_t i = 0u, li = 0u; i < vec_end; i += 64u, li += 32u) {
                            const __m256i a0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(inp + i)), deint);
                            const __m256i a1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(inp + i + 32u)), deint);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(x_lo + li), _mm256_unpacklo_epi64(a0, a1));
                            _mm256_store_si256(reinterpret_cast<__m256i*>(x_hi + li), _mm256_unpackhi_epi64(a0, a1));
                        }
                    }
                    for (std::size_t j = 0u; j < rb; ++j) {
                        const uint16_t cv = cf[j];
                        if (cv == 0u) continue;
                        uint8_t* const alo = acc_lo[j];
                        uint8_t* const ahi = acc_hi[j];
                        if (cv == 1u) {
                            for (std::size_t li = 0u; li < lane_b; li += 32u) {
                                _mm256_store_si256(reinterpret_cast<__m256i*>(alo + li), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(alo + li)), _mm256_load_si256(reinterpret_cast<const __m256i*>(x_lo + li))));
                                _mm256_store_si256(reinterpret_cast<__m256i*>(ahi + li), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(ahi + li)), _mm256_load_si256(reinterpret_cast<const __m256i*>(x_hi + li))));
                            }
                        } else if ((cv >> 8u) == 0u) {
                            const uint8_t k0 = static_cast<uint8_t>(cv & 0xFFu);
                            const __m256i l0 = avx2_load_lo256(k0);
                            const __m256i h0 = avx2_load_hi256(k0);
                            for (std::size_t li = 0u; li < lane_b; li += 32u) {
                                _mm256_store_si256(reinterpret_cast<__m256i*>(alo + li), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(alo + li)), avx2_gf8_mul_vec256(_mm256_load_si256(reinterpret_cast<const __m256i*>(x_lo + li)), l0, h0, mask_0f)));
                                _mm256_store_si256(reinterpret_cast<__m256i*>(ahi + li), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(ahi + li)), avx2_gf8_mul_vec256(_mm256_load_si256(reinterpret_cast<const __m256i*>(x_hi + li)), l0, h0, mask_0f)));
                            }
                        } else {
                            const uint8_t k0  = static_cast<uint8_t>(cv & 0xFFu);
                            const uint8_t k1  = static_cast<uint8_t>((cv >> 8u) & 0xFFu);
                            const uint8_t k1b = kGf8Tables.x20[k1];
                            const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
                            const __m256i l0  = avx2_load_lo256(k0);  const __m256i h0  = avx2_load_hi256(k0);
                            const __m256i l1b = avx2_load_lo256(k1b); const __m256i h1b = avx2_load_hi256(k1b);
                            const __m256i l01 = avx2_load_lo256(k01); const __m256i h01 = avx2_load_hi256(k01);
                            for (std::size_t li = 0u; li < lane_b; li += 32u) {
                                const __m256i t0 = avx2_gf8_mul_vec256(_mm256_load_si256(reinterpret_cast<const __m256i*>(x_lo + li)), l0, h0, mask_0f);
                                const __m256i t1 = avx2_gf8_mul_vec256(_mm256_load_si256(reinterpret_cast<const __m256i*>(x_hi + li)), l1b, h1b, mask_0f);
                                const __m256i t2 = avx2_gf8_mul_vec256(_mm256_load_si256(reinterpret_cast<const __m256i*>(x_01 + li)), l01, h01, mask_0f);
                                _mm256_store_si256(reinterpret_cast<__m256i*>(alo + li), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(alo + li)), _mm256_xor_si256(t0, t1)));
                                _mm256_store_si256(reinterpret_cast<__m256i*>(ahi + li), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(ahi + li)), _mm256_xor_si256(t2, t0)));
                            }
                        }
                    }
                }
                for (std::size_t j = 0u; j < rb; ++j) {
                    uint8_t* const out = outputs[r + j] + off;
                    const uint8_t* const alo = acc_lo[j];
                    const uint8_t* const ahi = acc_hi[j];
                    if (accumulate) {
                        for (std::size_t i = 0u, li = 0u; i < vec_end; i += 64u, li += 32u) {
                            const __m256i y0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(alo + li));
                            const __m256i y1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ahi + li));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(out + i)), _mm256_unpacklo_epi8(y0, y1)));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 32u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(out + i + 32u)), _mm256_unpackhi_epi8(y0, y1)));
                        }
                    } else {
                        for (std::size_t i = 0u, li = 0u; i < vec_end; i += 64u, li += 32u) {
                            const __m256i y0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(alo + li));
                            const __m256i y1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ahi + li));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_unpacklo_epi8(y0, y1));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 32u), _mm256_unpackhi_epi8(y0, y1));
                        }
                    }
                }
            }
            if (vec_end < len) {
                avx2_gf16_matvec_tail(matrix, r, rb, cols, inputs, outputs, off + vec_end, len - vec_end, accumulate);
            }
            r += rb;
        }
    }
}

LYNX_NOINLINE void gf16_matvec_avx2(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    gf16_mul_add_batch_avx2(matrix, rows, cols, inputs, outputs, bytes, accumulate);
}

LYNX_NOINLINE void gf16_lincomb_avx2(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint16_t*       coeffs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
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
        if (c_self > 1u) gf16_mul_avx2(dst, dst, c_self, n);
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
                else { xor_avx2(out, inp, tlen); }
            } else if ((cf >> 8u) == 0u) {
                const uint8_t k0 = static_cast<uint8_t>(cf & 0xFFu);
                if (!init) { gf8_mul_avx2(out, inp, k0, tlen); init = true; }
                else { gf8_muladd_avx2(out, inp, k0, tlen); }
            } else {
                const uint8_t k0 = static_cast<uint8_t>(cf & 0xFFu);
                const uint8_t k1 = static_cast<uint8_t>((cf >> 8u) & 0xFFu);
                avx2_gf16_tail(out, inp, k0, kGf8Tables.x20[k1], static_cast<uint8_t>(k0 ^ k1), 0u, tlen, init);
                init = true;
            }
        }
        if (!init) std::memset(out, 0, tlen);
    };
    if (n < 64u) {
        do_tail(0u, n);
        return;
    }

    alignas(32) uint8_t acc_lo[kAvx2Gf16R1Stride];
    alignas(32) uint8_t acc_hi[kAvx2Gf16R1Stride];

    for (std::size_t off = 0u; off < n; off += kAvx2Gf16R1Strip) {
        const std::size_t rem     = n - off;
        const std::size_t len     = (rem < kAvx2Gf16R1Strip) ? rem : kAvx2Gf16R1Strip;
        const std::size_t vec_end = len & ~std::size_t(63u);
        uint8_t* const d = dst + off;

        if (vec_end > 0u) {
            bool out_init = accumulate;
            /* Pass 1: coeff == 1 -> 8-way XOR directly into dst. */
            std::size_t c = 0u;
            while (c < src_count) {
                const uint8_t* ones[8];
                std::size_t oc = 0u;
                while (c < src_count && oc < 8u) {
                    if (coeffs[c] == 1u && (!has_self || srcs[c] != dst)) ones[oc++] = srcs[c];
                    ++c;
                }
                if (oc > 0u) {
                    avx2_xor_multi_chunk(d, ones, off, oc, vec_end, out_init);
                    out_init = true;
                }
            }
            /* Pass 2: pure-GF8 (1 < coeff < 256) -> 4-way vpshufb directly into dst. */
            c = 0u;
            while (c < src_count) {
                const uint8_t* sp[4];
                uint8_t cf8[4];
                std::size_t cnt = 0u;
                while (c < src_count && cnt < 4u) {
                    const uint16_t v = coeffs[c];
                    if (v > 1u && (v >> 8u) == 0u && (!has_self || srcs[c] != dst)) {
                        sp[cnt] = srcs[c] + off;
                        cf8[cnt] = static_cast<uint8_t>(v & 0xFFu);
                        ++cnt;
                    }
                    ++c;
                }
                if (cnt == 0u) break;
                avx2_gf8_lincomb_chunk(d, sp, cf8, cnt, vec_end, out_init);
                out_init = true;
            }
            /* Pass 3: general GF(2^16) -> direct in-register into padded acc_lo/acc_hi. */
            bool has_gf16 = false;
            for (c = 0u; c < src_count; ++c) {
                const uint16_t v = coeffs[c];
                if ((v >> 8u) == 0u || (has_self && srcs[c] == dst)) continue;
                if (has_gf16) avx2_gf16_row1_1col<true>(acc_lo, acc_hi, srcs[c] + off, v, vec_end);
                else          avx2_gf16_row1_1col<false>(acc_lo, acc_hi, srcs[c] + off, v, vec_end);
                has_gf16 = true;
            }
            if (has_gf16) {
                if (out_init) {
                    for (std::size_t i = 0u, li = 0u; i < vec_end; i += 64u, li += 32u) {
                        const __m256i lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_lo + li));
                        const __m256i hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_hi + li));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d + i)), _mm256_unpacklo_epi8(lo, hi)));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i + 32u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d + i + 32u)), _mm256_unpackhi_epi8(lo, hi)));
                    }
                } else {
                    for (std::size_t i = 0u, li = 0u; i < vec_end; i += 64u, li += 32u) {
                        const __m256i lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_lo + li));
                        const __m256i hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_hi + li));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i), _mm256_unpacklo_epi8(lo, hi));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i + 32u), _mm256_unpackhi_epi8(lo, hi));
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

LYNX_NOINLINE void gf32_mul_add_batch_avx2(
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
    if (n < 128u) {
        gf32_mul_add_batch_scalar(matrix, rows, cols, inputs, outputs, n, accumulate);
        return;
    }

    constexpr std::size_t kStripBytes = kAvx2Gf32LaneStrip * 4u;
    alignas(32) uint8_t acc[4][4][kAvx2Gf32LanePad];
    alignas(32) uint8_t xl[4][kAvx2Gf32LanePad];

    for (std::size_t off = 0u; off < n; off += kStripBytes) {
        const std::size_t rem     = n - off;
        const std::size_t len     = (rem < kStripBytes) ? rem : kStripBytes;
        const std::size_t vec_end = len & ~std::size_t(127u);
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
                    const __m256i deint4 = avx2_deint4_mask256();
                    const uint8_t* const inp = inputs[c] + off;
                    for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 32u) {
                        const __m256i s0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(inp + i)), deint4);
                        const __m256i s1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(inp + i + 32u)), deint4);
                        const __m256i s2 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(inp + i + 64u)), deint4);
                        const __m256i s3 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(inp + i + 96u)), deint4);
                        const __m256i t0 = _mm256_unpacklo_epi32(s0, s1);
                        const __m256i t1 = _mm256_unpackhi_epi32(s0, s1);
                        const __m256i t2 = _mm256_unpacklo_epi32(s2, s3);
                        const __m256i t3 = _mm256_unpackhi_epi32(s2, s3);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(xl[0] + li), _mm256_unpacklo_epi64(t0, t2));
                        _mm256_store_si256(reinterpret_cast<__m256i*>(xl[1] + li), _mm256_unpackhi_epi64(t0, t2));
                        _mm256_store_si256(reinterpret_cast<__m256i*>(xl[2] + li), _mm256_unpacklo_epi64(t1, t3));
                        _mm256_store_si256(reinterpret_cast<__m256i*>(xl[3] + li), _mm256_unpackhi_epi64(t1, t3));
                    }
                    for (std::size_t j = 0u; j < rb; ++j) {
                        if (cf[j] != 0u) {
                            avx2_gf32_lane_mac(
                                acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                                xl[0], xl[1], xl[2], xl[3], cf[j], lane_b);
                        }
                    }
                }
                for (std::size_t j = 0u; j < rb; ++j) {
                    uint8_t* const out = outputs[r + j] + off;
                    for (std::size_t i = 0u, li = 0u; i < vec_end; i += 128u, li += 32u) {
                        const __m256i y0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc[j][0] + li));
                        const __m256i y1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc[j][1] + li));
                        const __m256i y2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc[j][2] + li));
                        const __m256i y3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc[j][3] + li));
                        const __m256i p01l = _mm256_unpacklo_epi8(y0, y1);
                        const __m256i p01h = _mm256_unpackhi_epi8(y0, y1);
                        const __m256i p23l = _mm256_unpacklo_epi8(y2, y3);
                        const __m256i p23h = _mm256_unpackhi_epi8(y2, y3);
                        __m256i w0 = _mm256_unpacklo_epi16(p01l, p23l);
                        __m256i w1 = _mm256_unpackhi_epi16(p01l, p23l);
                        __m256i w2 = _mm256_unpacklo_epi16(p01h, p23h);
                        __m256i w3 = _mm256_unpackhi_epi16(p01h, p23h);
                        if (accumulate) {
                            w0 = _mm256_xor_si256(w0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out + i)));
                            w1 = _mm256_xor_si256(w1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out + i + 32u)));
                            w2 = _mm256_xor_si256(w2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out + i + 64u)));
                            w3 = _mm256_xor_si256(w3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out + i + 96u)));
                        }
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), w0);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 32u), w1);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 64u), w2);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 96u), w3);
                    }
                }
            }
            if (vec_end < len) {
                const std::size_t toff = off + vec_end;
                const std::size_t tlen = len - vec_end;
                for (std::size_t j = 0u; j < rb; ++j) {
                    uint8_t* const out = outputs[r + j] + toff;
                    const uint32_t* const row = matrix + (r + j) * cols;
                    bool init = accumulate;
                    for (std::size_t c = 0u; c < cols; ++c) {
                        const uint32_t cv = row[c];
                        if (cv == 0u) continue;
                        const uint8_t* const inp = inputs[c] + toff;
                        const uint16_t k0  = static_cast<uint16_t>(cv & 0xFFFFu);
                        const uint16_t k1  = static_cast<uint16_t>((cv >> 16u) & 0xFFFFu);
                        const uint16_t k1x = avx2_gf16_x2000(k1);
                        const uint16_t k01 = static_cast<uint16_t>(k0 ^ k1);
                        for (std::size_t i = 0u; i < tlen; i += 4u) {
                            const uint16_t x0 = avx2_load_u16(inp + i);
                            const uint16_t x1 = avx2_load_u16(inp + i + 2u);
                            const uint16_t t0 = avx2_gf16_mul_u16(k0, x0);
                            const uint16_t t1 = avx2_gf16_mul_u16(k1x, x1);
                            const uint16_t t2 = avx2_gf16_mul_u16(k01, static_cast<uint16_t>(x0 ^ x1));
                            const uint16_t y0 = static_cast<uint16_t>(t0 ^ t1);
                            const uint16_t y1 = static_cast<uint16_t>(t2 ^ t0);
                            if (init) {
                                avx2_store_u16(out + i, static_cast<uint16_t>(avx2_load_u16(out + i) ^ y0));
                                avx2_store_u16(out + i + 2u, static_cast<uint16_t>(avx2_load_u16(out + i + 2u) ^ y1));
                            } else {
                                avx2_store_u16(out + i, y0);
                                avx2_store_u16(out + i + 2u, y1);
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

LYNX_NOINLINE void gf32_lincomb_avx2(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint32_t*       coeffs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    gf32_mul_add_batch_avx2(coeffs, 1u, src_count, srcs, &dst, bytes, accumulate);
}

LYNX_NOINLINE void gf32_split_matvec_avx2(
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
    constexpr std::size_t kHalfStrip = kAvx2Gf32LaneStrip * 2u;
    alignas(32) uint8_t acc[4][4][kAvx2Gf32LanePad];
    alignas(32) uint8_t xl[4][kAvx2Gf32LanePad];
    if (half_n < 64u) {
        if (half_n != plane_bytes || (half_n & 15u) != 0u) {
            gf32_split_matvec_scalar(matrix, rows, cols, inputs, outputs, plane_bytes, num_blocks, accumulate);
            return;
        }
        const std::size_t max_b        = kHalfStrip / half_n;
        const std::size_t lane_per_blk = half_n / 2u;
        const __m128i deint128         = avx2_deint_mask128();
        for (std::size_t blk0 = 0u; blk0 < num_blocks; blk0 += max_b) {
            const std::size_t nb         = (num_blocks - blk0 < max_b) ? (num_blocks - blk0) : max_b;
            const std::size_t lane_b     = nb * lane_per_blk;
            const std::size_t lane_b_ymm = (lane_b + 31u) & ~std::size_t(31u);
            std::size_t r = 0u;
            while (r < rows) {
                const std::size_t rb = (rows - r >= 4u) ? 4u : (rows - r);
                for (std::size_t j = 0u; j < rb; ++j) {
                    std::memset(acc[j][0], 0, lane_b_ymm);
                    std::memset(acc[j][1], 0, lane_b_ymm);
                    std::memset(acc[j][2], 0, lane_b_ymm);
                    std::memset(acc[j][3], 0, lane_b_ymm);
                }
                for (std::size_t c = 0u; c < cols; ++c) {
                    uint32_t cf[4];
                    uint32_t mask_nz = 0u;
                    for (std::size_t j = 0u; j < rb; ++j) {
                        cf[j]    = matrix[(r + j) * cols + c];
                        mask_nz |= cf[j];
                    }
                    if (mask_nz == 0u) continue;
                    std::size_t li = 0u;
                    if ((half_n & 31u) == 0u) {
                        for (std::size_t b = 0u; b < nb; ++b) {
                            const uint8_t* const s0 = inputs[c] + (blk0 + b) * block_stride;
                            const uint8_t* const s1 = s0 + plane_bytes;
                            for (std::size_t i = 0u; i < half_n; i += 32u, li += 16u) {
                                const __m128i a0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s0 + i)), deint128);
                                const __m128i a1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s0 + i + 16u)), deint128);
                                const __m128i b0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s1 + i)), deint128);
                                const __m128i b1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s1 + i + 16u)), deint128);
                                _mm_storeu_si128(reinterpret_cast<__m128i*>(xl[0] + li), _mm_unpacklo_epi64(a0, a1));
                                _mm_storeu_si128(reinterpret_cast<__m128i*>(xl[1] + li), _mm_unpackhi_epi64(a0, a1));
                                _mm_storeu_si128(reinterpret_cast<__m128i*>(xl[2] + li), _mm_unpacklo_epi64(b0, b1));
                                _mm_storeu_si128(reinterpret_cast<__m128i*>(xl[3] + li), _mm_unpackhi_epi64(b0, b1));
                            }
                        }
                    } else {
                        for (std::size_t b = 0u; b < nb; ++b) {
                            const uint8_t* const s0 = inputs[c] + (blk0 + b) * block_stride;
                            const uint8_t* const s1 = s0 + plane_bytes;
                            for (std::size_t i = 0u; i < half_n; i += 16u, li += 8u) {
                                const __m128i a0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s0 + i)), deint128);
                                const __m128i b0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s1 + i)), deint128);
                                _mm_storel_epi64(reinterpret_cast<__m128i*>(xl[0] + li), a0);
                                _mm_storel_epi64(reinterpret_cast<__m128i*>(xl[1] + li), _mm_srli_si128(a0, 8));
                                _mm_storel_epi64(reinterpret_cast<__m128i*>(xl[2] + li), b0);
                                _mm_storel_epi64(reinterpret_cast<__m128i*>(xl[3] + li), _mm_srli_si128(b0, 8));
                            }
                        }
                    }
                    if (lane_b < lane_b_ymm) {
                        const std::size_t pad_b = lane_b_ymm - lane_b;
                        std::memset(xl[0] + lane_b, 0, pad_b);
                        std::memset(xl[1] + lane_b, 0, pad_b);
                        std::memset(xl[2] + lane_b, 0, pad_b);
                        std::memset(xl[3] + lane_b, 0, pad_b);
                    }
                    for (std::size_t j = 0u; j < rb; ++j) {
                        if (cf[j] != 0u) {
                            avx2_gf32_lane_mac(
                                acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                                xl[0], xl[1], xl[2], xl[3], cf[j], lane_b_ymm);
                        }
                    }
                }
                for (std::size_t j = 0u; j < rb; ++j) {
                    std::size_t li = 0u;
                    if ((half_n & 31u) == 0u) {
                        for (std::size_t b = 0u; b < nb; ++b) {
                            uint8_t* const d0 = outputs[r + j] + (blk0 + b) * block_stride;
                            uint8_t* const d1 = d0 + plane_bytes;
                            for (std::size_t i = 0u; i < half_n; i += 32u, li += 16u) {
                                const __m128i y0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(acc[j][0] + li));
                                const __m128i y1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(acc[j][1] + li));
                                const __m128i y2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(acc[j][2] + li));
                                const __m128i y3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(acc[j][3] + li));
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
                            uint8_t* const d0 = outputs[r + j] + (blk0 + b) * block_stride;
                            uint8_t* const d1 = d0 + plane_bytes;
                            for (std::size_t i = 0u; i < half_n; i += 16u, li += 8u) {
                                const __m128i y0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(acc[j][0] + li));
                                const __m128i y1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(acc[j][1] + li));
                                const __m128i y2 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(acc[j][2] + li));
                                const __m128i y3 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(acc[j][3] + li));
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
                }
                r += rb;
            }
        }
        return;
    }

    const bool can_batch_blocks = (half_n == plane_bytes) && ((half_n & 63u) == 0u) && (half_n <= kHalfStrip);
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
                    const __m256i deint = avx2_deint_mask256();
                    std::size_t li = 0u;
                    for (std::size_t b = 0u; b < nb; ++b) {
                        const uint8_t* const s0 = inputs[c] + (blk0 + b) * block_stride;
                        const uint8_t* const s1 = s0 + plane_bytes;
                        for (std::size_t i = 0u; i < half_n; i += 64u, li += 32u) {
                            const __m256i a0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i)), deint);
                            const __m256i a1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i + 32u)), deint);
                            const __m256i b0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i)), deint);
                            const __m256i b1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i + 32u)), deint);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(xl[0] + li), _mm256_unpacklo_epi64(a0, a1));
                            _mm256_store_si256(reinterpret_cast<__m256i*>(xl[1] + li), _mm256_unpackhi_epi64(a0, a1));
                            _mm256_store_si256(reinterpret_cast<__m256i*>(xl[2] + li), _mm256_unpacklo_epi64(b0, b1));
                            _mm256_store_si256(reinterpret_cast<__m256i*>(xl[3] + li), _mm256_unpackhi_epi64(b0, b1));
                        }
                    }
                    for (std::size_t j = 0u; j < rb; ++j) {
                        if (cf[j] != 0u) {
                            avx2_gf32_lane_mac(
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
                            for (std::size_t i = 0u; i < half_n; i += 64u, li += 32u) {
                                const __m256i y0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc[j][0] + li));
                                const __m256i y1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc[j][1] + li));
                                const __m256i y2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc[j][2] + li));
                                const __m256i y3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc[j][3] + li));
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i)), _mm256_unpacklo_epi8(y0, y1)));
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i + 32u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i + 32u)), _mm256_unpackhi_epi8(y0, y1)));
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i)), _mm256_unpacklo_epi8(y2, y3)));
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i + 32u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i + 32u)), _mm256_unpackhi_epi8(y2, y3)));
                            }
                        } else {
                            for (std::size_t i = 0u; i < half_n; i += 64u, li += 32u) {
                                const __m256i y0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc[j][0] + li));
                                const __m256i y1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc[j][1] + li));
                                const __m256i y2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc[j][2] + li));
                                const __m256i y3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc[j][3] + li));
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i), _mm256_unpacklo_epi8(y0, y1));
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i + 32u), _mm256_unpackhi_epi8(y0, y1));
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i), _mm256_unpacklo_epi8(y2, y3));
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i + 32u), _mm256_unpackhi_epi8(y2, y3));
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
            const std::size_t vec_end = len & ~std::size_t(63u);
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
                        const __m256i deint = avx2_deint_mask256();
                        const uint8_t* const s0 = inputs[c] + boff + off;
                        const uint8_t* const s1 = s0 + plane_bytes;
                        for (std::size_t i = 0u, li = 0u; i < vec_end; i += 64u, li += 32u) {
                            const __m256i a0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i)), deint);
                            const __m256i a1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i + 32u)), deint);
                            const __m256i b0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i)), deint);
                            const __m256i b1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i + 32u)), deint);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(xl[0] + li), _mm256_unpacklo_epi64(a0, a1));
                            _mm256_store_si256(reinterpret_cast<__m256i*>(xl[1] + li), _mm256_unpackhi_epi64(a0, a1));
                            _mm256_store_si256(reinterpret_cast<__m256i*>(xl[2] + li), _mm256_unpacklo_epi64(b0, b1));
                            _mm256_store_si256(reinterpret_cast<__m256i*>(xl[3] + li), _mm256_unpackhi_epi64(b0, b1));
                        }
                        for (std::size_t j = 0u; j < rb; ++j) {
                            if (cf[j] != 0u) {
                                avx2_gf32_lane_mac(
                                    acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                                    xl[0], xl[1], xl[2], xl[3], cf[j], lane_b);
                            }
                        }
                    }
                    for (std::size_t j = 0u; j < rb; ++j) {
                        uint8_t* const d0 = outputs[r + j] + boff + off;
                        uint8_t* const d1 = d0 + plane_bytes;
                        if (accumulate) {
                            for (std::size_t i = 0u, li = 0u; i < vec_end; i += 64u, li += 32u) {
                                const __m256i y0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc[j][0] + li));
                                const __m256i y1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc[j][1] + li));
                                const __m256i y2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc[j][2] + li));
                                const __m256i y3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc[j][3] + li));
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i)), _mm256_unpacklo_epi8(y0, y1)));
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i + 32u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d0 + i + 32u)), _mm256_unpackhi_epi8(y0, y1)));
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i)), _mm256_unpacklo_epi8(y2, y3)));
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i + 32u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d1 + i + 32u)), _mm256_unpackhi_epi8(y2, y3)));
                            }
                        } else {
                            for (std::size_t i = 0u, li = 0u; i < vec_end; i += 64u, li += 32u) {
                                const __m256i y0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc[j][0] + li));
                                const __m256i y1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc[j][1] + li));
                                const __m256i y2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc[j][2] + li));
                                const __m256i y3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc[j][3] + li));
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i), _mm256_unpacklo_epi8(y0, y1));
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + i + 32u), _mm256_unpackhi_epi8(y0, y1));
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i), _mm256_unpacklo_epi8(y2, y3));
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + i + 32u), _mm256_unpackhi_epi8(y2, y3));
                            }
                        }
                    }
                }
                if (vec_end < len) {
                    const std::size_t toff = off + vec_end;
                    const std::size_t tlen = len - vec_end;
                    for (std::size_t j = 0u; j < rb; ++j) {
                        uint8_t* const d0 = outputs[r + j] + boff + toff;
                        uint8_t* const d1 = d0 + plane_bytes;
                        const uint32_t* const row = matrix + (r + j) * cols;
                        bool init = accumulate;
                        for (std::size_t c = 0u; c < cols; ++c) {
                            const uint32_t cv = row[c];
                            if (cv == 0u) continue;
                            const uint8_t* const s0 = inputs[c] + boff + toff;
                            const uint8_t* const s1 = s0 + plane_bytes;
                            const uint16_t k0  = static_cast<uint16_t>(cv & 0xFFFFu);
                            const uint16_t k1  = static_cast<uint16_t>((cv >> 16u) & 0xFFFFu);
                            const uint16_t k1x = avx2_gf16_x2000(k1);
                            const uint16_t k01 = static_cast<uint16_t>(k0 ^ k1);
                            for (std::size_t i = 0u; i < tlen; i += 2u) {
                                const uint16_t x0 = avx2_load_u16(s0 + i);
                                const uint16_t x1 = avx2_load_u16(s1 + i);
                                const uint16_t t0 = avx2_gf16_mul_u16(k0, x0);
                                const uint16_t t1 = avx2_gf16_mul_u16(k1x, x1);
                                const uint16_t t2 = avx2_gf16_mul_u16(k01, static_cast<uint16_t>(x0 ^ x1));
                                const uint16_t y0 = static_cast<uint16_t>(t0 ^ t1);
                                const uint16_t y1 = static_cast<uint16_t>(t2 ^ t0);
                                if (init) {
                                    avx2_store_u16(d0 + i, static_cast<uint16_t>(avx2_load_u16(d0 + i) ^ y0));
                                    avx2_store_u16(d1 + i, static_cast<uint16_t>(avx2_load_u16(d1 + i) ^ y1));
                                } else {
                                    avx2_store_u16(d0 + i, y0);
                                    avx2_store_u16(d1 + i, y1);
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
                r += rb;
            }
        }
    }
}

LYNX_NOINLINE void aos16_to_soa16_avx2(
    const uint8_t*  src,
    uint8_t* const* dst_lanes,
    std::size_t     n_stripes) noexcept {
    std::size_t s = 0u;
    alignas(32) uint8_t top[8][32];
    for (; s + 32u <= n_stripes; s += 32u) {
        __m256i r0 = avx2_load_2x16(src, s, 0u);
        __m256i r1 = avx2_load_2x16(src, s, 1u);
        __m256i r2 = avx2_load_2x16(src, s, 2u);
        __m256i r3 = avx2_load_2x16(src, s, 3u);
        __m256i r4 = avx2_load_2x16(src, s, 4u);
        __m256i r5 = avx2_load_2x16(src, s, 5u);
        __m256i r6 = avx2_load_2x16(src, s, 6u);
        __m256i r7 = avx2_load_2x16(src, s, 7u);
        avx2_t8_s123(r0, r1, r2, r3, r4, r5, r6, r7);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[0]), r0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[1]), r1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[2]), r2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[3]), r3);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[4]), r4);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[5]), r5);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[6]), r6);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[7]), r7);

        r0 = avx2_load_2x16(src, s, 8u);
        r1 = avx2_load_2x16(src, s, 9u);
        r2 = avx2_load_2x16(src, s, 10u);
        r3 = avx2_load_2x16(src, s, 11u);
        r4 = avx2_load_2x16(src, s, 12u);
        r5 = avx2_load_2x16(src, s, 13u);
        r6 = avx2_load_2x16(src, s, 14u);
        r7 = avx2_load_2x16(src, s, 15u);
        avx2_t8_s123(r0, r1, r2, r3, r4, r5, r6, r7);

        const __m256i t0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[0]));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lanes[0]  + s), _mm256_unpacklo_epi64(t0, r0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lanes[1]  + s), _mm256_unpackhi_epi64(t0, r0));
        const __m256i t1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[1]));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lanes[2]  + s), _mm256_unpacklo_epi64(t1, r1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lanes[3]  + s), _mm256_unpackhi_epi64(t1, r1));
        const __m256i t2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[2]));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lanes[4]  + s), _mm256_unpacklo_epi64(t2, r2));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lanes[5]  + s), _mm256_unpackhi_epi64(t2, r2));
        const __m256i t3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[3]));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lanes[6]  + s), _mm256_unpacklo_epi64(t3, r3));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lanes[7]  + s), _mm256_unpackhi_epi64(t3, r3));
        const __m256i t4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[4]));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lanes[8]  + s), _mm256_unpacklo_epi64(t4, r4));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lanes[9]  + s), _mm256_unpackhi_epi64(t4, r4));
        const __m256i t5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[5]));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lanes[10] + s), _mm256_unpacklo_epi64(t5, r5));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lanes[11] + s), _mm256_unpackhi_epi64(t5, r5));
        const __m256i t6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[6]));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lanes[12] + s), _mm256_unpacklo_epi64(t6, r6));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lanes[13] + s), _mm256_unpackhi_epi64(t6, r6));
        const __m256i t7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[7]));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lanes[14] + s), _mm256_unpacklo_epi64(t7, r7));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_lanes[15] + s), _mm256_unpackhi_epi64(t7, r7));
    }
    if (s + 16u <= n_stripes) {
        alignas(16) uint8_t top16[8][16];
        __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 0u) * 16u));
        __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 1u) * 16u));
        __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 2u) * 16u));
        __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 3u) * 16u));
        __m128i r4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 4u) * 16u));
        __m128i r5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 5u) * 16u));
        __m128i r6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 6u) * 16u));
        __m128i r7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 7u) * 16u));
        avx2_t8_s123_128(r0, r1, r2, r3, r4, r5, r6, r7);
        _mm_store_si128(reinterpret_cast<__m128i*>(top16[0]), r0);
        _mm_store_si128(reinterpret_cast<__m128i*>(top16[1]), r1);
        _mm_store_si128(reinterpret_cast<__m128i*>(top16[2]), r2);
        _mm_store_si128(reinterpret_cast<__m128i*>(top16[3]), r3);
        _mm_store_si128(reinterpret_cast<__m128i*>(top16[4]), r4);
        _mm_store_si128(reinterpret_cast<__m128i*>(top16[5]), r5);
        _mm_store_si128(reinterpret_cast<__m128i*>(top16[6]), r6);
        _mm_store_si128(reinterpret_cast<__m128i*>(top16[7]), r7);

        r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 8u)  * 16u));
        r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 9u)  * 16u));
        r2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 10u) * 16u));
        r3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 11u) * 16u));
        r4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 12u) * 16u));
        r5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 13u) * 16u));
        r6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 14u) * 16u));
        r7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 15u) * 16u));
        avx2_t8_s123_128(r0, r1, r2, r3, r4, r5, r6, r7);

        const __m128i t0 = _mm_load_si128(reinterpret_cast<const __m128i*>(top16[0]));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[0]  + s), _mm_unpacklo_epi64(t0, r0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[1]  + s), _mm_unpackhi_epi64(t0, r0));
        const __m128i t1 = _mm_load_si128(reinterpret_cast<const __m128i*>(top16[1]));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[2]  + s), _mm_unpacklo_epi64(t1, r1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[3]  + s), _mm_unpackhi_epi64(t1, r1));
        const __m128i t2 = _mm_load_si128(reinterpret_cast<const __m128i*>(top16[2]));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[4]  + s), _mm_unpacklo_epi64(t2, r2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[5]  + s), _mm_unpackhi_epi64(t2, r2));
        const __m128i t3 = _mm_load_si128(reinterpret_cast<const __m128i*>(top16[3]));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[6]  + s), _mm_unpacklo_epi64(t3, r3));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[7]  + s), _mm_unpackhi_epi64(t3, r3));
        const __m128i t4 = _mm_load_si128(reinterpret_cast<const __m128i*>(top16[4]));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[8]  + s), _mm_unpacklo_epi64(t4, r4));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[9]  + s), _mm_unpackhi_epi64(t4, r4));
        const __m128i t5 = _mm_load_si128(reinterpret_cast<const __m128i*>(top16[5]));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[10] + s), _mm_unpacklo_epi64(t5, r5));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[11] + s), _mm_unpackhi_epi64(t5, r5));
        const __m128i t6 = _mm_load_si128(reinterpret_cast<const __m128i*>(top16[6]));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[12] + s), _mm_unpacklo_epi64(t6, r6));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[13] + s), _mm_unpackhi_epi64(t6, r6));
        const __m128i t7 = _mm_load_si128(reinterpret_cast<const __m128i*>(top16[7]));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[14] + s), _mm_unpacklo_epi64(t7, r7));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_lanes[15] + s), _mm_unpackhi_epi64(t7, r7));
        s += 16u;
    }
    for (; s < n_stripes; ++s) {
        const uint8_t* const p = src + s * 16u;
        for (std::size_t lane = 0u; lane < 16u; ++lane) dst_lanes[lane][s] = p[lane];
    }
}

LYNX_NOINLINE void soa16_to_aos16_avx2(
    const uint8_t* const* src_lanes,
    uint8_t*              dst,
    std::size_t           n_stripes) noexcept {
    std::size_t s = 0u;
    alignas(32) uint8_t top[8][32];
    for (; s + 32u <= n_stripes; s += 32u) {
        __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lanes[0] + s));
        __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lanes[1] + s));
        __m256i r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lanes[2] + s));
        __m256i r3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lanes[3] + s));
        __m256i r4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lanes[4] + s));
        __m256i r5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lanes[5] + s));
        __m256i r6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lanes[6] + s));
        __m256i r7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lanes[7] + s));
        avx2_t8_s123(r0, r1, r2, r3, r4, r5, r6, r7);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[0]), r0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[1]), r1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[2]), r2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[3]), r3);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[4]), r4);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[5]), r5);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[6]), r6);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[7]), r7);

        r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lanes[8]  + s));
        r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lanes[9]  + s));
        r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lanes[10] + s));
        r3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lanes[11] + s));
        r4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lanes[12] + s));
        r5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lanes[13] + s));
        r6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lanes[14] + s));
        r7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_lanes[15] + s));
        avx2_t8_s123(r0, r1, r2, r3, r4, r5, r6, r7);

        const __m256i t0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[0]));
        avx2_store_2x16(dst, s, 0u,  _mm256_unpacklo_epi64(t0, r0));
        avx2_store_2x16(dst, s, 1u,  _mm256_unpackhi_epi64(t0, r0));
        const __m256i t1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[1]));
        avx2_store_2x16(dst, s, 2u,  _mm256_unpacklo_epi64(t1, r1));
        avx2_store_2x16(dst, s, 3u,  _mm256_unpackhi_epi64(t1, r1));
        const __m256i t2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[2]));
        avx2_store_2x16(dst, s, 4u,  _mm256_unpacklo_epi64(t2, r2));
        avx2_store_2x16(dst, s, 5u,  _mm256_unpackhi_epi64(t2, r2));
        const __m256i t3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[3]));
        avx2_store_2x16(dst, s, 6u,  _mm256_unpacklo_epi64(t3, r3));
        avx2_store_2x16(dst, s, 7u,  _mm256_unpackhi_epi64(t3, r3));
        const __m256i t4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[4]));
        avx2_store_2x16(dst, s, 8u,  _mm256_unpacklo_epi64(t4, r4));
        avx2_store_2x16(dst, s, 9u,  _mm256_unpackhi_epi64(t4, r4));
        const __m256i t5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[5]));
        avx2_store_2x16(dst, s, 10u, _mm256_unpacklo_epi64(t5, r5));
        avx2_store_2x16(dst, s, 11u, _mm256_unpackhi_epi64(t5, r5));
        const __m256i t6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[6]));
        avx2_store_2x16(dst, s, 12u, _mm256_unpacklo_epi64(t6, r6));
        avx2_store_2x16(dst, s, 13u, _mm256_unpackhi_epi64(t6, r6));
        const __m256i t7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[7]));
        avx2_store_2x16(dst, s, 14u, _mm256_unpacklo_epi64(t7, r7));
        avx2_store_2x16(dst, s, 15u, _mm256_unpackhi_epi64(t7, r7));
    }
    if (s + 16u <= n_stripes) {
        alignas(16) uint8_t top16[8][16];
        __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[0] + s));
        __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[1] + s));
        __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[2] + s));
        __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[3] + s));
        __m128i r4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[4] + s));
        __m128i r5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[5] + s));
        __m128i r6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[6] + s));
        __m128i r7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[7] + s));
        avx2_t8_s123_128(r0, r1, r2, r3, r4, r5, r6, r7);
        _mm_store_si128(reinterpret_cast<__m128i*>(top16[0]), r0);
        _mm_store_si128(reinterpret_cast<__m128i*>(top16[1]), r1);
        _mm_store_si128(reinterpret_cast<__m128i*>(top16[2]), r2);
        _mm_store_si128(reinterpret_cast<__m128i*>(top16[3]), r3);
        _mm_store_si128(reinterpret_cast<__m128i*>(top16[4]), r4);
        _mm_store_si128(reinterpret_cast<__m128i*>(top16[5]), r5);
        _mm_store_si128(reinterpret_cast<__m128i*>(top16[6]), r6);
        _mm_store_si128(reinterpret_cast<__m128i*>(top16[7]), r7);

        r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[8]  + s));
        r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[9]  + s));
        r2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[10] + s));
        r3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[11] + s));
        r4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[12] + s));
        r5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[13] + s));
        r6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[14] + s));
        r7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_lanes[15] + s));
        avx2_t8_s123_128(r0, r1, r2, r3, r4, r5, r6, r7);

        const __m128i t0 = _mm_load_si128(reinterpret_cast<const __m128i*>(top16[0]));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 0u)  * 16u), _mm_unpacklo_epi64(t0, r0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 1u)  * 16u), _mm_unpackhi_epi64(t0, r0));
        const __m128i t1 = _mm_load_si128(reinterpret_cast<const __m128i*>(top16[1]));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 2u)  * 16u), _mm_unpacklo_epi64(t1, r1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 3u)  * 16u), _mm_unpackhi_epi64(t1, r1));
        const __m128i t2 = _mm_load_si128(reinterpret_cast<const __m128i*>(top16[2]));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 4u)  * 16u), _mm_unpacklo_epi64(t2, r2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 5u)  * 16u), _mm_unpackhi_epi64(t2, r2));
        const __m128i t3 = _mm_load_si128(reinterpret_cast<const __m128i*>(top16[3]));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 6u)  * 16u), _mm_unpacklo_epi64(t3, r3));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 7u)  * 16u), _mm_unpackhi_epi64(t3, r3));
        const __m128i t4 = _mm_load_si128(reinterpret_cast<const __m128i*>(top16[4]));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 8u)  * 16u), _mm_unpacklo_epi64(t4, r4));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 9u)  * 16u), _mm_unpackhi_epi64(t4, r4));
        const __m128i t5 = _mm_load_si128(reinterpret_cast<const __m128i*>(top16[5]));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 10u) * 16u), _mm_unpacklo_epi64(t5, r5));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 11u) * 16u), _mm_unpackhi_epi64(t5, r5));
        const __m128i t6 = _mm_load_si128(reinterpret_cast<const __m128i*>(top16[6]));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 12u) * 16u), _mm_unpacklo_epi64(t6, r6));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 13u) * 16u), _mm_unpackhi_epi64(t6, r6));
        const __m128i t7 = _mm_load_si128(reinterpret_cast<const __m128i*>(top16[7]));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 14u) * 16u), _mm_unpacklo_epi64(t7, r7));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 15u) * 16u), _mm_unpackhi_epi64(t7, r7));
        s += 16u;
    }
    for (; s < n_stripes; ++s) {
        uint8_t* const p = dst + s * 16u;
        for (std::size_t lane = 0u; lane < 16u; ++lane) p[lane] = src_lanes[lane][s];
    }
}

namespace {

template <bool kFull>
inline __m256i avx2_t16_ld_tail(const uint8_t* p, std::size_t rem) noexcept {
    if constexpr (kFull) {
        (void)rem;
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    } else {
        alignas(32) uint8_t tmp[32] = {};
        std::memcpy(tmp, p, rem);
        return _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp));
    }
}

template <bool kFull>
inline void avx2_t16_st_tail(uint8_t* p, std::size_t rem, __m256i v) noexcept {
    if constexpr (kFull) {
        (void)rem;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
    } else {
        alignas(32) uint8_t tmp[32];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), v);
        std::memcpy(p, tmp, rem);
    }
}

struct T16AffTwiddlesAvx2 {
    uint8_t s0[8];
    uint8_t s1[4];
    uint8_t s2[2];
    uint8_t s3;
};

constexpr T16AffTwiddlesAvx2 kT16DataTwAvx2[4] = {
    {{0x10u, 0x12u, 0x14u, 0x16u, 0x18u, 0x1au, 0x1cu, 0x1eu}, {0x78u, 0x7eu, 0x64u, 0x62u}, {0x61u, 0x77u}, 0x0bu},
    {{0x20u, 0x22u, 0x24u, 0x26u, 0x28u, 0x2au, 0x2cu, 0x2eu}, {0xedu, 0xebu, 0xf1u, 0xf7u}, {0x26u, 0x30u}, 0xaeu},
    {{0x30u, 0x32u, 0x34u, 0x36u, 0x38u, 0x3au, 0x3cu, 0x3eu}, {0x95u, 0x93u, 0x89u, 0x8fu}, {0x47u, 0x51u}, 0xa5u},
    {{0x40u, 0x42u, 0x44u, 0x46u, 0x48u, 0x4au, 0x4cu, 0x4eu}, {0xb3u, 0xb5u, 0xafu, 0xa9u}, {0xb7u, 0xa1u}, 0x21u},
};

template <bool kFull, bool kFirstGroup>
LYNX_NOINLINE void avx2_t16_inv_group_strip(
    const uint8_t* const*    LYNX_RESTRICT dm,
    uint8_t                  (* LYNX_RESTRICT acc)[128],
    uint8_t                  (* LYNX_RESTRICT dx_acc)[128],
    const T16AffTwiddlesAvx2&              tw,
    std::size_t                            base_off,
    std::size_t                            strip_len,
    std::size_t                            tail_rem) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    #define LYNX_T16_LD(PTR) (((PTR) == nullptr) ? _mm256_setzero_si256() : avx2_t16_ld_tail<kFull>((PTR) + off, tail_rem))
    #define LYNX_AFF_INV_BF(A, B, C_U8) do { \
        (B) = _mm256_xor_si256((A), (B)); \
        (A) = _mm256_xor_si256((A), avx2_gf8_mul_vec256((B), avx2_load_lo256(C_U8), avx2_load_hi256(C_U8), m0f)); \
    } while (0)

    for (std::size_t s = 0u; s < strip_len; s += 32u) {
        const std::size_t off = base_off + s;
        __m256i x[16];
        for (std::size_t u = 0u; u < 16u; ++u) x[u] = LYNX_T16_LD(dm[u]);
        if (dx_acc != nullptr) {
            for (std::size_t u = 0u; u < 16u; ++u) {
                __m256i v = kFirstGroup ? x[u] : _mm256_xor_si256(x[u], _mm256_load_si256(reinterpret_cast<const __m256i*>(dx_acc[u] + s)));
                _mm256_store_si256(reinterpret_cast<__m256i*>(dx_acc[u] + s), v);
            }
        }
        LYNX_AFF_INV_BF(x[0],  x[1],  tw.s0[0]); LYNX_AFF_INV_BF(x[2],  x[3],  tw.s0[1]);
        LYNX_AFF_INV_BF(x[4],  x[5],  tw.s0[2]); LYNX_AFF_INV_BF(x[6],  x[7],  tw.s0[3]);
        LYNX_AFF_INV_BF(x[8],  x[9],  tw.s0[4]); LYNX_AFF_INV_BF(x[10], x[11], tw.s0[5]);
        LYNX_AFF_INV_BF(x[12], x[13], tw.s0[6]); LYNX_AFF_INV_BF(x[14], x[15], tw.s0[7]);
        LYNX_AFF_INV_BF(x[0],  x[2],  tw.s1[0]); LYNX_AFF_INV_BF(x[1],  x[3],  tw.s1[0]);
        LYNX_AFF_INV_BF(x[4],  x[6],  tw.s1[1]); LYNX_AFF_INV_BF(x[5],  x[7],  tw.s1[1]);
        LYNX_AFF_INV_BF(x[8],  x[10], tw.s1[2]); LYNX_AFF_INV_BF(x[9],  x[11], tw.s1[2]);
        LYNX_AFF_INV_BF(x[12], x[14], tw.s1[3]); LYNX_AFF_INV_BF(x[13], x[15], tw.s1[3]);
        LYNX_AFF_INV_BF(x[0],  x[4],  tw.s2[0]); LYNX_AFF_INV_BF(x[1],  x[5],  tw.s2[0]);
        LYNX_AFF_INV_BF(x[2],  x[6],  tw.s2[0]); LYNX_AFF_INV_BF(x[3],  x[7],  tw.s2[0]);
        LYNX_AFF_INV_BF(x[8],  x[12], tw.s2[1]); LYNX_AFF_INV_BF(x[9],  x[13], tw.s2[1]);
        LYNX_AFF_INV_BF(x[10], x[14], tw.s2[1]); LYNX_AFF_INV_BF(x[11], x[15], tw.s2[1]);
        LYNX_AFF_INV_BF(x[0],  x[8],  tw.s3);    LYNX_AFF_INV_BF(x[1],  x[9],  tw.s3);
        LYNX_AFF_INV_BF(x[2],  x[10], tw.s3);    LYNX_AFF_INV_BF(x[3],  x[11], tw.s3);
        LYNX_AFF_INV_BF(x[4],  x[12], tw.s3);    LYNX_AFF_INV_BF(x[5],  x[13], tw.s3);
        LYNX_AFF_INV_BF(x[6],  x[14], tw.s3);    LYNX_AFF_INV_BF(x[7],  x[15], tw.s3);
        for (std::size_t u = 0u; u < 16u; ++u) {
            __m256i v = kFirstGroup ? x[u] : _mm256_xor_si256(x[u], _mm256_load_si256(reinterpret_cast<const __m256i*>(acc[u] + s)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(acc[u] + s), v);
        }
    }
    #undef LYNX_AFF_INV_BF
    #undef LYNX_T16_LD
}

template <bool kFull>
LYNX_NOINLINE void avx2_t16_fwd_strip(
    const uint8_t         (* LYNX_RESTRICT acc)[128],
    const uint8_t         (* LYNX_RESTRICT dx_acc)[128],
    uint8_t* const*       LYNX_RESTRICT y_out,
    uint8_t* const*       LYNX_RESTRICT dxor_out,
    bool                               xor_diag_into_y,
    std::size_t                        base_off,
    std::size_t                        strip_len,
    std::size_t                        tail_rem) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    #define LYNX_T16_STU(PTR, V) avx2_t16_st_tail<kFull>((PTR) + off, tail_rem, (V))
    #define LYNX_AFF_FWD_BF(A, B, C_U8) do { \
        (A) = _mm256_xor_si256((A), avx2_gf8_mul_vec256((B), avx2_load_lo256(C_U8), avx2_load_hi256(C_U8), m0f)); \
        (B) = _mm256_xor_si256((A), (B)); \
    } while (0)
    #define LYNX_AFF_FWD_BF0(A, B) do { (B) = _mm256_xor_si256((A), (B)); } while (0)

    for (std::size_t s = 0u; s < strip_len; s += 32u) {
        const std::size_t off = base_off + s;
        __m256i x[16];
        for (std::size_t u = 0u; u < 16u; ++u) x[u] = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc[u] + s));
        LYNX_AFF_FWD_BF0(x[0], x[8]);  LYNX_AFF_FWD_BF0(x[1], x[9]);
        LYNX_AFF_FWD_BF0(x[2], x[10]); LYNX_AFF_FWD_BF0(x[3], x[11]);
        LYNX_AFF_FWD_BF0(x[4], x[12]); LYNX_AFF_FWD_BF0(x[5], x[13]);
        LYNX_AFF_FWD_BF0(x[6], x[14]); LYNX_AFF_FWD_BF0(x[7], x[15]);
        LYNX_AFF_FWD_BF0(x[0], x[4]);  LYNX_AFF_FWD_BF0(x[1], x[5]);
        LYNX_AFF_FWD_BF0(x[2], x[6]);  LYNX_AFF_FWD_BF0(x[3], x[7]);
        LYNX_AFF_FWD_BF(x[8],  x[12], 0x16u); LYNX_AFF_FWD_BF(x[9],  x[13], 0x16u);
        LYNX_AFF_FWD_BF(x[10], x[14], 0x16u); LYNX_AFF_FWD_BF(x[11], x[15], 0x16u);
        LYNX_AFF_FWD_BF0(x[0], x[2]);  LYNX_AFF_FWD_BF0(x[1], x[3]);
        LYNX_AFF_FWD_BF(x[4],  x[6],  0x06u); LYNX_AFF_FWD_BF(x[5],  x[7],  0x06u);
        LYNX_AFF_FWD_BF(x[8],  x[10], 0x1cu); LYNX_AFF_FWD_BF(x[9],  x[11], 0x1cu);
        LYNX_AFF_FWD_BF(x[12], x[14], 0x1au); LYNX_AFF_FWD_BF(x[13], x[15], 0x1au);
        LYNX_AFF_FWD_BF0(x[0], x[1]);
        LYNX_AFF_FWD_BF(x[2],  x[3],  0x02u); LYNX_AFF_FWD_BF(x[4],  x[5],  0x04u);
        LYNX_AFF_FWD_BF(x[6],  x[7],  0x06u); LYNX_AFF_FWD_BF(x[8],  x[9],  0x08u);
        LYNX_AFF_FWD_BF(x[10], x[11], 0x0au); LYNX_AFF_FWD_BF(x[12], x[13], 0x0cu);
        LYNX_AFF_FWD_BF(x[14], x[15], 0x0eu);
        if (dxor_out != nullptr) {
            for (std::size_t u = 0u; u < 16u; ++u) LYNX_T16_STU(dxor_out[u], _mm256_load_si256(reinterpret_cast<const __m256i*>(dx_acc[u] + s)));
        }
        if (xor_diag_into_y) {
            for (std::size_t u = 0u; u < 16u; ++u) x[u] = _mm256_xor_si256(x[u], _mm256_load_si256(reinterpret_cast<const __m256i*>(dx_acc[u] + s)));
        }
        for (std::size_t u = 0u; u < 16u; ++u) LYNX_T16_STU(y_out[u], x[u]);
    }
    #undef LYNX_AFF_FWD_BF0
    #undef LYNX_AFF_FWD_BF
    #undef LYNX_T16_STU
}

template <bool kFull, bool kInverse>
inline void avx2_dft15_pfa_step(
    const uint8_t* const* LYNX_RESTRICT in_p,
    uint8_t* const*       LYNX_RESTRICT out_p,
    std::size_t                        off,
    std::size_t                        rem) noexcept {
    const __m256i m0f    = _mm256_set1_epi8(0x0F);
    const __m256i lo_w1  = avx2_load_lo256(0xd6u), hi_w1  = avx2_load_hi256(0xd6u);
    const __m256i lo_w2  = avx2_load_lo256(0x4fu), hi_w2  = avx2_load_hi256(0x4fu);
    const __m256i lo_w3  = avx2_load_lo256(0x92u), hi_w3  = avx2_load_hi256(0x92u);
    const __m256i lo_w12 = avx2_load_lo256(0x99u), hi_w12 = avx2_load_hi256(0x99u);
    #define LYNX_PFA_LD(IDX) avx2_t16_ld_tail<kFull>((in_p[IDX]) + off, rem)
    #define LYNX_PFA_ST(IDX, V) avx2_t16_st_tail<kFull>((out_p[IDX]) + off, rem, (V))

    __m256i m00, m10, m20, m01, m11, m21, m02, m12, m22, m03, m13, m23, m04, m14, m24;
    #define LYNX_PFA3(I0, I1, I2, M0, M1, M2) do { \
        const __m256i a = LYNX_PFA_LD(I0), b = LYNX_PFA_LD(I1), c = LYNX_PFA_LD(I2); \
        const __m256i s_bc = _mm256_xor_si256(b, c); \
        (M0) = _mm256_xor_si256(a, s_bc); \
        (M1) = _mm256_xor_si256(_mm256_xor_si256(a, c), avx2_gf8_mul_vec256(s_bc, lo_w1, hi_w1, m0f)); \
        (M2) = _mm256_xor_si256((M1), s_bc); \
    } while (0)
    LYNX_PFA3(0u,  5u, 10u, m00, m10, m20);
    LYNX_PFA3(3u,  8u, 13u, m01, m11, m21);
    LYNX_PFA3(6u, 11u,  1u, m02, m12, m22);
    LYNX_PFA3(9u, 14u,  4u, m03, m13, m23);
    LYNX_PFA3(12u, 2u,  7u, m04, m14, m24);
    #undef LYNX_PFA3

    #define LYNX_PFA5(O0, O1, O2, O3, O4, IO0, IO1, IO2, IO3, IO4, X0, M1, M2, M3, M4) do { \
        const __m256i A1  = _mm256_xor_si256((M3), (M2)); \
        const __m256i A2  = _mm256_xor_si256((M4), (M2)); \
        const __m256i A0  = _mm256_xor_si256(_mm256_xor_si256((M1), (M4)), A1); \
        const __m256i a0l = _mm256_and_si256(A0, m0f); \
        const __m256i a0h = _mm256_and_si256(_mm256_srli_epi16(A0, 4), m0f); \
        const __m256i p0  = avx2_gf8_mul_nib256(a0l, a0h, lo_w1, hi_w1); \
        const __m256i p3  = avx2_gf8_mul_nib256(a0l, a0h, lo_w3, hi_w3); \
        const __m256i a1l = _mm256_and_si256(A1, m0f); \
        const __m256i a1h = _mm256_and_si256(_mm256_srli_epi16(A1, 4), m0f); \
        const __m256i p1  = avx2_gf8_mul_nib256(a1l, a1h, lo_w2, hi_w2); \
        const __m256i p2  = avx2_gf8_mul_nib256(_mm256_xor_si256(a0l, a1l), _mm256_xor_si256(a0h, a1h), lo_w12, hi_w12); \
        const __m256i p4  = avx2_gf8_mul_vec256(A2, lo_w1, hi_w1, m0f); \
        const __m256i y0  = _mm256_xor_si256((X0), A0); \
        const __m256i C1  = _mm256_xor_si256(A1, p0); \
        const __m256i C2  = _mm256_xor_si256(_mm256_xor_si256(A2, p2), _mm256_xor_si256(p0, p1)); \
        const __m256i z3  = _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256((M2), p3), p1), p4), (X0)); \
        const __m256i z1  = _mm256_xor_si256(C1, z3); \
        const __m256i z2  = _mm256_xor_si256(C2, z3); \
        const __m256i z0  = _mm256_xor_si256(A0, _mm256_xor_si256(_mm256_xor_si256(z1, z2), z3)); \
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
LYNX_NOINLINE void avx2_dft15_pfa_loop(
    const uint8_t* const in_p[15],
    uint8_t* const       out_p[15],
    std::size_t          bytes) noexcept {
    std::size_t off = 0u;
    for (; off + 32u <= bytes; off += 32u) avx2_dft15_pfa_step<true, kInverse>(in_p, out_p, off, 32u);
    if (off < bytes) avx2_dft15_pfa_step<false, kInverse>(in_p, out_p, off, bytes - off);
}

} // namespace

LYNX_NOINLINE void t16_cauchy145_avx2(
    const uint8_t* const data_in[64],
    uint8_t* const       y_out[16],
    uint8_t* const       dxor_out[16],
    bool                 xor_diag_into_y,
    std::size_t          bytes) noexcept {
    alignas(64) uint8_t acc_strip[16][128];
    alignas(64) uint8_t dx_strip[16][128];
    uint8_t (*dx_ptr)[128] = ((dxor_out != nullptr) || xor_diag_into_y) ? dx_strip : nullptr;
    std::size_t off = 0u;
    for (; off + 128u <= bytes; off += 128u) {
        avx2_t16_inv_group_strip<true, true>(data_in + 0u,  acc_strip, dx_ptr, kT16DataTwAvx2[0], off, 128u, 32u);
        avx2_t16_inv_group_strip<true, false>(data_in + 16u, acc_strip, dx_ptr, kT16DataTwAvx2[1], off, 128u, 32u);
        avx2_t16_inv_group_strip<true, false>(data_in + 32u, acc_strip, dx_ptr, kT16DataTwAvx2[2], off, 128u, 32u);
        avx2_t16_inv_group_strip<true, false>(data_in + 48u, acc_strip, dx_ptr, kT16DataTwAvx2[3], off, 128u, 32u);
        avx2_t16_fwd_strip<true>(acc_strip, dx_ptr, y_out, dxor_out, xor_diag_into_y, off, 128u, 32u);
    }
    const std::size_t full_rem = ((bytes - off) / 32u) * 32u;
    if (full_rem > 0u) {
        avx2_t16_inv_group_strip<true, true>(data_in + 0u,  acc_strip, dx_ptr, kT16DataTwAvx2[0], off, full_rem, 32u);
        avx2_t16_inv_group_strip<true, false>(data_in + 16u, acc_strip, dx_ptr, kT16DataTwAvx2[1], off, full_rem, 32u);
        avx2_t16_inv_group_strip<true, false>(data_in + 32u, acc_strip, dx_ptr, kT16DataTwAvx2[2], off, full_rem, 32u);
        avx2_t16_inv_group_strip<true, false>(data_in + 48u, acc_strip, dx_ptr, kT16DataTwAvx2[3], off, full_rem, 32u);
        avx2_t16_fwd_strip<true>(acc_strip, dx_ptr, y_out, dxor_out, xor_diag_into_y, off, full_rem, 32u);
        off += full_rem;
    }
    if (off < bytes) {
        const std::size_t rem = bytes - off;
        avx2_t16_inv_group_strip<false, true>(data_in + 0u,  acc_strip, dx_ptr, kT16DataTwAvx2[0], off, 32u, rem);
        avx2_t16_inv_group_strip<false, false>(data_in + 16u, acc_strip, dx_ptr, kT16DataTwAvx2[1], off, 32u, rem);
        avx2_t16_inv_group_strip<false, false>(data_in + 32u, acc_strip, dx_ptr, kT16DataTwAvx2[2], off, 32u, rem);
        avx2_t16_inv_group_strip<false, false>(data_in + 48u, acc_strip, dx_ptr, kT16DataTwAvx2[3], off, 32u, rem);
        avx2_t16_fwd_strip<false>(acc_strip, dx_ptr, y_out, dxor_out, xor_diag_into_y, off, 32u, rem);
    }
}

LYNX_NOINLINE void dft15_pfa_avx2(
    bool                 inverse,
    const uint8_t* const in_p[15],
    uint8_t* const       out_p[15],
    std::size_t          bytes) noexcept {
    if (inverse) avx2_dft15_pfa_loop<true>(in_p, out_p, bytes);
    else         avx2_dft15_pfa_loop<false>(in_p, out_p, bytes);
}

LYNX_NOINLINE void e16_mul_gamma_aos_avx2(
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    const __m128i lo128  = avx2_load_lo128(kE16PolyC0), hi128 = avx2_load_hi128(kE16PolyC0);
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    const __m128i sb0_1  = _mm_setr_epi8(15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i sb13_1 = _mm_setr_epi8(-1, 15, -1, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i lo256  = _mm256_broadcastsi128_si256(lo128), hi256 = _mm256_broadcastsi128_si256(hi128);
    const __m256i m0f256 = _mm256_set1_epi8(0x0F);
    const __m256i sb0_2  = _mm256_broadcastsi128_si256(sb0_1), sb13_2 = _mm256_broadcastsi128_si256(sb13_1);
    std::size_t off = 0u;
    for (; off + 32u <= bytes; off += 32u) {
        const __m256i a   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
        const __m256i p06 = avx2_gf8_mul_vec256(a, lo256, hi256, m0f256);
        const __m256i t0  = _mm256_shuffle_epi8(p06, sb0_2);
        const __m256i t13 = _mm256_shuffle_epi8(a,   sb13_2);
        const __m256i s   = _mm256_bslli_epi128(a, 1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), _mm256_xor_si256(_mm256_xor_si256(a, s), _mm256_xor_si256(t0, t13)));
    }
    for (; off + 16u <= bytes; off += 16u) {
        const __m128i a   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off));
        const __m128i p06 = avx2_gf8_mul_vec128(a, lo128, hi128, m0f128);
        const __m128i t0  = _mm_shuffle_epi8(p06, sb0_1);
        const __m128i t13 = _mm_shuffle_epi8(a,   sb13_1);
        const __m128i s   = _mm_bslli_si128(a, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off), _mm_xor_si128(_mm_xor_si128(a, s), _mm_xor_si128(t0, t13)));
    }
}

LYNX_NOINLINE void e16_mul_gamma_inv_aos_avx2(
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    const __m128i lo128  = avx2_load_lo128(kE16Inv07), hi128 = avx2_load_hi128(kE16Inv07);
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    const __m128i sh128  = _mm_setr_epi8(0, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i lo256  = _mm256_broadcastsi128_si256(lo128), hi256 = _mm256_broadcastsi128_si256(hi128);
    const __m256i m0f256 = _mm256_set1_epi8(0x0F), sh256 = _mm256_broadcastsi128_si256(sh128);
    std::size_t off = 0u;
    for (; off + 32u <= bytes; off += 32u) {
        const __m256i a  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
        const __m256i x1 = _mm256_xor_si256(a,  _mm256_bsrli_epi128(a,  8));
        const __m256i x2 = _mm256_xor_si256(x1, _mm256_bsrli_epi128(x1, 4));
        const __m256i x3 = _mm256_xor_si256(x2, _mm256_bsrli_epi128(x2, 2));
        const __m256i x4 = _mm256_xor_si256(x3, _mm256_bsrli_epi128(x3, 1));
        const __m256i S  = _mm256_bsrli_epi128(x4, 1);
        const __m256i bv = _mm256_shuffle_epi8(avx2_gf8_mul_vec256(x4, lo256, hi256, m0f256), sh256);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), _mm256_xor_si256(S, bv));
    }
    for (; off + 16u <= bytes; off += 16u) {
        const __m128i a  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off));
        const __m128i x1 = _mm_xor_si128(a,  _mm_bsrli_si128(a,  8));
        const __m128i x2 = _mm_xor_si128(x1, _mm_bsrli_si128(x1, 4));
        const __m128i x3 = _mm_xor_si128(x2, _mm_bsrli_si128(x2, 2));
        const __m128i x4 = _mm_xor_si128(x3, _mm_bsrli_si128(x3, 1));
        const __m128i S  = _mm_bsrli_si128(x4, 1);
        const __m128i bv = _mm_shuffle_epi8(avx2_gf8_mul_vec128(x4, lo128, hi128, m0f128), sh128);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off), _mm_xor_si128(S, bv));
    }
}

LYNX_NOINLINE void e16_mul_z_inv_aos_avx2(
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    const __m128i lo128  = avx2_load_lo128(kE16Inv06), hi128 = avx2_load_hi128(kE16Inv06);
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    const __m128i sh128  = _mm_setr_epi8(0, -1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0);
    const __m256i lo256  = _mm256_broadcastsi128_si256(lo128), hi256 = _mm256_broadcastsi128_si256(hi128);
    const __m256i m0f256 = _mm256_set1_epi8(0x0F), sh256 = _mm256_broadcastsi128_si256(sh128);
    std::size_t off = 0u;
    for (; off + 32u <= bytes; off += 32u) {
        const __m256i a  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
        const __m256i bv = _mm256_shuffle_epi8(avx2_gf8_mul_vec256(a, lo256, hi256, m0f256), sh256);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), _mm256_xor_si256(_mm256_bsrli_epi128(a, 1), bv));
    }
    for (; off + 16u <= bytes; off += 16u) {
        const __m128i a  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off));
        const __m128i bv = _mm_shuffle_epi8(avx2_gf8_mul_vec128(a, lo128, hi128, m0f128), sh128);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off), _mm_xor_si128(_mm_bsrli_si128(a, 1), bv));
    }
}


LYNX_NOINLINE void moore64_ag_sub_avx2(
    bool                 use_15_scale,
    const uint8_t* const in_ev[8],
    const uint8_t* const in_od[8],
    uint8_t* const       out8[8],
    std::size_t          bytes) noexcept {
    alignas(64) static constexpr uint8_t kZero32[32] = {};
    const __m256i m0f   = _mm256_set1_epi8(0x0F);
    const __m256i lo_0c = _mm256_broadcastsi128_si256(avx2_load_lo128(0x0Au));
    const __m256i hi_0c = _mm256_broadcastsi128_si256(avx2_load_hi128(0x0Au));
    const __m256i lo_50 = _mm256_broadcastsi128_si256(avx2_load_lo128(0x44u));
    const __m256i hi_50 = _mm256_broadcastsi128_si256(avx2_load_hi128(0x44u));
    const __m256i lo_bc = _mm256_broadcastsi128_si256(avx2_load_lo128(0xD7u));
    const __m256i hi_bc = _mm256_broadcastsi128_si256(avx2_load_hi128(0xD7u));

    std::size_t off = 0u;
    if (use_15_scale) {
        const __m256i lo_5c = _mm256_broadcastsi128_si256(avx2_load_lo128(0x4Eu));
        const __m256i hi_5c = _mm256_broadcastsi128_si256(avx2_load_hi128(0x4Eu));
        const __m256i lo_b0 = _mm256_broadcastsi128_si256(avx2_load_lo128(0xDDu));
        const __m256i hi_b0 = _mm256_broadcastsi128_si256(avx2_load_hi128(0xDDu));
        const __m256i lo_e0 = _mm256_broadcastsi128_si256(avx2_load_lo128(0x99u));
        const __m256i hi_e0 = _mm256_broadcastsi128_si256(avx2_load_hi128(0x99u));
        for (; off + 32u <= bytes; off += 32u) {
            const __m256i e0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_ev[0] ? (in_ev[0] + off) : kZero32));
            const __m256i e1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_ev[1] ? (in_ev[1] + off) : kZero32));
            const __m256i e2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_ev[2] ? (in_ev[2] + off) : kZero32));
            const __m256i e3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_ev[3] ? (in_ev[3] + off) : kZero32));
            const __m256i e4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_ev[4] ? (in_ev[4] + off) : kZero32));
            const __m256i e5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_ev[5] ? (in_ev[5] + off) : kZero32));
            const __m256i e6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_ev[6] ? (in_ev[6] + off) : kZero32));
            const __m256i e7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_ev[7] ? (in_ev[7] + off) : kZero32));

            const __m256i p34 = _mm256_xor_si256(e3, e4);
            const __m256i p67 = _mm256_xor_si256(e6, e7);
            const __m256i p12 = _mm256_xor_si256(e1, e2);
            const __m256i p03 = _mm256_xor_si256(e0, e3);
            const __m256i p56 = _mm256_xor_si256(e5, e6);
            const __m256i p14 = _mm256_xor_si256(e1, e4);
            const __m256i ms2 = _mm256_xor_si256(p03, e5);
            const __m256i p03127 = _mm256_xor_si256(_mm256_xor_si256(p03, p12), e7);
            const __m256i t_mid = _mm256_xor_si256(
                avx2_gf8_mul_vec256(_mm256_xor_si256(_mm256_xor_si256(p14, e5), e7), lo_bc, hi_bc, m0f),
                avx2_gf8_mul_vec256(_mm256_xor_si256(e2, p56), lo_50, hi_50, m0f));

            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out8[0] + off),
                                _mm256_xor_si256(_mm256_xor_si256(p03127, e4), p56));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out8[2] + off),
                                _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(e3, p67), t_mid),
                                                 avx2_gf8_mul_vec256(_mm256_xor_si256(_mm256_xor_si256(ms2, e1), p67), lo_5c, hi_5c, m0f)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out8[4] + off),
                                _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(p14, e3), p56), t_mid),
                                                 avx2_gf8_mul_vec256(p03127, lo_e0, hi_e0, m0f)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out8[6] + off),
                                _mm256_xor_si256(_mm256_xor_si256(p34,
                                                 avx2_gf8_mul_vec256(_mm256_xor_si256(p12, p67), lo_0c, hi_0c, m0f)),
                                                 _mm256_xor_si256(avx2_gf8_mul_vec256(ms2, lo_50, hi_50, m0f),
                                                 avx2_gf8_mul_vec256(_mm256_xor_si256(_mm256_xor_si256(e1, e3), e6), lo_bc, hi_bc, m0f))));
        }
        for (std::size_t j = 0u; j + 32u <= bytes; j += 32u) {
            const __m256i o0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_od[0] ? (in_od[0] + j) : kZero32));
            const __m256i o1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_od[1] ? (in_od[1] + j) : kZero32));
            const __m256i o2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_od[2] ? (in_od[2] + j) : kZero32));
            const __m256i o3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_od[3] ? (in_od[3] + j) : kZero32));
            const __m256i o4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_od[4] ? (in_od[4] + j) : kZero32));
            const __m256i o5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_od[5] ? (in_od[5] + j) : kZero32));
            const __m256i o6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_od[6] ? (in_od[6] + j) : kZero32));
            const __m256i o7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_od[7] ? (in_od[7] + j) : kZero32));

            const __m256i q03   = _mm256_xor_si256(o0, o3);
            const __m256i q25   = _mm256_xor_si256(o2, o5);
            const __m256i q0235 = _mm256_xor_si256(q03, q25);
            const __m256i q_s0  = _mm256_xor_si256(q0235, o6);
            const __m256i q17   = _mm256_xor_si256(o1, o7);
            const __m256i q26   = _mm256_xor_si256(o2, o6);
            const __m256i q47   = _mm256_xor_si256(o4, o7);
            const __m256i q_s67 = _mm256_xor_si256(q17, q25);
            const __m256i s67_lo = _mm256_and_si256(q_s67, m0f);
            const __m256i s67_hi = _mm256_and_si256(_mm256_srli_epi16(q_s67, 4), m0f);

            const __m256i t_0011 = avx2_gf8_mul_vec256(q_s0, lo_0c, hi_0c, m0f);
            const __m256i t_0111 = avx2_gf8_mul_vec256(_mm256_xor_si256(_mm256_xor_si256(q03, q47), _mm256_xor_si256(o1, o6)), lo_bc, hi_bc, m0f);
            const __m256i t_1001 = avx2_gf8_mul_vec256(q0235, lo_50, hi_50, m0f);
            const __m256i t_1010 = avx2_gf8_mul_vec256(_mm256_xor_si256(_mm256_xor_si256(o0, q26), q47), lo_bc, hi_bc, m0f);
            const __m256i t_1011 = _mm256_xor_si256(
                avx2_gf8_mul_vec256(_mm256_xor_si256(q17, q26), lo_5c, hi_5c, m0f),
                avx2_gf8_mul_vec256(q17, lo_b0, hi_b0, m0f));
            const __m256i t_all3 = _mm256_xor_si256(_mm256_xor_si256(t_0011, t_0111), t_1011);

            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out8[1] + j),
                                _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(o0, q47), _mm256_xor_si256(t_all3, t_1001)),
                                                 _mm256_xor_si256(_mm256_shuffle_epi8(lo_0c, s67_lo), _mm256_shuffle_epi8(hi_0c, s67_hi))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out8[3] + j),
                                _mm256_xor_si256(_mm256_xor_si256(o2, q47), _mm256_xor_si256(t_all3, t_1010)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out8[5] + j),
                                _mm256_xor_si256(q_s0, t_0111));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out8[7] + j),
                                _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(o1, o3), _mm256_xor_si256(q47, t_1011)),
                                                 _mm256_xor_si256(_mm256_xor_si256(t_1001, t_1010),
                                                                  _mm256_xor_si256(_mm256_shuffle_epi8(lo_e0, s67_lo), _mm256_shuffle_epi8(hi_e0, s67_hi)))));
        }
    } else {
        for (; off + 32u <= bytes; off += 32u) {
            const __m256i e0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_ev[0] ? (in_ev[0] + off) : kZero32));
            const __m256i e1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_ev[1] ? (in_ev[1] + off) : kZero32));
            const __m256i e2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_ev[2] ? (in_ev[2] + off) : kZero32));
            const __m256i e3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_ev[3] ? (in_ev[3] + off) : kZero32));
            const __m256i e4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_ev[4] ? (in_ev[4] + off) : kZero32));
            const __m256i e5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_ev[5] ? (in_ev[5] + off) : kZero32));
            const __m256i e6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_ev[6] ? (in_ev[6] + off) : kZero32));
            const __m256i e7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_ev[7] ? (in_ev[7] + off) : kZero32));

            const __m256i p03 = _mm256_xor_si256(e0, e3);
            const __m256i p12 = _mm256_xor_si256(e1, e2);
            const __m256i p67 = _mm256_xor_si256(e6, e7);
            const __m256i p45 = _mm256_xor_si256(e4, e5);
            const __m256i ma  = _mm256_xor_si256(_mm256_xor_si256(p03, e1), _mm256_xor_si256(e5, p67));
            const __m256i mb  = _mm256_xor_si256(_mm256_xor_si256(p03, p12), e7);
            const __m256i ma_lo = _mm256_and_si256(ma, m0f), ma_hi = _mm256_and_si256(_mm256_srli_epi16(ma, 4), m0f);
            const __m256i mb_lo = _mm256_and_si256(mb, m0f), mb_hi = _mm256_and_si256(_mm256_srli_epi16(mb, 4), m0f);

            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out8[0] + off),
                                _mm256_xor_si256(_mm256_xor_si256(p03, p12), _mm256_xor_si256(p45, p67)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out8[2] + off),
                                _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(e3, p67),
                                                 _mm256_xor_si256(_mm256_shuffle_epi8(lo_0c, ma_lo), _mm256_shuffle_epi8(hi_0c, ma_hi))),
                                                 _mm256_xor_si256(_mm256_xor_si256(_mm256_shuffle_epi8(lo_50, mb_lo), _mm256_shuffle_epi8(hi_50, mb_hi)),
                                                 avx2_gf8_mul_vec256(_mm256_xor_si256(_mm256_xor_si256(e1, p45), e7), lo_bc, hi_bc, m0f))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out8[4] + off),
                                _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(e1, e3), _mm256_xor_si256(p45, e6)),
                                                 _mm256_xor_si256(_mm256_shuffle_epi8(lo_50, ma_lo), _mm256_shuffle_epi8(hi_50, ma_hi))),
                                                 _mm256_xor_si256(_mm256_xor_si256(_mm256_shuffle_epi8(lo_0c, mb_lo), _mm256_shuffle_epi8(hi_0c, mb_hi)),
                                                 avx2_gf8_mul_vec256(_mm256_xor_si256(_mm256_xor_si256(p03, e2), p45), lo_bc, hi_bc, m0f))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out8[6] + off),
                                _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(e3, e4),
                                                 avx2_gf8_mul_vec256(_mm256_xor_si256(p12, p67), lo_0c, hi_0c, m0f)),
                                                 _mm256_xor_si256(avx2_gf8_mul_vec256(_mm256_xor_si256(p03, e5), lo_50, hi_50, m0f),
                                                 avx2_gf8_mul_vec256(_mm256_xor_si256(_mm256_xor_si256(e1, e3), e6), lo_bc, hi_bc, m0f))));
        }
        for (std::size_t j = 0u; j + 32u <= bytes; j += 32u) {
            const __m256i o0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_od[0] ? (in_od[0] + j) : kZero32));
            const __m256i o1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_od[1] ? (in_od[1] + j) : kZero32));
            const __m256i o2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_od[2] ? (in_od[2] + j) : kZero32));
            const __m256i o3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_od[3] ? (in_od[3] + j) : kZero32));
            const __m256i o4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_od[4] ? (in_od[4] + j) : kZero32));
            const __m256i o5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_od[5] ? (in_od[5] + j) : kZero32));
            const __m256i o6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_od[6] ? (in_od[6] + j) : kZero32));
            const __m256i o7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in_od[7] ? (in_od[7] + j) : kZero32));

            const __m256i q03 = _mm256_xor_si256(o0, o3);
            const __m256i q12 = _mm256_xor_si256(o1, o2);
            const __m256i q47 = _mm256_xor_si256(o4, o7);
            const __m256i q56 = _mm256_xor_si256(o5, o6);

            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out8[1] + j),
                                _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(o0, q47),
                                                 avx2_gf8_mul_vec256(_mm256_xor_si256(_mm256_xor_si256(q03, q12), o7), lo_0c, hi_0c, m0f)),
                                                 _mm256_xor_si256(avx2_gf8_mul_vec256(_mm256_xor_si256(_mm256_xor_si256(q03, o1), _mm256_xor_si256(q56, o7)), lo_50, hi_50, m0f),
                                                 avx2_gf8_mul_vec256(_mm256_xor_si256(_mm256_xor_si256(q03, o4), o6), lo_bc, hi_bc, m0f))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out8[3] + j),
                                _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(o2, q47),
                                                 avx2_gf8_mul_vec256(_mm256_xor_si256(q03, o5), lo_0c, hi_0c, m0f)),
                                                 _mm256_xor_si256(avx2_gf8_mul_vec256(_mm256_xor_si256(q12, _mm256_xor_si256(o6, o7)), lo_50, hi_50, m0f),
                                                 avx2_gf8_mul_vec256(_mm256_xor_si256(_mm256_xor_si256(o2, o3), o7), lo_bc, hi_bc, m0f))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out8[5] + j),
                                _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(q03, o2), q56),
                                                 avx2_gf8_mul_vec256(_mm256_xor_si256(_mm256_xor_si256(q03, q47), _mm256_xor_si256(o1, o6)), lo_bc, hi_bc, m0f)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out8[7] + j),
                                _mm256_xor_si256(_mm256_xor_si256(_mm256_xor_si256(o1, o3), q47),
                                                 _mm256_xor_si256(avx2_gf8_mul_vec256(_mm256_xor_si256(_mm256_xor_si256(o1, q56), o7), lo_0c, hi_0c, m0f),
                                                 _mm256_xor_si256(avx2_gf8_mul_vec256(_mm256_xor_si256(_mm256_xor_si256(q03, o2), o6), lo_50, hi_50, m0f),
                                                 avx2_gf8_mul_vec256(_mm256_xor_si256(_mm256_xor_si256(o0, q47), q56), lo_bc, hi_bc, m0f)))));
        }
    }
    if (off < bytes) {
        const uint8_t* te[8];
        const uint8_t* to[8];
        uint8_t* tout[8];
        for (uint32_t k = 0u; k < 8u; ++k) {
            te[k]   = in_ev[k] ? (in_ev[k] + off) : nullptr;
            to[k]   = in_od[k] ? (in_od[k] + off) : nullptr;
            tout[k] = out8[k] + off;
        }
        moore64_ag_sub_ssse3(use_15_scale, te, to, tout, bytes - off);
    }
}

LYNX_NOINLINE void frob16_conj136_prep_avx2(
    const uint8_t* const in32[32],
    const uint8_t        pair_x[16],
    const uint8_t        pair_y[16],
    uint8_t* const       local_parities[4],
    std::size_t          loc_off,
    uint8_t* const       uv_buf[32],
    std::size_t          bytes) noexcept {
    const __m256i m0f    = _mm256_set1_epi8(0x0F);
    const __m256i lo_20  = _mm256_broadcastsi128_si256(avx2_load_lo128(0x20u));
    const __m256i hi_20  = _mm256_broadcastsi128_si256(avx2_load_hi128(0x20u));
    const __m256i m_lo16 = _mm256_set1_epi16(0x00FF);
    const __m256i m_hi16 = _mm256_set1_epi16(static_cast<short>(0xFF00));

    std::size_t off = 0u;
    for (; off + 32u <= bytes; off += 32u) {
        for (uint32_t g = 0u; g < 4u; ++g) {
            __m256i loc_g = _mm256_setzero_si256();
            for (uint32_t c = 0u; c < 2u; ++c) {
                const uint32_t p0 = 4u * g + 2u * c;
                const uint32_t p1 = p0 + 1u;
                const __m256i xa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in32[pair_x[p0]] + off));
                const __m256i ya = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in32[pair_y[p0]] + off));
                const __m256i xb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in32[pair_x[p1]] + off));
                const __m256i yb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in32[pair_y[p1]] + off));

                const __m256i ua = _mm256_xor_si256(xa, ya);
                const __m256i ub = _mm256_xor_si256(xb, yb);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(uv_buf[p0] + off), ua);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(uv_buf[p1] + off), ub);
                loc_g = _mm256_xor_si256(loc_g, _mm256_xor_si256(ua, ub));

                const __m256i s1_ab = _mm256_xor_si256(_mm256_srli_epi16(ua, 8), _mm256_and_si256(ub, m_hi16));
                const __m256i t1_ab = avx2_gf8_mul_vec256(s1_ab, lo_20, hi_20, m0f);

                const __m256i va = _mm256_xor_si256(
                    _mm256_and_si256(_mm256_xor_si256(ya, t1_ab), m_lo16),
                    _mm256_and_si256(_mm256_xor_si256(xa, _mm256_slli_epi16(ua, 8)), m_hi16));
                const __m256i vb = _mm256_xor_si256(
                    _mm256_and_si256(_mm256_xor_si256(yb, _mm256_srli_epi16(t1_ab, 8)), m_lo16),
                    _mm256_and_si256(_mm256_xor_si256(xb, _mm256_slli_epi16(ub, 8)), m_hi16));

                _mm256_storeu_si256(reinterpret_cast<__m256i*>(uv_buf[16u + p0] + off), va);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(uv_buf[16u + p1] + off), vb);
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(local_parities[g] + loc_off + off), loc_g);
        }
    }
    if (off < bytes) {
        const uint8_t* ti[32];
        uint8_t* tuv[32];
        for (uint32_t d = 0u; d < 32u; ++d) {
            ti[d]  = in32[d] + off;
            tuv[d] = uv_buf[d] + off;
        }
        frob16_conj136_prep_ssse3(ti, pair_x, pair_y, local_parities, loc_off + off, tuv, bytes - off);
    }
}


LYNX_NOINLINE void gf8_lrc_fused_encode_avx2(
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
    constexpr std::size_t kStrip = 4096u;
    for (std::size_t strip_off = 0u; strip_off < bytes; strip_off += kStrip) {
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
                for (std::size_t c = 0u; c < cb; ++c) {
                    g_srcs[c] = data_in[col + c] + strip_off;
                    for (std::size_t r = 0u; r < rows; ++r) {
                        g_mat[r * cb + c] = matrix[r * total_k + col + c];
                    }
                }
                xor_multi_region_avx2(local_out[g] + strip_off, g_srcs, cb, len, s > 0u);
                if (rows > 0u) {
                    gf8_matvec_avx2(g_mat, rows, cb, g_srcs, g_outs, len, acc_glob);
                }
                col += cb;
                acc_glob = true;
            }
        }
    }
}


namespace {

inline void avx2_wire32_transpose_in(const uint8_t* src, uint8_t* dst, std::size_t pitch) noexcept {
    static constexpr uint8_t kRev4[16] = {0,8,4,12,2,10,6,14,1,9,5,13,3,11,7,15};
    __m256i x[16];
    for (int j = 0; j < 16; ++j) x[j] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + j * 32));
    for (int b = 0; b < 16; b += 2) { __m256i a = x[b]; x[b] = _mm256_unpacklo_epi8(a, x[b+1]); x[b+1] = _mm256_unpackhi_epi8(a, x[b+1]); }
    for (int b = 0; b < 16; b += 4) for (int o = 0; o < 2; ++o) { __m256i a = x[b+o]; x[b+o] = _mm256_unpacklo_epi16(a, x[b+o+2]); x[b+o+2] = _mm256_unpackhi_epi16(a, x[b+o+2]); }
    for (int b = 0; b < 16; b += 8) for (int o = 0; o < 4; ++o) { __m256i a = x[b+o]; x[b+o] = _mm256_unpacklo_epi32(a, x[b+o+4]); x[b+o+4] = _mm256_unpackhi_epi32(a, x[b+o+4]); }
    for (int o = 0; o < 8; ++o) { __m256i a = x[o]; x[o] = _mm256_unpacklo_epi64(a, x[o+8]); x[o+8] = _mm256_unpackhi_epi64(a, x[o+8]); }
    for (int o = 0; o < 8; ++o) x[o] = _mm256_xor_si256(x[o], x[o+8]);
    for (int b = 0; b < 16; b += 8) for (int o = 0; o < 4; ++o) x[b+o] = _mm256_xor_si256(x[b+o], x[b+o+4]);
    for (int b = 0; b < 16; b += 4) for (int o = 0; o < 2; ++o) x[b+o] = _mm256_xor_si256(x[b+o], x[b+o+2]);
    for (int b = 0; b < 16; b += 2) x[b] = _mm256_xor_si256(x[b], x[b+1]);
    for (int h = 0; h < 16; ++h) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + static_cast<std::size_t>(h) * pitch), x[kRev4[h]]);
}

inline void avx2_wire32_transpose_out(const uint8_t* src, uint8_t* dst, std::size_t pitch) noexcept {
    static constexpr uint8_t kRev4[16] = {0,8,4,12,2,10,6,14,1,9,5,13,3,11,7,15};
    __m256i x[16];
    for (int h = 0; h < 16; ++h) x[h] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + static_cast<std::size_t>(h) * pitch));
    for (int b = 0; b < 16; b += 2) x[b] = _mm256_xor_si256(x[b], x[b+1]);
    for (int b = 0; b < 16; b += 4) for (int o = 0; o < 2; ++o) x[b+o] = _mm256_xor_si256(x[b+o], x[b+o+2]);
    for (int b = 0; b < 16; b += 8) for (int o = 0; o < 4; ++o) x[b+o] = _mm256_xor_si256(x[b+o], x[b+o+4]);
    for (int o = 0; o < 8; ++o) x[o] = _mm256_xor_si256(x[o], x[o+8]);
    for (int b = 0; b < 16; b += 2) { __m256i a = x[b]; x[b] = _mm256_unpacklo_epi8(a, x[b+1]); x[b+1] = _mm256_unpackhi_epi8(a, x[b+1]); }
    for (int b = 0; b < 16; b += 4) for (int o = 0; o < 2; ++o) { __m256i a = x[b+o]; x[b+o] = _mm256_unpacklo_epi16(a, x[b+o+2]); x[b+o+2] = _mm256_unpackhi_epi16(a, x[b+o+2]); }
    for (int b = 0; b < 16; b += 8) for (int o = 0; o < 4; ++o) { __m256i a = x[b+o]; x[b+o] = _mm256_unpacklo_epi32(a, x[b+o+4]); x[b+o+4] = _mm256_unpackhi_epi32(a, x[b+o+4]); }
    for (int o = 0; o < 8; ++o) { __m256i a = x[o]; x[o] = _mm256_unpacklo_epi64(a, x[o+8]); x[o+8] = _mm256_unpackhi_epi64(a, x[o+8]); }
    for (int j = 0; j < 16; ++j) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + j * 32), x[kRev4[j]]);
}

LYNX_NOINLINE void avx2_wire32_step(
    uint32_t       dim,
    const uint8_t* B,
    const uint8_t* x,
    const uint8_t* rhs,
    uint8_t*       out,
    const uint8_t* extra) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    for (uint32_t j = 0u; j < dim; j += 2u) {
        const uint32_t c_cnt = (dim - j >= 2u) ? 2u : 1u;
        for (uint32_t i = 0u; i < dim; i += 2u) {
            const uint32_t r_cnt = (dim - i >= 2u) ? 2u : 1u;
            __m256i y00 = _mm256_setzero_si256(), y01 = _mm256_setzero_si256();
            __m256i y10 = _mm256_setzero_si256(), y11 = _mm256_setzero_si256();
            const std::size_t a00 = static_cast<std::size_t>(i * dim + j) * 32u;
            const std::size_t a01 = static_cast<std::size_t>(i * dim + j + 1u) * 32u;
            const std::size_t a10 = static_cast<std::size_t>((i + 1u) * dim + j) * 32u;
            const std::size_t a11 = static_cast<std::size_t>((i + 1u) * dim + j + 1u) * 32u;
            if (rhs != nullptr) {
                y00 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs + a00));
                if (c_cnt == 2u) y01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs + a01));
                if (r_cnt == 2u) {
                    y10 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs + a10));
                    if (c_cnt == 2u) y11 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rhs + a11));
                }
            }
            if (extra != nullptr) {
                y00 = _mm256_xor_si256(y00, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(extra + a00)));
                if (c_cnt == 2u) y01 = _mm256_xor_si256(y01, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(extra + a01)));
                if (r_cnt == 2u) {
                    y10 = _mm256_xor_si256(y10, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(extra + a10)));
                    if (c_cnt == 2u) y11 = _mm256_xor_si256(y11, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(extra + a11)));
                }
            }
            for (uint32_t k = 0u; k < dim; ++k) {
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + static_cast<std::size_t>(j * dim + k) * 32u));
                const __m256i x0l = _mm256_and_si256(x0, m0f), x0h = _mm256_and_si256(_mm256_srli_epi16(x0, 4), m0f);
                __m256i x1l = _mm256_setzero_si256(), x1h = _mm256_setzero_si256();
                if (c_cnt == 2u) {
                    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + static_cast<std::size_t>((j + 1u) * dim + k) * 32u));
                    x1l = _mm256_and_si256(x1, m0f); x1h = _mm256_and_si256(_mm256_srli_epi16(x1, 4), m0f);
                }
                const uint8_t b0 = B[i * dim + k];
                if (b0 != 0u) {
                    const __m256i lo = _mm256_broadcastsi128_si256(avx2_load_lo128(b0));
                    const __m256i hi = _mm256_broadcastsi128_si256(avx2_load_hi128(b0));
                    y00 = _mm256_xor_si256(y00, _mm256_xor_si256(_mm256_shuffle_epi8(lo, x0l), _mm256_shuffle_epi8(hi, x0h)));
                    if (c_cnt == 2u) y01 = _mm256_xor_si256(y01, _mm256_xor_si256(_mm256_shuffle_epi8(lo, x1l), _mm256_shuffle_epi8(hi, x1h)));
                }
                if (r_cnt == 2u) {
                    const uint8_t b1 = B[(i + 1u) * dim + k];
                    if (b1 != 0u) {
                        const __m256i lo = _mm256_broadcastsi128_si256(avx2_load_lo128(b1));
                        const __m256i hi = _mm256_broadcastsi128_si256(avx2_load_hi128(b1));
                        y10 = _mm256_xor_si256(y10, _mm256_xor_si256(_mm256_shuffle_epi8(lo, x0l), _mm256_shuffle_epi8(hi, x0h)));
                        if (c_cnt == 2u) y11 = _mm256_xor_si256(y11, _mm256_xor_si256(_mm256_shuffle_epi8(lo, x1l), _mm256_shuffle_epi8(hi, x1h)));
                    }
                }
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + a00), y00);
            if (c_cnt == 2u) _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + a01), y01);
            if (r_cnt == 2u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + a10), y10);
                if (c_cnt == 2u) _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + a11), y11);
            }
        }
    }
}

LYNX_NOINLINE void avx2_wire32_dense(
    uint32_t       dim2,
    const uint8_t* mat,
    const uint8_t* src,
    uint8_t*       out) noexcept {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    uint32_t r = 0u;
    for (; r + 4u <= dim2; r += 4u) {
        __m256i y0 = _mm256_setzero_si256(), y1 = _mm256_setzero_si256();
        __m256i y2 = _mm256_setzero_si256(), y3 = _mm256_setzero_si256();
        for (uint32_t c = 0u; c < dim2; ++c) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + static_cast<std::size_t>(c) * 32u));
            const __m256i xl = _mm256_and_si256(xv, m0f), xh = _mm256_and_si256(_mm256_srli_epi16(xv, 4), m0f);
            const uint8_t m0 = mat[static_cast<std::size_t>(r) * dim2 + c];
            const uint8_t m1 = mat[static_cast<std::size_t>(r + 1u) * dim2 + c];
            const uint8_t m2 = mat[static_cast<std::size_t>(r + 2u) * dim2 + c];
            const uint8_t m3 = mat[static_cast<std::size_t>(r + 3u) * dim2 + c];
            if (m0) y0 = _mm256_xor_si256(y0, _mm256_xor_si256(_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(avx2_load_lo128(m0)), xl), _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(avx2_load_hi128(m0)), xh)));
            if (m1) y1 = _mm256_xor_si256(y1, _mm256_xor_si256(_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(avx2_load_lo128(m1)), xl), _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(avx2_load_hi128(m1)), xh)));
            if (m2) y2 = _mm256_xor_si256(y2, _mm256_xor_si256(_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(avx2_load_lo128(m2)), xl), _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(avx2_load_hi128(m2)), xh)));
            if (m3) y3 = _mm256_xor_si256(y3, _mm256_xor_si256(_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(avx2_load_lo128(m3)), xl), _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(avx2_load_hi128(m3)), xh)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + static_cast<std::size_t>(r) * 32u), y0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + static_cast<std::size_t>(r + 1u) * 32u), y1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + static_cast<std::size_t>(r + 2u) * 32u), y2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + static_cast<std::size_t>(r + 3u) * 32u), y3);
    }
    for (; r < dim2; ++r) {
        __m256i y0 = _mm256_setzero_si256();
        for (uint32_t c = 0u; c < dim2; ++c) {
            const uint8_t m0 = mat[static_cast<std::size_t>(r) * dim2 + c];
            if (!m0) continue;
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + static_cast<std::size_t>(c) * 32u));
            y0 = _mm256_xor_si256(y0, avx2_gf8_mul_vec256(xv, _mm256_broadcastsi128_si256(avx2_load_lo128(m0)), _mm256_broadcastsi128_si256(avx2_load_hi128(m0)), m0f));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + static_cast<std::size_t>(r) * 32u), y0);
    }
}

inline void avx2_wire16_transpose_in(const uint8_t* src, uint8_t* dst, std::size_t pitch) noexcept {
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

inline void avx2_wire16_transpose_out(const uint8_t* src, uint8_t* dst, std::size_t pitch) noexcept {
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

LYNX_NOINLINE void avx2_wire16_step(
    uint32_t       dim,
    const uint8_t* B,
    const uint8_t* x,
    const uint8_t* rhs,
    uint8_t*       out,
    const uint8_t* extra) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (uint32_t j = 0u; j < dim; j += 2u) {
        const uint32_t c_cnt = (dim - j >= 2u) ? 2u : 1u;
        for (uint32_t i = 0u; i < dim; i += 2u) {
            const uint32_t r_cnt = (dim - i >= 2u) ? 2u : 1u;
            __m128i y[4] = {_mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128()};
            for (uint32_t r = 0u; r < r_cnt; ++r) {
                for (uint32_t c = 0u; c < c_cnt; ++c) {
                    const std::size_t off = static_cast<std::size_t>((i + r) * dim + (j + c)) * 16u;
                    if (rhs != nullptr) y[r * 2u + c] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rhs + off));
                    if (extra != nullptr) y[r * 2u + c] = _mm_xor_si128(y[r * 2u + c], _mm_loadu_si128(reinterpret_cast<const __m128i*>(extra + off)));
                }
            }
            for (uint32_t k = 0u; k < dim; ++k) {
                __m128i xl[2], xh[2];
                for (uint32_t c = 0u; c < c_cnt; ++c) {
                    const __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + static_cast<std::size_t>((j + c) * dim + k) * 16u));
                    xl[c] = _mm_and_si128(xv, m0f);
                    xh[c] = _mm_and_si128(_mm_srli_epi16(xv, 4), m0f);
                }
                for (uint32_t r = 0u; r < r_cnt; ++r) {
                    const uint8_t brk = B[(i + r) * dim + k];
                    if (!brk) continue;
                    const __m128i lo = avx2_load_lo128(brk), hi = avx2_load_hi128(brk);
                    for (uint32_t c = 0u; c < c_cnt; ++c) {
                        y[r * 2u + c] = _mm_xor_si128(y[r * 2u + c], _mm_xor_si128(_mm_shuffle_epi8(lo, xl[c]), _mm_shuffle_epi8(hi, xh[c])));
                    }
                }
            }
            for (uint32_t r = 0u; r < r_cnt; ++r) {
                for (uint32_t c = 0u; c < c_cnt; ++c) {
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + static_cast<std::size_t>((i + r) * dim + (j + c)) * 16u), y[r * 2u + c]);
                }
            }
        }
    }
}

LYNX_NOINLINE void avx2_wire16_dense(
    uint32_t       dim2,
    const uint8_t* mat,
    const uint8_t* src,
    uint8_t*       out) noexcept {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (uint32_t r = 0u; r < dim2; ++r) {
        __m128i y0 = _mm_setzero_si128();
        for (uint32_t c = 0u; c < dim2; ++c) {
            const uint8_t m0 = mat[static_cast<std::size_t>(r) * dim2 + c];
            if (!m0) continue;
            const __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + static_cast<std::size_t>(c) * 16u));
            y0 = _mm_xor_si128(y0, avx2_gf8_mul_vec128(xv, avx2_load_lo128(m0), avx2_load_hi128(m0), m0f));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + static_cast<std::size_t>(r) * 16u), y0);
    }
}

} // namespace

LYNX_NOINLINE void e16_xor_mul_gamma_pow_aos_avx2(
    uint32_t       exp_pow,
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    const __m128i lo06_128 = avx2_load_lo128(0x06u), hi06_128 = avx2_load_hi128(0x06u);
    const __m128i lo07_128 = avx2_load_lo128(0x07u), hi07_128 = avx2_load_hi128(0x07u);
    const __m128i m0f_128  = _mm_set1_epi8(0x0F);
    const __m256i lo06 = _mm256_broadcastsi128_si256(lo06_128), hi06 = _mm256_broadcastsi128_si256(hi06_128);
    const __m256i lo07 = _mm256_broadcastsi128_si256(lo07_128), hi07 = _mm256_broadcastsi128_si256(hi07_128);
    const __m256i m0f  = _mm256_set1_epi8(0x0F);
    std::size_t off = 0u;
    for (; off + 32u <= bytes; off += 32u) {
        const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + off));
        const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + off));
        __m256i g;
        if (exp_pow == 2u) {
            const __m256i v = _mm256_bsrli_epi128(x, 14);
            g = _mm256_xor_si256(x, _mm256_xor_si256(_mm256_bslli_epi128(x, 2),
                _mm256_xor_si256(_mm256_xor_si256(_mm256_bslli_epi128(v, 3), _mm256_bslli_epi128(v, 1)),
                                 avx2_gf8_mul_vec256(v, lo06, hi06, m0f))));
        } else if (exp_pow == 4u) {
            const __m256i v = _mm256_bsrli_epi128(x, 12);
            g = _mm256_xor_si256(x, _mm256_xor_si256(_mm256_bslli_epi128(x, 4),
                _mm256_xor_si256(_mm256_xor_si256(_mm256_bslli_epi128(v, 3), _mm256_bslli_epi128(v, 1)),
                                 avx2_gf8_mul_vec256(v, lo06, hi06, m0f))));
        } else if (exp_pow == 8u) {
            const __m256i v = _mm256_bsrli_epi128(x, 8);
            g = _mm256_xor_si256(x, _mm256_xor_si256(_mm256_bslli_epi128(x, 8),
                _mm256_xor_si256(_mm256_xor_si256(_mm256_bslli_epi128(v, 3), _mm256_bslli_epi128(v, 1)),
                                 avx2_gf8_mul_vec256(v, lo06, hi06, m0f))));
        } else {
            const __m256i v31 = _mm256_xor_si256(_mm256_bsrli_epi128(x, 13), _mm256_bsrli_epi128(x, 15));
            const __m256i sx  = _mm256_xor_si256(_mm256_bslli_epi128(x, 3), _mm256_bslli_epi128(x, 1));
            const __m256i sv  = _mm256_xor_si256(_mm256_bslli_epi128(v31, 3), _mm256_bslli_epi128(v31, 1));
            g = _mm256_xor_si256(_mm256_xor_si256(sx, sv),
                _mm256_xor_si256(avx2_gf8_mul_vec256(v31, lo06, hi06, m0f),
                                 avx2_gf8_mul_vec256(x,   lo07, hi07, m0f)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + off), _mm256_xor_si256(d, g));
    }
    for (; off + 16u <= bytes; off += 16u) {
        const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off));
        const __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + off));
        __m128i g;
        if (exp_pow == 2u) {
            const __m128i v = _mm_bsrli_si128(x, 14);
            g = _mm_xor_si128(x, _mm_xor_si128(_mm_bslli_si128(x, 2),
                _mm_xor_si128(_mm_xor_si128(_mm_bslli_si128(v, 3), _mm_bslli_si128(v, 1)),
                              avx2_gf8_mul_vec128(v, lo06_128, hi06_128, m0f_128))));
        } else if (exp_pow == 4u) {
            const __m128i v = _mm_bsrli_si128(x, 12);
            g = _mm_xor_si128(x, _mm_xor_si128(_mm_bslli_si128(x, 4),
                _mm_xor_si128(_mm_xor_si128(_mm_bslli_si128(v, 3), _mm_bslli_si128(v, 1)),
                              avx2_gf8_mul_vec128(v, lo06_128, hi06_128, m0f_128))));
        } else if (exp_pow == 8u) {
            const __m128i v = _mm_bsrli_si128(x, 8);
            g = _mm_xor_si128(x, _mm_xor_si128(_mm_bslli_si128(x, 8),
                _mm_xor_si128(_mm_xor_si128(_mm_bslli_si128(v, 3), _mm_bslli_si128(v, 1)),
                              avx2_gf8_mul_vec128(v, lo06_128, hi06_128, m0f_128))));
        } else {
            const __m128i v31 = _mm_xor_si128(_mm_bsrli_si128(x, 13), _mm_bsrli_si128(x, 15));
            const __m128i sx  = _mm_xor_si128(_mm_bslli_si128(x, 3), _mm_bslli_si128(x, 1));
            const __m128i sv  = _mm_xor_si128(_mm_bslli_si128(v31, 3), _mm_bslli_si128(v31, 1));
            g = _mm_xor_si128(_mm_xor_si128(sx, sv),
                _mm_xor_si128(avx2_gf8_mul_vec128(v31, lo06_128, hi06_128, m0f_128),
                              avx2_gf8_mul_vec128(x,   lo07_128, hi07_128, m0f_128)));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off), _mm_xor_si128(d, g));
    }
}

LYNX_NOINLINE void t16_wire_reciprocal_avx2(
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
    if (n_st >= 32u) {
        const std::size_t active32 = static_cast<std::size_t>(dim2) * 32u;
        const std::size_t pitch32  = active32 + 64u;
        uint8_t* p = work + 16u * pitch32;
        uint8_t* last = p + 2u * pitch32;
        const __m256i lo07 = _mm256_broadcastsi128_si256(avx2_load_lo128(0x07u));
        const __m256i hi07 = _mm256_broadcastsi128_si256(avx2_load_hi128(0x07u));
        const __m256i m0f  = _mm256_set1_epi8(0x0F);
        for (; st_off + 32u <= n_st; st_off += 32u) {
            const std::size_t byte_off = st_off * 16u;
            for (uint32_t i = 0u; i < dim; ++i) {
                for (uint32_t j = 0u; j < dim; ++j) {
                    avx2_wire32_transpose_in(
                        D_aos + (static_cast<std::size_t>(i) * m_stride + j) * tile_bytes + byte_off,
                        work + static_cast<std::size_t>(i * dim + j) * 32u, pitch32);
                }
            }
            for (uint32_t h = 1u; h <= 15u; ++h) {
                const uint8_t* x_in = (h == 1u) ? work : (p + ((h - 1u) & 1u) * pitch32);
                avx2_wire32_step(dim, B, x_in, work + h * pitch32, p + (h & 1u) * pitch32, nullptr);
            }
            avx2_wire32_dense(dim2, inv, p + pitch32, last);
            avx2_wire32_step(dim, B, last, nullptr, p + pitch32, nullptr);
            for (std::size_t k = 0u; k < active32; k += 32u) {
                const __m256i wk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(work + k));
                const __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + pitch32 + k));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(work + k),
                    _mm256_xor_si256(wk, avx2_gf8_mul_vec256(pk, lo07, hi07, m0f)));
            }
            for (uint32_t h = 1u; h < 15u; ++h) {
                const uint8_t* ext = (h == 2u || h == 3u) ? (p + pitch32) : nullptr;
                avx2_wire32_step(dim, B, work + (h - 1u) * pitch32, work + h * pitch32, work + h * pitch32, ext);
            }
            std::memcpy(work + 15u * pitch32, last, active32);
            for (uint32_t i = 0u; i < dim; ++i) {
                for (uint32_t j = 0u; j < dim; ++j) {
                    avx2_wire32_transpose_out(
                        work + static_cast<std::size_t>(i * dim + j) * 32u,
                        D_aos + (static_cast<std::size_t>(i) * m_stride + j) * tile_bytes + byte_off, pitch32);
                }
            }
        }
    }
    if (st_off < n_st) {
        const std::size_t active16 = static_cast<std::size_t>(dim2) * 16u;
        const std::size_t pitch16  = active16 + 64u;
        uint8_t* p = work + 16u * pitch16;
        uint8_t* last = p + 2u * pitch16;
        const __m128i lo07 = avx2_load_lo128(0x07u), hi07 = avx2_load_hi128(0x07u), m0f = _mm_set1_epi8(0x0F);
        for (; st_off < n_st; st_off += 16u) {
            const std::size_t rem = (n_st - st_off < 16u) ? (n_st - st_off) : 16u;
            const std::size_t byte_off = st_off * 16u;
            for (uint32_t i = 0u; i < dim; ++i) {
                for (uint32_t j = 0u; j < dim; ++j) {
                    const uint8_t* cell = D_aos + (static_cast<std::size_t>(i) * m_stride + j) * tile_bytes + byte_off;
                    uint8_t* wcell = work + static_cast<std::size_t>(i * dim + j) * 16u;
                    if (rem == 16u) {
                        avx2_wire16_transpose_in(cell, wcell, pitch16);
                    } else {
                        alignas(64) uint8_t pad[256];
                        std::memcpy(pad, cell, rem * 16u);
                        std::memset(pad + rem * 16u, 0, (16u - rem) * 16u);
                        avx2_wire16_transpose_in(pad, wcell, pitch16);
                    }
                }
            }
            for (uint32_t h = 1u; h <= 15u; ++h) {
                const uint8_t* x_in = (h == 1u) ? work : (p + ((h - 1u) & 1u) * pitch16);
                avx2_wire16_step(dim, B, x_in, work + h * pitch16, p + (h & 1u) * pitch16, nullptr);
            }
            avx2_wire16_dense(dim2, inv, p + pitch16, last);
            avx2_wire16_step(dim, B, last, nullptr, p + pitch16, nullptr);
            for (std::size_t k = 0u; k < active16; k += 16u) {
                const __m128i wk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(work + k));
                const __m128i pk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + pitch16 + k));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(work + k),
                    _mm_xor_si128(wk, avx2_gf8_mul_vec128(pk, lo07, hi07, m0f)));
            }
            for (uint32_t h = 1u; h < 15u; ++h) {
                const uint8_t* ext = (h == 2u || h == 3u) ? (p + pitch16) : nullptr;
                avx2_wire16_step(dim, B, work + (h - 1u) * pitch16, work + h * pitch16, work + h * pitch16, ext);
            }
            std::memcpy(work + 15u * pitch16, last, active16);
            for (uint32_t i = 0u; i < dim; ++i) {
                for (uint32_t j = 0u; j < dim; ++j) {
                    uint8_t* cell = D_aos + (static_cast<std::size_t>(i) * m_stride + j) * tile_bytes + byte_off;
                    const uint8_t* wcell = work + static_cast<std::size_t>(i * dim + j) * 16u;
                    if (rem == 16u) {
                        avx2_wire16_transpose_out(wcell, cell, pitch16);
                    } else {
                        alignas(64) uint8_t pad[256];
                        avx2_wire16_transpose_out(wcell, pad, pitch16);
                        std::memcpy(cell, pad, rem * 16u);
                    }
                }
            }
        }
    }
}

} // namespace lynx_internal
