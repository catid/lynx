/*
 * kernels_avx2_gfni.cpp — Isolated x86-64 AVX2+GFNI SIMD Kernel Leaf.
 * Uses strictly VEX-encoded AVX2 + VEX vgf2p8mulb (0 EVEX, 0 ZMM, 0 FMA,
 * 0 256-bit vpclmul, 0 COMDATs, 0 .init_array).
 */

#include "core/lynx_internal.hpp"

#include <cstring>
#include <immintrin.h>

namespace lynx_internal {

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define LYNX_AVX2G_FORCEINLINE __attribute__((always_inline)) inline
#else
#define LYNX_AVX2G_FORCEINLINE inline
#endif

inline uint8_t avx2_gfni_gf8_scalar_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        kGf8Tables.lo[c][x & 0x0Fu] ^ kGf8Tables.hi[c][x >> 4u]);
}

inline uint16_t avx2_gfni_gf16_mul_u16(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((a >> 8u) & 0xFFu);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((b >> 8u) & 0xFFu);
    const uint8_t p0 = avx2_gfni_gf8_scalar_byte(a0, b0);
    const uint8_t p1 = avx2_gfni_gf8_scalar_byte(a1, b1);
    const uint8_t pm = avx2_gfni_gf8_scalar_byte(
        static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    const uint8_t lo = static_cast<uint8_t>(p0 ^ kGf8Tables.x20[p1]);
    const uint8_t hi = static_cast<uint8_t>(pm ^ p0);
    return static_cast<uint16_t>(
        static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8u));
}

inline uint16_t avx2_gfni_gf16_x2000(uint16_t a) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((a >> 8u) & 0xFFu);
    const uint8_t lo = kGf8Tables.x20[kGf8Tables.x20[a1]];
    const uint8_t hi = kGf8Tables.x20[static_cast<uint8_t>(a0 ^ a1)];
    return static_cast<uint16_t>(
        static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8u));
}

inline uint16_t avx2_gfni_load_u16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

inline void avx2_gfni_store_u16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

inline __m256i avx2_gfni_bcast256(uint8_t c) noexcept {
    return _mm256_set1_epi8(static_cast<char>(c));
}

inline __m128i avx2_gfni_bcast128(uint8_t c) noexcept {
    return _mm_set1_epi8(static_cast<char>(c));
}

inline __m256i avx2_gfni_deint_mask256() noexcept {
    return _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
}

inline __m128i avx2_gfni_deint_mask128() noexcept {
    return _mm_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
}

inline __m256i avx2_gfni_deint4_mask256() noexcept {
    return _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
}

constexpr std::size_t kAvx2GfniStripBytes    = 4096u;
constexpr std::size_t kAvx2GfniGf16Strip     = 2048u;
constexpr std::size_t kAvx2GfniGf16LaneStrip = 1024u;
constexpr std::size_t kAvx2GfniGf32LaneStrip = 512u;

inline void avx2_gfni_gf16_tail(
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
        const __m128i deint = avx2_gfni_deint_mask128();
        const __m128i vk0   = avx2_gfni_bcast128(k0);
        const __m128i vk1b  = avx2_gfni_bcast128(k1b);
        const __m128i vk01  = avx2_gfni_bcast128(k01);
        for (; i + 32u <= end; i += 32u) {
            const __m128i a0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)), deint);
            const __m128i a1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16u)), deint);
            const __m128i x0 = _mm_unpacklo_epi64(a0, a1);
            const __m128i x1 = _mm_unpackhi_epi64(a0, a1);
            const __m128i t0 = _mm_gf2p8mul_epi8(x0, vk0);
            const __m128i t1 = _mm_gf2p8mul_epi8(x1, vk1b);
            const __m128i t2 = _mm_gf2p8mul_epi8(_mm_xor_si128(x0, x1), vk01);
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
        const __m128i deint = avx2_gfni_deint_mask128();
        const __m128i a  = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)), deint);
        const __m128i x0 = a;
        const __m128i x1 = _mm_srli_si128(a, 8);
        const __m128i t0 = _mm_gf2p8mul_epi8(x0, avx2_gfni_bcast128(k0));
        const __m128i t1 = _mm_gf2p8mul_epi8(x1, avx2_gfni_bcast128(k1b));
        const __m128i t2 = _mm_gf2p8mul_epi8(_mm_xor_si128(x0, x1), avx2_gfni_bcast128(k01));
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
        const uint8_t t0 = avx2_gfni_gf8_scalar_byte(k0, x0);
        const uint8_t t1 = avx2_gfni_gf8_scalar_byte(k1b, x1);
        const uint8_t t2 = avx2_gfni_gf8_scalar_byte(k01, static_cast<uint8_t>(x0 ^ x1));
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

inline void avx2_gfni_xor_multi_chunk(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    std::size_t           cnt,
    std::size_t           len,
    bool                  acc) noexcept {
    std::size_t i = 0u;
    if (cnt == 8u) {
        const uint8_t* const s0 = srcs[0]; const uint8_t* const s1 = srcs[1];
        const uint8_t* const s2 = srcs[2]; const uint8_t* const s3 = srcs[3];
        const uint8_t* const s4 = srcs[4]; const uint8_t* const s5 = srcs[5];
        const uint8_t* const s6 = srcs[6]; const uint8_t* const s7 = srcs[7];
        for (; i + 64u <= len; i += 64u) {
            __m256i v0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i)),
                                          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i)));
            __m256i v1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i + 32u)),
                                          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i + 32u)));
            v0 = _mm256_xor_si256(v0, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + i)),
                                                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + i))));
            v1 = _mm256_xor_si256(v1, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + i + 32u)),
                                                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + i + 32u))));
            v0 = _mm256_xor_si256(v0, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s4 + i)),
                                                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s5 + i))));
            v1 = _mm256_xor_si256(v1, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s4 + i + 32u)),
                                                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s5 + i + 32u))));
            v0 = _mm256_xor_si256(v0, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s6 + i)),
                                                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s7 + i))));
            v1 = _mm256_xor_si256(v1, _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s6 + i + 32u)),
                                                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s7 + i + 32u))));
            if (acc) {
                v0 = _mm256_xor_si256(v0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)));
                v1 = _mm256_xor_si256(v1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), v1);
        }
    }
    for (; i + 32u <= len; i += 32u) {
        __m256i v = acc ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i))
                        : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + i));
        for (std::size_t k = acc ? 0u : 1u; k < cnt; ++k) {
            v = _mm256_xor_si256(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[k] + i)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
    if (i + 16u <= len) {
        __m128i v = acc ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i))
                        : _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[0] + i));
        for (std::size_t k = acc ? 0u : 1u; k < cnt; ++k) {
            v = _mm_xor_si128(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[k] + i)));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), v);
        i += 16u;
    }
    for (; i < len; ++i) {
        uint8_t v = acc ? dst[i] : srcs[0][i];
        for (std::size_t k = acc ? 0u : 1u; k < cnt; ++k) {
            v = static_cast<uint8_t>(v ^ srcs[k][i]);
        }
        dst[i] = v;
    }
}

/* 4-row x 2-col hoisted-broadcast VEX GFNI tile (8 bcast + 2 data + 1 tmp = 11 YMMs -> 0 spills). */
template <bool Acc>
LYNX_NOINLINE void avx2_gfni_gf8_tile_4x2_impl(
    uint8_t* const       outs[4],
    const uint8_t* const srcs[2],
    const uint8_t        cm[4][2],
    std::size_t          len) noexcept {
    const __m256i k00 = avx2_gfni_bcast256(cm[0][0]); const __m256i k01 = avx2_gfni_bcast256(cm[0][1]);
    const __m256i k10 = avx2_gfni_bcast256(cm[1][0]); const __m256i k11 = avx2_gfni_bcast256(cm[1][1]);
    const __m256i k20 = avx2_gfni_bcast256(cm[2][0]); const __m256i k21 = avx2_gfni_bcast256(cm[2][1]);
    const __m256i k30 = avx2_gfni_bcast256(cm[3][0]); const __m256i k31 = avx2_gfni_bcast256(cm[3][1]);

    const uint8_t* const s0 = srcs[0];
    const uint8_t* const s1 = srcs[1];
    uint8_t* const o0 = outs[0];
    uint8_t* const o1 = outs[1];
    uint8_t* const o2 = outs[2];
    uint8_t* const o3 = outs[3];

    std::size_t i = 0u;
    for (; i + 32u <= len; i += 32u) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i));

        __m256i a0 = _mm256_xor_si256(_mm256_gf2p8mul_epi8(x0, k00), _mm256_gf2p8mul_epi8(x1, k01));
        if (Acc) a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(o0 + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(o0 + i), a0);

        __m256i a1 = _mm256_xor_si256(_mm256_gf2p8mul_epi8(x0, k10), _mm256_gf2p8mul_epi8(x1, k11));
        if (Acc) a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(o1 + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(o1 + i), a1);

        __m256i a2 = _mm256_xor_si256(_mm256_gf2p8mul_epi8(x0, k20), _mm256_gf2p8mul_epi8(x1, k21));
        if (Acc) a2 = _mm256_xor_si256(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(o2 + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(o2 + i), a2);

        __m256i a3 = _mm256_xor_si256(_mm256_gf2p8mul_epi8(x0, k30), _mm256_gf2p8mul_epi8(x1, k31));
        if (Acc) a3 = _mm256_xor_si256(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(o3 + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(o3 + i), a3);
    }
    if (i + 16u <= len) {
        const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s0 + i));
        const __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s1 + i));

        __m128i a0 = _mm_xor_si128(_mm_gf2p8mul_epi8(x0, _mm256_castsi256_si128(k00)),
                                   _mm_gf2p8mul_epi8(x1, _mm256_castsi256_si128(k01)));
        if (Acc) a0 = _mm_xor_si128(a0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(o0 + i)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(o0 + i), a0);

        __m128i a1 = _mm_xor_si128(_mm_gf2p8mul_epi8(x0, _mm256_castsi256_si128(k10)),
                                   _mm_gf2p8mul_epi8(x1, _mm256_castsi256_si128(k11)));
        if (Acc) a1 = _mm_xor_si128(a1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(o1 + i)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(o1 + i), a1);

        __m128i a2 = _mm_xor_si128(_mm_gf2p8mul_epi8(x0, _mm256_castsi256_si128(k20)),
                                   _mm_gf2p8mul_epi8(x1, _mm256_castsi256_si128(k21)));
        if (Acc) a2 = _mm_xor_si128(a2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(o2 + i)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(o2 + i), a2);

        __m128i a3 = _mm_xor_si128(_mm_gf2p8mul_epi8(x0, _mm256_castsi256_si128(k30)),
                                   _mm_gf2p8mul_epi8(x1, _mm256_castsi256_si128(k31)));
        if (Acc) a3 = _mm_xor_si128(a3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(o3 + i)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(o3 + i), a3);
        i += 16u;
    }
    for (; i < len; ++i) {
        const uint8_t b0 = s0[i];
        const uint8_t b1 = s1[i];
        const uint8_t v0 = static_cast<uint8_t>(avx2_gfni_gf8_scalar_byte(cm[0][0], b0) ^ avx2_gfni_gf8_scalar_byte(cm[0][1], b1));
        const uint8_t v1 = static_cast<uint8_t>(avx2_gfni_gf8_scalar_byte(cm[1][0], b0) ^ avx2_gfni_gf8_scalar_byte(cm[1][1], b1));
        const uint8_t v2 = static_cast<uint8_t>(avx2_gfni_gf8_scalar_byte(cm[2][0], b0) ^ avx2_gfni_gf8_scalar_byte(cm[2][1], b1));
        const uint8_t v3 = static_cast<uint8_t>(avx2_gfni_gf8_scalar_byte(cm[3][0], b0) ^ avx2_gfni_gf8_scalar_byte(cm[3][1], b1));
        if (Acc) {
            o0[i] = static_cast<uint8_t>(o0[i] ^ v0);
            o1[i] = static_cast<uint8_t>(o1[i] ^ v1);
            o2[i] = static_cast<uint8_t>(o2[i] ^ v2);
            o3[i] = static_cast<uint8_t>(o3[i] ^ v3);
        } else {
            o0[i] = v0; o1[i] = v1; o2[i] = v2; o3[i] = v3;
        }
    }
}

inline void avx2_gfni_gf8_tile_small(
    uint8_t* const*       outs,
    std::size_t           rb,
    const uint8_t* const* srcs,
    std::size_t           cb,
    const uint8_t         cm[4][2],
    std::size_t           len,
    bool                  acc) noexcept {
    if (rb == 0u || cb == 0u || len == 0u) return;
    if (rb == 4u && cb == 2u) {
        if (acc) avx2_gfni_gf8_tile_4x2_impl<true>(outs, srcs, cm, len);
        else     avx2_gfni_gf8_tile_4x2_impl<false>(outs, srcs, cm, len);
        return;
    }
    const __m256i k00 = avx2_gfni_bcast256(cm[0][0]);
    const __m256i k01 = (cb > 1u) ? avx2_gfni_bcast256(cm[0][1]) : _mm256_setzero_si256();
    const __m256i k10 = (rb > 1u) ? avx2_gfni_bcast256(cm[1][0]) : k00;
    const __m256i k11 = (rb > 1u && cb > 1u) ? avx2_gfni_bcast256(cm[1][1]) : k01;
    const __m256i k20 = (rb > 2u) ? avx2_gfni_bcast256(cm[2][0]) : k00;
    const __m256i k21 = (rb > 2u && cb > 1u) ? avx2_gfni_bcast256(cm[2][1]) : k01;
    const __m256i k30 = (rb > 3u) ? avx2_gfni_bcast256(cm[3][0]) : k00;
    const __m256i k31 = (rb > 3u && cb > 1u) ? avx2_gfni_bcast256(cm[3][1]) : k01;

    const uint8_t* const s0 = srcs[0];
    const uint8_t* const s1 = (cb > 1u) ? srcs[1] : nullptr;
    std::size_t i = 0u;
    for (; i + 32u <= len; i += 32u) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + i));
        const __m256i x1 = (cb > 1u) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + i)) : _mm256_setzero_si256();
        __m256i a = _mm256_gf2p8mul_epi8(x0, k00);
        if (cb > 1u) a = _mm256_xor_si256(a, _mm256_gf2p8mul_epi8(x1, k01));
        if (acc) a = _mm256_xor_si256(a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(outs[0] + i)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(outs[0] + i), a);
        if (rb > 1u) {
            a = _mm256_gf2p8mul_epi8(x0, k10);
            if (cb > 1u) a = _mm256_xor_si256(a, _mm256_gf2p8mul_epi8(x1, k11));
            if (acc) a = _mm256_xor_si256(a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(outs[1] + i)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(outs[1] + i), a);
        }
        if (rb > 2u) {
            a = _mm256_gf2p8mul_epi8(x0, k20);
            if (cb > 1u) a = _mm256_xor_si256(a, _mm256_gf2p8mul_epi8(x1, k21));
            if (acc) a = _mm256_xor_si256(a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(outs[2] + i)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(outs[2] + i), a);
        }
        if (rb > 3u) {
            a = _mm256_gf2p8mul_epi8(x0, k30);
            if (cb > 1u) a = _mm256_xor_si256(a, _mm256_gf2p8mul_epi8(x1, k31));
            if (acc) a = _mm256_xor_si256(a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(outs[3] + i)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(outs[3] + i), a);
        }
    }
    if (i + 16u <= len) {
        const __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s0 + i));
        const __m128i x1 = (cb > 1u) ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(s1 + i)) : _mm_setzero_si128();
        for (std::size_t r = 0u; r < rb; ++r) {
            __m128i a = _mm_gf2p8mul_epi8(x0, avx2_gfni_bcast128(cm[r][0]));
            if (cb > 1u) a = _mm_xor_si128(a, _mm_gf2p8mul_epi8(x1, avx2_gfni_bcast128(cm[r][1])));
            if (acc) a = _mm_xor_si128(a, _mm_loadu_si128(reinterpret_cast<const __m128i*>(outs[r] + i)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(outs[r] + i), a);
        }
        i += 16u;
    }
    for (; i < len; ++i) {
        const uint8_t b0 = s0[i];
        const uint8_t b1 = (cb > 1u) ? s1[i] : 0u;
        for (std::size_t r = 0u; r < rb; ++r) {
            uint8_t v = avx2_gfni_gf8_scalar_byte(cm[r][0], b0);
            if (cb > 1u) v = static_cast<uint8_t>(v ^ avx2_gfni_gf8_scalar_byte(cm[r][1], b1));
            outs[r][i] = acc ? static_cast<uint8_t>(outs[r][i] ^ v) : v;
        }
    }
}

inline void avx2_gfni_gf8_lincomb_chunk(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint8_t*        cf,
    std::size_t           cnt,
    std::size_t           len,
    bool                  acc) noexcept {
    bool all_ones = true;
    for (std::size_t k = 0u; k < cnt; ++k) {
        if (cf[k] != 1u) { all_ones = false; break; }
    }
    if (all_ones) {
        avx2_gfni_xor_multi_chunk(dst, srcs, cnt, len, acc);
        return;
    }
    const __m256i vk0 = avx2_gfni_bcast256(cf[0]);
    const __m256i vk1 = (cnt > 1u) ? avx2_gfni_bcast256(cf[1]) : vk0;
    const __m256i vk2 = (cnt > 2u) ? avx2_gfni_bcast256(cf[2]) : vk0;
    const __m256i vk3 = (cnt > 3u) ? avx2_gfni_bcast256(cf[3]) : vk0;
    std::size_t i = 0u;
    for (; i + 32u <= len; i += 32u) {
        __m256i v = _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[0] + i)), vk0);
        if (acc) v = _mm256_xor_si256(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)));
        if (cnt > 1u) v = _mm256_xor_si256(v, _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[1] + i)), vk1));
        if (cnt > 2u) v = _mm256_xor_si256(v, _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[2] + i)), vk2));
        if (cnt > 3u) v = _mm256_xor_si256(v, _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srcs[3] + i)), vk3));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
    if (i + 16u <= len) {
        __m128i v = _mm_gf2p8mul_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[0] + i)), _mm256_castsi256_si128(vk0));
        if (acc) v = _mm_xor_si128(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)));
        if (cnt > 1u) v = _mm_xor_si128(v, _mm_gf2p8mul_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[1] + i)), _mm256_castsi256_si128(vk1)));
        if (cnt > 2u) v = _mm_xor_si128(v, _mm_gf2p8mul_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[2] + i)), _mm256_castsi256_si128(vk2)));
        if (cnt > 3u) v = _mm_xor_si128(v, _mm_gf2p8mul_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(srcs[3] + i)), _mm256_castsi256_si128(vk3)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), v);
        i += 16u;
    }
    for (; i < len; ++i) {
        uint8_t v = acc ? dst[i] : 0u;
        for (std::size_t k = 0u; k < cnt; ++k) {
            v = static_cast<uint8_t>(v ^ avx2_gfni_gf8_scalar_byte(cf[k], srcs[k][i]));
        }
        dst[i] = v;
    }
}

LYNX_NOINLINE void avx2_gfni_gf32_lane_mac(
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
    const uint16_t k0  = static_cast<uint16_t>(coeff & 0xFFFFu);
    const uint16_t k1  = static_cast<uint16_t>((coeff >> 16u) & 0xFFFFu);
    const uint16_t k1x = avx2_gfni_gf16_x2000(k1);
    const uint16_t k01 = static_cast<uint16_t>(k0 ^ k1);

    if (k0 != 0u) {
        const uint8_t c0 = static_cast<uint8_t>(k0 & 0xFFu);
        const uint8_t c1 = static_cast<uint8_t>((k0 >> 8u) & 0xFFu);
        const __m256i v0  = avx2_gfni_bcast256(c0);
        const __m256i v1b = avx2_gfni_bcast256(kGf8Tables.x20[c1]);
        const __m256i v01 = avx2_gfni_bcast256(static_cast<uint8_t>(c0 ^ c1));
        for (std::size_t i = 0u; i < lane_bytes; i += 32u) {
            const __m256i vx0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x0 + i));
            const __m256i vx1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x1 + i));
            const __m256i p0  = _mm256_gf2p8mul_epi8(vx0, v0);
            const __m256i y0  = _mm256_xor_si256(p0, _mm256_gf2p8mul_epi8(vx1, v1b));
            const __m256i y1  = _mm256_xor_si256(p0, _mm256_gf2p8mul_epi8(_mm256_xor_si256(vx0, vx1), v01));
            _mm256_store_si256(reinterpret_cast<__m256i*>(a0 + i), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i)), y0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(a1 + i), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + i)), y1));
            _mm256_store_si256(reinterpret_cast<__m256i*>(a2 + i), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(a2 + i)), y0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(a3 + i), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(a3 + i)), y1));
        }
    }
    if (k1x != 0u) {
        const uint8_t c0 = static_cast<uint8_t>(k1x & 0xFFu);
        const uint8_t c1 = static_cast<uint8_t>((k1x >> 8u) & 0xFFu);
        const __m256i v0  = avx2_gfni_bcast256(c0);
        const __m256i v1b = avx2_gfni_bcast256(kGf8Tables.x20[c1]);
        const __m256i v01 = avx2_gfni_bcast256(static_cast<uint8_t>(c0 ^ c1));
        for (std::size_t i = 0u; i < lane_bytes; i += 32u) {
            const __m256i vx2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x2 + i));
            const __m256i vx3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x3 + i));
            const __m256i p0  = _mm256_gf2p8mul_epi8(vx2, v0);
            const __m256i y0  = _mm256_xor_si256(p0, _mm256_gf2p8mul_epi8(vx3, v1b));
            const __m256i y1  = _mm256_xor_si256(p0, _mm256_gf2p8mul_epi8(_mm256_xor_si256(vx2, vx3), v01));
            _mm256_store_si256(reinterpret_cast<__m256i*>(a0 + i), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + i)), y0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(a1 + i), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + i)), y1));
        }
    }
    if (k01 != 0u) {
        const uint8_t c0 = static_cast<uint8_t>(k01 & 0xFFu);
        const uint8_t c1 = static_cast<uint8_t>((k01 >> 8u) & 0xFFu);
        const __m256i v0  = avx2_gfni_bcast256(c0);
        const __m256i v1b = avx2_gfni_bcast256(kGf8Tables.x20[c1]);
        const __m256i v01 = avx2_gfni_bcast256(static_cast<uint8_t>(c0 ^ c1));
        for (std::size_t i = 0u; i < lane_bytes; i += 32u) {
            const __m256i sx0 = _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(x0 + i)),
                                                 _mm256_load_si256(reinterpret_cast<const __m256i*>(x2 + i)));
            const __m256i sx1 = _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(x1 + i)),
                                                 _mm256_load_si256(reinterpret_cast<const __m256i*>(x3 + i)));
            const __m256i p0  = _mm256_gf2p8mul_epi8(sx0, v0);
            const __m256i y0  = _mm256_xor_si256(p0, _mm256_gf2p8mul_epi8(sx1, v1b));
            const __m256i y1  = _mm256_xor_si256(p0, _mm256_gf2p8mul_epi8(_mm256_xor_si256(sx0, sx1), v01));
            _mm256_store_si256(reinterpret_cast<__m256i*>(a2 + i), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(a2 + i)), y0));
            _mm256_store_si256(reinterpret_cast<__m256i*>(a3 + i), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(a3 + i)), y1));
        }
    }
}

LYNX_NOINLINE void avx2_gfni_gf16_matvec_tail(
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
                else { xor_avx2_gfni(out, inp, rem_len); }
            } else if ((cf >> 8u) == 0u) {
                const uint8_t k0 = static_cast<uint8_t>(cf & 0xFFu);
                if (!init) { gf8_mul_avx2_gfni(out, inp, k0, rem_len); init = true; }
                else { gf8_muladd_avx2_gfni(out, inp, k0, rem_len); }
            } else {
                const uint8_t k0 = static_cast<uint8_t>(cf & 0xFFu);
                const uint8_t k1 = static_cast<uint8_t>((cf >> 8u) & 0xFFu);
                avx2_gfni_gf16_tail(out, inp, k0, kGf8Tables.x20[k1], static_cast<uint8_t>(k0 ^ k1), 0u, rem_len, init);
                init = true;
            }
        }
        if (!init) std::memset(out, 0, rem_len);
    }
}

/* 8-row in-lane Stage 1-3 helper for 2-half 32-stripe YMM 16x16 transpose (<= 10 YMMs). */
LYNX_AVX2G_FORCEINLINE void avx2_gfni_t8_s123(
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

LYNX_AVX2G_FORCEINLINE void avx2_gfni_t8_s123_128(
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

LYNX_AVX2G_FORCEINLINE __m256i avx2_gfni_load_2x16(const uint8_t* src, std::size_t s, std::size_t row) noexcept {
    const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + row) * 16u));
    const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (s + 16u + row) * 16u));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

LYNX_AVX2G_FORCEINLINE void avx2_gfni_store_2x16(uint8_t* dst, std::size_t s, std::size_t row, __m256i v) noexcept {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + row) * 16u), _mm256_castsi256_si128(v));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (s + 16u + row) * 16u), _mm256_extracti128_si256(v, 1));
}

} // namespace

/* ========================================================================== */
/* Exported AVX2+GFNI Leaf Kernels                                            */
/* ========================================================================== */

LYNX_NOINLINE void xor_avx2_gfni(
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

LYNX_NOINLINE void xor_diff_avx2_gfni(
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

LYNX_NOINLINE void gf8_mul_avx2_gfni(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) return;
    if (coeff == 0u) { std::memset(dst, 0, bytes); return; }
    if (coeff == 1u) { if (dst != src) std::memmove(dst, src, bytes); return; }
    const __m256i vc = avx2_gfni_bcast256(coeff);
    std::size_t i = 0u;
    for (; i + 128u <= bytes; i += 128u) {
        const __m256i p0 = _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), vc);
        const __m256i p1 = _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)), vc);
        const __m256i p2 = _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u)), vc);
        const __m256i p3 = _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u)), vc);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), p0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), p1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u), p2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u), p3);
    }
    for (; i + 32u <= bytes; i += 32u) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
            _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), vc));
    }
    if (i + 16u <= bytes) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
            _mm_gf2p8mul_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)), _mm256_castsi256_si128(vc)));
        i += 16u;
    }
    for (; i < bytes; ++i) dst[i] = avx2_gfni_gf8_scalar_byte(coeff, src[i]);
}

LYNX_NOINLINE void gf8_muladd_avx2_gfni(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    if (bytes == 0u || coeff == 0u) return;
    if (coeff == 1u) { xor_avx2_gfni(dst, src, bytes); return; }
    const __m256i vc = avx2_gfni_bcast256(coeff);
    std::size_t i = 0u;
    for (; i + 128u <= bytes; i += 128u) {
        const __m256i p0 = _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), vc);
        const __m256i p1 = _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)), vc);
        const __m256i p2 = _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u)), vc);
        const __m256i p3 = _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u)), vc);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), p0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u)), p1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 64u)), p2));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 96u)), p3));
    }
    for (; i + 32u <= bytes; i += 32u) {
        const __m256i p = _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), vc);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), p));
    }
    if (i + 16u <= bytes) {
        const __m128i p = _mm_gf2p8mul_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)), _mm256_castsi256_si128(vc));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)), p));
        i += 16u;
    }
    for (; i < bytes; ++i) dst[i] = static_cast<uint8_t>(dst[i] ^ avx2_gfni_gf8_scalar_byte(coeff, src[i]));
}

LYNX_NOINLINE void gf8_muladd_2way_avx2_gfni(
    uint8_t*       dst,
    const uint8_t* src0, uint8_t c0,
    const uint8_t* src1, uint8_t c1,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) return;
    if (c0 == 0u && c1 == 0u) return;
    if (c0 == 0u) { gf8_muladd_avx2_gfni(dst, src1, c1, bytes); return; }
    if (c1 == 0u) { gf8_muladd_avx2_gfni(dst, src0, c0, bytes); return; }
    const __m256i v0 = avx2_gfni_bcast256(c0);
    const __m256i v1 = avx2_gfni_bcast256(c1);
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const __m256i p0 = _mm256_xor_si256(
            _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i)), v0),
            _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i)), v1));
        const __m256i p1 = _mm256_xor_si256(
            _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i + 32u)), v0),
            _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i + 32u)), v1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), p0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u)), p1));
    }
    for (; i + 32u <= bytes; i += 32u) {
        const __m256i p = _mm256_xor_si256(
            _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i)), v0),
            _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i)), v1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), p));
    }
    if (i + 16u <= bytes) {
        const __m128i p = _mm_xor_si128(
            _mm_gf2p8mul_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src0 + i)), _mm256_castsi256_si128(v0)),
            _mm_gf2p8mul_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src1 + i)), _mm256_castsi256_si128(v1)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)), p));
        i += 16u;
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ avx2_gfni_gf8_scalar_byte(c0, src0[i]) ^ avx2_gfni_gf8_scalar_byte(c1, src1[i]));
    }
}

LYNX_NOINLINE void gf8_muladd_4way_avx2_gfni(
    uint8_t*       dst,
    const uint8_t* src0, uint8_t c0,
    const uint8_t* src1, uint8_t c1,
    const uint8_t* src2, uint8_t c2,
    const uint8_t* src3, uint8_t c3,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) return;
    if (c0 == 0u && c1 == 0u && c2 == 0u && c3 == 0u) return;
    const __m256i v0 = avx2_gfni_bcast256(c0);
    const __m256i v1 = avx2_gfni_bcast256(c1);
    const __m256i v2 = avx2_gfni_bcast256(c2);
    const __m256i v3 = avx2_gfni_bcast256(c3);
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const __m256i p0a = _mm256_xor_si256(
            _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i)), v0),
            _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i)), v1));
        const __m256i p0b = _mm256_xor_si256(
            _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src2 + i)), v2),
            _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src3 + i)), v3));
        const __m256i p1a = _mm256_xor_si256(
            _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i + 32u)), v0),
            _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i + 32u)), v1));
        const __m256i p1b = _mm256_xor_si256(
            _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src2 + i + 32u)), v2),
            _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src3 + i + 32u)), v3));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), _mm256_xor_si256(p0a, p0b)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u)), _mm256_xor_si256(p1a, p1b)));
    }
    for (; i + 32u <= bytes; i += 32u) {
        const __m256i pa = _mm256_xor_si256(
            _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + i)), v0),
            _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + i)), v1));
        const __m256i pb = _mm256_xor_si256(
            _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src2 + i)), v2),
            _mm256_gf2p8mul_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src3 + i)), v3));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), _mm256_xor_si256(pa, pb)));
    }
    if (i + 16u <= bytes) {
        const __m128i pa = _mm_xor_si128(
            _mm_gf2p8mul_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src0 + i)), _mm256_castsi256_si128(v0)),
            _mm_gf2p8mul_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src1 + i)), _mm256_castsi256_si128(v1)));
        const __m128i pb = _mm_xor_si128(
            _mm_gf2p8mul_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src2 + i)), _mm256_castsi256_si128(v2)),
            _mm_gf2p8mul_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src3 + i)), _mm256_castsi256_si128(v3)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
            _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + i)), _mm_xor_si128(pa, pb)));
        i += 16u;
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(
            dst[i] ^ avx2_gfni_gf8_scalar_byte(c0, src0[i]) ^ avx2_gfni_gf8_scalar_byte(c1, src1[i]) ^
            avx2_gfni_gf8_scalar_byte(c2, src2[i]) ^ avx2_gfni_gf8_scalar_byte(c3, src3[i]));
    }
}

LYNX_NOINLINE void xor_multi_region_avx2_gfni(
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
        if (accumulate) xor_avx2_gfni(dst, srcs[0], bytes);
        else if (dst != srcs[0]) std::memmove(dst, srcs[0], bytes);
        return;
    }
    if (src_count == 2u && !accumulate) {
        xor_diff_avx2_gfni(srcs[0], srcs[1], dst, bytes);
        return;
    }
    for (std::size_t off = 0u; off < bytes; off += kAvx2GfniStripBytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kAvx2GfniStripBytes) ? rem : kAvx2GfniStripBytes;
        bool acc = accumulate;
        std::size_t k = 0u;
        while (k < src_count) {
            const std::size_t cnt = (src_count - k >= 8u) ? 8u : (src_count - k);
            const uint8_t* ptrs[8];
            for (std::size_t j = 0u; j < cnt; ++j) ptrs[j] = srcs[k + j] + off;
            avx2_gfni_xor_multi_chunk(dst + off, ptrs, cnt, len, acc);
            acc = true;
            k += cnt;
        }
    }
}

LYNX_NOINLINE void gf8_lincomb_avx2_gfni(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint8_t*        coeffs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    if (bytes == 0u) return;
    for (std::size_t off = 0u; off < bytes; off += kAvx2GfniStripBytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kAvx2GfniStripBytes) ? rem : kAvx2GfniStripBytes;
        bool acc = accumulate;
        const uint8_t* ptrs[4];
        uint8_t cf[4];
        std::size_t cnt = 0u;
        for (std::size_t k = 0u; k < src_count; ++k) {
            const uint8_t c = coeffs[k];
            if (c == 0u) continue;
            ptrs[cnt] = srcs[k] + off;
            cf[cnt]   = c;
            ++cnt;
            if (cnt == 4u) {
                avx2_gfni_gf8_lincomb_chunk(dst + off, ptrs, cf, 4u, len, acc);
                acc = true;
                cnt = 0u;
            }
        }
        if (cnt > 0u) {
            avx2_gfni_gf8_lincomb_chunk(dst + off, ptrs, cf, cnt, len, acc);
            acc = true;
        }
        if (!acc) std::memset(dst + off, 0, len);
    }
}

LYNX_NOINLINE void gf8_mul_add_batch_avx2_gfni(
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
        gf8_lincomb_avx2_gfni(outputs[0], inputs, matrix, cols, bytes, accumulate);
        return;
    }
    const std::size_t strip_bytes = (cols >= 32u) ? 2048u : kAvx2GfniStripBytes;
    for (std::size_t off = 0u; off < bytes; off += strip_bytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < strip_bytes) ? rem : strip_bytes;
        std::size_t r = 0u;
        while (r < rows) {
            const std::size_t rb = (rows - r >= 4u) ? 4u : (rows - r);
            uint8_t* outs[4];
            for (std::size_t j = 0u; j < rb; ++j) outs[j] = outputs[r + j] + off;

            bool acc = accumulate;
            const uint8_t* srcs[2];
            uint8_t cm[4][2];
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
                if (cb == 2u) {
                    avx2_gfni_gf8_tile_small(outs, rb, srcs, 2u, cm, len, acc);
                    acc = true;
                    cb = 0u;
                }
            }
            if (cb > 0u) {
                avx2_gfni_gf8_tile_small(outs, rb, srcs, cb, cm, len, acc);
                acc = true;
            }
            if (!acc) {
                for (std::size_t j = 0u; j < rb; ++j) std::memset(outs[j], 0, len);
            }
            r += rb;
        }
    }
}

LYNX_NOINLINE void gf8_matvec_avx2_gfni(
    const uint8_t*        matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    gf8_mul_add_batch_avx2_gfni(matrix, rows, cols, inputs, outputs, bytes, accumulate);
}

LYNX_NOINLINE void gf16_mul_avx2_gfni(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u) return;
    if (coeff == 0u) { std::memset(dst, 0, n); return; }
    if (coeff == 1u) { if (dst != src) std::memmove(dst, src, n); return; }
    if ((coeff >> 8u) == 0u) {
        gf8_mul_avx2_gfni(dst, src, static_cast<uint8_t>(coeff & 0xFFu), n);
        return;
    }
    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
    std::size_t i = 0u;
    if (n >= 64u) {
        const __m256i deint = avx2_gfni_deint_mask256();
        const __m256i vk0   = avx2_gfni_bcast256(k0);
        const __m256i vk1b  = avx2_gfni_bcast256(k1b);
        const __m256i vk01  = avx2_gfni_bcast256(k01);
        for (; i + 64u <= n; i += 64u) {
            const __m256i a0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), deint);
            const __m256i a1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)), deint);
            const __m256i x0 = _mm256_unpacklo_epi64(a0, a1);
            const __m256i x1 = _mm256_unpackhi_epi64(a0, a1);
            const __m256i t0 = _mm256_gf2p8mul_epi8(x0, vk0);
            const __m256i t1 = _mm256_gf2p8mul_epi8(x1, vk1b);
            const __m256i t2 = _mm256_gf2p8mul_epi8(_mm256_xor_si256(x0, x1), vk01);
            const __m256i y0 = _mm256_xor_si256(t0, t1);
            const __m256i y1 = _mm256_xor_si256(t2, t0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_unpacklo_epi8(y0, y1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), _mm256_unpackhi_epi8(y0, y1));
        }
    }
    avx2_gfni_gf16_tail(dst, src, k0, k1b, k01, i, n, false);
}

LYNX_NOINLINE void gf16_muladd_avx2_gfni(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u || coeff == 0u) return;
    if (coeff == 1u) { xor_avx2_gfni(dst, src, n); return; }
    if ((coeff >> 8u) == 0u) {
        gf8_muladd_avx2_gfni(dst, src, static_cast<uint8_t>(coeff & 0xFFu), n);
        return;
    }
    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
    std::size_t i = 0u;
    if (n >= 64u) {
        const __m256i deint = avx2_gfni_deint_mask256();
        const __m256i vk0   = avx2_gfni_bcast256(k0);
        const __m256i vk1b  = avx2_gfni_bcast256(k1b);
        const __m256i vk01  = avx2_gfni_bcast256(k01);
        for (; i + 64u <= n; i += 64u) {
            const __m256i a0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)), deint);
            const __m256i a1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u)), deint);
            const __m256i x0 = _mm256_unpacklo_epi64(a0, a1);
            const __m256i x1 = _mm256_unpackhi_epi64(a0, a1);
            const __m256i t0 = _mm256_gf2p8mul_epi8(x0, vk0);
            const __m256i t1 = _mm256_gf2p8mul_epi8(x1, vk1b);
            const __m256i t2 = _mm256_gf2p8mul_epi8(_mm256_xor_si256(x0, x1), vk01);
            const __m256i y0 = _mm256_xor_si256(t0, t1);
            const __m256i y1 = _mm256_xor_si256(t2, t0);
            const __m256i r0 = _mm256_unpacklo_epi8(y0, y1);
            const __m256i r1 = _mm256_unpackhi_epi8(y0, y1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i)), r0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i + 32u)), r1));
        }
    }
    avx2_gfni_gf16_tail(dst, src, k0, k1b, k01, i, n, true);
}

LYNX_NOINLINE void gf16_mul_add_batch_avx2_gfni(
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
    if (n < 64u) {
        avx2_gfni_gf16_matvec_tail(matrix, 0u, rows, cols, inputs, outputs, 0u, n, accumulate);
        return;
    }

    alignas(32) uint8_t acc_lo[4][kAvx2GfniGf16LaneStrip];
    alignas(32) uint8_t acc_hi[4][kAvx2GfniGf16LaneStrip];
    alignas(32) uint8_t x_lo[kAvx2GfniGf16LaneStrip];
    alignas(32) uint8_t x_hi[kAvx2GfniGf16LaneStrip];
    alignas(32) uint8_t x_01[kAvx2GfniGf16LaneStrip];

    for (std::size_t off = 0u; off < n; off += kAvx2GfniGf16Strip) {
        const std::size_t rem     = n - off;
        const std::size_t len     = (rem < kAvx2GfniGf16Strip) ? rem : kAvx2GfniGf16Strip;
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
                const __m256i deint = avx2_gfni_deint_mask256();
                for (std::size_t c = 0u; c < cols; ++c) {
                    uint16_t cf[4];
                    uint16_t mask_nz = 0u;
                    for (std::size_t j = 0u; j < rb; ++j) {
                        cf[j]   = matrix[(r + j) * cols + c];
                        mask_nz = static_cast<uint16_t>(mask_nz | cf[j]);
                    }
                    if (mask_nz == 0u) continue;
                    const uint8_t* const inp = inputs[c] + off;
                    for (std::size_t i = 0u, li = 0u; i < vec_end; i += 64u, li += 32u) {
                        const __m256i a0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(inp + i)), deint);
                        const __m256i a1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(inp + i + 32u)), deint);
                        const __m256i xl = _mm256_unpacklo_epi64(a0, a1);
                        const __m256i xh = _mm256_unpackhi_epi64(a0, a1);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(x_lo + li), xl);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(x_hi + li), xh);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(x_01 + li), _mm256_xor_si256(xl, xh));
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
                            const __m256i vk0 = avx2_gfni_bcast256(static_cast<uint8_t>(cv & 0xFFu));
                            for (std::size_t li = 0u; li < lane_b; li += 32u) {
                                _mm256_store_si256(reinterpret_cast<__m256i*>(alo + li), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(alo + li)), _mm256_gf2p8mul_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(x_lo + li)), vk0)));
                                _mm256_store_si256(reinterpret_cast<__m256i*>(ahi + li), _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(ahi + li)), _mm256_gf2p8mul_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(x_hi + li)), vk0)));
                            }
                        } else {
                            const uint8_t k0 = static_cast<uint8_t>(cv & 0xFFu);
                            const uint8_t k1 = static_cast<uint8_t>((cv >> 8u) & 0xFFu);
                            const __m256i vk0  = avx2_gfni_bcast256(k0);
                            const __m256i vk1b = avx2_gfni_bcast256(kGf8Tables.x20[k1]);
                            const __m256i vk01 = avx2_gfni_bcast256(static_cast<uint8_t>(k0 ^ k1));
                            for (std::size_t li = 0u; li < lane_b; li += 32u) {
                                const __m256i t0 = _mm256_gf2p8mul_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(x_lo + li)), vk0);
                                const __m256i t1 = _mm256_gf2p8mul_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(x_hi + li)), vk1b);
                                const __m256i t2 = _mm256_gf2p8mul_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(x_01 + li)), vk01);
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
                avx2_gfni_gf16_matvec_tail(matrix, r, rb, cols, inputs, outputs, off + vec_end, len - vec_end, accumulate);
            }
            r += rb;
        }
    }
}

LYNX_NOINLINE void gf16_matvec_avx2_gfni(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    gf16_mul_add_batch_avx2_gfni(matrix, rows, cols, inputs, outputs, bytes, accumulate);
}

LYNX_NOINLINE void gf16_lincomb_avx2_gfni(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint16_t*       coeffs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    gf16_mul_add_batch_avx2_gfni(coeffs, 1u, src_count, srcs, &dst, bytes, accumulate);
}

LYNX_NOINLINE void gf32_mul_add_batch_avx2_gfni(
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

    constexpr std::size_t kStripBytes = kAvx2GfniGf32LaneStrip * 4u;
    alignas(32) uint8_t acc[4][4][kAvx2GfniGf32LaneStrip];
    alignas(32) uint8_t xl[4][kAvx2GfniGf32LaneStrip];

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
                    const __m256i deint4 = avx2_gfni_deint4_mask256();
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
                            avx2_gfni_gf32_lane_mac(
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
                        const uint16_t k1x = avx2_gfni_gf16_x2000(k1);
                        const uint16_t k01 = static_cast<uint16_t>(k0 ^ k1);
                        for (std::size_t i = 0u; i < tlen; i += 4u) {
                            const uint16_t x0 = avx2_gfni_load_u16(inp + i);
                            const uint16_t x1 = avx2_gfni_load_u16(inp + i + 2u);
                            const uint16_t t0 = avx2_gfni_gf16_mul_u16(k0, x0);
                            const uint16_t t1 = avx2_gfni_gf16_mul_u16(k1x, x1);
                            const uint16_t t2 = avx2_gfni_gf16_mul_u16(k01, static_cast<uint16_t>(x0 ^ x1));
                            const uint16_t y0 = static_cast<uint16_t>(t0 ^ t1);
                            const uint16_t y1 = static_cast<uint16_t>(t2 ^ t0);
                            if (init) {
                                avx2_gfni_store_u16(out + i, static_cast<uint16_t>(avx2_gfni_load_u16(out + i) ^ y0));
                                avx2_gfni_store_u16(out + i + 2u, static_cast<uint16_t>(avx2_gfni_load_u16(out + i + 2u) ^ y1));
                            } else {
                                avx2_gfni_store_u16(out + i, y0);
                                avx2_gfni_store_u16(out + i + 2u, y1);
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

LYNX_NOINLINE void gf32_lincomb_avx2_gfni(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint32_t*       coeffs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    gf32_mul_add_batch_avx2_gfni(coeffs, 1u, src_count, srcs, &dst, bytes, accumulate);
}

LYNX_NOINLINE void gf32_split_matvec_avx2_gfni(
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
    if (half_n < 64u) {
        gf32_split_matvec_scalar(matrix, rows, cols, inputs, outputs, plane_bytes, num_blocks, accumulate);
        return;
    }

    constexpr std::size_t kHalfStrip = kAvx2GfniGf32LaneStrip * 2u;
    alignas(32) uint8_t acc[4][4][kAvx2GfniGf32LaneStrip];
    alignas(32) uint8_t xl[4][kAvx2GfniGf32LaneStrip];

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
                    const __m256i deint = avx2_gfni_deint_mask256();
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
                            avx2_gfni_gf32_lane_mac(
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
                        const __m256i deint = avx2_gfni_deint_mask256();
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
                                avx2_gfni_gf32_lane_mac(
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
                            const uint16_t k1x = avx2_gfni_gf16_x2000(k1);
                            const uint16_t k01 = static_cast<uint16_t>(k0 ^ k1);
                            for (std::size_t i = 0u; i < tlen; i += 2u) {
                                const uint16_t x0 = avx2_gfni_load_u16(s0 + i);
                                const uint16_t x1 = avx2_gfni_load_u16(s1 + i);
                                const uint16_t t0 = avx2_gfni_gf16_mul_u16(k0, x0);
                                const uint16_t t1 = avx2_gfni_gf16_mul_u16(k1x, x1);
                                const uint16_t t2 = avx2_gfni_gf16_mul_u16(k01, static_cast<uint16_t>(x0 ^ x1));
                                const uint16_t y0 = static_cast<uint16_t>(t0 ^ t1);
                                const uint16_t y1 = static_cast<uint16_t>(t2 ^ t0);
                                if (init) {
                                    avx2_gfni_store_u16(d0 + i, static_cast<uint16_t>(avx2_gfni_load_u16(d0 + i) ^ y0));
                                    avx2_gfni_store_u16(d1 + i, static_cast<uint16_t>(avx2_gfni_load_u16(d1 + i) ^ y1));
                                } else {
                                    avx2_gfni_store_u16(d0 + i, y0);
                                    avx2_gfni_store_u16(d1 + i, y1);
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

LYNX_NOINLINE void aos16_to_soa16_avx2_gfni(
    const uint8_t*  src,
    uint8_t* const* dst_lanes,
    std::size_t     n_stripes) noexcept {
    std::size_t s = 0u;
    alignas(32) uint8_t top[8][32];
    for (; s + 32u <= n_stripes; s += 32u) {
        __m256i r0 = avx2_gfni_load_2x16(src, s, 0u);
        __m256i r1 = avx2_gfni_load_2x16(src, s, 1u);
        __m256i r2 = avx2_gfni_load_2x16(src, s, 2u);
        __m256i r3 = avx2_gfni_load_2x16(src, s, 3u);
        __m256i r4 = avx2_gfni_load_2x16(src, s, 4u);
        __m256i r5 = avx2_gfni_load_2x16(src, s, 5u);
        __m256i r6 = avx2_gfni_load_2x16(src, s, 6u);
        __m256i r7 = avx2_gfni_load_2x16(src, s, 7u);
        avx2_gfni_t8_s123(r0, r1, r2, r3, r4, r5, r6, r7);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[0]), r0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[1]), r1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[2]), r2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[3]), r3);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[4]), r4);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[5]), r5);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[6]), r6);
        _mm256_store_si256(reinterpret_cast<__m256i*>(top[7]), r7);

        r0 = avx2_gfni_load_2x16(src, s, 8u);
        r1 = avx2_gfni_load_2x16(src, s, 9u);
        r2 = avx2_gfni_load_2x16(src, s, 10u);
        r3 = avx2_gfni_load_2x16(src, s, 11u);
        r4 = avx2_gfni_load_2x16(src, s, 12u);
        r5 = avx2_gfni_load_2x16(src, s, 13u);
        r6 = avx2_gfni_load_2x16(src, s, 14u);
        r7 = avx2_gfni_load_2x16(src, s, 15u);
        avx2_gfni_t8_s123(r0, r1, r2, r3, r4, r5, r6, r7);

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
        avx2_gfni_t8_s123_128(r0, r1, r2, r3, r4, r5, r6, r7);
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
        avx2_gfni_t8_s123_128(r0, r1, r2, r3, r4, r5, r6, r7);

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

LYNX_NOINLINE void soa16_to_aos16_avx2_gfni(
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
        avx2_gfni_t8_s123(r0, r1, r2, r3, r4, r5, r6, r7);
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
        avx2_gfni_t8_s123(r0, r1, r2, r3, r4, r5, r6, r7);

        const __m256i t0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[0]));
        avx2_gfni_store_2x16(dst, s, 0u,  _mm256_unpacklo_epi64(t0, r0));
        avx2_gfni_store_2x16(dst, s, 1u,  _mm256_unpackhi_epi64(t0, r0));
        const __m256i t1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[1]));
        avx2_gfni_store_2x16(dst, s, 2u,  _mm256_unpacklo_epi64(t1, r1));
        avx2_gfni_store_2x16(dst, s, 3u,  _mm256_unpackhi_epi64(t1, r1));
        const __m256i t2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[2]));
        avx2_gfni_store_2x16(dst, s, 4u,  _mm256_unpacklo_epi64(t2, r2));
        avx2_gfni_store_2x16(dst, s, 5u,  _mm256_unpackhi_epi64(t2, r2));
        const __m256i t3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[3]));
        avx2_gfni_store_2x16(dst, s, 6u,  _mm256_unpacklo_epi64(t3, r3));
        avx2_gfni_store_2x16(dst, s, 7u,  _mm256_unpackhi_epi64(t3, r3));
        const __m256i t4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[4]));
        avx2_gfni_store_2x16(dst, s, 8u,  _mm256_unpacklo_epi64(t4, r4));
        avx2_gfni_store_2x16(dst, s, 9u,  _mm256_unpackhi_epi64(t4, r4));
        const __m256i t5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[5]));
        avx2_gfni_store_2x16(dst, s, 10u, _mm256_unpacklo_epi64(t5, r5));
        avx2_gfni_store_2x16(dst, s, 11u, _mm256_unpackhi_epi64(t5, r5));
        const __m256i t6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[6]));
        avx2_gfni_store_2x16(dst, s, 12u, _mm256_unpacklo_epi64(t6, r6));
        avx2_gfni_store_2x16(dst, s, 13u, _mm256_unpackhi_epi64(t6, r6));
        const __m256i t7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(top[7]));
        avx2_gfni_store_2x16(dst, s, 14u, _mm256_unpacklo_epi64(t7, r7));
        avx2_gfni_store_2x16(dst, s, 15u, _mm256_unpackhi_epi64(t7, r7));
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
        avx2_gfni_t8_s123_128(r0, r1, r2, r3, r4, r5, r6, r7);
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
        avx2_gfni_t8_s123_128(r0, r1, r2, r3, r4, r5, r6, r7);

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

} // namespace lynx_internal
