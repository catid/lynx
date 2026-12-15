/*
 * lynx_sha256_avx512.cpp — Isolated x86-64 AVX-512 (F+BW+VL+DQ) 16-Lane
 * Multi-Buffer FIPS 180-4 SHA-256 Block Compressor.
 *
 * Uses strictly AVX-512F + AVX-512BW (vprord + vpternlogd + vpshufb + vshufi32x4);
 * 0 VBMI/VBMI2/CD/VPOPCNTDQ, 0 GFNI, 0 PCLMUL, 0 SHA-NI, 0 BMI/POPCNT,
 * 0 COMDATs, 0 .init_array.
 */

#include "integrity/lynx_sha256_mb.hpp"

#include <immintrin.h>

namespace lynx_internal {
namespace integrity {

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define LYNX_SHA_AVX512_INLINE __attribute__((always_inline)) inline
#else
#define LYNX_SHA_AVX512_INLINE inline
#endif

alignas(64) constexpr uint32_t kAvx512Sha256K[64] = {
    0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u,
    0x3956C25Bu, 0x59F111F1u, 0x923F82A4u, 0xAB1C5ED5u,
    0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u,
    0x72BE5D74u, 0x80DEB1FEu, 0x9BDC06A7u, 0xC19BF174u,
    0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu,
    0x2DE92C6Fu, 0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu,
    0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u,
    0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u,
    0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu, 0x53380D13u,
    0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u,
    0xA2BFE8A1u, 0xA81A664Bu, 0xC24B8B70u, 0xC76C51A3u,
    0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u,
    0x19A4C116u, 0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u,
    0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
    0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u,
    0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u, 0xC67178F2u,
};

LYNX_SHA_AVX512_INLINE __m512i avx512_sha_s0(__m512i x) noexcept {
    return _mm512_ternarylogic_epi32(
        _mm512_ror_epi32(x, 7),
        _mm512_ror_epi32(x, 18),
        _mm512_srli_epi32(x, 3),
        0x96);
}

LYNX_SHA_AVX512_INLINE __m512i avx512_sha_s1(__m512i x) noexcept {
    return _mm512_ternarylogic_epi32(
        _mm512_ror_epi32(x, 17),
        _mm512_ror_epi32(x, 19),
        _mm512_srli_epi32(x, 10),
        0x96);
}

LYNX_SHA_AVX512_INLINE __m512i avx512_sha_S0(__m512i x) noexcept {
    return _mm512_ternarylogic_epi32(
        _mm512_ror_epi32(x, 2),
        _mm512_ror_epi32(x, 13),
        _mm512_ror_epi32(x, 22),
        0x96);
}

LYNX_SHA_AVX512_INLINE __m512i avx512_sha_S1(__m512i x) noexcept {
    return _mm512_ternarylogic_epi32(
        _mm512_ror_epi32(x, 6),
        _mm512_ror_epi32(x, 11),
        _mm512_ror_epi32(x, 25),
        0x96);
}

LYNX_SHA_AVX512_INLINE __m512i avx512_sha_ch(__m512i e, __m512i f, __m512i g) noexcept {
    return _mm512_ternarylogic_epi32(e, f, g, 0xCA);
}

LYNX_SHA_AVX512_INLINE __m512i avx512_sha_maj(__m512i a, __m512i b, __m512i c) noexcept {
    return _mm512_ternarylogic_epi32(a, b, c, 0xE8);
}

LYNX_SHA_AVX512_INLINE void avx512_sha_load_transpose_16x16(
    const uint8_t* const p[16],
    __m512i              bswap_mask,
    __m512i              out_w[16]) noexcept {
    __m512i r[16];
    for (unsigned l = 0u; l < 16u; ++l) {
        r[l] = _mm512_shuffle_epi8(
            _mm512_loadu_si512(reinterpret_cast<const void*>(p[l])),
            bswap_mask);
    }

    __m512i u[16];
    for (unsigned q = 0u; q < 4u; ++q) {
        const unsigned base = q * 4u;
        const __m512i t0 = _mm512_unpacklo_epi32(r[base + 0u], r[base + 1u]);
        const __m512i t1 = _mm512_unpackhi_epi32(r[base + 0u], r[base + 1u]);
        const __m512i t2 = _mm512_unpacklo_epi32(r[base + 2u], r[base + 3u]);
        const __m512i t3 = _mm512_unpackhi_epi32(r[base + 2u], r[base + 3u]);

        u[base + 0u] = _mm512_unpacklo_epi64(t0, t2);
        u[base + 1u] = _mm512_unpackhi_epi64(t0, t2);
        u[base + 2u] = _mm512_unpacklo_epi64(t1, t3);
        u[base + 3u] = _mm512_unpackhi_epi64(t1, t3);
    }

    for (unsigned k = 0u; k < 4u; ++k) {
        const __m512i v0 = _mm512_shuffle_i32x4(u[0u + k], u[4u + k],  _MM_SHUFFLE(1, 0, 1, 0));
        const __m512i v1 = _mm512_shuffle_i32x4(u[8u + k], u[12u + k], _MM_SHUFFLE(1, 0, 1, 0));
        const __m512i v2 = _mm512_shuffle_i32x4(u[0u + k], u[4u + k],  _MM_SHUFFLE(3, 2, 3, 2));
        const __m512i v3 = _mm512_shuffle_i32x4(u[8u + k], u[12u + k], _MM_SHUFFLE(3, 2, 3, 2));

        out_w[0u + k]  = _mm512_shuffle_i32x4(v0, v1, _MM_SHUFFLE(2, 0, 2, 0));
        out_w[4u + k]  = _mm512_shuffle_i32x4(v0, v1, _MM_SHUFFLE(3, 1, 3, 1));
        out_w[8u + k]  = _mm512_shuffle_i32x4(v2, v3, _MM_SHUFFLE(2, 0, 2, 0));
        out_w[12u + k] = _mm512_shuffle_i32x4(v2, v3, _MM_SHUFFLE(3, 1, 3, 1));
    }
}

} // namespace

#if defined(LYNX_HAS_AVX512_KERNELS)
void sha256_compress_x16_avx512(
    uint32_t             state[8][16],
    const uint8_t* const blocks[16],
    std::size_t          num_blocks) noexcept {
    if (num_blocks == 0u) {
        return;
    }

    const __m128i bswap128 = _mm_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    const __m512i bswap_mask = _mm512_broadcast_i32x4(bswap128);

    __m512i s0 = _mm512_loadu_si512(reinterpret_cast<const void*>(state[0]));
    __m512i s1 = _mm512_loadu_si512(reinterpret_cast<const void*>(state[1]));
    __m512i s2 = _mm512_loadu_si512(reinterpret_cast<const void*>(state[2]));
    __m512i s3 = _mm512_loadu_si512(reinterpret_cast<const void*>(state[3]));
    __m512i s4 = _mm512_loadu_si512(reinterpret_cast<const void*>(state[4]));
    __m512i s5 = _mm512_loadu_si512(reinterpret_cast<const void*>(state[5]));
    __m512i s6 = _mm512_loadu_si512(reinterpret_cast<const void*>(state[6]));
    __m512i s7 = _mm512_loadu_si512(reinterpret_cast<const void*>(state[7]));

    const uint8_t* cur[16];
    for (unsigned l = 0u; l < 16u; ++l) {
        cur[l] = blocks[l];
    }

    for (std::size_t blk = 0u; blk < num_blocks; ++blk) {
        __m512i w[16];
        avx512_sha_load_transpose_16x16(cur, bswap_mask, w);
        for (unsigned l = 0u; l < 16u; ++l) {
            cur[l] += 64u;
        }

        __m512i a = s0;
        __m512i b = s1;
        __m512i c = s2;
        __m512i d = s3;
        __m512i e = s4;
        __m512i f = s5;
        __m512i g = s6;
        __m512i h = s7;

        for (unsigned i = 0u; i < 64u; ++i) {
            if (i >= 16u) {
                const unsigned idx = i & 15u;
                const __m512i t_s0 = avx512_sha_s0(w[(idx + 1u) & 15u]);
                const __m512i t_s1 = avx512_sha_s1(w[(idx + 14u) & 15u]);
                w[idx] = _mm512_add_epi32(
                    _mm512_add_epi32(w[idx], w[(idx + 9u) & 15u]),
                    _mm512_add_epi32(t_s0, t_s1));
            }
            const __m512i wi = w[i & 15u];
            const __m512i kv = _mm512_set1_epi32(static_cast<int>(kAvx512Sha256K[i]));
            const __m512i t1 = _mm512_add_epi32(
                _mm512_add_epi32(h, avx512_sha_S1(e)),
                _mm512_add_epi32(avx512_sha_ch(e, f, g), _mm512_add_epi32(kv, wi)));
            const __m512i t2 = _mm512_add_epi32(avx512_sha_S0(a), avx512_sha_maj(a, b, c));

            h = g;
            g = f;
            f = e;
            e = _mm512_add_epi32(d, t1);
            d = c;
            c = b;
            b = a;
            a = _mm512_add_epi32(t1, t2);
        }

        s0 = _mm512_add_epi32(s0, a);
        s1 = _mm512_add_epi32(s1, b);
        s2 = _mm512_add_epi32(s2, c);
        s3 = _mm512_add_epi32(s3, d);
        s4 = _mm512_add_epi32(s4, e);
        s5 = _mm512_add_epi32(s5, f);
        s6 = _mm512_add_epi32(s6, g);
        s7 = _mm512_add_epi32(s7, h);
    }

    _mm512_storeu_si512(reinterpret_cast<void*>(state[0]), s0);
    _mm512_storeu_si512(reinterpret_cast<void*>(state[1]), s1);
    _mm512_storeu_si512(reinterpret_cast<void*>(state[2]), s2);
    _mm512_storeu_si512(reinterpret_cast<void*>(state[3]), s3);
    _mm512_storeu_si512(reinterpret_cast<void*>(state[4]), s4);
    _mm512_storeu_si512(reinterpret_cast<void*>(state[5]), s5);
    _mm512_storeu_si512(reinterpret_cast<void*>(state[6]), s6);
    _mm512_storeu_si512(reinterpret_cast<void*>(state[7]), s7);
}
#endif

} // namespace integrity
} // namespace lynx_internal
