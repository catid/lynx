#if defined(__x86_64__) || defined(_M_X64)
/*
 * lynx_sha256_avx512.cpp — Isolated x86-64 AVX-512 (F+BW+VL+DQ) 16-Lane
 * Multi-Buffer FIPS 180-4 SHA-256 Block Compressor.
 *
 * Uses strictly AVX-512F + AVX-512BW (vprord + vpternlogd + vpshufb + vshufi32x4);
 * in-place 20-ZMM transpose + post-round state reload + non-loop single-block leaf
 * keeps live ZMMs <= 28 (strictly 0 %zmm stack spills anywhere in the TU on both
 * GCC and Clang), 0 VBMI/VBMI2/CD/VPOPCNTDQ, 0 GFNI, 0 PCLMUL, 0 SHA-NI,
 * 0 BMI/POPCNT, 0 COMDATs, 0 .init_array.
 */

#include "integrity/lynx_sha256_mb.hpp"

#include <immintrin.h>

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse3,ssse3,sse4.1,sse4.2,avx,avx2,avx512f,avx512bw,avx512vl,avx512dq"))), apply_to=function)
#endif

namespace lynx_internal {
namespace integrity {

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define LYNX_SHA_AVX512_INLINE __attribute__((always_inline)) inline
#else
#define LYNX_SHA_AVX512_INLINE inline
#endif

alignas(64) constexpr uint8_t kAvx512ShaBswap64[64] = {
    3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
    3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
    3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
    3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
};

alignas(64) constexpr int32_t kAvx512Sha256K[64] = {
    static_cast<int32_t>(0x428A2F98u), static_cast<int32_t>(0x71374491u),
    static_cast<int32_t>(0xB5C0FBCFu), static_cast<int32_t>(0xE9B5DBA5u),
    static_cast<int32_t>(0x3956C25Bu), static_cast<int32_t>(0x59F111F1u),
    static_cast<int32_t>(0x923F82A4u), static_cast<int32_t>(0xAB1C5ED5u),
    static_cast<int32_t>(0xD807AA98u), static_cast<int32_t>(0x12835B01u),
    static_cast<int32_t>(0x243185BEu), static_cast<int32_t>(0x550C7DC3u),
    static_cast<int32_t>(0x72BE5D74u), static_cast<int32_t>(0x80DEB1FEu),
    static_cast<int32_t>(0x9BDC06A7u), static_cast<int32_t>(0xC19BF174u),
    static_cast<int32_t>(0xE49B69C1u), static_cast<int32_t>(0xEFBE4786u),
    static_cast<int32_t>(0x0FC19DC6u), static_cast<int32_t>(0x240CA1CCu),
    static_cast<int32_t>(0x2DE92C6Fu), static_cast<int32_t>(0x4A7484AAu),
    static_cast<int32_t>(0x5CB0A9DCu), static_cast<int32_t>(0x76F988DAu),
    static_cast<int32_t>(0x983E5152u), static_cast<int32_t>(0xA831C66Du),
    static_cast<int32_t>(0xB00327C8u), static_cast<int32_t>(0xBF597FC7u),
    static_cast<int32_t>(0xC6E00BF3u), static_cast<int32_t>(0xD5A79147u),
    static_cast<int32_t>(0x06CA6351u), static_cast<int32_t>(0x14292967u),
    static_cast<int32_t>(0x27B70A85u), static_cast<int32_t>(0x2E1B2138u),
    static_cast<int32_t>(0x4D2C6DFCu), static_cast<int32_t>(0x53380D13u),
    static_cast<int32_t>(0x650A7354u), static_cast<int32_t>(0x766A0ABBu),
    static_cast<int32_t>(0x81C2C92Eu), static_cast<int32_t>(0x92722C85u),
    static_cast<int32_t>(0xA2BFE8A1u), static_cast<int32_t>(0xA81A664Bu),
    static_cast<int32_t>(0xC24B8B70u), static_cast<int32_t>(0xC76C51A3u),
    static_cast<int32_t>(0xD192E819u), static_cast<int32_t>(0xD6990624u),
    static_cast<int32_t>(0xF40E3585u), static_cast<int32_t>(0x106AA070u),
    static_cast<int32_t>(0x19A4C116u), static_cast<int32_t>(0x1E376C08u),
    static_cast<int32_t>(0x2748774Cu), static_cast<int32_t>(0x34B0BCB5u),
    static_cast<int32_t>(0x391C0CB3u), static_cast<int32_t>(0x4ED8AA4Au),
    static_cast<int32_t>(0x5B9CCA4Fu), static_cast<int32_t>(0x682E6FF3u),
    static_cast<int32_t>(0x748F82EEu), static_cast<int32_t>(0x78A5636Fu),
    static_cast<int32_t>(0x84C87814u), static_cast<int32_t>(0x8CC70208u),
    static_cast<int32_t>(0x90BEFFFAu), static_cast<int32_t>(0xA4506CEBu),
    static_cast<int32_t>(0xBEF9A3F7u), static_cast<int32_t>(0xC67178F2u),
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

/* In-place 16x16 32-bit transpose using <= 21 ZMMs (0 stack spills). */
LYNX_SHA_AVX512_INLINE void avx512_sha_load_transpose_16x16_inplace(
    const uint8_t* const p[16],
    std::size_t          byte_off,
    __m512i& w0,  __m512i& w1,  __m512i& w2,  __m512i& w3,
    __m512i& w4,  __m512i& w5,  __m512i& w6,  __m512i& w7,
    __m512i& w8,  __m512i& w9,  __m512i& w10, __m512i& w11,
    __m512i& w12, __m512i& w13, __m512i& w14, __m512i& w15) noexcept {
    {
        const __m512i bswap = _mm512_load_si512(reinterpret_cast<const void*>(kAvx512ShaBswap64));
        {
            const __m512i r0 = _mm512_shuffle_epi8(_mm512_loadu_si512(p[0] + byte_off), bswap);
            const __m512i r1 = _mm512_shuffle_epi8(_mm512_loadu_si512(p[1] + byte_off), bswap);
            const __m512i r2 = _mm512_shuffle_epi8(_mm512_loadu_si512(p[2] + byte_off), bswap);
            const __m512i r3 = _mm512_shuffle_epi8(_mm512_loadu_si512(p[3] + byte_off), bswap);
            const __m512i t0 = _mm512_unpacklo_epi32(r0, r1);
            const __m512i t1 = _mm512_unpackhi_epi32(r0, r1);
            const __m512i t2 = _mm512_unpacklo_epi32(r2, r3);
            const __m512i t3 = _mm512_unpackhi_epi32(r2, r3);
            w0 = _mm512_unpacklo_epi64(t0, t2);
            w1 = _mm512_unpackhi_epi64(t0, t2);
            w2 = _mm512_unpacklo_epi64(t1, t3);
            w3 = _mm512_unpackhi_epi64(t1, t3);
        }
        {
            const __m512i r0 = _mm512_shuffle_epi8(_mm512_loadu_si512(p[4] + byte_off), bswap);
            const __m512i r1 = _mm512_shuffle_epi8(_mm512_loadu_si512(p[5] + byte_off), bswap);
            const __m512i r2 = _mm512_shuffle_epi8(_mm512_loadu_si512(p[6] + byte_off), bswap);
            const __m512i r3 = _mm512_shuffle_epi8(_mm512_loadu_si512(p[7] + byte_off), bswap);
            const __m512i t0 = _mm512_unpacklo_epi32(r0, r1);
            const __m512i t1 = _mm512_unpackhi_epi32(r0, r1);
            const __m512i t2 = _mm512_unpacklo_epi32(r2, r3);
            const __m512i t3 = _mm512_unpackhi_epi32(r2, r3);
            w4 = _mm512_unpacklo_epi64(t0, t2);
            w5 = _mm512_unpackhi_epi64(t0, t2);
            w6 = _mm512_unpacklo_epi64(t1, t3);
            w7 = _mm512_unpackhi_epi64(t1, t3);
        }
        {
            const __m512i r0 = _mm512_shuffle_epi8(_mm512_loadu_si512(p[8] + byte_off),  bswap);
            const __m512i r1 = _mm512_shuffle_epi8(_mm512_loadu_si512(p[9] + byte_off),  bswap);
            const __m512i r2 = _mm512_shuffle_epi8(_mm512_loadu_si512(p[10] + byte_off), bswap);
            const __m512i r3 = _mm512_shuffle_epi8(_mm512_loadu_si512(p[11] + byte_off), bswap);
            const __m512i t0 = _mm512_unpacklo_epi32(r0, r1);
            const __m512i t1 = _mm512_unpackhi_epi32(r0, r1);
            const __m512i t2 = _mm512_unpacklo_epi32(r2, r3);
            const __m512i t3 = _mm512_unpackhi_epi32(r2, r3);
            w8  = _mm512_unpacklo_epi64(t0, t2);
            w9  = _mm512_unpackhi_epi64(t0, t2);
            w10 = _mm512_unpacklo_epi64(t1, t3);
            w11 = _mm512_unpackhi_epi64(t1, t3);
        }
        {
            const __m512i r0 = _mm512_shuffle_epi8(_mm512_loadu_si512(p[12] + byte_off), bswap);
            const __m512i r1 = _mm512_shuffle_epi8(_mm512_loadu_si512(p[13] + byte_off), bswap);
            const __m512i r2 = _mm512_shuffle_epi8(_mm512_loadu_si512(p[14] + byte_off), bswap);
            const __m512i r3 = _mm512_shuffle_epi8(_mm512_loadu_si512(p[15] + byte_off), bswap);
            const __m512i t0 = _mm512_unpacklo_epi32(r0, r1);
            const __m512i t1 = _mm512_unpackhi_epi32(r0, r1);
            const __m512i t2 = _mm512_unpacklo_epi32(r2, r3);
            const __m512i t3 = _mm512_unpackhi_epi32(r2, r3);
            w12 = _mm512_unpacklo_epi64(t0, t2);
            w13 = _mm512_unpackhi_epi64(t0, t2);
            w14 = _mm512_unpacklo_epi64(t1, t3);
            w15 = _mm512_unpackhi_epi64(t1, t3);
        }
    }

    {
        const __m512i v0 = _mm512_shuffle_i32x4(w0, w4,  _MM_SHUFFLE(1, 0, 1, 0));
        const __m512i v1 = _mm512_shuffle_i32x4(w8, w12, _MM_SHUFFLE(1, 0, 1, 0));
        const __m512i v2 = _mm512_shuffle_i32x4(w0, w4,  _MM_SHUFFLE(3, 2, 3, 2));
        const __m512i v3 = _mm512_shuffle_i32x4(w8, w12, _MM_SHUFFLE(3, 2, 3, 2));
        w0  = _mm512_shuffle_i32x4(v0, v1, _MM_SHUFFLE(2, 0, 2, 0));
        w4  = _mm512_shuffle_i32x4(v0, v1, _MM_SHUFFLE(3, 1, 3, 1));
        w8  = _mm512_shuffle_i32x4(v2, v3, _MM_SHUFFLE(2, 0, 2, 0));
        w12 = _mm512_shuffle_i32x4(v2, v3, _MM_SHUFFLE(3, 1, 3, 1));
    }
    {
        const __m512i v0 = _mm512_shuffle_i32x4(w1, w5,  _MM_SHUFFLE(1, 0, 1, 0));
        const __m512i v1 = _mm512_shuffle_i32x4(w9, w13, _MM_SHUFFLE(1, 0, 1, 0));
        const __m512i v2 = _mm512_shuffle_i32x4(w1, w5,  _MM_SHUFFLE(3, 2, 3, 2));
        const __m512i v3 = _mm512_shuffle_i32x4(w9, w13, _MM_SHUFFLE(3, 2, 3, 2));
        w1  = _mm512_shuffle_i32x4(v0, v1, _MM_SHUFFLE(2, 0, 2, 0));
        w5  = _mm512_shuffle_i32x4(v0, v1, _MM_SHUFFLE(3, 1, 3, 1));
        w9  = _mm512_shuffle_i32x4(v2, v3, _MM_SHUFFLE(2, 0, 2, 0));
        w13 = _mm512_shuffle_i32x4(v2, v3, _MM_SHUFFLE(3, 1, 3, 1));
    }
    {
        const __m512i v0 = _mm512_shuffle_i32x4(w2,  w6,  _MM_SHUFFLE(1, 0, 1, 0));
        const __m512i v1 = _mm512_shuffle_i32x4(w10, w14, _MM_SHUFFLE(1, 0, 1, 0));
        const __m512i v2 = _mm512_shuffle_i32x4(w2,  w6,  _MM_SHUFFLE(3, 2, 3, 2));
        const __m512i v3 = _mm512_shuffle_i32x4(w10, w14, _MM_SHUFFLE(3, 2, 3, 2));
        w2  = _mm512_shuffle_i32x4(v0, v1, _MM_SHUFFLE(2, 0, 2, 0));
        w6  = _mm512_shuffle_i32x4(v0, v1, _MM_SHUFFLE(3, 1, 3, 1));
        w10 = _mm512_shuffle_i32x4(v2, v3, _MM_SHUFFLE(2, 0, 2, 0));
        w14 = _mm512_shuffle_i32x4(v2, v3, _MM_SHUFFLE(3, 1, 3, 1));
    }
    {
        const __m512i v0 = _mm512_shuffle_i32x4(w3,  w7,  _MM_SHUFFLE(1, 0, 1, 0));
        const __m512i v1 = _mm512_shuffle_i32x4(w11, w15, _MM_SHUFFLE(1, 0, 1, 0));
        const __m512i v2 = _mm512_shuffle_i32x4(w3,  w7,  _MM_SHUFFLE(3, 2, 3, 2));
        const __m512i v3 = _mm512_shuffle_i32x4(w11, w15, _MM_SHUFFLE(3, 2, 3, 2));
        w3  = _mm512_shuffle_i32x4(v0, v1, _MM_SHUFFLE(2, 0, 2, 0));
        w7  = _mm512_shuffle_i32x4(v0, v1, _MM_SHUFFLE(3, 1, 3, 1));
        w11 = _mm512_shuffle_i32x4(v2, v3, _MM_SHUFFLE(2, 0, 2, 0));
        w15 = _mm512_shuffle_i32x4(v2, v3, _MM_SHUFFLE(3, 1, 3, 1));
    }
}

LYNX_SHA_AVX512_INLINE void avx512_sha_rnd0(
    __m512i a, __m512i b, __m512i c, __m512i& d,
    __m512i e, __m512i f, __m512i g, __m512i& h,
    __m512i wi, const int32_t* kp) noexcept {
    const __m512i t1 = _mm512_add_epi32(
        _mm512_add_epi32(h, avx512_sha_S1(e)),
        _mm512_add_epi32(avx512_sha_ch(e, f, g), _mm512_add_epi32(wi, _mm512_set1_epi32(*kp))));
    const __m512i t2 = _mm512_add_epi32(avx512_sha_S0(a), avx512_sha_maj(a, b, c));
    d = _mm512_add_epi32(d, t1);
    h = _mm512_add_epi32(t1, t2);
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+v"(d), "+v"(h));
#endif
}

LYNX_SHA_AVX512_INLINE void avx512_sha_rnd(
    __m512i a, __m512i b, __m512i c, __m512i& d,
    __m512i e, __m512i f, __m512i g, __m512i& h,
    __m512i& w0, __m512i w1, __m512i w9, __m512i w14,
    const int32_t* kp) noexcept {
    w0 = _mm512_add_epi32(
        _mm512_add_epi32(w0, w9),
        _mm512_add_epi32(avx512_sha_s0(w1), avx512_sha_s1(w14)));
    avx512_sha_rnd0(a, b, c, d, e, f, g, h, w0, kp);
}

#if defined(LYNX_HAS_AVX512_KERNELS)
LYNX_NOINLINE void avx512_sha_compress_one_block(
    uint32_t             state[8][16],
    const uint8_t* const p[16],
    std::size_t          byte_off,
    const int32_t*       k) noexcept {
    __m512i w0, w1, w2, w3, w4, w5, w6, w7;
    __m512i w8, w9, w10, w11, w12, w13, w14, w15;
    avx512_sha_load_transpose_16x16_inplace(
        p, byte_off, w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15);

    __m512i a = _mm512_loadu_si512(state[0]);
    __m512i b = _mm512_loadu_si512(state[1]);
    __m512i c = _mm512_loadu_si512(state[2]);
    __m512i d = _mm512_loadu_si512(state[3]);
    __m512i e = _mm512_loadu_si512(state[4]);
    __m512i f = _mm512_loadu_si512(state[5]);
    __m512i g = _mm512_loadu_si512(state[6]);
    __m512i h = _mm512_loadu_si512(state[7]);

    avx512_sha_rnd0(a, b, c, d, e, f, g, h, w0,  k + 0);
    avx512_sha_rnd0(h, a, b, c, d, e, f, g, w1,  k + 1);
    avx512_sha_rnd0(g, h, a, b, c, d, e, f, w2,  k + 2);
    avx512_sha_rnd0(f, g, h, a, b, c, d, e, w3,  k + 3);
    avx512_sha_rnd0(e, f, g, h, a, b, c, d, w4,  k + 4);
    avx512_sha_rnd0(d, e, f, g, h, a, b, c, w5,  k + 5);
    avx512_sha_rnd0(c, d, e, f, g, h, a, b, w6,  k + 6);
    avx512_sha_rnd0(b, c, d, e, f, g, h, a, w7,  k + 7);

    avx512_sha_rnd0(a, b, c, d, e, f, g, h, w8,  k + 8);
    avx512_sha_rnd0(h, a, b, c, d, e, f, g, w9,  k + 9);
    avx512_sha_rnd0(g, h, a, b, c, d, e, f, w10, k + 10);
    avx512_sha_rnd0(f, g, h, a, b, c, d, e, w11, k + 11);
    avx512_sha_rnd0(e, f, g, h, a, b, c, d, w12, k + 12);
    avx512_sha_rnd0(d, e, f, g, h, a, b, c, w13, k + 13);
    avx512_sha_rnd0(c, d, e, f, g, h, a, b, w14, k + 14);
    avx512_sha_rnd0(b, c, d, e, f, g, h, a, w15, k + 15);

#define LYNX_AVX512_BLK16(BASE) \
    avx512_sha_rnd(a, b, c, d, e, f, g, h, w0,  w1,  w9,  w14, k + (BASE) + 0);  \
    avx512_sha_rnd(h, a, b, c, d, e, f, g, w1,  w2,  w10, w15, k + (BASE) + 1);  \
    avx512_sha_rnd(g, h, a, b, c, d, e, f, w2,  w3,  w11, w0,  k + (BASE) + 2);  \
    avx512_sha_rnd(f, g, h, a, b, c, d, e, w3,  w4,  w12, w1,  k + (BASE) + 3);  \
    avx512_sha_rnd(e, f, g, h, a, b, c, d, w4,  w5,  w13, w2,  k + (BASE) + 4);  \
    avx512_sha_rnd(d, e, f, g, h, a, b, c, w5,  w6,  w14, w3,  k + (BASE) + 5);  \
    avx512_sha_rnd(c, d, e, f, g, h, a, b, w6,  w7,  w15, w4,  k + (BASE) + 6);  \
    avx512_sha_rnd(b, c, d, e, f, g, h, a, w7,  w8,  w0,  w5,  k + (BASE) + 7);  \
    avx512_sha_rnd(a, b, c, d, e, f, g, h, w8,  w9,  w1,  w6,  k + (BASE) + 8);  \
    avx512_sha_rnd(h, a, b, c, d, e, f, g, w9,  w10, w2,  w7,  k + (BASE) + 9);  \
    avx512_sha_rnd(g, h, a, b, c, d, e, f, w10, w11, w3,  w8,  k + (BASE) + 10); \
    avx512_sha_rnd(f, g, h, a, b, c, d, e, w11, w12, w4,  w9,  k + (BASE) + 11); \
    avx512_sha_rnd(e, f, g, h, a, b, c, d, w12, w13, w5,  w10, k + (BASE) + 12); \
    avx512_sha_rnd(d, e, f, g, h, a, b, c, w13, w14, w6,  w11, k + (BASE) + 13); \
    avx512_sha_rnd(c, d, e, f, g, h, a, b, w14, w15, w7,  w12, k + (BASE) + 14); \
    avx512_sha_rnd(b, c, d, e, f, g, h, a, w15, w0,  w8,  w13, k + (BASE) + 15)

    LYNX_AVX512_BLK16(16);
    LYNX_AVX512_BLK16(32);
    LYNX_AVX512_BLK16(48);
#undef LYNX_AVX512_BLK16

    _mm512_storeu_si512(state[0], _mm512_add_epi32(_mm512_loadu_si512(state[0]), a));
    _mm512_storeu_si512(state[1], _mm512_add_epi32(_mm512_loadu_si512(state[1]), b));
    _mm512_storeu_si512(state[2], _mm512_add_epi32(_mm512_loadu_si512(state[2]), c));
    _mm512_storeu_si512(state[3], _mm512_add_epi32(_mm512_loadu_si512(state[3]), d));
    _mm512_storeu_si512(state[4], _mm512_add_epi32(_mm512_loadu_si512(state[4]), e));
    _mm512_storeu_si512(state[5], _mm512_add_epi32(_mm512_loadu_si512(state[5]), f));
    _mm512_storeu_si512(state[6], _mm512_add_epi32(_mm512_loadu_si512(state[6]), g));
    _mm512_storeu_si512(state[7], _mm512_add_epi32(_mm512_loadu_si512(state[7]), h));
}
#endif

} // namespace

#if defined(LYNX_HAS_AVX512_KERNELS)
void sha256_compress_x16_avx512(
    uint32_t             state[8][16],
    const uint8_t* const blocks[16],
    std::size_t          num_blocks) noexcept {
    if (num_blocks == 0u) {
        return;
    }

    for (std::size_t blk = 0u; blk < num_blocks; ++blk) {
        avx512_sha_compress_one_block(state, blocks, blk * 64u, kAvx512Sha256K);
    }
}
#endif

} // namespace integrity
} // namespace lynx_internal

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute pop
#endif
#endif /* __x86_64__ || _M_X64 */
