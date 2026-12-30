#if defined(__x86_64__) || defined(_M_X64)
/*
 * lynx_sha256_ssse3.cpp — Isolated x86-64 Pure SSSE3 4-Lane Multi-Buffer
 * FIPS 180-4 SHA-256 Block Compressor.
 *
 * Uses strictly SSE2/SSSE3 (pshufb); 0 SSE4+, 0 VEX/AVX/AVX2/AVX-512,
 * 0 SHA-NI, 0 BMI/POPCNT, 0 COMDATs, 0 .init_array.
 */

#include "integrity/lynx_sha256_mb.hpp"

#include <tmmintrin.h>

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse3,ssse3"))), apply_to=function)
#endif

namespace lynx_internal {
namespace integrity {

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define LYNX_SHA_SSSE3_INLINE __attribute__((always_inline)) inline
#else
#define LYNX_SHA_SSSE3_INLINE inline
#endif

alignas(64) constexpr uint32_t kSsse3Sha256K[64] = {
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

#define LYNX_SSSE3_ROTR32(x, n) \
    _mm_or_si128(_mm_srli_epi32((x), (n)), _mm_slli_epi32((x), 32 - (n)))

LYNX_SHA_SSSE3_INLINE __m128i ssse3_sha_s0(__m128i x) noexcept {
    return _mm_xor_si128(
        _mm_xor_si128(LYNX_SSSE3_ROTR32(x, 7), LYNX_SSSE3_ROTR32(x, 18)),
        _mm_srli_epi32(x, 3));
}

LYNX_SHA_SSSE3_INLINE __m128i ssse3_sha_s1(__m128i x) noexcept {
    return _mm_xor_si128(
        _mm_xor_si128(LYNX_SSSE3_ROTR32(x, 17), LYNX_SSSE3_ROTR32(x, 19)),
        _mm_srli_epi32(x, 10));
}

LYNX_SHA_SSSE3_INLINE __m128i ssse3_sha_S0(__m128i x) noexcept {
    return _mm_xor_si128(
        _mm_xor_si128(LYNX_SSSE3_ROTR32(x, 2), LYNX_SSSE3_ROTR32(x, 13)),
        LYNX_SSSE3_ROTR32(x, 22));
}

LYNX_SHA_SSSE3_INLINE __m128i ssse3_sha_S1(__m128i x) noexcept {
    return _mm_xor_si128(
        _mm_xor_si128(LYNX_SSSE3_ROTR32(x, 6), LYNX_SSSE3_ROTR32(x, 11)),
        LYNX_SSSE3_ROTR32(x, 25));
}

LYNX_SHA_SSSE3_INLINE __m128i ssse3_sha_ch(__m128i e, __m128i f, __m128i g) noexcept {
    return _mm_xor_si128(g, _mm_and_si128(e, _mm_xor_si128(f, g)));
}

LYNX_SHA_SSSE3_INLINE __m128i ssse3_sha_maj(__m128i a, __m128i b, __m128i c) noexcept {
    return _mm_or_si128(
        _mm_and_si128(a, _mm_or_si128(b, c)),
        _mm_and_si128(b, c));
}

LYNX_SHA_SSSE3_INLINE void ssse3_sha_load_transpose_4x4(
    const uint8_t* p0,
    const uint8_t* p1,
    const uint8_t* p2,
    const uint8_t* p3,
    __m128i        bswap_mask,
    __m128i&       w0,
    __m128i&       w1,
    __m128i&       w2,
    __m128i&       w3) noexcept {
    const __m128i r0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0)), bswap_mask);
    const __m128i r1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1)), bswap_mask);
    const __m128i r2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p2)), bswap_mask);
    const __m128i r3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p3)), bswap_mask);

    const __m128i t0 = _mm_unpacklo_epi32(r0, r1);
    const __m128i t1 = _mm_unpackhi_epi32(r0, r1);
    const __m128i t2 = _mm_unpacklo_epi32(r2, r3);
    const __m128i t3 = _mm_unpackhi_epi32(r2, r3);

    w0 = _mm_unpacklo_epi64(t0, t2);
    w1 = _mm_unpackhi_epi64(t0, t2);
    w2 = _mm_unpacklo_epi64(t1, t3);
    w3 = _mm_unpackhi_epi64(t1, t3);
}

#undef LYNX_SSSE3_ROTR32

} // namespace

#if defined(LYNX_HAS_SSSE3_KERNELS)
void sha256_compress_x4_ssse3(
    uint32_t             state[8][4],
    const uint8_t* const blocks[4],
    std::size_t          num_blocks) noexcept {
    if (num_blocks == 0u) {
        return;
    }

    const uint8_t* p0 = blocks[0];
    const uint8_t* p1 = blocks[1];
    const uint8_t* p2 = blocks[2];
    const uint8_t* p3 = blocks[3];

#define LYNX_SSSE3_RND0(A, B, C, D, E, F, G, H, IDX) \
    do { \
        const __m128i kv_ = _mm_set1_epi32(static_cast<int>(kSsse3Sha256K[(IDX)])); \
        const __m128i t1_ = _mm_add_epi32( \
            _mm_add_epi32((H), ssse3_sha_S1((E))), \
            _mm_add_epi32(ssse3_sha_ch((E), (F), (G)), _mm_add_epi32(kv_, w[(IDX)]))); \
        const __m128i t2_ = _mm_add_epi32(ssse3_sha_S0((A)), ssse3_sha_maj((A), (B), (C))); \
        (D) = _mm_add_epi32((D), t1_); \
        (H) = _mm_add_epi32(t1_, t2_); \
    } while (false)

#define LYNX_SSSE3_RND(A, B, C, D, E, F, G, H, RND_IDX) \
    do { \
        constexpr unsigned idx_ = (RND_IDX) & 15u; \
        const __m128i wi_ = _mm_add_epi32( \
            _mm_add_epi32(w[idx_], w[(idx_ + 9u) & 15u]), \
            _mm_add_epi32(ssse3_sha_s0(w[(idx_ + 1u) & 15u]), ssse3_sha_s1(w[(idx_ + 14u) & 15u]))); \
        w[idx_] = wi_; \
        const __m128i kv_ = _mm_set1_epi32(static_cast<int>(kSsse3Sha256K[(RND_IDX)])); \
        const __m128i t1_ = _mm_add_epi32( \
            _mm_add_epi32((H), ssse3_sha_S1((E))), \
            _mm_add_epi32(ssse3_sha_ch((E), (F), (G)), _mm_add_epi32(kv_, wi_))); \
        const __m128i t2_ = _mm_add_epi32(ssse3_sha_S0((A)), ssse3_sha_maj((A), (B), (C))); \
        (D) = _mm_add_epi32((D), t1_); \
        (H) = _mm_add_epi32(t1_, t2_); \
    } while (false)

#define LYNX_SSSE3_BLK8(BASE) \
    LYNX_SSSE3_RND(a, b, c, d, e, f, g, h, (BASE) + 0u); \
    LYNX_SSSE3_RND(h, a, b, c, d, e, f, g, (BASE) + 1u); \
    LYNX_SSSE3_RND(g, h, a, b, c, d, e, f, (BASE) + 2u); \
    LYNX_SSSE3_RND(f, g, h, a, b, c, d, e, (BASE) + 3u); \
    LYNX_SSSE3_RND(e, f, g, h, a, b, c, d, (BASE) + 4u); \
    LYNX_SSSE3_RND(d, e, f, g, h, a, b, c, (BASE) + 5u); \
    LYNX_SSSE3_RND(c, d, e, f, g, h, a, b, (BASE) + 6u); \
    LYNX_SSSE3_RND(b, c, d, e, f, g, h, a, (BASE) + 7u)

    for (std::size_t blk = 0u; blk < num_blocks; ++blk) {
        alignas(16) __m128i w[16];
        {
            const __m128i bswap_mask = _mm_setr_epi8(
                3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
            ssse3_sha_load_transpose_4x4(p0 + 0u,  p1 + 0u,  p2 + 0u,  p3 + 0u,  bswap_mask, w[0],  w[1],  w[2],  w[3]);
            ssse3_sha_load_transpose_4x4(p0 + 16u, p1 + 16u, p2 + 16u, p3 + 16u, bswap_mask, w[4],  w[5],  w[6],  w[7]);
            ssse3_sha_load_transpose_4x4(p0 + 32u, p1 + 32u, p2 + 32u, p3 + 32u, bswap_mask, w[8],  w[9],  w[10], w[11]);
            ssse3_sha_load_transpose_4x4(p0 + 48u, p1 + 48u, p2 + 48u, p3 + 48u, bswap_mask, w[12], w[13], w[14], w[15]);
        }
        p0 += 64u; p1 += 64u; p2 += 64u; p3 += 64u;

        __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state[0]));
        __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state[1]));
        __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state[2]));
        __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state[3]));
        __m128i e = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state[4]));
        __m128i f = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state[5]));
        __m128i g = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state[6]));
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state[7]));

        LYNX_SSSE3_RND0(a, b, c, d, e, f, g, h, 0u);
        LYNX_SSSE3_RND0(h, a, b, c, d, e, f, g, 1u);
        LYNX_SSSE3_RND0(g, h, a, b, c, d, e, f, 2u);
        LYNX_SSSE3_RND0(f, g, h, a, b, c, d, e, 3u);
        LYNX_SSSE3_RND0(e, f, g, h, a, b, c, d, 4u);
        LYNX_SSSE3_RND0(d, e, f, g, h, a, b, c, 5u);
        LYNX_SSSE3_RND0(c, d, e, f, g, h, a, b, 6u);
        LYNX_SSSE3_RND0(b, c, d, e, f, g, h, a, 7u);

        LYNX_SSSE3_RND0(a, b, c, d, e, f, g, h, 8u);
        LYNX_SSSE3_RND0(h, a, b, c, d, e, f, g, 9u);
        LYNX_SSSE3_RND0(g, h, a, b, c, d, e, f, 10u);
        LYNX_SSSE3_RND0(f, g, h, a, b, c, d, e, 11u);
        LYNX_SSSE3_RND0(e, f, g, h, a, b, c, d, 12u);
        LYNX_SSSE3_RND0(d, e, f, g, h, a, b, c, 13u);
        LYNX_SSSE3_RND0(c, d, e, f, g, h, a, b, 14u);
        LYNX_SSSE3_RND0(b, c, d, e, f, g, h, a, 15u);

        LYNX_SSSE3_BLK8(16u);
        LYNX_SSSE3_BLK8(24u);
        LYNX_SSSE3_BLK8(32u);
        LYNX_SSSE3_BLK8(40u);
        LYNX_SSSE3_BLK8(48u);
        LYNX_SSSE3_BLK8(56u);

        _mm_storeu_si128(reinterpret_cast<__m128i*>(state[0]), _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(state[0])), a));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(state[1]), _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(state[1])), b));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(state[2]), _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(state[2])), c));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(state[3]), _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(state[3])), d));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(state[4]), _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(state[4])), e));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(state[5]), _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(state[5])), f));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(state[6]), _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(state[6])), g));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(state[7]), _mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(state[7])), h));
    }

#undef LYNX_SSSE3_BLK8
#undef LYNX_SSSE3_RND
#undef LYNX_SSSE3_RND0
}
#endif

} // namespace integrity
} // namespace lynx_internal

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute pop
#endif
#endif /* __x86_64__ || _M_X64 */
