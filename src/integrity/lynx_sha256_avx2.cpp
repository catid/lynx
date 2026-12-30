#if defined(__x86_64__) || defined(_M_X64)
/*
 * lynx_sha256_avx2.cpp — Isolated x86-64 Pure AVX2 8-Lane Multi-Buffer
 * FIPS 180-4 SHA-256 Block Compressor.
 *
 * Uses strictly AVX2 256-bit integer SIMD; 0 EVEX/AVX-512, 0 GFNI, 0 SHA-NI,
 * 0 BMI/POPCNT/FMA, 0 COMDATs, 0 .init_array.
 */

#include "integrity/lynx_sha256_mb.hpp"

#include <immintrin.h>

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse3,ssse3,sse4.1,sse4.2,avx,avx2"))), apply_to=function)
#endif

namespace lynx_internal {
namespace integrity {

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define LYNX_SHA_AVX2_INLINE __attribute__((always_inline)) inline
#else
#define LYNX_SHA_AVX2_INLINE inline
#endif

alignas(64) constexpr uint32_t kAvx2Sha256K[64] = {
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

#define LYNX_AVX2_ROTR32(x, n) \
    _mm256_or_si256(_mm256_srli_epi32((x), (n)), _mm256_slli_epi32((x), 32 - (n)))

LYNX_SHA_AVX2_INLINE __m256i avx2_sha_s0(__m256i x) noexcept {
    return _mm256_xor_si256(
        _mm256_xor_si256(LYNX_AVX2_ROTR32(x, 7), LYNX_AVX2_ROTR32(x, 18)),
        _mm256_srli_epi32(x, 3));
}

LYNX_SHA_AVX2_INLINE __m256i avx2_sha_s1(__m256i x) noexcept {
    return _mm256_xor_si256(
        _mm256_xor_si256(LYNX_AVX2_ROTR32(x, 17), LYNX_AVX2_ROTR32(x, 19)),
        _mm256_srli_epi32(x, 10));
}

LYNX_SHA_AVX2_INLINE __m256i avx2_sha_S0(__m256i x) noexcept {
    return _mm256_xor_si256(
        _mm256_xor_si256(LYNX_AVX2_ROTR32(x, 2), LYNX_AVX2_ROTR32(x, 13)),
        LYNX_AVX2_ROTR32(x, 22));
}

LYNX_SHA_AVX2_INLINE __m256i avx2_sha_S1(__m256i x) noexcept {
    return _mm256_xor_si256(
        _mm256_xor_si256(LYNX_AVX2_ROTR32(x, 6), LYNX_AVX2_ROTR32(x, 11)),
        LYNX_AVX2_ROTR32(x, 25));
}

LYNX_SHA_AVX2_INLINE __m256i avx2_sha_ch(__m256i e, __m256i f, __m256i g) noexcept {
    return _mm256_xor_si256(g, _mm256_and_si256(e, _mm256_xor_si256(f, g)));
}

LYNX_SHA_AVX2_INLINE __m256i avx2_sha_maj(__m256i a, __m256i b, __m256i c) noexcept {
    return _mm256_or_si256(
        _mm256_and_si256(a, _mm256_or_si256(b, c)),
        _mm256_and_si256(b, c));
}

LYNX_SHA_AVX2_INLINE void avx2_sha_load_transpose_8x8(
    const uint8_t* const p[8],
    std::size_t          byte_off,
    __m256i              bswap_mask,
    __m256i              out_w[8]) noexcept {
    const __m256i r0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p[0] + byte_off)), bswap_mask);
    const __m256i r1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p[1] + byte_off)), bswap_mask);
    const __m256i r2 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p[2] + byte_off)), bswap_mask);
    const __m256i r3 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p[3] + byte_off)), bswap_mask);
    const __m256i r4 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p[4] + byte_off)), bswap_mask);
    const __m256i r5 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p[5] + byte_off)), bswap_mask);
    const __m256i r6 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p[6] + byte_off)), bswap_mask);
    const __m256i r7 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p[7] + byte_off)), bswap_mask);

    const __m256i t0 = _mm256_unpacklo_epi32(r0, r1);
    const __m256i t1 = _mm256_unpackhi_epi32(r0, r1);
    const __m256i t2 = _mm256_unpacklo_epi32(r2, r3);
    const __m256i t3 = _mm256_unpackhi_epi32(r2, r3);
    const __m256i t4 = _mm256_unpacklo_epi32(r4, r5);
    const __m256i t5 = _mm256_unpackhi_epi32(r4, r5);
    const __m256i t6 = _mm256_unpacklo_epi32(r6, r7);
    const __m256i t7 = _mm256_unpackhi_epi32(r6, r7);

    const __m256i u0 = _mm256_unpacklo_epi64(t0, t2);
    const __m256i u1 = _mm256_unpackhi_epi64(t0, t2);
    const __m256i u2 = _mm256_unpacklo_epi64(t1, t3);
    const __m256i u3 = _mm256_unpackhi_epi64(t1, t3);
    const __m256i u4 = _mm256_unpacklo_epi64(t4, t6);
    const __m256i u5 = _mm256_unpackhi_epi64(t4, t6);
    const __m256i u6 = _mm256_unpacklo_epi64(t5, t7);
    const __m256i u7 = _mm256_unpackhi_epi64(t5, t7);

    out_w[0] = _mm256_permute2x128_si256(u0, u4, 0x20);
    out_w[1] = _mm256_permute2x128_si256(u1, u5, 0x20);
    out_w[2] = _mm256_permute2x128_si256(u2, u6, 0x20);
    out_w[3] = _mm256_permute2x128_si256(u3, u7, 0x20);
    out_w[4] = _mm256_permute2x128_si256(u0, u4, 0x31);
    out_w[5] = _mm256_permute2x128_si256(u1, u5, 0x31);
    out_w[6] = _mm256_permute2x128_si256(u2, u6, 0x31);
    out_w[7] = _mm256_permute2x128_si256(u3, u7, 0x31);
}

#undef LYNX_AVX2_ROTR32

} // namespace

#if defined(LYNX_HAS_AVX2_KERNELS)
void sha256_compress_x8_avx2(
    uint32_t             state[8][8],
    const uint8_t* const blocks[8],
    std::size_t          num_blocks) noexcept {
    if (num_blocks == 0u) {
        return;
    }

    const uint8_t* cur[8] = {
        blocks[0], blocks[1], blocks[2], blocks[3],
        blocks[4], blocks[5], blocks[6], blocks[7],
    };

#define LYNX_AVX2_RND0(A, B, C, D, E, F, G, H, IDX) \
    do { \
        const __m256i kv_ = _mm256_set1_epi32(static_cast<int>(kAvx2Sha256K[(IDX)])); \
        const __m256i t1_ = _mm256_add_epi32( \
            _mm256_add_epi32((H), avx2_sha_S1((E))), \
            _mm256_add_epi32(avx2_sha_ch((E), (F), (G)), _mm256_add_epi32(kv_, w[(IDX)]))); \
        const __m256i t2_ = _mm256_add_epi32(avx2_sha_S0((A)), avx2_sha_maj((A), (B), (C))); \
        (D) = _mm256_add_epi32((D), t1_); \
        (H) = _mm256_add_epi32(t1_, t2_); \
    } while (false)

#define LYNX_AVX2_RND(A, B, C, D, E, F, G, H, RND_IDX) \
    do { \
        constexpr unsigned idx_ = (RND_IDX) & 15u; \
        const __m256i wi_ = _mm256_add_epi32( \
            _mm256_add_epi32(w[idx_], w[(idx_ + 9u) & 15u]), \
            _mm256_add_epi32(avx2_sha_s0(w[(idx_ + 1u) & 15u]), avx2_sha_s1(w[(idx_ + 14u) & 15u]))); \
        w[idx_] = wi_; \
        const __m256i kv_ = _mm256_set1_epi32(static_cast<int>(kAvx2Sha256K[(RND_IDX)])); \
        const __m256i t1_ = _mm256_add_epi32( \
            _mm256_add_epi32((H), avx2_sha_S1((E))), \
            _mm256_add_epi32(avx2_sha_ch((E), (F), (G)), _mm256_add_epi32(kv_, wi_))); \
        const __m256i t2_ = _mm256_add_epi32(avx2_sha_S0((A)), avx2_sha_maj((A), (B), (C))); \
        (D) = _mm256_add_epi32((D), t1_); \
        (H) = _mm256_add_epi32(t1_, t2_); \
    } while (false)

#define LYNX_AVX2_BLK8(BASE) \
    LYNX_AVX2_RND(a, b, c, d, e, f, g, h, (BASE) + 0u); \
    LYNX_AVX2_RND(h, a, b, c, d, e, f, g, (BASE) + 1u); \
    LYNX_AVX2_RND(g, h, a, b, c, d, e, f, (BASE) + 2u); \
    LYNX_AVX2_RND(f, g, h, a, b, c, d, e, (BASE) + 3u); \
    LYNX_AVX2_RND(e, f, g, h, a, b, c, d, (BASE) + 4u); \
    LYNX_AVX2_RND(d, e, f, g, h, a, b, c, (BASE) + 5u); \
    LYNX_AVX2_RND(c, d, e, f, g, h, a, b, (BASE) + 6u); \
    LYNX_AVX2_RND(b, c, d, e, f, g, h, a, (BASE) + 7u)

    for (std::size_t blk = 0u; blk < num_blocks; ++blk) {
        alignas(32) __m256i w[16];
        {
            const __m256i bswap_mask = _mm256_setr_epi8(
                3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
                3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
            avx2_sha_load_transpose_8x8(cur, 0u,  bswap_mask, &w[0]);
            avx2_sha_load_transpose_8x8(cur, 32u, bswap_mask, &w[8]);
        }
        for (unsigned l = 0u; l < 8u; ++l) {
            cur[l] += 64u;
        }

        __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(state[0]));
        __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(state[1]));
        __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(state[2]));
        __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(state[3]));
        __m256i e = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(state[4]));
        __m256i f = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(state[5]));
        __m256i g = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(state[6]));
        __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(state[7]));

        LYNX_AVX2_RND0(a, b, c, d, e, f, g, h, 0u);
        LYNX_AVX2_RND0(h, a, b, c, d, e, f, g, 1u);
        LYNX_AVX2_RND0(g, h, a, b, c, d, e, f, 2u);
        LYNX_AVX2_RND0(f, g, h, a, b, c, d, e, 3u);
        LYNX_AVX2_RND0(e, f, g, h, a, b, c, d, 4u);
        LYNX_AVX2_RND0(d, e, f, g, h, a, b, c, 5u);
        LYNX_AVX2_RND0(c, d, e, f, g, h, a, b, 6u);
        LYNX_AVX2_RND0(b, c, d, e, f, g, h, a, 7u);

        LYNX_AVX2_RND0(a, b, c, d, e, f, g, h, 8u);
        LYNX_AVX2_RND0(h, a, b, c, d, e, f, g, 9u);
        LYNX_AVX2_RND0(g, h, a, b, c, d, e, f, 10u);
        LYNX_AVX2_RND0(f, g, h, a, b, c, d, e, 11u);
        LYNX_AVX2_RND0(e, f, g, h, a, b, c, d, 12u);
        LYNX_AVX2_RND0(d, e, f, g, h, a, b, c, 13u);
        LYNX_AVX2_RND0(c, d, e, f, g, h, a, b, 14u);
        LYNX_AVX2_RND0(b, c, d, e, f, g, h, a, 15u);

        LYNX_AVX2_BLK8(16u);
        LYNX_AVX2_BLK8(24u);
        LYNX_AVX2_BLK8(32u);
        LYNX_AVX2_BLK8(40u);
        LYNX_AVX2_BLK8(48u);
        LYNX_AVX2_BLK8(56u);

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(state[0]), _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(state[0])), a));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(state[1]), _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(state[1])), b));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(state[2]), _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(state[2])), c));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(state[3]), _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(state[3])), d));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(state[4]), _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(state[4])), e));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(state[5]), _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(state[5])), f));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(state[6]), _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(state[6])), g));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(state[7]), _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(state[7])), h));
    }

#undef LYNX_AVX2_BLK8
#undef LYNX_AVX2_RND
#undef LYNX_AVX2_RND0
}
#endif

} // namespace integrity
} // namespace lynx_internal

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute pop
#endif
#endif /* __x86_64__ || _M_X64 */
