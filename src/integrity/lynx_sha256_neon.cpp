/*
 * lynx_sha256_neon.cpp — Isolated ARMv8.0-A Pure AdvSIMD/NEON 4-Lane
 * Multi-Buffer FIPS 180-4 SHA-256 Block Compressor.
 *
 * Strictly ARMv8.0-A baseline AdvSIMD clean (0 EOR3/SHA3, 0 ARMv8 Crypto/SHA2,
 * 0 COMDATs, 0 .init_array).
 */

#include "integrity/lynx_sha256_mb.hpp"

#include <arm_neon.h>

namespace lynx_internal {
namespace integrity {

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define LYNX_SHA_NEON_INLINE __attribute__((always_inline)) inline
#else
#define LYNX_SHA_NEON_INLINE inline
#endif

alignas(64) constexpr uint32_t kNeonSha256K[64] = {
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

#define LYNX_NEON_ROTR32(x, n) \
    vorrq_u32(vshrq_n_u32((x), (n)), vshlq_n_u32((x), 32 - (n)))

LYNX_SHA_NEON_INLINE uint32x4_t neon_sha_s0(uint32x4_t x) noexcept {
    return veorq_u32(
        veorq_u32(LYNX_NEON_ROTR32(x, 7), LYNX_NEON_ROTR32(x, 18)),
        vshrq_n_u32(x, 3));
}

LYNX_SHA_NEON_INLINE uint32x4_t neon_sha_s1(uint32x4_t x) noexcept {
    return veorq_u32(
        veorq_u32(LYNX_NEON_ROTR32(x, 17), LYNX_NEON_ROTR32(x, 19)),
        vshrq_n_u32(x, 10));
}

LYNX_SHA_NEON_INLINE uint32x4_t neon_sha_S0(uint32x4_t x) noexcept {
    return veorq_u32(
        veorq_u32(LYNX_NEON_ROTR32(x, 2), LYNX_NEON_ROTR32(x, 13)),
        LYNX_NEON_ROTR32(x, 22));
}

LYNX_SHA_NEON_INLINE uint32x4_t neon_sha_S1(uint32x4_t x) noexcept {
    return veorq_u32(
        veorq_u32(LYNX_NEON_ROTR32(x, 6), LYNX_NEON_ROTR32(x, 11)),
        LYNX_NEON_ROTR32(x, 25));
}

LYNX_SHA_NEON_INLINE uint32x4_t neon_sha_ch(uint32x4_t e, uint32x4_t f, uint32x4_t g) noexcept {
    return vbslq_u32(e, f, g);
}

LYNX_SHA_NEON_INLINE uint32x4_t neon_sha_maj(uint32x4_t a, uint32x4_t b, uint32x4_t c) noexcept {
    return vbslq_u32(veorq_u32(a, b), c, a);
}

LYNX_SHA_NEON_INLINE void neon_sha_load_transpose_4x4(
    const uint8_t* p0,
    const uint8_t* p1,
    const uint8_t* p2,
    const uint8_t* p3,
    uint32x4_t&    w0,
    uint32x4_t&    w1,
    uint32x4_t&    w2,
    uint32x4_t&    w3) noexcept {
    const uint32x4_t r0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p0)));
    const uint32x4_t r1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p1)));
    const uint32x4_t r2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p2)));
    const uint32x4_t r3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p3)));

    const uint32x4x2_t t01 = vtrnq_u32(r0, r1);
    const uint32x4x2_t t23 = vtrnq_u32(r2, r3);

    w0 = vcombine_u32(vget_low_u32(t01.val[0]),  vget_low_u32(t23.val[0]));
    w1 = vcombine_u32(vget_low_u32(t01.val[1]),  vget_low_u32(t23.val[1]));
    w2 = vcombine_u32(vget_high_u32(t01.val[0]), vget_high_u32(t23.val[0]));
    w3 = vcombine_u32(vget_high_u32(t01.val[1]), vget_high_u32(t23.val[1]));
}

#undef LYNX_NEON_ROTR32

} // namespace

#if defined(LYNX_HAS_NEON_KERNELS)
void sha256_compress_x4_neon(
    uint32_t             state[8][4],
    const uint8_t* const blocks[4],
    std::size_t          num_blocks) noexcept {
    if (num_blocks == 0u) {
        return;
    }

    uint32x4_t s0 = vld1q_u32(state[0]);
    uint32x4_t s1 = vld1q_u32(state[1]);
    uint32x4_t s2 = vld1q_u32(state[2]);
    uint32x4_t s3 = vld1q_u32(state[3]);
    uint32x4_t s4 = vld1q_u32(state[4]);
    uint32x4_t s5 = vld1q_u32(state[5]);
    uint32x4_t s6 = vld1q_u32(state[6]);
    uint32x4_t s7 = vld1q_u32(state[7]);

    const uint8_t* p0 = blocks[0];
    const uint8_t* p1 = blocks[1];
    const uint8_t* p2 = blocks[2];
    const uint8_t* p3 = blocks[3];

    for (std::size_t blk = 0u; blk < num_blocks; ++blk) {
        uint32x4_t w[16];
        neon_sha_load_transpose_4x4(p0 + 0u,  p1 + 0u,  p2 + 0u,  p3 + 0u,  w[0],  w[1],  w[2],  w[3]);
        neon_sha_load_transpose_4x4(p0 + 16u, p1 + 16u, p2 + 16u, p3 + 16u, w[4],  w[5],  w[6],  w[7]);
        neon_sha_load_transpose_4x4(p0 + 32u, p1 + 32u, p2 + 32u, p3 + 32u, w[8],  w[9],  w[10], w[11]);
        neon_sha_load_transpose_4x4(p0 + 48u, p1 + 48u, p2 + 48u, p3 + 48u, w[12], w[13], w[14], w[15]);

        p0 += 64u;
        p1 += 64u;
        p2 += 64u;
        p3 += 64u;

        uint32x4_t a = s0;
        uint32x4_t b = s1;
        uint32x4_t c = s2;
        uint32x4_t d = s3;
        uint32x4_t e = s4;
        uint32x4_t f = s5;
        uint32x4_t g = s6;
        uint32x4_t h = s7;

        for (unsigned i = 0u; i < 64u; ++i) {
            if (i >= 16u) {
                const unsigned idx = i & 15u;
                const uint32x4_t t_s0 = neon_sha_s0(w[(idx + 1u) & 15u]);
                const uint32x4_t t_s1 = neon_sha_s1(w[(idx + 14u) & 15u]);
                w[idx] = vaddq_u32(
                    vaddq_u32(w[idx], w[(idx + 9u) & 15u]),
                    vaddq_u32(t_s0, t_s1));
            }
            const uint32x4_t wi = w[i & 15u];
            const uint32x4_t kv = vdupq_n_u32(kNeonSha256K[i]);
            const uint32x4_t t1 = vaddq_u32(
                vaddq_u32(h, neon_sha_S1(e)),
                vaddq_u32(neon_sha_ch(e, f, g), vaddq_u32(kv, wi)));
            const uint32x4_t t2 = vaddq_u32(neon_sha_S0(a), neon_sha_maj(a, b, c));

            h = g;
            g = f;
            f = e;
            e = vaddq_u32(d, t1);
            d = c;
            c = b;
            b = a;
            a = vaddq_u32(t1, t2);
        }

        s0 = vaddq_u32(s0, a);
        s1 = vaddq_u32(s1, b);
        s2 = vaddq_u32(s2, c);
        s3 = vaddq_u32(s3, d);
        s4 = vaddq_u32(s4, e);
        s5 = vaddq_u32(s5, f);
        s6 = vaddq_u32(s6, g);
        s7 = vaddq_u32(s7, h);
    }

    vst1q_u32(state[0], s0);
    vst1q_u32(state[1], s1);
    vst1q_u32(state[2], s2);
    vst1q_u32(state[3], s3);
    vst1q_u32(state[4], s4);
    vst1q_u32(state[5], s5);
    vst1q_u32(state[6], s6);
    vst1q_u32(state[7], s7);
}
#endif

} // namespace integrity
} // namespace lynx_internal
