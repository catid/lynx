#if defined(__aarch64__) || defined(_M_ARM64)
/*
 * lynx_sha256_neon.cpp — Isolated ARMv8.0-A Pure AdvSIMD/NEON 4-Lane
 * Multi-Buffer FIPS 180-4 SHA-256 Block Compressor.
 *
 * Strictly ARMv8.0-A baseline AdvSIMD clean (2-insn SHL+SRI rotate, cyclic
 * register-renamed unroll with post-round state reload, 0 EOR3/SHA3,
 * 0 ARMv8 Crypto/SHA2, 0 COMDATs, 0 .init_array).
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

#define LYNX_NEON_ROTR32(x, n) \
    vsriq_n_u32(vshlq_n_u32((x), 32 - (n)), (x), (n))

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
#if defined(__GNUC__) || defined(__clang__)
    __asm__ volatile("" : "+r"(p0), "+r"(p1), "+r"(p2), "+r"(p3));
#endif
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
#if defined(__GNUC__) || defined(__clang__)
    __asm__ volatile("" : "+w"(w0), "+w"(w1), "+w"(w2), "+w"(w3));
#endif
}

alignas(64) constexpr uint32_t kSha256RoundK[64] = {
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

#if defined(__GNUC__) || defined(__clang__)
#define LYNX_SHA_VFENCE(V) __asm__ volatile("" : "+w"(V))
#else
#define LYNX_SHA_VFENCE(V) ((void)0)
#endif

LYNX_SHA_NEON_INLINE void neon_sha_rnd0(
    uint32x4_t a, uint32x4_t b, uint32x4_t c, uint32x4_t& d,
    uint32x4_t e, uint32x4_t f, uint32x4_t g, uint32x4_t& h,
    uint32x4_t wi, const uint32_t* kp) noexcept {
    LYNX_SHA_VFENCE(e);
    uint32x4_t s1e = neon_sha_S1(e);
    LYNX_SHA_VFENCE(s1e);
    uint32x4_t t1 = vaddq_u32(
        vaddq_u32(h, s1e),
        vaddq_u32(neon_sha_ch(e, f, g), vaddq_u32(vld1q_dup_u32(kp), wi)));
    LYNX_SHA_VFENCE(t1);
    LYNX_SHA_VFENCE(a);
    uint32x4_t s0a = neon_sha_S0(a);
    LYNX_SHA_VFENCE(s0a);
    const uint32x4_t t2 = vaddq_u32(s0a, neon_sha_maj(a, b, c));
    d = vaddq_u32(d, t1);
    h = vaddq_u32(t1, t2);
    LYNX_SHA_VFENCE(d);
    LYNX_SHA_VFENCE(h);
}

LYNX_SHA_NEON_INLINE void neon_sha_rnd(
    uint32x4_t a, uint32x4_t b, uint32x4_t c, uint32x4_t& d,
    uint32x4_t e, uint32x4_t f, uint32x4_t g, uint32x4_t& h,
    uint32x4_t& w0, uint32x4_t w1, uint32x4_t w9, uint32x4_t w14,
    const uint32_t* kp) noexcept {
    LYNX_SHA_VFENCE(w1);
    w0 = vaddq_u32(vaddq_u32(w0, w9), neon_sha_s0(w1));
    LYNX_SHA_VFENCE(w0);
    LYNX_SHA_VFENCE(w14);
    w0 = vaddq_u32(w0, neon_sha_s1(w14));
    LYNX_SHA_VFENCE(w0);
    neon_sha_rnd0(a, b, c, d, e, f, g, h, w0, kp);
}
#undef LYNX_SHA_VFENCE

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

    const uint8_t* p0 = blocks[0];
    const uint8_t* p1 = blocks[1];
    const uint8_t* p2 = blocks[2];
    const uint8_t* p3 = blocks[3];

    #if defined(__GNUC__) || defined(__clang__)
    #define LYNX_SHA_KFENCE(P) __asm__ volatile("" : "+r"(P))
    #else
    #define LYNX_SHA_KFENCE(P) ((void)0)
    #endif
    const uint32_t* k_base = kSha256RoundK;
    uint32_t (*st)[4] = state;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (std::size_t blk = 0u; blk < num_blocks; ++blk) {
        LYNX_SHA_KFENCE(k_base);
        LYNX_SHA_KFENCE(st);
        uint32x4_t a = vld1q_u32(st[0]);
        uint32x4_t b = vld1q_u32(st[1]);
        uint32x4_t c = vld1q_u32(st[2]);
        uint32x4_t d = vld1q_u32(st[3]);
        uint32x4_t e = vld1q_u32(st[4]);
        uint32x4_t f = vld1q_u32(st[5]);
        uint32x4_t g = vld1q_u32(st[6]);
        uint32x4_t h = vld1q_u32(st[7]);

        uint32x4_t w0, w1, w2, w3, w4, w5, w6, w7;
        uint32x4_t w8, w9, w10, w11, w12, w13, w14, w15;
        neon_sha_load_transpose_4x4(p0 + 0u,  p1 + 0u,  p2 + 0u,  p3 + 0u,  w0,  w1,  w2,  w3);
        LYNX_SHA_KFENCE(k_base);
        neon_sha_rnd0(a, b, c, d, e, f, g, h, w0,  k_base + 0u);
        neon_sha_rnd0(h, a, b, c, d, e, f, g, w1,  k_base + 1u);
        neon_sha_rnd0(g, h, a, b, c, d, e, f, w2,  k_base + 2u);
        neon_sha_rnd0(f, g, h, a, b, c, d, e, w3,  k_base + 3u);

        neon_sha_load_transpose_4x4(p0 + 16u, p1 + 16u, p2 + 16u, p3 + 16u, w4,  w5,  w6,  w7);
        LYNX_SHA_KFENCE(k_base);
        neon_sha_rnd0(e, f, g, h, a, b, c, d, w4,  k_base + 4u);
        neon_sha_rnd0(d, e, f, g, h, a, b, c, w5,  k_base + 5u);
        neon_sha_rnd0(c, d, e, f, g, h, a, b, w6,  k_base + 6u);
        neon_sha_rnd0(b, c, d, e, f, g, h, a, w7,  k_base + 7u);

        neon_sha_load_transpose_4x4(p0 + 32u, p1 + 32u, p2 + 32u, p3 + 32u, w8,  w9,  w10, w11);
        LYNX_SHA_KFENCE(k_base);
        neon_sha_rnd0(a, b, c, d, e, f, g, h, w8,  k_base + 8u);
        neon_sha_rnd0(h, a, b, c, d, e, f, g, w9,  k_base + 9u);
        neon_sha_rnd0(g, h, a, b, c, d, e, f, w10, k_base + 10u);
        neon_sha_rnd0(f, g, h, a, b, c, d, e, w11, k_base + 11u);

        neon_sha_load_transpose_4x4(p0 + 48u, p1 + 48u, p2 + 48u, p3 + 48u, w12, w13, w14, w15);
        p0 += 64u; p1 += 64u; p2 += 64u; p3 += 64u;
        LYNX_SHA_KFENCE(k_base);
        neon_sha_rnd0(e, f, g, h, a, b, c, d, w12, k_base + 12u);
        neon_sha_rnd0(d, e, f, g, h, a, b, c, w13, k_base + 13u);
        neon_sha_rnd0(c, d, e, f, g, h, a, b, w14, k_base + 14u);
        neon_sha_rnd0(b, c, d, e, f, g, h, a, w15, k_base + 15u);

#define LYNX_NEON_SHA_BLK16(BASE) \
        LYNX_SHA_KFENCE(k_base); \
        neon_sha_rnd(a, b, c, d, e, f, g, h, w0,  w1,  w9,  w14, k_base + (BASE) + 0u);  \
        neon_sha_rnd(h, a, b, c, d, e, f, g, w1,  w2,  w10, w15, k_base + (BASE) + 1u);  \
        neon_sha_rnd(g, h, a, b, c, d, e, f, w2,  w3,  w11, w0,  k_base + (BASE) + 2u);  \
        neon_sha_rnd(f, g, h, a, b, c, d, e, w3,  w4,  w12, w1,  k_base + (BASE) + 3u);  \
        neon_sha_rnd(e, f, g, h, a, b, c, d, w4,  w5,  w13, w2,  k_base + (BASE) + 4u);  \
        neon_sha_rnd(d, e, f, g, h, a, b, c, w5,  w6,  w14, w3,  k_base + (BASE) + 5u);  \
        neon_sha_rnd(c, d, e, f, g, h, a, b, w6,  w7,  w15, w4,  k_base + (BASE) + 6u);  \
        neon_sha_rnd(b, c, d, e, f, g, h, a, w7,  w8,  w0,  w5,  k_base + (BASE) + 7u);  \
        LYNX_SHA_KFENCE(k_base); \
        neon_sha_rnd(a, b, c, d, e, f, g, h, w8,  w9,  w1,  w6,  k_base + (BASE) + 8u);  \
        neon_sha_rnd(h, a, b, c, d, e, f, g, w9,  w10, w2,  w7,  k_base + (BASE) + 9u);  \
        neon_sha_rnd(g, h, a, b, c, d, e, f, w10, w11, w3,  w8,  k_base + (BASE) + 10u); \
        neon_sha_rnd(f, g, h, a, b, c, d, e, w11, w12, w4,  w9,  k_base + (BASE) + 11u); \
        neon_sha_rnd(e, f, g, h, a, b, c, d, w12, w13, w5,  w10, k_base + (BASE) + 12u); \
        neon_sha_rnd(d, e, f, g, h, a, b, c, w13, w14, w6,  w11, k_base + (BASE) + 13u); \
        neon_sha_rnd(c, d, e, f, g, h, a, b, w14, w15, w7,  w12, k_base + (BASE) + 14u); \
        neon_sha_rnd(b, c, d, e, f, g, h, a, w15, w0,  w8,  w13, k_base + (BASE) + 15u)

        LYNX_NEON_SHA_BLK16(16u);
        LYNX_NEON_SHA_BLK16(32u);
        LYNX_NEON_SHA_BLK16(48u);

#undef LYNX_NEON_SHA_BLK16
        LYNX_SHA_KFENCE(st);
        vst1q_u32(st[0], vaddq_u32(vld1q_u32(st[0]), a));
        vst1q_u32(st[1], vaddq_u32(vld1q_u32(st[1]), b));
        vst1q_u32(st[2], vaddq_u32(vld1q_u32(st[2]), c));
        vst1q_u32(st[3], vaddq_u32(vld1q_u32(st[3]), d));
        vst1q_u32(st[4], vaddq_u32(vld1q_u32(st[4]), e));
        vst1q_u32(st[5], vaddq_u32(vld1q_u32(st[5]), f));
        vst1q_u32(st[6], vaddq_u32(vld1q_u32(st[6]), g));
        vst1q_u32(st[7], vaddq_u32(vld1q_u32(st[7]), h));
    }
    #undef LYNX_SHA_KFENCE
}
#endif

} // namespace integrity
} // namespace lynx_internal

#endif
