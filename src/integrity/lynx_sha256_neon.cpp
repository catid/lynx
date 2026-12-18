/*
 * lynx_sha256_neon.cpp — Isolated ARMv8.0-A Pure AdvSIMD/NEON 4-Lane
 * Multi-Buffer FIPS 180-4 SHA-256 Block Compressor.
 *
 * Strictly ARMv8.0-A baseline AdvSIMD clean (2-insn SHL+SRI rotate, rolling
 * 16-word schedule with post-round state reload, 0 EOR3/SHA3,
 * 0 ARMv8 Crypto/SHA2, 0 COMDATs, 0 .init_array).
 */

#include "integrity/lynx_sha256_mb.hpp"
#include "integrity/lynx_sha256_constants.hpp"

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

LYNX_SHA_NEON_INLINE void neon_sha_rnd0(
    uint32x4_t a, uint32x4_t b, uint32x4_t c, uint32x4_t& d,
    uint32x4_t e, uint32x4_t f, uint32x4_t g, uint32x4_t& h,
    uint32x4_t wi, uint32_t ki) noexcept {
    const uint32x4_t t1 = vaddq_u32(
        vaddq_u32(h, neon_sha_S1(e)),
        vaddq_u32(neon_sha_ch(e, f, g), vaddq_u32(vdupq_n_u32(ki), wi)));
    const uint32x4_t t2 = vaddq_u32(neon_sha_S0(a), neon_sha_maj(a, b, c));
    d = vaddq_u32(d, t1);
    h = vaddq_u32(t1, t2);
}

LYNX_SHA_NEON_INLINE void neon_sha_rnd(
    uint32x4_t a, uint32x4_t b, uint32x4_t c, uint32x4_t& d,
    uint32x4_t e, uint32x4_t f, uint32x4_t g, uint32x4_t& h,
    uint32x4_t& w0, uint32x4_t w1, uint32x4_t w9, uint32x4_t w14,
    uint32_t ki) noexcept {
    w0 = vaddq_u32(
        vaddq_u32(w0, w9),
        vaddq_u32(neon_sha_s0(w1), neon_sha_s1(w14)));
    neon_sha_rnd0(a, b, c, d, e, f, g, h, w0, ki);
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

    const uint8_t* p0 = blocks[0];
    const uint8_t* p1 = blocks[1];
    const uint8_t* p2 = blocks[2];
    const uint8_t* p3 = blocks[3];

    for (std::size_t blk = 0u; blk < num_blocks; ++blk) {
        uint32x4_t w[16];
        for (unsigned i = 0; i < 16; i += 4) {
            const unsigned off = i * 4;
            neon_sha_load_transpose_4x4(p0 + off, p1 + off, p2 + off, p3 + off,
                                        w[i], w[i + 1], w[i + 2], w[i + 3]);
        }
        p0 += 64u; p1 += 64u; p2 += 64u; p3 += 64u;

        uint32x4_t a = vld1q_u32(state[0]);
        uint32x4_t b = vld1q_u32(state[1]);
        uint32x4_t c = vld1q_u32(state[2]);
        uint32x4_t d = vld1q_u32(state[3]);
        uint32x4_t e = vld1q_u32(state[4]);
        uint32x4_t f = vld1q_u32(state[5]);
        uint32x4_t g = vld1q_u32(state[6]);
        uint32x4_t h = vld1q_u32(state[7]);

        // Keep the state in registers and index a rolling message schedule.
        // Full unrolling forces both compilers to spill the live state.
        for (unsigned i = 0; i < 64; ++i) {
            const unsigned j = i & 15u;
            if (i < 16) {
                neon_sha_rnd0(a, b, c, d, e, f, g, h, w[j], kSha256K[i]);
            } else {
                neon_sha_rnd(a, b, c, d, e, f, g, h, w[j], w[(j + 1) & 15],
                             w[(j + 9) & 15], w[(j + 14) & 15], kSha256K[i]);
            }
            const auto next = h;
            h = g; g = f; f = e; e = d;
            d = c; c = b; b = a; a = next;
        }

        vst1q_u32(state[0], vaddq_u32(vld1q_u32(state[0]), a));
        vst1q_u32(state[1], vaddq_u32(vld1q_u32(state[1]), b));
        vst1q_u32(state[2], vaddq_u32(vld1q_u32(state[2]), c));
        vst1q_u32(state[3], vaddq_u32(vld1q_u32(state[3]), d));
        vst1q_u32(state[4], vaddq_u32(vld1q_u32(state[4]), e));
        vst1q_u32(state[5], vaddq_u32(vld1q_u32(state[5]), f));
        vst1q_u32(state[6], vaddq_u32(vld1q_u32(state[6]), g));
        vst1q_u32(state[7], vaddq_u32(vld1q_u32(state[7]), h));
    }
}
#endif

} // namespace integrity
} // namespace lynx_internal
