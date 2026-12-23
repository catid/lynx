/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * lynx_sha256_wasm_simd128.cpp — Isolated WebAssembly SIMD128 4-Lane
 * Multi-Buffer FIPS 180-4 SHA-256 Block Compressor.
 *
 * Scoped flags: -msimd128
 * Uses 1-op v128.bitselect Ch, 2-op xor+v128.bitselect Maj, i8x16.shuffle
 * big-endian byte-swap, and 4x4 i32x4.shuffle word transpose.
 * Zero COMDATs, zero .init_array, zero heap allocations.
 */

#include "integrity/lynx_sha256_mb.hpp"

#if defined(__wasm__) && defined(__wasm_simd128__) && defined(LYNX_HAS_WASM_SIMD128_KERNELS)
#include <wasm_simd128.h>
#endif

namespace lynx_internal {
namespace integrity {

#if defined(__wasm__) && defined(__wasm_simd128__) && defined(LYNX_HAS_WASM_SIMD128_KERNELS)

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define LYNX_SHA_WASM_INLINE __attribute__((always_inline)) inline
#else
#define LYNX_SHA_WASM_INLINE inline
#endif

alignas(64) constexpr uint32_t kWasmSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

#define LYNX_WASM_ROTR32(x, n)     wasm_v128_or(wasm_u32x4_shr((x), (n)), wasm_i32x4_shl((x), 32 - (n)))

LYNX_SHA_WASM_INLINE v128_t wasm_sha_s0(v128_t x) noexcept {
    return wasm_v128_xor(
        wasm_v128_xor(LYNX_WASM_ROTR32(x, 7), LYNX_WASM_ROTR32(x, 18)),
        wasm_u32x4_shr(x, 3));
}

LYNX_SHA_WASM_INLINE v128_t wasm_sha_s1(v128_t x) noexcept {
    return wasm_v128_xor(
        wasm_v128_xor(LYNX_WASM_ROTR32(x, 17), LYNX_WASM_ROTR32(x, 19)),
        wasm_u32x4_shr(x, 10));
}

LYNX_SHA_WASM_INLINE v128_t wasm_sha_S0(v128_t x) noexcept {
    return wasm_v128_xor(
        wasm_v128_xor(LYNX_WASM_ROTR32(x, 2), LYNX_WASM_ROTR32(x, 13)),
        LYNX_WASM_ROTR32(x, 22));
}

LYNX_SHA_WASM_INLINE v128_t wasm_sha_S1(v128_t x) noexcept {
    return wasm_v128_xor(
        wasm_v128_xor(LYNX_WASM_ROTR32(x, 6), LYNX_WASM_ROTR32(x, 11)),
        LYNX_WASM_ROTR32(x, 25));
}

LYNX_SHA_WASM_INLINE v128_t wasm_sha_ch(v128_t e, v128_t f, v128_t g) noexcept {
    return wasm_v128_bitselect(f, g, e);
}

LYNX_SHA_WASM_INLINE v128_t wasm_sha_maj(v128_t a, v128_t b, v128_t c) noexcept {
    return wasm_v128_bitselect(a, b, wasm_v128_xor(b, c));
}

LYNX_SHA_WASM_INLINE v128_t wasm_bswap32(v128_t v) noexcept {
    return wasm_i8x16_shuffle(
        v, v, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
}

LYNX_SHA_WASM_INLINE void wasm_sha_load_transpose_4x4(
    const uint8_t* p0,
    const uint8_t* p1,
    const uint8_t* p2,
    const uint8_t* p3,
    v128_t&        w0,
    v128_t&        w1,
    v128_t&        w2,
    v128_t&        w3) noexcept {
    const v128_t r0 = wasm_bswap32(wasm_v128_load(p0));
    const v128_t r1 = wasm_bswap32(wasm_v128_load(p1));
    const v128_t r2 = wasm_bswap32(wasm_v128_load(p2));
    const v128_t r3 = wasm_bswap32(wasm_v128_load(p3));

    const v128_t t0 = wasm_i32x4_shuffle(r0, r1, 0, 4, 1, 5);
    const v128_t t1 = wasm_i32x4_shuffle(r0, r1, 2, 6, 3, 7);
    const v128_t t2 = wasm_i32x4_shuffle(r2, r3, 0, 4, 1, 5);
    const v128_t t3 = wasm_i32x4_shuffle(r2, r3, 2, 6, 3, 7);

    w0 = wasm_i64x2_shuffle(t0, t2, 0, 2);
    w1 = wasm_i64x2_shuffle(t0, t2, 1, 3);
    w2 = wasm_i64x2_shuffle(t1, t3, 0, 2);
    w3 = wasm_i64x2_shuffle(t1, t3, 1, 3);
}

#undef LYNX_WASM_ROTR32
#undef LYNX_SHA_WASM_INLINE

} // namespace

LYNX_NOINLINE void sha256_compress_x4_wasm_simd128(
    uint32_t             state[8][4],
    const uint8_t* const blocks[4],
    std::size_t          num_blocks) noexcept {
    if (num_blocks == 0u) return;

    const uint8_t* p0 = blocks[0];
    const uint8_t* p1 = blocks[1];
    const uint8_t* p2 = blocks[2];
    const uint8_t* p3 = blocks[3];

#define LYNX_WASM_SHA_RND0(A, B, C, D, E, F, G, H, WI, RND_IDX)     do {         const v128_t kv_ = wasm_i32x4_splat(static_cast<int32_t>(kWasmSha256K[(RND_IDX)]));         const v128_t t1_ = wasm_i32x4_add(             wasm_i32x4_add((H), wasm_sha_S1((E))),             wasm_i32x4_add(wasm_sha_ch((E), (F), (G)), wasm_i32x4_add(kv_, (WI))));         const v128_t t2_ = wasm_i32x4_add(wasm_sha_S0((A)), wasm_sha_maj((A), (B), (C)));         (D) = wasm_i32x4_add((D), t1_);         (H) = wasm_i32x4_add(t1_, t2_);     } while (false)

#define LYNX_WASM_SHA_RND(A, B, C, D, E, F, G, H, W0, W1, W9, W14, RND_IDX)     do {         (W0) = wasm_i32x4_add(             wasm_i32x4_add((W0), (W9)),             wasm_i32x4_add(wasm_sha_s0((W1)), wasm_sha_s1((W14))));         LYNX_WASM_SHA_RND0(A, B, C, D, E, F, G, H, (W0), (RND_IDX));     } while (false)

    v128_t s0 = wasm_v128_load(state[0]);
    v128_t s1 = wasm_v128_load(state[1]);
    v128_t s2 = wasm_v128_load(state[2]);
    v128_t s3 = wasm_v128_load(state[3]);
    v128_t s4 = wasm_v128_load(state[4]);
    v128_t s5 = wasm_v128_load(state[5]);
    v128_t s6 = wasm_v128_load(state[6]);
    v128_t s7 = wasm_v128_load(state[7]);

    for (std::size_t blk = 0u; blk < num_blocks; ++blk) {
        v128_t w0, w1, w2, w3, w4, w5, w6, w7;
        v128_t w8, w9, w10, w11, w12, w13, w14, w15;
        wasm_sha_load_transpose_4x4(p0 + 0u,  p1 + 0u,  p2 + 0u,  p3 + 0u,  w0,  w1,  w2,  w3);
        wasm_sha_load_transpose_4x4(p0 + 16u, p1 + 16u, p2 + 16u, p3 + 16u, w4,  w5,  w6,  w7);
        wasm_sha_load_transpose_4x4(p0 + 32u, p1 + 32u, p2 + 32u, p3 + 32u, w8,  w9,  w10, w11);
        wasm_sha_load_transpose_4x4(p0 + 48u, p1 + 48u, p2 + 48u, p3 + 48u, w12, w13, w14, w15);
        p0 += 64u; p1 += 64u; p2 += 64u; p3 += 64u;

        v128_t a = s0, b = s1, c = s2, d = s3;
        v128_t e = s4, f = s5, g = s6, h = s7;

        LYNX_WASM_SHA_RND0(a, b, c, d, e, f, g, h, w0,  0u);
        LYNX_WASM_SHA_RND0(h, a, b, c, d, e, f, g, w1,  1u);
        LYNX_WASM_SHA_RND0(g, h, a, b, c, d, e, f, w2,  2u);
        LYNX_WASM_SHA_RND0(f, g, h, a, b, c, d, e, w3,  3u);
        LYNX_WASM_SHA_RND0(e, f, g, h, a, b, c, d, w4,  4u);
        LYNX_WASM_SHA_RND0(d, e, f, g, h, a, b, c, w5,  5u);
        LYNX_WASM_SHA_RND0(c, d, e, f, g, h, a, b, w6,  6u);
        LYNX_WASM_SHA_RND0(b, c, d, e, f, g, h, a, w7,  7u);

        LYNX_WASM_SHA_RND0(a, b, c, d, e, f, g, h, w8,  8u);
        LYNX_WASM_SHA_RND0(h, a, b, c, d, e, f, g, w9,  9u);
        LYNX_WASM_SHA_RND0(g, h, a, b, c, d, e, f, w10, 10u);
        LYNX_WASM_SHA_RND0(f, g, h, a, b, c, d, e, w11, 11u);
        LYNX_WASM_SHA_RND0(e, f, g, h, a, b, c, d, w12, 12u);
        LYNX_WASM_SHA_RND0(d, e, f, g, h, a, b, c, w13, 13u);
        LYNX_WASM_SHA_RND0(c, d, e, f, g, h, a, b, w14, 14u);
        LYNX_WASM_SHA_RND0(b, c, d, e, f, g, h, a, w15, 15u);

#define LYNX_WASM_SHA_BLK16(BASE)         LYNX_WASM_SHA_RND(a, b, c, d, e, f, g, h, w0,  w1,  w9,  w14, (BASE) + 0u);          LYNX_WASM_SHA_RND(h, a, b, c, d, e, f, g, w1,  w2,  w10, w15, (BASE) + 1u);          LYNX_WASM_SHA_RND(g, h, a, b, c, d, e, f, w2,  w3,  w11, w0,  (BASE) + 2u);          LYNX_WASM_SHA_RND(f, g, h, a, b, c, d, e, w3,  w4,  w12, w1,  (BASE) + 3u);          LYNX_WASM_SHA_RND(e, f, g, h, a, b, c, d, w4,  w5,  w13, w2,  (BASE) + 4u);          LYNX_WASM_SHA_RND(d, e, f, g, h, a, b, c, w5,  w6,  w14, w3,  (BASE) + 5u);          LYNX_WASM_SHA_RND(c, d, e, f, g, h, a, b, w6,  w7,  w15, w4,  (BASE) + 6u);          LYNX_WASM_SHA_RND(b, c, d, e, f, g, h, a, w7,  w8,  w0,  w5,  (BASE) + 7u);          LYNX_WASM_SHA_RND(a, b, c, d, e, f, g, h, w8,  w9,  w1,  w6,  (BASE) + 8u);          LYNX_WASM_SHA_RND(h, a, b, c, d, e, f, g, w9,  w10, w2,  w7,  (BASE) + 9u);          LYNX_WASM_SHA_RND(g, h, a, b, c, d, e, f, w10, w11, w3,  w8,  (BASE) + 10u);         LYNX_WASM_SHA_RND(f, g, h, a, b, c, d, e, w11, w12, w4,  w9,  (BASE) + 11u);         LYNX_WASM_SHA_RND(e, f, g, h, a, b, c, d, w12, w13, w5,  w10, (BASE) + 12u);         LYNX_WASM_SHA_RND(d, e, f, g, h, a, b, c, w13, w14, w6,  w11, (BASE) + 13u);         LYNX_WASM_SHA_RND(c, d, e, f, g, h, a, b, w14, w15, w7,  w12, (BASE) + 14u);         LYNX_WASM_SHA_RND(b, c, d, e, f, g, h, a, w15, w0,  w8,  w13, (BASE) + 15u)

        LYNX_WASM_SHA_BLK16(16u);
        LYNX_WASM_SHA_BLK16(32u);
        LYNX_WASM_SHA_BLK16(48u);

#undef LYNX_WASM_SHA_BLK16

        s0 = wasm_i32x4_add(s0, a);
        s1 = wasm_i32x4_add(s1, b);
        s2 = wasm_i32x4_add(s2, c);
        s3 = wasm_i32x4_add(s3, d);
        s4 = wasm_i32x4_add(s4, e);
        s5 = wasm_i32x4_add(s5, f);
        s6 = wasm_i32x4_add(s6, g);
        s7 = wasm_i32x4_add(s7, h);
    }

    wasm_v128_store(state[0], s0);
    wasm_v128_store(state[1], s1);
    wasm_v128_store(state[2], s2);
    wasm_v128_store(state[3], s3);
    wasm_v128_store(state[4], s4);
    wasm_v128_store(state[5], s5);
    wasm_v128_store(state[6], s6);
    wasm_v128_store(state[7], s7);

#undef LYNX_WASM_SHA_RND
#undef LYNX_WASM_SHA_RND0
}

#endif /* LYNX_HAS_WASM_SIMD128_KERNELS */

} // namespace integrity
} // namespace lynx_internal
