/*
 * kernels_wasm_simd128.cpp — Isolated WebAssembly SIMD128 Kernel Leaf.
 *
 * Uses strictly portable W3C WebAssembly SIMD128 (<wasm_simd128.h>) with
 * 4x-unrolled 64-byte wasm_i8x16_swizzle split-nibble GF(2^8)/GF(2^16) MACs
 * and V8-optimized wasm_v128_and(wasm_u16x8_shr(x, 4), mask_0f) high-nibble
 * extraction; zero COMDATs, zero static constructors, zero heap allocations.
 */

#include "core/lynx_internal.hpp"
#include "kernels/lrc_tables.hpp"

#if defined(__wasm__) && defined(__wasm_simd128__) && defined(LYNX_HAS_WASM_SIMD128_KERNELS)

#include <wasm_simd128.h>
#include <cstring>

namespace lynx_internal {

void xor_wasm_simd128(uint8_t* dst, const uint8_t* src, std::size_t bytes) noexcept;

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define LYNX_WASM_FORCEINLINE __attribute__((always_inline)) inline
#else
#define LYNX_WASM_FORCEINLINE inline
#endif

LYNX_WASM_FORCEINLINE uint8_t wasm_gf8_scalar_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        kGf8Tables.lo[c][x & 0x0Fu] ^ kGf8Tables.hi[c][x >> 4u]);
}

LYNX_WASM_FORCEINLINE uint16_t wasm_gf16_mul_u16(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((a >> 8u) & 0xFFu);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((b >> 8u) & 0xFFu);
    const uint8_t p0 = wasm_gf8_scalar_byte(a0, b0);
    const uint8_t p1 = wasm_gf8_scalar_byte(a1, b1);
    const uint8_t pm = wasm_gf8_scalar_byte(
        static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    const uint8_t lo = static_cast<uint8_t>(p0 ^ kGf8Tables.x20[p1]);
    const uint8_t hi = static_cast<uint8_t>(pm ^ p0);
    return static_cast<uint16_t>(
        static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8u));
}

LYNX_WASM_FORCEINLINE uint16_t wasm_load_u16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

LYNX_WASM_FORCEINLINE void wasm_store_u16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

LYNX_WASM_FORCEINLINE v128_t wasm_load_lo(uint8_t c) noexcept {
    return wasm_v128_load(kGf8Tables.lo[c]);
}

LYNX_WASM_FORCEINLINE v128_t wasm_load_hi(uint8_t c) noexcept {
    return wasm_v128_load(kGf8Tables.hi[c]);
}

LYNX_WASM_FORCEINLINE v128_t wasm_xor3(v128_t a, v128_t b, v128_t c) noexcept {
    return wasm_v128_xor(wasm_v128_xor(a, b), c);
}

LYNX_WASM_FORCEINLINE v128_t wasm_hi_nib(v128_t x, v128_t mask_0f) noexcept {
    return wasm_v128_and(wasm_u16x8_shr(x, 4), mask_0f);
}

LYNX_WASM_FORCEINLINE v128_t wasm_swizzle_nib(v128_t tbl, v128_t nib_0_15) noexcept {
#if defined(__wasm_relaxed_simd__)
    return wasm_i8x16_relaxed_swizzle(tbl, nib_0_15);
#else
    return wasm_i8x16_swizzle(tbl, nib_0_15);
#endif
}

LYNX_WASM_FORCEINLINE v128_t wasm_gf8_mul_vec(
    v128_t x,
    v128_t lo_tbl,
    v128_t hi_tbl,
    v128_t mask_0f) noexcept {
    const v128_t lo = wasm_v128_and(x, mask_0f);
    const v128_t hi = wasm_hi_nib(x, mask_0f);
    return wasm_v128_xor(wasm_swizzle_nib(lo_tbl, lo), wasm_swizzle_nib(hi_tbl, hi));
}

LYNX_WASM_FORCEINLINE v128_t wasm_gf8_mul_nib(
    v128_t xl,
    v128_t xh,
    v128_t lo_tbl,
    v128_t hi_tbl) noexcept {
    return wasm_v128_xor(wasm_swizzle_nib(lo_tbl, xl), wasm_swizzle_nib(hi_tbl, xh));
}

LYNX_WASM_FORCEINLINE v128_t wasm_zip1_u8(v128_t a, v128_t b) noexcept {
    return wasm_i8x16_shuffle(
        a, b, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
}

LYNX_WASM_FORCEINLINE v128_t wasm_zip2_u8(v128_t a, v128_t b) noexcept {
    return wasm_i8x16_shuffle(
        a, b, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
}

LYNX_WASM_FORCEINLINE v128_t wasm_uzp1_u8(v128_t a, v128_t b) noexcept {
    return wasm_i8x16_shuffle(
        a, b, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
}

LYNX_WASM_FORCEINLINE v128_t wasm_uzp2_u8(v128_t a, v128_t b) noexcept {
    return wasm_i8x16_shuffle(
        a, b, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
}

LYNX_WASM_FORCEINLINE v128_t wasm_zip1_u16(v128_t a, v128_t b) noexcept {
    return wasm_i16x8_shuffle(a, b, 0, 8, 1, 9, 2, 10, 3, 11);
}

LYNX_WASM_FORCEINLINE v128_t wasm_zip2_u16(v128_t a, v128_t b) noexcept {
    return wasm_i16x8_shuffle(a, b, 4, 12, 5, 13, 6, 14, 7, 15);
}

LYNX_WASM_FORCEINLINE v128_t wasm_zip1_u32(v128_t a, v128_t b) noexcept {
    return wasm_i32x4_shuffle(a, b, 0, 4, 1, 5);
}

LYNX_WASM_FORCEINLINE v128_t wasm_zip2_u32(v128_t a, v128_t b) noexcept {
    return wasm_i32x4_shuffle(a, b, 2, 6, 3, 7);
}

LYNX_WASM_FORCEINLINE v128_t wasm_zip1_u64(v128_t a, v128_t b) noexcept {
    return wasm_i64x2_shuffle(a, b, 0, 2);
}

LYNX_WASM_FORCEINLINE v128_t wasm_zip2_u64(v128_t a, v128_t b) noexcept {
    return wasm_i64x2_shuffle(a, b, 1, 3);
}

template <int N>
LYNX_WASM_FORCEINLINE v128_t wasm_ext_u8(v128_t a, v128_t b) noexcept {
    return wasm_i8x16_shuffle(
        a, b,
        N + 0,  N + 1,  N + 2,  N + 3,
        N + 4,  N + 5,  N + 6,  N + 7,
        N + 8,  N + 9,  N + 10, N + 11,
        N + 12, N + 13, N + 14, N + 15);
}

inline void wasm_gf16_tail(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        k0,
    uint8_t        k1b,
    uint8_t        k01,
    std::size_t    start,
    std::size_t    end,
    bool           add_to_dst) noexcept {
    for (std::size_t i = start; i < end; i += 2u) {
        const uint8_t x0 = src[i];
        const uint8_t x1 = src[i + 1u];
        const uint8_t t0 = wasm_gf8_scalar_byte(k0, x0);
        const uint8_t t1 = wasm_gf8_scalar_byte(k1b, x1);
        const uint8_t t2 = wasm_gf8_scalar_byte(k01, static_cast<uint8_t>(x0 ^ x1));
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

constexpr std::size_t kWasmStripBytes = 4096u;

template <unsigned N>
LYNX_NOINLINE void wasm_xor_fixed(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    std::size_t           len,
    bool                  acc,
    std::size_t           off) noexcept {
    const uint8_t* p[N];
    for (unsigned j = 0; j < N; ++j) {
        p[j] = srcs[j] + off;
    }
    auto step = [&](std::size_t i) noexcept -> v128_t {
        v128_t x = wasm_v128_xor(wasm_v128_load(p[0] + i), wasm_v128_load(p[1] + i));
        if constexpr (N >= 3) x = wasm_v128_xor(x, wasm_v128_load(p[2] + i));
        if constexpr (N == 4) x = wasm_v128_xor(x, wasm_v128_load(p[3] + i));
        if constexpr (N == 5) x = wasm_xor3(x, wasm_v128_load(p[3] + i), wasm_v128_load(p[4] + i));
        if constexpr (N >= 6) {
            const v128_t y = wasm_xor3(wasm_v128_load(p[3] + i), wasm_v128_load(p[4] + i), wasm_v128_load(p[5] + i));
            if constexpr (N == 6) x = wasm_v128_xor(x, y);
            if constexpr (N == 7) x = wasm_xor3(x, y, wasm_v128_load(p[6] + i));
            if constexpr (N == 8) {
                const v128_t z = wasm_v128_xor(wasm_v128_load(p[6] + i), wasm_v128_load(p[7] + i));
                x = wasm_xor3(x, y, z);
            }
        }
        if (acc) x = wasm_v128_xor(x, wasm_v128_load(dst + i));
        return x;
    };
    std::size_t i = 0u;
    for (; i + 64u <= len; i += 64u) {
        const v128_t a = step(i);
        const v128_t b = step(i + 16u);
        const v128_t c = step(i + 32u);
        const v128_t d = step(i + 48u);
        wasm_v128_store(dst + i,       a);
        wasm_v128_store(dst + i + 16u, b);
        wasm_v128_store(dst + i + 32u, c);
        wasm_v128_store(dst + i + 48u, d);
    }
    for (; i + 16u <= len; i += 16u) {
        wasm_v128_store(dst + i, step(i));
    }
    for (; i < len; ++i) {
        uint8_t v = acc ? dst[i] : 0u;
        for (unsigned j = 0; j < N; ++j) v ^= p[j][i];
        dst[i] = v;
    }
}

template <bool AllowEight>
inline void wasm_xor_multi_chunk(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    std::size_t           cnt,
    std::size_t           len,
    bool                  acc,
    std::size_t           off = 0u) noexcept {
    if constexpr (AllowEight) {
        switch (cnt) {
            case 8: return wasm_xor_fixed<8>(dst, srcs, len, acc, off);
            case 7: return wasm_xor_fixed<7>(dst, srcs, len, acc, off);
            case 6: return wasm_xor_fixed<6>(dst, srcs, len, acc, off);
            case 5: return wasm_xor_fixed<5>(dst, srcs, len, acc, off);
        }
    }
    switch (cnt) {
        case 4: return wasm_xor_fixed<4>(dst, srcs, len, acc, off);
        case 3: return wasm_xor_fixed<3>(dst, srcs, len, acc, off);
        case 2: return wasm_xor_fixed<2>(dst, srcs, len, acc, off);
        case 1:
            if (acc) xor_wasm_simd128(dst, srcs[0] + off, len);
            else if (dst != srcs[0] + off) std::memmove(dst, srcs[0] + off, len);
            break;
    }
}

template <bool Acc>
LYNX_NOINLINE void wasm_gf8_tile_4x2_impl(
    uint8_t* const       outs[4],
    const uint8_t* const srcs[2],
    const uint8_t        cm[4][2],
    std::size_t          len) noexcept {
    const v128_t mask_0f = wasm_u8x16_splat(0x0Fu);
    const v128_t l00 = wasm_load_lo(cm[0][0]), h00 = wasm_load_hi(cm[0][0]);
    const v128_t l01 = wasm_load_lo(cm[0][1]), h01 = wasm_load_hi(cm[0][1]);
    const v128_t l10 = wasm_load_lo(cm[1][0]), h10 = wasm_load_hi(cm[1][0]);
    const v128_t l11 = wasm_load_lo(cm[1][1]), h11 = wasm_load_hi(cm[1][1]);
    const v128_t l20 = wasm_load_lo(cm[2][0]), h20 = wasm_load_hi(cm[2][0]);
    const v128_t l21 = wasm_load_lo(cm[2][1]), h21 = wasm_load_hi(cm[2][1]);
    const v128_t l30 = wasm_load_lo(cm[3][0]), h30 = wasm_load_hi(cm[3][0]);
    const v128_t l31 = wasm_load_lo(cm[3][1]), h31 = wasm_load_hi(cm[3][1]);

    const uint8_t* const s0 = srcs[0];
    const uint8_t* const s1 = srcs[1];
    uint8_t* const o0 = outs[0];
    uint8_t* const o1 = outs[1];
    uint8_t* const o2 = outs[2];
    uint8_t* const o3 = outs[3];

    std::size_t i = 0u;
    auto step = [&](std::size_t pos) noexcept {
        const v128_t x0  = wasm_v128_load(s0 + pos);
        const v128_t x0l = wasm_v128_and(x0, mask_0f);
        const v128_t x0h = wasm_hi_nib(x0, mask_0f);
        const v128_t x1  = wasm_v128_load(s1 + pos);
        const v128_t x1l = wasm_v128_and(x1, mask_0f);
        const v128_t x1h = wasm_hi_nib(x1, mask_0f);

        v128_t a0 = wasm_gf8_mul_nib(x0l, x0h, l00, h00);
        if constexpr (Acc) a0 = wasm_v128_xor(a0, wasm_v128_load(o0 + pos));
        a0 = wasm_xor3(a0, wasm_i8x16_swizzle(l01, x1l), wasm_i8x16_swizzle(h01, x1h));
        wasm_v128_store(o0 + pos, a0);

        v128_t a1 = wasm_gf8_mul_nib(x0l, x0h, l10, h10);
        if constexpr (Acc) a1 = wasm_v128_xor(a1, wasm_v128_load(o1 + pos));
        a1 = wasm_xor3(a1, wasm_i8x16_swizzle(l11, x1l), wasm_i8x16_swizzle(h11, x1h));
        wasm_v128_store(o1 + pos, a1);

        v128_t a2 = wasm_gf8_mul_nib(x0l, x0h, l20, h20);
        if constexpr (Acc) a2 = wasm_v128_xor(a2, wasm_v128_load(o2 + pos));
        a2 = wasm_xor3(a2, wasm_i8x16_swizzle(l21, x1l), wasm_i8x16_swizzle(h21, x1h));
        wasm_v128_store(o2 + pos, a2);

        v128_t a3 = wasm_gf8_mul_nib(x0l, x0h, l30, h30);
        if constexpr (Acc) a3 = wasm_v128_xor(a3, wasm_v128_load(o3 + pos));
        a3 = wasm_xor3(a3, wasm_i8x16_swizzle(l31, x1l), wasm_i8x16_swizzle(h31, x1h));
        wasm_v128_store(o3 + pos, a3);
    };
    for (; i + 64u <= len; i += 64u) {
        step(i);
        step(i + 16u);
        step(i + 32u);
        step(i + 48u);
    }
    for (; i + 16u <= len; i += 16u) {
        step(i);
    }
    for (; i < len; ++i) {
        const uint8_t b0 = s0[i];
        const uint8_t b1 = s1[i];
        const uint8_t v0 = static_cast<uint8_t>(wasm_gf8_scalar_byte(cm[0][0], b0) ^ wasm_gf8_scalar_byte(cm[0][1], b1));
        const uint8_t v1 = static_cast<uint8_t>(wasm_gf8_scalar_byte(cm[1][0], b0) ^ wasm_gf8_scalar_byte(cm[1][1], b1));
        const uint8_t v2 = static_cast<uint8_t>(wasm_gf8_scalar_byte(cm[2][0], b0) ^ wasm_gf8_scalar_byte(cm[2][1], b1));
        const uint8_t v3 = static_cast<uint8_t>(wasm_gf8_scalar_byte(cm[3][0], b0) ^ wasm_gf8_scalar_byte(cm[3][1], b1));
        if constexpr (Acc) {
            o0[i] = static_cast<uint8_t>(o0[i] ^ v0);
            o1[i] = static_cast<uint8_t>(o1[i] ^ v1);
            o2[i] = static_cast<uint8_t>(o2[i] ^ v2);
            o3[i] = static_cast<uint8_t>(o3[i] ^ v3);
        } else {
            o0[i] = v0; o1[i] = v1; o2[i] = v2; o3[i] = v3;
        }
    }
}

template <std::size_t rb, std::size_t cb>
LYNX_NOINLINE void wasm_gf8_tile_small(
    uint8_t* const*       outs,
    const uint8_t* const* srcs,
    const uint8_t         cm[4][2],
    std::size_t           len,
    bool                  acc) noexcept {
    const v128_t mask_0f = wasm_u8x16_splat(0x0Fu);
    const uint8_t* const s0 = srcs[0];
    const uint8_t* const s1 = (cb > 1u) ? srcs[1] : nullptr;
    uint8_t* const d0 = outs[0];
    uint8_t* const d1 = (rb > 1u) ? outs[1] : d0;
    uint8_t* const d2 = (rb > 2u) ? outs[2] : d0;
    uint8_t* const d3 = (rb > 3u) ? outs[3] : d0;

    const v128_t lo0_0 = wasm_load_lo(cm[0][0]), hi0_0 = wasm_load_hi(cm[0][0]);
    const v128_t lo0_1 = (rb > 1u) ? wasm_load_lo(cm[1][0]) : lo0_0;
    const v128_t hi0_1 = (rb > 1u) ? wasm_load_hi(cm[1][0]) : hi0_0;
    const v128_t lo0_2 = (rb > 2u) ? wasm_load_lo(cm[2][0]) : lo0_0;
    const v128_t hi0_2 = (rb > 2u) ? wasm_load_hi(cm[2][0]) : hi0_0;
    const v128_t lo0_3 = (rb > 3u) ? wasm_load_lo(cm[3][0]) : lo0_0;
    const v128_t hi0_3 = (rb > 3u) ? wasm_load_hi(cm[3][0]) : hi0_0;

    const v128_t lo1_0 = (cb > 1u) ? wasm_load_lo(cm[0][1]) : lo0_0;
    const v128_t hi1_0 = (cb > 1u) ? wasm_load_hi(cm[0][1]) : hi0_0;
    const v128_t lo1_1 = (cb > 1u && rb > 1u) ? wasm_load_lo(cm[1][1]) : lo1_0;
    const v128_t hi1_1 = (cb > 1u && rb > 1u) ? wasm_load_hi(cm[1][1]) : hi1_0;
    const v128_t lo1_2 = (cb > 1u && rb > 2u) ? wasm_load_lo(cm[2][1]) : lo1_0;
    const v128_t hi1_2 = (cb > 1u && rb > 2u) ? wasm_load_hi(cm[2][1]) : hi1_0;
    const v128_t lo1_3 = (cb > 1u && rb > 3u) ? wasm_load_lo(cm[3][1]) : lo1_0;
    const v128_t hi1_3 = (cb > 1u && rb > 3u) ? wasm_load_hi(cm[3][1]) : hi1_0;

    std::size_t i = 0u;
    auto step = [&](std::size_t pos) noexcept {
        const v128_t x0  = wasm_v128_load(s0 + pos);
        const v128_t x0l = wasm_v128_and(x0, mask_0f);
        const v128_t x0h = wasm_hi_nib(x0, mask_0f);
        v128_t x1l = wasm_u8x16_splat(0u), x1h = wasm_u8x16_splat(0u);
        if constexpr (cb > 1u) {
            const v128_t x1 = wasm_v128_load(s1 + pos);
            x1l = wasm_v128_and(x1, mask_0f);
            x1h = wasm_hi_nib(x1, mask_0f);
        }
        auto do_row = [&](uint8_t* dst_r, v128_t l0, v128_t h0, v128_t l1, v128_t h1) noexcept {
            v128_t a = wasm_i8x16_swizzle(l0, x0l);
            const v128_t h = wasm_i8x16_swizzle(h0, x0h);
            a = acc ? wasm_xor3(a, h, wasm_v128_load(dst_r + pos)) : wasm_v128_xor(a, h);
            if constexpr (cb == 2u) {
                a = wasm_xor3(a, wasm_i8x16_swizzle(l1, x1l), wasm_i8x16_swizzle(h1, x1h));
            } else {
                (void)l1; (void)h1;
            }
            wasm_v128_store(dst_r + pos, a);
        };
        do_row(d0, lo0_0, hi0_0, lo1_0, hi1_0);
        if constexpr (rb > 1u) do_row(d1, lo0_1, hi0_1, lo1_1, hi1_1);
        if constexpr (rb > 2u) do_row(d2, lo0_2, hi0_2, lo1_2, hi1_2);
        if constexpr (rb > 3u) do_row(d3, lo0_3, hi0_3, lo1_3, hi1_3);
    };
    for (; i + 64u <= len; i += 64u) {
        step(i);
        step(i + 16u);
        step(i + 32u);
        step(i + 48u);
    }
    for (; i + 16u <= len; i += 16u) {
        step(i);
    }
    for (; i < len; ++i) {
        const uint8_t b0 = s0[i];
        const uint8_t b1 = (cb > 1u) ? s1[i] : 0u;
        for (std::size_t r = 0u; r < rb; ++r) {
            uint8_t v = wasm_gf8_scalar_byte(cm[r][0], b0);
            if constexpr (cb > 1u) v = static_cast<uint8_t>(v ^ wasm_gf8_scalar_byte(cm[r][1], b1));
            outs[r][i] = acc ? static_cast<uint8_t>(outs[r][i] ^ v) : v;
        }
    }
}

template <std::size_t cb>
inline void wasm_gf8_tile(
    uint8_t* const*       outs,
    std::size_t           rb,
    const uint8_t* const* srcs,
    const uint8_t         cm[4][2],
    std::size_t           len,
    bool                  acc) noexcept {
    switch (rb) {
        case 1: wasm_gf8_tile_small<1, cb>(outs, srcs, cm, len, acc); break;
        case 2: wasm_gf8_tile_small<2, cb>(outs, srcs, cm, len, acc); break;
        case 3: wasm_gf8_tile_small<3, cb>(outs, srcs, cm, len, acc); break;
        case 4:
            if constexpr (cb == 1u) {
                wasm_gf8_tile_small<4, 1>(outs, srcs, cm, len, acc);
            } else if (acc) {
                wasm_gf8_tile_4x2_impl<true>(outs, srcs, cm, len);
            } else {
                wasm_gf8_tile_4x2_impl<false>(outs, srcs, cm, len);
            }
            break;
    }
}

LYNX_WASM_FORCEINLINE void wasm_gf8_lincomb_chunk(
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
        wasm_xor_multi_chunk<false>(dst, srcs, cnt, len, acc);
        return;
    }
    const v128_t mask_0f = wasm_u8x16_splat(0x0Fu);
    const v128_t lo0 = wasm_load_lo(cf[0]), hi0 = wasm_load_hi(cf[0]);
    const v128_t lo1 = (cnt > 1u) ? wasm_load_lo(cf[1]) : lo0;
    const v128_t hi1 = (cnt > 1u) ? wasm_load_hi(cf[1]) : hi0;
    const v128_t lo2 = (cnt > 2u) ? wasm_load_lo(cf[2]) : lo0;
    const v128_t hi2 = (cnt > 2u) ? wasm_load_hi(cf[2]) : hi0;
    const v128_t lo3 = (cnt > 3u) ? wasm_load_lo(cf[3]) : lo0;
    const v128_t hi3 = (cnt > 3u) ? wasm_load_hi(cf[3]) : hi0;
    const uint8_t* const s0 = srcs[0];
    const uint8_t* const s1 = (cnt > 1u) ? srcs[1] : nullptr;
    const uint8_t* const s2 = (cnt > 2u) ? srcs[2] : nullptr;
    const uint8_t* const s3 = (cnt > 3u) ? srcs[3] : nullptr;
    std::size_t i = 0u;
    auto one_vec = [&](std::size_t pos) noexcept {
        v128_t v = wasm_gf8_mul_vec(wasm_v128_load(s0 + pos), lo0, hi0, mask_0f);
        if (acc) v = wasm_v128_xor(v, wasm_v128_load(dst + pos));
        if (cnt > 1u) v = wasm_v128_xor(v, wasm_gf8_mul_vec(wasm_v128_load(s1 + pos), lo1, hi1, mask_0f));
        if (cnt > 2u) v = wasm_v128_xor(v, wasm_gf8_mul_vec(wasm_v128_load(s2 + pos), lo2, hi2, mask_0f));
        if (cnt > 3u) v = wasm_v128_xor(v, wasm_gf8_mul_vec(wasm_v128_load(s3 + pos), lo3, hi3, mask_0f));
        wasm_v128_store(dst + pos, v);
    };
    for (; i + 64u <= len; i += 64u) {
        one_vec(i);
        one_vec(i + 16u);
        one_vec(i + 32u);
        one_vec(i + 48u);
    }
    for (; i + 16u <= len; i += 16u) {
        one_vec(i);
    }
    for (; i < len; ++i) {
        uint8_t v = acc ? dst[i] : 0u;
        for (std::size_t k = 0u; k < cnt; ++k) {
            v = static_cast<uint8_t>(v ^ wasm_gf8_scalar_byte(cf[k], srcs[k][i]));
        }
        dst[i] = v;
    }
}

LYNX_WASM_FORCEINLINE void wasm_gf16_load_deinterleave(
    const uint8_t* p,
    v128_t&        lo,
    v128_t&        hi) noexcept {
    const v128_t r0 = wasm_v128_load(p);
    const v128_t r1 = wasm_v128_load(p + 16u);
    lo = wasm_uzp1_u8(r0, r1);
    hi = wasm_uzp2_u8(r0, r1);
}

LYNX_WASM_FORCEINLINE void wasm_gf16_store_interleave(
    uint8_t* p,
    v128_t   lo,
    v128_t   hi) noexcept {
    wasm_v128_store(p,       wasm_zip1_u8(lo, hi));
    wasm_v128_store(p + 16u, wasm_zip2_u8(lo, hi));
}

LYNX_WASM_FORCEINLINE void wasm_gf16_acc_store_interleave(
    uint8_t* p,
    v128_t   lo,
    v128_t   hi) noexcept {
    wasm_v128_store(p,       wasm_v128_xor(wasm_v128_load(p),       wasm_zip1_u8(lo, hi)));
    wasm_v128_store(p + 16u, wasm_v128_xor(wasm_v128_load(p + 16u), wasm_zip2_u8(lo, hi)));
}


LYNX_WASM_FORCEINLINE void wasm_transpose16x16(
    v128_t& r0,  v128_t& r1,  v128_t& r2,  v128_t& r3,
    v128_t& r4,  v128_t& r5,  v128_t& r6,  v128_t& r7,
    v128_t& r8,  v128_t& r9,  v128_t& r10, v128_t& r11,
    v128_t& r12, v128_t& r13, v128_t& r14, v128_t& r15) noexcept {
    v128_t t0  = wasm_zip1_u8(r0,  r1);  v128_t t1  = wasm_zip2_u8(r0,  r1);
    v128_t t2  = wasm_zip1_u8(r2,  r3);  v128_t t3  = wasm_zip2_u8(r2,  r3);
    v128_t t4  = wasm_zip1_u8(r4,  r5);  v128_t t5  = wasm_zip2_u8(r4,  r5);
    v128_t t6  = wasm_zip1_u8(r6,  r7);  v128_t t7  = wasm_zip2_u8(r6,  r7);
    v128_t t8  = wasm_zip1_u8(r8,  r9);  v128_t t9  = wasm_zip2_u8(r8,  r9);
    v128_t t10 = wasm_zip1_u8(r10, r11); v128_t t11 = wasm_zip2_u8(r10, r11);
    v128_t t12 = wasm_zip1_u8(r12, r13); v128_t t13 = wasm_zip2_u8(r12, r13);
    v128_t t14 = wasm_zip1_u8(r14, r15); v128_t t15 = wasm_zip2_u8(r14, r15);

    r0  = wasm_zip1_u16(t0,  t2);  r1  = wasm_zip2_u16(t0,  t2);
    r2  = wasm_zip1_u16(t1,  t3);  r3  = wasm_zip2_u16(t1,  t3);
    r4  = wasm_zip1_u16(t4,  t6);  r5  = wasm_zip2_u16(t4,  t6);
    r6  = wasm_zip1_u16(t5,  t7);  r7  = wasm_zip2_u16(t5,  t7);
    r8  = wasm_zip1_u16(t8,  t10); r9  = wasm_zip2_u16(t8,  t10);
    r10 = wasm_zip1_u16(t9,  t11); r11 = wasm_zip2_u16(t9,  t11);
    r12 = wasm_zip1_u16(t12, t14); r13 = wasm_zip2_u16(t12, t14);
    r14 = wasm_zip1_u16(t13, t15); r15 = wasm_zip2_u16(t13, t15);

    t0  = wasm_zip1_u32(r0,  r4);  t1  = wasm_zip2_u32(r0,  r4);
    t2  = wasm_zip1_u32(r1,  r5);  t3  = wasm_zip2_u32(r1,  r5);
    t4  = wasm_zip1_u32(r2,  r6);  t5  = wasm_zip2_u32(r2,  r6);
    t6  = wasm_zip1_u32(r3,  r7);  t7  = wasm_zip2_u32(r3,  r7);
    t8  = wasm_zip1_u32(r8,  r12); t9  = wasm_zip2_u32(r8,  r12);
    t10 = wasm_zip1_u32(r9,  r13); t11 = wasm_zip2_u32(r9,  r13);
    t12 = wasm_zip1_u32(r10, r14); t13 = wasm_zip2_u32(r10, r14);
    t14 = wasm_zip1_u32(r11, r15); t15 = wasm_zip2_u32(r11, r15);

    r0  = wasm_zip1_u64(t0, t8);  r1  = wasm_zip2_u64(t0, t8);
    r2  = wasm_zip1_u64(t1, t9);  r3  = wasm_zip2_u64(t1, t9);
    r4  = wasm_zip1_u64(t2, t10); r5  = wasm_zip2_u64(t2, t10);
    r6  = wasm_zip1_u64(t3, t11); r7  = wasm_zip2_u64(t3, t11);
    r8  = wasm_zip1_u64(t4, t12); r9  = wasm_zip2_u64(t4, t12);
    r10 = wasm_zip1_u64(t5, t13); r11 = wasm_zip2_u64(t5, t13);
    r12 = wasm_zip1_u64(t6, t14); r13 = wasm_zip2_u64(t6, t14);
    r14 = wasm_zip1_u64(t7, t15); r15 = wasm_zip2_u64(t7, t15);
}

} // namespace

/* ========================================================================== */
/* Exported WebAssembly SIMD128 Leaf Kernels                                  */
/* ========================================================================== */

LYNX_NOINLINE void xor_wasm_simd128(
    uint8_t*       dst,
    const uint8_t* src,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const v128_t d0 = wasm_v128_xor(wasm_v128_load(dst + i),       wasm_v128_load(src + i));
        const v128_t d1 = wasm_v128_xor(wasm_v128_load(dst + i + 16u), wasm_v128_load(src + i + 16u));
        const v128_t d2 = wasm_v128_xor(wasm_v128_load(dst + i + 32u), wasm_v128_load(src + i + 32u));
        const v128_t d3 = wasm_v128_xor(wasm_v128_load(dst + i + 48u), wasm_v128_load(src + i + 48u));
        wasm_v128_store(dst + i,       d0);
        wasm_v128_store(dst + i + 16u, d1);
        wasm_v128_store(dst + i + 32u, d2);
        wasm_v128_store(dst + i + 48u, d3);
    }
    for (; i + 16u <= bytes; i += 16u) {
        wasm_v128_store(dst + i, wasm_v128_xor(wasm_v128_load(dst + i), wasm_v128_load(src + i)));
    }
    for (; i < bytes; ++i) dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
}

LYNX_NOINLINE void xor_diff_wasm_simd128(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const v128_t d0 = wasm_v128_xor(wasm_v128_load(a + i),       wasm_v128_load(b + i));
        const v128_t d1 = wasm_v128_xor(wasm_v128_load(a + i + 16u), wasm_v128_load(b + i + 16u));
        const v128_t d2 = wasm_v128_xor(wasm_v128_load(a + i + 32u), wasm_v128_load(b + i + 32u));
        const v128_t d3 = wasm_v128_xor(wasm_v128_load(a + i + 48u), wasm_v128_load(b + i + 48u));
        wasm_v128_store(dst + i,       d0);
        wasm_v128_store(dst + i + 16u, d1);
        wasm_v128_store(dst + i + 32u, d2);
        wasm_v128_store(dst + i + 48u, d3);
    }
    for (; i + 16u <= bytes; i += 16u) {
        wasm_v128_store(dst + i, wasm_v128_xor(wasm_v128_load(a + i), wasm_v128_load(b + i)));
    }
    for (; i < bytes; ++i) dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
}

LYNX_NOINLINE void gf8_mul_wasm_simd128(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) return;
    if (coeff == 0u) { std::memset(dst, 0, bytes); return; }
    if (coeff == 1u) { if (dst != src) std::memmove(dst, src, bytes); return; }
    const v128_t mask_0f = wasm_u8x16_splat(0x0Fu);
    const v128_t lo_tbl  = wasm_load_lo(coeff);
    const v128_t hi_tbl  = wasm_load_hi(coeff);
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const v128_t p0 = wasm_gf8_mul_vec(wasm_v128_load(src + i),       lo_tbl, hi_tbl, mask_0f);
        const v128_t p1 = wasm_gf8_mul_vec(wasm_v128_load(src + i + 16u), lo_tbl, hi_tbl, mask_0f);
        const v128_t p2 = wasm_gf8_mul_vec(wasm_v128_load(src + i + 32u), lo_tbl, hi_tbl, mask_0f);
        const v128_t p3 = wasm_gf8_mul_vec(wasm_v128_load(src + i + 48u), lo_tbl, hi_tbl, mask_0f);
        wasm_v128_store(dst + i,       p0);
        wasm_v128_store(dst + i + 16u, p1);
        wasm_v128_store(dst + i + 32u, p2);
        wasm_v128_store(dst + i + 48u, p3);
    }
    for (; i + 16u <= bytes; i += 16u) {
        wasm_v128_store(dst + i, wasm_gf8_mul_vec(wasm_v128_load(src + i), lo_tbl, hi_tbl, mask_0f));
    }
    for (; i < bytes; ++i) dst[i] = wasm_gf8_scalar_byte(coeff, src[i]);
}

LYNX_NOINLINE void gf8_muladd_wasm_simd128(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    if (bytes == 0u || coeff == 0u) return;
    if (coeff == 1u) { xor_wasm_simd128(dst, src, bytes); return; }
    const v128_t mask_0f = wasm_u8x16_splat(0x0Fu);
    const v128_t lo_tbl  = wasm_load_lo(coeff);
    const v128_t hi_tbl  = wasm_load_hi(coeff);
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const v128_t p0 = wasm_gf8_mul_vec(wasm_v128_load(src + i),       lo_tbl, hi_tbl, mask_0f);
        const v128_t p1 = wasm_gf8_mul_vec(wasm_v128_load(src + i + 16u), lo_tbl, hi_tbl, mask_0f);
        const v128_t p2 = wasm_gf8_mul_vec(wasm_v128_load(src + i + 32u), lo_tbl, hi_tbl, mask_0f);
        const v128_t p3 = wasm_gf8_mul_vec(wasm_v128_load(src + i + 48u), lo_tbl, hi_tbl, mask_0f);
        wasm_v128_store(dst + i,       wasm_v128_xor(wasm_v128_load(dst + i),       p0));
        wasm_v128_store(dst + i + 16u, wasm_v128_xor(wasm_v128_load(dst + i + 16u), p1));
        wasm_v128_store(dst + i + 32u, wasm_v128_xor(wasm_v128_load(dst + i + 32u), p2));
        wasm_v128_store(dst + i + 48u, wasm_v128_xor(wasm_v128_load(dst + i + 48u), p3));
    }
    for (; i + 16u <= bytes; i += 16u) {
        const v128_t p = wasm_gf8_mul_vec(wasm_v128_load(src + i), lo_tbl, hi_tbl, mask_0f);
        wasm_v128_store(dst + i, wasm_v128_xor(wasm_v128_load(dst + i), p));
    }
    for (; i < bytes; ++i) dst[i] = static_cast<uint8_t>(dst[i] ^ wasm_gf8_scalar_byte(coeff, src[i]));
}

LYNX_NOINLINE void gf8_muladd_2way_wasm_simd128(
    uint8_t*       dst,
    const uint8_t* src0, uint8_t c0,
    const uint8_t* src1, uint8_t c1,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) return;
    if (c0 == 0u && c1 == 0u) return;
    if (c0 == 0u) { gf8_muladd_wasm_simd128(dst, src1, c1, bytes); return; }
    if (c1 == 0u) { gf8_muladd_wasm_simd128(dst, src0, c0, bytes); return; }
    const v128_t mask_0f = wasm_u8x16_splat(0x0Fu);
    const v128_t l0 = wasm_load_lo(c0), h0 = wasm_load_hi(c0);
    const v128_t l1 = wasm_load_lo(c1), h1 = wasm_load_hi(c1);
    std::size_t i = 0u;
    auto step = [&](std::size_t pos) noexcept {
        const v128_t p = wasm_v128_xor(
            wasm_gf8_mul_vec(wasm_v128_load(src0 + pos), l0, h0, mask_0f),
            wasm_gf8_mul_vec(wasm_v128_load(src1 + pos), l1, h1, mask_0f));
        wasm_v128_store(dst + pos, wasm_v128_xor(wasm_v128_load(dst + pos), p));
    };
    for (; i + 64u <= bytes; i += 64u) {
        step(i);
        step(i + 16u);
        step(i + 32u);
        step(i + 48u);
    }
    for (; i + 16u <= bytes; i += 16u) {
        step(i);
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(
            dst[i] ^ wasm_gf8_scalar_byte(c0, src0[i]) ^ wasm_gf8_scalar_byte(c1, src1[i]));
    }
}

LYNX_NOINLINE void gf8_muladd_4way_wasm_simd128(
    uint8_t*       dst,
    const uint8_t* src0, uint8_t c0,
    const uint8_t* src1, uint8_t c1,
    const uint8_t* src2, uint8_t c2,
    const uint8_t* src3, uint8_t c3,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) return;
    if (c0 == 0u && c1 == 0u && c2 == 0u && c3 == 0u) return;
    const v128_t mask_0f = wasm_u8x16_splat(0x0Fu);
    const v128_t l0 = wasm_load_lo(c0), h0 = wasm_load_hi(c0);
    const v128_t l1 = wasm_load_lo(c1), h1 = wasm_load_hi(c1);
    const v128_t l2 = wasm_load_lo(c2), h2 = wasm_load_hi(c2);
    const v128_t l3 = wasm_load_lo(c3), h3 = wasm_load_hi(c3);
    std::size_t i = 0u;
    auto step = [&](std::size_t pos) noexcept {
        v128_t v = wasm_v128_load(dst + pos);
        v = wasm_v128_xor(v, wasm_gf8_mul_vec(wasm_v128_load(src0 + pos), l0, h0, mask_0f));
        v = wasm_v128_xor(v, wasm_gf8_mul_vec(wasm_v128_load(src1 + pos), l1, h1, mask_0f));
        v = wasm_v128_xor(v, wasm_gf8_mul_vec(wasm_v128_load(src2 + pos), l2, h2, mask_0f));
        v = wasm_v128_xor(v, wasm_gf8_mul_vec(wasm_v128_load(src3 + pos), l3, h3, mask_0f));
        wasm_v128_store(dst + pos, v);
    };
    for (; i + 64u <= bytes; i += 64u) {
        step(i);
        step(i + 16u);
        step(i + 32u);
        step(i + 48u);
    }
    for (; i + 16u <= bytes; i += 16u) {
        step(i);
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(
            dst[i] ^ wasm_gf8_scalar_byte(c0, src0[i]) ^ wasm_gf8_scalar_byte(c1, src1[i]) ^
            wasm_gf8_scalar_byte(c2, src2[i]) ^ wasm_gf8_scalar_byte(c3, src3[i]));
    }
}

LYNX_NOINLINE void xor_multi_region_wasm_simd128(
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
        if (accumulate) xor_wasm_simd128(dst, srcs[0], bytes);
        else if (dst != srcs[0]) std::memmove(dst, srcs[0], bytes);
        return;
    }
    if (src_count == 2u && !accumulate) {
        xor_diff_wasm_simd128(srcs[0], srcs[1], dst, bytes);
        return;
    }
    if (src_count <= 8u) {
        wasm_xor_multi_chunk<true>(dst, srcs, src_count, bytes, accumulate);
        return;
    }
    for (std::size_t off = 0u; off < bytes; off += kWasmStripBytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kWasmStripBytes) ? rem : kWasmStripBytes;
        bool acc = accumulate;
        std::size_t k = 0u;
        while (k < src_count) {
            const std::size_t cnt = (src_count - k >= 8u) ? 8u : (src_count - k);
            wasm_xor_multi_chunk<true>(dst + off, srcs + k, cnt, len, acc, off);
            acc = true;
            k += cnt;
        }
    }
}

LYNX_NOINLINE void gf8_lincomb_wasm_simd128(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint8_t*        coeffs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    if (bytes == 0u) return;
    for (std::size_t off = 0u; off < bytes; off += kWasmStripBytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kWasmStripBytes) ? rem : kWasmStripBytes;
        bool acc = accumulate;
        const uint8_t* ptrs[8];
        uint8_t cf[4];
        std::size_t cnt = 0u;
        for (std::size_t k = 0u; k < src_count; ++k) {
            const uint8_t c = coeffs[k];
            if (c == 0u) continue;
            ptrs[cnt] = srcs[k] + off;
            cf[cnt]   = c;
            ++cnt;
            if (cnt == 4u) {
                wasm_gf8_lincomb_chunk(dst + off, ptrs, cf, 4u, len, acc);
                acc = true;
                cnt = 0u;
            }
        }
        if (cnt > 0u) {
            wasm_gf8_lincomb_chunk(dst + off, ptrs, cf, cnt, len, acc);
            acc = true;
        }
        if (!acc) std::memset(dst + off, 0, len);
    }
}

LYNX_NOINLINE void gf8_mul_add_batch_wasm_simd128(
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
        gf8_lincomb_wasm_simd128(outputs[0], inputs, matrix, cols, bytes, accumulate);
        return;
    }
    const std::size_t strip_bytes = (cols >= 32u) ? 2048u : kWasmStripBytes;
    for (std::size_t off = 0u; off < bytes; off += strip_bytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < strip_bytes) ? rem : strip_bytes;
        std::size_t r = 0u;
        while (r < rows) {
            const std::size_t rb = (rows - r >= 4u) ? 4u : (rows - r);
            uint8_t* outs[4];
            for (std::size_t j = 0u; j < rb; ++j) {
                outs[j] = outputs[r + j] + off;
            }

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
                    wasm_gf8_tile<2>(outs, rb, srcs, cm, len, acc);
                    acc = true;
                    cb = 0u;
                }
            }
            if (cb > 0u) {
                wasm_gf8_tile<1>(outs, rb, srcs, cm, len, acc);
                acc = true;
            }
            if (!acc) {
                for (std::size_t j = 0u; j < rb; ++j) std::memset(outs[j], 0, len);
            }
            r += rb;
        }
    }
}

LYNX_NOINLINE void gf8_matvec_wasm_simd128(
    const uint8_t*        matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    gf8_mul_add_batch_wasm_simd128(matrix, rows, cols, inputs, outputs, bytes, accumulate);
}

LYNX_NOINLINE void gf16_mul_wasm_simd128(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u) return;
    if (coeff == 0u) { std::memset(dst, 0, n); return; }
    if (coeff == 1u) { if (dst != src) std::memmove(dst, src, n); return; }
    if ((coeff >> 8u) == 0u) {
        gf8_mul_wasm_simd128(dst, src, static_cast<uint8_t>(coeff & 0xFFu), n);
        return;
    }
    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
    std::size_t i = 0u;
    if (n >= 32u) {
        const v128_t mask_0f = wasm_u8x16_splat(0x0Fu);
        const v128_t l0  = wasm_load_lo(k0),  h0  = wasm_load_hi(k0);
        const v128_t l1b = wasm_load_lo(k1b), h1b = wasm_load_hi(k1b);
        const v128_t l01 = wasm_load_lo(k01), h01 = wasm_load_hi(k01);
        for (; i + 64u <= n; i += 64u) {
            v128_t a0, a1, b0, b1;
            wasm_gf16_load_deinterleave(src + i,       a0, a1);
            wasm_gf16_load_deinterleave(src + i + 32u, b0, b1);
            const v128_t at0 = wasm_gf8_mul_vec(a0, l0,  h0,  mask_0f);
            const v128_t at1 = wasm_gf8_mul_vec(a1, l1b, h1b, mask_0f);
            const v128_t at2 = wasm_gf8_mul_vec(wasm_v128_xor(a0, a1), l01, h01, mask_0f);
            const v128_t bt0 = wasm_gf8_mul_vec(b0, l0,  h0,  mask_0f);
            const v128_t bt1 = wasm_gf8_mul_vec(b1, l1b, h1b, mask_0f);
            const v128_t bt2 = wasm_gf8_mul_vec(wasm_v128_xor(b0, b1), l01, h01, mask_0f);
            wasm_gf16_store_interleave(dst + i,       wasm_v128_xor(at0, at1), wasm_v128_xor(at2, at0));
            wasm_gf16_store_interleave(dst + i + 32u, wasm_v128_xor(bt0, bt1), wasm_v128_xor(bt2, bt0));
        }
        for (; i + 32u <= n; i += 32u) {
            v128_t in0, in1;
            wasm_gf16_load_deinterleave(src + i, in0, in1);
            const v128_t t0 = wasm_gf8_mul_vec(in0, l0,  h0,  mask_0f);
            const v128_t t1 = wasm_gf8_mul_vec(in1, l1b, h1b, mask_0f);
            const v128_t t2 = wasm_gf8_mul_vec(wasm_v128_xor(in0, in1), l01, h01, mask_0f);
            wasm_gf16_store_interleave(dst + i, wasm_v128_xor(t0, t1), wasm_v128_xor(t2, t0));
        }
    }
    wasm_gf16_tail(dst, src, k0, k1b, k01, i, n, false);
}

LYNX_NOINLINE void gf16_muladd_wasm_simd128(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u || coeff == 0u) return;
    if (coeff == 1u) { xor_wasm_simd128(dst, src, n); return; }
    if ((coeff >> 8u) == 0u) {
        gf8_muladd_wasm_simd128(dst, src, static_cast<uint8_t>(coeff & 0xFFu), n);
        return;
    }
    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
    std::size_t i = 0u;
    if (n >= 32u) {
        const v128_t mask_0f = wasm_u8x16_splat(0x0Fu);
        const v128_t l0  = wasm_load_lo(k0),  h0  = wasm_load_hi(k0);
        const v128_t l1b = wasm_load_lo(k1b), h1b = wasm_load_hi(k1b);
        const v128_t l01 = wasm_load_lo(k01), h01 = wasm_load_hi(k01);
        for (; i + 64u <= n; i += 64u) {
            v128_t a0, a1, b0, b1;
            wasm_gf16_load_deinterleave(src + i,       a0, a1);
            wasm_gf16_load_deinterleave(src + i + 32u, b0, b1);
            const v128_t at0 = wasm_gf8_mul_vec(a0, l0,  h0,  mask_0f);
            const v128_t at1 = wasm_gf8_mul_vec(a1, l1b, h1b, mask_0f);
            const v128_t at2 = wasm_gf8_mul_vec(wasm_v128_xor(a0, a1), l01, h01, mask_0f);
            const v128_t bt0 = wasm_gf8_mul_vec(b0, l0,  h0,  mask_0f);
            const v128_t bt1 = wasm_gf8_mul_vec(b1, l1b, h1b, mask_0f);
            const v128_t bt2 = wasm_gf8_mul_vec(wasm_v128_xor(b0, b1), l01, h01, mask_0f);
            wasm_gf16_acc_store_interleave(dst + i,       wasm_v128_xor(at0, at1), wasm_v128_xor(at2, at0));
            wasm_gf16_acc_store_interleave(dst + i + 32u, wasm_v128_xor(bt0, bt1), wasm_v128_xor(bt2, bt0));
        }
        for (; i + 32u <= n; i += 32u) {
            v128_t in0, in1;
            wasm_gf16_load_deinterleave(src + i, in0, in1);
            const v128_t t0 = wasm_gf8_mul_vec(in0, l0,  h0,  mask_0f);
            const v128_t t1 = wasm_gf8_mul_vec(in1, l1b, h1b, mask_0f);
            const v128_t t2 = wasm_gf8_mul_vec(wasm_v128_xor(in0, in1), l01, h01, mask_0f);
            wasm_gf16_acc_store_interleave(dst + i, wasm_v128_xor(t0, t1), wasm_v128_xor(t2, t0));
        }
    }
    wasm_gf16_tail(dst, src, k0, k1b, k01, i, n, true);
}

namespace {

struct WasmGf16Pair {
    v128_t lo;
    v128_t hi;
};

template <std::size_t Rows>
LYNX_NOINLINE void wasm_gf16_matvec_tile(
    const uint16_t*       matrix,
    std::size_t           cols,
    const uint8_t* const* inputs,
    std::size_t           in_off,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    const v128_t mask_0f = wasm_u8x16_splat(0x0Fu);
    std::size_t i = 0u;
    for (; bytes - i >= 32u; i += 32u) {
        WasmGf16Pair acc[Rows]{};
        for (std::size_t c = 0u; c < cols; ++c) {
            uint16_t live = 0u;
            for (std::size_t r = 0u; r < Rows; ++r) {
                live = static_cast<uint16_t>(live | matrix[r * cols + c]);
            }
            if (live == 0u) continue;
            v128_t x, y;
            wasm_gf16_load_deinterleave(inputs[c] + in_off + i, x, y);
            const v128_t xy  = wasm_v128_xor(x, y);
            const v128_t xl  = wasm_v128_and(x, mask_0f),  xh  = wasm_hi_nib(x, mask_0f);
            const v128_t yl  = wasm_v128_and(y, mask_0f),  yh  = wasm_hi_nib(y, mask_0f);
            const v128_t xyl = wasm_v128_and(xy, mask_0f), xyh = wasm_hi_nib(xy, mask_0f);
            for (std::size_t r = 0u; r < Rows; ++r) {
                const uint16_t cf = matrix[r * cols + c];
                const uint8_t ca = static_cast<uint8_t>(cf & 0xFFu);
                const uint8_t cb = static_cast<uint8_t>(cf >> 8u);
                const uint8_t c20 = kGf8Tables.x20[cb];
                const uint8_t cab = static_cast<uint8_t>(ca ^ cb);
                const v128_t p0 = wasm_gf8_mul_nib(xl,  xh,  wasm_load_lo(ca),  wasm_load_hi(ca));
                const v128_t p1 = wasm_gf8_mul_nib(yl,  yh,  wasm_load_lo(c20), wasm_load_hi(c20));
                const v128_t p2 = wasm_gf8_mul_nib(xyl, xyh, wasm_load_lo(cab), wasm_load_hi(cab));
                acc[r].lo = wasm_xor3(acc[r].lo, p0, p1);
                acc[r].hi = wasm_xor3(acc[r].hi, p0, p2);
            }
        }
        for (std::size_t r = 0u; r < Rows; ++r) {
            if (accumulate) {
                wasm_gf16_acc_store_interleave(outputs[r] + i, acc[r].lo, acc[r].hi);
            } else {
                wasm_gf16_store_interleave(outputs[r] + i, acc[r].lo, acc[r].hi);
            }
        }
    }
    if (i == bytes) return;
    for (std::size_t r = 0u; r < Rows; ++r) {
        uint8_t* const out_r = outputs[r] + i;
        if (!accumulate) std::memset(out_r, 0, bytes - i);
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint16_t cf = matrix[r * cols + c];
            if (cf == 0u) continue;
            const uint8_t* const src_c = inputs[c] + in_off + i;
            for (std::size_t t = 0u; t < bytes - i; t += 2u) {
                const uint16_t cur = wasm_load_u16(out_r + t);
                const uint16_t src = wasm_load_u16(src_c + t);
                wasm_store_u16(out_r + t, static_cast<uint16_t>(cur ^ wasm_gf16_mul_u16(cf, src)));
            }
        }
    }
}

} // namespace

LYNX_NOINLINE void gf16_mul_add_batch_wasm_simd128(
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
    for (std::size_t off = 0u; off < n; off += kWasmStripBytes) {
        const std::size_t rem = n - off;
        const std::size_t len = (rem < kWasmStripBytes) ? rem : kWasmStripBytes;
        std::size_t r = 0u;
        for (; r + 4u <= rows; r += 4u) {
            uint8_t* out_s[4] = {outputs[r] + off, outputs[r + 1u] + off, outputs[r + 2u] + off, outputs[r + 3u] + off};
            wasm_gf16_matvec_tile<4u>(matrix + r * cols, cols, inputs, off, out_s, len, accumulate);
        }
        const std::size_t rem_r = rows - r;
        if (rem_r == 3u) {
            uint8_t* out_s[3] = {outputs[r] + off, outputs[r + 1u] + off, outputs[r + 2u] + off};
            wasm_gf16_matvec_tile<3u>(matrix + r * cols, cols, inputs, off, out_s, len, accumulate);
        } else if (rem_r == 2u) {
            uint8_t* out_s[2] = {outputs[r] + off, outputs[r + 1u] + off};
            wasm_gf16_matvec_tile<2u>(matrix + r * cols, cols, inputs, off, out_s, len, accumulate);
        } else if (rem_r == 1u) {
            uint8_t* out_s[1] = {outputs[r] + off};
            wasm_gf16_matvec_tile<1u>(matrix + r * cols, cols, inputs, off, out_s, len, accumulate);
        }
    }
}

LYNX_NOINLINE void gf16_matvec_wasm_simd128(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    gf16_mul_add_batch_wasm_simd128(matrix, rows, cols, inputs, outputs, bytes, accumulate);
}

LYNX_NOINLINE void gf16_lincomb_wasm_simd128(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint16_t*       coeffs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    gf16_mul_add_batch_wasm_simd128(coeffs, 1u, src_count, srcs, &dst, bytes, accumulate);
}

LYNX_NOINLINE void aos16_to_soa16_wasm_simd128(
    const uint8_t*  src,
    uint8_t* const* dst_lanes,
    std::size_t     n_stripes) noexcept {
    std::size_t s = 0u;
    for (; s + 16u <= n_stripes; s += 16u) {
        v128_t r0  = wasm_v128_load(src + (s + 0u)  * 16u);
        v128_t r1  = wasm_v128_load(src + (s + 1u)  * 16u);
        v128_t r2  = wasm_v128_load(src + (s + 2u)  * 16u);
        v128_t r3  = wasm_v128_load(src + (s + 3u)  * 16u);
        v128_t r4  = wasm_v128_load(src + (s + 4u)  * 16u);
        v128_t r5  = wasm_v128_load(src + (s + 5u)  * 16u);
        v128_t r6  = wasm_v128_load(src + (s + 6u)  * 16u);
        v128_t r7  = wasm_v128_load(src + (s + 7u)  * 16u);
        v128_t r8  = wasm_v128_load(src + (s + 8u)  * 16u);
        v128_t r9  = wasm_v128_load(src + (s + 9u)  * 16u);
        v128_t r10 = wasm_v128_load(src + (s + 10u) * 16u);
        v128_t r11 = wasm_v128_load(src + (s + 11u) * 16u);
        v128_t r12 = wasm_v128_load(src + (s + 12u) * 16u);
        v128_t r13 = wasm_v128_load(src + (s + 13u) * 16u);
        v128_t r14 = wasm_v128_load(src + (s + 14u) * 16u);
        v128_t r15 = wasm_v128_load(src + (s + 15u) * 16u);
        wasm_transpose16x16(r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15);
        wasm_v128_store(dst_lanes[0]  + s, r0);
        wasm_v128_store(dst_lanes[1]  + s, r1);
        wasm_v128_store(dst_lanes[2]  + s, r2);
        wasm_v128_store(dst_lanes[3]  + s, r3);
        wasm_v128_store(dst_lanes[4]  + s, r4);
        wasm_v128_store(dst_lanes[5]  + s, r5);
        wasm_v128_store(dst_lanes[6]  + s, r6);
        wasm_v128_store(dst_lanes[7]  + s, r7);
        wasm_v128_store(dst_lanes[8]  + s, r8);
        wasm_v128_store(dst_lanes[9]  + s, r9);
        wasm_v128_store(dst_lanes[10] + s, r10);
        wasm_v128_store(dst_lanes[11] + s, r11);
        wasm_v128_store(dst_lanes[12] + s, r12);
        wasm_v128_store(dst_lanes[13] + s, r13);
        wasm_v128_store(dst_lanes[14] + s, r14);
        wasm_v128_store(dst_lanes[15] + s, r15);
    }
    for (; s < n_stripes; ++s) {
        const uint8_t* const p = src + s * 16u;
        for (std::size_t lane = 0u; lane < 16u; ++lane) dst_lanes[lane][s] = p[lane];
    }
}

LYNX_NOINLINE void soa16_to_aos16_wasm_simd128(
    const uint8_t* const* src_lanes,
    uint8_t*              dst,
    std::size_t           n_stripes) noexcept {
    std::size_t s = 0u;
    for (; s + 16u <= n_stripes; s += 16u) {
        v128_t r0  = wasm_v128_load(src_lanes[0]  + s);
        v128_t r1  = wasm_v128_load(src_lanes[1]  + s);
        v128_t r2  = wasm_v128_load(src_lanes[2]  + s);
        v128_t r3  = wasm_v128_load(src_lanes[3]  + s);
        v128_t r4  = wasm_v128_load(src_lanes[4]  + s);
        v128_t r5  = wasm_v128_load(src_lanes[5]  + s);
        v128_t r6  = wasm_v128_load(src_lanes[6]  + s);
        v128_t r7  = wasm_v128_load(src_lanes[7]  + s);
        v128_t r8  = wasm_v128_load(src_lanes[8]  + s);
        v128_t r9  = wasm_v128_load(src_lanes[9]  + s);
        v128_t r10 = wasm_v128_load(src_lanes[10] + s);
        v128_t r11 = wasm_v128_load(src_lanes[11] + s);
        v128_t r12 = wasm_v128_load(src_lanes[12] + s);
        v128_t r13 = wasm_v128_load(src_lanes[13] + s);
        v128_t r14 = wasm_v128_load(src_lanes[14] + s);
        v128_t r15 = wasm_v128_load(src_lanes[15] + s);
        wasm_transpose16x16(r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15);
        wasm_v128_store(dst + (s + 0u)  * 16u, r0);
        wasm_v128_store(dst + (s + 1u)  * 16u, r1);
        wasm_v128_store(dst + (s + 2u)  * 16u, r2);
        wasm_v128_store(dst + (s + 3u)  * 16u, r3);
        wasm_v128_store(dst + (s + 4u)  * 16u, r4);
        wasm_v128_store(dst + (s + 5u)  * 16u, r5);
        wasm_v128_store(dst + (s + 6u)  * 16u, r6);
        wasm_v128_store(dst + (s + 7u)  * 16u, r7);
        wasm_v128_store(dst + (s + 8u)  * 16u, r8);
        wasm_v128_store(dst + (s + 9u)  * 16u, r9);
        wasm_v128_store(dst + (s + 10u) * 16u, r10);
        wasm_v128_store(dst + (s + 11u) * 16u, r11);
        wasm_v128_store(dst + (s + 12u) * 16u, r12);
        wasm_v128_store(dst + (s + 13u) * 16u, r13);
        wasm_v128_store(dst + (s + 14u) * 16u, r14);
        wasm_v128_store(dst + (s + 15u) * 16u, r15);
    }
    for (; s < n_stripes; ++s) {
        uint8_t* const p = dst + s * 16u;
        for (std::size_t lane = 0u; lane < 16u; ++lane) p[lane] = src_lanes[lane][s];
    }
}

namespace {

template <bool kFull>
inline v128_t wasm_t16_ld_tail(const uint8_t* p, std::size_t rem) noexcept {
    if constexpr (kFull) {
        (void)rem;
        return wasm_v128_load(p);
    } else {
        alignas(16) uint8_t tmp[16] = {};
        std::memcpy(tmp, p, rem);
        return wasm_v128_load(tmp);
    }
}

template <bool kFull>
inline void wasm_t16_st_tail(uint8_t* p, std::size_t rem, v128_t v) noexcept {
    if constexpr (kFull) {
        (void)rem;
        wasm_v128_store(p, v);
    } else {
        alignas(16) uint8_t tmp[16];
        wasm_v128_store(tmp, v);
        std::memcpy(p, tmp, rem);
    }
}

struct T16AffTwiddlesWasm {
    uint8_t s0[8];
    uint8_t s1[4];
    uint8_t s2[2];
    uint8_t s3;
};

constexpr T16AffTwiddlesWasm kT16DataTwWasm[4] = {
    {{0x10u, 0x12u, 0x14u, 0x16u, 0x18u, 0x1au, 0x1cu, 0x1eu}, {0x78u, 0x7eu, 0x64u, 0x62u}, {0x61u, 0x77u}, 0x0bu},
    {{0x20u, 0x22u, 0x24u, 0x26u, 0x28u, 0x2au, 0x2cu, 0x2eu}, {0xedu, 0xebu, 0xf1u, 0xf7u}, {0x26u, 0x30u}, 0xaeu},
    {{0x30u, 0x32u, 0x34u, 0x36u, 0x38u, 0x3au, 0x3cu, 0x3eu}, {0x95u, 0x93u, 0x89u, 0x8fu}, {0x47u, 0x51u}, 0xa5u},
    {{0x40u, 0x42u, 0x44u, 0x46u, 0x48u, 0x4au, 0x4cu, 0x4eu}, {0xb3u, 0xb5u, 0xafu, 0xa9u}, {0xb7u, 0xa1u}, 0x21u},
};

template <bool kFull, bool kFirstGroup>
LYNX_WASM_FORCEINLINE void wasm_t16_inv_group_one(
    const uint8_t* const*     LYNX_RESTRICT dm,
    uint8_t* const*           LYNX_RESTRICT acc,
    uint8_t* const*           LYNX_RESTRICT dx_acc,
    const T16AffTwiddlesWasm&               tw,
    std::size_t                             off,
    std::size_t                             tail_rem,
    v128_t                                  m0f,
    const Gf8NibbleTables*                  tbl) noexcept {
    #define LYNX_T16_LD(PTR) (((PTR) == nullptr) ? wasm_u8x16_splat(0u) : wasm_t16_ld_tail<kFull>((PTR) + off, tail_rem))
    #define LYNX_T16_LDU_NN(PTR) wasm_t16_ld_tail<kFull>((PTR) + off, tail_rem)
    #define LYNX_T16_STU(PTR, V) wasm_t16_st_tail<kFull>((PTR) + off, tail_rem, (V))
    #define LYNX_AFF_INV_BF(A, B, C_U8) do {         const uint8_t _c = (C_U8);         (B) = wasm_v128_xor((A), (B));         (A) = wasm_v128_xor((A), wasm_gf8_mul_vec((B), wasm_v128_load(tbl->lo[_c]), wasm_v128_load(tbl->hi[_c]), m0f));     } while (0)
    #define LYNX_AFF_INV_S3_STORE(REG0, REG1, I0, I1) do {         LYNX_AFF_INV_BF(REG0, REG1, tw.s3);         v128_t _v0 = kFirstGroup ? (REG0) : wasm_v128_xor((REG0), LYNX_T16_LDU_NN(acc[I0]));         v128_t _v1 = kFirstGroup ? (REG1) : wasm_v128_xor((REG1), LYNX_T16_LDU_NN(acc[I1]));         LYNX_T16_STU(acc[I0], _v0);         LYNX_T16_STU(acc[I1], _v1);     } while (0)
    #define LYNX_T16_DX_ONE(REG, IDX) do {         v128_t _vd = kFirstGroup ? (REG) : wasm_v128_xor((REG), LYNX_T16_LDU_NN(dx_acc[IDX]));         LYNX_T16_STU(dx_acc[IDX], _vd);     } while (0)

    v128_t x0  = LYNX_T16_LD(dm[0]);  v128_t x1  = LYNX_T16_LD(dm[1]);
    v128_t x2  = LYNX_T16_LD(dm[2]);  v128_t x3  = LYNX_T16_LD(dm[3]);
    v128_t x4  = LYNX_T16_LD(dm[4]);  v128_t x5  = LYNX_T16_LD(dm[5]);
    v128_t x6  = LYNX_T16_LD(dm[6]);  v128_t x7  = LYNX_T16_LD(dm[7]);
    v128_t x8  = LYNX_T16_LD(dm[8]);  v128_t x9  = LYNX_T16_LD(dm[9]);
    v128_t x10 = LYNX_T16_LD(dm[10]); v128_t x11 = LYNX_T16_LD(dm[11]);
    v128_t x12 = LYNX_T16_LD(dm[12]); v128_t x13 = LYNX_T16_LD(dm[13]);
    v128_t x14 = LYNX_T16_LD(dm[14]); v128_t x15 = LYNX_T16_LD(dm[15]);
    if (dx_acc != nullptr) {
        LYNX_T16_DX_ONE(x0,  0);  LYNX_T16_DX_ONE(x1,  1);
        LYNX_T16_DX_ONE(x2,  2);  LYNX_T16_DX_ONE(x3,  3);
        LYNX_T16_DX_ONE(x4,  4);  LYNX_T16_DX_ONE(x5,  5);
        LYNX_T16_DX_ONE(x6,  6);  LYNX_T16_DX_ONE(x7,  7);
        LYNX_T16_DX_ONE(x8,  8);  LYNX_T16_DX_ONE(x9,  9);
        LYNX_T16_DX_ONE(x10, 10); LYNX_T16_DX_ONE(x11, 11);
        LYNX_T16_DX_ONE(x12, 12); LYNX_T16_DX_ONE(x13, 13);
        LYNX_T16_DX_ONE(x14, 14); LYNX_T16_DX_ONE(x15, 15);
    }
    LYNX_AFF_INV_BF(x0,  x1,  tw.s0[0]);
    LYNX_AFF_INV_BF(x2,  x3,  tw.s0[1]);
    LYNX_AFF_INV_BF(x4,  x5,  tw.s0[2]);
    LYNX_AFF_INV_BF(x6,  x7,  tw.s0[3]);
    LYNX_AFF_INV_BF(x8,  x9,  tw.s0[4]);
    LYNX_AFF_INV_BF(x10, x11, tw.s0[5]);
    LYNX_AFF_INV_BF(x12, x13, tw.s0[6]);
    LYNX_AFF_INV_BF(x14, x15, tw.s0[7]);
    LYNX_AFF_INV_BF(x0,  x2,  tw.s1[0]); LYNX_AFF_INV_BF(x1,  x3,  tw.s1[0]);
    LYNX_AFF_INV_BF(x4,  x6,  tw.s1[1]); LYNX_AFF_INV_BF(x5,  x7,  tw.s1[1]);
    LYNX_AFF_INV_BF(x8,  x10, tw.s1[2]); LYNX_AFF_INV_BF(x9,  x11, tw.s1[2]);
    LYNX_AFF_INV_BF(x12, x14, tw.s1[3]); LYNX_AFF_INV_BF(x13, x15, tw.s1[3]);
    LYNX_AFF_INV_BF(x0,  x4,  tw.s2[0]); LYNX_AFF_INV_BF(x1,  x5,  tw.s2[0]);
    LYNX_AFF_INV_BF(x2,  x6,  tw.s2[0]); LYNX_AFF_INV_BF(x3,  x7,  tw.s2[0]);
    LYNX_AFF_INV_BF(x8,  x12, tw.s2[1]); LYNX_AFF_INV_BF(x9,  x13, tw.s2[1]);
    LYNX_AFF_INV_BF(x10, x14, tw.s2[1]); LYNX_AFF_INV_BF(x11, x15, tw.s2[1]);
    LYNX_AFF_INV_S3_STORE(x0, x8,  0, 8);  LYNX_AFF_INV_S3_STORE(x1, x9,  1, 9);
    LYNX_AFF_INV_S3_STORE(x2, x10, 2, 10); LYNX_AFF_INV_S3_STORE(x3, x11, 3, 11);
    LYNX_AFF_INV_S3_STORE(x4, x12, 4, 12); LYNX_AFF_INV_S3_STORE(x5, x13, 5, 13);
    LYNX_AFF_INV_S3_STORE(x6, x14, 6, 14); LYNX_AFF_INV_S3_STORE(x7, x15, 7, 15);

    #undef LYNX_T16_DX_ONE
    #undef LYNX_AFF_INV_S3_STORE
    #undef LYNX_AFF_INV_BF
    #undef LYNX_T16_STU
    #undef LYNX_T16_LDU_NN
    #undef LYNX_T16_LD
}

template <bool kFull, bool kFirstGroup>
LYNX_NOINLINE void wasm_t16_inv_group_strip(
    const uint8_t* const*     LYNX_RESTRICT dm,
    uint8_t* const*           LYNX_RESTRICT acc,
    uint8_t* const*           LYNX_RESTRICT dx_acc,
    const T16AffTwiddlesWasm&               tw,
    std::size_t                             base_off,
    std::size_t                             strip_len,
    std::size_t                             tail_rem) noexcept {
    const v128_t m0f = wasm_u8x16_splat(0x0Fu);
    const Gf8NibbleTables* tbl = &kGf8Tables;
    if constexpr (kFull) {
#if defined(__clang__)
        #endif
        for (std::size_t s = 0u; s < strip_len; s += 16u) {
            wasm_t16_inv_group_one<true, kFirstGroup>(dm, acc, dx_acc, tw, base_off + s, 16u, m0f, tbl);
        }
    } else {
        (void)strip_len;
        wasm_t16_inv_group_one<false, kFirstGroup>(dm, acc, dx_acc, tw, base_off, tail_rem, m0f, tbl);
    }
}

template <bool kFull, bool kXorDiag>
LYNX_WASM_FORCEINLINE void wasm_t16_fwd_one(
    uint8_t* const*       LYNX_RESTRICT y_out,
    const uint8_t* const* LYNX_RESTRICT dx_acc,
    std::size_t                         off,
    std::size_t                         tail_rem,
    v128_t                              m0f,
    const Gf8NibbleTables*              tbl) noexcept {
    #define LYNX_T16_LDU_NN(PTR) wasm_t16_ld_tail<kFull>((PTR) + off, tail_rem)
    #define LYNX_T16_STU(PTR, V) wasm_t16_st_tail<kFull>((PTR) + off, tail_rem, (V))
    #define LYNX_AFF_FWD_BF_LH(A, B, LO, HI) do {         (A) = wasm_v128_xor((A), wasm_gf8_mul_vec((B), (LO), (HI), m0f));         (B) = wasm_v128_xor((A), (B));     } while (0)
    #define LYNX_AFF_FWD_BF0(A, B) do { (B) = wasm_v128_xor((A), (B)); } while (0)
    #define LYNX_AFF_FWD_STORE_PAIR(R0, R1, I0, I1) do {         if constexpr (kXorDiag) {             (R0) = wasm_v128_xor((R0), LYNX_T16_LDU_NN(dx_acc[I0]));             (R1) = wasm_v128_xor((R1), LYNX_T16_LDU_NN(dx_acc[I1]));         }         LYNX_T16_STU(y_out[I0], (R0));         LYNX_T16_STU(y_out[I1], (R1));     } while (0)

    v128_t x0  = LYNX_T16_LDU_NN(y_out[0]);  v128_t x1  = LYNX_T16_LDU_NN(y_out[1]);
    v128_t x2  = LYNX_T16_LDU_NN(y_out[2]);  v128_t x3  = LYNX_T16_LDU_NN(y_out[3]);
    v128_t x4  = LYNX_T16_LDU_NN(y_out[4]);  v128_t x5  = LYNX_T16_LDU_NN(y_out[5]);
    v128_t x6  = LYNX_T16_LDU_NN(y_out[6]);  v128_t x7  = LYNX_T16_LDU_NN(y_out[7]);
    v128_t x8  = LYNX_T16_LDU_NN(y_out[8]);  v128_t x9  = LYNX_T16_LDU_NN(y_out[9]);
    v128_t x10 = LYNX_T16_LDU_NN(y_out[10]); v128_t x11 = LYNX_T16_LDU_NN(y_out[11]);
    v128_t x12 = LYNX_T16_LDU_NN(y_out[12]); v128_t x13 = LYNX_T16_LDU_NN(y_out[13]);
    v128_t x14 = LYNX_T16_LDU_NN(y_out[14]); v128_t x15 = LYNX_T16_LDU_NN(y_out[15]);

    LYNX_AFF_FWD_BF0(x0, x8);  LYNX_AFF_FWD_BF0(x1, x9);
    LYNX_AFF_FWD_BF0(x2, x10); LYNX_AFF_FWD_BF0(x3, x11);
    LYNX_AFF_FWD_BF0(x4, x12); LYNX_AFF_FWD_BF0(x5, x13);
    LYNX_AFF_FWD_BF0(x6, x14); LYNX_AFF_FWD_BF0(x7, x15);
    LYNX_AFF_FWD_BF0(x0, x4);  LYNX_AFF_FWD_BF0(x1, x5);
    LYNX_AFF_FWD_BF0(x2, x6);  LYNX_AFF_FWD_BF0(x3, x7);

    {
        const v128_t lo = wasm_v128_load(tbl->lo[0x16u]), hi = wasm_v128_load(tbl->hi[0x16u]);
        LYNX_AFF_FWD_BF_LH(x8,  x12, lo, hi); LYNX_AFF_FWD_BF_LH(x9,  x13, lo, hi);
        LYNX_AFF_FWD_BF_LH(x10, x14, lo, hi); LYNX_AFF_FWD_BF_LH(x11, x15, lo, hi);
    }
    LYNX_AFF_FWD_BF0(x0, x2);  LYNX_AFF_FWD_BF0(x1, x3);
    {
        const v128_t lo = wasm_v128_load(tbl->lo[0x06u]), hi = wasm_v128_load(tbl->hi[0x06u]);
        LYNX_AFF_FWD_BF_LH(x4, x6, lo, hi); LYNX_AFF_FWD_BF_LH(x5, x7, lo, hi);
    }
    {
        const v128_t lo = wasm_v128_load(tbl->lo[0x1cu]), hi = wasm_v128_load(tbl->hi[0x1cu]);
        LYNX_AFF_FWD_BF_LH(x8, x10, lo, hi); LYNX_AFF_FWD_BF_LH(x9, x11, lo, hi);
    }
    {
        const v128_t lo = wasm_v128_load(tbl->lo[0x1au]), hi = wasm_v128_load(tbl->hi[0x1au]);
        LYNX_AFF_FWD_BF_LH(x12, x14, lo, hi); LYNX_AFF_FWD_BF_LH(x13, x15, lo, hi);
    }

    LYNX_AFF_FWD_BF0(x0, x1);
    LYNX_AFF_FWD_STORE_PAIR(x0, x1, 0, 1);
    {
        const v128_t lo = wasm_v128_load(tbl->lo[0x02u]), hi = wasm_v128_load(tbl->hi[0x02u]);
        LYNX_AFF_FWD_BF_LH(x2, x3, lo, hi);
        LYNX_AFF_FWD_STORE_PAIR(x2, x3, 2, 3);
    }
    {
        const v128_t lo = wasm_v128_load(tbl->lo[0x04u]), hi = wasm_v128_load(tbl->hi[0x04u]);
        LYNX_AFF_FWD_BF_LH(x4, x5, lo, hi);
        LYNX_AFF_FWD_STORE_PAIR(x4, x5, 4, 5);
    }
    {
        const v128_t lo = wasm_v128_load(tbl->lo[0x06u]), hi = wasm_v128_load(tbl->hi[0x06u]);
        LYNX_AFF_FWD_BF_LH(x6, x7, lo, hi);
        LYNX_AFF_FWD_STORE_PAIR(x6, x7, 6, 7);
    }
    {
        const v128_t lo = wasm_v128_load(tbl->lo[0x08u]), hi = wasm_v128_load(tbl->hi[0x08u]);
        LYNX_AFF_FWD_BF_LH(x8, x9, lo, hi);
        LYNX_AFF_FWD_STORE_PAIR(x8, x9, 8, 9);
    }
    {
        const v128_t lo = wasm_v128_load(tbl->lo[0x0au]), hi = wasm_v128_load(tbl->hi[0x0au]);
        LYNX_AFF_FWD_BF_LH(x10, x11, lo, hi);
        LYNX_AFF_FWD_STORE_PAIR(x10, x11, 10, 11);
    }
    {
        const v128_t lo = wasm_v128_load(tbl->lo[0x0cu]), hi = wasm_v128_load(tbl->hi[0x0cu]);
        LYNX_AFF_FWD_BF_LH(x12, x13, lo, hi);
        LYNX_AFF_FWD_STORE_PAIR(x12, x13, 12, 13);
    }
    {
        const v128_t lo = wasm_v128_load(tbl->lo[0x0eu]), hi = wasm_v128_load(tbl->hi[0x0eu]);
        LYNX_AFF_FWD_BF_LH(x14, x15, lo, hi);
        LYNX_AFF_FWD_STORE_PAIR(x14, x15, 14, 15);
    }

    #undef LYNX_AFF_FWD_STORE_PAIR
    #undef LYNX_AFF_FWD_BF0
    #undef LYNX_AFF_FWD_BF_LH
    #undef LYNX_T16_STU
    #undef LYNX_T16_LDU_NN
}

template <bool kFull>
LYNX_NOINLINE void wasm_t16_fwd_strip(
    uint8_t* const*       LYNX_RESTRICT y_out,
    const uint8_t* const* LYNX_RESTRICT dx_acc,
    bool                                xor_diag_into_y,
    std::size_t                         base_off,
    std::size_t                         strip_len,
    std::size_t                         tail_rem) noexcept {
    const v128_t m0f = wasm_u8x16_splat(0x0Fu);
    const Gf8NibbleTables* tbl = &kGf8Tables;
    if constexpr (kFull) {
        if (xor_diag_into_y) {
#if defined(__clang__)
            #endif
            for (std::size_t s = 0u; s < strip_len; s += 16u) {
                wasm_t16_fwd_one<true, true>(y_out, dx_acc, base_off + s, 16u, m0f, tbl);
            }
        } else {
#if defined(__clang__)
            #endif
            for (std::size_t s = 0u; s < strip_len; s += 16u) {
                wasm_t16_fwd_one<true, false>(y_out, dx_acc, base_off + s, 16u, m0f, tbl);
            }
        }
    } else {
        (void)strip_len;
        if (xor_diag_into_y) {
            wasm_t16_fwd_one<false, true>(y_out, dx_acc, base_off, tail_rem, m0f, tbl);
        } else {
            wasm_t16_fwd_one<false, false>(y_out, dx_acc, base_off, tail_rem, m0f, tbl);
        }
    }
}

} // namespace

LYNX_NOINLINE void t16_cauchy145_wasm_simd128(
    const uint8_t* const data_in[64],
    uint8_t* const       y_out[16],
    uint8_t* const       dxor_out[16],
    bool                 xor_diag_into_y,
    std::size_t          bytes) noexcept;

namespace {

LYNX_NOINLINE void wasm_t16_cauchy145_diag_nodx(
    const uint8_t* const data_in[64],
    uint8_t* const       y_out[16],
    std::size_t          bytes) noexcept {
    alignas(64) uint8_t dx_local[16][64];
    uint8_t* dx_p[16];
    for (std::size_t u = 0u; u < 16u; ++u) dx_p[u] = dx_local[u];
    const uint8_t* dm_sub[64];
    uint8_t* y_sub[16];
    for (std::size_t off = 0u; off < bytes; off += 64u) {
        const std::size_t chunk = (bytes - off < 64u) ? (bytes - off) : 64u;
        for (std::size_t d = 0u; d < 64u; ++d) {
            dm_sub[d] = (data_in[d] != nullptr) ? (data_in[d] + off) : nullptr;
        }
        for (std::size_t u = 0u; u < 16u; ++u) {
            y_sub[u] = y_out[u] + off;
        }
        t16_cauchy145_wasm_simd128(dm_sub, y_sub, dx_p, true, chunk);
    }
}

} // namespace

LYNX_NOINLINE void t16_cauchy145_wasm_simd128(
    const uint8_t* const data_in[64],
    uint8_t* const       y_out[16],
    uint8_t* const       dxor_out[16],
    bool                 xor_diag_into_y,
    std::size_t          bytes) noexcept {
    if (xor_diag_into_y && dxor_out == nullptr) {
        wasm_t16_cauchy145_diag_nodx(data_in, y_out, bytes);
        return;
    }
    const uint8_t* const* dx_ro = dxor_out;
    static constexpr std::size_t kGroupTile = 2048u;
    std::size_t off = 0u;
    for (; off < bytes; off += kGroupTile) {
        const std::size_t tile_len = (bytes - off < kGroupTile) ? (bytes - off) : kGroupTile;
        const std::size_t full_len = (tile_len / 16u) * 16u;
        if (full_len > 0u) {
            wasm_t16_inv_group_strip<true, true>(data_in + 0u,   y_out, dxor_out, kT16DataTwWasm[0], off, full_len, 16u);
            wasm_t16_inv_group_strip<true, false>(data_in + 16u, y_out, dxor_out, kT16DataTwWasm[1], off, full_len, 16u);
            wasm_t16_inv_group_strip<true, false>(data_in + 32u, y_out, dxor_out, kT16DataTwWasm[2], off, full_len, 16u);
            wasm_t16_inv_group_strip<true, false>(data_in + 48u, y_out, dxor_out, kT16DataTwWasm[3], off, full_len, 16u);
            wasm_t16_fwd_strip<true>(y_out, dx_ro, xor_diag_into_y, off, full_len, 16u);
        }
        if (full_len < tile_len) {
            const std::size_t rem = tile_len - full_len;
            const std::size_t toff = off + full_len;
            wasm_t16_inv_group_strip<false, true>(data_in + 0u,   y_out, dxor_out, kT16DataTwWasm[0], toff, 16u, rem);
            wasm_t16_inv_group_strip<false, false>(data_in + 16u, y_out, dxor_out, kT16DataTwWasm[1], toff, 16u, rem);
            wasm_t16_inv_group_strip<false, false>(data_in + 32u, y_out, dxor_out, kT16DataTwWasm[2], toff, 16u, rem);
            wasm_t16_inv_group_strip<false, false>(data_in + 48u, y_out, dxor_out, kT16DataTwWasm[3], toff, 16u, rem);
            wasm_t16_fwd_strip<false>(y_out, dx_ro, xor_diag_into_y, toff, 16u, rem);
        }
    }
}

LYNX_NOINLINE void e16_mul_gamma_aos_wasm_simd128(
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    alignas(16) static constexpr uint8_t kSb0[16] = {
        15u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u,
        0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u
    };
    alignas(16) static constexpr uint8_t kSb13[16] = {
        0x80u, 15u, 0x80u, 15u, 0x80u, 0x80u, 0x80u, 0x80u,
        0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u
    };
    const v128_t lo   = wasm_load_lo(kE16PolyC0), hi = wasm_load_hi(kE16PolyC0);
    const v128_t m0f  = wasm_u8x16_splat(0x0Fu), z = wasm_u8x16_splat(0u);
    const v128_t sb0  = wasm_v128_load(kSb0), sb13 = wasm_v128_load(kSb13);
    for (std::size_t off = 0u; off + 16u <= bytes; off += 16u) {
        const v128_t a   = wasm_v128_load(src + off);
        const v128_t p06 = wasm_gf8_mul_vec(a, lo, hi, m0f);
        wasm_v128_store(
            dst + off,
            wasm_v128_xor(
                wasm_v128_xor(a, wasm_ext_u8<15>(z, a)),
                wasm_v128_xor(wasm_i8x16_swizzle(p06, sb0), wasm_i8x16_swizzle(a, sb13))));
    }
}

LYNX_NOINLINE void e16_mul_gamma_inv_aos_wasm_simd128(
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    alignas(16) static constexpr uint8_t kSh[16] = {
        0u, 0x80u, 0x80u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u
    };
    const v128_t lo  = wasm_load_lo(kE16Inv07), hi = wasm_load_hi(kE16Inv07);
    const v128_t m0f = wasm_u8x16_splat(0x0Fu), z = wasm_u8x16_splat(0u), sh = wasm_v128_load(kSh);
    for (std::size_t off = 0u; off + 16u <= bytes; off += 16u) {
        const v128_t a  = wasm_v128_load(src + off);
        const v128_t x1 = wasm_v128_xor(a,  wasm_ext_u8<8>(a,  z));
        const v128_t x2 = wasm_v128_xor(x1, wasm_ext_u8<4>(x1, z));
        const v128_t x3 = wasm_v128_xor(x2, wasm_ext_u8<2>(x2, z));
        const v128_t x4 = wasm_v128_xor(x3, wasm_ext_u8<1>(x3, z));
        wasm_v128_store(
            dst + off,
            wasm_v128_xor(wasm_ext_u8<1>(x4, z), wasm_i8x16_swizzle(wasm_gf8_mul_vec(x4, lo, hi, m0f), sh)));
    }
}

LYNX_NOINLINE void e16_coupled_pair_inv_shift_aos_wasm_simd128(
    const uint8_t* a_src, const uint8_t* b_src,
    const uint8_t* dx_src, const uint8_t* dy_src,
    uint8_t* out_x, uint8_t* out_y, std::size_t bytes) noexcept {
    alignas(16) static constexpr uint8_t kSh[16] = {
        0u, 0x80u, 0u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u,
        0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0u
    };
    const v128_t lo  = wasm_load_lo(kE16Inv06), hi = wasm_load_hi(kE16Inv06);
    const v128_t m0f = wasm_u8x16_splat(0x0Fu), z = wasm_u8x16_splat(0u), sh = wasm_v128_load(kSh);
    const bool has_diag = (dx_src != nullptr && dy_src != nullptr);
    for (std::size_t off = 0u; off + 16u <= bytes; off += 16u) {
        const v128_t a  = wasm_v128_load(a_src + off);
        const v128_t ab = wasm_v128_xor(a, wasm_v128_load(b_src + off));
        const v128_t s  = wasm_v128_xor(wasm_ext_u8<1>(ab, z), wasm_i8x16_swizzle(wasm_gf8_mul_vec(ab, lo, hi, m0f), sh));
        const v128_t as = wasm_v128_xor(a, s);
        const v128_t x  = wasm_v128_xor(wasm_ext_u8<1>(as, z), wasm_i8x16_swizzle(wasm_gf8_mul_vec(as, lo, hi, m0f), sh));
        wasm_v128_store(out_x + off, has_diag ? wasm_v128_xor(wasm_v128_load(dx_src + off), x) : x);
        wasm_v128_store(out_y + off, has_diag ? wasm_xor3(wasm_v128_load(dy_src + off), x, s) : wasm_v128_xor(x, s));
    }
}

LYNX_NOINLINE void e16_mul_z_inv_aos_wasm_simd128(
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    alignas(16) static constexpr uint8_t kSh[16] = {
        0u, 0x80u, 0u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u,
        0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0u
    };
    const v128_t lo  = wasm_load_lo(kE16Inv06), hi = wasm_load_hi(kE16Inv06);
    const v128_t m0f = wasm_u8x16_splat(0x0Fu), z = wasm_u8x16_splat(0u), sh = wasm_v128_load(kSh);
    for (std::size_t off = 0u; off + 16u <= bytes; off += 16u) {
        const v128_t a = wasm_v128_load(src + off);
        wasm_v128_store(
            dst + off,
            wasm_v128_xor(wasm_ext_u8<1>(a, z), wasm_i8x16_swizzle(wasm_gf8_mul_vec(a, lo, hi, m0f), sh)));
    }
}

LYNX_NOINLINE void gf16_lrc_fused_encode_wasm_simd128(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           groups,
    const uint32_t*       sizes,
    const uint8_t* const* data,
    uint8_t* const*       local,
    uint8_t* const*       global,
    std::size_t           bytes,
    uint8_t*              scratch) noexcept {
    std::size_t cols = 0u;
    for (std::size_t g = 0u; g < groups; ++g) cols += sizes[g];
    pack_lrc_gf16_tables(matrix, rows, cols, scratch);
    const v128_t mask = wasm_u8x16_splat(15u);
    for (std::size_t i = 0u; i < bytes; i += 32u) {
        WasmGf16Pair acc[4]{};
        std::size_t c = 0u;
        for (std::size_t g = 0u; g < groups; ++g) {
            WasmGf16Pair parity{};
            const std::size_t end = c + sizes[g];
            for (; c < end; ++c) {
                const uint8_t* const sp = data[c] + i;
                const v128_t raw0 = wasm_v128_load(sp);
                const v128_t raw1 = wasm_v128_load(sp + 16u);
                parity.lo = wasm_v128_xor(parity.lo, raw0);
                parity.hi = wasm_v128_xor(parity.hi, raw1);
                const v128_t x   = wasm_uzp1_u8(raw0, raw1);
                const v128_t y   = wasm_uzp2_u8(raw0, raw1);
                const v128_t xy  = wasm_v128_xor(x, y);
                const v128_t xl  = wasm_v128_and(x, mask),  xh  = wasm_hi_nib(x, mask);
                const v128_t yl  = wasm_v128_and(y, mask),  yh  = wasm_hi_nib(y, mask);
                const v128_t xyl = wasm_v128_and(xy, mask), xyh = wasm_hi_nib(xy, mask);
                for (std::size_t r = 0u; r < rows; ++r) {
                    const uint8_t* const m = scratch + 96u * (c * rows + r);
                    const v128_t p = wasm_gf8_mul_nib(xl,  xh,  wasm_v128_load(m),       wasm_v128_load(m + 16u));
                    const v128_t q = wasm_gf8_mul_nib(yl,  yh,  wasm_v128_load(m + 32u), wasm_v128_load(m + 48u));
                    const v128_t t = wasm_gf8_mul_nib(xyl, xyh, wasm_v128_load(m + 64u), wasm_v128_load(m + 80u));
                    acc[r].lo = wasm_xor3(acc[r].lo, p, q);
                    acc[r].hi = wasm_xor3(acc[r].hi, p, t);
                }
            }
            wasm_v128_store(local[g] + i,       parity.lo);
            wasm_v128_store(local[g] + i + 16u, parity.hi);
        }
        for (std::size_t r = 0u; r < rows; ++r) {
            wasm_gf16_store_interleave(global[r] + i, acc[r].lo, acc[r].hi);
        }
    }
}

LYNX_NOINLINE void gf16_row1_ws_wasm_simd128(
    const uint16_t*       row,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t*              dst,
    std::size_t           bytes,
    uint8_t*              scratch) noexcept {
    for (std::size_t c = 0u; c < cols; ++c) {
        const uint8_t l = static_cast<uint8_t>(row[c]);
        const uint8_t h = static_cast<uint8_t>(row[c] >> 8u);
        uint8_t* m = scratch + 96u * c;
        wasm_v128_store(m,       wasm_load_lo(l));
        wasm_v128_store(m + 16u, wasm_load_hi(l));
        wasm_v128_store(m + 32u, wasm_load_lo(kGf8Tables.x20[h]));
        wasm_v128_store(m + 48u, wasm_load_hi(kGf8Tables.x20[h]));
        wasm_v128_store(m + 64u, wasm_load_lo(static_cast<uint8_t>(l ^ h)));
        wasm_v128_store(m + 80u, wasm_load_hi(static_cast<uint8_t>(l ^ h)));
    }
    const v128_t mask = wasm_u8x16_splat(15u);
    const v128_t zero = wasm_u8x16_splat(0u);
    for (std::size_t i = 0u; i < bytes; i += 128u) {
        v128_t lo0 = zero, hi0 = zero, lo1 = zero, hi1 = zero;
        v128_t lo2 = zero, hi2 = zero, lo3 = zero, hi3 = zero;
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t* m = scratch + 96u * c;
            const auto add = [&](std::size_t off, v128_t& lo, v128_t& hi) noexcept {
                v128_t x, y;
                wasm_gf16_load_deinterleave(inputs[c] + off, x, y);
                const v128_t t = wasm_gf8_mul_vec(x, wasm_v128_load(m),       wasm_v128_load(m + 16u), mask);
                const v128_t u = wasm_gf8_mul_vec(y, wasm_v128_load(m + 32u), wasm_v128_load(m + 48u), mask);
                const v128_t v = wasm_gf8_mul_vec(wasm_v128_xor(x, y), wasm_v128_load(m + 64u), wasm_v128_load(m + 80u), mask);
                lo = wasm_xor3(lo, t, u);
                hi = wasm_xor3(hi, t, v);
            };
            add(i,       lo0, hi0);
            add(i + 32u, lo1, hi1);
            add(i + 64u, lo2, hi2);
            add(i + 96u, lo3, hi3);
        }
        wasm_gf16_store_interleave(dst + i,       lo0, hi0);
        wasm_gf16_store_interleave(dst + i + 32u, lo1, hi1);
        wasm_gf16_store_interleave(dst + i + 64u, lo2, hi2);
        wasm_gf16_store_interleave(dst + i + 96u, lo3, hi3);
    }
}

LYNX_NOINLINE void gf8_lrc_fused_encode_wasm_simd128(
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

    const v128_t mask_0f = wasm_u8x16_splat(0x0Fu);
    const v128_t zero    = wasm_u8x16_splat(0u);
    constexpr std::size_t kChunkCols = 16u;

    for (std::size_t strip_off = 0u; strip_off < bytes; strip_off += kWasmStripBytes) {
        const std::size_t rem = bytes - strip_off;
        const std::size_t len = (rem < kWasmStripBytes) ? rem : kWasmStripBytes;
        bool acc_glob = accumulate_globals;
        std::size_t col = 0u;

        for (std::size_t g = 0u; g < num_groups; ++g) {
            const std::size_t gs = group_sizes[g];
            if (gs == 0u) {
                std::memset(local_out[g] + strip_off, 0, len);
                continue;
            }
            for (std::size_t s = 0u; s < gs; s += kChunkCols) {
                const std::size_t cb = (gs - s < kChunkCols) ? (gs - s) : kChunkCols;
                alignas(16) uint8_t tbl_lo[4][kChunkCols][16];
                alignas(16) uint8_t tbl_hi[4][kChunkCols][16];
                for (std::size_t r = 0u; r < rows; ++r) {
                    for (std::size_t c = 0u; c < cb; ++c) {
                        const uint8_t cf = matrix[r * total_k + col + c];
                        wasm_v128_store(tbl_lo[r][c], wasm_load_lo(cf));
                        wasm_v128_store(tbl_hi[r][c], wasm_load_hi(cf));
                    }
                }

                uint8_t* const loc_dst = local_out[g] + strip_off;
                const bool acc_loc = (s > 0u);
                std::size_t i = 0u;

                for (; i + 32u <= len; i += 32u) {
                    v128_t loc0 = acc_loc ? wasm_v128_load(loc_dst + i)       : zero;
                    v128_t loc1 = acc_loc ? wasm_v128_load(loc_dst + i + 16u) : zero;
                    v128_t g00 = (acc_glob && rows >= 1u) ? wasm_v128_load(global_out[0] + strip_off + i)       : zero;
                    v128_t g01 = (acc_glob && rows >= 1u) ? wasm_v128_load(global_out[0] + strip_off + i + 16u) : zero;
                    v128_t g10 = (acc_glob && rows >= 2u) ? wasm_v128_load(global_out[1] + strip_off + i)       : zero;
                    v128_t g11 = (acc_glob && rows >= 2u) ? wasm_v128_load(global_out[1] + strip_off + i + 16u) : zero;
                    v128_t g20 = (acc_glob && rows >= 3u) ? wasm_v128_load(global_out[2] + strip_off + i)       : zero;
                    v128_t g21 = (acc_glob && rows >= 3u) ? wasm_v128_load(global_out[2] + strip_off + i + 16u) : zero;
                    v128_t g30 = (acc_glob && rows >= 4u) ? wasm_v128_load(global_out[3] + strip_off + i)       : zero;
                    v128_t g31 = (acc_glob && rows >= 4u) ? wasm_v128_load(global_out[3] + strip_off + i + 16u) : zero;

                    for (std::size_t c = 0u; c < cb; ++c) {
                        const uint8_t* const sp = data_in[col + c] + strip_off + i;
                        const v128_t x0  = wasm_v128_load(sp);
                        const v128_t x1  = wasm_v128_load(sp + 16u);
                        loc0 = wasm_v128_xor(loc0, x0);
                        loc1 = wasm_v128_xor(loc1, x1);
                        if (rows > 0u) {
                            const v128_t x0l = wasm_v128_and(x0, mask_0f), x0h = wasm_hi_nib(x0, mask_0f);
                            const v128_t x1l = wasm_v128_and(x1, mask_0f), x1h = wasm_hi_nib(x1, mask_0f);
                            {
                                const v128_t tl = wasm_v128_load(tbl_lo[0][c]), th = wasm_v128_load(tbl_hi[0][c]);
                                g00 = wasm_v128_xor(g00, wasm_gf8_mul_nib(x0l, x0h, tl, th));
                                g01 = wasm_v128_xor(g01, wasm_gf8_mul_nib(x1l, x1h, tl, th));
                            }
                            if (rows >= 2u) {
                                const v128_t tl = wasm_v128_load(tbl_lo[1][c]), th = wasm_v128_load(tbl_hi[1][c]);
                                g10 = wasm_v128_xor(g10, wasm_gf8_mul_nib(x0l, x0h, tl, th));
                                g11 = wasm_v128_xor(g11, wasm_gf8_mul_nib(x1l, x1h, tl, th));
                            }
                            if (rows >= 3u) {
                                const v128_t tl = wasm_v128_load(tbl_lo[2][c]), th = wasm_v128_load(tbl_hi[2][c]);
                                g20 = wasm_v128_xor(g20, wasm_gf8_mul_nib(x0l, x0h, tl, th));
                                g21 = wasm_v128_xor(g21, wasm_gf8_mul_nib(x1l, x1h, tl, th));
                            }
                            if (rows >= 4u) {
                                const v128_t tl = wasm_v128_load(tbl_lo[3][c]), th = wasm_v128_load(tbl_hi[3][c]);
                                g30 = wasm_v128_xor(g30, wasm_gf8_mul_nib(x0l, x0h, tl, th));
                                g31 = wasm_v128_xor(g31, wasm_gf8_mul_nib(x1l, x1h, tl, th));
                            }
                        }
                    }

                    wasm_v128_store(loc_dst + i,       loc0);
                    wasm_v128_store(loc_dst + i + 16u, loc1);
                    if (rows >= 1u) { wasm_v128_store(global_out[0] + strip_off + i, g00); wasm_v128_store(global_out[0] + strip_off + i + 16u, g01); }
                    if (rows >= 2u) { wasm_v128_store(global_out[1] + strip_off + i, g10); wasm_v128_store(global_out[1] + strip_off + i + 16u, g11); }
                    if (rows >= 3u) { wasm_v128_store(global_out[2] + strip_off + i, g20); wasm_v128_store(global_out[2] + strip_off + i + 16u, g21); }
                    if (rows >= 4u) { wasm_v128_store(global_out[3] + strip_off + i, g30); wasm_v128_store(global_out[3] + strip_off + i + 16u, g31); }
                }

                for (; i < len; ++i) {
                    uint8_t lv = acc_loc ? loc_dst[i] : 0u;
                    uint8_t gv[4] = {
                        (acc_glob && rows >= 1u) ? global_out[0][strip_off + i] : uint8_t(0u),
                        (acc_glob && rows >= 2u) ? global_out[1][strip_off + i] : uint8_t(0u),
                        (acc_glob && rows >= 3u) ? global_out[2][strip_off + i] : uint8_t(0u),
                        (acc_glob && rows >= 4u) ? global_out[3][strip_off + i] : uint8_t(0u),
                    };
                    for (std::size_t c = 0u; c < cb; ++c) {
                        const uint8_t x = data_in[col + c][strip_off + i];
                        lv = static_cast<uint8_t>(lv ^ x);
                        for (std::size_t r = 0u; r < rows; ++r) {
                            gv[r] = static_cast<uint8_t>(gv[r] ^ wasm_gf8_scalar_byte(matrix[r * total_k + col + c], x));
                        }
                    }
                    loc_dst[i] = lv;
                    for (std::size_t r = 0u; r < rows; ++r) {
                        global_out[r][strip_off + i] = gv[r];
                    }
                }

                col += cb;
                acc_glob = true;
            }
        }
    }
}

namespace {

LYNX_WASM_FORCEINLINE void wasm_wire16_transpose_in(const uint8_t* src, uint8_t* dst, std::size_t pitch) noexcept {
    v128_t x0  = wasm_v128_load(src + 0u);
    v128_t x1  = wasm_v128_load(src + 16u);
    v128_t x2  = wasm_v128_load(src + 32u);
    v128_t x3  = wasm_v128_load(src + 48u);
    v128_t x4  = wasm_v128_load(src + 64u);
    v128_t x5  = wasm_v128_load(src + 80u);
    v128_t x6  = wasm_v128_load(src + 96u);
    v128_t x7  = wasm_v128_load(src + 112u);
    v128_t x8  = wasm_v128_load(src + 128u);
    v128_t x9  = wasm_v128_load(src + 144u);
    v128_t x10 = wasm_v128_load(src + 160u);
    v128_t x11 = wasm_v128_load(src + 176u);
    v128_t x12 = wasm_v128_load(src + 192u);
    v128_t x13 = wasm_v128_load(src + 208u);
    v128_t x14 = wasm_v128_load(src + 224u);
    v128_t x15 = wasm_v128_load(src + 240u);
    { const v128_t a = x0,  c = x1;  x0  = wasm_zip1_u8(a, c); x1  = wasm_zip2_u8(a, c); }
    { const v128_t a = x2,  c = x3;  x2  = wasm_zip1_u8(a, c); x3  = wasm_zip2_u8(a, c); }
    { const v128_t a = x4,  c = x5;  x4  = wasm_zip1_u8(a, c); x5  = wasm_zip2_u8(a, c); }
    { const v128_t a = x6,  c = x7;  x6  = wasm_zip1_u8(a, c); x7  = wasm_zip2_u8(a, c); }
    { const v128_t a = x8,  c = x9;  x8  = wasm_zip1_u8(a, c); x9  = wasm_zip2_u8(a, c); }
    { const v128_t a = x10, c = x11; x10 = wasm_zip1_u8(a, c); x11 = wasm_zip2_u8(a, c); }
    { const v128_t a = x12, c = x13; x12 = wasm_zip1_u8(a, c); x13 = wasm_zip2_u8(a, c); }
    { const v128_t a = x14, c = x15; x14 = wasm_zip1_u8(a, c); x15 = wasm_zip2_u8(a, c); }
    { const v128_t a = x0,  c = x2;  x0  = wasm_zip1_u16(a, c); x2  = wasm_zip2_u16(a, c); }
    { const v128_t a = x1,  c = x3;  x1  = wasm_zip1_u16(a, c); x3  = wasm_zip2_u16(a, c); }
    { const v128_t a = x4,  c = x6;  x4  = wasm_zip1_u16(a, c); x6  = wasm_zip2_u16(a, c); }
    { const v128_t a = x5,  c = x7;  x5  = wasm_zip1_u16(a, c); x7  = wasm_zip2_u16(a, c); }
    { const v128_t a = x8,  c = x10; x8  = wasm_zip1_u16(a, c); x10 = wasm_zip2_u16(a, c); }
    { const v128_t a = x9,  c = x11; x9  = wasm_zip1_u16(a, c); x11 = wasm_zip2_u16(a, c); }
    { const v128_t a = x12, c = x14; x12 = wasm_zip1_u16(a, c); x14 = wasm_zip2_u16(a, c); }
    { const v128_t a = x13, c = x15; x13 = wasm_zip1_u16(a, c); x15 = wasm_zip2_u16(a, c); }
    { const v128_t a = x0,  c = x4;  x0  = wasm_zip1_u32(a, c); x4  = wasm_zip2_u32(a, c); }
    { const v128_t a = x1,  c = x5;  x1  = wasm_zip1_u32(a, c); x5  = wasm_zip2_u32(a, c); }
    { const v128_t a = x2,  c = x6;  x2  = wasm_zip1_u32(a, c); x6  = wasm_zip2_u32(a, c); }
    { const v128_t a = x3,  c = x7;  x3  = wasm_zip1_u32(a, c); x7  = wasm_zip2_u32(a, c); }
    { const v128_t a = x8,  c = x12; x8  = wasm_zip1_u32(a, c); x12 = wasm_zip2_u32(a, c); }
    { const v128_t a = x9,  c = x13; x9  = wasm_zip1_u32(a, c); x13 = wasm_zip2_u32(a, c); }
    { const v128_t a = x10, c = x14; x10 = wasm_zip1_u32(a, c); x14 = wasm_zip2_u32(a, c); }
    { const v128_t a = x11, c = x15; x11 = wasm_zip1_u32(a, c); x15 = wasm_zip2_u32(a, c); }
    { const v128_t a = x0,  c = x8;  x0  = wasm_zip1_u64(a, c); x8  = wasm_zip2_u64(a, c); }
    { const v128_t a = x1,  c = x9;  x1  = wasm_zip1_u64(a, c); x9  = wasm_zip2_u64(a, c); }
    { const v128_t a = x2,  c = x10; x2  = wasm_zip1_u64(a, c); x10 = wasm_zip2_u64(a, c); }
    { const v128_t a = x3,  c = x11; x3  = wasm_zip1_u64(a, c); x11 = wasm_zip2_u64(a, c); }
    { const v128_t a = x4,  c = x12; x4  = wasm_zip1_u64(a, c); x12 = wasm_zip2_u64(a, c); }
    { const v128_t a = x5,  c = x13; x5  = wasm_zip1_u64(a, c); x13 = wasm_zip2_u64(a, c); }
    { const v128_t a = x6,  c = x14; x6  = wasm_zip1_u64(a, c); x14 = wasm_zip2_u64(a, c); }
    { const v128_t a = x7,  c = x15; x7  = wasm_zip1_u64(a, c); x15 = wasm_zip2_u64(a, c); }
    x0 = wasm_v128_xor(x0, x8);
    x1 = wasm_v128_xor(x1, x9);
    x2 = wasm_v128_xor(x2, x10);
    x3 = wasm_v128_xor(x3, x11);
    x4 = wasm_v128_xor(x4, x12);
    x5 = wasm_v128_xor(x5, x13);
    x6 = wasm_v128_xor(x6, x14);
    x7 = wasm_v128_xor(x7, x15);
    x0  = wasm_v128_xor(x0,  x4);
    x1  = wasm_v128_xor(x1,  x5);
    x2  = wasm_v128_xor(x2,  x6);
    x3  = wasm_v128_xor(x3,  x7);
    x8  = wasm_v128_xor(x8,  x12);
    x9  = wasm_v128_xor(x9,  x13);
    x10 = wasm_v128_xor(x10, x14);
    x11 = wasm_v128_xor(x11, x15);
    x0  = wasm_v128_xor(x0,  x2);
    x1  = wasm_v128_xor(x1,  x3);
    x4  = wasm_v128_xor(x4,  x6);
    x5  = wasm_v128_xor(x5,  x7);
    x8  = wasm_v128_xor(x8,  x10);
    x9  = wasm_v128_xor(x9,  x11);
    x12 = wasm_v128_xor(x12, x14);
    x13 = wasm_v128_xor(x13, x15);
    x0  = wasm_v128_xor(x0,  x1);
    x2  = wasm_v128_xor(x2,  x3);
    x4  = wasm_v128_xor(x4,  x5);
    x6  = wasm_v128_xor(x6,  x7);
    x8  = wasm_v128_xor(x8,  x9);
    x10 = wasm_v128_xor(x10, x11);
    x12 = wasm_v128_xor(x12, x13);
    x14 = wasm_v128_xor(x14, x15);
    wasm_v128_store(dst + 0u  * pitch, x0);
    wasm_v128_store(dst + 1u  * pitch, x8);
    wasm_v128_store(dst + 2u  * pitch, x4);
    wasm_v128_store(dst + 3u  * pitch, x12);
    wasm_v128_store(dst + 4u  * pitch, x2);
    wasm_v128_store(dst + 5u  * pitch, x10);
    wasm_v128_store(dst + 6u  * pitch, x6);
    wasm_v128_store(dst + 7u  * pitch, x14);
    wasm_v128_store(dst + 8u  * pitch, x1);
    wasm_v128_store(dst + 9u  * pitch, x9);
    wasm_v128_store(dst + 10u * pitch, x5);
    wasm_v128_store(dst + 11u * pitch, x13);
    wasm_v128_store(dst + 12u * pitch, x3);
    wasm_v128_store(dst + 13u * pitch, x11);
    wasm_v128_store(dst + 14u * pitch, x7);
    wasm_v128_store(dst + 15u * pitch, x15);
}

LYNX_WASM_FORCEINLINE void wasm_wire16_transpose_out(const uint8_t* src, uint8_t* dst, std::size_t pitch) noexcept {
    v128_t x0  = wasm_v128_load(src + 0u  * pitch);
    v128_t x1  = wasm_v128_load(src + 1u  * pitch);
    v128_t x2  = wasm_v128_load(src + 2u  * pitch);
    v128_t x3  = wasm_v128_load(src + 3u  * pitch);
    v128_t x4  = wasm_v128_load(src + 4u  * pitch);
    v128_t x5  = wasm_v128_load(src + 5u  * pitch);
    v128_t x6  = wasm_v128_load(src + 6u  * pitch);
    v128_t x7  = wasm_v128_load(src + 7u  * pitch);
    v128_t x8  = wasm_v128_load(src + 8u  * pitch);
    v128_t x9  = wasm_v128_load(src + 9u  * pitch);
    v128_t x10 = wasm_v128_load(src + 10u * pitch);
    v128_t x11 = wasm_v128_load(src + 11u * pitch);
    v128_t x12 = wasm_v128_load(src + 12u * pitch);
    v128_t x13 = wasm_v128_load(src + 13u * pitch);
    v128_t x14 = wasm_v128_load(src + 14u * pitch);
    v128_t x15 = wasm_v128_load(src + 15u * pitch);
    x0  = wasm_v128_xor(x0,  x1);
    x2  = wasm_v128_xor(x2,  x3);
    x4  = wasm_v128_xor(x4,  x5);
    x6  = wasm_v128_xor(x6,  x7);
    x8  = wasm_v128_xor(x8,  x9);
    x10 = wasm_v128_xor(x10, x11);
    x12 = wasm_v128_xor(x12, x13);
    x14 = wasm_v128_xor(x14, x15);
    x0  = wasm_v128_xor(x0,  x2);
    x1  = wasm_v128_xor(x1,  x3);
    x4  = wasm_v128_xor(x4,  x6);
    x5  = wasm_v128_xor(x5,  x7);
    x8  = wasm_v128_xor(x8,  x10);
    x9  = wasm_v128_xor(x9,  x11);
    x12 = wasm_v128_xor(x12, x14);
    x13 = wasm_v128_xor(x13, x15);
    x0  = wasm_v128_xor(x0,  x4);
    x1  = wasm_v128_xor(x1,  x5);
    x2  = wasm_v128_xor(x2,  x6);
    x3  = wasm_v128_xor(x3,  x7);
    x8  = wasm_v128_xor(x8,  x12);
    x9  = wasm_v128_xor(x9,  x13);
    x10 = wasm_v128_xor(x10, x14);
    x11 = wasm_v128_xor(x11, x15);
    x0 = wasm_v128_xor(x0, x8);
    x1 = wasm_v128_xor(x1, x9);
    x2 = wasm_v128_xor(x2, x10);
    x3 = wasm_v128_xor(x3, x11);
    x4 = wasm_v128_xor(x4, x12);
    x5 = wasm_v128_xor(x5, x13);
    x6 = wasm_v128_xor(x6, x14);
    x7 = wasm_v128_xor(x7, x15);
    { const v128_t a = x0,  c = x1;  x0  = wasm_zip1_u8(a, c); x1  = wasm_zip2_u8(a, c); }
    { const v128_t a = x2,  c = x3;  x2  = wasm_zip1_u8(a, c); x3  = wasm_zip2_u8(a, c); }
    { const v128_t a = x4,  c = x5;  x4  = wasm_zip1_u8(a, c); x5  = wasm_zip2_u8(a, c); }
    { const v128_t a = x6,  c = x7;  x6  = wasm_zip1_u8(a, c); x7  = wasm_zip2_u8(a, c); }
    { const v128_t a = x8,  c = x9;  x8  = wasm_zip1_u8(a, c); x9  = wasm_zip2_u8(a, c); }
    { const v128_t a = x10, c = x11; x10 = wasm_zip1_u8(a, c); x11 = wasm_zip2_u8(a, c); }
    { const v128_t a = x12, c = x13; x12 = wasm_zip1_u8(a, c); x13 = wasm_zip2_u8(a, c); }
    { const v128_t a = x14, c = x15; x14 = wasm_zip1_u8(a, c); x15 = wasm_zip2_u8(a, c); }
    { const v128_t a = x0,  c = x2;  x0  = wasm_zip1_u16(a, c); x2  = wasm_zip2_u16(a, c); }
    { const v128_t a = x1,  c = x3;  x1  = wasm_zip1_u16(a, c); x3  = wasm_zip2_u16(a, c); }
    { const v128_t a = x4,  c = x6;  x4  = wasm_zip1_u16(a, c); x6  = wasm_zip2_u16(a, c); }
    { const v128_t a = x5,  c = x7;  x5  = wasm_zip1_u16(a, c); x7  = wasm_zip2_u16(a, c); }
    { const v128_t a = x8,  c = x10; x8  = wasm_zip1_u16(a, c); x10 = wasm_zip2_u16(a, c); }
    { const v128_t a = x9,  c = x11; x9  = wasm_zip1_u16(a, c); x11 = wasm_zip2_u16(a, c); }
    { const v128_t a = x12, c = x14; x12 = wasm_zip1_u16(a, c); x14 = wasm_zip2_u16(a, c); }
    { const v128_t a = x13, c = x15; x13 = wasm_zip1_u16(a, c); x15 = wasm_zip2_u16(a, c); }
    { const v128_t a = x0,  c = x4;  x0  = wasm_zip1_u32(a, c); x4  = wasm_zip2_u32(a, c); }
    { const v128_t a = x1,  c = x5;  x1  = wasm_zip1_u32(a, c); x5  = wasm_zip2_u32(a, c); }
    { const v128_t a = x2,  c = x6;  x2  = wasm_zip1_u32(a, c); x6  = wasm_zip2_u32(a, c); }
    { const v128_t a = x3,  c = x7;  x3  = wasm_zip1_u32(a, c); x7  = wasm_zip2_u32(a, c); }
    { const v128_t a = x8,  c = x12; x8  = wasm_zip1_u32(a, c); x12 = wasm_zip2_u32(a, c); }
    { const v128_t a = x9,  c = x13; x9  = wasm_zip1_u32(a, c); x13 = wasm_zip2_u32(a, c); }
    { const v128_t a = x10, c = x14; x10 = wasm_zip1_u32(a, c); x14 = wasm_zip2_u32(a, c); }
    { const v128_t a = x11, c = x15; x11 = wasm_zip1_u32(a, c); x15 = wasm_zip2_u32(a, c); }
    { const v128_t a = x0,  c = x8;  x0  = wasm_zip1_u64(a, c); x8  = wasm_zip2_u64(a, c); }
    { const v128_t a = x1,  c = x9;  x1  = wasm_zip1_u64(a, c); x9  = wasm_zip2_u64(a, c); }
    { const v128_t a = x2,  c = x10; x2  = wasm_zip1_u64(a, c); x10 = wasm_zip2_u64(a, c); }
    { const v128_t a = x3,  c = x11; x3  = wasm_zip1_u64(a, c); x11 = wasm_zip2_u64(a, c); }
    { const v128_t a = x4,  c = x12; x4  = wasm_zip1_u64(a, c); x12 = wasm_zip2_u64(a, c); }
    { const v128_t a = x5,  c = x13; x5  = wasm_zip1_u64(a, c); x13 = wasm_zip2_u64(a, c); }
    { const v128_t a = x6,  c = x14; x6  = wasm_zip1_u64(a, c); x14 = wasm_zip2_u64(a, c); }
    { const v128_t a = x7,  c = x15; x7  = wasm_zip1_u64(a, c); x15 = wasm_zip2_u64(a, c); }
    wasm_v128_store(dst + 0u,   x0);
    wasm_v128_store(dst + 16u,  x8);
    wasm_v128_store(dst + 32u,  x4);
    wasm_v128_store(dst + 48u,  x12);
    wasm_v128_store(dst + 64u,  x2);
    wasm_v128_store(dst + 80u,  x10);
    wasm_v128_store(dst + 96u,  x6);
    wasm_v128_store(dst + 112u, x14);
    wasm_v128_store(dst + 128u, x1);
    wasm_v128_store(dst + 144u, x9);
    wasm_v128_store(dst + 160u, x5);
    wasm_v128_store(dst + 176u, x13);
    wasm_v128_store(dst + 192u, x3);
    wasm_v128_store(dst + 208u, x11);
    wasm_v128_store(dst + 224u, x7);
    wasm_v128_store(dst + 240u, x15);
}

LYNX_NOINLINE void wasm_wire16_transpose_in_tail(
    const uint8_t* cell,
    uint8_t*       wcell,
    std::size_t    pitch,
    std::size_t    rem) noexcept {
    alignas(64) uint8_t pad[256];
    std::memcpy(pad, cell, rem * 16u);
    std::memset(pad + rem * 16u, 0, (16u - rem) * 16u);
    wasm_wire16_transpose_in(pad, wcell, pitch);
}

LYNX_NOINLINE void wasm_wire16_transpose_out_tail(
    const uint8_t* wcell,
    uint8_t*       cell,
    std::size_t    pitch,
    std::size_t    rem) noexcept {
    alignas(64) uint8_t pad[256];
    wasm_wire16_transpose_out(wcell, pad, pitch);
    std::memcpy(cell, pad, rem * 16u);
}

LYNX_NOINLINE void wasm_wire16_step(
    uint32_t       dim,
    const uint8_t* B,
    const uint8_t* x,
    const uint8_t* rhs,
    uint8_t*       out,
    const uint8_t* extra) noexcept {
    const v128_t m0f = wasm_u8x16_splat(0x0Fu);
    auto init_cell = [&](std::size_t cell_idx) noexcept -> v128_t {
        const std::size_t off = cell_idx * 16u;
        v128_t v = (rhs != nullptr) ? wasm_v128_load(rhs + off) : wasm_u8x16_splat(0u);
        if (extra != nullptr) v = wasm_v128_xor(v, wasm_v128_load(extra + off));
        return v;
    };
    #define LYNX_WASM_MULADD_Q(ACC, LO, HI, XL, XH) \
        (ACC) = wasm_v128_xor((ACC), wasm_v128_xor(wasm_i8x16_swizzle((LO), (XL)), wasm_i8x16_swizzle((HI), (XH))))

    for (uint32_t j = 0u; j < dim; j += 4u) {
        const uint32_t c_cnt = (dim - j >= 4u) ? 4u : (dim - j);
        for (uint32_t i = 0u; i < dim; i += 2u) {
            const uint32_t r_cnt = (dim - i >= 2u) ? 2u : 1u;
            const std::size_t r0_base = static_cast<std::size_t>(i) * dim + j;
            const std::size_t r1_base = static_cast<std::size_t>(i + 1u) * dim + j;

            if (r_cnt == 2u && c_cnt == 4u) {
                v128_t y00 = init_cell(r0_base + 0u), y01 = init_cell(r0_base + 1u);
                v128_t y02 = init_cell(r0_base + 2u), y03 = init_cell(r0_base + 3u);
                v128_t y10 = init_cell(r1_base + 0u), y11 = init_cell(r1_base + 1u);
                v128_t y12 = init_cell(r1_base + 2u), y13 = init_cell(r1_base + 3u);

                for (uint32_t k = 0u; k < dim; ++k) {
                    const uint8_t b0 = B[i * dim + k];
                    const uint8_t b1 = B[(i + 1u) * dim + k];
                    if ((b0 | b1) == 0u) continue;
                    const std::size_t x_base = static_cast<std::size_t>(j) * dim + k;
                    const v128_t xv0 = wasm_v128_load(x + (x_base + 0u * dim) * 16u);
                    const v128_t xv1 = wasm_v128_load(x + (x_base + 1u * dim) * 16u);
                    const v128_t xv2 = wasm_v128_load(x + (x_base + 2u * dim) * 16u);
                    const v128_t xv3 = wasm_v128_load(x + (x_base + 3u * dim) * 16u);
                    const v128_t xl0 = wasm_v128_and(xv0, m0f), xh0 = wasm_hi_nib(xv0, m0f);
                    const v128_t xl1 = wasm_v128_and(xv1, m0f), xh1 = wasm_hi_nib(xv1, m0f);
                    const v128_t xl2 = wasm_v128_and(xv2, m0f), xh2 = wasm_hi_nib(xv2, m0f);
                    const v128_t xl3 = wasm_v128_and(xv3, m0f), xh3 = wasm_hi_nib(xv3, m0f);
                    if (b0 != 0u) {
                        const v128_t lo = wasm_load_lo(b0), hi = wasm_load_hi(b0);
                        LYNX_WASM_MULADD_Q(y00, lo, hi, xl0, xh0);
                        LYNX_WASM_MULADD_Q(y01, lo, hi, xl1, xh1);
                        LYNX_WASM_MULADD_Q(y02, lo, hi, xl2, xh2);
                        LYNX_WASM_MULADD_Q(y03, lo, hi, xl3, xh3);
                    }
                    if (b1 != 0u) {
                        const v128_t lo = wasm_load_lo(b1), hi = wasm_load_hi(b1);
                        LYNX_WASM_MULADD_Q(y10, lo, hi, xl0, xh0);
                        LYNX_WASM_MULADD_Q(y11, lo, hi, xl1, xh1);
                        LYNX_WASM_MULADD_Q(y12, lo, hi, xl2, xh2);
                        LYNX_WASM_MULADD_Q(y13, lo, hi, xl3, xh3);
                    }
                }
                wasm_v128_store(out + (r0_base + 0u) * 16u, y00);
                wasm_v128_store(out + (r0_base + 1u) * 16u, y01);
                wasm_v128_store(out + (r0_base + 2u) * 16u, y02);
                wasm_v128_store(out + (r0_base + 3u) * 16u, y03);
                wasm_v128_store(out + (r1_base + 0u) * 16u, y10);
                wasm_v128_store(out + (r1_base + 1u) * 16u, y11);
                wasm_v128_store(out + (r1_base + 2u) * 16u, y12);
                wasm_v128_store(out + (r1_base + 3u) * 16u, y13);
            } else {
                v128_t y00 = init_cell(r0_base + 0u);
                v128_t y01 = (c_cnt > 1u) ? init_cell(r0_base + 1u) : wasm_u8x16_splat(0u);
                v128_t y02 = (c_cnt > 2u) ? init_cell(r0_base + 2u) : wasm_u8x16_splat(0u);
                v128_t y03 = (c_cnt > 3u) ? init_cell(r0_base + 3u) : wasm_u8x16_splat(0u);
                v128_t y10 = (r_cnt > 1u) ? init_cell(r1_base + 0u) : wasm_u8x16_splat(0u);
                v128_t y11 = (r_cnt > 1u && c_cnt > 1u) ? init_cell(r1_base + 1u) : wasm_u8x16_splat(0u);
                v128_t y12 = (r_cnt > 1u && c_cnt > 2u) ? init_cell(r1_base + 2u) : wasm_u8x16_splat(0u);
                v128_t y13 = (r_cnt > 1u && c_cnt > 3u) ? init_cell(r1_base + 3u) : wasm_u8x16_splat(0u);

                for (uint32_t k = 0u; k < dim; ++k) {
                    const uint8_t b0 = B[i * dim + k];
                    const uint8_t b1 = (r_cnt > 1u) ? B[(i + 1u) * dim + k] : 0u;
                    if ((b0 | b1) == 0u) continue;
                    const std::size_t x_base = static_cast<std::size_t>(j) * dim + k;
                    const v128_t xv0 = wasm_v128_load(x + (x_base + 0u * dim) * 16u);
                    const v128_t xv1 = (c_cnt > 1u) ? wasm_v128_load(x + (x_base + 1u * dim) * 16u) : wasm_u8x16_splat(0u);
                    const v128_t xv2 = (c_cnt > 2u) ? wasm_v128_load(x + (x_base + 2u * dim) * 16u) : wasm_u8x16_splat(0u);
                    const v128_t xv3 = (c_cnt > 3u) ? wasm_v128_load(x + (x_base + 3u * dim) * 16u) : wasm_u8x16_splat(0u);
                    const v128_t xl0 = wasm_v128_and(xv0, m0f), xh0 = wasm_hi_nib(xv0, m0f);
                    const v128_t xl1 = wasm_v128_and(xv1, m0f), xh1 = wasm_hi_nib(xv1, m0f);
                    const v128_t xl2 = wasm_v128_and(xv2, m0f), xh2 = wasm_hi_nib(xv2, m0f);
                    const v128_t xl3 = wasm_v128_and(xv3, m0f), xh3 = wasm_hi_nib(xv3, m0f);
                    if (b0 != 0u) {
                        const v128_t lo = wasm_load_lo(b0), hi = wasm_load_hi(b0);
                        LYNX_WASM_MULADD_Q(y00, lo, hi, xl0, xh0);
                        if (c_cnt > 1u) LYNX_WASM_MULADD_Q(y01, lo, hi, xl1, xh1);
                        if (c_cnt > 2u) LYNX_WASM_MULADD_Q(y02, lo, hi, xl2, xh2);
                        if (c_cnt > 3u) LYNX_WASM_MULADD_Q(y03, lo, hi, xl3, xh3);
                    }
                    if (b1 != 0u) {
                        const v128_t lo = wasm_load_lo(b1), hi = wasm_load_hi(b1);
                        LYNX_WASM_MULADD_Q(y10, lo, hi, xl0, xh0);
                        if (c_cnt > 1u) LYNX_WASM_MULADD_Q(y11, lo, hi, xl1, xh1);
                        if (c_cnt > 2u) LYNX_WASM_MULADD_Q(y12, lo, hi, xl2, xh2);
                        if (c_cnt > 3u) LYNX_WASM_MULADD_Q(y13, lo, hi, xl3, xh3);
                    }
                }
                wasm_v128_store(out + (r0_base + 0u) * 16u, y00);
                if (c_cnt > 1u) wasm_v128_store(out + (r0_base + 1u) * 16u, y01);
                if (c_cnt > 2u) wasm_v128_store(out + (r0_base + 2u) * 16u, y02);
                if (c_cnt > 3u) wasm_v128_store(out + (r0_base + 3u) * 16u, y03);
                if (r_cnt > 1u) {
                    wasm_v128_store(out + (r1_base + 0u) * 16u, y10);
                    if (c_cnt > 1u) wasm_v128_store(out + (r1_base + 1u) * 16u, y11);
                    if (c_cnt > 2u) wasm_v128_store(out + (r1_base + 2u) * 16u, y12);
                    if (c_cnt > 3u) wasm_v128_store(out + (r1_base + 3u) * 16u, y13);
                }
            }
        }
    }
    #undef LYNX_WASM_MULADD_Q
}

LYNX_NOINLINE void wasm_wire16_dense(
    uint32_t       dim2,
    const uint8_t* mat,
    const uint8_t* src,
    uint8_t*       out) noexcept {
    const v128_t m0f = wasm_u8x16_splat(0x0Fu);
    uint32_t r = 0u;
    for (; r + 8u <= dim2; r += 8u) {
        v128_t y0 = wasm_u8x16_splat(0u), y1 = wasm_u8x16_splat(0u), y2 = wasm_u8x16_splat(0u), y3 = wasm_u8x16_splat(0u);
        v128_t y4 = wasm_u8x16_splat(0u), y5 = wasm_u8x16_splat(0u), y6 = wasm_u8x16_splat(0u), y7 = wasm_u8x16_splat(0u);
        for (uint32_t c = 0u; c < dim2; ++c) {
            const v128_t xv = wasm_v128_load(src + static_cast<std::size_t>(c) * 16u);
            const v128_t xl = wasm_v128_and(xv, m0f), xh = wasm_hi_nib(xv, m0f);
            const uint8_t m0 = mat[static_cast<std::size_t>(r)      * dim2 + c];
            const uint8_t m1 = mat[static_cast<std::size_t>(r + 1u) * dim2 + c];
            const uint8_t m2 = mat[static_cast<std::size_t>(r + 2u) * dim2 + c];
            const uint8_t m3 = mat[static_cast<std::size_t>(r + 3u) * dim2 + c];
            const uint8_t m4 = mat[static_cast<std::size_t>(r + 4u) * dim2 + c];
            const uint8_t m5 = mat[static_cast<std::size_t>(r + 5u) * dim2 + c];
            const uint8_t m6 = mat[static_cast<std::size_t>(r + 6u) * dim2 + c];
            const uint8_t m7 = mat[static_cast<std::size_t>(r + 7u) * dim2 + c];
            if (m0) y0 = wasm_xor3(y0, wasm_i8x16_swizzle(wasm_load_lo(m0), xl), wasm_i8x16_swizzle(wasm_load_hi(m0), xh));
            if (m1) y1 = wasm_xor3(y1, wasm_i8x16_swizzle(wasm_load_lo(m1), xl), wasm_i8x16_swizzle(wasm_load_hi(m1), xh));
            if (m2) y2 = wasm_xor3(y2, wasm_i8x16_swizzle(wasm_load_lo(m2), xl), wasm_i8x16_swizzle(wasm_load_hi(m2), xh));
            if (m3) y3 = wasm_xor3(y3, wasm_i8x16_swizzle(wasm_load_lo(m3), xl), wasm_i8x16_swizzle(wasm_load_hi(m3), xh));
            if (m4) y4 = wasm_xor3(y4, wasm_i8x16_swizzle(wasm_load_lo(m4), xl), wasm_i8x16_swizzle(wasm_load_hi(m4), xh));
            if (m5) y5 = wasm_xor3(y5, wasm_i8x16_swizzle(wasm_load_lo(m5), xl), wasm_i8x16_swizzle(wasm_load_hi(m5), xh));
            if (m6) y6 = wasm_xor3(y6, wasm_i8x16_swizzle(wasm_load_lo(m6), xl), wasm_i8x16_swizzle(wasm_load_hi(m6), xh));
            if (m7) y7 = wasm_xor3(y7, wasm_i8x16_swizzle(wasm_load_lo(m7), xl), wasm_i8x16_swizzle(wasm_load_hi(m7), xh));
        }
        wasm_v128_store(out + static_cast<std::size_t>(r)      * 16u, y0);
        wasm_v128_store(out + static_cast<std::size_t>(r + 1u) * 16u, y1);
        wasm_v128_store(out + static_cast<std::size_t>(r + 2u) * 16u, y2);
        wasm_v128_store(out + static_cast<std::size_t>(r + 3u) * 16u, y3);
        wasm_v128_store(out + static_cast<std::size_t>(r + 4u) * 16u, y4);
        wasm_v128_store(out + static_cast<std::size_t>(r + 5u) * 16u, y5);
        wasm_v128_store(out + static_cast<std::size_t>(r + 6u) * 16u, y6);
        wasm_v128_store(out + static_cast<std::size_t>(r + 7u) * 16u, y7);
    }
    for (; r < dim2; ++r) {
        v128_t y0 = wasm_u8x16_splat(0u);
        for (uint32_t c = 0u; c < dim2; ++c) {
            const uint8_t m0 = mat[static_cast<std::size_t>(r) * dim2 + c];
            if (!m0) continue;
            const v128_t xv = wasm_v128_load(src + static_cast<std::size_t>(c) * 16u);
            y0 = wasm_v128_xor(y0, wasm_gf8_mul_vec(xv, wasm_load_lo(m0), wasm_load_hi(m0), m0f));
        }
        wasm_v128_store(out + static_cast<std::size_t>(r) * 16u, y0);
    }
}

} // namespace

LYNX_NOINLINE void e16_xor_mul_gamma_pow_aos_wasm_simd128(
    uint32_t       exp_pow,
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    const v128_t lo06 = wasm_load_lo(0x06u), hi06 = wasm_load_hi(0x06u);
    const v128_t lo07 = wasm_load_lo(0x07u), hi07 = wasm_load_hi(0x07u);
    const v128_t m0f  = wasm_u8x16_splat(0x0Fu), z = wasm_u8x16_splat(0u);
    for (std::size_t off = 0u; off + 16u <= bytes; off += 16u) {
        const v128_t x = wasm_v128_load(src + off);
        const v128_t d = wasm_v128_load(dst + off);
        v128_t g;
        if (exp_pow == 2u) {
            const v128_t v = wasm_ext_u8<14>(x, z);
            g = wasm_v128_xor(x, wasm_v128_xor(wasm_ext_u8<14>(z, x),
                wasm_v128_xor(wasm_v128_xor(wasm_ext_u8<13>(z, v), wasm_ext_u8<15>(z, v)),
                              wasm_gf8_mul_vec(v, lo06, hi06, m0f))));
        } else if (exp_pow == 4u) {
            const v128_t v = wasm_ext_u8<12>(x, z);
            g = wasm_v128_xor(x, wasm_v128_xor(wasm_ext_u8<12>(z, x),
                wasm_v128_xor(wasm_v128_xor(wasm_ext_u8<13>(z, v), wasm_ext_u8<15>(z, v)),
                              wasm_gf8_mul_vec(v, lo06, hi06, m0f))));
        } else if (exp_pow == 8u) {
            const v128_t v = wasm_ext_u8<8>(x, z);
            g = wasm_v128_xor(x, wasm_v128_xor(wasm_ext_u8<8>(z, x),
                wasm_v128_xor(wasm_v128_xor(wasm_ext_u8<13>(z, v), wasm_ext_u8<15>(z, v)),
                              wasm_gf8_mul_vec(v, lo06, hi06, m0f))));
        } else {
            const v128_t v31 = wasm_v128_xor(wasm_ext_u8<13>(x, z),   wasm_ext_u8<15>(x, z));
            const v128_t sx  = wasm_v128_xor(wasm_ext_u8<13>(z, x),   wasm_ext_u8<15>(z, x));
            const v128_t sv  = wasm_v128_xor(wasm_ext_u8<13>(z, v31), wasm_ext_u8<15>(z, v31));
            g = wasm_v128_xor(wasm_v128_xor(sx, sv),
                wasm_v128_xor(wasm_gf8_mul_vec(v31, lo06, hi06, m0f),
                              wasm_gf8_mul_vec(x,   lo07, hi07, m0f)));
        }
        wasm_v128_store(dst + off, wasm_v128_xor(d, g));
    }
}

LYNX_NOINLINE void t16_wire_reciprocal_wasm_simd128(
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
    const std::size_t active_bytes = static_cast<std::size_t>(dim2) * 16u;
    const std::size_t pitch = active_bytes + 64u;
    uint8_t* p = work + 16u * pitch;
    uint8_t* last = p + 2u * pitch;

    for (std::size_t st_off = 0u; st_off < n_st; st_off += 16u) {
        const std::size_t rem = (n_st - st_off < 16u) ? (n_st - st_off) : 16u;
        const std::size_t byte_off = st_off * 16u;
        for (uint32_t i = 0u; i < dim; ++i) {
            for (uint32_t j = 0u; j < dim; ++j) {
                const uint8_t* cell = D_aos + (static_cast<std::size_t>(i) * m_stride + j) * tile_bytes + byte_off;
                uint8_t* wcell = work + static_cast<std::size_t>(i * dim + j) * 16u;
                if (rem == 16u) {
                    wasm_wire16_transpose_in(cell, wcell, pitch);
                } else {
                    wasm_wire16_transpose_in_tail(cell, wcell, pitch, rem);
                }
            }
        }
        for (uint32_t h = 1u; h <= 15u; ++h) {
            const uint8_t* x_in = (h == 1u) ? work : (p + ((h - 1u) & 1u) * pitch);
            wasm_wire16_step(dim, B, x_in, work + h * pitch, p + (h & 1u) * pitch, nullptr);
        }
        wasm_wire16_dense(dim2, inv, p + pitch, last);
        wasm_wire16_step(dim, B, last, nullptr, p + pitch, nullptr);
        {
            const v128_t lo07 = wasm_load_lo(0x07u), hi07 = wasm_load_hi(0x07u);
            const v128_t m0f  = wasm_u8x16_splat(0x0Fu);
            for (std::size_t k = 0u; k < active_bytes; k += 16u) {
                const v128_t wk = wasm_v128_load(work + k);
                const v128_t pk = wasm_v128_load(p + pitch + k);
                wasm_v128_store(work + k, wasm_v128_xor(wk, wasm_gf8_mul_vec(pk, lo07, hi07, m0f)));
            }
        }
        for (uint32_t h = 1u; h < 15u; ++h) {
            const uint8_t* ext = (h == 2u || h == 3u) ? (p + pitch) : nullptr;
            wasm_wire16_step(dim, B, work + (h - 1u) * pitch, work + h * pitch, work + h * pitch, ext);
        }
        std::memcpy(work + 15u * pitch, last, active_bytes);
        for (uint32_t i = 0u; i < dim; ++i) {
            for (uint32_t j = 0u; j < dim; ++j) {
                uint8_t* cell = D_aos + (static_cast<std::size_t>(i) * m_stride + j) * tile_bytes + byte_off;
                const uint8_t* wcell = work + static_cast<std::size_t>(i * dim + j) * 16u;
                if (rem == 16u) {
                    wasm_wire16_transpose_out(wcell, cell, pitch);
                } else {
                    wasm_wire16_transpose_out_tail(wcell, cell, pitch, rem);
                }
            }
        }
    }
}

#undef LYNX_WASM_FORCEINLINE

} // namespace lynx_internal

#endif /* __wasm__ && __wasm_simd128__ && LYNX_HAS_WASM_SIMD128_KERNELS */
