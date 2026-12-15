/*
 * kernels_scalar.cpp — Strictly Non-Vectorized Portable Scalar Kernel Leaf.
 * Compiled with -fno-tree-vectorize / -fno-vectorize (-mno-mmx -mno-sse -mno-sse2
 * on x86-64; -mgeneral-regs-only on ARM64) so it emits 0 SIMD instructions,
 * 0 COMDATs, 0 weak funcs, 0 .init_array, and 0 heap allocations.
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "core/lynx_internal.hpp"

#include <cstring>

namespace lynx_internal {

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define LYNX_SCALAR_FORCEINLINE __attribute__((always_inline)) inline
#else
#define LYNX_SCALAR_FORCEINLINE inline
#endif

LYNX_SCALAR_FORCEINLINE uint64_t scalar_load_u64(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    std::memcpy(&v, p, 8u);
    return v;
}

LYNX_SCALAR_FORCEINLINE void scalar_store_u64(uint8_t* p, uint64_t v) noexcept {
    std::memcpy(p, &v, 8u);
}

LYNX_SCALAR_FORCEINLINE uint8_t scalar_gf8_mul_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        kGf8Tables.lo[c][x & 0x0Fu] ^ kGf8Tables.hi[c][x >> 4u]);
}

/* Build full 256-byte GF(2^8) multiplication table on the stack in 32 word ops
 * (endian-independent because every byte of `hv` carries the same `hi[h]`). */
LYNX_SCALAR_FORCEINLINE void scalar_build_gf8_lut256(uint8_t c, uint8_t tbl[256]) noexcept {
    const uint64_t lo0 = scalar_load_u64(&kGf8Tables.lo[c][0]);
    const uint64_t lo1 = scalar_load_u64(&kGf8Tables.lo[c][8]);
    const uint8_t* const hi = kGf8Tables.hi[c];
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (std::size_t h = 0u; h < 16u; ++h) {
        const uint64_t hv = static_cast<uint64_t>(hi[h]) * UINT64_C(0x0101010101010101);
        scalar_store_u64(tbl + h * 16u, lo0 ^ hv);
        scalar_store_u64(tbl + h * 16u + 8u, lo1 ^ hv);
    }
}

/* Apply a 256-byte per-byte LUT across all 8 bytes of a 64-bit word (endian-independent). */
LYNX_SCALAR_FORCEINLINE uint64_t scalar_gf8_apply_u64(uint64_t w, const uint8_t tbl[256]) noexcept {
    const uint64_t b0 = static_cast<uint64_t>(tbl[w & 0xFFu]);
    const uint64_t b1 = static_cast<uint64_t>(tbl[(w >> 8u) & 0xFFu]) << 8u;
    const uint64_t b2 = static_cast<uint64_t>(tbl[(w >> 16u) & 0xFFu]) << 16u;
    const uint64_t b3 = static_cast<uint64_t>(tbl[(w >> 24u) & 0xFFu]) << 24u;
    const uint64_t b4 = static_cast<uint64_t>(tbl[(w >> 32u) & 0xFFu]) << 32u;
    const uint64_t b5 = static_cast<uint64_t>(tbl[(w >> 40u) & 0xFFu]) << 40u;
    const uint64_t b6 = static_cast<uint64_t>(tbl[(w >> 48u) & 0xFFu]) << 48u;
    const uint64_t b7 = static_cast<uint64_t>(tbl[w >> 56u]) << 56u;
    return (b0 | b1) | (b2 | b3) | (b4 | b5) | (b6 | b7);
}

LYNX_SCALAR_FORCEINLINE void scalar_gf16_mul_pair(
    uint8_t k0,
    uint8_t k1b,
    uint8_t k01,
    uint8_t x0,
    uint8_t x1,
    uint8_t& y0,
    uint8_t& y1) noexcept {
    const uint8_t t0 = scalar_gf8_mul_byte(k0, x0);
    const uint8_t t1 = scalar_gf8_mul_byte(k1b, x1);
    const uint8_t t2 = scalar_gf8_mul_byte(k01, static_cast<uint8_t>(x0 ^ x1));
    y0 = static_cast<uint8_t>(t0 ^ t1);
    y1 = static_cast<uint8_t>(t2 ^ t0);
}

LYNX_SCALAR_FORCEINLINE uint16_t scalar_gf16_mul_u16(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((a >> 8u) & 0xFFu);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((b >> 8u) & 0xFFu);
    const uint8_t p0 = scalar_gf8_mul_byte(a0, b0);
    const uint8_t p1 = scalar_gf8_mul_byte(a1, b1);
    const uint8_t pm = scalar_gf8_mul_byte(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    const uint8_t lo = static_cast<uint8_t>(p0 ^ kGf8Tables.x20[p1]);
    const uint8_t hi = static_cast<uint8_t>(pm ^ p0);
    return static_cast<uint16_t>(static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8u));
}

LYNX_SCALAR_FORCEINLINE uint16_t scalar_gf16_x2000(uint16_t a) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((a >> 8u) & 0xFFu);
    const uint8_t lo = kGf8Tables.x20[kGf8Tables.x20[a1]];
    const uint8_t hi = kGf8Tables.x20[static_cast<uint8_t>(a0 ^ a1)];
    return static_cast<uint16_t>(static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8u));
}

LYNX_SCALAR_FORCEINLINE void scalar_gf32_mul_u16pair(
    uint16_t  k0,
    uint16_t  k1x,
    uint16_t  k01,
    uint16_t  x0,
    uint16_t  x1,
    uint16_t& y0,
    uint16_t& y1) noexcept {
    const uint16_t t0 = scalar_gf16_mul_u16(k0, x0);
    const uint16_t t1 = scalar_gf16_mul_u16(k1x, x1);
    const uint16_t t2 = scalar_gf16_mul_u16(k01, static_cast<uint16_t>(x0 ^ x1));
    y0 = static_cast<uint16_t>(t0 ^ t1);
    y1 = static_cast<uint16_t>(t2 ^ t0);
}

inline uint16_t scalar_load_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

inline void scalar_store_u16_le(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

constexpr std::size_t kScalarXorStripBytes = 8192u;
constexpr std::size_t kScalarStripBytes    = 8192u;
constexpr std::size_t kScalarLutThreshold  = 64u;

/* Fused compile-time N-way 64-bit word XOR (2x unrolled, zero dst RMWs when !Acc). */
template <std::size_t N, bool Acc>
LYNX_NOINLINE void scalar_xor_nway_impl(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    std::size_t           src_off,
    std::size_t           len) noexcept {
    const uint8_t* const s0 = srcs[0] + src_off;
    const uint8_t* const s1 = (N > 1u) ? (srcs[1] + src_off) : s0;
    const uint8_t* const s2 = (N > 2u) ? (srcs[2] + src_off) : s0;
    const uint8_t* const s3 = (N > 3u) ? (srcs[3] + src_off) : s0;
    const uint8_t* const s4 = (N > 4u) ? (srcs[4] + src_off) : s0;
    const uint8_t* const s5 = (N > 5u) ? (srcs[5] + src_off) : s0;
    const uint8_t* const s6 = (N > 6u) ? (srcs[6] + src_off) : s0;
    const uint8_t* const s7 = (N > 7u) ? (srcs[7] + src_off) : s0;

    std::size_t i = 0u;
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (; i + 16u <= len; i += 16u) {
        uint64_t a0 = scalar_load_u64(s0 + i);
        uint64_t a1 = scalar_load_u64(s0 + i + 8u);
        if constexpr (N > 1u) {
            a0 ^= scalar_load_u64(s1 + i);
            a1 ^= scalar_load_u64(s1 + i + 8u);
        }
        if constexpr (N > 2u) {
            uint64_t b0 = scalar_load_u64(s2 + i);
            uint64_t b1 = scalar_load_u64(s2 + i + 8u);
            if constexpr (N > 3u) {
                b0 ^= scalar_load_u64(s3 + i);
                b1 ^= scalar_load_u64(s3 + i + 8u);
            }
            a0 ^= b0;
            a1 ^= b1;
        }
        if constexpr (N > 4u) {
            uint64_t c0 = scalar_load_u64(s4 + i);
            uint64_t c1 = scalar_load_u64(s4 + i + 8u);
            if constexpr (N > 5u) {
                c0 ^= scalar_load_u64(s5 + i);
                c1 ^= scalar_load_u64(s5 + i + 8u);
            }
            a0 ^= c0;
            a1 ^= c1;
        }
        if constexpr (N > 6u) {
            uint64_t d0 = scalar_load_u64(s6 + i);
            uint64_t d1 = scalar_load_u64(s6 + i + 8u);
            if constexpr (N > 7u) {
                d0 ^= scalar_load_u64(s7 + i);
                d1 ^= scalar_load_u64(s7 + i + 8u);
            }
            a0 ^= d0;
            a1 ^= d1;
        }
        if constexpr (Acc) {
            a0 ^= scalar_load_u64(dst + i);
            a1 ^= scalar_load_u64(dst + i + 8u);
        }
        scalar_store_u64(dst + i, a0);
        scalar_store_u64(dst + i + 8u, a1);
    }
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (; i + 8u <= len; i += 8u) {
        uint64_t v = scalar_load_u64(s0 + i);
        if constexpr (N > 1u) v ^= scalar_load_u64(s1 + i);
        if constexpr (N > 2u) v ^= scalar_load_u64(s2 + i);
        if constexpr (N > 3u) v ^= scalar_load_u64(s3 + i);
        if constexpr (N > 4u) v ^= scalar_load_u64(s4 + i);
        if constexpr (N > 5u) v ^= scalar_load_u64(s5 + i);
        if constexpr (N > 6u) v ^= scalar_load_u64(s6 + i);
        if constexpr (N > 7u) v ^= scalar_load_u64(s7 + i);
        if constexpr (Acc)    v ^= scalar_load_u64(dst + i);
        scalar_store_u64(dst + i, v);
    }
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (; i < len; ++i) {
        uint8_t v = s0[i];
        if constexpr (N > 1u) v = static_cast<uint8_t>(v ^ s1[i]);
        if constexpr (N > 2u) v = static_cast<uint8_t>(v ^ s2[i]);
        if constexpr (N > 3u) v = static_cast<uint8_t>(v ^ s3[i]);
        if constexpr (N > 4u) v = static_cast<uint8_t>(v ^ s4[i]);
        if constexpr (N > 5u) v = static_cast<uint8_t>(v ^ s5[i]);
        if constexpr (N > 6u) v = static_cast<uint8_t>(v ^ s6[i]);
        if constexpr (N > 7u) v = static_cast<uint8_t>(v ^ s7[i]);
        if constexpr (Acc)    v = static_cast<uint8_t>(v ^ dst[i]);
        dst[i] = v;
    }
}

inline void scalar_xor_chunk(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    std::size_t           src_off,
    std::size_t           cnt,
    std::size_t           len,
    bool                  acc) noexcept {
    switch (cnt) {
        case 2u:
            if (acc) scalar_xor_nway_impl<2u, true>(dst, srcs, src_off, len);
            else     scalar_xor_nway_impl<2u, false>(dst, srcs, src_off, len);
            return;
        case 3u:
            if (acc) scalar_xor_nway_impl<3u, true>(dst, srcs, src_off, len);
            else     scalar_xor_nway_impl<3u, false>(dst, srcs, src_off, len);
            return;
        case 4u:
            if (acc) scalar_xor_nway_impl<4u, true>(dst, srcs, src_off, len);
            else     scalar_xor_nway_impl<4u, false>(dst, srcs, src_off, len);
            return;
        case 5u:
            if (acc) scalar_xor_nway_impl<5u, true>(dst, srcs, src_off, len);
            else     scalar_xor_nway_impl<5u, false>(dst, srcs, src_off, len);
            return;
        case 6u:
            if (acc) scalar_xor_nway_impl<6u, true>(dst, srcs, src_off, len);
            else     scalar_xor_nway_impl<6u, false>(dst, srcs, src_off, len);
            return;
        case 7u:
            if (acc) scalar_xor_nway_impl<7u, true>(dst, srcs, src_off, len);
            else     scalar_xor_nway_impl<7u, false>(dst, srcs, src_off, len);
            return;
        case 8u:
            if (acc) scalar_xor_nway_impl<8u, true>(dst, srcs, src_off, len);
            else     scalar_xor_nway_impl<8u, false>(dst, srcs, src_off, len);
            return;
        default:
            if (cnt == 1u) {
                if (acc) scalar_xor_nway_impl<1u, true>(dst, srcs, src_off, len);
                else if (dst != srcs[0] + src_off) std::memmove(dst, srcs[0] + src_off, len);
            }
            return;
    }
}

/* Fused 256-byte LUT GF(2^8) multi-source chunk (1..4 sources, 8 B/iter). */
template <std::size_t CNT, bool Acc>
LYNX_NOINLINE void scalar_gf8_lincomb_lut_impl(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint8_t         cf[4],
    std::size_t           len) noexcept {
    uint8_t t0[256];
    uint8_t t1[256];
    uint8_t t2[256];
    uint8_t t3[256];
    scalar_build_gf8_lut256(cf[0], t0);
    if constexpr (CNT > 1u) scalar_build_gf8_lut256(cf[1], t1);
    if constexpr (CNT > 2u) scalar_build_gf8_lut256(cf[2], t2);
    if constexpr (CNT > 3u) scalar_build_gf8_lut256(cf[3], t3);

    const uint8_t* const s0 = srcs[0];
    const uint8_t* const s1 = (CNT > 1u) ? srcs[1] : s0;
    const uint8_t* const s2 = (CNT > 2u) ? srcs[2] : s0;
    const uint8_t* const s3 = (CNT > 3u) ? srcs[3] : s0;

    std::size_t i = 0u;
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (; i + 8u <= len; i += 8u) {
        uint64_t acc_w = scalar_gf8_apply_u64(scalar_load_u64(s0 + i), t0);
        if constexpr (CNT > 1u) acc_w ^= scalar_gf8_apply_u64(scalar_load_u64(s1 + i), t1);
        if constexpr (CNT > 2u) acc_w ^= scalar_gf8_apply_u64(scalar_load_u64(s2 + i), t2);
        if constexpr (CNT > 3u) acc_w ^= scalar_gf8_apply_u64(scalar_load_u64(s3 + i), t3);
        if constexpr (Acc)      acc_w ^= scalar_load_u64(dst + i);
        scalar_store_u64(dst + i, acc_w);
    }
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (; i < len; ++i) {
        uint8_t v = t0[s0[i]];
        if constexpr (CNT > 1u) v = static_cast<uint8_t>(v ^ t1[s1[i]]);
        if constexpr (CNT > 2u) v = static_cast<uint8_t>(v ^ t2[s2[i]]);
        if constexpr (CNT > 3u) v = static_cast<uint8_t>(v ^ t3[s3[i]]);
        if constexpr (Acc)      v = static_cast<uint8_t>(v ^ dst[i]);
        dst[i] = v;
    }
}

/* Fused RB-row x 1-col GF(2^8) tile reading src ONCE across RB in {2, 3, 4} rows. */
template <std::size_t RB, bool Acc>
LYNX_NOINLINE void scalar_gf8_tile_rx1_impl(
    uint8_t* const outs[4],
    const uint8_t* src,
    const uint8_t  cm[4],
    std::size_t    len) noexcept {
    uint8_t t0[256];
    uint8_t t1[256];
    uint8_t t2[256];
    uint8_t t3[256];
    scalar_build_gf8_lut256(cm[0], t0);
    if constexpr (RB > 1u) scalar_build_gf8_lut256(cm[1], t1);
    if constexpr (RB > 2u) scalar_build_gf8_lut256(cm[2], t2);
    if constexpr (RB > 3u) scalar_build_gf8_lut256(cm[3], t3);

    uint8_t* const o0 = outs[0];
    uint8_t* const o1 = (RB > 1u) ? outs[1] : o0;
    uint8_t* const o2 = (RB > 2u) ? outs[2] : o0;
    uint8_t* const o3 = (RB > 3u) ? outs[3] : o0;

    std::size_t i = 0u;
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (; i + 8u <= len; i += 8u) {
        const uint64_t x = scalar_load_u64(src + i);
        uint64_t w0 = scalar_gf8_apply_u64(x, t0);
        if constexpr (Acc) w0 ^= scalar_load_u64(o0 + i);
        scalar_store_u64(o0 + i, w0);
        if constexpr (RB > 1u) {
            uint64_t w1 = scalar_gf8_apply_u64(x, t1);
            if constexpr (Acc) w1 ^= scalar_load_u64(o1 + i);
            scalar_store_u64(o1 + i, w1);
        }
        if constexpr (RB > 2u) {
            uint64_t w2 = scalar_gf8_apply_u64(x, t2);
            if constexpr (Acc) w2 ^= scalar_load_u64(o2 + i);
            scalar_store_u64(o2 + i, w2);
        }
        if constexpr (RB > 3u) {
            uint64_t w3 = scalar_gf8_apply_u64(x, t3);
            if constexpr (Acc) w3 ^= scalar_load_u64(o3 + i);
            scalar_store_u64(o3 + i, w3);
        }
    }
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (; i < len; ++i) {
        const uint8_t b = src[i];
        o0[i] = Acc ? static_cast<uint8_t>(o0[i] ^ t0[b]) : t0[b];
        if constexpr (RB > 1u) o1[i] = Acc ? static_cast<uint8_t>(o1[i] ^ t1[b]) : t1[b];
        if constexpr (RB > 2u) o2[i] = Acc ? static_cast<uint8_t>(o2[i] ^ t2[b]) : t2[b];
        if constexpr (RB > 3u) o3[i] = Acc ? static_cast<uint8_t>(o3[i] ^ t3[b]) : t3[b];
    }
}

/* 256-byte Karatsuba LUT GF(2^16) multiply/muladd (3 tables = 768 B, 4 symbols/iter). */
template <bool Acc>
LYNX_NOINLINE void scalar_gf16_lut_impl(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    n) noexcept {
    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
    uint8_t t0[256];
    uint8_t t1b[256];
    uint8_t t01[256];
    scalar_build_gf8_lut256(k0, t0);
    scalar_build_gf8_lut256(k1b, t1b);
    scalar_build_gf8_lut256(k01, t01);

    std::size_t i = 0u;
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (; i + 8u <= n; i += 8u) {
        const uint8_t a0 = src[i + 0u], a1 = src[i + 1u];
        const uint8_t b0 = src[i + 2u], b1 = src[i + 3u];
        const uint8_t c0 = src[i + 4u], c1 = src[i + 5u];
        const uint8_t d0 = src[i + 6u], d1 = src[i + 7u];

        const uint8_t pa0 = t0[a0];
        const uint8_t ya0 = static_cast<uint8_t>(pa0 ^ t1b[a1]);
        const uint8_t ya1 = static_cast<uint8_t>(pa0 ^ t01[static_cast<uint8_t>(a0 ^ a1)]);

        const uint8_t pb0 = t0[b0];
        const uint8_t yb0 = static_cast<uint8_t>(pb0 ^ t1b[b1]);
        const uint8_t yb1 = static_cast<uint8_t>(pb0 ^ t01[static_cast<uint8_t>(b0 ^ b1)]);

        const uint8_t pc0 = t0[c0];
        const uint8_t yc0 = static_cast<uint8_t>(pc0 ^ t1b[c1]);
        const uint8_t yc1 = static_cast<uint8_t>(pc0 ^ t01[static_cast<uint8_t>(c0 ^ c1)]);

        const uint8_t pd0 = t0[d0];
        const uint8_t yd0 = static_cast<uint8_t>(pd0 ^ t1b[d1]);
        const uint8_t yd1 = static_cast<uint8_t>(pd0 ^ t01[static_cast<uint8_t>(d0 ^ d1)]);

        if constexpr (Acc) {
            dst[i + 0u] = static_cast<uint8_t>(dst[i + 0u] ^ ya0);
            dst[i + 1u] = static_cast<uint8_t>(dst[i + 1u] ^ ya1);
            dst[i + 2u] = static_cast<uint8_t>(dst[i + 2u] ^ yb0);
            dst[i + 3u] = static_cast<uint8_t>(dst[i + 3u] ^ yb1);
            dst[i + 4u] = static_cast<uint8_t>(dst[i + 4u] ^ yc0);
            dst[i + 5u] = static_cast<uint8_t>(dst[i + 5u] ^ yc1);
            dst[i + 6u] = static_cast<uint8_t>(dst[i + 6u] ^ yd0);
            dst[i + 7u] = static_cast<uint8_t>(dst[i + 7u] ^ yd1);
        } else {
            dst[i + 0u] = ya0; dst[i + 1u] = ya1;
            dst[i + 2u] = yb0; dst[i + 3u] = yb1;
            dst[i + 4u] = yc0; dst[i + 5u] = yc1;
            dst[i + 6u] = yd0; dst[i + 7u] = yd1;
        }
    }
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (; i < n; i += 2u) {
        const uint8_t x0 = src[i];
        const uint8_t x1 = src[i + 1u];
        const uint8_t p0 = t0[x0];
        const uint8_t y0 = static_cast<uint8_t>(p0 ^ t1b[x1]);
        const uint8_t y1 = static_cast<uint8_t>(p0 ^ t01[static_cast<uint8_t>(x0 ^ x1)]);
        if constexpr (Acc) {
            dst[i]      = static_cast<uint8_t>(dst[i] ^ y0);
            dst[i + 1u] = static_cast<uint8_t>(dst[i + 1u] ^ y1);
        } else {
            dst[i]      = y0;
            dst[i + 1u] = y1;
        }
    }
}

/* 9-table Karatsuba GF(2^32) LUT block (2,304 B on stack -> 9 loads vs 18 nibble lookups + 40 shifts). */
struct ScalarGf32Lut {
    uint8_t a0[256], a1b[256], a01[256]; /* k0  */
    uint8_t b0[256], b1b[256], b01[256]; /* k1x */
    uint8_t c0[256], c1b[256], c01[256]; /* k01 */
};

inline void scalar_build_gf32_lut(uint32_t cf, ScalarGf32Lut& lut) noexcept {
    const uint16_t k0  = static_cast<uint16_t>(cf & 0xFFFFu);
    const uint16_t k1  = static_cast<uint16_t>((cf >> 16u) & 0xFFFFu);
    const uint16_t k1x = scalar_gf16_x2000(k1);
    const uint16_t k01 = static_cast<uint16_t>(k0 ^ k1);

    const uint8_t k0_0  = static_cast<uint8_t>(k0 & 0xFFu);
    const uint8_t k0_1  = static_cast<uint8_t>((k0 >> 8u) & 0xFFu);
    const uint8_t k1x_0 = static_cast<uint8_t>(k1x & 0xFFu);
    const uint8_t k1x_1 = static_cast<uint8_t>((k1x >> 8u) & 0xFFu);
    const uint8_t k01_0 = static_cast<uint8_t>(k01 & 0xFFu);
    const uint8_t k01_1 = static_cast<uint8_t>((k01 >> 8u) & 0xFFu);

    scalar_build_gf8_lut256(k0_0, lut.a0);
    scalar_build_gf8_lut256(kGf8Tables.x20[k0_1], lut.a1b);
    scalar_build_gf8_lut256(static_cast<uint8_t>(k0_0 ^ k0_1), lut.a01);

    scalar_build_gf8_lut256(k1x_0, lut.b0);
    scalar_build_gf8_lut256(kGf8Tables.x20[k1x_1], lut.b1b);
    scalar_build_gf8_lut256(static_cast<uint8_t>(k1x_0 ^ k1x_1), lut.b01);

    scalar_build_gf8_lut256(k01_0, lut.c0);
    scalar_build_gf8_lut256(kGf8Tables.x20[k01_1], lut.c1b);
    scalar_build_gf8_lut256(static_cast<uint8_t>(k01_0 ^ k01_1), lut.c01);
}

inline void scalar_gf32_apply_lut_4bytes(
    const ScalarGf32Lut& lut,
    uint8_t x0, uint8_t x1, uint8_t x2, uint8_t x3,
    uint8_t& y0, uint8_t& y1, uint8_t& y2, uint8_t& y3) noexcept {
    const uint8_t pa = lut.a0[x0];
    const uint8_t t0_0 = static_cast<uint8_t>(pa ^ lut.a1b[x1]);
    const uint8_t t0_1 = static_cast<uint8_t>(pa ^ lut.a01[static_cast<uint8_t>(x0 ^ x1)]);

    const uint8_t pb = lut.b0[x2];
    const uint8_t t1_0 = static_cast<uint8_t>(pb ^ lut.b1b[x3]);
    const uint8_t t1_1 = static_cast<uint8_t>(pb ^ lut.b01[static_cast<uint8_t>(x2 ^ x3)]);

    const uint8_t s0 = static_cast<uint8_t>(x0 ^ x2);
    const uint8_t s1 = static_cast<uint8_t>(x1 ^ x3);
    const uint8_t pc = lut.c0[s0];
    const uint8_t t2_0 = static_cast<uint8_t>(pc ^ lut.c1b[s1]);
    const uint8_t t2_1 = static_cast<uint8_t>(pc ^ lut.c01[static_cast<uint8_t>(s0 ^ s1)]);

    y0 = static_cast<uint8_t>(t0_0 ^ t1_0);
    y1 = static_cast<uint8_t>(t0_1 ^ t1_1);
    y2 = static_cast<uint8_t>(t2_0 ^ t0_0);
    y3 = static_cast<uint8_t>(t2_1 ^ t0_1);
}

} // namespace

LYNX_NOINLINE void xor_scalar(
    uint8_t*       dst,
    const uint8_t* src,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (; i + 32u <= bytes; i += 32u) {
        const uint64_t d0 = scalar_load_u64(dst + i) ^ scalar_load_u64(src + i);
        const uint64_t d1 = scalar_load_u64(dst + i + 8u) ^ scalar_load_u64(src + i + 8u);
        const uint64_t d2 = scalar_load_u64(dst + i + 16u) ^ scalar_load_u64(src + i + 16u);
        const uint64_t d3 = scalar_load_u64(dst + i + 24u) ^ scalar_load_u64(src + i + 24u);
        scalar_store_u64(dst + i, d0);
        scalar_store_u64(dst + i + 8u, d1);
        scalar_store_u64(dst + i + 16u, d2);
        scalar_store_u64(dst + i + 24u, d3);
    }
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (; i + 8u <= bytes; i += 8u) {
        scalar_store_u64(dst + i, scalar_load_u64(dst + i) ^ scalar_load_u64(src + i));
    }
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
    }
}

LYNX_NOINLINE void xor_diff_scalar(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (; i + 32u <= bytes; i += 32u) {
        const uint64_t c0 = scalar_load_u64(a + i) ^ scalar_load_u64(b + i);
        const uint64_t c1 = scalar_load_u64(a + i + 8u) ^ scalar_load_u64(b + i + 8u);
        const uint64_t c2 = scalar_load_u64(a + i + 16u) ^ scalar_load_u64(b + i + 16u);
        const uint64_t c3 = scalar_load_u64(a + i + 24u) ^ scalar_load_u64(b + i + 24u);
        scalar_store_u64(dst + i, c0);
        scalar_store_u64(dst + i + 8u, c1);
        scalar_store_u64(dst + i + 16u, c2);
        scalar_store_u64(dst + i + 24u, c3);
    }
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (; i + 8u <= bytes; i += 8u) {
        scalar_store_u64(dst + i, scalar_load_u64(a + i) ^ scalar_load_u64(b + i));
    }
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
    }
}

LYNX_NOINLINE void gf8_mul_scalar(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    if (coeff == 0u) {
        std::memset(dst, 0, bytes);
        return;
    }
    if (coeff == 1u) {
        if (dst != src) {
            std::memmove(dst, src, bytes);
        }
        return;
    }
    if (bytes >= kScalarLutThreshold) {
        uint8_t tbl[256];
        scalar_build_gf8_lut256(coeff, tbl);
        std::size_t i = 0u;
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
        for (; i + 8u <= bytes; i += 8u) {
            scalar_store_u64(dst + i, scalar_gf8_apply_u64(scalar_load_u64(src + i), tbl));
        }
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
        for (; i < bytes; ++i) {
            dst[i] = tbl[src[i]];
        }
        return;
    }
    const uint8_t* const lo = kGf8Tables.lo[coeff];
    const uint8_t* const hi = kGf8Tables.hi[coeff];
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (std::size_t i = 0u; i < bytes; ++i) {
        const uint8_t v = src[i];
        dst[i] = static_cast<uint8_t>(lo[v & 0x0Fu] ^ hi[v >> 4u]);
    }
}

LYNX_NOINLINE void gf8_muladd_scalar(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    if (bytes == 0u || coeff == 0u) {
        return;
    }
    if (coeff == 1u) {
        xor_scalar(dst, src, bytes);
        return;
    }
    if (bytes >= kScalarLutThreshold) {
        uint8_t tbl[256];
        scalar_build_gf8_lut256(coeff, tbl);
        std::size_t i = 0u;
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
        for (; i + 8u <= bytes; i += 8u) {
            const uint64_t out = scalar_load_u64(dst + i) ^ scalar_gf8_apply_u64(scalar_load_u64(src + i), tbl);
            scalar_store_u64(dst + i, out);
        }
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
        for (; i < bytes; ++i) {
            dst[i] = static_cast<uint8_t>(dst[i] ^ tbl[src[i]]);
        }
        return;
    }
    const uint8_t* const lo = kGf8Tables.lo[coeff];
    const uint8_t* const hi = kGf8Tables.hi[coeff];
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (std::size_t i = 0u; i < bytes; ++i) {
        const uint8_t v = src[i];
        dst[i] = static_cast<uint8_t>(dst[i] ^ lo[v & 0x0Fu] ^ hi[v >> 4u]);
    }
}

LYNX_NOINLINE void gf8_muladd_2way_scalar(
    uint8_t*       dst,
    const uint8_t* src0,
    uint8_t        c0,
    const uint8_t* src1,
    uint8_t        c1,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    if (bytes >= kScalarLutThreshold) {
        uint8_t t0[256];
        uint8_t t1[256];
        scalar_build_gf8_lut256(c0, t0);
        scalar_build_gf8_lut256(c1, t1);
        std::size_t i = 0u;
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
        for (; i + 8u <= bytes; i += 8u) {
            const uint64_t w =
                scalar_load_u64(dst + i) ^
                scalar_gf8_apply_u64(scalar_load_u64(src0 + i), t0) ^
                scalar_gf8_apply_u64(scalar_load_u64(src1 + i), t1);
            scalar_store_u64(dst + i, w);
        }
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
        for (; i < bytes; ++i) {
            dst[i] = static_cast<uint8_t>(dst[i] ^ t0[src0[i]] ^ t1[src1[i]]);
        }
        return;
    }
    const uint8_t* const lo0 = kGf8Tables.lo[c0];
    const uint8_t* const hi0 = kGf8Tables.hi[c0];
    const uint8_t* const lo1 = kGf8Tables.lo[c1];
    const uint8_t* const hi1 = kGf8Tables.hi[c1];
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (std::size_t i = 0u; i < bytes; ++i) {
        const uint8_t v0 = src0[i];
        const uint8_t v1 = src1[i];
        const uint8_t p0 = static_cast<uint8_t>(lo0[v0 & 0x0Fu] ^ hi0[v0 >> 4u]);
        const uint8_t p1 = static_cast<uint8_t>(lo1[v1 & 0x0Fu] ^ hi1[v1 >> 4u]);
        dst[i] = static_cast<uint8_t>(dst[i] ^ p0 ^ p1);
    }
}

LYNX_NOINLINE void gf8_muladd_4way_scalar(
    uint8_t*       dst,
    const uint8_t* src0,
    uint8_t        c0,
    const uint8_t* src1,
    uint8_t        c1,
    const uint8_t* src2,
    uint8_t        c2,
    const uint8_t* src3,
    uint8_t        c3,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    if (bytes >= kScalarLutThreshold) {
        const uint8_t* const srcs[4] = {src0, src1, src2, src3};
        const uint8_t cf[4] = {c0, c1, c2, c3};
        scalar_gf8_lincomb_lut_impl<4u, true>(dst, srcs, cf, bytes);
        return;
    }
    const uint8_t* const lo0 = kGf8Tables.lo[c0];
    const uint8_t* const hi0 = kGf8Tables.hi[c0];
    const uint8_t* const lo1 = kGf8Tables.lo[c1];
    const uint8_t* const hi1 = kGf8Tables.hi[c1];
    const uint8_t* const lo2 = kGf8Tables.lo[c2];
    const uint8_t* const hi2 = kGf8Tables.hi[c2];
    const uint8_t* const lo3 = kGf8Tables.lo[c3];
    const uint8_t* const hi3 = kGf8Tables.hi[c3];
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (std::size_t i = 0u; i < bytes; ++i) {
        const uint8_t v0 = src0[i];
        const uint8_t v1 = src1[i];
        const uint8_t v2 = src2[i];
        const uint8_t v3 = src3[i];
        const uint8_t acc = static_cast<uint8_t>(
            lo0[v0 & 0x0Fu] ^ hi0[v0 >> 4u] ^
            lo1[v1 & 0x0Fu] ^ hi1[v1 >> 4u] ^
            lo2[v2 & 0x0Fu] ^ hi2[v2 >> 4u] ^
            lo3[v3 & 0x0Fu] ^ hi3[v3 >> 4u]);
        dst[i] = static_cast<uint8_t>(dst[i] ^ acc);
    }
}

LYNX_NOINLINE void xor_multi_region_scalar(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    if (bytes == 0u) {
        return;
    }
    if (src_count == 0u) {
        if (!accumulate) {
            std::memset(dst, 0, bytes);
        }
        return;
    }
    if (src_count == 1u) {
        if (accumulate) {
            xor_scalar(dst, srcs[0], bytes);
        } else if (dst != srcs[0]) {
            std::memmove(dst, srcs[0], bytes);
        }
        return;
    }
    if (src_count == 2u && !accumulate) {
        xor_diff_scalar(srcs[0], srcs[1], dst, bytes);
        return;
    }
    if (src_count <= 8u && bytes <= kScalarXorStripBytes) {
        scalar_xor_chunk(dst, srcs, 0u, src_count, bytes, accumulate);
        return;
    }
    std::size_t self_cnt = 0u;
    for (std::size_t k = 0u; k < src_count; ++k) {
        if (srcs[k] == dst) ++self_cnt;
    }
    const bool eff_acc = accumulate ^ ((self_cnt & 1u) != 0u);
    if (self_cnt == src_count) {
        if (!eff_acc) std::memset(dst, 0, bytes);
        return;
    }
    for (std::size_t off = 0u; off < bytes; off += kScalarXorStripBytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kScalarXorStripBytes) ? rem : kScalarXorStripBytes;
        uint8_t* const d = dst + off;
        bool acc = eff_acc;
        std::size_t k = 0u;
        while (k < src_count) {
            if (self_cnt == 0u) {
                const std::size_t cnt = (src_count - k >= 8u) ? 8u : (src_count - k);
                scalar_xor_chunk(d, srcs + k, off, cnt, len, acc);
                acc = true;
                k += cnt;
            } else {
                const uint8_t* batch[8];
                std::size_t cnt = 0u;
                while (k < src_count && cnt < 8u) {
                    if (srcs[k] != dst) batch[cnt++] = srcs[k];
                    ++k;
                }
                if (cnt == 0u) break;
                scalar_xor_chunk(d, batch, off, cnt, len, acc);
                acc = true;
            }
        }
    }
}

LYNX_NOINLINE void gf8_lincomb_scalar(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint8_t*        coeffs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    if (bytes == 0u) {
        return;
    }
    if (src_count == 0u) {
        if (!accumulate) {
            std::memset(dst, 0, bytes);
        }
        return;
    }
    uint8_t c_self = accumulate ? 1u : 0u;
    bool has_self = false;
    std::size_t ones_n = 0u, mul_n = 0u;
    for (std::size_t k = 0u; k < src_count; ++k) {
        const uint8_t c = coeffs[k];
        if (c == 0u) continue;
        if (srcs[k] == dst) { c_self = static_cast<uint8_t>(c_self ^ c); has_self = true; continue; }
        if (c == 1u) ++ones_n;
        else ++mul_n;
    }
    if (has_self) {
        if (c_self > 1u) gf8_mul_scalar(dst, dst, c_self, bytes);
        accumulate = (c_self != 0u);
    }
    if ((ones_n | mul_n) == 0u) {
        if (!accumulate) std::memset(dst, 0, bytes);
        return;
    }
    if (bytes < kScalarLutThreshold) {
        bool initialized = accumulate;
        for (std::size_t k = 0u; k < src_count; ++k) {
            const uint8_t c = coeffs[k];
            if (c == 0u || (has_self && srcs[k] == dst)) continue;
            if (!initialized) {
                gf8_mul_scalar(dst, srcs[k], c, bytes);
                initialized = true;
            } else {
                gf8_muladd_scalar(dst, srcs[k], c, bytes);
            }
        }
        if (!initialized) {
            std::memset(dst, 0, bytes);
        }
        return;
    }

    const std::size_t strip_b = kScalarStripBytes;
    for (std::size_t off = 0u; off < bytes; off += strip_b) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;
        uint8_t* const d = dst + off;
        bool acc = accumulate;

        /* Pass 1: Fuse all coeff == 1 sources via up-to-8-way 64-bit XOR (0 LUT builds!). */
        if (ones_n > 0u) {
            std::size_t k = 0u;
            while (k < src_count) {
                const uint8_t* ones[8];
                std::size_t oc = 0u;
                while (k < src_count && oc < 8u) {
                    if (coeffs[k] == 1u && (!has_self || srcs[k] != dst)) {
                        ones[oc++] = srcs[k];
                    }
                    ++k;
                }
                if (oc > 0u) {
                    scalar_xor_chunk(d, ones, off, oc, len, acc);
                    acc = true;
                }
            }
        }

        /* Pass 2: Fuse remaining coeff > 1 sources in 4-way 256-byte LUT chunks. */
        if (mul_n > 0u) {
            std::size_t k = 0u;
            while (k < src_count) {
                const uint8_t* sp[4];
                uint8_t cf[4];
                std::size_t cnt = 0u;
                while (k < src_count && cnt < 4u) {
                    const uint8_t c = coeffs[k];
                    if (c > 1u && (!has_self || srcs[k] != dst)) {
                        sp[cnt] = srcs[k] + off;
                        cf[cnt] = c;
                        ++cnt;
                    }
                    ++k;
                }
                if (cnt == 0u) break;
                if (cnt == 4u) {
                    if (acc) scalar_gf8_lincomb_lut_impl<4u, true>(d, sp, cf, len);
                    else     scalar_gf8_lincomb_lut_impl<4u, false>(d, sp, cf, len);
                } else if (cnt == 3u) {
                    if (acc) scalar_gf8_lincomb_lut_impl<3u, true>(d, sp, cf, len);
                    else     scalar_gf8_lincomb_lut_impl<3u, false>(d, sp, cf, len);
                } else if (cnt == 2u) {
                    if (acc) scalar_gf8_lincomb_lut_impl<2u, true>(d, sp, cf, len);
                    else     scalar_gf8_lincomb_lut_impl<2u, false>(d, sp, cf, len);
                } else {
                    if (acc) scalar_gf8_lincomb_lut_impl<1u, true>(d, sp, cf, len);
                    else     scalar_gf8_lincomb_lut_impl<1u, false>(d, sp, cf, len);
                }
                acc = true;
            }
        }
        if (!acc) {
            std::memset(d, 0, len);
        }
    }
}

LYNX_NOINLINE void gf8_matvec_scalar(
    const uint8_t*        matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    if (rows == 0u || bytes == 0u) {
        return;
    }
    if (cols == 0u) {
        if (!accumulate) {
            for (std::size_t r = 0u; r < rows; ++r) {
                std::memset(outputs[r], 0, bytes);
            }
        }
        return;
    }
    if (rows == 1u) {
        gf8_lincomb_scalar(outputs[0], inputs, matrix, cols, bytes, accumulate);
        return;
    }
    if (bytes < kScalarLutThreshold) {
        for (std::size_t r = 0u; r < rows; ++r) {
            gf8_lincomb_scalar(outputs[r], inputs, matrix + r * cols, cols, bytes, accumulate);
        }
        return;
    }

    for (std::size_t off = 0u; off < bytes; off += kScalarStripBytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kScalarStripBytes) ? rem : kScalarStripBytes;
        std::size_t r = 0u;
        while (r < rows) {
            const std::size_t rb = (rows - r >= 4u) ? 4u : (rows - r);
            if (rb == 1u) {
                const uint8_t* const row0 = matrix + r * cols;
                uint8_t* const d = outputs[r] + off;
                bool acc = accumulate;
                std::size_t c = 0u;
                while (c < cols) {
                    const uint8_t* ones[8];
                    std::size_t oc = 0u;
                    while (c < cols && oc < 8u) {
                        if (row0[c] == 1u) ones[oc++] = inputs[c];
                        ++c;
                    }
                    if (oc > 0u) {
                        scalar_xor_chunk(d, ones, off, oc, len, acc);
                        acc = true;
                    }
                }
                c = 0u;
                while (c < cols) {
                    const uint8_t* sp[4];
                    uint8_t cf[4];
                    std::size_t cnt = 0u;
                    while (c < cols && cnt < 4u) {
                        if (row0[c] > 1u) {
                            sp[cnt] = inputs[c] + off;
                            cf[cnt] = row0[c];
                            ++cnt;
                        }
                        ++c;
                    }
                    if (cnt == 0u) break;
                    if (cnt == 4u) {
                        if (acc) scalar_gf8_lincomb_lut_impl<4u, true>(d, sp, cf, len);
                        else     scalar_gf8_lincomb_lut_impl<4u, false>(d, sp, cf, len);
                    } else if (cnt == 3u) {
                        if (acc) scalar_gf8_lincomb_lut_impl<3u, true>(d, sp, cf, len);
                        else     scalar_gf8_lincomb_lut_impl<3u, false>(d, sp, cf, len);
                    } else if (cnt == 2u) {
                        if (acc) scalar_gf8_lincomb_lut_impl<2u, true>(d, sp, cf, len);
                        else     scalar_gf8_lincomb_lut_impl<2u, false>(d, sp, cf, len);
                    } else {
                        if (acc) scalar_gf8_lincomb_lut_impl<1u, true>(d, sp, cf, len);
                        else     scalar_gf8_lincomb_lut_impl<1u, false>(d, sp, cf, len);
                    }
                    acc = true;
                }
                if (!acc) std::memset(d, 0, len);
                r += 1u;
                continue;
            }

            uint8_t* outs[4];
            for (std::size_t j = 0u; j < rb; ++j) {
                outs[j] = outputs[r + j] + off;
            }
            bool row_init[4] = {accumulate, accumulate, accumulate, accumulate};
            for (std::size_t c = 0u; c < cols; ++c) {
                uint8_t cm[4] = {0u, 0u, 0u, 0u};
                uint8_t any = 0u;
                bool all_gt1 = true;
                bool all_same_init = true;
                for (std::size_t j = 0u; j < rb; ++j) {
                    cm[j] = matrix[(r + j) * cols + c];
                    any = static_cast<uint8_t>(any | cm[j]);
                    if (cm[j] <= 1u) all_gt1 = false;
                    if (row_init[j] != row_init[0]) all_same_init = false;
                }
                if (any == 0u) continue;
                const uint8_t* const inp = inputs[c] + off;
                if (all_gt1 && all_same_init) {
                    const bool acc = row_init[0];
                    if (rb == 4u) {
                        if (acc) scalar_gf8_tile_rx1_impl<4u, true>(outs, inp, cm, len);
                        else     scalar_gf8_tile_rx1_impl<4u, false>(outs, inp, cm, len);
                    } else if (rb == 3u) {
                        if (acc) scalar_gf8_tile_rx1_impl<3u, true>(outs, inp, cm, len);
                        else     scalar_gf8_tile_rx1_impl<3u, false>(outs, inp, cm, len);
                    } else {
                        if (acc) scalar_gf8_tile_rx1_impl<2u, true>(outs, inp, cm, len);
                        else     scalar_gf8_tile_rx1_impl<2u, false>(outs, inp, cm, len);
                    }
                    for (std::size_t j = 0u; j < rb; ++j) row_init[j] = true;
                } else {
                    for (std::size_t j = 0u; j < rb; ++j) {
                        if (cm[j] == 0u) continue;
                        if (!row_init[j]) {
                            gf8_mul_scalar(outs[j], inp, cm[j], len);
                            row_init[j] = true;
                        } else {
                            gf8_muladd_scalar(outs[j], inp, cm[j], len);
                        }
                    }
                }
            }
            for (std::size_t j = 0u; j < rb; ++j) {
                if (!row_init[j]) std::memset(outs[j], 0, len);
            }
            r += rb;
        }
    }
}

LYNX_NOINLINE void gf16_mul_scalar(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u) {
        return;
    }
    if (coeff == 0u) {
        std::memset(dst, 0, n);
        return;
    }
    if (coeff == 1u) {
        if (dst != src) {
            std::memmove(dst, src, n);
        }
        return;
    }
    if ((coeff >> 8u) == 0u) {
        gf8_mul_scalar(dst, src, static_cast<uint8_t>(coeff & 0xFFu), n);
        return;
    }
    if (n >= kScalarLutThreshold) {
        scalar_gf16_lut_impl<false>(dst, src, coeff, n);
        return;
    }
    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (std::size_t i = 0u; i < n; i += 2u) {
        const uint8_t x0 = src[i];
        const uint8_t x1 = src[i + 1u];
        uint8_t y0 = 0u;
        uint8_t y1 = 0u;
        scalar_gf16_mul_pair(k0, k1b, k01, x0, x1, y0, y1);
        dst[i]      = y0;
        dst[i + 1u] = y1;
    }
}

LYNX_NOINLINE void gf16_muladd_scalar(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u || coeff == 0u) {
        return;
    }
    if (coeff == 1u) {
        xor_scalar(dst, src, n);
        return;
    }
    if ((coeff >> 8u) == 0u) {
        gf8_muladd_scalar(dst, src, static_cast<uint8_t>(coeff & 0xFFu), n);
        return;
    }
    if (n >= kScalarLutThreshold) {
        scalar_gf16_lut_impl<true>(dst, src, coeff, n);
        return;
    }
    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (std::size_t i = 0u; i < n; i += 2u) {
        const uint8_t x0 = src[i];
        const uint8_t x1 = src[i + 1u];
        uint8_t y0 = 0u;
        uint8_t y1 = 0u;
        scalar_gf16_mul_pair(k0, k1b, k01, x0, x1, y0, y1);
        dst[i]      = static_cast<uint8_t>(dst[i] ^ y0);
        dst[i + 1u] = static_cast<uint8_t>(dst[i + 1u] ^ y1);
    }
}

LYNX_NOINLINE void gf16_lincomb_scalar(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint16_t*       coeffs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u) {
        return;
    }
    if (src_count == 0u) {
        if (!accumulate) std::memset(dst, 0, n);
        return;
    }
    for (std::size_t off = 0u; off < n; off += kScalarStripBytes) {
        const std::size_t rem = n - off;
        const std::size_t len = (rem < kScalarStripBytes) ? rem : kScalarStripBytes;
        uint8_t* const d = dst + off;
        bool initialized = accumulate;

        /* Pass 1: Fuse all coeff == 1 sources via multi-way 64-bit XOR. */
        std::size_t k = 0u;
        while (k < src_count) {
            const uint8_t* ones[8];
            std::size_t oc = 0u;
            while (k < src_count && oc < 8u) {
                if (coeffs[k] == 1u) ones[oc++] = srcs[k];
                ++k;
            }
            if (oc > 0u) {
                scalar_xor_chunk(d, ones, off, oc, len, initialized);
                initialized = true;
            }
        }

        /* Pass 2: Remaining GF(2^8) (1 < c < 256) and general GF(2^16) sources. */
        for (k = 0u; k < src_count; ++k) {
            const uint16_t c = coeffs[k];
            if (c <= 1u) continue;
            if (!initialized) {
                gf16_mul_scalar(d, srcs[k] + off, c, len);
                initialized = true;
            } else {
                gf16_muladd_scalar(d, srcs[k] + off, c, len);
            }
        }
        if (!initialized) {
            std::memset(d, 0, len);
        }
    }
}

LYNX_NOINLINE void gf16_matvec_scalar(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (rows == 0u || n == 0u) {
        return;
    }
    if (cols == 0u) {
        if (!accumulate) {
            for (std::size_t r = 0u; r < rows; ++r) {
                std::memset(outputs[r], 0, n);
            }
        }
        return;
    }
    if (rows == 1u) {
        gf16_lincomb_scalar(outputs[0], inputs, matrix, cols, n, accumulate);
        return;
    }

    for (std::size_t off = 0u; off < n; off += kScalarStripBytes) {
        const std::size_t rem = n - off;
        const std::size_t len = (rem < kScalarStripBytes) ? rem : kScalarStripBytes;
        for (std::size_t r = 0u; r < rows; ++r) {
            uint8_t* const dst = outputs[r] + off;
            const uint16_t* const row = matrix + r * cols;
            bool initialized = accumulate;
            std::size_t c = 0u;
            while (c < cols) {
                const uint8_t* ones[8];
                std::size_t oc = 0u;
                while (c < cols && oc < 8u) {
                    if (row[c] == 1u) ones[oc++] = inputs[c];
                    ++c;
                }
                if (oc > 0u) {
                    scalar_xor_chunk(dst, ones, off, oc, len, initialized);
                    initialized = true;
                }
            }
            for (c = 0u; c < cols; ++c) {
                const uint16_t coeff = row[c];
                if (coeff <= 1u) continue;
                if (!initialized) {
                    gf16_mul_scalar(dst, inputs[c] + off, coeff, len);
                    initialized = true;
                } else {
                    gf16_muladd_scalar(dst, inputs[c] + off, coeff, len);
                }
            }
            if (!initialized) {
                std::memset(dst, 0, len);
            }
        }
    }
}

LYNX_NOINLINE void gf32_lincomb_scalar(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint32_t*       coeffs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    const std::size_t n = bytes & ~std::size_t(3u);
    if (n == 0u) {
        return;
    }
    if (src_count == 0u) {
        if (!accumulate) std::memset(dst, 0, n);
        return;
    }
    for (std::size_t off = 0u; off < n; off += kScalarStripBytes) {
        const std::size_t rem = n - off;
        const std::size_t len = (rem < kScalarStripBytes) ? rem : kScalarStripBytes;
        uint8_t* const d = dst + off;
        bool initialized = accumulate;
        for (std::size_t k = 0u; k < src_count; ++k) {
            const uint32_t cf = coeffs[k];
            if (cf == 0u) {
                continue;
            }
            const uint8_t* const s = srcs[k] + off;
            if (cf == 1u) {
                if (!initialized) {
                    if (d != s) {
                        std::memmove(d, s, len);
                    }
                    initialized = true;
                } else {
                    xor_scalar(d, s, len);
                }
                continue;
            }
            if ((cf >> 8u) == 0u) {
                const uint8_t c8 = static_cast<uint8_t>(cf & 0xFFu);
                if (!initialized) {
                    gf8_mul_scalar(d, s, c8, len);
                    initialized = true;
                } else {
                    gf8_muladd_scalar(d, s, c8, len);
                }
                continue;
            }
            if ((cf >> 16u) == 0u) {
                const uint16_t c16 = static_cast<uint16_t>(cf & 0xFFFFu);
                if (!initialized) {
                    gf16_mul_scalar(d, s, c16, len);
                    initialized = true;
                } else {
                    gf16_muladd_scalar(d, s, c16, len);
                }
                continue;
            }
            if (len >= kScalarLutThreshold) {
                ScalarGf32Lut lut;
                scalar_build_gf32_lut(cf, lut);
                if (!initialized) {
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
                    for (std::size_t i = 0u; i < len; i += 4u) {
                        uint8_t y0 = 0u, y1 = 0u, y2 = 0u, y3 = 0u;
                        scalar_gf32_apply_lut_4bytes(lut, s[i], s[i + 1u], s[i + 2u], s[i + 3u], y0, y1, y2, y3);
                        d[i] = y0; d[i + 1u] = y1; d[i + 2u] = y2; d[i + 3u] = y3;
                    }
                    initialized = true;
                } else {
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
                    for (std::size_t i = 0u; i < len; i += 4u) {
                        uint8_t y0 = 0u, y1 = 0u, y2 = 0u, y3 = 0u;
                        scalar_gf32_apply_lut_4bytes(lut, s[i], s[i + 1u], s[i + 2u], s[i + 3u], y0, y1, y2, y3);
                        d[i]      = static_cast<uint8_t>(d[i] ^ y0);
                        d[i + 1u] = static_cast<uint8_t>(d[i + 1u] ^ y1);
                        d[i + 2u] = static_cast<uint8_t>(d[i + 2u] ^ y2);
                        d[i + 3u] = static_cast<uint8_t>(d[i + 3u] ^ y3);
                    }
                }
                continue;
            }
            const uint16_t k0  = static_cast<uint16_t>(cf & 0xFFFFu);
            const uint16_t k1  = static_cast<uint16_t>((cf >> 16u) & 0xFFFFu);
            const uint16_t k1x = scalar_gf16_x2000(k1);
            const uint16_t k01 = static_cast<uint16_t>(k0 ^ k1);
            if (!initialized) {
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
                for (std::size_t i = 0u; i < len; i += 4u) {
                    const uint16_t x0 = scalar_load_u16_le(s + i);
                    const uint16_t x1 = scalar_load_u16_le(s + i + 2u);
                    uint16_t y0 = 0u;
                    uint16_t y1 = 0u;
                    scalar_gf32_mul_u16pair(k0, k1x, k01, x0, x1, y0, y1);
                    scalar_store_u16_le(d + i, y0);
                    scalar_store_u16_le(d + i + 2u, y1);
                }
                initialized = true;
            } else {
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
                for (std::size_t i = 0u; i < len; i += 4u) {
                    const uint16_t x0 = scalar_load_u16_le(s + i);
                    const uint16_t x1 = scalar_load_u16_le(s + i + 2u);
                    uint16_t y0 = 0u;
                    uint16_t y1 = 0u;
                    scalar_gf32_mul_u16pair(k0, k1x, k01, x0, x1, y0, y1);
                    scalar_store_u16_le(d + i, static_cast<uint16_t>(scalar_load_u16_le(d + i) ^ y0));
                    scalar_store_u16_le(d + i + 2u, static_cast<uint16_t>(scalar_load_u16_le(d + i + 2u) ^ y1));
                }
            }
        }
        if (!initialized) {
            std::memset(d, 0, len);
        }
    }
}

LYNX_NOINLINE void gf8_mul_add_batch_scalar(
    const uint8_t*        matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    gf8_matvec_scalar(matrix, rows, cols, inputs, outputs, bytes, accumulate);
}

LYNX_NOINLINE void gf16_mul_add_batch_scalar(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    gf16_matvec_scalar(matrix, rows, cols, inputs, outputs, bytes, accumulate);
}

LYNX_NOINLINE void gf32_mul_add_batch_scalar(
    const uint32_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    const std::size_t n = bytes & ~std::size_t(3u);
    if (rows == 0u || n == 0u) {
        return;
    }
    if (cols == 0u) {
        if (!accumulate) {
            for (std::size_t r = 0u; r < rows; ++r) {
                std::memset(outputs[r], 0, n);
            }
        }
        return;
    }
    if (rows == 1u) {
        gf32_lincomb_scalar(outputs[0], inputs, matrix, cols, n, accumulate);
        return;
    }
    for (std::size_t r = 0u; r < rows; ++r) {
        gf32_lincomb_scalar(outputs[r], inputs, matrix + r * cols, cols, n, accumulate);
    }
}

LYNX_NOINLINE void gf32_split_matvec_scalar(
    const uint32_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           plane_bytes,
    std::size_t           num_blocks,
    bool                  accumulate) noexcept {
    const std::size_t half_n = plane_bytes & ~std::size_t(1u);
    if (rows == 0u || num_blocks == 0u || half_n == 0u) {
        return;
    }
    if (cols == 0u) {
        if (!accumulate) {
            const std::size_t block_stride = plane_bytes * 2u;
            for (std::size_t blk = 0u; blk < num_blocks; ++blk) {
                const std::size_t base_off = blk * block_stride;
                for (std::size_t r = 0u; r < rows; ++r) {
                    std::memset(outputs[r] + base_off, 0, half_n);
                    std::memset(outputs[r] + base_off + plane_bytes, 0, half_n);
                }
            }
        }
        return;
    }
    const std::size_t block_stride = plane_bytes * 2u;
    const bool use_lut = (half_n * num_blocks >= kScalarLutThreshold);
    for (std::size_t r = 0u; r < rows; ++r) {
        const uint32_t* const row = matrix + r * cols;
        bool initialized = accumulate;
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint32_t cf = row[c];
            if (cf == 0u) {
                continue;
            }
            if (cf == 1u) {
                for (std::size_t blk = 0u; blk < num_blocks; ++blk) {
                    const std::size_t base_off = blk * block_stride;
                    uint8_t* const d0 = outputs[r] + base_off;
                    uint8_t* const d1 = d0 + plane_bytes;
                    const uint8_t* const s0 = inputs[c] + base_off;
                    const uint8_t* const s1 = s0 + plane_bytes;
                    if (!initialized) {
                        if (d0 != s0) std::memmove(d0, s0, half_n);
                        if (d1 != s1) std::memmove(d1, s1, half_n);
                    } else {
                        xor_scalar(d0, s0, half_n);
                        xor_scalar(d1, s1, half_n);
                    }
                }
                initialized = true;
                continue;
            }
            if ((cf >> 8u) == 0u) {
                const uint8_t c8 = static_cast<uint8_t>(cf & 0xFFu);
                for (std::size_t blk = 0u; blk < num_blocks; ++blk) {
                    const std::size_t base_off = blk * block_stride;
                    uint8_t* const d0 = outputs[r] + base_off;
                    uint8_t* const d1 = d0 + plane_bytes;
                    const uint8_t* const s0 = inputs[c] + base_off;
                    const uint8_t* const s1 = s0 + plane_bytes;
                    if (!initialized) {
                        gf8_mul_scalar(d0, s0, c8, half_n);
                        gf8_mul_scalar(d1, s1, c8, half_n);
                    } else {
                        gf8_muladd_scalar(d0, s0, c8, half_n);
                        gf8_muladd_scalar(d1, s1, c8, half_n);
                    }
                }
                initialized = true;
                continue;
            }
            if ((cf >> 16u) == 0u) {
                const uint16_t c16 = static_cast<uint16_t>(cf & 0xFFFFu);
                for (std::size_t blk = 0u; blk < num_blocks; ++blk) {
                    const std::size_t base_off = blk * block_stride;
                    uint8_t* const d0 = outputs[r] + base_off;
                    uint8_t* const d1 = d0 + plane_bytes;
                    const uint8_t* const s0 = inputs[c] + base_off;
                    const uint8_t* const s1 = s0 + plane_bytes;
                    if (!initialized) {
                        gf16_mul_scalar(d0, s0, c16, half_n);
                        gf16_mul_scalar(d1, s1, c16, half_n);
                    } else {
                        gf16_muladd_scalar(d0, s0, c16, half_n);
                        gf16_muladd_scalar(d1, s1, c16, half_n);
                    }
                }
                initialized = true;
                continue;
            }
            if (use_lut) {
                ScalarGf32Lut lut;
                scalar_build_gf32_lut(cf, lut);
                for (std::size_t blk = 0u; blk < num_blocks; ++blk) {
                    const std::size_t base_off = blk * block_stride;
                    uint8_t* const d0 = outputs[r] + base_off;
                    uint8_t* const d1 = d0 + plane_bytes;
                    const uint8_t* const s0 = inputs[c] + base_off;
                    const uint8_t* const s1 = s0 + plane_bytes;
                    if (!initialized) {
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
                        for (std::size_t i = 0u; i < half_n; i += 2u) {
                            uint8_t y0 = 0u, y1 = 0u, y2 = 0u, y3 = 0u;
                            scalar_gf32_apply_lut_4bytes(lut, s0[i], s0[i + 1u], s1[i], s1[i + 1u], y0, y1, y2, y3);
                            d0[i] = y0; d0[i + 1u] = y1;
                            d1[i] = y2; d1[i + 1u] = y3;
                        }
                    } else {
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
                        for (std::size_t i = 0u; i < half_n; i += 2u) {
                            uint8_t y0 = 0u, y1 = 0u, y2 = 0u, y3 = 0u;
                            scalar_gf32_apply_lut_4bytes(lut, s0[i], s0[i + 1u], s1[i], s1[i + 1u], y0, y1, y2, y3);
                            d0[i]      = static_cast<uint8_t>(d0[i] ^ y0);
                            d0[i + 1u] = static_cast<uint8_t>(d0[i + 1u] ^ y1);
                            d1[i]      = static_cast<uint8_t>(d1[i] ^ y2);
                            d1[i + 1u] = static_cast<uint8_t>(d1[i + 1u] ^ y3);
                        }
                    }
                }
                initialized = true;
                continue;
            }
            const uint16_t k0  = static_cast<uint16_t>(cf & 0xFFFFu);
            const uint16_t k1  = static_cast<uint16_t>((cf >> 16u) & 0xFFFFu);
            const uint16_t k1x = scalar_gf16_x2000(k1);
            const uint16_t k01 = static_cast<uint16_t>(k0 ^ k1);
            for (std::size_t blk = 0u; blk < num_blocks; ++blk) {
                const std::size_t base_off = blk * block_stride;
                uint8_t* const d0 = outputs[r] + base_off;
                uint8_t* const d1 = d0 + plane_bytes;
                const uint8_t* const s0 = inputs[c] + base_off;
                const uint8_t* const s1 = s0 + plane_bytes;
                if (!initialized) {
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
                    for (std::size_t i = 0u; i < half_n; i += 2u) {
                        const uint16_t x0 = scalar_load_u16_le(s0 + i);
                        const uint16_t x1 = scalar_load_u16_le(s1 + i);
                        uint16_t y0 = 0u;
                        uint16_t y1 = 0u;
                        scalar_gf32_mul_u16pair(k0, k1x, k01, x0, x1, y0, y1);
                        scalar_store_u16_le(d0 + i, y0);
                        scalar_store_u16_le(d1 + i, y1);
                    }
                } else {
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
                    for (std::size_t i = 0u; i < half_n; i += 2u) {
                        const uint16_t x0 = scalar_load_u16_le(s0 + i);
                        const uint16_t x1 = scalar_load_u16_le(s1 + i);
                        uint16_t y0 = 0u;
                        uint16_t y1 = 0u;
                        scalar_gf32_mul_u16pair(k0, k1x, k01, x0, x1, y0, y1);
                        scalar_store_u16_le(d0 + i, static_cast<uint16_t>(scalar_load_u16_le(d0 + i) ^ y0));
                        scalar_store_u16_le(d1 + i, static_cast<uint16_t>(scalar_load_u16_le(d1 + i) ^ y1));
                    }
                }
            }
            initialized = true;
        }
        if (!initialized) {
            for (std::size_t blk = 0u; blk < num_blocks; ++blk) {
                const std::size_t base_off = blk * block_stride;
                std::memset(outputs[r] + base_off, 0, half_n);
                std::memset(outputs[r] + base_off + plane_bytes, 0, half_n);
            }
        }
    }
}

LYNX_NOINLINE void aos16_to_soa16_scalar(
    const uint8_t*  src,
    uint8_t* const* dst_lanes,
    std::size_t     n_stripes) noexcept {
    if (n_stripes == 0u) {
        return;
    }
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (std::size_t s = 0u; s < n_stripes; ++s) {
        const uint8_t* const p = src + s * 16u;
        for (std::size_t lane = 0u; lane < 16u; ++lane) {
            dst_lanes[lane][s] = p[lane];
        }
    }
}

LYNX_NOINLINE void soa16_to_aos16_scalar(
    const uint8_t* const* src_lanes,
    uint8_t*              dst,
    std::size_t           n_stripes) noexcept {
    if (n_stripes == 0u) {
        return;
    }
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (std::size_t s = 0u; s < n_stripes; ++s) {
        uint8_t* const p = dst + s * 16u;
        for (std::size_t lane = 0u; lane < 16u; ++lane) {
            p[lane] = src_lanes[lane][s];
        }
    }
}

LYNX_NOINLINE void e16_mul_gamma_aos_scalar(
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (std::size_t off = 0u; off + 16u <= bytes; off += 16u) {
        const uint8_t* a = src + off;
        uint8_t o[16];
        const uint8_t a15 = a[15];
        o[0] = static_cast<uint8_t>(a[0] ^ scalar_gf8_mul_byte(kE16PolyC0, a15));
        o[1] = static_cast<uint8_t>(a[1] ^ a[0] ^ a15);
        o[2] = static_cast<uint8_t>(a[2] ^ a[1]);
        o[3] = static_cast<uint8_t>(a[3] ^ a[2] ^ a15);
        for (std::size_t k = 4u; k < 16u; ++k) {
            o[k] = static_cast<uint8_t>(a[k] ^ a[k - 1u]);
        }
        std::memcpy(dst + off, o, 16u);
    }
}

LYNX_NOINLINE void e16_mul_gamma_inv_aos_scalar(
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (std::size_t off = 0u; off + 16u <= bytes; off += 16u) {
        const uint8_t* a = src + off;
        uint8_t tot = 0u;
        for (std::size_t k = 0u; k < 16u; ++k) {
            tot = static_cast<uint8_t>(tot ^ a[k]);
        }
        const uint8_t b15 = scalar_gf8_mul_byte(kE16Inv07, tot);
        uint8_t b[16];
        b[15] = b15;
        for (std::size_t k = 15u; k >= 4u; --k) {
            b[k - 1u] = static_cast<uint8_t>(a[k] ^ b[k]);
        }
        b[2] = static_cast<uint8_t>(a[3] ^ b[3] ^ b15);
        b[1] = static_cast<uint8_t>(a[2] ^ b[2]);
        b[0] = static_cast<uint8_t>(a[1] ^ b[1] ^ b15);
        std::memcpy(dst + off, b, 16u);
    }
}

LYNX_NOINLINE void e16_mul_z_inv_aos_scalar(
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (std::size_t off = 0u; off + 16u <= bytes; off += 16u) {
        const uint8_t* a = src + off;
        const uint8_t b15 = scalar_gf8_mul_byte(kE16Inv06, a[0]);
        uint8_t b[16];
        b[0] = static_cast<uint8_t>(a[1] ^ b15);
        b[1] = a[2];
        b[2] = static_cast<uint8_t>(a[3] ^ b15);
        for (std::size_t k = 3u; k < 15u; ++k) {
            b[k] = a[k + 1u];
        }
        b[15] = b15;
        std::memcpy(dst + off, b, 16u);
    }
}


LYNX_NOINLINE void moore64_ag_sub_scalar(
    bool                 use_15_scale,
    const uint8_t* const in_ev[8],
    const uint8_t* const in_od[8],
    uint8_t* const       out8[8],
    std::size_t          bytes) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (std::size_t i = 0u; i < bytes; ++i) {
        const uint8_t e0 = (in_ev[0] != nullptr) ? in_ev[0][i] : 0u;
        const uint8_t e1 = (in_ev[1] != nullptr) ? in_ev[1][i] : 0u;
        const uint8_t e2 = (in_ev[2] != nullptr) ? in_ev[2][i] : 0u;
        const uint8_t e3 = (in_ev[3] != nullptr) ? in_ev[3][i] : 0u;
        const uint8_t e4 = (in_ev[4] != nullptr) ? in_ev[4][i] : 0u;
        const uint8_t e5 = (in_ev[5] != nullptr) ? in_ev[5][i] : 0u;
        const uint8_t e6 = (in_ev[6] != nullptr) ? in_ev[6][i] : 0u;
        const uint8_t e7 = (in_ev[7] != nullptr) ? in_ev[7][i] : 0u;

        const uint8_t o0 = (in_od[0] != nullptr) ? in_od[0][i] : 0u;
        const uint8_t o1 = (in_od[1] != nullptr) ? in_od[1][i] : 0u;
        const uint8_t o2 = (in_od[2] != nullptr) ? in_od[2][i] : 0u;
        const uint8_t o3 = (in_od[3] != nullptr) ? in_od[3][i] : 0u;
        const uint8_t o4 = (in_od[4] != nullptr) ? in_od[4][i] : 0u;
        const uint8_t o5 = (in_od[5] != nullptr) ? in_od[5][i] : 0u;
        const uint8_t o6 = (in_od[6] != nullptr) ? in_od[6][i] : 0u;
        const uint8_t o7 = (in_od[7] != nullptr) ? in_od[7][i] : 0u;

        if (use_15_scale) {
            const uint8_t p34 = static_cast<uint8_t>(e3 ^ e4);
            const uint8_t p67 = static_cast<uint8_t>(e6 ^ e7);
            const uint8_t p12 = static_cast<uint8_t>(e1 ^ e2);
            const uint8_t p03 = static_cast<uint8_t>(e0 ^ e3);
            const uint8_t p56 = static_cast<uint8_t>(e5 ^ e6);
            const uint8_t p14 = static_cast<uint8_t>(e1 ^ e4);
            const uint8_t ms2 = static_cast<uint8_t>(p03 ^ e5);
            const uint8_t t_mid = static_cast<uint8_t>(
                scalar_gf8_mul_byte(0xD7u, static_cast<uint8_t>(p14 ^ e5 ^ e7)) ^
                scalar_gf8_mul_byte(0x44u, static_cast<uint8_t>(e2 ^ p56)));
            out8[0][i] = static_cast<uint8_t>(p03 ^ p12 ^ e4 ^ p56 ^ e7);
            out8[2][i] = static_cast<uint8_t>(e3 ^ p67 ^ t_mid ^ scalar_gf8_mul_byte(0x4Eu, static_cast<uint8_t>(ms2 ^ e1 ^ p67)));
            out8[4][i] = static_cast<uint8_t>(p14 ^ e3 ^ p56 ^ t_mid ^ scalar_gf8_mul_byte(0x99u, static_cast<uint8_t>(p03 ^ p12 ^ e7)));
            out8[6][i] = static_cast<uint8_t>(
                p34 ^
                scalar_gf8_mul_byte(0x0Au, static_cast<uint8_t>(p12 ^ p67)) ^
                scalar_gf8_mul_byte(0x44u, ms2) ^
                scalar_gf8_mul_byte(0xD7u, static_cast<uint8_t>(e1 ^ e3 ^ e6)));

            const uint8_t q0235  = static_cast<uint8_t>(o0 ^ o2 ^ o3 ^ o5);
            const uint8_t q_s0   = static_cast<uint8_t>(q0235 ^ o6);
            const uint8_t q17    = static_cast<uint8_t>(o1 ^ o7);
            const uint8_t q26    = static_cast<uint8_t>(o2 ^ o6);
            const uint8_t q47    = static_cast<uint8_t>(o4 ^ o7);
            const uint8_t q_s67  = static_cast<uint8_t>(q17 ^ o2 ^ o5);
            const uint8_t t_0011 = scalar_gf8_mul_byte(0x0Au, q_s0);
            const uint8_t t_0111 = scalar_gf8_mul_byte(0xD7u, static_cast<uint8_t>(o0 ^ o3 ^ q47 ^ o1 ^ o6));
            const uint8_t t_1001 = scalar_gf8_mul_byte(0x44u, q0235);
            const uint8_t t_1010 = scalar_gf8_mul_byte(0xD7u, static_cast<uint8_t>(o0 ^ q26 ^ q47));
            const uint8_t t_1011 = static_cast<uint8_t>(
                scalar_gf8_mul_byte(0x4Eu, static_cast<uint8_t>(q17 ^ q26)) ^
                scalar_gf8_mul_byte(0xDDu, q17));
            out8[1][i] = static_cast<uint8_t>(o0 ^ q47 ^ t_0011 ^ t_0111 ^ t_1001 ^ t_1011 ^ scalar_gf8_mul_byte(0x0Au, q_s67));
            out8[3][i] = static_cast<uint8_t>(o2 ^ q47 ^ t_0011 ^ t_0111 ^ t_1010 ^ t_1011);
            out8[5][i] = static_cast<uint8_t>(q_s0 ^ t_0111);
            out8[7][i] = static_cast<uint8_t>(o1 ^ o3 ^ q47 ^ t_1001 ^ t_1010 ^ t_1011 ^ scalar_gf8_mul_byte(0x99u, q_s67));
        } else {
            const uint8_t ma = static_cast<uint8_t>(e0 ^ e1 ^ e3 ^ e5 ^ e6 ^ e7);
            const uint8_t mb = static_cast<uint8_t>(e0 ^ e1 ^ e2 ^ e3 ^ e7);
            out8[0][i] = static_cast<uint8_t>(e0 ^ e1 ^ e2 ^ e3 ^ e4 ^ e5 ^ e6 ^ e7);
            out8[2][i] = static_cast<uint8_t>(
                e3 ^ e6 ^ e7 ^
                scalar_gf8_mul_byte(0x0Au, ma) ^
                scalar_gf8_mul_byte(0x44u, mb) ^
                scalar_gf8_mul_byte(0xD7u, static_cast<uint8_t>(e1 ^ e4 ^ e5 ^ e7)));
            out8[4][i] = static_cast<uint8_t>(
                e1 ^ e3 ^ e4 ^ e5 ^ e6 ^
                scalar_gf8_mul_byte(0x44u, ma) ^
                scalar_gf8_mul_byte(0x0Au, mb) ^
                scalar_gf8_mul_byte(0xD7u, static_cast<uint8_t>(e0 ^ e2 ^ e3 ^ e4 ^ e5)));
            out8[6][i] = static_cast<uint8_t>(
                e3 ^ e4 ^
                scalar_gf8_mul_byte(0x0Au, static_cast<uint8_t>(e1 ^ e2 ^ e6 ^ e7)) ^
                scalar_gf8_mul_byte(0x44u, static_cast<uint8_t>(e0 ^ e3 ^ e5)) ^
                scalar_gf8_mul_byte(0xD7u, static_cast<uint8_t>(e1 ^ e3 ^ e6)));

            out8[1][i] = static_cast<uint8_t>(
                o0 ^ o4 ^ o7 ^
                scalar_gf8_mul_byte(0x0Au, static_cast<uint8_t>(o0 ^ o1 ^ o2 ^ o3 ^ o7)) ^
                scalar_gf8_mul_byte(0x44u, static_cast<uint8_t>(o0 ^ o1 ^ o3 ^ o5 ^ o6 ^ o7)) ^
                scalar_gf8_mul_byte(0xD7u, static_cast<uint8_t>(o0 ^ o3 ^ o4 ^ o6)));
            out8[3][i] = static_cast<uint8_t>(
                o2 ^ o4 ^ o7 ^
                scalar_gf8_mul_byte(0x0Au, static_cast<uint8_t>(o0 ^ o3 ^ o5)) ^
                scalar_gf8_mul_byte(0x44u, static_cast<uint8_t>(o1 ^ o2 ^ o6 ^ o7)) ^
                scalar_gf8_mul_byte(0xD7u, static_cast<uint8_t>(o2 ^ o3 ^ o7)));
            out8[5][i] = static_cast<uint8_t>(
                o0 ^ o2 ^ o3 ^ o5 ^ o6 ^
                scalar_gf8_mul_byte(0xD7u, static_cast<uint8_t>(o0 ^ o1 ^ o3 ^ o4 ^ o6 ^ o7)));
            out8[7][i] = static_cast<uint8_t>(
                o1 ^ o3 ^ o4 ^ o7 ^
                scalar_gf8_mul_byte(0x0Au, static_cast<uint8_t>(o1 ^ o5 ^ o6 ^ o7)) ^
                scalar_gf8_mul_byte(0x44u, static_cast<uint8_t>(o0 ^ o2 ^ o3 ^ o6)) ^
                scalar_gf8_mul_byte(0xD7u, static_cast<uint8_t>(o0 ^ o4 ^ o5 ^ o6 ^ o7)));
        }
    }
}

LYNX_NOINLINE void frob16_conj136_prep_scalar(
    const uint8_t* const in32[32],
    const uint8_t        pair_x[16],
    const uint8_t        pair_y[16],
    uint8_t* const       local_parities[4],
    std::size_t          loc_off,
    uint8_t* const       uv_buf[32],
    std::size_t          bytes) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (uint32_t g = 0u; g < 4u; ++g) {
        uint8_t* const lp = local_parities[g] + loc_off;
        for (std::size_t off = 0u; off + 2u <= bytes; off += 2u) {
            uint8_t l0 = 0u, l1 = 0u;
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t p = 4u * g + k;
                const uint8_t* const xp = in32[pair_x[p]] + off;
                const uint8_t* const yp = in32[pair_y[p]] + off;
                const uint8_t x0 = xp[0], x1 = xp[1];
                const uint8_t y0 = yp[0], y1 = yp[1];
                const uint8_t s0 = static_cast<uint8_t>(x0 ^ y0);
                const uint8_t s1 = static_cast<uint8_t>(x1 ^ y1);
                uv_buf[p][off]        = s0;
                uv_buf[p][off + 1u]   = s1;
                uv_buf[16u + p][off]      = static_cast<uint8_t>(y0 ^ kGf8Tables.x20[s1]);
                uv_buf[16u + p][off + 1u] = static_cast<uint8_t>(s0 ^ x1);
                l0 = static_cast<uint8_t>(l0 ^ s0);
                l1 = static_cast<uint8_t>(l1 ^ s1);
            }
            lp[off]      = l0;
            lp[off + 1u] = l1;
        }
    }
}


LYNX_NOINLINE void gf8_lrc_fused_encode_scalar(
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
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (std::size_t i = 0u; i < bytes; ++i) {
        uint8_t g_acc[4] = {
            static_cast<uint8_t>((accumulate_globals && rows > 0u) ? global_out[0][i] : 0u),
            static_cast<uint8_t>((accumulate_globals && rows > 1u) ? global_out[1][i] : 0u),
            static_cast<uint8_t>((accumulate_globals && rows > 2u) ? global_out[2][i] : 0u),
            static_cast<uint8_t>((accumulate_globals && rows > 3u) ? global_out[3][i] : 0u)
        };
        std::size_t col = 0u;
        for (std::size_t g = 0u; g < num_groups; ++g) {
            uint8_t l_acc = 0u;
            const std::size_t sz = group_sizes[g];
            for (std::size_t s = 0u; s < sz; ++s, ++col) {
                const uint8_t x = data_in[col][i];
                l_acc = static_cast<uint8_t>(l_acc ^ x);
                for (std::size_t r = 0u; r < rows; ++r) {
                    const uint8_t c = matrix[r * total_k + col];
                    if (c == 1u) {
                        g_acc[r] = static_cast<uint8_t>(g_acc[r] ^ x);
                    } else if (c != 0u) {
                        g_acc[r] = static_cast<uint8_t>(g_acc[r] ^ scalar_gf8_mul_byte(c, x));
                    }
                }
            }
            local_out[g][i] = l_acc;
        }
        for (std::size_t r = 0u; r < rows; ++r) {
            global_out[r][i] = g_acc[r];
        }
    }
}


namespace {

LYNX_NOINLINE void scalar_wire_step16(
    uint32_t       dim,
    const uint8_t* B,
    const uint8_t* x,
    const uint8_t* rhs,
    uint8_t*       out,
    const uint8_t* extra) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (uint32_t i = 0u; i < dim; ++i) {
        for (uint32_t j = 0u; j < dim; ++j) {
            const std::size_t off = static_cast<std::size_t>(i * dim + j) * 16u;
            uint8_t y[16];
            if (rhs != nullptr) {
                for (std::size_t s = 0u; s < 16u; ++s) y[s] = rhs[off + s];
            } else {
                for (std::size_t s = 0u; s < 16u; ++s) y[s] = 0u;
            }
            if (extra != nullptr) {
                for (std::size_t s = 0u; s < 16u; ++s) y[s] = static_cast<uint8_t>(y[s] ^ extra[off + s]);
            }
            for (uint32_t k = 0u; k < dim; ++k) {
                const uint8_t bik = B[i * dim + k];
                if (bik == 0u) continue;
                const uint8_t* xk = x + static_cast<std::size_t>(j * dim + k) * 16u;
                for (std::size_t s = 0u; s < 16u; ++s) {
                    y[s] = static_cast<uint8_t>(y[s] ^ scalar_gf8_mul_byte(bik, xk[s]));
                }
            }
            std::memcpy(out + off, y, 16u);
        }
    }
}

LYNX_NOINLINE void scalar_wire_dense16(
    uint32_t       dim2,
    const uint8_t* mat,
    const uint8_t* src,
    uint8_t*       out) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (uint32_t r = 0u; r < dim2; ++r) {
        uint8_t y[16] = {};
        const uint8_t* m_row = mat + static_cast<std::size_t>(r) * dim2;
        for (uint32_t c = 0u; c < dim2; ++c) {
            const uint8_t mc = m_row[c];
            if (mc == 0u) continue;
            const uint8_t* xc = src + static_cast<std::size_t>(c) * 16u;
            for (std::size_t s = 0u; s < 16u; ++s) {
                y[s] = static_cast<uint8_t>(y[s] ^ scalar_gf8_mul_byte(mc, xc[s]));
            }
        }
        std::memcpy(out + static_cast<std::size_t>(r) * 16u, y, 16u);
    }
}

} // namespace

LYNX_NOINLINE void e16_xor_mul_gamma_pow_aos_scalar(
    uint32_t       exp_pow,
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (std::size_t off = 0u; off + 16u <= bytes; off += 16u) {
        const uint8_t* x = src + off;
        uint8_t* d = dst + off;
        if (exp_pow == 16u) {
            uint8_t v31[16] = {};
            v31[0] = static_cast<uint8_t>(x[13] ^ x[15]);
            v31[1] = x[14];
            v31[2] = x[15];
            for (std::size_t i = 0u; i < 16u; ++i) {
                uint8_t acc = scalar_gf8_mul_byte(0x07u, x[i]);
                acc = static_cast<uint8_t>(acc ^ scalar_gf8_mul_byte(0x06u, v31[i]));
                if (i >= 3u) acc = static_cast<uint8_t>(acc ^ x[i - 3u] ^ v31[i - 3u]);
                if (i >= 1u) acc = static_cast<uint8_t>(acc ^ x[i - 1u] ^ v31[i - 1u]);
                d[i] = static_cast<uint8_t>(d[i] ^ acc);
            }
        } else {
            const std::size_t s = static_cast<std::size_t>(exp_pow);
            uint8_t v[16] = {};
            for (std::size_t i = 0u; i < s; ++i) v[i] = x[16u - s + i];
            for (std::size_t i = 0u; i < 16u; ++i) {
                uint8_t zs = scalar_gf8_mul_byte(0x06u, v[i]);
                if (i >= s)  zs = static_cast<uint8_t>(zs ^ x[i - s]);
                if (i >= 3u) zs = static_cast<uint8_t>(zs ^ v[i - 3u]);
                if (i >= 1u) zs = static_cast<uint8_t>(zs ^ v[i - 1u]);
                d[i] = static_cast<uint8_t>(d[i] ^ x[i] ^ zs);
            }
        }
    }
}

LYNX_NOINLINE void t16_wire_reciprocal_scalar(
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
                const std::size_t w_off = static_cast<std::size_t>(i * dim + j) * 16u;
                for (std::size_t s = 0u; s < 16u; ++s) {
                    uint8_t c[16] = {};
                    if (s < rem) std::memcpy(c, cell + s * 16u, 16u);
                    for (uint32_t bit = 1u; bit < 16u; bit <<= 1u) {
                        for (uint32_t h = 0u; h < 16u; ++h) {
                            if ((h & bit) == 0u) c[h] = static_cast<uint8_t>(c[h] ^ c[h + bit]);
                        }
                    }
                    for (uint32_t h = 0u; h < 16u; ++h) {
                        work[h * pitch + w_off + s] = c[h];
                    }
                }
            }
        }
        for (uint32_t h = 1u; h <= 15u; ++h) {
            const uint8_t* x_in = (h == 1u) ? work : (p + ((h - 1u) & 1u) * pitch);
            scalar_wire_step16(dim, B, x_in, work + h * pitch, p + (h & 1u) * pitch, nullptr);
        }
        scalar_wire_dense16(dim2, inv, p + pitch, last);
        scalar_wire_step16(dim, B, last, nullptr, p + pitch, nullptr);
        for (std::size_t k = 0u; k < active_bytes; ++k) {
            work[k] = static_cast<uint8_t>(work[k] ^ scalar_gf8_mul_byte(0x07u, p[pitch + k]));
        }
        for (uint32_t h = 1u; h < 15u; ++h) {
            const uint8_t* ext = (h == 2u || h == 3u) ? (p + pitch) : nullptr;
            scalar_wire_step16(dim, B, work + (h - 1u) * pitch, work + h * pitch, work + h * pitch, ext);
        }
        std::memcpy(work + 15u * pitch, last, active_bytes);
        for (uint32_t i = 0u; i < dim; ++i) {
            for (uint32_t j = 0u; j < dim; ++j) {
                uint8_t* cell = D_aos + (static_cast<std::size_t>(i) * m_stride + j) * tile_bytes + byte_off;
                const std::size_t w_off = static_cast<std::size_t>(i * dim + j) * 16u;
                for (std::size_t s = 0u; s < rem; ++s) {
                    uint8_t c[16];
                    for (uint32_t h = 0u; h < 16u; ++h) c[h] = work[h * pitch + w_off + s];
                    for (uint32_t bit = 1u; bit < 16u; bit <<= 1u) {
                        for (uint32_t h = 0u; h < 16u; ++h) {
                            if ((h & bit) == 0u) c[h] = static_cast<uint8_t>(c[h] ^ c[h + bit]);
                        }
                    }
                    std::memcpy(cell + s * 16u, c, 16u);
                }
            }
        }
    }
}

} // namespace lynx_internal
