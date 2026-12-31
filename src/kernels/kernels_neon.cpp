/*
 * kernels_neon.cpp — Isolated ARM64 NEON SIMD Kernel Leaf.
 * Uses strictly ARMv8.0-A AdvSIMD (vqtbl1q_u8, veorq_u8, vld2q_u8, vst2q_u8,
 * vld4q_u8, vst4q_u8, vzip1q/vzip2q); zero unguarded ARMv8.2+ EOR3/SHA3/SVE,
 * zero COMDATs, zero .init_array.
 */

#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(LYNX_SVE2)
#include "../lynx_sve2.hpp"
#endif
#include "core/lynx_internal.hpp"
#include "kernels/lrc_tables.hpp"

#include "kernels/neon_xor.hpp"
#include <cstring>

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#if defined(LYNX_ARM_SHA3_LEAF)
#pragma clang attribute push(__attribute__((target("sha3"))), apply_to=function)
#elif defined(LYNX_ARM_PMULL_LEAF)
#pragma clang attribute push(__attribute__((target("aes"))), apply_to=function)
#endif
#endif

namespace lynx_internal {
#if defined(LYNX_ARM_SHA3_LEAF)
namespace arm_sha3 {
void xor_neon(uint8_t* dst, const uint8_t* src, std::size_t bytes) noexcept;
#elif defined(LYNX_ARM_PMULL_LEAF)
namespace arm_pmull {
void xor_neon(uint8_t* dst, const uint8_t* src, std::size_t bytes) noexcept;
#endif

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define LYNX_NEON_FORCEINLINE __attribute__((always_inline)) inline
#define LYNX_NEON_GPR_FENCE(P) __asm__ volatile("" : "+r"(P))
#else
#define LYNX_NEON_FORCEINLINE inline
#define LYNX_NEON_GPR_FENCE(P) ((void)0)
#endif

LYNX_NEON_FORCEINLINE uint8_t neon_gf8_scalar_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        kGf8Tables.lo[c][x & 0x0Fu] ^ kGf8Tables.hi[c][x >> 4u]);
}

LYNX_NEON_FORCEINLINE uint16_t neon_gf16_mul_u16(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((a >> 8u) & 0xFFu);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((b >> 8u) & 0xFFu);
    const uint8_t p0 = neon_gf8_scalar_byte(a0, b0);
    const uint8_t p1 = neon_gf8_scalar_byte(a1, b1);
    const uint8_t pm = neon_gf8_scalar_byte(
        static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    const uint8_t lo = static_cast<uint8_t>(p0 ^ kGf8Tables.x20[p1]);
    const uint8_t hi = static_cast<uint8_t>(pm ^ p0);
    return static_cast<uint16_t>(
        static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8u));
}


LYNX_NEON_FORCEINLINE uint16_t neon_load_u16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

LYNX_NEON_FORCEINLINE void neon_store_u16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

LYNX_NEON_FORCEINLINE uint8x16_t neon_load_lo(uint8_t c) noexcept {
    return vld1q_u8(kGf8Tables.lo[c]);
}

LYNX_NEON_FORCEINLINE uint8x16_t neon_load_hi(uint8_t c) noexcept {
    return vld1q_u8(kGf8Tables.hi[c]);
}

LYNX_NEON_FORCEINLINE uint8x16_t neon_gf8_mul_vec(
    uint8x16_t x,
    uint8x16_t lo_tbl,
    uint8x16_t hi_tbl,
    uint8x16_t mask_0f) noexcept {
    const uint8x16_t lo = vandq_u8(x, mask_0f);
    const uint8x16_t hi = vshrq_n_u8(x, 4);
    return veorq_u8(vqtbl1q_u8(lo_tbl, lo), vqtbl1q_u8(hi_tbl, hi));
}

LYNX_NEON_FORCEINLINE uint8x16_t neon_gf8_mul_nib(
    uint8x16_t xl,
    uint8x16_t xh,
    uint8x16_t lo_tbl,
    uint8x16_t hi_tbl) noexcept {
    return veorq_u8(vqtbl1q_u8(lo_tbl, xl), vqtbl1q_u8(hi_tbl, xh));
}

inline void neon_gf16_tail(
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
        const uint8_t t0 = neon_gf8_scalar_byte(k0, x0);
        const uint8_t t1 = neon_gf8_scalar_byte(k1b, x1);
        const uint8_t t2 = neon_gf8_scalar_byte(k01, static_cast<uint8_t>(x0 ^ x1));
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

constexpr std::size_t kNeonStripBytes = 4096u;

// Reserve 8 KiB of a 32 KiB L1D for nibble tables and metadata. GF8 and
// GF16 process at most four output rows per tile, with two input streams.
constexpr std::size_t neon_strip_bytes(std::size_t rows) noexcept {
    return rows >= 8u ? 2048u : kNeonStripBytes;
}

template <unsigned N>
LYNX_NOINLINE void neon_xor_fixed(uint8_t* dst, const uint8_t* const* srcs,
                                  std::size_t len, bool acc, std::size_t off) noexcept {
    const uint8_t* p[N];
    for (unsigned j = 0; j < N; ++j) {
        const uint8_t* pj = srcs[j] + off;
        LYNX_NEON_GPR_FENCE(pj);
        p[j] = pj;
    }
    auto step = [&](std::size_t i) noexcept LYNX_NEON_ALWAYS_INLINE {
        auto x = veorq_u8(vld1q_u8(p[0] + i), vld1q_u8(p[1] + i));
        if constexpr (N >= 3) x = veorq_u8(x, vld1q_u8(p[2] + i));
        if constexpr (N == 6) LYNX_FORCE_VEC_REG(x);
        if constexpr (N == 4) x = veorq_u8(x, vld1q_u8(p[3] + i));
        if constexpr (N == 5) x = neon_xor3(x, vld1q_u8(p[3] + i), vld1q_u8(p[4] + i));
        if constexpr (N >= 6) {
            const auto y = neon_xor3(vld1q_u8(p[3] + i), vld1q_u8(p[4] + i), vld1q_u8(p[5] + i));
            if constexpr (N == 6) x = veorq_u8(x, y);
            if constexpr (N == 7) x = neon_xor3(x, y, vld1q_u8(p[6] + i));
            if constexpr (N == 8) {
                const auto z = veorq_u8(vld1q_u8(p[6] + i), vld1q_u8(p[7] + i));
                x = neon_xor3(x, y, z);
            }
        }
        if (acc) x = veorq_u8(x, vld1q_u8(dst + i));
        return x;
    };
    if constexpr (N == 5) {
        if (len == 64 && !acc) {
            vst1q_u8(dst, step(0));
            vst1q_u8(dst + 16, step(16));
            vst1q_u8(dst + 32, step(32));
            vst1q_u8(dst + 48, step(48));
            return;
        }
    }
    std::size_t i = 0;
    auto pair = [&](std::size_t pos) noexcept LYNX_NEON_ALWAYS_INLINE {
        const auto a = step(pos);
        const auto b = step(pos + 16);
        vst1q_u8(dst + pos, a);
        vst1q_u8(dst + pos + 16, b);
    };
    constexpr std::size_t stride = (N == 5 || N == 6) ? 32 : 64;
    for (; len - i >= stride; i += stride) {
        pair(i);
        if constexpr (stride == 64) pair(i + 32);
    }
    for (; len - i >= 16; i += 16) vst1q_u8(dst + i, step(i));
    for (; i < len; ++i) {
        uint8_t v = acc ? dst[i] : 0;
        for (unsigned j = 0; j < N; ++j) v ^= p[j][i];
        dst[i] = v;
    }
}

template <bool AllowEight>
inline void neon_xor_multi_chunk(uint8_t* dst, const uint8_t* const* srcs,
                                 std::size_t cnt, std::size_t len, bool acc, std::size_t off = 0) noexcept {
    if constexpr (AllowEight) {
        switch (cnt) {
            case 8: return neon_xor_fixed<8>(dst, srcs, len, acc, off);
            case 7: return neon_xor_fixed<7>(dst, srcs, len, acc, off);
            case 6: return neon_xor_fixed<6>(dst, srcs, len, acc, off);
            case 5: return neon_xor_fixed<5>(dst, srcs, len, acc, off);
        }
    }
    switch (cnt) {
        case 4: return neon_xor_fixed<4>(dst, srcs, len, acc, off);
        case 3: return neon_xor_fixed<3>(dst, srcs, len, acc, off);
        case 2: return neon_xor_fixed<2>(dst, srcs, len, acc, off);
        case 1:
            if (acc) xor_neon(dst, srcs[0] + off, len);
            else if (dst != srcs[0] + off) std::memmove(dst, srcs[0] + off, len);
            break;
    }
}

template <bool Acc>
LYNX_NOINLINE void neon_gf8_tile_4x2_impl(
    uint8_t* const       outs[4],
    const uint8_t* const srcs[2],
    const uint8_t        cm[4][2],
    std::size_t          len) noexcept {
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t l00 = neon_load_lo(cm[0][0]); const uint8x16_t h00 = neon_load_hi(cm[0][0]);
    const uint8x16_t l01 = neon_load_lo(cm[0][1]); const uint8x16_t h01 = neon_load_hi(cm[0][1]);
    const uint8x16_t l10 = neon_load_lo(cm[1][0]); const uint8x16_t h10 = neon_load_hi(cm[1][0]);
    const uint8x16_t l11 = neon_load_lo(cm[1][1]); const uint8x16_t h11 = neon_load_hi(cm[1][1]);
    const uint8x16_t l20 = neon_load_lo(cm[2][0]); const uint8x16_t h20 = neon_load_hi(cm[2][0]);
    const uint8x16_t l21 = neon_load_lo(cm[2][1]); const uint8x16_t h21 = neon_load_hi(cm[2][1]);
    const uint8x16_t l30 = neon_load_lo(cm[3][0]); const uint8x16_t h30 = neon_load_hi(cm[3][0]);
    const uint8x16_t l31 = neon_load_lo(cm[3][1]); const uint8x16_t h31 = neon_load_hi(cm[3][1]);

    const uint8_t* const s0 = srcs[0];
    const uint8_t* const s1 = srcs[1];
    uint8_t* const o0 = outs[0];
    uint8_t* const o1 = outs[1];
    uint8_t* const o2 = outs[2];
    uint8_t* const o3 = outs[3];

    std::size_t i = 0u;
    auto step = [&](std::size_t pos) noexcept LYNX_NEON_ALWAYS_INLINE {
        const uint8x16_t x0  = vld1q_u8(s0 + pos);
        const uint8x16_t x0l = vandq_u8(x0, mask_0f);
        const uint8x16_t x0h = vshrq_n_u8(x0, 4);
        const uint8x16_t x1  = vld1q_u8(s1 + pos);
        const uint8x16_t x1l = vandq_u8(x1, mask_0f);
        const uint8x16_t x1h = vshrq_n_u8(x1, 4);

        auto a0 = neon_gf8_mul_nib(x0l, x0h, l00, h00);
        if (Acc) a0 = veorq_u8(a0, vld1q_u8(o0 + pos));
        a0 = neon_xor3(a0, vqtbl1q_u8(l01, x1l), vqtbl1q_u8(h01, x1h));
        LYNX_FORCE_VEC_REG(a0);
        vst1q_u8(o0 + pos, a0);

        auto a1 = neon_gf8_mul_nib(x0l, x0h, l10, h10);
        if (Acc) a1 = veorq_u8(a1, vld1q_u8(o1 + pos));
        a1 = neon_xor3(a1, vqtbl1q_u8(l11, x1l), vqtbl1q_u8(h11, x1h));
        LYNX_FORCE_VEC_REG(a1);
        vst1q_u8(o1 + pos, a1);

        LYNX_COMPILER_BARRIER();
        auto a2 = neon_gf8_mul_nib(x0l, x0h, l20, h20);
        if (Acc) a2 = veorq_u8(a2, vld1q_u8(o2 + pos));
        a2 = neon_xor3(a2, vqtbl1q_u8(l21, x1l), vqtbl1q_u8(h21, x1h));
        LYNX_FORCE_VEC_REG(a2);
        vst1q_u8(o2 + pos, a2);

        auto a3 = neon_gf8_mul_nib(x0l, x0h, l30, h30);
        if (Acc) a3 = veorq_u8(a3, vld1q_u8(o3 + pos));
        a3 = neon_xor3(a3, vqtbl1q_u8(l31, x1l), vqtbl1q_u8(h31, x1h));
        LYNX_FORCE_VEC_REG(a3);
        vst1q_u8(o3 + pos, a3);
    };
    for (; len - i >= 32; i += 32) {
        step(i);
        LYNX_COMPILER_BARRIER();
        step(i + 16);
    }
    if (len - i >= 16) {
        step(i);
        i += 16;
    }
    for (; i < len; ++i) {
        const uint8_t b0 = s0[i];
        const uint8_t b1 = s1[i];
        const uint8_t v0 = static_cast<uint8_t>(neon_gf8_scalar_byte(cm[0][0], b0) ^ neon_gf8_scalar_byte(cm[0][1], b1));
        const uint8_t v1 = static_cast<uint8_t>(neon_gf8_scalar_byte(cm[1][0], b0) ^ neon_gf8_scalar_byte(cm[1][1], b1));
        const uint8_t v2 = static_cast<uint8_t>(neon_gf8_scalar_byte(cm[2][0], b0) ^ neon_gf8_scalar_byte(cm[2][1], b1));
        const uint8_t v3 = static_cast<uint8_t>(neon_gf8_scalar_byte(cm[3][0], b0) ^ neon_gf8_scalar_byte(cm[3][1], b1));
        if (Acc) {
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
LYNX_NOINLINE void neon_gf8_tile_small(
    uint8_t* const*       outs,
    const uint8_t* const* srcs,
    const uint8_t         cm[4][2],
    std::size_t           len,
    bool                  acc) noexcept {
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8_t* const s0 = srcs[0];
    const uint8_t* const s1 = (cb > 1u) ? srcs[1] : nullptr;
    uint8_t* const d0 = outs[0];
    uint8_t* const d1 = (rb > 1u) ? outs[1] : d0;
    uint8_t* const d2 = (rb > 2u) ? outs[2] : d0;
    uint8_t* const d3 = (rb > 3u) ? outs[3] : d0;

    const uint8x16_t lo0_0 = neon_load_lo(cm[0][0]), hi0_0 = neon_load_hi(cm[0][0]);
    const uint8x16_t lo0_1 = (rb > 1u) ? neon_load_lo(cm[1][0]) : lo0_0;
    const uint8x16_t hi0_1 = (rb > 1u) ? neon_load_hi(cm[1][0]) : hi0_0;
    const uint8x16_t lo0_2 = (rb > 2u) ? neon_load_lo(cm[2][0]) : lo0_0;
    const uint8x16_t hi0_2 = (rb > 2u) ? neon_load_hi(cm[2][0]) : hi0_0;
    const uint8x16_t lo0_3 = (rb > 3u) ? neon_load_lo(cm[3][0]) : lo0_0;
    const uint8x16_t hi0_3 = (rb > 3u) ? neon_load_hi(cm[3][0]) : hi0_0;

    const uint8x16_t lo1_0 = (cb > 1u) ? neon_load_lo(cm[0][1]) : lo0_0;
    const uint8x16_t hi1_0 = (cb > 1u) ? neon_load_hi(cm[0][1]) : hi0_0;
    const uint8x16_t lo1_1 = (cb > 1u && rb > 1u) ? neon_load_lo(cm[1][1]) : lo1_0;
    const uint8x16_t hi1_1 = (cb > 1u && rb > 1u) ? neon_load_hi(cm[1][1]) : hi1_0;
    const uint8x16_t lo1_2 = (cb > 1u && rb > 2u) ? neon_load_lo(cm[2][1]) : lo1_0;
    const uint8x16_t hi1_2 = (cb > 1u && rb > 2u) ? neon_load_hi(cm[2][1]) : hi1_0;
    const uint8x16_t lo1_3 = (cb > 1u && rb > 3u) ? neon_load_lo(cm[3][1]) : lo1_0;
    const uint8x16_t hi1_3 = (cb > 1u && rb > 3u) ? neon_load_hi(cm[3][1]) : hi1_0;

    std::size_t i = 0u;
    auto step = [&](std::size_t pos) noexcept LYNX_NEON_ALWAYS_INLINE {
        const uint8x16_t x0  = vld1q_u8(s0 + pos);
        const uint8x16_t x0l = vandq_u8(x0, mask_0f);
        const uint8x16_t x0h = vshrq_n_u8(x0, 4);
        uint8x16_t x1l = vdupq_n_u8(0u), x1h = vdupq_n_u8(0u);
        if constexpr (cb > 1u) {
            const uint8x16_t x1 = vld1q_u8(s1 + pos);
            x1l = vandq_u8(x1, mask_0f);
            x1h = vshrq_n_u8(x1, 4);
        }
        auto do_row = [&](uint8_t* dst_r, uint8x16_t l0, uint8x16_t h0, uint8x16_t l1, uint8x16_t h1) noexcept LYNX_NEON_ALWAYS_INLINE {
            auto a = vqtbl1q_u8(l0, x0l);
            const auto h = vqtbl1q_u8(h0, x0h);
            a = acc ? neon_xor3(a, h, vld1q_u8(dst_r + pos)) : veorq_u8(a, h);
            if constexpr (cb == 2u) {
                a = neon_xor3(a, vqtbl1q_u8(l1, x1l), vqtbl1q_u8(h1, x1h));
            } else {
                (void)l1; (void)h1;
            }
            vst1q_u8(dst_r + pos, a);
        };
        do_row(d0, lo0_0, hi0_0, lo1_0, hi1_0);
        if constexpr (rb > 1u) do_row(d1, lo0_1, hi0_1, lo1_1, hi1_1);
        if constexpr (rb > 2u) do_row(d2, lo0_2, hi0_2, lo1_2, hi1_2);
        if constexpr (rb > 3u) do_row(d3, lo0_3, hi0_3, lo1_3, hi1_3);
    };
    for (; len - i >= 32u; i += 32u) {
        step(i);
        step(i + 16u);
    }
    if (len - i >= 16u) {
        step(i);
        i += 16u;
    }
    for (; i < len; ++i) {
        const uint8_t b0 = s0[i];
        const uint8_t b1 = (cb > 1u) ? s1[i] : 0u;
        for (std::size_t r = 0u; r < rb; ++r) {
            uint8_t v = neon_gf8_scalar_byte(cm[r][0], b0);
            if constexpr (cb > 1u) v = static_cast<uint8_t>(v ^ neon_gf8_scalar_byte(cm[r][1], b1));
            outs[r][i] = acc ? static_cast<uint8_t>(outs[r][i] ^ v) : v;
        }
    }
}

template <std::size_t cb>
inline void neon_gf8_tile(
    uint8_t* const*       outs,
    std::size_t           rb,
    const uint8_t* const* srcs,
    const uint8_t         cm[4][2],
    std::size_t           len,
    bool                  acc) noexcept {
    switch (rb) {
        case 1: neon_gf8_tile_small<1, cb>(outs, srcs, cm, len, acc); break;
        case 2: neon_gf8_tile_small<2, cb>(outs, srcs, cm, len, acc); break;
        case 3: neon_gf8_tile_small<3, cb>(outs, srcs, cm, len, acc); break;
        case 4:
            if constexpr (cb == 1u) {
                neon_gf8_tile_small<4, 1>(outs, srcs, cm, len, acc);
            } else if (acc) {
                neon_gf8_tile_4x2_impl<true>(outs, srcs, cm, len);
            } else {
                neon_gf8_tile_4x2_impl<false>(outs, srcs, cm, len);
            }
            break;
    }
}

LYNX_NEON_FORCEINLINE void neon_gf8_lincomb_chunk(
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
        neon_xor_multi_chunk<false>(dst, srcs, cnt, len, acc);
        return;
    }
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t lo0 = neon_load_lo(cf[0]), hi0 = neon_load_hi(cf[0]);
    const uint8x16_t lo1 = (cnt > 1u) ? neon_load_lo(cf[1]) : lo0;
    const uint8x16_t hi1 = (cnt > 1u) ? neon_load_hi(cf[1]) : hi0;
    const uint8x16_t lo2 = (cnt > 2u) ? neon_load_lo(cf[2]) : lo0;
    const uint8x16_t hi2 = (cnt > 2u) ? neon_load_hi(cf[2]) : hi0;
    const uint8x16_t lo3 = (cnt > 3u) ? neon_load_lo(cf[3]) : lo0;
    const uint8x16_t hi3 = (cnt > 3u) ? neon_load_hi(cf[3]) : hi0;
    const uint8_t* const s0 = srcs[0];
    const uint8_t* const s1 = (cnt > 1u) ? srcs[1] : nullptr;
    const uint8_t* const s2 = (cnt > 2u) ? srcs[2] : nullptr;
    const uint8_t* const s3 = (cnt > 3u) ? srcs[3] : nullptr;
    std::size_t i = 0u;
    for (; i + 16u <= len; i += 16u) {
        uint8x16_t v = neon_gf8_mul_vec(vld1q_u8(s0 + i), lo0, hi0, mask_0f);
        if (acc) v = veorq_u8(v, vld1q_u8(dst + i));
        if (cnt > 1u) v = veorq_u8(v, neon_gf8_mul_vec(vld1q_u8(s1 + i), lo1, hi1, mask_0f));
        if (cnt > 2u) v = veorq_u8(v, neon_gf8_mul_vec(vld1q_u8(s2 + i), lo2, hi2, mask_0f));
        if (cnt > 3u) v = veorq_u8(v, neon_gf8_mul_vec(vld1q_u8(s3 + i), lo3, hi3, mask_0f));
        vst1q_u8(dst + i, v);
    }
    for (; i < len; ++i) {
        uint8_t v = acc ? dst[i] : 0u;
        for (std::size_t k = 0u; k < cnt; ++k) {
            v = static_cast<uint8_t>(v ^ neon_gf8_scalar_byte(cf[k], srcs[k][i]));
        }
        dst[i] = v;
    }
}

LYNX_NEON_FORCEINLINE void neon_gf16_load_deinterleave(
    const uint8_t* p,
    uint8x16_t&    lo,
    uint8x16_t&    hi) noexcept {
    const uint8x16_t r0 = vld1q_u8(p);
    const uint8x16_t r1 = vld1q_u8(p + 16u);
    lo = vuzp1q_u8(r0, r1);
    hi = vuzp2q_u8(r0, r1);
}

LYNX_NEON_FORCEINLINE void neon_gf16_store_interleave(
    uint8_t*   p,
    uint8x16_t lo,
    uint8x16_t hi) noexcept {
    vst1q_u8(p,       vzip1q_u8(lo, hi));
    vst1q_u8(p + 16u, vzip2q_u8(lo, hi));
}

LYNX_NEON_FORCEINLINE void neon_gf16_acc_store_interleave(
    uint8_t*   p,
    uint8x16_t lo,
    uint8x16_t hi) noexcept {
    vst1q_u8(p,       veorq_u8(vld1q_u8(p),       vzip1q_u8(lo, hi)));
    vst1q_u8(p + 16u, veorq_u8(vld1q_u8(p + 16u), vzip2q_u8(lo, hi)));
}

LYNX_NEON_FORCEINLINE void neon_gf16_acc_vec(
    uint8x16_t& acc_lo,
    uint8x16_t& acc_hi,
    uint8x16_t  x0,
    uint8x16_t  x1,
    uint8x16_t  x01,
    uint16_t    cf,
    uint8x16_t  mask_0f) noexcept {
    if (cf == 0u) return;
    if (cf == 1u) {
        acc_lo = veorq_u8(acc_lo, x0);
        acc_hi = veorq_u8(acc_hi, x1);
        return;
    }
    const uint8_t k0 = static_cast<uint8_t>(cf & 0xFFu);
    const uint8_t k1 = static_cast<uint8_t>((cf >> 8u) & 0xFFu);
    if (k1 == 0u) {
        const uint8x16_t l0 = neon_load_lo(k0);
        const uint8x16_t h0 = neon_load_hi(k0);
        acc_lo = veorq_u8(acc_lo, neon_gf8_mul_vec(x0, l0, h0, mask_0f));
        acc_hi = veorq_u8(acc_hi, neon_gf8_mul_vec(x1, l0, h0, mask_0f));
        return;
    }
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
    const uint8x16_t t0 = neon_gf8_mul_vec(x0, neon_load_lo(k0), neon_load_hi(k0), mask_0f);
    const uint8x16_t t1 = neon_gf8_mul_vec(x1, neon_load_lo(k1b), neon_load_hi(k1b), mask_0f);
    const uint8x16_t t2 = neon_gf8_mul_vec(x01, neon_load_lo(k01), neon_load_hi(k01), mask_0f);
    acc_lo = neon_xor3(acc_lo, t0, t1);
    acc_hi = neon_xor3(acc_hi, t2, t0);
}

LYNX_NEON_FORCEINLINE void neon_gf16_row_pair(
    const uint16_t* row, const uint8_t* const* inputs, std::size_t cols,
    std::size_t offset, uint8_t* dst, bool accumulate) noexcept {
    const uint8x16_t mask = vdupq_n_u8(0x0Fu);
    uint8x16_t a0l = vdupq_n_u8(0u), a0h = vdupq_n_u8(0u);
    uint8x16_t a1l = vdupq_n_u8(0u), a1h = vdupq_n_u8(0u);
    for (std::size_t c = 0u; c < cols; ++c) {
        const uint16_t cf = row[c];
        if (!cf) continue;
        uint8x16_t x0l, x0h, x1l, x1h;
        neon_gf16_load_deinterleave(inputs[c] + offset,       x0l, x0h);
        neon_gf16_load_deinterleave(inputs[c] + offset + 32u, x1l, x1h);
        neon_gf16_acc_vec(a0l, a0h, x0l, x0h, veorq_u8(x0l, x0h), cf, mask);
        neon_gf16_acc_vec(a1l, a1h, x1l, x1h, veorq_u8(x1l, x1h), cf, mask);
    }
    if (accumulate) {
        neon_gf16_acc_store_interleave(dst,       a0l, a0h);
        neon_gf16_acc_store_interleave(dst + 32u, a1l, a1h);
    } else {
        neon_gf16_store_interleave(dst,       a0l, a0h);
        neon_gf16_store_interleave(dst + 32u, a1l, a1h);
    }
}


LYNX_NEON_FORCEINLINE void neon_transpose16x16(
    uint8x16_t& r0,  uint8x16_t& r1,  uint8x16_t& r2,  uint8x16_t& r3,
    uint8x16_t& r4,  uint8x16_t& r5,  uint8x16_t& r6,  uint8x16_t& r7,
    uint8x16_t& r8,  uint8x16_t& r9,  uint8x16_t& r10, uint8x16_t& r11,
    uint8x16_t& r12, uint8x16_t& r13, uint8x16_t& r14, uint8x16_t& r15) noexcept {
    uint8x16_t t0  = vzip1q_u8(r0,  r1);  uint8x16_t t1  = vzip2q_u8(r0,  r1);
    uint8x16_t t2  = vzip1q_u8(r2,  r3);  uint8x16_t t3  = vzip2q_u8(r2,  r3);
    uint8x16_t t4  = vzip1q_u8(r4,  r5);  uint8x16_t t5  = vzip2q_u8(r4,  r5);
    uint8x16_t t6  = vzip1q_u8(r6,  r7);  uint8x16_t t7  = vzip2q_u8(r6,  r7);
    uint8x16_t t8  = vzip1q_u8(r8,  r9);  uint8x16_t t9  = vzip2q_u8(r8,  r9);
    uint8x16_t t10 = vzip1q_u8(r10, r11); uint8x16_t t11 = vzip2q_u8(r10, r11);
    uint8x16_t t12 = vzip1q_u8(r12, r13); uint8x16_t t13 = vzip2q_u8(r12, r13);
    uint8x16_t t14 = vzip1q_u8(r14, r15); uint8x16_t t15 = vzip2q_u8(r14, r15);

    r0  = vreinterpretq_u8_u16(vzip1q_u16(vreinterpretq_u16_u8(t0),  vreinterpretq_u16_u8(t2)));
    r1  = vreinterpretq_u8_u16(vzip2q_u16(vreinterpretq_u16_u8(t0),  vreinterpretq_u16_u8(t2)));
    r2  = vreinterpretq_u8_u16(vzip1q_u16(vreinterpretq_u16_u8(t1),  vreinterpretq_u16_u8(t3)));
    r3  = vreinterpretq_u8_u16(vzip2q_u16(vreinterpretq_u16_u8(t1),  vreinterpretq_u16_u8(t3)));
    r4  = vreinterpretq_u8_u16(vzip1q_u16(vreinterpretq_u16_u8(t4),  vreinterpretq_u16_u8(t6)));
    r5  = vreinterpretq_u8_u16(vzip2q_u16(vreinterpretq_u16_u8(t4),  vreinterpretq_u16_u8(t6)));
    r6  = vreinterpretq_u8_u16(vzip1q_u16(vreinterpretq_u16_u8(t5),  vreinterpretq_u16_u8(t7)));
    r7  = vreinterpretq_u8_u16(vzip2q_u16(vreinterpretq_u16_u8(t5),  vreinterpretq_u16_u8(t7)));
    r8  = vreinterpretq_u8_u16(vzip1q_u16(vreinterpretq_u16_u8(t8),  vreinterpretq_u16_u8(t10)));
    r9  = vreinterpretq_u8_u16(vzip2q_u16(vreinterpretq_u16_u8(t8),  vreinterpretq_u16_u8(t10)));
    r10 = vreinterpretq_u8_u16(vzip1q_u16(vreinterpretq_u16_u8(t9),  vreinterpretq_u16_u8(t11)));
    r11 = vreinterpretq_u8_u16(vzip2q_u16(vreinterpretq_u16_u8(t9),  vreinterpretq_u16_u8(t11)));
    r12 = vreinterpretq_u8_u16(vzip1q_u16(vreinterpretq_u16_u8(t12), vreinterpretq_u16_u8(t14)));
    r13 = vreinterpretq_u8_u16(vzip2q_u16(vreinterpretq_u16_u8(t12), vreinterpretq_u16_u8(t14)));
    r14 = vreinterpretq_u8_u16(vzip1q_u16(vreinterpretq_u16_u8(t13), vreinterpretq_u16_u8(t15)));
    r15 = vreinterpretq_u8_u16(vzip2q_u16(vreinterpretq_u16_u8(t13), vreinterpretq_u16_u8(t15)));

    t0  = vreinterpretq_u8_u32(vzip1q_u32(vreinterpretq_u32_u8(r0),  vreinterpretq_u32_u8(r4)));
    t1  = vreinterpretq_u8_u32(vzip2q_u32(vreinterpretq_u32_u8(r0),  vreinterpretq_u32_u8(r4)));
    t2  = vreinterpretq_u8_u32(vzip1q_u32(vreinterpretq_u32_u8(r1),  vreinterpretq_u32_u8(r5)));
    t3  = vreinterpretq_u8_u32(vzip2q_u32(vreinterpretq_u32_u8(r1),  vreinterpretq_u32_u8(r5)));
    t4  = vreinterpretq_u8_u32(vzip1q_u32(vreinterpretq_u32_u8(r2),  vreinterpretq_u32_u8(r6)));
    t5  = vreinterpretq_u8_u32(vzip2q_u32(vreinterpretq_u32_u8(r2),  vreinterpretq_u32_u8(r6)));
    t6  = vreinterpretq_u8_u32(vzip1q_u32(vreinterpretq_u32_u8(r3),  vreinterpretq_u32_u8(r7)));
    t7  = vreinterpretq_u8_u32(vzip2q_u32(vreinterpretq_u32_u8(r3),  vreinterpretq_u32_u8(r7)));
    t8  = vreinterpretq_u8_u32(vzip1q_u32(vreinterpretq_u32_u8(r8),  vreinterpretq_u32_u8(r12)));
    t9  = vreinterpretq_u8_u32(vzip2q_u32(vreinterpretq_u32_u8(r8),  vreinterpretq_u32_u8(r12)));
    t10 = vreinterpretq_u8_u32(vzip1q_u32(vreinterpretq_u32_u8(r9),  vreinterpretq_u32_u8(r13)));
    t11 = vreinterpretq_u8_u32(vzip2q_u32(vreinterpretq_u32_u8(r9),  vreinterpretq_u32_u8(r13)));
    t12 = vreinterpretq_u8_u32(vzip1q_u32(vreinterpretq_u32_u8(r10), vreinterpretq_u32_u8(r14)));
    t13 = vreinterpretq_u8_u32(vzip2q_u32(vreinterpretq_u32_u8(r10), vreinterpretq_u32_u8(r14)));
    t14 = vreinterpretq_u8_u32(vzip1q_u32(vreinterpretq_u32_u8(r11), vreinterpretq_u32_u8(r15)));
    t15 = vreinterpretq_u8_u32(vzip2q_u32(vreinterpretq_u32_u8(r11), vreinterpretq_u32_u8(r15)));

    r0  = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(t0), vreinterpretq_u64_u8(t8)));
    r1  = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(t0), vreinterpretq_u64_u8(t8)));
    r2  = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(t1), vreinterpretq_u64_u8(t9)));
    r3  = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(t1), vreinterpretq_u64_u8(t9)));
    r4  = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(t2), vreinterpretq_u64_u8(t10)));
    r5  = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(t2), vreinterpretq_u64_u8(t10)));
    r6  = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(t3), vreinterpretq_u64_u8(t11)));
    r7  = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(t3), vreinterpretq_u64_u8(t11)));
    r8  = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(t4), vreinterpretq_u64_u8(t12)));
    r9  = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(t4), vreinterpretq_u64_u8(t12)));
    r10 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(t5), vreinterpretq_u64_u8(t13)));
    r11 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(t5), vreinterpretq_u64_u8(t13)));
    r12 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(t6), vreinterpretq_u64_u8(t14)));
    r13 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(t6), vreinterpretq_u64_u8(t14)));
    r14 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(t7), vreinterpretq_u64_u8(t15)));
    r15 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(t7), vreinterpretq_u64_u8(t15)));
}

} // namespace

/* ========================================================================== */
/* Exported ARMv8.0-A AdvSIMD Leaf Kernels                                    */
/* ========================================================================== */

LYNX_NOINLINE void xor_neon(
    uint8_t*       dst,
    const uint8_t* src,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const uint8x16_t d0 = veorq_u8(vld1q_u8(dst + i), vld1q_u8(src + i));
        const uint8x16_t d1 = veorq_u8(vld1q_u8(dst + i + 16u), vld1q_u8(src + i + 16u));
        const uint8x16_t d2 = veorq_u8(vld1q_u8(dst + i + 32u), vld1q_u8(src + i + 32u));
        const uint8x16_t d3 = veorq_u8(vld1q_u8(dst + i + 48u), vld1q_u8(src + i + 48u));
        vst1q_u8(dst + i, d0);
        vst1q_u8(dst + i + 16u, d1);
        vst1q_u8(dst + i + 32u, d2);
        vst1q_u8(dst + i + 48u, d3);
    }
    for (; i + 16u <= bytes; i += 16u) {
        vst1q_u8(dst + i, veorq_u8(vld1q_u8(dst + i), vld1q_u8(src + i)));
    }
    for (; i < bytes; ++i) dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
}

LYNX_NOINLINE void xor_diff_neon(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const uint8x16_t d0 = veorq_u8(vld1q_u8(a + i), vld1q_u8(b + i));
        const uint8x16_t d1 = veorq_u8(vld1q_u8(a + i + 16u), vld1q_u8(b + i + 16u));
        const uint8x16_t d2 = veorq_u8(vld1q_u8(a + i + 32u), vld1q_u8(b + i + 32u));
        const uint8x16_t d3 = veorq_u8(vld1q_u8(a + i + 48u), vld1q_u8(b + i + 48u));
        vst1q_u8(dst + i, d0);
        vst1q_u8(dst + i + 16u, d1);
        vst1q_u8(dst + i + 32u, d2);
        vst1q_u8(dst + i + 48u, d3);
    }
    for (; i + 16u <= bytes; i += 16u) {
        vst1q_u8(dst + i, veorq_u8(vld1q_u8(a + i), vld1q_u8(b + i)));
    }
    for (; i < bytes; ++i) dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
}

LYNX_NOINLINE void gf8_mul_neon(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) return;
    if (coeff == 0u) { std::memset(dst, 0, bytes); return; }
    if (coeff == 1u) { if (dst != src) std::memmove(dst, src, bytes); return; }
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t lo_tbl  = neon_load_lo(coeff);
    const uint8x16_t hi_tbl  = neon_load_hi(coeff);
    std::size_t i = 0u;
    for (; i + 32u <= bytes; i += 32u) {
        const uint8x16_t p0 = neon_gf8_mul_vec(vld1q_u8(src + i), lo_tbl, hi_tbl, mask_0f);
        const uint8x16_t p1 = neon_gf8_mul_vec(vld1q_u8(src + i + 16u), lo_tbl, hi_tbl, mask_0f);
        vst1q_u8(dst + i, p0);
        vst1q_u8(dst + i + 16u, p1);
    }
    for (; i + 16u <= bytes; i += 16u) {
        vst1q_u8(dst + i, neon_gf8_mul_vec(vld1q_u8(src + i), lo_tbl, hi_tbl, mask_0f));
    }
    for (; i < bytes; ++i) dst[i] = neon_gf8_scalar_byte(coeff, src[i]);
}

LYNX_NOINLINE void gf8_muladd_neon(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    if (bytes == 0u || coeff == 0u) return;
    if (coeff == 1u) { xor_neon(dst, src, bytes); return; }
#if defined(LYNX_SVE2)
    if (bytes >= 256 && lynx_sve2::available())
        return lynx_sve2::multiply(dst, src, bytes, kGf8Tables.lo[coeff], kGf8Tables.hi[coeff], true);
#endif
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t lo_tbl  = neon_load_lo(coeff);
    const uint8x16_t hi_tbl  = neon_load_hi(coeff);
    std::size_t i = 0u;
    for (; i + 32u <= bytes; i += 32u) {
        const uint8x16_t p0 = neon_gf8_mul_vec(vld1q_u8(src + i), lo_tbl, hi_tbl, mask_0f);
        const uint8x16_t p1 = neon_gf8_mul_vec(vld1q_u8(src + i + 16u), lo_tbl, hi_tbl, mask_0f);
        vst1q_u8(dst + i, veorq_u8(vld1q_u8(dst + i), p0));
        vst1q_u8(dst + i + 16u, veorq_u8(vld1q_u8(dst + i + 16u), p1));
    }
    for (; i + 16u <= bytes; i += 16u) {
        const uint8x16_t p = neon_gf8_mul_vec(vld1q_u8(src + i), lo_tbl, hi_tbl, mask_0f);
        vst1q_u8(dst + i, veorq_u8(vld1q_u8(dst + i), p));
    }
    for (; i < bytes; ++i) dst[i] = static_cast<uint8_t>(dst[i] ^ neon_gf8_scalar_byte(coeff, src[i]));
}

LYNX_NOINLINE void gf8_muladd_2way_neon(
    uint8_t*       dst,
    const uint8_t* src0, uint8_t c0,
    const uint8_t* src1, uint8_t c1,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) return;
    if (c0 == 0u && c1 == 0u) return;
    if (c0 == 0u) { gf8_muladd_neon(dst, src1, c1, bytes); return; }
    if (c1 == 0u) { gf8_muladd_neon(dst, src0, c0, bytes); return; }
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t l0 = neon_load_lo(c0); const uint8x16_t h0 = neon_load_hi(c0);
    const uint8x16_t l1 = neon_load_lo(c1); const uint8x16_t h1 = neon_load_hi(c1);
    std::size_t i = 0u;
#if defined(LYNX_ARM_PMULL_LEAF)
    for (; i + 32u <= bytes; i += 32u) {
        const uint8x16_t p0 = veorq_u8(
            neon_gf8_mul_vec(vld1q_u8(src0 + i), l0, h0, mask_0f),
            neon_gf8_mul_vec(vld1q_u8(src1 + i), l1, h1, mask_0f));
        const uint8x16_t p1 = veorq_u8(
            neon_gf8_mul_vec(vld1q_u8(src0 + i + 16u), l0, h0, mask_0f),
            neon_gf8_mul_vec(vld1q_u8(src1 + i + 16u), l1, h1, mask_0f));
        vst1q_u8(dst + i, veorq_u8(vld1q_u8(dst + i), p0));
        vst1q_u8(dst + i + 16u, veorq_u8(vld1q_u8(dst + i + 16u), p1));
    }
#endif
    for (; i + 16u <= bytes; i += 16u) {
        const uint8x16_t p = veorq_u8(
            neon_gf8_mul_vec(vld1q_u8(src0 + i), l0, h0, mask_0f),
            neon_gf8_mul_vec(vld1q_u8(src1 + i), l1, h1, mask_0f));
        vst1q_u8(dst + i, veorq_u8(vld1q_u8(dst + i), p));
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ neon_gf8_scalar_byte(c0, src0[i]) ^ neon_gf8_scalar_byte(c1, src1[i]));
    }
}

LYNX_NOINLINE void gf8_muladd_4way_neon(
    uint8_t*       dst,
    const uint8_t* src0, uint8_t c0,
    const uint8_t* src1, uint8_t c1,
    const uint8_t* src2, uint8_t c2,
    const uint8_t* src3, uint8_t c3,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) return;
    if (c0 == 0u && c1 == 0u && c2 == 0u && c3 == 0u) return;
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t l0 = neon_load_lo(c0); const uint8x16_t h0 = neon_load_hi(c0);
    const uint8x16_t l1 = neon_load_lo(c1); const uint8x16_t h1 = neon_load_hi(c1);
    const uint8x16_t l2 = neon_load_lo(c2); const uint8x16_t h2 = neon_load_hi(c2);
    const uint8x16_t l3 = neon_load_lo(c3); const uint8x16_t h3 = neon_load_hi(c3);
    std::size_t i = 0u;
    for (; i + 16u <= bytes; i += 16u) {
        uint8x16_t v = vld1q_u8(dst + i);
        v = veorq_u8(v, neon_gf8_mul_vec(vld1q_u8(src0 + i), l0, h0, mask_0f));
        v = veorq_u8(v, neon_gf8_mul_vec(vld1q_u8(src1 + i), l1, h1, mask_0f));
        v = veorq_u8(v, neon_gf8_mul_vec(vld1q_u8(src2 + i), l2, h2, mask_0f));
        v = veorq_u8(v, neon_gf8_mul_vec(vld1q_u8(src3 + i), l3, h3, mask_0f));
        vst1q_u8(dst + i, v);
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(
            dst[i] ^ neon_gf8_scalar_byte(c0, src0[i]) ^ neon_gf8_scalar_byte(c1, src1[i]) ^
            neon_gf8_scalar_byte(c2, src2[i]) ^ neon_gf8_scalar_byte(c3, src3[i]));
    }
}

LYNX_NOINLINE void xor_multi_region_neon(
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
        if (accumulate) xor_neon(dst, srcs[0], bytes);
        else if (dst != srcs[0]) std::memmove(dst, srcs[0], bytes);
        return;
    }
    if (src_count == 2u && !accumulate) {
        xor_diff_neon(srcs[0], srcs[1], dst, bytes);
        return;
    }
#if defined(LYNX_SVE2)
    if (src_count <= 8u && bytes >= 256 && lynx_sve2::available())
        return lynx_sve2::parity(dst, srcs, src_count, bytes, accumulate);
#endif
    if (src_count <= 8u) {
        neon_xor_multi_chunk<true>(dst, srcs, src_count, bytes, accumulate);
        return;
    }
    for (std::size_t off = 0u; off < bytes; off += kNeonStripBytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kNeonStripBytes) ? rem : kNeonStripBytes;
        bool acc = accumulate;
        std::size_t k = 0u;
        while (k < src_count) {
            const std::size_t cnt = (src_count - k >= 8u) ? 8u : (src_count - k);
            neon_xor_multi_chunk<true>(dst + off, srcs + k, cnt, len, acc, off);
            acc = true;
            k += cnt;
        }
    }
}

LYNX_NOINLINE void gf8_lincomb_neon(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint8_t*        coeffs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    if (bytes == 0u) return;
    for (std::size_t off = 0u; off < bytes; off += kNeonStripBytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kNeonStripBytes) ? rem : kNeonStripBytes;
        bool acc = accumulate;
        const uint8_t* ptrs[8];
        uint8_t cf[4];
        std::size_t cnt = 0u;
        for (std::size_t k = 0u; k < src_count; ++k) {
            const uint8_t c = coeffs[k];
            if (c == 0u) continue;
            const uint8_t* p = srcs[k] + off;
            LYNX_NEON_GPR_FENCE(p);
            ptrs[cnt] = p;
            cf[cnt]   = c;
            ++cnt;
            if (cnt == 4u) {
                neon_gf8_lincomb_chunk(dst + off, ptrs, cf, 4u, len, acc);
                acc = true;
                cnt = 0u;
            }
        }
        if (cnt > 0u) {
            neon_gf8_lincomb_chunk(dst + off, ptrs, cf, cnt, len, acc);
            acc = true;
        }
        if (!acc) std::memset(dst + off, 0, len);
    }
}

namespace {
// Pack just the current pair of nonzero columns. LRC uses a submatrix
// of the global generator, so its row stride can exceed the tile width.
inline void neon_gf8_rows(const uint8_t* matrix, std::size_t row_stride,
                          std::size_t rb, std::size_t cols, const uint8_t* const* inputs,
                          uint8_t* const* outs, std::size_t off, std::size_t len,
                          bool accumulate) noexcept {
    bool acc = accumulate;
    const uint8_t* srcs[2];
    uint8_t cm[4][2];
    std::size_t cb = 0u;

    for (std::size_t c = 0u; c < cols; ++c) {
        uint8_t any = 0u;
        // At most four bytes, each from a different generator row.
        for (std::size_t j = 0u; j < 4u && j < rb; ++j) {
            const uint8_t cf = matrix[j * row_stride + c];
            cm[j][cb] = cf;
            any = static_cast<uint8_t>(any | cf);
        }
        if (any == 0u) continue;
        srcs[cb] = inputs[c] + off;
        ++cb;
        if (cb == 2u) {
            neon_gf8_tile<2>(outs, rb, srcs, cm, len, acc);
            acc = true;
            cb = 0u;
        }
    }
    if (cb > 0u) {
        neon_gf8_tile<1>(outs, rb, srcs, cm, len, acc);
        acc = true;
    }
    if (!acc) {
        for (std::size_t j = 0u; j < rb; ++j) std::memset(outs[j], 0, len);
    }
}
} // namespace

LYNX_NOINLINE void gf8_mul_add_batch_neon(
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
        gf8_lincomb_neon(outputs[0], inputs, matrix, cols, bytes, accumulate);
        return;
    }
    const std::size_t strip_bytes = (cols >= 32u) ? 2048u : neon_strip_bytes(rows);
    for (std::size_t off = 0u; off < bytes; off += strip_bytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < strip_bytes) ? rem : strip_bytes;
        std::size_t r = 0u;
        while (r < rows) {
            const std::size_t rb = (rows - r >= 4u) ? 4u : (rows - r);
            uint8_t* outs[4];
            for (std::size_t j = 0u; j < rb; ++j) {
                uint8_t* p = outputs[r + j] + off;
                LYNX_NEON_GPR_FENCE(p);
                outs[j] = p;
            }

            neon_gf8_rows(matrix + r * cols, cols, rb, cols, inputs, outs, off, len, accumulate);
            r += rb;
        }
    }
}

LYNX_NOINLINE void gf8_matvec_neon(
    const uint8_t*        matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    gf8_mul_add_batch_neon(matrix, rows, cols, inputs, outputs, bytes, accumulate);
}

LYNX_NOINLINE void gf16_mul_neon(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u) return;
    if (coeff == 0u) { std::memset(dst, 0, n); return; }
    if (coeff == 1u) { if (dst != src) std::memmove(dst, src, n); return; }
    if ((coeff >> 8u) == 0u) {
        gf8_mul_neon(dst, src, static_cast<uint8_t>(coeff & 0xFFu), n);
        return;
    }
    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
    std::size_t i = 0u;
    if (n >= 32u) {
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        const uint8x16_t l0  = neon_load_lo(k0);  const uint8x16_t h0  = neon_load_hi(k0);
        const uint8x16_t l1b = neon_load_lo(k1b); const uint8x16_t h1b = neon_load_hi(k1b);
        const uint8x16_t l01 = neon_load_lo(k01); const uint8x16_t h01 = neon_load_hi(k01);
        for (; i + 32u <= n; i += 32u) {
            uint8x16_t in0, in1;
            neon_gf16_load_deinterleave(src + i, in0, in1);
            const uint8x16_t t0 = neon_gf8_mul_vec(in0, l0, h0, mask_0f);
            const uint8x16_t t1 = neon_gf8_mul_vec(in1, l1b, h1b, mask_0f);
            const uint8x16_t t2 = neon_gf8_mul_vec(veorq_u8(in0, in1), l01, h01, mask_0f);
            neon_gf16_store_interleave(dst + i, veorq_u8(t0, t1), veorq_u8(t2, t0));
        }
    }
    neon_gf16_tail(dst, src, k0, k1b, k01, i, n, false);
}

LYNX_NOINLINE void gf16_muladd_neon(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u || coeff == 0u) return;
    if (coeff == 1u) { xor_neon(dst, src, n); return; }
    if ((coeff >> 8u) == 0u) {
        gf8_muladd_neon(dst, src, static_cast<uint8_t>(coeff & 0xFFu), n);
        return;
    }
    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
    std::size_t i = 0u;
    if (n >= 32u) {
        const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
        const uint8x16_t l0  = neon_load_lo(k0);  const uint8x16_t h0  = neon_load_hi(k0);
        const uint8x16_t l1b = neon_load_lo(k1b); const uint8x16_t h1b = neon_load_hi(k1b);
        const uint8x16_t l01 = neon_load_lo(k01); const uint8x16_t h01 = neon_load_hi(k01);
        for (; i + 32u <= n; i += 32u) {
            uint8x16_t in0, in1;
            neon_gf16_load_deinterleave(src + i, in0, in1);
            const uint8x16_t t0 = neon_gf8_mul_vec(in0, l0, h0, mask_0f);
            const uint8x16_t t1 = neon_gf8_mul_vec(in1, l1b, h1b, mask_0f);
            const uint8x16_t t2 = neon_gf8_mul_vec(veorq_u8(in0, in1), l01, h01, mask_0f);
            neon_gf16_acc_store_interleave(dst + i, veorq_u8(t0, t1), veorq_u8(t2, t0));
        }
    }
    neon_gf16_tail(dst, src, k0, k1b, k01, i, n, true);
}

LYNX_NOINLINE void gf16_mul_add_batch_neon(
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
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const std::size_t strip_bytes = neon_strip_bytes(rows);
    for (std::size_t off = 0u; off < n; off += strip_bytes) {
        const std::size_t rem     = n - off;
        const std::size_t len     = (rem < strip_bytes) ? rem : strip_bytes;
        const std::size_t vec_end = len & ~std::size_t(31u);

        std::size_t r = 0u;
        for (; r + 4u <= rows; r += 4u) {
            const uint16_t* const row0 = matrix + (r + 0u) * cols;
            const uint16_t* const row1 = matrix + (r + 1u) * cols;
            const uint16_t* const row2 = matrix + (r + 2u) * cols;
            const uint16_t* const row3 = matrix + (r + 3u) * cols;
            uint8_t* const out0 = outputs[r + 0u] + off;
            uint8_t* const out1 = outputs[r + 1u] + off;
            uint8_t* const out2 = outputs[r + 2u] + off;
            uint8_t* const out3 = outputs[r + 3u] + off;

            for (std::size_t i = 0u; i < vec_end; i += 32u) {
                uint8x16_t a0l = vdupq_n_u8(0u), a0h = vdupq_n_u8(0u);
                uint8x16_t a1l = vdupq_n_u8(0u), a1h = vdupq_n_u8(0u);
                uint8x16_t a2l = vdupq_n_u8(0u), a2h = vdupq_n_u8(0u);
                uint8x16_t a3l = vdupq_n_u8(0u), a3h = vdupq_n_u8(0u);
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint16_t c0 = row0[c], c1 = row1[c], c2 = row2[c], c3 = row3[c];
                    if ((c0 | c1 | c2 | c3) == 0u) continue;
                    uint8x16_t in0, in1;
                    neon_gf16_load_deinterleave(inputs[c] + off + i, in0, in1);
                    const uint8x16_t x01 = veorq_u8(in0, in1);
                    neon_gf16_acc_vec(a0l, a0h, in0, in1, x01, c0, mask_0f);
                    neon_gf16_acc_vec(a1l, a1h, in0, in1, x01, c1, mask_0f);
                    neon_gf16_acc_vec(a2l, a2h, in0, in1, x01, c2, mask_0f);
                    neon_gf16_acc_vec(a3l, a3h, in0, in1, x01, c3, mask_0f);
                }
                if (accumulate) {
                    neon_gf16_acc_store_interleave(out0 + i, a0l, a0h);
                    neon_gf16_acc_store_interleave(out1 + i, a1l, a1h);
                    neon_gf16_acc_store_interleave(out2 + i, a2l, a2h);
                    neon_gf16_acc_store_interleave(out3 + i, a3l, a3h);
                } else {
                    neon_gf16_store_interleave(out0 + i, a0l, a0h);
                    neon_gf16_store_interleave(out1 + i, a1l, a1h);
                    neon_gf16_store_interleave(out2 + i, a2l, a2h);
                    neon_gf16_store_interleave(out3 + i, a3l, a3h);
                }
            }
            for (std::size_t i = vec_end; i < len; i += 2u) {
                uint16_t s0 = accumulate ? neon_load_u16(out0 + i) : 0u;
                uint16_t s1 = accumulate ? neon_load_u16(out1 + i) : 0u;
                uint16_t s2 = accumulate ? neon_load_u16(out2 + i) : 0u;
                uint16_t s3 = accumulate ? neon_load_u16(out3 + i) : 0u;
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint16_t c0 = row0[c], c1 = row1[c], c2 = row2[c], c3 = row3[c];
                    if ((c0 | c1 | c2 | c3) == 0u) continue;
                    const uint16_t x = neon_load_u16(inputs[c] + off + i);
                    if (c0 != 0u) s0 = static_cast<uint16_t>(s0 ^ neon_gf16_mul_u16(c0, x));
                    if (c1 != 0u) s1 = static_cast<uint16_t>(s1 ^ neon_gf16_mul_u16(c1, x));
                    if (c2 != 0u) s2 = static_cast<uint16_t>(s2 ^ neon_gf16_mul_u16(c2, x));
                    if (c3 != 0u) s3 = static_cast<uint16_t>(s3 ^ neon_gf16_mul_u16(c3, x));
                }
                neon_store_u16(out0 + i, s0);
                neon_store_u16(out1 + i, s1);
                neon_store_u16(out2 + i, s2);
                neon_store_u16(out3 + i, s3);
            }
        }
        for (; r < rows; ++r) {
            const uint16_t* const row0 = matrix + r * cols;
            uint8_t* const out0 = outputs[r] + off;
            std::size_t pos = 0u;
            for (; pos + 64u <= vec_end; pos += 64u) {
                neon_gf16_row_pair(row0, inputs, cols, off + pos, out0 + pos, accumulate);
            }
            for (std::size_t i = pos; i < vec_end; i += 32u) {
                uint8x16_t a0l = vdupq_n_u8(0u), a0h = vdupq_n_u8(0u);
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint16_t cf = row0[c];
                    if (cf == 0u) continue;
                    uint8x16_t in0, in1;
                    neon_gf16_load_deinterleave(inputs[c] + off + i, in0, in1);
                    neon_gf16_acc_vec(a0l, a0h, in0, in1, veorq_u8(in0, in1), cf, mask_0f);
                }
                if (accumulate) {
                    neon_gf16_acc_store_interleave(out0 + i, a0l, a0h);
                } else {
                    neon_gf16_store_interleave(out0 + i, a0l, a0h);
                }
            }
            for (std::size_t i = vec_end; i < len; i += 2u) {
                uint16_t s0 = accumulate ? neon_load_u16(out0 + i) : 0u;
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint16_t cf = row0[c];
                    if (cf == 0u) continue;
                    s0 = static_cast<uint16_t>(s0 ^ neon_gf16_mul_u16(cf, neon_load_u16(inputs[c] + off + i)));
                }
                neon_store_u16(out0 + i, s0);
            }
        }
    }
}

LYNX_NOINLINE void gf16_matvec_neon(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    gf16_mul_add_batch_neon(matrix, rows, cols, inputs, outputs, bytes, accumulate);
}





LYNX_NOINLINE void aos16_to_soa16_neon(
    const uint8_t*  src,
    uint8_t* const* dst_lanes,
    std::size_t     n_stripes) noexcept {
    std::size_t s = 0u;
    for (; s + 16u <= n_stripes; s += 16u) {
        uint8x16_t r0  = vld1q_u8(src + (s + 0u)  * 16u);
        uint8x16_t r1  = vld1q_u8(src + (s + 1u)  * 16u);
        uint8x16_t r2  = vld1q_u8(src + (s + 2u)  * 16u);
        uint8x16_t r3  = vld1q_u8(src + (s + 3u)  * 16u);
        uint8x16_t r4  = vld1q_u8(src + (s + 4u)  * 16u);
        uint8x16_t r5  = vld1q_u8(src + (s + 5u)  * 16u);
        uint8x16_t r6  = vld1q_u8(src + (s + 6u)  * 16u);
        uint8x16_t r7  = vld1q_u8(src + (s + 7u)  * 16u);
        uint8x16_t r8  = vld1q_u8(src + (s + 8u)  * 16u);
        uint8x16_t r9  = vld1q_u8(src + (s + 9u)  * 16u);
        uint8x16_t r10 = vld1q_u8(src + (s + 10u) * 16u);
        uint8x16_t r11 = vld1q_u8(src + (s + 11u) * 16u);
        uint8x16_t r12 = vld1q_u8(src + (s + 12u) * 16u);
        uint8x16_t r13 = vld1q_u8(src + (s + 13u) * 16u);
        uint8x16_t r14 = vld1q_u8(src + (s + 14u) * 16u);
        uint8x16_t r15 = vld1q_u8(src + (s + 15u) * 16u);
        neon_transpose16x16(r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15);
        vst1q_u8(dst_lanes[0]  + s, r0);
        vst1q_u8(dst_lanes[1]  + s, r1);
        vst1q_u8(dst_lanes[2]  + s, r2);
        vst1q_u8(dst_lanes[3]  + s, r3);
        vst1q_u8(dst_lanes[4]  + s, r4);
        vst1q_u8(dst_lanes[5]  + s, r5);
        vst1q_u8(dst_lanes[6]  + s, r6);
        vst1q_u8(dst_lanes[7]  + s, r7);
        vst1q_u8(dst_lanes[8]  + s, r8);
        vst1q_u8(dst_lanes[9]  + s, r9);
        vst1q_u8(dst_lanes[10] + s, r10);
        vst1q_u8(dst_lanes[11] + s, r11);
        vst1q_u8(dst_lanes[12] + s, r12);
        vst1q_u8(dst_lanes[13] + s, r13);
        vst1q_u8(dst_lanes[14] + s, r14);
        vst1q_u8(dst_lanes[15] + s, r15);
    }
    for (; s < n_stripes; ++s) {
        const uint8_t* const p = src + s * 16u;
        for (std::size_t lane = 0u; lane < 16u; ++lane) dst_lanes[lane][s] = p[lane];
    }
}

LYNX_NOINLINE void soa16_to_aos16_neon(
    const uint8_t* const* src_lanes,
    uint8_t*              dst,
    std::size_t           n_stripes) noexcept {
    std::size_t s = 0u;
    for (; s + 16u <= n_stripes; s += 16u) {
        uint8x16_t r0  = vld1q_u8(src_lanes[0]  + s);
        uint8x16_t r1  = vld1q_u8(src_lanes[1]  + s);
        uint8x16_t r2  = vld1q_u8(src_lanes[2]  + s);
        uint8x16_t r3  = vld1q_u8(src_lanes[3]  + s);
        uint8x16_t r4  = vld1q_u8(src_lanes[4]  + s);
        uint8x16_t r5  = vld1q_u8(src_lanes[5]  + s);
        uint8x16_t r6  = vld1q_u8(src_lanes[6]  + s);
        uint8x16_t r7  = vld1q_u8(src_lanes[7]  + s);
        uint8x16_t r8  = vld1q_u8(src_lanes[8]  + s);
        uint8x16_t r9  = vld1q_u8(src_lanes[9]  + s);
        uint8x16_t r10 = vld1q_u8(src_lanes[10] + s);
        uint8x16_t r11 = vld1q_u8(src_lanes[11] + s);
        uint8x16_t r12 = vld1q_u8(src_lanes[12] + s);
        uint8x16_t r13 = vld1q_u8(src_lanes[13] + s);
        uint8x16_t r14 = vld1q_u8(src_lanes[14] + s);
        uint8x16_t r15 = vld1q_u8(src_lanes[15] + s);
        neon_transpose16x16(r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15);
        vst1q_u8(dst + (s + 0u)  * 16u, r0);
        vst1q_u8(dst + (s + 1u)  * 16u, r1);
        vst1q_u8(dst + (s + 2u)  * 16u, r2);
        vst1q_u8(dst + (s + 3u)  * 16u, r3);
        vst1q_u8(dst + (s + 4u)  * 16u, r4);
        vst1q_u8(dst + (s + 5u)  * 16u, r5);
        vst1q_u8(dst + (s + 6u)  * 16u, r6);
        vst1q_u8(dst + (s + 7u)  * 16u, r7);
        vst1q_u8(dst + (s + 8u)  * 16u, r8);
        vst1q_u8(dst + (s + 9u)  * 16u, r9);
        vst1q_u8(dst + (s + 10u) * 16u, r10);
        vst1q_u8(dst + (s + 11u) * 16u, r11);
        vst1q_u8(dst + (s + 12u) * 16u, r12);
        vst1q_u8(dst + (s + 13u) * 16u, r13);
        vst1q_u8(dst + (s + 14u) * 16u, r14);
        vst1q_u8(dst + (s + 15u) * 16u, r15);
    }
    for (; s < n_stripes; ++s) {
        uint8_t* const p = dst + s * 16u;
        for (std::size_t lane = 0u; lane < 16u; ++lane) p[lane] = src_lanes[lane][s];
    }
}

namespace {

struct T16AffTwiddlesNeon {
    uint8_t s0[8];
    uint8_t s1[4];
    uint8_t s2[2];
    uint8_t s3;
};

constexpr T16AffTwiddlesNeon kT16DataTwNeon[4] = {
    {{0x10u, 0x12u, 0x14u, 0x16u, 0x18u, 0x1au, 0x1cu, 0x1eu}, {0x78u, 0x7eu, 0x64u, 0x62u}, {0x61u, 0x77u}, 0x0bu},
    {{0x20u, 0x22u, 0x24u, 0x26u, 0x28u, 0x2au, 0x2cu, 0x2eu}, {0xedu, 0xebu, 0xf1u, 0xf7u}, {0x26u, 0x30u}, 0xaeu},
    {{0x30u, 0x32u, 0x34u, 0x36u, 0x38u, 0x3au, 0x3cu, 0x3eu}, {0x95u, 0x93u, 0x89u, 0x8fu}, {0x47u, 0x51u}, 0xa5u},
    {{0x40u, 0x42u, 0x44u, 0x46u, 0x48u, 0x4au, 0x4cu, 0x4eu}, {0xb3u, 0xb5u, 0xafu, 0xa9u}, {0xb7u, 0xa1u}, 0x21u},
};

template <bool kFirstGroup>
LYNX_NEON_FORCEINLINE void neon_t16_inv_group_one(
    const uint8_t* const*     LYNX_RESTRICT dm,
    uint8_t* const*           LYNX_RESTRICT acc,
    uint8_t* const*           LYNX_RESTRICT dx_acc,
    const T16AffTwiddlesNeon&               tw,
    std::size_t                             off,
    std::size_t                             dx_off,
    uint8x16_t                              m0f,
    const Gf8NibbleTables*                  tbl) noexcept {
    #define LYNX_T16_LD(PTR) (((PTR) == nullptr) ? vdupq_n_u8(0u) : vld1q_u8((PTR) + off))
    #define LYNX_T16_LDU_NN(PTR) vld1q_u8((PTR) + off)
    #define LYNX_T16_STU(PTR, V) vst1q_u8((PTR) + off, (V))
    #define LYNX_AFF_INV_BF(A, B, C_U8) do { \
        const uint8_t _c = (C_U8); \
        (B) = veorq_u8((A), (B)); \
        (A) = veorq_u8((A), neon_gf8_mul_vec((B), vld1q_u8(tbl->lo[_c]), vld1q_u8(tbl->hi[_c]), m0f)); \
        LYNX_FORCE_VEC_REG(A); \
        LYNX_FORCE_VEC_REG(B); \
    } while (0)
    #define LYNX_AFF_INV_S3_STORE(REG0, REG1, I0, I1) do { \
        LYNX_AFF_INV_BF(REG0, REG1, tw.s3); \
        uint8x16_t _v0 = kFirstGroup ? (REG0) : veorq_u8((REG0), LYNX_T16_LDU_NN(acc[I0])); \
        uint8x16_t _v1 = kFirstGroup ? (REG1) : veorq_u8((REG1), LYNX_T16_LDU_NN(acc[I1])); \
        LYNX_T16_STU(acc[I0], _v0); \
        LYNX_T16_STU(acc[I1], _v1); \
    } while (0)
    #define LYNX_T16_DX_ONE(REG, IDX) do { \
        uint8x16_t _vd = kFirstGroup ? (REG) : veorq_u8((REG), vld1q_u8(dx_acc[IDX] + dx_off)); \
        vst1q_u8(dx_acc[IDX] + dx_off, _vd); \
    } while (0)

    LYNX_NEON_GPR_FENCE(tbl);
    uint8x16_t x0  = LYNX_T16_LD(dm[0]);  uint8x16_t x1  = LYNX_T16_LD(dm[1]);
    uint8x16_t x2  = LYNX_T16_LD(dm[2]);  uint8x16_t x3  = LYNX_T16_LD(dm[3]);
    uint8x16_t x4  = LYNX_T16_LD(dm[4]);  uint8x16_t x5  = LYNX_T16_LD(dm[5]);
    uint8x16_t x6  = LYNX_T16_LD(dm[6]);  uint8x16_t x7  = LYNX_T16_LD(dm[7]);
    uint8x16_t x8  = LYNX_T16_LD(dm[8]);  uint8x16_t x9  = LYNX_T16_LD(dm[9]);
    uint8x16_t x10 = LYNX_T16_LD(dm[10]); uint8x16_t x11 = LYNX_T16_LD(dm[11]);
    uint8x16_t x12 = LYNX_T16_LD(dm[12]); uint8x16_t x13 = LYNX_T16_LD(dm[13]);
    uint8x16_t x14 = LYNX_T16_LD(dm[14]); uint8x16_t x15 = LYNX_T16_LD(dm[15]);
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
    LYNX_NEON_GPR_FENCE(tbl); LYNX_AFF_INV_BF(x0,  x1,  tw.s0[0]);
    LYNX_NEON_GPR_FENCE(tbl); LYNX_AFF_INV_BF(x2,  x3,  tw.s0[1]);
    LYNX_NEON_GPR_FENCE(tbl); LYNX_AFF_INV_BF(x4,  x5,  tw.s0[2]);
    LYNX_NEON_GPR_FENCE(tbl); LYNX_AFF_INV_BF(x6,  x7,  tw.s0[3]);
    LYNX_NEON_GPR_FENCE(tbl); LYNX_AFF_INV_BF(x8,  x9,  tw.s0[4]);
    LYNX_NEON_GPR_FENCE(tbl); LYNX_AFF_INV_BF(x10, x11, tw.s0[5]);
    LYNX_NEON_GPR_FENCE(tbl); LYNX_AFF_INV_BF(x12, x13, tw.s0[6]);
    LYNX_NEON_GPR_FENCE(tbl); LYNX_AFF_INV_BF(x14, x15, tw.s0[7]);
    LYNX_NEON_GPR_FENCE(tbl);
    LYNX_AFF_INV_BF(x0,  x2,  tw.s1[0]); LYNX_AFF_INV_BF(x1,  x3,  tw.s1[0]);
    LYNX_NEON_GPR_FENCE(tbl);
    LYNX_AFF_INV_BF(x4,  x6,  tw.s1[1]); LYNX_AFF_INV_BF(x5,  x7,  tw.s1[1]);
    LYNX_NEON_GPR_FENCE(tbl);
    LYNX_AFF_INV_BF(x8,  x10, tw.s1[2]); LYNX_AFF_INV_BF(x9,  x11, tw.s1[2]);
    LYNX_NEON_GPR_FENCE(tbl);
    LYNX_AFF_INV_BF(x12, x14, tw.s1[3]); LYNX_AFF_INV_BF(x13, x15, tw.s1[3]);
    LYNX_NEON_GPR_FENCE(tbl);
    LYNX_AFF_INV_BF(x0,  x4,  tw.s2[0]); LYNX_AFF_INV_BF(x1,  x5,  tw.s2[0]);
    LYNX_AFF_INV_BF(x2,  x6,  tw.s2[0]); LYNX_AFF_INV_BF(x3,  x7,  tw.s2[0]);
    LYNX_NEON_GPR_FENCE(tbl);
    LYNX_AFF_INV_BF(x8,  x12, tw.s2[1]); LYNX_AFF_INV_BF(x9,  x13, tw.s2[1]);
    LYNX_AFF_INV_BF(x10, x14, tw.s2[1]); LYNX_AFF_INV_BF(x11, x15, tw.s2[1]);
    LYNX_NEON_GPR_FENCE(tbl);
    LYNX_AFF_INV_S3_STORE(x0, x8,  0, 8);  LYNX_AFF_INV_S3_STORE(x1, x9,  1, 9);
    LYNX_NEON_GPR_FENCE(tbl);
    LYNX_AFF_INV_S3_STORE(x2, x10, 2, 10); LYNX_AFF_INV_S3_STORE(x3, x11, 3, 11);
    LYNX_NEON_GPR_FENCE(tbl);
    LYNX_AFF_INV_S3_STORE(x4, x12, 4, 12); LYNX_AFF_INV_S3_STORE(x5, x13, 5, 13);
    LYNX_NEON_GPR_FENCE(tbl);
    LYNX_AFF_INV_S3_STORE(x6, x14, 6, 14); LYNX_AFF_INV_S3_STORE(x7, x15, 7, 15);

    #undef LYNX_T16_DX_ONE
    #undef LYNX_AFF_INV_S3_STORE
    #undef LYNX_AFF_INV_BF
    #undef LYNX_T16_STU
    #undef LYNX_T16_LDU_NN
    #undef LYNX_T16_LD
}

template <bool kFirstGroup>
LYNX_NOINLINE void neon_t16_inv_group_strip(
    const uint8_t* const*    LYNX_RESTRICT dm,
    uint8_t* const*          LYNX_RESTRICT acc,
    uint8_t* const*          LYNX_RESTRICT dx_acc,
    const T16AffTwiddlesNeon&              tw,
    std::size_t                            base_off,
    std::size_t                            strip_len,
    std::size_t                            dx_off) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const Gf8NibbleTables* tbl = &kGf8Tables;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (std::size_t s = 0u; s < strip_len; s += 16u) {
        neon_t16_inv_group_one<kFirstGroup>(dm, acc, dx_acc, tw, base_off + s, dx_off + s, m0f, tbl);
    }
}

template <bool kXorDiag>
LYNX_NEON_FORCEINLINE void neon_t16_fwd_one(
    uint8_t* const*        LYNX_RESTRICT y_out,
    const uint8_t* const*  LYNX_RESTRICT dx_acc,
    std::size_t                          off,
    std::size_t                          dx_off,
    uint8x16_t                           m0f,
    const Gf8NibbleTables*               tbl) noexcept {
    #define LYNX_T16_LDU_NN(PTR) vld1q_u8((PTR) + off)
    #define LYNX_T16_STU(PTR, V) vst1q_u8((PTR) + off, (V))
    #define LYNX_AFF_FWD_BF_LH(A, B, LO, HI) do { \
        (A) = veorq_u8((A), neon_gf8_mul_vec((B), (LO), (HI), m0f)); \
        (B) = veorq_u8((A), (B)); \
        LYNX_FORCE_VEC_REG(A); \
        LYNX_FORCE_VEC_REG(B); \
    } while (0)
    #define LYNX_AFF_FWD_BF0(A, B) do { (B) = veorq_u8((A), (B)); } while (0)
    #define LYNX_AFF_FWD_STORE_PAIR(R0, R1, I0, I1) do { \
        if constexpr (kXorDiag) { \
            (R0) = veorq_u8((R0), vld1q_u8(dx_acc[I0] + dx_off)); \
            (R1) = veorq_u8((R1), vld1q_u8(dx_acc[I1] + dx_off)); \
        } \
        LYNX_T16_STU(y_out[I0], (R0)); \
        LYNX_T16_STU(y_out[I1], (R1)); \
    } while (0)

    LYNX_NEON_GPR_FENCE(tbl);
    uint8x16_t x0  = LYNX_T16_LDU_NN(y_out[0]);  uint8x16_t x1  = LYNX_T16_LDU_NN(y_out[1]);
    uint8x16_t x2  = LYNX_T16_LDU_NN(y_out[2]);  uint8x16_t x3  = LYNX_T16_LDU_NN(y_out[3]);
    uint8x16_t x4  = LYNX_T16_LDU_NN(y_out[4]);  uint8x16_t x5  = LYNX_T16_LDU_NN(y_out[5]);
    uint8x16_t x6  = LYNX_T16_LDU_NN(y_out[6]);  uint8x16_t x7  = LYNX_T16_LDU_NN(y_out[7]);
    uint8x16_t x8  = LYNX_T16_LDU_NN(y_out[8]);  uint8x16_t x9  = LYNX_T16_LDU_NN(y_out[9]);
    uint8x16_t x10 = LYNX_T16_LDU_NN(y_out[10]); uint8x16_t x11 = LYNX_T16_LDU_NN(y_out[11]);
    uint8x16_t x12 = LYNX_T16_LDU_NN(y_out[12]); uint8x16_t x13 = LYNX_T16_LDU_NN(y_out[13]);
    uint8x16_t x14 = LYNX_T16_LDU_NN(y_out[14]); uint8x16_t x15 = LYNX_T16_LDU_NN(y_out[15]);

    LYNX_AFF_FWD_BF0(x0, x8);  LYNX_AFF_FWD_BF0(x1, x9);
    LYNX_AFF_FWD_BF0(x2, x10); LYNX_AFF_FWD_BF0(x3, x11);
    LYNX_AFF_FWD_BF0(x4, x12); LYNX_AFF_FWD_BF0(x5, x13);
    LYNX_AFF_FWD_BF0(x6, x14); LYNX_AFF_FWD_BF0(x7, x15);
    LYNX_AFF_FWD_BF0(x0, x4);  LYNX_AFF_FWD_BF0(x1, x5);
    LYNX_AFF_FWD_BF0(x2, x6);  LYNX_AFF_FWD_BF0(x3, x7);

    {
        LYNX_NEON_GPR_FENCE(tbl);
        const uint8x16_t lo = vld1q_u8(tbl->lo[0x16u]), hi = vld1q_u8(tbl->hi[0x16u]);
        LYNX_AFF_FWD_BF_LH(x8,  x12, lo, hi); LYNX_AFF_FWD_BF_LH(x9,  x13, lo, hi);
        LYNX_AFF_FWD_BF_LH(x10, x14, lo, hi); LYNX_AFF_FWD_BF_LH(x11, x15, lo, hi);
    }
    LYNX_AFF_FWD_BF0(x0, x2);  LYNX_AFF_FWD_BF0(x1, x3);
    {
        LYNX_NEON_GPR_FENCE(tbl);
        const uint8x16_t lo = vld1q_u8(tbl->lo[0x06u]), hi = vld1q_u8(tbl->hi[0x06u]);
        LYNX_AFF_FWD_BF_LH(x4, x6, lo, hi); LYNX_AFF_FWD_BF_LH(x5, x7, lo, hi);
    }
    {
        LYNX_NEON_GPR_FENCE(tbl);
        const uint8x16_t lo = vld1q_u8(tbl->lo[0x1cu]), hi = vld1q_u8(tbl->hi[0x1cu]);
        LYNX_AFF_FWD_BF_LH(x8, x10, lo, hi); LYNX_AFF_FWD_BF_LH(x9, x11, lo, hi);
    }
    {
        LYNX_NEON_GPR_FENCE(tbl);
        const uint8x16_t lo = vld1q_u8(tbl->lo[0x1au]), hi = vld1q_u8(tbl->hi[0x1au]);
        LYNX_AFF_FWD_BF_LH(x12, x14, lo, hi); LYNX_AFF_FWD_BF_LH(x13, x15, lo, hi);
    }

    LYNX_AFF_FWD_BF0(x0, x1);
    LYNX_AFF_FWD_STORE_PAIR(x0, x1, 0, 1);
    {
        LYNX_NEON_GPR_FENCE(tbl);
        const uint8x16_t lo = vld1q_u8(tbl->lo[0x02u]), hi = vld1q_u8(tbl->hi[0x02u]);
        LYNX_AFF_FWD_BF_LH(x2, x3, lo, hi);
        LYNX_AFF_FWD_STORE_PAIR(x2, x3, 2, 3);
    }
    {
        LYNX_NEON_GPR_FENCE(tbl);
        const uint8x16_t lo = vld1q_u8(tbl->lo[0x04u]), hi = vld1q_u8(tbl->hi[0x04u]);
        LYNX_AFF_FWD_BF_LH(x4, x5, lo, hi);
        LYNX_AFF_FWD_STORE_PAIR(x4, x5, 4, 5);
    }
    {
        LYNX_NEON_GPR_FENCE(tbl);
        const uint8x16_t lo = vld1q_u8(tbl->lo[0x06u]), hi = vld1q_u8(tbl->hi[0x06u]);
        LYNX_AFF_FWD_BF_LH(x6, x7, lo, hi);
        LYNX_AFF_FWD_STORE_PAIR(x6, x7, 6, 7);
    }
    {
        LYNX_NEON_GPR_FENCE(tbl);
        const uint8x16_t lo = vld1q_u8(tbl->lo[0x08u]), hi = vld1q_u8(tbl->hi[0x08u]);
        LYNX_AFF_FWD_BF_LH(x8, x9, lo, hi);
        LYNX_AFF_FWD_STORE_PAIR(x8, x9, 8, 9);
    }
    {
        LYNX_NEON_GPR_FENCE(tbl);
        const uint8x16_t lo = vld1q_u8(tbl->lo[0x0au]), hi = vld1q_u8(tbl->hi[0x0au]);
        LYNX_AFF_FWD_BF_LH(x10, x11, lo, hi);
        LYNX_AFF_FWD_STORE_PAIR(x10, x11, 10, 11);
    }
    {
        LYNX_NEON_GPR_FENCE(tbl);
        const uint8x16_t lo = vld1q_u8(tbl->lo[0x0cu]), hi = vld1q_u8(tbl->hi[0x0cu]);
        LYNX_AFF_FWD_BF_LH(x12, x13, lo, hi);
        LYNX_AFF_FWD_STORE_PAIR(x12, x13, 12, 13);
    }
    {
        LYNX_NEON_GPR_FENCE(tbl);
        const uint8x16_t lo = vld1q_u8(tbl->lo[0x0eu]), hi = vld1q_u8(tbl->hi[0x0eu]);
        LYNX_AFF_FWD_BF_LH(x14, x15, lo, hi);
        LYNX_AFF_FWD_STORE_PAIR(x14, x15, 14, 15);
    }

    #undef LYNX_AFF_FWD_STORE_PAIR
    #undef LYNX_AFF_FWD_BF0
    #undef LYNX_AFF_FWD_BF_LH
    #undef LYNX_T16_STU
    #undef LYNX_T16_LDU_NN
}

template <bool kXorDiag>
LYNX_NOINLINE void neon_t16_fwd_strip(
    uint8_t* const*       LYNX_RESTRICT y_out,
    const uint8_t* const* LYNX_RESTRICT dx_acc,
    std::size_t                        base_off,
    std::size_t                        strip_len,
    std::size_t                        dx_off) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const Gf8NibbleTables* tbl = &kGf8Tables;
#if defined(__clang__)
    #pragma clang loop unroll(disable)
#endif
    for (std::size_t s = 0u; s < strip_len; s += 16u) {
        neon_t16_fwd_one<kXorDiag>(y_out, dx_acc, base_off + s, dx_off + s, m0f, tbl);
    }
}

inline void neon_t16_tile(const uint8_t* const* data, uint8_t* const* y, uint8_t* const* dx,
                          bool xor_diag, std::size_t off, std::size_t len, std::size_t dx_off) noexcept {
    neon_t16_inv_group_strip<true>(data, y, dx, kT16DataTwNeon[0], off, len, dx_off);
    for (unsigned g = 1; g < 4; ++g) {
        neon_t16_inv_group_strip<false>(data + 16u * g, y, dx, kT16DataTwNeon[g], off, len, dx_off);
    }
    if (xor_diag) neon_t16_fwd_strip<true>(y, dx, off, len, dx_off);
    else neon_t16_fwd_strip<false>(y, nullptr, off, len, 0u);
}

// Copy 1..15 bytes between disjoint rows using two bounded, possibly
// overlapping chunks. The fixed widths keep libc calls out of short stripes.
inline void neon_copy_tail(uint8_t* dst, const uint8_t* src, std::size_t n) noexcept {
    const auto copy_ends = [&](std::size_t width) noexcept {
        std::memcpy(dst, src, width);
        std::memcpy(dst + (n - width), src + (n - width), width);
    };
    if (n >= 8) copy_ends(8);
    else if (n >= 4) copy_ends(4);
    else if (n >= 2) copy_ends(2);
    else *dst = *src;
}

// Stage only the final 1..15 bytes. No partial memcpy calls while the 16
// butterfly vectors are live, and no reads past the end of an input shard.
LYNX_NOINLINE void neon_t16_tail(const uint8_t* const* data, uint8_t* const* y,
                                  uint8_t* const* dx, bool xor_diag,
                                  std::size_t off, std::size_t rem) noexcept {
    alignas(16) uint8_t partial[16][16], result[16][16], diag[16][16];
    const uint8_t* src[16];
    uint8_t* out[16];
    uint8_t* tmp_dx[16];
    for (unsigned u = 0; u < 16; ++u) {
        auto* row = result[u];
        auto* diagonal = diag[u];
        LYNX_FORCE_REG2(row, diagonal);
        out[u] = row;
        tmp_dx[u] = diagonal;
        std::memset(partial[u], 0, 16);
    }
    auto* dx_dst = (dx || xor_diag) ? tmp_dx : nullptr;
    for (unsigned g = 0; g < 4; ++g) {
        for (unsigned u = 0; u < 16; ++u) {
            const auto* p = data[16u * g + u];
            if (p) neon_copy_tail(partial[u], p + off, rem);
            src[u] = p ? partial[u] : nullptr;
        }
        if (g == 0) neon_t16_inv_group_strip<true>(src, out, dx_dst, kT16DataTwNeon[g], 0, 16, 0);
        else neon_t16_inv_group_strip<false>(src, out, dx_dst, kT16DataTwNeon[g], 0, 16, 0);
    }
    if (xor_diag) neon_t16_fwd_strip<true>(out, tmp_dx, 0, 16, 0);
    else neon_t16_fwd_strip<false>(out, nullptr, 0, 16, 0);
    for (unsigned u = 0; u < 16; ++u) {
        neon_copy_tail(y[u] + off, result[u], rem);
        if (dx) neon_copy_tail(dx[u] + off, diag[u], rem);
    }
}

LYNX_NOINLINE void neon_t16_cauchy145_diag_nodx(
    const uint8_t* const data_in[64],
    uint8_t* const       y_out[16],
    std::size_t          bytes) noexcept {
    // Only the diagonal is tile-relative. Reuse the original input and
    // output pointer tables instead of rebasing 80 pointers on every tile.
    constexpr std::size_t tile = 64u;
    alignas(64) uint8_t dx_local[16][tile];
    uint8_t* dx_p[16];
    for (unsigned u = 0; u < 16; ++u) {
        auto* row = dx_local[u];
        LYNX_NEON_GPR_FENCE(row);
        dx_p[u] = row;
    }
    for (std::size_t off = 0; off < bytes; off += tile) {
        const std::size_t len = bytes - off < tile ? bytes - off : tile;
        neon_t16_tile(data_in, y_out, dx_p, true, off, len, 0);
    }
}
} // namespace

LYNX_NOINLINE void t16_cauchy145_neon(
    const uint8_t* const data_in[64],
    uint8_t* const       y_out[16],
    uint8_t* const       dxor_out[16],
    bool                 xor_diag_into_y,
    std::size_t          bytes) noexcept {
    const std::size_t full = bytes & ~std::size_t{15};
    if (xor_diag_into_y && !dxor_out) {
        neon_t16_cauchy145_diag_nodx(data_in, y_out, full);
    } else {
        // At most 16 inputs, 16 outputs and 16 diagonals per group.
        constexpr std::size_t tile = 512u;
        for (std::size_t off = 0; off < full; off += tile) {
            const std::size_t len = full - off < tile ? full - off : tile;
            neon_t16_tile(data_in, y_out, dxor_out, xor_diag_into_y, off, len, off);
        }
    }
    if (full != bytes) neon_t16_tail(data_in, y_out, dxor_out, xor_diag_into_y, full, bytes - full);
}

LYNX_NOINLINE void e16_mul_gamma_aos_neon(
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    alignas(16) static constexpr uint8_t kSb0[16]  = {
        15u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u,
        0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u
    };
    alignas(16) static constexpr uint8_t kSb13[16] = {
        0x80u, 15u, 0x80u, 15u, 0x80u, 0x80u, 0x80u, 0x80u,
        0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u
    };
    const uint8x16_t lo = neon_load_lo(kE16PolyC0), hi = neon_load_hi(kE16PolyC0);
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu), z = vdupq_n_u8(0u);
    const uint8x16_t sb0 = vld1q_u8(kSb0), sb13 = vld1q_u8(kSb13);
    for (std::size_t off = 0u; off + 16u <= bytes; off += 16u) {
        const uint8x16_t a   = vld1q_u8(src + off);
        const uint8x16_t p06 = neon_gf8_mul_vec(a, lo, hi, m0f);
        vst1q_u8(dst + off, veorq_u8(veorq_u8(a, vextq_u8(z, a, 15)), veorq_u8(vqtbl1q_u8(p06, sb0), vqtbl1q_u8(a, sb13))));
    }
}

LYNX_NOINLINE void e16_mul_gamma_inv_aos_neon(
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    alignas(16) static constexpr uint8_t kSh[16] = {
        0u, 0x80u, 0x80u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u
    };
    const uint8x16_t lo = neon_load_lo(kE16Inv07), hi = neon_load_hi(kE16Inv07);
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu), z = vdupq_n_u8(0u), sh = vld1q_u8(kSh);
#if defined(LYNX_ARM_PMULL_LEAF)
    alignas(16) static constexpr uint8_t kIdxLo[16] = {
        7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u,
        0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u
    };
    alignas(16) static constexpr uint8_t kIdxHi[16] = {
        7u, 7u, 7u, 7u, 7u, 7u, 7u, 7u,
        7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u
    };
    constexpr poly64_t kSuffixPoly = static_cast<poly64_t>(UINT64_C(0x0101010101010101));
    const poly64x2_t suffix_vec = vdupq_n_p64(kSuffixPoly);
    const uint8x16_t idx_lo = vld1q_u8(kIdxLo), idx_hi = vld1q_u8(kIdxHi);
    for (std::size_t off = 0u; off + 16u <= bytes; off += 16u) {
        const uint8x16_t a    = vld1q_u8(src + off);
        const poly64x2_t ap   = vreinterpretq_p64_u8(a);
        const uint8x16_t p_lo = vreinterpretq_u8_p128(vmull_p64(vgetq_lane_p64(ap, 0), kSuffixPoly));
        const uint8x16_t p_hi = vreinterpretq_u8_p128(vmull_high_p64(ap, suffix_vec));
        const uint8x16_t x4   = veorq_u8(vqtbl1q_u8(p_lo, idx_lo), vqtbl1q_u8(p_hi, idx_hi));
        vst1q_u8(dst + off, veorq_u8(vextq_u8(x4, z, 1), vqtbl1q_u8(neon_gf8_mul_vec(x4, lo, hi, m0f), sh)));
    }
#else
    for (std::size_t off = 0u; off + 16u <= bytes; off += 16u) {
        const uint8x16_t a  = vld1q_u8(src + off);
        const uint8x16_t x1 = veorq_u8(a,  vextq_u8(a,  z, 8));
        const uint8x16_t x2 = veorq_u8(x1, vextq_u8(x1, z, 4));
        const uint8x16_t x3 = veorq_u8(x2, vextq_u8(x2, z, 2));
        const uint8x16_t x4 = veorq_u8(x3, vextq_u8(x3, z, 1));
        vst1q_u8(dst + off, veorq_u8(vextq_u8(x4, z, 1), vqtbl1q_u8(neon_gf8_mul_vec(x4, lo, hi, m0f), sh)));
    }
#endif
}

LYNX_NOINLINE void e16_coupled_pair_inv_shift_aos_neon(
    const uint8_t* a_src, const uint8_t* b_src,
    const uint8_t* dx_src, const uint8_t* dy_src,
    uint8_t* out_x, uint8_t* out_y, std::size_t bytes) noexcept {
    alignas(16) static constexpr uint8_t kSh[16] = {
        0u, 0x80u, 0u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u,
        0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0u
    };
    const uint8x16_t lo = neon_load_lo(kE16Inv06), hi = neon_load_hi(kE16Inv06);
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu), z = vdupq_n_u8(0u), sh = vld1q_u8(kSh);
    const bool has_diag = (dx_src != nullptr && dy_src != nullptr);
    for (std::size_t off = 0u; off + 16u <= bytes; off += 16u) {
        const uint8x16_t a  = vld1q_u8(a_src + off);
        const uint8x16_t ab = veorq_u8(a, vld1q_u8(b_src + off));
        const uint8x16_t s  = veorq_u8(vextq_u8(ab, z, 1), vqtbl1q_u8(neon_gf8_mul_vec(ab, lo, hi, m0f), sh));
        const uint8x16_t as = veorq_u8(a, s);
        const uint8x16_t x  = veorq_u8(vextq_u8(as, z, 1), vqtbl1q_u8(neon_gf8_mul_vec(as, lo, hi, m0f), sh));
        vst1q_u8(out_x + off, has_diag ? veorq_u8(vld1q_u8(dx_src + off), x) : x);
        vst1q_u8(out_y + off, has_diag ? neon_xor3(vld1q_u8(dy_src + off), x, s) : veorq_u8(x, s));
    }
}

LYNX_NOINLINE void e16_mul_z_inv_aos_neon(
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    alignas(16) static constexpr uint8_t kSh[16] = {
        0u, 0x80u, 0u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u,
        0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0u
    };
    const uint8x16_t lo = neon_load_lo(kE16Inv06), hi = neon_load_hi(kE16Inv06);
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu), z = vdupq_n_u8(0u), sh = vld1q_u8(kSh);
    for (std::size_t off = 0u; off + 16u <= bytes; off += 16u) {
        const uint8x16_t a  = vld1q_u8(src + off);
        vst1q_u8(dst + off, veorq_u8(vextq_u8(a, z, 1), vqtbl1q_u8(neon_gf8_mul_vec(a, lo, hi, m0f), sh)));
    }
}

namespace {

template <unsigned Rows>
LYNX_NOINLINE void lrc_fused16_neon(
    const uint8_t* tables, std::size_t groups, const uint32_t* sizes,
    const uint8_t* const* data, uint8_t* const* local, uint8_t* const* global,
    std::size_t bytes) noexcept {
    using V = uint8x16_t;
    const V zero = vdupq_n_u8(0u);
    const V mask = vdupq_n_u8(15u);
    for (std::size_t i = 0; i < bytes; i += 32u) {
        V lo0 = zero, hi0 = zero, lo1 = zero, hi1 = zero;
        V lo2 = zero, hi2 = zero, lo3 = zero, hi3 = zero;
        std::size_t c = 0;
        for (std::size_t g = 0; g < groups; ++g) {
            V a = zero, b = zero;
            const auto end = c + sizes[g];
            for (; c < end; ++c) {
                V x, y;
                neon_gf16_load_deinterleave(data[c] + i, x, y);
                a = veorq_u8(a, x);
                b = veorq_u8(b, y);
                const V xy = veorq_u8(x, y);
                const auto add = [&](V& lo, V& hi, unsigned r) noexcept {
                    const auto* m = tables + 96u * (c * Rows + r);
                    const V p = neon_gf8_mul_vec(x, vld1q_u8(m), vld1q_u8(m + 16u), mask);
                    const V q = neon_gf8_mul_vec(y, vld1q_u8(m + 32u), vld1q_u8(m + 48u), mask);
                    const V t = neon_gf8_mul_vec(xy, vld1q_u8(m + 64u), vld1q_u8(m + 80u), mask);
                    lo = neon_xor3(lo, p, q);
                    hi = neon_xor3(hi, p, t);
#if defined(__GNUC__) || defined(__clang__)
                    // Retire this row's six tables before loading the next set.
                    __asm__ volatile("" : "+w"(lo), "+w"(hi) : : "memory");
#endif
                };
                add(lo0, hi0, 0u);
                add(lo1, hi1, 1u);
                add(lo2, hi2, 2u);
                if constexpr (Rows == 4u) add(lo3, hi3, 3u);
            }
            neon_gf16_store_interleave(local[g] + i, a, b);
        }
        neon_gf16_store_interleave(global[0] + i, lo0, hi0);
        neon_gf16_store_interleave(global[1] + i, lo1, hi1);
        neon_gf16_store_interleave(global[2] + i, lo2, hi2);
        if constexpr (Rows == 4u) neon_gf16_store_interleave(global[3] + i, lo3, hi3);
    }
}

} // namespace

LYNX_NOINLINE void gf16_lrc_fused_encode_neon(
    const uint16_t* matrix, std::size_t rows, std::size_t groups, const uint32_t* sizes,
    const uint8_t* const* data, uint8_t* const* local, uint8_t* const* global,
    std::size_t bytes, uint8_t* scratch) noexcept {
    std::size_t cols = 0u;
    for (std::size_t g = 0; g < groups; ++g) cols += sizes[g];
    pack_lrc_gf16_tables(matrix, rows, cols, scratch);
    if (rows == 4u) lrc_fused16_neon<4u>(scratch, groups, sizes, data, local, global, bytes);
    else lrc_fused16_neon<3u>(scratch, groups, sizes, data, local, global, bytes);
}

LYNX_NOINLINE void gf16_row1_ws_neon(
    const uint16_t* row, std::size_t cols, const uint8_t* const* inputs,
    uint8_t* dst, std::size_t bytes, uint8_t* scratch) noexcept {
    // Six 16-byte split-nibble tables per column fit in the caller's strip.
    for (std::size_t c = 0; c < cols; ++c) {
        const uint8_t l = static_cast<uint8_t>(row[c]);
        const uint8_t h = static_cast<uint8_t>(row[c] >> 8u);
        auto* m = scratch + 96u * c;
        vst1q_u8(m, neon_load_lo(l));
        vst1q_u8(m + 16, neon_load_hi(l));
        vst1q_u8(m + 32, neon_load_lo(kGf8Tables.x20[h]));
        vst1q_u8(m + 48, neon_load_hi(kGf8Tables.x20[h]));
        vst1q_u8(m + 64, neon_load_lo(l ^ h));
        vst1q_u8(m + 80, neon_load_hi(l ^ h));
    }
    const auto mask = vdupq_n_u8(15u);
    const auto zero = vdupq_n_u8(0);
    for (std::size_t i = 0; i < bytes; i += 128u) {
        auto lo0 = zero, hi0 = zero, lo1 = zero, hi1 = zero;
        auto lo2 = zero, hi2 = zero, lo3 = zero, hi3 = zero;
        for (std::size_t c = 0; c < cols; ++c) {
            const auto* m = scratch + 96u * c;
            const auto add = [&](std::size_t off, uint8x16_t& lo, uint8x16_t& hi) {
                uint8x16_t x, y;
                neon_gf16_load_deinterleave(inputs[c] + off, x, y);
                const auto t = neon_gf8_mul_vec(x, vld1q_u8(m), vld1q_u8(m + 16), mask);
                const auto u = neon_gf8_mul_vec(y, vld1q_u8(m + 32), vld1q_u8(m + 48), mask);
                const auto v = neon_gf8_mul_vec(veorq_u8(x, y), vld1q_u8(m + 64), vld1q_u8(m + 80), mask);
                lo = neon_xor3(lo, t, u);
                hi = neon_xor3(hi, t, v);
#if defined(__GNUC__) || defined(__clang__)
                // Finish the pair before starting another set of shuffles.
                __asm__ volatile("" : "+w"(lo), "+w"(hi));
#endif
            };
            add(i, lo0, hi0);
            add(i + 32u, lo1, hi1);
            add(i + 64u, lo2, hi2);
            add(i + 96u, lo3, hi3);
        }
        neon_gf16_store_interleave(dst + i, lo0, hi0);
        neon_gf16_store_interleave(dst + i + 32u, lo1, hi1);
        neon_gf16_store_interleave(dst + i + 64u, lo2, hi2);
        neon_gf16_store_interleave(dst + i + 96u, lo3, hi3);
    }
}

LYNX_NOINLINE void gf8_lrc_fused_encode_neon(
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
    std::size_t widest = 0u;
    for (std::size_t g = 0u; g < num_groups; ++g) {
        total_k += group_sizes[g];
        if (group_sizes[g] > widest) widest = group_sizes[g];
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
    // Reuse up to eight inputs between the XOR and global passes. Even
    // with four globals and one local, 13 x 2 KiB leaves space for tables.
    const std::size_t strip = widest + rows > 5u ? 2048u : neon_strip_bytes(rows + num_groups);
    for (std::size_t strip_off = 0u; strip_off < bytes; strip_off += strip) {
        const std::size_t len = (bytes - strip_off > strip) ? strip : (bytes - strip_off);
        uint8_t* g_outs[4] = {
            (rows >= 1u) ? (global_out[0] + strip_off) : nullptr,
            (rows >= 2u) ? (global_out[1] + strip_off) : nullptr,
            (rows >= 3u) ? (global_out[2] + strip_off) : nullptr,
            (rows >= 4u) ? (global_out[3] + strip_off) : nullptr,
        };
        std::size_t col = 0u;
        bool acc_glob = accumulate_globals;
        for (std::size_t g = 0u; g < num_groups; ++g) {
            const std::size_t sz = group_sizes[g];
            if (sz == 0u) {
                std::memset(local_out[g] + strip_off, 0, len);
                continue;
            }
            for (std::size_t s = 0u; s < sz; s += 8u) {
                const std::size_t cb = (sz - s > 8u) ? 8u : (sz - s);
                neon_xor_multi_chunk<true>(local_out[g] + strip_off, data_in + col,
                                           cb, len, s > 0u, strip_off);
                if (rows > 0u) {
                    neon_gf8_rows(matrix + col, total_k, rows, cb, data_in + col,
                                  g_outs, strip_off, len, acc_glob);
                }
                col += cb;
                acc_glob = true;
            }
        }
    }
}


namespace {

LYNX_NEON_FORCEINLINE void neon_wire16_transpose_in(
    const uint8_t* src, uint8_t* dst, std::size_t pitch, std::size_t count = 16u) noexcept {
    const auto load = [&](unsigned i) noexcept {
        return i < count ? vld1q_u8(src + 16u * i) : vdupq_n_u8(0);
    };
    uint8x16_t x0 = load(0);
    uint8x16_t x1 = load(1);
    uint8x16_t x2 = load(2);
    uint8x16_t x3 = load(3);
    uint8x16_t x4 = load(4);
    uint8x16_t x5 = load(5);
    uint8x16_t x6 = load(6);
    uint8x16_t x7 = load(7);
    uint8x16_t x8 = load(8);
    uint8x16_t x9 = load(9);
    uint8x16_t x10 = load(10);
    uint8x16_t x11 = load(11);
    uint8x16_t x12 = load(12);
    uint8x16_t x13 = load(13);
    uint8x16_t x14 = load(14);
    uint8x16_t x15 = load(15);
    { const uint8x16_t a = x0, c = x1; x0 = vzip1q_u8(a, c); x1 = vzip2q_u8(a, c); }
    { const uint8x16_t a = x2, c = x3; x2 = vzip1q_u8(a, c); x3 = vzip2q_u8(a, c); }
    { const uint8x16_t a = x4, c = x5; x4 = vzip1q_u8(a, c); x5 = vzip2q_u8(a, c); }
    { const uint8x16_t a = x6, c = x7; x6 = vzip1q_u8(a, c); x7 = vzip2q_u8(a, c); }
    { const uint8x16_t a = x8, c = x9; x8 = vzip1q_u8(a, c); x9 = vzip2q_u8(a, c); }
    { const uint8x16_t a = x10, c = x11; x10 = vzip1q_u8(a, c); x11 = vzip2q_u8(a, c); }
    { const uint8x16_t a = x12, c = x13; x12 = vzip1q_u8(a, c); x13 = vzip2q_u8(a, c); }
    { const uint8x16_t a = x14, c = x15; x14 = vzip1q_u8(a, c); x15 = vzip2q_u8(a, c); }
    { const uint16x8_t a = vreinterpretq_u16_u8(x0), c = vreinterpretq_u16_u8(x2); x0 = vreinterpretq_u8_u16(vzip1q_u16(a, c)); x2 = vreinterpretq_u8_u16(vzip2q_u16(a, c)); }
    { const uint16x8_t a = vreinterpretq_u16_u8(x1), c = vreinterpretq_u16_u8(x3); x1 = vreinterpretq_u8_u16(vzip1q_u16(a, c)); x3 = vreinterpretq_u8_u16(vzip2q_u16(a, c)); }
    { const uint16x8_t a = vreinterpretq_u16_u8(x4), c = vreinterpretq_u16_u8(x6); x4 = vreinterpretq_u8_u16(vzip1q_u16(a, c)); x6 = vreinterpretq_u8_u16(vzip2q_u16(a, c)); }
    { const uint16x8_t a = vreinterpretq_u16_u8(x5), c = vreinterpretq_u16_u8(x7); x5 = vreinterpretq_u8_u16(vzip1q_u16(a, c)); x7 = vreinterpretq_u8_u16(vzip2q_u16(a, c)); }
    { const uint16x8_t a = vreinterpretq_u16_u8(x8), c = vreinterpretq_u16_u8(x10); x8 = vreinterpretq_u8_u16(vzip1q_u16(a, c)); x10 = vreinterpretq_u8_u16(vzip2q_u16(a, c)); }
    { const uint16x8_t a = vreinterpretq_u16_u8(x9), c = vreinterpretq_u16_u8(x11); x9 = vreinterpretq_u8_u16(vzip1q_u16(a, c)); x11 = vreinterpretq_u8_u16(vzip2q_u16(a, c)); }
    { const uint16x8_t a = vreinterpretq_u16_u8(x12), c = vreinterpretq_u16_u8(x14); x12 = vreinterpretq_u8_u16(vzip1q_u16(a, c)); x14 = vreinterpretq_u8_u16(vzip2q_u16(a, c)); }
    { const uint16x8_t a = vreinterpretq_u16_u8(x13), c = vreinterpretq_u16_u8(x15); x13 = vreinterpretq_u8_u16(vzip1q_u16(a, c)); x15 = vreinterpretq_u8_u16(vzip2q_u16(a, c)); }
    { const uint32x4_t a = vreinterpretq_u32_u8(x0), c = vreinterpretq_u32_u8(x4); x0 = vreinterpretq_u8_u32(vzip1q_u32(a, c)); x4 = vreinterpretq_u8_u32(vzip2q_u32(a, c)); }
    { const uint32x4_t a = vreinterpretq_u32_u8(x1), c = vreinterpretq_u32_u8(x5); x1 = vreinterpretq_u8_u32(vzip1q_u32(a, c)); x5 = vreinterpretq_u8_u32(vzip2q_u32(a, c)); }
    { const uint32x4_t a = vreinterpretq_u32_u8(x2), c = vreinterpretq_u32_u8(x6); x2 = vreinterpretq_u8_u32(vzip1q_u32(a, c)); x6 = vreinterpretq_u8_u32(vzip2q_u32(a, c)); }
    { const uint32x4_t a = vreinterpretq_u32_u8(x3), c = vreinterpretq_u32_u8(x7); x3 = vreinterpretq_u8_u32(vzip1q_u32(a, c)); x7 = vreinterpretq_u8_u32(vzip2q_u32(a, c)); }
    { const uint32x4_t a = vreinterpretq_u32_u8(x8), c = vreinterpretq_u32_u8(x12); x8 = vreinterpretq_u8_u32(vzip1q_u32(a, c)); x12 = vreinterpretq_u8_u32(vzip2q_u32(a, c)); }
    { const uint32x4_t a = vreinterpretq_u32_u8(x9), c = vreinterpretq_u32_u8(x13); x9 = vreinterpretq_u8_u32(vzip1q_u32(a, c)); x13 = vreinterpretq_u8_u32(vzip2q_u32(a, c)); }
    { const uint32x4_t a = vreinterpretq_u32_u8(x10), c = vreinterpretq_u32_u8(x14); x10 = vreinterpretq_u8_u32(vzip1q_u32(a, c)); x14 = vreinterpretq_u8_u32(vzip2q_u32(a, c)); }
    { const uint32x4_t a = vreinterpretq_u32_u8(x11), c = vreinterpretq_u32_u8(x15); x11 = vreinterpretq_u8_u32(vzip1q_u32(a, c)); x15 = vreinterpretq_u8_u32(vzip2q_u32(a, c)); }
    { const uint64x2_t a = vreinterpretq_u64_u8(x0), c = vreinterpretq_u64_u8(x8); x0 = vreinterpretq_u8_u64(vzip1q_u64(a, c)); x8 = vreinterpretq_u8_u64(vzip2q_u64(a, c)); }
    { const uint64x2_t a = vreinterpretq_u64_u8(x1), c = vreinterpretq_u64_u8(x9); x1 = vreinterpretq_u8_u64(vzip1q_u64(a, c)); x9 = vreinterpretq_u8_u64(vzip2q_u64(a, c)); }
    { const uint64x2_t a = vreinterpretq_u64_u8(x2), c = vreinterpretq_u64_u8(x10); x2 = vreinterpretq_u8_u64(vzip1q_u64(a, c)); x10 = vreinterpretq_u8_u64(vzip2q_u64(a, c)); }
    { const uint64x2_t a = vreinterpretq_u64_u8(x3), c = vreinterpretq_u64_u8(x11); x3 = vreinterpretq_u8_u64(vzip1q_u64(a, c)); x11 = vreinterpretq_u8_u64(vzip2q_u64(a, c)); }
    { const uint64x2_t a = vreinterpretq_u64_u8(x4), c = vreinterpretq_u64_u8(x12); x4 = vreinterpretq_u8_u64(vzip1q_u64(a, c)); x12 = vreinterpretq_u8_u64(vzip2q_u64(a, c)); }
    { const uint64x2_t a = vreinterpretq_u64_u8(x5), c = vreinterpretq_u64_u8(x13); x5 = vreinterpretq_u8_u64(vzip1q_u64(a, c)); x13 = vreinterpretq_u8_u64(vzip2q_u64(a, c)); }
    { const uint64x2_t a = vreinterpretq_u64_u8(x6), c = vreinterpretq_u64_u8(x14); x6 = vreinterpretq_u8_u64(vzip1q_u64(a, c)); x14 = vreinterpretq_u8_u64(vzip2q_u64(a, c)); }
    { const uint64x2_t a = vreinterpretq_u64_u8(x7), c = vreinterpretq_u64_u8(x15); x7 = vreinterpretq_u8_u64(vzip1q_u64(a, c)); x15 = vreinterpretq_u8_u64(vzip2q_u64(a, c)); }
    x0 = veorq_u8(x0, x8);
    x1 = veorq_u8(x1, x9);
    x2 = veorq_u8(x2, x10);
    x3 = veorq_u8(x3, x11);
    x4 = veorq_u8(x4, x12);
    x5 = veorq_u8(x5, x13);
    x6 = veorq_u8(x6, x14);
    x7 = veorq_u8(x7, x15);
    x0 = veorq_u8(x0, x4);
    x1 = veorq_u8(x1, x5);
    x2 = veorq_u8(x2, x6);
    x3 = veorq_u8(x3, x7);
    x8 = veorq_u8(x8, x12);
    x9 = veorq_u8(x9, x13);
    x10 = veorq_u8(x10, x14);
    x11 = veorq_u8(x11, x15);
    x0 = veorq_u8(x0, x2);
    x1 = veorq_u8(x1, x3);
    x4 = veorq_u8(x4, x6);
    x5 = veorq_u8(x5, x7);
    x8 = veorq_u8(x8, x10);
    x9 = veorq_u8(x9, x11);
    x12 = veorq_u8(x12, x14);
    x13 = veorq_u8(x13, x15);
    x0 = veorq_u8(x0, x1);
    x2 = veorq_u8(x2, x3);
    x4 = veorq_u8(x4, x5);
    x6 = veorq_u8(x6, x7);
    x8 = veorq_u8(x8, x9);
    x10 = veorq_u8(x10, x11);
    x12 = veorq_u8(x12, x13);
    x14 = veorq_u8(x14, x15);
    vst1q_u8(dst + 0u * pitch, x0);
    vst1q_u8(dst + 1u * pitch, x8);
    vst1q_u8(dst + 2u * pitch, x4);
    vst1q_u8(dst + 3u * pitch, x12);
    vst1q_u8(dst + 4u * pitch, x2);
    vst1q_u8(dst + 5u * pitch, x10);
    vst1q_u8(dst + 6u * pitch, x6);
    vst1q_u8(dst + 7u * pitch, x14);
    vst1q_u8(dst + 8u * pitch, x1);
    vst1q_u8(dst + 9u * pitch, x9);
    vst1q_u8(dst + 10u * pitch, x5);
    vst1q_u8(dst + 11u * pitch, x13);
    vst1q_u8(dst + 12u * pitch, x3);
    vst1q_u8(dst + 13u * pitch, x11);
    vst1q_u8(dst + 14u * pitch, x7);
    vst1q_u8(dst + 15u * pitch, x15);
}

LYNX_NEON_FORCEINLINE void neon_wire16_transpose_out(
    const uint8_t* src, uint8_t* dst, std::size_t pitch, std::size_t count = 16u) noexcept {
    uint8x16_t x0 = vld1q_u8(src + 0u * pitch);
    uint8x16_t x1 = vld1q_u8(src + 1u * pitch);
    uint8x16_t x2 = vld1q_u8(src + 2u * pitch);
    uint8x16_t x3 = vld1q_u8(src + 3u * pitch);
    uint8x16_t x4 = vld1q_u8(src + 4u * pitch);
    uint8x16_t x5 = vld1q_u8(src + 5u * pitch);
    uint8x16_t x6 = vld1q_u8(src + 6u * pitch);
    uint8x16_t x7 = vld1q_u8(src + 7u * pitch);
    uint8x16_t x8 = vld1q_u8(src + 8u * pitch);
    uint8x16_t x9 = vld1q_u8(src + 9u * pitch);
    uint8x16_t x10 = vld1q_u8(src + 10u * pitch);
    uint8x16_t x11 = vld1q_u8(src + 11u * pitch);
    uint8x16_t x12 = vld1q_u8(src + 12u * pitch);
    uint8x16_t x13 = vld1q_u8(src + 13u * pitch);
    uint8x16_t x14 = vld1q_u8(src + 14u * pitch);
    uint8x16_t x15 = vld1q_u8(src + 15u * pitch);
    x0 = veorq_u8(x0, x1);
    x2 = veorq_u8(x2, x3);
    x4 = veorq_u8(x4, x5);
    x6 = veorq_u8(x6, x7);
    x8 = veorq_u8(x8, x9);
    x10 = veorq_u8(x10, x11);
    x12 = veorq_u8(x12, x13);
    x14 = veorq_u8(x14, x15);
    x0 = veorq_u8(x0, x2);
    x1 = veorq_u8(x1, x3);
    x4 = veorq_u8(x4, x6);
    x5 = veorq_u8(x5, x7);
    x8 = veorq_u8(x8, x10);
    x9 = veorq_u8(x9, x11);
    x12 = veorq_u8(x12, x14);
    x13 = veorq_u8(x13, x15);
    x0 = veorq_u8(x0, x4);
    x1 = veorq_u8(x1, x5);
    x2 = veorq_u8(x2, x6);
    x3 = veorq_u8(x3, x7);
    x8 = veorq_u8(x8, x12);
    x9 = veorq_u8(x9, x13);
    x10 = veorq_u8(x10, x14);
    x11 = veorq_u8(x11, x15);
    x0 = veorq_u8(x0, x8);
    x1 = veorq_u8(x1, x9);
    x2 = veorq_u8(x2, x10);
    x3 = veorq_u8(x3, x11);
    x4 = veorq_u8(x4, x12);
    x5 = veorq_u8(x5, x13);
    x6 = veorq_u8(x6, x14);
    x7 = veorq_u8(x7, x15);
    { const uint8x16_t a = x0, c = x1; x0 = vzip1q_u8(a, c); x1 = vzip2q_u8(a, c); }
    { const uint8x16_t a = x2, c = x3; x2 = vzip1q_u8(a, c); x3 = vzip2q_u8(a, c); }
    { const uint8x16_t a = x4, c = x5; x4 = vzip1q_u8(a, c); x5 = vzip2q_u8(a, c); }
    { const uint8x16_t a = x6, c = x7; x6 = vzip1q_u8(a, c); x7 = vzip2q_u8(a, c); }
    { const uint8x16_t a = x8, c = x9; x8 = vzip1q_u8(a, c); x9 = vzip2q_u8(a, c); }
    { const uint8x16_t a = x10, c = x11; x10 = vzip1q_u8(a, c); x11 = vzip2q_u8(a, c); }
    { const uint8x16_t a = x12, c = x13; x12 = vzip1q_u8(a, c); x13 = vzip2q_u8(a, c); }
    { const uint8x16_t a = x14, c = x15; x14 = vzip1q_u8(a, c); x15 = vzip2q_u8(a, c); }
    { const uint16x8_t a = vreinterpretq_u16_u8(x0), c = vreinterpretq_u16_u8(x2); x0 = vreinterpretq_u8_u16(vzip1q_u16(a, c)); x2 = vreinterpretq_u8_u16(vzip2q_u16(a, c)); }
    { const uint16x8_t a = vreinterpretq_u16_u8(x1), c = vreinterpretq_u16_u8(x3); x1 = vreinterpretq_u8_u16(vzip1q_u16(a, c)); x3 = vreinterpretq_u8_u16(vzip2q_u16(a, c)); }
    { const uint16x8_t a = vreinterpretq_u16_u8(x4), c = vreinterpretq_u16_u8(x6); x4 = vreinterpretq_u8_u16(vzip1q_u16(a, c)); x6 = vreinterpretq_u8_u16(vzip2q_u16(a, c)); }
    { const uint16x8_t a = vreinterpretq_u16_u8(x5), c = vreinterpretq_u16_u8(x7); x5 = vreinterpretq_u8_u16(vzip1q_u16(a, c)); x7 = vreinterpretq_u8_u16(vzip2q_u16(a, c)); }
    { const uint16x8_t a = vreinterpretq_u16_u8(x8), c = vreinterpretq_u16_u8(x10); x8 = vreinterpretq_u8_u16(vzip1q_u16(a, c)); x10 = vreinterpretq_u8_u16(vzip2q_u16(a, c)); }
    { const uint16x8_t a = vreinterpretq_u16_u8(x9), c = vreinterpretq_u16_u8(x11); x9 = vreinterpretq_u8_u16(vzip1q_u16(a, c)); x11 = vreinterpretq_u8_u16(vzip2q_u16(a, c)); }
    { const uint16x8_t a = vreinterpretq_u16_u8(x12), c = vreinterpretq_u16_u8(x14); x12 = vreinterpretq_u8_u16(vzip1q_u16(a, c)); x14 = vreinterpretq_u8_u16(vzip2q_u16(a, c)); }
    { const uint16x8_t a = vreinterpretq_u16_u8(x13), c = vreinterpretq_u16_u8(x15); x13 = vreinterpretq_u8_u16(vzip1q_u16(a, c)); x15 = vreinterpretq_u8_u16(vzip2q_u16(a, c)); }
    { const uint32x4_t a = vreinterpretq_u32_u8(x0), c = vreinterpretq_u32_u8(x4); x0 = vreinterpretq_u8_u32(vzip1q_u32(a, c)); x4 = vreinterpretq_u8_u32(vzip2q_u32(a, c)); }
    { const uint32x4_t a = vreinterpretq_u32_u8(x1), c = vreinterpretq_u32_u8(x5); x1 = vreinterpretq_u8_u32(vzip1q_u32(a, c)); x5 = vreinterpretq_u8_u32(vzip2q_u32(a, c)); }
    { const uint32x4_t a = vreinterpretq_u32_u8(x2), c = vreinterpretq_u32_u8(x6); x2 = vreinterpretq_u8_u32(vzip1q_u32(a, c)); x6 = vreinterpretq_u8_u32(vzip2q_u32(a, c)); }
    { const uint32x4_t a = vreinterpretq_u32_u8(x3), c = vreinterpretq_u32_u8(x7); x3 = vreinterpretq_u8_u32(vzip1q_u32(a, c)); x7 = vreinterpretq_u8_u32(vzip2q_u32(a, c)); }
    { const uint32x4_t a = vreinterpretq_u32_u8(x8), c = vreinterpretq_u32_u8(x12); x8 = vreinterpretq_u8_u32(vzip1q_u32(a, c)); x12 = vreinterpretq_u8_u32(vzip2q_u32(a, c)); }
    { const uint32x4_t a = vreinterpretq_u32_u8(x9), c = vreinterpretq_u32_u8(x13); x9 = vreinterpretq_u8_u32(vzip1q_u32(a, c)); x13 = vreinterpretq_u8_u32(vzip2q_u32(a, c)); }
    { const uint32x4_t a = vreinterpretq_u32_u8(x10), c = vreinterpretq_u32_u8(x14); x10 = vreinterpretq_u8_u32(vzip1q_u32(a, c)); x14 = vreinterpretq_u8_u32(vzip2q_u32(a, c)); }
    { const uint32x4_t a = vreinterpretq_u32_u8(x11), c = vreinterpretq_u32_u8(x15); x11 = vreinterpretq_u8_u32(vzip1q_u32(a, c)); x15 = vreinterpretq_u8_u32(vzip2q_u32(a, c)); }
    { const uint64x2_t a = vreinterpretq_u64_u8(x0), c = vreinterpretq_u64_u8(x8); x0 = vreinterpretq_u8_u64(vzip1q_u64(a, c)); x8 = vreinterpretq_u8_u64(vzip2q_u64(a, c)); }
    { const uint64x2_t a = vreinterpretq_u64_u8(x1), c = vreinterpretq_u64_u8(x9); x1 = vreinterpretq_u8_u64(vzip1q_u64(a, c)); x9 = vreinterpretq_u8_u64(vzip2q_u64(a, c)); }
    { const uint64x2_t a = vreinterpretq_u64_u8(x2), c = vreinterpretq_u64_u8(x10); x2 = vreinterpretq_u8_u64(vzip1q_u64(a, c)); x10 = vreinterpretq_u8_u64(vzip2q_u64(a, c)); }
    { const uint64x2_t a = vreinterpretq_u64_u8(x3), c = vreinterpretq_u64_u8(x11); x3 = vreinterpretq_u8_u64(vzip1q_u64(a, c)); x11 = vreinterpretq_u8_u64(vzip2q_u64(a, c)); }
    { const uint64x2_t a = vreinterpretq_u64_u8(x4), c = vreinterpretq_u64_u8(x12); x4 = vreinterpretq_u8_u64(vzip1q_u64(a, c)); x12 = vreinterpretq_u8_u64(vzip2q_u64(a, c)); }
    { const uint64x2_t a = vreinterpretq_u64_u8(x5), c = vreinterpretq_u64_u8(x13); x5 = vreinterpretq_u8_u64(vzip1q_u64(a, c)); x13 = vreinterpretq_u8_u64(vzip2q_u64(a, c)); }
    { const uint64x2_t a = vreinterpretq_u64_u8(x6), c = vreinterpretq_u64_u8(x14); x6 = vreinterpretq_u8_u64(vzip1q_u64(a, c)); x14 = vreinterpretq_u8_u64(vzip2q_u64(a, c)); }
    { const uint64x2_t a = vreinterpretq_u64_u8(x7), c = vreinterpretq_u64_u8(x15); x7 = vreinterpretq_u8_u64(vzip1q_u64(a, c)); x15 = vreinterpretq_u8_u64(vzip2q_u64(a, c)); }
    // Each stripe is already a complete Q register, including on a short tile.
    if (count > 0u) vst1q_u8(dst + 0u, x0);
    if (count > 1u) vst1q_u8(dst + 16u, x8);
    if (count > 2u) vst1q_u8(dst + 32u, x4);
    if (count > 3u) vst1q_u8(dst + 48u, x12);
    if (count > 4u) vst1q_u8(dst + 64u, x2);
    if (count > 5u) vst1q_u8(dst + 80u, x10);
    if (count > 6u) vst1q_u8(dst + 96u, x6);
    if (count > 7u) vst1q_u8(dst + 112u, x14);
    if (count > 8u) vst1q_u8(dst + 128u, x1);
    if (count > 9u) vst1q_u8(dst + 144u, x9);
    if (count > 10u) vst1q_u8(dst + 160u, x5);
    if (count > 11u) vst1q_u8(dst + 176u, x13);
    if (count > 12u) vst1q_u8(dst + 192u, x3);
    if (count > 13u) vst1q_u8(dst + 208u, x11);
    if (count > 14u) vst1q_u8(dst + 224u, x7);
    if (count > 15u) vst1q_u8(dst + 240u, x15);
}

LYNX_NOINLINE void neon_wire16_transpose_in_tail(
    const uint8_t* cell, uint8_t* wcell, std::size_t pitch, std::size_t rem) noexcept {
    neon_wire16_transpose_in(cell, wcell, pitch, rem);
}

LYNX_NOINLINE void neon_wire16_transpose_out_tail(
    const uint8_t* wcell, uint8_t* cell, std::size_t pitch, std::size_t rem) noexcept {
    neon_wire16_transpose_out(wcell, cell, pitch, rem);
}

LYNX_NOINLINE void neon_wire16_step(
    uint32_t       dim,
    const uint8_t* B,
    const uint8_t* x,
    const uint8_t* rhs,
    uint8_t*       out,
    const uint8_t* extra) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    auto init_cell = [&](std::size_t cell_idx) noexcept -> uint8x16_t {
        const std::size_t off = cell_idx * 16u;
        uint8x16_t v = (rhs != nullptr) ? vld1q_u8(rhs + off) : vdupq_n_u8(0u);
        if (extra != nullptr) v = veorq_u8(v, vld1q_u8(extra + off));
        return v;
    };
    const auto muladd = [](uint8x16_t& acc, uint8x16_t lo, uint8x16_t hi,
                           uint8x16_t xl, uint8x16_t xh) noexcept LYNX_NEON_ALWAYS_INLINE {
        acc = neon_xor3(acc, vqtbl1q_u8(lo, xl), vqtbl1q_u8(hi, xh));
    };

    // The 2 x 4 tile carries eight accumulators and eight nibble vectors.
    // Avoid duplicating the latter and their lookup tables across k.
    for (uint32_t j = 0u; j < dim; j += 4u) {
        const uint32_t c_cnt = (dim - j >= 4u) ? 4u : (dim - j);
        for (uint32_t i = 0u; i < dim; i += 2u) {
            const uint32_t r_cnt = (dim - i >= 2u) ? 2u : 1u;
            const std::size_t r0_base = static_cast<std::size_t>(i) * dim + j;
            const std::size_t r1_base = static_cast<std::size_t>(i + 1u) * dim + j;

            if (r_cnt == 2u && c_cnt == 4u) {
                uint8x16_t y00 = init_cell(r0_base + 0u), y01 = init_cell(r0_base + 1u);
                uint8x16_t y02 = init_cell(r0_base + 2u), y03 = init_cell(r0_base + 3u);
                uint8x16_t y10 = init_cell(r1_base + 0u), y11 = init_cell(r1_base + 1u);
                uint8x16_t y12 = init_cell(r1_base + 2u), y13 = init_cell(r1_base + 3u);

#if defined(__clang__)
                #pragma clang loop unroll(disable)
#elif defined(__GNUC__)
                #pragma GCC unroll 1
#endif
                for (uint32_t k = 0u; k < dim; ++k) {
                    const uint8_t b0 = B[i * dim + k];
                    const uint8_t b1 = B[(i + 1u) * dim + k];
                    if ((b0 | b1) == 0u) continue;
                    const std::size_t x_base = static_cast<std::size_t>(j) * dim + k;
                    const uint8x16_t xv0 = vld1q_u8(x + (x_base + 0u * dim) * 16u);
                    const uint8x16_t xv1 = vld1q_u8(x + (x_base + 1u * dim) * 16u);
                    const uint8x16_t xv2 = vld1q_u8(x + (x_base + 2u * dim) * 16u);
                    const uint8x16_t xv3 = vld1q_u8(x + (x_base + 3u * dim) * 16u);
                    const uint8x16_t xl0 = vandq_u8(xv0, m0f), xh0 = vshrq_n_u8(xv0, 4);
                    const uint8x16_t xl1 = vandq_u8(xv1, m0f), xh1 = vshrq_n_u8(xv1, 4);
                    const uint8x16_t xl2 = vandq_u8(xv2, m0f), xh2 = vshrq_n_u8(xv2, 4);
                    const uint8x16_t xl3 = vandq_u8(xv3, m0f), xh3 = vshrq_n_u8(xv3, 4);
                    if (b0 != 0u) {
                        const uint8x16_t lo = neon_load_lo(b0), hi = neon_load_hi(b0);
                        muladd(y00, lo, hi, xl0, xh0);
                        muladd(y01, lo, hi, xl1, xh1);
                        muladd(y02, lo, hi, xl2, xh2);
                        muladd(y03, lo, hi, xl3, xh3);
                    }
                    if (b1 != 0u) {
                        const uint8x16_t lo = neon_load_lo(b1), hi = neon_load_hi(b1);
                        muladd(y10, lo, hi, xl0, xh0);
                        muladd(y11, lo, hi, xl1, xh1);
                        muladd(y12, lo, hi, xl2, xh2);
                        muladd(y13, lo, hi, xl3, xh3);
                    }
                }
                vst1q_u8(out + (r0_base + 0u) * 16u, y00);
                vst1q_u8(out + (r0_base + 1u) * 16u, y01);
                vst1q_u8(out + (r0_base + 2u) * 16u, y02);
                vst1q_u8(out + (r0_base + 3u) * 16u, y03);
                vst1q_u8(out + (r1_base + 0u) * 16u, y10);
                vst1q_u8(out + (r1_base + 1u) * 16u, y11);
                vst1q_u8(out + (r1_base + 2u) * 16u, y12);
                vst1q_u8(out + (r1_base + 3u) * 16u, y13);
            } else {
                uint8x16_t y00 = init_cell(r0_base + 0u);
                uint8x16_t y01 = (c_cnt > 1u) ? init_cell(r0_base + 1u) : vdupq_n_u8(0u);
                uint8x16_t y02 = (c_cnt > 2u) ? init_cell(r0_base + 2u) : vdupq_n_u8(0u);
                uint8x16_t y03 = (c_cnt > 3u) ? init_cell(r0_base + 3u) : vdupq_n_u8(0u);
                uint8x16_t y10 = (r_cnt > 1u) ? init_cell(r1_base + 0u) : vdupq_n_u8(0u);
                uint8x16_t y11 = (r_cnt > 1u && c_cnt > 1u) ? init_cell(r1_base + 1u) : vdupq_n_u8(0u);
                uint8x16_t y12 = (r_cnt > 1u && c_cnt > 2u) ? init_cell(r1_base + 2u) : vdupq_n_u8(0u);
                uint8x16_t y13 = (r_cnt > 1u && c_cnt > 3u) ? init_cell(r1_base + 3u) : vdupq_n_u8(0u);

#if defined(__clang__)
                #pragma clang loop unroll(disable)
#elif defined(__GNUC__)
                #pragma GCC unroll 1
#endif
                for (uint32_t k = 0u; k < dim; ++k) {
                    const uint8_t b0 = B[i * dim + k];
                    const uint8_t b1 = (r_cnt > 1u) ? B[(i + 1u) * dim + k] : 0u;
                    if ((b0 | b1) == 0u) continue;
                    const std::size_t x_base = static_cast<std::size_t>(j) * dim + k;
                    const uint8x16_t xv0 = vld1q_u8(x + (x_base + 0u * dim) * 16u);
                    const uint8x16_t xv1 = (c_cnt > 1u) ? vld1q_u8(x + (x_base + 1u * dim) * 16u) : vdupq_n_u8(0u);
                    const uint8x16_t xv2 = (c_cnt > 2u) ? vld1q_u8(x + (x_base + 2u * dim) * 16u) : vdupq_n_u8(0u);
                    const uint8x16_t xv3 = (c_cnt > 3u) ? vld1q_u8(x + (x_base + 3u * dim) * 16u) : vdupq_n_u8(0u);
                    const uint8x16_t xl0 = vandq_u8(xv0, m0f), xh0 = vshrq_n_u8(xv0, 4);
                    const uint8x16_t xl1 = vandq_u8(xv1, m0f), xh1 = vshrq_n_u8(xv1, 4);
                    const uint8x16_t xl2 = vandq_u8(xv2, m0f), xh2 = vshrq_n_u8(xv2, 4);
                    const uint8x16_t xl3 = vandq_u8(xv3, m0f), xh3 = vshrq_n_u8(xv3, 4);
                    if (b0 != 0u) {
                        const uint8x16_t lo = neon_load_lo(b0), hi = neon_load_hi(b0);
                        muladd(y00, lo, hi, xl0, xh0);
                        if (c_cnt > 1u) muladd(y01, lo, hi, xl1, xh1);
                        if (c_cnt > 2u) muladd(y02, lo, hi, xl2, xh2);
                        if (c_cnt > 3u) muladd(y03, lo, hi, xl3, xh3);
                    }
                    if (b1 != 0u) {
                        const uint8x16_t lo = neon_load_lo(b1), hi = neon_load_hi(b1);
                        muladd(y10, lo, hi, xl0, xh0);
                        if (c_cnt > 1u) muladd(y11, lo, hi, xl1, xh1);
                        if (c_cnt > 2u) muladd(y12, lo, hi, xl2, xh2);
                        if (c_cnt > 3u) muladd(y13, lo, hi, xl3, xh3);
                    }
                }
                vst1q_u8(out + (r0_base + 0u) * 16u, y00);
                if (c_cnt > 1u) vst1q_u8(out + (r0_base + 1u) * 16u, y01);
                if (c_cnt > 2u) vst1q_u8(out + (r0_base + 2u) * 16u, y02);
                if (c_cnt > 3u) vst1q_u8(out + (r0_base + 3u) * 16u, y03);
                if (r_cnt > 1u) {
                    vst1q_u8(out + (r1_base + 0u) * 16u, y10);
                    if (c_cnt > 1u) vst1q_u8(out + (r1_base + 1u) * 16u, y11);
                    if (c_cnt > 2u) vst1q_u8(out + (r1_base + 2u) * 16u, y12);
                    if (c_cnt > 3u) vst1q_u8(out + (r1_base + 3u) * 16u, y13);
                }
            }
        }
    }
}

LYNX_NOINLINE void neon_wire16_dense(
    uint32_t       dim2,
    const uint8_t* mat,
    const uint8_t* src,
    uint8_t*       out) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    uint32_t r = 0u;
    for (; r + 8u <= dim2; r += 8u) {
        uint8x16_t y0 = vdupq_n_u8(0u), y1 = vdupq_n_u8(0u), y2 = vdupq_n_u8(0u), y3 = vdupq_n_u8(0u);
        uint8x16_t y4 = vdupq_n_u8(0u), y5 = vdupq_n_u8(0u), y6 = vdupq_n_u8(0u), y7 = vdupq_n_u8(0u);
        for (uint32_t c = 0u; c < dim2; ++c) {
            const uint8x16_t xv = vld1q_u8(src + static_cast<std::size_t>(c) * 16u);
            const uint8x16_t xl = vandq_u8(xv, m0f), xh = vshrq_n_u8(xv, 4);
            const uint8_t m0 = mat[static_cast<std::size_t>(r) * dim2 + c];
            const uint8_t m1 = mat[static_cast<std::size_t>(r + 1u) * dim2 + c];
            const uint8_t m2 = mat[static_cast<std::size_t>(r + 2u) * dim2 + c];
            const uint8_t m3 = mat[static_cast<std::size_t>(r + 3u) * dim2 + c];
            const uint8_t m4 = mat[static_cast<std::size_t>(r + 4u) * dim2 + c];
            const uint8_t m5 = mat[static_cast<std::size_t>(r + 5u) * dim2 + c];
            const uint8_t m6 = mat[static_cast<std::size_t>(r + 6u) * dim2 + c];
            const uint8_t m7 = mat[static_cast<std::size_t>(r + 7u) * dim2 + c];
            if (m0) y0 = neon_xor3(y0, vqtbl1q_u8(neon_load_lo(m0), xl), vqtbl1q_u8(neon_load_hi(m0), xh));
            if (m1) y1 = neon_xor3(y1, vqtbl1q_u8(neon_load_lo(m1), xl), vqtbl1q_u8(neon_load_hi(m1), xh));
            if (m2) y2 = neon_xor3(y2, vqtbl1q_u8(neon_load_lo(m2), xl), vqtbl1q_u8(neon_load_hi(m2), xh));
            if (m3) y3 = neon_xor3(y3, vqtbl1q_u8(neon_load_lo(m3), xl), vqtbl1q_u8(neon_load_hi(m3), xh));
            if (m4) y4 = neon_xor3(y4, vqtbl1q_u8(neon_load_lo(m4), xl), vqtbl1q_u8(neon_load_hi(m4), xh));
            if (m5) y5 = neon_xor3(y5, vqtbl1q_u8(neon_load_lo(m5), xl), vqtbl1q_u8(neon_load_hi(m5), xh));
            if (m6) y6 = neon_xor3(y6, vqtbl1q_u8(neon_load_lo(m6), xl), vqtbl1q_u8(neon_load_hi(m6), xh));
            if (m7) y7 = neon_xor3(y7, vqtbl1q_u8(neon_load_lo(m7), xl), vqtbl1q_u8(neon_load_hi(m7), xh));
        }
        vst1q_u8(out + static_cast<std::size_t>(r) * 16u, y0);
        vst1q_u8(out + static_cast<std::size_t>(r + 1u) * 16u, y1);
        vst1q_u8(out + static_cast<std::size_t>(r + 2u) * 16u, y2);
        vst1q_u8(out + static_cast<std::size_t>(r + 3u) * 16u, y3);
        vst1q_u8(out + static_cast<std::size_t>(r + 4u) * 16u, y4);
        vst1q_u8(out + static_cast<std::size_t>(r + 5u) * 16u, y5);
        vst1q_u8(out + static_cast<std::size_t>(r + 6u) * 16u, y6);
        vst1q_u8(out + static_cast<std::size_t>(r + 7u) * 16u, y7);
    }
    for (; r < dim2; ++r) {
        uint8x16_t y0 = vdupq_n_u8(0u);
        for (uint32_t c = 0u; c < dim2; ++c) {
            const uint8_t m0 = mat[static_cast<std::size_t>(r) * dim2 + c];
            if (!m0) continue;
            const uint8x16_t xv = vld1q_u8(src + static_cast<std::size_t>(c) * 16u);
            y0 = veorq_u8(y0, neon_gf8_mul_vec(xv, neon_load_lo(m0), neon_load_hi(m0), m0f));
        }
        vst1q_u8(out + static_cast<std::size_t>(r) * 16u, y0);
    }
}

} // namespace

LYNX_NOINLINE void e16_xor_mul_gamma_pow_aos_neon(
    uint32_t       exp_pow,
    const uint8_t* src,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    const uint8x16_t lo06 = neon_load_lo(0x06u), hi06 = neon_load_hi(0x06u);
    const uint8x16_t lo07 = neon_load_lo(0x07u), hi07 = neon_load_hi(0x07u);
    const uint8x16_t m0f  = vdupq_n_u8(0x0Fu), z = vdupq_n_u8(0u);
    for (std::size_t off = 0u; off + 16u <= bytes; off += 16u) {
        const uint8x16_t x = vld1q_u8(src + off);
        const uint8x16_t d = vld1q_u8(dst + off);
        uint8x16_t g;
        if (exp_pow == 2u) {
            const uint8x16_t v = vextq_u8(x, z, 14);
            g = veorq_u8(x, veorq_u8(vextq_u8(z, x, 14),
                veorq_u8(veorq_u8(vextq_u8(z, v, 13), vextq_u8(z, v, 15)),
                         neon_gf8_mul_vec(v, lo06, hi06, m0f))));
        } else if (exp_pow == 4u) {
            const uint8x16_t v = vextq_u8(x, z, 12);
            g = veorq_u8(x, veorq_u8(vextq_u8(z, x, 12),
                veorq_u8(veorq_u8(vextq_u8(z, v, 13), vextq_u8(z, v, 15)),
                         neon_gf8_mul_vec(v, lo06, hi06, m0f))));
        } else if (exp_pow == 8u) {
            const uint8x16_t v = vextq_u8(x, z, 8);
            g = veorq_u8(x, veorq_u8(vextq_u8(z, x, 8),
                veorq_u8(veorq_u8(vextq_u8(z, v, 13), vextq_u8(z, v, 15)),
                         neon_gf8_mul_vec(v, lo06, hi06, m0f))));
        } else {
            const uint8x16_t v31 = veorq_u8(vextq_u8(x, z, 13), vextq_u8(x, z, 15));
            const uint8x16_t sx  = veorq_u8(vextq_u8(z, x, 13), vextq_u8(z, x, 15));
            const uint8x16_t sv  = veorq_u8(vextq_u8(z, v31, 13), vextq_u8(z, v31, 15));
            g = veorq_u8(veorq_u8(sx, sv),
                veorq_u8(neon_gf8_mul_vec(v31, lo06, hi06, m0f),
                         neon_gf8_mul_vec(x,   lo07, hi07, m0f)));
        }
        vst1q_u8(dst + off, veorq_u8(d, g));
    }
}

LYNX_NOINLINE void t16_wire_reciprocal_neon(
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
                    neon_wire16_transpose_in(cell, wcell, pitch);
                } else {
                    neon_wire16_transpose_in_tail(cell, wcell, pitch, rem);
                }
            }
        }
        for (uint32_t h = 1u; h <= 15u; ++h) {
            const uint8_t* x_in = (h == 1u) ? work : (p + ((h - 1u) & 1u) * pitch);
            neon_wire16_step(dim, B, x_in, work + h * pitch, p + (h & 1u) * pitch, nullptr);
        }
        neon_wire16_dense(dim2, inv, p + pitch, last);
        neon_wire16_step(dim, B, last, nullptr, p + pitch, nullptr);
        {
            const Gf8NibbleTables* tbl07 = &kGf8Tables;
            LYNX_NEON_GPR_FENCE(tbl07);
            const uint8x16_t lo07 = vld1q_u8(tbl07->lo[0x07u]), hi07 = vld1q_u8(tbl07->hi[0x07u]);
            const uint8x16_t m0f  = vdupq_n_u8(0x0Fu);
            for (std::size_t k = 0u; k < active_bytes; k += 16u) {
                const uint8x16_t wk = vld1q_u8(work + k);
                const uint8x16_t pk = vld1q_u8(p + pitch + k);
                vst1q_u8(work + k, veorq_u8(wk, neon_gf8_mul_vec(pk, lo07, hi07, m0f)));
            }
        }
        for (uint32_t h = 1u; h < 15u; ++h) {
            const uint8_t* ext = (h == 2u || h == 3u) ? (p + pitch) : nullptr;
            neon_wire16_step(dim, B, work + (h - 1u) * pitch, work + h * pitch, work + h * pitch, ext);
        }
        std::memcpy(work + 15u * pitch, last, active_bytes);
        for (uint32_t i = 0u; i < dim; ++i) {
            for (uint32_t j = 0u; j < dim; ++j) {
                uint8_t* cell = D_aos + (static_cast<std::size_t>(i) * m_stride + j) * tile_bytes + byte_off;
                const uint8_t* wcell = work + static_cast<std::size_t>(i * dim + j) * 16u;
                if (rem == 16u) {
                    neon_wire16_transpose_out(wcell, cell, pitch);
                } else {
                    neon_wire16_transpose_out_tail(wcell, cell, pitch, rem);
                }
            }
        }
    }
}

#undef LYNX_NEON_GPR_FENCE
#undef LYNX_NEON_FORCEINLINE

#if defined(LYNX_ARM_SHA3_LEAF)
} // namespace arm_sha3
#elif defined(LYNX_ARM_PMULL_LEAF)
} // namespace arm_pmull
#endif
} // namespace lynx_internal

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__) && (defined(LYNX_ARM_SHA3_LEAF) || defined(LYNX_ARM_PMULL_LEAF))
#pragma clang attribute pop
#endif
#endif /* __aarch64__ || _M_ARM64 */
