/*
 * kernels_neon.cpp — Isolated ARM64 NEON SIMD Kernel Leaf.
 * Uses strictly ARMv8.0-A AdvSIMD (vqtbl1q_u8, veorq_u8, vld2q_u8, vst2q_u8,
 * vld4q_u8, vst4q_u8, vzip1q/vzip2q); zero unguarded ARMv8.2+ EOR3/SHA3/SVE,
 * zero COMDATs, zero .init_array.
 */

#include "core/lynx_internal.hpp"

#include <arm_neon.h>
#include <cstring>

namespace lynx_internal {

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define LYNX_NEON_FORCEINLINE __attribute__((always_inline)) inline
#else
#define LYNX_NEON_FORCEINLINE inline
#endif

inline uint8_t neon_gf8_scalar_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        kGf8Tables.lo[c][x & 0x0Fu] ^ kGf8Tables.hi[c][x >> 4u]);
}

inline uint16_t neon_gf16_mul_u16(uint16_t a, uint16_t b) noexcept {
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

inline uint16_t neon_gf16_x2000(uint16_t a) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((a >> 8u) & 0xFFu);
    const uint8_t lo = kGf8Tables.x20[kGf8Tables.x20[a1]];
    const uint8_t hi = kGf8Tables.x20[static_cast<uint8_t>(a0 ^ a1)];
    return static_cast<uint16_t>(
        static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8u));
}

inline uint16_t neon_load_u16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

inline void neon_store_u16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

inline uint8x16_t neon_load_lo(uint8_t c) noexcept {
    return vld1q_u8(kGf8Tables.lo[c]);
}

inline uint8x16_t neon_load_hi(uint8_t c) noexcept {
    return vld1q_u8(kGf8Tables.hi[c]);
}

inline uint8x16_t neon_gf8_mul_vec(
    uint8x16_t x,
    uint8x16_t lo_tbl,
    uint8x16_t hi_tbl,
    uint8x16_t mask_0f) noexcept {
    const uint8x16_t lo = vandq_u8(x, mask_0f);
    const uint8x16_t hi = vshrq_n_u8(x, 4);
    return veorq_u8(vqtbl1q_u8(lo_tbl, lo), vqtbl1q_u8(hi_tbl, hi));
}

inline uint8x16_t neon_gf8_mul_nib(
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

inline void neon_xor_multi_chunk(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    std::size_t           cnt,
    std::size_t           len,
    bool                  acc) noexcept {
    std::size_t i = 0u;
    if (cnt == 8u) {
        const uint8_t* const s0 = srcs[0]; const uint8_t* const s1 = srcs[1];
        const uint8_t* const s2 = srcs[2]; const uint8_t* const s3 = srcs[3];
        const uint8_t* const s4 = srcs[4]; const uint8_t* const s5 = srcs[5];
        const uint8_t* const s6 = srcs[6]; const uint8_t* const s7 = srcs[7];
        for (; i + 32u <= len; i += 32u) {
            uint8x16_t v0 = veorq_u8(vld1q_u8(s0 + i), vld1q_u8(s1 + i));
            uint8x16_t v1 = veorq_u8(vld1q_u8(s0 + i + 16u), vld1q_u8(s1 + i + 16u));
            v0 = veorq_u8(v0, veorq_u8(vld1q_u8(s2 + i), vld1q_u8(s3 + i)));
            v1 = veorq_u8(v1, veorq_u8(vld1q_u8(s2 + i + 16u), vld1q_u8(s3 + i + 16u)));
            v0 = veorq_u8(v0, veorq_u8(vld1q_u8(s4 + i), vld1q_u8(s5 + i)));
            v1 = veorq_u8(v1, veorq_u8(vld1q_u8(s4 + i + 16u), vld1q_u8(s5 + i + 16u)));
            v0 = veorq_u8(v0, veorq_u8(vld1q_u8(s6 + i), vld1q_u8(s7 + i)));
            v1 = veorq_u8(v1, veorq_u8(vld1q_u8(s6 + i + 16u), vld1q_u8(s7 + i + 16u)));
            if (acc) {
                v0 = veorq_u8(v0, vld1q_u8(dst + i));
                v1 = veorq_u8(v1, vld1q_u8(dst + i + 16u));
            }
            vst1q_u8(dst + i, v0);
            vst1q_u8(dst + i + 16u, v1);
        }
    }
    for (; i + 16u <= len; i += 16u) {
        uint8x16_t v = acc ? vld1q_u8(dst + i) : vld1q_u8(srcs[0] + i);
        for (std::size_t k = acc ? 0u : 1u; k < cnt; ++k) {
            v = veorq_u8(v, vld1q_u8(srcs[k] + i));
        }
        vst1q_u8(dst + i, v);
    }
    for (; i < len; ++i) {
        uint8_t v = acc ? dst[i] : srcs[0][i];
        for (std::size_t k = acc ? 0u : 1u; k < cnt; ++k) {
            v = static_cast<uint8_t>(v ^ srcs[k][i]);
        }
        dst[i] = v;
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
    for (; i + 16u <= len; i += 16u) {
        const uint8x16_t x0  = vld1q_u8(s0 + i);
        const uint8x16_t x0l = vandq_u8(x0, mask_0f);
        const uint8x16_t x0h = vshrq_n_u8(x0, 4);
        const uint8x16_t x1  = vld1q_u8(s1 + i);
        const uint8x16_t x1l = vandq_u8(x1, mask_0f);
        const uint8x16_t x1h = vshrq_n_u8(x1, 4);

        uint8x16_t a0 = veorq_u8(neon_gf8_mul_nib(x0l, x0h, l00, h00), neon_gf8_mul_nib(x1l, x1h, l01, h01));
        if (Acc) a0 = veorq_u8(a0, vld1q_u8(o0 + i));
        vst1q_u8(o0 + i, a0);

        uint8x16_t a1 = veorq_u8(neon_gf8_mul_nib(x0l, x0h, l10, h10), neon_gf8_mul_nib(x1l, x1h, l11, h11));
        if (Acc) a1 = veorq_u8(a1, vld1q_u8(o1 + i));
        vst1q_u8(o1 + i, a1);

        uint8x16_t a2 = veorq_u8(neon_gf8_mul_nib(x0l, x0h, l20, h20), neon_gf8_mul_nib(x1l, x1h, l21, h21));
        if (Acc) a2 = veorq_u8(a2, vld1q_u8(o2 + i));
        vst1q_u8(o2 + i, a2);

        uint8x16_t a3 = veorq_u8(neon_gf8_mul_nib(x0l, x0h, l30, h30), neon_gf8_mul_nib(x1l, x1h, l31, h31));
        if (Acc) a3 = veorq_u8(a3, vld1q_u8(o3 + i));
        vst1q_u8(o3 + i, a3);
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

inline void neon_gf8_tile_small(
    uint8_t* const*       outs,
    std::size_t           rb,
    const uint8_t* const* srcs,
    std::size_t           cb,
    const uint8_t         cm[4][2],
    std::size_t           len,
    bool                  acc) noexcept {
    if (rb == 0u || cb == 0u || len == 0u) return;
    if (rb == 4u && cb == 2u) {
        if (acc) neon_gf8_tile_4x2_impl<true>(outs, srcs, cm, len);
        else     neon_gf8_tile_4x2_impl<false>(outs, srcs, cm, len);
        return;
    }
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8_t* const s0 = srcs[0];
    const uint8_t* const s1 = (cb > 1u) ? srcs[1] : nullptr;
    uint8x16_t lo0[4], hi0[4], lo1[4], hi1[4];
    for (std::size_t r = 0u; r < rb; ++r) {
        lo0[r] = neon_load_lo(cm[r][0]); hi0[r] = neon_load_hi(cm[r][0]);
        if (cb > 1u) { lo1[r] = neon_load_lo(cm[r][1]); hi1[r] = neon_load_hi(cm[r][1]); }
    }
    std::size_t i = 0u;
    for (; i + 16u <= len; i += 16u) {
        const uint8x16_t x0  = vld1q_u8(s0 + i);
        const uint8x16_t x0l = vandq_u8(x0, mask_0f);
        const uint8x16_t x0h = vshrq_n_u8(x0, 4);
        uint8x16_t x1l = vdupq_n_u8(0u), x1h = vdupq_n_u8(0u);
        if (cb > 1u) {
            const uint8x16_t x1 = vld1q_u8(s1 + i);
            x1l = vandq_u8(x1, mask_0f);
            x1h = vshrq_n_u8(x1, 4);
        }
        for (std::size_t r = 0u; r < rb; ++r) {
            uint8x16_t a = neon_gf8_mul_nib(x0l, x0h, lo0[r], hi0[r]);
            if (cb > 1u) a = veorq_u8(a, neon_gf8_mul_nib(x1l, x1h, lo1[r], hi1[r]));
            if (acc) a = veorq_u8(a, vld1q_u8(outs[r] + i));
            vst1q_u8(outs[r] + i, a);
        }
    }
    for (; i < len; ++i) {
        const uint8_t b0 = s0[i];
        const uint8_t b1 = (cb > 1u) ? s1[i] : 0u;
        for (std::size_t r = 0u; r < rb; ++r) {
            uint8_t v = neon_gf8_scalar_byte(cm[r][0], b0);
            if (cb > 1u) v = static_cast<uint8_t>(v ^ neon_gf8_scalar_byte(cm[r][1], b1));
            outs[r][i] = acc ? static_cast<uint8_t>(outs[r][i] ^ v) : v;
        }
    }
}

inline void neon_gf8_lincomb_chunk(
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
        neon_xor_multi_chunk(dst, srcs, cnt, len, acc);
        return;
    }
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    uint8x16_t lo[4], hi[4];
    for (std::size_t k = 0u; k < cnt; ++k) {
        lo[k] = neon_load_lo(cf[k]);
        hi[k] = neon_load_hi(cf[k]);
    }
    std::size_t i = 0u;
    for (; i + 16u <= len; i += 16u) {
        uint8x16_t v = acc ? vld1q_u8(dst + i) : neon_gf8_mul_vec(vld1q_u8(srcs[0] + i), lo[0], hi[0], mask_0f);
        for (std::size_t k = acc ? 0u : 1u; k < cnt; ++k) {
            v = veorq_u8(v, neon_gf8_mul_vec(vld1q_u8(srcs[k] + i), lo[k], hi[k], mask_0f));
        }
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
    acc_lo = veorq_u8(acc_lo, veorq_u8(t0, t1));
    acc_hi = veorq_u8(acc_hi, veorq_u8(t2, t0));
}

LYNX_NEON_FORCEINLINE void neon_gf32_acc_vec(
    uint8x16_t& a0,
    uint8x16_t& a1,
    uint8x16_t& a2,
    uint8x16_t& a3,
    uint8x16_t  x0,
    uint8x16_t  x1,
    uint8x16_t  x2,
    uint8x16_t  x3,
    uint32_t    cf,
    uint8x16_t  mask_0f) noexcept {
    if (cf == 0u) return;
    if (cf == 1u) {
        a0 = veorq_u8(a0, x0);
        a1 = veorq_u8(a1, x1);
        a2 = veorq_u8(a2, x2);
        a3 = veorq_u8(a3, x3);
        return;
    }
    const uint16_t k0  = static_cast<uint16_t>(cf & 0xFFFFu);
    const uint16_t k1  = static_cast<uint16_t>((cf >> 16u) & 0xFFFFu);
    const uint16_t k1x = neon_gf16_x2000(k1);
    const uint16_t k01 = static_cast<uint16_t>(k0 ^ k1);

    if (k0 != 0u) {
        uint8x16_t t0l = vdupq_n_u8(0u), t0h = vdupq_n_u8(0u);
        neon_gf16_acc_vec(t0l, t0h, x0, x1, veorq_u8(x0, x1), k0, mask_0f);
        a0 = veorq_u8(a0, t0l);
        a1 = veorq_u8(a1, t0h);
        a2 = veorq_u8(a2, t0l);
        a3 = veorq_u8(a3, t0h);
    }
    if (k1x != 0u) {
        neon_gf16_acc_vec(a0, a1, x2, x3, veorq_u8(x2, x3), k1x, mask_0f);
    }
    if (k01 != 0u) {
        const uint8x16_t sx0 = veorq_u8(x0, x2);
        const uint8x16_t sx1 = veorq_u8(x1, x3);
        neon_gf16_acc_vec(a2, a3, sx0, sx1, veorq_u8(sx0, sx1), k01, mask_0f);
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
    for (std::size_t off = 0u; off < bytes; off += kNeonStripBytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kNeonStripBytes) ? rem : kNeonStripBytes;
        bool acc = accumulate;
        std::size_t k = 0u;
        while (k < src_count) {
            const std::size_t cnt = (src_count - k >= 8u) ? 8u : (src_count - k);
            const uint8_t* ptrs[8];
            for (std::size_t j = 0u; j < cnt; ++j) ptrs[j] = srcs[k + j] + off;
            neon_xor_multi_chunk(dst + off, ptrs, cnt, len, acc);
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
        const uint8_t* ptrs[4];
        uint8_t cf[4];
        std::size_t cnt = 0u;
        for (std::size_t k = 0u; k < src_count; ++k) {
            const uint8_t c = coeffs[k];
            if (c == 0u) continue;
            ptrs[cnt] = srcs[k] + off;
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
    const std::size_t strip_bytes = (cols >= 32u) ? 2048u : kNeonStripBytes;
    for (std::size_t off = 0u; off < bytes; off += strip_bytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < strip_bytes) ? rem : strip_bytes;
        std::size_t r = 0u;
        while (r < rows) {
            const std::size_t rb = (rows - r >= 4u) ? 4u : (rows - r);
            uint8_t* outs[4];
            for (std::size_t j = 0u; j < rb; ++j) outs[j] = outputs[r + j] + off;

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
                    neon_gf8_tile_small(outs, rb, srcs, 2u, cm, len, acc);
                    acc = true;
                    cb = 0u;
                }
            }
            if (cb > 0u) {
                neon_gf8_tile_small(outs, rb, srcs, cb, cm, len, acc);
                acc = true;
            }
            if (!acc) {
                for (std::size_t j = 0u; j < rb; ++j) std::memset(outs[j], 0, len);
            }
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
            const uint8x16x2_t in = vld2q_u8(src + i);
            const uint8x16_t t0 = neon_gf8_mul_vec(in.val[0], l0, h0, mask_0f);
            const uint8x16_t t1 = neon_gf8_mul_vec(in.val[1], l1b, h1b, mask_0f);
            const uint8x16_t t2 = neon_gf8_mul_vec(veorq_u8(in.val[0], in.val[1]), l01, h01, mask_0f);
            uint8x16x2_t out;
            out.val[0] = veorq_u8(t0, t1);
            out.val[1] = veorq_u8(t2, t0);
            vst2q_u8(dst + i, out);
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
            const uint8x16x2_t in = vld2q_u8(src + i);
            const uint8x16x2_t cur = vld2q_u8(dst + i);
            const uint8x16_t t0 = neon_gf8_mul_vec(in.val[0], l0, h0, mask_0f);
            const uint8x16_t t1 = neon_gf8_mul_vec(in.val[1], l1b, h1b, mask_0f);
            const uint8x16_t t2 = neon_gf8_mul_vec(veorq_u8(in.val[0], in.val[1]), l01, h01, mask_0f);
            uint8x16x2_t out;
            out.val[0] = veorq_u8(cur.val[0], veorq_u8(t0, t1));
            out.val[1] = veorq_u8(cur.val[1], veorq_u8(t2, t0));
            vst2q_u8(dst + i, out);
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
    for (std::size_t off = 0u; off < n; off += kNeonStripBytes) {
        const std::size_t rem     = n - off;
        const std::size_t len     = (rem < kNeonStripBytes) ? rem : kNeonStripBytes;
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
                    const uint8x16x2_t in = vld2q_u8(inputs[c] + off + i);
                    const uint8x16_t x01  = veorq_u8(in.val[0], in.val[1]);
                    neon_gf16_acc_vec(a0l, a0h, in.val[0], in.val[1], x01, c0, mask_0f);
                    neon_gf16_acc_vec(a1l, a1h, in.val[0], in.val[1], x01, c1, mask_0f);
                    neon_gf16_acc_vec(a2l, a2h, in.val[0], in.val[1], x01, c2, mask_0f);
                    neon_gf16_acc_vec(a3l, a3h, in.val[0], in.val[1], x01, c3, mask_0f);
                }
                if (accumulate) {
                    uint8x16x2_t d0 = vld2q_u8(out0 + i); d0.val[0] = veorq_u8(d0.val[0], a0l); d0.val[1] = veorq_u8(d0.val[1], a0h); vst2q_u8(out0 + i, d0);
                    uint8x16x2_t d1 = vld2q_u8(out1 + i); d1.val[0] = veorq_u8(d1.val[0], a1l); d1.val[1] = veorq_u8(d1.val[1], a1h); vst2q_u8(out1 + i, d1);
                    uint8x16x2_t d2 = vld2q_u8(out2 + i); d2.val[0] = veorq_u8(d2.val[0], a2l); d2.val[1] = veorq_u8(d2.val[1], a2h); vst2q_u8(out2 + i, d2);
                    uint8x16x2_t d3 = vld2q_u8(out3 + i); d3.val[0] = veorq_u8(d3.val[0], a3l); d3.val[1] = veorq_u8(d3.val[1], a3h); vst2q_u8(out3 + i, d3);
                } else {
                    uint8x16x2_t d0; d0.val[0] = a0l; d0.val[1] = a0h; vst2q_u8(out0 + i, d0);
                    uint8x16x2_t d1; d1.val[0] = a1l; d1.val[1] = a1h; vst2q_u8(out1 + i, d1);
                    uint8x16x2_t d2; d2.val[0] = a2l; d2.val[1] = a2h; vst2q_u8(out2 + i, d2);
                    uint8x16x2_t d3; d3.val[0] = a3l; d3.val[1] = a3h; vst2q_u8(out3 + i, d3);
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
            for (std::size_t i = 0u; i < vec_end; i += 32u) {
                uint8x16_t a0l = vdupq_n_u8(0u), a0h = vdupq_n_u8(0u);
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint16_t cf = row0[c];
                    if (cf == 0u) continue;
                    const uint8x16x2_t in = vld2q_u8(inputs[c] + off + i);
                    neon_gf16_acc_vec(a0l, a0h, in.val[0], in.val[1], veorq_u8(in.val[0], in.val[1]), cf, mask_0f);
                }
                if (accumulate) {
                    uint8x16x2_t d0 = vld2q_u8(out0 + i); d0.val[0] = veorq_u8(d0.val[0], a0l); d0.val[1] = veorq_u8(d0.val[1], a0h); vst2q_u8(out0 + i, d0);
                } else {
                    uint8x16x2_t d0; d0.val[0] = a0l; d0.val[1] = a0h; vst2q_u8(out0 + i, d0);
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

LYNX_NOINLINE void gf16_lincomb_neon(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint16_t*       coeffs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    gf16_mul_add_batch_neon(coeffs, 1u, src_count, srcs, &dst, bytes, accumulate);
}

LYNX_NOINLINE void gf32_mul_add_batch_neon(
    const uint32_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    const std::size_t n = bytes & ~std::size_t(3u);
    if (rows == 0u || n == 0u) return;
    if (cols == 0u) {
        if (!accumulate) {
            for (std::size_t r = 0u; r < rows; ++r) std::memset(outputs[r], 0, n);
        }
        return;
    }
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    for (std::size_t off = 0u; off < n; off += kNeonStripBytes) {
        const std::size_t rem     = n - off;
        const std::size_t len     = (rem < kNeonStripBytes) ? rem : kNeonStripBytes;
        const std::size_t vec_end = len & ~std::size_t(63u);

        std::size_t r = 0u;
        for (; r + 2u <= rows; r += 2u) {
            const uint32_t* const row0 = matrix + (r + 0u) * cols;
            const uint32_t* const row1 = matrix + (r + 1u) * cols;
            uint8_t* const out0 = outputs[r + 0u] + off;
            uint8_t* const out1 = outputs[r + 1u] + off;
            for (std::size_t i = 0u; i < vec_end; i += 64u) {
                uint8x16_t a0 = vdupq_n_u8(0u), a1 = vdupq_n_u8(0u), a2 = vdupq_n_u8(0u), a3 = vdupq_n_u8(0u);
                uint8x16_t b0 = vdupq_n_u8(0u), b1 = vdupq_n_u8(0u), b2 = vdupq_n_u8(0u), b3 = vdupq_n_u8(0u);
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint32_t c0 = row0[c], c1 = row1[c];
                    if ((c0 | c1) == 0u) continue;
                    const uint8x16x4_t in = vld4q_u8(inputs[c] + off + i);
                    neon_gf32_acc_vec(a0, a1, a2, a3, in.val[0], in.val[1], in.val[2], in.val[3], c0, mask_0f);
                    neon_gf32_acc_vec(b0, b1, b2, b3, in.val[0], in.val[1], in.val[2], in.val[3], c1, mask_0f);
                }
                if (accumulate) {
                    uint8x16x4_t d0 = vld4q_u8(out0 + i);
                    d0.val[0] = veorq_u8(d0.val[0], a0); d0.val[1] = veorq_u8(d0.val[1], a1);
                    d0.val[2] = veorq_u8(d0.val[2], a2); d0.val[3] = veorq_u8(d0.val[3], a3);
                    vst4q_u8(out0 + i, d0);
                    uint8x16x4_t d1 = vld4q_u8(out1 + i);
                    d1.val[0] = veorq_u8(d1.val[0], b0); d1.val[1] = veorq_u8(d1.val[1], b1);
                    d1.val[2] = veorq_u8(d1.val[2], b2); d1.val[3] = veorq_u8(d1.val[3], b3);
                    vst4q_u8(out1 + i, d1);
                } else {
                    uint8x16x4_t d0; d0.val[0] = a0; d0.val[1] = a1; d0.val[2] = a2; d0.val[3] = a3; vst4q_u8(out0 + i, d0);
                    uint8x16x4_t d1; d1.val[0] = b0; d1.val[1] = b1; d1.val[2] = b2; d1.val[3] = b3; vst4q_u8(out1 + i, d1);
                }
            }
            for (std::size_t j = 0u; j < 2u; ++j) {
                uint8_t* const out = outputs[r + j] + off;
                const uint32_t* const row = matrix + (r + j) * cols;
                for (std::size_t i = vec_end; i < len; i += 4u) {
                    uint16_t y0 = accumulate ? neon_load_u16(out + i) : 0u;
                    uint16_t y1 = accumulate ? neon_load_u16(out + i + 2u) : 0u;
                    for (std::size_t c = 0u; c < cols; ++c) {
                        const uint32_t cv = row[c];
                        if (cv == 0u) continue;
                        const uint16_t k0  = static_cast<uint16_t>(cv & 0xFFFFu);
                        const uint16_t k1  = static_cast<uint16_t>((cv >> 16u) & 0xFFFFu);
                        const uint16_t k1x = neon_gf16_x2000(k1);
                        const uint16_t k01 = static_cast<uint16_t>(k0 ^ k1);
                        const uint16_t x0  = neon_load_u16(inputs[c] + off + i);
                        const uint16_t x1  = neon_load_u16(inputs[c] + off + i + 2u);
                        const uint16_t t0  = neon_gf16_mul_u16(k0, x0);
                        const uint16_t t1  = neon_gf16_mul_u16(k1x, x1);
                        const uint16_t t2  = neon_gf16_mul_u16(k01, static_cast<uint16_t>(x0 ^ x1));
                        y0 = static_cast<uint16_t>(y0 ^ t0 ^ t1);
                        y1 = static_cast<uint16_t>(y1 ^ t2 ^ t0);
                    }
                    neon_store_u16(out + i, y0);
                    neon_store_u16(out + i + 2u, y1);
                }
            }
        }
        for (; r < rows; ++r) {
            const uint32_t* const row0 = matrix + r * cols;
            uint8_t* const out0 = outputs[r] + off;
            for (std::size_t i = 0u; i < vec_end; i += 64u) {
                uint8x16_t a0 = vdupq_n_u8(0u), a1 = vdupq_n_u8(0u), a2 = vdupq_n_u8(0u), a3 = vdupq_n_u8(0u);
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint32_t cf = row0[c];
                    if (cf == 0u) continue;
                    const uint8x16x4_t in = vld4q_u8(inputs[c] + off + i);
                    neon_gf32_acc_vec(a0, a1, a2, a3, in.val[0], in.val[1], in.val[2], in.val[3], cf, mask_0f);
                }
                if (accumulate) {
                    uint8x16x4_t d0 = vld4q_u8(out0 + i);
                    d0.val[0] = veorq_u8(d0.val[0], a0); d0.val[1] = veorq_u8(d0.val[1], a1);
                    d0.val[2] = veorq_u8(d0.val[2], a2); d0.val[3] = veorq_u8(d0.val[3], a3);
                    vst4q_u8(out0 + i, d0);
                } else {
                    uint8x16x4_t d0; d0.val[0] = a0; d0.val[1] = a1; d0.val[2] = a2; d0.val[3] = a3; vst4q_u8(out0 + i, d0);
                }
            }
            for (std::size_t i = vec_end; i < len; i += 4u) {
                uint16_t y0 = accumulate ? neon_load_u16(out0 + i) : 0u;
                uint16_t y1 = accumulate ? neon_load_u16(out0 + i + 2u) : 0u;
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint32_t cv = row0[c];
                    if (cv == 0u) continue;
                    const uint16_t k0  = static_cast<uint16_t>(cv & 0xFFFFu);
                    const uint16_t k1  = static_cast<uint16_t>((cv >> 16u) & 0xFFFFu);
                    const uint16_t k1x = neon_gf16_x2000(k1);
                    const uint16_t k01 = static_cast<uint16_t>(k0 ^ k1);
                    const uint16_t x0  = neon_load_u16(inputs[c] + off + i);
                    const uint16_t x1  = neon_load_u16(inputs[c] + off + i + 2u);
                    const uint16_t t0  = neon_gf16_mul_u16(k0, x0);
                    const uint16_t t1  = neon_gf16_mul_u16(k1x, x1);
                    const uint16_t t2  = neon_gf16_mul_u16(k01, static_cast<uint16_t>(x0 ^ x1));
                    y0 = static_cast<uint16_t>(y0 ^ t0 ^ t1);
                    y1 = static_cast<uint16_t>(y1 ^ t2 ^ t0);
                }
                neon_store_u16(out0 + i, y0);
                neon_store_u16(out0 + i + 2u, y1);
            }
        }
    }
}

LYNX_NOINLINE void gf32_lincomb_neon(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint32_t*       coeffs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    gf32_mul_add_batch_neon(coeffs, 1u, src_count, srcs, &dst, bytes, accumulate);
}

LYNX_NOINLINE void gf32_split_matvec_neon(
    const uint32_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           plane_bytes,
    std::size_t           num_blocks,
    bool                  accumulate) noexcept {
    const std::size_t half_n = plane_bytes & ~std::size_t(1u);
    if (rows == 0u || num_blocks == 0u || half_n == 0u) return;
    const std::size_t block_stride = plane_bytes * 2u;
    if (cols == 0u) {
        if (!accumulate) {
            for (std::size_t blk = 0u; blk < num_blocks; ++blk) {
                const std::size_t boff = blk * block_stride;
                for (std::size_t r = 0u; r < rows; ++r) {
                    std::memset(outputs[r] + boff, 0, half_n);
                    std::memset(outputs[r] + boff + plane_bytes, 0, half_n);
                }
            }
        }
        return;
    }
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    for (std::size_t blk = 0u; blk < num_blocks; ++blk) {
        const std::size_t boff = blk * block_stride;
        for (std::size_t off = 0u; off < half_n; off += kNeonStripBytes) {
            const std::size_t rem     = half_n - off;
            const std::size_t len     = (rem < kNeonStripBytes) ? rem : kNeonStripBytes;
            const std::size_t vec_end = len & ~std::size_t(31u);

            std::size_t r = 0u;
            for (; r + 2u <= rows; r += 2u) {
                const uint32_t* const row0 = matrix + (r + 0u) * cols;
                const uint32_t* const row1 = matrix + (r + 1u) * cols;
                uint8_t* const d00 = outputs[r + 0u] + boff + off;
                uint8_t* const d01 = d00 + plane_bytes;
                uint8_t* const d10 = outputs[r + 1u] + boff + off;
                uint8_t* const d11 = d10 + plane_bytes;
                for (std::size_t i = 0u; i < vec_end; i += 32u) {
                    uint8x16_t a0 = vdupq_n_u8(0u), a1 = vdupq_n_u8(0u), a2 = vdupq_n_u8(0u), a3 = vdupq_n_u8(0u);
                    uint8x16_t b0 = vdupq_n_u8(0u), b1 = vdupq_n_u8(0u), b2 = vdupq_n_u8(0u), b3 = vdupq_n_u8(0u);
                    for (std::size_t c = 0u; c < cols; ++c) {
                        const uint32_t c0 = row0[c], c1 = row1[c];
                        if ((c0 | c1) == 0u) continue;
                        const uint8_t* const s0 = inputs[c] + boff + off + i;
                        const uint8x16x2_t lo = vld2q_u8(s0);
                        const uint8x16x2_t hi = vld2q_u8(s0 + plane_bytes);
                        neon_gf32_acc_vec(a0, a1, a2, a3, lo.val[0], lo.val[1], hi.val[0], hi.val[1], c0, mask_0f);
                        neon_gf32_acc_vec(b0, b1, b2, b3, lo.val[0], lo.val[1], hi.val[0], hi.val[1], c1, mask_0f);
                    }
                    if (accumulate) {
                        uint8x16x2_t o00 = vld2q_u8(d00 + i); o00.val[0] = veorq_u8(o00.val[0], a0); o00.val[1] = veorq_u8(o00.val[1], a1); vst2q_u8(d00 + i, o00);
                        uint8x16x2_t o01 = vld2q_u8(d01 + i); o01.val[0] = veorq_u8(o01.val[0], a2); o01.val[1] = veorq_u8(o01.val[1], a3); vst2q_u8(d01 + i, o01);
                        uint8x16x2_t o10 = vld2q_u8(d10 + i); o10.val[0] = veorq_u8(o10.val[0], b0); o10.val[1] = veorq_u8(o10.val[1], b1); vst2q_u8(d10 + i, o10);
                        uint8x16x2_t o11 = vld2q_u8(d11 + i); o11.val[0] = veorq_u8(o11.val[0], b2); o11.val[1] = veorq_u8(o11.val[1], b3); vst2q_u8(d11 + i, o11);
                    } else {
                        uint8x16x2_t o00; o00.val[0] = a0; o00.val[1] = a1; vst2q_u8(d00 + i, o00);
                        uint8x16x2_t o01; o01.val[0] = a2; o01.val[1] = a3; vst2q_u8(d01 + i, o01);
                        uint8x16x2_t o10; o10.val[0] = b0; o10.val[1] = b1; vst2q_u8(d10 + i, o10);
                        uint8x16x2_t o11; o11.val[0] = b2; o11.val[1] = b3; vst2q_u8(d11 + i, o11);
                    }
                }
                for (std::size_t j = 0u; j < 2u; ++j) {
                    uint8_t* const d0 = outputs[r + j] + boff + off;
                    uint8_t* const d1 = d0 + plane_bytes;
                    const uint32_t* const row = matrix + (r + j) * cols;
                    for (std::size_t i = vec_end; i < len; i += 2u) {
                        uint16_t y0 = accumulate ? neon_load_u16(d0 + i) : 0u;
                        uint16_t y1 = accumulate ? neon_load_u16(d1 + i) : 0u;
                        for (std::size_t c = 0u; c < cols; ++c) {
                            const uint32_t cv = row[c];
                            if (cv == 0u) continue;
                            const uint16_t k0  = static_cast<uint16_t>(cv & 0xFFFFu);
                            const uint16_t k1  = static_cast<uint16_t>((cv >> 16u) & 0xFFFFu);
                            const uint16_t k1x = neon_gf16_x2000(k1);
                            const uint16_t k01 = static_cast<uint16_t>(k0 ^ k1);
                            const uint16_t x0  = neon_load_u16(inputs[c] + boff + off + i);
                            const uint16_t x1  = neon_load_u16(inputs[c] + boff + plane_bytes + off + i);
                            const uint16_t t0  = neon_gf16_mul_u16(k0, x0);
                            const uint16_t t1  = neon_gf16_mul_u16(k1x, x1);
                            const uint16_t t2  = neon_gf16_mul_u16(k01, static_cast<uint16_t>(x0 ^ x1));
                            y0 = static_cast<uint16_t>(y0 ^ t0 ^ t1);
                            y1 = static_cast<uint16_t>(y1 ^ t2 ^ t0);
                        }
                        neon_store_u16(d0 + i, y0);
                        neon_store_u16(d1 + i, y1);
                    }
                }
            }
            for (; r < rows; ++r) {
                const uint32_t* const row0 = matrix + r * cols;
                uint8_t* const d0 = outputs[r] + boff + off;
                uint8_t* const d1 = d0 + plane_bytes;
                for (std::size_t i = 0u; i < vec_end; i += 32u) {
                    uint8x16_t a0 = vdupq_n_u8(0u), a1 = vdupq_n_u8(0u), a2 = vdupq_n_u8(0u), a3 = vdupq_n_u8(0u);
                    for (std::size_t c = 0u; c < cols; ++c) {
                        const uint32_t cf = row0[c];
                        if (cf == 0u) continue;
                        const uint8_t* const s0 = inputs[c] + boff + off + i;
                        const uint8x16x2_t lo = vld2q_u8(s0);
                        const uint8x16x2_t hi = vld2q_u8(s0 + plane_bytes);
                        neon_gf32_acc_vec(a0, a1, a2, a3, lo.val[0], lo.val[1], hi.val[0], hi.val[1], cf, mask_0f);
                    }
                    if (accumulate) {
                        uint8x16x2_t o0 = vld2q_u8(d0 + i); o0.val[0] = veorq_u8(o0.val[0], a0); o0.val[1] = veorq_u8(o0.val[1], a1); vst2q_u8(d0 + i, o0);
                        uint8x16x2_t o1 = vld2q_u8(d1 + i); o1.val[0] = veorq_u8(o1.val[0], a2); o1.val[1] = veorq_u8(o1.val[1], a3); vst2q_u8(d1 + i, o1);
                    } else {
                        uint8x16x2_t o0; o0.val[0] = a0; o0.val[1] = a1; vst2q_u8(d0 + i, o0);
                        uint8x16x2_t o1; o1.val[0] = a2; o1.val[1] = a3; vst2q_u8(d1 + i, o1);
                    }
                }
                for (std::size_t i = vec_end; i < len; i += 2u) {
                    uint16_t y0 = accumulate ? neon_load_u16(d0 + i) : 0u;
                    uint16_t y1 = accumulate ? neon_load_u16(d1 + i) : 0u;
                    for (std::size_t c = 0u; c < cols; ++c) {
                        const uint32_t cv = row0[c];
                        if (cv == 0u) continue;
                        const uint16_t k0  = static_cast<uint16_t>(cv & 0xFFFFu);
                        const uint16_t k1  = static_cast<uint16_t>((cv >> 16u) & 0xFFFFu);
                        const uint16_t k1x = neon_gf16_x2000(k1);
                        const uint16_t k01 = static_cast<uint16_t>(k0 ^ k1);
                        const uint16_t x0  = neon_load_u16(inputs[c] + boff + off + i);
                        const uint16_t x1  = neon_load_u16(inputs[c] + boff + plane_bytes + off + i);
                        const uint16_t t0  = neon_gf16_mul_u16(k0, x0);
                        const uint16_t t1  = neon_gf16_mul_u16(k1x, x1);
                        const uint16_t t2  = neon_gf16_mul_u16(k01, static_cast<uint16_t>(x0 ^ x1));
                        y0 = static_cast<uint16_t>(y0 ^ t0 ^ t1);
                        y1 = static_cast<uint16_t>(y1 ^ t2 ^ t0);
                    }
                    neon_store_u16(d0 + i, y0);
                    neon_store_u16(d1 + i, y1);
                }
            }
        }
    }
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

} // namespace lynx_internal
