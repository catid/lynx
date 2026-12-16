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

namespace {

template <bool kFull>
inline uint8x16_t neon_t16_ld_tail(const uint8_t* p, std::size_t rem) noexcept {
    if constexpr (kFull) {
        (void)rem;
        return vld1q_u8(p);
    } else {
        alignas(16) uint8_t tmp[16] = {};
        std::memcpy(tmp, p, rem);
        return vld1q_u8(tmp);
    }
}

template <bool kFull>
inline void neon_t16_st_tail(uint8_t* p, std::size_t rem, uint8x16_t v) noexcept {
    if constexpr (kFull) {
        (void)rem;
        vst1q_u8(p, v);
    } else {
        alignas(16) uint8_t tmp[16];
        vst1q_u8(tmp, v);
        std::memcpy(p, tmp, rem);
    }
}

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

template <bool kFull, bool kFirstGroup>
LYNX_NOINLINE void neon_t16_inv_group_strip(
    const uint8_t* const*    LYNX_RESTRICT dm,
    uint8_t                  (* LYNX_RESTRICT acc)[128],
    uint8_t                  (* LYNX_RESTRICT dx_acc)[128],
    const T16AffTwiddlesNeon&              tw,
    std::size_t                            base_off,
    std::size_t                            strip_len,
    std::size_t                            tail_rem) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    #define LYNX_T16_LD(PTR) (((PTR) == nullptr) ? vdupq_n_u8(0u) : neon_t16_ld_tail<kFull>((PTR) + off, tail_rem))
    #define LYNX_AFF_INV_BF(A, B, C_U8) do { \
        (B) = veorq_u8((A), (B)); \
        (A) = veorq_u8((A), neon_gf8_mul_vec((B), neon_load_lo(C_U8), neon_load_hi(C_U8), m0f)); \
    } while (0)

    for (std::size_t s = 0u; s < strip_len; s += 16u) {
        const std::size_t off = base_off + s;
        uint8x16_t x[16];
        for (std::size_t u = 0u; u < 16u; ++u) x[u] = LYNX_T16_LD(dm[u]);
        if (dx_acc != nullptr) {
            for (std::size_t u = 0u; u < 16u; ++u) {
                uint8x16_t v = kFirstGroup ? x[u] : veorq_u8(x[u], vld1q_u8(dx_acc[u] + s));
                vst1q_u8(dx_acc[u] + s, v);
            }
        }
        LYNX_AFF_INV_BF(x[0],  x[1],  tw.s0[0]); LYNX_AFF_INV_BF(x[2],  x[3],  tw.s0[1]);
        LYNX_AFF_INV_BF(x[4],  x[5],  tw.s0[2]); LYNX_AFF_INV_BF(x[6],  x[7],  tw.s0[3]);
        LYNX_AFF_INV_BF(x[8],  x[9],  tw.s0[4]); LYNX_AFF_INV_BF(x[10], x[11], tw.s0[5]);
        LYNX_AFF_INV_BF(x[12], x[13], tw.s0[6]); LYNX_AFF_INV_BF(x[14], x[15], tw.s0[7]);
        LYNX_AFF_INV_BF(x[0],  x[2],  tw.s1[0]); LYNX_AFF_INV_BF(x[1],  x[3],  tw.s1[0]);
        LYNX_AFF_INV_BF(x[4],  x[6],  tw.s1[1]); LYNX_AFF_INV_BF(x[5],  x[7],  tw.s1[1]);
        LYNX_AFF_INV_BF(x[8],  x[10], tw.s1[2]); LYNX_AFF_INV_BF(x[9],  x[11], tw.s1[2]);
        LYNX_AFF_INV_BF(x[12], x[14], tw.s1[3]); LYNX_AFF_INV_BF(x[13], x[15], tw.s1[3]);
        LYNX_AFF_INV_BF(x[0],  x[4],  tw.s2[0]); LYNX_AFF_INV_BF(x[1],  x[5],  tw.s2[0]);
        LYNX_AFF_INV_BF(x[2],  x[6],  tw.s2[0]); LYNX_AFF_INV_BF(x[3],  x[7],  tw.s2[0]);
        LYNX_AFF_INV_BF(x[8],  x[12], tw.s2[1]); LYNX_AFF_INV_BF(x[9],  x[13], tw.s2[1]);
        LYNX_AFF_INV_BF(x[10], x[14], tw.s2[1]); LYNX_AFF_INV_BF(x[11], x[15], tw.s2[1]);
        LYNX_AFF_INV_BF(x[0],  x[8],  tw.s3);    LYNX_AFF_INV_BF(x[1],  x[9],  tw.s3);
        LYNX_AFF_INV_BF(x[2],  x[10], tw.s3);    LYNX_AFF_INV_BF(x[3],  x[11], tw.s3);
        LYNX_AFF_INV_BF(x[4],  x[12], tw.s3);    LYNX_AFF_INV_BF(x[5],  x[13], tw.s3);
        LYNX_AFF_INV_BF(x[6],  x[14], tw.s3);    LYNX_AFF_INV_BF(x[7],  x[15], tw.s3);
        for (std::size_t u = 0u; u < 16u; ++u) {
            uint8x16_t v = kFirstGroup ? x[u] : veorq_u8(x[u], vld1q_u8(acc[u] + s));
            vst1q_u8(acc[u] + s, v);
        }
    }
    #undef LYNX_AFF_INV_BF
    #undef LYNX_T16_LD
}

template <bool kFull>
LYNX_NOINLINE void neon_t16_fwd_strip(
    const uint8_t         (* LYNX_RESTRICT acc)[128],
    const uint8_t         (* LYNX_RESTRICT dx_acc)[128],
    uint8_t* const*       LYNX_RESTRICT y_out,
    uint8_t* const*       LYNX_RESTRICT dxor_out,
    bool                               xor_diag_into_y,
    std::size_t                        base_off,
    std::size_t                        strip_len,
    std::size_t                        tail_rem) noexcept {
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    #define LYNX_T16_STU(PTR, V) neon_t16_st_tail<kFull>((PTR) + off, tail_rem, (V))
    #define LYNX_AFF_FWD_BF(A, B, C_U8) do { \
        (A) = veorq_u8((A), neon_gf8_mul_vec((B), neon_load_lo(C_U8), neon_load_hi(C_U8), m0f)); \
        (B) = veorq_u8((A), (B)); \
    } while (0)
    #define LYNX_AFF_FWD_BF0(A, B) do { (B) = veorq_u8((A), (B)); } while (0)

    for (std::size_t s = 0u; s < strip_len; s += 16u) {
        const std::size_t off = base_off + s;
        uint8x16_t x[16];
        for (std::size_t u = 0u; u < 16u; ++u) x[u] = vld1q_u8(acc[u] + s);
        LYNX_AFF_FWD_BF0(x[0], x[8]);  LYNX_AFF_FWD_BF0(x[1], x[9]);
        LYNX_AFF_FWD_BF0(x[2], x[10]); LYNX_AFF_FWD_BF0(x[3], x[11]);
        LYNX_AFF_FWD_BF0(x[4], x[12]); LYNX_AFF_FWD_BF0(x[5], x[13]);
        LYNX_AFF_FWD_BF0(x[6], x[14]); LYNX_AFF_FWD_BF0(x[7], x[15]);
        LYNX_AFF_FWD_BF0(x[0], x[4]);  LYNX_AFF_FWD_BF0(x[1], x[5]);
        LYNX_AFF_FWD_BF0(x[2], x[6]);  LYNX_AFF_FWD_BF0(x[3], x[7]);
        LYNX_AFF_FWD_BF(x[8],  x[12], 0x16u); LYNX_AFF_FWD_BF(x[9],  x[13], 0x16u);
        LYNX_AFF_FWD_BF(x[10], x[14], 0x16u); LYNX_AFF_FWD_BF(x[11], x[15], 0x16u);
        LYNX_AFF_FWD_BF0(x[0], x[2]);  LYNX_AFF_FWD_BF0(x[1], x[3]);
        LYNX_AFF_FWD_BF(x[4],  x[6],  0x06u); LYNX_AFF_FWD_BF(x[5],  x[7],  0x06u);
        LYNX_AFF_FWD_BF(x[8],  x[10], 0x1cu); LYNX_AFF_FWD_BF(x[9],  x[11], 0x1cu);
        LYNX_AFF_FWD_BF(x[12], x[14], 0x1au); LYNX_AFF_FWD_BF(x[13], x[15], 0x1au);
        LYNX_AFF_FWD_BF0(x[0], x[1]);
        LYNX_AFF_FWD_BF(x[2],  x[3],  0x02u); LYNX_AFF_FWD_BF(x[4],  x[5],  0x04u);
        LYNX_AFF_FWD_BF(x[6],  x[7],  0x06u); LYNX_AFF_FWD_BF(x[8],  x[9],  0x08u);
        LYNX_AFF_FWD_BF(x[10], x[11], 0x0au); LYNX_AFF_FWD_BF(x[12], x[13], 0x0cu);
        LYNX_AFF_FWD_BF(x[14], x[15], 0x0eu);
        if (dxor_out != nullptr) {
            for (std::size_t u = 0u; u < 16u; ++u) LYNX_T16_STU(dxor_out[u], vld1q_u8(dx_acc[u] + s));
        }
        if (xor_diag_into_y) {
            for (std::size_t u = 0u; u < 16u; ++u) x[u] = veorq_u8(x[u], vld1q_u8(dx_acc[u] + s));
        }
        for (std::size_t u = 0u; u < 16u; ++u) LYNX_T16_STU(y_out[u], x[u]);
    }
    #undef LYNX_AFF_FWD_BF0
    #undef LYNX_AFF_FWD_BF
    #undef LYNX_T16_STU
}

template <bool kFull, bool kInverse>
inline void neon_dft15_pfa_step(
    const uint8_t* const* LYNX_RESTRICT in_p,
    uint8_t* const*       LYNX_RESTRICT out_p,
    std::size_t                        off,
    std::size_t                        rem) noexcept {
    const uint8x16_t m0f    = vdupq_n_u8(0x0Fu);
    const uint8x16_t lo_w1  = neon_load_lo(0xd6u), hi_w1  = neon_load_hi(0xd6u);
    const uint8x16_t lo_w2  = neon_load_lo(0x4fu), hi_w2  = neon_load_hi(0x4fu);
    const uint8x16_t lo_w3  = neon_load_lo(0x92u), hi_w3  = neon_load_hi(0x92u);
    const uint8x16_t lo_w12 = neon_load_lo(0x99u), hi_w12 = neon_load_hi(0x99u);
    #define LYNX_PFA_LD(IDX) neon_t16_ld_tail<kFull>((in_p[IDX]) + off, rem)
    #define LYNX_PFA_ST(IDX, V) neon_t16_st_tail<kFull>((out_p[IDX]) + off, rem, (V))

    uint8x16_t m00, m10, m20, m01, m11, m21, m02, m12, m22, m03, m13, m23, m04, m14, m24;
    #define LYNX_PFA3(I0, I1, I2, M0, M1, M2) do { \
        const uint8x16_t a = LYNX_PFA_LD(I0), b = LYNX_PFA_LD(I1), c = LYNX_PFA_LD(I2); \
        const uint8x16_t s_bc = veorq_u8(b, c); \
        (M0) = veorq_u8(a, s_bc); \
        (M1) = veorq_u8(veorq_u8(a, c), neon_gf8_mul_vec(s_bc, lo_w1, hi_w1, m0f)); \
        (M2) = veorq_u8((M1), s_bc); \
    } while (0)
    LYNX_PFA3(0u,  5u, 10u, m00, m10, m20);
    LYNX_PFA3(3u,  8u, 13u, m01, m11, m21);
    LYNX_PFA3(6u, 11u,  1u, m02, m12, m22);
    LYNX_PFA3(9u, 14u,  4u, m03, m13, m23);
    LYNX_PFA3(12u, 2u,  7u, m04, m14, m24);
    #undef LYNX_PFA3

    #define LYNX_PFA5(O0, O1, O2, O3, O4, IO0, IO1, IO2, IO3, IO4, X0, M1, M2, M3, M4) do { \
        const uint8x16_t A1  = veorq_u8((M3), (M2)); \
        const uint8x16_t A2  = veorq_u8((M4), (M2)); \
        const uint8x16_t A0  = veorq_u8(veorq_u8((M1), (M4)), A1); \
        const uint8x16_t a0l = vandq_u8(A0, m0f); \
        const uint8x16_t a0h = vshrq_n_u8(A0, 4); \
        const uint8x16_t p0  = neon_gf8_mul_nib(a0l, a0h, lo_w1, hi_w1); \
        const uint8x16_t p3  = neon_gf8_mul_nib(a0l, a0h, lo_w3, hi_w3); \
        const uint8x16_t a1l = vandq_u8(A1, m0f); \
        const uint8x16_t a1h = vshrq_n_u8(A1, 4); \
        const uint8x16_t p1  = neon_gf8_mul_nib(a1l, a1h, lo_w2, hi_w2); \
        const uint8x16_t p2  = neon_gf8_mul_nib(veorq_u8(a0l, a1l), veorq_u8(a0h, a1h), lo_w12, hi_w12); \
        const uint8x16_t p4  = neon_gf8_mul_vec(A2, lo_w1, hi_w1, m0f); \
        const uint8x16_t y0  = veorq_u8((X0), A0); \
        const uint8x16_t C1  = veorq_u8(A1, p0); \
        const uint8x16_t C2  = veorq_u8(veorq_u8(A2, p2), veorq_u8(p0, p1)); \
        const uint8x16_t z3  = veorq_u8(veorq_u8(veorq_u8(veorq_u8((M2), p3), p1), p4), (X0)); \
        const uint8x16_t z1  = veorq_u8(C1, z3); \
        const uint8x16_t z2  = veorq_u8(C2, z3); \
        const uint8x16_t z0  = veorq_u8(A0, veorq_u8(veorq_u8(z1, z2), z3)); \
        if constexpr (kInverse) { \
            LYNX_PFA_ST(IO0, y0); LYNX_PFA_ST(IO1, z0); LYNX_PFA_ST(IO2, z1); LYNX_PFA_ST(IO3, z3); LYNX_PFA_ST(IO4, z2); \
        } else { \
            LYNX_PFA_ST(O0,  y0); LYNX_PFA_ST(O1,  z0); LYNX_PFA_ST(O2,  z1); LYNX_PFA_ST(O3,  z3); LYNX_PFA_ST(O4,  z2); \
        } \
    } while (0)
    LYNX_PFA5(0u,  6u, 12u, 3u,  9u,  0u,  9u,  3u, 12u,  6u, m00, m01, m02, m03, m04);
    LYNX_PFA5(10u, 1u,  7u, 13u, 4u,  5u, 14u,  8u,  2u, 11u, m10, m11, m12, m13, m14);
    LYNX_PFA5(5u, 11u,  2u,  8u, 14u, 10u, 4u, 13u,  7u,  1u, m20, m21, m22, m23, m24);
    #undef LYNX_PFA5
    #undef LYNX_PFA_ST
    #undef LYNX_PFA_LD
}

template <bool kInverse>
LYNX_NOINLINE void neon_dft15_pfa_loop(
    const uint8_t* const in_p[15],
    uint8_t* const       out_p[15],
    std::size_t          bytes) noexcept {
    std::size_t off = 0u;
    for (; off + 16u <= bytes; off += 16u) neon_dft15_pfa_step<true, kInverse>(in_p, out_p, off, 16u);
    if (off < bytes) neon_dft15_pfa_step<false, kInverse>(in_p, out_p, off, bytes - off);
}

} // namespace

LYNX_NOINLINE void t16_cauchy145_neon(
    const uint8_t* const data_in[64],
    uint8_t* const       y_out[16],
    uint8_t* const       dxor_out[16],
    bool                 xor_diag_into_y,
    std::size_t          bytes) noexcept {
    alignas(64) uint8_t acc_strip[16][128];
    alignas(64) uint8_t dx_strip[16][128];
    uint8_t (*dx_ptr)[128] = ((dxor_out != nullptr) || xor_diag_into_y) ? dx_strip : nullptr;
    std::size_t off = 0u;
    for (; off + 128u <= bytes; off += 128u) {
        neon_t16_inv_group_strip<true, true>(data_in + 0u,  acc_strip, dx_ptr, kT16DataTwNeon[0], off, 128u, 16u);
        neon_t16_inv_group_strip<true, false>(data_in + 16u, acc_strip, dx_ptr, kT16DataTwNeon[1], off, 128u, 16u);
        neon_t16_inv_group_strip<true, false>(data_in + 32u, acc_strip, dx_ptr, kT16DataTwNeon[2], off, 128u, 16u);
        neon_t16_inv_group_strip<true, false>(data_in + 48u, acc_strip, dx_ptr, kT16DataTwNeon[3], off, 128u, 16u);
        neon_t16_fwd_strip<true>(acc_strip, dx_ptr, y_out, dxor_out, xor_diag_into_y, off, 128u, 16u);
    }
    const std::size_t full_rem = ((bytes - off) / 16u) * 16u;
    if (full_rem > 0u) {
        neon_t16_inv_group_strip<true, true>(data_in + 0u,  acc_strip, dx_ptr, kT16DataTwNeon[0], off, full_rem, 16u);
        neon_t16_inv_group_strip<true, false>(data_in + 16u, acc_strip, dx_ptr, kT16DataTwNeon[1], off, full_rem, 16u);
        neon_t16_inv_group_strip<true, false>(data_in + 32u, acc_strip, dx_ptr, kT16DataTwNeon[2], off, full_rem, 16u);
        neon_t16_inv_group_strip<true, false>(data_in + 48u, acc_strip, dx_ptr, kT16DataTwNeon[3], off, full_rem, 16u);
        neon_t16_fwd_strip<true>(acc_strip, dx_ptr, y_out, dxor_out, xor_diag_into_y, off, full_rem, 16u);
        off += full_rem;
    }
    if (off < bytes) {
        const std::size_t rem = bytes - off;
        neon_t16_inv_group_strip<false, true>(data_in + 0u,  acc_strip, dx_ptr, kT16DataTwNeon[0], off, 16u, rem);
        neon_t16_inv_group_strip<false, false>(data_in + 16u, acc_strip, dx_ptr, kT16DataTwNeon[1], off, 16u, rem);
        neon_t16_inv_group_strip<false, false>(data_in + 32u, acc_strip, dx_ptr, kT16DataTwNeon[2], off, 16u, rem);
        neon_t16_inv_group_strip<false, false>(data_in + 48u, acc_strip, dx_ptr, kT16DataTwNeon[3], off, 16u, rem);
        neon_t16_fwd_strip<false>(acc_strip, dx_ptr, y_out, dxor_out, xor_diag_into_y, off, 16u, rem);
    }
}

LYNX_NOINLINE void dft15_pfa_neon(
    bool                 inverse,
    const uint8_t* const in_p[15],
    uint8_t* const       out_p[15],
    std::size_t          bytes) noexcept {
    if (inverse) neon_dft15_pfa_loop<true>(in_p, out_p, bytes);
    else         neon_dft15_pfa_loop<false>(in_p, out_p, bytes);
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
    for (std::size_t off = 0u; off + 16u <= bytes; off += 16u) {
        const uint8x16_t a  = vld1q_u8(src + off);
        const uint8x16_t x1 = veorq_u8(a,  vextq_u8(a,  z, 8));
        const uint8x16_t x2 = veorq_u8(x1, vextq_u8(x1, z, 4));
        const uint8x16_t x3 = veorq_u8(x2, vextq_u8(x2, z, 2));
        const uint8x16_t x4 = veorq_u8(x3, vextq_u8(x3, z, 1));
        vst1q_u8(dst + off, veorq_u8(vextq_u8(x4, z, 1), vqtbl1q_u8(neon_gf8_mul_vec(x4, lo, hi, m0f), sh)));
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


LYNX_NOINLINE void moore64_ag_sub_neon(
    bool                 use_15_scale,
    const uint8_t* const in_ev[8],
    const uint8_t* const in_od[8],
    uint8_t* const       out8[8],
    std::size_t          bytes) noexcept {
    alignas(64) static constexpr uint8_t kZero16[16] = {};
    const uint8x16_t m0f   = vdupq_n_u8(0x0Fu);
    const uint8x16_t lo_0c = neon_load_lo(0x0Au), hi_0c = neon_load_hi(0x0Au);
    const uint8x16_t lo_50 = neon_load_lo(0x44u), hi_50 = neon_load_hi(0x44u);
    const uint8x16_t lo_bc = neon_load_lo(0xD7u), hi_bc = neon_load_hi(0xD7u);

    std::size_t off = 0u;
    if (use_15_scale) {
        const uint8x16_t lo_5c = neon_load_lo(0x4Eu), hi_5c = neon_load_hi(0x4Eu);
        const uint8x16_t lo_b0 = neon_load_lo(0xDDu), hi_b0 = neon_load_hi(0xDDu);
        const uint8x16_t lo_e0 = neon_load_lo(0x99u), hi_e0 = neon_load_hi(0x99u);
        for (; off + 16u <= bytes; off += 16u) {
            const uint8x16_t e0 = vld1q_u8(in_ev[0] ? (in_ev[0] + off) : kZero16);
            const uint8x16_t e1 = vld1q_u8(in_ev[1] ? (in_ev[1] + off) : kZero16);
            const uint8x16_t e2 = vld1q_u8(in_ev[2] ? (in_ev[2] + off) : kZero16);
            const uint8x16_t e3 = vld1q_u8(in_ev[3] ? (in_ev[3] + off) : kZero16);
            const uint8x16_t e4 = vld1q_u8(in_ev[4] ? (in_ev[4] + off) : kZero16);
            const uint8x16_t e5 = vld1q_u8(in_ev[5] ? (in_ev[5] + off) : kZero16);
            const uint8x16_t e6 = vld1q_u8(in_ev[6] ? (in_ev[6] + off) : kZero16);
            const uint8x16_t e7 = vld1q_u8(in_ev[7] ? (in_ev[7] + off) : kZero16);

            const uint8x16_t p34 = veorq_u8(e3, e4);
            const uint8x16_t p67 = veorq_u8(e6, e7);
            const uint8x16_t p12 = veorq_u8(e1, e2);
            const uint8x16_t p03 = veorq_u8(e0, e3);
            const uint8x16_t p56 = veorq_u8(e5, e6);
            const uint8x16_t p14 = veorq_u8(e1, e4);
            const uint8x16_t ms2 = veorq_u8(p03, e5);
            const uint8x16_t p03127 = veorq_u8(veorq_u8(p03, p12), e7);
            const uint8x16_t t_mid = veorq_u8(
                neon_gf8_mul_vec(veorq_u8(veorq_u8(p14, e5), e7), lo_bc, hi_bc, m0f),
                neon_gf8_mul_vec(veorq_u8(e2, p56), lo_50, hi_50, m0f));

            vst1q_u8(out8[0] + off, veorq_u8(veorq_u8(p03127, e4), p56));
            vst1q_u8(out8[2] + off, veorq_u8(veorq_u8(veorq_u8(e3, p67), t_mid),
                                             neon_gf8_mul_vec(veorq_u8(veorq_u8(ms2, e1), p67), lo_5c, hi_5c, m0f)));
            vst1q_u8(out8[4] + off, veorq_u8(veorq_u8(veorq_u8(veorq_u8(p14, e3), p56), t_mid),
                                             neon_gf8_mul_vec(p03127, lo_e0, hi_e0, m0f)));
            vst1q_u8(out8[6] + off, veorq_u8(veorq_u8(p34, neon_gf8_mul_vec(veorq_u8(p12, p67), lo_0c, hi_0c, m0f)),
                                             veorq_u8(neon_gf8_mul_vec(ms2, lo_50, hi_50, m0f),
                                                      neon_gf8_mul_vec(veorq_u8(veorq_u8(e1, e3), e6), lo_bc, hi_bc, m0f))));

            const uint8x16_t o0 = vld1q_u8(in_od[0] ? (in_od[0] + off) : kZero16);
            const uint8x16_t o1 = vld1q_u8(in_od[1] ? (in_od[1] + off) : kZero16);
            const uint8x16_t o2 = vld1q_u8(in_od[2] ? (in_od[2] + off) : kZero16);
            const uint8x16_t o3 = vld1q_u8(in_od[3] ? (in_od[3] + off) : kZero16);
            const uint8x16_t o4 = vld1q_u8(in_od[4] ? (in_od[4] + off) : kZero16);
            const uint8x16_t o5 = vld1q_u8(in_od[5] ? (in_od[5] + off) : kZero16);
            const uint8x16_t o6 = vld1q_u8(in_od[6] ? (in_od[6] + off) : kZero16);
            const uint8x16_t o7 = vld1q_u8(in_od[7] ? (in_od[7] + off) : kZero16);

            const uint8x16_t q03   = veorq_u8(o0, o3);
            const uint8x16_t q25   = veorq_u8(o2, o5);
            const uint8x16_t q0235 = veorq_u8(q03, q25);
            const uint8x16_t q_s0  = veorq_u8(q0235, o6);
            const uint8x16_t q17   = veorq_u8(o1, o7);
            const uint8x16_t q26   = veorq_u8(o2, o6);
            const uint8x16_t q47   = veorq_u8(o4, o7);
            const uint8x16_t q_s67 = veorq_u8(q17, q25);
            const uint8x16_t s67_lo = vandq_u8(q_s67, m0f);
            const uint8x16_t s67_hi = vshrq_n_u8(q_s67, 4);

            const uint8x16_t t_0011 = neon_gf8_mul_vec(q_s0, lo_0c, hi_0c, m0f);
            const uint8x16_t t_0111 = neon_gf8_mul_vec(veorq_u8(veorq_u8(q03, q47), veorq_u8(o1, o6)), lo_bc, hi_bc, m0f);
            const uint8x16_t t_1001 = neon_gf8_mul_vec(q0235, lo_50, hi_50, m0f);
            const uint8x16_t t_1010 = neon_gf8_mul_vec(veorq_u8(veorq_u8(o0, q26), q47), lo_bc, hi_bc, m0f);
            const uint8x16_t t_1011 = veorq_u8(
                neon_gf8_mul_vec(veorq_u8(q17, q26), lo_5c, hi_5c, m0f),
                neon_gf8_mul_vec(q17, lo_b0, hi_b0, m0f));
            const uint8x16_t t_all3 = veorq_u8(veorq_u8(t_0011, t_0111), t_1011);

            vst1q_u8(out8[1] + off, veorq_u8(veorq_u8(veorq_u8(o0, q47), veorq_u8(t_all3, t_1001)),
                                             veorq_u8(vqtbl1q_u8(lo_0c, s67_lo), vqtbl1q_u8(hi_0c, s67_hi))));
            vst1q_u8(out8[3] + off, veorq_u8(veorq_u8(o2, q47), veorq_u8(t_all3, t_1010)));
            vst1q_u8(out8[5] + off, veorq_u8(q_s0, t_0111));
            vst1q_u8(out8[7] + off, veorq_u8(veorq_u8(veorq_u8(o1, o3), veorq_u8(q47, t_1011)),
                                             veorq_u8(veorq_u8(t_1001, t_1010),
                                                      veorq_u8(vqtbl1q_u8(lo_e0, s67_lo), vqtbl1q_u8(hi_e0, s67_hi)))));
        }
    } else {
        for (; off + 16u <= bytes; off += 16u) {
            const uint8x16_t e0 = vld1q_u8(in_ev[0] ? (in_ev[0] + off) : kZero16);
            const uint8x16_t e1 = vld1q_u8(in_ev[1] ? (in_ev[1] + off) : kZero16);
            const uint8x16_t e2 = vld1q_u8(in_ev[2] ? (in_ev[2] + off) : kZero16);
            const uint8x16_t e3 = vld1q_u8(in_ev[3] ? (in_ev[3] + off) : kZero16);
            const uint8x16_t e4 = vld1q_u8(in_ev[4] ? (in_ev[4] + off) : kZero16);
            const uint8x16_t e5 = vld1q_u8(in_ev[5] ? (in_ev[5] + off) : kZero16);
            const uint8x16_t e6 = vld1q_u8(in_ev[6] ? (in_ev[6] + off) : kZero16);
            const uint8x16_t e7 = vld1q_u8(in_ev[7] ? (in_ev[7] + off) : kZero16);

            const uint8x16_t p03 = veorq_u8(e0, e3);
            const uint8x16_t p12 = veorq_u8(e1, e2);
            const uint8x16_t p67 = veorq_u8(e6, e7);
            const uint8x16_t p45 = veorq_u8(e4, e5);
            const uint8x16_t ma  = veorq_u8(veorq_u8(p03, e1), veorq_u8(e5, p67));
            const uint8x16_t mb  = veorq_u8(veorq_u8(p03, p12), e7);
            const uint8x16_t ma_lo = vandq_u8(ma, m0f), ma_hi = vshrq_n_u8(ma, 4);
            const uint8x16_t mb_lo = vandq_u8(mb, m0f), mb_hi = vshrq_n_u8(mb, 4);

            vst1q_u8(out8[0] + off, veorq_u8(veorq_u8(p03, p12), veorq_u8(p45, p67)));
            vst1q_u8(out8[2] + off, veorq_u8(veorq_u8(veorq_u8(e3, p67),
                                             veorq_u8(vqtbl1q_u8(lo_0c, ma_lo), vqtbl1q_u8(hi_0c, ma_hi))),
                                             veorq_u8(veorq_u8(vqtbl1q_u8(lo_50, mb_lo), vqtbl1q_u8(hi_50, mb_hi)),
                                             neon_gf8_mul_vec(veorq_u8(veorq_u8(e1, p45), e7), lo_bc, hi_bc, m0f))));
            vst1q_u8(out8[4] + off, veorq_u8(veorq_u8(veorq_u8(veorq_u8(e1, e3), veorq_u8(p45, e6)),
                                             veorq_u8(vqtbl1q_u8(lo_50, ma_lo), vqtbl1q_u8(hi_50, ma_hi))),
                                             veorq_u8(veorq_u8(vqtbl1q_u8(lo_0c, mb_lo), vqtbl1q_u8(hi_0c, mb_hi)),
                                             neon_gf8_mul_vec(veorq_u8(veorq_u8(p03, e2), p45), lo_bc, hi_bc, m0f))));
            vst1q_u8(out8[6] + off, veorq_u8(veorq_u8(veorq_u8(e3, e4),
                                             neon_gf8_mul_vec(veorq_u8(p12, p67), lo_0c, hi_0c, m0f)),
                                             veorq_u8(neon_gf8_mul_vec(veorq_u8(p03, e5), lo_50, hi_50, m0f),
                                             neon_gf8_mul_vec(veorq_u8(veorq_u8(e1, e3), e6), lo_bc, hi_bc, m0f))));

            const uint8x16_t o0 = vld1q_u8(in_od[0] ? (in_od[0] + off) : kZero16);
            const uint8x16_t o1 = vld1q_u8(in_od[1] ? (in_od[1] + off) : kZero16);
            const uint8x16_t o2 = vld1q_u8(in_od[2] ? (in_od[2] + off) : kZero16);
            const uint8x16_t o3 = vld1q_u8(in_od[3] ? (in_od[3] + off) : kZero16);
            const uint8x16_t o4 = vld1q_u8(in_od[4] ? (in_od[4] + off) : kZero16);
            const uint8x16_t o5 = vld1q_u8(in_od[5] ? (in_od[5] + off) : kZero16);
            const uint8x16_t o6 = vld1q_u8(in_od[6] ? (in_od[6] + off) : kZero16);
            const uint8x16_t o7 = vld1q_u8(in_od[7] ? (in_od[7] + off) : kZero16);

            const uint8x16_t q03 = veorq_u8(o0, o3);
            const uint8x16_t q12 = veorq_u8(o1, o2);
            const uint8x16_t q47 = veorq_u8(o4, o7);
            const uint8x16_t q56 = veorq_u8(o5, o6);

            vst1q_u8(out8[1] + off, veorq_u8(veorq_u8(veorq_u8(o0, q47),
                                             neon_gf8_mul_vec(veorq_u8(veorq_u8(q03, q12), o7), lo_0c, hi_0c, m0f)),
                                             veorq_u8(neon_gf8_mul_vec(veorq_u8(veorq_u8(q03, o1), veorq_u8(q56, o7)), lo_50, hi_50, m0f),
                                             neon_gf8_mul_vec(veorq_u8(veorq_u8(q03, o4), o6), lo_bc, hi_bc, m0f))));
            vst1q_u8(out8[3] + off, veorq_u8(veorq_u8(veorq_u8(o2, q47),
                                             neon_gf8_mul_vec(veorq_u8(q03, o5), lo_0c, hi_0c, m0f)),
                                             veorq_u8(neon_gf8_mul_vec(veorq_u8(q12, veorq_u8(o6, o7)), lo_50, hi_50, m0f),
                                             neon_gf8_mul_vec(veorq_u8(veorq_u8(o2, o3), o7), lo_bc, hi_bc, m0f))));
            vst1q_u8(out8[5] + off, veorq_u8(veorq_u8(veorq_u8(q03, o2), q56),
                                             neon_gf8_mul_vec(veorq_u8(veorq_u8(q03, q47), veorq_u8(o1, o6)), lo_bc, hi_bc, m0f)));
            vst1q_u8(out8[7] + off, veorq_u8(veorq_u8(veorq_u8(o1, o3), q47),
                                             veorq_u8(neon_gf8_mul_vec(veorq_u8(veorq_u8(o1, q56), o7), lo_0c, hi_0c, m0f),
                                             veorq_u8(neon_gf8_mul_vec(veorq_u8(veorq_u8(q03, o2), o6), lo_50, hi_50, m0f),
                                             neon_gf8_mul_vec(veorq_u8(veorq_u8(o0, q47), q56), lo_bc, hi_bc, m0f)))));
        }
    }
    if (off < bytes) {
        const uint8_t* te[8];
        const uint8_t* to[8];
        uint8_t* tout[8];
        for (uint32_t k = 0u; k < 8u; ++k) {
            te[k]   = in_ev[k] ? (in_ev[k] + off) : nullptr;
            to[k]   = in_od[k] ? (in_od[k] + off) : nullptr;
            tout[k] = out8[k] + off;
        }
        moore64_ag_sub_scalar(use_15_scale, te, to, tout, bytes - off);
    }
}

LYNX_NOINLINE void frob16_conj136_prep_neon(
    const uint8_t* const in32[32],
    const uint8_t        pair_x[16],
    const uint8_t        pair_y[16],
    uint8_t* const       local_parities[4],
    std::size_t          loc_off,
    uint8_t* const       uv_buf[32],
    std::size_t          bytes) noexcept {
    const uint8x16_t m0f    = vdupq_n_u8(0x0Fu);
    const uint8x16_t lo_20  = neon_load_lo(0x20u), hi_20 = neon_load_hi(0x20u);
    const uint8x16_t m_lo16 = vreinterpretq_u8_u16(vdupq_n_u16(0x00FFu));

    std::size_t off = 0u;
    for (; off + 16u <= bytes; off += 16u) {
        for (uint32_t g = 0u; g < 4u; ++g) {
            uint8x16_t loc_g = vdupq_n_u8(0u);
            for (uint32_t c = 0u; c < 2u; ++c) {
                const uint32_t p0 = 4u * g + 2u * c;
                const uint32_t p1 = p0 + 1u;
                const uint8x16_t xa = vld1q_u8(in32[pair_x[p0]] + off);
                const uint8x16_t ya = vld1q_u8(in32[pair_y[p0]] + off);
                const uint8x16_t xb = vld1q_u8(in32[pair_x[p1]] + off);
                const uint8x16_t yb = vld1q_u8(in32[pair_y[p1]] + off);

                const uint8x16_t ua = veorq_u8(xa, ya);
                const uint8x16_t ub = veorq_u8(xb, yb);
                vst1q_u8(uv_buf[p0] + off, ua);
                vst1q_u8(uv_buf[p1] + off, ub);
                loc_g = veorq_u8(loc_g, veorq_u8(ua, ub));

                const uint8x16_t s1_ab = vbslq_u8(m_lo16, vreinterpretq_u8_u16(vshrq_n_u16(vreinterpretq_u16_u8(ua), 8)), ub);
                const uint8x16_t t1_ab = neon_gf8_mul_vec(s1_ab, lo_20, hi_20, m0f);

                const uint8x16_t va = vbslq_u8(
                    m_lo16,
                    veorq_u8(ya, t1_ab),
                    veorq_u8(xa, vreinterpretq_u8_u16(vshlq_n_u16(vreinterpretq_u16_u8(ua), 8))));
                const uint8x16_t vb = vbslq_u8(
                    m_lo16,
                    veorq_u8(yb, vreinterpretq_u8_u16(vshrq_n_u16(vreinterpretq_u16_u8(t1_ab), 8))),
                    veorq_u8(xb, vreinterpretq_u8_u16(vshlq_n_u16(vreinterpretq_u16_u8(ub), 8))));

                vst1q_u8(uv_buf[16u + p0] + off, va);
                vst1q_u8(uv_buf[16u + p1] + off, vb);
            }
            vst1q_u8(local_parities[g] + loc_off + off, loc_g);
        }
    }
    if (off < bytes) {
        const uint8_t* ti[32];
        uint8_t* tuv[32];
        for (uint32_t d = 0u; d < 32u; ++d) {
            ti[d]  = in32[d] + off;
            tuv[d] = uv_buf[d] + off;
        }
        frob16_conj136_prep_scalar(ti, pair_x, pair_y, local_parities, loc_off + off, tuv, bytes - off);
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
    constexpr std::size_t kStrip = 4096u;
    for (std::size_t strip_off = 0u; strip_off < bytes; strip_off += kStrip) {
        const std::size_t len = (bytes - strip_off > kStrip) ? kStrip : (bytes - strip_off);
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
            for (std::size_t s = 0u; s < sz; s += 16u) {
                const std::size_t cb = (sz - s > 16u) ? 16u : (sz - s);
                const uint8_t* g_srcs[16];
                uint8_t g_mat[4 * 16];
                for (std::size_t c = 0u; c < cb; ++c) {
                    g_srcs[c] = data_in[col + c] + strip_off;
                    for (std::size_t r = 0u; r < rows; ++r) {
                        g_mat[r * cb + c] = matrix[r * total_k + col + c];
                    }
                }
                xor_multi_region_neon(local_out[g] + strip_off, g_srcs, cb, len, s > 0u);
                if (rows > 0u) {
                    gf8_matvec_neon(g_mat, rows, cb, g_srcs, g_outs, len, acc_glob);
                }
                col += cb;
                acc_glob = true;
            }
        }
    }
}


namespace {

inline void neon_wire16_transpose_in(const uint8_t* src, uint8_t* dst, std::size_t pitch) noexcept {
    static constexpr uint8_t kRev4[16] = {0,8,4,12,2,10,6,14,1,9,5,13,3,11,7,15};
    uint8x16_t x[16];
    for (int j = 0; j < 16; ++j) x[j] = vld1q_u8(src + j * 16);
    for (int b = 0; b < 16; b += 2) {
        const uint8x16_t a = x[b], c = x[b+1];
        x[b] = vzip1q_u8(a, c); x[b+1] = vzip2q_u8(a, c);
    }
    for (int b = 0; b < 16; b += 4) for (int o = 0; o < 2; ++o) {
        const uint16x8_t a = vreinterpretq_u16_u8(x[b+o]), c = vreinterpretq_u16_u8(x[b+o+2]);
        x[b+o] = vreinterpretq_u8_u16(vzip1q_u16(a, c)); x[b+o+2] = vreinterpretq_u8_u16(vzip2q_u16(a, c));
    }
    for (int b = 0; b < 16; b += 8) for (int o = 0; o < 4; ++o) {
        const uint32x4_t a = vreinterpretq_u32_u8(x[b+o]), c = vreinterpretq_u32_u8(x[b+o+4]);
        x[b+o] = vreinterpretq_u8_u32(vzip1q_u32(a, c)); x[b+o+4] = vreinterpretq_u8_u32(vzip2q_u32(a, c));
    }
    for (int o = 0; o < 8; ++o) {
        const uint64x2_t a = vreinterpretq_u64_u8(x[o]), c = vreinterpretq_u64_u8(x[o+8]);
        x[o] = vreinterpretq_u8_u64(vzip1q_u64(a, c)); x[o+8] = vreinterpretq_u8_u64(vzip2q_u64(a, c));
    }
    for (int o = 0; o < 8; ++o) x[o] = veorq_u8(x[o], x[o+8]);
    for (int b = 0; b < 16; b += 8) for (int o = 0; o < 4; ++o) x[b+o] = veorq_u8(x[b+o], x[b+o+4]);
    for (int b = 0; b < 16; b += 4) for (int o = 0; o < 2; ++o) x[b+o] = veorq_u8(x[b+o], x[b+o+2]);
    for (int b = 0; b < 16; b += 2) x[b] = veorq_u8(x[b], x[b+1]);
    for (int h = 0; h < 16; ++h) vst1q_u8(dst + static_cast<std::size_t>(h) * pitch, x[kRev4[h]]);
}

inline void neon_wire16_transpose_out(const uint8_t* src, uint8_t* dst, std::size_t pitch) noexcept {
    static constexpr uint8_t kRev4[16] = {0,8,4,12,2,10,6,14,1,9,5,13,3,11,7,15};
    uint8x16_t x[16];
    for (int h = 0; h < 16; ++h) x[h] = vld1q_u8(src + static_cast<std::size_t>(h) * pitch);
    for (int b = 0; b < 16; b += 2) x[b] = veorq_u8(x[b], x[b+1]);
    for (int b = 0; b < 16; b += 4) for (int o = 0; o < 2; ++o) x[b+o] = veorq_u8(x[b+o], x[b+o+2]);
    for (int b = 0; b < 16; b += 8) for (int o = 0; o < 4; ++o) x[b+o] = veorq_u8(x[b+o], x[b+o+4]);
    for (int o = 0; o < 8; ++o) x[o] = veorq_u8(x[o], x[o+8]);
    for (int b = 0; b < 16; b += 2) {
        const uint8x16_t a = x[b], c = x[b+1];
        x[b] = vzip1q_u8(a, c); x[b+1] = vzip2q_u8(a, c);
    }
    for (int b = 0; b < 16; b += 4) for (int o = 0; o < 2; ++o) {
        const uint16x8_t a = vreinterpretq_u16_u8(x[b+o]), c = vreinterpretq_u16_u8(x[b+o+2]);
        x[b+o] = vreinterpretq_u8_u16(vzip1q_u16(a, c)); x[b+o+2] = vreinterpretq_u8_u16(vzip2q_u16(a, c));
    }
    for (int b = 0; b < 16; b += 8) for (int o = 0; o < 4; ++o) {
        const uint32x4_t a = vreinterpretq_u32_u8(x[b+o]), c = vreinterpretq_u32_u8(x[b+o+4]);
        x[b+o] = vreinterpretq_u8_u32(vzip1q_u32(a, c)); x[b+o+4] = vreinterpretq_u8_u32(vzip2q_u32(a, c));
    }
    for (int o = 0; o < 8; ++o) {
        const uint64x2_t a = vreinterpretq_u64_u8(x[o]), c = vreinterpretq_u64_u8(x[o+8]);
        x[o] = vreinterpretq_u8_u64(vzip1q_u64(a, c)); x[o+8] = vreinterpretq_u8_u64(vzip2q_u64(a, c));
    }
    for (int j = 0; j < 16; ++j) vst1q_u8(dst + j * 16, x[kRev4[j]]);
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
    #define LYNX_NEON_MULADD_Q(ACC, LO, HI, XL, XH)         (ACC) = veorq_u8((ACC), veorq_u8(vqtbl1q_u8((LO), (XL)), vqtbl1q_u8((HI), (XH))))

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
                        LYNX_NEON_MULADD_Q(y00, lo, hi, xl0, xh0);
                        LYNX_NEON_MULADD_Q(y01, lo, hi, xl1, xh1);
                        LYNX_NEON_MULADD_Q(y02, lo, hi, xl2, xh2);
                        LYNX_NEON_MULADD_Q(y03, lo, hi, xl3, xh3);
                    }
                    if (b1 != 0u) {
                        const uint8x16_t lo = neon_load_lo(b1), hi = neon_load_hi(b1);
                        LYNX_NEON_MULADD_Q(y10, lo, hi, xl0, xh0);
                        LYNX_NEON_MULADD_Q(y11, lo, hi, xl1, xh1);
                        LYNX_NEON_MULADD_Q(y12, lo, hi, xl2, xh2);
                        LYNX_NEON_MULADD_Q(y13, lo, hi, xl3, xh3);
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
                        LYNX_NEON_MULADD_Q(y00, lo, hi, xl0, xh0);
                        if (c_cnt > 1u) LYNX_NEON_MULADD_Q(y01, lo, hi, xl1, xh1);
                        if (c_cnt > 2u) LYNX_NEON_MULADD_Q(y02, lo, hi, xl2, xh2);
                        if (c_cnt > 3u) LYNX_NEON_MULADD_Q(y03, lo, hi, xl3, xh3);
                    }
                    if (b1 != 0u) {
                        const uint8x16_t lo = neon_load_lo(b1), hi = neon_load_hi(b1);
                        LYNX_NEON_MULADD_Q(y10, lo, hi, xl0, xh0);
                        if (c_cnt > 1u) LYNX_NEON_MULADD_Q(y11, lo, hi, xl1, xh1);
                        if (c_cnt > 2u) LYNX_NEON_MULADD_Q(y12, lo, hi, xl2, xh2);
                        if (c_cnt > 3u) LYNX_NEON_MULADD_Q(y13, lo, hi, xl3, xh3);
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
    #undef LYNX_NEON_MULADD_Q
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
            if (m0) y0 = veorq_u8(y0, veorq_u8(vqtbl1q_u8(neon_load_lo(m0), xl), vqtbl1q_u8(neon_load_hi(m0), xh)));
            if (m1) y1 = veorq_u8(y1, veorq_u8(vqtbl1q_u8(neon_load_lo(m1), xl), vqtbl1q_u8(neon_load_hi(m1), xh)));
            if (m2) y2 = veorq_u8(y2, veorq_u8(vqtbl1q_u8(neon_load_lo(m2), xl), vqtbl1q_u8(neon_load_hi(m2), xh)));
            if (m3) y3 = veorq_u8(y3, veorq_u8(vqtbl1q_u8(neon_load_lo(m3), xl), vqtbl1q_u8(neon_load_hi(m3), xh)));
            if (m4) y4 = veorq_u8(y4, veorq_u8(vqtbl1q_u8(neon_load_lo(m4), xl), vqtbl1q_u8(neon_load_hi(m4), xh)));
            if (m5) y5 = veorq_u8(y5, veorq_u8(vqtbl1q_u8(neon_load_lo(m5), xl), vqtbl1q_u8(neon_load_hi(m5), xh)));
            if (m6) y6 = veorq_u8(y6, veorq_u8(vqtbl1q_u8(neon_load_lo(m6), xl), vqtbl1q_u8(neon_load_hi(m6), xh)));
            if (m7) y7 = veorq_u8(y7, veorq_u8(vqtbl1q_u8(neon_load_lo(m7), xl), vqtbl1q_u8(neon_load_hi(m7), xh)));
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
    const uint8x16_t lo07 = neon_load_lo(0x07u), hi07 = neon_load_hi(0x07u), m0f = vdupq_n_u8(0x0Fu);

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
                    alignas(64) uint8_t pad[256];
                    std::memcpy(pad, cell, rem * 16u);
                    std::memset(pad + rem * 16u, 0, (16u - rem) * 16u);
                    neon_wire16_transpose_in(pad, wcell, pitch);
                }
            }
        }
        for (uint32_t h = 1u; h <= 15u; ++h) {
            const uint8_t* x_in = (h == 1u) ? work : (p + ((h - 1u) & 1u) * pitch);
            neon_wire16_step(dim, B, x_in, work + h * pitch, p + (h & 1u) * pitch, nullptr);
        }
        neon_wire16_dense(dim2, inv, p + pitch, last);
        neon_wire16_step(dim, B, last, nullptr, p + pitch, nullptr);
        for (std::size_t k = 0u; k < active_bytes; k += 16u) {
            const uint8x16_t wk = vld1q_u8(work + k);
            const uint8x16_t pk = vld1q_u8(p + pitch + k);
            vst1q_u8(work + k, veorq_u8(wk, neon_gf8_mul_vec(pk, lo07, hi07, m0f)));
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
                    alignas(64) uint8_t pad[256];
                    neon_wire16_transpose_out(wcell, pad, pitch);
                    std::memcpy(cell, pad, rem * 16u);
                }
            }
        }
    }
}

} // namespace lynx_internal
