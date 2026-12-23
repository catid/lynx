/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_r6_kernels_wasm_simd128.cpp — Isolated WebAssembly SIMD128 Lynx r = 6 Kernels.
 * Scoped flags: -msimd128
 * Uses wasm_i8x16_swizzle split-nibble GF(2^8) (0x11D) & E_2/E_4 tower arithmetic
 * with V8-friendly wasm_v128_and(wasm_u16x8_shr(x, 4), mask_0f) high-nibble extraction.
 * Zero COMDATs, zero .init_array, zero heap allocations.
 */

#include "core/lynx_internal.hpp"
#include "profiles/clay_r6/clay_r6_kernels.hpp"

#if defined(__wasm__) && defined(__wasm_simd128__) && defined(LYNX_HAS_WASM_SIMD128_KERNELS)
#include <wasm_simd128.h>
#endif
#include <cstring>

namespace lynx_clay_r6 {

#if defined(__wasm__) && defined(__wasm_simd128__) && defined(LYNX_HAS_WASM_SIMD128_KERNELS)

namespace {

#if defined(__GNUC__) || defined(__clang__)
#define LYNX_WASM_R6_INLINE __attribute__((always_inline)) inline
#else
#define LYNX_WASM_R6_INLINE inline
#endif

LYNX_WASM_R6_INLINE uint8_t wasm_mul_b(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        lynx_internal::kGf8Tables.lo[c][x & 0x0Fu] ^
        lynx_internal::kGf8Tables.hi[c][x >> 4u]);
}

LYNX_WASM_R6_INLINE v128_t wasm_xor3(v128_t a, v128_t b, v128_t c) noexcept {
    return wasm_v128_xor(a, wasm_v128_xor(b, c));
}

LYNX_WASM_R6_INLINE v128_t wasm_hi_nib(v128_t x, v128_t m0f) noexcept {
    return wasm_v128_and(wasm_u16x8_shr(x, 4), m0f);
}

LYNX_WASM_R6_INLINE v128_t wasm_swizzle_nib(v128_t tbl, v128_t nib_0_15) noexcept {
#if defined(__wasm_relaxed_simd__)
    return wasm_i8x16_relaxed_swizzle(tbl, nib_0_15);
#else
    return wasm_i8x16_swizzle(tbl, nib_0_15);
#endif
}

LYNX_WASM_R6_INLINE v128_t wasm_mul128_nib(v128_t x, v128_t x_lo, v128_t x_hi, uint8_t c) noexcept {
    if (c == 0u) return wasm_i8x16_splat(0);
    if (c == 1u) return x;
    const v128_t tlo = wasm_v128_load(lynx_internal::kGf8Tables.lo[c]);
    const v128_t thi = wasm_v128_load(lynx_internal::kGf8Tables.hi[c]);
    return wasm_v128_xor(wasm_swizzle_nib(tlo, x_lo), wasm_swizzle_nib(thi, x_hi));
}

LYNX_WASM_R6_INLINE v128_t wasm_mul128(v128_t x, uint8_t c, v128_t m0f) noexcept {
    if (c == 0u) return wasm_i8x16_splat(0);
    if (c == 1u) return x;
    const v128_t tlo = wasm_v128_load(lynx_internal::kGf8Tables.lo[c]);
    const v128_t thi = wasm_v128_load(lynx_internal::kGf8Tables.hi[c]);
    const v128_t lo  = wasm_v128_and(x, m0f);
    const v128_t hi  = wasm_hi_nib(x, m0f);
    return wasm_v128_xor(wasm_swizzle_nib(tlo, lo), wasm_swizzle_nib(thi, hi));
}

LYNX_WASM_R6_INLINE v128_t wasm_mul128_tbl(v128_t x, v128_t tlo, v128_t thi, v128_t m0f) noexcept {
    const v128_t lo = wasm_v128_and(x, m0f);
    const v128_t hi = wasm_hi_nib(x, m0f);
    return wasm_v128_xor(wasm_swizzle_nib(tlo, lo), wasm_swizzle_nib(thi, hi));
}

LYNX_WASM_R6_INLINE v128_t wasm_madd128_nib(v128_t acc, v128_t x_lo, v128_t x_hi, v128_t tlo, v128_t thi) noexcept {
    return wasm_xor3(acc, wasm_swizzle_nib(tlo, x_lo), wasm_swizzle_nib(thi, x_hi));
}

template <unsigned A, unsigned B, unsigned C>
LYNX_WASM_R6_INLINE void madd_column(v128_t x, v128_t& a, v128_t& b, v128_t& c, v128_t m0f) noexcept {
    const v128_t lo = wasm_v128_and(x, m0f);
    const v128_t hi = wasm_hi_nib(x, m0f);
    const auto* t = &lynx_internal::kGf8Tables;
    a = wasm_madd128_nib(a, lo, hi, wasm_v128_load(t->lo[A]), wasm_v128_load(t->hi[A]));
    if constexpr (B == C) {
        const v128_t term = wasm_v128_xor(
            wasm_i8x16_swizzle(wasm_v128_load(t->lo[B]), lo),
            wasm_i8x16_swizzle(wasm_v128_load(t->hi[B]), hi));
        b = wasm_v128_xor(b, term);
        c = wasm_v128_xor(c, term);
    } else {
        b = wasm_madd128_nib(b, lo, hi, wasm_v128_load(t->lo[B]), wasm_v128_load(t->hi[B]));
        c = wasm_madd128_nib(c, lo, hi, wasm_v128_load(t->lo[C]), wasm_v128_load(t->hi[C]));
    }
}

template <bool kFull6>
LYNX_NOINLINE void wasm_asr_rs_encode_impl(
    const uint8_t* const* srcs,
    std::size_t           cols,
    uint8_t* const*       dsts,
    std::size_t           rows_out,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    const v128_t m0f  = wasm_i8x16_splat(0x0F);
    const v128_t zero = wasm_i8x16_splat(0);
    const v128_t lo1  = wasm_v128_load(lynx_internal::kGf8Tables.lo[206u]);
    const v128_t hi1  = wasm_v128_load(lynx_internal::kGf8Tables.hi[206u]);
    const v128_t lo2  = wasm_v128_load(lynx_internal::kGf8Tables.lo[230u]);
    const v128_t hi2  = wasm_v128_load(lynx_internal::kGf8Tables.hi[230u]);
    const v128_t lob  = wasm_v128_load(lynx_internal::kGf8Tables.lo[8u]);
    const v128_t hib  = wasm_v128_load(lynx_internal::kGf8Tables.hi[8u]);

    std::size_t i = 0u;
    for (; i + 32u <= bytes; i += 32u) {
        v128_t p0a = zero, p0b = zero;
        v128_t p1a = zero, p1b = zero;
        v128_t p2a = zero, p2b = zero;
        v128_t p3a = zero, p3b = zero;
        v128_t p4a = zero, p4b = zero;
        v128_t aa  = zero, ab  = zero;

        alignas(16) static constexpr uint8_t kZero32[32]{};
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t* sp = srcs[c];
            const uint8_t* rp = (sp != nullptr) ? (sp + i) : kZero32;
            {
                const v128_t da  = wasm_v128_load(rp);
                if constexpr (kFull6) {
                    aa = wasm_madd128_nib(da, wasm_v128_and(aa, m0f), wasm_hi_nib(aa, m0f), lob, hib);
                }
                const v128_t fa  = wasm_v128_xor(da, p4a);
                const v128_t fal = wasm_v128_and(fa, m0f), fah = wasm_hi_nib(fa, m0f);
                const v128_t t1a = wasm_v128_xor(wasm_i8x16_swizzle(lo1, fal), wasm_i8x16_swizzle(hi1, fah));
                const v128_t t2a = wasm_v128_xor(wasm_i8x16_swizzle(lo2, fal), wasm_i8x16_swizzle(hi2, fah));
                p4a = wasm_v128_xor(p3a, t1a); p3a = wasm_v128_xor(p2a, t2a);
                p2a = wasm_v128_xor(p1a, t2a); p1a = wasm_v128_xor(p0a, t1a);
                p0a = fa;
            }
            {
                const v128_t db  = wasm_v128_load(rp + 16u);
                if constexpr (kFull6) {
                    ab = wasm_madd128_nib(db, wasm_v128_and(ab, m0f), wasm_hi_nib(ab, m0f), lob, hib);
                }
                const v128_t fb  = wasm_v128_xor(db, p4b);
                const v128_t fbl = wasm_v128_and(fb, m0f), fbh = wasm_hi_nib(fb, m0f);
                const v128_t t1b = wasm_v128_xor(wasm_i8x16_swizzle(lo1, fbl), wasm_i8x16_swizzle(hi1, fbh));
                const v128_t t2b = wasm_v128_xor(wasm_i8x16_swizzle(lo2, fbl), wasm_i8x16_swizzle(hi2, fbh));
                p4b = wasm_v128_xor(p3b, t1b); p3b = wasm_v128_xor(p2b, t2b);
                p2b = wasm_v128_xor(p1b, t2b); p1b = wasm_v128_xor(p0b, t1b);
                p0b = fb;
            }
        }
        v128_t p5a = zero, p5b = zero;
        if constexpr (kFull6) {
            p5a = wasm_v128_xor(wasm_mul128_tbl(aa,  lob, hib, m0f), p4a);
            p5b = wasm_v128_xor(wasm_mul128_tbl(ab,  lob, hib, m0f), p4b);
            p5a = wasm_v128_xor(wasm_mul128_tbl(p5a, lob, hib, m0f), p3a);
            p5b = wasm_v128_xor(wasm_mul128_tbl(p5b, lob, hib, m0f), p3b);
            p5a = wasm_v128_xor(wasm_mul128_tbl(p5a, lob, hib, m0f), p2a);
            p5b = wasm_v128_xor(wasm_mul128_tbl(p5b, lob, hib, m0f), p2b);
            p5a = wasm_v128_xor(wasm_mul128_tbl(p5a, lob, hib, m0f), p1a);
            p5b = wasm_v128_xor(wasm_mul128_tbl(p5b, lob, hib, m0f), p1b);
            p5a = wasm_v128_xor(wasm_mul128_tbl(p5a, lob, hib, m0f), p0a);
            p5b = wasm_v128_xor(wasm_mul128_tbl(p5b, lob, hib, m0f), p0b);
        }
        if (accumulate) {
            p0a = wasm_v128_xor(p0a, wasm_v128_load(dsts[0] + i)); p0b = wasm_v128_xor(p0b, wasm_v128_load(dsts[0] + i + 16u));
            p1a = wasm_v128_xor(p1a, wasm_v128_load(dsts[1] + i)); p1b = wasm_v128_xor(p1b, wasm_v128_load(dsts[1] + i + 16u));
            p2a = wasm_v128_xor(p2a, wasm_v128_load(dsts[2] + i)); p2b = wasm_v128_xor(p2b, wasm_v128_load(dsts[2] + i + 16u));
            p3a = wasm_v128_xor(p3a, wasm_v128_load(dsts[3] + i)); p3b = wasm_v128_xor(p3b, wasm_v128_load(dsts[3] + i + 16u));
            if constexpr (kFull6) {
                p4a = wasm_v128_xor(p4a, wasm_v128_load(dsts[4] + i)); p4b = wasm_v128_xor(p4b, wasm_v128_load(dsts[4] + i + 16u));
                p5a = wasm_v128_xor(p5a, wasm_v128_load(dsts[5] + i)); p5b = wasm_v128_xor(p5b, wasm_v128_load(dsts[5] + i + 16u));
            }
        }
        wasm_v128_store(dsts[0] + i, p0a); wasm_v128_store(dsts[0] + i + 16u, p0b);
        wasm_v128_store(dsts[1] + i, p1a); wasm_v128_store(dsts[1] + i + 16u, p1b);
        wasm_v128_store(dsts[2] + i, p2a); wasm_v128_store(dsts[2] + i + 16u, p2b);
        wasm_v128_store(dsts[3] + i, p3a); wasm_v128_store(dsts[3] + i + 16u, p3b);
        if constexpr (kFull6) {
            wasm_v128_store(dsts[4] + i, p4a); wasm_v128_store(dsts[4] + i + 16u, p4b);
            wasm_v128_store(dsts[5] + i, p5a); wasm_v128_store(dsts[5] + i + 16u, p5b);
        }
    }
    for (; i + 16u <= bytes; i += 16u) {
        v128_t p0 = zero, p1 = zero, p2 = zero, p3 = zero, p4 = zero, aa = zero;
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t* sp = srcs[c];
            const v128_t d  = (sp != nullptr) ? wasm_v128_load(sp + i) : zero;
            const v128_t f  = wasm_v128_xor(d, p4);
            const v128_t fl = wasm_v128_and(f, m0f), fh = wasm_hi_nib(f, m0f);
            const v128_t t1 = wasm_v128_xor(wasm_i8x16_swizzle(lo1, fl), wasm_i8x16_swizzle(hi1, fh));
            const v128_t t2 = wasm_v128_xor(wasm_i8x16_swizzle(lo2, fl), wasm_i8x16_swizzle(hi2, fh));
            p4 = wasm_v128_xor(p3, t1); p3 = wasm_v128_xor(p2, t2);
            p2 = wasm_v128_xor(p1, t2); p1 = wasm_v128_xor(p0, t1);
            p0 = f;
            if constexpr (kFull6) aa = wasm_madd128_nib(d, wasm_v128_and(aa, m0f), wasm_hi_nib(aa, m0f), lob, hib);
        }
        v128_t p5 = zero;
        if constexpr (kFull6) {
            p5 = wasm_v128_xor(wasm_mul128_tbl(aa, lob, hib, m0f), p4);
            p5 = wasm_v128_xor(wasm_mul128_tbl(p5, lob, hib, m0f), p3);
            p5 = wasm_v128_xor(wasm_mul128_tbl(p5, lob, hib, m0f), p2);
            p5 = wasm_v128_xor(wasm_mul128_tbl(p5, lob, hib, m0f), p1);
            p5 = wasm_v128_xor(wasm_mul128_tbl(p5, lob, hib, m0f), p0);
        }
        if (accumulate) {
            p0 = wasm_v128_xor(p0, wasm_v128_load(dsts[0] + i)); p1 = wasm_v128_xor(p1, wasm_v128_load(dsts[1] + i));
            p2 = wasm_v128_xor(p2, wasm_v128_load(dsts[2] + i)); p3 = wasm_v128_xor(p3, wasm_v128_load(dsts[3] + i));
            if constexpr (kFull6) { p4 = wasm_v128_xor(p4, wasm_v128_load(dsts[4] + i)); p5 = wasm_v128_xor(p5, wasm_v128_load(dsts[5] + i)); }
        }
        wasm_v128_store(dsts[0] + i, p0); wasm_v128_store(dsts[1] + i, p1);
        wasm_v128_store(dsts[2] + i, p2); wasm_v128_store(dsts[3] + i, p3);
        if constexpr (kFull6) { wasm_v128_store(dsts[4] + i, p4); wasm_v128_store(dsts[5] + i, p5); }
    }
    for (; i < bytes; ++i) {
        uint8_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, acc = 0u;
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t d  = (srcs[c] != nullptr) ? srcs[c][i] : 0u;
            const uint8_t f  = static_cast<uint8_t>(d ^ p4);
            const uint8_t t1 = wasm_mul_b(206u, f);
            const uint8_t t2 = wasm_mul_b(230u, f);
            p4 = static_cast<uint8_t>(p3 ^ t1); p3 = static_cast<uint8_t>(p2 ^ t2);
            p2 = static_cast<uint8_t>(p1 ^ t2); p1 = static_cast<uint8_t>(p0 ^ t1);
            p0 = f;
            if constexpr (kFull6) acc = static_cast<uint8_t>(wasm_mul_b(8u, acc) ^ d);
        }
        uint8_t out[6] = {p0, p1, p2, p3, p4, 0u};
        if constexpr (kFull6) {
            out[5] = static_cast<uint8_t>(
                wasm_mul_b(38u, acc) ^ wasm_mul_b(205u, p4) ^ wasm_mul_b(58u, p3) ^
                wasm_mul_b(64u, p2)  ^ wasm_mul_b(8u, p1)   ^ p0);
        }
        for (std::size_t r = 0u; r < rows_out; ++r) {
            dsts[r][i] = accumulate ? static_cast<uint8_t>(dsts[r][i] ^ out[r]) : out[r];
        }
    }
}

#undef LYNX_WASM_R6_INLINE

} // namespace

LYNX_NOINLINE void clay_r6_xorsym_20mul_10to6_wasm_simd128(
    const uint8_t* const srcs[10],
    uint8_t* const       dsts[6],
    std::size_t          bytes,
    bool                 /*stream_out*/) noexcept {
    const v128_t m0f = wasm_i8x16_splat(0x0F);
    std::size_t i = 0u;
    for (; bytes - i >= 16u; i += 16u) {
        const v128_t y0 = wasm_v128_load(srcs[1] + i);
        const v128_t y1 = wasm_v128_load(srcs[3] + i);
        const v128_t y2 = wasm_v128_load(srcs[5] + i);
        const v128_t y3 = wasm_v128_load(srcs[7] + i);
        const v128_t y4 = wasm_v128_load(srcs[9] + i);
        const v128_t s0 = wasm_v128_xor(y0, wasm_v128_load(srcs[0] + i));
        const v128_t s1 = wasm_v128_xor(y1, wasm_v128_load(srcs[2] + i));
        const v128_t s2 = wasm_v128_xor(y2, wasm_v128_load(srcs[4] + i));
        const v128_t s3 = wasm_v128_xor(y3, wasm_v128_load(srcs[6] + i));
        const v128_t s4 = wasm_v128_xor(y4, wasm_v128_load(srcs[8] + i));
        const v128_t Y  = wasm_v128_xor(wasm_v128_xor(y0, y1), wasm_v128_xor(y2, y3));
        const v128_t W  = wasm_v128_xor(wasm_v128_xor(s0, s1), wasm_v128_xor(s2, s3));

        const v128_t y04 = wasm_v128_xor(y0, y4);
        v128_t a = wasm_v128_xor(y04, y1);
        v128_t b = wasm_v128_xor(y04, y2);
        v128_t c = wasm_v128_xor(y04, y3);
        madd_column<129, 191, 191>(s0, a, b, c, m0f);
        madd_column<175,  98,  76>(s1, a, b, c, m0f);
        madd_column<210,   6,  85>(s2, a, b, c, m0f);
        madd_column<254, 223, 160>(s3, a, b, c, m0f);
        madd_column<  3,   5,   7>(s4, a, b, c, m0f);
        madd_column< 22, 104, 126>(Y,  a, b, c, m0f);
        wasm_v128_store(dsts[0] + i, a);
        wasm_v128_store(dsts[2] + i, b);
        wasm_v128_store(dsts[4] + i, c);
        const v128_t s04 = wasm_v128_xor(s0, s4);
        a = wasm_xor3(a, s04, s1);
        b = wasm_xor3(b, s04, s2);
        c = wasm_xor3(c, s04, s3);
        madd_column<22, 104, 126>(W, a, b, c, m0f);
        wasm_v128_store(dsts[1] + i, a);
        wasm_v128_store(dsts[3] + i, b);
        wasm_v128_store(dsts[5] + i, c);
    }
    if (i != bytes) {
        const uint8_t* in[10];
        uint8_t* out[6];
        for (unsigned j = 0u; j < 10u; ++j) in[j] = srcs[j] + i;
        for (unsigned j = 0u; j < 6u;  ++j) out[j] = dsts[j] + i;
        clay_r6_xorsym_20mul_10to6_scalar(in, out, bytes - i, false);
    }
}

LYNX_NOINLINE void clay_r6_xorsym_pair_10in_wasm_simd128(
    const uint8_t* const       p_ord[10],
    uint8_t*                   out_u,
    uint8_t*                   out_v,
    std::size_t                bytes,
    const ClayR6XorSymPairOrd* desc,
    bool                       accumulate,
    bool                       /*stream_out*/) noexcept {
    const v128_t m0f = wasm_i8x16_splat(0x0F);
    const uint8_t a0 = desc->a_ord[0], a1 = desc->a_ord[1], a2 = desc->a_ord[2];
    const uint8_t a3 = desc->a_ord[3], a4 = desc->a_ord[4], lam = desc->lam;
    const v128_t lo_a0  = wasm_v128_load(lynx_internal::kGf8Tables.lo[a0]);
    const v128_t hi_a0  = wasm_v128_load(lynx_internal::kGf8Tables.hi[a0]);
    const v128_t lo_a1  = wasm_v128_load(lynx_internal::kGf8Tables.lo[a1]);
    const v128_t hi_a1  = wasm_v128_load(lynx_internal::kGf8Tables.hi[a1]);
    const v128_t lo_a2  = wasm_v128_load(lynx_internal::kGf8Tables.lo[a2]);
    const v128_t hi_a2  = wasm_v128_load(lynx_internal::kGf8Tables.hi[a2]);
    const v128_t lo_a3  = wasm_v128_load(lynx_internal::kGf8Tables.lo[a3]);
    const v128_t hi_a3  = wasm_v128_load(lynx_internal::kGf8Tables.hi[a3]);
    const v128_t lo_a4  = wasm_v128_load(lynx_internal::kGf8Tables.lo[a4]);
    const v128_t hi_a4  = wasm_v128_load(lynx_internal::kGf8Tables.hi[a4]);
    const v128_t lo_lam = wasm_v128_load(lynx_internal::kGf8Tables.lo[lam]);
    const v128_t hi_lam = wasm_v128_load(lynx_internal::kGf8Tables.hi[lam]);

    auto step = [&](std::size_t idx) noexcept {
        const v128_t y0 = wasm_v128_load(p_ord[1] + idx);
        const v128_t s0 = wasm_v128_xor(wasm_v128_load(p_ord[0] + idx), y0);
        const v128_t y1 = wasm_v128_load(p_ord[3] + idx);
        const v128_t s1 = wasm_v128_xor(wasm_v128_load(p_ord[2] + idx), y1);
        const v128_t y2 = wasm_v128_load(p_ord[5] + idx);
        const v128_t s2 = wasm_v128_xor(wasm_v128_load(p_ord[4] + idx), y2);
        const v128_t y3 = wasm_v128_load(p_ord[7] + idx);
        const v128_t s3 = wasm_v128_xor(wasm_v128_load(p_ord[6] + idx), y3);
        const v128_t y4 = wasm_v128_load(p_ord[9] + idx);
        const v128_t s4 = wasm_v128_xor(wasm_v128_load(p_ord[8] + idx), y4);

        const v128_t Y = wasm_v128_xor(wasm_v128_xor(y1, y2), wasm_v128_xor(y3, y4));
        const v128_t W = wasm_v128_xor(wasm_v128_xor(s1, s2), wasm_v128_xor(s3, s4));
        v128_t as = wasm_v128_xor(wasm_mul128_tbl(s0, lo_a0, hi_a0, m0f), wasm_mul128_tbl(s1, lo_a1, hi_a1, m0f));
        as = wasm_v128_xor(as, wasm_v128_xor(wasm_mul128_tbl(s2, lo_a2, hi_a2, m0f), wasm_mul128_tbl(s3, lo_a3, hi_a3, m0f)));
        as = wasm_v128_xor(as, wasm_mul128_tbl(s4, lo_a4, hi_a4, m0f));
        v128_t u = wasm_v128_xor(as, wasm_v128_xor(wasm_mul128_tbl(Y, lo_lam, hi_lam, m0f), wasm_xor3(y0, y3, y4)));
        v128_t v = wasm_v128_xor(u,  wasm_v128_xor(wasm_mul128_tbl(W, lo_lam, hi_lam, m0f), wasm_xor3(s0, s3, s4)));
        if (accumulate) {
            u = wasm_v128_xor(u, wasm_v128_load(out_u + idx));
            v = wasm_v128_xor(v, wasm_v128_load(out_v + idx));
        }
        wasm_v128_store(out_u + idx, u);
        wasm_v128_store(out_v + idx, v);
    };

    std::size_t i = 0u;
    for (; bytes - i >= 32u; i += 32u) {
        step(i);
        step(i + 16u);
    }
    if (bytes - i >= 16u) {
        step(i);
        i += 16u;
    }
    for (; i < bytes; ++i) {
        const uint8_t y0 = p_ord[1][i], s0 = static_cast<uint8_t>(p_ord[0][i] ^ y0);
        const uint8_t y1 = p_ord[3][i], s1 = static_cast<uint8_t>(p_ord[2][i] ^ y1);
        const uint8_t y2 = p_ord[5][i], s2 = static_cast<uint8_t>(p_ord[4][i] ^ y2);
        const uint8_t y3 = p_ord[7][i], s3 = static_cast<uint8_t>(p_ord[6][i] ^ y3);
        const uint8_t y4 = p_ord[9][i], s4 = static_cast<uint8_t>(p_ord[8][i] ^ y4);
        const uint8_t Y  = static_cast<uint8_t>(y1 ^ y2 ^ y3 ^ y4);
        const uint8_t W  = static_cast<uint8_t>(s1 ^ s2 ^ s3 ^ s4);
        const uint8_t as = static_cast<uint8_t>(
            wasm_mul_b(a0, s0) ^ wasm_mul_b(a1, s1) ^ wasm_mul_b(a2, s2) ^
            wasm_mul_b(a3, s3) ^ wasm_mul_b(a4, s4));
        const uint8_t u = static_cast<uint8_t>(as ^ wasm_mul_b(lam, Y) ^ y3 ^ y4 ^ y0);
        const uint8_t v = static_cast<uint8_t>(u  ^ wasm_mul_b(lam, W) ^ s3 ^ s4 ^ s0);
        if (accumulate) {
            out_u[i] = static_cast<uint8_t>(out_u[i] ^ u);
            out_v[i] = static_cast<uint8_t>(out_v[i] ^ v);
        } else {
            out_u[i] = u;
            out_v[i] = v;
        }
    }
}

LYNX_NOINLINE void clay_r6_matvec_3rows_wasm_simd128(
    const uint8_t* const* srcs,
    std::size_t           cols,
    uint8_t*              dst0,
    uint8_t*              dst1,
    uint8_t*              dst2,
    std::size_t           rows_active,
    const uint8_t*        c0,
    const uint8_t*        c1,
    const uint8_t*        c2,
    std::size_t           bytes,
    bool                  accumulate,
    bool                  /*stream_out*/) noexcept {
    if (rows_active == 0u || bytes == 0u) return;
    const v128_t m0f  = wasm_i8x16_splat(0x0F);
    const v128_t zero = wasm_i8x16_splat(0);
    std::size_t i = 0u;
    for (; i + 32u <= bytes; i += 32u) {
        v128_t r00 = accumulate ? wasm_v128_load(dst0 + i)       : zero;
        v128_t r01 = accumulate ? wasm_v128_load(dst0 + i + 16u) : zero;
        v128_t r10 = (accumulate && rows_active >= 2u) ? wasm_v128_load(dst1 + i)       : zero;
        v128_t r11 = (accumulate && rows_active >= 2u) ? wasm_v128_load(dst1 + i + 16u) : zero;
        v128_t r20 = (accumulate && rows_active >= 3u) ? wasm_v128_load(dst2 + i)       : zero;
        v128_t r21 = (accumulate && rows_active >= 3u) ? wasm_v128_load(dst2 + i + 16u) : zero;

        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t k0 = c0[c];
            const uint8_t k1 = (rows_active >= 2u) ? c1[c] : 0u;
            const uint8_t k2 = (rows_active >= 3u) ? c2[c] : 0u;
            if ((k0 | k1 | k2) == 0u) continue;
            const v128_t x0 = wasm_v128_load(srcs[c] + i);
            const v128_t x1 = wasm_v128_load(srcs[c] + i + 16u);
            const v128_t x0_lo = wasm_v128_and(x0, m0f);
            const v128_t x0_hi = wasm_hi_nib(x0, m0f);
            const v128_t x1_lo = wasm_v128_and(x1, m0f);
            const v128_t x1_hi = wasm_hi_nib(x1, m0f);
            if (k0 != 0u) {
                const v128_t lo0 = wasm_v128_load(lynx_internal::kGf8Tables.lo[k0]);
                const v128_t hi0 = wasm_v128_load(lynx_internal::kGf8Tables.hi[k0]);
                r00 = wasm_madd128_nib(r00, x0_lo, x0_hi, lo0, hi0);
                r01 = wasm_madd128_nib(r01, x1_lo, x1_hi, lo0, hi0);
            }
            if (rows_active >= 2u && k1 != 0u) {
                const v128_t lo1 = wasm_v128_load(lynx_internal::kGf8Tables.lo[k1]);
                const v128_t hi1 = wasm_v128_load(lynx_internal::kGf8Tables.hi[k1]);
                r10 = wasm_madd128_nib(r10, x0_lo, x0_hi, lo1, hi1);
                r11 = wasm_madd128_nib(r11, x1_lo, x1_hi, lo1, hi1);
            }
            if (rows_active >= 3u && k2 != 0u) {
                const v128_t lo2 = wasm_v128_load(lynx_internal::kGf8Tables.lo[k2]);
                const v128_t hi2 = wasm_v128_load(lynx_internal::kGf8Tables.hi[k2]);
                r20 = wasm_madd128_nib(r20, x0_lo, x0_hi, lo2, hi2);
                r21 = wasm_madd128_nib(r21, x1_lo, x1_hi, lo2, hi2);
            }
        }
        wasm_v128_store(dst0 + i, r00); wasm_v128_store(dst0 + i + 16u, r01);
        if (rows_active >= 2u) { wasm_v128_store(dst1 + i, r10); wasm_v128_store(dst1 + i + 16u, r11); }
        if (rows_active >= 3u) { wasm_v128_store(dst2 + i, r20); wasm_v128_store(dst2 + i + 16u, r21); }
    }
    for (; i + 16u <= bytes; i += 16u) {
        v128_t r0 = accumulate ? wasm_v128_load(dst0 + i) : zero;
        v128_t r1 = (accumulate && rows_active >= 2u) ? wasm_v128_load(dst1 + i) : zero;
        v128_t r2 = (accumulate && rows_active >= 3u) ? wasm_v128_load(dst2 + i) : zero;
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t k0 = c0[c];
            const uint8_t k1 = (rows_active >= 2u) ? c1[c] : 0u;
            const uint8_t k2 = (rows_active >= 3u) ? c2[c] : 0u;
            if ((k0 | k1 | k2) == 0u) continue;
            const v128_t x = wasm_v128_load(srcs[c] + i);
            const v128_t x_lo = wasm_v128_and(x, m0f);
            const v128_t x_hi = wasm_hi_nib(x, m0f);
            if (k0 != 0u) r0 = wasm_madd128_nib(r0, x_lo, x_hi, wasm_v128_load(lynx_internal::kGf8Tables.lo[k0]), wasm_v128_load(lynx_internal::kGf8Tables.hi[k0]));
            if (rows_active >= 2u && k1 != 0u) r1 = wasm_madd128_nib(r1, x_lo, x_hi, wasm_v128_load(lynx_internal::kGf8Tables.lo[k1]), wasm_v128_load(lynx_internal::kGf8Tables.hi[k1]));
            if (rows_active >= 3u && k2 != 0u) r2 = wasm_madd128_nib(r2, x_lo, x_hi, wasm_v128_load(lynx_internal::kGf8Tables.lo[k2]), wasm_v128_load(lynx_internal::kGf8Tables.hi[k2]));
        }
        wasm_v128_store(dst0 + i, r0);
        if (rows_active >= 2u) wasm_v128_store(dst1 + i, r1);
        if (rows_active >= 3u) wasm_v128_store(dst2 + i, r2);
    }
    for (; i < bytes; ++i) {
        uint8_t r0 = accumulate ? dst0[i] : 0u;
        uint8_t r1 = (accumulate && rows_active >= 2u) ? dst1[i] : 0u;
        uint8_t r2 = (accumulate && rows_active >= 3u) ? dst2[i] : 0u;
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t k0 = c0[c];
            const uint8_t k1 = (rows_active >= 2u) ? c1[c] : 0u;
            const uint8_t k2 = (rows_active >= 3u) ? c2[c] : 0u;
            if ((k0 | k1 | k2) == 0u) continue;
            const uint8_t x = srcs[c][i];
            if (k0 != 0u) r0 = static_cast<uint8_t>(r0 ^ wasm_mul_b(k0, x));
            if (k1 != 0u) r1 = static_cast<uint8_t>(r1 ^ wasm_mul_b(k1, x));
            if (k2 != 0u) r2 = static_cast<uint8_t>(r2 ^ wasm_mul_b(k2, x));
        }
        dst0[i] = r0;
        if (rows_active >= 2u) dst1[i] = r1;
        if (rows_active >= 3u) dst2[i] = r2;
    }
}

LYNX_NOINLINE void clay_r6_asr_rs_encode_wasm_simd128(
    const uint8_t* const* srcs,
    std::size_t           cols,
    uint8_t* const*       dsts,
    std::size_t           rows_out,
    const uint8_t*        G_mat,
    std::size_t           bytes,
    bool                  accumulate,
    bool                  stream_out) noexcept {
    if (rows_out == 0u || bytes == 0u) return;
    if (rows_out == 6u) {
        wasm_asr_rs_encode_impl<true>(srcs, cols, dsts, 6u, bytes, accumulate);
    } else if (rows_out == 4u) {
        wasm_asr_rs_encode_impl<false>(srcs, cols, dsts, 4u, bytes, accumulate);
    } else {
        clay_r6_asr_rs_encode_scalar(srcs, cols, dsts, rows_out, G_mat, bytes, accumulate, stream_out);
    }
}

LYNX_NOINLINE void clay_r6_flat_e2_twist_add_wasm_simd128(
    const uint8_t* d0,
    const uint8_t* d1,
    const uint8_t* d2,
    const uint8_t* base_src,
    uint8_t*       dst,
    uint8_t        a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const uint8_t* bp = (base_src != nullptr) ? base_src : dst;
    const v128_t m0f = wasm_i8x16_splat(0x0F);
    const v128_t tlo = wasm_v128_load(lynx_internal::kGf8Tables.lo[a0]);
    const v128_t thi = wasm_v128_load(lynx_internal::kGf8Tables.hi[a0]);
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            v128_t wl = wasm_v128_load(d0 + blk + k);
            v128_t wh = wasm_v128_load(d0 + blk + 64u + k);
            if (d1 != nullptr) {
                wl = wasm_v128_xor(wl, wasm_v128_load(d1 + blk + k));
                wh = wasm_v128_xor(wh, wasm_v128_load(d1 + blk + 64u + k));
            }
            if (d2 != nullptr) {
                wl = wasm_v128_xor(wl, wasm_v128_load(d2 + blk + k));
                wh = wasm_v128_xor(wh, wasm_v128_load(d2 + blk + 64u + k));
            }
            wasm_v128_store(dst + blk + k,       wasm_v128_xor(wasm_v128_load(bp + blk + k), wasm_mul128_tbl(wh, tlo, thi, m0f)));
            wasm_v128_store(dst + blk + 64u + k, wasm_v128_xor(wasm_v128_load(bp + blk + 64u + k), wasm_v128_xor(wl, wh)));
        }
    }
}

LYNX_NOINLINE void clay_r6_flat_e4_twist_add_wasm_simd128(
    const uint8_t* const* srcs,
    std::size_t           src_count,
    const uint8_t*        base_src,
    uint8_t*              dst,
    uint8_t               c0,
    std::size_t           bytes,
    bool                  /*stream_out*/) noexcept {
    const uint8_t* bp = (base_src != nullptr) ? base_src : dst;
    const v128_t m0f  = wasm_i8x16_splat(0x0F);
    const v128_t zero = wasm_i8x16_splat(0);
    const v128_t tlo  = wasm_v128_load(lynx_internal::kGf8Tables.lo[c0]);
    const v128_t thi  = wasm_v128_load(lynx_internal::kGf8Tables.hi[c0]);
    for (std::size_t blk = 0u; blk + 256u <= bytes; blk += 256u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            v128_t x0 = zero, x1 = zero, x2 = zero, x3 = zero;
            for (std::size_t s = 0u; s < src_count; ++s) {
                const uint8_t* sp = srcs[s] + blk + k;
                x0 = wasm_v128_xor(x0, wasm_v128_load(sp));
                x1 = wasm_v128_xor(x1, wasm_v128_load(sp + 64u));
                x2 = wasm_v128_xor(x2, wasm_v128_load(sp + 128u));
                x3 = wasm_v128_xor(x3, wasm_v128_load(sp + 192u));
            }
            const v128_t r0 = wasm_v128_xor(wasm_v128_load(bp + blk + k),        wasm_mul128_tbl(x3, tlo, thi, m0f));
            const v128_t r1 = wasm_v128_xor(wasm_v128_load(bp + blk + 64u  + k), x0);
            const v128_t r2 = wasm_v128_xor(wasm_v128_load(bp + blk + 128u + k), wasm_v128_xor(x1, x3));
            const v128_t r3 = wasm_v128_xor(wasm_v128_load(bp + blk + 192u + k), wasm_v128_xor(x2, x3));
            wasm_v128_store(dst + blk + k,        r0);
            wasm_v128_store(dst + blk + 64u  + k, r1);
            wasm_v128_store(dst + blk + 128u + k, r2);
            wasm_v128_store(dst + blk + 192u + k, r3);
        }
    }
}

LYNX_NOINLINE void clay_r6_e2_lincomb_128_wasm_simd128(
    const uint8_t* const* srcs,
    std::size_t           cols,
    uint8_t*              dst0,
    uint8_t*              dst1,
    uint8_t*              dst2,
    uint8_t*              dst3,
    std::size_t           rows_active,
    const ClayR6E2Coeff*  row0,
    const ClayR6E2Coeff*  row1,
    const ClayR6E2Coeff*  row2,
    const ClayR6E2Coeff*  row3,
    std::size_t           bytes,
    bool                  accumulate,
    bool                  /*stream_out*/) noexcept {
    if (rows_active == 0u || bytes == 0u) return;
    const v128_t m0f  = wasm_i8x16_splat(0x0F);
    const v128_t zero = wasm_i8x16_splat(0);
    const std::size_t nr = (rows_active > 4u) ? 4u : rows_active;
    auto step_row = [&](const ClayR6E2Coeff cf,
                        v128_t xl, v128_t xh, v128_t xy,
                        v128_t xl_l, v128_t xl_h,
                        v128_t xh_l, v128_t xh_h,
                        v128_t xy_l, v128_t xy_h,
                        v128_t& al, v128_t& ah) noexcept {
        if (cf.kind == 0u) return;
        const v128_t p = wasm_mul128_nib(xl, xl_l, xl_h, cf.c0);
        al = wasm_v128_xor(al, wasm_v128_xor(p, wasm_mul128_nib(xh, xh_l, xh_h, cf.c1)));
        ah = wasm_v128_xor(ah, wasm_v128_xor(p, wasm_mul128_nib(xy, xy_l, xy_h, cf.c2)));
    };
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            v128_t a0l = accumulate ? wasm_v128_load(dst0 + blk + k)       : zero;
            v128_t a0h = accumulate ? wasm_v128_load(dst0 + blk + 64u + k) : zero;
            v128_t a1l = (nr >= 2u && accumulate) ? wasm_v128_load(dst1 + blk + k)       : zero;
            v128_t a1h = (nr >= 2u && accumulate) ? wasm_v128_load(dst1 + blk + 64u + k) : zero;
            v128_t a2l = (nr >= 3u && accumulate) ? wasm_v128_load(dst2 + blk + k)       : zero;
            v128_t a2h = (nr >= 3u && accumulate) ? wasm_v128_load(dst2 + blk + 64u + k) : zero;
            v128_t a3l = (nr >= 4u && accumulate) ? wasm_v128_load(dst3 + blk + k)       : zero;
            v128_t a3h = (nr >= 4u && accumulate) ? wasm_v128_load(dst3 + blk + 64u + k) : zero;

            for (std::size_t c = 0u; c < cols; ++c) {
                const ClayR6E2Coeff k0 = row0[c];
                const ClayR6E2Coeff k1 = (nr >= 2u) ? row1[c] : ClayR6E2Coeff{0u, 0u, 0u, 0u};
                const ClayR6E2Coeff k2 = (nr >= 3u) ? row2[c] : ClayR6E2Coeff{0u, 0u, 0u, 0u};
                const ClayR6E2Coeff k3 = (nr >= 4u) ? row3[c] : ClayR6E2Coeff{0u, 0u, 0u, 0u};
                if ((k0.kind | k1.kind | k2.kind | k3.kind) == 0u) continue;
                const v128_t xl   = wasm_v128_load(srcs[c] + blk + k);
                const v128_t xh   = wasm_v128_load(srcs[c] + blk + 64u + k);
                const v128_t xy   = wasm_v128_xor(xl, xh);
                const v128_t xl_l = wasm_v128_and(xl, m0f), xl_h = wasm_hi_nib(xl, m0f);
                const v128_t xh_l = wasm_v128_and(xh, m0f), xh_h = wasm_hi_nib(xh, m0f);
                const v128_t xy_l = wasm_v128_and(xy, m0f), xy_h = wasm_hi_nib(xy, m0f);
                step_row(k0, xl, xh, xy, xl_l, xl_h, xh_l, xh_h, xy_l, xy_h, a0l, a0h);
                if (nr >= 2u) step_row(k1, xl, xh, xy, xl_l, xl_h, xh_l, xh_h, xy_l, xy_h, a1l, a1h);
                if (nr >= 3u) step_row(k2, xl, xh, xy, xl_l, xl_h, xh_l, xh_h, xy_l, xy_h, a2l, a2h);
                if (nr >= 4u) step_row(k3, xl, xh, xy, xl_l, xl_h, xh_l, xh_h, xy_l, xy_h, a3l, a3h);
            }

            wasm_v128_store(dst0 + blk + k,       a0l);
            wasm_v128_store(dst0 + blk + 64u + k, a0h);
            if (nr >= 2u) {
                wasm_v128_store(dst1 + blk + k,       a1l);
                wasm_v128_store(dst1 + blk + 64u + k, a1h);
            }
            if (nr >= 3u) {
                wasm_v128_store(dst2 + blk + k,       a2l);
                wasm_v128_store(dst2 + blk + 64u + k, a2h);
            }
            if (nr >= 4u) {
                wasm_v128_store(dst3 + blk + k,       a3l);
                wasm_v128_store(dst3 + blk + 64u + k, a3h);
            }
        }
    }
}

LYNX_NOINLINE void clay_r6_e2_inv_z_peel_wasm_simd128(
    const uint8_t* rhs,
    const uint8_t* diag0,
    const uint8_t* diag1,
    uint8_t*       dst,
    uint8_t        g0,
    uint8_t        g1,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const v128_t m0f = wasm_i8x16_splat(0x0F);
    const v128_t tlo = wasm_v128_load(lynx_internal::kGf8Tables.lo[inv_a0]);
    const v128_t thi = wasm_v128_load(lynx_internal::kGf8Tables.hi[inv_a0]);
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            v128_t rl = wasm_v128_xor(wasm_v128_load(rhs + blk + k),       wasm_mul128(wasm_v128_load(diag0 + blk + k),       g0, m0f));
            v128_t rh = wasm_v128_xor(wasm_v128_load(rhs + blk + 64u + k), wasm_mul128(wasm_v128_load(diag0 + blk + 64u + k), g0, m0f));
            if (diag1 != nullptr) {
                rl = wasm_v128_xor(rl, wasm_mul128(wasm_v128_load(diag1 + blk + k),       g1, m0f));
                rh = wasm_v128_xor(rh, wasm_mul128(wasm_v128_load(diag1 + blk + 64u + k), g1, m0f));
            }
            const v128_t t = wasm_mul128_tbl(rl, tlo, thi, m0f);
            wasm_v128_store(dst + blk + k,       wasm_v128_xor(t, rh));
            wasm_v128_store(dst + blk + 64u + k, t);
        }
    }
}

LYNX_NOINLINE void clay_r6_e4_inv_u_peel_wasm_simd128(
    const uint8_t* rhs,
    const uint8_t* diag_f,
    uint8_t*       dst,
    uint8_t        g_pf,
    uint8_t        inv_c0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const v128_t m0f = wasm_i8x16_splat(0x0F);
    for (std::size_t blk = 0u; blk + 256u <= bytes; blk += 256u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            const v128_t y0 = wasm_v128_xor(wasm_v128_load(rhs + blk + k),        wasm_mul128(wasm_v128_load(diag_f + blk + k),        g_pf, m0f));
            const v128_t y1 = wasm_v128_xor(wasm_v128_load(rhs + blk + 64u  + k), wasm_mul128(wasm_v128_load(diag_f + blk + 64u  + k), g_pf, m0f));
            const v128_t y2 = wasm_v128_xor(wasm_v128_load(rhs + blk + 128u + k), wasm_mul128(wasm_v128_load(diag_f + blk + 128u + k), g_pf, m0f));
            const v128_t y3 = wasm_v128_xor(wasm_v128_load(rhs + blk + 192u + k), wasm_mul128(wasm_v128_load(diag_f + blk + 192u + k), g_pf, m0f));
            const v128_t t0 = wasm_mul128(y0, inv_c0, m0f);
            wasm_v128_store(dst + blk + k,        y1);
            wasm_v128_store(dst + blk + 64u  + k, wasm_v128_xor(y2, t0));
            wasm_v128_store(dst + blk + 128u + k, wasm_v128_xor(y3, t0));
            wasm_v128_store(dst + blk + 192u + k, t0);
        }
    }
}

LYNX_NOINLINE void clay_r6_shared16_couple_tz_wasm_simd128(
    const uint8_t* sa,
    const uint8_t* sb,
    uint8_t*       da,
    uint8_t*       db,
    uint8_t        a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const v128_t m0f = wasm_i8x16_splat(0x0F);
    const v128_t tlo = wasm_v128_load(lynx_internal::kGf8Tables.lo[a0]);
    const v128_t thi = wasm_v128_load(lynx_internal::kGf8Tables.hi[a0]);
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            const v128_t al = wasm_v128_load(sa + blk + k);
            const v128_t ah = wasm_v128_load(sa + blk + 64u + k);
            const v128_t bl = wasm_v128_load(sb + blk + k);
            const v128_t bh = wasm_v128_load(sb + blk + 64u + k);
            const v128_t dl = wasm_v128_xor(al, bl);
            const v128_t dh = wasm_v128_xor(ah, bh);
            const v128_t tl = wasm_mul128_tbl(dh, tlo, thi, m0f);
            const v128_t th = wasm_v128_xor(dl, dh);
            wasm_v128_store(da + blk + k,       wasm_v128_xor(al, tl));
            wasm_v128_store(da + blk + 64u + k, wasm_v128_xor(ah, th));
            if (db != nullptr) {
                wasm_v128_store(db + blk + k,       wasm_v128_xor(bl, tl));
                wasm_v128_store(db + blk + 64u + k, wasm_v128_xor(bh, th));
            }
        }
    }
}

LYNX_NOINLINE void clay_r6_shared16_peel_mixed_tz_wasm_simd128(
    const uint8_t* d_known,
    const uint8_t* b_par_known,
    uint8_t*       a_par_out,
    uint8_t*       b_dat_out,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           /*stream_par*/) noexcept {
    const v128_t m0f  = wasm_i8x16_splat(0x0F);
    const v128_t zero = wasm_i8x16_splat(0);
    const v128_t tlo  = wasm_v128_load(lynx_internal::kGf8Tables.lo[inv_a0]);
    const v128_t thi  = wasm_v128_load(lynx_internal::kGf8Tables.hi[inv_a0]);
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            const v128_t dl  = (d_known != nullptr) ? wasm_v128_load(d_known + blk + k)       : zero;
            const v128_t dh  = (d_known != nullptr) ? wasm_v128_load(d_known + blk + 64u + k) : zero;
            const v128_t bl  = wasm_v128_load(b_par_known + blk + k);
            const v128_t bh  = wasm_v128_load(b_par_known + blk + 64u + k);
            const v128_t ul  = wasm_v128_xor(bl, dl);
            const v128_t uh  = wasm_v128_xor(bh, dh);
            const v128_t apl = wasm_v128_xor(dl, uh);
            const v128_t aph = wasm_v128_xor(dh, wasm_mul128_tbl(wasm_v128_xor(ul, uh), tlo, thi, m0f));
            wasm_v128_store(a_par_out + blk + k,       apl);
            wasm_v128_store(a_par_out + blk + 64u + k, aph);
            if (b_dat_out != nullptr) {
                wasm_v128_store(b_dat_out + blk + k,       wasm_v128_xor(ul, apl));
                wasm_v128_store(b_dat_out + blk + 64u + k, wasm_v128_xor(uh, aph));
            }
        }
    }
}

LYNX_NOINLINE void clay_r6_shared16_peel_offdiag_tz_wasm_simd128(
    const uint8_t* c_known,
    const uint8_t* u_peer,
    uint8_t*       dst,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const v128_t m0f  = wasm_i8x16_splat(0x0F);
    const v128_t zero = wasm_i8x16_splat(0);
    const v128_t tlo  = wasm_v128_load(lynx_internal::kGf8Tables.lo[inv_a0]);
    const v128_t thi  = wasm_v128_load(lynx_internal::kGf8Tables.hi[inv_a0]);
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; k += 16u) {
            const v128_t pl = (u_peer != nullptr) ? wasm_v128_load(u_peer + blk + k)       : zero;
            const v128_t ph = (u_peer != nullptr) ? wasm_v128_load(u_peer + blk + 64u + k) : zero;
            const v128_t dl = wasm_v128_xor(wasm_v128_load(c_known + blk + k),       pl);
            const v128_t dh = wasm_v128_xor(wasm_v128_load(c_known + blk + 64u + k), ph);
            const v128_t t  = wasm_mul128_tbl(dl, tlo, thi, m0f);
            wasm_v128_store(dst + blk + k,       wasm_xor3(pl, t, dh));
            wasm_v128_store(dst + blk + 64u + k, wasm_v128_xor(ph, t));
        }
    }
}

LYNX_NOINLINE void clay_r6_copy_stream_wasm_simd128(
    uint8_t*       dst,
    const uint8_t* src,
    std::size_t    block_bytes,
    std::size_t    block_count,
    std::size_t    dst_stride,
    bool           /*stream_out*/) noexcept {
    if (block_bytes == 0u || block_count == 0u) return;
    if (block_count == 1u) {
        if (dst != src) std::memcpy(dst, src, block_bytes);
        return;
    }
    for (std::size_t b = 0u; b < block_count; ++b) {
        uint8_t* dp = dst + b * dst_stride;
        const uint8_t* sp = src + b * block_bytes;
        if (dp != sp) std::memcpy(dp, sp, block_bytes);
    }
}

#endif /* LYNX_HAS_WASM_SIMD128_KERNELS */

} // namespace lynx_clay_r6
