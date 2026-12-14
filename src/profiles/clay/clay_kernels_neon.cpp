/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_kernels_neon.cpp — Isolated ARM64 NEON Clay Coupled-Pair Kernels.
 * Uses strictly ARMv8.0-A AdvSIMD (vqtbl1q_u8, veorq_u8, vaddq_u8, vshrq_n_s8);
 * zero unguarded ARMv8.2+ EOR3/SHA3/SVE instructions.
 */

#include "core/lynx_internal.hpp"
#include "profiles/clay/clay_kernels.hpp"

#include <arm_neon.h>
#include <cstring>

namespace lynx_clay {

namespace {

inline uint8_t neon_gf8_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        lynx_internal::kGf8Tables.lo[c][x & 0x0Fu] ^
        lynx_internal::kGf8Tables.hi[c][x >> 4u]);
}

inline uint8_t neon_xtime_byte(uint8_t x) noexcept {
    const uint8_t hi = static_cast<uint8_t>((x & 0x80u) ? 0x1Bu : 0x00u);
    return static_cast<uint8_t>((x << 1u) ^ hi);
}

inline uint8x16_t neon_xtime_vec(uint8x16_t d, uint8x16_t poly) noexcept {
    const uint8x16_t sh  = vaddq_u8(d, d);
    const uint8x16_t msk = vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(d), 7));
    return veorq_u8(sh, vandq_u8(msk, poly));
}

inline uint8x16_t neon_load_lo(uint8_t c) noexcept {
    return vld1q_u8(lynx_internal::kGf8Tables.lo[c]);
}

inline uint8x16_t neon_load_hi(uint8_t c) noexcept {
    return vld1q_u8(lynx_internal::kGf8Tables.hi[c]);
}

inline uint8x16_t neon_mul_vec(
    uint8x16_t x,
    uint8x16_t lo_tbl,
    uint8x16_t hi_tbl,
    uint8x16_t mask_0f) noexcept {
    const uint8x16_t lo = vandq_u8(x, mask_0f);
    const uint8x16_t hi = vshrq_n_u8(x, 4);
    return veorq_u8(vqtbl1q_u8(lo_tbl, lo), vqtbl1q_u8(hi_tbl, hi));
}

inline void neon_scale_one(
    uint8_t*       out,
    const uint8_t* src,
    uint8_t        c,
    std::size_t    bytes) noexcept {
    if (c == 0u) {
        std::memset(out, 0, bytes);
        return;
    }
    if (c == 1u) {
        if (out != src) {
            std::memmove(out, src, bytes);
        }
        return;
    }
    if (c == 0x02u) {
        const uint8x16_t poly = vdupq_n_u8(0x1Bu);
        std::size_t i = 0u;
        for (; bytes - i >= 16u; i += 16u) {
            const uint8x16_t vx = vld1q_u8(src + i);
            vst1q_u8(out + i, neon_xtime_vec(vx, poly));
        }
        for (; i < bytes; ++i) {
            out[i] = neon_xtime_byte(src[i]);
        }
        return;
    }
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t lo_tbl  = neon_load_lo(c);
    const uint8x16_t hi_tbl  = neon_load_hi(c);
    std::size_t i = 0u;
    for (; bytes - i >= 16u; i += 16u) {
        const uint8x16_t vx = vld1q_u8(src + i);
        vst1q_u8(out + i, neon_mul_vec(vx, lo_tbl, hi_tbl, mask_0f));
    }
    for (; i < bytes; ++i) {
        out[i] = neon_gf8_byte(c, src[i]);
    }
}

} // namespace

LYNX_NOINLINE void clay_couple_pair_neon(
    uint8_t*       out_a,
    uint8_t*       out_b,
    const uint8_t* a,
    const uint8_t* b,
    uint8_t        c,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    if (c == 0x00u) {
        if (out_a == a && out_b == b) {
            return;
        }
        std::size_t i = 0u;
        for (; bytes - i >= 16u; i += 16u) {
            const uint8x16_t va = vld1q_u8(a + i);
            const uint8x16_t vb = vld1q_u8(b + i);
            vst1q_u8(out_a + i, va);
            vst1q_u8(out_b + i, vb);
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i];
            const uint8_t vb = b[i];
            out_a[i] = va;
            out_b[i] = vb;
        }
        return;
    }
    if (c == 0x01u) {
        if (out_a == b && out_b == a) {
            return;
        }
        std::size_t i = 0u;
        for (; bytes - i >= 16u; i += 16u) {
            const uint8x16_t va = vld1q_u8(a + i);
            const uint8x16_t vb = vld1q_u8(b + i);
            vst1q_u8(out_a + i, vb);
            vst1q_u8(out_b + i, va);
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i];
            const uint8_t vb = b[i];
            out_a[i] = vb;
            out_b[i] = va;
        }
        return;
    }
    if (c == 0x02u) {
        const uint8x16_t poly = vdupq_n_u8(0x1Bu);
        std::size_t i = 0u;
        for (; bytes - i >= 16u; i += 16u) {
            const uint8x16_t va = vld1q_u8(a + i);
            const uint8x16_t vb = vld1q_u8(b + i);
            const uint8x16_t u  = neon_xtime_vec(veorq_u8(va, vb), poly);
            vst1q_u8(out_a + i, veorq_u8(va, u));
            vst1q_u8(out_b + i, veorq_u8(vb, u));
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i];
            const uint8_t vb = b[i];
            const uint8_t u  = neon_xtime_byte(static_cast<uint8_t>(va ^ vb));
            out_a[i] = static_cast<uint8_t>(va ^ u);
            out_b[i] = static_cast<uint8_t>(vb ^ u);
        }
        return;
    }
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t lo_tbl  = neon_load_lo(c);
    const uint8x16_t hi_tbl  = neon_load_hi(c);
    std::size_t i = 0u;
    for (; bytes - i >= 16u; i += 16u) {
        const uint8x16_t va = vld1q_u8(a + i);
        const uint8x16_t vb = vld1q_u8(b + i);
        const uint8x16_t u  = neon_mul_vec(veorq_u8(va, vb), lo_tbl, hi_tbl, mask_0f);
        vst1q_u8(out_a + i, veorq_u8(va, u));
        vst1q_u8(out_b + i, veorq_u8(vb, u));
    }
    for (; i < bytes; ++i) {
        const uint8_t va = a[i];
        const uint8_t vb = b[i];
        const uint8_t u  = neon_gf8_byte(c, static_cast<uint8_t>(va ^ vb));
        out_a[i] = static_cast<uint8_t>(va ^ u);
        out_b[i] = static_cast<uint8_t>(vb ^ u);
    }
}

LYNX_NOINLINE void clay_couple_one_neon(
    uint8_t*       out,
    const uint8_t* a,
    const uint8_t* b,
    uint8_t        c,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    if (c == 0x00u) {
        if (out != a) {
            std::memmove(out, a, bytes);
        }
        return;
    }
    if (c == 0x01u) {
        if (out != b) {
            std::memmove(out, b, bytes);
        }
        return;
    }
    if (c == 0x02u) {
        const uint8x16_t poly = vdupq_n_u8(0x1Bu);
        std::size_t i = 0u;
        for (; bytes - i >= 16u; i += 16u) {
            const uint8x16_t va = vld1q_u8(a + i);
            const uint8x16_t vb = vld1q_u8(b + i);
            const uint8x16_t u  = neon_xtime_vec(veorq_u8(va, vb), poly);
            vst1q_u8(out + i, veorq_u8(va, u));
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i];
            const uint8_t vb = b[i];
            const uint8_t u  = neon_xtime_byte(static_cast<uint8_t>(va ^ vb));
            out[i] = static_cast<uint8_t>(va ^ u);
        }
        return;
    }
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t lo_tbl  = neon_load_lo(c);
    const uint8x16_t hi_tbl  = neon_load_hi(c);
    std::size_t i = 0u;
    for (; bytes - i >= 16u; i += 16u) {
        const uint8x16_t va = vld1q_u8(a + i);
        const uint8x16_t vb = vld1q_u8(b + i);
        const uint8x16_t u  = neon_mul_vec(veorq_u8(va, vb), lo_tbl, hi_tbl, mask_0f);
        vst1q_u8(out + i, veorq_u8(va, u));
    }
    for (; i < bytes; ++i) {
        const uint8_t va = a[i];
        const uint8_t vb = b[i];
        const uint8_t u  = neon_gf8_byte(c, static_cast<uint8_t>(va ^ vb));
        out[i] = static_cast<uint8_t>(va ^ u);
    }
}

LYNX_NOINLINE void clay_lincomb2_neon(
    uint8_t*       out,
    const uint8_t* src0,
    uint8_t        c0,
    const uint8_t* src1,
    uint8_t        c1,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    if (c0 == 0u) {
        neon_scale_one(out, src1, c1, bytes);
        return;
    }
    if (c1 == 0u) {
        neon_scale_one(out, src0, c0, bytes);
        return;
    }
    if (c0 == 1u && c1 == 1u) {
        std::size_t i = 0u;
        for (; bytes - i >= 16u; i += 16u) {
            const uint8x16_t v0 = vld1q_u8(src0 + i);
            const uint8x16_t v1 = vld1q_u8(src1 + i);
            vst1q_u8(out + i, veorq_u8(v0, v1));
        }
        for (; i < bytes; ++i) {
            out[i] = static_cast<uint8_t>(src0[i] ^ src1[i]);
        }
        return;
    }
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t lo0     = neon_load_lo(c0);
    const uint8x16_t hi0     = neon_load_hi(c0);
    const uint8x16_t lo1     = neon_load_lo(c1);
    const uint8x16_t hi1     = neon_load_hi(c1);
    std::size_t i = 0u;
    for (; bytes - i >= 16u; i += 16u) {
        const uint8x16_t x0 = vld1q_u8(src0 + i);
        const uint8x16_t x1 = vld1q_u8(src1 + i);
        const uint8x16_t p0 = neon_mul_vec(x0, lo0, hi0, mask_0f);
        const uint8x16_t p1 = neon_mul_vec(x1, lo1, hi1, mask_0f);
        vst1q_u8(out + i, veorq_u8(p0, p1));
    }
    for (; i < bytes; ++i) {
        const uint8_t x0 = src0[i];
        const uint8_t x1 = src1[i];
        out[i] = static_cast<uint8_t>(neon_gf8_byte(c0, x0) ^ neon_gf8_byte(c1, x1));
    }
}

} // namespace lynx_clay
