/*
 * kernels_neon.cpp — Isolated ARM64 NEON SIMD Kernel Leaf.
 * Uses strictly ARMv8.0-A AdvSIMD (vqtbl1q_u8, veorq_u8, vld2q_u8, vst2q_u8);
 * zero unguarded ARMv8.2+ EOR3/SHA3/SVE instructions.
 */

#include "core/lynx_internal.hpp"

#include <arm_neon.h>
#include <cstring>

namespace lynx_internal {

namespace {

inline uint8_t neon_gf8_scalar_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        kGf8Tables.lo[c][x & 0x0Fu] ^ kGf8Tables.hi[c][x >> 4u]);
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

} // namespace

LYNX_NOINLINE void xor_neon(
    uint8_t*       dst,
    const uint8_t* src,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
    for (; i + 16u <= bytes; i += 16u) {
        const uint8x16_t vd = vld1q_u8(dst + i);
        const uint8x16_t vs = vld1q_u8(src + i);
        vst1q_u8(dst + i, veorq_u8(vd, vs));
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
    }
}

LYNX_NOINLINE void xor_diff_neon(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
    for (; i + 16u <= bytes; i += 16u) {
        const uint8x16_t va = vld1q_u8(a + i);
        const uint8x16_t vb = vld1q_u8(b + i);
        vst1q_u8(dst + i, veorq_u8(va, vb));
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
    }
}

LYNX_NOINLINE void gf8_mul_neon(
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
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t lo_tbl  = neon_load_lo(coeff);
    const uint8x16_t hi_tbl  = neon_load_hi(coeff);
    std::size_t i = 0u;
    for (; i + 16u <= bytes; i += 16u) {
        const uint8x16_t vx = vld1q_u8(src + i);
        vst1q_u8(dst + i, neon_gf8_mul_vec(vx, lo_tbl, hi_tbl, mask_0f));
    }
    for (; i < bytes; ++i) {
        dst[i] = neon_gf8_scalar_byte(coeff, src[i]);
    }
}

LYNX_NOINLINE void gf8_muladd_neon(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    if (bytes == 0u || coeff == 0u) {
        return;
    }
    if (coeff == 1u) {
        xor_neon(dst, src, bytes);
        return;
    }
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t lo_tbl  = neon_load_lo(coeff);
    const uint8x16_t hi_tbl  = neon_load_hi(coeff);
    std::size_t i = 0u;
    for (; i + 16u <= bytes; i += 16u) {
        const uint8x16_t vx = vld1q_u8(src + i);
        const uint8x16_t vd = vld1q_u8(dst + i);
        vst1q_u8(dst + i, veorq_u8(vd, neon_gf8_mul_vec(vx, lo_tbl, hi_tbl, mask_0f)));
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ neon_gf8_scalar_byte(coeff, src[i]));
    }
}

LYNX_NOINLINE void gf8_muladd_2way_neon(
    uint8_t*       dst,
    const uint8_t* src0,
    uint8_t        c0,
    const uint8_t* src1,
    uint8_t        c1,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t lo0 = neon_load_lo(c0);
    const uint8x16_t hi0 = neon_load_hi(c0);
    const uint8x16_t lo1 = neon_load_lo(c1);
    const uint8x16_t hi1 = neon_load_hi(c1);
    std::size_t i = 0u;
    for (; i + 16u <= bytes; i += 16u) {
        const uint8x16_t p0 = neon_gf8_mul_vec(vld1q_u8(src0 + i), lo0, hi0, mask_0f);
        const uint8x16_t p1 = neon_gf8_mul_vec(vld1q_u8(src1 + i), lo1, hi1, mask_0f);
        const uint8x16_t vd = vld1q_u8(dst + i);
        vst1q_u8(dst + i, veorq_u8(vd, veorq_u8(p0, p1)));
    }
    for (; i < bytes; ++i) {
        const uint8_t p0 = neon_gf8_scalar_byte(c0, src0[i]);
        const uint8_t p1 = neon_gf8_scalar_byte(c1, src1[i]);
        dst[i] = static_cast<uint8_t>(dst[i] ^ p0 ^ p1);
    }
}

LYNX_NOINLINE void gf8_muladd_4way_neon(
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
    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t lo0 = neon_load_lo(c0);
    const uint8x16_t hi0 = neon_load_hi(c0);
    const uint8x16_t lo1 = neon_load_lo(c1);
    const uint8x16_t hi1 = neon_load_hi(c1);
    const uint8x16_t lo2 = neon_load_lo(c2);
    const uint8x16_t hi2 = neon_load_hi(c2);
    const uint8x16_t lo3 = neon_load_lo(c3);
    const uint8x16_t hi3 = neon_load_hi(c3);
    std::size_t i = 0u;
    for (; i + 16u <= bytes; i += 16u) {
        const uint8x16_t p0 = neon_gf8_mul_vec(vld1q_u8(src0 + i), lo0, hi0, mask_0f);
        const uint8x16_t p1 = neon_gf8_mul_vec(vld1q_u8(src1 + i), lo1, hi1, mask_0f);
        const uint8x16_t p2 = neon_gf8_mul_vec(vld1q_u8(src2 + i), lo2, hi2, mask_0f);
        const uint8x16_t p3 = neon_gf8_mul_vec(vld1q_u8(src3 + i), lo3, hi3, mask_0f);
        const uint8x16_t vd = vld1q_u8(dst + i);
        vst1q_u8(dst + i, veorq_u8(vd, veorq_u8(veorq_u8(p0, p1), veorq_u8(p2, p3))));
    }
    for (; i < bytes; ++i) {
        const uint8_t p0 = neon_gf8_scalar_byte(c0, src0[i]);
        const uint8_t p1 = neon_gf8_scalar_byte(c1, src1[i]);
        const uint8_t p2 = neon_gf8_scalar_byte(c2, src2[i]);
        const uint8_t p3 = neon_gf8_scalar_byte(c3, src3[i]);
        dst[i] = static_cast<uint8_t>(dst[i] ^ p0 ^ p1 ^ p2 ^ p3);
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

    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t zero    = vdupq_n_u8(0u);

    for (std::size_t off = 0u; off < bytes; off += kNeonStripBytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kNeonStripBytes) ? rem : kNeonStripBytes;
        const std::size_t vec_end = len & ~std::size_t(15u);

        std::size_t r = 0u;
        for (; r + 4u <= rows; r += 4u) {
            const uint8_t* const row0 = matrix + (r + 0u) * cols;
            const uint8_t* const row1 = matrix + (r + 1u) * cols;
            const uint8_t* const row2 = matrix + (r + 2u) * cols;
            const uint8_t* const row3 = matrix + (r + 3u) * cols;
            uint8_t* const out0 = outputs[r + 0u] + off;
            uint8_t* const out1 = outputs[r + 1u] + off;
            uint8_t* const out2 = outputs[r + 2u] + off;
            uint8_t* const out3 = outputs[r + 3u] + off;

            for (std::size_t i = 0u; i < vec_end; i += 16u) {
                uint8x16_t acc0 = accumulate ? vld1q_u8(out0 + i) : zero;
                uint8x16_t acc1 = accumulate ? vld1q_u8(out1 + i) : zero;
                uint8x16_t acc2 = accumulate ? vld1q_u8(out2 + i) : zero;
                uint8x16_t acc3 = accumulate ? vld1q_u8(out3 + i) : zero;

                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint8_t c0 = row0[c];
                    const uint8_t c1 = row1[c];
                    const uint8_t c2 = row2[c];
                    const uint8_t c3 = row3[c];
                    if ((c0 | c1 | c2 | c3) == 0u) continue;
                    const uint8x16_t vx = vld1q_u8(inputs[c] + off + i);
                    const uint8x16_t lo = vandq_u8(vx, mask_0f);
                    const uint8x16_t hi = vshrq_n_u8(vx, 4);
                    if (c0 != 0u) {
                        acc0 = veorq_u8(acc0, (c0 == 1u) ? vx
                            : veorq_u8(vqtbl1q_u8(neon_load_lo(c0), lo),
                                       vqtbl1q_u8(neon_load_hi(c0), hi)));
                    }
                    if (c1 != 0u) {
                        acc1 = veorq_u8(acc1, (c1 == 1u) ? vx
                            : veorq_u8(vqtbl1q_u8(neon_load_lo(c1), lo),
                                       vqtbl1q_u8(neon_load_hi(c1), hi)));
                    }
                    if (c2 != 0u) {
                        acc2 = veorq_u8(acc2, (c2 == 1u) ? vx
                            : veorq_u8(vqtbl1q_u8(neon_load_lo(c2), lo),
                                       vqtbl1q_u8(neon_load_hi(c2), hi)));
                    }
                    if (c3 != 0u) {
                        acc3 = veorq_u8(acc3, (c3 == 1u) ? vx
                            : veorq_u8(vqtbl1q_u8(neon_load_lo(c3), lo),
                                       vqtbl1q_u8(neon_load_hi(c3), hi)));
                    }
                }
                vst1q_u8(out0 + i, acc0);
                vst1q_u8(out1 + i, acc1);
                vst1q_u8(out2 + i, acc2);
                vst1q_u8(out3 + i, acc3);
            }

            for (std::size_t i = vec_end; i < len; ++i) {
                uint8_t a0 = accumulate ? out0[i] : 0u;
                uint8_t a1 = accumulate ? out1[i] : 0u;
                uint8_t a2 = accumulate ? out2[i] : 0u;
                uint8_t a3 = accumulate ? out3[i] : 0u;
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint8_t c0 = row0[c];
                    const uint8_t c1 = row1[c];
                    const uint8_t c2 = row2[c];
                    const uint8_t c3 = row3[c];
                    if ((c0 | c1 | c2 | c3) == 0u) continue;
                    const uint8_t x = inputs[c][off + i];
                    if (c0 != 0u) a0 = static_cast<uint8_t>(a0 ^ neon_gf8_scalar_byte(c0, x));
                    if (c1 != 0u) a1 = static_cast<uint8_t>(a1 ^ neon_gf8_scalar_byte(c1, x));
                    if (c2 != 0u) a2 = static_cast<uint8_t>(a2 ^ neon_gf8_scalar_byte(c2, x));
                    if (c3 != 0u) a3 = static_cast<uint8_t>(a3 ^ neon_gf8_scalar_byte(c3, x));
                }
                out0[i] = a0; out1[i] = a1; out2[i] = a2; out3[i] = a3;
            }
        }

        for (; r < rows; ++r) {
            const uint8_t* const row0 = matrix + r * cols;
            uint8_t* const out0 = outputs[r] + off;
            for (std::size_t i = 0u; i < vec_end; i += 16u) {
                uint8x16_t acc0 = accumulate ? vld1q_u8(out0 + i) : zero;
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint8_t c0 = row0[c];
                    if (c0 == 0u) continue;
                    const uint8x16_t vx = vld1q_u8(inputs[c] + off + i);
                    acc0 = veorq_u8(acc0, (c0 == 1u) ? vx
                        : neon_gf8_mul_vec(vx, neon_load_lo(c0), neon_load_hi(c0), mask_0f));
                }
                vst1q_u8(out0 + i, acc0);
            }
            for (std::size_t i = vec_end; i < len; ++i) {
                uint8_t a0 = accumulate ? out0[i] : 0u;
                for (std::size_t c = 0u; c < cols; ++c) {
                    if (row0[c] != 0u) {
                        a0 = static_cast<uint8_t>(a0 ^ neon_gf8_scalar_byte(row0[c], inputs[c][off + i]));
                    }
                }
                out0[i] = a0;
            }
        }
    }
}

LYNX_NOINLINE void gf16_mul_neon(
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
    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);

    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t lo_k0   = neon_load_lo(k0);
    const uint8x16_t hi_k0   = neon_load_hi(k0);
    const uint8x16_t lo_k1b  = neon_load_lo(k1b);
    const uint8x16_t hi_k1b  = neon_load_hi(k1b);
    const uint8x16_t lo_k01  = neon_load_lo(k01);
    const uint8x16_t hi_k01  = neon_load_hi(k01);

    std::size_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        const uint8x16x2_t pair = vld2q_u8(src + i);
        const uint8x16_t x0  = pair.val[0];
        const uint8x16_t x1  = pair.val[1];
        const uint8x16_t x01 = veorq_u8(x0, x1);

        const uint8x16_t t0 = neon_gf8_mul_vec(x0, lo_k0, hi_k0, mask_0f);
        const uint8x16_t t1 = neon_gf8_mul_vec(x1, lo_k1b, hi_k1b, mask_0f);
        const uint8x16_t t2 = neon_gf8_mul_vec(x01, lo_k01, hi_k01, mask_0f);

        uint8x16x2_t out_pair;
        out_pair.val[0] = veorq_u8(t0, t1);
        out_pair.val[1] = veorq_u8(t2, t0);
        vst2q_u8(dst + i, out_pair);
    }
    neon_gf16_tail(dst, src, k0, k1b, k01, i, n, false);
}

LYNX_NOINLINE void gf16_muladd_neon(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u || coeff == 0u) {
        return;
    }
    if (coeff == 1u) {
        xor_neon(dst, src, n);
        return;
    }
    const uint8_t k0  = static_cast<uint8_t>(coeff & 0xFFu);
    const uint8_t k1  = static_cast<uint8_t>((coeff >> 8u) & 0xFFu);
    const uint8_t k1b = kGf8Tables.x20[k1];
    const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);

    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t lo_k0   = neon_load_lo(k0);
    const uint8x16_t hi_k0   = neon_load_hi(k0);
    const uint8x16_t lo_k1b  = neon_load_lo(k1b);
    const uint8x16_t hi_k1b  = neon_load_hi(k1b);
    const uint8x16_t lo_k01  = neon_load_lo(k01);
    const uint8x16_t hi_k01  = neon_load_hi(k01);

    std::size_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        const uint8x16x2_t pair = vld2q_u8(src + i);
        const uint8x16x2_t dpair = vld2q_u8(dst + i);
        const uint8x16_t x0  = pair.val[0];
        const uint8x16_t x1  = pair.val[1];
        const uint8x16_t x01 = veorq_u8(x0, x1);

        const uint8x16_t t0 = neon_gf8_mul_vec(x0, lo_k0, hi_k0, mask_0f);
        const uint8x16_t t1 = neon_gf8_mul_vec(x1, lo_k1b, hi_k1b, mask_0f);
        const uint8x16_t t2 = neon_gf8_mul_vec(x01, lo_k01, hi_k01, mask_0f);

        uint8x16x2_t out_pair;
        out_pair.val[0] = veorq_u8(dpair.val[0], veorq_u8(t0, t1));
        out_pair.val[1] = veorq_u8(dpair.val[1], veorq_u8(t2, t0));
        vst2q_u8(dst + i, out_pair);
    }
    neon_gf16_tail(dst, src, k0, k1b, k01, i, n, true);
}

LYNX_NOINLINE void gf16_matvec_neon(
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

    const uint8x16_t mask_0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t zero    = vdupq_n_u8(0u);

    for (std::size_t off = 0u; off < n; off += kNeonStripBytes) {
        const std::size_t rem = n - off;
        const std::size_t len = (rem < kNeonStripBytes) ? rem : kNeonStripBytes;
        const std::size_t vec_end = len & ~std::size_t(31u);

        std::size_t r = 0u;
        for (; r + 2u <= rows; r += 2u) {
            const uint16_t* const row0 = matrix + r * cols;
            const uint16_t* const row1 = matrix + (r + 1u) * cols;
            uint8_t* const out0 = outputs[r] + off;
            uint8_t* const out1 = outputs[r + 1u] + off;

            for (std::size_t i = 0u; i < vec_end; i += 32u) {
                uint8x16_t acc0_lo = zero;
                uint8x16_t acc0_hi = zero;
                uint8x16_t acc1_lo = zero;
                uint8x16_t acc1_hi = zero;
                if (accumulate) {
                    const uint8x16x2_t d0 = vld2q_u8(out0 + i);
                    const uint8x16x2_t d1 = vld2q_u8(out1 + i);
                    acc0_lo = d0.val[0];
                    acc0_hi = d0.val[1];
                    acc1_lo = d1.val[0];
                    acc1_hi = d1.val[1];
                }

                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint16_t cf0 = row0[c];
                    const uint16_t cf1 = row1[c];
                    if ((cf0 | cf1) == 0u) continue;
                    const uint8x16x2_t pair = vld2q_u8(inputs[c] + off + i);
                    const uint8x16_t x0  = pair.val[0];
                    const uint8x16_t x1  = pair.val[1];
                    const uint8x16_t x01 = veorq_u8(x0, x1);

                    if (cf0 != 0u) {
                        if (cf0 == 1u) {
                            acc0_lo = veorq_u8(acc0_lo, x0);
                            acc0_hi = veorq_u8(acc0_hi, x1);
                        } else {
                            const uint8_t k0  = static_cast<uint8_t>(cf0 & 0xFFu);
                            const uint8_t k1  = static_cast<uint8_t>((cf0 >> 8u) & 0xFFu);
                            const uint8_t k1b = kGf8Tables.x20[k1];
                            const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
                            const uint8x16_t t0 = neon_gf8_mul_vec(x0, neon_load_lo(k0), neon_load_hi(k0), mask_0f);
                            const uint8x16_t t1 = neon_gf8_mul_vec(x1, neon_load_lo(k1b), neon_load_hi(k1b), mask_0f);
                            const uint8x16_t t2 = neon_gf8_mul_vec(x01, neon_load_lo(k01), neon_load_hi(k01), mask_0f);
                            acc0_lo = veorq_u8(acc0_lo, veorq_u8(t0, t1));
                            acc0_hi = veorq_u8(acc0_hi, veorq_u8(t2, t0));
                        }
                    }
                    if (cf1 != 0u) {
                        if (cf1 == 1u) {
                            acc1_lo = veorq_u8(acc1_lo, x0);
                            acc1_hi = veorq_u8(acc1_hi, x1);
                        } else {
                            const uint8_t k0  = static_cast<uint8_t>(cf1 & 0xFFu);
                            const uint8_t k1  = static_cast<uint8_t>((cf1 >> 8u) & 0xFFu);
                            const uint8_t k1b = kGf8Tables.x20[k1];
                            const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
                            const uint8x16_t t0 = neon_gf8_mul_vec(x0, neon_load_lo(k0), neon_load_hi(k0), mask_0f);
                            const uint8x16_t t1 = neon_gf8_mul_vec(x1, neon_load_lo(k1b), neon_load_hi(k1b), mask_0f);
                            const uint8x16_t t2 = neon_gf8_mul_vec(x01, neon_load_lo(k01), neon_load_hi(k01), mask_0f);
                            acc1_lo = veorq_u8(acc1_lo, veorq_u8(t0, t1));
                            acc1_hi = veorq_u8(acc1_hi, veorq_u8(t2, t0));
                        }
                    }
                }
                uint8x16x2_t o0;
                o0.val[0] = acc0_lo; o0.val[1] = acc0_hi;
                uint8x16x2_t o1;
                o1.val[0] = acc1_lo; o1.val[1] = acc1_hi;
                vst2q_u8(out0 + i, o0);
                vst2q_u8(out1 + i, o1);
            }

            for (std::size_t i = vec_end; i < len; i += 2u) {
                uint8_t a0_lo = accumulate ? out0[i] : 0u;
                uint8_t a0_hi = accumulate ? out0[i + 1u] : 0u;
                uint8_t a1_lo = accumulate ? out1[i] : 0u;
                uint8_t a1_hi = accumulate ? out1[i + 1u] : 0u;
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint16_t cf0 = row0[c];
                    const uint16_t cf1 = row1[c];
                    if ((cf0 | cf1) == 0u) continue;
                    const uint8_t x0  = inputs[c][off + i];
                    const uint8_t x1  = inputs[c][off + i + 1u];
                    const uint8_t x01 = static_cast<uint8_t>(x0 ^ x1);
                    if (cf0 != 0u) {
                        const uint8_t k0 = static_cast<uint8_t>(cf0 & 0xFFu);
                        const uint8_t k1 = static_cast<uint8_t>((cf0 >> 8u) & 0xFFu);
                        const uint8_t t0 = neon_gf8_scalar_byte(k0, x0);
                        const uint8_t t1 = neon_gf8_scalar_byte(kGf8Tables.x20[k1], x1);
                        const uint8_t t2 = neon_gf8_scalar_byte(static_cast<uint8_t>(k0 ^ k1), x01);
                        a0_lo = static_cast<uint8_t>(a0_lo ^ t0 ^ t1);
                        a0_hi = static_cast<uint8_t>(a0_hi ^ t2 ^ t0);
                    }
                    if (cf1 != 0u) {
                        const uint8_t k0 = static_cast<uint8_t>(cf1 & 0xFFu);
                        const uint8_t k1 = static_cast<uint8_t>((cf1 >> 8u) & 0xFFu);
                        const uint8_t t0 = neon_gf8_scalar_byte(k0, x0);
                        const uint8_t t1 = neon_gf8_scalar_byte(kGf8Tables.x20[k1], x1);
                        const uint8_t t2 = neon_gf8_scalar_byte(static_cast<uint8_t>(k0 ^ k1), x01);
                        a1_lo = static_cast<uint8_t>(a1_lo ^ t0 ^ t1);
                        a1_hi = static_cast<uint8_t>(a1_hi ^ t2 ^ t0);
                    }
                }
                out0[i] = a0_lo; out0[i + 1u] = a0_hi;
                out1[i] = a1_lo; out1[i + 1u] = a1_hi;
            }
        }

        for (; r < rows; ++r) {
            const uint16_t* const row0 = matrix + r * cols;
            uint8_t* const out0 = outputs[r] + off;
            for (std::size_t i = 0u; i < vec_end; i += 32u) {
                uint8x16_t acc_lo = zero;
                uint8x16_t acc_hi = zero;
                if (accumulate) {
                    const uint8x16x2_t d0 = vld2q_u8(out0 + i);
                    acc_lo = d0.val[0];
                    acc_hi = d0.val[1];
                }
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint16_t cf = row0[c];
                    if (cf == 0u) continue;
                    const uint8x16x2_t pair = vld2q_u8(inputs[c] + off + i);
                    const uint8x16_t x0 = pair.val[0];
                    const uint8x16_t x1 = pair.val[1];
                    if (cf == 1u) {
                        acc_lo = veorq_u8(acc_lo, x0);
                        acc_hi = veorq_u8(acc_hi, x1);
                    } else {
                        const uint8_t k0  = static_cast<uint8_t>(cf & 0xFFu);
                        const uint8_t k1  = static_cast<uint8_t>((cf >> 8u) & 0xFFu);
                        const uint8_t k1b = kGf8Tables.x20[k1];
                        const uint8_t k01 = static_cast<uint8_t>(k0 ^ k1);
                        const uint8x16_t x01 = veorq_u8(x0, x1);
                        const uint8x16_t t0 = neon_gf8_mul_vec(x0, neon_load_lo(k0), neon_load_hi(k0), mask_0f);
                        const uint8x16_t t1 = neon_gf8_mul_vec(x1, neon_load_lo(k1b), neon_load_hi(k1b), mask_0f);
                        const uint8x16_t t2 = neon_gf8_mul_vec(x01, neon_load_lo(k01), neon_load_hi(k01), mask_0f);
                        acc_lo = veorq_u8(acc_lo, veorq_u8(t0, t1));
                        acc_hi = veorq_u8(acc_hi, veorq_u8(t2, t0));
                    }
                }
                uint8x16x2_t o0;
                o0.val[0] = acc_lo; o0.val[1] = acc_hi;
                vst2q_u8(out0 + i, o0);
            }
            for (std::size_t i = vec_end; i < len; i += 2u) {
                uint8_t a0 = accumulate ? out0[i] : 0u;
                uint8_t a1 = accumulate ? out0[i + 1u] : 0u;
                for (std::size_t c = 0u; c < cols; ++c) {
                    const uint16_t cf = row0[c];
                    if (cf == 0u) continue;
                    const uint8_t x0 = inputs[c][off + i];
                    const uint8_t x1 = inputs[c][off + i + 1u];
                    const uint8_t k0 = static_cast<uint8_t>(cf & 0xFFu);
                    const uint8_t k1 = static_cast<uint8_t>((cf >> 8u) & 0xFFu);
                    const uint8_t t0 = neon_gf8_scalar_byte(k0, x0);
                    const uint8_t t1 = neon_gf8_scalar_byte(kGf8Tables.x20[k1], x1);
                    const uint8_t t2 = neon_gf8_scalar_byte(static_cast<uint8_t>(k0 ^ k1), static_cast<uint8_t>(x0 ^ x1));
                    a0 = static_cast<uint8_t>(a0 ^ t0 ^ t1);
                    a1 = static_cast<uint8_t>(a1 ^ t2 ^ t0);
                }
                out0[i] = a0; out0[i + 1u] = a1;
            }
        }
    }
}

} // namespace lynx_internal
