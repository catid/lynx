/*
 * kernels_scalar.cpp — Strictly Non-Vectorized Portable Scalar Kernel Leaf.
 * Compiled with -fno-tree-vectorize / -fno-vectorize (-mno-mmx -mno-sse -mno-sse2
 * on x86-64; -mgeneral-regs-only on ARM64) so it emits 0 SIMD instructions.
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "core/lynx_internal.hpp"

#include <cstring>

namespace lynx_internal {

namespace {

inline uint8_t scalar_gf8_mul_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        kGf8Tables.lo[c][x & 0x0Fu] ^ kGf8Tables.hi[c][x >> 4u]);
}

inline void scalar_gf16_mul_pair(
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

inline uint16_t scalar_gf16_mul_u16(uint16_t a, uint16_t b) noexcept {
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

inline uint16_t scalar_gf16_x2000(uint16_t a) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((a >> 8u) & 0xFFu);
    const uint8_t lo = kGf8Tables.x20[kGf8Tables.x20[a1]];
    const uint8_t hi = kGf8Tables.x20[static_cast<uint8_t>(a0 ^ a1)];
    return static_cast<uint16_t>(static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8u));
}

inline void scalar_gf32_mul_u16pair(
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

constexpr std::size_t kScalarStripBytes = 4096u;

} // namespace

LYNX_NOINLINE void xor_scalar(
    uint8_t*       dst,
    const uint8_t* src,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (; i + 8u <= bytes; i += 8u) {
        uint64_t vd = 0u;
        uint64_t vs = 0u;
        std::memcpy(&vd, dst + i, 8u);
        std::memcpy(&vs, src + i, 8u);
        const uint64_t out = vd ^ vs;
        std::memcpy(dst + i, &out, 8u);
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
    for (; i + 8u <= bytes; i += 8u) {
        uint64_t va = 0u;
        uint64_t vb = 0u;
        std::memcpy(&va, a + i, 8u);
        std::memcpy(&vb, b + i, 8u);
        const uint64_t vc = va ^ vb;
        std::memcpy(dst + i, &vc, 8u);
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

    for (std::size_t off = 0u; off < bytes; off += kScalarStripBytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kScalarStripBytes) ? rem : kScalarStripBytes;
        for (std::size_t r = 0u; r < rows; ++r) {
            uint8_t* const dst = outputs[r] + off;
            const uint8_t* const row = matrix + r * cols;
            bool initialized = accumulate;
            for (std::size_t c = 0u; c < cols; ++c) {
                const uint8_t coeff = row[c];
                if (coeff == 0u) {
                    continue;
                }
                if (!initialized) {
                    gf8_mul_scalar(dst, inputs[c] + off, coeff, len);
                    initialized = true;
                } else {
                    gf8_muladd_scalar(dst, inputs[c] + off, coeff, len);
                }
            }
            if (!initialized) {
                std::memset(dst, 0, len);
            }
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

    for (std::size_t off = 0u; off < n; off += kScalarStripBytes) {
        const std::size_t rem = n - off;
        const std::size_t len = (rem < kScalarStripBytes) ? rem : kScalarStripBytes;
        for (std::size_t r = 0u; r < rows; ++r) {
            uint8_t* const dst = outputs[r] + off;
            const uint16_t* const row = matrix + r * cols;
            bool initialized = accumulate;
            for (std::size_t c = 0u; c < cols; ++c) {
                const uint16_t coeff = row[c];
                if (coeff == 0u) {
                    continue;
                }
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
    for (std::size_t off = 0u; off < bytes; off += kScalarStripBytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kScalarStripBytes) ? rem : kScalarStripBytes;
        uint8_t* const d = dst + off;
        std::size_t k = 0u;
        if (!accumulate) {
            std::memcpy(d, srcs[0] + off, len);
            k = 1u;
        }
        for (; k < src_count; ++k) {
            xor_scalar(d, srcs[k] + off, len);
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
    for (std::size_t off = 0u; off < bytes; off += kScalarStripBytes) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < kScalarStripBytes) ? rem : kScalarStripBytes;
        uint8_t* const d = dst + off;
        bool initialized = accumulate;
        for (std::size_t k = 0u; k < src_count; ++k) {
            const uint8_t c = coeffs[k];
            if (c == 0u) {
                continue;
            }
            if (!initialized) {
                gf8_mul_scalar(d, srcs[k] + off, c, len);
                initialized = true;
            } else {
                gf8_muladd_scalar(d, srcs[k] + off, c, len);
            }
        }
        if (!initialized) {
            std::memset(d, 0, len);
        }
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
    for (std::size_t off = 0u; off < n; off += kScalarStripBytes) {
        const std::size_t rem = n - off;
        const std::size_t len = (rem < kScalarStripBytes) ? rem : kScalarStripBytes;
        uint8_t* const d = dst + off;
        bool initialized = accumulate;
        for (std::size_t k = 0u; k < src_count; ++k) {
            const uint16_t c = coeffs[k];
            if (c == 0u) {
                continue;
            }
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
    const std::size_t block_stride = plane_bytes * 2u;
    for (std::size_t blk = 0u; blk < num_blocks; ++blk) {
        const std::size_t base_off = blk * block_stride;
        for (std::size_t r = 0u; r < rows; ++r) {
            uint8_t* const d0 = outputs[r] + base_off;
            uint8_t* const d1 = d0 + plane_bytes;
            const uint32_t* const row = matrix + r * cols;
            bool initialized = accumulate;
            for (std::size_t c = 0u; c < cols; ++c) {
                const uint32_t cf = row[c];
                if (cf == 0u) {
                    continue;
                }
                const uint8_t* const s0 = inputs[c] + base_off;
                const uint8_t* const s1 = s0 + plane_bytes;
                if (cf == 1u) {
                    if (!initialized) {
                        if (d0 != s0) {
                            std::memmove(d0, s0, half_n);
                        }
                        if (d1 != s1) {
                            std::memmove(d1, s1, half_n);
                        }
                        initialized = true;
                    } else {
                        xor_scalar(d0, s0, half_n);
                        xor_scalar(d1, s1, half_n);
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
                    for (std::size_t i = 0u; i < half_n; i += 2u) {
                        const uint16_t x0 = scalar_load_u16_le(s0 + i);
                        const uint16_t x1 = scalar_load_u16_le(s1 + i);
                        uint16_t y0 = 0u;
                        uint16_t y1 = 0u;
                        scalar_gf32_mul_u16pair(k0, k1x, k01, x0, x1, y0, y1);
                        scalar_store_u16_le(d0 + i, y0);
                        scalar_store_u16_le(d1 + i, y1);
                    }
                    initialized = true;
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
            if (!initialized) {
                std::memset(d0, 0, half_n);
                std::memset(d1, 0, half_n);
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

} // namespace lynx_internal
