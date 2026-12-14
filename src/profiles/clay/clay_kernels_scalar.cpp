/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_kernels_scalar.cpp — Isolated Pure-Scalar Clay Coupled-Pair Kernels.
 * Uses strictly general-purpose registers (64-bit SWAR xtime for c == 0x02 +
 * kGf8Tables split-nibble lookup for general c); 0 XMM/MMX/SIMD instructions.
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "core/lynx_internal.hpp"
#include "profiles/clay/clay_kernels.hpp"

#include <cstring>

namespace lynx_clay {

namespace {

inline uint8_t scalar_gf8_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        lynx_internal::kGf8Tables.lo[c][x & 0x0Fu] ^
        lynx_internal::kGf8Tables.hi[c][x >> 4u]);
}

inline uint8_t scalar_xtime_byte(uint8_t x) noexcept {
    const uint8_t hi = static_cast<uint8_t>((x & 0x80u) ? 0x1Bu : 0x00u);
    return static_cast<uint8_t>((x << 1u) ^ hi);
}

inline uint64_t scalar_xtime_u64(uint64_t d) noexcept {
    const uint64_t hi = (d & UINT64_C(0x8080808080808080)) >> 7u;
    const uint64_t sh = (d & UINT64_C(0x7F7F7F7F7F7F7F7F)) << 1u;
    return sh ^ (hi * UINT64_C(0x1B));
}

inline uint64_t scalar_load_u64(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void scalar_store_u64(uint8_t* p, uint64_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

inline void scalar_scale_one(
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
        std::size_t i = 0u;
        for (; bytes - i >= 8u; i += 8u) {
            scalar_store_u64(out + i, scalar_xtime_u64(scalar_load_u64(src + i)));
        }
        for (; i < bytes; ++i) {
            out[i] = scalar_xtime_byte(src[i]);
        }
        return;
    }
    const uint8_t* lo = lynx_internal::kGf8Tables.lo[c];
    const uint8_t* hi = lynx_internal::kGf8Tables.hi[c];
    for (std::size_t i = 0u; i < bytes; ++i) {
        const uint8_t x = src[i];
        out[i] = static_cast<uint8_t>(lo[x & 0x0Fu] ^ hi[x >> 4u]);
    }
}

} // namespace

LYNX_NOINLINE void clay_couple_pair_scalar(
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
        for (; bytes - i >= 8u; i += 8u) {
            const uint64_t va = scalar_load_u64(a + i);
            const uint64_t vb = scalar_load_u64(b + i);
            scalar_store_u64(out_a + i, va);
            scalar_store_u64(out_b + i, vb);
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
        for (; bytes - i >= 8u; i += 8u) {
            const uint64_t va = scalar_load_u64(a + i);
            const uint64_t vb = scalar_load_u64(b + i);
            scalar_store_u64(out_a + i, vb);
            scalar_store_u64(out_b + i, va);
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
        std::size_t i = 0u;
        for (; bytes - i >= 8u; i += 8u) {
            const uint64_t va = scalar_load_u64(a + i);
            const uint64_t vb = scalar_load_u64(b + i);
            const uint64_t u  = scalar_xtime_u64(va ^ vb);
            scalar_store_u64(out_a + i, va ^ u);
            scalar_store_u64(out_b + i, vb ^ u);
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i];
            const uint8_t vb = b[i];
            const uint8_t u  = scalar_xtime_byte(static_cast<uint8_t>(va ^ vb));
            out_a[i] = static_cast<uint8_t>(va ^ u);
            out_b[i] = static_cast<uint8_t>(vb ^ u);
        }
        return;
    }
    const uint8_t* lo = lynx_internal::kGf8Tables.lo[c];
    const uint8_t* hi = lynx_internal::kGf8Tables.hi[c];
    for (std::size_t i = 0u; i < bytes; ++i) {
        const uint8_t va = a[i];
        const uint8_t vb = b[i];
        const uint8_t d  = static_cast<uint8_t>(va ^ vb);
        const uint8_t u  = static_cast<uint8_t>(lo[d & 0x0Fu] ^ hi[d >> 4u]);
        out_a[i] = static_cast<uint8_t>(va ^ u);
        out_b[i] = static_cast<uint8_t>(vb ^ u);
    }
}

LYNX_NOINLINE void clay_couple_one_scalar(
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
        std::size_t i = 0u;
        for (; bytes - i >= 8u; i += 8u) {
            const uint64_t va = scalar_load_u64(a + i);
            const uint64_t vb = scalar_load_u64(b + i);
            const uint64_t u  = scalar_xtime_u64(va ^ vb);
            scalar_store_u64(out + i, va ^ u);
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i];
            const uint8_t vb = b[i];
            const uint8_t u  = scalar_xtime_byte(static_cast<uint8_t>(va ^ vb));
            out[i] = static_cast<uint8_t>(va ^ u);
        }
        return;
    }
    const uint8_t* lo = lynx_internal::kGf8Tables.lo[c];
    const uint8_t* hi = lynx_internal::kGf8Tables.hi[c];
    for (std::size_t i = 0u; i < bytes; ++i) {
        const uint8_t va = a[i];
        const uint8_t vb = b[i];
        const uint8_t d  = static_cast<uint8_t>(va ^ vb);
        const uint8_t u  = static_cast<uint8_t>(lo[d & 0x0Fu] ^ hi[d >> 4u]);
        out[i] = static_cast<uint8_t>(va ^ u);
    }
}

LYNX_NOINLINE void clay_lincomb2_scalar(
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
        scalar_scale_one(out, src1, c1, bytes);
        return;
    }
    if (c1 == 0u) {
        scalar_scale_one(out, src0, c0, bytes);
        return;
    }
    if (c0 == 1u && c1 == 1u) {
        std::size_t i = 0u;
        for (; bytes - i >= 8u; i += 8u) {
            scalar_store_u64(out + i, scalar_load_u64(src0 + i) ^ scalar_load_u64(src1 + i));
        }
        for (; i < bytes; ++i) {
            out[i] = static_cast<uint8_t>(src0[i] ^ src1[i]);
        }
        return;
    }
    for (std::size_t i = 0u; i < bytes; ++i) {
        const uint8_t x0 = src0[i];
        const uint8_t x1 = src1[i];
        out[i] = static_cast<uint8_t>(scalar_gf8_byte(c0, x0) ^ scalar_gf8_byte(c1, x1));
    }
}

} // namespace lynx_clay
