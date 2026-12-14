/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * lrc_gf.cpp — Strict Baseline Scalar Field Arithmetic, Small Matrix Solvers,
 * KernelTable-Routed Bulk GF(2^32)/GF(2^64)/GF(2^256) Helpers & Overlap Guards.
 * Zero SIMD instructions, zero .init_array, zero COMDATs, zero heap allocations.
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "profiles/lrc/lrc_internal.hpp"

#include <cstring>

namespace lynx_internal {
namespace lrc {

namespace {

void gf64_mul_half(
    const uint16_t a[2],
    const uint16_t b[2],
    uint16_t       out[2]) noexcept {
    /* Level 1 over GF(2^16): u_0^2 + u_0 = 0x2000 */
    const uint16_t p0 = gf16_mul_s(a[0], b[0]);
    const uint16_t p1 = gf16_mul_s(a[1], b[1]);
    const uint16_t pm = gf16_mul_s(static_cast<uint16_t>(a[0] ^ a[1]),
                                   static_cast<uint16_t>(b[0] ^ b[1]));
    out[0] = static_cast<uint16_t>(p0 ^ gf16_mul_s(0x2000u, p1));
    out[1] = static_cast<uint16_t>(pm ^ p0);
}

void gf64_inv_half(const uint16_t a[2], uint16_t out[2]) noexcept {
    const uint16_t conj_lo = static_cast<uint16_t>(a[0] ^ a[1]);
    const uint16_t conj_hi = a[1];
    const uint16_t norm = static_cast<uint16_t>(
        gf16_mul_s(a[0], conj_lo) ^
        gf16_mul_s(0x2000u, gf16_mul_s(a[1], a[1])));
    const uint16_t ni = gf16_inv_s(norm);
    out[0] = gf16_mul_s(conj_lo, ni);
    out[1] = gf16_mul_s(conj_hi, ni);
}

void gf256_mul_lvl1(const uint32_t a[2], const uint32_t b[2], uint32_t out[2]) noexcept {
    /* Level 1 over GF(2^32): u_0^2 + u_0 = 0x20000000 */
    const uint32_t p0 = gf32_mul_s(a[0], b[0]);
    const uint32_t p1 = gf32_mul_s(a[1], b[1]);
    const uint32_t pm = gf32_mul_s(a[0] ^ a[1], b[0] ^ b[1]);
    out[0] = p0 ^ gf32_mul_s(0x20000000u, p1);
    out[1] = pm ^ p0;
}

void gf256_inv_lvl1(const uint32_t a[2], uint32_t out[2]) noexcept {
    const uint32_t clo = a[0] ^ a[1];
    const uint32_t chi = a[1];
    const uint32_t norm = gf32_mul_s(a[0], clo) ^ gf32_mul_s(0x20000000u, gf32_mul_s(a[1], a[1]));
    const uint32_t ni = gf32_inv_s(norm);
    out[0] = gf32_mul_s(clo, ni);
    out[1] = gf32_mul_s(chi, ni);
}

void gf256_mul_lvl2(const uint32_t a[4], const uint32_t b[4], uint32_t out[4]) noexcept {
    /* Level 2 over Level 1: u_1^2 + u_1 = d_1 = (0, 0x20000000) */
    uint32_t p0[2], p1[2], s_a[2], s_b[2], pm[2], dp1[2];
    const uint32_t d1[2] = {0u, 0x20000000u};
    gf256_mul_lvl1(a, b, p0);
    gf256_mul_lvl1(a + 2, b + 2, p1);
    s_a[0] = a[0] ^ a[2]; s_a[1] = a[1] ^ a[3];
    s_b[0] = b[0] ^ b[2]; s_b[1] = b[1] ^ b[3];
    gf256_mul_lvl1(s_a, s_b, pm);
    gf256_mul_lvl1(d1, p1, dp1);
    out[0] = p0[0] ^ dp1[0];
    out[1] = p0[1] ^ dp1[1];
    out[2] = pm[0] ^ p0[0];
    out[3] = pm[1] ^ p0[1];
}

void gf256_inv_lvl2(const uint32_t a[4], uint32_t out[4]) noexcept {
    const uint32_t d1[2] = {0u, 0x20000000u};
    uint32_t clo[2] = {a[0] ^ a[2], a[1] ^ a[3]};
    uint32_t chi[2] = {a[2], a[3]};
    uint32_t t0[2], sq[2], t1[2], norm[2], ni[2];
    gf256_mul_lvl1(a, clo, t0);
    gf256_mul_lvl1(chi, chi, sq);
    gf256_mul_lvl1(d1, sq, t1);
    norm[0] = t0[0] ^ t1[0];
    norm[1] = t0[1] ^ t1[1];
    gf256_inv_lvl1(norm, ni);
    gf256_mul_lvl1(clo, ni, out);
    gf256_mul_lvl1(chi, ni, out + 2);
}

} // namespace

/* ========================================================================== */
/* Scalar GF(2^8), GF(2^16), GF(2^32), GF(2^64), GF(2^256)                    */
/* ========================================================================== */

uint8_t gf8_mul_s(uint8_t a, uint8_t b) noexcept {
    /* Table lookup into frozen A1 .rodata nibble tables (0 SIMD, O(1)). */
    return static_cast<uint8_t>(kGf8Tables.lo[a][b & 0x0Fu] ^ kGf8Tables.hi[a][b >> 4u]);
}

uint8_t gf8_pow_s(uint8_t a, uint32_t e) noexcept {
    uint8_t res = 1u;
    uint8_t base = a;
    while (e > 0u) {
        if ((e & 1u) != 0u) {
            res = gf8_mul_s(res, base);
        }
        base = gf8_mul_s(base, base);
        e >>= 1u;
    }
    return res;
}

uint8_t gf8_inv_s(uint8_t a) noexcept {
    if (a == 0u) {
        return 0u;
    }
    return gf8_pow_s(a, 254u);
}

uint16_t gf16_mul_s(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((a >> 8u) & 0xFFu);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((b >> 8u) & 0xFFu);
    const uint8_t p0 = gf8_mul_s(a0, b0);
    const uint8_t p1 = gf8_mul_s(a1, b1);
    const uint8_t pm = gf8_mul_s(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    const uint8_t lo = static_cast<uint8_t>(p0 ^ kGf8Tables.x20[p1]);
    const uint8_t hi = static_cast<uint8_t>(pm ^ p0);
    return static_cast<uint16_t>(static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8u));
}

uint16_t gf16_inv_s(uint16_t a) noexcept {
    if (a == 0u) {
        return 0u;
    }
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((a >> 8u) & 0xFFu);
    const uint8_t conj_lo = static_cast<uint8_t>(a0 ^ a1);
    const uint8_t conj_hi = a1;
    const uint8_t norm = static_cast<uint8_t>(
        gf8_mul_s(a0, conj_lo) ^ kGf8Tables.x20[gf8_mul_s(a1, a1)]);
    const uint8_t ni = gf8_inv_s(norm);
    const uint8_t lo = gf8_mul_s(conj_lo, ni);
    const uint8_t hi = gf8_mul_s(conj_hi, ni);
    return static_cast<uint16_t>(static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8u));
}

uint16_t gf16_pow_s(uint16_t a, uint32_t e) noexcept {
    uint16_t res = 1u;
    uint16_t base = a;
    while (e > 0u) {
        if ((e & 1u) != 0u) {
            res = gf16_mul_s(res, base);
        }
        base = gf16_mul_s(base, base);
        e >>= 1u;
    }
    return res;
}

uint16_t gf16_frob_s(uint16_t a, uint32_t j) noexcept {
    const uint32_t steps = j & 15u;
    uint16_t cur = a;
    for (uint32_t s = 0u; s < steps; ++s) {
        cur = gf16_mul_s(cur, cur);
    }
    return cur;
}

uint32_t gf32_mul_s(uint32_t a, uint32_t b) noexcept {
    const uint16_t a0 = static_cast<uint16_t>(a & 0xFFFFu);
    const uint16_t a1 = static_cast<uint16_t>((a >> 16u) & 0xFFFFu);
    const uint16_t b0 = static_cast<uint16_t>(b & 0xFFFFu);
    const uint16_t b1 = static_cast<uint16_t>((b >> 16u) & 0xFFFFu);
    const uint16_t p0 = gf16_mul_s(a0, b0);
    const uint16_t p1 = gf16_mul_s(a1, b1);
    const uint16_t pm = gf16_mul_s(static_cast<uint16_t>(a0 ^ a1), static_cast<uint16_t>(b0 ^ b1));
    const uint16_t lo = static_cast<uint16_t>(p0 ^ gf16_mul_s(0x2000u, p1));
    const uint16_t hi = static_cast<uint16_t>(pm ^ p0);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
}

uint32_t gf32_inv_s(uint32_t a) noexcept {
    if (a == 0u) {
        return 0u;
    }
    const uint16_t a0 = static_cast<uint16_t>(a & 0xFFFFu);
    const uint16_t a1 = static_cast<uint16_t>((a >> 16u) & 0xFFFFu);
    const uint16_t clo = static_cast<uint16_t>(a0 ^ a1);
    const uint16_t chi = a1;
    const uint16_t norm = static_cast<uint16_t>(
        gf16_mul_s(a0, clo) ^ gf16_mul_s(0x2000u, gf16_mul_s(a1, a1)));
    const uint16_t ni = gf16_inv_s(norm);
    return static_cast<uint32_t>(gf16_mul_s(clo, ni)) |
           (static_cast<uint32_t>(gf16_mul_s(chi, ni)) << 16u);
}

uint32_t gf32_pow_s(uint32_t a, uint32_t e) noexcept {
    uint32_t res = 1u;
    uint32_t base = a;
    while (e > 0u) {
        if ((e & 1u) != 0u) {
            res = gf32_mul_s(res, base);
        }
        base = gf32_mul_s(base, base);
        e >>= 1u;
    }
    return res;
}

Gf64Elem gf64_zero() noexcept {
    return Gf64Elem{{0u, 0u, 0u, 0u}};
}

Gf64Elem gf64_one() noexcept {
    return Gf64Elem{{1u, 0u, 0u, 0u}};
}

Gf64Elem gf64_z() noexcept {
    /* z_gen at level 2 (h = 4): (0, 0, 1, 0) */
    return Gf64Elem{{0u, 0u, 1u, 0u}};
}

Gf64Elem gf64_add(const Gf64Elem& a, const Gf64Elem& b) noexcept {
    Gf64Elem r{};
    for (std::size_t i = 0u; i < 4u; ++i) {
        r.limb[i] = static_cast<uint16_t>(a.limb[i] ^ b.limb[i]);
    }
    return r;
}

Gf64Elem gf64_scale_b(uint16_t c, const Gf64Elem& a) noexcept {
    Gf64Elem r{};
    if (c == 0u) {
        return r;
    }
    for (std::size_t i = 0u; i < 4u; ++i) {
        r.limb[i] = gf16_mul_s(c, a.limb[i]);
    }
    return r;
}

Gf64Elem gf64_mul(const Gf64Elem& a, const Gf64Elem& b) noexcept {
    /* Level 2 over Level 1: d_1 = (0, 0x2000) */
    uint16_t p0[2], p1[2], sa[2], sb[2], pm[2], dp1[2];
    const uint16_t d1[2] = {0u, 0x2000u};
    gf64_mul_half(a.limb, b.limb, p0);
    gf64_mul_half(a.limb + 2, b.limb + 2, p1);
    sa[0] = static_cast<uint16_t>(a.limb[0] ^ a.limb[2]);
    sa[1] = static_cast<uint16_t>(a.limb[1] ^ a.limb[3]);
    sb[0] = static_cast<uint16_t>(b.limb[0] ^ b.limb[2]);
    sb[1] = static_cast<uint16_t>(b.limb[1] ^ b.limb[3]);
    gf64_mul_half(sa, sb, pm);
    gf64_mul_half(d1, p1, dp1);
    Gf64Elem out{};
    out.limb[0] = static_cast<uint16_t>(p0[0] ^ dp1[0]);
    out.limb[1] = static_cast<uint16_t>(p0[1] ^ dp1[1]);
    out.limb[2] = static_cast<uint16_t>(pm[0] ^ p0[0]);
    out.limb[3] = static_cast<uint16_t>(pm[1] ^ p0[1]);
    return out;
}

Gf64Elem gf64_inv(const Gf64Elem& a) noexcept {
    const uint16_t d1[2] = {0u, 0x2000u};
    uint16_t clo[2] = {
        static_cast<uint16_t>(a.limb[0] ^ a.limb[2]),
        static_cast<uint16_t>(a.limb[1] ^ a.limb[3])
    };
    uint16_t chi[2] = {a.limb[2], a.limb[3]};
    uint16_t t0[2], sq[2], t1[2], norm[2], ni[2];
    gf64_mul_half(a.limb, clo, t0);
    gf64_mul_half(chi, chi, sq);
    gf64_mul_half(d1, sq, t1);
    norm[0] = static_cast<uint16_t>(t0[0] ^ t1[0]);
    norm[1] = static_cast<uint16_t>(t0[1] ^ t1[1]);
    gf64_inv_half(norm, ni);
    Gf64Elem out{};
    gf64_mul_half(clo, ni, out.limb);
    gf64_mul_half(chi, ni, out.limb + 2);
    return out;
}

bool gf64_is_zero(const Gf64Elem& a) noexcept {
    return (a.limb[0] | a.limb[1] | a.limb[2] | a.limb[3]) == 0u;
}

Gf256Elem gf256_zero() noexcept {
    return Gf256Elem{{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};
}

Gf256Elem gf256_one() noexcept {
    return Gf256Elem{{1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};
}

Gf256Elem gf256_z() noexcept {
    /* z_gen at level 3 (h = 8): (0,0,0,0, 1,0,0,0) */
    return Gf256Elem{{0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u}};
}

Gf256Elem gf256_add(const Gf256Elem& a, const Gf256Elem& b) noexcept {
    Gf256Elem r{};
    for (std::size_t i = 0u; i < 8u; ++i) {
        r.limb[i] = a.limb[i] ^ b.limb[i];
    }
    return r;
}

Gf256Elem gf256_scale_b(uint32_t c, const Gf256Elem& a) noexcept {
    Gf256Elem r{};
    if (c == 0u) {
        return r;
    }
    for (std::size_t i = 0u; i < 8u; ++i) {
        r.limb[i] = gf32_mul_s(c, a.limb[i]);
    }
    return r;
}

Gf256Elem gf256_mul(const Gf256Elem& a, const Gf256Elem& b) noexcept {
    /* Level 3 over Level 2: d_2 = (0, 0, 0, 0x20000000) */
    const uint32_t d2[4] = {0u, 0u, 0u, 0x20000000u};
    uint32_t p0[4], p1[4], sa[4], sb[4], pm[4], dp1[4];
    gf256_mul_lvl2(a.limb, b.limb, p0);
    gf256_mul_lvl2(a.limb + 4, b.limb + 4, p1);
    for (std::size_t i = 0u; i < 4u; ++i) {
        sa[i] = a.limb[i] ^ a.limb[i + 4u];
        sb[i] = b.limb[i] ^ b.limb[i + 4u];
    }
    gf256_mul_lvl2(sa, sb, pm);
    gf256_mul_lvl2(d2, p1, dp1);
    Gf256Elem out{};
    for (std::size_t i = 0u; i < 4u; ++i) {
        out.limb[i]      = p0[i] ^ dp1[i];
        out.limb[i + 4u] = pm[i] ^ p0[i];
    }
    return out;
}

Gf256Elem gf256_inv(const Gf256Elem& a) noexcept {
    const uint32_t d2[4] = {0u, 0u, 0u, 0x20000000u};
    uint32_t clo[4], chi[4], t0[4], sq[4], t1[4], norm[4], ni[4];
    for (std::size_t i = 0u; i < 4u; ++i) {
        clo[i] = a.limb[i] ^ a.limb[i + 4u];
        chi[i] = a.limb[i + 4u];
    }
    gf256_mul_lvl2(a.limb, clo, t0);
    gf256_mul_lvl2(chi, chi, sq);
    gf256_mul_lvl2(d2, sq, t1);
    for (std::size_t i = 0u; i < 4u; ++i) {
        norm[i] = t0[i] ^ t1[i];
    }
    gf256_inv_lvl2(norm, ni);
    Gf256Elem out{};
    gf256_mul_lvl2(clo, ni, out.limb);
    gf256_mul_lvl2(chi, ni, out.limb + 4);
    return out;
}

bool gf256_is_zero(const Gf256Elem& a) noexcept {
    uint32_t acc = 0u;
    for (std::size_t i = 0u; i < 8u; ++i) {
        acc |= a.limb[i];
    }
    return acc == 0u;
}

/* ========================================================================== */
/* Small Matrix Solvers                                                       */
/* ========================================================================== */

bool mat_inv_gf8(uint8_t* mat, uint8_t* inv_out, std::size_t n) noexcept {
    if (n == 0u || n > 24u) {
        return false;
    }
    std::memset(inv_out, 0, n * n);
    for (std::size_t i = 0u; i < n; ++i) {
        inv_out[i * n + i] = 1u;
    }
    for (std::size_t col = 0u; col < n; ++col) {
        std::size_t piv = col;
        while (piv < n && mat[piv * n + col] == 0u) {
            ++piv;
        }
        if (piv == n) {
            return false;
        }
        if (piv != col) {
            for (std::size_t j = 0u; j < n; ++j) {
                const uint8_t t0 = mat[col * n + j];
                mat[col * n + j] = mat[piv * n + j];
                mat[piv * n + j] = t0;
                const uint8_t t1 = inv_out[col * n + j];
                inv_out[col * n + j] = inv_out[piv * n + j];
                inv_out[piv * n + j] = t1;
            }
        }
        const uint8_t iv = gf8_inv_s(mat[col * n + col]);
        for (std::size_t j = 0u; j < n; ++j) {
            mat[col * n + j] = gf8_mul_s(mat[col * n + j], iv);
            inv_out[col * n + j] = gf8_mul_s(inv_out[col * n + j], iv);
        }
        for (std::size_t r = 0u; r < n; ++r) {
            if (r == col) {
                continue;
            }
            const uint8_t f = mat[r * n + col];
            if (f == 0u) {
                continue;
            }
            for (std::size_t j = 0u; j < n; ++j) {
                mat[r * n + j] ^= gf8_mul_s(f, mat[col * n + j]);
                inv_out[r * n + j] ^= gf8_mul_s(f, inv_out[col * n + j]);
            }
        }
    }
    return true;
}

bool mat_inv_gf16(uint16_t* mat, uint16_t* inv_out, std::size_t n) noexcept {
    if (n == 0u || n > 24u) {
        return false;
    }
    std::memset(inv_out, 0, n * n * sizeof(uint16_t));
    for (std::size_t i = 0u; i < n; ++i) {
        inv_out[i * n + i] = 1u;
    }
    for (std::size_t col = 0u; col < n; ++col) {
        std::size_t piv = col;
        while (piv < n && mat[piv * n + col] == 0u) {
            ++piv;
        }
        if (piv == n) {
            return false;
        }
        if (piv != col) {
            for (std::size_t j = 0u; j < n; ++j) {
                const uint16_t t0 = mat[col * n + j];
                mat[col * n + j] = mat[piv * n + j];
                mat[piv * n + j] = t0;
                const uint16_t t1 = inv_out[col * n + j];
                inv_out[col * n + j] = inv_out[piv * n + j];
                inv_out[piv * n + j] = t1;
            }
        }
        const uint16_t iv = gf16_inv_s(mat[col * n + col]);
        for (std::size_t j = 0u; j < n; ++j) {
            mat[col * n + j] = gf16_mul_s(mat[col * n + j], iv);
            inv_out[col * n + j] = gf16_mul_s(inv_out[col * n + j], iv);
        }
        for (std::size_t r = 0u; r < n; ++r) {
            if (r == col) {
                continue;
            }
            const uint16_t f = mat[r * n + col];
            if (f == 0u) {
                continue;
            }
            for (std::size_t j = 0u; j < n; ++j) {
                mat[r * n + j] ^= gf16_mul_s(f, mat[col * n + j]);
                inv_out[r * n + j] ^= gf16_mul_s(f, inv_out[col * n + j]);
            }
        }
    }
    return true;
}

bool mat_inv_gf32(uint32_t* mat, uint32_t* inv_out, std::size_t n) noexcept {
    if (n == 0u || n > 16u) {
        return false;
    }
    std::memset(inv_out, 0, n * n * sizeof(uint32_t));
    for (std::size_t i = 0u; i < n; ++i) {
        inv_out[i * n + i] = 1u;
    }
    for (std::size_t col = 0u; col < n; ++col) {
        std::size_t piv = col;
        while (piv < n && mat[piv * n + col] == 0u) {
            ++piv;
        }
        if (piv == n) {
            return false;
        }
        if (piv != col) {
            for (std::size_t j = 0u; j < n; ++j) {
                const uint32_t t0 = mat[col * n + j];
                mat[col * n + j] = mat[piv * n + j];
                mat[piv * n + j] = t0;
                const uint32_t t1 = inv_out[col * n + j];
                inv_out[col * n + j] = inv_out[piv * n + j];
                inv_out[piv * n + j] = t1;
            }
        }
        const uint32_t iv = gf32_inv_s(mat[col * n + col]);
        for (std::size_t j = 0u; j < n; ++j) {
            mat[col * n + j] = gf32_mul_s(mat[col * n + j], iv);
            inv_out[col * n + j] = gf32_mul_s(inv_out[col * n + j], iv);
        }
        for (std::size_t r = 0u; r < n; ++r) {
            if (r == col) {
                continue;
            }
            const uint32_t f = mat[r * n + col];
            if (f == 0u) {
                continue;
            }
            for (std::size_t j = 0u; j < n; ++j) {
                mat[r * n + j] ^= gf32_mul_s(f, mat[col * n + j]);
                inv_out[r * n + j] ^= gf32_mul_s(f, inv_out[col * n + j]);
            }
        }
    }
    return true;
}

bool mat_inv_gf2_4x4(const uint8_t mat[4][4], uint8_t inv_out[4][4]) noexcept {
    uint8_t a[4][8];
    for (std::size_t r = 0u; r < 4u; ++r) {
        for (std::size_t c = 0u; c < 4u; ++c) {
            a[r][c]      = static_cast<uint8_t>(mat[r][c] & 1u);
            a[r][c + 4u] = (r == c) ? 1u : 0u;
        }
    }
    for (std::size_t c = 0u; c < 4u; ++c) {
        std::size_t piv = c;
        while (piv < 4u && a[piv][c] == 0u) {
            ++piv;
        }
        if (piv == 4u) {
            return false;
        }
        if (piv != c) {
            for (std::size_t j = 0u; j < 8u; ++j) {
                const uint8_t tmp = a[c][j];
                a[c][j]   = a[piv][j];
                a[piv][j] = tmp;
            }
        }
        for (std::size_t r = 0u; r < 4u; ++r) {
            if (r != c && a[r][c] != 0u) {
                for (std::size_t j = 0u; j < 8u; ++j) {
                    a[r][j] ^= a[c][j];
                }
            }
        }
    }
    for (std::size_t r = 0u; r < 4u; ++r) {
        for (std::size_t c = 0u; c < 4u; ++c) {
            inv_out[r][c] = a[r][c + 4u];
        }
    }
    return true;
}

bool solve_rowspace_gf16(
    const uint16_t* b_rows,
    std::size_t     num_helpers,
    std::size_t     cols,
    const uint16_t* t_rows,
    std::size_t     num_targets,
    uint16_t*       x_out) noexcept {
    if (num_helpers == 0u || num_helpers > 64u || cols == 0u || cols > 64u ||
        num_targets == 0u || num_targets > 24u) {
        return false;
    }
    /*
     * Reduce B_rows [num_helpers x cols] to RREF tracking linear combinations
     * in comb[num_helpers x num_helpers] so basis_row[r] = sum_h comb[r][h] * B_rows[h].
     */
    uint16_t basis[64][64];
    uint16_t comb[64][64];
    std::size_t piv_col[64];
    std::size_t rank = 0u;

    for (std::size_t h = 0u; h < num_helpers; ++h) {
        uint16_t row[64];
        uint16_t w[64];
        for (std::size_t c = 0u; c < cols; ++c) {
            row[c] = b_rows[h * cols + c];
        }
        for (std::size_t k = 0u; k < num_helpers; ++k) {
            w[k] = (k == h) ? 1u : 0u;
        }
        for (std::size_t r = 0u; r < rank; ++r) {
            const uint16_t f = row[piv_col[r]];
            if (f == 0u) {
                continue;
            }
            for (std::size_t c = 0u; c < cols; ++c) {
                row[c] ^= gf16_mul_s(f, basis[r][c]);
            }
            for (std::size_t k = 0u; k < num_helpers; ++k) {
                w[k] ^= gf16_mul_s(f, comb[r][k]);
            }
        }
        std::size_t pc = 0u;
        while (pc < cols && row[pc] == 0u) {
            ++pc;
        }
        if (pc == cols) {
            continue;
        }
        const uint16_t iv = gf16_inv_s(row[pc]);
        for (std::size_t c = 0u; c < cols; ++c) {
            row[c] = gf16_mul_s(row[c], iv);
        }
        for (std::size_t k = 0u; k < num_helpers; ++k) {
            w[k] = gf16_mul_s(w[k], iv);
        }
        /* Back-eliminate existing basis rows at column pc. */
        for (std::size_t r = 0u; r < rank; ++r) {
            const uint16_t f = basis[r][pc];
            if (f == 0u) {
                continue;
            }
            for (std::size_t c = 0u; c < cols; ++c) {
                basis[r][c] ^= gf16_mul_s(f, row[c]);
            }
            for (std::size_t k = 0u; k < num_helpers; ++k) {
                comb[r][k] ^= gf16_mul_s(f, w[k]);
            }
        }
        for (std::size_t c = 0u; c < cols; ++c) {
            basis[rank][c] = row[c];
        }
        for (std::size_t k = 0u; k < num_helpers; ++k) {
            comb[rank][k] = w[k];
        }
        piv_col[rank] = pc;
        ++rank;
    }

    for (std::size_t ti = 0u; ti < num_targets; ++ti) {
        uint16_t rem[64];
        uint16_t coef[64];
        for (std::size_t c = 0u; c < cols; ++c) {
            rem[c] = t_rows[ti * cols + c];
        }
        for (std::size_t k = 0u; k < num_helpers; ++k) {
            coef[k] = 0u;
        }
        for (std::size_t r = 0u; r < rank; ++r) {
            const uint16_t f = rem[piv_col[r]];
            if (f == 0u) {
                continue;
            }
            for (std::size_t c = 0u; c < cols; ++c) {
                rem[c] ^= gf16_mul_s(f, basis[r][c]);
            }
            for (std::size_t k = 0u; k < num_helpers; ++k) {
                coef[k] ^= gf16_mul_s(f, comb[r][k]);
            }
        }
        for (std::size_t c = 0u; c < cols; ++c) {
            if (rem[c] != 0u) {
                return false;
            }
        }
        for (std::size_t k = 0u; k < num_helpers; ++k) {
            x_out[ti * num_helpers + k] = coef[k];
        }
    }
    return true;
}

/* ========================================================================== */
/* KernelTable-Routed Bulk GF(2^32) / GF(2^64) / GF(2^256) Stripe Helpers     */
/* ========================================================================== */

const KernelTable& resolve_kt(const KernelTable* kt) noexcept {
    return (kt != nullptr) ? *kt : active_kernel_table();
}

void bulk_gf32_mul(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    uint32_t           coeff,
    std::size_t        bytes,
    uint8_t*           tmp_plane) noexcept {
    if (bytes == 0u) {
        return;
    }
    if (coeff == 0u) {
        std::memset(dst, 0, bytes);
        return;
    }
    if (coeff == 1u) {
        if (dst != src) {
            std::memcpy(dst, src, bytes);
        }
        return;
    }
    const uint16_t c0   = static_cast<uint16_t>(coeff & 0xFFFFu);
    const uint16_t c1   = static_cast<uint16_t>((coeff >> 16u) & 0xFFFFu);
    const uint16_t c01  = static_cast<uint16_t>(c0 ^ c1);
    const uint16_t c1_x = gf16_mul_s(0x2000u, c1);
    /*
     * 4 KiB sector-tiled GF(2^32) multiply: keeps [lo | hi] limb planes co-located
     * inside each physical 4 KiB sector so single-sector updates never fan out.
     */
    for (std::size_t off = 0u; off < bytes; ) {
        const std::size_t rem    = bytes - off;
        const std::size_t tile_b = (rem >= 4096u) ? 4096u : rem;
        const std::size_t half   = tile_b / 2u;
        uint8_t* d0              = dst + off;
        uint8_t* d1              = dst + off + half;
        const uint8_t* s0        = src + off;
        const uint8_t* s1        = src + off + half;
        kt.gf16_mul(tmp_plane, s0, c0, half);
        if (c1_x != 0u) {
            kt.gf16_muladd(tmp_plane, s1, c1_x, half);
        }
        kt.gf16_mul(d1, s1, c01, half);
        if (c1 != 0u) {
            kt.gf16_muladd(d1, s0, c1, half);
        }
        std::memcpy(d0, tmp_plane, half);
        off += tile_b;
    }
}

void bulk_gf32_muladd(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    uint32_t           coeff,
    std::size_t        bytes,
    uint8_t*           tmp_a,
    uint8_t*           tmp_b) noexcept {
    if (bytes == 0u || coeff == 0u) {
        return;
    }
    if (coeff == 1u) {
        kt.xor_acc(dst, src, bytes);
        return;
    }
    const uint16_t c0  = static_cast<uint16_t>(coeff & 0xFFFFu);
    const uint16_t c1  = static_cast<uint16_t>((coeff >> 16u) & 0xFFFFu);
    const uint16_t c01 = static_cast<uint16_t>(c0 ^ c1);
    const uint16_t c1x = gf16_mul_s(0x2000u, c1);
    for (std::size_t off = 0u; off < bytes; ) {
        const std::size_t rem    = bytes - off;
        const std::size_t tile_b = (rem >= 4096u) ? 4096u : rem;
        const std::size_t half   = tile_b / 2u;
        const uint8_t* s0        = src + off;
        const uint8_t* s1        = src + off + half;

        if (c0 != 0u) {
            kt.gf16_mul(tmp_a, s0, c0, half);
        } else {
            std::memset(tmp_a, 0, half);
        }
        if (c1x != 0u) {
            kt.gf16_muladd(tmp_a, s1, c1x, half);
        }
        if (c1 != 0u) {
            kt.gf16_mul(tmp_b, s0, c1, half);
        } else {
            std::memset(tmp_b, 0, half);
        }
        if (c01 != 0u) {
            kt.gf16_muladd(tmp_b, s1, c01, half);
        }
        kt.xor_acc(dst + off, tmp_a, half);
        kt.xor_acc(dst + off + half, tmp_b, half);
        off += tile_b;
    }
}

void bulk_gf64_scale_b_add(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    uint16_t           c_gf16,
    std::size_t        bytes) noexcept {
    if (bytes == 0u || c_gf16 == 0u) {
        return;
    }
    if (c_gf16 == 1u) {
        kt.xor_acc(dst, src, bytes);
        return;
    }
    kt.gf16_muladd(dst, src, c_gf16, bytes);
}

void bulk_gf64_mul_z_add(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    uint16_t           scale_gf16,
    std::size_t        bytes,
    uint8_t*           tmp_limb) noexcept {
    /*
     * 4 KiB sector-tiled GF(2^64) multiply-by-(scale * z) and accumulate:
     * keeps all 4 GF(2^16) limb planes inside each <= 4096 B physical sector
     * (1024 B per limb on 4 KiB tiles -> exact 64 B AVX-512 multiple & L1-hot).
     */
    if (bytes == 0u || scale_gf16 == 0u) {
        return;
    }
    const uint16_t c_2000  = gf16_mul_s(scale_gf16, 0x2000u);
    const uint16_t c_2000s = gf16_mul_s(c_2000, 0x2000u);
    for (std::size_t off = 0u; off < bytes; ) {
        const std::size_t rem        = bytes - off;
        const std::size_t tile_b     = (rem >= 4096u) ? 4096u : rem;
        const std::size_t limb_bytes = tile_b / 4u;
        const uint8_t* s             = src + off;
        uint8_t* d                   = dst + off;
        const uint8_t* a0            = s;
        const uint8_t* a1            = s + limb_bytes;
        const uint8_t* a2            = s + 2u * limb_bytes;
        const uint8_t* a3            = s + 3u * limb_bytes;

        kt.gf16_muladd(d, a3, c_2000s, limb_bytes);
        kt.xor_diff(a2, a3, tmp_limb, limb_bytes);
        kt.gf16_muladd(d + limb_bytes, tmp_limb, c_2000, limb_bytes);
        kt.xor_diff(a0, a2, tmp_limb, limb_bytes);
        kt.gf16_muladd(d + 2u * limb_bytes, tmp_limb, scale_gf16, limb_bytes);
        kt.xor_diff(a1, a3, tmp_limb, limb_bytes);
        kt.gf16_muladd(d + 3u * limb_bytes, tmp_limb, scale_gf16, limb_bytes);
        off += tile_b;
    }
}

void bulk_gf64_mul_elem(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    const Gf64Elem&    coeff,
    std::size_t        bytes,
    bool               accumulate) noexcept {
    if (bytes == 0u) {
        return;
    }
    /* Represent multiplication by `coeff` as a 4x4 matrix over GF(2^16) on 4 KiB sector-tiled limb planes. */
    uint16_t mat[16];
    for (std::size_t col = 0u; col < 4u; ++col) {
        Gf64Elem basis = gf64_zero();
        basis.limb[col] = 1u;
        const Gf64Elem prod = gf64_mul(coeff, basis);
        for (std::size_t row = 0u; row < 4u; ++row) {
            mat[row * 4u + col] = prod.limb[row];
        }
    }
    for (std::size_t off = 0u; off < bytes; ) {
        const std::size_t rem        = bytes - off;
        const std::size_t tile_b     = (rem >= 4096u) ? 4096u : rem;
        const std::size_t limb_bytes = tile_b / 4u;
        const uint8_t* s             = src + off;
        uint8_t* d                   = dst + off;
        const uint8_t* in_ptrs[4] = {
            s, s + limb_bytes, s + 2u * limb_bytes, s + 3u * limb_bytes
        };
        uint8_t* out_ptrs[4] = {
            d, d + limb_bytes, d + 2u * limb_bytes, d + 3u * limb_bytes
        };
        kt.gf16_matvec(mat, 4u, 4u, in_ptrs, out_ptrs, limb_bytes, accumulate);
        off += tile_b;
    }
}

void bulk_gf256_scale_b_add(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    uint32_t           c_gf32,
    std::size_t        bytes,
    uint8_t*           tmp_a,
    uint8_t*           tmp_b) noexcept {
    if (bytes == 0u || c_gf32 == 0u) {
        return;
    }
    if (c_gf32 == 1u) {
        kt.xor_acc(dst, src, bytes);
        return;
    }
    /* 4 KiB sector-tiled: 8 GF(2^32) limbs (= 16 GF(2^16) planes of 256 B) per 4096 B tile! */
    for (std::size_t off = 0u; off < bytes; ) {
        const std::size_t rem          = bytes - off;
        const std::size_t tile_b       = (rem >= 4096u) ? 4096u : rem;
        const std::size_t limb32_bytes = tile_b / 8u;
        for (std::size_t i = 0u; i < 8u; ++i) {
            bulk_gf32_muladd(
                kt,
                dst + off + i * limb32_bytes,
                src + off + i * limb32_bytes,
                c_gf32,
                limb32_bytes,
                tmp_a,
                tmp_b);
        }
        off += tile_b;
    }
}

void bulk_gf256_mul_z_add(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    uint32_t           scale_gf32,
    std::size_t        bytes,
    uint8_t*           tmp_a,
    uint8_t*           tmp_b,
    uint8_t*           tmp_c) noexcept {
    if (bytes == 0u || scale_gf32 == 0u) {
        return;
    }
    const Gf256Elem elem = gf256_scale_b(scale_gf32, gf256_z());
    (void)tmp_c;
    bulk_gf256_mul_elem(kt, dst, src, elem, bytes, true, tmp_a, tmp_b);
}

void bulk_gf256_mul_elem(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    const Gf256Elem&   coeff,
    std::size_t        bytes,
    bool               accumulate,
    uint8_t*           tmp_a,
    uint8_t*           tmp_b) noexcept {
    if (bytes == 0u) {
        return;
    }
    /* Build 16x16 GF(2^16) matrix on 4 KiB sector-tiled limb planes (256 B/plane on 4 KiB tiles). */
    uint16_t mat[256];
    for (std::size_t col = 0u; col < 16u; ++col) {
        Gf256Elem basis = gf256_zero();
        const std::size_t l32 = col / 2u;
        basis.limb[l32] = ((col & 1u) == 0u) ? 1u : 0x00010000u;
        const Gf256Elem prod = gf256_mul(coeff, basis);
        for (std::size_t row32 = 0u; row32 < 8u; ++row32) {
            mat[(2u * row32) * 16u + col]       = static_cast<uint16_t>(prod.limb[row32] & 0xFFFFu);
            mat[(2u * row32 + 1u) * 16u + col]  = static_cast<uint16_t>((prod.limb[row32] >> 16u) & 0xFFFFu);
        }
    }
    (void)tmp_a;
    (void)tmp_b;
    for (std::size_t off = 0u; off < bytes; ) {
        const std::size_t rem           = bytes - off;
        const std::size_t tile_b        = (rem >= 4096u) ? 4096u : rem;
        const std::size_t plane16_bytes = tile_b / 16u;
        const uint8_t* in_ptrs[16];
        uint8_t* out_ptrs[16];
        for (std::size_t i = 0u; i < 16u; ++i) {
            in_ptrs[i]  = src + off + i * plane16_bytes;
            out_ptrs[i] = dst + off + i * plane16_bytes;
        }
        kt.gf16_matvec(mat, 16u, 16u, in_ptrs, out_ptrs, plane16_bytes, accumulate);
        off += tile_b;
    }
}

/* ========================================================================== */
/* Span, Overlap, Alignment & Node-Mapping Utilities                          */
/* ========================================================================== */

bool span_valid(const void* ptr, std::size_t len) noexcept {
    if (len == 0u) {
        return true;
    }
    if (ptr == nullptr) {
        return false;
    }
    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(ptr);
    return len <= (UINTPTR_MAX - base);
}

bool spans_overlap(const void* a, std::size_t la, const void* b, std::size_t lb) noexcept {
    if (la == 0u || lb == 0u || a == nullptr || b == nullptr) {
        return false;
    }
    const std::uintptr_t a0 = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t b0 = reinterpret_cast<std::uintptr_t>(b);
    if (a0 <= b0) {
        return la > static_cast<std::size_t>(b0 - a0);
    }
    return lb > static_cast<std::size_t>(a0 - b0);
}

uint8_t* align_up_64(void* ptr, std::size_t bytes, std::size_t* out_avail) noexcept {
    if (ptr == nullptr) {
        if (out_avail != nullptr) {
            *out_avail = 0u;
        }
        return nullptr;
    }
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uintptr_t rem  = addr & 63u;
    const std::size_t pad     = (rem == 0u) ? 0u : static_cast<std::size_t>(64u - rem);
    if (pad > bytes) {
        if (out_avail != nullptr) {
            *out_avail = 0u;
        }
        return nullptr;
    }
    if (out_avail != nullptr) {
        *out_avail = bytes - pad;
    }
    return reinterpret_cast<uint8_t*>(addr + pad);
}

std::size_t round_up_64(std::size_t n) noexcept {
    if (n > (SIZE_MAX - 63u)) {
        return SIZE_MAX;
    }
    return (n + 63u) & ~std::size_t(63u);
}

bool lrc_plan_valid(const LrcPlan* plan) noexcept {
    if (plan == nullptr || !span_valid(plan, sizeof(*plan)) || plan->magic != kLrcPlanMagic) {
        return false;
    }
    if (plan->k == 0u || plan->k > kLrcMaxNodes ||
        plan->l == 0u || plan->l > kLrcMaxGroups ||
        plan->r == 0u || plan->r > kLrcMaxGlobalR ||
        plan->alpha == 0u || plan->alpha > kLrcMaxAlpha ||
        plan->symbol_bytes == 0u || plan->is_all_symbol > 1u) {
        return false;
    }
    const uint64_t n64 = static_cast<uint64_t>(plan->k) +
                         static_cast<uint64_t>(plan->l) +
                         static_cast<uint64_t>(plan->r);
    if (n64 != static_cast<uint64_t>(plan->n) || n64 > kLrcMaxNodes ||
        plan->distance != (plan->r + 2u)) {
        return false;
    }

    /* Variant-specific immutable geometry & field invariants */
    switch (plan->variant) {
        case LRC_VAR_P300_SUMRANK: {
            if (plan->alpha != 1u || plan->is_all_symbol != 0u || plan->r > 4u || plan->k < plan->l) {
                return false;
            }
            const uint64_t k64    = plan->k;
            const uint64_t l64    = plan->l;
            const uint32_t max_kg = static_cast<uint32_t>((k64 + l64 - 1u) / l64);
            const bool fits_q16   = (max_kg <= 15u && plan->l <= 14u);
            const bool fits_q256  = (plan->r <= 2u && max_kg <= 255u && plan->l <= 254u);
            if (!fits_q16 && !fits_q256) {
                return false;
            }
            const bool use_gf8      = (plan->r <= 2u && fits_q16);
            const uint32_t exp_bits = use_gf8 ? 8u : 16u;
            const uint32_t exp_sb   = use_gf8 ? 1u : 2u;
            if (plan->base_field_bits != exp_bits || plan->symbol_bytes != exp_sb) {
                return false;
            }
            break;
        }
        case LRC_VAR_P301_CAUCHY: {
            const uint64_t kr1 = static_cast<uint64_t>(plan->k) + static_cast<uint64_t>(plan->r) + 1u;
            if (plan->alpha != 1u || plan->is_all_symbol != 0u || plan->r > 4u || plan->k < plan->l ||
                kr1 > static_cast<uint64_t>(kLrcMaxNodes) ||
                plan->base_field_bits != 8u || plan->symbol_bytes != 1u) {
                return false;
            }
            break;
        }
        case LRC_VAR_P305_H3_CERTIFIED:
            if (plan->alpha != 1u || plan->is_all_symbol != 0u || plan->r != 3u ||
                plan->base_field_bits != 8u || plan->symbol_bytes != 1u) { return false; }
            if (!((plan->k == 16u && plan->l == 2u) || (plan->k == 13u && plan->l == 3u) ||
                  (plan->k == 12u && plan->l == 3u) || (plan->k == 16u && plan->l == 4u))) { return false; }
            break;
        case LRC_VAR_P308_H4_ORBIT:
            if (plan->k != 16u || plan->l != 2u || plan->r != 4u || plan->alpha != 1u ||
                plan->is_all_symbol != 0u || plan->base_field_bits != 8u || plan->symbol_bytes != 1u) { return false; }
            break;
        case LRC_VAR_P309_H4_SHIFT4:
            if (plan->k != 16u || plan->l != 2u || plan->r != 4u || plan->alpha != 4u ||
                plan->is_all_symbol != 0u || plan->base_field_bits != 8u || plan->symbol_bytes != 1u) { return false; }
            break;
        case LRC_VAR_ARENA_AS_PACK4_LW:
        case LRC_VAR_ARENA_AS_PACK4_RF:
            if (plan->k != 16u || plan->l != 2u || plan->r != 4u || plan->alpha != 4u ||
                plan->is_all_symbol != 0u || plan->base_field_bits != 16u || plan->symbol_bytes != 2u) { return false; }
            break;
        case LRC_VAR_ARENA_FROB16_ONDEMAND:
        case LRC_VAR_ARENA_FROB16_ORBIT_SORTED:
            if (plan->k != 32u || plan->l != 4u || plan->r != 4u || plan->alpha != 1u ||
                plan->is_all_symbol != 0u || plan->base_field_bits != 16u || plan->symbol_bytes != 2u) { return false; }
            if (plan->frob16_seed != FROB16_SEED_KUMMER_VK &&
                plan->frob16_seed != FROB16_SEED_RATIONAL_V0 &&
                plan->frob16_seed != FROB16_SEED_GENUS1_ES) { return false; }
            break;
        case LRC_VAR_ARENA_D32_TRANSPOSE:
            if (plan->k != 32u || plan->l != 4u || plan->r != 4u || plan->alpha != 4u ||
                plan->is_all_symbol != 0u || plan->base_field_bits != 16u || plan->symbol_bytes != 8u) { return false; }
            break;
        case LRC_VAR_ARENA_A32_TRANSPOSE:
            if (plan->k != 32u || plan->l != 4u || plan->r != 4u || plan->alpha != 4u ||
                plan->is_all_symbol != 1u || plan->base_field_bits != 16u || plan->symbol_bytes != 8u) { return false; }
            break;
        case LRC_VAR_ARENA_D64_TRANSPOSE:
            if (plan->k != 64u || plan->l != 8u || plan->r != 8u || plan->alpha != 8u ||
                plan->is_all_symbol != 0u || plan->base_field_bits != 32u || plan->symbol_bytes != 32u) { return false; }
            break;
        case LRC_VAR_ARENA_A64_TRANSPOSE:
            if (plan->k != 64u || plan->l != 8u || plan->r != 8u || plan->alpha != 8u ||
                plan->is_all_symbol != 1u || plan->base_field_bits != 32u || plan->symbol_bytes != 32u) { return false; }
            break;
        case LRC_VAR_ARENA_SCALAR_64_8_8:
            if (plan->k != 64u || plan->l != 8u || plan->r != 8u || plan->alpha != 1u ||
                plan->is_all_symbol != 0u || plan->base_field_bits != 32u || plan->symbol_bytes != 4u) { return false; }
            break;
        default:
            return false;
    }

    /* Verify exact canonical group partition & contiguous group_starts prefix sum */
    uint64_t sum_k = 0u;
    if (plan->is_all_symbol == 0u) {
        const uint32_t base_sz = plan->k / plan->l;
        const uint32_t rem_sz  = plan->k % plan->l;
        for (uint32_t g = 0u; g < plan->l; ++g) {
            const uint32_t exp_sz = base_sz + ((g < rem_sz) ? 1u : 0u);
            if (plan->group_sizes[g] != exp_sz || static_cast<uint64_t>(plan->group_starts[g]) != sum_k) {
                return false;
            }
            sum_k += static_cast<uint64_t>(exp_sz);
        }
    } else {
        /* All-symbol A32 / A64: group 0 has (9 - r) data nodes, groups 1..l-1 have 9 data nodes */
        for (uint32_t g = 0u; g < plan->l; ++g) {
            const uint32_t exp_sz = (g == 0u) ? (9u - plan->r) : 9u;
            if (plan->group_sizes[g] != exp_sz || static_cast<uint64_t>(plan->group_starts[g]) != sum_k) {
                return false;
            }
            sum_k += static_cast<uint64_t>(exp_sz);
        }
    }
    if (sum_k != static_cast<uint64_t>(plan->k)) {
        return false;
    }

    /* Verify pkt_phys_order and pkt_to_phys are exact inverse bijections on 0..alpha-1 */
    bool seen_log[kLrcMaxAlpha];
    std::memset(seen_log, 0, sizeof(seen_log));
    for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
        const uint32_t lp = plan->pkt_phys_order[ps];
        if (lp >= plan->alpha || seen_log[lp] || plan->pkt_to_phys[lp] != ps) {
            return false;
        }
        seen_log[lp] = true;
    }

    /* Validate attached Frob16OrbitTable whenever non-null (nullptr remains valid until repair) */
    if (plan->frob16_orbit_table != nullptr) {
        if (plan->variant != LRC_VAR_ARENA_FROB16_ONDEMAND &&
            plan->variant != LRC_VAR_ARENA_FROB16_ORBIT_SORTED) {
            return false;
        }
        const Frob16OrbitTable* ot = plan->frob16_orbit_table;
        if (!frob16_orbit_table_valid(ot) ||
            plan->frob16_seed != static_cast<uint32_t>(ot->seed_kind) ||
            spans_overlap(plan, sizeof(*plan), ot, sizeof(*ot)) ||
            spans_overlap(plan, sizeof(*plan), ot->storage_base, ot->storage_bytes)) {
            return false;
        }
    }
    return true;
}

bool frob16_orbit_table_valid(const Frob16OrbitTable* table) noexcept {
    if (table == nullptr || !span_valid(table, sizeof(*table)) ||
        table->magic != kFrob16OrbitMagic ||
        table->orbit_count != kFrob16OrbitCount || table->invs == nullptr ||
        table->storage_base == nullptr) {
        return false;
    }
    if (table->seed_kind != FROB16_SEED_KUMMER_VK &&
        table->seed_kind != FROB16_SEED_RATIONAL_V0 &&
        table->seed_kind != FROB16_SEED_GENUS1_ES) {
        return false;
    }
    if (table->key_mode != FROB16_KEY_5B_PACKED && table->key_mode != FROB16_KEY_8B_U64) {
        return false;
    }
    const std::size_t need_st = frob16_orbit_storage_bytes(table->key_mode);
    if (need_st == 0u || table->storage_bytes < need_st ||
        !span_valid(table->storage_base, table->storage_bytes) ||
        spans_overlap(table, sizeof(*table), table->storage_base, table->storage_bytes)) {
        return false;
    }
    const std::uintptr_t sb0 = reinterpret_cast<std::uintptr_t>(table->storage_base);
    const std::uintptr_t sb1 = sb0 + table->storage_bytes;
    const std::size_t inv_bytes = static_cast<std::size_t>(kFrob16OrbitCount) * 16u * sizeof(uint16_t);
    const std::uintptr_t iv0 = reinterpret_cast<std::uintptr_t>(table->invs);
    if ((iv0 & (alignof(uint16_t) - 1u)) != 0u ||
        !span_valid(table->invs, inv_bytes) || iv0 < sb0 || (iv0 + inv_bytes) > sb1) {
        return false;
    }
    if (table->key_mode == FROB16_KEY_5B_PACKED) {
        const std::size_t kb = static_cast<std::size_t>(kFrob16OrbitCount) * 5u;
        if (table->keys_5b == nullptr || table->keys_8b != nullptr ||
            table->logical_bytes != (kb + inv_bytes) || !span_valid(table->keys_5b, kb)) {
            return false;
        }
        const std::uintptr_t k0 = reinterpret_cast<std::uintptr_t>(table->keys_5b);
        if (k0 < sb0 || (k0 + kb) > sb1 ||
            spans_overlap(table->keys_5b, kb, table->invs, inv_bytes)) {
            return false;
        }
    } else {
        const std::size_t kb = static_cast<std::size_t>(kFrob16OrbitCount) * 8u;
        if (table->keys_8b == nullptr || table->keys_5b != nullptr ||
            table->logical_bytes != (kb + inv_bytes) || !span_valid(table->keys_8b, kb)) {
            return false;
        }
        const std::uintptr_t k0 = reinterpret_cast<std::uintptr_t>(table->keys_8b);
        if ((k0 & (alignof(uint64_t) - 1u)) != 0u ||
            k0 < sb0 || (k0 + kb) > sb1 ||
            spans_overlap(table->keys_8b, kb, table->invs, inv_bytes)) {
            return false;
        }
    }
    return true;
}

uint32_t node_group_of(const LrcPlan* plan, uint32_t ext_node) noexcept {
    if (ext_node < plan->k) {
        for (uint32_t g = 0u; g < plan->l; ++g) {
            const uint32_t s = plan->group_starts[g];
            if (ext_node >= s && ext_node < s + plan->group_sizes[g]) {
                return g;
            }
        }
        return plan->l;
    }
    if (ext_node < plan->k + plan->l) {
        return ext_node - plan->k;
    }
    /* Global parity node: belongs to group 0 in all-symbol A32/A64, else standalone (l). */
    return (plan->is_all_symbol != 0u) ? 0u : plan->l;
}

uint32_t node_local_slot_of(const LrcPlan* plan, uint32_t ext_node) noexcept {
    /*
     * Group-local slot convention:
     *   - slot 0: local XOR parity L_g
     *   - separated codes: slots 1..k_g = data nodes in group g
     *   - all-symbol A32/A64:
     *       * group 0: slots 1..r = reserved global parities P_0..P_{r-1},
     *                  slots r+1..r+k_0 = group-0 data nodes
     *       * group g > 0: slots 1..k_g = data nodes in group g
     */
    if (ext_node >= plan->k && ext_node < plan->k + plan->l) {
        return 0u;
    }
    if (ext_node >= plan->k + plan->l) {
        const uint32_t j = ext_node - (plan->k + plan->l);
        return (plan->is_all_symbol != 0u) ? (1u + j) : j;
    }
    const uint32_t g = node_group_of(plan, ext_node);
    const uint32_t off = ext_node - plan->group_starts[g];
    if (plan->is_all_symbol != 0u && g == 0u) {
        return 1u + plan->r + off;
    }
    return 1u + off;
}

uint32_t group_slot_to_ext(const LrcPlan* plan, uint32_t g, uint32_t slot) noexcept {
    if (slot == 0u) {
        return plan->k + g;
    }
    if (plan->is_all_symbol != 0u && g == 0u) {
        if (slot <= plan->r) {
            return plan->k + plan->l + (slot - 1u);
        }
        return plan->group_starts[0] + (slot - 1u - plan->r);
    }
    return plan->group_starts[g] + (slot - 1u);
}

uint32_t count_phys_runs(const LrcPlan* plan, const uint8_t* node_phys_mask) noexcept {
    uint32_t runs = 0u;
    bool in_run = false;
    for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
        if (node_phys_mask[ps] != 0u) {
            if (!in_run) {
                ++runs;
                in_run = true;
            }
        } else {
            in_run = false;
        }
    }
    return runs;
}

} // namespace lrc
} // namespace lynx_internal
