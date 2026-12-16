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

void gf256_mul_d1_lvl1(const uint32_t a[2], uint32_t out[2]) noexcept {
    /* Multiply by d_1 = (0, d) where d = 0x20000000, d^2 = 0x742692B4 in GF(2^32). */
    out[0] = gf32_mul_s(0x742692B4u, a[1]);
    out[1] = gf32_mul_s(0x20000000u, a[0] ^ a[1]);
}

void gf256_mul_d2_lvl2(const uint32_t a[4], uint32_t out[4]) noexcept {
    /* Multiply by d_2 = (0, 0, 0, d): d = 0x20000000, d^2 = 0x742692B4, d^3 = 0x26D7B463. */
    const uint32_t a23 = a[2] ^ a[3];
    out[0] = gf32_mul_s(0x26D7B463u, a23);
    out[1] = gf32_mul_s(0x742692B4u, a23) ^ gf32_mul_s(0x26D7B463u, a[3]);
    out[2] = gf32_mul_s(0x742692B4u, a[1] ^ a[3]);
    out[3] = gf32_mul_s(0x20000000u, a[0] ^ a[1] ^ a23);
}

void gf256_mul_u0_pair(const uint32_t a[2], uint32_t out[2]) noexcept {
    /* Multiply by u_0 (u_0^2 + u_0 = 0x20000000). */
    out[0] = gf32_mul_s(0x20000000u, a[1]);
    out[1] = a[0] ^ a[1];
}

void gf256_mul_u1_quad(const uint32_t a[4], uint32_t out[4]) noexcept {
    /* Multiply by u_1 (u_1^2 + u_1 = d_1). */
    gf256_mul_d1_lvl1(a + 2, out);
    out[2] = a[0] ^ a[2];
    out[3] = a[1] ^ a[3];
}

void gf256_mul_lvl2(const uint32_t a[4], const uint32_t b[4], uint32_t out[4]) noexcept {
    /* Level 2 over Level 1: u_1^2 + u_1 = d_1 = (0, 0x20000000) */
    uint32_t p0[2], p1[2], s_a[2], s_b[2], pm[2], dp1[2];
    gf256_mul_lvl1(a, b, p0);
    gf256_mul_lvl1(a + 2, b + 2, p1);
    s_a[0] = a[0] ^ a[2]; s_a[1] = a[1] ^ a[3];
    s_b[0] = b[0] ^ b[2]; s_b[1] = b[1] ^ b[3];
    gf256_mul_lvl1(s_a, s_b, pm);
    gf256_mul_d1_lvl1(p1, dp1);
    out[0] = p0[0] ^ dp1[0];
    out[1] = p0[1] ^ dp1[1];
    out[2] = pm[0] ^ p0[0];
    out[3] = pm[1] ^ p0[1];
}

void gf256_inv_lvl2(const uint32_t a[4], uint32_t out[4]) noexcept {
    uint32_t clo[2] = {a[0] ^ a[2], a[1] ^ a[3]};
    uint32_t chi[2] = {a[2], a[3]};
    uint32_t t0[2], sq[2], t1[2], norm[2], ni[2];
    gf256_mul_lvl1(a, clo, t0);
    gf256_mul_lvl1(chi, chi, sq);
    gf256_mul_d1_lvl1(sq, t1);
    norm[0] = t0[0] ^ t1[0];
    norm[1] = t0[1] ^ t1[1];
    gf256_inv_lvl1(norm, ni);
    gf256_mul_lvl1(clo, ni, out);
    gf256_mul_lvl1(chi, ni, out + 2);
}

void moore_mul_v_blocks(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    std::size_t        plane_b,
    std::size_t        num_blocks,
    bool               accumulate) noexcept {
    const std::size_t blk_b = 2u * plane_b;
    if (accumulate) {
        for (std::size_t b = 0u; b < num_blocks; ++b) {
            const uint8_t* const s_lo = src + b * blk_b;
            const uint8_t* const s_hi = s_lo + plane_b;
            uint8_t* const d_lo       = dst + b * blk_b;
            uint8_t* const d_hi       = d_lo + plane_b;
            kt.gf16_muladd(d_lo, s_hi, 0x2000u, plane_b);
            const uint8_t* s2[2] = {s_lo, s_hi};
            kt.xor_multi_region(d_hi, s2, 2u, plane_b, true);
        }
    } else {
        for (std::size_t b = 0u; b < num_blocks; ++b) {
            const uint8_t* const s_lo = src + b * blk_b;
            const uint8_t* const s_hi = s_lo + plane_b;
            uint8_t* const d_lo       = dst + b * blk_b;
            uint8_t* const d_hi       = d_lo + plane_b;
            kt.gf16_mul(d_lo, s_hi, 0x2000u, plane_b);
            kt.xor_diff(s_lo, s_hi, d_hi, plane_b);
        }
    }
}

void moore_mul_v_split(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    std::size_t        bytes,
    bool               is_gf256_layout,
    bool               accumulate) noexcept {
    const bool use_split = (is_gf256_layout && kt.isa != LYNX_ISA_SCALAR) ||
                           (kt.isa == LYNX_ISA_AVX512_GFNI);
    static const uint32_t kCv = 0x00010000u;
    const std::size_t full_b = bytes & ~std::size_t(4095u);
    if (full_b > 0u) {
        const std::size_t plane_b = is_gf256_layout ? 256u : 2048u;
        const std::size_t n_blk   = full_b / (2u * plane_b);
        if (use_split) {
            const uint8_t* s1[1] = {src};
            uint8_t* d1[1]       = {dst};
            kt.gf32_split_matvec(&kCv, 1u, 1u, s1, d1, plane_b, n_blk, accumulate);
        } else {
            moore_mul_v_blocks(kt, dst, src, plane_b, n_blk, accumulate);
        }
    }
    const std::size_t rem = bytes - full_b;
    if (rem > 0u) {
        const std::size_t plane_b = is_gf256_layout ? (rem / 16u) : (rem / 2u);
        const std::size_t n_blk   = is_gf256_layout ? 8u : 1u;
        if (use_split && plane_b >= 128u) {
            const uint8_t* s1[1] = {src + full_b};
            uint8_t* d1[1]       = {dst + full_b};
            kt.gf32_split_matvec(&kCv, 1u, 1u, s1, d1, plane_b, n_blk, accumulate);
        } else {
            moore_mul_v_blocks(kt, dst + full_b, src + full_b, plane_b, n_blk, accumulate);
        }
    }
}

bool eval_pair_0x12_slot(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     p0,
    const uint8_t*     p1,
    std::size_t        bytes) noexcept {
    bool written = false;
    if (p0 != nullptr) {
        std::memcpy(dst, p0, bytes);
        written = true;
    }
    if (p1 != nullptr) {
        if (!written) {
            kt.gf8_mul(dst, p1, 0x12u, bytes);
            written = true;
        } else {
            kt.gf8_muladd(dst, p1, 0x12u, bytes);
        }
    }
    return written;
}

void fast_gf32_tr_rawb_fallback(
    const KernelTable&   kt,
    bool                 is_a64,
    bool                 is_gf256_layout,
    const uint8_t* const slot_ptrs[9],
    uint8_t*             out,
    uint8_t*             tmp3[3],
    std::size_t          bytes) noexcept {
    bool has0 = eval_pair_0x12_slot(kt, out,     slot_ptrs[0], slot_ptrs[1], bytes);
    const bool has1 = eval_pair_0x12_slot(kt, tmp3[0], slot_ptrs[2], slot_ptrs[3], bytes);
    bool has2 = eval_pair_0x12_slot(kt, tmp3[1], slot_ptrs[4], slot_ptrs[5], bytes);
    const bool has3 = eval_pair_0x12_slot(kt, tmp3[2], slot_ptrs[6], slot_ptrs[7], bytes);

    if (has1) {
        if (!has0) {
            kt.gf16_mul(out, tmp3[0], 0x0100u, bytes);
            has0 = true;
        } else {
            kt.gf16_muladd(out, tmp3[0], 0x0100u, bytes);
        }
    }
    if (has3) {
        if (!has2) {
            kt.gf16_mul(tmp3[1], tmp3[2], 0x0100u, bytes);
            has2 = true;
        } else {
            kt.gf16_muladd(tmp3[1], tmp3[2], 0x0100u, bytes);
        }
    }
    if (!has0 && !has2) {
        std::memset(out, 0, bytes);
    } else if (has2) {
        moore_mul_v_split(kt, out, tmp3[1], bytes, is_gf256_layout, has0);
    }
    const uint8_t* const p8 = is_a64 ? slot_ptrs[8] : nullptr;
    if (p8 != nullptr) {
        /* 0x13131313 * p8 = (v + 1) * (0x1313 * p8) — factored ONCE instead of 4x! */
        kt.gf16_mul(tmp3[0], p8, 0x1313u, bytes);
        moore_mul_vg16_add_split(kt, out, tmp3[0], 1u, bytes, is_gf256_layout);
    }
}

/* Compile-time Moore-Butterfly constant tables (0 .init_array, 0 runtime setup cost!). */
static const uint8_t kMoore64AgD64[8][8] = {
    {0x01u, 0x98u, 0x4Eu, 0x0Au, 0x99u, 0xD6u, 0x44u, 0x93u},
    {0x01u, 0x4Eu, 0x99u, 0x44u, 0x4Fu, 0xD7u, 0xDDu, 0x0Bu},
    {0x01u, 0x0Au, 0x44u, 0x92u, 0xDDu, 0x01u, 0x0Au, 0x44u},
    {0x01u, 0x99u, 0x4Fu, 0xDDu, 0x98u, 0xD6u, 0x92u, 0x45u},
    {0x01u, 0xD6u, 0xD7u, 0x01u, 0xD6u, 0xD7u, 0x01u, 0xD6u},
    {0x01u, 0x44u, 0xDDu, 0x0Au, 0x92u, 0x01u, 0x44u, 0xDDu},
    {0x01u, 0x93u, 0x0Bu, 0x44u, 0x45u, 0xD6u, 0xDDu, 0x99u},
    {0x01u, 0x4Fu, 0x98u, 0x92u, 0x4Eu, 0xD7u, 0x0Au, 0xDCu}
};

static const uint8_t kMoore64AgA64[8][8] = {
    {0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u, 0x01u},
    {0x01u, 0x98u, 0x4Eu, 0x0Au, 0x99u, 0xD6u, 0x44u, 0x93u},
    {0x01u, 0x4Eu, 0x99u, 0x44u, 0x4Fu, 0xD7u, 0xDDu, 0x0Bu},
    {0x01u, 0x0Au, 0x44u, 0x92u, 0xDDu, 0x01u, 0x0Au, 0x44u},
    {0x01u, 0x99u, 0x4Fu, 0xDDu, 0x98u, 0xD6u, 0x92u, 0x45u},
    {0x01u, 0xD6u, 0xD7u, 0x01u, 0xD6u, 0xD7u, 0x01u, 0xD6u},
    {0x01u, 0x44u, 0xDDu, 0x0Au, 0x92u, 0x01u, 0x44u, 0xDDu},
    {0x01u, 0x93u, 0x0Bu, 0x44u, 0x45u, 0xD6u, 0xDDu, 0x99u}
};

static const uint8_t kMoore32GmatD32[4][9] = {
    {0x01u, 0x12u, 0x00u, 0x00u, 0x13u, 0x59u, 0x8Au, 0xF2u, 0x00u},
    {0x00u, 0x00u, 0x01u, 0x12u, 0x59u, 0x5Cu, 0x56u, 0x13u, 0x00u},
    {0x01u, 0x13u, 0x00u, 0x00u, 0x12u, 0xC1u, 0x8Bu, 0xB6u, 0x00u},
    {0x00u, 0x00u, 0x01u, 0x13u, 0xC1u, 0x5Du, 0x57u, 0x12u, 0x00u}
};

static const uint8_t kMoore32AgD32[4][4] = {
    {0x01u, 0x98u, 0x4Eu, 0x0Au},
    {0x01u, 0x4Eu, 0x99u, 0x44u},
    {0x01u, 0x0Au, 0x44u, 0x92u},
    {0x01u, 0x99u, 0x4Fu, 0xDDu}
};

static const uint8_t kMoore32GmatA32[4][9] = {
    {0x01u, 0x12u, 0x00u, 0x00u, 0x13u, 0x56u, 0x43u, 0x3Bu, 0xB0u},
    {0x00u, 0x00u, 0x01u, 0x12u, 0xD0u, 0xC5u, 0xBDu, 0x13u, 0x18u},
    {0x01u, 0x13u, 0x00u, 0x00u, 0x12u, 0x57u, 0x94u, 0xA9u, 0x23u},
    {0x00u, 0x00u, 0x01u, 0x13u, 0x07u, 0xC4u, 0xF9u, 0x12u, 0x19u}
};

static const uint8_t kMoore32AgA32[4][4] = {
    {0x01u, 0x01u, 0x01u, 0x01u},
    {0x01u, 0x98u, 0x4Eu, 0x0Au},
    {0x01u, 0x4Eu, 0x99u, 0x44u},
    {0x01u, 0x0Au, 0x44u, 0x92u}
};

void gf8_acc_scaled(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    uint8_t            c,
    std::size_t        bytes,
    bool               accumulate) noexcept {
    if (c == 0u) {
        if (!accumulate) {
            std::memset(dst, 0, bytes);
        }
        return;
    }
    if (c == 1u) {
        if (!accumulate) {
            std::memcpy(dst, src, bytes);
        } else {
            kt.xor_acc(dst, src, bytes);
        }
        return;
    }
    if (!accumulate) {
        kt.gf8_mul(dst, src, c, bytes);
    } else {
        kt.gf8_muladd(dst, src, c, bytes);
    }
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

namespace {

struct Frob16NibbleLut {
    alignas(64) uint16_t tab[16][4][16]; /* 16 shifts * 4 nibbles * 16 * 2 B == 2,048 B (2 KiB) */
};

consteval uint8_t ce_gf8_mul_11d(uint8_t a, uint8_t b) noexcept {
    uint8_t r = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        if ((b & 1u) != 0u) {
            r = static_cast<uint8_t>(r ^ a);
        }
        const uint8_t hi = static_cast<uint8_t>(a & 0x80u);
        a = static_cast<uint8_t>(a << 1u);
        if (hi != 0u) {
            a = static_cast<uint8_t>(a ^ 0x1Du);
        }
        b = static_cast<uint8_t>(b >> 1u);
    }
    return r;
}

consteval uint16_t ce_gf16_sq(uint16_t a) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((a >> 8u) & 0xFFu);
    const uint8_t p0 = ce_gf8_mul_11d(a0, a0);
    const uint8_t p1 = ce_gf8_mul_11d(a1, a1);
    const uint8_t lo = static_cast<uint8_t>(p0 ^ ce_gf8_mul_11d(0x20u, p1));
    const uint8_t hi = p1; /* In char 2 with u^2 + u = 0x20: (a0 + a1*u)^2 = (a0^2 + 0x20*a1^2) + a1^2*u */
    return static_cast<uint16_t>(static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8u));
}

consteval Frob16NibbleLut build_frob16_nibble_lut() noexcept {
    Frob16NibbleLut out{};
    for (uint32_t k = 0u; k < 4u; ++k) {
        for (uint32_t nib = 0u; nib < 16u; ++nib) {
            uint16_t cur = static_cast<uint16_t>(nib << (4u * k));
            for (uint32_t s = 0u; s < 16u; ++s) {
                out.tab[s][k][nib] = cur;
                cur = ce_gf16_sq(cur);
            }
        }
    }
    return out;
}

constinit const Frob16NibbleLut kFrob16NibbleLut = build_frob16_nibble_lut();

} // namespace

uint16_t gf16_frob_s(uint16_t a, uint32_t j) noexcept {
    const uint32_t s = j & 15u;
    return static_cast<uint16_t>(
        kFrob16NibbleLut.tab[s][0][a & 0x0Fu] ^
        kFrob16NibbleLut.tab[s][1][(a >> 4u) & 0x0Fu] ^
        kFrob16NibbleLut.tab[s][2][(a >> 8u) & 0x0Fu] ^
        kFrob16NibbleLut.tab[s][3][(a >> 12u) & 0x0Fu]);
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
    /* Fast paths for base-field GF(2^16) scalars (limb[1..3] == 0). */
    if ((a.limb[1] | a.limb[2] | a.limb[3]) == 0u) {
        return gf64_scale_b(a.limb[0], b);
    }
    if ((b.limb[1] | b.limb[2] | b.limb[3]) == 0u) {
        return gf64_scale_b(b.limb[0], a);
    }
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
    /* Fast paths for base-field GF(2^32) scalars & zero upper half (huge win in transpose solvers!). */
    const uint32_t a_hi = a.limb[4] | a.limb[5] | a.limb[6] | a.limb[7];
    const uint32_t b_hi = b.limb[4] | b.limb[5] | b.limb[6] | b.limb[7];
    if ((a.limb[1] | a.limb[2] | a.limb[3] | a_hi) == 0u) {
        return gf256_scale_b(a.limb[0], b);
    }
    if ((b.limb[1] | b.limb[2] | b.limb[3] | b_hi) == 0u) {
        return gf256_scale_b(b.limb[0], a);
    }
    if (a_hi == 0u && b_hi == 0u) {
        Gf256Elem out{};
        gf256_mul_lvl2(a.limb, b.limb, out.limb);
        return out;
    }
    if (a_hi == 0u) {
        Gf256Elem out{};
        gf256_mul_lvl2(a.limb, b.limb, out.limb);
        gf256_mul_lvl2(a.limb, b.limb + 4, out.limb + 4);
        return out;
    }
    if (b_hi == 0u) {
        Gf256Elem out{};
        gf256_mul_lvl2(a.limb, b.limb, out.limb);
        gf256_mul_lvl2(a.limb + 4, b.limb, out.limb + 4);
        return out;
    }
    /* Level 3 over Level 2: d_2 = (0, 0, 0, 0x20000000) */
    uint32_t p0[4], p1[4], sa[4], sb[4], pm[4], dp1[4];
    gf256_mul_lvl2(a.limb, b.limb, p0);
    gf256_mul_lvl2(a.limb + 4, b.limb + 4, p1);
    for (std::size_t i = 0u; i < 4u; ++i) {
        sa[i] = a.limb[i] ^ a.limb[i + 4u];
        sb[i] = b.limb[i] ^ b.limb[i + 4u];
    }
    gf256_mul_lvl2(sa, sb, pm);
    gf256_mul_d2_lvl2(p1, dp1);
    Gf256Elem out{};
    for (std::size_t i = 0u; i < 4u; ++i) {
        out.limb[i]      = p0[i] ^ dp1[i];
        out.limb[i + 4u] = pm[i] ^ p0[i];
    }
    return out;
}

Gf256Elem gf256_inv(const Gf256Elem& a) noexcept {
    uint32_t clo[4], chi[4], t0[4], sq[4], t1[4], norm[4], ni[4];
    for (std::size_t i = 0u; i < 4u; ++i) {
        clo[i] = a.limb[i] ^ a.limb[i + 4u];
        chi[i] = a.limb[i + 4u];
    }
    gf256_mul_lvl2(a.limb, clo, t0);
    gf256_mul_lvl2(chi, chi, sq);
    gf256_mul_d2_lvl2(sq, t1);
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
            if (mat[col * n + j] != 0u) {
                mat[col * n + j] = gf16_mul_s(mat[col * n + j], iv);
            }
            if (inv_out[col * n + j] != 0u) {
                inv_out[col * n + j] = gf16_mul_s(inv_out[col * n + j], iv);
            }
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
                if (mat[col * n + j] != 0u) {
                    mat[r * n + j] ^= gf16_mul_s(f, mat[col * n + j]);
                }
                if (inv_out[col * n + j] != 0u) {
                    inv_out[r * n + j] ^= gf16_mul_s(f, inv_out[col * n + j]);
                }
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
            if (mat[col * n + j] != 0u) {
                mat[col * n + j] = gf32_mul_s(mat[col * n + j], iv);
            }
            if (inv_out[col * n + j] != 0u) {
                inv_out[col * n + j] = gf32_mul_s(inv_out[col * n + j], iv);
            }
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
                if (mat[col * n + j] != 0u) {
                    mat[r * n + j] ^= gf32_mul_s(f, mat[col * n + j]);
                }
                if (inv_out[col * n + j] != 0u) {
                    inv_out[r * n + j] ^= gf32_mul_s(f, inv_out[col * n + j]);
                }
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
     * Fast unit-vector peeling + sparse RREF over GF(2^16):
     *   Pass 1: Detect systematic unit-vector helper rows (exactly 1 non-zero
     *           entry at column c). Record unit_helper[c] / unit_scale[c] in O(1)
     *           so non-unit parity rows only invert a tiny 4x4..16x16 core instead
     *           of a dense 64x64 system (~200x faster on AS_PACK4!).
     *   Pass 2: Peel unit columns out of remaining non-unit helper rows and RREF
     *           ONLY the non-unit basis with strict zero-skipping.
     *   Pass 3: Peel unit columns out of targets, then reduce against the small
     *           non-unit basis.
     */
    uint8_t  is_unit_helper[64];
    uint8_t  has_unit_col[64];
    uint8_t  unit_helper_for_col[64];
    uint16_t unit_scale_for_col[64];
    std::memset(is_unit_helper, 0, num_helpers);
    std::memset(has_unit_col, 0, cols);

    for (std::size_t h = 0u; h < num_helpers; ++h) {
        const uint16_t* const br = b_rows + h * cols;
        std::size_t nz_col = cols;
        std::size_t nz_cnt = 0u;
        for (std::size_t c = 0u; c < cols; ++c) {
            if (br[c] != 0u) {
                nz_col = c;
                ++nz_cnt;
                if (nz_cnt > 1u) {
                    break;
                }
            }
        }
        if (nz_cnt == 1u && has_unit_col[nz_col] == 0u) {
            const uint16_t v = br[nz_col];
            is_unit_helper[h]           = 1u;
            has_unit_col[nz_col]        = 1u;
            unit_helper_for_col[nz_col] = static_cast<uint8_t>(h);
            unit_scale_for_col[nz_col]  = (v == 1u) ? 1u : gf16_inv_s(v);
        }
    }

    /* Non-unit columns compacted to avoid scanning peeled systematic columns in RREF. */
    uint8_t active_cols[64];
    std::size_t n_act = 0u;
    for (std::size_t c = 0u; c < cols; ++c) {
        if (has_unit_col[c] == 0u) {
            active_cols[n_act++] = static_cast<uint8_t>(c);
        }
    }

    uint16_t basis[64][64];
    uint16_t comb[64][64];
    std::size_t piv_idx[64]; /* index inside active_cols[0..n_act-1] */
    std::size_t rank = 0u;

    for (std::size_t h = 0u; h < num_helpers; ++h) {
        if (is_unit_helper[h] != 0u) {
            continue;
        }
        const uint16_t* const br = b_rows + h * cols;
        uint16_t row[64];
        uint16_t w[64];
        std::memset(w, 0, num_helpers * sizeof(uint16_t));
        w[h] = 1u;

        /* Peel unit columns directly into w[]; copy remaining active columns into compact row[0..n_act-1]. */
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint16_t v = br[c];
            if (v != 0u && has_unit_col[c] != 0u) {
                const uint16_t sc = unit_scale_for_col[c];
                const uint16_t contrib = (sc == 1u) ? v : gf16_mul_s(v, sc);
                w[unit_helper_for_col[c]] = static_cast<uint16_t>(w[unit_helper_for_col[c]] ^ contrib);
            }
        }
        for (std::size_t a = 0u; a < n_act; ++a) {
            row[a] = br[active_cols[a]];
        }

        for (std::size_t r = 0u; r < rank; ++r) {
            const uint16_t f = row[piv_idx[r]];
            if (f == 0u) {
                continue;
            }
            for (std::size_t a = 0u; a < n_act; ++a) {
                const uint16_t bv = basis[r][a];
                if (bv != 0u) {
                    row[a] = static_cast<uint16_t>(row[a] ^ gf16_mul_s(f, bv));
                }
            }
            for (std::size_t k = 0u; k < num_helpers; ++k) {
                const uint16_t cv = comb[r][k];
                if (cv != 0u) {
                    w[k] = static_cast<uint16_t>(w[k] ^ gf16_mul_s(f, cv));
                }
            }
        }

        std::size_t pa = 0u;
        while (pa < n_act && row[pa] == 0u) {
            ++pa;
        }
        if (pa == n_act) {
            continue;
        }
        const uint16_t pv = row[pa];
        if (pv != 1u) {
            const uint16_t iv = gf16_inv_s(pv);
            for (std::size_t a = 0u; a < n_act; ++a) {
                if (row[a] != 0u) {
                    row[a] = gf16_mul_s(row[a], iv);
                }
            }
            for (std::size_t k = 0u; k < num_helpers; ++k) {
                if (w[k] != 0u) {
                    w[k] = gf16_mul_s(w[k], iv);
                }
            }
        }
        /* Back-eliminate existing non-unit basis rows at column pa. */
        for (std::size_t r = 0u; r < rank; ++r) {
            const uint16_t f = basis[r][pa];
            if (f == 0u) {
                continue;
            }
            for (std::size_t a = 0u; a < n_act; ++a) {
                const uint16_t rv = row[a];
                if (rv != 0u) {
                    basis[r][a] = static_cast<uint16_t>(basis[r][a] ^ gf16_mul_s(f, rv));
                }
            }
            for (std::size_t k = 0u; k < num_helpers; ++k) {
                const uint16_t wk = w[k];
                if (wk != 0u) {
                    comb[r][k] = static_cast<uint16_t>(comb[r][k] ^ gf16_mul_s(f, wk));
                }
            }
        }
        for (std::size_t a = 0u; a < n_act; ++a) {
            basis[rank][a] = row[a];
        }
        for (std::size_t k = 0u; k < num_helpers; ++k) {
            comb[rank][k] = w[k];
        }
        piv_idx[rank] = pa;
        ++rank;
    }

    for (std::size_t ti = 0u; ti < num_targets; ++ti) {
        const uint16_t* const tr = t_rows + ti * cols;
        uint16_t rem[64];
        uint16_t coef[64];
        std::memset(coef, 0, num_helpers * sizeof(uint16_t));

        for (std::size_t c = 0u; c < cols; ++c) {
            const uint16_t v = tr[c];
            if (v != 0u && has_unit_col[c] != 0u) {
                const uint16_t sc = unit_scale_for_col[c];
                const uint16_t contrib = (sc == 1u) ? v : gf16_mul_s(v, sc);
                coef[unit_helper_for_col[c]] = static_cast<uint16_t>(coef[unit_helper_for_col[c]] ^ contrib);
            }
        }
        for (std::size_t a = 0u; a < n_act; ++a) {
            rem[a] = tr[active_cols[a]];
        }
        for (std::size_t r = 0u; r < rank; ++r) {
            const uint16_t f = rem[piv_idx[r]];
            if (f == 0u) {
                continue;
            }
            for (std::size_t a = 0u; a < n_act; ++a) {
                const uint16_t bv = basis[r][a];
                if (bv != 0u) {
                    rem[a] = static_cast<uint16_t>(rem[a] ^ gf16_mul_s(f, bv));
                }
            }
            for (std::size_t k = 0u; k < num_helpers; ++k) {
                const uint16_t cv = comb[r][k];
                if (cv != 0u) {
                    coef[k] = static_cast<uint16_t>(coef[k] ^ gf16_mul_s(f, cv));
                }
            }
        }
        for (std::size_t a = 0u; a < n_act; ++a) {
            if (rem[a] != 0u) {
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

namespace {

LYNX_NOINLINE void bulk_gf32_matvec_large_tail(
    const KernelTable&    kt,
    const uint32_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           full_b,
    std::size_t           rem,
    bool                  accumulate) noexcept {
    const uint8_t* in_tail[64];
    uint8_t*       out_tail[8];
    for (std::size_t r0 = 0u; r0 < rows; r0 += 8u) {
        const std::size_t rb = (rows - r0 < 8u) ? (rows - r0) : 8u;
        for (std::size_t r = 0u; r < rb; ++r) {
            out_tail[r] = outputs[r0 + r] + full_b;
        }
        for (std::size_t c0 = 0u; c0 < cols; c0 += 64u) {
            const std::size_t cb = (cols - c0 < 64u) ? (cols - c0) : 64u;
            uint32_t sub_m[8 * 64];
            for (std::size_t r = 0u; r < rb; ++r) {
                std::memcpy(&sub_m[r * cb], &matrix[(r0 + r) * cols + c0], cb * sizeof(uint32_t));
            }
            for (std::size_t c = 0u; c < cb; ++c) {
                in_tail[c] = (inputs[c0 + c] != nullptr) ? (inputs[c0 + c] + full_b) : nullptr;
            }
            kt.gf32_split_matvec(sub_m, rb, cb, in_tail, out_tail, rem / 2u, 1u, accumulate || (c0 > 0u));
        }
    }
}

} // namespace

LYNX_NOINLINE void bulk_gf32_matvec_le80(
    const KernelTable&    kt,
    const uint32_t*       matrix,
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
    const std::size_t full_b = bytes & ~std::size_t(4095u);
    if (full_b > 0u) {
        kt.gf32_split_matvec(matrix, rows, cols, inputs, outputs, 2048u, full_b / 4096u, accumulate);
    }
    const std::size_t rem = bytes - full_b;
    if (rem > 0u) {
        const uint8_t* in_tail[80];
        uint8_t*       out_tail[16];
        for (std::size_t c = 0u; c < cols; ++c) {
            in_tail[c] = (inputs[c] != nullptr) ? (inputs[c] + full_b) : nullptr;
        }
        for (std::size_t r = 0u; r < rows; ++r) {
            out_tail[r] = outputs[r] + full_b;
        }
        kt.gf32_split_matvec(matrix, rows, cols, in_tail, out_tail, rem / 2u, 1u, accumulate);
    }
}

void bulk_gf32_matvec(
    const KernelTable&    kt,
    const uint32_t*       matrix,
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
    if (cols <= 80u && rows <= 16u) {
        bulk_gf32_matvec_le80(kt, matrix, rows, cols, inputs, outputs, bytes, accumulate);
        return;
    }
    const std::size_t full_b = bytes & ~std::size_t(4095u);
    if (full_b > 0u) {
        kt.gf32_split_matvec(matrix, rows, cols, inputs, outputs, 2048u, full_b / 4096u, accumulate);
    }
    const std::size_t rem = bytes - full_b;
    if (rem > 0u) {
        bulk_gf32_matvec_large_tail(kt, matrix, rows, cols, inputs, outputs, full_b, rem, accumulate);
    }
}

void bulk_gf32_mul(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    uint32_t           coeff,
    std::size_t        bytes,
    uint8_t*           tmp_plane) noexcept {
    (void)tmp_plane;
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
    if (coeff < 256u) {
        kt.gf8_mul(dst, src, static_cast<uint8_t>(coeff), bytes);
        return;
    }
    if (coeff < 65536u) {
        kt.gf16_mul(dst, src, static_cast<uint16_t>(coeff), bytes);
        return;
    }
    const uint8_t* in1[1] = {src};
    uint8_t* out1[1]      = {dst};
    bulk_gf32_matvec(kt, &coeff, 1u, 1u, in1, out1, bytes, false);
}

void bulk_gf32_muladd(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    uint32_t           coeff,
    std::size_t        bytes,
    uint8_t*           tmp_a,
    uint8_t*           tmp_b) noexcept {
    (void)tmp_a;
    (void)tmp_b;
    if (bytes == 0u || coeff == 0u) {
        return;
    }
    if (coeff == 1u) {
        kt.xor_acc(dst, src, bytes);
        return;
    }
    if (coeff < 256u) {
        kt.gf8_muladd(dst, src, static_cast<uint8_t>(coeff), bytes);
        return;
    }
    if (coeff < 65536u) {
        kt.gf16_muladd(dst, src, static_cast<uint16_t>(coeff), bytes);
        return;
    }
    const uint8_t* in1[1] = {src};
    uint8_t* out1[1]      = {dst};
    bulk_gf32_matvec(kt, &coeff, 1u, 1u, in1, out1, bytes, true);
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
        const uint8_t* a2            = s + 2u * limb_bytes;
        const uint8_t* a3            = s + 3u * limb_bytes;

        kt.gf16_muladd(d, a3, c_2000s, limb_bytes);
        kt.xor_diff(a2, a3, tmp_limb, limb_bytes);
        kt.gf16_muladd(d + limb_bytes, tmp_limb, c_2000, limb_bytes);

        /* High two limbs [d2 | d3] = scale * ([a0 | a1] ^ [a2 | a3]) in one fused pass! */
        if (scale_gf16 == 1u) {
            const uint8_t* srcs2[2] = {s, a2};
            kt.xor_multi_region(d + 2u * limb_bytes, srcs2, 2u, 2u * limb_bytes, true);
        } else {
            kt.xor_diff(s, a2, tmp_limb, 2u * limb_bytes);
            kt.gf16_muladd(d + 2u * limb_bytes, tmp_limb, scale_gf16, 2u * limb_bytes);
        }
        off += tile_b;
    }
}

void gf64_elem_to_mat16(const Gf64Elem& coeff, uint16_t out_mat16[16]) noexcept {
    /* Exact 6-mul Artin-Schreier tower basis expansion: cols = {c, c*u0, c*u1, c*u0*u1}. */
    static constexpr uint16_t kD1Sq = 0x7426u; /* gf16_mul_s(0x2000u, 0x2000u) */
    uint16_t cols[4][4];
    for (std::size_t r = 0u; r < 4u; ++r) {
        cols[0][r] = coeff.limb[r];
    }
    /* col 1 = col 0 * u0 */
    cols[1][0] = gf16_mul_s(0x2000u, cols[0][1]);
    cols[1][1] = static_cast<uint16_t>(cols[0][0] ^ cols[0][1]);
    cols[1][2] = gf16_mul_s(0x2000u, cols[0][3]);
    cols[1][3] = static_cast<uint16_t>(cols[0][2] ^ cols[0][3]);
    /* col 2 = col 0 * u1 */
    cols[2][0] = gf16_mul_s(kD1Sq, cols[0][3]);
    cols[2][1] = gf16_mul_s(0x2000u, static_cast<uint16_t>(cols[0][2] ^ cols[0][3]));
    cols[2][2] = static_cast<uint16_t>(cols[0][0] ^ cols[0][2]);
    cols[2][3] = static_cast<uint16_t>(cols[0][1] ^ cols[0][3]);
    /* col 3 = col 2 * u0 */
    cols[3][0] = gf16_mul_s(0x2000u, cols[2][1]);
    cols[3][1] = static_cast<uint16_t>(cols[2][0] ^ cols[2][1]);
    cols[3][2] = gf16_mul_s(0x2000u, cols[2][3]);
    cols[3][3] = static_cast<uint16_t>(cols[2][2] ^ cols[2][3]);

    for (std::size_t row = 0u; row < 4u; ++row) {
        for (std::size_t col = 0u; col < 4u; ++col) {
            out_mat16[row * 4u + col] = cols[col][row];
        }
    }
}

void bulk_gf64_mul_mat16(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    const uint16_t     mat16[16],
    std::size_t        bytes,
    bool               accumulate) noexcept {
    if (bytes == 0u) {
        return;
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
        kt.gf16_matvec(mat16, 4u, 4u, in_ptrs, out_ptrs, limb_bytes, accumulate);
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
    uint16_t mat[16];
    gf64_elem_to_mat16(coeff, mat);
    bulk_gf64_mul_mat16(kt, dst, src, mat, bytes, accumulate);
}

void bulk_gf64_matvec_elems(
    const KernelTable&    kt,
    const Gf64Elem*       elems,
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
    /* Tile in <= 8 rows x <= 8 cols blocks -> <= 32x32 GF16 block matrix (2 KiB stack!). */
    for (std::size_t r0 = 0u; r0 < rows; r0 += 8u) {
        const std::size_t rb = (rows - r0 < 8u) ? (rows - r0) : 8u;
        for (std::size_t c0 = 0u; c0 < cols; c0 += 8u) {
            const std::size_t cb = (cols - c0 < 8u) ? (cols - c0) : 8u;
            uint16_t blk_mat[32 * 32];
            const std::size_t m_rows = 4u * rb;
            const std::size_t m_cols = 4u * cb;
            for (std::size_t r = 0u; r < rb; ++r) {
                for (std::size_t c = 0u; c < cb; ++c) {
                    uint16_t m16[16];
                    const Gf64Elem& el = elems[(r0 + r) * cols + (c0 + c)];
                    if (inputs[c0 + c] == nullptr || gf64_is_zero(el)) {
                        std::memset(m16, 0, sizeof(m16));
                    } else {
                        gf64_elem_to_mat16(el, m16);
                    }
                    for (std::size_t lr = 0u; lr < 4u; ++lr) {
                        for (std::size_t lc = 0u; lc < 4u; ++lc) {
                            blk_mat[(4u * r + lr) * m_cols + (4u * c + lc)] = m16[lr * 4u + lc];
                        }
                    }
                }
            }
            const bool acc_here = accumulate || (c0 > 0u);
            for (std::size_t off = 0u; off < bytes; ) {
                const std::size_t rem        = bytes - off;
                const std::size_t tile_b     = (rem >= 4096u) ? 4096u : rem;
                const std::size_t limb_bytes = tile_b / 4u;
                const uint8_t* in_ptrs[32];
                uint8_t* out_ptrs[32];
                for (std::size_t c = 0u; c < cb; ++c) {
                    const uint8_t* raw = inputs[c0 + c];
                    if (raw != nullptr) {
                        const uint8_t* s = raw + off;
                        in_ptrs[4u * c + 0u] = s;
                        in_ptrs[4u * c + 1u] = s + limb_bytes;
                        in_ptrs[4u * c + 2u] = s + 2u * limb_bytes;
                        in_ptrs[4u * c + 3u] = s + 3u * limb_bytes;
                    } else {
                        in_ptrs[4u * c + 0u] = nullptr;
                        in_ptrs[4u * c + 1u] = nullptr;
                        in_ptrs[4u * c + 2u] = nullptr;
                        in_ptrs[4u * c + 3u] = nullptr;
                    }
                }
                for (std::size_t r = 0u; r < rb; ++r) {
                    uint8_t* d = outputs[r0 + r] + off;
                    out_ptrs[4u * r + 0u] = d;
                    out_ptrs[4u * r + 1u] = d + limb_bytes;
                    out_ptrs[4u * r + 2u] = d + 2u * limb_bytes;
                    out_ptrs[4u * r + 3u] = d + 3u * limb_bytes;
                }
                kt.gf16_matvec(blk_mat, m_rows, m_cols, in_ptrs, out_ptrs, limb_bytes, acc_here);
                off += tile_b;
            }
        }
    }
}

void bulk_gf256_scale_matvec(
    const KernelTable&    kt,
    const uint32_t*       matrix,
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
    /* Every full 4 KiB sector is 8 contiguous 512 B GF(2^32) limbs ([256 B lo | 256 B hi]). */
    const std::size_t full_b = bytes & ~std::size_t(4095u);
    if (full_b > 0u) {
        kt.gf32_split_matvec(matrix, rows, cols, inputs, outputs, 256u, full_b / 512u, accumulate);
    }
    const std::size_t rem = bytes - full_b;
    if (rem > 0u) {
        const uint8_t* in_tail[80];
        uint8_t* out_tail[16];
        const std::size_t plane_b = rem / 16u;
        if (cols <= 80u && rows <= 16u) {
            for (std::size_t c = 0u; c < cols; ++c) {
                in_tail[c] = (inputs[c] != nullptr) ? (inputs[c] + full_b) : nullptr;
            }
            for (std::size_t r = 0u; r < rows; ++r) {
                out_tail[r] = outputs[r] + full_b;
            }
            kt.gf32_split_matvec(matrix, rows, cols, in_tail, out_tail, plane_b, 8u, accumulate);
        } else {
            for (std::size_t r0 = 0u; r0 < rows; r0 += 8u) {
                const std::size_t rb = (rows - r0 < 8u) ? (rows - r0) : 8u;
                for (std::size_t r = 0u; r < rb; ++r) {
                    out_tail[r] = outputs[r0 + r] + full_b;
                }
                for (std::size_t c0 = 0u; c0 < cols; c0 += 64u) {
                    const std::size_t cb = (cols - c0 < 64u) ? (cols - c0) : 64u;
                    uint32_t sub_m[8 * 64];
                    for (std::size_t r = 0u; r < rb; ++r) {
                        std::memcpy(&sub_m[r * cb], &matrix[(r0 + r) * cols + c0], cb * sizeof(uint32_t));
                    }
                    for (std::size_t c = 0u; c < cb; ++c) {
                        in_tail[c] = (inputs[c0 + c] != nullptr) ? (inputs[c0 + c] + full_b) : nullptr;
                    }
                    kt.gf32_split_matvec(sub_m, rb, cb, in_tail, out_tail, plane_b, 8u, accumulate || (c0 > 0u));
                }
            }
        }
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
    (void)tmp_a;
    (void)tmp_b;
    if (bytes == 0u || c_gf32 == 0u) {
        return;
    }
    if (c_gf32 == 1u) {
        kt.xor_acc(dst, src, bytes);
        return;
    }
    if (c_gf32 < 256u) {
        kt.gf8_muladd(dst, src, static_cast<uint8_t>(c_gf32), bytes);
        return;
    }
    if (c_gf32 < 65536u) {
        kt.gf16_muladd(dst, src, static_cast<uint16_t>(c_gf32), bytes);
        return;
    }
    const uint8_t* in1[1] = {src};
    uint8_t* out1[1]      = {dst};
    bulk_gf256_scale_matvec(kt, &c_gf32, 1u, 1u, in1, out1, bytes, true);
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
    /*
     * Exact sparse GF(2^256) multiply-by-(scale * z) and accumulate (0 gf256_mul calls!):
     *   d0 ^= (scale * d^3) * (a6 ^ a7)
     *   d1 ^= (scale * d^2) * (a6 ^ a7) ^ (scale * d^3) * a7
     *   d2 ^= (scale * d^2) * (a5 ^ a7)
     *   d3 ^= (scale * d^1) * (a4 ^ a5 ^ a6 ^ a7)
     *   d[4..7] ^= scale * (a[0..3] ^ a[4..7])
     * where d = 0x20000000, d^2 = 0x742692B4, d^3 = 0x26D7B463 in GF(2^32).
     */
    const uint32_t c_d1 = gf32_mul_s(scale_gf32, 0x20000000u);
    const uint32_t c_d2 = gf32_mul_s(scale_gf32, 0x742692B4u);
    const uint32_t c_d3 = gf32_mul_s(scale_gf32, 0x26D7B463u);
    const uint32_t lo_mat[4 * 4] = {
        c_d3,   0u,   0u,   0u,
        c_d2, c_d3,   0u,   0u,
          0u,   0u, c_d2,   0u,
          0u,   0u,   0u, c_d1
    };

    for (std::size_t off = 0u; off < bytes; ) {
        const std::size_t rem     = bytes - off;
        const std::size_t tile_b  = (rem >= 4096u) ? 4096u : rem;
        const std::size_t limb_b  = tile_b / 8u;
        const std::size_t plane_b = limb_b / 2u;
        const uint8_t* s          = src + off;
        uint8_t* d                = dst + off;
        const uint8_t* a4         = s + 4u * limb_b;
        const uint8_t* a5         = s + 5u * limb_b;
        const uint8_t* a6         = s + 6u * limb_b;
        const uint8_t* a7         = s + 7u * limb_b;

        /* Compute t67 -> tmp_a, t57 -> tmp_b, t4567 -> tmp_c (each limb_b <= 512 B, L1D-hot!). */
        kt.xor_diff(a6, a7, tmp_a, limb_b);
        kt.xor_diff(a5, a7, tmp_b, limb_b);
        const uint8_t* s4567[3] = {a4, a5, tmp_a};
        kt.xor_multi_region(tmp_c, s4567, 3u, limb_b, false);

        const uint8_t* lo_in[4] = {tmp_a, a7, tmp_b, tmp_c};
        uint8_t* lo_out[4]      = {d, d + limb_b, d + 2u * limb_b, d + 3u * limb_b};
        kt.gf32_split_matvec(lo_mat, 4u, 4u, lo_in, lo_out, plane_b, 1u, true);

        /* High 4 limbs [d4..d7] = scale * ([a0..a3] ^ [a4..a7]) across 4 contiguous blocks! */
        if (scale_gf32 == 1u) {
            const uint8_t* hi_srcs[2] = {s, a4};
            kt.xor_multi_region(d + 4u * limb_b, hi_srcs, 2u, 4u * limb_b, true);
        } else if (scale_gf32 < 256u) {
            kt.xor_diff(s, a4, tmp_a, 4u * limb_b);
            kt.gf8_muladd(d + 4u * limb_b, tmp_a, static_cast<uint8_t>(scale_gf32), 4u * limb_b);
        } else if (scale_gf32 < 65536u) {
            kt.xor_diff(s, a4, tmp_a, 4u * limb_b);
            kt.gf16_muladd(d + 4u * limb_b, tmp_a, static_cast<uint16_t>(scale_gf32), 4u * limb_b);
        } else {
            kt.xor_diff(s, a4, tmp_a, 4u * limb_b);
            const uint8_t* hi_in[1] = {tmp_a};
            uint8_t* hi_out[1]      = {d + 4u * limb_b};
            kt.gf32_split_matvec(&scale_gf32, 1u, 1u, hi_in, hi_out, plane_b, 4u, true);
        }
        off += tile_b;
    }
}

void gf256_elem_to_mat32(const Gf256Elem& coeff, uint32_t out_mat32[64]) noexcept {
    /* Exact 29-mul Artin-Schreier tower basis expansion (replaces 7 full gf256_mul calls!). */
    uint32_t cols[8][8];
    for (std::size_t r = 0u; r < 8u; ++r) {
        cols[0][r] = coeff.limb[r];
    }
    /* col 1 = col 0 * u0 */
    for (std::size_t p = 0u; p < 8u; p += 2u) {
        gf256_mul_u0_pair(cols[0] + p, cols[1] + p);
    }
    /* col 2 = col 0 * u1 */
    gf256_mul_u1_quad(cols[0],     cols[2]);
    gf256_mul_u1_quad(cols[0] + 4, cols[2] + 4);
    /* col 3 = col 2 * u0 */
    for (std::size_t p = 0u; p < 8u; p += 2u) {
        gf256_mul_u0_pair(cols[2] + p, cols[3] + p);
    }
    /* col 4 = col 0 * u2 */
    gf256_mul_d2_lvl2(cols[0] + 4, cols[4]);
    for (std::size_t i = 0u; i < 4u; ++i) {
        cols[4][i + 4u] = cols[0][i] ^ cols[0][i + 4u];
    }
    /* col 5 = col 4 * u0 */
    for (std::size_t p = 0u; p < 8u; p += 2u) {
        gf256_mul_u0_pair(cols[4] + p, cols[5] + p);
    }
    /* col 6 = col 4 * u1 */
    gf256_mul_u1_quad(cols[4],     cols[6]);
    gf256_mul_u1_quad(cols[4] + 4, cols[6] + 4);
    /* col 7 = col 6 * u0 */
    for (std::size_t p = 0u; p < 8u; p += 2u) {
        gf256_mul_u0_pair(cols[6] + p, cols[7] + p);
    }

    for (std::size_t row = 0u; row < 8u; ++row) {
        for (std::size_t col = 0u; col < 8u; ++col) {
            out_mat32[row * 8u + col] = cols[col][row];
        }
    }
}

void bulk_gf256_mul_mat32(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    const uint32_t     mat32[64],
    std::size_t        bytes,
    bool               accumulate) noexcept {
    if (bytes == 0u) {
        return;
    }
    for (std::size_t off = 0u; off < bytes; ) {
        const std::size_t rem     = bytes - off;
        const std::size_t tile_b  = (rem >= 4096u) ? 4096u : rem;
        const std::size_t limb_b  = tile_b / 8u;
        const std::size_t plane_b = limb_b / 2u;
        const uint8_t* in_ptrs[8];
        uint8_t* out_ptrs[8];
        for (std::size_t i = 0u; i < 8u; ++i) {
            in_ptrs[i]  = src + off + i * limb_b;
            out_ptrs[i] = dst + off + i * limb_b;
        }
        kt.gf32_split_matvec(mat32, 8u, 8u, in_ptrs, out_ptrs, plane_b, 1u, accumulate);
        off += tile_b;
    }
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
    (void)tmp_a;
    (void)tmp_b;
    if (bytes == 0u) {
        return;
    }
    uint32_t mat32[64];
    gf256_elem_to_mat32(coeff, mat32);
    bulk_gf256_mul_mat32(kt, dst, src, mat32, bytes, accumulate);
}

void bulk_gf256_matvec_elems(
    const KernelTable&    kt,
    const Gf256Elem*      elems,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate,
    uint32_t*             mat32_scratch) noexcept {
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
    /* Tile in <= 8 rows x <= 8 cols blocks -> <= 64x64 GF32 matrix (16 KiB in mat32_scratch, 0 stack bloat). */
    for (std::size_t r0 = 0u; r0 < rows; r0 += 8u) {
        const std::size_t rb = (rows - r0 < 8u) ? (rows - r0) : 8u;
        for (std::size_t c0 = 0u; c0 < cols; c0 += 8u) {
            const std::size_t cb = (cols - c0 < 8u) ? (cols - c0) : 8u;
            const std::size_t m_rows = 8u * rb;
            const std::size_t m_cols = 8u * cb;
            for (std::size_t r = 0u; r < rb; ++r) {
                for (std::size_t c = 0u; c < cb; ++c) {
                    uint32_t m32[64];
                    const Gf256Elem& el = elems[(r0 + r) * cols + (c0 + c)];
                    if (inputs[c0 + c] == nullptr || gf256_is_zero(el)) {
                        std::memset(m32, 0, sizeof(m32));
                    } else {
                        gf256_elem_to_mat32(el, m32);
                    }
                    for (std::size_t lr = 0u; lr < 8u; ++lr) {
                        for (std::size_t lc = 0u; lc < 8u; ++lc) {
                            mat32_scratch[(8u * r + lr) * m_cols + (8u * c + lc)] = m32[lr * 8u + lc];
                        }
                    }
                }
            }
            const bool acc_here = accumulate || (c0 > 0u);
            for (std::size_t off = 0u; off < bytes; ) {
                const std::size_t rem     = bytes - off;
                const std::size_t tile_b  = (rem >= 4096u) ? 4096u : rem;
                const std::size_t limb_b  = tile_b / 8u;
                const std::size_t plane_b = limb_b / 2u;
                const uint8_t* in_ptrs[64];
                uint8_t* out_ptrs[64];
                for (std::size_t c = 0u; c < cb; ++c) {
                    const uint8_t* raw = inputs[c0 + c];
                    if (raw != nullptr) {
                        const uint8_t* s = raw + off;
                        for (std::size_t l = 0u; l < 8u; ++l) {
                            in_ptrs[8u * c + l] = s + l * limb_b;
                        }
                    } else {
                        for (std::size_t l = 0u; l < 8u; ++l) {
                            in_ptrs[8u * c + l] = nullptr;
                        }
                    }
                }
                for (std::size_t r = 0u; r < rb; ++r) {
                    uint8_t* d = outputs[r0 + r] + off;
                    for (std::size_t l = 0u; l < 8u; ++l) {
                        out_ptrs[8u * r + l] = d + l * limb_b;
                    }
                }
                kt.gf32_split_matvec(mat32_scratch, m_rows, m_cols, in_ptrs, out_ptrs, plane_b, 1u, acc_here);
                off += tile_b;
            }
        }
    }
}

/* ========================================================================== */
/* Algebraic Moore-Butterfly & Subfield-Split Bulk Helpers                    */
/* ========================================================================== */

void moore_bfly4_gf16_inplace(
    const KernelTable& kt,
    uint8_t*           r4[4],
    uint8_t*           tmp2[2],
    std::size_t        bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    /* U0 = R0 ^ R2, U1 = R1 ^ R3 */
    kt.xor_diff(r4[0], r4[2], tmp2[0], bytes);
    kt.xor_diff(r4[1], r4[3], tmp2[1], bytes);
    /* P3 = U0 ^ U1 */
    kt.xor_diff(tmp2[0], tmp2[1], r4[3], bytes);
    /* P2 = U0 ^ 0x12 * P3 */
    std::memcpy(r4[2], tmp2[0], bytes);
    kt.gf8_muladd(r4[2], r4[3], 0x12u, bytes);
    /* L0 = R0 ^ 0x0100 * U0, L1 = R1 ^ 0x018a * U1 */
    kt.gf16_muladd(r4[0], tmp2[0], 0x0100u, bytes);
    kt.gf16_muladd(r4[1], tmp2[1], 0x018au, bytes);
    /* P1 = L0 ^ L1, P0 = L0 ^ 0x12 * P1 */
    kt.xor_acc(r4[1], r4[0], bytes);
    kt.gf8_muladd(r4[0], r4[1], 0x12u, bytes);
}

void moore_mul_vg16_add_split(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    uint16_t           g16,
    std::size_t        bytes,
    bool               is_gf256_layout) noexcept {
    if (bytes == 0u) {
        return;
    }
    const bool use_split = (is_gf256_layout && kt.isa != LYNX_ISA_SCALAR) ||
                           (kt.isa == LYNX_ISA_AVX512_GFNI);
    if (use_split) {
        const uint32_t c_vg = 0x00010000u | static_cast<uint32_t>(g16);
        const std::size_t full_b = bytes & ~std::size_t(4095u);
        if (full_b > 0u) {
            const std::size_t plane_b = is_gf256_layout ? 256u : 2048u;
            const std::size_t n_blk   = full_b / (2u * plane_b);
            const uint8_t* s1[1] = {src};
            uint8_t* d1[1]       = {dst};
            kt.gf32_split_matvec(&c_vg, 1u, 1u, s1, d1, plane_b, n_blk, true);
        }
        const std::size_t rem = bytes - full_b;
        if (rem > 0u) {
            const std::size_t plane_b = is_gf256_layout ? (rem / 16u) : (rem / 2u);
            const std::size_t n_blk   = is_gf256_layout ? 8u : 1u;
            if (plane_b >= 128u) {
                const uint8_t* s1[1] = {src + full_b};
                uint8_t* d1[1]       = {dst + full_b};
                kt.gf32_split_matvec(&c_vg, 1u, 1u, s1, d1, plane_b, n_blk, true);
            } else {
                if (g16 == 1u) {
                    kt.xor_acc(dst + full_b, src + full_b, rem);
                } else if (g16 != 0u) {
                    kt.gf16_muladd(dst + full_b, src + full_b, g16, rem);
                }
                moore_mul_v_blocks(kt, dst + full_b, src + full_b, plane_b, n_blk, true);
            }
        }
        return;
    }
    if (g16 == 1u) {
        kt.xor_acc(dst, src, bytes);
    } else if (g16 != 0u) {
        kt.gf16_muladd(dst, src, g16, bytes);
    }
    moore_mul_v_split(kt, dst, src, bytes, is_gf256_layout, true);
}

void moore_scale_kb8_split(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    uint32_t           kb8_idx,
    std::size_t        bytes,
    bool               is_gf256_layout,
    bool               accumulate,
    uint8_t*           tmp) noexcept {
    if (bytes == 0u) {
        return;
    }
    static const uint16_t kLo4[4] = {1u, 0x0012u, 0x0100u, 0x1200u};
    const uint32_t lo = kb8_idx & 3u;
    if (kb8_idx < 4u) {
        if (lo == 0u) {
            if (!accumulate) {
                if (dst != src) {
                    std::memcpy(dst, src, bytes);
                }
            } else {
                kt.xor_acc(dst, src, bytes);
            }
        } else if (lo == 1u) {
            if (!accumulate) {
                kt.gf8_mul(dst, src, 0x12u, bytes);
            } else {
                kt.gf8_muladd(dst, src, 0x12u, bytes);
            }
        } else {
            if (!accumulate) {
                kt.gf16_mul(dst, src, kLo4[lo], bytes);
            } else {
                kt.gf16_muladd(dst, src, kLo4[lo], bytes);
            }
        }
        return;
    }
    const uint8_t* v_in = src;
    if (lo == 1u) {
        kt.gf8_mul(tmp, src, 0x12u, bytes);
        v_in = tmp;
    } else if (lo >= 2u) {
        kt.gf16_mul(tmp, src, kLo4[lo], bytes);
        v_in = tmp;
    } else if (dst == src) {
        std::memcpy(tmp, src, bytes);
        v_in = tmp;
    }
    moore_mul_v_split(kt, dst, v_in, bytes, is_gf256_layout, accumulate);
}

void moore_bfly8_gf32_split_inplace(
    const KernelTable& kt,
    uint8_t*           r8[8],
    uint8_t*           tmp2[2],
    std::size_t        bytes,
    bool               is_gf256_layout) noexcept {
    if (bytes == 0u) {
        return;
    }
    static const uint16_t kGj[4] = {0x0000u, 0x8a38u, 0x0101u, 0x8bb3u};
    /* Stage 1: H[j] = R[j] ^ R[j+4] stored in-place into r8[4..7]; L[j] = R[j] ^ (v + kGj[j]) * H[j] into r8[0..3]. */
    for (uint32_t j = 0u; j < 4u; ++j) {
        kt.xor_acc(r8[4u + j], r8[j], bytes);
        moore_mul_vg16_add_split(kt, r8[j], r8[4u + j], kGj[j], bytes, is_gf256_layout);
    }
    /* Stage 2: Two independent 4-point GF(2^16) W^{-1} butterflies produce P[0..3] and P[4..7]! */
    moore_bfly4_gf16_inplace(kt, r8,      tmp2, bytes);
    moore_bfly4_gf16_inplace(kt, r8 + 4u, tmp2, bytes);
}

namespace {

LYNX_NOINLINE void moore64_eval_all8_substrip64(
    const KernelTable& kt,
    bool               is_a64,
    bool               is_gf256_layout,
    const Moore64Term* terms,
    std::size_t        num_terms,
    uint8_t*           out_p8[8],
    uint8_t*           q_tmp8[8],
    uint8_t*           tmp2[2],
    std::size_t        bytes) noexcept {
    const uint8_t (*const ag)[8] = is_a64 ? kMoore64AgA64 : kMoore64AgD64;
    /* L7 (non-GFNI ISAs): Paired 0x12/0x13 wide evaluator (D64: 464->240, A64: 460->215 GF8 byte products!).
     * E_g = x_even ^ 0x12*x_odd (^ 0x13*s8), O_g = E_g ^ x_odd (^ s8), splitting 8x16 into two 4x8 matvecs! */
    const uint8_t* pair_ev[4][8] = {};
    const uint8_t* pair_od[4][8] = {};
    const uint8_t* s8_ptr[8]     = {};
    bool has_q_any[4] = {false, false, false, false};
    bool has_s8 = false;

    const uint8_t* a64_d0_ptr = nullptr;
    const uint8_t* a64_g0_p[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};

    for (std::size_t i = 0u; i < num_terms; ++i) {
        const uint8_t* const ptr = terms[i].ptr;
        if (ptr == nullptr) {
            continue;
        }
        const uint32_t g = terms[i].g;
        const uint32_t s = terms[i].s;
        if (is_a64 && g == 0u) {
            if (s < 8u) {
                a64_g0_p[s] = ptr;
            } else {
                a64_d0_ptr = ptr;
            }
            continue;
        }
        if (s < 8u) {
            const uint32_t q = s >> 1u;
            if ((s & 1u) != 0u) {
                pair_od[q][g] = ptr;
            } else {
                pair_ev[q][g] = ptr;
            }
            has_q_any[q] = true;
        } else {
            s8_ptr[g] = ptr;
            has_s8 = true;
        }
    }

    static const uint16_t kUj[4]  = {0x0100u, 0x018au, 0x0101u, 0x018bu};
    static const uint16_t kGj8[8] = {0x0000u, 0x8a38u, 0x0101u, 0x8bb3u, 0x0001u, 0x8a39u, 0x0100u, 0x8bb2u};

    const uint32_t g_start = is_a64 ? 1u : 0u;
    uint8_t mat_ev[4][4 * 8];
    uint8_t mat_od[4][4 * 8];
    std::size_t ncols_q[4] = {0u, 0u, 0u, 0u};
    uint8_t col_grp[4][8];
    for (uint32_t q = 0u; q < 4u; ++q) {
        std::size_t nc = 0u;
        for (uint32_t g = g_start; g < 8u; ++g) {
            if (pair_ev[q][g] != nullptr || pair_od[q][g] != nullptr || s8_ptr[g] != nullptr) {
                const bool only_od = (pair_ev[q][g] == nullptr && s8_ptr[g] == nullptr && pair_od[q][g] != nullptr);
                col_grp[q][nc] = static_cast<uint8_t>(g);
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const uint8_t a_ev = ag[g][2u * r];
                    const uint8_t a_od = ag[g][2u * r + 1u];
                    mat_ev[q][r * 8u + nc] = only_od ? gf8_mul_s(a_ev, 0x12u) : a_ev;
                    mat_od[q][r * 8u + nc] = only_od ? gf8_mul_s(a_od, 0x13u) : a_od;
                }
                ++nc;
            }
        }
        ncols_q[q] = nc;
        if (nc > 0u) {
            for (uint32_t r = 1u; r < 4u; ++r) {
                std::memmove(&mat_ev[q][r * nc], &mat_ev[q][r * 8u], nc);
                std::memmove(&mat_od[q][r * nc], &mat_od[q][r * 8u], nc);
            }
        }
    }

    static constexpr std::size_t kMooreSubStrip = 64u; /* 1xZMM (64B-aligned rows, 40 * 64 = 2,560 B) */
    const bool has_hi = (ncols_q[2] > 0u || ncols_q[3] > 0u);
    alignas(64) uint8_t eo_buf[16][kMooreSubStrip];
    alignas(64) uint8_t s8_ev_buf[8][kMooreSubStrip];
    alignas(64) uint8_t s8_od_buf[8][kMooreSubStrip];
    alignas(64) uint8_t q1_buf[8][kMooreSubStrip];

    for (std::size_t sub_off = 0u; sub_off < bytes; sub_off += kMooreSubStrip) {
        const std::size_t rem_s = bytes - sub_off;
        const std::size_t sub_b = (rem_s < kMooreSubStrip) ? rem_s : kMooreSubStrip;

        if (has_s8) {
            for (uint32_t g = g_start; g < 8u; ++g) {
                if (s8_ptr[g] != nullptr) {
                    const uint8_t* sp = s8_ptr[g] + sub_off;
                    kt.gf8_mul(s8_od_buf[g], sp, 0x12u, sub_b);
                    kt.xor_diff(sp, s8_od_buf[g], s8_ev_buf[g], sub_b);
                }
            }
        }

        auto eval_q_sub = [&](uint32_t q, uint8_t* dst8_sub[8]) noexcept {
            const std::size_t nc = ncols_q[q];
            if (nc == 0u) {
                for (uint32_t j = 0u; j < 8u; ++j) {
                    std::memset(dst8_sub[j], 0, sub_b);
                }
                return;
            }
            if (kt.moore64_ag_sub != nullptr) {
                const uint8_t* in_ev8[8] = {};
                const uint8_t* in_od8[8] = {};
                for (uint32_t g = g_start; g < 8u; ++g) {
                    const uint32_t sl = is_a64 ? (g - 1u) : g;
                    const uint8_t* pev = (pair_ev[q][g] != nullptr) ? (pair_ev[q][g] + sub_off) : nullptr;
                    const uint8_t* pod = (pair_od[q][g] != nullptr) ? (pair_od[q][g] + sub_off) : nullptr;
                    const bool hs = (s8_ptr[g] != nullptr);
                    if (pev == nullptr && pod == nullptr && !hs) {
                        continue;
                    }
                    if (pod == nullptr && !hs) {
                        in_ev8[sl] = pev;
                        in_od8[sl] = pev;
                    } else if (pod == nullptr && hs) {
                        if (pev == nullptr) {
                            in_ev8[sl] = s8_ev_buf[g];
                            in_od8[sl] = s8_od_buf[g];
                        } else {
                            kt.xor_diff(pev, s8_ev_buf[g], eo_buf[2u * sl], sub_b);
                            kt.xor_diff(pev, s8_od_buf[g], eo_buf[2u * sl + 1u], sub_b);
                            in_ev8[sl] = eo_buf[2u * sl];
                            in_od8[sl] = eo_buf[2u * sl + 1u];
                        }
                    } else {
                        uint8_t* eb = eo_buf[2u * sl];
                        uint8_t* ob = eo_buf[2u * sl + 1u];
                        if (pev == nullptr && !hs) {
                            kt.gf8_mul(eb, pod, 0x12u, sub_b);
                            kt.xor_diff(eb, pod, ob, sub_b);
                        } else if (pev != nullptr && hs) {
                            kt.xor_diff(pev, s8_ev_buf[g], eb, sub_b);
                            kt.gf8_muladd(eb, pod, 0x12u, sub_b);
                            const uint8_t* o3[3] = {eb, pod, s8_ptr[g] + sub_off};
                            kt.xor_multi_region(ob, o3, 3u, sub_b, false);
                        } else if (pev != nullptr) {
                            std::memcpy(eb, pev, sub_b);
                            kt.gf8_muladd(eb, pod, 0x12u, sub_b);
                            kt.xor_diff(eb, pod, ob, sub_b);
                        } else {
                            std::memcpy(eb, s8_ev_buf[g], sub_b);
                            kt.gf8_muladd(eb, pod, 0x12u, sub_b);
                            const uint8_t* o3[3] = {eb, pod, s8_ptr[g] + sub_off};
                            kt.xor_multi_region(ob, o3, 3u, sub_b, false);
                        }
                        in_ev8[sl] = eb;
                        in_od8[sl] = ob;
                    }
                }
                /* 32-reg ISAs (AVX512/NEON) & scalar run 15-scale; 16-reg ISAs (AVX2/SSSE3) run 6-LUT 19-scale (verified by TB-4 ABBA). */
                const bool use_15 = true;
                kt.moore64_ag_sub(use_15, in_ev8, in_od8, dst8_sub, sub_b);
                return;
            }
            const uint8_t* in_ev[8];
            const uint8_t* in_od[8];
            for (std::size_t c = 0u; c < nc; ++c) {
                const uint32_t g = col_grp[q][c];
                const uint8_t* pev = (pair_ev[q][g] != nullptr) ? (pair_ev[q][g] + sub_off) : nullptr;
                const uint8_t* pod = (pair_od[q][g] != nullptr) ? (pair_od[q][g] + sub_off) : nullptr;
                const bool hs = (s8_ptr[g] != nullptr);
                if (pod == nullptr && !hs) {
                    in_ev[c] = pev;
                    in_od[c] = pev;
                } else if (pev == nullptr && !hs) {
                    in_ev[c] = pod;
                    in_od[c] = pod;
                } else if (pod == nullptr && hs) {
                    if (pev == nullptr) {
                        in_ev[c] = s8_ev_buf[g];
                        in_od[c] = s8_od_buf[g];
                    } else {
                        kt.xor_diff(pev, s8_ev_buf[g], eo_buf[2u * c], sub_b);
                        kt.xor_diff(pev, s8_od_buf[g], eo_buf[2u * c + 1u], sub_b);
                        in_ev[c] = eo_buf[2u * c];
                        in_od[c] = eo_buf[2u * c + 1u];
                    }
                } else {
                    /* pod != nullptr && (pev != nullptr || hs) */
                    uint8_t* eb = eo_buf[2u * c];
                    uint8_t* ob = eo_buf[2u * c + 1u];
                    if (pev != nullptr && hs) {
                        kt.xor_diff(pev, s8_ev_buf[g], eb, sub_b);
                        kt.gf8_muladd(eb, pod, 0x12u, sub_b);
                        const uint8_t* o3[3] = {eb, pod, s8_ptr[g] + sub_off};
                        kt.xor_multi_region(ob, o3, 3u, sub_b, false);
                    } else if (pev != nullptr) {
                        std::memcpy(eb, pev, sub_b);
                        kt.gf8_muladd(eb, pod, 0x12u, sub_b);
                        kt.xor_diff(eb, pod, ob, sub_b);
                    } else {
                        std::memcpy(eb, s8_ev_buf[g], sub_b);
                        kt.gf8_muladd(eb, pod, 0x12u, sub_b);
                        const uint8_t* o3[3] = {eb, pod, s8_ptr[g] + sub_off};
                        kt.xor_multi_region(ob, o3, 3u, sub_b, false);
                    }
                    in_ev[c] = eb;
                    in_od[c] = ob;
                }
            }
            uint8_t* out_ev[4] = {dst8_sub[0], dst8_sub[2], dst8_sub[4], dst8_sub[6]};
            uint8_t* out_od[4] = {dst8_sub[1], dst8_sub[3], dst8_sub[5], dst8_sub[7]};
            kt.gf8_matvec(mat_ev[q], 4u, nc, in_ev, out_ev, sub_b, false);
            kt.gf8_matvec(mat_od[q], 4u, nc, in_od, out_od, sub_b, false);
        };

        uint8_t* q_sub[8];
        uint8_t* p_sub[8];
        uint8_t* q1_sub[8];
        for (uint32_t j = 0u; j < 8u; ++j) {
            q_sub[j]  = q_tmp8[j] + sub_off;
            p_sub[j]  = out_p8[j] + sub_off;
            q1_sub[j] = q1_buf[j];
        }

        if (ncols_q[2] > 0u) {
            eval_q_sub(2u, q_sub);
        }
        if (ncols_q[3] > 0u) {
            eval_q_sub(3u, p_sub);
            if (ncols_q[2] > 0u) {
                for (uint32_t j = 0u; j < 8u; ++j) {
                    kt.gf16_muladd(q_sub[j], p_sub[j], kUj[j & 3u], sub_b);
                }
            } else {
                for (uint32_t j = 0u; j < 8u; ++j) {
                    kt.gf16_mul(q_sub[j], p_sub[j], kUj[j & 3u], sub_b);
                }
            }
        }
        eval_q_sub(0u, p_sub);
        if (ncols_q[1] > 0u) {
            eval_q_sub(1u, q1_sub);
            for (uint32_t j = 0u; j < 8u; ++j) {
                kt.gf16_muladd(p_sub[j], q1_sub[j], kUj[j & 3u], sub_b);
            }
        }
    }
    (void)has_q_any;

    if (has_hi) {
        for (uint32_t j = 0u; j < 8u; ++j) {
            moore_mul_vg16_add_split(kt, out_p8[j], q_tmp8[j], kGj8[j], bytes, is_gf256_layout);
        }
    }

    /* 4. In-place 8-point W^{-1} butterfly -> out_p8[0..7] = P[0..7]! */
    moore_bfly8_gf32_split_inplace(kt, out_p8, tmp2, bytes, is_gf256_layout);

    /* 5. Direct A64 group-0 XOR terms (zero multiplies!). */
    if (is_a64) {
        for (uint32_t p = 0u; p < 8u; ++p) {
            const uint8_t* xsrcs[2];
            std::size_t xcnt = 0u;
            if (a64_g0_p[p] != nullptr) {
                xsrcs[xcnt++] = a64_g0_p[p];
            }
            if (a64_d0_ptr != nullptr) {
                xsrcs[xcnt++] = a64_d0_ptr;
            }
            if (xcnt == 1u) {
                kt.xor_acc(out_p8[p], xsrcs[0], bytes);
            } else if (xcnt == 2u) {
                kt.xor_multi_region(out_p8[p], xsrcs, 2u, bytes, true);
            }
        }
    }
}

} // namespace

void moore64_eval_all8_strip(
    const KernelTable& kt,
    bool               is_a64,
    bool               is_gf256_layout,
    const Moore64Term* terms,
    std::size_t        num_terms,
    uint8_t*           out_p8[8],
    uint8_t*           q_tmp8[8],
    uint8_t*           tmp2[2],
    std::size_t        bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    if (bytes <= 512u && kt.isa != LYNX_ISA_AVX512_GFNI && kt.isa != LYNX_ISA_AVX2_GFNI) {
        moore64_eval_all8_substrip64(kt, is_a64, is_gf256_layout, terms, num_terms, out_p8, q_tmp8, tmp2, bytes);
        return;
    }
    const uint8_t (*const ag)[8] = is_a64 ? kMoore64AgA64 : kMoore64AgD64;
    {
        /* Full-strip register-resident GFNI fast path (preserves 4 KiB cold-DRAM prefetch streams + folds A64 c13 into kUj!): */
        const uint8_t* in_q[4][24];
        uint8_t mat_q[4][8 * 24];
        std::size_t cnt_q[4] = {0u, 0u, 0u, 0u};
        const uint8_t* in_s8[8];
        uint8_t mat_s8[8 * 8];
        std::size_t cnt_s8 = 0u;
        const uint8_t* a64_d0_ptr = nullptr;
        const uint8_t* a64_g0_p[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};

        for (std::size_t i = 0u; i < num_terms; ++i) {
            const uint8_t* const ptr = terms[i].ptr;
            if (ptr == nullptr) {
                continue;
            }
            const uint32_t g = terms[i].g;
            const uint32_t s = terms[i].s;
            if (is_a64 && g == 0u) {
                if (s < 8u) {
                    a64_g0_p[s] = ptr;
                } else {
                    a64_d0_ptr = ptr;
                }
                continue;
            }
            if (s < 8u) {
                const uint32_t q  = s >> 1u;
                const bool is_odd = (s & 1u) != 0u;
                const std::size_t col = cnt_q[q]++;
                in_q[q][col] = ptr;
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint8_t a = ag[g][j];
                    const uint8_t c12 = ((j & 1u) != 0u) ? 0x13u : 0x12u;
                    mat_q[q][j * 24u + col] = is_odd ? gf8_mul_s(a, c12) : a;
                }
            } else {
                const std::size_t col = cnt_s8++;
                in_s8[col] = ptr;
                for (uint32_t j = 0u; j < 8u; ++j) {
                    /* Absorb c13 into (1 ^ kUj) below so row j=0 stays all-1s (0-mul unit-row shortcut)! */
                    mat_s8[j * 8u + col] = ag[g][j];
                }
            }
        }
        for (uint32_t q = 0u; q < 4u; ++q) {
            const std::size_t n = cnt_q[q];
            if (n > 0u) {
                for (uint32_t j = 1u; j < 8u; ++j) {
                    std::memmove(&mat_q[q][j * n], &mat_q[q][j * 24u], n);
                }
            }
        }
        if (cnt_s8 > 0u) {
            for (uint32_t j = 1u; j < 8u; ++j) {
                std::memmove(&mat_s8[j * cnt_s8], &mat_s8[j * 8u], cnt_s8);
            }
        }
        static const uint16_t kUj[4]  = {0x0100u, 0x018au, 0x0101u, 0x018bu};
        static const uint16_t kGj8[8] = {0x0000u, 0x8a38u, 0x0101u, 0x8bb3u, 0x0001u, 0x8a39u, 0x0100u, 0x8bb2u};

        bool has_hi = (cnt_q[2] > 0u || cnt_q[3] > 0u);
        if (cnt_q[2] > 0u) {
            kt.gf8_matvec(mat_q[2], 8u, cnt_q[2], in_q[2], q_tmp8, bytes, false);
        }
        if (cnt_q[3] > 0u) {
            kt.gf8_matvec(mat_q[3], 8u, cnt_q[3], in_q[3], out_p8, bytes, false);
            if (cnt_q[2] > 0u) {
                for (uint32_t j = 0u; j < 8u; ++j) {
                    kt.gf16_muladd(q_tmp8[j], out_p8[j], kUj[j & 3u], bytes);
                }
            } else {
                for (uint32_t j = 0u; j < 8u; ++j) {
                    kt.gf16_mul(q_tmp8[j], out_p8[j], kUj[j & 3u], bytes);
                }
            }
        }
        const bool has_s8 = (cnt_s8 > 0u);
        if (has_s8) {
            kt.gf8_matvec(mat_s8, 8u, cnt_s8, in_s8, out_p8, bytes, false);
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint16_t c13 = ((j & 1u) != 0u) ? 0x0012u : 0x0013u;
                kt.gf16_mul(out_p8[j], out_p8[j], gf16_mul_s(c13, static_cast<uint16_t>(1u ^ kUj[j & 3u])), bytes);
                if (has_hi) {
                    kt.xor_acc(q_tmp8[j], out_p8[j], bytes);
                } else {
                    std::memcpy(q_tmp8[j], out_p8[j], bytes);
                }
            }
            has_hi = true;
        }
        if (cnt_q[0] > 0u) {
            kt.gf8_matvec(mat_q[0], 8u, cnt_q[0], in_q[0], out_p8, bytes, has_s8);
        } else if (!has_s8) {
            for (uint32_t j = 0u; j < 8u; ++j) {
                std::memset(out_p8[j], 0, bytes);
            }
        }
        if (has_hi) {
            for (uint32_t j = 0u; j < 8u; ++j) {
                moore_mul_vg16_add_split(kt, out_p8[j], q_tmp8[j], kGj8[j], bytes, is_gf256_layout);
            }
        }
        if (cnt_q[1] > 0u) {
            kt.gf8_matvec(mat_q[1], 8u, cnt_q[1], in_q[1], q_tmp8, bytes, false);
            for (uint32_t j = 0u; j < 8u; ++j) {
                kt.gf16_muladd(out_p8[j], q_tmp8[j], kUj[j & 3u], bytes);
            }
        }
        moore_bfly8_gf32_split_inplace(kt, out_p8, tmp2, bytes, is_gf256_layout);
        if (is_a64) {
            for (uint32_t p = 0u; p < 8u; ++p) {
                const uint8_t* xsrcs[2];
                std::size_t xcnt = 0u;
                if (a64_g0_p[p] != nullptr) {
                    xsrcs[xcnt++] = a64_g0_p[p];
                }
                if (a64_d0_ptr != nullptr) {
                    xsrcs[xcnt++] = a64_d0_ptr;
                }
                if (xcnt == 1u) {
                    kt.xor_acc(out_p8[p], xsrcs[0], bytes);
                } else if (xcnt == 2u) {
                    kt.xor_multi_region(out_p8[p], xsrcs, 2u, bytes, true);
                }
            }
        }
        return;
    }
}

void moore64_eval_hi4_strip(
    const KernelTable& kt,
    bool               is_a64,
    bool               is_gf256_layout,
    const Moore64Term* terms,
    std::size_t        num_terms,
    uint8_t*           out_p47[4],
    uint8_t*           q_tmp4[4],
    uint8_t*           tmp2[2],
    uint8_t* const*    extra8,
    std::size_t        bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    const uint8_t (*const ag)[8] = is_a64 ? kMoore64AgA64 : kMoore64AgD64;

    /* Partition strictly by slot pair so slots 4..7 and slot 8 are read ONCE when extra8 != nullptr! */
    const uint8_t* in_01[24];
    const uint8_t* in_23[24];
    const uint8_t* in_45[24];
    const uint8_t* in_67[24];
    const uint8_t* in_s8[8];
    uint8_t mat_01[4 * 24];
    uint8_t mat_23[4 * 24];
    uint8_t mat_45[8 * 24]; /* rows 0..3 = C0_hi (a4), rows 4..7 = C2 (a04) */
    uint8_t mat_67[8 * 24]; /* rows 0..3 = C1_hi (a4), rows 4..7 = C3 (a04) */
    uint8_t mat_s8[8 * 8];  /* rows 0..3 = S_lo (a0*c13), rows 4..7 = S_hi (a04*c13) */
    std::size_t n01 = 0u, n23 = 0u, n45 = 0u, n67 = 0u, n_s8 = 0u;

    const uint8_t* a64_d0_ptr = nullptr;
    const uint8_t* a64_g0_p47[4] = {nullptr, nullptr, nullptr, nullptr};

    for (std::size_t i = 0u; i < num_terms; ++i) {
        const uint8_t* const ptr = terms[i].ptr;
        if (ptr == nullptr) {
            continue;
        }
        const uint32_t g = terms[i].g;
        const uint32_t s = terms[i].s;
        if (is_a64 && g == 0u) {
            if (s >= 4u && s < 8u) {
                a64_g0_p47[s - 4u] = ptr;
            } else if (s == 8u) {
                a64_d0_ptr = ptr;
            }
            continue;
        }
        if (s <= 1u) {
            const bool is_odd = (s == 1u);
            in_01[n01] = ptr;
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint8_t a04 = static_cast<uint8_t>(ag[g][j] ^ ag[g][j + 4u]);
                const uint8_t c12 = ((j & 1u) != 0u) ? 0x13u : 0x12u;
                mat_01[j * 24u + n01] = is_odd ? gf8_mul_s(a04, c12) : a04;
            }
            ++n01;
        } else if (s <= 3u) {
            const bool is_odd = (s == 3u);
            in_23[n23] = ptr;
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint8_t a04 = static_cast<uint8_t>(ag[g][j] ^ ag[g][j + 4u]);
                const uint8_t c12 = ((j & 1u) != 0u) ? 0x13u : 0x12u;
                mat_23[j * 24u + n23] = is_odd ? gf8_mul_s(a04, c12) : a04;
            }
            ++n23;
        } else if (s <= 5u) {
            const bool is_odd = (s == 5u);
            in_45[n45] = ptr;
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint8_t a4  = ag[g][j + 4u];
                const uint8_t a04 = static_cast<uint8_t>(ag[g][j] ^ a4);
                const uint8_t c12 = ((j & 1u) != 0u) ? 0x13u : 0x12u;
                mat_45[j * 24u + n45]        = is_odd ? gf8_mul_s(a4, c12)  : a4;
                mat_45[(4u + j) * 24u + n45] = is_odd ? gf8_mul_s(a04, c12) : a04;
            }
            ++n45;
        } else if (s <= 7u) {
            const bool is_odd = (s == 7u);
            in_67[n67] = ptr;
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint8_t a4  = ag[g][j + 4u];
                const uint8_t a04 = static_cast<uint8_t>(ag[g][j] ^ a4);
                const uint8_t c12 = ((j & 1u) != 0u) ? 0x13u : 0x12u;
                mat_67[j * 24u + n67]        = is_odd ? gf8_mul_s(a4, c12)  : a4;
                mat_67[(4u + j) * 24u + n67] = is_odd ? gf8_mul_s(a04, c12) : a04;
            }
            ++n67;
        } else {
            in_s8[n_s8] = ptr;
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint8_t a0  = ag[g][j];
                const uint8_t a04 = static_cast<uint8_t>(a0 ^ ag[g][j + 4u]);
                const uint8_t c13 = ((j & 1u) != 0u) ? 0x12u : 0x13u;
                mat_s8[j * 8u + n_s8]        = gf8_mul_s(a0, c13);
                mat_s8[(4u + j) * 8u + n_s8] = gf8_mul_s(a04, c13);
            }
            ++n_s8;
        }
    }
    if (n01 > 0u)  { for (uint32_t j = 1u; j < 4u; ++j) { std::memmove(&mat_01[j * n01],  &mat_01[j * 24u], n01);  } }
    if (n23 > 0u)  { for (uint32_t j = 1u; j < 4u; ++j) { std::memmove(&mat_23[j * n23],  &mat_23[j * 24u], n23);  } }
    if (n45 > 0u)  { for (uint32_t j = 1u; j < 8u; ++j) { std::memmove(&mat_45[j * n45],  &mat_45[j * 24u], n45);  } }
    if (n67 > 0u)  { for (uint32_t j = 1u; j < 8u; ++j) { std::memmove(&mat_67[j * n67],  &mat_67[j * 24u], n67);  } }
    if (n_s8 > 0u) { for (uint32_t j = 1u; j < 8u; ++j) { std::memmove(&mat_s8[j * n_s8], &mat_s8[j * 8u],  n_s8); } }

    static const uint16_t kUj[4] = {0x0100u, 0x018au, 0x0101u, 0x018bu};
    static const uint16_t kGj[4] = {0x0000u, 0x8a38u, 0x0101u, 0x8bb3u};

    if (extra8 != nullptr) {
        /* Single-read cold-DRAM fast path: EVERY shard (slots 0..8) is read STRICTLY ONCE! */
        uint8_t* c1[4] = {extra8[0], extra8[1], extra8[2], extra8[3]};
        uint8_t* c3[4] = {extra8[4], extra8[5], extra8[6], extra8[7]};

        if (n45 > 0u) {
            uint8_t* out_45[8] = {
                out_p47[0], out_p47[1], out_p47[2], out_p47[3],
                q_tmp4[0],  q_tmp4[1],  q_tmp4[2],  q_tmp4[3]
            };
            kt.gf8_matvec(mat_45, 8u, n45, in_45, out_45, bytes, false);
        }
        if (n01 > 0u) {
            kt.gf8_matvec(mat_01, 4u, n01, in_01, out_p47, bytes, n45 > 0u);
        } else if (n45 == 0u) {
            for (uint32_t j = 0u; j < 4u; ++j) {
                std::memset(out_p47[j], 0, bytes);
            }
        }

        if (n67 > 0u) {
            uint8_t* out_67[8] = {c1[0], c1[1], c1[2], c1[3], c3[0], c3[1], c3[2], c3[3]};
            kt.gf8_matvec(mat_67, 8u, n67, in_67, out_67, bytes, false);
        }
        if (n23 > 0u) {
            kt.gf8_matvec(mat_23, 4u, n23, in_23, c1, bytes, n67 > 0u);
        }

        if (n67 > 0u || n23 > 0u) {
            for (uint32_t j = 0u; j < 4u; ++j) {
                kt.gf16_muladd(out_p47[j], c1[j], kUj[j], bytes);
            }
        }
        bool has_hi = (n45 > 0u || n67 > 0u);
        if (n67 > 0u) {
            if (n45 > 0u) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    kt.gf16_muladd(q_tmp4[j], c3[j], kUj[j], bytes);
                }
            } else {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    kt.gf16_mul(q_tmp4[j], c3[j], kUj[j], bytes);
                }
            }
        }

        if (n_s8 > 0u) {
            uint8_t* out_s8[8] = {c1[0], c1[1], c1[2], c1[3], c3[0], c3[1], c3[2], c3[3]};
            kt.gf8_matvec(mat_s8, 8u, n_s8, in_s8, out_s8, bytes, false);
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint16_t k1u = static_cast<uint16_t>(1u ^ kUj[j]);
                kt.gf16_muladd(out_p47[j], c1[j], k1u, bytes);
                if (has_hi) {
                    kt.gf16_muladd(q_tmp4[j], c3[j], k1u, bytes);
                } else {
                    kt.gf16_mul(q_tmp4[j], c3[j], k1u, bytes);
                }
            }
            has_hi = true;
        }

        if (has_hi) {
            for (uint32_t j = 0u; j < 4u; ++j) {
                moore_mul_vg16_add_split(kt, out_p47[j], q_tmp4[j], kGj[j], bytes, is_gf256_layout);
            }
        }
        moore_bfly4_gf16_inplace(kt, out_p47, c1, bytes);
    } else {
        /* Compact 10-strip fallback for tiny workspaces. */
        bool has_hi = (n45 > 0u || n67 > 0u);
        if (n45 > 0u) {
            kt.gf8_matvec(&mat_45[4u * n45], 4u, n45, in_45, q_tmp4, bytes, false);
        }
        if (n67 > 0u) {
            kt.gf8_matvec(&mat_67[4u * n67], 4u, n67, in_67, out_p47, bytes, false);
            if (n45 > 0u) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    kt.gf16_muladd(q_tmp4[j], out_p47[j], kUj[j], bytes);
                }
            } else {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    kt.gf16_mul(q_tmp4[j], out_p47[j], kUj[j], bytes);
                }
            }
        }
        if (n_s8 > 0u) {
            kt.gf8_matvec(&mat_s8[4u * n_s8], 4u, n_s8, in_s8, out_p47, bytes, false);
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint16_t k1u = static_cast<uint16_t>(1u ^ kUj[j]);
                if (has_hi) {
                    kt.gf16_muladd(q_tmp4[j], out_p47[j], k1u, bytes);
                } else {
                    kt.gf16_mul(q_tmp4[j], out_p47[j], k1u, bytes);
                }
            }
            has_hi = true;
        }

        bool has_0 = false;
        if (n01 > 0u) {
            kt.gf8_matvec(mat_01, 4u, n01, in_01, out_p47, bytes, false);
            has_0 = true;
        }
        if (n45 > 0u) {
            kt.gf8_matvec(mat_45, 4u, n45, in_45, out_p47, bytes, has_0);
            has_0 = true;
        }
        if (!has_0) {
            for (uint32_t j = 0u; j < 4u; ++j) {
                std::memset(out_p47[j], 0, bytes);
            }
        }
        if (has_hi) {
            for (uint32_t j = 0u; j < 4u; ++j) {
                moore_mul_vg16_add_split(kt, out_p47[j], q_tmp4[j], kGj[j], bytes, is_gf256_layout);
            }
        }

        bool has_1 = false;
        if (n23 > 0u) {
            kt.gf8_matvec(mat_23, 4u, n23, in_23, q_tmp4, bytes, false);
            has_1 = true;
        }
        if (n67 > 0u) {
            kt.gf8_matvec(mat_67, 4u, n67, in_67, q_tmp4, bytes, has_1);
            has_1 = true;
        }
        if (has_1) {
            for (uint32_t j = 0u; j < 4u; ++j) {
                kt.gf16_muladd(out_p47[j], q_tmp4[j], kUj[j], bytes);
            }
        }
        if (n_s8 > 0u) {
            kt.gf8_matvec(mat_s8, 4u, n_s8, in_s8, q_tmp4, bytes, false);
            for (uint32_t j = 0u; j < 4u; ++j) {
                kt.gf16_muladd(out_p47[j], q_tmp4[j], static_cast<uint16_t>(1u ^ kUj[j]), bytes);
            }
        }

        moore_bfly4_gf16_inplace(kt, out_p47, tmp2, bytes);
    }

    /* Direct A64 group-0 XOR terms. */
    if (is_a64) {
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint8_t* xsrcs[2];
            std::size_t xcnt = 0u;
            if (a64_g0_p47[p] != nullptr) {
                xsrcs[xcnt++] = a64_g0_p47[p];
            }
            if (a64_d0_ptr != nullptr) {
                xsrcs[xcnt++] = a64_d0_ptr;
            }
            if (xcnt == 1u) {
                kt.xor_acc(out_p47[p], xsrcs[0], bytes);
            } else if (xcnt == 2u) {
                kt.xor_multi_region(out_p47[p], xsrcs, 2u, bytes, true);
            }
        }
    }
}

void fast_gf32_tr_rawb_strip(
    const KernelTable&   kt,
    bool                 is_a64,
    bool                 is_gf256_layout,
    const uint8_t* const slot_ptrs[9],
    uint8_t*             out,
    uint8_t*             tmp3[3],
    std::size_t          bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    if (kt.isa == LYNX_ISA_AVX512_GFNI) {
        static const uint32_t kB8[9] = {
            0x00000001u, 0x00000012u, 0x00000100u, 0x00001200u,
            0x00010000u, 0x00120000u, 0x01000000u, 0x12000000u, 0x13131313u
        };
        const uint32_t num_s = is_a64 ? 9u : 8u;
        const uint8_t* in_p[9];
        uint32_t c_p[9];
        std::size_t cnt = 0u;
        for (uint32_t s = 0u; s < num_s; ++s) {
            if (slot_ptrs[s] != nullptr) {
                in_p[cnt] = slot_ptrs[s];
                c_p[cnt]  = kB8[s];
                ++cnt;
            }
        }
        if (cnt == 0u) {
            std::memset(out, 0, bytes);
            return;
        }
        const std::size_t full_b = bytes & ~std::size_t(4095u);
        if (full_b > 0u) {
            const std::size_t plane_b = is_gf256_layout ? 256u : 2048u;
            const std::size_t n_blk   = full_b / (2u * plane_b);
            kt.gf32_split_matvec(c_p, 1u, cnt, in_p, &out, plane_b, n_blk, false);
        }
        const std::size_t rem = bytes - full_b;
        if (rem > 0u) {
            const std::size_t plane_b = is_gf256_layout ? (rem / 16u) : (rem / 2u);
            const std::size_t n_blk   = is_gf256_layout ? 8u : 1u;
            if (plane_b >= 128u) {
                const uint8_t* in_t[9];
                for (std::size_t i = 0u; i < cnt; ++i) {
                    in_t[i] = in_p[i] + full_b;
                }
                uint8_t* out_t = out + full_b;
                kt.gf32_split_matvec(c_p, 1u, cnt, in_t, &out_t, plane_b, n_blk, false);
            } else {
                const uint8_t* tail_ptrs[9] = {};
                for (uint32_t s = 0u; s < num_s; ++s) {
                    tail_ptrs[s] = (slot_ptrs[s] != nullptr) ? (slot_ptrs[s] + full_b) : nullptr;
                }
                fast_gf32_tr_rawb_fallback(kt, is_a64, is_gf256_layout, tail_ptrs, out + full_b, tmp3, rem);
            }
        }
        return;
    }
    fast_gf32_tr_rawb_fallback(kt, is_a64, is_gf256_layout, slot_ptrs, out, tmp3, bytes);
}

void fast_gf32_row1_field_split(
    const KernelTable&    kt,
    const uint32_t*       coeffs,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t*              dst,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    if (bytes == 0u) {
        return;
    }
    bool acc = accumulate;
    for (std::size_t col0 = 0u; col0 < cols; col0 += 80u) {
        const std::size_t col_end = (cols - col0 < 80u) ? cols : (col0 + 80u);
        const uint8_t* sub_in[80];
        uint8_t        u_idx[80];
        uint8_t        f8_idx[80];
        uint8_t        f8_c[80];
        uint8_t        f16_idx[80];
        uint16_t       f16_c[80];
        uint8_t        f32_idx[80];
        uint32_t       f32_c[80];
        std::size_t nu = 0u, n8 = 0u, n16 = 0u, n32 = 0u;

        for (std::size_t i = col0; i < col_end; ++i) {
            const uint32_t c = coeffs[i];
            if (c == 0u || inputs[i] == nullptr) {
                continue;
            }
            const uint8_t rel = static_cast<uint8_t>(i - col0);
            if (c == 1u) {
                u_idx[nu++] = rel;
            } else if (c < 256u) {
                f8_idx[n8] = rel;
                f8_c[n8]   = static_cast<uint8_t>(c);
                ++n8;
            } else if (c < 65536u) {
                f16_idx[n16] = rel;
                f16_c[n16]   = static_cast<uint16_t>(c);
                ++n16;
            } else {
                f32_idx[n32] = rel;
                f32_c[n32]   = c;
                ++n32;
            }
        }

        if (nu > 0u) {
            for (std::size_t k = 0u; k < nu; ++k) {
                sub_in[k] = inputs[col0 + u_idx[k]];
            }
            kt.xor_multi_region(dst, sub_in, nu, bytes, acc);
            acc = true;
        }
        if (n8 > 0u) {
            for (std::size_t k = 0u; k < n8; ++k) {
                sub_in[k] = inputs[col0 + f8_idx[k]];
            }
            if (kt.isa == LYNX_ISA_AVX512_GFNI || kt.isa == LYNX_ISA_NEON || n8 <= 2u) {
                kt.gf8_lincomb(dst, sub_in, f8_c, n8, bytes, acc);
            } else {
                std::size_t s0 = 0u;
                if (!acc) {
                    kt.gf8_mul(dst, sub_in[0], f8_c[0], bytes);
                    s0 = 1u;
                }
                for (std::size_t k = s0; k < n8; ++k) {
                    kt.gf8_muladd(dst, sub_in[k], f8_c[k], bytes);
                }
            }
            acc = true;
        }
        if (n16 > 0u) {
            for (std::size_t k = 0u; k < n16; ++k) {
                sub_in[k] = inputs[col0 + f16_idx[k]];
            }
            if (kt.isa == LYNX_ISA_AVX512_GFNI) {
                kt.gf16_matvec(f16_c, 1u, n16, sub_in, &dst, bytes, acc);
            } else {
                std::size_t s0 = 0u;
                if (!acc) {
                    kt.gf16_mul(dst, sub_in[0], f16_c[0], bytes);
                    s0 = 1u;
                }
                for (std::size_t k = s0; k < n16; ++k) {
                    kt.gf16_muladd(dst, sub_in[k], f16_c[k], bytes);
                }
            }
            acc = true;
        }
        if (n32 > 0u) {
            for (std::size_t k = 0u; k < n32; ++k) {
                sub_in[k] = inputs[col0 + f32_idx[k]];
            }
            bulk_gf32_matvec_le80(kt, f32_c, 1u, n32, sub_in, &dst, bytes, acc);
            acc = true;
        }
    }
    if (!acc) {
        std::memset(dst, 0, bytes);
    }
}

void moore32_group_eval_strip(
    const KernelTable&   kt,
    bool                 is_a32,
    const uint8_t* const grp_ptrs[4][9],
    uint8_t*             out_p4[4],
    uint8_t*             out_l4[4],
    uint8_t*             q_hi4[4],
    uint8_t*             eo4[4],
    uint8_t* const*      eo16,
    std::size_t          bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    const uint8_t (*const gmat)[9] = is_a32 ? kMoore32GmatA32 : kMoore32GmatD32;
    const uint8_t (*const ag)[4]   = is_a32 ? kMoore32AgA32   : kMoore32AgD32;
    const uint32_t num_s = is_a32 ? 9u : 8u;
    static const uint16_t kUj[4] = {0x0100u, 0x018au, 0x0101u, 0x018bu};

    if (eo16 != nullptr) {
        uint32_t act_g[4];
        std::size_t n_ag = 0u;
        for (uint32_t g = 0u; g < 4u; ++g) {
            const uint8_t* gin[9];
            uint8_t gm_act[4 * 9];
            std::size_t cnt = 0u;
            for (uint32_t s = 0u; s < num_s; ++s) {
                if (grp_ptrs[g][s] != nullptr) {
                    gin[cnt] = grp_ptrs[g][s];
                    /* L7: Exploit 0x12 ^ 0x13 == 1 (D32: 104->76, A32: 110->84 GF8 muls) */
                    gm_act[0u * 9u + cnt] = gmat[0][s];
                    gm_act[1u * 9u + cnt] = gmat[1][s];
                    gm_act[2u * 9u + cnt] = static_cast<uint8_t>(gmat[0][s] ^ gmat[2][s]);
                    gm_act[3u * 9u + cnt] = static_cast<uint8_t>(gmat[1][s] ^ gmat[3][s]);
                    ++cnt;
                }
            }
            if (cnt == 0u) {
                if (out_l4 != nullptr && out_l4[g] != nullptr) {
                    std::memset(out_l4[g], 0, bytes);
                }
                continue;
            }
            for (uint32_t r = 1u; r < 4u; ++r) {
                std::memmove(&gm_act[r * cnt], &gm_act[r * 9u], cnt);
            }
            uint8_t* g_eo[4] = {
                eo16[4u * g + 0u], eo16[4u * g + 1u], eo16[4u * g + 2u], eo16[4u * g + 3u]
            };
            kt.gf8_matvec(gm_act, 4u, cnt, gin, g_eo, bytes, false);
            kt.xor_acc(g_eo[2], g_eo[0], bytes);
            kt.xor_acc(g_eo[3], g_eo[1], bytes);
            if (out_l4 != nullptr && out_l4[g] != nullptr) {
                std::memcpy(out_l4[g], g_eo[0], bytes);
                kt.gf16_muladd(out_l4[g], g_eo[1], 0x0100u, bytes);
            }
            act_g[n_ag++] = g;
        }
        if (n_ag == 0u) {
            for (uint32_t j = 0u; j < 4u; ++j) {
                std::memset(out_p4[j], 0, bytes);
            }
            return;
        }
        uint8_t m_ev[2 * 4];
        uint8_t m_od[2 * 4];
        const uint8_t* in_elo[4];
        const uint8_t* in_ehi[4];
        const uint8_t* in_olo[4];
        const uint8_t* in_ohi[4];
        for (std::size_t i = 0u; i < n_ag; ++i) {
            const uint32_t g = act_g[i];
            m_ev[0u * n_ag + i] = ag[g][0];
            m_ev[1u * n_ag + i] = ag[g][2];
            m_od[0u * n_ag + i] = ag[g][1];
            m_od[1u * n_ag + i] = ag[g][3];
            in_elo[i] = eo16[4u * g + 0u];
            in_ehi[i] = eo16[4u * g + 1u];
            in_olo[i] = eo16[4u * g + 2u];
            in_ohi[i] = eo16[4u * g + 3u];
        }
        uint8_t* out_ev[2] = {out_p4[0], out_p4[2]};
        uint8_t* q_ev[2]   = {q_hi4[0],  q_hi4[2]};
        uint8_t* out_od[2] = {out_p4[1], out_p4[3]};
        uint8_t* q_od[2]   = {q_hi4[1],  q_hi4[3]};
        kt.gf8_matvec(m_ev, 2u, n_ag, in_elo, out_ev, bytes, false);
        kt.gf8_matvec(m_ev, 2u, n_ag, in_ehi, q_ev,   bytes, false);
        kt.gf8_matvec(m_od, 2u, n_ag, in_olo, out_od, bytes, false);
        kt.gf8_matvec(m_od, 2u, n_ag, in_ohi, q_od,   bytes, false);
        for (uint32_t j = 0u; j < 4u; ++j) {
            kt.gf16_muladd(out_p4[j], q_hi4[j], kUj[j], bytes);
        }
        uint8_t* tmp2[2] = {eo16[0], eo16[1]};
        moore_bfly4_gf16_inplace(kt, out_p4, tmp2, bytes);
        return;
    }

    bool has_any = false;
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint8_t* gin[9];
        uint8_t gm_act[4 * 9];
        std::size_t cnt = 0u;
        for (uint32_t s = 0u; s < num_s; ++s) {
            if (grp_ptrs[g][s] != nullptr) {
                gin[cnt] = grp_ptrs[g][s];
                gm_act[0u * 9u + cnt] = gmat[0][s];
                gm_act[1u * 9u + cnt] = gmat[1][s];
                gm_act[2u * 9u + cnt] = static_cast<uint8_t>(gmat[0][s] ^ gmat[2][s]);
                gm_act[3u * 9u + cnt] = static_cast<uint8_t>(gmat[1][s] ^ gmat[3][s]);
                ++cnt;
            }
        }
        if (cnt == 0u) {
            if (out_l4 != nullptr && out_l4[g] != nullptr) {
                std::memset(out_l4[g], 0, bytes);
            }
            continue;
        }
        for (uint32_t r = 1u; r < 4u; ++r) {
            std::memmove(&gm_act[r * cnt], &gm_act[r * 9u], cnt);
        }
        kt.gf8_matvec(gm_act, 4u, cnt, gin, eo4, bytes, false);
        kt.xor_acc(eo4[2], eo4[0], bytes);
        kt.xor_acc(eo4[3], eo4[1], bytes);
        if (out_l4 != nullptr && out_l4[g] != nullptr) {
            std::memcpy(out_l4[g], eo4[0], bytes);
            kt.gf16_muladd(out_l4[g], eo4[1], 0x0100u, bytes);
        }
        /* Accumulate group g's {E_lo, E_hi, O_lo, O_hi} into R[0..3] (out_p4) and Q_hi[0..3] (q_hi4). */
        gf8_acc_scaled(kt, out_p4[0], eo4[0], ag[g][0], bytes, has_any);
        gf8_acc_scaled(kt, out_p4[2], eo4[0], ag[g][2], bytes, has_any);
        gf8_acc_scaled(kt, q_hi4[0],  eo4[1], ag[g][0], bytes, has_any);
        gf8_acc_scaled(kt, q_hi4[2],  eo4[1], ag[g][2], bytes, has_any);
        gf8_acc_scaled(kt, out_p4[1], eo4[2], ag[g][1], bytes, has_any);
        gf8_acc_scaled(kt, out_p4[3], eo4[2], ag[g][3], bytes, has_any);
        gf8_acc_scaled(kt, q_hi4[1],  eo4[3], ag[g][1], bytes, has_any);
        gf8_acc_scaled(kt, q_hi4[3],  eo4[3], ag[g][3], bytes, has_any);
        has_any = true;
    }

    if (!has_any) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            std::memset(out_p4[j], 0, bytes);
        }
        return;
    }

    for (uint32_t j = 0u; j < 4u; ++j) {
        kt.gf16_muladd(out_p4[j], q_hi4[j], kUj[j], bytes);
    }
    moore_bfly4_gf16_inplace(kt, out_p4, eo4, bytes);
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
