// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Track C1 7-ISA SIMD Backend for Profiles 211 (F2_255), 212 (F2_257),
// and 213 (F2_4369), featuring the exact 5,683-mul Rader-Zeta Short-Karatsuba
// 257-point DFT over Artin-Schreier GF(2^16) packed 2-byte [lo, hi] strips.
//
// Strictly BASELINE TU (literal 0 SIMD, 0 .init_array, 0 COMDAT/weak FUNC):
// all bulk GF(2^8), GF(2^16), and XOR operations route through frozen A1 KernelTable.

#ifndef LYNX_ENFORCE_BASELINE_TU
#  define LYNX_ENFORCE_BASELINE_TU 1
#endif

#include "cyclic_simd_internal.hpp"

#include <string.h>

namespace lynx {
namespace cyclic {
namespace detail {

namespace {

static constexpr size_t kDft257WorkStrips = 897u; // A[256] + C[256] + in0[1] + kara[384]
static constexpr size_t kF2RepairChunk255  = 256u;
static constexpr size_t kF2RepairChunk4369 = 64u;

inline bool bit_test(const uint64_t* words, uint32_t idx) noexcept {
    return ((words[idx >> 6u] >> (idx & 63u)) & uint64_t{1u}) != 0u;
}

inline size_t align64(size_t n) noexcept {
    return (n + 63u) & ~size_t{63u};
}

constexpr uint8_t f2_gf8_mul_ce(uint8_t a, uint8_t b) noexcept {
    uint8_t p = 0u;
    uint8_t aa = a;
    uint8_t bb = b;
    for (int i = 0; i < 8; ++i) {
        if ((bb & 1u) != 0u) {
            p = static_cast<uint8_t>(p ^ aa);
        }
        const uint8_t hi = static_cast<uint8_t>(aa & 0x80u);
        aa = static_cast<uint8_t>(aa << 1u);
        if (hi != 0u) {
            aa = static_cast<uint8_t>(aa ^ 0x1Bu);
        }
        bb = static_cast<uint8_t>(bb >> 1u);
    }
    return p;
}

constexpr uint8_t f2_gf8_pow_ce(uint8_t a, uint32_t e) noexcept {
    uint8_t res = 1u;
    uint8_t base = a;
    uint32_t exp = e;
    while (exp > 0u) {
        if ((exp & 1u) != 0u) {
            res = f2_gf8_mul_ce(res, base);
        }
        base = f2_gf8_mul_ce(base, base);
        exp >>= 1u;
    }
    return res;
}

constexpr uint16_t f2_gf16_mul_ce(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(b >> 8u);
    const uint8_t p0 = f2_gf8_mul_ce(a0, b0);
    const uint8_t p1 = f2_gf8_mul_ce(a1, b1);
    const uint8_t p2 = f2_gf8_mul_ce(static_cast<uint8_t>(a0 ^ a1),
                                     static_cast<uint8_t>(b0 ^ b1));
    const uint8_t c0 = static_cast<uint8_t>(p0 ^ f2_gf8_mul_ce(kGf16Beta, p1));
    const uint8_t c1 = static_cast<uint8_t>(p2 ^ p0);
    return static_cast<uint16_t>(static_cast<uint16_t>(c0) |
                                 (static_cast<uint16_t>(c1) << 8u));
}

constexpr uint16_t f2_gf16_pow_ce(uint16_t a, uint32_t e) noexcept {
    uint16_t res = 1u;
    uint16_t base = a;
    uint32_t exp = e;
    while (exp > 0u) {
        if ((exp & 1u) != 0u) {
            res = f2_gf16_mul_ce(res, base);
        }
        base = f2_gf16_mul_ce(base, base);
        exp >>= 1u;
    }
    return res;
}

struct F2SimdConstTables {
    uint8_t  g17_pow[16];
    uint8_t  g17_inv[16];
    uint16_t g257_pow[256];
    uint16_t g257_inv[256];
    uint8_t  w3;
    uint8_t  w5_zeta[4];
    uint16_t w257_zeta[256];
};

constexpr F2SimdConstTables make_f2_const_tables() noexcept {
    F2SimdConstTables t{};
    uint32_t c17 = 1u;
    for (uint32_t k = 0u; k < 16u; ++k) {
        t.g17_pow[k] = static_cast<uint8_t>(c17);
        c17 = (c17 * 3u) % 17u;
    }
    for (uint32_t m = 0u; m < 16u; ++m) {
        t.g17_inv[m] = t.g17_pow[(16u - m) & 15u];
    }

    uint32_t c257 = 1u;
    for (uint32_t k = 0u; k < 256u; ++k) {
        t.g257_pow[k] = static_cast<uint16_t>(c257);
        c257 = (c257 * 3u) % 257u;
    }
    for (uint32_t m = 0u; m < 256u; ++m) {
        t.g257_inv[m] = t.g257_pow[(256u - m) & 255u];
    }

    t.w3 = f2_gf8_pow_ce(kGf8Gamma, 85u);
    const uint8_t b0 = f2_gf8_pow_ce(kGf8Gamma, 51u);
    const uint8_t b1 = f2_gf8_pow_ce(kGf8Gamma, 102u);
    const uint8_t b2 = f2_gf8_pow_ce(kGf8Gamma, 204u);
    const uint8_t b3 = f2_gf8_pow_ce(kGf8Gamma, 153u);
    t.w5_zeta[0] = static_cast<uint8_t>(b0 ^ b1 ^ b2 ^ b3);
    t.w5_zeta[1] = static_cast<uint8_t>(b1 ^ b3);
    t.w5_zeta[2] = static_cast<uint8_t>(b2 ^ b3);
    t.w5_zeta[3] = b3;

    for (uint32_t m = 0u; m < 256u; ++m) {
        t.w257_zeta[m] = f2_gf16_pow_ce(kGf16W257, t.g257_pow[m]);
    }
    for (uint32_t bit = 0u; bit < 8u; ++bit) {
        const uint32_t step = 1u << bit;
        for (uint32_t i = 0u; i < 256u; ++i) {
            if ((i & step) == 0u) {
                t.w257_zeta[i] = static_cast<uint16_t>(t.w257_zeta[i] ^ t.w257_zeta[i | step]);
            }
        }
    }
    return t;
}

constexpr F2SimdConstTables kF2Tbl = make_f2_const_tables();
static_assert(kF2Tbl.w257_zeta[0] == 1u, "W257 Zeta DC term must equal 1");

inline size_t f2_dec_strip_bytes(const F2Plan& plan) noexcept {
    if (plan.p == 4369u) {
        if (plan.r <= 32u) return 32u;
        if (plan.r <= 64u) return 16u;
        return 8u;
    }
    if (plan.r <= 32u) return 64u;
    if (plan.r <= 64u) return 32u;
    return 16u;
}

// ============================================================================
// Strip-Batched Zeta Transforms & Short-Karatsuba Polynomial Products
// ============================================================================

void zeta_strip(const lynx_internal::KernelTable& kt,
                uint8_t*                          arr,
                uint32_t                          n_bits,
                size_t                            len,
                size_t                            stride) noexcept {
    const uint32_t n = uint32_t{1u} << n_bits;
    for (uint32_t bit = 0u; bit < n_bits; ++bit) {
        const uint32_t step = uint32_t{1u} << bit;
        for (uint32_t i = 0u; i < n; ++i) {
            if ((i & step) == 0u) {
                kt.xor_acc(arr + static_cast<size_t>(i) * stride,
                           arr + static_cast<size_t>(i | step) * stride,
                           len);
            }
        }
    }
}

// Exact pruned Short-Karatsuba & Full-Karatsuba over GF(2^16) packed 2-byte strips.
// `n` is a power of 2 <= 256.
// `tmp` requires <= 3 * n strips for full_kara(n), <= 381 strips for short_kara(256).
void full_kara_gf16_strip(const lynx_internal::KernelTable& kt,
                          const uint8_t*                    A,
                          const uint16_t*                   W,
                          uint8_t*                          out,
                          uint32_t                          n,
                          size_t                            len,
                          size_t                            stride,
                          uint8_t*                          tmp,
                          uint32_t*                         mul_count) noexcept {
    if (n == 1u) {
        const uint16_t w0 = W[0];
        if (w0 == 0u) {
            memset(out, 0, len);
        } else if (w0 == 1u) {
            memcpy(out, A, len);
        } else {
            kt.gf16_mul(out, A, w0, len);
            if (mul_count != nullptr) {
                ++(*mul_count);
            }
        }
        memset(out + stride, 0, len);
        return;
    }

    uint16_t any_w = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        any_w = static_cast<uint16_t>(any_w | W[i]);
    }
    if (any_w == 0u) {
        for (uint32_t i = 0u; i < 2u * n; ++i) {
            memset(out + static_cast<size_t>(i) * stride, 0, len);
        }
        return;
    }

    const uint32_t h = n >> 1u;
    const uint8_t* A0 = A;
    const uint8_t* A1 = A + static_cast<size_t>(h) * stride;
    const uint16_t* W0 = W;
    const uint16_t* W1 = W + h;

    full_kara_gf16_strip(kt, A0, W0, out, h, len, stride, tmp, mul_count);
    full_kara_gf16_strip(kt, A1, W1, out + static_cast<size_t>(n) * stride, h, len, stride, tmp, mul_count);

    uint8_t* A01 = tmp;
    uint8_t* P2  = tmp + static_cast<size_t>(h) * stride;
    uint8_t* sub = tmp + static_cast<size_t>(h + n) * stride;
    uint16_t W01[128];
    for (uint32_t i = 0u; i < h; ++i) {
        kt.xor_diff(A0 + static_cast<size_t>(i) * stride,
                    A1 + static_cast<size_t>(i) * stride,
                    A01 + static_cast<size_t>(i) * stride,
                    len);
        W01[i] = static_cast<uint16_t>(W0[i] ^ W1[i]);
    }

    full_kara_gf16_strip(kt, A01, W01, P2, h, len, stride, sub, mul_count);

    for (uint32_t i = 0u; i < n; ++i) {
        uint8_t* p2i = P2 + static_cast<size_t>(i) * stride;
        kt.xor_acc(p2i, out + static_cast<size_t>(i) * stride, len);
        kt.xor_acc(p2i, out + static_cast<size_t>(n + i) * stride, len);
    }
    for (uint32_t i = 0u; i < n; ++i) {
        kt.xor_acc(out + static_cast<size_t>(h + i) * stride,
                   P2 + static_cast<size_t>(i) * stride,
                   len);
    }
}

void short_kara_gf16_strip(const lynx_internal::KernelTable& kt,
                           const uint8_t*                    A,
                           const uint16_t*                   W,
                           uint8_t*                          out,
                           uint32_t                          n,
                           size_t                            len,
                           size_t                            stride,
                           uint8_t*                          tmp,
                           uint32_t*                         mul_count) noexcept {
    if (n == 1u) {
        const uint16_t w0 = W[0];
        if (w0 == 0u) {
            memset(out, 0, len);
        } else if (w0 == 1u) {
            memcpy(out, A, len);
        } else {
            kt.gf16_mul(out, A, w0, len);
            if (mul_count != nullptr) {
                ++(*mul_count);
            }
        }
        return;
    }

    uint16_t any_w = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        any_w = static_cast<uint16_t>(any_w | W[i]);
    }
    if (any_w == 0u) {
        for (uint32_t i = 0u; i < n; ++i) {
            memset(out + static_cast<size_t>(i) * stride, 0, len);
        }
        return;
    }

    const uint32_t h = n >> 1u;
    const uint8_t* A0 = A;
    const uint8_t* A1 = A + static_cast<size_t>(h) * stride;
    const uint16_t* W0 = W;
    const uint16_t* W1 = W + h;

    // A0 * W0 fits directly into out[0..n-1] (degree < n - 1).
    full_kara_gf16_strip(kt, A0, W0, out, h, len, stride, tmp, mul_count);

    uint8_t* T   = tmp;
    uint8_t* sub = tmp + static_cast<size_t>(h) * stride;

    short_kara_gf16_strip(kt, A0, W1, T, h, len, stride, sub, mul_count);
    for (uint32_t i = 0u; i < h; ++i) {
        kt.xor_acc(out + static_cast<size_t>(h + i) * stride,
                   T + static_cast<size_t>(i) * stride,
                   len);
    }

    short_kara_gf16_strip(kt, A1, W0, T, h, len, stride, sub, mul_count);
    for (uint32_t i = 0u; i < h; ++i) {
        kt.xor_acc(out + static_cast<size_t>(h + i) * stride,
                   T + static_cast<size_t>(i) * stride,
                   len);
    }
}

// Exact pruned Short-Karatsuba over GF(2^8) for dft17_gf8 (n <= 16).
void full_kara_gf8_strip(const lynx_internal::KernelTable& kt,
                         const uint8_t*                    A,
                         const uint8_t*                    W,
                         uint8_t*                          out,
                         uint32_t                          n,
                         size_t                            len,
                         size_t                            stride,
                         uint8_t*                          tmp) noexcept {
    if (n == 1u) {
        const uint8_t w0 = W[0];
        if (w0 == 0u) {
            memset(out, 0, len);
        } else if (w0 == 1u) {
            memcpy(out, A, len);
        } else {
            kt.gf8_mul(out, A, w0, len);
        }
        memset(out + stride, 0, len);
        return;
    }

    uint8_t any_w = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        any_w = static_cast<uint8_t>(any_w | W[i]);
    }
    if (any_w == 0u) {
        for (uint32_t i = 0u; i < 2u * n; ++i) {
            memset(out + static_cast<size_t>(i) * stride, 0, len);
        }
        return;
    }

    const uint32_t h = n >> 1u;
    const uint8_t* A0 = A;
    const uint8_t* A1 = A + static_cast<size_t>(h) * stride;
    const uint8_t* W0 = W;
    const uint8_t* W1 = W + h;

    full_kara_gf8_strip(kt, A0, W0, out, h, len, stride, tmp);
    full_kara_gf8_strip(kt, A1, W1, out + static_cast<size_t>(n) * stride, h, len, stride, tmp);

    uint8_t* A01 = tmp;
    uint8_t* P2  = tmp + static_cast<size_t>(h) * stride;
    uint8_t* sub = tmp + static_cast<size_t>(h + n) * stride;
    uint8_t W01[8];
    for (uint32_t i = 0u; i < h; ++i) {
        kt.xor_diff(A0 + static_cast<size_t>(i) * stride,
                    A1 + static_cast<size_t>(i) * stride,
                    A01 + static_cast<size_t>(i) * stride,
                    len);
        W01[i] = static_cast<uint8_t>(W0[i] ^ W1[i]);
    }

    full_kara_gf8_strip(kt, A01, W01, P2, h, len, stride, sub);

    for (uint32_t i = 0u; i < n; ++i) {
        uint8_t* p2i = P2 + static_cast<size_t>(i) * stride;
        kt.xor_acc(p2i, out + static_cast<size_t>(i) * stride, len);
        kt.xor_acc(p2i, out + static_cast<size_t>(n + i) * stride, len);
    }
    for (uint32_t i = 0u; i < n; ++i) {
        kt.xor_acc(out + static_cast<size_t>(h + i) * stride,
                   P2 + static_cast<size_t>(i) * stride,
                   len);
    }
}

void short_kara_gf8_strip(const lynx_internal::KernelTable& kt,
                          const uint8_t*                    A,
                          const uint8_t*                    W,
                          uint8_t*                          out,
                          uint32_t                          n,
                          size_t                            len,
                          size_t                            stride,
                          uint8_t*                          tmp) noexcept {
    if (n == 1u) {
        const uint8_t w0 = W[0];
        if (w0 == 0u) {
            memset(out, 0, len);
        } else if (w0 == 1u) {
            memcpy(out, A, len);
        } else {
            kt.gf8_mul(out, A, w0, len);
        }
        return;
    }

    uint8_t any_w = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        any_w = static_cast<uint8_t>(any_w | W[i]);
    }
    if (any_w == 0u) {
        for (uint32_t i = 0u; i < n; ++i) {
            memset(out + static_cast<size_t>(i) * stride, 0, len);
        }
        return;
    }

    const uint32_t h = n >> 1u;
    const uint8_t* A0 = A;
    const uint8_t* A1 = A + static_cast<size_t>(h) * stride;
    const uint8_t* W0 = W;
    const uint8_t* W1 = W + h;

    full_kara_gf8_strip(kt, A0, W0, out, h, len, stride, tmp);

    uint8_t* T   = tmp;
    uint8_t* sub = tmp + static_cast<size_t>(h) * stride;

    short_kara_gf8_strip(kt, A0, W1, T, h, len, stride, sub);
    for (uint32_t i = 0u; i < h; ++i) {
        kt.xor_acc(out + static_cast<size_t>(h + i) * stride,
                   T + static_cast<size_t>(i) * stride,
                   len);
    }

    short_kara_gf8_strip(kt, A1, W0, T, h, len, stride, sub);
    for (uint32_t i = 0u; i < h; ++i) {
        kt.xor_acc(out + static_cast<size_t>(h + i) * stride,
                   T + static_cast<size_t>(i) * stride,
                   len);
    }
}

// ============================================================================
// Strip-Batched Prime / Composite DFTs (3, 5, 17, 255, 257, 4369)
// ============================================================================

void dft3_gf8_strip(const lynx_internal::KernelTable& kt,
                    const uint8_t* x0,
                    const uint8_t* x1,
                    const uint8_t* x2,
                    uint8_t*       y0,
                    uint8_t*       y1,
                    uint8_t*       y2,
                    size_t         len,
                    uint8_t*       s_tmp,
                    uint8_t*       t_tmp) noexcept {
    kt.xor_diff(x1, x2, s_tmp, len);
    kt.xor_diff(x0, s_tmp, y0, len);
    kt.xor_diff(x0, x2, t_tmp, len);
    kt.gf8_mul(y1, s_tmp, kF2Tbl.w3, len);
    kt.xor_acc(y1, t_tmp, len);
    kt.xor_diff(y1, s_tmp, y2, len);
}

void dft5_gf8_strip(const lynx_internal::KernelTable& kt,
                    const uint8_t* const x[5],
                    uint8_t* const       y[5],
                    size_t               len,
                    uint8_t*             tmp,
                    size_t               stride) noexcept {
    const uint8_t* a0 = x[1];
    const uint8_t* a1 = x[3];
    const uint8_t* a2 = x[4];
    const uint8_t* a3 = x[2];

    uint8_t* a02 = tmp + 0u * stride;
    uint8_t* A1  = tmp + 1u * stride;
    uint8_t* A0  = tmp + 2u * stride;
    uint8_t* A2  = tmp + 3u * stride;
    uint8_t* A01 = tmp + 4u * stride;
    uint8_t* p0  = tmp + 5u * stride;
    uint8_t* p1  = tmp + 6u * stride;
    uint8_t* p2  = tmp + 7u * stride;
    uint8_t* p3  = tmp + 8u * stride;
    uint8_t* p4  = tmp + 9u * stride;
    uint8_t* C1  = tmp + 10u * stride;
    uint8_t* C2  = tmp + 11u * stride;

    kt.xor_diff(a0, a2, a02, len);
    kt.xor_diff(a1, a3, A1, len);
    kt.xor_diff(a02, A1, A0, len);
    kt.xor_diff(a2, a3, A2, len);
    kt.xor_diff(A0, A1, A01, len);

    const uint8_t W1 = kF2Tbl.w5_zeta[1];
    const uint8_t W2 = kF2Tbl.w5_zeta[2];
    const uint8_t W3 = kF2Tbl.w5_zeta[3];

    kt.gf8_mul(p0, A0, W1, len);
    kt.gf8_mul(p1, A1, W2, len);
    kt.gf8_mul(p2, A01, static_cast<uint8_t>(W1 ^ W2), len);
    kt.gf8_mul(p3, A0, W3, len);
    kt.gf8_mul(p4, A2, W1, len);

    kt.xor_diff(A1, p0, C1, len);
    kt.xor_diff(A2, p2, C2, len);
    kt.xor_acc(C2, p0, len);
    kt.xor_acc(C2, p1, len);

    uint8_t* C3 = y[3];
    kt.xor_diff(a3, p3, C3, len);
    kt.xor_acc(C3, p1, len);
    kt.xor_acc(C3, p4, len);
    kt.xor_acc(C3, x[0], len);

    kt.xor_diff(x[0], A0, y[0], len);
    kt.xor_diff(C1, C3, y[2], len);
    kt.xor_diff(A0, C2, a02, len);
    kt.xor_diff(a02, y[2], y[1], len);
    kt.xor_diff(C2, C3, y[4], len);
}

// `tmp` requires 57 * stride bytes (A[16] + C[16] + in0[1] + kara[24]).
void dft17_gf8_strip(const lynx_internal::KernelTable& kt,
                     const uint8_t*                    in_flat,
                     uint8_t*                          out_flat,
                     const uint8_t                     w17_z[16],
                     size_t                            len,
                     size_t                            stride,
                     uint8_t*                          tmp) noexcept {
    uint8_t* A    = tmp;
    uint8_t* C    = tmp + 16u * stride;
    uint8_t* in0  = tmp + 32u * stride;
    uint8_t* kara = tmp + 33u * stride;

    memcpy(in0, in_flat, len);
    for (uint32_t m = 0u; m < 16u; ++m) {
        memcpy(A + static_cast<size_t>(m) * stride,
               in_flat + static_cast<size_t>(kF2Tbl.g17_inv[m]) * stride,
               len);
    }
    zeta_strip(kt, A, 4u, len, stride);
    kt.xor_diff(in0, A, out_flat, len);
    short_kara_gf8_strip(kt, A, w17_z, C, 16u, len, stride, kara);
    kt.xor_acc(C + 15u * stride, in0, len);
    zeta_strip(kt, C, 4u, len, stride);
    for (uint32_t k = 0u; k < 16u; ++k) {
        memcpy(out_flat + static_cast<size_t>(kF2Tbl.g17_pow[k]) * stride,
               C + static_cast<size_t>(k) * stride,
               len);
    }
}

// `tmp` requires 57 * stride bytes (A[16] + C[16] + in0[1] + kara[24]).
void dft17_gf16_strip(const lynx_internal::KernelTable& kt,
                      const uint8_t*                    in_flat,
                      uint8_t*                          out_flat,
                      const uint16_t                    w17_z[16],
                      size_t                            len,
                      size_t                            stride,
                      uint8_t*                          tmp) noexcept {
    uint8_t* A    = tmp;
    uint8_t* C    = tmp + 16u * stride;
    uint8_t* in0  = tmp + 32u * stride;
    uint8_t* kara = tmp + 33u * stride;

    memcpy(in0, in_flat, len);
    for (uint32_t m = 0u; m < 16u; ++m) {
        memcpy(A + static_cast<size_t>(m) * stride,
               in_flat + static_cast<size_t>(kF2Tbl.g17_inv[m]) * stride,
               len);
    }
    zeta_strip(kt, A, 4u, len, stride);
    kt.xor_diff(in0, A, out_flat, len);
    short_kara_gf16_strip(kt, A, w17_z, C, 16u, len, stride, kara, nullptr);
    kt.xor_acc(C + 15u * stride, in0, len);
    zeta_strip(kt, C, 4u, len, stride);
    for (uint32_t k = 0u; k < 16u; ++k) {
        memcpy(out_flat + static_cast<size_t>(kF2Tbl.g17_pow[k]) * stride,
               C + static_cast<size_t>(k) * stride,
               len);
    }
}

// 5,683-mul Rader-Zeta Short-Karatsuba DFT-257 over GF(2^16) flat strips.
// `tmp` requires kDft257WorkStrips (897) * stride bytes.
void dft257_gf16_strip_flat(const lynx_internal::KernelTable& kt,
                            const uint8_t*                    in_flat,
                            uint8_t*                          out_flat,
                            const uint16_t                    w257_z[256],
                            size_t                            len,
                            size_t                            stride,
                            uint8_t*                          tmp,
                            uint32_t*                         mul_count) noexcept {
    uint8_t* A    = tmp;
    uint8_t* C    = tmp + 256u * stride;
    uint8_t* in0  = tmp + 512u * stride;
    uint8_t* kara = tmp + 513u * stride;

    if (mul_count != nullptr) {
        *mul_count = 0u;
    }
    memcpy(in0, in_flat, len);
    for (uint32_t m = 0u; m < 256u; ++m) {
        memcpy(A + static_cast<size_t>(m) * stride,
               in_flat + static_cast<size_t>(kF2Tbl.g257_inv[m]) * stride,
               len);
    }
    zeta_strip(kt, A, 8u, len, stride);
    kt.xor_diff(in0, A, out_flat, len);
    short_kara_gf16_strip(kt, A, w257_z, C, 256u, len, stride, kara, mul_count);
    kt.xor_acc(C + 255u * stride, in0, len);
    zeta_strip(kt, C, 8u, len, stride);
    for (uint32_t k = 0u; k < 256u; ++k) {
        memcpy(out_flat + static_cast<size_t>(kF2Tbl.g257_pow[k]) * stride,
               C + static_cast<size_t>(k) * stride,
               len);
    }
}

// `tmp` requires 336 * stride bytes (grid[255] + line[17] + sub[64]).
void dft255_gf8_strip(const F2Plan&                     plan,
                      const lynx_internal::KernelTable& kt,
                      const uint8_t*                    in_flat,
                      uint8_t*                          out_flat,
                      size_t                            len,
                      size_t                            stride,
                      uint8_t*                          tmp) noexcept {
    uint8_t* grid = tmp;                  // 255 * stride: [n1][n2][n3] = (n1*5 + n2)*17 + n3
    uint8_t* line = tmp + 255u * stride;  // 17 * stride
    uint8_t* sub  = tmp + 272u * stride;  // 64 * stride

    for (uint32_t n1 = 0u; n1 < 3u; ++n1) {
        for (uint32_t n2 = 0u; n2 < 5u; ++n2) {
            for (uint32_t n3 = 0u; n3 < 17u; ++n3) {
                const uint32_t idx = (85u * n1 + 51u * n2 + 120u * n3) % 255u;
                memcpy(grid + static_cast<size_t>((n1 * 5u + n2) * 17u + n3) * stride,
                       in_flat + static_cast<size_t>(idx) * stride,
                       len);
            }
        }
    }

    for (uint32_t n2 = 0u; n2 < 5u; ++n2) {
        for (uint32_t n3 = 0u; n3 < 17u; ++n3) {
            uint8_t* g0 = grid + static_cast<size_t>((0u * 5u + n2) * 17u + n3) * stride;
            uint8_t* g1 = grid + static_cast<size_t>((1u * 5u + n2) * 17u + n3) * stride;
            uint8_t* g2 = grid + static_cast<size_t>((2u * 5u + n2) * 17u + n3) * stride;
            dft3_gf8_strip(kt, g0, g1, g2,
                           line + 0u * stride,
                           line + 1u * stride,
                           line + 2u * stride,
                           len,
                           sub + 0u * stride,
                           sub + 1u * stride);
            memcpy(g0, line + 0u * stride, len);
            memcpy(g1, line + 1u * stride, len);
            memcpy(g2, line + 2u * stride, len);
        }
    }

    const uint8_t* x5[5];
    uint8_t* y5[5];
    for (uint32_t i = 0u; i < 5u; ++i) {
        x5[i] = line + static_cast<size_t>(i) * stride;
        y5[i] = line + static_cast<size_t>(5u + i) * stride;
    }
    for (uint32_t k1 = 0u; k1 < 3u; ++k1) {
        for (uint32_t n3 = 0u; n3 < 17u; ++n3) {
            for (uint32_t n2 = 0u; n2 < 5u; ++n2) {
                memcpy(line + static_cast<size_t>(n2) * stride,
                       grid + static_cast<size_t>((k1 * 5u + n2) * 17u + n3) * stride,
                       len);
            }
            dft5_gf8_strip(kt, x5, y5, len, sub, stride);
            for (uint32_t k2 = 0u; k2 < 5u; ++k2) {
                memcpy(grid + static_cast<size_t>((k1 * 5u + k2) * 17u + n3) * stride,
                       y5[k2],
                       len);
            }
        }
    }

    for (uint32_t k1 = 0u; k1 < 3u; ++k1) {
        for (uint32_t k2 = 0u; k2 < 5u; ++k2) {
            dft17_gf8_strip(kt,
                            grid + static_cast<size_t>((k1 * 5u + k2) * 17u) * stride,
                            line,
                            plan.w17_zeta8,
                            len, stride, sub);
            for (uint32_t k3 = 0u; k3 < 17u; ++k3) {
                const uint32_t idx = (85u * k1 + 51u * k2 + 120u * k3) % 255u;
                memcpy(out_flat + static_cast<size_t>(idx) * stride,
                       line + static_cast<size_t>(k3) * stride,
                       len);
            }
        }
    }
}

// `tmp` requires (4369 + 257 + 897) = 5523 * stride bytes.
void dft4369_gf16_strip(const F2Plan&                     plan,
                        const lynx_internal::KernelTable& kt,
                        const uint8_t*                    in_flat,
                        uint8_t*                          out_flat,
                        size_t                            len,
                        size_t                            stride,
                        uint8_t*                          tmp) noexcept {
    uint8_t* grid    = tmp;
    uint8_t* row_out = tmp + 4369u * stride;
    uint8_t* sub     = tmp + (4369u + 257u) * stride;

    for (uint32_t n1 = 0u; n1 < 17u; ++n1) {
        for (uint32_t n2 = 0u; n2 < 257u; ++n2) {
            const uint32_t idx = (2313u * n1 + 2057u * n2) % 4369u;
            memcpy(grid + static_cast<size_t>(n1 * 257u + n2) * stride,
                   in_flat + static_cast<size_t>(idx) * stride,
                   len);
        }
    }

    // 257 column 17-point DFTs (reuse row_out[0..16] as col_in, row_out[17..33] as col_out).
    uint8_t* col_in  = row_out;
    uint8_t* col_out = row_out + 17u * stride;
    for (uint32_t n2 = 0u; n2 < 257u; ++n2) {
        for (uint32_t n1 = 0u; n1 < 17u; ++n1) {
            memcpy(col_in + static_cast<size_t>(n1) * stride,
                   grid + static_cast<size_t>(n1 * 257u + n2) * stride,
                   len);
        }
        dft17_gf16_strip(kt, col_in, col_out, plan.w17_zeta16, len, stride, sub);
        for (uint32_t k1 = 0u; k1 < 17u; ++k1) {
            memcpy(grid + static_cast<size_t>(k1 * 257u + n2) * stride,
                   col_out + static_cast<size_t>(k1) * stride,
                   len);
        }
    }

    // 17 row 257-point exact 5,683-mul DFTs using canonical kF2Tbl.w257_zeta (0xF414)
    // with exact root-power permutation gather: plan.w257 = 0x203A^2057 = 0xF414^121.
    for (uint32_t k1 = 0u; k1 < 17u; ++k1) {
        dft257_gf16_strip_flat(kt,
                               grid + static_cast<size_t>(k1 * 257u) * stride,
                               row_out,
                               kF2Tbl.w257_zeta,
                               len, stride, sub, nullptr);
        for (uint32_t k2 = 0u; k2 < 257u; ++k2) {
            const uint32_t canon_k2 = (121u * k2) % 257u;
            const uint32_t idx = (2313u * k1 + 2057u * k2) % 4369u;
            memcpy(out_flat + static_cast<size_t>(idx) * stride,
                   row_out + static_cast<size_t>(canon_k2) * stride,
                   len);
        }
    }
}

void reduce_mod_phi_strip_simd(const F2Plan&                     plan,
                               const lynx_internal::KernelTable& kt,
                               uint8_t*                          poly_rows,
                               size_t                            stride,
                               size_t                            len) noexcept {
    for (int32_t d = static_cast<int32_t>(plan.p) - 1; d >= static_cast<int32_t>(plan.alpha); --d) {
        const uint8_t* hi = poly_rows + static_cast<size_t>(d) * stride;
        uint8_t any_nz = 0u;
        for (size_t i = 0u; i < len; ++i) {
            any_nz = static_cast<uint8_t>(any_nz | hi[i]);
        }
        if (any_nz == 0u) {
            continue;
        }
        const uint32_t shift = static_cast<uint32_t>(d) - plan.alpha;
        for (uint32_t wi = 0u; wi < plan.phi_words; ++wi) {
            const uint64_t bits = plan.phi_bits[wi];
            if (bits == 0u) {
                continue;
            }
            const uint32_t base = shift + wi * 64u;
            for (uint32_t b = 0u; b < 64u; ++b) {
                if (((bits >> b) & uint64_t{1u}) != 0u) {
                    kt.xor_acc(poly_rows + static_cast<size_t>(base + b) * stride, hi, len);
                }
            }
        }
    }
}

bool build_orbit_inverses8_simd(const F2Plan&   plan,
                                const uint32_t* pos,
                                uint32_t        cnt,
                                uint8_t*        inv_orbits,
                                uint8_t*        mat_work) noexcept {
    const size_t mat_stride = static_cast<size_t>(cnt) * cnt;
    uint8_t* mat  = mat_work;
    uint8_t* work = mat_work + mat_stride;
    for (uint32_t o = 0u; o < plan.num_orbits; ++o) {
        const uint32_t k0 = plan.orbit_reps[o];
        uint8_t xs[kMaxParity];
        for (uint32_t c = 0u; c < cnt; ++c) {
            xs[c] = gf8_pow(static_cast<uint8_t>(plan.omega), (k0 * pos[c]) % 255u);
            mat[c] = 1u;
        }
        for (uint32_t row = 1u; row < cnt; ++row) {
            for (uint32_t c = 0u; c < cnt; ++c) {
                mat[static_cast<size_t>(row) * cnt + c] =
                    gf8_mul(mat[static_cast<size_t>(row - 1u) * cnt + c], xs[c]);
            }
        }
        if (!gf8_mat_inv(mat, inv_orbits + static_cast<size_t>(o) * mat_stride, cnt, work)) {
            return false;
        }
    }
    return true;
}

bool build_orbit_inverses16_simd(const F2Plan&   plan,
                                 const uint32_t* pos,
                                 uint32_t        cnt,
                                 uint16_t*       inv_orbits,
                                 uint16_t*       mat_work) noexcept {
    const size_t mat_stride = static_cast<size_t>(cnt) * cnt;
    uint16_t* mat  = mat_work;
    uint16_t* work = mat_work + mat_stride;
    for (uint32_t o = 0u; o < plan.num_orbits; ++o) {
        const uint32_t k0 = plan.orbit_reps[o];
        uint16_t xs[kMaxParity];
        for (uint32_t c = 0u; c < cnt; ++c) {
            xs[c] = gf16_pow(plan.omega, (k0 * pos[c]) % plan.p);
            mat[c] = 1u;
        }
        for (uint32_t row = 1u; row < cnt; ++row) {
            for (uint32_t c = 0u; c < cnt; ++c) {
                mat[static_cast<size_t>(row) * cnt + c] =
                    gf16_mul(mat[static_cast<size_t>(row - 1u) * cnt + c], xs[c]);
            }
        }
        if (!gf16_mat_inv(mat, inv_orbits + static_cast<size_t>(o) * mat_stride, cnt, work)) {
            return false;
        }
    }
    return true;
}

// Load a strip of `len` bytes (`len` even when `is_odd_tail == false`; `len == 2`
// with zero high byte when `is_odd_tail == true`) from shard[u] at byte offset `off`
// and XOR into `dst`.
inline void xor_load_f2_strip(const lynx_internal::KernelTable& kt,
                              uint8_t*                          dst,
                              const uint8_t*                    shard,
                              uint32_t                          u,
                              size_t                            subpacket_bytes,
                              size_t                            off,
                              size_t                            len,
                              bool                              is_odd_tail) noexcept {
    const uint8_t* src = shard + static_cast<size_t>(u) * subpacket_bytes + off;
    if (is_odd_tail) {
        dst[0] = static_cast<uint8_t>(dst[0] ^ src[0]);
    } else {
        kt.xor_acc(dst, src, len);
    }
}

inline void store_f2_strip(uint8_t*       dst_shard,
                           uint32_t       u,
                           size_t         subpacket_bytes,
                           size_t         off,
                           size_t         len,
                           bool           is_odd_tail,
                           const uint8_t* src) noexcept {
    uint8_t* dst = dst_shard + static_cast<size_t>(u) * subpacket_bytes + off;
    if (is_odd_tail) {
        dst[0] = src[0];
    } else {
        memcpy(dst, src, len);
    }
}

void solve_erasure_strip_f2(const F2Plan&                     plan,
                            const lynx_internal::KernelTable& kt,
                            const uint8_t* const*             shards,
                            const uint32_t*                   erasure_pos,
                            uint32_t                          cnt,
                            size_t                            subpacket_bytes,
                            size_t                            off,
                            size_t                            len,
                            bool                              is_odd_tail,
                            size_t                            stride,
                            const void*                       inv_orbits_v,
                            void*                             cur_inv_v,
                            uint8_t*                          s_row_buf,
                            uint8_t*                          synd_spec,
                            uint8_t*                          rec_spec,
                            uint8_t*                          idft_tmp,
                            uint8_t*                          dft_work,
                            uint8_t* const*                   staged_outs) noexcept {
    uint8_t is_erased[kMaxNodes];
    memset(is_erased, 0, sizeof(is_erased));
    for (uint32_t i = 0u; i < cnt; ++i) {
        is_erased[erasure_pos[i]] = 1u;
    }

    const uint32_t p = plan.p;
    const uint32_t alpha = plan.alpha;
    const size_t p_stride = static_cast<size_t>(p) * stride;

    for (uint32_t row = 0u; row < cnt; ++row) {
        for (uint32_t u = 0u; u < p; ++u) {
            memset(s_row_buf + static_cast<size_t>(u) * stride, 0, len);
        }
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (is_erased[j] != 0u) {
                continue;
            }
            const uint32_t shift = (row * j) % p;
            const uint8_t* sj = shards[j];
            for (uint32_t u = 0u; u < alpha; ++u) {
                const uint32_t dst_u = (u + shift >= p) ? (u + shift - p) : (u + shift);
                xor_load_f2_strip(kt, s_row_buf + static_cast<size_t>(dst_u) * stride,
                                  sj, u, subpacket_bytes, off, len, is_odd_tail);
            }
        }
        uint8_t* dst_spec = synd_spec + static_cast<size_t>(row) * p_stride;
        if (plan.field_bits == 8u) {
            dft255_gf8_strip(plan, kt, s_row_buf, dst_spec, len, stride, dft_work);
        } else if (p == 257u) {
            dft257_gf16_strip_flat(kt, s_row_buf, dst_spec, plan.w257_zeta16,
                                   len, stride, dft_work, nullptr);
        } else {
            dft4369_gf16_strip(plan, kt, s_row_buf, dst_spec, len, stride, dft_work);
        }
    }

    // Clear rec_spec (non-primitive bins stay 0).
    for (uint32_t i = 0u; i < cnt; ++i) {
        uint8_t* ri = rec_spec + static_cast<size_t>(i) * p_stride;
        for (uint32_t k_bin = 0u; k_bin < p; ++k_bin) {
            memset(ri + static_cast<size_t>(k_bin) * stride, 0, len);
        }
    }

    const size_t mat_stride = static_cast<size_t>(cnt) * cnt;
    const uint8_t* in_k[kMaxParity];
    uint8_t* out_k[kMaxParity];

    if (plan.field_bits == 8u) {
        const uint8_t* inv_orbits = static_cast<const uint8_t*>(inv_orbits_v);
        uint8_t* cur_inv = static_cast<uint8_t*>(cur_inv_v);
        for (uint32_t o = 0u; o < plan.num_orbits; ++o) {
            memcpy(cur_inv, inv_orbits + static_cast<size_t>(o) * mat_stride, mat_stride);
            uint32_t k_bin = plan.orbit_reps[o];
            for (uint32_t s = 0u; s < 8u; ++s) {
                for (uint32_t r = 0u; r < cnt; ++r) {
                    in_k[r]  = synd_spec + (static_cast<size_t>(r) * p + k_bin) * stride;
                    out_k[r] = rec_spec  + (static_cast<size_t>(r) * p + k_bin) * stride;
                }
                kt.gf8_matvec(cur_inv, cnt, cnt, in_k, out_k, len, false);
                for (size_t e = 0u; e < mat_stride; ++e) {
                    cur_inv[e] = gf8_mul(cur_inv[e], cur_inv[e]);
                }
                k_bin = (k_bin * 2u) % 255u;
            }
        }
    } else {
        const uint16_t* inv_orbits = static_cast<const uint16_t*>(inv_orbits_v);
        uint16_t* cur_inv = static_cast<uint16_t*>(cur_inv_v);
        for (uint32_t o = 0u; o < plan.num_orbits; ++o) {
            memcpy(cur_inv, inv_orbits + static_cast<size_t>(o) * mat_stride,
                   mat_stride * sizeof(uint16_t));
            uint32_t k_bin = plan.orbit_reps[o];
            for (uint32_t s = 0u; s < 16u; ++s) {
                for (uint32_t r = 0u; r < cnt; ++r) {
                    in_k[r]  = synd_spec + (static_cast<size_t>(r) * p + k_bin) * stride;
                    out_k[r] = rec_spec  + (static_cast<size_t>(r) * p + k_bin) * stride;
                }
                kt.gf16_matvec(cur_inv, cnt, cnt, in_k, out_k, len, false);
                for (size_t e = 0u; e < mat_stride; ++e) {
                    cur_inv[e] = gf16_mul(cur_inv[e], cur_inv[e]);
                }
                k_bin = (k_bin * 2u) % p;
            }
        }
    }

    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint8_t* src_spec = rec_spec + static_cast<size_t>(i) * p_stride;
        if (plan.field_bits == 8u) {
            dft255_gf8_strip(plan, kt, src_spec, s_row_buf, len, stride, dft_work);
        } else if (p == 257u) {
            dft257_gf16_strip_flat(kt, src_spec, s_row_buf, plan.w257_zeta16,
                                   len, stride, dft_work, nullptr);
        } else {
            dft4369_gf16_strip(plan, kt, src_spec, s_row_buf, len, stride, dft_work);
        }
        memcpy(idft_tmp, s_row_buf, len);
        for (uint32_t u = 1u; u < p; ++u) {
            memcpy(idft_tmp + static_cast<size_t>(u) * stride,
                   s_row_buf + static_cast<size_t>(p - u) * stride,
                   len);
        }
        reduce_mod_phi_strip_simd(plan, kt, idft_tmp, stride, len);
        for (uint32_t u = 0u; u < alpha; ++u) {
            store_f2_strip(staged_outs[i], u, subpacket_bytes, off, len, is_odd_tail,
                           idft_tmp + static_cast<size_t>(u) * stride);
        }
    }
}

size_t f2_dft_work_strips(const F2Plan& plan) noexcept {
    if (plan.p == 255u) {
        return 336u;
    }
    if (plan.p == 257u) {
        return kDft257WorkStrips;
    }
    return 4369u + 257u + kDft257WorkStrips; // 5523
}

} // namespace

size_t f2_simd_encode_ws_bytes(const F2Plan& plan) noexcept {
    return f2_simd_decode_ws_bytes(plan);
}

size_t f2_simd_verify_ws_bytes(const F2Plan& plan) noexcept {
    const size_t vstrip = (plan.p == 4369u) ? 32u : 64u;
    return align64(static_cast<size_t>(plan.p) * vstrip);
}

size_t f2_simd_repair_ws_bytes(const F2Plan& plan) noexcept {
    if (plan.p == 255u) {
        return align64(static_cast<size_t>(255u) * kF2RepairChunk255);
    }
    if (plan.p == 4369u) {
        return align64(static_cast<size_t>(4369u) * kF2RepairChunk4369);
    }
    return align64(64u);
}

size_t f2_simd_decode_ws_bytes(const F2Plan& plan) noexcept {
    const size_t elem_sz = (plan.field_bits == 8u) ? sizeof(uint8_t) : sizeof(uint16_t);
    const size_t r2 = static_cast<size_t>(plan.r) * static_cast<size_t>(plan.r);
    const size_t inv_bytes  = align64(static_cast<size_t>(plan.num_orbits) * r2 * elem_sz);
    const size_t work_bytes = align64(2u * r2 * elem_sz);
    const size_t cur_bytes  = align64(r2 * elem_sz);
    const size_t stride     = f2_dec_strip_bytes(plan);
    const size_t rp_bytes   = align64(static_cast<size_t>(plan.r) * static_cast<size_t>(plan.p) * stride);
    const size_t p_bytes    = align64(static_cast<size_t>(plan.p) * stride);
    const size_t dft_bytes  = align64(f2_dft_work_strips(plan) * stride);
    return inv_bytes + work_bytes + cur_bytes + 2u * rp_bytes + 2u * p_bytes + dft_bytes;
}

LynxResult f2_encode_simd(const F2Plan&                     plan,
                          const lynx_internal::KernelTable& kt,
                          const uint8_t* const*             data_shards,
                          uint8_t* const*                   parity_shards,
                          size_t                            subpacket_bytes,
                          void*                             ws,
                          size_t                            ws_bytes) noexcept {
    const size_t req = f2_simd_encode_ws_bytes(plan);
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const uint8_t* all_shards[kMaxNodes];
    uint32_t parity_pos[kMaxParity];
    for (uint32_t j = 0u; j < plan.k; ++j) {
        all_shards[j] = data_shards[j];
    }
    for (uint32_t p = 0u; p < plan.r; ++p) {
        all_shards[plan.k + p] = parity_shards[p];
        parity_pos[p] = plan.k + p;
    }

    const size_t elem_sz = (plan.field_bits == 8u) ? sizeof(uint8_t) : sizeof(uint16_t);
    const size_t r2 = static_cast<size_t>(plan.r) * static_cast<size_t>(plan.r);
    const size_t inv_bytes  = align64(static_cast<size_t>(plan.num_orbits) * r2 * elem_sz);
    const size_t work_bytes = align64(2u * r2 * elem_sz);
    const size_t cur_bytes  = align64(r2 * elem_sz);
    const size_t stride     = f2_dec_strip_bytes(plan);
    const size_t rp_bytes   = align64(static_cast<size_t>(plan.r) * static_cast<size_t>(plan.p) * stride);
    const size_t p_bytes    = align64(static_cast<size_t>(plan.p) * stride);

    uint8_t* ptr = static_cast<uint8_t*>(ws);
    void*    inv_orbits = ptr; ptr += inv_bytes;
    void*    mat_work   = ptr; ptr += work_bytes;
    void*    cur_inv    = ptr; ptr += cur_bytes;
    uint8_t* synd_spec  = ptr; ptr += rp_bytes;
    uint8_t* rec_spec   = ptr; ptr += rp_bytes;
    uint8_t* s_row_buf  = ptr; ptr += p_bytes;
    uint8_t* idft_tmp   = ptr; ptr += p_bytes;
    uint8_t* dft_work   = ptr;

    if (plan.field_bits == 8u) {
        if (!build_orbit_inverses8_simd(plan, parity_pos, plan.r,
                                        static_cast<uint8_t*>(inv_orbits),
                                        static_cast<uint8_t*>(mat_work))) {
            return LYNX_INTERNAL_ERROR;
        }
        for (size_t off = 0u; off < subpacket_bytes; off += stride) {
            const size_t len = (subpacket_bytes - off < stride) ? (subpacket_bytes - off) : stride;
            solve_erasure_strip_f2(plan, kt, all_shards, parity_pos, plan.r,
                                   subpacket_bytes, off, len, false, stride,
                                   inv_orbits, cur_inv, s_row_buf, synd_spec, rec_spec,
                                   idft_tmp, dft_work, parity_shards);
        }
    } else {
        if (!build_orbit_inverses16_simd(plan, parity_pos, plan.r,
                                         static_cast<uint16_t*>(inv_orbits),
                                         static_cast<uint16_t*>(mat_work))) {
            return LYNX_INTERNAL_ERROR;
        }
        const size_t even_bytes = subpacket_bytes & ~size_t{1u};
        for (size_t off = 0u; off < even_bytes; off += stride) {
            const size_t len = (even_bytes - off < stride) ? (even_bytes - off) : stride;
            solve_erasure_strip_f2(plan, kt, all_shards, parity_pos, plan.r,
                                   subpacket_bytes, off, len, false, stride,
                                   inv_orbits, cur_inv, s_row_buf, synd_spec, rec_spec,
                                   idft_tmp, dft_work, parity_shards);
        }
        if ((subpacket_bytes & 1u) != 0u) {
            solve_erasure_strip_f2(plan, kt, all_shards, parity_pos, plan.r,
                                   subpacket_bytes, even_bytes, 2u, true, stride,
                                   inv_orbits, cur_inv, s_row_buf, synd_spec, rec_spec,
                                   idft_tmp, dft_work, parity_shards);
        }
    }
    return LYNX_SUCCESS;
}

LynxResult f2_verify_simd(const F2Plan&                     plan,
                          const lynx_internal::KernelTable& kt,
                          const uint8_t* const*             shards,
                          size_t                            subpacket_bytes) noexcept {
    // Pure binary ring verification over F_2[Z]/(Phi_p(Z)) using wide kt.xor_acc!
    // Stack buffer: <= 257 * 64 = 16,448 B (p=255/257) or 4369 * 2 = 8,738 B (p=4369).
    const uint32_t p = plan.p;
    const uint32_t alpha = plan.alpha;
    if (p <= 257u) {
        static constexpr size_t kChunk = 64u;
        alignas(64) uint8_t tmp[257u * kChunk];
        for (size_t off = 0u; off < subpacket_bytes; off += kChunk) {
            const size_t len = (subpacket_bytes - off < kChunk) ? (subpacket_bytes - off) : kChunk;
            for (uint32_t row = 0u; row < plan.r; ++row) {
                for (uint32_t u = 0u; u < p; ++u) {
                    memset(tmp + static_cast<size_t>(u) * kChunk, 0, len);
                }
                for (uint32_t j = 0u; j < plan.n; ++j) {
                    const uint32_t shift = (row * j) % p;
                    const uint8_t* sj = shards[j];
                    for (uint32_t u = 0u; u < alpha; ++u) {
                        const uint32_t dst_u = (u + shift >= p) ? (u + shift - p) : (u + shift);
                        kt.xor_acc(tmp + static_cast<size_t>(dst_u) * kChunk,
                                   sj + static_cast<size_t>(u) * subpacket_bytes + off,
                                   len);
                    }
                }
                reduce_mod_phi_strip_simd(plan, kt, tmp, kChunk, len);
                uint8_t or_all = 0u;
                for (uint32_t u = 0u; u < alpha; ++u) {
                    const uint8_t* row_u = tmp + static_cast<size_t>(u) * kChunk;
                    for (size_t i = 0u; i < len; ++i) {
                        or_all = static_cast<uint8_t>(or_all | row_u[i]);
                    }
                }
                if (or_all != 0u) {
                    return LYNX_INTEGRITY_FAILURE;
                }
            }
        }
    } else {
        static constexpr size_t kChunk = 2u;
        alignas(64) uint8_t tmp[4369u * kChunk];
        for (size_t off = 0u; off < subpacket_bytes; off += kChunk) {
            const size_t len = (subpacket_bytes - off < kChunk) ? (subpacket_bytes - off) : kChunk;
            for (uint32_t row = 0u; row < plan.r; ++row) {
                for (uint32_t u = 0u; u < p; ++u) {
                    memset(tmp + static_cast<size_t>(u) * kChunk, 0, len);
                }
                for (uint32_t j = 0u; j < plan.n; ++j) {
                    const uint32_t shift = (row * j) % p;
                    const uint8_t* sj = shards[j];
                    for (uint32_t u = 0u; u < alpha; ++u) {
                        const uint32_t dst_u = (u + shift >= p) ? (u + shift - p) : (u + shift);
                        kt.xor_acc(tmp + static_cast<size_t>(dst_u) * kChunk,
                                   sj + static_cast<size_t>(u) * subpacket_bytes + off,
                                   len);
                    }
                }
                reduce_mod_phi_strip_simd(plan, kt, tmp, kChunk, len);
                uint8_t or_all = 0u;
                for (uint32_t u = 0u; u < alpha; ++u) {
                    const uint8_t* row_u = tmp + static_cast<size_t>(u) * kChunk;
                    for (size_t i = 0u; i < len; ++i) {
                        or_all = static_cast<uint8_t>(or_all | row_u[i]);
                    }
                }
                if (or_all != 0u) {
                    return LYNX_INTEGRITY_FAILURE;
                }
            }
        }
    }
    return LYNX_SUCCESS;
}

LynxResult f2_repair_single_subpackets_simd(const F2Plan&                     plan,
                                            const lynx_internal::KernelTable& kt,
                                            uint32_t                          target,
                                            const uint8_t* const* const*      helper_subpkts,
                                            uint8_t*                          target_out,
                                            size_t                            subpacket_bytes,
                                            void*                             ws,
                                            size_t                            ws_bytes,
                                            uint64_t*                         out_subpackets_read) noexcept {
    if ((plan.p == 255u && plan.r < 16u) || (plan.p != 255u && plan.r < 2u)) {
        return LYNX_UNSUPPORTED;
    }
    const size_t req = f2_simd_repair_ws_bytes(plan);
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const size_t shard_bytes = static_cast<size_t>(plan.alpha) * subpacket_bytes;
    uint8_t mask[kF2MaxAlpha];
    uint64_t total_read = 0u;
    memset(target_out, 0, shard_bytes);

    if (plan.p == 257u) {
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (j == target) {
                continue;
            }
            uint32_t h_cnt = 0u;
            (void)f2_single_repair_helper_mask(plan, target, j, mask, &h_cnt);
            total_read += h_cnt;
            const uint32_t d = (j + 257u - target) % 257u;
            for (uint32_t a = 0u; a < 256u; ++a) {
                if (mask[a] == 0u) {
                    continue;
                }
                const uint8_t* src = helper_subpkts[j][a];
                if (!bit_test(plan.is_qr257_bits, a + 1u)) {
                    kt.xor_acc(target_out + static_cast<size_t>(a) * subpacket_bytes,
                               src, subpacket_bytes);
                }
                const uint32_t s = (a + d) % 257u;
                if (s == 256u) {
                    for (uint32_t b = 0u; b < 256u; ++b) {
                        if (bit_test(plan.is_qr257_bits, b + 1u)) {
                            kt.xor_acc(target_out + static_cast<size_t>(b) * subpacket_bytes,
                                       src, subpacket_bytes);
                        }
                    }
                } else if (bit_test(plan.is_qr257_bits, s + 1u)) {
                    kt.xor_acc(target_out + static_cast<size_t>(s) * subpacket_bytes,
                               src, subpacket_bytes);
                }
            }
        }
    } else if (plan.p == 4369u) {
        const uint32_t max_a = (4095u - (plan.n - 1u)) / 2u;
        uint8_t in_m[4096];
        memset(in_m, 0, sizeof(in_m));
        for (uint32_t a = 0u; a <= max_a; ++a) {
            in_m[target + 2u * a] = 1u;
        }
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (j == target) {
                continue;
            }
            uint32_t h_cnt = 0u;
            (void)f2_single_repair_helper_mask(plan, target, j, mask, &h_cnt);
            total_read += h_cnt;
        }
        uint8_t* s_raw = static_cast<uint8_t*>(ws);
        for (size_t off = 0u; off < subpacket_bytes; off += kF2RepairChunk4369) {
            const size_t len = (subpacket_bytes - off < kF2RepairChunk4369)
                                   ? (subpacket_bytes - off)
                                   : kF2RepairChunk4369;
            for (uint32_t u = 0u; u < 4369u; ++u) {
                memset(s_raw + static_cast<size_t>(u) * kF2RepairChunk4369, 0, len);
            }
            for (uint32_t j = 0u; j < plan.n; ++j) {
                if (j == target) {
                    continue;
                }
                uint32_t h_cnt = 0u;
                (void)f2_single_repair_helper_mask(plan, target, j, mask, &h_cnt);
                const uint32_t d = (j + 4369u - target) % 4369u;
                for (uint32_t u = 0u; u < 4096u; ++u) {
                    if (mask[u] == 0u) {
                        continue;
                    }
                    const uint8_t* src = helper_subpkts[j][u] + off;
                    if (in_m[u] == 0u) {
                        kt.xor_acc(target_out + static_cast<size_t>(u) * subpacket_bytes + off,
                                   src, len);
                    }
                    const uint32_t dst_u = (u + d >= 4369u) ? (u + d - 4369u) : (u + d);
                    kt.xor_acc(s_raw + static_cast<size_t>(dst_u) * kF2RepairChunk4369, src, len);
                }
            }
            reduce_mod_phi_strip_simd(plan, kt, s_raw, kF2RepairChunk4369, len);
            for (uint32_t a = 0u; a <= max_a; ++a) {
                const uint32_t u = target + 2u * a;
                memcpy(target_out + static_cast<size_t>(u) * subpacket_bytes + off,
                       s_raw + static_cast<size_t>(u) * kF2RepairChunk4369, len);
            }
        }
    } else {
        uint8_t in_m[128];
        memset(in_m, 0, sizeof(in_m));
        for (uint32_t a = 0u; a < 8u; ++a) {
            for (uint32_t b = 0u; b < 8u; ++b) {
                in_m[15u * a + b] = 1u;
            }
        }
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (j == target) {
                continue;
            }
            uint32_t h_cnt = 0u;
            (void)f2_single_repair_helper_mask(plan, target, j, mask, &h_cnt);
            total_read += h_cnt;
        }
        uint8_t* s_raw = static_cast<uint8_t*>(ws);
        for (size_t off = 0u; off < subpacket_bytes; off += kF2RepairChunk255) {
            const size_t len = (subpacket_bytes - off < kF2RepairChunk255)
                                   ? (subpacket_bytes - off)
                                   : kF2RepairChunk255;
            for (uint32_t u = 0u; u < 255u; ++u) {
                memset(s_raw + static_cast<size_t>(u) * kF2RepairChunk255, 0, len);
            }
            for (uint32_t j = 0u; j < plan.n; ++j) {
                if (j == target) {
                    continue;
                }
                uint32_t h_cnt = 0u;
                (void)f2_single_repair_helper_mask(plan, target, j, mask, &h_cnt);
                const uint32_t shift = (15u * ((j + 255u - target) % 255u)) % 255u;
                for (uint32_t u = 0u; u < 128u; ++u) {
                    if (mask[u] == 0u) {
                        continue;
                    }
                    const uint8_t* src = helper_subpkts[j][u] + off;
                    if (in_m[u] == 0u) {
                        kt.xor_acc(target_out + static_cast<size_t>(u) * subpacket_bytes + off,
                                   src, len);
                    }
                    const uint32_t dst_u = (u + shift) % 255u;
                    kt.xor_acc(s_raw + static_cast<size_t>(dst_u) * kF2RepairChunk255, src, len);
                }
            }
            for (uint32_t c = 0u; c < 128u; ++c) {
                if (in_m[c] != 0u) {
                    continue;
                }
                kt.xor_acc(s_raw + static_cast<size_t>(c) * kF2RepairChunk255,
                           target_out + static_cast<size_t>(c) * subpacket_bytes + off,
                           len);
            }
            reduce_mod_phi_strip_simd(plan, kt, s_raw, kF2RepairChunk255, len);
            for (uint32_t a = 0u; a < 8u; ++a) {
                for (uint32_t b = 0u; b < 8u; ++b) {
                    const uint32_t row_idx = a * 8u + b;
                    const uint32_t out_u = 15u * a + b;
                    uint8_t* dst = target_out + static_cast<size_t>(out_u) * subpacket_bytes + off;
                    memset(dst, 0, len);
                    const uint64_t m_lo = plan.p255_tb_inv_lo[row_idx];
                    const uint64_t m_hi = plan.p255_tb_inv_hi[row_idx];
                    for (uint32_t u = 0u; u < 64u; ++u) {
                        if (((m_lo >> u) & 1u) != 0u) {
                            kt.xor_acc(dst, s_raw + static_cast<size_t>(u) * kF2RepairChunk255, len);
                        }
                    }
                    for (uint32_t u = 0u; u < 64u; ++u) {
                        if (((m_hi >> u) & 1u) != 0u) {
                            kt.xor_acc(dst, s_raw + static_cast<size_t>(64u + u) * kF2RepairChunk255, len);
                        }
                    }
                }
            }
        }
    }

    if (out_subpackets_read != nullptr) {
        *out_subpackets_read = total_read;
    }
    return LYNX_SUCCESS;
}

LynxResult f2_repair_single_simd(const F2Plan&                     plan,
                                 const lynx_internal::KernelTable& kt,
                                 uint32_t                          target,
                                 const uint8_t* const*             shards,
                                 uint8_t*                          target_out,
                                 size_t                            subpacket_bytes,
                                 void*                             ws,
                                 size_t                            ws_bytes,
                                 uint64_t*                         out_subpackets_read) noexcept {
    if ((plan.p == 255u && plan.r < 16u) || (plan.p != 255u && plan.r < 2u)) {
        return LYNX_UNSUPPORTED;
    }
    const size_t req = f2_simd_repair_ws_bytes(plan);
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const size_t shard_bytes = static_cast<size_t>(plan.alpha) * subpacket_bytes;
    uint8_t mask[kF2MaxAlpha];
    uint64_t total_read = 0u;
    memset(target_out, 0, shard_bytes);

    if (plan.p == 257u) {
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (j == target) {
                continue;
            }
            uint32_t h_cnt = 0u;
            (void)f2_single_repair_helper_mask(plan, target, j, mask, &h_cnt);
            total_read += h_cnt;
            const uint32_t d = (j + 257u - target) % 257u;
            const uint8_t* sj = shards[j];
            for (uint32_t a = 0u; a < 256u; ++a) {
                if (mask[a] == 0u) {
                    continue;
                }
                const uint8_t* src = sj + static_cast<size_t>(a) * subpacket_bytes;
                if (!bit_test(plan.is_qr257_bits, a + 1u)) {
                    kt.xor_acc(target_out + static_cast<size_t>(a) * subpacket_bytes,
                               src, subpacket_bytes);
                }
                const uint32_t s = (a + d) % 257u;
                if (s == 256u) {
                    for (uint32_t b = 0u; b < 256u; ++b) {
                        if (bit_test(plan.is_qr257_bits, b + 1u)) {
                            kt.xor_acc(target_out + static_cast<size_t>(b) * subpacket_bytes,
                                       src, subpacket_bytes);
                        }
                    }
                } else if (bit_test(plan.is_qr257_bits, s + 1u)) {
                    kt.xor_acc(target_out + static_cast<size_t>(s) * subpacket_bytes,
                               src, subpacket_bytes);
                }
            }
        }
    } else if (plan.p == 4369u) {
        const uint32_t max_a = (4095u - (plan.n - 1u)) / 2u;
        uint8_t in_m[4096];
        memset(in_m, 0, sizeof(in_m));
        for (uint32_t a = 0u; a <= max_a; ++a) {
            in_m[target + 2u * a] = 1u;
        }
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (j == target) {
                continue;
            }
            uint32_t h_cnt = 0u;
            (void)f2_single_repair_helper_mask(plan, target, j, mask, &h_cnt);
            total_read += h_cnt;
        }
        uint8_t* s_raw = static_cast<uint8_t*>(ws);
        for (size_t off = 0u; off < subpacket_bytes; off += kF2RepairChunk4369) {
            const size_t len = (subpacket_bytes - off < kF2RepairChunk4369)
                                   ? (subpacket_bytes - off)
                                   : kF2RepairChunk4369;
            for (uint32_t u = 0u; u < 4369u; ++u) {
                memset(s_raw + static_cast<size_t>(u) * kF2RepairChunk4369, 0, len);
            }
            for (uint32_t j = 0u; j < plan.n; ++j) {
                if (j == target) {
                    continue;
                }
                uint32_t h_cnt = 0u;
                (void)f2_single_repair_helper_mask(plan, target, j, mask, &h_cnt);
                const uint32_t d = (j + 4369u - target) % 4369u;
                const uint8_t* sj = shards[j];
                for (uint32_t u = 0u; u < 4096u; ++u) {
                    if (mask[u] == 0u) {
                        continue;
                    }
                    const uint8_t* src = sj + static_cast<size_t>(u) * subpacket_bytes + off;
                    if (in_m[u] == 0u) {
                        kt.xor_acc(target_out + static_cast<size_t>(u) * subpacket_bytes + off,
                                   src, len);
                    }
                    const uint32_t dst_u = (u + d >= 4369u) ? (u + d - 4369u) : (u + d);
                    kt.xor_acc(s_raw + static_cast<size_t>(dst_u) * kF2RepairChunk4369, src, len);
                }
            }
            reduce_mod_phi_strip_simd(plan, kt, s_raw, kF2RepairChunk4369, len);
            for (uint32_t a = 0u; a <= max_a; ++a) {
                const uint32_t u = target + 2u * a;
                memcpy(target_out + static_cast<size_t>(u) * subpacket_bytes + off,
                       s_raw + static_cast<size_t>(u) * kF2RepairChunk4369, len);
            }
        }
    } else {
        uint8_t in_m[128];
        memset(in_m, 0, sizeof(in_m));
        for (uint32_t a = 0u; a < 8u; ++a) {
            for (uint32_t b = 0u; b < 8u; ++b) {
                in_m[15u * a + b] = 1u;
            }
        }
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (j == target) {
                continue;
            }
            uint32_t h_cnt = 0u;
            (void)f2_single_repair_helper_mask(plan, target, j, mask, &h_cnt);
            total_read += h_cnt;
        }
        uint8_t* s_raw = static_cast<uint8_t*>(ws);
        for (size_t off = 0u; off < subpacket_bytes; off += kF2RepairChunk255) {
            const size_t len = (subpacket_bytes - off < kF2RepairChunk255)
                                   ? (subpacket_bytes - off)
                                   : kF2RepairChunk255;
            for (uint32_t u = 0u; u < 255u; ++u) {
                memset(s_raw + static_cast<size_t>(u) * kF2RepairChunk255, 0, len);
            }
            for (uint32_t j = 0u; j < plan.n; ++j) {
                if (j == target) {
                    continue;
                }
                uint32_t h_cnt = 0u;
                (void)f2_single_repair_helper_mask(plan, target, j, mask, &h_cnt);
                const uint32_t shift = (15u * ((j + 255u - target) % 255u)) % 255u;
                const uint8_t* sj = shards[j];
                for (uint32_t u = 0u; u < 128u; ++u) {
                    if (mask[u] == 0u) {
                        continue;
                    }
                    const uint8_t* src = sj + static_cast<size_t>(u) * subpacket_bytes + off;
                    if (in_m[u] == 0u) {
                        kt.xor_acc(target_out + static_cast<size_t>(u) * subpacket_bytes + off,
                                   src, len);
                    }
                    const uint32_t dst_u = (u + shift) % 255u;
                    kt.xor_acc(s_raw + static_cast<size_t>(dst_u) * kF2RepairChunk255, src, len);
                }
            }
            for (uint32_t c = 0u; c < 128u; ++c) {
                if (in_m[c] != 0u) {
                    continue;
                }
                kt.xor_acc(s_raw + static_cast<size_t>(c) * kF2RepairChunk255,
                           target_out + static_cast<size_t>(c) * subpacket_bytes + off,
                           len);
            }
            reduce_mod_phi_strip_simd(plan, kt, s_raw, kF2RepairChunk255, len);
            for (uint32_t a = 0u; a < 8u; ++a) {
                for (uint32_t b = 0u; b < 8u; ++b) {
                    const uint32_t row_idx = a * 8u + b;
                    const uint32_t out_u = 15u * a + b;
                    uint8_t* dst = target_out + static_cast<size_t>(out_u) * subpacket_bytes + off;
                    memset(dst, 0, len);
                    const uint64_t m_lo = plan.p255_tb_inv_lo[row_idx];
                    const uint64_t m_hi = plan.p255_tb_inv_hi[row_idx];
                    for (uint32_t u = 0u; u < 64u; ++u) {
                        if (((m_lo >> u) & 1u) != 0u) {
                            kt.xor_acc(dst, s_raw + static_cast<size_t>(u) * kF2RepairChunk255, len);
                        }
                    }
                    for (uint32_t u = 0u; u < 64u; ++u) {
                        if (((m_hi >> u) & 1u) != 0u) {
                            kt.xor_acc(dst, s_raw + static_cast<size_t>(64u + u) * kF2RepairChunk255, len);
                        }
                    }
                }
            }
        }
    }

    if (out_subpackets_read != nullptr) {
        *out_subpackets_read = total_read;
    }
    return LYNX_SUCCESS;
}

LynxResult f2_decode_erasures_staged_simd(const F2Plan&                     plan,
                                          const lynx_internal::KernelTable& kt,
                                          const uint8_t* const*             shards,
                                          const uint32_t*                   erasure_pos,
                                          uint32_t                          erasure_count,
                                          size_t                            subpacket_bytes,
                                          uint8_t* const*                   staged_outs,
                                          void*                             ws,
                                          size_t                            ws_bytes) noexcept {
    if (erasure_count == 0u) {
        return f2_verify_simd(plan, kt, shards, subpacket_bytes);
    }
    if (erasure_count > plan.r) {
        return LYNX_UNCORRECTABLE;
    }
    const size_t req = f2_simd_decode_ws_bytes(plan);
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const size_t elem_sz = (plan.field_bits == 8u) ? sizeof(uint8_t) : sizeof(uint16_t);
    const size_t r2 = static_cast<size_t>(plan.r) * static_cast<size_t>(plan.r);
    const size_t inv_bytes  = align64(static_cast<size_t>(plan.num_orbits) * r2 * elem_sz);
    const size_t work_bytes = align64(2u * r2 * elem_sz);
    const size_t cur_bytes  = align64(r2 * elem_sz);
    const size_t stride     = f2_dec_strip_bytes(plan);
    const size_t rp_bytes   = align64(static_cast<size_t>(plan.r) * static_cast<size_t>(plan.p) * stride);
    const size_t p_bytes    = align64(static_cast<size_t>(plan.p) * stride);

    uint8_t* ptr = static_cast<uint8_t*>(ws);
    void*    inv_orbits = ptr; ptr += inv_bytes;
    void*    mat_work   = ptr; ptr += work_bytes;
    void*    cur_inv    = ptr; ptr += cur_bytes;
    uint8_t* synd_spec  = ptr; ptr += rp_bytes;
    uint8_t* rec_spec   = ptr; ptr += rp_bytes;
    uint8_t* s_row_buf  = ptr; ptr += p_bytes;
    uint8_t* idft_tmp   = ptr; ptr += p_bytes;
    uint8_t* dft_work   = ptr;

    if (plan.field_bits == 8u) {
        if (!build_orbit_inverses8_simd(plan, erasure_pos, erasure_count,
                                        static_cast<uint8_t*>(inv_orbits),
                                        static_cast<uint8_t*>(mat_work))) {
            return LYNX_INTERNAL_ERROR;
        }
        for (size_t off = 0u; off < subpacket_bytes; off += stride) {
            const size_t len = (subpacket_bytes - off < stride) ? (subpacket_bytes - off) : stride;
            solve_erasure_strip_f2(plan, kt, shards, erasure_pos, erasure_count,
                                   subpacket_bytes, off, len, false, stride,
                                   inv_orbits, cur_inv, s_row_buf, synd_spec, rec_spec,
                                   idft_tmp, dft_work, staged_outs);
        }
    } else {
        if (!build_orbit_inverses16_simd(plan, erasure_pos, erasure_count,
                                         static_cast<uint16_t*>(inv_orbits),
                                         static_cast<uint16_t*>(mat_work))) {
            return LYNX_INTERNAL_ERROR;
        }
        const size_t even_bytes = subpacket_bytes & ~size_t{1u};
        for (size_t off = 0u; off < even_bytes; off += stride) {
            const size_t len = (even_bytes - off < stride) ? (even_bytes - off) : stride;
            solve_erasure_strip_f2(plan, kt, shards, erasure_pos, erasure_count,
                                   subpacket_bytes, off, len, false, stride,
                                   inv_orbits, cur_inv, s_row_buf, synd_spec, rec_spec,
                                   idft_tmp, dft_work, staged_outs);
        }
        if ((subpacket_bytes & 1u) != 0u) {
            solve_erasure_strip_f2(plan, kt, shards, erasure_pos, erasure_count,
                                   subpacket_bytes, even_bytes, 2u, true, stride,
                                   inv_orbits, cur_inv, s_row_buf, synd_spec, rec_spec,
                                   idft_tmp, dft_work, staged_outs);
        }
    }

    const uint8_t* cand[kMaxNodes];
    for (uint32_t j = 0u; j < plan.n; ++j) {
        cand[j] = shards[j];
    }
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        cand[erasure_pos[i]] = staged_outs[i];
    }
    return f2_verify_simd(plan, kt, cand, subpacket_bytes);
}

LynxResult f2_decode_bdd_staged_simd(const F2Plan&                     plan,
                                     const lynx_internal::KernelTable& kt,
                                     const uint8_t* const*             shards,
                                     const uint32_t*                   erasure_pos,
                                     uint32_t                          erasure_count,
                                     size_t                            subpacket_bytes,
                                     uint8_t* const*                   staged_pool,
                                     uint32_t*                         out_union_pos,
                                     uint32_t*                         out_union_count,
                                     uint32_t*                         out_err_pos,
                                     uint32_t*                         out_err_count,
                                     void*                             ws,
                                     size_t                            ws_bytes) noexcept {
    const size_t req = f2_simd_decode_ws_bytes(plan);
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const size_t elem_sz = (plan.field_bits == 8u) ? sizeof(uint8_t) : sizeof(uint16_t);
    const size_t r2 = static_cast<size_t>(plan.r) * static_cast<size_t>(plan.r);
    const size_t inv_bytes  = align64(static_cast<size_t>(plan.num_orbits) * r2 * elem_sz);
    const size_t work_bytes = align64(2u * r2 * elem_sz);
    const size_t cur_bytes  = align64(r2 * elem_sz);
    const size_t stride     = f2_dec_strip_bytes(plan);
    const size_t rp_bytes   = align64(static_cast<size_t>(plan.r) * static_cast<size_t>(plan.p) * stride);
    const size_t p_bytes    = align64(static_cast<size_t>(plan.p) * stride);

    uint8_t* ptr = static_cast<uint8_t*>(ws);
    ptr += inv_bytes + work_bytes + cur_bytes;
    uint8_t* synd_spec  = ptr; ptr += rp_bytes;
    ptr += rp_bytes; // rec_spec
    uint8_t* s_row_buf  = ptr; ptr += p_bytes;
    ptr += p_bytes;  // idft_tmp
    uint8_t* dft_work   = ptr;

    uint8_t is_erased[kMaxNodes];
    memset(is_erased, 0, sizeof(is_erased));
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        is_erased[erasure_pos[i]] = 1u;
    }

    uint8_t err_seen[kMaxNodes];
    memset(err_seen, 0, sizeof(err_seen));
    uint32_t local_err[kMaxParity];

    const uint32_t p = plan.p;
    const uint32_t alpha = plan.alpha;
    const size_t p_stride = static_cast<size_t>(p) * stride;

    if (plan.field_bits == 8u) {
        uint8_t x_k[kMaxNodes];
        uint8_t s_k[kMaxParity];
        for (size_t off = 0u; off < subpacket_bytes; off += stride) {
            const size_t len = (subpacket_bytes - off < stride) ? (subpacket_bytes - off) : stride;
            for (uint32_t row = 0u; row < plan.r; ++row) {
                for (uint32_t u = 0u; u < p; ++u) {
                    memset(s_row_buf + static_cast<size_t>(u) * stride, 0, len);
                }
                for (uint32_t j = 0u; j < plan.n; ++j) {
                    if (is_erased[j] != 0u) {
                        continue;
                    }
                    const uint32_t shift = (row * j) % p;
                    const uint8_t* sj = shards[j];
                    for (uint32_t u = 0u; u < alpha; ++u) {
                        const uint32_t dst_u = (u + shift >= p) ? (u + shift - p) : (u + shift);
                        kt.xor_acc(s_row_buf + static_cast<size_t>(dst_u) * stride,
                                   sj + static_cast<size_t>(u) * subpacket_bytes + off,
                                   len);
                    }
                }
                dft255_gf8_strip(plan, kt, s_row_buf,
                                 synd_spec + static_cast<size_t>(row) * p_stride,
                                 len, stride, dft_work);
            }
            for (uint32_t k_bin = 1u; k_bin < p; ++k_bin) {
                if (!bit_test(plan.is_prim_bits, k_bin)) {
                    continue;
                }
                bool any_nz = false;
                for (uint32_t row = 0u; row < plan.r && !any_nz; ++row) {
                    const uint8_t* sp = synd_spec + (static_cast<size_t>(row) * p + k_bin) * stride;
                    for (size_t b = 0u; b < len; ++b) {
                        if (sp[b] != 0u) {
                            any_nz = true;
                            break;
                        }
                    }
                }
                if (!any_nz) {
                    continue;
                }
                const uint8_t wk = gf8_pow(kGf8Gamma, k_bin);
                uint8_t cur_x = 1u;
                for (uint32_t j = 0u; j < plan.n; ++j) {
                    x_k[j] = cur_x;
                    cur_x = gf8_mul(cur_x, wk);
                }
                for (size_t b = 0u; b < len; ++b) {
                    bool nz_b = false;
                    for (uint32_t row = 0u; row < plan.r; ++row) {
                        const uint8_t sv = synd_spec[(static_cast<size_t>(row) * p + k_bin) * stride + b];
                        s_k[row] = sv;
                        if (sv != 0u) {
                            nz_b = true;
                        }
                    }
                    if (!nz_b) {
                        continue;
                    }
                    uint32_t local_cnt = 0u;
                    if (!grs_bdd_gf8(plan.n, plan.r, x_k, s_k, erasure_pos, erasure_count,
                                     local_err, nullptr, &local_cnt, nullptr)) {
                        return LYNX_UNCORRECTABLE;
                    }
                    for (uint32_t i = 0u; i < local_cnt; ++i) {
                        err_seen[local_err[i]] = 1u;
                    }
                }
            }
        }
    } else {
        uint16_t x_k[kMaxNodes];
        uint16_t s_k[kMaxParity];
        const size_t even_bytes = subpacket_bytes & ~size_t{1u};
        const size_t total_passes_end = even_bytes + ((subpacket_bytes & 1u) != 0u ? 1u : 0u);
        size_t off = 0u;
        while (off < total_passes_end) {
            const bool is_odd_tail = (off == even_bytes);
            const size_t len = is_odd_tail
                                   ? 2u
                                   : ((even_bytes - off < stride) ? (even_bytes - off) : stride);
            const size_t lanes_in_strip = len / 2u;

            for (uint32_t row = 0u; row < plan.r; ++row) {
                for (uint32_t u = 0u; u < p; ++u) {
                    memset(s_row_buf + static_cast<size_t>(u) * stride, 0, len);
                }
                for (uint32_t j = 0u; j < plan.n; ++j) {
                    if (is_erased[j] != 0u) {
                        continue;
                    }
                    const uint32_t shift = (row * j) % p;
                    const uint8_t* sj = shards[j];
                    for (uint32_t u = 0u; u < alpha; ++u) {
                        const uint32_t dst_u = (u + shift >= p) ? (u + shift - p) : (u + shift);
                        xor_load_f2_strip(kt, s_row_buf + static_cast<size_t>(dst_u) * stride,
                                          sj, u, subpacket_bytes, off, len, is_odd_tail);
                    }
                }
                uint8_t* dst_spec = synd_spec + static_cast<size_t>(row) * p_stride;
                if (p == 257u) {
                    dft257_gf16_strip_flat(kt, s_row_buf, dst_spec, plan.w257_zeta16,
                                           len, stride, dft_work, nullptr);
                } else {
                    dft4369_gf16_strip(plan, kt, s_row_buf, dst_spec, len, stride, dft_work);
                }
            }

            for (uint32_t k_bin = 1u; k_bin < p; ++k_bin) {
                if (!bit_test(plan.is_prim_bits, k_bin)) {
                    continue;
                }
                bool any_nz = false;
                for (uint32_t row = 0u; row < plan.r && !any_nz; ++row) {
                    const uint8_t* sp = synd_spec + (static_cast<size_t>(row) * p + k_bin) * stride;
                    for (size_t b = 0u; b < len; ++b) {
                        if (sp[b] != 0u) {
                            any_nz = true;
                            break;
                        }
                    }
                }
                if (!any_nz) {
                    continue;
                }
                const uint16_t wk = gf16_pow(plan.omega, k_bin);
                uint16_t cur_x = 1u;
                for (uint32_t j = 0u; j < plan.n; ++j) {
                    x_k[j] = cur_x;
                    cur_x = gf16_mul(cur_x, wk);
                }
                for (size_t l = 0u; l < lanes_in_strip; ++l) {
                    bool nz_l = false;
                    for (uint32_t row = 0u; row < plan.r; ++row) {
                        const uint8_t* sp = synd_spec + (static_cast<size_t>(row) * p + k_bin) * stride + 2u * l;
                        const uint16_t sv = static_cast<uint16_t>(
                            static_cast<uint16_t>(sp[0]) | (static_cast<uint16_t>(sp[1]) << 8u));
                        s_k[row] = sv;
                        if (sv != 0u) {
                            nz_l = true;
                        }
                    }
                    if (!nz_l) {
                        continue;
                    }
                    uint32_t local_cnt = 0u;
                    if (!grs_bdd_gf16(plan.n, plan.r, x_k, s_k, erasure_pos, erasure_count,
                                      local_err, nullptr, &local_cnt, nullptr)) {
                        return LYNX_UNCORRECTABLE;
                    }
                    for (uint32_t i = 0u; i < local_cnt; ++i) {
                        err_seen[local_err[i]] = 1u;
                    }
                }
            }
            off += is_odd_tail ? 1u : len;
        }
    }

    uint32_t err_pos[kMaxParity];
    uint32_t err_count = 0u;
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (err_seen[j] != 0u) {
            if (err_count >= plan.r) {
                return LYNX_UNCORRECTABLE;
            }
            err_pos[err_count++] = j;
        }
    }
    if (2u * err_count + erasure_count > plan.r) {
        return LYNX_UNCORRECTABLE;
    }

    uint32_t union_pos[kMaxParity];
    uint32_t union_count = 0u;
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        union_pos[union_count++] = erasure_pos[i];
    }
    for (uint32_t i = 0u; i < err_count; ++i) {
        union_pos[union_count++] = err_pos[i];
    }

    if (union_count == 0u) {
        if (f2_verify_simd(plan, kt, shards, subpacket_bytes) != LYNX_SUCCESS) {
            return LYNX_UNCORRECTABLE;
        }
        *out_union_count = 0u;
        *out_err_count = 0u;
        return LYNX_SUCCESS;
    }

    const LynxResult dec_r = f2_decode_erasures_staged_simd(
        plan, kt, shards, union_pos, union_count, subpacket_bytes,
        staged_pool, ws, ws_bytes);
    if (dec_r != LYNX_SUCCESS) {
        return (dec_r == LYNX_INTEGRITY_FAILURE) ? LYNX_UNCORRECTABLE : dec_r;
    }

    const size_t shard_bytes = static_cast<size_t>(plan.alpha) * subpacket_bytes;
    uint32_t real_cnt = 0u;
    for (uint32_t i = 0u; i < err_count; ++i) {
        const uint32_t node = err_pos[i];
        if (memcmp(shards[node], staged_pool[erasure_count + i], shard_bytes) != 0) {
            if (out_err_pos != nullptr) {
                out_err_pos[real_cnt] = node;
            }
            ++real_cnt;
        }
    }
    if (2u * real_cnt + erasure_count > plan.r) {
        return LYNX_UNCORRECTABLE;
    }

    for (uint32_t i = 0u; i < union_count; ++i) {
        out_union_pos[i] = union_pos[i];
    }
    *out_union_count = union_count;
    *out_err_count = real_cnt;
    return LYNX_SUCCESS;
}

} // namespace detail

// ============================================================================
// Public Exported 5,683-mul DFT-257 Strip SIMD API (declared in cyclic_engine.hpp)
// ============================================================================

size_t dft257_gf16_strip_workspace_bytes(size_t strip_bytes) noexcept {
    if (strip_bytes == 0u || (strip_bytes & 1u) != 0u) {
        return 0u;
    }
    size_t stride = 0u;
    if (!detail::checked_align64_sz(strip_bytes, &stride)) {
        return SIZE_MAX;
    }
    size_t total = 0u;
    if (!detail::checked_mul_sz(detail::kDft257WorkStrips, stride, &total)) {
        return SIZE_MAX;
    }
    return total;
}

LynxResult dft257_gf16_strip_simd(const lynx_internal::KernelTable& kt,
                                  const uint8_t* const*             in_rows,
                                  uint8_t* const*                   out_rows,
                                  size_t                            strip_bytes,
                                  void*                             workspace,
                                  size_t                            workspace_bytes,
                                  uint32_t*                         out_mul_count) noexcept {
    if (in_rows == nullptr || out_rows == nullptr ||
        strip_bytes == 0u || (strip_bytes & 1u) != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (kt.xor_acc == nullptr || kt.xor_diff == nullptr || kt.gf16_mul == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const size_t req = dft257_gf16_strip_workspace_bytes(strip_bytes);
    if (req == SIZE_MAX) {
        return LYNX_OVERFLOW;
    }
    if (workspace == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if ((reinterpret_cast<uintptr_t>(workspace) % kCyclicEngineAlignment) != 0u) {
        return LYNX_BAD_ALIGNMENT;
    }
    if (workspace_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (!detail::addr_span_valid(workspace, workspace_bytes) ||
        !detail::addr_span_valid(&kt, sizeof(kt)) ||
        !detail::addr_span_valid(in_rows, static_cast<size_t>(257u) * sizeof(const uint8_t*)) ||
        !detail::addr_span_valid(out_rows, static_cast<size_t>(257u) * sizeof(uint8_t*)) ||
        (out_mul_count != nullptr && !detail::addr_span_valid(out_mul_count, sizeof(uint32_t)))) {
        return LYNX_OVERFLOW;
    }

    const ByteSpan meta_in[3] = {
        {&kt, sizeof(kt)},
        {in_rows, static_cast<size_t>(257u) * sizeof(const uint8_t*)},
        {out_rows, static_cast<size_t>(257u) * sizeof(uint8_t*)},
    };
    const ByteSpan meta_out[2] = {
        {workspace, workspace_bytes},
        {out_mul_count, (out_mul_count != nullptr) ? sizeof(uint32_t) : 0u},
    };
    if (spans_pairwise_overlap(meta_out, 2u) ||
        spans_lists_overlap(meta_out, 2u, meta_in, 3u)) {
        return LYNX_OVERLAP;
    }
    for (uint32_t i = 0u; i < 257u; ++i) {
        if (in_rows[i] == nullptr || out_rows[i] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!detail::addr_span_valid(in_rows[i], strip_bytes) ||
            !detail::addr_span_valid(out_rows[i], strip_bytes)) {
            return LYNX_OVERFLOW;
        }
    }
    for (uint32_t i = 0u; i < 257u; ++i) {
        if (span_overlaps_any(in_rows[i], strip_bytes, meta_out, 2u) ||
            span_overlaps_any(out_rows[i], strip_bytes, meta_out, 2u) ||
            span_overlaps_any(out_rows[i], strip_bytes, meta_in, 3u)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t j = i + 1u; j < 257u; ++j) {
            if (spans_overlap(out_rows[i], strip_bytes, out_rows[j], strip_bytes)) {
                return LYNX_OVERLAP;
            }
        }
        // Exact same-pointer in-place (out_rows[i] == in_rows[j]) is safe because all
        // inputs are copied into workspace before writing outputs; reject partial overlap.
        for (uint32_t j = 0u; j < 257u; ++j) {
            if (out_rows[i] != in_rows[j] &&
                spans_overlap(out_rows[i], strip_bytes, in_rows[j], strip_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }

    size_t stride = 0u;
    (void)detail::checked_align64_sz(strip_bytes, &stride);
    uint8_t* ws_u8 = static_cast<uint8_t*>(workspace);
    uint8_t* A     = ws_u8;
    uint8_t* C     = ws_u8 + 256u * stride;
    uint8_t* in0   = ws_u8 + 512u * stride;
    uint8_t* kara  = ws_u8 + 513u * stride;

    memcpy(in0, in_rows[0], strip_bytes);
    for (uint32_t m = 0u; m < 256u; ++m) {
        memcpy(A + static_cast<size_t>(m) * stride,
               in_rows[detail::kF2Tbl.g257_inv[m]],
               strip_bytes);
    }
    detail::zeta_strip(kt, A, 8u, strip_bytes, stride);
    kt.xor_diff(in0, A, out_rows[0], strip_bytes);

    uint32_t mul_cnt = 0u;
    detail::short_kara_gf16_strip(kt, A, detail::kF2Tbl.w257_zeta, C, 256u,
                                  strip_bytes, stride, kara, &mul_cnt);
    kt.xor_acc(C + 255u * stride, in0, strip_bytes);
    detail::zeta_strip(kt, C, 8u, strip_bytes, stride);
    for (uint32_t k = 0u; k < 256u; ++k) {
        memcpy(out_rows[detail::kF2Tbl.g257_pow[k]],
               C + static_cast<size_t>(k) * stride,
               strip_bytes);
    }
    if (out_mul_count != nullptr) {
        *out_mul_count = mul_cnt;
    }
    return LYNX_SUCCESS;
}

} // namespace cyclic
} // namespace lynx
