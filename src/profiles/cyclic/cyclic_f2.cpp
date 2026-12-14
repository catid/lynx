// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#ifndef LYNX_ENFORCE_BASELINE_TU
#  define LYNX_ENFORCE_BASELINE_TU 1
#endif

#include "cyclic_f2.hpp"

#include <string.h>

namespace lynx {
namespace cyclic {

namespace {

inline bool bit_test(const uint64_t* words, uint32_t idx) noexcept {
    return ((words[idx >> 6u] >> (idx & 63u)) & uint64_t{1u}) != 0u;
}

inline void bit_set(uint64_t* words, uint32_t idx) noexcept {
    words[idx >> 6u] |= (uint64_t{1u} << (idx & 63u));
}

inline size_t lane_count_16(size_t subpacket_bytes) noexcept {
    return (subpacket_bytes / 2u) + (subpacket_bytes & 1u);
}

uint32_t gcd_u32(uint32_t a, uint32_t b) noexcept {
    while (b != 0u) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

constexpr uint8_t gf8_mul_ce(uint8_t a, uint8_t b) noexcept {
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

constexpr uint8_t gf8_pow_ce(uint8_t a, uint32_t e) noexcept {
    uint8_t res = 1u;
    uint8_t base = a;
    uint32_t exp = e;
    while (exp > 0u) {
        if ((exp & 1u) != 0u) {
            res = gf8_mul_ce(res, base);
        }
        base = gf8_mul_ce(base, base);
        exp >>= 1u;
    }
    return res;
}

struct F2RaderTables {
    uint8_t  g17_pow[16];
    uint8_t  g17_inv[16];
    uint16_t g257_pow[256];
    uint16_t g257_inv[256];
    uint8_t  w3;
    uint8_t  w5_zeta[4];
};

constexpr F2RaderTables make_rader_tables() noexcept {
    F2RaderTables t{};
    uint32_t cur17 = 1u;
    for (uint32_t k = 0u; k < 16u; ++k) {
        t.g17_pow[k] = static_cast<uint8_t>(cur17);
        cur17 = (cur17 * 3u) % 17u;
    }
    for (uint32_t m = 0u; m < 16u; ++m) {
        t.g17_inv[m] = t.g17_pow[(16u - m) & 15u];
    }

    uint32_t cur257 = 1u;
    for (uint32_t k = 0u; k < 256u; ++k) {
        t.g257_pow[k] = static_cast<uint16_t>(cur257);
        cur257 = (cur257 * 3u) % 257u;
    }
    for (uint32_t m = 0u; m < 256u; ++m) {
        t.g257_inv[m] = t.g257_pow[(256u - m) & 255u];
    }

    t.w3 = gf8_pow_ce(kGf8Gamma, 85u);
    const uint8_t b0 = gf8_pow_ce(kGf8Gamma, 51u);
    const uint8_t b1 = gf8_pow_ce(kGf8Gamma, 102u);
    const uint8_t b2 = gf8_pow_ce(kGf8Gamma, 204u);
    const uint8_t b3 = gf8_pow_ce(kGf8Gamma, 153u);
    t.w5_zeta[0] = static_cast<uint8_t>(b0 ^ b1 ^ b2 ^ b3);
    t.w5_zeta[1] = static_cast<uint8_t>(b1 ^ b3);
    t.w5_zeta[2] = static_cast<uint8_t>(b2 ^ b3);
    t.w5_zeta[3] = b3;
    return t;
}

constexpr F2RaderTables kRader = make_rader_tables();
static_assert(kRader.w5_zeta[0] == 1u, "w5 Zeta DC term must equal 1");
static_assert(kRader.g17_pow[8] == 16u, "3^8 mod 17 must equal 16");
static_assert(kRader.g257_pow[128] == 256u, "3^128 mod 257 must equal 256");

// Reduce degree-(< p) polynomial in-place modulo Phi_p(Z) using bit-packed phi_bits.
void reduce_mod_phi_u8(const F2Plan& plan, uint8_t* poly) noexcept {
    for (int32_t d = static_cast<int32_t>(plan.p) - 1; d >= static_cast<int32_t>(plan.alpha); --d) {
        const uint8_t c = poly[static_cast<uint32_t>(d)];
        if (c == 0u) {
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
                    poly[base + b] = static_cast<uint8_t>(poly[base + b] ^ c);
                }
            }
        }
    }
}

void reduce_mod_phi_u16(const F2Plan& plan, uint16_t* poly) noexcept {
    for (int32_t d = static_cast<int32_t>(plan.p) - 1; d >= static_cast<int32_t>(plan.alpha); --d) {
        const uint16_t c = poly[static_cast<uint32_t>(d)];
        if (c == 0u) {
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
                    poly[base + b] = static_cast<uint16_t>(poly[base + b] ^ c);
                }
            }
        }
    }
}

void reduce_mod_phi_chunk(const F2Plan& plan, uint8_t* poly_rows, size_t row_stride, size_t len) noexcept {
    for (int32_t d = static_cast<int32_t>(plan.p) - 1; d >= static_cast<int32_t>(plan.alpha); --d) {
        const uint8_t* hi = poly_rows + static_cast<size_t>(d) * row_stride;
        bool any_nz = false;
        for (size_t i = 0u; i < len; ++i) {
            if (hi[i] != 0u) {
                any_nz = true;
                break;
            }
        }
        if (!any_nz) {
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
                    uint8_t* dst = poly_rows + static_cast<size_t>(base + b) * row_stride;
                    for (size_t i = 0u; i < len; ++i) {
                        dst[i] = static_cast<uint8_t>(dst[i] ^ hi[i]);
                    }
                }
            }
        }
    }
}

void zeta16_gf8(uint8_t a[16]) noexcept {
    for (uint32_t bit = 0u; bit < 4u; ++bit) {
        const uint32_t step = 1u << bit;
        for (uint32_t i = 0u; i < 16u; ++i) {
            if ((i & step) == 0u) {
                a[i] = static_cast<uint8_t>(a[i] ^ a[i | step]);
            }
        }
    }
}

void zeta16_gf16(uint16_t a[16]) noexcept {
    for (uint32_t bit = 0u; bit < 4u; ++bit) {
        const uint32_t step = 1u << bit;
        for (uint32_t i = 0u; i < 16u; ++i) {
            if ((i & step) == 0u) {
                a[i] = static_cast<uint16_t>(a[i] ^ a[i | step]);
            }
        }
    }
}

void zeta256_gf16(uint16_t a[256]) noexcept {
    for (uint32_t bit = 0u; bit < 8u; ++bit) {
        const uint32_t step = 1u << bit;
        for (uint32_t i = 0u; i < 256u; ++i) {
            if ((i & step) == 0u) {
                a[i] = static_cast<uint16_t>(a[i] ^ a[i | step]);
            }
        }
    }
}

void dft3_gf8(uint8_t x0, uint8_t x1, uint8_t x2,
              uint8_t* y0, uint8_t* y1, uint8_t* y2) noexcept {
    const uint8_t s = static_cast<uint8_t>(x1 ^ x2);
    *y0 = static_cast<uint8_t>(x0 ^ s);
    const uint8_t t1 = static_cast<uint8_t>(x0 ^ x2 ^ gf8_mul(kRader.w3, s));
    *y1 = t1;
    *y2 = static_cast<uint8_t>(t1 ^ s);
}

void dft5_gf8(const uint8_t x[5], uint8_t y[5]) noexcept {
    const uint8_t a0 = x[1];
    const uint8_t a1 = x[3];
    const uint8_t a2 = x[4];
    const uint8_t a3 = x[2];

    const uint8_t a02 = static_cast<uint8_t>(a0 ^ a2);
    const uint8_t A1  = static_cast<uint8_t>(a1 ^ a3);
    const uint8_t A0  = static_cast<uint8_t>(a02 ^ A1);
    const uint8_t A2  = static_cast<uint8_t>(a2 ^ a3);
    const uint8_t A3  = a3;

    const uint8_t W1 = kRader.w5_zeta[1];
    const uint8_t W2 = kRader.w5_zeta[2];
    const uint8_t W3 = kRader.w5_zeta[3];

    const uint8_t p0 = gf8_mul(A0, W1);
    const uint8_t p1 = gf8_mul(A1, W2);
    const uint8_t p2 = gf8_mul(static_cast<uint8_t>(A0 ^ A1),
                               static_cast<uint8_t>(W1 ^ W2));
    const uint8_t p3 = gf8_mul(A0, W3);
    const uint8_t p4 = gf8_mul(A2, W1);

    const uint8_t C0 = A0;
    const uint8_t C1 = static_cast<uint8_t>(A1 ^ p0);
    const uint8_t C2 = static_cast<uint8_t>(A2 ^ p2 ^ p0 ^ p1);
    const uint8_t C3 = static_cast<uint8_t>(A3 ^ p3 ^ p1 ^ p4 ^ x[0]);

    const uint8_t c02 = static_cast<uint8_t>(C0 ^ C2);
    const uint8_t z1  = static_cast<uint8_t>(C1 ^ C3);
    const uint8_t z0  = static_cast<uint8_t>(c02 ^ z1);
    const uint8_t z2  = static_cast<uint8_t>(C2 ^ C3);
    const uint8_t z3  = C3;

    y[0] = static_cast<uint8_t>(x[0] ^ A0);
    y[1] = z0;
    y[2] = z1;
    y[3] = z3;
    y[4] = z2;
}

void dft17_gf8(const uint8_t in[17], uint8_t out[17], const uint8_t w17_z[16]) noexcept {
    uint8_t A[16];
    for (uint32_t m = 0u; m < 16u; ++m) {
        A[m] = in[kRader.g17_inv[m]];
    }
    zeta16_gf8(A);
    out[0] = static_cast<uint8_t>(in[0] ^ A[0]);

    uint8_t C[16];
    memset(C, 0, sizeof(C));
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint8_t ai = A[i];
        if (ai == 0u) {
            continue;
        }
        for (uint32_t j = 0u; i + j < 16u; ++j) {
            if (w17_z[j] != 0u) {
                C[i + j] = static_cast<uint8_t>(C[i + j] ^ gf8_mul(ai, w17_z[j]));
            }
        }
    }
    C[15] = static_cast<uint8_t>(C[15] ^ in[0]);
    zeta16_gf8(C);
    for (uint32_t k = 0u; k < 16u; ++k) {
        out[kRader.g17_pow[k]] = C[k];
    }
}

void dft17_gf16(const uint16_t in[17], uint16_t out[17], const uint16_t w17_z[16]) noexcept {
    uint16_t A[16];
    for (uint32_t m = 0u; m < 16u; ++m) {
        A[m] = in[kRader.g17_inv[m]];
    }
    zeta16_gf16(A);
    out[0] = static_cast<uint16_t>(in[0] ^ A[0]);

    uint16_t C[16];
    memset(C, 0, sizeof(C));
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint16_t ai = A[i];
        if (ai == 0u) {
            continue;
        }
        for (uint32_t j = 0u; i + j < 16u; ++j) {
            if (w17_z[j] != 0u) {
                C[i + j] = static_cast<uint16_t>(C[i + j] ^ gf16_mul(ai, w17_z[j]));
            }
        }
    }
    C[15] = static_cast<uint16_t>(C[15] ^ in[0]);
    zeta16_gf16(C);
    for (uint32_t k = 0u; k < 16u; ++k) {
        out[kRader.g17_pow[k]] = C[k];
    }
}

void dft257_gf16(const uint16_t in[257], uint16_t out[257], const uint16_t w257_z[256]) noexcept {
    uint16_t A[256];
    for (uint32_t m = 0u; m < 256u; ++m) {
        A[m] = in[kRader.g257_inv[m]];
    }
    zeta256_gf16(A);
    out[0] = static_cast<uint16_t>(in[0] ^ A[0]);

    uint16_t C[256];
    memset(C, 0, sizeof(C));
    for (uint32_t i = 0u; i < 256u; ++i) {
        const uint16_t ai = A[i];
        if (ai == 0u) {
            continue;
        }
        for (uint32_t j = 0u; i + j < 256u; ++j) {
            const uint16_t wj = w257_z[j];
            if (wj != 0u) {
                C[i + j] = static_cast<uint16_t>(C[i + j] ^ gf16_mul(ai, wj));
            }
        }
    }
    C[255] = static_cast<uint16_t>(C[255] ^ in[0]);
    zeta256_gf16(C);
    for (uint32_t k = 0u; k < 256u; ++k) {
        out[kRader.g257_pow[k]] = C[k];
    }
}

void dft255_gf8(const F2Plan& plan, const uint8_t in[255], uint8_t out[255]) noexcept {
    uint8_t grid[3][5][17];
    for (uint32_t n1 = 0u; n1 < 3u; ++n1) {
        for (uint32_t n2 = 0u; n2 < 5u; ++n2) {
            for (uint32_t n3 = 0u; n3 < 17u; ++n3) {
                const uint32_t idx = (85u * n1 + 51u * n2 + 120u * n3) % 255u;
                grid[n1][n2][n3] = in[idx];
            }
        }
    }
    for (uint32_t n2 = 0u; n2 < 5u; ++n2) {
        for (uint32_t n3 = 0u; n3 < 17u; ++n3) {
            uint8_t y0 = 0u;
            uint8_t y1 = 0u;
            uint8_t y2 = 0u;
            dft3_gf8(grid[0][n2][n3], grid[1][n2][n3], grid[2][n2][n3], &y0, &y1, &y2);
            grid[0][n2][n3] = y0;
            grid[1][n2][n3] = y1;
            grid[2][n2][n3] = y2;
        }
    }
    for (uint32_t k1 = 0u; k1 < 3u; ++k1) {
        for (uint32_t n3 = 0u; n3 < 17u; ++n3) {
            uint8_t v_in[5];
            uint8_t v_out[5];
            for (uint32_t n2 = 0u; n2 < 5u; ++n2) {
                v_in[n2] = grid[k1][n2][n3];
            }
            dft5_gf8(v_in, v_out);
            for (uint32_t k2 = 0u; k2 < 5u; ++k2) {
                grid[k1][k2][n3] = v_out[k2];
            }
        }
    }
    for (uint32_t k1 = 0u; k1 < 3u; ++k1) {
        for (uint32_t k2 = 0u; k2 < 5u; ++k2) {
            uint8_t v_out[17];
            dft17_gf8(grid[k1][k2], v_out, plan.w17_zeta8);
            for (uint32_t k3 = 0u; k3 < 17u; ++k3) {
                const uint32_t idx = (85u * k1 + 51u * k2 + 120u * k3) % 255u;
                out[idx] = v_out[k3];
            }
        }
    }
}

void idft255_gf8_mod_phi(const F2Plan& plan, const uint8_t spec[255], uint8_t out_alpha[128]) noexcept {
    uint8_t tmp[255];
    dft255_gf8(plan, spec, tmp);
    uint8_t poly[255];
    poly[0] = tmp[0];
    for (uint32_t i = 1u; i < 255u; ++i) {
        poly[i] = tmp[255u - i];
    }
    reduce_mod_phi_u8(plan, poly);
    memcpy(out_alpha, poly, 128u);
}

void dft4369_gf16(const F2Plan& plan,
                  const uint16_t* in,
                  uint16_t* out,
                  uint16_t* grid) noexcept {
    for (uint32_t n1 = 0u; n1 < 17u; ++n1) {
        for (uint32_t n2 = 0u; n2 < 257u; ++n2) {
            const uint32_t idx = (2313u * n1 + 2057u * n2) % 4369u;
            grid[n1 * 257u + n2] = in[idx];
        }
    }
    for (uint32_t n2 = 0u; n2 < 257u; ++n2) {
        uint16_t col_in[17];
        uint16_t col_out[17];
        for (uint32_t n1 = 0u; n1 < 17u; ++n1) {
            col_in[n1] = grid[n1 * 257u + n2];
        }
        dft17_gf16(col_in, col_out, plan.w17_zeta16);
        for (uint32_t k1 = 0u; k1 < 17u; ++k1) {
            grid[k1 * 257u + n2] = col_out[k1];
        }
    }
    for (uint32_t k1 = 0u; k1 < 17u; ++k1) {
        uint16_t row_out[257];
        dft257_gf16(grid + k1 * 257u, row_out, plan.w257_zeta16);
        for (uint32_t k2 = 0u; k2 < 257u; ++k2) {
            const uint32_t idx = (2313u * k1 + 2057u * k2) % 4369u;
            out[idx] = row_out[k2];
        }
    }
}

void dft_p_gf16(const F2Plan& plan, const uint16_t* in, uint16_t* out, uint16_t* tmp) noexcept {
    if (plan.p == 257u) {
        dft257_gf16(in, out, plan.w257_zeta16);
    } else {
        dft4369_gf16(plan, in, out, tmp);
    }
}

void idft_p_gf16_mod_phi(const F2Plan& plan,
                         const uint16_t* spec,
                         uint16_t* out_alpha,
                         uint16_t* tmp1,
                         uint16_t* tmp2) noexcept {
    dft_p_gf16(plan, spec, tmp1, tmp2);
    tmp2[0] = tmp1[0];
    for (uint32_t i = 1u; i < plan.p; ++i) {
        tmp2[i] = tmp1[plan.p - i];
    }
    reduce_mod_phi_u16(plan, tmp2);
    memcpy(out_alpha, tmp2, static_cast<size_t>(plan.alpha) * sizeof(uint16_t));
}

void f2_poly_mul_binom(uint8_t* poly, uint32_t* deg, uint32_t shift) noexcept {
    const uint32_t d = *deg;
    for (int32_t i = static_cast<int32_t>(d); i >= 0; --i) {
        const uint32_t ui = static_cast<uint32_t>(i);
        poly[ui + shift] = static_cast<uint8_t>(poly[ui + shift] ^ poly[ui]);
    }
    *deg = d + shift;
}

bool f2_poly_div_exact(const uint8_t* num,
                       uint32_t num_deg,
                       const uint8_t* den,
                       uint32_t den_deg,
                       uint8_t* quot,
                       uint32_t* out_deg,
                       uint8_t* rem) noexcept {
    if (num_deg < den_deg || den[den_deg] == 0u) {
        return false;
    }
    memcpy(rem, num, static_cast<size_t>(num_deg) + 1u);
    const uint32_t q_deg = num_deg - den_deg;
    memset(quot, 0, static_cast<size_t>(q_deg) + 1u);
    for (int32_t d = static_cast<int32_t>(num_deg); d >= static_cast<int32_t>(den_deg); --d) {
        const uint32_t ud = static_cast<uint32_t>(d);
        if (rem[ud] == 0u) {
            continue;
        }
        const uint32_t shift = ud - den_deg;
        quot[shift] = 1u;
        for (uint32_t j = 0u; j <= den_deg; ++j) {
            if (den[j] != 0u) {
                rem[shift + j] = static_cast<uint8_t>(rem[shift + j] ^ 1u);
            }
        }
    }
    for (uint32_t i = 0u; i < den_deg; ++i) {
        if (rem[i] != 0u) {
            return false;
        }
    }
    *out_deg = q_deg;
    return true;
}

bool build_p255_basis_inv(F2Plan* plan) noexcept {
    uint64_t mat_lo[128];
    uint64_t mat_hi[128];
    uint64_t inv_lo[128];
    uint64_t inv_hi[128];
    memset(mat_lo, 0, sizeof(mat_lo));
    memset(mat_hi, 0, sizeof(mat_hi));
    memset(inv_lo, 0, sizeof(inv_lo));
    memset(inv_hi, 0, sizeof(inv_hi));

    for (uint32_t i = 0u; i < 64u; ++i) {
        inv_lo[i] = uint64_t{1u} << i;
    }
    for (uint32_t i = 64u; i < 128u; ++i) {
        inv_hi[i] = uint64_t{1u} << (i - 64u);
    }

    for (uint32_t a = 0u; a < 16u; ++a) {
        for (uint32_t b = 0u; b < 8u; ++b) {
            const uint32_t col = a * 8u + b;
            uint8_t poly[255];
            memset(poly, 0, sizeof(poly));
            poly[(15u * a + b) % 255u] = 1u;
            reduce_mod_phi_u8(*plan, poly);
            for (uint32_t row = 0u; row < 128u; ++row) {
                if (poly[row] != 0u) {
                    if (col < 64u) {
                        mat_lo[row] |= (uint64_t{1u} << col);
                    } else {
                        mat_hi[row] |= (uint64_t{1u} << (col - 64u));
                    }
                }
            }
        }
    }

    for (uint32_t col = 0u; col < 128u; ++col) {
        const uint64_t bit = uint64_t{1u} << (col & 63u);
        uint32_t piv = col;
        while (piv < 128u) {
            const uint64_t w = (col < 64u) ? mat_lo[piv] : mat_hi[piv];
            if ((w & bit) != 0u) {
                break;
            }
            ++piv;
        }
        if (piv == 128u) {
            return false;
        }
        if (piv != col) {
            uint64_t t = mat_lo[col]; mat_lo[col] = mat_lo[piv]; mat_lo[piv] = t;
            t = mat_hi[col]; mat_hi[col] = mat_hi[piv]; mat_hi[piv] = t;
            t = inv_lo[col]; inv_lo[col] = inv_lo[piv]; inv_lo[piv] = t;
            t = inv_hi[col]; inv_hi[col] = inv_hi[piv]; inv_hi[piv] = t;
        }
        for (uint32_t row = 0u; row < 128u; ++row) {
            if (row == col) {
                continue;
            }
            const uint64_t w = (col < 64u) ? mat_lo[row] : mat_hi[row];
            if ((w & bit) != 0u) {
                mat_lo[row] ^= mat_lo[col];
                mat_hi[row] ^= mat_hi[col];
                inv_lo[row] ^= inv_lo[col];
                inv_hi[row] ^= inv_hi[col];
            }
        }
    }

    for (uint32_t i = 0u; i < 64u; ++i) {
        plan->p255_tb_inv_lo[i] = inv_lo[i];
        plan->p255_tb_inv_hi[i] = inv_hi[i];
    }
    return true;
}

inline uint8_t read_lane8(const uint8_t* shard,
                          uint32_t u,
                          size_t subpacket_bytes,
                          size_t lane_l) noexcept {
    return shard[static_cast<size_t>(u) * subpacket_bytes + lane_l];
}

inline void write_lane8(uint8_t* shard,
                        uint32_t u,
                        size_t subpacket_bytes,
                        size_t lane_l,
                        uint8_t val) noexcept {
    shard[static_cast<size_t>(u) * subpacket_bytes + lane_l] = val;
}

inline uint16_t read_lane16(const uint8_t* shard,
                            uint32_t u,
                            size_t subpacket_bytes,
                            size_t lane_l) noexcept {
    const size_t base = static_cast<size_t>(u) * subpacket_bytes + 2u * lane_l;
    const uint8_t lo = shard[base];
    const uint8_t hi = (2u * lane_l + 1u < subpacket_bytes) ? shard[base + 1u] : 0u;
    return static_cast<uint16_t>(static_cast<uint16_t>(lo) |
                                 (static_cast<uint16_t>(hi) << 8u));
}

inline void write_lane16(uint8_t* shard,
                         uint32_t u,
                         size_t subpacket_bytes,
                         size_t lane_l,
                         uint16_t val) noexcept {
    const size_t base = static_cast<size_t>(u) * subpacket_bytes + 2u * lane_l;
    shard[base] = static_cast<uint8_t>(val & 0xFFu);
    if (2u * lane_l + 1u < subpacket_bytes) {
        shard[base + 1u] = static_cast<uint8_t>(val >> 8u);
    }
}

bool verify_lane_ring8(const F2Plan& plan,
                       const uint8_t* const* shards,
                       size_t subpacket_bytes,
                       size_t lane_l,
                       const uint32_t* override_pos,
                       uint32_t override_count,
                       const uint8_t* rec_spatial) noexcept {
    int32_t ov_idx[kMaxNodes];
    for (uint32_t j = 0u; j < plan.n; ++j) {
        ov_idx[j] = -1;
    }
    for (uint32_t i = 0u; i < override_count; ++i) {
        ov_idx[override_pos[i]] = static_cast<int32_t>(i);
    }

    uint8_t acc[255];
    for (uint32_t row = 0u; row < plan.r; ++row) {
        memset(acc, 0, 255u);
        for (uint32_t j = 0u; j < plan.n; ++j) {
            const uint32_t shift = (row * j) % 255u;
            if (ov_idx[j] >= 0) {
                const uint8_t* src = rec_spatial + static_cast<size_t>(ov_idx[j]) * 128u;
                for (uint32_t u = 0u; u < 128u; ++u) {
                    const uint32_t dst_u = (u + shift) % 255u;
                    acc[dst_u] = static_cast<uint8_t>(acc[dst_u] ^ src[u]);
                }
            } else {
                const uint8_t* sj = shards[j];
                for (uint32_t u = 0u; u < 128u; ++u) {
                    const uint32_t dst_u = (u + shift) % 255u;
                    acc[dst_u] = static_cast<uint8_t>(
                        acc[dst_u] ^ read_lane8(sj, u, subpacket_bytes, lane_l));
                }
            }
        }
        reduce_mod_phi_u8(plan, acc);
        for (uint32_t u = 0u; u < 128u; ++u) {
            if (acc[u] != 0u) {
                return false;
            }
        }
    }
    return true;
}

bool verify_lane_ring16(const F2Plan& plan,
                        const uint8_t* const* shards,
                        size_t subpacket_bytes,
                        size_t lane_l,
                        const uint32_t* override_pos,
                        uint32_t override_count,
                        const uint16_t* rec_spatial,
                        uint16_t* tmp_p) noexcept {
    int32_t ov_idx[kMaxNodes];
    for (uint32_t j = 0u; j < plan.n; ++j) {
        ov_idx[j] = -1;
    }
    for (uint32_t i = 0u; i < override_count; ++i) {
        ov_idx[override_pos[i]] = static_cast<int32_t>(i);
    }

    const uint32_t p = plan.p;
    const uint32_t alpha = plan.alpha;
    for (uint32_t row = 0u; row < plan.r; ++row) {
        memset(tmp_p, 0, static_cast<size_t>(p) * sizeof(uint16_t));
        for (uint32_t j = 0u; j < plan.n; ++j) {
            const uint32_t shift = (row * j) % p;
            if (ov_idx[j] >= 0) {
                const uint16_t* src = rec_spatial + static_cast<size_t>(ov_idx[j]) * alpha;
                for (uint32_t u = 0u; u < alpha; ++u) {
                    const uint32_t dst_u = (u + shift >= p) ? (u + shift - p) : (u + shift);
                    tmp_p[dst_u] = static_cast<uint16_t>(tmp_p[dst_u] ^ src[u]);
                }
            } else {
                const uint8_t* sj = shards[j];
                for (uint32_t u = 0u; u < alpha; ++u) {
                    const uint32_t dst_u = (u + shift >= p) ? (u + shift - p) : (u + shift);
                    tmp_p[dst_u] = static_cast<uint16_t>(
                        tmp_p[dst_u] ^ read_lane16(sj, u, subpacket_bytes, lane_l));
                }
            }
        }
        reduce_mod_phi_u16(plan, tmp_p);
        for (uint32_t u = 0u; u < alpha; ++u) {
            if (tmp_p[u] != 0u) {
                return false;
            }
        }
    }
    return true;
}

bool build_orbit_inverses8(const F2Plan& plan,
                           const uint32_t* pos,
                           uint32_t cnt,
                           uint8_t* inv_orbits,
                           uint8_t* mat_work) noexcept {
    const size_t stride = static_cast<size_t>(cnt) * cnt;
    uint8_t* mat = mat_work;
    uint8_t* work = mat_work + stride;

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
        if (!gf8_mat_inv(mat, inv_orbits + static_cast<size_t>(o) * stride, cnt, work)) {
            return false;
        }
    }
    return true;
}

bool build_orbit_inverses16(const F2Plan& plan,
                            const uint32_t* pos,
                            uint32_t cnt,
                            uint16_t* inv_orbits,
                            uint16_t* mat_work) noexcept {
    const size_t stride = static_cast<size_t>(cnt) * cnt;
    uint16_t* mat = mat_work;
    uint16_t* work = mat_work + stride;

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
        if (!gf16_mat_inv(mat, inv_orbits + static_cast<size_t>(o) * stride, cnt, work)) {
            return false;
        }
    }
    return true;
}

void solve_erasure_lane8(const F2Plan& plan,
                         const uint8_t* const* shards,
                         const uint32_t* erasure_pos,
                         uint32_t cnt,
                         size_t subpacket_bytes,
                         size_t lane_l,
                         const uint8_t* inv_orbits,
                         uint8_t* cur_inv,
                         uint8_t* synd_spatial,
                         uint8_t* synd_spec,
                         uint8_t* rec_spec,
                         uint8_t* rec_spatial) noexcept {
    uint8_t is_erased[kMaxNodes];
    memset(is_erased, 0, sizeof(is_erased));
    for (uint32_t i = 0u; i < cnt; ++i) {
        is_erased[erasure_pos[i]] = 1u;
    }

    for (uint32_t row = 0u; row < cnt; ++row) {
        uint8_t* s_row = synd_spatial + static_cast<size_t>(row) * 255u;
        memset(s_row, 0, 255u);
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (is_erased[j] != 0u) {
                continue;
            }
            const uint32_t shift = (row * j) % 255u;
            const uint8_t* sj = shards[j];
            for (uint32_t u = 0u; u < 128u; ++u) {
                const uint32_t dst_u = (u + shift) % 255u;
                s_row[dst_u] = static_cast<uint8_t>(
                    s_row[dst_u] ^ read_lane8(sj, u, subpacket_bytes, lane_l));
            }
        }
        dft255_gf8(plan, s_row, synd_spec + static_cast<size_t>(row) * 255u);
    }

    memset(rec_spec, 0, static_cast<size_t>(cnt) * 255u);
    const size_t stride = static_cast<size_t>(cnt) * cnt;
    for (uint32_t o = 0u; o < plan.num_orbits; ++o) {
        memcpy(cur_inv, inv_orbits + static_cast<size_t>(o) * stride, stride);
        uint32_t k_bin = plan.orbit_reps[o];
        for (uint32_t step = 0u; step < 8u; ++step) {
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint8_t* inv_row = cur_inv + static_cast<size_t>(i) * cnt;
                uint8_t acc = 0u;
                for (uint32_t row = 0u; row < cnt; ++row) {
                    const uint8_t sv = synd_spec[static_cast<size_t>(row) * 255u + k_bin];
                    if (sv != 0u) {
                        acc = static_cast<uint8_t>(acc ^ gf8_mul(inv_row[row], sv));
                    }
                }
                rec_spec[static_cast<size_t>(i) * 255u + k_bin] = acc;
            }
            if (step + 1u < 8u) {
                for (size_t idx = 0u; idx < stride; ++idx) {
                    cur_inv[idx] = gf8_mul(cur_inv[idx], cur_inv[idx]);
                }
                k_bin = (k_bin * 2u) % 255u;
            }
        }
    }

    for (uint32_t i = 0u; i < cnt; ++i) {
        idft255_gf8_mod_phi(plan,
                            rec_spec + static_cast<size_t>(i) * 255u,
                            rec_spatial + static_cast<size_t>(i) * 128u);
    }
}

void solve_erasure_lane16(const F2Plan& plan,
                          const uint8_t* const* shards,
                          const uint32_t* erasure_pos,
                          uint32_t cnt,
                          size_t subpacket_bytes,
                          size_t lane_l,
                          const uint16_t* inv_orbits,
                          uint16_t* cur_inv,
                          uint16_t* synd_spatial,
                          uint16_t* synd_spec,
                          uint16_t* rec_spec,
                          uint16_t* rec_spatial,
                          uint16_t* dft_tmp1,
                          uint16_t* dft_tmp2) noexcept {
    uint8_t is_erased[kMaxNodes];
    memset(is_erased, 0, sizeof(is_erased));
    for (uint32_t i = 0u; i < cnt; ++i) {
        is_erased[erasure_pos[i]] = 1u;
    }

    const uint32_t p = plan.p;
    const uint32_t alpha = plan.alpha;

    for (uint32_t row = 0u; row < cnt; ++row) {
        uint16_t* s_row = synd_spatial + static_cast<size_t>(row) * p;
        memset(s_row, 0, static_cast<size_t>(p) * sizeof(uint16_t));
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (is_erased[j] != 0u) {
                continue;
            }
            const uint32_t shift = (row * j) % p;
            const uint8_t* sj = shards[j];
            for (uint32_t u = 0u; u < alpha; ++u) {
                const uint32_t dst_u = (u + shift >= p) ? (u + shift - p) : (u + shift);
                s_row[dst_u] = static_cast<uint16_t>(
                    s_row[dst_u] ^ read_lane16(sj, u, subpacket_bytes, lane_l));
            }
        }
        dft_p_gf16(plan, s_row, synd_spec + static_cast<size_t>(row) * p, dft_tmp1);
    }

    memset(rec_spec, 0, static_cast<size_t>(cnt) * p * sizeof(uint16_t));
    const size_t stride = static_cast<size_t>(cnt) * cnt;
    for (uint32_t o = 0u; o < plan.num_orbits; ++o) {
        memcpy(cur_inv, inv_orbits + static_cast<size_t>(o) * stride, stride * sizeof(uint16_t));
        uint32_t k_bin = plan.orbit_reps[o];
        for (uint32_t step = 0u; step < 16u; ++step) {
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint16_t* inv_row = cur_inv + static_cast<size_t>(i) * cnt;
                uint16_t acc = 0u;
                for (uint32_t row = 0u; row < cnt; ++row) {
                    const uint16_t sv = synd_spec[static_cast<size_t>(row) * p + k_bin];
                    if (sv != 0u) {
                        acc = static_cast<uint16_t>(acc ^ gf16_mul(inv_row[row], sv));
                    }
                }
                rec_spec[static_cast<size_t>(i) * p + k_bin] = acc;
            }
            if (step + 1u < 16u) {
                for (size_t idx = 0u; idx < stride; ++idx) {
                    cur_inv[idx] = gf16_mul(cur_inv[idx], cur_inv[idx]);
                }
                k_bin = (k_bin * 2u) % p;
            }
        }
    }

    for (uint32_t i = 0u; i < cnt; ++i) {
        idft_p_gf16_mod_phi(plan,
                            rec_spec + static_cast<size_t>(i) * p,
                            rec_spatial + static_cast<size_t>(i) * alpha,
                            dft_tmp1,
                            dft_tmp2);
    }
}

} // namespace

LynxResult f2_validate_config(LynxProfile profile,
                              uint32_t k,
                              uint32_t r,
                              uint32_t l,
                              LynxLayout layout,
                              uint64_t shard_bytes) noexcept {
    uint32_t alpha = 0u;
    uint32_t max_n = 0u;
    if (profile == static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_F2_255)) {
        alpha = 128u;
        max_n = 255u;
    } else if (profile == static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_F2_257)) {
        alpha = 256u;
        max_n = 256u;
    } else if (profile == static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_F2_4369)) {
        alpha = 4096u;
        max_n = 256u;
    } else {
        return LYNX_UNSUPPORTED;
    }

    if (l != 0u || k == 0u || r == 0u) {
        return LYNX_INVALID_GEOMETRY;
    }
    const uint64_t n64 = static_cast<uint64_t>(k) + static_cast<uint64_t>(r);
    if (n64 > max_n) {
        return LYNX_INVALID_GEOMETRY;
    }
    if (layout != static_cast<LynxLayout>(LYNX_LAYOUT_AUTO) &&
        layout != static_cast<LynxLayout>(LYNX_LAYOUT_LINEAR)) {
        return LYNX_UNSUPPORTED;
    }
    if (shard_bytes != 0u) {
        const uint64_t grid = 64u * static_cast<uint64_t>(alpha);
        if (shard_bytes < grid || (shard_bytes % grid) != 0u) {
            return LYNX_INVALID_SIZE;
        }
    }
    return LYNX_SUCCESS;
}

LynxResult f2_plan_init(F2Plan* plan,
                        LynxProfile profile,
                        uint32_t k,
                        uint32_t r) noexcept {
    if (plan == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const LynxResult vr = f2_validate_config(
        profile, k, r, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_LINEAR), 0u);
    if (vr != LYNX_SUCCESS) {
        return vr;
    }

    memset(plan, 0, sizeof(*plan));
    plan->profile = profile;
    plan->k = k;
    plan->r = r;
    plan->n = k + r;

    if (profile == static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_F2_255)) {
        plan->field_bits = 8u;
        plan->p = 255u;
        plan->alpha = 128u;
        plan->phi_words = 2u;
        plan->omega = kGf8Gamma;
        plan->w17 = gf8_pow(kGf8Gamma, 120u);

        uint8_t num[282];
        memset(num, 0, sizeof(num));
        num[0] = 1u;
        num[255] = 1u;
        uint32_t deg = 255u;
        f2_poly_mul_binom(num, &deg, 3u);
        f2_poly_mul_binom(num, &deg, 5u);
        f2_poly_mul_binom(num, &deg, 17u);

        const uint32_t divs[4] = {1u, 15u, 51u, 85u};
        uint8_t cur[282];
        uint8_t q[282];
        uint8_t rem[282];
        memcpy(cur, num, sizeof(cur));
        for (uint32_t di = 0u; di < 4u; ++di) {
            uint8_t den[86];
            memset(den, 0, sizeof(den));
            den[0] = 1u;
            den[divs[di]] = 1u;
            uint32_t next_deg = 0u;
            if (!f2_poly_div_exact(cur, deg, den, divs[di], q, &next_deg, rem)) {
                return LYNX_INTERNAL_ERROR;
            }
            memcpy(cur, q, static_cast<size_t>(next_deg) + 1u);
            deg = next_deg;
        }
        if (deg != 128u || cur[128] != 1u) {
            return LYNX_INTERNAL_ERROR;
        }
        for (uint32_t i = 0u; i < 128u; ++i) {
            if (cur[i] != 0u) {
                bit_set(plan->phi_bits, i);
            }
        }

        for (uint32_t j = 0u; j < 16u; ++j) {
            plan->w17_zeta8[j] = gf8_pow(static_cast<uint8_t>(plan->w17), kRader.g17_pow[j]);
        }
        zeta16_gf8(plan->w17_zeta8);

        if (!build_p255_basis_inv(plan)) {
            return LYNX_INTERNAL_ERROR;
        }
    } else if (profile == static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_F2_257)) {
        plan->field_bits = 16u;
        plan->p = 257u;
        plan->alpha = 256u;
        plan->phi_words = 4u;
        plan->omega = kGf16W257;
        plan->w257 = kGf16W257;

        for (uint32_t wi = 0u; wi < 4u; ++wi) {
            plan->phi_bits[wi] = ~uint64_t{0u};
        }
        for (uint32_t j = 0u; j < 256u; ++j) {
            plan->w257_zeta16[j] = gf16_pow(plan->w257, kRader.g257_pow[j]);
        }
        zeta256_gf16(plan->w257_zeta16);

        for (uint32_t t = 1u; t <= 128u; ++t) {
            bit_set(plan->is_qr257_bits, (t * t) % 257u);
        }
    } else {
        plan->field_bits = 16u;
        plan->p = 4369u;
        plan->alpha = 4096u;
        plan->phi_words = 64u;
        plan->omega = kGf16W4369;
        plan->w17 = gf16_pow(kGf16W4369, 2313u);
        plan->w257 = gf16_pow(kGf16W4369, 2057u);

        uint8_t num[4113];
        uint8_t den[17];
        uint8_t q[4097];
        uint8_t rem[4113];
        memset(num, 0, sizeof(num));
        for (uint32_t a = 0u; a <= 16u; ++a) {
            num[257u * a] = 1u;
        }
        memset(den, 1, sizeof(den));
        uint32_t q_deg = 0u;
        if (!f2_poly_div_exact(num, 4112u, den, 16u, q, &q_deg, rem) ||
            q_deg != 4096u || q[4096] != 1u) {
            return LYNX_INTERNAL_ERROR;
        }
        for (uint32_t i = 0u; i < 4096u; ++i) {
            if (q[i] != 0u) {
                bit_set(plan->phi_bits, i);
            }
        }

        for (uint32_t j = 0u; j < 16u; ++j) {
            plan->w17_zeta16[j] = gf16_pow(plan->w17, kRader.g17_pow[j]);
        }
        zeta16_gf16(plan->w17_zeta16);
        for (uint32_t j = 0u; j < 256u; ++j) {
            plan->w257_zeta16[j] = gf16_pow(plan->w257, kRader.g257_pow[j]);
        }
        zeta256_gf16(plan->w257_zeta16);
    }

    uint64_t visited[kF2PrimBitWords];
    memset(visited, 0, sizeof(visited));
    plan->num_orbits = 0u;
    for (uint32_t k_bin = 1u; k_bin < plan->p; ++k_bin) {
        if (gcd_u32(k_bin, plan->p) == 1u) {
            bit_set(plan->is_prim_bits, k_bin);
            if (!bit_test(visited, k_bin)) {
                if (plan->num_orbits >= kF2MaxOrbits) {
                    return LYNX_INTERNAL_ERROR;
                }
                plan->orbit_reps[plan->num_orbits++] = static_cast<uint16_t>(k_bin);
                uint32_t cur = k_bin;
                for (uint32_t s = 0u; s < plan->field_bits; ++s) {
                    bit_set(visited, cur);
                    cur = (cur * 2u) % plan->p;
                }
            }
        }
    }
    if (plan->num_orbits * plan->field_bits != plan->alpha) {
        return LYNX_INTERNAL_ERROR;
    }
    return LYNX_SUCCESS;
}

size_t f2_scratch_bytes(const F2Plan& plan) noexcept {
    const size_t elem_sz = (plan.field_bits == 8u) ? sizeof(uint8_t) : sizeof(uint16_t);
    const size_t r2 = static_cast<size_t>(plan.r) * static_cast<size_t>(plan.r);
    const size_t inv_orbits = static_cast<size_t>(plan.num_orbits) * r2;
    const size_t mat_work = 3u * r2;
    const size_t rp = static_cast<size_t>(plan.r) * static_cast<size_t>(plan.p);
    const size_t ra = static_cast<size_t>(plan.r) * static_cast<size_t>(plan.alpha);
    const size_t dft_tmps = 2u * static_cast<size_t>(plan.p);
    return (inv_orbits + mat_work + 3u * rp + ra + dft_tmps) * elem_sz + 64u;
}

LynxResult f2_encode(const F2Plan& plan,
                     const uint8_t* const* data_shards,
                     uint8_t* const* parity_shards,
                     size_t subpacket_bytes,
                     void* scratch,
                     size_t scratch_bytes) noexcept {
    size_t shard_bytes = 0u;
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, &shard_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    const size_t req_scratch = f2_scratch_bytes(plan);
    if (data_shards == nullptr || parity_shards == nullptr || scratch == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (scratch_bytes < req_scratch) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    const ByteSpan meta_in[3] = {
        {&plan, sizeof(plan)},
        {data_shards, static_cast<size_t>(plan.k) * sizeof(const uint8_t*)},
        {parity_shards, static_cast<size_t>(plan.r) * sizeof(uint8_t*)},
    };
    if (span_overlaps_any(scratch, req_scratch, meta_in, 3u)) {
        return LYNX_OVERLAP;
    }
    for (uint32_t j = 0u; j < plan.k; ++j) {
        if (data_shards[j] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(scratch, req_scratch, data_shards[j], shard_bytes)) {
            return LYNX_OVERLAP;
        }
    }
    for (uint32_t p = 0u; p < plan.r; ++p) {
        if (parity_shards[p] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (span_overlaps_any(parity_shards[p], shard_bytes, meta_in, 3u) ||
            spans_overlap(scratch, req_scratch, parity_shards[p], shard_bytes)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t j = 0u; j < plan.k; ++j) {
            if (spans_overlap(parity_shards[p], shard_bytes, data_shards[j], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
        for (uint32_t p2 = p + 1u; p2 < plan.r; ++p2) {
            if (spans_overlap(parity_shards[p], shard_bytes, parity_shards[p2], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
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

    const size_t r2 = static_cast<size_t>(plan.r) * static_cast<size_t>(plan.r);
    const size_t rp = static_cast<size_t>(plan.r) * static_cast<size_t>(plan.p);
    const size_t ra = static_cast<size_t>(plan.r) * static_cast<size_t>(plan.alpha);

    if (plan.field_bits == 8u) {
        uint8_t* ptr = static_cast<uint8_t*>(scratch);
        uint8_t* inv_orbits   = ptr; ptr += static_cast<size_t>(plan.num_orbits) * r2;
        uint8_t* mat_work     = ptr; ptr += 2u * r2;
        uint8_t* cur_inv      = ptr; ptr += r2;
        uint8_t* synd_spatial = ptr; ptr += rp;
        uint8_t* synd_spec    = ptr; ptr += rp;
        uint8_t* rec_spec     = ptr; ptr += rp;
        uint8_t* rec_spatial  = ptr;

        if (!build_orbit_inverses8(plan, parity_pos, plan.r, inv_orbits, mat_work)) {
            return LYNX_INTERNAL_ERROR;
        }
        for (size_t lane = 0u; lane < subpacket_bytes; ++lane) {
            solve_erasure_lane8(plan, all_shards, parity_pos, plan.r, subpacket_bytes, lane,
                                inv_orbits, cur_inv, synd_spatial, synd_spec, rec_spec, rec_spatial);
            for (uint32_t p = 0u; p < plan.r; ++p) {
                const uint8_t* src = rec_spatial + static_cast<size_t>(p) * plan.alpha;
                for (uint32_t u = 0u; u < plan.alpha; ++u) {
                    write_lane8(parity_shards[p], u, subpacket_bytes, lane, src[u]);
                }
            }
        }
    } else {
        uintptr_t addr = reinterpret_cast<uintptr_t>(scratch);
        addr = (addr + 1u) & ~uintptr_t{1u};
        uint16_t* ptr = reinterpret_cast<uint16_t*>(addr);
        uint16_t* inv_orbits   = ptr; ptr += static_cast<size_t>(plan.num_orbits) * r2;
        uint16_t* mat_work     = ptr; ptr += 2u * r2;
        uint16_t* cur_inv      = ptr; ptr += r2;
        uint16_t* synd_spatial = ptr; ptr += rp;
        uint16_t* synd_spec    = ptr; ptr += rp;
        uint16_t* rec_spec     = ptr; ptr += rp;
        uint16_t* rec_spatial  = ptr; ptr += ra;
        uint16_t* dft_tmp1     = ptr; ptr += plan.p;
        uint16_t* dft_tmp2     = ptr;

        if (!build_orbit_inverses16(plan, parity_pos, plan.r, inv_orbits, mat_work)) {
            return LYNX_INTERNAL_ERROR;
        }
        const size_t num_lanes = lane_count_16(subpacket_bytes);
        for (size_t lane = 0u; lane < num_lanes; ++lane) {
            solve_erasure_lane16(plan, all_shards, parity_pos, plan.r, subpacket_bytes, lane,
                                 inv_orbits, cur_inv, synd_spatial, synd_spec, rec_spec,
                                 rec_spatial, dft_tmp1, dft_tmp2);
            for (uint32_t p = 0u; p < plan.r; ++p) {
                const uint16_t* src = rec_spatial + static_cast<size_t>(p) * plan.alpha;
                for (uint32_t u = 0u; u < plan.alpha; ++u) {
                    write_lane16(parity_shards[p], u, subpacket_bytes, lane, src[u]);
                }
            }
        }
    }
    return LYNX_SUCCESS;
}

LynxResult f2_verify(const F2Plan& plan,
                     const uint8_t* const* shards,
                     size_t subpacket_bytes) noexcept {
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, nullptr);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (shards[j] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
    }

    if (plan.field_bits == 8u) {
        for (size_t lane = 0u; lane < subpacket_bytes; ++lane) {
            if (!verify_lane_ring8(plan, shards, subpacket_bytes, lane, nullptr, 0u, nullptr)) {
                return LYNX_INTEGRITY_FAILURE;
            }
        }
    } else {
        uint16_t tmp_p[kF2MaxP];
        const size_t num_lanes = lane_count_16(subpacket_bytes);
        for (size_t lane = 0u; lane < num_lanes; ++lane) {
            if (!verify_lane_ring16(plan, shards, subpacket_bytes, lane,
                                    nullptr, 0u, nullptr, tmp_p)) {
                return LYNX_INTEGRITY_FAILURE;
            }
        }
    }
    return LYNX_SUCCESS;
}

LynxResult f2_single_repair_helper_mask(const F2Plan& plan,
                                        uint32_t target,
                                        uint32_t helper,
                                        uint8_t* mask,
                                        uint32_t* out_count) noexcept {
    if (target >= plan.n || helper >= plan.n || target == helper || mask == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if ((plan.p == 255u && plan.r < 16u) || (plan.p != 255u && plan.r < 2u)) {
        return LYNX_UNSUPPORTED;
    }
    const ByteSpan out_spans[2] = {
        {mask, static_cast<size_t>(plan.alpha)},
        {out_count, (out_count != nullptr) ? sizeof(uint32_t) : 0u},
    };
    if (spans_pairwise_overlap(out_spans, 2u) ||
        span_overlaps_any(&plan, sizeof(plan), out_spans, 2u)) {
        return LYNX_OVERLAP;
    }

    uint32_t cnt = 0u;
    if (plan.p == 257u) {
        const uint32_t d = (helper + 257u - target) % 257u;
        for (uint32_t a = 0u; a < 256u; ++a) {
            const uint32_t x = a + 1u;
            uint8_t need = 1u;
            if (bit_test(plan.is_qr257_bits, x)) {
                const uint32_t y = (x + d) % 257u;
                if (y != 0u && !bit_test(plan.is_qr257_bits, y)) {
                    need = 0u;
                }
            }
            mask[a] = need;
            cnt += need;
        }
    } else if (plan.p == 4369u) {
        const uint32_t max_a = (4095u - (plan.n - 1u)) / 2u;
        const bool same_par = ((helper & 1u) == (target & 1u));
        for (uint32_t u = 0u; u < 4096u; ++u) {
            uint8_t need = 1u;
            if (!same_par && u >= target && ((u - target) & 1u) == 0u &&
                ((u - target) / 2u) <= max_a) {
                need = 0u;
            }
            mask[u] = need;
            cnt += need;
        }
    } else {
        memset(mask, 1, 128u);
        cnt = 128u;
        const uint32_t d17 = (helper + 17u * 16u - target) % 17u;
        for (uint32_t a = 0u; a < 8u; ++a) {
            const uint32_t shifted = (a + d17) % 17u;
            if (shifted >= 8u && shifted <= 15u) {
                for (uint32_t b = 0u; b < 8u; ++b) {
                    mask[15u * a + b] = 0u;
                    --cnt;
                }
            }
        }
    }

    if (out_count != nullptr) {
        *out_count = cnt;
    }
    return LYNX_SUCCESS;
}

LynxResult f2_repair_single_subpackets(const F2Plan& plan,
                                       uint32_t target,
                                       const uint8_t* const* const* helper_subpkts,
                                       uint8_t* target_out,
                                       size_t subpacket_bytes,
                                       uint64_t* out_subpackets_read) noexcept {
    size_t shard_bytes = 0u;
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, &shard_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (target >= plan.n || helper_subpkts == nullptr || target_out == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if ((plan.p == 255u && plan.r < 16u) || (plan.p != 255u && plan.r < 2u)) {
        return LYNX_UNSUPPORTED;
    }

    const ByteSpan out_spans[2] = {
        {target_out, shard_bytes},
        {out_subpackets_read, (out_subpackets_read != nullptr) ? sizeof(uint64_t) : 0u},
    };
    const ByteSpan meta_in[2] = {
        {&plan, sizeof(plan)},
        {helper_subpkts, static_cast<size_t>(plan.n) * sizeof(const uint8_t* const*)},
    };
    if (spans_pairwise_overlap(out_spans, 2u) ||
        spans_lists_overlap(out_spans, 2u, meta_in, 2u)) {
        return LYNX_OVERLAP;
    }
    const size_t sub_tbl_bytes = static_cast<size_t>(plan.alpha) * sizeof(const uint8_t*);
    uint8_t mask[kF2MaxAlpha];
    uint64_t total_read = 0u;
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) {
            continue;
        }
        if (helper_subpkts[j] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (span_overlaps_any(helper_subpkts[j], sub_tbl_bytes, out_spans, 2u)) {
            return LYNX_OVERLAP;
        }
        uint32_t h_cnt = 0u;
        const LynxResult mr = f2_single_repair_helper_mask(plan, target, j, mask, &h_cnt);
        if (mr != LYNX_SUCCESS) {
            return mr;
        }
        for (uint32_t u = 0u; u < plan.alpha; ++u) {
            if (mask[u] != 0u) {
                if (helper_subpkts[j][u] == nullptr) {
                    return LYNX_INVALID_ARGUMENT;
                }
                if (span_overlaps_any(helper_subpkts[j][u], subpacket_bytes, out_spans, 2u)) {
                    return LYNX_OVERLAP;
                }
            }
        }
        total_read += h_cnt;
    }

    memset(target_out, 0, shard_bytes);

    if (plan.p == 257u) {
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (j == target) {
                continue;
            }
            uint32_t h_cnt = 0u;
            (void)f2_single_repair_helper_mask(plan, target, j, mask, &h_cnt);
            const uint32_t d = (j + 257u - target) % 257u;
            for (uint32_t a = 0u; a < 256u; ++a) {
                if (mask[a] == 0u) {
                    continue;
                }
                const uint8_t* src = helper_subpkts[j][a];
                if (!bit_test(plan.is_qr257_bits, a + 1u)) {
                    uint8_t* dst = target_out + static_cast<size_t>(a) * subpacket_bytes;
                    for (size_t i = 0u; i < subpacket_bytes; ++i) {
                        dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
                    }
                }
                const uint32_t s = (a + d) % 257u;
                if (s == 256u) {
                    for (uint32_t b = 0u; b < 256u; ++b) {
                        if (bit_test(plan.is_qr257_bits, b + 1u)) {
                            uint8_t* dst = target_out + static_cast<size_t>(b) * subpacket_bytes;
                            for (size_t i = 0u; i < subpacket_bytes; ++i) {
                                dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
                            }
                        }
                    }
                } else if (bit_test(plan.is_qr257_bits, s + 1u)) {
                    uint8_t* dst = target_out + static_cast<size_t>(s) * subpacket_bytes;
                    for (size_t i = 0u; i < subpacket_bytes; ++i) {
                        dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
                    }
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

        static constexpr size_t kChunk = 8u;
        uint8_t s_raw[4369u * kChunk];

        for (size_t off = 0u; off < subpacket_bytes; off += kChunk) {
            const size_t len = (subpacket_bytes - off < kChunk) ? (subpacket_bytes - off) : kChunk;
            memset(s_raw, 0, sizeof(s_raw));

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
                        uint8_t* dst = target_out + static_cast<size_t>(u) * subpacket_bytes + off;
                        for (size_t i = 0u; i < len; ++i) {
                            dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
                        }
                    }
                    const uint32_t dst_u = (u + d >= 4369u) ? (u + d - 4369u) : (u + d);
                    uint8_t* sdst = s_raw + static_cast<size_t>(dst_u) * kChunk;
                    for (size_t i = 0u; i < len; ++i) {
                        sdst[i] = static_cast<uint8_t>(sdst[i] ^ src[i]);
                    }
                }
            }

            reduce_mod_phi_chunk(plan, s_raw, kChunk, len);

            for (uint32_t a = 0u; a <= max_a; ++a) {
                const uint32_t u = target + 2u * a;
                memcpy(target_out + static_cast<size_t>(u) * subpacket_bytes + off,
                       s_raw + static_cast<size_t>(u) * kChunk, len);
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

        static constexpr size_t kChunk = 64u;
        uint8_t s_raw[255u * kChunk];

        for (size_t off = 0u; off < subpacket_bytes; off += kChunk) {
            const size_t len = (subpacket_bytes - off < kChunk) ? (subpacket_bytes - off) : kChunk;
            memset(s_raw, 0, sizeof(s_raw));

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
                        uint8_t* dst = target_out + static_cast<size_t>(u) * subpacket_bytes + off;
                        for (size_t i = 0u; i < len; ++i) {
                            dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
                        }
                    }
                    const uint32_t dst_u = (u + shift) % 255u;
                    uint8_t* sdst = s_raw + static_cast<size_t>(dst_u) * kChunk;
                    for (size_t i = 0u; i < len; ++i) {
                        sdst[i] = static_cast<uint8_t>(sdst[i] ^ src[i]);
                    }
                }
            }

            for (uint32_t c = 0u; c < 128u; ++c) {
                if (in_m[c] != 0u) {
                    continue;
                }
                const uint8_t* tc = target_out + static_cast<size_t>(c) * subpacket_bytes + off;
                uint8_t* sdst = s_raw + static_cast<size_t>(c) * kChunk;
                for (size_t i = 0u; i < len; ++i) {
                    sdst[i] = static_cast<uint8_t>(sdst[i] ^ tc[i]);
                }
            }

            reduce_mod_phi_chunk(plan, s_raw, kChunk, len);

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
                            const uint8_t* src = s_raw + static_cast<size_t>(u) * kChunk;
                            for (size_t i = 0u; i < len; ++i) {
                                dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
                            }
                        }
                    }
                    for (uint32_t u = 0u; u < 64u; ++u) {
                        if (((m_hi >> u) & 1u) != 0u) {
                            const uint8_t* src = s_raw + static_cast<size_t>(64u + u) * kChunk;
                            for (size_t i = 0u; i < len; ++i) {
                                dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
                            }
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

LynxResult f2_repair_single(const F2Plan& plan,
                            uint32_t target,
                            const uint8_t* const* shards,
                            uint8_t* target_out,
                            size_t subpacket_bytes,
                            uint64_t* out_subpackets_read) noexcept {
    size_t shard_bytes = 0u;
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, &shard_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (target >= plan.n || shards == nullptr || target_out == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if ((plan.p == 255u && plan.r < 16u) || (plan.p != 255u && plan.r < 2u)) {
        return LYNX_UNSUPPORTED;
    }
    const ByteSpan out_spans[2] = {
        {target_out, shard_bytes},
        {out_subpackets_read, (out_subpackets_read != nullptr) ? sizeof(uint64_t) : 0u},
    };
    const ByteSpan meta_in[2] = {
        {&plan, sizeof(plan)},
        {shards, static_cast<size_t>(plan.n) * sizeof(const uint8_t*)},
    };
    if (spans_pairwise_overlap(out_spans, 2u) ||
        spans_lists_overlap(out_spans, 2u, meta_in, 2u)) {
        return LYNX_OVERLAP;
    }
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) {
            continue;
        }
        if (shards[j] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (span_overlaps_any(shards[j], shard_bytes, out_spans, 2u)) {
            return LYNX_OVERLAP;
        }
    }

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
                    uint8_t* dst = target_out + static_cast<size_t>(a) * subpacket_bytes;
                    for (size_t i = 0u; i < subpacket_bytes; ++i) {
                        dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
                    }
                }
                const uint32_t s = (a + d) % 257u;
                if (s == 256u) {
                    for (uint32_t b = 0u; b < 256u; ++b) {
                        if (bit_test(plan.is_qr257_bits, b + 1u)) {
                            uint8_t* dst = target_out + static_cast<size_t>(b) * subpacket_bytes;
                            for (size_t i = 0u; i < subpacket_bytes; ++i) {
                                dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
                            }
                        }
                    }
                } else if (bit_test(plan.is_qr257_bits, s + 1u)) {
                    uint8_t* dst = target_out + static_cast<size_t>(s) * subpacket_bytes;
                    for (size_t i = 0u; i < subpacket_bytes; ++i) {
                        dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
                    }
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
        static constexpr size_t kChunk = 8u;
        uint8_t s_raw[4369u * kChunk];
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (j == target) {
                continue;
            }
            uint32_t h_cnt = 0u;
            (void)f2_single_repair_helper_mask(plan, target, j, mask, &h_cnt);
            total_read += h_cnt;
        }
        for (size_t off = 0u; off < subpacket_bytes; off += kChunk) {
            const size_t len = (subpacket_bytes - off < kChunk) ? (subpacket_bytes - off) : kChunk;
            memset(s_raw, 0, sizeof(s_raw));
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
                        uint8_t* dst = target_out + static_cast<size_t>(u) * subpacket_bytes + off;
                        for (size_t i = 0u; i < len; ++i) {
                            dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
                        }
                    }
                    const uint32_t dst_u = (u + d >= 4369u) ? (u + d - 4369u) : (u + d);
                    uint8_t* sdst = s_raw + static_cast<size_t>(dst_u) * kChunk;
                    for (size_t i = 0u; i < len; ++i) {
                        sdst[i] = static_cast<uint8_t>(sdst[i] ^ src[i]);
                    }
                }
            }
            reduce_mod_phi_chunk(plan, s_raw, kChunk, len);
            for (uint32_t a = 0u; a <= max_a; ++a) {
                const uint32_t u = target + 2u * a;
                memcpy(target_out + static_cast<size_t>(u) * subpacket_bytes + off,
                       s_raw + static_cast<size_t>(u) * kChunk, len);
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
        static constexpr size_t kChunk = 64u;
        uint8_t s_raw[255u * kChunk];
        for (size_t off = 0u; off < subpacket_bytes; off += kChunk) {
            const size_t len = (subpacket_bytes - off < kChunk) ? (subpacket_bytes - off) : kChunk;
            memset(s_raw, 0, sizeof(s_raw));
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
                        uint8_t* dst = target_out + static_cast<size_t>(u) * subpacket_bytes + off;
                        for (size_t i = 0u; i < len; ++i) {
                            dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
                        }
                    }
                    const uint32_t dst_u = (u + shift) % 255u;
                    uint8_t* sdst = s_raw + static_cast<size_t>(dst_u) * kChunk;
                    for (size_t i = 0u; i < len; ++i) {
                        sdst[i] = static_cast<uint8_t>(sdst[i] ^ src[i]);
                    }
                }
            }
            for (uint32_t c = 0u; c < 128u; ++c) {
                if (in_m[c] != 0u) {
                    continue;
                }
                const uint8_t* tc = target_out + static_cast<size_t>(c) * subpacket_bytes + off;
                uint8_t* sdst = s_raw + static_cast<size_t>(c) * kChunk;
                for (size_t i = 0u; i < len; ++i) {
                    sdst[i] = static_cast<uint8_t>(sdst[i] ^ tc[i]);
                }
            }
            reduce_mod_phi_chunk(plan, s_raw, kChunk, len);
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
                            const uint8_t* src = s_raw + static_cast<size_t>(u) * kChunk;
                            for (size_t i = 0u; i < len; ++i) {
                                dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
                            }
                        }
                    }
                    for (uint32_t u = 0u; u < 64u; ++u) {
                        if (((m_hi >> u) & 1u) != 0u) {
                            const uint8_t* src = s_raw + static_cast<size_t>(64u + u) * kChunk;
                            for (size_t i = 0u; i < len; ++i) {
                                dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
                            }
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

LynxResult f2_decode_erasures(const F2Plan& plan,
                              uint8_t* const* shards,
                              const uint32_t* erasure_pos,
                              uint32_t erasure_count,
                              size_t subpacket_bytes,
                              void* scratch,
                              size_t scratch_bytes) noexcept {
    size_t shard_bytes = 0u;
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, &shard_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (shards == nullptr || (erasure_count > 0u && erasure_pos == nullptr)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (erasure_count > plan.r) {
        return LYNX_UNCORRECTABLE;
    }
    if (erasure_count == 0u) {
        return f2_verify(plan, shards, subpacket_bytes);
    }

    const size_t req_scratch = f2_scratch_bytes(plan);
    if (scratch == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (scratch_bytes < req_scratch) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    uint8_t seen[kMaxNodes];
    memset(seen, 0, sizeof(seen));
    uint32_t eras_local[kMaxParity];
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        const uint32_t pos = erasure_pos[i];
        if (pos >= plan.n || seen[pos] != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
        seen[pos] = 1u;
        eras_local[i] = pos;
    }
    const ByteSpan meta_in[3] = {
        {&plan, sizeof(plan)},
        {shards, static_cast<size_t>(plan.n) * sizeof(uint8_t*)},
        {erasure_pos, static_cast<size_t>(erasure_count) * sizeof(uint32_t)},
    };
    if (span_overlaps_any(scratch, req_scratch, meta_in, 3u)) {
        return LYNX_OVERLAP;
    }
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (shards[j] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(scratch, req_scratch, shards[j], shard_bytes)) {
            return LYNX_OVERLAP;
        }
    }
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        const uint32_t ei = eras_local[i];
        if (span_overlaps_any(shards[ei], shard_bytes, meta_in, 3u)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (j != ei && spans_overlap(shards[ei], shard_bytes, shards[j], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }

    const size_t r2 = static_cast<size_t>(plan.r) * static_cast<size_t>(plan.r);
    const size_t rp = static_cast<size_t>(plan.r) * static_cast<size_t>(plan.p);
    const size_t ra = static_cast<size_t>(plan.r) * static_cast<size_t>(plan.alpha);

    if (plan.field_bits == 8u) {
        uint8_t* ptr = static_cast<uint8_t*>(scratch);
        uint8_t* inv_orbits   = ptr; ptr += static_cast<size_t>(plan.num_orbits) * r2;
        uint8_t* mat_work     = ptr; ptr += 2u * r2;
        uint8_t* cur_inv      = ptr; ptr += r2;
        uint8_t* synd_spatial = ptr; ptr += rp;
        uint8_t* synd_spec    = ptr; ptr += rp;
        uint8_t* rec_spec     = ptr; ptr += rp;
        uint8_t* rec_spatial  = ptr;

        if (!build_orbit_inverses8(plan, eras_local, erasure_count, inv_orbits, mat_work)) {
            return LYNX_INTERNAL_ERROR;
        }

        for (size_t lane = 0u; lane < subpacket_bytes; ++lane) {
            solve_erasure_lane8(plan, shards, eras_local, erasure_count, subpacket_bytes, lane,
                                inv_orbits, cur_inv, synd_spatial, synd_spec, rec_spec, rec_spatial);
            if (!verify_lane_ring8(plan, shards, subpacket_bytes, lane,
                                   eras_local, erasure_count, rec_spatial)) {
                return LYNX_INTEGRITY_FAILURE;
            }
            if (subpacket_bytes == 1u) {
                for (uint32_t i = 0u; i < erasure_count; ++i) {
                    const uint8_t* src = rec_spatial + static_cast<size_t>(i) * 128u;
                    for (uint32_t u = 0u; u < 128u; ++u) {
                        shards[eras_local[i]][u] = src[u];
                    }
                }
                return LYNX_SUCCESS;
            }
        }
        for (size_t lane = 0u; lane < subpacket_bytes; ++lane) {
            solve_erasure_lane8(plan, shards, eras_local, erasure_count, subpacket_bytes, lane,
                                inv_orbits, cur_inv, synd_spatial, synd_spec, rec_spec, rec_spatial);
            for (uint32_t i = 0u; i < erasure_count; ++i) {
                const uint8_t* src = rec_spatial + static_cast<size_t>(i) * 128u;
                for (uint32_t u = 0u; u < 128u; ++u) {
                    write_lane8(shards[eras_local[i]], u, subpacket_bytes, lane, src[u]);
                }
            }
        }
    } else {
        uintptr_t addr = reinterpret_cast<uintptr_t>(scratch);
        addr = (addr + 1u) & ~uintptr_t{1u};
        uint16_t* ptr = reinterpret_cast<uint16_t*>(addr);
        uint16_t* inv_orbits   = ptr; ptr += static_cast<size_t>(plan.num_orbits) * r2;
        uint16_t* mat_work     = ptr; ptr += 2u * r2;
        uint16_t* cur_inv      = ptr; ptr += r2;
        uint16_t* synd_spatial = ptr; ptr += rp;
        uint16_t* synd_spec    = ptr; ptr += rp;
        uint16_t* rec_spec     = ptr; ptr += rp;
        uint16_t* rec_spatial  = ptr; ptr += ra;
        uint16_t* dft_tmp1     = ptr; ptr += plan.p;
        uint16_t* dft_tmp2     = ptr;

        if (!build_orbit_inverses16(plan, eras_local, erasure_count, inv_orbits, mat_work)) {
            return LYNX_INTERNAL_ERROR;
        }

        const size_t num_lanes = lane_count_16(subpacket_bytes);
        for (size_t lane = 0u; lane < num_lanes; ++lane) {
            solve_erasure_lane16(plan, shards, eras_local, erasure_count, subpacket_bytes, lane,
                                 inv_orbits, cur_inv, synd_spatial, synd_spec, rec_spec,
                                 rec_spatial, dft_tmp1, dft_tmp2);
            if (!verify_lane_ring16(plan, shards, subpacket_bytes, lane,
                                    eras_local, erasure_count, rec_spatial, dft_tmp1)) {
                return LYNX_INTEGRITY_FAILURE;
            }
            if (num_lanes == 1u) {
                for (uint32_t i = 0u; i < erasure_count; ++i) {
                    const uint16_t* src = rec_spatial + static_cast<size_t>(i) * plan.alpha;
                    for (uint32_t u = 0u; u < plan.alpha; ++u) {
                        write_lane16(shards[eras_local[i]], u, subpacket_bytes, 0u, src[u]);
                    }
                }
                return LYNX_SUCCESS;
            }
        }
        for (size_t lane = 0u; lane < num_lanes; ++lane) {
            solve_erasure_lane16(plan, shards, eras_local, erasure_count, subpacket_bytes, lane,
                                 inv_orbits, cur_inv, synd_spatial, synd_spec, rec_spec,
                                 rec_spatial, dft_tmp1, dft_tmp2);
            for (uint32_t i = 0u; i < erasure_count; ++i) {
                const uint16_t* src = rec_spatial + static_cast<size_t>(i) * plan.alpha;
                for (uint32_t u = 0u; u < plan.alpha; ++u) {
                    write_lane16(shards[eras_local[i]], u, subpacket_bytes, lane, src[u]);
                }
            }
        }
    }
    return LYNX_SUCCESS;
}

LynxResult f2_decode_bdd(const F2Plan& plan,
                         uint8_t* const* shards,
                         const uint32_t* erasure_pos,
                         uint32_t erasure_count,
                         size_t subpacket_bytes,
                         void* scratch,
                         size_t scratch_bytes,
                         uint32_t* out_err_pos,
                         uint32_t* out_err_count) noexcept {
    size_t shard_bytes = 0u;
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, &shard_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (shards == nullptr || out_err_count == nullptr ||
        (erasure_count > 0u && erasure_pos == nullptr)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (erasure_count > plan.r) {
        return LYNX_UNCORRECTABLE;
    }
    const size_t req_scratch = f2_scratch_bytes(plan);
    if (scratch == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (scratch_bytes < req_scratch) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    uint8_t is_erased[kMaxNodes];
    memset(is_erased, 0, sizeof(is_erased));
    uint32_t eras_local[kMaxParity];
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        const uint32_t p = erasure_pos[i];
        if (p >= plan.n || is_erased[p] != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
        is_erased[p] = 1u;
        eras_local[i] = p;
    }
    const size_t max_err_slots = static_cast<size_t>((plan.r - erasure_count) / 2u);
    const ByteSpan meta_in[3] = {
        {&plan, sizeof(plan)},
        {shards, static_cast<size_t>(plan.n) * sizeof(uint8_t*)},
        {erasure_pos, static_cast<size_t>(erasure_count) * sizeof(uint32_t)},
    };
    const ByteSpan meta_out[3] = {
        {scratch, req_scratch},
        {out_err_count, sizeof(uint32_t)},
        {out_err_pos, (out_err_pos != nullptr) ? (max_err_slots * sizeof(uint32_t)) : 0u},
    };
    if (spans_pairwise_overlap(meta_out, 3u) ||
        spans_lists_overlap(meta_out, 3u, meta_in, 3u)) {
        return LYNX_OVERLAP;
    }
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (shards[j] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (span_overlaps_any(shards[j], shard_bytes, meta_out, 3u) ||
            span_overlaps_any(shards[j], shard_bytes, meta_in, 3u)) {
            return LYNX_OVERLAP;
        }
    }
    for (uint32_t i = 0u; i < plan.n; ++i) {
        for (uint32_t j = i + 1u; j < plan.n; ++j) {
            if (spans_overlap(shards[i], shard_bytes, shards[j], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }

    uint8_t err_seen[kMaxNodes];
    memset(err_seen, 0, sizeof(err_seen));
    uint32_t local_err[kMaxParity];

    const size_t r2 = static_cast<size_t>(plan.r) * static_cast<size_t>(plan.r);
    const size_t rp = static_cast<size_t>(plan.r) * static_cast<size_t>(plan.p);
    const size_t ra = static_cast<size_t>(plan.r) * static_cast<size_t>(plan.alpha);

    if (plan.field_bits == 8u) {
        uint8_t* ptr = static_cast<uint8_t*>(scratch);
        uint8_t* inv_orbits   = ptr; ptr += static_cast<size_t>(plan.num_orbits) * r2;
        uint8_t* mat_work     = ptr; ptr += 2u * r2;
        uint8_t* cur_inv      = ptr; ptr += r2;
        uint8_t* synd_spatial = ptr; ptr += rp;
        uint8_t* synd_spec    = ptr; ptr += rp;
        uint8_t* rec_spec     = ptr; ptr += rp;
        uint8_t* rec_spatial  = ptr;

        uint8_t x_k[kMaxNodes];
        uint8_t s_k[kMaxParity];
        for (size_t lane = 0u; lane < subpacket_bytes; ++lane) {
            for (uint32_t row = 0u; row < plan.r; ++row) {
                uint8_t* s_row = synd_spatial + static_cast<size_t>(row) * 255u;
                memset(s_row, 0, 255u);
                for (uint32_t j = 0u; j < plan.n; ++j) {
                    if (is_erased[j] != 0u) {
                        continue;
                    }
                    const uint32_t shift = (row * j) % 255u;
                    const uint8_t* sj = shards[j];
                    for (uint32_t u = 0u; u < 128u; ++u) {
                        const uint32_t dst_u = (u + shift) % 255u;
                        s_row[dst_u] = static_cast<uint8_t>(
                            s_row[dst_u] ^ read_lane8(sj, u, subpacket_bytes, lane));
                    }
                }
                dft255_gf8(plan, s_row, synd_spec + static_cast<size_t>(row) * 255u);
            }
            for (uint32_t k_bin = 1u; k_bin < 255u; ++k_bin) {
                if (!bit_test(plan.is_prim_bits, k_bin)) {
                    continue;
                }
                bool nz = false;
                for (uint32_t row = 0u; row < plan.r; ++row) {
                    const uint8_t sv = synd_spec[static_cast<size_t>(row) * 255u + k_bin];
                    s_k[row] = sv;
                    if (sv != 0u) {
                        nz = true;
                    }
                }
                if (!nz) {
                    continue;
                }
                const uint8_t wk = gf8_pow(kGf8Gamma, k_bin);
                uint8_t cur_x = 1u;
                for (uint32_t j = 0u; j < plan.n; ++j) {
                    x_k[j] = cur_x;
                    cur_x = gf8_mul(cur_x, wk);
                }
                uint32_t local_cnt = 0u;
                if (!grs_bdd_gf8(plan.n, plan.r, x_k, s_k, eras_local, erasure_count,
                                 local_err, nullptr, &local_cnt, nullptr)) {
                    return LYNX_UNCORRECTABLE;
                }
                for (uint32_t i = 0u; i < local_cnt; ++i) {
                    err_seen[local_err[i]] = 1u;
                }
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
            union_pos[union_count++] = eras_local[i];
        }
        for (uint32_t i = 0u; i < err_count; ++i) {
            union_pos[union_count++] = err_pos[i];
        }
        if (union_count == 0u) {
            if (f2_verify(plan, shards, subpacket_bytes) != LYNX_SUCCESS) {
                return LYNX_UNCORRECTABLE;
            }
            *out_err_count = 0u;
            return LYNX_SUCCESS;
        }

        if (!build_orbit_inverses8(plan, union_pos, union_count, inv_orbits, mat_work)) {
            return LYNX_INTERNAL_ERROR;
        }

        uint8_t actually_changed[kMaxParity];
        memset(actually_changed, 0, sizeof(actually_changed));

        for (size_t lane = 0u; lane < subpacket_bytes; ++lane) {
            solve_erasure_lane8(plan, shards, union_pos, union_count, subpacket_bytes, lane,
                                inv_orbits, cur_inv, synd_spatial, synd_spec, rec_spec, rec_spatial);
            if (!verify_lane_ring8(plan, shards, subpacket_bytes, lane,
                                   union_pos, union_count, rec_spatial)) {
                return LYNX_UNCORRECTABLE;
            }
            for (uint32_t i = 0u; i < err_count; ++i) {
                const uint32_t node = err_pos[i];
                const uint8_t* rec_row = rec_spatial + static_cast<size_t>(erasure_count + i) * 128u;
                for (uint32_t u = 0u; u < 128u; ++u) {
                    if (read_lane8(shards[node], u, subpacket_bytes, lane) != rec_row[u]) {
                        actually_changed[i] = 1u;
                        break;
                    }
                }
            }
            if (subpacket_bytes == 1u) {
                uint32_t real_pos[kMaxParity];
                uint32_t real_cnt = 0u;
                for (uint32_t i = 0u; i < err_count; ++i) {
                    if (actually_changed[i] != 0u) {
                        real_pos[real_cnt++] = err_pos[i];
                    }
                }
                if (2u * real_cnt + erasure_count > plan.r) {
                    return LYNX_UNCORRECTABLE;
                }
                for (uint32_t i = 0u; i < union_count; ++i) {
                    const uint8_t* src = rec_spatial + static_cast<size_t>(i) * 128u;
                    for (uint32_t u = 0u; u < 128u; ++u) {
                        shards[union_pos[i]][u] = src[u];
                    }
                }
                if (out_err_pos != nullptr && real_cnt > 0u) {
                    memcpy(out_err_pos, real_pos, static_cast<size_t>(real_cnt) * sizeof(uint32_t));
                }
                *out_err_count = real_cnt;
                return LYNX_SUCCESS;
            }
        }

        uint32_t real_pos[kMaxParity];
        uint32_t real_cnt = 0u;
        for (uint32_t i = 0u; i < err_count; ++i) {
            if (actually_changed[i] != 0u) {
                real_pos[real_cnt++] = err_pos[i];
            }
        }
        if (2u * real_cnt + erasure_count > plan.r) {
            return LYNX_UNCORRECTABLE;
        }

        for (size_t lane = 0u; lane < subpacket_bytes; ++lane) {
            solve_erasure_lane8(plan, shards, union_pos, union_count, subpacket_bytes, lane,
                                inv_orbits, cur_inv, synd_spatial, synd_spec, rec_spec, rec_spatial);
            for (uint32_t i = 0u; i < union_count; ++i) {
                const uint8_t* src = rec_spatial + static_cast<size_t>(i) * 128u;
                for (uint32_t u = 0u; u < 128u; ++u) {
                    write_lane8(shards[union_pos[i]], u, subpacket_bytes, lane, src[u]);
                }
            }
        }
        if (out_err_pos != nullptr && real_cnt > 0u) {
            memcpy(out_err_pos, real_pos, static_cast<size_t>(real_cnt) * sizeof(uint32_t));
        }
        *out_err_count = real_cnt;
    } else {
        uintptr_t addr = reinterpret_cast<uintptr_t>(scratch);
        addr = (addr + 1u) & ~uintptr_t{1u};
        uint16_t* ptr = reinterpret_cast<uint16_t*>(addr);
        uint16_t* inv_orbits   = ptr; ptr += static_cast<size_t>(plan.num_orbits) * r2;
        uint16_t* mat_work     = ptr; ptr += 2u * r2;
        uint16_t* cur_inv      = ptr; ptr += r2;
        uint16_t* synd_spatial = ptr; ptr += rp;
        uint16_t* synd_spec    = ptr; ptr += rp;
        uint16_t* rec_spec     = ptr; ptr += rp;
        uint16_t* rec_spatial  = ptr; ptr += ra;
        uint16_t* dft_tmp1     = ptr; ptr += plan.p;
        uint16_t* dft_tmp2     = ptr;

        const uint32_t p = plan.p;
        const uint32_t alpha = plan.alpha;
        const size_t num_lanes = lane_count_16(subpacket_bytes);

        uint16_t x_k[kMaxNodes];
        uint16_t s_k[kMaxParity];

        for (size_t lane = 0u; lane < num_lanes; ++lane) {
            for (uint32_t row = 0u; row < plan.r; ++row) {
                uint16_t* s_row = synd_spatial + static_cast<size_t>(row) * p;
                memset(s_row, 0, static_cast<size_t>(p) * sizeof(uint16_t));
                for (uint32_t j = 0u; j < plan.n; ++j) {
                    if (is_erased[j] != 0u) {
                        continue;
                    }
                    const uint32_t shift = (row * j) % p;
                    const uint8_t* sj = shards[j];
                    for (uint32_t u = 0u; u < alpha; ++u) {
                        const uint32_t dst_u = (u + shift >= p) ? (u + shift - p) : (u + shift);
                        s_row[dst_u] = static_cast<uint16_t>(
                            s_row[dst_u] ^ read_lane16(sj, u, subpacket_bytes, lane));
                    }
                }
                dft_p_gf16(plan, s_row, synd_spec + static_cast<size_t>(row) * p, dft_tmp1);
            }
            for (uint32_t k_bin = 1u; k_bin < p; ++k_bin) {
                if (!bit_test(plan.is_prim_bits, k_bin)) {
                    continue;
                }
                bool nz = false;
                for (uint32_t row = 0u; row < plan.r; ++row) {
                    const uint16_t sv = synd_spec[static_cast<size_t>(row) * p + k_bin];
                    s_k[row] = sv;
                    if (sv != 0u) {
                        nz = true;
                    }
                }
                if (!nz) {
                    continue;
                }
                const uint16_t wk = gf16_pow(plan.omega, k_bin);
                uint16_t cur_x = 1u;
                for (uint32_t j = 0u; j < plan.n; ++j) {
                    x_k[j] = cur_x;
                    cur_x = gf16_mul(cur_x, wk);
                }
                uint32_t local_cnt = 0u;
                if (!grs_bdd_gf16(plan.n, plan.r, x_k, s_k, eras_local, erasure_count,
                                  local_err, nullptr, &local_cnt, nullptr)) {
                    return LYNX_UNCORRECTABLE;
                }
                for (uint32_t i = 0u; i < local_cnt; ++i) {
                    err_seen[local_err[i]] = 1u;
                }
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
            union_pos[union_count++] = eras_local[i];
        }
        for (uint32_t i = 0u; i < err_count; ++i) {
            union_pos[union_count++] = err_pos[i];
        }
        if (union_count == 0u) {
            if (f2_verify(plan, shards, subpacket_bytes) != LYNX_SUCCESS) {
                return LYNX_UNCORRECTABLE;
            }
            *out_err_count = 0u;
            return LYNX_SUCCESS;
        }

        if (!build_orbit_inverses16(plan, union_pos, union_count, inv_orbits, mat_work)) {
            return LYNX_INTERNAL_ERROR;
        }

        uint8_t actually_changed[kMaxParity];
        memset(actually_changed, 0, sizeof(actually_changed));

        for (size_t lane = 0u; lane < num_lanes; ++lane) {
            solve_erasure_lane16(plan, shards, union_pos, union_count, subpacket_bytes, lane,
                                 inv_orbits, cur_inv, synd_spatial, synd_spec, rec_spec,
                                 rec_spatial, dft_tmp1, dft_tmp2);
            if (!verify_lane_ring16(plan, shards, subpacket_bytes, lane,
                                    union_pos, union_count, rec_spatial, dft_tmp1)) {
                return LYNX_UNCORRECTABLE;
            }
            for (uint32_t i = 0u; i < err_count; ++i) {
                const uint32_t node = err_pos[i];
                const uint16_t* rec_row = rec_spatial + static_cast<size_t>(erasure_count + i) * alpha;
                for (uint32_t u = 0u; u < alpha; ++u) {
                    if (read_lane16(shards[node], u, subpacket_bytes, lane) != rec_row[u]) {
                        actually_changed[i] = 1u;
                        break;
                    }
                }
            }
            if (num_lanes == 1u) {
                uint32_t real_pos[kMaxParity];
                uint32_t real_cnt = 0u;
                for (uint32_t i = 0u; i < err_count; ++i) {
                    if (actually_changed[i] != 0u) {
                        real_pos[real_cnt++] = err_pos[i];
                    }
                }
                if (2u * real_cnt + erasure_count > plan.r) {
                    return LYNX_UNCORRECTABLE;
                }
                for (uint32_t i = 0u; i < union_count; ++i) {
                    const uint16_t* src = rec_spatial + static_cast<size_t>(i) * alpha;
                    for (uint32_t u = 0u; u < alpha; ++u) {
                        write_lane16(shards[union_pos[i]], u, subpacket_bytes, 0u, src[u]);
                    }
                }
                if (out_err_pos != nullptr && real_cnt > 0u) {
                    memcpy(out_err_pos, real_pos, static_cast<size_t>(real_cnt) * sizeof(uint32_t));
                }
                *out_err_count = real_cnt;
                return LYNX_SUCCESS;
            }
        }

        uint32_t real_pos[kMaxParity];
        uint32_t real_cnt = 0u;
        for (uint32_t i = 0u; i < err_count; ++i) {
            if (actually_changed[i] != 0u) {
                real_pos[real_cnt++] = err_pos[i];
            }
        }
        if (2u * real_cnt + erasure_count > plan.r) {
            return LYNX_UNCORRECTABLE;
        }

        for (size_t lane = 0u; lane < num_lanes; ++lane) {
            solve_erasure_lane16(plan, shards, union_pos, union_count, subpacket_bytes, lane,
                                 inv_orbits, cur_inv, synd_spatial, synd_spec, rec_spec,
                                 rec_spatial, dft_tmp1, dft_tmp2);
            for (uint32_t i = 0u; i < union_count; ++i) {
                const uint16_t* src = rec_spatial + static_cast<size_t>(i) * alpha;
                for (uint32_t u = 0u; u < alpha; ++u) {
                    write_lane16(shards[union_pos[i]], u, subpacket_bytes, lane, src[u]);
                }
            }
        }
        if (out_err_pos != nullptr && real_cnt > 0u) {
            memcpy(out_err_pos, real_pos, static_cast<size_t>(real_cnt) * sizeof(uint32_t));
        }
        *out_err_count = real_cnt;
    }
    return LYNX_SUCCESS;
}

} // namespace cyclic
} // namespace lynx
