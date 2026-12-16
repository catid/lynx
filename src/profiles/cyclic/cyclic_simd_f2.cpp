// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Track C1/Cycle-2 7-ISA SIMD Backend for Profiles 211 (F2_255), 212 (F2_257),
// and 213 (F2_4369), featuring:
//   - Exact 5,683-mul Rader-Zeta Short-Karatsuba 257-point DFT over GF(2^16)
//     (public `dft257_gf16_strip_simd` contract preserved verbatim and used on SCALAR);
//   - 2-way 255-point pure-GF(2^8) Good-Thomas Rader-NTT DFT-257 on SIMD ISAs
//     (4 KiB L1-hot spectral tables, 0 8-bit Zetas, 767-strip work budget),
//     primitive-only Good-Thomas 2D/3D DFTs, row-paired 2-call Paired-ZMM GF(2^16)
//     spectral solves, zero-WS `spec_in_staged`, O(e^2) Vandermonde inverses,
//     breakpoint-batched `bp_8way` syndrome accumulation, 273-edge CRT spanning-tree
//     Phi_4369 reduction & tiled CRT zero-checks, 16-helper L2-batched p=255 repair,
//     flipped dst-outer p=257 repair, and bp8 + stride-2 p=4369 repair — all +0 B ws!
//
// Strictly BASELINE TU (literal 0 SIMD, 0 .init_array, 0 COMDAT/weak FUNC):
// all bulk GF(2^8), GF(2^16), and XOR operations route through frozen KernelTable.

#ifndef LYNX_ENFORCE_BASELINE_TU
#  define LYNX_ENFORCE_BASELINE_TU 1
#endif

#include "cyclic_simd_internal.hpp"

#include <string.h>

namespace lynx {
namespace cyclic {
namespace detail {

namespace {

static constexpr size_t kDft257WorkStrips      = 897u; // Public API & SCALAR Karatsuba sizing
static constexpr size_t kDft257NttWorkStrips   = 767u; // 3 * 255 + 2 (2-way Rader-NTT255)
static constexpr size_t kF2RepairChunk255      = 256u;
static constexpr size_t kF2RepairChunk4369     = 64u;
static constexpr uint32_t kXorBatchMax         = 16u;

inline void xor_acc_small(uint8_t* dst, const uint8_t* src, size_t len) noexcept {
    size_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        uint64_t a = 0u;
        uint64_t b = 0u;
        memcpy(&a, dst + i, 8u);
        memcpy(&b, src + i, 8u);
        a ^= b;
        memcpy(dst + i, &a, 8u);
    }
    for (; i < len; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
    }
}

inline void xor_diff_small(const uint8_t* a, const uint8_t* b, uint8_t* dst, size_t len) noexcept {
    size_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        uint64_t va = 0u;
        uint64_t vb = 0u;
        memcpy(&va, a + i, 8u);
        memcpy(&vb, b + i, 8u);
        va ^= vb;
        memcpy(dst + i, &va, 8u);
    }
    for (; i < len; ++i) {
        dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
    }
}

inline bool bit_test(const uint64_t* words, uint32_t idx) noexcept {
    return ((words[idx >> 6u] >> (idx & 63u)) & uint64_t{1u}) != 0u;
}

inline size_t align64(size_t n) noexcept {
    return (n + 63u) & ~size_t{63u};
}

// Establish C++20 P0593R6 implicit-lifetime `uint16_t[]` array storage inside a caller workspace
// (non-template helper -> 0 COMDAT at -O0; caller guarantees 2-byte+ alignment and valid span).
inline uint16_t* start_u16_array(void* p, size_t count) noexcept {
    return (count > 0u)
               ? static_cast<uint16_t*>(memmove(p, p, count * sizeof(uint16_t)))
               : static_cast<uint16_t*>(p);
}

// Pure portable SWAR bit parity (0 POPCNT instructions; Baseline-TU safe).
inline uint32_t parity64(uint64_t v) noexcept {
    v ^= v >> 32u;
    v ^= v >> 16u;
    v ^= v >> 8u;
    v ^= v >> 4u;
    v ^= v >> 2u;
    v ^= v >> 1u;
    return static_cast<uint32_t>(v & uint64_t{1u});
}

inline void deinterleave_u16_split(const uint8_t* src,
                                   uint8_t*       dst_lo,
                                   uint8_t*       dst_hi,
                                   size_t         half) noexcept {
    for (size_t i = 0u; i < half; ++i) {
        dst_lo[i] = src[2u * i];
        dst_hi[i] = src[2u * i + 1u];
    }
}

inline void interleave_u16_split(const uint8_t* src_lo,
                                 const uint8_t* src_hi,
                                 uint8_t*       dst,
                                 size_t         half) noexcept {
    for (size_t i = 0u; i < half; ++i) {
        dst[2u * i]      = src_lo[i];
        dst[2u * i + 1u] = src_hi[i];
    }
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
            aa = static_cast<uint8_t>(aa ^ 0x1Du);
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

// ============================================================================
// Pure .rodata Constexpr Tables (0 .init_array, 0 runtime setup)
// ============================================================================

struct F2SimdConstTables {
    uint8_t  g17_pow[16];
    uint8_t  g17_inv[16];
    uint16_t g257_pow[256];
    uint16_t g257_inv[256];
    uint8_t  g257_log[257];
    uint8_t  g257_inv_log[257];
    uint16_t canon257_to_k2[256];

    uint8_t  w3;
    uint16_t w257_zeta[256];

    // Exact GF(2^8) squaring, beta*sq, and beta*x LUTs.
    uint8_t  sq8[256];
    uint8_t  x20_sq8[256];
    uint8_t  x20[256];

    // Direct .rodata DFT sub-matrices for primitive-only 2D/3D Good-Thomas DFTs & Rader-NTT255.
    uint8_t  f5_gf8_full[5u * 5u];
    uint8_t  f5_gf8_no0[4u * 5u];
    uint8_t  f5_gf8_in4[5u * 4u];
    uint8_t  f17_gf8_full[17u * 17u];
    uint8_t  f17_gf8_no0[16u * 17u];
    uint8_t  f17_gf8_in16[17u * 16u];

    // 4 KiB pure-GF(2^8) 4x4 pointwise matrices for 2-way 255-point Rader-NTT DFT-257!
    uint8_t  ntt255_mat4x4[255u * 16u];

    // Split-(lo, hi) 3-way GF(2^8) Karatsuba matrices for DFT-17 over GF(2^16).
    uint8_t  f17_16_no0_m0[16u * 17u];
    uint8_t  f17_16_no0_m1b[16u * 17u];
    uint8_t  f17_16_no0_m01[16u * 17u];
    uint8_t  f17_16_in16_m0[17u * 16u];
    uint8_t  f17_16_in16_m1b[17u * 16u];
    uint8_t  f17_16_in16_m01[17u * 16u];

    // p=255 CRT permutation & Phi_255 binary reduction matrix R255 (128 x 127).
    uint8_t  prim255_of_bin[255];
    uint8_t  crt255_slot[255];
    uint8_t  rev_crt255_slot[255];
    uint64_t r255_row_lo[128];
    uint64_t r255_row_hi[128];
    uint64_t r255_col_lo[127];
    uint64_t r255_col_hi[127];

    // p=4369 CRT permutation & 273-edge spanning tree for Phi_4369 reduction.
    uint16_t crt4369_edge_par[273];
    uint16_t crt4369_edge_ch[273];
    uint16_t crt4369_edge_u[273];
    uint16_t crt4369_slot[4369];
    uint16_t rev_crt4369_slot[4369];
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
        t.g257_log[c257] = static_cast<uint8_t>(k);
        t.canon257_to_k2[k] = static_cast<uint16_t>((17u * c257) % 257u);
        c257 = (c257 * 3u) % 257u;
    }
    for (uint32_t m = 0u; m < 256u; ++m) {
        const uint16_t v = t.g257_pow[(256u - m) & 255u];
        t.g257_inv[m] = v;
        t.g257_inv_log[v] = static_cast<uint8_t>(m);
    }

    t.w3 = f2_gf8_pow_ce(kGf8Gamma, 85u);
    const uint8_t w5 = f2_gf8_pow_ce(kGf8Gamma, 51u);
    const uint8_t w17_8 = f2_gf8_pow_ce(kGf8Gamma, 120u);
    const uint16_t w17_16 = f2_gf16_pow_ce(kGf16W4369, 2313u);

    uint8_t w5_p[5] = {};
    w5_p[0] = 1u;
    for (uint32_t i = 1u; i < 5u; ++i) {
        w5_p[i] = f2_gf8_mul_ce(w5_p[i - 1u], w5);
    }
    uint8_t w17_8_p[17] = {};
    uint16_t w17_16_p[17] = {};
    w17_8_p[0]  = 1u;
    w17_16_p[0] = 1u;
    for (uint32_t i = 1u; i < 17u; ++i) {
        w17_8_p[i]  = f2_gf8_mul_ce(w17_8_p[i - 1u], w17_8);
        w17_16_p[i] = f2_gf16_mul_ce(w17_16_p[i - 1u], w17_16);
    }
    uint16_t w257_p[257] = {};
    w257_p[0] = 1u;
    for (uint32_t i = 1u; i < 257u; ++i) {
        w257_p[i] = f2_gf16_mul_ce(w257_p[i - 1u], kGf16W257);
    }

    for (uint32_t m = 0u; m < 256u; ++m) {
        t.w257_zeta[m] = w257_p[t.g257_pow[m]];
    }
    for (uint32_t bit = 0u; bit < 8u; ++bit) {
        const uint32_t step = 1u << bit;
        for (uint32_t i = 0u; i < 256u; ++i) {
            if ((i & step) == 0u) {
                t.w257_zeta[i] = static_cast<uint16_t>(t.w257_zeta[i] ^ t.w257_zeta[i | step]);
            }
        }
    }

    uint8_t exp8[512] = {};
    uint8_t log8[256] = {};
    {
        uint8_t g = 1u;
        for (uint32_t i = 0u; i < 255u; ++i) {
            exp8[i] = g;
            exp8[i + 255u] = g;
            log8[g] = static_cast<uint8_t>(i);
            g = f2_gf8_mul_ce(g, 0x02u);
        }
    }
    auto mul8 = [&](uint8_t a, uint8_t b) noexcept -> uint8_t {
        return (a == 0u || b == 0u)
                   ? uint8_t{0u}
                   : exp8[static_cast<uint32_t>(log8[a]) + static_cast<uint32_t>(log8[b])];
    };

    for (uint32_t a = 0u; a < 256u; ++a) {
        const uint8_t ua = static_cast<uint8_t>(a);
        const uint8_t s = mul8(ua, ua);
        t.sq8[a] = s;
        t.x20_sq8[a] = mul8(kGf16Beta, s);
        t.x20[a] = mul8(kGf16Beta, ua);
    }

    for (uint32_t k = 0u; k < 5u; ++k) {
        for (uint32_t n = 0u; n < 5u; ++n) {
            t.f5_gf8_full[k * 5u + n] = w5_p[(k * n) % 5u];
        }
    }
    for (uint32_t k = 1u; k < 5u; ++k) {
        for (uint32_t n = 0u; n < 5u; ++n) {
            t.f5_gf8_no0[(k - 1u) * 5u + n] = w5_p[(k * n) % 5u];
        }
    }
    for (uint32_t k = 0u; k < 5u; ++k) {
        for (uint32_t n = 1u; n < 5u; ++n) {
            t.f5_gf8_in4[k * 4u + (n - 1u)] = w5_p[(k * n) % 5u];
        }
    }
    for (uint32_t k = 0u; k < 17u; ++k) {
        for (uint32_t n = 0u; n < 17u; ++n) {
            t.f17_gf8_full[k * 17u + n] = w17_8_p[(k * n) % 17u];
        }
    }
    for (uint32_t k = 1u; k < 17u; ++k) {
        for (uint32_t n = 0u; n < 17u; ++n) {
            const uint32_t idx = (k - 1u) * 17u + n;
            const uint32_t e = (k * n) % 17u;
            t.f17_gf8_no0[idx] = w17_8_p[e];
            const uint16_t v16 = w17_16_p[e];
            const uint8_t v0 = static_cast<uint8_t>(v16 & 0xFFu);
            const uint8_t v1 = static_cast<uint8_t>(v16 >> 8u);
            t.f17_16_no0_m0[idx]  = v0;
            t.f17_16_no0_m1b[idx] = t.x20[v1];
            t.f17_16_no0_m01[idx] = static_cast<uint8_t>(v0 ^ v1);
        }
    }
    for (uint32_t k = 0u; k < 17u; ++k) {
        for (uint32_t n = 1u; n < 17u; ++n) {
            const uint32_t idx = k * 16u + (n - 1u);
            const uint32_t e = (k * n) % 17u;
            t.f17_gf8_in16[idx] = w17_8_p[e];
            const uint16_t v16 = w17_16_p[e];
            const uint8_t v0 = static_cast<uint8_t>(v16 & 0xFFu);
            const uint8_t v1 = static_cast<uint8_t>(v16 >> 8u);
            t.f17_16_in16_m0[idx]  = v0;
            t.f17_16_in16_m1b[idx] = t.x20[v1];
            t.f17_16_in16_m01[idx] = static_cast<uint8_t>(v0 ^ v1);
        }
    }

    for (uint32_t i = 0u; i < 255u; ++i) {
        t.prim255_of_bin[i] = 0xFFu;
    }
    for (uint32_t n1 = 0u; n1 < 3u; ++n1) {
        for (uint32_t n2 = 0u; n2 < 5u; ++n2) {
            for (uint32_t n3 = 0u; n3 < 17u; ++n3) {
                const uint32_t idx = (85u * n1 + 51u * n2 + 120u * n3) % 255u;
                const uint8_t slot = static_cast<uint8_t>((n1 * 5u + n2) * 17u + n3);
                t.crt255_slot[idx] = slot;
                if (n1 >= 1u && n2 >= 1u && n3 >= 1u) {
                    const uint8_t p_idx = static_cast<uint8_t>(
                        ((n1 - 1u) * 4u + (n2 - 1u)) * 16u + (n3 - 1u));
                    t.prim255_of_bin[idx] = p_idx;
                }
            }
        }
    }
    for (uint32_t u = 0u; u < 255u; ++u) {
        const uint32_t rev = (u == 0u) ? 0u : (255u - u);
        t.rev_crt255_slot[u] = t.crt255_slot[rev];
    }

    // Precompute exact 2-way 255-point GF(2^8) Rader-NTT 4x4 spectral matrices for DFT-257!
    auto dft255_ce_half = [&](uint32_t m_off, uint8_t out_lo[255], uint8_t out_hi[255]) noexcept {
        uint8_t a_lo[255] = {};
        uint8_t a_hi[255] = {};
        for (uint32_t m = 0u; m < 128u; ++m) {
            const uint16_t wv = w257_p[t.g257_pow[m_off + m]];
            const uint32_t sl = t.crt255_slot[m];
            a_lo[sl] = static_cast<uint8_t>(wv & 0xFFu);
            a_hi[sl] = static_cast<uint8_t>(wv >> 8u);
        }
        uint8_t b_lo[255] = {};
        uint8_t b_hi[255] = {};
        // Axis 3
        for (uint32_t i = 0u; i < 85u; ++i) {
            const uint8_t s_lo = static_cast<uint8_t>(a_lo[85u + i] ^ a_lo[170u + i]);
            const uint8_t s_hi = static_cast<uint8_t>(a_hi[85u + i] ^ a_hi[170u + i]);
            b_lo[i] = static_cast<uint8_t>(a_lo[i] ^ s_lo);
            b_hi[i] = static_cast<uint8_t>(a_hi[i] ^ s_hi);
            const uint8_t y1_lo = static_cast<uint8_t>(mul8(t.w3, s_lo) ^ a_lo[i] ^ a_lo[170u + i]);
            const uint8_t y1_hi = static_cast<uint8_t>(mul8(t.w3, s_hi) ^ a_hi[i] ^ a_hi[170u + i]);
            b_lo[85u + i]  = y1_lo;
            b_hi[85u + i]  = y1_hi;
            b_lo[170u + i] = static_cast<uint8_t>(y1_lo ^ s_lo);
            b_hi[170u + i] = static_cast<uint8_t>(y1_hi ^ s_hi);
        }
        // Axis 5
        for (uint32_t k1 = 0u; k1 < 3u; ++k1) {
            for (uint32_t k2 = 0u; k2 < 5u; ++k2) {
                for (uint32_t n3 = 0u; n3 < 17u; ++n3) {
                    uint8_t sl = 0u;
                    uint8_t sh = 0u;
                    for (uint32_t n2 = 0u; n2 < 5u; ++n2) {
                        const uint8_t c = t.f5_gf8_full[k2 * 5u + n2];
                        const uint32_t idx = (k1 * 5u + n2) * 17u + n3;
                        sl = static_cast<uint8_t>(sl ^ mul8(c, b_lo[idx]));
                        sh = static_cast<uint8_t>(sh ^ mul8(c, b_hi[idx]));
                    }
                    a_lo[(k1 * 5u + k2) * 17u + n3] = sl;
                    a_hi[(k1 * 5u + k2) * 17u + n3] = sh;
                }
            }
        }
        // Axis 17
        for (uint32_t r = 0u; r < 15u; ++r) {
            for (uint32_t k3 = 0u; k3 < 17u; ++k3) {
                uint8_t sl = 0u;
                uint8_t sh = 0u;
                for (uint32_t n3 = 0u; n3 < 17u; ++n3) {
                    const uint8_t c = t.f17_gf8_full[k3 * 17u + n3];
                    sl = static_cast<uint8_t>(sl ^ mul8(c, a_lo[r * 17u + n3]));
                    sh = static_cast<uint8_t>(sh ^ mul8(c, a_hi[r * 17u + n3]));
                }
                out_lo[r * 17u + k3] = sl;
                out_hi[r * 17u + k3] = sh;
            }
        }
    };
    uint8_t w0_lo[255] = {};
    uint8_t w0_hi[255] = {};
    uint8_t w1_lo[255] = {};
    uint8_t w1_hi[255] = {};
    dft255_ce_half(0u, w0_lo, w0_hi);
    dft255_ce_half(128u, w1_lo, w1_hi);
    for (uint32_t s = 0u; s < 255u; ++s) {
        const uint8_t a0 = w0_lo[s];
        const uint8_t a1 = w0_hi[s];
        const uint8_t b0 = w1_lo[s];
        const uint8_t b1 = w1_hi[s];
        const uint8_t a1b = t.x20[a1];
        const uint8_t b1b = t.x20[b1];
        const uint8_t a01 = static_cast<uint8_t>(a0 ^ a1);
        const uint8_t b01 = static_cast<uint8_t>(b0 ^ b1);
        uint8_t* m = t.ntt255_mat4x4 + s * 16u;
        m[0]  = a0;  m[1]  = a1b; m[2]  = b0;  m[3]  = b1b;
        m[4]  = a1;  m[5]  = a01; m[6]  = b1;  m[7]  = b01;
        m[8]  = b0;  m[9]  = b1b; m[10] = a0;  m[11] = a1b;
        m[12] = b1;  m[13] = b01; m[14] = a1;  m[15] = a01;
    }

    uint8_t num[282] = {};
    num[0] = 1u;
    num[255] = 1u;
    uint32_t deg = 255u;
    const uint32_t muls[3] = {3u, 5u, 17u};
    for (uint32_t mi = 0u; mi < 3u; ++mi) {
        const uint32_t sh = muls[mi];
        for (int32_t i = static_cast<int32_t>(deg); i >= 0; --i) {
            num[static_cast<uint32_t>(i) + sh] =
                static_cast<uint8_t>(num[static_cast<uint32_t>(i) + sh] ^ num[static_cast<uint32_t>(i)]);
        }
        deg += sh;
    }
    const uint32_t divs[4] = {1u, 15u, 51u, 85u};
    for (uint32_t di = 0u; di < 4u; ++di) {
        const uint32_t dv = divs[di];
        uint8_t q[282] = {};
        for (int32_t d = static_cast<int32_t>(deg); d >= static_cast<int32_t>(dv); --d) {
            const uint32_t ud = static_cast<uint32_t>(d);
            if (num[ud] != 0u) {
                const uint32_t sh = ud - dv;
                q[sh] = 1u;
                num[sh] ^= 1u;
                num[sh + dv] ^= 1u;
            }
        }
        deg -= dv;
        for (uint32_t i = 0u; i <= deg; ++i) {
            num[i] = q[i];
        }
    }
    uint64_t phi_lo = 0u;
    uint64_t phi_hi = 0u;
    for (uint32_t i = 0u; i < 64u; ++i) {
        if (num[i] != 0u) phi_lo |= (uint64_t{1u} << i);
        if (num[64u + i] != 0u) phi_hi |= (uint64_t{1u} << i);
    }
    uint64_t rem_lo = phi_lo;
    uint64_t rem_hi = phi_hi;
    for (uint32_t col = 0u; col < 127u; ++col) {
        t.r255_col_lo[col] = rem_lo;
        t.r255_col_hi[col] = rem_hi;
        for (uint32_t u = 0u; u < 64u; ++u) {
            if (((rem_lo >> u) & uint64_t{1u}) != 0u) {
                if (col < 64u) t.r255_row_lo[u] |= (uint64_t{1u} << col);
                else           t.r255_row_hi[u] |= (uint64_t{1u} << (col - 64u));
            }
            if (((rem_hi >> u) & uint64_t{1u}) != 0u) {
                if (col < 64u) t.r255_row_lo[64u + u] |= (uint64_t{1u} << col);
                else           t.r255_row_hi[64u + u] |= (uint64_t{1u} << (col - 64u));
            }
        }
        const uint64_t msb = (rem_hi >> 63u) & uint64_t{1u};
        const uint64_t carry = (rem_lo >> 63u) & uint64_t{1u};
        rem_hi = (rem_hi << 1u) | carry;
        rem_lo = (rem_lo << 1u);
        if (msb != 0u) {
            rem_lo ^= phi_lo;
            rem_hi ^= phi_hi;
        }
    }

    for (uint32_t u = 0u; u < 4369u; ++u) {
        t.crt4369_slot[u] = static_cast<uint16_t>((u % 17u) * 257u + (u % 257u));
        const uint32_t rev = (u == 0u) ? 0u : (4369u - u);
        t.rev_crt4369_slot[u] = static_cast<uint16_t>((rev % 17u) * 257u + (rev % 257u));
    }

    uint16_t adj_nb[274][18] = {};
    uint16_t adj_u[274][18]  = {};
    uint8_t  adj_deg[274]    = {};
    for (uint32_t u = 4096u; u < 4369u; ++u) {
        const uint16_t a = static_cast<uint16_t>(u % 17u);
        const uint16_t b = static_cast<uint16_t>(17u + (u % 257u));
        const uint8_t da = adj_deg[a]++;
        const uint8_t db = adj_deg[b]++;
        adj_nb[a][da] = b;
        adj_u[a][da]  = static_cast<uint16_t>(u);
        adj_nb[b][db] = a;
        adj_u[b][db]  = static_cast<uint16_t>(u);
    }
    uint8_t  vis[274]   = {};
    uint16_t queue[274] = {};
    vis[0] = 1u;
    queue[0] = 0u;
    uint32_t q_head = 0u;
    uint32_t q_tail = 1u;
    uint32_t e_cnt  = 0u;
    while (q_head < q_tail) {
        const uint16_t v = queue[q_head++];
        const uint8_t deg_v = adj_deg[v];
        for (uint8_t di = 0u; di < deg_v; ++di) {
            const uint16_t nb = adj_nb[v][di];
            if (vis[nb] == 0u) {
                vis[nb] = 1u;
                queue[q_tail++] = nb;
                t.crt4369_edge_par[e_cnt] = v;
                t.crt4369_edge_ch[e_cnt]  = nb;
                t.crt4369_edge_u[e_cnt]   = adj_u[v][di];
                ++e_cnt;
            }
        }
    }
    return t;
}

constexpr F2SimdConstTables kF2Tbl = make_f2_const_tables();

static_assert(kF2Tbl.w257_zeta[0] == 1u, "W257 Zeta DC term must equal 1");
static_assert((kF2Tbl.ntt255_mat4x4[0] ^ kF2Tbl.ntt255_mat4x4[2]) == 1u &&
              (kF2Tbl.ntt255_mat4x4[4] ^ kF2Tbl.ntt255_mat4x4[6]) == 0u,
              "Rader-NTT255 DC sum of all primitive 257th roots must equal 1");
static_assert(kF2Tbl.crt4369_edge_u[272] >= 4096u, "CRT-4369 BFS tree must span all 273 edges");
static_assert(kF2Tbl.sq8[0x02u] == 0x04u, "GF8 squaring LUT sanity");

inline uint16_t gf16_sq_fast(uint16_t v) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(v & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(v >> 8u);
    const uint8_t c0 = static_cast<uint8_t>(kF2Tbl.sq8[a0] ^ kF2Tbl.x20_sq8[a1]);
    const uint8_t c1 = kF2Tbl.sq8[a1];
    return static_cast<uint16_t>(static_cast<uint16_t>(c0) |
                                 (static_cast<uint16_t>(c1) << 8u));
}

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

inline size_t f2_dft_work_strips(const F2Plan& plan) noexcept {
    if (plan.p == 255u) {
        return 336u;
    }
    if (plan.p == 257u) {
        return kDft257WorkStrips;
    }
    return 4369u + 257u + kDft257WorkStrips; // 5523
}

// ============================================================================
// Strip-Batched Zeta & Exact 5,683-mul Short-Karatsuba (Public API Contract)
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

// ============================================================================
// Split-(lo, hi) DFT-257 Engine:
//   - On ALL 5 SIMD ISAs (SSSE3..AVX512_GFNI): 2-way 255-point GF(2^8) Good-Thomas
//     Rader-NTT (2.7x fewer GF8 MACs, 4 KiB L1-hot .rodata, 0 8-bit Zetas, needs 767*2*half B!).
//   - On LYNX_ISA_SCALAR: exact 5,683-mul Rader-Zeta Short-Karatsuba (needs 897*2*half B!).
// On entry:  buf[0..256*half) = A_lo, buf[256*half..512*half) = A_hi.
// On exit:   buf[0..256*half) = C_lo, buf[512*half..768*half) = C_hi.
// ============================================================================

void dft255_gf8_full_line(const lynx_internal::KernelTable& kt,
                          uint8_t*                          in_buf,
                          uint8_t*                          out_buf,
                          size_t                            W) noexcept {
    const size_t blk85 = 85u * W;
    const size_t blk17 = 17u * W;
    // Axis 3: in_buf -> out_buf (1 GF8 mul!)
    const uint8_t* x0 = in_buf;
    const uint8_t* x1 = in_buf + blk85;
    const uint8_t* x2 = in_buf + 2u * blk85;
    uint8_t* y0 = out_buf;
    uint8_t* y1 = out_buf + blk85;
    uint8_t* y2 = out_buf + 2u * blk85;
    kt.xor_diff(x1, x2, y2, blk85);
    kt.xor_diff(x0, y2, y0, blk85);
    kt.gf8_mul(y1, y2, kF2Tbl.w3, blk85);
    kt.xor_acc(y1, x0, blk85);
    kt.xor_acc(y1, x2, blk85);
    kt.xor_acc(y2, y1, blk85);

    // Axis 5: out_buf -> in_buf (3 calls of 5x5 over 17*W!)
    for (uint32_t k1 = 0u; k1 < 3u; ++k1) {
        const uint8_t* bin = out_buf + static_cast<size_t>(k1) * blk85;
        uint8_t* bout      = in_buf  + static_cast<size_t>(k1) * blk85;
        const uint8_t* in5[5] = {
            bin + 0u * blk17, bin + 1u * blk17, bin + 2u * blk17,
            bin + 3u * blk17, bin + 4u * blk17
        };
        uint8_t* out5[5] = {
            bout + 0u * blk17, bout + 1u * blk17, bout + 2u * blk17,
            bout + 3u * blk17, bout + 4u * blk17
        };
        kt.gf8_mul_add_batch(kF2Tbl.f5_gf8_full, 5u, 5u, in5, out5, blk17, false);
    }

    // Axis 17: in_buf -> out_buf (15 calls of 17x17 over W!)
    for (uint32_t r = 0u; r < 15u; ++r) {
        const uint8_t* bin = in_buf  + static_cast<size_t>(r) * blk17;
        uint8_t* bout      = out_buf + static_cast<size_t>(r) * blk17;
        const uint8_t* in17[17];
        uint8_t* out17[17];
        for (uint32_t i = 0u; i < 17u; ++i) {
            in17[i]  = bin  + static_cast<size_t>(i) * W;
            out17[i] = bout + static_cast<size_t>(i) * W;
        }
        kt.gf8_mul_add_batch(kF2Tbl.f17_gf8_full, 17u, 17u, in17, out17, W, false);
    }
}

void dft257_split_rader_core(const lynx_internal::KernelTable& kt,
                             uint8_t*                          buf,
                             const uint8_t*                    in0_lo,
                             const uint8_t*                    in0_hi,
                             uint8_t*                          out0_lo,
                             uint8_t*                          out0_hi,
                             size_t                            half) noexcept {
    const size_t W = 2u * half;

    if (kt.isa == LYNX_ISA_SCALAR) {
        // Exact 5,683-mul Rader-Zeta Short-Karatsuba inside 897 * W = 1794 * half bytes!
        uint8_t* C_u16    = buf;
        uint8_t* A_u16    = buf + 256u * W;
        uint8_t* kara_tmp = buf + 512u * W;
        for (uint32_t m = 0u; m < 256u; ++m) {
            interleave_u16_split(buf + static_cast<size_t>(m) * half,
                                 buf + static_cast<size_t>(256u + m) * half,
                                 A_u16 + static_cast<size_t>(m) * W, half);
        }
        zeta_strip(kt, A_u16, 8u, W, W);
        if (out0_lo != nullptr) {
            deinterleave_u16_split(A_u16, out0_lo, out0_hi, half);
            if (in0_lo != nullptr) {
                kt.xor_acc(out0_lo, in0_lo, half);
                kt.xor_acc(out0_hi, in0_hi, half);
            }
        }
        short_kara_gf16_strip(kt, A_u16, kF2Tbl.w257_zeta, C_u16, 256u, W, W, kara_tmp, nullptr);
        if (in0_lo != nullptr) {
            interleave_u16_split(in0_lo, in0_hi, kara_tmp, half);
            kt.xor_acc(C_u16 + 255u * W, kara_tmp, W);
        }
        zeta_strip(kt, C_u16, 8u, W, W);
        uint8_t* dst_hi = buf + 512u * half;
        uint8_t* dst_lo = buf + 768u * half;
        for (uint32_t k = 0u; k < 256u; ++k) {
            deinterleave_u16_split(C_u16 + static_cast<size_t>(k) * W,
                                   dst_lo + static_cast<size_t>(k) * half,
                                   dst_hi + static_cast<size_t>(k) * half, half);
        }
        memcpy(buf, dst_lo, 256u * half);
        return;
    }

    // 2-way 255-point pure-GF(2^8) Good-Thomas Rader-NTT inside 767 * W = 1534 * half bytes!
    // Slot layout: slot0=[0..510*half), slot1=[510*half..1020*half), slot2=[1024*half..1534*half).
    uint8_t* slot0 = buf;
    uint8_t* slot1 = buf + 510u * half;
    uint8_t* slot2 = buf + 1024u * half;

    // 1. Load A1 (m = 128..255) into slot2 (zero-padded 128..254) and run DFT-255 -> slot1!
    memset(slot2, 0, 255u * W);
    for (uint32_t m = 0u; m < 128u; ++m) {
        uint8_t* dst = slot2 + static_cast<size_t>(kF2Tbl.crt255_slot[m]) * W;
        memcpy(dst,        buf + static_cast<size_t>(128u + m) * half, half);
        memcpy(dst + half, buf + static_cast<size_t>(384u + m) * half, half);
    }
    dft255_gf8_full_line(kt, slot2, slot1, W); // A1_hat in slot1; slot2 free!

    // 2. Load A0 (m = 0..127) into slot2 (zero-padded 128..254) and run DFT-255 -> slot0!
    memset(slot2, 0, 255u * W);
    for (uint32_t m = 0u; m < 128u; ++m) {
        uint8_t* dst = slot2 + static_cast<size_t>(kF2Tbl.crt255_slot[m]) * W;
        memcpy(dst,        buf + static_cast<size_t>(m) * half, half);
        memcpy(dst + half, buf + static_cast<size_t>(256u + m) * half, half);
    }
    dft255_gf8_full_line(kt, slot2, slot0, W); // A0_hat in slot0; slot2 free!

    if (out0_lo != nullptr) {
        kt.xor_diff(slot0,        slot1,        out0_lo, half);
        kt.xor_diff(slot0 + half, slot1 + half, out0_hi, half);
        if (in0_lo != nullptr) {
            kt.xor_acc(out0_lo, in0_lo, half);
            kt.xor_acc(out0_hi, in0_hi, half);
        }
    }

    // 3. 255 pointwise 4x4 GF(2^8) products: Y0_hat -> slot2, Y1_hat -> slot1 (slot0 dead!).
    alignas(64) uint8_t y1_tmp[2u * 1024u];
    for (uint32_t s = 0u; s < 255u; ++s) {
        const size_t off = static_cast<size_t>(s) * W;
        const uint8_t* in4[4] = {
            slot0 + off, slot0 + off + half,
            slot1 + off, slot1 + off + half
        };
        uint8_t* out4[4] = {
            slot2 + off, slot2 + off + half,
            y1_tmp,      y1_tmp + half
        };
        kt.gf8_mul_add_batch(kF2Tbl.ntt255_mat4x4 + static_cast<size_t>(s) * 16u,
                             4u, 4u, in4, out4, half, false);
        memcpy(slot1 + off, y1_tmp, W);
    }

    // 4. Two inverse DFT-255s: Y0 -> slot0 (rev_crt255_slot), Y1 -> slot2 (rev_crt255_slot)!
    dft255_gf8_full_line(kt, slot2, slot0, W); // Y0 in slot0; slot2 free!
    dft255_gf8_full_line(kt, slot1, slot2, W); // Y1 in slot2; slot1 free!

    // 5. Recombine C[k] = Y0[k] ^ Y1[(k+128)%256] (^ in0) directly into C_hi=buf+512*half,
    //    C_lo_tmp=buf+768*half (strictly disjoint from slot0=[0..510*half) and slot2=[1024*half..)!).
    uint8_t* dst_hi = buf + 512u * half;
    uint8_t* dst_lo = buf + 768u * half;
    auto combine_pair = [&](uint32_t k, const uint8_t* y0p, const uint8_t* y1p) noexcept {
        uint8_t* clo = dst_lo + static_cast<size_t>(k) * half;
        uint8_t* chi = dst_hi + static_cast<size_t>(k) * half;
        if (half <= 128u) {
            if (in0_lo != nullptr) {
                size_t i = 0u;
                for (; i + 8u <= half; i += 8u) {
                    uint64_t a = 0u, b = 0u, c = 0u;
                    memcpy(&a, y0p + i, 8u); memcpy(&b, y1p + i, 8u); memcpy(&c, in0_lo + i, 8u);
                    a ^= b ^ c; memcpy(clo + i, &a, 8u);
                    memcpy(&a, y0p + half + i, 8u); memcpy(&b, y1p + half + i, 8u); memcpy(&c, in0_hi + i, 8u);
                    a ^= b ^ c; memcpy(chi + i, &a, 8u);
                }
                for (; i < half; ++i) {
                    clo[i] = static_cast<uint8_t>(y0p[i] ^ y1p[i] ^ in0_lo[i]);
                    chi[i] = static_cast<uint8_t>(y0p[half + i] ^ y1p[half + i] ^ in0_hi[i]);
                }
            } else {
                xor_diff_small(y0p,        y1p,        clo, half);
                xor_diff_small(y0p + half, y1p + half, chi, half);
            }
        } else if (in0_lo != nullptr) {
            const uint8_t* sl[3] = {y0p, y1p, in0_lo};
            const uint8_t* sh[3] = {y0p + half, y1p + half, in0_hi};
            kt.xor_multi_region(clo, sl, 3u, half, false);
            kt.xor_multi_region(chi, sh, 3u, half, false);
        } else {
            kt.xor_diff(y0p,        y1p,        clo, half);
            kt.xor_diff(y0p + half, y1p + half, chi, half);
        }
    };
    auto combine_single = [&](uint32_t k, const uint8_t* yp) noexcept {
        uint8_t* clo = dst_lo + static_cast<size_t>(k) * half;
        uint8_t* chi = dst_hi + static_cast<size_t>(k) * half;
        if (in0_lo != nullptr) {
            if (half <= 128u) {
                xor_diff_small(yp,        in0_lo, clo, half);
                xor_diff_small(yp + half, in0_hi, chi, half);
            } else {
                kt.xor_diff(yp,        in0_lo, clo, half);
                kt.xor_diff(yp + half, in0_hi, chi, half);
            }
        } else {
            memcpy(clo, yp,        half);
            memcpy(chi, yp + half, half);
        }
    };

    for (uint32_t k = 0u; k < 127u; ++k) {
        combine_pair(k,
                     slot0 + static_cast<size_t>(kF2Tbl.rev_crt255_slot[k]) * W,
                     slot2 + static_cast<size_t>(kF2Tbl.rev_crt255_slot[k + 128u]) * W);
    }
    combine_single(127u, slot0 + static_cast<size_t>(kF2Tbl.rev_crt255_slot[127u]) * W);
    for (uint32_t k = 128u; k < 255u; ++k) {
        combine_pair(k,
                     slot0 + static_cast<size_t>(kF2Tbl.rev_crt255_slot[k]) * W,
                     slot2 + static_cast<size_t>(kF2Tbl.rev_crt255_slot[k - 128u]) * W);
    }
    combine_single(255u, slot2 + static_cast<size_t>(kF2Tbl.rev_crt255_slot[127u]) * W);

    memcpy(buf, dst_lo, 256u * half);
}

// ============================================================================
// Multi-Stream Batched XOR & Fast 1x-Read Syndrome Accumulation
// ============================================================================

inline void xor_streams_into(const lynx_internal::KernelTable& kt,
                             uint8_t*                          dst,
                             const uint8_t* const*             srcs,
                             uint32_t                          src_count,
                             size_t                            len,
                             bool                              accumulate) noexcept {
    if (src_count == 0u) {
        if (!accumulate) {
            memset(dst, 0, len);
        }
        return;
    }
    if (src_count == 1u) {
        if (accumulate) {
            kt.xor_acc(dst, srcs[0], len);
        } else {
            memcpy(dst, srcs[0], len);
        }
        return;
    }
    kt.xor_multi_region(dst, srcs, src_count, len, accumulate);
}

// Fast 1x-read j-outer accumulation of B rows (`row0 .. row0 + B - 1`) for p=255 into
// CRT-permuted `grid[(crt_slot[dst_u] * B + b) * len]`! Reads each shard strictly ONCE across all B rows!
void accumulate_rows_255_jouter(const F2Plan&                     plan,
                                const lynx_internal::KernelTable& kt,
                                const uint8_t* const*             shards,
                                const uint8_t*                    is_erased,
                                uint32_t                          row0,
                                uint32_t                          B,
                                size_t                            subpacket_bytes,
                                size_t                            off,
                                size_t                            len,
                                uint8_t*                          grid) noexcept {
    const size_t W = static_cast<size_t>(B) * len;
    memset(grid, 0, 255u * W);
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (is_erased[j] != 0u) {
            continue;
        }
        uint32_t sh[8];
        for (uint32_t b = 0u; b < B; ++b) {
            sh[b] = ((row0 + b) * j) % 255u;
        }
        const uint8_t* sj = shards[j] + off;
        for (uint32_t u = 0u; u < 128u; ++u) {
            const uint8_t* src = sj + static_cast<size_t>(u) * subpacket_bytes;
            for (uint32_t b = 0u; b < B; ++b) {
                const uint32_t du = (u + sh[b] >= 255u) ? (u + sh[b] - 255u) : (u + sh[b]);
                kt.xor_acc(grid + static_cast<size_t>(kF2Tbl.crt255_slot[du]) * W +
                               static_cast<size_t>(b) * len,
                           src, len);
            }
        }
    }
}

// 8-way breakpoint-split contiguous shift-XOR helper (reduces dst_buf RMW traffic by 8x on SIMD!).
// Accumulates active shards `act_j[0..lim-1]` (lim <= 8) with shifts `sh[0..lim-1]` into
// `dst_buf[0..p * subpacket_bytes)`.
void accumulate_batch_bp8(const lynx_internal::KernelTable& kt,
                          const uint8_t* const*             shards,
                          const uint32_t*                   act_j,
                          const uint32_t*                   sh,
                          uint32_t                          lim,
                          uint32_t                          p,
                          uint32_t                          alpha,
                          size_t                            subpacket_bytes,
                          uint8_t*                          dst_buf,
                          bool                              init_done) noexcept {
    uint32_t bp[18];
    const uint8_t* srcs[8];
    uint32_t nb = 0u;
    bp[nb++] = 0u;
    bp[nb++] = p;
    for (uint32_t bi = 0u; bi < lim; ++bi) {
        const uint32_t s = sh[bi];
        bp[nb++] = s;
        uint32_t e = s + alpha;
        if (e >= p) e -= p;
        bp[nb++] = e;
    }
    for (uint32_t i = 1u; i < nb; ++i) {
        const uint32_t v = bp[i];
        uint32_t k = i;
        while (k > 0u && bp[k - 1u] > v) {
            bp[k] = bp[k - 1u];
            --k;
        }
        bp[k] = v;
    }
    for (uint32_t i = 0u; i + 1u < nb; ++i) {
        const uint32_t a = bp[i];
        const uint32_t b = bp[i + 1u];
        if (a == b) continue;
        uint32_t sc = 0u;
        for (uint32_t bi = 0u; bi < lim; ++bi) {
            const uint32_t u = (a >= sh[bi]) ? (a - sh[bi]) : (a + p - sh[bi]);
            if (u < alpha) {
                srcs[sc++] = shards[act_j[bi]] + static_cast<size_t>(u) * subpacket_bytes;
            }
        }
        uint8_t* dst = dst_buf + static_cast<size_t>(a) * subpacket_bytes;
        const size_t len = static_cast<size_t>(b - a) * subpacket_bytes;
        if (sc == 0u) {
            if (!init_done) memset(dst, 0, len);
        } else if (sc == 1u) {
            if (init_done) kt.xor_acc(dst, srcs[0], len);
            else           memcpy(dst, srcs[0], len);
        } else {
            kt.xor_multi_region(dst, srcs, sc, len, init_done);
        }
    }
}

// Multi-row j-outer 1x-read spatial syndrome accumulation for B rows (`row0 .. row0 + B - 1`)
// into natural layout `dst_buf[b * p * len + du * len]` (reads each active shard STRICTLY ONCE!).
// On SIMD ISAs with `len == subpacket_bytes`, uses j0(step 8)-outer 8-way breakpoint xor_multi_region
// (8x less dst_buf RMW + B-fold less DRAM reads -> 2x-2.6x faster!).
void accumulate_rows_natural_multi_f2(const F2Plan&                     plan,
                                      const lynx_internal::KernelTable& kt,
                                      const uint8_t* const*             shards,
                                      const uint8_t*                    is_erased,
                                      uint32_t                          row0,
                                      uint32_t                          B,
                                      size_t                            subpacket_bytes,
                                      size_t                            off,
                                      size_t                            len,
                                      uint8_t*                          dst_buf) noexcept {
    const uint32_t p = plan.p;
    const uint32_t alpha = plan.alpha;
    const size_t row_bytes = static_cast<size_t>(p) * len;

    if (len == subpacket_bytes && kt.isa != LYNX_ISA_SCALAR) {
        uint32_t act_j[kMaxNodes];
        uint32_t act_cnt = 0u;
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (is_erased != nullptr && is_erased[j] != 0u) continue;
            act_j[act_cnt++] = j;
        }
        if (act_cnt == 0u) {
            memset(dst_buf, 0, static_cast<size_t>(B) * row_bytes);
            return;
        }
        uint32_t sh[8];
        for (uint32_t ai = 0u; ai < act_cnt; ai += 8u) {
            const uint32_t lim = (act_cnt - ai < 8u) ? (act_cnt - ai) : 8u;
            const bool init_done = (ai > 0u);
            for (uint32_t b = 0u; b < B; ++b) {
                const uint32_t row = row0 + b;
                for (uint32_t bi = 0u; bi < lim; ++bi) {
                    sh[bi] = (row * act_j[ai + bi]) % p;
                }
                accumulate_batch_bp8(kt, shards, act_j + ai, sh, lim, p, alpha,
                                     subpacket_bytes,
                                     dst_buf + static_cast<size_t>(b) * row_bytes,
                                     init_done);
            }
        }
        return;
    }

    memset(dst_buf, 0, static_cast<size_t>(B) * row_bytes);

    if (len == subpacket_bytes) {
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (is_erased != nullptr && is_erased[j] != 0u) continue;
            const uint8_t* sj = shards[j];
            for (uint32_t b = 0u; b < B; ++b) {
                const uint32_t shift = ((row0 + b) * j) % p;
                const uint32_t n1 = (alpha <= p - shift) ? alpha : (p - shift);
                uint8_t* rb = dst_buf + static_cast<size_t>(b) * row_bytes;
                kt.xor_acc(rb + static_cast<size_t>(shift) * subpacket_bytes,
                           sj, static_cast<size_t>(n1) * subpacket_bytes);
                if (n1 < alpha) {
                    kt.xor_acc(rb,
                               sj + static_cast<size_t>(n1) * subpacket_bytes,
                               static_cast<size_t>(alpha - n1) * subpacket_bytes);
                }
            }
        }
        return;
    }

    uint32_t sh[16];
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (is_erased != nullptr && is_erased[j] != 0u) continue;
        for (uint32_t b = 0u; b < B; ++b) {
            sh[b] = ((row0 + b) * j) % p;
        }
        const uint8_t* sj = shards[j] + off;
        for (uint32_t u = 0u; u < alpha; ++u) {
            const uint8_t* src = sj + static_cast<size_t>(u) * subpacket_bytes;
            if (len <= 64u) {
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint32_t du = (u + sh[b] >= p) ? (u + sh[b] - p) : (u + sh[b]);
                    xor_acc_small(dst_buf + static_cast<size_t>(b) * row_bytes +
                                      static_cast<size_t>(du) * len,
                                  src, len);
                }
            } else {
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint32_t du = (u + sh[b] >= p) ? (u + sh[b] - p) : (u + sh[b]);
                    kt.xor_acc(dst_buf + static_cast<size_t>(b) * row_bytes +
                                   static_cast<size_t>(du) * len,
                               src, len);
                }
            }
        }
    }
}

// Accumulate a single spatial syndrome row `row` in natural u-order [0..p-1] of width `len`.
// Uses 2-range contiguous shift-XOR when `len == subpacket_bytes && !is_odd_tail`,
// else fast sequential j-outer `kt.xor_acc`!
void accumulate_row_natural_f2(const F2Plan&                     plan,
                               const lynx_internal::KernelTable& kt,
                               const uint8_t* const*             shards,
                               const uint8_t*                    is_erased,
                               uint32_t                          row,
                               size_t                            subpacket_bytes,
                               size_t                            off,
                               size_t                            len,
                               bool                              is_odd_tail,
                               uint8_t*                          dst_buf) noexcept {
    const uint32_t p = plan.p;
    const uint32_t alpha = plan.alpha;

    if (!is_odd_tail && len == subpacket_bytes) {
        const size_t shard_bytes = static_cast<size_t>(alpha) * subpacket_bytes;
        if (row == 0u) {
            const uint8_t* batch[kXorBatchMax];
            uint32_t b_cnt = 0u;
            bool acc = false;
            for (uint32_t j = 0u; j < plan.n; ++j) {
                if (is_erased[j] != 0u) continue;
                batch[b_cnt++] = shards[j];
                if (b_cnt == kXorBatchMax) {
                    kt.xor_multi_region(dst_buf, batch, b_cnt, shard_bytes, acc);
                    acc = true;
                    b_cnt = 0u;
                }
            }
            if (b_cnt > 0u) {
                xor_streams_into(kt, dst_buf, batch, b_cnt, shard_bytes, acc);
                acc = true;
            }
            if (!acc) {
                memset(dst_buf, 0, shard_bytes);
            }
            if (p > alpha) {
                memset(dst_buf + shard_bytes, 0, static_cast<size_t>(p - alpha) * subpacket_bytes);
            }
            return;
        }
        if (kt.isa != LYNX_ISA_SCALAR) {
            uint32_t act_j[kMaxNodes];
            uint32_t act_cnt = 0u;
            for (uint32_t j = 0u; j < plan.n; ++j) {
                if (is_erased[j] != 0u) continue;
                act_j[act_cnt++] = j;
            }
            if (act_cnt == 0u) {
                memset(dst_buf, 0, static_cast<size_t>(p) * subpacket_bytes);
                return;
            }
            uint32_t sh[8];
            // Cap p=4369 (power-of-2 256 KiB+ shards) to 4-way so 4 inputs + 1 dst <= 8-way L1d!
            const uint32_t step_k = (p == 4369u) ? 4u : 8u;
            for (uint32_t ai = 0u; ai < act_cnt; ai += step_k) {
                const uint32_t lim = (act_cnt - ai < step_k) ? (act_cnt - ai) : step_k;
                for (uint32_t bi = 0u; bi < lim; ++bi) {
                    sh[bi] = (row * act_j[ai + bi]) % p;
                }
                accumulate_batch_bp8(kt, shards, act_j + ai, sh, lim, p, alpha,
                                     subpacket_bytes, dst_buf, ai > 0u);
            }
            return;
        }
        memset(dst_buf, 0, static_cast<size_t>(p) * subpacket_bytes);
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (is_erased[j] != 0u) continue;
            const uint32_t shift = (row * j) % p;
            const uint32_t n1 = (alpha <= p - shift) ? alpha : (p - shift);
            kt.xor_acc(dst_buf + static_cast<size_t>(shift) * subpacket_bytes,
                       shards[j],
                       static_cast<size_t>(n1) * subpacket_bytes);
            if (n1 < alpha) {
                kt.xor_acc(dst_buf,
                           shards[j] + static_cast<size_t>(n1) * subpacket_bytes,
                           static_cast<size_t>(alpha - n1) * subpacket_bytes);
            }
        }
        return;
    }

    memset(dst_buf, 0, static_cast<size_t>(p) * len);
    if (is_odd_tail) {
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (is_erased[j] != 0u) continue;
            const uint32_t shift = (row * j) % p;
            const uint8_t* sj = shards[j] + off;
            for (uint32_t u = 0u; u < alpha; ++u) {
                const uint32_t du = (u + shift >= p) ? (u + shift - p) : (u + shift);
                dst_buf[static_cast<size_t>(du) * len] = static_cast<uint8_t>(
                    dst_buf[static_cast<size_t>(du) * len] ^ sj[static_cast<size_t>(u) * subpacket_bytes]);
            }
        }
        return;
    }

    if (row == 0u) {
        const uint8_t* srcs[kXorBatchMax];
        for (uint32_t u = 0u; u < alpha; ++u) {
            uint8_t* dst = dst_buf + static_cast<size_t>(u) * len;
            const size_t u_off = static_cast<size_t>(u) * subpacket_bytes + off;
            bool acc = false;
            uint32_t bc = 0u;
            for (uint32_t j = 0u; j < plan.n; ++j) {
                if (is_erased[j] != 0u) continue;
                srcs[bc++] = shards[j] + u_off;
                if (bc == kXorBatchMax) {
                    kt.xor_multi_region(dst, srcs, bc, len, acc);
                    acc = true;
                    bc = 0u;
                }
            }
            if (bc > 0u) {
                xor_streams_into(kt, dst, srcs, bc, len, acc);
            }
        }
        return;
    }

    // When `len >= 64 && subpacket_bytes <= 1024` (sequential/L1-friendly subpacket stride),
    // j-outer 1x-read xor_acc wins by 1.3-1.4x; otherwise (4 KiB/8 KiB power-of-2 subpacket
    // strides or tiny len < 64 strips) kXorBatchMax-way (16-way) batched dst_u-outer
    // xor_multi_region avoids 4 KiB/8 KiB set aliasing and cuts indirect call count!
    if (len >= 64u && subpacket_bytes <= 1024u) {
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (is_erased[j] != 0u) continue;
            const uint32_t shift = (row * j) % p;
            const uint8_t* sj = shards[j] + off;
            for (uint32_t u = 0u; u < alpha; ++u) {
                const uint32_t du = (u + shift >= p) ? (u + shift - p) : (u + shift);
                kt.xor_acc(dst_buf + static_cast<size_t>(du) * len,
                           sj + static_cast<size_t>(u) * subpacket_bytes,
                           len);
            }
        }
        return;
    }

    uint32_t shifts[kMaxNodes];
    uint32_t act_j[kMaxNodes];
    uint32_t act_cnt = 0u;
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (is_erased[j] != 0u) continue;
        act_j[act_cnt]  = j;
        shifts[act_cnt] = (row * j) % p;
        ++act_cnt;
    }
    const uint8_t* srcs[kXorBatchMax];
    for (uint32_t du = 0u; du < p; ++du) {
        uint8_t* dst = dst_buf + static_cast<size_t>(du) * len;
        bool acc = false;
        uint32_t bc = 0u;
        for (uint32_t ai = 0u; ai < act_cnt; ++ai) {
            const uint32_t sh = shifts[ai];
            const uint32_t u = (du >= sh) ? (du - sh) : (du + p - sh);
            if (u < alpha) {
                srcs[bc++] = shards[act_j[ai]] + static_cast<size_t>(u) * subpacket_bytes + off;
                if (bc == kXorBatchMax) {
                    kt.xor_multi_region(dst, srcs, bc, len, acc);
                    acc = true;
                    bc = 0u;
                }
            }
        }
        if (bc > 0u) {
            xor_streams_into(kt, dst, srcs, bc, len, acc);
        } else if (!acc) {
            memset(dst, 0, len);
        }
    }
}

// ============================================================================
// Primitive-Only Batched Forward & Inverse DFTs (255, 257 Split, 4369 Split)
// ============================================================================

void dft255_prim_fwd_packed(const lynx_internal::KernelTable& kt,
                            uint8_t*                          grid,
                            uint8_t*                          tmp,
                            uint8_t*                          spec_buf,
                            uint8_t* const*                   staged_spec,
                            uint32_t                          cnt,
                            uint32_t                          row0,
                            uint32_t                          B,
                            size_t                            len) noexcept {
    const size_t W = static_cast<size_t>(B) * len;
    const size_t block85 = 85u * W;
    const size_t block17 = 17u * W;

    const uint8_t* x0 = grid;
    const uint8_t* x1 = grid + block85;
    const uint8_t* x2 = grid + 2u * block85;
    uint8_t* g1_0  = tmp;
    uint8_t* g1_1  = tmp + block85;
    uint8_t* s_tmp = tmp + 2u * block85;

    kt.xor_diff(x1, x2, s_tmp, block85);
    kt.gf8_mul(g1_0, s_tmp, kF2Tbl.w3, block85);
    kt.xor_acc(g1_0, x0, block85);
    kt.xor_acc(g1_0, x2, block85);
    kt.xor_diff(g1_0, s_tmp, g1_1, block85);
    // Note: `grid` (255 * W) is now DEAD and safe to reuse as scratch for out16!

    for (uint32_t k1i = 0u; k1i < 2u; ++k1i) {
        const uint8_t* src_k1 = (k1i == 0u) ? g1_0 : g1_1;
        const uint8_t* in5[5] = {
            src_k1 + 0u * block17, src_k1 + 1u * block17, src_k1 + 2u * block17,
            src_k1 + 3u * block17, src_k1 + 4u * block17
        };
        uint8_t* out4[4] = {
            s_tmp + 0u * block17, s_tmp + 1u * block17,
            s_tmp + 2u * block17, s_tmp + 3u * block17
        };
        kt.gf8_mul_add_batch(kF2Tbl.f5_gf8_no0, 4u, 5u, in5, out4, block17, false);

        for (uint32_t k2i = 0u; k2i < 4u; ++k2i) {
            const uint8_t* row17 = s_tmp + static_cast<size_t>(k2i) * block17;
            const uint8_t* in17[17];
            for (uint32_t n3 = 0u; n3 < 17u; ++n3) {
                in17[n3] = row17 + static_cast<size_t>(n3) * W;
            }
            uint8_t* out16[16];
            const uint32_t base_p = (k1i * 4u + k2i) * 16u;
            if (staged_spec != nullptr) {
                for (uint32_t k3i = 0u; k3i < 16u; ++k3i) {
                    out16[k3i] = grid + static_cast<size_t>(k3i) * W;
                }
                kt.gf8_mul_add_batch(kF2Tbl.f17_gf8_no0, 16u, 17u, in17, out16, W, false);
                for (uint32_t k3i = 0u; k3i < 16u; ++k3i) {
                    const size_t pidx_off = static_cast<size_t>(base_p + k3i) * len;
                    const uint8_t* src = out16[k3i];
                    for (uint32_t b = 0u; b < B; ++b) {
                        memcpy(staged_spec[row0 + b] + pidx_off,
                               src + static_cast<size_t>(b) * len, len);
                    }
                }
            } else {
                for (uint32_t k3i = 0u; k3i < 16u; ++k3i) {
                    out16[k3i] = spec_buf + (static_cast<size_t>(base_p + k3i) * cnt + row0) * len;
                }
                kt.gf8_mul_add_batch(kF2Tbl.f17_gf8_no0, 16u, 17u, in17, out16, W, false);
            }
        }
    }
}

void dft255_prim_inv_and_store_packed(const lynx_internal::KernelTable& kt,
                                      const uint8_t*                    spec_buf,
                                      bool                              spec_in_staged,
                                      uint8_t*                          bufA,
                                      uint8_t*                          bufB,
                                      uint32_t                          cnt,
                                      uint32_t                          row0,
                                      uint32_t                          B,
                                      size_t                            subpacket_bytes,
                                      size_t                            off,
                                      size_t                            len,
                                      uint8_t* const*                   staged_outs) noexcept {
    const size_t W = static_cast<size_t>(B) * len;
    const size_t block17 = 17u * W;
    const size_t block85 = 85u * W;

    for (uint32_t n1i = 0u; n1i < 2u; ++n1i) {
        for (uint32_t n2i = 0u; n2i < 4u; ++n2i) {
            const uint32_t base_p = (n1i * 4u + n2i) * 16u;
            const uint8_t* in16[16];
            if (spec_in_staged) {
                for (uint32_t n3i = 0u; n3i < 16u; ++n3i) {
                    uint8_t* gdst = bufB + static_cast<size_t>(n3i) * W;
                    const size_t pidx_off = static_cast<size_t>(base_p + n3i) * len;
                    for (uint32_t b = 0u; b < B; ++b) {
                        memcpy(gdst + static_cast<size_t>(b) * len,
                               staged_outs[row0 + b] + pidx_off, len);
                    }
                    in16[n3i] = gdst;
                }
            } else {
                for (uint32_t n3i = 0u; n3i < 16u; ++n3i) {
                    in16[n3i] = spec_buf + (static_cast<size_t>(base_p + n3i) * cnt + row0) * len;
                }
            }
            uint8_t* dst17_base = bufA + static_cast<size_t>(n1i * 4u + n2i) * block17;
            uint8_t* out17[17];
            for (uint32_t k3 = 0u; k3 < 17u; ++k3) {
                out17[k3] = dst17_base + static_cast<size_t>(k3) * W;
            }
            kt.gf8_mul_add_batch(kF2Tbl.f17_gf8_in16, 17u, 16u, in16, out17, W, false);
        }
    }

    for (uint32_t n1i = 0u; n1i < 2u; ++n1i) {
        const uint8_t* src_n1 = bufA + static_cast<size_t>(n1i * 4u) * block17;
        const uint8_t* in4[4] = {
            src_n1 + 0u * block17, src_n1 + 1u * block17,
            src_n1 + 2u * block17, src_n1 + 3u * block17
        };
        uint8_t* dst_n1 = bufB + static_cast<size_t>(n1i) * block85;
        uint8_t* out5[5] = {
            dst_n1 + 0u * block17, dst_n1 + 1u * block17, dst_n1 + 2u * block17,
            dst_n1 + 3u * block17, dst_n1 + 4u * block17
        };
        kt.gf8_mul_add_batch(kF2Tbl.f5_gf8_in4, 5u, 4u, in4, out5, block17, false);
    }

    const uint8_t* x1 = bufB;
    const uint8_t* x2 = bufB + block85;
    uint8_t* y0 = bufA;
    uint8_t* y1 = bufA + block85;
    uint8_t* y2 = bufA + 2u * block85;
    kt.xor_diff(x1, x2, y0, block85);
    kt.gf8_mul(y1, y0, kF2Tbl.w3, block85);
    kt.xor_acc(y1, x2, block85);
    kt.xor_diff(y1, y0, y2, block85);

    const uint8_t* hi_ptrs[127];
    for (uint32_t d = 0u; d < 127u; ++d) {
        hi_ptrs[d] = bufA + static_cast<size_t>(kF2Tbl.rev_crt255_slot[128u + d]) * W;
    }
    const uint8_t* srcs[128];
    for (uint32_t u = 0u; u < 128u; ++u) {
        const uint64_t r_lo = kF2Tbl.r255_row_lo[u];
        const uint64_t r_hi = kF2Tbl.r255_row_hi[u];
        uint32_t s_cnt = 0u;
        srcs[s_cnt++] = bufA + static_cast<size_t>(kF2Tbl.rev_crt255_slot[u]) * W;
        for (uint32_t bit = 0u; bit < 64u; ++bit) {
            if (((r_lo >> bit) & uint64_t{1u}) != 0u) srcs[s_cnt++] = hi_ptrs[bit];
        }
        for (uint32_t bit = 0u; bit < 63u; ++bit) {
            if (((r_hi >> bit) & uint64_t{1u}) != 0u) srcs[s_cnt++] = hi_ptrs[64u + bit];
        }
        bool acc = false;
        for (uint32_t s0 = 0u; s0 < s_cnt; s0 += kXorBatchMax) {
            const uint32_t lim = (s_cnt - s0 < kXorBatchMax) ? (s_cnt - s0) : kXorBatchMax;
            xor_streams_into(kt, bufB, srcs + s0, lim, W, acc);
            acc = true;
        }
        for (uint32_t b = 0u; b < B; ++b) {
            memcpy(staged_outs[row0 + b] + static_cast<size_t>(u) * subpacket_bytes + off,
                   bufB + static_cast<size_t>(b) * len,
                   len);
        }
    }
}

// Forward primitive-only Split-(lo, hi) DFT-257 on B packed rows!
// Uses 1x-read j-outer multi-row accumulation when B >= 2 && !is_odd_tail,
// deinterleaves ONCE into `work`, runs Rader-NTT255 (SIMD) or 5,683-mul Karatsuba (SCALAR),
// and scatters row-paired `[lo(half) | hi(half)]` directly into `spec_buf`!
void dft257_split_fwd_batch(const F2Plan&                     plan,
                            const lynx_internal::KernelTable& kt,
                            const uint8_t* const*             shards,
                            const uint8_t*                    is_erased,
                            uint8_t*                          work,
                            uint8_t*                          spec_buf,
                            uint8_t* const*                   staged_spec,
                            uint32_t                          cnt,
                            uint32_t                          row0,
                            uint32_t                          B,
                            size_t                            subpacket_bytes,
                            size_t                            off,
                            size_t                            len,
                            bool                              is_odd_tail) noexcept {
    const size_t half = len >> 1u;
    const size_t Wh   = static_cast<size_t>(B) * half;
    const size_t blk256 = 256u * Wh;
    uint8_t* A_lo = work + 0u * blk256;
    uint8_t* A_hi = work + 1u * blk256;
    uint8_t* s_nat = work + 2u * blk256;
    alignas(64) uint8_t in0_lo[1024u] = {};
    alignas(64) uint8_t in0_hi[1024u] = {};

    if (B >= 2u && !is_odd_tail) {
        // work has >= 767 * B * len bytes; s_nat starts at 256 * B * len leaving 511 * B * len >= 257 * B * len!
        accumulate_rows_natural_multi_f2(plan, kt, shards, is_erased, row0, B,
                                         subpacket_bytes, off, len, s_nat);
        const size_t row_bytes = 257u * len;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint8_t* sb = s_nat + static_cast<size_t>(b) * row_bytes;
            deinterleave_u16_split(sb,
                                   in0_lo + static_cast<size_t>(b) * half,
                                   in0_hi + static_cast<size_t>(b) * half,
                                   half);
            for (uint32_t m = 0u; m < 256u; ++m) {
                const uint32_t u = kF2Tbl.g257_inv[m];
                deinterleave_u16_split(sb + static_cast<size_t>(u) * len,
                                       A_lo + static_cast<size_t>(m) * Wh + static_cast<size_t>(b) * half,
                                       A_hi + static_cast<size_t>(m) * Wh + static_cast<size_t>(b) * half,
                                       half);
            }
        }
    } else {
        for (uint32_t b = 0u; b < B; ++b) {
            accumulate_row_natural_f2(plan, kt, shards, is_erased, row0 + b,
                                      subpacket_bytes, off, len, is_odd_tail, s_nat);
            deinterleave_u16_split(s_nat,
                                   in0_lo + static_cast<size_t>(b) * half,
                                   in0_hi + static_cast<size_t>(b) * half,
                                   half);
            for (uint32_t m = 0u; m < 256u; ++m) {
                const uint32_t u = kF2Tbl.g257_inv[m];
                deinterleave_u16_split(s_nat + static_cast<size_t>(u) * len,
                                       A_lo + static_cast<size_t>(m) * Wh + static_cast<size_t>(b) * half,
                                       A_hi + static_cast<size_t>(m) * Wh + static_cast<size_t>(b) * half,
                                       half);
            }
        }
    }

    dft257_split_rader_core(kt, work, in0_lo, in0_hi, nullptr, nullptr, Wh);

    const uint8_t* C_lo = work + 0u * blk256;
    const uint8_t* C_hi = work + 2u * blk256;
    for (uint32_t k = 0u; k < 256u; ++k) {
        const uint32_t pidx = static_cast<uint32_t>(kF2Tbl.g257_pow[k]) - 1u;
        const uint8_t* ck_lo = C_lo + static_cast<size_t>(k) * Wh;
        const uint8_t* ck_hi = C_hi + static_cast<size_t>(k) * Wh;
        for (uint32_t b = 0u; b < B; ++b) {
            uint8_t* dst = (staged_spec != nullptr)
                               ? (staged_spec[row0 + b] + static_cast<size_t>(pidx) * len)
                               : (spec_buf + (static_cast<size_t>(pidx) * cnt + (row0 + b)) * len);
            memcpy(dst,        ck_lo + static_cast<size_t>(b) * half, half);
            memcpy(dst + half, ck_hi + static_cast<size_t>(b) * half, half);
        }
    }
}

// Inverse primitive-only Split-(lo, hi) DFT-257 + fused reversal + 1-XOR Phi_257 reduction + re-interleave!
void dft257_split_inv_and_store_batch(const lynx_internal::KernelTable& kt,
                                      const uint8_t*                    spec_buf,
                                      bool                              spec_in_staged,
                                      uint8_t*                          work,
                                      uint32_t                          cnt,
                                      uint32_t                          row0,
                                      uint32_t                          B,
                                      size_t                            subpacket_bytes,
                                      size_t                            off,
                                      size_t                            len,
                                      bool                              is_odd_tail,
                                      uint8_t* const*                   staged_outs) noexcept {
    const size_t half = len >> 1u;
    const size_t Wh   = static_cast<size_t>(B) * half;
    const size_t blk256 = 256u * Wh;
    uint8_t* A_lo = work + 0u * blk256;
    uint8_t* A_hi = work + 1u * blk256;

    for (uint32_t m = 0u; m < 256u; ++m) {
        const uint32_t pidx = static_cast<uint32_t>(kF2Tbl.g257_inv[m]) - 1u;
        uint8_t* am_lo = A_lo + static_cast<size_t>(m) * Wh;
        uint8_t* am_hi = A_hi + static_cast<size_t>(m) * Wh;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint8_t* src = spec_in_staged
                                     ? (staged_outs[row0 + b] + static_cast<size_t>(pidx) * len)
                                     : (spec_buf + (static_cast<size_t>(pidx) * cnt + (row0 + b)) * len);
            memcpy(am_lo + static_cast<size_t>(b) * half, src,        half);
            memcpy(am_hi + static_cast<size_t>(b) * half, src + half, half);
        }
    }

    alignas(64) uint8_t out0_lo[1024u];
    alignas(64) uint8_t out0_hi[1024u];
    alignas(64) uint8_t tmp_lo[1024u];
    alignas(64) uint8_t tmp_hi[1024u];
    alignas(64) uint8_t inter_buf[512u];

    dft257_split_rader_core(kt, work, nullptr, nullptr, out0_lo, out0_hi, Wh);

    const uint8_t* C_lo = work + 0u * blk256;
    const uint8_t* C_hi = work + 2u * blk256;
    // rev[256] = out[1] = C[0]!
    kt.xor_acc(out0_lo, C_lo, Wh);
    kt.xor_acc(out0_hi, C_hi, Wh);
    for (uint32_t b = 0u; b < B; ++b) {
        if (is_odd_tail) {
            staged_outs[row0 + b][off] = out0_lo[b];
        } else {
            interleave_u16_split(out0_lo + static_cast<size_t>(b) * half,
                                 out0_hi + static_cast<size_t>(b) * half,
                                 staged_outs[row0 + b] + off,
                                 half);
        }
    }
    for (uint32_t u = 1u; u < 256u; ++u) {
        const uint32_t k = kF2Tbl.g257_log[257u - u];
        kt.xor_diff(C_lo + static_cast<size_t>(k) * Wh, C_lo, tmp_lo, Wh);
        kt.xor_diff(C_hi + static_cast<size_t>(k) * Wh, C_hi, tmp_hi, Wh);
        for (uint32_t b = 0u; b < B; ++b) {
            if (is_odd_tail) {
                staged_outs[row0 + b][static_cast<size_t>(u) * subpacket_bytes + off] = tmp_lo[b];
            } else {
                interleave_u16_split(tmp_lo + static_cast<size_t>(b) * half,
                                     tmp_hi + static_cast<size_t>(b) * half,
                                     inter_buf, half);
                memcpy(staged_outs[row0 + b] + static_cast<size_t>(u) * subpacket_bytes + off,
                       inter_buf, len);
            }
        }
    }
}

// Accumulate B rows (`row0 .. row0 + B - 1`) for p=4369 in ONE 1x-read j-outer pass directly
// into `staged_outs[row0 + b]` (`u in [0..4095]`) and `ovf_buf + b * 273 * subpacket_bytes`
// (`u in [4096..4368]`) when `len == subpacket_bytes && !is_odd_tail`!
void accumulate_rows_4369_staged_batch(const F2Plan&                     plan,
                                       const lynx_internal::KernelTable& kt,
                                       const uint8_t* const*             shards,
                                       const uint8_t*                    is_erased,
                                       uint32_t                          row0,
                                       uint32_t                          B,
                                       size_t                            subpacket_bytes,
                                       uint8_t* const*                   staged_outs,
                                       uint8_t*                          ovf_buf) noexcept {
    const size_t shard_bytes = static_cast<size_t>(4096u) * subpacket_bytes;
    const size_t ovf_row_bytes = static_cast<size_t>(273u) * subpacket_bytes;

    if (kt.isa != LYNX_ISA_SCALAR) {
        uint32_t act_j[kMaxNodes];
        uint32_t act_cnt = 0u;
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (is_erased[j] != 0u) continue;
            act_j[act_cnt++] = j;
        }
        if (act_cnt == 0u) {
            for (uint32_t b = 0u; b < B; ++b) memset(staged_outs[row0 + b], 0, shard_bytes);
            memset(ovf_buf, 0, static_cast<size_t>(B) * ovf_row_bytes);
            return;
        }
        uint32_t sh[8];
        uint32_t bp[19];
        const uint8_t* srcs[8];
        for (uint32_t ai = 0u; ai < act_cnt; ai += 8u) {
            const uint32_t lim = (act_cnt - ai < 8u) ? (act_cnt - ai) : 8u;
            const bool init_done = (ai > 0u);
            for (uint32_t b = 0u; b < B; ++b) {
                const uint32_t row = row0 + b;
                uint8_t* main_dst = staged_outs[row];
                uint8_t* ovf_dst  = ovf_buf + static_cast<size_t>(b) * ovf_row_bytes;
                uint32_t nb = 0u;
                bp[nb++] = 0u;
                bp[nb++] = 4096u;
                bp[nb++] = 4369u;
                for (uint32_t bi = 0u; bi < lim; ++bi) {
                    const uint32_t s = (row * act_j[ai + bi]) % 4369u;
                    sh[bi] = s;
                    bp[nb++] = s;
                    uint32_t e = s + 4096u;
                    if (e >= 4369u) e -= 4369u;
                    bp[nb++] = e;
                }
                for (uint32_t i = 1u; i < nb; ++i) {
                    const uint32_t v = bp[i];
                    uint32_t k = i;
                    while (k > 0u && bp[k - 1u] > v) { bp[k] = bp[k - 1u]; --k; }
                    bp[k] = v;
                }
                for (uint32_t i = 0u; i + 1u < nb; ++i) {
                    const uint32_t a = bp[i];
                    const uint32_t c = bp[i + 1u];
                    if (a == c) continue;
                    uint32_t sc = 0u;
                    for (uint32_t bi = 0u; bi < lim; ++bi) {
                        const uint32_t u = (a >= sh[bi]) ? (a - sh[bi]) : (a + 4369u - sh[bi]);
                        if (u < 4096u) {
                            srcs[sc++] = shards[act_j[ai + bi]] + static_cast<size_t>(u) * subpacket_bytes;
                        }
                    }
                    uint8_t* dst = (a < 4096u)
                                       ? (main_dst + static_cast<size_t>(a) * subpacket_bytes)
                                       : (ovf_dst + static_cast<size_t>(a - 4096u) * subpacket_bytes);
                    const size_t len = static_cast<size_t>(c - a) * subpacket_bytes;
                    if (sc == 0u) {
                        if (!init_done) memset(dst, 0, len);
                    } else if (sc == 1u) {
                        if (init_done) kt.xor_acc(dst, srcs[0], len);
                        else           memcpy(dst, srcs[0], len);
                    } else {
                        kt.xor_multi_region(dst, srcs, sc, len, init_done);
                    }
                }
            }
        }
        return;
    }

    for (uint32_t b = 0u; b < B; ++b) {
        memset(staged_outs[row0 + b], 0, shard_bytes);
    }
    memset(ovf_buf, 0, static_cast<size_t>(B) * ovf_row_bytes);

    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (is_erased[j] != 0u) continue;
        const uint8_t* sj = shards[j];
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t sh = ((row0 + b) * j) % 4369u;
            uint8_t* main_dst = staged_outs[row0 + b];
            uint8_t* ovf_dst  = ovf_buf + static_cast<size_t>(b) * ovf_row_bytes;
            if (sh < 4096u) {
                const uint32_t len_a = 4096u - sh;
                kt.xor_acc(main_dst + static_cast<size_t>(sh) * subpacket_bytes,
                           sj, static_cast<size_t>(len_a) * subpacket_bytes);
                const uint32_t rem = 4096u - len_a;
                if (rem > 0u) {
                    const uint32_t len_b = (rem < 273u) ? rem : 273u;
                    kt.xor_acc(ovf_dst,
                               sj + static_cast<size_t>(len_a) * subpacket_bytes,
                               static_cast<size_t>(len_b) * subpacket_bytes);
                    const uint32_t len_c = rem - len_b;
                    if (len_c > 0u) {
                        kt.xor_acc(main_dst,
                                   sj + static_cast<size_t>(len_a + len_b) * subpacket_bytes,
                                   static_cast<size_t>(len_c) * subpacket_bytes);
                    }
                }
            } else {
                const uint32_t len_a = 4369u - sh;
                kt.xor_acc(ovf_dst + static_cast<size_t>(sh - 4096u) * subpacket_bytes,
                           sj, static_cast<size_t>(len_a) * subpacket_bytes);
                const uint32_t len_b = 4096u - len_a;
                kt.xor_acc(main_dst,
                           sj + static_cast<size_t>(len_a) * subpacket_bytes,
                           static_cast<size_t>(len_b) * subpacket_bytes);
            }
        }
    }
}

// Forward primitive-only Split-(lo, hi) Good-Thomas DFT-4369 on row `row`!
// `grid` holds 4369 * len bytes = grid_lo[4369*half] + grid_hi[4369*half].
// `aux` holds max(4369, xform_strips * G) * len bytes (and >= 49*16*half).
void dft4369_split_fwd_row(const F2Plan&                     plan,
                           const lynx_internal::KernelTable& kt,
                           const uint8_t* const*             shards,
                           const uint8_t*                    is_erased,
                           const uint8_t*                    pre_main,
                           const uint8_t*                    pre_ovf,
                           uint8_t*                          grid,
                           uint8_t*                          aux,
                           uint8_t*                          spec_buf,
                           uint32_t                          cnt,
                           uint32_t                          row,
                           uint32_t                          G,
                           size_t                            subpacket_bytes,
                           size_t                            off,
                           size_t                            len,
                           bool                              is_odd_tail) noexcept {
    const size_t half = len >> 1u;
    uint8_t* grid_lo = grid;
    uint8_t* grid_hi = grid + 4369u * half;

    // 1. Deinterleave spatial syndrome into CRT grid (using pre-accumulated 1x-read batch if available!).
    if (pre_main != nullptr && pre_ovf != nullptr) {
        for (uint32_t u = 0u; u < 4096u; ++u) {
            const size_t slot = static_cast<size_t>(kF2Tbl.crt4369_slot[u]) * half;
            deinterleave_u16_split(pre_main + static_cast<size_t>(u) * len,
                                   grid_lo + slot, grid_hi + slot, half);
        }
        for (uint32_t u = 4096u; u < 4369u; ++u) {
            const size_t slot = static_cast<size_t>(kF2Tbl.crt4369_slot[u]) * half;
            deinterleave_u16_split(pre_ovf + static_cast<size_t>(u - 4096u) * len,
                                   grid_lo + slot, grid_hi + slot, half);
        }
    } else {
        accumulate_row_natural_f2(plan, kt, shards, is_erased, row,
                                  subpacket_bytes, off, len, is_odd_tail, aux);
        for (uint32_t u = 0u; u < 4369u; ++u) {
            const size_t slot = static_cast<size_t>(kF2Tbl.crt4369_slot[u]) * half;
            deinterleave_u16_split(aux + static_cast<size_t>(u) * len,
                                   grid_lo + slot, grid_hi + slot, half);
        }
    }

    // 2. 257 column 17-point DFTs (16 x 17, skipping k1=0!) in 16-col tiles via 3-way GF(2^8)!
    const size_t row257_h = 257u * half;
    for (uint32_t n2_0 = 0u; n2_0 < 257u; n2_0 += 16u) {
        const uint32_t tcols = (257u - n2_0 < 16u) ? (257u - n2_0) : 16u;
        const size_t th = static_cast<size_t>(tcols) * half;
        uint8_t* tmp01 = aux;                         // 17 * th
        uint8_t* out_lo_b = tmp01 + 17u * th;         // 16 * th
        uint8_t* out_hi_b = out_lo_b + 16u * th;      // 16 * th

        const uint8_t* in_lo[17];
        const uint8_t* in_hi[17];
        const uint8_t* in_01[17];
        for (uint32_t n1 = 0u; n1 < 17u; ++n1) {
            const size_t pos = static_cast<size_t>(n1) * row257_h + static_cast<size_t>(n2_0) * half;
            in_lo[n1] = grid_lo + pos;
            in_hi[n1] = grid_hi + pos;
            uint8_t* s = tmp01 + static_cast<size_t>(n1) * th;
            kt.xor_diff(in_lo[n1], in_hi[n1], s, th);
            in_01[n1] = s;
        }
        uint8_t* out_lo[16];
        uint8_t* out_hi[16];
        for (uint32_t k1i = 0u; k1i < 16u; ++k1i) {
            out_lo[k1i] = out_lo_b + static_cast<size_t>(k1i) * th;
            out_hi[k1i] = out_hi_b + static_cast<size_t>(k1i) * th;
        }
        kt.gf8_mul_add_batch(kF2Tbl.f17_16_no0_m0,  16u, 17u, in_lo, out_hi, th, false);
        kt.gf8_mul_add_batch(kF2Tbl.f17_16_no0_m1b, 16u, 17u, in_hi, out_lo, th, false);
        kt.xor_acc(out_lo_b, out_hi_b, 16u * th);
        kt.gf8_mul_add_batch(kF2Tbl.f17_16_no0_m01, 16u, 17u, in_01, out_hi, th, true);

        for (uint32_t k1i = 0u; k1i < 16u; ++k1i) {
            const size_t pos = static_cast<size_t>(k1i + 1u) * row257_h + static_cast<size_t>(n2_0) * half;
            memcpy(grid_lo + pos, out_lo[k1i], th);
            memcpy(grid_hi + pos, out_hi[k1i], th);
        }
    }

    // 3. 16 row 257-point DFTs (k1 = 1..16) in batches of G rows!
    alignas(64) uint8_t in0_lo[1024u];
    alignas(64) uint8_t in0_hi[1024u];
    for (uint32_t k1_0 = 0u; k1_0 < 16u; k1_0 += G) {
        const uint32_t cur_g = (16u - k1_0 < G) ? (16u - k1_0) : G;
        const size_t Wgh = static_cast<size_t>(cur_g) * half;
        const size_t blk256 = 256u * Wgh;
        uint8_t* A_lo = aux + 0u * blk256;
        uint8_t* A_hi = aux + 1u * blk256;

        for (uint32_t g = 0u; g < cur_g; ++g) {
            const uint8_t* r_lo = grid_lo + static_cast<size_t>(k1_0 + 1u + g) * row257_h;
            const uint8_t* r_hi = grid_hi + static_cast<size_t>(k1_0 + 1u + g) * row257_h;
            memcpy(in0_lo + static_cast<size_t>(g) * half, r_lo, half);
            memcpy(in0_hi + static_cast<size_t>(g) * half, r_hi, half);
            for (uint32_t m = 0u; m < 256u; ++m) {
                const uint32_t u = kF2Tbl.g257_inv[m];
                memcpy(A_lo + static_cast<size_t>(m) * Wgh + static_cast<size_t>(g) * half,
                       r_lo + static_cast<size_t>(u) * half, half);
                memcpy(A_hi + static_cast<size_t>(m) * Wgh + static_cast<size_t>(g) * half,
                       r_hi + static_cast<size_t>(u) * half, half);
            }
        }
        dft257_split_rader_core(kt, aux, in0_lo, in0_hi, nullptr, nullptr, Wgh);

        const uint8_t* C_lo = aux + 0u * blk256;
        const uint8_t* C_hi = aux + 2u * blk256;
        for (uint32_t k = 0u; k < 256u; ++k) {
            const uint32_t k2_m1 = static_cast<uint32_t>(kF2Tbl.canon257_to_k2[k]) - 1u;
            const uint8_t* ck_lo = C_lo + static_cast<size_t>(k) * Wgh;
            const uint8_t* ck_hi = C_hi + static_cast<size_t>(k) * Wgh;
            for (uint32_t g = 0u; g < cur_g; ++g) {
                const uint32_t pidx = (k1_0 + g) * 256u + k2_m1;
                uint8_t* dst = spec_buf + (static_cast<size_t>(pidx) * cnt + row) * len;
                memcpy(dst,        ck_lo + static_cast<size_t>(g) * half, half);
                memcpy(dst + half, ck_hi + static_cast<size_t>(g) * half, half);
            }
        }
    }
}

// Inverse primitive-only Split-(lo, hi) Good-Thomas DFT-4369 + CRT spanning-tree Phi_4369 reduction!
void dft4369_split_inv_and_store_row(const lynx_internal::KernelTable& kt,
                                     const uint8_t*                    spec_buf,
                                     uint8_t*                          grid,
                                     uint8_t*                          aux,
                                     uint32_t                          cnt,
                                     uint32_t                          row,
                                     uint32_t                          G,
                                     size_t                            subpacket_bytes,
                                     size_t                            off,
                                     size_t                            len,
                                     bool                              is_odd_tail,
                                     uint8_t*                          staged_out) noexcept {
    const size_t half = len >> 1u;
    const size_t row257_h = 257u * half;
    uint8_t* grid_lo = grid;
    uint8_t* grid_hi = grid + 4369u * half;

    // 1. 16 row 257-point DFTs (n1 = 1..16, in[0] == 0!) into grid[1..16].
    alignas(64) uint8_t out0_lo[1024u];
    alignas(64) uint8_t out0_hi[1024u];
    for (uint32_t n1_0 = 0u; n1_0 < 16u; n1_0 += G) {
        const uint32_t cur_g = (16u - n1_0 < G) ? (16u - n1_0) : G;
        const size_t Wgh = static_cast<size_t>(cur_g) * half;
        const size_t blk256 = 256u * Wgh;
        uint8_t* A_lo = aux + 0u * blk256;
        uint8_t* A_hi = aux + 1u * blk256;

        for (uint32_t g = 0u; g < cur_g; ++g) {
            const uint32_t row_base = (n1_0 + g) * 256u;
            for (uint32_t m = 0u; m < 256u; ++m) {
                const uint32_t pidx = row_base + (static_cast<uint32_t>(kF2Tbl.g257_inv[m]) - 1u);
                const uint8_t* src = spec_buf + (static_cast<size_t>(pidx) * cnt + row) * len;
                memcpy(A_lo + static_cast<size_t>(m) * Wgh + static_cast<size_t>(g) * half, src,        half);
                memcpy(A_hi + static_cast<size_t>(m) * Wgh + static_cast<size_t>(g) * half, src + half, half);
            }
        }
        dft257_split_rader_core(kt, aux, nullptr, nullptr, out0_lo, out0_hi, Wgh);

        const uint8_t* C_lo = aux + 0u * blk256;
        const uint8_t* C_hi = aux + 2u * blk256;
        for (uint32_t g = 0u; g < cur_g; ++g) {
            const size_t rpos = static_cast<size_t>(n1_0 + 1u + g) * row257_h;
            memcpy(grid_lo + rpos, out0_lo + static_cast<size_t>(g) * half, half);
            memcpy(grid_hi + rpos, out0_hi + static_cast<size_t>(g) * half, half);
        }
        for (uint32_t k = 0u; k < 256u; ++k) {
            const uint32_t k2 = kF2Tbl.canon257_to_k2[k];
            const uint8_t* ck_lo = C_lo + static_cast<size_t>(k) * Wgh;
            const uint8_t* ck_hi = C_hi + static_cast<size_t>(k) * Wgh;
            for (uint32_t g = 0u; g < cur_g; ++g) {
                const size_t pos = static_cast<size_t>(n1_0 + 1u + g) * row257_h +
                                   static_cast<size_t>(k2) * half;
                memcpy(grid_lo + pos, ck_lo + static_cast<size_t>(g) * half, half);
                memcpy(grid_hi + pos, ck_hi + static_cast<size_t>(g) * half, half);
            }
        }
    }

    // 2. 257 column 17-point DFTs (17 x 16, n1=0 is zero!) via 3-way GF(2^8) in 16-col tiles.
    for (uint32_t k2_0 = 0u; k2_0 < 257u; k2_0 += 16u) {
        const uint32_t tcols = (257u - k2_0 < 16u) ? (257u - k2_0) : 16u;
        const size_t th = static_cast<size_t>(tcols) * half;
        uint8_t* tmp01    = aux;
        uint8_t* out_lo_b = tmp01 + 16u * th;
        uint8_t* out_hi_b = out_lo_b + 17u * th;

        const uint8_t* in_lo[16];
        const uint8_t* in_hi[16];
        const uint8_t* in_01[16];
        for (uint32_t n1i = 0u; n1i < 16u; ++n1i) {
            const size_t pos = static_cast<size_t>(n1i + 1u) * row257_h + static_cast<size_t>(k2_0) * half;
            in_lo[n1i] = grid_lo + pos;
            in_hi[n1i] = grid_hi + pos;
            uint8_t* s = tmp01 + static_cast<size_t>(n1i) * th;
            kt.xor_diff(in_lo[n1i], in_hi[n1i], s, th);
            in_01[n1i] = s;
        }
        uint8_t* out_lo[17];
        uint8_t* out_hi[17];
        for (uint32_t k1 = 0u; k1 < 17u; ++k1) {
            out_lo[k1] = out_lo_b + static_cast<size_t>(k1) * th;
            out_hi[k1] = out_hi_b + static_cast<size_t>(k1) * th;
        }
        kt.gf8_mul_add_batch(kF2Tbl.f17_16_in16_m0,  17u, 16u, in_lo, out_hi, th, false);
        kt.gf8_mul_add_batch(kF2Tbl.f17_16_in16_m1b, 17u, 16u, in_hi, out_lo, th, false);
        kt.xor_acc(out_lo_b, out_hi_b, 17u * th);
        kt.gf8_mul_add_batch(kF2Tbl.f17_16_in16_m01, 17u, 16u, in_01, out_hi, th, true);

        for (uint32_t k1 = 0u; k1 < 17u; ++k1) {
            const size_t pos = static_cast<size_t>(k1) * row257_h + static_cast<size_t>(k2_0) * half;
            memcpy(grid_lo + pos, out_lo[k1], th);
            memcpy(grid_hi + pos, out_hi[k1], th);
        }
    }

    // 3. 273-edge CRT spanning-tree Phi_4369 reduction on split (lo, hi) + inline XOR & interleave!
    uint8_t* val_lo = aux;
    uint8_t* val_hi = val_lo + 274u * half;
    memset(val_lo, 0, half);
    memset(val_hi, 0, half);
    for (uint32_t e = 0u; e < 273u; ++e) {
        const uint32_t par = kF2Tbl.crt4369_edge_par[e];
        const uint32_t ch  = kF2Tbl.crt4369_edge_ch[e];
        const uint32_t u   = kF2Tbl.crt4369_edge_u[e];
        const size_t slot  = static_cast<size_t>(kF2Tbl.rev_crt4369_slot[u]) * half;
        const uint8_t* pu_lo = grid_lo + slot;
        const uint8_t* pu_hi = grid_hi + slot;
        if (par == 0u) {
            memcpy(val_lo + static_cast<size_t>(ch) * half, pu_lo, half);
            memcpy(val_hi + static_cast<size_t>(ch) * half, pu_hi, half);
        } else {
            xor_diff_small(val_lo + static_cast<size_t>(par) * half, pu_lo,
                           val_lo + static_cast<size_t>(ch) * half, half);
            xor_diff_small(val_hi + static_cast<size_t>(par) * half, pu_hi,
                           val_hi + static_cast<size_t>(ch) * half, half);
        }
    }

    alignas(64) uint8_t t_lo[256u];
    alignas(64) uint8_t t_hi[256u];
    uint32_t r17 = 0u;
    uint32_t r257 = 0u;
    for (uint32_t u = 0u; u < 4096u; ++u) {
        const size_t slot = static_cast<size_t>(kF2Tbl.rev_crt4369_slot[u]) * half;
        const uint8_t* glo = grid_lo + slot;
        const uint8_t* ghi = grid_hi + slot;
        const uint8_t* v257_lo = val_lo + static_cast<size_t>(17u + r257) * half;
        const uint8_t* v257_hi = val_hi + static_cast<size_t>(17u + r257) * half;
        if (r17 == 0u) {
            xor_diff_small(glo, v257_lo, t_lo, half);
            if (!is_odd_tail) {
                xor_diff_small(ghi, v257_hi, t_hi, half);
            }
        } else {
            const uint8_t* v17_lo = val_lo + static_cast<size_t>(r17) * half;
            xor_diff_small(glo, v17_lo, t_lo, half);
            xor_acc_small(t_lo, v257_lo, half);
            if (!is_odd_tail) {
                const uint8_t* v17_hi = val_hi + static_cast<size_t>(r17) * half;
                xor_diff_small(ghi, v17_hi, t_hi, half);
                xor_acc_small(t_hi, v257_hi, half);
            }
        }
        uint8_t* dst = staged_out + static_cast<size_t>(u) * subpacket_bytes + off;
        if (is_odd_tail) {
            dst[0] = t_lo[0];
        } else {
            interleave_u16_split(t_lo, t_hi, dst, half);
        }
        if (++r17 == 17u) r17 = 0u;
        if (++r257 == 257u) r257 = 0u;
    }
}

// ============================================================================
// O(e^2) Vandermonde Orbit Inverses & Hoisted Frobenius Expansion
// ============================================================================

bool gf8_vander_inv_f2(const uint8_t* x, uint32_t e, uint8_t* inv) noexcept {
    uint8_t poly[kMaxParity + 1u];
    uint8_t q[kMaxParity];
    poly[0] = 1u;
    for (uint32_t m = 0u; m < e; ++m) {
        poly[m + 1u] = 1u;
        const uint8_t xm = x[m];
        for (uint32_t k = m; k > 0u; --k) {
            poly[k] = static_cast<uint8_t>(poly[k - 1u] ^ gf8_mul(xm, poly[k]));
        }
        poly[0] = gf8_mul(xm, poly[0]);
    }
    for (uint32_t c = 0u; c < e; ++c) {
        const uint8_t xc = x[c];
        q[e - 1u] = 1u;
        uint8_t denom = 1u;
        for (uint32_t k = e - 1u; k > 0u; --k) {
            q[k - 1u] = static_cast<uint8_t>(poly[k] ^ gf8_mul(xc, q[k]));
            denom = static_cast<uint8_t>(gf8_mul(denom, xc) ^ q[k - 1u]);
        }
        if (denom == 0u) {
            return false;
        }
        const uint8_t inv_d = gf8_inv(denom);
        uint8_t* row = inv + static_cast<size_t>(c) * e;
        for (uint32_t r = 0u; r < e; ++r) {
            row[r] = gf8_mul(q[r], inv_d);
        }
    }
    return true;
}

bool gf16_vander_inv_f2(const uint16_t* x, uint32_t e, uint16_t* inv) noexcept {
    uint16_t poly[kMaxParity + 1u];
    uint16_t q[kMaxParity];
    poly[0] = 1u;
    for (uint32_t m = 0u; m < e; ++m) {
        poly[m + 1u] = 1u;
        const uint16_t xm = x[m];
        for (uint32_t k = m; k > 0u; --k) {
            poly[k] = static_cast<uint16_t>(poly[k - 1u] ^ gf16_mul(xm, poly[k]));
        }
        poly[0] = gf16_mul(xm, poly[0]);
    }
    for (uint32_t c = 0u; c < e; ++c) {
        const uint16_t xc = x[c];
        q[e - 1u] = 1u;
        uint16_t denom = 1u;
        for (uint32_t k = e - 1u; k > 0u; --k) {
            q[k - 1u] = static_cast<uint16_t>(poly[k] ^ gf16_mul(xc, q[k]));
            denom = static_cast<uint16_t>(gf16_mul(denom, xc) ^ q[k - 1u]);
        }
        if (denom == 0u) {
            return false;
        }
        const uint16_t inv_d = gf16_inv(denom);
        uint16_t* row = inv + static_cast<size_t>(c) * e;
        for (uint32_t r = 0u; r < e; ++r) {
            row[r] = gf16_mul(q[r], inv_d);
        }
    }
    return true;
}

bool build_orbit_inverses8_simd(const F2Plan&   plan,
                                const uint32_t* pos,
                                uint32_t        cnt,
                                uint8_t*        inv_orbits,
                                uint8_t*        /*mat_work*/) noexcept {
    const size_t mat_stride = static_cast<size_t>(cnt) * cnt;
    bool is_contig = true;
    for (uint32_t c = 1u; c < cnt; ++c) {
        if (pos[c] != pos[0] + c) {
            is_contig = false;
            break;
        }
    }
    for (uint32_t o = 0u; o < plan.num_orbits; ++o) {
        const uint32_t k0 = plan.orbit_reps[o];
        uint8_t xs[kMaxParity];
        if (is_contig && cnt > 0u) {
            const uint8_t wk0 = gf8_pow(static_cast<uint8_t>(plan.omega), k0 % 255u);
            xs[0] = gf8_pow(static_cast<uint8_t>(plan.omega), (k0 * pos[0]) % 255u);
            for (uint32_t c = 1u; c < cnt; ++c) {
                xs[c] = gf8_mul(xs[c - 1u], wk0);
            }
        } else {
            for (uint32_t c = 0u; c < cnt; ++c) {
                xs[c] = gf8_pow(static_cast<uint8_t>(plan.omega), (k0 * pos[c]) % 255u);
            }
        }
        if (!gf8_vander_inv_f2(xs, cnt, inv_orbits + static_cast<size_t>(o) * mat_stride)) {
            return false;
        }
    }
    return true;
}

bool build_orbit_inverses16_simd(const F2Plan&   plan,
                                 const uint32_t* pos,
                                 uint32_t        cnt,
                                 uint16_t*       inv_orbits,
                                 uint16_t*       /*mat_work*/) noexcept {
    const size_t mat_stride = static_cast<size_t>(cnt) * cnt;
    bool is_contig = true;
    for (uint32_t c = 1u; c < cnt; ++c) {
        if (pos[c] != pos[0] + c) {
            is_contig = false;
            break;
        }
    }
    for (uint32_t o = 0u; o < plan.num_orbits; ++o) {
        const uint32_t k0 = plan.orbit_reps[o];
        uint16_t xs[kMaxParity];
        if (is_contig && cnt > 0u) {
            const uint16_t wk0 = gf16_pow(plan.omega, k0 % plan.p);
            xs[0] = gf16_pow(plan.omega, (k0 * pos[0]) % plan.p);
            for (uint32_t c = 1u; c < cnt; ++c) {
                xs[c] = gf16_mul(xs[c - 1u], wk0);
            }
        } else {
            for (uint32_t c = 0u; c < cnt; ++c) {
                xs[c] = gf16_pow(plan.omega, (k0 * pos[c]) % plan.p);
            }
        }
        if (!gf16_vander_inv_f2(xs, cnt, inv_orbits + static_cast<size_t>(o) * mat_stride)) {
            return false;
        }
    }
    return true;
}

void expand_orbit_inverses8(const F2Plan&  plan,
                            uint32_t       cnt,
                            const uint8_t* inv_orbits,
                            uint8_t*       inv_all) noexcept {
    const size_t mat_stride = static_cast<size_t>(cnt) * cnt;
    for (uint32_t o = 0u; o < plan.num_orbits; ++o) {
        uint32_t k_bin = plan.orbit_reps[o];
        const uint8_t* prev = inv_orbits + static_cast<size_t>(o) * mat_stride;
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t pidx = kF2Tbl.prim255_of_bin[k_bin];
            uint8_t* dst = inv_all + static_cast<size_t>(pidx) * mat_stride;
            if (s == 0u) {
                memcpy(dst, prev, mat_stride);
            } else {
                for (size_t e = 0u; e < mat_stride; ++e) {
                    dst[e] = kF2Tbl.sq8[prev[e]];
                }
            }
            prev = dst;
            k_bin = (k_bin * 2u) % 255u;
        }
    }
}

void expand_orbit_inverses16(const F2Plan&   plan,
                             uint32_t        cnt,
                             const uint16_t* inv_orbits,
                             uint16_t*       inv_all) noexcept {
    const size_t mat_stride = static_cast<size_t>(cnt) * cnt;
    const uint32_t p = plan.p;
    for (uint32_t o = 0u; o < plan.num_orbits; ++o) {
        uint32_t k_bin = plan.orbit_reps[o];
        const uint16_t* prev = inv_orbits + static_cast<size_t>(o) * mat_stride;
        for (uint32_t s = 0u; s < 16u; ++s) {
            const uint32_t pidx = (p == 257u)
                ? (k_bin - 1u)
                : (((k_bin % 17u) - 1u) * 256u + ((k_bin % 257u) - 1u));
            uint16_t* dst = inv_all + static_cast<size_t>(pidx) * mat_stride;
            if (s == 0u) {
                memcpy(dst, prev, mat_stride * sizeof(uint16_t));
            } else {
                for (size_t e = 0u; e < mat_stride; ++e) {
                    dst[e] = gf16_sq_fast(prev[e]);
                }
            }
            prev = dst;
            k_bin = (k_bin * 2u) % p;
        }
    }
}

// ============================================================================
// Dynamic Strip & Packing Planner (Strictly inside frozen +0 B ws!)
// ============================================================================

struct F2SolveLayout {
    bool     use_inv_all;
    bool     spec_in_staged;
    uint32_t B;
    uint32_t G;
    size_t   chunk;
    void*    mat_buf;
    void*    cur_inv;
    uint8_t* spec_buf;
    uint8_t* work_buf;
    size_t   work_bytes;
};

bool plan_f2_solve_layout(const F2Plan&  plan,
                          uint32_t       cnt,
                          size_t         subpacket_bytes,
                          bool           is_scalar,
                          bool           allow_spec_in_staged,
                          void*          ws,
                          size_t         ws_bytes,
                          F2SolveLayout* out) noexcept {
    const size_t elem_sz = (plan.field_bits == 8u) ? sizeof(uint8_t) : sizeof(uint16_t);
    const size_t c2 = static_cast<size_t>(cnt) * static_cast<size_t>(cnt);
    const size_t inv_orb_bytes = align64(static_cast<size_t>(plan.num_orbits) * c2 * elem_sz);
    const size_t inv_all_bytes = align64(static_cast<size_t>(plan.alpha) * c2 * elem_sz);
    const size_t cur_bytes     = align64(c2 * elem_sz);
    const size_t work_inv_tmp  = align64(2u * c2 * elem_sz);

    // For p=257 at cnt=16, skipping inv_all (128 KiB) unlocks wider B & chunk!
    const bool want_inv_all = (inv_all_bytes + 256u <= ws_bytes / 5u) ||
                              (plan.p == 255u && inv_all_bytes + 256u <= ws_bytes / 3u);
    const size_t build_tmp_end = (want_inv_all ? inv_all_bytes : 0u) + inv_orb_bytes + work_inv_tmp;
    const bool final_use_inv_all = want_inv_all && (build_tmp_end <= ws_bytes);
    const size_t mat_area = final_use_inv_all ? inv_all_bytes : (inv_orb_bytes + cur_bytes);
    if (inv_orb_bytes + work_inv_tmp > ws_bytes || mat_area + 128u >= ws_bytes) {
        return false;
    }
    const size_t ws_rem = ws_bytes - mat_area;

    uint32_t best_B = 1u;
    uint32_t best_G = 1u;
    size_t   best_chunk = 0u;
    bool     use_spec_in_staged = false;
    const size_t cap_sub = (plan.field_bits == 16u)
                               ? ((subpacket_bytes + 1u) & ~size_t{1u})
                               : subpacket_bytes;
    const size_t max_chunk = (cap_sub < 256u) ? ((cap_sub >= 2u) ? cap_sub : 2u) : 256u;

    if (plan.p == 255u) {
        // Zero-WS spec_in_staged fast path (1 single pass at full subpacket_bytes <= 512!):
        if (allow_spec_in_staged && subpacket_bytes > 0u && subpacket_bytes <= 512u) {
            static constexpr uint32_t kSbs[3] = {4u, 2u, 1u};
            for (uint32_t bi = 0u; bi < 3u; ++bi) {
                const uint32_t B = (kSbs[bi] < cnt) ? kSbs[bi] : cnt;
                const size_t work_need = 510u * static_cast<size_t>(B) * subpacket_bytes;
                const size_t solve_need = static_cast<size_t>(cnt) * subpacket_bytes;
                const size_t need = (work_need > solve_need) ? work_need : solve_need;
                if (need <= ws_rem) {
                    best_B = B;
                    best_chunk = subpacket_bytes;
                    use_spec_in_staged = true;
                    break;
                }
            }
        }
        // Need: align64(128 * cnt * chunk) + max(510 * B * chunk, cnt * chunk) <= ws_rem (B <= 8).
        static constexpr uint32_t kBs[4] = {4u, 8u, 2u, 1u};
        static constexpr size_t   kCs[7] = {256u, 192u, 128u, 64u, 32u, 16u, 8u};
        for (uint32_t bi = 0u; bi < 4u && best_chunk == 0u; ++bi) {
            const uint32_t B = (kBs[bi] < cnt) ? kBs[bi] : cnt;
            for (uint32_t ci = 0u; ci < 7u; ++ci) {
                size_t ch = kCs[ci];
                if (ch > max_chunk && ci + 1u < 7u && kCs[ci + 1u] >= max_chunk) continue;
                if (ch > max_chunk) ch = max_chunk;
                const size_t spec_need = align64(128u * static_cast<size_t>(cnt) * ch);
                const size_t work_need = 510u * static_cast<size_t>(B) * ch;
                if (spec_need + work_need <= ws_rem) {
                    best_B = B;
                    best_chunk = ch;
                    break;
                }
            }
        }
        if (best_chunk == 0u) {
            best_B = 1u;
            const size_t denom = 128u * static_cast<size_t>(cnt) + 510u;
            best_chunk = (ws_rem > 64u) ? ((ws_rem - 64u) / denom) : 0u;
            while (best_chunk > 0u &&
                   align64(128u * static_cast<size_t>(cnt) * best_chunk) + 510u * best_chunk > ws_rem) {
                --best_chunk;
            }
            if (best_chunk == 0u) return false;
        }
    } else if (plan.p == 257u) {
        const size_t xform_strips = is_scalar ? kDft257WorkStrips : kDft257NttWorkStrips;
        // Zero-WS spec_in_staged fast path (1 single pass at full even subpacket_bytes <= 256!):
        if (allow_spec_in_staged && subpacket_bytes >= 2u && subpacket_bytes <= 256u &&
            (subpacket_bytes & 1u) == 0u) {
            static constexpr uint32_t kSbs[3] = {4u, 2u, 1u};
            const uint32_t nsb = is_scalar ? 1u : 3u;
            for (uint32_t bi = 0u; bi < nsb; ++bi) {
                const uint32_t B = is_scalar ? 1u : ((kSbs[bi] < cnt) ? kSbs[bi] : cnt);
                if (static_cast<size_t>(B) * (subpacket_bytes >> 1u) > 1024u) continue;
                const size_t xform_need = xform_strips * static_cast<size_t>(B) * subpacket_bytes;
                const size_t solve_need = 3u * static_cast<size_t>(cnt) * subpacket_bytes + 3u * c2;
                const size_t work_need  = (xform_need > solve_need) ? xform_need : solve_need;
                if (work_need <= ws_rem) {
                    best_B = B;
                    best_chunk = subpacket_bytes;
                    use_spec_in_staged = true;
                    break;
                }
            }
        }
        // SIMD Rader-NTT255 needs `767 * B * ch` (Wh = B*(ch>>1) <= 1024); SCALAR Karatsuba uses `897 * ch`, B=1!
        // `solve_bin_gf16` needs `3 * cnt * ch + 3 * c2` inside `lo.work_buf`!
        static constexpr uint32_t kBsSimd[4] = {4u, 8u, 2u, 1u};
        static constexpr size_t   kCs[9] = {256u, 192u, 128u, 64u, 48u, 32u, 16u, 8u, 4u};
        const uint32_t nb = is_scalar ? 1u : 4u;
        for (uint32_t bi = 0u; bi < nb && best_chunk == 0u; ++bi) {
            const uint32_t B = is_scalar ? 1u : ((kBsSimd[bi] < cnt) ? kBsSimd[bi] : cnt);
            for (uint32_t ci = 0u; ci < 9u; ++ci) {
                size_t ch = kCs[ci];
                if (ch > max_chunk && ci + 1u < 9u && kCs[ci + 1u] >= max_chunk) continue;
                if (ch > max_chunk) ch = (max_chunk + 1u) & ~size_t{1u};
                if ((static_cast<size_t>(B) * (ch >> 1u)) > 1024u) continue;
                const size_t spec_need  = align64(256u * static_cast<size_t>(cnt) * ch);
                const size_t xform_need = xform_strips * static_cast<size_t>(B) * ch;
                const size_t solve_need = 3u * static_cast<size_t>(cnt) * ch + 3u * c2;
                const size_t work_need  = (xform_need > solve_need) ? xform_need : solve_need;
                if (spec_need + work_need <= ws_rem) {
                    best_B = B;
                    best_chunk = ch;
                    break;
                }
            }
        }
        if (best_chunk == 0u) {
            best_B = 1u;
            const size_t denom_x = 256u * static_cast<size_t>(cnt) + xform_strips;
            size_t ch = ((ws_rem > 64u) ? ((ws_rem - 64u) / denom_x) : 0u) & ~size_t{1u};
            if (ws_rem > 3u * c2 + 64u) {
                const size_t denom_s = 256u * static_cast<size_t>(cnt) + 3u * static_cast<size_t>(cnt);
                const size_t ch_s = ((ws_rem - 3u * c2 - 64u) / denom_s) & ~size_t{1u};
                if (ch_s < ch) ch = ch_s;
            } else {
                ch = 0u;
            }
            if (ch > 256u) ch = 256u;
            while (ch >= 2u) {
                const size_t spec_need  = align64(256u * static_cast<size_t>(cnt) * ch);
                const size_t xform_need = xform_strips * ch;
                const size_t solve_need = 3u * static_cast<size_t>(cnt) * ch + 3u * c2;
                const size_t work_need  = (xform_need > solve_need) ? xform_need : solve_need;
                if (spec_need + work_need <= ws_rem) {
                    break;
                }
                ch -= 2u;
            }
            if (ch < 2u) return false;
            best_chunk = ch;
        }
    } else {
        // p == 4369: B = 1, SIMD Rader-NTT255 uses G in {8, 4, 2, 1}, SCALAR Karatsuba uses G = 1!
        // aux needs max(4369, xform_strips * G) * ch; stack caps: G*(ch/2) <= 1024, ch <= 256!
        best_B = 1u;
        const size_t xform_strips = is_scalar ? kDft257WorkStrips : kDft257NttWorkStrips;
        static constexpr size_t   kCs[7] = {128u, 64u, 48u, 32u, 16u, 8u, 4u};
        static constexpr uint32_t kGsSimd[4] = {8u, 4u, 2u, 1u};
        const uint32_t ng = is_scalar ? 1u : 4u;
        for (uint32_t ci = 0u; ci < 7u && best_chunk == 0u; ++ci) {
            size_t ch = kCs[ci];
            if (ch > max_chunk && ci + 1u < 7u && kCs[ci + 1u] >= max_chunk) continue;
            if (ch > max_chunk) ch = (max_chunk + 1u) & ~size_t{1u};
            for (uint32_t gi = 0u; gi < ng; ++gi) {
                const uint32_t G = is_scalar ? 1u : kGsSimd[gi];
                if (static_cast<size_t>(G) * (ch >> 1u) > 1024u) continue;
                const size_t aux_s = (xform_strips * static_cast<size_t>(G) > 4369u)
                                         ? (xform_strips * static_cast<size_t>(G))
                                         : size_t{4369u};
                const size_t spec_need  = align64(4096u * static_cast<size_t>(cnt) * ch);
                const size_t xform_need = (4369u + aux_s) * ch;
                const size_t solve_need = 3u * static_cast<size_t>(cnt) * ch + 3u * c2;
                const size_t work_need  = (xform_need > solve_need) ? xform_need : solve_need;
                if (spec_need + work_need <= ws_rem) {
                    best_G = G;
                    best_chunk = ch;
                    break;
                }
            }
        }
        if (best_chunk == 0u) {
            best_G = 1u;
            const size_t denom_x = 4096u * static_cast<size_t>(cnt) + 4369u + 4369u;
            size_t ch = ((ws_rem > 64u) ? ((ws_rem - 64u) / denom_x) : 0u) & ~size_t{1u};
            if (ws_rem > 3u * c2 + 64u) {
                const size_t denom_s = 4096u * static_cast<size_t>(cnt) + 3u * static_cast<size_t>(cnt);
                const size_t ch_s = ((ws_rem - 3u * c2 - 64u) / denom_s) & ~size_t{1u};
                if (ch_s < ch) ch = ch_s;
            } else {
                ch = 0u;
            }
            if (ch > 256u) ch = 256u;
            while (ch >= 2u) {
                const size_t spec_need  = align64(4096u * static_cast<size_t>(cnt) * ch);
                const size_t xform_need = (4369u + 4369u) * ch;
                const size_t solve_need = 3u * static_cast<size_t>(cnt) * ch + 3u * c2;
                const size_t work_need  = (xform_need > solve_need) ? xform_need : solve_need;
                if (spec_need + work_need <= ws_rem) {
                    break;
                }
                ch -= 2u;
            }
            if (ch < 2u) return false;
            best_chunk = ch;
        }
    }

    uint8_t* ptr = static_cast<uint8_t*>(ws);
    out->use_inv_all    = final_use_inv_all;
    out->spec_in_staged = use_spec_in_staged;
    out->B              = best_B;
    out->G              = best_G;
    out->chunk          = best_chunk;
    out->mat_buf        = ptr;
    if (final_use_inv_all) {
        out->cur_inv = nullptr;
        ptr += inv_all_bytes;
    } else {
        ptr += inv_orb_bytes;
        out->cur_inv = ptr;
        ptr += cur_bytes;
    }
    const size_t spec_bytes = use_spec_in_staged
                                  ? 0u
                                  : align64(static_cast<size_t>(plan.alpha) * static_cast<size_t>(cnt) * best_chunk);
    out->spec_buf   = use_spec_in_staged ? nullptr : ptr;
    ptr += spec_bytes;
    out->work_buf   = ptr;
    out->work_bytes = static_cast<size_t>((static_cast<uint8_t*>(ws) + ws_bytes) - ptr);
    return true;
}

bool init_f2_solve_inverses(const F2Plan&   plan,
                            const uint32_t* pos,
                            uint32_t        cnt,
                            F2SolveLayout*  lo,
                            void*           ws) noexcept {
    const size_t elem_sz = (plan.field_bits == 8u) ? sizeof(uint8_t) : sizeof(uint16_t);
    const size_t c2 = static_cast<size_t>(cnt) * static_cast<size_t>(cnt);
    const size_t inv_orb_bytes = align64(static_cast<size_t>(plan.num_orbits) * c2 * elem_sz);
    const size_t inv_all_bytes = align64(static_cast<size_t>(plan.alpha) * c2 * elem_sz);

    uint8_t* base = static_cast<uint8_t*>(ws);
    void* orb_tmp = lo->use_inv_all ? static_cast<void*>(base + inv_all_bytes) : lo->mat_buf;
    void* mat_tmp = static_cast<uint8_t*>(orb_tmp) + inv_orb_bytes;

    if (plan.field_bits == 8u) {
        if (!build_orbit_inverses8_simd(plan, pos, cnt,
                                        static_cast<uint8_t*>(orb_tmp),
                                        static_cast<uint8_t*>(mat_tmp))) {
            return false;
        }
        if (lo->use_inv_all) {
            expand_orbit_inverses8(plan, cnt,
                                   static_cast<const uint8_t*>(orb_tmp),
                                   static_cast<uint8_t*>(lo->mat_buf));
        }
    } else {
        uint16_t* orb_u16 = start_u16_array(orb_tmp, static_cast<size_t>(plan.num_orbits) * c2);
        uint16_t* mat_u16 = start_u16_array(mat_tmp, 2u * c2);
        if (!build_orbit_inverses16_simd(plan, pos, cnt, orb_u16, mat_u16)) {
            return false;
        }
        if (lo->use_inv_all) {
            uint16_t* all_u16 = start_u16_array(lo->mat_buf, static_cast<size_t>(plan.alpha) * c2);
            expand_orbit_inverses16(plan, cnt, orb_u16, all_u16);
            lo->mat_buf = static_cast<void*>(all_u16);
        } else {
            lo->mat_buf = static_cast<void*>(orb_u16);
            // Start cur_inv `uint16_t[c2]` lifetime AFTER `mat_tmp` (same address) is finished.
            lo->cur_inv = static_cast<void*>(start_u16_array(mat_tmp, c2));
        }
    }
    return true;
}

// Compute primitive-bin spectral syndromes for rows `0..cnt-1` at byte strip `[off, off+len)`:
//   - p=255:       spec_buf[(prim_idx * cnt + row) * len]
//   - p=257, 4369: spec_buf[(prim_idx * cnt + row) * len] = [lo(half) | hi(half)] (row-paired!)
void compute_primitive_syndromes_f2(const F2Plan&                     plan,
                                    const lynx_internal::KernelTable& kt,
                                    const uint8_t* const*             shards,
                                    const uint8_t*                    is_erased,
                                    uint32_t                          cnt,
                                    size_t                            subpacket_bytes,
                                    size_t                            off,
                                    size_t                            len,
                                    bool                              is_odd_tail,
                                    const F2SolveLayout&              lo,
                                    uint8_t* const*                   staged_scratch) noexcept {
    if (plan.p == 255u) {
        uint8_t* const* staged_spec = lo.spec_in_staged ? staged_scratch : nullptr;
        for (uint32_t r0 = 0u; r0 < cnt; r0 += lo.B) {
            const uint32_t cur_b = (cnt - r0 < lo.B) ? (cnt - r0) : lo.B;
            const size_t W = static_cast<size_t>(cur_b) * len;
            uint8_t* grid = lo.work_buf;
            uint8_t* tmp  = lo.work_buf + 255u * W;
            if (len == subpacket_bytes) {
                if (cur_b == 1u) {
                    accumulate_row_natural_f2(plan, kt, shards, is_erased, r0,
                                              subpacket_bytes, off, len, false, tmp);
                    for (uint32_t u = 0u; u < 255u; ++u) {
                        memcpy(grid + static_cast<size_t>(kF2Tbl.crt255_slot[u]) * len,
                               tmp + static_cast<size_t>(u) * len, len);
                    }
                } else {
                    accumulate_rows_natural_multi_f2(plan, kt, shards, is_erased, r0, cur_b,
                                                     subpacket_bytes, off, len, tmp);
                    const size_t rb = 255u * len;
                    for (uint32_t u = 0u; u < 255u; ++u) {
                        uint8_t* gd = grid + static_cast<size_t>(kF2Tbl.crt255_slot[u]) * W;
                        for (uint32_t b = 0u; b < cur_b; ++b) {
                            memcpy(gd + static_cast<size_t>(b) * len,
                                   tmp + static_cast<size_t>(b) * rb + static_cast<size_t>(u) * len,
                                   len);
                        }
                    }
                }
            } else {
                accumulate_rows_255_jouter(plan, kt, shards, is_erased, r0, cur_b,
                                           subpacket_bytes, off, len, grid);
            }
            dft255_prim_fwd_packed(kt, grid, tmp, lo.spec_buf, staged_spec, cnt, r0, cur_b, len);
        }
    } else if (plan.p == 257u) {
        uint8_t* const* staged_spec = lo.spec_in_staged ? staged_scratch : nullptr;
        for (uint32_t r0 = 0u; r0 < cnt; r0 += lo.B) {
            const uint32_t cur_b = (cnt - r0 < lo.B) ? (cnt - r0) : lo.B;
            dft257_split_fwd_batch(plan, kt, shards, is_erased, lo.work_buf, lo.spec_buf, staged_spec,
                                   cnt, r0, cur_b, subpacket_bytes, off, len, is_odd_tail);
        }
    } else {
        uint8_t* grid = lo.work_buf;
        uint8_t* aux  = lo.work_buf + 4369u * len;
        const size_t xform_strips = (kt.isa == LYNX_ISA_SCALAR) ? kDft257WorkStrips : kDft257NttWorkStrips;
        const size_t aux_s = (xform_strips * static_cast<size_t>(lo.G) > 4369u)
                                 ? (xform_strips * static_cast<size_t>(lo.G))
                                 : size_t{4369u};
        const size_t grid_aux_bytes = (4369u + aux_s) * len;
        const size_t ovf_row_bytes  = 273u * len;
        uint32_t max_b = 0u;
        if (staged_scratch != nullptr && !is_odd_tail && len == subpacket_bytes && cnt >= 2u &&
            lo.work_bytes > grid_aux_bytes) {
            max_b = static_cast<uint32_t>((lo.work_bytes - grid_aux_bytes) / ovf_row_bytes);
            if (max_b > 4u) max_b = 4u;
            if (max_b > cnt) max_b = cnt;
        }
        if (max_b >= 2u) {
            uint8_t* ovf_buf = lo.work_buf + grid_aux_bytes;
            for (uint32_t r0 = 0u; r0 < cnt; r0 += max_b) {
                const uint32_t cur_b = (cnt - r0 < max_b) ? (cnt - r0) : max_b;
                accumulate_rows_4369_staged_batch(plan, kt, shards, is_erased, r0, cur_b,
                                                  subpacket_bytes, staged_scratch, ovf_buf);
                for (uint32_t b = 0u; b < cur_b; ++b) {
                    dft4369_split_fwd_row(plan, kt, shards, is_erased,
                                          staged_scratch[r0 + b],
                                          ovf_buf + static_cast<size_t>(b) * ovf_row_bytes,
                                          grid, aux, lo.spec_buf,
                                          cnt, r0 + b, lo.G, subpacket_bytes, off, len, false);
                }
            }
        } else {
            for (uint32_t row = 0u; row < cnt; ++row) {
                dft4369_split_fwd_row(plan, kt, shards, is_erased, nullptr, nullptr,
                                      grid, aux, lo.spec_buf,
                                      cnt, row, lo.G, subpacket_bytes, off, len, is_odd_tail);
            }
        }
    }
}

// Fast 2-call Paired-ZMM GF(2^16) cnt x cnt in-place solve on row-paired `bin_ptr`
// (`[row_lo(half) | row_hi(half)]`, contiguous `len = 2 * half` bytes per row!).
// Uses ONLY 2 gf8_mul_add_batch calls at full `len` width (2.5x faster at half=32 B on AVX512_GFNI!).
// `scratch` requires `3 * cnt * len + 2 * cnt * cnt` bytes.
void solve_bin_gf16_paired_2call(const lynx_internal::KernelTable& kt,
                                 const uint16_t*                   M,
                                 uint32_t                          cnt,
                                 uint8_t* const*                   row_ptrs,
                                 size_t                            half,
                                 uint8_t*                          scratch) noexcept {
    const size_t len = 2u * half;
    const size_t c2  = static_cast<size_t>(cnt) * cnt;
    const size_t cl  = static_cast<size_t>(cnt) * len;
    uint8_t* outA    = scratch;          // [P00(half) | P01(half)] per row
    uint8_t* outB    = outA + cl;        // [P10(half) | P11(half)] per row
    uint8_t* outBx20 = outB + cl;        // 0x20 * outB
    uint8_t* M0      = outBx20 + cl;
    uint8_t* M1      = M0 + c2;

    for (size_t e = 0u; e < c2; ++e) {
        const uint16_t v = M[e];
        M0[e] = static_cast<uint8_t>(v & 0xFFu);
        M1[e] = static_cast<uint8_t>(v >> 8u);
    }

    const uint8_t* in_p[kMaxParity] = {};
    uint8_t* oA_p[kMaxParity] = {};
    uint8_t* oB_p[kMaxParity] = {};
    for (uint32_t r = 0u; r < cnt; ++r) {
        const size_t ro = static_cast<size_t>(r) * len;
        in_p[r] = row_ptrs[r];
        oA_p[r] = outA + ro;
        oB_p[r] = outB + ro;
    }

    kt.gf8_mul_add_batch(M0, cnt, cnt, in_p, oA_p, len, false);
    kt.gf8_mul_add_batch(M1, cnt, cnt, in_p, oB_p, len, false);
    kt.gf8_mul(outBx20, outB, kGf16Beta, cl);

    for (uint32_t r = 0u; r < cnt; ++r) {
        const size_t ro = static_cast<size_t>(r) * len;
        uint8_t* dst        = row_ptrs[r];
        const uint8_t* p00  = outA    + ro;
        const uint8_t* p01  = p00     + half;
        const uint8_t* p10  = outB    + ro;
        const uint8_t* p11  = p10     + half;
        const uint8_t* p11x = outBx20 + ro + half;
        size_t i = 0u;
        for (; i + 8u <= half; i += 8u) {
            uint64_t a = 0u, c = 0u, d = 0u, e = 0u, f = 0u;
            memcpy(&a, p00 + i, 8u);
            memcpy(&c, p11x + i, 8u);
            a ^= c;
            memcpy(dst + i, &a, 8u);
            memcpy(&d, p01 + i, 8u);
            memcpy(&e, p10 + i, 8u);
            memcpy(&f, p11 + i, 8u);
            d ^= e ^ f;
            memcpy(dst + half + i, &d, 8u);
        }
        for (; i < half; ++i) {
            dst[i]        = static_cast<uint8_t>(p00[i] ^ p11x[i]);
            dst[half + i] = static_cast<uint8_t>(p01[i] ^ p10[i] ^ p11[i]);
        }
    }
}

// 3-way Karatsuba GF(2^16) cnt x cnt in-place solve on row-paired `row_ptrs[r]`
// (`[row_lo(half) | row_hi(half)]`). Used when `half >= 64` or on SCALAR/SSSE3!
// `scratch` requires `3 * cnt * half + 3 * cnt * cnt` bytes.
void solve_bin_gf16_split_3way(const lynx_internal::KernelTable& kt,
                               const uint16_t*                   M,
                               uint32_t                          cnt,
                               uint8_t* const*                   row_ptrs,
                               size_t                            half,
                               uint8_t*                          scratch) noexcept {
    const size_t c2 = static_cast<size_t>(cnt) * cnt;
    const size_t ch = static_cast<size_t>(cnt) * half;
    uint8_t* out_lo = scratch;
    uint8_t* out_hi = out_lo + ch;
    uint8_t* in_01  = out_hi + ch;
    uint8_t* M0     = in_01  + ch;
    uint8_t* M1b    = M0     + c2;
    uint8_t* M01    = M1b    + c2;

    for (size_t e = 0u; e < c2; ++e) {
        const uint16_t v = M[e];
        const uint8_t v0 = static_cast<uint8_t>(v & 0xFFu);
        const uint8_t v1 = static_cast<uint8_t>(v >> 8u);
        M0[e]  = v0;
        M1b[e] = kF2Tbl.x20[v1];
        M01[e] = static_cast<uint8_t>(v0 ^ v1);
    }

    const uint8_t* p_lo[kMaxParity] = {};
    const uint8_t* p_hi[kMaxParity] = {};
    const uint8_t* p_01[kMaxParity] = {};
    uint8_t* o_lo[kMaxParity] = {};
    uint8_t* o_hi[kMaxParity] = {};
    for (uint32_t r = 0u; r < cnt; ++r) {
        const size_t ro_h = static_cast<size_t>(r) * half;
        p_lo[r] = row_ptrs[r];
        p_hi[r] = row_ptrs[r] + half;
        uint8_t* s = in_01 + ro_h;
        kt.xor_diff(p_lo[r], p_hi[r], s, half);
        p_01[r] = s;
        o_lo[r] = out_lo + ro_h;
        o_hi[r] = out_hi + ro_h;
    }

    kt.gf8_mul_add_batch(M0,  cnt, cnt, p_lo, o_hi, half, false);
    kt.gf8_mul_add_batch(M1b, cnt, cnt, p_hi, o_lo, half, false);
    kt.xor_acc(out_lo, out_hi, ch);
    kt.gf8_mul_add_batch(M01, cnt, cnt, p_01, o_hi, half, true);

    for (uint32_t r = 0u; r < cnt; ++r) {
        const size_t ro_h = static_cast<size_t>(r) * half;
        memcpy(row_ptrs[r],        out_lo + ro_h, half);
        memcpy(row_ptrs[r] + half, out_hi + ro_h, half);
    }
}

inline void solve_bin_gf16_dispatch(const lynx_internal::KernelTable& kt,
                                    const uint16_t*                   M,
                                    uint32_t                          cnt,
                                    uint8_t* const*                   row_ptrs,
                                    size_t                            half,
                                    uint8_t*                          scratch) noexcept {
    const bool use_paired =
        (((kt.isa == LYNX_ISA_AVX512_GFNI || kt.isa == LYNX_ISA_AVX512) && half <= 32u) ||
         ((kt.isa == LYNX_ISA_AVX2_GFNI   || kt.isa == LYNX_ISA_AVX2)   && half <= 16u));
    if (use_paired) {
        solve_bin_gf16_paired_2call(kt, M, cnt, row_ptrs, half, scratch);
    } else {
        solve_bin_gf16_split_3way(kt, M, cnt, row_ptrs, half, scratch);
    }
}

void solve_erasure_strip_f2(const F2Plan&                     plan,
                            const lynx_internal::KernelTable& kt,
                            const uint8_t* const*             shards,
                            const uint8_t*                    is_erased,
                            uint32_t                          cnt,
                            size_t                            subpacket_bytes,
                            size_t                            off,
                            size_t                            len,
                            bool                              is_odd_tail,
                            const F2SolveLayout&              lo,
                            uint8_t* const*                   staged_outs) noexcept {
    // 1. Forward primitive-only DFT into lo.spec_buf (or directly into staged_outs when spec_in_staged!).
    compute_primitive_syndromes_f2(plan, kt, shards, is_erased, cnt,
                                   subpacket_bytes, off, len, is_odd_tail, lo, staged_outs);

    // 2. In-place spectral cnt x cnt solve across all `plan.alpha` primitive bins!
    const size_t mat_stride = static_cast<size_t>(cnt) * cnt;
    const size_t bin_bytes  = static_cast<size_t>(cnt) * len;

    if (plan.field_bits == 8u) {
        uint8_t* tmp_k = lo.work_buf;
        const uint8_t* in_k[kMaxParity] = {};
        uint8_t* out_k[kMaxParity] = {};
        for (uint32_t r = 0u; r < cnt; ++r) {
            out_k[r] = tmp_k + static_cast<size_t>(r) * len;
        }
        auto solve_pidx8 = [&](uint32_t pidx, const uint8_t* inv_m) noexcept {
            if (lo.spec_in_staged) {
                const size_t poff = static_cast<size_t>(pidx) * len;
                for (uint32_t r = 0u; r < cnt; ++r) {
                    in_k[r] = staged_outs[r] + poff;
                }
                kt.gf8_mul_add_batch(inv_m, cnt, cnt, in_k, out_k, len, false);
                for (uint32_t r = 0u; r < cnt; ++r) {
                    memcpy(staged_outs[r] + poff, out_k[r], len);
                }
            } else {
                uint8_t* bin_ptr = lo.spec_buf + static_cast<size_t>(pidx) * bin_bytes;
                for (uint32_t r = 0u; r < cnt; ++r) {
                    in_k[r] = bin_ptr + static_cast<size_t>(r) * len;
                }
                kt.gf8_mul_add_batch(inv_m, cnt, cnt, in_k, out_k, len, false);
                memcpy(bin_ptr, tmp_k, bin_bytes);
            }
        };
        if (lo.use_inv_all) {
            const uint8_t* inv_all = static_cast<const uint8_t*>(lo.mat_buf);
            for (uint32_t pidx = 0u; pidx < plan.alpha; ++pidx) {
                solve_pidx8(pidx, inv_all + static_cast<size_t>(pidx) * mat_stride);
            }
        } else {
            const uint8_t* inv_orbits = static_cast<const uint8_t*>(lo.mat_buf);
            uint8_t* cur_inv = static_cast<uint8_t*>(lo.cur_inv);
            for (uint32_t o = 0u; o < plan.num_orbits; ++o) {
                memcpy(cur_inv, inv_orbits + static_cast<size_t>(o) * mat_stride, mat_stride);
                uint32_t k_bin = plan.orbit_reps[o];
                for (uint32_t s = 0u; s < 8u; ++s) {
                    solve_pidx8(kF2Tbl.prim255_of_bin[k_bin], cur_inv);
                    if (s + 1u < 8u) {
                        for (size_t e = 0u; e < mat_stride; ++e) {
                            cur_inv[e] = kF2Tbl.sq8[cur_inv[e]];
                        }
                        k_bin = (k_bin * 2u) % 255u;
                    }
                }
            }
        }
    } else {
        const size_t half = len >> 1u;
        uint8_t* row_ptrs[kMaxParity] = {};
        auto solve_pidx16 = [&](uint32_t pidx, const uint16_t* inv_m) noexcept {
            if (lo.spec_in_staged) {
                const size_t poff = static_cast<size_t>(pidx) * len;
                for (uint32_t r = 0u; r < cnt; ++r) {
                    row_ptrs[r] = staged_outs[r] + poff;
                }
            } else {
                uint8_t* bin_ptr = lo.spec_buf + static_cast<size_t>(pidx) * bin_bytes;
                for (uint32_t r = 0u; r < cnt; ++r) {
                    row_ptrs[r] = bin_ptr + static_cast<size_t>(r) * len;
                }
            }
            solve_bin_gf16_dispatch(kt, inv_m, cnt, row_ptrs, half, lo.work_buf);
        };
        if (lo.use_inv_all) {
            const uint16_t* inv_all = static_cast<const uint16_t*>(lo.mat_buf);
            for (uint32_t pidx = 0u; pidx < plan.alpha; ++pidx) {
                solve_pidx16(pidx, inv_all + static_cast<size_t>(pidx) * mat_stride);
            }
        } else {
            const uint16_t* inv_orbits = static_cast<const uint16_t*>(lo.mat_buf);
            uint16_t* cur_inv = static_cast<uint16_t*>(lo.cur_inv);
            const uint32_t p = plan.p;
            for (uint32_t o = 0u; o < plan.num_orbits; ++o) {
                memcpy(cur_inv, inv_orbits + static_cast<size_t>(o) * mat_stride,
                       mat_stride * sizeof(uint16_t));
                uint32_t k_bin = plan.orbit_reps[o];
                for (uint32_t s = 0u; s < 16u; ++s) {
                    const uint32_t pidx = (p == 257u)
                        ? (k_bin - 1u)
                        : (((k_bin % 17u) - 1u) * 256u + ((k_bin % 257u) - 1u));
                    solve_pidx16(pidx, cur_inv);
                    if (s + 1u < 16u) {
                        for (size_t e = 0u; e < mat_stride; ++e) {
                            cur_inv[e] = gf16_sq_fast(cur_inv[e]);
                        }
                        k_bin = (k_bin * 2u) % p;
                    }
                }
            }
        }
    }

    // 3. Inverse primitive-only DFT + fused reversal + fast Phi_p reduction -> staged_outs!
    if (plan.p == 255u) {
        for (uint32_t r0 = 0u; r0 < cnt; r0 += lo.B) {
            const uint32_t cur_b = (cnt - r0 < lo.B) ? (cnt - r0) : lo.B;
            const size_t W = static_cast<size_t>(cur_b) * len;
            dft255_prim_inv_and_store_packed(kt, lo.spec_buf, lo.spec_in_staged,
                                             lo.work_buf, lo.work_buf + 255u * W,
                                             cnt, r0, cur_b,
                                             subpacket_bytes, off, len, staged_outs);
        }
    } else if (plan.p == 257u) {
        for (uint32_t r0 = 0u; r0 < cnt; r0 += lo.B) {
            const uint32_t cur_b = (cnt - r0 < lo.B) ? (cnt - r0) : lo.B;
            dft257_split_inv_and_store_batch(kt, lo.spec_buf, lo.spec_in_staged, lo.work_buf,
                                             cnt, r0, cur_b,
                                             subpacket_bytes, off, len, is_odd_tail, staged_outs);
        }
    } else {
        uint8_t* grid = lo.work_buf;
        uint8_t* aux  = lo.work_buf + 4369u * len;
        for (uint32_t row = 0u; row < cnt; ++row) {
            dft4369_split_inv_and_store_row(kt, lo.spec_buf, grid, aux,
                                            cnt, row, lo.G,
                                            subpacket_bytes, off, len, is_odd_tail,
                                            staged_outs[row]);
        }
    }
}

// ============================================================================
// Fast 1x-Read Multi-Row Batched CRT Zero-Check Verifiers (p=255, 257, 4369)
// ============================================================================

inline bool is_all_zero(const uint8_t* buf, size_t len) noexcept {
    size_t i = 0u;
    uint64_t acc64 = 0u;
    for (; i + 8u <= len; i += 8u) {
        uint64_t v = 0u;
        memcpy(&v, buf + i, 8u);
        acc64 |= v;
    }
    if (acc64 != 0u) {
        return false;
    }
    uint8_t acc = 0u;
    for (; i < len; ++i) {
        acc = static_cast<uint8_t>(acc | buf[i]);
    }
    return acc == 0u;
}

inline bool check_crt_zero_255(const uint8_t* buf, size_t len, uint8_t* c0_buf) noexcept {
    static constexpr size_t kTile = 2048u;
    for (size_t off = 0u; off < len; off += kTile) {
        const size_t tlen = (len - off < kTile) ? (len - off) : kTile;
        for (uint32_t i3 = 1u; i3 < 3u; ++i3) {
            for (uint32_t i5 = 1u; i5 < 5u; ++i5) {
                const uint8_t* p0 = buf + static_cast<size_t>((85u * i3 + 51u * i5) % 255u) * len + off;
                const uint8_t* p1 = buf + static_cast<size_t>((51u * i5) % 255u) * len + off;
                const uint8_t* p2 = buf + static_cast<size_t>((85u * i3) % 255u) * len + off;
                const uint8_t* p3 = buf + off;
                size_t bi = 0u;
                for (; bi + 8u <= tlen; bi += 8u) {
                    uint64_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
                    memcpy(&w0, p0 + bi, 8u); memcpy(&w1, p1 + bi, 8u);
                    memcpy(&w2, p2 + bi, 8u); memcpy(&w3, p3 + bi, 8u);
                    const uint64_t wc = w0 ^ w1 ^ w2 ^ w3;
                    memcpy(c0_buf + bi, &wc, 8u);
                }
                for (; bi < tlen; ++bi) {
                    c0_buf[bi] = static_cast<uint8_t>(p0[bi] ^ p1[bi] ^ p2[bi] ^ p3[bi]);
                }
                for (uint32_t i17 = 1u; i17 < 17u; ++i17) {
                    const uint32_t s17 = (120u * i17) % 255u;
                    const uint8_t* q0 = buf + static_cast<size_t>((85u * i3 + 51u * i5 + s17) % 255u) * len + off;
                    const uint8_t* q1 = buf + static_cast<size_t>((51u * i5 + s17) % 255u) * len + off;
                    const uint8_t* q2 = buf + static_cast<size_t>((85u * i3 + s17) % 255u) * len + off;
                    const uint8_t* q3 = buf + static_cast<size_t>(s17) * len + off;
                    uint64_t diff64 = 0u;
                    size_t k = 0u;
                    for (; k + 8u <= tlen; k += 8u) {
                        uint64_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u, wc = 0u;
                        memcpy(&w0, q0 + k, 8u); memcpy(&w1, q1 + k, 8u);
                        memcpy(&w2, q2 + k, 8u); memcpy(&w3, q3 + k, 8u);
                        memcpy(&wc, c0_buf + k, 8u);
                        diff64 |= (w0 ^ w1 ^ w2 ^ w3 ^ wc);
                    }
                    if (diff64 != 0u) {
                        return false;
                    }
                    uint8_t diff8 = 0u;
                    for (; k < tlen; ++k) {
                        diff8 = static_cast<uint8_t>(diff8 | (q0[k] ^ q1[k] ^ q2[k] ^ q3[k] ^ c0_buf[k]));
                    }
                    if (diff8 != 0u) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

inline bool check_crt_zero_4369(const uint8_t* buf, size_t len, uint8_t* row_xor) noexcept {
    static constexpr size_t kTile = 512u;
    for (size_t off = 0u; off < len; off += kTile) {
        const size_t tlen = (len - off < kTile) ? (len - off) : kTile;
        const uint8_t* a00 = buf + off;
        for (uint32_t i17 = 1u; i17 < 17u; ++i17) {
            const uint32_t idx_i0 = (2313u * i17) % 4369u;
            const uint8_t* ai0 = buf + static_cast<size_t>(idx_i0) * len + off;
            xor_diff_small(ai0, a00, row_xor, tlen);
            uint32_t idx_0j = 2057u;
            for (uint32_t i257 = 1u; i257 < 257u; ++i257) {
                const uint32_t idx_ij = (idx_i0 + idx_0j >= 4369u)
                                            ? (idx_i0 + idx_0j - 4369u)
                                            : (idx_i0 + idx_0j);
                const uint8_t* aij = buf + static_cast<size_t>(idx_ij) * len + off;
                const uint8_t* a0j = buf + static_cast<size_t>(idx_0j) * len + off;
                uint64_t diff64 = 0u;
                size_t k = 0u;
                for (; k + 8u <= tlen; k += 8u) {
                    uint64_t wij = 0u, w0j = 0u, wr = 0u;
                    memcpy(&wij, aij + k, 8u);
                    memcpy(&w0j, a0j + k, 8u);
                    memcpy(&wr,  row_xor + k, 8u);
                    diff64 |= (wij ^ w0j ^ wr);
                }
                if (diff64 != 0u) {
                    return false;
                }
                uint8_t diff8 = 0u;
                for (; k < tlen; ++k) {
                    diff8 = static_cast<uint8_t>(diff8 | (aij[k] ^ a0j[k] ^ row_xor[k]));
                }
                if (diff8 != 0u) {
                    return false;
                }
                idx_0j += 2057u;
                if (idx_0j >= 4369u) idx_0j -= 4369u;
            }
        }
    }
    return true;
}

LynxResult verify_row0_streaming(const F2Plan&                     plan,
                                 const lynx_internal::KernelTable& kt,
                                 const uint8_t* const*             shards,
                                 size_t                            subpacket_bytes) noexcept {
    const size_t shard_bytes = static_cast<size_t>(plan.alpha) * subpacket_bytes;
    static constexpr size_t kTile = 4096u;
    alignas(64) uint8_t acc_buf[kTile];
    const uint8_t* srcs[kXorBatchMax];

    for (size_t off = 0u; off < shard_bytes; off += kTile) {
        const size_t len = (shard_bytes - off < kTile) ? (shard_bytes - off) : kTile;
        bool acc = false;
        for (uint32_t j0 = 0u; j0 < plan.n; j0 += kXorBatchMax) {
            const uint32_t lim = (plan.n - j0 < kXorBatchMax) ? (plan.n - j0) : kXorBatchMax;
            for (uint32_t bi = 0u; bi < lim; ++bi) {
                srcs[bi] = shards[j0 + bi] + off;
            }
            xor_streams_into(kt, acc_buf, srcs, lim, len, acc);
            acc = true;
        }
        if (!is_all_zero(acc_buf, len)) {
            return LYNX_INTEGRITY_FAILURE;
        }
    }
    return LYNX_SUCCESS;
}

LynxResult verify_rows_255(const F2Plan&                     plan,
                           const lynx_internal::KernelTable& kt,
                           const uint8_t* const*             shards,
                           size_t                            subpacket_bytes,
                           void*                             ws,
                           size_t                            ws_bytes) noexcept {
    const uint32_t rem_rows = plan.r - 1u;
    alignas(64) uint8_t c0_buf[2048u];

    // Fast 1x-read multi-row j-outer batching when ws holds >= 2 rows!
    if (ws != nullptr && rem_rows >= 2u && ws_bytes >= 2u * 255u * 64u) {
        size_t chunk = 0u;
        uint32_t B = 1u;
        if (subpacket_bytes > 0u &&
            ws_bytes / 255u >= 2u * subpacket_bytes) {
            chunk = subpacket_bytes;
            const size_t fit = ws_bytes / (255u * subpacket_bytes);
            B = static_cast<uint32_t>((fit < rem_rows) ? fit : rem_rows);
            if (B > 8u) B = 8u;
        } else {
            static constexpr size_t kVCs[4] = {512u, 256u, 128u, 64u};
            for (uint32_t ci = 0u; ci < 4u; ++ci) {
                const size_t ch = (kVCs[ci] < subpacket_bytes) ? kVCs[ci] : subpacket_bytes;
                const size_t fit = ws_bytes / (255u * ch);
                if (fit >= 4u || (ci == 3u && fit >= 2u)) {
                    chunk = ch;
                    B = static_cast<uint32_t>((fit < rem_rows) ? fit : rem_rows);
                    if (B > 8u) B = 8u;
                    break;
                }
            }
        }
        if (B >= 2u && chunk > 0u) {
            uint8_t* buf = static_cast<uint8_t*>(ws);
            for (size_t off = 0u; off < subpacket_bytes; off += chunk) {
                const size_t len = (subpacket_bytes - off < chunk) ? (subpacket_bytes - off) : chunk;
                const size_t row_bytes = 255u * len;
                for (uint32_t r0 = 1u; r0 < plan.r; r0 += B) {
                    const uint32_t cur_b = (plan.r - r0 < B) ? (plan.r - r0) : B;
                    accumulate_rows_natural_multi_f2(plan, kt, shards, nullptr, r0, cur_b,
                                                     subpacket_bytes, off, len, buf);
                    for (uint32_t b = 0u; b < cur_b; ++b) {
                        if (!check_crt_zero_255(buf + static_cast<size_t>(b) * row_bytes, len, c0_buf)) {
                            return LYNX_INTEGRITY_FAILURE;
                        }
                    }
                }
            }
            return LYNX_SUCCESS;
        }
    }

    uint8_t none_erased[kMaxNodes];
    memset(none_erased, 0, sizeof(none_erased));
    static constexpr size_t kStackChunk = 32u;
    alignas(64) uint8_t stack_buf[255u * kStackChunk];
    uint8_t* buf = stack_buf;
    size_t chunk = kStackChunk;
    if (ws != nullptr && ws_bytes >= 255u * 64u) {
        buf = static_cast<uint8_t*>(ws);
        chunk = ws_bytes / 255u;
        if (chunk > subpacket_bytes) chunk = subpacket_bytes;
        if (chunk > 2048u) chunk = 2048u;
    } else if (chunk > subpacket_bytes) {
        chunk = subpacket_bytes;
    }

    for (size_t off = 0u; off < subpacket_bytes; off += chunk) {
        const size_t len = (subpacket_bytes - off < chunk) ? (subpacket_bytes - off) : chunk;
        for (uint32_t row = 1u; row < plan.r; ++row) {
            accumulate_row_natural_f2(plan, kt, shards, none_erased, row,
                                      subpacket_bytes, off, len, false, buf);
            if (!check_crt_zero_255(buf, len, c0_buf)) {
                return LYNX_INTEGRITY_FAILURE;
            }
        }
    }
    return LYNX_SUCCESS;
}

LynxResult verify_rows_257(const F2Plan&                     plan,
                           const lynx_internal::KernelTable& kt,
                           const uint8_t* const*             shards,
                           size_t                            subpacket_bytes,
                           void*                             ws,
                           size_t                            ws_bytes) noexcept {
    const uint32_t rem_rows = plan.r - 1u;
    if (ws != nullptr && rem_rows >= 2u && ws_bytes >= 2u * 257u * 64u) {
        size_t chunk = 0u;
        uint32_t B = 1u;
        if (subpacket_bytes > 0u &&
            ws_bytes / 257u >= 2u * subpacket_bytes) {
            chunk = subpacket_bytes;
            const size_t fit = ws_bytes / (257u * subpacket_bytes);
            B = static_cast<uint32_t>((fit < rem_rows) ? fit : rem_rows);
            if (B > 8u) B = 8u;
        } else {
            static constexpr size_t kVCs[4] = {512u, 256u, 128u, 64u};
            for (uint32_t ci = 0u; ci < 4u; ++ci) {
                const size_t ch = (kVCs[ci] < subpacket_bytes) ? kVCs[ci] : subpacket_bytes;
                const size_t fit = ws_bytes / (257u * ch);
                if (fit >= 4u || (ci == 3u && fit >= 2u)) {
                    chunk = ch;
                    B = static_cast<uint32_t>((fit < rem_rows) ? fit : rem_rows);
                    if (B > 8u) B = 8u;
                    break;
                }
            }
        }
        if (B >= 2u && chunk > 0u) {
            uint8_t* buf = static_cast<uint8_t*>(ws);
            for (size_t off = 0u; off < subpacket_bytes; off += chunk) {
                const size_t len = (subpacket_bytes - off < chunk) ? (subpacket_bytes - off) : chunk;
                const size_t row_bytes = 257u * len;
                for (uint32_t r0 = 1u; r0 < plan.r; r0 += B) {
                    const uint32_t cur_b = (plan.r - r0 < B) ? (plan.r - r0) : B;
                    accumulate_rows_natural_multi_f2(plan, kt, shards, nullptr, r0, cur_b,
                                                     subpacket_bytes, off, len, buf);
                    for (uint32_t b = 0u; b < cur_b; ++b) {
                        const uint8_t* rb = buf + static_cast<size_t>(b) * row_bytes;
                        for (uint32_t u = 1u; u < 257u; ++u) {
                            if (memcmp(rb + static_cast<size_t>(u) * len, rb, len) != 0) {
                                return LYNX_INTEGRITY_FAILURE;
                            }
                        }
                    }
                }
            }
            return LYNX_SUCCESS;
        }
    }

    uint8_t none_erased[kMaxNodes];
    memset(none_erased, 0, sizeof(none_erased));
    static constexpr size_t kStackChunk = 32u;
    alignas(64) uint8_t stack_buf[257u * kStackChunk];
    uint8_t* buf = stack_buf;
    size_t chunk = kStackChunk;
    if (ws != nullptr && ws_bytes >= 257u * 64u) {
        buf = static_cast<uint8_t*>(ws);
        chunk = ws_bytes / 257u;
        if (chunk > subpacket_bytes) chunk = subpacket_bytes;
        if (chunk > 2048u) chunk = 2048u;
    } else if (chunk > subpacket_bytes) {
        chunk = subpacket_bytes;
    }

    for (size_t off = 0u; off < subpacket_bytes; off += chunk) {
        const size_t len = (subpacket_bytes - off < chunk) ? (subpacket_bytes - off) : chunk;
        for (uint32_t row = 1u; row < plan.r; ++row) {
            accumulate_row_natural_f2(plan, kt, shards, none_erased, row,
                                      subpacket_bytes, off, len, false, buf);
            for (uint32_t u = 1u; u < 257u; ++u) {
                if (memcmp(buf + static_cast<size_t>(u) * len, buf, len) != 0) {
                    return LYNX_INTEGRITY_FAILURE;
                }
            }
        }
    }
    return LYNX_SUCCESS;
}

void eval_coeff_4369(const F2Plan&                     plan,
                     const lynx_internal::KernelTable& kt,
                     const uint8_t* const*             shards,
                     const uint32_t*                   shifts,
                     uint32_t                          dst_u,
                     size_t                            subpacket_bytes,
                     size_t                            off,
                     size_t                            len,
                     uint8_t*                          out) noexcept {
    const uint8_t* srcs[kXorBatchMax];
    bool acc = false;
    uint32_t b_cnt = 0u;
    for (uint32_t j = 0u; j < plan.n; ++j) {
        const uint32_t sh = shifts[j];
        const uint32_t u = (dst_u >= sh) ? (dst_u - sh) : (dst_u + 4369u - sh);
        if (u < 4096u) {
            srcs[b_cnt++] = shards[j] + static_cast<size_t>(u) * subpacket_bytes + off;
            if (b_cnt == kXorBatchMax) {
                kt.xor_multi_region(out, srcs, b_cnt, len, acc);
                acc = true;
                b_cnt = 0u;
            }
        }
    }
    if (b_cnt > 0u) {
        xor_streams_into(kt, out, srcs, b_cnt, len, acc);
        acc = true;
    }
    if (!acc) {
        memset(out, 0, len);
    }
}

LynxResult verify_rows_4369(const F2Plan&                     plan,
                            const lynx_internal::KernelTable& kt,
                            const uint8_t* const*             shards,
                            size_t                            subpacket_bytes,
                            void*                             ws,
                            size_t                            ws_bytes) noexcept {
    const uint32_t rem_rows = plan.r - 1u;
    if (ws != nullptr && ws_bytes >= 4369u * 32u) {
        alignas(64) uint8_t row_xor[512u];
        size_t chunk = 0u;
        uint32_t B = 1u;
        if (rem_rows >= 2u && subpacket_bytes > 0u &&
            ws_bytes / 4369u >= 2u * subpacket_bytes) {
            chunk = subpacket_bytes;
            const size_t row_bytes_full = 4369u * subpacket_bytes;
            const size_t stripe_bytes = static_cast<size_t>(plan.n) * 4096u * subpacket_bytes;
            uint32_t max_b = 5u;
            // When the entire stripe already fits in L3 (<= 24 MiB) and 1 row > 128 KiB,
            // keep B = 1 so the single 273 KiB row buffer stays 100% L2-hot with 8-way bp8!
            if (stripe_bytes <= size_t{24u * 1024u * 1024u} && row_bytes_full > size_t{131072u}) {
                max_b = 1u;
            }
            const size_t fit = ws_bytes / row_bytes_full;
            B = static_cast<uint32_t>((fit < rem_rows) ? fit : rem_rows);
            if (B > max_b) B = max_b;
        } else if (rem_rows >= 2u && ws_bytes >= 2u * 4369u * 64u) {
            static constexpr size_t kVCs[3] = {256u, 128u, 64u};
            for (uint32_t ci = 0u; ci < 3u; ++ci) {
                const size_t ch = (kVCs[ci] < subpacket_bytes) ? kVCs[ci] : subpacket_bytes;
                const size_t fit = ws_bytes / (4369u * ch);
                if (fit >= 4u || (ci == 2u && fit >= 2u)) {
                    chunk = ch;
                    B = static_cast<uint32_t>((fit < rem_rows) ? fit : rem_rows);
                    if (B > 5u) B = 5u;
                    break;
                }
            }
        }
        if (B >= 2u && chunk > 0u) {
            uint8_t* buf = static_cast<uint8_t*>(ws);
            for (size_t off = 0u; off < subpacket_bytes; off += chunk) {
                const size_t len = (subpacket_bytes - off < chunk) ? (subpacket_bytes - off) : chunk;
                const size_t row_bytes = 4369u * len;
                for (uint32_t r0 = 1u; r0 < plan.r; r0 += B) {
                    const uint32_t cur_b = (plan.r - r0 < B) ? (plan.r - r0) : B;
                    accumulate_rows_natural_multi_f2(plan, kt, shards, nullptr, r0, cur_b,
                                                     subpacket_bytes, off, len, buf);
                    for (uint32_t b = 0u; b < cur_b; ++b) {
                        if (!check_crt_zero_4369(buf + static_cast<size_t>(b) * row_bytes, len, row_xor)) {
                            return LYNX_INTEGRITY_FAILURE;
                        }
                    }
                }
            }
            return LYNX_SUCCESS;
        }

        uint8_t none_erased[kMaxNodes];
        memset(none_erased, 0, sizeof(none_erased));
        uint8_t* buf = static_cast<uint8_t*>(ws);
        chunk = ws_bytes / 4369u;
        if (chunk > subpacket_bytes) chunk = subpacket_bytes;
        if (chunk > 512u) chunk = 512u;

        for (size_t off = 0u; off < subpacket_bytes; off += chunk) {
            const size_t len = (subpacket_bytes - off < chunk) ? (subpacket_bytes - off) : chunk;
            for (uint32_t row = 1u; row < plan.r; ++row) {
                accumulate_row_natural_f2(plan, kt, shards, none_erased, row,
                                          subpacket_bytes, off, len, false, buf);
                if (!check_crt_zero_4369(buf, len, row_xor)) {
                    return LYNX_INTEGRITY_FAILURE;
                }
            }
        }
        return LYNX_SUCCESS;
    }

    static constexpr size_t kChunk = 256u;
    alignas(64) uint8_t row0[17u * kChunk];
    alignas(64) uint8_t a_0j[kChunk];
    alignas(64) uint8_t a_ij[kChunk];
    uint32_t shifts[kMaxNodes];

    for (size_t off = 0u; off < subpacket_bytes; off += kChunk) {
        const size_t len = (subpacket_bytes - off < kChunk) ? (subpacket_bytes - off) : kChunk;
        for (uint32_t row = 1u; row < plan.r; ++row) {
            for (uint32_t j = 0u; j < plan.n; ++j) {
                shifts[j] = (row * j) % 4369u;
            }
            eval_coeff_4369(plan, kt, shards, shifts, 0u, subpacket_bytes, off, len, row0);
            for (uint32_t i17 = 1u; i17 < 17u; ++i17) {
                uint8_t* dst = row0 + static_cast<size_t>(i17) * kChunk;
                eval_coeff_4369(plan, kt, shards, shifts, (2313u * i17) % 4369u,
                                subpacket_bytes, off, len, dst);
                kt.xor_acc(dst, row0, len);
            }
            for (uint32_t i257 = 1u; i257 < 257u; ++i257) {
                const uint32_t idx_0j = (2057u * i257) % 4369u;
                eval_coeff_4369(plan, kt, shards, shifts, idx_0j, subpacket_bytes, off, len, a_0j);
                for (uint32_t i17 = 1u; i17 < 17u; ++i17) {
                    const uint32_t idx_i0 = (2313u * i17) % 4369u;
                    const uint32_t idx_ij = (idx_i0 + idx_0j >= 4369u)
                                                ? (idx_i0 + idx_0j - 4369u)
                                                : (idx_i0 + idx_0j);
                    eval_coeff_4369(plan, kt, shards, shifts, idx_ij, subpacket_bytes, off, len, a_ij);
                    kt.xor_acc(a_ij, a_0j, len);
                    if (memcmp(a_ij, row0 + static_cast<size_t>(i17) * kChunk, len) != 0) {
                        return LYNX_INTEGRITY_FAILURE;
                    }
                }
            }
        }
    }
    return LYNX_SUCCESS;
}

// ============================================================================
// Ultra-Fast Single-Node Direct Sub-K Repair (Shared Core for 255, 257, 4369)
// ============================================================================

inline const uint8_t* repair_helper_ptr(const uint8_t* const*        shards,
                                        const uint8_t* const* const* helper_subpkts,
                                        uint32_t                     j,
                                        uint32_t                     u,
                                        size_t                       subpacket_bytes,
                                        size_t                       off) noexcept {
    return (shards != nullptr)
               ? (shards[j] + static_cast<size_t>(u) * subpacket_bytes + off)
               : (helper_subpkts[j][u] + off);
}

LYNX_NOINLINE LynxResult repair_single_257(const F2Plan&                     plan,
                             const lynx_internal::KernelTable& kt,
                             uint32_t                          target,
                             const uint8_t* const*             shards,
                             const uint8_t* const* const*      helper_subpkts,
                             uint8_t*                          target_out,
                             size_t                            subpacket_bytes,
                             uint64_t*                         out_subpackets_read) noexcept {
    uint32_t h_idx[kMaxNodes];
    uint32_t h_d[kMaxNodes];
    uint32_t h_cnt = 0u;
    uint64_t total_read = 0u;
    if (out_subpackets_read != nullptr) {
        uint8_t mask[256];
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (j == target) continue;
            uint32_t c = 0u;
            (void)f2_single_repair_helper_mask(plan, target, j, mask, &c);
            total_read += c;
        }
    }
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) continue;
        h_idx[h_cnt] = j;
        h_d[h_cnt] = (j + 257u - target) % 257u;
        ++h_cnt;
    }

    static constexpr size_t kTile = 4096u;
    alignas(64) uint8_t s256_acc[kTile];
    const uint8_t* srcs[kXorBatchMax];

    for (size_t off = 0u; off < subpacket_bytes; off += kTile) {
        const size_t len = (subpacket_bytes - off < kTile) ? (subpacket_bytes - off) : kTile;

        bool s256_acc_init = false;
        for (uint32_t hi = 0u; hi < h_cnt; hi += kXorBatchMax) {
            const uint32_t lim = (h_cnt - hi < kXorBatchMax) ? (h_cnt - hi) : kXorBatchMax;
            for (uint32_t bi = 0u; bi < lim; ++bi) {
                const uint32_t j = h_idx[hi + bi];
                const uint32_t a = 256u - h_d[hi + bi];
                srcs[bi] = repair_helper_ptr(shards, helper_subpkts, j, a, subpacket_bytes, off);
            }
            xor_streams_into(kt, s256_acc, srcs, lim, len, s256_acc_init);
            s256_acc_init = true;
        }
        if (!s256_acc_init) {
            memset(s256_acc, 0, len);
        }

        for (uint32_t b = 0u; b < 256u; ++b) {
            uint8_t* dst = target_out + static_cast<size_t>(b) * subpacket_bytes + off;
            if (!bit_test(plan.is_qr257_bits, b + 1u)) {
                bool acc = false;
                for (uint32_t hi = 0u; hi < h_cnt; hi += kXorBatchMax) {
                    const uint32_t lim = (h_cnt - hi < kXorBatchMax) ? (h_cnt - hi) : kXorBatchMax;
                    for (uint32_t bi = 0u; bi < lim; ++bi) {
                        srcs[bi] = repair_helper_ptr(shards, helper_subpkts,
                                                     h_idx[hi + bi], b, subpacket_bytes, off);
                    }
                    xor_streams_into(kt, dst, srcs, lim, len, acc);
                    acc = true;
                }
                if (!acc) {
                    memset(dst, 0, len);
                }
            } else {
                bool acc = false;
                uint32_t b_cnt = 0u;
                srcs[b_cnt++] = s256_acc;
                for (uint32_t hi = 0u; hi < h_cnt; ++hi) {
                    const uint32_t d = h_d[hi];
                    const uint32_t a = (b >= d) ? (b - d) : (b + 257u - d);
                    if (a < 256u) {
                        srcs[b_cnt++] = repair_helper_ptr(shards, helper_subpkts,
                                                          h_idx[hi], a, subpacket_bytes, off);
                        if (b_cnt == kXorBatchMax) {
                            kt.xor_multi_region(dst, srcs, b_cnt, len, acc);
                            acc = true;
                            b_cnt = 0u;
                        }
                    }
                }
                if (b_cnt > 0u) {
                    xor_streams_into(kt, dst, srcs, b_cnt, len, acc);
                }
            }
        }
    }

    if (out_subpackets_read != nullptr) {
        *out_subpackets_read = total_read;
    }
    return LYNX_SUCCESS;
}

// Kept noinline so `val_buf[274 * 32]` does not stack onto repair_single_4369's pointer tables!
LYNX_NOINLINE void crt4369_reduce_m_slots(const uint8_t* s_raw,
                                          uint32_t       target,
                                          uint32_t       max_a,
                                          size_t         subpacket_bytes,
                                          size_t         off,
                                          size_t         len,
                                          uint8_t*       target_out) noexcept {
    static constexpr size_t kValTile = 32u;
    alignas(64) uint8_t val_buf[274u * kValTile];
    alignas(64) uint8_t tmp_out[kValTile];

    for (size_t sub_off = 0u; sub_off < len; sub_off += kValTile) {
        const size_t slen = (len - sub_off < kValTile) ? (len - sub_off) : kValTile;
        memset(val_buf, 0, slen);
        for (uint32_t e = 0u; e < 273u; ++e) {
            const uint32_t par = kF2Tbl.crt4369_edge_par[e];
            const uint32_t ch  = kF2Tbl.crt4369_edge_ch[e];
            const uint32_t u   = kF2Tbl.crt4369_edge_u[e];
            const uint8_t* pu  = s_raw + static_cast<size_t>(u) * len + sub_off;
            if (par == 0u) {
                memcpy(val_buf + static_cast<size_t>(ch) * kValTile, pu, slen);
            } else {
                xor_diff_small(val_buf + static_cast<size_t>(par) * kValTile,
                               pu,
                               val_buf + static_cast<size_t>(ch) * kValTile,
                               slen);
            }
        }
        uint32_t r17  = target % 17u;
        uint32_t r257 = target % 257u;
        for (uint32_t a = 0u; a <= max_a; ++a) {
            const uint32_t u = target + 2u * a;
            const uint8_t* pu = s_raw + static_cast<size_t>(u) * len + sub_off;
            uint8_t* dst = target_out + static_cast<size_t>(u) * subpacket_bytes + off + sub_off;
            if (r17 == 0u) {
                xor_diff_small(pu, val_buf + static_cast<size_t>(17u + r257) * kValTile, dst, slen);
            } else {
                xor_diff_small(pu, val_buf + static_cast<size_t>(r17) * kValTile, tmp_out, slen);
                xor_diff_small(tmp_out, val_buf + static_cast<size_t>(17u + r257) * kValTile, dst, slen);
            }
            r17 += 2u;  if (r17 >= 17u)   r17 -= 17u;
            r257 += 2u; if (r257 >= 257u) r257 -= 257u;
        }
    }
}

LYNX_NOINLINE LynxResult repair_single_4369(const F2Plan&                     plan,
                              const lynx_internal::KernelTable& kt,
                              uint32_t                          target,
                              const uint8_t* const*             shards,
                              const uint8_t* const* const*      helper_subpkts,
                              const uint8_t* const*             whole_shards,
                              uint8_t*                          target_out,
                              size_t                            subpacket_bytes,
                              void*                             ws,
                              size_t                            ws_bytes,
                              uint64_t*                         out_subpackets_read) noexcept {
    const uint32_t max_a = (4095u - (plan.n - 1u)) / 2u;
    const uint32_t m_end = target + 2u * max_a;
    uint32_t h_idx[kMaxNodes];
    uint32_t h_d[kMaxNodes];
    uint8_t  h_same[kMaxNodes];
    const uint8_t* h_contig_base[kMaxNodes];
    uint32_t h_cnt = 0u;
    uint64_t total_read = 0u;

    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) continue;
        const uint8_t same_par = (((j ^ target) & 1u) == 0u) ? 1u : 0u;
        h_idx[h_cnt]  = j;
        h_d[h_cnt]    = (j + 4369u - target) % 4369u;
        h_same[h_cnt] = same_par;
        // Strict C++20 provenance: ONLY treat a helper as a contiguous `[0, shard_bytes)` object
        // when the caller explicitly passes it via `shards[j]` or `whole_shards[j]`.
        const uint8_t* cbase = nullptr;
        if (shards != nullptr) {
            cbase = shards[j];
        } else if (same_par != 0u && whole_shards != nullptr && whole_shards[j] != nullptr) {
            cbase = whole_shards[j];
        }
        h_contig_base[h_cnt] = cbase;
        ++h_cnt;
        total_read += (same_par != 0u) ? 4096u : (4096u - (max_a + 1u));
    }

    uint8_t* s_raw = static_cast<uint8_t*>(ws);
    const size_t shard_bytes = static_cast<size_t>(4096u) * subpacket_bytes;

    // 1. Pre-accumulate ALL contiguous same-parity helpers into target_out ONCE via 16-way
    //    xor_multi_region over full shard_bytes (works for ANY subpacket_bytes, 0 M-slot issue
    //    since M slots are overwritten in Step 3!).
    {
        const uint8_t* same_batch[kXorBatchMax];
        uint32_t sb_cnt = 0u;
        bool target_init = false;
        for (uint32_t hi = 0u; hi < h_cnt; ++hi) {
            if (h_same[hi] != 0u && h_contig_base[hi] != nullptr) {
                same_batch[sb_cnt++] = h_contig_base[hi];
                if (sb_cnt == kXorBatchMax) {
                    kt.xor_multi_region(target_out, same_batch, sb_cnt, shard_bytes, target_init);
                    target_init = true;
                    sb_cnt = 0u;
                }
            }
        }
        if (sb_cnt > 0u) {
            xor_streams_into(kt, target_out, same_batch, sb_cnt, shard_bytes, target_init);
            target_init = true;
        }
        if (!target_init) {
            memset(target_out, 0, shard_bytes);
        }
    }

    // Dynamically widen strip chunk when caller passes larger ws (e.g. decode!).
    size_t chunk = ws_bytes / 4369u;
    if (chunk > subpacket_bytes) chunk = subpacket_bytes;
    if (chunk > 512u) chunk = 512u;
    if (chunk < kF2RepairChunk4369) chunk = kF2RepairChunk4369;

    for (size_t off = 0u; off < subpacket_bytes; off += chunk) {
        const size_t len = (subpacket_bytes - off < chunk) ? (subpacket_bytes - off) : chunk;
        bool s_raw_inited = false;

        if (len == subpacket_bytes && kt.isa != LYNX_ISA_SCALAR) {
            const uint8_t* cbase_node[kMaxNodes] = {};
            uint32_t same_j[kMaxNodes];
            uint32_t same_d[kMaxNodes];
            uint32_t s_cnt = 0u;
            uint32_t opp_j[kMaxNodes];
            uint32_t opp_d[kMaxNodes];
            uint32_t o_cnt = 0u;

            for (uint32_t hi = 0u; hi < h_cnt; ++hi) {
                const uint32_t j = h_idx[hi];
                const uint8_t* cbase = h_contig_base[hi];
                if (cbase != nullptr) {
                    cbase_node[j] = cbase;
                    if (h_same[hi] != 0u) {
                        same_j[s_cnt] = j;
                        same_d[s_cnt] = h_d[hi];
                        ++s_cnt;
                    } else {
                        opp_j[o_cnt] = j;
                        opp_d[o_cnt] = h_d[hi];
                        ++o_cnt;
                    }
                }
            }

            // (a) Contiguous same-parity helpers -> s_raw via 8-way bp8 (8x fewer RMWs!).
            for (uint32_t ai = 0u; ai < s_cnt; ai += 8u) {
                const uint32_t lim = (s_cnt - ai < 8u) ? (s_cnt - ai) : 8u;
                accumulate_batch_bp8(kt, cbase_node, same_j + ai, same_d + ai, lim,
                                     4369u, 4096u, subpacket_bytes, s_raw, s_raw_inited);
                s_raw_inited = true;
            }
            if (!s_raw_inited) {
                memset(s_raw, 0, static_cast<size_t>(4369u) * len);
                s_raw_inited = true;
            }

            // (b) Contiguous opposite-parity helpers: contiguous [0, target) & (m_end, 4096) +
            //     8-way SIMD xor_multi_region on stride-2 middle for BOTH target_out AND s_raw!
            if (o_cnt > 0u) {
                const uint8_t* srcs[kXorBatchMax];
                if (target > 0u) {
                    const size_t head_bytes = static_cast<size_t>(target) * subpacket_bytes;
                    for (uint32_t ai = 0u; ai < o_cnt; ai += kXorBatchMax) {
                        const uint32_t lim = (o_cnt - ai < kXorBatchMax) ? (o_cnt - ai) : kXorBatchMax;
                        for (uint32_t bi = 0u; bi < lim; ++bi) {
                            srcs[bi] = cbase_node[opp_j[ai + bi]];
                        }
                        xor_streams_into(kt, target_out, srcs, lim, head_bytes, true);
                    }
                    for (uint32_t ai = 0u; ai < o_cnt; ai += 8u) {
                        const uint32_t lim = (o_cnt - ai < 8u) ? (o_cnt - ai) : 8u;
                        accumulate_batch_bp8(kt, cbase_node, opp_j + ai, opp_d + ai, lim,
                                             4369u, target, subpacket_bytes, s_raw, true);
                    }
                }
                if (m_end + 1u < 4096u) {
                    const uint32_t tail_n = 4095u - m_end;
                    const size_t tail_off = static_cast<size_t>(m_end + 1u) * subpacket_bytes;
                    const size_t tail_bytes = static_cast<size_t>(tail_n) * subpacket_bytes;
                    const uint8_t* tail_node[kMaxNodes] = {};
                    uint32_t tail_d[kMaxNodes];
                    for (uint32_t oi = 0u; oi < o_cnt; ++oi) {
                        tail_node[opp_j[oi]] = cbase_node[opp_j[oi]] + tail_off;
                        tail_d[oi] = (opp_d[oi] + m_end + 1u) % 4369u;
                    }
                    for (uint32_t ai = 0u; ai < o_cnt; ai += kXorBatchMax) {
                        const uint32_t lim = (o_cnt - ai < kXorBatchMax) ? (o_cnt - ai) : kXorBatchMax;
                        for (uint32_t bi = 0u; bi < lim; ++bi) {
                            srcs[bi] = tail_node[opp_j[ai + bi]];
                        }
                        xor_streams_into(kt, target_out + tail_off, srcs, lim, tail_bytes, true);
                    }
                    for (uint32_t ai = 0u; ai < o_cnt; ai += 8u) {
                        const uint32_t lim = (o_cnt - ai < 8u) ? (o_cnt - ai) : 8u;
                        accumulate_batch_bp8(kt, tail_node, opp_j + ai, tail_d + ai, lim,
                                             4369u, tail_n, subpacket_bytes, s_raw, true);
                    }
                }
                if (max_a > 0u) {
                    // For u = target + 1 + 2*a (0 <= a < max_a):
                    //   (u + d) % 4369 == j + 1 + 2*a < 4096 (ZERO wraparound for all j < n!).
                    const uint32_t span2 = 2u * (max_a - 1u);
                    for (uint32_t ai = 0u; ai < o_cnt; ai += 8u) {
                        const uint32_t lim = (o_cnt - ai < 8u) ? (o_cnt - ai) : 8u;
                        for (uint32_t a = 0u; a < max_a; ++a) {
                            const uint32_t u = target + 1u + 2u * a;
                            const size_t uoff = static_cast<size_t>(u) * subpacket_bytes;
                            for (uint32_t bi = 0u; bi < lim; ++bi) {
                                srcs[bi] = cbase_node[opp_j[ai + bi]] + uoff;
                            }
                            xor_streams_into(kt, target_out + uoff, srcs, lim, subpacket_bytes, true);
                        }
                        const uint32_t v_min = opp_j[ai] + 1u;
                        const uint32_t v_max = opp_j[ai + lim - 1u] + 1u + span2;
                        for (uint32_t v = v_min; v <= v_max; v += 2u) {
                            uint32_t sc = 0u;
                            for (uint32_t bi = 0u; bi < lim; ++bi) {
                                const uint32_t jb = opp_j[ai + bi];
                                if (v >= jb + 1u && v <= jb + 1u + span2) {
                                    const uint32_t u = target + (v - jb);
                                    srcs[sc++] = cbase_node[jb] + static_cast<size_t>(u) * subpacket_bytes;
                                }
                            }
                            if (sc > 0u) {
                                xor_streams_into(kt, s_raw + static_cast<size_t>(v) * subpacket_bytes,
                                                 srcs, sc, subpacket_bytes, true);
                            }
                        }
                    }
                }
            }
        } else {
            memset(s_raw, 0, static_cast<size_t>(4369u) * len);
        }

        for (uint32_t hi = 0u; hi < h_cnt; ++hi) {
            const uint32_t j = h_idx[hi];
            const uint32_t d = h_d[hi];
            const uint8_t same = h_same[hi];
            const uint8_t* cbase = h_contig_base[hi];
            if (s_raw_inited && cbase != nullptr) {
                continue;
            }

            if (same != 0u && cbase != nullptr) {
                // target_out ALREADY accumulated above! Only update s_raw:
                if (len == subpacket_bytes) {
                    const uint32_t n1 = (4096u <= 4369u - d) ? 4096u : (4369u - d);
                    kt.xor_acc(s_raw + static_cast<size_t>(d) * len,
                               cbase, static_cast<size_t>(n1) * len);
                    if (n1 < 4096u) {
                        kt.xor_acc(s_raw,
                                   cbase + static_cast<size_t>(n1) * len,
                                   static_cast<size_t>(4096u - n1) * len);
                    }
                } else if (len <= 64u) {
                    const uint8_t* sbase = cbase + off;
                    uint32_t du = d;
                    for (uint32_t u = 0u; u < 4096u; ++u) {
                        xor_acc_small(s_raw + static_cast<size_t>(du) * len,
                                      sbase + static_cast<size_t>(u) * subpacket_bytes, len);
                        if (++du == 4369u) du = 0u;
                    }
                } else {
                    const uint8_t* sbase = cbase + off;
                    uint32_t du = d;
                    for (uint32_t u = 0u; u < 4096u; ++u) {
                        kt.xor_acc(s_raw + static_cast<size_t>(du) * len,
                                   sbase + static_cast<size_t>(u) * subpacket_bytes, len);
                        if (++du == 4369u) du = 0u;
                    }
                }
            } else {
                // Opposite-parity (or non-contiguous same-parity) helper:
                auto accum_u = [&](uint32_t u, bool update_tgt) noexcept {
                    const uint8_t* src = (cbase != nullptr)
                                             ? (cbase + static_cast<size_t>(u) * subpacket_bytes + off)
                                             : (helper_subpkts[j][u] + off);
                    const uint32_t du = (u + d >= 4369u) ? (u + d - 4369u) : (u + d);
                    if (len <= 64u) {
                        if (update_tgt) {
                            xor_acc_small(target_out + static_cast<size_t>(u) * subpacket_bytes + off, src, len);
                        }
                        xor_acc_small(s_raw + static_cast<size_t>(du) * len, src, len);
                    } else {
                        if (update_tgt) {
                            kt.xor_acc(target_out + static_cast<size_t>(u) * subpacket_bytes + off, src, len);
                        }
                        kt.xor_acc(s_raw + static_cast<size_t>(du) * len, src, len);
                    }
                };
                for (uint32_t u = 0u; u < target; ++u) {
                    accum_u(u, true);
                }
                if (same == 0u) {
                    for (uint32_t u = target + 1u; u <= m_end; u += 2u) {
                        accum_u(u, true);
                    }
                } else {
                    for (uint32_t u = target; u <= m_end; ++u) {
                        const bool in_m = (((u - target) & 1u) == 0u);
                        accum_u(u, !in_m);
                    }
                }
                for (uint32_t u = m_end + 1u; u < 4096u; ++u) {
                    accum_u(u, true);
                }
            }
        }

        // 273-edge CRT spanning-tree reduction ONLY for the (max_a + 1 <= 2,048) M slots.
        crt4369_reduce_m_slots(s_raw, target, max_a, subpacket_bytes, off, len, target_out);
    }

    if (out_subpackets_read != nullptr) {
        *out_subpackets_read = total_read;
    }
    return LYNX_SUCCESS;
}

LYNX_NOINLINE LynxResult repair_single_255(const F2Plan&                     plan,
                             const lynx_internal::KernelTable& kt,
                             uint32_t                          target,
                             const uint8_t* const*             shards,
                             const uint8_t* const* const*      helper_subpkts,
                             uint8_t*                          target_out,
                             size_t                            subpacket_bytes,
                             void*                             ws,
                             size_t                            ws_bytes,
                             uint64_t*                         out_subpackets_read) noexcept {
    uint8_t in_m[128];
    memset(in_m, 0, sizeof(in_m));
    for (uint32_t a = 0u; a < 8u; ++a) {
        for (uint32_t b = 0u; b < 8u; ++b) {
            in_m[15u * a + b] = 1u;
        }
    }

    uint32_t h_idx[kMaxNodes];
    uint32_t h_shift[kMaxNodes];
    uint64_t h_mask_lo[kMaxNodes];
    uint64_t h_mask_hi[kMaxNodes];
    uint32_t h_cnt = 0u;
    uint64_t total_read = 0u;
    uint8_t  mask_tmp[128];
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) continue;
        uint32_t c = 0u;
        (void)f2_single_repair_helper_mask(plan, target, j, mask_tmp, &c);
        total_read += c;
        uint64_t lo = 0u;
        uint64_t hi = 0u;
        for (uint32_t u = 0u; u < 64u; ++u) {
            if (mask_tmp[u] != 0u) lo |= (uint64_t{1u} << u);
            if (mask_tmp[64u + u] != 0u) hi |= (uint64_t{1u} << u);
        }
        h_idx[h_cnt]     = j;
        h_shift[h_cnt]   = (15u * ((j + 255u - target) % 255u)) % 255u;
        h_mask_lo[h_cnt] = lo;
        h_mask_hi[h_cnt] = hi;
        ++h_cnt;
    }

    uint64_t m_fused[64][4];
    for (uint32_t r = 0u; r < 64u; ++r) {
        const uint64_t t_lo = plan.p255_tb_inv_lo[r];
        const uint64_t t_hi = plan.p255_tb_inv_hi[r];
        m_fused[r][0] = t_lo;
        m_fused[r][1] = t_hi;
        uint64_t w2 = 0u;
        uint64_t w3 = 0u;
        for (uint32_t col = 0u; col < 127u; ++col) {
            const uint32_t bit = parity64((t_lo & kF2Tbl.r255_col_lo[col]) ^
                                          (t_hi & kF2Tbl.r255_col_hi[col]));
            if (bit != 0u) {
                if (col < 64u) w2 |= (uint64_t{1u} << col);
                else           w3 |= (uint64_t{1u} << (col - 64u));
            }
        }
        m_fused[r][2] = w2;
        m_fused[r][3] = w3;
    }

    size_t chunk = ws_bytes / 255u;
    if (chunk > subpacket_bytes) chunk = subpacket_bytes;
    if (chunk > 1024u) chunk = 1024u;
    if (chunk < kF2RepairChunk255) chunk = kF2RepairChunk255;

    uint8_t* s_raw = static_cast<uint8_t*>(ws);
    const uint8_t* srcs[kXorBatchMax];

    // Strip-chunked accumulation into target_out & s_raw (16-helper L2-batched on SIMD, j-outer on SCALAR).
    for (size_t off = 0u; off < subpacket_bytes; off += chunk) {
        const size_t len = (subpacket_bytes - off < chunk) ? (subpacket_bytes - off) : chunk;

        if (kt.isa != LYNX_ISA_SCALAR) {
            uint8_t tgt_init[128] = {};
            uint8_t sr_init[255]  = {};
            // 16-helper L2-resident batching: chunks up to 16 helpers * 128 * len (<= 2 MiB; <= 768 KiB at S=64K)
            // while cutting target_out & s_raw RMW traffic and dispatch calls by up to 16x!
            for (uint32_t ai = 0u; ai < h_cnt; ai += kXorBatchMax) {
                const uint32_t lim = (h_cnt - ai < kXorBatchMax) ? (h_cnt - ai) : kXorBatchMax;
                for (uint32_t u = 0u; u < 128u; ++u) {
                    if (in_m[u] != 0u) continue;
                    const uint64_t bit = uint64_t{1u} << (u & 63u);
                    uint32_t sc = 0u;
                    for (uint32_t bi = 0u; bi < lim; ++bi) {
                        const uint32_t hi = ai + bi;
                        const uint64_t mw = (u < 64u) ? h_mask_lo[hi] : h_mask_hi[hi];
                        if ((mw & bit) != 0u) {
                            srcs[sc++] = repair_helper_ptr(shards, helper_subpkts,
                                                           h_idx[hi], u, subpacket_bytes, off);
                        }
                    }
                    if (sc > 0u) {
                        xor_streams_into(kt, target_out + static_cast<size_t>(u) * subpacket_bytes + off,
                                         srcs, sc, len, tgt_init[u] != 0u);
                        tgt_init[u] = 1u;
                    }
                }
                for (uint32_t du = 0u; du < 255u; ++du) {
                    uint32_t sc = 0u;
                    for (uint32_t bi = 0u; bi < lim; ++bi) {
                        const uint32_t hi = ai + bi;
                        const uint32_t sh = h_shift[hi];
                        const uint32_t u = (du >= sh) ? (du - sh) : (du + 255u - sh);
                        if (u < 128u) {
                            const uint64_t mw = (u < 64u) ? h_mask_lo[hi] : h_mask_hi[hi];
                            if (((mw >> (u & 63u)) & uint64_t{1u}) != 0u) {
                                srcs[sc++] = repair_helper_ptr(shards, helper_subpkts,
                                                               h_idx[hi], u, subpacket_bytes, off);
                            }
                        }
                    }
                    if (sc > 0u) {
                        xor_streams_into(kt, s_raw + static_cast<size_t>(du) * len,
                                         srcs, sc, len, sr_init[du] != 0u);
                        sr_init[du] = 1u;
                    }
                }
            }
            for (uint32_t u = 0u; u < 128u; ++u) {
                if (in_m[u] == 0u && tgt_init[u] == 0u) {
                    memset(target_out + static_cast<size_t>(u) * subpacket_bytes + off, 0, len);
                }
            }
            for (uint32_t du = 0u; du < 255u; ++du) {
                if (sr_init[du] == 0u) {
                    memset(s_raw + static_cast<size_t>(du) * len, 0, len);
                }
            }
        } else {
            for (uint32_t u = 0u; u < 128u; ++u) {
                if (in_m[u] == 0u) {
                    memset(target_out + static_cast<size_t>(u) * subpacket_bytes + off, 0, len);
                }
            }
            memset(s_raw, 0, 255u * len);

            for (uint32_t hi = 0u; hi < h_cnt; ++hi) {
                const uint32_t j = h_idx[hi];
                const uint32_t sh = h_shift[hi];
                const uint64_t mlo = h_mask_lo[hi];
                const uint64_t mhi = h_mask_hi[hi];
                for (uint32_t u = 0u; u < 128u; ++u) {
                    const uint64_t mw = (u < 64u) ? mlo : mhi;
                    if (((mw >> (u & 63u)) & uint64_t{1u}) == 0u) {
                        continue;
                    }
                    const uint8_t* src = repair_helper_ptr(shards, helper_subpkts,
                                                           j, u, subpacket_bytes, off);
                    if (in_m[u] == 0u) {
                        kt.xor_acc(target_out + static_cast<size_t>(u) * subpacket_bytes + off, src, len);
                    }
                    const uint32_t du = (u + sh >= 255u) ? (u + sh - 255u) : (u + sh);
                    kt.xor_acc(s_raw + static_cast<size_t>(du) * len, src, len);
                }
            }
        }
        for (uint32_t c = 0u; c < 128u; ++c) {
            if (in_m[c] == 0u) {
                kt.xor_acc(s_raw + static_cast<size_t>(c) * len,
                           target_out + static_cast<size_t>(c) * subpacket_bytes + off,
                           len);
            }
        }

        for (uint32_t a = 0u; a < 8u; ++a) {
            for (uint32_t b = 0u; b < 8u; ++b) {
                const uint32_t row_idx = a * 8u + b;
                const uint32_t out_u   = 15u * a + b;
                uint8_t* dst = target_out + static_cast<size_t>(out_u) * subpacket_bytes + off;
                bool acc = false;
                uint32_t b_cnt = 0u;
                for (uint32_t w = 0u; w < 4u; ++w) {
                    const uint64_t bits = m_fused[row_idx][w];
                    if (bits == 0u) continue;
                    const uint32_t base = w * 64u;
                    const uint32_t lim = (w == 3u) ? 63u : 64u;
                    for (uint32_t bit = 0u; bit < lim; ++bit) {
                        if (((bits >> bit) & uint64_t{1u}) != 0u) {
                            srcs[b_cnt++] = s_raw + static_cast<size_t>(base + bit) * len;
                            if (b_cnt == kXorBatchMax) {
                                kt.xor_multi_region(dst, srcs, b_cnt, len, acc);
                                acc = true;
                                b_cnt = 0u;
                            }
                        }
                    }
                }
                if (b_cnt > 0u) {
                    xor_streams_into(kt, dst, srcs, b_cnt, len, acc);
                    acc = true;
                }
                if (!acc) {
                    memset(dst, 0, len);
                }
            }
        }
    }

    if (out_subpackets_read != nullptr) {
        *out_subpackets_read = total_read;
    }
    return LYNX_SUCCESS;
}

LynxResult f2_repair_single_core(const F2Plan&                     plan,
                                 const lynx_internal::KernelTable& kt,
                                 uint32_t                          target,
                                 const uint8_t* const*             shards,
                                 const uint8_t* const* const*      helper_subpkts,
                                 const uint8_t* const*             whole_shards,
                                 uint8_t*                          target_out,
                                 size_t                            subpacket_bytes,
                                 void*                             ws,
                                 size_t                            ws_bytes,
                                 uint64_t*                         out_subpackets_read) noexcept {
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, nullptr);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if ((plan.p == 255u && plan.r < 16u) || (plan.p != 255u && plan.r < 2u)) {
        return LYNX_UNSUPPORTED;
    }
    const size_t req = f2_simd_repair_ws_bytes(plan);
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (plan.p == 257u) {
        return repair_single_257(plan, kt, target, shards, helper_subpkts,
                                 target_out, subpacket_bytes, out_subpackets_read);
    }
    if (plan.p == 4369u) {
        return repair_single_4369(plan, kt, target, shards, helper_subpkts, whole_shards,
                                  target_out, subpacket_bytes, ws, ws_bytes, out_subpackets_read);
    }
    return repair_single_255(plan, kt, target, shards, helper_subpkts,
                             target_out, subpacket_bytes, ws, ws_bytes, out_subpackets_read);
}

} // namespace

// ============================================================================
// Frozen +0 B Workspace Queries
// ============================================================================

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

// ============================================================================
// Public Internal Entry Points (declared in cyclic_simd_internal.hpp)
// ============================================================================

LynxResult f2_encode_simd(const F2Plan&                     plan,
                          const lynx_internal::KernelTable& kt,
                          const uint8_t* const*             data_shards,
                          uint8_t* const*                   parity_shards,
                          size_t                            subpacket_bytes,
                          void*                             ws,
                          size_t                            ws_bytes) noexcept {
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, nullptr);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    const size_t req = f2_simd_encode_ws_bytes(plan);
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const uint8_t* all_shards[kMaxNodes];
    uint32_t parity_pos[kMaxParity];
    uint8_t  is_erased[kMaxNodes];
    memset(is_erased, 0, sizeof(is_erased));
    for (uint32_t j = 0u; j < plan.k; ++j) {
        all_shards[j] = data_shards[j];
    }
    for (uint32_t p = 0u; p < plan.r; ++p) {
        all_shards[plan.k + p] = parity_shards[p];
        parity_pos[p] = plan.k + p;
        is_erased[plan.k + p] = 1u;
    }

    F2SolveLayout lo{};
    if (!plan_f2_solve_layout(plan, plan.r, subpacket_bytes,
                              kt.isa == LYNX_ISA_SCALAR, true, ws, ws_bytes, &lo)) {
        return LYNX_INTERNAL_ERROR;
    }
    if (!init_f2_solve_inverses(plan, parity_pos, plan.r, &lo, ws)) {
        return LYNX_INTERNAL_ERROR;
    }

    if (plan.field_bits == 8u) {
        for (size_t off = 0u; off < subpacket_bytes; off += lo.chunk) {
            const size_t len = (subpacket_bytes - off < lo.chunk) ? (subpacket_bytes - off) : lo.chunk;
            solve_erasure_strip_f2(plan, kt, all_shards, is_erased, plan.r,
                                   subpacket_bytes, off, len, false, lo, parity_shards);
        }
    } else {
        const size_t even_bytes = subpacket_bytes & ~size_t{1u};
        for (size_t off = 0u; off < even_bytes; off += lo.chunk) {
            const size_t len = (even_bytes - off < lo.chunk) ? (even_bytes - off) : lo.chunk;
            solve_erasure_strip_f2(plan, kt, all_shards, is_erased, plan.r,
                                   subpacket_bytes, off, len, false, lo, parity_shards);
        }
        if ((subpacket_bytes & 1u) != 0u) {
            solve_erasure_strip_f2(plan, kt, all_shards, is_erased, plan.r,
                                   subpacket_bytes, even_bytes, 2u, true, lo, parity_shards);
        }
    }
    return LYNX_SUCCESS;
}

LynxResult f2_verify_simd(const F2Plan&                     plan,
                          const lynx_internal::KernelTable& kt,
                          const uint8_t* const*             shards,
                          size_t                            subpacket_bytes,
                          void*                             ws,
                          size_t                            ws_bytes) noexcept {
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, nullptr);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    const LynxResult r0 = verify_row0_streaming(plan, kt, shards, subpacket_bytes);
    if (r0 != LYNX_SUCCESS || plan.r <= 1u) {
        return r0;
    }
    if (plan.p == 255u) {
        return verify_rows_255(plan, kt, shards, subpacket_bytes, ws, ws_bytes);
    }
    if (plan.p == 257u) {
        return verify_rows_257(plan, kt, shards, subpacket_bytes, ws, ws_bytes);
    }
    return verify_rows_4369(plan, kt, shards, subpacket_bytes, ws, ws_bytes);
}

LynxResult f2_repair_single_subpackets_simd(const F2Plan&                     plan,
                                            const lynx_internal::KernelTable& kt,
                                            uint32_t                          target,
                                            const uint8_t* const* const*      helper_subpkts,
                                            uint8_t*                          target_out,
                                            size_t                            subpacket_bytes,
                                            void*                             ws,
                                            size_t                            ws_bytes,
                                            uint64_t*                         out_subpackets_read,
                                            const uint8_t* const*             whole_shards) noexcept {
    return f2_repair_single_core(plan, kt, target, nullptr, helper_subpkts, whole_shards,
                                 target_out, subpacket_bytes, ws, ws_bytes,
                                 out_subpackets_read);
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
    return f2_repair_single_core(plan, kt, target, shards, nullptr, nullptr,
                                 target_out, subpacket_bytes, ws, ws_bytes,
                                 out_subpackets_read);
}

LynxResult f2_decode_erasures_staged_simd(const F2Plan&                     plan,
                                          const lynx_internal::KernelTable& kt,
                                          const uint8_t* const*             shards,
                                          const uint32_t*                   erasure_pos,
                                          uint32_t                          erasure_count,
                                          size_t                            subpacket_bytes,
                                          uint8_t* const*                   staged_outs,
                                          void*                             ws,
                                          size_t                            ws_bytes,
                                          bool                              skip_final_verify) noexcept {
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, nullptr);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (erasure_count == 0u) {
        return skip_final_verify
                   ? LYNX_SUCCESS
                   : f2_verify_simd(plan, kt, shards, subpacket_bytes, ws, ws_bytes);
    }
    if (erasure_count > plan.r) {
        return LYNX_UNCORRECTABLE;
    }
    const size_t req = f2_simd_decode_ws_bytes(plan);
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const bool sub_k_ok = (plan.p == 255u) ? (plan.r >= 16u) : (plan.r >= 2u);
    if (erasure_count == 1u && sub_k_ok) {
        const LynxResult rr = f2_repair_single_simd(plan, kt, erasure_pos[0], shards,
                                                    staged_outs[0], subpacket_bytes,
                                                    ws, ws_bytes, nullptr);
        if (rr != LYNX_SUCCESS) {
            return rr;
        }
        if (skip_final_verify) {
            return LYNX_SUCCESS;
        }
        const uint8_t* cand[kMaxNodes];
        for (uint32_t j = 0u; j < plan.n; ++j) {
            cand[j] = shards[j];
        }
        cand[erasure_pos[0]] = staged_outs[0];
        return f2_verify_simd(plan, kt, cand, subpacket_bytes, ws, ws_bytes);
    }

    uint8_t is_erased[kMaxNodes];
    memset(is_erased, 0, sizeof(is_erased));
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        is_erased[erasure_pos[i]] = 1u;
    }

    F2SolveLayout lo{};
    if (!plan_f2_solve_layout(plan, erasure_count, subpacket_bytes,
                              kt.isa == LYNX_ISA_SCALAR, true, ws, ws_bytes, &lo)) {
        return LYNX_INTERNAL_ERROR;
    }
    if (!init_f2_solve_inverses(plan, erasure_pos, erasure_count, &lo, ws)) {
        return LYNX_INTERNAL_ERROR;
    }

    if (plan.field_bits == 8u) {
        for (size_t off = 0u; off < subpacket_bytes; off += lo.chunk) {
            const size_t len = (subpacket_bytes - off < lo.chunk) ? (subpacket_bytes - off) : lo.chunk;
            solve_erasure_strip_f2(plan, kt, shards, is_erased, erasure_count,
                                   subpacket_bytes, off, len, false, lo, staged_outs);
        }
    } else {
        const size_t even_bytes = subpacket_bytes & ~size_t{1u};
        for (size_t off = 0u; off < even_bytes; off += lo.chunk) {
            const size_t len = (even_bytes - off < lo.chunk) ? (even_bytes - off) : lo.chunk;
            solve_erasure_strip_f2(plan, kt, shards, is_erased, erasure_count,
                                   subpacket_bytes, off, len, false, lo, staged_outs);
        }
        if ((subpacket_bytes & 1u) != 0u) {
            solve_erasure_strip_f2(plan, kt, shards, is_erased, erasure_count,
                                   subpacket_bytes, even_bytes, 2u, true, lo, staged_outs);
        }
    }

    if (skip_final_verify) {
        return LYNX_SUCCESS;
    }

    const uint8_t* cand[kMaxNodes];
    for (uint32_t j = 0u; j < plan.n; ++j) {
        cand[j] = shards[j];
    }
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        cand[erasure_pos[i]] = staged_outs[i];
    }
    return f2_verify_simd(plan, kt, cand, subpacket_bytes, ws, ws_bytes);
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
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, nullptr);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    const size_t req = f2_simd_decode_ws_bytes(plan);
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    uint8_t is_erased[kMaxNodes];
    memset(is_erased, 0, sizeof(is_erased));
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        is_erased[erasure_pos[i]] = 1u;
    }

    uint8_t err_seen[kMaxNodes];
    memset(err_seen, 0, sizeof(err_seen));
    uint32_t local_err[kMaxParity];

    F2SolveLayout lo{};
    if (!plan_f2_solve_layout(plan, plan.r, subpacket_bytes,
                              kt.isa == LYNX_ISA_SCALAR, false, ws, ws_bytes, &lo)) {
        return LYNX_INTERNAL_ERROR;
    }

    const uint32_t p = plan.p;
    if (plan.field_bits == 8u) {
        uint8_t x_k[kMaxNodes];
        uint8_t s_k[kMaxParity];
        for (size_t off = 0u; off < subpacket_bytes; off += lo.chunk) {
            const size_t len = (subpacket_bytes - off < lo.chunk) ? (subpacket_bytes - off) : lo.chunk;
            compute_primitive_syndromes_f2(plan, kt, shards, is_erased, plan.r,
                                           subpacket_bytes, off, len, false, lo, nullptr);
            const size_t bin_bytes = static_cast<size_t>(plan.r) * len;
            for (uint32_t k_bin = 1u; k_bin < p; ++k_bin) {
                const uint32_t pidx = kF2Tbl.prim255_of_bin[k_bin];
                if (pidx == 0xFFu) continue;
                const uint8_t* bin_ptr = lo.spec_buf + static_cast<size_t>(pidx) * bin_bytes;
                if (is_all_zero(bin_ptr, bin_bytes)) continue;
                const uint8_t wk = gf8_pow(kGf8Gamma, k_bin);
                uint8_t cur_x = 1u;
                for (uint32_t j = 0u; j < plan.n; ++j) {
                    x_k[j] = cur_x;
                    cur_x = gf8_mul(cur_x, wk);
                }
                for (size_t b = 0u; b < len; ++b) {
                    bool nz_b = false;
                    for (uint32_t row = 0u; row < plan.r; ++row) {
                        const uint8_t sv = bin_ptr[static_cast<size_t>(row) * len + b];
                        s_k[row] = sv;
                        if (sv != 0u) nz_b = true;
                    }
                    if (!nz_b) continue;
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
                                   : ((even_bytes - off < lo.chunk) ? (even_bytes - off) : lo.chunk);
            const size_t half = len >> 1u;
            const size_t bin_bytes = static_cast<size_t>(plan.r) * len;

            compute_primitive_syndromes_f2(plan, kt, shards, is_erased, plan.r,
                                           subpacket_bytes, off, len, is_odd_tail, lo, nullptr);

            for (uint32_t k_bin = 1u; k_bin < p; ++k_bin) {
                if (!bit_test(plan.is_prim_bits, k_bin)) continue;
                const uint32_t pidx = (p == 257u)
                    ? (k_bin - 1u)
                    : (((k_bin % 17u) - 1u) * 256u + ((k_bin % 257u) - 1u));
                const uint8_t* bin_ptr = lo.spec_buf + static_cast<size_t>(pidx) * bin_bytes;
                if (is_all_zero(bin_ptr, bin_bytes)) continue;
                const uint16_t wk = gf16_pow(plan.omega, k_bin);
                uint16_t cur_x = 1u;
                for (uint32_t j = 0u; j < plan.n; ++j) {
                    x_k[j] = cur_x;
                    cur_x = gf16_mul(cur_x, wk);
                }
                for (size_t l = 0u; l < half; ++l) {
                    bool nz_l = false;
                    for (uint32_t row = 0u; row < plan.r; ++row) {
                        const uint8_t* rp = bin_ptr + static_cast<size_t>(row) * len;
                        const uint16_t sv = static_cast<uint16_t>(
                            static_cast<uint16_t>(rp[l]) |
                            (static_cast<uint16_t>(rp[half + l]) << 8u));
                        s_k[row] = sv;
                        if (sv != 0u) nz_l = true;
                    }
                    if (!nz_l) continue;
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
        if (f2_verify_simd(plan, kt, shards, subpacket_bytes, ws, ws_bytes) != LYNX_SUCCESS) {
            return LYNX_UNCORRECTABLE;
        }
        *out_union_count = 0u;
        *out_err_count = 0u;
        return LYNX_SUCCESS;
    }

    const LynxResult dec_r = f2_decode_erasures_staged_simd(
        plan, kt, shards, union_pos, union_count, subpacket_bytes,
        staged_pool, ws, ws_bytes, false);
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
