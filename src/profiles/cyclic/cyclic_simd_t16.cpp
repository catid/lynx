// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Track C1/Cycle-1 7-ISA SIMD Backend for Profile 230 (LYNX_PROFILE_TRANSPOSE_FLAT_T16).
//
// Strictly BASELINE TU (literal 0 SIMD, 0 .init_array, 0 COMDAT/weak FUNC, +0 B ws):
// - Encode fuses Step 3+4 via P[p][t] = Cp[p][t] ^ (z^-1 + z^-2)*Y0[t][p] ^ (1 + z^-2)*Y0[p][t],
//   writing Cp directly to parity_shards (0 Cp/Y buffers, 1x data read, 2 GF8 muls for all 256 cells).
// - Single & cross-group pair repair widen to 256-stripe (4 KiB AoS / 256 B = 4xZMM SoA) tiles with
//   exact 1-mul / 31-XOR telescoping gamma^-1 = (1+z)^-1 and batched SIMD 16-lane AoS<->SoA transpose.
// - Same-group pair & general e<=16 erasure decode use exact m=|G_E| group reduction (0 padding to 16),
//   Kronecker-collapsed m_sys assembly + SIMD-vectorized GF8 matrix inversion, fused V_E^-1*V_surv,
//   and 0-mul 4-bit XOR Zeta basis transforms (gp_inv == g_mat == Zeta_4).
// - 100% bit-exact against C0 scalar reference and frozen impulse golden parity SHA-256
//   (e73836351f0e6f23adcc07694e633e956afcbf946f8b801c1bf8ad2b15dcbb40).

#ifndef LYNX_ENFORCE_BASELINE_TU
#  define LYNX_ENFORCE_BASELINE_TU 1
#endif

#include "cyclic_simd_internal.hpp"

#include <string.h>

namespace lynx {
namespace cyclic {
namespace detail {

namespace {

// Preserved legacy workspace-sizing constants (+0 B workspace growth ABI guarantee).
static constexpr size_t kT16LegacyTileStripes = 32u;
static constexpr size_t kT16LegacyTileBytes   = kT16LegacyTileStripes * kT16SymbolBytes; // 512 B
static constexpr size_t kT16LegacySoaStride   = 64u;

[[maybe_unused]] static constexpr size_t kT16EncStripes        = 128u;  // 2,048 B AoS (1-pass 0-transpose native AoS!)
static constexpr size_t kT16RepStripes        = 256u;  // 4,096 B AoS (4xZMM)
static constexpr size_t kT16SameGrpStripes    = 256u;  // 4,096 B AoS (Y5 35-cell pruned native AoS!)
static constexpr size_t kT16VerStackStripes   = 4u;    // 64 B/row = 1xZMM 145-mul 0-transpose AoS stack verify (35 * 64 = 2,240 B total)

// ============================================================================
// Pure .rodata T4 Dyadic-Circulant Sparse Factorization of V_data (2.84x Fewer Muls!)
//   B_m[p][q] = h_m[p ^ q]  =>  T4 * B_m * T4 = I + N_m  (T4[i][j] = ((i & j) == i), T4^2 = I)
//   Y0 = (V_data * D) ^ D_xor = T4 * (sum_{m=0..3} N_m * (T4 * D_m))
//   Partitioning rows 1..15 into 5 AVX-512 4-row bands cuts 1,024 GF8 muls -> 360 muls!
// ============================================================================

constexpr uint8_t t16_gf8_mul_ce(uint8_t a, uint8_t b) noexcept {
    uint8_t r = 0u;
    for (int i = 0; i < 8; ++i) {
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

struct T16T4Table {
    uint8_t mA[4u * 4u];   // rows {1,2,4,8}, cols {0} x 4 blocks
    uint8_t mB[3u * 16u];  // rows {3,5,6},   cols {0,1,2,4} x 4 blocks
    uint8_t mC[3u * 20u];  // rows {9,10,12}, cols {0,1,2,4,8} x 4 blocks
    uint8_t mD[4u * 44u];  // rows {7,11,13,14}, cols {0,1,2,3,4,5,6,8,9,10,12} x 4 blocks
    uint8_t mE[60u];       // row  {15},      cols {0..14} x 4 blocks
};

constexpr uint8_t kT4RowA[4]  = {1u, 2u, 4u, 8u};
constexpr uint8_t kT4ColA[1]  = {0u};
constexpr uint8_t kT4RowB[3]  = {3u, 5u, 6u};
constexpr uint8_t kT4ColB[4]  = {0u, 1u, 2u, 4u};
constexpr uint8_t kT4RowC[3]  = {9u, 10u, 12u};
constexpr uint8_t kT4ColC[5]  = {0u, 1u, 2u, 4u, 8u};
constexpr uint8_t kT4RowD[4]  = {7u, 11u, 13u, 14u};
constexpr uint8_t kT4ColD[11] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 8u, 9u, 10u, 12u};

constexpr T16T4Table make_t16_t4_table() noexcept {
    // O(1) GF(2^8) log/exp table (< 25,000 constexpr steps — 40x below Clang's 1M default!).
    uint8_t exp8[512] = {};
    uint8_t log8[256] = {};
    uint8_t g = 1u;
    for (uint32_t i = 0u; i < 255u; ++i) {
        exp8[i] = g;
        exp8[i + 255u] = g;
        log8[g] = static_cast<uint8_t>(i);
        g = t16_gf8_mul_ce(g, 0x02u);
    }
    auto mul8 = [&](uint8_t a, uint8_t b) noexcept -> uint8_t {
        return (a == 0u || b == 0u)
                   ? uint8_t{0u}
                   : exp8[static_cast<uint32_t>(log8[a]) + static_cast<uint32_t>(log8[b])];
    };
    auto inv8 = [&](uint8_t a) noexcept -> uint8_t {
        return (a == 0u) ? uint8_t{0u} : exp8[255u - static_cast<uint32_t>(log8[a])];
    };

    uint8_t N[4][16][16] = {};
    for (uint32_t m = 0u; m < 4u; ++m) {
        // B_m[p][q] = h_m[p ^ q]: only 16 inversions per block m (64 total vs 1,088!).
        const uint8_t base_c = static_cast<uint8_t>(16u * (m + 1u));
        uint8_t h_m[16] = {};
        uint8_t s = 0u;
        for (uint32_t d = 0u; d < 16u; ++d) {
            h_m[d] = inv8(static_cast<uint8_t>(base_c ^ d));
            s = static_cast<uint8_t>(s ^ h_m[d]);
        }
        const uint8_t invs = inv8(s);
        for (uint32_t d = 0u; d < 16u; ++d) {
            h_m[d] = mul8(h_m[d], invs);
        }
        uint8_t M[16][16] = {};
        for (uint32_t p = 0u; p < 16u; ++p) {
            for (uint32_t q = 0u; q < 16u; ++q) {
                M[p][q] = h_m[p ^ q];
            }
        }
        // Left-multiply by T4 (4-stage superset butterfly on rows):
        for (uint32_t bit = 0u; bit < 4u; ++bit) {
            const uint32_t step = 1u << bit;
            for (uint32_t i = 0u; i < 16u; ++i) {
                if ((i & step) == 0u) {
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        M[i][j] = static_cast<uint8_t>(M[i][j] ^ M[i | step][j]);
                    }
                }
            }
        }
        // Right-multiply by T4 (4-stage subset butterfly on cols):
        for (uint32_t bit = 0u; bit < 4u; ++bit) {
            const uint32_t step = 1u << bit;
            for (uint32_t i = 0u; i < 16u; ++i) {
                for (uint32_t j = 0u; j < 16u; ++j) {
                    if ((j & step) != 0u) {
                        M[i][j] = static_cast<uint8_t>(M[i][j] ^ M[i][j ^ step]);
                    }
                }
            }
        }
        for (uint32_t i = 0u; i < 16u; ++i) {
            for (uint32_t j = 0u; j < 16u; ++j) {
                N[m][i][j] = M[i][j];
            }
            N[m][i][i] = static_cast<uint8_t>(N[m][i][i] ^ 1u);
        }
    }

    T16T4Table tbl{};
    for (uint32_t ri = 0u; ri < 4u; ++ri) {
        for (uint32_t m = 0u; m < 4u; ++m) {
            tbl.mA[ri * 4u + m] = N[m][kT4RowA[ri]][kT4ColA[0]];
        }
    }
    for (uint32_t ri = 0u; ri < 3u; ++ri) {
        for (uint32_t m = 0u; m < 4u; ++m) {
            for (uint32_t ci = 0u; ci < 4u; ++ci) {
                tbl.mB[ri * 16u + m * 4u + ci] = N[m][kT4RowB[ri]][kT4ColB[ci]];
            }
        }
    }
    for (uint32_t ri = 0u; ri < 3u; ++ri) {
        for (uint32_t m = 0u; m < 4u; ++m) {
            for (uint32_t ci = 0u; ci < 5u; ++ci) {
                tbl.mC[ri * 20u + m * 5u + ci] = N[m][kT4RowC[ri]][kT4ColC[ci]];
            }
        }
    }
    for (uint32_t ri = 0u; ri < 4u; ++ri) {
        for (uint32_t m = 0u; m < 4u; ++m) {
            for (uint32_t ci = 0u; ci < 11u; ++ci) {
                tbl.mD[ri * 44u + m * 11u + ci] = N[m][kT4RowD[ri]][kT4ColD[ci]];
            }
        }
    }
    for (uint32_t m = 0u; m < 4u; ++m) {
        for (uint32_t ci = 0u; ci < 15u; ++ci) {
            tbl.mE[m * 15u + ci] = N[m][15u][ci];
        }
    }
    return tbl;
}

constinit const T16T4Table kT16T4 = make_t16_t4_table();

// Compute Y0[0..15] = (V_data * data_in[0..63]) ^ D_xor[0..15] = T4 * sum_{m=0..3} N_m * (T4 * D_m)
// in 360 GF8 muls instead of 1,024! Coalesces bit=1,2,3 T4 butterflies into wide 2x/4x/8x contiguous
// kt.xor_acc calls (cutting call overhead by >2x!). `y0_buf` must be contiguous 16 * n_bytes,
// and `x_buf` requires 64 * min(n_bytes, 1024) <= 64 KiB!
[[maybe_unused]] void t16_apply_t4_n_contig(const lynx_internal::KernelTable& kt,
                           const uint8_t* const              data_in[64],
                           uint8_t*                          y0_buf,  // contiguous 16 * y0_stride
                           size_t                            y0_stride,
                           uint8_t*                          x_buf,   // >= 64 * min(n_bytes, 1024) B
                           size_t                            n_bytes) noexcept {
    static constexpr size_t kT4Sub = 1024u;
    const bool contig_y0 = (y0_stride == n_bytes);
    for (size_t off = 0u; off < n_bytes; off += kT4Sub) {
        const size_t len = (n_bytes - off < kT4Sub) ? (n_bytes - off) : kT4Sub;

        // 1. Upper-triangular T4 on each 16-row block D_m:
        //    bit=0+1 fused (1x read of every data_in[d]), bit=2 = 2x(4*len), bit=3 = 1x(8*len)!
        for (uint32_t m = 0u; m < 4u; ++m) {
            uint8_t* xm = x_buf + static_cast<size_t>(m * 16u) * len;
            const uint8_t* const* dm = data_in + static_cast<size_t>(m * 16u);
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t b = q * 4u;
                uint8_t* x0 = xm + static_cast<size_t>(b) * len;
                uint8_t* x1 = xm + static_cast<size_t>(b + 1u) * len;
                uint8_t* x2 = xm + static_cast<size_t>(b + 2u) * len;
                uint8_t* x3 = xm + static_cast<size_t>(b + 3u) * len;
                memcpy(x3, dm[b + 3u] + off, len);
                kt.xor_diff(dm[b + 2u] + off, x3, x2, len);
                kt.xor_diff(dm[b + 1u] + off, x3, x1, len);
                const uint8_t* s4[4] = {dm[b] + off, x1, x2, x3};
                kt.xor_multi_region(x0, s4, 4u, len, false);
            }
            // bit=2 (step 4): TWO contiguous 4*len calls!
            kt.xor_acc(xm, xm + 4u * len, 4u * len);
            kt.xor_acc(xm + 8u * len, xm + 12u * len, 4u * len);
            // bit=3 (step 8): ONE contiguous 8*len call!
            kt.xor_acc(xm, xm + 8u * len, 8u * len);
        }

        // 2. Apply sparse strictly-lower-triangular N_m across 5 AVX-512-aligned bands (360 muls!).
        const uint8_t* inA[4];
        const uint8_t* inB[16];
        const uint8_t* inC[20];
        const uint8_t* inD[44];
        const uint8_t* inE[60];
        for (uint32_t m = 0u; m < 4u; ++m) {
            const uint8_t* xm = x_buf + static_cast<size_t>(m * 16u) * len;
            inA[m] = xm;
            for (uint32_t i = 0u; i < 4u; ++i)  inB[m * 4u  + i] = xm + static_cast<size_t>(kT4ColB[i]) * len;
            for (uint32_t i = 0u; i < 5u; ++i)  inC[m * 5u  + i] = xm + static_cast<size_t>(kT4ColC[i]) * len;
            for (uint32_t i = 0u; i < 11u; ++i) inD[m * 11u + i] = xm + static_cast<size_t>(kT4ColD[i]) * len;
            for (uint32_t i = 0u; i < 15u; ++i) inE[m * 15u + i] = xm + static_cast<size_t>(i) * len;
        }
        uint8_t* yo[16];
        for (uint32_t g = 0u; g < 16u; ++g) {
            yo[g] = y0_buf + static_cast<size_t>(g) * y0_stride + off;
        }
        uint8_t* outA[4] = {yo[1], yo[2], yo[4], yo[8]};
        uint8_t* outB[3] = {yo[3], yo[5], yo[6]};
        uint8_t* outC[3] = {yo[9], yo[10], yo[12]};
        uint8_t* outD[4] = {yo[7], yo[11], yo[13], yo[14]};

        kt.gf8_mul_add_batch(kT16T4.mA, 4u, 4u,  inA, outA, len, false);
        kt.gf8_mul_add_batch(kT16T4.mB, 3u, 16u, inB, outB, len, false);
        kt.gf8_mul_add_batch(kT16T4.mC, 3u, 20u, inC, outC, len, false);
        kt.gf8_mul_add_batch(kT16T4.mD, 4u, 44u, inD, outD, len, false);
        kt.gf8_lincomb(yo[15], inE, kT16T4.mE, 60u, len, false);

        // 3. Apply T4 in-place to yo[0..15] (coalesced 2x/4x/8x calls when contiguous!).
        memcpy(yo[0], yo[1], len);
        for (uint32_t i = 2u; i < 16u; i += 2u) {
            kt.xor_acc(yo[i], yo[i + 1u], len);
        }
        if (contig_y0 && len == n_bytes) {
            kt.xor_acc(yo[0],  yo[2],  2u * len);
            kt.xor_acc(yo[4],  yo[6],  2u * len);
            kt.xor_acc(yo[8],  yo[10], 2u * len);
            kt.xor_acc(yo[12], yo[14], 2u * len);
            kt.xor_acc(yo[0],  yo[4],  4u * len);
            kt.xor_acc(yo[8],  yo[12], 4u * len);
            kt.xor_acc(yo[0],  yo[8],  8u * len);
        } else {
            for (uint32_t bit = 1u; bit < 4u; ++bit) {
                const uint32_t step = uint32_t{1u} << bit;
                for (uint32_t i = 0u; i < 16u; ++i) {
                    if ((i & step) == 0u) {
                        kt.xor_acc(yo[i], yo[i | step], len);
                    }
                }
            }
        }
    }
}

// Y1: 145-product additive-FFT 16x64 Cauchy evaluator across all 7 ISAs:
//   - On AVX512_GFNI / AVX512 / AVX2_GFNI / AVX2 / SSSE3 / NEON: in-register A1 leaf (kt.t16_cauchy145).
//   - On SCALAR: 32B-strip tiny fallback or 256B-strip workspace-backed KernelTable butterfly (145 vs 360 muls = 2.48x fewer!).
struct T16AffTwFallback {
    uint8_t s0[8];
    uint8_t s1[4];
    uint8_t s2[2];
    uint8_t s3;
};

constexpr T16AffTwFallback kT16AffTwFb[4] = {
    {{0x10u, 0x12u, 0x14u, 0x16u, 0x18u, 0x1au, 0x1cu, 0x1eu}, {0x78u, 0x7eu, 0x64u, 0x62u}, {0x61u, 0x77u}, 0x0bu},
    {{0x20u, 0x22u, 0x24u, 0x26u, 0x28u, 0x2au, 0x2cu, 0x2eu}, {0xedu, 0xebu, 0xf1u, 0xf7u}, {0x26u, 0x30u}, 0xaeu},
    {{0x30u, 0x32u, 0x34u, 0x36u, 0x38u, 0x3au, 0x3cu, 0x3eu}, {0x95u, 0x93u, 0x89u, 0x8fu}, {0x47u, 0x51u}, 0xa5u},
    {{0x40u, 0x42u, 0x44u, 0x46u, 0x48u, 0x4au, 0x4cu, 0x4eu}, {0xb3u, 0xb5u, 0xafu, 0xa9u}, {0xb7u, 0xa1u}, 0x21u},
};

LYNX_NOINLINE void t16_cauchy145_kt_fallback_core(const lynx_internal::KernelTable& kt,
                                                  const uint8_t* const              data_in[64],
                                                  uint8_t* const                    y_out[16],
                                                  uint8_t* const                    dxor_out[16],
                                                  bool                              xor_diag_into_y,
                                                  size_t                            bytes,
                                                  uint8_t*                          x_base,
                                                  uint8_t*                          dx_base,
                                                  size_t                            strip_cap) noexcept {
    const bool need_dx = (dxor_out != nullptr) || xor_diag_into_y;

    auto inv_bf = [&](uint8_t* a, uint8_t* b, uint8_t c, size_t len) noexcept {
        kt.xor_acc(b, a, len);
        kt.gf8_muladd(a, b, c, len);
    };
    auto fwd_bf = [&](uint8_t* a, uint8_t* b, uint8_t c, size_t len) noexcept {
        if (c != 0u) {
            kt.gf8_muladd(a, b, c, len);
        }
        kt.xor_acc(b, a, len);
    };

    uint8_t* x[16];
    for (uint32_t j = 0u; j < 16u; ++j) {
        x[j] = x_base + static_cast<size_t>(j) * strip_cap;
    }

    for (size_t off = 0u; off < bytes; off += strip_cap) {
        const size_t len = (bytes - off < strip_cap) ? (bytes - off) : strip_cap;
        uint8_t* dx_p[16];
        for (uint32_t j = 0u; j < 16u; ++j) {
            dx_p[j] = (dxor_out != nullptr) ? (dxor_out[j] + off)
                                            : (dx_base + static_cast<size_t>(j) * strip_cap);
        }
        for (uint32_t m = 0u; m < 4u; ++m) {
            const uint8_t* const* dm = data_in + m * 16u;
            for (uint32_t j = 0u; j < 16u; ++j) {
                if (dm[j] != nullptr) {
                    memcpy(x[j], dm[j] + off, len);
                } else {
                    memset(x[j], 0, len);
                }
                if (need_dx) {
                    if (m == 0u) memcpy(dx_p[j], x[j], len);
                    else         kt.xor_acc(dx_p[j], x[j], len);
                }
            }
            const T16AffTwFallback& tw = kT16AffTwFb[m];
            for (uint32_t i = 0u; i < 8u; ++i) inv_bf(x[2u * i], x[2u * i + 1u], tw.s0[i], len);
            for (uint32_t g = 0u; g < 4u; ++g) {
                inv_bf(x[4u * g + 0u], x[4u * g + 2u], tw.s1[g], len);
                inv_bf(x[4u * g + 1u], x[4u * g + 3u], tw.s1[g], len);
            }
            for (uint32_t g = 0u; g < 2u; ++g) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    inv_bf(x[8u * g + j], x[8u * g + j + 4u], tw.s2[g], len);
                }
            }
            for (uint32_t j = 0u; j < 8u; ++j) inv_bf(x[j], x[j + 8u], tw.s3, len);

            if (m == 0u) {
                for (uint32_t j = 0u; j < 16u; ++j) memcpy(y_out[j] + off, x[j], len);
            } else {
                for (uint32_t j = 0u; j < 16u; ++j) kt.xor_acc(y_out[j] + off, x[j], len);
            }
        }
        uint8_t* yo[16];
        for (uint32_t j = 0u; j < 16u; ++j) yo[j] = y_out[j] + off;
        for (uint32_t j = 0u; j < 8u; ++j) fwd_bf(yo[j], yo[j + 8u], 0x00u, len);
        for (uint32_t j = 0u; j < 4u; ++j) fwd_bf(yo[j], yo[j + 4u], 0x00u, len);
        for (uint32_t j = 0u; j < 4u; ++j) fwd_bf(yo[8u + j], yo[12u + j], 0x16u, len);
        static constexpr uint8_t kFwdS1[4] = {0x00u, 0x06u, 0x1cu, 0x1au};
        for (uint32_t g = 0u; g < 4u; ++g) {
            fwd_bf(yo[4u * g + 0u], yo[4u * g + 2u], kFwdS1[g], len);
            fwd_bf(yo[4u * g + 1u], yo[4u * g + 3u], kFwdS1[g], len);
        }
        for (uint32_t i = 0u; i < 8u; ++i) fwd_bf(yo[2u * i], yo[2u * i + 1u], static_cast<uint8_t>(2u * i), len);
        if (xor_diag_into_y) {
            for (uint32_t j = 0u; j < 16u; ++j) kt.xor_acc(yo[j], dx_p[j], len);
        }
    }
}

LYNX_NOINLINE void t16_cauchy145_kt_fallback(const lynx_internal::KernelTable& kt,
                                             const uint8_t* const              data_in[64],
                                             uint8_t* const                    y_out[16],
                                             uint8_t* const                    dxor_out[16],
                                             bool                              xor_diag_into_y,
                                             size_t                            bytes) noexcept {
    static constexpr size_t kTinyStrip = 32u;
    alignas(64) uint8_t x_tiny[16 * kTinyStrip];
    alignas(64) uint8_t dx_tiny[16 * kTinyStrip];
    t16_cauchy145_kt_fallback_core(kt, data_in, y_out, dxor_out, xor_diag_into_y,
                                   bytes, x_tiny, dx_tiny, kTinyStrip);
}

inline void t16_run_cauchy145(const lynx_internal::KernelTable& kt,
                              const uint8_t* const              data_in[64],
                              uint8_t* const                    y_out[16],
                              uint8_t* const                    dxor_out[16],
                              bool                              xor_diag_into_y,
                              size_t                            bytes,
                              uint8_t*                          x_scratch = nullptr) noexcept {
    if (kt.t16_cauchy145 != nullptr) {
        kt.t16_cauchy145(data_in, y_out, dxor_out, xor_diag_into_y, bytes);
    } else if (x_scratch != nullptr && (dxor_out != nullptr || !xor_diag_into_y)) {
        t16_cauchy145_kt_fallback_core(kt, data_in, y_out, dxor_out, xor_diag_into_y,
                                       bytes, x_scratch, x_scratch, 256u);
    } else {
        t16_cauchy145_kt_fallback(kt, data_in, y_out, dxor_out, xor_diag_into_y, bytes);
    }
}

void t16_apply_vdata_adapt(const FlatT16Plan&                plan,
                           const lynx_internal::KernelTable& kt,
                           const uint8_t* const              data_in[64],
                           const uint8_t*                    skip_data_mask, // nullable [64]
                           uint8_t*                          out_buf,
                           size_t                            out_stride,
                           uint8_t*                          x_buf,
                           size_t                            n_bytes) noexcept {
    (void)plan;
    const uint8_t* masked_in[kT16K];
    for (uint32_t d = 0u; d < kT16K; ++d) {
        masked_in[d] = (skip_data_mask != nullptr && skip_data_mask[d] != 0u) ? nullptr : data_in[d];
    }
    uint8_t* out_p[kT16R];
    for (uint32_t p = 0u; p < kT16R; ++p) {
        out_p[p] = out_buf + static_cast<size_t>(p) * out_stride;
    }
    if (kt.t16_cauchy145 != nullptr) {
        kt.t16_cauchy145(masked_in, out_p, nullptr, false, n_bytes);
    } else {
        // x_buf points to x_t4_buf in backend_ws (>= 8,192 B unused 64B-aligned headroom) for 256 B strips;
        // xor_diag_into_y is false and dxor_out is nullptr so only x_base[16 * 256] (4,096 B) is accessed.
        t16_cauchy145_kt_fallback_core(kt, masked_in, out_p, nullptr, false,
                                       n_bytes, x_buf, x_buf + 4096u, 256u);
    }
}

inline constexpr size_t align64(size_t n) noexcept {
    return (n + 63u) & ~size_t{63u};
}

inline uint8_t* align_ptr64(void* ws, size_t* io_rem) noexcept {
    if (ws == nullptr || io_rem == nullptr) {
        return nullptr;
    }
    const uintptr_t raw = reinterpret_cast<uintptr_t>(ws);
    const uintptr_t pad = (64u - (raw & 63u)) & 63u;
    if (*io_rem < pad) {
        *io_rem = 0u;
        return nullptr;
    }
    *io_rem -= pad;
    return static_cast<uint8_t*>(ws) + pad;
}

// Build 16x16 GF(2^8) multiplication matrix M_C where col j = (C * z^j).c[0..15].
void build_e16_mul_matrix(const E16& C, uint8_t mat[256]) noexcept {
    E16 cur = C;
    for (uint32_t col = 0u; col < 16u; ++col) {
        for (uint32_t row = 0u; row < 16u; ++row) {
            mat[row * 16u + col] = cur.c[row];
        }
        cur = e16_mul_z(cur);
    }
}

inline uint32_t pair_idx16(uint32_t lo, uint32_t hi) noexcept {
    return ((hi * (hi - 1u)) >> 1u) + lo;
}

inline void e16_mul_z4_inv_aos(const lynx_internal::KernelTable& kt,
                               const uint8_t*                    src,
                               uint8_t*                          dst,
                               size_t                            bytes) noexcept {
    kt.e16_mul_z_inv_aos(src, dst, bytes);
    kt.e16_mul_z_inv_aos(dst, dst, bytes);
    kt.e16_mul_z_inv_aos(dst, dst, bytes);
    kt.e16_mul_z_inv_aos(dst, dst, bytes);
}

// dst = C * src over `n_stripes` AoS E_16 elements via 16x16 gf8_mul_add_batch.
void e16_mul_const_aos(const lynx_internal::KernelTable& kt,
                       const uint8_t                     mat_c[256],
                       const uint8_t*                    src,
                       uint8_t*                          dst,
                       size_t                            n_stripes,
                       uint8_t*                          soa_in,
                       uint8_t*                          soa_out,
                       size_t                            soa_stride) noexcept {
    uint8_t* in_w[16];
    const uint8_t* in_r[16];
    uint8_t* out_w[16];
    const uint8_t* out_r[16];
    for (uint32_t k = 0u; k < 16u; ++k) {
        in_w[k]  = soa_in  + static_cast<size_t>(k) * soa_stride;
        in_r[k]  = in_w[k];
        out_w[k] = soa_out + static_cast<size_t>(k) * soa_stride;
        out_r[k] = out_w[k];
    }
    kt.aos16_to_soa16(src, in_w, n_stripes);
    kt.gf8_mul_add_batch(mat_c, 16u, 16u, in_r, out_w, n_stripes, false);
    kt.soa16_to_aos16(out_r, dst, n_stripes);
}

// Vectorized GF(2^8) Gauss-Jordan matrix inversion for dim <= 256 using kt.gf8_mul / kt.gf8_muladd.
bool gf8_mat_inv_simd(const lynx_internal::KernelTable& kt,
                      const uint8_t*                    mat,
                      uint8_t*                          inv,
                      uint32_t                          n,
                      uint8_t*                          work) noexcept {
    const size_t nn = static_cast<size_t>(n) * n;
    memcpy(work, mat, nn);
    memset(inv, 0, nn);
    for (uint32_t i = 0u; i < n; ++i) {
        inv[static_cast<size_t>(i) * n + i] = 1u;
    }

    for (uint32_t col = 0u; col < n; ++col) {
        uint32_t piv = col;
        while (piv < n && work[static_cast<size_t>(piv) * n + col] == 0u) {
            ++piv;
        }
        if (piv == n) {
            return false;
        }
        uint8_t* w_col = work + static_cast<size_t>(col) * n;
        uint8_t* i_col = inv  + static_cast<size_t>(col) * n;
        if (piv != col) {
            uint8_t* w_piv = work + static_cast<size_t>(piv) * n;
            uint8_t* i_piv = inv  + static_cast<size_t>(piv) * n;
            for (uint32_t j = col; j < n; ++j) {
                const uint8_t tw = w_col[j]; w_col[j] = w_piv[j]; w_piv[j] = tw;
            }
            for (uint32_t j = 0u; j < n; ++j) {
                const uint8_t ti = i_col[j]; i_col[j] = i_piv[j]; i_piv[j] = ti;
            }
        }
        const uint8_t scale = gf8_inv(w_col[col]);
        if (scale != 1u) {
            kt.gf8_mul(w_col + col, w_col + col, scale, static_cast<size_t>(n - col));
            kt.gf8_mul(i_col, i_col, scale, static_cast<size_t>(n));
        }
        for (uint32_t row = 0u; row < n; ++row) {
            if (row == col) {
                continue;
            }
            uint8_t* w_row = work + static_cast<size_t>(row) * n;
            const uint8_t factor = w_row[col];
            if (factor == 0u) {
                continue;
            }
            kt.gf8_muladd(w_row + col, w_col + col, factor, static_cast<size_t>(n - col));
            kt.gf8_muladd(inv + static_cast<size_t>(row) * n, i_col, factor, static_cast<size_t>(n));
        }
    }
    return true;
}

bool e16_mat4_inv_simd(const E16 mat[4][4], E16 inv[4][4]) noexcept {
    E16 work[4][4];
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t c = 0u; c < 4u; ++c) {
            work[r][c] = mat[r][c];
            inv[r][c] = (r == c) ? e16_one() : e16_zero();
        }
    }
    for (uint32_t col = 0u; col < 4u; ++col) {
        uint32_t piv = col;
        while (piv < 4u && e16_is_zero(work[piv][col])) {
            ++piv;
        }
        if (piv == 4u) {
            return false;
        }
        if (piv != col) {
            for (uint32_t j = 0u; j < 4u; ++j) {
                const E16 tw = work[col][j]; work[col][j] = work[piv][j]; work[piv][j] = tw;
                const E16 ti = inv[col][j];  inv[col][j]  = inv[piv][j];  inv[piv][j]  = ti;
            }
        }
        E16 scale{};
        if (!e16_inv(work[col][col], &scale)) {
            return false;
        }
        for (uint32_t j = col; j < 4u; ++j) {
            work[col][j] = e16_mul(work[col][j], scale);
        }
        for (uint32_t j = 0u; j < 4u; ++j) {
            inv[col][j] = e16_mul(inv[col][j], scale);
        }
        for (uint32_t row = 0u; row < 4u; ++row) {
            if (row == col || e16_is_zero(work[row][col])) {
                continue;
            }
            const E16 factor = work[row][col];
            for (uint32_t j = col; j < 4u; ++j) {
                work[row][j] = e16_add(work[row][j], e16_mul(factor, work[col][j]));
            }
            for (uint32_t j = 0u; j < 4u; ++j) {
                inv[row][j] = e16_add(inv[row][j], e16_mul(factor, inv[col][j]));
            }
        }
    }
    return true;
}

void sort_u32_simd(uint32_t* arr, uint32_t n) noexcept {
    for (uint32_t i = 1u; i < n; ++i) {
        const uint32_t v = arr[i];
        uint32_t j = i;
        while (j > 0u && arr[j - 1u] > v) {
            arr[j] = arr[j - 1u];
            --j;
        }
        arr[j] = v;
    }
}

void gf8_sq_matmul(uint32_t dim, const uint8_t* A, const uint8_t* B, uint8_t* C) noexcept {
    const size_t dd = static_cast<size_t>(dim) * dim;
    memset(C, 0, dd);
    for (uint32_t i = 0u; i < dim; ++i) {
        for (uint32_t k = 0u; k < dim; ++k) {
            const uint8_t aik = A[static_cast<size_t>(i) * dim + k];
            if (aik == 0u) {
                continue;
            }
            const uint8_t* b_row = B + static_cast<size_t>(k) * dim;
            uint8_t* c_row = C + static_cast<size_t>(i) * dim;
            for (uint32_t j = 0u; j < dim; ++j) {
                if (b_row[j] != 0u) {
                    c_row[j] = static_cast<uint8_t>(c_row[j] ^ gf8_mul(aik, b_row[j]));
                }
            }
        }
    }
}

// Kronecker-collapsed m_sys assembly + SIMD-vectorized inversion (~275x faster than scalar!):
//   T(W) = B * W^T  =>  T^{2m+1}(E_{a,b})[u,v] = B^{m+1}[u,b] * B^m[v,a]
//                       T^{2m+2}(E_{a,b})[u,v] = B^{m+1}[u,a] * B^{m+1}[v,b]
//   m_sys = I ^ sum_{m=0..7} (c_{15-2m} T^{2m+1} ^ c_{14-2m} T^{2m+2})
// (For gamma = 1 + z, only 3 of 16 c_min entries are nonzero: c_0 = 0x07, c_2 = 1, c_3 = 1!)
bool build_gamma_recurrence_inv_fast(const FlatT16Plan&                plan,
                                     const lynx_internal::KernelTable& kt,
                                     uint32_t                          dim,
                                     const uint8_t*                    B,
                                     uint8_t*                          m_sys,
                                     uint8_t*                          m_inv,
                                     uint8_t*                          work) noexcept {
    const uint32_t dim2 = dim * dim;
    const size_t sys_bytes = static_cast<size_t>(dim2) * dim2;
    memset(m_sys, 0, sys_bytes);

    uint8_t Bp[9][256];
    memset(Bp[0], 0, dim2);
    for (uint32_t i = 0u; i < dim; ++i) {
        Bp[0][static_cast<size_t>(i) * dim + i] = 1u;
    }
    for (uint32_t p = 1u; p <= 8u; ++p) {
        gf8_sq_matmul(dim, Bp[p - 1u], B, Bp[p]);
    }

    uint8_t cBm1[256];
    for (uint32_t m = 0u; m < 8u; ++m) {
        const uint8_t co = plan.c_min[15u - 2u * m];
        const uint8_t ce = plan.c_min[14u - 2u * m];
        const uint8_t* Bm  = Bp[m];
        const uint8_t* Bm1 = Bp[m + 1u];

        if (co != 0u) {
            if (co == 1u) {
                memcpy(cBm1, Bm1, dim2);
            } else {
                for (uint32_t idx = 0u; idx < dim2; ++idx) {
                    cBm1[idx] = gf8_mul(co, Bm1[idx]);
                }
            }
            for (uint32_t u = 0u; u < dim; ++u) {
                const uint8_t* cu_row = cBm1 + static_cast<size_t>(u) * dim;
                for (uint32_t v = 0u; v < dim; ++v) {
                    uint8_t* out_row = m_sys + static_cast<size_t>(u * dim + v) * dim2;
                    const uint8_t* bmv_row = Bm + static_cast<size_t>(v) * dim;
                    for (uint32_t a = 0u; a < dim; ++a) {
                        const uint8_t bva = bmv_row[a];
                        if (bva == 0u) {
                            continue;
                        }
                        uint8_t* dst_ab = out_row + static_cast<size_t>(a) * dim;
                        if (bva == 1u) {
                            for (uint32_t b = 0u; b < dim; ++b) {
                                dst_ab[b] = static_cast<uint8_t>(dst_ab[b] ^ cu_row[b]);
                            }
                        } else {
                            for (uint32_t b = 0u; b < dim; ++b) {
                                dst_ab[b] = static_cast<uint8_t>(dst_ab[b] ^ gf8_mul(cu_row[b], bva));
                            }
                        }
                    }
                }
            }
        }

        if (ce != 0u) {
            if (ce == 1u) {
                memcpy(cBm1, Bm1, dim2);
            } else {
                for (uint32_t idx = 0u; idx < dim2; ++idx) {
                    cBm1[idx] = gf8_mul(ce, Bm1[idx]);
                }
            }
            for (uint32_t u = 0u; u < dim; ++u) {
                const uint8_t* cu_row = cBm1 + static_cast<size_t>(u) * dim;
                for (uint32_t v = 0u; v < dim; ++v) {
                    uint8_t* out_row = m_sys + static_cast<size_t>(u * dim + v) * dim2;
                    const uint8_t* bmv_row = Bm1 + static_cast<size_t>(v) * dim;
                    for (uint32_t a = 0u; a < dim; ++a) {
                        const uint8_t cua = cu_row[a];
                        if (cua == 0u) {
                            continue;
                        }
                        uint8_t* dst_ab = out_row + static_cast<size_t>(a) * dim;
                        if (cua == 1u) {
                            for (uint32_t b = 0u; b < dim; ++b) {
                                dst_ab[b] = static_cast<uint8_t>(dst_ab[b] ^ bmv_row[b]);
                            }
                        } else {
                            for (uint32_t b = 0u; b < dim; ++b) {
                                dst_ab[b] = static_cast<uint8_t>(dst_ab[b] ^ gf8_mul(cua, bmv_row[b]));
                            }
                        }
                    }
                }
            }
        }
    }

    for (uint32_t idx = 0u; idx < dim2; ++idx) {
        m_sys[static_cast<size_t>(idx) * dim2 + idx] =
            static_cast<uint8_t>(m_sys[static_cast<size_t>(idx) * dim2 + idx] ^ 1u);
    }

    return gf8_mat_inv_simd(kt, m_sys, m_inv, dim2, work);
}

// ============================================================================
// Track-4 E1: 0x11D consteval Frobenius norm::inverse<true> (0 .init_array)
// ============================================================================

struct alignas(64) T16NormFrobMaps11D {
    // sigma_T[k][out_c * 16 + in_j] = coeff of g^{out_c} in (g^{in_j})^{256^k}
    // modulo g^16 + g^3 + g^2 + 0x07 over GF(2^8) (0x11D).
    uint8_t sigma_T[13][256];
};

consteval void t16_norm_g_square_ce(const uint8_t in[16],
                                    const uint8_t sq_tbl[256],
                                    const uint8_t mul07_tbl[256],
                                    uint8_t       out[16]) noexcept {
    uint8_t acc[31] = {};
    for (uint32_t i = 0u; i < 16u; ++i) {
        acc[2u * i] = sq_tbl[in[i]];
    }
    for (int k = 30; k >= 16; --k) {
        const uint8_t t = acc[k];
        if (t != 0u) {
            acc[k - 13] = static_cast<uint8_t>(acc[k - 13] ^ t);
            acc[k - 14] = static_cast<uint8_t>(acc[k - 14] ^ t);
            acc[k - 16] = static_cast<uint8_t>(acc[k - 16] ^ mul07_tbl[t]);
        }
    }
    for (uint32_t i = 0u; i < 16u; ++i) {
        out[i] = acc[i];
    }
}

consteval T16NormFrobMaps11D make_t16_norm_frob_11d() noexcept {
    uint8_t sq_tbl[256] = {};
    uint8_t mul07_tbl[256] = {};
    for (uint32_t x = 0u; x < 256u; ++x) {
        const uint8_t xb = static_cast<uint8_t>(x);
        sq_tbl[x]    = lynx_internal::e16_gf8_mul_ce(xb, xb);
        mul07_tbl[x] = lynx_internal::e16_gf8_mul_ce(0x07u, xb);
    }
    T16NormFrobMaps11D m{};
    uint8_t cur[16][16] = {};
    for (uint32_t j = 0u; j < 16u; ++j) {
        cur[j][j] = 1u;
        m.sigma_T[0][j * 16u + j] = 1u;
    }
    for (uint32_t k = 1u; k <= 12u; ++k) {
        for (uint32_t j = 0u; j < 16u; ++j) {
            uint8_t v[16] = {};
            for (uint32_t c = 0u; c < 16u; ++c) v[c] = cur[j][c];
            for (uint32_t sq = 0u; sq < 8u; ++sq) {
                uint8_t nxt[16] = {};
                t16_norm_g_square_ce(v, sq_tbl, mul07_tbl, nxt);
                for (uint32_t c = 0u; c < 16u; ++c) v[c] = nxt[c];
            }
            for (uint32_t c = 0u; c < 16u; ++c) {
                cur[j][c] = v[c];
                m.sigma_T[k][c * 16u + j] = v[c];
            }
        }
    }
    return m;
}

alignas(64) constexpr T16NormFrobMaps11D kT16NormFrob11D = make_t16_norm_frob_11d();

struct alignas(16) T16NormPoly {
    // SoA by g-exponent: c[g_exp][x_deg], 16 x 16 = 256 B.
    uint8_t c[16][16];
};

inline void t16_norm_mulg_elem(const uint8_t a[16], uint8_t out[16]) noexcept {
    const uint8_t top = a[15];
    for (uint32_t i = 15u; i >= 1u; --i) out[i] = a[i - 1u];
    out[0] = gf8_mul(0x07u, top);
    out[2] = static_cast<uint8_t>(out[2] ^ top);
    out[3] = static_cast<uint8_t>(out[3] ^ top);
}

inline void t16_norm_divg_elem(const uint8_t a[16], uint8_t out[16]) noexcept {
    const uint8_t t = gf8_mul(lynx_internal::kE16Inv07, a[0]);
    for (uint32_t i = 0u; i < 15u; ++i) out[i] = a[i + 1u];
    out[15] = t;
    out[1]  = static_cast<uint8_t>(out[1] ^ t);
    out[2]  = static_cast<uint8_t>(out[2] ^ t);
}

void t16_norm_frobenius(const lynx_internal::KernelTable& kt,
                        const T16NormPoly&                a,
                        uint32_t                          k,
                        T16NormPoly&                      out) noexcept {
    const uint8_t* in_p[16];
    uint8_t* out_p[16];
    for (uint32_t g = 0u; g < 16u; ++g) {
        in_p[g]  = a.c[g];
        out_p[g] = out.c[g];
    }
    kt.gf8_mul_add_batch(kT16NormFrob11D.sigma_T[k], 16u, 16u, in_p, out_p, 16u, false);
}

void t16_norm_poly_product(const lynx_internal::KernelTable& kt,
                           const T16NormPoly&                a,
                           const T16NormPoly&                b,
                           const uint8_t*                    f,
                           uint32_t                          d,
                           bool                              mixed,
                           T16NormPoly&                      out) noexcept {
    alignas(16) uint8_t acc[16][32] = {};
    const uint8_t* b_ptrs[16];
    for (uint32_t g = 0u; g < 16u; ++g) b_ptrs[g] = b.c[g];

    if (mixed) {
        for (uint32_t i = 0u; i < d; ++i) {
            const uint8_t ai0 = a.c[0][i];
            if (ai0 == 0u) continue;
            for (uint32_t g = 0u; g < 16u; ++g) {
                kt.gf8_muladd(acc[g] + i, b.c[g], ai0, d);
            }
        }
    } else {
        uint8_t mat_ai[256];
        uint8_t col_cur[16], col_nxt[16];
        uint8_t* acc_ptrs[16];
        for (uint32_t i = 0u; i < d; ++i) {
            uint8_t nz = 0u;
            for (uint32_t g = 0u; g < 16u; ++g) {
                col_cur[g] = a.c[g][i];
                nz = static_cast<uint8_t>(nz | col_cur[g]);
            }
            if (nz == 0u) continue;
            for (uint32_t col = 0u; col < 16u; ++col) {
                for (uint32_t row = 0u; row < 16u; ++row) {
                    mat_ai[row * 16u + col] = col_cur[row];
                }
                if (col < 15u) {
                    t16_norm_mulg_elem(col_cur, col_nxt);
                    memcpy(col_cur, col_nxt, 16u);
                }
            }
            for (uint32_t g = 0u; g < 16u; ++g) acc_ptrs[g] = acc[g] + i;
            kt.gf8_mul_add_batch(mat_ai, 16u, 16u, b_ptrs, acc_ptrs, d, true);
        }
    }

    for (int k = static_cast<int>(2u * d) - 2; k >= static_cast<int>(d); --k) {
        const uint32_t ku = static_cast<uint32_t>(k);
        for (uint32_t g = 0u; g < 16u; ++g) {
            const uint8_t t = acc[g][ku];
            if (t == 0u) continue;
            kt.gf8_muladd(acc[g] + (ku - d), f, t, d);
        }
    }

    memset(&out, 0, sizeof(out));
    for (uint32_t g = 0u; g < 16u; ++g) {
        memcpy(out.c[g], acc[g], d);
    }
}

void t16_norm_poly_shift(T16NormPoly& p, const uint8_t* f, uint32_t d) noexcept {
    for (uint32_t g = 0u; g < 16u; ++g) {
        const uint8_t top = p.c[g][d - 1u];
        for (uint32_t i = d - 1u; i >= 1u; --i) {
            p.c[g][i] = static_cast<uint8_t>(p.c[g][i - 1u] ^ gf8_mul(f[i], top));
        }
        p.c[g][0] = gf8_mul(f[0], top);
    }
}

bool t16_norm_solve_byte_mod(const uint8_t* a_in,
                             const uint8_t* h_in,
                             const uint8_t* g_poly,
                             uint32_t       d,
                             uint8_t*       v_out) noexcept {
    if (d > 16u) return false;
    if (d == 0u) return true;
    uint8_t base[16][32] = {};
    uint8_t base_valid[16] = {};
    uint8_t aa[16] = {};
    uint8_t nxt[16] = {};
    memcpy(aa, a_in, d);

    for (uint32_t k = 0u; k < d; ++k) {
        uint8_t z[32] = {};
        memcpy(z, aa, d);
        z[16u + k] = 1u;
        for (uint32_t i = 0u; i < d; ++i) {
            const uint8_t q = z[i];
            if (q == 0u) continue;
            if (base_valid[i] != 0u) {
                for (uint32_t c = 0u; c < 32u; ++c) {
                    z[c] = static_cast<uint8_t>(z[c] ^ gf8_mul(base[i][c], q));
                }
            } else {
                const uint8_t inv_q = gf8_inv(q);
                for (uint32_t c = 0u; c < 32u; ++c) {
                    base[i][c] = gf8_mul(z[c], inv_q);
                }
                base_valid[i] = 1u;
                break;
            }
        }
        const uint8_t top = aa[d - 1u];
        for (uint32_t i = d - 1u; i >= 1u; --i) {
            nxt[i] = static_cast<uint8_t>(aa[i - 1u] ^ gf8_mul(g_poly[i], top));
        }
        nxt[0] = gf8_mul(g_poly[0], top);
        memcpy(aa, nxt, d);
    }

    uint8_t z[32] = {};
    memcpy(z, h_in, d);
    for (uint32_t i = 0u; i < d; ++i) {
        if (base_valid[i] == 0u) return false;
        const uint8_t q = z[i];
        if (q != 0u) {
            for (uint32_t c = 0u; c < 32u; ++c) {
                z[c] = static_cast<uint8_t>(z[c] ^ gf8_mul(base[i][c], q));
            }
        }
    }
    memcpy(v_out, z + 16u, d);
    return true;
}

LYNX_NOINLINE bool t16_cross_setup(const uint8_t* Q, uint32_t k, T16CrossPlan& cp) noexcept {
    if (k == 0u || k > 16u) return false;
    const size_t kk = static_cast<size_t>(k) * k;
    memcpy(cp.q1, Q, kk);
    gf8_sq_matmul(k, cp.q1, cp.q1, cp.q2);
    gf8_sq_matmul(k, cp.q2, cp.q2, cp.q4);
    gf8_sq_matmul(k, cp.q4, cp.q4, cp.q8);
    uint8_t q12[256], q13[256], q14[256], q16[256], R[256], work[256];
    gf8_sq_matmul(k, cp.q8, cp.q4, q12);
    gf8_sq_matmul(k, q12,   cp.q1, q13);
    gf8_sq_matmul(k, q12,   cp.q2, q14);
    gf8_sq_matmul(k, q14,   cp.q1, cp.a2);
    gf8_sq_matmul(k, cp.q8, cp.q8, q16);
    for (size_t i = 0u; i < kk; ++i) {
        cp.a0[i] = static_cast<uint8_t>(q13[i] ^ q14[i]);
        cp.a1[i] = static_cast<uint8_t>(q14[i] ^ cp.a2[i]);
        const uint8_t diag = ((i % (static_cast<size_t>(k) + 1u)) == 0u) ? 1u : 0u;
        R[i] = static_cast<uint8_t>(diag ^ cp.a0[i] ^ gf8_mul(0x15u, q16[i]));
    }
    return gf8_mat_inv(R, cp.ri, k, work);
}

void t16_cross_solve_pd(const lynx_internal::KernelTable& kt,
                        const T16CrossPlan&               cp,
                        uint32_t                          m1,
                        uint32_t                          m2,
                        uint32_t                          m_stride,
                        uint8_t*                          D_aos,
                        uint8_t*                          work_buf,
                        size_t                            work_bytes,
                        size_t                            n_bytes,
                        size_t                            tile_bytes) noexcept {
    // Solve (I + gamma^2 B_DD) Y_PJ^T = RHS_PJ^T in-place on D_aos[(m1+j)*m_stride + i].
    // For 1 column j, D_aos[(m1+0)*m_stride + i] already has constant stride tile_bytes in i!
    // Batch b_cols columns when b_cols == 1 (zero pack copy!) or pack into Y when b_cols > 1.
    const size_t need_1col = static_cast<size_t>(3u) * m1 * n_bytes;
    if (m2 == 1u || work_bytes < static_cast<size_t>(4u) * m1 * n_bytes) {
        uint8_t* Y   = work_buf;
        uint8_t* t   = Y + static_cast<size_t>(m1) * n_bytes;
        uint8_t* err = t + static_cast<size_t>(m1) * n_bytes;
        (void)need_1col;
        const uint8_t* x_ptrs[16];
        const uint8_t* y_ro[16];
        uint8_t* y_ptrs[16];
        uint8_t* t_ptrs[16];
        uint8_t* e_ptrs[16];
        for (uint32_t i = 0u; i < m1; ++i) {
            y_ptrs[i] = Y   + static_cast<size_t>(i) * n_bytes;
            y_ro[i]   = y_ptrs[i];
            t_ptrs[i] = t   + static_cast<size_t>(i) * n_bytes;
            e_ptrs[i] = err + static_cast<size_t>(i) * n_bytes;
        }
        const size_t total_k = static_cast<size_t>(m1) * n_bytes;
        for (uint32_t j = 0u; j < m2; ++j) {
            for (uint32_t i = 0u; i < m1; ++i) {
                x_ptrs[i] = D_aos + static_cast<size_t>((m1 + j) * m_stride + i) * tile_bytes;
            }
            kt.gf8_mul_add_batch(cp.ri, m1, m1, x_ptrs, y_ptrs, n_bytes, false);
            kt.gf8_mul_add_batch(cp.a0, m1, m1, y_ro,   e_ptrs, n_bytes, false);
            kt.gf8_mul_add_batch(cp.a1, m1, m1, y_ro,   t_ptrs, n_bytes, false);
            kt.e16_xor_mul_gamma_pow_aos(2u, t, err, total_k);
            kt.gf8_mul_add_batch(cp.a2, m1, m1, y_ro,   t_ptrs, n_bytes, false);
            kt.e16_xor_mul_gamma_pow_aos(4u, t, err, total_k);

            kt.gf8_mul_add_batch(cp.q1, m1, m1, y_ro, t_ptrs, n_bytes, false);
            kt.e16_xor_mul_gamma_pow_aos(2u, t, Y, total_k);
            kt.gf8_mul_add_batch(cp.q2, m1, m1, y_ro, t_ptrs, n_bytes, false);
            kt.e16_xor_mul_gamma_pow_aos(4u, t, Y, total_k);
            kt.gf8_mul_add_batch(cp.q4, m1, m1, y_ro, t_ptrs, n_bytes, false);
            kt.e16_xor_mul_gamma_pow_aos(8u, t, Y, total_k);
            kt.gf8_mul_add_batch(cp.q8, m1, m1, y_ro, t_ptrs, n_bytes, false);
            kt.e16_xor_mul_gamma_pow_aos(16u, t, Y, total_k);

            for (uint32_t i = 0u; i < m1; ++i) {
                uint8_t* dst_cell = D_aos + static_cast<size_t>((m1 + j) * m_stride + i) * tile_bytes;
                kt.xor_diff(y_ptrs[i], e_ptrs[i], dst_cell, n_bytes);
            }
        }
        return;
    }

    // Multi-column batched Cross solve across b_cols <= m2 columns at once!
    const size_t max_b_sz = work_bytes / (static_cast<size_t>(4u) * m1 * n_bytes);
    const uint32_t max_b = (max_b_sz >= m2) ? m2 : static_cast<uint32_t>(max_b_sz);
    for (uint32_t j0 = 0u; j0 < m2; j0 += max_b) {
        const uint32_t b_cols = (m2 - j0 < max_b) ? (m2 - j0) : max_b;
        const size_t pitch = static_cast<size_t>(b_cols) * n_bytes;
        const size_t total_k = static_cast<size_t>(m1) * pitch;
        uint8_t* Xb  = work_buf;
        uint8_t* Y   = Xb  + total_k;
        uint8_t* t   = Y   + total_k;
        uint8_t* err = t   + total_k;
        const uint8_t* x_ro[16];
        const uint8_t* y_ro[16];
        uint8_t* y_ptrs[16];
        uint8_t* t_ptrs[16];
        uint8_t* e_ptrs[16];
        for (uint32_t i = 0u; i < m1; ++i) {
            uint8_t* xi = Xb + static_cast<size_t>(i) * pitch;
            for (uint32_t bj = 0u; bj < b_cols; ++bj) {
                memcpy(xi + static_cast<size_t>(bj) * n_bytes,
                       D_aos + static_cast<size_t>((m1 + j0 + bj) * m_stride + i) * tile_bytes,
                       n_bytes);
            }
            x_ro[i]   = xi;
            y_ptrs[i] = Y   + static_cast<size_t>(i) * pitch;
            y_ro[i]   = y_ptrs[i];
            t_ptrs[i] = t   + static_cast<size_t>(i) * pitch;
            e_ptrs[i] = err + static_cast<size_t>(i) * pitch;
        }
        kt.gf8_mul_add_batch(cp.ri, m1, m1, x_ro, y_ptrs, pitch, false);
        kt.gf8_mul_add_batch(cp.a0, m1, m1, y_ro, e_ptrs, pitch, false);
        kt.gf8_mul_add_batch(cp.a1, m1, m1, y_ro, t_ptrs, pitch, false);
        kt.e16_xor_mul_gamma_pow_aos(2u, t, err, total_k);
        kt.gf8_mul_add_batch(cp.a2, m1, m1, y_ro, t_ptrs, pitch, false);
        kt.e16_xor_mul_gamma_pow_aos(4u, t, err, total_k);

        kt.gf8_mul_add_batch(cp.q1, m1, m1, y_ro, t_ptrs, pitch, false);
        kt.e16_xor_mul_gamma_pow_aos(2u, t, Y, total_k);
        kt.gf8_mul_add_batch(cp.q2, m1, m1, y_ro, t_ptrs, pitch, false);
        kt.e16_xor_mul_gamma_pow_aos(4u, t, Y, total_k);
        kt.gf8_mul_add_batch(cp.q4, m1, m1, y_ro, t_ptrs, pitch, false);
        kt.e16_xor_mul_gamma_pow_aos(8u, t, Y, total_k);
        kt.gf8_mul_add_batch(cp.q8, m1, m1, y_ro, t_ptrs, pitch, false);
        kt.e16_xor_mul_gamma_pow_aos(16u, t, Y, total_k);

        kt.xor_acc(Y, err, total_k);
        for (uint32_t i = 0u; i < m1; ++i) {
            const uint8_t* yi = Y + static_cast<size_t>(i) * pitch;
            for (uint32_t bj = 0u; bj < b_cols; ++bj) {
                memcpy(D_aos + static_cast<size_t>((m1 + j0 + bj) * m_stride + i) * tile_bytes,
                       yi + static_cast<size_t>(bj) * n_bytes,
                       n_bytes);
            }
        }
    }
}

inline LynxResult check_t16_subpacket_bytes(size_t subpacket_bytes) noexcept {
    if (subpacket_bytes < kT16SymbolBytes || (subpacket_bytes % kT16SymbolBytes) != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    return check_subpacket_bytes(subpacket_bytes, kT16Alpha, nullptr);
}

} // namespace

// ============================================================================
// Preserved +0 B Workspace Size Contracts
// ============================================================================

size_t t16_simd_encode_ws_bytes() noexcept {
    // Legacy exact size: 396,288 B (387 KiB). Fused 64-stripe encode uses <= 363,520 B (355 KiB)!
    return align64(3u * 256u * kT16LegacyTileBytes) +
           align64(2u * kT16LegacyTileBytes) +
           align64(2u * 16u * kT16LegacySoaStride);
}

size_t t16_simd_verify_ws_bytes() noexcept {
    return align64(64u);
}

size_t t16_simd_repair_ws_bytes() noexcept {
    return t16_simd_decode_ws_bytes();
}

size_t t16_simd_decode_ws_bytes() noexcept {
    // Legacy exact size: 1,352,192 B (1,320.5 KiB).
    return align64(3u * 256u * 256u) +
           align64(256u * kT16LegacyTileBytes) +
           align64(256u * kT16LegacyTileBytes) +
           align64(256u * kT16LegacyTileBytes) +
           align64(256u * kT16LegacyTileBytes) +
           align64(39u * kT16LegacyTileBytes) +
           align64(16u * 256u * kT16LegacySoaStride) +
           align64(16u * 256u * kT16LegacySoaStride) +
           align64(5u * 256u * kT16LegacySoaStride) +
           align64(4u * kT16LegacyTileBytes) +
           align64(3u * 16u * kT16LegacySoaStride);
}

// ============================================================================
// 1. Fused Zero-Cp / 2-Mul z^-2 Encode (230_flat_t16)
// ============================================================================

LynxResult t16_encode_simd(const FlatT16Plan&                plan,
                           const lynx_internal::KernelTable& kt,
                           const uint8_t* const*             data_shards,
                           uint8_t* const*                   parity_shards,
                           size_t                            subpacket_bytes,
                           void*                             ws,
                           size_t                            ws_bytes) noexcept {
    const LynxResult sz_r = check_t16_subpacket_bytes(subpacket_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    const size_t req = t16_simd_encode_ws_bytes();
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    (void)plan;

    // 1-pass 64-stripe (1,024 B AoS) zero-RMW native-AoS streaming layout:
    //   U_buf[120 * 1 KiB] = 120 KiB + D_buf[120 * 1 KiB] = 120 KiB
    //   + y0_buf[16 * 1 KiB] = 16 KiB + dx_buf[16 * 1 KiB] = 16 KiB + 2 * 1 KiB = 274 KiB <= 387 KiB!
    //   Every parity byte in parity_shards[0..15] is written STRICTLY ONCE (0 cold-DRAM parity RMW!).
    static constexpr size_t kEncTileStripes = 88u;
    static constexpr size_t kTileMaxBytes   = kEncTileStripes * kT16SymbolBytes; // 1,408 B (22 * 64 B, 385.8 KiB <= 387 KiB)
    uint8_t* ptr = static_cast<uint8_t*>(ws);
    uint8_t* U_buf    = ptr; ptr += align64(120u * kTileMaxBytes);
    uint8_t* D_buf    = ptr; ptr += align64(120u * kTileMaxBytes);
    uint8_t* y0_buf   = ptr; ptr += align64(16u * kTileMaxBytes);
    uint8_t* dx_buf   = ptr; ptr += align64(16u * kTileMaxBytes);
    uint8_t* tmp_aos   = ptr; ptr += align64(kTileMaxBytes);
    uint8_t* x_scratch = ptr; /* >= 5,504 B remaining within 396,288 B t16_simd_encode_ws_bytes() */

    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    const uint8_t* data_in[kT16K];
    uint8_t* y0_ptrs[kT16R];
    uint8_t* dx_ptrs[kT16R];
    for (uint32_t g = 0u; g < kT16R; ++g) {
        y0_ptrs[g] = y0_buf + static_cast<size_t>(g) * kTileMaxBytes;
        dx_ptrs[g] = dx_buf + static_cast<size_t>(g) * kTileMaxBytes;
    }

    for (size_t st = 0u; st < num_stripes; st += kEncTileStripes) {
        const size_t n_st = (num_stripes - st < kEncTileStripes)
                                ? (num_stripes - st)
                                : kEncTileStripes;
        const size_t n_bytes  = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;

        for (uint32_t t = 0u; t < kT16Alpha; ++t) {
            const size_t plane_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;
            for (uint32_t d = 0u; d < kT16K; ++d) {
                data_in[d] = data_shards[d] + plane_off;
            }
            t16_run_cauchy145(kt, data_in, y0_ptrs, dx_ptrs, true, n_bytes, x_scratch);

            // Diagonal g == t: P_t[t] = dx[t] ^ z^-1 * Y0[t][t] (1 single write, 0 cold-DRAM read!)
            kt.e16_mul_z_inv_aos(y0_ptrs[t], tmp_aos, n_bytes);
            kt.xor_diff(dx_ptrs[t], tmp_aos, parity_shards[t] + plane_off, n_bytes);

            // Upper g > t: stage Y0[g][t] AND dx[g] in L2-resident workspace for later pairing at plane g
            for (uint32_t g = t + 1u; g < kT16Alpha; ++g) {
                const size_t pidx = static_cast<size_t>(pair_idx16(t, g)) * kTileMaxBytes;
                memcpy(U_buf + pidx, y0_ptrs[g], n_bytes);
                memcpy(D_buf + pidx, dx_ptrs[g], n_bytes);
            }

            // Lower p < t: solve coupled pair (p, t) & (t, p) in 100% native AoS (0 transposes, 0 RMW!)
            //   A = Y0[t][p], D_pt = dx_from_plane_p[t], B = Y0[p][t] = y0_ptrs[p]
            //   X = z^-2 * (B ^ gamma * A)  -> P_p[t] = dx_ptrs[p] ^ X
            //   W = A ^ gamma * X           -> P_t[p] = D_pt ^ A ^ (gamma * X)
            for (uint32_t p = 0u; p < t; ++p) {
                const size_t pidx = static_cast<size_t>(pair_idx16(p, t)) * kTileMaxBytes;
                lynx_internal::e16_coupled_pair_inv_shift_dispatch(
                    kt.isa,
                    U_buf + pidx,
                    y0_ptrs[p],
                    dx_ptrs[p],
                    D_buf + pidx,
                    parity_shards[p] + plane_off,
                    parity_shards[t] + static_cast<size_t>(p) * subpacket_bytes + byte_off,
                    n_bytes);
            }
        }
    }
    return LYNX_SUCCESS;
}

// ============================================================================
// 2. 1-Pass Zero-Transpose Native-AoS Full Parity-Check Verification (+0 B ws)
// ============================================================================

namespace {

LynxResult t16_verify_onepass_core(const lynx_internal::KernelTable& kt,
                                   const uint8_t* const*             shards,
                                   size_t                            subpacket_bytes,
                                   size_t                            num_stripes,
                                   size_t                            ver_stripes,
                                   uint8_t*                          GY_saved,
                                   uint8_t*                          S_saved,
                                   uint8_t*                          y0_buf,
                                   uint8_t*                          dx_buf,
                                   uint8_t*                          tmp_aos,
                                   uint8_t*                          s_now,
                                   uint8_t*                          gy_now,
                                   uint8_t*                          x_scratch,
                                   size_t*                           witness = nullptr) noexcept {
    const size_t tile_bytes = ver_stripes * kT16SymbolBytes;
    const uint8_t* data_in[kT16K];
    uint8_t* y0_ptrs[kT16R];
    uint8_t* dx_ptrs[kT16R];
    for (uint32_t g = 0u; g < kT16R; ++g) {
        y0_ptrs[g] = y0_buf + static_cast<size_t>(g) * tile_bytes;
        dx_ptrs[g] = dx_buf + static_cast<size_t>(g) * tile_bytes;
    }

    for (size_t st = 0u; st < num_stripes; st += ver_stripes) {
        const size_t n_st = (num_stripes - st < ver_stripes)
                                ? (num_stripes - st)
                                : ver_stripes;
        const size_t n_bytes  = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;
        const auto mismatch = [&](const uint8_t* a, const uint8_t* b) noexcept {
            if (memcmp(a, b, n_bytes) == 0) return false;
            if (witness) {
                size_t i = 0;
                while (a[i] == b[i]) ++i;
                *witness = st + i / kT16SymbolBytes;
            }
            return true;
        };

        for (uint32_t t = 0u; t < kT16Alpha; ++t) {
            const size_t t_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;
            for (uint32_t d = 0u; d < kT16K; ++d) {
                data_in[d] = shards[d] + t_off;
            }
            t16_run_cauchy145(kt, data_in, y0_ptrs, dx_ptrs, true, n_bytes, x_scratch);

            // Diagonal g == t: check S[t][t] == gamma * Y[t][t] immediately in L1d!
            {
                const uint8_t* par_t = shards[kT16K + t] + t_off;
                kt.xor_diff(par_t, dx_ptrs[t], tmp_aos, n_bytes);
                kt.xor_diff(tmp_aos, y0_ptrs[t], s_now, n_bytes);
                kt.e16_mul_gamma_aos(tmp_aos, gy_now, n_bytes);
                if (mismatch(s_now, gy_now)) {
                    return LYNX_INTEGRITY_FAILURE;
                }
            }

            // Lower p < t: check BOTH S[t][p] == GY_saved(p,t) AND S_saved(p,t) == gamma * Y[p][t]!
            for (uint32_t p = 0u; p < t; ++p) {
                const size_t idx_off = static_cast<size_t>(pair_idx16(p, t)) * tile_bytes;
                const uint8_t* par_p = shards[kT16K + p] + t_off;
                kt.xor_diff(par_p, dx_ptrs[p], tmp_aos, n_bytes);
                kt.xor_diff(tmp_aos, y0_ptrs[p], s_now, n_bytes);
                if (mismatch(s_now, GY_saved + idx_off)) {
                    return LYNX_INTEGRITY_FAILURE;
                }
                kt.e16_mul_gamma_aos(tmp_aos, gy_now, n_bytes);
                if (mismatch(S_saved + idx_off, gy_now)) {
                    return LYNX_INTEGRITY_FAILURE;
                }
            }

            // Upper g > t: stage GY_saved(t,g) = gamma * Y[g][t] and S_saved(t,g) = S[t][g]
            for (uint32_t g = t + 1u; g < kT16Alpha; ++g) {
                const size_t idx_off = static_cast<size_t>(pair_idx16(t, g)) * tile_bytes;
                const uint8_t* par_g = shards[kT16K + g] + t_off;
                kt.xor_diff(par_g, dx_ptrs[g], tmp_aos, n_bytes);
                kt.xor_diff(tmp_aos, y0_ptrs[g], S_saved + idx_off, n_bytes);
                kt.e16_mul_gamma_aos(tmp_aos, GY_saved + idx_off, n_bytes);
            }
        }
    }
    return LYNX_SUCCESS;
}

LYNX_NOINLINE LynxResult t16_verify_compact_stack(const lynx_internal::KernelTable& kt,
                                                  const uint8_t* const*             shards,
                                                  size_t                            subpacket_bytes,
                                                  size_t                            num_stripes) noexcept {
    static constexpr size_t kStkTileBytes = kT16VerStackStripes * kT16SymbolBytes; // 64 B/row across 35 stack buffers = 2,240 B total
    alignas(64) uint8_t y0_buf[16u * kStkTileBytes];
    alignas(64) uint8_t dx_buf[16u * kStkTileBytes];
    alignas(64) uint8_t tmp_aos[kStkTileBytes];
    alignas(64) uint8_t s_now[kStkTileBytes];
    alignas(64) uint8_t gy_now[kStkTileBytes];

    const uint8_t* data_in[kT16K];
    uint8_t* y0_ptrs[kT16R];
    uint8_t* dx_ptrs[kT16R];
    for (uint32_t g = 0u; g < kT16R; ++g) {
        y0_ptrs[g] = y0_buf + static_cast<size_t>(g) * kStkTileBytes;
        dx_ptrs[g] = dx_buf + static_cast<size_t>(g) * kStkTileBytes;
    }

    for (size_t st = 0u; st < num_stripes; st += kT16VerStackStripes) {
        const size_t n_st     = (num_stripes - st < kT16VerStackStripes) ? (num_stripes - st) : kT16VerStackStripes;
        const size_t n_bytes  = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;

        for (uint32_t t = 0u; t < kT16Alpha; ++t) {
            const size_t t_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;
            for (uint32_t d = 0u; d < kT16K; ++d) {
                data_in[d] = shards[d] + t_off;
            }
            t16_run_cauchy145(kt, data_in, y0_ptrs, dx_ptrs, true, n_bytes);

            for (uint32_t p = 0u; p < kT16Alpha; ++p) {
                const uint8_t* par_p = shards[kT16K + p] + t_off;
                kt.xor_diff(par_p, dx_ptrs[p], tmp_aos, n_bytes);
                kt.xor_diff(tmp_aos, y0_ptrs[p], s_now, n_bytes);
                if (p != t) {
                    const size_t p_off = static_cast<size_t>(p) * subpacket_bytes + byte_off;
                    const uint8_t* g5[5] = {
                        shards[kT16K + t] + p_off,
                        shards[t]         + p_off,
                        shards[t + 16u]   + p_off,
                        shards[t + 32u]   + p_off,
                        shards[t + 48u]   + p_off
                    };
                    kt.xor_multi_region(tmp_aos, g5, 5u, n_bytes, false);
                }
                kt.e16_mul_gamma_aos(tmp_aos, gy_now, n_bytes);
                if (memcmp(s_now, gy_now, n_bytes) != 0) {
                    return LYNX_INTEGRITY_FAILURE;
                }
            }
        }
    }
    return LYNX_SUCCESS;
}

} // namespace

static LynxResult check_syndrome(const FlatT16Plan&                plan,
                           const lynx_internal::KernelTable& kt,
                           const uint8_t* const*             shards,
                           size_t                            subpacket_bytes,
                           void*                             ws,
                           size_t                            ws_bytes, size_t* witness) noexcept {
    const LynxResult sz_r = check_t16_subpacket_bytes(subpacket_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    (void)plan;

    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    auto need_for = [](size_t v_st) noexcept -> size_t {
        const size_t tb = v_st * kT16SymbolBytes;
        return 2u * align64(120u * tb) + 2u * align64(16u * tb) + 3u * align64(tb) + 4096u;
    };
    const size_t need_256 = need_for(256u); // 1,126,400 B <= 1,352,192 B decode ws!
    const size_t need_128 = need_for(128u); //   563,200 B
    const size_t need_64  = need_for(64u);  //   281,600 B

    if (ws != nullptr && ws_bytes >= need_64) {
        const size_t ver_stripes = (ws_bytes >= need_256 && num_stripes > 128u)
                                       ? size_t{256u}
                                       : ((ws_bytes >= need_128 && num_stripes > 64u)
                                              ? size_t{128u}
                                              : size_t{64u});
        const size_t tb = ver_stripes * kT16SymbolBytes;
        uint8_t* ptr = static_cast<uint8_t*>(ws);
        uint8_t* GY_saved = ptr; ptr += align64(120u * tb);
        uint8_t* S_saved  = ptr; ptr += align64(120u * tb);
        uint8_t* y0_buf   = ptr; ptr += align64(16u * tb);
        uint8_t* dx_buf   = ptr; ptr += align64(16u * tb);
        uint8_t* tmp_aos  = ptr; ptr += align64(tb);
        uint8_t* s_now     = ptr; ptr += align64(tb);
        uint8_t* gy_now    = ptr; ptr += align64(tb);
        uint8_t* x_scratch = ptr;
        return t16_verify_onepass_core(kt, shards, subpacket_bytes, num_stripes, ver_stripes,
                                       GY_saved, S_saved, y0_buf, dx_buf, tmp_aos, s_now, gy_now, x_scratch, witness);
    }

    if (witness) return LYNX_WORKSPACE_TOO_SMALL;
    return t16_verify_compact_stack(kt, shards, subpacket_bytes, num_stripes);
}

LynxResult t16_verify_simd(const FlatT16Plan&                plan,
                           const lynx_internal::KernelTable& kt,
                           const uint8_t* const*             shards,
                           size_t                            subpacket_bytes,
                           void*                             ws,
                           size_t                            ws_bytes) noexcept {
    return check_syndrome(plan, kt, shards, subpacket_bytes, ws, ws_bytes, nullptr);
}

LynxResult t16_locate_one(const FlatT16Plan& plan, const lynx_internal::KernelTable& kt,
                          const uint8_t* const* shards, size_t subpacket_bytes,
                          void* ws, size_t ws_bytes, uint32_t* node) noexcept {
    size_t stripe = 0;
    const auto rc = check_syndrome(plan, kt, shards, subpacket_bytes, ws, ws_bytes, &stripe);
    if (rc == LYNX_SUCCESS) {
        *node = kT16N;
        return rc;
    }
    if (rc != LYNX_INTEGRITY_FAILURE) return rc;

    // Reuse verification scratch for the 16 by 16 syndrome of one
    // nonzero E16 symbol. S[p,t] = V[p,c] x[t] + [t=g] gamma x[p].
    auto* syn = static_cast<E16*>(ws);
    uint8_t* scratch = static_cast<uint8_t*>(ws) + 256u * sizeof(E16);
    const uint8_t* data[kT16K];
    uint8_t* column[kT16R];
    for (uint32_t t = 0; t < kT16Alpha; ++t) {
        const size_t off = t * subpacket_bytes + stripe * sizeof(E16);
        for (uint32_t d = 0; d < kT16K; ++d) data[d] = shards[d] + off;
        for (uint32_t p = 0; p < kT16R; ++p) column[p] = syn[t * 16u + p].c;
        t16_run_cauchy145(kt, data, column, nullptr, false, sizeof(E16), scratch);
        for (uint32_t p = 0; p < kT16R; ++p) {
            kt.xor_acc(column[p], shards[kT16K + p] + off, sizeof(E16));
            E16 sum = e16_zero();
            for (uint32_t h = t; h < kT16N; h += kT16Alpha) {
                E16 v;
                memcpy(v.c, shards[h] + p * subpacket_bytes + stripe * sizeof(E16), sizeof(E16));
                sum = e16_add(sum, v);
            }
            syn[t * 16u + p] = e16_add(syn[t * 16u + p], e16_mul_gamma(sum));
        }
    }
    for (uint32_t c = 0; c < kT16N; ++c) {
        const uint32_t g = c % kT16Alpha;
        const E16 xg = e16_mul(syn[g * 16u + g], plan.single_diag_inv[c]);
        bool match = true;
        for (uint32_t t = 0; match && t < kT16Alpha; ++t) {
            if (t == g) continue;
            const E16 xt = e16_mul(plan.gamma_inv,
                e16_add(syn[g * 16u + t], e16_scale(plan.V[t][c], xg)));
            for (uint32_t p = 0; p < kT16R; ++p) {
                if (!e16_eq(e16_scale(plan.V[p][c], xt), syn[t * 16u + p])) {
                    match = false;
                    break;
                }
            }
        }
        if (match) {
            *node = t16_alg_to_ext(c);
            return LYNX_SUCCESS;
        }
    }
    return LYNX_UNCORRECTABLE;
}

// ============================================================================
// 3. 256-Stripe Single-Node Repair (0-Transpose AoS + 0-Gamma Telescoping, 8.6875S)
// ============================================================================

LYNX_NOINLINE LynxResult t16_repair_single_planes_core(
    const FlatT16Plan&                plan,
    const lynx_internal::KernelTable& kt,
    uint32_t                          target_ext,
    const uint8_t* const              helper_planes[kT16N][kT16Alpha],
    uint8_t*                          target_out,
    size_t                            subpacket_bytes,
    void*                             ws,
    size_t                            ws_bytes,
    uint32_t*                         out_planes_read) noexcept {
    const LynxResult sz_r = check_t16_subpacket_bytes(subpacket_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (ws == nullptr || ws_bytes < kT16InternalRepairWsBytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const uint32_t f_alg = t16_ext_to_alg(target_ext);
    const uint32_t g = f_alg % kT16Alpha;
    const uint32_t planes_read = 4u * kT16Alpha + 75u;

    static constexpr size_t kTileBytes = kT16RepStripes * kT16SymbolBytes; // 4,096 B
    uint8_t* ptr = static_cast<uint8_t*>(ws);
    uint8_t* rhs_buf  = ptr; ptr += align64(16u * kTileBytes);
    uint8_t* x_fg_buf = ptr; ptr += align64(kTileBytes);
    uint8_t* tmp_aos  = ptr; ptr += align64(kTileBytes);
    uint8_t* soa_in   = ptr; ptr += align64(16u * kT16RepStripes);
    uint8_t* soa_out  = ptr; ptr += align64(16u * kT16RepStripes);
    uint8_t* x_t4_buf = ptr;

    uint8_t mat_diag_inv[256];
    build_e16_mul_matrix(plan.single_diag_inv[f_alg], mat_diag_inv);

    uint32_t peer_exts[4];
    uint32_t peer_cnt = 0u;
    for (uint32_t c = 0u; c < kT16N; ++c) {
        if (c != f_alg && (c % kT16Alpha) == g) {
            peer_exts[peer_cnt++] = t16_alg_to_ext(c);
        }
    }

    uint8_t* rhs_ptrs[16];
    for (uint32_t p = 0u; p < 16u; ++p) {
        rhs_ptrs[p] = rhs_buf + static_cast<size_t>(p) * kTileBytes;
    }
    const uint8_t* data_g[kT16K];
    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;

    for (size_t st = 0u; st < num_stripes; st += kT16RepStripes) {
        const size_t n_st = (num_stripes - st < kT16RepStripes)
                                ? (num_stripes - st)
                                : kT16RepStripes;
        const size_t n_bytes  = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;

        for (uint32_t d = 0u; d < kT16K; ++d) {
            data_g[d] = ((kT16R + d) == f_alg) ? nullptr : (helper_planes[d][g] + byte_off);
        }
        t16_run_cauchy145(kt, data_g, rhs_ptrs, nullptr, false, n_bytes, x_t4_buf);
        for (uint32_t p = 0u; p < kT16R; ++p) {
            if (p != f_alg) {
                kt.xor_acc(rhs_ptrs[p], helper_planes[kT16K + p][g] + byte_off, n_bytes);
            }
        }

        // Only plane g needs gamma * peer_sum(g); planes p != g use 0-gamma telescoping!
        {
            const uint8_t* p4[4] = {
                helper_planes[peer_exts[0]][g] + byte_off,
                helper_planes[peer_exts[1]][g] + byte_off,
                helper_planes[peer_exts[2]][g] + byte_off,
                helper_planes[peer_exts[3]][g] + byte_off
            };
            kt.xor_multi_region(tmp_aos, p4, 4u, n_bytes, false);
            kt.e16_mul_gamma_aos(tmp_aos, tmp_aos, n_bytes);
            kt.xor_acc(rhs_ptrs[g], tmp_aos, n_bytes);
        }

        e16_mul_const_aos(kt, mat_diag_inv, rhs_ptrs[g], x_fg_buf,
                          n_st, soa_in, soa_out, kT16RepStripes);
        memcpy(target_out + static_cast<size_t>(g) * subpacket_bytes + byte_off, x_fg_buf, n_bytes);

        // Planes p != g: x_f[p] = gamma^-1 * (rhs[p] ^ V[p][f] * x_fg) ^ peer_sum[p] (0 transposes!)
        for (uint32_t p = 0u; p < kT16Alpha; ++p) {
            if (p == g) {
                continue;
            }
            const uint8_t vf = plan.V[p][f_alg];
            if (vf != 0u) {
                kt.gf8_muladd(rhs_ptrs[p], x_fg_buf, vf, n_bytes);
            }
            uint8_t* dst_p = target_out + static_cast<size_t>(p) * subpacket_bytes + byte_off;
            kt.e16_mul_gamma_inv_aos(rhs_ptrs[p], tmp_aos, n_bytes);
            const uint8_t* p5[5] = {
                tmp_aos,
                helper_planes[peer_exts[0]][p] + byte_off,
                helper_planes[peer_exts[1]][p] + byte_off,
                helper_planes[peer_exts[2]][p] + byte_off,
                helper_planes[peer_exts[3]][p] + byte_off
            };
            kt.xor_multi_region(dst_p, p5, 5u, n_bytes, false);
        }
    }

    if (out_planes_read != nullptr) {
        *out_planes_read = planes_read;
    }
    return LYNX_SUCCESS;
}

LynxResult t16_repair_single_planes_simd(const FlatT16Plan&                plan,
                                         const lynx_internal::KernelTable& kt,
                                         uint32_t                          target_ext,
                                         const uint8_t* const              helper_planes[kT16N][kT16Alpha],
                                         uint8_t*                          target_out,
                                         size_t                            subpacket_bytes,
                                         void*                             ws,
                                         size_t                            ws_bytes,
                                         uint32_t*                         out_planes_read) noexcept {
    const LynxResult sz_r = check_t16_subpacket_bytes(subpacket_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    const size_t req = t16_simd_repair_ws_bytes();
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    return t16_repair_single_planes_core(
        plan, kt, target_ext, helper_planes, target_out,
        subpacket_bytes, ws, ws_bytes, out_planes_read);
}

// ============================================================================
// 4. 256-Stripe Cross-Group 2-Node Repair (0-Transpose AoS + 64x64 Core, 16.75S)
// ============================================================================

struct T16CrossPairWsScratch {
    E16            mat4[4][4];
    E16            inv4[4][4];
    uint8_t        blk16[256];
    uint32_t       peers1[4];
    uint32_t       peers2[4];
    uint8_t*       rhs1_p[16];
    uint8_t*       rhs2_p[16];
    const uint8_t* data_g1[kT16K];
    const uint8_t* data_g2[kT16K];
    const uint8_t* core_in[64];
    uint8_t*       core_out[64];
    uint8_t        skip_d[64];
};

LYNX_NOINLINE LynxResult t16_repair_two_cross_group_planes_core(
    const FlatT16Plan&                plan,
    const lynx_internal::KernelTable& kt,
    uint32_t                          target1_ext,
    uint32_t                          target2_ext,
    const uint8_t* const              helper_planes[kT16N][kT16Alpha],
    uint8_t*                          target1_out,
    uint8_t*                          target2_out,
    size_t                            subpacket_bytes,
    void*                             ws,
    size_t                            ws_bytes,
    uint32_t*                         out_planes_read) noexcept {
    const LynxResult sz_r = check_t16_subpacket_bytes(subpacket_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (ws == nullptr || ws_bytes < kT16InternalRepairWsBytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const uint32_t f1 = t16_ext_to_alg(target1_ext);
    const uint32_t f2 = t16_ext_to_alg(target2_ext);
    const uint32_t g1 = f1 % kT16Alpha;
    const uint32_t g2 = f2 % kT16Alpha;
    if (g1 == g2) {
        return LYNX_INVALID_ARGUMENT;
    }

    const uint32_t planes_read = 8u * kT16Alpha + 70u * 2u;

    static constexpr size_t kTileBytes = kT16RepStripes * kT16SymbolBytes; // 4,096 B
    size_t rem_core = ws_bytes;
    uint8_t* ptr = align_ptr64(ws, &rem_core);
    if (ptr == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
    auto*    sc       = static_cast<T16CrossPairWsScratch*>(memmove(ptr, ptr, sizeof(T16CrossPairWsScratch)));
    ptr += align64(sizeof(T16CrossPairWsScratch));
    uint8_t* inv4_64  = ptr; ptr += align64(64u * 64u);
    uint8_t* rhs1_buf = ptr; ptr += align64(16u * kTileBytes);
    uint8_t* rhs2_buf = ptr; ptr += align64(16u * kTileBytes);
    uint8_t* u_buf    = ptr; ptr += align64(4u * kTileBytes);
    uint8_t* tmp_aos  = ptr; ptr += align64(kTileBytes);
    uint8_t* soa_in   = ptr; ptr += align64(64u * kT16RepStripes);
    uint8_t* soa_out  = ptr; ptr += align64(64u * kT16RepStripes);
    uint8_t* zero_buf = ptr; ptr += align64(kTileBytes);
    uint8_t* x_t4_buf = ptr;
    memset(zero_buf, 0, kTileBytes);

    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t c = 0u; c < 4u; ++c) {
            sc->mat4[r][c] = e16_zero();
        }
    }
    sc->mat4[0][0] = e16_add(e16_from_scalar(plan.V[g1][f1]), plan.gamma);
    sc->mat4[0][1] = e16_from_scalar(plan.V[g1][f2]);
    sc->mat4[1][0] = e16_from_scalar(plan.V[g2][f1]);
    sc->mat4[1][1] = e16_from_scalar(plan.V[g2][f2]);
    sc->mat4[1][2] = plan.gamma;
    sc->mat4[2][1] = plan.gamma;
    sc->mat4[2][2] = e16_from_scalar(plan.V[g1][f1]);
    sc->mat4[2][3] = e16_from_scalar(plan.V[g1][f2]);
    sc->mat4[3][2] = e16_from_scalar(plan.V[g2][f1]);
    sc->mat4[3][3] = e16_add(e16_from_scalar(plan.V[g2][f2]), plan.gamma);
    if (!e16_mat4_inv_simd(sc->mat4, sc->inv4)) {
        return LYNX_INTERNAL_ERROR;
    }

    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t c = 0u; c < 4u; ++c) {
            build_e16_mul_matrix(sc->inv4[r][c], sc->blk16);
            for (uint32_t br = 0u; br < 16u; ++br) {
                memcpy(inv4_64 + static_cast<size_t>((r * 16u + br) * 64u + c * 16u),
                       sc->blk16 + static_cast<size_t>(br) * 16u, 16u);
            }
        }
    }

    uint32_t p1_cnt = 0u, p2_cnt = 0u;
    for (uint32_t c = 0u; c < kT16N; ++c) {
        if (c == f1 || c == f2) {
            continue;
        }
        const uint32_t ext = t16_alg_to_ext(c);
        const uint32_t cg = c % kT16Alpha;
        if (cg == g1) {
            sc->peers1[p1_cnt++] = ext;
        } else if (cg == g2) {
            sc->peers2[p2_cnt++] = ext;
        }
    }

    for (uint32_t p = 0u; p < 16u; ++p) {
        sc->rhs1_p[p] = rhs1_buf + static_cast<size_t>(p) * kTileBytes;
        sc->rhs2_p[p] = rhs2_buf + static_cast<size_t>(p) * kTileBytes;
    }
    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    const uint32_t core_pls[2] = {g1, g2};

    for (size_t st = 0u; st < num_stripes; st += kT16RepStripes) {
        const size_t n_st = (num_stripes - st < kT16RepStripes)
                                ? (num_stripes - st)
                                : kT16RepStripes;
        const size_t n_bytes  = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;

        memset(sc->skip_d, 0, sizeof(sc->skip_d));
        for (uint32_t d = 0u; d < kT16K; ++d) {
            const uint32_t alg = kT16R + d;
            if (alg == f1 || alg == f2) {
                sc->skip_d[d]  = 1u;
                sc->data_g1[d] = zero_buf;
                sc->data_g2[d] = zero_buf;
            } else {
                sc->data_g1[d] = helper_planes[d][g1] + byte_off;
                sc->data_g2[d] = helper_planes[d][g2] + byte_off;
            }
        }
        t16_apply_vdata_adapt(plan, kt, sc->data_g1, sc->skip_d, rhs1_buf, kTileBytes, x_t4_buf, n_bytes);
        t16_apply_vdata_adapt(plan, kt, sc->data_g2, sc->skip_d, rhs2_buf, kTileBytes, x_t4_buf, n_bytes);
        for (uint32_t p = 0u; p < kT16R; ++p) {
            if (p != f1 && p != f2) {
                kt.xor_acc(sc->rhs1_p[p], helper_planes[kT16K + p][g1] + byte_off, n_bytes);
                kt.xor_acc(sc->rhs2_p[p], helper_planes[kT16K + p][g2] + byte_off, n_bytes);
            }
        }

        // Only planes {g1, g2} need gamma * peer_sum (4 native-AoS calls vs 32 SoA + 64 transposes!)
        for (uint32_t ci = 0u; ci < 2u; ++ci) {
            const uint32_t pl = core_pls[ci];
            const uint8_t* s1[4] = {
                helper_planes[sc->peers1[0]][pl] + byte_off,
                helper_planes[sc->peers1[1]][pl] + byte_off,
                helper_planes[sc->peers1[2]][pl] + byte_off,
                helper_planes[sc->peers1[3]][pl] + byte_off
            };
            kt.xor_multi_region(tmp_aos, s1, 4u, n_bytes, false);
            kt.e16_mul_gamma_aos(tmp_aos, tmp_aos, n_bytes);
            kt.xor_acc(sc->rhs1_p[pl], tmp_aos, n_bytes);

            const uint8_t* s2[4] = {
                helper_planes[sc->peers2[0]][pl] + byte_off,
                helper_planes[sc->peers2[1]][pl] + byte_off,
                helper_planes[sc->peers2[2]][pl] + byte_off,
                helper_planes[sc->peers2[3]][pl] + byte_off
            };
            kt.xor_multi_region(tmp_aos, s2, 4u, n_bytes, false);
            kt.e16_mul_gamma_aos(tmp_aos, tmp_aos, n_bytes);
            kt.xor_acc(sc->rhs2_p[pl], tmp_aos, n_bytes);
        }

        // Solve 4x4 E_16 core via ONE 64x64 GF8 matvec on `n_st` (= 256 B = 4xZMM)
        const uint8_t* core_rhs[4] = {sc->rhs1_p[g1], sc->rhs1_p[g2], sc->rhs2_p[g1], sc->rhs2_p[g2]};
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint8_t* dl[16];
            for (uint32_t k = 0u; k < 16u; ++k) {
                dl[k] = soa_in + static_cast<size_t>(c * 16u + k) * n_st;
                sc->core_in[c * 16u + k]  = dl[k];
                sc->core_out[c * 16u + k] = soa_out + static_cast<size_t>(c * 16u + k) * n_st;
            }
            kt.aos16_to_soa16(core_rhs[c], dl, n_st);
        }
        kt.gf8_mul_add_batch(inv4_64, 64u, 64u, sc->core_in, sc->core_out, n_st, false);

        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint8_t* sl[16];
            for (uint32_t k = 0u; k < 16u; ++k) {
                sl[k] = sc->core_out[r * 16u + k];
            }
            kt.soa16_to_aos16(sl, u_buf + static_cast<size_t>(r) * kTileBytes, n_st);
        }

        const uint8_t* u0 = u_buf + 0u * kTileBytes;
        const uint8_t* u1 = u_buf + 1u * kTileBytes;
        const uint8_t* u2 = u_buf + 2u * kTileBytes;
        const uint8_t* u3 = u_buf + 3u * kTileBytes;

        memcpy(target1_out + static_cast<size_t>(g1) * subpacket_bytes + byte_off, u0, n_bytes);
        memcpy(target2_out + static_cast<size_t>(g1) * subpacket_bytes + byte_off, u1, n_bytes);
        memcpy(target1_out + static_cast<size_t>(g2) * subpacket_bytes + byte_off, u2, n_bytes);
        memcpy(target2_out + static_cast<size_t>(g2) * subpacket_bytes + byte_off, u3, n_bytes);

        // 0-gamma native-AoS telescoping across all 14 remaining planes (0 transposes!)
        for (uint32_t p = 0u; p < kT16Alpha; ++p) {
            if (p == g1 || p == g2) {
                continue;
            }
            kt.gf8_muladd_2way(sc->rhs1_p[p], u0, plan.V[p][f1], u1, plan.V[p][f2], n_bytes);
            uint8_t* dst1 = target1_out + static_cast<size_t>(p) * subpacket_bytes + byte_off;
            kt.e16_mul_gamma_inv_aos(sc->rhs1_p[p], dst1, n_bytes);
            const uint8_t* s1[4] = {
                helper_planes[sc->peers1[0]][p] + byte_off,
                helper_planes[sc->peers1[1]][p] + byte_off,
                helper_planes[sc->peers1[2]][p] + byte_off,
                helper_planes[sc->peers1[3]][p] + byte_off
            };
            kt.xor_multi_region(dst1, s1, 4u, n_bytes, true);

            kt.gf8_muladd_2way(sc->rhs2_p[p], u2, plan.V[p][f1], u3, plan.V[p][f2], n_bytes);
            uint8_t* dst2 = target2_out + static_cast<size_t>(p) * subpacket_bytes + byte_off;
            kt.e16_mul_gamma_inv_aos(sc->rhs2_p[p], dst2, n_bytes);
            const uint8_t* s2[4] = {
                helper_planes[sc->peers2[0]][p] + byte_off,
                helper_planes[sc->peers2[1]][p] + byte_off,
                helper_planes[sc->peers2[2]][p] + byte_off,
                helper_planes[sc->peers2[3]][p] + byte_off
            };
            kt.xor_multi_region(dst2, s2, 4u, n_bytes, true);
        }
    }

    if (out_planes_read != nullptr) {
        *out_planes_read = planes_read;
    }
    return LYNX_SUCCESS;
}

LynxResult t16_repair_two_cross_group_planes_simd(const FlatT16Plan&                plan,
                                                  const lynx_internal::KernelTable& kt,
                                                  uint32_t                          target1_ext,
                                                  uint32_t                          target2_ext,
                                                  const uint8_t* const              helper_planes[kT16N][kT16Alpha],
                                                  uint8_t*                          target1_out,
                                                  uint8_t*                          target2_out,
                                                  size_t                            subpacket_bytes,
                                                  void*                             ws,
                                                  size_t                            ws_bytes,
                                                  uint32_t*                         out_planes_read) noexcept {
    const LynxResult sz_r = check_t16_subpacket_bytes(subpacket_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    const size_t req = t16_simd_repair_ws_bytes();
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    return t16_repair_two_cross_group_planes_core(
        plan, kt, target1_ext, target2_ext, helper_planes,
        target1_out, target2_out, subpacket_bytes, ws, ws_bytes, out_planes_read);
}

// ============================================================================
// 5. 256-Stripe Y5 Projected-Annihilator Same-Group 2-Node Repair (35-Cell Native AoS!)
// ============================================================================

struct T16SameGroupPairWsScratch {
    uint32_t       T_set[3];
    uint8_t        in_T[16];
    uint32_t       Q_list[13];
    int32_t        q_pos[16];
    uint32_t       E_Q[13];
    int32_t        eq_idx[kT16N];
    uint32_t       W_sub[4];
    uint8_t        is_omit_T[kT16N];
    uint8_t        V_QE[169];
    uint8_t        V_QE_inv[169];
    uint8_t        work13[169];
    uint8_t        B_Q[169];
    uint32_t       others[11];
    uint32_t       other_pe[11];
    uint8_t        mat_inv_1_ag[256];
    uint8_t        mat_inv_1_ag2[256];
    uint8_t        p_eval[kT16N];
    uint32_t       q_peers[13][5];
    uint32_t       q_peer_cnt[13];
    uint32_t       t_dir_exts[kT16N];
    uint8_t        t_dir_coeffs[kT16N];
    uint8_t        M_ab_2x2[4];
    uint8_t        M_oth_11x2[22];
    uint8_t        M_cd_11x2[22];
    uint8_t        skip_d[64];
    const uint8_t* data_q[kT16K];
    uint8_t*       s16_ptrs[16];
    uint8_t*       du_ptrs[11];
    uint8_t*       rhs2_ptrs[11];
    uint8_t*       in_w[16];
    const uint8_t* in_r[16];
    uint8_t*       out_w[16];
    const uint8_t* out_r[16];
    int32_t        u_to_iu[13];
    const uint8_t* g_ptrs[13];
    uint8_t        g_coeffs[13];
    const uint8_t* dir_ptrs[kT16N];
};

LYNX_NOINLINE LynxResult t16_repair_two_same_group_planes_core(
    const FlatT16Plan&                plan,
    const lynx_internal::KernelTable& kt,
    uint32_t                          target1_ext,
    uint32_t                          target2_ext,
    const uint8_t* const              helper_planes[kT16N][kT16Alpha],
    uint8_t*                          target1_out,
    uint8_t*                          target2_out,
    size_t                            subpacket_bytes,
    void*                             ws,
    size_t                            ws_bytes,
    uint32_t*                         out_planes_read) noexcept {
    const LynxResult sz_r = check_t16_subpacket_bytes(subpacket_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (ws == nullptr || ws_bytes < kT16InternalRepairWsBytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const uint32_t fa = t16_ext_to_alg(target1_ext);
    const uint32_t fb = t16_ext_to_alg(target2_ext);
    const uint32_t g = fa % kT16Alpha;
    if ((fb % kT16Alpha) != g) {
        return LYNX_INVALID_ARGUMENT;
    }

    // 256-stripe (4 KiB AoS) Y5 35-cell pruned layout (~704.5 KiB + ~3.5 KiB scratch << 1,216 KiB ws!):
    static constexpr size_t kTileBytes = kT16SameGrpStripes * kT16SymbolBytes; // 4,096 B
    size_t rem_core = ws_bytes;
    uint8_t* ptr = align_ptr64(ws, &rem_core);
    if (ptr == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
    auto*    sc        = static_cast<T16SameGroupPairWsScratch*>(memmove(ptr, ptr, sizeof(T16SameGroupPairWsScratch)));
    ptr += align64(sizeof(T16SameGroupPairWsScratch));
    uint8_t* X_fa      = ptr; ptr += align64(13u * kTileBytes);
    uint8_t* X_fb      = ptr; ptr += align64(13u * kTileBytes);
    uint8_t* UX_Q_on_T = ptr; ptr += align64(39u * kTileBytes);
    uint8_t* D_pg      = ptr; ptr += align64(13u * kTileBytes);
    uint8_t* D_u_pg    = ptr; ptr += align64(11u * kTileBytes);
    uint8_t* D_u_ph    = ptr; ptr += align64(11u * kTileBytes);
    uint8_t* Y_col_pg  = ptr; ptr += align64(13u * kTileBytes);
    uint8_t* s16_buf   = ptr; ptr += align64(16u * kTileBytes);
    uint8_t* tile_tmp  = ptr; ptr += align64(16u * kTileBytes);
    uint8_t* soa_in    = ptr; ptr += align64(16u * 11u * kT16SameGrpStripes);
    uint8_t* soa_out   = ptr; ptr += align64(16u * 11u * kT16SameGrpStripes);
    uint8_t* x_t4_buf  = ptr;

    if (g > 2u) {
        sc->T_set[0] = 0u; sc->T_set[1] = 1u; sc->T_set[2] = 2u;
    } else {
        sc->T_set[0] = 13u; sc->T_set[1] = 14u; sc->T_set[2] = 15u;
    }
    memset(sc->in_T, 0, sizeof(sc->in_T));
    sc->in_T[sc->T_set[0]] = 1u; sc->in_T[sc->T_set[1]] = 1u; sc->in_T[sc->T_set[2]] = 1u;

    for (uint32_t i = 0u; i < 16u; ++i) {
        sc->q_pos[i] = -1;
    }
    uint32_t q_cnt = 0u;
    for (uint32_t pl = 0u; pl < 16u; ++pl) {
        if (sc->in_T[pl] == 0u) {
            sc->q_pos[pl] = static_cast<int32_t>(q_cnt);
            sc->Q_list[q_cnt++] = pl;
        }
    }
    uint32_t h_keep = 0u;
    for (uint32_t i = 0u; i < 13u; ++i) {
        if (sc->Q_list[i] != g) {
            h_keep = sc->Q_list[i];
            break;
        }
    }

    uint32_t eq_cnt = 0u;
    sc->E_Q[eq_cnt++] = fa;
    sc->E_Q[eq_cnt++] = fb;
    for (uint32_t i = 0u; i < 13u; ++i) {
        if (sc->Q_list[i] != g && sc->Q_list[i] != h_keep) {
            sc->E_Q[eq_cnt++] = sc->Q_list[i];
        }
    }
    sort_u32_simd(sc->E_Q, 13u);

    for (uint32_t c = 0u; c < kT16N; ++c) {
        sc->eq_idx[c] = -1;
    }
    for (uint32_t pe = 0u; pe < 13u; ++pe) {
        sc->eq_idx[sc->E_Q[pe]] = static_cast<int32_t>(pe);
    }

    const uint32_t diff_ab = fa ^ fb;
    const uint32_t bits3[3] = {16u, 32u, 64u};
    uint32_t rem_bit = 0u;
    for (uint32_t i = 0u; i < 3u; ++i) {
        if ((diff_ab & bits3[i]) != 0u) {
            rem_bit = bits3[i];
            break;
        }
    }
    uint32_t j_bit = 0u;
    uint32_t k_bit = 0u;
    for (uint32_t i = 0u; i < 3u; ++i) {
        if (bits3[i] != rem_bit) {
            if (j_bit == 0u) j_bit = bits3[i];
            else             k_bit = bits3[i];
        }
    }
    sc->W_sub[0] = 0u;
    sc->W_sub[1] = j_bit;
    sc->W_sub[2] = k_bit;
    sc->W_sub[3] = j_bit ^ k_bit;

    memset(sc->is_omit_T, 0, sizeof(sc->is_omit_T));
    sc->is_omit_T[fa] = 1u;
    sc->is_omit_T[fb] = 1u;
    for (uint32_t r_grp = 0u; r_grp < 16u; ++r_grp) {
        if (r_grp != g) {
            sc->is_omit_T[r_grp] = 1u;
            sc->is_omit_T[r_grp ^ j_bit] = 1u;
            sc->is_omit_T[r_grp ^ k_bit] = 1u;
        }
    }

    const uint32_t planes_read = 13u * 67u + 3u * 33u;

    for (uint32_t ri = 0u; ri < 13u; ++ri) {
        for (uint32_t ci = 0u; ci < 13u; ++ci) {
            sc->V_QE[ri * 13u + ci] = plan.V[sc->Q_list[ri]][sc->E_Q[ci]];
        }
    }
    if (!gf8_mat_inv(sc->V_QE, sc->V_QE_inv, 13u, sc->work13)) {
        return LYNX_INTERNAL_ERROR;
    }

    memset(sc->B_Q, 0, sizeof(sc->B_Q));
    for (uint32_t pe = 0u; pe < 13u; ++pe) {
        const uint32_t ge_pos = static_cast<uint32_t>(sc->q_pos[sc->E_Q[pe] % 16u]);
        for (uint32_t cq = 0u; cq < 13u; ++cq) {
            sc->B_Q[ge_pos * 13u + cq] = static_cast<uint8_t>(
                sc->B_Q[ge_pos * 13u + cq] ^ sc->V_QE_inv[pe * 13u + cq]);
        }
    }

    const uint32_t pg = static_cast<uint32_t>(sc->q_pos[g]);
    const uint32_t ph = static_cast<uint32_t>(sc->q_pos[h_keep]);
    uint32_t oc = 0u;
    for (uint32_t u = 0u; u < 13u; ++u) {
        if (u != pg && u != ph) {
            sc->others[oc]   = u;
            sc->other_pe[oc] = static_cast<uint32_t>(sc->eq_idx[sc->Q_list[u]]);
            ++oc;
        }
    }

    const uint8_t bq_a = sc->B_Q[pg * 13u + pg];
    const uint8_t bq_b = sc->B_Q[pg * 13u + ph];
    const E16 g2_e16 = e16_mul(plan.gamma, plan.gamma);
    E16 inv_1_ag{};
    E16 inv_1_ag2{};
    if (!e16_inv(e16_add(e16_one(), e16_scale(bq_a, plan.gamma)), &inv_1_ag) ||
        !e16_inv(e16_add(e16_one(), e16_scale(bq_a, g2_e16)), &inv_1_ag2)) {
        return LYNX_INTERNAL_ERROR;
    }
    build_e16_mul_matrix(inv_1_ag, sc->mat_inv_1_ag);
    build_e16_mul_matrix(inv_1_ag2, sc->mat_inv_1_ag2);

    for (uint32_t x = 0u; x < kT16N; ++x) {
        uint8_t prod = 1u;
        for (uint32_t ti = 0u; ti < 3u; ++ti) {
            for (uint32_t wi = 0u; wi < 4u; ++wi) {
                prod = gf8_mul(prod, static_cast<uint8_t>(x ^ sc->T_set[ti] ^ sc->W_sub[wi]));
            }
        }
        sc->p_eval[x] = prod;
    }
    const uint8_t pdiff = static_cast<uint8_t>(sc->p_eval[fa] ^ sc->p_eval[fb]);
    if (pdiff == 0u) {
        return LYNX_INTERNAL_ERROR;
    }
    const uint8_t inv_pdiff = gf8_inv(pdiff);

    for (uint32_t ci = 0u; ci < 13u; ++ci) {
        const uint32_t q_pl = sc->Q_list[ci];
        uint32_t pc = 0u;
        for (uint32_t m = 0u; m < 5u; ++m) {
            const uint32_t c = q_pl + 16u * m;
            if (sc->eq_idx[c] < 0) {
                sc->q_peers[ci][pc++] = t16_alg_to_ext(c);
            }
        }
        sc->q_peer_cnt[ci] = pc;
    }

    uint32_t t_dir_cnt = 0u;
    for (uint32_t c = 0u; c < kT16N; ++c) {
        if (sc->is_omit_T[c] == 0u && sc->p_eval[c] != 0u) {
            sc->t_dir_exts[t_dir_cnt]   = t16_alg_to_ext(c);
            sc->t_dir_coeffs[t_dir_cnt] = sc->p_eval[c];
            ++t_dir_cnt;
        }
    }

    const uint32_t fa_pe = static_cast<uint32_t>(sc->eq_idx[fa]);
    const uint32_t fb_pe = static_cast<uint32_t>(sc->eq_idx[fb]);
    sc->M_ab_2x2[0] = sc->V_QE_inv[fa_pe * 13u + pg];
    sc->M_ab_2x2[1] = sc->V_QE_inv[fa_pe * 13u + ph];
    sc->M_ab_2x2[2] = sc->V_QE_inv[fb_pe * 13u + pg];
    sc->M_ab_2x2[3] = sc->V_QE_inv[fb_pe * 13u + ph];
    for (uint32_t iu = 0u; iu < 11u; ++iu) {
        const uint32_t pe = sc->other_pe[iu];
        const uint32_t u  = sc->others[iu];
        sc->M_oth_11x2[2u * iu + 0u] = sc->V_QE_inv[pe * 13u + pg];
        sc->M_oth_11x2[2u * iu + 1u] = sc->V_QE_inv[pe * 13u + ph];
        sc->M_cd_11x2[2u * iu + 0u]  = sc->B_Q[u * 13u + pg];
        sc->M_cd_11x2[2u * iu + 1u]  = sc->B_Q[u * 13u + ph];
    }

    memset(sc->skip_d, 0, sizeof(sc->skip_d));
    for (uint32_t d = 0u; d < kT16K; ++d) {
        if (sc->eq_idx[kT16R + d] >= 0) {
            sc->skip_d[d] = 1u;
        }
    }

    for (uint32_t i = 0u; i < 13u; ++i) sc->u_to_iu[i] = -1;
    for (uint32_t iu = 0u; iu < 11u; ++iu) sc->u_to_iu[sc->others[iu]] = static_cast<int32_t>(iu);

    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    for (uint32_t p = 0u; p < 16u; ++p) {
        sc->s16_ptrs[p] = s16_buf + static_cast<size_t>(p) * kTileBytes;
    }

    for (size_t st = 0u; st < num_stripes; st += kT16SameGrpStripes) {
        const size_t n_st = (num_stripes - st < kT16SameGrpStripes)
                                ? (num_stripes - st)
                                : kT16SameGrpStripes;
        const size_t n_bytes  = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;

        // 1. Pruned 35-cell Step 1+2
        for (uint32_t ci = 0u; ci < 13u; ++ci) {
            const uint32_t q_pl = sc->Q_list[ci];
            for (uint32_t d = 0u; d < kT16K; ++d) {
                sc->data_q[d] = (sc->skip_d[d] != 0u) ? nullptr : (helper_planes[d][q_pl] + byte_off);
            }
            t16_run_cauchy145(kt, sc->data_q, sc->s16_ptrs, nullptr, false, n_bytes, x_t4_buf);
            for (uint32_t p = 0u; p < 16u; ++p) {
                if (sc->eq_idx[p] < 0) {
                    kt.xor_acc(sc->s16_ptrs[p], helper_planes[kT16K + p][q_pl] + byte_off, n_bytes);
                }
            }
            for (uint32_t ti = 0u; ti < 3u; ++ti) {
                memcpy(UX_Q_on_T + static_cast<size_t>(ci * 3u + ti) * kTileBytes,
                       sc->s16_ptrs[sc->T_set[ti]], n_bytes);
            }

            const uint32_t pc = sc->q_peer_cnt[ci];
            if (ci == pg || ci == ph) {
                for (uint32_t ri = 0u; ri < 13u; ++ri) {
                    const uint32_t p_row = sc->Q_list[ri];
                    const uint8_t* psrcs[5];
                    for (uint32_t pi = 0u; pi < pc; ++pi) {
                        psrcs[pi] = helper_planes[sc->q_peers[ci][pi]][p_row] + byte_off;
                    }
                    kt.xor_multi_region(tile_tmp, psrcs, pc, n_bytes, false);
                    kt.e16_mul_gamma_aos(tile_tmp, tile_tmp, n_bytes);
                    kt.xor_acc(sc->s16_ptrs[p_row], tile_tmp, n_bytes);
                }
                const uint8_t* sq2[2] = {sc->s16_ptrs[g], sc->s16_ptrs[h_keep]};
                uint8_t* x2[2] = {
                    X_fa + static_cast<size_t>(ci) * kTileBytes,
                    X_fb + static_cast<size_t>(ci) * kTileBytes
                };
                kt.gf8_mul_add_batch(sc->M_ab_2x2, 2u, 2u, sq2, x2, n_bytes, false);
                kt.xor_diff(x2[0], x2[1], D_pg + static_cast<size_t>(ci) * kTileBytes, n_bytes);

                uint8_t* du_base = (ci == pg) ? D_u_pg : D_u_ph;
                for (uint32_t iu = 0u; iu < 11u; ++iu) {
                    sc->du_ptrs[iu] = du_base + static_cast<size_t>(iu) * kTileBytes;
                    memcpy(sc->du_ptrs[iu], sc->s16_ptrs[sc->Q_list[sc->others[iu]]], n_bytes);
                }
                kt.gf8_mul_add_batch(sc->M_oth_11x2, 11u, 2u, sq2, sc->du_ptrs, n_bytes, true);
            } else {
                const uint32_t gh2[2] = {g, h_keep};
                for (uint32_t gi = 0u; gi < 2u; ++gi) {
                    const uint32_t p_row = gh2[gi];
                    const uint8_t* psrcs[5];
                    for (uint32_t pi = 0u; pi < pc; ++pi) {
                        psrcs[pi] = helper_planes[sc->q_peers[ci][pi]][p_row] + byte_off;
                    }
                    kt.xor_multi_region(tile_tmp, psrcs, pc, n_bytes, false);
                    kt.e16_mul_gamma_aos(tile_tmp, tile_tmp, n_bytes);
                    kt.xor_acc(sc->s16_ptrs[p_row], tile_tmp, n_bytes);
                }
                const uint8_t* sq2[2] = {sc->s16_ptrs[g], sc->s16_ptrs[h_keep]};
                uint8_t* x2[2] = {
                    X_fa + static_cast<size_t>(ci) * kTileBytes,
                    X_fb + static_cast<size_t>(ci) * kTileBytes
                };
                kt.gf8_mul_add_batch(sc->M_ab_2x2, 2u, 2u, sq2, x2, n_bytes, false);
                kt.xor_diff(x2[0], x2[1], D_pg + static_cast<size_t>(ci) * kTileBytes, n_bytes);
            }
        }

        // 2a. Y[pg][pg] = inv_1_ag * (D_pg[pg] ^ gamma * (bq_b * D_pg[ph]))
        {
            uint8_t* t0 = tile_tmp;
            if (bq_b == 0u) {
                memset(t0, 0, n_bytes);
            } else if (bq_b == 1u) {
                kt.e16_mul_gamma_aos(D_pg + static_cast<size_t>(ph) * kTileBytes, t0, n_bytes);
            } else {
                kt.gf8_mul(t0, D_pg + static_cast<size_t>(ph) * kTileBytes, bq_b, n_bytes);
                kt.e16_mul_gamma_aos(t0, t0, n_bytes);
            }
            kt.xor_acc(t0, D_pg + static_cast<size_t>(pg) * kTileBytes, n_bytes);
            e16_mul_const_aos(kt, sc->mat_inv_1_ag, t0, Y_col_pg + static_cast<size_t>(pg) * kTileBytes,
                              n_st, soa_in, soa_out, kT16SameGrpStripes);
        }
        memset(Y_col_pg + static_cast<size_t>(ph) * kTileBytes, 0, n_bytes);

        // 2b. 11 coupled pairs for u = others[0..10] in native AoS + ONE 16x16 batched matvec!
        {
            uint8_t* g_ypgpg = tile_tmp + 11u * kTileBytes;
            uint8_t* g_ypgph = tile_tmp + 12u * kTileBytes;
            uint8_t* tmp_one = tile_tmp + 13u * kTileBytes;
            kt.e16_mul_gamma_aos(Y_col_pg + static_cast<size_t>(pg) * kTileBytes, g_ypgpg, n_bytes);
            kt.e16_mul_gamma_aos(D_pg + static_cast<size_t>(ph) * kTileBytes, g_ypgph, n_bytes);

            const uint8_t* g2_srcs[2] = {g_ypgpg, g_ypgph};
            for (uint32_t iu = 0u; iu < 11u; ++iu) {
                sc->rhs2_ptrs[iu] = D_u_pg + static_cast<size_t>(iu) * kTileBytes;
            }
            kt.gf8_mul_add_batch(sc->M_cd_11x2, 11u, 2u, g2_srcs, sc->rhs2_ptrs, n_bytes, true);

            const size_t b11_st = 11u * n_st;
            for (uint32_t k = 0u; k < 16u; ++k) {
                sc->in_w[k]  = soa_in  + static_cast<size_t>(k) * b11_st;
                sc->in_r[k]  = sc->in_w[k];
                sc->out_w[k] = soa_out + static_cast<size_t>(k) * b11_st;
                sc->out_r[k] = sc->out_w[k];
            }
            for (uint32_t iu = 0u; iu < 11u; ++iu) {
                const uint32_t u = sc->others[iu];
                uint8_t* arg_u = tile_tmp + static_cast<size_t>(iu) * n_bytes;
                memcpy(arg_u, D_pg + static_cast<size_t>(u) * kTileBytes, n_bytes);
                if (bq_b != 0u) {
                    kt.e16_mul_gamma_aos(D_u_ph + static_cast<size_t>(iu) * kTileBytes, tmp_one, n_bytes);
                    if (bq_b == 1u) {
                        kt.xor_acc(arg_u, tmp_one, n_bytes);
                    } else {
                        kt.gf8_muladd(arg_u, tmp_one, bq_b, n_bytes);
                    }
                }
                if (bq_a != 0u) {
                    if (bq_a == 1u) {
                        kt.e16_mul_gamma_aos(sc->rhs2_ptrs[iu], tmp_one, n_bytes);
                    } else {
                        kt.gf8_mul(tmp_one, sc->rhs2_ptrs[iu], bq_a, n_bytes);
                        kt.e16_mul_gamma_aos(tmp_one, tmp_one, n_bytes);
                    }
                    kt.xor_acc(arg_u, tmp_one, n_bytes);
                }
            }
            kt.aos16_to_soa16(tile_tmp, sc->in_w, b11_st);
            kt.gf8_mul_add_batch(sc->mat_inv_1_ag2, 16u, 16u, sc->in_r, sc->out_w, b11_st, false);
            kt.soa16_to_aos16(sc->out_r, tile_tmp, b11_st);

            for (uint32_t iu = 0u; iu < 11u; ++iu) {
                const uint32_t u = sc->others[iu];
                kt.e16_mul_gamma_aos(tile_tmp + static_cast<size_t>(iu) * n_bytes, tmp_one, n_bytes);
                kt.xor_diff(sc->rhs2_ptrs[iu], tmp_one,
                            Y_col_pg + static_cast<size_t>(u) * kTileBytes, n_bytes);
            }
        }

        // 3+4 (L1d-fused): Reconstruct X_fa[ci], X_fb[ci] and update UX_Q_on_T[ci][0..2] while L1d-hot!
        for (uint32_t ci = 0u; ci < 13u; ++ci) {
            const uint32_t q_pl = sc->Q_list[ci];
            uint8_t* x_fa = X_fa + static_cast<size_t>(ci) * kTileBytes;
            uint8_t* x_fb = X_fb + static_cast<size_t>(ci) * kTileBytes;
            if (ci != ph) {
                uint8_t* gy_pg = tile_tmp;
                uint8_t* gy_ph = tile_tmp + kTileBytes;
                kt.e16_mul_gamma_aos(Y_col_pg + static_cast<size_t>(ci) * kTileBytes, gy_pg, n_bytes);
                const uint8_t* y_ph_src = (ci == pg)
                    ? (D_pg + static_cast<size_t>(ph) * kTileBytes)
                    : (D_u_ph + static_cast<size_t>(static_cast<uint32_t>(sc->u_to_iu[ci])) * kTileBytes);
                kt.e16_mul_gamma_aos(y_ph_src, gy_ph, n_bytes);
                const uint8_t* gy2[2] = {gy_pg, gy_ph};
                uint8_t* x2[2] = {x_fa, x_fb};
                kt.gf8_mul_add_batch(sc->M_ab_2x2, 2u, 2u, gy2, x2, n_bytes, true);
            }
            for (uint32_t ti = 0u; ti < 3u; ++ti) {
                uint8_t* t_slot = UX_Q_on_T + static_cast<size_t>(ci * 3u + ti) * kTileBytes;
                const uint8_t vfa = plan.V[sc->T_set[ti]][fa];
                const uint8_t vfb = plan.V[sc->T_set[ti]][fb];
                if (vfa != 0u && vfb != 0u) {
                    kt.gf8_muladd_2way(t_slot, x_fa, vfa, x_fb, vfb, n_bytes);
                } else if (vfa != 0u) {
                    kt.gf8_muladd(t_slot, x_fa, vfa, n_bytes);
                } else if (vfb != 0u) {
                    kt.gf8_muladd(t_slot, x_fb, vfb, n_bytes);
                }
                kt.e16_mul_gamma_inv_aos(t_slot, t_slot, n_bytes);
            }
            memcpy(target1_out + static_cast<size_t>(q_pl) * subpacket_bytes + byte_off, x_fa, n_bytes);
            memcpy(target2_out + static_cast<size_t>(q_pl) * subpacket_bytes + byte_off, x_fb, n_bytes);
        }

        // 5. Recover the 3 T planes via annihilator polynomial p_eval (100% native AoS!)
        uint8_t* sum_ab    = tile_tmp + 13u * kTileBytes;
        uint8_t* rhs_p     = tile_tmp + 14u * kTileBytes;
        uint8_t* scratch_a = tile_tmp + 15u * kTileBytes;

        for (uint32_t ti = 0u; ti < 3u; ++ti) {
            const uint32_t t_pl = sc->T_set[ti];
            const uint8_t* ab_srcs[4];
            uint32_t ab_cnt = 0u;
            ab_srcs[ab_cnt++] = UX_Q_on_T + static_cast<size_t>(pg * 3u + ti) * kTileBytes;
            for (uint32_t m = 0u; m < 5u; ++m) {
                const uint32_t c = g + 16u * m;
                if (c != fa && c != fb) {
                    ab_srcs[ab_cnt++] = helper_planes[t16_alg_to_ext(c)][t_pl] + byte_off;
                }
            }
            kt.xor_multi_region(sum_ab, ab_srcs, ab_cnt, n_bytes, false);

            for (uint32_t qi = 0u; qi < 13u; ++qi) {
                const uint32_t q_pl = sc->Q_list[qi];
                const uint8_t* m5[5];
                for (uint32_t m = 0u; m < 5u; ++m) {
                    const uint32_t c = t_pl + 16u * m;
                    m5[m] = helper_planes[t16_alg_to_ext(c)][q_pl] + byte_off;
                }
                uint8_t* slot = tile_tmp + static_cast<size_t>(qi) * kTileBytes;
                kt.xor_multi_region(slot, m5, 5u, n_bytes, false);
                sc->g_ptrs[qi]   = slot;
                sc->g_coeffs[qi] = sc->p_eval[q_pl];
            }
            kt.gf8_lincomb(rhs_p, sc->g_ptrs, sc->g_coeffs, 13u, n_bytes, false);
            kt.e16_mul_gamma_aos(rhs_p, rhs_p, n_bytes);

            for (uint32_t i = 0u; i < t_dir_cnt; ++i) {
                sc->dir_ptrs[i] = helper_planes[sc->t_dir_exts[i]][t_pl] + byte_off;
            }
            kt.gf8_lincomb(rhs_p, sc->dir_ptrs, sc->t_dir_coeffs, t_dir_cnt, n_bytes, true);

            for (uint32_t r_grp = 0u; r_grp < 16u; ++r_grp) {
                if (r_grp == g || sc->in_T[r_grp] != 0u || sc->p_eval[r_grp] == 0u) {
                    continue;
                }
                const uint8_t* rsrcs[6];
                uint32_t rcnt = 0u;
                rsrcs[rcnt++] = UX_Q_on_T + static_cast<size_t>(static_cast<uint32_t>(sc->q_pos[r_grp]) * 3u + ti) * kTileBytes;
                for (uint32_t m = 0u; m < 5u; ++m) {
                    const uint32_t c = r_grp + 16u * m;
                    if (sc->is_omit_T[c] == 0u) {
                        rsrcs[rcnt++] = helper_planes[t16_alg_to_ext(c)][t_pl] + byte_off;
                    }
                }
                kt.xor_multi_region(scratch_a, rsrcs, rcnt, n_bytes, false);
                kt.gf8_muladd(rhs_p, scratch_a, sc->p_eval[r_grp], n_bytes);
            }

            if (sc->p_eval[fb] != 0u) {
                kt.gf8_muladd(rhs_p, sum_ab, sc->p_eval[fb], n_bytes);
            }
            uint8_t* dst1 = target1_out + static_cast<size_t>(t_pl) * subpacket_bytes + byte_off;
            uint8_t* dst2 = target2_out + static_cast<size_t>(t_pl) * subpacket_bytes + byte_off;
            kt.gf8_mul(dst1, rhs_p, inv_pdiff, n_bytes);
            kt.xor_diff(sum_ab, dst1, dst2, n_bytes);
        }
    }

    if (out_planes_read != nullptr) {
        *out_planes_read = planes_read;
    }
    return LYNX_SUCCESS;
}

LynxResult t16_repair_two_same_group_planes_simd(const FlatT16Plan&                plan,
                                                 const lynx_internal::KernelTable& kt,
                                                 uint32_t                          target1_ext,
                                                 uint32_t                          target2_ext,
                                                 const uint8_t* const              helper_planes[kT16N][kT16Alpha],
                                                 uint8_t*                          target1_out,
                                                 uint8_t*                          target2_out,
                                                 size_t                            subpacket_bytes,
                                                 void*                             ws,
                                                 size_t                            ws_bytes,
                                                 uint32_t*                         out_planes_read) noexcept {
    const LynxResult sz_r = check_t16_subpacket_bytes(subpacket_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    const size_t req = t16_simd_repair_ws_bytes();
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    return t16_repair_two_same_group_planes_core(
        plan, kt, target1_ext, target2_ext, helper_planes,
        target1_out, target2_out, subpacket_bytes, ws, ws_bytes, out_planes_read);
}

// ============================================================================
// 6. Y-CAT [J, P, H] Idle-Row Plan Builder, Frobenius Norm Inversion (E1),
//    Cross Projected PD (E2), 7-ISA Wire Reciprocal DD (E3), & Unified Decode
// ============================================================================

bool build_gamma_recurrence_inv_ref_11d(const FlatT16Plan&                plan,
                                        const lynx_internal::KernelTable& kt,
                                        uint32_t                          dim,
                                        const uint8_t*                    B,
                                        uint8_t*                          m_inv,
                                        void*                             setup_tmp,
                                        size_t                            setup_tmp_bytes) noexcept {
    if (dim == 0u || dim > 16u || B == nullptr || m_inv == nullptr || setup_tmp == nullptr) {
        return false;
    }
    const size_t dim2 = static_cast<size_t>(dim) * dim;
    const size_t sys_sz = align64(dim2 * dim2);
    if (setup_tmp_bytes < 2u * sys_sz) {
        return false;
    }
    uint8_t* tmp_u8 = static_cast<uint8_t*>(setup_tmp);
    return build_gamma_recurrence_inv_fast(plan, kt, dim, B, tmp_u8, m_inv, tmp_u8 + sys_sz);
}

LYNX_NOINLINE bool build_norm_recurrence_inv_11d(
    const lynx_internal::KernelTable& kt,
    uint32_t                          dim,
    const uint8_t*                    B,
    uint8_t*                          m_inv,
    void*                             setup_tmp,
    size_t                            setup_tmp_bytes) noexcept {
    if (dim == 0u || dim > 16u || B == nullptr || m_inv == nullptr ||
        setup_tmp == nullptr || setup_tmp_bytes < 98304u ||
        (reinterpret_cast<uintptr_t>(setup_tmp) & 15u) != 0u) {
        return false;
    }
    const uint32_t dim2 = dim * dim;
    const uint32_t row_w = dim2 + 17u;

    struct NormRecScratch {
        int32_t piv_map[256];
        uint8_t row[320];
        struct ZeroTail {
            uint8_t     even_m[256];
            uint8_t     odd_m[256];
            T16NormPoly l;
            T16NormPoly tmp_f;
            T16NormPoly p2;
            T16NormPoly p3;
            T16NormPoly p6;
            T16NormPoly p12;
            T16NormPoly w_pre;
            T16NormPoly w;
            T16NormPoly n_poly;
            T16NormPoly ni;
            T16NormPoly b_poly;
            T16NormPoly r_poly;
        } tail;
    };
    static constexpr size_t kNormRecBytes = align64(sizeof(NormRecScratch));
    static_assert(kNormRecBytes + 89664u <= 98304u,
                  "NormRecScratch must fit inside existing 98,304 B setup_tmp");
    static_assert(alignof(NormRecScratch) <= 16u && alignof(uint8_t*) <= 16u,
                  "setup_tmp 16-byte alignment check covers t_ptrs and NormRecScratch");

    uint8_t* ptr = static_cast<uint8_t*>(setup_tmp);
    NormRecScratch& nr = *static_cast<NormRecScratch*>(memmove(ptr, ptr, sizeof(NormRecScratch)));
    ptr += kNormRecBytes;
    memset(&nr.tail, 0, sizeof(nr.tail));

    uint8_t* powers     = ptr; ptr += 17u * 256u;  // 4,352 B
    uint8_t* basis_span = ptr; ptr += 17u * 320u;  // 5,440 B
    uint8_t* E_mat      = ptr; ptr += 16u * 256u;  // 4,096 B
    uint8_t* O_mat      = ptr; ptr += 16u * 256u;  // 4,096 B
    uint8_t* M_kron     = ptr; ptr += 256u * 16u;  // 4,096 B
    uint8_t* T_kron     = ptr; ptr += 65536u;      // 65,536 B
    uint8_t** t_ptrs    = static_cast<uint8_t**>(memmove(ptr, ptr, 256u * sizeof(uint8_t*)));
    int32_t (&piv_map)[256] = nr.piv_map;
    uint8_t (&row)[320]     = nr.row;
    uint8_t (&even_m)[256]  = nr.tail.even_m;
    uint8_t (&odd_m)[256]   = nr.tail.odd_m;
    T16NormPoly& l          = nr.tail.l;
    T16NormPoly& tmp_f      = nr.tail.tmp_f;
    T16NormPoly& p2         = nr.tail.p2;
    T16NormPoly& p3         = nr.tail.p3;
    T16NormPoly& p6         = nr.tail.p6;
    T16NormPoly& p12        = nr.tail.p12;
    T16NormPoly& w_pre      = nr.tail.w_pre;
    T16NormPoly& w          = nr.tail.w;
    T16NormPoly& n_poly     = nr.tail.n_poly;
    T16NormPoly& ni         = nr.tail.ni;
    T16NormPoly& b_poly     = nr.tail.b_poly;
    T16NormPoly& r_poly     = nr.tail.r_poly;

    memset(powers, 0, dim2);
    for (uint32_t i = 0u; i < dim; ++i) {
        powers[i * dim + i] = 1u;
    }

    for (uint32_t i = 0u; i < dim2; ++i) piv_map[i] = -1;
    uint32_t basis_cnt = 0u;
    uint32_t d = 0u;
    uint8_t f[16] = {};
    bool found_minpoly = false;

    for (d = 0u; d <= dim; ++d) {
        memset(row, 0, sizeof(row));
        memcpy(row, powers + static_cast<size_t>(d) * 256u, dim2);
        row[dim2 + d] = 1u;
        bool extended = false;
        for (uint32_t i = 0u; i < dim2; ++i) {
            const uint8_t s = row[i];
            if (s == 0u) continue;
            if (piv_map[i] < 0) {
                uint8_t* dst_b = basis_span + static_cast<size_t>(basis_cnt) * 320u;
                kt.gf8_mul(dst_b, row, gf8_inv(s), row_w);
                piv_map[i] = static_cast<int32_t>(basis_cnt++);
                extended = true;
                break;
            }
            const uint8_t* piv_row = basis_span + static_cast<size_t>(piv_map[i]) * 320u;
            kt.gf8_muladd(row + i, piv_row + i, s, row_w - i);
        }
        if (!extended) {
            memcpy(f, row + dim2, d);
            found_minpoly = true;
            break;
        }
        if (d == dim) break;
        const uint8_t* b_rows[16];
        uint8_t* nxt_rows[16];
        uint8_t* nxt_base = powers + static_cast<size_t>(d + 1u) * 256u;
        for (uint32_t r = 0u; r < dim; ++r) {
            b_rows[r]   = B + static_cast<size_t>(r) * dim;
            nxt_rows[r] = nxt_base + static_cast<size_t>(r) * dim;
        }
        kt.gf8_mul_add_batch(powers + static_cast<size_t>(d) * 256u,
                             dim, dim, b_rows, nxt_rows, dim, false);
    }
    if (!found_minpoly || d == 0u) return false;
    uint8_t t_elem[16] = {};
    uint8_t t_tmp[16]  = {};
    t_elem[0] = 1u;
    for (uint32_t i = 0u; i < d; ++i) {
        if (i != 0u) {
            const uint8_t fi = f[i];
            for (uint32_t g = 0u; g < 16u; ++g) {
                l.c[g][d - i] = gf8_mul(fi, t_elem[g]);
            }
        }
        t16_norm_divg_elem(t_elem, t_tmp);
        t16_norm_divg_elem(t_tmp, t_elem);
    }
    for (uint32_t g = 0u; g < 16u; ++g) {
        l.c[g][0] = t_elem[g];
    }
    for (uint32_t i = 0u; i < d; ++i) {
        l.c[0][i] = static_cast<uint8_t>(l.c[0][i] ^ gf8_mul(f[0], f[i]));
    }

    t16_norm_frobenius(kt, l, 1u, tmp_f);
    t16_norm_poly_product(kt, l, tmp_f, f, d, false, p2);
    t16_norm_frobenius(kt, l, 2u, tmp_f);
    t16_norm_poly_product(kt, p2, tmp_f, f, d, false, p3);
    t16_norm_frobenius(kt, p3, 3u, tmp_f);
    t16_norm_poly_product(kt, p3, tmp_f, f, d, false, p6);
    t16_norm_frobenius(kt, p6, 6u, tmp_f);
    t16_norm_poly_product(kt, p6, tmp_f, f, d, false, p12);
    t16_norm_frobenius(kt, p3, 12u, tmp_f);
    t16_norm_poly_product(kt, p12, tmp_f, f, d, false, w_pre);
    t16_norm_frobenius(kt, w_pre, 1u, w);
    t16_norm_poly_product(kt, w, l, f, d, false, n_poly);

    for (uint32_t g = 1u; g < 16u; ++g) {
        for (uint32_t i = 0u; i < d; ++i) {
            if (n_poly.c[g][i] != 0u) return false;
        }
    }

    uint8_t a_byte[16] = {}, g_q[16] = {}, h_q[16] = {}, v_inv[16] = {};
    uint8_t f1 = 1u;
    for (uint32_t i = 0u; i < d; ++i) {
        a_byte[i] = n_poly.c[0][i];
        f1 = static_cast<uint8_t>(f1 ^ f[i]);
    }
    if (f1 == 0u) {
        uint8_t carry = 1u, tt = 0u;
        for (int i = static_cast<int>(d) - 1; i >= 0; --i) {
            g_q[i] = carry; carry = static_cast<uint8_t>(carry ^ f[i]);
            h_q[i] = tt;    tt    = static_cast<uint8_t>(tt ^ a_byte[i]);
        }
        if (tt == 0u) return false;
        for (uint32_t i = 0u; i < d - 1u; ++i) {
            a_byte[i] = static_cast<uint8_t>(a_byte[i] ^ gf8_mul(a_byte[d - 1u], g_q[i]));
        }
        uint8_t v_sub[16] = {};
        if (!t16_norm_solve_byte_mod(a_byte, h_q, g_q, d - 1u, v_sub)) return false;
        const uint8_t inv_tt = gf8_inv(tt);
        for (uint32_t i = 0u; i < d; ++i) {
            const uint8_t prev = (i > 0u) ? v_sub[i - 1u] : 1u;
            v_inv[i] = gf8_mul(inv_tt, static_cast<uint8_t>(v_sub[i] ^ prev));
        }
    } else {
        h_q[0] = 1u;
        if (!t16_norm_solve_byte_mod(a_byte, h_q, f, d, v_inv)) return false;
    }

    memcpy(ni.c[0], v_inv, d);
    t16_norm_poly_product(kt, ni, w, f, d, true, b_poly);
    for (uint32_t i = 0u; i < d; ++i) {
        t16_norm_poly_shift(b_poly, f, d);
    }

    for (uint32_t j = 0u; j < d; ++j) {
        t16_norm_poly_shift(r_poly, f, d);
        if (j == 0u) r_poly.c[0][0] = static_cast<uint8_t>(r_poly.c[0][0] ^ 1u);
        uint8_t o_col[16] = {};
        const uint8_t fj = f[j];
        for (uint32_t i = 0u; i < d; ++i) {
            uint8_t z0[16], z1[16], z2[16];
            for (uint32_t g = 0u; g < 16u; ++g) {
                z0[g] = static_cast<uint8_t>(r_poly.c[g][i] ^ gf8_mul(fj, b_poly.c[g][i]));
            }
            t16_norm_mulg_elem(z0, z1);
            t16_norm_mulg_elem(z1, z2);
            even_m[i * d + j] = static_cast<uint8_t>(z2[2] ^ z2[15]);
            o_col[i]          = static_cast<uint8_t>(z2[1] ^ z2[14] ^ z2[15]);
            for (uint32_t g = 0u; g < 16u; ++g) {
                r_poly.c[g][i] = z2[g];
            }
        }
        const uint8_t top_o = o_col[d - 1u];
        for (uint32_t i = 0u; i < d; ++i) {
            const uint8_t prev = (i > 0u) ? o_col[i - 1u] : 0u;
            odd_m[i * d + j] = static_cast<uint8_t>(prev ^ gf8_mul(f[i], top_o));
        }
    }

    // Fast SIMD Kronecker assembly via 4 kt.gf8_mul_add_batch calls!
    const uint8_t* p_ptrs[16];
    const uint8_t* e_ro[16];
    uint8_t* e_ptrs[16];
    uint8_t* o_ptrs[16];
    for (uint32_t a = 0u; a < d; ++a) {
        p_ptrs[a] = powers + static_cast<size_t>(a) * 256u;
        e_ptrs[a] = E_mat  + static_cast<size_t>(a) * 256u;
        e_ro[a]   = e_ptrs[a];
        o_ptrs[a] = O_mat  + static_cast<size_t>(a) * 256u;
    }
    kt.gf8_mul_add_batch(even_m, d, d, p_ptrs, e_ptrs, dim2, false);
    kt.gf8_mul_add_batch(odd_m,  d, d, p_ptrs, o_ptrs, dim2, false);

    for (uint32_t r = 0u; r < dim2; ++r) {
        t_ptrs[r] = T_kron + static_cast<size_t>(r) * dim2;
    }

    // Term 1: T1[i*dim + u][j*dim + v] = sum_a P_a[i*dim + u] * E_a[j*dim + v]
    for (uint32_t iu = 0u; iu < dim2; ++iu) {
        for (uint32_t a = 0u; a < d; ++a) {
            M_kron[iu * d + a] = p_ptrs[a][iu];
        }
    }
    kt.gf8_mul_add_batch(M_kron, dim2, d, e_ro, t_ptrs, dim2, false);
    for (uint32_t i = 0u; i < dim; ++i) {
        for (uint32_t j = 0u; j < dim; ++j) {
            uint8_t* dst_row = m_inv + static_cast<size_t>(i * dim + j) * dim2;
            for (uint32_t u = 0u; u < dim; ++u) {
                memcpy(dst_row + static_cast<size_t>(u) * dim,
                       T_kron + static_cast<size_t>(i * dim + u) * dim2 + static_cast<size_t>(j) * dim,
                       dim);
            }
        }
    }

    // Term 2: T2[j*dim + u][i*dim + v] = sum_a O_a[j*dim + u] * P_a[i*dim + v]
    for (uint32_t ju = 0u; ju < dim2; ++ju) {
        for (uint32_t a = 0u; a < d; ++a) {
            M_kron[ju * d + a] = o_ptrs[a][ju];
        }
    }
    kt.gf8_mul_add_batch(M_kron, dim2, d, p_ptrs, t_ptrs, dim2, false);
    for (uint32_t i = 0u; i < dim; ++i) {
        for (uint32_t j = 0u; j < dim; ++j) {
            uint8_t* dst_row = m_inv + static_cast<size_t>(i * dim + j) * dim2;
            for (uint32_t u = 0u; u < dim; ++u) {
                const uint8_t* src_v = T_kron + static_cast<size_t>(j * dim + u) * dim2 + static_cast<size_t>(i) * dim;
                uint8_t* dst_v = dst_row + static_cast<size_t>(u) * dim;
                kt.xor_acc(dst_v, src_v, dim);
            }
        }
    }
    return true;
}

LYNX_NOINLINE bool build_t16_erasure_decode_plan(const FlatT16Plan&                plan,
                                   const lynx_internal::KernelTable& kt,
                                   const uint32_t*                   erasure_pos_ext,
                                   uint32_t                          erasure_count,
                                   T16ErasureDecodePlan*             out_plan,
                                   void*                             setup_tmp,
                                   size_t                            setup_tmp_bytes,
                                   bool                              allow_idle_rows) noexcept {
    if (out_plan == nullptr || erasure_count == 0u || erasure_count > kT16R ||
        erasure_pos_ext == nullptr || setup_tmp == nullptr || setup_tmp_bytes < 131072u) {
        return false;
    }

    T16ErasureDecodePlan& dp = *out_plan;
    const uint32_t e = erasure_count;
    dp.e = e;
    memset(dp.is_erased_alg, 0, sizeof(dp.is_erased_alg));

    uint8_t g_seen[kT16Alpha] = {};
    uint8_t g_data_cnt[kT16Alpha] = {};
    uint8_t g_sole_blk[kT16Alpha] = {};
    for (uint32_t u = 0u; u < e; ++u) {
        const uint32_t alg = t16_ext_to_alg(erasure_pos_ext[u]);
        if (alg >= kT16N || dp.is_erased_alg[alg] != 0u) {
            return false;
        }
        dp.is_erased_alg[alg] = 1u;
        dp.E_alg[u] = alg;
        const uint32_t grp = alg % kT16Alpha;
        g_seen[grp] = 1u;
        if (alg >= kT16R) {
            g_data_cnt[grp] = static_cast<uint8_t>(g_data_cnt[grp] + 1u);
            g_sole_blk[grp] = static_cast<uint8_t>(alg / kT16Alpha); // 1..4
        }
    }

    // Partition affected groups into surviving-parity (d_grps, size m1_all) and erased-parity (p_grps, size m2).
    uint32_t m1_all = 0u;
    uint32_t m2     = 0u;
    uint32_t d_grps[kT16Alpha];
    uint32_t p_grps[kT16Alpha];
    for (uint32_t g = 0u; g < kT16Alpha; ++g) {
        dp.g_to_idx[g] = -1;
        if (g_seen[g] != 0u) {
            if (dp.is_erased_alg[g] == 0u) {
                d_grps[m1_all++] = g;
            } else {
                p_grps[m2++] = g;
            }
        }
    }

    // Track-4 E5: Idle parity-row selection [J (m1), P (m2), H (m3)].
    // Each idle surviving parity row p \notin G_E eliminates one active recurrence row!
    const uint32_t m_total  = m1_all + m2;
    const uint32_t d_erased = e - m2;
    uint32_t m1 = m1_all;
    uint32_t m3 = 0u;
    if (allow_idle_rows && m_total < kT16Alpha) {
        const uint32_t idle_avail = kT16Alpha - m_total;
        m1 = (d_erased > idle_avail) ? (d_erased - idle_avail) : 0u;
        m3 = m1_all - m1;
    }

    // When 0 < m1 < m1_all, prefer singleton groups from the most-populated single data block
    // so B_DD^2 == c*I (dd_mode == 2) triggers whenever m1 groups lie in one block!
    if (m1 >= 2u && m3 > 0u) {
        uint32_t blk_cnt[5] = {};
        for (uint32_t i = 0u; i < m1_all; ++i) {
            const uint32_t g = d_grps[i];
            if (g_data_cnt[g] == 1u) {
                ++blk_cnt[g_sole_blk[g]];
            }
        }
        uint32_t best_blk = 1u;
        for (uint32_t b = 2u; b <= 4u; ++b) {
            if (blk_cnt[b] > blk_cnt[best_blk]) best_blk = b;
        }
        if (blk_cnt[best_blk] >= m1) {
            uint32_t ord[kT16Alpha];
            uint32_t w = 0u;
            for (uint32_t i = 0u; i < m1_all; ++i) {
                const uint32_t g = d_grps[i];
                if (g_data_cnt[g] == 1u && g_sole_blk[g] == best_blk) ord[w++] = g;
            }
            for (uint32_t i = 0u; i < m1_all; ++i) {
                const uint32_t g = d_grps[i];
                if (!(g_data_cnt[g] == 1u && g_sole_blk[g] == best_blk)) ord[w++] = g;
            }
            memcpy(d_grps, ord, static_cast<size_t>(m1_all) * sizeof(uint32_t));
        }
    }

    for (uint32_t i = 0u; i < m1; ++i) dp.G_E[i] = d_grps[i];
    for (uint32_t j = 0u; j < m2; ++j) dp.G_E[m1 + j] = p_grps[j];
    for (uint32_t h = 0u; h < m3; ++h) dp.G_E[m1 + m2 + h] = d_grps[m1 + h];

    const uint32_t m    = m_total;
    const uint32_t k_re = m1 + m2;
    dp.m  = m;
    dp.m1 = m1;
    dp.m2 = m2;
    dp.m3 = m3;
    dp.distinct_groups = (m == e) ? 1u : 0u;
    for (uint32_t i = 0u; i < m; ++i) {
        dp.g_to_idx[dp.G_E[i]] = static_cast<int32_t>(i);
        dp.hi_to_u[i] = 0u;
    }
    for (uint32_t i = 0u; i < k_re; ++i) {
        dp.R_E[i] = dp.G_E[i];
    }
    uint32_t r_fill = k_re;
    for (uint32_t p = 0u; p < kT16R && r_fill < e; ++p) {
        if (dp.g_to_idx[p] < 0) {
            dp.R_E[r_fill++] = p;
        }
    }
    if (r_fill != e) {
        return false;
    }

    uint8_t V_RE[256];
    uint8_t work_e[256];
    for (uint32_t r = 0u; r < e; ++r) {
        for (uint32_t u = 0u; u < e; ++u) {
            V_RE[r * e + u] = plan.V[dp.R_E[r]][dp.E_alg[u]];
        }
    }
    if (!gf8_mat_inv(V_RE, dp.V_RE_inv, e, work_e)) {
        return false;
    }

    uint8_t in_re[kT16R] = {};
    for (uint32_t r = 0u; r < e; ++r) {
        in_re[dp.R_E[r]] = 1u;
    }
    uint32_t q_cnt = 0u;
    for (uint32_t p = 0u; p < kT16R; ++p) {
        if (in_re[p] == 0u) {
            dp.Q_E[q_cnt++] = p;
        }
    }
    dp.q_cnt = q_cnt;
    for (uint32_t qi = 0u; qi < q_cnt; ++qi) {
        for (uint32_t u = 0u; u < e; ++u) {
            dp.V_QE[qi * e + u] = plan.V[dp.Q_E[qi]][dp.E_alg[u]];
        }
    }

    uint8_t B_m[256];
    memset(B_m, 0, sizeof(B_m));
    for (uint32_t u = 0u; u < e; ++u) {
        const uint32_t hi = static_cast<uint32_t>(dp.g_to_idx[dp.E_alg[u] % kT16Alpha]);
        dp.u_gidx[u] = hi;
        dp.hi_to_u[hi] = u;
        for (uint32_t s = 0u; s < k_re; ++s) {
            const uint8_t v = dp.V_RE_inv[u * e + s];
            B_m[hi * k_re + s] = static_cast<uint8_t>(B_m[hi * k_re + s] ^ v);
            dp.V_inv_m[u * k_re + s] = v;
        }
    }

    for (uint32_t i = 0u; i < m1; ++i) {
        for (uint32_t j = 0u; j < m1; ++j) {
            dp.B_DD[i * m1 + j] = B_m[i * k_re + j];
        }
    }
    for (uint32_t i = 0u; i < m2; ++i) {
        for (uint32_t j = 0u; j < m1; ++j) {
            dp.B_PD[i * m1 + j] = B_m[(m1 + i) * k_re + j];
        }
    }
    for (uint32_t i = 0u; i < m3; ++i) {
        for (uint32_t j = 0u; j < m1; ++j) {
            dp.B_HD[i * m1 + j] = B_m[(m1 + m2 + i) * k_re + j];
        }
    }

    for (uint32_t ti = 0u; ti < m; ++ti) {
        const uint32_t t = dp.G_E[ti];
        uint32_t sc = 0u;
        uint32_t ec = 0u;
        for (uint32_t k = 0u; k < 5u; ++k) {
            const uint32_t c = t + 16u * k;
            if (dp.is_erased_alg[c] == 0u) {
                dp.ge_surv_peers[ti][sc++] = t16_alg_to_ext(c);
            } else {
                for (uint32_t u = 0u; u < e; ++u) {
                    if (dp.E_alg[u] == c) {
                        dp.ge_erased_u[ti][ec++] = u;
                        break;
                    }
                }
            }
        }
        dp.ge_surv_cnt[ti]   = sc;
        dp.ge_erased_cnt[ti] = ec;
    }

    dp.dd_mode     = 0u;
    dp.pd_mode     = 0u;
    dp.dd_scalar_c = 0u;

    const E16 g2_e16 = plan.gamma_pows[2];
    const E16 g4_e16 = plan.gamma_pows[4];

    if (m1 == 1u) {
        dp.dd_mode = 1u;
        const uint8_t b0 = dp.B_DD[0];
        E16 inv1{};
        if (!e16_inv(e16_add(e16_one(), e16_scale(b0, plan.gamma)), &inv1)) {
            return false;
        }
        build_e16_mul_matrix(inv1, dp.dd_inv16);
        if (m2 > 0u) {
            dp.pd_mode = 1u;
            E16 inv_pd{};
            if (!e16_inv(e16_add(e16_one(), e16_scale(b0, g2_e16)), &inv_pd)) {
                return false;
            }
            build_e16_mul_matrix(inv_pd, dp.pd_inv16);
        }
    } else if (m1 >= 2u) {
        uint8_t B2[256];
        gf8_sq_matmul(m1, dp.B_DD, dp.B_DD, B2);
        const uint8_t c0 = B2[0];
        bool is_scalar_sq = true;
        for (uint32_t i = 0u; i < m1 && is_scalar_sq; ++i) {
            for (uint32_t j = 0u; j < m1; ++j) {
                const uint8_t exp_v = (i == j) ? c0 : 0u;
                if (B2[i * m1 + j] != exp_v) {
                    is_scalar_sq = false;
                    break;
                }
            }
        }

        if (is_scalar_sq) {
            dp.dd_mode     = 2u;
            dp.dd_scalar_c = c0;
            if (c0 > 1u) {
                const uint8_t c2 = gf8_mul(c0, c0);
                E16 inv_dd{};
                if (!e16_inv(e16_add(e16_one(), e16_scale(c2, g4_e16)), &inv_dd)) {
                    return false;
                }
                build_e16_mul_matrix(inv_dd, dp.dd_inv_1_c2_g4);
            }
            if (m2 > 0u) {
                dp.pd_mode = 2u;
                if (c0 > 1u) {
                    E16 inv_pd{};
                    if (!e16_inv(e16_add(e16_one(), e16_scale(c0, g4_e16)), &inv_pd)) {
                        return false;
                    }
                    build_e16_mul_matrix(inv_pd, dp.pd_inv_1_c_g4);
                }
            }
        } else {
            dp.dd_mode = 3u;
            bool dd_ok = false;
            if (m1 >= 6u) {
                dd_ok = build_norm_recurrence_inv_11d(
                    kt, m1, dp.B_DD, dp.m_inv, setup_tmp, setup_tmp_bytes);
            }
            if (!dd_ok) {
                const size_t m1_sq = static_cast<size_t>(m1) * m1;
                uint8_t* tmp_u8 = static_cast<uint8_t*>(setup_tmp);
                if (!build_gamma_recurrence_inv_fast(
                        plan, kt, m1, dp.B_DD, tmp_u8, dp.m_inv,
                        tmp_u8 + align64(m1_sq * m1_sq))) {
                    return false;
                }
            }
            if (m2 > 0u) {
                dp.pd_mode = 3u;
                if (!t16_cross_setup(dp.B_DD, m1, dp.pd_cross)) {
                    return false;
                }
            }
        }
    }

    return true;
}

namespace {

// Solve Y + gamma * [B_m, 0] * Y^T = D in-place inside `D_aos` (m x m AoS tiles, stride = `tile_bytes`)
// across blocks [J (m1), P (m2), H (m3)].
void solve_t16_ycat_blocks(const FlatT16Plan&                plan,
                           const lynx_internal::KernelTable& kt,
                           const T16ErasureDecodePlan&       dp,
                           uint8_t*                          D_aos,
                           uint8_t*                          work_buf,
                           size_t                            work_bytes,
                           uint8_t*                          col_tmp,
                           uint8_t*                          soa_io,
                           size_t                            n_st,
                           size_t                            soa_stride,
                           size_t                            tile_bytes) noexcept {
    (void)plan;
    const uint32_t m  = dp.m;
    const uint32_t m1 = dp.m1;
    const uint32_t m2 = dp.m2;
    const uint32_t m3 = dp.m3;
    const size_t n_bytes = n_st * kT16SymbolBytes;
    uint8_t* soa_in  = soa_io;
    uint8_t* soa_out = soa_io + 16u * 16u * soa_stride;

    auto cell = [&](uint32_t r, uint32_t c) noexcept -> uint8_t* {
        return D_aos + static_cast<size_t>(r * m + c) * tile_bytes;
    };

    // ---- 1. Block (J, J) (m1 x m1) ----
    if (dp.dd_mode == 1u) {
        e16_mul_const_aos(kt, dp.dd_inv16, cell(0u, 0u), cell(0u, 0u),
                          n_st, soa_in, soa_out, soa_stride);
    } else if (dp.dd_mode == 2u) {
        uint8_t* W1 = work_buf;
        const uint8_t* src_ptrs[16];
        uint8_t* dst_ptrs[16];

        for (uint32_t c = 0u; c < m1; ++c) {
            for (uint32_t k = 0u; k < m1; ++k) {
                src_ptrs[k] = cell(c, k);
                dst_ptrs[k] = col_tmp + static_cast<size_t>(k) * tile_bytes;
            }
            kt.gf8_mul_add_batch(dp.B_DD, m1, m1, src_ptrs, dst_ptrs, n_bytes, false);
            for (uint32_t r = 0u; r < m1; ++r) {
                kt.e16_mul_gamma_aos(dst_ptrs[r], dst_ptrs[r], n_bytes);
                kt.xor_diff(cell(r, c), dst_ptrs[r],
                            W1 + static_cast<size_t>(r * m1 + c) * tile_bytes, n_bytes);
            }
        }

        for (uint32_t c = 0u; c < m1; ++c) {
            for (uint32_t k = 0u; k < m1; ++k) {
                src_ptrs[k] = W1 + static_cast<size_t>(k * m1 + c) * tile_bytes;
                dst_ptrs[k] = cell(k, c);
            }
            kt.gf8_mul_add_batch(dp.B_DD, m1, m1, src_ptrs, dst_ptrs, n_bytes, false);
        }

        for (uint32_t r = 0u; r < m1; ++r) {
            for (uint32_t k = 0u; k < m1; ++k) {
                src_ptrs[k] = cell(r, k);
                dst_ptrs[k] = col_tmp + static_cast<size_t>(k) * tile_bytes;
            }
            kt.gf8_mul_add_batch(dp.B_DD, m1, m1, src_ptrs, dst_ptrs, n_bytes, false);
            for (uint32_t c = 0u; c < m1; ++c) {
                uint8_t* t2_rc = dst_ptrs[c];
                uint8_t* w1_rc = W1 + static_cast<size_t>(r * m1 + c) * tile_bytes;
                kt.e16_mul_gamma_aos(t2_rc, t2_rc, n_bytes);
                kt.e16_mul_gamma_aos(t2_rc, t2_rc, n_bytes);
                kt.xor_acc(w1_rc, t2_rc, n_bytes);
                if (dp.dd_scalar_c == 1u) {
                    e16_mul_z4_inv_aos(kt, w1_rc, cell(r, c), n_bytes);
                } else if (dp.dd_scalar_c == 0u) {
                    memcpy(cell(r, c), w1_rc, n_bytes);
                } else {
                    e16_mul_const_aos(kt, dp.dd_inv_1_c2_g4, w1_rc, cell(r, c),
                                      n_st, soa_in, soa_out, soa_stride);
                }
            }
        }
    } else if (dp.dd_mode == 3u) {
        // Track-4 E3: 7-ISA wire-basis reciprocal DD payload (0 trans_tmp memcpys, arbitrary n_st >= 1).
        kt.t16_wire_reciprocal(m1, dp.B_DD, dp.m_inv, D_aos, work_buf, m, n_st, tile_bytes);
    }

    // ---- 2. Off-Diagonal Blocks (P, J) & (J, P) (when m1 > 0 && m2 > 0) ----
    if (m1 > 0u && m2 > 0u) {
        const uint8_t* src_ptrs[16];
        uint8_t* dst_ptrs[16];

        // Form RHS_PJ in-place inside cell(m1 + j, i):
        //   cell(m1 + j, i) ^= gamma * ((B_PD * Y_JJ^T)[j, i] ^ D_JP[i, j]).
        for (uint32_t i = 0u; i < m1; ++i) {
            for (uint32_t k = 0u; k < m1; ++k) {
                src_ptrs[k] = cell(i, k);
            }
            for (uint32_t j = 0u; j < m2; ++j) {
                dst_ptrs[j] = col_tmp + static_cast<size_t>(j) * tile_bytes;
            }
            kt.gf8_mul_add_batch(dp.B_PD, m2, m1, src_ptrs, dst_ptrs, n_bytes, false);
            for (uint32_t j = 0u; j < m2; ++j) {
                kt.xor_acc(dst_ptrs[j], cell(i, m1 + j), n_bytes);
                kt.e16_mul_gamma_aos(dst_ptrs[j], dst_ptrs[j], n_bytes);
                kt.xor_acc(cell(m1 + j, i), dst_ptrs[j], n_bytes);
            }
        }

        if (dp.pd_mode == 1u) {
            for (uint32_t j = 0u; j < m2; ++j) {
                e16_mul_const_aos(kt, dp.pd_inv16,
                                  cell(m1 + j, 0u), cell(m1 + j, 0u),
                                  n_st, soa_in, soa_out, soa_stride);
            }
        } else if (dp.pd_mode == 2u) {
            for (uint32_t j = 0u; j < m2; ++j) {
                for (uint32_t i = 0u; i < m1; ++i) {
                    src_ptrs[i] = cell(m1 + j, i);
                    dst_ptrs[i] = col_tmp + static_cast<size_t>(i) * tile_bytes;
                }
                kt.gf8_mul_add_batch(dp.B_DD, m1, m1, src_ptrs, dst_ptrs, n_bytes, false);
                for (uint32_t i = 0u; i < m1; ++i) {
                    uint8_t* br = dst_ptrs[i];
                    kt.e16_mul_gamma_aos(br, br, n_bytes);
                    kt.e16_mul_gamma_aos(br, br, n_bytes);
                    kt.xor_acc(br, cell(m1 + j, i), n_bytes);
                    if (dp.dd_scalar_c == 1u) {
                        e16_mul_z4_inv_aos(kt, br, cell(m1 + j, i), n_bytes);
                    } else if (dp.dd_scalar_c == 0u) {
                        memcpy(cell(m1 + j, i), br, n_bytes);
                    } else {
                        e16_mul_const_aos(kt, dp.pd_inv_1_c_g4, br, cell(m1 + j, i),
                                          n_st, soa_in, soa_out, soa_stride);
                    }
                }
            }
        } else {
            // Track-4 E2: Cross projected native-AoS PD solve (immutable dp.pd_cross).
            t16_cross_solve_pd(kt, dp.pd_cross, m1, m2, m, D_aos,
                               work_buf, work_bytes, n_bytes, tile_bytes);
        }

        // Recover Y_JP[i, j] = D_JP[i, j] ^ gamma * (B_DD * Y_PJ^T)[i, j].
        for (uint32_t j = 0u; j < m2; ++j) {
            for (uint32_t i = 0u; i < m1; ++i) {
                src_ptrs[i] = cell(m1 + j, i);
                dst_ptrs[i] = col_tmp + static_cast<size_t>(i) * tile_bytes;
            }
            kt.gf8_mul_add_batch(dp.B_DD, m1, m1, src_ptrs, dst_ptrs, n_bytes, false);
            for (uint32_t i = 0u; i < m1; ++i) {
                kt.e16_mul_gamma_aos(dst_ptrs[i], dst_ptrs[i], n_bytes);
                kt.xor_acc(cell(i, m1 + j), dst_ptrs[i], n_bytes);
            }
        }
    }

    // ---- 3. Block (P, P) (m2 x m2, 0 inversions, pure native AoS!) ----
    if (m2 > 0u) {
        if (m1 > 0u) {
            const uint8_t* src_ptrs[16];
            uint8_t* dst_ptrs[16];
            for (uint32_t b = 0u; b < m2; ++b) {
                for (uint32_t k = 0u; k < m1; ++k) {
                    src_ptrs[k] = cell(m1 + b, k);
                }
                for (uint32_t a = 0u; a < m2; ++a) {
                    dst_ptrs[a] = col_tmp + static_cast<size_t>(a) * tile_bytes;
                }
                kt.gf8_mul_add_batch(dp.B_PD, m2, m1, src_ptrs, dst_ptrs, n_bytes, false);
                for (uint32_t a = 0u; a < m2; ++a) {
                    kt.e16_mul_gamma_aos(dst_ptrs[a], dst_ptrs[a], n_bytes);
                    kt.xor_acc(cell(m1 + a, m1 + b), dst_ptrs[a], n_bytes);
                }
            }
        }

        for (uint32_t a = 0u; a < m2; ++a) {
            kt.e16_mul_z_inv_aos(cell(m1 + a, m1 + a), cell(m1 + a, m1 + a), n_bytes);
            for (uint32_t b = a + 1u; b < m2; ++b) {
                lynx_internal::e16_coupled_pair_inv_shift_dispatch(
                    kt.isa,
                    cell(m1 + b, m1 + a),
                    cell(m1 + a, m1 + b),
                    nullptr,
                    nullptr,
                    cell(m1 + a, m1 + b),
                    cell(m1 + b, m1 + a),
                    n_bytes);
            }
        }
    }

    // ---- 4. Track-4 E5 Unselected Active Border Blocks H (m3 > 0, 0 inversions!) ----
    if (m3 > 0u) {
        const uint32_t h_base = m1 + m2;
        const uint8_t* src_ptrs[16];
        uint8_t* dst_ptrs[16];

        if (m1 > 0u) {
            // 4a. Y_HJ[a, j] = D_HJ[a, j] ^ gamma * (B_HD * Y_JJ^T)[a, j]
            for (uint32_t j = 0u; j < m1; ++j) {
                for (uint32_t k = 0u; k < m1; ++k) src_ptrs[k] = cell(j, k);
                for (uint32_t a = 0u; a < m3; ++a) dst_ptrs[a] = col_tmp + static_cast<size_t>(a) * tile_bytes;
                kt.gf8_mul_add_batch(dp.B_HD, m3, m1, src_ptrs, dst_ptrs, n_bytes, false);
                for (uint32_t a = 0u; a < m3; ++a) {
                    kt.e16_mul_gamma_aos(dst_ptrs[a], dst_ptrs[a], n_bytes);
                    kt.xor_acc(cell(h_base + a, j), dst_ptrs[a], n_bytes);
                }
            }

            // 4b. Y_JH[:, b] = D_JH[:, b] ^ gamma * B_DD * Y_HJ[b, :]^T
            //     Y_HH[:, b] = D_HH[:, b] ^ gamma * B_HD * Y_HJ[b, :]^T
            for (uint32_t b = 0u; b < m3; ++b) {
                for (uint32_t k = 0u; k < m1; ++k) src_ptrs[k] = cell(h_base + b, k);
                for (uint32_t i = 0u; i < m1; ++i) dst_ptrs[i] = col_tmp + static_cast<size_t>(i) * tile_bytes;
                kt.gf8_mul_add_batch(dp.B_DD, m1, m1, src_ptrs, dst_ptrs, n_bytes, false);
                for (uint32_t i = 0u; i < m1; ++i) {
                    kt.e16_mul_gamma_aos(dst_ptrs[i], dst_ptrs[i], n_bytes);
                    kt.xor_acc(cell(i, h_base + b), dst_ptrs[i], n_bytes);
                }

                for (uint32_t a = 0u; a < m3; ++a) dst_ptrs[a] = col_tmp + static_cast<size_t>(a) * tile_bytes;
                kt.gf8_mul_add_batch(dp.B_HD, m3, m1, src_ptrs, dst_ptrs, n_bytes, false);
                for (uint32_t a = 0u; a < m3; ++a) {
                    kt.e16_mul_gamma_aos(dst_ptrs[a], dst_ptrs[a], n_bytes);
                    kt.xor_acc(cell(h_base + a, h_base + b), dst_ptrs[a], n_bytes);
                }
            }

            // 4c. Y_HP[:, p_j] = D_HP[:, p_j] ^ gamma * B_HD * Y_PJ[p_j, :]^T
            for (uint32_t p_j = 0u; p_j < m2; ++p_j) {
                for (uint32_t k = 0u; k < m1; ++k) src_ptrs[k] = cell(m1 + p_j, k);
                for (uint32_t a = 0u; a < m3; ++a) dst_ptrs[a] = col_tmp + static_cast<size_t>(a) * tile_bytes;
                kt.gf8_mul_add_batch(dp.B_HD, m3, m1, src_ptrs, dst_ptrs, n_bytes, false);
                for (uint32_t a = 0u; a < m3; ++a) {
                    kt.e16_mul_gamma_aos(dst_ptrs[a], dst_ptrs[a], n_bytes);
                    kt.xor_acc(cell(h_base + a, m1 + p_j), dst_ptrs[a], n_bytes);
                }
            }
        }

        // 4d. Y_PH[:, b] = D_PH[:, b] ^ gamma * (B_PD * Y_HJ[b, :]^T ^ Y_HP[b, :]^T)
        if (m2 > 0u) {
            for (uint32_t b = 0u; b < m3; ++b) {
                if (m1 > 0u) {
                    for (uint32_t k = 0u; k < m1; ++k) src_ptrs[k] = cell(h_base + b, k);
                    for (uint32_t p_a = 0u; p_a < m2; ++p_a) dst_ptrs[p_a] = col_tmp + static_cast<size_t>(p_a) * tile_bytes;
                    kt.gf8_mul_add_batch(dp.B_PD, m2, m1, src_ptrs, dst_ptrs, n_bytes, false);
                    for (uint32_t p_a = 0u; p_a < m2; ++p_a) {
                        kt.xor_acc(dst_ptrs[p_a], cell(h_base + b, m1 + p_a), n_bytes);
                        kt.e16_mul_gamma_aos(dst_ptrs[p_a], dst_ptrs[p_a], n_bytes);
                        kt.xor_acc(cell(m1 + p_a, h_base + b), dst_ptrs[p_a], n_bytes);
                    }
                } else {
                    for (uint32_t p_a = 0u; p_a < m2; ++p_a) {
                        kt.e16_mul_gamma_aos(cell(h_base + b, m1 + p_a), col_tmp, n_bytes);
                        kt.xor_acc(cell(m1 + p_a, h_base + b), col_tmp, n_bytes);
                    }
                }
            }
        }
    }
}

} // namespace

// Y3 Sub-K Distinct-Group Repair for 3 <= target_count <= 12 (m == target_count):
// Reads ONLY 4e*16 + (80 - 5e)*e helper planes (24.1875S at e=3, 31.0S at e=4, 52.0S at e=8),
// executes ONLY `e` Cauchy145 projections (vs 16), solves the e x e E_16 core via Y-CAT [D, P],
// and telescopes all 16 - e remaining planes via 0-gamma native-AoS gamma^-1!
LYNX_NOINLINE LynxResult t16_repair_distinct_groups_planes_exec(
    const FlatT16Plan&                plan,
    const lynx_internal::KernelTable& kt,
    const T16ErasureDecodePlan&       dp,
    uint32_t                          target_count,
    const uint8_t* const              helper_planes[kT16N][kT16Alpha],
    uint8_t* const*                   target_outs,
    size_t                            subpacket_bytes,
    uint8_t*                          ptr,
    uint32_t*                         out_planes_read) noexcept {
    const uint32_t e = target_count;
    const uint32_t q_cnt = dp.q_cnt;
    const uint32_t planes_read = 4u * e * kT16Alpha + (kT16N - 5u * e) * e;

    const size_t cap = e <= 6u ? 256u : 128u;
    const size_t rounded = (subpacket_bytes / kT16SymbolBytes + 3u) & ~size_t{3};
    const size_t tile_stripes = e > 8u && rounded < cap ? rounded : cap;
    const size_t tile_bytes   = tile_stripes * kT16SymbolBytes;
    const size_t soa_stride   = tile_stripes;
    const size_t m1_sq        = static_cast<size_t>(dp.m1) * dp.m1;
    const size_t work_need1   = align64(21u * m1_sq * soa_stride);
    const size_t work_need2   = align64(m1_sq * tile_bytes + 65536u);
    const size_t work_bytes   = (work_need1 > work_need2) ? work_need1 : work_need2;
    // At e=12, 128 stripes, D and RHS use 192 tiles, the two
    // syndrome buffers and temporary use 33, and work uses <=387072 B.
    static_assert(131072u + 225u * 2048u + 387072u <= kT16InternalRepairWsBytes);
    uint8_t* D_aos      = ptr; ptr += align64(static_cast<size_t>(e) * e * tile_bytes);
    uint8_t* rhs_non_ge = ptr; ptr += align64(static_cast<size_t>(e) * q_cnt * tile_bytes);
    uint8_t* work_buf   = ptr; ptr += work_bytes;
    uint8_t* syn16_buf  = ptr; ptr += align64(16u * tile_bytes);
    uint8_t* gz_buf     = ptr; ptr += align64(16u * tile_bytes);
    uint8_t* col_tmp    = ptr;

    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    const uint8_t* data_surv[kT16K];
    uint8_t* syn16_ptrs[kT16R];
    const uint8_t* gz_ptrs[kT16R];
    for (uint32_t p = 0u; p < kT16R; ++p) {
        syn16_ptrs[p] = syn16_buf + static_cast<size_t>(p) * tile_bytes;
        gz_ptrs[p]    = gz_buf    + static_cast<size_t>(p) * tile_bytes;
    }

    for (size_t st = 0u; st < num_stripes; st += tile_stripes) {
        const size_t n_st = (num_stripes - st < tile_stripes)
                                ? (num_stripes - st)
                                : tile_stripes;
        const size_t n_bytes  = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;

        for (uint32_t ti = 0u; ti < e; ++ti) {
            const uint32_t t = dp.G_E[ti];
            for (uint32_t d = 0u; d < kT16K; ++d) {
                data_surv[d] = (dp.is_erased_alg[kT16R + d] != 0u)
                                   ? nullptr
                                   : (helper_planes[d][t] + byte_off);
            }
            t16_run_cauchy145(kt, data_surv, syn16_ptrs, nullptr, false, n_bytes, gz_buf);
            for (uint32_t p = 0u; p < kT16R; ++p) {
                if (dp.is_erased_alg[p] == 0u) {
                    kt.xor_acc(syn16_ptrs[p], helper_planes[kT16K + p][t] + byte_off, n_bytes);
                }
            }

            for (uint32_t qi = 0u; qi < q_cnt; ++qi) {
                memcpy(rhs_non_ge + static_cast<size_t>(ti * q_cnt + qi) * tile_bytes,
                       syn16_ptrs[dp.Q_E[qi]], n_bytes);
            }

            for (uint32_t r = 0u; r < e; ++r) {
                const uint32_t pr = dp.G_E[r];
                const uint8_t* p4[4] = {
                    helper_planes[dp.ge_surv_peers[ti][0]][pr] + byte_off,
                    helper_planes[dp.ge_surv_peers[ti][1]][pr] + byte_off,
                    helper_planes[dp.ge_surv_peers[ti][2]][pr] + byte_off,
                    helper_planes[dp.ge_surv_peers[ti][3]][pr] + byte_off
                };
                uint8_t* gz_r = gz_buf + static_cast<size_t>(r) * tile_bytes;
                kt.xor_multi_region(gz_r, p4, 4u, n_bytes, false);
                kt.e16_mul_gamma_aos(gz_r, gz_r, n_bytes);
                kt.xor_acc(gz_r, syn16_ptrs[pr], n_bytes);
            }

            uint8_t* d_col_ptrs[kT16R];
            for (uint32_t u = 0u; u < e; ++u) {
                d_col_ptrs[u] = D_aos + static_cast<size_t>(dp.u_gidx[u] * e + ti) * tile_bytes;
            }
            kt.gf8_mul_add_batch(dp.V_RE_inv, e, e, gz_ptrs, d_col_ptrs, n_bytes, false);
        }

        solve_t16_ycat_blocks(plan, kt, dp, D_aos, work_buf, work_bytes, col_tmp, syn16_buf,
                              n_st, soa_stride, tile_bytes);

        for (uint32_t ti = 0u; ti < e; ++ti) {
            const uint32_t t = dp.G_E[ti];
            const size_t t_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;
            const uint8_t* y_col_ro[kT16R];
            for (uint32_t u = 0u; u < e; ++u) {
                const uint8_t* src_y = D_aos + static_cast<size_t>(dp.u_gidx[u] * e + ti) * tile_bytes;
                memcpy(target_outs[u] + t_off, src_y, n_bytes);
                y_col_ro[u] = src_y;
            }

            if (q_cnt > 0u) {
                uint8_t* rhs_ptrs[kT16R];
                for (uint32_t qi = 0u; qi < q_cnt; ++qi) {
                    rhs_ptrs[qi] = rhs_non_ge + static_cast<size_t>(ti * q_cnt + qi) * tile_bytes;
                }
                kt.gf8_mul_add_batch(dp.V_QE, q_cnt, e, y_col_ro, rhs_ptrs, n_bytes, true);
            }

            const uint32_t u_ti = dp.hi_to_u[ti];
            for (uint32_t qi = 0u; qi < q_cnt; ++qi) {
                const uint32_t p = dp.Q_E[qi];
                const uint8_t* p5[5] = {
                    helper_planes[dp.ge_surv_peers[ti][0]][p] + byte_off,
                    helper_planes[dp.ge_surv_peers[ti][1]][p] + byte_off,
                    helper_planes[dp.ge_surv_peers[ti][2]][p] + byte_off,
                    helper_planes[dp.ge_surv_peers[ti][3]][p] + byte_off,
                    rhs_non_ge + static_cast<size_t>(ti * q_cnt + qi) * tile_bytes
                };
                kt.e16_mul_gamma_inv_aos(p5[4], col_tmp, n_bytes);
                p5[4] = col_tmp;
                kt.xor_multi_region(target_outs[u_ti] + static_cast<size_t>(p) * subpacket_bytes + byte_off,
                                    p5, 5u, n_bytes, false);
            }
        }
    }

    if (out_planes_read != nullptr) {
        *out_planes_read = planes_read;
    }
    return LYNX_SUCCESS;
}

LYNX_NOINLINE LynxResult t16_repair_distinct_groups_planes_core(
    const FlatT16Plan&                plan,
    const lynx_internal::KernelTable& kt,
    const uint32_t*                   targets_ext,
    uint32_t                          target_count,
    const uint8_t* const              helper_planes[kT16N][kT16Alpha],
    uint8_t* const*                   target_outs,
    size_t                            subpacket_bytes,
    void*                             ws,
    size_t                            ws_bytes,
    uint32_t*                         out_planes_read) noexcept {
    const LynxResult sz_r = check_t16_subpacket_bytes(subpacket_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (targets_ext == nullptr || target_outs == nullptr ||
        target_count < 3u || target_count > kT16MaxDistinctRepair) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (ws == nullptr || ws_bytes < kT16InternalRepairWsBytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if ((reinterpret_cast<uintptr_t>(ws) & (alignof(T16ErasureDecodePlan) - 1u)) != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }

    uint8_t* base = static_cast<uint8_t*>(ws);
    auto* dp_ptr = static_cast<T16ErasureDecodePlan*>(memmove(base, base, sizeof(T16ErasureDecodePlan)));
    const size_t plan_off = align64(sizeof(T16ErasureDecodePlan));
    // Partial-plane Y3 repair only reads planes G_E, so allow_idle_rows = false!
    if (!build_t16_erasure_decode_plan(plan, kt, targets_ext, target_count,
                                       dp_ptr, base + plan_off, ws_bytes - plan_off, false)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (dp_ptr->distinct_groups == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    return t16_repair_distinct_groups_planes_exec(
        plan, kt, *dp_ptr, target_count, helper_planes,
        target_outs, subpacket_bytes, base + plan_off, out_planes_read);
}

LynxResult t16_repair_distinct_groups_planes_simd(const FlatT16Plan&                plan,
                                                  const lynx_internal::KernelTable& kt,
                                                  const T16ErasureDecodePlan&       dp,
                                                  uint32_t                          target_count,
                                                  const uint8_t* const              helper_planes[kT16N][kT16Alpha],
                                                  uint8_t* const*                   target_outs,
                                                  size_t                            subpacket_bytes,
                                                  void*                             ws,
                                                  size_t                            ws_bytes,
                                                  uint32_t*                         out_planes_read) noexcept {
    const LynxResult sz_r = check_t16_subpacket_bytes(subpacket_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (dp.e != target_count || !dp.distinct_groups || target_outs == nullptr ||
        target_count < 3u || target_count > kT16MaxDistinctRepair) {
        return LYNX_INVALID_ARGUMENT;
    }
    const size_t req = t16_simd_repair_ws_bytes();
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    // Each worker reserves the plan prefix. Worker zero owns the shared plan.
    return t16_repair_distinct_groups_planes_exec(
        plan, kt, dp, target_count, helper_planes, target_outs, subpacket_bytes,
        static_cast<uint8_t*>(ws) + align64(sizeof(T16ErasureDecodePlan)), out_planes_read);
}

bool t16_carve_helper_planes_ws(void*               ws,
                                size_t              ws_bytes,
                                T16HelperPlaneRow** out_planes,
                                void**              out_sub_ws,
                                size_t*             out_sub_ws_bytes,
                                bool                zero_grid) noexcept {
    const size_t req = t16_simd_repair_ws_bytes();
    if (ws == nullptr || ws_bytes < req) {
        return false;
    }
    static constexpr size_t kGridRaw   = static_cast<size_t>(kT16N) * sizeof(T16HelperPlaneRow);
    static constexpr size_t kGridBytes = align64(kGridRaw);
    size_t rem_ws = ws_bytes;
    uint8_t* const base = align_ptr64(ws, &rem_ws);
    if (base == nullptr || rem_ws <= kGridBytes + 64u) {
        return false;
    }
    const size_t sub_bytes = rem_ws - kGridBytes;
    if (sub_bytes < kT16InternalRepairWsBytes) {
        return false;
    }
    auto* const planes = static_cast<T16HelperPlaneRow*>(memmove(base, base, kGridRaw));
    if (zero_grid) {
        memset(planes, 0, kGridRaw);
    }
    *out_planes       = planes;
    *out_sub_ws       = base + kGridBytes;
    *out_sub_ws_bytes = sub_bytes;
    return true;
}

LynxResult t16_repair_single_planes_subws(const FlatT16Plan&                plan,
                                          const lynx_internal::KernelTable& kt,
                                          uint32_t                          target_ext,
                                          const uint8_t* const              helper_planes[kT16N][kT16Alpha],
                                          uint8_t*                          target_out,
                                          size_t                            subpacket_bytes,
                                          void*                             sub_ws,
                                          size_t                            sub_ws_bytes,
                                          uint32_t*                         out_planes_read) noexcept {
    return t16_repair_single_planes_core(
        plan, kt, target_ext, helper_planes, target_out, subpacket_bytes, sub_ws, sub_ws_bytes, out_planes_read);
}

LynxResult t16_repair_two_cross_group_planes_subws(const FlatT16Plan&                plan,
                                                   const lynx_internal::KernelTable& kt,
                                                   uint32_t                          target1_ext,
                                                   uint32_t                          target2_ext,
                                                   const uint8_t* const              helper_planes[kT16N][kT16Alpha],
                                                   uint8_t*                          target1_out,
                                                   uint8_t*                          target2_out,
                                                   size_t                            subpacket_bytes,
                                                   void*                             sub_ws,
                                                   size_t                            sub_ws_bytes,
                                                   uint32_t*                         out_planes_read) noexcept {
    return t16_repair_two_cross_group_planes_core(
        plan, kt, target1_ext, target2_ext, helper_planes,
        target1_out, target2_out, subpacket_bytes, sub_ws, sub_ws_bytes, out_planes_read);
}

LynxResult t16_repair_two_same_group_planes_subws(const FlatT16Plan&                plan,
                                                  const lynx_internal::KernelTable& kt,
                                                  uint32_t                          target1_ext,
                                                  uint32_t                          target2_ext,
                                                  const uint8_t* const              helper_planes[kT16N][kT16Alpha],
                                                  uint8_t*                          target1_out,
                                                  uint8_t*                          target2_out,
                                                  size_t                            subpacket_bytes,
                                                  void*                             sub_ws,
                                                  size_t                            sub_ws_bytes,
                                                  uint32_t*                         out_planes_read) noexcept {
    return t16_repair_two_same_group_planes_core(
        plan, kt, target1_ext, target2_ext, helper_planes,
        target1_out, target2_out, subpacket_bytes, sub_ws, sub_ws_bytes, out_planes_read);
}

LynxResult t16_repair_distinct_groups_planes_subws(const FlatT16Plan&                plan,
                                                   const lynx_internal::KernelTable& kt,
                                                   const uint32_t*                   targets_ext,
                                                   uint32_t                          target_count,
                                                   const uint8_t* const              helper_planes[kT16N][kT16Alpha],
                                                   uint8_t* const*                   target_outs,
                                                   size_t                            subpacket_bytes,
                                                   void*                             sub_ws,
                                                   size_t                            sub_ws_bytes,
                                                   uint32_t*                         out_planes_read) noexcept {
    return t16_repair_distinct_groups_planes_core(
        plan, kt, targets_ext, target_count, helper_planes,
        target_outs, subpacket_bytes, sub_ws, sub_ws_bytes, out_planes_read);
}

namespace {

// Fast unchecked sub-K dispatch: carves helper_planes[80][16] (10,240 B) from ws
// and calls the internal _core repair routines (closing DA2-P1-05 & DA2-P1-02!).
LYNX_NOINLINE LynxResult t16_decode_fast_unchecked_subk(const FlatT16Plan&                plan,
                                                        const lynx_internal::KernelTable& kt,
                                                        const uint8_t* const*             shards,
                                                        const uint32_t*                   erasure_pos_ext,
                                                        uint32_t                          erasure_count,
                                                        uint16_t                          g_mask,
                                                        size_t                            subpacket_bytes,
                                                        uint8_t* const*                   staged_outs,
                                                        void*                             ws,
                                                        size_t                            ws_bytes) noexcept {
    using T16PlaneRow = const uint8_t*[kT16Alpha];
    static constexpr size_t kGridBytes = align64(static_cast<size_t>(kT16N) * sizeof(T16PlaneRow));
    size_t rem_ws = ws_bytes;
    uint8_t* const base = align_ptr64(ws, &rem_ws);
    if (base == nullptr || rem_ws <= kGridBytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    auto* const helper_planes = static_cast<T16PlaneRow*>(memmove(base, base, static_cast<size_t>(kT16N) * sizeof(T16PlaneRow)));
    void* const sub_ws = base + kGridBytes;
    const size_t sub_ws_bytes = rem_ws - kGridBytes;

    uint8_t is_tgt[kT16N] = {};
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        is_tgt[erasure_pos_ext[i]] = 1u;
    }
    for (uint32_t j = 0u; j < kT16N; ++j) {
        const uint32_t gj = t16_ext_group(j);
        const bool is_peer = (((g_mask >> gj) & 1u) != 0u);
        for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
            const bool need = (is_tgt[j] == 0u) && (is_peer || (((g_mask >> pl) & 1u) != 0u));
            helper_planes[j][pl] = need
                ? (shards[j] + static_cast<size_t>(pl) * subpacket_bytes)
                : nullptr;
        }
    }
    if (erasure_count == 1u) {
        return t16_repair_single_planes_core(
            plan, kt, erasure_pos_ext[0], helper_planes, staged_outs[0],
            subpacket_bytes, sub_ws, sub_ws_bytes, nullptr);
    }
    if (erasure_count == 2u) {
        return t16_repair_two_cross_group_planes_core(
            plan, kt, erasure_pos_ext[0], erasure_pos_ext[1], helper_planes,
            staged_outs[0], staged_outs[1], subpacket_bytes, sub_ws, sub_ws_bytes, nullptr);
    }
    return t16_repair_distinct_groups_planes_core(
        plan, kt, erasure_pos_ext, erasure_count, helper_planes, staged_outs,
        subpacket_bytes, sub_ws, sub_ws_bytes, nullptr);
}

LYNX_NOINLINE LynxResult t16_decode_fast_unchecked_same_pair(const FlatT16Plan&                plan,
                                                             const lynx_internal::KernelTable& kt,
                                                             const uint8_t* const*             shards,
                                                             uint32_t                          t1,
                                                             uint32_t                          t2,
                                                             size_t                            subpacket_bytes,
                                                             uint8_t*                          out1,
                                                             uint8_t*                          out2,
                                                             void*                             ws,
                                                             size_t                            ws_bytes) noexcept {
    using T16PlaneRow = const uint8_t*[kT16Alpha];
    static constexpr size_t kGridBytes = align64(static_cast<size_t>(kT16N) * sizeof(T16PlaneRow));
    size_t rem_ws = ws_bytes;
    uint8_t* const base = align_ptr64(ws, &rem_ws);
    if (base == nullptr || rem_ws <= kGridBytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    auto* const helper_planes = static_cast<T16PlaneRow*>(memmove(base, base, static_cast<size_t>(kT16N) * sizeof(T16PlaneRow)));
    void* const sub_ws = base + kGridBytes;
    const size_t sub_ws_bytes = rem_ws - kGridBytes;

    for (uint32_t j = 0u; j < kT16N; ++j) {
        const bool is_t = (j == t1 || j == t2);
        for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
            helper_planes[j][pl] = is_t ? nullptr : (shards[j] + static_cast<size_t>(pl) * subpacket_bytes);
        }
    }
    return t16_repair_two_same_group_planes_core(
        plan, kt, t1, t2, helper_planes, out1, out2, subpacket_bytes, sub_ws, sub_ws_bytes, nullptr);
}

} // namespace

namespace {

LYNX_NOINLINE LynxResult t16_decode_general_ycat_core(
    const FlatT16Plan&                plan,
    const lynx_internal::KernelTable& kt,
    const uint8_t* const*             shards,
    size_t                            subpacket_bytes,
    uint8_t* const*                   staged_outs,
    void*                             ws,
    bool                              skip_final_verify,
    bool                              check_residual,
    bool*                             out_has_preverified_parity,
    LynxResult*                       out_preverified_parity_rc,
    const T16ErasureDecodePlan*       dp_p) noexcept {
    if (ws == nullptr || dp_p == nullptr ||
        (reinterpret_cast<uintptr_t>(ws) & (alignof(T16ErasureDecodePlan) - 1u)) != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    uint8_t* ptr = static_cast<uint8_t*>(ws);
    const T16ErasureDecodePlan& dp = *dp_p;
    const uint32_t e     = dp.e;
    const uint32_t m     = dp.m;
    const uint32_t k_re  = dp.m1 + dp.m2;
    const uint32_t q_cnt = dp.q_cnt;
    bool parity_ok       = true;

    const size_t num_st_init  = subpacket_bytes / kT16SymbolBytes;
    const size_t cap_stripes  = (m <= 6u) ? size_t{256u} : ((m <= 11u) ? size_t{128u} : size_t{64u});
    const size_t tile_stripes = (num_st_init < cap_stripes)
        ? ((num_st_init <= 4u) ? size_t{4u} : ((num_st_init + 3u) & ~size_t{3u}))
        : cap_stripes;
    const size_t tile_bytes   = tile_stripes * kT16SymbolBytes;
    const size_t soa_stride   = tile_stripes;
    const size_t m1_sq        = static_cast<size_t>(dp.m1) * dp.m1;
    const size_t work_need1   = align64(21u * m1_sq * cap_stripes);
    const size_t work_need2   = align64(m1_sq * (cap_stripes * kT16SymbolBytes) + 65536u);
    const size_t work_bytes   = (work_need1 > work_need2) ? work_need1 : work_need2;

    uint8_t* Vinv_S    = ptr; ptr += align64(static_cast<size_t>(e) * m * tile_bytes);
    uint8_t* Q_syn     = ptr; ptr += align64(static_cast<size_t>(q_cnt) * m * tile_bytes);
    uint8_t* D_aos     = ptr; ptr += align64(static_cast<size_t>(m) * m * tile_bytes);
    uint8_t* work_buf  = ptr; ptr += work_bytes;
    uint8_t* syn16_buf = ptr; ptr += align64(16u * tile_bytes);
    uint8_t* gz_buf    = ptr; ptr += align64(16u * tile_bytes);
    uint8_t* col_tmp   = ptr;

    auto is_zero_buf = [](const uint8_t* b, size_t len) noexcept -> bool {
        uint64_t acc = 0u;
        size_t i = 0u;
        for (; i + 8u <= len; i += 8u) {
            uint64_t w;
            memcpy(&w, b + i, 8u);
            acc |= w;
        }
        for (; i < len; ++i) {
            acc |= b[i];
        }
        return acc == 0u;
    };

    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    const uint8_t* data_surv[kT16K];
    uint8_t* syn16_ptrs[kT16R];
    const uint8_t* gz_ptrs[kT16R];
    for (uint32_t p = 0u; p < kT16R; ++p) {
        syn16_ptrs[p] = syn16_buf + static_cast<size_t>(p) * tile_bytes;
        gz_ptrs[p]    = gz_buf    + static_cast<size_t>(p) * tile_bytes;
    }
    uint8_t* out_e[kT16R];
    const uint8_t* out_e_ro[kT16R];

    for (size_t st = 0u; st < num_stripes; st += tile_stripes) {
        const size_t n_st = (num_stripes - st < tile_stripes)
                                ? (num_stripes - st)
                                : tile_stripes;
        const size_t n_bytes  = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;
        const bool   do_chk   = check_residual && parity_ok && (q_cnt > 0u);

        const uint32_t rows_s1 = do_chk ? kT16R : e;
        for (uint32_t t = 0u; t < kT16Alpha; ++t) {
            if (dp.g_to_idx[t] >= 0) {
                continue;
            }
            const size_t t_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;
            for (uint32_t d = 0u; d < kT16K; ++d) {
                data_surv[d] = (dp.is_erased_alg[kT16R + d] != 0u) ? nullptr : (shards[d] + t_off);
            }
            t16_run_cauchy145(kt, data_surv, syn16_ptrs, nullptr, false, n_bytes, gz_buf);
            for (uint32_t p = 0u; p < kT16R; ++p) {
                if (dp.is_erased_alg[p] == 0u) {
                    kt.xor_acc(syn16_ptrs[p], shards[kT16K + p] + t_off, n_bytes);
                }
            }

            for (uint32_t ri = 0u; ri < rows_s1; ++ri) {
                const uint32_t row_p = (ri < e) ? dp.R_E[ri] : dp.Q_E[ri - e];
                const size_t pr_off = static_cast<size_t>(row_p) * subpacket_bytes + byte_off;
                const uint8_t* g5[5] = {
                    shards[t16_alg_to_ext(t)]       + pr_off,
                    shards[t16_alg_to_ext(t + 16u)] + pr_off,
                    shards[t16_alg_to_ext(t + 32u)] + pr_off,
                    shards[t16_alg_to_ext(t + 48u)] + pr_off,
                    shards[t16_alg_to_ext(t + 64u)] + pr_off
                };
                uint8_t* gz_dst = gz_buf + static_cast<size_t>(ri) * tile_bytes;
                kt.xor_multi_region(gz_dst, g5, 5u, n_bytes, false);
                kt.e16_mul_gamma_aos(gz_dst, gz_dst, n_bytes);
                kt.xor_acc(gz_dst, syn16_ptrs[row_p], n_bytes);
            }

            for (uint32_t u = 0u; u < e; ++u) {
                out_e[u]    = staged_outs[u] + t_off;
                out_e_ro[u] = out_e[u];
            }
            kt.gf8_mul_add_batch(dp.V_RE_inv, e, e, gz_ptrs, out_e, n_bytes, false);

            if (do_chk) {
                uint8_t* q_ptrs[kT16R];
                for (uint32_t qi = 0u; qi < q_cnt; ++qi) {
                    q_ptrs[qi] = gz_buf + static_cast<size_t>(e + qi) * tile_bytes;
                }
                kt.gf8_mul_add_batch(dp.V_QE, q_cnt, e, out_e_ro, q_ptrs, n_bytes, true);
                for (uint32_t qi = 0u; qi < q_cnt; ++qi) {
                    if (!is_zero_buf(q_ptrs[qi], n_bytes)) {
                        parity_ok = false;
                        if (!skip_final_verify) {
                            return LYNX_INTEGRITY_FAILURE;
                        }
                        break;
                    }
                }
            }
        }

        if (k_re == 0u) {
            // Track-4 E5 Direct Idle-Row Fastpath (k_re == 0, e.g., d + m <= 16):
            // Every row in R_E is an already-recovered idle plane; 0 recurrence, 0 D_aos!
            for (uint32_t ti = 0u; ti < m; ++ti) {
                const uint32_t t = dp.G_E[ti];
                const size_t t_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;
                for (uint32_t d = 0u; d < kT16K; ++d) {
                    data_surv[d] = (dp.is_erased_alg[kT16R + d] != 0u) ? nullptr : (shards[d] + t_off);
                }
                t16_run_cauchy145(kt, data_surv, syn16_ptrs, nullptr, false, n_bytes, gz_buf);
                for (uint32_t p = 0u; p < kT16R; ++p) {
                    if (dp.is_erased_alg[p] == 0u) {
                        kt.xor_acc(syn16_ptrs[p], shards[kT16K + p] + t_off, n_bytes);
                    }
                }
                if (check_residual && parity_ok && q_cnt > 0u) {
                    for (uint32_t qi = 0u; qi < q_cnt; ++qi) {
                        memcpy(Q_syn + static_cast<size_t>(ti * q_cnt + qi) * tile_bytes,
                               syn16_ptrs[dp.Q_E[qi]], n_bytes);
                    }
                }

                const uint32_t sc = dp.ge_surv_cnt[ti];
                const uint32_t ec = dp.ge_erased_cnt[ti];
                for (uint32_t r = 0u; r < e; ++r) {
                    const size_t pr_off = static_cast<size_t>(dp.R_E[r]) * subpacket_bytes + byte_off;
                    const uint8_t* psrcs[5];
                    uint32_t pcnt = 0u;
                    for (uint32_t i = 0u; i < sc; ++i) {
                        psrcs[pcnt++] = shards[dp.ge_surv_peers[ti][i]] + pr_off;
                    }
                    for (uint32_t i = 0u; i < ec; ++i) {
                        psrcs[pcnt++] = staged_outs[dp.ge_erased_u[ti][i]] + pr_off;
                    }
                    uint8_t* gz_dst = gz_buf + static_cast<size_t>(r) * tile_bytes;
                    kt.xor_multi_region(gz_dst, psrcs, pcnt, n_bytes, false);
                    kt.e16_mul_gamma_aos(gz_dst, gz_dst, n_bytes);
                    kt.xor_acc(gz_dst, syn16_ptrs[dp.R_E[r]], n_bytes);
                }

                for (uint32_t u = 0u; u < e; ++u) {
                    out_e[u] = staged_outs[u] + t_off;
                }
                kt.gf8_mul_add_batch(dp.V_RE_inv, e, e, gz_ptrs, out_e, n_bytes, false);
            }
        } else {
            memset(D_aos, 0, static_cast<size_t>(m) * m * tile_bytes);

            for (uint32_t ti = 0u; ti < m; ++ti) {
                const uint32_t t = dp.G_E[ti];
                const size_t t_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;
                for (uint32_t d = 0u; d < kT16K; ++d) {
                    data_surv[d] = (dp.is_erased_alg[kT16R + d] != 0u) ? nullptr : (shards[d] + t_off);
                }
                t16_run_cauchy145(kt, data_surv, syn16_ptrs, nullptr, false, n_bytes, gz_buf);
                for (uint32_t p = 0u; p < kT16R; ++p) {
                    if (dp.is_erased_alg[p] == 0u) {
                        kt.xor_acc(syn16_ptrs[p], shards[kT16K + p] + t_off, n_bytes);
                    }
                }
                if (check_residual && parity_ok && q_cnt > 0u) {
                    for (uint32_t qi = 0u; qi < q_cnt; ++qi) {
                        memcpy(Q_syn + static_cast<size_t>(ti * q_cnt + qi) * tile_bytes,
                               syn16_ptrs[dp.Q_E[qi]], n_bytes);
                    }
                }

                const uint32_t sc = dp.ge_surv_cnt[ti];
                const uint32_t ec = dp.ge_erased_cnt[ti];
                for (uint32_t r = 0u; r < e; ++r) {
                    const size_t pr_off = static_cast<size_t>(dp.R_E[r]) * subpacket_bytes + byte_off;
                    const uint8_t* psrcs[5];
                    uint32_t pcnt = 0u;
                    for (uint32_t i = 0u; i < sc; ++i) {
                        psrcs[pcnt++] = shards[dp.ge_surv_peers[ti][i]] + pr_off;
                    }
                    if (r >= k_re) {
                        for (uint32_t i = 0u; i < ec; ++i) {
                            psrcs[pcnt++] = staged_outs[dp.ge_erased_u[ti][i]] + pr_off;
                        }
                    }
                    uint8_t* gz_dst = gz_buf + static_cast<size_t>(r) * tile_bytes;
                    if (pcnt == 0u) {
                        memcpy(gz_dst, syn16_ptrs[dp.R_E[r]], n_bytes);
                    } else {
                        kt.xor_multi_region(gz_dst, psrcs, pcnt, n_bytes, false);
                        kt.e16_mul_gamma_aos(gz_dst, gz_dst, n_bytes);
                        kt.xor_acc(gz_dst, syn16_ptrs[dp.R_E[r]], n_bytes);
                    }
                }

                for (uint32_t u = 0u; u < e; ++u) {
                    out_e[u] = Vinv_S + static_cast<size_t>(u * m + ti) * tile_bytes;
                }
                kt.gf8_mul_add_batch(dp.V_RE_inv, e, e, gz_ptrs, out_e, n_bytes, false);

                for (uint32_t u = 0u; u < e; ++u) {
                    const uint32_t hi = dp.u_gidx[u];
                    kt.xor_acc(D_aos + static_cast<size_t>(hi * m + ti) * tile_bytes, out_e[u], n_bytes);
                }
            }

            solve_t16_ycat_blocks(plan, kt, dp, D_aos, work_buf, work_bytes, col_tmp, syn16_buf,
                                  n_st, soa_stride, tile_bytes);

            for (uint32_t ti = 0u; ti < m; ++ti) {
                const uint32_t t = dp.G_E[ti];
                const size_t t_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;

                if (dp.distinct_groups != 0u) {
                    for (uint32_t u = 0u; u < e; ++u) {
                        memcpy(staged_outs[u] + t_off,
                               D_aos + static_cast<size_t>(dp.u_gidx[u] * m + ti) * tile_bytes,
                               n_bytes);
                    }
                } else {
                    for (uint32_t s = 0u; s < k_re; ++s) {
                        kt.e16_mul_gamma_aos(D_aos + static_cast<size_t>(ti * m + s) * tile_bytes,
                                             gz_buf + static_cast<size_t>(s) * tile_bytes, n_bytes);
                    }
                    for (uint32_t u = 0u; u < e; ++u) {
                        out_e[u] = staged_outs[u] + t_off;
                        memcpy(out_e[u], Vinv_S + static_cast<size_t>(u * m + ti) * tile_bytes, n_bytes);
                    }
                    kt.gf8_mul_add_batch(dp.V_inv_m, e, k_re, gz_ptrs, out_e, n_bytes, true);
                }
            }
        }

        // Residual VTC check across all m affected planes AFTER all m planes of staged_outs
        // for this tile have been written (so Q_E rows in H read freshly reconstructed planes!).
        if (check_residual && parity_ok && q_cnt > 0u) {
            for (uint32_t ti = 0u; ti < m && parity_ok; ++ti) {
                const uint32_t t = dp.G_E[ti];
                const size_t t_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;
                for (uint32_t u = 0u; u < e; ++u) {
                    out_e_ro[u] = staged_outs[u] + t_off;
                }
                const uint32_t sc = dp.ge_surv_cnt[ti];
                const uint32_t ec = dp.ge_erased_cnt[ti];
                uint8_t* q_ptrs[kT16R];
                for (uint32_t qi = 0u; qi < q_cnt; ++qi) {
                    const size_t pq_off = static_cast<size_t>(dp.Q_E[qi]) * subpacket_bytes + byte_off;
                    const uint8_t* psrcs[5];
                    uint32_t pcnt = 0u;
                    for (uint32_t i = 0u; i < sc; ++i) {
                        psrcs[pcnt++] = shards[dp.ge_surv_peers[ti][i]] + pq_off;
                    }
                    for (uint32_t i = 0u; i < ec; ++i) {
                        psrcs[pcnt++] = staged_outs[dp.ge_erased_u[ti][i]] + pq_off;
                    }
                    kt.xor_multi_region(col_tmp, psrcs, pcnt, n_bytes, false);
                    kt.e16_mul_gamma_aos(col_tmp, col_tmp, n_bytes);
                    q_ptrs[qi] = Q_syn + static_cast<size_t>(ti * q_cnt + qi) * tile_bytes;
                    kt.xor_acc(q_ptrs[qi], col_tmp, n_bytes);
                }
                kt.gf8_mul_add_batch(dp.V_QE, q_cnt, e, out_e_ro, q_ptrs, n_bytes, true);
                for (uint32_t qi = 0u; qi < q_cnt; ++qi) {
                    if (!is_zero_buf(q_ptrs[qi], n_bytes)) {
                        parity_ok = false;
                        if (!skip_final_verify) {
                            return LYNX_INTEGRITY_FAILURE;
                        }
                        break;
                    }
                }
            }
        }
    }

    if (out_has_preverified_parity != nullptr) {
        *out_has_preverified_parity = true;
    }
    if (out_preverified_parity_rc != nullptr) {
        *out_preverified_parity_rc = parity_ok ? LYNX_SUCCESS : LYNX_INTEGRITY_FAILURE;
    }
    if (skip_final_verify) {
        return LYNX_SUCCESS;
    }
    return parity_ok ? LYNX_SUCCESS : LYNX_INTEGRITY_FAILURE;
}

} // namespace

LynxResult t16_decode_erasures_staged_simd(const FlatT16Plan&                plan,
                                           const lynx_internal::KernelTable& kt,
                                           const uint8_t* const*             shards,
                                           const uint32_t*                   erasure_pos_ext,
                                           uint32_t                          erasure_count,
                                           size_t                            subpacket_bytes,
                                           uint8_t* const*                   staged_outs,
                                           void*                             ws,
                                           size_t                            ws_bytes,
                                           bool                              skip_final_verify,
                                           bool*                             out_has_preverified_parity,
                                           LynxResult*                       out_preverified_parity_rc,
                                           const T16ErasureDecodePlan*       pre_plan) noexcept {
    if (out_has_preverified_parity != nullptr) {
        *out_has_preverified_parity = false;
    }
    if (out_preverified_parity_rc != nullptr) {
        *out_preverified_parity_rc = LYNX_SUCCESS;
    }
    const LynxResult sz_r = check_t16_subpacket_bytes(subpacket_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (erasure_count == 0u) {
        return skip_final_verify
            ? LYNX_SUCCESS
            : t16_verify_simd(plan, kt, shards, subpacket_bytes, ws, ws_bytes);
    }
    if (erasure_count > kT16R) {
        return LYNX_UNCORRECTABLE;
    }
    const size_t req = t16_simd_decode_ws_bytes();
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if ((reinterpret_cast<uintptr_t>(ws) & (alignof(T16ErasureDecodePlan) - 1u)) != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }

    const bool check_residual = (!skip_final_verify) || (out_has_preverified_parity != nullptr);

    // Unchecked decode / repair: route distinct-group e in {1..8} and same-group e == 2 to sub-K!
    if (!check_residual && erasure_count <= 8u) {
        uint16_t g_mask = 0u;
        bool all_distinct = true;
        for (uint32_t i = 0u; i < erasure_count; ++i) {
            const uint16_t bit = static_cast<uint16_t>(uint16_t{1u} << t16_ext_group(erasure_pos_ext[i]));
            if ((g_mask & bit) != 0u) {
                all_distinct = false;
                break;
            }
            g_mask = static_cast<uint16_t>(g_mask | bit);
        }
        if (all_distinct) {
            return t16_decode_fast_unchecked_subk(
                plan, kt, shards, erasure_pos_ext, erasure_count, g_mask,
                subpacket_bytes, staged_outs, ws, ws_bytes);
        }
        if (erasure_count == 2u) {
            return t16_decode_fast_unchecked_same_pair(
                plan, kt, shards, erasure_pos_ext[0], erasure_pos_ext[1],
                subpacket_bytes, staged_outs[0], staged_outs[1], ws, ws_bytes);
        }
    }

    if (ws == nullptr || (reinterpret_cast<uintptr_t>(ws) & (alignof(T16ErasureDecodePlan) - 1u)) != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    uint8_t* ptr = static_cast<uint8_t*>(ws);
    size_t rem_ws = ws_bytes;
    const T16ErasureDecodePlan* dp_p = pre_plan;
    if (dp_p == nullptr) {
        const size_t plan_sz = align64(sizeof(T16ErasureDecodePlan));
        if (rem_ws < plan_sz) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
        auto* local_dp = static_cast<T16ErasureDecodePlan*>(memmove(ptr, ptr, sizeof(T16ErasureDecodePlan)));
        ptr += plan_sz;
        rem_ws -= plan_sz;
        if (!build_t16_erasure_decode_plan(plan, kt, erasure_pos_ext, erasure_count,
                                           local_dp, ptr, rem_ws, true)) {
            return LYNX_INTERNAL_ERROR;
        }
        dp_p = local_dp;
    }
    return t16_decode_general_ycat_core(
        plan, kt, shards, subpacket_bytes,
        staged_outs, ptr, skip_final_verify, check_residual,
        out_has_preverified_parity, out_preverified_parity_rc, dp_p);
}
} // namespace detail
} // namespace cyclic
} // namespace lynx
