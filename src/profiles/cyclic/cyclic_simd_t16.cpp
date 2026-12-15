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

static constexpr size_t kT16EncStripes        = 64u;   // 1,024 B AoS / 64 B (1xZMM) SoA
static constexpr size_t kT16RepStripes        = 256u;  // 4,096 B AoS / 256 B (4xZMM) SoA
static constexpr size_t kT16SameGrpStripes    = 128u;  // 2,048 B AoS / 128 B (2xZMM) SoA
static constexpr size_t kT16VerStackStripes   = 64u;   // 1,024 B AoS (< 15 KiB stack)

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
            a = static_cast<uint8_t>(a ^ 0x1Bu);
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
        g = t16_gf8_mul_ce(g, 0x03u);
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
//   - On AVX512_GFNI / AVX512 / AVX2_GFNI: single-pass L1d-skewed in-register A1 leaf (kt.t16_cauchy145).
//   - On AVX2 / SSSE3 / NEON / SCALAR: 256B-strip KernelTable butterfly (145 vs 360 muls = 2.48x fewer!).
struct T16AffTwFallback {
    uint8_t s0[8];
    uint8_t s1[4];
    uint8_t s2[2];
    uint8_t s3;
};

constexpr T16AffTwFallback kT16AffTwFb[4] = {
    {{0x10u, 0x12u, 0x14u, 0x16u, 0x18u, 0x1au, 0x1cu, 0x1eu}, {0x78u, 0x7eu, 0x64u, 0x62u}, {0x67u, 0x71u}, 0x0du},
    {{0x20u, 0x22u, 0x24u, 0x26u, 0x28u, 0x2au, 0x2cu, 0x2eu}, {0xebu, 0xedu, 0xf7u, 0xf1u}, {0x52u, 0x44u}, 0xc8u},
    {{0x30u, 0x32u, 0x34u, 0x36u, 0x38u, 0x3au, 0x3cu, 0x3eu}, {0x93u, 0x95u, 0x8fu, 0x89u}, {0x35u, 0x23u}, 0xc5u},
    {{0x40u, 0x42u, 0x44u, 0x46u, 0x48u, 0x4au, 0x4cu, 0x4eu}, {0xa1u, 0xa7u, 0xbdu, 0xbbu}, {0xbcu, 0xaau}, 0x3fu},
};

LYNX_NOINLINE void t16_cauchy145_kt_fallback(const lynx_internal::KernelTable& kt,
                                             const uint8_t* const              data_in[64],
                                             uint8_t* const                    y_out[16],
                                             uint8_t* const                    dxor_out[16],
                                             bool                              xor_diag_into_y,
                                             size_t                            bytes) noexcept {
    static constexpr size_t kStrip = 256u;
    alignas(64) uint8_t x[16][kStrip];
    alignas(64) uint8_t acc[16][kStrip];
    alignas(64) uint8_t dx[16][kStrip];
    const bool need_dx = (dxor_out != nullptr) || xor_diag_into_y;

    auto inv_bf = [&](uint32_t a, uint32_t b, uint8_t c, size_t len) noexcept {
        kt.xor_acc(x[b], x[a], len);
        kt.gf8_muladd(x[a], x[b], c, len);
    };
    auto fwd_bf = [&](uint32_t a, uint32_t b, uint8_t c, size_t len) noexcept {
        if (c != 0u) {
            kt.gf8_muladd(x[a], x[b], c, len);
        }
        kt.xor_acc(x[b], x[a], len);
    };

    for (size_t off = 0u; off < bytes; off += kStrip) {
        const size_t len = (bytes - off < kStrip) ? (bytes - off) : kStrip;
        for (uint32_t m = 0u; m < 4u; ++m) {
            const uint8_t* const* dm = data_in + m * 16u;
            for (uint32_t j = 0u; j < 16u; ++j) {
                if (dm[j] != nullptr) {
                    memcpy(x[j], dm[j] + off, len);
                } else {
                    memset(x[j], 0, len);
                }
                if (need_dx) {
                    if (m == 0u) memcpy(dx[j], x[j], len);
                    else         kt.xor_acc(dx[j], x[j], len);
                }
            }
            const T16AffTwFallback& tw = kT16AffTwFb[m];
            for (uint32_t i = 0u; i < 8u; ++i) inv_bf(2u * i, 2u * i + 1u, tw.s0[i], len);
            for (uint32_t g = 0u; g < 4u; ++g) {
                inv_bf(4u * g + 0u, 4u * g + 2u, tw.s1[g], len);
                inv_bf(4u * g + 1u, 4u * g + 3u, tw.s1[g], len);
            }
            for (uint32_t g = 0u; g < 2u; ++g) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    inv_bf(8u * g + j, 8u * g + j + 4u, tw.s2[g], len);
                }
            }
            for (uint32_t j = 0u; j < 8u; ++j) inv_bf(j, j + 8u, tw.s3, len);

            if (m == 0u) {
                for (uint32_t j = 0u; j < 16u; ++j) memcpy(acc[j], x[j], len);
            } else if (m < 3u) {
                for (uint32_t j = 0u; j < 16u; ++j) kt.xor_acc(acc[j], x[j], len);
            } else {
                for (uint32_t j = 0u; j < 16u; ++j) kt.xor_acc(x[j], acc[j], len);
            }
        }
        for (uint32_t j = 0u; j < 8u; ++j) fwd_bf(j, j + 8u, 0x00u, len);
        for (uint32_t j = 0u; j < 4u; ++j) fwd_bf(j, j + 4u, 0x00u, len);
        for (uint32_t j = 0u; j < 4u; ++j) fwd_bf(8u + j, 12u + j, 0x16u, len);
        static constexpr uint8_t kFwdS1[4] = {0x00u, 0x06u, 0x1cu, 0x1au};
        for (uint32_t g = 0u; g < 4u; ++g) {
            fwd_bf(4u * g + 0u, 4u * g + 2u, kFwdS1[g], len);
            fwd_bf(4u * g + 1u, 4u * g + 3u, kFwdS1[g], len);
        }
        for (uint32_t i = 0u; i < 8u; ++i) fwd_bf(2u * i, 2u * i + 1u, static_cast<uint8_t>(2u * i), len);

        for (uint32_t j = 0u; j < 16u; ++j) {
            if (dxor_out != nullptr) {
                memcpy(dxor_out[j] + off, dx[j], len);
            }
            if (xor_diag_into_y) {
                kt.xor_diff(x[j], dx[j], y_out[j] + off, len);
            } else {
                memcpy(y_out[j] + off, x[j], len);
            }
        }
    }
}

inline void t16_run_cauchy145(const lynx_internal::KernelTable& kt,
                              const uint8_t* const              data_in[64],
                              uint8_t* const                    y_out[16],
                              uint8_t* const                    dxor_out[16],
                              bool                              xor_diag_into_y,
                              size_t                            bytes) noexcept {
    if (kt.t16_cauchy145 != nullptr) {
        kt.t16_cauchy145(data_in, y_out, dxor_out, xor_diag_into_y, bytes);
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
    (void)x_buf;
    const uint8_t* masked_in[kT16K];
    for (uint32_t d = 0u; d < kT16K; ++d) {
        masked_in[d] = (skip_data_mask != nullptr && skip_data_mask[d] != 0u) ? nullptr : data_in[d];
    }
    uint8_t* out_p[kT16R];
    for (uint32_t p = 0u; p < kT16R; ++p) {
        out_p[p] = out_buf + static_cast<size_t>(p) * out_stride;
    }
    t16_run_cauchy145(kt, masked_in, out_p, nullptr, false, n_bytes);
}

// Sparse 26-mul (vs 169-mul dense!) V_QE_inv application for 230 same-group 2-node repair:
//   - For pe in {fa_pe, fb_pe}: out[pe] = V_QE_inv[pe][pg]*in[pg] ^ V_QE_inv[pe][ph]*in[ph]
//   - For all other 11 pe (parity c = E_Q[pe], row r = q_pos[c]):
//       out[pe] = in[r] ^ V_QE_inv[pe][pg]*in[pg] ^ V_QE_inv[pe][ph]*in[ph]
void apply_sparse_vqe_inv(const lynx_internal::KernelTable& kt,
                          const uint8_t                     V_QE_inv[169],
                          uint32_t                          pg,
                          uint32_t                          ph,
                          uint32_t                          fa_pe,
                          uint32_t                          fb_pe,
                          const uint32_t                    pe_diag_row[13],
                          const uint8_t* const              in_q[13],
                          uint8_t* const                    out_pe[13],
                          size_t                            n_bytes,
                          bool                              accumulate) noexcept {
    const uint8_t* in_pg = in_q[pg];
    const uint8_t* in_ph = in_q[ph];
    for (uint32_t pe = 0u; pe < 13u; ++pe) {
        const uint8_t c_pg = V_QE_inv[pe * 13u + pg];
        const uint8_t c_ph = V_QE_inv[pe * 13u + ph];
        uint8_t* dst = out_pe[pe];
        if (!accumulate) {
            if (pe == fa_pe || pe == fb_pe) {
                memset(dst, 0, n_bytes);
            } else {
                memcpy(dst, in_q[pe_diag_row[pe]], n_bytes);
            }
        } else if (pe != fa_pe && pe != fb_pe) {
            kt.xor_acc(dst, in_q[pe_diag_row[pe]], n_bytes);
        }
        if (c_pg != 0u && c_ph != 0u) {
            kt.gf8_muladd_2way(dst, in_pg, c_pg, in_ph, c_ph, n_bytes);
        } else if (c_pg != 0u) {
            kt.gf8_muladd(dst, in_pg, c_pg, n_bytes);
        } else if (c_ph != 0u) {
            kt.gf8_muladd(dst, in_ph, c_ph, n_bytes);
        }
    }
}

// Exact 1-mul z^-1 = (1 + gamma)^-1 in SoA (`in_lanes` and `out_lanes` pairwise disjoint).
void e16_mul_z_inv_soa(const lynx_internal::KernelTable& kt,
                       const uint8_t* const              in_lanes[16],
                       uint8_t* const                    out_lanes[16],
                       uint8_t                           c_inv,
                       size_t                            len) noexcept {
    kt.gf8_mul(out_lanes[15], in_lanes[0], c_inv, len);
    kt.xor_diff(in_lanes[1], out_lanes[15], out_lanes[0], len);
    memcpy(out_lanes[1], in_lanes[2], len);
    kt.xor_diff(in_lanes[3], out_lanes[15], out_lanes[2], len);
    for (uint32_t k = 3u; k < 15u; ++k) {
        memcpy(out_lanes[k], in_lanes[k + 1u], len);
    }
}

// Exact 2-mul z^-2 = (1 + gamma^2)^-1 in SoA (`in_lanes` and `out_lanes` pairwise disjoint;
// `tmp` requires `len` bytes).
void e16_mul_z2_inv_soa(const lynx_internal::KernelTable& kt,
                        const uint8_t* const              in_lanes[16],
                        uint8_t* const                    out_lanes[16],
                        uint8_t*                          tmp,
                        uint8_t                           c_inv,
                        size_t                            len) noexcept {
    kt.gf8_mul(out_lanes[14], in_lanes[0], c_inv, len);
    kt.xor_diff(in_lanes[1], out_lanes[14], tmp, len);
    kt.gf8_mul(out_lanes[15], tmp, c_inv, len);
    kt.xor_diff(in_lanes[2], out_lanes[15], out_lanes[0], len);
    kt.xor_diff(in_lanes[3], out_lanes[14], out_lanes[1], len);
    kt.xor_diff(in_lanes[4], out_lanes[15], out_lanes[2], len);
    for (uint32_t k = 3u; k < 14u; ++k) {
        memcpy(out_lanes[k], in_lanes[k + 2u], len);
    }
}

inline size_t align64(size_t n) noexcept {
    return (n + 63u) & ~size_t{63u};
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

// Batched gamma = (1 + z) multiplication in SoA:
//   out[0] = in[0] ^ (0x06 * in[15])
//   out[1] = in[1] ^ in[0] ^ in[15]
//   out[2] = in[2] ^ in[1]
//   out[3] = in[3] ^ in[2] ^ in[15]
//   out[k] = in[k] ^ in[k-1]  (k = 4..15)
// `in_lanes` and `out_lanes` must be pairwise disjoint.
void e16_mul_gamma_soa(const lynx_internal::KernelTable& kt,
                       const uint8_t* const              in_lanes[16],
                       uint8_t* const                    out_lanes[16],
                       size_t                            len) noexcept {
    const uint8_t* top = in_lanes[15];
    memcpy(out_lanes[0], in_lanes[0], len);
    kt.gf8_muladd(out_lanes[0], top, kE16Const, len);

    const uint8_t* s1[3] = {in_lanes[1], in_lanes[0], top};
    kt.xor_multi_region(out_lanes[1], s1, 3u, len, false);

    kt.xor_diff(in_lanes[2], in_lanes[1], out_lanes[2], len);

    const uint8_t* s3[3] = {in_lanes[3], in_lanes[2], top};
    kt.xor_multi_region(out_lanes[3], s3, 3u, len, false);

    for (uint32_t k = 4u; k < 16u; ++k) {
        kt.xor_diff(in_lanes[k], in_lanes[k - 1u], out_lanes[k], len);
    }
}

// Exact 1-mul / 31-XOR telescoping gamma^-1 = (1 + z)^-1 in SoA:
//   (1 + z) * b = a (mod z^16 + z^3 + z + 0x06)
//   => sum_{k=0..15} a[k] = (1 ^ 0x06) * b[15] = 0x07 * b[15]
//   => b[15] = 0x07^-1 * XOR_{k=0..15} a[k]
//   => b[k-1] = a[k] ^ b[k]  (k = 15 down to 4)
//   => b[2]   = a[3] ^ b[3] ^ b[15]
//   => b[1]   = a[2] ^ b[2]
//   => b[0]   = a[1] ^ b[1] ^ b[15]
// `in_lanes` and `out_lanes` must be pairwise disjoint.
void e16_mul_gamma_inv_soa(const lynx_internal::KernelTable& kt,
                           const uint8_t* const              in_lanes[16],
                           uint8_t* const                    out_lanes[16],
                           uint8_t*                          sum_tmp,
                           size_t                            len) noexcept {
    const uint8_t c1_inv = gf8_inv(static_cast<uint8_t>(1u ^ kE16Const));
    kt.xor_multi_region(sum_tmp, in_lanes, 16u, len, false);
    kt.gf8_mul(out_lanes[15], sum_tmp, c1_inv, len);

    for (uint32_t k = 15u; k >= 4u; --k) {
        kt.xor_diff(in_lanes[k], out_lanes[k], out_lanes[k - 1u], len);
    }
    const uint8_t* s2[3] = {in_lanes[3], out_lanes[3], out_lanes[15]};
    kt.xor_multi_region(out_lanes[2], s2, 3u, len, false);

    kt.xor_diff(in_lanes[2], out_lanes[2], out_lanes[1], len);

    const uint8_t* s0[3] = {in_lanes[1], out_lanes[1], out_lanes[15]};
    kt.xor_multi_region(out_lanes[0], s0, 3u, len, false);
}

// Exact 0-mul 4-bit XOR Zeta/Mobius butterfly in-place across 16 SoA lanes:
// Converts BOTH standard z-basis <-> gamma-power (1+z)-basis (self-inverse!).
void e16_zeta4_inplace_soa(const lynx_internal::KernelTable& kt,
                           uint8_t* const                    lanes[16],
                           size_t                            len) noexcept {
    for (uint32_t bit = 0u; bit < 4u; ++bit) {
        const uint32_t step = uint32_t{1u} << bit;
        for (uint32_t i = 0u; i < 16u; ++i) {
            if ((i & step) == 0u) {
                kt.xor_acc(lanes[i], lanes[i | step], len);
            }
        }
    }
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

// Vectorized apply_T over `n_stripes` parallel GF(2^8) lanes:
//   out[u * dim + v] = sum_t B[u * dim + t] * W[v * dim + t].
// Transposes W -> W_T[t * dim + v] in L1d, then executes ONE single contiguous
// `kt.gf8_mul_add_batch(B, dim, dim, ..., dim * soa_stride)` call (13x fewer calls & 13x wider!).
void apply_T_strip(const lynx_internal::KernelTable& kt,
                   uint32_t                          dim,
                   const uint8_t*                    B,
                   const uint8_t*                    W_strips,
                   uint8_t*                          out_strips,
                   uint8_t*                          trans_tmp,
                   size_t                            n_stripes,
                   size_t                            soa_stride) noexcept {
    if (dim == 1u) {
        (void)n_stripes;
        // Write full `soa_stride` bytes so partial-tile lanes [n_stripes..soa_stride)
        // never propagate uninitialized stack/workspace padding into dim2_bytes ops.
        kt.gf8_mul(out_strips, W_strips, B[0], soa_stride);
        return;
    }
    const size_t row_bytes = static_cast<size_t>(dim) * soa_stride;
    // Transpose dim x dim blocks of `soa_stride` bytes into trans_tmp[t * dim + v].
    for (uint32_t v = 0u; v < dim; ++v) {
        const uint8_t* wv = W_strips + static_cast<size_t>(v) * row_bytes;
        for (uint32_t t = 0u; t < dim; ++t) {
            memcpy(trans_tmp + static_cast<size_t>(t * dim + v) * soa_stride,
                   wv + static_cast<size_t>(t) * soa_stride,
                   soa_stride);
        }
    }
    const uint8_t* in_rows[16];
    uint8_t* out_rows[16];
    for (uint32_t u = 0u; u < dim; ++u) {
        in_rows[u]  = trans_tmp  + static_cast<size_t>(u) * row_bytes;
        out_rows[u] = out_strips + static_cast<size_t>(u) * row_bytes;
    }
    kt.gf8_mul_add_batch(B, dim, dim, in_rows, out_rows, row_bytes, false);
}

// Solve gamma^16 recurrence IN-PLACE in `DG_layers` (`16 * dim2 * soa_stride` bytes),
// then convert gamma-power basis -> standard E_16 basis via 0-mul 4-bit XOR Zeta!
// `rec_tmp` requires `5 * dim2 * soa_stride` bytes.
// Writes `dim2` E_16 standard-basis layers back into `DG_layers` (`j * dim2 + idx`),
// AND transposes to AoS `Y_out_aos` (stride `tile_bytes`) when `Y_out_aos != nullptr`.
void solve_gamma_recurrence_inplace(const FlatT16Plan&                plan,
                                    const lynx_internal::KernelTable& kt,
                                    uint32_t                          dim,
                                    const uint8_t*                    B,
                                    const uint8_t*                    m_inv,
                                    uint8_t*                          DG_layers,
                                    uint8_t*                          rec_tmp,
                                    uint8_t*                          Y_out_aos,
                                    size_t                            n_stripes,
                                    size_t                            soa_stride,
                                    size_t                            tile_bytes) noexcept {
    const uint32_t dim2 = dim * dim;
    const size_t dim2_bytes = static_cast<size_t>(dim2) * soa_stride;

    uint8_t* P_cur   = rec_tmp + 0u * dim2_bytes;
    uint8_t* TP      = rec_tmp + 1u * dim2_bytes;
    uint8_t* Y_last  = rec_tmp + 2u * dim2_bytes;
    uint8_t* TY_last = rec_tmp + 3u * dim2_bytes;
    uint8_t* TY_prev = rec_tmp + 4u * dim2_bytes;

    // Forward recurrence: P_cur = D_15 ^ T(D_14 ^ ... T(D_0))
    // Use `Y_last` transiently as `trans_tmp` during forward loop (dead until matvec!).
    memcpy(P_cur, DG_layers, dim2_bytes);
    for (uint32_t j = 1u; j < 16u; ++j) {
        apply_T_strip(kt, dim, B, P_cur, TP, Y_last, n_stripes, soa_stride);
        const uint8_t* Dj = DG_layers + static_cast<size_t>(j) * dim2_bytes;
        kt.xor_diff(Dj, TP, P_cur, dim2_bytes);
    }

    // Y_last = m_inv * P_cur (single batched dim2 x dim2 GF8 matvec!)
    if (n_stripes < soa_stride) {
        memset(Y_last, 0, dim2_bytes);
    }
    const uint8_t* p_ptrs[256];
    uint8_t* y_last_ptrs[256];
    for (uint32_t i = 0u; i < dim2; ++i) {
        p_ptrs[i]      = P_cur  + static_cast<size_t>(i) * soa_stride;
        y_last_ptrs[i] = Y_last + static_cast<size_t>(i) * soa_stride;
    }
    kt.gf8_mul_add_batch(m_inv, dim2, dim2, p_ptrs, y_last_ptrs, n_stripes, false);

    // P_cur and TP are now dead — reuse P_cur as `trans_tmp`!
    apply_T_strip(kt, dim, B, Y_last, TY_last, P_cur, n_stripes, soa_stride);

    // Layer 0 in-place: Y[0] = D[0] ^ c_0 * TY_last (ONE call of dim2_bytes!)
    {
        const uint8_t c0 = plan.c_min[0];
        if (c0 == 1u) {
            kt.xor_acc(DG_layers, TY_last, dim2_bytes);
        } else if (c0 != 0u) {
            kt.gf8_muladd(DG_layers, TY_last, c0, dim2_bytes);
        }
    }

    // Layers 1..14 in-place: Y[j] = D[j] ^ T(Y[j-1]) ^ c_j * TY_last (ONE call each!)
    for (uint32_t j = 1u; j < 15u; ++j) {
        apply_T_strip(kt, dim, B,
                      DG_layers + static_cast<size_t>(j - 1u) * dim2_bytes,
                      TY_prev, P_cur, n_stripes, soa_stride);
        uint8_t* Yj = DG_layers + static_cast<size_t>(j) * dim2_bytes;
        kt.xor_acc(Yj, TY_prev, dim2_bytes);
        const uint8_t cj = plan.c_min[j];
        if (cj == 1u) {
            kt.xor_acc(Yj, TY_last, dim2_bytes);
        } else if (cj != 0u) {
            kt.gf8_muladd(Yj, TY_last, cj, dim2_bytes);
        }
    }

    // Layer 15 = Y_last (ONE memcpy of dim2_bytes!)
    memcpy(DG_layers + 15u * dim2_bytes, Y_last, dim2_bytes);

    // Convert ALL dim2 cells from gamma-power basis -> E_16 standard basis in ONE shot
    // via 0-mul 4-bit XOR Zeta! Each layer `j` is contiguous of length `dim2 * soa_stride`!
    uint8_t* layer_ptrs[16];
    for (uint32_t j = 0u; j < 16u; ++j) {
        layer_ptrs[j] = DG_layers + static_cast<size_t>(j) * dim2_bytes;
    }
    e16_zeta4_inplace_soa(kt, layer_ptrs, dim2_bytes);

    if (Y_out_aos != nullptr) {
        const uint8_t* cell_lanes[16];
        for (uint32_t idx = 0u; idx < dim2; ++idx) {
            for (uint32_t j = 0u; j < 16u; ++j) {
                cell_lanes[j] = layer_ptrs[j] + static_cast<size_t>(idx) * soa_stride;
            }
            kt.soa16_to_aos16(cell_lanes, Y_out_aos + static_cast<size_t>(idx) * tile_bytes, n_stripes);
        }
    }
}

// Exact 0-inversion closed-form solver for 230_flat_t16 same-group 2-node repair!
// Exploits the exact algebraic structure of B_Q (13x13):
//   - Row ph is identically zero
//   - Row pg has nonzeros ONLY in columns {pg, ph} (values a, b)
//   - Every other row u != pg, ph has ONLY B_Q[u][pg]=c_u, B_Q[u][ph]=d_u, B_Q[u][u]=1
// Eliminates 169x169 GF8 setup inversion (4.8M ops), 169x169 matmul, 30 apply_T_strip calls,
// and 2x Zeta_4 transforms; solves directly in standard E_16 z-basis using z^-1 (1 mul) and z^-2 (2 muls)!
LYNX_NOINLINE void solve_same_group_bq_closed_form(
    const lynx_internal::KernelTable& kt,
    uint32_t                          pg,
    uint32_t                          ph,
    const uint8_t                     B_Q[169],
    const uint8_t                     mat_inv_1_ag[256],
    const uint8_t                     mat_inv_1_ag2[256],
    uint8_t                           c_inv,
    uint8_t*                          DQ_layers, // 16 * 169 * kSoaS (in-place D -> Y in z-basis)
    uint8_t*                          soa_in,    // 16 * 39 * kSoaS
    uint8_t*                          soa_out,   // 16 * 39 * kSoaS
    uint8_t*                          rec_tmp,   // >= 33 * 16 * kSoaS (~66 KiB)
    size_t                            n_st,
    size_t                            soa_stride) noexcept {
    uint32_t others[11];
    uint32_t oc = 0u;
    for (uint32_t u = 0u; u < 13u; ++u) {
        if (u != pg && u != ph) {
            others[oc++] = u;
        }
    }
    const uint8_t a = B_Q[pg * 13u + pg];
    const uint8_t b = B_Q[pg * 13u + ph];

    auto cell = [&](uint32_t k, uint32_t u, uint32_t v) noexcept -> uint8_t* {
        return DQ_layers + (static_cast<size_t>(k) * 169u + static_cast<size_t>(u * 13u + v)) * soa_stride;
    };

    uint8_t M_s2[12u * 2u];
    M_s2[0] = a;
    M_s2[1] = b;
    for (uint32_t i = 0u; i < 11u; ++i) {
        const uint32_t u = others[i];
        M_s2[2u * (1u + i) + 0u] = B_Q[u * 13u + pg];
        M_s2[2u * (1u + i) + 1u] = B_Q[u * 13u + ph];
    }
    const uint8_t* M_cd = M_s2 + 2u; // 11 x 2 matrix [c_u, d_u]

    const uint8_t* in_r[16];
    uint8_t* out_w[16];
    const uint8_t* out_r[16];
    uint8_t* in_w[16];

    // Step 1: Row ph is already Y[ph][0..12] = D[ph][0..12] in place!

    // Step 2 (gamma-commuted!): Multiply Row ph (13 cells) by gamma ONCE, then 16 batched 12x2 matmuls!
    {
        const size_t b13 = 13u * n_st;
        for (uint32_t k = 0u; k < 16u; ++k) {
            const uint8_t* row_ph = cell(k, ph, 0u);
            in_r[k]  = (soa_stride == n_st) ? row_ph : (soa_in + static_cast<size_t>(k) * b13);
            out_w[k] = soa_out + static_cast<size_t>(k) * b13;
            if (soa_stride != n_st) {
                uint8_t* ik = soa_in + static_cast<size_t>(k) * b13;
                for (uint32_t c = 0u; c < 13u; ++c) {
                    memcpy(ik + static_cast<size_t>(c) * n_st, cell(k, ph, c), n_st);
                }
            }
        }
        e16_mul_gamma_soa(kt, in_r, out_w, b13);
        for (uint32_t k = 0u; k < 16u; ++k) {
            const uint8_t* ok = out_w[k];
            const uint8_t* src2[2] = {
                ok + static_cast<size_t>(pg) * n_st,
                ok + static_cast<size_t>(ph) * n_st
            };
            uint8_t* dst12[12];
            dst12[0] = cell(k, pg, ph);
            for (uint32_t i = 0u; i < 11u; ++i) {
                dst12[1u + i] = cell(k, others[i], ph);
                kt.xor_acc(dst12[1u + i], ok + static_cast<size_t>(others[i]) * n_st, n_st);
            }
            kt.gf8_mul_add_batch(M_s2, 12u, 2u, src2, dst12, n_st, true);
        }
    }

    // Step 3: Cell (pg, pg): Y[pg][pg] = inv(1 + a*gamma) * (D[pg][pg] ^ gamma * (b * Y[pg][ph]))
    {
        for (uint32_t k = 0u; k < 16u; ++k) {
            uint8_t* ik = soa_in + static_cast<size_t>(k) * n_st;
            in_w[k]  = ik;
            in_r[k]  = ik;
            out_w[k] = soa_out + static_cast<size_t>(k) * n_st;
            out_r[k] = out_w[k];
            if (b == 0u)      memset(ik, 0, n_st);
            else if (b == 1u) memcpy(ik, cell(k, pg, ph), n_st);
            else              kt.gf8_mul(ik, cell(k, pg, ph), b, n_st);
        }
        e16_mul_gamma_soa(kt, in_r, out_w, n_st);
        for (uint32_t k = 0u; k < 16u; ++k) {
            kt.xor_diff(cell(k, pg, pg), out_w[k], in_w[k], n_st);
        }
        kt.gf8_mul_add_batch(mat_inv_1_ag, 16u, 16u, in_r, out_w, n_st, false);
        for (uint32_t k = 0u; k < 16u; ++k) {
            memcpy(cell(k, pg, pg), out_w[k], n_st);
        }
    }

    // Step 4: 11 coupled pairs (Y[pg][u], Y[u][pg]) for u = others[0..10].
    {
        const size_t b11 = 11u * n_st;
        const size_t b2  = 2u * n_st;
        uint8_t* rhs1 = rec_tmp;
        uint8_t* rhs2 = rec_tmp + align64(16u * b11);

        // rhs1[i] = D[pg][u] ^ b * (gamma * Y[u][ph])
        for (uint32_t k = 0u; k < 16u; ++k) {
            uint8_t* ik = soa_in + static_cast<size_t>(k) * b11;
            in_r[k]  = ik;
            out_w[k] = soa_out + static_cast<size_t>(k) * b11;
            for (uint32_t i = 0u; i < 11u; ++i) {
                memcpy(ik + static_cast<size_t>(i) * n_st, cell(k, others[i], ph), n_st);
            }
        }
        e16_mul_gamma_soa(kt, in_r, out_w, b11);
        for (uint32_t k = 0u; k < 16u; ++k) {
            uint8_t* r1k = rhs1 + static_cast<size_t>(k) * b11;
            const uint8_t* ok = out_w[k];
            for (uint32_t i = 0u; i < 11u; ++i) {
                memcpy(r1k + static_cast<size_t>(i) * n_st, cell(k, pg, others[i]), n_st);
            }
            if (b == 1u) {
                kt.xor_acc(r1k, ok, b11);
            } else if (b != 0u) {
                kt.gf8_muladd(r1k, ok, b, b11);
            }
        }

        // rhs2[i] = D[u][pg] ^ cu * (gamma * Y[pg][pg]) ^ du * (gamma * Y[pg][ph]) (2-cell gamma mul!)
        for (uint32_t k = 0u; k < 16u; ++k) {
            uint8_t* ik = soa_in + static_cast<size_t>(k) * b2;
            in_r[k]  = ik;
            out_w[k] = soa_out + static_cast<size_t>(k) * b2;
            memcpy(ik,        cell(k, pg, pg), n_st);
            memcpy(ik + n_st, cell(k, pg, ph), n_st);
        }
        e16_mul_gamma_soa(kt, in_r, out_w, b2);
        for (uint32_t k = 0u; k < 16u; ++k) {
            uint8_t* r2k = rhs2 + static_cast<size_t>(k) * b11;
            const uint8_t* ok = out_w[k];
            const uint8_t* src2[2] = {ok, ok + n_st};
            uint8_t* dst11[11];
            for (uint32_t i = 0u; i < 11u; ++i) {
                dst11[i] = r2k + static_cast<size_t>(i) * n_st;
                memcpy(dst11[i], cell(k, others[i], pg), n_st);
            }
            kt.gf8_mul_add_batch(M_cd, 11u, 2u, src2, dst11, n_st, true);
        }

        // Y[pg][u] = inv(1 + a*gamma^2) * (rhs1[i] ^ gamma * (a * rhs2[i]))
        for (uint32_t k = 0u; k < 16u; ++k) {
            uint8_t* ik = soa_in + static_cast<size_t>(k) * b11;
            in_w[k]  = ik;
            in_r[k]  = ik;
            out_w[k] = soa_out + static_cast<size_t>(k) * b11;
            out_r[k] = out_w[k];
            const uint8_t* r2k = rhs2 + static_cast<size_t>(k) * b11;
            if (a == 0u)      memset(ik, 0, b11);
            else if (a == 1u) memcpy(ik, r2k, b11);
            else              kt.gf8_mul(ik, r2k, a, b11);
        }
        e16_mul_gamma_soa(kt, in_r, out_w, b11);
        for (uint32_t k = 0u; k < 16u; ++k) {
            kt.xor_acc(out_w[k], rhs1 + static_cast<size_t>(k) * b11, b11);
        }
        kt.gf8_mul_add_batch(mat_inv_1_ag2, 16u, 16u, out_r, in_w, b11, false);
        for (uint32_t k = 0u; k < 16u; ++k) {
            const uint8_t* ik = in_w[k];
            for (uint32_t i = 0u; i < 11u; ++i) {
                memcpy(cell(k, pg, others[i]), ik + static_cast<size_t>(i) * n_st, n_st);
            }
        }

        // Y[u][pg] = rhs2[i] ^ gamma * Y[pg][u] (soa_in already holds Y[pg][u]!)
        e16_mul_gamma_soa(kt, in_r, out_w, b11);
        for (uint32_t k = 0u; k < 16u; ++k) {
            const uint8_t* r2k = rhs2 + static_cast<size_t>(k) * b11;
            const uint8_t* ok  = out_w[k];
            for (uint32_t i = 0u; i < 11u; ++i) {
                kt.xor_diff(r2k + static_cast<size_t>(i) * n_st,
                            ok  + static_cast<size_t>(i) * n_st,
                            cell(k, others[i], pg), n_st);
            }
        }
    }

    // Step 5a (gamma-commuted!): ONE 22-cell gamma mul + 16 wide 11x2 matmuls of length 11*n_st (1,408 B)
    // replacing 11 gamma muls + 1,936 lin2 calls!
    {
        const size_t b11 = 11u * n_st;
        const size_t b22 = 22u * n_st;
        for (uint32_t k = 0u; k < 16u; ++k) {
            uint8_t* ik = soa_in + static_cast<size_t>(k) * b22;
            in_r[k]  = ik;
            out_w[k] = soa_out + static_cast<size_t>(k) * b22;
            for (uint32_t iv = 0u; iv < 11u; ++iv) {
                const uint32_t v = others[iv];
                memcpy(ik + static_cast<size_t>(iv) * n_st,       cell(k, v, pg), n_st);
                memcpy(ik + b11 + static_cast<size_t>(iv) * n_st, cell(k, v, ph), n_st);
            }
        }
        e16_mul_gamma_soa(kt, in_r, out_w, b22);
        uint8_t* tmp11[11];
        for (uint32_t iu = 0u; iu < 11u; ++iu) {
            tmp11[iu] = rec_tmp + static_cast<size_t>(iu) * b11;
        }
        for (uint32_t k = 0u; k < 16u; ++k) {
            const uint8_t* ok = out_w[k];
            const uint8_t* src2[2] = {ok, ok + b11};
            kt.gf8_mul_add_batch(M_cd, 11u, 2u, src2, tmp11, b11, false);
            for (uint32_t iu = 0u; iu < 11u; ++iu) {
                const uint32_t u = others[iu];
                const uint8_t* row_src = tmp11[iu];
                for (uint32_t iv = 0u; iv < 11u; ++iv) {
                    kt.xor_acc(cell(k, u, others[iv]), row_src + static_cast<size_t>(iv) * n_st, n_st);
                }
            }
        }
    }

    //   5b. Diagonal (11 cells): Y[u][u] = (1 + gamma)^-1 * R[u][u] = z^-1 * R[u][u] (1 GF8 mul!)
    {
        const size_t b11 = 11u * n_st;
        for (uint32_t k = 0u; k < 16u; ++k) {
            uint8_t* ik = soa_in + static_cast<size_t>(k) * b11;
            in_r[k]  = ik;
            out_w[k] = soa_out + static_cast<size_t>(k) * b11;
            for (uint32_t i = 0u; i < 11u; ++i) {
                memcpy(ik + static_cast<size_t>(i) * n_st, cell(k, others[i], others[i]), n_st);
            }
        }
        e16_mul_z_inv_soa(kt, in_r, out_w, c_inv, b11);
        for (uint32_t k = 0u; k < 16u; ++k) {
            const uint8_t* ok = out_w[k];
            for (uint32_t i = 0u; i < 11u; ++i) {
                memcpy(cell(k, others[i], others[i]), ok + static_cast<size_t>(i) * n_st, n_st);
            }
        }
    }

    //   5c. Off-diagonal 55 pairs (iu < iv):
    //       Y[u][v] = z^-2 * (R[u][v] ^ gamma * R[v][u])   (2 GF8 muls!)
    //       Y[v][u] = R[v][u] ^ gamma * Y[u][v]            (1 GF8 mul!)
    {
        uint8_t pair_u[55];
        uint8_t pair_v[55];
        uint32_t pcnt = 0u;
        for (uint32_t iu = 0u; iu < 11u; ++iu) {
            for (uint32_t iv = iu + 1u; iv < 11u; ++iv) {
                pair_u[pcnt] = static_cast<uint8_t>(others[iu]);
                pair_v[pcnt] = static_cast<uint8_t>(others[iv]);
                ++pcnt;
            }
        }
        // Process in chunks <= 32 pairs (<= 32 * n_st fits inside 39 * soa_stride!).
        for (uint32_t p0 = 0u; p0 < pcnt; p0 += 32u) {
            const uint32_t cur = (pcnt - p0 < 32u) ? (pcnt - p0) : 32u;
            const size_t blen = static_cast<size_t>(cur) * n_st;
            for (uint32_t k = 0u; k < 16u; ++k) {
                uint8_t* ik = soa_in + static_cast<size_t>(k) * blen;
                in_w[k]  = ik;
                in_r[k]  = ik;
                out_w[k] = soa_out + static_cast<size_t>(k) * blen;
                out_r[k] = out_w[k];
                for (uint32_t i = 0u; i < cur; ++i) {
                    memcpy(ik + static_cast<size_t>(i) * n_st,
                           cell(k, pair_v[p0 + i], pair_u[p0 + i]), n_st);
                }
            }
            e16_mul_gamma_soa(kt, in_r, out_w, blen);
            for (uint32_t k = 0u; k < 16u; ++k) {
                uint8_t* ok = out_w[k];
                for (uint32_t i = 0u; i < cur; ++i) {
                    kt.xor_acc(ok + static_cast<size_t>(i) * n_st,
                               cell(k, pair_u[p0 + i], pair_v[p0 + i]), n_st);
                }
            }
            // soa_in = z^-2 * soa_out = Y[u][v]
            e16_mul_z2_inv_soa(kt, out_r, in_w, rec_tmp, c_inv, blen);
            for (uint32_t k = 0u; k < 16u; ++k) {
                const uint8_t* ik = in_w[k];
                for (uint32_t i = 0u; i < cur; ++i) {
                    memcpy(cell(k, pair_u[p0 + i], pair_v[p0 + i]),
                           ik + static_cast<size_t>(i) * n_st, n_st);
                }
            }
            // soa_out = gamma * Y[u][v]  =>  Y[v][u] = R[v][u] ^ soa_out
            e16_mul_gamma_soa(kt, in_r, out_w, blen);
            for (uint32_t k = 0u; k < 16u; ++k) {
                const uint8_t* ok = out_w[k];
                for (uint32_t i = 0u; i < cur; ++i) {
                    kt.xor_acc(cell(k, pair_v[p0 + i], pair_u[p0 + i]),
                               ok + static_cast<size_t>(i) * n_st, n_st);
                }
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

    // 64-stripe (1,024 B AoS / 64 B = 1xZMM SoA) layout strictly <= 396,288 B (+0 B ws!):
    //   Y0_soa[16 * 16 KiB] = 256 KiB
    //   shared_96k[96 KiB]: Step 1 = X_buf[64 KiB] + Y0_tmp[16 KiB] (80 KiB <= 96 KiB!);
    //                       Step 2+3 = z1_15, z1_0, z1_2, z2_15, z2_0, z2_2 (6 * 16 KiB = 96 KiB!)
    //   corr_soa[2 * 1 KiB] = 2 KiB, tmp_aos[1 KiB] => 355 KiB <= 387 KiB!
    static constexpr size_t kLaneMaxBytes = 256u * kT16EncStripes; // 16,384 B
    static constexpr size_t kTileMaxBytes = kT16EncStripes * kT16SymbolBytes; // 1,024 B
    uint8_t* ptr = static_cast<uint8_t*>(ws);
    uint8_t* Y0_soa    = ptr; ptr += align64(16u * kLaneMaxBytes);
    uint8_t* shared96  = ptr; ptr += align64(6u * kLaneMaxBytes);
    uint8_t* corr_soa1 = ptr; ptr += align64(16u * kT16EncStripes);
    uint8_t* corr_soa2 = ptr; ptr += align64(16u * kT16EncStripes);
    uint8_t* tmp_aos   = ptr;

    uint8_t* z1_15 = shared96 + 0u * kLaneMaxBytes;
    uint8_t* z1_0  = shared96 + 1u * kLaneMaxBytes;
    uint8_t* z1_2  = shared96 + 2u * kLaneMaxBytes;
    uint8_t* z2_15 = shared96 + 3u * kLaneMaxBytes;
    uint8_t* z2_0  = shared96 + 4u * kLaneMaxBytes;
    uint8_t* z2_2  = shared96 + 5u * kLaneMaxBytes;

    (void)corr_soa1;
    (void)corr_soa2;
    uint8_t* y0_buf  = shared96;                          // 16 KiB (reused before Step 2!)
    uint8_t* row_soa = tmp_aos;                           // 16 KiB (<= 33,792 B remaining in ws!)
    uint8_t* row_aos = tmp_aos + 16u * kTileMaxBytes;     // 16 KiB (total 32,768 B <= 33,792 B!)

    const uint8_t c_inv = gf8_inv(kE16Const);
    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    const uint8_t* data_in[kT16K];
    uint8_t* y0_ptrs[16];
    uint8_t* dx_ptrs[16];

    for (size_t st = 0u; st < num_stripes; st += kT16EncStripes) {
        const size_t n_st = (num_stripes - st < kT16EncStripes)
                                ? (num_stripes - st)
                                : kT16EncStripes;
        const size_t n_bytes  = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;
        const size_t lane_len = 256u * n_st;
        for (uint32_t g = 0u; g < kT16R; ++g) {
            y0_ptrs[g] = y0_buf + static_cast<size_t>(g) * n_bytes;
        }

        // Step 1 (Y1+Y6): Single-pass 145-mul Cauchy projection computing Y0[0..15] AND D_xor directly
        // into parity_shards[0..15][t] (eliminating 859 muls/plane AND the 2nd 64 MiB data read!).
        for (uint32_t t = 0u; t < kT16Alpha; ++t) {
            const size_t plane_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;
            for (uint32_t d = 0u; d < kT16K; ++d) {
                data_in[d] = data_shards[d] + plane_off;
            }
            for (uint32_t g = 0u; g < kT16Alpha; ++g) {
                dx_ptrs[g] = parity_shards[g] + plane_off;
            }
            t16_run_cauchy145(kt, data_in, y0_ptrs, dx_ptrs, true, n_bytes);

            for (uint32_t g = 0u; g < kT16Alpha; ++g) {
                uint8_t* y0_dst[16];
                const size_t cell_off = static_cast<size_t>(g * 16u + t) * n_st;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    y0_dst[k] = Y0_soa + static_cast<size_t>(k) * lane_len + cell_off;
                }
                kt.aos16_to_soa16(y0_ptrs[g], y0_dst, n_st);
            }
        }

        // Step 2: Exact 2-mul z^-1 and z^-2 over ALL 256 cells in ONE shot (`lane_len` bytes)!
        const uint8_t* Y0[16];
        for (uint32_t k = 0u; k < 16u; ++k) {
            Y0[k] = Y0_soa + static_cast<size_t>(k) * lane_len;
        }
        kt.gf8_mul(z1_15, Y0[0], c_inv, lane_len);
        kt.xor_diff(Y0[1], z1_15, z1_0, lane_len);
        kt.xor_diff(Y0[3], z1_15, z1_2, lane_len);

        const uint8_t* Z1[16];
        Z1[0] = z1_0;
        Z1[1] = Y0[2];
        Z1[2] = z1_2;
        for (uint32_t k = 3u; k < 15u; ++k) {
            Z1[k] = Y0[k + 1u];
        }
        Z1[15] = z1_15;

        kt.gf8_mul(z2_15, Z1[0], c_inv, lane_len);
        kt.xor_diff(Z1[1], z2_15, z2_0, lane_len);
        kt.xor_diff(Z1[3], z2_15, z2_2, lane_len);

        const uint8_t* Z2[16];
        Z2[0] = z2_0;
        Z2[1] = Z1[2];
        Z2[2] = z2_2;
        for (uint32_t k = 3u; k < 15u; ++k) {
            Z2[k] = Z1[k + 1u];
        }
        Z2[15] = z2_15;

        // Step 3: Row-batched SIMD off-diagonal butterfly + 16x-batched soa16_to_aos16 (16 calls vs 256!).
        const size_t row_st = 16u * n_st;
        const uint8_t* row_soa_r[16];
        for (uint32_t k = 0u; k < 16u; ++k) {
            row_soa_r[k] = row_soa + static_cast<size_t>(k) * row_st;
        }
        for (uint32_t p = 0u; p < kT16R; ++p) {
            const size_t p_row_off = static_cast<size_t>(p) * row_st;
            for (uint32_t k = 0u; k < 16u; ++k) {
                uint8_t* dst_k = row_soa + static_cast<size_t>(k) * row_st;
                memcpy(dst_k, Z2[k] + p_row_off, row_st);
                memcpy(dst_k + static_cast<size_t>(p) * n_st,
                       Z1[k] + p_row_off + static_cast<size_t>(p) * n_st, n_st);
                for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                    if (t == p) {
                        continue;
                    }
                    const size_t tp_off = static_cast<size_t>(t * 16u + p) * n_st;
                    const uint8_t* x3[2] = {Z1[k] + tp_off, Z2[k] + tp_off};
                    kt.xor_multi_region(dst_k + static_cast<size_t>(t) * n_st, x3, 2u, n_st, true);
                }
            }
            kt.soa16_to_aos16(row_soa_r, row_aos, row_st);
            if (n_bytes == subpacket_bytes) {
                kt.xor_acc(parity_shards[p] + byte_off, row_aos, 16u * n_bytes);
            } else {
                for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                    kt.xor_acc(parity_shards[p] + static_cast<size_t>(t) * subpacket_bytes + byte_off,
                               row_aos + static_cast<size_t>(t) * n_bytes, n_bytes);
                }
            }
        }
    }
    return LYNX_SUCCESS;
}

// ============================================================================
// 2. Vectorized 1x-Read 16x64 Full Parity-Check Verification (+0 B extra ws)
// ============================================================================

// Compact stack verify fallback kept noinline (< 14 KiB stack) so t16_verify_simd stays tiny.
namespace {
LYNX_NOINLINE LynxResult t16_verify_compact_stack(const lynx_internal::KernelTable& kt,
                                                  const uint8_t*                    V_data,
                                                  const uint8_t* const*             shards,
                                                  size_t                            subpacket_bytes,
                                                  size_t                            num_stripes) noexcept {
    static constexpr size_t kStkTileBytes = kT16VerStackStripes * kT16SymbolBytes; // 1,024 B
    static constexpr size_t kStkLaneBytes = 4u * kT16VerStackStripes;              // 256 B
    alignas(64) uint8_t acc4[4u * kStkTileBytes];
    alignas(64) uint8_t tmp_aos[kStkTileBytes];
    alignas(64) uint8_t soa_in[16u * kStkLaneBytes];
    alignas(64) uint8_t soa_out[16u * kStkLaneBytes];
    const uint8_t* data_in[kT16K];

    uint8_t* acc4_ptrs[4] = {
        acc4 + 0u * kStkTileBytes,
        acc4 + 1u * kStkTileBytes,
        acc4 + 2u * kStkTileBytes,
        acc4 + 3u * kStkTileBytes
    };

    for (size_t st = 0u; st < num_stripes; st += kT16VerStackStripes) {
        const size_t n_st = (num_stripes - st < kT16VerStackStripes)
                                ? (num_stripes - st)
                                : kT16VerStackStripes;
        const size_t n_bytes  = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;
        const size_t batch_l  = 4u * n_st;

        const uint8_t* soa_in_r[16];
        uint8_t* soa_out_w[16];
        for (uint32_t k = 0u; k < 16u; ++k) {
            soa_in_r[k]  = soa_in  + static_cast<size_t>(k) * batch_l;
            soa_out_w[k] = soa_out + static_cast<size_t>(k) * batch_l;
        }

        for (uint32_t t = 0u; t < kT16Alpha; ++t) {
            const size_t t_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;
            for (uint32_t d = 0u; d < kT16K; ++d) {
                data_in[d] = shards[d] + t_off;
            }
            for (uint32_t r0 = 0u; r0 < kT16R; r0 += 4u) {
                kt.gf8_mul_add_batch(V_data + static_cast<size_t>(r0) * kT16K,
                                     4u, kT16K, data_in, acc4_ptrs, n_bytes, false);
                for (uint32_t ri = 0u; ri < 4u; ++ri) {
                    const uint32_t p = r0 + ri;
                    kt.xor_acc(acc4_ptrs[ri], shards[kT16K + p] + t_off, n_bytes);
                    const size_t p_off = static_cast<size_t>(p) * subpacket_bytes + byte_off;
                    const uint8_t* g5[5] = {
                        shards[kT16K + t] + p_off,
                        shards[t]         + p_off,
                        shards[t + 16u]   + p_off,
                        shards[t + 32u]   + p_off,
                        shards[t + 48u]   + p_off
                    };
                    kt.xor_multi_region(tmp_aos, g5, 5u, n_bytes, false);
                    uint8_t* dst_lanes[16];
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        dst_lanes[k] = soa_in + static_cast<size_t>(k) * batch_l + static_cast<size_t>(ri) * n_st;
                    }
                    kt.aos16_to_soa16(tmp_aos, dst_lanes, n_st);
                }

                e16_mul_gamma_soa(kt, soa_in_r, soa_out_w, batch_l);

                for (uint32_t ri = 0u; ri < 4u; ++ri) {
                    const uint8_t* src_lanes[16];
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        src_lanes[k] = soa_out_w[k] + static_cast<size_t>(ri) * n_st;
                    }
                    kt.soa16_to_aos16(src_lanes, tmp_aos, n_st);
                    if (memcmp(acc4_ptrs[ri], tmp_aos, n_bytes) != 0) {
                        return LYNX_INTEGRITY_FAILURE;
                    }
                }
            }
        }
    }
    return LYNX_SUCCESS;
}

} // namespace

LynxResult t16_verify_simd(const FlatT16Plan&                plan,
                           const lynx_internal::KernelTable& kt,
                           const uint8_t* const*             shards,
                           size_t                            subpacket_bytes,
                           void*                             ws,
                           size_t                            ws_bytes) noexcept {
    const LynxResult sz_r = check_t16_subpacket_bytes(subpacket_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    // Parity columns 0..15 of plan.V are I_16: use V_data (16 x 64, 20% fewer muls!) +
    // parity XOR, and compute Y[g][t] in the EXACT same pass (1x DRAM read, 0 cross-plane thrash!).
    uint8_t V_data[16u * 64u];
    for (uint32_t p = 0u; p < kT16R; ++p) {
        for (uint32_t d = 0u; d < kT16K; ++d) {
            V_data[p * kT16K + d] = plan.V[p][kT16R + d];
        }
    }

    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    const uint8_t* data_in[kT16K];

    // Fast 1x-read T4 dyadic-circulant / V_y0 L2-resident path:
    //   - 128-stripe (2 KiB AoS, 1,122 KiB = 1,148,928 B <= 1,352,192 B decode ws!) halves call counts!
    //   -  64-stripe (1 KiB AoS,   593 KiB) fallback when caller provides smaller ws!
    const size_t fast_need_128 = align64(256u * 2048u) + align64(16u * 256u * 128u) +
                                 align64(64u * 1024u)  + align64(16u * 2048u) + align64(2048u);
    const size_t fast_need_64  = align64(256u * 1024u) + align64(16u * 256u * 64u) +
                                 align64(64u * 1024u)  + align64(16u * 1024u) + align64(1024u);
    if (ws != nullptr && ws_bytes >= fast_need_64) {
        const size_t ver_stripes = (ws_bytes >= fast_need_128 && num_stripes > 64u)
                                       ? size_t{128u}
                                       : size_t{64u};
        const size_t tile_bytes = ver_stripes * kT16SymbolBytes;
        const size_t cell_lane  = 256u * ver_stripes;
        static constexpr size_t x_need = 64u * 1024u;
        uint8_t* ptr = static_cast<uint8_t*>(ws);
        uint8_t* S_buf   = ptr; ptr += align64(256u * tile_bytes);
        uint8_t* Y_soa   = ptr; ptr += align64(16u * cell_lane);
        uint8_t* x_buf   = ptr; ptr += align64(x_need); // >= 64 KiB (reused as G_soa <= 32 KiB in Pass 2!)
        uint8_t* y0_buf  = ptr; ptr += align64(16u * tile_bytes);
        uint8_t* tmp_aos = ptr;
        uint8_t* G_soa   = x_buf;

        uint8_t* y0_ptrs[16];
        uint8_t* dx_ptrs[16];

        for (size_t st = 0u; st < num_stripes; st += ver_stripes) {
            const size_t n_st = (num_stripes - st < ver_stripes)
                                    ? (num_stripes - st)
                                    : ver_stripes;
            const size_t n_bytes  = n_st * kT16SymbolBytes;
            const size_t byte_off = st * kT16SymbolBytes;
            const size_t grp_len  = 16u * n_st;
            const size_t grp_blk  = 16u * grp_len;
            for (uint32_t g = 0u; g < kT16R; ++g) {
                y0_ptrs[g] = y0_buf + static_cast<size_t>(g) * n_bytes;
                dx_ptrs[g] = x_buf  + static_cast<size_t>(g) * n_bytes; // <= 32 KiB << 64 KiB x_buf!
            }

            // Pass 1 (Y1): Single-pass 145-mul Y0 + D_xor -> Y[g][t] = par_g ^ D_xor[g] -> S[t][g]!
            for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                const size_t t_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;
                for (uint32_t d = 0u; d < kT16K; ++d) {
                    data_in[d] = shards[d] + t_off;
                }
                t16_run_cauchy145(kt, data_in, y0_ptrs, dx_ptrs, true, n_bytes);

                for (uint32_t g = 0u; g < kT16Alpha; ++g) {
                    const uint8_t* par_g = shards[kT16K + g] + t_off;
                    kt.xor_diff(par_g, dx_ptrs[g], tmp_aos, n_bytes);
                    kt.xor_diff(tmp_aos, y0_ptrs[g],
                                S_buf + static_cast<size_t>(t * 16u + g) * tile_bytes, n_bytes);
                    uint8_t* dst_l[16];
                    uint8_t* g_base = Y_soa + static_cast<size_t>(g) * grp_blk + static_cast<size_t>(t) * n_st;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        dst_l[k] = g_base + static_cast<size_t>(k) * grp_len;
                    }
                    kt.aos16_to_soa16(tmp_aos, dst_l, n_st);
                }
            }

            // Pass 2: Check S_buf[t][p] == gamma * Y[t][p] (contiguous per group t in L1d!).
            uint8_t* g_out_w[16];
            for (uint32_t k = 0u; k < 16u; ++k) {
                g_out_w[k] = G_soa + static_cast<size_t>(k) * grp_len;
            }
            for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                const uint8_t* y_in_r[16];
                const uint8_t* t_base = Y_soa + static_cast<size_t>(t) * grp_blk;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    y_in_r[k] = t_base + static_cast<size_t>(k) * grp_len;
                }
                e16_mul_gamma_soa(kt, y_in_r, g_out_w, grp_len);
                for (uint32_t p = 0u; p < kT16R; ++p) {
                    const uint8_t* src_l[16];
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        src_l[k] = g_out_w[k] + static_cast<size_t>(p) * n_st;
                    }
                    kt.soa16_to_aos16(src_l, tmp_aos, n_st);
                    if (memcmp(S_buf + static_cast<size_t>(t * 16u + p) * tile_bytes,
                               tmp_aos, n_bytes) != 0) {
                        return LYNX_INTEGRITY_FAILURE;
                    }
                }
            }
        }
        return LYNX_SUCCESS;
    }

    return t16_verify_compact_stack(kt, V_data, shards, subpacket_bytes, num_stripes);
}

// ============================================================================
// 3. 256-Stripe Single-Node Repair (1-Mul Telescoping gamma^-1, 8.6875S)
// ============================================================================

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

    const uint32_t f_alg = t16_ext_to_alg(target_ext);
    const uint32_t g = f_alg % kT16Alpha;
    const uint32_t planes_read = 4u * kT16Alpha + 75u;

    // 256-stripe (4 KiB AoS / 256 B = 4xZMM SoA) layout: ~340 KiB << 1,323 KiB!
    static constexpr size_t kTileBytes = kT16RepStripes * kT16SymbolBytes; // 4,096 B
    static constexpr size_t kBatchMax  = 16u * kT16RepStripes;             // 4,096 B
    uint8_t* ptr = static_cast<uint8_t*>(ws);
    uint8_t* rhs_buf  = ptr; ptr += align64(16u * kTileBytes);
    uint8_t* x_fg_buf = ptr; ptr += align64(kTileBytes);
    uint8_t* tmp_aos  = ptr; ptr += align64(kTileBytes);
    uint8_t* soa_in   = ptr; ptr += align64(16u * kBatchMax);
    uint8_t* soa_out  = ptr; ptr += align64(16u * kBatchMax);
    uint8_t* sum_tmp  = ptr; ptr += align64(kBatchMax);
    uint8_t* zero_buf = ptr; ptr += align64(kTileBytes);
    uint8_t* x_t4_buf = ptr; // 64 KiB (sub-tiled at 1,024 B inside t16_apply_t4_n_ex!)
    memset(zero_buf, 0, kTileBytes);

    uint8_t mat_diag_inv[256];
    build_e16_mul_matrix(plan.single_diag_inv[f_alg], mat_diag_inv);

    uint32_t peer_exts[4];
    uint32_t peer_cnt = 0u;
    for (uint32_t c = 0u; c < kT16N; ++c) {
        if (c == f_alg) {
            continue;
        }
        if ((c % kT16Alpha) == g) {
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
        const size_t b16_len  = 16u * n_st;
        const size_t b15_len  = 15u * n_st;

        // 1. Adaptive V_data (1-call 16x63 on GFNI; 360-mul T4 on non-GFNI) + 0-mul parity XOR on plane g!
        uint8_t skip_d[64];
        memset(skip_d, 0, sizeof(skip_d));
        for (uint32_t d = 0u; d < kT16K; ++d) {
            const uint32_t alg = kT16R + d;
            if (alg == f_alg) {
                skip_d[d] = 1u;
                data_g[d] = zero_buf;
            } else {
                data_g[d] = helper_planes[d][g] + byte_off;
            }
        }
        t16_apply_vdata_adapt(plan, kt, data_g, skip_d, rhs_buf, kTileBytes, x_t4_buf, n_bytes);
        for (uint32_t p = 0u; p < kT16R; ++p) {
            if (p != f_alg) {
                kt.xor_acc(rhs_ptrs[p], helper_planes[kT16K + p][g] + byte_off, n_bytes);
            }
        }

        // 2. Batch all 16 same-group peer sums -> ONE e16_mul_gamma_soa(16 * n_st)!
        for (uint32_t p = 0u; p < kT16Alpha; ++p) {
            const uint8_t* p4[4] = {
                helper_planes[peer_exts[0]][p] + byte_off,
                helper_planes[peer_exts[1]][p] + byte_off,
                helper_planes[peer_exts[2]][p] + byte_off,
                helper_planes[peer_exts[3]][p] + byte_off
            };
            kt.xor_multi_region(tmp_aos, p4, 4u, n_bytes, false);
            uint8_t* dst_l[16];
            for (uint32_t k = 0u; k < 16u; ++k) {
                dst_l[k] = soa_in + static_cast<size_t>(k) * b16_len + static_cast<size_t>(p) * n_st;
            }
            kt.aos16_to_soa16(tmp_aos, dst_l, n_st);
        }
        {
            const uint8_t* in_l[16];
            uint8_t* out_l[16];
            for (uint32_t k = 0u; k < 16u; ++k) {
                in_l[k]  = soa_in  + static_cast<size_t>(k) * b16_len;
                out_l[k] = soa_out + static_cast<size_t>(k) * b16_len;
            }
            e16_mul_gamma_soa(kt, in_l, out_l, b16_len);
            for (uint32_t p = 0u; p < kT16Alpha; ++p) {
                const uint8_t* src_l[16];
                for (uint32_t k = 0u; k < 16u; ++k) {
                    src_l[k] = out_l[k] + static_cast<size_t>(p) * n_st;
                }
                kt.soa16_to_aos16(src_l, tmp_aos, n_st);
                kt.xor_acc(rhs_ptrs[p], tmp_aos, n_bytes);
            }
        }

        // 3. Plane g: x_fg = rhs[g] * diag_inv (256 B = 4xZMM!)
        e16_mul_const_aos(kt, mat_diag_inv, rhs_ptrs[g], x_fg_buf,
                          n_st, soa_in, soa_out, kT16RepStripes);
        memcpy(target_out + static_cast<size_t>(g) * subpacket_bytes + byte_off, x_fg_buf, n_bytes);

        // 4. Planes p != g: fold V[p][f_alg]*x_fg and run ONE 1-mul telescoping gamma^-1
        //    across all 15 planes at once (15 * 256 = 3,840 B)!
        uint32_t idx = 0u;
        for (uint32_t p = 0u; p < kT16Alpha; ++p) {
            if (p == g) {
                continue;
            }
            const uint8_t vf = plan.V[p][f_alg];
            if (vf != 0u) {
                kt.gf8_muladd(rhs_ptrs[p], x_fg_buf, vf, n_bytes);
            }
            uint8_t* dst_l[16];
            for (uint32_t k = 0u; k < 16u; ++k) {
                dst_l[k] = soa_in + static_cast<size_t>(k) * b15_len + static_cast<size_t>(idx) * n_st;
            }
            kt.aos16_to_soa16(rhs_ptrs[p], dst_l, n_st);
            ++idx;
        }
        {
            const uint8_t* in_l[16];
            uint8_t* out_l[16];
            for (uint32_t k = 0u; k < 16u; ++k) {
                in_l[k]  = soa_in  + static_cast<size_t>(k) * b15_len;
                out_l[k] = soa_out + static_cast<size_t>(k) * b15_len;
            }
            e16_mul_gamma_inv_soa(kt, in_l, out_l, sum_tmp, b15_len);
            idx = 0u;
            for (uint32_t p = 0u; p < kT16Alpha; ++p) {
                if (p == g) {
                    continue;
                }
                const uint8_t* src_l[16];
                for (uint32_t k = 0u; k < 16u; ++k) {
                    src_l[k] = out_l[k] + static_cast<size_t>(idx) * n_st;
                }
                kt.soa16_to_aos16(src_l,
                                  target_out + static_cast<size_t>(p) * subpacket_bytes + byte_off,
                                  n_st);
                ++idx;
            }
        }
    }

    if (out_planes_read != nullptr) {
        *out_planes_read = planes_read;
    }
    return LYNX_SUCCESS;
}

// ============================================================================
// 4. 256-Stripe Cross-Group 2-Node Repair (1-Mul gamma^-1 + 64x64 Core, 16.75S)
// ============================================================================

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

    const uint32_t f1 = t16_ext_to_alg(target1_ext);
    const uint32_t f2 = t16_ext_to_alg(target2_ext);
    const uint32_t g1 = f1 % kT16Alpha;
    const uint32_t g2 = f2 % kT16Alpha;
    if (g1 == g2) {
        return LYNX_INVALID_ARGUMENT;
    }

    const uint32_t planes_read = 8u * kT16Alpha + 70u * 2u;

    E16 mat4[4][4];
    E16 inv4[4][4];
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t c = 0u; c < 4u; ++c) {
            mat4[r][c] = e16_zero();
        }
    }
    mat4[0][0] = e16_add(e16_from_scalar(plan.V[g1][f1]), plan.gamma);
    mat4[0][1] = e16_from_scalar(plan.V[g1][f2]);
    mat4[1][0] = e16_from_scalar(plan.V[g2][f1]);
    mat4[1][1] = e16_from_scalar(plan.V[g2][f2]);
    mat4[1][2] = plan.gamma;
    mat4[2][1] = plan.gamma;
    mat4[2][2] = e16_from_scalar(plan.V[g1][f1]);
    mat4[2][3] = e16_from_scalar(plan.V[g1][f2]);
    mat4[3][2] = e16_from_scalar(plan.V[g2][f1]);
    mat4[3][3] = e16_add(e16_from_scalar(plan.V[g2][f2]), plan.gamma);
    if (!e16_mat4_inv_simd(mat4, inv4)) {
        return LYNX_INTERNAL_ERROR;
    }

    // 256-stripe (4 KiB AoS / 256 B = 4xZMM SoA) layout: ~552 KiB << 1,323 KiB!
    static constexpr size_t kTileBytes = kT16RepStripes * kT16SymbolBytes; // 4,096 B
    static constexpr size_t kBatchMax  = 32u * kT16RepStripes;             // 8,192 B
    uint8_t* ptr = static_cast<uint8_t*>(ws);
    uint8_t* inv4_64  = ptr; ptr += align64(64u * 64u);
    uint8_t* rhs1_buf = ptr; ptr += align64(16u * kTileBytes);
    uint8_t* rhs2_buf = ptr; ptr += align64(16u * kTileBytes);
    uint8_t* u_buf    = ptr; ptr += align64(4u * kTileBytes);
    uint8_t* tmp_aos  = ptr; ptr += align64(kTileBytes);
    uint8_t* soa_in   = ptr; ptr += align64(16u * kBatchMax);
    uint8_t* soa_out  = ptr; ptr += align64(16u * kBatchMax);
    uint8_t* sum_tmp  = ptr; ptr += align64(kBatchMax);
    uint8_t* zero_buf = ptr; ptr += align64(kTileBytes);
    uint8_t* x_t4_buf = ptr; // 64 KiB (sub-tiled at 1,024 B inside t16_apply_t4_n_ex!)
    memset(zero_buf, 0, kTileBytes);

    // Pack 4x4 E_16 inverse into a single 64x64 GF(2^8) block matrix (only 4 KiB in ws!).
    uint8_t blk16[256];
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t c = 0u; c < 4u; ++c) {
            build_e16_mul_matrix(inv4[r][c], blk16);
            for (uint32_t br = 0u; br < 16u; ++br) {
                memcpy(inv4_64 + static_cast<size_t>((r * 16u + br) * 64u + c * 16u),
                       blk16 + static_cast<size_t>(br) * 16u, 16u);
            }
        }
    }

    uint32_t peers1[4], peers2[4];
    uint32_t p1_cnt = 0u, p2_cnt = 0u;
    for (uint32_t c = 0u; c < kT16N; ++c) {
        if (c == f1 || c == f2) {
            continue;
        }
        const uint32_t ext = t16_alg_to_ext(c);
        const uint32_t cg = c % kT16Alpha;
        if (cg == g1) {
            peers1[p1_cnt++] = ext;
        } else if (cg == g2) {
            peers2[p2_cnt++] = ext;
        }
    }

    uint8_t* rhs1_p[16];
    uint8_t* rhs2_p[16];
    for (uint32_t p = 0u; p < 16u; ++p) {
        rhs1_p[p] = rhs1_buf + static_cast<size_t>(p) * kTileBytes;
        rhs2_p[p] = rhs2_buf + static_cast<size_t>(p) * kTileBytes;
    }
    const uint8_t* data_g1[kT16K];
    const uint8_t* data_g2[kT16K];
    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;

    for (size_t st = 0u; st < num_stripes; st += kT16RepStripes) {
        const size_t n_st = (num_stripes - st < kT16RepStripes)
                                ? (num_stripes - st)
                                : kT16RepStripes;
        const size_t n_bytes  = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;
        const size_t b32_len  = 32u * n_st;
        const size_t b28_len  = 28u * n_st;

        // Adaptive V_data (1-call 16x62 on GFNI; 360-mul T4 on non-GFNI) + 0-mul identity parity XOR!
        uint8_t skip_d[64];
        memset(skip_d, 0, sizeof(skip_d));
        for (uint32_t d = 0u; d < kT16K; ++d) {
            const uint32_t alg = kT16R + d;
            if (alg == f1 || alg == f2) {
                skip_d[d] = 1u;
                data_g1[d] = zero_buf;
                data_g2[d] = zero_buf;
            } else {
                data_g1[d] = helper_planes[d][g1] + byte_off;
                data_g2[d] = helper_planes[d][g2] + byte_off;
            }
        }
        t16_apply_vdata_adapt(plan, kt, data_g1, skip_d, rhs1_buf, kTileBytes, x_t4_buf, n_bytes);
        t16_apply_vdata_adapt(plan, kt, data_g2, skip_d, rhs2_buf, kTileBytes, x_t4_buf, n_bytes);
        for (uint32_t p = 0u; p < kT16R; ++p) {
            if (p != f1 && p != f2) {
                kt.xor_acc(rhs1_p[p], helper_planes[kT16K + p][g1] + byte_off, n_bytes);
                kt.xor_acc(rhs2_p[p], helper_planes[kT16K + p][g2] + byte_off, n_bytes);
            }
        }

        // Batch all 32 peer sums (16 for g1 + 16 for g2) into ONE e16_mul_gamma_soa!
        for (uint32_t p = 0u; p < kT16Alpha; ++p) {
            const uint8_t* s1[4] = {
                helper_planes[peers1[0]][p] + byte_off,
                helper_planes[peers1[1]][p] + byte_off,
                helper_planes[peers1[2]][p] + byte_off,
                helper_planes[peers1[3]][p] + byte_off
            };
            kt.xor_multi_region(tmp_aos, s1, 4u, n_bytes, false);
            uint8_t* dst1[16];
            for (uint32_t k = 0u; k < 16u; ++k) {
                dst1[k] = soa_in + static_cast<size_t>(k) * b32_len + static_cast<size_t>(p) * n_st;
            }
            kt.aos16_to_soa16(tmp_aos, dst1, n_st);

            const uint8_t* s2[4] = {
                helper_planes[peers2[0]][p] + byte_off,
                helper_planes[peers2[1]][p] + byte_off,
                helper_planes[peers2[2]][p] + byte_off,
                helper_planes[peers2[3]][p] + byte_off
            };
            kt.xor_multi_region(tmp_aos, s2, 4u, n_bytes, false);
            uint8_t* dst2[16];
            for (uint32_t k = 0u; k < 16u; ++k) {
                dst2[k] = soa_in + static_cast<size_t>(k) * b32_len + static_cast<size_t>(16u + p) * n_st;
            }
            kt.aos16_to_soa16(tmp_aos, dst2, n_st);
        }
        {
            const uint8_t* in_l[16];
            uint8_t* out_l[16];
            for (uint32_t k = 0u; k < 16u; ++k) {
                in_l[k]  = soa_in  + static_cast<size_t>(k) * b32_len;
                out_l[k] = soa_out + static_cast<size_t>(k) * b32_len;
            }
            e16_mul_gamma_soa(kt, in_l, out_l, b32_len);
            for (uint32_t p = 0u; p < kT16Alpha; ++p) {
                const uint8_t* src1[16];
                const uint8_t* src2[16];
                for (uint32_t k = 0u; k < 16u; ++k) {
                    src1[k] = out_l[k] + static_cast<size_t>(p) * n_st;
                    src2[k] = out_l[k] + static_cast<size_t>(16u + p) * n_st;
                }
                kt.soa16_to_aos16(src1, tmp_aos, n_st);
                kt.xor_acc(rhs1_p[p], tmp_aos, n_bytes);
                kt.soa16_to_aos16(src2, tmp_aos, n_st);
                kt.xor_acc(rhs2_p[p], tmp_aos, n_bytes);
            }
        }

        // Solve 4x4 E_16 core via ONE 64x64 GF8 matvec on `n_st` (= 256 B = 4xZMM)!
        const uint8_t* core_rhs[4] = {rhs1_p[g1], rhs1_p[g2], rhs2_p[g1], rhs2_p[g2]};
        const uint8_t* core_in[64];
        uint8_t* core_out[64];
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint8_t* dl[16];
            for (uint32_t k = 0u; k < 16u; ++k) {
                dl[k] = soa_in + static_cast<size_t>(c * 16u + k) * n_st;
                core_in[c * 16u + k]  = dl[k];
                core_out[c * 16u + k] = soa_out + static_cast<size_t>(c * 16u + k) * n_st;
            }
            kt.aos16_to_soa16(core_rhs[c], dl, n_st);
        }
        kt.gf8_mul_add_batch(inv4_64, 64u, 64u, core_in, core_out, n_st, false);

        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint8_t* sl[16];
            for (uint32_t k = 0u; k < 16u; ++k) {
                sl[k] = core_out[r * 16u + k];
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

        // Batch all 28 remaining planes (14 * 2) into ONE 1-mul telescoping gamma^-1!
        uint32_t idx = 0u;
        for (uint32_t p = 0u; p < kT16Alpha; ++p) {
            if (p == g1 || p == g2) {
                continue;
            }
            kt.gf8_muladd_2way(rhs1_p[p], u0, plan.V[p][f1], u1, plan.V[p][f2], n_bytes);
            kt.gf8_muladd_2way(rhs2_p[p], u2, plan.V[p][f1], u3, plan.V[p][f2], n_bytes);
            uint8_t* dst1[16];
            uint8_t* dst2[16];
            for (uint32_t k = 0u; k < 16u; ++k) {
                dst1[k] = soa_in + static_cast<size_t>(k) * b28_len + static_cast<size_t>(idx) * n_st;
                dst2[k] = soa_in + static_cast<size_t>(k) * b28_len + static_cast<size_t>(14u + idx) * n_st;
            }
            kt.aos16_to_soa16(rhs1_p[p], dst1, n_st);
            kt.aos16_to_soa16(rhs2_p[p], dst2, n_st);
            ++idx;
        }
        {
            const uint8_t* in_l[16];
            uint8_t* out_l[16];
            for (uint32_t k = 0u; k < 16u; ++k) {
                in_l[k]  = soa_in  + static_cast<size_t>(k) * b28_len;
                out_l[k] = soa_out + static_cast<size_t>(k) * b28_len;
            }
            e16_mul_gamma_inv_soa(kt, in_l, out_l, sum_tmp, b28_len);
            idx = 0u;
            for (uint32_t p = 0u; p < kT16Alpha; ++p) {
                if (p == g1 || p == g2) {
                    continue;
                }
                const uint8_t* src1[16];
                const uint8_t* src2[16];
                for (uint32_t k = 0u; k < 16u; ++k) {
                    src1[k] = out_l[k] + static_cast<size_t>(idx) * n_st;
                    src2[k] = out_l[k] + static_cast<size_t>(14u + idx) * n_st;
                }
                kt.soa16_to_aos16(src1,
                                  target1_out + static_cast<size_t>(p) * subpacket_bytes + byte_off,
                                  n_st);
                kt.soa16_to_aos16(src2,
                                  target2_out + static_cast<size_t>(p) * subpacket_bytes + byte_off,
                                  n_st);
                ++idx;
            }
        }
    }

    if (out_planes_read != nullptr) {
        *out_planes_read = planes_read;
    }
    return LYNX_SUCCESS;
}

// ============================================================================
// 5. 128-Stripe Same-Group 2-Node Repair (Kronecker + Zeta + Fused V_QE^-1)
// ============================================================================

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

    const uint32_t fa = t16_ext_to_alg(target1_ext);
    const uint32_t fb = t16_ext_to_alg(target2_ext);
    const uint32_t g = fa % kT16Alpha;
    if ((fb % kT16Alpha) != g) {
        return LYNX_INVALID_ARGUMENT;
    }

    uint32_t T_set[3];
    if (g > 2u) {
        T_set[0] = 0u; T_set[1] = 1u; T_set[2] = 2u;
    } else {
        T_set[0] = 13u; T_set[1] = 14u; T_set[2] = 15u;
    }
    uint8_t in_T[16];
    memset(in_T, 0, sizeof(in_T));
    in_T[T_set[0]] = 1u; in_T[T_set[1]] = 1u; in_T[T_set[2]] = 1u;

    uint32_t Q_list[13];
    int32_t q_pos[16];
    for (uint32_t i = 0u; i < 16u; ++i) {
        q_pos[i] = -1;
    }
    uint32_t q_cnt = 0u;
    for (uint32_t pl = 0u; pl < 16u; ++pl) {
        if (in_T[pl] == 0u) {
            q_pos[pl] = static_cast<int32_t>(q_cnt);
            Q_list[q_cnt++] = pl;
        }
    }
    uint32_t h_keep = 0u;
    for (uint32_t i = 0u; i < 13u; ++i) {
        if (Q_list[i] != g) {
            h_keep = Q_list[i];
            break;
        }
    }

    uint32_t E_Q[13];
    uint32_t eq_cnt = 0u;
    E_Q[eq_cnt++] = fa;
    E_Q[eq_cnt++] = fb;
    for (uint32_t i = 0u; i < 13u; ++i) {
        if (Q_list[i] != g && Q_list[i] != h_keep) {
            E_Q[eq_cnt++] = Q_list[i];
        }
    }
    sort_u32_simd(E_Q, 13u);

    int32_t eq_idx[kT16N];
    for (uint32_t c = 0u; c < kT16N; ++c) {
        eq_idx[c] = -1;
    }
    for (uint32_t pe = 0u; pe < 13u; ++pe) {
        eq_idx[E_Q[pe]] = static_cast<int32_t>(pe);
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
    const uint32_t W_sub[4] = {0u, j_bit, k_bit, j_bit ^ k_bit};

    uint8_t is_omit_T[kT16N];
    memset(is_omit_T, 0, sizeof(is_omit_T));
    is_omit_T[fa] = 1u;
    is_omit_T[fb] = 1u;
    for (uint32_t r_grp = 0u; r_grp < 16u; ++r_grp) {
        if (r_grp != g) {
            is_omit_T[r_grp] = 1u;
            is_omit_T[r_grp ^ j_bit] = 1u;
            is_omit_T[r_grp ^ k_bit] = 1u;
        }
    }

    const uint32_t planes_read = 13u * 67u + 3u * 33u;

    uint8_t V_QE[169];
    uint8_t V_QE_inv[169];
    uint8_t work13[169];
    for (uint32_t ri = 0u; ri < 13u; ++ri) {
        for (uint32_t ci = 0u; ci < 13u; ++ci) {
            V_QE[ri * 13u + ci] = plan.V[Q_list[ri]][E_Q[ci]];
        }
    }
    if (!gf8_mat_inv(V_QE, V_QE_inv, 13u, work13)) {
        return LYNX_INTERNAL_ERROR;
    }

    uint8_t B_Q[169];
    memset(B_Q, 0, sizeof(B_Q));
    for (uint32_t pe = 0u; pe < 13u; ++pe) {
        const uint32_t ge_pos = static_cast<uint32_t>(q_pos[E_Q[pe] % 16u]);
        for (uint32_t cq = 0u; cq < 13u; ++cq) {
            B_Q[ge_pos * 13u + cq] = static_cast<uint8_t>(
                B_Q[ge_pos * 13u + cq] ^ V_QE_inv[pe * 13u + cq]);
        }
    }

    // 128-stripe (2 KiB AoS / 128 B = 2xZMM SoA) in-place layout: 1,180,672 B (~1,153 KiB <= 1,320.5 KiB ws!)
    static constexpr size_t kTileBytes = kT16SameGrpStripes * kT16SymbolBytes; // 2,048 B
    static constexpr size_t kSoaS      = kT16SameGrpStripes;                   // 128 B
    uint8_t* ptr = static_cast<uint8_t*>(ws);
    uint8_t* Vinv_S    = ptr; ptr += align64(169u * kTileBytes);               // 338 KiB (in-place -> X_rec_EQ)
    uint8_t* UX_Q_on_T = ptr; ptr += align64(39u * kTileBytes);                // 78 KiB
    uint8_t* DQ_layers = ptr; ptr += align64(16u * 169u * kSoaS);              // 338 KiB (in-place -> Y_layers)
    uint8_t* rec_tmp   = ptr; ptr += align64(5u * 169u * kSoaS);               // 106 KiB
    uint8_t* soa_in    = ptr; ptr += align64(16u * 39u * kSoaS);               // 78 KiB
    uint8_t* soa_out   = ptr; ptr += align64(16u * 39u * kSoaS);               // 78 KiB
    uint8_t* tile_tmp  = ptr; ptr += align64(16u * kTileBytes);                // 32 KiB
    uint8_t* sum_tmp   = ptr; ptr += align64(39u * kSoaS);                     // 5 KiB
    uint8_t* s16_buf   = ptr; ptr += align64(16u * kTileBytes);                // 32 KiB (T4_N 16-row output!)
    uint8_t* zero_buf  = ptr; ptr += align64(kTileBytes);                      // 2 KiB
    uint8_t* x_t4_buf  = ptr;                                                  // 64 KiB (total ~1,153 KiB!)
    memset(zero_buf, 0, kTileBytes);

    // Precompute ONLY two 1x1 E_16 scalar inverses (0 169x169 GF8 inversion = 4.8M ops eliminated!)
    const uint32_t g_qpos = static_cast<uint32_t>(q_pos[g]);
    const uint32_t h_qpos = static_cast<uint32_t>(q_pos[h_keep]);
    const uint8_t bq_a = B_Q[g_qpos * 13u + g_qpos];
    const E16 g2_e16 = e16_mul(plan.gamma, plan.gamma);
    E16 inv_1_ag{};
    E16 inv_1_ag2{};
    if (!e16_inv(e16_add(e16_one(), e16_scale(bq_a, plan.gamma)), &inv_1_ag) ||
        !e16_inv(e16_add(e16_one(), e16_scale(bq_a, g2_e16)), &inv_1_ag2)) {
        return LYNX_INTERNAL_ERROR;
    }
    uint8_t mat_inv_1_ag[256];
    uint8_t mat_inv_1_ag2[256];
    build_e16_mul_matrix(inv_1_ag, mat_inv_1_ag);
    build_e16_mul_matrix(inv_1_ag2, mat_inv_1_ag2);
    const uint8_t c_inv = gf8_inv(kE16Const);

    uint32_t pe_diag_row[13];
    for (uint32_t pe = 0u; pe < 13u; ++pe) {
        const uint32_t c = E_Q[pe];
        pe_diag_row[pe] = (c == fa || c == fb) ? 0u : static_cast<uint32_t>(q_pos[c]);
    }

    uint8_t p_eval[kT16N];
    for (uint32_t x = 0u; x < kT16N; ++x) {
        uint8_t prod = 1u;
        for (uint32_t ti = 0u; ti < 3u; ++ti) {
            for (uint32_t wi = 0u; wi < 4u; ++wi) {
                prod = gf8_mul(prod, static_cast<uint8_t>(x ^ T_set[ti] ^ W_sub[wi]));
            }
        }
        p_eval[x] = prod;
    }
    const uint8_t pdiff = static_cast<uint8_t>(p_eval[fa] ^ p_eval[fb]);
    if (pdiff == 0u) {
        return LYNX_INTERNAL_ERROR;
    }
    const uint8_t inv_pdiff = gf8_inv(pdiff);

    // Precompute Step-1 known peer lists for each q_pl in Q_list[0..12]
    uint32_t q_peers[13][5];
    uint32_t q_peer_cnt[13];
    for (uint32_t ci = 0u; ci < 13u; ++ci) {
        const uint32_t q_pl = Q_list[ci];
        uint32_t pc = 0u;
        for (uint32_t m = 0u; m < 5u; ++m) {
            const uint32_t c = q_pl + 16u * m;
            if (eq_idx[c] < 0) {
                q_peers[ci][pc++] = t16_alg_to_ext(c);
            }
        }
        q_peer_cnt[ci] = pc;
    }

    // Precompute Step-6 active direct p_eval terms on T_set planes
    uint32_t t_dir_exts[kT16N];
    uint8_t  t_dir_coeffs[kT16N];
    uint32_t t_dir_cnt = 0u;
    for (uint32_t c = 0u; c < kT16N; ++c) {
        if (is_omit_T[c] == 0u && p_eval[c] != 0u) {
            t_dir_exts[t_dir_cnt] = t16_alg_to_ext(c);
            t_dir_coeffs[t_dir_cnt] = p_eval[c];
            ++t_dir_cnt;
        }
    }

    const uint32_t fa_pe = static_cast<uint32_t>(eq_idx[fa]);
    const uint32_t fb_pe = static_cast<uint32_t>(eq_idx[fb]);
    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    const uint8_t* data_q[kT16K];
    uint8_t* s16_ptrs[16];
    for (uint32_t p = 0u; p < 16u; ++p) {
        s16_ptrs[p]  = s16_buf  + static_cast<size_t>(p) * kTileBytes;
    }
    uint8_t* vs_out[13];

    for (size_t st = 0u; st < num_stripes; st += kT16SameGrpStripes) {
        const size_t n_st = (num_stripes - st < kT16SameGrpStripes)
                                ? (num_stripes - st)
                                : kT16SameGrpStripes;
        const size_t n_bytes  = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;
        const size_t b13_len  = 13u * n_st;
        const size_t b39_len  = 39u * n_st;

        // 1+2. Compute ALL 16 rows of V[:, kn] * X_kn[:, q_pl] ONCE via T4_N (360 muls vs 1,111!),
        //      caching the 3 T_set rows in UX_Q_on_T for Step 5, folding gamma*peer_sum into the
        //      13 Q_list rows, then applying ONE sparse 26-mul V_QE_inv (vs 2x 169-mul dense)!
        memset(DQ_layers, 0, 16u * 169u * kSoaS);

        uint8_t skip_d[64];
        memset(skip_d, 0, sizeof(skip_d));
        for (uint32_t d = 0u; d < kT16K; ++d) {
            if (eq_idx[kT16R + d] >= 0) {
                skip_d[d] = 1u;
            }
        }

        for (uint32_t ci = 0u; ci < 13u; ++ci) {
            const uint32_t q_pl = Q_list[ci];
            for (uint32_t d = 0u; d < kT16K; ++d) {
                data_q[d] = (skip_d[d] != 0u) ? zero_buf : (helper_planes[d][q_pl] + byte_off);
            }
            t16_apply_vdata_adapt(plan, kt, data_q, skip_d, s16_buf, kTileBytes, x_t4_buf, n_bytes);
            for (uint32_t p = 0u; p < 16u; ++p) {
                if (eq_idx[p] < 0) {
                    kt.xor_acc(s16_ptrs[p], helper_planes[kT16K + p][q_pl] + byte_off, n_bytes);
                }
            }
            for (uint32_t ti = 0u; ti < 3u; ++ti) {
                memcpy(UX_Q_on_T + static_cast<size_t>(ci * 3u + ti) * kTileBytes,
                       s16_ptrs[T_set[ti]], n_bytes);
            }

            // Batch all 13 peer-sums for column ci -> ONE e16_mul_gamma_soa(13 * n_st)!
            const uint32_t pc = q_peer_cnt[ci];
            for (uint32_t ri = 0u; ri < 13u; ++ri) {
                const uint32_t p_row = Q_list[ri];
                const uint8_t* psrcs[5];
                for (uint32_t pi = 0u; pi < pc; ++pi) {
                    psrcs[pi] = helper_planes[q_peers[ci][pi]][p_row] + byte_off;
                }
                kt.xor_multi_region(tile_tmp, psrcs, pc, n_bytes, false);
                uint8_t* dst_l[16];
                for (uint32_t k = 0u; k < 16u; ++k) {
                    dst_l[k] = soa_in + static_cast<size_t>(k) * b13_len + static_cast<size_t>(ri) * n_st;
                }
                kt.aos16_to_soa16(tile_tmp, dst_l, n_st);
            }
            {
                const uint8_t* in_l[16];
                uint8_t* out_l[16];
                for (uint32_t k = 0u; k < 16u; ++k) {
                    in_l[k]  = soa_in  + static_cast<size_t>(k) * b13_len;
                    out_l[k] = soa_out + static_cast<size_t>(k) * b13_len;
                }
                e16_mul_gamma_soa(kt, in_l, out_l, b13_len);
                const uint8_t* sq_ptrs[13];
                for (uint32_t ri = 0u; ri < 13u; ++ri) {
                    const uint8_t* src_l[16];
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        src_l[k] = out_l[k] + static_cast<size_t>(ri) * n_st;
                    }
                    kt.soa16_to_aos16(src_l, tile_tmp, n_st);
                    uint8_t* sq = s16_ptrs[Q_list[ri]];
                    kt.xor_acc(sq, tile_tmp, n_bytes);
                    sq_ptrs[ri] = sq;
                    vs_out[ri]  = Vinv_S + static_cast<size_t>(ri * 13u + ci) * kTileBytes;
                }
                apply_sparse_vqe_inv(kt, V_QE_inv, g_qpos, h_qpos, fa_pe, fb_pe,
                                     pe_diag_row, sq_ptrs, vs_out, n_bytes, false);
            }

            // Transpose Vinv_S[0..12][ci] directly into DQ_layers[k][ge_pos*13 + ci]!
            // 11 of 13 entries have unique ge_pos (0 XORs needed!); only fa & fb share g_qpos!
            {
                kt.xor_diff(vs_out[fa_pe], vs_out[fb_pe], tile_tmp, n_bytes);
                uint8_t* dst_g[16];
                const size_t g_cell = static_cast<size_t>(g_qpos * 13u + ci) * kSoaS;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    dst_g[k] = DQ_layers + static_cast<size_t>(k) * (169u * kSoaS) + g_cell;
                }
                kt.aos16_to_soa16(tile_tmp, dst_g, n_st);

                for (uint32_t pe = 0u; pe < 13u; ++pe) {
                    if (pe == fa_pe || pe == fb_pe) {
                        continue;
                    }
                    const uint32_t ge_pos = static_cast<uint32_t>(q_pos[E_Q[pe] % 16u]);
                    uint8_t* dst_u[16];
                    const size_t u_cell = static_cast<size_t>(ge_pos * 13u + ci) * kSoaS;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        dst_u[k] = DQ_layers + static_cast<size_t>(k) * (169u * kSoaS) + u_cell;
                    }
                    kt.aos16_to_soa16(vs_out[pe], dst_u, n_st);
                }
            }
        }

        // 3. Closed-form 0-inversion B_Q solver DIRECTLY in standard E_16 z-basis (0 Zeta4, 0 169x169 matmul!)
        solve_same_group_bq_closed_form(kt, g_qpos, h_qpos, B_Q,
                                        mat_inv_1_ag, mat_inv_1_ag2, c_inv,
                                        DQ_layers, soa_in, soa_out, rec_tmp,
                                        n_st, kSoaS);

        // 4. Reconstruct X_rec_EQ[pe][ci] IN-PLACE inside Vinv_S via sparse 26-mul V_QE_inv!
        for (uint32_t ci = 0u; ci < 13u; ++ci) {
            const uint32_t q_pl = Q_list[ci];
            const uint8_t* y_in_l[16];
            uint8_t* gy_out_l[16];
            for (uint32_t k = 0u; k < 16u; ++k) {
                y_in_l[k]   = DQ_layers + (static_cast<size_t>(k) * 169u + ci * 13u) * kSoaS;
                gy_out_l[k] = soa_out + static_cast<size_t>(k) * (13u * kSoaS);
            }
            e16_mul_gamma_soa(kt, y_in_l, gy_out_l, 13u * kSoaS);

            const uint8_t* gy_ptrs[13];
            uint8_t* x_out[13];
            for (uint32_t ri = 0u; ri < 13u; ++ri) {
                uint8_t* slot = tile_tmp + static_cast<size_t>(ri) * kTileBytes;
                const uint8_t* sl[16];
                for (uint32_t k = 0u; k < 16u; ++k) {
                    sl[k] = gy_out_l[k] + static_cast<size_t>(ri) * kSoaS;
                }
                kt.soa16_to_aos16(sl, slot, n_st);
                gy_ptrs[ri] = slot;
                x_out[ri] = Vinv_S + static_cast<size_t>(ri * 13u + ci) * kTileBytes;
            }
            apply_sparse_vqe_inv(kt, V_QE_inv, g_qpos, h_qpos, fa_pe, fb_pe,
                                 pe_diag_row, gy_ptrs, x_out, n_bytes, true);
            memcpy(target1_out + static_cast<size_t>(q_pl) * subpacket_bytes + byte_off,
                   x_out[fa_pe], n_bytes);
            memcpy(target2_out + static_cast<size_t>(q_pl) * subpacket_bytes + byte_off,
                   x_out[fb_pe], n_bytes);
        }

        // 5. UX_Q_on_T[qi][ti] = gamma_inv * (V[T_set[ti]] * X_all[:, qi]):
        //    UX_Q_on_T already holds V[T_set[ti]][kn] * X_kn[:, qi] from Step 1, and every c in E_Q \ {fa, fb}
        //    is a parity in Q_list (V[T_set[ti]][c] == 0!) -> ONLY fold 2 columns (fa, fb): 6 muls vs 240!
        for (uint32_t qi = 0u; qi < 13u; ++qi) {
            const uint8_t* x_fa = Vinv_S + static_cast<size_t>(fa_pe * 13u + qi) * kTileBytes;
            const uint8_t* x_fb = Vinv_S + static_cast<size_t>(fb_pe * 13u + qi) * kTileBytes;
            for (uint32_t ti = 0u; ti < 3u; ++ti) {
                uint8_t* t_slot = UX_Q_on_T + static_cast<size_t>(qi * 3u + ti) * kTileBytes;
                const uint8_t vfa = plan.V[T_set[ti]][fa];
                const uint8_t vfb = plan.V[T_set[ti]][fb];
                if (vfa != 0u && vfb != 0u) {
                    kt.gf8_muladd_2way(t_slot, x_fa, vfa, x_fb, vfb, n_bytes);
                } else if (vfa != 0u) {
                    kt.gf8_muladd(t_slot, x_fa, vfa, n_bytes);
                } else if (vfb != 0u) {
                    kt.gf8_muladd(t_slot, x_fb, vfb, n_bytes);
                }
                uint8_t* dl[16];
                const size_t slot_off = static_cast<size_t>(qi * 3u + ti) * n_st;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    dl[k] = soa_in + static_cast<size_t>(k) * b39_len + slot_off;
                }
                kt.aos16_to_soa16(t_slot, dl, n_st);
            }
        }
        {
            const uint8_t* in_l[16];
            uint8_t* out_l[16];
            for (uint32_t k = 0u; k < 16u; ++k) {
                in_l[k]  = soa_in  + static_cast<size_t>(k) * b39_len;
                out_l[k] = soa_out + static_cast<size_t>(k) * b39_len;
            }
            e16_mul_gamma_inv_soa(kt, in_l, out_l, sum_tmp, b39_len);
            for (uint32_t idx = 0u; idx < 39u; ++idx) {
                const uint8_t* sl[16];
                for (uint32_t k = 0u; k < 16u; ++k) {
                    sl[k] = out_l[k] + static_cast<size_t>(idx) * n_st;
                }
                kt.soa16_to_aos16(sl, UX_Q_on_T + static_cast<size_t>(idx) * kTileBytes, n_st);
            }
        }

        // 6. Recover the 3 T planes via annihilator polynomial p_eval (batched gamma + gf8_lincomb)!
        uint8_t* sum_ab    = tile_tmp + 13u * kTileBytes;
        uint8_t* rhs_p     = tile_tmp + 14u * kTileBytes;
        uint8_t* scratch_a = tile_tmp + 15u * kTileBytes;

        for (uint32_t ti = 0u; ti < 3u; ++ti) {
            const uint32_t t_pl = T_set[ti];
            const uint8_t* ab_srcs[4];
            uint32_t ab_cnt = 0u;
            ab_srcs[ab_cnt++] = UX_Q_on_T + static_cast<size_t>(g_qpos * 3u + ti) * kTileBytes;
            for (uint32_t m = 0u; m < 5u; ++m) {
                const uint32_t c = g + 16u * m;
                if (c != fa && c != fb) {
                    ab_srcs[ab_cnt++] = helper_planes[t16_alg_to_ext(c)][t_pl] + byte_off;
                }
            }
            kt.xor_multi_region(sum_ab, ab_srcs, ab_cnt, n_bytes, false);

            // Batch the 13 gamma*(group-sum on t_pl) into ONE e16_mul_gamma_soa!
            const uint8_t* g_ptrs[13];
            uint8_t g_coeffs[13];
            uint32_t g_cnt = 0u;
            for (uint32_t qi = 0u; qi < 13u; ++qi) {
                const uint32_t q_pl = Q_list[qi];
                const uint8_t* m5[5];
                for (uint32_t m = 0u; m < 5u; ++m) {
                    const uint32_t c = t_pl + 16u * m;
                    m5[m] = (eq_idx[c] >= 0)
                        ? (Vinv_S + static_cast<size_t>(static_cast<uint32_t>(eq_idx[c]) * 13u + qi) * kTileBytes)
                        : (helper_planes[t16_alg_to_ext(c)][q_pl] + byte_off);
                }
                kt.xor_multi_region(scratch_a, m5, 5u, n_bytes, false);
                uint8_t* dl[16];
                for (uint32_t k = 0u; k < 16u; ++k) {
                    dl[k] = soa_in + static_cast<size_t>(k) * b13_len + static_cast<size_t>(qi) * n_st;
                }
                kt.aos16_to_soa16(scratch_a, dl, n_st);
            }
            {
                const uint8_t* in_l[16];
                uint8_t* out_l[16];
                for (uint32_t k = 0u; k < 16u; ++k) {
                    in_l[k]  = soa_in  + static_cast<size_t>(k) * b13_len;
                    out_l[k] = soa_out + static_cast<size_t>(k) * b13_len;
                }
                e16_mul_gamma_soa(kt, in_l, out_l, b13_len);
                for (uint32_t qi = 0u; qi < 13u; ++qi) {
                    const uint8_t pv = p_eval[Q_list[qi]];
                    if (pv == 0u) {
                        continue;
                    }
                    uint8_t* slot = tile_tmp + static_cast<size_t>(qi) * kTileBytes;
                    const uint8_t* sl[16];
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        sl[k] = out_l[k] + static_cast<size_t>(qi) * n_st;
                    }
                    kt.soa16_to_aos16(sl, slot, n_st);
                    g_ptrs[g_cnt] = slot;
                    g_coeffs[g_cnt] = pv;
                    ++g_cnt;
                }
            }
            kt.gf8_lincomb(rhs_p, g_ptrs, g_coeffs, g_cnt, n_bytes, false);

            // Accumulate all direct p_eval[c] * helper[c][t_pl] terms in ONE gf8_lincomb!
            const uint8_t* dir_ptrs[kT16N];
            for (uint32_t i = 0u; i < t_dir_cnt; ++i) {
                dir_ptrs[i] = helper_planes[t_dir_exts[i]][t_pl] + byte_off;
            }
            kt.gf8_lincomb(rhs_p, dir_ptrs, t_dir_coeffs, t_dir_cnt, n_bytes, true);

            // Accumulate r_grp != g correction terms: p_eval[r_grp] * (UX_Q_on_T[r_grp, ti] ^ sum non-omitted in r_grp)
            for (uint32_t r_grp = 0u; r_grp < 16u; ++r_grp) {
                if (r_grp == g || in_T[r_grp] != 0u || p_eval[r_grp] == 0u) {
                    continue;
                }
                const uint8_t* rsrcs[6];
                uint32_t rcnt = 0u;
                rsrcs[rcnt++] = UX_Q_on_T + static_cast<size_t>(static_cast<uint32_t>(q_pos[r_grp]) * 3u + ti) * kTileBytes;
                for (uint32_t m = 0u; m < 5u; ++m) {
                    const uint32_t c = r_grp + 16u * m;
                    if (is_omit_T[c] == 0u) {
                        rsrcs[rcnt++] = helper_planes[t16_alg_to_ext(c)][t_pl] + byte_off;
                    }
                }
                kt.xor_multi_region(scratch_a, rsrcs, rcnt, n_bytes, false);
                kt.gf8_muladd(rhs_p, scratch_a, p_eval[r_grp], n_bytes);
            }

            if (p_eval[fb] != 0u) {
                kt.gf8_muladd(rhs_p, sum_ab, p_eval[fb], n_bytes);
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

// Fast e==1 / e==2 cross-group dispatch kept noinline so helper_planes[80][16] (10 KiB)
// never merges onto t16_decode_erasures_staged_simd's main solver stack frame!
namespace {
LYNX_NOINLINE LynxResult t16_decode_fast_1_or_2(const FlatT16Plan&                plan,
                                                const lynx_internal::KernelTable& kt,
                                                const uint8_t* const*             shards,
                                                const uint32_t*                   erasure_pos_ext,
                                                uint32_t                          erasure_count,
                                                size_t                            subpacket_bytes,
                                                uint8_t* const*                   staged_outs,
                                                void*                             ws,
                                                size_t                            ws_bytes,
                                                bool                              skip_final_verify) noexcept {
    const uint8_t* helper_planes[kT16N][kT16Alpha];
    LynxResult rc = LYNX_INTERNAL_ERROR;
    if (erasure_count == 1u) {
        const uint32_t t = erasure_pos_ext[0];
        const uint32_t g = t16_ext_group(t);
        for (uint32_t j = 0u; j < kT16N; ++j) {
            const bool same_g = (t16_ext_group(j) == g);
            for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
                helper_planes[j][pl] = (j != t && (same_g || pl == g))
                    ? (shards[j] + static_cast<size_t>(pl) * subpacket_bytes)
                    : nullptr;
            }
        }
        rc = t16_repair_single_planes_simd(
            plan, kt, t, helper_planes, staged_outs[0], subpacket_bytes, ws, ws_bytes, nullptr);
    } else {
        const uint32_t t1 = erasure_pos_ext[0];
        const uint32_t t2 = erasure_pos_ext[1];
        const uint32_t g1 = t16_ext_group(t1);
        const uint32_t g2 = t16_ext_group(t2);
        for (uint32_t j = 0u; j < kT16N; ++j) {
            const uint32_t gj = t16_ext_group(j);
            for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
                const bool need = (j != t1 && j != t2) &&
                                  (gj == g1 || gj == g2 || pl == g1 || pl == g2);
                helper_planes[j][pl] = need
                    ? (shards[j] + static_cast<size_t>(pl) * subpacket_bytes)
                    : nullptr;
            }
        }
        rc = t16_repair_two_cross_group_planes_simd(
            plan, kt, t1, t2, helper_planes, staged_outs[0], staged_outs[1],
            subpacket_bytes, ws, ws_bytes, nullptr);
    }
    if (rc != LYNX_SUCCESS || skip_final_verify) {
        return rc;
    }
    const uint8_t* cand[kT16N];
    for (uint32_t ext = 0u; ext < kT16N; ++ext) {
        cand[ext] = shards[ext];
    }
    for (uint32_t u = 0u; u < erasure_count; ++u) {
        cand[erasure_pos_ext[u]] = staged_outs[u];
    }
    return t16_verify_simd(plan, kt, cand, subpacket_bytes, ws, ws_bytes);
}

} // namespace

// ============================================================================
// 6. Exact m=|G_E| Reduced MDS Erasure Decoder (1 <= e <= 16, 0 Padding!)
// ============================================================================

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
                                           LynxResult*                       out_preverified_parity_rc) noexcept {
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

    // Fast sub-K dispatch for e == 1 (8.6875S read) and e == 2 cross-group (16.75S read)!
    if (erasure_count == 1u ||
        (erasure_count == 2u && t16_ext_group(erasure_pos_ext[0]) != t16_ext_group(erasure_pos_ext[1]))) {
        return t16_decode_fast_1_or_2(plan, kt, shards, erasure_pos_ext, erasure_count,
                                      subpacket_bytes, staged_outs, ws, ws_bytes, skip_final_verify);
    }

    // Exact m = |G_E| reduced solver (NO padding e up to 16!):
    //   - Non-G_E planes (16 - m planes): direct GF(2^8) solve (0 recurrence!)
    //   - G_E planes (m <= e planes): tiny m x m gamma recurrence with Kronecker + 0-mul Zeta4!
    const uint32_t e = erasure_count;
    uint8_t is_erased_alg[kT16N];
    memset(is_erased_alg, 0, sizeof(is_erased_alg));
    uint32_t E_alg[kT16R];
    uint8_t g_seen[kT16Alpha];
    memset(g_seen, 0, sizeof(g_seen));
    for (uint32_t u = 0u; u < e; ++u) {
        const uint32_t alg = t16_ext_to_alg(erasure_pos_ext[u]);
        is_erased_alg[alg] = 1u;
        E_alg[u] = alg;
        g_seen[alg % kT16Alpha] = 1u;
    }

    uint32_t G_E[kT16Alpha];
    int32_t g_to_idx[kT16Alpha];
    uint32_t m = 0u;
    for (uint32_t g = 0u; g < kT16Alpha; ++g) {
        if (g_seen[g] != 0u) {
            g_to_idx[g] = static_cast<int32_t>(m);
            G_E[m++] = g;
        } else {
            g_to_idx[g] = -1;
        }
    }

    // Choose row set R_E of size e containing G_E as its first m entries.
    // Every erased parity node c < 16 has c in G_E <= R_E, guaranteeing V_{R_E, E} invertible!
    uint32_t R_E[kT16R];
    for (uint32_t i = 0u; i < m; ++i) {
        R_E[i] = G_E[i];
    }
    uint32_t r_fill = m;
    for (uint32_t p = 0u; p < kT16R && r_fill < e; ++p) {
        if (g_to_idx[p] < 0) {
            R_E[r_fill++] = p;
        }
    }

    uint8_t V_RE[256];
    uint8_t V_RE_inv[256];
    uint8_t work_e[256];
    for (uint32_t r = 0u; r < e; ++r) {
        for (uint32_t u = 0u; u < e; ++u) {
            V_RE[r * e + u] = plan.V[R_E[r]][E_alg[u]];
        }
    }
    if (!gf8_mat_inv(V_RE, V_RE_inv, e, work_e)) {
        return LYNX_INTERNAL_ERROR;
    }

    // Build residual parity-check row set Q_E = {0..15} \ R_E (size q_cnt = 16 - e, disjoint from G_E!)
    // and tiny q_cnt x e residual matrix V_QE so ALL 256 parity equations are verified in L1d in ONE pass!
    uint8_t in_re[kT16R] = {};
    for (uint32_t r = 0u; r < e; ++r) {
        in_re[R_E[r]] = 1u;
    }
    uint32_t Q_E[kT16R];
    uint32_t q_cnt = 0u;
    for (uint32_t p = 0u; p < kT16R; ++p) {
        if (in_re[p] == 0u) {
            Q_E[q_cnt++] = p;
        }
    }
    uint8_t V_QE[256];
    for (uint32_t qi = 0u; qi < q_cnt; ++qi) {
        for (uint32_t u = 0u; u < e; ++u) {
            V_QE[qi * e + u] = plan.V[Q_E[qi]][E_alg[u]];
        }
    }
    const bool check_residual = (!skip_final_verify) || (out_has_preverified_parity != nullptr);
    bool parity_ok = true;

    // Build B_m (m x m) and V_RE_inv_m (e x m, first m cols of V_RE_inv).
    uint8_t B_m[256];
    memset(B_m, 0, static_cast<size_t>(m) * m);
    uint8_t V_inv_m[256];
    uint32_t u_gidx[kT16R];
    for (uint32_t u = 0u; u < e; ++u) {
        const uint32_t hi = static_cast<uint32_t>(g_to_idx[E_alg[u] % kT16Alpha]);
        u_gidx[u] = hi;
        for (uint32_t s = 0u; s < m; ++s) {
            const uint8_t v = V_RE_inv[u * e + s];
            B_m[hi * m + s] = static_cast<uint8_t>(B_m[hi * m + s] ^ v);
            V_inv_m[u * m + s] = v;
        }
    }

    // Adaptive tile width strictly within 1,352,192 B (1,320.5 KiB) workspace (+0 B ws growth, >= 497 KiB headroom!):
    // Note: Vinv_S (e * m) + Q_syn ((16 - e) * m) == 16 * m tiles identically for ALL (m, e)!
    const size_t tile_stripes = (m <= 6u) ? size_t{256u} : ((m <= 11u) ? size_t{128u} : size_t{64u});
    const size_t tile_bytes   = tile_stripes * kT16SymbolBytes;
    const size_t soa_stride   = tile_stripes;
    const uint32_t m2         = m * m;

    uint8_t* ptr = static_cast<uint8_t*>(ws);
    uint8_t* m_inv     = ptr; ptr += align64(static_cast<size_t>(m2) * m2);
    uint8_t* Vinv_S    = ptr; ptr += align64(static_cast<size_t>(e) * m * tile_bytes);
    uint8_t* Q_syn     = ptr; ptr += align64(static_cast<size_t>(q_cnt) * m * tile_bytes);
    uint8_t* D_layers  = ptr; ptr += align64(16u * static_cast<size_t>(m2) * soa_stride);
    uint8_t* rec_tmp   = ptr; ptr += align64(5u * static_cast<size_t>(m2) * soa_stride);
    uint8_t* soa_in    = ptr; ptr += align64(16u * 16u * soa_stride);
    uint8_t* soa_out   = ptr; ptr += align64(16u * 16u * soa_stride);
    uint8_t* gz_buf    = ptr; ptr += align64(16u * tile_bytes);
    uint8_t* syn16_buf = ptr; ptr += align64(16u * tile_bytes);
    uint8_t* tmp_aos   = ptr;

    uint8_t* setup_tmp = Vinv_S;
    if (!build_gamma_recurrence_inv_fast(plan, kt, m, B_m,
                                         setup_tmp, m_inv,
                                         setup_tmp + align64(static_cast<size_t>(m2) * m2))) {
        return LYNX_INTERNAL_ERROR;
    }

    uint32_t ge_surv_peers[kT16Alpha][5];
    uint32_t ge_surv_cnt[kT16Alpha];
    uint32_t ge_erased_u[kT16Alpha][5];
    uint32_t ge_erased_cnt[kT16Alpha];
    for (uint32_t ti = 0u; ti < m; ++ti) {
        const uint32_t t = G_E[ti];
        uint32_t sc = 0u;
        uint32_t ec = 0u;
        for (uint32_t k = 0u; k < 5u; ++k) {
            const uint32_t c = t + 16u * k;
            if (is_erased_alg[c] == 0u) {
                ge_surv_peers[ti][sc++] = t16_alg_to_ext(c);
            } else {
                for (uint32_t u = 0u; u < e; ++u) {
                    if (E_alg[u] == c) {
                        ge_erased_u[ti][ec++] = u;
                        break;
                    }
                }
            }
        }
        ge_surv_cnt[ti]   = sc;
        ge_erased_cnt[ti] = ec;
    }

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
    for (uint32_t p = 0u; p < kT16R; ++p) {
        syn16_ptrs[p] = syn16_buf + static_cast<size_t>(p) * tile_bytes;
    }
    uint8_t* out_e[kT16R];
    const uint8_t* out_e_ro[kT16R];
    const uint8_t* gz_ptrs[kT16R];
    for (uint32_t r = 0u; r < kT16R; ++r) {
        gz_ptrs[r] = gz_buf + static_cast<size_t>(r) * tile_bytes;
    }

    for (size_t st = 0u; st < num_stripes; st += tile_stripes) {
        const size_t n_st = (num_stripes - st < tile_stripes)
                                ? (num_stripes - st)
                                : tile_stripes;
        const size_t n_bytes  = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;
        const size_t be_len   = static_cast<size_t>(e) * n_st;
        const bool   do_chk   = check_residual && parity_ok && (q_cnt > 0u);

        // Step 1: Recover all (16 - m) planes t NOT in G_E via 145-mul Cauchy145 + verify Q_E in L1d!
        const uint32_t rows_s1 = do_chk ? kT16R : e;
        const size_t   b1_len  = static_cast<size_t>(rows_s1) * n_st;
        for (uint32_t t = 0u; t < kT16Alpha; ++t) {
            if (g_to_idx[t] >= 0) {
                continue;
            }
            const size_t t_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;
            for (uint32_t d = 0u; d < kT16K; ++d) {
                data_surv[d] = (is_erased_alg[kT16R + d] != 0u) ? nullptr : (shards[d] + t_off);
            }
            t16_run_cauchy145(kt, data_surv, syn16_ptrs, nullptr, false, n_bytes);
            for (uint32_t p = 0u; p < kT16R; ++p) {
                if (is_erased_alg[p] == 0u) {
                    kt.xor_acc(syn16_ptrs[p], shards[kT16K + p] + t_off, n_bytes);
                }
            }

            for (uint32_t ri = 0u; ri < rows_s1; ++ri) {
                const uint32_t row_p = (ri < e) ? R_E[ri] : Q_E[ri - e];
                const size_t pr_off = static_cast<size_t>(row_p) * subpacket_bytes + byte_off;
                const uint8_t* g5[5] = {
                    shards[t16_alg_to_ext(t)]       + pr_off,
                    shards[t16_alg_to_ext(t + 16u)] + pr_off,
                    shards[t16_alg_to_ext(t + 32u)] + pr_off,
                    shards[t16_alg_to_ext(t + 48u)] + pr_off,
                    shards[t16_alg_to_ext(t + 64u)] + pr_off
                };
                kt.xor_multi_region(tmp_aos, g5, 5u, n_bytes, false);
                uint8_t* dl[16];
                for (uint32_t k = 0u; k < 16u; ++k) {
                    dl[k] = soa_in + static_cast<size_t>(k) * b1_len + static_cast<size_t>(ri) * n_st;
                }
                kt.aos16_to_soa16(tmp_aos, dl, n_st);
            }
            {
                const uint8_t* in_l[16];
                uint8_t* out_l[16];
                for (uint32_t k = 0u; k < 16u; ++k) {
                    in_l[k]  = soa_in  + static_cast<size_t>(k) * b1_len;
                    out_l[k] = soa_out + static_cast<size_t>(k) * b1_len;
                }
                e16_mul_gamma_soa(kt, in_l, out_l, b1_len);
                for (uint32_t ri = 0u; ri < rows_s1; ++ri) {
                    const uint32_t row_p = (ri < e) ? R_E[ri] : Q_E[ri - e];
                    const uint8_t* sl[16];
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        sl[k] = out_l[k] + static_cast<size_t>(ri) * n_st;
                    }
                    uint8_t* gz_dst = gz_buf + static_cast<size_t>(ri) * tile_bytes;
                    kt.soa16_to_aos16(sl, gz_dst, n_st);
                    kt.xor_acc(gz_dst, syn16_ptrs[row_p], n_bytes);
                }
            }
            for (uint32_t u = 0u; u < e; ++u) {
                out_e[u]    = staged_outs[u] + t_off;
                out_e_ro[u] = out_e[u];
            }
            kt.gf8_mul_add_batch(V_RE_inv, e, e, gz_ptrs, out_e, n_bytes, false);

            if (do_chk) {
                uint8_t* q_ptrs[kT16R];
                for (uint32_t qi = 0u; qi < q_cnt; ++qi) {
                    q_ptrs[qi] = gz_buf + static_cast<size_t>(e + qi) * tile_bytes;
                }
                kt.gf8_mul_add_batch(V_QE, q_cnt, e, out_e_ro, q_ptrs, n_bytes, true);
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

        // Step 2: Compute Vinv_S[u][ti] + stage Q_syn[ti][0..q_cnt-1] for the m planes t in G_E!
        memset(D_layers, 0, 16u * static_cast<size_t>(m2) * soa_stride);

        for (uint32_t ti = 0u; ti < m; ++ti) {
            const uint32_t t = G_E[ti];
            const size_t t_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;
            for (uint32_t d = 0u; d < kT16K; ++d) {
                data_surv[d] = (is_erased_alg[kT16R + d] != 0u) ? nullptr : (shards[d] + t_off);
            }
            t16_run_cauchy145(kt, data_surv, syn16_ptrs, nullptr, false, n_bytes);
            for (uint32_t p = 0u; p < kT16R; ++p) {
                if (is_erased_alg[p] == 0u) {
                    kt.xor_acc(syn16_ptrs[p], shards[kT16K + p] + t_off, n_bytes);
                }
            }
            if (check_residual && parity_ok && q_cnt > 0u) {
                for (uint32_t qi = 0u; qi < q_cnt; ++qi) {
                    memcpy(Q_syn + static_cast<size_t>(ti * q_cnt + qi) * tile_bytes,
                           syn16_ptrs[Q_E[qi]], n_bytes);
                }
            }

            const uint32_t sc = ge_surv_cnt[ti];
            const uint32_t ec = ge_erased_cnt[ti];
            for (uint32_t r = 0u; r < e; ++r) {
                const size_t pr_off = static_cast<size_t>(R_E[r]) * subpacket_bytes + byte_off;
                const uint8_t* psrcs[5];
                uint32_t pcnt = 0u;
                for (uint32_t i = 0u; i < sc; ++i) {
                    psrcs[pcnt++] = shards[ge_surv_peers[ti][i]] + pr_off;
                }
                if (r >= m) {
                    for (uint32_t i = 0u; i < ec; ++i) {
                        psrcs[pcnt++] = staged_outs[ge_erased_u[ti][i]] + pr_off;
                    }
                }
                if (pcnt == 0u) {
                    memset(tmp_aos, 0, n_bytes);
                } else {
                    kt.xor_multi_region(tmp_aos, psrcs, pcnt, n_bytes, false);
                }
                uint8_t* dl[16];
                for (uint32_t k = 0u; k < 16u; ++k) {
                    dl[k] = soa_in + static_cast<size_t>(k) * be_len + static_cast<size_t>(r) * n_st;
                }
                kt.aos16_to_soa16(tmp_aos, dl, n_st);
            }
            {
                const uint8_t* in_l[16];
                uint8_t* out_l[16];
                for (uint32_t k = 0u; k < 16u; ++k) {
                    in_l[k]  = soa_in  + static_cast<size_t>(k) * be_len;
                    out_l[k] = soa_out + static_cast<size_t>(k) * be_len;
                }
                e16_mul_gamma_soa(kt, in_l, out_l, be_len);
                for (uint32_t r = 0u; r < e; ++r) {
                    const uint8_t* sl[16];
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        sl[k] = out_l[k] + static_cast<size_t>(r) * n_st;
                    }
                    uint8_t* gz_dst = gz_buf + static_cast<size_t>(r) * tile_bytes;
                    kt.soa16_to_aos16(sl, gz_dst, n_st);
                    kt.xor_acc(gz_dst, syn16_ptrs[R_E[r]], n_bytes);
                }
            }
            for (uint32_t u = 0u; u < e; ++u) {
                out_e[u] = Vinv_S + static_cast<size_t>(u * m + ti) * tile_bytes;
            }
            kt.gf8_mul_add_batch(V_RE_inv, e, e, gz_ptrs, out_e, n_bytes, false);

            uint8_t* tmp_l[16];
            for (uint32_t k = 0u; k < 16u; ++k) {
                tmp_l[k] = soa_in + static_cast<size_t>(k) * soa_stride;
            }
            for (uint32_t u = 0u; u < e; ++u) {
                const uint32_t hi = u_gidx[u];
                kt.aos16_to_soa16(out_e[u], tmp_l, n_st);
                for (uint32_t k = 0u; k < 16u; ++k) {
                    kt.xor_acc(D_layers + (static_cast<size_t>(k) * m2 + hi * m + ti) * soa_stride,
                               tmp_l[k], n_st);
                }
            }
        }

        {
            uint8_t* dl_ptrs[16];
            const size_t layer_sz = static_cast<size_t>(m2) * soa_stride;
            for (uint32_t j = 0u; j < 16u; ++j) {
                dl_ptrs[j] = D_layers + static_cast<size_t>(j) * layer_sz;
            }
            e16_zeta4_inplace_soa(kt, dl_ptrs, layer_sz);
        }

        // Step 3: Solve m x m gamma^16 recurrence IN-PLACE in D_layers!
        solve_gamma_recurrence_inplace(plan, kt, m, B_m, m_inv, D_layers, rec_tmp,
                                       nullptr, n_st, soa_stride, tile_bytes);

        // Step 4: Recover staged_outs[u][t] for all t in G_E AND verify Q_E on G_E planes in L1d!
        const size_t q_len = static_cast<size_t>(q_cnt) * n_st;
        for (uint32_t ti = 0u; ti < m; ++ti) {
            const uint32_t t = G_E[ti];
            const size_t t_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;
            const size_t m_len = static_cast<size_t>(m) * soa_stride;
            const uint8_t* y_in_l[16];
            uint8_t* gy_out_l[16];
            for (uint32_t k = 0u; k < 16u; ++k) {
                y_in_l[k]   = D_layers + (static_cast<size_t>(k) * m2 + ti * m) * soa_stride;
                gy_out_l[k] = soa_out + static_cast<size_t>(k) * m_len;
            }
            e16_mul_gamma_soa(kt, y_in_l, gy_out_l, m_len);

            for (uint32_t s = 0u; s < m; ++s) {
                const uint8_t* sl[16];
                for (uint32_t k = 0u; k < 16u; ++k) {
                    sl[k] = gy_out_l[k] + static_cast<size_t>(s) * soa_stride;
                }
                kt.soa16_to_aos16(sl, gz_buf + static_cast<size_t>(s) * tile_bytes, n_st);
            }
            for (uint32_t u = 0u; u < e; ++u) {
                out_e[u]    = staged_outs[u] + t_off;
                out_e_ro[u] = out_e[u];
                memcpy(out_e[u], Vinv_S + static_cast<size_t>(u * m + ti) * tile_bytes, n_bytes);
            }
            kt.gf8_mul_add_batch(V_inv_m, e, m, gz_ptrs, out_e, n_bytes, true);

            if (check_residual && parity_ok && q_cnt > 0u) {
                const uint32_t sc = ge_surv_cnt[ti];
                const uint32_t ec = ge_erased_cnt[ti];
                for (uint32_t qi = 0u; qi < q_cnt; ++qi) {
                    // Q_E[qi] is guaranteed NOT in G_E -> plane Q_E[qi] was ALREADY recovered in Step 1!
                    const size_t pq_off = static_cast<size_t>(Q_E[qi]) * subpacket_bytes + byte_off;
                    const uint8_t* psrcs[5];
                    uint32_t pcnt = 0u;
                    for (uint32_t i = 0u; i < sc; ++i) {
                        psrcs[pcnt++] = shards[ge_surv_peers[ti][i]] + pq_off;
                    }
                    for (uint32_t i = 0u; i < ec; ++i) {
                        psrcs[pcnt++] = staged_outs[ge_erased_u[ti][i]] + pq_off;
                    }
                    kt.xor_multi_region(tmp_aos, psrcs, pcnt, n_bytes, false);
                    uint8_t* dl[16];
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        dl[k] = soa_in + static_cast<size_t>(k) * q_len + static_cast<size_t>(qi) * n_st;
                    }
                    kt.aos16_to_soa16(tmp_aos, dl, n_st);
                }
                {
                    const uint8_t* in_l[16];
                    uint8_t* out_l[16];
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        in_l[k]  = soa_in  + static_cast<size_t>(k) * q_len;
                        out_l[k] = soa_out + static_cast<size_t>(k) * q_len;
                    }
                    e16_mul_gamma_soa(kt, in_l, out_l, q_len);
                }
                uint8_t* q_ptrs[kT16R];
                for (uint32_t qi = 0u; qi < q_cnt; ++qi) {
                    const uint8_t* sl[16];
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        sl[k] = soa_out + static_cast<size_t>(k) * q_len + static_cast<size_t>(qi) * n_st;
                    }
                    kt.soa16_to_aos16(sl, tmp_aos, n_st);
                    q_ptrs[qi] = Q_syn + static_cast<size_t>(ti * q_cnt + qi) * tile_bytes;
                    kt.xor_acc(q_ptrs[qi], tmp_aos, n_bytes);
                }
                kt.gf8_mul_add_batch(V_QE, q_cnt, e, out_e_ro, q_ptrs, n_bytes, true);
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


} // namespace detail

} // namespace cyclic

} // namespace lynx
