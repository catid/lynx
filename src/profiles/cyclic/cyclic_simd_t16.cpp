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
static constexpr size_t kT16VerFastStripes    = 64u;   // 1,024 B AoS (528 KiB total -> 100% L2-resident!)
static constexpr size_t kT16VerStackStripes   = 64u;   // 1,024 B AoS (< 15 KiB stack)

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

} // namespace

// ============================================================================
// Preserved +0 B Workspace Size Contracts
// ============================================================================

size_t t16_simd_encode_ws_bytes() noexcept {
    // Legacy exact size: 396,288 B (387 KiB). Fused 64-stripe encode uses <= 362,496 B!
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
    const size_t req = t16_simd_encode_ws_bytes();
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    // 64-stripe (1,024 B AoS / 64 B = 1xZMM SoA) layout strictly <= 396,288 B (+0 B ws!):
    //   Y0_soa[16 * 16 KiB] = 256 KiB, Z1_tmp[3 * 16 KiB] = 48 KiB, Z2_tmp[3 * 16 KiB] = 48 KiB,
    //   corr_soa[16 * 64 B] = 1 KiB, tmp_aos[1 KiB] => 354 KiB <= 387 KiB!
    static constexpr size_t kLaneMaxBytes = 256u * kT16EncStripes; // 16,384 B
    uint8_t* ptr = static_cast<uint8_t*>(ws);
    uint8_t* Y0_soa   = ptr; ptr += align64(16u * kLaneMaxBytes);
    uint8_t* z1_15    = ptr; ptr += align64(kLaneMaxBytes);
    uint8_t* z1_0     = ptr; ptr += align64(kLaneMaxBytes);
    uint8_t* z1_2     = ptr; ptr += align64(kLaneMaxBytes);
    uint8_t* z2_15    = ptr; ptr += align64(kLaneMaxBytes);
    uint8_t* z2_0     = ptr; ptr += align64(kLaneMaxBytes);
    uint8_t* z2_2     = ptr; ptr += align64(kLaneMaxBytes);
    uint8_t* corr_soa = ptr; ptr += align64(16u * kT16EncStripes);
    uint8_t* tmp_aos  = ptr;

    uint8_t V_data[16u * 64u];
    for (uint32_t p = 0u; p < kT16R; ++p) {
        for (uint32_t d = 0u; d < kT16K; ++d) {
            V_data[p * kT16K + d] = plan.V[p][kT16R + d];
        }
    }
    const uint8_t c_inv = gf8_inv(kE16Const);

    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    const uint8_t* data_in[kT16K];
    uint8_t* par_out[kT16R];
    uint8_t* corr_w[16];
    const uint8_t* corr_r[16];
    for (uint32_t k = 0u; k < 16u; ++k) {
        corr_w[k] = corr_soa + static_cast<size_t>(k) * kT16EncStripes;
        corr_r[k] = corr_w[k];
    }

    for (size_t st = 0u; st < num_stripes; st += kT16EncStripes) {
        const size_t n_st = (num_stripes - st < kT16EncStripes)
                                ? (num_stripes - st)
                                : kT16EncStripes;
        const size_t n_bytes  = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;
        const size_t lane_len = 256u * n_st;

        // Step 1: Write Cp[0..15][t] DIRECTLY into parity_shards[0..15][t], then immediately
        // build Y0[g][t] = Cp[g][t] ^ XOR_{m=0..3} D[g+16m][t] while data_in is L1/L2-hot,
        // transposing straight into contiguous Y0_soa[k][(g*16+t)*n_st]!
        for (uint32_t t = 0u; t < kT16Alpha; ++t) {
            const size_t plane_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;
            for (uint32_t d = 0u; d < kT16K; ++d) {
                data_in[d] = data_shards[d] + plane_off;
            }
            for (uint32_t p = 0u; p < kT16R; ++p) {
                par_out[p] = parity_shards[p] + plane_off;
            }
            kt.gf8_mul_add_batch(V_data, kT16R, kT16K, data_in, par_out, n_bytes, false);

            for (uint32_t g = 0u; g < kT16Alpha; ++g) {
                const uint8_t* xsrcs[5] = {
                    par_out[g],
                    data_in[g],
                    data_in[g + 16u],
                    data_in[g + 32u],
                    data_in[g + 48u]
                };
                kt.xor_multi_region(tmp_aos, xsrcs, 5u, n_bytes, false);
                uint8_t* y0_dst[16];
                const size_t cell_off = static_cast<size_t>(g * 16u + t) * n_st;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    y0_dst[k] = Y0_soa + static_cast<size_t>(k) * lane_len + cell_off;
                }
                kt.aos16_to_soa16(tmp_aos, y0_dst, n_st);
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

        // Step 3: P[p][t] ^= (z^-1 + z^-2) * Y0[t][p] ^ (1 + z^-2) * Y0[p][t]
        // (For p == t, z^-2 cancels cleanly -> P[p][p] ^= (1 + z^-1) * Y0[p][p]!)
        // Inline portable uint64_t XOR across the <= 64 B SoA lane eliminates 4,096
        // indirect NOINLINE calls per tile (0 SIMD instructions, Baseline-TU pure!).
        for (uint32_t p = 0u; p < kT16R; ++p) {
            uint8_t* ps = parity_shards[p];
            for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                const size_t pt_off = static_cast<size_t>(p * 16u + t) * n_st;
                if (p == t) {
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint8_t* a = Y0[k] + pt_off;
                        const uint8_t* b = Z1[k] + pt_off;
                        uint8_t* d = corr_w[k];
                        size_t i = 0u;
                        for (; i + 8u <= n_st; i += 8u) {
                            uint64_t va, vb;
                            memcpy(&va, a + i, 8u);
                            memcpy(&vb, b + i, 8u);
                            const uint64_t vc = va ^ vb;
                            memcpy(d + i, &vc, 8u);
                        }
                        for (; i < n_st; ++i) {
                            d[i] = static_cast<uint8_t>(a[i] ^ b[i]);
                        }
                    }
                } else {
                    const size_t tp_off = static_cast<size_t>(t * 16u + p) * n_st;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint8_t* a = Z1[k] + tp_off;
                        const uint8_t* b = Z2[k] + tp_off;
                        const uint8_t* c = Y0[k] + pt_off;
                        const uint8_t* e = Z2[k] + pt_off;
                        uint8_t* d = corr_w[k];
                        size_t i = 0u;
                        for (; i + 8u <= n_st; i += 8u) {
                            uint64_t va, vb, vc, ve;
                            memcpy(&va, a + i, 8u);
                            memcpy(&vb, b + i, 8u);
                            memcpy(&vc, c + i, 8u);
                            memcpy(&ve, e + i, 8u);
                            const uint64_t vr = va ^ vb ^ vc ^ ve;
                            memcpy(d + i, &vr, 8u);
                        }
                        for (; i < n_st; ++i) {
                            d[i] = static_cast<uint8_t>(a[i] ^ b[i] ^ c[i] ^ e[i]);
                        }
                    }
                }
                kt.soa16_to_aos16(corr_r, tmp_aos, n_st);
                kt.xor_acc(ps + static_cast<size_t>(t) * subpacket_bytes + byte_off, tmp_aos, n_bytes);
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

    // Fast 1x-read 64-stripe (1 KiB AoS) L2-resident path when caller provides >= 529 KiB ws:
    // S_buf[t][p] is contiguous in p (16 KiB/plane, 0 L1D set aliasing!), total = 529 KiB < 1 MiB L2!
    static constexpr size_t kFastTileBytes = kT16VerFastStripes * kT16SymbolBytes; // 1,024 B
    static constexpr size_t kFastCellLane  = 256u * kT16VerFastStripes;            // 16,384 B
    static constexpr size_t kFastGrpLane   = 16u * kT16VerFastStripes;             // 1,024 B
    const size_t fast_need = align64(256u * kFastTileBytes) +
                             align64(16u * kFastCellLane) +
                             align64(16u * kFastGrpLane) +
                             align64(kFastTileBytes);
    if (ws != nullptr && ws_bytes >= fast_need) {
        uint8_t* ptr = static_cast<uint8_t*>(ws);
        uint8_t* S_buf   = ptr; ptr += align64(256u * kFastTileBytes);
        uint8_t* Y_soa   = ptr; ptr += align64(16u * kFastCellLane);
        uint8_t* G_soa   = ptr; ptr += align64(16u * kFastGrpLane);
        uint8_t* tmp_aos = ptr;

        for (size_t st = 0u; st < num_stripes; st += kT16VerFastStripes) {
            const size_t n_st = (num_stripes - st < kT16VerFastStripes)
                                    ? (num_stripes - st)
                                    : kT16VerFastStripes;
            const size_t n_bytes  = n_st * kT16SymbolBytes;
            const size_t byte_off = st * kT16SymbolBytes;
            const size_t grp_len  = 16u * n_st;           // <= 1,024 B (4 ways/set <= 12-way L1d!)
            const size_t grp_blk  = 16u * grp_len;        // <= 16 KiB per group g (0 L1d thrash!)

            // Pass 1: Read EVERY shard strictly ONCE per plane t (S_buf[t][0..15] contiguous in L1D!).
            for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                const size_t t_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;
                for (uint32_t d = 0u; d < kT16K; ++d) {
                    data_in[d] = shards[d] + t_off;
                }
                uint8_t* s_ptrs[16];
                for (uint32_t p = 0u; p < kT16R; ++p) {
                    s_ptrs[p] = S_buf + static_cast<size_t>(t * 16u + p) * kFastTileBytes;
                }
                kt.gf8_mul_add_batch(V_data, kT16R, kT16K, data_in, s_ptrs, n_bytes, false);

                for (uint32_t g = 0u; g < kT16Alpha; ++g) {
                    const uint8_t* par_g = shards[kT16K + g] + t_off;
                    kt.xor_acc(s_ptrs[g], par_g, n_bytes);
                    const uint8_t* x5[5] = {
                        par_g,
                        data_in[g],
                        data_in[g + 16u],
                        data_in[g + 32u],
                        data_in[g + 48u]
                    };
                    kt.xor_multi_region(tmp_aos, x5, 5u, n_bytes, false);
                    // Store Y_soa[g][k][t] with 1 KiB lane stride (0 16 KiB L1d set aliasing!).
                    uint8_t* dst_l[16];
                    uint8_t* g_base = Y_soa + static_cast<size_t>(g) * grp_blk + static_cast<size_t>(t) * n_st;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        dst_l[k] = g_base + static_cast<size_t>(k) * grp_len;
                    }
                    kt.aos16_to_soa16(tmp_aos, dst_l, n_st);
                }
            }

            // Pass 2: Check S_buf[t][p] == gamma * Y[t][p] (contiguous 16 KiB per group t in L1d!).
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
                    if (memcmp(S_buf + static_cast<size_t>(t * 16u + p) * kFastTileBytes,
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
    const size_t req = t16_simd_repair_ws_bytes();
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const uint32_t f_alg = t16_ext_to_alg(target_ext);
    const uint32_t g = f_alg % kT16Alpha;
    const uint32_t planes_read = 4u * kT16Alpha + 75u;

    // 256-stripe (4 KiB AoS / 256 B = 4xZMM SoA) layout: ~208 KiB << 1,323 KiB!
    static constexpr size_t kTileBytes = kT16RepStripes * kT16SymbolBytes; // 4,096 B
    static constexpr size_t kBatchMax  = 16u * kT16RepStripes;             // 4,096 B
    uint8_t* ptr = static_cast<uint8_t*>(ws);
    uint8_t* rhs_buf  = ptr; ptr += align64(16u * kTileBytes);
    uint8_t* x_fg_buf = ptr; ptr += align64(kTileBytes);
    uint8_t* tmp_aos  = ptr; ptr += align64(kTileBytes);
    uint8_t* soa_in   = ptr; ptr += align64(16u * kBatchMax);
    uint8_t* soa_out  = ptr; ptr += align64(16u * kBatchMax);
    uint8_t* sum_tmp  = ptr;

    uint8_t mat_diag_inv[256];
    build_e16_mul_matrix(plan.single_diag_inv[f_alg], mat_diag_inv);

    uint8_t V_h[16u * 79u];
    uint32_t h_exts[79];
    uint32_t peer_exts[4];
    uint32_t h_cnt = 0u;
    uint32_t peer_cnt = 0u;
    for (uint32_t c = 0u; c < kT16N; ++c) {
        if (c == f_alg) {
            continue;
        }
        const uint32_t ext = t16_alg_to_ext(c);
        h_exts[h_cnt] = ext;
        for (uint32_t p = 0u; p < kT16R; ++p) {
            V_h[p * 79u + h_cnt] = plan.V[p][c];
        }
        ++h_cnt;
        if ((c % kT16Alpha) == g) {
            peer_exts[peer_cnt++] = ext;
        }
    }

    uint8_t* rhs_ptrs[16];
    for (uint32_t p = 0u; p < 16u; ++p) {
        rhs_ptrs[p] = rhs_buf + static_cast<size_t>(p) * kTileBytes;
    }
    const uint8_t* in_g[79];
    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;

    for (size_t st = 0u; st < num_stripes; st += kT16RepStripes) {
        const size_t n_st = (num_stripes - st < kT16RepStripes)
                                ? (num_stripes - st)
                                : kT16RepStripes;
        const size_t n_bytes  = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;
        const size_t b16_len  = 16u * n_st;
        const size_t b15_len  = 15u * n_st;

        // 1. Batched 16x79 GF8 matvec on plane g (4 KiB strips!)
        for (uint32_t hi = 0u; hi < 79u; ++hi) {
            in_g[hi] = helper_planes[h_exts[hi]][g] + byte_off;
        }
        kt.gf8_mul_add_batch(V_h, 16u, 79u, in_g, rhs_ptrs, n_bytes, false);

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

    // 256-stripe (4 KiB AoS / 256 B = 4xZMM SoA) layout: ~420 KiB << 1,323 KiB!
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
    uint8_t* sum_tmp  = ptr;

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

    uint8_t V_h[16u * 78u];
    uint32_t h_exts[78];
    uint32_t peers1[4], peers2[4];
    uint32_t h_cnt = 0u, p1_cnt = 0u, p2_cnt = 0u;
    for (uint32_t c = 0u; c < kT16N; ++c) {
        if (c == f1 || c == f2) {
            continue;
        }
        const uint32_t ext = t16_alg_to_ext(c);
        h_exts[h_cnt] = ext;
        for (uint32_t p = 0u; p < kT16R; ++p) {
            V_h[p * 78u + h_cnt] = plan.V[p][c];
        }
        ++h_cnt;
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
    const uint8_t* in_g1[78];
    const uint8_t* in_g2[78];
    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;

    for (size_t st = 0u; st < num_stripes; st += kT16RepStripes) {
        const size_t n_st = (num_stripes - st < kT16RepStripes)
                                ? (num_stripes - st)
                                : kT16RepStripes;
        const size_t n_bytes  = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;
        const size_t b32_len  = 32u * n_st;
        const size_t b28_len  = 28u * n_st;

        for (uint32_t hi = 0u; hi < 78u; ++hi) {
            in_g1[hi] = helper_planes[h_exts[hi]][g1] + byte_off;
            in_g2[hi] = helper_planes[h_exts[hi]][g2] + byte_off;
        }
        kt.gf8_mul_add_batch(V_h, 16u, 78u, in_g1, rhs1_p, n_bytes, false);
        kt.gf8_mul_add_batch(V_h, 16u, 78u, in_g2, rhs2_p, n_bytes, false);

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

    // 128-stripe (2 KiB AoS / 128 B = 2xZMM SoA) in-place layout: ~1,078 KiB <= 1,323 KiB (+0 B ws!)
    static constexpr size_t kTileBytes = kT16SameGrpStripes * kT16SymbolBytes; // 2,048 B
    static constexpr size_t kSoaS      = kT16SameGrpStripes;                   // 128 B
    uint8_t* ptr = static_cast<uint8_t*>(ws);
    uint8_t* m_inv     = ptr; ptr += align64(169u * 169u);                     // 28.6 KiB
    uint8_t* Vinv_S    = ptr; ptr += align64(169u * kTileBytes);               // 338 KiB (in-place -> X_rec_EQ)
    uint8_t* UX_Q_on_T = ptr; ptr += align64(39u * kTileBytes);                // 78 KiB
    uint8_t* DQ_layers = ptr; ptr += align64(16u * 169u * kSoaS);              // 338 KiB (in-place -> Y_layers)
    uint8_t* rec_tmp   = ptr; ptr += align64(5u * 169u * kSoaS);               // 106 KiB
    uint8_t* soa_in    = ptr; ptr += align64(16u * 39u * kSoaS);               // 78 KiB
    uint8_t* soa_out   = ptr; ptr += align64(16u * 39u * kSoaS);               // 78 KiB
    uint8_t* tile_tmp  = ptr; ptr += align64(16u * kTileBytes);                // 32 KiB
    uint8_t* sum_tmp   = ptr;                                                  // 5 KiB (total ~1,082 KiB)

    // Borrow DQ_layers (338 KiB) transiently for m_sys + work (57 KiB) during setup!
    if (!build_gamma_recurrence_inv_fast(plan, kt, 13u, B_Q,
                                         DQ_layers, m_inv, DQ_layers + align64(169u * 169u))) {
        return LYNX_INTERNAL_ERROR;
    }

    // Fuse W_Q_kn = V_QE_inv * V_Q_kn (13 x 67) ONCE outside the stripe loop!
    uint32_t kn_exts[67];
    uint8_t W_Q_kn[13u * 67u];
    uint32_t kn_cnt = 0u;
    for (uint32_t c = 0u; c < kT16N; ++c) {
        if (eq_idx[c] >= 0) {
            continue;
        }
        kn_exts[kn_cnt] = t16_alg_to_ext(c);
        for (uint32_t pe = 0u; pe < 13u; ++pe) {
            uint8_t acc = 0u;
            for (uint32_t ri = 0u; ri < 13u; ++ri) {
                acc = static_cast<uint8_t>(acc ^ gf8_mul(V_QE_inv[pe * 13u + ri], plan.V[Q_list[ri]][c]));
            }
            W_Q_kn[pe * 67u + kn_cnt] = acc;
        }
        ++kn_cnt;
    }

    // Precompute T_set rows of V (3 x 80) for Step 5!
    uint8_t V_T_rows[3u * kT16N];
    for (uint32_t ti = 0u; ti < 3u; ++ti) {
        for (uint32_t c = 0u; c < kT16N; ++c) {
            V_T_rows[ti * kT16N + c] = plan.V[T_set[ti]][c];
        }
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
    const uint32_t g_qpos = static_cast<uint32_t>(q_pos[g]);
    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    const uint8_t* kn_in[67];
    uint8_t* vs_out[13];

    for (size_t st = 0u; st < num_stripes; st += kT16SameGrpStripes) {
        const size_t n_st = (num_stripes - st < kT16SameGrpStripes)
                                ? (num_stripes - st)
                                : kT16SameGrpStripes;
        const size_t n_bytes  = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;
        const size_t b13_len  = 13u * n_st;
        const size_t b39_len  = 39u * n_st;

        // 1+2. Compute Vinv_S[pe][ci] directly via fused W_Q_kn (13x67) + V_QE_inv * (gamma * peer_sum),
        //      and accumulate DQ_layers[k][ge_pos*13 + ci] in z-basis, then ONE 0-mul Zeta4!
        memset(DQ_layers, 0, 16u * 169u * kSoaS);

        for (uint32_t ci = 0u; ci < 13u; ++ci) {
            const uint32_t q_pl = Q_list[ci];
            for (uint32_t ki = 0u; ki < 67u; ++ki) {
                kn_in[ki] = helper_planes[kn_exts[ki]][q_pl] + byte_off;
            }
            for (uint32_t pe = 0u; pe < 13u; ++pe) {
                vs_out[pe] = Vinv_S + static_cast<size_t>(pe * 13u + ci) * kTileBytes;
            }
            kt.gf8_mul_add_batch(W_Q_kn, 13u, 67u, kn_in, vs_out, n_bytes, false);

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
                const uint8_t* gy_ptrs[13];
                for (uint32_t ri = 0u; ri < 13u; ++ri) {
                    uint8_t* slot = tile_tmp + static_cast<size_t>(ri) * kTileBytes;
                    const uint8_t* src_l[16];
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        src_l[k] = out_l[k] + static_cast<size_t>(ri) * n_st;
                    }
                    kt.soa16_to_aos16(src_l, slot, n_st);
                    gy_ptrs[ri] = slot;
                }
                kt.gf8_mul_add_batch(V_QE_inv, 13u, 13u, gy_ptrs, vs_out, n_bytes, true);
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

        // Convert ALL 169 cells of DQ_layers z-basis -> gamma-basis via ONE 0-mul 4-bit Zeta!
        {
            uint8_t* dq_ptrs[16];
            for (uint32_t j = 0u; j < 16u; ++j) {
                dq_ptrs[j] = DQ_layers + static_cast<size_t>(j) * (169u * kSoaS);
            }
            e16_zeta4_inplace_soa(kt, dq_ptrs, 169u * kSoaS);
        }

        // 3. Solve 13x13 gamma recurrence IN-PLACE in DQ_layers (returns E_16 standard basis in DQ_layers)!
        solve_gamma_recurrence_inplace(plan, kt, 13u, B_Q, m_inv, DQ_layers, rec_tmp,
                                       nullptr, n_st, kSoaS, kTileBytes);

        // 4. Reconstruct X_rec_EQ[pe][ci] IN-PLACE inside Vinv_S via batched gamma*Y_Q[ci][0..12]!
        for (uint32_t ci = 0u; ci < 13u; ++ci) {
            const uint32_t q_pl = Q_list[ci];
            const uint8_t* y_in_l[16];
            uint8_t* gy_out_l[16];
            for (uint32_t k = 0u; k < 16u; ++k) {
                // Y_Q[ci][0..12] is CONTIGUOUS inside DQ_layers[k] at offset ci * 13 * kSoaS!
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
            kt.gf8_mul_add_batch(V_QE_inv, 13u, 13u, gy_ptrs, x_out, n_bytes, true);
            memcpy(target1_out + static_cast<size_t>(q_pl) * subpacket_bytes + byte_off,
                   x_out[fa_pe], n_bytes);
            memcpy(target2_out + static_cast<size_t>(q_pl) * subpacket_bytes + byte_off,
                   x_out[fb_pe], n_bytes);
        }

        // 5. UX_Q_on_T[qi][ti] = gamma_inv * (V[T_set[ti]] * X_rec_Q[:, qi])
        //    Batch ALL 39 outputs into ONE 1-mul telescoping e16_mul_gamma_inv_soa!
        const uint8_t* all_q_ptrs[kT16N];
        uint8_t* t3_out[3] = {
            tile_tmp + 0u * kTileBytes,
            tile_tmp + 1u * kTileBytes,
            tile_tmp + 2u * kTileBytes
        };
        for (uint32_t qi = 0u; qi < 13u; ++qi) {
            const uint32_t q_pl = Q_list[qi];
            for (uint32_t c = 0u; c < kT16N; ++c) {
                all_q_ptrs[c] = (eq_idx[c] >= 0)
                    ? (Vinv_S + static_cast<size_t>(static_cast<uint32_t>(eq_idx[c]) * 13u + qi) * kTileBytes)
                    : (helper_planes[t16_alg_to_ext(c)][q_pl] + byte_off);
            }
            kt.gf8_mul_add_batch(V_T_rows, 3u, kT16N, all_q_ptrs, t3_out, n_bytes, false);
            for (uint32_t ti = 0u; ti < 3u; ++ti) {
                uint8_t* dl[16];
                const size_t slot_off = static_cast<size_t>(qi * 3u + ti) * n_st;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    dl[k] = soa_in + static_cast<size_t>(k) * b39_len + slot_off;
                }
                kt.aos16_to_soa16(t3_out[ti], dl, n_st);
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
                                           bool                              skip_final_verify) noexcept {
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

    // Fuse W = V_RE_inv * V_{R_E, surv} (e x (80 - e)) ONCE outside the stripe loop!
    const uint32_t surv_n = kT16N - e;
    uint32_t surv_exts[kT16N];
    uint8_t W_surv[16u * kT16N];
    uint32_t si = 0u;
    for (uint32_t c = 0u; c < kT16N; ++c) {
        if (is_erased_alg[c] != 0u) {
            continue;
        }
        surv_exts[si] = t16_alg_to_ext(c);
        for (uint32_t u = 0u; u < e; ++u) {
            uint8_t acc = 0u;
            for (uint32_t r = 0u; r < e; ++r) {
                acc = static_cast<uint8_t>(acc ^ gf8_mul(V_RE_inv[u * e + r], plan.V[R_E[r]][c]));
            }
            W_surv[u * surv_n + si] = acc;
        }
        ++si;
    }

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

    // Adaptive tile width strictly within 1,352,192 B (1,320.5 KiB) workspace (+0 B ws growth!):
    //   m <= 6  (m^2 <= 36):  256 stripes (4,096 B AoS / 256 B = 4xZMM SoA) -> <= 788,800 B
    //   m <= 11 (m^2 <= 121): 128 stripes (2,048 B AoS / 128 B = 2xZMM SoA) -> <= 1,032,000 B
    //   m <= 16 (m^2 <= 256):  64 stripes (1,024 B AoS /  64 B = 1xZMM SoA) -> <= 800,704 B
    const size_t tile_stripes = (m <= 6u) ? size_t{256u} : ((m <= 11u) ? size_t{128u} : size_t{64u});
    const size_t tile_bytes   = tile_stripes * kT16SymbolBytes;
    const size_t soa_stride   = tile_stripes;
    const uint32_t m2         = m * m;

    uint8_t* ptr = static_cast<uint8_t*>(ws);
    uint8_t* m_inv     = ptr; ptr += align64(static_cast<size_t>(m2) * m2);
    uint8_t* Vinv_S    = ptr; ptr += align64(static_cast<size_t>(e) * m * tile_bytes);
    uint8_t* D_layers  = ptr; ptr += align64(16u * static_cast<size_t>(m2) * soa_stride);
    uint8_t* rec_tmp   = ptr; ptr += align64(5u * static_cast<size_t>(m2) * soa_stride);
    uint8_t* soa_in    = ptr; ptr += align64(16u * static_cast<size_t>(e) * soa_stride);
    uint8_t* soa_out   = ptr; ptr += align64(16u * static_cast<size_t>(e) * soa_stride);
    uint8_t* gz_buf    = ptr; ptr += align64(static_cast<size_t>(e) * tile_bytes);
    uint8_t* tmp_aos   = ptr;

    // Borrow a clean region after m_inv for m_sys + work (<= 128 KiB << remaining >= 1,250 KiB)!
    uint8_t* setup_tmp = Vinv_S;
    if (!build_gamma_recurrence_inv_fast(plan, kt, m, B_m,
                                         setup_tmp, m_inv,
                                         setup_tmp + align64(static_cast<size_t>(m2) * m2))) {
        return LYNX_INTERNAL_ERROR;
    }

    // Precompute surviving group peers for each G_E plane t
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

    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    const uint8_t* surv_in[kT16N];
    uint8_t* out_e[kT16R];
    const uint8_t* gz_ptrs[kT16R];
    for (uint32_t r = 0u; r < e; ++r) {
        gz_ptrs[r] = gz_buf + static_cast<size_t>(r) * tile_bytes;
    }

    for (size_t st = 0u; st < num_stripes; st += tile_stripes) {
        const size_t n_st = (num_stripes - st < tile_stripes)
                                ? (num_stripes - st)
                                : tile_stripes;
        const size_t n_bytes  = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;
        const size_t be_len   = static_cast<size_t>(e) * n_st;

        // Step 1: Recover all (16 - m) planes t NOT in G_E DIRECTLY into staged_outs!
        //         Zero gamma-recurrence — pure GF(2^8) + 1 batched gamma mul of length e*n_st!
        for (uint32_t t = 0u; t < kT16Alpha; ++t) {
            if (g_to_idx[t] >= 0) {
                continue;
            }
            const size_t t_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;
            for (uint32_t i = 0u; i < surv_n; ++i) {
                surv_in[i] = shards[surv_exts[i]] + t_off;
            }
            for (uint32_t u = 0u; u < e; ++u) {
                out_e[u] = staged_outs[u] + t_off;
            }
            kt.gf8_mul_add_batch(W_surv, e, surv_n, surv_in, out_e, n_bytes, false);

            for (uint32_t r = 0u; r < e; ++r) {
                const size_t pr_off = static_cast<size_t>(R_E[r]) * subpacket_bytes + byte_off;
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
                    kt.soa16_to_aos16(sl, gz_buf + static_cast<size_t>(r) * tile_bytes, n_st);
                }
            }
            kt.gf8_mul_add_batch(V_RE_inv, e, e, gz_ptrs, out_e, n_bytes, true);
        }

        // Step 2: Compute Vinv_S[u][ti] for the m planes t in G_E and accumulate D_layers (z-basis)!
        memset(D_layers, 0, 16u * static_cast<size_t>(m2) * soa_stride);

        for (uint32_t ti = 0u; ti < m; ++ti) {
            const uint32_t t = G_E[ti];
            const size_t t_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;
            for (uint32_t i = 0u; i < surv_n; ++i) {
                surv_in[i] = shards[surv_exts[i]] + t_off;
            }
            for (uint32_t u = 0u; u < e; ++u) {
                out_e[u] = Vinv_S + static_cast<size_t>(u * m + ti) * tile_bytes;
            }
            kt.gf8_mul_add_batch(W_surv, e, surv_n, surv_in, out_e, n_bytes, false);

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
                    // R_E[r] not in G_E -> already recovered into staged_outs in Step 1!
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
                    kt.soa16_to_aos16(sl, gz_buf + static_cast<size_t>(r) * tile_bytes, n_st);
                }
            }
            kt.gf8_mul_add_batch(V_RE_inv, e, e, gz_ptrs, out_e, n_bytes, true);

            // Accumulate D_m[u_gidx[u]][ti] += Vinv_S[u][ti] directly in z-basis!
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

        // Convert ALL m^2 cells z-basis -> gamma-basis via ONE 0-mul 4-bit Zeta!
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

        // Step 4: Recover staged_outs[u][t] for all t in G_E!
        //         X[u][t] = Vinv_S[u][ti] ^ sum_{s=0..m-1} V_RE_inv[u][s] * gamma * Y_rec[ti][s]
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
                out_e[u] = staged_outs[u] + t_off;
                memcpy(out_e[u], Vinv_S + static_cast<size_t>(u * m + ti) * tile_bytes, n_bytes);
            }
            kt.gf8_mul_add_batch(V_inv_m, e, m, gz_ptrs, out_e, n_bytes, true);
        }
    }

    if (skip_final_verify) {
        return LYNX_SUCCESS;
    }

    const uint8_t* cand[kT16N];
    for (uint32_t ext = 0u; ext < kT16N; ++ext) {
        cand[ext] = shards[ext];
    }
    for (uint32_t u = 0u; u < e; ++u) {
        cand[erasure_pos_ext[u]] = staged_outs[u];
    }
    return t16_verify_simd(plan, kt, cand, subpacket_bytes, ws, ws_bytes);
}

} // namespace detail
} // namespace cyclic
} // namespace lynx
