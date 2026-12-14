// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Track C1 7-ISA SIMD Backend for Profile 230 (LYNX_PROFILE_TRANSPOSE_FLAT_T16).
//
// Strictly BASELINE TU (literal 0 SIMD, 0 .init_array, 0 COMDAT/weak FUNC):
// - AoS E_16 addition (kt.xor_acc) and GF(2^8) scalar scaling V*X (kt.gf8_matvec /
//   kt.gf8_muladd_4way) run directly on 512-byte (32-stripe) untransposed plane tiles.
// - Constant E_16 multiplications, gamma multiplications, and the gamma^16 recurrence
//   solver run over 16-lane SoA tiles via kt.gf8_matvec / kt.xor_diff / kt.gf8_muladd.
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

static constexpr size_t kT16TileStripes = 32u;
static constexpr size_t kT16TileBytes   = kT16TileStripes * kT16SymbolBytes; // 512 B
static constexpr size_t kT16SoaStride   = 64u;                                // 64 B aligned
static constexpr size_t kT16VerStripes  = 4u;
static constexpr size_t kT16VerBytes    = kT16VerStripes * kT16SymbolBytes;   // 64 B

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

void aos_to_soa(const uint8_t* aos, uint8_t* soa, size_t n_stripes, size_t soa_stride) noexcept {
    for (size_t s = 0u; s < n_stripes; ++s) {
        const uint8_t* src = aos + s * kT16SymbolBytes;
        for (uint32_t k = 0u; k < 16u; ++k) {
            soa[static_cast<size_t>(k) * soa_stride + s] = src[k];
        }
    }
}

void soa_to_aos(const uint8_t* soa, uint8_t* aos, size_t n_stripes, size_t soa_stride) noexcept {
    for (size_t s = 0u; s < n_stripes; ++s) {
        uint8_t* dst = aos + s * kT16SymbolBytes;
        for (uint32_t k = 0u; k < 16u; ++k) {
            dst[k] = soa[static_cast<size_t>(k) * soa_stride + s];
        }
    }
}

// dst = gamma * src over `n_stripes` AoS E_16 elements (dst may alias src).
void e16_mul_gamma_aos(const lynx_internal::KernelTable& kt,
                       const uint8_t*                    src,
                       uint8_t*                          dst,
                       size_t                            n_stripes,
                       uint8_t*                          soa_in,
                       uint8_t*                          soa_out,
                       size_t                            soa_stride) noexcept {
    aos_to_soa(src, soa_in, n_stripes, soa_stride);
    const uint8_t* top = soa_in + 15u * soa_stride;
    // gamma * a = a ^ mul_z(a), where mul_z shifts up and adds (0x06, 1, 0, 1) * a[15]
    memcpy(soa_out, soa_in, n_stripes);
    kt.gf8_muladd(soa_out, top, kE16Const, n_stripes);

    kt.xor_diff(soa_in + 1u * soa_stride, soa_in + 0u * soa_stride,
                soa_out + 1u * soa_stride, n_stripes);
    kt.xor_acc(soa_out + 1u * soa_stride, top, n_stripes);

    kt.xor_diff(soa_in + 2u * soa_stride, soa_in + 1u * soa_stride,
                soa_out + 2u * soa_stride, n_stripes);

    kt.xor_diff(soa_in + 3u * soa_stride, soa_in + 2u * soa_stride,
                soa_out + 3u * soa_stride, n_stripes);
    kt.xor_acc(soa_out + 3u * soa_stride, top, n_stripes);

    for (uint32_t k = 4u; k < 16u; ++k) {
        kt.xor_diff(soa_in + static_cast<size_t>(k) * soa_stride,
                    soa_in + static_cast<size_t>(k - 1u) * soa_stride,
                    soa_out + static_cast<size_t>(k) * soa_stride,
                    n_stripes);
    }
    soa_to_aos(soa_out, dst, n_stripes, soa_stride);
}

// dst = C * src over `n_stripes` AoS E_16 elements (dst may alias src).
void e16_mul_const_aos(const lynx_internal::KernelTable& kt,
                       const uint8_t                     mat_c[256],
                       const uint8_t*                    src,
                       uint8_t*                          dst,
                       size_t                            n_stripes,
                       uint8_t*                          soa_in,
                       uint8_t*                          soa_out,
                       size_t                            soa_stride) noexcept {
    aos_to_soa(src, soa_in, n_stripes, soa_stride);
    const uint8_t* in_p[16];
    uint8_t* out_p[16];
    for (uint32_t k = 0u; k < 16u; ++k) {
        in_p[k]  = soa_in  + static_cast<size_t>(k) * soa_stride;
        out_p[k] = soa_out + static_cast<size_t>(k) * soa_stride;
    }
    kt.gf8_matvec(mat_c, 16u, 16u, in_p, out_p, n_stripes, false);
    soa_to_aos(soa_out, dst, n_stripes, soa_stride);
}

// dst ^= C * src over `n_stripes` AoS E_16 elements.
void e16_muladd_const_aos(const lynx_internal::KernelTable& kt,
                          const uint8_t                     mat_c[256],
                          const uint8_t*                    src,
                          uint8_t*                          dst,
                          size_t                            n_stripes,
                          uint8_t*                          soa_in,
                          uint8_t*                          soa_out,
                          uint8_t*                          tmp_aos,
                          size_t                            soa_stride) noexcept {
    e16_mul_const_aos(kt, mat_c, src, tmp_aos, n_stripes, soa_in, soa_out, soa_stride);
    kt.xor_acc(dst, tmp_aos, n_stripes * kT16SymbolBytes);
}

void gf8_lincomb_aos(const lynx_internal::KernelTable& kt,
                     uint8_t*                          dst,
                     const uint8_t* const*             srcs,
                     const uint8_t*                    coeffs,
                     uint32_t                          count,
                     size_t                            bytes) noexcept {
    uint32_t i = 0u;
    while (i + 4u <= count) {
        kt.gf8_muladd_4way(dst,
                           srcs[i],      coeffs[i],
                           srcs[i + 1u], coeffs[i + 1u],
                           srcs[i + 2u], coeffs[i + 2u],
                           srcs[i + 3u], coeffs[i + 3u],
                           bytes);
        i += 4u;
    }
    if (i + 2u <= count) {
        kt.gf8_muladd_2way(dst,
                           srcs[i],      coeffs[i],
                           srcs[i + 1u], coeffs[i + 1u],
                           bytes);
        i += 2u;
    }
    if (i < count) {
        if (coeffs[i] == 1u) {
            kt.xor_acc(dst, srcs[i], bytes);
        } else {
            kt.gf8_muladd(dst, srcs[i], coeffs[i], bytes);
        }
    }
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

void apply_T_scalar(uint32_t dim, const uint8_t* B, const uint8_t* W, uint8_t* out) noexcept {
    memset(out, 0, static_cast<size_t>(dim) * dim);
    for (uint32_t u = 0u; u < dim; ++u) {
        const uint8_t* b_row = B + static_cast<size_t>(u) * dim;
        uint8_t* o_row = out + static_cast<size_t>(u) * dim;
        for (uint32_t t = 0u; t < dim; ++t) {
            const uint8_t b_ut = b_row[t];
            if (b_ut == 0u) {
                continue;
            }
            for (uint32_t v = 0u; v < dim; ++v) {
                const uint8_t w_vt = W[static_cast<size_t>(v) * dim + t];
                if (w_vt != 0u) {
                    o_row[v] = static_cast<uint8_t>(o_row[v] ^ gf8_mul(b_ut, w_vt));
                }
            }
        }
    }
}

bool build_gamma_recurrence_inv_simd(const FlatT16Plan& plan,
                                     uint32_t           dim,
                                     const uint8_t*     B,
                                     uint8_t*           m_sys,
                                     uint8_t*           m_inv,
                                     uint8_t*           work) noexcept {
    const uint32_t dim2 = dim * dim;
    uint8_t W[256];
    uint8_t TW[256];
    uint8_t H_cur[256];
    uint8_t TH[256];

    for (uint32_t basis_idx = 0u; basis_idx < dim2; ++basis_idx) {
        memset(W, 0, dim2);
        W[basis_idx] = 1u;
        apply_T_scalar(dim, B, W, TW);

        const uint8_t c0 = plan.c_min[0];
        for (uint32_t idx = 0u; idx < dim2; ++idx) {
            H_cur[idx] = gf8_mul(c0, TW[idx]);
        }
        for (uint32_t j = 1u; j < 16u; ++j) {
            apply_T_scalar(dim, B, H_cur, TH);
            const uint8_t cj = plan.c_min[j];
            for (uint32_t idx = 0u; idx < dim2; ++idx) {
                H_cur[idx] = static_cast<uint8_t>(TH[idx] ^ gf8_mul(cj, TW[idx]));
            }
        }
        for (uint32_t idx = 0u; idx < dim2; ++idx) {
            m_sys[static_cast<size_t>(idx) * dim2 + basis_idx] =
                static_cast<uint8_t>(H_cur[idx] ^ W[idx]);
        }
    }
    return gf8_mat_inv(m_sys, m_inv, dim2, work);
}

// Vectorized apply_T over `n_stripes` parallel GF(2^8) lanes:
// out[u * dim + v] = sum_t B[u * dim + t] * W[v * dim + t].
// Each entry is a strip at `base + idx * soa_stride`.
void apply_T_strip(const lynx_internal::KernelTable& kt,
                   uint32_t                          dim,
                   const uint8_t*                    B,
                   const uint8_t*                    W_strips,
                   uint8_t*                          out_strips,
                   size_t                            n_stripes,
                   size_t                            soa_stride) noexcept {
    const uint8_t* in_v[16];
    uint8_t* out_v[16];
    for (uint32_t v = 0u; v < dim; ++v) {
        for (uint32_t t = 0u; t < dim; ++t) {
            in_v[t] = W_strips + static_cast<size_t>(v * dim + t) * soa_stride;
        }
        for (uint32_t u = 0u; u < dim; ++u) {
            out_v[u] = out_strips + static_cast<size_t>(u * dim + v) * soa_stride;
        }
        kt.gf8_matvec(B, dim, dim, in_v, out_v, n_stripes, false);
    }
}

// Solve gamma^16 recurrence across `n_stripes` parallel stripes using A1 KernelTable!
// `D_gamma` is `16 * dim2` strips of stride `soa_stride` (D_gamma[(j * dim2 + idx) * soa_stride]).
// `Y_layers` is `16 * dim2` strips of stride `soa_stride`.
// `rec_tmp` is `5 * 256` strips of stride `soa_stride`.
// Writes `Y_out` as `dim2` AoS tiles of `kT16TileBytes` stride!
void solve_gamma_recurrence_tile(const FlatT16Plan&                plan,
                                 const lynx_internal::KernelTable& kt,
                                 uint32_t                          dim,
                                 const uint8_t*                    B,
                                 const uint8_t*                    m_inv,
                                 const uint8_t*                    D_gamma,
                                 uint8_t*                          Y_layers,
                                 uint8_t*                          rec_tmp,
                                 uint8_t*                          soa_in,
                                 uint8_t*                          soa_out,
                                 uint8_t*                          Y_out_aos,
                                 size_t                            n_stripes) noexcept {
    const uint32_t dim2 = dim * dim;
    const size_t dim2_bytes = static_cast<size_t>(dim2) * kT16SoaStride;

    uint8_t* P_cur   = rec_tmp + 0u * 256u * kT16SoaStride;
    uint8_t* TP      = rec_tmp + 1u * 256u * kT16SoaStride;
    uint8_t* Y_last  = rec_tmp + 2u * 256u * kT16SoaStride;
    uint8_t* TY_last = rec_tmp + 3u * 256u * kT16SoaStride;
    uint8_t* TY_prev = rec_tmp + 4u * 256u * kT16SoaStride;

    for (uint32_t idx = 0u; idx < dim2; ++idx) {
        memcpy(P_cur + static_cast<size_t>(idx) * kT16SoaStride,
               D_gamma + static_cast<size_t>(idx) * kT16SoaStride,
               n_stripes);
    }
    for (uint32_t j = 1u; j < 16u; ++j) {
        apply_T_strip(kt, dim, B, P_cur, TP, n_stripes, kT16SoaStride);
        const uint8_t* Dj = D_gamma + static_cast<size_t>(j) * dim2_bytes;
        for (uint32_t idx = 0u; idx < dim2; ++idx) {
            kt.xor_diff(Dj + static_cast<size_t>(idx) * kT16SoaStride,
                        TP + static_cast<size_t>(idx) * kT16SoaStride,
                        P_cur + static_cast<size_t>(idx) * kT16SoaStride,
                        n_stripes);
        }
    }

    // Y_last = m_inv * P_cur (single batched dim2 x dim2 GF8 matvec!)
    const uint8_t* p_ptrs[256];
    uint8_t* y_last_ptrs[256];
    for (uint32_t i = 0u; i < dim2; ++i) {
        p_ptrs[i]      = P_cur  + static_cast<size_t>(i) * kT16SoaStride;
        y_last_ptrs[i] = Y_last + static_cast<size_t>(i) * kT16SoaStride;
    }
    kt.gf8_matvec(m_inv, dim2, dim2, p_ptrs, y_last_ptrs, n_stripes, false);

    apply_T_strip(kt, dim, B, Y_last, TY_last, n_stripes, kT16SoaStride);

    // Layer 0
    {
        const uint8_t c0 = plan.c_min[0];
        uint8_t* Y0 = Y_layers;
        for (uint32_t idx = 0u; idx < dim2; ++idx) {
            uint8_t* dst = Y0 + static_cast<size_t>(idx) * kT16SoaStride;
            memcpy(dst, D_gamma + static_cast<size_t>(idx) * kT16SoaStride, n_stripes);
            if (c0 != 0u) {
                kt.gf8_muladd(dst, TY_last + static_cast<size_t>(idx) * kT16SoaStride, c0, n_stripes);
            }
        }
    }

    // Layers 1..14
    for (uint32_t j = 1u; j < 15u; ++j) {
        apply_T_strip(kt, dim, B,
                      Y_layers + static_cast<size_t>(j - 1u) * dim2_bytes,
                      TY_prev, n_stripes, kT16SoaStride);
        const uint8_t* Dj = D_gamma + static_cast<size_t>(j) * dim2_bytes;
        uint8_t* Yj = Y_layers + static_cast<size_t>(j) * dim2_bytes;
        const uint8_t cj = plan.c_min[j];
        for (uint32_t idx = 0u; idx < dim2; ++idx) {
            uint8_t* dst = Yj + static_cast<size_t>(idx) * kT16SoaStride;
            kt.xor_diff(Dj + static_cast<size_t>(idx) * kT16SoaStride,
                        TY_prev + static_cast<size_t>(idx) * kT16SoaStride,
                        dst, n_stripes);
            if (cj != 0u) {
                kt.gf8_muladd(dst, TY_last + static_cast<size_t>(idx) * kT16SoaStride, cj, n_stripes);
            }
        }
    }

    // Layer 15 = Y_last
    {
        uint8_t* Y15 = Y_layers + 15u * dim2_bytes;
        for (uint32_t idx = 0u; idx < dim2; ++idx) {
            memcpy(Y15 + static_cast<size_t>(idx) * kT16SoaStride,
                   Y_last + static_cast<size_t>(idx) * kT16SoaStride,
                   n_stripes);
        }
    }

    // Convert gamma-power basis -> E_16 standard basis via 16x16 GF8 matvec!
    uint8_t g_mat[256];
    for (uint32_t row = 0u; row < 16u; ++row) {
        for (uint32_t col = 0u; col < 16u; ++col) {
            g_mat[row * 16u + col] = plan.gamma_pows[col].c[row];
        }
    }
    const uint8_t* gb_in[16];
    uint8_t* eb_out[16];
    for (uint32_t k = 0u; k < 16u; ++k) {
        eb_out[k] = soa_out + static_cast<size_t>(k) * kT16SoaStride;
    }
    for (uint32_t idx = 0u; idx < dim2; ++idx) {
        for (uint32_t j = 0u; j < 16u; ++j) {
            gb_in[j] = Y_layers + static_cast<size_t>(j) * dim2_bytes +
                       static_cast<size_t>(idx) * kT16SoaStride;
        }
        (void)soa_in;
        kt.gf8_matvec(g_mat, 16u, 16u, gb_in, eb_out, n_stripes, false);
        soa_to_aos(soa_out, Y_out_aos + static_cast<size_t>(idx) * kT16TileBytes,
                   n_stripes, kT16SoaStride);
    }
}

} // namespace

size_t t16_simd_encode_ws_bytes() noexcept {
    // Cp[256] + Y0[256] + Y[256] + tmp[2] tiles of 512 B + 2 SoA buffers of 16 * 64 B.
    return align64(3u * 256u * kT16TileBytes) +
           align64(2u * kT16TileBytes) +
           align64(2u * 16u * kT16SoaStride);
}

size_t t16_simd_verify_ws_bytes() noexcept {
    return align64(64u);
}

size_t t16_simd_repair_ws_bytes() noexcept {
    return t16_simd_decode_ws_bytes();
}

size_t t16_simd_decode_ws_bytes() noexcept {
    return align64(3u * 256u * 256u) +              // m_sys, m_inv, work256 (192 KiB)
           align64(256u * kT16TileBytes) +          // S_known (128 KiB)
           align64(256u * kT16TileBytes) +          // VE_inv_S (128 KiB)
           align64(256u * kT16TileBytes) +          // X_rec (128 KiB)
           align64(256u * kT16TileBytes) +          // Y_rec (128 KiB)
           align64(39u * kT16TileBytes) +           // UX_Q_on_T[13][3] (19.5 KiB)
           align64(16u * 256u * kT16SoaStride) +    // D_gamma (256 KiB)
           align64(16u * 256u * kT16SoaStride) +    // Y_layers (256 KiB)
           align64(5u * 256u * kT16SoaStride) +     // rec_tmp (80 KiB)
           align64(4u * kT16TileBytes) +            // tile_tmp (2 KiB)
           align64(3u * 16u * kT16SoaStride);       // soa_scratch (3 KiB)
}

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

    uint8_t* ptr = static_cast<uint8_t*>(ws);
    uint8_t* Cp       = ptr; ptr += align64(256u * kT16TileBytes);
    uint8_t* Y0       = ptr; ptr += align64(256u * kT16TileBytes);
    uint8_t* Y        = ptr; ptr += align64(256u * kT16TileBytes);
    uint8_t* tmp_aos  = ptr; ptr += align64(2u * kT16TileBytes);
    uint8_t* soa_in   = ptr; ptr += align64(16u * kT16SoaStride);
    uint8_t* soa_out  = ptr;

    // Row-major 16 x 64 data Cauchy submatrix V_data[p][d] = plan.V[p][16 + d].
    uint8_t V_data[16u * 64u];
    for (uint32_t p = 0u; p < kT16R; ++p) {
        for (uint32_t d = 0u; d < kT16K; ++d) {
            V_data[p * kT16K + d] = plan.V[p][kT16R + d];
        }
    }
    uint8_t mat_inv_1g2[256];
    build_e16_mul_matrix(plan.inv_one_plus_g2, mat_inv_1g2);

    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    const uint8_t* data_in[kT16K];
    uint8_t* cp_out[kT16R];

    for (size_t st = 0u; st < num_stripes; st += kT16TileStripes) {
        const size_t n_st = (num_stripes - st < kT16TileStripes)
                                ? (num_stripes - st)
                                : kT16TileStripes;
        const size_t n_bytes = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;

        // Step 1: Cp[p][t] = sum_{d=0..63} V[p][16+d] * D[d][t] via batched 16x64 gf8_matvec!
        for (uint32_t t = 0u; t < kT16Alpha; ++t) {
            const size_t plane_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;
            for (uint32_t d = 0u; d < kT16K; ++d) {
                data_in[d] = data_shards[d] + plane_off;
            }
            for (uint32_t p = 0u; p < kT16R; ++p) {
                cp_out[p] = Cp + static_cast<size_t>(p * kT16Alpha + t) * kT16TileBytes;
            }
            kt.gf8_matvec(V_data, kT16R, kT16K, data_in, cp_out, n_bytes, false);
        }

        // Step 2: Y0[g][t] = Cp[g][t] ^ sum_{m=0..3} D[g + 16*m][t]
        for (uint32_t g = 0u; g < kT16Alpha; ++g) {
            for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                const size_t plane_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;
                uint8_t* dst = Y0 + static_cast<size_t>(g * kT16Alpha + t) * kT16TileBytes;
                memcpy(dst, Cp + static_cast<size_t>(g * kT16Alpha + t) * kT16TileBytes, n_bytes);
                for (uint32_t m = 0u; m < 4u; ++m) {
                    kt.xor_acc(dst, data_shards[g + 16u * m] + plane_off, n_bytes);
                }
            }
        }

        // Step 3: Y[g][t] = (Y0[g][t] ^ gamma * Y0[t][g]) * (1 + gamma^2)^(-1)
        for (uint32_t g = 0u; g < kT16Alpha; ++g) {
            for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                const uint8_t* y0_tg = Y0 + static_cast<size_t>(t * kT16Alpha + g) * kT16TileBytes;
                const uint8_t* y0_gt = Y0 + static_cast<size_t>(g * kT16Alpha + t) * kT16TileBytes;
                e16_mul_gamma_aos(kt, y0_tg, tmp_aos, n_st, soa_in, soa_out, kT16SoaStride);
                kt.xor_acc(tmp_aos, y0_gt, n_bytes);
                uint8_t* y_gt = Y + static_cast<size_t>(g * kT16Alpha + t) * kT16TileBytes;
                e16_mul_const_aos(kt, mat_inv_1g2, tmp_aos, y_gt, n_st, soa_in, soa_out, kT16SoaStride);
            }
        }

        // Step 4: P[p][t] = Cp[p][t] ^ gamma * Y[t][p]
        for (uint32_t p = 0u; p < kT16R; ++p) {
            uint8_t* ps = parity_shards[p];
            for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                const uint8_t* y_tp = Y + static_cast<size_t>(t * kT16Alpha + p) * kT16TileBytes;
                e16_mul_gamma_aos(kt, y_tp, tmp_aos, n_st, soa_in, soa_out, kT16SoaStride);
                kt.xor_diff(Cp + static_cast<size_t>(p * kT16Alpha + t) * kT16TileBytes,
                            tmp_aos,
                            ps + static_cast<size_t>(t) * subpacket_bytes + byte_off,
                            n_bytes);
            }
        }
    }
    return LYNX_SUCCESS;
}

LynxResult t16_verify_simd(const FlatT16Plan&                plan,
                           const lynx_internal::KernelTable& kt,
                           const uint8_t* const*             shards,
                           size_t                            subpacket_bytes) noexcept {
    // 4-stripe (64 B = 1 full ZMM) AoS tiles on stack (~18 KiB total).
    alignas(64) uint8_t UX[256u * kT16VerBytes];
    alignas(64) uint8_t acc[16u * kT16VerBytes];
    alignas(64) uint8_t tmp[kT16VerBytes];
    alignas(64) uint8_t soa_in[16u * 16u];
    alignas(64) uint8_t soa_out[16u * 16u];

    uint8_t V_ext[16u * 80u];
    for (uint32_t p = 0u; p < kT16R; ++p) {
        for (uint32_t c = 0u; c < kT16N; ++c) {
            V_ext[p * kT16N + t16_alg_to_ext(c)] = plan.V[p][c];
        }
    }

    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    const uint8_t* in_ext[kT16N];
    uint8_t* acc_ptrs[kT16R];
    for (uint32_t p = 0u; p < kT16R; ++p) {
        acc_ptrs[p] = acc + static_cast<size_t>(p) * kT16VerBytes;
    }

    for (size_t st = 0u; st < num_stripes; st += kT16VerStripes) {
        const size_t n_st = (num_stripes - st < kT16VerStripes) ? (num_stripes - st) : kT16VerStripes;
        const size_t n_bytes = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;

        for (uint32_t g = 0u; g < kT16Alpha; ++g) {
            for (uint32_t p = 0u; p < kT16Alpha; ++p) {
                uint8_t* dst = UX + static_cast<size_t>(g * kT16Alpha + p) * kT16VerBytes;
                const size_t p_off = static_cast<size_t>(p) * subpacket_bytes + byte_off;
                memcpy(dst, shards[t16_alg_to_ext(g)] + p_off, n_bytes);
                for (uint32_t m = 1u; m < 5u; ++m) {
                    kt.xor_acc(dst, shards[t16_alg_to_ext(g + 16u * m)] + p_off, n_bytes);
                }
            }
        }

        for (uint32_t t = 0u; t < kT16Alpha; ++t) {
            const size_t t_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;
            for (uint32_t ext = 0u; ext < kT16N; ++ext) {
                in_ext[ext] = shards[ext] + t_off;
            }
            kt.gf8_matvec(V_ext, kT16R, kT16N, in_ext, acc_ptrs, n_bytes, false);
            for (uint32_t p = 0u; p < kT16R; ++p) {
                e16_mul_gamma_aos(kt,
                                  UX + static_cast<size_t>(t * kT16Alpha + p) * kT16VerBytes,
                                  tmp, n_st, soa_in, soa_out, 16u);
                kt.xor_acc(acc_ptrs[p], tmp, n_bytes);
                uint8_t or_all = 0u;
                for (size_t i = 0u; i < n_bytes; ++i) {
                    or_all = static_cast<uint8_t>(or_all | acc_ptrs[p][i]);
                }
                if (or_all != 0u) {
                    return LYNX_INTEGRITY_FAILURE;
                }
            }
        }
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
    const size_t req = t16_simd_repair_ws_bytes();
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const uint32_t f_alg = t16_ext_to_alg(target_ext);
    const uint32_t g = f_alg % kT16Alpha;

    // 4 same-group peers (16 planes each) + 75 foreign helpers (1 plane each) = 139 planes!
    const uint32_t planes_read = 4u * kT16Alpha + 75u;

    uint8_t* ptr = static_cast<uint8_t*>(ws);
    uint8_t* rhs_buf  = ptr; ptr += align64(16u * kT16TileBytes);
    uint8_t* x_fg_buf = ptr; ptr += align64(kT16TileBytes);
    uint8_t* tmp_aos  = ptr; ptr += align64(2u * kT16TileBytes);
    uint8_t* soa_in   = ptr; ptr += align64(16u * kT16SoaStride);
    uint8_t* soa_out  = ptr;

    uint8_t mat_diag_inv[256];
    uint8_t mat_gamma_inv[256];
    build_e16_mul_matrix(plan.single_diag_inv[f_alg], mat_diag_inv);
    build_e16_mul_matrix(plan.gamma_inv, mat_gamma_inv);

    // Compact 16 x 79 matrix V_h[p][hi] for all c != f_alg
    uint8_t V_h[16u * 79u];
    uint32_t h_exts[79];
    uint32_t h_cnt = 0u;
    for (uint32_t c = 0u; c < kT16N; ++c) {
        if (c == f_alg) {
            continue;
        }
        h_exts[h_cnt] = t16_alg_to_ext(c);
        for (uint32_t p = 0u; p < kT16R; ++p) {
            V_h[p * 79u + h_cnt] = plan.V[p][c];
        }
        ++h_cnt;
    }

    uint8_t* rhs_ptrs[16];
    for (uint32_t p = 0u; p < 16u; ++p) {
        rhs_ptrs[p] = rhs_buf + static_cast<size_t>(p) * kT16TileBytes;
    }
    const uint8_t* in_g[79];
    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;

    for (size_t st = 0u; st < num_stripes; st += kT16TileStripes) {
        const size_t n_st = (num_stripes - st < kT16TileStripes)
                                ? (num_stripes - st)
                                : kT16TileStripes;
        const size_t n_bytes = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;

        for (uint32_t hi = 0u; hi < 79u; ++hi) {
            in_g[hi] = helper_planes[h_exts[hi]][g] + byte_off;
        }
        kt.gf8_matvec(V_h, 16u, 79u, in_g, rhs_ptrs, n_bytes, false);

        for (uint32_t p = 0u; p < kT16Alpha; ++p) {
            memset(tmp_aos, 0, n_bytes);
            for (uint32_t m = 0u; m < 5u; ++m) {
                const uint32_t c = g + 16u * m;
                if (c != f_alg) {
                    kt.xor_acc(tmp_aos, helper_planes[t16_alg_to_ext(c)][p] + byte_off, n_bytes);
                }
            }
            e16_mul_gamma_aos(kt, tmp_aos, tmp_aos + kT16TileBytes,
                              n_st, soa_in, soa_out, kT16SoaStride);
            kt.xor_acc(rhs_ptrs[p], tmp_aos + kT16TileBytes, n_bytes);
        }

        // Plane g: x_fg = rhs[g] * diag_inv
        e16_mul_const_aos(kt, mat_diag_inv, rhs_ptrs[g], x_fg_buf,
                          n_st, soa_in, soa_out, kT16SoaStride);
        memcpy(target_out + static_cast<size_t>(g) * subpacket_bytes + byte_off, x_fg_buf, n_bytes);

        // Planes p != g: x_fp = (rhs[p] ^ V[p][f_alg] * x_fg) * gamma_inv
        for (uint32_t p = 0u; p < kT16Alpha; ++p) {
            if (p == g) {
                continue;
            }
            const uint8_t vf = plan.V[p][f_alg];
            if (vf != 0u) {
                kt.gf8_muladd(rhs_ptrs[p], x_fg_buf, vf, n_bytes);
            }
            e16_mul_const_aos(kt, mat_gamma_inv, rhs_ptrs[p],
                              target_out + static_cast<size_t>(p) * subpacket_bytes + byte_off,
                              n_st, soa_in, soa_out, kT16SoaStride);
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

    // 8 same-group peers (16 planes each) + 70 foreign helpers (2 planes each) = 268 planes!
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

    uint8_t inv4_mats[4][4][256];
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t c = 0u; c < 4u; ++c) {
            build_e16_mul_matrix(inv4[r][c], inv4_mats[r][c]);
        }
    }
    uint8_t mat_gamma_inv[256];
    build_e16_mul_matrix(plan.gamma_inv, mat_gamma_inv);

    uint8_t V_h[16u * 78u];
    uint32_t h_exts[78];
    uint32_t h_cnt = 0u;
    for (uint32_t c = 0u; c < kT16N; ++c) {
        if (c == f1 || c == f2) {
            continue;
        }
        h_exts[h_cnt] = t16_alg_to_ext(c);
        for (uint32_t p = 0u; p < kT16R; ++p) {
            V_h[p * 78u + h_cnt] = plan.V[p][c];
        }
        ++h_cnt;
    }

    uint8_t* ptr = static_cast<uint8_t*>(ws);
    uint8_t* rhs1_buf = ptr; ptr += align64(16u * kT16TileBytes);
    uint8_t* rhs2_buf = ptr; ptr += align64(16u * kT16TileBytes);
    uint8_t* u_buf    = ptr; ptr += align64(4u * kT16TileBytes);
    uint8_t* tmp_aos  = ptr; ptr += align64(2u * kT16TileBytes);
    uint8_t* soa_in   = ptr; ptr += align64(16u * kT16SoaStride);
    uint8_t* soa_out  = ptr;

    uint8_t* rhs1_p[16];
    uint8_t* rhs2_p[16];
    for (uint32_t p = 0u; p < 16u; ++p) {
        rhs1_p[p] = rhs1_buf + static_cast<size_t>(p) * kT16TileBytes;
        rhs2_p[p] = rhs2_buf + static_cast<size_t>(p) * kT16TileBytes;
    }
    const uint8_t* in_g1[78];
    const uint8_t* in_g2[78];
    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;

    for (size_t st = 0u; st < num_stripes; st += kT16TileStripes) {
        const size_t n_st = (num_stripes - st < kT16TileStripes)
                                ? (num_stripes - st)
                                : kT16TileStripes;
        const size_t n_bytes = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;

        for (uint32_t hi = 0u; hi < 78u; ++hi) {
            in_g1[hi] = helper_planes[h_exts[hi]][g1] + byte_off;
            in_g2[hi] = helper_planes[h_exts[hi]][g2] + byte_off;
        }
        kt.gf8_matvec(V_h, 16u, 78u, in_g1, rhs1_p, n_bytes, false);
        kt.gf8_matvec(V_h, 16u, 78u, in_g2, rhs2_p, n_bytes, false);

        for (uint32_t p = 0u; p < kT16Alpha; ++p) {
            memset(tmp_aos, 0, n_bytes);
            for (uint32_t m = 0u; m < 5u; ++m) {
                const uint32_t c1 = g1 + 16u * m;
                if (c1 != f1) {
                    kt.xor_acc(tmp_aos, helper_planes[t16_alg_to_ext(c1)][p] + byte_off, n_bytes);
                }
            }
            e16_mul_gamma_aos(kt, tmp_aos, tmp_aos + kT16TileBytes,
                              n_st, soa_in, soa_out, kT16SoaStride);
            kt.xor_acc(rhs1_p[p], tmp_aos + kT16TileBytes, n_bytes);

            memset(tmp_aos, 0, n_bytes);
            for (uint32_t m = 0u; m < 5u; ++m) {
                const uint32_t c2 = g2 + 16u * m;
                if (c2 != f2) {
                    kt.xor_acc(tmp_aos, helper_planes[t16_alg_to_ext(c2)][p] + byte_off, n_bytes);
                }
            }
            e16_mul_gamma_aos(kt, tmp_aos, tmp_aos + kT16TileBytes,
                              n_st, soa_in, soa_out, kT16SoaStride);
            kt.xor_acc(rhs2_p[p], tmp_aos + kT16TileBytes, n_bytes);
        }

        const uint8_t* core_rhs[4] = {rhs1_p[g1], rhs1_p[g2], rhs2_p[g1], rhs2_p[g2]};
        for (uint32_t r = 0u; r < 4u; ++r) {
            uint8_t* ur = u_buf + static_cast<size_t>(r) * kT16TileBytes;
            memset(ur, 0, n_bytes);
            for (uint32_t c = 0u; c < 4u; ++c) {
                if (!e16_is_zero(inv4[r][c])) {
                    e16_muladd_const_aos(kt, inv4_mats[r][c], core_rhs[c], ur,
                                         n_st, soa_in, soa_out, tmp_aos, kT16SoaStride);
                }
            }
        }

        const uint8_t* u0 = u_buf + 0u * kT16TileBytes;
        const uint8_t* u1 = u_buf + 1u * kT16TileBytes;
        const uint8_t* u2 = u_buf + 2u * kT16TileBytes;
        const uint8_t* u3 = u_buf + 3u * kT16TileBytes;

        memcpy(target1_out + static_cast<size_t>(g1) * subpacket_bytes + byte_off, u0, n_bytes);
        memcpy(target2_out + static_cast<size_t>(g1) * subpacket_bytes + byte_off, u1, n_bytes);
        memcpy(target1_out + static_cast<size_t>(g2) * subpacket_bytes + byte_off, u2, n_bytes);
        memcpy(target2_out + static_cast<size_t>(g2) * subpacket_bytes + byte_off, u3, n_bytes);

        for (uint32_t p = 0u; p < kT16Alpha; ++p) {
            if (p == g1 || p == g2) {
                continue;
            }
            kt.gf8_muladd_2way(rhs1_p[p], u0, plan.V[p][f1], u1, plan.V[p][f2], n_bytes);
            kt.gf8_muladd_2way(rhs2_p[p], u2, plan.V[p][f1], u3, plan.V[p][f2], n_bytes);
            e16_mul_const_aos(kt, mat_gamma_inv, rhs1_p[p],
                              target1_out + static_cast<size_t>(p) * subpacket_bytes + byte_off,
                              n_st, soa_in, soa_out, kT16SoaStride);
            e16_mul_const_aos(kt, mat_gamma_inv, rhs2_p[p],
                              target2_out + static_cast<size_t>(p) * subpacket_bytes + byte_off,
                              n_st, soa_in, soa_out, kT16SoaStride);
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

    // 13 * 67 + 3 * 33 = 970 planes = 60.625S!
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

    uint8_t* ptr = static_cast<uint8_t*>(ws);
    uint8_t* m_sys     = ptr;
    uint8_t* m_inv     = m_sys + 256u * 256u;
    uint8_t* work256   = m_inv + 256u * 256u;
    ptr += align64(3u * 256u * 256u);
    uint8_t* S_kn_Q    = ptr; ptr += align64(256u * kT16TileBytes);
    uint8_t* Vinv_S    = ptr; ptr += align64(256u * kT16TileBytes);
    uint8_t* X_rec_EQ  = ptr; ptr += align64(256u * kT16TileBytes);
    uint8_t* Y_Q       = ptr; ptr += align64(256u * kT16TileBytes);
    uint8_t* UX_Q_on_T = ptr; ptr += align64(39u * kT16TileBytes);
    uint8_t* DQ_gb     = ptr; ptr += align64(16u * 256u * kT16SoaStride);
    uint8_t* Y_layers  = ptr; ptr += align64(16u * 256u * kT16SoaStride);
    uint8_t* rec_tmp   = ptr; ptr += align64(5u * 256u * kT16SoaStride);
    uint8_t* tile_tmp  = ptr; ptr += align64(4u * kT16TileBytes);
    uint8_t* soa_in    = ptr; ptr += align64(16u * kT16SoaStride);
    uint8_t* soa_out   = ptr; ptr += align64(16u * kT16SoaStride);
    uint8_t* soa_gb    = ptr;

    if (!build_gamma_recurrence_inv_simd(plan, 13u, B_Q, m_sys, m_inv, work256)) {
        return LYNX_INTERNAL_ERROR;
    }

    // Compact 13 x 67 known-helper V matrix for Q_list rows
    uint8_t V_Q_kn[13u * 67u];
    uint32_t kn_exts[67];
    uint32_t kn_cnt = 0u;
    for (uint32_t c = 0u; c < kT16N; ++c) {
        if (eq_idx[c] >= 0) {
            continue;
        }
        kn_exts[kn_cnt] = t16_alg_to_ext(c);
        for (uint32_t ri = 0u; ri < 13u; ++ri) {
            V_Q_kn[ri * 67u + kn_cnt] = plan.V[Q_list[ri]][c];
        }
        ++kn_cnt;
    }

    uint8_t gp_inv_flat[256];
    for (uint32_t j = 0u; j < 16u; ++j) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            gp_inv_flat[j * 16u + r] = plan.gp_inv[j][r];
        }
    }
    uint8_t mat_gamma_inv[256];
    build_e16_mul_matrix(plan.gamma_inv, mat_gamma_inv);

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

    const uint32_t fa_pe = static_cast<uint32_t>(eq_idx[fa]);
    const uint32_t fb_pe = static_cast<uint32_t>(eq_idx[fb]);
    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    const uint8_t* kn_in[67];
    uint8_t* sq_out[13];
    const uint8_t* sq_in[13];
    uint8_t* vs_out[13];
    const uint8_t* soa_in_p[16];
    uint8_t* soa_gb_p[16];
    for (uint32_t k = 0u; k < 16u; ++k) {
        soa_in_p[k] = soa_in + static_cast<size_t>(k) * kT16SoaStride;
        soa_gb_p[k] = soa_gb + static_cast<size_t>(k) * kT16SoaStride;
    }

    for (size_t st = 0u; st < num_stripes; st += kT16TileStripes) {
        const size_t n_st = (num_stripes - st < kT16TileStripes)
                                ? (num_stripes - st)
                                : kT16TileStripes;
        const size_t n_bytes = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;

        // 1. S_kn_Q[ri][ci] via 13x67 batched gf8_matvec + gamma * group-sum
        for (uint32_t ci = 0u; ci < 13u; ++ci) {
            const uint32_t q_pl = Q_list[ci];
            for (uint32_t ki = 0u; ki < 67u; ++ki) {
                kn_in[ki] = helper_planes[kn_exts[ki]][q_pl] + byte_off;
            }
            for (uint32_t ri = 0u; ri < 13u; ++ri) {
                sq_out[ri] = S_kn_Q + static_cast<size_t>(ri * 13u + ci) * kT16TileBytes;
            }
            kt.gf8_matvec(V_Q_kn, 13u, 67u, kn_in, sq_out, n_bytes, false);

            for (uint32_t ri = 0u; ri < 13u; ++ri) {
                const uint32_t p_row = Q_list[ri];
                memset(tile_tmp, 0, n_bytes);
                for (uint32_t m = 0u; m < 5u; ++m) {
                    const uint32_t c = q_pl + 16u * m;
                    if (eq_idx[c] < 0) {
                        kt.xor_acc(tile_tmp, helper_planes[t16_alg_to_ext(c)][p_row] + byte_off, n_bytes);
                    }
                }
                e16_mul_gamma_aos(kt, tile_tmp, tile_tmp + kT16TileBytes,
                                  n_st, soa_in, soa_out, kT16SoaStride);
                kt.xor_acc(sq_out[ri], tile_tmp + kT16TileBytes, n_bytes);
            }
        }

        // 2. Vinv_S[pe][ci] = sum_ri V_QE_inv[pe][ri] * S_kn_Q[ri][ci], and accumulate DQ_gb!
        for (uint32_t j = 0u; j < 16u; ++j) {
            for (uint32_t idx = 0u; idx < 169u; ++idx) {
                memset(DQ_gb + (static_cast<size_t>(j) * 169u + idx) * kT16SoaStride, 0, n_st);
            }
        }
        for (uint32_t ci = 0u; ci < 13u; ++ci) {
            for (uint32_t ri = 0u; ri < 13u; ++ri) {
                sq_in[ri] = S_kn_Q + static_cast<size_t>(ri * 13u + ci) * kT16TileBytes;
                vs_out[ri] = Vinv_S + static_cast<size_t>(ri * 13u + ci) * kT16TileBytes;
            }
            kt.gf8_matvec(V_QE_inv, 13u, 13u, sq_in, vs_out, n_bytes, false);
            for (uint32_t pe = 0u; pe < 13u; ++pe) {
                const uint32_t ge_pos = static_cast<uint32_t>(q_pos[E_Q[pe] % 16u]);
                aos_to_soa(vs_out[pe], soa_in, n_st, kT16SoaStride);
                kt.gf8_matvec(gp_inv_flat, 16u, 16u, soa_in_p, soa_gb_p, n_st, false);
                for (uint32_t j = 0u; j < 16u; ++j) {
                    kt.xor_acc(DQ_gb + (static_cast<size_t>(j) * 169u + ge_pos * 13u + ci) * kT16SoaStride,
                               soa_gb_p[j], n_st);
                }
            }
        }

        // 3. Solve gamma recurrence across `n_st` parallel stripes!
        solve_gamma_recurrence_tile(plan, kt, 13u, B_Q, m_inv, DQ_gb, Y_layers, rec_tmp,
                                    soa_in, soa_out, Y_Q, n_st);

        // 4. Reconstruct X_rec_EQ[pe][ci] on the 13 Q planes and store targets!
        for (uint32_t ci = 0u; ci < 13u; ++ci) {
            const uint32_t q_pl = Q_list[ci];
            // Compute gamma * Y_Q[ci][ri] into S_kn_Q[ri * 13 + 0] (reused as scratch!)
            const uint8_t* gy_in[13];
            uint8_t* x_out[13];
            for (uint32_t ri = 0u; ri < 13u; ++ri) {
                uint8_t* gy_slot = S_kn_Q + static_cast<size_t>(ri) * kT16TileBytes;
                e16_mul_gamma_aos(kt, Y_Q + static_cast<size_t>(ci * 13u + ri) * kT16TileBytes,
                                  gy_slot, n_st, soa_in, soa_out, kT16SoaStride);
                gy_in[ri] = gy_slot;
                x_out[ri] = X_rec_EQ + static_cast<size_t>(ri * 13u + ci) * kT16TileBytes;
                memcpy(x_out[ri], Vinv_S + static_cast<size_t>(ri * 13u + ci) * kT16TileBytes, n_bytes);
            }
            kt.gf8_matvec(V_QE_inv, 13u, 13u, gy_in, x_out, n_bytes, true);
            memcpy(target1_out + static_cast<size_t>(q_pl) * subpacket_bytes + byte_off,
                   x_out[fa_pe], n_bytes);
            memcpy(target2_out + static_cast<size_t>(q_pl) * subpacket_bytes + byte_off,
                   x_out[fb_pe], n_bytes);
        }

        // 5. UX_Q_on_T[qi][ti] = gamma_inv * sum_c V[T_set[ti]][c] * X_rec_Q[c][qi]
        const uint8_t* row_ptrs[kT16N];
        uint8_t row_coeffs[kT16N];
        for (uint32_t qi = 0u; qi < 13u; ++qi) {
            const uint32_t q_pl = Q_list[qi];
            for (uint32_t ti = 0u; ti < 3u; ++ti) {
                const uint32_t t_pl = T_set[ti];
                memset(tile_tmp, 0, n_bytes);
                uint32_t cnt = 0u;
                for (uint32_t c = 0u; c < kT16N; ++c) {
                    const uint8_t v = plan.V[t_pl][c];
                    if (v != 0u) {
                        row_ptrs[cnt] = (eq_idx[c] >= 0)
                            ? (X_rec_EQ + static_cast<size_t>(static_cast<uint32_t>(eq_idx[c]) * 13u + qi) * kT16TileBytes)
                            : (helper_planes[t16_alg_to_ext(c)][q_pl] + byte_off);
                        row_coeffs[cnt] = v;
                        ++cnt;
                    }
                }
                gf8_lincomb_aos(kt, tile_tmp, row_ptrs, row_coeffs, cnt, n_bytes);
                e16_mul_const_aos(kt, mat_gamma_inv, tile_tmp,
                                  UX_Q_on_T + static_cast<size_t>(qi * 3u + ti) * kT16TileBytes,
                                  n_st, soa_in, soa_out, kT16SoaStride);
            }
        }

        // 6. Recover the 3 T planes via annihilator polynomial p_eval!
        const uint32_t g_qpos = static_cast<uint32_t>(q_pos[g]);
        uint8_t* sum_ab = tile_tmp;
        uint8_t* rhs_p  = tile_tmp + kT16TileBytes;
        uint8_t* scratch_a = tile_tmp + 2u * kT16TileBytes;
        uint8_t* scratch_b = tile_tmp + 3u * kT16TileBytes;

        for (uint32_t ti = 0u; ti < 3u; ++ti) {
            const uint32_t t_pl = T_set[ti];
            memcpy(sum_ab, UX_Q_on_T + static_cast<size_t>(g_qpos * 3u + ti) * kT16TileBytes, n_bytes);
            for (uint32_t m = 0u; m < 5u; ++m) {
                const uint32_t c = g + 16u * m;
                if (c != fa && c != fb) {
                    kt.xor_acc(sum_ab, helper_planes[t16_alg_to_ext(c)][t_pl] + byte_off, n_bytes);
                }
            }

            memset(rhs_p, 0, n_bytes);
            for (uint32_t qi = 0u; qi < 13u; ++qi) {
                const uint32_t p_row = Q_list[qi];
                const uint32_t q_pl = Q_list[qi];
                memset(scratch_a, 0, n_bytes);
                for (uint32_t m = 0u; m < 5u; ++m) {
                    const uint32_t c = t_pl + 16u * m;
                    const uint8_t* src = (eq_idx[c] >= 0)
                        ? (X_rec_EQ + static_cast<size_t>(static_cast<uint32_t>(eq_idx[c]) * 13u + qi) * kT16TileBytes)
                        : (helper_planes[t16_alg_to_ext(c)][q_pl] + byte_off);
                    kt.xor_acc(scratch_a, src, n_bytes);
                }
                e16_mul_gamma_aos(kt, scratch_a, scratch_b, n_st, soa_in, soa_out, kT16SoaStride);
                if (p_eval[p_row] != 0u) {
                    kt.gf8_muladd(rhs_p, scratch_b, p_eval[p_row], n_bytes);
                }
            }
            for (uint32_t m = 0u; m < 5u; ++m) {
                const uint32_t c = g + 16u * m;
                if (c != fa && c != fb && p_eval[c] != 0u) {
                    kt.gf8_muladd(rhs_p, helper_planes[t16_alg_to_ext(c)][t_pl] + byte_off,
                                  p_eval[c], n_bytes);
                }
            }
            for (uint32_t r_grp = 0u; r_grp < 16u; ++r_grp) {
                if (r_grp == g) {
                    continue;
                }
                memset(scratch_a, 0, n_bytes);
                for (uint32_t m = 0u; m < 5u; ++m) {
                    const uint32_t c = r_grp + 16u * m;
                    if (is_omit_T[c] == 0u) {
                        const uint8_t* val = helper_planes[t16_alg_to_ext(c)][t_pl] + byte_off;
                        if (p_eval[c] != 0u) {
                            kt.gf8_muladd(rhs_p, val, p_eval[c], n_bytes);
                        }
                        kt.xor_acc(scratch_a, val, n_bytes);
                    }
                }
                if (in_T[r_grp] == 0u && p_eval[r_grp] != 0u) {
                    kt.xor_acc(scratch_a,
                               UX_Q_on_T + static_cast<size_t>(static_cast<uint32_t>(q_pos[r_grp]) * 3u + ti) * kT16TileBytes,
                               n_bytes);
                    kt.gf8_muladd(rhs_p, scratch_a, p_eval[r_grp], n_bytes);
                }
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

LynxResult t16_decode_erasures_staged_simd(const FlatT16Plan&                plan,
                                           const lynx_internal::KernelTable& kt,
                                           const uint8_t* const*             shards,
                                           const uint32_t*                   erasure_pos_ext,
                                           uint32_t                          erasure_count,
                                           size_t                            subpacket_bytes,
                                           uint8_t* const*                   staged_outs,
                                           void*                             ws,
                                           size_t                            ws_bytes) noexcept {
    if (erasure_count == 0u) {
        return t16_verify_simd(plan, kt, shards, subpacket_bytes);
    }
    if (erasure_count > kT16R) {
        return LYNX_UNCORRECTABLE;
    }
    const size_t req = t16_simd_decode_ws_bytes();
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    uint8_t is_orig_erased[kT16N];
    memset(is_orig_erased, 0, sizeof(is_orig_erased));
    uint32_t E_alg[kT16R];
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        const uint32_t alg = t16_ext_to_alg(erasure_pos_ext[i]);
        is_orig_erased[alg] = 1u;
        E_alg[i] = alg;
    }

    uint8_t is_in_E16[kT16N];
    memcpy(is_in_E16, is_orig_erased, sizeof(is_in_E16));
    uint32_t e_fill = erasure_count;
    for (uint32_t c = 0u; c < kT16N && e_fill < kT16R; ++c) {
        if (is_in_E16[c] == 0u) {
            is_in_E16[c] = 1u;
            E_alg[e_fill++] = c;
        }
    }

    uint8_t V_E[256];
    uint8_t V_E_inv[256];
    uint8_t work16[256];
    for (uint32_t r = 0u; r < kT16R; ++r) {
        for (uint32_t c = 0u; c < kT16R; ++c) {
            V_E[r * 16u + c] = plan.V[r][E_alg[c]];
        }
    }
    if (!gf8_mat_inv(V_E, V_E_inv, 16u, work16)) {
        return LYNX_INTERNAL_ERROR;
    }

    uint8_t B[256];
    memset(B, 0, sizeof(B));
    for (uint32_t pe = 0u; pe < kT16R; ++pe) {
        const uint32_t ge = E_alg[pe] % kT16Alpha;
        for (uint32_t cp = 0u; cp < kT16R; ++cp) {
            B[ge * 16u + cp] = static_cast<uint8_t>(B[ge * 16u + cp] ^ V_E_inv[pe * 16u + cp]);
        }
    }

    uint8_t* ptr = static_cast<uint8_t*>(ws);
    uint8_t* m_sys     = ptr;
    uint8_t* m_inv     = m_sys + 256u * 256u;
    uint8_t* work256   = m_inv + 256u * 256u;
    ptr += align64(3u * 256u * 256u);
    uint8_t* S_known   = ptr; ptr += align64(256u * kT16TileBytes);
    uint8_t* VE_inv_S  = ptr; ptr += align64(256u * kT16TileBytes);
    uint8_t* X_rec     = ptr; ptr += align64(256u * kT16TileBytes);
    uint8_t* Y_rec     = ptr; ptr += align64(256u * kT16TileBytes);
    ptr += align64(39u * kT16TileBytes); // unused UX_Q_on_T slot
    uint8_t* D_gamma   = ptr; ptr += align64(16u * 256u * kT16SoaStride);
    uint8_t* Y_layers  = ptr; ptr += align64(16u * 256u * kT16SoaStride);
    uint8_t* rec_tmp   = ptr; ptr += align64(5u * 256u * kT16SoaStride);
    uint8_t* tile_tmp  = ptr; ptr += align64(4u * kT16TileBytes);
    uint8_t* soa_in    = ptr; ptr += align64(16u * kT16SoaStride);
    uint8_t* soa_out   = ptr; ptr += align64(16u * kT16SoaStride);
    uint8_t* soa_gb    = ptr;

    if (!build_gamma_recurrence_inv_simd(plan, 16u, B, m_sys, m_inv, work256)) {
        return LYNX_INTERNAL_ERROR;
    }

    // Compact 16 x 64 survivor submatrix V_surv
    uint8_t V_surv[16u * 64u];
    uint32_t surv_exts[64];
    uint32_t surv_cnt = 0u;
    for (uint32_t c = 0u; c < kT16N; ++c) {
        if (is_in_E16[c] != 0u) {
            continue;
        }
        surv_exts[surv_cnt] = t16_alg_to_ext(c);
        for (uint32_t row = 0u; row < kT16R; ++row) {
            V_surv[row * 64u + surv_cnt] = plan.V[row][c];
        }
        ++surv_cnt;
    }

    uint8_t gp_inv_flat[256];
    for (uint32_t j = 0u; j < 16u; ++j) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            gp_inv_flat[j * 16u + r] = plan.gp_inv[j][r];
        }
    }

    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    const uint8_t* surv_in[64];
    uint8_t* sk_out[16];
    const uint8_t* sk_in[16];
    uint8_t* vs_out[16];
    const uint8_t* soa_in_p[16];
    uint8_t* soa_gb_p[16];
    for (uint32_t k = 0u; k < 16u; ++k) {
        soa_in_p[k] = soa_in + static_cast<size_t>(k) * kT16SoaStride;
        soa_gb_p[k] = soa_gb + static_cast<size_t>(k) * kT16SoaStride;
    }

    for (size_t st = 0u; st < num_stripes; st += kT16TileStripes) {
        const size_t n_st = (num_stripes - st < kT16TileStripes)
                                ? (num_stripes - st)
                                : kT16TileStripes;
        const size_t n_bytes = n_st * kT16SymbolBytes;
        const size_t byte_off = st * kT16SymbolBytes;

        // 1. S_known[row][t] via batched 16x64 gf8_matvec + gamma * surviving group sum
        for (uint32_t t = 0u; t < kT16Alpha; ++t) {
            const size_t t_off = static_cast<size_t>(t) * subpacket_bytes + byte_off;
            for (uint32_t si = 0u; si < 64u; ++si) {
                surv_in[si] = shards[surv_exts[si]] + t_off;
            }
            for (uint32_t row = 0u; row < kT16R; ++row) {
                sk_out[row] = S_known + static_cast<size_t>(row * 16u + t) * kT16TileBytes;
            }
            kt.gf8_matvec(V_surv, 16u, 64u, surv_in, sk_out, n_bytes, false);

            for (uint32_t row = 0u; row < kT16R; ++row) {
                const size_t r_off = static_cast<size_t>(row) * subpacket_bytes + byte_off;
                memset(tile_tmp, 0, n_bytes);
                for (uint32_t m = 0u; m < 5u; ++m) {
                    const uint32_t c = t + 16u * m;
                    if (is_in_E16[c] == 0u) {
                        kt.xor_acc(tile_tmp, shards[t16_alg_to_ext(c)] + r_off, n_bytes);
                    }
                }
                e16_mul_gamma_aos(kt, tile_tmp, tile_tmp + kT16TileBytes,
                                  n_st, soa_in, soa_out, kT16SoaStride);
                kt.xor_acc(sk_out[row], tile_tmp + kT16TileBytes, n_bytes);
            }
        }

        // 2. VE_inv_S[pe][t] and D_gamma
        for (uint32_t j = 0u; j < 16u; ++j) {
            for (uint32_t idx = 0u; idx < 256u; ++idx) {
                memset(D_gamma + (static_cast<size_t>(j) * 256u + idx) * kT16SoaStride, 0, n_st);
            }
        }
        for (uint32_t t = 0u; t < kT16Alpha; ++t) {
            for (uint32_t row = 0u; row < kT16R; ++row) {
                sk_in[row]  = S_known  + static_cast<size_t>(row * 16u + t) * kT16TileBytes;
                vs_out[row] = VE_inv_S + static_cast<size_t>(row * 16u + t) * kT16TileBytes;
            }
            kt.gf8_matvec(V_E_inv, 16u, 16u, sk_in, vs_out, n_bytes, false);
            for (uint32_t pe = 0u; pe < kT16R; ++pe) {
                const uint32_t ge = E_alg[pe] % kT16Alpha;
                aos_to_soa(vs_out[pe], soa_in, n_st, kT16SoaStride);
                kt.gf8_matvec(gp_inv_flat, 16u, 16u, soa_in_p, soa_gb_p, n_st, false);
                for (uint32_t j = 0u; j < 16u; ++j) {
                    kt.xor_acc(D_gamma + (static_cast<size_t>(j) * 256u + ge * 16u + t) * kT16SoaStride,
                               soa_gb_p[j], n_st);
                }
            }
        }

        // 3. Solve gamma^16 recurrence!
        solve_gamma_recurrence_tile(plan, kt, 16u, B, m_inv, D_gamma, Y_layers, rec_tmp,
                                    soa_in, soa_out, Y_rec, n_st);

        // 4. X_rec[pe][t] = VE_inv_S[pe][t] ^ sum_cp V_E_inv[pe][cp] * gamma * Y_rec[t][cp]
        for (uint32_t t = 0u; t < kT16Alpha; ++t) {
            const uint8_t* gy_in[16];
            uint8_t* x_out[16];
            for (uint32_t cp = 0u; cp < kT16R; ++cp) {
                uint8_t* gy_slot = S_known + static_cast<size_t>(cp) * kT16TileBytes;
                e16_mul_gamma_aos(kt, Y_rec + static_cast<size_t>(t * 16u + cp) * kT16TileBytes,
                                  gy_slot, n_st, soa_in, soa_out, kT16SoaStride);
                gy_in[cp] = gy_slot;
                x_out[cp] = X_rec + static_cast<size_t>(cp * 16u + t) * kT16TileBytes;
                memcpy(x_out[cp], VE_inv_S + static_cast<size_t>(cp * 16u + t) * kT16TileBytes, n_bytes);
            }
            kt.gf8_matvec(V_E_inv, 16u, 16u, gy_in, x_out, n_bytes, true);

            // Check padded non-erased survivors match reconstructed values!
            for (uint32_t pe = erasure_count; pe < kT16R; ++pe) {
                const uint32_t ext = t16_alg_to_ext(E_alg[pe]);
                if (memcmp(x_out[pe],
                           shards[ext] + static_cast<size_t>(t) * subpacket_bytes + byte_off,
                           n_bytes) != 0) {
                    return LYNX_INTEGRITY_FAILURE;
                }
            }
            for (uint32_t pe = 0u; pe < erasure_count; ++pe) {
                memcpy(staged_outs[pe] + static_cast<size_t>(t) * subpacket_bytes + byte_off,
                       x_out[pe], n_bytes);
            }
        }
    }

    const uint8_t* cand[kT16N];
    for (uint32_t ext = 0u; ext < kT16N; ++ext) {
        cand[ext] = shards[ext];
    }
    for (uint32_t pe = 0u; pe < erasure_count; ++pe) {
        cand[erasure_pos_ext[pe]] = staged_outs[pe];
    }
    return t16_verify_simd(plan, kt, cand, subpacket_bytes);
}

} // namespace detail
} // namespace cyclic
} // namespace lynx
