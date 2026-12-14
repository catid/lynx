// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Track C1 7-ISA SIMD Backend for Profiles 201 (LYNX_PROFILE_CYCLIC_DFT_G3)
// and 202 (LYNX_PROFILE_CYCLIC_DFT_G4).
//
// Strictly BASELINE TU (literal 0 SIMD, 0 .init_array, 0 COMDAT/weak FUNC):
// all bulk GF(2^8) linear algebra, 20-mul/79-XOR PFA-15 butterflies, witness
// checks, and spectral matvecs route through frozen A1 KernelTable.

#ifndef LYNX_ENFORCE_BASELINE_TU
#  define LYNX_ENFORCE_BASELINE_TU 1
#endif

#include "cyclic_simd_internal.hpp"

#include <string.h>

namespace lynx {
namespace cyclic {
namespace detail {

namespace {

static constexpr size_t kDftEncStripBytes = 256u;
static constexpr size_t kDftVerStripBytes = 256u;

constexpr uint8_t dft_gf8_mul_ce(uint8_t a, uint8_t b) noexcept {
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

constexpr uint8_t dft_gf8_pow_ce(uint8_t a, uint32_t e) noexcept {
    uint8_t res = 1u;
    uint8_t base = a;
    uint32_t exp = e;
    while (exp > 0u) {
        if ((exp & 1u) != 0u) {
            res = dft_gf8_mul_ce(res, base);
        }
        base = dft_gf8_mul_ce(base, base);
        exp >>= 1u;
    }
    return res;
}

struct DftOmega15Simd {
    uint8_t pow[15];
    uint8_t w3;
    uint8_t w5_zeta[4];
};

constexpr DftOmega15Simd make_omega15_simd() noexcept {
    DftOmega15Simd t{};
    uint8_t cur = 1u;
    for (uint32_t i = 0u; i < 15u; ++i) {
        t.pow[i] = cur;
        cur = dft_gf8_mul_ce(cur, kGf8Omega15);
    }
    t.w3 = dft_gf8_pow_ce(kGf8Omega15, 5u);
    const uint8_t w5_1 = dft_gf8_pow_ce(kGf8Omega15, 3u);
    const uint8_t w5_2 = dft_gf8_pow_ce(kGf8Omega15, 6u);
    const uint8_t w5_4 = dft_gf8_pow_ce(kGf8Omega15, 12u);
    const uint8_t w5_3 = dft_gf8_pow_ce(kGf8Omega15, 9u);
    t.w5_zeta[0] = static_cast<uint8_t>(w5_1 ^ w5_2 ^ w5_4 ^ w5_3);
    t.w5_zeta[1] = static_cast<uint8_t>(w5_2 ^ w5_3);
    t.w5_zeta[2] = static_cast<uint8_t>(w5_4 ^ w5_3);
    t.w5_zeta[3] = w5_3;
    return t;
}

constexpr DftOmega15Simd kOm15 = make_omega15_simd();

inline size_t align64(size_t n) noexcept {
    return (n + 63u) & ~size_t{63u};
}

inline size_t dft_dec_strip_bytes(const DftPlan& plan) noexcept {
    if (plan.dims == 2u) {
        return 64u; // alpha = 225 -> 2 * 16 * 225 * 64 = 450 KiB
    }
    return (plan.r <= 20u) ? 32u : 16u; // alpha = 3375
}

inline void unpack_coords(uint32_t dims, uint32_t w, uint32_t z[3]) noexcept {
    z[0] = w % kDftM;
    const uint32_t q = w / kDftM;
    z[1] = q % kDftM;
    z[2] = (dims == 3u) ? (q / kDftM) : 0u;
}

inline uint32_t pack_coords(uint32_t dims, const uint32_t z[3]) noexcept {
    if (dims == 2u) {
        return z[1] * kDftM + z[0];
    }
    return (z[2] * kDftM + z[1]) * kDftM + z[0];
}

inline uint32_t shift_logical_w(uint32_t dims, uint32_t w, uint32_t grp, uint32_t shift_r) noexcept {
    if (shift_r == 0u || grp >= dims) {
        return w;
    }
    uint32_t z[3];
    unpack_coords(dims, w, z);
    z[grp] = (z[grp] + shift_r) % kDftM;
    return pack_coords(dims, z);
}

inline bool eval_predicate(uint32_t dims, uint32_t w, uint32_t a_star) noexcept {
    uint32_t z[3];
    unpack_coords(dims, w, z);
    if (a_star < dims) {
        return z[a_star] == 0u;
    }
    const uint32_t s = (dims == 2u) ? (z[0] + z[1]) : (z[0] + z[1] + z[2]);
    return (s % kDftM) == 0u;
}

inline uint8_t freq_eval_point(const DftPlan& plan,
                               uint32_t node,
                               const uint32_t k_coords[3]) noexcept {
    const uint32_t grp = plan.node_group[node];
    if (grp >= plan.dims) {
        return plan.beta[node];
    }
    const uint32_t neg_k = (kDftM - k_coords[grp]) % kDftM;
    return gf8_mul(plan.beta[node], kOm15.pow[neg_k]);
}

inline uint32_t phys_of_log_fast(const DftPlan& plan, uint32_t grp, uint32_t w) noexcept {
    if (plan.layout == static_cast<uint32_t>(LYNX_LAYOUT_LINEAR)) {
        return w;
    }
    return dft_phys_of_logical(plan, grp, w);
}

// Batched GF(2^8) linear combination into `dst[0..len)`: dst ^= sum_i c[i] * srcs[i].
void gf8_lincomb_acc(const lynx_internal::KernelTable& kt,
                     uint8_t*                          dst,
                     const uint8_t* const*             srcs,
                     const uint8_t*                    coeffs,
                     uint32_t                          count,
                     size_t                            len) noexcept {
    uint32_t i = 0u;
    while (i + 4u <= count) {
        kt.gf8_muladd_4way(dst,
                           srcs[i],      coeffs[i],
                           srcs[i + 1u], coeffs[i + 1u],
                           srcs[i + 2u], coeffs[i + 2u],
                           srcs[i + 3u], coeffs[i + 3u],
                           len);
        i += 4u;
    }
    if (i + 2u <= count) {
        kt.gf8_muladd_2way(dst,
                           srcs[i],      coeffs[i],
                           srcs[i + 1u], coeffs[i + 1u],
                           len);
        i += 2u;
    }
    if (i < count) {
        if (coeffs[i] == 1u) {
            kt.xor_acc(dst, srcs[i], len);
        } else {
            kt.gf8_muladd(dst, srcs[i], coeffs[i], len);
        }
    }
}

// 1-mul / 5-XOR 3-point DFT over `len` parallel GF(2^8) lanes.
void dft3_1mul_strip(const lynx_internal::KernelTable& kt,
                     const uint8_t* x0,
                     const uint8_t* x1,
                     const uint8_t* x2,
                     uint8_t*       y0,
                     uint8_t*       y1,
                     uint8_t*       y2,
                     size_t         len,
                     uint8_t*       s_tmp,
                     uint8_t*       t_tmp) noexcept {
    kt.xor_diff(x1, x2, s_tmp, len);       // s = x1 ^ x2
    kt.xor_diff(x0, s_tmp, y0, len);       // y0 = x0 ^ s
    kt.xor_diff(x0, x2, t_tmp, len);       // t = x0 ^ x2
    kt.gf8_mul(y1, s_tmp, kOm15.w3, len);  // y1 = w3 * s
    kt.xor_acc(y1, t_tmp, len);            // y1 = x0 ^ x2 ^ w3 * s
    kt.xor_diff(y1, s_tmp, y2, len);       // y2 = y1 ^ s
}

// 5-mul / 18-XOR Rader-Zeta 5-point DFT over `len` parallel GF(2^8) lanes.
// `tmp` requires 12 * stride bytes (stride >= len).
void dft5_5mul_strip(const lynx_internal::KernelTable& kt,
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

    const uint8_t W1 = kOm15.w5_zeta[1];
    const uint8_t W2 = kOm15.w5_zeta[2];
    const uint8_t W3 = kOm15.w5_zeta[3];

    kt.gf8_mul(p0, A0, W1, len);
    kt.gf8_mul(p1, A1, W2, len);
    kt.gf8_mul(p2, A01, static_cast<uint8_t>(W1 ^ W2), len);
    kt.gf8_mul(p3, A0, W3, len);
    kt.gf8_mul(p4, A2, W1, len);

    // C0 = A0
    kt.xor_diff(A1, p0, C1, len);
    kt.xor_diff(A2, p2, C2, len);
    kt.xor_acc(C2, p0, len);
    kt.xor_acc(C2, p1, len);

    // C3 stored directly into y[3] (= z3)
    uint8_t* C3 = y[3];
    kt.xor_diff(a3, p3, C3, len);
    kt.xor_acc(C3, p1, len);
    kt.xor_acc(C3, p4, len);
    kt.xor_acc(C3, x[0], len);

    // Inverse 2-bit Superset-Zeta:
    // y[0] = x[0] ^ A0, y[1] = (C0 ^ C2) ^ (C1 ^ C3), y[2] = C1 ^ C3, y[3] = C3, y[4] = C2 ^ C3
    kt.xor_diff(x[0], A0, y[0], len);
    kt.xor_diff(C1, C3, y[2], len);
    kt.xor_diff(A0, C2, a02, len);      // reuse a02 for c02 = C0 ^ C2
    kt.xor_diff(a02, y[2], y[1], len);  // z0 = c02 ^ z1
    kt.xor_diff(C2, C3, y[4], len);     // z2 = C2 ^ C3
}

// 20-mul / 79-XOR PFA-15 forward transform on 15 strips of `len` bytes.
// `tmp` requires 32 * stride bytes (stride >= len).
void dft_pfa15_fwd_strip(const lynx_internal::KernelTable& kt,
                         const uint8_t* const in[15],
                         uint8_t* const       out[15],
                         size_t               len,
                         uint8_t*             tmp,
                         size_t               stride) noexcept {
    uint8_t* grid  = tmp;                 // 15 * stride
    uint8_t* work  = tmp + 15u * stride;  // 17 * stride (12 for dft5 + 5 for row_out)
    uint8_t* row_y = work + 12u * stride; // 5 * stride

    for (uint32_t n2 = 0u; n2 < 5u; ++n2) {
        const uint8_t* x0 = in[(0u + 3u * n2) % 15u];
        const uint8_t* x1 = in[(5u + 3u * n2) % 15u];
        const uint8_t* x2 = in[(10u + 3u * n2) % 15u];
        dft3_1mul_strip(kt, x0, x1, x2,
                        grid + (0u * 5u + n2) * stride,
                        grid + (1u * 5u + n2) * stride,
                        grid + (2u * 5u + n2) * stride,
                        len,
                        work + 0u * stride,
                        work + 1u * stride);
    }

    uint8_t* y_ptrs[5];
    for (uint32_t k2 = 0u; k2 < 5u; ++k2) {
        y_ptrs[k2] = row_y + k2 * stride;
    }
    for (uint32_t k1 = 0u; k1 < 3u; ++k1) {
        const uint8_t* x_ptrs[5];
        for (uint32_t n2 = 0u; n2 < 5u; ++n2) {
            x_ptrs[n2] = grid + (k1 * 5u + n2) * stride;
        }
        dft5_5mul_strip(kt, x_ptrs, y_ptrs, len, work, stride);
        for (uint32_t k2 = 0u; k2 < 5u; ++k2) {
            memcpy(out[(10u * k1 + 6u * k2) % 15u], y_ptrs[k2], len);
        }
    }
}

void dft_pfa15_inv_strip(const lynx_internal::KernelTable& kt,
                         const uint8_t* const in[15],
                         uint8_t* const       out[15],
                         size_t               len,
                         uint8_t*             tmp,
                         size_t               stride) noexcept {
    // Reorder destination pointers so forward output k lands in inv slot (15 - k) % 15.
    uint8_t* rev_out[15];
    rev_out[0] = out[0];
    for (uint32_t i = 1u; i < 15u; ++i) {
        rev_out[i] = out[15u - i];
    }
    dft_pfa15_fwd_strip(kt, in, rev_out, len, tmp, stride);
}

// (g-1)-D strip-batched DFT over (Z/15Z)^dims (in and out are alpha * stride arrays).
// `tmp` requires 47 * stride bytes (15 line copy + 32 pfa15 work).
void dft_nd_strip(uint32_t                          dims,
                  bool                              inverse,
                  const lynx_internal::KernelTable& kt,
                  const uint8_t*                    in,
                  uint8_t*                          out,
                  size_t                            len,
                  size_t                            stride,
                  uint8_t*                          tmp) noexcept {
    const uint32_t alpha = (dims == 2u) ? kDftAlphaG3 : kDftAlphaG4;
    if (in != out) {
        for (uint32_t w = 0u; w < alpha; ++w) {
            memcpy(out + static_cast<size_t>(w) * stride,
                   in + static_cast<size_t>(w) * stride, len);
        }
    }
    uint8_t* line_buf = tmp;                // 15 * stride
    uint8_t* pfa_tmp  = tmp + 15u * stride; // 32 * stride
    const uint8_t* in_ptrs[15];
    uint8_t* out_ptrs[15];
    for (uint32_t i = 0u; i < 15u; ++i) {
        in_ptrs[i] = line_buf + i * stride;
    }

    // Axis 0
    for (uint32_t base = 0u; base < alpha; base += kDftM) {
        for (uint32_t z0 = 0u; z0 < kDftM; ++z0) {
            uint8_t* slot = out + static_cast<size_t>(base + z0) * stride;
            memcpy(line_buf + z0 * stride, slot, len);
            out_ptrs[z0] = slot;
        }
        if (inverse) {
            dft_pfa15_inv_strip(kt, in_ptrs, out_ptrs, len, pfa_tmp, stride);
        } else {
            dft_pfa15_fwd_strip(kt, in_ptrs, out_ptrs, len, pfa_tmp, stride);
        }
    }

    // Axis 1
    const uint32_t z2_lim = (dims == 2u) ? 1u : kDftM;
    for (uint32_t z2 = 0u; z2 < z2_lim; ++z2) {
        const uint32_t plane = z2 * (kDftM * kDftM);
        for (uint32_t z0 = 0u; z0 < kDftM; ++z0) {
            for (uint32_t z1 = 0u; z1 < kDftM; ++z1) {
                uint8_t* slot = out + static_cast<size_t>(plane + z1 * kDftM + z0) * stride;
                memcpy(line_buf + z1 * stride, slot, len);
                out_ptrs[z1] = slot;
            }
            if (inverse) {
                dft_pfa15_inv_strip(kt, in_ptrs, out_ptrs, len, pfa_tmp, stride);
            } else {
                dft_pfa15_fwd_strip(kt, in_ptrs, out_ptrs, len, pfa_tmp, stride);
            }
        }
    }

    // Axis 2 (G4 only)
    if (dims == 3u) {
        for (uint32_t xy = 0u; xy < kDftAlphaG3; ++xy) {
            for (uint32_t z2 = 0u; z2 < kDftM; ++z2) {
                uint8_t* slot = out + static_cast<size_t>(z2 * kDftAlphaG3 + xy) * stride;
                memcpy(line_buf + z2 * stride, slot, len);
                out_ptrs[z2] = slot;
            }
            if (inverse) {
                dft_pfa15_inv_strip(kt, in_ptrs, out_ptrs, len, pfa_tmp, stride);
            } else {
                dft_pfa15_fwd_strip(kt, in_ptrs, out_ptrs, len, pfa_tmp, stride);
            }
        }
    }
}

bool build_erasure_inverses_dft(const DftPlan& plan,
                                const uint32_t* erasure_pos,
                                uint32_t erasure_count,
                                uint8_t* inv_tables) noexcept {
    uint8_t mat[kDftMaxGroupSize * kDftMaxGroupSize];
    uint8_t work[kDftMaxGroupSize * kDftMaxGroupSize];
    const size_t mat_stride = static_cast<size_t>(erasure_count) * erasure_count;

    for (uint32_t k_idx = 0u; k_idx < plan.alpha; ++k_idx) {
        uint32_t k_coords[3];
        unpack_coords(plan.dims, k_idx, k_coords);

        uint8_t x_e[kDftMaxGroupSize];
        for (uint32_t c = 0u; c < erasure_count; ++c) {
            x_e[c] = freq_eval_point(plan, erasure_pos[c], k_coords);
            mat[c] = 1u;
        }
        for (uint32_t row = 1u; row < erasure_count; ++row) {
            for (uint32_t c = 0u; c < erasure_count; ++c) {
                mat[static_cast<size_t>(row) * erasure_count + c] =
                    gf8_mul(mat[static_cast<size_t>(row - 1u) * erasure_count + c], x_e[c]);
            }
        }
        if (!gf8_mat_inv(mat, inv_tables + static_cast<size_t>(k_idx) * mat_stride,
                         erasure_count, work)) {
            return false;
        }
    }
    return true;
}

void solve_erasure_strip_dft(const DftPlan&                    plan,
                             const lynx_internal::KernelTable& kt,
                             const uint8_t* const*             shards,
                             const uint32_t*                   erasure_pos,
                             uint32_t                          erasure_count,
                             size_t                            subpacket_bytes,
                             size_t                            off,
                             size_t                            len,
                             size_t                            stride,
                             const uint8_t*                    inv_tables,
                             uint8_t*                          s_row_buf,
                             uint8_t*                          synd_spec,
                             uint8_t*                          rec_spec,
                             uint8_t*                          rec_spatial,
                             uint8_t*                          pfa_tmp,
                             uint8_t* const*                   staged_outs) noexcept {
    uint8_t is_erased[kMaxNodes];
    memset(is_erased, 0, sizeof(is_erased));
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        is_erased[erasure_pos[i]] = 1u;
    }

    uint8_t beta_pow[kMaxNodes];
    for (uint32_t j = 0u; j < plan.n; ++j) {
        beta_pow[j] = 1u;
    }

    const size_t alpha_stride = static_cast<size_t>(plan.alpha) * stride;
    const uint8_t* src_ptrs[kMaxNodes];
    uint8_t coeffs[kMaxNodes];

    for (uint32_t row = 0u; row < erasure_count; ++row) {
        const uint32_t shift_r = row % kDftM;
        for (uint32_t w = 0u; w < plan.alpha; ++w) {
            uint8_t* dst = s_row_buf + static_cast<size_t>(w) * stride;
            memset(dst, 0, len);
            uint32_t cnt = 0u;
            for (uint32_t j = 0u; j < plan.n; ++j) {
                if (is_erased[j] != 0u) {
                    continue;
                }
                const uint32_t gj = plan.node_group[j];
                const uint32_t ws = shift_logical_w(plan.dims, w, gj, shift_r);
                const uint32_t phys = phys_of_log_fast(plan, gj, ws);
                src_ptrs[cnt] = shards[j] + static_cast<size_t>(phys) * subpacket_bytes + off;
                coeffs[cnt] = beta_pow[j];
                ++cnt;
            }
            gf8_lincomb_acc(kt, dst, src_ptrs, coeffs, cnt, len);
        }
        dft_nd_strip(plan.dims, false, kt,
                     s_row_buf,
                     synd_spec + static_cast<size_t>(row) * alpha_stride,
                     len, stride, pfa_tmp);
        for (uint32_t j = 0u; j < plan.n; ++j) {
            beta_pow[j] = gf8_mul(beta_pow[j], plan.beta[j]);
        }
    }

    const size_t mat_stride = static_cast<size_t>(erasure_count) * erasure_count;
    const uint8_t* in_k[kDftMaxGroupSize];
    uint8_t* out_k[kDftMaxGroupSize];
    for (uint32_t k_idx = 0u; k_idx < plan.alpha; ++k_idx) {
        const uint8_t* inv_k = inv_tables + static_cast<size_t>(k_idx) * mat_stride;
        for (uint32_t r = 0u; r < erasure_count; ++r) {
            in_k[r]  = synd_spec + (static_cast<size_t>(r) * plan.alpha + k_idx) * stride;
            out_k[r] = rec_spec  + (static_cast<size_t>(r) * plan.alpha + k_idx) * stride;
        }
        kt.gf8_matvec(inv_k, erasure_count, erasure_count, in_k, out_k, len, false);
    }

    for (uint32_t i = 0u; i < erasure_count; ++i) {
        dft_nd_strip(plan.dims, true, kt,
                     rec_spec + static_cast<size_t>(i) * alpha_stride,
                     rec_spatial,
                     len, stride, pfa_tmp);
        const uint32_t node = erasure_pos[i];
        const uint32_t gj = plan.node_group[node];
        uint8_t* dst_shard = staged_outs[i];
        for (uint32_t w = 0u; w < plan.alpha; ++w) {
            const uint32_t phys = phys_of_log_fast(plan, gj, w);
            memcpy(dst_shard + static_cast<size_t>(phys) * subpacket_bytes + off,
                   rec_spatial + static_cast<size_t>(w) * stride,
                   len);
        }
    }
}

} // namespace

size_t dft_simd_encode_ws_bytes(const DftPlan& plan) noexcept {
    return align64(static_cast<size_t>(plan.r) * kDftEncStripBytes);
}

size_t dft_simd_verify_ws_bytes(const DftPlan&) noexcept {
    return align64(kDftVerStripBytes);
}

size_t dft_simd_repair_ws_bytes(const DftPlan&) noexcept {
    return align64(kDftVerStripBytes);
}

size_t dft_simd_decode_ws_bytes(const DftPlan& plan) noexcept {
    const size_t stride = dft_dec_strip_bytes(plan);
    const size_t inv_bytes = align64(static_cast<size_t>(plan.alpha) *
                                     static_cast<size_t>(plan.r) *
                                     static_cast<size_t>(plan.r));
    const size_t alpha_s = align64(static_cast<size_t>(plan.alpha) * stride);
    const size_t r_alpha_s = align64(static_cast<size_t>(plan.r) *
                                     static_cast<size_t>(plan.alpha) * stride);
    const size_t pfa_s = align64(47u * stride);
    return inv_bytes + 2u * r_alpha_s + 2u * alpha_s + pfa_s;
}

LynxResult dft_encode_simd(const DftPlan&                    plan,
                           const lynx_internal::KernelTable& kt,
                           const uint8_t* const*             data_shards,
                           uint8_t* const*                   parity_shards,
                           size_t                            subpacket_bytes,
                           void*                             ws,
                           size_t                            ws_bytes) noexcept {
    const size_t req = dft_simd_encode_ws_bytes(plan);
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    uint32_t same_nodes[kMaxNodes];
    uint32_t same_cnt = 0u;
    uint32_t off_nodes[kMaxNodes];
    uint32_t off_cnt = 0u;
    for (uint32_t j = 0u; j < plan.k; ++j) {
        if (plan.node_group[j] == plan.dims) {
            same_nodes[same_cnt++] = j;
        } else {
            off_nodes[off_cnt++] = j;
        }
    }

    // Row-major matrix same_mat[row * same_cnt + c] = beta[same_nodes[c]]^row
    uint8_t same_mat[kDftMaxGroupSize * kMaxNodes];
    for (uint32_t c = 0u; c < same_cnt; ++c) {
        const uint8_t b = plan.beta[same_nodes[c]];
        uint8_t cur = 1u;
        for (uint32_t row = 0u; row < plan.r; ++row) {
            same_mat[static_cast<size_t>(row) * same_cnt + c] = cur;
            cur = gf8_mul(cur, b);
        }
    }

    // Off-group powers off_bpow[row][ci] = beta[off_nodes[ci]]^row
    uint8_t off_bpow[kDftMaxGroupSize][kMaxNodes];
    for (uint32_t ci = 0u; ci < off_cnt; ++ci) {
        const uint8_t b = plan.beta[off_nodes[ci]];
        uint8_t cur = 1u;
        for (uint32_t row = 0u; row < plan.r; ++row) {
            off_bpow[row][ci] = cur;
            cur = gf8_mul(cur, b);
        }
    }

    uint8_t* s_base = static_cast<uint8_t*>(ws);
    uint8_t* s_ptrs[kDftMaxGroupSize];
    const uint8_t* s_ro[kDftMaxGroupSize];
    for (uint32_t row = 0u; row < plan.r; ++row) {
        s_ptrs[row] = s_base + static_cast<size_t>(row) * kDftEncStripBytes;
        s_ro[row] = s_ptrs[row];
    }

    const uint8_t* same_in[kMaxNodes];
    const uint8_t* off_in[kMaxNodes];
    uint8_t* par_out[kDftMaxGroupSize];

    for (uint32_t w = 0u; w < plan.alpha; ++w) {
        const uint32_t p_dst = phys_of_log_fast(plan, plan.dims, w);
        const size_t dst_slot_off = static_cast<size_t>(p_dst) * subpacket_bytes;

        for (size_t off = 0u; off < subpacket_bytes; off += kDftEncStripBytes) {
            const size_t len = (subpacket_bytes - off < kDftEncStripBytes)
                                   ? (subpacket_bytes - off)
                                   : kDftEncStripBytes;
            if (same_cnt > 0u) {
                for (uint32_t c = 0u; c < same_cnt; ++c) {
                    same_in[c] = data_shards[same_nodes[c]] + dst_slot_off + off;
                }
                kt.gf8_matvec(same_mat, plan.r, same_cnt, same_in, s_ptrs, len, false);
            } else {
                for (uint32_t row = 0u; row < plan.r; ++row) {
                    memset(s_ptrs[row], 0, len);
                }
            }

            if (off_cnt > 0u) {
                for (uint32_t row = 0u; row < plan.r; ++row) {
                    const uint32_t shift_r = row % kDftM;
                    for (uint32_t ci = 0u; ci < off_cnt; ++ci) {
                        const uint32_t j = off_nodes[ci];
                        const uint32_t gj = plan.node_group[j];
                        const uint32_t ws_w = shift_logical_w(plan.dims, w, gj, shift_r);
                        const uint32_t p_src = phys_of_log_fast(plan, gj, ws_w);
                        off_in[ci] = data_shards[j] +
                                     static_cast<size_t>(p_src) * subpacket_bytes + off;
                    }
                    gf8_lincomb_acc(kt, s_ptrs[row], off_in, off_bpow[row], off_cnt, len);
                }
            }

            for (uint32_t p = 0u; p < plan.r; ++p) {
                par_out[p] = parity_shards[p] + dst_slot_off + off;
            }
            kt.gf8_matvec(plan.vp_inv, plan.r, plan.r, s_ro, par_out, len, false);
        }
    }
    return LYNX_SUCCESS;
}

LynxResult dft_verify_simd(const DftPlan&                    plan,
                           const lynx_internal::KernelTable& kt,
                           const uint8_t* const*             shards,
                           size_t                            subpacket_bytes) noexcept {
    uint8_t beta_pow[kMaxNodes];
    for (uint32_t j = 0u; j < plan.n; ++j) {
        beta_pow[j] = 1u;
    }

    alignas(64) uint8_t acc[kDftVerStripBytes];
    const uint8_t* src_ptrs[kMaxNodes];

    for (uint32_t row = 0u; row < plan.r; ++row) {
        const uint32_t shift_r = row % kDftM;
        for (uint32_t w = 0u; w < plan.alpha; ++w) {
            for (size_t off = 0u; off < subpacket_bytes; off += kDftVerStripBytes) {
                const size_t len = (subpacket_bytes - off < kDftVerStripBytes)
                                       ? (subpacket_bytes - off)
                                       : kDftVerStripBytes;
                memset(acc, 0, len);
                for (uint32_t j = 0u; j < plan.n; ++j) {
                    const uint32_t gj = plan.node_group[j];
                    const uint32_t ws_w = shift_logical_w(plan.dims, w, gj, shift_r);
                    const uint32_t phys = phys_of_log_fast(plan, gj, ws_w);
                    src_ptrs[j] = shards[j] + static_cast<size_t>(phys) * subpacket_bytes + off;
                }
                gf8_lincomb_acc(kt, acc, src_ptrs, beta_pow, plan.n, len);
                uint8_t or_all = 0u;
                for (size_t i = 0u; i < len; ++i) {
                    or_all = static_cast<uint8_t>(or_all | acc[i]);
                }
                if (or_all != 0u) {
                    return LYNX_INTEGRITY_FAILURE;
                }
            }
        }
        for (uint32_t j = 0u; j < plan.n; ++j) {
            beta_pow[j] = gf8_mul(beta_pow[j], plan.beta[j]);
        }
    }
    return LYNX_SUCCESS;
}

LynxResult dft_repair_single_subpackets_simd(const DftPlan&                    plan,
                                             const lynx_internal::KernelTable& kt,
                                             uint32_t                          target,
                                             const uint8_t* const* const*      helper_subpkts,
                                             uint8_t*                          target_out,
                                             size_t                            subpacket_bytes,
                                             bool                              verify_row15_witness,
                                             uint64_t*                         out_subpackets_read) noexcept {
    if (verify_row15_witness && !plan.has_witness) {
        return LYNX_UNSUPPORTED;
    }
    const uint32_t a_star = plan.node_group[target];

    uint64_t total_read = 0u;
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) {
            continue;
        }
        if (helper_subpkts == nullptr || helper_subpkts[j] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        const uint32_t gj = plan.node_group[j];
        if (gj == a_star) {
            for (uint32_t phys = 0u; phys < plan.alpha; ++phys) {
                if (helper_subpkts[j][phys] == nullptr) {
                    return LYNX_INVALID_ARGUMENT;
                }
            }
            total_read += plan.alpha;
        } else {
            for (uint32_t w = 0u; w < plan.alpha; ++w) {
                if (!eval_predicate(plan.dims, w, a_star)) {
                    continue;
                }
                const uint32_t phys = phys_of_log_fast(plan, gj, w);
                if (helper_subpkts[j][phys] == nullptr) {
                    return LYNX_INVALID_ARGUMENT;
                }
            }
            total_read += plan.alpha / kDftM;
        }
    }

    if (verify_row15_witness) {
        const uint8_t bf15 = plan.beta_pow15[target];
        uint32_t wit_nodes[kMaxNodes];
        uint8_t wit_coeffs[kMaxNodes];
        uint32_t wit_cnt = 0u;
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (j == target) {
                continue;
            }
            const uint8_t c = static_cast<uint8_t>(plan.beta_pow15[j] ^ bf15);
            if (c != 0u) {
                wit_nodes[wit_cnt] = j;
                wit_coeffs[wit_cnt] = c;
                ++wit_cnt;
            }
        }
        alignas(64) uint8_t witness_acc[kDftVerStripBytes];
        const uint8_t* wit_ptrs[kMaxNodes];
        for (uint32_t w = 0u; w < plan.alpha; ++w) {
            if (!eval_predicate(plan.dims, w, a_star)) {
                continue;
            }
            for (size_t off = 0u; off < subpacket_bytes; off += kDftVerStripBytes) {
                const size_t len = (subpacket_bytes - off < kDftVerStripBytes)
                                       ? (subpacket_bytes - off)
                                       : kDftVerStripBytes;
                memset(witness_acc, 0, len);
                for (uint32_t ci = 0u; ci < wit_cnt; ++ci) {
                    const uint32_t j = wit_nodes[ci];
                    const uint32_t gj = plan.node_group[j];
                    const uint32_t phys = phys_of_log_fast(plan, gj, w);
                    wit_ptrs[ci] = helper_subpkts[j][phys] + off;
                }
                gf8_lincomb_acc(kt, witness_acc, wit_ptrs, wit_coeffs, wit_cnt, len);
                uint8_t or_all = 0u;
                for (size_t i = 0u; i < len; ++i) {
                    or_all = static_cast<uint8_t>(or_all | witness_acc[i]);
                }
                if (or_all != 0u) {
                    return LYNX_INTEGRITY_FAILURE;
                }
            }
        }
    }

    uint8_t coef_tbl[kDftM][kMaxNodes];
    const uint8_t inv_bf = gf8_inv(plan.beta[target]);
    for (uint32_t j = 0u; j < plan.n; ++j) {
        const uint8_t ratio = gf8_mul(plan.beta[j], inv_bf);
        uint8_t cur = 1u;
        for (uint32_t row = 0u; row < kDftM; ++row) {
            coef_tbl[row][j] = cur;
            cur = gf8_mul(cur, ratio);
        }
    }

    const uint8_t* mul_ptrs[kMaxNodes];
    uint8_t mul_coeffs[kMaxNodes];

    for (uint32_t w_t = 0u; w_t < plan.alpha; ++w_t) {
        uint32_t z_t[3];
        unpack_coords(plan.dims, w_t, z_t);

        uint32_t row = 0u;
        uint32_t z_eq[3] = {z_t[0], z_t[1], z_t[2]};
        if (a_star < plan.dims) {
            row = z_t[a_star];
            z_eq[a_star] = 0u;
        } else {
            const uint32_t s = (plan.dims == 2u) ? (z_t[0] + z_t[1]) : (z_t[0] + z_t[1] + z_t[2]);
            row = (kDftM - (s % kDftM)) % kDftM;
        }
        const uint32_t w_eq = pack_coords(plan.dims, z_eq);
        const uint32_t p_dst = phys_of_log_fast(plan, a_star, w_t);
        uint8_t* dst_base = target_out + static_cast<size_t>(p_dst) * subpacket_bytes;
        memset(dst_base, 0, subpacket_bytes);

        for (size_t off = 0u; off < subpacket_bytes; off += kDftEncStripBytes) {
            const size_t len = (subpacket_bytes - off < kDftEncStripBytes)
                                   ? (subpacket_bytes - off)
                                   : kDftEncStripBytes;
            uint8_t* dst = dst_base + off;
            uint32_t mul_cnt = 0u;
            for (uint32_t j = 0u; j < plan.n; ++j) {
                if (j == target) {
                    continue;
                }
                const uint32_t gj = plan.node_group[j];
                const uint32_t ws_w = shift_logical_w(plan.dims, w_eq, gj, row);
                const uint32_t phys = phys_of_log_fast(plan, gj, ws_w);
                const uint8_t* src = helper_subpkts[j][phys] + off;
                const uint8_t c = coef_tbl[row][j];
                if (c == 1u) {
                    kt.xor_acc(dst, src, len);
                } else {
                    mul_ptrs[mul_cnt] = src;
                    mul_coeffs[mul_cnt] = c;
                    ++mul_cnt;
                }
            }
            gf8_lincomb_acc(kt, dst, mul_ptrs, mul_coeffs, mul_cnt, len);
        }
    }

    if (out_subpackets_read != nullptr) {
        *out_subpackets_read = total_read;
    }
    return LYNX_SUCCESS;
}

LynxResult dft_repair_single_simd(const DftPlan&                    plan,
                                  const lynx_internal::KernelTable& kt,
                                  uint32_t                          target,
                                  const uint8_t* const*             shards,
                                  uint8_t*                          target_out,
                                  size_t                            subpacket_bytes,
                                  bool                              verify_row15_witness,
                                  uint64_t*                         out_subpackets_read) noexcept {
    if (verify_row15_witness && !plan.has_witness) {
        return LYNX_UNSUPPORTED;
    }
    const uint32_t a_star = plan.node_group[target];

    uint64_t total_read = 0u;
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) {
            continue;
        }
        if (shards == nullptr || shards[j] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        total_read += (plan.node_group[j] == a_star) ? plan.alpha : (plan.alpha / kDftM);
    }

    if (verify_row15_witness) {
        const uint8_t bf15 = plan.beta_pow15[target];
        uint32_t wit_nodes[kMaxNodes];
        uint8_t wit_coeffs[kMaxNodes];
        uint32_t wit_cnt = 0u;
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (j == target) {
                continue;
            }
            const uint8_t c = static_cast<uint8_t>(plan.beta_pow15[j] ^ bf15);
            if (c != 0u) {
                wit_nodes[wit_cnt] = j;
                wit_coeffs[wit_cnt] = c;
                ++wit_cnt;
            }
        }
        alignas(64) uint8_t witness_acc[kDftVerStripBytes];
        const uint8_t* wit_ptrs[kMaxNodes];
        for (uint32_t w = 0u; w < plan.alpha; ++w) {
            if (!eval_predicate(plan.dims, w, a_star)) {
                continue;
            }
            for (size_t off = 0u; off < subpacket_bytes; off += kDftVerStripBytes) {
                const size_t len = (subpacket_bytes - off < kDftVerStripBytes)
                                       ? (subpacket_bytes - off)
                                       : kDftVerStripBytes;
                memset(witness_acc, 0, len);
                for (uint32_t ci = 0u; ci < wit_cnt; ++ci) {
                    const uint32_t j = wit_nodes[ci];
                    const uint32_t gj = plan.node_group[j];
                    const uint32_t phys = phys_of_log_fast(plan, gj, w);
                    wit_ptrs[ci] = shards[j] + static_cast<size_t>(phys) * subpacket_bytes + off;
                }
                gf8_lincomb_acc(kt, witness_acc, wit_ptrs, wit_coeffs, wit_cnt, len);
                uint8_t or_all = 0u;
                for (size_t i = 0u; i < len; ++i) {
                    or_all = static_cast<uint8_t>(or_all | witness_acc[i]);
                }
                if (or_all != 0u) {
                    return LYNX_INTEGRITY_FAILURE;
                }
            }
        }
    }

    uint8_t coef_tbl[kDftM][kMaxNodes];
    const uint8_t inv_bf = gf8_inv(plan.beta[target]);
    for (uint32_t j = 0u; j < plan.n; ++j) {
        const uint8_t ratio = gf8_mul(plan.beta[j], inv_bf);
        uint8_t cur = 1u;
        for (uint32_t row = 0u; row < kDftM; ++row) {
            coef_tbl[row][j] = cur;
            cur = gf8_mul(cur, ratio);
        }
    }

    const uint8_t* mul_ptrs[kMaxNodes];
    uint8_t mul_coeffs[kMaxNodes];

    for (uint32_t w_t = 0u; w_t < plan.alpha; ++w_t) {
        uint32_t z_t[3];
        unpack_coords(plan.dims, w_t, z_t);

        uint32_t row = 0u;
        uint32_t z_eq[3] = {z_t[0], z_t[1], z_t[2]};
        if (a_star < plan.dims) {
            row = z_t[a_star];
            z_eq[a_star] = 0u;
        } else {
            const uint32_t s = (plan.dims == 2u) ? (z_t[0] + z_t[1]) : (z_t[0] + z_t[1] + z_t[2]);
            row = (kDftM - (s % kDftM)) % kDftM;
        }
        const uint32_t w_eq = pack_coords(plan.dims, z_eq);
        const uint32_t p_dst = phys_of_log_fast(plan, a_star, w_t);
        uint8_t* dst_base = target_out + static_cast<size_t>(p_dst) * subpacket_bytes;
        memset(dst_base, 0, subpacket_bytes);

        for (size_t off = 0u; off < subpacket_bytes; off += kDftEncStripBytes) {
            const size_t len = (subpacket_bytes - off < kDftEncStripBytes)
                                   ? (subpacket_bytes - off)
                                   : kDftEncStripBytes;
            uint8_t* dst = dst_base + off;
            uint32_t mul_cnt = 0u;
            for (uint32_t j = 0u; j < plan.n; ++j) {
                if (j == target) {
                    continue;
                }
                const uint32_t gj = plan.node_group[j];
                const uint32_t ws_w = shift_logical_w(plan.dims, w_eq, gj, row);
                const uint32_t phys = phys_of_log_fast(plan, gj, ws_w);
                const uint8_t* src = shards[j] + static_cast<size_t>(phys) * subpacket_bytes + off;
                const uint8_t c = coef_tbl[row][j];
                if (c == 1u) {
                    kt.xor_acc(dst, src, len);
                } else {
                    mul_ptrs[mul_cnt] = src;
                    mul_coeffs[mul_cnt] = c;
                    ++mul_cnt;
                }
            }
            gf8_lincomb_acc(kt, dst, mul_ptrs, mul_coeffs, mul_cnt, len);
        }
    }

    if (out_subpackets_read != nullptr) {
        *out_subpackets_read = total_read;
    }
    return LYNX_SUCCESS;
}

LynxResult dft_decode_erasures_staged_simd(const DftPlan&                    plan,
                                           const lynx_internal::KernelTable& kt,
                                           const uint8_t* const*             shards,
                                           const uint32_t*                   erasure_pos,
                                           uint32_t                          erasure_count,
                                           size_t                            subpacket_bytes,
                                           uint8_t* const*                   staged_outs,
                                           void*                             ws,
                                           size_t                            ws_bytes) noexcept {
    if (erasure_count == 0u) {
        return dft_verify_simd(plan, kt, shards, subpacket_bytes);
    }
    if (erasure_count > plan.r) {
        return LYNX_UNCORRECTABLE;
    }
    const size_t req = dft_simd_decode_ws_bytes(plan);
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const size_t stride = dft_dec_strip_bytes(plan);
    const size_t inv_bytes = align64(static_cast<size_t>(plan.alpha) *
                                     static_cast<size_t>(plan.r) *
                                     static_cast<size_t>(plan.r));
    const size_t alpha_s = align64(static_cast<size_t>(plan.alpha) * stride);
    const size_t r_alpha_s = align64(static_cast<size_t>(plan.r) *
                                     static_cast<size_t>(plan.alpha) * stride);

    uint8_t* ptr = static_cast<uint8_t*>(ws);
    uint8_t* inv_tables  = ptr; ptr += inv_bytes;
    uint8_t* synd_spec   = ptr; ptr += r_alpha_s;
    uint8_t* rec_spec    = ptr; ptr += r_alpha_s;
    uint8_t* s_row_buf   = ptr; ptr += alpha_s;
    uint8_t* rec_spatial = ptr; ptr += alpha_s;
    uint8_t* pfa_tmp     = ptr;

    if (!build_erasure_inverses_dft(plan, erasure_pos, erasure_count, inv_tables)) {
        return LYNX_INTERNAL_ERROR;
    }

    for (size_t off = 0u; off < subpacket_bytes; off += stride) {
        const size_t len = (subpacket_bytes - off < stride) ? (subpacket_bytes - off) : stride;
        solve_erasure_strip_dft(plan, kt, shards, erasure_pos, erasure_count,
                                subpacket_bytes, off, len, stride,
                                inv_tables, s_row_buf, synd_spec, rec_spec,
                                rec_spatial, pfa_tmp, staged_outs);
    }

    // Build full candidate pointer view and verify ALL check rows BEFORE returning success.
    const uint8_t* cand[kMaxNodes];
    for (uint32_t j = 0u; j < plan.n; ++j) {
        cand[j] = shards[j];
    }
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        cand[erasure_pos[i]] = staged_outs[i];
    }
    return dft_verify_simd(plan, kt, cand, subpacket_bytes);
}

LynxResult dft_decode_bdd_staged_simd(const DftPlan&                    plan,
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
    const size_t req = dft_simd_decode_ws_bytes(plan);
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const size_t stride = dft_dec_strip_bytes(plan);
    const size_t inv_bytes = align64(static_cast<size_t>(plan.alpha) *
                                     static_cast<size_t>(plan.r) *
                                     static_cast<size_t>(plan.r));
    const size_t alpha_s = align64(static_cast<size_t>(plan.alpha) * stride);
    const size_t r_alpha_s = align64(static_cast<size_t>(plan.r) *
                                     static_cast<size_t>(plan.alpha) * stride);

    uint8_t* ptr = static_cast<uint8_t*>(ws);
    ptr += inv_bytes;
    uint8_t* synd_spec   = ptr; ptr += r_alpha_s;
    ptr += r_alpha_s;
    uint8_t* s_row_buf   = ptr; ptr += alpha_s;
    ptr += alpha_s;
    uint8_t* pfa_tmp     = ptr;

    uint8_t is_erased[kMaxNodes];
    memset(is_erased, 0, sizeof(is_erased));
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        is_erased[erasure_pos[i]] = 1u;
    }

    uint8_t err_seen[kMaxNodes];
    memset(err_seen, 0, sizeof(err_seen));

    uint8_t x_k[kMaxNodes];
    uint8_t s_k[kDftMaxGroupSize];
    uint32_t local_err[kDftMaxGroupSize];
    const uint8_t* src_ptrs[kMaxNodes];
    uint8_t coeffs[kMaxNodes];
    const size_t alpha_stride = static_cast<size_t>(plan.alpha) * stride;

    // Pass 1: Strip-batched SIMD syndrome transforms + per-frequency GRS BDD locator.
    for (size_t off = 0u; off < subpacket_bytes; off += stride) {
        const size_t len = (subpacket_bytes - off < stride) ? (subpacket_bytes - off) : stride;
        uint8_t beta_pow[kMaxNodes];
        for (uint32_t j = 0u; j < plan.n; ++j) {
            beta_pow[j] = 1u;
        }
        for (uint32_t row = 0u; row < plan.r; ++row) {
            const uint32_t shift_r = row % kDftM;
            for (uint32_t w = 0u; w < plan.alpha; ++w) {
                uint8_t* dst = s_row_buf + static_cast<size_t>(w) * stride;
                memset(dst, 0, len);
                uint32_t cnt = 0u;
                for (uint32_t j = 0u; j < plan.n; ++j) {
                    if (is_erased[j] != 0u) {
                        continue;
                    }
                    const uint32_t gj = plan.node_group[j];
                    const uint32_t ws_w = shift_logical_w(plan.dims, w, gj, shift_r);
                    const uint32_t phys = phys_of_log_fast(plan, gj, ws_w);
                    src_ptrs[cnt] = shards[j] + static_cast<size_t>(phys) * subpacket_bytes + off;
                    coeffs[cnt] = beta_pow[j];
                    ++cnt;
                }
                gf8_lincomb_acc(kt, dst, src_ptrs, coeffs, cnt, len);
            }
            dft_nd_strip(plan.dims, false, kt,
                         s_row_buf,
                         synd_spec + static_cast<size_t>(row) * alpha_stride,
                         len, stride, pfa_tmp);
            for (uint32_t j = 0u; j < plan.n; ++j) {
                beta_pow[j] = gf8_mul(beta_pow[j], plan.beta[j]);
            }
        }

        for (uint32_t k_idx = 0u; k_idx < plan.alpha; ++k_idx) {
            bool any_nz = false;
            for (uint32_t row = 0u; row < plan.r && !any_nz; ++row) {
                const uint8_t* sp = synd_spec + (static_cast<size_t>(row) * plan.alpha + k_idx) * stride;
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
            uint32_t k_coords[3];
            unpack_coords(plan.dims, k_idx, k_coords);
            for (uint32_t j = 0u; j < plan.n; ++j) {
                x_k[j] = freq_eval_point(plan, j, k_coords);
            }
            for (size_t b = 0u; b < len; ++b) {
                bool nz_b = false;
                for (uint32_t row = 0u; row < plan.r; ++row) {
                    const uint8_t sv = synd_spec[(static_cast<size_t>(row) * plan.alpha + k_idx) * stride + b];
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

    uint32_t err_pos[kDftMaxGroupSize];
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

    uint32_t union_pos[kDftMaxGroupSize];
    uint32_t union_count = 0u;
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        union_pos[union_count++] = erasure_pos[i];
    }
    for (uint32_t i = 0u; i < err_count; ++i) {
        union_pos[union_count++] = err_pos[i];
    }

    if (union_count == 0u) {
        if (dft_verify_simd(plan, kt, shards, subpacket_bytes) != LYNX_SUCCESS) {
            return LYNX_UNCORRECTABLE;
        }
        *out_union_count = 0u;
        *out_err_count = 0u;
        return LYNX_SUCCESS;
    }

    const LynxResult dec_r = dft_decode_erasures_staged_simd(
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
} // namespace cyclic
} // namespace lynx
