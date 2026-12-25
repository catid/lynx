// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#ifndef LYNX_ENFORCE_BASELINE_TU
#  define LYNX_ENFORCE_BASELINE_TU 1
#endif

#include "transpose_flat_t16.hpp"

#include <string.h>

namespace lynx {
namespace cyclic {

namespace {

// After inversion only m_inv remains live. Reuse the first 256 x 256 byte
// matrix for stripe temporaries, including when the caller supplies unaligned
// scratch. As in cyclic_engine.cpp, memmove starts the implicit object lifetime.
template <typename T>
T& stripe_scratch(uint8_t* m_sys) noexcept {
    static_assert(alignof(T) == 1 && sizeof(T) <= 256u * 256u);
    return *static_cast<T*>(memmove(m_sys, m_sys, sizeof(T)));
}

inline LynxResult check_t16_subpacket(size_t subpacket_bytes, size_t* out_shard_bytes) noexcept {
    const LynxResult r = check_subpacket_bytes(subpacket_bytes, kT16Alpha, out_shard_bytes);
    if (r != LYNX_SUCCESS) {
        return r;
    }
    if (subpacket_bytes < kT16SymbolBytes || (subpacket_bytes % kT16SymbolBytes) != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    return LYNX_SUCCESS;
}

inline E16 load_e16(const uint8_t* base, size_t stripe_idx) noexcept {
    E16 r{};
    memcpy(r.c, base + stripe_idx * kT16SymbolBytes, kT16SymbolBytes);
    return r;
}

inline void store_e16(uint8_t* base, size_t stripe_idx, const E16& v) noexcept {
    memcpy(base + stripe_idx * kT16SymbolBytes, v.c, kT16SymbolBytes);
}

inline void e16_to_gbasis(const FlatT16Plan& plan, const E16& elem, uint8_t out[16]) noexcept {
    for (uint32_t j = 0u; j < 16u; ++j) {
        uint8_t acc = 0u;
        for (uint32_t row = 0u; row < 16u; ++row) {
            if (elem.c[row] != 0u) {
                acc = static_cast<uint8_t>(acc ^ gf8_mul(plan.gp_inv[j][row], elem.c[row]));
            }
        }
        out[j] = acc;
    }
}

inline E16 gbasis_to_e16(const FlatT16Plan& plan, const uint8_t coeffs[16]) noexcept {
    E16 acc = e16_zero();
    for (uint32_t j = 0u; j < 16u; ++j) {
        if (coeffs[j] != 0u) {
            acc = e16_add(acc, e16_scale(coeffs[j], plan.gamma_pows[j]));
        }
    }
    return acc;
}

bool e16_mat4_inv(const E16 mat[4][4], E16 inv[4][4]) noexcept {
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

void apply_T_gf8(uint32_t dim, const uint8_t* B, const uint8_t* W, uint8_t* out) noexcept {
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

bool build_gamma_recurrence_inv(const FlatT16Plan& plan,
                                uint32_t dim,
                                const uint8_t* B,
                                uint8_t* m_sys,
                                uint8_t* m_inv,
                                uint8_t* work) noexcept {
    const uint32_t dim2 = dim * dim;
    uint8_t W[256];
    uint8_t TW[256];
    uint8_t H_cur[256];
    uint8_t TH[256];

    for (uint32_t basis_idx = 0u; basis_idx < dim2; ++basis_idx) {
        memset(W, 0, dim2);
        W[basis_idx] = 1u;
        apply_T_gf8(dim, B, W, TW);

        const uint8_t c0 = plan.c_min[0];
        for (uint32_t idx = 0u; idx < dim2; ++idx) {
            H_cur[idx] = gf8_mul(c0, TW[idx]);
        }
        for (uint32_t j = 1u; j < 16u; ++j) {
            apply_T_gf8(dim, B, H_cur, TH);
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

void solve_gamma_recurrence(const FlatT16Plan& plan,
                            uint32_t dim,
                            const uint8_t* B,
                            const uint8_t* m_inv,
                            const uint8_t* D_gamma,
                            E16* Y_out,
                            uint8_t Y_layers[16][256]) noexcept {
    const uint32_t dim2 = dim * dim;

    uint8_t P_cur[256];
    uint8_t TP[256];
    memcpy(P_cur, D_gamma, dim2);
    for (uint32_t j = 1u; j < 16u; ++j) {
        apply_T_gf8(dim, B, P_cur, TP);
        const uint8_t* Dj = D_gamma + static_cast<size_t>(j) * dim2;
        for (uint32_t idx = 0u; idx < dim2; ++idx) {
            P_cur[idx] = static_cast<uint8_t>(Dj[idx] ^ TP[idx]);
        }
    }

    uint8_t Y_last[256];
    for (uint32_t r = 0u; r < dim2; ++r) {
        const uint8_t* mr = m_inv + static_cast<size_t>(r) * dim2;
        uint8_t acc = 0u;
        for (uint32_t c = 0u; c < dim2; ++c) {
            if (P_cur[c] != 0u && mr[c] != 0u) {
                acc = static_cast<uint8_t>(acc ^ gf8_mul(mr[c], P_cur[c]));
            }
        }
        Y_last[r] = acc;
    }

    uint8_t TY_last[256];
    apply_T_gf8(dim, B, Y_last, TY_last);
    {
        const uint8_t c0 = plan.c_min[0];
        for (uint32_t idx = 0u; idx < dim2; ++idx) {
            Y_layers[0][idx] = static_cast<uint8_t>(D_gamma[idx] ^ gf8_mul(c0, TY_last[idx]));
        }
    }
    uint8_t TY_prev[256];
    for (uint32_t j = 1u; j < 15u; ++j) {
        apply_T_gf8(dim, B, Y_layers[j - 1u], TY_prev);
        const uint8_t* Dj = D_gamma + static_cast<size_t>(j) * dim2;
        const uint8_t cj = plan.c_min[j];
        for (uint32_t idx = 0u; idx < dim2; ++idx) {
            Y_layers[j][idx] = static_cast<uint8_t>(
                Dj[idx] ^ TY_prev[idx] ^ gf8_mul(cj, TY_last[idx]));
        }
    }
    memcpy(Y_layers[15], Y_last, dim2);

    for (uint32_t idx = 0u; idx < dim2; ++idx) {
        uint8_t coeffs[16];
        for (uint32_t j = 0u; j < 16u; ++j) {
            coeffs[j] = Y_layers[j][idx];
        }
        Y_out[idx] = gbasis_to_e16(plan, coeffs);
    }
}

void sort_u32(uint32_t* arr, uint32_t n) noexcept {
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

bool verify_stripe_full(const FlatT16Plan& plan,
                        uint8_t* const* shards,
                        size_t subpacket_bytes,
                        size_t stripe_idx,
                        const uint32_t* E_alg,
                        uint32_t override_count,
                        const E16 X_rec[kT16R][kT16Alpha],
                        E16 UX[kT16Alpha][kT16Alpha]) noexcept {
    int32_t ov_pos[kT16N];
    for (uint32_t c = 0u; c < kT16N; ++c) {
        ov_pos[c] = -1;
    }
    for (uint32_t i = 0u; i < override_count; ++i) {
        ov_pos[E_alg[i]] = static_cast<int32_t>(i);
    }

    auto get_sym = [&](uint32_t alg_c, uint32_t plane) noexcept -> E16 {
        if (ov_pos[alg_c] >= 0) {
            return X_rec[static_cast<uint32_t>(ov_pos[alg_c])][plane];
        }
        const uint32_t ext = t16_alg_to_ext(alg_c);
        return load_e16(shards[ext] + static_cast<size_t>(plane) * subpacket_bytes, stripe_idx);
    };

    for (uint32_t g = 0u; g < kT16Alpha; ++g) {
        for (uint32_t p = 0u; p < kT16Alpha; ++p) {
            E16 s = e16_zero();
            for (uint32_t m = 0u; m < 5u; ++m) {
                s = e16_add(s, get_sym(g + 16u * m, p));
            }
            UX[g][p] = s;
        }
    }

    for (uint32_t p = 0u; p < kT16R; ++p) {
        for (uint32_t t = 0u; t < kT16Alpha; ++t) {
            E16 acc = e16_mul_gamma(UX[t][p]);
            for (uint32_t c = 0u; c < kT16N; ++c) {
                const uint8_t v_pc = plan.V[p][c];
                if (v_pc != 0u) {
                    acc = e16_add(acc, e16_scale(v_pc, get_sym(c, t)));
                }
            }
            if (!e16_is_zero(acc)) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

LynxResult t16_validate_config(lynx_profile_t profile,
                               uint32_t k,
                               uint32_t r,
                               uint32_t l,
                               LynxLayout layout,
                               uint64_t shard_bytes) noexcept {
    if (profile != static_cast<lynx_profile_t>(LYNX_PROFILE_TRANSPOSE_FLAT_T16)) {
        return LYNX_UNSUPPORTED;
    }
    if (k != kT16K || r != kT16R || l != 0u) {
        return LYNX_INVALID_GEOMETRY;
    }
    if (layout != static_cast<LynxLayout>(LYNX_LAYOUT_AUTO) &&
        layout != static_cast<LynxLayout>(LYNX_LAYOUT_LINEAR) &&
        layout != static_cast<LynxLayout>(LYNX_LAYOUT_DIAGONAL_MDS)) {
        return LYNX_UNSUPPORTED;
    }
    if (shard_bytes != 0u) {
        const uint64_t grid = (layout == static_cast<LynxLayout>(LYNX_LAYOUT_DIAGONAL_MDS))
                                  ? 65536u
                                  : 1024u;
        if (shard_bytes < grid || (shard_bytes % grid) != 0u) {
            return LYNX_INVALID_SIZE;
        }
    }
    return LYNX_SUCCESS;
}

LynxResult t16_plan_init(FlatT16Plan* plan) noexcept {
    if (plan == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    memset(plan, 0, sizeof(*plan));

    for (uint32_t p = 0u; p < kT16R; ++p) {
        plan->V[p][p] = 1u;
    }
    for (uint32_t c = kT16R; c < kT16N; ++c) {
        uint8_t raw[kT16R];
        uint8_t col_sum = 0u;
        for (uint32_t p = 0u; p < kT16R; ++p) {
            raw[p] = gf8_inv(static_cast<uint8_t>(p ^ c));
            col_sum = static_cast<uint8_t>(col_sum ^ raw[p]);
        }
        if (col_sum == 0u) {
            return LYNX_INTERNAL_ERROR;
        }
        const uint8_t inv_sum = gf8_inv(col_sum);
        for (uint32_t p = 0u; p < kT16R; ++p) {
            plan->V[p][c] = gf8_mul(raw[p], inv_sum);
        }
    }

    plan->gamma = e16_gamma();
    if (!e16_inv(plan->gamma, &plan->gamma_inv)) {
        return LYNX_INTERNAL_ERROR;
    }
    const E16 g2 = e16_mul(plan->gamma, plan->gamma);
    if (!e16_inv(e16_add(e16_one(), g2), &plan->inv_one_plus_g2)) {
        return LYNX_INTERNAL_ERROR;
    }

    for (uint32_t c = 0u; c < kT16N; ++c) {
        const uint32_t g = c % kT16Alpha;
        const E16 diag = e16_add(e16_from_scalar(plan->V[g][c]), plan->gamma);
        if (!e16_inv(diag, &plan->single_diag_inv[c])) {
            return LYNX_INTERNAL_ERROR;
        }
    }

    plan->gamma_pows[0] = e16_one();
    for (uint32_t j = 1u; j <= 16u; ++j) {
        plan->gamma_pows[j] = e16_mul_gamma(plan->gamma_pows[j - 1u]);
    }
    uint8_t mat_gp[256];
    uint8_t inv_gp[256];
    uint8_t work_gp[256];
    for (uint32_t row = 0u; row < 16u; ++row) {
        for (uint32_t col = 0u; col < 16u; ++col) {
            mat_gp[row * 16u + col] = plan->gamma_pows[col].c[row];
        }
    }
    if (!gf8_mat_inv(mat_gp, inv_gp, 16u, work_gp)) {
        return LYNX_INTERNAL_ERROR;
    }
    for (uint32_t j = 0u; j < 16u; ++j) {
        for (uint32_t row = 0u; row < 16u; ++row) {
            plan->gp_inv[j][row] = inv_gp[j * 16u + row];
        }
        uint8_t acc = 0u;
        for (uint32_t row = 0u; row < 16u; ++row) {
            acc = static_cast<uint8_t>(
                acc ^ gf8_mul(plan->gp_inv[j][row], plan->gamma_pows[16].c[row]));
        }
        plan->c_min[j] = acc;
    }
    return LYNX_SUCCESS;
}

size_t t16_scratch_bytes() noexcept {
    return 3u * 256u * 256u;
}

LynxResult t16_encode(const FlatT16Plan& plan,
                      const uint8_t* const* data_shards,
                      uint8_t* const* parity_shards,
                      size_t subpacket_bytes) noexcept {
    size_t shard_bytes = 0u;
    const LynxResult sz_r = check_t16_subpacket(subpacket_bytes, &shard_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (data_shards == nullptr || parity_shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    for (uint32_t d = 0u; d < kT16K; ++d) {
        if (data_shards[d] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
    }
    const ByteSpan meta_in[3] = {
        {&plan, sizeof(plan)},
        {data_shards, static_cast<size_t>(kT16K) * sizeof(const uint8_t*)},
        {parity_shards, static_cast<size_t>(kT16R) * sizeof(uint8_t*)},
    };
    for (uint32_t p = 0u; p < kT16R; ++p) {
        if (parity_shards[p] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (span_overlaps_any(parity_shards[p], shard_bytes, meta_in, 3u)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t d = 0u; d < kT16K; ++d) {
            if (spans_overlap(parity_shards[p], shard_bytes, data_shards[d], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
        for (uint32_t p2 = p + 1u; p2 < kT16R; ++p2) {
            if (spans_overlap(parity_shards[p], shard_bytes, parity_shards[p2], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }

    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    E16 Cp[kT16R][kT16Alpha];
    E16 Y0[kT16Alpha][kT16Alpha];

    for (size_t st = 0u; st < num_stripes; ++st) {
        for (uint32_t p = 0u; p < kT16R; ++p) {
            for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                Cp[p][t] = e16_zero();
            }
        }
        for (uint32_t d = 0u; d < kT16K; ++d) {
            const uint32_t alg_col = kT16R + d;
            const uint8_t* ds = data_shards[d];
            for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                const E16 xd = load_e16(ds + static_cast<size_t>(t) * subpacket_bytes, st);
                if (e16_is_zero(xd)) {
                    continue;
                }
                for (uint32_t p = 0u; p < kT16R; ++p) {
                    const uint8_t v = plan.V[p][alg_col];
                    if (v != 0u) {
                        Cp[p][t] = e16_add(Cp[p][t], e16_scale(v, xd));
                    }
                }
            }
        }

        for (uint32_t g = 0u; g < kT16Alpha; ++g) {
            for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                E16 acc = Cp[g][t];
                for (uint32_t m = 0u; m < 4u; ++m) {
                    const uint32_t d = g + 16u * m;
                    acc = e16_add(acc, load_e16(
                        data_shards[d] + static_cast<size_t>(t) * subpacket_bytes, st));
                }
                Y0[g][t] = acc;
            }
        }

        for (uint32_t p = 0u; p < kT16R; ++p) {
            uint8_t* ps = parity_shards[p];
            for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                const E16 num = e16_add(Y0[t][p], e16_mul_gamma(Y0[p][t]));
                const E16 y = e16_mul(num, plan.inv_one_plus_g2);
                const E16 xp = e16_add(Cp[p][t], e16_mul_gamma(y));
                store_e16(ps + static_cast<size_t>(t) * subpacket_bytes, st, xp);
            }
        }
    }
    return LYNX_SUCCESS;
}

LynxResult t16_verify(const FlatT16Plan& plan,
                      const uint8_t* const* shards,
                      size_t subpacket_bytes) noexcept {
    const LynxResult sz_r = check_t16_subpacket(subpacket_bytes, nullptr);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    for (uint32_t i = 0u; i < kT16N; ++i) {
        if (shards[i] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
    }

    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    E16 UX[kT16Alpha][kT16Alpha];

    for (size_t st = 0u; st < num_stripes; ++st) {
        for (uint32_t g = 0u; g < kT16Alpha; ++g) {
            for (uint32_t p = 0u; p < kT16Alpha; ++p) {
                E16 s = e16_zero();
                for (uint32_t m = 0u; m < 5u; ++m) {
                    const uint32_t ext = t16_alg_to_ext(g + 16u * m);
                    s = e16_add(s, load_e16(
                        shards[ext] + static_cast<size_t>(p) * subpacket_bytes, st));
                }
                UX[g][p] = s;
            }
        }
        for (uint32_t p = 0u; p < kT16R; ++p) {
            for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                E16 acc = e16_mul_gamma(UX[t][p]);
                for (uint32_t c = 0u; c < kT16N; ++c) {
                    const uint8_t v = plan.V[p][c];
                    if (v != 0u) {
                        const uint32_t ext = t16_alg_to_ext(c);
                        acc = e16_add(acc, e16_scale(v, load_e16(
                            shards[ext] + static_cast<size_t>(t) * subpacket_bytes, st)));
                    }
                }
                if (!e16_is_zero(acc)) {
                    return LYNX_INTEGRITY_FAILURE;
                }
            }
        }
    }
    return LYNX_SUCCESS;
}

LynxResult t16_repair_single_planes(const FlatT16Plan& plan,
                                    uint32_t target_ext,
                                    const uint8_t* const helper_planes[kT16N][kT16Alpha],
                                    uint8_t* target_out,
                                    size_t subpacket_bytes,
                                    uint32_t* out_planes_read) noexcept {
    size_t shard_bytes = 0u;
    const LynxResult sz_r = check_t16_subpacket(subpacket_bytes, &shard_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (target_ext >= kT16N || helper_planes == nullptr || target_out == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }

    const uint32_t f_alg = t16_ext_to_alg(target_ext);
    const uint32_t g = f_alg % kT16Alpha;

    const ByteSpan out_spans[2] = {
        {target_out, shard_bytes},
        {out_planes_read, (out_planes_read != nullptr) ? sizeof(uint32_t) : 0u},
    };
    const ByteSpan meta_in[2] = {
        {&plan, sizeof(plan)},
        {helper_planes, static_cast<size_t>(kT16N) * kT16Alpha * sizeof(const uint8_t*)},
    };
    if (spans_pairwise_overlap(out_spans, 2u) ||
        spans_lists_overlap(out_spans, 2u, meta_in, 2u)) {
        return LYNX_OVERLAP;
    }

    uint32_t planes_read = 0u;
    for (uint32_t c = 0u; c < kT16N; ++c) {
        if (c == f_alg) {
            continue;
        }
        const uint32_t ext = t16_alg_to_ext(c);
        if ((c % kT16Alpha) == g) {
            for (uint32_t p = 0u; p < kT16Alpha; ++p) {
                if (helper_planes[ext][p] == nullptr) {
                    return LYNX_INVALID_ARGUMENT;
                }
                if (span_overlaps_any(helper_planes[ext][p], subpacket_bytes, out_spans, 2u)) {
                    return LYNX_OVERLAP;
                }
            }
            planes_read += kT16Alpha;
        } else {
            if (helper_planes[ext][g] == nullptr) {
                return LYNX_INVALID_ARGUMENT;
            }
            if (span_overlaps_any(helper_planes[ext][g], subpacket_bytes, out_spans, 2u)) {
                return LYNX_OVERLAP;
            }
            planes_read += 1u;
        }
    }

    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    const E16 diag_inv = plan.single_diag_inv[f_alg];

    for (size_t st = 0u; st < num_stripes; ++st) {
        E16 rhs[kT16Alpha];
        for (uint32_t p = 0u; p < kT16Alpha; ++p) {
            rhs[p] = e16_zero();
        }

        for (uint32_t c = 0u; c < kT16N; ++c) {
            if (c == f_alg) {
                continue;
            }
            const uint32_t ext = t16_alg_to_ext(c);
            const E16 x_cg = load_e16(helper_planes[ext][g], st);
            if (e16_is_zero(x_cg)) {
                continue;
            }
            for (uint32_t p = 0u; p < kT16R; ++p) {
                const uint8_t v = plan.V[p][c];
                if (v != 0u) {
                    rhs[p] = e16_add(rhs[p], e16_scale(v, x_cg));
                }
            }
        }

        for (uint32_t p = 0u; p < kT16Alpha; ++p) {
            E16 gsum = e16_zero();
            for (uint32_t m = 0u; m < 5u; ++m) {
                const uint32_t c = g + 16u * m;
                if (c == f_alg) {
                    continue;
                }
                const uint32_t ext = t16_alg_to_ext(c);
                gsum = e16_add(gsum, load_e16(helper_planes[ext][p], st));
            }
            rhs[p] = e16_add(rhs[p], e16_mul_gamma(gsum));
        }

        const E16 x_fg = e16_mul(rhs[g], diag_inv);
        store_e16(target_out + static_cast<size_t>(g) * subpacket_bytes, st, x_fg);

        for (uint32_t p = 0u; p < kT16Alpha; ++p) {
            if (p == g) {
                continue;
            }
            const E16 num = e16_add(rhs[p], e16_scale(plan.V[p][f_alg], x_fg));
            const E16 x_fp = e16_mul(num, plan.gamma_inv);
            store_e16(target_out + static_cast<size_t>(p) * subpacket_bytes, st, x_fp);
        }
    }

    if (out_planes_read != nullptr) {
        *out_planes_read = planes_read;
    }
    return LYNX_SUCCESS;
}

LynxResult t16_repair_single(const FlatT16Plan& plan,
                             uint32_t target_ext,
                             const uint8_t* const* shards,
                             uint8_t* target_out,
                             size_t subpacket_bytes,
                             uint32_t* out_planes_read) noexcept {
    size_t shard_bytes = 0u;
    const LynxResult sz_r = check_t16_subpacket(subpacket_bytes, &shard_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (target_ext >= kT16N || shards == nullptr || target_out == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const ByteSpan out_spans[2] = {
        {target_out, shard_bytes},
        {out_planes_read, (out_planes_read != nullptr) ? sizeof(uint32_t) : 0u},
    };
    const ByteSpan meta_in[2] = {
        {&plan, sizeof(plan)},
        {shards, static_cast<size_t>(kT16N) * sizeof(const uint8_t*)},
    };
    if (spans_pairwise_overlap(out_spans, 2u) ||
        spans_lists_overlap(out_spans, 2u, meta_in, 2u)) {
        return LYNX_OVERLAP;
    }
    const uint32_t g = t16_ext_group(target_ext);
    const uint8_t* helper_planes[kT16N][kT16Alpha];
    memset(helper_planes, 0, sizeof(helper_planes));
    for (uint32_t ext = 0u; ext < kT16N; ++ext) {
        if (ext == target_ext) {
            continue;
        }
        if (shards[ext] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (span_overlaps_any(shards[ext], shard_bytes, out_spans, 2u)) {
            return LYNX_OVERLAP;
        }
        if (t16_ext_group(ext) == g) {
            for (uint32_t p = 0u; p < kT16Alpha; ++p) {
                helper_planes[ext][p] = shards[ext] + static_cast<size_t>(p) * subpacket_bytes;
            }
        } else {
            helper_planes[ext][g] = shards[ext] + static_cast<size_t>(g) * subpacket_bytes;
        }
    }
    return t16_repair_single_planes(plan, target_ext, helper_planes, target_out,
                                    subpacket_bytes, out_planes_read);
}

LynxResult t16_repair_two_cross_group_planes(const FlatT16Plan& plan,
                                             uint32_t target1_ext,
                                             uint32_t target2_ext,
                                             const uint8_t* const helper_planes[kT16N][kT16Alpha],
                                             uint8_t* target1_out,
                                             uint8_t* target2_out,
                                             size_t subpacket_bytes,
                                             uint32_t* out_planes_read) noexcept {
    size_t shard_bytes = 0u;
    const LynxResult sz_r = check_t16_subpacket(subpacket_bytes, &shard_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (target1_ext >= kT16N || target2_ext >= kT16N || target1_ext == target2_ext ||
        helper_planes == nullptr || target1_out == nullptr || target2_out == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const uint32_t f1 = t16_ext_to_alg(target1_ext);
    const uint32_t f2 = t16_ext_to_alg(target2_ext);
    const uint32_t g1 = f1 % kT16Alpha;
    const uint32_t g2 = f2 % kT16Alpha;
    if (g1 == g2) {
        return LYNX_INVALID_ARGUMENT;
    }
    const ByteSpan out_spans[3] = {
        {target1_out, shard_bytes},
        {target2_out, shard_bytes},
        {out_planes_read, (out_planes_read != nullptr) ? sizeof(uint32_t) : 0u},
    };
    const ByteSpan meta_in[2] = {
        {&plan, sizeof(plan)},
        {helper_planes, static_cast<size_t>(kT16N) * kT16Alpha * sizeof(const uint8_t*)},
    };
    if (spans_pairwise_overlap(out_spans, 3u) ||
        spans_lists_overlap(out_spans, 3u, meta_in, 2u)) {
        return LYNX_OVERLAP;
    }

    uint32_t planes_read = 0u;
    for (uint32_t c = 0u; c < kT16N; ++c) {
        if (c == f1 || c == f2) {
            continue;
        }
        const uint32_t ext = t16_alg_to_ext(c);
        const uint32_t gc = c % kT16Alpha;
        if (gc == g1 || gc == g2) {
            for (uint32_t p = 0u; p < kT16Alpha; ++p) {
                if (helper_planes[ext][p] == nullptr) {
                    return LYNX_INVALID_ARGUMENT;
                }
                if (span_overlaps_any(helper_planes[ext][p], subpacket_bytes, out_spans, 3u)) {
                    return LYNX_OVERLAP;
                }
            }
            planes_read += kT16Alpha;
        } else {
            if (helper_planes[ext][g1] == nullptr || helper_planes[ext][g2] == nullptr) {
                return LYNX_INVALID_ARGUMENT;
            }
            if (span_overlaps_any(helper_planes[ext][g1], subpacket_bytes, out_spans, 3u) ||
                span_overlaps_any(helper_planes[ext][g2], subpacket_bytes, out_spans, 3u)) {
                return LYNX_OVERLAP;
            }
            planes_read += 2u;
        }
    }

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

    if (!e16_mat4_inv(mat4, inv4)) {
        return LYNX_INTERNAL_ERROR;
    }

    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    for (size_t st = 0u; st < num_stripes; ++st) {
        E16 rhs1[kT16Alpha];
        E16 rhs2[kT16Alpha];
        for (uint32_t p = 0u; p < kT16Alpha; ++p) {
            rhs1[p] = e16_zero();
            rhs2[p] = e16_zero();
        }
        for (uint32_t c = 0u; c < kT16N; ++c) {
            if (c == f1 || c == f2) {
                continue;
            }
            const uint32_t ext = t16_alg_to_ext(c);
            const E16 x_g1 = load_e16(helper_planes[ext][g1], st);
            const E16 x_g2 = load_e16(helper_planes[ext][g2], st);
            for (uint32_t p = 0u; p < kT16R; ++p) {
                const uint8_t v = plan.V[p][c];
                if (v != 0u) {
                    if (!e16_is_zero(x_g1)) {
                        rhs1[p] = e16_add(rhs1[p], e16_scale(v, x_g1));
                    }
                    if (!e16_is_zero(x_g2)) {
                        rhs2[p] = e16_add(rhs2[p], e16_scale(v, x_g2));
                    }
                }
            }
        }
        for (uint32_t p = 0u; p < kT16Alpha; ++p) {
            E16 sum1 = e16_zero();
            E16 sum2 = e16_zero();
            for (uint32_t m = 0u; m < 5u; ++m) {
                const uint32_t c1 = g1 + 16u * m;
                if (c1 != f1) {
                    sum1 = e16_add(sum1, load_e16(helper_planes[t16_alg_to_ext(c1)][p], st));
                }
                const uint32_t c2 = g2 + 16u * m;
                if (c2 != f2) {
                    sum2 = e16_add(sum2, load_e16(helper_planes[t16_alg_to_ext(c2)][p], st));
                }
            }
            rhs1[p] = e16_add(rhs1[p], e16_mul_gamma(sum1));
            rhs2[p] = e16_add(rhs2[p], e16_mul_gamma(sum2));
        }

        const E16 core_rhs[4] = {rhs1[g1], rhs1[g2], rhs2[g1], rhs2[g2]};
        E16 u[4];
        for (uint32_t r = 0u; r < 4u; ++r) {
            E16 acc = e16_zero();
            for (uint32_t c = 0u; c < 4u; ++c) {
                acc = e16_add(acc, e16_mul(inv4[r][c], core_rhs[c]));
            }
            u[r] = acc;
        }

        store_e16(target1_out + static_cast<size_t>(g1) * subpacket_bytes, st, u[0]);
        store_e16(target2_out + static_cast<size_t>(g1) * subpacket_bytes, st, u[1]);
        store_e16(target1_out + static_cast<size_t>(g2) * subpacket_bytes, st, u[2]);
        store_e16(target2_out + static_cast<size_t>(g2) * subpacket_bytes, st, u[3]);

        for (uint32_t p = 0u; p < kT16Alpha; ++p) {
            if (p == g1 || p == g2) {
                continue;
            }
            const E16 num1 = e16_add(rhs1[p],
                e16_add(e16_scale(plan.V[p][f1], u[0]), e16_scale(plan.V[p][f2], u[1])));
            const E16 num2 = e16_add(rhs2[p],
                e16_add(e16_scale(plan.V[p][f1], u[2]), e16_scale(plan.V[p][f2], u[3])));
            store_e16(target1_out + static_cast<size_t>(p) * subpacket_bytes, st,
                      e16_mul(num1, plan.gamma_inv));
            store_e16(target2_out + static_cast<size_t>(p) * subpacket_bytes, st,
                      e16_mul(num2, plan.gamma_inv));
        }
    }

    if (out_planes_read != nullptr) {
        *out_planes_read = planes_read;
    }
    return LYNX_SUCCESS;
}

LynxResult t16_repair_two_same_group_planes(const FlatT16Plan& plan,
                                            uint32_t target1_ext,
                                            uint32_t target2_ext,
                                            const uint8_t* const helper_planes[kT16N][kT16Alpha],
                                            uint8_t* target1_out,
                                            uint8_t* target2_out,
                                            size_t subpacket_bytes,
                                            void* scratch,
                                            size_t scratch_bytes,
                                            uint32_t* out_planes_read) noexcept {
    size_t shard_bytes = 0u;
    const LynxResult sz_r = check_t16_subpacket(subpacket_bytes, &shard_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    const size_t req_scratch = t16_scratch_bytes();
    if (target1_ext >= kT16N || target2_ext >= kT16N || target1_ext == target2_ext ||
        helper_planes == nullptr || target1_out == nullptr || target2_out == nullptr ||
        scratch == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (scratch_bytes < req_scratch) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    const uint32_t fa = t16_ext_to_alg(target1_ext);
    const uint32_t fb = t16_ext_to_alg(target2_ext);
    const uint32_t g = fa % kT16Alpha;
    if ((fb % kT16Alpha) != g) {
        return LYNX_INVALID_ARGUMENT;
    }
    const ByteSpan out_spans[4] = {
        {target1_out, shard_bytes},
        {target2_out, shard_bytes},
        {scratch, req_scratch},
        {out_planes_read, (out_planes_read != nullptr) ? sizeof(uint32_t) : 0u},
    };
    const ByteSpan meta_in[2] = {
        {&plan, sizeof(plan)},
        {helper_planes, static_cast<size_t>(kT16N) * kT16Alpha * sizeof(const uint8_t*)},
    };
    if (spans_pairwise_overlap(out_spans, 4u) ||
        spans_lists_overlap(out_spans, 4u, meta_in, 2u)) {
        return LYNX_OVERLAP;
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
    sort_u32(E_Q, 13u);

    uint8_t is_omit_Q[kT16N];
    memset(is_omit_Q, 0, sizeof(is_omit_Q));
    for (uint32_t i = 0u; i < 13u; ++i) {
        is_omit_Q[E_Q[i]] = 1u;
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
            if (j_bit == 0u) {
                j_bit = bits3[i];
            } else {
                k_bit = bits3[i];
            }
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

    uint32_t planes_read = 0u;
    for (uint32_t qi = 0u; qi < 13u; ++qi) {
        const uint32_t q_pl = Q_list[qi];
        for (uint32_t c = 0u; c < kT16N; ++c) {
            if (is_omit_Q[c] != 0u) {
                continue;
            }
            const uint8_t* hp = helper_planes[t16_alg_to_ext(c)][q_pl];
            if (hp == nullptr) {
                return LYNX_INVALID_ARGUMENT;
            }
            if (span_overlaps_any(hp, subpacket_bytes, out_spans, 4u)) {
                return LYNX_OVERLAP;
            }
            ++planes_read;
        }
    }
    for (uint32_t ti = 0u; ti < 3u; ++ti) {
        const uint32_t t_pl = T_set[ti];
        for (uint32_t c = 0u; c < kT16N; ++c) {
            if (is_omit_T[c] != 0u) {
                continue;
            }
            const uint8_t* hp = helper_planes[t16_alg_to_ext(c)][t_pl];
            if (hp == nullptr) {
                return LYNX_INVALID_ARGUMENT;
            }
            if (span_overlaps_any(hp, subpacket_bytes, out_spans, 4u)) {
                return LYNX_OVERLAP;
            }
            ++planes_read;
        }
    }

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

    uint8_t* m_sys = static_cast<uint8_t*>(scratch);
    uint8_t* m_inv = m_sys + 256u * 256u;
    uint8_t* work256 = m_inv + 256u * 256u;
    if (!build_gamma_recurrence_inv(plan, 13u, B_Q, m_sys, m_inv, work256)) {
        return LYNX_INTERNAL_ERROR;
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

    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    struct StripeScratch {
        E16 S_kn_Q[13][13];
        E16 Vinv_S[13][13];
        uint8_t DQ_gb[16 * 169];
        E16 Y_Q[169];
        E16 X_rec_Q[kT16N][13];
        E16 UX_Q_on_T[13][3];
        uint8_t Y_layers[16][256];
    };
    static_assert(sizeof(StripeScratch) <= 256u * 256u, "StripeScratch must fit in 64 KiB m_sys");
    auto& [S_kn_Q, Vinv_S, DQ_gb, Y_Q, X_rec_Q, UX_Q_on_T, Y_layers] = stripe_scratch<StripeScratch>(m_sys);

    for (size_t st = 0u; st < num_stripes; ++st) {
        for (uint32_t ri = 0u; ri < 13u; ++ri) {
            const uint32_t p_row = Q_list[ri];
            for (uint32_t ci = 0u; ci < 13u; ++ci) {
                const uint32_t q_pl = Q_list[ci];
                E16 acc = e16_zero();
                E16 sum_u = e16_zero();
                for (uint32_t c = 0u; c < kT16N; ++c) {
                    if (is_omit_Q[c] != 0u) {
                        continue;
                    }
                    const uint32_t ext = t16_alg_to_ext(c);
                    const uint8_t v = plan.V[p_row][c];
                    if (v != 0u) {
                        acc = e16_add(acc, e16_scale(v, load_e16(helper_planes[ext][q_pl], st)));
                    }
                    if ((c % 16u) == q_pl) {
                        sum_u = e16_add(sum_u, load_e16(helper_planes[ext][p_row], st));
                    }
                }
                S_kn_Q[ri][ci] = e16_add(acc, e16_mul_gamma(sum_u));
            }
        }

        memset(DQ_gb, 0, sizeof(DQ_gb));
        for (uint32_t pe = 0u; pe < 13u; ++pe) {
            const uint32_t ge_pos = static_cast<uint32_t>(q_pos[E_Q[pe] % 16u]);
            for (uint32_t ci = 0u; ci < 13u; ++ci) {
                E16 acc = e16_zero();
                for (uint32_t ri = 0u; ri < 13u; ++ri) {
                    const uint8_t vi = V_QE_inv[pe * 13u + ri];
                    if (vi != 0u) {
                        acc = e16_add(acc, e16_scale(vi, S_kn_Q[ri][ci]));
                    }
                }
                Vinv_S[pe][ci] = acc;
                uint8_t gb[16];
                e16_to_gbasis(plan, acc, gb);
                for (uint32_t j = 0u; j < 16u; ++j) {
                    DQ_gb[j * 169u + ge_pos * 13u + ci] = static_cast<uint8_t>(
                        DQ_gb[j * 169u + ge_pos * 13u + ci] ^ gb[j]);
                }
            }
        }

        solve_gamma_recurrence(plan, 13u, B_Q, m_inv, DQ_gb, Y_Q, Y_layers);

        for (uint32_t ci = 0u; ci < 13u; ++ci) {
            const uint32_t q_pl = Q_list[ci];
            for (uint32_t c = 0u; c < kT16N; ++c) {
                if (is_omit_Q[c] == 0u) {
                    X_rec_Q[c][ci] = load_e16(helper_planes[t16_alg_to_ext(c)][q_pl], st);
                }
            }
            for (uint32_t pe = 0u; pe < 13u; ++pe) {
                E16 acc = Vinv_S[pe][ci];
                for (uint32_t ri = 0u; ri < 13u; ++ri) {
                    const uint8_t vi = V_QE_inv[pe * 13u + ri];
                    if (vi != 0u) {
                        acc = e16_add(acc, e16_scale(vi, e16_mul_gamma(Y_Q[ci * 13u + ri])));
                    }
                }
                X_rec_Q[E_Q[pe]][ci] = acc;
            }
            store_e16(target1_out + static_cast<size_t>(q_pl) * subpacket_bytes, st, X_rec_Q[fa][ci]);
            store_e16(target2_out + static_cast<size_t>(q_pl) * subpacket_bytes, st, X_rec_Q[fb][ci]);
        }

        for (uint32_t qi = 0u; qi < 13u; ++qi) {
            for (uint32_t ti = 0u; ti < 3u; ++ti) {
                const uint32_t t_pl = T_set[ti];
                E16 acc = e16_zero();
                for (uint32_t c = 0u; c < kT16N; ++c) {
                    const uint8_t v = plan.V[t_pl][c];
                    if (v != 0u) {
                        acc = e16_add(acc, e16_scale(v, X_rec_Q[c][qi]));
                    }
                }
                UX_Q_on_T[qi][ti] = e16_mul(acc, plan.gamma_inv);
            }
        }

        const uint32_t g_qpos = static_cast<uint32_t>(q_pos[g]);
        for (uint32_t ti = 0u; ti < 3u; ++ti) {
            const uint32_t t_pl = T_set[ti];
            E16 sum_ab = UX_Q_on_T[g_qpos][ti];
            for (uint32_t m = 0u; m < 5u; ++m) {
                const uint32_t c = g + 16u * m;
                if (c != fa && c != fb) {
                    sum_ab = e16_add(sum_ab, load_e16(helper_planes[t16_alg_to_ext(c)][t_pl], st));
                }
            }

            E16 rhs_p = e16_zero();
            for (uint32_t qi = 0u; qi < 13u; ++qi) {
                const uint32_t p_row = Q_list[qi];
                E16 ux_tp = e16_zero();
                for (uint32_t m = 0u; m < 5u; ++m) {
                    ux_tp = e16_add(ux_tp, X_rec_Q[t_pl + 16u * m][qi]);
                }
                rhs_p = e16_add(rhs_p, e16_scale(p_eval[p_row], e16_mul_gamma(ux_tp)));
            }
            for (uint32_t m = 0u; m < 5u; ++m) {
                const uint32_t c = g + 16u * m;
                if (c != fa && c != fb) {
                    rhs_p = e16_add(rhs_p, e16_scale(
                        p_eval[c], load_e16(helper_planes[t16_alg_to_ext(c)][t_pl], st)));
                }
            }
            for (uint32_t r_grp = 0u; r_grp < 16u; ++r_grp) {
                if (r_grp == g) {
                    continue;
                }
                E16 read_sum = e16_zero();
                for (uint32_t m = 0u; m < 5u; ++m) {
                    const uint32_t c = r_grp + 16u * m;
                    if (is_omit_T[c] == 0u) {
                        const E16 val = load_e16(helper_planes[t16_alg_to_ext(c)][t_pl], st);
                        rhs_p = e16_add(rhs_p, e16_scale(p_eval[c], val));
                        read_sum = e16_add(read_sum, val);
                    }
                }
                if (in_T[r_grp] == 0u) {
                    const E16 omit_sum = e16_add(UX_Q_on_T[static_cast<uint32_t>(q_pos[r_grp])][ti],
                                                 read_sum);
                    rhs_p = e16_add(rhs_p, e16_scale(p_eval[r_grp], omit_sum));
                }
            }

            const E16 rec_fa = e16_scale(inv_pdiff, e16_add(rhs_p, e16_scale(p_eval[fb], sum_ab)));
            const E16 rec_fb = e16_add(sum_ab, rec_fa);
            store_e16(target1_out + static_cast<size_t>(t_pl) * subpacket_bytes, st, rec_fa);
            store_e16(target2_out + static_cast<size_t>(t_pl) * subpacket_bytes, st, rec_fb);
        }
    }

    if (out_planes_read != nullptr) {
        *out_planes_read = planes_read;
    }
    return LYNX_SUCCESS;
}

LynxResult t16_range_repair_diagonal(const FlatT16Plan& plan,
                                     uint32_t target_data_ext,
                                     uint32_t plane_t,
                                     const uint8_t* const helper_at_plane[kT16N],
                                     uint8_t* out_plane,
                                     size_t subpacket_bytes,
                                     uint32_t* out_helpers_used) noexcept {
    const LynxResult sz_r = check_t16_subpacket(subpacket_bytes, nullptr);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (target_data_ext >= kT16K || plane_t >= kT16Alpha ||
        helper_at_plane == nullptr || out_plane == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }

    const ByteSpan out_spans[2] = {
        {out_plane, subpacket_bytes},
        {out_helpers_used, (out_helpers_used != nullptr) ? sizeof(uint32_t) : 0u},
    };
    const ByteSpan meta_in[2] = {
        {&plan, sizeof(plan)},
        {helper_at_plane, static_cast<size_t>(kT16N) * sizeof(const uint8_t*)},
    };
    if (spans_pairwise_overlap(out_spans, 2u) ||
        spans_lists_overlap(out_spans, 2u, meta_in, 2u)) {
        return LYNX_OVERLAP;
    }

    const uint32_t diag_par_ext = kT16K + plane_t;
    if (helper_at_plane[diag_par_ext] == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (span_overlaps_any(helper_at_plane[diag_par_ext], subpacket_bytes, out_spans, 2u)) {
        return LYNX_OVERLAP;
    }
    for (uint32_t d = 0u; d < kT16K; ++d) {
        if (d == target_data_ext) {
            continue;
        }
        if (helper_at_plane[d] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (span_overlaps_any(helper_at_plane[d], subpacket_bytes, out_spans, 2u)) {
            return LYNX_OVERLAP;
        }
    }

    const uint32_t f_alg = t16_ext_to_alg(target_data_ext);
    E16 target_coef = e16_from_scalar(plan.V[plane_t][f_alg]);
    if ((f_alg % kT16Alpha) == plane_t) {
        target_coef = e16_add(target_coef, plan.gamma);
    }
    E16 target_inv{};
    if (!e16_inv(target_coef, &target_inv)) {
        return LYNX_INTERNAL_ERROR;
    }

    const E16 par_coef = e16_add(e16_one(), plan.gamma);
    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    for (size_t st = 0u; st < num_stripes; ++st) {
        E16 acc = e16_mul(par_coef, load_e16(helper_at_plane[diag_par_ext], st));
        for (uint32_t d = 0u; d < kT16K; ++d) {
            if (d == target_data_ext) {
                continue;
            }
            const uint32_t c = kT16R + d;
            const E16 xd = load_e16(helper_at_plane[d], st);
            if (e16_is_zero(xd)) {
                continue;
            }
            acc = e16_add(acc, e16_scale(plan.V[plane_t][c], xd));
            if ((c % kT16Alpha) == plane_t) {
                acc = e16_add(acc, e16_mul_gamma(xd));
            }
        }
        store_e16(out_plane, st, e16_mul(acc, target_inv));
    }

    if (out_helpers_used != nullptr) {
        *out_helpers_used = 64u;
    }
    return LYNX_SUCCESS;
}

LynxResult t16_decode_erasures(const FlatT16Plan& plan,
                               uint8_t* const* shards,
                               const uint32_t* erasure_pos_ext,
                               uint32_t erasure_count,
                               size_t subpacket_bytes,
                               void* scratch,
                               size_t scratch_bytes) noexcept {
    size_t shard_bytes = 0u;
    const LynxResult sz_r = check_t16_subpacket(subpacket_bytes, &shard_bytes);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (shards == nullptr || (erasure_count > 0u && erasure_pos_ext == nullptr)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (erasure_count > kT16R) {
        return LYNX_UNCORRECTABLE;
    }
    if (erasure_count == 0u) {
        return t16_verify(plan, shards, subpacket_bytes);
    }

    const size_t req_scratch = t16_scratch_bytes();
    if (scratch == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (scratch_bytes < req_scratch) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    uint8_t is_orig_erased[kT16N];
    memset(is_orig_erased, 0, sizeof(is_orig_erased));
    uint32_t E_alg[kT16R];
    uint32_t eras_ext_local[kT16R];
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        const uint32_t ext = erasure_pos_ext[i];
        if (ext >= kT16N) {
            return LYNX_INVALID_ARGUMENT;
        }
        const uint32_t alg = t16_ext_to_alg(ext);
        if (is_orig_erased[alg] != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
        is_orig_erased[alg] = 1u;
        E_alg[i] = alg;
        eras_ext_local[i] = ext;
    }
    const ByteSpan meta_in[3] = {
        {&plan, sizeof(plan)},
        {shards, static_cast<size_t>(kT16N) * sizeof(uint8_t*)},
        {erasure_pos_ext, static_cast<size_t>(erasure_count) * sizeof(uint32_t)},
    };
    if (span_overlaps_any(scratch, req_scratch, meta_in, 3u)) {
        return LYNX_OVERLAP;
    }
    for (uint32_t ext = 0u; ext < kT16N; ++ext) {
        if (shards[ext] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(scratch, req_scratch, shards[ext], shard_bytes)) {
            return LYNX_OVERLAP;
        }
    }
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        const uint32_t ei = eras_ext_local[i];
        if (span_overlaps_any(shards[ei], shard_bytes, meta_in, 3u)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t ext = 0u; ext < kT16N; ++ext) {
            if (ext != ei && spans_overlap(shards[ei], shard_bytes, shards[ext], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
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

    uint8_t* m_sys = static_cast<uint8_t*>(scratch);
    uint8_t* m_inv = m_sys + 256u * 256u;
    uint8_t* work256 = m_inv + 256u * 256u;
    if (!build_gamma_recurrence_inv(plan, 16u, B, m_sys, m_inv, work256)) {
        return LYNX_INTERNAL_ERROR;
    }

    const size_t num_stripes = subpacket_bytes / kT16SymbolBytes;
    struct StripeScratch {
        E16 S_known[kT16R][kT16Alpha];
        E16 VE_inv_S[kT16R][kT16Alpha];
        uint8_t D_gamma[16 * 256];
        E16 Y_rec[256];
        E16 X_rec[kT16R][kT16Alpha];
        uint8_t Y_layers[16][256];
        E16 UX[kT16Alpha][kT16Alpha];
    };
    static_assert(sizeof(StripeScratch) <= 256u * 256u, "StripeScratch must fit in 64 KiB m_sys");
    auto& [S_known, VE_inv_S, D_gamma, Y_rec, X_rec, Y_layers, UX] = stripe_scratch<StripeScratch>(m_sys);

    auto solve_stripe = [&](size_t st) noexcept {
        for (uint32_t row = 0u; row < kT16R; ++row) {
            for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                E16 acc = e16_zero();
                E16 sum_u = e16_zero();
                for (uint32_t c = 0u; c < kT16N; ++c) {
                    if (is_in_E16[c] != 0u) {
                        continue;
                    }
                    const uint32_t ext = t16_alg_to_ext(c);
                    const uint8_t v = plan.V[row][c];
                    if (v != 0u) {
                        acc = e16_add(acc, e16_scale(v, load_e16(
                            shards[ext] + static_cast<size_t>(t) * subpacket_bytes, st)));
                    }
                    if ((c % kT16Alpha) == t) {
                        sum_u = e16_add(sum_u, load_e16(
                            shards[ext] + static_cast<size_t>(row) * subpacket_bytes, st));
                    }
                }
                S_known[row][t] = e16_add(acc, e16_mul_gamma(sum_u));
            }
        }

        memset(D_gamma, 0, sizeof(D_gamma));
        for (uint32_t pe = 0u; pe < kT16R; ++pe) {
            const uint32_t ge = E_alg[pe] % kT16Alpha;
            for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                E16 acc = e16_zero();
                for (uint32_t row = 0u; row < kT16R; ++row) {
                    const uint8_t vi = V_E_inv[pe * 16u + row];
                    if (vi != 0u) {
                        acc = e16_add(acc, e16_scale(vi, S_known[row][t]));
                    }
                }
                VE_inv_S[pe][t] = acc;
                uint8_t gb[16];
                e16_to_gbasis(plan, acc, gb);
                for (uint32_t j = 0u; j < 16u; ++j) {
                    D_gamma[j * 256u + ge * 16u + t] = static_cast<uint8_t>(
                        D_gamma[j * 256u + ge * 16u + t] ^ gb[j]);
                }
            }
        }

        solve_gamma_recurrence(plan, 16u, B, m_inv, D_gamma, Y_rec, Y_layers);

        for (uint32_t pe = 0u; pe < kT16R; ++pe) {
            for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                E16 val = VE_inv_S[pe][t];
                for (uint32_t cp = 0u; cp < kT16R; ++cp) {
                    const uint8_t vi = V_E_inv[pe * 16u + cp];
                    if (vi != 0u) {
                        val = e16_add(val, e16_scale(vi, e16_mul_gamma(Y_rec[t * 16u + cp])));
                    }
                }
                X_rec[pe][t] = val;
            }
        }
    };

    for (size_t st = 0u; st < num_stripes; ++st) {
        solve_stripe(st);
        for (uint32_t pe = erasure_count; pe < kT16R; ++pe) {
            const uint32_t ext = t16_alg_to_ext(E_alg[pe]);
            for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                const E16 actual = load_e16(
                    shards[ext] + static_cast<size_t>(t) * subpacket_bytes, st);
                if (!e16_eq(X_rec[pe][t], actual)) {
                    return LYNX_INTEGRITY_FAILURE;
                }
            }
        }
        if (!verify_stripe_full(plan, shards, subpacket_bytes, st,
                                E_alg, erasure_count, X_rec, UX)) {
            return LYNX_INTEGRITY_FAILURE;
        }
        if (num_stripes == 1u) {
            for (uint32_t pe = 0u; pe < erasure_count; ++pe) {
                const uint32_t ext = t16_alg_to_ext(E_alg[pe]);
                for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                    store_e16(shards[ext] + static_cast<size_t>(t) * subpacket_bytes,
                              0u, X_rec[pe][t]);
                }
            }
            return LYNX_SUCCESS;
        }
    }

    for (size_t st = 0u; st < num_stripes; ++st) {
        solve_stripe(st);
        for (uint32_t pe = 0u; pe < erasure_count; ++pe) {
            const uint32_t ext = t16_alg_to_ext(E_alg[pe]);
            for (uint32_t t = 0u; t < kT16Alpha; ++t) {
                store_e16(shards[ext] + static_cast<size_t>(t) * subpacket_bytes,
                          st, X_rec[pe][t]);
            }
        }
    }
    return LYNX_SUCCESS;
}

} // namespace cyclic
} // namespace lynx
