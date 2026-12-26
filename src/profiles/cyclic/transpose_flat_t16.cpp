// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

#ifndef LYNX_ENFORCE_BASELINE_TU
#  define LYNX_ENFORCE_BASELINE_TU 1
#endif

#include "transpose_flat_t16.hpp"

#include <string.h>

namespace lynx {
namespace cyclic {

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

} // namespace cyclic
} // namespace lynx
