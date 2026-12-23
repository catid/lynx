/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * lrc_gf.cpp — Strict Baseline Scalar Field Arithmetic, Small Matrix Solvers,
 * KernelTable-Routed Bulk GF(2^32)/GF(2^64)/GF(2^256) Helpers & Overlap Guards.
 * Zero SIMD instructions, zero .init_array, zero COMDATs, zero heap allocations.
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "profiles/lrc/lrc_internal.hpp"

#include <cstring>

namespace lynx_internal {
namespace lrc {


uint8_t gf8_mul_s(uint8_t a, uint8_t b) noexcept {
    /* Table lookup into frozen A1 .rodata nibble tables (0 SIMD, O(1)). */
    return static_cast<uint8_t>(kGf8Tables.lo[a][b & 0x0Fu] ^ kGf8Tables.hi[a][b >> 4u]);
}

uint8_t gf8_pow_s(uint8_t a, uint32_t e) noexcept {
    uint8_t res = 1u;
    uint8_t base = a;
    while (e > 0u) {
        if ((e & 1u) != 0u) {
            res = gf8_mul_s(res, base);
        }
        base = gf8_mul_s(base, base);
        e >>= 1u;
    }
    return res;
}

uint8_t gf8_inv_s(uint8_t a) noexcept {
    if (a == 0u) {
        return 0u;
    }
    return gf8_pow_s(a, 254u);
}

uint16_t gf16_mul_s(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((a >> 8u) & 0xFFu);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>((b >> 8u) & 0xFFu);
    const uint8_t p0 = gf8_mul_s(a0, b0);
    const uint8_t p1 = gf8_mul_s(a1, b1);
    const uint8_t pm = gf8_mul_s(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    const uint8_t lo = static_cast<uint8_t>(p0 ^ kGf8Tables.x20[p1]);
    const uint8_t hi = static_cast<uint8_t>(pm ^ p0);
    return static_cast<uint16_t>(static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8u));
}

uint16_t gf16_inv_s(uint16_t a) noexcept {
    if (a == 0u) {
        return 0u;
    }
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>((a >> 8u) & 0xFFu);
    const uint8_t conj_lo = static_cast<uint8_t>(a0 ^ a1);
    const uint8_t conj_hi = a1;
    const uint8_t norm = static_cast<uint8_t>(
        gf8_mul_s(a0, conj_lo) ^ kGf8Tables.x20[gf8_mul_s(a1, a1)]);
    const uint8_t ni = gf8_inv_s(norm);
    const uint8_t lo = gf8_mul_s(conj_lo, ni);
    const uint8_t hi = gf8_mul_s(conj_hi, ni);
    return static_cast<uint16_t>(static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8u));
}

uint16_t gf16_pow_s(uint16_t a, uint32_t e) noexcept {
    uint16_t res = 1u;
    uint16_t base = a;
    while (e > 0u) {
        if ((e & 1u) != 0u) {
            res = gf16_mul_s(res, base);
        }
        base = gf16_mul_s(base, base);
        e >>= 1u;
    }
    return res;
}


bool mat_inv_gf8(uint8_t* mat, uint8_t* inv_out, std::size_t n) noexcept {
    if (n == 0u || n > 24u) {
        return false;
    }
    std::memset(inv_out, 0, n * n);
    for (std::size_t i = 0u; i < n; ++i) {
        inv_out[i * n + i] = 1u;
    }
    for (std::size_t col = 0u; col < n; ++col) {
        std::size_t piv = col;
        while (piv < n && mat[piv * n + col] == 0u) {
            ++piv;
        }
        if (piv == n) {
            return false;
        }
        if (piv != col) {
            for (std::size_t j = 0u; j < n; ++j) {
                const uint8_t t0 = mat[col * n + j];
                mat[col * n + j] = mat[piv * n + j];
                mat[piv * n + j] = t0;
                const uint8_t t1 = inv_out[col * n + j];
                inv_out[col * n + j] = inv_out[piv * n + j];
                inv_out[piv * n + j] = t1;
            }
        }
        const uint8_t iv = gf8_inv_s(mat[col * n + col]);
        for (std::size_t j = 0u; j < n; ++j) {
            mat[col * n + j] = gf8_mul_s(mat[col * n + j], iv);
            inv_out[col * n + j] = gf8_mul_s(inv_out[col * n + j], iv);
        }
        for (std::size_t r = 0u; r < n; ++r) {
            if (r == col) {
                continue;
            }
            const uint8_t f = mat[r * n + col];
            if (f == 0u) {
                continue;
            }
            for (std::size_t j = 0u; j < n; ++j) {
                mat[r * n + j] ^= gf8_mul_s(f, mat[col * n + j]);
                inv_out[r * n + j] ^= gf8_mul_s(f, inv_out[col * n + j]);
            }
        }
    }
    return true;
}

bool mat_inv_gf16(uint16_t* mat, uint16_t* inv_out, std::size_t n) noexcept {
    if (n == 0u || n > 24u) {
        return false;
    }
    std::memset(inv_out, 0, n * n * sizeof(uint16_t));
    for (std::size_t i = 0u; i < n; ++i) {
        inv_out[i * n + i] = 1u;
    }
    for (std::size_t col = 0u; col < n; ++col) {
        std::size_t piv = col;
        while (piv < n && mat[piv * n + col] == 0u) {
            ++piv;
        }
        if (piv == n) {
            return false;
        }
        if (piv != col) {
            for (std::size_t j = 0u; j < n; ++j) {
                const uint16_t t0 = mat[col * n + j];
                mat[col * n + j] = mat[piv * n + j];
                mat[piv * n + j] = t0;
                const uint16_t t1 = inv_out[col * n + j];
                inv_out[col * n + j] = inv_out[piv * n + j];
                inv_out[piv * n + j] = t1;
            }
        }
        const uint16_t iv = gf16_inv_s(mat[col * n + col]);
        for (std::size_t j = 0u; j < n; ++j) {
            if (mat[col * n + j] != 0u) {
                mat[col * n + j] = gf16_mul_s(mat[col * n + j], iv);
            }
            if (inv_out[col * n + j] != 0u) {
                inv_out[col * n + j] = gf16_mul_s(inv_out[col * n + j], iv);
            }
        }
        for (std::size_t r = 0u; r < n; ++r) {
            if (r == col) {
                continue;
            }
            const uint16_t f = mat[r * n + col];
            if (f == 0u) {
                continue;
            }
            for (std::size_t j = 0u; j < n; ++j) {
                if (mat[col * n + j] != 0u) {
                    mat[r * n + j] ^= gf16_mul_s(f, mat[col * n + j]);
                }
                if (inv_out[col * n + j] != 0u) {
                    inv_out[r * n + j] ^= gf16_mul_s(f, inv_out[col * n + j]);
                }
            }
        }
    }
    return true;
}


const KernelTable& resolve_kt(const KernelTable* kt) noexcept {
    return (kt != nullptr) ? *kt : active_kernel_table();
}

bool span_valid(const void* ptr, std::size_t len) noexcept {
    if (len == 0u) {
        return true;
    }
    if (ptr == nullptr) {
        return false;
    }
    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(ptr);
    return len <= (UINTPTR_MAX - base);
}

bool spans_overlap(const void* a, std::size_t la, const void* b, std::size_t lb) noexcept {
    if (la == 0u || lb == 0u || a == nullptr || b == nullptr) {
        return false;
    }
    const std::uintptr_t a0 = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t b0 = reinterpret_cast<std::uintptr_t>(b);
    if (a0 <= b0) {
        return la > static_cast<std::size_t>(b0 - a0);
    }
    return lb > static_cast<std::size_t>(a0 - b0);
}

uint8_t* align_up_64(void* ptr, std::size_t bytes, std::size_t* out_avail) noexcept {
    if (ptr == nullptr) {
        if (out_avail != nullptr) {
            *out_avail = 0u;
        }
        return nullptr;
    }
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uintptr_t rem  = addr & 63u;
    const std::size_t pad     = (rem == 0u) ? 0u : static_cast<std::size_t>(64u - rem);
    if (pad > bytes) {
        if (out_avail != nullptr) {
            *out_avail = 0u;
        }
        return nullptr;
    }
    if (out_avail != nullptr) {
        *out_avail = bytes - pad;
    }
    return reinterpret_cast<uint8_t*>(addr + pad);
}

std::size_t round_up_64(std::size_t n) noexcept {
    if (n > (SIZE_MAX - 63u)) {
        return SIZE_MAX;
    }
    return (n + 63u) & ~std::size_t(63u);
}

bool lrc_plan_valid(const LrcPlan* plan) noexcept {
    if (plan == nullptr || !span_valid(plan, sizeof(*plan)) || plan->magic != kLrcPlanMagic) {
        return false;
    }
    if (plan->k == 0u || plan->k > kLrcMaxNodes ||
        plan->l == 0u || plan->l > LrcPlan::kGroupCapacity ||
        plan->r == 0u || plan->r > kLrcMaxGlobalR ||
        plan->alpha == 0u || plan->alpha > kLrcMaxAlpha ||
        plan->symbol_bytes == 0u || plan->is_all_symbol > 1u) {
        return false;
    }
    const uint64_t n64 = static_cast<uint64_t>(plan->k) +
                         static_cast<uint64_t>(plan->l) +
                         static_cast<uint64_t>(plan->r);
    if (n64 != static_cast<uint64_t>(plan->n) || n64 > kLrcMaxNodes ||
        plan->distance != (plan->r + 2u)) {
        return false;
    }

    /* Variant-specific immutable geometry & field invariants */
    switch (plan->variant) {
        case LRC_VAR_P300_SUMRANK: {
            if (plan->alpha != 1u || plan->is_all_symbol != 0u || plan->r > 4u || plan->k < plan->l) {
                return false;
            }
            const uint64_t k64    = plan->k;
            const uint64_t l64    = plan->l;
            const uint32_t max_kg = static_cast<uint32_t>((k64 + l64 - 1u) / l64);
            const bool fits_q16   = (max_kg <= 15u && plan->l <= 14u);
            const bool fits_q256  = (plan->r <= 2u && max_kg <= 255u && plan->l <= 254u);
            if (!fits_q16 && !fits_q256) {
                return false;
            }
            const bool use_gf8      = (plan->r <= 2u && fits_q16);
            const uint32_t exp_bits = use_gf8 ? 8u : 16u;
            const uint32_t exp_sb   = use_gf8 ? 1u : 2u;
            if (plan->base_field_bits != exp_bits || plan->symbol_bytes != exp_sb) {
                return false;
            }
            break;
        }
        case LRC_VAR_P311_MR2_GF8: {
            if (plan->alpha != 1u || plan->is_all_symbol != 0u ||
                plan->l != 2u || plan->r == 0u || plan->r > 3u ||
                plan->k < 2u || plan->k > 20u ||
                plan->base_field_bits != 8u || plan->symbol_bytes != 1u) {
                return false;
            }
            break;
        }
        case LRC_VAR_P312_MR3_GF8: {
            if (plan->alpha != 1u || plan->is_all_symbol != 0u ||
                plan->l != 3u || plan->r == 0u || plan->r > 3u ||
                plan->k < 3u || plan->k > 21u ||
                plan->base_field_bits != 8u || plan->symbol_bytes != 1u) {
                return false;
            }
            break;
        }
        default:
            return false;
    }

    /* Verify exact canonical group partition & contiguous group_starts prefix sum */
    uint64_t sum_k = 0u;
    if (plan->is_all_symbol == 0u) {
        const uint32_t base_sz = plan->k / plan->l;
        const uint32_t rem_sz  = plan->k % plan->l;
        for (uint32_t g = 0u; g < plan->l; ++g) {
            const uint32_t exp_sz = base_sz + ((g < rem_sz) ? 1u : 0u);
            if (plan->group_sizes[g] != exp_sz || static_cast<uint64_t>(plan->group_starts[g]) != sum_k) {
                return false;
            }
            sum_k += static_cast<uint64_t>(exp_sz);
        }
    } else {
        /* All-symbol A32 / A64: group 0 has (9 - r) data nodes, groups 1..l-1 have 9 data nodes */
        for (uint32_t g = 0u; g < plan->l; ++g) {
            const uint32_t exp_sz = (g == 0u) ? (9u - plan->r) : 9u;
            if (plan->group_sizes[g] != exp_sz || static_cast<uint64_t>(plan->group_starts[g]) != sum_k) {
                return false;
            }
            sum_k += static_cast<uint64_t>(exp_sz);
        }
    }
    if (sum_k != static_cast<uint64_t>(plan->k)) {
        return false;
    }

    /* Verify pkt_phys_order and pkt_to_phys are exact inverse bijections on 0..alpha-1 */
    bool seen_log[kLrcMaxAlpha];
    std::memset(seen_log, 0, sizeof(seen_log));
    for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
        const uint32_t lp = plan->pkt_phys_order[ps];
        if (lp >= plan->alpha || seen_log[lp] || plan->pkt_to_phys[lp] != ps) {
            return false;
        }
        seen_log[lp] = true;
    }

    return true;
}

uint32_t node_group_of(const LrcPlan* plan, uint32_t ext_node) noexcept {
    if (ext_node < plan->k) {
        for (uint32_t g = 0u; g < plan->l; ++g) {
            const uint32_t s = plan->group_starts[g];
            if (ext_node >= s && ext_node < s + plan->group_sizes[g]) {
                return g;
            }
        }
        return plan->l;
    }
    if (ext_node < plan->k + plan->l) {
        return ext_node - plan->k;
    }
    /* Global parity node: belongs to group 0 in all-symbol A32/A64, else standalone (l). */
    return (plan->is_all_symbol != 0u) ? 0u : plan->l;
}

uint32_t node_local_slot_of(const LrcPlan* plan, uint32_t ext_node) noexcept {
    /*
     * Group-local slot convention:
     *   - slot 0: local XOR parity L_g
     *   - separated codes: slots 1..k_g = data nodes in group g
     *   - all-symbol A32/A64:
     *       * group 0: slots 1..r = reserved global parities P_0..P_{r-1},
     *                  slots r+1..r+k_0 = group-0 data nodes
     *       * group g > 0: slots 1..k_g = data nodes in group g
     */
    if (ext_node >= plan->k && ext_node < plan->k + plan->l) {
        return 0u;
    }
    if (ext_node >= plan->k + plan->l) {
        const uint32_t j = ext_node - (plan->k + plan->l);
        return (plan->is_all_symbol != 0u) ? (1u + j) : j;
    }
    const uint32_t g = node_group_of(plan, ext_node);
    const uint32_t off = ext_node - plan->group_starts[g];
    if (plan->is_all_symbol != 0u && g == 0u) {
        return 1u + plan->r + off;
    }
    return 1u + off;
}

uint32_t group_slot_to_ext(const LrcPlan* plan, uint32_t g, uint32_t slot) noexcept {
    if (slot == 0u) {
        return plan->k + g;
    }
    if (plan->is_all_symbol != 0u && g == 0u) {
        if (slot <= plan->r) {
            return plan->k + plan->l + (slot - 1u);
        }
        return plan->group_starts[0] + (slot - 1u - plan->r);
    }
    return plan->group_starts[g] + (slot - 1u);
}

uint32_t count_phys_runs(const LrcPlan* plan, const uint8_t* node_phys_mask) noexcept {
    uint32_t runs = 0u;
    bool in_run = false;
    for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
        if (node_phys_mask[ps] != 0u) {
            if (!in_run) {
                ++runs;
                in_run = true;
            }
        } else {
            in_run = false;
        }
    }
    return runs;
}

} // namespace lrc
} // namespace lynx_internal
