/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * lrc_active.cpp — Active Persistent v1.0 LRC Profiles (300, 301, 305, 308, 309)
 * plus Research-Only SCALAR_64_8_8 Comparator.
 *
 * Strictly ISA BASELINE (0 SIMD, 0 .init_array, 0 COMDATs, 0 heap allocations);
 * all bulk XOR / GF(2^8) / GF(2^16) operations dispatch via frozen A1 KernelTable.
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "profiles/lrc/lrc_internal.hpp"

#include <cstring>

namespace lynx_internal {
namespace lrc {

namespace {

void init_balanced_groups(uint32_t k, uint32_t l, LrcPlan* plan) noexcept {
    const uint32_t base = k / l;
    const uint32_t rem  = k % l;
    uint32_t start = 0u;
    for (uint32_t g = 0u; g < l; ++g) {
        const uint32_t sz = base + ((g < rem) ? 1u : 0u);
        plan->group_starts[g] = start;
        plan->group_sizes[g]  = sz;
        start += sz;
    }
}

void init_identity_pkt_order(uint32_t alpha, LrcPlan* plan) noexcept {
    for (uint32_t p = 0u; p < alpha; ++p) {
        plan->pkt_phys_order[p] = p;
        plan->pkt_to_phys[p]    = p;
    }
}

/* Build Part 1 AES orbit G_A[9][4], G_B[9][4] (slot 0 = (0,0,0,0), seed (49,216,143,205)). */
void build_part1_aes_orbit(uint8_t ga[9][4], uint8_t gb[9][4]) noexcept {
    std::memset(ga[0], 0, 4u);
    std::memset(gb[0], 0, 4u);
    uint8_t a = 49u, b = 216u, c = 143u, d = 205u;
    for (uint32_t i = 1u; i <= 8u; ++i) {
        ga[i][0] = a; ga[i][1] = b; ga[i][2] = c; ga[i][3] = d;
        gb[i][0] = b; gb[i][1] = a; gb[i][2] = d; gb[i][3] = c;
        const uint8_t na = gf8_mul_s(b, b);
        const uint8_t nb = gf8_mul_s(a, a);
        const uint8_t nc = gf8_mul_s(c, c);
        const uint8_t nd = gf8_mul_s(d, d);
        a = na; b = nb; c = nc; d = nd;
    }
}

/* Locked certified 1-byte h=3 PMDS tables for Profile 305 (from frozen_lrc_vectors.json). */
constexpr uint8_t kP305_12_3_3[12][3] = {
    {0x53u, 0xF7u, 0x69u}, {0xCAu, 0xB8u, 0x8Cu}, {0xD0u, 0x8Cu, 0xF7u}, {0x7Au, 0xA5u, 0x47u},
    {0xF8u, 0xCEu, 0x29u}, {0x41u, 0x24u, 0xAEu}, {0x72u, 0xA6u, 0x1Bu}, {0xC2u, 0xDBu, 0x5Au},
    {0x82u, 0x51u, 0x33u}, {0x42u, 0x9Du, 0x0Eu}, {0xA8u, 0xD0u, 0x17u}, {0xD6u, 0xC8u, 0xC0u},
};

constexpr uint8_t kP305_13_3_3[13][3] = {
    {0x53u, 0xF7u, 0x69u}, {0xCAu, 0xB8u, 0x8Cu}, {0xD0u, 0x8Cu, 0xF7u}, {0x7Au, 0xA5u, 0x47u},
    {0x4Eu, 0x53u, 0x5Au},
    {0xF8u, 0xCEu, 0x29u}, {0x41u, 0x24u, 0xAEu}, {0x72u, 0xA6u, 0x1Bu}, {0xA2u, 0xBFu, 0xC4u},
    {0x30u, 0x56u, 0x4Eu}, {0x4Eu, 0x52u, 0x5Cu}, {0x42u, 0xCAu, 0xC5u}, {0xB5u, 0x55u, 0xA1u},
};

constexpr uint8_t kP305_16_4_3[16][3] = {
    {0x53u, 0xF7u, 0x69u}, {0xCAu, 0xB8u, 0x8Cu}, {0xD0u, 0x8Cu, 0xF7u}, {0x7Au, 0xA5u, 0x47u},
    {0xF8u, 0xCEu, 0x29u}, {0x41u, 0x24u, 0xAEu}, {0x72u, 0xA6u, 0x1Bu}, {0xC2u, 0xDBu, 0x5Au},
    {0x82u, 0x51u, 0x33u}, {0x42u, 0x9Du, 0x0Eu}, {0xA8u, 0xD0u, 0x17u}, {0xD6u, 0xC8u, 0xC0u},
    {0x5Eu, 0x03u, 0xEDu}, {0x12u, 0x5Eu, 0xA0u}, {0x3Eu, 0x25u, 0xD5u}, {0x25u, 0x16u, 0xB4u},
};

/* Part 1 28-map per-group transposed circuit for Profile 309 (14 GF8 gates/group * 2 = 28G;
 * explicit bit-exact wire evaluation here — CSE XOR-count reduction deferred to Cycle-1 perf). */
constexpr uint8_t  kP309GateC[14] = {
    0xBDu, 0xBDu, 0xE0u, 0xECu, 0xF8u, 0x6Du, 0x53u,
    0x6Bu, 0x16u, 0x50u, 0x9Du, 0x17u, 0x09u, 0xE8u,
};
constexpr uint32_t kP309GateM[14] = {
    0x00002u, 0x00001u, 0x00011u, 0x00011u, 0x00041u, 0x00130u, 0x00130u,
    0x0000Cu, 0x00800u, 0x0000Cu, 0x00808u, 0x04000u, 0x08008u, 0x11000u,
};
constexpr uint32_t kP309OutM[8] = {
    0x4450Fu, 0x7AEC8u, 0x644C5u, 0x4AA40u, 0x7088Fu, 0x4A65Au, 0x55474u, 0x782E0u,
};

void eval_28g_group_plane(
    const KernelTable&    kt,
    const uint8_t* const* in8,
    uint8_t* const*       out_g4,
    uint8_t*              out_loc,
    std::size_t           bytes,
    uint8_t*              wires19_base,
    uint8_t*              tmp_gate) noexcept {
    const std::size_t stride = round_up_64(bytes);
    for (uint32_t w = 0u; w < 19u; ++w) {
        std::memset(wires19_base + w * stride, 0, bytes);
    }
    for (uint32_t idx = 0u; idx < 8u; ++idx) {
        const uint32_t m = kP309OutM[idx];
        for (uint32_t w = 0u; w < 19u; ++w) {
            if (((m >> w) & 1u) != 0u) {
                kt.xor_acc(wires19_base + w * stride, in8[idx], bytes);
            }
        }
    }
    for (int g_idx = 13; g_idx >= 0; --g_idx) {
        const uint8_t  c = kP309GateC[g_idx];
        const uint32_t m = kP309GateM[g_idx];
        kt.gf8_mul(tmp_gate, wires19_base + static_cast<std::size_t>(4 + g_idx) * stride, c, bytes);
        for (uint32_t w = 0u; w < static_cast<uint32_t>(4 + g_idx); ++w) {
            if (((m >> w) & 1u) != 0u) {
                kt.xor_acc(wires19_base + w * stride, tmp_gate, bytes);
            }
        }
    }
    for (uint32_t r = 0u; r < 4u; ++r) {
        std::memcpy(out_g4[r], wires19_base + r * stride, bytes);
    }
    std::memcpy(out_loc, wires19_base + 18u * stride, bytes);
}

/* Sum-Rank Moore operator over GF(2^8) (Q = 16). */
void moore_gf8(uint8_t a_g, uint8_t v, uint32_t h, uint8_t out[4]) noexcept {
    uint8_t acc_a = 1u;
    uint8_t cur_v = v;
    for (uint32_t r = 0u; r < h; ++r) {
        out[r] = gf8_mul_s(acc_a, cur_v);
        const uint32_t q_pow = 1u << (4u * r); /* Q^r = 16^r */
        acc_a = gf8_mul_s(acc_a, gf8_pow_s(a_g, q_pow));
        cur_v = gf8_pow_s(cur_v, 16u);
    }
}

/* Sum-Rank Moore operator over GF(2^16) (Q in {16, 256}). */
void moore_gf16(uint16_t a_g, uint16_t v, uint32_t h, uint32_t q, uint16_t out[4]) noexcept {
    uint16_t acc_a = 1u;
    uint16_t cur_v = v;
    const uint32_t shift_bits = (q == 16u) ? 4u : 8u;
    for (uint32_t r = 0u; r < h; ++r) {
        out[r] = gf16_mul_s(acc_a, cur_v);
        const uint32_t q_pow = 1u << (shift_bits * r);
        acc_a = gf16_mul_s(acc_a, gf16_pow_s(a_g, q_pow));
        cur_v = gf16_pow_s(cur_v, q);
    }
}

/* Separated-D Moore operator over GF(2^32) (Q = 16, h = 8) for SCALAR_64_8_8. */
void moore_gf32_q16(uint32_t a_cls, uint32_t beta, uint32_t h, uint32_t out[8]) noexcept {
    uint32_t acc_a = 1u;
    uint32_t cur_b = beta;
    for (uint32_t j = 0u; j < h; ++j) {
        out[j] = gf32_mul_s(acc_a, cur_b);
        uint32_t a_q = a_cls;
        for (uint32_t s = 0u; s < 4u * j; ++s) {
            a_q = gf32_mul_s(a_q, a_q);
        }
        acc_a = gf32_mul_s(acc_a, a_q);
        for (uint32_t s = 0u; s < 4u; ++s) {
            cur_b = gf32_mul_s(cur_b, cur_b);
        }
    }
}

/* Check duplicate/out-of-range/over-capacity erasures and fill erased flag bitmap. */
LynxResult parse_erased_nodes(
    const LrcPlan*  plan,
    const uint32_t* erased_nodes,
    uint32_t        erased_count,
    uint8_t         is_erased[kLrcMaxNodes]) noexcept {
    if (erased_count == 0u || erased_nodes == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (erased_count > plan->n) {
        return LYNX_UNCORRECTABLE;
    }
    std::memset(is_erased, 0, plan->n);
    for (uint32_t i = 0u; i < erased_count; ++i) {
        const uint32_t nd = erased_nodes[i];
        if (nd >= plan->n || is_erased[nd] != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
        is_erased[nd] = 1u;
    }
    if (erased_count > (plan->l + plan->r)) {
        return LYNX_UNCORRECTABLE;
    }
    return LYNX_SUCCESS;
}

/* Finalize LrcRepairPlan summary statistics from helper_mask (order-invariant remote count). */
void finalize_repair_plan_stats(
    const LrcPlan*  plan,
    const uint32_t* grp_ecnt,
    LrcRepairPlan*  rp) noexcept {
    uint32_t total_pkts    = 0u;
    uint32_t remote_pkts   = 0u;
    uint32_t helpers       = 0u;
    uint32_t total_ext     = 0u;
    uint32_t max_ext       = 0u;
    uint32_t first_hp_cnt  = 0u;
    bool     equal_packed  = true;

    for (uint32_t nd = 0u; nd < plan->n; ++nd) {
        const uint8_t* m = rp->helper_mask + nd * plan->alpha;
        uint32_t cnt = 0u;
        for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
            cnt += (m[ps] != 0u) ? 1u : 0u;
        }
        if (cnt == 0u) {
            continue;
        }
        ++helpers;
        total_pkts += cnt;
        const uint32_t g = node_group_of(plan, nd);
        if (g >= plan->l || grp_ecnt[g] == 0u) {
            remote_pkts += cnt;
        }
        const uint32_t runs = count_phys_runs(plan, m);
        total_ext += runs;
        if (runs > max_ext) {
            max_ext = runs;
        }
        if (first_hp_cnt == 0u) {
            first_hp_cnt = cnt;
        } else if (cnt != first_hp_cnt) {
            equal_packed = false;
        }
    }
    rp->packets_read          = total_pkts;
    rp->remote_packets_read   = remote_pkts;
    rp->helper_nodes          = helpers;
    rp->total_extents         = total_ext;
    rp->max_helper_extents    = max_ext;
    rp->equal_packed_feasible = equal_packed ? 1u : 0u;
}

/* Extract scalar global coefficient for external node `nd` (0 for local parities, I_r for globals). */
uint8_t scalar_coeff_gf8(const LrcPlan* plan, uint32_t row, uint32_t nd) noexcept {
    if (nd < plan->k) {
        return plan->c8[row][nd];
    }
    if (nd < plan->k + plan->l) {
        return 0u;
    }
    return ((nd - (plan->k + plan->l)) == row) ? 1u : 0u;
}

uint16_t scalar_coeff_gf16(const LrcPlan* plan, uint32_t row, uint32_t nd) noexcept {
    if (nd < plan->k) {
        return plan->c16[row][nd];
    }
    if (nd < plan->k + plan->l) {
        return 0u;
    }
    return ((nd - (plan->k + plan->l)) == row) ? 1u : 0u;
}

uint32_t scalar_coeff_gf32(const LrcPlan* plan, uint32_t row, uint32_t nd) noexcept {
    if (nd < plan->k) {
        return plan->c32[row][nd];
    }
    if (nd < plan->k + plan->l) {
        return 0u;
    }
    return ((nd - (plan->k + plan->l)) == row) ? 1u : 0u;
}

/* Verify full physical (l + r) x n equations on a scalar LRC (alpha == 1). */
LynxResult verify_scalar_lrc(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    uint8_t*              ws) noexcept {
    const std::size_t stride = round_up_64(shard_bytes);
    uint8_t* acc = ws;
    uint8_t* tmp_a = ws + stride;
    uint8_t* tmp_b = ws + 2u * stride;

    /* 1. Check all l local XOR parity equations. */
    for (uint32_t g = 0u; g < plan->l; ++g) {
        std::memcpy(acc, all_shards[plan->k + g], shard_bytes);
        const uint32_t start = plan->group_starts[g];
        const uint32_t sz    = plan->group_sizes[g];
        for (uint32_t i = 0u; i < sz; ++i) {
            kt.xor_acc(acc, all_shards[start + i], shard_bytes);
        }
        for (std::size_t b = 0u; b < shard_bytes; ++b) {
            if (acc[b] != 0u) {
                return LYNX_INTEGRITY_FAILURE;
            }
        }
    }

    /* 2. Check all r global parity equations. */
    if (plan->base_field_bits == 8u) {
        uint8_t* g_outs[4];
        for (uint32_t row = 0u; row < plan->r; ++row) {
            g_outs[row] = ws + row * stride;
        }
        uint8_t mat[4 * 256];
        for (uint32_t row = 0u; row < plan->r; ++row) {
            for (uint32_t col = 0u; col < plan->k; ++col) {
                mat[row * plan->k + col] = plan->c8[row][col];
            }
        }
        kt.gf8_matvec(mat, plan->r, plan->k, all_shards, g_outs, shard_bytes, false);
        for (uint32_t row = 0u; row < plan->r; ++row) {
            if (std::memcmp(g_outs[row], all_shards[plan->k + plan->l + row], shard_bytes) != 0) {
                return LYNX_INTEGRITY_FAILURE;
            }
        }
    } else if (plan->base_field_bits == 16u) {
        uint8_t* g_outs[4];
        for (uint32_t row = 0u; row < plan->r; ++row) {
            g_outs[row] = ws + row * stride;
        }
        uint16_t mat[4 * 256];
        for (uint32_t row = 0u; row < plan->r; ++row) {
            for (uint32_t col = 0u; col < plan->k; ++col) {
                mat[row * plan->k + col] = plan->c16[row][col];
            }
        }
        kt.gf16_matvec(mat, plan->r, plan->k, all_shards, g_outs, shard_bytes, false);
        for (uint32_t row = 0u; row < plan->r; ++row) {
            if (std::memcmp(g_outs[row], all_shards[plan->k + plan->l + row], shard_bytes) != 0) {
                return LYNX_INTEGRITY_FAILURE;
            }
        }
    } else {
        /* GF(2^32) SCALAR_64_8_8 */
        for (uint32_t row = 0u; row < plan->r; ++row) {
            std::memcpy(acc, all_shards[plan->k + plan->l + row], shard_bytes);
            for (uint32_t col = 0u; col < plan->k; ++col) {
                bulk_gf32_muladd(kt, acc, all_shards[col], plan->c32[row][col], shard_bytes, tmp_a, tmp_b);
            }
            for (std::size_t b = 0u; b < shard_bytes; ++b) {
                if (acc[b] != 0u) {
                    return LYNX_INTEGRITY_FAILURE;
                }
            }
        }
    }
    return LYNX_SUCCESS;
}

/* General multi-loss scalar LRC decoder (alpha == 1; handles GF8, GF16, GF32). */
LynxResult decode_scalar_erased(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const LrcRepairPlan&  rp,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    uint8_t*              ws) noexcept {
    uint8_t is_erased[kLrcMaxNodes];
    std::memset(is_erased, 0, plan->n);
    uint32_t erased_to_out[kLrcMaxNodes];
    for (uint32_t i = 0u; i < plan->n; ++i) {
        erased_to_out[i] = UINT32_MAX;
    }
    for (uint32_t i = 0u; i < rp.erased_count; ++i) {
        const uint32_t nd = rp.erased_nodes[i];
        is_erased[nd] = 1u;
        erased_to_out[nd] = i;
    }

    /* Group classification: single-erased groups repair via pure local XOR! */
    uint32_t grp_erased[kLrcMaxGroups][kLrcMaxGlobalR + 1u];
    uint32_t grp_ecnt[kLrcMaxGroups];
    std::memset(grp_ecnt, 0, sizeof(grp_ecnt));

    uint32_t glob_erased[kLrcMaxGlobalR];
    uint32_t glob_ecnt = 0u;
    uint32_t excess_total = 0u;

    for (uint32_t g = 0u; g < plan->l; ++g) {
        const uint32_t start = plan->group_starts[g];
        const uint32_t sz    = plan->group_sizes[g];
        for (uint32_t i = 0u; i < sz; ++i) {
            const uint32_t nd = start + i;
            if (is_erased[nd] != 0u) {
                if (grp_ecnt[g] > plan->r) {
                    return LYNX_UNCORRECTABLE;
                }
                grp_erased[g][grp_ecnt[g]++] = nd;
            }
        }
        const uint32_t loc_nd = plan->k + g;
        if (is_erased[loc_nd] != 0u) {
            if (grp_ecnt[g] > plan->r) {
                return LYNX_UNCORRECTABLE;
            }
            grp_erased[g][grp_ecnt[g]++] = loc_nd;
        }
        if (grp_ecnt[g] > 1u) {
            excess_total += (grp_ecnt[g] - 1u);
        }
    }
    for (uint32_t j = 0u; j < plan->r; ++j) {
        const uint32_t nd = plan->k + plan->l + j;
        if (is_erased[nd] != 0u) {
            glob_erased[glob_ecnt++] = j;
        }
    }
    if (excess_total + glob_ecnt > plan->r) {
        return LYNX_UNCORRECTABLE;
    }

    /* Build surviving/recovered node pointer table for all n nodes. */
    const uint8_t* node_ptr[kLrcMaxNodes];
    for (uint32_t nd = 0u; nd < plan->n; ++nd) {
        node_ptr[nd] = (is_erased[nd] == 0u) ? helper_packets[nd] : nullptr;
    }

    /* Stage 1: Recover every single-erased group immediately via pure local XOR. */
    for (uint32_t g = 0u; g < plan->l; ++g) {
        if (grp_ecnt[g] != 1u) {
            continue;
        }
        const uint32_t target = grp_erased[g][0];
        uint8_t* dst = out_recovered[erased_to_out[target]];
        std::memset(dst, 0, shard_bytes);
        const uint32_t start = plan->group_starts[g];
        const uint32_t sz    = plan->group_sizes[g];
        for (uint32_t i = 0u; i < sz; ++i) {
            const uint32_t nd = start + i;
            if (nd != target) {
                kt.xor_acc(dst, node_ptr[nd], shard_bytes);
            }
        }
        const uint32_t loc_nd = plan->k + g;
        if (loc_nd != target) {
            kt.xor_acc(dst, node_ptr[loc_nd], shard_bytes);
        }
        node_ptr[target] = dst;
    }

    /* Stage 2: If excess_total > 0, solve the reduced m x m global system (m = excess_total <= r - glob_ecnt). */
    const std::size_t stride = round_up_64(shard_bytes);
    uint8_t* loc_sums = ws;                                   /* l local XOR sums */
    uint8_t* rhs_buf  = ws + static_cast<std::size_t>(plan->l) * stride; /* r surviving global rows */
    uint8_t* tmp_a    = rhs_buf + static_cast<std::size_t>(plan->r) * stride;
    uint8_t* tmp_b    = tmp_a + stride;

    uint32_t surv_rows[kLrcMaxGlobalR];
    uint32_t surv_row_cnt = 0u;
    for (uint32_t row = 0u; row < plan->r; ++row) {
        const uint32_t gnd = plan->k + plan->l + row;
        if (is_erased[gnd] == 0u && rp.helper_mask[gnd] != 0u && helper_packets[gnd] != nullptr) {
            surv_rows[surv_row_cnt++] = row;
        }
    }

    if (excess_total > 0u) {
        if (surv_row_cnt < excess_total) {
            return LYNX_UNCORRECTABLE;
        }
        /* For each multi-erased group g: pivot = grp_erased[g][0], unknowns = grp_erased[g][1..grp_ecnt[g]-1]. */
        uint32_t unk_nodes[kLrcMaxGlobalR];
        uint32_t unk_pivots[kLrcMaxGlobalR];
        uint32_t m = 0u;

        for (uint32_t g = 0u; g < plan->l; ++g) {
            if (grp_ecnt[g] <= 1u) {
                continue;
            }
            /* Compute local survivor sum S_g = XOR_{u in G_g \ E} shard[u]. */
            uint8_t* sg = loc_sums + g * stride;
            std::memset(sg, 0, shard_bytes);
            const uint32_t start = plan->group_starts[g];
            const uint32_t sz    = plan->group_sizes[g];
            for (uint32_t i = 0u; i < sz; ++i) {
                const uint32_t nd = start + i;
                if (is_erased[nd] == 0u) {
                    kt.xor_acc(sg, node_ptr[nd], shard_bytes);
                }
            }
            const uint32_t loc_nd = plan->k + g;
            if (is_erased[loc_nd] == 0u) {
                kt.xor_acc(sg, node_ptr[loc_nd], shard_bytes);
            }
            const uint32_t piv = grp_erased[g][0];
            for (uint32_t e = 1u; e < grp_ecnt[g]; ++e) {
                unk_nodes[m]  = grp_erased[g][e];
                unk_pivots[m] = piv;
                ++m;
            }
        }

        /* Select m rows from surv_rows[0..surv_row_cnt-1] yielding an invertible m x m matrix!
         * (For MR codes any m rows work; for 301 Cauchy non-MR patterns, trying all C(surv, m)
         *  row subsets ensures maximum recoverability.) */
        uint32_t chosen_rows[kLrcMaxGlobalR];
        bool solved_mat = false;
        uint8_t  inv8[64];
        uint16_t inv16[64];
        uint32_t inv32[64];

        /* Enumerate row combinations of size m from surv_row_cnt (at most C(8,4)=70). */
        uint32_t comb_idx[kLrcMaxGlobalR];
        for (uint32_t i = 0u; i < m; ++i) {
            comb_idx[i] = i;
        }
        while (true) {
            for (uint32_t i = 0u; i < m; ++i) {
                chosen_rows[i] = surv_rows[comb_idx[i]];
            }
            if (plan->base_field_bits == 8u) {
                uint8_t mat[64];
                for (uint32_t r_i = 0u; r_i < m; ++r_i) {
                    const uint32_t row = chosen_rows[r_i];
                    for (uint32_t c_i = 0u; c_i < m; ++c_i) {
                        mat[r_i * m + c_i] = static_cast<uint8_t>(
                            scalar_coeff_gf8(plan, row, unk_nodes[c_i]) ^
                            scalar_coeff_gf8(plan, row, unk_pivots[c_i]));
                    }
                }
                if (mat_inv_gf8(mat, inv8, m)) {
                    solved_mat = true;
                    break;
                }
            } else if (plan->base_field_bits == 16u) {
                uint16_t mat[64];
                for (uint32_t r_i = 0u; r_i < m; ++r_i) {
                    const uint32_t row = chosen_rows[r_i];
                    for (uint32_t c_i = 0u; c_i < m; ++c_i) {
                        mat[r_i * m + c_i] = static_cast<uint16_t>(
                            scalar_coeff_gf16(plan, row, unk_nodes[c_i]) ^
                            scalar_coeff_gf16(plan, row, unk_pivots[c_i]));
                    }
                }
                if (mat_inv_gf16(mat, inv16, m)) {
                    solved_mat = true;
                    break;
                }
            } else {
                uint32_t mat[64];
                for (uint32_t r_i = 0u; r_i < m; ++r_i) {
                    const uint32_t row = chosen_rows[r_i];
                    for (uint32_t c_i = 0u; c_i < m; ++c_i) {
                        mat[r_i * m + c_i] =
                            scalar_coeff_gf32(plan, row, unk_nodes[c_i]) ^
                            scalar_coeff_gf32(plan, row, unk_pivots[c_i]);
                    }
                }
                if (mat_inv_gf32(mat, inv32, m)) {
                    solved_mat = true;
                    break;
                }
            }
            /* Advance combination comb_idx[0..m-1] over 0..surv_row_cnt-1 */
            int pos = static_cast<int>(m) - 1;
            while (pos >= 0 && comb_idx[pos] == surv_row_cnt - m + static_cast<uint32_t>(pos)) {
                --pos;
            }
            if (pos < 0) {
                break;
            }
            ++comb_idx[pos];
            for (uint32_t k_i = static_cast<uint32_t>(pos) + 1u; k_i < m; ++k_i) {
                comb_idx[k_i] = comb_idx[k_i - 1u] + 1u;
            }
        }
        if (!solved_mat) {
            return LYNX_UNCORRECTABLE;
        }

        /* Compute RHS[r_i] = P[row] ^ XOR_{surv data} C[row, d]*D[d] ^ XOR_{multi grp g} C[row, piv_g]*S_g */
        for (uint32_t r_i = 0u; r_i < m; ++r_i) {
            const uint32_t row = chosen_rows[r_i];
            uint8_t* rhs = rhs_buf + r_i * stride;
            std::memcpy(rhs, node_ptr[plan->k + plan->l + row], shard_bytes);

            if (plan->base_field_bits == 8u) {
                for (uint32_t d = 0u; d < plan->k; ++d) {
                    if (node_ptr[d] != nullptr) {
                        const uint8_t c = plan->c8[row][d];
                        if (c != 0u) {
                            kt.gf8_muladd(rhs, node_ptr[d], c, shard_bytes);
                        }
                    }
                }
                for (uint32_t g = 0u; g < plan->l; ++g) {
                    if (grp_ecnt[g] > 1u) {
                        const uint8_t cp = scalar_coeff_gf8(plan, row, grp_erased[g][0]);
                        if (cp != 0u) {
                            kt.gf8_muladd(rhs, loc_sums + g * stride, cp, shard_bytes);
                        }
                    }
                }
            } else if (plan->base_field_bits == 16u) {
                for (uint32_t d = 0u; d < plan->k; ++d) {
                    if (node_ptr[d] != nullptr) {
                        const uint16_t c = plan->c16[row][d];
                        if (c != 0u) {
                            kt.gf16_muladd(rhs, node_ptr[d], c, shard_bytes);
                        }
                    }
                }
                for (uint32_t g = 0u; g < plan->l; ++g) {
                    if (grp_ecnt[g] > 1u) {
                        const uint16_t cp = scalar_coeff_gf16(plan, row, grp_erased[g][0]);
                        if (cp != 0u) {
                            kt.gf16_muladd(rhs, loc_sums + g * stride, cp, shard_bytes);
                        }
                    }
                }
            } else {
                for (uint32_t d = 0u; d < plan->k; ++d) {
                    if (node_ptr[d] != nullptr) {
                        const uint32_t c = plan->c32[row][d];
                        if (c != 0u) {
                            bulk_gf32_muladd(kt, rhs, node_ptr[d], c, shard_bytes, tmp_a, tmp_b);
                        }
                    }
                }
                for (uint32_t g = 0u; g < plan->l; ++g) {
                    if (grp_ecnt[g] > 1u) {
                        const uint32_t cp = scalar_coeff_gf32(plan, row, grp_erased[g][0]);
                        if (cp != 0u) {
                            bulk_gf32_muladd(kt, rhs, loc_sums + g * stride, cp, shard_bytes, tmp_a, tmp_b);
                        }
                    }
                }
            }
        }

        /* Multiply inv * RHS to recover every non-pivot unknown unk_nodes[0..m-1]. */
        const uint8_t* rhs_ptrs[kLrcMaxGlobalR];
        uint8_t*       unk_ptrs[kLrcMaxGlobalR];
        for (uint32_t i = 0u; i < m; ++i) {
            rhs_ptrs[i] = rhs_buf + i * stride;
            unk_ptrs[i] = out_recovered[erased_to_out[unk_nodes[i]]];
        }
        if (plan->base_field_bits == 8u) {
            kt.gf8_matvec(inv8, m, m, rhs_ptrs, unk_ptrs, shard_bytes, false);
        } else if (plan->base_field_bits == 16u) {
            kt.gf16_matvec(inv16, m, m, rhs_ptrs, unk_ptrs, shard_bytes, false);
        } else {
            for (uint32_t r_i = 0u; r_i < m; ++r_i) {
                std::memset(unk_ptrs[r_i], 0, shard_bytes);
                for (uint32_t c_i = 0u; c_i < m; ++c_i) {
                    bulk_gf32_muladd(kt, unk_ptrs[r_i], rhs_ptrs[c_i], inv32[r_i * m + c_i],
                                     shard_bytes, tmp_a, tmp_b);
                }
            }
        }
        for (uint32_t i = 0u; i < m; ++i) {
            node_ptr[unk_nodes[i]] = unk_ptrs[i];
        }

        /* Recover each multi-erased group's pivot: piv = S_g ^ XOR_{e=1..grp_ecnt[g]-1} unk_e. */
        for (uint32_t g = 0u; g < plan->l; ++g) {
            if (grp_ecnt[g] <= 1u) {
                continue;
            }
            const uint32_t piv = grp_erased[g][0];
            uint8_t* dst = out_recovered[erased_to_out[piv]];
            std::memcpy(dst, loc_sums + g * stride, shard_bytes);
            for (uint32_t e = 1u; e < grp_ecnt[g]; ++e) {
                kt.xor_acc(dst, node_ptr[grp_erased[g][e]], shard_bytes);
            }
            node_ptr[piv] = dst;
        }
    }

    /* Stage 3: Re-encode any erased global parities P[j]. */
    for (uint32_t ge = 0u; ge < glob_ecnt; ++ge) {
        const uint32_t row = glob_erased[ge];
        const uint32_t nd  = plan->k + plan->l + row;
        uint8_t* dst = out_recovered[erased_to_out[nd]];
        if (plan->base_field_bits == 8u) {
            kt.gf8_matvec(plan->c8[row], 1u, plan->k, node_ptr, &dst, shard_bytes, false);
        } else if (plan->base_field_bits == 16u) {
            kt.gf16_matvec(plan->c16[row], 1u, plan->k, node_ptr, &dst, shard_bytes, false);
        } else {
            std::memset(dst, 0, shard_bytes);
            for (uint32_t d = 0u; d < plan->k; ++d) {
                bulk_gf32_muladd(kt, dst, node_ptr[d], plan->c32[row][d], shard_bytes, tmp_a, tmp_b);
            }
        }
        node_ptr[nd] = dst;
    }

    return LYNX_SUCCESS;
}

/* Profile 309 (alpha = 4, 28G/82X) exact 10S pair repair + general <= 6 MR decode! */
LynxResult repair_p309_subpackets(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const LrcRepairPlan&  rp,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    uint8_t*              ws) noexcept {
    const std::size_t pkt_bytes = shard_bytes / 4u;
    const std::size_t p_stride  = round_up_64(pkt_bytes);

    uint8_t is_erased[22];
    uint32_t erased_to_out[22];
    std::memset(is_erased, 0, sizeof(is_erased));
    for (uint32_t i = 0u; i < 22u; ++i) {
        erased_to_out[i] = UINT32_MAX;
    }
    for (uint32_t i = 0u; i < rp.erased_count; ++i) {
        is_erased[rp.erased_nodes[i]]     = 1u;
        erased_to_out[rp.erased_nodes[i]] = i;
    }

    /* Fast Path A: Single local-group failure (or 1-per-group local XORs, 8S each). */
    uint32_t grp_erased[2][6];
    uint32_t grp_ecnt[2] = {0u, 0u};
    uint32_t glob_ecnt = 0u;
    for (uint32_t g = 0u; g < 2u; ++g) {
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t nd = g * 8u + i;
            if (is_erased[nd] != 0u) {
                grp_erased[g][grp_ecnt[g]++] = nd;
            }
        }
        if (is_erased[16u + g] != 0u) {
            grp_erased[g][grp_ecnt[g]++] = 16u + g;
        }
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (is_erased[18u + j] != 0u) {
            ++glob_ecnt;
        }
    }

    if (glob_ecnt == 0u && grp_ecnt[0] <= 1u && grp_ecnt[1] <= 1u) {
        for (uint32_t g = 0u; g < 2u; ++g) {
            if (grp_ecnt[g] != 1u) {
                continue;
            }
            const uint32_t target = grp_erased[g][0];
            uint8_t* dst_shard = out_recovered[erased_to_out[target]];
            for (uint32_t p = 0u; p < 4u; ++p) {
                uint8_t* dp = dst_shard + p * pkt_bytes;
                std::memset(dp, 0, pkt_bytes);
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t nd = g * 8u + i;
                    if (nd != target) {
                        kt.xor_acc(dp, helper_packets[nd * 4u + p], pkt_bytes);
                    }
                }
                const uint32_t loc_nd = 16u + g;
                if (loc_nd != target) {
                    kt.xor_acc(dp, helper_packets[loc_nd * 4u + p], pkt_bytes);
                }
            }
        }
        return LYNX_SUCCESS;
    }

    /*
     * Fast Path B: Exact 10.00S None-poisoned same-group pair repair (72/72 pairs incl. local XOR!).
     * Triggered when exactly 2 nodes fail in one group tg, 0 in other group og, 0 globals erased.
     */
    if (rp.erased_count == 2u && glob_ecnt == 0u &&
        ((grp_ecnt[0] == 2u && grp_ecnt[1] == 0u) || (grp_ecnt[0] == 0u && grp_ecnt[1] == 2u))) {
        const uint32_t tg = (grp_ecnt[0] == 2u) ? 0u : 1u;
        const uint32_t og = 1u - tg;
        const uint32_t mt = (tg == 0u) ? 0u : 3u;
        const uint32_t mo = 3u ^ mt;
        const uint32_t nd_a = grp_erased[tg][0];
        const uint32_t nd_b = grp_erased[tg][1];
        uint8_t* out_a = out_recovered[erased_to_out[nd_a]];
        uint8_t* out_b = out_recovered[erased_to_out[nd_b]];
        uint8_t* loc_ab = ws;
        uint8_t* rhs_g  = ws + p_stride;

        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t y_j   = j & (3u ^ mt);
            const uint32_t out_p = y_j ^ (mo & j);
            /* Home survivor local sum at packet j (since y_j ^ (mt & j) == j). */
            std::memset(loc_ab, 0, pkt_bytes);
            std::memcpy(rhs_g, helper_packets[(18u + j) * 4u + y_j], pkt_bytes);

            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t nd = tg * 8u + i;
                if (nd == nd_a || nd == nd_b) {
                    continue;
                }
                const uint8_t* hp = helper_packets[nd * 4u + j];
                kt.xor_acc(loc_ab, hp, pkt_bytes);
                const uint8_t c = plan->c8[j][nd];
                if (c != 0u) {
                    kt.gf8_muladd(rhs_g, hp, c, pkt_bytes);
                }
            }
            const uint32_t loc_nd = 16u + tg;
            if (loc_nd != nd_a && loc_nd != nd_b) {
                kt.xor_acc(loc_ab, helper_packets[loc_nd * 4u + j], pkt_bytes);
            }
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t nd = og * 8u + i;
                const uint8_t c = plan->c8[j][nd];
                if (c != 0u) {
                    kt.gf8_muladd(rhs_g, helper_packets[nd * 4u + out_p], c, pkt_bytes);
                }
            }
            const uint8_t ca = scalar_coeff_gf8(plan, j, nd_a);
            const uint8_t cb = scalar_coeff_gf8(plan, j, nd_b);
            const uint8_t diff_c = static_cast<uint8_t>(ca ^ cb);
            if (diff_c == 0u) {
                return LYNX_UNCORRECTABLE;
            }
            if (cb != 0u) {
                kt.gf8_muladd(rhs_g, loc_ab, cb, pkt_bytes);
            }
            uint8_t* dst_a = out_a + j * pkt_bytes;
            uint8_t* dst_b = out_b + j * pkt_bytes;
            kt.gf8_mul(dst_a, rhs_g, gf8_inv_s(diff_c), pkt_bytes);
            kt.xor_diff(loc_ab, dst_a, dst_b, pkt_bytes);
        }
        return LYNX_SUCCESS;
    }

    /*
     * General <= 6 MR multi-loss path on Profile 309:
     *   1. Single-erased groups repair via local XOR per packet p = 0..3.
     *   2. Multi-erased groups couple across packets via s_0(j)=0, s_1(j)=j:
     *      Form the exact (4*excess) x (4*excess) GF(2^8) linear system over
     *      the surviving global equations (4 * surv_glob >= 4 * excess)!
     */
    const uint32_t excess = ((grp_ecnt[0] > 1u) ? (grp_ecnt[0] - 1u) : 0u) +
                            ((grp_ecnt[1] > 1u) ? (grp_ecnt[1] - 1u) : 0u);
    if (excess + glob_ecnt > 4u) {
        return LYNX_UNCORRECTABLE;
    }

    const uint8_t* pkt_ptr[22][4];
    for (uint32_t nd = 0u; nd < 22u; ++nd) {
        for (uint32_t p = 0u; p < 4u; ++p) {
            pkt_ptr[nd][p] = (is_erased[nd] == 0u) ? helper_packets[nd * 4u + p] : nullptr;
        }
    }

    /* Recover any single-erased group via local XOR. */
    for (uint32_t g = 0u; g < 2u; ++g) {
        if (grp_ecnt[g] != 1u) {
            continue;
        }
        const uint32_t target = grp_erased[g][0];
        uint8_t* dst = out_recovered[erased_to_out[target]];
        for (uint32_t p = 0u; p < 4u; ++p) {
            uint8_t* dp = dst + p * pkt_bytes;
            std::memset(dp, 0, pkt_bytes);
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t nd = g * 8u + i;
                if (nd != target) {
                    kt.xor_acc(dp, pkt_ptr[nd][p], pkt_bytes);
                }
            }
            const uint32_t loc_nd = 16u + g;
            if (loc_nd != target) {
                kt.xor_acc(dp, pkt_ptr[loc_nd][p], pkt_bytes);
            }
            pkt_ptr[target][p] = dp;
        }
    }

    /* Workspace layout: loc_sums[2][4] (8*p_stride) + rhs[16] (16*p_stride) */
    uint8_t* loc_sums = ws;
    uint8_t* rhs_all  = ws + 8u * p_stride;

    if (excess > 0u) {
        uint32_t surv_g[4];
        uint32_t surv_gc = 0u;
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (is_erased[18u + j] == 0u) {
                surv_g[surv_gc++] = j;
            }
        }
        if (surv_gc < excess) {
            return LYNX_UNCORRECTABLE;
        }
        /* Compute local survivor sums S[g][p] for multi-erased groups. */
        uint32_t unk_nd[4];
        uint32_t unk_piv[4];
        uint32_t unk_grp[4];
        uint32_t nu = 0u;
        for (uint32_t g = 0u; g < 2u; ++g) {
            if (grp_ecnt[g] <= 1u) {
                continue;
            }
            for (uint32_t p = 0u; p < 4u; ++p) {
                uint8_t* sg = loc_sums + (g * 4u + p) * p_stride;
                std::memset(sg, 0, pkt_bytes);
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t nd = g * 8u + i;
                    if (is_erased[nd] == 0u) {
                        kt.xor_acc(sg, pkt_ptr[nd][p], pkt_bytes);
                    }
                }
                const uint32_t loc_nd = 16u + g;
                if (is_erased[loc_nd] == 0u) {
                    kt.xor_acc(sg, pkt_ptr[loc_nd][p], pkt_bytes);
                }
            }
            for (uint32_t e = 1u; e < grp_ecnt[g]; ++e) {
                unk_nd[nu]  = grp_erased[g][e];
                unk_piv[nu] = grp_erased[g][0];
                unk_grp[nu] = g;
                ++nu;
            }
        }

        const std::size_t dim = static_cast<std::size_t>(nu) * 4u; /* <= 16 */
        uint8_t mat[256];
        uint8_t inv[256];
        std::memset(mat, 0, dim * dim);

        for (uint32_t r_g = 0u; r_g < nu; ++r_g) {
            const uint32_t j = surv_g[r_g];
            for (uint32_t y = 0u; y < 4u; ++y) {
                const std::size_t eq_row = static_cast<std::size_t>(r_g) * 4u + y;
                uint8_t* rhs = rhs_all + eq_row * p_stride;
                std::memcpy(rhs, pkt_ptr[18u + j][y], pkt_bytes);
                for (uint32_t g = 0u; g < 2u; ++g) {
                    const uint32_t inp_p = (g == 0u) ? y : (y ^ j);
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        const uint32_t nd = g * 8u + i;
                        if (pkt_ptr[nd][inp_p] != nullptr) {
                            const uint8_t c = plan->c8[j][nd];
                            if (c != 0u) {
                                kt.gf8_muladd(rhs, pkt_ptr[nd][inp_p], c, pkt_bytes);
                            }
                        }
                    }
                    if (grp_ecnt[g] > 1u) {
                        const uint8_t cp = scalar_coeff_gf8(plan, j, grp_erased[g][0]);
                        if (cp != 0u) {
                            kt.gf8_muladd(rhs, loc_sums + (g * 4u + inp_p) * p_stride, cp, pkt_bytes);
                        }
                    }
                }
                for (uint32_t u = 0u; u < nu; ++u) {
                    const uint32_t ug = unk_grp[u];
                    const uint32_t inp_p = (ug == 0u) ? y : (y ^ j);
                    const std::size_t col = static_cast<std::size_t>(u) * 4u + inp_p;
                    mat[eq_row * dim + col] = static_cast<uint8_t>(
                        scalar_coeff_gf8(plan, j, unk_nd[u]) ^
                        scalar_coeff_gf8(plan, j, unk_piv[u]));
                }
            }
        }
        if (!mat_inv_gf8(mat, inv, dim)) {
            return LYNX_UNCORRECTABLE;
        }
        const uint8_t* rhs_ptrs[16];
        uint8_t*       unk_ptrs[16];
        for (std::size_t idx = 0u; idx < dim; ++idx) {
            rhs_ptrs[idx] = rhs_all + idx * p_stride;
            const uint32_t u = static_cast<uint32_t>(idx / 4u);
            const uint32_t p = static_cast<uint32_t>(idx % 4u);
            unk_ptrs[idx] = out_recovered[erased_to_out[unk_nd[u]]] + p * pkt_bytes;
        }
        kt.gf8_matvec(inv, dim, dim, rhs_ptrs, unk_ptrs, pkt_bytes, false);
        for (uint32_t u = 0u; u < nu; ++u) {
            for (uint32_t p = 0u; p < 4u; ++p) {
                pkt_ptr[unk_nd[u]][p] = unk_ptrs[u * 4u + p];
            }
        }
        for (uint32_t g = 0u; g < 2u; ++g) {
            if (grp_ecnt[g] <= 1u) {
                continue;
            }
            const uint32_t piv = grp_erased[g][0];
            uint8_t* dst = out_recovered[erased_to_out[piv]];
            for (uint32_t p = 0u; p < 4u; ++p) {
                uint8_t* dp = dst + p * pkt_bytes;
                std::memcpy(dp, loc_sums + (g * 4u + p) * p_stride, pkt_bytes);
                for (uint32_t e = 1u; e < grp_ecnt[g]; ++e) {
                    kt.xor_acc(dp, pkt_ptr[grp_erased[g][e]][p], pkt_bytes);
                }
                pkt_ptr[piv][p] = dp;
            }
        }
    }

    /* Re-encode any erased global parities P[j][y]. */
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (is_erased[18u + j] == 0u) {
            continue;
        }
        uint8_t* dst = out_recovered[erased_to_out[18u + j]];
        for (uint32_t y = 0u; y < 4u; ++y) {
            uint8_t* dp = dst + y * pkt_bytes;
            std::memset(dp, 0, pkt_bytes);
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint8_t ca = plan->c8[j][i];
                if (ca != 0u) {
                    kt.gf8_muladd(dp, pkt_ptr[i][y], ca, pkt_bytes);
                }
                const uint8_t cb = plan->c8[j][8u + i];
                if (cb != 0u) {
                    kt.gf8_muladd(dp, pkt_ptr[8u + i][y ^ j], cb, pkt_bytes);
                }
            }
            pkt_ptr[18u + j][y] = dp;
        }
    }
    return LYNX_SUCCESS;
}

} // namespace

/* ========================================================================== */
/* Shared 13G Transposed Circuit (Profile 308 & AS_PACK4_LW; explicit wire    */
/* evaluation — CSE XOR-count reduction to 80X deferred to Cycle-1 perf)      */
/* ========================================================================== */

void eval_13g_80x_plane(
    const KernelTable&    kt,
    const uint8_t* const* in16,
    uint8_t* const*       out_g4,
    uint8_t* const*       out_l2,
    std::size_t           bytes,
    uint8_t*              wires19_base) noexcept {
    static constexpr uint8_t kGateC[13] = {
        0x0Cu, 0x5Cu, 0x0Cu, 0x0Cu, 0x51u, 0xB0u, 0x12u,
        0x1Fu, 0x43u, 0x4Eu, 0xFFu, 0xAEu, 0x1Eu,
    };
    static constexpr uint32_t kGateM[13] = {
        0x003u, 0x00Du, 0x012u, 0x022u, 0x031u, 0x022u, 0x2A5u,
        0x244u, 0x2D5u, 0x374u, 0x384u, 0x2F9u, 0xB69u,
    };
    static constexpr uint32_t kOutM[16] = {
        0x330B1u, 0x376F2u, 0x37B69u, 0x27097u, 0x33279u, 0x3751Bu, 0x37861u, 0x272B2u,
        0x50D02u, 0x48089u, 0x593C5u, 0x5527Du, 0x50E8Au, 0x48270u, 0x59080u, 0x55045u,
    };
    const std::size_t stride = round_up_64(bytes);
    uint8_t* tmp_gate = wires19_base + 19u * stride;
    for (uint32_t w = 0u; w < 19u; ++w) {
        std::memset(wires19_base + w * stride, 0, bytes);
    }
    for (uint32_t idx = 0u; idx < 16u; ++idx) {
        const uint32_t m = kOutM[idx];
        for (uint32_t w = 0u; w < 19u; ++w) {
            if (((m >> w) & 1u) != 0u) {
                kt.xor_acc(wires19_base + w * stride, in16[idx], bytes);
            }
        }
    }
    for (int g_idx = 12; g_idx >= 0; --g_idx) {
        const uint8_t  c = kGateC[g_idx];
        const uint32_t m = kGateM[g_idx];
        kt.gf8_mul(tmp_gate, wires19_base + static_cast<std::size_t>(4 + g_idx) * stride, c, bytes);
        for (uint32_t w = 0u; w < static_cast<uint32_t>(4 + g_idx); ++w) {
            if (((m >> w) & 1u) != 0u) {
                kt.xor_acc(wires19_base + w * stride, tmp_gate, bytes);
            }
        }
    }
    for (uint32_t r = 0u; r < 4u; ++r) {
        std::memcpy(out_g4[r], wires19_base + r * stride, bytes);
    }
    if (out_l2 != nullptr) {
        std::memcpy(out_l2[0], wires19_base + 17u * stride, bytes);
        std::memcpy(out_l2[1], wires19_base + 18u * stride, bytes);
    }
}

/* ========================================================================== */
/* Active Profile Plan Initialization                                         */
/* ========================================================================== */

LynxResult init_active_plan(
    LrcArenaVariant variant,
    uint32_t        k,
    uint32_t        l,
    uint32_t        r,
    LrcPlan*        plan) noexcept {
    if (variant == LRC_VAR_P300_SUMRANK) {
        const uint64_t k64 = k;
        const uint64_t l64 = l;
        const uint64_t r64 = r;
        if (l == 0u || l > kLrcMaxGroups || r == 0u || r > 4u || k < l ||
            (k64 + l64 + r64) > static_cast<uint64_t>(kLrcMaxNodes)) {
            return LYNX_INVALID_GEOMETRY;
        }
        const uint32_t max_kg = static_cast<uint32_t>((k64 + l64 - 1u) / l64);
        const bool fits_q16   = (max_kg <= 15u && l <= 14u);
        const bool fits_q256  = (r <= 2u && max_kg <= 255u && l <= 254u);
        if (!fits_q16 && !fits_q256) {
            return LYNX_INVALID_GEOMETRY;
        }
        const bool use_gf8 = (r <= 2u && fits_q16);
        init_balanced_groups(k, l, plan);
        init_identity_pkt_order(1u, plan);
        plan->k               = k;
        plan->l               = l;
        plan->r               = r;
        plan->n               = k + l + r;
        plan->alpha           = 1u;
        plan->symbol_bytes    = use_gf8 ? 1u : 2u;
        plan->base_field_bits = use_gf8 ? 8u : 16u;
        plan->distance        = r + 2u;
        plan->same_offset     = 1u;
        plan->caps            = LYNX_CAP_MR | LYNX_CAP_RANGE | LYNX_CAP_TILE | LYNX_CAP_DELTA |
                                LYNX_CAP_SAME_OFFSET | LYNX_CAP_BDD | LYNX_CAP_SCRUB |
                                LYNX_CAP_AUTH_PMDS | LYNX_CAP_LEAVES;

        if (use_gf8) {
            const uint8_t gamma = 0x03u;
            const uint8_t eta   = 0xE1u; /* gamma^17, order 15 */
            const uint8_t a_l   = gf8_pow_s(gamma, l);
            uint8_t W[16], Winv[16];
            for (uint32_t col = 0u; col < r; ++col) {
                uint8_t mcol[4];
                moore_gf8(a_l, gf8_pow_s(gamma, col), r, mcol);
                for (uint32_t row = 0u; row < r; ++row) {
                    W[row * r + col] = mcol[row];
                    plan->sr_W[row][col] = mcol[row];
                }
            }
            if (!mat_inv_gf8(W, Winv, r)) {
                return LYNX_INTERNAL_ERROR;
            }
            for (uint32_t g = 0u; g < l; ++g) {
                const uint8_t a_g = gf8_pow_s(gamma, g);
                plan->sr_a_class[g] = a_g;
                plan->sr_raw_b[g][0] = 0u;
                for (uint32_t i = 0u; i < plan->group_sizes[g]; ++i) {
                    const uint8_t x = gf8_pow_s(eta, i);
                    uint8_t vx = 0u;
                    uint8_t xp = x;
                    uint8_t gp = 1u;
                    for (uint32_t t = 1u; t <= r; ++t) {
                        vx ^= gf8_mul_s(xp, gp);
                        xp = gf8_mul_s(xp, x);
                        gp = gf8_mul_s(gp, gamma);
                    }
                    plan->sr_raw_b[g][i + 1u] = vx;
                    uint8_t mcol[4];
                    moore_gf8(a_g, vx, r, mcol);
                    const uint32_t nd = plan->group_starts[g] + i;
                    for (uint32_t row = 0u; row < r; ++row) {
                        uint8_t acc = 0u;
                        for (uint32_t j = 0u; j < r; ++j) {
                            acc ^= gf8_mul_s(Winv[row * r + j], mcol[j]);
                        }
                        plan->c8[row][nd] = acc;
                    }
                }
            }
        } else {
            const uint32_t q    = fits_q16 ? 16u : 256u;
            const uint16_t gamma = 0x0108u;
            const uint16_t eta   = fits_q16 ? 0x0051u : 0x0003u;
            const uint16_t a_l   = gf16_pow_s(gamma, l);
            uint16_t W[16], Winv[16];
            for (uint32_t col = 0u; col < r; ++col) {
                uint16_t mcol[4];
                moore_gf16(a_l, gf16_pow_s(gamma, col), r, q, mcol);
                for (uint32_t row = 0u; row < r; ++row) {
                    W[row * r + col] = mcol[row];
                    plan->sr_W[row][col] = mcol[row];
                }
            }
            if (!mat_inv_gf16(W, Winv, r)) {
                return LYNX_INTERNAL_ERROR;
            }
            for (uint32_t g = 0u; g < l; ++g) {
                const uint16_t a_g = gf16_pow_s(gamma, g);
                if (g < 16u) {
                    plan->sr_a_class[g] = a_g;
                    plan->sr_raw_b[g][0] = 0u;
                }
                for (uint32_t i = 0u; i < plan->group_sizes[g]; ++i) {
                    const uint16_t x = gf16_pow_s(eta, i);
                    uint16_t vx = 0u;
                    uint16_t xp = x;
                    uint16_t gp = 1u;
                    for (uint32_t t = 1u; t <= r; ++t) {
                        vx ^= gf16_mul_s(xp, gp);
                        xp = gf16_mul_s(xp, x);
                        gp = gf16_mul_s(gp, gamma);
                    }
                    if (g < 16u && i + 1u < 16u) {
                        plan->sr_raw_b[g][i + 1u] = vx;
                    }
                    uint16_t mcol[4];
                    moore_gf16(a_g, vx, r, q, mcol);
                    const uint32_t nd = plan->group_starts[g] + i;
                    for (uint32_t row = 0u; row < r; ++row) {
                        uint16_t acc = 0u;
                        for (uint32_t j = 0u; j < r; ++j) {
                            acc ^= gf16_mul_s(Winv[row * r + j], mcol[j]);
                        }
                        plan->c16[row][nd] = acc;
                    }
                }
            }
        }
        return LYNX_SUCCESS;
    }

    if (variant == LRC_VAR_P301_CAUCHY) {
        const uint64_t k64 = k;
        const uint64_t l64 = l;
        const uint64_t r64 = r;
        if (l == 0u || l > kLrcMaxGroups || r == 0u || r > 4u || k < l ||
            (k64 + r64 + 1u) > static_cast<uint64_t>(kLrcMaxNodes) ||
            (k64 + l64 + r64) > static_cast<uint64_t>(kLrcMaxNodes)) {
            return LYNX_INVALID_GEOMETRY;
        }
        init_balanced_groups(k, l, plan);
        init_identity_pkt_order(1u, plan);
        plan->k               = k;
        plan->l               = l;
        plan->r               = r;
        plan->n               = k + l + r;
        plan->alpha           = 1u;
        plan->symbol_bytes    = 1u;
        plan->base_field_bits = 8u;
        plan->distance        = r + 2u;
        plan->same_offset     = 1u;
        plan->caps            = LYNX_CAP_RANGE | LYNX_CAP_TILE | LYNX_CAP_DELTA |
                                LYNX_CAP_SAME_OFFSET | LYNX_CAP_BDD | LYNX_CAP_SCRUB |
                                LYNX_CAP_LEAVES;

        const uint8_t k8 = static_cast<uint8_t>(k);
        for (uint32_t row = 0u; row < r; ++row) {
            const uint8_t kr = static_cast<uint8_t>(k + row + 1u);
            for (uint32_t j = 0u; j < k; ++j) {
                const uint8_t j8  = static_cast<uint8_t>(j);
                const uint8_t num = gf8_mul_s(kr, static_cast<uint8_t>(k8 ^ j8));
                const uint8_t den = gf8_mul_s(k8, static_cast<uint8_t>(kr ^ j8));
                plan->c8[row][j]  = gf8_mul_s(num, gf8_inv_s(den));
            }
        }
        return LYNX_SUCCESS;
    }

    if (variant == LRC_VAR_P305_H3_CERTIFIED) {
        const bool ok = (r == 3u) &&
                        ((k == 16u && l == 2u) || (k == 13u && l == 3u) ||
                         (k == 12u && l == 3u) || (k == 16u && l == 4u));
        if (!ok) {
            return LYNX_INVALID_GEOMETRY;
        }
        init_balanced_groups(k, l, plan);
        init_identity_pkt_order(1u, plan);
        plan->k               = k;
        plan->l               = l;
        plan->r               = 3u;
        plan->n               = k + l + 3u;
        plan->alpha           = 1u;
        plan->symbol_bytes    = 1u;
        plan->base_field_bits = 8u;
        plan->distance        = 5u;
        plan->same_offset     = 1u;
        plan->caps            = LYNX_CAP_MR | LYNX_CAP_RANGE | LYNX_CAP_TILE | LYNX_CAP_DELTA |
                                LYNX_CAP_SAME_OFFSET | LYNX_CAP_BDD | LYNX_CAP_SCRUB |
                                LYNX_CAP_AUTH_PMDS | LYNX_CAP_LEAVES;

        if (k == 16u && l == 2u) {
            uint8_t cur0[3] = {0x31u, 0x9Bu, 0x62u};
            uint8_t cur1[3] = {0x8Fu, 0xFFu, 0x18u};
            for (uint32_t i = 0u; i < 8u; ++i) {
                for (uint32_t row = 0u; row < 3u; ++row) {
                    plan->c8[row][i]      = cur0[row];
                    plan->c8[row][8u + i] = cur1[row];
                    cur0[row] = gf8_mul_s(cur0[row], cur0[row]);
                    cur1[row] = gf8_mul_s(cur1[row], cur1[row]);
                }
            }
        } else if (k == 12u && l == 3u) {
            for (uint32_t j = 0u; j < 12u; ++j) {
                for (uint32_t row = 0u; row < 3u; ++row) {
                    plan->c8[row][j] = kP305_12_3_3[j][row];
                }
            }
        } else if (k == 13u && l == 3u) {
            for (uint32_t j = 0u; j < 13u; ++j) {
                for (uint32_t row = 0u; row < 3u; ++row) {
                    plan->c8[row][j] = kP305_13_3_3[j][row];
                }
            }
        } else {
            for (uint32_t j = 0u; j < 16u; ++j) {
                for (uint32_t row = 0u; row < 3u; ++row) {
                    plan->c8[row][j] = kP305_16_4_3[j][row];
                }
            }
        }
        return LYNX_SUCCESS;
    }

    if (variant == LRC_VAR_P308_H4_ORBIT) {
        if (k != 16u || l != 2u || r != 4u) {
            return LYNX_INVALID_GEOMETRY;
        }
        init_balanced_groups(16u, 2u, plan);
        init_identity_pkt_order(1u, plan);
        plan->k               = 16u;
        plan->l               = 2u;
        plan->r               = 4u;
        plan->n               = 22u;
        plan->alpha           = 1u;
        plan->symbol_bytes    = 1u;
        plan->base_field_bits = 8u;
        plan->distance        = 6u;
        plan->same_offset     = 1u;
        /* LYNX_CAP_AUTH_PMDS withheld pending ratification (matches lynx_wire.cpp:731). */
        plan->caps            = LYNX_CAP_MR | LYNX_CAP_RANGE | LYNX_CAP_TILE | LYNX_CAP_DELTA |
                                LYNX_CAP_SAME_OFFSET | LYNX_CAP_BDD | LYNX_CAP_SCRUB |
                                LYNX_CAP_LEAVES;

        uint8_t ga[9][4], gb[9][4];
        build_part1_aes_orbit(ga, gb);
        static constexpr uint8_t kScales13[4] = {176u, 225u, 1u, 1u};
        for (uint32_t i = 0u; i < 8u; ++i) {
            for (uint32_t row = 0u; row < 4u; ++row) {
                plan->c8[row][i]      = gf8_mul_s(kScales13[row], ga[i + 1u][row]);
                plan->c8[row][8u + i] = gf8_mul_s(kScales13[row], gb[i + 1u][row]);
            }
        }
        return LYNX_SUCCESS;
    }

    if (variant == LRC_VAR_P309_H4_SHIFT4) {
        if (k != 16u || l != 2u || r != 4u) {
            return LYNX_INVALID_GEOMETRY;
        }
        init_balanced_groups(16u, 2u, plan);
        init_identity_pkt_order(4u, plan);
        plan->k               = 16u;
        plan->l               = 2u;
        plan->r               = 4u;
        plan->n               = 22u;
        plan->alpha           = 4u;
        plan->symbol_bytes    = 1u;
        plan->base_field_bits = 8u;
        plan->distance        = 6u;
        plan->same_offset     = 0u;
        plan->caps            = LYNX_CAP_MR | LYNX_CAP_RANGE | LYNX_CAP_TILE | LYNX_CAP_DELTA |
                                LYNX_CAP_BDD | LYNX_CAP_SCRUB | LYNX_CAP_LEAVES;

        uint8_t ga[9][4], gb[9][4];
        build_part1_aes_orbit(ga, gb);
        static constexpr uint8_t kScales28[4] = {1u, 1u, 177u, 177u};
        for (uint32_t i = 0u; i < 8u; ++i) {
            for (uint32_t row = 0u; row < 4u; ++row) {
                const uint8_t ca = gf8_mul_s(kScales28[row], static_cast<uint8_t>(ga[i][row] ^ ga[8][row]));
                plan->c8[row][i] = ca;
            }
        }
        for (uint32_t i = 0u; i < 8u; ++i) {
            for (uint32_t row = 0u; row < 4u; ++row) {
                plan->c8[row][8u + i] = plan->c8[row ^ 1u][i];
            }
        }
        return LYNX_SUCCESS;
    }

    if (variant == LRC_VAR_ARENA_SCALAR_64_8_8) {
        if (k != 64u || l != 8u || r != 8u) {
            return LYNX_INVALID_GEOMETRY;
        }
        init_balanced_groups(64u, 8u, plan);
        init_identity_pkt_order(1u, plan);
        plan->k               = 64u;
        plan->l               = 8u;
        plan->r               = 8u;
        plan->n               = 80u;
        plan->alpha           = 1u;
        plan->symbol_bytes    = 4u;
        plan->base_field_bits = 32u;
        plan->distance        = 10u;
        plan->same_offset     = 1u;
        plan->caps            = LYNX_CAP_MR | LYNX_CAP_RANGE | LYNX_CAP_TILE | LYNX_CAP_DELTA |
                                LYNX_CAP_SAME_OFFSET | LYNX_CAP_SCRUB | LYNX_CAP_LEAVES;

        static constexpr uint32_t kB8[8] = {
            1u, 18u, 256u, 4608u,
            1u << 16u, 18u << 16u, 256u << 16u, 4608u << 16u,
        };
        uint32_t W[64], Winv[64];
        for (uint32_t col = 0u; col < 8u; ++col) {
            uint32_t mcol[8];
            moore_gf32_q16(1u, kB8[col], 8u, mcol);
            for (uint32_t row = 0u; row < 8u; ++row) {
                W[row * 8u + col] = mcol[row];
            }
        }
        if (!mat_inv_gf32(W, Winv, 8u)) {
            return LYNX_INTERNAL_ERROR;
        }
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t a_cls = gf8_pow_s(225u, 1u + g);
            for (uint32_t i = 0u; i < 8u; ++i) {
                uint32_t mcol[8];
                moore_gf32_q16(a_cls, kB8[i], 8u, mcol);
                const uint32_t nd = g * 8u + i;
                for (uint32_t row = 0u; row < 8u; ++row) {
                    uint32_t acc = 0u;
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        acc ^= gf32_mul_s(Winv[row * 8u + j], mcol[j]);
                    }
                    plan->c32[row][nd] = acc;
                }
            }
        }
        return LYNX_SUCCESS;
    }

    return LYNX_UNSUPPORTED;
}

/* ========================================================================== */
/* Active Profile Encode, Verify, Repair Plan & Sub-Packet Repair             */
/* ========================================================================== */

LynxResult encode_active(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept {
    (void)ws_bytes;

    if (plan->variant == LRC_VAR_P308_H4_ORBIT) {
        eval_13g_80x_plane(kt, data_shards, global_parities, local_parities, shard_bytes, ws);
        return LYNX_SUCCESS;
    }

    if (plan->variant == LRC_VAR_P309_H4_SHIFT4) {
        const std::size_t pkt_bytes = shard_bytes / 4u;
        const std::size_t p_stride  = round_up_64(pkt_bytes);
        uint8_t* wires19   = ws;
        uint8_t* tmp_gate  = ws + 19u * p_stride;
        uint8_t* part_a    = ws + 20u * p_stride; /* 16 * p_stride */
        uint8_t* part_b    = ws + 36u * p_stride; /* 16 * p_stride */

        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint8_t* in_a[8];
            const uint8_t* in_b[8];
            uint8_t* out_a4[4];
            uint8_t* out_b4[4];
            for (uint32_t i = 0u; i < 8u; ++i) {
                in_a[i] = data_shards[i]      + p * pkt_bytes;
                in_b[i] = data_shards[8u + i] + p * pkt_bytes;
            }
            for (uint32_t j = 0u; j < 4u; ++j) {
                out_a4[j] = part_a + (p * 4u + j) * p_stride;
                out_b4[j] = part_b + (p * 4u + j) * p_stride;
            }
            eval_28g_group_plane(kt, in_a, out_a4, local_parities[0] + p * pkt_bytes,
                                 pkt_bytes, wires19, tmp_gate);
            eval_28g_group_plane(kt, in_b, out_b4, local_parities[1] + p * pkt_bytes,
                                 pkt_bytes, wires19, tmp_gate);
        }
        for (uint32_t y = 0u; y < 4u; ++y) {
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint8_t* pa = part_a + (y * 4u + j) * p_stride;
                const uint8_t* pb = part_b + ((y ^ j) * 4u + (j ^ 1u)) * p_stride;
                kt.xor_diff(pa, pb, global_parities[j] + y * pkt_bytes, pkt_bytes);
            }
        }
        return LYNX_SUCCESS;
    }

    /* Scalar active profiles (300, 301, 305, SCALAR_64_8_8): */
    for (uint32_t g = 0u; g < plan->l; ++g) {
        const uint32_t start = plan->group_starts[g];
        const uint32_t sz    = plan->group_sizes[g];
        std::memcpy(local_parities[g], data_shards[start], shard_bytes);
        for (uint32_t i = 1u; i < sz; ++i) {
            kt.xor_acc(local_parities[g], data_shards[start + i], shard_bytes);
        }
    }

    if (plan->base_field_bits == 8u) {
        uint8_t mat[4 * 256];
        for (uint32_t row = 0u; row < plan->r; ++row) {
            for (uint32_t col = 0u; col < plan->k; ++col) {
                mat[row * plan->k + col] = plan->c8[row][col];
            }
        }
        kt.gf8_matvec(mat, plan->r, plan->k, data_shards, global_parities, shard_bytes, false);
    } else if (plan->base_field_bits == 16u) {
        uint16_t mat[4 * 256];
        for (uint32_t row = 0u; row < plan->r; ++row) {
            for (uint32_t col = 0u; col < plan->k; ++col) {
                mat[row * plan->k + col] = plan->c16[row][col];
            }
        }
        kt.gf16_matvec(mat, plan->r, plan->k, data_shards, global_parities, shard_bytes, false);
    } else {
        const std::size_t stride = round_up_64(shard_bytes);
        uint8_t* tmp_a = ws;
        uint8_t* tmp_b = ws + stride;
        for (uint32_t row = 0u; row < plan->r; ++row) {
            std::memset(global_parities[row], 0, shard_bytes);
            for (uint32_t col = 0u; col < plan->k; ++col) {
                bulk_gf32_muladd(kt, global_parities[row], data_shards[col],
                                 plan->c32[row][col], shard_bytes, tmp_a, tmp_b);
            }
        }
    }
    return LYNX_SUCCESS;
}

LynxResult verify_active(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept {
    if (plan->variant == LRC_VAR_P309_H4_SHIFT4) {
        const std::size_t stride = round_up_64(shard_bytes);
        if (ws_bytes < 6u * stride) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
        uint8_t* loc_out[2]  = {ws, ws + stride};
        uint8_t* glob_out[4] = {
            ws + 2u * stride, ws + 3u * stride, ws + 4u * stride, ws + 5u * stride
        };
        uint8_t* enc_ws = ws + 6u * stride;
        const LynxResult rc = encode_active(
            plan, kt, all_shards, loc_out, glob_out, shard_bytes, enc_ws, ws_bytes - 6u * stride);
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
        for (uint32_t g = 0u; g < 2u; ++g) {
            if (std::memcmp(loc_out[g], all_shards[16u + g], shard_bytes) != 0) {
                return LYNX_INTEGRITY_FAILURE;
            }
        }
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (std::memcmp(glob_out[j], all_shards[18u + j], shard_bytes) != 0) {
                return LYNX_INTEGRITY_FAILURE;
            }
        }
        return LYNX_SUCCESS;
    }
    return verify_scalar_lrc(plan, kt, all_shards, shard_bytes, ws);
}

LynxResult plan_repair_active(
    const LrcPlan*  plan,
    const uint32_t* erased_nodes,
    uint32_t        erased_count,
    LrcRepairPlan*  out_rp) noexcept {
    uint8_t is_erased[kLrcMaxNodes];
    const LynxResult parse_rc = parse_erased_nodes(plan, erased_nodes, erased_count, is_erased);
    if (parse_rc != LYNX_SUCCESS) {
        return parse_rc;
    }

    uint32_t grp_ecnt[kLrcMaxGroups];
    std::memset(grp_ecnt, 0, sizeof(grp_ecnt));
    uint32_t glob_ecnt = 0u;
    uint32_t excess    = 0u;
    for (uint32_t g = 0u; g < plan->l; ++g) {
        const uint32_t start = plan->group_starts[g];
        const uint32_t sz    = plan->group_sizes[g];
        for (uint32_t i = 0u; i < sz; ++i) {
            if (is_erased[start + i] != 0u) {
                ++grp_ecnt[g];
            }
        }
        if (is_erased[plan->k + g] != 0u) {
            ++grp_ecnt[g];
        }
        if (grp_ecnt[g] > 1u) {
            excess += (grp_ecnt[g] - 1u);
        }
    }
    for (uint32_t j = 0u; j < plan->r; ++j) {
        if (is_erased[plan->k + plan->l + j] != 0u) {
            ++glob_ecnt;
        }
    }
    if (excess + glob_ecnt > plan->r) {
        return LYNX_UNCORRECTABLE;
    }

    /* Profile 301 (Cauchy opt-dist) is NOT maximally recoverable beyond distance d = r + 2:
     * verify at plan time that at least one surviving excess x excess submatrix is invertible
     * and persist the selected minimal excess-row subset into helper_mask! */
    uint32_t chosen_p301_rows[kLrcMaxGlobalR];
    uint32_t chosen_p301_cnt = 0u;
    if (plan->variant == LRC_VAR_P301_CAUCHY && excess > 0u) {
        uint32_t unk_nodes[kLrcMaxGlobalR];
        uint32_t unk_pivots[kLrcMaxGlobalR];
        uint32_t m_unk = 0u;
        for (uint32_t g = 0u; g < plan->l; ++g) {
            if (grp_ecnt[g] <= 1u) {
                continue;
            }
            uint32_t piv = UINT32_MAX;
            const uint32_t start = plan->group_starts[g];
            const uint32_t sz    = plan->group_sizes[g];
            for (uint32_t i = 0u; i < sz; ++i) {
                const uint32_t nd = start + i;
                if (is_erased[nd] != 0u) {
                    if (piv == UINT32_MAX) {
                        piv = nd;
                    } else {
                        unk_nodes[m_unk]  = nd;
                        unk_pivots[m_unk] = piv;
                        ++m_unk;
                    }
                }
            }
            const uint32_t loc_nd = plan->k + g;
            if (is_erased[loc_nd] != 0u) {
                if (piv == UINT32_MAX) {
                    piv = loc_nd;
                } else {
                    unk_nodes[m_unk]  = loc_nd;
                    unk_pivots[m_unk] = piv;
                    ++m_unk;
                }
            }
        }
        uint32_t surv_rows[kLrcMaxGlobalR];
        uint32_t surv_cnt = 0u;
        for (uint32_t j = 0u; j < plan->r; ++j) {
            if (is_erased[plan->k + plan->l + j] == 0u) {
                surv_rows[surv_cnt++] = j;
            }
        }
        bool solvable = false;
        uint32_t comb[kLrcMaxGlobalR];
        for (uint32_t i = 0u; i < m_unk; ++i) {
            comb[i] = i;
        }
        for (;;) {
            uint8_t mat[64];
            uint8_t inv[64];
            for (uint32_t ri = 0u; ri < m_unk; ++ri) {
                const uint32_t row = surv_rows[comb[ri]];
                for (uint32_t ci = 0u; ci < m_unk; ++ci) {
                    mat[ri * m_unk + ci] = static_cast<uint8_t>(
                        scalar_coeff_gf8(plan, row, unk_nodes[ci]) ^
                        scalar_coeff_gf8(plan, row, unk_pivots[ci]));
                }
            }
            if (mat_inv_gf8(mat, inv, m_unk)) {
                for (uint32_t ri = 0u; ri < m_unk; ++ri) {
                    chosen_p301_rows[ri] = surv_rows[comb[ri]];
                }
                chosen_p301_cnt = m_unk;
                solvable = true;
                break;
            }
            int pos = static_cast<int>(m_unk) - 1;
            while (pos >= 0 && comb[pos] == surv_cnt - m_unk + static_cast<uint32_t>(pos)) {
                --pos;
            }
            if (pos < 0) {
                break;
            }
            ++comb[pos];
            for (uint32_t k_i = static_cast<uint32_t>(pos) + 1u; k_i < m_unk; ++k_i) {
                comb[k_i] = comb[k_i - 1u] + 1u;
            }
        }
        if (!solvable) {
            return LYNX_UNCORRECTABLE;
        }
    }

    LrcRepairPlan rp{};
    rp.erased_count = erased_count;
    for (uint32_t i = 0u; i < erased_count; ++i) {
        rp.erased_nodes[i] = erased_nodes[i];
    }

    /* Pure local XOR repair when glob_ecnt == 0 and every group has <= 1 erasure. */
    if (glob_ecnt == 0u && excess == 0u) {
        rp.is_fast_schedule = 1u;
        for (uint32_t g = 0u; g < plan->l; ++g) {
            if (grp_ecnt[g] != 1u) {
                continue;
            }
            const uint32_t start = plan->group_starts[g];
            const uint32_t sz    = plan->group_sizes[g];
            for (uint32_t i = 0u; i < sz; ++i) {
                const uint32_t nd = start + i;
                if (is_erased[nd] == 0u) {
                    for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
                        rp.helper_mask[nd * plan->alpha + ps] = 1u;
                    }
                }
            }
            const uint32_t loc_nd = plan->k + g;
            if (is_erased[loc_nd] == 0u) {
                for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
                    rp.helper_mask[loc_nd * plan->alpha + ps] = 1u;
                }
            }
        }
        finalize_repair_plan_stats(plan, grp_ecnt, &rp);
        *out_rp = rp;
        return LYNX_SUCCESS;
    }

    /* Profile 309 exact 10.00S same-group pair repair (72/72 pairs, 3.00S remote, 19 helpers x 1 ext). */
    if (plan->variant == LRC_VAR_P309_H4_SHIFT4 && erased_count == 2u && glob_ecnt == 0u &&
        ((grp_ecnt[0] == 2u && grp_ecnt[1] == 0u) || (grp_ecnt[0] == 0u && grp_ecnt[1] == 2u))) {
        const uint32_t tg = (grp_ecnt[0] == 2u) ? 0u : 1u;
        const uint32_t og = 1u - tg;
        const uint32_t mt = (tg == 0u) ? 0u : 3u;
        const uint32_t mo = 3u ^ mt;
        rp.is_fast_schedule = 1u;

        /* All 7 surviving home nodes: all 4 packets */
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t nd = tg * 8u + i;
            if (is_erased[nd] == 0u) {
                for (uint32_t p = 0u; p < 4u; ++p) {
                    rp.helper_mask[nd * 4u + p] = 1u;
                }
            }
        }
        if (is_erased[16u + tg] == 0u) {
            for (uint32_t p = 0u; p < 4u; ++p) {
                rp.helper_mask[(16u + tg) * 4u + p] = 1u;
            }
        }
        /* Globals j=0..3: packet y_j = j & (3 ^ mt) -> 4 remote packets */
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t y_j = j & (3u ^ mt);
            rp.helper_mask[(18u + j) * 4u + y_j] = 1u;
        }
        /* Outside group data nodes 0..7: packet y_0 ^ (mo & 0) == 0 -> 8 remote packets */
        const uint32_t out_p = (0u & (3u ^ mt)) ^ (mo & 0u);
        for (uint32_t i = 0u; i < 8u; ++i) {
            rp.helper_mask[(og * 8u + i) * 4u + out_p] = 1u;
        }
        finalize_repair_plan_stats(plan, grp_ecnt, &rp);
        *out_rp = rp;
        return LYNX_SUCCESS;
    }

    /* General multi-loss plan: surviving data + surviving local parities of erased groups + minimal surviving globals. */
    for (uint32_t d = 0u; d < plan->k; ++d) {
        if (is_erased[d] == 0u) {
            for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
                rp.helper_mask[d * plan->alpha + ps] = 1u;
            }
        }
    }
    for (uint32_t g = 0u; g < plan->l; ++g) {
        if (grp_ecnt[g] > 0u && is_erased[plan->k + g] == 0u) {
            for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
                rp.helper_mask[(plan->k + g) * plan->alpha + ps] = 1u;
            }
        }
    }
    if (excess > 0u) {
        if (plan->variant == LRC_VAR_P301_CAUCHY) {
            for (uint32_t ri = 0u; ri < chosen_p301_cnt; ++ri) {
                const uint32_t nd = plan->k + plan->l + chosen_p301_rows[ri];
                for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
                    rp.helper_mask[nd * plan->alpha + ps] = 1u;
                }
            }
        } else {
            uint32_t added = 0u;
            for (uint32_t j = 0u; j < plan->r && added < excess; ++j) {
                const uint32_t nd = plan->k + plan->l + j;
                if (is_erased[nd] == 0u) {
                    for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
                        rp.helper_mask[nd * plan->alpha + ps] = 1u;
                    }
                    ++added;
                }
            }
        }
    }
    finalize_repair_plan_stats(plan, grp_ecnt, &rp);
    *out_rp = rp;
    return LYNX_SUCCESS;
}

LynxResult repair_active_subpackets(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const LrcRepairPlan&  rp,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept {
    (void)ws_bytes;
    if (plan->variant == LRC_VAR_P309_H4_SHIFT4) {
        return repair_p309_subpackets(plan, kt, rp, helper_packets, out_recovered, shard_bytes, ws);
    }
    return decode_scalar_erased(plan, kt, rp, helper_packets, out_recovered, shard_bytes, ws);
}

} // namespace lrc
} // namespace lynx_internal
