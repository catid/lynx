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

/* Build Part 1 GF(2^8) (0x11D) orbit G_A[9][4], G_B[9][4] (slot 0 = (0,0,0,0), seed (35,180,247,161)). */
void build_part1_gf8_orbit(uint8_t ga[9][4], uint8_t gb[9][4]) noexcept {
    std::memset(ga[0], 0, 4u);
    std::memset(gb[0], 0, 4u);
    uint8_t a = 35u, b = 180u, c = 247u, d = 161u;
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
    {0x46u, 0x8Fu, 0x68u}, {0xA6u, 0xD2u, 0xF5u}, {0xBBu, 0xF5u, 0x8Fu}, {0x7Bu, 0xC8u, 0x52u},
    {0x87u, 0xA3u, 0x3Du}, {0x54u, 0x36u, 0xC5u}, {0x74u, 0xCAu, 0x1Cu}, {0xA9u, 0xB6u, 0x48u},
    {0xFCu, 0x45u, 0x20u}, {0x56u, 0xE5u, 0x09u}, {0xC3u, 0xBBu, 0x16u}, {0xBDu, 0xA5u, 0xAAu},
};

constexpr uint8_t kP305_13_3_3[13][3] = {
    {0x46u, 0x8Fu, 0x68u}, {0xA6u, 0xD2u, 0xF5u}, {0xBBu, 0xF5u, 0x8Fu}, {0x7Bu, 0xC8u, 0x52u},
    {0x5Cu, 0x46u, 0x48u},
    {0x87u, 0xA3u, 0x3Du}, {0x54u, 0x36u, 0xC5u}, {0x74u, 0xCAu, 0x1Cu}, {0xCFu, 0xD5u, 0xAFu},
    {0x22u, 0x42u, 0x5Cu}, {0x5Cu, 0x47u, 0x4Eu}, {0x56u, 0xA6u, 0xAEu}, {0xD9u, 0x40u, 0xCDu},
};

constexpr uint8_t kP305_16_4_3[16][3] = {
    {0x46u, 0x8Fu, 0x68u}, {0xA6u, 0xD2u, 0xF5u}, {0xBBu, 0xF5u, 0x8Fu}, {0x7Bu, 0xC8u, 0x52u},
    {0x87u, 0xA3u, 0x3Du}, {0x54u, 0x36u, 0xC5u}, {0x74u, 0xCAu, 0x1Cu}, {0xA9u, 0xB6u, 0x48u},
    {0xFCu, 0x45u, 0x20u}, {0x56u, 0xE5u, 0x09u}, {0xC3u, 0xBBu, 0x16u}, {0xBDu, 0xA5u, 0xAAu},
    {0x4Du, 0x02u, 0x92u}, {0x12u, 0x4Du, 0xCCu}, {0x2Bu, 0x37u, 0xBFu}, {0x37u, 0x17u, 0xD8u},
};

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

/* Verify full physical (l + r) x n equations on a scalar LRC (alpha == 1).
 * Split into field- and width-specialized LYNX_NOINLINE leaves so mat8/mat16/mat32
 * and 256-pointer strip arrays never coexist on a single stack frame (DA2-P1-04). */
LYNX_NOINLINE LynxResult verify_scalar_lrc_gf8_k64(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    uint8_t*              ws) noexcept {
    const std::size_t strip_b = (plan->k <= 16u) ? 2048u : ((plan->k <= 32u) ? 1024u : 512u);
    const std::size_t s_str   = round_up_64((shard_bytes < strip_b) ? shard_bytes : strip_b);

    uint8_t mat8[4 * 64];
    for (uint32_t row = 0u; row < plan->r; ++row) {
        std::memcpy(&mat8[row * plan->k], plan->c8[row], plan->k);
    }
    uint8_t* g_outs[4];
    for (uint32_t row = 0u; row < plan->r; ++row) {
        g_outs[row] = ws + static_cast<std::size_t>(row) * s_str;
    }
    const uint8_t* in_strip[64];

    for (std::size_t off = 0u; off < shard_bytes; off += strip_b) {
        const std::size_t rem = shard_bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;

        for (uint32_t g = 0u; g < plan->l; ++g) {
            const uint32_t start = plan->group_starts[g];
            const uint32_t sz    = plan->group_sizes[g];
            const uint8_t* srcs[64];
            for (uint32_t i = 0u; i < sz; ++i) {
                srcs[i] = all_shards[start + i] + off;
            }
            kt.xor_multi_region(ws, srcs, sz, len, false);
            if (std::memcmp(ws, all_shards[plan->k + g] + off, len) != 0) {
                return LYNX_INTEGRITY_FAILURE;
            }
        }
        for (uint32_t d = 0u; d < plan->k; ++d) {
            in_strip[d] = all_shards[d] + off;
        }
        kt.gf8_matvec(mat8, plan->r, plan->k, in_strip, g_outs, len, false);
        for (uint32_t row = 0u; row < plan->r; ++row) {
            if (std::memcmp(g_outs[row], all_shards[plan->k + plan->l + row] + off, len) != 0) {
                return LYNX_INTEGRITY_FAILURE;
            }
        }
    }
    return LYNX_SUCCESS;
}

LYNX_NOINLINE LynxResult verify_scalar_lrc_gf8_wide(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    uint8_t*              ws) noexcept {
    const std::size_t strip_b = (plan->k <= 16u) ? 4096u : ((plan->k <= 32u) ? 2048u : 4096u);
    const std::size_t s_str   = round_up_64((shard_bytes < strip_b) ? shard_bytes : strip_b);

    uint8_t* g_outs[4];
    for (uint32_t row = 0u; row < plan->r; ++row) {
        g_outs[row] = ws + static_cast<std::size_t>(row) * s_str;
    }
    const uint8_t* ptr_buf[kLrcMaxNodes];

    for (std::size_t off = 0u; off < shard_bytes; off += strip_b) {
        const std::size_t rem = shard_bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;

        for (uint32_t g = 0u; g < plan->l; ++g) {
            const uint32_t start = plan->group_starts[g];
            const uint32_t sz    = plan->group_sizes[g];
            for (uint32_t i = 0u; i < sz; ++i) {
                ptr_buf[i] = all_shards[start + i] + off;
            }
            kt.xor_multi_region(ws, ptr_buf, sz, len, false);
            if (std::memcmp(ws, all_shards[plan->k + g] + off, len) != 0) {
                return LYNX_INTEGRITY_FAILURE;
            }
        }
        for (uint32_t d = 0u; d < plan->k; ++d) {
            ptr_buf[d] = all_shards[d] + off;
        }
        for (uint32_t row = 0u; row < plan->r; ++row) {
            kt.gf8_matvec(plan->c8[row], 1u, plan->k, ptr_buf, &g_outs[row], len, false);
        }
        for (uint32_t row = 0u; row < plan->r; ++row) {
            if (std::memcmp(g_outs[row], all_shards[plan->k + plan->l + row] + off, len) != 0) {
                return LYNX_INTEGRITY_FAILURE;
            }
        }
    }
    return LYNX_SUCCESS;
}

LYNX_NOINLINE LynxResult verify_scalar_lrc_gf16_k64(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    uint8_t*              ws) noexcept {
    const std::size_t strip_b = (plan->k <= 16u) ? 2048u : ((plan->k <= 32u) ? 1024u : 512u);
    const std::size_t s_str   = round_up_64((shard_bytes < strip_b) ? shard_bytes : strip_b);

    uint16_t mat16[4 * 64];
    for (uint32_t row = 0u; row < plan->r; ++row) {
        std::memcpy(&mat16[row * plan->k], plan->c16[row], static_cast<std::size_t>(plan->k) * sizeof(uint16_t));
    }
    uint8_t* g_outs[4];
    for (uint32_t row = 0u; row < plan->r; ++row) {
        g_outs[row] = ws + static_cast<std::size_t>(row) * s_str;
    }
    const uint8_t* in_strip[64];

    for (std::size_t off = 0u; off < shard_bytes; off += strip_b) {
        const std::size_t rem = shard_bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;

        for (uint32_t g = 0u; g < plan->l; ++g) {
            const uint32_t start = plan->group_starts[g];
            const uint32_t sz    = plan->group_sizes[g];
            const uint8_t* srcs[64];
            for (uint32_t i = 0u; i < sz; ++i) {
                srcs[i] = all_shards[start + i] + off;
            }
            kt.xor_multi_region(ws, srcs, sz, len, false);
            if (std::memcmp(ws, all_shards[plan->k + g] + off, len) != 0) {
                return LYNX_INTEGRITY_FAILURE;
            }
        }
        for (uint32_t d = 0u; d < plan->k; ++d) {
            in_strip[d] = all_shards[d] + off;
        }
        kt.gf16_matvec(mat16, plan->r, plan->k, in_strip, g_outs, len, false);
        for (uint32_t row = 0u; row < plan->r; ++row) {
            if (std::memcmp(g_outs[row], all_shards[plan->k + plan->l + row] + off, len) != 0) {
                return LYNX_INTEGRITY_FAILURE;
            }
        }
    }
    return LYNX_SUCCESS;
}

LYNX_NOINLINE LynxResult verify_scalar_lrc_gf16_wide(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    uint8_t*              ws) noexcept {
    const std::size_t strip_b = (plan->k <= 16u) ? 4096u : ((plan->k <= 32u) ? 2048u : 4096u);
    const std::size_t s_str   = round_up_64((shard_bytes < strip_b) ? shard_bytes : strip_b);

    uint8_t* g_outs[4];
    for (uint32_t row = 0u; row < plan->r; ++row) {
        g_outs[row] = ws + static_cast<std::size_t>(row) * s_str;
    }
    const uint8_t* ptr_buf[kLrcMaxNodes];

    for (std::size_t off = 0u; off < shard_bytes; off += strip_b) {
        const std::size_t rem = shard_bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;

        for (uint32_t g = 0u; g < plan->l; ++g) {
            const uint32_t start = plan->group_starts[g];
            const uint32_t sz    = plan->group_sizes[g];
            for (uint32_t i = 0u; i < sz; ++i) {
                ptr_buf[i] = all_shards[start + i] + off;
            }
            kt.xor_multi_region(ws, ptr_buf, sz, len, false);
            if (std::memcmp(ws, all_shards[plan->k + g] + off, len) != 0) {
                return LYNX_INTEGRITY_FAILURE;
            }
        }
        for (uint32_t d = 0u; d < plan->k; ++d) {
            ptr_buf[d] = all_shards[d] + off;
        }
        for (uint32_t row = 0u; row < plan->r; ++row) {
            kt.gf16_matvec(plan->c16[row], 1u, plan->k, ptr_buf, &g_outs[row], len, false);
        }
        for (uint32_t row = 0u; row < plan->r; ++row) {
            if (std::memcmp(g_outs[row], all_shards[plan->k + plan->l + row] + off, len) != 0) {
                return LYNX_INTEGRITY_FAILURE;
            }
        }
    }
    return LYNX_SUCCESS;
}

LYNX_NOINLINE LynxResult verify_scalar_lrc_gf32(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    uint8_t*              ws) noexcept {
    const std::size_t ws_cap  = static_cast<std::size_t>(plan->r) * round_up_64(shard_bytes);
    const std::size_t strip_b = 4096u;
    const std::size_t s_str   = round_up_64((shard_bytes < strip_b) ? shard_bytes : strip_b);

    uint32_t mat32[8 * 64];
    for (uint32_t row = 0u; row < plan->r; ++row) {
        std::memcpy(&mat32[row * plan->k], plan->c32[row], static_cast<std::size_t>(plan->k) * sizeof(uint32_t));
    }
    uint8_t* g_outs[8];
    for (uint32_t row = 0u; row < plan->r; ++row) {
        g_outs[row] = ws + static_cast<std::size_t>(row) * s_str;
    }
    const uint8_t* in_strip[64];

    for (std::size_t off = 0u; off < shard_bytes; off += strip_b) {
        const std::size_t rem = shard_bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;

        for (uint32_t g = 0u; g < plan->l; ++g) {
            const uint32_t start = plan->group_starts[g];
            const uint32_t sz    = plan->group_sizes[g];
            const uint8_t* srcs[64];
            for (uint32_t i = 0u; i < sz; ++i) {
                srcs[i] = all_shards[start + i] + off;
            }
            kt.xor_multi_region(ws, srcs, sz, len, false);
            if (std::memcmp(ws, all_shards[plan->k + g] + off, len) != 0) {
                return LYNX_INTEGRITY_FAILURE;
            }
        }
        for (uint32_t d = 0u; d < plan->k; ++d) {
            in_strip[d] = all_shards[d] + off;
        }
        if (plan->variant == LRC_VAR_ARENA_SCALAR_64_8_8 && ws_cap >= 18u * s_str) {
            Moore64Term terms[64];
            for (uint32_t d = 0u; d < 64u; ++d) {
                terms[d] = {in_strip[d], static_cast<uint8_t>(d >> 3u), static_cast<uint8_t>(d & 7u)};
            }
            uint8_t* q_tmp8[8];
            for (uint32_t j = 0u; j < 8u; ++j) {
                q_tmp8[j] = ws + static_cast<std::size_t>(8u + j) * s_str;
            }
            uint8_t* tmp2[2] = {ws + 16u * s_str, ws + 17u * s_str};
            moore64_eval_all8_strip(kt, false, false, terms, 64u, g_outs, q_tmp8, tmp2, len);
        } else {
            bulk_gf32_matvec_le80(kt, mat32, plan->r, plan->k, in_strip, g_outs, len, false);
        }
        for (uint32_t row = 0u; row < plan->r; ++row) {
            if (std::memcmp(g_outs[row], all_shards[plan->k + plan->l + row] + off, len) != 0) {
                return LYNX_INTEGRITY_FAILURE;
            }
        }
    }
    return LYNX_SUCCESS;
}

LynxResult verify_scalar_lrc(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    uint8_t*              ws) noexcept {
    if (plan->base_field_bits == 8u) {
        if (plan->k <= 64u) {
            return verify_scalar_lrc_gf8_k64(plan, kt, all_shards, shard_bytes, ws);
        }
        return verify_scalar_lrc_gf8_wide(plan, kt, all_shards, shard_bytes, ws);
    }
    if (plan->base_field_bits == 16u) {
        if (plan->k <= 64u) {
            return verify_scalar_lrc_gf16_k64(plan, kt, all_shards, shard_bytes, ws);
        }
        return verify_scalar_lrc_gf16_wide(plan, kt, all_shards, shard_bytes, ws);
    }
    return verify_scalar_lrc_gf32(plan, kt, all_shards, shard_bytes, ws);
}

/* General multi-loss scalar LRC decoder (alpha == 1; handles GF8, GF16, GF32). */
struct ScalarDecodeCtx {
    const LrcPlan*        plan;
    const uint8_t* const* helper_packets;
    uint8_t* const*       out_recovered;
    std::size_t           shard_bytes;
    uint8_t*              ws;
    uint32_t              glob_ecnt;
    uint32_t              excess_total;
    uint32_t              surv_row_cnt;
    uint32_t              multi_grp_cnt;
    uint32_t              m;
    uint16_t              erased_to_out[kLrcMaxNodes];
    uint16_t              grp_piv[kLrcMaxGroups];
    uint16_t              multi_grp_unk[kLrcMaxGlobalR][kLrcMaxGlobalR];
    uint16_t              glob_erased[kLrcMaxGlobalR];
    uint16_t              surv_rows[kLrcMaxGlobalR];
    uint16_t              multi_grps[kLrcMaxGlobalR];
    uint16_t              unk_nodes[kLrcMaxGlobalR];
    uint16_t              unk_pivots[kLrcMaxGlobalR];
    uint16_t              chosen_rows[kLrcMaxGlobalR];
    uint8_t               is_erased[kLrcMaxNodes];
    uint8_t               grp_ecnt[kLrcMaxGroups];
    union {
        uint8_t           u8[64];
        uint16_t          u16[64];
        uint32_t          u32[64];
    } inv;
};

inline const uint8_t* scalar_ctx_node_ptr(const ScalarDecodeCtx& ctx, uint32_t nd) noexcept {
    const uint16_t out_idx = ctx.erased_to_out[nd];
    return (out_idx != UINT16_MAX) ? ctx.out_recovered[out_idx] : ctx.helper_packets[nd];
}

LYNX_NOINLINE bool scalar_solve_reduced_matrix(ScalarDecodeCtx& ctx) noexcept {
    const LrcPlan* const plan = ctx.plan;
    if (ctx.surv_row_cnt < ctx.excess_total) {
        return false;
    }
    uint32_t m = 0u;
    for (uint32_t mg = 0u; mg < ctx.multi_grp_cnt; ++mg) {
        const uint32_t g   = ctx.multi_grps[mg];
        const uint16_t piv = ctx.grp_piv[g];
        const uint32_t ucnt = static_cast<uint32_t>(ctx.grp_ecnt[g] - 1u);
        for (uint32_t u = 0u; u < ucnt; ++u) {
            ctx.unk_nodes[m]  = ctx.multi_grp_unk[mg][u];
            ctx.unk_pivots[m] = piv;
            ++m;
        }
    }
    ctx.m = m;

    uint32_t comb_idx[kLrcMaxGlobalR];
    for (uint32_t i = 0u; i < m; ++i) {
        comb_idx[i] = i;
    }
    union {
        uint8_t  m8[64];
        uint16_t m16[64];
        uint32_t m32[64];
    } mat;

    for (;;) {
        for (uint32_t i = 0u; i < m; ++i) {
            ctx.chosen_rows[i] = ctx.surv_rows[comb_idx[i]];
        }
        if (plan->base_field_bits == 8u) {
            mat.m8[0]     = 0u;
            ctx.inv.u8[0] = 0u;
            for (uint32_t r_i = 0u; r_i < m; ++r_i) {
                const uint32_t row = ctx.chosen_rows[r_i];
                for (uint32_t c_i = 0u; c_i < m; ++c_i) {
                    mat.m8[r_i * m + c_i] = static_cast<uint8_t>(
                        scalar_coeff_gf8(plan, row, ctx.unk_nodes[c_i]) ^
                        scalar_coeff_gf8(plan, row, ctx.unk_pivots[c_i]));
                }
            }
            if (mat_inv_gf8(mat.m8, ctx.inv.u8, m)) {
                return true;
            }
        } else if (plan->base_field_bits == 16u) {
            mat.m16[0]     = 0u;
            ctx.inv.u16[0] = 0u;
            for (uint32_t r_i = 0u; r_i < m; ++r_i) {
                const uint32_t row = ctx.chosen_rows[r_i];
                for (uint32_t c_i = 0u; c_i < m; ++c_i) {
                    mat.m16[r_i * m + c_i] = static_cast<uint16_t>(
                        scalar_coeff_gf16(plan, row, ctx.unk_nodes[c_i]) ^
                        scalar_coeff_gf16(plan, row, ctx.unk_pivots[c_i]));
                }
            }
            if (mat_inv_gf16(mat.m16, ctx.inv.u16, m)) {
                return true;
            }
        } else {
            mat.m32[0]     = 0u;
            ctx.inv.u32[0] = 0u;
            for (uint32_t r_i = 0u; r_i < m; ++r_i) {
                const uint32_t row = ctx.chosen_rows[r_i];
                for (uint32_t c_i = 0u; c_i < m; ++c_i) {
                    mat.m32[r_i * m + c_i] =
                        scalar_coeff_gf32(plan, row, ctx.unk_nodes[c_i]) ^
                        scalar_coeff_gf32(plan, row, ctx.unk_pivots[c_i]);
                }
            }
            if (mat_inv_gf32(mat.m32, ctx.inv.u32, m)) {
                return true;
            }
        }
        int pos = static_cast<int>(m) - 1;
        while (pos >= 0 && comb_idx[pos] == ctx.surv_row_cnt - m + static_cast<uint32_t>(pos)) {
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
    return false;
}

LYNX_NOINLINE void scalar_stage13_fused_gf8_16(
    ScalarDecodeCtx&   ctx,
    const KernelTable& kt) noexcept {
    const LrcPlan* const plan = ctx.plan;
    for (uint32_t g = 0u; g < plan->l; ++g) {
        if (ctx.grp_ecnt[g] == 1u) {
            ctx.is_erased[ctx.grp_piv[g]] = 0u;
        }
    }
    uint8_t* g_outs[kLrcMaxGlobalR];
    for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) {
        const uint32_t nd = plan->k + plan->l + ctx.glob_erased[ge];
        g_outs[ge] = ctx.out_recovered[ctx.erased_to_out[nd]];
    }
    union {
        uint8_t  m8[4 * 256];
        uint16_t m16[4 * 256];
    } gmat;
    if (plan->base_field_bits == 8u) {
        gmat.m8[0] = 0u;
        for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) {
            std::memcpy(&gmat.m8[ge * plan->k], plan->c8[ctx.glob_erased[ge]], plan->k);
        }
    } else {
        gmat.m16[0] = 0u;
        for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) {
            std::memcpy(&gmat.m16[ge * plan->k], plan->c16[ctx.glob_erased[ge]],
                        static_cast<std::size_t>(plan->k) * sizeof(uint16_t));
        }
    }
    const bool is_gfni = (kt.isa == LYNX_ISA_AVX512_GFNI || kt.isa == LYNX_ISA_AVX2_GFNI);
    const std::size_t strip_b = (plan->base_field_bits == 16u)
        ? (is_gfni ? ((plan->k <= 16u) ? 32768u : 16384u) : ((plan->k <= 16u) ? 16384u : 8192u))
        : ((plan->k <= 16u) ? 32768u : ((plan->k <= 32u) ? 16384u : 8192u));
    const uint8_t* ptrs[kLrcMaxNodes];
    uint8_t*       go_s[kLrcMaxGlobalR];
    for (std::size_t off = 0u; off < ctx.shard_bytes; off += strip_b) {
        const std::size_t rem = ctx.shard_bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;
        for (uint32_t g = 0u; g < plan->l; ++g) {
            if (ctx.grp_ecnt[g] != 1u) {
                continue;
            }
            const uint32_t target = ctx.grp_piv[g];
            uint8_t* dst = ctx.out_recovered[ctx.erased_to_out[target]] + off;
            const uint32_t start = plan->group_starts[g];
            const uint32_t sz    = plan->group_sizes[g];
            std::size_t scnt = 0u;
            for (uint32_t i = 0u; i < sz; ++i) {
                const uint32_t nd = start + i;
                if (nd != target) {
                    ptrs[scnt++] = scalar_ctx_node_ptr(ctx, nd) + off;
                }
            }
            const uint32_t loc_nd = plan->k + g;
            if (loc_nd != target) {
                ptrs[scnt++] = scalar_ctx_node_ptr(ctx, loc_nd) + off;
            }
            kt.xor_multi_region(dst, ptrs, scnt, len, false);
        }
        for (uint32_t d = 0u; d < plan->k; ++d) {
            ptrs[d] = scalar_ctx_node_ptr(ctx, d) + off;
        }
        for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) {
            go_s[ge] = g_outs[ge] + off;
        }
        if (plan->base_field_bits == 8u) {
            kt.gf8_matvec(gmat.m8, ctx.glob_ecnt, plan->k, ptrs, go_s, len, false);
        } else {
            kt.gf16_matvec(gmat.m16, ctx.glob_ecnt, plan->k, ptrs, go_s, len, false);
        }
    }
}

LYNX_NOINLINE void scalar_stage13_fused_gf32(
    ScalarDecodeCtx&   ctx,
    const KernelTable& kt) noexcept {
    const LrcPlan* const plan = ctx.plan;
    for (uint32_t g = 0u; g < plan->l; ++g) {
        if (ctx.grp_ecnt[g] == 1u) {
            ctx.is_erased[ctx.grp_piv[g]] = 0u;
        }
    }
    uint8_t* g_outs[kLrcMaxGlobalR];
    for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) {
        const uint32_t nd = plan->k + plan->l + ctx.glob_erased[ge];
        g_outs[ge] = ctx.out_recovered[ctx.erased_to_out[nd]];
    }
    const std::size_t strip_b = 4096u;
    const uint8_t* ptrs[64];
    uint8_t*       go_s[kLrcMaxGlobalR];
    auto call_multi = [&](std::size_t len) LYNX_NOINLINE -> void {
        uint32_t gmat32[8 * 64];
        for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) {
            std::memcpy(&gmat32[ge * plan->k], plan->c32[ctx.glob_erased[ge]],
                        static_cast<std::size_t>(plan->k) * sizeof(uint32_t));
        }
        bulk_gf32_matvec_le80(kt, gmat32, ctx.glob_ecnt, plan->k, ptrs, go_s, len, false);
    };
    for (std::size_t off = 0u; off < ctx.shard_bytes; off += strip_b) {
        const std::size_t rem = ctx.shard_bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;
        for (uint32_t g = 0u; g < plan->l; ++g) {
            if (ctx.grp_ecnt[g] != 1u) {
                continue;
            }
            const uint32_t target = ctx.grp_piv[g];
            uint8_t* dst = ctx.out_recovered[ctx.erased_to_out[target]] + off;
            const uint32_t start = plan->group_starts[g];
            const uint32_t sz    = plan->group_sizes[g];
            std::size_t scnt = 0u;
            for (uint32_t i = 0u; i < sz; ++i) {
                const uint32_t nd = start + i;
                if (nd != target) {
                    ptrs[scnt++] = scalar_ctx_node_ptr(ctx, nd) + off;
                }
            }
            const uint32_t loc_nd = plan->k + g;
            if (loc_nd != target) {
                ptrs[scnt++] = scalar_ctx_node_ptr(ctx, loc_nd) + off;
            }
            kt.xor_multi_region(dst, ptrs, scnt, len, false);
        }
        for (uint32_t d = 0u; d < plan->k; ++d) {
            ptrs[d] = scalar_ctx_node_ptr(ctx, d) + off;
        }
        for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) {
            go_s[ge] = g_outs[ge] + off;
        }
        if (ctx.glob_ecnt == 1u && (len >= 8192u || kt.isa != LYNX_ISA_AVX512_GFNI)) {
            fast_gf32_row1_field_split(kt, plan->c32[ctx.glob_erased[0]], plan->k, ptrs, go_s[0], len, false);
        } else {
            call_multi(len);
        }
    }
}

LYNX_NOINLINE void scalar_stage1_singleton_xor(
    ScalarDecodeCtx&   ctx,
    const KernelTable& kt) noexcept {
    const LrcPlan* const plan = ctx.plan;
    const uint8_t* srcs[kLrcMaxNodes];
    for (uint32_t g = 0u; g < plan->l; ++g) {
        if (ctx.grp_ecnt[g] != 1u) {
            continue;
        }
        const uint32_t target = ctx.grp_piv[g];
        uint8_t* dst = ctx.out_recovered[ctx.erased_to_out[target]];
        const uint32_t start = plan->group_starts[g];
        const uint32_t sz    = plan->group_sizes[g];
        std::size_t scnt = 0u;
        for (uint32_t i = 0u; i < sz; ++i) {
            const uint32_t nd = start + i;
            if (nd != target) {
                srcs[scnt++] = scalar_ctx_node_ptr(ctx, nd);
            }
        }
        const uint32_t loc_nd = plan->k + g;
        if (loc_nd != target) {
            srcs[scnt++] = scalar_ctx_node_ptr(ctx, loc_nd);
        }
        kt.xor_multi_region(dst, srcs, scnt, ctx.shard_bytes, false);
        ctx.is_erased[target] = 0u;
    }
}

LYNX_NOINLINE void scalar_stage2_gf32_row1(
    const ScalarDecodeCtx& ctx,
    const KernelTable&     kt) noexcept {
    const LrcPlan* const plan = ctx.plan;
    const uint32_t row = ctx.chosen_rows[0];
    const uint32_t gnd = plan->k + plan->l + row;
    const uint32_t g0  = ctx.multi_grps[0];
    const uint32_t piv = ctx.grp_piv[g0];
    uint8_t* const unk0 = ctx.out_recovered[ctx.erased_to_out[ctx.unk_nodes[0]]];
    uint8_t* const piv0 = ctx.out_recovered[ctx.erased_to_out[piv]];
    const uint32_t piv_c = scalar_coeff_gf32(plan, row, piv);

    uint32_t rhs_c[80];
    uint16_t rhs_nd[80];
    uint8_t  rhs_is_ls[80];
    uint32_t n_rhs = 0u;
    for (uint32_t d = 0u; d < plan->k; ++d) {
        if (ctx.is_erased[d] == 0u && plan->c32[row][d] != 0u) {
            rhs_c[n_rhs]     = plan->c32[row][d];
            rhs_nd[n_rhs]    = static_cast<uint16_t>(d);
            rhs_is_ls[n_rhs] = 0u;
            ++n_rhs;
        }
    }
    rhs_c[n_rhs]     = 1u;
    rhs_nd[n_rhs]    = static_cast<uint16_t>(gnd);
    rhs_is_ls[n_rhs] = 0u;
    ++n_rhs;
    if (piv_c != 0u) {
        rhs_c[n_rhs]     = piv_c;
        rhs_nd[n_rhs]    = 0u;
        rhs_is_ls[n_rhs] = 1u;
        ++n_rhs;
    }

    const std::size_t strip_b = 65536u;
    const std::size_t s_str   = round_up_64((ctx.shard_bytes < strip_b) ? ctx.shard_bytes : strip_b);
    uint8_t* const sg_buf     = ctx.ws;
    uint8_t* const rhs_buf    = ctx.ws + s_str;
    uint8_t* const tmp_mul    = ctx.ws + 2u * s_str;
    const uint8_t* in_r[80];

    for (std::size_t off = 0u; off < ctx.shard_bytes; off += strip_b) {
        const std::size_t rem = ctx.shard_bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;
        const uint32_t start  = plan->group_starts[g0];
        const uint32_t sz     = plan->group_sizes[g0];
        std::size_t lcnt = 0u;
        for (uint32_t i = 0u; i < sz; ++i) {
            const uint32_t nd = start + i;
            if (ctx.is_erased[nd] == 0u) {
                in_r[lcnt++] = scalar_ctx_node_ptr(ctx, nd) + off;
            }
        }
        const uint32_t loc_nd = plan->k + g0;
        if (ctx.is_erased[loc_nd] == 0u) {
            in_r[lcnt++] = scalar_ctx_node_ptr(ctx, loc_nd) + off;
        }
        kt.xor_multi_region(sg_buf, in_r, lcnt, len, false);

        for (uint32_t i = 0u; i < n_rhs; ++i) {
            in_r[i] = (rhs_is_ls[i] == 0u) ? (scalar_ctx_node_ptr(ctx, rhs_nd[i]) + off) : sg_buf;
        }
        fast_gf32_row1_field_split(kt, rhs_c, n_rhs, in_r, rhs_buf, len, false);
        bulk_gf32_mul(kt, unk0 + off, rhs_buf, ctx.inv.u32[0], len, tmp_mul);
        kt.xor_diff(sg_buf, unk0 + off, piv0 + off, len);
    }
}

LYNX_NOINLINE void scalar_stage2_moore64_hi4(
    const ScalarDecodeCtx& ctx,
    const KernelTable&     kt) noexcept {
    const LrcPlan* const plan = ctx.plan;
    const uint32_t m = ctx.m;
    uint8_t* unk_base[kLrcMaxGlobalR];
    for (uint32_t u = 0u; u < m; ++u) {
        unk_base[u] = ctx.out_recovered[ctx.erased_to_out[ctx.unk_nodes[u]]];
    }
    uint8_t* piv_base[kLrcMaxGlobalR];
    for (uint32_t mg = 0u; mg < ctx.multi_grp_cnt; ++mg) {
        const uint32_t piv = ctx.grp_piv[ctx.multi_grps[mg]];
        piv_base[mg] = ctx.out_recovered[ctx.erased_to_out[piv]];
    }

    const std::size_t ws_cap = static_cast<std::size_t>(plan->l + plan->r + 2u) * round_up_64(ctx.shard_bytes);
    std::size_t strip_b = 8192u;
    if (ctx.shard_bytes >= 8192u && ws_cap < static_cast<std::size_t>(ctx.multi_grp_cnt + 16u) * 8192u) {
        strip_b = 4096u;
    }
    const std::size_t s_str   = round_up_64((ctx.shard_bytes < strip_b) ? ctx.shard_bytes : strip_b);
    const bool use_extra8     = (ws_cap >= static_cast<std::size_t>(ctx.multi_grp_cnt + 16u) * s_str);
    uint8_t* const loc_base   = ctx.ws;
    uint8_t* const p47_base   = loc_base + static_cast<std::size_t>(ctx.multi_grp_cnt) * s_str;
    uint8_t* const q4_base    = p47_base + 4u * s_str;
    uint8_t* const t_base     = q4_base + 4u * s_str;
    uint8_t* p47[4];
    uint8_t* q4[4];
    for (uint32_t i = 0u; i < 4u; ++i) {
        p47[i] = p47_base + static_cast<std::size_t>(i) * s_str;
        q4[i]  = q4_base + static_cast<std::size_t>(i) * s_str;
    }
    uint8_t* tmp2[2] = {t_base, t_base + s_str};
    uint8_t* extra8_buf[8] = {};
    if (use_extra8) {
        for (uint32_t i = 0u; i < 8u; ++i) {
            extra8_buf[i] = t_base + static_cast<std::size_t>(i) * s_str;
        }
    }
    uint8_t* const* extra8 = use_extra8 ? extra8_buf : nullptr;

    for (std::size_t off = 0u; off < ctx.shard_bytes; off += strip_b) {
        const std::size_t rem = ctx.shard_bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;

        for (uint32_t mg = 0u; mg < ctx.multi_grp_cnt; ++mg) {
            const uint32_t g     = ctx.multi_grps[mg];
            const uint32_t start = plan->group_starts[g];
            const uint32_t sz    = plan->group_sizes[g];
            const uint8_t* lsrcs[16];
            std::size_t lcnt = 0u;
            for (uint32_t i = 0u; i < sz; ++i) {
                const uint32_t nd = start + i;
                if (ctx.is_erased[nd] == 0u) {
                    lsrcs[lcnt++] = scalar_ctx_node_ptr(ctx, nd) + off;
                }
            }
            const uint32_t loc_nd = plan->k + g;
            if (ctx.is_erased[loc_nd] == 0u) {
                lsrcs[lcnt++] = scalar_ctx_node_ptr(ctx, loc_nd) + off;
            }
            kt.xor_multi_region(loc_base + static_cast<std::size_t>(mg) * s_str, lsrcs, lcnt, len, false);
        }

        Moore64Term terms[72];
        std::size_t n_terms = 0u;
        for (uint32_t d = 0u; d < 64u; ++d) {
            if (ctx.is_erased[d] == 0u) {
                terms[n_terms++] = {scalar_ctx_node_ptr(ctx, d) + off, static_cast<uint8_t>(d >> 3u), static_cast<uint8_t>(d & 7u)};
            }
        }
        for (uint32_t mg = 0u; mg < ctx.multi_grp_cnt; ++mg) {
            const uint32_t piv = ctx.grp_piv[ctx.multi_grps[mg]];
            if (piv < 64u) {
                terms[n_terms++] = {
                    loc_base + static_cast<std::size_t>(mg) * s_str,
                    static_cast<uint8_t>(piv >> 3u),
                    static_cast<uint8_t>(piv & 7u)
                };
            }
        }
        moore64_eval_hi4_strip(kt, false, false, terms, n_terms, p47, q4, tmp2, extra8, len);

        const uint8_t* rhs_in[4];
        uint8_t* out_strip[4];
        for (uint32_t ri = 0u; ri < m; ++ri) {
            const uint32_t row = ctx.chosen_rows[ri];
            uint8_t* const rp_buf = p47[row - 4u];
            kt.xor_acc(rp_buf, scalar_ctx_node_ptr(ctx, plan->k + plan->l + row) + off, len);
            rhs_in[ri]    = rp_buf;
            out_strip[ri] = unk_base[ri] + off;
        }
        bulk_gf32_matvec_le80(kt, ctx.inv.u32, m, m, rhs_in, out_strip, len, false);

        for (uint32_t mg = 0u; mg < ctx.multi_grp_cnt; ++mg) {
            const uint32_t g = ctx.multi_grps[mg];
            const uint8_t* psrcs[kLrcMaxGlobalR + 1u];
            psrcs[0] = loc_base + static_cast<std::size_t>(mg) * s_str;
            std::size_t pcnt = 1u;
            const uint32_t ucnt = static_cast<uint32_t>(ctx.grp_ecnt[g] - 1u);
            for (uint32_t u = 0u; u < ucnt; ++u) {
                psrcs[pcnt++] = scalar_ctx_node_ptr(ctx, ctx.multi_grp_unk[mg][u]) + off;
            }
            kt.xor_multi_region(piv_base[mg] + off, psrcs, pcnt, len, false);
        }
    }
}

constexpr uint16_t kScalarLocSumTag = 0x8000u;

LYNX_NOINLINE void scalar_stage2_prefolded_gf8(
    const ScalarDecodeCtx& ctx,
    const KernelTable&     kt) noexcept {
    const LrcPlan* const plan = ctx.plan;
    const uint32_t m = ctx.m;
    uint16_t active_src[kLrcMaxNodes + kLrcMaxGlobalR];
    uint8_t  fused8[4 * 264];
    uint32_t n_src = 0u;

    for (uint32_t d = 0u; d < plan->k; ++d) {
        if (ctx.is_erased[d] != 0u || scalar_ctx_node_ptr(ctx, d) == nullptr) {
            continue;
        }
        uint8_t col_v[4];
        uint8_t any = 0u;
        for (uint32_t u = 0u; u < m; ++u) {
            uint8_t acc = 0u;
            for (uint32_t ri = 0u; ri < m; ++ri) {
                const uint8_t c = plan->c8[ctx.chosen_rows[ri]][d];
                if (c != 0u) {
                    acc = static_cast<uint8_t>(acc ^ gf8_mul_s(ctx.inv.u8[u * m + ri], c));
                }
            }
            col_v[u] = acc;
            any |= acc;
        }
        if (any != 0u) {
            active_src[n_src] = static_cast<uint16_t>(d);
            for (uint32_t u = 0u; u < m; ++u) {
                fused8[u * 264u + n_src] = col_v[u];
            }
            ++n_src;
        }
    }
    for (uint32_t ri = 0u; ri < m; ++ri) {
        const uint32_t gnd = plan->k + plan->l + ctx.chosen_rows[ri];
        active_src[n_src] = static_cast<uint16_t>(gnd);
        for (uint32_t u = 0u; u < m; ++u) {
            fused8[u * 264u + n_src] = ctx.inv.u8[u * m + ri];
        }
        ++n_src;
    }
    for (uint32_t mg = 0u; mg < ctx.multi_grp_cnt; ++mg) {
        const uint32_t g   = ctx.multi_grps[mg];
        const uint32_t piv = ctx.grp_piv[g];
        uint8_t col_v[4];
        uint8_t any = 0u;
        for (uint32_t u = 0u; u < m; ++u) {
            uint8_t acc = 0u;
            for (uint32_t ri = 0u; ri < m; ++ri) {
                const uint8_t cp = scalar_coeff_gf8(plan, ctx.chosen_rows[ri], piv);
                if (cp != 0u) {
                    acc = static_cast<uint8_t>(acc ^ gf8_mul_s(ctx.inv.u8[u * m + ri], cp));
                }
            }
            col_v[u] = acc;
            any |= acc;
        }
        if (any != 0u) {
            active_src[n_src] = static_cast<uint16_t>(kScalarLocSumTag | mg);
            for (uint32_t u = 0u; u < m; ++u) {
                fused8[u * 264u + n_src] = col_v[u];
            }
            ++n_src;
        }
    }
    for (uint32_t u = 1u; u < m; ++u) {
        std::memmove(&fused8[u * n_src], &fused8[u * 264u], n_src);
    }

    uint8_t* unk_base[kLrcMaxGlobalR];
    for (uint32_t u = 0u; u < m; ++u) {
        unk_base[u] = ctx.out_recovered[ctx.erased_to_out[ctx.unk_nodes[u]]];
    }
    uint8_t* piv_base[kLrcMaxGlobalR];
    for (uint32_t mg = 0u; mg < ctx.multi_grp_cnt; ++mg) {
        piv_base[mg] = ctx.out_recovered[ctx.erased_to_out[ctx.grp_piv[ctx.multi_grps[mg]]]];
    }

    const std::size_t strip_b = (plan->k <= 16u) ? 4096u : ((plan->k <= 32u) ? 2048u : 4096u);
    const std::size_t strip_stride = round_up_64((ctx.shard_bytes < strip_b) ? ctx.shard_bytes : strip_b);
    const uint8_t* ptrs[kLrcMaxNodes + kLrcMaxGlobalR];

    for (std::size_t off = 0u; off < ctx.shard_bytes; off += strip_b) {
        const std::size_t rem = ctx.shard_bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;

        for (uint32_t mg = 0u; mg < ctx.multi_grp_cnt; ++mg) {
            const uint32_t g = ctx.multi_grps[mg];
            uint8_t* sg = ctx.ws + static_cast<std::size_t>(mg) * strip_stride;
            const uint32_t start = plan->group_starts[g];
            const uint32_t sz    = plan->group_sizes[g];
            std::size_t lcnt = 0u;
            for (uint32_t i = 0u; i < sz; ++i) {
                const uint32_t nd = start + i;
                if (ctx.is_erased[nd] == 0u) {
                    ptrs[lcnt++] = scalar_ctx_node_ptr(ctx, nd) + off;
                }
            }
            const uint32_t loc_nd = plan->k + g;
            if (ctx.is_erased[loc_nd] == 0u) {
                ptrs[lcnt++] = scalar_ctx_node_ptr(ctx, loc_nd) + off;
            }
            kt.xor_multi_region(sg, ptrs, lcnt, len, false);
        }

        for (uint32_t s = 0u; s < n_src; ++s) {
            const uint16_t tag = active_src[s];
            if ((tag & kScalarLocSumTag) == 0u) {
                ptrs[s] = scalar_ctx_node_ptr(ctx, tag) + off;
            } else {
                ptrs[s] = ctx.ws + static_cast<std::size_t>(tag & ~kScalarLocSumTag) * strip_stride;
            }
        }
        uint8_t* out_strip[kLrcMaxGlobalR];
        for (uint32_t u = 0u; u < m; ++u) {
            out_strip[u] = unk_base[u] + off;
        }
        if (n_src == 0u) {
            for (uint32_t u = 0u; u < m; ++u) {
                std::memset(out_strip[u], 0, len);
            }
        } else {
            kt.gf8_matvec(fused8, m, n_src, ptrs, out_strip, len, false);
        }

        for (uint32_t mg = 0u; mg < ctx.multi_grp_cnt; ++mg) {
            const uint32_t g = ctx.multi_grps[mg];
            const uint8_t* psrcs[kLrcMaxGlobalR + 1u];
            psrcs[0] = ctx.ws + static_cast<std::size_t>(mg) * strip_stride;
            std::size_t pcnt = 1u;
            const uint32_t ucnt = static_cast<uint32_t>(ctx.grp_ecnt[g] - 1u);
            for (uint32_t u = 0u; u < ucnt; ++u) {
                psrcs[pcnt++] = scalar_ctx_node_ptr(ctx, ctx.multi_grp_unk[mg][u]) + off;
            }
            kt.xor_multi_region(piv_base[mg] + off, psrcs, pcnt, len, false);
        }
    }
}

LYNX_NOINLINE void scalar_stage2_prefolded_gf16(
    const ScalarDecodeCtx& ctx,
    const KernelTable&     kt) noexcept {
    const LrcPlan* const plan = ctx.plan;
    const uint32_t m = ctx.m;
    uint16_t active_src[kLrcMaxNodes + kLrcMaxGlobalR];
    uint16_t fused16[4 * 264];
    uint32_t n_src = 0u;

    for (uint32_t d = 0u; d < plan->k; ++d) {
        if (ctx.is_erased[d] != 0u || scalar_ctx_node_ptr(ctx, d) == nullptr) {
            continue;
        }
        uint16_t col_v[4];
        uint16_t any = 0u;
        for (uint32_t u = 0u; u < m; ++u) {
            uint16_t acc = 0u;
            for (uint32_t ri = 0u; ri < m; ++ri) {
                const uint16_t c = plan->c16[ctx.chosen_rows[ri]][d];
                if (c != 0u) {
                    acc = static_cast<uint16_t>(acc ^ gf16_mul_s(ctx.inv.u16[u * m + ri], c));
                }
            }
            col_v[u] = acc;
            any |= acc;
        }
        if (any != 0u) {
            active_src[n_src] = static_cast<uint16_t>(d);
            for (uint32_t u = 0u; u < m; ++u) {
                fused16[u * 264u + n_src] = col_v[u];
            }
            ++n_src;
        }
    }
    for (uint32_t ri = 0u; ri < m; ++ri) {
        const uint32_t gnd = plan->k + plan->l + ctx.chosen_rows[ri];
        active_src[n_src] = static_cast<uint16_t>(gnd);
        for (uint32_t u = 0u; u < m; ++u) {
            fused16[u * 264u + n_src] = ctx.inv.u16[u * m + ri];
        }
        ++n_src;
    }
    for (uint32_t mg = 0u; mg < ctx.multi_grp_cnt; ++mg) {
        const uint32_t g   = ctx.multi_grps[mg];
        const uint32_t piv = ctx.grp_piv[g];
        uint16_t col_v[4];
        uint16_t any = 0u;
        for (uint32_t u = 0u; u < m; ++u) {
            uint16_t acc = 0u;
            for (uint32_t ri = 0u; ri < m; ++ri) {
                const uint16_t cp = scalar_coeff_gf16(plan, ctx.chosen_rows[ri], piv);
                if (cp != 0u) {
                    acc = static_cast<uint16_t>(acc ^ gf16_mul_s(ctx.inv.u16[u * m + ri], cp));
                }
            }
            col_v[u] = acc;
            any |= acc;
        }
        if (any != 0u) {
            active_src[n_src] = static_cast<uint16_t>(kScalarLocSumTag | mg);
            for (uint32_t u = 0u; u < m; ++u) {
                fused16[u * 264u + n_src] = col_v[u];
            }
            ++n_src;
        }
    }
    for (uint32_t u = 1u; u < m; ++u) {
        std::memmove(&fused16[u * n_src], &fused16[u * 264u], static_cast<std::size_t>(n_src) * sizeof(uint16_t));
    }

    uint8_t* unk_base[kLrcMaxGlobalR];
    for (uint32_t u = 0u; u < m; ++u) {
        unk_base[u] = ctx.out_recovered[ctx.erased_to_out[ctx.unk_nodes[u]]];
    }
    uint8_t* piv_base[kLrcMaxGlobalR];
    for (uint32_t mg = 0u; mg < ctx.multi_grp_cnt; ++mg) {
        piv_base[mg] = ctx.out_recovered[ctx.erased_to_out[ctx.grp_piv[ctx.multi_grps[mg]]]];
    }

    const bool is_gfni = (kt.isa == LYNX_ISA_AVX512_GFNI || kt.isa == LYNX_ISA_AVX2_GFNI);
    const bool single_gf16_stream = (m == 1u &&
                                     (kt.isa != LYNX_ISA_AVX512_GFNI || ctx.shard_bytes <= 8192u));
    const std::size_t strip_b = single_gf16_stream
        ? 1048576u
        : (is_gfni ? ((plan->k <= 16u) ? 32768u : 16384u)
                   : ((plan->k <= 16u) ? 16384u : 8192u));
    const std::size_t strip_stride = round_up_64((ctx.shard_bytes < strip_b) ? ctx.shard_bytes : strip_b);
    const uint8_t* ptrs[kLrcMaxNodes + kLrcMaxGlobalR];

    for (std::size_t off = 0u; off < ctx.shard_bytes; off += strip_b) {
        const std::size_t rem = ctx.shard_bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;

        for (uint32_t mg = 0u; mg < ctx.multi_grp_cnt; ++mg) {
            const uint32_t g = ctx.multi_grps[mg];
            uint8_t* sg = ctx.ws + static_cast<std::size_t>(mg) * strip_stride;
            const uint32_t start = plan->group_starts[g];
            const uint32_t sz    = plan->group_sizes[g];
            std::size_t lcnt = 0u;
            for (uint32_t i = 0u; i < sz; ++i) {
                const uint32_t nd = start + i;
                if (ctx.is_erased[nd] == 0u) {
                    ptrs[lcnt++] = scalar_ctx_node_ptr(ctx, nd) + off;
                }
            }
            const uint32_t loc_nd = plan->k + g;
            if (ctx.is_erased[loc_nd] == 0u) {
                ptrs[lcnt++] = scalar_ctx_node_ptr(ctx, loc_nd) + off;
            }
            kt.xor_multi_region(sg, ptrs, lcnt, len, false);
        }

        for (uint32_t s = 0u; s < n_src; ++s) {
            const uint16_t tag = active_src[s];
            if ((tag & kScalarLocSumTag) == 0u) {
                ptrs[s] = scalar_ctx_node_ptr(ctx, tag) + off;
            } else {
                ptrs[s] = ctx.ws + static_cast<std::size_t>(tag & ~kScalarLocSumTag) * strip_stride;
            }
        }
        uint8_t* out_strip[kLrcMaxGlobalR];
        for (uint32_t u = 0u; u < m; ++u) {
            out_strip[u] = unk_base[u] + off;
        }
        if (n_src == 0u) {
            for (uint32_t u = 0u; u < m; ++u) {
                std::memset(out_strip[u], 0, len);
            }
        } else if (single_gf16_stream) {
            uint8_t* dst = out_strip[0];
            if (fused16[0] == 1u) {
                std::memcpy(dst, ptrs[0], len);
            } else {
                kt.gf16_mul(dst, ptrs[0], fused16[0], len);
            }
            for (uint32_t s = 1u; s < n_src; ++s) {
                const uint16_t cf = fused16[s];
                if (cf == 1u) {
                    kt.xor_acc(dst, ptrs[s], len);
                } else if (cf != 0u) {
                    kt.gf16_muladd(dst, ptrs[s], cf, len);
                }
            }
        } else {
            kt.gf16_matvec(fused16, m, n_src, ptrs, out_strip, len, false);
        }

        for (uint32_t mg = 0u; mg < ctx.multi_grp_cnt; ++mg) {
            const uint32_t g = ctx.multi_grps[mg];
            const uint8_t* psrcs[kLrcMaxGlobalR + 1u];
            psrcs[0] = ctx.ws + static_cast<std::size_t>(mg) * strip_stride;
            std::size_t pcnt = 1u;
            const uint32_t ucnt = static_cast<uint32_t>(ctx.grp_ecnt[g] - 1u);
            for (uint32_t u = 0u; u < ucnt; ++u) {
                psrcs[pcnt++] = scalar_ctx_node_ptr(ctx, ctx.multi_grp_unk[mg][u]) + off;
            }
            kt.xor_multi_region(piv_base[mg] + off, psrcs, pcnt, len, false);
        }
    }
}

LYNX_NOINLINE void scalar_stage2_prefolded_gf32(
    const ScalarDecodeCtx& ctx,
    const KernelTable&     kt) noexcept {
    const LrcPlan* const plan = ctx.plan;
    const uint32_t m = ctx.m;
    uint16_t active_src[80];
    uint32_t fused32[8 * 80];
    uint32_t n_src = 0u;

    for (uint32_t d = 0u; d < plan->k; ++d) {
        if (ctx.is_erased[d] != 0u || scalar_ctx_node_ptr(ctx, d) == nullptr) {
            continue;
        }
        uint32_t col_v[8];
        uint32_t any = 0u;
        for (uint32_t u = 0u; u < m; ++u) {
            uint32_t acc = 0u;
            for (uint32_t ri = 0u; ri < m; ++ri) {
                const uint32_t c = plan->c32[ctx.chosen_rows[ri]][d];
                if (c != 0u) {
                    acc ^= gf32_mul_s(ctx.inv.u32[u * m + ri], c);
                }
            }
            col_v[u] = acc;
            any |= acc;
        }
        if (any != 0u) {
            active_src[n_src] = static_cast<uint16_t>(d);
            for (uint32_t u = 0u; u < m; ++u) {
                fused32[u * 80u + n_src] = col_v[u];
            }
            ++n_src;
        }
    }
    for (uint32_t ri = 0u; ri < m; ++ri) {
        const uint32_t gnd = plan->k + plan->l + ctx.chosen_rows[ri];
        active_src[n_src] = static_cast<uint16_t>(gnd);
        for (uint32_t u = 0u; u < m; ++u) {
            fused32[u * 80u + n_src] = ctx.inv.u32[u * m + ri];
        }
        ++n_src;
    }
    for (uint32_t mg = 0u; mg < ctx.multi_grp_cnt; ++mg) {
        const uint32_t g   = ctx.multi_grps[mg];
        const uint32_t piv = ctx.grp_piv[g];
        uint32_t col_v[8];
        uint32_t any = 0u;
        for (uint32_t u = 0u; u < m; ++u) {
            uint32_t acc = 0u;
            for (uint32_t ri = 0u; ri < m; ++ri) {
                const uint32_t cp = scalar_coeff_gf32(plan, ctx.chosen_rows[ri], piv);
                if (cp != 0u) {
                    acc ^= gf32_mul_s(ctx.inv.u32[u * m + ri], cp);
                }
            }
            col_v[u] = acc;
            any |= acc;
        }
        if (any != 0u) {
            active_src[n_src] = static_cast<uint16_t>(kScalarLocSumTag | mg);
            for (uint32_t u = 0u; u < m; ++u) {
                fused32[u * 80u + n_src] = col_v[u];
            }
            ++n_src;
        }
    }
    for (uint32_t u = 1u; u < m; ++u) {
        std::memmove(&fused32[u * n_src], &fused32[u * 80u], static_cast<std::size_t>(n_src) * sizeof(uint32_t));
    }

    uint8_t* unk_base[kLrcMaxGlobalR];
    for (uint32_t u = 0u; u < m; ++u) {
        unk_base[u] = ctx.out_recovered[ctx.erased_to_out[ctx.unk_nodes[u]]];
    }
    uint8_t* piv_base[kLrcMaxGlobalR];
    for (uint32_t mg = 0u; mg < ctx.multi_grp_cnt; ++mg) {
        piv_base[mg] = ctx.out_recovered[ctx.erased_to_out[ctx.grp_piv[ctx.multi_grps[mg]]]];
    }

    const std::size_t strip_b = (plan->k <= 16u) ? 4096u : ((plan->k <= 32u) ? 2048u : 4096u);
    const std::size_t strip_stride = round_up_64((ctx.shard_bytes < strip_b) ? ctx.shard_bytes : strip_b);
    const uint8_t* ptrs[80];

    for (std::size_t off = 0u; off < ctx.shard_bytes; off += strip_b) {
        const std::size_t rem = ctx.shard_bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;

        for (uint32_t mg = 0u; mg < ctx.multi_grp_cnt; ++mg) {
            const uint32_t g = ctx.multi_grps[mg];
            uint8_t* sg = ctx.ws + static_cast<std::size_t>(mg) * strip_stride;
            const uint32_t start = plan->group_starts[g];
            const uint32_t sz    = plan->group_sizes[g];
            std::size_t lcnt = 0u;
            for (uint32_t i = 0u; i < sz; ++i) {
                const uint32_t nd = start + i;
                if (ctx.is_erased[nd] == 0u) {
                    ptrs[lcnt++] = scalar_ctx_node_ptr(ctx, nd) + off;
                }
            }
            const uint32_t loc_nd = plan->k + g;
            if (ctx.is_erased[loc_nd] == 0u) {
                ptrs[lcnt++] = scalar_ctx_node_ptr(ctx, loc_nd) + off;
            }
            kt.xor_multi_region(sg, ptrs, lcnt, len, false);
        }

        for (uint32_t s = 0u; s < n_src; ++s) {
            const uint16_t tag = active_src[s];
            if ((tag & kScalarLocSumTag) == 0u) {
                ptrs[s] = scalar_ctx_node_ptr(ctx, tag) + off;
            } else {
                ptrs[s] = ctx.ws + static_cast<std::size_t>(tag & ~kScalarLocSumTag) * strip_stride;
            }
        }
        uint8_t* out_strip[kLrcMaxGlobalR];
        for (uint32_t u = 0u; u < m; ++u) {
            out_strip[u] = unk_base[u] + off;
        }
        if (n_src == 0u) {
            for (uint32_t u = 0u; u < m; ++u) {
                std::memset(out_strip[u], 0, len);
            }
        } else {
            bulk_gf32_matvec_le80(kt, fused32, m, n_src, ptrs, out_strip, len, false);
        }

        for (uint32_t mg = 0u; mg < ctx.multi_grp_cnt; ++mg) {
            const uint32_t g = ctx.multi_grps[mg];
            const uint8_t* psrcs[kLrcMaxGlobalR + 1u];
            psrcs[0] = ctx.ws + static_cast<std::size_t>(mg) * strip_stride;
            std::size_t pcnt = 1u;
            const uint32_t ucnt = static_cast<uint32_t>(ctx.grp_ecnt[g] - 1u);
            for (uint32_t u = 0u; u < ucnt; ++u) {
                psrcs[pcnt++] = scalar_ctx_node_ptr(ctx, ctx.multi_grp_unk[mg][u]) + off;
            }
            kt.xor_multi_region(piv_base[mg] + off, psrcs, pcnt, len, false);
        }
    }
}

LYNX_NOINLINE void scalar_stage3_reencode_globals_gf8_16(
    const ScalarDecodeCtx& ctx,
    const KernelTable&     kt) noexcept {
    const LrcPlan* const plan = ctx.plan;
    const uint8_t* data_ptrs[kLrcMaxNodes];
    for (uint32_t d = 0u; d < plan->k; ++d) {
        data_ptrs[d] = scalar_ctx_node_ptr(ctx, d);
    }
    uint8_t* g_outs[kLrcMaxGlobalR];
    for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) {
        const uint32_t nd = plan->k + plan->l + ctx.glob_erased[ge];
        g_outs[ge] = ctx.out_recovered[ctx.erased_to_out[nd]];
    }
    union {
        uint8_t  m8[4 * 256];
        uint16_t m16[4 * 256];
    } gmat;
    if (plan->base_field_bits == 8u) {
        gmat.m8[0] = 0u;
        for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) {
            std::memcpy(&gmat.m8[ge * plan->k], plan->c8[ctx.glob_erased[ge]], plan->k);
        }
        const bool is_wide_strip = (kt.isa == LYNX_ISA_AVX512_GFNI || kt.isa == LYNX_ISA_AVX512 ||
                                    kt.isa == LYNX_ISA_AVX2_GFNI);
        const std::size_t strip_b = is_wide_strip ? 32768u : 4096u;
        const uint8_t* in_s[kLrcMaxNodes];
        uint8_t*       out_s[kLrcMaxGlobalR];
        for (std::size_t off = 0u; off < ctx.shard_bytes; off += strip_b) {
            const std::size_t len = (ctx.shard_bytes - off < strip_b) ? (ctx.shard_bytes - off) : strip_b;
            for (uint32_t d = 0u; d < plan->k; ++d) in_s[d] = data_ptrs[d] + off;
            for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) out_s[ge] = g_outs[ge] + off;
            kt.gf8_matvec(gmat.m8, ctx.glob_ecnt, plan->k, in_s, out_s, len, false);
        }
    } else {
        gmat.m16[0] = 0u;
        for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) {
            std::memcpy(&gmat.m16[ge * plan->k], plan->c16[ctx.glob_erased[ge]],
                        static_cast<std::size_t>(plan->k) * sizeof(uint16_t));
        }
        if (ctx.shard_bytes <= 4096u) {
            kt.gf16_matvec(gmat.m16, ctx.glob_ecnt, plan->k, data_ptrs, g_outs, ctx.shard_bytes, false);
        } else {
            const bool is_gfni = (kt.isa == LYNX_ISA_AVX512_GFNI || kt.isa == LYNX_ISA_AVX2_GFNI);
            const std::size_t strip_b = is_gfni
                ? ((plan->k <= 16u) ? 32768u : 65536u)
                : ((plan->k <= 16u) ? 16384u : 8192u);
            const uint8_t* in_s[kLrcMaxNodes];
            uint8_t*       out_s[kLrcMaxGlobalR];
            for (std::size_t off = 0u; off < ctx.shard_bytes; off += strip_b) {
                const std::size_t len = (ctx.shard_bytes - off < strip_b) ? (ctx.shard_bytes - off) : strip_b;
                for (uint32_t d = 0u; d < plan->k; ++d) in_s[d] = data_ptrs[d] + off;
                for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) out_s[ge] = g_outs[ge] + off;
                kt.gf16_mul_add_batch(gmat.m16, ctx.glob_ecnt, plan->k, in_s, out_s, len, false);
            }
        }
    }
}

LYNX_NOINLINE void scalar_stage3_reencode_globals_gf32(
    const ScalarDecodeCtx& ctx,
    const KernelTable&     kt) noexcept {
    const LrcPlan* const plan = ctx.plan;
    const uint8_t* data_ptrs[64];
    for (uint32_t d = 0u; d < plan->k; ++d) {
        data_ptrs[d] = scalar_ctx_node_ptr(ctx, d);
    }
    uint8_t* g_outs[kLrcMaxGlobalR];
    for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) {
        const uint32_t nd = plan->k + plan->l + ctx.glob_erased[ge];
        g_outs[ge] = ctx.out_recovered[ctx.erased_to_out[nd]];
    }
    if (ctx.glob_ecnt == 1u && (ctx.shard_bytes >= 8192u || kt.isa != LYNX_ISA_AVX512_GFNI)) {
        fast_gf32_row1_field_split(
            kt, plan->c32[ctx.glob_erased[0]], plan->k, data_ptrs, g_outs[0], ctx.shard_bytes, false);
    } else {
        uint32_t gmat[8 * 64];
        for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) {
            std::memcpy(&gmat[ge * plan->k], plan->c32[ctx.glob_erased[ge]],
                        static_cast<std::size_t>(plan->k) * sizeof(uint32_t));
        }
        bulk_gf32_matvec_le80(kt, gmat, ctx.glob_ecnt, plan->k, data_ptrs, g_outs, ctx.shard_bytes, false);
    }
}

LYNX_NOINLINE LynxResult decode_scalar_erased(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    uint8_t               glob_helper_mask,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    uint8_t*              ws) noexcept {
    ScalarDecodeCtx ctx;
    ctx.plan           = plan;
    ctx.helper_packets = helper_packets;
    ctx.out_recovered  = out_recovered;
    ctx.shard_bytes    = shard_bytes;
    ctx.ws             = ws;
    ctx.glob_ecnt      = 0u;
    ctx.excess_total   = 0u;
    ctx.surv_row_cnt   = 0u;
    ctx.multi_grp_cnt  = 0u;
    ctx.m              = 0u;
    if (plan->base_field_bits == 8u) {
        ctx.inv.u8[0] = 0u;
    } else if (plan->base_field_bits == 16u) {
        ctx.inv.u16[0] = 0u;
    } else {
        ctx.inv.u32[0] = 0u;
    }

    std::memset(ctx.is_erased, 0, plan->n);
    for (uint32_t i = 0u; i < plan->n; ++i) {
        ctx.erased_to_out[i] = UINT16_MAX;
    }
    for (uint32_t i = 0u; i < erased_count; ++i) {
        const uint32_t nd = erased_nodes[i];
        ctx.is_erased[nd]     = 1u;
        ctx.erased_to_out[nd] = static_cast<uint16_t>(i);
    }

    /* Group classification: single-erased groups repair via pure local XOR! */
    std::memset(ctx.grp_ecnt, 0, plan->l);
    for (uint32_t g = 0u; g < plan->l; ++g) {
        const uint32_t start = plan->group_starts[g];
        const uint32_t sz    = plan->group_sizes[g];
        uint16_t local_e[kLrcMaxGlobalR + 1u];
        uint8_t  ec = 0u;
        for (uint32_t i = 0u; i < sz; ++i) {
            const uint32_t nd = start + i;
            if (ctx.is_erased[nd] != 0u) {
                if (ec > plan->r) {
                    return LYNX_UNCORRECTABLE;
                }
                local_e[ec++] = static_cast<uint16_t>(nd);
            }
        }
        const uint32_t loc_nd = plan->k + g;
        if (ctx.is_erased[loc_nd] != 0u) {
            if (ec > plan->r) {
                return LYNX_UNCORRECTABLE;
            }
            local_e[ec++] = static_cast<uint16_t>(loc_nd);
        }
        ctx.grp_ecnt[g] = ec;
        if (ec >= 1u) {
            ctx.grp_piv[g] = local_e[0];
        }
        if (ec > 1u) {
            const uint32_t ex = static_cast<uint32_t>(ec - 1u);
            if (ctx.excess_total + ex > plan->r || ctx.multi_grp_cnt >= kLrcMaxGlobalR) {
                return LYNX_UNCORRECTABLE;
            }
            const uint32_t mg = ctx.multi_grp_cnt++;
            ctx.multi_grps[mg] = static_cast<uint16_t>(g);
            for (uint32_t u = 0u; u < ex; ++u) {
                ctx.multi_grp_unk[mg][u] = local_e[u + 1u];
            }
            ctx.excess_total += ex;
        }
    }
    for (uint32_t j = 0u; j < plan->r; ++j) {
        const uint32_t nd = plan->k + plan->l + j;
        if (ctx.is_erased[nd] != 0u) {
            ctx.glob_erased[ctx.glob_ecnt++] = static_cast<uint16_t>(j);
        }
    }
    if (ctx.excess_total + ctx.glob_ecnt > plan->r) {
        return LYNX_UNCORRECTABLE;
    }

    /* L6: Pre-validate & invert reduced m x m global system BEFORE Stage 1 touches any output buffer! */
    if (plan->base_field_bits == 32u) {
        /* Prefer rows 7..4 first on SCALAR_64_8_8 so m <= 4 hits half-cost Moore-Butterfly P[4..7]! */
        for (uint32_t ri = plan->r; ri > 0u; --ri) {
            const uint32_t row = ri - 1u;
            const uint32_t gnd = plan->k + plan->l + row;
            if (ctx.is_erased[gnd] == 0u && ((glob_helper_mask & (1u << row)) != 0u) && helper_packets[gnd] != nullptr) {
                ctx.surv_rows[ctx.surv_row_cnt++] = static_cast<uint16_t>(row);
            }
        }
    } else {
        for (uint32_t row = 0u; row < plan->r; ++row) {
            const uint32_t gnd = plan->k + plan->l + row;
            if (ctx.is_erased[gnd] == 0u && ((glob_helper_mask & (1u << row)) != 0u) && helper_packets[gnd] != nullptr) {
                ctx.surv_rows[ctx.surv_row_cnt++] = static_cast<uint16_t>(row);
            }
        }
    }

    if (ctx.excess_total > 0u) {
        if (!scalar_solve_reduced_matrix(ctx)) {
            return LYNX_UNCORRECTABLE;
        }
    }

    /* Stage 1 (L6 local-first peeling): Recover singleton-erased groups BEFORE global matvec!
     * When excess_total == 0 && glob_ecnt > 0, strip-tile Stage 1 + Stage 3 together in L2! */
    bool has_singleton_data = false;
    for (uint32_t g = 0u; g < plan->l; ++g) {
        if (ctx.grp_ecnt[g] == 1u && ctx.grp_piv[g] < plan->k) {
            has_singleton_data = true;
            break;
        }
    }
    const bool is_gfni_s13 = (kt.isa == LYNX_ISA_AVX512_GFNI || kt.isa == LYNX_ISA_AVX2_GFNI);
    if ((has_singleton_data || (plan->base_field_bits == 16u && !is_gfni_s13)) &&
        ctx.excess_total == 0u && ctx.glob_ecnt > 0u) {
        if (plan->base_field_bits == 32u) {
            scalar_stage13_fused_gf32(ctx, kt);
        } else {
            scalar_stage13_fused_gf8_16(ctx, kt);
        }
        return LYNX_SUCCESS;
    }

    scalar_stage1_singleton_xor(ctx, kt);

    if (ctx.excess_total > 0u) {
        bool all_hi4_rows = (plan->base_field_bits == 32u && ctx.m >= 2u && ctx.m <= 4u &&
                             plan->variant == LRC_VAR_ARENA_SCALAR_64_8_8);
        if (all_hi4_rows) {
            for (uint32_t ri = 0u; ri < ctx.m; ++ri) {
                if (ctx.chosen_rows[ri] < 4u) {
                    all_hi4_rows = false;
                    break;
                }
            }
        }

        if (plan->base_field_bits == 32u && ctx.m == 1u &&
            (shard_bytes >= 8192u || kt.isa != LYNX_ISA_AVX512_GFNI)) {
            scalar_stage2_gf32_row1(ctx, kt);
        } else if (all_hi4_rows) {
            scalar_stage2_moore64_hi4(ctx, kt);
        } else if (plan->base_field_bits == 8u) {
            scalar_stage2_prefolded_gf8(ctx, kt);
        } else if (plan->base_field_bits == 16u) {
            scalar_stage2_prefolded_gf16(ctx, kt);
        } else {
            scalar_stage2_prefolded_gf32(ctx, kt);
        }
    }

    /* Stage 3: Re-encode all erased global parities P[j]! */
    if (ctx.glob_ecnt > 0u) {
        if (plan->base_field_bits == 32u) {
            scalar_stage3_reencode_globals_gf32(ctx, kt);
        } else {
            scalar_stage3_reencode_globals_gf8_16(ctx, kt);
        }
    }

    return LYNX_SUCCESS;
}

/* Profile 309 (alpha = 4, 28G/82X) exact 10S pair repair + general <= 6 MR decode! */
LYNX_NOINLINE LynxResult repair_p309_subpackets(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    uint8_t*              ws) noexcept {
    const std::size_t pkt_bytes = shard_bytes / 4u;

    uint8_t is_erased[22];
    uint32_t erased_to_out[22];
    std::memset(is_erased, 0, sizeof(is_erased));
    for (uint32_t i = 0u; i < 22u; ++i) {
        erased_to_out[i] = UINT32_MAX;
    }
    for (uint32_t i = 0u; i < erased_count; ++i) {
        is_erased[erased_nodes[i]]     = 1u;
        erased_to_out[erased_nodes[i]] = i;
    }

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

    /* Fast Path A: Single local-group failure (or 1-per-group local XORs, 8S each) via xor_multi_region. */
    if (glob_ecnt == 0u && grp_ecnt[0] <= 1u && grp_ecnt[1] <= 1u) {
        for (uint32_t g = 0u; g < 2u; ++g) {
            if (grp_ecnt[g] != 1u) {
                continue;
            }
            const uint32_t target = grp_erased[g][0];
            uint8_t* dst_shard = out_recovered[erased_to_out[target]];
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint8_t* srcs[8];
                std::size_t scnt = 0u;
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t nd = g * 8u + i;
                    if (nd != target) {
                        srcs[scnt++] = helper_packets[nd * 4u + p];
                    }
                }
                const uint32_t loc_nd = 16u + g;
                if (loc_nd != target) {
                    srcs[scnt++] = helper_packets[loc_nd * 4u + p];
                }
                kt.xor_multi_region(dst_shard + p * pkt_bytes, srcs, scnt, pkt_bytes, false);
            }
        }
        return LYNX_SUCCESS;
    }

    /*
     * Fast Path B: Exact 10.00S None-poisoned same-group pair repair (72/72 pairs incl. local XOR!).
     * L2-strip-tiled: reads the 8 outside-group packets ONCE across all 4 global rows via 4x8 gf8_matvec!
     */
    if (erased_count == 2u && glob_ecnt == 0u &&
        ((grp_ecnt[0] == 2u && grp_ecnt[1] == 0u) || (grp_ecnt[0] == 0u && grp_ecnt[1] == 2u))) {
        const uint32_t tg = (grp_ecnt[0] == 2u) ? 0u : 1u;
        const uint32_t og = 1u - tg;
        const uint32_t mt = (tg == 0u) ? 0u : 3u;
        const uint32_t mo = 3u ^ mt;
        const uint32_t nd_a = grp_erased[tg][0];
        const uint32_t nd_b = grp_erased[tg][1];
        uint8_t* out_a = out_recovered[erased_to_out[nd_a]];
        uint8_t* out_b = out_recovered[erased_to_out[nd_b]];

        uint8_t inv_diff[4];
        uint8_t og_mat[4 * 8];
        uint8_t home_c[4][9];
        uint32_t home_nd[8];
        uint32_t home_cnt = 0u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t nd = tg * 8u + i;
            if (nd != nd_a && nd != nd_b) {
                home_nd[home_cnt++] = nd;
            }
        }
        const uint32_t loc_nd = 16u + tg;
        const bool loc_surv = (loc_nd != nd_a && loc_nd != nd_b);

        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint8_t ca = scalar_coeff_gf8(plan, j, nd_a);
            const uint8_t cb = scalar_coeff_gf8(plan, j, nd_b);
            const uint8_t diff_c = static_cast<uint8_t>(ca ^ cb);
            if (diff_c == 0u) {
                return LYNX_UNCORRECTABLE;
            }
            const uint8_t iv = gf8_inv_s(diff_c);
            inv_diff[j] = iv;
            for (uint32_t i = 0u; i < 8u; ++i) {
                og_mat[j * 8u + i] = gf8_mul_s(iv, plan->c8[j][og * 8u + i]);
            }
            for (uint32_t h = 0u; h < home_cnt; ++h) {
                home_c[j][h] = gf8_mul_s(iv, plan->c8[j][home_nd[h]]);
            }
            home_c[j][home_cnt] = gf8_mul_s(iv, cb); /* coefficient on loc_ab */
        }

        const uint32_t out_p = (0u & (3u ^ mt)) ^ (mo & 0u);
        const std::size_t strip_b = 8192u;
        const std::size_t s_stride = round_up_64((pkt_bytes < strip_b) ? pkt_bytes : strip_b);
        uint8_t* loc_ab = ws;

        for (std::size_t off = 0u; off < pkt_bytes; off += strip_b) {
            const std::size_t rem = pkt_bytes - off;
            const std::size_t len = (rem < strip_b) ? rem : strip_b;

            /* 1. Compute scaled outside-group contributions for all 4 packets directly into out_a[0..3]! */
            const uint8_t* og_in[8];
            uint8_t* oa_strip[4];
            for (uint32_t i = 0u; i < 8u; ++i) {
                og_in[i] = helper_packets[(og * 8u + i) * 4u + out_p] + off;
            }
            for (uint32_t j = 0u; j < 4u; ++j) {
                oa_strip[j] = out_a + j * pkt_bytes + off;
            }
            kt.gf8_matvec(og_mat, 4u, 8u, og_in, oa_strip, len, false);

            /* 2. For each packet j = 0..3: compute L1D-hot loc_ab, finish out_a[j], and recover out_b[j]! */
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t y_j = j & (3u ^ mt);
                const uint8_t* lsrcs[8];
                std::size_t lcnt = 0u;
                const uint8_t* rsrcs[10];
                uint8_t rcoef[10];
                std::size_t rcnt = 0u;

                for (uint32_t h = 0u; h < home_cnt; ++h) {
                    const uint8_t* hp = helper_packets[home_nd[h] * 4u + j] + off;
                    lsrcs[lcnt++] = hp;
                    if (home_c[j][h] != 0u) {
                        rsrcs[rcnt] = hp;
                        rcoef[rcnt] = home_c[j][h];
                        ++rcnt;
                    }
                }
                if (loc_surv) {
                    lsrcs[lcnt++] = helper_packets[loc_nd * 4u + j] + off;
                }
                kt.xor_multi_region(loc_ab, lsrcs, lcnt, len, false);

                rsrcs[rcnt] = helper_packets[(18u + j) * 4u + y_j] + off;
                rcoef[rcnt] = inv_diff[j];
                ++rcnt;
                if (home_c[j][home_cnt] != 0u) {
                    rsrcs[rcnt] = loc_ab;
                    rcoef[rcnt] = home_c[j][home_cnt];
                    ++rcnt;
                }
                kt.gf8_lincomb(oa_strip[j], rsrcs, rcoef, rcnt, len, true);
                kt.xor_diff(loc_ab, oa_strip[j], out_b + j * pkt_bytes + off, len);
            }
        }
        (void)s_stride;
        return LYNX_SUCCESS;
    }

    /*
     * General <= 6 MR multi-loss path on Profile 309:
     *   1. Single-erased groups repair via fused xor_multi_region per packet p = 0..3.
     *   2. Multi-erased groups: solve (4*excess) x (4*excess) inverse FIRST, pre-fold
     *      M_fused = inv * RHS_coeffs, and execute ONE batched gf8_matvec per 8 KiB strip!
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

    for (uint32_t g = 0u; g < 2u; ++g) {
        if (grp_ecnt[g] != 1u) {
            continue;
        }
        const uint32_t target = grp_erased[g][0];
        uint8_t* dst = out_recovered[erased_to_out[target]];
        for (uint32_t p = 0u; p < 4u; ++p) {
            uint8_t* dp = dst + p * pkt_bytes;
            const uint8_t* srcs[8];
            std::size_t scnt = 0u;
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t nd = g * 8u + i;
                if (nd != target) {
                    srcs[scnt++] = pkt_ptr[nd][p];
                }
            }
            const uint32_t loc_nd = 16u + g;
            if (loc_nd != target) {
                srcs[scnt++] = pkt_ptr[loc_nd][p];
            }
            kt.xor_multi_region(dp, srcs, scnt, pkt_bytes, false);
            pkt_ptr[target][p] = dp;
        }
    }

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
        uint32_t unk_nd[4];
        uint32_t unk_piv[4];
        uint32_t unk_grp[4];
        uint32_t nu = 0u;
        for (uint32_t g = 0u; g < 2u; ++g) {
            if (grp_ecnt[g] <= 1u) {
                continue;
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

        /*
         * 2-Stage L2-Tiled Factored Decode for Profile 309 (2.5x less arithmetic & 0 pre-fold setup!):
         *   Stage A: For each group g in {0, 1} and packet p in {0..3}, run ONE tiny nu x n_g
         *            (<= 4 x 8) gf8_matvec accumulating into rhs[r_g][p ^ (g ? surv_g[r_g] : 0)],
         *            then XOR surviving global P[surv_g[r_g]][y].
         *   Stage B: Solve unk[0..dim-1] = inv[dim x dim] * rhs[0..dim-1] directly in L1D!
         * Workspace: 8 loc_sums + dim rhs <= 24 * s_stride (exact fit inside 24 * p_stride!).
         */
        uint8_t  g_src_nd[2][9];
        uint8_t  g_src_is_ls[2][9];
        uint8_t  g_mat[2][4 * 9];
        uint32_t g_cnt[2] = {0u, 0u};

        for (uint32_t g = 0u; g < 2u; ++g) {
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t nd = g * 8u + i;
                if (is_erased[nd] != 0u && grp_ecnt[g] > 1u) {
                    continue;
                }
                if (pkt_ptr[nd][0] == nullptr) {
                    continue;
                }
                uint8_t any = 0u;
                for (uint32_t r_g = 0u; r_g < nu; ++r_g) {
                    const uint8_t c = plan->c8[surv_g[r_g]][nd];
                    g_mat[g][r_g * 9u + g_cnt[g]] = c;
                    any |= c;
                }
                if (any != 0u) {
                    g_src_nd[g][g_cnt[g]]    = static_cast<uint8_t>(nd);
                    g_src_is_ls[g][g_cnt[g]] = 0u;
                    ++g_cnt[g];
                }
            }
            if (grp_ecnt[g] > 1u) {
                const uint32_t piv = grp_erased[g][0];
                uint8_t any = 0u;
                for (uint32_t r_g = 0u; r_g < nu; ++r_g) {
                    const uint8_t cp = scalar_coeff_gf8(plan, surv_g[r_g], piv);
                    g_mat[g][r_g * 9u + g_cnt[g]] = cp;
                    any |= cp;
                }
                if (any != 0u) {
                    g_src_nd[g][g_cnt[g]]    = static_cast<uint8_t>(g);
                    g_src_is_ls[g][g_cnt[g]] = 1u;
                    ++g_cnt[g];
                }
            }
            if (g_cnt[g] > 0u) {
                for (uint32_t r_g = 1u; r_g < nu; ++r_g) {
                    std::memmove(&g_mat[g][r_g * g_cnt[g]], &g_mat[g][r_g * 9u], g_cnt[g]);
                }
            }
        }

        uint8_t* unk_base[16];
        for (std::size_t idx = 0u; idx < dim; ++idx) {
            const uint32_t u = static_cast<uint32_t>(idx / 4u);
            const uint32_t p = static_cast<uint32_t>(idx % 4u);
            unk_base[idx] = out_recovered[erased_to_out[unk_nd[u]]] + p * pkt_bytes;
            pkt_ptr[unk_nd[u]][p] = unk_base[idx];
        }
        for (uint32_t g = 0u; g < 2u; ++g) {
            if (grp_ecnt[g] <= 1u) {
                continue;
            }
            const uint32_t piv = grp_erased[g][0];
            uint8_t* dst = out_recovered[erased_to_out[piv]];
            for (uint32_t p = 0u; p < 4u; ++p) {
                pkt_ptr[piv][p] = dst + p * pkt_bytes;
            }
        }

        const std::size_t strip_b  = 4096u;
        const std::size_t s_stride = round_up_64((pkt_bytes < strip_b) ? pkt_bytes : strip_b);
        uint8_t* const rhs_base    = ws + 8u * s_stride;
        for (std::size_t off = 0u; off < pkt_bytes; off += strip_b) {
            const std::size_t rem = pkt_bytes - off;
            const std::size_t len = (rem < strip_b) ? rem : strip_b;

            /* 1. Local survivor sums in L1D/L2 */
            for (uint32_t g = 0u; g < 2u; ++g) {
                if (grp_ecnt[g] <= 1u) {
                    continue;
                }
                for (uint32_t p = 0u; p < 4u; ++p) {
                    uint8_t* sg = ws + (g * 4u + p) * s_stride;
                    const uint8_t* lsrcs[8];
                    std::size_t lcnt = 0u;
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        const uint32_t nd = g * 8u + i;
                        if (is_erased[nd] == 0u) {
                            lsrcs[lcnt++] = pkt_ptr[nd][p] + off;
                        }
                    }
                    const uint32_t loc_nd = 16u + g;
                    if (is_erased[loc_nd] == 0u) {
                        lsrcs[lcnt++] = pkt_ptr[loc_nd][p] + off;
                    }
                    kt.xor_multi_region(sg, lsrcs, lcnt, len, false);
                }
            }

            /* 2. Stage A: Group-factored RHS syndromes (4 x (nu x <=8) + 4 x (nu x <=8))! */
            bool rhs_init = false;
            if (g_cnt[0] > 0u) {
                for (uint32_t y = 0u; y < 4u; ++y) {
                    const uint8_t* in0[9];
                    for (uint32_t k_i = 0u; k_i < g_cnt[0]; ++k_i) {
                        in0[k_i] = (g_src_is_ls[0][k_i] == 0u)
                            ? (pkt_ptr[g_src_nd[0][k_i]][y] + off)
                            : (ws + y * s_stride);
                    }
                    uint8_t* out0[4];
                    for (uint32_t r_g = 0u; r_g < nu; ++r_g) {
                        out0[r_g] = rhs_base + static_cast<std::size_t>(r_g * 4u + y) * s_stride;
                    }
                    kt.gf8_matvec(g_mat[0], nu, g_cnt[0], in0, out0, len, false);
                }
                rhs_init = true;
            }
            if (g_cnt[1] > 0u) {
                for (uint32_t u = 0u; u < 4u; ++u) {
                    const uint8_t* in1[9];
                    for (uint32_t k_i = 0u; k_i < g_cnt[1]; ++k_i) {
                        in1[k_i] = (g_src_is_ls[1][k_i] == 0u)
                            ? (pkt_ptr[g_src_nd[1][k_i]][u] + off)
                            : (ws + (4u + u) * s_stride);
                    }
                    uint8_t* out1[4];
                    for (uint32_t r_g = 0u; r_g < nu; ++r_g) {
                        const uint32_t y = u ^ surv_g[r_g];
                        out1[r_g] = rhs_base + static_cast<std::size_t>(r_g * 4u + y) * s_stride;
                    }
                    kt.gf8_matvec(g_mat[1], nu, g_cnt[1], in1, out1, len, rhs_init);
                }
                rhs_init = true;
            }
            const uint8_t* rhs_in[16];
            uint8_t* out_strip[16];
            for (uint32_t r_g = 0u; r_g < nu; ++r_g) {
                const uint32_t j = surv_g[r_g];
                for (uint32_t y = 0u; y < 4u; ++y) {
                    const std::size_t eq_row = static_cast<std::size_t>(r_g) * 4u + y;
                    uint8_t* const rb = rhs_base + eq_row * s_stride;
                    if (!rhs_init) {
                        std::memcpy(rb, pkt_ptr[18u + j][y] + off, len);
                    } else {
                        kt.xor_acc(rb, pkt_ptr[18u + j][y] + off, len);
                    }
                    rhs_in[eq_row]    = rb;
                    out_strip[eq_row] = unk_base[eq_row] + off;
                }
            }

            /* 3. Stage B: Tiny L1D-hot dim x dim inverse matvec! */
            kt.gf8_matvec(inv, dim, dim, rhs_in, out_strip, len, false);

            /* 4. Recover pivots while local sums & unknowns are L1D-hot! */
            for (uint32_t g = 0u; g < 2u; ++g) {
                if (grp_ecnt[g] <= 1u) {
                    continue;
                }
                const uint32_t piv = grp_erased[g][0];
                uint8_t* dst = out_recovered[erased_to_out[piv]];
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint8_t* psrcs[6];
                    psrcs[0] = ws + (g * 4u + p) * s_stride;
                    std::size_t pcnt = 1u;
                    for (uint32_t e = 1u; e < grp_ecnt[g]; ++e) {
                        psrcs[pcnt++] = pkt_ptr[grp_erased[g][e]][p] + off;
                    }
                    kt.xor_multi_region(dst + p * pkt_bytes + off, psrcs, pcnt, len, false);
                }
            }
        }
    }

    /* Re-encode any erased global parities P[j][y] (fuse all 4 planes when j == 0 and contiguous). */
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (is_erased[18u + j] == 0u) {
            continue;
        }
        uint8_t* dst = out_recovered[erased_to_out[18u + j]];
        bool contig_j0 = (j == 0u);
        if (contig_j0) {
            for (uint32_t i = 0u; i < 16u && contig_j0; ++i) {
                for (uint32_t y = 1u; y < 4u; ++y) {
                    if (pkt_ptr[i][y] != pkt_ptr[i][0] + y * pkt_bytes) {
                        contig_j0 = false;
                        break;
                    }
                }
            }
        }
        if (contig_j0) {
            const uint8_t* in16[16];
            for (uint32_t i = 0u; i < 16u; ++i) {
                in16[i] = pkt_ptr[i][0];
            }
            kt.gf8_lincomb(dst, in16, plan->c8[0], 16u, shard_bytes, false);
            for (uint32_t y = 0u; y < 4u; ++y) {
                pkt_ptr[18u][y] = dst + y * pkt_bytes;
            }
            continue;
        }
        for (uint32_t y = 0u; y < 4u; ++y) {
            const uint8_t* in16[16];
            for (uint32_t i = 0u; i < 8u; ++i) {
                in16[i]      = pkt_ptr[i][y];
                in16[8u + i] = pkt_ptr[8u + i][y ^ j];
            }
            uint8_t* dp = dst + y * pkt_bytes;
            kt.gf8_lincomb(dp, in16, plan->c8[j], 16u, pkt_bytes, false);
            pkt_ptr[18u + j][y] = dp;
        }
    }
    return LYNX_SUCCESS;
}

} // namespace

/* ========================================================================== */
/* Shared Profile 308 / AS_PACK4_LW Plane Evaluator                           */
/* (100% bit-identical to 13G/80X circuit; L2-strip-tiled single-pass         */
/*  xor_multi_region + gf8_matvec on all SIMD ISAs, 2 KiB L1D-tiled on SCALAR)*/
/* ========================================================================== */

void eval_13g_80x_plane(
    const KernelTable&    kt,
    const uint8_t* const* in16,
    uint8_t* const*       out_g4,
    uint8_t* const*       out_l2,
    std::size_t           bytes,
    uint8_t*              wires20_base) noexcept {
    if (kt.isa == LYNX_ISA_SCALAR && wires20_base != nullptr) {
        /* 2 KiB L1D-hot 13G/80X straight-line XOR circuit on SCALAR (~2.6x faster than scalar gf8_matvec!). */
        static const uint8_t kGateC[13] = {
            0x0Au, 0x4Eu, 0x0Au, 0x0Au, 0x45u, 0xDDu, 0x12u,
            0x19u, 0x57u, 0x5Cu, 0x80u, 0xC5u, 0x18u,
        };
        static const uint32_t kGateM[13] = {
            0x003u, 0x00Du, 0x012u, 0x022u, 0x031u, 0x022u, 0x2A5u,
            0x244u, 0x2D5u, 0x374u, 0x384u, 0x2F9u, 0xB69u,
        };
        static const uint32_t kOutM[16] = {
            0x330B1u, 0x376F2u, 0x37B69u, 0x27097u, 0x33279u, 0x3751Bu, 0x37861u, 0x272B2u,
            0x50D02u, 0x48089u, 0x593C5u, 0x5527Du, 0x50E8Au, 0x48270u, 0x59080u, 0x55045u,
        };
        const std::size_t strip_b = 2048u;
        const std::size_t stride  = round_up_64((bytes < strip_b) ? bytes : strip_b);
        uint8_t* const tmp_gate   = wires20_base + 19u * stride;
        for (std::size_t off = 0u; off < bytes; off += strip_b) {
            const std::size_t rem = bytes - off;
            const std::size_t len = (rem < strip_b) ? rem : strip_b;
            for (uint32_t w = 0u; w < 19u; ++w) {
                std::memset(wires20_base + static_cast<std::size_t>(w) * stride, 0, len);
            }
            for (uint32_t idx = 0u; idx < 16u; ++idx) {
                const uint32_t m = kOutM[idx];
                const uint8_t* const src_i = in16[idx] + off;
                for (uint32_t w = 0u; w < 19u; ++w) {
                    if (((m >> w) & 1u) != 0u) {
                        kt.xor_acc(wires20_base + static_cast<std::size_t>(w) * stride, src_i, len);
                    }
                }
            }
            for (int g_idx = 12; g_idx >= 0; --g_idx) {
                const uint8_t  c = kGateC[g_idx];
                const uint32_t m = kGateM[g_idx];
                kt.gf8_mul(tmp_gate, wires20_base + static_cast<std::size_t>(4 + g_idx) * stride, c, len);
                for (uint32_t w = 0u; w < static_cast<uint32_t>(4 + g_idx); ++w) {
                    if (((m >> w) & 1u) != 0u) {
                        kt.xor_acc(wires20_base + static_cast<std::size_t>(w) * stride, tmp_gate, len);
                    }
                }
            }
            for (uint32_t r = 0u; r < 4u; ++r) {
                std::memcpy(out_g4[r] + off, wires20_base + static_cast<std::size_t>(r) * stride, len);
            }
            if (out_l2 != nullptr) {
                std::memcpy(out_l2[0] + off, wires20_base + 17u * stride, len);
                std::memcpy(out_l2[1] + off, wires20_base + 18u * stride, len);
            }
        }
        return;
    }

    /* Exact Profile 308 generator matrix c8[4][16] (kScales13 * GF(2^8) 0x11D orbit). */
    uint8_t ga[9][4], gb[9][4];
    build_part1_gf8_orbit(ga, gb);
    static constexpr uint8_t kScales13[4] = {221u, 152u, 1u, 1u};
    uint8_t mat[4 * 16];
    for (uint32_t row = 0u; row < 4u; ++row) {
        for (uint32_t i = 0u; i < 8u; ++i) {
            mat[row * 16u + i]      = gf8_mul_s(kScales13[row], ga[i + 1u][row]);
            mat[row * 16u + 8u + i] = gf8_mul_s(kScales13[row], gb[i + 1u][row]);
        }
    }
    const std::size_t strip_b =
        (kt.isa == LYNX_ISA_AVX512_GFNI || kt.isa == LYNX_ISA_AVX512 ||
         kt.isa == LYNX_ISA_AVX2_GFNI) ? 32768u : 4096u;
    for (std::size_t off = 0u; off < bytes; off += strip_b) {
        const std::size_t rem = bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;
        const uint8_t* in_s[16];
        for (uint32_t i = 0u; i < 16u; ++i) {
            in_s[i] = in16[i] + off;
        }
        if (out_l2 != nullptr) {
            kt.xor_multi_region(out_l2[0] + off, in_s, 8u, len, false);
            kt.xor_multi_region(out_l2[1] + off, in_s + 8u, 8u, len, false);
        }
        uint8_t* out_s[4] = {
            out_g4[0] + off, out_g4[1] + off, out_g4[2] + off, out_g4[3] + off
        };
        kt.gf8_matvec(mat, 4u, 16u, in_s, out_s, len, false);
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
            const uint8_t gamma = 0x02u;
            const uint8_t eta   = 0x98u; /* gamma^17, order 15 */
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
            const uint16_t gamma = 0x0104u;
            const uint16_t eta   = fits_q16 ? 0x0098u : 0x0002u;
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
            uint8_t cur0[3] = {0x23u, 0xE3u, 0x65u};
            uint8_t cur1[3] = {0xF7u, 0x80u, 0x1Eu};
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
        build_part1_gf8_orbit(ga, gb);
        static constexpr uint8_t kScales13[4] = {221u, 152u, 1u, 1u};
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
        build_part1_gf8_orbit(ga, gb);
        static constexpr uint8_t kScales28[4] = {1u, 1u, 220u, 220u};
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
            const uint32_t a_cls = gf8_pow_s(152u, 1u + g);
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

namespace {

LYNX_NOINLINE LynxResult encode_p309_shift4(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes) noexcept {
    const std::size_t pkt_bytes = shard_bytes / 4u;
    uint8_t c8_g0[4 * 8];
    uint8_t c8_g1[4 * 8];
    for (uint32_t j = 0u; j < 4u; ++j) {
        std::memcpy(&c8_g0[j * 8u], &plan->c8[j][0], 8u);
        std::memcpy(&c8_g1[j * 8u], &plan->c8[j][8], 8u);
    }
    const std::size_t strip_b = 8192u;
    for (std::size_t off = 0u; off < pkt_bytes; off += strip_b) {
        const std::size_t rem = pkt_bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;
        for (uint32_t y = 0u; y < 4u; ++y) {
            const uint8_t* in_a[8];
            for (uint32_t i = 0u; i < 8u; ++i) {
                in_a[i] = data_shards[i] + y * pkt_bytes + off;
            }
            kt.xor_multi_region(local_parities[0] + y * pkt_bytes + off, in_a, 8u, len, false);
            uint8_t* out_g[4] = {
                global_parities[0] + y * pkt_bytes + off,
                global_parities[1] + y * pkt_bytes + off,
                global_parities[2] + y * pkt_bytes + off,
                global_parities[3] + y * pkt_bytes + off
            };
            kt.gf8_matvec(c8_g0, 4u, 8u, in_a, out_g, len, false);
        }
        for (uint32_t u = 0u; u < 4u; ++u) {
            const uint8_t* in_b[8];
            for (uint32_t i = 0u; i < 8u; ++i) {
                in_b[i] = data_shards[8u + i] + u * pkt_bytes + off;
            }
            kt.xor_multi_region(local_parities[1] + u * pkt_bytes + off, in_b, 8u, len, false);
            uint8_t* out_g[4] = {
                global_parities[0] + (u ^ 0u) * pkt_bytes + off,
                global_parities[1] + (u ^ 1u) * pkt_bytes + off,
                global_parities[2] + (u ^ 2u) * pkt_bytes + off,
                global_parities[3] + (u ^ 3u) * pkt_bytes + off
            };
            kt.gf8_matvec(c8_g1, 4u, 8u, in_b, out_g, len, true);
        }
    }
    return LYNX_SUCCESS;
}

LYNX_NOINLINE LynxResult encode_arena_s64_moore(
    const KernelTable&    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    uint8_t*              ws) noexcept {
    /*
     * Exact 8-point GF(2^32) Moore-Butterfly encoder for 1009 S64:
     * 4 x (8 x 16) pure GF(2^8) matvecs + 0 GF(2^32) muls (1.53x faster on AVX512_GFNI,
     * 2.9x-3.7x faster across AVX512/AVX2_GFNI/AVX2/SSSE3/SCALAR!).
     * Uses local_parities[0..7]+off as q_tmp8 BEFORE writing local XORs (guaranteed disjoint!),
     * and only 2 * s_stride of ws (fits inside 2 * stride for ALL shard_bytes >= 4!).
     */
    const std::size_t strip_b = 4096u;
    const std::size_t s_str   = round_up_64((shard_bytes < strip_b) ? shard_bytes : strip_b);
    uint8_t* tmp2[2] = {ws, ws + s_str};
    for (std::size_t off = 0u; off < shard_bytes; off += strip_b) {
        const std::size_t rem = shard_bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;
        Moore64Term terms[64];
        const uint8_t* in_d[64];
        for (uint32_t d = 0u; d < 64u; ++d) {
            in_d[d]  = data_shards[d] + off;
            terms[d] = {in_d[d], static_cast<uint8_t>(d >> 3u), static_cast<uint8_t>(d & 7u)};
        }
        uint8_t* out_p8[8];
        uint8_t* q_tmp8[8];
        for (uint32_t j = 0u; j < 8u; ++j) {
            out_p8[j] = global_parities[j] + off;
            q_tmp8[j] = local_parities[j] + off;
        }
        moore64_eval_all8_strip(kt, false, false, terms, 64u, out_p8, q_tmp8, tmp2, len);
        for (uint32_t g = 0u; g < 8u; ++g) {
            kt.xor_multi_region(local_parities[g] + off, in_d + 8u * g, 8u, len, false);
        }
    }
    return LYNX_SUCCESS;
}

} // namespace

LynxResult encode_active(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept {
    (void)ws;
    (void)ws_bytes;

    if (plan->variant == LRC_VAR_P308_H4_ORBIT && kt.isa == LYNX_ISA_SCALAR) {
        /* Restore 13G/80X straight-line XOR circuit on SCALAR (~2.6x faster than scalar gf8_matvec!). */
        eval_13g_80x_plane(kt, data_shards, global_parities, local_parities, shard_bytes, ws);
        return LYNX_SUCCESS;
    }

    if (plan->variant == LRC_VAR_ARENA_SCALAR_64_8_8) {
        return encode_arena_s64_moore(kt, data_shards, local_parities, global_parities, shard_bytes, ws);
    }

    if (plan->variant == LRC_VAR_P309_H4_SHIFT4) {
        return encode_p309_shift4(plan, kt, data_shards, local_parities, global_parities, shard_bytes);
    }

    /*
     * Single-pass L1d/L2-fused encode for ALL scalar active profiles (300, 301, 305, 308, SCALAR_64_8_8):
     */
    const std::size_t strip_b = (plan->k <= 16u) ? 32768u : ((plan->k <= 32u) ? 16384u : ((plan->k <= 64u) ? 8192u : 4096u));
    const uint8_t* in_strip[kLrcMaxNodes];
    uint8_t* glob_strip[kLrcMaxGlobalR];

    if (plan->base_field_bits == 8u) {
        uint8_t mat[4 * 256];
        for (uint32_t row = 0u; row < plan->r; ++row) {
            std::memcpy(&mat[row * plan->k], plan->c8[row], plan->k);
        }
        bool contiguous_groups = (plan->r <= 4u);
        if (contiguous_groups) {
            uint32_t cur = 0u;
            for (uint32_t g = 0u; g < plan->l; ++g) {
                if (plan->group_starts[g] != cur) {
                    contiguous_groups = false;
                    break;
                }
                cur += plan->group_sizes[g];
            }
            if (cur != plan->k) {
                contiguous_groups = false;
            }
        }
        if (contiguous_groups && kt.isa == LYNX_ISA_AVX512_GFNI &&
            ((plan->r <= 2u && plan->k <= 32u) || (plan->k == 16u && plan->l == 2u && shard_bytes <= 16384u))) {
            kt.gf8_lrc_fused_encode(
                mat, plan->r, plan->l, plan->group_sizes,
                data_shards, local_parities, global_parities, shard_bytes, false);
            return LYNX_SUCCESS;
        }
        for (std::size_t off = 0u; off < shard_bytes; off += strip_b) {
            const std::size_t rem = shard_bytes - off;
            const std::size_t len = (rem < strip_b) ? rem : strip_b;
            for (uint32_t d = 0u; d < plan->k; ++d) {
                in_strip[d] = data_shards[d] + off;
            }
            for (uint32_t g = 0u; g < plan->l; ++g) {
                kt.xor_multi_region(local_parities[g] + off,
                                    in_strip + plan->group_starts[g],
                                    plan->group_sizes[g], len, false);
            }
            for (uint32_t row = 0u; row < plan->r; ++row) {
                glob_strip[row] = global_parities[row] + off;
            }
            kt.gf8_matvec(mat, plan->r, plan->k, in_strip, glob_strip, len, false);
        }
    } else if (plan->base_field_bits == 16u) {
        const bool is_gfni = (kt.isa == LYNX_ISA_AVX512_GFNI || kt.isa == LYNX_ISA_AVX2_GFNI);
        const std::size_t strip_b16 = is_gfni
            ? strip_b
            : ((plan->k <= 16u) ? 16384u : ((plan->k <= 32u) ? 8192u : 4096u));
        uint16_t mat[4 * 256];
        for (uint32_t row = 0u; row < plan->r; ++row) {
            std::memcpy(&mat[row * plan->k], plan->c16[row],
                        static_cast<std::size_t>(plan->k) * sizeof(uint16_t));
        }
        for (std::size_t off = 0u; off < shard_bytes; off += strip_b16) {
            const std::size_t rem = shard_bytes - off;
            const std::size_t len = (rem < strip_b16) ? rem : strip_b16;
            for (uint32_t d = 0u; d < plan->k; ++d) {
                in_strip[d] = data_shards[d] + off;
            }
            for (uint32_t g = 0u; g < plan->l; ++g) {
                kt.xor_multi_region(local_parities[g] + off,
                                    in_strip + plan->group_starts[g],
                                    plan->group_sizes[g], len, false);
            }
            for (uint32_t row = 0u; row < plan->r; ++row) {
                glob_strip[row] = global_parities[row] + off;
            }
            kt.gf16_mul_add_batch(mat, plan->r, plan->k, in_strip, glob_strip, len, false);
        }
    } else {
        uint32_t mat[8 * 64];
        for (uint32_t row = 0u; row < plan->r; ++row) {
            std::memcpy(&mat[row * plan->k], plan->c32[row],
                        static_cast<std::size_t>(plan->k) * sizeof(uint32_t));
        }
        for (std::size_t off = 0u; off < shard_bytes; off += strip_b) {
            const std::size_t rem = shard_bytes - off;
            const std::size_t len = (rem < strip_b) ? rem : strip_b;
            for (uint32_t d = 0u; d < plan->k; ++d) {
                in_strip[d] = data_shards[d] + off;
            }
            for (uint32_t g = 0u; g < plan->l; ++g) {
                kt.xor_multi_region(local_parities[g] + off,
                                    in_strip + plan->group_starts[g],
                                    plan->group_sizes[g], len, false);
            }
            for (uint32_t row = 0u; row < plan->r; ++row) {
                glob_strip[row] = global_parities[row] + off;
            }
            bulk_gf32_matvec_le80(kt, mat, plan->r, plan->k, in_strip, glob_strip, len, false);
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
        (void)ws_bytes;
        const LynxResult rc = encode_p309_shift4(
            plan, kt, all_shards, loc_out, glob_out, shard_bytes);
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

LynxResult verify_active_ec(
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
        const LynxResult rc = encode_p309_shift4(plan, kt, all_shards, loc_out, glob_out, shard_bytes);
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
    if (plan->base_field_bits == 8u) {
        if (plan->k <= 64u) {
            return verify_scalar_lrc_gf8_k64(plan, kt, all_shards, shard_bytes, ws);
        }
        return verify_scalar_lrc_gf8_wide(plan, kt, all_shards, shard_bytes, ws);
    }
    if (plan->base_field_bits == 16u) {
        if (plan->k <= 64u) {
            return verify_scalar_lrc_gf16_k64(plan, kt, all_shards, shard_bytes, ws);
        }
        return verify_scalar_lrc_gf16_wide(plan, kt, all_shards, shard_bytes, ws);
    }
    return LYNX_UNSUPPORTED;
}

LynxResult verify_p308_k64(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    uint8_t*              ws) noexcept {
    return verify_scalar_lrc_gf8_k64(plan, kt, all_shards, shard_bytes, ws);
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

    std::memset(out_rp, 0, sizeof(*out_rp));
    out_rp->erased_count = erased_count;
    for (uint32_t i = 0u; i < erased_count; ++i) {
        out_rp->erased_nodes[i] = erased_nodes[i];
    }

    /* Pure local XOR repair when glob_ecnt == 0 and every group has <= 1 erasure. */
    if (glob_ecnt == 0u && excess == 0u) {
        out_rp->is_fast_schedule = 1u;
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
                        out_rp->helper_mask[nd * plan->alpha + ps] = 1u;
                    }
                }
            }
            const uint32_t loc_nd = plan->k + g;
            if (is_erased[loc_nd] == 0u) {
                for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
                    out_rp->helper_mask[loc_nd * plan->alpha + ps] = 1u;
                }
            }
        }
        finalize_repair_plan_stats(plan, grp_ecnt, out_rp);
        return LYNX_SUCCESS;
    }

    /* Profile 309 exact 10.00S same-group pair repair (72/72 pairs, 3.00S remote, 19 helpers x 1 ext). */
    if (plan->variant == LRC_VAR_P309_H4_SHIFT4 && erased_count == 2u && glob_ecnt == 0u &&
        ((grp_ecnt[0] == 2u && grp_ecnt[1] == 0u) || (grp_ecnt[0] == 0u && grp_ecnt[1] == 2u))) {
        const uint32_t tg = (grp_ecnt[0] == 2u) ? 0u : 1u;
        const uint32_t og = 1u - tg;
        const uint32_t mt = (tg == 0u) ? 0u : 3u;
        const uint32_t mo = 3u ^ mt;
        out_rp->is_fast_schedule = 1u;

        /* All 7 surviving home nodes: all 4 packets */
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t nd = tg * 8u + i;
            if (is_erased[nd] == 0u) {
                for (uint32_t p = 0u; p < 4u; ++p) {
                    out_rp->helper_mask[nd * 4u + p] = 1u;
                }
            }
        }
        if (is_erased[16u + tg] == 0u) {
            for (uint32_t p = 0u; p < 4u; ++p) {
                out_rp->helper_mask[(16u + tg) * 4u + p] = 1u;
            }
        }
        /* Globals j=0..3: packet y_j = j & (3 ^ mt) -> 4 remote packets */
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t y_j = j & (3u ^ mt);
            out_rp->helper_mask[(18u + j) * 4u + y_j] = 1u;
        }
        /* Outside group data nodes 0..7: packet y_0 ^ (mo & 0) == 0 -> 8 remote packets */
        const uint32_t out_p = (0u & (3u ^ mt)) ^ (mo & 0u);
        for (uint32_t i = 0u; i < 8u; ++i) {
            out_rp->helper_mask[(og * 8u + i) * 4u + out_p] = 1u;
        }
        finalize_repair_plan_stats(plan, grp_ecnt, out_rp);
        return LYNX_SUCCESS;
    }

    /* General multi-loss plan: surviving data + surviving local parities of erased groups + minimal surviving globals. */
    for (uint32_t d = 0u; d < plan->k; ++d) {
        if (is_erased[d] == 0u) {
            for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
                out_rp->helper_mask[d * plan->alpha + ps] = 1u;
            }
        }
    }
    for (uint32_t g = 0u; g < plan->l; ++g) {
        if (grp_ecnt[g] > 0u && is_erased[plan->k + g] == 0u) {
            for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
                out_rp->helper_mask[(plan->k + g) * plan->alpha + ps] = 1u;
            }
        }
    }
    if (excess > 0u) {
        if (plan->variant == LRC_VAR_P301_CAUCHY) {
            for (uint32_t ri = 0u; ri < chosen_p301_cnt; ++ri) {
                const uint32_t nd = plan->k + plan->l + chosen_p301_rows[ri];
                for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
                    out_rp->helper_mask[nd * plan->alpha + ps] = 1u;
                }
            }
        } else if (plan->variant == LRC_VAR_ARENA_SCALAR_64_8_8) {
            /* Prefer high global parity rows 7..4 so m <= 4 hits half-cost Moore-Butterfly P[4..7]! */
            uint32_t added = 0u;
            for (uint32_t ri = plan->r; ri > 0u && added < excess; --ri) {
                const uint32_t j  = ri - 1u;
                const uint32_t nd = plan->k + plan->l + j;
                if (is_erased[nd] == 0u) {
                    for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
                        out_rp->helper_mask[nd * plan->alpha + ps] = 1u;
                    }
                    ++added;
                }
            }
        } else {
            uint32_t added = 0u;
            for (uint32_t j = 0u; j < plan->r && added < excess; ++j) {
                const uint32_t nd = plan->k + plan->l + j;
                if (is_erased[nd] == 0u) {
                    for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
                        out_rp->helper_mask[nd * plan->alpha + ps] = 1u;
                    }
                    ++added;
                }
            }
        }
    }
    finalize_repair_plan_stats(plan, grp_ecnt, out_rp);
    return LYNX_SUCCESS;
}

LynxResult plan_repair_active_mask(
    const LrcPlan*  plan,
    const uint32_t* erased_nodes,
    uint32_t        erased_count,
    uint8_t*        out_helper_mask,
    uint32_t        mask_cap,
    uint8_t*        out_glob_helper_mask) noexcept {
    const uint32_t total_slots = plan->n * plan->alpha;
    if (total_slots > mask_cap) {
        return LYNX_INTERNAL_ERROR;
    }
    uint8_t is_erased[kLrcMaxNodes];
    const LynxResult parse_rc = parse_erased_nodes(plan, erased_nodes, erased_count, is_erased);
    if (parse_rc != LYNX_SUCCESS) {
        return parse_rc;
    }

    uint32_t grp_ecnt[kLrcMaxGroups];
    std::memset(grp_ecnt, 0, static_cast<std::size_t>(plan->l) * sizeof(uint32_t));
    uint32_t glob_ecnt = 0u;
    uint32_t excess    = 0u;
    for (uint32_t g = 0u; g < plan->l; ++g) {
        const uint32_t start = plan->group_starts[g];
        const uint32_t sz    = plan->group_sizes[g];
        for (uint32_t i = 0u; i < sz; ++i) {
            if (is_erased[start + i] != 0u) ++grp_ecnt[g];
        }
        if (is_erased[plan->k + g] != 0u) ++grp_ecnt[g];
        if (grp_ecnt[g] > 1u) excess += (grp_ecnt[g] - 1u);
    }
    for (uint32_t j = 0u; j < plan->r; ++j) {
        if (is_erased[plan->k + plan->l + j] != 0u) ++glob_ecnt;
    }
    if (excess + glob_ecnt > plan->r) {
        return LYNX_UNCORRECTABLE;
    }

    uint32_t chosen_p301_rows[kLrcMaxGlobalR];
    uint32_t chosen_p301_cnt = 0u;
    if (plan->variant == LRC_VAR_P301_CAUCHY && excess > 0u) {
        uint32_t unk_nodes[kLrcMaxGlobalR];
        uint32_t unk_pivots[kLrcMaxGlobalR];
        uint32_t m_unk = 0u;
        for (uint32_t g = 0u; g < plan->l; ++g) {
            if (grp_ecnt[g] <= 1u) continue;
            uint32_t piv = UINT32_MAX;
            const uint32_t start = plan->group_starts[g];
            const uint32_t sz    = plan->group_sizes[g];
            for (uint32_t i = 0u; i < sz; ++i) {
                const uint32_t nd = start + i;
                if (is_erased[nd] != 0u) {
                    if (piv == UINT32_MAX) piv = nd;
                    else { unk_nodes[m_unk] = nd; unk_pivots[m_unk] = piv; ++m_unk; }
                }
            }
            const uint32_t loc_nd = plan->k + g;
            if (is_erased[loc_nd] != 0u) {
                if (piv == UINT32_MAX) piv = loc_nd;
                else { unk_nodes[m_unk] = loc_nd; unk_pivots[m_unk] = piv; ++m_unk; }
            }
        }
        uint32_t surv_rows[kLrcMaxGlobalR];
        uint32_t surv_cnt = 0u;
        for (uint32_t j = 0u; j < plan->r; ++j) {
            if (is_erased[plan->k + plan->l + j] == 0u) surv_rows[surv_cnt++] = j;
        }
        bool solvable = false;
        uint32_t comb[kLrcMaxGlobalR];
        for (uint32_t i = 0u; i < m_unk; ++i) comb[i] = i;
        for (;;) {
            uint8_t mat[64], inv[64];
            for (uint32_t ri = 0u; ri < m_unk; ++ri) {
                const uint32_t row = surv_rows[comb[ri]];
                for (uint32_t ci = 0u; ci < m_unk; ++ci) {
                    mat[ri * m_unk + ci] = static_cast<uint8_t>(
                        scalar_coeff_gf8(plan, row, unk_nodes[ci]) ^
                        scalar_coeff_gf8(plan, row, unk_pivots[ci]));
                }
            }
            if (mat_inv_gf8(mat, inv, m_unk)) {
                for (uint32_t ri = 0u; ri < m_unk; ++ri) chosen_p301_rows[ri] = surv_rows[comb[ri]];
                chosen_p301_cnt = m_unk;
                solvable = true;
                break;
            }
            int pos = static_cast<int>(m_unk) - 1;
            while (pos >= 0 && comb[pos] == surv_cnt - m_unk + static_cast<uint32_t>(pos)) --pos;
            if (pos < 0) break;
            ++comb[pos];
            for (uint32_t k_i = static_cast<uint32_t>(pos) + 1u; k_i < m_unk; ++k_i) comb[k_i] = comb[k_i - 1u] + 1u;
        }
        if (!solvable) return LYNX_UNCORRECTABLE;
    }

    std::memset(out_helper_mask, 0, total_slots);
    uint8_t gmask = 0u;

    if (glob_ecnt == 0u && excess == 0u) {
        for (uint32_t g = 0u; g < plan->l; ++g) {
            if (grp_ecnt[g] != 1u) continue;
            const uint32_t start = plan->group_starts[g];
            const uint32_t sz    = plan->group_sizes[g];
            for (uint32_t i = 0u; i < sz; ++i) {
                const uint32_t nd = start + i;
                if (is_erased[nd] == 0u) {
                    for (uint32_t ps = 0u; ps < plan->alpha; ++ps) out_helper_mask[nd * plan->alpha + ps] = 1u;
                }
            }
            const uint32_t loc_nd = plan->k + g;
            if (is_erased[loc_nd] == 0u) {
                for (uint32_t ps = 0u; ps < plan->alpha; ++ps) out_helper_mask[loc_nd * plan->alpha + ps] = 1u;
            }
        }
        if (out_glob_helper_mask != nullptr) *out_glob_helper_mask = 0u;
        return LYNX_SUCCESS;
    }

    if (plan->variant == LRC_VAR_P309_H4_SHIFT4 && erased_count == 2u && glob_ecnt == 0u &&
        ((grp_ecnt[0] == 2u && grp_ecnt[1] == 0u) || (grp_ecnt[0] == 0u && grp_ecnt[1] == 2u))) {
        const uint32_t tg = (grp_ecnt[0] == 2u) ? 0u : 1u;
        const uint32_t og = 1u - tg;
        const uint32_t mt = (tg == 0u) ? 0u : 3u;
        const uint32_t mo = 3u ^ mt;
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t nd = tg * 8u + i;
            if (is_erased[nd] == 0u) {
                for (uint32_t p = 0u; p < 4u; ++p) out_helper_mask[nd * 4u + p] = 1u;
            }
        }
        if (is_erased[16u + tg] == 0u) {
            for (uint32_t p = 0u; p < 4u; ++p) out_helper_mask[(16u + tg) * 4u + p] = 1u;
        }
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t y_j = j & (3u ^ mt);
            out_helper_mask[(18u + j) * 4u + y_j] = 1u;
            if (y_j == 0u) gmask = static_cast<uint8_t>(gmask | static_cast<uint8_t>(1u << j));
        }
        const uint32_t out_p = (0u & (3u ^ mt)) ^ (mo & 0u);
        for (uint32_t i = 0u; i < 8u; ++i) {
            out_helper_mask[(og * 8u + i) * 4u + out_p] = 1u;
        }
        if (out_glob_helper_mask != nullptr) *out_glob_helper_mask = gmask;
        return LYNX_SUCCESS;
    }

    for (uint32_t d = 0u; d < plan->k; ++d) {
        if (is_erased[d] == 0u) {
            for (uint32_t ps = 0u; ps < plan->alpha; ++ps) out_helper_mask[d * plan->alpha + ps] = 1u;
        }
    }
    for (uint32_t g = 0u; g < plan->l; ++g) {
        if (grp_ecnt[g] > 0u && is_erased[plan->k + g] == 0u) {
            for (uint32_t ps = 0u; ps < plan->alpha; ++ps) out_helper_mask[(plan->k + g) * plan->alpha + ps] = 1u;
        }
    }
    if (excess > 0u) {
        if (plan->variant == LRC_VAR_P301_CAUCHY) {
            for (uint32_t ri = 0u; ri < chosen_p301_cnt; ++ri) {
                const uint32_t j = chosen_p301_rows[ri];
                const uint32_t nd = plan->k + plan->l + j;
                for (uint32_t ps = 0u; ps < plan->alpha; ++ps) out_helper_mask[nd * plan->alpha + ps] = 1u;
                if (j < 8u) gmask = static_cast<uint8_t>(gmask | static_cast<uint8_t>(1u << j));
            }
        } else if (plan->variant == LRC_VAR_ARENA_SCALAR_64_8_8) {
            uint32_t added = 0u;
            for (uint32_t ri = plan->r; ri > 0u && added < excess; --ri) {
                const uint32_t j  = ri - 1u;
                const uint32_t nd = plan->k + plan->l + j;
                if (is_erased[nd] == 0u) {
                    for (uint32_t ps = 0u; ps < plan->alpha; ++ps) out_helper_mask[nd * plan->alpha + ps] = 1u;
                    if (j < 8u) gmask = static_cast<uint8_t>(gmask | static_cast<uint8_t>(1u << j));
                    ++added;
                }
            }
        } else {
            uint32_t added = 0u;
            for (uint32_t j = 0u; j < plan->r && added < excess; ++j) {
                const uint32_t nd = plan->k + plan->l + j;
                if (is_erased[nd] == 0u) {
                    for (uint32_t ps = 0u; ps < plan->alpha; ++ps) out_helper_mask[nd * plan->alpha + ps] = 1u;
                    if (j < 8u) gmask = static_cast<uint8_t>(gmask | static_cast<uint8_t>(1u << j));
                    ++added;
                }
            }
        }
    }
    if (out_glob_helper_mask != nullptr) *out_glob_helper_mask = gmask;
    return LYNX_SUCCESS;
}

LynxResult repair_active_subpackets_compact(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    uint8_t               glob_helper_mask,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept {
    (void)ws_bytes;
    if (plan->variant == LRC_VAR_P309_H4_SHIFT4) {
        return repair_p309_subpackets(
            plan, kt, erased_nodes, erased_count, helper_packets, out_recovered, shard_bytes, ws);
    }
    return decode_scalar_erased(
        plan, kt, erased_nodes, erased_count, glob_helper_mask,
        helper_packets, out_recovered, shard_bytes, ws);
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
    uint8_t gmask = 0u;
    const uint32_t total_slots = plan->n * plan->alpha;
    for (uint32_t j = 0u; j < plan->r && j < 8u; ++j) {
        const uint32_t gslot = (plan->k + plan->l + j) * plan->alpha;
        if (gslot < total_slots && rp.helper_mask[gslot] != 0u) {
            gmask = static_cast<uint8_t>(gmask | static_cast<uint8_t>(1u << j));
        }
    }
    return repair_active_subpackets_compact(
        plan, kt, rp.erased_nodes, rp.erased_count, gmask,
        helper_packets, out_recovered, shard_bytes, ws, ws_bytes);
}

} // namespace lrc
} // namespace lynx_internal
