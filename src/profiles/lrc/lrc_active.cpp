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
/* Locked certified 1-byte h=3 PMDS tables for Profile 305 (from frozen_lrc_vectors.json). */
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

/* Verify full physical (l + r) x n equations on a scalar LRC (alpha == 1).
 * Split into field- and width-specialized LYNX_NOINLINE leaves so mat8/mat16/mat32
 * and 256-pointer strip arrays never coexist on a single stack frame (DA2-P1-04). */
LYNX_NOINLINE LynxResult verify_scalar_lrc_gf8_k64(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    uint8_t*              ws) noexcept {
#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
    if (kt.isa == LYNX_ISA_AVX512_GFNI && plan->k <= 16u && plan->r >= 2u &&
        shard_bytes >= 4096u && shard_bytes % 256u == 0u) {
        return syndromes_avx512_gfni(*plan, all_shards, shard_bytes, nullptr)
                   ? LYNX_SUCCESS : LYNX_INTEGRITY_FAILURE;
    }
#endif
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
            for (uint32_t i = 0u; i < sz; ++i) {
                in_strip[i] = all_shards[start + i] + off;
            }
            kt.xor_multi_region(ws, in_strip, sz, len, false);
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
    constexpr uint32_t kColChunk = 32u;
    const uint8_t* chunk_in[kColChunk];

    for (std::size_t off = 0u; off < shard_bytes; off += strip_b) {
        const std::size_t rem = shard_bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;

        for (uint32_t g = 0u; g < plan->l; ++g) {
            const uint32_t start = plan->group_starts[g];
            const uint32_t sz    = plan->group_sizes[g];
            if (sz == 0u) {
                std::memset(ws, 0, len);
            } else {
                for (uint32_t pos = 0u; pos < sz; pos += kColChunk) {
                    const uint32_t cnt = (sz - pos < kColChunk) ? (sz - pos) : kColChunk;
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        chunk_in[i] = all_shards[start + pos + i] + off;
                    }
                    kt.xor_multi_region(ws, chunk_in, cnt, len, pos > 0u);
                }
            }
            if (std::memcmp(ws, all_shards[plan->k + g] + off, len) != 0) {
                return LYNX_INTEGRITY_FAILURE;
            }
        }
        for (uint32_t c0 = 0u; c0 < plan->k; c0 += kColChunk) {
            const uint32_t cnt = (plan->k - c0 < kColChunk) ? (plan->k - c0) : kColChunk;
            for (uint32_t i = 0u; i < cnt; ++i) {
                chunk_in[i] = all_shards[c0 + i] + off;
            }
            for (uint32_t row = 0u; row < plan->r; ++row) {
                kt.gf8_matvec(&plan->c8[row][c0], 1u, cnt, chunk_in, &g_outs[row], len, c0 > 0u);
            }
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
#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
    if (kt.isa == LYNX_ISA_AVX512_GFNI && plan->k <= 12u && plan->r >= 2u &&
        shard_bytes >= 8192u && shard_bytes % 256u == 0u) {
        return syndromes_avx512_gfni(*plan, all_shards, shard_bytes, nullptr)
                   ? LYNX_SUCCESS : LYNX_INTEGRITY_FAILURE;
    }
#endif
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
            for (uint32_t i = 0u; i < sz; ++i) {
                in_strip[i] = all_shards[start + i] + off;
            }
            kt.xor_multi_region(ws, in_strip, sz, len, false);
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
    constexpr uint32_t kColChunk = 32u;
    const uint8_t* chunk_in[kColChunk];

    for (std::size_t off = 0u; off < shard_bytes; off += strip_b) {
        const std::size_t rem = shard_bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;

        for (uint32_t g = 0u; g < plan->l; ++g) {
            const uint32_t start = plan->group_starts[g];
            const uint32_t sz    = plan->group_sizes[g];
            if (sz == 0u) {
                std::memset(ws, 0, len);
            } else {
                for (uint32_t pos = 0u; pos < sz; pos += kColChunk) {
                    const uint32_t cnt = (sz - pos < kColChunk) ? (sz - pos) : kColChunk;
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        chunk_in[i] = all_shards[start + pos + i] + off;
                    }
                    kt.xor_multi_region(ws, chunk_in, cnt, len, pos > 0u);
                }
            }
            if (std::memcmp(ws, all_shards[plan->k + g] + off, len) != 0) {
                return LYNX_INTEGRITY_FAILURE;
            }
        }
        for (uint32_t c0 = 0u; c0 < plan->k; c0 += kColChunk) {
            uint16_t batch_mat[4u * kColChunk];
            const uint32_t cnt = (plan->k - c0 < kColChunk) ? (plan->k - c0) : kColChunk;
            for (uint32_t i = 0u; i < cnt; ++i) {
                chunk_in[i] = all_shards[c0 + i] + off;
            }
            for (uint32_t row = 0u; row < plan->r; row += 4u) {
                const uint32_t rb = (plan->r - row < 4u) ? (plan->r - row) : 4u;
                for (uint32_t j = 0u; j < rb; ++j) {
                    std::memcpy(&batch_mat[j * cnt], &plan->c16[row + j][c0],
                                static_cast<std::size_t>(cnt) * sizeof(uint16_t));
                }
                kt.gf16_matvec(batch_mat, rb, cnt, chunk_in, &g_outs[row], len, c0 > 0u);
            }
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
    return LYNX_UNSUPPORTED;
}

/* General multi-loss scalar LRC decoder (alpha == 1; handles GF8, GF16, GF32). */
template <uint32_t MaxNodes, uint32_t MaxGroups>
struct ScalarDecodeCtxT {
    const LrcPlan*        plan;
    const uint8_t* const* helper_packets;
    uint8_t* const*       out_recovered;
    std::size_t           shard_bytes;
    uint8_t*              ws;
    std::size_t           ws_avail;
    uint32_t              glob_ecnt;
    uint32_t              excess_total;
    uint32_t              surv_row_cnt;
    uint32_t              multi_grp_cnt;
    uint32_t              m;
    uint16_t              erased_to_out[MaxNodes];
    uint16_t              grp_piv[MaxGroups];
    uint16_t              multi_grp_unk[kLrcMaxGlobalR][kLrcMaxGlobalR];
    uint16_t              glob_erased[kLrcMaxGlobalR];
    uint16_t              surv_rows[kLrcMaxGlobalR];
    uint16_t              multi_grps[kLrcMaxGlobalR];
    uint16_t              unk_nodes[kLrcMaxGlobalR];
    uint16_t              unk_pivots[kLrcMaxGlobalR];
    uint16_t              chosen_rows[kLrcMaxGlobalR];
    uint8_t               is_erased[MaxNodes];
    uint8_t               grp_ecnt[MaxGroups];
    union {
        uint8_t           u8[64];
        uint16_t          u16[64];
    } inv;
};

template <uint32_t MaxNodes, uint32_t MaxGroups>
struct alignas(64) ScalarDecodeScratchT {
    static constexpr uint32_t kMaxNodes  = MaxNodes;
    static constexpr uint32_t kMaxGroups = MaxGroups;
    static constexpr uint32_t kRowCap    = MaxNodes + kLrcMaxGlobalR;

    ScalarDecodeCtxT<MaxNodes, MaxGroups> ctx;
    const uint8_t*                        ptrs[kRowCap];
    const uint8_t*                        data_ptrs[MaxNodes];
    uint16_t                              active_src[kRowCap];
    union {
        uint8_t                           m8[4u * kRowCap];
        uint16_t                          m16[4u * kRowCap];
    } mat;
};

using ScalarDecodeCtx       = ScalarDecodeCtxT<kLrcMaxNodes, kLrcMaxGroups>;
using ScalarDecodeScratch   = ScalarDecodeScratchT<kLrcMaxNodes, kLrcMaxGroups>;
using ScalarDecodeScratch64 = ScalarDecodeScratchT<64u, 16u>;

static_assert((sizeof(ScalarDecodeScratch) % 64u) == 0u, "ScalarDecodeScratch must be 64B-aligned");
static_assert(sizeof(ScalarDecodeScratch) <= 12288u, "ScalarDecodeScratch must fit kDecodeMetaScratchBytes");
static_assert(sizeof(ScalarDecodeScratch64) <= 2688u, "ScalarDecodeScratch64 must stay compact on L1D stack");

template <typename CtxT>
inline const uint8_t* scalar_ctx_node_ptr(const CtxT& ctx, uint32_t nd) noexcept {
    const uint16_t out_idx = ctx.erased_to_out[nd];
    return (out_idx != UINT16_MAX) ? ctx.out_recovered[out_idx] : ctx.helper_packets[nd];
}

template <typename CtxT>
LYNX_NOINLINE bool scalar_solve_reduced_matrix(CtxT& ctx) noexcept {
    const LrcPlan* const plan = ctx.plan;
    if (ctx.surv_row_cnt < ctx.excess_total) {
        return false;
    }
    uint32_t m = 0u;
    for (uint32_t mg = 0u; mg < ctx.multi_grp_cnt; ++mg) {
        const uint32_t g    = ctx.multi_grps[mg];
        const uint16_t piv  = ctx.grp_piv[g];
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
            return false;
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

template <typename ScratchT>
LYNX_NOINLINE void scalar_stage13_fused_gf8_16(
    ScratchT&          sc,
    const KernelTable& kt) noexcept {
    auto& ctx = sc.ctx;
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
    if (plan->base_field_bits == 8u) {
        sc.mat.m8[0] = 0u;
        for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) {
            std::memcpy(&sc.mat.m8[ge * plan->k], plan->c8[ctx.glob_erased[ge]], plan->k);
        }
    } else {
        sc.mat.m16[0] = 0u;
        for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) {
            std::memcpy(&sc.mat.m16[ge * plan->k], plan->c16[ctx.glob_erased[ge]],
                        static_cast<std::size_t>(plan->k) * sizeof(uint16_t));
        }
    }
    const bool is_gfni = (kt.isa == LYNX_ISA_AVX512_GFNI || kt.isa == LYNX_ISA_AVX2_GFNI);
    const std::size_t strip_b = (plan->base_field_bits == 16u)
        ? (is_gfni ? ((plan->k <= 16u) ? 32768u : 16384u) : ((plan->k <= 16u) ? 16384u : 8192u))
        : ((plan->k <= 16u) ? 32768u : ((plan->k <= 32u) ? 16384u : 8192u));
    const uint8_t** const ptrs = sc.ptrs;
    uint8_t*              go_s[kLrcMaxGlobalR];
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
            kt.gf8_matvec(sc.mat.m8, ctx.glob_ecnt, plan->k, ptrs, go_s, len, false);
        } else {
            kt.gf16_matvec(sc.mat.m16, ctx.glob_ecnt, plan->k, ptrs, go_s, len, false);
        }
    }
}

template <typename ScratchT>
LYNX_NOINLINE void scalar_stage1_singleton_xor(
    ScratchT&          sc,
    const KernelTable& kt) noexcept {
    auto& ctx = sc.ctx;
    const LrcPlan* const plan = ctx.plan;
    const uint8_t** const srcs = sc.ptrs;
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

constexpr uint16_t kScalarLocSumTag = 0x8000u;

template <typename ScratchT>
LYNX_NOINLINE void scalar_stage2_prefolded_gf8(
    ScratchT&          sc,
    const KernelTable& kt) noexcept {
    static constexpr uint32_t kRowCap = ScratchT::kRowCap;
    const auto& ctx = sc.ctx;
    const LrcPlan* const plan = ctx.plan;
    const uint32_t m = ctx.m;
    uint16_t* const active_src = sc.active_src;
    sc.mat.m8[0] = 0u;
    uint8_t* const  fused8     = sc.mat.m8;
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
                fused8[u * kRowCap + n_src] = col_v[u];
            }
            ++n_src;
        }
    }
    for (uint32_t ri = 0u; ri < m; ++ri) {
        const uint32_t gnd = plan->k + plan->l + ctx.chosen_rows[ri];
        active_src[n_src] = static_cast<uint16_t>(gnd);
        for (uint32_t u = 0u; u < m; ++u) {
            fused8[u * kRowCap + n_src] = ctx.inv.u8[u * m + ri];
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
                fused8[u * kRowCap + n_src] = col_v[u];
            }
            ++n_src;
        }
    }
    for (uint32_t u = 1u; u < m; ++u) {
        std::memmove(&fused8[u * n_src], &fused8[u * kRowCap], n_src);
    }

    uint8_t* unk_base[kLrcMaxGlobalR];
    for (uint32_t u = 0u; u < m; ++u) {
        unk_base[u] = ctx.out_recovered[ctx.erased_to_out[ctx.unk_nodes[u]]];
    }
    uint8_t* piv_base[kLrcMaxGlobalR];
    for (uint32_t mg = 0u; mg < ctx.multi_grp_cnt; ++mg) {
        piv_base[mg] = ctx.out_recovered[ctx.erased_to_out[ctx.grp_piv[ctx.multi_grps[mg]]]];
    }

    uint8_t* g_outs[kLrcMaxGlobalR];
    uint8_t* const gmat8 = &sc.mat.m8[m * kRowCap];
    for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) {
        const uint32_t nd = plan->k + plan->l + ctx.glob_erased[ge];
        g_outs[ge] = ctx.out_recovered[ctx.erased_to_out[nd]];
        std::memcpy(&gmat8[ge * plan->k], plan->c8[ctx.glob_erased[ge]], plan->k);
    }

    const std::size_t strip_b = (plan->k <= 16u) ? 4096u : ((plan->k <= 32u) ? 2048u : 4096u);
    const std::size_t strip_stride = round_up_64((ctx.shard_bytes < strip_b) ? ctx.shard_bytes : strip_b);
    const uint8_t** const ptrs = sc.ptrs;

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
        if (ctx.glob_ecnt > 0u) {
            uint8_t* g_strip[kLrcMaxGlobalR];
            for (uint32_t d = 0u; d < plan->k; ++d) {
                ptrs[d] = scalar_ctx_node_ptr(ctx, d) + off;
            }
            for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) {
                g_strip[ge] = g_outs[ge] + off;
            }
            kt.gf8_matvec(gmat8, ctx.glob_ecnt, plan->k, ptrs, g_strip, len, false);
        }
    }
}

/* Unified Stage-2 GF(2^16) strip selector (invariant: excess_total > 0 => multi_grp_cnt >= 1). */
static inline bool use_single_gf16_stream(
    uint32_t    isa,
    uint32_t    m,
    uint32_t    glob_ecnt,
    std::size_t shard_bytes) noexcept {
    return (m == 1u && glob_ecnt == 0u &&
            (isa != LYNX_ISA_AVX512_GFNI || shard_bytes <= 8192u));
}

static inline std::size_t select_stage2_gf16_strip_bytes(
    const LrcPlan* plan,
    uint32_t       isa,
    uint32_t       m,
    uint32_t       glob_ecnt,
    uint32_t       multi_grp_cnt,
    std::size_t    shard_bytes,
    std::size_t    ws_avail) noexcept {
    if (use_single_gf16_stream(isa, m, glob_ecnt, shard_bytes)) {
        return 1048576u;
    }
    if (isa == LYNX_ISA_AVX512_GFNI) {
        return 16384u;
    }
    if (isa == LYNX_ISA_AVX2_GFNI) {
        const bool wide32k =
            (plan->k <= 16u) ||
            (static_cast<std::size_t>(multi_grp_cnt) * 32768u + 20480u <= ws_avail);
        return wide32k ? 32768u : 16384u;
    }
    return (plan->k <= 16u) ? 16384u : 8192u;
}

template <typename ScratchT>
LYNX_NOINLINE void scalar_stage2_prefolded_gf16(
    ScratchT&          sc,
    const KernelTable& kt) noexcept {
    static constexpr uint32_t kRowCap = ScratchT::kRowCap;
    const auto& ctx = sc.ctx;
    const LrcPlan* const plan = ctx.plan;
    const uint32_t m = ctx.m;
    uint16_t* const active_src = sc.active_src;
    sc.mat.m16[0] = 0u;
    uint16_t* const fused16    = sc.mat.m16;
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
                fused16[u * kRowCap + n_src] = col_v[u];
            }
            ++n_src;
        }
    }
    for (uint32_t ri = 0u; ri < m; ++ri) {
        const uint32_t gnd = plan->k + plan->l + ctx.chosen_rows[ri];
        active_src[n_src] = static_cast<uint16_t>(gnd);
        for (uint32_t u = 0u; u < m; ++u) {
            fused16[u * kRowCap + n_src] = ctx.inv.u16[u * m + ri];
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
                fused16[u * kRowCap + n_src] = col_v[u];
            }
            ++n_src;
        }
    }
    for (uint32_t u = 1u; u < m; ++u) {
        std::memmove(&fused16[u * n_src], &fused16[u * kRowCap], static_cast<std::size_t>(n_src) * sizeof(uint16_t));
    }

    uint8_t* unk_base[kLrcMaxGlobalR];
    for (uint32_t u = 0u; u < m; ++u) {
        unk_base[u] = ctx.out_recovered[ctx.erased_to_out[ctx.unk_nodes[u]]];
    }
    uint8_t* piv_base[kLrcMaxGlobalR];
    for (uint32_t mg = 0u; mg < ctx.multi_grp_cnt; ++mg) {
        piv_base[mg] = ctx.out_recovered[ctx.erased_to_out[ctx.grp_piv[ctx.multi_grps[mg]]]];
    }

    uint8_t* g_outs[kLrcMaxGlobalR];
    uint16_t* const gmat16 = &sc.mat.m16[m * kRowCap];
    for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) {
        const uint32_t nd = plan->k + plan->l + ctx.glob_erased[ge];
        g_outs[ge] = ctx.out_recovered[ctx.erased_to_out[nd]];
        std::memcpy(&gmat16[ge * plan->k], plan->c16[ctx.glob_erased[ge]],
                    static_cast<std::size_t>(plan->k) * sizeof(uint16_t));
    }

    const bool single_gf16_stream = use_single_gf16_stream(kt.isa, m, ctx.glob_ecnt, ctx.shard_bytes);
    const std::size_t strip_b = select_stage2_gf16_strip_bytes(
        plan, kt.isa, m, ctx.glob_ecnt, ctx.multi_grp_cnt, ctx.shard_bytes, ctx.ws_avail);
    const std::size_t strip_stride = round_up_64((ctx.shard_bytes < strip_b) ? ctx.shard_bytes : strip_b);
    const uint8_t** const ptrs = sc.ptrs;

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
            uint8_t* const dst = out_strip[0];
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
            const std::size_t used_ws = static_cast<std::size_t>(ctx.multi_grp_cnt) * strip_stride;
            const std::size_t rem_ws  = (ctx.ws != nullptr && used_ws < ctx.ws_avail) ? (ctx.ws_avail - used_ws) : 0u;
            if (m != 1u || !gf16_row1_ws_fast(kt.isa, fused16, n_src, ptrs, out_strip[0], len, ctx.ws + used_ws, rem_ws)) {
                kt.gf16_mul_add_batch(fused16, m, n_src, ptrs, out_strip, len, false);
            }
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
        if (ctx.glob_ecnt > 0u) {
            uint8_t* g_strip[kLrcMaxGlobalR];
            for (uint32_t d = 0u; d < plan->k; ++d) {
                ptrs[d] = scalar_ctx_node_ptr(ctx, d) + off;
            }
            for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) {
                g_strip[ge] = g_outs[ge] + off;
            }
            kt.gf16_mul_add_batch(gmat16, ctx.glob_ecnt, plan->k, ptrs, g_strip, len, false);
        }
    }
}

template <typename ScratchT>
LYNX_NOINLINE void scalar_stage3_reencode_globals_gf8_16(
    ScratchT&          sc,
    const KernelTable& kt) noexcept {
    const auto& ctx = sc.ctx;
    const LrcPlan* const plan = ctx.plan;
    const uint8_t** const data_ptrs = sc.data_ptrs;
    const uint8_t** const in_s      = sc.ptrs;
    for (uint32_t d = 0u; d < plan->k; ++d) {
        data_ptrs[d] = scalar_ctx_node_ptr(ctx, d);
    }
    uint8_t* g_outs[kLrcMaxGlobalR];
    for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) {
        const uint32_t nd = plan->k + plan->l + ctx.glob_erased[ge];
        g_outs[ge] = ctx.out_recovered[ctx.erased_to_out[nd]];
    }
    if (plan->base_field_bits == 8u) {
        sc.mat.m8[0] = 0u;
        for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) {
            std::memcpy(&sc.mat.m8[ge * plan->k], plan->c8[ctx.glob_erased[ge]], plan->k);
        }
        const bool is_wide_strip = (kt.isa == LYNX_ISA_AVX512_GFNI || kt.isa == LYNX_ISA_AVX512 ||
                                    kt.isa == LYNX_ISA_AVX2_GFNI);
        const std::size_t strip_b = is_wide_strip ? 32768u : 4096u;
        if (ctx.shard_bytes <= strip_b) {
            kt.gf8_matvec(sc.mat.m8, ctx.glob_ecnt, plan->k, data_ptrs, g_outs, ctx.shard_bytes, false);
            return;
        }
        uint8_t* out_s[kLrcMaxGlobalR];
        for (std::size_t off = 0u; off < ctx.shard_bytes; off += strip_b) {
            const std::size_t len = (ctx.shard_bytes - off < strip_b) ? (ctx.shard_bytes - off) : strip_b;
            for (uint32_t d = 0u; d < plan->k; ++d) in_s[d] = data_ptrs[d] + off;
            for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) out_s[ge] = g_outs[ge] + off;
            kt.gf8_matvec(sc.mat.m8, ctx.glob_ecnt, plan->k, in_s, out_s, len, false);
        }
    } else {
        if (ctx.glob_ecnt == 1u) {
            const uint16_t* const row16 = plan->c16[ctx.glob_erased[0]];
            if (gf16_row1_ws_fast(kt.isa, row16, plan->k, data_ptrs, g_outs[0], ctx.shard_bytes, ctx.ws, ctx.ws_avail)) {
                return;
            }
            const bool is_gfni = (kt.isa == LYNX_ISA_AVX512_GFNI || kt.isa == LYNX_ISA_AVX2_GFNI);
            const std::size_t strip_b = is_gfni
                ? ((plan->k <= 16u) ? 32768u : 65536u)
                : ((plan->k <= 16u) ? 16384u : 8192u);
            if (ctx.shard_bytes <= strip_b) {
                kt.gf16_mul_add_batch(row16, 1u, plan->k, data_ptrs, g_outs, ctx.shard_bytes, false);
                return;
            }
            for (std::size_t off = 0u; off < ctx.shard_bytes; off += strip_b) {
                const std::size_t len = (ctx.shard_bytes - off < strip_b) ? (ctx.shard_bytes - off) : strip_b;
                for (uint32_t d = 0u; d < plan->k; ++d) in_s[d] = data_ptrs[d] + off;
                { uint8_t* out_s = g_outs[0] + off; kt.gf16_mul_add_batch(row16, 1u, plan->k, in_s, &out_s, len, false); }
            }
            return;
        }
        sc.mat.m16[0] = 0u;
        for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) {
            std::memcpy(&sc.mat.m16[ge * plan->k], plan->c16[ctx.glob_erased[ge]],
                        static_cast<std::size_t>(plan->k) * sizeof(uint16_t));
        }
        if (ctx.shard_bytes <= 4096u) {
            kt.gf16_matvec(sc.mat.m16, ctx.glob_ecnt, plan->k, data_ptrs, g_outs, ctx.shard_bytes, false);
        } else {
            const bool is_gfni = (kt.isa == LYNX_ISA_AVX512_GFNI || kt.isa == LYNX_ISA_AVX2_GFNI);
            const std::size_t strip_b = is_gfni
                ? ((plan->k <= 16u) ? 32768u : 65536u)
                : ((plan->k <= 16u) ? 16384u : 8192u);
            uint8_t* out_s[kLrcMaxGlobalR];
            for (std::size_t off = 0u; off < ctx.shard_bytes; off += strip_b) {
                const std::size_t len = (ctx.shard_bytes - off < strip_b) ? (ctx.shard_bytes - off) : strip_b;
                for (uint32_t d = 0u; d < plan->k; ++d) in_s[d] = data_ptrs[d] + off;
                for (uint32_t ge = 0u; ge < ctx.glob_ecnt; ++ge) out_s[ge] = g_outs[ge] + off;
                kt.gf16_mul_add_batch(sc.mat.m16, ctx.glob_ecnt, plan->k, in_s, out_s, len, false);
            }
        }
    }
}

template <typename ScratchT>
inline LynxResult decode_scalar_erased_core(
    ScratchT&             sc,
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    uint8_t               glob_helper_mask,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    uint8_t*              stage2_ws,
    std::size_t           stage2_ws_avail) noexcept {
    auto& ctx = sc.ctx;
    ctx.plan           = plan;
    ctx.helper_packets = helper_packets;
    ctx.out_recovered  = out_recovered;
    ctx.shard_bytes    = shard_bytes;
    ctx.ws             = stage2_ws;
    ctx.ws_avail       = stage2_ws_avail;
    ctx.glob_ecnt      = 0u;
    ctx.excess_total   = 0u;
    ctx.surv_row_cnt   = 0u;
    ctx.multi_grp_cnt  = 0u;
    ctx.m              = 0u;
    if (plan->base_field_bits == 8u) {
        ctx.inv.u8[0] = 0u;
    } else {
        ctx.inv.u16[0] = 0u;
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

    if (plan->base_field_bits == 32u) {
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
        const std::size_t s2_strip_b = (plan->base_field_bits == 8u)
            ? ((plan->k <= 16u) ? 4096u : ((plan->k <= 32u) ? 2048u : 4096u))
            : select_stage2_gf16_strip_bytes(
                  plan, kt.isa, ctx.m, ctx.glob_ecnt, ctx.multi_grp_cnt, shard_bytes, stage2_ws_avail);
        const std::size_t s2_stride = round_up_64((shard_bytes < s2_strip_b) ? shard_bytes : s2_strip_b);
        if (s2_stride == 0u || stage2_ws_avail / static_cast<std::size_t>(ctx.multi_grp_cnt) < s2_stride) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
    }

    bool has_singleton_data = false;
    for (uint32_t g = 0u; g < plan->l; ++g) {
        if (ctx.grp_ecnt[g] == 1u && ctx.grp_piv[g] < plan->k) {
            has_singleton_data = true;
            break;
        }
    }
    if (has_singleton_data && ctx.excess_total == 0u && ctx.glob_ecnt > 0u) {
        scalar_stage13_fused_gf8_16(sc, kt);
        return LYNX_SUCCESS;
    }

    scalar_stage1_singleton_xor(sc, kt);

    if (ctx.excess_total > 0u) {
        if (plan->base_field_bits == 8u) {
            scalar_stage2_prefolded_gf8(sc, kt);
        } else {
            scalar_stage2_prefolded_gf16(sc, kt);
        }
    } else if (ctx.glob_ecnt > 0u) {
        scalar_stage3_reencode_globals_gf8_16(sc, kt);
    }
    return LYNX_SUCCESS;
}

/* Zero-workspace single-local-erasure leaf for n <= 64 (keeps srcs[64] off the global GF16 row1 call chain). */
LYNX_NOINLINE LynxResult decode_scalar_erased_single64_local(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    uint32_t              e,
    const uint8_t* const* helper_packets,
    uint8_t*              out0,
    std::size_t           shard_bytes) noexcept {
    uint32_t g = 0u;
    if (e >= plan->k) {
        g = e - plan->k;
    } else {
        for (uint32_t gi = 0u; gi < plan->l; ++gi) {
            const uint32_t st = plan->group_starts[gi];
            if (e >= st && e < st + plan->group_sizes[gi]) {
                g = gi;
                break;
            }
        }
    }
    const uint32_t start  = plan->group_starts[g];
    const uint32_t sz     = plan->group_sizes[g];
    const uint32_t loc_nd = plan->k + g;
    const uint8_t* srcs[64];
    std::size_t scnt = 0u;
    for (uint32_t i = 0u; i < sz; ++i) {
        const uint32_t nd = start + i;
        if (nd != e) {
            const uint8_t* const p = helper_packets[nd];
            if (p == nullptr) return LYNX_NEED_MORE_DATA;
            srcs[scnt++] = p;
        }
    }
    if (loc_nd != e) {
        const uint8_t* const p = helper_packets[loc_nd];
        if (p == nullptr) return LYNX_NEED_MORE_DATA;
        srcs[scnt++] = p;
    }
    if (scnt == 0u) {
        std::memset(out0, 0, shard_bytes);
    } else {
        kt.xor_multi_region(out0, srcs, scnt, shard_bytes, false);
    }
    return LYNX_SUCCESS;
}

/* Zero-workspace, zero-classification single-erasure fastpath for n <= 64. */
LYNX_NOINLINE LynxResult decode_scalar_erased_single64(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    uint32_t              e,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    uint8_t*              aligned_ws,
    std::size_t           avail) noexcept {
    if (e >= plan->n || out_recovered[0] == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (e < plan->k + plan->l) {
        return decode_scalar_erased_single64_local(
            plan, kt, e, helper_packets, out_recovered[0], shard_bytes);
    }

    const uint32_t row = e - (plan->k + plan->l);
    for (uint32_t d = 0u; d < plan->k; ++d) {
        if (helper_packets[d] == nullptr) {
            return LYNX_NEED_MORE_DATA;
        }
    }
    if (plan->base_field_bits == 8u) {
        const bool is_wide_strip = (kt.isa == LYNX_ISA_AVX512_GFNI || kt.isa == LYNX_ISA_AVX512 ||
                                    kt.isa == LYNX_ISA_AVX2_GFNI);
        const std::size_t strip_b = is_wide_strip ? 32768u : 4096u;
        if (shard_bytes <= strip_b) {
            kt.gf8_matvec(plan->c8[row], 1u, plan->k, helper_packets, out_recovered, shard_bytes, false);
            return LYNX_SUCCESS;
        }
        const uint8_t* in_s[64];
        for (std::size_t off = 0u; off < shard_bytes; off += strip_b) {
            const std::size_t len = (shard_bytes - off < strip_b) ? (shard_bytes - off) : strip_b;
            for (uint32_t d = 0u; d < plan->k; ++d) {
                in_s[d] = helper_packets[d] + off;
            }
            uint8_t* out_s = out_recovered[0] + off;
            kt.gf8_matvec(plan->c8[row], 1u, plan->k, in_s, &out_s, len, false);
        }
        return LYNX_SUCCESS;
    }

    const uint16_t* const row16 = plan->c16[row];
    if (!gf16_row1_ws_fast(
            kt.isa, row16, plan->k, helper_packets, out_recovered[0],
            shard_bytes, aligned_ws, avail)) {
        kt.gf16_mul_add_batch(row16, 1u, plan->k, helper_packets, out_recovered, shard_bytes, false);
    }
    return LYNX_SUCCESS;
}

/* Zero-workspace distinct-group local XOR fastpath for 2..l erasures (n <= 64, <= 1.2 KiB leaf stack). */
LYNX_NOINLINE bool decode_scalar_erased_local_multi64(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    LynxResult*           out_rc) noexcept {
    if (erased_count < 2u || erased_count > plan->l) {
        return false;
    }
    auto find_g = [&](uint32_t e) noexcept -> uint32_t {
        if (e >= plan->k) return e - plan->k;
        for (uint32_t gi = 0u; gi < plan->l; ++gi) {
            const uint32_t st = plan->group_starts[gi];
            if (e >= st && e < st + plan->group_sizes[gi]) return gi;
        }
        return UINT32_MAX;
    };
    if (erased_count == 2u) {
        const uint32_t e0 = erased_nodes[0];
        const uint32_t e1 = erased_nodes[1];
        if (e0 == e1 || e0 >= plan->k + plan->l || e1 >= plan->k + plan->l ||
            out_recovered[0] == nullptr || out_recovered[1] == nullptr) {
            return false;
        }
        const uint32_t g0 = find_g(e0);
        const uint32_t g1 = find_g(e1);
        if (g0 >= plan->l || g1 >= plan->l || g0 == g1) {
            return false;
        }
        const uint8_t* srcs[128];
        std::size_t c0 = 0u, c1 = 0u;
        const uint32_t st0 = plan->group_starts[g0], sz0 = plan->group_sizes[g0];
        for (uint32_t i = 0u; i < sz0; ++i) {
            if (st0 + i != e0) {
                const uint8_t* p = helper_packets[st0 + i];
                if (p == nullptr) { *out_rc = LYNX_NEED_MORE_DATA; return true; }
                srcs[c0++] = p;
            }
        }
        if (plan->k + g0 != e0) {
            const uint8_t* p = helper_packets[plan->k + g0];
            if (p == nullptr) { *out_rc = LYNX_NEED_MORE_DATA; return true; }
            srcs[c0++] = p;
        }
        const uint32_t st1 = plan->group_starts[g1], sz1 = plan->group_sizes[g1];
        for (uint32_t i = 0u; i < sz1; ++i) {
            if (st1 + i != e1) {
                const uint8_t* p = helper_packets[st1 + i];
                if (p == nullptr) { *out_rc = LYNX_NEED_MORE_DATA; return true; }
                srcs[64u + c1++] = p;
            }
        }
        if (plan->k + g1 != e1) {
            const uint8_t* p = helper_packets[plan->k + g1];
            if (p == nullptr) { *out_rc = LYNX_NEED_MORE_DATA; return true; }
            srcs[64u + c1++] = p;
        }
        if (c0 == 0u) std::memset(out_recovered[0], 0, shard_bytes);
        else kt.xor_multi_region(out_recovered[0], srcs, c0, shard_bytes, false);
        if (c1 == 0u) std::memset(out_recovered[1], 0, shard_bytes);
        else kt.xor_multi_region(out_recovered[1], srcs + 64u, c1, shard_bytes, false);
        *out_rc = LYNX_SUCCESS;
        return true;
    }
    uint8_t  grps[16];
    uint32_t seen_g = 0u;
    for (uint32_t ei = 0u; ei < erased_count; ++ei) {
        const uint32_t e = erased_nodes[ei];
        if (e >= plan->k + plan->l || out_recovered[ei] == nullptr) return false;
        const uint32_t g = find_g(e);
        if (g >= plan->l || ((seen_g >> g) & 1u) != 0u) return false;
        seen_g |= (1u << g);
        grps[ei] = static_cast<uint8_t>(g);
    }
    for (uint32_t ei = 0u; ei < erased_count; ++ei) {
        const uint32_t e  = erased_nodes[ei];
        const uint32_t g  = grps[ei];
        const uint32_t st = plan->group_starts[g], sz = plan->group_sizes[g];
        for (uint32_t i = 0u; i < sz; ++i) {
            if (st + i != e && helper_packets[st + i] == nullptr) {
                *out_rc = LYNX_NEED_MORE_DATA;
                return true;
            }
        }
        if (plan->k + g != e && helper_packets[plan->k + g] == nullptr) {
            *out_rc = LYNX_NEED_MORE_DATA;
            return true;
        }
    }
    const uint8_t* srcs[64];
    for (uint32_t ei = 0u; ei < erased_count; ++ei) {
        const uint32_t e  = erased_nodes[ei];
        const uint32_t g  = grps[ei];
        const uint32_t st = plan->group_starts[g], sz = plan->group_sizes[g];
        std::size_t scnt = 0u;
        for (uint32_t i = 0u; i < sz; ++i) {
            if (st + i != e) srcs[scnt++] = helper_packets[st + i];
        }
        if (plan->k + g != e) srcs[scnt++] = helper_packets[plan->k + g];
        if (scnt == 0u) std::memset(out_recovered[ei], 0, shard_bytes);
        else kt.xor_multi_region(out_recovered[ei], srcs, scnt, shard_bytes, false);
    }
    *out_rc = LYNX_SUCCESS;
    return true;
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
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept {
    if (erased_count == 0u) {
        return LYNX_SUCCESS;
    }
    std::size_t avail = 0u;
    uint8_t* const aligned_ws = align_up_64(ws, ws_bytes, &avail);
    if (plan->n <= 64u && plan->l <= 16u && plan->r <= 4u && plan->base_field_bits <= 16u) {
        if (erased_count == 1u) {
            return decode_scalar_erased_single64(
                plan, kt, erased_nodes[0], helper_packets, out_recovered, shard_bytes,
                aligned_ws, avail);
        }
        LynxResult fast_rc = LYNX_SUCCESS;
        if (decode_scalar_erased_local_multi64(
                plan, kt, erased_nodes, erased_count, helper_packets,
                out_recovered, shard_bytes, &fast_rc)) {
            return fast_rc;
        }
        if (aligned_ws == nullptr || avail < sizeof(ScalarDecodeScratch64)) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
        auto* const sc64 = static_cast<ScalarDecodeScratch64*>(
            std::memmove(aligned_ws, aligned_ws, sizeof(ScalarDecodeScratch64)));
        return decode_scalar_erased_core(
            *sc64, plan, kt, erased_nodes, erased_count, glob_helper_mask,
            helper_packets, out_recovered, shard_bytes,
            aligned_ws + sizeof(ScalarDecodeScratch64), avail - sizeof(ScalarDecodeScratch64));
    }
    if (aligned_ws == nullptr || avail < sizeof(ScalarDecodeScratch)) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    auto* const sc = static_cast<ScalarDecodeScratch*>(
        std::memmove(aligned_ws, aligned_ws, sizeof(ScalarDecodeScratch)));
    return decode_scalar_erased_core(
        *sc, plan, kt, erased_nodes, erased_count, glob_helper_mask,
        helper_packets, out_recovered, shard_bytes,
        aligned_ws + sizeof(ScalarDecodeScratch), avail - sizeof(ScalarDecodeScratch));
}

/* Profile 309 (alpha = 4, 28G/82X) exact 10S pair repair + general <= 6 MR decode! */
} // namespace

/* ========================================================================== */
/* Shared Profile 308 / AS_PACK4_LW Plane Evaluator                           */
/* (100% bit-identical to 13G/80X circuit; L2-strip-tiled single-pass         */
/*  xor_multi_region + gf8_matvec on all SIMD ISAs, 2 KiB L1D-tiled on SCALAR)*/
/* ========================================================================== */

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
        if (l == 0u || l > LrcPlan::kGroupCapacity || r == 0u || r > 4u || k < l ||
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
        plan->caps            = LYNX_CAP_MR | LYNX_CAP_BDD | LYNX_CAP_AUTH_PMDS | LYNX_CAP_LEAVES;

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
        if (l == 0u || l > LrcPlan::kGroupCapacity || r == 0u || r > 4u || k < l ||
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
        plan->caps            = LYNX_CAP_BDD | LYNX_CAP_LEAVES;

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

    return LYNX_UNSUPPORTED;
}

/* ========================================================================== */
/* Active Profile Encode, Verify, Repair Plan & Sub-Packet Repair             */
/* ========================================================================== */

LYNX_NOINLINE void encode_active_gf8_strip_small(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    std::size_t           strip_b) noexcept {
    const uint8_t* in_strip[64];
    uint8_t*       glob_strip[4];
    uint8_t        mat[4u * 64u];
    const uint32_t rows = (plan->r <= 4u) ? plan->r : 4u;
    for (uint32_t row = 0u; row < rows; ++row) {
        std::memcpy(&mat[row * plan->k], plan->c8[row], plan->k);
    }
    if (
#if defined(LYNX_HAS_NEON_KERNELS)
        (kt.isa == LYNX_ISA_NEON && rows + plan->l >= 8u && shard_bytes >= 4096u) ||
#endif
        (kt.isa == LYNX_ISA_AVX512_GFNI &&
         ((rows <= 2u && plan->k <= 32u) ||
          (plan->k == 16u && plan->l == 2u && shard_bytes <= 32768u) ||
          (rows <= 4u && plan->k > 16u && plan->k <= 64u && shard_bytes <= 65536u))) ||
        (kt.isa == LYNX_ISA_AVX512 && rows == 2u && plan->k <= 32u && shard_bytes >= 8192u && shard_bytes <= 65536u)) {
        uint32_t cur = 0u;
        bool contiguous_groups = true;
        for (uint32_t g = 0u; g < plan->l; ++g) {
            if (plan->group_starts[g] != cur) {
                contiguous_groups = false;
                break;
            }
            cur += plan->group_sizes[g];
        }
        if (contiguous_groups && cur == plan->k) {
            kt.gf8_lrc_fused_encode(
                mat, rows, plan->l, plan->group_sizes,
                data_shards, local_parities, global_parities, shard_bytes, false);
            return;
        }
    }
    if (shard_bytes <= strip_b) {
        for (uint32_t g = 0u; g < plan->l; ++g) {
            kt.xor_multi_region(local_parities[g],
                                data_shards + plan->group_starts[g],
                                plan->group_sizes[g], shard_bytes, false);
        }
        kt.gf8_matvec(mat, rows, plan->k, data_shards, global_parities, shard_bytes, false);
        return;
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
        for (uint32_t row = 0u; row < rows; ++row) {
            glob_strip[row] = global_parities[row] + off;
        }
        kt.gf8_matvec(mat, rows, plan->k, in_strip, glob_strip, len, false);
    }
}

/* Chunked no-workspace fallback for wide GF(2^8) LRC (k > 64): <= 624 B stack frame (GCC-13 -O3: 624 B). */
LYNX_NOINLINE void encode_active_gf8_strip_wide(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    std::size_t           strip_b) noexcept {
    constexpr uint32_t kColChunk = 32u;
    const uint8_t* chunk_in[kColChunk];
    uint8_t*       glob_strip[4];
    uint8_t        chunk_mat[4u * kColChunk];
    const uint32_t rows = (plan->r <= 4u) ? plan->r : 4u;
    for (std::size_t off = 0u; off < shard_bytes; off += strip_b) {
        const std::size_t rem = shard_bytes - off;
        const std::size_t len = (rem < strip_b) ? rem : strip_b;
        for (uint32_t g = 0u; g < plan->l; ++g) {
            const uint32_t gstart = plan->group_starts[g];
            const uint32_t gsize  = plan->group_sizes[g];
            if (gsize == 0u) {
                std::memset(local_parities[g] + off, 0, len);
                continue;
            }
            for (uint32_t pos = 0u; pos < gsize; pos += kColChunk) {
                const uint32_t cnt = (gsize - pos < kColChunk) ? (gsize - pos) : kColChunk;
                for (uint32_t i = 0u; i < cnt; ++i) {
                    chunk_in[i] = data_shards[gstart + pos + i] + off;
                }
                kt.xor_multi_region(local_parities[g] + off, chunk_in, cnt, len, pos > 0u);
            }
        }
        for (uint32_t row = 0u; row < rows; ++row) {
            glob_strip[row] = global_parities[row] + off;
        }
        for (uint32_t c0 = 0u; c0 < plan->k; c0 += kColChunk) {
            const uint32_t cnt = (plan->k - c0 < kColChunk) ? (plan->k - c0) : kColChunk;
            for (uint32_t i = 0u; i < cnt; ++i) {
                chunk_in[i] = data_shards[c0 + i] + off;
            }
            for (uint32_t row = 0u; row < rows; ++row) {
                std::memcpy(&chunk_mat[row * cnt], &plan->c8[row][c0], cnt);
            }
            kt.gf8_matvec(chunk_mat, rows, cnt, chunk_in, glob_strip, len, c0 > 0u);
        }
    }
}

LYNX_NOINLINE void encode_active_gf8_strip(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    std::size_t           strip_b,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept {
    if (plan->k <= 64u && plan->r <= 4u) {
        encode_active_gf8_strip_small(plan, kt, data_shards, local_parities, global_parities, shard_bytes, strip_b);
        return;
    }

    constexpr std::size_t kPtrBytes = kLrcMaxNodes * sizeof(const uint8_t*);
    constexpr std::size_t kMatBytes = 4u * 256u;

    const uintptr_t uptr = reinterpret_cast<uintptr_t>(ws);
    const uintptr_t aptr = (uptr + 63u) & ~uintptr_t{63u};
    const std::size_t pad = (ws != nullptr && aptr >= uptr) ? static_cast<std::size_t>(aptr - uptr) : SIZE_MAX;
    if (plan->r <= 4u && ws != nullptr && pad < ws_bytes && (ws_bytes - pad) >= (kPtrBytes + kMatBytes)) {
        uint8_t* base      = reinterpret_cast<uint8_t*>(aptr);
        auto**   in_strip  = static_cast<const uint8_t**>(std::memmove(base, base, kPtrBytes));
        uint8_t* mat       = base + kPtrBytes;
        uint8_t* glob_strip[4];
        for (uint32_t row = 0u; row < plan->r; ++row) {
            std::memcpy(&mat[row * plan->k], plan->c8[row], plan->k);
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
        return;
    }

    encode_active_gf8_strip_wide(plan, kt, data_shards, local_parities, global_parities, shard_bytes, strip_b);
}

/* Chunked 32-column no-workspace fallback for GF(2^16) LRC (1 <= k <= 256; single pass for k <= 32): <= 768 B stack frame. */
LYNX_NOINLINE void encode_active_gf16_strip_wide(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    std::size_t           strip_b16) noexcept {
    constexpr uint32_t kColChunk = 32u;
    const uint8_t* chunk_in[kColChunk];
    uint8_t*       glob_strip[4];
    uint16_t       chunk_mat[4u * kColChunk];
    const uint32_t rows = (plan->r <= 4u) ? plan->r : 4u;
    for (std::size_t off = 0u; off < shard_bytes; off += strip_b16) {
        const std::size_t rem = shard_bytes - off;
        const std::size_t len = (rem < strip_b16) ? rem : strip_b16;
        for (uint32_t g = 0u; g < plan->l; ++g) {
            const uint32_t gstart = plan->group_starts[g];
            const uint32_t gsize  = plan->group_sizes[g];
            if (gsize == 0u) {
                std::memset(local_parities[g] + off, 0, len);
                continue;
            }
            for (uint32_t pos = 0u; pos < gsize; pos += kColChunk) {
                const uint32_t cnt = (gsize - pos < kColChunk) ? (gsize - pos) : kColChunk;
                for (uint32_t i = 0u; i < cnt; ++i) {
                    chunk_in[i] = data_shards[gstart + pos + i] + off;
                }
                kt.xor_multi_region(local_parities[g] + off, chunk_in, cnt, len, pos > 0u);
            }
        }
        for (uint32_t row = 0u; row < rows; ++row) {
            glob_strip[row] = global_parities[row] + off;
        }
        for (uint32_t c0 = 0u; c0 < plan->k; c0 += kColChunk) {
            const uint32_t cnt = (plan->k - c0 < kColChunk) ? (plan->k - c0) : kColChunk;
            for (uint32_t i = 0u; i < cnt; ++i) {
                chunk_in[i] = data_shards[c0 + i] + off;
            }
            for (uint32_t row = 0u; row < rows; ++row) {
                std::memcpy(&chunk_mat[row * cnt], &plan->c16[row][c0],
                            static_cast<std::size_t>(cnt) * sizeof(uint16_t));
            }
            kt.gf16_mul_add_batch(chunk_mat, rows, cnt, chunk_in, glob_strip, len, c0 > 0u);
        }
    }
}

LYNX_NOINLINE void encode_active_gf16_strip_k64_tiled(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint16_t*       mat,
    uint32_t              rows,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    std::size_t           strip_b16) noexcept {
    const uint8_t* in_strip[64];
    uint8_t*       glob_strip[4];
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
        for (uint32_t row = 0u; row < rows; ++row) {
            glob_strip[row] = global_parities[row] + off;
        }
        kt.gf16_mul_add_batch(mat, rows, plan->k, in_strip, glob_strip, len, false);
    }
}

LYNX_NOINLINE void encode_active_gf16_strip_k64(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    std::size_t           strip_b16,
    uint8_t*              ws,
    std::size_t           ws_bytes,
    bool                  worker) noexcept {
    uint16_t       mat[4u * 64u];
    const uint32_t rows = (plan->r <= 4u) ? plan->r : 4u;
    for (uint32_t row = 0u; row < rows; ++row) {
        std::memcpy(&mat[row * plan->k], plan->c16[row],
                    static_cast<std::size_t>(plan->k) * sizeof(uint16_t));
    }
    // Large AVX2_GFNI worker slices with more than twelve input streams
    // benefit from the shorter working set of the tiled matvec.
    const bool use_avx2 = kt.isa == LYNX_ISA_AVX2_GFNI && plan->k <= 16u &&
                          (!worker || plan->k <= 12u || shard_bytes < 65536u);
    const bool fuse = (kt.isa == LYNX_ISA_AVX512_GFNI && plan->k + plan->l + rows <= 18u) ||
                      (shard_bytes >= 8192u && (kt.isa == LYNX_ISA_AVX512 || use_avx2)) ||
#if defined(LYNX_HAS_WASM_SIMD128_KERNELS)
                      kt.isa == LYNX_ISA_WASM_SIMD128 ||
#endif
                      kt.isa == LYNX_ISA_NEON;
    if (rows >= 3u && fuse && shard_bytes >= 4096u && shard_bytes <= 1048576u) {
        uint32_t cur = 0u;
        bool contiguous_groups = true;
        for (uint32_t g = 0u; g < plan->l; ++g) {
            if (plan->group_starts[g] != cur) {
                contiguous_groups = false;
                break;
            }
            cur += plan->group_sizes[g];
        }
        if (contiguous_groups && cur == plan->k &&
            gf16_lrc_fused_encode_fast(
                kt.isa, mat, rows, plan->l, plan->group_sizes,
                data_shards, local_parities, global_parities, shard_bytes, ws, ws_bytes)) {
            return;
        }
    }
    if (shard_bytes <= strip_b16) {
        for (uint32_t g = 0u; g < plan->l; ++g) {
            kt.xor_multi_region(local_parities[g],
                                data_shards + plan->group_starts[g],
                                plan->group_sizes[g], shard_bytes, false);
        }
        kt.gf16_mul_add_batch(mat, rows, plan->k, data_shards, global_parities, shard_bytes, false);
        return;
    }
    encode_active_gf16_strip_k64_tiled(
        plan, kt, mat, rows, data_shards, local_parities, global_parities, shard_bytes, strip_b16);
}

LYNX_NOINLINE void encode_active_gf16_strip(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    std::size_t           strip_b16,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept {
    constexpr std::size_t kPtrBytes = kLrcMaxNodes * sizeof(const uint8_t*);
    constexpr std::size_t kMatBytes = 4u * 256u * sizeof(uint16_t);

    const uintptr_t uptr = reinterpret_cast<uintptr_t>(ws);
    const uintptr_t aptr = (uptr + 63u) & ~uintptr_t{63u};
    const std::size_t pad = (ws != nullptr && aptr >= uptr) ? static_cast<std::size_t>(aptr - uptr) : SIZE_MAX;
    if (plan->r <= 4u && ws != nullptr && pad < ws_bytes && (ws_bytes - pad) >= (kPtrBytes + kMatBytes)) {
        uint8_t*  base     = reinterpret_cast<uint8_t*>(aptr);
        auto**    in_strip = static_cast<const uint8_t**>(std::memmove(base, base, kPtrBytes));
        uint16_t* mat      = static_cast<uint16_t*>(std::memmove(base + kPtrBytes, base + kPtrBytes, kMatBytes));
        uint8_t*  glob_strip[4];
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
        return;
    }

    encode_active_gf16_strip_wide(plan, kt, data_shards, local_parities, global_parities, shard_bytes, strip_b16);
}

LynxResult encode_active(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes,
    bool                  worker) noexcept {
    const std::size_t strip_b = (plan->k <= 12u) ? 32768u : ((plan->k <= 32u) ? 16384u : ((plan->k <= 64u) ? 8192u : 4096u));

    if (plan->base_field_bits == 8u) {
        if (plan->k <= 64u && plan->r <= 4u) {
            encode_active_gf8_strip_small(plan, kt, data_shards, local_parities, global_parities, shard_bytes, strip_b);
            return LYNX_SUCCESS;
        }
        encode_active_gf8_strip(plan, kt, data_shards, local_parities, global_parities, shard_bytes, strip_b, ws, ws_bytes);
    } else if (plan->base_field_bits == 16u) {
        const bool is_gfni = (kt.isa == LYNX_ISA_AVX512_GFNI || kt.isa == LYNX_ISA_AVX2_GFNI);
        const std::size_t strip_b16 = is_gfni
            ? strip_b
            : ((plan->k <= 16u) ? 16384u : ((plan->k <= 32u) ? 8192u : 4096u));
        if (plan->k <= 64u && plan->r <= 4u) {
            encode_active_gf16_strip_k64(plan, kt, data_shards, local_parities, global_parities, shard_bytes, strip_b16, ws, ws_bytes, worker);
            return LYNX_SUCCESS;
        }
        encode_active_gf16_strip(plan, kt, data_shards, local_parities, global_parities, shard_bytes, strip_b16, ws, ws_bytes);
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
    (void)ws_bytes;
    return verify_scalar_lrc(plan, kt, all_shards, shard_bytes, ws);
}

LynxResult verify_active_ec(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept {
    (void)ws_bytes;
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

LynxResult plan_repair_active(
    const LrcPlan*  plan,
    const uint32_t* erased_nodes,
    uint32_t        erased_count,
    LrcRepairPlan*  out_rp) noexcept {
    if (erased_count == 1u && erased_nodes != nullptr && plan->alpha == 1u && (plan->l + plan->r) >= 1u) {
        const uint32_t e = erased_nodes[0];
        if (e >= plan->n) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (e >= plan->k + plan->l) {
            if (plan->r == 0u) {
                return LYNX_UNCORRECTABLE;
            }
            std::memset(out_rp, 0, sizeof(*out_rp));
            out_rp->erased_count          = 1u;
            out_rp->erased_nodes[0]       = e;
            out_rp->packets_read          = plan->k;
            out_rp->remote_packets_read   = plan->k;
            out_rp->helper_nodes          = plan->k;
            out_rp->total_extents         = plan->k;
            out_rp->max_helper_extents    = (plan->k > 0u) ? 1u : 0u;
            out_rp->equal_packed_feasible = 1u;
            out_rp->is_fast_schedule      = 0u;
            std::memset(out_rp->helper_mask, 1, plan->k);
            return LYNX_SUCCESS;
        }
        uint32_t g = UINT32_MAX;
        if (e >= plan->k) {
            g = e - plan->k;
        } else {
            for (uint32_t gi = 0u; gi < plan->l; ++gi) {
                const uint32_t st = plan->group_starts[gi];
                if (e >= st && e < st + plan->group_sizes[gi]) {
                    g = gi;
                    break;
                }
            }
        }
        if (g < plan->l) {
            const uint32_t st = plan->group_starts[g];
            const uint32_t sz = plan->group_sizes[g];
            std::memset(out_rp, 0, sizeof(*out_rp));
            out_rp->erased_count          = 1u;
            out_rp->erased_nodes[0]       = e;
            out_rp->packets_read          = sz;
            out_rp->remote_packets_read   = 0u;
            out_rp->helper_nodes          = sz;
            out_rp->total_extents         = sz;
            out_rp->max_helper_extents    = (sz > 0u) ? 1u : 0u;
            out_rp->equal_packed_feasible = 1u;
            out_rp->is_fast_schedule      = 1u;
            for (uint32_t i = 0u; i < sz; ++i) {
                if (st + i != e) out_rp->helper_mask[st + i] = 1u;
            }
            if (plan->k + g != e) out_rp->helper_mask[plan->k + g] = 1u;
            return LYNX_SUCCESS;
        }
    }
    if (erased_count == 2u && erased_nodes != nullptr && plan->alpha == 1u && (plan->l + plan->r) >= 2u) {
        const uint32_t e0 = erased_nodes[0];
        const uint32_t e1 = erased_nodes[1];
        if (e0 >= plan->n || e1 >= plan->n || e0 == e1) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (e0 < plan->k + plan->l && e1 < plan->k + plan->l) {
            auto find_g = [&](uint32_t e) noexcept -> uint32_t {
                if (e >= plan->k) return e - plan->k;
                for (uint32_t gi = 0u; gi < plan->l; ++gi) {
                    const uint32_t st = plan->group_starts[gi];
                    if (e >= st && e < st + plan->group_sizes[gi]) return gi;
                }
                return UINT32_MAX;
            };
            const uint32_t g0 = find_g(e0);
            const uint32_t g1 = find_g(e1);
            if (g0 < plan->l && g1 < plan->l && g0 != g1) {
                const uint32_t st0 = plan->group_starts[g0], sz0 = plan->group_sizes[g0];
                const uint32_t st1 = plan->group_starts[g1], sz1 = plan->group_sizes[g1];
                const uint32_t tot = sz0 + sz1;
                std::memset(out_rp, 0, sizeof(*out_rp));
                out_rp->erased_count          = 2u;
                out_rp->erased_nodes[0]       = e0;
                out_rp->erased_nodes[1]       = e1;
                out_rp->packets_read          = tot;
                out_rp->remote_packets_read   = 0u;
                out_rp->helper_nodes          = tot;
                out_rp->total_extents         = tot;
                out_rp->max_helper_extents    = (tot > 0u) ? 1u : 0u;
                out_rp->equal_packed_feasible = 1u;
                out_rp->is_fast_schedule      = 1u;
                for (uint32_t i = 0u; i < sz0; ++i) {
                    if (st0 + i != e0) out_rp->helper_mask[st0 + i] = 1u;
                }
                if (plan->k + g0 != e0) out_rp->helper_mask[plan->k + g0] = 1u;
                for (uint32_t i = 0u; i < sz1; ++i) {
                    if (st1 + i != e1) out_rp->helper_mask[st1 + i] = 1u;
                }
                if (plan->k + g1 != e1) out_rp->helper_mask[plan->k + g1] = 1u;
                return LYNX_SUCCESS;
            }
        }
    }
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
    if (erased_count == 1u && erased_nodes != nullptr && plan->alpha == 1u && (plan->l + plan->r) >= 1u) {
        const uint32_t e = erased_nodes[0];
        if (e >= plan->n) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (e >= plan->k + plan->l) {
            if (plan->r == 0u) {
                return LYNX_UNCORRECTABLE;
            }
            std::memset(out_helper_mask, 1, plan->k);
            std::memset(out_helper_mask + plan->k, 0, plan->n - plan->k);
            if (out_glob_helper_mask != nullptr) *out_glob_helper_mask = 0u;
            return LYNX_SUCCESS;
        }
        uint32_t g = UINT32_MAX;
        if (e >= plan->k) {
            g = e - plan->k;
        } else {
            for (uint32_t gi = 0u; gi < plan->l; ++gi) {
                const uint32_t st = plan->group_starts[gi];
                if (e >= st && e < st + plan->group_sizes[gi]) {
                    g = gi;
                    break;
                }
            }
        }
        if (g < plan->l) {
            std::memset(out_helper_mask, 0, plan->n);
            const uint32_t st = plan->group_starts[g];
            const uint32_t sz = plan->group_sizes[g];
            for (uint32_t i = 0u; i < sz; ++i) {
                if (st + i != e) out_helper_mask[st + i] = 1u;
            }
            if (plan->k + g != e) out_helper_mask[plan->k + g] = 1u;
            if (out_glob_helper_mask != nullptr) *out_glob_helper_mask = 0u;
            return LYNX_SUCCESS;
        }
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
    return decode_scalar_erased(
        plan, kt, erased_nodes, erased_count, glob_helper_mask,
        helper_packets, out_recovered, shard_bytes, ws, ws_bytes);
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

// Reduce H on the unavailable columns, carrying the survivor columns through
// the same row operations. A unit row on U gives H_U^T lambda = e_i. Its
// survivor part is lambda^T H_S, even when the other losses are ambiguous.
LynxResult plan_subset(const LrcPlan* plan, const uint32_t* unavailable, uint32_t losses,
                       const uint32_t* wanted, uint32_t count, uint16_t* matrix,
                       void* coefficients, LrcRepairPlan* repair) noexcept {
    const uint32_t rows = plan->l + plan->r, n = plan->n, bits = plan->base_field_bits;
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < n; ++c)
            matrix[r * n + c] = h_entry(plan, r, c);

    uint32_t rank = 0;
    for (uint32_t u = 0; u < losses && rank < rows; ++u) {
        const uint32_t column = unavailable[u];
        uint32_t pivot = rank;
        while (pivot < rows && matrix[pivot * n + column] == 0u) ++pivot;
        if (pivot == rows) continue;
        auto* row = matrix + rank * n;
        auto* src = matrix + pivot * n;
        const auto inv = field_inv(src[column], bits);
        for (uint32_t c = 0; c < n; ++c) {
            const auto value = src[c];
            src[c] = row[c];
            row[c] = field_mul(value, inv, bits);
        }
        for (uint32_t r = 0; r < rows; ++r) {
            auto* other = matrix + r * n;
            const auto scale = other[column];
            if (r == rank || scale == 0u) continue;
            for (uint32_t c = 0; c < n; ++c) other[c] ^= field_mul(row[c], scale, bits);
        }
        ++rank;
    }

    std::memset(repair, 0, sizeof(*repair));
    for (uint32_t i = 0; i < count; ++i) {
        const uint16_t* solution = nullptr;
        for (uint32_t r = 0; r < rank; ++r) {
            auto* row = matrix + r * n;
            if (row[wanted[i]] != 1u) continue;
            bool unit = true;
            for (uint32_t u = 0; u < losses; ++u)
                if (unavailable[u] != wanted[i] && row[unavailable[u]]) unit = false;
            if (unit) {
                solution = row;
                break;
            }
        }
        if (!solution) return LYNX_UNCORRECTABLE;
        for (uint32_t c = 0; c < n; ++c) {
            if (c == wanted[i] || !solution[c]) continue;
            repair->helper_mask[c] = 1u;
            if (c >= plan->k + plan->l) ++repair->remote_packets_read;
            if (bits == 8u) static_cast<uint8_t*>(coefficients)[i * n + c] = static_cast<uint8_t>(solution[c]);
            else static_cast<uint16_t*>(coefficients)[i * n + c] = solution[c];
        }
    }
    return LYNX_SUCCESS;
}

namespace {
struct SubsetTask {
    const KernelTable& kt;
    const void* matrix;
    const uint8_t* const* inputs;
    uint8_t* const* outputs;
    uint32_t width, rows, cols;
};

void LYNX_CALL subset_task(void* opaque, uint32_t, size_t begin, size_t end) {
    if (begin == end) return;
    const auto& task = *static_cast<const SubsetTask*>(opaque);
    // Bound each worker's input table independently of the stripe width.
    // Accumulate successive batches directly into the staged destination.
    constexpr uint32_t batch = 32;
    const uint8_t* in[batch];
    union { uint8_t c8[batch]; uint16_t c16[batch]; } coeff;
    const size_t bytes = (end - begin) * 64u;
    for (uint32_t r = 0; r < task.rows; ++r) {
        auto* dst = task.outputs[r] + begin * 64u;
        bool accumulate = false;
        uint32_t c = 0;
        while (c < task.cols) {
            uint32_t used = 0;
            for (; c < task.cols && used < batch; ++c) {
                const uint32_t pos = r * task.cols + c;
                const auto value = task.width == 1u ? static_cast<const uint8_t*>(task.matrix)[pos]
                                                    : static_cast<const uint16_t*>(task.matrix)[pos];
                if (!value) continue;
                in[used] = task.inputs[c] + begin * 64u;
                if (task.width == 1u) coeff.c8[used] = static_cast<uint8_t>(value);
                else coeff.c16[used] = static_cast<uint16_t>(value);
                ++used;
            }
            if (!used) break;
            if (task.width == 1u) task.kt.gf8_matvec(coeff.c8, 1u, used, in, &dst, bytes, accumulate);
            else task.kt.gf16_matvec(coeff.c16, 1u, used, in, &dst, bytes, accumulate);
            accumulate = true;
        }
    }
}
} // namespace

LynxResult repair_subset(const KernelTable& kt, uint32_t width, const void* matrix, uint32_t rows,
                         const uint8_t* const* inputs, uint32_t cols, uint8_t* const* outputs,
                         size_t bytes, const lynx_exec_t* exec) noexcept {
    SubsetTask task{kt, matrix, inputs, outputs, width, rows, cols};
    if (exec->workers > 1u)
        exec->parallel_for(exec->ctx, exec->workers, bytes / 64u, subset_task, &task);
    else subset_task(&task, 0, 0, bytes / 64u);
    return LYNX_SUCCESS;
}

} // namespace lrc
} // namespace lynx_internal
