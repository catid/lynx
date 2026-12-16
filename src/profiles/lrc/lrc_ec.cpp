#include <new>
/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * lrc_ec.cpp — Mandatory E-15 Security Gate, Physical (l + h) x N Silent-Error
 * Locators (Scalar GF8/GF16 + Profile 309 alpha=4 GF8 BDD) & Atomic
 * Verify-Then-Commit (VTC) Healing for Track D LRCs.
 *
 * Security invariants enforced unconditionally:
 *   1. Calls integrity::validate_ec_auth_preread(ec->mode, auth) BEFORE
 *      inspecting out_report or reading ANY payload byte (rejecting NULL or
 *      LYNX_LEAF_SHA256 auth under LYNX_EC_AUTH_PMDS with LYNX_AUTH_REQUIRED).
 *   2. Enforces (plan->caps & LYNX_CAP_AUTH_PMDS) != 0 under LYNX_EC_AUTH_PMDS
 *      (300 and 305 only; rejects 301, withheld 308, 309, and unratified
 *      challengers with LYNX_UNSUPPORTED) and requires plan->has_wire_hash != 0
 *      whenever auth != nullptr (else LYNX_INVALID_ARGUMENT pre-read).
 *   3. Enforces complete pairwise disjointness across caller_shards[i].data
 *      (even when apply_correction == false) and disjointness of workspace /
 *      out_report / caller_shards[i].data against all live control metadata
 *      (plan, kt, ec, auth, erased_nodes, caller_shards descriptor array).
 *   4. Computes full physical check syndromes across ALL lanes of the stripe
 *      and uses deterministic Vandermonde basis-lane probing so disjoint-offset
 *      multi-disk corruptions are located without blind spots.
 *   5. Under LYNX_EC_BOUNDED_DISTANCE: enforces 2e + s <= d - 1 strictly (both
 *      scalar GF8/GF16 profiles and persistent Profile 309 alpha = 4 GF8);
 *      when auth != nullptr, STILL verifies full-stripe "LYNX-STRIPE-V1\0"
 *      SHA-256 via integrity::verify_and_commit_stripe() EVEN when syndrome == 0.
 *   6. Under LYNX_EC_AUTH_PMDS: enforces Delta(E union S) <= h - 1 (plus
 *      authenticated pure-global parity healing when data is intact), supports
 *      mixed (e > 0, s > 0) via erasure projection, Zero-Search Inverse-Frobenius
 *      e <= 4 on 300 32+4+4, cross-group & zero-aggregate chord e = 3 on 305/300,
 *      and auth-digest disambiguation with clean staged revert on collisions.
 *   7. On ANY failure, leaves caller_shards and out_report 100% UNTOUCHED.
 *
 * Compiles strictly as ISA BASELINE (literal 0 SIMD instructions, 0 .init_array,
 * 0 .text COMDATs, 0 hot-path heap allocations).
 */

#define LYNX_ENFORCE_BASELINE_TU 1

#include "integrity/lynx_sha256.hpp"
#include "profiles/lrc/lrc_internal.hpp"

#include <cstring>

namespace lynx_internal {
namespace lrc {

namespace {

/*
 * Every valid LrcPlan has k >= l (nonempty groups), k + l + r <= 256, r >= 1:
 *   2*l + r <= 256  ==>  l <= 127  and  l + r <= (256 + r) / 2 <= 130 (r <= 4; <= 132 for r <= 8).
 * Schur-complement reduction in verify_and_solve_support & ErasureProjector supports
 * ANY full-column-rank support size 1 <= m <= l + r <= 132 using only <= 4x4 global algebra!
 */
constexpr uint32_t kMaxScalarSynRows = 132u;
constexpr uint32_t kMaxScalarGroups  = 128u;
constexpr uint32_t kMaxBasisDim      = 8u;

/* ========================================================================== */
/* Bitmask & VTC Parity Callback Helpers                                      */
/* ========================================================================== */

bool mask_test_bit(const lynx_mask_t& m, uint32_t idx) noexcept {
    if (idx >= 256u) {
        return false;
    }
    return ((m.words[idx >> 6u] >> (idx & 63u)) & UINT64_C(1)) != 0u;
}

void mask_set_bit(lynx_mask_t* m, uint32_t idx) noexcept {
    if (idx < 256u) {
        m->words[idx >> 6u] |= (UINT64_C(1) << (idx & 63u));
    }
}

uint32_t mask_popcount_total(const lynx_mask_t& m) noexcept {
    uint32_t total = 0u;
    for (uint32_t w = 0u; w < 4u; ++w) {
        uint64_t x = m.words[w];
        while (x != 0u) {
            x &= (x - 1u);
            ++total;
        }
    }
    return total;
}

struct LrcVtcParityCtx {
    const LrcPlan*     plan;
    const KernelTable* kt;
    uint8_t*           verify_ws;
    std::size_t        verify_ws_bytes;
};

LYNX_NOINLINE LynxResult verify_active_checked_ws(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    void*                 verify_ws,
    std::size_t           verify_ws_bytes) noexcept {
    const std::size_t need_ws = lrc_workspace_bytes(plan, LRC_OP_VERIFY, shard_bytes);
    if (verify_ws == nullptr || !span_valid(verify_ws, verify_ws_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (verify_ws_bytes < need_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    std::size_t ws_avail = 0u;
    uint8_t* ws = align_up_64(verify_ws, verify_ws_bytes, &ws_avail);
    if (ws == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    return verify_active_ec(plan, resolve_kt(kt), all_shards, shard_bytes, ws, ws_avail);
}

LYNX_NOINLINE LynxResult lrc_vtc_parity_cb_n64(
    const LrcVtcParityCtx* pc,
    const lynx_ro_t*       staged_shards,
    std::size_t            n,
    std::size_t            shard_bytes) noexcept {
    const uint8_t* ptrs[64];
    for (std::size_t i = 0u; i < n; ++i) {
        if (staged_shards[i].data == nullptr || staged_shards[i].bytes != shard_bytes) {
            return LYNX_INVALID_ARGUMENT;
        }
        ptrs[i] = static_cast<const uint8_t*>(staged_shards[i].data);
    }
    return verify_active_checked_ws(pc->plan, pc->kt, ptrs, shard_bytes, pc->verify_ws, pc->verify_ws_bytes);
}

LYNX_NOINLINE LynxResult lrc_vtc_parity_cb_wide(
    const LrcVtcParityCtx* pc,
    const lynx_ro_t*       staged_shards,
    std::size_t            n,
    std::size_t            shard_bytes) noexcept {
    const uint8_t* ptrs[kLrcMaxNodes];
    for (std::size_t i = 0u; i < n; ++i) {
        if (staged_shards[i].data == nullptr || staged_shards[i].bytes != shard_bytes) {
            return LYNX_INVALID_ARGUMENT;
        }
        ptrs[i] = static_cast<const uint8_t*>(staged_shards[i].data);
    }
    return verify_active_checked_ws(pc->plan, pc->kt, ptrs, shard_bytes, pc->verify_ws, pc->verify_ws_bytes);
}

LynxResult p308_vtc_parity_cb(
    const void*      ctx,
    std::size_t      ctx_bytes,
    const lynx_ro_t* staged_shards,
    std::size_t      k,
    std::size_t      n,
    std::size_t      shard_bytes) noexcept {
    if (ctx == nullptr || ctx_bytes != sizeof(LrcVtcParityCtx) || staged_shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const LrcVtcParityCtx* pc = static_cast<const LrcVtcParityCtx*>(ctx);
    if (!lrc_plan_valid(pc->plan) || pc->plan->k != k || pc->plan->n != n || n != 22u) {
        return LYNX_INVALID_ARGUMENT;
    }
    const std::size_t need_ws = lrc_workspace_bytes(pc->plan, LRC_OP_VERIFY, shard_bytes);
    if (pc->verify_ws == nullptr || !span_valid(pc->verify_ws, pc->verify_ws_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (pc->verify_ws_bytes < need_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    std::size_t ws_avail = 0u;
    uint8_t* ws = align_up_64(pc->verify_ws, pc->verify_ws_bytes, &ws_avail);
    if (ws == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    const uint8_t* ptrs[22];
    for (std::size_t i = 0u; i < 22u; ++i) {
        if (staged_shards[i].data == nullptr || staged_shards[i].bytes != shard_bytes) {
            return LYNX_INVALID_ARGUMENT;
        }
        ptrs[i] = static_cast<const uint8_t*>(staged_shards[i].data);
    }
    return verify_p308_k64(pc->plan, resolve_kt(pc->kt), ptrs, shard_bytes, ws);
}

LynxResult lrc_vtc_parity_cb(
    const void*      ctx,
    std::size_t      ctx_bytes,
    const lynx_ro_t* staged_shards,
    std::size_t      k,
    std::size_t      n,
    std::size_t      shard_bytes) noexcept {
    if (ctx == nullptr || ctx_bytes != sizeof(LrcVtcParityCtx) || staged_shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const LrcVtcParityCtx* pc = static_cast<const LrcVtcParityCtx*>(ctx);
    if (!lrc_plan_valid(pc->plan) || pc->plan->k != k || pc->plan->n != n) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (n <= 64u) {
        return lrc_vtc_parity_cb_n64(pc, staged_shards, n, shard_bytes);
    }
    return lrc_vtc_parity_cb_wide(pc, staged_shards, n, shard_bytes);
}

/* ========================================================================== */
/* Scalar Full Physical (l + h) x N Parity-Check Helpers (GF8 & GF16)         */
/* ========================================================================== */

uint16_t read_sym(const uint8_t* buf, std::size_t sym_idx, uint32_t bits) noexcept {
    if (bits == 8u) {
        return buf[sym_idx];
    }
    const std::size_t off = sym_idx * 2u;
    return static_cast<uint16_t>(
        static_cast<uint16_t>(buf[off]) |
        (static_cast<uint16_t>(buf[off + 1u]) << 8u));
}

void xor_sym(uint8_t* buf, std::size_t sym_idx, uint16_t val, uint32_t bits) noexcept {
    if (val == 0u) {
        return;
    }
    if (bits == 8u) {
        buf[sym_idx] = static_cast<uint8_t>(buf[sym_idx] ^ static_cast<uint8_t>(val));
        return;
    }
    const std::size_t off = sym_idx * 2u;
    buf[off]      = static_cast<uint8_t>(buf[off] ^ static_cast<uint8_t>(val & 0xFFu));
    buf[off + 1u] = static_cast<uint8_t>(buf[off + 1u] ^ static_cast<uint8_t>((val >> 8u) & 0xFFu));
}

uint16_t field_mul(uint16_t a, uint16_t b, uint32_t bits) noexcept {
    if (bits == 8u) {
        return gf8_mul_s(static_cast<uint8_t>(a), static_cast<uint8_t>(b));
    }
    return gf16_mul_s(a, b);
}

uint16_t field_inv(uint16_t a, uint32_t bits) noexcept {
    if (bits == 8u) {
        return gf8_inv_s(static_cast<uint8_t>(a));
    }
    return gf16_inv_s(a);
}

/* Entry (row, node) of the full physical (l + r) x n check matrix H over GF(2^8) or GF(2^16) */
uint16_t h_entry(const LrcPlan* plan, uint32_t row, uint32_t node) noexcept {
    if (row < plan->l) {
        if (node == plan->k + row) {
            return 1u;
        }
        if (node < plan->k) {
            const uint32_t s = plan->group_starts[row];
            if (node >= s && node < s + plan->group_sizes[row]) {
                return 1u;
            }
        }
        return 0u;
    }
    const uint32_t j = row - plan->l;
    if (node < plan->k) {
        return (plan->base_field_bits == 8u) ? static_cast<uint16_t>(plan->c8[j][node]) : plan->c16[j][node];
    }
    if (node == plan->k + plan->l + j) {
        return 1u;
    }
    return 0u;
}

uint32_t pmds_excess(const LrcPlan* plan, const uint32_t* nodes, uint32_t count) noexcept {
    uint32_t g_cnt[kMaxScalarGroups];
    std::memset(g_cnt, 0, static_cast<std::size_t>(plan->l) * sizeof(uint32_t));
    uint32_t glob = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t g = node_group_of(plan, nodes[i]);
        if (g < plan->l) {
            ++g_cnt[g];
        } else {
            ++glob;
        }
    }
    uint32_t delta = glob;
    for (uint32_t g = 0u; g < plan->l; ++g) {
        if (g_cnt[g] > 1u) {
            delta += (g_cnt[g] - 1u);
        }
    }
    return delta;
}

bool all_nodes_in_globals(const LrcPlan* plan, const uint32_t* nodes, uint32_t count) noexcept {
    for (uint32_t i = 0u; i < count; ++i) {
        if (nodes[i] < plan->k + plan->l) {
            return false;
        }
    }
    return count > 0u;
}

/* Compute full physical (l + r) syndrome buffers into syn_rows[0..l+r-1] across `shard_bytes`.
 * Returns true iff every syndrome byte is zero. */
inline bool is_zero_buf_u64(const uint8_t* p, std::size_t bytes) noexcept {
    std::size_t b = 0u;
    for (; b + 8u <= bytes; b += 8u) {
        uint64_t w = 0u;
        std::memcpy(&w, p + b, 8u);
        if (w != 0u) return false;
    }
    for (; b < bytes; ++b) {
        if (p[b] != 0u) return false;
    }
    return true;
}

bool compute_scalar_syndromes(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* shards,
    std::size_t           shard_bytes,
    uint8_t* const*       syn_rows) noexcept {
    const std::size_t strip_b = (plan->k <= 16u) ? 2048u : ((plan->k <= 32u) ? 1024u : 512u);
    const uint8_t* in_s[kLrcMaxNodes];
    uint8_t* glob_s[4];
    bool all_zero = true;

    if (plan->base_field_bits == 8u) {
        uint8_t mat[4 * 256];
        for (uint32_t j = 0u; j < plan->r; ++j) {
            std::memcpy(&mat[j * plan->k], plan->c8[j], plan->k);
        }
        for (std::size_t off = 0u; off < shard_bytes; off += strip_b) {
            const std::size_t len = (shard_bytes - off < strip_b) ? (shard_bytes - off) : strip_b;
            for (uint32_t g = 0u; g < plan->l; ++g) {
                const uint32_t s = plan->group_starts[g];
                const uint32_t sz = plan->group_sizes[g];
                in_s[0] = shards[plan->k + g] + off;
                for (uint32_t i = 0u; i < sz; ++i) in_s[1u + i] = shards[s + i] + off;
                kt.xor_multi_region(syn_rows[g] + off, in_s, static_cast<std::size_t>(sz) + 1u, len, false);
                if (all_zero && !is_zero_buf_u64(syn_rows[g] + off, len)) all_zero = false;
            }
            for (uint32_t d = 0u; d < plan->k; ++d) in_s[d] = shards[d] + off;
            for (uint32_t j = 0u; j < plan->r; ++j) glob_s[j] = syn_rows[plan->l + j] + off;
            kt.gf8_matvec(mat, plan->r, plan->k, in_s, glob_s, len, false);
            for (uint32_t j = 0u; j < plan->r; ++j) {
                kt.xor_acc(glob_s[j], shards[plan->k + plan->l + j] + off, len);
                if (all_zero && !is_zero_buf_u64(glob_s[j], len)) all_zero = false;
            }
        }
    } else {
        uint16_t mat[4 * 256];
        for (uint32_t j = 0u; j < plan->r; ++j) {
            std::memcpy(&mat[j * plan->k], plan->c16[j], static_cast<std::size_t>(plan->k) * sizeof(uint16_t));
        }
        for (std::size_t off = 0u; off < shard_bytes; off += strip_b) {
            const std::size_t len = (shard_bytes - off < strip_b) ? (shard_bytes - off) : strip_b;
            for (uint32_t g = 0u; g < plan->l; ++g) {
                const uint32_t s = plan->group_starts[g];
                const uint32_t sz = plan->group_sizes[g];
                in_s[0] = shards[plan->k + g] + off;
                for (uint32_t i = 0u; i < sz; ++i) in_s[1u + i] = shards[s + i] + off;
                kt.xor_multi_region(syn_rows[g] + off, in_s, static_cast<std::size_t>(sz) + 1u, len, false);
                if (all_zero && !is_zero_buf_u64(syn_rows[g] + off, len)) all_zero = false;
            }
            for (uint32_t d = 0u; d < plan->k; ++d) in_s[d] = shards[d] + off;
            for (uint32_t j = 0u; j < plan->r; ++j) glob_s[j] = syn_rows[plan->l + j] + off;
            kt.gf16_matvec(mat, plan->r, plan->k, in_s, glob_s, len, false);
            for (uint32_t j = 0u; j < plan->r; ++j) {
                kt.xor_acc(glob_s[j], shards[plan->k + plan->l + j] + off, len);
                if (all_zero && !is_zero_buf_u64(glob_s[j], len)) all_zero = false;
            }
        }
    }
    return all_zero;
}

/*
 * Extract up to `max_dim` (<= kMaxBasisDim) linearly independent syndrome column
 * vectors across ALL symbol lanes in a single pass over `0..num_syms-1`,
 * also returning the row-reduced echelon basis and pivot row indices for Generalized MK.
 */
LYNX_NOINLINE uint32_t extract_syndrome_basis_small8(
    uint8_t* const* syn_rows,
    uint32_t        m_rows,
    std::size_t     num_syms,
    uint32_t        bits,
    uint32_t        max_dim,
    uint16_t        out_basis[kMaxBasisDim][kMaxScalarSynRows]) noexcept {
    uint16_t echelon[kMaxBasisDim][8];
    uint32_t piv_row[kMaxBasisDim];
    if (max_dim > kMaxBasisDim) {
        max_dim = kMaxBasisDim;
    }
    if (max_dim > m_rows) {
        max_dim = m_rows;
    }

    uint32_t dim = 0u;
    uint16_t raw[8];
    uint16_t vec[8];

    for (std::size_t s = 0u; s < num_syms; ++s) {
        if (bits == 8u && (s & 7u) == 0u && s + 8u <= num_syms) {
            uint64_t w_or = 0u;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                uint64_t w = 0u;
                std::memcpy(&w, syn_rows[r] + s, 8u);
                w_or |= w;
            }
            if (w_or == 0u) {
                s += 7u;
                continue;
            }
        }
        uint16_t any_nz = 0u;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const uint16_t v = read_sym(syn_rows[r], s, bits);
            raw[r] = v;
            vec[r] = v;
            any_nz = static_cast<uint16_t>(any_nz | v);
        }
        if (any_nz == 0u) {
            continue;
        }
        for (uint32_t i = 0u; i < dim; ++i) {
            const uint16_t f = vec[piv_row[i]];
            if (f == 0u) {
                continue;
            }
            for (uint32_t r = 0u; r < m_rows; ++r) {
                if (echelon[i][r] != 0u) {
                    vec[r] = static_cast<uint16_t>(vec[r] ^ field_mul(f, echelon[i][r], bits));
                }
            }
        }
        uint32_t pr = m_rows;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            if (vec[r] != 0u) {
                pr = r;
                break;
            }
        }
        if (pr == m_rows) {
            continue;
        }
        const uint16_t inv_p = field_inv(vec[pr], bits);
        for (uint32_t r = 0u; r < m_rows; ++r) {
            out_basis[dim][r] = raw[r];
            echelon[dim][r]   = (vec[r] != 0u) ? field_mul(vec[r], inv_p, bits) : 0u;
        }
        piv_row[dim] = pr;
        ++dim;
        if (dim == max_dim) {
            break;
        }
    }
    return dim;
}

LYNX_NOINLINE uint32_t extract_syndrome_basis_echelon(
    uint8_t* const* syn_rows,
    uint32_t        m_rows,
    std::size_t     num_syms,
    uint32_t        bits,
    uint32_t        max_dim,
    uint16_t        out_basis[kMaxBasisDim][kMaxScalarSynRows],
    uint16_t        out_echelon[kMaxBasisDim][kMaxScalarSynRows],
    uint32_t        out_piv_row[kMaxBasisDim],
    const uint8_t*  ws_syn_base = nullptr,
    std::size_t     ws_stride   = 0u) noexcept {
    if (max_dim > kMaxBasisDim) {
        max_dim = kMaxBasisDim;
    }
    if (max_dim > m_rows) {
        max_dim = m_rows;
    }

    uint32_t dim = 0u;
    uint16_t raw[kMaxScalarSynRows];
    uint16_t vec[kMaxScalarSynRows];
    const uint8_t* rptrs[kMaxScalarSynRows];
    for (uint32_t r = 0u; r < m_rows; ++r) {
        rptrs[r] = (syn_rows != nullptr) ? syn_rows[r] : (ws_syn_base + static_cast<std::size_t>(r) * ws_stride);
    }
    const std::size_t sym_b = (bits == 8u) ? 1u : 2u;
    const std::size_t syms_per_u64 = (bits == 8u) ? 8u : 4u;

    for (std::size_t s = 0u; s < num_syms; ++s) {
        if ((s & (syms_per_u64 - 1u)) == 0u && s + syms_per_u64 <= num_syms) {
            const std::size_t boff = s * sym_b;
            uint64_t w_or = 0u;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                uint64_t w = 0u;
                std::memcpy(&w, rptrs[r] + boff, 8u);
                w_or |= w;
            }
            if (w_or == 0u) {
                s += (syms_per_u64 - 1u);
                continue;
            }
        }
        uint16_t any_nz = 0u;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const uint16_t v = read_sym(rptrs[r], s, bits);
            raw[r] = v;
            vec[r] = v;
            any_nz = static_cast<uint16_t>(any_nz | v);
        }
        if (any_nz == 0u) {
            continue;
        }
        for (uint32_t i = 0u; i < dim; ++i) {
            const uint16_t f = vec[out_piv_row[i]];
            if (f == 0u) {
                continue;
            }
            for (uint32_t r = 0u; r < m_rows; ++r) {
                if (out_echelon[i][r] != 0u) {
                    vec[r] = static_cast<uint16_t>(vec[r] ^ field_mul(f, out_echelon[i][r], bits));
                }
            }
        }
        uint32_t pr = m_rows;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            if (vec[r] != 0u) {
                pr = r;
                break;
            }
        }
        if (pr == m_rows) {
            continue;
        }
        const uint16_t inv_p = field_inv(vec[pr], bits);
        for (uint32_t r = 0u; r < m_rows; ++r) {
            out_basis[dim][r]   = raw[r];
            out_echelon[dim][r] = (vec[r] != 0u) ? field_mul(vec[r], inv_p, bits) : 0u;
        }
        out_piv_row[dim] = pr;
        ++dim;
        if (dim == max_dim) {
            break;
        }
    }
    return dim;
}


/* Form deterministic Vandermonde combination sum_{t=0}^{dim-1} x^t * basis[t] (x >= 1) */
void build_vandermonde_probe(
    const uint16_t basis[kMaxBasisDim][kMaxScalarSynRows],
    uint32_t       dim,
    uint32_t       m_rows,
    uint32_t       bits,
    uint16_t       x_val,
    uint16_t       out_vec[kMaxScalarSynRows]) noexcept {
    if (dim == 1u) {
        std::memcpy(out_vec, basis[0], static_cast<std::size_t>(m_rows) * sizeof(uint16_t));
        return;
    }
    std::memset(out_vec, 0, static_cast<std::size_t>(m_rows) * sizeof(uint16_t));
    uint16_t xp = 1u;
    for (uint32_t t = 0u; t < dim; ++t) {
        for (uint32_t r = 0u; r < m_rows; ++r) {
            if (basis[t][r] != 0u) {
                out_vec[r] = static_cast<uint16_t>(out_vec[r] ^ field_mul(xp, basis[t][r], bits));
            }
        }
        xp = field_mul(xp, x_val, bits);
    }
}

/*
 * Check if candidate support `cand[0..m-1]` (1 <= m <= l + r <= 132, combining erasures + errors)
 * has full column rank `m` in H and solves ALL `num_syms` symbol lanes with ZERO residual syndrome
 * across all `l + r` rows. Uses exact LRC group-pivot Schur-complement reduction onto the
 * d_ex = Delta(cand) <= r <= 4 global system (no 24-node cap, < 3 KiB stack!).
 */
bool solve_p308_w3_linear_basis(
    const LrcPlan* plan,
    const uint32_t cand[3],
    const uint16_t syn_basis[kMaxBasisDim][kMaxScalarSynRows],
    uint32_t       basis_dim,
    uint8_t        out_coeff[3][6],
    uint32_t       out_nz[8],
    uint32_t*      out_aw) noexcept {
    if (plan->l != 2u || plan->r != 4u || plan->base_field_bits != 8u || basis_dim == 0u) {
        return false;
    }
    bool seen[kLrcMaxNodes]{};
    uint32_t grp_act[2] = {UINT32_MAX, UINT32_MAX};
    uint32_t act_g[2] = {0u, 0u};
    uint32_t act_piv_node[2] = {0u, 0u};
    uint32_t act_cnt = 0u;
    uint32_t ex_node[3] = {0u, 0u, 0u};
    uint32_t ex_act_idx[3] = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
    uint32_t ex_cnt = 0u;
    bool is_piv[3] = {false, false, false};
    uint32_t slot_idx[3] = {0u, 0u, 0u};

    for (uint32_t c = 0u; c < 3u; ++c) {
        const uint32_t nd = cand[c];
        if (nd >= plan->n || seen[nd]) {
            return false;
        }
        seen[nd] = true;
        const uint32_t g = node_group_of(plan, nd);
        if (g < 2u) {
            if (grp_act[g] == UINT32_MAX) {
                grp_act[g]            = act_cnt;
                act_g[act_cnt]        = g;
                act_piv_node[act_cnt] = nd;
                is_piv[c]             = true;
                slot_idx[c]           = act_cnt;
                ++act_cnt;
            } else {
                ex_node[ex_cnt]    = nd;
                ex_act_idx[ex_cnt] = grp_act[g];
                is_piv[c]          = false;
                slot_idx[c]        = ex_cnt;
                ++ex_cnt;
            }
        } else {
            ex_node[ex_cnt]    = nd;
            ex_act_idx[ex_cnt] = UINT32_MAX;
            is_piv[c]          = false;
            slot_idx[c]        = ex_cnt;
            ++ex_cnt;
        }
    }

    uint32_t inact_g[2] = {0u, 0u};
    uint32_t inact_cnt = 0u;
    for (uint32_t g = 0u; g < 2u; ++g) {
        if (grp_act[g] == UINT32_MAX) {
            inact_g[inact_cnt++] = g;
        }
    }

    uint8_t act_glob[4][2]{};
    for (uint32_t j = 0u; j < 4u; ++j) {
        for (uint32_t ai = 0u; ai < act_cnt; ++ai) {
            act_glob[j][ai] = static_cast<uint8_t>(h_entry(plan, 2u + j, act_piv_node[ai]));
        }
    }

    uint8_t a_red[4][3]{};
    for (uint32_t k = 0u; k < ex_cnt; ++k) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint8_t v = static_cast<uint8_t>(h_entry(plan, 2u + j, ex_node[k]));
            if (ex_act_idx[k] != UINT32_MAX) {
                v = static_cast<uint8_t>(v ^ act_glob[j][ex_act_idx[k]]);
            }
            a_red[j][k] = v;
        }
    }

    uint32_t sel_g[4] = {0u, 1u, 2u, 3u};
    uint8_t inv_ex[9]{};
    if (ex_cnt > 0u) {
        uint8_t a_work[4][3];
        uint32_t row_id[4] = {0u, 1u, 2u, 3u};
        for (uint32_t j = 0u; j < 4u; ++j) {
            for (uint32_t k = 0u; k < ex_cnt; ++k) {
                a_work[j][k] = a_red[j][k];
            }
        }
        for (uint32_t col = 0u; col < ex_cnt; ++col) {
            uint32_t piv = col;
            while (piv < 4u && a_work[piv][col] == 0u) {
                ++piv;
            }
            if (piv == 4u) {
                return false;
            }
            if (piv != col) {
                const uint32_t tr = row_id[col];
                row_id[col]       = row_id[piv];
                row_id[piv]       = tr;
                for (uint32_t cc = col; cc < ex_cnt; ++cc) {
                    const uint8_t tv = a_work[col][cc];
                    a_work[col][cc]  = a_work[piv][cc];
                    a_work[piv][cc]  = tv;
                }
            }
            const uint8_t iv = gf8_inv_s(a_work[col][col]);
            for (uint32_t j = col + 1u; j < 4u; ++j) {
                if (a_work[j][col] == 0u) {
                    continue;
                }
                const uint8_t f = gf8_mul_s(a_work[j][col], iv);
                for (uint32_t cc = col; cc < ex_cnt; ++cc) {
                    if (a_work[col][cc] != 0u) {
                        a_work[j][cc] = static_cast<uint8_t>(a_work[j][cc] ^ gf8_mul_s(f, a_work[col][cc]));
                    }
                }
            }
            sel_g[col] = row_id[col];
        }
        uint8_t sq8[9];
        for (uint32_t a = 0u; a < ex_cnt; ++a) {
            for (uint32_t b = 0u; b < ex_cnt; ++b) {
                sq8[a * ex_cnt + b] = a_red[sel_g[a]][b];
            }
        }
        if (!mat_inv_gf8(sq8, inv_ex, ex_cnt)) {
            return false;
        }
    }

    /* Complete F_{2^8} basis check: necessary and sufficient across all shard_bytes columns! */
    for (uint32_t b = 0u; b < basis_dim; ++b) {
        for (uint32_t ii = 0u; ii < inact_cnt; ++ii) {
            if (syn_basis[b][inact_g[ii]] != 0u) {
                return false;
            }
        }
        uint8_t g_rhs[4];
        for (uint32_t j = 0u; j < 4u; ++j) {
            g_rhs[j] = static_cast<uint8_t>(syn_basis[b][2u + j]);
        }
        for (uint32_t ai = 0u; ai < act_cnt; ++ai) {
            const uint8_t sv = static_cast<uint8_t>(syn_basis[b][act_g[ai]]);
            if (sv == 0u) {
                continue;
            }
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (act_glob[j][ai] != 0u) {
                    g_rhs[j] = static_cast<uint8_t>(g_rhs[j] ^ gf8_mul_s(act_glob[j][ai], sv));
                }
            }
        }
        if (ex_cnt == 0u) {
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (g_rhs[j] != 0u) {
                    return false;
                }
            }
        } else {
            uint8_t ex_err[3];
            for (uint32_t k = 0u; k < ex_cnt; ++k) {
                uint8_t acc = 0u;
                for (uint32_t a = 0u; a < ex_cnt; ++a) {
                    const uint8_t coeff = inv_ex[k * ex_cnt + a];
                    const uint8_t rv    = g_rhs[sel_g[a]];
                    if (coeff != 0u && rv != 0u) {
                        acc = static_cast<uint8_t>(acc ^ gf8_mul_s(coeff, rv));
                    }
                }
                ex_err[k] = acc;
            }
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint8_t pred = 0u;
                for (uint32_t k = 0u; k < ex_cnt; ++k) {
                    if (a_red[j][k] != 0u && ex_err[k] != 0u) {
                        pred = static_cast<uint8_t>(pred ^ gf8_mul_s(a_red[j][k], ex_err[k]));
                    }
                }
                if (pred != g_rhs[j]) {
                    return false;
                }
            }
        }
    }

    uint8_t rhs_c[4][6]{};
    for (uint32_t j = 0u; j < 4u; ++j) {
        rhs_c[j][2u + j] = 1u;
        for (uint32_t ai = 0u; ai < act_cnt; ++ai) {
            rhs_c[j][act_g[ai]] = static_cast<uint8_t>(rhs_c[j][act_g[ai]] ^ act_glob[j][ai]);
        }
    }

    uint8_t ex_c[3][6]{};
    for (uint32_t k = 0u; k < ex_cnt; ++k) {
        for (uint32_t a = 0u; a < ex_cnt; ++a) {
            const uint8_t coeff = inv_ex[k * ex_cnt + a];
            if (coeff == 0u) {
                continue;
            }
            const uint32_t sg = sel_g[a];
            for (uint32_t r = 0u; r < 6u; ++r) {
                if (rhs_c[sg][r] != 0u) {
                    ex_c[k][r] = static_cast<uint8_t>(ex_c[k][r] ^ gf8_mul_s(coeff, rhs_c[sg][r]));
                }
            }
        }
    }

    uint8_t piv_c[2][6]{};
    for (uint32_t ai = 0u; ai < act_cnt; ++ai) {
        piv_c[ai][act_g[ai]] = 1u;
        for (uint32_t k = 0u; k < ex_cnt; ++k) {
            if (ex_act_idx[k] == ai) {
                for (uint32_t r = 0u; r < 6u; ++r) {
                    piv_c[ai][r] = static_cast<uint8_t>(piv_c[ai][r] ^ ex_c[k][r]);
                }
            }
        }
    }

    uint32_t nz_cnt = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        out_nz[i] = 0u;
    }
    for (uint32_t c = 0u; c < 3u; ++c) {
        const uint8_t* src_c = is_piv[c] ? piv_c[slot_idx[c]] : ex_c[slot_idx[c]];
        for (uint32_t r = 0u; r < 6u; ++r) {
            out_coeff[c][r] = src_c[r];
        }
        bool any_nz = false;
        for (uint32_t b = 0u; b < basis_dim; ++b) {
            uint8_t val = 0u;
            for (uint32_t r = 0u; r < 6u; ++r) {
                if (src_c[r] != 0u && syn_basis[b][r] != 0u) {
                    val = static_cast<uint8_t>(val ^ gf8_mul_s(src_c[r], static_cast<uint8_t>(syn_basis[b][r])));
                }
            }
            if (val != 0u) {
                any_nz = true;
                break;
            }
        }
        if (any_nz) {
            out_nz[nz_cnt++] = cand[c];
        }
    }
    for (uint32_t i = 1u; i < nz_cnt; ++i) {
        const uint32_t key = out_nz[i];
        uint32_t j = i;
        while (j > 0u && out_nz[j - 1u] > key) {
            out_nz[j] = out_nz[j - 1u];
            --j;
        }
        out_nz[j] = key;
    }
    *out_aw = nz_cnt;
    return true;
}

LYNX_NOINLINE void apply_verified_scalar_support(
    const LrcPlan*  plan,
    uint8_t* const* syn_rows,
    uint8_t* const* staged_bufs,
    uint8_t*        ws_base,
    std::size_t     ws_stride,
    std::size_t     num_syms,
    uint32_t        bits,
    const uint8_t*  act_g,
    const uint16_t* act_piv_node,
    uint32_t        act_cnt,
    const uint32_t* ex_node,
    const uint32_t* ex_act_idx,
    uint32_t        ex_cnt,
    const uint32_t* sel_g,
    const uint16_t* inv_ex,
    const bool*     is_erased,
    uint32_t        out_nz_err_nodes[8],
    uint32_t*       out_nz_err_cnt) noexcept {
    const auto syn_row_at = [&](uint32_t r) noexcept -> uint8_t* {
        return (syn_rows != nullptr)
            ? syn_rows[r]
            : (ws_base + static_cast<std::size_t>(plan->n + r) * ws_stride);
    };
    const auto staged_buf_at = [&](uint32_t nd) noexcept -> uint8_t* {
        return (staged_bufs != nullptr)
            ? staged_bufs[nd]
            : (ws_base + static_cast<std::size_t>(nd) * ws_stride);
    };
    uint16_t piv_err[kMaxScalarGroups];
    uint16_t piv_any[kMaxScalarGroups]{};
    uint16_t ex_any[4]{};
    for (std::size_t s = 0u; s < num_syms; ++s) {
        uint16_t any_nz = 0u;
        for (uint32_t ai = 0u; ai < act_cnt; ++ai) {
            const uint16_t sv = read_sym(syn_row_at(act_g[ai]), s, bits);
            piv_err[ai] = sv;
            any_nz = static_cast<uint16_t>(any_nz | sv);
        }
        uint16_t g_rhs[4];
        for (uint32_t j = 0u; j < plan->r; ++j) {
            const uint16_t gv = read_sym(syn_row_at(plan->l + j), s, bits);
            g_rhs[j] = gv;
            any_nz = static_cast<uint16_t>(any_nz | gv);
        }
        if (any_nz == 0u) {
            continue;
        }
        if (ex_cnt > 0u) {
            for (uint32_t ai = 0u; ai < act_cnt; ++ai) {
                const uint16_t sv = piv_err[ai];
                if (sv == 0u) {
                    continue;
                }
                for (uint32_t j = 0u; j < plan->r; ++j) {
                    const uint16_t ag = h_entry(plan, plan->l + j, act_piv_node[ai]);
                    if (ag != 0u) {
                        g_rhs[j] = static_cast<uint16_t>(g_rhs[j] ^ field_mul(ag, sv, bits));
                    }
                }
            }
            for (uint32_t k = 0u; k < ex_cnt; ++k) {
                uint16_t acc = 0u;
                for (uint32_t a = 0u; a < ex_cnt; ++a) {
                    const uint16_t coeff = inv_ex[k * ex_cnt + a];
                    const uint16_t rv    = g_rhs[sel_g[a]];
                    if (coeff != 0u && rv != 0u) {
                        acc = static_cast<uint16_t>(acc ^ field_mul(coeff, rv, bits));
                    }
                }
                xor_sym(staged_buf_at(ex_node[k]), s, acc, bits);
                ex_any[k] = static_cast<uint16_t>(ex_any[k] | acc);
                if (ex_act_idx[k] != UINT32_MAX) {
                    piv_err[ex_act_idx[k]] = static_cast<uint16_t>(piv_err[ex_act_idx[k]] ^ acc);
                }
            }
        }
        for (uint32_t ai = 0u; ai < act_cnt; ++ai) {
            xor_sym(staged_buf_at(act_piv_node[ai]), s, piv_err[ai], bits);
            piv_any[ai] = static_cast<uint16_t>(piv_any[ai] | piv_err[ai]);
        }
    }
    if (out_nz_err_cnt != nullptr) {
        uint32_t nz_cnt = 0u;
        for (uint32_t k = 0u; k < ex_cnt; ++k) {
            const uint32_t nd = ex_node[k];
            if (ex_any[k] != 0u && (is_erased == nullptr || !is_erased[nd])) {
                if (out_nz_err_nodes != nullptr && nz_cnt < 8u) {
                    out_nz_err_nodes[nz_cnt] = nd;
                }
                ++nz_cnt;
            }
        }
        for (uint32_t ai = 0u; ai < act_cnt; ++ai) {
            const uint32_t nd = act_piv_node[ai];
            if (piv_any[ai] != 0u && (is_erased == nullptr || !is_erased[nd])) {
                if (out_nz_err_nodes != nullptr && nz_cnt < 8u) {
                    out_nz_err_nodes[nz_cnt] = nd;
                }
                ++nz_cnt;
            }
        }
        if (out_nz_err_nodes != nullptr) {
            const uint32_t sort_len = (nz_cnt <= 8u) ? nz_cnt : 8u;
            for (uint32_t i = 1u; i < sort_len; ++i) {
                const uint32_t key = out_nz_err_nodes[i];
                uint32_t j = i;
                while (j > 0u && out_nz_err_nodes[j - 1u] > key) {
                    out_nz_err_nodes[j] = out_nz_err_nodes[j - 1u];
                    --j;
                }
                out_nz_err_nodes[j] = key;
            }
        }
        *out_nz_err_cnt = nz_cnt;
    }
}

LYNX_NOINLINE bool verify_and_solve_support_simd8(
    const LrcPlan*     plan,
    const KernelTable& kt,
    uint8_t* const*    syn_rows,
    uint8_t* const*    staged_bufs,
    uint8_t*           ws_base,
    std::size_t        ws_stride,
    std::size_t        shard_bytes,
    bool               apply_to_staged,
    const uint8_t*     inact_g,
    uint32_t           inact_cnt,
    const uint8_t*     act_g,
    const uint16_t*    act_piv_node,
    uint32_t           act_cnt,
    const uint32_t*    ex_node,
    const uint32_t*    ex_act_idx,
    uint32_t           ex_cnt,
    const uint16_t     a_red[4][4],
    const uint32_t     sel_g[4],
    const uint16_t     inv_ex[16],
    const bool*        is_erased,
    uint32_t           out_nz_err_nodes[8],
    uint32_t*          out_nz_err_cnt) noexcept {
    const auto syn_row_at = [&](uint32_t r) noexcept -> uint8_t* {
        return (syn_rows != nullptr)
            ? syn_rows[r]
            : (ws_base + static_cast<std::size_t>(plan->n + r) * ws_stride);
    };
    const auto staged_buf_at = [&](uint32_t nd) noexcept -> uint8_t* {
        return (staged_bufs != nullptr)
            ? staged_bufs[nd]
            : (ws_base + static_cast<std::size_t>(nd) * ws_stride);
    };

    /* 1. Inactive local syndrome rows must be identically zero */
    for (uint32_t ii = 0u; ii < inact_cnt; ++ii) {
        if (!is_zero_buf_u64(syn_row_at(inact_g[ii]), shard_bytes)) {
            return false;
        }
    }

    const uint32_t n_srcs = act_cnt + plan->r;
    if (n_srcs > kMaxScalarSynRows) {
        return false;
    }
    const uint8_t* syn_srcs_base[kMaxScalarSynRows];
    for (uint32_t ai = 0u; ai < act_cnt; ++ai) {
        syn_srcs_base[ai] = syn_row_at(act_g[ai]);
    }
    for (uint32_t j = 0u; j < plan->r; ++j) {
        syn_srcs_base[act_cnt + j] = syn_row_at(plan->l + j);
    }

    uint8_t g_rhs_c[4][kMaxScalarSynRows]{};
    for (uint32_t j = 0u; j < plan->r; ++j) {
        for (uint32_t ai = 0u; ai < act_cnt; ++ai) {
            g_rhs_c[j][ai] = static_cast<uint8_t>(h_entry(plan, plan->l + j, act_piv_node[ai]));
        }
        g_rhs_c[j][act_cnt + j] = 1u;
    }

    uint8_t ex_c[4][kMaxScalarSynRows]{};
    for (uint32_t k = 0u; k < ex_cnt; ++k) {
        for (uint32_t a = 0u; a < ex_cnt; ++a) {
            const uint8_t cf = static_cast<uint8_t>(inv_ex[k * ex_cnt + a]);
            if (cf == 0u) continue;
            const uint32_t sj = sel_g[a];
            for (uint32_t s = 0u; s < n_srcs; ++s) {
                if (g_rhs_c[sj][s] != 0u) {
                    ex_c[k][s] = static_cast<uint8_t>(ex_c[k][s] ^ gf8_mul_s(cf, g_rhs_c[sj][s]));
                }
            }
        }
    }

    uint8_t res_c[4][kMaxScalarSynRows]{};
    uint32_t res_cnt = 0u;
    for (uint32_t j = 0u; j < plan->r; ++j) {
        bool any_c = false;
        for (uint32_t s = 0u; s < n_srcs; ++s) {
            uint8_t v = g_rhs_c[j][s];
            for (uint32_t k = 0u; k < ex_cnt; ++k) {
                const uint8_t ar = static_cast<uint8_t>(a_red[j][k]);
                if (ar != 0u && ex_c[k][s] != 0u) {
                    v = static_cast<uint8_t>(v ^ gf8_mul_s(ar, ex_c[k][s]));
                }
            }
            res_c[res_cnt][s] = v;
            if (v != 0u) any_c = true;
        }
        if (any_c) {
            ++res_cnt;
        }
    }

    static constexpr std::size_t kStrip = 2048u;
    alignas(64) uint8_t tmp_buf[kStrip];
    const uint8_t* strip_ptrs[kMaxScalarSynRows];

    /* 2. Pass 1: Verify zero global residual across all strips BEFORE mutating staged_bufs */
    if (res_cnt > 0u) {
        for (std::size_t off = 0u; off < shard_bytes; off += kStrip) {
            const std::size_t len = (shard_bytes - off < kStrip) ? (shard_bytes - off) : kStrip;
            for (uint32_t s = 0u; s < n_srcs; ++s) {
                strip_ptrs[s] = syn_srcs_base[s] + off;
            }
            for (uint32_t rc = 0u; rc < res_cnt; ++rc) {
                kt.gf8_lincomb(tmp_buf, strip_ptrs, res_c[rc], n_srcs, len, false);
                if (!is_zero_buf_u64(tmp_buf, len)) {
                    return false;
                }
            }
        }
    }

    if (!apply_to_staged) {
        return true;
    }

    /* 3. Pass 2: Apply verified error/erasure solution via SIMD gf8_lincomb + xor_acc */
    bool ex_nz[4] = {false, false, false, false};
    for (uint32_t k = 0u; k < ex_cnt; ++k) {
        uint8_t* dst_nd = staged_buf_at(ex_node[k]);
        for (std::size_t off = 0u; off < shard_bytes; off += kStrip) {
            const std::size_t len = (shard_bytes - off < kStrip) ? (shard_bytes - off) : kStrip;
            for (uint32_t s = 0u; s < n_srcs; ++s) strip_ptrs[s] = syn_srcs_base[s] + off;
            kt.gf8_lincomb(tmp_buf, strip_ptrs, ex_c[k], n_srcs, len, false);
            if (!ex_nz[k] && !is_zero_buf_u64(tmp_buf, len)) ex_nz[k] = true;
            kt.xor_acc(dst_nd + off, tmp_buf, len);
        }
    }

    bool piv_nz[kMaxScalarGroups]{};
    for (uint32_t ai = 0u; ai < act_cnt; ++ai) {
        uint8_t piv_c[kMaxScalarSynRows]{};
        piv_c[ai] = 1u;
        bool has_ex_in_grp = false;
        for (uint32_t k = 0u; k < ex_cnt; ++k) {
            if (ex_act_idx[k] == ai) {
                has_ex_in_grp = true;
                for (uint32_t s = 0u; s < n_srcs; ++s) {
                    piv_c[s] = static_cast<uint8_t>(piv_c[s] ^ ex_c[k][s]);
                }
            }
        }
        uint8_t* dst_nd = staged_buf_at(act_piv_node[ai]);
        if (!has_ex_in_grp) {
            const uint8_t* srow = syn_srcs_base[ai];
            piv_nz[ai] = !is_zero_buf_u64(srow, shard_bytes);
            if (piv_nz[ai]) {
                kt.xor_acc(dst_nd, srow, shard_bytes);
            }
        } else {
            for (std::size_t off = 0u; off < shard_bytes; off += kStrip) {
                const std::size_t len = (shard_bytes - off < kStrip) ? (shard_bytes - off) : kStrip;
                for (uint32_t s = 0u; s < n_srcs; ++s) strip_ptrs[s] = syn_srcs_base[s] + off;
                kt.gf8_lincomb(tmp_buf, strip_ptrs, piv_c, n_srcs, len, false);
                if (!piv_nz[ai] && !is_zero_buf_u64(tmp_buf, len)) piv_nz[ai] = true;
                kt.xor_acc(dst_nd + off, tmp_buf, len);
            }
        }
    }

    if (out_nz_err_cnt != nullptr) {
        uint32_t nz_cnt = 0u;
        for (uint32_t k = 0u; k < ex_cnt; ++k) {
            const uint32_t nd = ex_node[k];
            if (ex_nz[k] && (is_erased == nullptr || !is_erased[nd])) {
                if (out_nz_err_nodes != nullptr && nz_cnt < 8u) out_nz_err_nodes[nz_cnt] = nd;
                ++nz_cnt;
            }
        }
        for (uint32_t ai = 0u; ai < act_cnt; ++ai) {
            const uint32_t nd = act_piv_node[ai];
            if (piv_nz[ai] && (is_erased == nullptr || !is_erased[nd])) {
                if (out_nz_err_nodes != nullptr && nz_cnt < 8u) out_nz_err_nodes[nz_cnt] = nd;
                ++nz_cnt;
            }
        }
        if (out_nz_err_nodes != nullptr) {
            const uint32_t sort_len = (nz_cnt <= 8u) ? nz_cnt : 8u;
            for (uint32_t i = 1u; i < sort_len; ++i) {
                const uint32_t key = out_nz_err_nodes[i];
                uint32_t j = i;
                while (j > 0u && out_nz_err_nodes[j - 1u] > key) {
                    out_nz_err_nodes[j] = out_nz_err_nodes[j - 1u];
                    --j;
                }
                out_nz_err_nodes[j] = key;
            }
        }
        *out_nz_err_cnt = nz_cnt;
    }
    return true;
}

bool verify_and_solve_support(
    const LrcPlan*  plan,
    const uint32_t* cand,
    uint32_t        m,
    uint8_t* const* syn_rows,
    uint8_t* const* staged_bufs,
    std::size_t     shard_bytes,
    bool            apply_to_staged,
    const uint16_t  (*syn_basis)[kMaxScalarSynRows] = nullptr,
    uint32_t        basis_dim                       = 0u,
    const bool*     is_erased                       = nullptr,
    uint32_t        out_nz_err_nodes[8]             = nullptr,
    uint32_t*          out_nz_err_cnt               = nullptr,
    uint8_t*           ws_base                      = nullptr,
    std::size_t        ws_stride                    = 0u,
    const KernelTable* kt                           = nullptr) noexcept {
    const auto syn_row_at = [&](uint32_t r) noexcept -> uint8_t* {
        return (syn_rows != nullptr)
            ? syn_rows[r]
            : (ws_base + static_cast<std::size_t>(plan->n + r) * ws_stride);
    };
    const uint32_t m_rows = plan->l + plan->r;
    const uint32_t bits   = plan->base_field_bits;
    if (m == 0u || m > m_rows || m_rows > kMaxScalarSynRows ||
        plan->l > kMaxScalarGroups || plan->r == 0u || plan->r > 4u) {
        return false;
    }

    /* Partition cand[0..m-1] into 1 local pivot per active group + ex_cnt = Delta(cand) <= r excess nodes */
    uint64_t seen_bits[4]{};
    uint8_t grp_act[kMaxScalarGroups];
    for (uint32_t g = 0u; g < plan->l; ++g) {
        grp_act[g] = 0xFFu;
    }
    uint8_t  act_g[kMaxScalarGroups];
    uint16_t act_piv_node[kMaxScalarGroups];
    uint32_t act_cnt = 0u;

    uint32_t ex_node[4];
    uint32_t ex_act_idx[4];
    uint32_t ex_cnt = 0u;

    for (uint32_t c = 0u; c < m; ++c) {
        const uint32_t nd = cand[c];
        if (nd >= plan->n) {
            return false;
        }
        const uint64_t nd_mask = UINT64_C(1) << (nd & 63u);
        if ((seen_bits[nd >> 6u] & nd_mask) != 0u) {
            return false;
        }
        seen_bits[nd >> 6u] |= nd_mask;
        const uint32_t g = node_group_of(plan, nd);
        if (g < plan->l) {
            if (grp_act[g] == 0xFFu) {
                grp_act[g]            = static_cast<uint8_t>(act_cnt);
                act_g[act_cnt]        = static_cast<uint8_t>(g);
                act_piv_node[act_cnt] = static_cast<uint16_t>(nd);
                ++act_cnt;
            } else {
                if (ex_cnt >= plan->r) {
                    return false;
                }
                ex_node[ex_cnt]    = nd;
                ex_act_idx[ex_cnt] = grp_act[g];
                ++ex_cnt;
            }
        } else {
            if (ex_cnt >= plan->r) {
                return false;
            }
            ex_node[ex_cnt]    = nd;
            ex_act_idx[ex_cnt] = UINT32_MAX;
            ++ex_cnt;
        }
    }

    uint8_t inact_g[kMaxScalarGroups];
    uint32_t inact_cnt = 0u;
    for (uint32_t g = 0u; g < plan->l; ++g) {
        if (grp_act[g] == 0xFFu) {
            inact_g[inact_cnt++] = static_cast<uint8_t>(g);
        }
    }

    const auto act_glob_at = [&](uint32_t j, uint32_t ai) noexcept -> uint16_t {
        return h_entry(plan, plan->l + j, act_piv_node[ai]);
    };

    uint16_t a_red[4][4]{};
    for (uint32_t k = 0u; k < ex_cnt; ++k) {
        for (uint32_t j = 0u; j < plan->r; ++j) {
            uint16_t v = h_entry(plan, plan->l + j, ex_node[k]);
            if (ex_act_idx[k] != UINT32_MAX) {
                v = static_cast<uint16_t>(v ^ act_glob_at(j, ex_act_idx[k]));
            }
            a_red[j][k] = v;
        }
    }

    /* Select ex_cnt <= r <= 4 independent global rows and invert the ex_cnt x ex_cnt reduced matrix */
    uint32_t sel_g[4] = {0u, 1u, 2u, 3u};
    uint16_t inv_ex[16]{};
    if (ex_cnt > 0u) {
        uint16_t a_work[4][4];
        uint32_t row_id[4] = {0u, 1u, 2u, 3u};
        for (uint32_t j = 0u; j < plan->r; ++j) {
            for (uint32_t k = 0u; k < ex_cnt; ++k) {
                a_work[j][k] = a_red[j][k];
            }
        }
        for (uint32_t col = 0u; col < ex_cnt; ++col) {
            uint32_t piv = col;
            while (piv < plan->r && a_work[piv][col] == 0u) {
                ++piv;
            }
            if (piv == plan->r) {
                return false;
            }
            if (piv != col) {
                const uint32_t tr = row_id[col];
                row_id[col]       = row_id[piv];
                row_id[piv]       = tr;
                for (uint32_t c = col; c < ex_cnt; ++c) {
                    const uint16_t tv = a_work[col][c];
                    a_work[col][c]    = a_work[piv][c];
                    a_work[piv][c]    = tv;
                }
            }
            const uint16_t iv = field_inv(a_work[col][col], bits);
            for (uint32_t j = col + 1u; j < plan->r; ++j) {
                if (a_work[j][col] == 0u) {
                    continue;
                }
                const uint16_t f = field_mul(a_work[j][col], iv, bits);
                for (uint32_t c = col; c < ex_cnt; ++c) {
                    if (a_work[col][c] != 0u) {
                        a_work[j][c] = static_cast<uint16_t>(a_work[j][c] ^ field_mul(f, a_work[col][c], bits));
                    }
                }
            }
            sel_g[col] = row_id[col];
        }

        if (bits == 8u) {
            uint8_t sq8[16], iv8[16];
            for (uint32_t a = 0u; a < ex_cnt; ++a) {
                for (uint32_t b = 0u; b < ex_cnt; ++b) {
                    sq8[a * ex_cnt + b] = static_cast<uint8_t>(a_red[sel_g[a]][b]);
                }
            }
            if (!mat_inv_gf8(sq8, iv8, ex_cnt)) {
                return false;
            }
            for (uint32_t i = 0u; i < ex_cnt * ex_cnt; ++i) {
                inv_ex[i] = iv8[i];
            }
        } else {
            uint16_t sq16[16];
            for (uint32_t a = 0u; a < ex_cnt; ++a) {
                for (uint32_t b = 0u; b < ex_cnt; ++b) {
                    sq16[a * ex_cnt + b] = a_red[sel_g[a]][b];
                }
            }
            if (!mat_inv_gf16(sq16, inv_ex, ex_cnt)) {
                return false;
            }
        }
    }

    /* Fast O(basis_dim) complete syndrome-basis precheck BEFORE touching full payload lanes! */
    if (syn_basis != nullptr && basis_dim > 0u) {
        for (uint32_t b = 0u; b < basis_dim; ++b) {
            for (uint32_t ii = 0u; ii < inact_cnt; ++ii) {
                if (syn_basis[b][inact_g[ii]] != 0u) {
                    return false;
                }
            }
            uint16_t g_rhs[4];
            for (uint32_t j = 0u; j < plan->r; ++j) {
                g_rhs[j] = syn_basis[b][plan->l + j];
            }
            for (uint32_t ai = 0u; ai < act_cnt; ++ai) {
                const uint16_t sv = syn_basis[b][act_g[ai]];
                if (sv == 0u) {
                    continue;
                }
                for (uint32_t j = 0u; j < plan->r; ++j) {
                    const uint16_t ag = act_glob_at(j, ai);
                    if (ag != 0u) {
                        g_rhs[j] = static_cast<uint16_t>(g_rhs[j] ^ field_mul(ag, sv, bits));
                    }
                }
            }
            if (ex_cnt == 0u) {
                for (uint32_t j = 0u; j < plan->r; ++j) {
                    if (g_rhs[j] != 0u) {
                        return false;
                    }
                }
            } else {
                uint16_t ex_err[4];
                for (uint32_t k = 0u; k < ex_cnt; ++k) {
                    uint16_t acc = 0u;
                    for (uint32_t a = 0u; a < ex_cnt; ++a) {
                        const uint16_t coeff = inv_ex[k * ex_cnt + a];
                        const uint16_t rv    = g_rhs[sel_g[a]];
                        if (coeff != 0u && rv != 0u) {
                            acc = static_cast<uint16_t>(acc ^ field_mul(coeff, rv, bits));
                        }
                    }
                    ex_err[k] = acc;
                }
                for (uint32_t j = 0u; j < plan->r; ++j) {
                    uint16_t pred = 0u;
                    for (uint32_t k = 0u; k < ex_cnt; ++k) {
                        if (a_red[j][k] != 0u && ex_err[k] != 0u) {
                            pred = static_cast<uint16_t>(pred ^ field_mul(a_red[j][k], ex_err[k], bits));
                        }
                    }
                    if (pred != g_rhs[j]) {
                        return false;
                    }
                }
            }
        }
    }

    if (bits == 8u && kt != nullptr && shard_bytes > 0u) {
        return verify_and_solve_support_simd8(
            plan, *kt, syn_rows, staged_bufs, ws_base, ws_stride, shard_bytes,
            apply_to_staged, inact_g, inact_cnt, act_g, act_piv_node, act_cnt,
            ex_node, ex_act_idx, ex_cnt, a_red, sel_g, inv_ex,
            is_erased, out_nz_err_nodes, out_nz_err_cnt);
    }

    const std::size_t num_syms = shard_bytes / plan->symbol_bytes;
    /* Pass 1: Verify EVERY lane has zero residual across all inactive local rows & all r global rows */
    for (std::size_t s = 0u; s < num_syms; ++s) {
        for (uint32_t ii = 0u; ii < inact_cnt; ++ii) {
            if (read_sym(syn_row_at(inact_g[ii]), s, bits) != 0u) {
                return false;
            }
        }
        uint16_t g_rhs[4];
        for (uint32_t j = 0u; j < plan->r; ++j) {
            g_rhs[j] = read_sym(syn_row_at(plan->l + j), s, bits);
        }
        for (uint32_t ai = 0u; ai < act_cnt; ++ai) {
            const uint16_t sv = read_sym(syn_row_at(act_g[ai]), s, bits);
            if (sv == 0u) {
                continue;
            }
            for (uint32_t j = 0u; j < plan->r; ++j) {
                const uint16_t ag = act_glob_at(j, ai);
                if (ag != 0u) {
                    g_rhs[j] = static_cast<uint16_t>(g_rhs[j] ^ field_mul(ag, sv, bits));
                }
            }
        }
        if (ex_cnt == 0u) {
            for (uint32_t j = 0u; j < plan->r; ++j) {
                if (g_rhs[j] != 0u) {
                    return false;
                }
            }
        } else {
            uint16_t ex_err[4];
            for (uint32_t k = 0u; k < ex_cnt; ++k) {
                uint16_t acc = 0u;
                for (uint32_t a = 0u; a < ex_cnt; ++a) {
                    const uint16_t coeff = inv_ex[k * ex_cnt + a];
                    const uint16_t rv    = g_rhs[sel_g[a]];
                    if (coeff != 0u && rv != 0u) {
                        acc = static_cast<uint16_t>(acc ^ field_mul(coeff, rv, bits));
                    }
                }
                ex_err[k] = acc;
            }
            for (uint32_t j = 0u; j < plan->r; ++j) {
                uint16_t pred = 0u;
                for (uint32_t k = 0u; k < ex_cnt; ++k) {
                    if (a_red[j][k] != 0u && ex_err[k] != 0u) {
                        pred = static_cast<uint16_t>(pred ^ field_mul(a_red[j][k], ex_err[k], bits));
                    }
                }
                if (pred != g_rhs[j]) {
                    return false;
                }
            }
        }
    }

    /* Pass 2: Apply verified error/erasure solution into staged_bufs & track actual nonzero error weight */
    if (apply_to_staged) {
        apply_verified_scalar_support(
            plan, syn_rows, staged_bufs, ws_base, ws_stride, num_syms, bits,
            act_g, act_piv_node, act_cnt, ex_node, ex_act_idx, ex_cnt,
            sel_g, inv_ex, is_erased, out_nz_err_nodes, out_nz_err_cnt);
    }
    return true;
}

/* ========================================================================== */
/* Fast Projected-Column Filters & Erasure Projection                         */
/* ========================================================================== */

bool vec_collinear_1(
    const uint16_t* vec,
    const uint16_t* col_u,
    uint32_t        len,
    uint32_t        bits) noexcept {
    uint16_t amp = 0u;
    bool got_amp = false;
    for (uint32_t r = 0u; r < len; ++r) {
        const uint16_t hu = col_u[r];
        if (hu == 0u) {
            if (vec[r] != 0u) {
                return false;
            }
        } else if (!got_amp) {
            if (vec[r] == 0u) {
                return false;
            }
            amp = field_mul(vec[r], field_inv(hu, bits), bits);
            got_amp = true;
        } else {
            if (field_mul(hu, amp, bits) != vec[r]) {
                return false;
            }
        }
    }
    return got_amp;
}

bool vec_in_span_1_nonzero_col(
    const uint16_t* vec,
    const uint16_t* col,
    uint32_t        len,
    uint32_t        bits) noexcept {
    uint32_t piv = len;
    for (uint32_t r = 0u; r < len; ++r) {
        if (col[r] != 0u) {
            piv = r;
            break;
        }
    }
    if (piv == len) {
        return false;
    }
    const uint16_t amp = (vec[piv] != 0u) ? field_mul(vec[piv], field_inv(col[piv], bits), bits) : 0u;
    for (uint32_t r = 0u; r < len; ++r) {
        const uint16_t pred = (amp != 0u && col[r] != 0u) ? field_mul(col[r], amp, bits) : 0u;
        if (pred != vec[r]) {
            return false;
        }
    }
    return true;
}

bool vec_in_span_2(
    const uint16_t* vec,
    const uint16_t* col_u,
    const uint16_t* col_v,
    uint32_t        len,
    uint32_t        bits) noexcept {
    for (uint32_t r0 = 0u; r0 < len; ++r0) {
        const uint16_t a = col_u[r0];
        const uint16_t b = col_v[r0];
        if (a == 0u && b == 0u) {
            if (vec[r0] != 0u) {
                return false;
            }
            continue;
        }
        for (uint32_t r1 = r0 + 1u; r1 < len; ++r1) {
            const uint16_t c = col_u[r1];
            const uint16_t d = col_v[r1];
            const uint16_t det = static_cast<uint16_t>(field_mul(a, d, bits) ^ field_mul(b, c, bits));
            if (det == 0u) {
                continue;
            }
            const uint16_t iv = field_inv(det, bits);
            const uint16_t s0 = vec[r0];
            const uint16_t s1 = vec[r1];
            const uint16_t eu = field_mul(static_cast<uint16_t>(field_mul(d, s0, bits) ^ field_mul(b, s1, bits)), iv, bits);
            const uint16_t ev = field_mul(static_cast<uint16_t>(field_mul(a, s1, bits) ^ field_mul(c, s0, bits)), iv, bits);
            for (uint32_t r = 0u; r < len; ++r) {
                const uint16_t pred = static_cast<uint16_t>(
                    field_mul(col_u[r], eu, bits) ^ field_mul(col_v[r], ev, bits));
                if (pred != vec[r]) {
                    return false;
                }
            }
            return true;
        }
    }
    return false;
}

bool lane_col_matches(
    const LrcPlan*  plan,
    const uint16_t* syn_v,
    uint32_t        u) noexcept {
    const uint32_t m_rows = plan->l + plan->r;
    const uint32_t bits   = plan->base_field_bits;
    uint16_t amp = 0u;
    bool got_amp = false;
    for (uint32_t r = 0u; r < m_rows; ++r) {
        const uint16_t hu = h_entry(plan, r, u);
        if (hu == 0u) {
            if (syn_v[r] != 0u) {
                return false;
            }
        } else if (!got_amp) {
            if (syn_v[r] == 0u) {
                return false;
            }
            amp = field_mul(syn_v[r], field_inv(hu, bits), bits);
            got_amp = true;
        } else {
            if (field_mul(hu, amp, bits) != syn_v[r]) {
                return false;
            }
        }
    }
    return got_amp;
}

bool lane_pair_matches(
    const LrcPlan*  plan,
    const uint16_t* syn_v,
    uint32_t        u,
    uint32_t        v) noexcept {
    const uint32_t m_rows = plan->l + plan->r;
    const uint32_t bits   = plan->base_field_bits;
    for (uint32_t r0 = 0u; r0 < m_rows; ++r0) {
        const uint16_t a = h_entry(plan, r0, u);
        const uint16_t b = h_entry(plan, r0, v);
        if (a == 0u && b == 0u) {
            if (syn_v[r0] != 0u) {
                return false;
            }
            continue;
        }
        for (uint32_t r1 = r0 + 1u; r1 < m_rows; ++r1) {
            const uint16_t c = h_entry(plan, r1, u);
            const uint16_t d = h_entry(plan, r1, v);
            const uint16_t det = static_cast<uint16_t>(field_mul(a, d, bits) ^ field_mul(b, c, bits));
            if (det == 0u) {
                continue;
            }
            const uint16_t iv = field_inv(det, bits);
            const uint16_t s0 = syn_v[r0];
            const uint16_t s1 = syn_v[r1];
            const uint16_t eu = field_mul(static_cast<uint16_t>(field_mul(d, s0, bits) ^ field_mul(b, s1, bits)), iv, bits);
            const uint16_t ev = field_mul(static_cast<uint16_t>(field_mul(a, s1, bits) ^ field_mul(c, s0, bits)), iv, bits);
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const uint16_t pred = static_cast<uint16_t>(
                    field_mul(h_entry(plan, r, u), eu, bits) ^
                    field_mul(h_entry(plan, r, v), ev, bits));
                if (pred != syn_v[r]) {
                    return false;
                }
            }
            return true;
        }
    }
    return false;
}

/*
 * Compact Schur-complement erasure projector: eliminates ANY `1 <= s < l + r <= 132`
 * full-rank erased columns using 1 local pivot per erased group + <= 4x4 global elimination
 * so `P * H_S == 0` and any vector `v` maps into `m_proj = m_rows - s` coordinates (2.1 KiB!).
 */
struct ErasureProjector {
    uint32_t m_rows;
    uint32_t l;
    uint32_t r;
    uint32_t s;
    uint32_t s_ex;
    uint32_t m_proj;
    uint32_t bits;
    uint32_t num_intact_loc;
    uint32_t num_er_loc;
    uint32_t num_rem_glob;
    uint8_t  intact_loc_rows[kMaxScalarGroups];
    uint8_t  er_loc_rows[kMaxScalarGroups];
    uint16_t loc_elim[kMaxScalarGroups][4];
    uint32_t g_piv_row[4];
    uint32_t rem_glob_rows[4];
    uint16_t g_elim[4][4];
};

bool init_erasure_projector(
    const LrcPlan*    plan,
    const uint32_t*   erased_nodes,
    uint32_t          erased_count,
    ErasureProjector* proj) noexcept {
    const uint32_t m_rows = plan->l + plan->r;
    const uint32_t bits   = plan->base_field_bits;
    if (erased_count == 0u || erased_count >= m_rows || m_rows > kMaxScalarSynRows ||
        plan->l > kMaxScalarGroups || plan->r == 0u || plan->r > 4u) {
        return false;
    }

    bool seen[kLrcMaxNodes]{};
    uint32_t er_piv_node[kMaxScalarGroups];
    for (uint32_t g = 0u; g < plan->l; ++g) {
        er_piv_node[g] = UINT32_MAX;
    }
    uint32_t ex_node[4];
    uint32_t ex_grp[4];
    uint32_t s_ex = 0u;

    for (uint32_t i = 0u; i < erased_count; ++i) {
        const uint32_t nd = erased_nodes[i];
        if (nd >= plan->n || seen[nd]) {
            return false;
        }
        seen[nd] = true;
        const uint32_t g = node_group_of(plan, nd);
        if (g < plan->l) {
            if (er_piv_node[g] == UINT32_MAX) {
                er_piv_node[g] = nd;
            } else {
                if (s_ex >= plan->r) {
                    return false;
                }
                ex_node[s_ex] = nd;
                ex_grp[s_ex]  = g;
                ++s_ex;
            }
        } else {
            if (s_ex >= plan->r) {
                return false;
            }
            ex_node[s_ex] = nd;
            ex_grp[s_ex]  = UINT32_MAX;
            ++s_ex;
        }
    }

    proj->m_rows         = m_rows;
    proj->l              = plan->l;
    proj->r              = plan->r;
    proj->s              = erased_count;
    proj->s_ex           = s_ex;
    proj->m_proj         = m_rows - erased_count;
    proj->bits           = bits;
    proj->num_intact_loc = 0u;
    proj->num_er_loc     = 0u;
    proj->num_rem_glob   = 0u;
    std::memset(proj->g_elim, 0, sizeof(proj->g_elim));

    for (uint32_t g = 0u; g < plan->l; ++g) {
        if (er_piv_node[g] == UINT32_MAX) {
            proj->intact_loc_rows[proj->num_intact_loc++] = static_cast<uint8_t>(g);
        } else {
            const uint32_t ei = proj->num_er_loc++;
            proj->er_loc_rows[ei] = static_cast<uint8_t>(g);
            for (uint32_t j = 0u; j < plan->r; ++j) {
                proj->loc_elim[ei][j] = h_entry(plan, plan->l + j, er_piv_node[g]);
            }
        }
    }

    uint16_t g_work[4][4]{};
    for (uint32_t k = 0u; k < s_ex; ++k) {
        for (uint32_t j = 0u; j < plan->r; ++j) {
            uint16_t v = h_entry(plan, plan->l + j, ex_node[k]);
            if (ex_grp[k] != UINT32_MAX) {
                v = static_cast<uint16_t>(v ^ h_entry(plan, plan->l + j, er_piv_node[ex_grp[k]]));
            }
            g_work[j][k] = v;
        }
    }

    bool g_is_piv[4] = {false, false, false, false};
    for (uint32_t col = 0u; col < s_ex; ++col) {
        uint32_t pr = plan->r;
        for (uint32_t j = 0u; j < plan->r; ++j) {
            if (!g_is_piv[j] && g_work[j][col] != 0u) {
                pr = j;
                break;
            }
        }
        if (pr == plan->r) {
            return false;
        }
        g_is_piv[pr]         = true;
        proj->g_piv_row[col] = pr;
        const uint16_t iv    = field_inv(g_work[pr][col], bits);
        for (uint32_t j = 0u; j < plan->r; ++j) {
            if (g_is_piv[j] || g_work[j][col] == 0u) {
                continue;
            }
            const uint16_t f      = field_mul(g_work[j][col], iv, bits);
            proj->g_elim[col][j]  = f;
            for (uint32_t c = col; c < s_ex; ++c) {
                if (g_work[pr][c] != 0u) {
                    g_work[j][c] = static_cast<uint16_t>(g_work[j][c] ^ field_mul(f, g_work[pr][c], bits));
                }
            }
        }
    }

    for (uint32_t j = 0u; j < plan->r; ++j) {
        if (!g_is_piv[j]) {
            proj->rem_glob_rows[proj->num_rem_glob++] = j;
        }
    }
    return (proj->num_intact_loc + proj->num_rem_glob) == proj->m_proj;
}

void apply_erasure_projector(
    const ErasureProjector* proj,
    const uint16_t*         in_vec,
    uint16_t*               out_proj) noexcept {
    /* 1. Surviving intact local rows pass straight through */
    for (uint32_t i = 0u; i < proj->num_intact_loc; ++i) {
        out_proj[i] = in_vec[proj->intact_loc_rows[i]];
    }
    /* 2. Fold erased-group local pivots into the r <= 4 global rows */
    uint16_t gtmp[4];
    for (uint32_t j = 0u; j < proj->r; ++j) {
        gtmp[j] = in_vec[proj->l + j];
    }
    for (uint32_t i = 0u; i < proj->num_er_loc; ++i) {
        const uint16_t pv = in_vec[proj->er_loc_rows[i]];
        if (pv == 0u) {
            continue;
        }
        for (uint32_t j = 0u; j < proj->r; ++j) {
            const uint16_t f = proj->loc_elim[i][j];
            if (f != 0u) {
                gtmp[j] = static_cast<uint16_t>(gtmp[j] ^ field_mul(f, pv, proj->bits));
            }
        }
    }
    /* 3. Eliminate the s_ex <= 4 excess columns across the r <= 4 global rows */
    for (uint32_t col = 0u; col < proj->s_ex; ++col) {
        const uint16_t pv = gtmp[proj->g_piv_row[col]];
        if (pv == 0u) {
            continue;
        }
        for (uint32_t j = 0u; j < proj->r; ++j) {
            const uint16_t f = proj->g_elim[col][j];
            if (f != 0u) {
                gtmp[j] = static_cast<uint16_t>(gtmp[j] ^ field_mul(f, pv, proj->bits));
            }
        }
    }
    /* 4. Emit the remaining (r - s_ex) projected global coordinates */
    for (uint32_t i = 0u; i < proj->num_rem_glob; ++i) {
        out_proj[proj->num_intact_loc + i] = gtmp[proj->rem_glob_rows[i]];
    }
}

LYNX_NOINLINE void project_h_col(
    const LrcPlan*          plan,
    const ErasureProjector* proj,
    uint32_t                node,
    uint16_t*               out_proj) noexcept {
    uint16_t raw[kMaxScalarSynRows];
    for (uint32_t r = 0u; r < proj->m_rows; ++r) {
        raw[r] = h_entry(plan, r, node);
    }
    apply_erasure_projector(proj, raw, out_proj);
}

/*
 * Project-first syndrome basis extraction when s > 0: applies ErasureProjector
 * to each lane BEFORE inserting into the echelon basis, so pure-erasure lanes
 * (which project to 0) NEVER consume basis slots! Also preserves the unprojected
 * raw syndrome vector for each selected lane so intact-group local amplitudes remain exact.
 */
uint32_t extract_projected_syndrome_basis(
    uint8_t* const*         syn_rows,
    const ErasureProjector* proj,
    std::size_t             num_syms,
    uint32_t                max_dim,
    uint16_t                (*out_proj_basis)[kMaxScalarSynRows],
    uint16_t                out_raw_basis[kMaxBasisDim][kMaxScalarSynRows],
    uint16_t                out_proj_echelon[kMaxBasisDim][kMaxScalarSynRows],
    uint32_t                out_proj_piv[kMaxBasisDim],
    uint32_t                max_proj_store_rows = kMaxBasisDim,
    const uint8_t*          ws_syn_base         = nullptr,
    std::size_t             ws_stride           = 0u) noexcept {
    const uint32_t m_rows = proj->m_rows;
    const uint32_t m_proj = proj->m_proj;
    const uint32_t bits   = proj->bits;
    if (max_dim > kMaxBasisDim) {
        max_dim = kMaxBasisDim;
    }
    if (max_dim > m_proj) {
        max_dim = m_proj;
    }

    uint32_t dim = 0u;
    uint16_t raw[kMaxScalarSynRows];
    uint16_t raw_p[kMaxScalarSynRows];
    uint16_t vec_p[kMaxScalarSynRows];

    for (std::size_t s = 0u; s < num_syms; ++s) {
        uint16_t any_nz = 0u;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const uint8_t* row_p = (syn_rows != nullptr)
                ? syn_rows[r]
                : (ws_syn_base + static_cast<std::size_t>(r) * ws_stride);
            const uint16_t v = read_sym(row_p, s, bits);
            raw[r] = v;
            any_nz = static_cast<uint16_t>(any_nz | v);
        }
        if (any_nz == 0u) {
            continue;
        }
        apply_erasure_projector(proj, raw, raw_p);
        uint16_t p_nz = 0u;
        for (uint32_t r = 0u; r < m_proj; ++r) {
            vec_p[r] = raw_p[r];
            p_nz = static_cast<uint16_t>(p_nz | raw_p[r]);
        }
        if (p_nz == 0u) {
            continue; /* Pure erasure lane: zero in projected space */
        }
        for (uint32_t i = 0u; i < dim; ++i) {
            const uint16_t f = vec_p[out_proj_piv[i]];
            if (f == 0u) {
                continue;
            }
            for (uint32_t r = 0u; r < m_proj; ++r) {
                if (out_proj_echelon[i][r] != 0u) {
                    vec_p[r] = static_cast<uint16_t>(vec_p[r] ^ field_mul(f, out_proj_echelon[i][r], bits));
                }
            }
        }
        uint32_t pr = m_proj;
        for (uint32_t r = 0u; r < m_proj; ++r) {
            if (vec_p[r] != 0u) {
                pr = r;
                break;
            }
        }
        if (pr == m_proj) {
            continue;
        }
        const uint16_t inv_p = field_inv(vec_p[pr], bits);
        for (uint32_t r = 0u; r < m_proj; ++r) {
            if (out_proj_basis != nullptr && dim < max_proj_store_rows) {
                out_proj_basis[dim][r] = raw_p[r];
            }
            out_proj_echelon[dim][r] = (vec_p[r] != 0u) ? field_mul(vec_p[r], inv_p, bits) : 0u;
        }
        for (uint32_t r = 0u; r < m_rows; ++r) {
            out_raw_basis[dim][r] = raw[r];
        }
        out_proj_piv[dim] = pr;
        ++dim;
        if (dim == max_dim) {
            break;
        }
    }
    return dim;
}

/* ========================================================================== */
/* Zero-Search Inverse-Frobenius Singleton Locator (300 32+4+4, e <= 4)       */
/* ========================================================================== */

bool locate_inv_frobenius_300(
    const LrcPlan*  plan,
    const uint16_t* syn_v,
    uint32_t        out_nodes[4],
    uint32_t*       out_cnt) noexcept {
    if (plan->variant != LRC_VAR_P300_SUMRANK || plan->k != 32u || plan->l != 4u || plan->r != 4u) {
        return false;
    }

    uint16_t raw_s[4];
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint16_t acc = 0u;
        for (uint32_t kk = 0u; kk < 4u; ++kk) {
            acc = static_cast<uint16_t>(acc ^ gf16_mul_s(plan->sr_W[j][kk], syn_v[4u + kk]));
        }
        raw_s[j] = acc;
    }

    uint16_t z_vec[4];
    for (uint32_t j = 0u; j < 4u; ++j) {
        uint16_t zj = raw_s[j];
        for (uint32_t step = 0u; step < j; ++step) {
            zj = gf16_pow_s(zj, 4096u);
        }
        z_vec[j] = zj;
    }

    uint32_t active[4];
    uint32_t t = 0u;
    for (uint32_t g = 0u; g < 4u; ++g) {
        if (syn_v[g] != 0u) {
            active[t++] = g;
        }
    }
    if (t == 0u || t > 4u) {
        return false;
    }

    uint16_t mat[16];
    uint16_t inv[16];
    for (uint32_t col = 0u; col < t; ++col) {
        const uint32_t g = active[col];
        uint16_t v = syn_v[g];
        for (uint32_t j = 0u; j < t; ++j) {
            mat[j * t + col] = v;
            v = gf16_pow_s(gf16_mul_s(plan->sr_a_class[g], v), 4096u);
        }
    }
    if (!mat_inv_gf16(mat, inv, t)) {
        return false;
    }

    for (uint32_t col = 0u; col < t; ++col) {
        const uint32_t g = active[col];
        uint16_t beta = 0u;
        for (uint32_t j = 0u; j < t; ++j) {
            beta = static_cast<uint16_t>(beta ^ gf16_mul_s(inv[col * t + j], z_vec[j]));
        }
        uint32_t matched_s = 9u;
        for (uint32_t s = 0u; s < 9u; ++s) {
            if (plan->sr_raw_b[g][s] == beta) {
                matched_s = s;
                break;
            }
        }
        if (matched_s == 9u) {
            return false;
        }
        out_nodes[col] = group_slot_to_ext(plan, g, matched_s);
    }

    for (uint32_t j = 0u; j < 4u; ++j) {
        uint16_t acc = 0u;
        for (uint32_t col = 0u; col < t; ++col) {
            acc = static_cast<uint16_t>(acc ^ gf16_mul_s(h_entry(plan, 4u + j, out_nodes[col]), syn_v[active[col]]));
        }
        if (acc != syn_v[4u + j]) {
            return false;
        }
    }
    *out_cnt = t;
    return true;
}

/* ========================================================================== */
/* Research 18-Probe e <= 3 Locator on Profile 308 (Zero RAM Tables!)         */
/* ========================================================================== */

bool probe_collinear_gf8(const uint8_t a[4], const uint8_t b[4], uint8_t* out_lam) noexcept {
    uint8_t lam = 0u;
    bool got = false;
    for (uint32_t r = 0u; r < 4u; ++r) {
        if (b[r] == 0u) {
            if (a[r] != 0u) {
                return false;
            }
        } else if (!got) {
            if (a[r] == 0u) {
                return false;
            }
            lam = gf8_mul_s(a[r], gf8_inv_s(b[r]));
            got = true;
        } else {
            if (gf8_mul_s(lam, b[r]) != a[r]) {
                return false;
            }
        }
    }
    if (!got) {
        return false;
    }
    *out_lam = lam;
    return true;
}

struct P308CandList {
    uint32_t nodes[16][3];
    uint32_t len[16];
    uint32_t count;
};

void p308_add_cand(P308CandList* list, const uint32_t* nd, uint32_t len) noexcept {
    uint32_t s[3] = {0u, 0u, 0u};
    for (uint32_t i = 0u; i < len; ++i) {
        s[i] = nd[i];
    }
    for (uint32_t a = 0u; a < len; ++a) {
        for (uint32_t b = a + 1u; b < len; ++b) {
            if (s[b] < s[a]) {
                const uint32_t t = s[a]; s[a] = s[b]; s[b] = t;
            }
        }
    }
    for (uint32_t i = 0u; i < list->count; ++i) {
        if (list->len[i] == len) {
            bool eq = true;
            for (uint32_t k = 0u; k < len; ++k) {
                if (list->nodes[i][k] != s[k]) {
                    eq = false;
                    break;
                }
            }
            if (eq) {
                return;
            }
        }
    }
    if (list->count < 16u) {
        for (uint32_t k = 0u; k < len; ++k) {
            list->nodes[list->count][k] = s[k];
        }
        list->len[list->count] = len;
        ++list->count;
    }
}

void locate_p308_18probe_collect(
    const LrcPlan*  plan,
    const uint16_t* syn_v,
    P308CandList*   out_list) noexcept {
    out_list->count = 0u;

    uint8_t g_orb[2][9][4];
    std::memset(g_orb, 0, sizeof(g_orb));
    for (uint32_t g = 0u; g < 2u; ++g) {
        for (uint32_t s = 1u; s < 9u; ++s) {
            const uint32_t ext = 8u * g + (s - 1u);
            for (uint32_t r = 0u; r < 4u; ++r) {
                g_orb[g][s][r] = plan->c8[r][ext];
            }
        }
    }

    const uint8_t loc_s[2]  = {static_cast<uint8_t>(syn_v[0]), static_cast<uint8_t>(syn_v[1])};
    const uint8_t glob_s[4] = {
        static_cast<uint8_t>(syn_v[2]), static_cast<uint8_t>(syn_v[3]),
        static_cast<uint8_t>(syn_v[4]), static_cast<uint8_t>(syn_v[5])
    };

    for (uint32_t sg_grp = 0u; sg_grp < 2u; ++sg_grp) {
        const uint32_t ot_grp = 1u - sg_grp;
        if (loc_s[sg_grp] == 0u) {
            continue;
        }
        const uint8_t e_sg = loc_s[sg_grp];
        const uint8_t e_ot = loc_s[ot_grp];
        for (uint32_t s_slot = 0u; s_slot < 9u; ++s_slot) {
            uint8_t res[4];
            for (uint32_t r = 0u; r < 4u; ++r) {
                res[r] = static_cast<uint8_t>(glob_s[r] ^ gf8_mul_s(g_orb[sg_grp][s_slot][r], e_sg));
            }
            const uint32_t sg_ext = group_slot_to_ext(plan, sg_grp, s_slot);

            if (e_ot == 0u) {
                if ((res[0] | res[1] | res[2] | res[3]) == 0u) {
                    const uint32_t c_nodes[1] = {sg_ext};
                    p308_add_cand(out_list, c_nodes, 1u);
                } else {
                    for (uint32_t i = 0u; i < 9u; ++i) {
                        for (uint32_t j = i + 1u; j < 9u; ++j) {
                            uint8_t chord[4];
                            for (uint32_t r = 0u; r < 4u; ++r) {
                                chord[r] = static_cast<uint8_t>(g_orb[ot_grp][i][r] ^ g_orb[ot_grp][j][r]);
                            }
                            uint8_t lam = 0u;
                            if (probe_collinear_gf8(res, chord, &lam) && lam != 0u) {
                                const uint32_t c_nodes[3] = {
                                    sg_ext,
                                    group_slot_to_ext(plan, ot_grp, i),
                                    group_slot_to_ext(plan, ot_grp, j)
                                };
                                p308_add_cand(out_list, c_nodes, 3u);
                            }
                        }
                    }
                    uint32_t nz_cnt = 0u;
                    uint32_t nz_ax[4];
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        if (res[r] != 0u) {
                            nz_ax[nz_cnt++] = r;
                        }
                    }
                    if (nz_cnt == 1u) {
                        const uint32_t c_nodes[2] = {sg_ext, 18u + nz_ax[0]};
                        p308_add_cand(out_list, c_nodes, 2u);
                    } else if (nz_cnt == 2u) {
                        const uint32_t c_nodes[3] = {sg_ext, 18u + nz_ax[0], 18u + nz_ax[1]};
                        p308_add_cand(out_list, c_nodes, 3u);
                    }
                }
            } else {
                const uint8_t inv_ot = gf8_inv_s(e_ot);
                uint8_t nres[4];
                for (uint32_t r = 0u; r < 4u; ++r) {
                    nres[r] = gf8_mul_s(res[r], inv_ot);
                }
                for (uint32_t k = 0u; k < 9u; ++k) {
                    if (nres[0] == g_orb[ot_grp][k][0] && nres[1] == g_orb[ot_grp][k][1] &&
                        nres[2] == g_orb[ot_grp][k][2] && nres[3] == g_orb[ot_grp][k][3]) {
                        const uint32_t c_nodes[2] = {sg_ext, group_slot_to_ext(plan, ot_grp, k)};
                        p308_add_cand(out_list, c_nodes, 2u);
                    }
                }
                for (uint32_t i = 0u; i < 9u; ++i) {
                    uint32_t nz_cnt = 0u;
                    uint32_t nz_ax  = 0u;
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        if ((nres[r] ^ g_orb[ot_grp][i][r]) != 0u) {
                            ++nz_cnt;
                            nz_ax = r;
                        }
                    }
                    if (nz_cnt == 1u) {
                        const uint32_t c_nodes[3] = {
                            sg_ext,
                            group_slot_to_ext(plan, ot_grp, i),
                            18u + nz_ax
                        };
                        p308_add_cand(out_list, c_nodes, 3u);
                    }
                }
                for (uint32_t i = 0u; i < 9u; ++i) {
                    for (uint32_t j = i + 1u; j < 9u; ++j) {
                        uint8_t diff_r[4];
                        uint8_t chord[4];
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            diff_r[r] = static_cast<uint8_t>(nres[r] ^ g_orb[ot_grp][j][r]);
                            chord[r]  = static_cast<uint8_t>(g_orb[ot_grp][i][r] ^ g_orb[ot_grp][j][r]);
                        }
                        uint8_t lam = 0u;
                        if (probe_collinear_gf8(diff_r, chord, &lam) && lam >= 2u) {
                            const uint32_t c_nodes[3] = {
                                sg_ext,
                                group_slot_to_ext(plan, ot_grp, i),
                                group_slot_to_ext(plan, ot_grp, j)
                            };
                            p308_add_cand(out_list, c_nodes, 3u);
                        }
                    }
                }
            }
        }
    }
}

/* ========================================================================== */
/* Unified Candidate Authentication & Clean Staged Revert                     */
/* ========================================================================== */

struct ScalarSearchCtx {
    static constexpr uint32_t kMaxRejectedSupports = 64u;

    const LrcPlan*          plan;
    const KernelTable*      kt;
    LynxEcMode              mode;
    uint32_t                max_errors_cap; /* 0 = unlimited within mode */
    const lynx_integrity_t* auth;
    const uint32_t*         erased_nodes;
    uint32_t                erased_count;
    const bool*             is_erased;
    const lynx_rw_t*        caller_shards;
    uint8_t* const*         syn_rows;
    uint8_t* const*         staged_bufs;
    uint8_t*                ws_base;
    std::size_t             ws_stride;
    const lynx_ro_t*        staged_ro;
    std::size_t             shard_bytes;
    bool                    saw_digest_failure;
    bool                    terminal_digest_reject;
    const uint16_t          (*syn_basis)[kMaxScalarSynRows];
    uint32_t                basis_dim;
    uint32_t                rejected_cnt;
    uint8_t                 rejected_len[kMaxRejectedSupports];
    uint8_t                 rejected_nodes[kMaxRejectedSupports][8];
    uint32_t                stat_candidates;
    uint32_t                stat_full_solves;
    uint32_t                stat_sha_calls;
    uint32_t                stat_rejected_cache_hits;
};

inline uint8_t* sctx_staged_at(const ScalarSearchCtx* ctx, uint32_t nd) noexcept {
    return (ctx->staged_bufs != nullptr)
        ? ctx->staged_bufs[nd]
        : (ctx->ws_base + static_cast<std::size_t>(nd) * ctx->ws_stride);
}

inline uint8_t* sctx_syn_at(const ScalarSearchCtx* ctx, uint32_t r) noexcept {
    return (ctx->syn_rows != nullptr)
        ? ctx->syn_rows[r]
        : (ctx->ws_base + static_cast<std::size_t>(ctx->plan->n + r) * ctx->ws_stride);
}

void revert_staged_nodes(
    const ScalarSearchCtx* ctx,
    const uint32_t*        cand,
    uint32_t               m) noexcept {
    for (uint32_t c = 0u; c < m; ++c) {
        const uint32_t nd = cand[c];
        uint8_t* dst = sctx_staged_at(ctx, nd);
        if (ctx->is_erased[nd]) {
            std::memset(dst, 0, ctx->shard_bytes);
        } else {
            std::memcpy(dst, ctx->caller_shards[nd].data, ctx->shard_bytes);
        }
    }
}

bool canonical_support_already_rejected(
    const ScalarSearchCtx* ctx,
    const uint32_t         nz_nodes[8],
    uint32_t               actual_w) noexcept {
    if (actual_w > 8u) {
        return false;
    }
    for (uint32_t r = 0u; r < ctx->rejected_cnt; ++r) {
        if (ctx->rejected_len[r] != static_cast<uint8_t>(actual_w)) {
            continue;
        }
        bool same = true;
        for (uint32_t k = 0u; k < actual_w; ++k) {
            if (ctx->rejected_nodes[r][k] != static_cast<uint8_t>(nz_nodes[k])) {
                same = false;
                break;
            }
        }
        if (same) {
            return true;
        }
    }
    return false;
}

void record_rejected_canonical_support(
    ScalarSearchCtx* ctx,
    const uint32_t   nz_nodes[8],
    uint32_t         actual_w) noexcept {
    if (actual_w > 8u || ctx->rejected_cnt >= ScalarSearchCtx::kMaxRejectedSupports) {
        return;
    }
    const uint32_t slot = ctx->rejected_cnt++;
    ctx->rejected_len[slot] = static_cast<uint8_t>(actual_w);
    for (uint32_t k = 0u; k < actual_w; ++k) {
        ctx->rejected_nodes[slot][k] = static_cast<uint8_t>(nz_nodes[k]);
    }
}

uint32_t effective_max_search_error_weight(const ScalarSearchCtx* ctx) noexcept {
    const LrcPlan* plan = ctx->plan;
    uint32_t mode_max = 0u;
    if (ctx->mode == LYNX_EC_BOUNDED_DISTANCE) {
        mode_max = (ctx->erased_count <= plan->distance - 1u)
            ? ((plan->distance - 1u - ctx->erased_count) / 2u)
            : 0u;
    } else {
        /* LYNX_EC_AUTH_PMDS: Delta <= r - 1 allows <= l + r - 1 - erased_count (or r globals when s == 0). */
        const uint32_t pmds_max_w = (plan->l + plan->r > 1u + ctx->erased_count)
            ? (plan->l + plan->r - 1u - ctx->erased_count)
            : 0u;
        const uint32_t glob_max = (ctx->erased_count == 0u) ? plan->r : 0u;
        mode_max = (glob_max > pmds_max_w) ? glob_max : pmds_max_w;
    }
    return (ctx->max_errors_cap > 0u && ctx->max_errors_cap < mode_max)
        ? ctx->max_errors_cap
        : mode_max;
}

LYNX_NOINLINE LynxResult verify_staged_data_digest_stream(
    const lynx_hash_t&      wire_hash,
    const lynx_integrity_t* auth,
    uint8_t* const*         staged_bufs,
    uint8_t*                ws_base,
    std::size_t             ws_stride,
    uint32_t                k,
    std::size_t             shard_bytes) noexcept {
    if (auth == nullptr) {
        return LYNX_AUTH_REQUIRED;
    }
    if (auth->struct_size != sizeof(lynx_integrity_t)) {
        return LYNX_ABI_MISMATCH;
    }
    if (auth->scheme != LYNX_STRIPE_SHA256) {
        return LYNX_AUTH_REQUIRED;
    }
    if (auth->leaves != nullptr || auth->leaf_count != 0u ||
        (staged_bufs == nullptr && ws_base == nullptr) || k == 0u || k > LYNX_MAX_NODES) {
        return LYNX_INVALID_ARGUMENT;
    }
    constexpr uint64_t kStripeDigestHdrBytes =
        static_cast<uint64_t>(LYNX_STRIPE_DIGEST_DOMAIN_BYTES) +
        static_cast<uint64_t>(LYNX_HASH_BYTES) + UINT64_C(16);
    if (static_cast<uint64_t>(shard_bytes) >
        (integrity::kSha256MaxBytes - kStripeDigestHdrBytes) / static_cast<uint64_t>(k)) {
        return LYNX_OVERFLOW;
    }
    for (uint32_t i = 0u; i < k; ++i) {
        const uint8_t* p = (staged_bufs != nullptr)
            ? staged_bufs[i]
            : (ws_base + static_cast<std::size_t>(i) * ws_stride);
        if (shard_bytes != 0u && p == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
    }
    integrity::Sha256Ctx sha{};
    integrity::stripe_digest_begin(&sha, wire_hash, auth->stripe_id, auth->generation);
    for (uint32_t i = 0u; i < k; ++i) {
        const uint8_t* p = (staged_bufs != nullptr)
            ? staged_bufs[i]
            : (ws_base + static_cast<std::size_t>(i) * ws_stride);
        if (shard_bytes > 0u &&
            !integrity::sha256_update_checked(&sha, p, shard_bytes)) {
            return LYNX_OVERFLOW;
        }
    }
    uint8_t digest[LYNX_HASH_BYTES];
    if (!integrity::sha256_final_checked(&sha, digest)) {
        return LYNX_OVERFLOW;
    }
    return integrity::digest_equal_ct(digest, auth->expected_digest.bytes)
        ? LYNX_SUCCESS
        : LYNX_INTEGRITY_FAILURE;
}

bool try_accept_scalar_candidate(
    ScalarSearchCtx* ctx,
    const uint32_t*  cand,
    uint32_t         m,
    uint32_t         cand_e,
    uint32_t*        out_nz_nodes = nullptr,
    uint32_t*        out_actual_w = nullptr) noexcept {
    if (ctx->terminal_digest_reject) {
        return false;
    }
    ++ctx->stat_candidates;

    const LrcPlan* plan = ctx->plan;
    if (ctx->max_errors_cap > 0u && cand_e > ctx->max_errors_cap) {
        return false;
    }
    if (m == 0u || m > (plan->l + plan->r) || (plan->l + plan->r) > kMaxScalarSynRows) {
        return false;
    }

    if (ctx->mode == LYNX_EC_BOUNDED_DISTANCE) {
        if (2u * cand_e + ctx->erased_count > plan->distance - 1u) {
            return false;
        }
    } else if (ctx->mode == LYNX_EC_AUTH_PMDS) {
        if (cand_e == 0u) {
            if (pmds_excess(plan, cand, m) > plan->r) {
                return false;
            }
        } else {
            const uint32_t delta = pmds_excess(plan, cand, m);
            const bool pure_global_clean =
                (ctx->erased_count == 0u && cand_e <= plan->r && all_nodes_in_globals(plan, cand, cand_e));
            if (delta > (plan->r - 1u) && !pure_global_clean) {
                return false;
            }
        }
    }

    uint32_t nz_nodes[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint32_t actual_w    = 0u;
    if (!verify_and_solve_support(
            plan, cand, m, ctx->syn_rows, ctx->staged_bufs, ctx->shard_bytes, true,
            ctx->syn_basis, ctx->basis_dim, ctx->is_erased, nz_nodes, &actual_w,
            ctx->ws_base, ctx->ws_stride, ctx->kt)) {
        return false;
    }
    ++ctx->stat_full_solves;

    /* Disambiguate beyond-radius / AUTH_PMDS algebraic collisions via full-stripe SHA-256! */
    const bool need_mid_auth =
        (ctx->auth != nullptr) &&
        (ctx->mode == LYNX_EC_AUTH_PMDS || (2u * cand_e + ctx->erased_count > plan->distance - 1u));
    if (need_mid_auth) {
        if (canonical_support_already_rejected(ctx, nz_nodes, actual_w)) {
            ++ctx->stat_rejected_cache_hits;
            revert_staged_nodes(ctx, cand, m);
            return false;
        }
        ++ctx->stat_sha_calls;
        const LynxResult drc = (ctx->staged_ro != nullptr)
            ? integrity::verify_stripe_digest(
                  plan->wire_hash, ctx->auth, ctx->staged_ro, plan->k, ctx->shard_bytes)
            : verify_staged_data_digest_stream(
                  plan->wire_hash, ctx->auth, ctx->staged_bufs, ctx->ws_base, ctx->ws_stride,
                  plan->k, ctx->shard_bytes);
        if (drc != LYNX_SUCCESS) {
            ctx->saw_digest_failure = true;
            revert_staged_nodes(ctx, cand, m);

            /*
             * Minimum-distance uniqueness early-exit (d = plan->distance):
             * Any distinct valid codeword in the search space differs from the received word on
             * at most `max_search_e` non-erased shards plus the same `erased_count` erased shards.
             * Hence any alternative codeword would differ from this verified weight-`actual_w`
             * correction on <= actual_w + max_search_e + erased_count shards. When strictly < d
             * (e.g. LRC308 d = 6, erased = 0, radius = 3 => actual_w <= 2), NO alternative exists!
             */
            const uint32_t max_search_e = effective_max_search_error_weight(ctx);
            if (static_cast<uint64_t>(actual_w) +
                    static_cast<uint64_t>(max_search_e) +
                    static_cast<uint64_t>(ctx->erased_count) <
                static_cast<uint64_t>(plan->distance)) {
                ctx->terminal_digest_reject = true;
            } else {
                record_rejected_canonical_support(ctx, nz_nodes, actual_w);
            }
            return false;
        }
    }
    if (out_nz_nodes != nullptr) {
        for (uint32_t k = 0u; k < actual_w; ++k) {
            out_nz_nodes[k] = nz_nodes[k];
        }
    }
    if (out_actual_w != nullptr) {
        *out_actual_w = actual_w;
    }
    return true;
}

/* ========================================================================== */
/* Unified Scalar Candidate Search (BDD + Authenticated PMDS, s >= 0)         */
/* ========================================================================== */

/*
 * Complete mixed (e = 3, s > 0) authenticated PMDS search over projected columns
 * (covers M0c: 3-in-pool; M3: 1+1+1 intact; M2a: 1+1+pool; M2b: 2+1 intact;
 *  M1a: 1+2 pool/zero-agg; M1b: 2 intact+1 pool; M1c: 3 intact; M0b: 2 zero-agg+1 pool;
 *  M0a: 3 zero-agg intact) with exact O(1) Delta(E union S) <= r - 1 pruning.
 */
template <uint32_t MaxM>
LYNX_NOINLINE bool search_mixed_e3_m0c_impl(
    ScalarSearchCtx*        ctx,
    const ErasureProjector* proj,
    const uint16_t          syn_basis[kMaxBasisDim][kMaxScalarSynRows],
    uint32_t                proj_dim,
    uint32_t                out_err_nodes[8],
    uint32_t*               out_err_cnt) noexcept {
    const LrcPlan* plan   = ctx->plan;
    const uint32_t m_p    = proj->m_proj;
    const uint32_t bits   = plan->base_field_bits;
    const uint32_t er_cnt = ctx->erased_count;

    bool grp_has_erasure[MaxM];
    std::memset(grp_has_erasure, 0, static_cast<std::size_t>(plan->l) * sizeof(bool));
    for (uint32_t i = 0u; i < er_cnt; ++i) {
        const uint32_t g = node_group_of(plan, ctx->erased_nodes[i]);
        if (g < plan->l) {
            grp_has_erasure[g] = true;
        }
    }
    for (uint32_t b = 0u; b < proj_dim; ++b) {
        for (uint32_t g = 0u; g < plan->l; ++g) {
            if (!grp_has_erasure[g] && syn_basis[b][g] != 0u) {
                return false;
            }
        }
    }

    uint16_t pool[kLrcMaxNodes];
    uint32_t pool_cnt = 0u;
    for (uint32_t u = 0u; u < plan->n; ++u) {
        if (ctx->is_erased[u]) {
            continue;
        }
        const uint32_t g = node_group_of(plan, u);
        if (g >= plan->l || grp_has_erasure[g]) {
            pool[pool_cnt++] = static_cast<uint16_t>(u);
        }
    }
    if (pool_cnt < 3u) {
        return false;
    }

    uint32_t cand[MaxM];
    for (uint32_t i = 0u; i < er_cnt; ++i) {
        cand[i] = ctx->erased_nodes[i];
    }

    uint16_t b0[MaxM];
    uint16_t b1[MaxM];
    uint16_t pb0_a0[MaxM];
    uint16_t pb0_a1[MaxM];
    uint16_t c2_red[MaxM];
    uint16_t tmp_v[MaxM];

    for (uint32_t a = 0u; a < pool_cnt && !ctx->terminal_digest_reject; ++a) {
        const uint32_t u0 = pool[a];
        project_h_col(plan, proj, u0, b0);
        uint32_t p0 = m_p;
        for (uint32_t r = 0u; r < m_p; ++r) {
            if (b0[r] != 0u) { p0 = r; break; }
        }
        if (p0 == m_p) { continue; }
        const uint16_t iv0 = field_inv(b0[p0], bits);
        for (uint32_t r = 0u; r < m_p; ++r) {
            if (b0[r] != 0u) { b0[r] = field_mul(b0[r], iv0, bits); }
        }
        apply_erasure_projector(proj, syn_basis[0], pb0_a0);
        const uint16_t f0 = pb0_a0[p0];
        if (f0 != 0u) {
            for (uint32_t r = 0u; r < m_p; ++r) {
                if (b0[r] != 0u) {
                    pb0_a0[r] = static_cast<uint16_t>(pb0_a0[r] ^ field_mul(f0, b0[r], bits));
                }
            }
        }
        for (uint32_t b = a + 1u; b < pool_cnt; ++b) {
            const uint32_t u1 = pool[b];
            project_h_col(plan, proj, u1, b1);
            const uint16_t fc1 = b1[p0];
            if (fc1 != 0u) {
                for (uint32_t r = 0u; r < m_p; ++r) {
                    if (b0[r] != 0u) {
                        b1[r] = static_cast<uint16_t>(b1[r] ^ field_mul(fc1, b0[r], bits));
                    }
                }
            }
            uint32_t p1 = m_p;
            for (uint32_t r = 0u; r < m_p; ++r) {
                if (b1[r] != 0u) { p1 = r; break; }
            }
            if (p1 == m_p) { continue; }
            const uint16_t iv1 = field_inv(b1[p1], bits);
            for (uint32_t r = 0u; r < m_p; ++r) {
                if (b1[r] != 0u) { b1[r] = field_mul(b1[r], iv1, bits); }
            }
            const uint16_t f1 = pb0_a0[p1];
            for (uint32_t r = 0u; r < m_p; ++r) {
                pb0_a1[r] = (f1 != 0u && b1[r] != 0u)
                    ? static_cast<uint16_t>(pb0_a0[r] ^ field_mul(f1, b1[r], bits))
                    : pb0_a0[r];
            }
            for (uint32_t c = b + 1u; c < pool_cnt; ++c) {
                const uint32_t u2 = pool[c];
                project_h_col(plan, proj, u2, c2_red);
                const uint16_t fc2_0 = c2_red[p0];
                if (fc2_0 != 0u) {
                    for (uint32_t r = 0u; r < m_p; ++r) {
                        if (b0[r] != 0u) {
                            c2_red[r] = static_cast<uint16_t>(c2_red[r] ^ field_mul(fc2_0, b0[r], bits));
                        }
                    }
                }
                const uint16_t fc2_1 = c2_red[p1];
                if (fc2_1 != 0u) {
                    for (uint32_t r = 0u; r < m_p; ++r) {
                        if (b1[r] != 0u) {
                            c2_red[r] = static_cast<uint16_t>(c2_red[r] ^ field_mul(fc2_1, b1[r], bits));
                        }
                    }
                }
                if (!vec_in_span_1_nonzero_col(pb0_a1, c2_red, m_p, bits)) {
                    continue;
                }
                bool all_k = true;
                for (uint32_t k = 1u; k < proj_dim; ++k) {
                    apply_erasure_projector(proj, syn_basis[k], tmp_v);
                    const uint16_t fk0 = tmp_v[p0];
                    if (fk0 != 0u) {
                        for (uint32_t r = 0u; r < m_p; ++r) {
                            if (b0[r] != 0u) {
                                tmp_v[r] = static_cast<uint16_t>(tmp_v[r] ^ field_mul(fk0, b0[r], bits));
                            }
                        }
                    }
                    const uint16_t fk1 = tmp_v[p1];
                    if (fk1 != 0u) {
                        for (uint32_t r = 0u; r < m_p; ++r) {
                            if (b1[r] != 0u) {
                                tmp_v[r] = static_cast<uint16_t>(tmp_v[r] ^ field_mul(fk1, b1[r], bits));
                            }
                        }
                    }
                    if (!vec_in_span_1_nonzero_col(tmp_v, c2_red, m_p, bits)) {
                        all_k = false;
                        break;
                    }
                }
                if (!all_k) {
                    continue;
                }
                cand[er_cnt]      = u0;
                cand[er_cnt + 1u] = u1;
                cand[er_cnt + 2u] = u2;
                if (try_accept_scalar_candidate(ctx, cand, er_cnt + 3u, 3u, out_err_nodes, out_err_cnt)) {
                    return true;
                }
            }
        }
    }
    return false;
}

template <uint32_t MaxM>
LYNX_NOINLINE bool search_mixed_e3_probes_impl(
    ScalarSearchCtx*        ctx,
    const ErasureProjector* proj,
    const uint16_t          syn_basis[kMaxBasisDim][kMaxScalarSynRows],
    uint32_t                proj_dim,
    uint32_t                er_delta,
    uint32_t                out_err_nodes[8],
    uint32_t*               out_err_cnt) noexcept {
    const LrcPlan* plan   = ctx->plan;
    const uint32_t m_rows = plan->l + plan->r;
    const uint32_t m_p    = proj->m_proj;
    const uint32_t bits   = plan->base_field_bits;
    const uint32_t er_cnt = ctx->erased_count;
    const uint32_t r_lim  = plan->r - 1u;

    bool grp_has_erasure[MaxM];
    std::memset(grp_has_erasure, 0, static_cast<std::size_t>(plan->l) * sizeof(bool));
    for (uint32_t i = 0u; i < er_cnt; ++i) {
        const uint32_t g = node_group_of(plan, ctx->erased_nodes[i]);
        if (g < plan->l) {
            grp_has_erasure[g] = true;
        }
    }

    /* Erased-group & global survivor pool (every node added from pool raises Delta by +1) */
    uint16_t pool[kLrcMaxNodes];
    uint32_t pool_cnt = 0u;
    for (uint32_t u = 0u; u < plan->n; ++u) {
        if (ctx->is_erased[u]) {
            continue;
        }
        const uint32_t g = node_group_of(plan, u);
        if (g >= plan->l || grp_has_erasure[g]) {
            pool[pool_cnt++] = static_cast<uint16_t>(u);
        }
    }

    uint32_t cand[MaxM];
    for (uint32_t i = 0u; i < er_cnt; ++i) {
        cand[i] = ctx->erased_nodes[i];
    }

    const uint32_t num_probes = (proj_dim == 1u) ? 1u : 19u;
    uint16_t syn_or_col0[MaxM];
    uint16_t col1[MaxM];
    uint16_t col2[MaxM];
    uint16_t proj_s[MaxM];
    uint16_t rem_p[MaxM];
    uint16_t ch0[MaxM];

    for (uint32_t pk = 1u; pk <= num_probes && !ctx->terminal_digest_reject; ++pk) {
        build_vandermonde_probe(syn_basis, proj_dim, m_rows, bits, static_cast<uint16_t>(pk), syn_or_col0);
        apply_erasure_projector(proj, syn_or_col0, proj_s);

        uint32_t intact_act[3]{};
        uint16_t intact_amp[3]{};
        uint32_t intact_cnt = 0u;
        for (uint32_t g = 0u; g < plan->l; ++g) {
            if (!grp_has_erasure[g] && syn_or_col0[g] != 0u) {
                if (intact_cnt == 3u) {
                    intact_cnt = 4u;
                    break;
                }
                intact_act[intact_cnt] = g;
                intact_amp[intact_cnt] = syn_or_col0[g];
                ++intact_cnt;
            }
        }
        if (intact_cnt > 3u) {
            continue;
        }
        uint16_t* const col0 = syn_or_col0;

        /* M3: 3 distinct active intact groups (1 error per group) */
        if (intact_cnt == 3u) {
            const uint32_t g0 = intact_act[0], g1 = intact_act[1], g2 = intact_act[2];
            const uint16_t a0 = intact_amp[0], a1 = intact_amp[1], a2 = intact_amp[2];
            const uint32_t n0 = plan->group_sizes[g0] + 1u;
            const uint32_t n1 = plan->group_sizes[g1] + 1u;
            const uint32_t n2 = plan->group_sizes[g2] + 1u;
            for (uint32_t s0 = 0u; s0 < n0 && !ctx->terminal_digest_reject; ++s0) {
                const uint32_t u0 = group_slot_to_ext(plan, g0, s0);
                project_h_col(plan, proj, u0, col0);
                for (uint32_t s1 = 0u; s1 < n1; ++s1) {
                    const uint32_t u1 = group_slot_to_ext(plan, g1, s1);
                    project_h_col(plan, proj, u1, col1);
                    for (uint32_t s2 = 0u; s2 < n2; ++s2) {
                        const uint32_t u2 = group_slot_to_ext(plan, g2, s2);
                        project_h_col(plan, proj, u2, col2);
                        bool ok = true;
                        for (uint32_t r = 0u; r < m_p; ++r) {
                            const uint16_t pred = static_cast<uint16_t>(
                                field_mul(col0[r], a0, bits) ^
                                field_mul(col1[r], a1, bits) ^
                                field_mul(col2[r], a2, bits));
                            if (pred != proj_s[r]) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) {
                            cand[er_cnt]      = u0;
                            cand[er_cnt + 1u] = u1;
                            cand[er_cnt + 2u] = u2;
                            if (try_accept_scalar_candidate(ctx, cand, er_cnt + 3u, 3u, out_err_nodes, out_err_cnt)) { return true; }
                        }
                    }
                }
            }
        } else if (intact_cnt == 2u && (er_delta + 1u <= r_lim)) {
            const uint32_t g0 = intact_act[0], g1 = intact_act[1];
            const uint16_t a0 = intact_amp[0], a1 = intact_amp[1];
            const uint32_t n0 = plan->group_sizes[g0] + 1u;
            const uint32_t n1 = plan->group_sizes[g1] + 1u;

            /* M2a: 1 in g0 + 1 in g1 + 1 in erased/global pool */
            for (uint32_t s0 = 0u; s0 < n0 && !ctx->terminal_digest_reject; ++s0) {
                const uint32_t u0 = group_slot_to_ext(plan, g0, s0);
                project_h_col(plan, proj, u0, col0);
                for (uint32_t s1 = 0u; s1 < n1; ++s1) {
                    const uint32_t u1 = group_slot_to_ext(plan, g1, s1);
                    project_h_col(plan, proj, u1, col1);
                    for (uint32_t r = 0u; r < m_p; ++r) {
                        rem_p[r] = static_cast<uint16_t>(
                            proj_s[r] ^ field_mul(col0[r], a0, bits) ^ field_mul(col1[r], a1, bits));
                    }
                    for (uint32_t pi = 0u; pi < pool_cnt; ++pi) {
                        const uint32_t u2 = pool[pi];
                        project_h_col(plan, proj, u2, col2);
                        if (vec_collinear_1(rem_p, col2, m_p, bits)) {
                            cand[er_cnt]      = u0;
                            cand[er_cnt + 1u] = u1;
                            cand[er_cnt + 2u] = u2;
                            if (try_accept_scalar_candidate(ctx, cand, er_cnt + 3u, 3u, out_err_nodes, out_err_cnt)) { return true; }
                        }
                    }
                }
            }

            /* M2b: 1 in sg + 2 in ot (nonzero-agg pair in an intact group) */
            for (uint32_t side = 0u; side < 2u && !ctx->terminal_digest_reject; ++side) {
                const uint32_t sg   = (side == 0u) ? g0 : g1;
                const uint32_t ot   = (side == 0u) ? g1 : g0;
                const uint16_t a_sg = (side == 0u) ? a0 : a1;
                const uint16_t a_ot = (side == 0u) ? a1 : a0;
                const uint32_t n_sg = plan->group_sizes[sg] + 1u;
                const uint32_t n_ot = plan->group_sizes[ot] + 1u;
                for (uint32_t ss = 0u; ss < n_sg; ++ss) {
                    const uint32_t us = group_slot_to_ext(plan, sg, ss);
                    project_h_col(plan, proj, us, col0);
                    for (uint32_t i1 = 0u; i1 < n_ot; ++i1) {
                        const uint32_t u1 = group_slot_to_ext(plan, ot, i1);
                        project_h_col(plan, proj, u1, col1);
                        for (uint32_t i2 = i1 + 1u; i2 < n_ot; ++i2) {
                            const uint32_t u2 = group_slot_to_ext(plan, ot, i2);
                            project_h_col(plan, proj, u2, col2);
                            for (uint32_t r = 0u; r < m_p; ++r) {
                                rem_p[r] = static_cast<uint16_t>(
                                    proj_s[r] ^ field_mul(col0[r], a_sg, bits) ^ field_mul(col2[r], a_ot, bits));
                                ch0[r] = static_cast<uint16_t>(col1[r] ^ col2[r]);
                            }
                            if (vec_collinear_1(rem_p, ch0, m_p, bits)) {
                                cand[er_cnt]      = us;
                                cand[er_cnt + 1u] = u1;
                                cand[er_cnt + 2u] = u2;
                                if (try_accept_scalar_candidate(ctx, cand, er_cnt + 3u, 3u, out_err_nodes, out_err_cnt)) { return true; }
                            }
                        }
                    }
                }
            }
        } else if (intact_cnt == 1u) {
            const uint32_t g0 = intact_act[0];
            const uint16_t a0 = intact_amp[0];
            const uint32_t n0 = plan->group_sizes[g0] + 1u;

            /* M1a: 1 in g0 + (2 in pool OR 2 zero-agg in another intact group g1 != g0) */
            for (uint32_t s0 = 0u; s0 < n0 && !ctx->terminal_digest_reject; ++s0) {
                const uint32_t u0 = group_slot_to_ext(plan, g0, s0);
                project_h_col(plan, proj, u0, col0);
                for (uint32_t r = 0u; r < m_p; ++r) {
                    rem_p[r] = static_cast<uint16_t>(proj_s[r] ^ field_mul(col0[r], a0, bits));
                }
                if (er_delta + 2u <= r_lim) {
                    for (uint32_t a = 0u; a < pool_cnt && !ctx->terminal_digest_reject; ++a) {
                        const uint32_t u1 = pool[a];
                        project_h_col(plan, proj, u1, col1);
                        for (uint32_t b = a + 1u; b < pool_cnt; ++b) {
                            const uint32_t u2 = pool[b];
                            project_h_col(plan, proj, u2, col2);
                            if (vec_in_span_2(rem_p, col1, col2, m_p, bits)) {
                                cand[er_cnt]      = u0;
                                cand[er_cnt + 1u] = u1;
                                cand[er_cnt + 2u] = u2;
                                if (try_accept_scalar_candidate(ctx, cand, er_cnt + 3u, 3u, out_err_nodes, out_err_cnt)) { return true; }
                            }
                        }
                    }
                }
                if (er_delta + 1u <= r_lim) {
                    for (uint32_t g1 = 0u; g1 < plan->l; ++g1) {
                        if (g1 == g0 || grp_has_erasure[g1]) {
                            continue;
                        }
                        const uint32_t n1 = plan->group_sizes[g1] + 1u;
                        for (uint32_t i1 = 0u; i1 < n1; ++i1) {
                            const uint32_t u1 = group_slot_to_ext(plan, g1, i1);
                            project_h_col(plan, proj, u1, col1);
                            for (uint32_t i2 = i1 + 1u; i2 < n1; ++i2) {
                                const uint32_t u2 = group_slot_to_ext(plan, g1, i2);
                                project_h_col(plan, proj, u2, col2);
                                for (uint32_t r = 0u; r < m_p; ++r) {
                                    ch0[r] = static_cast<uint16_t>(col1[r] ^ col2[r]);
                                }
                                if (vec_collinear_1(rem_p, ch0, m_p, bits)) {
                                    cand[er_cnt]      = u0;
                                    cand[er_cnt + 1u] = u1;
                                    cand[er_cnt + 2u] = u2;
                                    if (try_accept_scalar_candidate(ctx, cand, er_cnt + 3u, 3u, out_err_nodes, out_err_cnt)) { return true; }
                                }
                            }
                        }
                    }
                }
            }

            /* M1b (2 in g0 + 1 in pool) & M1c (3 in g0 nonzero-agg): require er_delta + 2 <= r - 1 */
            if (er_delta + 2u <= r_lim) {
                for (uint32_t i0 = 0u; i0 < n0 && !ctx->terminal_digest_reject; ++i0) {
                    const uint32_t u0 = group_slot_to_ext(plan, g0, i0);
                    project_h_col(plan, proj, u0, col0);
                    for (uint32_t i1 = i0 + 1u; i1 < n0; ++i1) {
                        const uint32_t u1 = group_slot_to_ext(plan, g0, i1);
                        project_h_col(plan, proj, u1, col1);
                        for (uint32_t r = 0u; r < m_p; ++r) {
                            rem_p[r] = static_cast<uint16_t>(proj_s[r] ^ field_mul(col1[r], a0, bits));
                            ch0[r]   = static_cast<uint16_t>(col0[r] ^ col1[r]);
                        }
                        for (uint32_t pi = 0u; pi < pool_cnt; ++pi) {
                            const uint32_t u2 = pool[pi];
                            project_h_col(plan, proj, u2, col2);
                            if (vec_in_span_2(rem_p, ch0, col2, m_p, bits)) {
                                cand[er_cnt]      = u0;
                                cand[er_cnt + 1u] = u1;
                                cand[er_cnt + 2u] = u2;
                                if (try_accept_scalar_candidate(ctx, cand, er_cnt + 3u, 3u, out_err_nodes, out_err_cnt)) { return true; }
                            }
                        }
                        for (uint32_t i2 = i1 + 1u; i2 < n0; ++i2) {
                            const uint32_t u2 = group_slot_to_ext(plan, g0, i2);
                            project_h_col(plan, proj, u2, col2);
                            for (uint32_t r = 0u; r < m_p; ++r) {
                                const uint16_t c2v = col2[r];
                                rem_p[r] = static_cast<uint16_t>(proj_s[r] ^ field_mul(c2v, a0, bits));
                                ch0[r]   = static_cast<uint16_t>(col0[r] ^ c2v);
                                col2[r]  = static_cast<uint16_t>(col1[r] ^ c2v);
                            }
                            if (vec_in_span_2(rem_p, ch0, col2, m_p, bits)) {
                                cand[er_cnt]      = u0;
                                cand[er_cnt + 1u] = u1;
                                cand[er_cnt + 2u] = u2;
                                if (try_accept_scalar_candidate(ctx, cand, er_cnt + 3u, 3u, out_err_nodes, out_err_cnt)) { return true; }
                            }
                        }
                    }
                }
            }
        } else if (intact_cnt == 0u && (er_delta + 2u <= r_lim)) {
            /* M0b (2 zero-agg in intact g + 1 in pool) & M0a (3 zero-agg in intact g) */
            for (uint32_t g = 0u; g < plan->l; ++g) {
                if (grp_has_erasure[g]) {
                    continue;
                }
                const uint32_t ng = plan->group_sizes[g] + 1u;
                for (uint32_t i0 = 0u; i0 < ng && !ctx->terminal_digest_reject; ++i0) {
                    const uint32_t u0 = group_slot_to_ext(plan, g, i0);
                    project_h_col(plan, proj, u0, col0);
                    for (uint32_t i1 = i0 + 1u; i1 < ng; ++i1) {
                        const uint32_t u1 = group_slot_to_ext(plan, g, i1);
                        project_h_col(plan, proj, u1, col1);
                        for (uint32_t r = 0u; r < m_p; ++r) {
                            ch0[r] = static_cast<uint16_t>(col0[r] ^ col1[r]);
                        }
                        for (uint32_t pi = 0u; pi < pool_cnt; ++pi) {
                            const uint32_t u2 = pool[pi];
                            project_h_col(plan, proj, u2, col2);
                            if (vec_in_span_2(proj_s, ch0, col2, m_p, bits)) {
                                cand[er_cnt]      = u0;
                                cand[er_cnt + 1u] = u1;
                                cand[er_cnt + 2u] = u2;
                                if (try_accept_scalar_candidate(ctx, cand, er_cnt + 3u, 3u, out_err_nodes, out_err_cnt)) { return true; }
                            }
                        }
                        for (uint32_t i2 = i1 + 1u; i2 < ng; ++i2) {
                            const uint32_t u2 = group_slot_to_ext(plan, g, i2);
                            project_h_col(plan, proj, u2, col2);
                            for (uint32_t r = 0u; r < m_p; ++r) {
                                const uint16_t c2v = col2[r];
                                ch0[r]   = static_cast<uint16_t>(col0[r] ^ c2v);
                                rem_p[r] = static_cast<uint16_t>(col1[r] ^ c2v);
                            }
                            if (vec_in_span_2(proj_s, ch0, rem_p, m_p, bits)) {
                                cand[er_cnt]      = u0;
                                cand[er_cnt + 1u] = u1;
                                cand[er_cnt + 2u] = u2;
                                if (try_accept_scalar_candidate(ctx, cand, er_cnt + 3u, 3u, out_err_nodes, out_err_cnt)) { return true; }
                            }
                        }
                    }
                }
            }
        }
    }
    return false;
}

bool search_mixed_e3_pmds(
    ScalarSearchCtx*        ctx,
    const ErasureProjector* proj,
    const uint16_t          syn_basis[kMaxBasisDim][kMaxScalarSynRows],
    uint32_t                proj_dim,
    uint32_t                er_delta,
    uint32_t                out_err_nodes[8],
    uint32_t*               out_err_cnt) noexcept {
    const LrcPlan* plan   = ctx->plan;
    const uint32_t m_rows = plan->l + plan->r;
    if (plan->n > kLrcMaxNodes || m_rows > kMaxScalarSynRows || proj->m_proj > kMaxScalarSynRows) {
        return false;
    }
    if (m_rows <= 24u && proj->m_proj <= 24u) {
        if (plan->r == 4u && er_delta == 0u &&
            search_mixed_e3_m0c_impl<24u>(ctx, proj, syn_basis, proj_dim, out_err_nodes, out_err_cnt)) {
            return true;
        }
        if (ctx->terminal_digest_reject) {
            return false;
        }
        return search_mixed_e3_probes_impl<24u>(
            ctx, proj, syn_basis, proj_dim, er_delta, out_err_nodes, out_err_cnt);
    }
    if (plan->r == 4u && er_delta == 0u &&
        search_mixed_e3_m0c_impl<kMaxScalarSynRows>(ctx, proj, syn_basis, proj_dim, out_err_nodes, out_err_cnt)) {
        return true;
    }
    if (ctx->terminal_digest_reject) {
        return false;
    }
    return search_mixed_e3_probes_impl<kMaxScalarSynRows>(
        ctx, proj, syn_basis, proj_dim, er_delta, out_err_nodes, out_err_cnt);
}

LYNX_NOINLINE bool collect_generalized_mk_support(
    const ScalarSearchCtx*  ctx,
    const ErasureProjector* proj,
    const uint16_t          echelon[kMaxBasisDim][kMaxScalarSynRows],
    const uint32_t          piv_row[kMaxBasisDim],
    uint32_t                active_dim,
    uint32_t                out_mk_errs[8],
    uint32_t*               out_mk_cnt) noexcept {
    *out_mk_cnt = 0u;
    const LrcPlan* plan   = ctx->plan;
    const uint32_t m_rows = plan->l + plan->r;
    const uint32_t er_cnt = ctx->erased_count;
    const uint32_t m_eff  = (er_cnt == 0u) ? m_rows : proj->m_proj;
    const uint32_t bits   = plan->base_field_bits;

    if (!(ctx->mode == LYNX_EC_AUTH_PMDS && active_dim >= 1u && active_dim <= 8u &&
          (ctx->max_errors_cap == 0u || active_dim <= ctx->max_errors_cap) &&
          (er_cnt + active_dim <= m_rows))) {
        return false;
    }

    uint32_t mk_cnt = 0u;
    uint16_t vec[kMaxScalarSynRows];
    for (uint32_t w = 0u; w < plan->n; ++w) {
        if (ctx->is_erased[w]) {
            continue;
        }
        if (er_cnt == 0u) {
            for (uint32_t r = 0u; r < m_eff; ++r) {
                vec[r] = h_entry(plan, r, w);
            }
        } else {
            project_h_col(plan, proj, w, vec);
        }
        uint16_t col_nz = 0u;
        for (uint32_t r = 0u; r < m_eff; ++r) {
            col_nz = static_cast<uint16_t>(col_nz | vec[r]);
        }
        if (col_nz == 0u) {
            continue;
        }
        for (uint32_t i = 0u; i < active_dim; ++i) {
            const uint16_t f = vec[piv_row[i]];
            if (f == 0u) {
                continue;
            }
            for (uint32_t r = 0u; r < m_eff; ++r) {
                if (echelon[i][r] != 0u) {
                    vec[r] = static_cast<uint16_t>(vec[r] ^ field_mul(f, echelon[i][r], bits));
                }
            }
        }
        uint16_t rem_nz = 0u;
        for (uint32_t r = 0u; r < m_eff; ++r) {
            rem_nz = static_cast<uint16_t>(rem_nz | vec[r]);
        }
        if (rem_nz == 0u) {
            if (mk_cnt < 8u) {
                out_mk_errs[mk_cnt] = w;
            }
            ++mk_cnt;
        }
    }
    if (mk_cnt == active_dim) {
        *out_mk_cnt = mk_cnt;
        return true;
    }
    return false;
}

/* Search e in {1, 2, 3} with er_cnt == 0 using already-populated ctx->syn_basis / ctx->basis_dim. */
LYNX_NOINLINE bool find_scalar_no_erasure_from_basis(
    ScalarSearchCtx* ctx,
    bool             already_tried_mk,
    uint32_t         out_err_nodes[8],
    uint32_t*        out_err_cnt) noexcept {
    const LrcPlan* plan      = ctx->plan;
    const uint32_t m_rows    = plan->l + plan->r;
    const uint32_t bits      = plan->base_field_bits;
    const uint32_t basis_dim = ctx->basis_dim;
    if (basis_dim == 0u || ctx->syn_basis == nullptr) {
        return false;
    }
    const uint32_t bdd_max_e = (plan->distance - 1u) / 2u;

    /* 1. Try e = 1 */
    const bool allow_e1 =
        (1u <= m_rows) &&
        ((ctx->mode == LYNX_EC_BOUNDED_DISTANCE && bdd_max_e >= 1u) ||
         (ctx->mode == LYNX_EC_AUTH_PMDS));
    if (allow_e1 && basis_dim == 1u) {
        for (uint32_t u = 0u; u < plan->n; ++u) {
            if (!lane_col_matches(plan, ctx->syn_basis[0], u)) {
                continue;
            }
            const uint32_t cand[1] = {u};
            if (try_accept_scalar_candidate(ctx, cand, 1u, 1u, out_err_nodes, out_err_cnt)) {
                return true;
            }
            if (ctx->terminal_digest_reject) {
                return false;
            }
        }
    }

    /* 2. Try e = 2 */
    const bool allow_e2 =
        (ctx->max_errors_cap == 0u || ctx->max_errors_cap >= 2u) &&
        (2u <= m_rows) &&
        ((ctx->mode == LYNX_EC_BOUNDED_DISTANCE && bdd_max_e >= 2u) ||
         (ctx->mode == LYNX_EC_AUTH_PMDS));
    if (allow_e2 && basis_dim <= 2u) {
        for (uint32_t u = 0u; u < plan->n; ++u) {
            for (uint32_t v = u + 1u; v < plan->n; ++v) {
                bool match_all = true;
                for (uint32_t b = 0u; b < basis_dim; ++b) {
                    if (!lane_pair_matches(plan, ctx->syn_basis[b], u, v)) {
                        match_all = false;
                        break;
                    }
                }
                if (!match_all) {
                    continue;
                }
                const uint32_t cand[2] = {u, v};
                if (try_accept_scalar_candidate(ctx, cand, 2u, 2u, out_err_nodes, out_err_cnt)) {
                    return true;
                }
                if (ctx->terminal_digest_reject) {
                    return false;
                }
            }
        }
    }

    if (ctx->terminal_digest_reject || ctx->mode != LYNX_EC_AUTH_PMDS) {
        return false;
    }

    /* 3.0 Generalized MK when caller passed pre-extracted basis without echelon (e.g. P308 fallback) */
    if (!already_tried_mk && m_rows <= 8u && basis_dim >= 1u &&
        (ctx->max_errors_cap == 0u || basis_dim <= ctx->max_errors_cap) && basis_dim <= m_rows) {
        uint16_t ech8[kMaxBasisDim][8];
        uint32_t piv8[kMaxBasisDim];
        uint32_t edim = 0u;
        for (uint32_t b = 0u; b < basis_dim; ++b) {
            uint16_t vec[8];
            for (uint32_t r = 0u; r < m_rows; ++r) vec[r] = ctx->syn_basis[b][r];
            for (uint32_t i = 0u; i < edim; ++i) {
                const uint16_t f = vec[piv8[i]];
                if (f != 0u) {
                    for (uint32_t r = 0u; r < m_rows; ++r) {
                        if (ech8[i][r] != 0u) vec[r] = static_cast<uint16_t>(vec[r] ^ field_mul(f, ech8[i][r], bits));
                    }
                }
            }
            uint32_t pr = m_rows;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                if (vec[r] != 0u) { pr = r; break; }
            }
            if (pr < m_rows) {
                const uint16_t inv_p = field_inv(vec[pr], bits);
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    ech8[edim][r] = (vec[r] != 0u) ? field_mul(vec[r], inv_p, bits) : 0u;
                }
                piv8[edim++] = pr;
            }
        }
        if (edim == basis_dim) {
            uint32_t mk_errs[8];
            uint32_t mk_cnt = 0u;
            for (uint32_t w = 0u; w < plan->n; ++w) {
                uint16_t vec[8];
                uint16_t nz = 0u;
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    vec[r] = h_entry(plan, r, w);
                    nz = static_cast<uint16_t>(nz | vec[r]);
                }
                if (nz == 0u) continue;
                for (uint32_t i = 0u; i < edim; ++i) {
                    const uint16_t f = vec[piv8[i]];
                    if (f != 0u) {
                        for (uint32_t r = 0u; r < m_rows; ++r) {
                            if (ech8[i][r] != 0u) vec[r] = static_cast<uint16_t>(vec[r] ^ field_mul(f, ech8[i][r], bits));
                        }
                    }
                }
                uint16_t rem_nz = 0u;
                for (uint32_t r = 0u; r < m_rows; ++r) rem_nz = static_cast<uint16_t>(rem_nz | vec[r]);
                if (rem_nz == 0u) {
                    if (mk_cnt < 8u) mk_errs[mk_cnt] = w;
                    ++mk_cnt;
                }
            }
            if (mk_cnt == basis_dim) {
                if (try_accept_scalar_candidate(ctx, mk_errs, mk_cnt, mk_cnt, out_err_nodes, out_err_cnt)) {
                    return true;
                }
                if (ctx->terminal_digest_reject) {
                    return false;
                }
            }
        }
    }

    /* Deterministic Vandermonde probes across basis lanes (guarantees simultaneous non-cancellation!) */
    const uint32_t num_probes = (basis_dim == 1u) ? 1u : ((basis_dim <= 4u) ? 19u : 29u);
    uint16_t syn_probe[kMaxScalarSynRows];

    /* 3a. Zero-Search Inverse-Frobenius Singleton Locator on 300 32+4+4 (s == 0, e = 1..4) */
    if (plan->variant == LRC_VAR_P300_SUMRANK &&
        plan->k == 32u && plan->l == 4u && plan->r == 4u) {
        for (uint32_t pk = 1u; pk <= num_probes && !ctx->terminal_digest_reject; ++pk) {
            build_vandermonde_probe(ctx->syn_basis, ctx->basis_dim, m_rows, bits, static_cast<uint16_t>(pk), syn_probe);
            uint32_t inv_nodes[4];
            uint32_t inv_cnt = 0u;
            if (locate_inv_frobenius_300(plan, syn_probe, inv_nodes, &inv_cnt)) {
                if (try_accept_scalar_candidate(ctx, inv_nodes, inv_cnt, inv_cnt, out_err_nodes, out_err_cnt)) { return true; }
            }
        }
    }

    /* 3b. Cross-group, same-group & pure-global e = 3 (and 4-global) authenticated PMDS locator (all r in 1..4) */
    if (!ctx->terminal_digest_reject &&
        (ctx->max_errors_cap == 0u || ctx->max_errors_cap >= 3u) && (3u <= m_rows)) {
        if (true) {
            for (uint32_t pk = 1u; pk <= num_probes && !ctx->terminal_digest_reject; ++pk) {
                build_vandermonde_probe(ctx->syn_basis, ctx->basis_dim, m_rows, bits, static_cast<uint16_t>(pk), syn_probe);

                uint32_t active_g[kMaxScalarGroups];
                uint32_t active_cnt = 0u;
                for (uint32_t g = 0u; g < plan->l; ++g) {
                    if (syn_probe[g] != 0u) {
                        active_g[active_cnt++] = g;
                    }
                }

                /* Case A: 3 distinct active local groups (1 error per group, Delta = 0 -> valid for ALL r >= 1) */
                if (active_cnt == 3u) {
                    const uint32_t g0 = active_g[0], g1 = active_g[1], g2 = active_g[2];
                    const uint16_t a0 = syn_probe[g0], a1 = syn_probe[g1], a2 = syn_probe[g2];
                    const uint32_t n0 = plan->group_sizes[g0] + 1u;
                    const uint32_t n1 = plan->group_sizes[g1] + 1u;
                    const uint32_t n2 = plan->group_sizes[g2] + 1u;
                    for (uint32_t s0 = 0u; s0 < n0 && !ctx->terminal_digest_reject; ++s0) {
                        const uint32_t u0 = group_slot_to_ext(plan, g0, s0);
                        uint16_t rem0[4];
                        for (uint32_t j = 0u; j < plan->r; ++j) {
                            rem0[j] = static_cast<uint16_t>(
                                syn_probe[plan->l + j] ^ field_mul(h_entry(plan, plan->l + j, u0), a0, bits));
                        }
                        for (uint32_t s1 = 0u; s1 < n1; ++s1) {
                            const uint32_t u1 = group_slot_to_ext(plan, g1, s1);
                            uint16_t rem1[4];
                            for (uint32_t j = 0u; j < plan->r; ++j) {
                                rem1[j] = static_cast<uint16_t>(
                                    rem0[j] ^ field_mul(h_entry(plan, plan->l + j, u1), a1, bits));
                            }
                            for (uint32_t s2 = 0u; s2 < n2; ++s2) {
                                const uint32_t u2 = group_slot_to_ext(plan, g2, s2);
                                bool ok = true;
                                for (uint32_t j = 0u; j < plan->r; ++j) {
                                    if (field_mul(h_entry(plan, plan->l + j, u2), a2, bits) != rem1[j]) {
                                        ok = false;
                                        break;
                                    }
                                }
                                if (ok) {
                                    uint32_t cand[3] = {u0, u1, u2};
                                    if (try_accept_scalar_candidate(ctx, cand, 3u, 3u, out_err_nodes, out_err_cnt)) { return true; }
                                }
                            }
                        }
                    }
                }

                /* Case B: 2 distinct active groups (1+1+global OR 1+2 split; Delta = 1 -> valid for r >= 2) */
                if (active_cnt == 2u && plan->r >= 2u) {
                    const uint32_t g0 = active_g[0], g1 = active_g[1];
                    const uint16_t a0 = syn_probe[g0], a1 = syn_probe[g1];
                    const uint32_t n0 = plan->group_sizes[g0] + 1u;
                    const uint32_t n1 = plan->group_sizes[g1] + 1u;
                    /* Subcase B1: 1 in g0 + 1 in g1 + 1 global P_j */
                    for (uint32_t s0 = 0u; s0 < n0 && !ctx->terminal_digest_reject; ++s0) {
                        const uint32_t u0 = group_slot_to_ext(plan, g0, s0);
                        for (uint32_t s1 = 0u; s1 < n1; ++s1) {
                            const uint32_t u1 = group_slot_to_ext(plan, g1, s1);
                            uint32_t nz_cnt = 0u;
                            uint32_t nz_j   = 0u;
                            for (uint32_t j = 0u; j < plan->r; ++j) {
                                const uint16_t v = static_cast<uint16_t>(
                                    syn_probe[plan->l + j] ^
                                    field_mul(h_entry(plan, plan->l + j, u0), a0, bits) ^
                                    field_mul(h_entry(plan, plan->l + j, u1), a1, bits));
                                if (v != 0u) {
                                    ++nz_cnt;
                                    nz_j = j;
                                }
                            }
                            if (nz_cnt == 1u) {
                                uint32_t cand[3] = {u0, u1, plan->k + plan->l + nz_j};
                                if (try_accept_scalar_candidate(ctx, cand, 3u, 3u, out_err_nodes, out_err_cnt)) { return true; }
                            }
                        }
                    }
                    /* Subcase B2: 1 in sg + 2 in ot */
                    for (uint32_t side = 0u; side < 2u && !ctx->terminal_digest_reject; ++side) {
                        const uint32_t sg = (side == 0u) ? g0 : g1;
                        const uint32_t ot = (side == 0u) ? g1 : g0;
                        const uint16_t a_sg = syn_probe[sg];
                        const uint16_t a_ot = syn_probe[ot];
                        const uint32_t n_sg = plan->group_sizes[sg] + 1u;
                        const uint32_t n_ot = plan->group_sizes[ot] + 1u;
                        for (uint32_t s_s = 0u; s_s < n_sg; ++s_s) {
                            const uint32_t us = group_slot_to_ext(plan, sg, s_s);
                            uint16_t rem[4];
                            for (uint32_t j = 0u; j < plan->r; ++j) {
                                rem[j] = static_cast<uint16_t>(
                                    syn_probe[plan->l + j] ^ field_mul(h_entry(plan, plan->l + j, us), a_sg, bits));
                            }
                            for (uint32_t i = 0u; i < n_ot; ++i) {
                                const uint32_t ui = group_slot_to_ext(plan, ot, i);
                                for (uint32_t k = i + 1u; k < n_ot; ++k) {
                                    const uint32_t uk = group_slot_to_ext(plan, ot, k);
                                    uint16_t ei = 0u;
                                    bool got_ei = false;
                                    bool ok = true;
                                    for (uint32_t j = 0u; j < plan->r; ++j) {
                                        const uint16_t hi = h_entry(plan, plan->l + j, ui);
                                        const uint16_t hk = h_entry(plan, plan->l + j, uk);
                                        const uint16_t rhs0 = static_cast<uint16_t>(rem[j] ^ field_mul(hk, a_ot, bits));
                                        const uint16_t ch   = static_cast<uint16_t>(hi ^ hk);
                                        if (ch == 0u) {
                                            if (rhs0 != 0u) { ok = false; break; }
                                        } else if (!got_ei) {
                                            ei = field_mul(rhs0, field_inv(ch, bits), bits);
                                            got_ei = true;
                                        } else {
                                            if (field_mul(ei, ch, bits) != rhs0) { ok = false; break; }
                                        }
                                    }
                                    if (ok && got_ei && ei != 0u && ei != a_ot) {
                                        uint32_t cand[3] = {us, ui, uk};
                                        if (try_accept_scalar_candidate(ctx, cand, 3u, 3u, out_err_nodes, out_err_cnt)) { return true; }
                                    }
                                }
                            }
                        }
                    }
                }

                /* Case C: 1 active local group (C2 valid for r >= 2; C1/C3/C4 require Delta = 2 => r >= 3) */
                if (active_cnt == 1u && plan->r >= 2u) {
                    const uint32_t g0 = active_g[0];
                    const uint16_t a0 = syn_probe[g0];
                    const uint32_t n0 = plan->group_sizes[g0] + 1u;
                    for (uint32_t s0 = 0u; s0 < n0 && !ctx->terminal_digest_reject; ++s0) {
                        const uint32_t u0 = group_slot_to_ext(plan, g0, s0);
                        uint16_t rem[4];
                        uint32_t nz_cnt = 0u;
                        uint32_t nz_j[4];
                        for (uint32_t j = 0u; j < plan->r; ++j) {
                            rem[j] = static_cast<uint16_t>(
                                syn_probe[plan->l + j] ^ field_mul(h_entry(plan, plan->l + j, u0), a0, bits));
                            if (rem[j] != 0u) {
                                nz_j[nz_cnt++] = j;
                            }
                        }
                        /* Subcase C1: 1 in g0 + 2 global parities (Delta = 2 => r >= 3) */
                        if (plan->r >= 3u && nz_cnt == 2u) {
                            uint32_t cand[3] = {u0, plan->k + plan->l + nz_j[0], plan->k + plan->l + nz_j[1]};
                            if (try_accept_scalar_candidate(ctx, cand, 3u, 3u, out_err_nodes, out_err_cnt)) { return true; }
                        }
                        /* Subcase C2: 1 in g0 + zero-aggregate chord {ui, uk} in ot != g0 (Delta = 1 => r >= 2) */
                        if (nz_cnt > 0u) {
                            for (uint32_t ot = 0u; ot < plan->l; ++ot) {
                                if (ot == g0) {
                                    continue;
                                }
                                const uint32_t n_ot = plan->group_sizes[ot] + 1u;
                                for (uint32_t i = 0u; i < n_ot; ++i) {
                                    const uint32_t ui = group_slot_to_ext(plan, ot, i);
                                    for (uint32_t k = i + 1u; k < n_ot; ++k) {
                                        const uint32_t uk = group_slot_to_ext(plan, ot, k);
                                        uint16_t ch[4];
                                        for (uint32_t j = 0u; j < plan->r; ++j) {
                                            ch[j] = static_cast<uint16_t>(
                                                h_entry(plan, plan->l + j, ui) ^ h_entry(plan, plan->l + j, uk));
                                        }
                                        if (vec_collinear_1(rem, ch, plan->r, bits)) {
                                            uint32_t cand[3] = {u0, ui, uk};
                                            if (try_accept_scalar_candidate(ctx, cand, 3u, 3u, out_err_nodes, out_err_cnt)) { return true; }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (plan->r >= 3u) {
                        /* Subcase C3: 2 in g0 (nonzero-agg e0^e1 = a0) + 1 global P_gj */
                        for (uint32_t i0 = 0u; i0 < n0 && !ctx->terminal_digest_reject; ++i0) {
                            const uint32_t u0 = group_slot_to_ext(plan, g0, i0);
                            for (uint32_t i1 = i0 + 1u; i1 < n0; ++i1) {
                                const uint32_t u1 = group_slot_to_ext(plan, g0, i1);
                                for (uint32_t gj = 0u; gj < plan->r; ++gj) {
                                    uint16_t r_sub[4], c_sub[4];
                                    uint32_t sc = 0u;
                                    for (uint32_t j = 0u; j < plan->r; ++j) {
                                        if (j != gj) {
                                            const uint16_t h0 = h_entry(plan, plan->l + j, u0);
                                            const uint16_t h1 = h_entry(plan, plan->l + j, u1);
                                            r_sub[sc] = static_cast<uint16_t>(
                                                syn_probe[plan->l + j] ^ field_mul(h1, a0, bits));
                                            c_sub[sc] = static_cast<uint16_t>(h0 ^ h1);
                                            ++sc;
                                        }
                                    }
                                    if (vec_collinear_1(r_sub, c_sub, sc, bits)) {
                                        uint32_t cand[3] = {u0, u1, plan->k + plan->l + gj};
                                        if (try_accept_scalar_candidate(ctx, cand, 3u, 3u, out_err_nodes, out_err_cnt)) { return true; }
                                    }
                                }
                            }
                        }
                        /* Subcase C4: 3 in g0 (nonzero-agg e0^e1^e2 = a0) */
                        for (uint32_t i0 = 0u; i0 < n0 && !ctx->terminal_digest_reject; ++i0) {
                            const uint32_t u0 = group_slot_to_ext(plan, g0, i0);
                            for (uint32_t i1 = i0 + 1u; i1 < n0; ++i1) {
                                const uint32_t u1 = group_slot_to_ext(plan, g0, i1);
                                for (uint32_t i2 = i1 + 1u; i2 < n0; ++i2) {
                                    const uint32_t u2 = group_slot_to_ext(plan, g0, i2);
                                    uint16_t c0[4], c1[4], rhs[4];
                                    for (uint32_t j = 0u; j < plan->r; ++j) {
                                        const uint16_t h2 = h_entry(plan, plan->l + j, u2);
                                        c0[j]  = static_cast<uint16_t>(h_entry(plan, plan->l + j, u0) ^ h2);
                                        c1[j]  = static_cast<uint16_t>(h_entry(plan, plan->l + j, u1) ^ h2);
                                        rhs[j] = static_cast<uint16_t>(syn_probe[plan->l + j] ^ field_mul(h2, a0, bits));
                                    }
                                    if (vec_in_span_2(rhs, c0, c1, plan->r, bits)) {
                                        uint32_t cand[3] = {u0, u1, u2};
                                        if (try_accept_scalar_candidate(ctx, cand, 3u, 3u, out_err_nodes, out_err_cnt)) { return true; }
                                    }
                                }
                            }
                        }
                    }
                }

                /* Case D: 0 active local groups (3 or 4 globals, zero-agg pair + 1 global, or zero-agg triple; r >= 3) */
                if (active_cnt == 0u && plan->r >= 3u) {
                    uint32_t nz_cnt = 0u;
                    uint32_t nz_j[4];
                    for (uint32_t j = 0u; j < plan->r; ++j) {
                        if (syn_probe[plan->l + j] != 0u) {
                            nz_j[nz_cnt++] = j;
                        }
                    }
                    if (nz_cnt == 3u) {
                        uint32_t cand[3] = {
                            plan->k + plan->l + nz_j[0],
                            plan->k + plan->l + nz_j[1],
                            plan->k + plan->l + nz_j[2]
                        };
                        if (try_accept_scalar_candidate(ctx, cand, 3u, 3u, out_err_nodes, out_err_cnt)) { return true; }
                    } else if (nz_cnt == 4u && plan->r == 4u) {
                        uint32_t cand[4] = {
                            plan->k + plan->l + nz_j[0],
                            plan->k + plan->l + nz_j[1],
                            plan->k + plan->l + nz_j[2],
                            plan->k + plan->l + nz_j[3]
                        };
                        if (try_accept_scalar_candidate(ctx, cand, 4u, 4u, out_err_nodes, out_err_cnt)) { return true; }
                    }
                    /* Zero-agg chord {ui, uk} in group g + 1 global P_gj */
                    for (uint32_t g = 0u; g < plan->l; ++g) {
                        const uint32_t ng = plan->group_sizes[g] + 1u;
                        for (uint32_t i = 0u; i < ng && !ctx->terminal_digest_reject; ++i) {
                            const uint32_t ui = group_slot_to_ext(plan, g, i);
                            for (uint32_t k = i + 1u; k < ng; ++k) {
                                const uint32_t uk = group_slot_to_ext(plan, g, k);
                                uint16_t ch[4];
                                for (uint32_t j = 0u; j < plan->r; ++j) {
                                    ch[j] = static_cast<uint16_t>(
                                        h_entry(plan, plan->l + j, ui) ^ h_entry(plan, plan->l + j, uk));
                                }
                                for (uint32_t gj = 0u; gj < plan->r; ++gj) {
                                    uint16_t r_sub[4], c_sub[4];
                                    uint32_t sc = 0u;
                                    for (uint32_t j = 0u; j < plan->r; ++j) {
                                        if (j != gj) {
                                            r_sub[sc] = syn_probe[plan->l + j];
                                            c_sub[sc] = ch[j];
                                            ++sc;
                                        }
                                    }
                                    if (vec_collinear_1(r_sub, c_sub, sc, bits)) {
                                        uint32_t cand[3] = {ui, uk, plan->k + plan->l + gj};
                                        if (try_accept_scalar_candidate(ctx, cand, 3u, 3u, out_err_nodes, out_err_cnt)) { return true; }
                                    }
                                }
                            }
                        }
                    }
                    /* Zero-agg same-group triple {u0, u1, u2} (e0 ^ e1 ^ e2 == 0) */
                    for (uint32_t g = 0u; g < plan->l; ++g) {
                        const uint32_t ng = plan->group_sizes[g] + 1u;
                        for (uint32_t i0 = 0u; i0 < ng && !ctx->terminal_digest_reject; ++i0) {
                            const uint32_t u0 = group_slot_to_ext(plan, g, i0);
                            for (uint32_t i1 = i0 + 1u; i1 < ng; ++i1) {
                                const uint32_t u1 = group_slot_to_ext(plan, g, i1);
                                for (uint32_t i2 = i1 + 1u; i2 < ng; ++i2) {
                                    const uint32_t u2 = group_slot_to_ext(plan, g, i2);
                                    uint16_t c0[4], c1[4], sg[4];
                                    for (uint32_t j = 0u; j < plan->r; ++j) {
                                        const uint16_t h2 = h_entry(plan, plan->l + j, u2);
                                        c0[j] = static_cast<uint16_t>(h_entry(plan, plan->l + j, u0) ^ h2);
                                        c1[j] = static_cast<uint16_t>(h_entry(plan, plan->l + j, u1) ^ h2);
                                        sg[j] = syn_probe[plan->l + j];
                                    }
                                    if (vec_in_span_2(sg, c0, c1, plan->r, bits)) {
                                        uint32_t cand[3] = {u0, u1, u2};
                                        if (try_accept_scalar_candidate(ctx, cand, 3u, 3u, out_err_nodes, out_err_cnt)) { return true; }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    return false;
}

LYNX_NOINLINE bool extract_and_collect_mk_no_erasure(
    ScalarSearchCtx* ctx,
    uint16_t         syn_basis[kMaxBasisDim][kMaxScalarSynRows],
    uint32_t*        out_basis_dim,
    bool*            out_has_mk,
    uint32_t         out_mk_errs[8],
    uint32_t*        out_mk_cnt) noexcept {
    *out_has_mk = false;
    *out_mk_cnt = 0u;
    const LrcPlan* plan = ctx->plan;
    const uint32_t m_rows = plan->l + plan->r;
    const std::size_t num_syms = ctx->shard_bytes / plan->symbol_bytes;
    uint16_t echelon[kMaxBasisDim][kMaxScalarSynRows];
    uint32_t piv_row[kMaxBasisDim];
    const uint8_t* ws_syn = (ctx->syn_rows == nullptr) ? sctx_syn_at(ctx, 0u) : nullptr;
    const uint32_t basis_dim = extract_syndrome_basis_echelon(
        ctx->syn_rows, m_rows, num_syms, plan->base_field_bits,
        kMaxBasisDim, syn_basis, echelon, piv_row, ws_syn, ctx->ws_stride);
    *out_basis_dim = basis_dim;
    if (basis_dim == 0u) {
        return false;
    }
    ctx->syn_basis = syn_basis;
    ctx->basis_dim = basis_dim;
    if (ctx->mode == LYNX_EC_AUTH_PMDS) {
        *out_has_mk = collect_generalized_mk_support(
            ctx, nullptr, echelon, piv_row, basis_dim, out_mk_errs, out_mk_cnt);
    }
    return true;
}

LYNX_NOINLINE bool find_scalar_error_support_no_erasure(
    ScalarSearchCtx* ctx,
    uint32_t         out_err_nodes[8],
    uint32_t*        out_err_cnt) noexcept {
    uint16_t syn_basis[kMaxBasisDim][kMaxScalarSynRows];
    uint32_t basis_dim = 0u;
    bool has_mk = false;
    uint32_t mk_errs[8];
    uint32_t mk_cnt = 0u;
    if (!extract_and_collect_mk_no_erasure(ctx, syn_basis, &basis_dim, &has_mk, mk_errs, &mk_cnt)) {
        return false;
    }
    if (has_mk) {
        if (try_accept_scalar_candidate(ctx, mk_errs, mk_cnt, mk_cnt, out_err_nodes, out_err_cnt)) {
            return true;
        }
        if (ctx->terminal_digest_reject) {
            return false;
        }
    }
    return find_scalar_no_erasure_from_basis(ctx, true, out_err_nodes, out_err_cnt);
}

LYNX_NOINLINE bool init_proj_and_collect_mk_erased(
    ScalarSearchCtx*  ctx,
    ErasureProjector* proj,
    uint16_t          syn_basis[kMaxBasisDim][kMaxScalarSynRows],
    uint32_t*         out_proj_dim,
    bool*             out_has_mk,
    uint32_t          out_mk_errs[8],
    uint32_t*         out_mk_cnt) noexcept {
    *out_has_mk = false;
    *out_mk_cnt = 0u;
    const LrcPlan* plan = ctx->plan;
    if (!init_erasure_projector(plan, ctx->erased_nodes, ctx->erased_count, proj)) {
        return false;
    }
    const std::size_t num_syms = ctx->shard_bytes / plan->symbol_bytes;
    uint16_t echelon[kMaxBasisDim][kMaxScalarSynRows];
    uint32_t piv_row[kMaxBasisDim];
    const uint8_t* ws_syn = (ctx->syn_rows == nullptr) ? sctx_syn_at(ctx, 0u) : nullptr;
    const uint32_t proj_dim = extract_projected_syndrome_basis(
        ctx->syn_rows, proj, num_syms, kMaxBasisDim, nullptr, syn_basis, echelon, piv_row,
        0u, ws_syn, ctx->ws_stride);
    *out_proj_dim = proj_dim;
    if (proj_dim == 0u) {
        return false;
    }
    ctx->syn_basis = syn_basis;
    ctx->basis_dim = proj_dim;
    if (ctx->mode == LYNX_EC_AUTH_PMDS) {
        *out_has_mk = collect_generalized_mk_support(
            ctx, proj, echelon, piv_row, proj_dim, out_mk_errs, out_mk_cnt);
    }
    return true;
}

template <uint32_t MaxM>
LYNX_NOINLINE bool try_erased_e1_e2_impl(
    ScalarSearchCtx*        ctx,
    const ErasureProjector* proj,
    uint32_t                proj_dim,
    uint32_t                er_delta,
    uint32_t                out_err_nodes[8],
    uint32_t*               out_err_cnt) noexcept {
    if (proj_dim == 0u || proj_dim > 2u) {
        return false;
    }
    const LrcPlan* plan   = ctx->plan;
    const uint32_t m_rows = plan->l + plan->r;
    const uint32_t bits   = plan->base_field_bits;
    const uint32_t er_cnt = ctx->erased_count;
    const uint32_t bdd_max_e =
        (er_cnt <= plan->distance - 1u) ? ((plan->distance - 1u - er_cnt) / 2u) : 0u;

    const bool allow_e1 =
        (1u + er_cnt <= m_rows) &&
        ((ctx->mode == LYNX_EC_BOUNDED_DISTANCE && bdd_max_e >= 1u) ||
         (ctx->mode == LYNX_EC_AUTH_PMDS && er_delta <= plan->r - 1u));
    const bool allow_e2 =
        (ctx->max_errors_cap == 0u || ctx->max_errors_cap >= 2u) &&
        (2u + er_cnt <= m_rows) &&
        ((ctx->mode == LYNX_EC_BOUNDED_DISTANCE && bdd_max_e >= 2u) ||
         (ctx->mode == LYNX_EC_AUTH_PMDS && er_delta <= plan->r - 1u));
    if (!allow_e1 && !allow_e2) {
        return false;
    }

    uint16_t proj_basis[2][MaxM];
    for (uint32_t b = 0u; b < proj_dim; ++b) {
        apply_erasure_projector(proj, ctx->syn_basis[b], proj_basis[b]);
    }

    uint32_t cand[MaxM];
    uint16_t col_u[MaxM];
    uint16_t col_v[MaxM];
    for (uint32_t i = 0u; i < er_cnt; ++i) cand[i] = ctx->erased_nodes[i];

    if (allow_e1 && proj_dim == 1u) {
        for (uint32_t u = 0u; u < plan->n; ++u) {
            if (ctx->is_erased[u]) continue;
            project_h_col(plan, proj, u, col_u);
            if (!vec_collinear_1(proj_basis[0], col_u, proj->m_proj, bits)) continue;
            cand[er_cnt] = u;
            if (try_accept_scalar_candidate(ctx, cand, er_cnt + 1u, 1u, out_err_nodes, out_err_cnt)) return true;
            if (ctx->terminal_digest_reject) return false;
        }
    }

    if (allow_e2 && proj_dim <= 2u) {
        for (uint32_t u = 0u; u < plan->n; ++u) {
            if (ctx->is_erased[u]) continue;
            project_h_col(plan, proj, u, col_u);
            for (uint32_t v = u + 1u; v < plan->n; ++v) {
                if (ctx->is_erased[v]) continue;
                project_h_col(plan, proj, v, col_v);
                bool match_all = true;
                for (uint32_t b = 0u; b < proj_dim; ++b) {
                    if (!vec_in_span_2(proj_basis[b], col_u, col_v, proj->m_proj, bits)) {
                        match_all = false;
                        break;
                    }
                }
                if (!match_all) continue;
                cand[er_cnt]      = u;
                cand[er_cnt + 1u] = v;
                if (try_accept_scalar_candidate(ctx, cand, er_cnt + 2u, 2u, out_err_nodes, out_err_cnt)) return true;
                if (ctx->terminal_digest_reject) return false;
            }
        }
    }
    return false;
}

LYNX_NOINLINE bool try_accept_erased_mk_wide(
    ScalarSearchCtx* ctx,
    const uint32_t   mk_errs[8],
    uint32_t         mk_cnt,
    uint32_t         out_err_nodes[8],
    uint32_t*        out_err_cnt) noexcept {
    const uint32_t er_cnt = ctx->erased_count;
    uint32_t cand[kMaxScalarSynRows];
    for (uint32_t i = 0u; i < er_cnt; ++i) {
        cand[i] = ctx->erased_nodes[i];
    }
    for (uint32_t i = 0u; i < mk_cnt; ++i) {
        cand[er_cnt + i] = mk_errs[i];
    }
    return try_accept_scalar_candidate(ctx, cand, er_cnt + mk_cnt, mk_cnt, out_err_nodes, out_err_cnt);
}

LYNX_NOINLINE bool find_scalar_error_support_with_erasures(
    ScalarSearchCtx* ctx,
    uint32_t         out_err_nodes[8],
    uint32_t*        out_err_cnt) noexcept {
    const LrcPlan* plan = ctx->plan;
    /* 0. Pure erasure check (e = 0, s > 0) */
    if (try_accept_scalar_candidate(ctx, ctx->erased_nodes, ctx->erased_count, 0u)) {
        *out_err_cnt = 0u;
        return true;
    }
    if (ctx->terminal_digest_reject) {
        return false;
    }

    uint16_t syn_basis[kMaxBasisDim][kMaxScalarSynRows];
    ErasureProjector proj;
    uint32_t proj_dim = 0u;
    bool has_mk = false;
    uint32_t mk_errs[8];
    uint32_t mk_cnt = 0u;
    if (!init_proj_and_collect_mk_erased(
            ctx, &proj, syn_basis, &proj_dim, &has_mk, mk_errs, &mk_cnt)) {
        return false;
    }
    if (has_mk) {
        if (try_accept_erased_mk_wide(ctx, mk_errs, mk_cnt, out_err_nodes, out_err_cnt)) {
            return true;
        }
        if (ctx->terminal_digest_reject) {
            return false;
        }
    }

    const uint32_t m_rows   = plan->l + plan->r;
    const uint32_t er_delta = pmds_excess(plan, ctx->erased_nodes, ctx->erased_count);
    const bool ok_e12 = (m_rows <= 24u && proj.m_proj <= 24u)
        ? try_erased_e1_e2_impl<24u>(ctx, &proj, proj_dim, er_delta, out_err_nodes, out_err_cnt)
        : try_erased_e1_e2_impl<kMaxScalarSynRows>(ctx, &proj, proj_dim, er_delta, out_err_nodes, out_err_cnt);
    if (ok_e12) {
        return true;
    }
    if (ctx->terminal_digest_reject || ctx->mode != LYNX_EC_AUTH_PMDS) {
        return false;
    }

    if ((ctx->max_errors_cap == 0u || ctx->max_errors_cap >= 3u) &&
        (3u + ctx->erased_count <= m_rows) && proj_dim <= 3u && er_delta <= plan->r - 1u) {
        if (search_mixed_e3_pmds(
                ctx, &proj, syn_basis, proj_dim, er_delta, out_err_nodes, out_err_cnt)) {
            return true;
        }
    }
    return false;
}


/* ========================================================================== */
/* Profile 309 Physical alpha = 4 GF(2^8) Bounded-Distance Decoder (2e+s<=5)  */
/* ========================================================================== */

uint8_t h309_entry(const LrcPlan* plan, uint32_t row, uint32_t nd, uint32_t pkt) noexcept {
    if (row < 4u) {
        return ((nd < 8u || nd == 16u) && pkt == row) ? 1u : 0u;
    }
    if (row < 8u) {
        return (((nd >= 8u && nd < 16u) || nd == 17u) && pkt == (row - 4u)) ? 1u : 0u;
    }
    const uint32_t j = (row - 8u) / 4u;
    const uint32_t y = (row - 8u) % 4u;
    if (nd < 8u) {
        return (pkt == y) ? plan->c8[j][nd] : 0u;
    }
    if (nd < 16u) {
        return (pkt == (y ^ j)) ? plan->c8[j][nd] : 0u;
    }
    if (nd < 18u) {
        return 0u;
    }
    return (nd == (18u + j) && pkt == y) ? 1u : 0u;
}

bool compute_p309_syndromes(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* shards,
    std::size_t           shard_bytes,
    uint8_t* const*       syn_rows) noexcept {
    const std::size_t pkt_b = shard_bytes / 4u;

    /* Local syndromes: Group 0 (rows 0..3) and Group 1 (rows 4..7) */
    for (uint32_t p = 0u; p < 4u; ++p) {
        uint8_t* s0 = syn_rows[p];
        uint8_t* s1 = syn_rows[4u + p];
        std::memcpy(s0, shards[16] + p * pkt_b, pkt_b);
        std::memcpy(s1, shards[17] + p * pkt_b, pkt_b);
        for (uint32_t i = 0u; i < 8u; ++i) {
            kt.xor_acc(s0, shards[i] + p * pkt_b, pkt_b);
            kt.xor_acc(s1, shards[8u + i] + p * pkt_b, pkt_b);
        }
    }

    /* Global syndromes: rows 8 + 4*j + y (j = 0..3, y = 0..3) */
    for (uint32_t j = 0u; j < 4u; ++j) {
        for (uint32_t y = 0u; y < 4u; ++y) {
            uint8_t* sg = syn_rows[8u + 4u * j + y];
            std::memcpy(sg, shards[18u + j] + y * pkt_b, pkt_b);
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint8_t ca = plan->c8[j][i];
                if (ca != 0u) {
                    kt.gf8_muladd(sg, shards[i] + y * pkt_b, ca, pkt_b);
                }
                const uint8_t cb = plan->c8[j][8u + i];
                if (cb != 0u) {
                    kt.gf8_muladd(sg, shards[8u + i] + (y ^ j) * pkt_b, cb, pkt_b);
                }
            }
        }
    }

    uint8_t acc = 0u;
    for (uint32_t r = 0u; r < 24u; ++r) {
        const uint8_t* p = syn_rows[r];
        for (std::size_t b = 0u; b < pkt_b; ++b) {
            acc = static_cast<uint8_t>(acc | p[b]);
        }
    }
    return acc == 0u;
}

uint32_t extract_p309_basis(
    uint8_t* const* syn_rows,
    std::size_t     pkt_b,
    uint8_t         out_basis[12][24],
    bool*           out_g0_active,
    bool*           out_g1_active) noexcept {
    uint8_t echelon[12][24];
    uint32_t piv_row[12];
    uint32_t dim = 0u;
    bool g0_act = false;
    bool g1_act = false;

    for (std::size_t s = 0u; s < pkt_b; ++s) {
        uint8_t raw[24];
        uint8_t vec[24];
        uint8_t any = 0u;
        for (uint32_t r = 0u; r < 24u; ++r) {
            const uint8_t v = syn_rows[r][s];
            raw[r] = v;
            vec[r] = v;
            any = static_cast<uint8_t>(any | v);
        }
        if (any == 0u) {
            continue;
        }
        if ((raw[0] | raw[1] | raw[2] | raw[3]) != 0u) {
            g0_act = true;
        }
        if ((raw[4] | raw[5] | raw[6] | raw[7]) != 0u) {
            g1_act = true;
        }
        if (dim == 12u) {
            continue;
        }
        for (uint32_t i = 0u; i < dim; ++i) {
            const uint8_t f = vec[piv_row[i]];
            if (f == 0u) {
                continue;
            }
            for (uint32_t r = 0u; r < 24u; ++r) {
                if (echelon[i][r] != 0u) {
                    vec[r] = static_cast<uint8_t>(vec[r] ^ gf8_mul_s(f, echelon[i][r]));
                }
            }
        }
        uint32_t pr = 24u;
        for (uint32_t r = 0u; r < 24u; ++r) {
            if (vec[r] != 0u) {
                pr = r;
                break;
            }
        }
        if (pr == 24u) {
            continue;
        }
        const uint8_t iv = gf8_inv_s(vec[pr]);
        for (uint32_t r = 0u; r < 24u; ++r) {
            out_basis[dim][r] = raw[r];
            echelon[dim][r]   = (vec[r] != 0u) ? gf8_mul_s(vec[r], iv) : 0u;
        }
        piv_row[dim] = pr;
        ++dim;
    }
    *out_g0_active = g0_act;
    *out_g1_active = g1_act;
    return dim;
}

bool verify_and_solve_p309_support(
    const LrcPlan*  plan,
    const uint32_t* cand,
    uint32_t        m_nodes,
    const uint8_t   basis[12][24],
    uint32_t        basis_dim,
    uint8_t* const* syn_rows,
    uint8_t* const* staged_bufs,
    std::size_t     shard_bytes) noexcept {
    if (m_nodes == 0u || m_nodes > 5u) {
        return false;
    }
    const uint32_t dim   = m_nodes * 4u; /* <= 20 <= 24 */
    const std::size_t pkt_b = shard_bytes / 4u;

    uint8_t h_full[24][20];
    uint8_t h_work[24][20];
    uint32_t row_id[24];
    for (uint32_t r = 0u; r < 24u; ++r) {
        row_id[r] = r;
        for (uint32_t c = 0u; c < dim; ++c) {
            const uint8_t hv = h309_entry(plan, r, cand[c / 4u], c % 4u);
            h_full[r][c] = hv;
            h_work[r][c] = hv;
        }
    }

    uint32_t sel_rows[20];
    for (uint32_t col = 0u; col < dim; ++col) {
        uint32_t piv = col;
        while (piv < 24u && h_work[piv][col] == 0u) {
            ++piv;
        }
        if (piv == 24u) {
            return false;
        }
        if (piv != col) {
            const uint32_t tr = row_id[col];
            row_id[col]       = row_id[piv];
            row_id[piv]       = tr;
            for (uint32_t c = col; c < dim; ++c) {
                const uint8_t tv = h_work[col][c];
                h_work[col][c]   = h_work[piv][c];
                h_work[piv][c]   = tv;
            }
        }
        const uint8_t iv = gf8_inv_s(h_work[col][col]);
        for (uint32_t r = col + 1u; r < 24u; ++r) {
            if (h_work[r][col] == 0u) {
                continue;
            }
            const uint8_t f = gf8_mul_s(h_work[r][col], iv);
            for (uint32_t c = col; c < dim; ++c) {
                if (h_work[col][c] != 0u) {
                    h_work[r][c] = static_cast<uint8_t>(h_work[r][c] ^ gf8_mul_s(f, h_work[col][c]));
                }
            }
        }
        sel_rows[col] = row_id[col];
    }

    uint8_t sq[400];
    uint8_t inv_m[400];
    for (uint32_t r = 0u; r < dim; ++r) {
        for (uint32_t c = 0u; c < dim; ++c) {
            sq[r * dim + c] = h_full[sel_rows[r]][c];
        }
    }
    if (!mat_inv_gf8(sq, inv_m, dim)) {
        return false;
    }

    /* Fast rejection on extracted basis vectors before scanning full shard */
    for (uint32_t b = 0u; b < basis_dim; ++b) {
        uint8_t err[20];
        for (uint32_t c = 0u; c < dim; ++c) {
            uint8_t acc = 0u;
            for (uint32_t r = 0u; r < dim; ++r) {
                const uint8_t rhs = basis[b][sel_rows[r]];
                if (inv_m[c * dim + r] != 0u && rhs != 0u) {
                    acc = static_cast<uint8_t>(acc ^ gf8_mul_s(inv_m[c * dim + r], rhs));
                }
            }
            err[c] = acc;
        }
        for (uint32_t r = 0u; r < 24u; ++r) {
            uint8_t acc = basis[b][r];
            for (uint32_t c = 0u; c < dim; ++c) {
                if (h_full[r][c] != 0u && err[c] != 0u) {
                    acc = static_cast<uint8_t>(acc ^ gf8_mul_s(h_full[r][c], err[c]));
                }
            }
            if (acc != 0u) {
                return false;
            }
        }
    }

    /* Full-lane verification across ALL pkt_b byte lanes */
    for (std::size_t s = 0u; s < pkt_b; ++s) {
        uint8_t any = 0u;
        for (uint32_t r = 0u; r < 24u; ++r) {
            any = static_cast<uint8_t>(any | syn_rows[r][s]);
        }
        if (any == 0u) {
            continue;
        }
        uint8_t rhs_sel[20];
        for (uint32_t r = 0u; r < dim; ++r) {
            rhs_sel[r] = syn_rows[sel_rows[r]][s];
        }
        uint8_t err[20];
        for (uint32_t c = 0u; c < dim; ++c) {
            uint8_t acc = 0u;
            for (uint32_t r = 0u; r < dim; ++r) {
                if (inv_m[c * dim + r] != 0u && rhs_sel[r] != 0u) {
                    acc = static_cast<uint8_t>(acc ^ gf8_mul_s(inv_m[c * dim + r], rhs_sel[r]));
                }
            }
            err[c] = acc;
        }
        for (uint32_t r = 0u; r < 24u; ++r) {
            uint8_t acc = syn_rows[r][s];
            for (uint32_t c = 0u; c < dim; ++c) {
                if (h_full[r][c] != 0u && err[c] != 0u) {
                    acc = static_cast<uint8_t>(acc ^ gf8_mul_s(h_full[r][c], err[c]));
                }
            }
            if (acc != 0u) {
                return false;
            }
        }
    }

    /* Apply exact error corrections to staged_bufs */
    for (std::size_t s = 0u; s < pkt_b; ++s) {
        uint8_t rhs_sel[20];
        uint8_t any = 0u;
        for (uint32_t r = 0u; r < dim; ++r) {
            rhs_sel[r] = syn_rows[sel_rows[r]][s];
            any = static_cast<uint8_t>(any | rhs_sel[r]);
        }
        if (any == 0u) {
            continue;
        }
        for (uint32_t c = 0u; c < dim; ++c) {
            uint8_t acc = 0u;
            for (uint32_t r = 0u; r < dim; ++r) {
                if (inv_m[c * dim + r] != 0u && rhs_sel[r] != 0u) {
                    acc = static_cast<uint8_t>(acc ^ gf8_mul_s(inv_m[c * dim + r], rhs_sel[r]));
                }
            }
            if (acc != 0u) {
                uint8_t* dst = staged_bufs[cand[c / 4u]] + (c % 4u) * pkt_b;
                dst[s] = static_cast<uint8_t>(dst[s] ^ acc);
            }
        }
    }
    return true;
}

bool find_p309_bdd_support(
    const LrcPlan*  plan,
    uint32_t        max_e,
    const uint32_t* erased_nodes,
    uint32_t        er_cnt,
    const bool      is_erased[kLrcMaxNodes],
    uint8_t* const* syn_rows,
    uint8_t* const* staged_bufs,
    std::size_t     shard_bytes,
    uint32_t        out_err_nodes[8],
    uint32_t*       out_err_cnt) noexcept {
    if (er_cnt > 5u) {
        return false;
    }
    uint8_t basis[12][24];
    bool g0_act = false;
    bool g1_act = false;
    const uint32_t basis_dim = extract_p309_basis(syn_rows, shard_bytes / 4u, basis, &g0_act, &g1_act);

    /* 0. Pure erasure (e = 0, s <= 5) */
    if (er_cnt > 0u) {
        if (verify_and_solve_p309_support(
                plan, erased_nodes, er_cnt, basis, basis_dim, syn_rows, staged_bufs, shard_bytes)) {
            *out_err_cnt = 0u;
            return true;
        }
    }

    uint32_t cand[5];
    for (uint32_t i = 0u; i < er_cnt; ++i) {
        cand[i] = erased_nodes[i];
    }

    /* 1. Single error (e = 1, 2 + s <= 5 => s <= 3) */
    if (max_e >= 1u && (2u + er_cnt) <= 5u) {
        for (uint32_t u = 0u; u < 22u; ++u) {
            if (is_erased[u]) {
                continue;
            }
            if (er_cnt == 0u) {
                const uint32_t gu = node_group_of(plan, u);
                if (g0_act && gu != 0u) { continue; }
                if (g1_act && gu != 1u) { continue; }
            }
            cand[er_cnt] = u;
            if (verify_and_solve_p309_support(
                    plan, cand, er_cnt + 1u, basis, basis_dim, syn_rows, staged_bufs, shard_bytes)) {
                out_err_nodes[0] = u;
                *out_err_cnt     = 1u;
                return true;
            }
        }
    }

    /* 2. Double error (e = 2, 4 + s <= 5 => s <= 1) */
    if (max_e >= 2u && (4u + er_cnt) <= 5u) {
        for (uint32_t u = 0u; u < 22u; ++u) {
            if (is_erased[u]) {
                continue;
            }
            const uint32_t gu = node_group_of(plan, u);
            for (uint32_t v = u + 1u; v < 22u; ++v) {
                if (is_erased[v]) {
                    continue;
                }
                if (er_cnt == 0u) {
                    const uint32_t gv = node_group_of(plan, v);
                    if (g0_act && gu != 0u && gv != 0u) { continue; }
                    if (g1_act && gu != 1u && gv != 1u) { continue; }
                }
                cand[er_cnt]      = u;
                cand[er_cnt + 1u] = v;
                if (verify_and_solve_p309_support(
                        plan, cand, er_cnt + 2u, basis, basis_dim, syn_rows, staged_bufs, shard_bytes)) {
                    out_err_nodes[0] = u;
                    out_err_nodes[1] = v;
                    *out_err_cnt     = 2u;
                    return true;
                }
            }
        }
    }
    return false;
}

/* Shared caller_shards + metadata disjointness check for BOTH EC entry points */
LynxResult validate_ec_buffers_and_overlaps(
    const LrcPlan*          plan,
    const KernelTable&      kref,
    const lynx_ec_t*        ec,
    const lynx_integrity_t* auth,
    const uint32_t*         erased_nodes,
    uint32_t                erased_count,
    const lynx_rw_t*        caller_shards,
    std::size_t             shard_bytes,
    lynx_error_report_t*    out_report,
    void*                   workspace,
    std::size_t             workspace_bytes) noexcept {
    const std::size_t shards_arr_bytes = static_cast<std::size_t>(plan->n) * sizeof(lynx_rw_t);
    const std::size_t er_arr_bytes     = static_cast<std::size_t>(erased_count) * sizeof(uint32_t);

    if (!span_valid(caller_shards, shards_arr_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (erased_nodes != nullptr && erased_count > 0u && !span_valid(erased_nodes, er_arr_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (out_report != nullptr && !span_valid(out_report, sizeof(*out_report))) {
        return LYNX_INVALID_ARGUMENT;
    }

    const Frob16OrbitTable* ot = plan->frob16_orbit_table;

    /* Check workspace against ALL live metadata, output descriptors & attached orbit table */
    if (spans_overlap(workspace, workspace_bytes, plan, sizeof(*plan)) ||
        (ot != nullptr &&
         (spans_overlap(workspace, workspace_bytes, ot, sizeof(*ot)) ||
          spans_overlap(workspace, workspace_bytes, ot->storage_base, ot->storage_bytes))) ||
        spans_overlap(workspace, workspace_bytes, &kref, sizeof(kref)) ||
        (ec != nullptr && spans_overlap(workspace, workspace_bytes, ec, sizeof(*ec))) ||
        (auth != nullptr && spans_overlap(workspace, workspace_bytes, auth, sizeof(*auth))) ||
        (erased_nodes != nullptr && erased_count > 0u &&
         spans_overlap(workspace, workspace_bytes, erased_nodes, er_arr_bytes)) ||
        spans_overlap(workspace, workspace_bytes, caller_shards, shards_arr_bytes) ||
        (out_report != nullptr && spans_overlap(workspace, workspace_bytes, out_report, sizeof(*out_report)))) {
        return LYNX_OVERLAP;
    }

    /* Check out_report against ALL live read-only metadata & attached orbit table */
    if (out_report != nullptr) {
        if (spans_overlap(out_report, sizeof(*out_report), plan, sizeof(*plan)) ||
            (ot != nullptr &&
             (spans_overlap(out_report, sizeof(*out_report), ot, sizeof(*ot)) ||
              spans_overlap(out_report, sizeof(*out_report), ot->storage_base, ot->storage_bytes))) ||
            spans_overlap(out_report, sizeof(*out_report), &kref, sizeof(kref)) ||
            (ec != nullptr && spans_overlap(out_report, sizeof(*out_report), ec, sizeof(*ec))) ||
            (auth != nullptr && spans_overlap(out_report, sizeof(*out_report), auth, sizeof(*auth))) ||
            (erased_nodes != nullptr && erased_count > 0u &&
             spans_overlap(out_report, sizeof(*out_report), erased_nodes, er_arr_bytes)) ||
            spans_overlap(out_report, sizeof(*out_report), caller_shards, shards_arr_bytes)) {
            return LYNX_OVERLAP;
        }
    }

    /* Validate every caller_shards[i].data and enforce UNCONDITIONAL pairwise disjointness */
    for (uint32_t i = 0u; i < plan->n; ++i) {
        if (caller_shards[i].data == nullptr || caller_shards[i].bytes != shard_bytes ||
            !span_valid(caller_shards[i].data, shard_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(caller_shards[i].data, shard_bytes, workspace, workspace_bytes) ||
            spans_overlap(caller_shards[i].data, shard_bytes, plan, sizeof(*plan)) ||
            (ot != nullptr &&
             (spans_overlap(caller_shards[i].data, shard_bytes, ot, sizeof(*ot)) ||
              spans_overlap(caller_shards[i].data, shard_bytes, ot->storage_base, ot->storage_bytes))) ||
            spans_overlap(caller_shards[i].data, shard_bytes, &kref, sizeof(kref)) ||
            (ec != nullptr && spans_overlap(caller_shards[i].data, shard_bytes, ec, sizeof(*ec))) ||
            (auth != nullptr && spans_overlap(caller_shards[i].data, shard_bytes, auth, sizeof(*auth))) ||
            (erased_nodes != nullptr && erased_count > 0u &&
             spans_overlap(caller_shards[i].data, shard_bytes, erased_nodes, er_arr_bytes)) ||
            spans_overlap(caller_shards[i].data, shard_bytes, caller_shards, shards_arr_bytes) ||
            (out_report != nullptr &&
             spans_overlap(caller_shards[i].data, shard_bytes, out_report, sizeof(*out_report)))) {
            return LYNX_OVERLAP;
        }
        for (uint32_t j = 0u; j < i; ++j) {
            if (spans_overlap(caller_shards[i].data, shard_bytes, caller_shards[j].data, shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }
    return LYNX_SUCCESS;
}

} // namespace

/* ========================================================================== */
/* Public Mandatory E-15 Security Gate Entry Points                           */
/* ========================================================================== */

namespace {

LYNX_NOINLINE bool run_p309_syndromes_from_staged(
    const LrcPlan*     plan,
    const KernelTable& kref,
    uint8_t* const*    staged_bufs,
    std::size_t        shard_bytes,
    uint8_t* const*    syn_rows) noexcept {
    const uint8_t* staged_const[22];
    for (uint32_t i = 0u; i < 22u; ++i) {
        staged_const[i] = staged_bufs[i];
    }
    return compute_p309_syndromes(plan, kref, staged_const, shard_bytes, syn_rows);
}

LYNX_NOINLINE LynxResult commit_located_n64(
    const LrcPlan*          plan,
    const KernelTable&      kref,
    uint32_t                ec_mode,
    const lynx_integrity_t* auth,
    bool                    syndrome_is_zero,
    uint8_t*                ws,
    std::size_t             stride,
    std::size_t             shard_bytes,
    const lynx_mask_t&      commit_mask,
    const lynx_rw_t*        caller_shards,
    uint8_t*                sub_ws,
    std::size_t             sub_ws_bytes) noexcept {
    lynx_ro_t staged_ro[64];
    for (uint32_t i = 0u; i < plan->n; ++i) {
        staged_ro[i] = {ws + static_cast<std::size_t>(i) * stride, shard_bytes};
    }
    LrcVtcParityCtx pctx = {plan, &kref, sub_ws, sub_ws_bytes};
    const lynx_ro_t pctx_ro = {&pctx, sizeof(pctx)};
    return integrity::verify_and_commit_stripe(
        ec_mode, plan->wire_hash, auth, syndrome_is_zero,
        plan->k, plan->n, shard_bytes,
        staged_ro, commit_mask, caller_shards,
        &lrc_vtc_parity_cb, pctx_ro);
}

LYNX_NOINLINE LynxResult commit_located_wide(
    const LrcPlan*          plan,
    const KernelTable&      kref,
    uint32_t                ec_mode,
    const lynx_integrity_t* auth,
    bool                    syndrome_is_zero,
    uint8_t*                ws,
    std::size_t             stride,
    std::size_t             shard_bytes,
    const lynx_mask_t&      commit_mask,
    const lynx_rw_t*        caller_shards,
    uint8_t*                sub_ws,
    std::size_t             sub_ws_bytes) noexcept {
    lynx_ro_t staged_ro[kLrcMaxNodes];
    for (uint32_t i = 0u; i < plan->n; ++i) {
        staged_ro[i] = {ws + static_cast<std::size_t>(i) * stride, shard_bytes};
    }
    LrcVtcParityCtx pctx = {plan, &kref, sub_ws, sub_ws_bytes};
    const lynx_ro_t pctx_ro = {&pctx, sizeof(pctx)};
    return integrity::verify_and_commit_stripe(
        ec_mode, plan->wire_hash, auth, syndrome_is_zero,
        plan->k, plan->n, shard_bytes,
        staged_ro, commit_mask, caller_shards,
        &lrc_vtc_parity_cb, pctx_ro);
}

LYNX_NOINLINE LynxResult verify_only_located(
    const LrcPlan*          plan,
    const KernelTable&      kref,
    const lynx_integrity_t* auth,
    uint8_t*                ws,
    std::size_t             stride,
    std::size_t             shard_bytes,
    uint8_t*                sub_ws,
    std::size_t             sub_ws_bytes) noexcept {
    {
        const uint8_t* staged_const[kLrcMaxNodes];
        for (uint32_t i = 0u; i < plan->n; ++i) {
            staged_const[i] = ws + static_cast<std::size_t>(i) * stride;
        }
        const LynxResult prc = verify_active_checked_ws(
            plan, &kref, staged_const, shard_bytes, sub_ws, sub_ws_bytes);
        if (prc != LYNX_SUCCESS) {
            return prc;
        }
    }
    if (auth != nullptr) {
        return verify_staged_data_digest_stream(
            plan->wire_hash, auth, nullptr, ws, stride, plan->k, shard_bytes);
    }
    return LYNX_SUCCESS;
}

LYNX_NOINLINE LynxResult validate_ec_erased_inputs(
    const LrcPlan*   plan,
    const lynx_ec_t* ec,
    const uint32_t*  erased_nodes,
    uint32_t         erased_count,
    lynx_mask_t*     out_era_mask,
    uint32_t*        out_er_cnt) noexcept {
    std::memset(out_era_mask, 0, sizeof(*out_era_mask));
    uint32_t er_cnt = 0u;
    bool is_erased[kLrcMaxNodes]{};
    if (erased_count > 0u) {
        if (erased_nodes == nullptr || erased_count > plan->n ||
            !span_valid(erased_nodes, static_cast<std::size_t>(erased_count) * sizeof(uint32_t))) {
            return LYNX_INVALID_ARGUMENT;
        }
        for (uint32_t i = 0u; i < erased_count; ++i) {
            if (erased_nodes[i] >= plan->n || is_erased[erased_nodes[i]]) {
                return LYNX_INVALID_ARGUMENT;
            }
            is_erased[erased_nodes[i]] = true;
            mask_set_bit(out_era_mask, erased_nodes[i]);
            ++er_cnt;
        }
        if (mask_popcount_total(ec->erased) != 0u) {
            for (uint32_t nd = 0u; nd < 256u; ++nd) {
                const bool bit = mask_test_bit(ec->erased, nd);
                if (nd >= plan->n) {
                    if (bit) { return LYNX_INVALID_ARGUMENT; }
                } else if (bit != is_erased[nd]) {
                    return LYNX_INVALID_ARGUMENT;
                }
            }
        }
    } else {
        for (uint32_t nd = 0u; nd < 256u; ++nd) {
            if (mask_test_bit(ec->erased, nd)) {
                if (nd >= plan->n) {
                    return LYNX_INVALID_ARGUMENT;
                }
                mask_set_bit(out_era_mask, nd);
                ++er_cnt;
            }
        }
    }
    *out_er_cnt = er_cnt;
    return LYNX_SUCCESS;
}

LYNX_NOINLINE bool stage_and_compute_scalar_syndromes_ws(
    const LrcPlan*     plan,
    const KernelTable& kref,
    const bool*        is_erased,
    const lynx_rw_t*   caller_shards,
    std::size_t        shard_bytes,
    uint8_t*           ws,
    std::size_t        stride) noexcept {
    const uint8_t* staged_const[kLrcMaxNodes];
    for (uint32_t i = 0u; i < plan->n; ++i) {
        uint8_t* dst = ws + static_cast<std::size_t>(i) * stride;
        if (is_erased[i]) {
            std::memset(dst, 0, shard_bytes);
        } else {
            std::memcpy(dst, caller_shards[i].data, shard_bytes);
        }
        staged_const[i] = dst;
    }
    uint8_t* syn_rows[kMaxScalarSynRows];
    const uint32_t m_rows = plan->l + plan->r;
    for (uint32_t r = 0u; r < m_rows; ++r) {
        syn_rows[r] = ws + static_cast<std::size_t>(plan->n + r) * stride;
    }
    return compute_scalar_syndromes(plan, kref, staged_const, shard_bytes, syn_rows);
}

template <uint32_t MaxNodesT, bool IsWide>
LYNX_NOINLINE LynxResult locate_stage_and_search_impl(
    const LrcPlan*          plan,
    const KernelTable&      kref,
    const lynx_ec_t*        ec,
    const lynx_integrity_t* auth,
    bool                    is_p309_bdd,
    const uint32_t*         erased_nodes,
    uint32_t                erased_count,
    const lynx_mask_t&      era_mask,
    const lynx_rw_t*        caller_shards,
    std::size_t             shard_bytes,
    uint8_t*                ws,
    std::size_t             ws_avail,
    std::size_t             stride,
    uint32_t                err_nodes[8],
    uint32_t*               out_err_cnt,
    bool*                   out_syndrome_is_zero,
    uint8_t**               out_sub_ws,
    std::size_t*            out_sub_ws_bytes,
    LrcLocateStats*         out_stats) noexcept {
    constexpr uint32_t kMaxErList = IsWide ? kMaxScalarSynRows : MaxNodesT;
    uint32_t er_list[kMaxErList];
    uint32_t er_cnt = 0u;
    bool is_erased[MaxNodesT]{};
    if (erased_count > 0u) {
        for (uint32_t i = 0u; i < erased_count; ++i) {
            const uint32_t nd = erased_nodes[i];
            is_erased[nd] = true;
            if (er_cnt < kMaxErList) {
                er_list[er_cnt] = nd;
            }
            ++er_cnt;
        }
    } else {
        for (uint32_t nd = 0u; nd < plan->n; ++nd) {
            if (mask_test_bit(era_mask, nd)) {
                is_erased[nd] = true;
                if (er_cnt < kMaxErList) {
                    er_list[er_cnt] = nd;
                }
                ++er_cnt;
            }
        }
    }

    uint32_t err_cnt = 0u;
    bool syndrome_is_zero = false;
    uint8_t* sub_ws = nullptr;
    std::size_t sub_ws_bytes = 0u;

    if (is_p309_bdd) {
        uint8_t* staged_bufs[32];
        for (uint32_t i = 0u; i < plan->n; ++i) {
            staged_bufs[i] = ws + static_cast<std::size_t>(i) * stride;
            if (is_erased[i]) {
                std::memset(staged_bufs[i], 0, shard_bytes);
            } else {
                std::memcpy(staged_bufs[i], caller_shards[i].data, shard_bytes);
            }
        }
        const std::size_t p_stride = round_up_64(shard_bytes / 4u);
        uint8_t* syn_rows[24];
        uint8_t* syn_base = ws + static_cast<std::size_t>(plan->n) * stride;
        for (uint32_t r = 0u; r < 24u; ++r) {
            syn_rows[r] = syn_base + static_cast<std::size_t>(r) * p_stride;
        }
        const std::size_t sub_off =
            static_cast<std::size_t>(plan->n + 2u) * stride + 24u * p_stride;
        sub_ws       = ws + sub_off;
        sub_ws_bytes = (ws_avail > sub_off) ? (ws_avail - sub_off) : 0u;

        const bool syn_zero = run_p309_syndromes_from_staged(plan, kref, staged_bufs, shard_bytes, syn_rows);
        syndrome_is_zero = (syn_zero && er_cnt == 0u);
        if (!syndrome_is_zero) {
            if (er_cnt > plan->distance - 1u) {
                return LYNX_UNCORRECTABLE;
            }
            uint32_t max_e = (plan->distance - 1u - er_cnt) / 2u;
            if (ec->max_errors > 0u && ec->max_errors < max_e) {
                max_e = ec->max_errors;
            }
            if (!find_p309_bdd_support(
                    plan, max_e, er_list, er_cnt, is_erased,
                    syn_rows, staged_bufs, shard_bytes, err_nodes, &err_cnt)) {
                return LYNX_UNCORRECTABLE;
            }
            if (ec->max_errors > 0u && err_cnt > ec->max_errors) {
                return LYNX_UNCORRECTABLE;
            }
        }
    } else {
        const uint32_t m_rows = plan->l + plan->r;
        const std::size_t sub_off = static_cast<std::size_t>(plan->n + m_rows + 2u) * stride;
        sub_ws       = ws + sub_off;
        sub_ws_bytes = (ws_avail > sub_off) ? (ws_avail - sub_off) : 0u;

        const bool syn_zero = stage_and_compute_scalar_syndromes_ws(
            plan, kref, is_erased, caller_shards, shard_bytes, ws, stride);
        syndrome_is_zero = (syn_zero && er_cnt == 0u);

        if (!syndrome_is_zero) {
            if (er_cnt > m_rows) {
                return LYNX_UNCORRECTABLE;
            }
            if (ec->mode == LYNX_EC_BOUNDED_DISTANCE && er_cnt > plan->distance - 1u) {
                return LYNX_UNCORRECTABLE;
            }
            ScalarSearchCtx sctx{};
            sctx.plan                   = plan;
            sctx.kt                     = &kref;
            sctx.mode                   = static_cast<LynxEcMode>(ec->mode);
            sctx.max_errors_cap         = ec->max_errors;
            sctx.auth                   = auth;
            sctx.erased_nodes           = er_list;
            sctx.erased_count           = er_cnt;
            sctx.is_erased              = is_erased;
            sctx.caller_shards          = caller_shards;
            sctx.syn_rows               = nullptr;
            sctx.staged_bufs            = nullptr;
            sctx.ws_base                = ws;
            sctx.ws_stride              = stride;
            sctx.staged_ro              = nullptr;
            sctx.shard_bytes            = shard_bytes;
            sctx.saw_digest_failure     = false;
            sctx.terminal_digest_reject = false;

            const bool ok_find = (er_cnt == 0u)
                ? find_scalar_error_support_no_erasure(&sctx, err_nodes, &err_cnt)
                : find_scalar_error_support_with_erasures(&sctx, err_nodes, &err_cnt);
            if (out_stats != nullptr) {
                out_stats->full_solves         = sctx.stat_full_solves;
                out_stats->sha_calls           = sctx.stat_sha_calls;
                out_stats->rejected_cache_hits = sctx.stat_rejected_cache_hits;
            }
            if (!ok_find) {
                return sctx.saw_digest_failure ? LYNX_INTEGRITY_FAILURE : LYNX_UNCORRECTABLE;
            }
            if (ec->max_errors > 0u && err_cnt > ec->max_errors) {
                return LYNX_UNCORRECTABLE;
            }
        }
    }

    *out_err_cnt          = err_cnt;
    *out_syndrome_is_zero = syndrome_is_zero;
    *out_sub_ws           = sub_ws;
    *out_sub_ws_bytes     = sub_ws_bytes;
    return LYNX_SUCCESS;
}

} // namespace

LynxResult lrc_locate_and_correct(
    const LrcPlan*          plan,
    const KernelTable*      kt,
    const lynx_ec_t*        ec,
    const lynx_integrity_t* auth,
    const uint32_t*         erased_nodes,
    uint32_t                erased_count,
    const lynx_rw_t*        caller_shards,
    std::size_t             shard_bytes,
    lynx_error_report_t*    out_report,
    bool                    apply_correction,
    void*                   workspace,
    std::size_t             workspace_bytes,
    LrcLocateStats*         out_stats) noexcept {
    if (out_stats != nullptr) {
        *out_stats = {0u, 0u, 0u};
    }
    /* 1. Validate plan/ec & enforce MANDATORY PRE-READ AUTH GATE BEFORE touching out_report or payload! */
    if (!lrc_plan_valid(plan) || ec == nullptr || !span_valid(ec, sizeof(*ec))) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (ec->struct_size != sizeof(lynx_ec_t)) {
        return LYNX_ABI_MISMATCH;
    }
    if (ec->mode != LYNX_EC_BOUNDED_DISTANCE && ec->mode != LYNX_EC_AUTH_PMDS) {
        return LYNX_UNSUPPORTED;
    }
    if (auth != nullptr && !span_valid(auth, sizeof(*auth))) {
        return LYNX_INVALID_ARGUMENT;
    }
    const LynxResult auth_pre = integrity::validate_ec_auth_preread(ec->mode, auth);
    if (auth_pre != LYNX_SUCCESS) {
        return auth_pre;
    }

    /* Strict capability gate: LYNX_EC_AUTH_PMDS only on 300/305; BDD only on BDD-capable profiles */
    if (ec->mode == LYNX_EC_AUTH_PMDS && (plan->caps & LYNX_CAP_AUTH_PMDS) == 0u) {
        return LYNX_UNSUPPORTED;
    }
    if (ec->mode == LYNX_EC_BOUNDED_DISTANCE && (plan->caps & LYNX_CAP_BDD) == 0u) {
        return LYNX_UNSUPPORTED;
    }
    /* Whenever auth != nullptr, require a caller-seeded wire_hash (reject unseeded zero wire_hash!) */
    if (auth != nullptr && plan->has_wire_hash == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }

    if (out_report != nullptr) {
        if (!span_valid(out_report, sizeof(*out_report))) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (out_report->struct_size != 0u &&
            out_report->struct_size != sizeof(lynx_error_report_t)) {
            return LYNX_ABI_MISMATCH;
        }
    }

    const bool is_p309_bdd =
        (plan->variant == LRC_VAR_P309_H4_SHIFT4 && ec->mode == LYNX_EC_BOUNDED_DISTANCE);
    const bool is_scalar_ec =
        (plan->alpha == 1u && (plan->base_field_bits == 8u || plan->base_field_bits == 16u) &&
         plan->l <= kMaxScalarGroups && (plan->l + plan->r) <= kMaxScalarSynRows);
    if (!is_p309_bdd && !is_scalar_ec) {
        return LYNX_UNSUPPORTED;
    }

    if (caller_shards == nullptr || workspace == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const std::size_t unit = static_cast<std::size_t>(plan->alpha) * static_cast<std::size_t>(plan->symbol_bytes);
    if (shard_bytes == 0u || (shard_bytes % unit) != 0u) {
        return LYNX_INVALID_SIZE;
    }
    const std::size_t need_ws = lrc_workspace_bytes(plan, LRC_OP_LOCATE_EC, shard_bytes);
    if (need_ws == 0u) {
        return LYNX_INVALID_SIZE;
    }
    if (!span_valid(workspace, workspace_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (workspace_bytes < need_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    /* Resolve erased node set (from erased_nodes/erased_count or ec->erased) */
    lynx_mask_t era_mask;
    uint32_t er_cnt = 0u;
    const LynxResult er_rc = validate_ec_erased_inputs(
        plan, ec, erased_nodes, erased_count, &era_mask, &er_cnt);
    if (er_rc != LYNX_SUCCESS) {
        return er_rc;
    }

    const KernelTable& kref = resolve_kt(kt);

    /* Validate all caller shard buffers & complete disjointness BEFORE staging or mutating anything */
    const LynxResult ov_rc = validate_ec_buffers_and_overlaps(
        plan, kref, ec, auth, erased_nodes, erased_count,
        caller_shards, shard_bytes, out_report, workspace, workspace_bytes);
    if (ov_rc != LYNX_SUCCESS) {
        return ov_rc;
    }

    /* Partition caller workspace into staged[n], syn_rows, and sub_ws */
    std::size_t ws_avail = 0u;
    uint8_t* ws = align_up_64(workspace, workspace_bytes, &ws_avail);
    if (ws == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    const std::size_t stride = round_up_64(shard_bytes);

    uint32_t err_nodes[8];
    uint32_t err_cnt = 0u;
    bool syndrome_is_zero = false;
    uint8_t* sub_ws = nullptr;
    std::size_t sub_ws_bytes = 0u;

    const LynxResult sr_rc = (plan->n <= 64u && (plan->l + plan->r) <= 24u)
        ? locate_stage_and_search_impl<64u, false>(
              plan, kref, ec, auth, is_p309_bdd, erased_nodes, erased_count, era_mask,
              caller_shards, shard_bytes, ws, ws_avail, stride,
              err_nodes, &err_cnt, &syndrome_is_zero, &sub_ws, &sub_ws_bytes, out_stats)
        : locate_stage_and_search_impl<kLrcMaxNodes, true>(
              plan, kref, ec, auth, is_p309_bdd, erased_nodes, erased_count, era_mask,
              caller_shards, shard_bytes, ws, ws_avail, stride,
              err_nodes, &err_cnt, &syndrome_is_zero, &sub_ws, &sub_ws_bytes, out_stats);
    if (sr_rc != LYNX_SUCCESS) {
        return sr_rc;
    }

    lynx_mask_t err_mask;
    std::memset(&err_mask, 0, sizeof(err_mask));
    lynx_mask_t commit_mask = era_mask;
    for (uint32_t i = 0u; i < err_cnt; ++i) {
        mask_set_bit(&err_mask, err_nodes[i]);
        mask_set_bit(&commit_mask, err_nodes[i]);
    }

    const LynxResult cv_rc = apply_correction
        ? ((plan->n <= 64u)
               ? commit_located_n64(
                     plan, kref, ec->mode, auth, syndrome_is_zero, ws, stride,
                     shard_bytes, commit_mask, caller_shards, sub_ws, sub_ws_bytes)
               : commit_located_wide(
                     plan, kref, ec->mode, auth, syndrome_is_zero, ws, stride,
                     shard_bytes, commit_mask, caller_shards, sub_ws, sub_ws_bytes))
        : verify_only_located(
              plan, kref, auth, ws, stride, shard_bytes, sub_ws, sub_ws_bytes);
    if (cv_rc != LYNX_SUCCESS) {
        return cv_rc;
    }

    if (out_report != nullptr) {
        lynx_error_report_t rep;
        std::memset(&rep, 0, sizeof(rep));
        rep.struct_size   = sizeof(lynx_error_report_t);
        rep.mode          = ec->mode;
        rep.errors        = err_cnt;
        rep.erasures      = er_cnt;
        rep.rank          = err_cnt + er_cnt;
        rep.authenticated = (auth != nullptr) ? 1u : 0u;
        rep.error_nodes   = err_mask;
        rep.erased_nodes  = era_mask;
        *out_report = rep;
    }
    return LYNX_SUCCESS;
}

namespace {

LYNX_NOINLINE LynxResult p308_run_18probe_loop(
    const LrcPlan*          plan,
    const KernelTable&      kref,
    const lynx_integrity_t* auth,
    ScalarSearchCtx*        sctx,
    uint8_t* const*         syn_rows,
    uint8_t* const*         staged_bufs,
    std::size_t             shard_bytes,
    uint8_t*                sub_ws,
    std::size_t             sub_ws_bytes,
    uint32_t                err_nodes[8],
    uint32_t*               out_err_cnt,
    bool*                   out_located) noexcept {
    *out_located = false;
    const uint32_t basis_dim  = sctx->basis_dim;
    const uint32_t num_probes = (basis_dim == 1u) ? 1u : 19u;
    uint16_t syn_probe[kMaxScalarSynRows];
    bool located = false;
    uint32_t err_cnt = 0u;
    constexpr std::size_t w3_batch_cap = 16u;

    for (uint32_t pk = 1u; pk <= num_probes && !located && !sctx->terminal_digest_reject; ++pk) {
        build_vandermonde_probe(sctx->syn_basis, basis_dim, 6u, 8u, static_cast<uint16_t>(pk), syn_probe);
        P308CandList clist;
        locate_p308_18probe_collect(plan, syn_probe, &clist);

        uint32_t w3_indices[16];
        uint32_t w3_cnt = 0u;
        for (uint32_t ci = 0u; ci < clist.count && !sctx->terminal_digest_reject; ++ci) {
            if (clist.len[ci] == 3u) {
                if (w3_cnt < 16u) {
                    w3_indices[w3_cnt++] = ci;
                }
                continue;
            }
            if (try_accept_scalar_candidate(sctx, clist.nodes[ci], clist.len[ci], clist.len[ci], err_nodes, &err_cnt)) {
                located = true;
                break;
            }
        }
        if (located || sctx->terminal_digest_reject || w3_cnt == 0u) {
            continue;
        }

        if (w3_cnt >= 2u && auth != nullptr) {
            uint32_t valid_ci[16];
            uint8_t  valid_coeff[16][3][6];
            uint32_t valid_nz[16][8];
            uint32_t valid_aw[16];
            uint32_t valid_cnt = 0u;
            for (uint32_t wi = 0u; wi < w3_cnt; ++wi) {
                const uint32_t ci = w3_indices[wi];
                const uint32_t* cnd = clist.nodes[ci];
                const uint32_t delta = pmds_excess(plan, cnd, 3u);
                const bool pure_glob = all_nodes_in_globals(plan, cnd, 3u);
                if (delta > (plan->r - 1u) && !pure_glob) {
                    continue;
                }
                uint8_t  c_mat[3][6];
                uint32_t nz[8];
                uint32_t aw = 0u;
                if (!solve_p308_w3_linear_basis(plan, cnd, sctx->syn_basis, basis_dim, c_mat, nz, &aw)) {
                    continue;
                }
                valid_ci[valid_cnt] = ci;
                valid_aw[valid_cnt] = aw;
                for (uint32_t q = 0u; q < 3u; ++q) {
                    for (uint32_t r = 0u; r < 6u; ++r) {
                        valid_coeff[valid_cnt][q][r] = c_mat[q][r];
                    }
                }
                for (uint32_t k = 0u; k < 8u; ++k) {
                    valid_nz[valid_cnt][k] = nz[k];
                }
                ++valid_cnt;
            }

            if (valid_cnt >= 2u) {
                static constexpr std::size_t kMbWsBytes =
                    (sizeof(integrity::Sha256StripeMbStream) + 63u) & ~std::size_t(63u);
                if (sub_ws_bytes < kMbWsBytes + 16u * 64u) {
                    return LYNX_WORKSPACE_TOO_SMALL;
                }
                auto* const mb_ptr =
                    ::new (static_cast<void*>(sub_ws)) integrity::Sha256StripeMbStream;
                uint8_t* const strip_base = sub_ws + kMbWsBytes;
                const std::size_t ws_per_lane = ((sub_ws_bytes - kMbWsBytes) / 16u) & ~std::size_t(63u);
                const std::size_t strip_stride = (ws_per_lane >= 4096u) ? 4096u : ws_per_lane;

                for (uint32_t base = 0u; base < valid_cnt && !located && !sctx->terminal_digest_reject; ) {
                    uint32_t batch_vi[16];
                    std::size_t active_b = 0u;

                    while (base < valid_cnt && active_b < w3_batch_cap) {
                        const uint32_t vi = base++;
                        ++sctx->stat_full_solves;
                        if (canonical_support_already_rejected(sctx, valid_nz[vi], valid_aw[vi])) {
                            ++sctx->stat_rejected_cache_hits;
                            continue;
                        }
                        batch_vi[active_b++] = vi;
                    }

                    if (active_b == 0u) {
                        continue;
                    }

                    integrity::Sha256StripeMbStream& mb = *mb_ptr;
                    const LynxResult irc = integrity::sha256_stripe_mb_init(
                        &mb, plan->wire_hash, auth->stripe_id, auth->generation,
                        active_b, 16u, shard_bytes, kref.isa);
                    if (irc != LYNX_SUCCESS) {
                        return irc;
                    }

                    for (uint32_t d = 0u; d < 16u; ++d) {
                        for (std::size_t off = 0u; off < shard_bytes; off += strip_stride) {
                            const std::size_t len =
                                (shard_bytes - off > strip_stride) ? strip_stride : (shard_bytes - off);
                            const uint8_t* syn_strip[6] = {
                                syn_rows[0] + off, syn_rows[1] + off, syn_rows[2] + off,
                                syn_rows[3] + off, syn_rows[4] + off, syn_rows[5] + off,
                            };
                            const uint8_t* lane_ptrs[16u]{};
                            for (std::size_t bi = 0u; bi < active_b; ++bi) {
                                const uint32_t vi = batch_vi[bi];
                                const uint32_t* cnd = clist.nodes[valid_ci[vi]];
                                uint32_t hit_q = 3u;
                                if (cnd[0] == d) hit_q = 0u;
                                else if (cnd[1] == d) hit_q = 1u;
                                else if (cnd[2] == d) hit_q = 2u;

                                if (hit_q == 3u) {
                                    lane_ptrs[bi] = staged_bufs[d] + off;
                                } else {
                                    uint8_t* slot = strip_base + bi * strip_stride;
                                    std::memcpy(slot, staged_bufs[d] + off, len);
                                    kref.gf8_lincomb(
                                        slot, syn_strip, valid_coeff[vi][hit_q], 6u, len, true);
                                    lane_ptrs[bi] = slot;
                                }
                            }
                            const LynxResult urc =
                                integrity::sha256_stripe_mb_update(&mb, lane_ptrs, len);
                            if (urc != LYNX_SUCCESS) {
                                return urc;
                            }
                        }
                    }

                    lynx_hash_t digests[16];
                    sctx->stat_sha_calls += static_cast<uint32_t>(active_b);
                    const LynxResult frc = integrity::sha256_stripe_mb_final(&mb, digests);
                    if (frc != LYNX_SUCCESS) {
                        return frc;
                    }

                    const uint8_t* syn_const[6] = {
                        syn_rows[0], syn_rows[1], syn_rows[2],
                        syn_rows[3], syn_rows[4], syn_rows[5],
                    };
                    for (std::size_t bi = 0u; bi < active_b; ++bi) {
                        const uint32_t vi = batch_vi[bi];
                        const uint32_t* cnd = clist.nodes[valid_ci[vi]];
                        if (integrity::digest_equal_ct(digests[bi].bytes, auth->expected_digest.bytes)) {
                            for (uint32_t q = 0u; q < 3u; ++q) {
                                kref.gf8_lincomb(
                                    staged_bufs[cnd[q]], syn_const, valid_coeff[vi][q],
                                    6u, shard_bytes, true);
                            }
                            err_cnt = valid_aw[vi];
                            for (uint32_t k = 0u; k < err_cnt; ++k) {
                                err_nodes[k] = valid_nz[vi][k];
                            }
                            located = true;
                            break;
                        }
                        sctx->saw_digest_failure = true;
                        if (static_cast<uint64_t>(valid_aw[vi]) + 3ULL < static_cast<uint64_t>(plan->distance)) {
                            sctx->terminal_digest_reject = true;
                            break;
                        }
                        record_rejected_canonical_support(sctx, valid_nz[vi], valid_aw[vi]);
                    }
                }
                continue;
            }
        }

        for (uint32_t wi = 0u; wi < w3_cnt && !sctx->terminal_digest_reject; ++wi) {
            const uint32_t ci = w3_indices[wi];
            if (try_accept_scalar_candidate(sctx, clist.nodes[ci], 3u, 3u, err_nodes, &err_cnt)) {
                located = true;
                break;
            }
        }
    }

    if (located) {
        *out_err_cnt = err_cnt;
        *out_located = true;
    }
    return LYNX_SUCCESS;
}

} // namespace

LynxResult lrc_p308_auth_locate_e3(
    const LrcPlan*          plan,
    const KernelTable*      kt,
    const lynx_integrity_t* auth,
    const lynx_rw_t*        caller_shards,
    std::size_t             shard_bytes,
    lynx_error_report_t*    out_report,
    bool                    apply_correction,
    void*                   workspace,
    std::size_t             workspace_bytes) noexcept {
    /* 1. Strict pre-read authentication gate BEFORE inspecting out_report or reading ANY payload byte! */
    if (!lrc_plan_valid(plan)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (plan->variant != LRC_VAR_P308_H4_ORBIT) {
        return LYNX_UNSUPPORTED;
    }
    if (auth != nullptr && !span_valid(auth, sizeof(*auth))) {
        return LYNX_INVALID_ARGUMENT;
    }
    const LynxResult auth_pre = integrity::validate_ec_auth_preread(LYNX_EC_AUTH_PMDS, auth);
    if (auth_pre != LYNX_SUCCESS) {
        return auth_pre;
    }
    if (plan->has_wire_hash == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (out_report != nullptr) {
        if (!span_valid(out_report, sizeof(*out_report))) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (out_report->struct_size != 0u &&
            out_report->struct_size != sizeof(lynx_error_report_t)) {
            return LYNX_ABI_MISMATCH;
        }
    }

    if (caller_shards == nullptr || workspace == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (shard_bytes == 0u) {
        return LYNX_INVALID_SIZE;
    }
    const std::size_t need_ws = lrc_workspace_bytes(plan, LRC_OP_LOCATE_EC, shard_bytes);
    if (need_ws == 0u) {
        return LYNX_INVALID_SIZE;
    }
    if (!span_valid(workspace, workspace_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (workspace_bytes < need_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const KernelTable& kref = resolve_kt(kt);

    const LynxResult ov_rc = validate_ec_buffers_and_overlaps(
        plan, kref, nullptr, auth, nullptr, 0u,
        caller_shards, shard_bytes, out_report, workspace, workspace_bytes);
    if (ov_rc != LYNX_SUCCESS) {
        return ov_rc;
    }

    std::size_t ws_avail = 0u;
    uint8_t* ws = align_up_64(workspace, workspace_bytes, &ws_avail);
    if (ws == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    const std::size_t stride = round_up_64(shard_bytes);
    uint8_t* staged_bufs[22];
    const uint8_t* staged_const[22];
    lynx_ro_t staged_ro[22];
    for (uint32_t i = 0u; i < 22u; ++i) {
        staged_bufs[i]  = ws + static_cast<std::size_t>(i) * stride;
        staged_const[i] = staged_bufs[i];
        staged_ro[i]    = {staged_bufs[i], shard_bytes};
        std::memcpy(staged_bufs[i], caller_shards[i].data, shard_bytes);
    }
    uint8_t* syn_rows[6];
    for (uint32_t r = 0u; r < 6u; ++r) {
        syn_rows[r] = ws + static_cast<std::size_t>(22u + r) * stride;
    }
    const std::size_t sub_off = static_cast<std::size_t>(22u + 6u + 2u) * stride;
    uint8_t* sub_ws           = ws + sub_off;
    const std::size_t sub_ws_bytes = (ws_avail > sub_off) ? (ws_avail - sub_off) : 0u;

    const bool syn_zero = compute_scalar_syndromes(plan, kref, staged_const, shard_bytes, syn_rows);

    uint32_t err_nodes[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint32_t err_cnt = 0u;

    if (!syn_zero) {
        bool no_erased[kLrcMaxNodes];
        std::memset(no_erased, 0, sizeof(no_erased));
        ScalarSearchCtx sctx{};
        sctx.plan                   = plan;
        sctx.kt                     = &kref;
        sctx.mode                   = LYNX_EC_AUTH_PMDS;
        sctx.max_errors_cap         = 3u;
        sctx.auth                   = auth;
        sctx.erased_nodes           = nullptr;
        sctx.erased_count           = 0u;
        sctx.is_erased              = no_erased;
        sctx.caller_shards          = caller_shards;
        sctx.syn_rows               = syn_rows;
        sctx.staged_bufs            = staged_bufs;
        sctx.staged_ro              = staged_ro;
        sctx.shard_bytes            = shard_bytes;
        sctx.saw_digest_failure     = false;
        sctx.terminal_digest_reject = false;

        /* Extract Vandermonde basis lanes across ALL byte offsets via small8. */
        uint16_t syn_basis[kMaxBasisDim][kMaxScalarSynRows];
        const uint32_t basis_dim = extract_syndrome_basis_small8(
            syn_rows, 6u, shard_bytes, 8u, 6u, syn_basis);
        sctx.syn_basis = syn_basis;
        sctx.basis_dim = basis_dim;

        bool located = false;
        const LynxResult pr_rc = p308_run_18probe_loop(
            plan, kref, auth, &sctx, syn_rows, staged_bufs, shard_bytes,
            sub_ws, sub_ws_bytes, err_nodes, &err_cnt, &located);
        if (pr_rc != LYNX_SUCCESS) {
            return pr_rc;
        }
        /* Fallback to no-erasure search reusing syn_basis (e <= 2 / globals / zero-agg e = 3). */
        if (!located && !sctx.terminal_digest_reject) {
            located = find_scalar_no_erasure_from_basis(&sctx, false, err_nodes, &err_cnt);
        }
        if (!located) {
            return sctx.saw_digest_failure ? LYNX_INTEGRITY_FAILURE : LYNX_UNCORRECTABLE;
        }
    }

    /* Mandatory Atomic VTC commit (EVEN when syn_zero == true!) */
    lynx_mask_t err_mask;
    std::memset(&err_mask, 0, sizeof(err_mask));
    for (uint32_t i = 0u; i < err_cnt; ++i) {
        mask_set_bit(&err_mask, err_nodes[i]);
    }

    if (apply_correction) {
        LrcVtcParityCtx pctx = {plan, &kref, sub_ws, sub_ws_bytes};
        const lynx_ro_t pctx_ro = {&pctx, sizeof(pctx)};
        const LynxResult vtc_rc = integrity::verify_and_commit_stripe(
            LYNX_EC_AUTH_PMDS, plan->wire_hash, auth, syn_zero,
            plan->k, plan->n, shard_bytes,
            staged_ro, err_mask, caller_shards,
            &p308_vtc_parity_cb, pctx_ro);
        if (vtc_rc != LYNX_SUCCESS) {
            return vtc_rc;
        }
    } else {
        const LynxResult prc = verify_active_checked_ws(plan, &kref, staged_const, shard_bytes, sub_ws, sub_ws_bytes);
        if (prc != LYNX_SUCCESS) {
            return prc;
        }
        const LynxResult arc = integrity::verify_stripe_digest(
            plan->wire_hash, auth, staged_ro, plan->k, shard_bytes);
        if (arc != LYNX_SUCCESS) {
            return arc;
        }
    }

    if (out_report != nullptr) {
        lynx_error_report_t rep;
        std::memset(&rep, 0, sizeof(rep));
        rep.struct_size   = sizeof(lynx_error_report_t);
        rep.mode          = LYNX_EC_AUTH_PMDS;
        rep.errors        = err_cnt;
        rep.erasures      = 0u;
        rep.rank          = err_cnt;
        rep.authenticated = 1u;
        rep.error_nodes   = err_mask;
        *out_report = rep;
    }
    return LYNX_SUCCESS;
}

} // namespace lrc
} // namespace lynx_internal
