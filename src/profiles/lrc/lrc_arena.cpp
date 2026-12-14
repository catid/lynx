/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * lrc_arena.cpp — Top-level Track D Unified LRC Arena Dispatchers, Workspace
 * Sizing, Strict Overlap/Boundary Validation & Write-Histogram Measurement.
 *
 * Compiles strictly as ISA BASELINE (literal 0 SIMD instructions, 0 .init_array,
 * 0 .text COMDATs, 0 hot-path heap allocations).
 */

#define LYNX_ENFORCE_BASELINE_TU 1

#include "profiles/lrc/lrc_internal.hpp"

#include <cstring>

namespace lynx_internal {
namespace lrc {

namespace {

bool is_active_variant(LrcArenaVariant v) noexcept {
    return v == LRC_VAR_P300_SUMRANK ||
           v == LRC_VAR_P301_CAUCHY ||
           v == LRC_VAR_P305_H3_CERTIFIED ||
           v == LRC_VAR_P308_H4_ORBIT ||
           v == LRC_VAR_P309_H4_SHIFT4 ||
           v == LRC_VAR_ARENA_SCALAR_64_8_8;
}

bool is_challenger_variant(LrcArenaVariant v) noexcept {
    return v == LRC_VAR_ARENA_AS_PACK4_LW ||
           v == LRC_VAR_ARENA_AS_PACK4_RF ||
           v == LRC_VAR_ARENA_FROB16_ONDEMAND ||
           v == LRC_VAR_ARENA_FROB16_ORBIT_SORTED ||
           v == LRC_VAR_ARENA_D32_TRANSPOSE ||
           v == LRC_VAR_ARENA_A32_TRANSPOSE ||
           v == LRC_VAR_ARENA_D64_TRANSPOSE ||
           v == LRC_VAR_ARENA_A64_TRANSPOSE;
}

bool shard_bytes_valid_for_plan(const LrcPlan* plan, std::size_t shard_bytes) noexcept {
    if (shard_bytes == 0u) {
        return false;
    }
    const std::size_t unit = static_cast<std::size_t>(plan->alpha) * static_cast<std::size_t>(plan->symbol_bytes);
    if (unit == 0u || (shard_bytes % unit) != 0u) {
        return false;
    }
    if (shard_bytes > (SIZE_MAX / 256u)) {
        return false;
    }
    return true;
}

bool safe_mul_size(std::size_t a, std::size_t b, std::size_t* out) noexcept {
    if (a != 0u && b > (SIZE_MAX / a)) {
        return false;
    }
    *out = a * b;
    return true;
}

bool safe_add_size(std::size_t a, std::size_t b, std::size_t* out) noexcept {
    if (b > (SIZE_MAX - a)) {
        return false;
    }
    *out = a + b;
    return true;
}

bool overlaps_attached_orbit_table(
    const LrcPlan* plan,
    const void*    ptr,
    std::size_t    bytes) noexcept {
    const Frob16OrbitTable* ot = plan->frob16_orbit_table;
    if (ot == nullptr) {
        return false;
    }
    return spans_overlap(ptr, bytes, ot, sizeof(*ot)) ||
           spans_overlap(ptr, bytes, ot->storage_base, ot->storage_bytes);
}

} // namespace

LynxResult lrc_plan_init(
    LrcArenaVariant    variant,
    uint32_t           k,
    uint32_t           l,
    uint32_t           r,
    const lynx_hash_t* wire_hash,
    LrcPlan*           out_plan) noexcept {
    if (out_plan == nullptr || !span_valid(out_plan, sizeof(*out_plan))) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (wire_hash != nullptr) {
        if (!span_valid(wire_hash, sizeof(*wire_hash))) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(wire_hash, sizeof(*wire_hash), out_plan, sizeof(*out_plan))) {
            return LYNX_OVERLAP;
        }
    }

    LrcPlan tmp{};
    tmp.variant = variant;

    LynxResult rc = LYNX_UNSUPPORTED;
    if (is_active_variant(variant)) {
        rc = init_active_plan(variant, k, l, r, &tmp);
    } else if (is_challenger_variant(variant)) {
        rc = init_challenger_plan(variant, FROB16_SEED_KUMMER_VK, &tmp);
        if (rc == LYNX_SUCCESS) {
            if ((k != 0u && k != tmp.k) || (l != 0u && l != tmp.l) || (r != 0u && r != tmp.r)) {
                return LYNX_INVALID_GEOMETRY;
            }
        }
    } else {
        return LYNX_UNSUPPORTED;
    }
    if (rc != LYNX_SUCCESS) {
        return rc;
    }

    tmp.magic = kLrcPlanMagic;
    if (wire_hash != nullptr) {
        tmp.wire_hash     = *wire_hash;
        tmp.has_wire_hash = 1u;
    }
    *out_plan = tmp;
    return LYNX_SUCCESS;
}

LynxResult lrc_plan_init_frob16(
    LrcArenaVariant    variant,
    Frob16SeedKind     seed_kind,
    const lynx_hash_t* wire_hash,
    LrcPlan*           out_plan) noexcept {
    if (out_plan == nullptr || !span_valid(out_plan, sizeof(*out_plan))) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (variant != LRC_VAR_ARENA_FROB16_ONDEMAND &&
        variant != LRC_VAR_ARENA_FROB16_ORBIT_SORTED) {
        return LYNX_UNSUPPORTED;
    }
    if (wire_hash != nullptr) {
        if (!span_valid(wire_hash, sizeof(*wire_hash))) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(wire_hash, sizeof(*wire_hash), out_plan, sizeof(*out_plan))) {
            return LYNX_OVERLAP;
        }
    }

    LrcPlan tmp{};
    tmp.variant = variant;
    const LynxResult rc = init_challenger_plan(variant, seed_kind, &tmp);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    tmp.magic = kLrcPlanMagic;
    if (wire_hash != nullptr) {
        tmp.wire_hash     = *wire_hash;
        tmp.has_wire_hash = 1u;
    }
    *out_plan = tmp;
    return LYNX_SUCCESS;
}

std::size_t lrc_workspace_bytes(
    const LrcPlan* plan,
    LrcOp          op,
    std::size_t    shard_bytes) noexcept {
    if (!lrc_plan_valid(plan) || !shard_bytes_valid_for_plan(plan, shard_bytes)) {
        return 0u;
    }
    const std::size_t stride   = round_up_64(shard_bytes);
    const std::size_t pkt_b    = shard_bytes / plan->alpha;
    const std::size_t p_stride = round_up_64(pkt_b);
    if (stride == SIZE_MAX || p_stride == SIZE_MAX) {
        return 0u;
    }

    std::size_t need = 0u;
    switch (op) {
        case LRC_OP_ENCODE:
            if (plan->variant == LRC_VAR_P308_H4_ORBIT) {
                need = 20u * stride;
            } else if (plan->variant == LRC_VAR_P309_H4_SHIFT4) {
                need = 52u * p_stride;
            } else if (plan->variant == LRC_VAR_ARENA_AS_PACK4_LW) {
                need = 22u * p_stride;
            } else if (plan->variant == LRC_VAR_ARENA_D32_TRANSPOSE ||
                       plan->variant == LRC_VAR_ARENA_A32_TRANSPOSE ||
                       plan->variant == LRC_VAR_ARENA_D64_TRANSPOSE ||
                       plan->variant == LRC_VAR_ARENA_A64_TRANSPOSE) {
                const std::size_t h = plan->r;
                need = (h * h + 5u) * p_stride;
            } else if (plan->base_field_bits == 32u) {
                need = 2u * stride;
            } else {
                need = stride;
            }
            break;

        case LRC_OP_VERIFY: {
            const std::size_t enc_need = lrc_workspace_bytes(plan, LRC_OP_ENCODE, shard_bytes);
            if (enc_need == 0u) {
                return 0u;
            }
            if (plan->variant == LRC_VAR_ARENA_D32_TRANSPOSE ||
                plan->variant == LRC_VAR_ARENA_A32_TRANSPOSE ||
                plan->variant == LRC_VAR_ARENA_D64_TRANSPOSE ||
                plan->variant == LRC_VAR_ARENA_A64_TRANSPOSE) {
                const std::size_t t5 = 5u * p_stride;
                need = (stride > t5) ? stride : t5;
            } else {
                std::size_t par_bufs = 0u;
                if (!safe_mul_size(static_cast<std::size_t>(plan->l + plan->r + 2u), stride, &par_bufs) ||
                    !safe_add_size(par_bufs, enc_need, &need)) {
                    return 0u;
                }
            }
            break;
        }

        case LRC_OP_REPAIR_SUBPKT:
        case LRC_OP_DECODE:
            if (plan->variant == LRC_VAR_P309_H4_SHIFT4) {
                need = 24u * p_stride;
            } else if (plan->variant == LRC_VAR_ARENA_AS_PACK4_LW ||
                       plan->variant == LRC_VAR_ARENA_AS_PACK4_RF) {
                need = stride;
            } else if (plan->variant == LRC_VAR_ARENA_FROB16_ONDEMAND ||
                       plan->variant == LRC_VAR_ARENA_FROB16_ORBIT_SORTED) {
                need = 8u * stride;
            } else if (plan->variant == LRC_VAR_ARENA_D32_TRANSPOSE ||
                       plan->variant == LRC_VAR_ARENA_A32_TRANSPOSE ||
                       plan->variant == LRC_VAR_ARENA_D64_TRANSPOSE ||
                       plan->variant == LRC_VAR_ARENA_A64_TRANSPOSE) {
                const std::size_t h = plan->r;
                /* Cover standalone single-global stage (n * stride + enc_ws) AND Mode-3 GF256 64x64 matrices */
                const std::size_t enc_need   = (h * h + 5u) * p_stride;
                const std::size_t stage_need = static_cast<std::size_t>(plan->n) * stride + enc_need;
                const std::size_t mat_need   = (plan->base_field_bits == 32u)
                    ? (3u * 64u * 64u * sizeof(Gf256Elem))
                    : 0u;
                const std::size_t mode3_need = (2u * h * h + 4u) * p_stride + mat_need;
                need = (stage_need > mode3_need) ? stage_need : mode3_need;
            } else {
                /* Active scalar decode: loc_sums[l] + rhs_buf[r] + tmp_a + tmp_b */
                need = static_cast<std::size_t>(plan->l + plan->r + 2u) * stride;
            }
            break;

        case LRC_OP_LOCATE_EC: {
            const std::size_t ver_need = lrc_workspace_bytes(plan, LRC_OP_VERIFY, shard_bytes);
            const std::size_t dec_need = lrc_workspace_bytes(plan, LRC_OP_DECODE, shard_bytes);
            if (ver_need == 0u || dec_need == 0u) {
                return 0u;
            }
            const std::size_t sub_need = (ver_need > dec_need) ? ver_need : dec_need;
            std::size_t stage_and_syn = 0u;
            if (plan->variant == LRC_VAR_P309_H4_SHIFT4) {
                std::size_t stage_part = 0u;
                std::size_t syn_part   = 0u;
                if (!safe_mul_size(static_cast<std::size_t>(plan->n + 2u), stride, &stage_part) ||
                    !safe_mul_size(24u, p_stride, &syn_part) ||
                    !safe_add_size(stage_part, syn_part, &stage_and_syn) ||
                    !safe_add_size(stage_and_syn, sub_need, &need)) {
                    return 0u;
                }
            } else {
                if (!safe_mul_size(static_cast<std::size_t>(plan->n + plan->l + plan->r + 2u), stride, &stage_and_syn) ||
                    !safe_add_size(stage_and_syn, sub_need, &need)) {
                    return 0u;
                }
            }
            break;
        }

        default:
            return 0u;
    }

    std::size_t total = 0u;
    if (!safe_add_size(need, 64u, &total)) {
        return 0u;
    }
    return total;
}

LynxResult lrc_encode(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    if (!lrc_plan_valid(plan) || data_shards == nullptr ||
        local_parities == nullptr || global_parities == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!shard_bytes_valid_for_plan(plan, shard_bytes)) {
        return LYNX_INVALID_SIZE;
    }
    const std::size_t need_ws = lrc_workspace_bytes(plan, LRC_OP_ENCODE, shard_bytes);
    if (workspace == nullptr || !span_valid(workspace, workspace_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (workspace_bytes < need_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const std::size_t data_arr_bytes = static_cast<std::size_t>(plan->k) * sizeof(const uint8_t*);
    const std::size_t loc_arr_bytes  = static_cast<std::size_t>(plan->l) * sizeof(uint8_t*);
    const std::size_t glob_arr_bytes = static_cast<std::size_t>(plan->r) * sizeof(uint8_t*);
    if (!span_valid(data_shards, data_arr_bytes) ||
        !span_valid(local_parities, loc_arr_bytes) ||
        !span_valid(global_parities, glob_arr_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }

    const KernelTable& kref = resolve_kt(kt);

    /* Validate workspace disjointness from all live control/descriptor metadata & attached orbit table */
    if (spans_overlap(workspace, workspace_bytes, plan, sizeof(*plan)) ||
        overlaps_attached_orbit_table(plan, workspace, workspace_bytes) ||
        spans_overlap(workspace, workspace_bytes, &kref, sizeof(kref)) ||
        spans_overlap(workspace, workspace_bytes, data_shards, data_arr_bytes) ||
        spans_overlap(workspace, workspace_bytes, local_parities, loc_arr_bytes) ||
        spans_overlap(workspace, workspace_bytes, global_parities, glob_arr_bytes)) {
        return LYNX_OVERLAP;
    }

    /* Validate every input and output pointer & strict disjointness BEFORE mutating any output */
    for (uint32_t i = 0u; i < plan->k; ++i) {
        if (data_shards[i] == nullptr || !span_valid(data_shards[i], shard_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(data_shards[i], shard_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
    }

    uint8_t* all_out[kLrcMaxGroups + kLrcMaxGlobalR];
    uint32_t out_cnt = 0u;
    for (uint32_t g = 0u; g < plan->l; ++g) {
        if (local_parities[g] == nullptr || !span_valid(local_parities[g], shard_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        all_out[out_cnt++] = local_parities[g];
    }
    for (uint32_t j = 0u; j < plan->r; ++j) {
        if (global_parities[j] == nullptr || !span_valid(global_parities[j], shard_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        all_out[out_cnt++] = global_parities[j];
    }
    for (uint32_t a = 0u; a < out_cnt; ++a) {
        if (spans_overlap(all_out[a], shard_bytes, workspace, workspace_bytes) ||
            spans_overlap(all_out[a], shard_bytes, plan, sizeof(*plan)) ||
            overlaps_attached_orbit_table(plan, all_out[a], shard_bytes) ||
            spans_overlap(all_out[a], shard_bytes, &kref, sizeof(kref)) ||
            spans_overlap(all_out[a], shard_bytes, data_shards, data_arr_bytes) ||
            spans_overlap(all_out[a], shard_bytes, local_parities, loc_arr_bytes) ||
            spans_overlap(all_out[a], shard_bytes, global_parities, glob_arr_bytes)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t b = a + 1u; b < out_cnt; ++b) {
            if (spans_overlap(all_out[a], shard_bytes, all_out[b], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
        for (uint32_t d = 0u; d < plan->k; ++d) {
            if (spans_overlap(all_out[a], shard_bytes, data_shards[d], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }

    std::size_t ws_avail = 0u;
    uint8_t* ws = align_up_64(workspace, workspace_bytes, &ws_avail);
    if (ws == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    if (is_active_variant(plan->variant)) {
        return encode_active(plan, kref, data_shards, local_parities, global_parities, shard_bytes, ws, ws_avail);
    }
    return encode_challenger(plan, kref, data_shards, local_parities, global_parities, shard_bytes, ws, ws_avail);
}

LynxResult lrc_verify(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    if (!lrc_plan_valid(plan) || all_shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!shard_bytes_valid_for_plan(plan, shard_bytes)) {
        return LYNX_INVALID_SIZE;
    }
    const std::size_t need_ws = lrc_workspace_bytes(plan, LRC_OP_VERIFY, shard_bytes);
    if (workspace == nullptr || !span_valid(workspace, workspace_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (workspace_bytes < need_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    const std::size_t all_arr_bytes = static_cast<std::size_t>(plan->n) * sizeof(const uint8_t*);
    if (!span_valid(all_shards, all_arr_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    const KernelTable& kref = resolve_kt(kt);
    if (spans_overlap(workspace, workspace_bytes, plan, sizeof(*plan)) ||
        overlaps_attached_orbit_table(plan, workspace, workspace_bytes) ||
        spans_overlap(workspace, workspace_bytes, &kref, sizeof(kref)) ||
        spans_overlap(workspace, workspace_bytes, all_shards, all_arr_bytes)) {
        return LYNX_OVERLAP;
    }
    for (uint32_t i = 0u; i < plan->n; ++i) {
        if (all_shards[i] == nullptr || !span_valid(all_shards[i], shard_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(all_shards[i], shard_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
    }

    std::size_t ws_avail = 0u;
    uint8_t* ws = align_up_64(workspace, workspace_bytes, &ws_avail);
    if (ws == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    if (is_active_variant(plan->variant)) {
        return verify_active(plan, kref, all_shards, shard_bytes, ws, ws_avail);
    }
    return verify_challenger(plan, kref, all_shards, shard_bytes, ws, ws_avail);
}

LynxResult lrc_plan_repair(
    const LrcPlan*  plan,
    const uint32_t* erased_nodes,
    uint32_t        erased_count,
    LrcRepairPlan*  out_repair_plan) noexcept {
    if (!lrc_plan_valid(plan) || erased_nodes == nullptr || out_repair_plan == nullptr || erased_count == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (erased_count > plan->n) {
        return LYNX_UNCORRECTABLE;
    }
    const std::size_t erased_arr_bytes = static_cast<std::size_t>(erased_count) * sizeof(uint32_t);
    if (!span_valid(erased_nodes, erased_arr_bytes) || !span_valid(out_repair_plan, sizeof(*out_repair_plan))) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (spans_overlap(out_repair_plan, sizeof(*out_repair_plan), plan, sizeof(*plan)) ||
        overlaps_attached_orbit_table(plan, out_repair_plan, sizeof(*out_repair_plan)) ||
        spans_overlap(out_repair_plan, sizeof(*out_repair_plan), erased_nodes, erased_arr_bytes)) {
        return LYNX_OVERLAP;
    }
    bool seen[kLrcMaxNodes];
    std::memset(seen, 0, sizeof(seen));
    for (uint32_t i = 0u; i < erased_count; ++i) {
        if (erased_nodes[i] >= plan->n || seen[erased_nodes[i]]) {
            return LYNX_INVALID_ARGUMENT;
        }
        seen[erased_nodes[i]] = true;
    }

    LrcRepairPlan tmp;
    std::memset(&tmp, 0, sizeof(tmp));
    LynxResult rc = LYNX_UNSUPPORTED;
    if (is_active_variant(plan->variant)) {
        rc = plan_repair_active(plan, erased_nodes, erased_count, &tmp);
    } else {
        rc = plan_repair_challenger(plan, erased_nodes, erased_count, &tmp);
    }
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    *out_repair_plan = tmp;
    return LYNX_SUCCESS;
}

LynxResult lrc_repair_subpackets(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    if (!lrc_plan_valid(plan) || erased_nodes == nullptr ||
        helper_packets == nullptr || out_recovered == nullptr || erased_count == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!shard_bytes_valid_for_plan(plan, shard_bytes)) {
        return LYNX_INVALID_SIZE;
    }
    const std::size_t need_ws = lrc_workspace_bytes(plan, LRC_OP_REPAIR_SUBPKT, shard_bytes);
    if (workspace == nullptr || !span_valid(workspace, workspace_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (workspace_bytes < need_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    if (plan->variant == LRC_VAR_ARENA_FROB16_ORBIT_SORTED) {
        if (plan->frob16_orbit_table == nullptr) {
            return LYNX_NOT_INITIALIZED;
        }
        if (!frob16_orbit_table_valid(plan->frob16_orbit_table) ||
            plan->frob16_seed != static_cast<uint32_t>(plan->frob16_orbit_table->seed_kind)) {
            return LYNX_INVALID_ARGUMENT;
        }
    }

    LrcRepairPlan rp;
    const LynxResult pr = lrc_plan_repair(plan, erased_nodes, erased_count, &rp);
    if (pr != LYNX_SUCCESS) {
        return pr;
    }

    const uint32_t total_slots          = plan->n * plan->alpha;
    const std::size_t erased_arr_bytes  = static_cast<std::size_t>(erased_count) * sizeof(uint32_t);
    const std::size_t helper_arr_bytes  = static_cast<std::size_t>(total_slots) * sizeof(const uint8_t*);
    const std::size_t out_arr_bytes     = static_cast<std::size_t>(erased_count) * sizeof(uint8_t*);
    if (!span_valid(helper_packets, helper_arr_bytes) ||
        !span_valid(out_recovered, out_arr_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }

    const KernelTable& kref = resolve_kt(kt);

    /* Validate workspace disjointness from all live metadata & attached table storage */
    if (spans_overlap(workspace, workspace_bytes, plan, sizeof(*plan)) ||
        overlaps_attached_orbit_table(plan, workspace, workspace_bytes) ||
        spans_overlap(workspace, workspace_bytes, &kref, sizeof(kref)) ||
        spans_overlap(workspace, workspace_bytes, erased_nodes, erased_arr_bytes) ||
        spans_overlap(workspace, workspace_bytes, helper_packets, helper_arr_bytes) ||
        spans_overlap(workspace, workspace_bytes, out_recovered, out_arr_bytes)) {
        return LYNX_OVERLAP;
    }

    const std::size_t pkt_bytes = shard_bytes / plan->alpha;
    /* Validate outputs & complete disjointness */
    for (uint32_t i = 0u; i < erased_count; ++i) {
        if (out_recovered[i] == nullptr || !span_valid(out_recovered[i], shard_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(out_recovered[i], shard_bytes, workspace, workspace_bytes) ||
            spans_overlap(out_recovered[i], shard_bytes, plan, sizeof(*plan)) ||
            overlaps_attached_orbit_table(plan, out_recovered[i], shard_bytes) ||
            spans_overlap(out_recovered[i], shard_bytes, &kref, sizeof(kref)) ||
            spans_overlap(out_recovered[i], shard_bytes, erased_nodes, erased_arr_bytes) ||
            spans_overlap(out_recovered[i], shard_bytes, helper_packets, helper_arr_bytes) ||
            spans_overlap(out_recovered[i], shard_bytes, out_recovered, out_arr_bytes)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t j = i + 1u; j < erased_count; ++j) {
            if (spans_overlap(out_recovered[i], shard_bytes, out_recovered[j], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }
    /* Validate ONLY requested helper packets (None-poisoned contract!) */
    for (uint32_t idx = 0u; idx < total_slots; ++idx) {
        if (rp.helper_mask[idx] == 0u) {
            continue;
        }
        const uint8_t* hp = helper_packets[idx];
        if (hp == nullptr) {
            return LYNX_NEED_MORE_DATA;
        }
        if (!span_valid(hp, pkt_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(hp, pkt_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t i = 0u; i < erased_count; ++i) {
            if (spans_overlap(out_recovered[i], shard_bytes, hp, pkt_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }

    std::size_t ws_avail = 0u;
    uint8_t* ws = align_up_64(workspace, workspace_bytes, &ws_avail);
    if (ws == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    if (is_active_variant(plan->variant)) {
        return repair_active_subpackets(plan, kref, rp, helper_packets, out_recovered, shard_bytes, ws, ws_avail);
    }
    return repair_challenger_subpackets(plan, kref, rp, helper_packets, out_recovered, shard_bytes, ws, ws_avail);
}

LynxResult lrc_decode_erased(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    const uint8_t* const* in_shards,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    if (!lrc_plan_valid(plan) || erased_nodes == nullptr ||
        in_shards == nullptr || out_recovered == nullptr || erased_count == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!shard_bytes_valid_for_plan(plan, shard_bytes)) {
        return LYNX_INVALID_SIZE;
    }
    const std::size_t need_ws = lrc_workspace_bytes(plan, LRC_OP_DECODE, shard_bytes);
    if (workspace == nullptr || !span_valid(workspace, workspace_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (workspace_bytes < need_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (plan->variant == LRC_VAR_ARENA_FROB16_ORBIT_SORTED && plan->frob16_orbit_table == nullptr) {
        return LYNX_NOT_INITIALIZED;
    }

    /* Validate erased_nodes range/uniqueness/recoverability before touching in_shards or outputs */
    LrcRepairPlan rp;
    const LynxResult pr = lrc_plan_repair(plan, erased_nodes, erased_count, &rp);
    if (pr != LYNX_SUCCESS) {
        return pr;
    }

    const std::size_t in_arr_bytes  = static_cast<std::size_t>(plan->n) * sizeof(const uint8_t*);
    const std::size_t out_arr_bytes = static_cast<std::size_t>(erased_count) * sizeof(uint8_t*);
    if (!span_valid(in_shards, in_arr_bytes) || !span_valid(out_recovered, out_arr_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (spans_overlap(workspace, workspace_bytes, in_shards, in_arr_bytes)) {
        return LYNX_OVERLAP;
    }
    for (uint32_t i = 0u; i < erased_count; ++i) {
        if (out_recovered[i] == nullptr || !span_valid(out_recovered[i], shard_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(out_recovered[i], shard_bytes, in_shards, in_arr_bytes)) {
            return LYNX_OVERLAP;
        }
    }

    bool is_erased[kLrcMaxNodes]{};
    for (uint32_t i = 0u; i < erased_count; ++i) {
        is_erased[erased_nodes[i]] = true;
    }

    /* Whole-shard contract: EVERY non-erased, non-null in_shards[nd] (even if unrequested by rp.helper_mask)
     * must be span-valid and strictly disjoint from workspace and all out_recovered[i]! */
    for (uint32_t nd = 0u; nd < plan->n; ++nd) {
        if (is_erased[nd] || in_shards[nd] == nullptr) {
            continue;
        }
        if (!span_valid(in_shards[nd], shard_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(in_shards[nd], shard_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t i = 0u; i < erased_count; ++i) {
            if (spans_overlap(out_recovered[i], shard_bytes, in_shards[nd], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }

    if (plan->alpha == 1u) {
        return lrc_repair_subpackets(
            plan, kt, erased_nodes, erased_count, in_shards, out_recovered,
            shard_bytes, workspace, workspace_bytes);
    }

    const std::size_t pkt_bytes = shard_bytes / plan->alpha;
    const uint32_t total_slots  = plan->n * plan->alpha;
    if (total_slots > 640u) {
        return LYNX_INTERNAL_ERROR;
    }
    const uint8_t* helper_pkts[640]{};
    for (uint32_t nd = 0u; nd < plan->n; ++nd) {
        if (is_erased[nd] || in_shards[nd] == nullptr) {
            continue;
        }
        for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
            helper_pkts[nd * plan->alpha + ps] = in_shards[nd] + static_cast<std::size_t>(ps) * pkt_bytes;
        }
    }
    return lrc_repair_subpackets(
        plan, kt, erased_nodes, erased_count, helper_pkts, out_recovered,
        shard_bytes, workspace, workspace_bytes);
}

LynxResult lrc_measure_write_histogram(
    const LrcPlan* plan,
    bool           paired_2b_sectors,
    uint32_t       out_hist[32],
    uint32_t*      out_max_writes) noexcept {
    if (!lrc_plan_valid(plan) || out_hist == nullptr ||
        !span_valid(out_hist, 32u * sizeof(uint32_t))) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (spans_overlap(out_hist, 32u * sizeof(uint32_t), plan, sizeof(*plan)) ||
        overlaps_attached_orbit_table(plan, out_hist, 32u * sizeof(uint32_t))) {
        return LYNX_OVERLAP;
    }
    if (out_max_writes != nullptr) {
        if (!span_valid(out_max_writes, sizeof(*out_max_writes))) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(out_max_writes, sizeof(*out_max_writes), plan, sizeof(*plan)) ||
            overlaps_attached_orbit_table(plan, out_max_writes, sizeof(*out_max_writes)) ||
            spans_overlap(out_max_writes, sizeof(*out_max_writes), out_hist, 32u * sizeof(uint32_t))) {
            return LYNX_OVERLAP;
        }
    }
    uint32_t hist[32]{};
    uint32_t max_w = 0u;

    if (plan->variant == LRC_VAR_ARENA_AS_PACK4_LW ||
        plan->variant == LRC_VAR_ARENA_AS_PACK4_RF) {
        if (paired_2b_sectors) {
            /* Each data packet (col in 0..63) updates every (nd, u) where W[nd][u][col] != 0 */
            for (uint32_t col = 0u; col < 64u; ++col) {
                uint32_t w = 0u;
                for (uint32_t nd = 0u; nd < 22u; ++nd) {
                    for (uint32_t u = 0u; u < 4u; ++u) {
                        if (plan->as4_W[nd][u][col] != 0u) {
                            ++w;
                        }
                    }
                }
                if (w < 32u) {
                    ++hist[w];
                }
                if (w > max_w) {
                    max_w = w;
                }
            }
        } else {
            /* Split lo/hi byte-plane impulse histogram (128 unit-byte impulses: lo=1 and hi=256) */
            for (uint32_t imp = 0u; imp < 128u; ++imp) {
                const uint32_t col = imp % 64u;
                const uint16_t val = (imp < 64u) ? 1u : 256u;
                uint32_t w = 0u;
                for (uint32_t nd = 0u; nd < 22u; ++nd) {
                    for (uint32_t u = 0u; u < 4u; ++u) {
                        const uint16_t c = plan->as4_W[nd][u][col];
                        if (c == 0u) {
                            continue;
                        }
                        const uint16_t prod = gf16_mul_s(c, val);
                        if ((prod & 0xFFu) != 0u) {
                            ++w;
                        }
                        if ((prod >> 8u) != 0u) {
                            ++w;
                        }
                    }
                }
                if (w < 32u) {
                    ++hist[w];
                }
                if (w > max_w) {
                    max_w = w;
                }
            }
        }
        std::memcpy(out_hist, hist, sizeof(hist));
        if (out_max_writes != nullptr) {
            *out_max_writes = max_w;
        }
        return LYNX_SUCCESS;
    }

    if (plan->variant == LRC_VAR_ARENA_D32_TRANSPOSE ||
        plan->variant == LRC_VAR_ARENA_A32_TRANSPOSE ||
        plan->variant == LRC_VAR_ARENA_D64_TRANSPOSE ||
        plan->variant == LRC_VAR_ARENA_A64_TRANSPOSE) {
        /* Measure exact packet-write count for each unit data packet (d, t) via encode_transpose */
        const uint32_t h           = plan->r;
        const std::size_t pkt_b    = plan->symbol_bytes;
        const std::size_t shard_b  = static_cast<std::size_t>(h) * pkt_b;
        const std::size_t ws_need  = lrc_workspace_bytes(plan, LRC_OP_ENCODE, shard_b);

        /* Stack-sized buffers suffice: max n = 80, max shard_b = 8 * 32 = 256 B => 80 * 256 = 20 KiB;
         * max encode ws for h=8, pkt_b=32 (p_stride=64) = 69 * 64 + 64 = 4,480 B! */
        uint8_t zero_shard[256];
        uint8_t unit_shard[256];
        uint8_t loc_bufs[8][256];
        uint8_t glob_bufs[8][256];
        uint8_t enc_ws[8192];
        if (shard_b > sizeof(zero_shard) || ws_need > sizeof(enc_ws)) {
            return LYNX_INTERNAL_ERROR;
        }
        std::memset(zero_shard, 0, shard_b);

        const uint8_t* d_ptrs[64];
        uint8_t* l_ptrs[8];
        uint8_t* g_ptrs[8];
        for (uint32_t g = 0u; g < h; ++g) {
            l_ptrs[g] = loc_bufs[g];
            g_ptrs[g] = glob_bufs[g];
        }
        const KernelTable* kt_scalar = kernel_table_for_isa(LYNX_ISA_SCALAR);

        for (uint32_t d = 0u; d < plan->k; ++d) {
            for (uint32_t t = 0u; t < h; ++t) {
                for (uint32_t i = 0u; i < plan->k; ++i) {
                    d_ptrs[i] = zero_shard;
                }
                std::memset(unit_shard, 0, shard_b);
                unit_shard[t * pkt_b] = 1u; /* E-element `one` has LSB byte 1 */
                d_ptrs[d] = unit_shard;

                const LynxResult rc = lrc_encode(
                    plan, kt_scalar, d_ptrs, l_ptrs, g_ptrs, shard_b, enc_ws, sizeof(enc_ws));
                if (rc != LYNX_SUCCESS) {
                    return rc;
                }
                uint32_t w = 1u; /* The modified data packet itself */
                for (uint32_t g = 0u; g < h; ++g) {
                    for (uint32_t p = 0u; p < h; ++p) {
                        uint8_t nz = 0u;
                        for (std::size_t b = 0u; b < pkt_b; ++b) {
                            nz = static_cast<uint8_t>(nz | l_ptrs[g][p * pkt_b + b]);
                        }
                        if (nz != 0u) {
                            ++w;
                        }
                        nz = 0u;
                        for (std::size_t b = 0u; b < pkt_b; ++b) {
                            nz = static_cast<uint8_t>(nz | g_ptrs[g][p * pkt_b + b]);
                        }
                        if (nz != 0u) {
                            ++w;
                        }
                    }
                }
                if (w < 32u) {
                    ++hist[w];
                }
                if (w > max_w) {
                    max_w = w;
                }
            }
        }
        std::memcpy(out_hist, hist, sizeof(hist));
        if (out_max_writes != nullptr) {
            *out_max_writes = max_w;
        }
        return LYNX_SUCCESS;
    }

    /* Scalar profiles & 309: count 1 data + 1 local + nonzero global parity columns */
    for (uint32_t d = 0u; d < plan->k; ++d) {
        uint32_t w = 2u; /* data + its local XOR */
        for (uint32_t j = 0u; j < plan->r; ++j) {
            uint32_t c = 0u;
            if (plan->base_field_bits == 8u) {
                c = plan->c8[j][d];
            } else if (plan->base_field_bits == 16u) {
                c = plan->c16[j][d];
            } else {
                c = plan->c32[j][d];
            }
            if (c != 0u) {
                ++w;
            }
        }
        const uint32_t mult = plan->alpha;
        if (w < 32u) {
            hist[w] += mult;
        }
        if (w > max_w) {
            max_w = w;
        }
    }
    std::memcpy(out_hist, hist, sizeof(hist));
    if (out_max_writes != nullptr) {
        *out_max_writes = max_w;
    }
    return LYNX_SUCCESS;
}

} // namespace lrc
} // namespace lynx_internal
