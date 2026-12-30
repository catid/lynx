/*
 * lynx_test_wrappers.cpp — Single-threaded and VTC convenience wrappers over
 * ClayEnginePlan and CyclicEnginePlan used exclusively by CTest suites and
 * bench_adapter_lynx (excluded from production liblynx).
 */

#include "profiles/clay/clay_engine.hpp"
#include "profiles/cyclic/cyclic_engine.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace lynx_clay {

LynxResult repair_single_core_mt(
    const ClayEnginePlan* plan,
    uint32_t              failed_node,
    const uint8_t* const* helper_subpackets,
    const uint8_t* const* whole_shards,
    uint8_t*              out_repaired_shard,
    std::size_t           subpacket_bytes,
    const lynx_exec_t*    exec,
    void*                 workspace,
    std::size_t           workspace_bytes,
    bool                  skip_subpacket_preflight) noexcept;

namespace {

struct AddrSpan {
    std::uintptr_t lo;
    std::uintptr_t hi;
};

inline bool checked_mul_sz(std::size_t a, std::size_t b, std::size_t* out) noexcept {
    if (a != 0u && b > SIZE_MAX / a) {
        return false;
    }
    *out = a * b;
    return true;
}

inline bool make_span(const void* ptr, std::size_t bytes, AddrSpan* out) noexcept {
    if (bytes == 0u) {
        out->lo = 0u;
        out->hi = 0u;
        return true;
    }
    if (!ptr) {
        return false;
    }
    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(ptr);
    if (base > UINTPTR_MAX - bytes) {
        return false;
    }
    out->lo = base;
    out->hi = base + bytes;
    return true;
}

inline bool make_array_span(const void* ptr, std::size_t count, std::size_t elem_bytes, AddrSpan* out) noexcept {
    std::size_t total = 0u;
    if (!checked_mul_sz(count, elem_bytes, &total)) {
        return false;
    }
    return make_span(ptr, total, out);
}

inline bool spans_overlap(AddrSpan a, AddrSpan b) noexcept {
    if (a.lo == a.hi || b.lo == b.hi) {
        return false;
    }
    return (a.lo < b.hi) && (b.lo < a.hi);
}

inline bool engine_plan_is_valid(const ClayEnginePlan* plan) noexcept {
    if (!plan || plan->magic != kClayEngineMagic || !plan->kt || !plan->ckt) {
        return false;
    }
    const ClayGeometry& g = plan->base.geom;
    if (g.alpha == 0u || g.k == 0u || g.r == 0u || g.r > kClayMaxR ||
        g.n_real != g.k + g.r || g.n_mother < g.n_real || g.n_mother > kClayMaxMotherN) {
        return false;
    }
    return true;
}

inline LynxResult validate_subpacket_bytes(
    const ClayGeometry& g,
    std::size_t         subpacket_bytes,
    std::size_t*        out_shard_bytes) noexcept {
    if (subpacket_bytes == 0u) {
        return LYNX_INVALID_SIZE;
    }
    if (g.subpacket_bytes != 0u && subpacket_bytes != static_cast<std::size_t>(g.subpacket_bytes)) {
        return LYNX_INVALID_SIZE;
    }
    if (!checked_mul_sz(subpacket_bytes, static_cast<std::size_t>(g.alpha), out_shard_bytes)) {
        return LYNX_OVERFLOW;
    }
    return LYNX_SUCCESS;
}

struct ClayVtcParityCtx {
    const ClayEnginePlan* plan;
    std::size_t           subpacket_bytes;
    void*                 verify_ws;
    std::size_t           verify_ws_bytes;
};

LynxResult clay_vtc_parity_verify_cb(
    const void*      ctx,
    std::size_t      ctx_bytes,
    const lynx_ro_t* staged_shards,
    std::size_t      k,
    std::size_t      n,
    std::size_t      shard_bytes) noexcept {
    if (!ctx || ctx_bytes != sizeof(ClayVtcParityCtx) || !staged_shards) {
        return LYNX_INVALID_ARGUMENT;
    }
    const ClayVtcParityCtx* vctx = static_cast<const ClayVtcParityCtx*>(ctx);
    if (!engine_plan_is_valid(vctx->plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    const ClayGeometry& g = vctx->plan->base.geom;
    if (k != static_cast<std::size_t>(g.k) ||
        n != static_cast<std::size_t>(g.n_real) ||
        shard_bytes != vctx->subpacket_bytes * static_cast<std::size_t>(g.alpha)) {
        return LYNX_INVALID_SIZE;
    }
    const uint8_t* ptrs[kClayMaxMotherN];
    for (std::size_t i = 0u; i < n; ++i) {
        if (!staged_shards[i].data || staged_shards[i].bytes != shard_bytes) {
            return LYNX_INVALID_ARGUMENT;
        }
        ptrs[i] = static_cast<const uint8_t*>(staged_shards[i].data);
    }
    return clay_engine_verify_stripe(
        vctx->plan, ptrs, vctx->subpacket_bytes, nullptr, vctx->verify_ws, vctx->verify_ws_bytes);
}

} // namespace

std::size_t clay_engine_decode_vtc_workspace_bytes(
    const ClayEnginePlan* plan,
    std::size_t           subpacket_bytes,
    uint32_t              num_erased) noexcept {
    if (!engine_plan_is_valid(plan)) {
        return 0u;
    }
    const ClayGeometry& g = plan->base.geom;
    if (num_erased > g.r) {
        return 0u;
    }
    std::size_t shard_bytes = 0u;
    if (validate_subpacket_bytes(g, subpacket_bytes, &shard_bytes) != LYNX_SUCCESS) {
        return 0u;
    }
    std::size_t staged_bytes = 0u;
    if (!checked_mul_sz(static_cast<std::size_t>(num_erased), shard_bytes, &staged_bytes)) {
        return 0u;
    }
    return clay_engine_workspace_bytes(plan, CLAY_ENGINE_OP_DECODE_VTC, staged_bytes);
}

LynxResult clay_engine_repair_single(
    const ClayEnginePlan* plan,
    uint32_t              failed_node,
    const uint8_t* const* helper_subpackets,
    uint8_t*              out_repaired_shard,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    return repair_single_core_mt(
        plan, failed_node, helper_subpackets, nullptr,
        out_repaired_shard, subpacket_bytes, nullptr, workspace, workspace_bytes, false);
}

LynxResult clay_engine_repair_single_mt(
    const ClayEnginePlan* plan,
    uint32_t              failed_node,
    const uint8_t* const* helper_subpackets,
    uint8_t*              out_repaired_shard,
    std::size_t           subpacket_bytes,
    const lynx_exec_t*    exec,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    return repair_single_core_mt(
        plan, failed_node, helper_subpackets, nullptr,
        out_repaired_shard, subpacket_bytes, exec, workspace, workspace_bytes, false);
}

LynxResult clay_engine_repair_from_coalesced(
    const ClayEnginePlan*                     plan,
    const uint32_t*                           erased_nodes,
    uint32_t                                  num_erased,
    const lynx_internal::io::CoalesceOutputs* io_plan,
    const lynx_ro_t*                          source_buffers,
    std::size_t                               source_buffer_count,
    uint8_t* const*                           out_recovered,
    std::size_t                               subpacket_bytes,
    const lynx_integrity_t*                   helper_auth,
    const lynx_integrity_t*                   target_auth,
    void*                                     workspace,
    std::size_t                               workspace_bytes) noexcept {
    return clay_engine_repair_from_coalesced_mt(
        plan, erased_nodes, num_erased, io_plan, source_buffers, source_buffer_count,
        out_recovered, subpacket_bytes, helper_auth, target_auth, nullptr,
        workspace, workspace_bytes);
}

LynxResult clay_engine_decode_vtc(
    const ClayEnginePlan*   plan,
    LynxEcMode              ec_mode,
    const lynx_integrity_t* auth,
    const uint32_t*         erased_nodes,
    uint32_t                num_erased,
    const lynx_rw_t*        caller_shards,
    std::size_t             subpacket_bytes,
    void*                   workspace,
    std::size_t             workspace_bytes) noexcept {
    if (!engine_plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    const LynxResult auth_rc = lynx_internal::integrity::validate_ec_auth_preread(ec_mode, auth);
    if (auth_rc != LYNX_SUCCESS) {
        return auth_rc;
    }
    if (ec_mode != LYNX_EC_BOUNDED_DISTANCE) {
        return LYNX_UNSUPPORTED;
    }
    if (!caller_shards || !workspace) {
        return LYNX_INVALID_ARGUMENT;
    }
    const ClayGeometry& g = plan->base.geom;
    if (num_erased > g.r) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (num_erased > 0u && !erased_nodes) {
        return LYNX_INVALID_ARGUMENT;
    }

    std::size_t shard_bytes = 0u;
    const LynxResult sz_rc = validate_subpacket_bytes(g, subpacket_bytes, &shard_bytes);
    if (sz_rc != LYNX_SUCCESS) {
        return sz_rc;
    }

    const std::size_t need_ws = clay_engine_decode_vtc_workspace_bytes(plan, subpacket_bytes, num_erased);
    if (need_ws == 0u) {
        return LYNX_OVERFLOW;
    }
    if (workspace_bytes < need_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    AddrSpan er_span{0u, 0u};
    if (num_erased > 0u) {
        if (!make_array_span(erased_nodes, static_cast<std::size_t>(num_erased), sizeof(uint32_t), &er_span)) {
            return LYNX_OVERFLOW;
        }
    }

    uint8_t is_erased[kClayMaxMotherN];
    std::memset(is_erased, 0, sizeof(is_erased));
    lynx_mask_t commit_mask{};
    for (uint32_t i = 0u; i < num_erased; ++i) {
        const uint32_t e = erased_nodes[i];
        if (e >= g.n_real) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (is_erased[e] != 0u) {
            return LYNX_DUPLICATE;
        }
        is_erased[e] = 1u;
        commit_mask.words[e >> 6u] |= (UINT64_C(1) << (e & 63u));
    }

    AddrSpan ws_span{};
    AddrSpan plan_span{};
    AddrSpan cl_arr_span{};
    AddrSpan auth_span{0u, 0u};
    if (!make_span(workspace, workspace_bytes, &ws_span) ||
        !make_span(plan, sizeof(ClayEnginePlan), &plan_span) ||
        !make_array_span(caller_shards, static_cast<std::size_t>(g.n_real), sizeof(lynx_rw_t), &cl_arr_span)) {
        return LYNX_OVERFLOW;
    }
    if (auth != nullptr) {
        if (!make_span(auth, sizeof(lynx_integrity_t), &auth_span)) {
            return LYNX_OVERFLOW;
        }
    }
    if (spans_overlap(ws_span, plan_span) ||
        spans_overlap(ws_span, cl_arr_span) ||
        spans_overlap(ws_span, er_span) ||
        spans_overlap(ws_span, auth_span)) {
        return LYNX_OVERLAP;
    }

    AddrSpan shard_spans[kClayMaxMotherN];
    for (uint32_t i = 0u; i < g.n_real; ++i) {
        if (!caller_shards[i].data) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (caller_shards[i].bytes != shard_bytes) {
            return LYNX_INVALID_SIZE;
        }
        if (!make_span(caller_shards[i].data, shard_bytes, &shard_spans[i])) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(shard_spans[i], ws_span) ||
            spans_overlap(shard_spans[i], plan_span) ||
            spans_overlap(shard_spans[i], cl_arr_span) ||
            spans_overlap(shard_spans[i], er_span) ||
            spans_overlap(shard_spans[i], auth_span)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t j = 0u; j < i; ++j) {
            if (spans_overlap(shard_spans[i], shard_spans[j])) {
                return LYNX_OVERLAP;
            }
        }
    }

    const std::uintptr_t raw_addr = reinterpret_cast<std::uintptr_t>(workspace);
    const std::uintptr_t aligned_addr = (raw_addr + 63u) & ~static_cast<std::uintptr_t>(63u);
    const std::size_t pad = static_cast<std::size_t>(aligned_addr - raw_addr);
    if (pad > workspace_bytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    uint8_t* base = reinterpret_cast<uint8_t*>(aligned_addr);
    const std::size_t cap = workspace_bytes - pad;
    std::size_t off = 0u;

    uint8_t* staged_erased[kClayMaxR]{};
    if (num_erased > 0u) {
        std::size_t total_staged = 0u;
        if (!checked_mul_sz(static_cast<std::size_t>(num_erased), shard_bytes, &total_staged)) {
            return LYNX_OVERFLOW;
        }
        const std::size_t aligned_staged = (total_staged + 63u) & ~static_cast<std::size_t>(63u);
        if (aligned_staged < total_staged || aligned_staged > cap) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
        for (uint32_t i = 0u; i < num_erased; ++i) {
            staged_erased[i] = base + static_cast<std::size_t>(i) * shard_bytes;
        }
        off = aligned_staged;
    }

    if (off >= cap) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    void*       sub_ws       = base + off;
    std::size_t sub_ws_bytes = cap - off;

    if (num_erased > 0u) {
        const uint8_t* in_ptrs[kClayMaxMotherN];
        for (uint32_t i = 0u; i < g.n_real; ++i) {
            in_ptrs[i] = (is_erased[i] != 0u)
                             ? nullptr
                             : static_cast<const uint8_t*>(caller_shards[i].data);
        }
        LynxResult dec_rc = LYNX_SUCCESS;
        if (num_erased == 1u && g.r == 4u &&
            sub_ws_bytes >= clay_engine_workspace_bytes(plan, CLAY_ENGINE_OP_REPAIR_SINGLE, 0u)) {
            dec_rc = clay_engine_repair_single_shards(
                plan, erased_nodes[0], in_ptrs, staged_erased[0],
                subpacket_bytes, sub_ws, sub_ws_bytes);
        } else {
            dec_rc = clay_engine_decode(
                plan, erased_nodes, num_erased, in_ptrs, staged_erased,
                subpacket_bytes, sub_ws, sub_ws_bytes);
        }
        if (dec_rc != LYNX_SUCCESS) {
            return dec_rc;
        }
    }

    lynx_ro_t staged_ro[kClayMaxMotherN];
    for (uint32_t i = 0u; i < g.n_real; ++i) {
        staged_ro[i].data  = caller_shards[i].data;
        staged_ro[i].bytes = shard_bytes;
    }
    for (uint32_t i = 0u; i < num_erased; ++i) {
        staged_ro[erased_nodes[i]].data  = staged_erased[i];
        staged_ro[erased_nodes[i]].bytes = shard_bytes;
    }

    const ClayVtcParityCtx vctx = {
        plan,
        subpacket_bytes,
        sub_ws,
        sub_ws_bytes
    };
    const lynx_ro_t parity_ctx = { &vctx, sizeof(vctx) };
    const bool syndrome_is_zero = (num_erased == 0u);

    return lynx_internal::integrity::verify_and_commit_stripe(
        ec_mode,
        plan->wire_hash,
        auth,
        syndrome_is_zero,
        g.k,
        g.n_real,
        shard_bytes,
        staged_ro,
        commit_mask,
        caller_shards,
        &clay_vtc_parity_verify_cb,
        parity_ctx,
        nullptr,
        plan->isa);
}

} // namespace lynx_clay

namespace lynx {
namespace cyclic {

LynxResult cyclic_engine_encode(const CyclicEnginePlan& plan,
                                const uint8_t* const*   data_shards,
                                uint8_t* const*         parity_shards,
                                size_t                  shard_bytes,
                                void*                   workspace,
                                size_t                  workspace_bytes) noexcept {
    return cyclic_engine_encode_mt(
        plan, data_shards, parity_shards, shard_bytes, nullptr, workspace, workspace_bytes);
}

LynxResult cyclic_engine_verify_stripe(const CyclicEnginePlan& plan,
                                       const uint8_t* const*   shards,
                                       size_t                  shard_bytes,
                                       const lynx_integrity_t* auth,
                                       void*                   workspace,
                                       size_t                  workspace_bytes) noexcept {
    return cyclic_engine_verify_stripe_mt(
        plan, shards, shard_bytes, auth, nullptr, workspace, workspace_bytes);
}

LynxResult cyclic_engine_repair(const CyclicEnginePlan& plan,
                                const uint32_t*         targets,
                                uint32_t                target_count,
                                const uint8_t* const*   shards,
                                uint8_t* const*         target_outs,
                                size_t                  shard_bytes,
                                bool                    verify_witness,
                                const lynx_integrity_t* auth,
                                void*                   workspace,
                                size_t                  workspace_bytes,
                                uint64_t*               out_logical_bytes_read) noexcept {
    return cyclic_engine_repair_mt(
        plan, targets, target_count, shards, target_outs, shard_bytes,
        verify_witness, auth, nullptr, workspace, workspace_bytes, out_logical_bytes_read);
}

LynxResult cyclic_engine_repair_from_sources(
    const CyclicEnginePlan&                   plan,
    const uint32_t*                           targets,
    uint32_t                                  target_count,
    const lynx_internal::io::CoalesceOutputs* io_plan,
    const lynx_ro_t*                          source_buffers,
    size_t                                    source_count,
    uint8_t* const*                           target_outs,
    size_t                                    shard_bytes,
    bool                                      verify_witness,
    const lynx_integrity_t*                   auth,
    void*                                     workspace,
    size_t                                    workspace_bytes) noexcept {
    return cyclic_engine_repair_from_sources_mt(
        plan, targets, target_count, io_plan, source_buffers, source_count,
        target_outs, shard_bytes, verify_witness, auth, nullptr, workspace, workspace_bytes);
}

LynxResult cyclic_engine_decode(const CyclicEnginePlan& plan,
                                uint8_t* const*         shards,
                                const uint32_t*         erasure_pos,
                                uint32_t                erasure_count,
                                size_t                  shard_bytes,
                                LynxEcMode              ec_mode,
                                bool                    allow_silent_errors,
                                const lynx_integrity_t* auth,
                                void*                   workspace,
                                size_t                  workspace_bytes,
                                uint32_t*               out_err_pos,
                                uint32_t*               out_err_count) noexcept {
    return cyclic_engine_decode_mt(
        plan, shards, erasure_pos, erasure_count, shard_bytes,
        ec_mode, allow_silent_errors, auth, nullptr, workspace, workspace_bytes,
        out_err_pos, out_err_count);
}

} // namespace cyclic
} // namespace lynx
