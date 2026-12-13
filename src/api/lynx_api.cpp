/*
 * lynx_api.cpp — Phase-0 (A0) Public C11 ABI Entry Points.
 * Strictly baseline ISA (-fno-exceptions -fno-rtti -fno-lto, 0 SIMD),
 * zero hidden malloc, zero baseline COMDATs, uniform ABI validation.
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "core/lynx_internal.hpp"

#include <cstdint>

namespace {

bool addr_range_valid(const void* ptr, std::size_t bytes) noexcept {
    if (bytes == 0u) {
        return true;
    }
    if (ptr == nullptr) {
        return false;
    }
    const auto base = reinterpret_cast<std::uintptr_t>(ptr);
    return bytes <= (UINTPTR_MAX - base);
}

LynxResult check_buf_span(const void* ptr, std::size_t bytes) noexcept {
    if (bytes == 0u) {
        return LYNX_SUCCESS;
    }
    if (ptr == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(ptr, bytes)) {
        return LYNX_OVERFLOW;
    }
    return LYNX_SUCCESS;
}

/* Non-template array-span check (prevents -O0 weak COMDAT instantiation). */
LynxResult check_elem_span(
    const void* ptr,
    std::size_t count,
    std::size_t elem_size,
    bool        strict_pairing) noexcept {
    if (count == 0u) {
        return (strict_pairing && ptr != nullptr) ? LYNX_INVALID_ARGUMENT : LYNX_SUCCESS;
    }
    if (ptr == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (elem_size == 0u || count > (SIZE_MAX / elem_size)) {
        return LYNX_OVERFLOW;
    }
    return check_buf_span(ptr, count * elem_size);
}

/* Nonempty caller-owned arenas MUST satisfy 64-byte alignment (LYNX_ALIGNMENT). */
LynxResult check_arena_span(const void* ptr, std::size_t bytes) noexcept {
    const LynxResult rc = check_buf_span(ptr, bytes);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    if (bytes > 0u && (reinterpret_cast<std::uintptr_t>(ptr) % LYNX_ALIGNMENT) != 0u) {
        return LYNX_BAD_ALIGNMENT;
    }
    return LYNX_SUCCESS;
}

bool ranges_overlap(const void* a, std::size_t na, const void* b, std::size_t nb) noexcept {
    if (na == 0u || nb == 0u || a == nullptr || b == nullptr) {
        return false;
    }
    const auto a0 = reinterpret_cast<std::uintptr_t>(a);
    const auto a1 = a0 + na;
    const auto b0 = reinterpret_cast<std::uintptr_t>(b);
    const auto b1 = b0 + nb;
    return (a0 < b1) && (b0 < a1);
}

LynxResult validate_ec_mode(const lynx_ec_t* ec) noexcept {
    if (ec == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (ec->struct_size != sizeof(lynx_ec_t)) {
        return LYNX_ABI_MISMATCH;
    }
    if (ec->mode != LYNX_EC_BOUNDED_DISTANCE &&
        ec->mode != LYNX_EC_AUTH_MK &&
        ec->mode != LYNX_EC_AUTH_PMDS) {
        return LYNX_INVALID_ARGUMENT;
    }
    return LYNX_SUCCESS;
}

LynxResult validate_integrity(const lynx_integrity_t* auth) noexcept {
    if (auth == nullptr) {
        return LYNX_SUCCESS;
    }
    if (auth->struct_size != sizeof(lynx_integrity_t)) {
        return LYNX_ABI_MISMATCH;
    }
    if (auth->scheme == LYNX_STRIPE_SHA256) {
        if (auth->leaves != nullptr || auth->leaf_count != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
        return LYNX_SUCCESS;
    }
    if (auth->scheme == LYNX_LEAF_SHA256) {
        return check_elem_span(auth->leaves, auth->leaf_count, sizeof(lynx_leaf_t), true);
    }
    return LYNX_INVALID_ARGUMENT;
}

LynxResult validate_exec(const lynx_exec_t* exec) noexcept {
    if (exec == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (exec->struct_size != sizeof(lynx_exec_t)) {
        return LYNX_ABI_MISMATCH;
    }
    if (exec->workers == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (exec->parallel_for == nullptr && exec->workers != 1u) {
        return LYNX_INVALID_ARGUMENT;
    }
    const LynxResult ws_rc = check_arena_span(exec->workspace.data, exec->workspace.bytes);
    if (ws_rc != LYNX_SUCCESS) {
        return ws_rc;
    }
    const LynxResult auth_rc = validate_integrity(exec->auth);
    if (auth_rc != LYNX_SUCCESS) {
        return auth_rc;
    }
    if (exec->diag != nullptr && exec->diag->struct_size != sizeof(lynx_diag_t)) {
        return LYNX_ABI_MISMATCH;
    }
    return LYNX_SUCCESS;
}

LynxResult validate_in(const lynx_in_t* in) noexcept {
    if (in == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (in->struct_size != sizeof(lynx_in_t)) {
        return LYNX_ABI_MISMATCH;
    }
    LynxResult rc = check_elem_span(in->buffers, in->count, sizeof(lynx_ro_t), false);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    rc = check_elem_span(in->pieces, in->piece_count, sizeof(lynx_piece_t), true);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    if (in->space == LYNX_EXACT_SLOTS) {
        if (in->binding != nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
    } else if (in->space == LYNX_SOURCE_SLOTS) {
        if (in->binding == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
    } else {
        return LYNX_INVALID_ARGUMENT;
    }
    for (std::size_t i = 0u; i < in->count; ++i) {
        rc = check_buf_span(in->buffers[i].data, in->buffers[i].bytes);
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
    }
    return LYNX_SUCCESS;
}

LynxResult validate_out(const lynx_out_t* out) noexcept {
    if (out == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (out->struct_size != sizeof(lynx_out_t)) {
        return LYNX_ABI_MISMATCH;
    }
    LynxResult rc = check_elem_span(out->buffers, out->count, sizeof(lynx_rw_t), false);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    rc = check_elem_span(out->pieces, out->piece_count, sizeof(lynx_piece_t), true);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    for (std::size_t i = 0u; i < out->count; ++i) {
        rc = check_buf_span(out->buffers[i].data, out->buffers[i].bytes);
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
    }
    return LYNX_SUCCESS;
}

LynxResult validate_limits(const lynx_io_limits_t* limits) noexcept {
    if (limits == nullptr) {
        return LYNX_SUCCESS;
    }
    if (limits->struct_size != sizeof(lynx_io_limits_t)) {
        return LYNX_ABI_MISMATCH;
    }
    LynxResult rc = check_elem_span(limits->regions, limits->region_count, sizeof(lynx_region_t), true);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    rc = check_elem_span(limits->resident, limits->resident_count, sizeof(lynx_range_t), true);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    return check_elem_span(limits->costs, limits->cost_count, sizeof(lynx_cost_t), true);
}

LynxResult validate_build(const lynx_build_t* build) noexcept {
    if (build == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (build->struct_size != sizeof(lynx_build_t)) {
        return LYNX_ABI_MISMATCH;
    }
    if (build->mode > LYNX_BUILD) {
        return LYNX_INVALID_ARGUMENT;
    }
    const LynxResult st_rc = check_arena_span(build->storage.data, build->storage.bytes);
    if (st_rc != LYNX_SUCCESS) {
        return st_rc;
    }
    return check_arena_span(build->scratch.data, build->scratch.bytes);
}

LynxResult check_ec_auth_preread(const lynx_ec_t* ec, const lynx_exec_t* exec) noexcept {
    if (ec == nullptr || exec == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (ec->struct_size != sizeof(lynx_ec_t) || exec->struct_size != sizeof(lynx_exec_t)) {
        return LYNX_ABI_MISMATCH;
    }
    const LynxResult mode_rc = validate_ec_mode(ec);
    if (mode_rc != LYNX_SUCCESS) {
        return mode_rc;
    }
    if (ec->mode == LYNX_EC_AUTH_PMDS || ec->mode == LYNX_EC_AUTH_MK) {
        if (exec->auth == nullptr) {
            return LYNX_AUTH_REQUIRED;
        }
        if (exec->auth->struct_size != sizeof(lynx_integrity_t)) {
            return LYNX_ABI_MISMATCH;
        }
        if (exec->auth->scheme != LYNX_STRIPE_SHA256) {
            return LYNX_AUTH_REQUIRED;
        }
        if (exec->auth->leaves != nullptr || exec->auth->leaf_count != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
    }
    return LYNX_SUCCESS;
}

} // namespace

extern "C" {

/* ========================================================================== */
/* Version & Status Introspection                                             */
/* ========================================================================== */

LYNX_API uint32_t LYNX_CALL lynx_abi_version(void) {
    return LYNX_ABI_VERSION;
}

LYNX_API const char* LYNX_CALL lynx_result_string(LynxResult result) {
    switch (result) {
        case LYNX_SUCCESS:                   return "LYNX_SUCCESS";
        case LYNX_INVALID_ARGUMENT:          return "LYNX_INVALID_ARGUMENT";
        case LYNX_INVALID_SIZE:              return "LYNX_INVALID_SIZE";
        case LYNX_BAD_ALIGNMENT:             return "LYNX_BAD_ALIGNMENT";
        case LYNX_INVALID_GEOMETRY:          return "LYNX_INVALID_GEOMETRY";
        case LYNX_UNSUPPORTED:               return "LYNX_UNSUPPORTED";
        case LYNX_PLATFORM_UNSUPPORTED:      return "LYNX_PLATFORM_UNSUPPORTED";
        case LYNX_NOT_INITIALIZED:           return "LYNX_NOT_INITIALIZED";
        case LYNX_WORKSPACE_TOO_SMALL:       return "LYNX_WORKSPACE_TOO_SMALL";
        case LYNX_STORAGE_TOO_SMALL:         return "LYNX_STORAGE_TOO_SMALL";
        case LYNX_NEED_MORE_DATA:            return "LYNX_NEED_MORE_DATA";
        case LYNX_DATA_CORRUPTED:            return "LYNX_DATA_CORRUPTED";
        case LYNX_UNCORRECTABLE:             return "LYNX_UNCORRECTABLE";
        case LYNX_OVERLAP:                   return "LYNX_OVERLAP";
        case LYNX_OVERFLOW:                  return "LYNX_OVERFLOW";
        case LYNX_BAD_SLICE:                 return "LYNX_BAD_SLICE";
        case LYNX_IO_BUDGET_EXCEEDED:        return "LYNX_IO_BUDGET_EXCEEDED";
        case LYNX_WIRE_MISMATCH:             return "LYNX_WIRE_MISMATCH";
        case LYNX_INTEGRITY_FAILURE:         return "LYNX_INTEGRITY_FAILURE";
        case LYNX_OUT_OF_MEMORY:             return "LYNX_OUT_OF_MEMORY";
        case LYNX_INTERNAL_ERROR:            return "LYNX_INTERNAL_ERROR";
        case LYNX_ABI_MISMATCH:              return "LYNX_ABI_MISMATCH";
        case LYNX_AUTH_REQUIRED:             return "LYNX_AUTH_REQUIRED";
        case LYNX_BYZANTINE_HELPER_DETECTED: return "LYNX_BYZANTINE_HELPER_DETECTED";
        case LYNX_STALE:                     return "LYNX_STALE";
        case LYNX_DUPLICATE:                 return "LYNX_DUPLICATE";
        case LYNX_BAD_STATE:                 return "LYNX_BAD_STATE";
        case LYNX_BAD_RECIPE:                return "LYNX_BAD_RECIPE";
        case LYNX_AMBIGUOUS:                 return "LYNX_AMBIGUOUS";
        case LYNX_SEARCH_LIMIT:              return "LYNX_SEARCH_LIMIT";
        default:                             return "LYNX_UNKNOWN_ERROR";
    }
}

/* ========================================================================== */
/* Real Dispatched Primitive: lynx_xor_diff                                   */
/* ========================================================================== */

LYNX_API LynxResult LYNX_CALL lynx_xor_diff(
    const void* old_data,
    const void* new_data,
    void*       diff,
    size_t      bytes) {
    if (bytes == 0u) {
        return LYNX_SUCCESS;
    }
    if (old_data == nullptr || new_data == nullptr || diff == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(old_data, bytes) ||
        !addr_range_valid(new_data, bytes) ||
        !addr_range_valid(diff, bytes)) {
        return LYNX_OVERFLOW;
    }
    if (diff != old_data && ranges_overlap(diff, bytes, old_data, bytes)) {
        return LYNX_OVERLAP;
    }
    if (ranges_overlap(diff, bytes, new_data, bytes)) {
        return LYNX_OVERLAP;
    }
    lynx_internal::xor_diff_dispatch(
        static_cast<const uint8_t*>(old_data),
        static_cast<const uint8_t*>(new_data),
        static_cast<uint8_t*>(diff),
        bytes);
    return LYNX_SUCCESS;
}

/* ========================================================================== */
/* In-Place Destroyers (NULL-safe, never free caller arenas)                  */
/* ========================================================================== */

LYNX_API void LYNX_CALL lynx_plan_destroy(LynxPlan* plan) {
    (void)plan;
}

LYNX_API void LYNX_CALL lynx_io_plan_destroy(lynx_io_plan_t* schedule) {
    (void)schedule;
}

LYNX_API void LYNX_CALL lynx_repair_destroy(lynx_accum_t* accum) {
    (void)accum;
}

/* ========================================================================== */
/* Phase-0 Staged Entry Points (Validated + LYNX_UNSUPPORTED until A1..D2)    */
/* Handle-dependent checks (slot bounds, schedule capacities, exact piece     */
/* coverage) are deferred until concrete plan/schedule engines land in A1..D2 */
/* ========================================================================== */

LYNX_API LynxResult LYNX_CALL lynx_plan_create(
    const lynx_config_t*          cfg,
    const lynx_wire_descriptor_t* wire,
    LynxCpuIsa                    isa,
    void*                         plan_storage,
    size_t                        plan_storage_bytes,
    LynxPlan**                    out_plan) {
    if (((cfg == nullptr) == (wire == nullptr)) || out_plan == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    lynx_info_t info{};
    info.struct_size = static_cast<uint32_t>(sizeof(info));
    const LynxResult rc = lynx_internal::describe_config_or_wire(cfg, wire, isa, &info);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    if (plan_storage == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const LynxResult arena_rc = check_arena_span(plan_storage, plan_storage_bytes);
    if (arena_rc != LYNX_SUCCESS) {
        return arena_rc;
    }
    if ((reinterpret_cast<std::uintptr_t>(plan_storage) % LYNX_ALIGNMENT) != 0u) {
        return LYNX_BAD_ALIGNMENT;
    }
    if (plan_storage_bytes < info.plan_bytes) {
        return LYNX_STORAGE_TOO_SMALL;
    }
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_plan_info(
    const LynxPlan* plan,
    lynx_info_t*    out_info) {
    if (plan == nullptr || out_info == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (out_info->struct_size != sizeof(lynx_info_t)) {
        return LYNX_ABI_MISMATCH;
    }
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_node_info(
    const LynxPlan*   plan,
    uint32_t          node_index,
    lynx_node_info_t* out_info) {
    (void)node_index;
    if (plan == nullptr || out_info == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (out_info->struct_size != sizeof(lynx_node_info_t)) {
        return LYNX_ABI_MISMATCH;
    }
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_plane_slot(
    const LynxPlan* plan,
    uint32_t        node_index,
    uint32_t        logical_plane,
    uint32_t*       out_physical_slot) {
    (void)node_index;
    (void)logical_plane;
    if (plan == nullptr || out_physical_slot == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_io_plan_info(
    const lynx_io_plan_t* schedule,
    lynx_io_info_t*       out_info) {
    if (schedule == nullptr || out_info == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (out_info->struct_size != sizeof(lynx_io_info_t)) {
        return LYNX_ABI_MISMATCH;
    }
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_requirements(
    const LynxPlan*       plan,
    LynxOperation         op,
    const lynx_io_plan_t* schedule,
    const lynx_ec_t*      ec,
    uint32_t              workers,
    size_t                descriptors,
    lynx_need_t*          out_need) {
    (void)schedule;
    (void)descriptors;
    if (plan == nullptr || out_need == nullptr || workers == 0u ||
        op < LYNX_OP_ENCODE || op > LYNX_OP_PRIVATE) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (out_need->struct_size != sizeof(lynx_need_t)) {
        return LYNX_ABI_MISMATCH;
    }
    if (ec != nullptr) {
        const LynxResult ec_rc = validate_ec_mode(ec);
        if (ec_rc != LYNX_SUCCESS) {
            return ec_rc;
        }
    }
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_encode(
    const LynxPlan*    plan,
    const lynx_in_t*   in,
    const lynx_out_t*  out,
    const lynx_exec_t* exec) {
    if (plan == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_out(out);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_plan_repair(
    const LynxPlan*              plan,
    const lynx_repair_request_t* request,
    const lynx_io_limits_t*      limits,
    lynx_build_t*                build) {
    if (plan == nullptr || request == nullptr) return LYNX_INVALID_ARGUMENT;
    if (request->struct_size != sizeof(lynx_repair_request_t)) return LYNX_ABI_MISMATCH;
    constexpr uint32_t kRepairFlagMask =
        static_cast<uint32_t>(LYNX_WITNESS | LYNX_WHOLE_HELPERS | LYNX_EQUAL_PACKED);
    if (request->method == 3u || request->method == 5u || request->method > LYNX_MULTI ||
        request->objective < LYNX_MIN_COST || request->objective > LYNX_MIN_BYTES ||
        request->trust < LYNX_TRUST_INPUTS || request->trust > LYNX_REQUIRE_LEAVES ||
        request->route > LYNX_RACK_TREE ||
        (request->flags & ~kRepairFlagMask) != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    /* wanted MUST be a nonempty subset of unavailable (lynx.h). */
    uint64_t wanted_any = 0u;
    for (std::size_t i = 0u; i < 4u; ++i) {
        wanted_any |= request->wanted.words[i];
        if ((request->wanted.words[i] & ~request->unavailable.words[i]) != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
    }
    if (wanted_any == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    LynxResult rc = check_elem_span(request->targets, request->target_count, sizeof(lynx_range_t), true);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_limits(limits);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_build(build);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_repair_from_slices(
    const LynxPlan*       plan,
    const lynx_io_plan_t* schedule,
    const lynx_in_t*      in,
    const lynx_out_t*     out,
    const lynx_exec_t*    exec) {
    if (plan == nullptr || schedule == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_out(out);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_plan_update(
    const LynxPlan*              plan,
    const lynx_update_request_t* request,
    const lynx_io_limits_t*      limits,
    lynx_build_t*                build) {
    if (plan == nullptr || request == nullptr) return LYNX_INVALID_ARGUMENT;
    if (request->struct_size != sizeof(lynx_update_request_t)) return LYNX_ABI_MISMATCH;
    if (request->input < LYNX_OLD_NEW || request->input > LYNX_RECOMPUTE ||
        request->result < LYNX_EMIT || request->result > LYNX_REPLACE) {
        return LYNX_INVALID_ARGUMENT;
    }
    /* LYNX_RECOMPUTE is valid with LYNX_REPLACE only (lynx.h). */
    if (request->input == LYNX_RECOMPUTE && request->result != LYNX_REPLACE) {
        return LYNX_INVALID_ARGUMENT;
    }
    LynxResult rc = check_elem_span(request->changes, request->change_count, sizeof(lynx_range_t), true);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_limits(limits);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_build(build);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_update_delta(
    const LynxPlan*       plan,
    const lynx_io_plan_t* schedule,
    const lynx_in_t*      in,
    const lynx_out_t*     out,
    const lynx_exec_t*    exec) {
    if (plan == nullptr || schedule == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_out(out);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_plan_scrub(
    const LynxPlan*             plan,
    const lynx_scrub_request_t* request,
    const lynx_io_limits_t*     limits,
    lynx_build_t*               build) {
    if (plan == nullptr || request == nullptr) return LYNX_INVALID_ARGUMENT;
    if (request->struct_size != sizeof(lynx_scrub_request_t)) return LYNX_ABI_MISMATCH;
    if (request->mode < LYNX_SCRUB_TARGET || request->mode > LYNX_SCRUB_FULL) {
        return LYNX_INVALID_ARGUMENT;
    }
    LynxResult rc = validate_limits(limits);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_build(build);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_scrub(
    const LynxPlan*       plan,
    const lynx_io_plan_t* schedule,
    const lynx_in_t*      in,
    lynx_scrub_result_t*  out_result,
    const lynx_exec_t*    exec) {
    if (plan == nullptr || schedule == nullptr || out_result == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (out_result->struct_size != sizeof(lynx_scrub_result_t)) {
        return LYNX_ABI_MISMATCH;
    }
    LynxResult rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_verify(
    const LynxPlan*    plan,
    const lynx_in_t*   in,
    const lynx_exec_t* exec) {
    if (plan == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_locate(
    const LynxPlan*      plan,
    const lynx_ec_t*     ec,
    const lynx_in_t*     in,
    lynx_error_report_t* out_report,
    const lynx_exec_t*   exec) {
    /* Enforce mandatory pre-read LYNX_AUTH_REQUIRED before reading payload bytes! */
    LynxResult rc = check_ec_auth_preread(ec, exec);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    if (plan == nullptr || out_report == nullptr) return LYNX_INVALID_ARGUMENT;
    if (out_report->struct_size != sizeof(lynx_error_report_t)) return LYNX_ABI_MISMATCH;
    rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_correct(
    const LynxPlan*      plan,
    const lynx_ec_t*     ec,
    const lynx_out_t*    nodes,
    lynx_error_report_t* out_report,
    const lynx_exec_t*   exec) {
    /* Enforce mandatory pre-read LYNX_AUTH_REQUIRED before reading payload bytes! */
    LynxResult rc = check_ec_auth_preread(ec, exec);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    if (plan == nullptr || out_report == nullptr) return LYNX_INVALID_ARGUMENT;
    if (out_report->struct_size != sizeof(lynx_error_report_t)) return LYNX_ABI_MISMATCH;
    rc = validate_out(nodes);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_plan_encode_range(
    const LynxPlan*         plan,
    const lynx_tile_t*      tile,
    const lynx_io_limits_t* limits,
    lynx_build_t*           build) {
    if (plan == nullptr || tile == nullptr) return LYNX_INVALID_ARGUMENT;
    if (tile->struct_size != sizeof(lynx_tile_t)) return LYNX_ABI_MISMATCH;
    LynxResult rc = check_elem_span(tile->targets, tile->target_count, sizeof(lynx_range_t), true);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_limits(limits);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_build(build);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_rebind_io(
    const LynxPlan*         plan,
    const lynx_io_plan_t*   schedule,
    const lynx_io_limits_t* limits,
    lynx_build_t*           build) {
    if (plan == nullptr || schedule == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_limits(limits);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_build(build);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_encode_range(
    const LynxPlan*       plan,
    const lynx_io_plan_t* schedule,
    const lynx_in_t*      in,
    const lynx_out_t*     out,
    const lynx_exec_t*    exec) {
    if (plan == nullptr || schedule == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_out(out);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_degraded_read_range(
    const LynxPlan*       plan,
    const lynx_io_plan_t* schedule,
    const lynx_in_t*      in,
    const lynx_out_t*     out,
    const lynx_exec_t*    exec) {
    if (plan == nullptr || schedule == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_out(out);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_repair_private(
    const LynxPlan*       plan,
    const lynx_io_plan_t* schedule,
    const lynx_in_t*      in,
    const lynx_out_t*     scratch_pages,
    const lynx_exec_t*    exec) {
    if (plan == nullptr || schedule == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_out(scratch_pages);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_digest(
    const LynxPlan*     plan,
    const lynx_in_t*    in,
    uint64_t            stripe_id,
    uint64_t            generation,
    const lynx_range_t* leaf,
    lynx_hash_t*        out_hash,
    const lynx_exec_t*  exec) {
    (void)stripe_id;
    (void)generation;
    (void)leaf;
    if (plan == nullptr || out_hash == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_repair_batch(
    const LynxPlan*          plan,
    const lynx_io_plan_t*    schedule,
    const lynx_job_t* const* jobs,
    size_t                   count,
    LynxResult*              out_statuses) {
    if (plan == nullptr || schedule == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    LynxResult rc = check_elem_span(jobs, count, sizeof(const lynx_job_t*), true);
    if (rc != LYNX_SUCCESS) return rc;
    rc = check_elem_span(out_statuses, count, sizeof(LynxResult), true);
    if (rc != LYNX_SUCCESS) return rc;
    for (size_t i = 0u; i < count; ++i) {
        if (jobs[i] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (jobs[i]->struct_size != sizeof(lynx_job_t)) {
            return LYNX_ABI_MISMATCH;
        }
        rc = validate_in(jobs[i]->in);
        if (rc != LYNX_SUCCESS) return rc;
        rc = validate_out(jobs[i]->out);
        if (rc != LYNX_SUCCESS) return rc;
        rc = validate_exec(jobs[i]->exec);
        if (rc != LYNX_SUCCESS) return rc;
    }
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_repair_flat(
    const LynxPlan*       plan,
    const lynx_io_plan_t* schedule,
    LynxSlotSpace         space,
    const lynx_hash_t*    binding,
    const void*           src_data,
    size_t                src_bytes,
    const lynx_piece_t*   input_pieces,
    size_t                input_piece_count,
    void*                 dst_data,
    size_t                dst_bytes,
    const lynx_piece_t*   output_pieces,
    size_t                output_piece_count,
    void*                 workspace,
    size_t                workspace_bytes,
    uint64_t              stripe_id,
    uint64_t              generation,
    const lynx_leaf_t*    leaves,
    size_t                leaf_count,
    lynx_diag_t*          out_diag) {
    (void)stripe_id;
    (void)generation;
    if (plan == nullptr || schedule == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (out_diag != nullptr && out_diag->struct_size != sizeof(lynx_diag_t)) {
        return LYNX_ABI_MISMATCH;
    }
    if (space == LYNX_EXACT_SLOTS) {
        if (binding != nullptr) return LYNX_INVALID_ARGUMENT;
    } else if (space == LYNX_SOURCE_SLOTS) {
        if (binding == nullptr) return LYNX_INVALID_ARGUMENT;
    } else {
        return LYNX_INVALID_ARGUMENT;
    }
    LynxResult rc = check_buf_span(src_data, src_bytes);
    if (rc != LYNX_SUCCESS) return rc;
    rc = check_buf_span(dst_data, dst_bytes);
    if (rc != LYNX_SUCCESS) return rc;
    rc = check_arena_span(workspace, workspace_bytes);
    if (rc != LYNX_SUCCESS) return rc;
    rc = check_elem_span(input_pieces, input_piece_count, sizeof(lynx_piece_t), true);
    if (rc != LYNX_SUCCESS) return rc;
    rc = check_elem_span(output_pieces, output_piece_count, sizeof(lynx_piece_t), true);
    if (rc != LYNX_SUCCESS) return rc;
    rc = check_elem_span(leaves, leaf_count, sizeof(lynx_leaf_t), true);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_recipe_export(
    const lynx_io_plan_t* schedule,
    void*                 out_buf,
    size_t                out_cap,
    size_t*               out_written) {
    if (schedule == nullptr || out_written == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const LynxResult rc = check_buf_span(out_buf, out_cap);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_recipe_import(
    const LynxPlan* plan,
    const void*     recipe_buf,
    size_t          recipe_bytes,
    lynx_build_t*   build) {
    if (plan == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = check_buf_span(recipe_buf, recipe_bytes);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_build(build);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_graph(
    const lynx_io_plan_t* schedule,
    lynx_graph_t*         out_graph) {
    if (schedule == nullptr || out_graph == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (out_graph->struct_size != sizeof(lynx_graph_t)) {
        return LYNX_ABI_MISMATCH;
    }
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_helper_plan(
    const LynxPlan*         plan,
    const lynx_io_plan_t*   schedule,
    uint32_t                frame_index,
    const lynx_io_limits_t* limits,
    lynx_build_t*           build) {
    (void)frame_index;
    if (plan == nullptr || schedule == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_limits(limits);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_build(build);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_helper_project(
    const LynxPlan*       plan,
    const lynx_io_plan_t* schedule,
    const lynx_in_t*      in,
    const lynx_out_t*     out,
    const lynx_exec_t*    exec) {
    if (plan == nullptr || schedule == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_out(out);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_rack_aggregate(
    const LynxPlan*         plan,
    const lynx_io_plan_t*   schedule,
    const lynx_packet_id_t* result_id,
    const lynx_packet_id_t* parent_ids,
    size_t                  parent_count,
    const lynx_in_t*        in,
    const lynx_out_t*       out,
    const lynx_exec_t*      exec) {
    if (plan == nullptr || schedule == nullptr || result_id == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    LynxResult rc = check_elem_span(parent_ids, parent_count, sizeof(lynx_packet_id_t), true);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_out(out);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_repair_begin(
    const LynxPlan*       plan,
    const lynx_io_plan_t* schedule,
    const lynx_epoch_t*   epoch,
    void*                 state_storage,
    size_t                state_bytes,
    lynx_accum_t**        out_accum) {
    if (plan == nullptr || schedule == nullptr || epoch == nullptr || out_accum == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const LynxResult rc = check_arena_span(state_storage, state_bytes);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_repair_accumulate(
    lynx_accum_t*           accum,
    const lynx_packet_id_t* packet_id,
    const lynx_in_t*        in,
    const lynx_exec_t*      exec) {
    if (accum == nullptr || packet_id == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_repair_finalize(
    lynx_accum_t*      accum,
    const lynx_out_t*  out,
    const lynx_exec_t* exec) {
    if (accum == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_out(out);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

} // extern "C"
