/*
 * lynx.hpp — Provisional Zero-Overhead C++20 RAII / Span Wrapper for lynx.h
 *
 * Strictly header-only, exception-free (`noexcept`), `[[nodiscard]]`,
 * `-fno-exceptions -fno-rtti -Wall -Wextra -Wpedantic -Wconversion -Wshadow
 * -Wpadded -Wold-style-cast -Wundef -Werror` clean.
 *
 * Ownership, Lifetime & Overlap Contracts:
 *   - `lynx::Plan`, `lynx::Schedule` (`RepairPlan`, `DeltaPlan`, `ScrubPlan`),
 *     and `lynx::Accumulator` manage ONLY in-place destruction of caller-owned
 *     arenas (`lynx_plan_destroy`, `lynx_io_plan_destroy`, `lynx_repair_destroy`).
 *   - Caller-supplied backing arenas MUST outlive handles constructed inside them.
 *   - Destroy `Accumulator` handles before their referenced `Schedule` and `Plan`,
 *     and destroy `Schedule` handles before their referenced `Plan`.
 *   - `lynx::Workspace` allocates aligned memory ONLY when `allocate()` is
 *     explicitly called; execution helpers perform ZERO hidden heap allocations.
 *   - `Workspace::borrow()` and `Workspace::data()` reject rvalue temporaries;
 *     `inputs()` and `outputs()` reject temporary owning containers (including
 *     braced temporaries, via `BorrowedContiguous` + zero-extent `std::span<const T, 0>`
 *     defaults); `prepare()`, `rebind_io()`, `recipe_import()`, `helper_plan()`,
 *     `io_plan_info()`, `graph()`, and `begin_repair()` reject rvalue parent handles.
 *   - Empty `std::span` arguments are normalized to `nullptr` via `span_ptr()`
 *     so C++ empty views with non-null `.data()` (e.g., cleared vectors or
 *     `first(0)` subspans) satisfy lynx's strict `(ptr == NULL) == (count == 0)`
 *     contract.
 *   - Execution calls (`scrub`, `locate`, `correct`, `digest`) forward caller
 *     output addresses directly to the transactional C API (NO stack-tmp staging)
 *     so C preflight catches `LYNX_OVERLAP` against payload/workspace spans.
 *     Initialize extensible output records with `lynx::zero_init<T>()`.
 *   - Pure non-payload metadata/discovery queries (`wire_pack`, `wire_unpack`,
 *     `describe`, `inspect_wire`, `recommend_profile`, `plan_info`, `node_info`,
 *     `plane_slot`, `io_plan_info`, `requirements`, `graph`, `recipe_size`)
 *     stage through a stack-local temporary and commit only on `LYNX_SUCCESS`.
 */

#ifndef LYNX_HPP
#define LYNX_HPP

#include "lynx.h"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>

namespace lynx {

using Bytes             = std::span<std::byte>;
using ConstBytes        = std::span<const std::byte>;
using BorrowedWorkspace = Bytes;

/* Normalize empty spans to nullptr for strict C (ptr == NULL) == (count == 0) FFI. */
template <class T>
[[nodiscard]] constexpr T* span_ptr(std::span<T> s) noexcept {
    return s.empty() ? nullptr : s.data();
}

/* Reject temporary owning containers while permitting lvalue containers & spans. */
template <class R, class Elem>
concept BorrowedContiguous =
    std::ranges::contiguous_range<R> &&
    std::ranges::sized_range<R> &&
    std::ranges::borrowed_range<R> &&
    std::same_as<std::remove_cv_t<std::ranges::range_value_t<R>>, Elem> &&
    std::is_convertible_v<std::ranges::range_reference_t<R>, const Elem&>;

template <class T, auto DestroyFn>
struct Drop {
    void operator()(T* ptr) const noexcept {
        if (ptr != nullptr) {
            DestroyFn(ptr);
        }
    }
};

using Plan = std::unique_ptr<LynxPlan, Drop<LynxPlan, lynx_plan_destroy>>;

using Schedule =
    std::unique_ptr<lynx_io_plan_t, Drop<lynx_io_plan_t, lynx_io_plan_destroy>>;

using RepairPlan = Schedule;
using DeltaPlan  = Schedule;
using ScrubPlan  = Schedule;

using Accumulator =
    std::unique_ptr<lynx_accum_t, Drop<lynx_accum_t, lynx_repair_destroy>>;

/*
 * Optional cold-path aligned arena owner (zero hidden allocations).
 * Move-only; exact 2 * sizeof(void*) layout with zero padding.
 */
class Workspace {
public:
    Workspace() noexcept = default;
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;

    Workspace(Workspace&& other) noexcept
        : mem_(std::move(other.mem_)), size_(other.size_) {
        other.size_ = 0u;
    }

    Workspace& operator=(Workspace&& other) noexcept {
        if (this != &other) {
            mem_        = std::move(other.mem_);
            size_       = other.size_;
            other.size_ = 0u;
        }
        return *this;
    }

    ~Workspace() noexcept = default;

    [[nodiscard]] LynxResult allocate(std::size_t bytes) noexcept {
        if (mem_) {
            return LYNX_BAD_STATE;
        }
        if (bytes == 0u) {
            return LYNX_SUCCESS;
        }
        void* const raw = lynx_alloc_aligned(bytes);
        if (raw == nullptr) {
            return LYNX_OUT_OF_MEMORY;
        }
        mem_.reset(raw);
        size_ = bytes;
        return LYNX_SUCCESS;
    }

    void reset() noexcept {
        mem_.reset();
        size_ = 0u;
    }

    [[nodiscard]] Bytes borrow() & noexcept {
        return mem_ ? Bytes(static_cast<std::byte*>(mem_.get()), size_) : Bytes{};
    }
    Bytes borrow() && = delete;

    [[nodiscard]] void*       data() & noexcept { return mem_.get(); }
    void*                     data() && = delete;
    [[nodiscard]] const void* data() const& noexcept { return mem_.get(); }
    const void*               data() const&& = delete;
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] explicit operator bool() const noexcept { return static_cast<bool>(mem_); }

private:
    std::unique_ptr<void, Drop<void, lynx_free_aligned>> mem_{};
    std::size_t                                          size_ = 0u;
};

static_assert(sizeof(Workspace) == 2u * sizeof(void*),
              "lynx::Workspace must carry zero overhead over {void*, size_t}");

/* ========================================================================== */
/* Runtime Introspection & Zero-Initialized Struct Builders                   */
/* ========================================================================== */

[[nodiscard]] inline uint32_t abi_version() noexcept {
    return lynx_abi_version();
}

[[nodiscard]] inline const char* result_string(LynxResult result) noexcept {
    return lynx_result_string(result);
}

[[nodiscard]] inline LynxCpuIsa detected_isa() noexcept {
    return lynx_detected_isa();
}

template <class T>
    requires requires(T& t) { t.struct_size; }
[[nodiscard]] constexpr T zero_init() noexcept {
    T t{};
    t.struct_size = static_cast<uint32_t>(sizeof(T));
    return t;
}

[[nodiscard]] inline lynx_config_t make_config(
    LynxCode    family,
    LynxProfile profile,
    LynxLayout  layout,
    uint32_t    k,
    uint32_t    r,
    uint32_t    l,
    uint64_t    shard_bytes,
    uint32_t    layout_parameter = 0u) noexcept {
    lynx_config_t c = zero_init<lynx_config_t>();
    c.family           = family;
    c.profile          = profile;
    c.layout           = layout;
    c.layout_parameter = layout_parameter;
    c.k                = k;
    c.r                = r;
    c.l                = l;
    c.shard_bytes      = shard_bytes;
    return c;
}

[[nodiscard]] constexpr lynx_config_t make_shared16_r6_config(
    uint32_t   k,
    uint64_t   shard_bytes,
    LynxLayout layout = static_cast<LynxLayout>(LYNX_SHARED_ROTATE)) noexcept {
    lynx_config_t c = zero_init<lynx_config_t>();
    c.family      = static_cast<LynxCode>(LYNX_CODE_CLAY);
    c.profile     = static_cast<LynxProfile>(LYNX_PROFILE_SHARED16_R6);
    c.layout      = layout;
    c.k           = k;
    c.r           = 6u;
    c.l           = 0u;
    c.shard_bytes = shard_bytes;
    return c;
}

[[nodiscard]] constexpr lynx_config_t make_flat64_r6_config(
    uint32_t   k,
    uint64_t   shard_bytes,
    LynxLayout layout = static_cast<LynxLayout>(LYNX_LAYOUT_LINEAR)) noexcept {
    lynx_config_t c = zero_init<lynx_config_t>();
    c.family      = static_cast<LynxCode>(LYNX_CODE_CLAY);
    c.profile     = static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6);
    c.layout      = layout;
    c.k           = k;
    c.r           = 6u;
    c.l           = 0u;
    c.shard_bytes = shard_bytes;
    return c;
}

[[nodiscard]] inline lynx_exec_t exec(
    BorrowedWorkspace       workspace,
    uint32_t                workers      = 1u,
    LynxParallelForFn       parallel_for = nullptr,
    void*                   ctx          = nullptr,
    const lynx_integrity_t* auth         = nullptr,
    lynx_diag_t*            diag         = nullptr) noexcept {
    lynx_exec_t x = zero_init<lynx_exec_t>();
    x.workers      = workers;
    x.workspace    = lynx_rw_t{span_ptr(workspace), workspace.size()};
    x.parallel_for = parallel_for;
    x.ctx          = ctx;
    x.auth         = auth;
    x.diag         = diag;
    return x;
}

/*
 * Build a borrowed input view. Rejects temporary owning containers (including
 * braced temporaries via zero-extent `std::span<const T, 0>` defaults);
 * backing buffers, piece tables, and `binding` MUST outlive any execution call
 * using the returned `lynx_in_t`.
 */
template <BorrowedContiguous<lynx_ro_t>    B = std::span<const lynx_ro_t, 0>,
          BorrowedContiguous<lynx_piece_t> P = std::span<const lynx_piece_t, 0>>
[[nodiscard]] inline lynx_in_t inputs(
    B&&                buffers,
    P&&                pieces  = {},
    const lynx_hash_t* binding = nullptr) noexcept {
    const std::span<const lynx_ro_t>    b_span(std::ranges::data(buffers),
                                               std::ranges::size(buffers));
    const std::span<const lynx_piece_t> p_span(std::ranges::data(pieces),
                                               std::ranges::size(pieces));
    lynx_in_t in = zero_init<lynx_in_t>();
    in.space       = (binding != nullptr)
                         ? static_cast<LynxSlotSpace>(LYNX_SOURCE_SLOTS)
                         : static_cast<LynxSlotSpace>(LYNX_EXACT_SLOTS);
    in.buffers     = span_ptr(b_span);
    in.count       = b_span.size();
    in.pieces      = span_ptr(p_span);
    in.piece_count = p_span.size();
    in.binding     = binding;
    return in;
}

/*
 * Build a borrowed writable output view. Rejects temporary owning containers
 * (including braced temporaries via zero-extent `std::span<const T, 0>`
 * defaults); backing buffers and piece tables MUST outlive any execution call
 * using the returned `lynx_out_t`.
 */
template <BorrowedContiguous<lynx_rw_t>    B = std::span<const lynx_rw_t, 0>,
          BorrowedContiguous<lynx_piece_t> P = std::span<const lynx_piece_t, 0>>
[[nodiscard]] inline lynx_out_t outputs(
    B&&      buffers,
    P&&      pieces = {},
    uint32_t flags  = 0u) noexcept {
    const std::span<const lynx_rw_t>    b_span(std::ranges::data(buffers),
                                               std::ranges::size(buffers));
    const std::span<const lynx_piece_t> p_span(std::ranges::data(pieces),
                                               std::ranges::size(pieces));
    lynx_out_t out = zero_init<lynx_out_t>();
    out.flags       = flags;
    out.buffers     = span_ptr(b_span);
    out.count       = b_span.size();
    out.pieces      = span_ptr(p_span);
    out.piece_count = p_span.size();
    return out;
}

/* ========================================================================== */
/* Pure Metadata Discovery, Wire Packing, Lifecycle & Sizing Wrappers         */
/* ========================================================================== */

[[nodiscard]] inline LynxResult wire_pack(
    const lynx_wire_header_t& hdr,
    lynx_wire_descriptor_t&   out_wire) noexcept {
    lynx_wire_descriptor_t tmp{};
    const LynxResult rc = lynx_wire_pack(&hdr, &tmp);
    if (rc == LYNX_SUCCESS) {
        out_wire = tmp;
    }
    return rc;
}

[[nodiscard]] inline LynxResult wire_unpack(
    const lynx_wire_descriptor_t& wire,
    lynx_wire_header_t&           out_hdr) noexcept {
    lynx_wire_header_t tmp{};
    const LynxResult rc = lynx_wire_unpack(&wire, &tmp);
    if (rc == LYNX_SUCCESS) {
        out_hdr = tmp;
    }
    return rc;
}

[[nodiscard]] inline LynxResult describe(
    const lynx_config_t*          cfg,
    const lynx_wire_descriptor_t* wire,
    lynx_info_t&                  out_info,
    LynxCpuIsa                    isa = LYNX_ISA_AUTO) noexcept {
    lynx_info_t tmp = zero_init<lynx_info_t>();
    const LynxResult rc = lynx_describe(cfg, wire, isa, &tmp);
    if (rc == LYNX_SUCCESS) {
        out_info = tmp;
    }
    return rc;
}

[[nodiscard]] inline LynxResult inspect_wire(
    const lynx_wire_descriptor_t& wire,
    lynx_config_t&                out_cfg) noexcept {
    lynx_config_t tmp = zero_init<lynx_config_t>();
    const LynxResult rc = lynx_inspect_wire(&wire, &tmp);
    if (rc == LYNX_SUCCESS) {
        out_cfg = tmp;
    }
    return rc;
}

[[nodiscard]] inline LynxResult recommend_profile(
    const lynx_config_t&   requested,
    const lynx_workload_t& workload,
    lynx_config_t&         out_cfg) noexcept {
    lynx_config_t tmp = zero_init<lynx_config_t>();
    const LynxResult rc = lynx_recommend_profile(&requested, &workload, &tmp);
    if (rc == LYNX_SUCCESS) {
        out_cfg = tmp;
    }
    return rc;
}

[[nodiscard]] inline LynxResult create(
    Plan&                         out_plan,
    Bytes                         arena,
    const lynx_config_t*          cfg,
    const lynx_wire_descriptor_t* wire = nullptr,
    LynxCpuIsa                    isa  = LYNX_ISA_AUTO) noexcept {
    if (out_plan) {
        return LYNX_BAD_STATE;
    }
    LynxPlan* raw = nullptr;
    const LynxResult rc =
        lynx_plan_create(cfg, wire, isa, span_ptr(arena), arena.size(), &raw);
    if (rc == LYNX_SUCCESS) {
        out_plan.reset(raw);
    }
    return rc;
}

[[nodiscard]] inline LynxResult plan_info(
    const Plan&  plan,
    lynx_info_t& out_info) noexcept {
    lynx_info_t tmp = zero_init<lynx_info_t>();
    const LynxResult rc = lynx_plan_info(plan.get(), &tmp);
    if (rc == LYNX_SUCCESS) {
        out_info = tmp;
    }
    return rc;
}

[[nodiscard]] inline LynxResult node_info(
    const Plan&       plan,
    uint32_t          node_index,
    lynx_node_info_t& out_info) noexcept {
    lynx_node_info_t tmp = zero_init<lynx_node_info_t>();
    const LynxResult rc = lynx_node_info(plan.get(), node_index, &tmp);
    if (rc == LYNX_SUCCESS) {
        out_info = tmp;
    }
    return rc;
}

[[nodiscard]] inline LynxResult plane_slot(
    const Plan& plan,
    uint32_t    node_index,
    uint32_t    logical_plane,
    uint32_t&   out_physical_slot) noexcept {
    uint32_t tmp = 0u;
    const LynxResult rc =
        lynx_plane_slot(plan.get(), node_index, logical_plane, &tmp);
    if (rc == LYNX_SUCCESS) {
        out_physical_slot = tmp;
    }
    return rc;
}

/* Returned `out_info` borrows arrays owned by `schedule`; reject rvalue handles. */
[[nodiscard]] inline LynxResult io_plan_info(
    const Schedule& schedule,
    lynx_io_info_t& out_info) noexcept {
    lynx_io_info_t tmp = zero_init<lynx_io_info_t>();
    const LynxResult rc = lynx_io_plan_info(schedule.get(), &tmp);
    if (rc == LYNX_SUCCESS) {
        out_info = tmp;
    }
    return rc;
}
LynxResult io_plan_info(const Schedule&&, lynx_io_info_t&) = delete;

[[nodiscard]] inline LynxResult requirements(
    const Plan&      plan,
    LynxOperation    op,
    const Schedule*  schedule,
    const lynx_ec_t* ec,
    uint32_t         workers,
    std::size_t      descriptors,
    lynx_need_t&     out_need) noexcept {
    lynx_need_t tmp = zero_init<lynx_need_t>();
    const LynxResult rc = lynx_requirements(
        plan.get(),
        op,
        (schedule != nullptr) ? schedule->get() : nullptr,
        ec,
        workers,
        descriptors,
        &tmp);
    if (rc == LYNX_SUCCESS) {
        out_need = tmp;
    }
    return rc;
}

/* ========================================================================== */
/* Three-Mode Schedule Sizing & Construction (BOUND / MEASURE / BUILD)        */
/* ========================================================================== */

template <auto PlanFn, class Request>
    requires std::invocable<decltype(PlanFn),
                            const LynxPlan*,
                            const Request*,
                            const lynx_io_limits_t*,
                            lynx_build_t*>
[[nodiscard]] inline LynxResult bound(
    const Plan&             plan,
    const Request&          req,
    const lynx_io_limits_t* limits,
    std::size_t&            out_storage_bytes,
    std::size_t&            out_scratch_bytes) noexcept {
    lynx_build_t b = zero_init<lynx_build_t>();
    b.mode         = static_cast<LynxBuildMode>(LYNX_BOUND);
    const LynxResult rc = PlanFn(plan.get(), &req, limits, &b);
    if (rc == LYNX_SUCCESS) {
        out_storage_bytes = b.storage_bytes;
        out_scratch_bytes = b.scratch_bytes;
    }
    return rc;
}

template <auto PlanFn, class Request>
    requires std::invocable<decltype(PlanFn),
                            const LynxPlan*,
                            const Request*,
                            const lynx_io_limits_t*,
                            lynx_build_t*>
[[nodiscard]] inline LynxResult measure(
    const Plan&             plan,
    const Request&          req,
    const lynx_io_limits_t* limits,
    Bytes                   scratch,
    std::size_t&            out_storage_bytes) noexcept {
    lynx_build_t b = zero_init<lynx_build_t>();
    b.mode         = static_cast<LynxBuildMode>(LYNX_MEASURE);
    b.scratch      = lynx_rw_t{span_ptr(scratch), scratch.size()};
    const LynxResult rc = PlanFn(plan.get(), &req, limits, &b);
    if (rc == LYNX_SUCCESS) {
        out_storage_bytes = b.storage_bytes;
    }
    return rc;
}

template <auto PlanFn, class Request>
    requires std::invocable<decltype(PlanFn),
                            const LynxPlan*,
                            const Request*,
                            const lynx_io_limits_t*,
                            lynx_build_t*>
[[nodiscard]] inline LynxResult prepare(
    Schedule&               out_schedule,
    const Plan&             plan,
    const Request&          req,
    const lynx_io_limits_t* limits,
    Bytes                   storage,
    Bytes                   scratch) noexcept {
    if (out_schedule) {
        return LYNX_BAD_STATE;
    }
    lynx_build_t b = zero_init<lynx_build_t>();
    b.mode         = static_cast<LynxBuildMode>(LYNX_BUILD);
    b.storage      = lynx_rw_t{span_ptr(storage), storage.size()};
    b.scratch      = lynx_rw_t{span_ptr(scratch), scratch.size()};
    const LynxResult rc = PlanFn(plan.get(), &req, limits, &b);
    if (rc == LYNX_SUCCESS) {
        out_schedule.reset(b.plan);
    }
    return rc;
}

template <auto PlanFn, class Request>
    requires std::invocable<decltype(PlanFn),
                            const LynxPlan*,
                            const Request*,
                            const lynx_io_limits_t*,
                            lynx_build_t*>
LynxResult prepare(
    Schedule&,
    const Plan&&,
    const Request&,
    const lynx_io_limits_t*,
    Bytes,
    Bytes) = delete;

/* Dedicated BOUND / MEASURE / BUILD wrappers for lynx_rebind_io(). */
[[nodiscard]] inline LynxResult rebind_io_bound(
    const Plan&             plan,
    const Schedule&         existing,
    const lynx_io_limits_t* limits,
    std::size_t&            out_storage_bytes,
    std::size_t&            out_scratch_bytes) noexcept {
    lynx_build_t b = zero_init<lynx_build_t>();
    b.mode         = static_cast<LynxBuildMode>(LYNX_BOUND);
    const LynxResult rc = lynx_rebind_io(plan.get(), existing.get(), limits, &b);
    if (rc == LYNX_SUCCESS) {
        out_storage_bytes = b.storage_bytes;
        out_scratch_bytes = b.scratch_bytes;
    }
    return rc;
}

[[nodiscard]] inline LynxResult rebind_io_measure(
    const Plan&             plan,
    const Schedule&         existing,
    const lynx_io_limits_t* limits,
    Bytes                   scratch,
    std::size_t&            out_storage_bytes) noexcept {
    lynx_build_t b = zero_init<lynx_build_t>();
    b.mode         = static_cast<LynxBuildMode>(LYNX_MEASURE);
    b.scratch      = lynx_rw_t{span_ptr(scratch), scratch.size()};
    const LynxResult rc = lynx_rebind_io(plan.get(), existing.get(), limits, &b);
    if (rc == LYNX_SUCCESS) {
        out_storage_bytes = b.storage_bytes;
    }
    return rc;
}

[[nodiscard]] inline LynxResult rebind_io(
    Schedule&               out_schedule,
    const Plan&             plan,
    const Schedule&         existing,
    const lynx_io_limits_t* limits,
    Bytes                   storage,
    Bytes                   scratch) noexcept {
    if (out_schedule) {
        return LYNX_BAD_STATE;
    }
    lynx_build_t b = zero_init<lynx_build_t>();
    b.mode         = static_cast<LynxBuildMode>(LYNX_BUILD);
    b.storage      = lynx_rw_t{span_ptr(storage), storage.size()};
    b.scratch      = lynx_rw_t{span_ptr(scratch), scratch.size()};
    const LynxResult rc = lynx_rebind_io(plan.get(), existing.get(), limits, &b);
    if (rc == LYNX_SUCCESS) {
        out_schedule.reset(b.plan);
    }
    return rc;
}
LynxResult rebind_io(
    Schedule&, const Plan&&, const Schedule&, const lynx_io_limits_t*, Bytes, Bytes) = delete;

/* ========================================================================== */
/* Layer 1 & Layer 2 Synchronous Execution Wrappers                           */
/* ========================================================================== */

[[nodiscard]] inline LynxResult encode(
    const Plan&        plan,
    const lynx_in_t&   in,
    const lynx_out_t&  out,
    const lynx_exec_t& x) noexcept {
    return lynx_encode(plan.get(), &in, &out, &x);
}

template <auto RunFn = lynx_repair_from_slices>
    requires std::invocable<decltype(RunFn),
                            const LynxPlan*,
                            const lynx_io_plan_t*,
                            const lynx_in_t*,
                            const lynx_out_t*,
                            const lynx_exec_t*>
[[nodiscard]] inline LynxResult run(
    const Plan&        plan,
    const Schedule&    schedule,
    const lynx_in_t&   in,
    const lynx_out_t&  out,
    const lynx_exec_t& x) noexcept {
    return RunFn(plan.get(), schedule.get(), &in, &out, &x);
}

[[nodiscard]] inline LynxResult verify(
    const Plan&        plan,
    const lynx_in_t&   in,
    const lynx_exec_t& x) noexcept {
    return lynx_verify(plan.get(), &in, &x);
}

/*
 * Direct-forwarding execution report wrappers (NO stack-tmp staging):
 * Forwarding `&out_result` / `&out_report` / `&out_hash` directly guarantees
 * C preflight sees the true caller address and rejects prohibited overlap
 * against payload, workspace, or descriptors with LYNX_OVERLAP.
 * Callers MUST initialize extensible records with `lynx::zero_init<T>()`.
 */
[[nodiscard]] inline LynxResult scrub(
    const Plan&          plan,
    const Schedule&      schedule,
    const lynx_in_t&     in,
    lynx_scrub_result_t& out_result,
    const lynx_exec_t&   x) noexcept {
    return lynx_scrub(plan.get(), schedule.get(), &in, &out_result, &x);
}

[[nodiscard]] inline LynxResult locate(
    const Plan&          plan,
    const lynx_ec_t&     ec,
    const lynx_in_t&     in,
    lynx_error_report_t& out_report,
    const lynx_exec_t&   x) noexcept {
    return lynx_locate(plan.get(), &ec, &in, &out_report, &x);
}

[[nodiscard]] inline LynxResult correct(
    const Plan&          plan,
    const lynx_ec_t&     ec,
    const lynx_out_t&    nodes,
    lynx_error_report_t& out_report,
    const lynx_exec_t&   x) noexcept {
    return lynx_correct(plan.get(), &ec, &nodes, &out_report, &x);
}

[[nodiscard]] inline LynxResult digest(
    const Plan&         plan,
    const lynx_in_t&    in,
    uint64_t            stripe_id,
    uint64_t            generation,
    const lynx_range_t* leaf,
    lynx_hash_t&        out_hash,
    const lynx_exec_t&  x) noexcept {
    return lynx_digest(plan.get(), &in, stripe_id, generation, leaf, &out_hash, &x);
}

/* Requires exact equal lengths to prevent silent uninitialized tail bytes. */
[[nodiscard]] inline LynxResult xor_diff(
    ConstBytes old_data,
    ConstBytes new_data,
    Bytes      diff) noexcept {
    if (old_data.size() != new_data.size() || diff.size() != old_data.size()) {
        return LYNX_INVALID_SIZE;
    }
    return lynx_xor_diff(
        span_ptr(old_data), span_ptr(new_data), span_ptr(diff), old_data.size());
}

/* Requires exact equal status span length to prevent uninitialized tails. */
[[nodiscard]] inline LynxResult repair_batch(
    const Plan&                        plan,
    const Schedule&                    schedule,
    std::span<const lynx_job_t* const> jobs,
    std::span<LynxResult>              out_statuses) noexcept {
    if (out_statuses.size() != jobs.size()) {
        return LYNX_INVALID_SIZE;
    }
    return lynx_repair_batch(
        plan.get(),
        schedule.get(),
        span_ptr(jobs),
        jobs.size(),
        span_ptr(out_statuses));
}

[[nodiscard]] inline LynxResult repair_flat(
    const Plan&                   plan,
    const Schedule&               schedule,
    ConstBytes                    src,
    std::span<const lynx_piece_t> input_pieces,
    Bytes                         dst,
    std::span<const lynx_piece_t> output_pieces,
    BorrowedWorkspace             workspace,
    const lynx_hash_t*            binding    = nullptr,
    uint64_t                      stripe_id  = 0u,
    uint64_t                      generation = 0u,
    std::span<const lynx_leaf_t>  leaves     = {},
    lynx_diag_t*                  out_diag   = nullptr) noexcept {
    const LynxSlotSpace space = (binding != nullptr)
                                    ? static_cast<LynxSlotSpace>(LYNX_SOURCE_SLOTS)
                                    : static_cast<LynxSlotSpace>(LYNX_EXACT_SLOTS);
    return lynx_repair_flat(
        plan.get(),
        schedule.get(),
        space,
        binding,
        span_ptr(src),
        src.size(),
        span_ptr(input_pieces),
        input_pieces.size(),
        span_ptr(dst),
        dst.size(),
        span_ptr(output_pieces),
        output_pieces.size(),
        span_ptr(workspace),
        workspace.size(),
        stripe_id,
        generation,
        span_ptr(leaves),
        leaves.size(),
        out_diag);
}

/* ========================================================================== */
/* Distributed Repair & LXRP Helpers                                          */
/* ========================================================================== */

/* Query exact canonical LXRP byte length (pure metadata query). */
[[nodiscard]] inline LynxResult recipe_size(
    const Schedule& schedule,
    std::size_t&    out_bytes) noexcept {
    std::size_t tmp = 0u;
    const LynxResult rc = lynx_recipe_export(schedule.get(), nullptr, 0u, &tmp);
    if (rc == LYNX_SUCCESS) {
        out_bytes = tmp;
    }
    return rc;
}

[[nodiscard]] inline LynxResult recipe_export(
    const Schedule& schedule,
    Bytes           out_buf,
    std::size_t&    out_written) noexcept {
    return lynx_recipe_export(
        schedule.get(), span_ptr(out_buf), out_buf.size(), &out_written);
}

/* Dedicated BOUND / MEASURE / BUILD wrappers for lynx_recipe_import(). */
[[nodiscard]] inline LynxResult recipe_import_bound(
    const Plan&  plan,
    ConstBytes   recipe_buf,
    std::size_t& out_storage_bytes,
    std::size_t& out_scratch_bytes) noexcept {
    lynx_build_t b = zero_init<lynx_build_t>();
    b.mode         = static_cast<LynxBuildMode>(LYNX_BOUND);
    const LynxResult rc =
        lynx_recipe_import(plan.get(), span_ptr(recipe_buf), recipe_buf.size(), &b);
    if (rc == LYNX_SUCCESS) {
        out_storage_bytes = b.storage_bytes;
        out_scratch_bytes = b.scratch_bytes;
    }
    return rc;
}

[[nodiscard]] inline LynxResult recipe_import_measure(
    const Plan&  plan,
    ConstBytes   recipe_buf,
    Bytes        scratch,
    std::size_t& out_storage_bytes) noexcept {
    lynx_build_t b = zero_init<lynx_build_t>();
    b.mode         = static_cast<LynxBuildMode>(LYNX_MEASURE);
    b.scratch      = lynx_rw_t{span_ptr(scratch), scratch.size()};
    const LynxResult rc =
        lynx_recipe_import(plan.get(), span_ptr(recipe_buf), recipe_buf.size(), &b);
    if (rc == LYNX_SUCCESS) {
        out_storage_bytes = b.storage_bytes;
    }
    return rc;
}

[[nodiscard]] inline LynxResult recipe_import(
    Schedule&   out_schedule,
    const Plan& plan,
    ConstBytes  recipe_buf,
    Bytes       storage,
    Bytes       scratch) noexcept {
    if (out_schedule) {
        return LYNX_BAD_STATE;
    }
    lynx_build_t b = zero_init<lynx_build_t>();
    b.mode         = static_cast<LynxBuildMode>(LYNX_BUILD);
    b.storage      = lynx_rw_t{span_ptr(storage), storage.size()};
    b.scratch      = lynx_rw_t{span_ptr(scratch), scratch.size()};
    const LynxResult rc =
        lynx_recipe_import(plan.get(), span_ptr(recipe_buf), recipe_buf.size(), &b);
    if (rc == LYNX_SUCCESS) {
        out_schedule.reset(b.plan);
    }
    return rc;
}
LynxResult recipe_import(
    Schedule&, const Plan&&, ConstBytes, Bytes, Bytes) = delete;

/* Returned `out_graph` borrows arrays owned by `schedule`; reject rvalue handles. */
[[nodiscard]] inline LynxResult graph(
    const Schedule& schedule,
    lynx_graph_t&   out_graph) noexcept {
    lynx_graph_t tmp = zero_init<lynx_graph_t>();
    const LynxResult rc = lynx_graph(schedule.get(), &tmp);
    if (rc == LYNX_SUCCESS) {
        out_graph = tmp;
    }
    return rc;
}
LynxResult graph(const Schedule&&, lynx_graph_t&) = delete;

/* Dedicated BOUND / MEASURE / BUILD wrappers for lynx_helper_plan(). */
[[nodiscard]] inline LynxResult helper_plan_bound(
    const Plan&             plan,
    const Schedule&         schedule,
    uint32_t                frame_index,
    const lynx_io_limits_t* limits,
    std::size_t&            out_storage_bytes,
    std::size_t&            out_scratch_bytes) noexcept {
    lynx_build_t b = zero_init<lynx_build_t>();
    b.mode         = static_cast<LynxBuildMode>(LYNX_BOUND);
    const LynxResult rc =
        lynx_helper_plan(plan.get(), schedule.get(), frame_index, limits, &b);
    if (rc == LYNX_SUCCESS) {
        out_storage_bytes = b.storage_bytes;
        out_scratch_bytes = b.scratch_bytes;
    }
    return rc;
}

[[nodiscard]] inline LynxResult helper_plan_measure(
    const Plan&             plan,
    const Schedule&         schedule,
    uint32_t                frame_index,
    const lynx_io_limits_t* limits,
    Bytes                   scratch,
    std::size_t&            out_storage_bytes) noexcept {
    lynx_build_t b = zero_init<lynx_build_t>();
    b.mode         = static_cast<LynxBuildMode>(LYNX_MEASURE);
    b.scratch      = lynx_rw_t{span_ptr(scratch), scratch.size()};
    const LynxResult rc =
        lynx_helper_plan(plan.get(), schedule.get(), frame_index, limits, &b);
    if (rc == LYNX_SUCCESS) {
        out_storage_bytes = b.storage_bytes;
    }
    return rc;
}

[[nodiscard]] inline LynxResult helper_plan(
    Schedule&               out_schedule,
    const Plan&             plan,
    const Schedule&         schedule,
    uint32_t                frame_index,
    const lynx_io_limits_t* limits,
    Bytes                   storage,
    Bytes                   scratch) noexcept {
    if (out_schedule) {
        return LYNX_BAD_STATE;
    }
    lynx_build_t b = zero_init<lynx_build_t>();
    b.mode         = static_cast<LynxBuildMode>(LYNX_BUILD);
    b.storage      = lynx_rw_t{span_ptr(storage), storage.size()};
    b.scratch      = lynx_rw_t{span_ptr(scratch), scratch.size()};
    const LynxResult rc =
        lynx_helper_plan(plan.get(), schedule.get(), frame_index, limits, &b);
    if (rc == LYNX_SUCCESS) {
        out_schedule.reset(b.plan);
    }
    return rc;
}
LynxResult helper_plan(
    Schedule&, const Plan&&, const Schedule&, uint32_t, const lynx_io_limits_t*, Bytes, Bytes) = delete;

[[nodiscard]] inline LynxResult rack_aggregate(
    const Plan&                       plan,
    const Schedule&                   schedule,
    const lynx_packet_id_t&           result_id,
    std::span<const lynx_packet_id_t> parent_ids,
    const lynx_in_t&                  in,
    const lynx_out_t&                 out,
    const lynx_exec_t&                x) noexcept {
    return lynx_rack_aggregate(
        plan.get(),
        schedule.get(),
        &result_id,
        span_ptr(parent_ids),
        parent_ids.size(),
        &in,
        &out,
        &x);
}

/* Accumulator retains references to both `plan` and `schedule`; reject rvalue handles. */
[[nodiscard]] inline LynxResult begin_repair(
    Accumulator&        out_accum,
    const Plan&         plan,
    const Schedule&     schedule,
    const lynx_epoch_t& epoch,
    Bytes               state_arena) noexcept {
    if (out_accum) {
        return LYNX_BAD_STATE;
    }
    lynx_accum_t* raw = nullptr;
    const LynxResult rc = lynx_repair_begin(
        plan.get(),
        schedule.get(),
        &epoch,
        span_ptr(state_arena),
        state_arena.size(),
        &raw);
    if (rc == LYNX_SUCCESS) {
        out_accum.reset(raw);
    }
    return rc;
}
LynxResult begin_repair(Accumulator&, const Plan&&, const Schedule&, const lynx_epoch_t&, Bytes) = delete;
LynxResult begin_repair(Accumulator&, const Plan&, const Schedule&&, const lynx_epoch_t&, Bytes) = delete;
LynxResult begin_repair(Accumulator&, const Plan&&, const Schedule&&, const lynx_epoch_t&, Bytes) = delete;

[[nodiscard]] inline LynxResult accumulate(
    Accumulator&            accum,
    const lynx_packet_id_t& packet_id,
    const lynx_in_t&        in,
    const lynx_exec_t&      x) noexcept {
    return lynx_repair_accumulate(accum.get(), &packet_id, &in, &x);
}

[[nodiscard]] inline LynxResult finalize(
    Accumulator&       accum,
    const lynx_out_t&  out,
    const lynx_exec_t& x) noexcept {
    return lynx_repair_finalize(accum.get(), &out, &x);
}

} // namespace lynx

#endif /* LYNX_HPP */
