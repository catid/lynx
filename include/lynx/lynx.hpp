/* C++20 bindings for the Lynx v2 C ABI. */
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

#include <barrier>
#include <thread>
#include <vector>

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

[[nodiscard]] inline lynx_isa_t detected_isa() noexcept {
    return lynx_detected_isa();
}

inline lynx_config_t clay4(uint32_t k, uint64_t bytes, LynxLayout layout = LYNX_LAYOUT_AUTO) noexcept {
    auto c = lynx_clay4(k, bytes);
    c.layout = layout;
    return c;
}
inline lynx_config_t shared6(uint32_t k, uint64_t bytes, LynxLayout layout = LYNX_LAYOUT_AUTO) noexcept {
    auto c = lynx_shared6(k, bytes);
    c.layout = layout;
    return c;
}
inline lynx_config_t flat6(uint32_t k, uint64_t bytes) noexcept { return lynx_flat6(k, bytes); }
inline lynx_config_t wide16(uint64_t bytes) noexcept { return lynx_wide16(bytes); }
inline lynx_config_t lrc(lynx_profile_t profile, uint32_t k, uint32_t l, uint32_t r, uint64_t bytes) noexcept {
    return lynx_lrc(profile, k, l, r, bytes);
}

[[nodiscard]] inline lynx_exec_t exec(
    BorrowedWorkspace       workspace,
    uint32_t                workers      = 1u,
    LynxParallelForFn       parallel_for = nullptr,
    void*                   ctx          = nullptr,
    const lynx_integrity_t* auth         = nullptr,
    lynx_diag_t*            diag         = nullptr) noexcept {
    lynx_exec_t x{};
    x.workers      = workers;
    x.workspace    = lynx_rw_t{span_ptr(workspace), workspace.size()};
    x.parallel_for = parallel_for;
    x.ctx          = ctx;
    x.auth         = auth;
    x.diag         = diag;
    return x;
}

// Construct once outside the data path. The calling thread participates
// as worker zero. A supplied callback uses the caller's executor exclusively.
// Use one executor per concurrent operation. Its execution views borrow it.
class ParallelExecutor {
    std::barrier<> gate_;
    std::vector<std::thread> threads_;
    LynxParallelForFn callback_;
    void* context_;
    LynxTaskFn task_ = nullptr;
    void* arg_ = nullptr;
    size_t count_ = 0;
    uint32_t workers_;
    uint32_t active_ = 0;

    void run(uint32_t id) noexcept {
        if (id >= active_) return;
        const auto chunk = count_ / active_;
        const auto extra = count_ % active_;
        const auto begin = chunk * id + (id < extra ? id : extra);
        const auto end = begin + chunk + (id < extra ? 1u : 0u);
        if (end > begin) task_(arg_, id, begin, end);
    }

    static void LYNX_CALL dispatch(void* ctx, uint32_t workers, size_t count,
                                   LynxTaskFn task, void* arg) noexcept {
        auto& pool = *static_cast<ParallelExecutor*>(ctx);
        pool.task_ = task;
        pool.arg_ = arg;
        pool.active_ = workers;
        pool.count_ = count;
        pool.gate_.arrive_and_wait();
        pool.run(0);
        pool.gate_.arrive_and_wait();
    }

public:
    explicit ParallelExecutor(uint32_t workers, LynxParallelForFn callback = nullptr, void* ctx = nullptr)
        : gate_(callback || !workers ? 1u : workers), callback_(callback), context_(ctx),
          workers_(workers ? workers : 1u) {
        if (callback_) return;
        threads_.reserve(workers_ - 1u);
        for (uint32_t i = 1; i < workers_; ++i) {
            threads_.emplace_back([this, id = static_cast<size_t>(i)] {
                for (;;) {
                    gate_.arrive_and_wait();
                    if (!task_) return;
                    run(static_cast<uint32_t>(id));
                    gate_.arrive_and_wait();
                }
            });
        }
    }

    ~ParallelExecutor() {
        if (threads_.empty()) return;
        task_ = nullptr;
        gate_.arrive_and_wait();
        for (auto& thread : threads_) thread.join();
    }

    [[nodiscard]] uint32_t workers() const noexcept { return workers_; }
    [[nodiscard]] lynx_exec_t exec(Bytes ws = {}, const lynx_integrity_t* auth = nullptr,
                                   lynx_diag_t* diag = nullptr) & noexcept {
        return lynx::exec(ws, workers_, callback_ ? callback_ : dispatch,
                          callback_ ? context_ : this, auth, diag);
    }
};

// Move-only lifecycle handles. Placement factories borrow the caller's
// aligned arena. It must remain alive and unmoved through reset/destruction.
class Plan {
    std::unique_ptr<lynx_plan_t, Drop<lynx_plan_t, lynx_plan_destroy>> handle_;

public:
    [[nodiscard]] lynx_plan_t* get() const noexcept { return handle_.get(); }
    explicit operator bool() const noexcept { return get() != nullptr; }
    void reset() noexcept { handle_.reset(); }

    [[nodiscard]] LynxResult create(const lynx_config_t& cfg, lynx_isa_t isa = LYNX_ISA_AUTO) noexcept {
        lynx_plan_t* p = nullptr;
        const auto rc = lynx_plan_create(&cfg, isa, &p);
        if (rc == LYNX_SUCCESS) handle_.reset(p);
        return rc;
    }
    [[nodiscard]] LynxResult from_wire(const lynx_wire_t& wire, lynx_isa_t isa = LYNX_ISA_AUTO) noexcept {
        lynx_plan_t* p = nullptr;
        const auto rc = lynx_plan_from_wire(&wire, isa, &p);
        if (rc == LYNX_SUCCESS) handle_.reset(p);
        return rc;
    }
    [[nodiscard]] LynxResult init(const lynx_config_t& cfg, Bytes arena, lynx_isa_t isa = LYNX_ISA_AUTO) noexcept {
        if (handle_) return LYNX_BAD_STATE;
        lynx_plan_t* p = nullptr;
        const auto rc = lynx_plan_init(&cfg, isa, arena.data(), arena.size(), &p);
        if (rc == LYNX_SUCCESS) handle_.reset(p);
        return rc;
    }
    [[nodiscard]] LynxResult init_from_wire(const lynx_wire_t& wire, Bytes arena,
                                            lynx_isa_t isa = LYNX_ISA_AUTO) noexcept {
        if (handle_) return LYNX_BAD_STATE;
        lynx_plan_t* p = nullptr;
        const auto rc = lynx_plan_init_from_wire(&wire, isa, arena.data(), arena.size(), &p);
        if (rc == LYNX_SUCCESS) handle_.reset(p);
        return rc;
    }
};

class Schedule {
    std::unique_ptr<lynx_schedule_t, Drop<lynx_schedule_t, lynx_schedule_destroy>> handle_;

public:
    [[nodiscard]] lynx_schedule_t* get() const noexcept { return handle_.get(); }
    explicit operator bool() const noexcept { return get() != nullptr; }
    void reset() noexcept { handle_.reset(); }

    [[nodiscard]] LynxResult create(const Plan& plan, const lynx_repair_request_t& req,
                                    const lynx_io_policy_t* io = nullptr) noexcept {
        lynx_schedule_t* s = nullptr;
        const auto rc = lynx_schedule_create(plan.get(), &req, io, &s);
        if (rc == LYNX_SUCCESS) handle_.reset(s);
        return rc;
    }
    [[nodiscard]] LynxResult init(const Plan& plan, const lynx_repair_request_t& req,
                                  Bytes storage, Bytes scratch, const lynx_io_policy_t* io = nullptr) noexcept {
        if (handle_) return LYNX_BAD_STATE;
        lynx_schedule_t* s = nullptr;
        const auto rc = lynx_prepare_repair(plan.get(), &req, io, storage.data(), storage.size(),
                                            scratch.data(), scratch.size(), &s);
        if (rc == LYNX_SUCCESS) handle_.reset(s);
        return rc;
    }
    [[nodiscard]] LynxResult rebind(const Plan& plan, const Schedule& src, const lynx_io_policy_t* io,
                                    Bytes storage, Bytes scratch) noexcept {
        if (handle_) return LYNX_BAD_STATE;
        lynx_schedule_t* s = nullptr;
        const auto rc = lynx_rebind_io(plan.get(), src.get(), io, storage.data(), storage.size(),
                                       scratch.data(), scratch.size(), &s);
        if (rc == LYNX_SUCCESS) handle_.reset(s);
        return rc;
    }
    [[nodiscard]] LynxResult info(lynx_schedule_info_t& out) const& noexcept {
        return lynx_schedule_info(get(), &out);
    }
    LynxResult info(lynx_schedule_info_t&) const&& = delete;
    [[nodiscard]] LynxResult repair_into(const Plan& plan, const lynx_in_t& in, const lynx_out_t& out,
                                         const lynx_exec_t& x) const noexcept {
        return lynx_repair_from_slices(plan.get(), get(), &in, &out, &x);
    }
    [[nodiscard]] LynxResult repair_into(const Plan& plan, const lynx_flat_io_t& io,
                                         const lynx_exec_t& x) const noexcept {
        return lynx_repair_flat(plan.get(), get(), &io, x.workspace.data, x.workspace.bytes, &x);
    }
};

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
    lynx_in_t in{};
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
    lynx_out_t out{};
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
    lynx_wire_t&   out_wire) noexcept {
    lynx_wire_t tmp{};
    const LynxResult rc = lynx_wire_pack(&hdr, &tmp);
    if (rc == LYNX_SUCCESS) {
        out_wire = tmp;
    }
    return rc;
}

[[nodiscard]] inline LynxResult wire_unpack(
    const lynx_wire_t& wire,
    lynx_wire_header_t&           out_hdr) noexcept {
    lynx_wire_header_t tmp{};
    const LynxResult rc = lynx_wire_unpack(&wire, &tmp);
    if (rc == LYNX_SUCCESS) {
        out_hdr = tmp;
    }
    return rc;
}

[[nodiscard]] inline LynxResult describe(const lynx_config_t& cfg, lynx_info_t& info,
                                         lynx_isa_t isa = LYNX_ISA_AUTO) noexcept {
    return lynx_describe(&cfg, isa, &info);
}
[[nodiscard]] inline LynxResult inspect_wire(const lynx_wire_t& wire, lynx_info_t& info,
                                             lynx_isa_t isa = LYNX_ISA_AUTO) noexcept {
    return lynx_inspect_wire(&wire, isa, &info);
}

[[nodiscard]] inline LynxResult recommend_profile(
    const lynx_config_t&   requested,
    const lynx_workload_t& workload,
    lynx_config_t&         out_cfg) noexcept {
    lynx_config_t tmp{};
    const LynxResult rc = lynx_recommend_profile(&requested, &workload, &tmp);
    if (rc == LYNX_SUCCESS) {
        out_cfg = tmp;
    }
    return rc;
}

[[nodiscard]] inline LynxResult plan_info(
    const Plan&  plan,
    lynx_info_t& out_info) noexcept {
    lynx_info_t tmp{};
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
    lynx_node_info_t tmp{};
    const LynxResult rc = lynx_node_info(plan.get(), node_index, &tmp);
    if (rc == LYNX_SUCCESS) {
        out_info = tmp;
    }
    return rc;
}

[[nodiscard]] inline LynxResult requirements(
    const Plan&      plan,
    LynxOperation    op,
    const Schedule*  schedule,
    const lynx_ec_request_t* ec,
    uint32_t         workers,
    std::size_t      descriptors,
    lynx_need_t&     out_need) noexcept {
    lynx_need_t tmp{};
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
[[nodiscard]] inline LynxResult encode(
    const Plan&        plan,
    const lynx_in_t&   in,
    const lynx_out_t&  out,
    const lynx_exec_t& x) noexcept {
    return lynx_encode(plan.get(), &in, &out, &x);
}

[[nodiscard]] inline LynxResult verify(
    const Plan&        plan,
    const lynx_in_t&   in,
    const lynx_exec_t& x) noexcept {
    return lynx_verify(plan.get(), &in, &x);
}

[[nodiscard]] inline LynxResult locate(
    const Plan&          plan,
    const lynx_ec_request_t&     ec,
    const lynx_in_t&     in,
    lynx_ec_result_t& out_report,
    const lynx_exec_t&   x) noexcept {
    return lynx_locate(plan.get(), &ec, &in, &out_report, &x);
}

[[nodiscard]] inline LynxResult correct(
    const Plan&          plan,
    const lynx_ec_request_t&     ec,
    const lynx_out_t&    nodes,
    lynx_ec_result_t& out_report,
    const lynx_exec_t&   x) noexcept {
    return lynx_correct_views(plan.get(), &ec, &nodes, &out_report, &x);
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


} // namespace lynx
#endif
