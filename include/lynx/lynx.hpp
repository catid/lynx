/* C++20 bindings for the Lynx v2 C ABI. */
#ifndef LYNX_HPP
#define LYNX_HPP

#include "lynx.h"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#define LYNX_UNDEF_NOMINMAX
#endif
#include <windows.h>
#include <process.h>
#ifdef LYNX_UNDEF_NOMINMAX
#undef NOMINMAX
#undef LYNX_UNDEF_NOMINMAX
#endif
#elif !defined(__wasm__) || defined(__wasm_atomics__)
#include <pthread.h>
#endif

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
inline lynx_config_t wide16(uint64_t bytes, LynxLayout layout = LYNX_LAYOUT_AUTO) noexcept {
    auto c = lynx_wide16(bytes);
    c.layout = layout;
    return c;
}
inline lynx_config_t wide16_diagonal(uint64_t bytes) noexcept { return lynx_wide16_diagonal(bytes); }
inline lynx_config_t lrc(lynx_profile_t profile, uint32_t k, uint32_t l, uint32_t r, uint64_t bytes,
                         LynxLayout layout = LYNX_LAYOUT_AUTO) noexcept {
    auto c = lynx_lrc(profile, k, l, r, bytes);
    c.layout = layout;
    return c;
}
inline lynx_config_t lrc_interleaved(lynx_profile_t profile, uint32_t k, uint32_t l, uint32_t r, uint64_t bytes) noexcept {
    return lynx_lrc_interleaved(profile, k, l, r, bytes);
}
[[nodiscard]] inline uint32_t lrc_logical_to_ring_slot(uint32_t k, uint32_t l, uint32_t r, uint32_t logical_node) noexcept {
    return lynx_lrc_logical_to_ring_slot(k, l, r, logical_node);
}
[[nodiscard]] inline uint32_t lrc_ring_slot_to_logical(uint32_t k, uint32_t l, uint32_t r, uint32_t ring_slot) noexcept {
    return lynx_lrc_ring_slot_to_logical(k, l, r, ring_slot);
}
[[nodiscard]] inline uint32_t flat_t16_logical_to_physical_slot(uint32_t logical_node, uint64_t stripe_id) noexcept {
    return lynx_flat_t16_logical_to_physical_slot(logical_node, stripe_id);
}
[[nodiscard]] inline uint32_t flat_t16_physical_to_logical_slot(uint32_t physical_slot, uint64_t stripe_id) noexcept {
    return lynx_flat_t16_physical_to_logical_slot(physical_slot, stripe_id);
}
[[nodiscard]] inline uint64_t flat_t16_diagonal_logical_to_physical_sector(
    uint32_t node, uint64_t total_sectors, uint32_t logical_plane, uint64_t plane_sector) noexcept {
    return lynx_flat_t16_diagonal_logical_to_physical_sector(node, total_sectors, logical_plane, plane_sector);
}
[[nodiscard]] inline uint32_t flat_t16_diagonal_physical_to_logical_sector(
    uint32_t node, uint64_t total_sectors, uint64_t physical_sector, uint64_t* out_plane_sector = nullptr) noexcept {
    return lynx_flat_t16_diagonal_physical_to_logical_sector(node, total_sectors, physical_sector, out_plane_sector);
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

// Create once outside the data path. The calling thread participates as
// worker zero. A supplied callback uses the caller's executor exclusively.
// Use one executor per concurrent operation. Its execution views borrow it.
class ParallelExecutor {
#if defined(__wasm__) && !defined(__wasm_atomics__)
    // A single-threaded reactor can still borrow a host executor.
    LynxParallelForFn callback_ = nullptr;
    void* context_ = nullptr;
    uint32_t workers_ = 0;
#else
#ifdef _WIN32
    using Thread = HANDLE;
    using Condition = CONDITION_VARIABLE;
    CRITICAL_SECTION dispatch_mutex_{}, mutex_{};
    bool init_sync() noexcept {
        if (!InitializeCriticalSectionEx(&dispatch_mutex_, 0, 0)) return false;
        if (!InitializeCriticalSectionEx(&mutex_, 0, 0)) {
            DeleteCriticalSection(&dispatch_mutex_);
            return false;
        }
        InitializeConditionVariable(&start_);
        InitializeConditionVariable(&done_);
        return true;
    }
    void destroy_sync() noexcept {
        DeleteCriticalSection(&mutex_);
        DeleteCriticalSection(&dispatch_mutex_);
    }
    void lock_dispatch() noexcept { EnterCriticalSection(&dispatch_mutex_); }
    void unlock_dispatch() noexcept { LeaveCriticalSection(&dispatch_mutex_); }
    void lock() noexcept { EnterCriticalSection(&mutex_); }
    void unlock() noexcept { LeaveCriticalSection(&mutex_); }
    void wait(Condition& cv) noexcept { SleepConditionVariableCS(&cv, &mutex_, INFINITE); }
    void wake_workers() noexcept { WakeAllConditionVariable(&start_); }
    void wake_caller() noexcept { WakeConditionVariable(&done_); }
    static unsigned __stdcall entry(void* ctx) noexcept {
        work(*static_cast<Worker*>(ctx));
        return 0;
    }
    static bool spawn(Thread& thread, void* ctx) noexcept {
        thread = reinterpret_cast<HANDLE>(_beginthreadex(nullptr, 0, entry, ctx, 0, nullptr));
        return thread != nullptr;
    }
    static void join(Thread thread) noexcept {
        WaitForSingleObject(thread, INFINITE);
        CloseHandle(thread);
    }
#else
    using Thread = pthread_t;
    using Condition = pthread_cond_t;
    pthread_mutex_t dispatch_mutex_{}, mutex_{};
    bool init_sync() noexcept {
        if (pthread_mutex_init(&dispatch_mutex_, nullptr)) return false;
        if (!pthread_mutex_init(&mutex_, nullptr)) {
            if (!pthread_cond_init(&start_, nullptr)) {
                if (!pthread_cond_init(&done_, nullptr)) return true;
                pthread_cond_destroy(&start_);
            }
            pthread_mutex_destroy(&mutex_);
        }
        pthread_mutex_destroy(&dispatch_mutex_);
        return false;
    }
    void destroy_sync() noexcept {
        pthread_cond_destroy(&done_);
        pthread_cond_destroy(&start_);
        pthread_mutex_destroy(&mutex_);
        pthread_mutex_destroy(&dispatch_mutex_);
    }
    void lock_dispatch() noexcept { pthread_mutex_lock(&dispatch_mutex_); }
    void unlock_dispatch() noexcept { pthread_mutex_unlock(&dispatch_mutex_); }
    void lock() noexcept { pthread_mutex_lock(&mutex_); }
    void unlock() noexcept { pthread_mutex_unlock(&mutex_); }
    void wait(Condition& cv) noexcept { pthread_cond_wait(&cv, &mutex_); }
    void wake_workers() noexcept { pthread_cond_broadcast(&start_); }
    void wake_caller() noexcept { pthread_cond_signal(&done_); }
    static void* entry(void* ctx) noexcept {
        work(*static_cast<Worker*>(ctx));
        return nullptr;
    }
    static bool spawn(Thread& thread, void* ctx) noexcept {
        return pthread_create(&thread, nullptr, entry, ctx) == 0;
    }
    static void join(Thread thread) noexcept { pthread_join(thread, nullptr); }
#endif

    struct Worker {
        ParallelExecutor* pool;
        Thread thread;
        size_t slot;
    };
    Condition start_{}, done_{};
    std::unique_ptr<Worker[]> threads_;
    LynxParallelForFn callback_ = nullptr;
    void* context_ = nullptr;
    LynxTaskFn task_ = nullptr;
    void* arg_ = nullptr;
    size_t count_ = 0;
    uint64_t epoch_ = 0;
    uint32_t workers_ = 0;
    uint32_t active_ = 0;
    uint32_t pending_ = 0;
    uint32_t stop_ = 0;

    // Partition by logical worker ID. A physical slot can own several IDs
    // when a caller raises the worker count on a borrowed execution view.
    void run_slot(uint32_t slot) noexcept {
        const auto chunk = count_ / active_;
        const auto extra = count_ % active_;
        for (uint32_t id = slot; id < active_; id += workers_) {
            const auto begin = chunk * id + (id < extra ? id : extra);
            const auto end = begin + chunk + (id < extra ? 1u : 0u);
            if (end > begin) task_(arg_, id, begin, end);
        }
    }

    static void work(Worker& worker) noexcept {
        auto& pool = *worker.pool;
        uint64_t seen = 0;
        pool.lock();
        for (;;) {
            while (!pool.stop_ && seen == pool.epoch_) pool.wait(pool.start_);
            if (pool.stop_) break;
            seen = pool.epoch_;
            pool.unlock();
            pool.run_slot(static_cast<uint32_t>(worker.slot));
            pool.lock();
            if (--pool.pending_ == 0u) pool.wake_caller();
        }
        pool.unlock();
    }

    static void LYNX_CALL dispatch(void* ctx, uint32_t workers, size_t count,
                                   LynxTaskFn task, void* arg) noexcept {
        if (!task || count == 0u) return;
        if (!ctx || workers <= 1u || count <= 1u) {
            task(arg, 0u, 0u, count);
            return;
        }
        auto& pool = *static_cast<ParallelExecutor*>(ctx);
        if (pool.workers_ <= 1u) {
            task(arg, 0u, 0u, count);
            return;
        }
        pool.lock_dispatch();
        pool.lock();
        pool.task_ = task;
        pool.arg_ = arg;
        pool.active_ = workers;
        pool.count_ = count;
        pool.pending_ = pool.workers_ - 1u;
        ++pool.epoch_;
        pool.wake_workers();
        pool.unlock();
        pool.run_slot(0u);
        pool.lock();
        while (pool.pending_) pool.wait(pool.done_);
        pool.task_ = nullptr;
        pool.arg_ = nullptr;
        pool.unlock();
        pool.unlock_dispatch();
    }

    void shutdown(uint32_t created) noexcept {
        lock();
        stop_ = 1u;
        wake_workers();
        unlock();
        for (uint32_t i = 0; i < created; ++i) join(threads_[i].thread);
        destroy_sync();
        threads_.reset();
        stop_ = 0u;
        workers_ = 0u;
    }
#endif

public:
    ParallelExecutor() noexcept = default;
    ParallelExecutor(const ParallelExecutor&) = delete;
    ParallelExecutor& operator=(const ParallelExecutor&) = delete;
#if !defined(__wasm__) || defined(__wasm_atomics__)
    ~ParallelExecutor() noexcept {
        if (threads_) shutdown(workers_ - 1u);
    }
#endif

    [[nodiscard]] static LynxResult create(uint32_t workers, ParallelExecutor& out) noexcept {
        return create(workers, out, nullptr, nullptr);
    }

    [[nodiscard]] static LynxResult create(uint32_t workers, ParallelExecutor& out,
                                           LynxParallelForFn callback, void* ctx) noexcept {
        if (!workers || workers > LYNX_MAX_WORKERS) return LYNX_INVALID_ARGUMENT;
        if (out.workers_) return LYNX_BAD_STATE;
        if (workers > 1u && !callback) {
#if defined(__wasm__) && !defined(__wasm_atomics__)
            return LYNX_PLATFORM_UNSUPPORTED;
#else
            std::unique_ptr<Worker[]> threads(new (std::nothrow) Worker[workers - 1u]);
            if (!threads || !out.init_sync()) return LYNX_OUT_OF_MEMORY;
            out.threads_ = std::move(threads);
            for (uint32_t i = 0; i < workers - 1u; ++i) {
                auto& worker = out.threads_[i];
                worker.pool = &out;
                worker.slot = i + 1u;
                if (!spawn(worker.thread, &worker)) {
                    out.shutdown(i);
                    return LYNX_OUT_OF_MEMORY;
                }
            }
#endif
        }
        out.workers_ = workers;
        out.callback_ = callback;
        out.context_ = ctx;
        return LYNX_SUCCESS;
    }

    [[nodiscard]] uint32_t workers() const noexcept { return workers_; }
    [[nodiscard]] lynx_exec_t exec(Bytes ws = {}, const lynx_integrity_t* auth = nullptr,
                                   lynx_diag_t* diag = nullptr) & noexcept {
#if defined(__wasm__) && !defined(__wasm_atomics__)
        return lynx::exec(ws, workers_, callback_, context_, auth, diag);
#else
        return lynx::exec(ws, workers_, callback_ ? callback_ : dispatch,
                          callback_ ? context_ : this, auth, diag);
#endif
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

[[nodiscard]] inline LynxResult recommend_profile(
    const lynx_config_t& requested,
    lynx_config_t&       out_cfg) noexcept {
    lynx_config_t tmp{};
    const LynxResult rc = lynx_recommend_profile(&requested, nullptr, &tmp);
    if (rc == LYNX_SUCCESS) {
        out_cfg = tmp;
    }
    return rc;
}

[[nodiscard]] inline LynxResult round_shard_bytes(
    const lynx_config_t& cfg,
    uint64_t             requested_bytes,
    uint64_t&            out_rounded_bytes) noexcept {
    uint64_t tmp = 0u;
    const LynxResult rc = lynx_round_shard_bytes(&cfg, requested_bytes, &tmp);
    if (rc == LYNX_SUCCESS) {
        out_rounded_bytes = tmp;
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

[[nodiscard]] inline LynxResult plane_info(
    const Plan&          plan,
    uint32_t             node_index,
    uint32_t             logical_plane,
    lynx_plane_extent_t& out_extent) noexcept {
    lynx_plane_extent_t tmp{};
    const LynxResult rc = lynx_plane_info(plan.get(), node_index, logical_plane, &tmp);
    if (rc == LYNX_SUCCESS) {
        out_extent = tmp;
    }
    return rc;
}

[[nodiscard]] inline LynxResult repair_sizes(
    const Plan&                  plan,
    const lynx_repair_request_t& req,
    const lynx_io_policy_t*      io,
    lynx_repair_sizes_t&         out_sizes) noexcept {
    lynx_repair_sizes_t tmp{};
    const LynxResult rc = lynx_repair_sizes(plan.get(), &req, io, &tmp);
    if (rc == LYNX_SUCCESS) {
        out_sizes = tmp;
    }
    return rc;
}

[[nodiscard]] inline LynxResult rebind_sizes(
    const Plan&             plan,
    const Schedule&         src,
    const lynx_io_policy_t* io,
    lynx_repair_sizes_t&    out_sizes) noexcept {
    lynx_repair_sizes_t tmp{};
    const LynxResult rc = lynx_rebind_sizes(plan.get(), src.get(), io, &tmp);
    if (rc == LYNX_SUCCESS) {
        out_sizes = tmp;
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

[[nodiscard]] inline LynxResult encode_shards(
    const Plan&                   plan,
    std::span<const void* const>  data_shards,
    std::span<void* const>        parity_shards,
    const lynx_exec_t&            x) noexcept {
    lynx_info_t info{};
    const LynxResult irc = lynx_plan_info(plan.get(), &info);
    if (irc != LYNX_SUCCESS) {
        return irc;
    }
    lynx_wire_header_t hdr{};
    const LynxResult wrc = lynx_wire_unpack(&info.wire, &hdr);
    if (wrc != LYNX_SUCCESS) {
        return wrc;
    }
    if (hdr.k > info.n ||
        data_shards.size() != static_cast<std::size_t>(hdr.k) ||
        parity_shards.size() != static_cast<std::size_t>(info.n - hdr.k)) {
        return LYNX_INVALID_SIZE;
    }
    return lynx_encode_shards(
        plan.get(),
        span_ptr(data_shards),
        span_ptr(parity_shards),
        x.workspace.data,
        x.workspace.bytes,
        &x);
}

[[nodiscard]] inline LynxResult verify_shards(
    const Plan&                  plan,
    std::span<const void* const> shards,
    const lynx_exec_t&           x) noexcept {
    lynx_info_t info{};
    const LynxResult irc = lynx_plan_info(plan.get(), &info);
    if (irc != LYNX_SUCCESS) {
        return irc;
    }
    if (shards.size() != info.n) {
        return LYNX_INVALID_SIZE;
    }
    return lynx_verify_shards(
        plan.get(),
        span_ptr(shards),
        x.workspace.data,
        x.workspace.bytes,
        &x);
}

[[nodiscard]] inline LynxResult recover_erasures(
    const Plan&            plan,
    const lynx_mask_t&     erased,
    std::span<void* const> shards,
    const lynx_exec_t&     x) noexcept {
    lynx_info_t info{};
    const LynxResult irc = lynx_plan_info(plan.get(), &info);
    if (irc != LYNX_SUCCESS) {
        return irc;
    }
    if (shards.size() != info.n) {
        return LYNX_INVALID_SIZE;
    }
    return lynx_recover_erasures(
        plan.get(),
        erased,
        span_ptr(shards),
        x.workspace.data,
        x.workspace.bytes,
        &x);
}

[[nodiscard]] inline LynxResult correct_errors(
    const Plan&              plan,
    const lynx_ec_request_t& ec,
    std::span<void* const>   shards,
    lynx_ec_result_t&        out_report,
    const lynx_exec_t&       x) noexcept {
    lynx_info_t info{};
    const LynxResult irc = lynx_plan_info(plan.get(), &info);
    if (irc != LYNX_SUCCESS) {
        return irc;
    }
    if (shards.size() != info.n) {
        return LYNX_INVALID_SIZE;
    }
    return lynx_correct_errors(
        plan.get(),
        &ec,
        span_ptr(shards),
        x.workspace.data,
        x.workspace.bytes,
        &out_report,
        &x);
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
