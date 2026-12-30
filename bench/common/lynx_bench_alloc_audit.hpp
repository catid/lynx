#ifndef LYNX_BENCH_ALLOC_AUDIT_HPP
#define LYNX_BENCH_ALLOC_AUDIT_HPP

#include <atomic>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>

#if defined(LYNX_BENCH_WRAP_ALLOC) && LYNX_BENCH_WRAP_ALLOC && defined(__linux__)
#if !defined(__ANDROID__) || (defined(__ANDROID_API__) && __ANDROID_API__ >= 28)
#define LYNX_BENCH_HAS_ALIGNED_ALLOC 1
#endif
#if !defined(__ANDROID__) || (defined(__ANDROID_API__) && __ANDROID_API__ >= 29)
#define LYNX_BENCH_HAS_REALLOCARRAY 1
#endif
#include <sys/mman.h>
#include <sys/types.h>
#endif

namespace lynx_bench {

struct AllocPositiveControl {
    bool hooks_compiled = false;
    uint64_t total_count = 0ULL;
    uint64_t malloc_count = 0ULL;
    uint64_t aligned_alloc_count = 0ULL;
    uint64_t aligned_new_count = 0ULL;
};

struct AllocWindowCounts {
    bool audit_enabled = false;
    uint64_t heap_allocs = 0ULL;
    uint64_t vm_syscalls = 0ULL;
    uint64_t cumulative_requested_bytes = 0ULL;
};

#if defined(LYNX_BENCH_DEFINE_ALLOC_WRAP_IMPL)

#if defined(LYNX_BENCH_WRAP_ALLOC) && LYNX_BENCH_WRAP_ALLOC && defined(__linux__)
namespace alloc_wrap_detail {
inline std::atomic<bool> g_track_active{false};
inline std::atomic<uint64_t> g_heap_alloc_count{0ULL};
inline std::atomic<uint64_t> g_vm_syscall_count{0ULL};
inline std::atomic<uint64_t> g_heap_cum_requested_bytes{0ULL};
inline std::atomic<uintptr_t> g_probe_sink{0U};

inline uint64_t saturating_mul_u64(size_t a, size_t b) noexcept {
    const uint64_t ua = static_cast<uint64_t>(a);
    const uint64_t ub = static_cast<uint64_t>(b);
    if (ua != 0ULL && ub > (UINT64_MAX / ua)) {
        return UINT64_MAX;
    }
    return ua * ub;
}

inline void record_alloc_bytes(uint64_t bytes) noexcept {
    if (g_track_active.load(std::memory_order_relaxed)) {
        g_heap_alloc_count.fetch_add(1ULL, std::memory_order_relaxed);
        uint64_t prev = g_heap_cum_requested_bytes.load(std::memory_order_relaxed);
        for (;;) {
            const uint64_t next = (bytes > UINT64_MAX - prev) ? UINT64_MAX : (prev + bytes);
            if (g_heap_cum_requested_bytes.compare_exchange_weak(prev, next, std::memory_order_relaxed)) {
                break;
            }
        }
    }
}
} // namespace alloc_wrap_detail

extern "C" {
void* __real_malloc(size_t sz);
void* __real_calloc(size_t n, size_t sz);
void* __real_realloc(void* p, size_t sz);
#if defined(LYNX_BENCH_HAS_REALLOCARRAY)
void* __real_reallocarray(void* p, size_t nmemb, size_t sz);
#endif
void __real_free(void* p);
int __real_posix_memalign(void** memptr, size_t alignment, size_t sz);
#if defined(LYNX_BENCH_HAS_ALIGNED_ALLOC)
void* __real_aligned_alloc(size_t alignment, size_t sz);
#endif
void* __real_memalign(size_t alignment, size_t sz);
#if !defined(__ANDROID__)
void* __real_valloc(size_t sz);
void* __real_pvalloc(size_t sz);
#endif
void* __real_mmap(void* addr, size_t len, int prot, int flags, int fd, off_t off);
int __real_munmap(void* addr, size_t len);
void* __real_mremap(void* old_addr, size_t old_sz, size_t new_sz, int flags, ...);
int __real_brk(void* addr);
void* __real_sbrk(intptr_t inc);

void* __wrap_malloc(size_t sz) {
    lynx_bench::alloc_wrap_detail::record_alloc_bytes(sz);
    return __real_malloc(sz);
}

void* __wrap_calloc(size_t n, size_t sz) {
    lynx_bench::alloc_wrap_detail::record_alloc_bytes(lynx_bench::alloc_wrap_detail::saturating_mul_u64(n, sz));
    return __real_calloc(n, sz);
}

void* __wrap_realloc(void* p, size_t sz) {
    lynx_bench::alloc_wrap_detail::record_alloc_bytes(static_cast<uint64_t>(sz));
    return __real_realloc(p, sz);
}

#if defined(LYNX_BENCH_HAS_REALLOCARRAY)
void* __wrap_reallocarray(void* p, size_t nmemb, size_t sz) {
    lynx_bench::alloc_wrap_detail::record_alloc_bytes(lynx_bench::alloc_wrap_detail::saturating_mul_u64(nmemb, sz));
    return __real_reallocarray(p, nmemb, sz);
}
#endif

void __wrap_free(void* p) {
    __real_free(p);
}

int __wrap_posix_memalign(void** memptr, size_t alignment, size_t sz) {
    lynx_bench::alloc_wrap_detail::record_alloc_bytes(sz);
    return __real_posix_memalign(memptr, alignment, sz);
}

#if defined(LYNX_BENCH_HAS_ALIGNED_ALLOC)
void* __wrap_aligned_alloc(size_t alignment, size_t sz) {
    lynx_bench::alloc_wrap_detail::record_alloc_bytes(sz);
    return __real_aligned_alloc(alignment, sz);
}
#endif

void* __wrap_memalign(size_t alignment, size_t sz) {
    lynx_bench::alloc_wrap_detail::record_alloc_bytes(sz);
    return __real_memalign(alignment, sz);
}

#if !defined(__ANDROID__)
void* __wrap_valloc(size_t sz) {
    lynx_bench::alloc_wrap_detail::record_alloc_bytes(sz);
    return __real_valloc(sz);
}

void* __wrap_pvalloc(size_t sz) {
    lynx_bench::alloc_wrap_detail::record_alloc_bytes(sz);
    return __real_pvalloc(sz);
}
#endif

// Match the target size_t encoding selected by cmake/alloc_wrap.cmake.
#if SIZE_MAX == UINT32_MAX
#define LYNX_NEW_SYMBOL(base, suffix) base##j##suffix
#else
#define LYNX_NEW_SYMBOL(base, suffix) base##m##suffix
#endif
#define LYNX_WRAP_NEW(base, suffix, params, args) \
    void* LYNX_NEW_SYMBOL(__real__##base, suffix) params; \
    void* LYNX_NEW_SYMBOL(__wrap__##base, suffix) params { \
        lynx_bench::alloc_wrap_detail::record_alloc_bytes(sz); \
        return LYNX_NEW_SYMBOL(__real__##base, suffix) args; \
    }

LYNX_WRAP_NEW(Znw, , (size_t sz), (sz))
LYNX_WRAP_NEW(Zna, , (size_t sz), (sz))
LYNX_WRAP_NEW(Znw, St11align_val_t, (size_t sz, size_t align), (sz, align))
LYNX_WRAP_NEW(Zna, St11align_val_t, (size_t sz, size_t align), (sz, align))
LYNX_WRAP_NEW(Znw, RKSt9nothrow_t, (size_t sz, const void* tag), (sz, tag))
LYNX_WRAP_NEW(Zna, RKSt9nothrow_t, (size_t sz, const void* tag), (sz, tag))
LYNX_WRAP_NEW(Znw, St11align_val_tRKSt9nothrow_t, (size_t sz, size_t align, const void* tag), (sz, align, tag))
LYNX_WRAP_NEW(Zna, St11align_val_tRKSt9nothrow_t, (size_t sz, size_t align, const void* tag), (sz, align, tag))
#undef LYNX_WRAP_NEW
#undef LYNX_NEW_SYMBOL

void* __wrap_mmap(void* addr, size_t len, int prot, int flags, int fd, off_t off) {
    if (lynx_bench::alloc_wrap_detail::g_track_active.load(std::memory_order_relaxed)) {
        lynx_bench::alloc_wrap_detail::g_vm_syscall_count.fetch_add(1ULL, std::memory_order_relaxed);
    }
    return __real_mmap(addr, len, prot, flags, fd, off);
}

int __wrap_munmap(void* addr, size_t len) {
    if (lynx_bench::alloc_wrap_detail::g_track_active.load(std::memory_order_relaxed)) {
        lynx_bench::alloc_wrap_detail::g_vm_syscall_count.fetch_add(1ULL, std::memory_order_relaxed);
    }
    return __real_munmap(addr, len);
}

void* __wrap_mremap(void* old_addr, size_t old_sz, size_t new_sz, int flags, ...) {
    if (lynx_bench::alloc_wrap_detail::g_track_active.load(std::memory_order_relaxed)) {
        lynx_bench::alloc_wrap_detail::g_vm_syscall_count.fetch_add(1ULL, std::memory_order_relaxed);
    }
#if defined(MREMAP_FIXED)
    if ((flags & MREMAP_FIXED) != 0) {
        va_list ap;
        va_start(ap, flags);
        void* new_addr = va_arg(ap, void*);
        va_end(ap);
        return __real_mremap(old_addr, old_sz, new_sz, flags, new_addr);
    }
#endif
    return __real_mremap(old_addr, old_sz, new_sz, flags);
}

int __wrap_brk(void* addr) {
    if (lynx_bench::alloc_wrap_detail::g_track_active.load(std::memory_order_relaxed)) {
        lynx_bench::alloc_wrap_detail::g_vm_syscall_count.fetch_add(1ULL, std::memory_order_relaxed);
    }
    return __real_brk(addr);
}

void* __wrap_sbrk(intptr_t inc) {
    if (lynx_bench::alloc_wrap_detail::g_track_active.load(std::memory_order_relaxed) && inc != 0) {
        lynx_bench::alloc_wrap_detail::g_vm_syscall_count.fetch_add(1ULL, std::memory_order_relaxed);
    }
    return __real_sbrk(inc);
}
} // extern "C"

inline AllocPositiveControl run_alloc_positive_control() noexcept {
    AllocPositiveControl out{};
    out.hooks_compiled = true;

    auto probe_once = [](auto&& alloc_fn, auto&& free_fn) -> uint64_t {
        alloc_wrap_detail::g_heap_alloc_count.store(0ULL, std::memory_order_relaxed);
        std::atomic_signal_fence(std::memory_order_seq_cst);
        alloc_wrap_detail::g_track_active.store(true, std::memory_order_release);
        std::atomic_signal_fence(std::memory_order_seq_cst);
        void* p = alloc_fn();
        alloc_wrap_detail::g_probe_sink.store(reinterpret_cast<uintptr_t>(p), std::memory_order_relaxed);
        std::atomic_signal_fence(std::memory_order_seq_cst);
        alloc_wrap_detail::g_track_active.store(false, std::memory_order_release);
        std::atomic_signal_fence(std::memory_order_seq_cst);
        const uint64_t cnt = alloc_wrap_detail::g_heap_alloc_count.load(std::memory_order_acquire);
        free_fn(p);
        return cnt;
    };

    using MallocFn = void* (*)(size_t);
    using AlignedNewFn = void* (*)(size_t, std::align_val_t);
    using FreeFn = void (*)(void*);
    using AlignedDelFn = void (*)(void*, std::align_val_t);
    MallocFn volatile fn_malloc = &std::malloc;
#if defined(LYNX_BENCH_HAS_ALIGNED_ALLOC)
    using AlignedAllocFn = void* (*)(size_t, size_t);
    AlignedAllocFn volatile fn_aligned_alloc = &::aligned_alloc;
#else
    using PosixMemalignFn = int (*)(void**, size_t, size_t);
    PosixMemalignFn volatile fn_posix_memalign = &::posix_memalign;
#endif
    AlignedNewFn volatile fn_aligned_new = static_cast<AlignedNewFn>(&::operator new);
    FreeFn volatile fn_free = &std::free;
    AlignedDelFn volatile fn_aligned_del = static_cast<AlignedDelFn>(&::operator delete);

    out.malloc_count = probe_once(
        [&]() { return fn_malloc(64U); },
        [&](void* p) { fn_free(p); });
    out.aligned_alloc_count = probe_once(
#if defined(LYNX_BENCH_HAS_ALIGNED_ALLOC)
        [&]() { return fn_aligned_alloc(64U, 128U); },
#else
        [&]() {
            void* p = nullptr;
            return fn_posix_memalign(&p, 64U, 128U) == 0 ? p : nullptr;
        },
#endif
        [&](void* p) { fn_free(p); });
    out.aligned_new_count = probe_once(
        [&]() { return fn_aligned_new(64U, std::align_val_t{64U}); },
        [&](void* p) { fn_aligned_del(p, std::align_val_t{64U}); });

    // Exact 1-hit-per-probe positive control (total_count == 3 strictly; > 3 indicates double-counting or leakage).
    if (out.malloc_count == 1ULL && out.aligned_alloc_count == 1ULL && out.aligned_new_count == 1ULL) {
        out.total_count = 3ULL;
    } else {
        out.total_count = 0ULL;
    }
    return out;
}

inline void alloc_audit_begin() noexcept {
    alloc_wrap_detail::g_heap_alloc_count.store(0ULL, std::memory_order_relaxed);
    alloc_wrap_detail::g_vm_syscall_count.store(0ULL, std::memory_order_relaxed);
    alloc_wrap_detail::g_heap_cum_requested_bytes.store(0ULL, std::memory_order_relaxed);
    std::atomic_signal_fence(std::memory_order_seq_cst);
    alloc_wrap_detail::g_track_active.store(true, std::memory_order_release);
    std::atomic_signal_fence(std::memory_order_seq_cst);
}

inline AllocWindowCounts alloc_audit_end() noexcept {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    alloc_wrap_detail::g_track_active.store(false, std::memory_order_release);
    std::atomic_signal_fence(std::memory_order_seq_cst);
    AllocWindowCounts out{};
    out.audit_enabled = true;
    out.heap_allocs = alloc_wrap_detail::g_heap_alloc_count.load(std::memory_order_acquire);
    out.vm_syscalls = alloc_wrap_detail::g_vm_syscall_count.load(std::memory_order_acquire);
    out.cumulative_requested_bytes = alloc_wrap_detail::g_heap_cum_requested_bytes.load(std::memory_order_acquire);
    return out;
}

#else

inline AllocPositiveControl run_alloc_positive_control() noexcept {
    return AllocPositiveControl{};
}

inline void alloc_audit_begin() noexcept {}

inline AllocWindowCounts alloc_audit_end() noexcept {
    return AllocWindowCounts{};
}

#endif
#endif // LYNX_BENCH_DEFINE_ALLOC_WRAP_IMPL

} // namespace lynx_bench

#undef LYNX_BENCH_HAS_REALLOCARRAY
#undef LYNX_BENCH_HAS_ALIGNED_ALLOC
#endif // LYNX_BENCH_ALLOC_AUDIT_HPP
