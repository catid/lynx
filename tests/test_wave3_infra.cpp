/*
 * test_wave3_infra.cpp — Wave-3 Lynx Universal Infrastructure Verification Suite
 *
 * Verifies:
 *   1. LX-308: LRC308 Orbit-1B distance-6 (d = 6) early forged-digest rejection
 *      (w + 3 < 6 => 1-SHA terminal LYNX_INTEGRITY_FAILURE, 0 B mutated),
 *      exact weight-6 codeword collision disambiguation (w = 3 first candidate
 *      rejected by SHA-256, second w = 3 candidate healed!), and ~20x LRC_OP_ENCODE
 *      workspace reduction (20.5 MiB -> ~1.05 MiB at S = 1 MiB).
 *   2. LX-3: Multi-buffer SIMD SHA-256 (16-lane AVX-512, 8-lane AVX2, 4-lane
 *      SSSE3/NEON, 1-lane SCALAR) bit-exact differential equivalence across
 *      batch sizes, % 64 padding boundaries, and VTC preimage invariance.
 *   3. LX-MT: Caller-scheduled strip-parallel execution via lynx_exec_t::parallel_for
 *      across all 3 code families (Public C11 API + all 29 Arena contenders),
 *      verifying 1T == 4T == 8T (real pthread pool + adversarial reverse-tile
 *      scheduler) bit-exactness, VTC atomicity, and 23-symbol -Wl,--wrap
 *      hot_alloc == 0.
 */

#define LYNX_BENCH_DEFINE_ALLOC_WRAP_IMPL 1
#include "../bench/common/lynx_bench_alloc_audit.hpp"

#include "lynx/lynx.h"

#include "core/lynx_internal.hpp"
#include "integrity/lynx_sha256.hpp"
#include "profiles/clay/clay_engine.hpp"
#include "profiles/clay/clay_reference.hpp"
#include "profiles/cyclic/cyclic_engine.hpp"
#include "profiles/cyclic/cyclic_simd_internal.hpp"
#include "profiles/lrc/lrc_arena.hpp"
#include "profiles/lrc/lrc_internal.hpp"

#if (defined(LYNX_SANITIZERS_ACTIVE) && LYNX_SANITIZERS_ACTIVE) || \
    defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define LYNX_HAS_ACTIVE_SANITIZER 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || \
    __has_feature(memory_sanitizer) || __has_feature(undefined_behavior_sanitizer)
#define LYNX_HAS_ACTIVE_SANITIZER 1
#else
#define LYNX_HAS_ACTIVE_SANITIZER 0
#endif
#else
#define LYNX_HAS_ACTIVE_SANITIZER 0
#endif

#if defined(__linux__) && !LYNX_HAS_ACTIVE_SANITIZER
#if !defined(LYNX_BENCH_WRAP_ALLOC) || (LYNX_BENCH_WRAP_ALLOC != 1)
#error "Linux non-sanitizer builds of test_wave3_infra MUST enable LYNX_BENCH_WRAP_ALLOC=1"
#endif
#endif

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <climits>
#include <pthread.h>
#endif

namespace {

int g_failures = 0;
uint64_t g_assertions = 0ULL;

#define CHECK_TRUE(cond, msg)                                                      \
    do {                                                                           \
        ++g_assertions;                                                            \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n",                        \
                         __FILE__, __LINE__, (msg), #cond);                        \
            ++g_failures;                                                          \
            return false;                                                          \
        }                                                                          \
    } while (0)

template <typename T>
T init_abi() noexcept {
    T s{};
    s.struct_size = static_cast<uint32_t>(sizeof(T));
    return s;
}

struct AlignedBuf {
    uint8_t* ptr = nullptr;
    std::size_t bytes = 0u;

    AlignedBuf() = default;
    explicit AlignedBuf(std::size_t n, uint8_t fill = 0u) {
        alloc(n, fill);
    }
    ~AlignedBuf() {
        reset();
    }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
        o.ptr = nullptr;
        o.bytes = 0u;
    }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            bytes = o.bytes;
            o.ptr = nullptr;
            o.bytes = 0u;
        }
        return *this;
    }

    void reset() noexcept {
        if (ptr != nullptr) {
            lynx_free_aligned(ptr);
            ptr = nullptr;
            bytes = 0u;
        }
    }

    bool alloc(std::size_t n, uint8_t fill = 0u) noexcept {
        reset();
        const std::size_t cap = (n == 0u) ? 64u : ((n + 63u) & ~std::size_t{63u});
        ptr = static_cast<uint8_t*>(lynx_alloc_aligned(cap));
        if (ptr == nullptr) {
            return false;
        }
        bytes = n;
        std::memset(ptr, fill, cap);
        return true;
    }
};

uint64_t splitmix64(uint64_t* state) noexcept {
    uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30u)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27u)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31u);
}

void fill_prng(uint8_t* dst, std::size_t len, uint64_t seed) noexcept {
    uint64_t st = seed;
    std::size_t i = 0u;
    while (i + 8u <= len) {
        const uint64_t v = splitmix64(&st);
        std::memcpy(dst + i, &v, 8u);
        i += 8u;
    }
    if (i < len) {
        const uint64_t v = splitmix64(&st);
        std::memcpy(dst + i, &v, len - i);
    }
}

bool check_zero_hot_alloc(const lynx_bench::AllocWindowCounts& wc, const char* label) noexcept {
    if (!wc.audit_enabled) {
#if defined(LYNX_BENCH_WRAP_ALLOC) && (LYNX_BENCH_WRAP_ALLOC == 1) && defined(__linux__)
        std::fprintf(stderr,
                     "[FAIL] alloc_audit disabled despite LYNX_BENCH_WRAP_ALLOC=1 in %s\n",
                     label);
        ++g_failures;
        return false;
#else
        return true;
#endif
    }
    if (wc.heap_allocs != 0ULL || wc.vm_syscalls != 0ULL || wc.cumulative_requested_bytes != 0ULL) {
        std::fprintf(stderr,
                     "[FAIL] hot_alloc != 0 in %s: heap_allocs=%llu vm_syscalls=%llu bytes=%llu\n",
                     label,
                     static_cast<unsigned long long>(wc.heap_allocs),
                     static_cast<unsigned long long>(wc.vm_syscalls),
                     static_cast<unsigned long long>(wc.cumulative_requested_bytes));
        ++g_failures;
        return false;
    }
    ++g_assertions;
    return true;
}

/* ========================================================================== */
/* Reusable Zero-Hot-Alloc Thread Pool + Adversarial Reverse Scheduler        */
/* ========================================================================== */

class FixedThreadPool {
public:
    explicit FixedThreadPool(uint32_t num_threads) : workers_(num_threads) {
        threads_.reserve(num_threads > 1u ? (num_threads - 1u) : 0u);
        for (uint32_t w = 1u; w < num_threads; ++w) {
            threads_.emplace_back([this, w]() { worker_loop(w); });
        }
    }

    ~FixedThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_start_.notify_all();
        for (auto& t : threads_) {
            if (t.joinable()) {
                t.join();
            }
        }
    }

    static void LYNX_CALL parallel_for_cb(
        void*      pool_ctx,
        uint32_t   workers,
        size_t     count,
        LynxTaskFn task,
        void*      task_arg) noexcept {
        auto* self = static_cast<FixedThreadPool*>(pool_ctx);
        self->dispatch(workers, count, task, task_arg);
    }

    lynx_exec_t make_exec(void* ws, std::size_t ws_bytes, const lynx_integrity_t* auth = nullptr) noexcept {
        lynx_exec_t ex  = init_abi<lynx_exec_t>();
        ex.workers      = workers_;
        ex.workspace    = {ws, ws_bytes};
        ex.parallel_for = (workers_ > 1u) ? &FixedThreadPool::parallel_for_cb : nullptr;
        ex.ctx          = (workers_ > 1u) ? static_cast<void*>(this) : nullptr;
        ex.auth         = auth;
        return ex;
    }

private:
    void dispatch(uint32_t req_workers, size_t count, LynxTaskFn task, void* task_arg) noexcept {
        if (count == 0u || task == nullptr) {
            return;
        }
        uint32_t cap = (req_workers < workers_) ? req_workers : workers_;
        if (cap == 0u) cap = 1u;
        const uint32_t active = (static_cast<size_t>(cap) < count)
                                    ? cap
                                    : static_cast<uint32_t>(count);
        if (active <= 1u) {
            task(task_arg, 0u, 0u, count);
            return;
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_count_     = count;
            cur_active_    = active;
            cur_task_      = task;
            cur_task_arg_  = task_arg;
            pending_done_  = active - 1u;
            ++epoch_;
        }
        cv_start_.notify_all();

        run_slice(0u, count, active, task, task_arg);

        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this]() { return pending_done_ == 0u; });
        cur_task_arg_ = nullptr;
        cur_task_     = nullptr;
    }

    static void run_slice(
        uint32_t   w,
        size_t     count,
        uint32_t   active,
        LynxTaskFn task,
        void*      task_arg) noexcept {
        const size_t i_begin = (static_cast<size_t>(w) * count) / active;
        const size_t i_end   = (static_cast<size_t>(w + 1u) * count) / active;
        if (i_begin < i_end) {
            task(task_arg, w, i_begin, i_end);
        }
    }

    void worker_loop(uint32_t w) noexcept {
        uint64_t seen_epoch = 0ULL;
        for (;;) {
            size_t     count = 0u;
            uint32_t   active = 1u;
            LynxTaskFn task = nullptr;
            void*      arg = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [this, seen_epoch]() { return stop_ || epoch_ != seen_epoch; });
                if (stop_) {
                    return;
                }
                seen_epoch = epoch_;
                count      = cur_count_;
                active     = cur_active_;
                task       = cur_task_;
                arg        = cur_task_arg_;
            }
            if (w < active) {
                run_slice(w, count, active, task, arg);
                std::lock_guard<std::mutex> lk(mu_);
                if (--pending_done_ == 0u) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    uint32_t                 workers_ = 1u;
    std::vector<std::thread> threads_;
    std::mutex               mu_;
    std::condition_variable  cv_start_;
    std::condition_variable  cv_done_;
    bool                     stop_ = false;
    uint64_t                 epoch_ = 0ULL;
    size_t                   cur_count_ = 0u;
    uint32_t                 cur_active_ = 1u;
    LynxTaskFn               cur_task_ = nullptr;
    void*                    cur_task_arg_ = nullptr;
    uint32_t                 pending_done_ = 0u;
};

/* Adversarial reverse-order 1-item-per-call scheduler (validates tile independence & worker ID bounds). */
struct ReverseAdversarialPool {
    uint32_t workers = 4u;

    static void LYNX_CALL parallel_for_cb(
        void*      /*pool_ctx*/,
        uint32_t   req_workers,
        size_t     count,
        LynxTaskFn task,
        void*      task_arg) noexcept {
        const uint32_t w_cap = (req_workers > 0u) ? req_workers : 1u;
        for (size_t idx = count; idx > 0u; --idx) {
            const size_t t = idx - 1u;
            const uint32_t w = static_cast<uint32_t>((count - 1u - t) % w_cap);
            task(task_arg, w, t, t + 1u);
        }
    }

    lynx_exec_t make_exec(void* ws, std::size_t ws_bytes, const lynx_integrity_t* auth = nullptr) noexcept {
        lynx_exec_t ex  = init_abi<lynx_exec_t>();
        ex.workers      = workers;
        ex.workspace    = {ws, ws_bytes};
        ex.parallel_for = &ReverseAdversarialPool::parallel_for_cb;
        ex.ctx          = static_cast<void*>(this);
        ex.auth         = auth;
        return ex;
    }
};

/* ========================================================================== */
/* 1. LX-308 Verification: Distance-6 Forged-Digest Early Exit & ~20x RAM     */
/* ========================================================================== */

bool find_lrc308_weight6_codeword(
    const lynx_internal::lrc::LrcPlan& plan,
    uint32_t                           out_nodes[6],
    uint8_t                            out_amps[6]) noexcept {
    using namespace lynx_internal::lrc;
    uint8_t H[6][22];
    std::memset(H, 0, sizeof(H));
    for (uint32_t d = 0u; d < 8u; ++d) H[0][d] = 1u;
    H[0][16] = 1u;
    for (uint32_t d = 8u; d < 16u; ++d) H[1][d] = 1u;
    H[1][17] = 1u;
    for (uint32_t j = 0u; j < 4u; ++j) {
        for (uint32_t d = 0u; d < 16u; ++d) {
            H[2u + j][d] = plan.c8[j][d];
        }
        H[2u + j][18u + j] = 1u;
    }

    const uint32_t cols[6] = {0u, 1u, 2u, 3u, 4u, 16u};
    uint8_t M[5][6];
    const uint32_t rows[5] = {0u, 2u, 3u, 4u, 5u};
    for (uint32_t r = 0u; r < 5u; ++r) {
        for (uint32_t c = 0u; c < 6u; ++c) {
            M[r][c] = H[rows[r]][cols[c]];
        }
    }

    for (uint32_t p = 0u; p < 5u; ++p) {
        uint32_t piv = p;
        while (piv < 5u && M[piv][p] == 0u) ++piv;
        if (piv == 5u) return false;
        if (piv != p) {
            for (uint32_t c = 0u; c < 6u; ++c) {
                const uint8_t tmp = M[p][c];
                M[p][c] = M[piv][c];
                M[piv][c] = tmp;
            }
        }
        const uint8_t inv = gf8_inv_s(M[p][p]);
        for (uint32_t c = p; c < 6u; ++c) {
            M[p][c] = gf8_mul_s(M[p][c], inv);
        }
        for (uint32_t r = 0u; r < 5u; ++r) {
            if (r != p && M[r][p] != 0u) {
                const uint8_t f = M[r][p];
                for (uint32_t c = p; c < 6u; ++c) {
                    M[r][c] ^= gf8_mul_s(f, M[p][c]);
                }
            }
        }
    }

    out_amps[5] = 1u;
    for (uint32_t p = 0u; p < 5u; ++p) {
        out_amps[p] = M[p][5];
        if (out_amps[p] == 0u) return false;
    }
    for (uint32_t c = 0u; c < 6u; ++c) {
        out_nodes[c] = cols[c];
    }
    for (uint32_t r = 0u; r < 6u; ++r) {
        uint8_t syn = 0u;
        for (uint32_t c = 0u; c < 6u; ++c) {
            syn ^= gf8_mul_s(H[r][out_nodes[c]], out_amps[c]);
        }
        if (syn != 0u) return false;
    }
    return true;
}

bool test_lx308() {
    using namespace lynx_internal::lrc;

    lynx_hash_t wh{};
    fill_prng(wh.bytes, sizeof(wh.bytes), 0x3080308ULL);

    LrcPlan p308{};
    LrcPlan p309{};
    CHECK_TRUE(lrc_plan_init(LRC_VAR_P308_H4_ORBIT, 16u, 2u, 4u, &wh, &p308) == LYNX_SUCCESS,
               "lrc_plan_init(308)");
    CHECK_TRUE(lrc_plan_init(LRC_VAR_P309_H4_SHIFT4, 16u, 2u, 4u, &wh, &p309) == LYNX_SUCCESS,
               "lrc_plan_init(309)");

    /* 1. Verify ~20x LRC_OP_ENCODE live workspace drop at S = 1 MiB (<= 1,048,704 B). */
    const std::size_t ws308_1m = lrc_workspace_bytes(&p308, LRC_OP_ENCODE, 1048576u);
    const std::size_t ws309_1m = lrc_workspace_bytes(&p309, LRC_OP_ENCODE, 1048576u);
    CHECK_TRUE(ws308_1m > 0u && ws308_1m <= 1048704u, "LRC308 1 MiB encode workspace <= ~1.05 MiB");
    CHECK_TRUE(ws309_1m > 0u && ws309_1m <= 1048704u, "LRC309 1 MiB encode workspace <= ~1.05 MiB");

    const auto* kt = &lynx_internal::active_kernel_table();

    /* Verify actual 1 MiB encode + verify succeeds inside reduced workspace with 0 hot alloc! */
    {
        const std::size_t S = 1048576u;
        std::vector<AlignedBuf> shards(22u);
        const uint8_t* d_ptrs[16];
        uint8_t* l_ptrs[2];
        uint8_t* g_ptrs[4];
        const uint8_t* all_ptrs[22];
        for (uint32_t i = 0u; i < 22u; ++i) {
            CHECK_TRUE(shards[i].alloc(S), "alloc 1 MiB shard");
            if (i < 16u) {
                fill_prng(shards[i].ptr, S, 0x1000ULL + i);
                d_ptrs[i] = shards[i].ptr;
            }
            all_ptrs[i] = shards[i].ptr;
        }
        l_ptrs[0] = shards[16].ptr;
        l_ptrs[1] = shards[17].ptr;
        for (uint32_t j = 0u; j < 4u; ++j) g_ptrs[j] = shards[18u + j].ptr;

        const std::size_t v_ws_b = lrc_workspace_bytes(&p308, LRC_OP_VERIFY, S);
        AlignedBuf enc_ws(ws308_1m), ver_ws(v_ws_b);

        lynx_bench::alloc_audit_begin();
        const LynxResult erc = lrc_encode(&p308, kt, d_ptrs, l_ptrs, g_ptrs, S, enc_ws.ptr, enc_ws.bytes);
        const LynxResult vrc = lrc_verify(&p308, kt, all_ptrs, S, ver_ws.ptr, ver_ws.bytes);
        const auto wc = lynx_bench::alloc_audit_end();
        CHECK_TRUE(erc == LYNX_SUCCESS && vrc == LYNX_SUCCESS, "LRC308 1 MiB encode+verify in 1.05 MiB ws");
        CHECK_TRUE(check_zero_hot_alloc(wc, "LRC308 1 MiB encode+verify"), "LRC308 zero hot alloc");
    }

    /* 2. Verify genuine e=1,2,3 heals + forged-digest early rejection + d=6 w=3 collision disambiguation! */
    const std::size_t S = 4096u;
    std::vector<AlignedBuf> clean(22u), work(22u), snap(22u);
    const uint8_t* d_ptrs[16];
    uint8_t* l_ptrs[2];
    uint8_t* g_ptrs[4];
    lynx_ro_t data_ro[16];
    for (uint32_t i = 0u; i < 22u; ++i) {
        CHECK_TRUE(clean[i].alloc(S) && work[i].alloc(S) && snap[i].alloc(S), "alloc 4 KiB shard");
        if (i < 16u) {
            fill_prng(clean[i].ptr, S, 0xABCD0000ULL + i);
            d_ptrs[i] = clean[i].ptr;
            data_ro[i] = {clean[i].ptr, S};
        }
    }
    l_ptrs[0] = clean[16].ptr;
    l_ptrs[1] = clean[17].ptr;
    for (uint32_t j = 0u; j < 4u; ++j) g_ptrs[j] = clean[18u + j].ptr;

    AlignedBuf ws_enc(lrc_workspace_bytes(&p308, LRC_OP_ENCODE, S));
    CHECK_TRUE(lrc_encode(&p308, kt, d_ptrs, l_ptrs, g_ptrs, S, ws_enc.ptr, ws_enc.bytes) == LYNX_SUCCESS,
               "encode clean LRC308 4 KiB");

    lynx_hash_t clean_digest{};
    CHECK_TRUE(lynx_internal::integrity::compute_stripe_digest(
                   wh, 42ULL, 7ULL, data_ro, 16u, S, &clean_digest) == LYNX_SUCCESS,
               "compute_stripe_digest clean");

    lynx_integrity_t valid_auth = init_abi<lynx_integrity_t>();
    valid_auth.scheme          = LYNX_STRIPE_SHA256;
    valid_auth.stripe_id       = 42ULL;
    valid_auth.generation      = 7ULL;
    valid_auth.expected_digest = clean_digest;

    lynx_integrity_t forged_auth = valid_auth;
    forged_auth.expected_digest.bytes[0] ^= 0x80u;

    AlignedBuf ws_loc(lrc_workspace_bytes(&p308, LRC_OP_LOCATE_EC, S));

    auto reset_work = [&]() {
        for (uint32_t i = 0u; i < 22u; ++i) {
            std::memcpy(work[i].ptr, clean[i].ptr, S);
        }
    };
    auto snapshot_work = [&]() {
        for (uint32_t i = 0u; i < 22u; ++i) {
            std::memcpy(snap[i].ptr, work[i].ptr, S);
        }
    };
    auto check_unmutated_and_clean = [&](bool expect_clean) -> bool {
        for (uint32_t i = 0u; i < 22u; ++i) {
            const uint8_t* ref = expect_clean ? clean[i].ptr : snap[i].ptr;
            if (std::memcmp(work[i].ptr, ref, S) != 0) {
                return false;
            }
        }
        return true;
    };

    lynx_rw_t rw[22];
    for (uint32_t i = 0u; i < 22u; ++i) {
        rw[i] = {work[i].ptr, S};
    }

    /* 2a. Genuine heals: e=1 ({5}), e=2 ({1, 9} where node 0 is clean => superset {0,1,9} has 0 amp on 0!),
     *     and e=3 cross-group ({2, 11, 19} with multi-byte + rank-deficient errors). */
    const uint32_t genuine_cases[3][3] = {
        {5u, 22u, 22u},
        {1u, 9u, 22u},
        {2u, 11u, 19u}
    };
    const uint32_t genuine_w[3] = {1u, 2u, 3u};
    for (uint32_t c = 0u; c < 3u; ++c) {
        reset_work();
        for (uint32_t j = 0u; j < genuine_w[c]; ++j) {
            const uint32_t node = genuine_cases[c][j];
            for (std::size_t b = 0u; b < S; b += 17u) {
                work[node].ptr[b] ^= static_cast<uint8_t>(0x35u + 19u * j + (b & 7u));
            }
        }
        lynx_error_report_t rep = init_abi<lynx_error_report_t>();
        lynx_bench::alloc_audit_begin();
        const LynxResult rc = lrc_p308_auth_locate_e3(
            &p308, kt, &valid_auth, rw, S, &rep, true, ws_loc.ptr, ws_loc.bytes);
        const auto wc = lynx_bench::alloc_audit_end();
        CHECK_TRUE(rc == LYNX_SUCCESS, "genuine LRC308 heal succeeds");
        CHECK_TRUE(rep.errors == genuine_w[c] && rep.authenticated == 1u, "genuine LRC308 error count");
        CHECK_TRUE(check_unmutated_and_clean(true), "genuine LRC308 healed bit-exact");
        CHECK_TRUE(check_zero_hot_alloc(wc, "LRC308 genuine heal"), "LRC308 genuine zero alloc");
    }

    /* 2b. Forged-digest rejection for w=0, w=1, w=2 ({1, 9}), and w=3 ({2, 11, 19}):
     *     MUST return LYNX_INTEGRITY_FAILURE with literal 0 B of caller buffers or out_report mutated! */
    const uint32_t forged_cases[4][3] = {
        {22u, 22u, 22u},
        {5u, 22u, 22u},
        {1u, 9u, 22u},
        {2u, 11u, 19u}
    };
    const uint32_t forged_w[4] = {0u, 1u, 2u, 3u};
    for (uint32_t c = 0u; c < 4u; ++c) {
        reset_work();
        for (uint32_t j = 0u; j < forged_w[c]; ++j) {
            const uint32_t node = forged_cases[c][j];
            work[node].ptr[0] ^= static_cast<uint8_t>(0xA5u + j * 13u);
            work[node].ptr[S - 1u] ^= static_cast<uint8_t>(0x5Au + j * 7u);
        }
        snapshot_work();
        lynx_error_report_t rep = init_abi<lynx_error_report_t>();
        rep.errors = 0xDEADBEEFu;
        const lynx_error_report_t rep_before = rep;

        lynx_bench::alloc_audit_begin();
        const LynxResult rc = lrc_p308_auth_locate_e3(
            &p308, kt, &forged_auth, rw, S, &rep, true, ws_loc.ptr, ws_loc.bytes);
        const auto wc = lynx_bench::alloc_audit_end();
        CHECK_TRUE(rc == LYNX_INTEGRITY_FAILURE, "forged LRC308 returns LYNX_INTEGRITY_FAILURE");
        CHECK_TRUE(check_unmutated_and_clean(false), "forged LRC308 0 B caller mutation");
        CHECK_TRUE(std::memcmp(&rep, &rep_before, sizeof(rep)) == 0, "forged LRC308 0 B report mutation");
        CHECK_TRUE(check_zero_hot_alloc(wc, "LRC308 forged reject"), "LRC308 forged zero alloc");
    }

    /* 2c. Exact Distance-6 (d = 6) Weight-3 Codeword Collision Disambiguation Test! */
    {
        uint32_t cw_nodes[6]{};
        uint8_t  cw_amps[6]{};
        bool found_cross_w6 = false;
        for (uint32_t a1 = 1u; a1 < 256u && !found_cross_w6; ++a1) {
            const uint8_t x0 = 1u;
            const uint8_t x1 = static_cast<uint8_t>(a1);
            if (x0 == x1) continue;
            const uint8_t x16 = static_cast<uint8_t>(x0 ^ x1);
            uint8_t gp[4];
            uint32_t nz_g = 0u;
            for (uint32_t j = 0u; j < 4u; ++j) {
                gp[j] = static_cast<uint8_t>(gf8_mul_s(p308.c8[j][0], x0) ^ gf8_mul_s(p308.c8[j][1], x1));
                if (gp[j] != 0u) ++nz_g;
            }
            if (nz_g == 3u) {
                cw_nodes[0] = 0u;  cw_amps[0] = x0;
                cw_nodes[1] = 1u;  cw_amps[1] = x1;
                cw_nodes[2] = 16u; cw_amps[2] = x16;
                uint32_t idx = 3u;
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (gp[j] != 0u) {
                        cw_nodes[idx] = 18u + j;
                        cw_amps[idx]  = gp[j];
                        ++idx;
                    }
                }
                found_cross_w6 = (idx == 6u);
            }
        }
        uint32_t dummy_n[6];
        uint8_t  dummy_a[6];
        CHECK_TRUE(find_lrc308_weight6_codeword(p308, dummy_n, dummy_a), "LRC308 general w=6 helper");
        CHECK_TRUE(found_cross_w6, "found exact weight-6 codeword {0, 1, 16, P_a, P_b, P_c}");

        std::vector<AlignedBuf> c2(22u);
        lynx_ro_t c2_data_ro[16];
        for (uint32_t i = 0u; i < 22u; ++i) {
            CHECK_TRUE(c2[i].alloc(S), "alloc c2 shard");
            std::memcpy(c2[i].ptr, clean[i].ptr, S);
            if (i < 16u) c2_data_ro[i] = {c2[i].ptr, S};
        }
        for (uint32_t idx = 0u; idx < 6u; ++idx) {
            c2[cw_nodes[idx]].ptr[13] ^= cw_amps[idx];
        }
        const uint8_t* c2_ptrs[22];
        for (uint32_t i = 0u; i < 22u; ++i) c2_ptrs[i] = c2[i].ptr;
        AlignedBuf ws_ver(lrc_workspace_bytes(&p308, LRC_OP_VERIFY, S));
        CHECK_TRUE(lrc_verify(&p308, kt, c2_ptrs, S, ws_ver.ptr, ws_ver.bytes) == LYNX_SUCCESS,
                   "C_2 is a valid distance-6 neighbor codeword");

        lynx_hash_t c2_digest{};
        CHECK_TRUE(lynx_internal::integrity::compute_stripe_digest(
                       wh, 99ULL, 3ULL, c2_data_ro, 16u, S, &c2_digest) == LYNX_SUCCESS,
                   "compute C_2 stripe digest");
        lynx_integrity_t c2_auth = init_abi<lynx_integrity_t>();
        c2_auth.scheme          = LYNX_STRIPE_SHA256;
        c2_auth.stripe_id       = 99ULL;
        c2_auth.generation      = 3ULL;
        c2_auth.expected_digest = c2_digest;

        reset_work();
        work[cw_nodes[0]].ptr[13] ^= cw_amps[0];
        work[cw_nodes[1]].ptr[13] ^= cw_amps[1];
        work[cw_nodes[3]].ptr[13] ^= cw_amps[3];

        lynx_error_report_t rep = init_abi<lynx_error_report_t>();
        lynx_bench::alloc_audit_begin();
        const LynxResult rc = lrc_p308_auth_locate_e3(
            &p308, kt, &c2_auth, rw, S, &rep, true, ws_loc.ptr, ws_loc.bytes);
        const auto wc = lynx_bench::alloc_audit_end();
        CHECK_TRUE(rc == LYNX_SUCCESS, "LRC308 w=3 codeword collision disambiguated to C_2!");
        CHECK_TRUE(rep.errors == 3u && rep.authenticated == 1u, "LRC308 w=3 collision report");
        for (uint32_t i = 0u; i < 22u; ++i) {
            CHECK_TRUE(std::memcmp(work[i].ptr, c2[i].ptr, S) == 0, "healed to exact C_2 codeword");
        }
        CHECK_TRUE(check_zero_hot_alloc(wc, "LRC308 w=3 collision disambiguation"), "w=3 zero alloc");
    }

    return true;
}

/* ========================================================================== */
/* 2. LX-3 Verification: Multi-Buffer SIMD SHA-256 Differential & VTC Gate    */
/* ========================================================================== */

bool test_lx3_multibuffer_sha256() {
    using namespace lynx_internal::integrity;

    lynx_hash_t wh{};
    fill_prng(wh.bytes, sizeof(wh.bytes), 0x51A25600ULL);

    const LynxCpuIsa candidate_isas[] = {
        LYNX_ISA_SCALAR,
        LYNX_ISA_SSSE3,
        LYNX_ISA_AVX2,
        LYNX_ISA_AVX2_GFNI,
        LYNX_ISA_AVX512,
        LYNX_ISA_AVX512_GFNI,
        LYNX_ISA_NEON
    };
    std::vector<LynxCpuIsa> host_isas;
    for (LynxCpuIsa isa : candidate_isas) {
        if (lynx_internal::isa_is_supported(isa)) {
            host_isas.push_back(isa);
        }
    }
    CHECK_TRUE(!host_isas.empty(), "at least SCALAR ISA supported");

    const std::size_t batch_counts[] = {1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 15u, 16u, 17u, 31u, 33u};
    const std::size_t payload_sizes[] = {1u, 31u, 47u, 48u, 55u, 56u, 63u, 64u, 65u, 119u, 120u, 128u, 4113u};

    constexpr std::size_t kMaxBatch = 33u;
    std::vector<AlignedBuf> bufs(kMaxBatch);
    for (std::size_t i = 0u; i < kMaxBatch; ++i) {
        CHECK_TRUE(bufs[i].alloc(4224u), "alloc leaf payload");
        fill_prng(bufs[i].ptr, 4224u, 0x777000ULL + i);
    }

    for (std::size_t psz : payload_sizes) {
        for (std::size_t cnt : batch_counts) {
            uint64_t gens[kMaxBatch];
            lynx_range_t ranges[kMaxBatch];
            lynx_ro_t payloads[kMaxBatch];
            lynx_leaf_t leaves[kMaxBatch];
            lynx_hash_t ref_hashes[kMaxBatch];

            for (std::size_t i = 0u; i < cnt; ++i) {
                gens[i] = 100ULL + (i & 3u);
                ranges[i].node = static_cast<uint32_t>(i / 2u);
                ranges[i].role = LYNX_STORED;
                ranges[i].off  = static_cast<uint64_t>((i % 2u) * 8192u + 16u);
                ranges[i].len  = static_cast<uint64_t>(psz);
                payloads[i]    = {bufs[i].ptr, psz};

                CHECK_TRUE(compute_leaf_digest(
                               wh, 0x123456789ABCDEF0ULL, gens[i], ranges[i],
                               bufs[i].ptr, psz, &ref_hashes[i]) == LYNX_SUCCESS,
                           "reference scalar compute_leaf_digest");

                leaves[i].generation = gens[i];
                leaves[i].digest     = ref_hashes[i];
            }

            lynx_integrity_t auth = init_abi<lynx_integrity_t>();
            auth.scheme     = LYNX_LEAF_SHA256;
            auth.stripe_id  = 0x123456789ABCDEF0ULL;
            auth.generation = 200ULL;
            auth.leaves     = leaves;
            auth.leaf_count = cnt;

            for (LynxCpuIsa isa : host_isas) {
                lynx_hash_t got[kMaxBatch]{};
                lynx_bench::alloc_audit_begin();
                const LynxResult brc = compute_leaf_digests_batch(
                    wh, auth.stripe_id, gens, ranges, payloads, cnt, got, isa);
                const LynxResult vrc = verify_leaf_digests_for_isa(
                    wh, &auth, ranges, payloads, cnt, isa);
                const auto wc = lynx_bench::alloc_audit_end();

                CHECK_TRUE(brc == LYNX_SUCCESS && vrc == LYNX_SUCCESS, "leaf batch compute+verify ok");
                CHECK_TRUE(check_zero_hot_alloc(wc, "LX-3 leaf batch"), "LX-3 leaf zero alloc");
                for (std::size_t i = 0u; i < cnt; ++i) {
                    CHECK_TRUE(std::memcmp(got[i].bytes, ref_hashes[i].bytes, LYNX_HASH_BYTES) == 0,
                               "SIMD multi-buffer leaf SHA-256 bit-exact vs FIPS 180-4 scalar");
                }

                bufs[cnt - 1u].ptr[psz - 1u] ^= 0x01u;
                const LynxResult bad_rc = verify_leaf_digests_for_isa(
                    wh, &auth, ranges, payloads, cnt, isa);
                bufs[cnt - 1u].ptr[psz - 1u] ^= 0x01u;
                CHECK_TRUE(bad_rc == LYNX_INTEGRITY_FAILURE, "single-bit leaf flip rejected");
            }
        }
    }

    /* 2b. Multi-stripe sequential "LYNX-STRIPE-V1\0" batch differential test (k=5, odd shard_bytes=333). */
    {
        constexpr std::size_t kBatch = 19u;
        constexpr std::size_t kK     = 5u;
        constexpr std::size_t kShard = 333u;
        std::vector<AlignedBuf> sbufs(kBatch * kK);
        lynx_ro_t batch_ro[kBatch * kK];
        uint64_t sids[kBatch];
        uint64_t sgens[kBatch];
        lynx_hash_t ref_s[kBatch];
        lynx_integrity_t sauths[kBatch];

        for (std::size_t b = 0u; b < kBatch; ++b) {
            sids[b]  = 5000ULL + b * 17ULL;
            sgens[b] = 9ULL + b;
            for (std::size_t d = 0u; d < kK; ++d) {
                const std::size_t idx = b * kK + d;
                CHECK_TRUE(sbufs[idx].alloc(kShard), "alloc stripe shard");
                fill_prng(sbufs[idx].ptr, kShard, 0x999000ULL + idx);
                batch_ro[idx] = {sbufs[idx].ptr, kShard};
            }
            CHECK_TRUE(compute_stripe_digest(
                           wh, sids[b], sgens[b], &batch_ro[b * kK], kK, kShard, &ref_s[b]) == LYNX_SUCCESS,
                       "scalar sequential compute_stripe_digest");
            sauths[b]                 = init_abi<lynx_integrity_t>();
            sauths[b].scheme          = LYNX_STRIPE_SHA256;
            sauths[b].stripe_id       = sids[b];
            sauths[b].generation      = sgens[b];
            sauths[b].expected_digest = ref_s[b];
        }
        for (LynxCpuIsa isa : host_isas) {
            lynx_hash_t got_s[kBatch]{};
            bool matches_clean[kBatch]{};
            bool matches_flip[kBatch]{};
            lynx_bench::alloc_audit_begin();
            const LynxResult crc = compute_stripe_digests_batch(
                wh, sids, sgens, batch_ro, kBatch, kK, kShard, got_s, isa);
            const LynxResult vrc_clean = verify_stripe_digests_batch(
                wh, sauths, batch_ro, kBatch, kK, kShard, matches_clean, isa);
            sauths[11].expected_digest.bytes[31] ^= 0x04u;
            const LynxResult vrc_flip = verify_stripe_digests_batch(
                wh, sauths, batch_ro, kBatch, kK, kShard, matches_flip, isa);
            sauths[11].expected_digest.bytes[31] ^= 0x04u;
            const auto wc = lynx_bench::alloc_audit_end();

            CHECK_TRUE(crc == LYNX_SUCCESS && vrc_clean == LYNX_SUCCESS && vrc_flip == LYNX_INTEGRITY_FAILURE,
                       "stripe batch compute+verify clean=SUCCESS flip=INTEGRITY_FAILURE");
            CHECK_TRUE(check_zero_hot_alloc(wc, "LX-3 stripe batch"), "LX-3 stripe zero alloc");
            for (std::size_t b = 0u; b < kBatch; ++b) {
                CHECK_TRUE(std::memcmp(got_s[b].bytes, ref_s[b].bytes, LYNX_HASH_BYTES) == 0,
                           "multi-stripe sequential SHA-256 bit-exact");
                CHECK_TRUE(matches_clean[b], "all clean stripes match");
                const bool expected_match = (b != 11u);
                CHECK_TRUE(matches_flip[b] == expected_match, "per-lane stripe match boolean exact");
            }
        }
    }

    return true;
}

/* ========================================================================== */
/* 3. LX-MT Verification: Public C11 API + All 29 Arena Contenders            */
/* ========================================================================== */

bool test_lxmt_public_api(FixedThreadPool& pool4, FixedThreadPool& pool8, ReverseAdversarialPool& adv4) {
    struct ApiCase {
        const char* name;
        LynxCode    family;
        LynxProfile profile;
        LynxLayout  layout;
        uint32_t    k;
        uint32_t    r;
        uint32_t    l;
        uint64_t    shard_bytes;
        bool        test_ec_correct;
    };

    static const ApiCase cases[] = {
        {"clay100_minimax_16_4",   LYNX_CODE_CLAY, LYNX_PROFILE_CLAY_STANDARD,          LYNX_LAYOUT_HELPER_MINIMAX, 16u,  4u, 0u, 65536ULL, true},
        {"clay100_sector_16_4",    LYNX_CODE_CLAY, LYNX_PROFILE_CLAY_STANDARD,          LYNX_LAYOUT_SECTOR_AWARE,   16u,  4u, 0u, 65536ULL, false},
        {"clay101_shared16_16_4",  LYNX_CODE_CLAY, LYNX_CLAY_SHARED16,                  LYNX_LAYOUT_SHARED_ROTATE,  16u,  4u, 0u, 32768ULL, true},
        {"wide201_dft_g3_64_16",   LYNX_CODE_WIDE, LYNX_PROFILE_CYCLIC_DFT_G3,          LYNX_LAYOUT_GRAY_BUCKET,    64u, 16u, 0u, 57600ULL, false},
        {"wide202_dft_g4_64_16",   LYNX_CODE_WIDE, LYNX_PROFILE_CYCLIC_DFT_G4,          LYNX_LAYOUT_GRAY_BUCKET,    64u, 16u, 0u, 216000ULL, false},
        {"wide230_flat_t16_64_16", LYNX_CODE_WIDE, LYNX_PROFILE_TRANSPOSE_FLAT_T16,     LYNX_LAYOUT_LINEAR,         64u, 16u, 0u, 65536ULL, true},
        {"lrc300_sumrank_16_2_4",  LYNX_CODE_LRC,  LYNX_LRC_MR_SUMRANK,                 LYNX_LAYOUT_LINEAR,         16u,  4u, 2u, 32768ULL, false},
        {"lrc301_cauchy_16_2_4",   LYNX_CODE_LRC,  LYNX_LRC_CAUCHY_OPT_DIST,            LYNX_LAYOUT_LINEAR,         16u,  4u, 2u, 32768ULL, false},
        {"lrc305_h3_16_2_3",       LYNX_CODE_LRC,  LYNX_PROFILE_LRC_1BYTE_H3_CERTIFIED, LYNX_LAYOUT_LINEAR,         16u,  3u, 2u, 32768ULL, false},
        {"lrc308_orbit_16_2_4",    LYNX_CODE_LRC,  LYNX_PROFILE_LRC_1BYTE_H4_ORBIT,     LYNX_LAYOUT_LINEAR,         16u,  4u, 2u, 32768ULL, false},
        {"lrc309_shift4_16_2_4",   LYNX_CODE_LRC,  LYNX_PROFILE_LRC_1BYTE_H4_SHIFT4,    LYNX_LAYOUT_LINEAR,         16u,  4u, 2u, 32768ULL, false}
    };

    for (const auto& tc : cases) {
        lynx_config_t cfg = init_abi<lynx_config_t>();
        cfg.family      = tc.family;
        cfg.profile     = tc.profile;
        cfg.layout      = tc.layout;
        cfg.k           = tc.k;
        cfg.r           = tc.r;
        cfg.l           = tc.l;
        cfg.shard_bytes = 0ULL;

        lynx_info_t ginfo = init_abi<lynx_info_t>();
        CHECK_TRUE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &ginfo) == LYNX_SUCCESS, tc.name);
        const uint64_t mult = (ginfo.shard_multiple > 0ULL) ? ginfo.shard_multiple : 64ULL;
        uint64_t bound_s = (tc.shard_bytes > ginfo.min_shard_bytes) ? tc.shard_bytes : ginfo.min_shard_bytes;
        bound_s = ((bound_s + mult - 1ULL) / mult) * mult;
        cfg.shard_bytes = bound_s;

        lynx_info_t dinfo = init_abi<lynx_info_t>();
        CHECK_TRUE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &dinfo) == LYNX_SUCCESS, tc.name);

        AlignedBuf plan_mem(static_cast<std::size_t>(dinfo.plan_bytes));
        LynxPlan* plan = nullptr;
        CHECK_TRUE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, plan_mem.ptr, plan_mem.bytes, &plan) == LYNX_SUCCESS && plan != nullptr,
                   tc.name);

        lynx_info_t pinfo = init_abi<lynx_info_t>();
        CHECK_TRUE(lynx_plan_info(plan, &pinfo) == LYNX_SUCCESS, tc.name);
        const std::size_t S = static_cast<std::size_t>(bound_s);
        const uint32_t k = tc.k;
        const uint32_t par_cnt = tc.l + tc.r;
        const uint32_t n = pinfo.n;

        std::vector<AlignedBuf> shards_1t(n), par_4t(par_cnt), par_8t(par_cnt), par_adv(par_cnt);
        std::vector<lynx_ro_t> data_ro(k), all_ro_1t(n);
        std::vector<lynx_rw_t> par_rw_1t(par_cnt), par_rw_4t(par_cnt), par_rw_8t(par_cnt), par_rw_adv(par_cnt);

        for (uint32_t i = 0u; i < n; ++i) {
            CHECK_TRUE(shards_1t[i].alloc(S), "alloc shard");
            if (i < k) {
                fill_prng(shards_1t[i].ptr, S, 0x55AA0000ULL + i + static_cast<uint64_t>(tc.profile) * 97ULL);
                data_ro[i] = {shards_1t[i].ptr, S};
            } else {
                const uint32_t pi = i - k;
                CHECK_TRUE(par_4t[pi].alloc(S, 0xCCu) && par_8t[pi].alloc(S, 0xDDu) && par_adv[pi].alloc(S, 0xEEu),
                           "alloc parity");
                par_rw_1t[pi]  = {shards_1t[i].ptr, S};
                par_rw_4t[pi]  = {par_4t[pi].ptr, S};
                par_rw_8t[pi]  = {par_8t[pi].ptr, S};
                par_rw_adv[pi] = {par_adv[pi].ptr, S};
            }
            all_ro_1t[i] = {shards_1t[i].ptr, S};
        }

        /* 1. Encode: 1T vs 4T vs 8T vs Adversarial-Reverse-4T (0 hot alloc). */
        lynx_need_t need1 = init_abi<lynx_need_t>(), need4 = init_abi<lynx_need_t>(), need8 = init_abi<lynx_need_t>();
        CHECK_TRUE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, n, &need1) == LYNX_SUCCESS, tc.name);
        CHECK_TRUE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 4u, n, &need4) == LYNX_SUCCESS, tc.name);
        CHECK_TRUE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 8u, n, &need8) == LYNX_SUCCESS, tc.name);

        AlignedBuf ws1(need1.workspace_bytes), ws4(need4.workspace_bytes), ws8(need8.workspace_bytes);
        lynx_in_t enc_in = init_abi<lynx_in_t>();
        enc_in.space   = LYNX_EXACT_SLOTS;
        enc_in.buffers = data_ro.data();
        enc_in.count   = k;

        lynx_out_t out1 = init_abi<lynx_out_t>(), out4 = init_abi<lynx_out_t>(), out8 = init_abi<lynx_out_t>(), out_adv = init_abi<lynx_out_t>();
        out1.buffers = par_rw_1t.data();    out1.count = par_cnt;
        out4.buffers = par_rw_4t.data();    out4.count = par_cnt;
        out8.buffers = par_rw_8t.data();    out8.count = par_cnt;
        out_adv.buffers = par_rw_adv.data(); out_adv.count = par_cnt;

        lynx_exec_t ex1 = init_abi<lynx_exec_t>();
        ex1.workers   = 1u;
        ex1.workspace = {ws1.ptr, ws1.bytes};
        lynx_exec_t ex4 = pool4.make_exec(ws4.ptr, ws4.bytes);
        lynx_exec_t ex8 = pool8.make_exec(ws8.ptr, ws8.bytes);
        lynx_exec_t ex_adv = adv4.make_exec(ws4.ptr, ws4.bytes);

        lynx_bench::alloc_audit_begin();
        CHECK_TRUE(lynx_encode(plan, &enc_in, &out1, &ex1) == LYNX_SUCCESS, tc.name);
        CHECK_TRUE(lynx_encode(plan, &enc_in, &out4, &ex4) == LYNX_SUCCESS, tc.name);
        CHECK_TRUE(lynx_encode(plan, &enc_in, &out8, &ex8) == LYNX_SUCCESS, tc.name);
        CHECK_TRUE(lynx_encode(plan, &enc_in, &out_adv, &ex_adv) == LYNX_SUCCESS, tc.name);
        CHECK_TRUE(check_zero_hot_alloc(lynx_bench::alloc_audit_end(), tc.name), tc.name);

        for (uint32_t pi = 0u; pi < par_cnt; ++pi) {
            CHECK_TRUE(std::memcmp(shards_1t[k + pi].ptr, par_4t[pi].ptr, S) == 0, "API encode 4T == 1T");
            CHECK_TRUE(std::memcmp(shards_1t[k + pi].ptr, par_8t[pi].ptr, S) == 0, "API encode 8T == 1T");
            CHECK_TRUE(std::memcmp(shards_1t[k + pi].ptr, par_adv[pi].ptr, S) == 0, "API encode adv4 == 1T");
        }

        /* 2. Verify + Stripe SHA-256 under 8T (clean + mid-stripe corruption detection). */
        lynx_hash_t stripe_dig{};
        CHECK_TRUE(lynx_internal::integrity::compute_stripe_digest(
                       pinfo.wire_hash, 77ULL, 2ULL, data_ro.data(), k, S, &stripe_dig) == LYNX_SUCCESS,
                   tc.name);

        lynx_integrity_t sauth = init_abi<lynx_integrity_t>();
        sauth.scheme          = LYNX_STRIPE_SHA256;
        sauth.stripe_id       = 77ULL;
        sauth.generation      = 2ULL;
        sauth.expected_digest = stripe_dig;

        lynx_need_t vneed1 = init_abi<lynx_need_t>(), vneed8 = init_abi<lynx_need_t>();
        CHECK_TRUE(lynx_requirements(plan, LYNX_OP_VERIFY, nullptr, nullptr, 1u, n, &vneed1) == LYNX_SUCCESS, tc.name);
        CHECK_TRUE(lynx_requirements(plan, LYNX_OP_VERIFY, nullptr, nullptr, 8u, n, &vneed8) == LYNX_SUCCESS, tc.name);
        AlignedBuf vws1(vneed1.workspace_bytes), vws8(vneed8.workspace_bytes);
        lynx_in_t ver_in = init_abi<lynx_in_t>();
        ver_in.space   = LYNX_EXACT_SLOTS;
        ver_in.buffers = all_ro_1t.data();
        ver_in.count   = n;

        lynx_exec_t vex1 = init_abi<lynx_exec_t>();
        vex1.workers   = 1u;
        vex1.workspace = {vws1.ptr, vws1.bytes};
        vex1.auth      = &sauth;
        lynx_exec_t vex8 = pool8.make_exec(vws8.ptr, vws8.bytes, &sauth);
        lynx_bench::alloc_audit_begin();
        CHECK_TRUE(lynx_verify(plan, &ver_in, &vex8) == LYNX_SUCCESS, "API 8T verify clean");
        shards_1t[k / 2u].ptr[S / 2u + 3u] ^= 0x40u;
        const LynxResult bad_v1 = lynx_verify(plan, &ver_in, &vex1);
        const LynxResult bad_v8 = lynx_verify(plan, &ver_in, &vex8);
        shards_1t[k / 2u].ptr[S / 2u + 3u] ^= 0x40u;
        sauth.expected_digest.bytes[0] ^= 0x01u;
        const LynxResult bad_auth8 = lynx_verify(plan, &ver_in, &vex8);
        sauth.expected_digest.bytes[0] ^= 0x01u;
        CHECK_TRUE(bad_v8 != LYNX_SUCCESS && bad_v8 == bad_v1, "API 8T verify detects mid-stripe flip == 1T");
        CHECK_TRUE(bad_auth8 == LYNX_INTEGRITY_FAILURE, "API 8T verify rejects forged stripe digest");
        CHECK_TRUE(check_zero_hot_alloc(lynx_bench::alloc_audit_end(), "API 8T verify"), tc.name);

        /* 3. Plan Repair + Repair From Slices (Sub-K Single Node + Leaf SHA-256 VTC) under 4T & 8T! */
        const uint32_t failed_node = 1u;
        lynx_range_t leaf_rng{};
        leaf_rng.node = failed_node;
        leaf_rng.role = LYNX_STORED;
        leaf_rng.off  = 0u;
        leaf_rng.len  = S;
        lynx_hash_t leaf_dig{};
        CHECK_TRUE(lynx_internal::integrity::compute_leaf_digest(
                       pinfo.wire_hash, 77ULL, 2ULL, leaf_rng,
                       shards_1t[failed_node].ptr, S, &leaf_dig) == LYNX_SUCCESS,
                   "compute target leaf digest");

        lynx_leaf_t leaf_entry{};
        leaf_entry.generation = 2ULL;
        leaf_entry.digest     = leaf_dig;

        lynx_integrity_t lauth = init_abi<lynx_integrity_t>();
        lauth.scheme     = LYNX_LEAF_SHA256;
        lauth.stripe_id  = 77ULL;
        lauth.generation = 2ULL;
        lauth.leaves     = &leaf_entry;
        lauth.leaf_count = 1u;

        lynx_repair_request_t rreq = init_abi<lynx_repair_request_t>();
        rreq.method               = LYNX_REPAIR_AUTO;
        rreq.objective            = LYNX_MIN_BYTES;
        rreq.trust                = LYNX_TRUST_INPUTS;
        rreq.unavailable.words[0] = (UINT64_C(1) << failed_node);
        rreq.wanted.words[0]      = (UINT64_C(1) << failed_node);

        lynx_build_t rb = init_abi<lynx_build_t>();
        rb.mode = LYNX_BOUND;
        CHECK_TRUE(lynx_plan_repair(plan, &rreq, nullptr, &rb) == LYNX_SUCCESS, tc.name);
        AlignedBuf r_mem(rb.storage_bytes), r_scr(rb.scratch_bytes);
        rb.mode    = LYNX_BUILD;
        rb.storage = {r_mem.ptr, r_mem.bytes};
        rb.scratch = {r_scr.ptr, r_scr.bytes};
        CHECK_TRUE(lynx_plan_repair(plan, &rreq, nullptr, &rb) == LYNX_SUCCESS && rb.plan != nullptr, tc.name);
        lynx_io_plan_t* sched = rb.plan;

        lynx_io_info_t sinfo = init_abi<lynx_io_info_t>();
        CHECK_TRUE(lynx_io_plan_info(sched, &sinfo) == LYNX_SUCCESS, tc.name);
        const lynx_hash_t sub_binding = sinfo.binding_hash;

        std::vector<AlignedBuf> src_bufs(sinfo.source_count);
        std::vector<lynx_ro_t> src_ro(sinfo.source_count);
        for (std::size_t si = 0u; si < sinfo.source_count; ++si) {
            const lynx_source_t& src = sinfo.sources[si];
            const std::size_t off = static_cast<std::size_t>(src.off);
            const std::size_t len = static_cast<std::size_t>(src.len);
            CHECK_TRUE(src_bufs[si].alloc(len, 0u), "alloc source slice");
            if (off < S) {
                const std::size_t avail = S - off;
                const std::size_t copy_len = (len < avail) ? len : avail;
                std::memcpy(src_bufs[si].ptr, shards_1t[src.node].ptr + off, copy_len);
            }
            src_ro[si] = {src_bufs[si].ptr, len};
        }

        lynx_in_t rep_in = init_abi<lynx_in_t>();
        rep_in.space   = LYNX_SOURCE_SLOTS;
        rep_in.buffers = src_ro.data();
        rep_in.count   = sinfo.source_count;
        rep_in.binding = &sub_binding;

        lynx_need_t rneed4 = init_abi<lynx_need_t>(), rneed8 = init_abi<lynx_need_t>();
        CHECK_TRUE(lynx_requirements(plan, LYNX_OP_REPAIR, sched, nullptr, 4u,
                                     sinfo.source_count + 1u, &rneed4) == LYNX_SUCCESS, tc.name);
        CHECK_TRUE(lynx_requirements(plan, LYNX_OP_REPAIR, sched, nullptr, 8u,
                                     sinfo.source_count + 1u, &rneed8) == LYNX_SUCCESS, tc.name);

        AlignedBuf rws4(rneed4.workspace_bytes), rws8(rneed8.workspace_bytes);
        AlignedBuf rec4(S, 0x77u), rec8(S, 0x88u);
        lynx_rw_t rw4{rec4.ptr, S}, rw8{rec8.ptr, S};
        lynx_out_t rout4 = init_abi<lynx_out_t>(), rout8 = init_abi<lynx_out_t>();
        rout4.buffers = &rw4; rout4.count = 1u;
        rout8.buffers = &rw8; rout8.count = 1u;

        lynx_exec_t rex4 = pool4.make_exec(rws4.ptr, rws4.bytes, &lauth);
        lynx_exec_t rex8 = pool8.make_exec(rws8.ptr, rws8.bytes, &lauth);

        lynx_bench::alloc_audit_begin();
        CHECK_TRUE(lynx_repair_from_slices(plan, sched, &rep_in, &rout4, &rex4) == LYNX_SUCCESS, tc.name);
        CHECK_TRUE(lynx_repair_from_slices(plan, sched, &rep_in, &rout8, &rex8) == LYNX_SUCCESS, tc.name);
        CHECK_TRUE(check_zero_hot_alloc(lynx_bench::alloc_audit_end(), "API MT repair_from_slices"), tc.name);

        CHECK_TRUE(std::memcmp(rec4.ptr, shards_1t[failed_node].ptr, S) == 0, "API 4T repair bit-exact");
        CHECK_TRUE(std::memcmp(rec8.ptr, shards_1t[failed_node].ptr, S) == 0, "API 8T repair bit-exact");

        /* Forged leaf digest under 8T MUST leave caller output buffer 100% untouched (0x99u)! */
        AlignedBuf rec_bad(S, 0x99u);
        lynx_rw_t rw_bad{rec_bad.ptr, S};
        lynx_out_t rout_bad = init_abi<lynx_out_t>();
        rout_bad.buffers = &rw_bad; rout_bad.count = 1u;
        leaf_entry.digest.bytes[0] ^= 0x01u;
        lynx_bench::alloc_audit_begin();
        CHECK_TRUE(lynx_repair_from_slices(plan, sched, &rep_in, &rout_bad, &rex8) == LYNX_INTEGRITY_FAILURE,
                   "API 8T repair VTC rejects bad leaf digest");
        CHECK_TRUE(check_zero_hot_alloc(lynx_bench::alloc_audit_end(), "API 8T repair bad VTC"), tc.name);
        leaf_entry.digest.bytes[0] ^= 0x01u;
        for (std::size_t b = 0u; b < S; ++b) {
            if (rec_bad.ptr[b] != 0x99u) {
                CHECK_TRUE(false, "API 8T repair VTC 0 B caller mutation");
            }
        }

        /* 4. Optional lynx_correct under 8T (Clay post-BDD parallel verify + 230 parallel erasure decode). */
        if (tc.test_ec_correct) {
            lynx_ec_t ec = init_abi<lynx_ec_t>();
            ec.mode = LYNX_EC_BOUNDED_DISTANCE;
            const uint32_t e_a = 0u;
            const uint32_t e_b = k - 1u;
            const uint32_t e_c = k;
            ec.erased.words[e_a >> 6u] |= (UINT64_C(1) << (e_a & 63u));
            ec.erased.words[e_b >> 6u] |= (UINT64_C(1) << (e_b & 63u));
            ec.erased.words[e_c >> 6u] |= (UINT64_C(1) << (e_c & 63u));

            lynx_need_t cneed8 = init_abi<lynx_need_t>();
            CHECK_TRUE(lynx_requirements(plan, LYNX_OP_CORRECT, nullptr, &ec, 8u, n, &cneed8) == LYNX_SUCCESS, tc.name);
            AlignedBuf cws8(cneed8.workspace_bytes);

            std::vector<AlignedBuf> cbufs(n);
            std::vector<lynx_rw_t> crw(n);
            for (uint32_t i = 0u; i < n; ++i) {
                CHECK_TRUE(cbufs[i].alloc(S), "alloc correct shard");
                if (i == e_a || i == e_b || i == e_c) {
                    std::memset(cbufs[i].ptr, 0xEE, S);
                } else {
                    std::memcpy(cbufs[i].ptr, shards_1t[i].ptr, S);
                }
                crw[i] = {cbufs[i].ptr, S};
            }
            lynx_out_t cout = init_abi<lynx_out_t>();
            cout.buffers = crw.data();
            cout.count   = n;
            lynx_error_report_t crep = init_abi<lynx_error_report_t>();
            lynx_exec_t cex8 = pool8.make_exec(cws8.ptr, cws8.bytes, &sauth);

            lynx_bench::alloc_audit_begin();
            CHECK_TRUE(lynx_correct(plan, &ec, &cout, &crep, &cex8) == LYNX_SUCCESS, "API 8T lynx_correct");
            CHECK_TRUE(check_zero_hot_alloc(lynx_bench::alloc_audit_end(), "API 8T lynx_correct"), tc.name);
            for (uint32_t i = 0u; i < n; ++i) {
                CHECK_TRUE(std::memcmp(cbufs[i].ptr, shards_1t[i].ptr, S) == 0, "API 8T lynx_correct bit-exact");
            }
        }

        lynx_io_plan_destroy(sched);
        lynx_plan_destroy(plan);
    }

    return true;
}

bool test_lxmt_all_29_contenders(FixedThreadPool& pool4, FixedThreadPool& pool8, ReverseAdversarialPool& adv4) {
    const LynxCpuIsa isa = lynx_detected_isa();
    const lynx_internal::KernelTable* kt = &lynx_internal::active_kernel_table();
    uint32_t contenders_tested = 0u;

    /* ---- Family 1: 5 Clay Contenders ---- */
    {
        struct ClaySpec {
            const char* name;
            LynxProfile profile;
            LynxLayout  layout;
            uint32_t    k;
            uint32_t    r;
            uint64_t    s;
        };
        static const ClaySpec clay_specs[5] = {
            {"clay100_minimax_10_4",  LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_HELPER_MINIMAX, 10u, 4u, 65536ULL},
            {"clay100_minimax_16_4",  LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_HELPER_MINIMAX, 16u, 4u, 65536ULL},
            {"clay100_sector_16_4",   LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_SECTOR_AWARE,   16u, 4u, 65536ULL},
            {"clay101_shared16_10_4", LYNX_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE,  10u, 4u, 16384ULL},
            {"clay101_shared16_16_4", LYNX_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE,  16u, 4u, 16384ULL}
        };

        for (const auto& sp : clay_specs) {
            lynx_config_t cfg = init_abi<lynx_config_t>();
            cfg.family      = LYNX_CODE_CLAY;
            cfg.profile     = sp.profile;
            cfg.layout      = sp.layout;
            cfg.k           = sp.k;
            cfg.r           = sp.r;
            cfg.shard_bytes = sp.s;

            lynx_clay::ClayEnginePlan eng{};
            CHECK_TRUE(lynx_clay::clay_engine_init(&cfg, isa, &eng) == LYNX_SUCCESS, sp.name);
            const uint32_t k = sp.k, r = sp.r, n = k + r;
            const uint32_t alpha = eng.base.geom.alpha;
            const std::size_t S = static_cast<std::size_t>(sp.s);
            const std::size_t sub_b = S / alpha;

            std::vector<AlignedBuf> ref(n), par4(r), par8(r), par_adv(r);
            const uint8_t* d_ptrs[32];
            uint8_t* p1_ptrs[8], *p4_ptrs[8], *p8_ptrs[8], *padv_ptrs[8];
            const uint8_t* all_ptrs[32];

            for (uint32_t i = 0u; i < n; ++i) {
                CHECK_TRUE(ref[i].alloc(S), sp.name);
                if (i < k) {
                    fill_prng(ref[i].ptr, S, 0xC1A700ULL + i + contenders_tested * 31ULL);
                    d_ptrs[i] = ref[i].ptr;
                } else {
                    const uint32_t pi = i - k;
                    CHECK_TRUE(par4[pi].alloc(S) && par8[pi].alloc(S) && par_adv[pi].alloc(S), sp.name);
                    p1_ptrs[pi]   = ref[i].ptr;
                    p4_ptrs[pi]   = par4[pi].ptr;
                    p8_ptrs[pi]   = par8[pi].ptr;
                    padv_ptrs[pi] = par_adv[pi].ptr;
                }
                all_ptrs[i] = ref[i].ptr;
            }

            AlignedBuf ws1(lynx_clay::clay_engine_workspace_bytes(&eng, lynx_clay::CLAY_ENGINE_OP_ENCODE, 0u));
            AlignedBuf ws_enc8(lynx_clay::clay_engine_workspace_bytes_mt(&eng, lynx_clay::CLAY_ENGINE_OP_ENCODE, sub_b, 0u, 8u));
            AlignedBuf ws_ver8(lynx_clay::clay_engine_workspace_bytes_mt(&eng, lynx_clay::CLAY_ENGINE_OP_VERIFY, sub_b, 0u, 8u));
            AlignedBuf ws_rep8(lynx_clay::clay_engine_workspace_bytes_mt(&eng, lynx_clay::CLAY_ENGINE_OP_REPAIR_SINGLE, sub_b, 0u, 8u));
            AlignedBuf ws_dec8(lynx_clay::clay_engine_workspace_bytes_mt(&eng, lynx_clay::CLAY_ENGINE_OP_DECODE, sub_b, r, 8u));

            lynx_exec_t ex4_e = pool4.make_exec(ws_enc8.ptr, ws_enc8.bytes);
            lynx_exec_t ex8_e = pool8.make_exec(ws_enc8.ptr, ws_enc8.bytes);
            lynx_exec_t exa_e = adv4.make_exec(ws_enc8.ptr, ws_enc8.bytes);
            lynx_exec_t ex8_v = pool8.make_exec(ws_ver8.ptr, ws_ver8.bytes);
            lynx_exec_t ex8_r = pool8.make_exec(ws_rep8.ptr, ws_rep8.bytes);
            lynx_exec_t ex8_d = pool8.make_exec(ws_dec8.ptr, ws_dec8.bytes);

            std::vector<const uint8_t*> h_sub(static_cast<std::size_t>(n) * alpha, nullptr);
            AlignedBuf rep_out(S, 0x11u);
            const uint32_t e2[2] = {0u, k - 1u};
            const uint32_t e4[4] = {0u, 3u, k - 1u, k + 1u};
            const uint8_t* in2[32], *in4[32];
            AlignedBuf d2_a(S), d2_b(S), d4_a(S), d4_b(S), d4_c(S), d4_d(S);
            uint8_t* out2[2] = {d2_a.ptr, d2_b.ptr};
            uint8_t* out4[4] = {d4_a.ptr, d4_b.ptr, d4_c.ptr, d4_d.ptr};

            lynx_bench::alloc_audit_begin();
            CHECK_TRUE(lynx_clay::clay_engine_encode(&eng, d_ptrs, p1_ptrs, sub_b, ws1.ptr, ws1.bytes) == LYNX_SUCCESS, sp.name);
            CHECK_TRUE(lynx_clay::clay_engine_encode_mt(&eng, d_ptrs, p4_ptrs, sub_b, &ex4_e, ws_enc8.ptr, ws_enc8.bytes) == LYNX_SUCCESS, sp.name);
            CHECK_TRUE(lynx_clay::clay_engine_encode_mt(&eng, d_ptrs, p8_ptrs, sub_b, &ex8_e, ws_enc8.ptr, ws_enc8.bytes) == LYNX_SUCCESS, sp.name);
            CHECK_TRUE(lynx_clay::clay_engine_encode_mt(&eng, d_ptrs, padv_ptrs, sub_b, &exa_e, ws_enc8.ptr, ws_enc8.bytes) == LYNX_SUCCESS, sp.name);
            CHECK_TRUE(lynx_clay::clay_engine_verify_stripe_mt(&eng, all_ptrs, sub_b, nullptr, &ex8_v, ws_ver8.ptr, ws_ver8.bytes) == LYNX_SUCCESS, sp.name);

            for (uint32_t j = 0u; j < n; ++j) {
                if (j != 2u) {
                    for (uint32_t u = 0u; u < alpha; ++u) {
                        h_sub[static_cast<std::size_t>(j) * alpha + u] = ref[j].ptr + static_cast<std::size_t>(u) * sub_b;
                    }
                }
                in2[j] = (j == e2[0] || j == e2[1]) ? nullptr : ref[j].ptr;
                in4[j] = (j == e4[0] || j == e4[1] || j == e4[2] || j == e4[3]) ? nullptr : ref[j].ptr;
            }
            CHECK_TRUE(lynx_clay::clay_engine_repair_single_mt(
                           &eng, 2u, h_sub.data(), rep_out.ptr, sub_b, &ex8_r, ws_rep8.ptr, ws_rep8.bytes) == LYNX_SUCCESS,
                       sp.name);
            CHECK_TRUE(lynx_clay::clay_engine_decode_mt(&eng, e2, 2u, in2, out2, sub_b, &ex8_d, ws_dec8.ptr, ws_dec8.bytes) == LYNX_SUCCESS, sp.name);
            CHECK_TRUE(lynx_clay::clay_engine_decode_mt(&eng, e4, 4u, in4, out4, sub_b, &ex8_d, ws_dec8.ptr, ws_dec8.bytes) == LYNX_SUCCESS, sp.name);
            CHECK_TRUE(check_zero_hot_alloc(lynx_bench::alloc_audit_end(), sp.name), sp.name);

            for (uint32_t pi = 0u; pi < r; ++pi) {
                CHECK_TRUE(std::memcmp(ref[k + pi].ptr, par4[pi].ptr, S) == 0, sp.name);
                CHECK_TRUE(std::memcmp(ref[k + pi].ptr, par8[pi].ptr, S) == 0, sp.name);
                CHECK_TRUE(std::memcmp(ref[k + pi].ptr, par_adv[pi].ptr, S) == 0, sp.name);
            }
            CHECK_TRUE(std::memcmp(rep_out.ptr, ref[2].ptr, S) == 0, sp.name);
            CHECK_TRUE(std::memcmp(d2_a.ptr, ref[e2[0]].ptr, S) == 0 && std::memcmp(d2_b.ptr, ref[e2[1]].ptr, S) == 0, sp.name);
            CHECK_TRUE(std::memcmp(d4_a.ptr, ref[e4[0]].ptr, S) == 0 &&
                       std::memcmp(d4_b.ptr, ref[e4[1]].ptr, S) == 0 &&
                       std::memcmp(d4_c.ptr, ref[e4[2]].ptr, S) == 0 &&
                       std::memcmp(d4_d.ptr, ref[e4[3]].ptr, S) == 0,
                       sp.name);
            ++contenders_tested;
        }
    }

    /* ---- Family 2: 6 Wide Cyclic / Transposed Contenders ---- */
    {
        struct WideSpec {
            const char* name;
            LynxProfile profile;
            LynxLayout  layout;
            uint64_t    s;
        };
        static const WideSpec wide_specs[6] = {
            {"cyc201_dft_g3",   LYNX_PROFILE_CYCLIC_DFT_G3,      LYNX_LAYOUT_GRAY_BUCKET,  57600ULL},
            {"cyc202_dft_g4",   LYNX_PROFILE_CYCLIC_DFT_G4,      LYNX_LAYOUT_GRAY_BUCKET, 216000ULL},
            {"cyc211_f2_255",   LYNX_PROFILE_CYCLIC_F2_255,      LYNX_LAYOUT_LINEAR,       32768ULL},
            {"cyc212_f2_257",   LYNX_PROFILE_CYCLIC_F2_257,      LYNX_LAYOUT_LINEAR,       65536ULL},
            {"cyc213_f2_4369",  LYNX_PROFILE_CYCLIC_F2_4369,     LYNX_LAYOUT_LINEAR,      262144ULL},
            {"cyc230_flat_t16", LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR,       65536ULL}
        };

        for (const auto& sp : wide_specs) {
            lynx_config_t cfg = init_abi<lynx_config_t>();
            cfg.family      = LYNX_CODE_WIDE;
            cfg.profile     = sp.profile;
            cfg.layout      = sp.layout;
            cfg.k           = 64u;
            cfg.r           = 16u;
            cfg.shard_bytes = 0ULL;
            lynx_info_t ginfo = init_abi<lynx_info_t>();
            CHECK_TRUE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &ginfo) == LYNX_SUCCESS, sp.name);
            const uint64_t mult = (ginfo.shard_multiple > 0ULL) ? ginfo.shard_multiple : 64ULL;
            uint64_t bound_s = (sp.s > ginfo.min_shard_bytes) ? sp.s : ginfo.min_shard_bytes;
            bound_s = ((bound_s + mult - 1ULL) / mult) * mult;
            cfg.shard_bytes = bound_s;

            lynx::cyclic::CyclicEnginePlan eng{};
            CHECK_TRUE(lynx::cyclic::cyclic_engine_init(&eng, &cfg, isa) == LYNX_SUCCESS, sp.name);
            const uint32_t k = 64u, r = 16u, n = 80u;
            const std::size_t S = static_cast<std::size_t>(bound_s);

            std::vector<AlignedBuf> ref(n), par8(r), par_adv(r);
            const uint8_t* d_ptrs[64];
            uint8_t* p1_ptrs[16], *p8_ptrs[16], *padv_ptrs[16];
            const uint8_t* all_ptrs[80];
            for (uint32_t i = 0u; i < n; ++i) {
                CHECK_TRUE(ref[i].alloc(S), sp.name);
                if (i < k) {
                    fill_prng(ref[i].ptr, S, 0x200000ULL + i + contenders_tested * 53ULL);
                    d_ptrs[i] = ref[i].ptr;
                } else {
                    const uint32_t pi = i - k;
                    CHECK_TRUE(par8[pi].alloc(S) && par_adv[pi].alloc(S), sp.name);
                    p1_ptrs[pi]   = ref[i].ptr;
                    p8_ptrs[pi]   = par8[pi].ptr;
                    padv_ptrs[pi] = par_adv[pi].ptr;
                }
                all_ptrs[i] = ref[i].ptr;
            }

            std::size_t b1_enc = 0u, b1_rep = 0u, b8_enc = 0u, b8_ver = 0u, b8_rep = 0u, b8_dec = 0u;
            CHECK_TRUE(lynx::cyclic::cyclic_engine_workspace_bytes(eng, lynx::cyclic::CYCLIC_OP_ENCODE, S, &b1_enc) == LYNX_SUCCESS, sp.name);
            CHECK_TRUE(lynx::cyclic::cyclic_engine_workspace_bytes(eng, lynx::cyclic::CYCLIC_OP_REPAIR, S, &b1_rep) == LYNX_SUCCESS, sp.name);
            CHECK_TRUE(lynx::cyclic::cyclic_engine_workspace_bytes_mt(eng, lynx::cyclic::CYCLIC_OP_ENCODE, S, 8u, &b8_enc) == LYNX_SUCCESS, sp.name);
            CHECK_TRUE(lynx::cyclic::cyclic_engine_workspace_bytes_mt(eng, lynx::cyclic::CYCLIC_OP_VERIFY, S, 8u, &b8_ver) == LYNX_SUCCESS, sp.name);
            CHECK_TRUE(lynx::cyclic::cyclic_engine_workspace_bytes_mt(eng, lynx::cyclic::CYCLIC_OP_REPAIR, S, 8u, &b8_rep) == LYNX_SUCCESS, sp.name);
            CHECK_TRUE(lynx::cyclic::cyclic_engine_workspace_bytes_mt(eng, lynx::cyclic::CYCLIC_OP_DECODE_ERASURES, S, 8u, &b8_dec) == LYNX_SUCCESS, sp.name);

            AlignedBuf ws1(b1_enc), ws1_rep(b1_rep), ws_enc(b8_enc), ws_ver(b8_ver), ws_rep(b8_rep), ws_dec(b8_dec);
            lynx_exec_t ex8_e = pool8.make_exec(ws_enc.ptr, ws_enc.bytes);
            lynx_exec_t exa_e = adv4.make_exec(ws_enc.ptr, ws_enc.bytes);
            lynx_exec_t ex8_v = pool8.make_exec(ws_ver.ptr, ws_ver.bytes);
            lynx_exec_t ex8_r = pool8.make_exec(ws_rep.ptr, ws_rep.bytes);
            lynx_exec_t ex8_d = pool8.make_exec(ws_dec.ptr, ws_dec.bytes);

            const uint32_t t1 = 7u;
            const uint8_t* rep_in[80];
            AlignedBuf rep_1t(S), rep_out(S, 0x22u), sg0(S), sg1(S);
            uint8_t* rep_1t_outs[1] = {rep_1t.ptr};
            uint8_t* rep_outs[1] = {rep_out.ptr};
            uint64_t bytes_rd1 = 0u, bytes_rd8 = 0u;

            const uint32_t e4[4] = {0u, 31u, 64u, 79u};
            std::vector<AlignedBuf> dec_shards(n);
            uint8_t* dec_ptrs[80];
            for (uint32_t j = 0u; j < n; ++j) {
                CHECK_TRUE(dec_shards[j].alloc(S), sp.name);
                dec_ptrs[j] = dec_shards[j].ptr;
            }

            lynx_bench::alloc_audit_begin();
            CHECK_TRUE(lynx::cyclic::cyclic_engine_encode(eng, d_ptrs, p1_ptrs, S, ws1.ptr, ws1.bytes) == LYNX_SUCCESS, sp.name);
            for (uint32_t j = 0u; j < n; ++j) {
                rep_in[j] = (j == t1) ? nullptr : ref[j].ptr;
                if (j == e4[0] || j == e4[1] || j == e4[2] || j == e4[3]) {
                    std::memset(dec_shards[j].ptr, 0xAA, S);
                } else {
                    std::memcpy(dec_shards[j].ptr, ref[j].ptr, S);
                }
            }
            CHECK_TRUE(lynx::cyclic::cyclic_engine_encode_mt(eng, d_ptrs, p8_ptrs, S, &ex8_e, ws_enc.ptr, ws_enc.bytes) == LYNX_SUCCESS, sp.name);
            CHECK_TRUE(lynx::cyclic::cyclic_engine_encode_mt(eng, d_ptrs, padv_ptrs, S, &exa_e, ws_enc.ptr, ws_enc.bytes) == LYNX_SUCCESS, sp.name);
            CHECK_TRUE(lynx::cyclic::cyclic_engine_verify_stripe_mt(eng, all_ptrs, S, nullptr, &ex8_v, ws_ver.ptr, ws_ver.bytes) == LYNX_SUCCESS, sp.name);

            CHECK_TRUE(lynx::cyclic::cyclic_engine_repair(
                           eng, &t1, 1u, rep_in, rep_1t_outs, S, false, nullptr, ws1_rep.ptr, ws1_rep.bytes, &bytes_rd1) == LYNX_SUCCESS,
                       sp.name);
            CHECK_TRUE(lynx::cyclic::cyclic_engine_repair_mt(
                           eng, &t1, 1u, rep_in, rep_outs, S, false, nullptr, &ex8_r, ws_rep.ptr, ws_rep.bytes, &bytes_rd8) == LYNX_SUCCESS,
                       sp.name);
            if (sp.profile == LYNX_PROFILE_TRANSPOSE_FLAT_T16) {
                const uint32_t pair_sg[2] = {0u, 16u};
                const uint8_t* sg_in[80];
                for (uint32_t j = 0u; j < n; ++j) sg_in[j] = (j == 0u || j == 16u) ? nullptr : ref[j].ptr;
                uint8_t* sg_outs[2] = {sg0.ptr, sg1.ptr};
                CHECK_TRUE(lynx::cyclic::cyclic_engine_repair_mt(
                               eng, pair_sg, 2u, sg_in, sg_outs, S, false, nullptr, &ex8_r, ws_rep.ptr, ws_rep.bytes, nullptr) == LYNX_SUCCESS,
                           "230 same-group pair 8T");
            }
            CHECK_TRUE(lynx::cyclic::cyclic_engine_decode_mt(
                           eng, dec_ptrs, e4, 4u, S, LYNX_EC_BOUNDED_DISTANCE, false, nullptr,
                           &ex8_d, ws_dec.ptr, ws_dec.bytes, nullptr, nullptr) == LYNX_SUCCESS,
                       sp.name);
            CHECK_TRUE(check_zero_hot_alloc(lynx_bench::alloc_audit_end(), sp.name), sp.name);

            for (uint32_t pi = 0u; pi < r; ++pi) {
                CHECK_TRUE(std::memcmp(ref[k + pi].ptr, p8_ptrs[pi], S) == 0, sp.name);
                CHECK_TRUE(std::memcmp(ref[k + pi].ptr, padv_ptrs[pi], S) == 0, sp.name);
            }
            CHECK_TRUE(std::memcmp(rep_out.ptr, ref[t1].ptr, S) == 0 && bytes_rd8 == bytes_rd1, sp.name);
            if (sp.profile == LYNX_PROFILE_TRANSPOSE_FLAT_T16) {
                CHECK_TRUE(std::memcmp(sg0.ptr, ref[0].ptr, S) == 0 && std::memcmp(sg1.ptr, ref[16].ptr, S) == 0,
                           "230 same-group pair 8T bit-exact");
            }
            for (uint32_t j = 0u; j < n; ++j) {
                CHECK_TRUE(std::memcmp(dec_ptrs[j], ref[j].ptr, S) == 0, sp.name);
            }
            ++contenders_tested;
        }
    }

    /* ---- Family 3: All 18 LRC Arena Contenders (300..309, 1001..1009 incl. 1004 5B & 8B) ---- */
    {
        using namespace lynx_internal::lrc;
        struct LrcSpec {
            const char*     name;
            LrcArenaVariant var;
            uint32_t        k;
            uint32_t        l;
            uint32_t        r;
            Frob16KeyMode   key_mode;
        };
        static const LrcSpec lrc_specs[18] = {
            {"lrc300_12_2_2",     LRC_VAR_P300_SUMRANK,              12u, 2u, 2u, FROB16_KEY_5B_PACKED},
            {"lrc300_16_2_4",     LRC_VAR_P300_SUMRANK,              16u, 2u, 4u, FROB16_KEY_5B_PACKED},
            {"lrc300_32_4_4",     LRC_VAR_P300_SUMRANK,              32u, 4u, 4u, FROB16_KEY_5B_PACKED},
            {"lrc301_12_2_2",     LRC_VAR_P301_CAUCHY,               12u, 2u, 2u, FROB16_KEY_5B_PACKED},
            {"lrc301_16_2_4",     LRC_VAR_P301_CAUCHY,               16u, 2u, 4u, FROB16_KEY_5B_PACKED},
            {"lrc305_16_2_3",     LRC_VAR_P305_H3_CERTIFIED,         16u, 2u, 3u, FROB16_KEY_5B_PACKED},
            {"lrc308_16_2_4",     LRC_VAR_P308_H4_ORBIT,             16u, 2u, 4u, FROB16_KEY_5B_PACKED},
            {"lrc309_16_2_4",     LRC_VAR_P309_H4_SHIFT4,            16u, 2u, 4u, FROB16_KEY_5B_PACKED},
            {"lrc1001_as_lw",     LRC_VAR_ARENA_AS_PACK4_LW,         16u, 2u, 4u, FROB16_KEY_5B_PACKED},
            {"lrc1002_as_rf",     LRC_VAR_ARENA_AS_PACK4_RF,         16u, 2u, 4u, FROB16_KEY_5B_PACKED},
            {"lrc1003_frob16_od", LRC_VAR_ARENA_FROB16_ONDEMAND,     32u, 4u, 4u, FROB16_KEY_5B_PACKED},
            {"lrc1004_frob16_5b", LRC_VAR_ARENA_FROB16_ORBIT_SORTED, 32u, 4u, 4u, FROB16_KEY_5B_PACKED},
            {"lrc1004_frob16_8b", LRC_VAR_ARENA_FROB16_ORBIT_SORTED, 32u, 4u, 4u, FROB16_KEY_8B_U64},
            {"lrc1005_d32",       LRC_VAR_ARENA_D32_TRANSPOSE,       32u, 4u, 4u, FROB16_KEY_5B_PACKED},
            {"lrc1006_a32",       LRC_VAR_ARENA_A32_TRANSPOSE,       32u, 4u, 4u, FROB16_KEY_5B_PACKED},
            {"lrc1007_d64",       LRC_VAR_ARENA_D64_TRANSPOSE,       64u, 8u, 8u, FROB16_KEY_5B_PACKED},
            {"lrc1008_a64",       LRC_VAR_ARENA_A64_TRANSPOSE,       64u, 8u, 8u, FROB16_KEY_5B_PACKED},
            {"lrc1009_scalar64",  LRC_VAR_ARENA_SCALAR_64_8_8,       64u, 8u, 8u, FROB16_KEY_5B_PACKED}
        };

        AlignedBuf frob5_mem(frob16_orbit_storage_bytes(FROB16_KEY_5B_PACKED));
        AlignedBuf frob8_mem(frob16_orbit_storage_bytes(FROB16_KEY_8B_U64));
        AlignedBuf frob_scr(frob16_orbit_build_scratch_bytes());
        Frob16OrbitTable tbl5{}, tbl8{};
        lynx_bench::alloc_audit_begin();
        CHECK_TRUE(frob16_orbit_table_build(
                       FROB16_SEED_KUMMER_VK, FROB16_KEY_5B_PACKED,
                       frob5_mem.ptr, frob5_mem.bytes, frob_scr.ptr, frob_scr.bytes, &tbl5, nullptr) == LYNX_SUCCESS,
                   "build frob16 5B");
        CHECK_TRUE(frob16_orbit_table_build(
                       FROB16_SEED_KUMMER_VK, FROB16_KEY_8B_U64,
                       frob8_mem.ptr, frob8_mem.bytes, frob_scr.ptr, frob_scr.bytes, &tbl8, nullptr) == LYNX_SUCCESS,
                   "build frob16 8B");
        CHECK_TRUE(check_zero_hot_alloc(lynx_bench::alloc_audit_end(), "frob16_orbit_table_build"), "frob16 zero alloc");

        lynx_hash_t wh{};
        fill_prng(wh.bytes, sizeof(wh.bytes), 0x4C5243ULL);

        for (const auto& sp : lrc_specs) {
            LrcPlan plan{};
            CHECK_TRUE(lrc_plan_init(sp.var, sp.k, sp.l, sp.r, &wh, &plan) == LYNX_SUCCESS, sp.name);
            if (sp.var == LRC_VAR_ARENA_FROB16_ORBIT_SORTED) {
                const Frob16OrbitTable* tbl = (sp.key_mode == FROB16_KEY_5B_PACKED) ? &tbl5 : &tbl8;
                CHECK_TRUE(lrc_plan_attach_frob16_orbit_table(&plan, tbl) == LYNX_SUCCESS, sp.name);
            }

            const std::size_t S = 65536u;
            const uint32_t k = plan.k, l = plan.l, r = plan.r, n = plan.n, alpha = plan.alpha;
            const std::size_t pkt_b = S / alpha;

            std::vector<AlignedBuf> ref(n), loc8(l), glob8(r), loc_adv(l), glob_adv(r);
            const uint8_t* d_ptrs[80];
            uint8_t* l1[16], *g1[16], *l8[16], *g8[16], *la[16], *ga[16];
            const uint8_t* all_ptrs[96];

            for (uint32_t i = 0u; i < n; ++i) {
                CHECK_TRUE(ref[i].alloc(S), sp.name);
                if (i < k) {
                    fill_prng(ref[i].ptr, S, 0x300000ULL + i + contenders_tested * 71ULL);
                    d_ptrs[i] = ref[i].ptr;
                } else if (i < k + l) {
                    const uint32_t li = i - k;
                    CHECK_TRUE(loc8[li].alloc(S) && loc_adv[li].alloc(S), sp.name);
                    l1[li] = ref[i].ptr;
                    l8[li] = loc8[li].ptr;
                    la[li] = loc_adv[li].ptr;
                } else {
                    const uint32_t gi = i - (k + l);
                    CHECK_TRUE(glob8[gi].alloc(S) && glob_adv[gi].alloc(S), sp.name);
                    g1[gi] = ref[i].ptr;
                    g8[gi] = glob8[gi].ptr;
                    ga[gi] = glob_adv[gi].ptr;
                }
                all_ptrs[i] = ref[i].ptr;
            }

            AlignedBuf ws1_enc(lrc_workspace_bytes(&plan, LRC_OP_ENCODE, S));
            AlignedBuf ws8_enc(lrc_workspace_bytes_mt(&plan, LRC_OP_ENCODE, S, 8u));
            AlignedBuf ws8_ver(lrc_workspace_bytes_mt(&plan, LRC_OP_VERIFY, S, 8u));
            AlignedBuf ws8_rep(lrc_workspace_bytes_mt(&plan, LRC_OP_REPAIR_SUBPKT, S, 8u));
            AlignedBuf ws8_dec(lrc_workspace_bytes_mt(&plan, LRC_OP_DECODE, S, 8u));

            lynx_exec_t ex8_e = pool8.make_exec(ws8_enc.ptr, ws8_enc.bytes);
            lynx_exec_t exa_e = adv4.make_exec(ws8_enc.ptr, ws8_enc.bytes);
            lynx_exec_t ex8_v = pool8.make_exec(ws8_ver.ptr, ws8_ver.bytes);
            lynx_exec_t ex8_r = pool8.make_exec(ws8_rep.ptr, ws8_rep.bytes);
            lynx_exec_t ex8_d = pool8.make_exec(ws8_dec.ptr, ws8_dec.bytes);

            const uint32_t pair_e[2] = {0u, 1u};
            LrcRepairPlan rp{};
            CHECK_TRUE(lrc_plan_repair(&plan, pair_e, 2u, &rp) == LYNX_SUCCESS, sp.name);
            const uint32_t dec_e[3] = {0u, 1u, k};

            std::vector<const uint8_t*> h_pkts(static_cast<std::size_t>(n) * alpha, nullptr);
            AlignedBuf r0(S), r1(S), d0(S), d1(S), d2(S);
            uint8_t* routs[2] = {r0.ptr, r1.ptr};
            uint8_t* douts[3] = {d0.ptr, d1.ptr, d2.ptr};
            const uint8_t* dec_in[96];

            lynx_bench::alloc_audit_begin();
            CHECK_TRUE(lrc_encode(&plan, kt, d_ptrs, l1, g1, S, ws1_enc.ptr, ws1_enc.bytes) == LYNX_SUCCESS, sp.name);
            CHECK_TRUE(lrc_encode_mt(&plan, kt, d_ptrs, l8, g8, S, &ex8_e, ws8_enc.ptr, ws8_enc.bytes) == LYNX_SUCCESS, sp.name);
            CHECK_TRUE(lrc_encode_mt(&plan, kt, d_ptrs, la, ga, S, &exa_e, ws8_enc.ptr, ws8_enc.bytes) == LYNX_SUCCESS, sp.name);
            CHECK_TRUE(lrc_verify_mt(&plan, kt, all_ptrs, S, &ex8_v, ws8_ver.ptr, ws8_ver.bytes) == LYNX_SUCCESS, sp.name);

            ref[k - 1u].ptr[S - 19u] ^= 0x10u;
            CHECK_TRUE(lrc_verify_mt(&plan, kt, all_ptrs, S, &ex8_v, ws8_ver.ptr, ws8_ver.bytes) == LYNX_INTEGRITY_FAILURE, sp.name);
            ref[k - 1u].ptr[S - 19u] ^= 0x10u;

            for (uint32_t node = 0u; node < n; ++node) {
                for (uint32_t u = 0u; u < alpha; ++u) {
                    const uint32_t idx = node * alpha + u;
                    if (rp.helper_mask[idx] != 0u) {
                        h_pkts[idx] = ref[node].ptr + static_cast<std::size_t>(u) * pkt_b;
                    }
                }
                dec_in[node] = (node == dec_e[0] || node == dec_e[1] || node == dec_e[2]) ? nullptr : ref[node].ptr;
            }
            CHECK_TRUE(lrc_repair_subpackets_mt(
                           &plan, kt, pair_e, 2u, h_pkts.data(), routs, S, &ex8_r, ws8_rep.ptr, ws8_rep.bytes) == LYNX_SUCCESS,
                       sp.name);
            CHECK_TRUE(lrc_decode_erased_mt(
                           &plan, kt, dec_e, 3u, dec_in, douts, S, &ex8_d, ws8_dec.ptr, ws8_dec.bytes) == LYNX_SUCCESS,
                       sp.name);
            CHECK_TRUE(check_zero_hot_alloc(lynx_bench::alloc_audit_end(), sp.name), sp.name);

            for (uint32_t li = 0u; li < l; ++li) {
                CHECK_TRUE(std::memcmp(ref[k + li].ptr, loc8[li].ptr, S) == 0, sp.name);
                CHECK_TRUE(std::memcmp(ref[k + li].ptr, loc_adv[li].ptr, S) == 0, sp.name);
            }
            for (uint32_t gi = 0u; gi < r; ++gi) {
                CHECK_TRUE(std::memcmp(ref[k + l + gi].ptr, glob8[gi].ptr, S) == 0, sp.name);
                CHECK_TRUE(std::memcmp(ref[k + l + gi].ptr, glob_adv[gi].ptr, S) == 0, sp.name);
            }
            CHECK_TRUE(std::memcmp(r0.ptr, ref[0].ptr, S) == 0 && std::memcmp(r1.ptr, ref[1].ptr, S) == 0, sp.name);
            CHECK_TRUE(std::memcmp(d0.ptr, ref[0].ptr, S) == 0 &&
                       std::memcmp(d1.ptr, ref[1].ptr, S) == 0 &&
                       std::memcmp(d2.ptr, ref[k].ptr, S) == 0, sp.name);
            ++contenders_tested;
        }
    }

    CHECK_TRUE(contenders_tested == 29u, "verified all 29/29 Arena contenders");
    return true;
}

/* ========================================================================== */
/* Optional --bench Mode: Concrete Before/After Ripper Measurements           */
/* ========================================================================== */

void run_wave3_benchmarks() {
    using Clock = std::chrono::steady_clock;
    std::printf("\n=== Wave-3 Lynx Infrastructure Benchmarks (S = 1 MiB) ===\n");

    /* 1. LX-308 at S = 1 MiB: RAM & Forged-Digest Latency */
    {
        using namespace lynx_internal::lrc;
        lynx_hash_t wh{};
        fill_prng(wh.bytes, sizeof(wh.bytes), 0x308BEEFULL);
        LrcPlan p308{}, p309{};
        (void)lrc_plan_init(LRC_VAR_P308_H4_ORBIT, 16u, 2u, 4u, &wh, &p308);
        (void)lrc_plan_init(LRC_VAR_P309_H4_SHIFT4, 16u, 2u, 4u, &wh, &p309);
        const std::size_t S = 1048576u;
        const std::size_t ws308 = lrc_workspace_bytes(&p308, LRC_OP_ENCODE, S);
        const std::size_t ws309 = lrc_workspace_bytes(&p309, LRC_OP_ENCODE, S);
        std::printf("[LX-308 RAM] LRC308 LRC_OP_ENCODE(1 MiB) = %.1f KiB (was 20505.6 KiB)\n",
                    static_cast<double>(ws308) / 1024.0);
        std::printf("[LX-308 RAM] LRC309 LRC_OP_ENCODE(1 MiB) = %.1f KiB (was 13337.6 KiB)\n",
                    static_cast<double>(ws309) / 1024.0);

        const auto* kt = &lynx_internal::active_kernel_table();
        std::vector<AlignedBuf> clean(22u), work(22u);
        const uint8_t* d_ptrs[16];
        uint8_t* l_ptrs[2], *g_ptrs[4];
        lynx_ro_t data_ro[16];
        lynx_rw_t rw[22];
        for (uint32_t i = 0u; i < 22u; ++i) {
            clean[i].alloc(S);
            work[i].alloc(S);
            if (i < 16u) {
                fill_prng(clean[i].ptr, S, 0x777ULL + i);
                d_ptrs[i] = clean[i].ptr;
                data_ro[i] = {clean[i].ptr, S};
            }
            rw[i] = {work[i].ptr, S};
        }
        l_ptrs[0] = clean[16].ptr; l_ptrs[1] = clean[17].ptr;
        for (uint32_t j = 0u; j < 4u; ++j) g_ptrs[j] = clean[18u + j].ptr;
        AlignedBuf ws_e(ws308), ws_l(lrc_workspace_bytes(&p308, LRC_OP_LOCATE_EC, S));
        (void)lrc_encode(&p308, kt, d_ptrs, l_ptrs, g_ptrs, S, ws_e.ptr, ws_e.bytes);

        lynx_hash_t dig{};
        (void)lynx_internal::integrity::compute_stripe_digest(wh, 1ULL, 1ULL, data_ro, 16u, S, &dig);
        lynx_integrity_t forged = init_abi<lynx_integrity_t>();
        forged.scheme          = LYNX_STRIPE_SHA256;
        forged.stripe_id       = 1ULL;
        forged.generation      = 1ULL;
        forged.expected_digest = dig;
        forged.expected_digest.bytes[0] ^= 0xFFu;

        auto time_forged = [&](const char* label, const uint32_t* nodes, uint32_t w) {
            for (uint32_t i = 0u; i < 22u; ++i) std::memcpy(work[i].ptr, clean[i].ptr, S);
            for (uint32_t j = 0u; j < w; ++j) work[nodes[j]].ptr[123] ^= static_cast<uint8_t>(0x55u + j * 17u);
            lynx_error_report_t rep = init_abi<lynx_error_report_t>();
            const auto t0 = Clock::now();
            const LynxResult rc = lrc_p308_auth_locate_e3(&p308, kt, &forged, rw, S, &rep, true, ws_l.ptr, ws_l.bytes);
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            std::printf("[LX-308 VTC] Forged-digest %-18s -> rc=%d in %.2f ms (was ~3715 ms)\n",
                        label, static_cast<int>(rc), ms);
        };
        const uint32_t n1[1] = {5u};
        const uint32_t n2[2] = {1u, 9u};
        const uint32_t n3[3] = {2u, 11u, 19u};
        time_forged("w=1 {5}", n1, 1u);
        time_forged("w=2 {1,9} (0=0)", n2, 2u);
        time_forged("w=3 {2,11,19}", n3, 3u);
    }

    /* 2. LX-3 Multi-Buffer SHA-256 Throughput (16 x 256 KiB = 4 MiB per batch) */
    {
        using namespace lynx_internal::integrity;
        constexpr std::size_t kCnt = 16u;
        constexpr std::size_t kLen = 262144u;
        lynx_hash_t wh{};
        fill_prng(wh.bytes, sizeof(wh.bytes), 0x1234ULL);
        std::vector<AlignedBuf> leaves_buf(kCnt);
        uint64_t gens[kCnt];
        lynx_range_t ranges[kCnt];
        lynx_ro_t payloads[kCnt];
        lynx_hash_t out[kCnt];
        for (std::size_t i = 0u; i < kCnt; ++i) {
            leaves_buf[i].alloc(kLen);
            fill_prng(leaves_buf[i].ptr, kLen, 0x8880ULL + i);
            gens[i] = 1ULL;
            ranges[i] = {static_cast<uint32_t>(i), LYNX_STORED, 0ULL, kLen};
            payloads[i] = {leaves_buf[i].ptr, kLen};
        }
        struct IsaEntry { const char* name; LynxCpuIsa isa; };
        const IsaEntry isas[] = {
            {"SCALAR (1-lane)",  LYNX_ISA_SCALAR},
            {"SSSE3  (4-lane)",  LYNX_ISA_SSSE3},
            {"AVX2   (8-lane)",  LYNX_ISA_AVX2},
            {"AVX512 (16-lane)", LYNX_ISA_AVX512}
        };
        for (const auto& ie : isas) {
            if (!lynx_internal::isa_is_supported(ie.isa)) continue;
            (void)compute_leaf_digests_batch(wh, 1ULL, gens, ranges, payloads, kCnt, out, ie.isa);
            constexpr int kReps = 12;
            const auto t0 = Clock::now();
            for (int r = 0; r < kReps; ++r) {
                (void)compute_leaf_digests_batch(wh, 1ULL, gens, ranges, payloads, kCnt, out, ie.isa);
            }
            const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
            const double gbps = (static_cast<double>(kCnt * kLen) * kReps) / sec / 1e9;
            std::printf("[LX-3 SHA-256] %-17s 16 x 256 KiB leaves: %.3f GB/s\n", ie.name, gbps);
        }
    }

    /* 3. LX-MT Scaling (1T vs 4T vs 8T at S = 1 MiB) */
    {
        FixedThreadPool p4(4u), p8(8u);
        const LynxCpuIsa isa = lynx_detected_isa();
        const auto* kt = &lynx_internal::active_kernel_table();
        const std::size_t S = 1048576u;

        /* 3a. Clay 101 Shared16 (16+4) */
        {
            lynx_config_t cfg = init_abi<lynx_config_t>();
            cfg.family  = LYNX_CODE_CLAY;
            cfg.profile = LYNX_CLAY_SHARED16;
            cfg.layout  = LYNX_LAYOUT_SHARED_ROTATE;
            cfg.k = 16u; cfg.r = 4u; cfg.shard_bytes = S;
            lynx_clay::ClayEnginePlan eng{};
            (void)lynx_clay::clay_engine_init(&cfg, isa, &eng);
            const std::size_t sub_b = S / eng.base.geom.alpha;

            std::vector<AlignedBuf> sh(20u);
            const uint8_t* d[16]; uint8_t* p[4];
            for (uint32_t i = 0u; i < 20u; ++i) {
                sh[i].alloc(S);
                fill_prng(sh[i].ptr, S, 0xC101ULL + i);
                if (i < 16u) d[i] = sh[i].ptr; else p[i - 16u] = sh[i].ptr;
            }
            AlignedBuf ws(lynx_clay::clay_engine_workspace_bytes_mt(&eng, lynx_clay::CLAY_ENGINE_OP_ENCODE, sub_b, 0u, 8u));
            lynx_exec_t e1 = init_abi<lynx_exec_t>(); e1.workers = 1u; e1.workspace = {ws.ptr, ws.bytes};
            lynx_exec_t e4 = p4.make_exec(ws.ptr, ws.bytes);
            lynx_exec_t e8 = p8.make_exec(ws.ptr, ws.bytes);

            auto bench_clay_enc = [&](lynx_exec_t* ex) {
                (void)lynx_clay::clay_engine_encode_mt(&eng, d, p, sub_b, ex, ws.ptr, ws.bytes);
                constexpr int kReps = 20;
                const auto t0 = Clock::now();
                for (int r = 0; r < kReps; ++r) {
                    (void)lynx_clay::clay_engine_encode_mt(&eng, d, p, sub_b, ex, ws.ptr, ws.bytes);
                }
                const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
                return (16.0 * static_cast<double>(S) * kReps) / sec / 1e9;
            };
            const double g1 = bench_clay_enc(&e1);
            const double g4 = bench_clay_enc(&e4);
            const double g8 = bench_clay_enc(&e8);
            std::printf("[LX-MT Clay101 16+4 Encode]   1T=%.2f GB/s | 4T=%.2f GB/s (%.2fx) | 8T=%.2f GB/s (%.2fx)\n",
                        g1, g4, g4 / g1, g8, g8 / g1);
        }

        /* 3b. Wide 230 Flat-T16 (64+16) */
        {
            lynx_config_t cfg = init_abi<lynx_config_t>();
            cfg.family  = LYNX_CODE_WIDE;
            cfg.profile = LYNX_PROFILE_TRANSPOSE_FLAT_T16;
            cfg.layout  = LYNX_LAYOUT_LINEAR;
            cfg.k = 64u; cfg.r = 16u; cfg.shard_bytes = S;
            lynx::cyclic::CyclicEnginePlan eng{};
            (void)lynx::cyclic::cyclic_engine_init(&eng, &cfg, isa);

            std::vector<AlignedBuf> sh(80u);
            const uint8_t* d[64]; uint8_t* p[16];
            for (uint32_t i = 0u; i < 80u; ++i) {
                sh[i].alloc(S);
                fill_prng(sh[i].ptr, S, 0x230ULL + i);
                if (i < 64u) d[i] = sh[i].ptr; else p[i - 64u] = sh[i].ptr;
            }
            std::size_t wsb = 0u;
            (void)lynx::cyclic::cyclic_engine_workspace_bytes_mt(eng, lynx::cyclic::CYCLIC_OP_ENCODE, S, 8u, &wsb);
            AlignedBuf ws(wsb);
            lynx_exec_t e1 = init_abi<lynx_exec_t>(); e1.workers = 1u; e1.workspace = {ws.ptr, ws.bytes};
            lynx_exec_t e4 = p4.make_exec(ws.ptr, ws.bytes);
            lynx_exec_t e8 = p8.make_exec(ws.ptr, ws.bytes);

            auto bench_230_enc = [&](lynx_exec_t* ex) {
                (void)lynx::cyclic::cyclic_engine_encode_mt(eng, d, p, S, ex, ws.ptr, ws.bytes);
                constexpr int kReps = 10;
                const auto t0 = Clock::now();
                for (int r = 0; r < kReps; ++r) {
                    (void)lynx::cyclic::cyclic_engine_encode_mt(eng, d, p, S, ex, ws.ptr, ws.bytes);
                }
                const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
                return (64.0 * static_cast<double>(S) * kReps) / sec / 1e9;
            };
            const double g1 = bench_230_enc(&e1);
            const double g4 = bench_230_enc(&e4);
            const double g8 = bench_230_enc(&e8);
            std::printf("[LX-MT Wide230 64+16 Encode]  1T=%.2f GB/s | 4T=%.2f GB/s (%.2fx) | 8T=%.2f GB/s (%.2fx)\n",
                        g1, g4, g4 / g1, g8, g8 / g1);
        }

        /* 3c. LRC 308 Orbit-1B (16+2+4) & LRC 1008 A64 (64+8+8) */
        {
            using namespace lynx_internal::lrc;
            lynx_hash_t wh{};
            LrcPlan plan{};
            (void)lrc_plan_init(LRC_VAR_P308_H4_ORBIT, 16u, 2u, 4u, &wh, &plan);
            std::vector<AlignedBuf> sh(22u);
            const uint8_t* d[16]; uint8_t* l[2]; uint8_t* g[4];
            for (uint32_t i = 0u; i < 22u; ++i) {
                sh[i].alloc(S);
                fill_prng(sh[i].ptr, S, 0x3080ULL + i);
                if (i < 16u) d[i] = sh[i].ptr;
                else if (i < 18u) l[i - 16u] = sh[i].ptr;
                else g[i - 18u] = sh[i].ptr;
            }
            AlignedBuf ws(lrc_workspace_bytes_mt(&plan, LRC_OP_ENCODE, S, 8u));
            lynx_exec_t e1 = init_abi<lynx_exec_t>(); e1.workers = 1u; e1.workspace = {ws.ptr, ws.bytes};
            lynx_exec_t e4 = p4.make_exec(ws.ptr, ws.bytes);
            lynx_exec_t e8 = p8.make_exec(ws.ptr, ws.bytes);

            auto bench_308_enc = [&](lynx_exec_t* ex) {
                (void)lrc_encode_mt(&plan, kt, d, l, g, S, ex, ws.ptr, ws.bytes);
                constexpr int kReps = 30;
                const auto t0 = Clock::now();
                for (int r = 0; r < kReps; ++r) {
                    (void)lrc_encode_mt(&plan, kt, d, l, g, S, ex, ws.ptr, ws.bytes);
                }
                const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
                return (16.0 * static_cast<double>(S) * kReps) / sec / 1e9;
            };
            const double g1 = bench_308_enc(&e1);
            const double g4 = bench_308_enc(&e4);
            const double g8 = bench_308_enc(&e8);
            std::printf("[LX-MT LRC308 16+2+4 Encode]  1T=%.2f GB/s | 4T=%.2f GB/s (%.2fx) | 8T=%.2f GB/s (%.2fx)\n",
                        g1, g4, g4 / g1, g8, g8 / g1);
        }
    }

    /* 4. TB-4: L12 15-Scale vs 19-Scale vs 52/45-Scale gf8_matvec ABBA (SSSE3, AVX2 & non-GFNI AVX512) */
    {
        static const uint8_t kAgD64[8][8] = {
            {0x01u, 0x98u, 0x4Eu, 0x0Au, 0x99u, 0xD6u, 0x44u, 0x93u},
            {0x01u, 0x4Eu, 0x99u, 0x44u, 0x4Fu, 0xD7u, 0xDDu, 0x0Bu},
            {0x01u, 0x0Au, 0x44u, 0x92u, 0xDDu, 0x01u, 0x0Au, 0x44u},
            {0x01u, 0x99u, 0x4Fu, 0xDDu, 0x98u, 0xD6u, 0x92u, 0x45u},
            {0x01u, 0xD6u, 0xD7u, 0x01u, 0xD6u, 0xD7u, 0x01u, 0xD6u},
            {0x01u, 0x44u, 0xDDu, 0x0Au, 0x92u, 0x01u, 0x44u, 0xDDu},
            {0x01u, 0x93u, 0x0Bu, 0x44u, 0x45u, 0xD6u, 0xDDu, 0x99u},
            {0x01u, 0x4Fu, 0x98u, 0x92u, 0x4Eu, 0xD7u, 0x0Au, 0xDCu}
        };
        constexpr std::size_t kB = 512u;
        constexpr int kIters = 20000;
        AlignedBuf bufs_ev[8], bufs_od[8], bufs_out[8];
        for (uint32_t i = 0u; i < 8u; ++i) {
            bufs_ev[i].alloc(kB); bufs_od[i].alloc(kB); bufs_out[i].alloc(kB);
            fill_prng(bufs_ev[i].ptr, kB, 0xA600ULL + i);
            fill_prng(bufs_od[i].ptr, kB, 0xA700ULL + i);
        }
        const LynxCpuIsa tb4_isas[3] = {LYNX_ISA_SSSE3, LYNX_ISA_AVX2, LYNX_ISA_AVX512};
        const char* tb4_names[3]     = {"SSSE3", "AVX2", "AVX512(no-GFNI)"};
        for (uint32_t ii = 0u; ii < 3u; ++ii) {
            if (!lynx_internal::isa_is_supported(tb4_isas[ii])) continue;
            const auto* kti = lynx_internal::kernel_table_for_isa(tb4_isas[ii]);
            for (uint32_t a64 = 0u; a64 < 2u; ++a64) {
                const uint32_t nc = a64 ? 7u : 8u;
                const uint8_t* iev[8]{}; const uint8_t* iod[8]{}; uint8_t* out8[8]{};
                for (uint32_t c = 0u; c < nc; ++c) { iev[c] = bufs_ev[c].ptr; iod[c] = bufs_od[c].ptr; }
                for (uint32_t r = 0u; r < 8u; ++r) out8[r] = bufs_out[r].ptr;
                uint8_t mev[4 * 8]{}, mod[4 * 8]{};
                for (uint32_t r = 0u; r < 4u; ++r) {
                    for (uint32_t c = 0u; c < nc; ++c) {
                        mev[r * nc + c] = kAgD64[c][2u * r];
                        mod[r * nc + c] = kAgD64[c][2u * r + 1u];
                    }
                }
                uint8_t* oev[4] = {out8[0], out8[2], out8[4], out8[6]};
                uint8_t* ood[4] = {out8[1], out8[3], out8[5], out8[7]};

                auto run_mv = [&]() {
                    const auto t0 = Clock::now();
                    for (int it = 0; it < kIters; ++it) {
                        kti->gf8_matvec(mev, 4u, nc, iev, oev, kB, false);
                        kti->gf8_matvec(mod, 4u, nc, iod, ood, kB, false);
                    }
                    return std::chrono::duration<double>(Clock::now() - t0).count();
                };
                auto run_sub = [&](bool u15) {
                    const auto t0 = Clock::now();
                    for (int it = 0; it < kIters; ++it) {
                        kti->moore64_ag_sub(u15, iev, iod, out8, kB);
                    }
                    return std::chrono::duration<double>(Clock::now() - t0).count();
                };
                (void)run_mv(); (void)run_sub(false); (void)run_sub(true);
                const double t_mv = 0.5 * (run_mv() + run_mv());
                const double t_19 = 0.5 * (run_sub(false) + run_sub(false));
                const double t_15 = 0.5 * (run_sub(true) + run_sub(true));
                const double bytes_tot = static_cast<double>(2u * nc * kB) * kIters;
                std::printf("[TB-4 L12 %-15s %s] matvec=%.2f GB/s | 19-scale=%.2f GB/s (%.2fx) | 15-scale=%.2f GB/s (%.2fx)\n",
                            tb4_names[ii], a64 ? "A64" : "D64",
                            bytes_tot / t_mv / 1e9,
                            bytes_tot / t_19 / 1e9, t_mv / t_19,
                            bytes_tot / t_15 / 1e9, t_mv / t_15);
            }
        }
    }

    /* 5. TB-2: LRC 1003 (2 KiB LUT + 1x1/2x2 inv) vs LRC 1004 (8.89/9.61 MiB Orbit Table) on 10,000 Rotating 4-Loss Masks */
    {
        using namespace lynx_internal::lrc;
        const auto* kt = &lynx_internal::active_kernel_table();
        lynx_hash_t wh{};
        LrcPlan p1003{}, p1004_5b{}, p1004_8b{};
        (void)lrc_plan_init(LRC_VAR_ARENA_FROB16_ONDEMAND,     32u, 4u, 4u, &wh, &p1003);
        (void)lrc_plan_init(LRC_VAR_ARENA_FROB16_ORBIT_SORTED, 32u, 4u, 4u, &wh, &p1004_5b);
        (void)lrc_plan_init(LRC_VAR_ARENA_FROB16_ORBIT_SORTED, 32u, 4u, 4u, &wh, &p1004_8b);

        const std::size_t st_5b = frob16_orbit_storage_bytes(FROB16_KEY_5B_PACKED);
        const std::size_t st_8b = frob16_orbit_storage_bytes(FROB16_KEY_8B_U64);
        const std::size_t sc_b  = frob16_orbit_build_scratch_bytes();
        AlignedBuf mem_5b(st_5b), mem_8b(st_8b), mem_sc(sc_b);
        Frob16OrbitTable tbl_5b{}, tbl_8b{};
        (void)frob16_orbit_table_build(FROB16_SEED_KUMMER_VK, FROB16_KEY_5B_PACKED,
                                           mem_5b.ptr, mem_5b.bytes, mem_sc.ptr, mem_sc.bytes, &tbl_5b, nullptr);
        (void)frob16_orbit_table_build(FROB16_SEED_KUMMER_VK, FROB16_KEY_8B_U64,
                                           mem_8b.ptr, mem_8b.bytes, mem_sc.ptr, mem_sc.bytes, &tbl_8b, nullptr);
        (void)lrc_plan_attach_frob16_orbit_table(&p1004_5b, &tbl_5b);
        (void)lrc_plan_attach_frob16_orbit_table(&p1004_8b, &tbl_8b);

        std::vector<uint32_t> masks4;
        masks4.reserve(10000u * 4u);
        for (uint32_t a = 0u; a < 32u && masks4.size() < 40000u; ++a) {
            for (uint32_t b = a + 1u; b < 32u && masks4.size() < 40000u; ++b) {
                for (uint32_t c = b + 1u; c < 32u && masks4.size() < 40000u; ++c) {
                    for (uint32_t d = c + 1u; d < 32u && masks4.size() < 40000u; ++d) {
                        uint32_t gcnt[4] = {};
                        ++gcnt[a >> 3u]; ++gcnt[b >> 3u]; ++gcnt[c >> 3u]; ++gcnt[d >> 3u];
                        uint32_t ex = 0u;
                        for (uint32_t g = 0u; g < 4u; ++g) if (gcnt[g] > 1u) ex += (gcnt[g] - 1u);
                        if (ex >= 2u) {
                            masks4.push_back(a); masks4.push_back(b);
                            masks4.push_back(c); masks4.push_back(d);
                        }
                    }
                }
            }
        }
        const std::size_t n_masks = masks4.size() / 4u;

        std::vector<AlignedBuf> sh(40u);
        const uint8_t* d_in[32]; uint8_t* l_out[4]; uint8_t* g_out[4];
        for (uint32_t i = 0u; i < 40u; ++i) {
            sh[i].alloc(65536u);
            fill_prng(sh[i].ptr, 65536u, 0x1003ULL + i);
            if (i < 32u) d_in[i] = sh[i].ptr;
            else if (i < 36u) l_out[i - 32u] = sh[i].ptr;
            else g_out[i - 36u] = sh[i].ptr;
        }
        AlignedBuf ws_enc(lrc_workspace_bytes(&p1003, LRC_OP_ENCODE, 65536u));
        AlignedBuf ws_dec(lrc_workspace_bytes(&p1003, LRC_OP_DECODE, 65536u));
        AlignedBuf o0(65536u), o1(65536u), o2(65536u), o3(65536u);
        uint8_t* outs[4] = {o0.ptr, o1.ptr, o2.ptr, o3.ptr};

        const std::size_t sizes[3] = {4096u, 16384u, 65536u};
        std::printf("[TB-2 RAM] 1003=2.0 KiB static LUT | 1004-5B=%.2f MiB | 1004-8B=%.2f MiB (masks=%zu)\n",
                    static_cast<double>(st_5b) / (1024.0 * 1024.0),
                    static_cast<double>(st_8b) / (1024.0 * 1024.0),
                    n_masks);
        for (std::size_t sb : sizes) {
            (void)lrc_encode(&p1003, kt, d_in, l_out, g_out, sb, ws_enc.ptr, ws_enc.bytes);
            const std::size_t run_m = (sb <= 16384u) ? n_masks : 2500u;
            auto bench_plan = [&](const LrcPlan* pl) {
                const auto t0 = Clock::now();
                for (std::size_t m = 0u; m < run_m; ++m) {
                    const uint32_t* er = &masks4[m * 4u];
                    const uint8_t* in_s[40];
                    for (uint32_t i = 0u; i < 40u; ++i) in_s[i] = sh[i].ptr;
                    for (uint32_t j = 0u; j < 4u; ++j) in_s[er[j]] = nullptr;
                    (void)lrc_decode_erased(pl, kt, er, 4u, in_s, outs, sb, ws_dec.ptr, ws_dec.bytes);
                }
                return std::chrono::duration<double>(Clock::now() - t0).count();
            };
            const double t3a = bench_plan(&p1003);
            const double t5a = bench_plan(&p1004_5b);
            const double t8a = bench_plan(&p1004_8b);
            const double t3b = bench_plan(&p1003);
            const double t3 = 0.5 * (t3a + t3b);
            const double bytes_d = 32.0 * static_cast<double>(sb) * static_cast<double>(run_m);
            std::printf("[TB-2 S=%2zu KiB %zu rot-masks] 1003=%.2f GB/s (%.2f us) | 1004-5B=%.2f GB/s (T1004/T1003=%.3f) | 1004-8B=%.2f GB/s (T1004/T1003=%.3f)\n",
                        sb / 1024u, run_m,
                        bytes_d / t3 / 1e9, (t3 * 1e6) / static_cast<double>(run_m),
                        bytes_d / t5a / 1e9, t5a / t3,
                        bytes_d / t8a / 1e9, t8a / t3);
        }
    }

    /* 6. C5: LRC1007/1008 63T Zero-Copy RAM & 63T lynx_correct Speedup */
    {
        using namespace lynx_internal::lrc;
        lynx_hash_t wh{};
        fill_prng(wh.bytes, sizeof(wh.bytes), 0xC5BEEFULL);
        LrcPlan p1007{}, p1008{};
        (void)lrc_plan_init(LRC_VAR_ARENA_D64_TRANSPOSE, 64u, 8u, 8u, &wh, &p1007);
        (void)lrc_plan_init(LRC_VAR_ARENA_A64_TRANSPOSE, 64u, 8u, 8u, &wh, &p1008);
        const std::size_t ws1007_e = lrc_workspace_bytes_mt(&p1007, LRC_OP_ENCODE, 1048576u, 63u);
        const std::size_t ws1008_e = lrc_workspace_bytes_mt(&p1008, LRC_OP_ENCODE, 1048576u, 63u);
        const std::size_t ws1008_v = lrc_workspace_bytes_mt(&p1008, LRC_OP_VERIFY, 1048576u, 63u);
        std::printf("[C5 RAM 1MiB 63T] LRC1007 encode=%.2f MiB | LRC1008 encode=%.2f MiB, verify=%.2f MiB (was 92.95 MiB)\n",
                    static_cast<double>(ws1007_e) / (1024.0 * 1024.0),
                    static_cast<double>(ws1008_e) / (1024.0 * 1024.0),
                    static_cast<double>(ws1008_v) / (1024.0 * 1024.0));

        FixedThreadPool p63(63u);
        const std::size_t S = 1048576u;
        lynx_config_t cfg = init_abi<lynx_config_t>();
        cfg.family      = LYNX_CODE_LRC;
        cfg.profile     = LYNX_PROFILE_LRC_1BYTE_H4_ORBIT;
        cfg.layout      = LYNX_LAYOUT_LINEAR;
        cfg.k           = 16u;
        cfg.r           = 4u;
        cfg.l           = 2u;
        cfg.shard_bytes = S;
        lynx_info_t dinfo = init_abi<lynx_info_t>();
        (void)lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &dinfo);
        AlignedBuf pmem(static_cast<std::size_t>(dinfo.plan_bytes));
        LynxPlan* pub_plan = nullptr;
        (void)lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, pmem.ptr, pmem.bytes, &pub_plan);

        std::vector<AlignedBuf> clean(22u), work(22u);
        lynx_ro_t in_ro[22]; lynx_rw_t enc_rw[6]; lynx_rw_t cor_rw[22];
        for (uint32_t i = 0u; i < 22u; ++i) {
            clean[i].alloc(S); work[i].alloc(S);
            if (i < 16u) fill_prng(clean[i].ptr, S, 0x6300ULL + i);
            in_ro[i]  = {clean[i].ptr, S};
            cor_rw[i] = {work[i].ptr, S};
            if (i >= 16u) enc_rw[i - 16u] = {clean[i].ptr, S};
        }
        lynx_need_t ne = init_abi<lynx_need_t>();
        (void)lynx_requirements(pub_plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 22u, &ne);
        AlignedBuf wse(ne.workspace_bytes);
        lynx_in_t ein = init_abi<lynx_in_t>(); ein.space = LYNX_EXACT_SLOTS; ein.buffers = in_ro; ein.count = 16u;
        lynx_out_t eout = init_abi<lynx_out_t>(); eout.buffers = enc_rw; eout.count = 6u;
        lynx_exec_t eex = init_abi<lynx_exec_t>(); eex.workers = 1u; eex.workspace = {wse.ptr, wse.bytes};
        (void)lynx_encode(pub_plan, &ein, &eout, &eex);

        lynx_ec_t ec = init_abi<lynx_ec_t>();
        ec.mode = LYNX_EC_BOUNDED_DISTANCE;
        ec.max_errors = 0u;
        ec.erased.words[0] = (1ULL << 0) | (1ULL << 8) | (1ULL << 18);

        lynx_need_t nc1 = init_abi<lynx_need_t>(), nc63 = init_abi<lynx_need_t>();
        (void)lynx_requirements(pub_plan, LYNX_OP_CORRECT, nullptr, &ec, 1u, 22u, &nc1);
        (void)lynx_requirements(pub_plan, LYNX_OP_CORRECT, nullptr, &ec, 63u, 22u, &nc63);
        AlignedBuf wsc(nc63.workspace_bytes > nc1.workspace_bytes ? nc63.workspace_bytes : nc1.workspace_bytes);
        lynx_out_t cout = init_abi<lynx_out_t>(); cout.buffers = cor_rw; cout.count = 22u;

        auto time_cor = [&](lynx_exec_t* ex) {
            for (uint32_t i = 0u; i < 22u; ++i) std::memcpy(work[i].ptr, clean[i].ptr, S);
            std::memset(work[0].ptr, 0, S);
            lynx_error_report_t rep = init_abi<lynx_error_report_t>();
            (void)lynx_correct(pub_plan, &ec, &cout, &rep, ex);
            constexpr int kReps = 8;
            const auto t0 = Clock::now();
            for (int r = 0; r < kReps; ++r) {
                lynx_error_report_t r2 = init_abi<lynx_error_report_t>();
                (void)lynx_correct(pub_plan, &ec, &cout, &r2, ex);
            }
            const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
            return (16.0 * static_cast<double>(S) * kReps) / sec / 1e9;
        };
        lynx_exec_t ex1 = init_abi<lynx_exec_t>(); ex1.workers = 1u; ex1.workspace = {wsc.ptr, wsc.bytes};
        lynx_exec_t ex63 = p63.make_exec(wsc.ptr, wsc.bytes);
        const double c1 = time_cor(&ex1);
        const double c63 = time_cor(&ex63);
        std::printf("[C5 LRC308 lynx_correct 3-erasure 1MiB] 1T=%.2f GB/s | 63T=%.2f GB/s (%.2fx)\n",
                    c1, c63, c63 / c1);
        lynx_plan_destroy(pub_plan);
    }
}


/* ========================================================================== */
/* 4. Gate-0 Regressions (BG-LX-01 .. BG-LX-11)                               */
/* ========================================================================== */

void LYNX_CALL bad_worker_parallel_for(
    void*      /*ctx*/,
    uint32_t   workers,
    size_t     count,
    LynxTaskFn task,
    void*      task_arg) noexcept {
    if (count == 0u) {
        return;
    }
    /* Deliberately pass an out-of-range worker ID >= requested workers! */
    task(task_arg, workers + 17u, 0u, count);
}

bool test_gate0_regressions(FixedThreadPool& pool4, FixedThreadPool& pool8) {
    using namespace lynx_internal::lrc;
    using namespace lynx_internal::integrity;
    const auto* kt = &lynx_internal::active_kernel_table();

    lynx_hash_t wh{};
    fill_prng(wh.bytes, sizeof(wh.bytes), 0x6A7E0001ULL);

    FixedThreadPool pool2(2u);
    FixedThreadPool pool16(16u);
    FixedThreadPool pool63(63u);

    /* ---------------------------------------------------------------------- */
    /* BG-LX-01: D32 (1005) & A32 (1006) 4 KiB planar-sector L4 & Mode 3      */
    /* ---------------------------------------------------------------------- */
    {
        const LrcArenaVariant vars[2] = {
            LRC_VAR_ARENA_D32_TRANSPOSE,
            LRC_VAR_ARENA_A32_TRANSPOSE
        };
        const std::size_t sizes_1t[4] = {8224u, 12288u, 16384u, 19968u};
#if LYNX_HAS_ACTIVE_SANITIZER
        const std::size_t sizes_mt[2] = {65536u, 1048576u};
        constexpr std::size_t kNumMtSizes = 2u;
#else
        const std::size_t sizes_mt[3] = {65536u, 1048576u, 4194304u};
        constexpr std::size_t kNumMtSizes = 3u;
#endif
        const uint32_t er_b2[4] = {0u, 1u, 9u, 10u};
        const uint32_t er_b3[6] = {0u, 1u, 9u, 10u, 18u, 19u};
        const uint32_t er_b4[8] = {0u, 1u, 9u, 10u, 18u, 19u, 27u, 28u};
        const uint32_t* er_sets[3] = {er_b2, er_b3, er_b4};
        const uint32_t er_cnts[3] = {4u, 6u, 8u};

        for (LrcArenaVariant var : vars) {
            LrcPlan plan{};
            CHECK_TRUE(lrc_plan_init(var, 32u, 4u, 4u, &wh, &plan) == LYNX_SUCCESS, "BG-LX-01 plan_init");
            const uint32_t n = plan.n;
            const uint32_t alpha = plan.alpha;

            for (std::size_t S : sizes_1t) {
                const std::size_t pkt_b = S / alpha;
                std::vector<AlignedBuf> sh(n);
                const uint8_t* d_ptrs[32];
                uint8_t* l_ptrs[4];
                uint8_t* g_ptrs[4];
                for (uint32_t i = 0u; i < n; ++i) {
                    CHECK_TRUE(sh[i].alloc(S), "BG-LX-01 alloc");
                    fill_prng(sh[i].ptr, S, 0x100500ULL + S * 97ULL + i);
                    if (i < 32u) d_ptrs[i] = sh[i].ptr;
                    else if (i < 36u) l_ptrs[i - 32u] = sh[i].ptr;
                    else g_ptrs[i - 36u] = sh[i].ptr;
                }
                AlignedBuf ws_enc(lrc_workspace_bytes(&plan, LRC_OP_ENCODE, S));
                CHECK_TRUE(lrc_encode(&plan, kt, d_ptrs, l_ptrs, g_ptrs,
                                      S, ws_enc.ptr, ws_enc.bytes) == LYNX_SUCCESS, "BG-LX-01 encode 1T");

                const std::size_t ws_rep_b = lrc_workspace_bytes(&plan, LRC_OP_REPAIR_SUBPKT, S);
                AlignedBuf ws_raw(ws_rep_b + 64u);

                for (uint32_t si = 0u; si < 3u; ++si) {
                    const uint32_t* er = er_sets[si];
                    const uint32_t ec = er_cnts[si];
                    LrcRepairPlan rplan{};
                    CHECK_TRUE(lrc_plan_repair(&plan, er, ec, &rplan) == LYNX_SUCCESS, "BG-LX-01 plan_repair");
                    /* b == 4 (b == h) MUST route to Mode 3 (not fast L4)! */
                    if (ec == 8u) {
                        CHECK_TRUE(rplan.is_fast_schedule == 0u, "BG-LX-01 b=h routed out of L4");
                    }

                    std::vector<const uint8_t*> h_pkts(static_cast<std::size_t>(n) * alpha, nullptr);
                    for (uint32_t nd = 0u; nd < n; ++nd) {
                        for (uint32_t slot = 0u; slot < alpha; ++slot) {
                            const std::size_t idx = static_cast<std::size_t>(nd) * alpha + slot;
                            if (rplan.helper_mask[idx] != 0u) {
                                h_pkts[idx] = sh[nd].ptr + static_cast<std::size_t>(slot) * pkt_b;
                            }
                        }
                    }

                    for (std::size_t mis = 0u; mis <= 1u; ++mis) {
                        std::vector<AlignedBuf> out_bufs(ec);
                        uint8_t* out_ptrs[8];
                        for (uint32_t j = 0u; j < ec; ++j) {
                            CHECK_TRUE(out_bufs[j].alloc(S, 0xCCu), "BG-LX-01 out alloc");
                            out_ptrs[j] = out_bufs[j].ptr;
                        }
                        lynx_bench::alloc_audit_begin();
                        const LynxResult rc = lrc_repair_subpackets(
                            &plan, kt, er, ec, h_pkts.data(), out_ptrs, S,
                            ws_raw.ptr + mis, ws_rep_b);
                        const auto wc = lynx_bench::alloc_audit_end();
                        CHECK_TRUE(rc == LYNX_SUCCESS, "BG-LX-01 repair_subpackets 1T");
                        CHECK_TRUE(check_zero_hot_alloc(wc, "BG-LX-01 1T"), "BG-LX-01 zero alloc");
                        for (uint32_t j = 0u; j < ec; ++j) {
                            CHECK_TRUE(std::memcmp(out_ptrs[j], sh[er[j]].ptr, S) == 0,
                                       "BG-LX-01 byte-exact every recovered shard 1T");
                        }
                    }
                }
            }

            /* MT sizes: {2, 8, 63}T across 64 KiB, 1 MiB (+ 4 MiB in Release), 0/1 mod 64 ws */
            FixedThreadPool* mt_pools[3] = {&pool2, &pool8, &pool63};
            const uint32_t mt_workers[3] = {2u, 8u, 63u};
            for (std::size_t msi = 0u; msi < kNumMtSizes; ++msi) {
                const std::size_t S = sizes_mt[msi];
                if (S == 4194304u && var != LRC_VAR_ARENA_D32_TRANSPOSE) {
                    continue;
                }
                const std::size_t pkt_b = S / alpha;
                std::vector<AlignedBuf> sh(n);
                const uint8_t* d_ptrs[32];
                uint8_t* l_ptrs[4];
                uint8_t* g_ptrs[4];
                for (uint32_t i = 0u; i < n; ++i) {
                    CHECK_TRUE(sh[i].alloc(S), "BG-LX-01 MT alloc");
                    fill_prng(sh[i].ptr, S, 0x200500ULL + S + i);
                    if (i < 32u) d_ptrs[i] = sh[i].ptr;
                    else if (i < 36u) l_ptrs[i - 32u] = sh[i].ptr;
                    else g_ptrs[i - 36u] = sh[i].ptr;
                }
                AlignedBuf ws_enc(lrc_workspace_bytes_mt(&plan, LRC_OP_ENCODE, S, 8u));
                lynx_exec_t ex_enc = pool8.make_exec(ws_enc.ptr, ws_enc.bytes);
                CHECK_TRUE(lrc_encode_mt(&plan, kt, d_ptrs, l_ptrs, g_ptrs,
                                         S, &ex_enc, ws_enc.ptr, ws_enc.bytes) == LYNX_SUCCESS,
                           "BG-LX-01 encode MT");

                for (uint32_t si = 0u; si < 3u; ++si) {
                    const uint32_t* er = er_sets[si];
                    const uint32_t ec = er_cnts[si];
                    LrcRepairPlan rplan{};
                    CHECK_TRUE(lrc_plan_repair(&plan, er, ec, &rplan) == LYNX_SUCCESS, "BG-LX-01 MT plan_repair");
                    std::vector<const uint8_t*> h_pkts(static_cast<std::size_t>(n) * alpha, nullptr);
                    for (uint32_t nd = 0u; nd < n; ++nd) {
                        for (uint32_t slot = 0u; slot < alpha; ++slot) {
                            const std::size_t idx = static_cast<std::size_t>(nd) * alpha + slot;
                            if (rplan.helper_mask[idx] != 0u) {
                                h_pkts[idx] = sh[nd].ptr + static_cast<std::size_t>(slot) * pkt_b;
                            }
                        }
                    }
                    for (uint32_t wi = 0u; wi < 3u; ++wi) {
                        const std::size_t wsb = lrc_workspace_bytes_mt(&plan, LRC_OP_REPAIR_SUBPKT, S, mt_workers[wi]);
                        AlignedBuf ws_raw(wsb + 64u);
                        const std::size_t mis = (wi & 1u);
                        lynx_exec_t ex = mt_pools[wi]->make_exec(ws_raw.ptr + mis, wsb);
                        std::vector<AlignedBuf> out_bufs(ec);
                        uint8_t* out_ptrs[8];
                        for (uint32_t j = 0u; j < ec; ++j) {
                            CHECK_TRUE(out_bufs[j].alloc(S, 0xEEu), "BG-LX-01 MT out alloc");
                            out_ptrs[j] = out_bufs[j].ptr;
                        }
                        lynx_bench::alloc_audit_begin();
                        const LynxResult rc = lrc_repair_subpackets_mt(
                            &plan, kt, er, ec, h_pkts.data(), out_ptrs, S,
                            &ex, ws_raw.ptr + mis, wsb);
                        const auto wc = lynx_bench::alloc_audit_end();
                        CHECK_TRUE(rc == LYNX_SUCCESS, "BG-LX-01 repair_subpackets_mt");
                        CHECK_TRUE(check_zero_hot_alloc(wc, "BG-LX-01 MT"), "BG-LX-01 MT zero alloc");
                        for (uint32_t j = 0u; j < ec; ++j) {
                            CHECK_TRUE(std::memcmp(out_ptrs[j], sh[er[j]].ptr, S) == 0,
                                       "BG-LX-01 MT byte-exact every recovered shard");
                        }
                    }
                }
            }
        }
    }

    /* ---------------------------------------------------------------------- */
    /* BG-LX-02: LRC1009 SCALAR_64_8_8 bidirectional 1T <-> {2,4,8,16,63}T    */
    /* ---------------------------------------------------------------------- */
    {
        LrcPlan p1009{};
        CHECK_TRUE(lrc_plan_init(LRC_VAR_ARENA_SCALAR_64_8_8, 64u, 8u, 8u, &wh, &p1009) == LYNX_SUCCESS,
                   "BG-LX-02 init 1009");
#if LYNX_HAS_ACTIVE_SANITIZER
        const std::size_t s1009[] = {128u, 4096u, 8192u, 8320u, 16384u, 32768u, 65536u, 81920u, 1048576u};
#else
        const std::size_t s1009[] = {128u, 4096u, 8192u, 8320u, 16384u, 32768u, 65536u, 81920u, 1048576u, 4194304u};
#endif
        FixedThreadPool* pools5[5] = {&pool2, &pool4, &pool8, &pool16, &pool63};
        const uint32_t workers5[5] = {2u, 4u, 8u, 16u, 63u};
        const uint32_t er4[4] = {0u, 1u, 9u, 10u};

        for (std::size_t S : s1009) {
            std::vector<AlignedBuf> sh1(80u);
            const uint8_t* d_ptrs[64];
            uint8_t* l1[8];
            uint8_t* g1[8];
            const uint8_t* all1[80];
            const uint8_t* in_er4[80];
            for (uint32_t i = 0u; i < 80u; ++i) {
                CHECK_TRUE(sh1[i].alloc(S), "BG-LX-02 alloc");
                fill_prng(sh1[i].ptr, S, 0x100900ULL + S * 31ULL + i);
                all1[i] = sh1[i].ptr;
                if (i < 64u) d_ptrs[i] = sh1[i].ptr;
                else if (i < 72u) l1[i - 64u] = sh1[i].ptr;
                else g1[i - 72u] = sh1[i].ptr;
                in_er4[i] = (i == 0u || i == 1u || i == 9u || i == 10u) ? nullptr : sh1[i].ptr;
            }

            AlignedBuf ws1_enc(lrc_workspace_bytes(&p1009, LRC_OP_ENCODE, S));
            CHECK_TRUE(lrc_encode(&p1009, kt, d_ptrs, l1, g1, S, ws1_enc.ptr, ws1_enc.bytes) == LYNX_SUCCESS,
                       "BG-LX-02 1T encode");

            LrcRepairPlan rp1{};
            CHECK_TRUE(lrc_plan_repair(&p1009, er4, 4u, &rp1) == LYNX_SUCCESS, "BG-LX-02 plan_repair");
            std::vector<const uint8_t*> h_pkts(80u, nullptr);
            for (uint32_t nd = 0u; nd < 80u; ++nd) {
                if (rp1.helper_mask[nd] != 0u) {
                    h_pkts[nd] = sh1[nd].ptr;
                }
            }

            for (uint32_t wi = 0u; wi < 5u; ++wi) {
                const uint32_t w = workers5[wi];
                if (S >= 1048576u && !(w == 2u || w == 8u || w == 63u)) {
                    continue;
                }
                /* Direction A: 1T encode -> MT verify / decode / repair */
                {
                    AlignedBuf ws_v(lrc_workspace_bytes_mt(&p1009, LRC_OP_VERIFY, S, w));
                    lynx_exec_t ex_v = pools5[wi]->make_exec(ws_v.ptr, ws_v.bytes);
                    CHECK_TRUE(lrc_verify_mt(&p1009, kt, all1, S, &ex_v, ws_v.ptr, ws_v.bytes) == LYNX_SUCCESS,
                               "BG-LX-02 1T->MT verify");

                    AlignedBuf ws_d(lrc_workspace_bytes_mt(&p1009, LRC_OP_DECODE, S, w));
                    lynx_exec_t ex_d = pools5[wi]->make_exec(ws_d.ptr, ws_d.bytes);
                    AlignedBuf o0(S), o1(S), o2(S), o3(S);
                    uint8_t* outs[4] = {o0.ptr, o1.ptr, o2.ptr, o3.ptr};
                    CHECK_TRUE(lrc_decode_erased_mt(&p1009, kt, er4, 4u, in_er4, outs, S, &ex_d, ws_d.ptr, ws_d.bytes) == LYNX_SUCCESS,
                               "BG-LX-02 1T->MT decode");
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        CHECK_TRUE(std::memcmp(outs[j], sh1[er4[j]].ptr, S) == 0, "BG-LX-02 1T->MT decode exact");
                    }

                    AlignedBuf ws_r(lrc_workspace_bytes_mt(&p1009, LRC_OP_REPAIR_SUBPKT, S, w));
                    lynx_exec_t ex_r = pools5[wi]->make_exec(ws_r.ptr, ws_r.bytes);
                    AlignedBuf r0(S), r1(S), r2(S), r3(S);
                    uint8_t* routs[4] = {r0.ptr, r1.ptr, r2.ptr, r3.ptr};
                    CHECK_TRUE(lrc_repair_subpackets_mt(&p1009, kt, er4, 4u, h_pkts.data(), routs, S, &ex_r, ws_r.ptr, ws_r.bytes) == LYNX_SUCCESS,
                               "BG-LX-02 1T->MT repair");
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        CHECK_TRUE(std::memcmp(routs[j], sh1[er4[j]].ptr, S) == 0, "BG-LX-02 1T->MT repair exact");
                    }
                }

                /* Direction B: MT encode -> 1T parity exactness + 1T verify/decode/repair */
                {
                    std::vector<AlignedBuf> pm(16u);
                    uint8_t* lm[8];
                    uint8_t* gm[8];
                    const uint8_t* all_mt[80];
                    const uint8_t* in_mt4[80];
                    for (uint32_t i = 0u; i < 64u; ++i) {
                        all_mt[i] = sh1[i].ptr;
                        in_mt4[i] = (i == 0u || i == 1u || i == 9u || i == 10u) ? nullptr : sh1[i].ptr;
                    }
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        CHECK_TRUE(pm[i].alloc(S, 0x77u), "BG-LX-02 pm alloc");
                        if (i < 8u) lm[i] = pm[i].ptr;
                        else gm[i - 8u] = pm[i].ptr;
                        all_mt[64u + i] = pm[i].ptr;
                        in_mt4[64u + i] = pm[i].ptr;
                    }
                    AlignedBuf ws_e(lrc_workspace_bytes_mt(&p1009, LRC_OP_ENCODE, S, w));
                    lynx_exec_t ex_e = pools5[wi]->make_exec(ws_e.ptr, ws_e.bytes);
                    CHECK_TRUE(lrc_encode_mt(&p1009, kt, d_ptrs, lm, gm, S, &ex_e, ws_e.ptr, ws_e.bytes) == LYNX_SUCCESS,
                               "BG-LX-02 MT encode");
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        CHECK_TRUE(std::memcmp(pm[i].ptr, sh1[64u + i].ptr, S) == 0,
                                   "BG-LX-02 MT->1T parity byte-exact");
                    }
                    AlignedBuf ws1_v(lrc_workspace_bytes(&p1009, LRC_OP_VERIFY, S));
                    CHECK_TRUE(lrc_verify(&p1009, kt, all_mt, S, ws1_v.ptr, ws1_v.bytes) == LYNX_SUCCESS,
                               "BG-LX-02 MT->1T verify");
                    AlignedBuf ws1_d(lrc_workspace_bytes(&p1009, LRC_OP_DECODE, S));
                    AlignedBuf o0(S), o1(S), o2(S), o3(S);
                    uint8_t* outs[4] = {o0.ptr, o1.ptr, o2.ptr, o3.ptr};
                    CHECK_TRUE(lrc_decode_erased(&p1009, kt, er4, 4u, in_mt4, outs, S, ws1_d.ptr, ws1_d.bytes) == LYNX_SUCCESS,
                               "BG-LX-02 MT->1T decode");
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        CHECK_TRUE(std::memcmp(outs[j], sh1[er4[j]].ptr, S) == 0, "BG-LX-02 MT->1T decode exact");
                    }
                }
            }
        }
    }

    /* ---------------------------------------------------------------------- */
    /* BG-LX-03 & BG-LX-09: max_errors UINT32_MAX overflow & exact weight     */
    /* ---------------------------------------------------------------------- */
    {
        const uint32_t max_errs_list[] = {0u, 1u, 2u, 3u, 10u, UINT32_MAX - 2u, UINT32_MAX};
        struct EcProf { LynxProfile prof; uint32_t k, l, r; bool has_auth_pmds; };
        const EcProf ec_profs[3] = {
            {LYNX_LRC_MR_SUMRANK,                  32u, 4u, 4u, true},
            {LYNX_PROFILE_LRC_1BYTE_H3_CERTIFIED, 16u, 2u, 3u, true},
            {LYNX_PROFILE_LRC_1BYTE_H4_ORBIT,     16u, 2u, 4u, false}
        };
        constexpr std::size_t S = 256u;

        for (const auto& ep : ec_profs) {
            const uint32_t n = ep.k + ep.l + ep.r;
            lynx_config_t cfg = init_abi<lynx_config_t>();
            cfg.family = LYNX_CODE_LRC;
            cfg.profile = ep.prof;
            cfg.layout = LYNX_LAYOUT_LINEAR;
            cfg.k = ep.k;
            cfg.l = ep.l;
            cfg.r = ep.r;
            cfg.shard_bytes = S;

            lynx_info_t dinfo = init_abi<lynx_info_t>();
            CHECK_TRUE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &dinfo) == LYNX_SUCCESS, "BG-LX-03 describe");
            AlignedBuf plan_mem(static_cast<std::size_t>(dinfo.plan_bytes));
            LynxPlan* plan = nullptr;
            CHECK_TRUE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, plan_mem.ptr, plan_mem.bytes, &plan) == LYNX_SUCCESS,
                       "BG-LX-03 plan");

            std::vector<AlignedBuf> clean(n), work(n);
            std::vector<lynx_ro_t> data_ro(ep.k);
            std::vector<lynx_rw_t> par_rw(ep.l + ep.r);
            for (uint32_t i = 0u; i < n; ++i) {
                CHECK_TRUE(clean[i].alloc(S) && work[i].alloc(S), "BG-LX-03 alloc");
                if (i < ep.k) {
                    fill_prng(clean[i].ptr, S, 0x30300ULL + ep.k * 17ULL + i);
                    data_ro[i] = {clean[i].ptr, S};
                } else {
                    par_rw[i - ep.k] = {clean[i].ptr, S};
                }
            }
            lynx_need_t need_enc = init_abi<lynx_need_t>(), need_cor = init_abi<lynx_need_t>();
            lynx_ec_t ec_probe = init_abi<lynx_ec_t>();
            ec_probe.mode = ep.has_auth_pmds ? LYNX_EC_AUTH_PMDS : LYNX_EC_BOUNDED_DISTANCE;
            CHECK_TRUE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, n, &need_enc) == LYNX_SUCCESS, "BG-LX-03 req enc");
            CHECK_TRUE(lynx_requirements(plan, LYNX_OP_CORRECT, nullptr, &ec_probe, 1u, n, &need_cor) == LYNX_SUCCESS, "BG-LX-03 req cor");
            AlignedBuf ws(need_cor.workspace_bytes > need_enc.workspace_bytes ? need_cor.workspace_bytes : need_enc.workspace_bytes);

            lynx_in_t enc_in = init_abi<lynx_in_t>();
            enc_in.space = LYNX_EXACT_SLOTS;
            enc_in.buffers = data_ro.data();
            enc_in.count = ep.k;
            lynx_out_t enc_out = init_abi<lynx_out_t>();
            enc_out.buffers = par_rw.data();
            enc_out.count = ep.l + ep.r;
            lynx_exec_t ex = init_abi<lynx_exec_t>();
            ex.workers = 1u;
            ex.workspace = {ws.ptr, ws.bytes};
            CHECK_TRUE(lynx_encode(plan, &enc_in, &enc_out, &ex) == LYNX_SUCCESS, "BG-LX-03 encode");

            lynx_hash_t sdig{};
            CHECK_TRUE(compute_stripe_digest(dinfo.wire_hash, 77ULL, 1ULL, data_ro.data(), ep.k, S, &sdig) == LYNX_SUCCESS,
                       "BG-LX-03 digest");
            lynx_integrity_t auth = init_abi<lynx_integrity_t>();
            auth.scheme = LYNX_STRIPE_SHA256;
            auth.stripe_id = 77ULL;
            auth.generation = 1ULL;
            auth.expected_digest = sdig;

            auto mask_bit = [](const lynx_mask_t& m, uint32_t bit) -> bool {
                return ((m.words[bit >> 6u] >> (bit & 63u)) & UINT64_C(1)) != 0ULL;
            };

            for (uint32_t me : max_errs_list) {
                std::vector<lynx_rw_t> rw(n);
                for (uint32_t i = 0u; i < n; ++i) {
                    std::memcpy(work[i].ptr, clean[i].ptr, S);
                    rw[i] = {work[i].ptr, S};
                }
                lynx_out_t cout = init_abi<lynx_out_t>();
                cout.buffers = rw.data();
                cout.count = n;

                work[2].ptr[17] ^= 0x5Au;
                lynx_ec_t ec_opt = init_abi<lynx_ec_t>();
                ec_opt.mode = LYNX_EC_BOUNDED_DISTANCE;
                ec_opt.max_errors = me;
                lynx_error_report_t rep = init_abi<lynx_error_report_t>();
                ex.auth = &auth;
                const LynxResult rc_bdd = lynx_correct(plan, &ec_opt, &cout, &rep, &ex);
                CHECK_TRUE(rc_bdd == LYNX_SUCCESS, "BG-LX-03 BDD w=1 heal across all max_errors");
                CHECK_TRUE(rep.errors == 1u && mask_bit(rep.error_nodes, 2u),
                           "BG-LX-09 exact Hamming weight 1 reported");
                CHECK_TRUE(std::memcmp(work[2].ptr, clean[2].ptr, S) == 0, "BG-LX-03 BDD healed exact");

                for (uint32_t i = 0u; i < n; ++i) {
                    std::memcpy(work[i].ptr, clean[i].ptr, S);
                }
                work[0].ptr[9] ^= 0x33u;
                work[1].ptr[9] ^= 0x77u;
                ec_opt.mode = LYNX_EC_AUTH_PMDS;
                ec_opt.max_errors = me;
                lynx_error_report_t rep_auth = init_abi<lynx_error_report_t>();
                const LynxResult rc_ap = lynx_correct(plan, &ec_opt, &cout, &rep_auth, &ex);
                if (!ep.has_auth_pmds) {
                    CHECK_TRUE(rc_ap == LYNX_UNSUPPORTED, "BG-LX-09 frozen 308 AUTH_PMDS capability withheld");
                } else if (me == 1u) {
                    CHECK_TRUE(rc_ap == LYNX_UNCORRECTABLE, "BG-LX-03 max_errors=1 caps search below w=2");
                    CHECK_TRUE((work[0].ptr[9] ^ clean[0].ptr[9]) == 0x33u, "BG-LX-03 0 B mutation on cap fail");
                } else {
                    CHECK_TRUE(rc_ap == LYNX_SUCCESS, "BG-LX-03 AUTH_PMDS w=2 heal including UINT32_MAX");
                    CHECK_TRUE(rep_auth.errors == 2u &&
                               mask_bit(rep_auth.error_nodes, 0u) &&
                               mask_bit(rep_auth.error_nodes, 1u),
                               "BG-LX-09 exact w=2 reported");
                    CHECK_TRUE(std::memcmp(work[0].ptr, clean[0].ptr, S) == 0 &&
                               std::memcmp(work[1].ptr, clean[1].ptr, S) == 0,
                               "BG-LX-03 AUTH_PMDS healed exact");
                }

                if (ep.has_auth_pmds && (me == 0u || me >= 3u)) {
                    const uint32_t g1_n0 = ep.k / ep.l;
                    for (uint32_t i = 0u; i < n; ++i) {
                        std::memcpy(work[i].ptr, clean[i].ptr, S);
                    }
                    work[0].ptr[5] ^= 0xA1u;
                    work[1].ptr[5] ^= 0xB2u;
                    work[g1_n0].ptr[5] ^= 0xC3u;
                    lynx_error_report_t rep3 = init_abi<lynx_error_report_t>();
                    const LynxResult rc3 = lynx_correct(plan, &ec_opt, &cout, &rep3, &ex);
                    CHECK_TRUE(rc3 == LYNX_SUCCESS, "BG-LX-03 AUTH_PMDS w=3 heal under UINT32_MAX");
                    CHECK_TRUE(rep3.errors == 3u, "BG-LX-09 exact w=3 reported");
                    for (uint32_t i = 0u; i < n; ++i) {
                        CHECK_TRUE(std::memcmp(work[i].ptr, clean[i].ptr, S) == 0, "BG-LX-03 w=3 exact");
                    }

                    for (uint32_t i = 0u; i < n; ++i) {
                        std::memcpy(work[i].ptr, clean[i].ptr, S);
                    }
                    work[0].ptr[11] ^= 0x44u;
                    work[1].ptr[11] ^= 0x88u;
                    lynx_integrity_t forged = auth;
                    forged.expected_digest.bytes[0] ^= 0xFFu;
                    ex.auth = &forged;
                    lynx_error_report_t rep_f = init_abi<lynx_error_report_t>();
                    const LynxResult rcf = lynx_correct(plan, &ec_opt, &cout, &rep_f, &ex);
                    CHECK_TRUE(rcf == LYNX_INTEGRITY_FAILURE, "BG-LX-03 forged digest rejected");
                    CHECK_TRUE((work[0].ptr[11] ^ clean[0].ptr[11]) == 0x44u && rep_f.errors == 0u,
                               "BG-LX-03 0 B caller & report mutation on forged digest");
                    ex.auth = &auth;
                }
            }
            lynx_plan_destroy(plan);
        }
    }

    /* ---------------------------------------------------------------------- */
    /* BG-LX-04: LRC309 (16, 2, 4) all 7,860 recoverable e in {3,4}, nu < 4   */
    /* ---------------------------------------------------------------------- */
    {
        LrcPlan p309{};
        CHECK_TRUE(lrc_plan_init(LRC_VAR_P309_H4_SHIFT4, 16u, 2u, 4u, &wh, &p309) == LYNX_SUCCESS,
                   "BG-LX-04 init 309");
        constexpr std::size_t S = 64u;
        std::vector<AlignedBuf> sh(22u);
        const uint8_t* d[16];
        uint8_t* l[2];
        uint8_t* g[4];
        for (uint32_t i = 0u; i < 22u; ++i) {
            CHECK_TRUE(sh[i].alloc(S), "BG-LX-04 alloc");
            fill_prng(sh[i].ptr, S, 0x30900ULL + i);
            if (i < 16u) d[i] = sh[i].ptr;
            else if (i < 18u) l[i - 16u] = sh[i].ptr;
            else g[i - 18u] = sh[i].ptr;
        }
        AlignedBuf ws_e(lrc_workspace_bytes(&p309, LRC_OP_ENCODE, S));
        CHECK_TRUE(lrc_encode(&p309, kt, d, l, g, S, ws_e.ptr, ws_e.bytes) == LYNX_SUCCESS, "BG-LX-04 encode");

        AlignedBuf ws_d(lrc_workspace_bytes(&p309, LRC_OP_DECODE, S));
        AlignedBuf o0(S), o1(S), o2(S), o3(S);
        uint8_t* outs[4] = {o0.ptr, o1.ptr, o2.ptr, o3.ptr};
        uint32_t tested_nu_lt4 = 0u;

        auto count_nu = [](const uint32_t* er, uint32_t ec) -> uint32_t {
            uint32_t g0 = 0u, g1 = 0u;
            for (uint32_t i = 0u; i < ec; ++i) {
                const uint32_t nd = er[i];
                if (nd < 8u || nd == 16u) ++g0;
                else if ((nd >= 8u && nd < 16u) || nd == 17u) ++g1;
            }
            const uint32_t nu0 = (g0 > 1u) ? (g0 - 1u) : 0u;
            const uint32_t nu1 = (g1 > 1u) ? (g1 - 1u) : 0u;
            return nu0 + nu1;
        };

        for (uint32_t a = 0u; a < 22u; ++a) {
            for (uint32_t b = a + 1u; b < 22u; ++b) {
                for (uint32_t c = b + 1u; c < 22u; ++c) {
                    const uint32_t er3[3] = {a, b, c};
                    if (count_nu(er3, 3u) < 4u) {
                        const uint8_t* in[22];
                        for (uint32_t i = 0u; i < 22u; ++i) {
                            in[i] = (i == a || i == b || i == c) ? nullptr : sh[i].ptr;
                        }
                        const LynxResult rc = lrc_decode_erased(&p309, kt, er3, 3u, in, outs, S, ws_d.ptr, ws_d.bytes);
                        if (rc == LYNX_SUCCESS) {
                            ++tested_nu_lt4;
                            for (uint32_t j = 0u; j < 3u; ++j) {
                                CHECK_TRUE(std::memcmp(outs[j], sh[er3[j]].ptr, S) == 0, "BG-LX-04 e=3 exact");
                            }
                        }
                    }
                    for (uint32_t d4 = c + 1u; d4 < 22u; ++d4) {
                        const uint32_t er4[4] = {a, b, c, d4};
                        if (count_nu(er4, 4u) < 4u) {
                            const uint8_t* in[22];
                            for (uint32_t i = 0u; i < 22u; ++i) {
                                in[i] = (i == a || i == b || i == c || i == d4) ? nullptr : sh[i].ptr;
                            }
                            const LynxResult rc = lrc_decode_erased(&p309, kt, er4, 4u, in, outs, S, ws_d.ptr, ws_d.bytes);
                            if (rc == LYNX_SUCCESS) {
                                ++tested_nu_lt4;
                                for (uint32_t j = 0u; j < 4u; ++j) {
                                    CHECK_TRUE(std::memcmp(outs[j], sh[er4[j]].ptr, S) == 0, "BG-LX-04 e=4 exact");
                                }
                            }
                        }
                    }
                }
            }
        }
        CHECK_TRUE(tested_nu_lt4 >= 7860u, "BG-LX-04 swept >= 7,860 recoverable nu < 4 LRC309 masks");
    }

    /* ---------------------------------------------------------------------- */
    /* BG-LX-06: LrcGeometry parity across all variants & workers             */
    /* ---------------------------------------------------------------------- */
    {
        struct VarSpec { LrcArenaVariant v; uint32_t k, l, r; bool frob; };
        const VarSpec specs[] = {
            {LRC_VAR_P300_SUMRANK,               32u, 4u, 4u, false},
            {LRC_VAR_P301_CAUCHY,                16u, 2u, 4u, false},
            {LRC_VAR_P305_H3_CERTIFIED,          16u, 2u, 3u, false},
            {LRC_VAR_P308_H4_ORBIT,              16u, 2u, 4u, false},
            {LRC_VAR_P309_H4_SHIFT4,        16u, 2u, 4u, false},
            {LRC_VAR_ARENA_AS_PACK4_LW,          16u, 2u, 4u, false},
            {LRC_VAR_ARENA_AS_PACK4_RF,          16u, 2u, 4u, false},
            {LRC_VAR_ARENA_FROB16_ONDEMAND,      32u, 4u, 4u, true},
            {LRC_VAR_ARENA_FROB16_ORBIT_SORTED,  32u, 4u, 4u, true},
            {LRC_VAR_ARENA_D32_TRANSPOSE,        32u, 4u, 4u, false},
            {LRC_VAR_ARENA_A32_TRANSPOSE,        32u, 4u, 4u, false},
            {LRC_VAR_ARENA_D64_TRANSPOSE,        64u, 8u, 8u, false},
            {LRC_VAR_ARENA_A64_TRANSPOSE,        64u, 8u, 8u, false},
            {LRC_VAR_ARENA_SCALAR_64_8_8,        64u, 8u, 8u, false}
        };
        const LrcOp ops[4] = {LRC_OP_ENCODE, LRC_OP_VERIFY, LRC_OP_REPAIR_SUBPKT, LRC_OP_DECODE};
        const uint32_t ws_workers[4] = {1u, 4u, 8u, 63u};
        for (const auto& sp : specs) {
            LrcPlan pl{};
            if (sp.frob) {
                CHECK_TRUE(lrc_plan_init_frob16(sp.v, FROB16_SEED_KUMMER_VK, &wh, &pl) == LYNX_SUCCESS,
                           "BG-LX-06 frob init");
            } else {
                CHECK_TRUE(lrc_plan_init(sp.v, sp.k, sp.l, sp.r, &wh, &pl) == LYNX_SUCCESS, "BG-LX-06 init");
            }
            const LrcGeometry gm{pl.variant, pl.k, pl.l, pl.r, pl.n, pl.alpha, pl.symbol_bytes, pl.base_field_bits};
            for (LrcOp op : ops) {
                CHECK_TRUE(lrc_workspace_bytes_geom(gm, op, 65536u) == lrc_workspace_bytes(&pl, op, 65536u),
                           "BG-LX-06 1T geom parity");
                for (uint32_t w : ws_workers) {
                    CHECK_TRUE(lrc_workspace_bytes_mt_geom(gm, op, 65536u, w) ==
                               lrc_workspace_bytes_mt(&pl, op, 65536u, w),
                               "BG-LX-06 MT geom parity");
                }
            }
        }
    }

    /* ---------------------------------------------------------------------- */
    /* BG-LX-07: Clay100 canonical row-set J corrupted-survivor equivalence   */
    /* ---------------------------------------------------------------------- */
    {
        struct ClayCfg { uint32_t k, r, repro_e1, repro_z; };
        const ClayCfg cfgs[2] = {
            {10u, 4u, 12u, 64u},
            {16u, 4u, 18u, 256u}
        };
        for (const auto& cc : cfgs) {
            lynx_config_t cfg = init_abi<lynx_config_t>();
            cfg.family = LYNX_CODE_CLAY;
            cfg.profile = LYNX_PROFILE_CLAY_STANDARD;
            cfg.layout = LYNX_LAYOUT_LINEAR;
            cfg.k = cc.k;
            cfg.r = cc.r;
            lynx_clay::ClayEnginePlan eng{};
            CHECK_TRUE(lynx_clay::clay_engine_init(&cfg, LYNX_ISA_AUTO, &eng) == LYNX_SUCCESS,
                       "BG-LX-07 clay init");
            const uint32_t n = eng.base.geom.n_real;
            const uint32_t alpha = eng.base.geom.alpha;
            const std::size_t sub_b = 4u;
            const std::size_t S = static_cast<std::size_t>(alpha) * sub_b;

            std::vector<AlignedBuf> sh(n);
            const uint8_t* d_ptrs[16];
            uint8_t* p_ptrs[4];
            for (uint32_t i = 0u; i < n; ++i) {
                CHECK_TRUE(sh[i].alloc(S), "BG-LX-07 alloc");
                fill_prng(sh[i].ptr, S, 0xC1A700ULL + cc.k * 23ULL + i);
                if (i < cc.k) d_ptrs[i] = sh[i].ptr;
                else p_ptrs[i - cc.k] = sh[i].ptr;
            }
            AlignedBuf ws_e(lynx_clay::clay_engine_workspace_bytes(&eng, lynx_clay::CLAY_ENGINE_OP_ENCODE, 0u));
            CHECK_TRUE(lynx_clay::clay_engine_encode(&eng, d_ptrs, p_ptrs, sub_b, ws_e.ptr, ws_e.bytes) == LYNX_SUCCESS,
                       "BG-LX-07 encode");

            std::vector<AlignedBuf> corr(n);
            for (uint32_t i = 0u; i < n; ++i) {
                CHECK_TRUE(corr[i].alloc(S), "BG-LX-07 corr alloc");
                std::memcpy(corr[i].ptr, sh[i].ptr, S);
            }
            corr[cc.k + 0u].ptr[static_cast<std::size_t>(cc.repro_z) * sub_b] ^= 0x01u;
            corr[cc.k + 1u].ptr[17u * sub_b + 1u] ^= 0x02u;
            corr[cc.k + 2u].ptr[33u * sub_b + 2u] ^= 0x04u;
            corr[cc.k + 3u].ptr[49u * sub_b + 3u] ^= 0x08u;

            AlignedBuf ws_ref(lynx_clay::clay_workspace_bytes(&eng.base, lynx_clay::CLAY_OP_DECODE_MULTI));
            AlignedBuf ws_1t(lynx_clay::clay_engine_workspace_bytes(&eng, lynx_clay::CLAY_ENGINE_OP_DECODE, cc.r));
            AlignedBuf ws_8t(lynx_clay::clay_engine_workspace_bytes_mt(&eng, lynx_clay::CLAY_ENGINE_OP_DECODE, sub_b, cc.r, 8u));
            lynx_exec_t ex8 = pool8.make_exec(ws_8t.ptr, ws_8t.bytes);

            auto check_mask = [&](const uint32_t* er, uint32_t ec, bool also_mt) -> bool {
                const uint8_t* in[20]{};
                for (uint32_t i = 0u; i < n; ++i) {
                    bool is_e = false;
                    for (uint32_t j = 0u; j < ec; ++j) if (er[j] == i) is_e = true;
                    in[i] = is_e ? nullptr : corr[i].ptr;
                }
                AlignedBuf r0(S), r1(S), r2(S), r3(S);
                AlignedBuf f0(S), f1(S), f2(S), f3(S);
                uint8_t* out_ref[4] = {r0.ptr, r1.ptr, r2.ptr, r3.ptr};
                uint8_t* out_fast[4] = {f0.ptr, f1.ptr, f2.ptr, f3.ptr};
                CHECK_TRUE(lynx_clay::clay_decode_erased(&eng.base, er, ec, in, out_ref, sub_b, ws_ref.ptr, ws_ref.bytes) == LYNX_SUCCESS,
                           "BG-LX-07 ref decode");
                CHECK_TRUE(lynx_clay::clay_engine_decode(&eng, er, ec, in, out_fast, sub_b, ws_1t.ptr, ws_1t.bytes) == LYNX_SUCCESS,
                           "BG-LX-07 fast 1T decode");
                for (uint32_t j = 0u; j < ec; ++j) {
                    CHECK_TRUE(std::memcmp(out_fast[j], out_ref[j], S) == 0,
                               "BG-LX-07 1T matches canonical row-set J reference under corrupted survivor");
                }
                if (also_mt) {
                    AlignedBuf m0(S), m1(S), m2(S), m3(S);
                    uint8_t* out_mt[4] = {m0.ptr, m1.ptr, m2.ptr, m3.ptr};
                    CHECK_TRUE(lynx_clay::clay_engine_decode_mt(&eng, er, ec, in, out_mt, sub_b, &ex8, ws_8t.ptr, ws_8t.bytes) == LYNX_SUCCESS,
                               "BG-LX-07 fast 8T decode");
                    for (uint32_t j = 0u; j < ec; ++j) {
                        CHECK_TRUE(std::memcmp(out_mt[j], out_ref[j], S) == 0,
                                   "BG-LX-07 8T hoisted plan matches canonical reference");
                    }
                }
                return true;
            };

            const uint32_t repro2[2] = {0u, cc.repro_e1};
            CHECK_TRUE(check_mask(repro2, 2u, true), "BG-LX-07 explicit reproducer");

            auto num_groups = [&](const uint32_t* er, uint32_t ec) -> uint32_t {
                uint32_t gmask = 0u;
                for (uint32_t j = 0u; j < ec; ++j) {
                    const uint32_t g = lynx_clay::clay_external_to_mother(eng.base.geom, er[j]) / 4u;
                    gmask |= (1u << g);
                }
                uint32_t cnt = 0u;
                for (uint32_t g = 0u; g < 8u; ++g) if ((gmask & (1u << g)) != 0u) ++cnt;
                return cnt;
            };

            for (uint32_t a = 0u; a < n; ++a) {
                for (uint32_t b = a + 1u; b < n; ++b) {
                    const uint32_t er2[2] = {a, b};
                    if (num_groups(er2, 2u) == 2u) {
                        CHECK_TRUE(check_mask(er2, 2u, (a == 0u && (b & 3u) == 0u)), "BG-LX-07 all 2-loss 2-group");
                    }
#if !LYNX_HAS_ACTIVE_SANITIZER
                    for (uint32_t c = b + 1u; c < n; ++c) {
                        const uint32_t er3[3] = {a, b, c};
                        if (num_groups(er3, 3u) == 2u) {
                            CHECK_TRUE(check_mask(er3, 3u, false), "BG-LX-07 all 3-loss 2-group");
                        }
                        for (uint32_t d4 = c + 1u; d4 < n; ++d4) {
                            const uint32_t er4[4] = {a, b, c, d4};
                            if (num_groups(er4, 4u) == 2u) {
                                CHECK_TRUE(check_mask(er4, 4u, false), "BG-LX-07 all 4-loss 2-group");
                            }
                        }
                    }
#endif
                }
            }
        }
    }

    /* ---------------------------------------------------------------------- */
    /* BG-LX-08: D32 & D64 surviving standalone global pruning in plan_repair */
    /* ---------------------------------------------------------------------- */
    {
        struct GlbCfg { LrcArenaVariant v; uint32_t k, l, r; };
        const GlbCfg gcfgs[2] = {
            {LRC_VAR_ARENA_D32_TRANSPOSE, 32u, 4u, 4u},
            {LRC_VAR_ARENA_D64_TRANSPOSE, 64u, 8u, 8u}
        };
        for (const auto& gc : gcfgs) {
            LrcPlan pl{};
            CHECK_TRUE(lrc_plan_init(gc.v, gc.k, gc.l, gc.r, &wh, &pl) == LYNX_SUCCESS, "BG-LX-08 init");
            const uint32_t n = pl.n;
            const uint32_t alpha = pl.alpha;
            const std::size_t S = static_cast<std::size_t>(alpha) * 4096u;
            const std::size_t pkt_b = 4096u;

            std::vector<AlignedBuf> sh(n);
            const uint8_t* d_ptrs[64];
            uint8_t* l_ptrs[8];
            uint8_t* g_ptrs[8];
            for (uint32_t i = 0u; i < n; ++i) {
                CHECK_TRUE(sh[i].alloc(S), "BG-LX-08 alloc");
                fill_prng(sh[i].ptr, S, 0x80800ULL + n * 13ULL + i);
                if (i < gc.k) d_ptrs[i] = sh[i].ptr;
                else if (i < gc.k + gc.l) l_ptrs[i - gc.k] = sh[i].ptr;
                else g_ptrs[i - gc.k - gc.l] = sh[i].ptr;
            }
            AlignedBuf ws_e(lrc_workspace_bytes(&pl, LRC_OP_ENCODE, S));
            CHECK_TRUE(lrc_encode(&pl, kt, d_ptrs, l_ptrs, g_ptrs, S, ws_e.ptr, ws_e.bytes) == LYNX_SUCCESS,
                       "BG-LX-08 encode");
            AlignedBuf ws_r(lrc_workspace_bytes(&pl, LRC_OP_REPAIR_SUBPKT, S));

            const uint32_t g_base = gc.k + gc.l;
            const uint32_t er_case1[2] = {g_base + 0u, g_base + (gc.r - 1u)};
            const uint32_t er_case2[4] = {0u, gc.k / gc.l, g_base + 1u, g_base + 2u};
            const uint32_t* cases[2] = {er_case1, er_case2};
            const uint32_t cnts[2] = {2u, 4u};

            for (uint32_t ci = 0u; ci < 2u; ++ci) {
                LrcRepairPlan rp{};
                CHECK_TRUE(lrc_plan_repair(&pl, cases[ci], cnts[ci], &rp) == LYNX_SUCCESS, "BG-LX-08 plan");
                for (uint32_t nd = g_base; nd < n; ++nd) {
                    for (uint32_t slot = 0u; slot < alpha; ++slot) {
                        CHECK_TRUE(rp.helper_mask[static_cast<std::size_t>(nd) * alpha + slot] == 0u,
                                   "BG-LX-08 zero surviving standalone global reads scheduled");
                    }
                }
                std::vector<const uint8_t*> h_pkts(static_cast<std::size_t>(n) * alpha, nullptr);
                for (uint32_t nd = 0u; nd < n; ++nd) {
                    for (uint32_t slot = 0u; slot < alpha; ++slot) {
                        const std::size_t idx = static_cast<std::size_t>(nd) * alpha + slot;
                        if (rp.helper_mask[idx] != 0u) {
                            h_pkts[idx] = sh[nd].ptr + static_cast<std::size_t>(slot) * pkt_b;
                        }
                    }
                }
                AlignedBuf o0(S), o1(S), o2(S), o3(S);
                uint8_t* outs[4] = {o0.ptr, o1.ptr, o2.ptr, o3.ptr};
                CHECK_TRUE(lrc_repair_subpackets(&pl, kt, cases[ci], cnts[ci], h_pkts.data(), outs, S, ws_r.ptr, ws_r.bytes) == LYNX_SUCCESS,
                           "BG-LX-08 nullptr-poisoned repair");
                for (uint32_t j = 0u; j < cnts[ci]; ++j) {
                    CHECK_TRUE(std::memcmp(outs[j], sh[cases[ci][j]].ptr, S) == 0, "BG-LX-08 exact");
                }
            }
        }
    }

    /* ---------------------------------------------------------------------- */
    /* BG-LX-10: 20-lane batch SHA atomicity + bad worker ID + Clay overlap   */
    /* ---------------------------------------------------------------------- */
    {
        constexpr std::size_t kBatch = 20u;
        constexpr std::size_t kK = 4u;
        constexpr std::size_t kS = 64u;
        AlignedBuf valid_buf(kS, 0x42u);
        lynx_ro_t slices[kBatch * kK];
        uint64_t sids[kBatch]{};
        uint64_t sgens[kBatch]{};
        lynx_integrity_t auths[kBatch];
        for (std::size_t b = 0u; b < kBatch; ++b) {
            sids[b] = b + 1ULL;
            sgens[b] = 1ULL;
            auths[b] = init_abi<lynx_integrity_t>();
            auths[b].scheme = LYNX_STRIPE_SHA256;
            auths[b].stripe_id = sids[b];
            auths[b].generation = 1ULL;
            for (std::size_t d = 0u; d < kK; ++d) {
                slices[b * kK + d] = {valid_buf.ptr, kS};
            }
        }
        slices[18u * kK + 2u].data = nullptr;

        uint8_t matches_raw[kBatch];
        std::memset(matches_raw, 0xA5, sizeof(matches_raw));
        lynx_hash_t digests_out[kBatch];
        std::memset(digests_out, 0x5A, sizeof(digests_out));

        CHECK_TRUE(verify_stripe_digests_batch(
                       wh, auths, slices, kBatch, kK, kS,
                       reinterpret_cast<bool*>(matches_raw), LYNX_ISA_AUTO) == LYNX_INVALID_ARGUMENT,
                   "BG-LX-10 verify_stripe_digests_batch rejects invalid lane 18");
        CHECK_TRUE(compute_stripe_digests_batch(
                       wh, sids, sgens, slices, kBatch, kK, kS,
                       digests_out, LYNX_ISA_AUTO) == LYNX_INVALID_ARGUMENT,
                   "BG-LX-10 compute_stripe_digests_batch rejects invalid lane 18");
        for (std::size_t b = 0u; b < kBatch; ++b) {
            CHECK_TRUE(matches_raw[b] == 0xA5u, "BG-LX-10 0 B out_matches mutation when lane 18 invalid");
            for (std::size_t j = 0u; j < LYNX_HASH_BYTES; ++j) {
                CHECK_TRUE(digests_out[b].bytes[j] == 0x5Au, "BG-LX-10 0 B out_digests mutation when lane 18 invalid");
            }
        }

        {
            LrcPlan pl{};
            CHECK_TRUE(lrc_plan_init(LRC_VAR_P308_H4_ORBIT, 16u, 2u, 4u, &wh, &pl) == LYNX_SUCCESS, "BG-LX-10 lrc init");
            constexpr std::size_t S = 65536u;
            std::vector<AlignedBuf> sh(22u);
            const uint8_t* d[16]; uint8_t* l[2]; uint8_t* g[4];
            for (uint32_t i = 0u; i < 22u; ++i) {
                CHECK_TRUE(sh[i].alloc(S, 0x11u), "BG-LX-10 lrc alloc");
                if (i < 16u) d[i] = sh[i].ptr;
                else if (i < 18u) l[i - 16u] = sh[i].ptr;
                else g[i - 18u] = sh[i].ptr;
            }
            AlignedBuf ws(lrc_workspace_bytes_mt(&pl, LRC_OP_DECODE, S, 4u));
            lynx_exec_t bad_ex = init_abi<lynx_exec_t>();
            bad_ex.workers = 4u;
            bad_ex.workspace = {ws.ptr, ws.bytes};
            bad_ex.parallel_for = &bad_worker_parallel_for;
            CHECK_TRUE(lrc_encode_mt(&pl, kt, d, l, g, S, &bad_ex, ws.ptr, ws.bytes) == LYNX_INVALID_ARGUMENT,
                       "BG-LX-10 LRC encode_mt rejects bad worker ID");
            const uint32_t er1 = 0u;
            const uint8_t* in1[22];
            for (uint32_t i = 0u; i < 22u; ++i) in1[i] = (i == 0u) ? nullptr : sh[i].ptr;
            AlignedBuf out1(S);
            uint8_t* out1p = out1.ptr;
            CHECK_TRUE(lrc_decode_erased_mt(&pl, kt, &er1, 1u, in1, &out1p, S, &bad_ex, ws.ptr, ws.bytes) == LYNX_INVALID_ARGUMENT,
                       "BG-LX-10 LRC decode_mt rejects bad worker ID");
            std::vector<const uint8_t*> hpk(22u, sh[1].ptr);
            hpk[0] = nullptr;
            CHECK_TRUE(lrc_repair_subpackets_mt(&pl, kt, &er1, 1u, hpk.data(), &out1p, S, &bad_ex, ws.ptr, ws.bytes) == LYNX_INVALID_ARGUMENT,
                       "BG-LX-10 LRC repair_mt rejects bad worker ID");
        }
        {
            lynx_config_t cfg = init_abi<lynx_config_t>();
            cfg.family = LYNX_CODE_CLAY;
            cfg.profile = LYNX_CLAY_SHARED16;
            cfg.layout = LYNX_LAYOUT_SHARED_ROTATE;
            cfg.k = 10u; cfg.r = 4u;
            lynx_clay::ClayEnginePlan eng{};
            CHECK_TRUE(lynx_clay::clay_engine_init(&cfg, LYNX_ISA_AUTO, &eng) == LYNX_SUCCESS, "BG-LX-10 clay init");
            constexpr std::size_t sub_b = 4096u;
            constexpr std::size_t S = 16u * sub_b;
            std::vector<AlignedBuf> sh(14u);
            const uint8_t* d[10]; uint8_t* p[4]; const uint8_t* all[14];
            for (uint32_t i = 0u; i < 14u; ++i) {
                CHECK_TRUE(sh[i].alloc(S, 0x22u), "BG-LX-10 clay alloc");
                all[i] = sh[i].ptr;
                if (i < 10u) d[i] = sh[i].ptr; else p[i - 10u] = sh[i].ptr;
            }
            AlignedBuf ws(lynx_clay::clay_engine_workspace_bytes_mt(&eng, lynx_clay::CLAY_ENGINE_OP_DECODE, sub_b, 4u, 4u));
            lynx_exec_t bad_ex = init_abi<lynx_exec_t>();
            bad_ex.workers = 4u;
            bad_ex.workspace = {ws.ptr, ws.bytes};
            bad_ex.parallel_for = &bad_worker_parallel_for;
            CHECK_TRUE(lynx_clay::clay_engine_encode_mt(&eng, d, p, sub_b, &bad_ex, ws.ptr, ws.bytes) == LYNX_INVALID_ARGUMENT,
                       "BG-LX-10 Clay encode_mt rejects bad worker ID");
            CHECK_TRUE(lynx_clay::clay_engine_verify_stripe_mt(&eng, all, sub_b, nullptr, &bad_ex, ws.ptr, ws.bytes) == LYNX_INVALID_ARGUMENT,
                       "BG-LX-10 Clay verify_mt rejects bad worker ID");
            const uint32_t er2[2] = {0u, 4u};
            const uint8_t* in2[14];
            for (uint32_t i = 0u; i < 14u; ++i) in2[i] = (i == 0u || i == 4u) ? nullptr : sh[i].ptr;
            AlignedBuf o0(S), o1(S);
            uint8_t* outs[2] = {o0.ptr, o1.ptr};
            CHECK_TRUE(lynx_clay::clay_engine_decode_mt(&eng, er2, 2u, in2, outs, sub_b, &bad_ex, ws.ptr, ws.bytes) == LYNX_INVALID_ARGUMENT,
                       "BG-LX-10 Clay decode_mt rejects bad worker ID");

            lynx_exec_t ov_ex = init_abi<lynx_exec_t>();
            ov_ex.workers = 1u;
            ov_ex.workspace = {ws.ptr, ws.bytes};
            const lynx_exec_t ov_snap = ov_ex;
            uint8_t* bad_p[4] = {p[0], reinterpret_cast<uint8_t*>(&ov_ex), p[2], p[3]};
            CHECK_TRUE(lynx_clay::clay_engine_encode_mt(&eng, d, bad_p, sub_b, &ov_ex, ws.ptr, ws.bytes) == LYNX_OVERLAP,
                       "BG-LX-10 Clay encode_mt serial fallback rejects *exec output overlap");
            CHECK_TRUE(std::memcmp(&ov_ex, &ov_snap, sizeof(ov_ex)) == 0, "BG-LX-10 *exec untouched");
            uint8_t* bad_outs[2] = {reinterpret_cast<uint8_t*>(&ov_ex), o1.ptr};
            CHECK_TRUE(lynx_clay::clay_engine_decode_mt(&eng, er2, 2u, in2, bad_outs, sub_b, &ov_ex, ws.ptr, ws.bytes) == LYNX_OVERLAP,
                       "BG-LX-10 Clay decode_mt serial fallback rejects *exec output overlap");
        }
        {
            lynx_config_t cfg = init_abi<lynx_config_t>();
            cfg.family = LYNX_CODE_WIDE;
            cfg.profile = LYNX_PROFILE_TRANSPOSE_FLAT_T16;
            cfg.layout = LYNX_LAYOUT_LINEAR;
            cfg.k = 64u; cfg.r = 16u; cfg.shard_bytes = 65536u;
            lynx::cyclic::CyclicEnginePlan ceng{};
            CHECK_TRUE(lynx::cyclic::cyclic_engine_init(&ceng, &cfg, LYNX_ISA_AUTO) == LYNX_SUCCESS,
                       "BG-LX-10 cyclic init");
            constexpr std::size_t S = 65536u;
            std::vector<AlignedBuf> sh(80u);
            const uint8_t* d[64]; uint8_t* p[16]; const uint8_t* all[80]; uint8_t* rw_sh[80];
            for (uint32_t i = 0u; i < 80u; ++i) {
                CHECK_TRUE(sh[i].alloc(S, 0x33u), "BG-LX-10 cyclic alloc");
                all[i] = sh[i].ptr;
                rw_sh[i] = sh[i].ptr;
                if (i < 64u) d[i] = sh[i].ptr; else p[i - 64u] = sh[i].ptr;
            }
            std::size_t wsb = 0u;
            CHECK_TRUE(lynx::cyclic::cyclic_engine_workspace_bytes_mt(ceng, lynx::cyclic::CYCLIC_OP_DECODE_ERASURES, S, 4u, &wsb) == LYNX_SUCCESS,
                       "BG-LX-10 cyclic ws");
            AlignedBuf ws(wsb);
            lynx_exec_t bad_ex = init_abi<lynx_exec_t>();
            bad_ex.workers = 4u;
            bad_ex.workspace = {ws.ptr, ws.bytes};
            bad_ex.parallel_for = &bad_worker_parallel_for;
            CHECK_TRUE(lynx::cyclic::cyclic_engine_encode_mt(ceng, d, p, S, &bad_ex, ws.ptr, ws.bytes) == LYNX_INVALID_ARGUMENT,
                       "BG-LX-10 Cyclic encode_mt rejects bad worker ID");
            CHECK_TRUE(lynx::cyclic::cyclic_engine_verify_stripe_mt(ceng, all, S, nullptr, &bad_ex, ws.ptr, ws.bytes) == LYNX_INVALID_ARGUMENT,
                       "BG-LX-10 Cyclic verify_mt rejects bad worker ID");
            const uint32_t tgt = 0u;
            AlignedBuf tout(S);
            uint8_t* tout_p = tout.ptr;
            CHECK_TRUE(lynx::cyclic::cyclic_engine_repair_mt(ceng, &tgt, 1u, all, &tout_p, S, false, nullptr, &bad_ex, ws.ptr, ws.bytes, nullptr) == LYNX_INVALID_ARGUMENT,
                       "BG-LX-10 Cyclic repair_mt rejects bad worker ID");
            uint32_t err_cnt = 0u;
            CHECK_TRUE(lynx::cyclic::cyclic_engine_decode_mt(ceng, rw_sh, &tgt, 1u, S, LYNX_EC_BOUNDED_DISTANCE, false, nullptr, &bad_ex, ws.ptr, ws.bytes, nullptr, &err_cnt) == LYNX_INVALID_ARGUMENT,
                       "BG-LX-10 Cyclic decode_mt rejects bad worker ID");
        }
    }

    /* ---------------------------------------------------------------------- */
    /* BG-LX-11: LX-3 SHA-256 0..129 B, mixed leaves, 1..16 lanes, >4 GiB len */
    /* ---------------------------------------------------------------------- */
    {
        uint8_t empty_dig[32]{};
        static const uint8_t kFipsEmpty[32] = {
            0xe3u, 0xb0u, 0xc4u, 0x42u, 0x98u, 0xfcu, 0x1cu, 0x14u,
            0x9au, 0xfbu, 0xf4u, 0xc8u, 0x99u, 0x6fu, 0xb9u, 0x24u,
            0x27u, 0xaeu, 0x41u, 0xe4u, 0x64u, 0x9bu, 0x93u, 0x4cu,
            0xa4u, 0x95u, 0x99u, 0x1bu, 0x78u, 0x52u, 0xb8u, 0x55u
        };
        CHECK_TRUE(sha256_oneshot("", 0u, empty_dig), "BG-LX-11 sha256_oneshot 0 B");
        CHECK_TRUE(std::memcmp(empty_dig, kFipsEmpty, 32u) == 0, "BG-LX-11 FIPS 0 B vector exact");

        for (std::size_t rem_len : {std::size_t{55u}, std::size_t{56u}}) {
            Sha256Ctx c_lo{}, c_hi{};
            sha256_init(&c_lo);
            sha256_init(&c_hi);
            uint8_t tail[64]{};
            fill_prng(tail, rem_len, 0x461B00ULL + rem_len);
            sha256_update(&c_lo, tail, rem_len);
            sha256_update(&c_hi, tail, rem_len);
            c_hi.total_bytes += (UINT64_C(1) << 33);
            uint8_t d_lo[32]{}, d_hi[32]{};
            CHECK_TRUE(sha256_final_checked(&c_lo, d_lo) && sha256_final_checked(&c_hi, d_hi),
                       "BG-LX-11 >4 GiB final_checked");
            CHECK_TRUE(std::memcmp(d_lo, d_hi, 32u) != 0, "BG-LX-11 >4 GiB bit_len upper word hashed");

            Sha256Ctx c_ov{};
            sha256_init(&c_ov);
            c_ov.total_bytes = kSha256MaxBytes;
            CHECK_TRUE(!sha256_update_checked(&c_ov, tail, 1u), "BG-LX-11 >2^61-1 B rejected");
        }

        const LynxCpuIsa cand_isas[] = {
            LYNX_ISA_SCALAR,
            LYNX_ISA_SSSE3,
            LYNX_ISA_AVX2,
            LYNX_ISA_AVX512,
            LYNX_ISA_NEON
        };
        std::vector<LynxCpuIsa> host_isas;
        for (LynxCpuIsa isa : cand_isas) {
            if (lynx_internal::isa_is_supported(isa)) host_isas.push_back(isa);
        }

        AlignedBuf lbufs[16];
        for (std::size_t i = 0u; i < 16u; ++i) {
            CHECK_TRUE(lbufs[i].alloc(256u), "BG-LX-11 leaf alloc");
            fill_prng(lbufs[i].ptr, 256u, 0x12900ULL + i);
        }
        for (std::size_t len = 1u; len <= 129u; ++len) {
            uint64_t gens[16];
            lynx_range_t ranges[16];
            lynx_ro_t payloads[16];
            lynx_hash_t refs[16];
            for (std::size_t i = 0u; i < 16u; ++i) {
                gens[i] = 10ULL + i;
                ranges[i] = {static_cast<uint32_t>(i), LYNX_STORED, 0ULL, static_cast<uint64_t>(len)};
                payloads[i] = {lbufs[i].ptr, len};
                CHECK_TRUE(compute_leaf_digest(wh, 42ULL, gens[i], ranges[i], lbufs[i].ptr, len, &refs[i]) == LYNX_SUCCESS,
                           "BG-LX-11 scalar leaf 1..129");
            }
            for (LynxCpuIsa isa : host_isas) {
                lynx_hash_t got[16]{};
                CHECK_TRUE(compute_leaf_digests_batch(wh, 42ULL, gens, ranges, payloads, 16u, got, isa) == LYNX_SUCCESS,
                           "BG-LX-11 batch leaf 1..129");
                for (std::size_t i = 0u; i < 16u; ++i) {
                    CHECK_TRUE(std::memcmp(got[i].bytes, refs[i].bytes, 32u) == 0, "BG-LX-11 1..129 exact");
                }
            }
        }

        for (std::size_t cnt = 1u; cnt <= 16u; ++cnt) {
            uint64_t gens[16];
            lynx_range_t ranges[16];
            lynx_ro_t payloads[16];
            lynx_hash_t refs[16];
            for (std::size_t i = 0u; i < cnt; ++i) {
                const std::size_t mlen = ((i * 37u + cnt * 11u) % 129u) + 1u;
                gens[i] = 50ULL + i;
                ranges[i] = {static_cast<uint32_t>(i), LYNX_STORED, static_cast<uint64_t>(i * 4096u), static_cast<uint64_t>(mlen)};
                payloads[i] = {lbufs[i].ptr, mlen};
                CHECK_TRUE(compute_leaf_digest(wh, 88ULL, gens[i], ranges[i], lbufs[i].ptr, mlen, &refs[i]) == LYNX_SUCCESS,
                           "BG-LX-11 mixed scalar leaf");
            }
            for (LynxCpuIsa isa : host_isas) {
                lynx_hash_t got[16]{};
                CHECK_TRUE(compute_leaf_digests_batch(wh, 88ULL, gens, ranges, payloads, cnt, got, isa) == LYNX_SUCCESS,
                           "BG-LX-11 mixed batch leaf");
                for (std::size_t i = 0u; i < cnt; ++i) {
                    CHECK_TRUE(std::memcmp(got[i].bytes, refs[i].bytes, 32u) == 0, "BG-LX-11 mixed leaf exact");
                }
            }
        }

        const std::size_t sb_list[5] = {0u, 1u, 63u, 64u, 65u};
        for (std::size_t sb : sb_list) {
            for (std::size_t cnt = 1u; cnt <= 16u; ++cnt) {
                constexpr std::size_t kK = 3u;
                lynx_ro_t batch_ro[16u * kK];
                uint64_t sids[16], sgens[16];
                lynx_hash_t refs[16];
                for (std::size_t b = 0u; b < cnt; ++b) {
                    sids[b] = 900ULL + b;
                    sgens[b] = 3ULL + b;
                    for (std::size_t d = 0u; d < kK; ++d) {
                        batch_ro[b * kK + d] = {sb == 0u ? nullptr : (lbufs[(b + d) & 15u].ptr + d * 17u), sb};
                    }
                    CHECK_TRUE(compute_stripe_digest(wh, sids[b], sgens[b], &batch_ro[b * kK], kK, sb, &refs[b]) == LYNX_SUCCESS,
                               "BG-LX-11 scalar stripe boundary");
                }
                for (LynxCpuIsa isa : host_isas) {
                    lynx_hash_t got[16]{};
                    CHECK_TRUE(compute_stripe_digests_batch(wh, sids, sgens, batch_ro, cnt, kK, sb, got, isa) == LYNX_SUCCESS,
                               "BG-LX-11 batch stripe boundary");
                    for (std::size_t b = 0u; b < cnt; ++b) {
                        CHECK_TRUE(std::memcmp(got[b].bytes, refs[b].bytes, 32u) == 0,
                                   "BG-LX-11 batch stripe 0/1/63/64/65 exact");
                    }
                }
            }
        }
    }

    return true;
}


bool test_sprint2a_regressions(FixedThreadPool& pool8) {
    /* 1. Cyc230 (64+16): Y3 sub-K distinct-group 3/4/8-loss repair (24.06S / 31.0S / 52.0S),
     *    Y5 all 160 same-group pairs (60.625S), Y-CAT m_prime=0 parity-heavy & aligned shortcut,
     *    cross-ISA parity, 8T hoisted MT decode, and VTC residual Q_E corrupted-survivor rejection! */
    {
        lynx_config_t cfg = init_abi<lynx_config_t>();
        cfg.family  = LYNX_CODE_WIDE;
        cfg.profile = LYNX_PROFILE_TRANSPOSE_FLAT_T16;
        cfg.layout  = LYNX_LAYOUT_LINEAR;
        cfg.k       = 64u;
        cfg.r       = 16u;

        lynx::cyclic::CyclicEnginePlan eng_auto{};
        CHECK_TRUE(lynx::cyclic::cyclic_engine_init(&eng_auto, &cfg, LYNX_ISA_AUTO) == LYNX_SUCCESS,
                   "S2A Cyc230 init");
        constexpr std::size_t S     = 65536u; /* 16 * 4096 B so every subpacket is 4 KiB-aligned! */
        constexpr std::size_t sub_b = S / 16u;
        std::vector<AlignedBuf> sh(80u);
        const uint8_t* d_ptrs[64];
        uint8_t*       p_ptrs[16];
        for (uint32_t i = 0u; i < 80u; ++i) {
            CHECK_TRUE(sh[i].alloc(S), "S2A Cyc230 alloc");
            fill_prng(sh[i].ptr, S, 0x2302A00ULL + i);
            if (i < 64u) d_ptrs[i] = sh[i].ptr;
            else p_ptrs[i - 64u] = sh[i].ptr;
        }
        std::size_t ws_e_b = 0u;
        CHECK_TRUE(lynx::cyclic::cyclic_engine_workspace_bytes(eng_auto, lynx::cyclic::CYCLIC_OP_ENCODE, S, &ws_e_b) == LYNX_SUCCESS,
                   "S2A Cyc230 ws_e");
        AlignedBuf ws_e(ws_e_b);
        CHECK_TRUE(lynx::cyclic::cyclic_engine_encode_mt(eng_auto, d_ptrs, p_ptrs, S, nullptr, ws_e.ptr, ws_e.bytes) == LYNX_SUCCESS,
                   "S2A Cyc230 encode");

        /* Cross-ISA encode + Y3 3/4/8-loss sub-K repair + strict logical-bytes-read check. */
        const LynxCpuIsa cand_isas[6] = {
            LYNX_ISA_SCALAR, LYNX_ISA_SSSE3, LYNX_ISA_AVX2,
            LYNX_ISA_AVX2_GFNI, LYNX_ISA_AVX512, LYNX_ISA_AVX512_GFNI
        };
        struct Y3Case { uint32_t t[8]; uint32_t tc; uint64_t exp_planes; };
        const Y3Case y3_cases[3] = {
            {{0u, 1u, 2u, 0u, 0u, 0u, 0u, 0u}, 3u, 387ULL},
            {{0u, 5u, 22u, 79u, 0u, 0u, 0u, 0u}, 4u, 496ULL},
            {{0u, 1u, 2u, 3u, 20u, 37u, 54u, 71u}, 8u, 832ULL}
        };
        for (LynxCpuIsa isa : cand_isas) {
            lynx::cyclic::CyclicEnginePlan eng{};
            if (lynx::cyclic::cyclic_engine_init(&eng, &cfg, isa) != LYNX_SUCCESS) continue;

            std::vector<AlignedBuf> p_isa(16u);
            uint8_t* p_isa_ptrs[16];
            for (uint32_t p = 0u; p < 16u; ++p) {
                CHECK_TRUE(p_isa[p].alloc(S), "S2A p_isa alloc");
                p_isa_ptrs[p] = p_isa[p].ptr;
            }
            CHECK_TRUE(lynx::cyclic::cyclic_engine_encode_mt(eng, d_ptrs, p_isa_ptrs, S, nullptr, ws_e.ptr, ws_e.bytes) == LYNX_SUCCESS,
                       "S2A Cyc230 ISA encode");
            for (uint32_t p = 0u; p < 16u; ++p) {
                CHECK_TRUE(std::memcmp(p_isa[p].ptr, sh[64u + p].ptr, S) == 0, "S2A Cyc230 ISA encode parity");
            }

            std::size_t ws_r_b = 0u;
            CHECK_TRUE(lynx::cyclic::cyclic_engine_workspace_bytes(eng, lynx::cyclic::CYCLIC_OP_REPAIR, S, &ws_r_b) == LYNX_SUCCESS,
                       "S2A Cyc230 ws_r");
            AlignedBuf ws_r(ws_r_b);
            for (const auto& yc : y3_cases) {
                const uint8_t* in_sh[80];
                for (uint32_t i = 0u; i < 80u; ++i) in_sh[i] = sh[i].ptr;
                std::vector<AlignedBuf> outs(yc.tc);
                uint8_t* out_ptrs[8]{};
                for (uint32_t j = 0u; j < yc.tc; ++j) {
                    in_sh[yc.t[j]] = nullptr;
                    CHECK_TRUE(outs[j].alloc(S, 0xCCu), "S2A y3 out alloc");
                    out_ptrs[j] = outs[j].ptr;
                }
                uint64_t bytes_read = 0ULL;
                CHECK_TRUE(lynx::cyclic::cyclic_engine_repair_mt(
                               eng, yc.t, yc.tc, in_sh, out_ptrs, S,
                               false, nullptr, nullptr, ws_r.ptr, ws_r.bytes, &bytes_read) == LYNX_SUCCESS,
                           "S2A Y3 sub-K repair");
                CHECK_TRUE(bytes_read == yc.exp_planes * sub_b, "S2A Y3 exact sub-K logical bytes read");
                for (uint32_t j = 0u; j < yc.tc; ++j) {
                    CHECK_TRUE(std::memcmp(outs[j].ptr, sh[yc.t[j]].ptr, S) == 0, "S2A Y3 byte-exact recovery");
                }
            }
        }

        /* Y5: All 160 same-group pairs (16 groups x C(5,2) = 160) at S = 256 B (16 B/plane). */
        {
            constexpr std::size_t S_sm = 256u;
            std::vector<AlignedBuf> sh_sm(80u);
            const uint8_t* d_sm[64];
            uint8_t*       p_sm[16];
            for (uint32_t i = 0u; i < 80u; ++i) {
                CHECK_TRUE(sh_sm[i].alloc(S_sm), "S2A Y5 alloc");
                fill_prng(sh_sm[i].ptr, S_sm, 0x2305500ULL + i);
                if (i < 64u) d_sm[i] = sh_sm[i].ptr;
                else p_sm[i - 64u] = sh_sm[i].ptr;
            }
            std::size_t wse_sm_b = 0u, wsr_sm_b = 0u;
            CHECK_TRUE(lynx::cyclic::cyclic_engine_workspace_bytes(eng_auto, lynx::cyclic::CYCLIC_OP_ENCODE, S_sm, &wse_sm_b) == LYNX_SUCCESS, "Y5 wse");
            CHECK_TRUE(lynx::cyclic::cyclic_engine_workspace_bytes(eng_auto, lynx::cyclic::CYCLIC_OP_REPAIR, S_sm, &wsr_sm_b) == LYNX_SUCCESS, "Y5 wsr");
            AlignedBuf wse_sm(wse_sm_b), wsr_sm(wsr_sm_b);
            CHECK_TRUE(lynx::cyclic::cyclic_engine_encode_mt(eng_auto, d_sm, p_sm, S_sm, nullptr, wse_sm.ptr, wse_sm.bytes) == LYNX_SUCCESS, "Y5 enc");

            AlignedBuf r0(S_sm), r1(S_sm);
            uint8_t* r_ptrs[2] = {r0.ptr, r1.ptr};
            uint32_t pair_cnt = 0u;
            for (uint32_t g = 0u; g < 16u; ++g) {
                const uint32_t members[5] = {g, g + 16u, g + 32u, g + 48u, 64u + g};
                for (uint32_t a = 0u; a < 5u; ++a) {
                    for (uint32_t b = a + 1u; b < 5u; ++b) {
                        const uint32_t tg[2] = {members[a], members[b]};
                        const uint8_t* in_sm[80];
                        for (uint32_t i = 0u; i < 80u; ++i) in_sm[i] = sh_sm[i].ptr;
                        in_sm[tg[0]] = nullptr;
                        in_sm[tg[1]] = nullptr;
                        uint64_t bread = 0ULL;
                        CHECK_TRUE(lynx::cyclic::cyclic_engine_repair_mt(
                                       eng_auto, tg, 2u, in_sm, r_ptrs, S_sm,
                                       false, nullptr, nullptr, wsr_sm.ptr, wsr_sm.bytes, &bread) == LYNX_SUCCESS,
                                   "S2A Y5 same-group pair repair");
                        CHECK_TRUE(bread == 970ULL * (S_sm / 16u), "S2A Y5 exact 970-plane read");
                        CHECK_TRUE(std::memcmp(r0.ptr, sh_sm[tg[0]].ptr, S_sm) == 0 &&
                                   std::memcmp(r1.ptr, sh_sm[tg[1]].ptr, S_sm) == 0,
                                   "S2A Y5 same-group pair exact");
                        ++pair_cnt;
                    }
                }
            }
            CHECK_TRUE(pair_cnt == 160u, "S2A Y5 all 160 pairs swept");
        }

        /* Y-CAT m_prime=0 parity-heavy 16-loss + aligned multi-loss + 8T MT hoisted setup + VTC residual Q_E rejection! */
        {
            std::size_t wsd1_b = 0u, wsd8_b = 0u;
            CHECK_TRUE(lynx::cyclic::cyclic_engine_workspace_bytes(eng_auto, lynx::cyclic::CYCLIC_OP_DECODE_ERASURES, S, &wsd1_b) == LYNX_SUCCESS, "Y-CAT wsd1");
            CHECK_TRUE(lynx::cyclic::cyclic_engine_workspace_bytes_mt(eng_auto, lynx::cyclic::CYCLIC_OP_DECODE_ERASURES, S, 8u, &wsd8_b) == LYNX_SUCCESS, "Y-CAT wsd8");
            AlignedBuf wsd1(wsd1_b), wsd8(wsd8_b);
            lynx_exec_t ex8 = pool8.make_exec(wsd8.ptr, wsd8.bytes);

            const uint32_t er_all_par[16] = {
                64u, 65u, 66u, 67u, 68u, 69u, 70u, 71u, 72u, 73u, 74u, 75u, 76u, 77u, 78u, 79u
            };
            const uint32_t er_mix_m0[16] = {
                0u, 64u, 1u, 65u, 2u, 66u, 3u, 67u, 4u, 68u, 5u, 69u, 6u, 70u, 7u, 71u
            };
            const uint32_t er_aligned4[8] = {
                0u, 16u, 1u, 17u, 2u, 18u, 3u, 19u
            };
            struct DecPattern { const uint32_t* er; uint32_t ec; };
            const DecPattern pats[3] = {
                {er_all_par, 16u}, {er_mix_m0, 16u}, {er_aligned4, 8u}
            };
            std::vector<AlignedBuf> work(80u);
            for (uint32_t i = 0u; i < 80u; ++i) CHECK_TRUE(work[i].alloc(S), "Y-CAT work alloc");

            for (const auto& pt : pats) {
                uint8_t* ptrs[80];
                for (uint32_t i = 0u; i < 80u; ++i) {
                    std::memcpy(work[i].ptr, sh[i].ptr, S);
                    ptrs[i] = work[i].ptr;
                }
                for (uint32_t j = 0u; j < pt.ec; ++j) std::memset(work[pt.er[j]].ptr, 0xAAu, S);
                uint32_t epos = 0u, ecnt = 0u;
                CHECK_TRUE(lynx::cyclic::cyclic_engine_decode_mt(
                               eng_auto, ptrs, pt.er, pt.ec, S, LYNX_EC_BOUNDED_DISTANCE, false,
                               nullptr, &ex8, wsd8.ptr, wsd8.bytes, &epos, &ecnt) == LYNX_SUCCESS,
                           "S2A Y-CAT / aligned 8T decode");
                for (uint32_t j = 0u; j < pt.ec; ++j) {
                    CHECK_TRUE(std::memcmp(work[pt.er[j]].ptr, sh[pt.er[j]].ptr, S) == 0,
                               "S2A Y-CAT / aligned 8T exact");
                }
            }

            /* VTC residual Q_E corrupted-survivor rejection across e = 1, 2, 3, 4, 8! */
            const uint32_t vtc_er[8] = {0u, 1u, 2u, 3u, 5u, 6u, 7u, 8u};
            const uint32_t vtc_counts[5] = {1u, 2u, 3u, 4u, 8u};
            for (uint32_t ec : vtc_counts) {
                uint8_t* ptrs[80];
                for (uint32_t i = 0u; i < 80u; ++i) {
                    std::memcpy(work[i].ptr, sh[i].ptr, S);
                    ptrs[i] = work[i].ptr;
                }
                for (uint32_t j = 0u; j < ec; ++j) std::memset(work[vtc_er[j]].ptr, 0x55u, S);
                /* Corrupt plane 15 of surviving parity 79 (outside G_E = {0..3, 5..8})! */
                work[79u].ptr[15u * sub_b + 7u] ^= 0x80u;
                uint32_t epos = 0u, ecnt = 0u;
                const LynxResult vrc = lynx::cyclic::cyclic_engine_decode_mt(
                    eng_auto, ptrs, vtc_er, ec, S, LYNX_EC_BOUNDED_DISTANCE, false,
                    nullptr, nullptr, wsd1.ptr, wsd1.bytes, &epos, &ecnt);
                CHECK_TRUE(vrc != LYNX_SUCCESS, "S2A VTC rejects unscheduled-plane corruption at e=1,2,3,4,8");
                CHECK_TRUE(work[vtc_er[0]].ptr[0] == 0x55u, "S2A VTC 0 B mutation on corrupted survivor");
            }
        }
    }

    /* 2. Cyc201/202 (A4): 32 KiB B=6 batch scratch + Y10 5-unknown coset + non-GFNI dft15_pfa cross-ISA parity. */
    {
        lynx_config_t cfg = init_abi<lynx_config_t>();
        cfg.family  = LYNX_CODE_WIDE;
        cfg.profile = static_cast<LynxProfile>(202); /* Explicit Profile 202 (G=4, alpha=3375, Y10 5-unknown coset!) */
        cfg.layout  = LYNX_LAYOUT_LINEAR;
        cfg.k       = 64u;
        cfg.r       = 16u;

        lynx::cyclic::CyclicEnginePlan eng_ref{};
        CHECK_TRUE(lynx::cyclic::cyclic_engine_init(&eng_ref, &cfg, LYNX_ISA_SCALAR) == LYNX_SUCCESS, "S2A Cyc202 scalar");
        constexpr std::size_t S = 1080000u; /* 3375 * 320 B -> triggers B=6 batch + Y10 5-unknown coset encode! */
        std::vector<AlignedBuf> sh(80u);
        const uint8_t* d_ptrs[64];
        uint8_t*       p_ref[16];
        for (uint32_t i = 0u; i < 80u; ++i) {
            CHECK_TRUE(sh[i].alloc(S), "S2A Cyc202 alloc");
            fill_prng(sh[i].ptr, S, 0x2022A00ULL + i);
            if (i < 64u) d_ptrs[i] = sh[i].ptr;
            else p_ref[i - 64u] = sh[i].ptr;
        }
        std::size_t wse_b = 0u;
        CHECK_TRUE(lynx::cyclic::cyclic_engine_workspace_bytes(eng_ref, lynx::cyclic::CYCLIC_OP_ENCODE, S, &wse_b) == LYNX_SUCCESS, "S2A Cyc202 ws");
        AlignedBuf wse(wse_b > 32768u ? wse_b : 32768u); /* >= 32 KiB guarantees B = (32768/16)/320 = 6 batched Phase-2! */
        CHECK_TRUE(lynx::cyclic::cyclic_engine_encode_mt(eng_ref, d_ptrs, p_ref, S, nullptr, wse.ptr, wse.bytes) == LYNX_SUCCESS, "S2A Cyc202 ref enc");

        const LynxCpuIsa isas[6] = {
            LYNX_ISA_SSSE3, LYNX_ISA_AVX2, LYNX_ISA_AVX2_GFNI, LYNX_ISA_AVX512, LYNX_ISA_AVX512_GFNI, LYNX_ISA_NEON
        };
        for (LynxCpuIsa isa : isas) {
            lynx::cyclic::CyclicEnginePlan eng{};
            if (lynx::cyclic::cyclic_engine_init(&eng, &cfg, isa) != LYNX_SUCCESS) continue;
            std::vector<AlignedBuf> p_got(16u);
            uint8_t* p_ptrs[16];
            for (uint32_t p = 0u; p < 16u; ++p) {
                CHECK_TRUE(p_got[p].alloc(S), "S2A Cyc202 p_got");
                p_ptrs[p] = p_got[p].ptr;
            }
            CHECK_TRUE(lynx::cyclic::cyclic_engine_encode_mt(eng, d_ptrs, p_ptrs, S, nullptr, wse.ptr, wse.bytes) == LYNX_SUCCESS,
                       "S2A Cyc202 SIMD B=6 + Y10 encode");
            for (uint32_t p = 0u; p < 16u; ++p) {
                CHECK_TRUE(std::memcmp(p_got[p].ptr, sh[64u + p].ptr, S) == 0, "S2A Cyc202 SIMD == SCALAR exact");
            }
        }
    }

    /* 3. Clay100 & Clay101 (B1..B4): C3 pairing + C7 factored Stage-2 + {0,2,9} dense guard +
     *    C1/C2 3-/4-group frontier + 2D subpacket-split 16T MT at S = 64 KiB! */
    {
        FixedThreadPool pool16(16u);
        struct ClaySpec { LynxProfile prof; LynxLayout lay; uint32_t k; std::size_t sub_b; };
        const ClaySpec specs[3] = {
            {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_HELPER_MINIMAX, 16u, 64u},  /* S = 64 KiB -> 2D sub_splits! */
            {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR,         10u, 64u},  /* S = 16 KiB shortened 10+4 */
            {LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,         16u, 256u}  /* S = 4 KiB Clay101 C3+C7 */
        };
        const LynxCpuIsa isas[6] = {
            LYNX_ISA_SCALAR, LYNX_ISA_SSSE3, LYNX_ISA_AVX2,
            LYNX_ISA_AVX2_GFNI, LYNX_ISA_AVX512, LYNX_ISA_AVX512_GFNI
        };

        for (const auto& sp : specs) {
            lynx_config_t cfg = init_abi<lynx_config_t>();
            cfg.family  = LYNX_CODE_CLAY;
            cfg.profile = sp.prof;
            cfg.layout  = sp.lay;
            cfg.k       = sp.k;
            cfg.r       = 4u;

            lynx_clay::ClayEnginePlan eng_sc{};
            CHECK_TRUE(lynx_clay::clay_engine_init(&cfg, LYNX_ISA_SCALAR, &eng_sc) == LYNX_SUCCESS, "S2A Clay sc init");
            const uint32_t    n     = eng_sc.base.geom.n_real;
            const uint32_t    alpha = eng_sc.base.geom.alpha;
            const std::size_t S     = static_cast<std::size_t>(alpha) * sp.sub_b;

            std::vector<AlignedBuf> sh(n);
            const uint8_t* d_ptrs[16];
            uint8_t*       p_ptrs[4];
            for (uint32_t i = 0u; i < n; ++i) {
                CHECK_TRUE(sh[i].alloc(S), "S2A Clay alloc");
                fill_prng(sh[i].ptr, S, 0xC1A72A00ULL + sp.k * 31ULL + static_cast<uint64_t>(sp.prof) + i);
                if (i < sp.k) d_ptrs[i] = sh[i].ptr;
                else p_ptrs[i - sp.k] = sh[i].ptr;
            }
            AlignedBuf wse_sc(lynx_clay::clay_engine_workspace_bytes(&eng_sc, lynx_clay::CLAY_ENGINE_OP_ENCODE, 0u));
            CHECK_TRUE(lynx_clay::clay_engine_encode(&eng_sc, d_ptrs, p_ptrs, sp.sub_b, wse_sc.ptr, wse_sc.bytes) == LYNX_SUCCESS,
                       "S2A Clay scalar encode");

            const uint32_t pat0[4] = {0u, 1u, 2u, 3u};                  /* 1-group 4-loss */
            const uint32_t pat1[2] = {0u, 4u};                          /* 2-group pair */
            const uint32_t pat2[4] = {0u, 1u, 4u, 5u};                  /* 2-group 4-loss */
            const uint32_t pat3[3] = {0u, 2u, 9u};                      /* C7 dense-fallback guard triple! */
            const uint32_t pat4[3] = {0u, 4u, 8u};                      /* 3-group triple */
            const uint32_t pat5[4] = {0u, 4u, 8u, (sp.k == 16u) ? 12u : 13u}; /* 4-group quad */
            struct CPat { const uint32_t* er; uint32_t ec; };
            const CPat cpats[6] = {
                {pat0, 4u}, {pat1, 2u}, {pat2, 4u}, {pat3, 3u}, {pat4, 3u}, {pat5, 4u}
            };

            for (LynxCpuIsa isa : isas) {
                lynx_clay::ClayEnginePlan eng{};
                if (lynx_clay::clay_engine_init(&cfg, isa, &eng) != LYNX_SUCCESS) continue;

                /* 16T 2D MT encode parity */
                AlignedBuf p0(S), p1(S), p2(S), p3(S);
                uint8_t* p_got[4] = {p0.ptr, p1.ptr, p2.ptr, p3.ptr};
                AlignedBuf wse_mt(lynx_clay::clay_engine_workspace_bytes_mt(&eng, lynx_clay::CLAY_ENGINE_OP_ENCODE, sp.sub_b, 0u, 16u));
                lynx_exec_t ex16_e = pool16.make_exec(wse_mt.ptr, wse_mt.bytes);
                CHECK_TRUE(lynx_clay::clay_engine_encode_mt(&eng, d_ptrs, p_got, sp.sub_b, &ex16_e, wse_mt.ptr, wse_mt.bytes) == LYNX_SUCCESS,
                           "S2A Clay 16T 2D encode");
                for (uint32_t u = 0u; u < 4u; ++u) {
                    CHECK_TRUE(std::memcmp(p_got[u], sh[sp.k + u].ptr, S) == 0, "S2A Clay 16T 2D encode == SCALAR");
                }

                /* 1T + 16T 2D MT decode across 1-, 2-, 3-, and 4-group patterns */
                AlignedBuf wsd_1t(lynx_clay::clay_engine_workspace_bytes(&eng, lynx_clay::CLAY_ENGINE_OP_DECODE, 4u));
                AlignedBuf wsd_mt(lynx_clay::clay_engine_workspace_bytes_mt(&eng, lynx_clay::CLAY_ENGINE_OP_DECODE, sp.sub_b, 4u, 16u));
                lynx_exec_t ex16_d = pool16.make_exec(wsd_mt.ptr, wsd_mt.bytes);
                for (const auto& cp : cpats) {
                    const uint8_t* in[20]{};
                    for (uint32_t i = 0u; i < n; ++i) {
                        bool is_e = false;
                        for (uint32_t j = 0u; j < cp.ec; ++j) if (cp.er[j] == i) is_e = true;
                        in[i] = is_e ? nullptr : sh[i].ptr;
                    }
                    AlignedBuf o0(S), o1(S), o2(S), o3(S);
                    uint8_t* outs[4] = {o0.ptr, o1.ptr, o2.ptr, o3.ptr};
                    CHECK_TRUE(lynx_clay::clay_engine_decode(&eng, cp.er, cp.ec, in, outs, sp.sub_b, wsd_1t.ptr, wsd_1t.bytes) == LYNX_SUCCESS,
                               "S2A Clay 1T decode");
                    for (uint32_t j = 0u; j < cp.ec; ++j) {
                        CHECK_TRUE(std::memcmp(outs[j], sh[cp.er[j]].ptr, S) == 0, "S2A Clay 1T decode exact");
                        std::memset(outs[j], 0xEEu, S);
                    }
                    CHECK_TRUE(lynx_clay::clay_engine_decode_mt(&eng, cp.er, cp.ec, in, outs, sp.sub_b, &ex16_d, wsd_mt.ptr, wsd_mt.bytes) == LYNX_SUCCESS,
                               "S2A Clay 16T 2D decode");
                    for (uint32_t j = 0u; j < cp.ec; ++j) {
                        CHECK_TRUE(std::memcmp(outs[j], sh[cp.er[j]].ptr, S) == 0, "S2A Clay 16T 2D decode exact");
                    }
                }
            }
        }
    }
    return true;
}


bool test_sprint2b_regressions(FixedThreadPool& pool8) {
    using namespace lynx_internal::lrc;

    const LynxCpuIsa isas[7] = {
        LYNX_ISA_SCALAR, LYNX_ISA_SSSE3, LYNX_ISA_AVX2,
        LYNX_ISA_AVX2_GFNI, LYNX_ISA_AVX512, LYNX_ISA_AVX512_GFNI, LYNX_ISA_NEON
    };

    /* 1. TB-2: All 1,048,576 (65,536 x 16) 2 KiB Frobenius nibble shift values */
    for (uint32_t a = 0u; a < 65536u; ++a) {
        uint16_t cur = static_cast<uint16_t>(a);
        for (uint32_t j = 0u; j < 16u; ++j) {
            if (gf16_frob_s(static_cast<uint16_t>(a), j) != cur) {
                CHECK_TRUE(false, "2 KiB Frobenius nibble LUT mismatch");
                return false;
            }
            cur = gf16_mul_s(cur, cur);
        }
    }
    ++g_assertions;

    /* 2. TB-4 / L12: All 30,720 byte-basis cases (16,384 D64 + 14,336 A64) across 15-scale, 19-scale & all live ISAs */
    {
        static const uint8_t kAgD64[8][8] = {
            {0x01u, 0x98u, 0x4Eu, 0x0Au, 0x99u, 0xD6u, 0x44u, 0x93u},
            {0x01u, 0x4Eu, 0x99u, 0x44u, 0x4Fu, 0xD7u, 0xDDu, 0x0Bu},
            {0x01u, 0x0Au, 0x44u, 0x92u, 0xDDu, 0x01u, 0x0Au, 0x44u},
            {0x01u, 0x99u, 0x4Fu, 0xDDu, 0x98u, 0xD6u, 0x92u, 0x45u},
            {0x01u, 0xD6u, 0xD7u, 0x01u, 0xD6u, 0xD7u, 0x01u, 0xD6u},
            {0x01u, 0x44u, 0xDDu, 0x0Au, 0x92u, 0x01u, 0x44u, 0xDDu},
            {0x01u, 0x93u, 0x0Bu, 0x44u, 0x45u, 0xD6u, 0xDDu, 0x99u},
            {0x01u, 0x4Fu, 0x98u, 0x92u, 0x4Eu, 0xD7u, 0x0Au, 0xDCu}
        };
        constexpr std::size_t kVecLen = 257u;
        AlignedBuf zero_b(kVecLen), ramp_b(kVecLen), out_b[8], ref_b[8];
        std::memset(zero_b.ptr, 0, kVecLen);
        for (std::size_t i = 0u; i < 256u; ++i) ramp_b.ptr[i] = static_cast<uint8_t>(i);
        ramp_b.ptr[256] = 0xA5u;
        uint8_t* outs[8];
        for (uint32_t r = 0u; r < 8u; ++r) { out_b[r].alloc(kVecLen); ref_b[r].alloc(kVecLen); outs[r] = out_b[r].ptr; }

        for (uint32_t a64 = 0u; a64 < 2u; ++a64) {
            const uint32_t n_slots = a64 ? 7u : 8u;
            for (uint32_t sl = 0u; sl < n_slots; ++sl) {
                for (uint32_t odd_pass = 0u; odd_pass < 2u; ++odd_pass) {
                    const uint8_t* iev[8]{};
                    const uint8_t* iod[8]{};
                    for (uint32_t c = 0u; c < n_slots; ++c) {
                        iev[c] = (!odd_pass && c == sl) ? ramp_b.ptr : zero_b.ptr;
                        iod[c] = (odd_pass && c == sl) ? ramp_b.ptr : zero_b.ptr;
                    }
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        const uint8_t ce = (!odd_pass) ? kAgD64[sl][2u * r] : 0u;
                        const uint8_t co = (odd_pass)  ? kAgD64[sl][2u * r + 1u] : 0u;
                        for (std::size_t b = 0u; b < kVecLen; ++b) {
                            ref_b[2u * r].ptr[b]      = (ce != 0u) ? gf8_mul_s(ce, ramp_b.ptr[b]) : 0u;
                            ref_b[2u * r + 1u].ptr[b] = (co != 0u) ? gf8_mul_s(co, ramp_b.ptr[b]) : 0u;
                        }
                    }
                    for (LynxCpuIsa isa : isas) {
                        if (!lynx_internal::isa_is_supported(isa)) continue;
                        const auto* kti = lynx_internal::kernel_table_for_isa(isa);
                        if (kti == nullptr || kti->moore64_ag_sub == nullptr) continue;
                        for (uint32_t u15 = 0u; u15 < 2u; ++u15) {
                            kti->moore64_ag_sub(u15 != 0, iev, iod, outs, kVecLen);
                            for (uint32_t r = 0u; r < 8u; ++r) {
                                if (std::memcmp(outs[r], ref_b[r].ptr, kVecLen) != 0) {
                                    CHECK_TRUE(false, "L12 moore64_ag_sub byte-basis mismatch");
                                    return false;
                                }
                            }
                        }
                    }
                }
            }
        }
        ++g_assertions;
    }

    /* 3. C1/C2/C3: D64/A64 hi4 (node 79) + L5 f=0..3 Reduced Schur + L8 1003 + L6 zero-mutation + L11 boundary verify */
    {
        lynx_hash_t wh{};
        fill_prng(wh.bytes, sizeof(wh.bytes), 0x52B001ULL);

        const LrcArenaVariant tr_vars[2] = {LRC_VAR_ARENA_D64_TRANSPOSE, LRC_VAR_ARENA_A64_TRANSPOSE};
        for (LrcArenaVariant tv : tr_vars) {
            LrcPlan pl{};
            CHECK_TRUE(lrc_plan_init(tv, 64u, 8u, 8u, &wh, &pl) == LYNX_SUCCESS, "S2B D64/A64 init");
            const std::size_t S = 8u * 4096u;
            std::vector<AlignedBuf> sh(80u);
            const uint8_t* d_in[64]; uint8_t* l_out[8]; uint8_t* g_out[8];
            const uint8_t* all_s[80];
            for (uint32_t i = 0u; i < 80u; ++i) {
                sh[i].alloc(S);
                fill_prng(sh[i].ptr, S, 0xD640ULL + static_cast<uint64_t>(tv) * 97ULL + i);
                all_s[i] = sh[i].ptr;
                if (i < 64u) d_in[i] = sh[i].ptr;
                else if (i < 72u) l_out[i - 64u] = sh[i].ptr;
                else g_out[i - 72u] = sh[i].ptr;
            }
            const auto* kt_sc = lynx_internal::kernel_table_for_isa(LYNX_ISA_SCALAR);
            AlignedBuf wse(lrc_workspace_bytes(&pl, LRC_OP_ENCODE, S));
            AlignedBuf wsv(lrc_workspace_bytes(&pl, LRC_OP_VERIFY, S));
            AlignedBuf wsd(lrc_workspace_bytes(&pl, LRC_OP_DECODE, S));
            CHECK_TRUE(lrc_encode(&pl, kt_sc, d_in, l_out, g_out, S, wse.ptr, wse.bytes) == LYNX_SUCCESS, "S2B D64/A64 sc enc");

            const uint32_t hi3[3]   = {76u, 77u, 79u};
            const uint32_t l5_f0[3] = {1u, 2u, 3u};
            const uint32_t l5_f1[6] = {1u, 2u, 3u, 4u, 56u, 57u};
            const uint32_t l5_f2[6] = {33u, 34u, 35u, 36u, 41u, 42u};
            const uint32_t l5_f3[7] = {33u, 34u, 35u, 41u, 42u, 49u, 50u};
            const uint32_t l5_f4[9] = {33u, 34u, 35u, 41u, 42u, 49u, 50u, 57u, 58u};
            struct TPat { const uint32_t* er; uint32_t ec; };
            const TPat pats[6] = {
                {hi3, 3u}, {l5_f0, 3u}, {l5_f1, 6u}, {l5_f2, 6u}, {l5_f3, 7u}, {l5_f4, 9u}
            };

            for (LynxCpuIsa isa : isas) {
                if (!lynx_internal::isa_is_supported(isa)) continue;
                const auto* kti = lynx_internal::kernel_table_for_isa(isa);
                AlignedBuf lp[8], gp[8];
                uint8_t* l_got[8]; uint8_t* g_got[8];
                for (uint32_t j = 0u; j < 8u; ++j) { lp[j].alloc(S); gp[j].alloc(S); l_got[j] = lp[j].ptr; g_got[j] = gp[j].ptr; }
                CHECK_TRUE(lrc_encode(&pl, kti, d_in, l_got, g_got, S, wse.ptr, wse.bytes) == LYNX_SUCCESS, "S2B D64/A64 isa enc");
                for (uint32_t j = 0u; j < 8u; ++j) {
                    CHECK_TRUE(std::memcmp(l_got[j], sh[64 + j].ptr, S) == 0, "S2B D64/A64 loc == SCALAR");
                    CHECK_TRUE(std::memcmp(g_got[j], sh[72 + j].ptr, S) == 0, "S2B D64/A64 glob == SCALAR");
                }
                CHECK_TRUE(lrc_verify(&pl, kti, all_s, S, wsv.ptr, wsv.bytes) == LYNX_SUCCESS, "S2B D64/A64 verify");

                for (const auto& pt : pats) {
                    const uint8_t* in_s[80];
                    for (uint32_t i = 0u; i < 80u; ++i) in_s[i] = sh[i].ptr;
                    for (uint32_t j = 0u; j < pt.ec; ++j) in_s[pt.er[j]] = nullptr;
                    AlignedBuf outs_b[9];
                    uint8_t* outs[9];
                    for (uint32_t j = 0u; j < pt.ec; ++j) { outs_b[j].alloc(S); outs[j] = outs_b[j].ptr; }
                    CHECK_TRUE(lrc_decode_erased(&pl, kti, pt.er, pt.ec, in_s, outs, S, wsd.ptr, wsd.bytes) == LYNX_SUCCESS,
                               "S2B D64/A64 decode");
                    for (uint32_t j = 0u; j < pt.ec; ++j) {
                        CHECK_TRUE(std::memcmp(outs[j], sh[pt.er[j]].ptr, S) == 0, "S2B D64/A64 decode exact");
                    }
                }
            }
        }

        /* 3b. L8 + TB-2: 1003 FROB16_ONDEMAND encode & 1x1/2x2/3x3/4x4 global decode across all ISAs (odd 4162 B!) */
        {
            LrcPlan p1003{};
            CHECK_TRUE(lrc_plan_init(LRC_VAR_ARENA_FROB16_ONDEMAND, 32u, 4u, 4u, &wh, &p1003) == LYNX_SUCCESS, "S2B 1003 init");
            const std::size_t S = 4162u;
            std::vector<AlignedBuf> sh(40u);
            const uint8_t* d_in[32]; uint8_t* l_out[4]; uint8_t* g_out[4];
            for (uint32_t i = 0u; i < 40u; ++i) {
                sh[i].alloc(S);
                fill_prng(sh[i].ptr, S, 0x100352BULL + i);
                if (i < 32u) d_in[i] = sh[i].ptr;
                else if (i < 36u) l_out[i - 32u] = sh[i].ptr;
                else g_out[i - 36u] = sh[i].ptr;
            }
            const auto* kt_sc = lynx_internal::kernel_table_for_isa(LYNX_ISA_SCALAR);
            AlignedBuf wse(lrc_workspace_bytes(&p1003, LRC_OP_ENCODE, S));
            AlignedBuf wsv(lrc_workspace_bytes(&p1003, LRC_OP_VERIFY, S));
            AlignedBuf wsd(lrc_workspace_bytes(&p1003, LRC_OP_DECODE, S));
            CHECK_TRUE(lrc_encode(&p1003, kt_sc, d_in, l_out, g_out, S, wse.ptr, wse.bytes) == LYNX_SUCCESS, "S2B 1003 sc enc");

            const uint32_t e1[2] = {0u, 1u};
            const uint32_t e2[3] = {0u, 1u, 2u};
            const uint32_t e3[4] = {0u, 1u, 2u, 3u};
            const uint32_t e4[5] = {0u, 1u, 2u, 3u, 4u};
            struct FPat { const uint32_t* er; uint32_t ec; };
            const FPat fpats[4] = {{e1, 2u}, {e2, 3u}, {e3, 4u}, {e4, 5u}};

            for (LynxCpuIsa isa : isas) {
                if (!lynx_internal::isa_is_supported(isa)) continue;
                const auto* kti = lynx_internal::kernel_table_for_isa(isa);
                AlignedBuf lp[4], gp[4];
                uint8_t* l_got[4]; uint8_t* g_got[4];
                for (uint32_t j = 0u; j < 4u; ++j) { lp[j].alloc(S); gp[j].alloc(S); l_got[j] = lp[j].ptr; g_got[j] = gp[j].ptr; }
                CHECK_TRUE(lrc_encode(&p1003, kti, d_in, l_got, g_got, S, wse.ptr, wse.bytes) == LYNX_SUCCESS, "S2B 1003 isa enc");
                for (uint32_t j = 0u; j < 4u; ++j) {
                    CHECK_TRUE(std::memcmp(l_got[j], sh[32 + j].ptr, S) == 0, "S2B 1003 L8 loc == SCALAR");
                    CHECK_TRUE(std::memcmp(g_got[j], sh[36 + j].ptr, S) == 0, "S2B 1003 L8 glob == SCALAR");
                }
                const uint8_t* all_s[40];
                for (uint32_t i = 0u; i < 40u; ++i) all_s[i] = sh[i].ptr;
                CHECK_TRUE(lrc_verify(&p1003, kti, all_s, S, wsv.ptr, wsv.bytes) == LYNX_SUCCESS, "S2B 1003 verify");

                for (const auto& fp : fpats) {
                    const uint8_t* in_s[40];
                    for (uint32_t i = 0u; i < 40u; ++i) in_s[i] = sh[i].ptr;
                    for (uint32_t j = 0u; j < fp.ec; ++j) in_s[fp.er[j]] = nullptr;
                    AlignedBuf ob[5]; uint8_t* outs[5];
                    for (uint32_t j = 0u; j < fp.ec; ++j) { ob[j].alloc(S); outs[j] = ob[j].ptr; }
                    CHECK_TRUE(lrc_decode_erased(&p1003, kti, fp.er, fp.ec, in_s, outs, S, wsd.ptr, wsd.bytes) == LYNX_SUCCESS,
                               "S2B 1003 decode");
                    for (uint32_t j = 0u; j < fp.ec; ++j) {
                        CHECK_TRUE(std::memcmp(outs[j], sh[fp.er[j]].ptr, S) == 0, "S2B 1003 decode exact");
                    }
                }
            }
        }

        /* 3c. L11 + L6: 300/308/309 multi-strip odd-tail encode/verify + L6 zero-mutation on uncorrectable */
        {
            LrcPlan p300{}, p308{}, p309{};
            CHECK_TRUE(lrc_plan_init(LRC_VAR_P300_SUMRANK, 16u, 2u, 4u, &wh, &p300) == LYNX_SUCCESS, "S2B 300 init");
            CHECK_TRUE(lrc_plan_init(LRC_VAR_P308_H4_ORBIT,   16u, 2u, 4u, &wh, &p308) == LYNX_SUCCESS, "S2B 308 init");
            CHECK_TRUE(lrc_plan_init(LRC_VAR_P309_H4_SHIFT4,  16u, 2u, 4u, &wh, &p309) == LYNX_SUCCESS, "S2B 309 init");
            const LrcPlan* pls[3] = {&p300, &p308, &p309};
            const std::size_t S = 12356u;
            for (const LrcPlan* pl : pls) {
                std::vector<AlignedBuf> sh(22u);
                const uint8_t* d_in[16]; uint8_t* l_out[2]; uint8_t* g_out[4];
                for (uint32_t i = 0u; i < 22u; ++i) {
                    sh[i].alloc(S);
                    fill_prng(sh[i].ptr, S, 0x3009ULL + i);
                    if (i < 16u) d_in[i] = sh[i].ptr;
                    else if (i < 18u) l_out[i - 16u] = sh[i].ptr;
                    else g_out[i - 18u] = sh[i].ptr;
                }
                const auto* kt_sc = lynx_internal::kernel_table_for_isa(LYNX_ISA_SCALAR);
                AlignedBuf wse(lrc_workspace_bytes(pl, LRC_OP_ENCODE, S));
                AlignedBuf wsv(lrc_workspace_bytes(pl, LRC_OP_VERIFY, S));
                CHECK_TRUE(lrc_encode(pl, kt_sc, d_in, l_out, g_out, S, wse.ptr, wse.bytes) == LYNX_SUCCESS, "S2B L11 sc enc");

                for (LynxCpuIsa isa : isas) {
                    if (!lynx_internal::isa_is_supported(isa)) continue;
                    const auto* kti = lynx_internal::kernel_table_for_isa(isa);
                    AlignedBuf lp[2], gp[4];
                    lp[0].alloc(S); lp[1].alloc(S);
                    uint8_t* lg[2] = {lp[0].ptr, lp[1].ptr};
                    uint8_t* gg[4];
                    for (uint32_t j = 0u; j < 4u; ++j) { gp[j].alloc(S); gg[j] = gp[j].ptr; }
                    CHECK_TRUE(lrc_encode(pl, kti, d_in, lg, gg, S, wse.ptr, wse.bytes) == LYNX_SUCCESS, "S2B L11 isa enc");
                    for (uint32_t j = 0u; j < 2u; ++j) CHECK_TRUE(std::memcmp(lg[j], sh[16 + j].ptr, S) == 0, "S2B L11 loc == SCALAR");
                    for (uint32_t j = 0u; j < 4u; ++j) CHECK_TRUE(std::memcmp(gg[j], sh[18 + j].ptr, S) == 0, "S2B L11 glob == SCALAR");

                    const uint8_t* all_s[22];
                    for (uint32_t i = 0u; i < 22u; ++i) all_s[i] = sh[i].ptr;
                    CHECK_TRUE(lrc_verify(pl, kti, all_s, S, wsv.ptr, wsv.bytes) == LYNX_SUCCESS, "S2B L11 verify clean");

                    for (uint32_t i = 0u; i < 22u; ++i) {
                        sh[i].ptr[S - 3u] ^= 0x01u;
                        CHECK_TRUE(lrc_verify(pl, kti, all_s, S, wsv.ptr, wsv.bytes) == LYNX_INTEGRITY_FAILURE,
                                   "S2B L11 1-bit flip rejected");
                        sh[i].ptr[S - 3u] ^= 0x01u;
                    }
                }
            }

            const auto* kt_act = &lynx_internal::active_kernel_table();
            std::vector<AlignedBuf> sh(22u);
            const uint8_t* in_s[22];
            for (uint32_t i = 0u; i < 22u; ++i) { sh[i].alloc(256u); fill_prng(sh[i].ptr, 256u, 0xAA00ULL + i); in_s[i] = sh[i].ptr; }
            const uint32_t bad_er[7] = {0u, 8u, 9u, 10u, 11u, 12u, 13u};
            AlignedBuf ob[7]; uint8_t* outs[7];
            for (uint32_t j = 0u; j < 7u; ++j) {
                ob[j].alloc(256u);
                std::memset(ob[j].ptr, 0xCCu, 256u);
                outs[j] = ob[j].ptr;
                in_s[bad_er[j]] = nullptr;
            }
            AlignedBuf wsd(lrc_workspace_bytes(&p300, LRC_OP_DECODE, 256u));
            CHECK_TRUE(lrc_decode_erased(&p300, kt_act, bad_er, 7u, in_s, outs, 256u, wsd.ptr, wsd.bytes) == LYNX_UNCORRECTABLE,
                       "S2B L6 uncorrectable rejected");
            for (uint32_t j = 0u; j < 7u; ++j) {
                for (std::size_t b = 0u; b < 256u; ++b) {
                    if (ob[j].ptr[b] != 0xCCu) {
                        CHECK_TRUE(false, "S2B L6 mutated caller output on uncorrectable!");
                        return false;
                    }
                }
            }
            ++g_assertions;
        }
    }

    /* 4. C4: Sha256StripeMbStream cross-ISA odd-tail equivalence & LX-308 64 KiB strip-batched w==3 */
    {
        using namespace lynx_internal::integrity;
        lynx_hash_t wh{};
        fill_prng(wh.bytes, sizeof(wh.bytes), 0xC45A256ULL);
        constexpr std::size_t kShB = 4161u;
        std::vector<AlignedBuf> d_sh(16u * 16u);
        for (std::size_t b = 0u; b < 16u; ++b) {
            for (std::size_t d = 0u; d < 16u; ++d) {
                d_sh[b * 16u + d].alloc(kShB);
                fill_prng(d_sh[b * 16u + d].ptr, kShB, 0x9900ULL + b * 31ULL + d);
            }
        }
        lynx_hash_t ref_dig[16];
        for (std::size_t b = 0u; b < 16u; ++b) {
            lynx_ro_t ro[16];
            for (std::size_t d = 0u; d < 16u; ++d) ro[d] = {d_sh[b * 16u + d].ptr, kShB};
            CHECK_TRUE(compute_stripe_digest(wh, 42ULL, 7ULL, ro, 16u, kShB, &ref_dig[b]) == LYNX_SUCCESS, "C4 ref digest");
        }
        const std::size_t counts[5] = {1u, 3u, 7u, 8u, 16u};
        const LynxCpuIsa sha_isas[4] = {LYNX_ISA_SCALAR, LYNX_ISA_SSSE3, LYNX_ISA_AVX2, LYNX_ISA_AVX512};
        for (LynxCpuIsa isa : sha_isas) {
            if (!lynx_internal::isa_is_supported(isa)) continue;
            for (std::size_t cnt : counts) {
                Sha256StripeMbStream mb{};
                CHECK_TRUE(sha256_stripe_mb_init(&mb, wh, 42ULL, 7ULL, cnt, 16u, kShB, isa) == LYNX_SUCCESS, "C4 mb init");
                for (std::size_t d = 0u; d < 16u; ++d) {
                    std::size_t off = 0u;
                    const std::size_t steps[3] = {63u, 1024u, kShB};
                    for (std::size_t st : steps) {
                        if (off >= kShB) break;
                        const std::size_t len = (kShB - off > st) ? st : (kShB - off);
                        const uint8_t* ptrs[16]{};
                        for (std::size_t b = 0u; b < cnt; ++b) ptrs[b] = d_sh[b * 16u + d].ptr + off;
                        CHECK_TRUE(sha256_stripe_mb_update(&mb, ptrs, len) == LYNX_SUCCESS, "C4 mb update");
                        off += len;
                    }
                }
                lynx_hash_t got_dig[16]{};
                CHECK_TRUE(sha256_stripe_mb_final(&mb, got_dig) == LYNX_SUCCESS, "C4 mb final");
                for (std::size_t b = 0u; b < cnt; ++b) {
                    CHECK_TRUE(std::memcmp(got_dig[b].bytes, ref_dig[b].bytes, LYNX_HASH_BYTES) == 0,
                               "C4 Sha256StripeMbStream == compute_stripe_digest");
                }
            }
        }

        LrcPlan p308{};
        CHECK_TRUE(lrc_plan_init(LRC_VAR_P308_H4_ORBIT, 16u, 2u, 4u, &wh, &p308) == LYNX_SUCCESS, "C4 p308 init");
        const std::size_t S64 = 65536u;
        const auto* kt_act = &lynx_internal::active_kernel_table();
        std::vector<AlignedBuf> clean(22u), work(22u);
        const uint8_t* d_ptrs[16]; uint8_t* l_ptrs[2]; uint8_t* g_ptrs[4];
        lynx_ro_t data_ro[16]; lynx_rw_t rw[22];
        for (uint32_t i = 0u; i < 22u; ++i) {
            clean[i].alloc(S64); work[i].alloc(S64);
            if (i < 16u) {
                fill_prng(clean[i].ptr, S64, 0x30864ULL + i);
                d_ptrs[i] = clean[i].ptr;
                data_ro[i] = {clean[i].ptr, S64};
            }
            rw[i] = {work[i].ptr, S64};
        }
        l_ptrs[0] = clean[16].ptr; l_ptrs[1] = clean[17].ptr;
        for (uint32_t j = 0u; j < 4u; ++j) g_ptrs[j] = clean[18 + j].ptr;
        AlignedBuf wse(lrc_workspace_bytes(&p308, LRC_OP_ENCODE, S64));
        AlignedBuf wsl(lrc_workspace_bytes(&p308, LRC_OP_LOCATE_EC, S64));
        CHECK_TRUE(lrc_encode(&p308, kt_act, d_ptrs, l_ptrs, g_ptrs, S64, wse.ptr, wse.bytes) == LYNX_SUCCESS, "C4 308 enc");
        lynx_hash_t dig{};
        CHECK_TRUE(compute_stripe_digest(wh, 9ULL, 3ULL, data_ro, 16u, S64, &dig) == LYNX_SUCCESS, "C4 308 dig");
        lynx_integrity_t auth = init_abi<lynx_integrity_t>();
        auth.scheme = LYNX_STRIPE_SHA256; auth.stripe_id = 9ULL; auth.generation = 3ULL; auth.expected_digest = dig;

        for (uint32_t i = 0u; i < 22u; ++i) std::memcpy(work[i].ptr, clean[i].ptr, S64);
        work[2].ptr[17]    ^= 0x73u; work[2].ptr[50000]  ^= 0x19u;
        work[11].ptr[4097] ^= 0xA4u; work[11].ptr[65535] ^= 0xC1u;
        work[19].ptr[8193] ^= 0x5Eu;
        lynx_error_report_t rep = init_abi<lynx_error_report_t>();
        CHECK_TRUE(lrc_p308_auth_locate_e3(&p308, kt_act, &auth, rw, S64, &rep, true, wsl.ptr, wsl.bytes) == LYNX_SUCCESS,
                   "C4 308 64KiB w=3 strip-batched heal");
        CHECK_TRUE(rep.errors == 3u, "C4 308 errors == 3");
        for (uint32_t i = 0u; i < 22u; ++i) {
            CHECK_TRUE(std::memcmp(work[i].ptr, clean[i].ptr, S64) == 0, "C4 308 healed exact");
        }
    }

    /* 5. C5: LRC1007/1008 <= 23.5 MiB 63T RAM Gate, LRC308 64 KiB 63T Tile Smoothing, & 8T lynx_correct */
    {
        lynx_hash_t wh{};
        fill_prng(wh.bytes, sizeof(wh.bytes), 0xC5001ULL);
        LrcPlan p1007{}, p1008{};
        CHECK_TRUE(lrc_plan_init(LRC_VAR_ARENA_D64_TRANSPOSE, 64u, 8u, 8u, &wh, &p1007) == LYNX_SUCCESS, "C5 1007 init");
        CHECK_TRUE(lrc_plan_init(LRC_VAR_ARENA_A64_TRANSPOSE, 64u, 8u, 8u, &wh, &p1008) == LYNX_SUCCESS, "C5 1008 init");
        const std::size_t ws1007 = lrc_workspace_bytes_mt(&p1007, LRC_OP_ENCODE, 1048576u, 63u);
        const std::size_t ws1008 = lrc_workspace_bytes_mt(&p1008, LRC_OP_ENCODE, 1048576u, 63u);
        CHECK_TRUE(ws1007 > 0u && ws1007 <= 24641536u, "C5 LRC1007 63T 1MiB encode ws <= 23.5 MiB");
        CHECK_TRUE(ws1008 > 0u && ws1008 <= 24641536u, "C5 LRC1008 63T 1MiB encode ws <= 23.5 MiB");

        const std::size_t S_tr = 8u * 8192u;
        const auto* kt_act = &lynx_internal::active_kernel_table();
        std::vector<AlignedBuf> sh(80u), mt_sh(16u);
        const uint8_t* d_in[64]; uint8_t* l1[8]; uint8_t* g1[8]; uint8_t* lm[8]; uint8_t* gm[8];
        for (uint32_t i = 0u; i < 80u; ++i) {
            sh[i].alloc(S_tr);
            fill_prng(sh[i].ptr, S_tr, 0x1008ULL + i);
            if (i < 64u) d_in[i] = sh[i].ptr;
            else if (i < 72u) l1[i - 64u] = sh[i].ptr;
            else g1[i - 72u] = sh[i].ptr;
        }
        for (uint32_t j = 0u; j < 8u; ++j) {
            mt_sh[j].alloc(S_tr); mt_sh[8u + j].alloc(S_tr);
            lm[j] = mt_sh[j].ptr; gm[j] = mt_sh[8u + j].ptr;
        }
        AlignedBuf wse1(lrc_workspace_bytes(&p1008, LRC_OP_ENCODE, S_tr));
        AlignedBuf wsem(lrc_workspace_bytes_mt(&p1008, LRC_OP_ENCODE, S_tr, 8u));
        AlignedBuf wsvm(lrc_workspace_bytes_mt(&p1008, LRC_OP_VERIFY, S_tr, 8u));
        CHECK_TRUE(lrc_encode(&p1008, kt_act, d_in, l1, g1, S_tr, wse1.ptr, wse1.bytes) == LYNX_SUCCESS, "C5 1008 1T enc");
        lynx_exec_t ex8_e = pool8.make_exec(wsem.ptr, wsem.bytes);
        CHECK_TRUE(lrc_encode_mt(&p1008, kt_act, d_in, lm, gm, S_tr, &ex8_e, wsem.ptr, wsem.bytes) == LYNX_SUCCESS, "C5 1008 8T enc");
        for (uint32_t j = 0u; j < 8u; ++j) {
            CHECK_TRUE(std::memcmp(lm[j], l1[j], S_tr) == 0, "C5 1008 8T zero-copy loc == 1T");
            CHECK_TRUE(std::memcmp(gm[j], g1[j], S_tr) == 0, "C5 1008 8T zero-copy glob == 1T");
        }
        const uint8_t* all_s[80];
        for (uint32_t i = 0u; i < 80u; ++i) all_s[i] = sh[i].ptr;
        lynx_exec_t ex8_v = pool8.make_exec(wsvm.ptr, wsvm.bytes);
        CHECK_TRUE(lrc_verify_mt(&p1008, kt_act, all_s, S_tr, &ex8_v, wsvm.ptr, wsvm.bytes) == LYNX_SUCCESS, "C5 1008 8T verify");
        sh[75].ptr[S_tr - 7u] ^= 0x04u;
        CHECK_TRUE(lrc_verify_mt(&p1008, kt_act, all_s, S_tr, &ex8_v, wsvm.ptr, wsvm.bytes) == LYNX_INTEGRITY_FAILURE,
                   "C5 1008 8T verify rejects corruption");
        sh[75].ptr[S_tr - 7u] ^= 0x04u;

        for (uint32_t fam = 0u; fam < 2u; ++fam) {
            lynx_config_t cfg = init_abi<lynx_config_t>();
            const std::size_t Sc = 65536u;
            if (fam == 0) {
                cfg.family = LYNX_CODE_CLAY; cfg.profile = LYNX_CLAY_SHARED16; cfg.layout = LYNX_LAYOUT_SHARED_ROTATE;
                cfg.k = 16u; cfg.r = 4u; cfg.l = 0u;
            } else {
                cfg.family = LYNX_CODE_LRC; cfg.profile = LYNX_PROFILE_LRC_1BYTE_H4_ORBIT; cfg.layout = LYNX_LAYOUT_LINEAR;
                cfg.k = 16u; cfg.r = 4u; cfg.l = 2u;
            }
            cfg.shard_bytes = Sc;
            lynx_info_t dinfo = init_abi<lynx_info_t>();
            CHECK_TRUE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &dinfo) == LYNX_SUCCESS, "C5 pub describe");
            AlignedBuf pmem(static_cast<std::size_t>(dinfo.plan_bytes));
            LynxPlan* pub = nullptr;
            CHECK_TRUE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, pmem.ptr, pmem.bytes, &pub) == LYNX_SUCCESS && pub != nullptr,
                       "C5 pub plan create");
            const uint32_t par_cnt = cfg.l + cfg.r;
            const uint32_t n = cfg.k + par_cnt;

            std::vector<AlignedBuf> clean(n), work(n);
            lynx_ro_t in_ro[22]; lynx_rw_t enc_rw[6]; lynx_rw_t cor_rw[22];
            for (uint32_t i = 0u; i < n; ++i) {
                clean[i].alloc(Sc); work[i].alloc(Sc);
                if (i < 16u) fill_prng(clean[i].ptr, Sc, 0xC5FAULL + fam * 99ULL + i);
                in_ro[i]  = {clean[i].ptr, Sc};
                cor_rw[i] = {work[i].ptr, Sc};
                if (i >= 16u) enc_rw[i - 16u] = {clean[i].ptr, Sc};
            }
            lynx_need_t ne = init_abi<lynx_need_t>();
            CHECK_TRUE(lynx_requirements(pub, LYNX_OP_ENCODE, nullptr, nullptr, 8u, n, &ne) == LYNX_SUCCESS, "C5 req enc");
            AlignedBuf wse(ne.workspace_bytes);
            lynx_in_t ein = init_abi<lynx_in_t>(); ein.space = LYNX_EXACT_SLOTS; ein.buffers = in_ro; ein.count = 16u;
            lynx_out_t eout = init_abi<lynx_out_t>(); eout.buffers = enc_rw; eout.count = par_cnt;
            lynx_exec_t eex = pool8.make_exec(wse.ptr, wse.bytes);
            CHECK_TRUE(lynx_encode(pub, &ein, &eout, &eex) == LYNX_SUCCESS, "C5 pub enc");

            lynx_hash_t dig{};
            lynx_info_t pinfo = init_abi<lynx_info_t>();
            CHECK_TRUE(lynx_plan_info(pub, &pinfo) == LYNX_SUCCESS, "C5 plan info");
            CHECK_TRUE(lynx_internal::integrity::compute_stripe_digest(
                           pinfo.wire_hash, 5ULL, 2ULL, in_ro, 16u, Sc, &dig) == LYNX_SUCCESS, "C5 stripe dig");

            lynx_integrity_t auth = init_abi<lynx_integrity_t>();
            auth.scheme = LYNX_STRIPE_SHA256; auth.stripe_id = 5ULL; auth.generation = 2ULL; auth.expected_digest = dig;

            lynx_ec_t ec = init_abi<lynx_ec_t>();
            ec.mode = LYNX_EC_BOUNDED_DISTANCE;
            ec.max_errors = 0u;
            ec.erased.words[0] = (1ULL << 1) | (1ULL << 17);

            lynx_need_t nc8 = init_abi<lynx_need_t>();
            CHECK_TRUE(lynx_requirements(pub, LYNX_OP_CORRECT, nullptr, &ec, 8u, n, &nc8) == LYNX_SUCCESS, "C5 req cor 8T");
            AlignedBuf wsc(nc8.workspace_bytes);
            lynx_out_t cout = init_abi<lynx_out_t>(); cout.buffers = cor_rw; cout.count = n;

            /* (a) Pure erasures (e = 0, s = 2) with VTC auth at 8T */
            for (uint32_t i = 0u; i < n; ++i) std::memcpy(work[i].ptr, clean[i].ptr, Sc);
            std::memset(work[1].ptr, 0xEEu, Sc);
            std::memset(work[17].ptr, 0xEEu, Sc);
            lynx_exec_t cex = pool8.make_exec(wsc.ptr, wsc.bytes);
            cex.auth = &auth;
            lynx_error_report_t rep = init_abi<lynx_error_report_t>();
            CHECK_TRUE(lynx_correct(pub, &ec, &cout, &rep, &cex) == LYNX_SUCCESS, "C5 8T lynx_correct pure erasures");
            CHECK_TRUE(rep.errors == 0u && rep.erasures == 2u && rep.authenticated == 1u, "C5 8T rep exact");
            for (uint32_t i = 0u; i < n; ++i) CHECK_TRUE(std::memcmp(work[i].ptr, clean[i].ptr, Sc) == 0, "C5 8T pure erasures healed");

            /* (b) Forged digest rejected with 0 B caller mutation! */
            std::memset(work[1].ptr, 0xABu, Sc);
            std::memset(work[17].ptr, 0xCDu, Sc);
            lynx_integrity_t forged = auth;
            forged.expected_digest.bytes[31] ^= 0x01u;
            cex.auth = &forged;
            CHECK_TRUE(lynx_correct(pub, &ec, &cout, &rep, &cex) == LYNX_INTEGRITY_FAILURE, "C5 8T forged VTC rejected");
            for (std::size_t b = 0u; b < Sc; ++b) {
                if (work[1].ptr[b] != 0xABu || work[17].ptr[b] != 0xCDu) {
                    CHECK_TRUE(false, "C5 8T forged VTC mutated caller buffer!");
                    return false;
                }
            }

            /* (c) 1 erasure + 1 silent corruption (e = 1, s = 1 <= d - 1, max_errors = 0) seamlessly falls back to 1T BDD! */
            ec.erased.words[0] = (1ULL << 2);
            for (uint32_t i = 0u; i < n; ++i) std::memcpy(work[i].ptr, clean[i].ptr, Sc);
            std::memset(work[2].ptr, 0xEEu, Sc);
            work[9].ptr[333] ^= 0x5Au;
            cex.auth = &auth;
            rep = init_abi<lynx_error_report_t>();
            CHECK_TRUE(lynx_correct(pub, &ec, &cout, &rep, &cex) == LYNX_SUCCESS, "C5 8T e=1+s=1 BDD fallback");
            CHECK_TRUE(rep.errors == 1u && rep.erasures == 1u, "C5 8T e=1+s=1 report");
            for (uint32_t i = 0u; i < n; ++i) CHECK_TRUE(std::memcmp(work[i].ptr, clean[i].ptr, Sc) == 0, "C5 8T e=1+s=1 healed");

            lynx_plan_destroy(pub);
        }
    }
    return true;
}

#if defined(__linux__) && !LYNX_HAS_ACTIVE_SANITIZER
struct ConstrainedStackJob {
    bool (*fn)(void*) noexcept;
    void* arg;
    bool  ok;
};

void* constrained_stack_entry(void* raw) noexcept {
    auto* job = static_cast<ConstrainedStackJob*>(raw);
    job->ok   = job->fn(job->arg);
    return nullptr;
}

bool run_on_128k_pthread(bool (*fn)(void*) noexcept, void* arg) noexcept {
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) return false;
    std::size_t stk = 131072u; /* Strict 128 KiB OS thread stack! */
#ifdef PTHREAD_STACK_MIN
    if (stk < static_cast<std::size_t>(PTHREAD_STACK_MIN)) {
        stk = static_cast<std::size_t>(PTHREAD_STACK_MIN);
    }
#endif
    if (pthread_attr_setstacksize(&attr, stk) != 0) {
        (void)pthread_attr_destroy(&attr);
        return false;
    }
    ConstrainedStackJob job{fn, arg, false};
    pthread_t tid{};
    const int rc = pthread_create(&tid, &attr, &constrained_stack_entry, &job);
    const int drc = pthread_attr_destroy(&attr);
    if (rc != 0) return false;
    if (drc != 0) {
        (void)pthread_join(tid, nullptr);
        return false;
    }
    if (pthread_join(tid, nullptr) != 0) return false;
    return job.ok;
}

struct SmallStackParItem {
    LynxTaskFn   task;
    void*        task_ctx;
    uint32_t     worker;
    std::size_t  begin;
    std::size_t  end;
};

void* small_stack_par_worker(void* raw) noexcept {
    auto* it = static_cast<SmallStackParItem*>(raw);
    it->task(it->task_ctx, it->worker, it->begin, it->end);
    return nullptr;
}

std::atomic<uint32_t> g_128k_pthread_spawn_failures{0u};
std::atomic<uint32_t> g_128k_pthread_spawn_total{0u};

void LYNX_CALL parallel_for_128k_pthreads(
    void*        ctx,
    uint32_t     workers,
    std::size_t  items,
    LynxTaskFn   task,
    void*        task_ctx) noexcept {
    (void)ctx;
    if (task == nullptr || items == 0u) return;
    const uint32_t w = (workers == 0u) ? 1u : ((workers > 16u) ? 16u : workers);
    const std::size_t eff_w = (static_cast<std::size_t>(w) < items) ? static_cast<std::size_t>(w) : items;
    SmallStackParItem args[16]{};
    pthread_t tids[16]{};
    bool spawned[16]{};

    std::size_t stk = 131072u; /* 128 KiB per worker thread! */
#ifdef PTHREAD_STACK_MIN
    if (stk < static_cast<std::size_t>(PTHREAD_STACK_MIN)) {
        stk = static_cast<std::size_t>(PTHREAD_STACK_MIN);
    }
#endif
    for (std::size_t i = 0u; i < eff_w; ++i) {
        const std::size_t b = (items * i) / eff_w;
        const std::size_t e = (items * (i + 1u)) / eff_w;
        args[i] = {task, task_ctx, static_cast<uint32_t>(i), b, e};
        pthread_attr_t attr;
        if (pthread_attr_init(&attr) != 0) {
            g_128k_pthread_spawn_failures.fetch_add(1u, std::memory_order_relaxed);
            continue;
        }
        if (pthread_attr_setstacksize(&attr, stk) == 0 &&
            pthread_create(&tids[i], &attr, &small_stack_par_worker, &args[i]) == 0) {
            spawned[i] = true;
            g_128k_pthread_spawn_total.fetch_add(1u, std::memory_order_relaxed);
        } else {
            g_128k_pthread_spawn_failures.fetch_add(1u, std::memory_order_relaxed);
        }
        if (pthread_attr_destroy(&attr) != 0) {
            g_128k_pthread_spawn_failures.fetch_add(1u, std::memory_order_relaxed);
        }
    }
    for (std::size_t i = 0u; i < eff_w; ++i) {
        if (spawned[i]) {
            if (pthread_join(tids[i], nullptr) != 0) {
                g_128k_pthread_spawn_failures.fetch_add(1u, std::memory_order_relaxed);
            }
        }
    }
}

bool stack128k_all_families_body(void*) noexcept {
    using namespace lynx_internal::lrc;
    /* 1. P1-LX-STK-01/02 (B-P1-3): Clay100 & Clay101 16+4 4-group frontier {0,4,8,12} on 128 KiB caller & 128 KiB workers! */
    for (uint32_t cidx = 0u; cidx < 2u; ++cidx) {
        lynx_config_t cfg = init_abi<lynx_config_t>();
        cfg.family  = LYNX_CODE_CLAY;
        cfg.profile = (cidx == 0u) ? LYNX_PROFILE_CLAY_STANDARD : LYNX_CLAY_SHARED16;
        cfg.layout  = (cidx == 0u) ? LYNX_LAYOUT_HELPER_MINIMAX  : LYNX_SHARED_ROTATE;
        cfg.k       = 16u;
        cfg.r       = 4u;
        lynx_clay::ClayEnginePlan eng{};
        if (lynx_clay::clay_engine_init(&cfg, LYNX_ISA_AUTO, &eng) != LYNX_SUCCESS) return false;
        const std::size_t sub_b = (cidx == 0u) ? 256u : 2048u;
        const std::size_t S     = static_cast<std::size_t>(eng.base.geom.alpha) * sub_b;
        std::vector<AlignedBuf> sh(20u);
        const uint8_t* d_ptrs[16];
        uint8_t* p_ptrs[4];
        for (uint32_t i = 0u; i < 20u; ++i) {
            if (!sh[i].alloc(S)) return false;
            fill_prng(sh[i].ptr, S, 0x57AC00ULL + cidx * 37ULL + i);
            if (i < 16u) d_ptrs[i] = sh[i].ptr;
            else p_ptrs[i - 16u] = sh[i].ptr;
        }
        AlignedBuf wse(lynx_clay::clay_engine_workspace_bytes_mt(&eng, lynx_clay::CLAY_ENGINE_OP_ENCODE, sub_b, 0u, 4u));
        lynx_exec_t exe = init_abi<lynx_exec_t>();
        exe.workspace = {wse.ptr, wse.bytes}; exe.workers = 4u;
        exe.parallel_for = &parallel_for_128k_pthreads;
        if (lynx_clay::clay_engine_encode_mt(&eng, d_ptrs, p_ptrs, sub_b, &exe, wse.ptr, wse.bytes) != LYNX_SUCCESS) return false;

        const uint32_t er[4] = {0u, 4u, 8u, 12u};
        const uint8_t* in[20];
        for (uint32_t i = 0u; i < 20u; ++i) in[i] = sh[i].ptr;
        for (uint32_t j = 0u; j < 4u; ++j) in[er[j]] = nullptr;
        AlignedBuf o0(S), o1(S), o2(S), o3(S);
        uint8_t* outs[4] = {o0.ptr, o1.ptr, o2.ptr, o3.ptr};
        AlignedBuf wsd(lynx_clay::clay_engine_workspace_bytes_mt(&eng, lynx_clay::CLAY_ENGINE_OP_DECODE, sub_b, 4u, 4u));
        lynx_exec_t exd = init_abi<lynx_exec_t>();
        exd.workspace = {wsd.ptr, wsd.bytes}; exd.workers = 4u;
        exd.parallel_for = &parallel_for_128k_pthreads;
        if (lynx_clay::clay_engine_decode_mt(&eng, er, 4u, in, outs, sub_b, &exd, wsd.ptr, wsd.bytes) != LYNX_SUCCESS) return false;
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (std::memcmp(outs[j], sh[er[j]].ptr, S) != 0) return false;
        }
    }

    /* 2. P1-LX-STK-03 (B-P1-4): Cyc202 (profile=202, 64+16, S=1,080,000) B=6 + Y10 encode & decode on 128 KiB stacks! */
    {
        lynx_config_t cfg = init_abi<lynx_config_t>();
        cfg.family  = LYNX_CODE_WIDE;
        cfg.profile = static_cast<LynxProfile>(202);
        cfg.layout  = LYNX_LAYOUT_LINEAR;
        cfg.k       = 64u;
        cfg.r       = 16u;
        lynx::cyclic::CyclicEnginePlan eng{};
        if (lynx::cyclic::cyclic_engine_init(&eng, &cfg, LYNX_ISA_AUTO) != LYNX_SUCCESS) return false;
        constexpr std::size_t S = 1080000u;
        std::vector<AlignedBuf> sh(80u);
        const uint8_t* d_ptrs[64];
        uint8_t* p_ptrs[16];
        for (uint32_t i = 0u; i < 80u; ++i) {
            if (!sh[i].alloc(S)) return false;
            fill_prng(sh[i].ptr, S, 0x57AC202ULL + i);
            if (i < 64u) d_ptrs[i] = sh[i].ptr;
            else p_ptrs[i - 64u] = sh[i].ptr;
        }
        std::size_t wse_b = 0u, wsd_b = 0u;
        if (lynx::cyclic::cyclic_engine_workspace_bytes_mt(eng, lynx::cyclic::CYCLIC_OP_ENCODE, S, 4u, &wse_b) != LYNX_SUCCESS) return false;
        if (lynx::cyclic::cyclic_engine_workspace_bytes_mt(eng, lynx::cyclic::CYCLIC_OP_DECODE_ERASURES, S, 4u, &wsd_b) != LYNX_SUCCESS) return false;
        AlignedBuf wse(wse_b), wsd(wsd_b);
        lynx_exec_t exe = init_abi<lynx_exec_t>();
        exe.workspace = {wse.ptr, wse.bytes}; exe.workers = 4u;
        exe.parallel_for = &parallel_for_128k_pthreads;
        if (lynx::cyclic::cyclic_engine_encode_mt(eng, d_ptrs, p_ptrs, S, &exe, wse.ptr, wse.bytes) != LYNX_SUCCESS) return false;

        const uint32_t er[5] = {0u, 16u, 32u, 48u, 49u};
        uint8_t* io[80];
        std::vector<AlignedBuf> rec(5u);
        for (uint32_t i = 0u; i < 80u; ++i) {
            io[i] = sh[i].ptr;
        }
        for (uint32_t j = 0u; j < 5u; ++j) {
            if (!rec[j].alloc(S)) return false;
            std::memset(rec[j].ptr, 0xEEu, S);
            io[er[j]] = rec[j].ptr;
        }
        lynx_exec_t exd = init_abi<lynx_exec_t>();
        exd.workspace = {wsd.ptr, wsd.bytes}; exd.workers = 4u;
        exd.parallel_for = &parallel_for_128k_pthreads;
        uint32_t err_cnt = 0u;
        if (lynx::cyclic::cyclic_engine_decode_mt(eng, io, er, 5u, S, LYNX_EC_BOUNDED_DISTANCE, false, nullptr, &exd, wsd.ptr, wsd.bytes, nullptr, &err_cnt) != LYNX_SUCCESS) return false;
        for (uint32_t j = 0u; j < 5u; ++j) {
            if (std::memcmp(rec[j].ptr, sh[er[j]].ptr, S) != 0) return false;
        }
    }

    /* 3. P1-LX-STK-05: Cyc230 compact stack verify (S=65,536, ws=64B) on 128 KiB worker stacks! */
    {
        lynx_config_t cfg = init_abi<lynx_config_t>();
        cfg.family  = LYNX_CODE_WIDE;
        cfg.profile = LYNX_PROFILE_TRANSPOSE_FLAT_T16;
        cfg.layout  = LYNX_LAYOUT_LINEAR;
        cfg.k       = 64u;
        cfg.r       = 16u;
        lynx::cyclic::CyclicEnginePlan eng{};
        if (lynx::cyclic::cyclic_engine_init(&eng, &cfg, LYNX_ISA_AUTO) != LYNX_SUCCESS) return false;
        constexpr std::size_t S = 65536u;
        std::vector<AlignedBuf> sh(80u);
        const uint8_t* d_ptrs[64]; uint8_t* p_ptrs[16]; const uint8_t* all_ptrs[80];
        for (uint32_t i = 0u; i < 80u; ++i) {
            if (!sh[i].alloc(S)) return false;
            fill_prng(sh[i].ptr, S, 0x57AC230ULL + i);
            all_ptrs[i] = sh[i].ptr;
            if (i < 64u) d_ptrs[i] = sh[i].ptr;
            else p_ptrs[i - 64u] = sh[i].ptr;
        }
        std::size_t wse_b = 0u, wsv_b = 0u;
        if (lynx::cyclic::cyclic_engine_workspace_bytes(eng, lynx::cyclic::CYCLIC_OP_ENCODE, S, &wse_b) != LYNX_SUCCESS) return false;
        if (lynx::cyclic::cyclic_engine_workspace_bytes_mt(eng, lynx::cyclic::CYCLIC_OP_VERIFY, S, 4u, &wsv_b) != LYNX_SUCCESS) return false;
        AlignedBuf wse(wse_b), wsv(wsv_b);
        if (lynx::cyclic::cyclic_engine_encode_mt(eng, d_ptrs, p_ptrs, S, nullptr, wse.ptr, wse.bytes) != LYNX_SUCCESS) return false;
        lynx_exec_t exv = init_abi<lynx_exec_t>();
        exv.workspace = {wsv.ptr, wsv.bytes}; exv.workers = 4u;
        exv.parallel_for = &parallel_for_128k_pthreads;
        if (lynx::cyclic::cyclic_engine_verify_stripe_mt(eng, all_ptrs, S, nullptr, &exv, wsv.ptr, wsv.bytes) != LYNX_SUCCESS) return false;
    }

    /* 4. P1-LX-STK-04 & A-P1-05: LRC 1003 (AVX512 + AVX512_GFNI conj136), 1007 Moore64, & P308 auth_locate_e3 on 128 KiB stacks! */
    {
        lynx_hash_t wh{};
        fill_prng(wh.bytes, sizeof(wh.bytes), 0x57AC1003ULL);
        const LynxCpuIsa target_isa = lynx_internal::isa_is_supported(LYNX_ISA_AVX512) ? LYNX_ISA_AVX512 : LYNX_ISA_SCALAR;
        const LynxCpuIsa gfni_isa   = lynx_internal::isa_is_supported(LYNX_ISA_AVX512_GFNI) ? static_cast<LynxCpuIsa>(LYNX_ISA_AVX512_GFNI) : target_isa;
        const auto* kt = lynx_internal::kernel_table_for_isa(target_isa);
        const auto* kt_gfni = lynx_internal::kernel_table_for_isa(gfni_isa);
        auto p1003 = std::make_unique<LrcPlan>();
        if (lrc_plan_init(LRC_VAR_ARENA_FROB16_ONDEMAND, 32u, 4u, 4u, &wh, p1003.get()) != LYNX_SUCCESS) return false;
        constexpr std::size_t S = 16384u;
        std::vector<AlignedBuf> sh(40u);
        const uint8_t* d_in[32]; uint8_t* l_out[4]; uint8_t* g_out[4];
        for (uint32_t i = 0u; i < 40u; ++i) {
            if (!sh[i].alloc(S)) return false;
            fill_prng(sh[i].ptr, S, 0x1003AULL + i);
            if (i < 32u) d_in[i] = sh[i].ptr;
            else if (i < 36u) l_out[i - 32u] = sh[i].ptr;
            else g_out[i - 36u] = sh[i].ptr;
        }
        AlignedBuf wse(lrc_workspace_bytes_mt(p1003.get(), LRC_OP_ENCODE, S, 4u));
        lynx_exec_t exe = init_abi<lynx_exec_t>();
        exe.workspace = {wse.ptr, wse.bytes}; exe.workers = 4u;
        exe.parallel_for = &parallel_for_128k_pthreads;
        if (lrc_encode_mt(p1003.get(), kt, d_in, l_out, g_out, S, &exe, wse.ptr, wse.bytes) != LYNX_SUCCESS) return false;
        if (lrc_encode_mt(p1003.get(), kt_gfni, d_in, l_out, g_out, S, &exe, wse.ptr, wse.bytes) != LYNX_SUCCESS) return false;

        /* Also run Profile 1007 (LRC_VAR_ARENA_D64_TRANSPOSE, 64+8+8) encode + decode on 128 KiB workers! */
        auto p1007 = std::make_unique<LrcPlan>();
        if (lrc_plan_init(LRC_VAR_ARENA_D64_TRANSPOSE, 64u, 8u, 8u, &wh, p1007.get()) != LYNX_SUCCESS) return false;
        constexpr std::size_t S7 = 16384u;
        std::vector<AlignedBuf> sh7(80u);
        const uint8_t* d7[64]; uint8_t* l7[8]; uint8_t* g7[8]; const uint8_t* dec_in7[80];
        for (uint32_t i = 0u; i < 80u; ++i) {
            if (!sh7[i].alloc(S7)) return false;
            fill_prng(sh7[i].ptr, S7, 0x1007AULL + i);
            dec_in7[i] = sh7[i].ptr;
            if (i < 64u) d7[i] = sh7[i].ptr;
            else if (i < 72u) l7[i - 64u] = sh7[i].ptr;
            else g7[i - 72u] = sh7[i].ptr;
        }
        AlignedBuf wse7(lrc_workspace_bytes_mt(p1007.get(), LRC_OP_ENCODE, S7, 4u));
        lynx_exec_t exe7 = init_abi<lynx_exec_t>();
        exe7.workspace = {wse7.ptr, wse7.bytes}; exe7.workers = 4u;
        exe7.parallel_for = &parallel_for_128k_pthreads;
        if (lrc_encode_mt(p1007.get(), kt, d7, l7, g7, S7, &exe7, wse7.ptr, wse7.bytes) != LYNX_SUCCESS) return false;
        const uint32_t er7[3] = {0u, 1u, 32u};
        dec_in7[0] = nullptr; dec_in7[1] = nullptr; dec_in7[32] = nullptr;
        AlignedBuf r7_0(S7), r7_1(S7), r7_2(S7);
        uint8_t* outs7[3] = {r7_0.ptr, r7_1.ptr, r7_2.ptr};
        AlignedBuf wsd7(lrc_workspace_bytes_mt(p1007.get(), LRC_OP_DECODE, S7, 4u));
        lynx_exec_t exd7 = init_abi<lynx_exec_t>();
        exd7.workspace = {wsd7.ptr, wsd7.bytes}; exd7.workers = 4u;
        exd7.parallel_for = &parallel_for_128k_pthreads;
        if (lrc_decode_erased_mt(p1007.get(), kt, er7, 3u, dec_in7, outs7, S7, &exd7, wsd7.ptr, wsd7.bytes) != LYNX_SUCCESS) return false;
        if (std::memcmp(r7_0.ptr, sh7[0].ptr, S7) != 0 ||
            std::memcmp(r7_1.ptr, sh7[1].ptr, S7) != 0 ||
            std::memcmp(r7_2.ptr, sh7[32].ptr, S7) != 0) return false;

        /* Also exercise A-P1-05 lrc_p308_auth_locate_e3 (e=3 heal) directly on the 128 KiB pthread! */
        auto p308 = std::make_unique<LrcPlan>();
        if (lrc_plan_init(LRC_VAR_P308_H4_ORBIT, 16u, 2u, 4u, &wh, p308.get()) != LYNX_SUCCESS) return false;
        constexpr std::size_t S308 = 16384u;
        std::vector<AlignedBuf> cl308(22u), wk308(22u);
        const uint8_t* d308[16]; uint8_t* l308[2]; uint8_t* g308[4];
        lynx_ro_t dro308[16]; lynx_rw_t rw308[22];
        for (uint32_t i = 0u; i < 22u; ++i) {
            if (!cl308[i].alloc(S308) || !wk308[i].alloc(S308)) return false;
            if (i < 16u) {
                fill_prng(cl308[i].ptr, S308, 0x308E3ULL + i);
                d308[i] = cl308[i].ptr;
                dro308[i] = {cl308[i].ptr, S308};
            }
            rw308[i] = {wk308[i].ptr, S308};
        }
        l308[0] = cl308[16].ptr; l308[1] = cl308[17].ptr;
        for (uint32_t j = 0u; j < 4u; ++j) g308[j] = cl308[18 + j].ptr;
        AlignedBuf wse308(lrc_workspace_bytes(p308.get(), LRC_OP_ENCODE, S308));
        AlignedBuf wsl308(lrc_workspace_bytes(p308.get(), LRC_OP_LOCATE_EC, S308));
        if (lrc_encode(p308.get(), kt_gfni, d308, l308, g308, S308, wse308.ptr, wse308.bytes) != LYNX_SUCCESS) return false;
        lynx_hash_t dig308{};
        if (lynx_internal::integrity::compute_stripe_digest(wh, 11ULL, 5ULL, dro308, 16u, S308, &dig308) != LYNX_SUCCESS) return false;
        lynx_integrity_t auth308 = init_abi<lynx_integrity_t>();
        auth308.scheme = LYNX_STRIPE_SHA256; auth308.stripe_id = 11ULL; auth308.generation = 5ULL; auth308.expected_digest = dig308;
        for (uint32_t i = 0u; i < 22u; ++i) std::memcpy(wk308[i].ptr, cl308[i].ptr, S308);
        wk308[2].ptr[17] ^= 0x73u; wk308[11].ptr[4097] ^= 0xA4u; wk308[19].ptr[8193] ^= 0x5Eu;
        lynx_error_report_t rep308 = init_abi<lynx_error_report_t>();
        if (lrc_p308_auth_locate_e3(p308.get(), kt_gfni, &auth308, rw308, S308, &rep308, true, wsl308.ptr, wsl308.bytes) != LYNX_SUCCESS) return false;
        if (rep308.errors != 3u) return false;
        for (uint32_t i = 0u; i < 22u; ++i) {
            if (std::memcmp(wk308[i].ptr, cl308[i].ptr, S308) != 0) return false;
        }
    }
    return true;
}
#endif

bool test_round2_p1_review_fixes(FixedThreadPool& pool8) {
    using namespace lynx_internal::lrc;
    using namespace lynx_internal::integrity;

    const LynxCpuIsa isas[6] = {
        LYNX_ISA_SCALAR, LYNX_ISA_SSSE3, LYNX_ISA_AVX2,
        LYNX_ISA_AVX2_GFNI, LYNX_ISA_AVX512, LYNX_ISA_AVX512_GFNI
    };

    /* 1. A-P1-1: Profile 300 wide geometry (40+2+2) describe + plan_create + encode/repair parity & 16+1+4 non-mutation! */
    {
        lynx_config_t cfg = init_abi<lynx_config_t>();
        cfg.family      = LYNX_CODE_LRC;
        cfg.profile     = LYNX_LRC_MR_SUMRANK;
        cfg.layout      = LYNX_LAYOUT_LINEAR;
        cfg.k           = 40u;
        cfg.l           = 2u;
        cfg.r           = 2u;
        cfg.shard_bytes = 4096u;

        lynx_info_t info = init_abi<lynx_info_t>();
        CHECK_TRUE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS, "A-P1-1 40+2+2 describe");
        AlignedBuf pmem(static_cast<std::size_t>(info.plan_bytes));
        LynxPlan* plan = nullptr;
        CHECK_TRUE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, pmem.ptr, pmem.bytes, &plan) == LYNX_SUCCESS && plan != nullptr,
                   "A-P1-1 40+2+2 lynx_plan_create");

        std::vector<AlignedBuf> sh(44u);
        lynx_ro_t in_ro[44];
        lynx_rw_t par_rw[4];
        for (uint32_t i = 0u; i < 44u; ++i) {
            CHECK_TRUE(sh[i].alloc(4096u), "A-P1-1 alloc");
            fill_prng(sh[i].ptr, 4096u, 0x4022ULL + i);
            in_ro[i] = {sh[i].ptr, 4096u};
            if (i >= 40u) par_rw[i - 40u] = {sh[i].ptr, 4096u};
        }
        lynx_need_t ne = init_abi<lynx_need_t>();
        CHECK_TRUE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 44u, &ne) == LYNX_SUCCESS, "A-P1-1 req enc");
        AlignedBuf wse(ne.workspace_bytes);
        lynx_in_t ein = init_abi<lynx_in_t>(); ein.space = LYNX_EXACT_SLOTS; ein.buffers = in_ro; ein.count = 40u;
        lynx_out_t eout = init_abi<lynx_out_t>(); eout.buffers = par_rw; eout.count = 4u;
        lynx_exec_t eex = init_abi<lynx_exec_t>(); eex.workspace = {wse.ptr, wse.bytes}; eex.workers = 1u;
        CHECK_TRUE(lynx_encode(plan, &ein, &eout, &eex) == LYNX_SUCCESS, "A-P1-1 40+2+2 encode");

        lynx_ec_t ec = init_abi<lynx_ec_t>();
        ec.mode = LYNX_EC_BOUNDED_DISTANCE;
        ec.max_errors = 0u;
        ec.erased.words[0] = (1ULL << 0) | (1ULL << 19) | (1ULL << 25); /* 2 in group 0 + 1 in group 1! */
        lynx_need_t nr = init_abi<lynx_need_t>();
        CHECK_TRUE(lynx_requirements(plan, LYNX_OP_CORRECT, nullptr, &ec, 1u, 44u, &nr) == LYNX_SUCCESS, "A-P1-1 req cor");
        AlignedBuf wsr(nr.workspace_bytes);
        std::vector<AlignedBuf> work(44u);
        lynx_rw_t cor_rw[44];
        for (uint32_t i = 0u; i < 44u; ++i) {
            work[i].alloc(4096u);
            std::memcpy(work[i].ptr, sh[i].ptr, 4096u);
            cor_rw[i] = {work[i].ptr, 4096u};
        }
        std::memset(work[0].ptr, 0xEEu, 4096u);
        std::memset(work[19].ptr, 0xEEu, 4096u);
        std::memset(work[25].ptr, 0xEEu, 4096u);
        lynx_out_t cout = init_abi<lynx_out_t>(); cout.buffers = cor_rw; cout.count = 44u;
        lynx_exec_t rex = init_abi<lynx_exec_t>(); rex.workspace = {wsr.ptr, wsr.bytes}; rex.workers = 1u;
        lynx_error_report_t rep = init_abi<lynx_error_report_t>();
        CHECK_TRUE(lynx_correct(plan, &ec, &cout, &rep, &rex) == LYNX_SUCCESS, "A-P1-1 40+2+2 correct");
        CHECK_TRUE(std::memcmp(work[0].ptr, sh[0].ptr, 4096u) == 0 &&
                   std::memcmp(work[19].ptr, sh[19].ptr, 4096u) == 0 &&
                   std::memcmp(work[25].ptr, sh[25].ptr, 4096u) == 0,
                   "A-P1-1 40+2+2 correct exact");
        lynx_plan_destroy(plan);

        /* Invalid 16+1+4 must fail preflight cleanly WITHOUT clearing/mutating destination LrcPlan! */
        lynx_hash_t wh{};
        alignas(LrcPlan) uint8_t raw_pl[sizeof(LrcPlan)];
        std::memset(raw_pl, 0x5Au, sizeof(raw_pl));
        CHECK_TRUE(lrc_plan_init(LRC_VAR_P300_SUMRANK, 16u, 1u, 4u, &wh, reinterpret_cast<LrcPlan*>(raw_pl)) == LYNX_INVALID_GEOMETRY,
                   "A-P1-1 16+1+4 rejected by preflight");
        for (std::size_t b = 0u; b < sizeof(raw_pl); ++b) {
            if (raw_pl[b] != 0x5Au) {
                CHECK_TRUE(false, "A-P1-1 16+1+4 mutated out_plan on preflight failure!");
                return false;
            }
        }
        ++g_assertions;
    }

    /* 2. A-P1-2 & A-P1-3 & A-P2-2: Sha256StripeMbStream error/truncation contracts, batch LYNX_OVERLAP, & 1B LRC308 collision! */
    {
        lynx_hash_t wh{};
        fill_prng(wh.bytes, sizeof(wh.bytes), 0xA1A2ULL);
        uint8_t lane0[128], lane1[128];
        fill_prng(lane0, sizeof(lane0), 0x101ULL);
        fill_prng(lane1, sizeof(lane1), 0x102ULL);

        const LynxCpuIsa sha_isas[4] = {LYNX_ISA_SCALAR, LYNX_ISA_SSSE3, LYNX_ISA_AVX2, LYNX_ISA_AVX512};
        for (LynxCpuIsa isa : sha_isas) {
            if (!lynx_internal::isa_is_supported(isa)) continue;

            /* (a) Null active lane pointer rejected without mutating out_digests */
            {
                Sha256StripeMbStream mb{};
                CHECK_TRUE(sha256_stripe_mb_init(&mb, wh, 1ULL, 1ULL, 2u, 2u, 64u, isa) == LYNX_SUCCESS, "A-P1-2 init null");
                const uint8_t* bad_ptrs[16]{};
                bad_ptrs[0] = lane0;
                bad_ptrs[1] = nullptr;
                CHECK_TRUE(sha256_stripe_mb_update(&mb, bad_ptrs, 32u) == LYNX_INVALID_ARGUMENT, "A-P1-2 null lane rejected");
                lynx_hash_t out_d[2];
                std::memset(out_d, 0xCCu, sizeof(out_d));
                CHECK_TRUE(sha256_stripe_mb_final(&mb, out_d) == LYNX_INVALID_ARGUMENT, "A-P1-2 sticky err on final");
                for (std::size_t i = 0u; i < sizeof(out_d); ++i) {
                    if (reinterpret_cast<const uint8_t*>(out_d)[i] != 0xCCu) {
                        CHECK_TRUE(false, "A-P1-2 mutated out_digests after null lane!");
                        return false;
                    }
                }
            }
            /* (b) Truncated & over-length stream rejected without mutating out_digests */
            {
                Sha256StripeMbStream mb{};
                CHECK_TRUE(sha256_stripe_mb_init(&mb, wh, 1ULL, 1ULL, 2u, 2u, 64u, isa) == LYNX_SUCCESS, "A-P1-2 init trunc");
                const uint8_t* ptrs[16]{};
                ptrs[0] = lane0; ptrs[1] = lane1;
                CHECK_TRUE(sha256_stripe_mb_update(&mb, ptrs, 64u) == LYNX_SUCCESS, "A-P1-2 partial update");
                lynx_hash_t out_d[2];
                std::memset(out_d, 0xDDu, sizeof(out_d));
                CHECK_TRUE(sha256_stripe_mb_final(&mb, out_d) == LYNX_INVALID_SIZE, "A-P1-2 truncated final rejected");
                for (std::size_t i = 0u; i < sizeof(out_d); ++i) {
                    if (reinterpret_cast<const uint8_t*>(out_d)[i] != 0xDDu) {
                        CHECK_TRUE(false, "A-P1-2 mutated out_digests on truncated final!");
                        return false;
                    }
                }

                Sha256StripeMbStream mb_ov{};
                CHECK_TRUE(sha256_stripe_mb_init(&mb_ov, wh, 1ULL, 1ULL, 2u, 2u, 64u, isa) == LYNX_SUCCESS, "A-P1-2 init over");
                CHECK_TRUE(sha256_stripe_mb_update(&mb_ov, ptrs, 129u) == LYNX_INVALID_SIZE, "A-P1-2 over-length rejected");
            }
            /* (c) A-P1-3: compute_stripe_digests_batch & compute_leaf_digests_batch reject output aliasing input! */
            {
                lynx_hash_t out_s[2]{};
                out_s[0].bytes[0] = 0x00u;
                const uint8_t s0 = 0x01u;
                const uint64_t sids[2] = {1ULL, 2ULL};
                const uint64_t gens[2] = {1ULL, 1ULL};
                const lynx_ro_t batch_ro[2] = {{&s0, 1u}, {&out_s[0].bytes[0], 1u}};
                CHECK_TRUE(compute_stripe_digests_batch(wh, sids, gens, batch_ro, 2u, 1u, 1u, out_s, isa) == LYNX_OVERLAP,
                           "A-P1-3 stripe batch overlap rejected");
                CHECK_TRUE(out_s[0].bytes[0] == 0x00u, "A-P1-3 stripe batch 0 mutation on overlap");

                lynx_range_t rng[2]{};
                rng[0] = {0u, LYNX_STORED, 0ULL, 1ULL};
                rng[1] = {1u, LYNX_STORED, 0ULL, 1ULL};
                CHECK_TRUE(compute_leaf_digests_batch(wh, 1ULL, gens, rng, batch_ro, 2u, out_s, isa) == LYNX_OVERLAP,
                           "A-P1-3 leaf batch overlap rejected");
            }
        }

        /* (d) A-P2-2 & A-P2-3: 1-byte LRC308 ambiguous w=3 support collision exercising stack_strips multi-candidate batching! */
        {
            LrcPlan p308{};
            CHECK_TRUE(lrc_plan_init(LRC_VAR_P308_H4_ORBIT, 16u, 2u, 4u, &wh, &p308) == LYNX_SUCCESS, "A-P2-2 p308 init");
            const auto* kt_act = &lynx_internal::active_kernel_table();
            uint8_t clean1[22], work1[22];
            const uint8_t* d_ptrs[16]; uint8_t* l_ptrs[2] = {&clean1[16], &clean1[17]};
            uint8_t* g_ptrs[4] = {&clean1[18], &clean1[19], &clean1[20], &clean1[21]};
            lynx_ro_t data_ro[16]; lynx_rw_t rw[22];
            for (uint32_t i = 0u; i < 16u; ++i) {
                clean1[i] = static_cast<uint8_t>(0x31u + 7u * i);
                d_ptrs[i] = &clean1[i];
                data_ro[i] = {&clean1[i], 1u};
            }
            for (uint32_t i = 0u; i < 22u; ++i) rw[i] = {&work1[i], 1u};
            AlignedBuf wse(lrc_workspace_bytes(&p308, LRC_OP_ENCODE, 1u));
            AlignedBuf wsl(lrc_workspace_bytes(&p308, LRC_OP_LOCATE_EC, 1u));
            CHECK_TRUE(lrc_encode(&p308, kt_act, d_ptrs, l_ptrs, g_ptrs, 1u, wse.ptr, wse.bytes) == LYNX_SUCCESS, "A-P2-2 1B enc");
            lynx_hash_t dig{};
            CHECK_TRUE(compute_stripe_digest(wh, 11ULL, 4ULL, data_ro, 16u, 1u, &dig) == LYNX_SUCCESS, "A-P2-2 1B dig");
            lynx_integrity_t auth = init_abi<lynx_integrity_t>();
            auth.scheme = LYNX_STRIPE_SHA256; auth.stripe_id = 11ULL; auth.generation = 4ULL; auth.expected_digest = dig;

            std::memcpy(work1, clean1, 22u);
            work1[1] ^= 0x05u; work1[20] ^= 0x09u; work1[21] ^= 0x13u; /* {1, 20, 21} after earlier w=3 candidates! */
            lynx_error_report_t rep = init_abi<lynx_error_report_t>();
            CHECK_TRUE(lrc_p308_auth_locate_e3(&p308, kt_act, &auth, rw, 1u, &rep, true, wsl.ptr, wsl.bytes) == LYNX_SUCCESS,
                       "A-P2-2 1B multi-candidate stack_strips heal");
            CHECK_TRUE(std::memcmp(work1, clean1, 22u) == 0, "A-P2-2 1B healed exact");
        }
    }

    /* 3. B-P1-2: Cyc230 1,024 B shard ({0,17}, dd_mode==3) with 0xA5-poisoned workspace across SCALAR and all live ISAs! */
    {
        lynx_config_t cfg = init_abi<lynx_config_t>();
        cfg.family  = LYNX_CODE_WIDE;
        cfg.profile = LYNX_PROFILE_TRANSPOSE_FLAT_T16;
        cfg.layout  = LYNX_LAYOUT_LINEAR;
        cfg.k       = 64u;
        cfg.r       = 16u;
        constexpr std::size_t S = 1024u;

        lynx::cyclic::CyclicEnginePlan eng_sc{};
        CHECK_TRUE(lynx::cyclic::cyclic_engine_init(&eng_sc, &cfg, LYNX_ISA_SCALAR) == LYNX_SUCCESS, "B-P1-2 sc init");
        std::vector<AlignedBuf> sh(80u);
        const uint8_t* d_ptrs[64]; uint8_t* p_ptrs[16];
        for (uint32_t i = 0u; i < 80u; ++i) {
            CHECK_TRUE(sh[i].alloc(S), "B-P1-2 alloc");
            fill_prng(sh[i].ptr, S, 0xB1200ULL + i);
            if (i < 64u) d_ptrs[i] = sh[i].ptr;
            else p_ptrs[i - 64u] = sh[i].ptr;
        }
        std::size_t wse_b = 0u, wsd_b = 0u;
        CHECK_TRUE(lynx::cyclic::cyclic_engine_workspace_bytes(eng_sc, lynx::cyclic::CYCLIC_OP_ENCODE, S, &wse_b) == LYNX_SUCCESS, "B-P1-2 wse");
        CHECK_TRUE(lynx::cyclic::cyclic_engine_workspace_bytes(eng_sc, lynx::cyclic::CYCLIC_OP_DECODE_ERASURES, S, &wsd_b) == LYNX_SUCCESS, "B-P1-2 wsd");
        AlignedBuf wse(wse_b), wsd(wsd_b);
        CHECK_TRUE(lynx::cyclic::cyclic_engine_encode(eng_sc, d_ptrs, p_ptrs, S, wse.ptr, wse.bytes) == LYNX_SUCCESS, "B-P1-2 enc");

        const uint32_t er[2] = {0u, 17u};
        for (LynxCpuIsa isa : isas) {
            lynx::cyclic::CyclicEnginePlan eng{};
            if (lynx::cyclic::cyclic_engine_init(&eng, &cfg, isa) != LYNX_SUCCESS) continue;
            std::memset(wsd.ptr, 0xA5u, wsd.bytes); /* Poison full workspace including [n_st, soa_stride) padding! */
            AlignedBuf r0(S), r1(S);
            std::memset(r0.ptr, 0xEEu, S); std::memset(r1.ptr, 0xEEu, S);
            uint8_t* io[80];
            for (uint32_t i = 0u; i < 80u; ++i) io[i] = sh[i].ptr;
            io[0] = r0.ptr; io[17] = r1.ptr;
            uint32_t err_cnt = 0u;
            CHECK_TRUE(lynx::cyclic::cyclic_engine_decode(eng, io, er, 2u, S, LYNX_EC_BOUNDED_DISTANCE, false, nullptr, wsd.ptr, wsd.bytes, nullptr, &err_cnt) == LYNX_SUCCESS,
                       "B-P1-2 Cyc230 1024B {0,17} decode");
            CHECK_TRUE(std::memcmp(r0.ptr, sh[0].ptr, S) == 0 && std::memcmp(r1.ptr, sh[17].ptr, S) == 0,
                       "B-P1-2 Cyc230 1024B {0,17} exact");
        }
    }

    /* 4. B-P1-5 + B-P2-1 + B-P2-2: gf8_lrc_fused_encode wide groups (>16 cols) & empty/bounds contracts across all ISAs! */
    {
        constexpr std::size_t kBytes = 4163u;
        constexpr std::size_t kTotalK = 37u; /* group_sizes = {20, 17} > 16! */
        const uint32_t gsz_wide[2] = {20u, 17u};
        uint8_t mat[4 * kTotalK];
        fill_prng(mat, sizeof(mat), 0xB1500ULL);
        std::vector<AlignedBuf> din(kTotalK);
        const uint8_t* d_ptrs[kTotalK];
        for (std::size_t c = 0u; c < kTotalK; ++c) {
            CHECK_TRUE(din[c].alloc(kBytes), "B-P1-5 alloc");
            fill_prng(din[c].ptr, kBytes, 0xB1510ULL + c);
            d_ptrs[c] = din[c].ptr;
        }
        const auto* kt_sc = lynx_internal::kernel_table_for_isa(LYNX_ISA_SCALAR);
        AlignedBuf l_ref[2], g_ref[4];
        uint8_t* lr_ptrs[2]; uint8_t* gr_ptrs[4];
        for (uint32_t g = 0u; g < 2u; ++g) { l_ref[g].alloc(kBytes); lr_ptrs[g] = l_ref[g].ptr; }
        for (uint32_t r = 0u; r < 4u; ++r) { g_ref[r].alloc(kBytes); gr_ptrs[r] = g_ref[r].ptr; }
        kt_sc->gf8_lrc_fused_encode(mat, 4u, 2u, gsz_wide, d_ptrs, lr_ptrs, gr_ptrs, kBytes, false);

        for (LynxCpuIsa isa : isas) {
            if (!lynx_internal::isa_is_supported(isa)) continue;
            const auto* kti = lynx_internal::kernel_table_for_isa(isa);
            AlignedBuf lg[3], gg[5];
            uint8_t* lg_ptrs[3]; uint8_t* gg_ptrs[5];
            for (uint32_t g = 0u; g < 3u; ++g) { lg[g].alloc(kBytes); lg_ptrs[g] = lg[g].ptr; }
            for (uint32_t r = 0u; r < 5u; ++r) { gg[r].alloc(kBytes); gg_ptrs[r] = gg[r].ptr; }

            /* Wide {20, 17} fresh + accumulate */
            std::memset(lg[0].ptr, 0xAAu, kBytes); std::memset(lg[1].ptr, 0xBBu, kBytes);
            for (uint32_t r = 0u; r < 4u; ++r) std::memset(gg[r].ptr, 0xCCu, kBytes);
            kti->gf8_lrc_fused_encode(mat, 4u, 2u, gsz_wide, d_ptrs, lg_ptrs, gg_ptrs, kBytes, false);
            for (uint32_t g = 0u; g < 2u; ++g) CHECK_TRUE(std::memcmp(lg[g].ptr, l_ref[g].ptr, kBytes) == 0, "B-P1-5 wide loc");
            for (uint32_t r = 0u; r < 4u; ++r) CHECK_TRUE(std::memcmp(gg[r].ptr, g_ref[r].ptr, kBytes) == 0, "B-P1-5 wide glob");

            /* Accumulate globals == XOR with self -> 0! */
            kti->gf8_lrc_fused_encode(mat, 4u, 2u, gsz_wide, d_ptrs, lg_ptrs, gg_ptrs, kBytes, true);
            for (uint32_t r = 0u; r < 4u; ++r) {
                for (std::size_t b = 0u; b < kBytes; ++b) {
                    if (gg[r].ptr[b] != 0u) { CHECK_TRUE(false, "B-P1-5 wide acc != 0"); return false; }
                }
            }

            /* B-P2-2: rows == 0 with mixed empty & wide group {5, 0, 19} (nullptr global_out & matrix!) */
            const uint32_t gsz_r0[3] = {5u, 0u, 19u};
            AlignedBuf l_r0_sc[3];
            uint8_t* l_r0_sc_p[3];
            for (uint32_t g = 0u; g < 3u; ++g) {
                l_r0_sc[g].alloc(257u); l_r0_sc_p[g] = l_r0_sc[g].ptr;
                std::memset(l_r0_sc[g].ptr, 0x77u, 257u);
                std::memset(lg[g].ptr, 0x99u, 257u);
            }
            kt_sc->gf8_lrc_fused_encode(nullptr, 0u, 3u, gsz_r0, d_ptrs, l_r0_sc_p, nullptr, 257u, false);
            kti->gf8_lrc_fused_encode(nullptr, 0u, 3u, gsz_r0, d_ptrs, lg_ptrs, nullptr, 257u, false);
            for (uint32_t g = 0u; g < 3u; ++g) {
                CHECK_TRUE(std::memcmp(lg[g].ptr, l_r0_sc[g].ptr, 257u) == 0, "B-P2-2 rows==0 local parity");
            }

            /* B-P2-2: total_k == 0 ({0, 0}) zeroes local_out & non-accumulated global_out */
            const uint32_t gsz_z[2] = {0u, 0u};
            std::memset(lg[0].ptr, 0xEEu, 129u); std::memset(lg[1].ptr, 0xEEu, 129u);
            for (uint32_t r = 0u; r < 3u; ++r) std::memset(gg[r].ptr, 0xEEu, 129u);
            kti->gf8_lrc_fused_encode(mat, 3u, 2u, gsz_z, nullptr, lg_ptrs, gg_ptrs, 129u, false);
            for (std::size_t b = 0u; b < 129u; ++b) {
                if (lg[0].ptr[b] != 0u || lg[1].ptr[b] != 0u ||
                    gg[0].ptr[b] != 0u || gg[1].ptr[b] != 0u || gg[2].ptr[b] != 0u) {
                    CHECK_TRUE(false, "B-P2-2 total_k==0 failed to zero outputs");
                    return false;
                }
            }

            /* B-P2-1: rows == 5 (> 4) safely ignored with 0 mutation */
            std::memset(lg[0].ptr, 0xCDu, 64u);
            for (uint32_t r = 0u; r < 5u; ++r) std::memset(gg[r].ptr, 0xCDu, 64u);
            kti->gf8_lrc_fused_encode(mat, 5u, 1u, gsz_wide, d_ptrs, lg_ptrs, gg_ptrs, 64u, false);
            for (std::size_t b = 0u; b < 64u; ++b) {
                if (lg[0].ptr[b] != 0xCDu || gg[0].ptr[b] != 0xCDu || gg[4].ptr[b] != 0xCDu) {
                    CHECK_TRUE(false, "B-P2-1 rows==5 mutated output!");
                    return false;
                }
            }
        }
        ++g_assertions;
    }

    /* 5. B-P1-6 + B-P2-7: Direct Cyclic & Clay MT serial-fallback *exec overlap preflight! */
    {
        lynx_config_t ccfg = init_abi<lynx_config_t>();
        ccfg.family  = LYNX_CODE_WIDE;
        ccfg.profile = LYNX_PROFILE_TRANSPOSE_FLAT_T16;
        ccfg.layout  = LYNX_LAYOUT_LINEAR;
        ccfg.k       = 64u;
        ccfg.r       = 16u;
        lynx::cyclic::CyclicEnginePlan ceng{};
        CHECK_TRUE(lynx::cyclic::cyclic_engine_init(&ceng, &ccfg, LYNX_ISA_AUTO) == LYNX_SUCCESS, "B-P1-6 cyc init");
        constexpr std::size_t S = 1024u;
        std::vector<AlignedBuf> sh(80u);
        uint8_t* io[80];
        const uint8_t* ro[80];
        for (uint32_t i = 0u; i < 80u; ++i) {
            sh[i].alloc(S); std::memset(sh[i].ptr, 0, S);
            io[i] = sh[i].ptr; ro[i] = sh[i].ptr;
        }
        std::size_t wsd_b = 0u, wsv_b = 0u;
        CHECK_TRUE(lynx::cyclic::cyclic_engine_workspace_bytes(ceng, lynx::cyclic::CYCLIC_OP_DECODE_ERASURES, S, &wsd_b) == LYNX_SUCCESS, "B-P1-6 wsd");
        CHECK_TRUE(lynx::cyclic::cyclic_engine_workspace_bytes(ceng, lynx::cyclic::CYCLIC_OP_VERIFY, S, &wsv_b) == LYNX_SUCCESS, "B-P1-6 wsv");
        AlignedBuf wsd(wsd_b), wsv(wsv_b);

        lynx_exec_t ex1 = init_abi<lynx_exec_t>();
        ex1.workspace = {wsd.ptr, wsd.bytes}; ex1.workers = 1u; /* Serial fallback! */
        const uint32_t er1[1] = {0u};
        CHECK_TRUE(lynx::cyclic::cyclic_engine_decode_mt(ceng, io, er1, 1u, S, LYNX_EC_BOUNDED_DISTANCE, false, nullptr, &ex1, wsd.ptr, wsd.bytes, nullptr, &ex1.workers) == LYNX_OVERLAP,
                   "B-P1-6 decode_mt workers=1 rejects out_err_count == &exec.workers");
        CHECK_TRUE(ex1.workers == 1u, "B-P1-6 exec.workers unmutated!");

        AlignedBuf wsv_big(wsv_b + 256u);
        auto* ex_in_wsv = reinterpret_cast<lynx_exec_t*>(wsv_big.ptr);
        *ex_in_wsv = init_abi<lynx_exec_t>();
        ex_in_wsv->workspace = {wsv_big.ptr, wsv_big.bytes};
        ex_in_wsv->workers   = 1u; /* Serial fallback with *exec overlapping writable workspace! */
        CHECK_TRUE(lynx::cyclic::cyclic_engine_verify_stripe_mt(ceng, ro, S, nullptr, ex_in_wsv, wsv_big.ptr, wsv_big.bytes) == LYNX_OVERLAP,
                   "B-P1-6 verify_stripe_mt workers=1 rejects workspace overlapping *exec");

        /* B-P2-7: clay_engine_verify_stripe_mt short-subpacket serial fallback rejects *exec overlapping workspace! */
        lynx_config_t clcfg = init_abi<lynx_config_t>();
        clcfg.family = LYNX_CODE_CLAY; clcfg.profile = LYNX_CLAY_SHARED16; clcfg.layout = LYNX_SHARED_ROTATE;
        clcfg.k = 10u; clcfg.r = 4u;
        lynx_clay::ClayEnginePlan cleng{};
        CHECK_TRUE(lynx_clay::clay_engine_init(&clcfg, LYNX_ISA_AUTO, &cleng) == LYNX_SUCCESS, "B-P2-7 clay init");
        AlignedBuf clws(lynx_clay::clay_engine_workspace_bytes_mt(&cleng, lynx_clay::CLAY_ENGINE_OP_VERIFY, 64u, 0u, 2u) + 256u);
        std::vector<AlignedBuf> clsh(14u);
        const uint8_t* cl_ro[14];
        for (uint32_t i = 0u; i < 14u; ++i) { clsh[i].alloc(1024u); std::memset(clsh[i].ptr, 0, 1024u); cl_ro[i] = clsh[i].ptr; }
        auto* clex_in_ws = reinterpret_cast<lynx_exec_t*>(clws.ptr);
        *clex_in_ws = pool8.make_exec(clws.ptr, clws.bytes);
        clex_in_ws->workers = 2u; /* subpacket_bytes=64 < 4096 -> serial fallback! */
        CHECK_TRUE(lynx_clay::clay_engine_verify_stripe_mt(&cleng, cl_ro, 64u, nullptr, clex_in_ws, clws.ptr, clws.bytes) == LYNX_OVERLAP,
                   "B-P2-7 clay verify_stripe_mt serial fallback rejects workspace overlapping *exec");
    }

    /* 6. B-P1-7 & B-P1-8: Corrupted-survivor exact canonical reference parity on Clay101 {0,4} & Clay100 {0,1} (1T & 2D 8T MT)! */
    {
        /* (a) B-P1-7 & A-P2-04: Clay101 10+4 erased {0,4} at kSub101=512 (>= 128 B MT threshold!), survivor node 1 plane 15 lane 0 = 0x01! */
        constexpr std::size_t kSub101 = 512u;
        constexpr std::size_t kS101   = 16u * kSub101;
        lynx_config_t cfg101 = init_abi<lynx_config_t>();
        cfg101.family = LYNX_CODE_CLAY; cfg101.profile = LYNX_CLAY_SHARED16; cfg101.layout = LYNX_SHARED_ROTATE;
        cfg101.k = 10u; cfg101.r = 4u; cfg101.shard_bytes = kS101;
        lynx_clay::ClayPlan ref101{};
        CHECK_TRUE(lynx_clay::clay_plan_init(&cfg101, &ref101) == LYNX_SUCCESS, "B-P1-7 ref101 init");
        std::vector<AlignedBuf> s101(14u);
        for (uint32_t i = 0u; i < 14u; ++i) { s101[i].alloc(kS101); std::memset(s101[i].ptr, 0, kS101); }
        s101[1].ptr[15u * kSub101 + 0u] = 0x01u; /* Corrupt surviving node 1 plane 15 lane 0! */
        const uint32_t er101[2] = {0u, 4u};
        const uint8_t* in101[14];
        for (uint32_t i = 0u; i < 14u; ++i) in101[i] = (i == 0u || i == 4u) ? nullptr : s101[i].ptr;
        AlignedBuf ro0(kS101), ro1(kS101);
        uint8_t* r_outs101[2] = {ro0.ptr, ro1.ptr};
        AlignedBuf rws101(lynx_clay::clay_workspace_bytes(&ref101, lynx_clay::CLAY_OP_DECODE_MULTI));
        CHECK_TRUE(lynx_clay::clay_decode_erased(&ref101, er101, 2u, in101, r_outs101, kSub101, rws101.ptr, rws101.bytes) == LYNX_SUCCESS,
                   "B-P1-7 ref101 decode");

        for (LynxCpuIsa isa : isas) {
            lynx_clay::ClayEnginePlan eng{};
            if (lynx_clay::clay_engine_init(&cfg101, isa, &eng) != LYNX_SUCCESS) continue;
            AlignedBuf eo0(kS101), eo1(kS101);
            uint8_t* e_outs[2] = {eo0.ptr, eo1.ptr};
            AlignedBuf ws1(lynx_clay::clay_engine_workspace_bytes(&eng, lynx_clay::CLAY_ENGINE_OP_DECODE, 2u));
            AlignedBuf wsm(lynx_clay::clay_engine_workspace_bytes_mt(&eng, lynx_clay::CLAY_ENGINE_OP_DECODE, kSub101, 2u, 8u));
            std::memset(eo0.ptr, 0xEEu, kS101); std::memset(eo1.ptr, 0xEEu, kS101);
            CHECK_TRUE(lynx_clay::clay_engine_decode(&eng, er101, 2u, in101, e_outs, kSub101, ws1.ptr, ws1.bytes) == LYNX_SUCCESS,
                       "B-P1-7 eng101 1T decode");
            CHECK_TRUE(std::memcmp(eo0.ptr, ro0.ptr, kS101) == 0 && std::memcmp(eo1.ptr, ro1.ptr, kS101) == 0,
                       "B-P1-7 eng101 1T == dense reference on corrupted survivor");
            std::memset(eo0.ptr, 0xEEu, kS101); std::memset(eo1.ptr, 0xEEu, kS101);
            struct CountExecCtx { FixedThreadPool* pool; std::atomic<uint32_t> calls{0u}; } cctx{&pool8};
            lynx_exec_t ex8 = pool8.make_exec(wsm.ptr, wsm.bytes);
            ex8.ctx = &cctx;
            ex8.parallel_for = [](void* raw, uint32_t w, size_t items, LynxTaskFn fn, void* tctx) LYNX_CALL noexcept {
                auto* cc = static_cast<CountExecCtx*>(raw);
                cc->calls.fetch_add(1u, std::memory_order_relaxed);
                lynx_exec_t inner = cc->pool->make_exec(nullptr, 0u);
                inner.parallel_for(inner.ctx, w, items, fn, tctx);
            };
            CHECK_TRUE(lynx_clay::clay_engine_decode_mt(&eng, er101, 2u, in101, e_outs, kSub101, &ex8, wsm.ptr, wsm.bytes) == LYNX_SUCCESS,
                       "B-P1-7 eng101 8T decode");
            CHECK_TRUE(cctx.calls.load(std::memory_order_relaxed) > 0u,
                       "A-P2-04 eng101 8T decode genuinely entered parallel_for");
            CHECK_TRUE(std::memcmp(eo0.ptr, ro0.ptr, kS101) == 0 && std::memcmp(eo1.ptr, ro1.ptr, kS101) == 0,
                       "B-P1-7 eng101 8T == dense reference on corrupted survivor");
        }

        /* (b) B-P1-8: Clay100 10+4 erased {0,1}, parity node 13 plane 255 lane 0 = 0x01 -> dense reference == all 0x00! */
        constexpr std::size_t kSub100 = 64u;
        constexpr std::size_t kS100   = 256u * kSub100; /* 16 KiB -> exercises 2D sub_splits on 8T too! */
        lynx_config_t cfg100 = init_abi<lynx_config_t>();
        cfg100.family = LYNX_CODE_CLAY; cfg100.profile = LYNX_PROFILE_CLAY_STANDARD; cfg100.layout = LYNX_LAYOUT_LINEAR;
        cfg100.k = 10u; cfg100.r = 4u; cfg100.shard_bytes = kS100;
        lynx_clay::ClayPlan ref100{};
        CHECK_TRUE(lynx_clay::clay_plan_init(&cfg100, &ref100) == LYNX_SUCCESS, "B-P1-8 ref100 init");
        std::vector<AlignedBuf> s100(14u);
        for (uint32_t i = 0u; i < 14u; ++i) { s100[i].alloc(kS100); std::memset(s100[i].ptr, 0, kS100); }
        s100[13].ptr[255u * kSub100 + 0u] = 0x01u; /* Corrupt non-canonical parity row 3 (node 13) plane 255! */
        const uint32_t er100[2] = {0u, 1u};
        const uint8_t* in100[14];
        for (uint32_t i = 0u; i < 14u; ++i) in100[i] = (i == 0u || i == 1u) ? nullptr : s100[i].ptr;
        AlignedBuf rc0(kS100), rc1(kS100);
        uint8_t* r_outs100[2] = {rc0.ptr, rc1.ptr};
        AlignedBuf rws100(lynx_clay::clay_workspace_bytes(&ref100, lynx_clay::CLAY_OP_DECODE_MULTI));
        CHECK_TRUE(lynx_clay::clay_decode_erased(&ref100, er100, 2u, in100, r_outs100, kSub100, rws100.ptr, rws100.bytes) == LYNX_SUCCESS,
                   "B-P1-8 ref100 decode");

        for (LynxCpuIsa isa : isas) {
            lynx_clay::ClayEnginePlan eng{};
            if (lynx_clay::clay_engine_init(&cfg100, isa, &eng) != LYNX_SUCCESS) continue;
            AlignedBuf eo0(kS100), eo1(kS100);
            uint8_t* e_outs[2] = {eo0.ptr, eo1.ptr};
            AlignedBuf ws1(lynx_clay::clay_engine_workspace_bytes(&eng, lynx_clay::CLAY_ENGINE_OP_DECODE, 2u));
            AlignedBuf wsm(lynx_clay::clay_engine_workspace_bytes_mt(&eng, lynx_clay::CLAY_ENGINE_OP_DECODE, kSub100, 2u, 8u));
            std::memset(eo0.ptr, 0xEEu, kS100); std::memset(eo1.ptr, 0xEEu, kS100);
            CHECK_TRUE(lynx_clay::clay_engine_decode(&eng, er100, 2u, in100, e_outs, kSub100, ws1.ptr, ws1.bytes) == LYNX_SUCCESS,
                       "B-P1-8 eng100 1T decode");
            CHECK_TRUE(std::memcmp(eo0.ptr, rc0.ptr, kS100) == 0 && std::memcmp(eo1.ptr, rc1.ptr, kS100) == 0,
                       "B-P1-8 eng100 1T == dense reference on corrupted parity");
            std::memset(eo0.ptr, 0xEEu, kS100); std::memset(eo1.ptr, 0xEEu, kS100);
            lynx_exec_t ex8 = pool8.make_exec(wsm.ptr, wsm.bytes);
            CHECK_TRUE(lynx_clay::clay_engine_decode_mt(&eng, er100, 2u, in100, e_outs, kSub100, &ex8, wsm.ptr, wsm.bytes) == LYNX_SUCCESS,
                       "B-P1-8 eng100 8T 2D decode");
            CHECK_TRUE(std::memcmp(eo0.ptr, rc0.ptr, kS100) == 0 && std::memcmp(eo1.ptr, rc1.ptr, kS100) == 0,
                       "B-P1-8 eng100 8T 2D == dense reference on corrupted parity");

            /* Also verify shortened group {8, 9} round-trip on valid stripe! */
            std::vector<AlignedBuf> v100(14u);
            const uint8_t* vd[10]; uint8_t* vp[4];
            for (uint32_t i = 0u; i < 14u; ++i) {
                v100[i].alloc(kS100); fill_prng(v100[i].ptr, kS100, 0xB1800ULL + i);
                if (i < 10u) vd[i] = v100[i].ptr; else vp[i - 10u] = v100[i].ptr;
            }
            AlignedBuf wse(lynx_clay::clay_engine_workspace_bytes(&eng, lynx_clay::CLAY_ENGINE_OP_ENCODE, 0u));
            CHECK_TRUE(lynx_clay::clay_engine_encode(&eng, vd, vp, kSub100, wse.ptr, wse.bytes) == LYNX_SUCCESS, "B-P1-8 enc");
            const uint32_t er89[2] = {8u, 9u};
            const uint8_t* vin[14];
            for (uint32_t i = 0u; i < 14u; ++i) vin[i] = (i == 8u || i == 9u) ? nullptr : v100[i].ptr;
            CHECK_TRUE(lynx_clay::clay_engine_decode(&eng, er89, 2u, vin, e_outs, kSub100, ws1.ptr, ws1.bytes) == LYNX_SUCCESS, "B-P1-8 {8,9} 1T");
            CHECK_TRUE(std::memcmp(eo0.ptr, v100[8].ptr, kS100) == 0 && std::memcmp(eo1.ptr, v100[9].ptr, kS100) == 0, "B-P1-8 {8,9} 1T exact");
            std::memset(eo0.ptr, 0xEEu, kS100); std::memset(eo1.ptr, 0xEEu, kS100);
            CHECK_TRUE(lynx_clay::clay_engine_decode_mt(&eng, er89, 2u, vin, e_outs, kSub100, &ex8, wsm.ptr, wsm.bytes) == LYNX_SUCCESS, "B-P1-8 {8,9} 8T");
            CHECK_TRUE(std::memcmp(eo0.ptr, v100[8].ptr, kS100) == 0 && std::memcmp(eo1.ptr, v100[9].ptr, kS100) == 0, "B-P1-8 {8,9} 8T exact");
        }
    }

    /* 7. P1-LX-STK-01..05 (B-P1-3 & B-P1-4): Execute Clay/Cyclic/LRC inside real 128 KiB OS pthread stacks! */
#if defined(__linux__) && !LYNX_HAS_ACTIVE_SANITIZER
    g_128k_pthread_spawn_failures.store(0u, std::memory_order_relaxed);
    g_128k_pthread_spawn_total.store(0u, std::memory_order_relaxed);
    CHECK_TRUE(run_on_128k_pthread(&stack128k_all_families_body, nullptr),
               "P1-LX-STK-01..05 all families pass inside 128 KiB pthread caller + 128 KiB pthread workers!");
    CHECK_TRUE(g_128k_pthread_spawn_failures.load(std::memory_order_relaxed) == 0u &&
                   g_128k_pthread_spawn_total.load(std::memory_order_relaxed) > 0u,
               "DB-P2-03 zero 128 KiB pthread spawn/join/attr failures across all families!");
#endif

    return true;
}

// ============================================================================
// Track-4 Cyc230 (230_flat_t16) Upgrades & LX-T4-PROOF Singular-Q_GG Suite
// ============================================================================

uint8_t t4_gf8_mul_11d(uint8_t a, uint8_t b) noexcept {
    uint8_t p = 0u;
    while (b != 0u) {
        if ((b & 1u) != 0u) p = static_cast<uint8_t>(p ^ a);
        const bool hi = (a & 0x80u) != 0u;
        a = static_cast<uint8_t>(a << 1u);
        if (hi) a = static_cast<uint8_t>(a ^ 0x1Du);
        b = static_cast<uint8_t>(b >> 1u);
    }
    return p;
}

uint8_t t4_gf8_inv_11d(uint8_t a) noexcept {
    if (a == 0u) return 0u;
    uint8_t r = 1u, base = a, e = 254u;
    while (e != 0u) {
        if ((e & 1u) != 0u) r = t4_gf8_mul_11d(r, base);
        base = t4_gf8_mul_11d(base, base);
        e = static_cast<uint8_t>(e >> 1u);
    }
    return r;
}

uint32_t t4_collision_qgg_rank_11d(const uint32_t loss[16], uint32_t* out_m) noexcept {
    uint32_t pts[16];
    uint32_t grps[16];
    uint32_t m = 0u;
    uint16_t seen = 0u;
    for (uint32_t i = 0u; i < 16u; ++i) {
        pts[i] = (loss[i] + 16u) % 80u;
        const uint32_t g = loss[i] % 16u;
        if ((seen & (1u << g)) == 0u) {
            seen = static_cast<uint16_t>(seen | (1u << g));
            grps[m++] = g;
        }
    }
    for (uint32_t i = 1u; i < m; ++i) {
        const uint32_t v = grps[i];
        uint32_t j = i;
        while (j > 0u && grps[j - 1u] > v) { grps[j] = grps[j - 1u]; --j; }
        grps[j] = v;
    }
    *out_m = m;
    uint8_t den[16];
    for (uint32_t j = 0u; j < 16u; ++j) {
        uint8_t pr = 1u;
        for (uint32_t k = 0u; k < 16u; ++k) {
            if (k != j) pr = t4_gf8_mul_11d(pr, static_cast<uint8_t>(pts[j] ^ pts[k]));
        }
        den[j] = t4_gf8_inv_11d(pr);
    }
    uint8_t c_mat[16][16] = {};
    for (uint32_t i = 0u; i < m; ++i) {
        const uint8_t x = static_cast<uint8_t>(grps[i]);
        uint8_t t = 1u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            t = t4_gf8_mul_11d(t, static_cast<uint8_t>(x ^ pts[j]));
        }
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t y = static_cast<uint8_t>(pts[j]);
            uint8_t b = 0u;
            if (t != 0u) {
                b = t4_gf8_mul_11d(t, t4_gf8_mul_11d(t4_gf8_inv_11d(static_cast<uint8_t>(x ^ y)), den[j]));
            } else {
                b = (x == y) ? 1u : 0u;
            }
            uint32_t r_idx = 0u;
            while (r_idx < m && grps[r_idx] != (pts[j] % 16u)) ++r_idx;
            c_mat[r_idx][i] = static_cast<uint8_t>(c_mat[r_idx][i] ^ b);
        }
    }
    uint32_t rk = 0u;
    for (uint32_t col = 0u; col < m; ++col) {
        uint32_t piv = rk;
        while (piv < m && c_mat[piv][col] == 0u) ++piv;
        if (piv == m) continue;
        if (piv != rk) {
            for (uint32_t j = 0u; j < m; ++j) {
                const uint8_t tmp = c_mat[rk][j]; c_mat[rk][j] = c_mat[piv][j]; c_mat[piv][j] = tmp;
            }
        }
        const uint8_t iv = t4_gf8_inv_11d(c_mat[rk][col]);
        for (uint32_t j = col; j < m; ++j) c_mat[rk][j] = t4_gf8_mul_11d(c_mat[rk][j], iv);
        for (uint32_t r = 0u; r < m; ++r) {
            if (r != rk && c_mat[r][col] != 0u) {
                const uint8_t f = c_mat[r][col];
                for (uint32_t j = col; j < m; ++j) {
                    c_mat[r][j] = static_cast<uint8_t>(c_mat[r][j] ^ t4_gf8_mul_11d(f, c_mat[rk][j]));
                }
            }
        }
        ++rk;
    }
    return rk;
}

bool test_track4_cyc230_upgrades(FixedThreadPool& pool4, FixedThreadPool& pool8) {
    using namespace lynx::cyclic;
    using namespace lynx::cyclic::detail;

    lynx_config_t cfg = init_abi<lynx_config_t>();
    cfg.family      = LYNX_CODE_WIDE;
    cfg.profile     = LYNX_PROFILE_TRANSPOSE_FLAT_T16;
    cfg.layout      = LYNX_LAYOUT_LINEAR;
    cfg.k           = 64u;
    cfg.r           = 16u;
    cfg.shard_bytes = 0ULL;

    CyclicEnginePlan eng{};
    CHECK_TRUE(cyclic_engine_init(&eng, &cfg, LYNX_ISA_AUTO) == LYNX_SUCCESS, "T4 init unbound Cyc230");
    const FlatT16Plan& t16 = eng.impl.t16;
    const lynx_internal::KernelTable& kt = *eng.kt;

    AlignedBuf setup_tmp(3u * 65536u);
    AlignedBuf m_norm(65536u), m_ref(65536u);

    /* ---------------------------------------------------------------------- */
    /* T4-1 (E1): build_norm_recurrence_inv_11d == build_gamma_recurrence_inv_ref_11d */
    /* ---------------------------------------------------------------------- */
    {
        /* Explicit companion matrices forcing f(1) == 0 ((x+1)|f(x)) and f(1) != 0, plus reducible blocks */
        for (uint32_t dim = 2u; dim <= 16u; ++dim) {
            const std::size_t sys_bytes = static_cast<std::size_t>(dim * dim) * (dim * dim);
            /* Case A: Companion of x^dim + x + 0 -> f(1) == 0 (for dim >= 2, since 1 ^ 1 == 0)! */
            uint8_t B_f1_zero[256] = {};
            for (uint32_t i = 0u; i + 1u < dim; ++i) B_f1_zero[(i + 1u) * dim + i] = 1u;
            B_f1_zero[1u * dim + (dim - 1u)] = 1u;
            CHECK_TRUE(build_norm_recurrence_inv_11d(kt, dim, B_f1_zero, m_norm.ptr, setup_tmp.ptr, setup_tmp.bytes),
                       "T4-1 E1 companion f(1)==0 succeeds");
            CHECK_TRUE(build_gamma_recurrence_inv_ref_11d(t16, kt, dim, B_f1_zero, m_ref.ptr, setup_tmp.ptr, setup_tmp.bytes),
                       "T4-1 ref companion f(1)==0 succeeds");
            CHECK_TRUE(std::memcmp(m_norm.ptr, m_ref.ptr, sys_bytes) == 0,
                       "T4-1 E1 == ref byte-exact on f(1)==0");

            /* Case B: Companion of x^dim + x + 0x03 -> f(1) == 0x03 != 0 */
            uint8_t B_f1_nz[256] = {};
            for (uint32_t i = 0u; i + 1u < dim; ++i) B_f1_nz[(i + 1u) * dim + i] = 1u;
            B_f1_nz[0u * dim + (dim - 1u)] = 0x03u;
            B_f1_nz[1u * dim + (dim - 1u)] = 1u;
            CHECK_TRUE(build_norm_recurrence_inv_11d(kt, dim, B_f1_nz, m_norm.ptr, setup_tmp.ptr, setup_tmp.bytes),
                       "T4-1 E1 companion f(1)!=0 succeeds");
            CHECK_TRUE(build_gamma_recurrence_inv_ref_11d(t16, kt, dim, B_f1_nz, m_ref.ptr, setup_tmp.ptr, setup_tmp.bytes),
                       "T4-1 ref companion f(1)!=0 succeeds");
            CHECK_TRUE(std::memcmp(m_norm.ptr, m_ref.ptr, sys_bytes) == 0,
                       "T4-1 E1 == ref byte-exact on f(1)!=0");
        }

        /* All 49 length-16 data bursts [b..b+15] (0 <= b <= 48) + 7001 + 7002 + 10007 + 128 seeded e=16 masks */
        auto verify_mask_e1 = [&](const uint32_t* er, uint32_t ec) -> bool {
            auto dp = std::make_unique<T16ErasureDecodePlan>();
            CHECK_TRUE(build_t16_erasure_decode_plan(t16, kt, er, ec, dp.get(), setup_tmp.ptr, setup_tmp.bytes, true),
                       "T4-1 build_t16_erasure_decode_plan");
            if (dp->dd_mode == 3u && dp->m1 >= 2u) {
                const std::size_t sys_b = static_cast<std::size_t>(dp->m1 * dp->m1) * (dp->m1 * dp->m1);
                CHECK_TRUE(build_norm_recurrence_inv_11d(kt, dp->m1, dp->B_DD, m_norm.ptr, setup_tmp.ptr, setup_tmp.bytes),
                           "T4-1 E1 real B_DD");
                CHECK_TRUE(build_gamma_recurrence_inv_ref_11d(t16, kt, dp->m1, dp->B_DD, m_ref.ptr, setup_tmp.ptr, setup_tmp.bytes),
                           "T4-1 ref real B_DD");
                CHECK_TRUE(std::memcmp(m_norm.ptr, m_ref.ptr, sys_b) == 0 &&
                           std::memcmp(dp->m_inv, m_ref.ptr, sys_b) == 0,
                           "T4-1 dp->m_inv == E1 == ref byte-exact");
            }
            return true;
        };

        for (uint32_t b = 0u; b <= 48u; ++b) {
            uint32_t er[16];
            for (uint32_t j = 0u; j < 16u; ++j) er[j] = b + j;
            if (!verify_mask_e1(er, 16u)) return false;
        }
        const uint32_t m7001[16]  = {1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31};
        const uint32_t m7002[16]  = {0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30};
        const uint32_t m10007[16] = {0,1,2,3, 16,17,18,19, 32,33,34,35, 48,49,50,51};
        if (!verify_mask_e1(m7001, 16u)) return false;
        if (!verify_mask_e1(m7002, 16u)) return false;
        if (!verify_mask_e1(m10007, 16u)) return false;

        uint64_t rng = UINT64_C(0x7411D000BEEF1234);
        for (uint32_t it = 0u; it < 128u; ++it) {
            uint32_t perm[80];
            for (uint32_t i = 0u; i < 80u; ++i) perm[i] = i;
            for (uint32_t i = 0u; i < 16u; ++i) {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                const uint32_t j = i + static_cast<uint32_t>(rng % (80u - i));
                const uint32_t t = perm[i]; perm[i] = perm[j]; perm[j] = t;
            }
            if (!verify_mask_e1(perm, 16u)) return false;
        }
    }

    /* ---------------------------------------------------------------------- */
    /* T4-2 (E2) & T4-3 (E3): Cross PD + Immutable const plan 8T reuse +      */
    /* arbitrary shard/tile sizes (n_st = 1, 3, 15, 16, 17, 47, 65, 256)      */
    /* ---------------------------------------------------------------------- */
    {
        const uint32_t m7001[16]       = {1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31};
        const uint32_t m10007[16]      = {0,1,2,3, 16,17,18,19, 32,33,34,35, 48,49,50,51};
        const uint32_t mix_b50[16]     = {3,4,5,6,7,8,9,10,11,12,13,14,15,16, 65,66};       // m1=14,m2=2 -> pd_mode==3
        const uint32_t mix_12_4[16]    = {4,5,6,7,8,9,10,11,12,13,14,15, 64,65,66,67};      // m1=12,m2=4 -> pd_mode==3 (multi-col)
        const uint32_t mix_15_1[16]    = {0, 65,66,67,68,69,70,71,72,73,74,75,76,77,78,79}; // DB-P2-01: m1=1,m2=15,m3=0 -> dd_mode==1 & pd_mode==1!
        const uint32_t mix_15_1_col[16]= {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15, 64};         // DB-P2-01: m1=15,m2=1,m3=0 -> dd_mode==3 & pd_mode==3 (1-col Cross)!
        const uint32_t mix_14_1_i1[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14, 64};          // m=15 (1 idle), m1=14,m2=1
        const uint32_t* masks[7]       = {m7001, m10007, mix_b50, mix_12_4, mix_15_1, mix_15_1_col, mix_14_1_i1};

        {
            auto dp_chk = std::make_unique<T16ErasureDecodePlan>();
            CHECK_TRUE(build_t16_erasure_decode_plan(t16, kt, mix_15_1, 16u, dp_chk.get(), setup_tmp.ptr, setup_tmp.bytes, true),
                       "DB-P2-01 build mix_1_15 plan");
            CHECK_TRUE(dp_chk->m1 == 1u && dp_chk->m2 == 15u && dp_chk->m3 == 0u &&
                           dp_chk->dd_mode == 1u && dp_chk->pd_mode == 1u,
                       "DB-P2-01 mix_1_15 hits exact m1=1, m2=15, dd_mode=1, pd_mode=1!");
            CHECK_TRUE(build_t16_erasure_decode_plan(t16, kt, mix_15_1_col, 16u, dp_chk.get(), setup_tmp.ptr, setup_tmp.bytes, true),
                       "DB-P2-01 build mix_15_1_col plan");
            CHECK_TRUE(dp_chk->m1 == 15u && dp_chk->m2 == 1u && dp_chk->m3 == 0u &&
                           dp_chk->dd_mode == 3u && dp_chk->pd_mode == 3u,
                       "DB-P2-01 mix_15_1_col hits exact m1=15, m2=1, dd_mode=3, pd_mode=3 (1-col Cross)!");
        }

        /* Check tiny subpackets (n_st = 1, 3, 15, 16, 17, 47, 65) directly via t16_encode_simd + t16_decode_erasures_staged_simd */
        const std::size_t subpkts[] = {16u, 48u, 240u, 256u, 272u, 752u, 1040u};
        AlignedBuf ws_t16_enc(t16_simd_encode_ws_bytes());
        AlignedBuf ws_t16_dec(t16_simd_decode_ws_bytes());

        for (std::size_t sp_b : subpkts) {
            const std::size_t S = sp_b * 16u;
            std::vector<AlignedBuf> ref(80u), out_sh(16u);
            const uint8_t* d_in[64];
            uint8_t* p_out[16];
            for (uint32_t i = 0u; i < 80u; ++i) {
                CHECK_TRUE(ref[i].alloc(S), "T4-3 alloc ref");
                if (i < 64u) {
                    fill_prng(ref[i].ptr, S, 0x743000ULL + sp_b * 97ULL + i);
                    d_in[i] = ref[i].ptr;
                } else {
                    p_out[i - 64u] = ref[i].ptr;
                }
            }
            CHECK_TRUE(t16_encode_simd(t16, kt, d_in, p_out, sp_b, ws_t16_enc.ptr, ws_t16_enc.bytes) == LYNX_SUCCESS,
                       "T4-3 t16_encode_simd arbitrary subpacket");

            for (uint32_t mi = 0u; mi < 7u; ++mi) {
                const uint32_t* er = masks[mi];
                const uint8_t* sh_in[80];
                for (uint32_t i = 0u; i < 80u; ++i) sh_in[i] = ref[i].ptr;
                uint8_t* staged[16];
                for (uint32_t u = 0u; u < 16u; ++u) {
                    sh_in[er[u]] = nullptr;
                    CHECK_TRUE(out_sh[u].alloc(S, 0xCCu), "T4-3 alloc staged");
                    staged[u] = out_sh[u].ptr;
                }
                lynx_bench::alloc_audit_begin();
                const LynxResult rc = t16_decode_erasures_staged_simd(
                    t16, kt, sh_in, er, 16u, sp_b, staged, ws_t16_dec.ptr, ws_t16_dec.bytes, false);
                const auto ac = lynx_bench::alloc_audit_end();
                CHECK_TRUE(rc == LYNX_SUCCESS, "T4-3 arbitrary subpacket decode LYNX_SUCCESS");
                CHECK_TRUE(check_zero_hot_alloc(ac, "T4-3 zero hot alloc"), "T4-3 zero hot alloc");
                for (uint32_t u = 0u; u < 16u; ++u) {
                    CHECK_TRUE(std::memcmp(staged[u], ref[er[u]].ptr, S) == 0,
                               "T4-3 arbitrary subpacket bit-exact");
                }
            }
        }

        /* Concurrent 8T reuse of a single const T16ErasureDecodePlan on pd_mode==3 (mix_12_4) + 64 KiB cyclic_engine_decode_mt */
        {
            auto dp = std::make_unique<T16ErasureDecodePlan>();
            CHECK_TRUE(build_t16_erasure_decode_plan(t16, kt, mix_12_4, 16u, dp.get(), setup_tmp.ptr, setup_tmp.bytes, true),
                       "T4-2 build mix_12_4 plan");
            CHECK_TRUE(dp->dd_mode == 3u && dp->pd_mode == 3u && dp->m1 == 12u && dp->m2 == 4u,
                       "T4-2 mix_12_4 uses dd_mode==3 & pd_mode==3");
            auto dp_snap = std::make_unique<T16ErasureDecodePlan>(*dp);

            const std::size_t S = 65536u;
            const std::size_t sp_b = S / 16u;
            std::vector<AlignedBuf> ref(80u);
            const uint8_t* d_in[64];
            uint8_t* p_out[16];
            for (uint32_t i = 0u; i < 80u; ++i) {
                CHECK_TRUE(ref[i].alloc(S), "T4-2 alloc ref64k");
                if (i < 64u) { fill_prng(ref[i].ptr, S, 0x74200ULL + i); d_in[i] = ref[i].ptr; }
                else { p_out[i - 64u] = ref[i].ptr; }
            }
            CHECK_TRUE(t16_encode_simd(t16, kt, d_in, p_out, sp_b, ws_t16_enc.ptr, ws_t16_enc.bytes) == LYNX_SUCCESS,
                       "T4-2 encode 64KiB");

            struct ParCheckCtx {
                const FlatT16Plan*          t16;
                const lynx_internal::KernelTable* kt;
                const T16ErasureDecodePlan* dp;
                const uint32_t*             er;
                const AlignedBuf*           ref;
                std::size_t                 S;
                std::size_t                 sp_b;
                AlignedBuf                  ws[8];
                AlignedBuf                  outs[8][16];
                LynxResult                  rc[8];
            };
            auto pctx = std::make_unique<ParCheckCtx>();
            pctx->t16 = &t16; pctx->kt = &kt; pctx->dp = dp.get();
            pctx->er = mix_12_4; pctx->ref = ref.data(); pctx->S = S; pctx->sp_b = sp_b;
            for (uint32_t w = 0u; w < 8u; ++w) {
                CHECK_TRUE(pctx->ws[w].alloc(t16_simd_decode_ws_bytes()), "T4-2 ws8");
                for (uint32_t u = 0u; u < 16u; ++u) CHECK_TRUE(pctx->outs[w][u].alloc(S, 0xEEu), "T4-2 out8");
                pctx->rc[w] = LYNX_INVALID_ARGUMENT;
            }
            lynx_exec_t ex8 = pool8.make_exec(nullptr, 0u);
            ex8.parallel_for(ex8.ctx, 8u, 8u,
                [](void* vctx, uint32_t, size_t begin, size_t end) LYNX_CALL noexcept {
                    auto* c = static_cast<ParCheckCtx*>(vctx);
                    for (size_t tid = begin; tid < end; ++tid) {
                        const uint8_t* sh_in[80];
                        for (uint32_t i = 0u; i < 80u; ++i) sh_in[i] = c->ref[i].ptr;
                        uint8_t* stg[16];
                        for (uint32_t u = 0u; u < 16u; ++u) {
                            sh_in[c->er[u]] = nullptr;
                            stg[u] = c->outs[tid][u].ptr;
                        }
                        c->rc[tid] = t16_decode_erasures_staged_simd(
                            *c->t16, *c->kt, sh_in, c->er, 16u, c->sp_b, stg,
                            c->ws[tid].ptr, c->ws[tid].bytes, false, nullptr, nullptr, c->dp);
                    }
                }, pctx.get());

            CHECK_TRUE(std::memcmp(dp.get(), dp_snap.get(), sizeof(T16ErasureDecodePlan)) == 0,
                       "T4-2 const T16ErasureDecodePlan 0 bytes mutated across 8 concurrent threads!");
            for (uint32_t w = 0u; w < 8u; ++w) {
                CHECK_TRUE(pctx->rc[w] == LYNX_SUCCESS, "T4-2 8T worker LYNX_SUCCESS");
                for (uint32_t u = 0u; u < 16u; ++u) {
                    CHECK_TRUE(std::memcmp(pctx->outs[w][u].ptr, ref[mix_12_4[u]].ptr, S) == 0,
                               "T4-2 8T worker bit-exact");
                }
            }

            /* Also exercise cyclic_engine_decode_mt (4T & 8T) on 7001, 10007, mix_b50, mix_12_4 */
            std::size_t b4_dec = 0u, b8_dec = 0u;
            CHECK_TRUE(cyclic_engine_workspace_bytes_mt(eng, CYCLIC_OP_DECODE_ERASURES, S, 4u, &b4_dec) == LYNX_SUCCESS &&
                       cyclic_engine_workspace_bytes_mt(eng, CYCLIC_OP_DECODE_ERASURES, S, 8u, &b8_dec) == LYNX_SUCCESS,
                       "T4-3 MT ws query");
            AlignedBuf ws4_d(b4_dec), ws8_d(b8_dec);
            lynx_exec_t ex4_d = pool4.make_exec(ws4_d.ptr, ws4_d.bytes);
            lynx_exec_t ex8_d = pool8.make_exec(ws8_d.ptr, ws8_d.bytes);
            std::vector<AlignedBuf> work_sh(80u);
            uint8_t* work_ptrs[80];
            for (uint32_t i = 0u; i < 80u; ++i) { CHECK_TRUE(work_sh[i].alloc(S), "T4-3 work_sh"); work_ptrs[i] = work_sh[i].ptr; }
            for (uint32_t mi = 0u; mi < 5u; ++mi) {
                const uint32_t* er = masks[mi];
                for (uint32_t pass = 0u; pass < 2u; ++pass) {
                    for (uint32_t i = 0u; i < 80u; ++i) std::memcpy(work_sh[i].ptr, ref[i].ptr, S);
                    for (uint32_t u = 0u; u < 16u; ++u) std::memset(work_sh[er[u]].ptr, 0x55, S);
                    lynx_exec_t* ex_use = (pass == 0u) ? &ex4_d : &ex8_d;
                    AlignedBuf& ws_use  = (pass == 0u) ? ws4_d : ws8_d;
                    CHECK_TRUE(cyclic_engine_decode_mt(
                                   eng, work_ptrs, er, 16u, S, LYNX_EC_BOUNDED_DISTANCE, false, nullptr,
                                   ex_use, ws_use.ptr, ws_use.bytes, nullptr, nullptr) == LYNX_SUCCESS,
                               "T4-3 cyclic_engine_decode_mt 4T/8T");
                    for (uint32_t i = 0u; i < 80u; ++i) {
                        CHECK_TRUE(std::memcmp(work_sh[i].ptr, ref[i].ptr, S) == 0,
                                   "T4-3 cyclic_engine_decode_mt bit-exact");
                    }
                }
            }

            /* B-P2-04 & DB-P2-02: True 63-OS-thread FixedThreadPool(63u) shared const T16ErasureDecodePlan reuse,
             * observed_worker_mask == (1ULL << 63) - 1, and bytewise immutability! */
            {
                FixedThreadPool pool63(63u);
                lynx_exec_t ex63_direct = pool63.make_exec(nullptr, 0u);

                struct ParCheck63Ctx {
                    const FlatT16Plan*                t16;
                    const lynx_internal::KernelTable* kt;
                    const T16ErasureDecodePlan*       dp;
                    const uint32_t*                   er;
                    const AlignedBuf*                 ref;
                    std::size_t                       S;
                    std::size_t                       sp_b;
                    std::atomic<uint64_t>             observed_worker_mask{0ULL};
                    AlignedBuf                        ws[63];
                    AlignedBuf                        outs[63][16];
                    LynxResult                        rc[63];
                };
                constexpr std::size_t S63 = 4096u;
                constexpr std::size_t sp63 = S63 / 16u;
                std::vector<AlignedBuf> ref63(80u);
                const uint8_t* d63[64]; uint8_t* p63[16];
                for (uint32_t i = 0u; i < 80u; ++i) {
                    CHECK_TRUE(ref63[i].alloc(S63), "B-P2-04 ref63");
                    if (i < 64u) { fill_prng(ref63[i].ptr, S63, 0x636300ULL + i); d63[i] = ref63[i].ptr; }
                    else { p63[i - 64u] = ref63[i].ptr; }
                }
                CHECK_TRUE(t16_encode_simd(t16, kt, d63, p63, sp63, ws_t16_enc.ptr, ws_t16_enc.bytes) == LYNX_SUCCESS, "B-P2-04 enc63");

                auto c63 = std::make_unique<ParCheck63Ctx>();
                c63->t16 = &t16; c63->kt = &kt; c63->dp = dp.get();
                c63->er = mix_12_4; c63->ref = ref63.data(); c63->S = S63; c63->sp_b = sp63;
                for (uint32_t w = 0u; w < 63u; ++w) {
                    CHECK_TRUE(c63->ws[w].alloc(t16_simd_decode_ws_bytes()), "B-P2-04 ws63");
                    for (uint32_t u = 0u; u < 16u; ++u) CHECK_TRUE(c63->outs[w][u].alloc(S63, 0xCCu), "B-P2-04 out63");
                    c63->rc[w] = LYNX_INVALID_ARGUMENT;
                }
                ex63_direct.parallel_for(ex63_direct.ctx, 63u, 63u,
                    [](void* vctx, uint32_t worker_id, size_t begin, size_t end) LYNX_CALL noexcept {
                        auto* c = static_cast<ParCheck63Ctx*>(vctx);
                        if (worker_id < 63u) {
                            c->observed_worker_mask.fetch_or(uint64_t{1u} << worker_id, std::memory_order_relaxed);
                        }
                        for (size_t slot = begin; slot < end; ++slot) {
                            const uint8_t* sh_in[80];
                            for (uint32_t i = 0u; i < 80u; ++i) sh_in[i] = c->ref[i].ptr;
                            uint8_t* stg[16];
                            for (uint32_t u = 0u; u < 16u; ++u) {
                                sh_in[c->er[u]] = nullptr;
                                stg[u] = c->outs[slot][u].ptr;
                            }
                            c->rc[slot] = t16_decode_erasures_staged_simd(
                                *c->t16, *c->kt, sh_in, c->er, 16u, c->sp_b, stg,
                                c->ws[slot].ptr, c->ws[slot].bytes, false, nullptr, nullptr, c->dp);
                        }
                    }, c63.get());
                constexpr uint64_t kAll63WorkersMask = (uint64_t{1u} << 63u) - 1u;
                CHECK_TRUE(c63->observed_worker_mask.load(std::memory_order_relaxed) == kAll63WorkersMask,
                           "DB-P2-02 all 63 real OS worker IDs [0..62] concurrently observed!");
                CHECK_TRUE(std::memcmp(dp.get(), dp_snap.get(), sizeof(T16ErasureDecodePlan)) == 0,
                           "B-P2-04 const T16ErasureDecodePlan 0 bytes mutated across 63 OS worker threads!");
                for (uint32_t w = 0u; w < 63u; ++w) {
                    CHECK_TRUE(c63->rc[w] == LYNX_SUCCESS, "B-P2-04 63T slot LYNX_SUCCESS");
                    for (uint32_t u = 0u; u < 16u; ++u) {
                        CHECK_TRUE(std::memcmp(c63->outs[w][u].ptr, ref63[mix_12_4[u]].ptr, S63) == 0,
                                   "B-P2-04 63T slot bit-exact");
                    }
                }

                /* Also exercise cyclic_engine_decode_mt with 63 real OS worker threads on S=163,840 B (640 stripes >= 63 workers)
                 * across BOTH mix_15_1 (m1=1,m2=15,dd_mode=1,pd_mode=1) and mix_15_1_col (m1=15,m2=1,dd_mode=3,pd_mode=3)! */
                constexpr std::size_t S_mt63 = 163840u;
                std::size_t b63_dec = 0u;
                CHECK_TRUE(cyclic_engine_workspace_bytes_mt(eng, CYCLIC_OP_DECODE_ERASURES, S_mt63, 63u, &b63_dec) == LYNX_SUCCESS, "B-P2-04 ws63_mt");
                AlignedBuf ws63_mt(b63_dec), ws63_e(0u);
                std::size_t b63_enc = 0u;
                CHECK_TRUE(cyclic_engine_workspace_bytes(eng, CYCLIC_OP_ENCODE, S_mt63, &b63_enc) == LYNX_SUCCESS && ws63_e.alloc(b63_enc), "B-P2-04 wse63");
                std::vector<AlignedBuf> ref_mt63(80u), io_mt63(80u);
                const uint8_t* dm63[64]; uint8_t* pm63[16]; uint8_t* iop63[80];
                for (uint32_t i = 0u; i < 80u; ++i) {
                    CHECK_TRUE(ref_mt63[i].alloc(S_mt63) && io_mt63[i].alloc(S_mt63), "B-P2-04 mt63 alloc");
                    iop63[i] = io_mt63[i].ptr;
                    if (i < 64u) { fill_prng(ref_mt63[i].ptr, S_mt63, 0x63A000ULL + i); dm63[i] = ref_mt63[i].ptr; }
                    else { pm63[i - 64u] = ref_mt63[i].ptr; }
                }
                CHECK_TRUE(cyclic_engine_encode(eng, dm63, pm63, S_mt63, ws63_e.ptr, ws63_e.bytes) == LYNX_SUCCESS, "B-P2-04 mt63 enc");

                struct Pool63AuditCtx {
                    FixedThreadPool*      pool;
                    std::atomic<uint64_t> mask{0ULL};
                } audit63{&pool63};

                lynx_exec_t ex63 = pool63.make_exec(ws63_mt.ptr, ws63_mt.bytes);
                ex63.ctx = &audit63;
                ex63.workers = 63u;
                ex63.parallel_for = [](void* actx_raw, uint32_t w_req, size_t items, LynxTaskFn fn, void* tctx) LYNX_CALL noexcept {
                    auto* a = static_cast<Pool63AuditCtx*>(actx_raw);
                    struct WrapTask {
                        Pool63AuditCtx* a;
                        LynxTaskFn      fn;
                        void*           tctx;
                    } wt{a, fn, tctx};
                    lynx_exec_t pex = a->pool->make_exec(nullptr, 0u);
                    pex.parallel_for(pex.ctx, w_req, items,
                        [](void* wraw, uint32_t wid, size_t b, size_t e) LYNX_CALL noexcept {
                            auto* w = static_cast<WrapTask*>(wraw);
                            if (wid < 63u) {
                                w->a->mask.fetch_or(uint64_t{1u} << wid, std::memory_order_relaxed);
                            }
                            w->fn(w->tctx, wid, b, e);
                        }, &wt);
                };

                const uint32_t* mt63_masks[2] = {mix_15_1, mix_15_1_col};
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    audit63.mask.store(0ULL, std::memory_order_relaxed);
                    for (uint32_t i = 0u; i < 80u; ++i) std::memcpy(io_mt63[i].ptr, ref_mt63[i].ptr, S_mt63);
                    for (uint32_t u = 0u; u < 16u; ++u) std::memset(io_mt63[mt63_masks[mi][u]].ptr, 0x77, S_mt63);
                    CHECK_TRUE(cyclic_engine_decode_mt(
                                   eng, iop63, mt63_masks[mi], 16u, S_mt63, LYNX_EC_BOUNDED_DISTANCE, false, nullptr,
                                   &ex63, ws63_mt.ptr, ws63_mt.bytes, nullptr, nullptr) == LYNX_SUCCESS,
                               "B-P2-04 cyclic_engine_decode_mt 63-OS-thread shared const plan");
                    CHECK_TRUE(audit63.mask.load(std::memory_order_relaxed) == kAll63WorkersMask,
                               "DB-P2-02 cyclic_engine_decode_mt dispatched across all 63 real OS worker threads!");
                    for (uint32_t i = 0u; i < 80u; ++i) {
                        CHECK_TRUE(std::memcmp(io_mt63[i].ptr, ref_mt63[i].ptr, S_mt63) == 0,
                                   "B-P2-04 cyclic_engine_decode_mt 63-OS-thread bit-exact");
                    }
                }
            }

            /* DA2-P1-05: Direct exact-sized workspace (t16_simd_decode_ws_bytes() == 1,352,192 B)
             * unchecked staged decode across e=1, e=2 cross-group, e=2 same-group, and e=3..8 distinct-group! */
            {
                constexpr std::size_t S_da2 = 65536u;
                constexpr std::size_t sp_da2 = S_da2 / 16u;
                AlignedBuf ws_exact_dec(t16_simd_decode_ws_bytes());
                CHECK_TRUE(ws_exact_dec.bytes == t16_simd_decode_ws_bytes(), "DA2-P1-05 exact ws bytes");
                std::vector<AlignedBuf> ref_da2(80u), out_da2(8u);
                const uint8_t* d_da2[64];
                uint8_t* p_da2[16];
                for (uint32_t i = 0u; i < 80u; ++i) {
                    CHECK_TRUE(ref_da2[i].alloc(S_da2), "DA2-P1-05 alloc ref");
                    if (i < 64u) {
                        fill_prng(ref_da2[i].ptr, S_da2, 0xDA2105ULL + i);
                        d_da2[i] = ref_da2[i].ptr;
                    } else {
                        p_da2[i - 64u] = ref_da2[i].ptr;
                    }
                }
                for (uint32_t u = 0u; u < 8u; ++u) {
                    CHECK_TRUE(out_da2[u].alloc(S_da2), "DA2-P1-05 alloc out");
                }
                CHECK_TRUE(t16_encode_simd(t16, kt, d_da2, p_da2, sp_da2, ws_t16_enc.ptr, ws_t16_enc.bytes) == LYNX_SUCCESS,
                           "DA2-P1-05 encode");

                struct CaseDa2 {
                    uint32_t er[8];
                    uint32_t cnt;
                };
                const CaseDa2 cases_da2[] = {
                    {{0}, 1u},
                    {{64}, 1u},
                    {{0, 1}, 2u},
                    {{0, 65}, 2u},
                    {{0, 16}, 2u},
                    {{0, 64}, 2u},
                    {{0, 1, 2}, 3u},
                    {{0, 1, 2, 3}, 4u},
                    {{0, 1, 2, 3, 4}, 5u},
                    {{0, 1, 2, 3, 4, 5}, 6u},
                    {{0, 1, 2, 3, 4, 5, 6}, 7u},
                    {{0, 1, 2, 3, 4, 5, 6, 7}, 8u},
                };
                for (const auto& cs : cases_da2) {
                    const uint8_t* sh_in[80];
                    for (uint32_t i = 0u; i < 80u; ++i) sh_in[i] = ref_da2[i].ptr;
                    uint8_t* stg[8];
                    for (uint32_t u = 0u; u < cs.cnt; ++u) {
                        sh_in[cs.er[u]] = nullptr;
                        std::memset(out_da2[u].ptr, 0xA5, S_da2);
                        stg[u] = out_da2[u].ptr;
                    }
                    lynx_bench::alloc_audit_begin();
                    const LynxResult rc = t16_decode_erasures_staged_simd(
                        t16, kt, sh_in, cs.er, cs.cnt, sp_da2, stg,
                        ws_exact_dec.ptr, ws_exact_dec.bytes,
                        /*skip_final_verify=*/true,
                        /*out_has_preverified_parity=*/nullptr,
                        /*out_preverified_parity_rc=*/nullptr);
                    const auto ac = lynx_bench::alloc_audit_end();
                    CHECK_TRUE(rc == LYNX_SUCCESS, "DA2-P1-05 exact ws unchecked decode LYNX_SUCCESS");
                    CHECK_TRUE(check_zero_hot_alloc(ac, "DA2-P1-05 zero hot alloc"), "DA2-P1-05 zero hot alloc");
                    for (uint32_t u = 0u; u < cs.cnt; ++u) {
                        CHECK_TRUE(std::memcmp(stg[u], ref_da2[cs.er[u]].ptr, S_da2) == 0,
                                   "DA2-P1-05 exact ws unchecked decode bit-exact");
                    }
                }
            }
        }
    }

    /* ---------------------------------------------------------------------- */
    /* T4-4 (E5): Idle parity-row [J, P, H] dimensions, Y3 allow_idle_rows=0, */
    /* and 100% single-bit survivor corruption rejection with 0 mutations!    */
    /* ---------------------------------------------------------------------- */
    {
        auto dp = std::make_unique<T16ErasureDecodePlan>();
        const uint32_t e8_dist[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        CHECK_TRUE(build_t16_erasure_decode_plan(t16, kt, e8_dist, 8u, dp.get(), setup_tmp.ptr, setup_tmp.bytes, true), "E5 e8");
        CHECK_TRUE(dp->m1 == 0u && dp->m2 == 0u && dp->m3 == 8u && dp->dd_mode == 0u, "E5 e8 -> m1=0, m3=8");

        CHECK_TRUE(build_t16_erasure_decode_plan(t16, kt, e8_dist, 8u, dp.get(), setup_tmp.ptr, setup_tmp.bytes, false), "E5 Y3 allow_idle=false");
        CHECK_TRUE(dp->m1 == 8u && dp->m2 == 0u && dp->m3 == 0u, "E5 allow_idle_rows=false preserves m3=0 for Y3");

        const uint32_t e8_7d1p[8] = {0, 1, 2, 3, 4, 5, 6, 71}; // 7 data (grps 0..6) + parity grp 7 (ext 64+7=71)
        CHECK_TRUE(build_t16_erasure_decode_plan(t16, kt, e8_7d1p, 8u, dp.get(), setup_tmp.ptr, setup_tmp.bytes, true), "E5 7d1p");
        CHECK_TRUE(dp->m1 == 0u && dp->m2 == 1u && dp->m3 == 7u, "E5 7d1p -> m1=0, m2=1, m3=7");

        const uint32_t e10_dist[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        CHECK_TRUE(build_t16_erasure_decode_plan(t16, kt, e10_dist, 10u, dp.get(), setup_tmp.ptr, setup_tmp.bytes, true), "E5 e10");
        CHECK_TRUE(dp->m1 == 4u && dp->m2 == 0u && dp->m3 == 6u, "E5 e10 -> m1=4, m3=6");

        const uint32_t e2_same[2] = {0u, 16u}; // d=2, m=1 -> 15 idle rows -> m1=0, m3=1
        CHECK_TRUE(build_t16_erasure_decode_plan(t16, kt, e2_same, 2u, dp.get(), setup_tmp.ptr, setup_tmp.bytes, true), "E5 same-grp");
        CHECK_TRUE(dp->m1 == 0u && dp->m2 == 0u && dp->m3 == 1u, "E5 {0,16} -> m1=0, m3=1");

        const uint32_t e2_mix_sg[2] = {0u, 64u}; // data 0 + parity 0 in same group -> m2=1, m1=0, m3=0
        CHECK_TRUE(build_t16_erasure_decode_plan(t16, kt, e2_mix_sg, 2u, dp.get(), setup_tmp.ptr, setup_tmp.bytes, true), "E5 {0,64}");
        CHECK_TRUE(dp->m1 == 0u && dp->m2 == 1u && dp->m3 == 0u, "E5 {0,64} -> m1=0, m2=1, m3=0");

        /* Adversarial 1-bit survivor corruption rejection across e in {1, 3, 4, 8, 10, 12, 15} */
        const std::size_t S = 4096u;
        std::size_t b_enc = 0u, b_dec = 0u;
        CHECK_TRUE(cyclic_engine_workspace_bytes(eng, CYCLIC_OP_ENCODE, S, &b_enc) == LYNX_SUCCESS &&
                   cyclic_engine_workspace_bytes(eng, CYCLIC_OP_DECODE_ERASURES, S, &b_dec) == LYNX_SUCCESS,
                   "E5 ws query");
        AlignedBuf ws_e(b_enc), ws_d(b_dec);
        std::vector<AlignedBuf> clean(80u), work(80u);
        const uint8_t* d_in[64];
        uint8_t* p_out[16];
        uint8_t* w_ptrs[80];
        for (uint32_t i = 0u; i < 80u; ++i) {
            CHECK_TRUE(clean[i].alloc(S) && work[i].alloc(S), "E5 alloc");
            w_ptrs[i] = work[i].ptr;
            if (i < 64u) { fill_prng(clean[i].ptr, S, 0xE500ULL + i); d_in[i] = clean[i].ptr; }
            else { p_out[i - 64u] = clean[i].ptr; }
        }
        CHECK_TRUE(cyclic_engine_encode(eng, d_in, p_out, S, ws_e.ptr, ws_e.bytes) == LYNX_SUCCESS, "E5 encode");

        const uint32_t e_counts[] = {1u, 3u, 4u, 8u, 10u, 12u, 15u};
        const uint32_t base_er[15] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 17, 33, 68};
        for (uint32_t ec : e_counts) {
            uint8_t is_er[80] = {};
            for (uint32_t u = 0u; u < ec; ++u) is_er[base_er[u]] = 1u;

            /* First confirm clean decode recovers 100% bit-exact */
            for (uint32_t i = 0u; i < 80u; ++i) {
                if (is_er[i]) std::memset(work[i].ptr, 0xA5, S);
                else std::memcpy(work[i].ptr, clean[i].ptr, S);
            }
            CHECK_TRUE(cyclic_engine_decode(eng, w_ptrs, base_er, ec, S, LYNX_EC_BOUNDED_DISTANCE,
                                            false, nullptr, ws_d.ptr, ws_d.bytes, nullptr, nullptr) == LYNX_SUCCESS,
                       "E5 clean checked decode");
            for (uint32_t u = 0u; u < ec; ++u) {
                CHECK_TRUE(std::memcmp(work[base_er[u]].ptr, clean[base_er[u]].ptr, S) == 0, "E5 clean exact");
            }

            /* Flip 1 bit in surviving data, surviving H parity (grp 0 -> ext 64), and surviving idle parity (ext 79) */
            const uint32_t probe_survivors[4] = {15u, 48u, 64u, 79u};
            for (uint32_t surv : probe_survivors) {
                if (is_er[surv]) continue;
                for (uint32_t i = 0u; i < 80u; ++i) {
                    if (is_er[i]) std::memset(work[i].ptr, 0x5Au, S);
                    else std::memcpy(work[i].ptr, clean[i].ptr, S);
                }
                work[surv].ptr[(ec * 137u + surv * 19u) % S] ^= 0x04u;
                std::vector<std::vector<uint8_t>> pre_snap(80u);
                for (uint32_t i = 0u; i < 80u; ++i) {
                    pre_snap[i].assign(work[i].ptr, work[i].ptr + S);
                }
                const LynxResult bad_rc = cyclic_engine_decode(
                    eng, w_ptrs, base_er, ec, S, LYNX_EC_BOUNDED_DISTANCE,
                    false, nullptr, ws_d.ptr, ws_d.bytes, nullptr, nullptr);
                CHECK_TRUE(bad_rc == LYNX_INTEGRITY_FAILURE,
                           "E5 1-bit survivor corruption rejected with LYNX_INTEGRITY_FAILURE");
                for (uint32_t i = 0u; i < 80u; ++i) {
                    CHECK_TRUE(std::memcmp(work[i].ptr, pre_snap[i].data(), S) == 0,
                               "B-P2-05 E5 failed checked decode left 0 bytes mutated across ALL 80 caller buffers!");
                }
            }
        }
    }

    /* ---------------------------------------------------------------------- */
    /* T4-5 (LX-T4-PROOF): All 13 singular-Q_GG collision-class witnesses     */
    /*   - 8 true singular-Q_GG masks from 0x11B seed=7752                    */
    /*   - 2 true singular-Q_GG masks from 0x11D seed=7752 (1023, 1386)       */
    /*   - 3 explicit 0x11D singular-Q_GG witnesses across K in {8, 4, 2}     */
    /* ---------------------------------------------------------------------- */
    {
        static const uint32_t kSingularWitnesses[13][16] = {
            /* 0..7: 0x11B seed=7752 true singular Q_GG IDs 378, 591, 1107, 1149, 1396, 1453, 1851, 1852 */
            {7, 8, 9, 10, 12, 18, 19, 20, 22, 24, 25, 26, 27, 28, 29, 31},
            {17, 19, 20, 21, 22, 24, 25, 27, 28, 31, 35, 36, 39, 42, 43, 45},
            {1, 3, 9, 14, 15, 17, 19, 20, 24, 26, 27, 29, 66, 67, 72, 77},
            {1, 2, 9, 11, 12, 14, 15, 16, 20, 28, 30, 31, 66, 70, 74, 76},
            {18, 19, 26, 30, 31, 37, 40, 41, 42, 45, 48, 52, 53, 57, 59, 61},
            {18, 19, 21, 22, 24, 25, 26, 32, 34, 42, 43, 64, 76, 77, 78, 79},
            {8, 10, 11, 12, 15, 33, 34, 35, 37, 44, 53, 62, 65, 67, 70, 73},
            {7, 11, 32, 36, 37, 40, 41, 43, 44, 50, 52, 56, 60, 64, 71, 73},
            /* 8..9: 0x11D seed=7752 true singular Q_GG IDs 1023 (K=4, m=9, rk=8) & 1386 (K=4, m=11, rk=10) */
            {1, 3, 4, 6, 8, 10, 12, 17, 20, 21, 24, 26, 27, 28, 36, 42},
            {17, 18, 22, 24, 25, 36, 37, 38, 42, 46, 47, 49, 51, 52, 53, 63},
            /* 10..12: Explicit 0x11D singular-Q_GG witnesses across K=8 (12->11), K=4 (11->10), K=2 (11->10) */
            {0, 5, 6, 8, 9, 11, 17, 18, 19, 21, 22, 24, 25, 28, 29, 31},
            {0, 1, 3, 12, 13, 17, 25, 26, 27, 29, 38, 40, 41, 43, 44, 47},
            {4, 12, 15, 19, 23, 25, 30, 33, 38, 46, 47, 50, 51, 52, 60, 61}
        };

        /* Prove live in CTest that all 5 0x11D witnesses (indices 8..12) genuinely have rank(Q_GG) < m,
         * take dd_mode == 3 (never a false-positive collision quotient!), and satisfy E1 == ref == dp->m_inv! */
        for (uint32_t wi = 8u; wi < 13u; ++wi) {
            uint32_t m_grp = 0u;
            const uint32_t rk = t4_collision_qgg_rank_11d(kSingularWitnesses[wi], &m_grp);
            CHECK_TRUE(rk + 1u == m_grp, "LX-T4-PROOF 0x11D witness has rank-deficient Q_GG (rank == m - 1)");
            auto dp_w = std::make_unique<T16ErasureDecodePlan>();
            CHECK_TRUE(build_t16_erasure_decode_plan(t16, kt, kSingularWitnesses[wi], 16u, dp_w.get(),
                                                     setup_tmp.ptr, setup_tmp.bytes, true),
                       "B-P2-06 build plan on 0x11D singular-Q_GG witness");
            CHECK_TRUE(dp_w->dd_mode == 3u && dp_w->m1 >= 2u,
                       "B-P2-06 0x11D singular-Q_GG witness takes dd_mode==3");
            const std::size_t sys_b = static_cast<std::size_t>(dp_w->m1 * dp_w->m1) * (dp_w->m1 * dp_w->m1);
            CHECK_TRUE(build_norm_recurrence_inv_11d(kt, dp_w->m1, dp_w->B_DD, m_norm.ptr, setup_tmp.ptr, setup_tmp.bytes) &&
                       build_gamma_recurrence_inv_ref_11d(t16, kt, dp_w->m1, dp_w->B_DD, m_ref.ptr, setup_tmp.ptr, setup_tmp.bytes) &&
                       std::memcmp(m_norm.ptr, m_ref.ptr, sys_b) == 0 &&
                       std::memcmp(dp_w->m_inv, m_ref.ptr, sys_b) == 0,
                       "B-P2-06 direct E1 == ref == dp->m_inv byte-exact on all 5 genuine 0x11D singular-Q_GG witnesses");
        }

        const std::size_t S = 4096u;
        std::size_t b_enc = 0u, b_dec = 0u;
        CHECK_TRUE(cyclic_engine_workspace_bytes(eng, CYCLIC_OP_ENCODE, S, &b_enc) == LYNX_SUCCESS &&
                   cyclic_engine_workspace_bytes(eng, CYCLIC_OP_DECODE_ERASURES, S, &b_dec) == LYNX_SUCCESS,
                   "T4-5 ws query");
        AlignedBuf ws_e(b_enc), ws_d(b_dec);
        std::vector<AlignedBuf> clean(80u), work(80u);
        const uint8_t* d_in[64];
        uint8_t* p_out[16];
        uint8_t* w_ptrs[80];
        for (uint32_t i = 0u; i < 80u; ++i) {
            CHECK_TRUE(clean[i].alloc(S) && work[i].alloc(S), "T4-5 alloc");
            w_ptrs[i] = work[i].ptr;
            if (i < 64u) { fill_prng(clean[i].ptr, S, 0x74500ULL + i); d_in[i] = clean[i].ptr; }
            else { p_out[i - 64u] = clean[i].ptr; }
        }
        CHECK_TRUE(cyclic_engine_encode(eng, d_in, p_out, S, ws_e.ptr, ws_e.bytes) == LYNX_SUCCESS, "T4-5 encode");

        for (uint32_t wi = 0u; wi < 13u; ++wi) {
            const uint32_t* er = kSingularWitnesses[wi];
            for (uint32_t i = 0u; i < 80u; ++i) std::memcpy(work[i].ptr, clean[i].ptr, S);
            for (uint32_t u = 0u; u < 16u; ++u) std::memset(work[er[u]].ptr, 0x7Eu, S);
            lynx_bench::alloc_audit_begin();
            const LynxResult rc = cyclic_engine_decode(
                eng, w_ptrs, er, 16u, S, LYNX_EC_BOUNDED_DISTANCE,
                false, nullptr, ws_d.ptr, ws_d.bytes, nullptr, nullptr);
            const auto ac = lynx_bench::alloc_audit_end();
            CHECK_TRUE(rc == LYNX_SUCCESS, "LX-T4-PROOF singular-Q_GG witness decoded cleanly by Cyc230!");
            CHECK_TRUE(check_zero_hot_alloc(ac, "LX-T4-PROOF zero alloc"), "LX-T4-PROOF zero alloc");
            for (uint32_t u = 0u; u < 16u; ++u) {
                CHECK_TRUE(std::memcmp(work[er[u]].ptr, clean[er[u]].ptr, S) == 0,
                           "LX-T4-PROOF singular-Q_GG witness 100% bit-exact");
            }
        }
    }

    return true;
}

} // namespace

int main(int argc, char** argv) {
    bool run_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            run_bench = true;
        }
    }

#if defined(__linux__) && !LYNX_HAS_ACTIVE_SANITIZER
    const auto pc = lynx_bench::run_alloc_positive_control();
    if (!pc.hooks_compiled || pc.total_count != 3ULL ||
        pc.malloc_count != 1ULL || pc.aligned_alloc_count != 1ULL || pc.aligned_new_count != 1ULL) {
        std::fprintf(stderr,
                     "[FAIL] 23-symbol -Wl,--wrap positive control failed (compiled=%d total=%llu)\n",
                     pc.hooks_compiled ? 1 : 0,
                     static_cast<unsigned long long>(pc.total_count));
        return 1;
    }
    ++g_assertions;
#else
    std::printf("[SKIP] 23-symbol -Wl,--wrap positive control skipped (sanitizer or non-Linux build)\n");
#endif

    FixedThreadPool pool4(4u);
    FixedThreadPool pool8(8u);
    ReverseAdversarialPool adv4{4u};

    if (!test_lx308()) return 1;
    if (!test_lx3_multibuffer_sha256()) return 1;
    if (!test_lxmt_public_api(pool4, pool8, adv4)) return 1;
    if (!test_lxmt_all_29_contenders(pool4, pool8, adv4)) return 1;
    if (!test_gate0_regressions(pool4, pool8)) return 1;
    if (!test_sprint2a_regressions(pool8)) return 1;
    if (!test_sprint2b_regressions(pool8)) return 1;
    if (!test_round2_p1_review_fixes(pool8)) return 1;
    if (!test_track4_cyc230_upgrades(pool4, pool8)) return 1;

    if (run_bench) {
        run_wave3_benchmarks();
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d failure(s) across %llu assertions\n",
                     g_failures, static_cast<unsigned long long>(g_assertions));
        return 1;
    }
    std::printf("ALL WAVE-3 INFRASTRUCTURE (LX-308 + LX-3 + LX-MT 29/29 + ZERO-ALLOC) TESTS PASSED (%llu assertions)!\n",
                static_cast<unsigned long long>(g_assertions));
    return 0;
}
