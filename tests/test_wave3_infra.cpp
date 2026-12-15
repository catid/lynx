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
#include "profiles/cyclic/cyclic_engine.hpp"
#include "profiles/lrc/lrc_arena.hpp"
#include "profiles/lrc/lrc_internal.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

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
        return true;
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
            CHECK_TRUE(std::memcmp(d4_a.ptr, ref[e4[0]].ptr, S) == 0 && std::memcmp(d4_d.ptr, ref[e4[3]].ptr, S) == 0, sp.name);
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
}

} // namespace

int main(int argc, char** argv) {
    bool run_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            run_bench = true;
        }
    }

#if defined(LYNX_BENCH_WRAP_ALLOC) && LYNX_BENCH_WRAP_ALLOC && defined(__linux__)
    const auto pc = lynx_bench::run_alloc_positive_control();
    if (!pc.hooks_compiled || pc.total_count != 3ULL) {
        std::fprintf(stderr, "[FAIL] 23-symbol -Wl,--wrap positive control failed (compiled=%d total=%llu)\n",
                     pc.hooks_compiled ? 1 : 0,
                     static_cast<unsigned long long>(pc.total_count));
        return 1;
    }
    ++g_assertions;
#endif

    FixedThreadPool pool4(4u);
    FixedThreadPool pool8(8u);
    ReverseAdversarialPool adv4{4u};

    if (!test_lx308()) return 1;
    if (!test_lx3_multibuffer_sha256()) return 1;
    if (!test_lxmt_public_api(pool4, pool8, adv4)) return 1;
    if (!test_lxmt_all_29_contenders(pool4, pool8, adv4)) return 1;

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
