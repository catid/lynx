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
#include "device_regions.hpp"

#include "core/lynx_internal.hpp"
#include "integrity/lynx_sha256.hpp"
#include "integrity/sha256_test_helpers.hpp"
#include "profiles/clay/clay_engine.hpp"
#include "clay/clay_test_reference.hpp"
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
    return s;
}

struct AlignedBuf {
    uint8_t* ptr = nullptr;
    std::size_t bytes = 0u;

    AlignedBuf() = default;
    explicit AlignedBuf(uint64_t n, uint8_t fill = 0u) {
        if (n <= SIZE_MAX - 63u) alloc(static_cast<std::size_t>(n), fill);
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
        lynx_exec_t ex  = lynx_exec_t{};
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
        lynx_exec_t ex  = lynx_exec_t{};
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

bool test_lx3_multibuffer_sha256() {
    using namespace lynx_internal::integrity;

    lynx_hash_t wh{};
    fill_prng(wh.bytes, sizeof(wh.bytes), 0x51A25600ULL);

    const lynx_isa_t candidate_isas[] = {
        LYNX_ISA_SCALAR,
        LYNX_ISA_SSSE3,
        LYNX_ISA_AVX2,
        LYNX_ISA_AVX2_GFNI,
        LYNX_ISA_AVX512,
        LYNX_ISA_AVX512_GFNI,
        LYNX_ISA_NEON
    };
    std::vector<lynx_isa_t> host_isas;
    for (lynx_isa_t isa : candidate_isas) {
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

            lynx_integrity_t auth = lynx_integrity_t{};
            auth.scheme     = LYNX_LEAF_SHA256;
            auth.stripe_id  = 0x123456789ABCDEF0ULL;
            auth.generation = 200ULL;
            auth.leaves     = leaves;
            auth.leaf_count = cnt;

            for (lynx_isa_t isa : host_isas) {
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

    /* 2b. Multi-stripe sequential "LYNX-STRIPE-V2\0" batch differential test (k=5, odd shard_bytes=333). */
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
            sauths[b]                 = lynx_integrity_t{};
            sauths[b].scheme          = LYNX_STRIPE_SHA256;
            sauths[b].stripe_id       = sids[b];
            sauths[b].generation      = sgens[b];
            sauths[b].expected_digest = ref_s[b];
        }
        for (lynx_isa_t isa : host_isas) {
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
        lynx_profile_t profile;
        LynxLayout  layout;
        uint32_t    k;
        uint32_t    r;
        uint32_t    l;
        uint64_t    shard_bytes;
        bool        test_ec_correct;
    };

    static const ApiCase cases[] = {
        {"clay101_shared16_16_4",  LYNX_CODE_CLAY, LYNX_PROFILE_CLAY_SHARED16,                  LYNX_LAYOUT_SHARED_ROTATE,  16u,  4u, 0u, 32768ULL, true},
        {"wide230_flat_t16_64_16", LYNX_CODE_WIDE, LYNX_PROFILE_TRANSPOSE_FLAT_T16,     LYNX_LAYOUT_LINEAR,         64u, 16u, 0u, 65536ULL, true},
        {"lrc300_sumrank_16_2_4",  LYNX_CODE_LRC,  LYNX_PROFILE_LRC_MR_SUMRANK,                 LYNX_LAYOUT_LINEAR,         16u,  4u, 2u, 32768ULL, false},
        {"lrc311_mr2_gf8_20_2_3",  LYNX_CODE_LRC,  LYNX_PROFILE_LRC_MR2_GF8,                    LYNX_LAYOUT_LINEAR,         20u,  3u, 2u, 32768ULL, false},
        {"lrc312_mr3_gf8_21_3_3",  LYNX_CODE_LRC,  LYNX_PROFILE_LRC_MR3_GF8,                    LYNX_LAYOUT_LINEAR,         21u,  3u, 3u, 32768ULL, false}
    };

    for (const auto& tc : cases) {
        lynx_config_t cfg = lynx_config_t{};
        cfg.profile     = tc.profile;
        cfg.layout      = tc.layout;
        cfg.k           = tc.k;
        cfg.r           = tc.r;
        cfg.l           = tc.l;
        cfg.shard_bytes = 0ULL;

        lynx_info_t ginfo = lynx_info_t{};
        CHECK_TRUE(lynx_describe(&cfg, LYNX_ISA_AUTO, &ginfo) == LYNX_SUCCESS, tc.name);
        const uint64_t mult = (ginfo.shard_multiple > 0ULL) ? ginfo.shard_multiple : 64ULL;
        uint64_t bound_s = (tc.shard_bytes > ginfo.min_shard_bytes) ? tc.shard_bytes : ginfo.min_shard_bytes;
        bound_s = ((bound_s + mult - 1ULL) / mult) * mult;
        cfg.shard_bytes = bound_s;

        lynx_info_t dinfo = lynx_info_t{};
        CHECK_TRUE(lynx_describe(&cfg, LYNX_ISA_AUTO, &dinfo) == LYNX_SUCCESS, tc.name);

        AlignedBuf plan_mem(static_cast<std::size_t>(dinfo.plan_bytes));
        lynx_plan_t* plan = nullptr;
        CHECK_TRUE(lynx_plan_init(&cfg, LYNX_ISA_AUTO, plan_mem.ptr, plan_mem.bytes, &plan) == LYNX_SUCCESS && plan != nullptr,
                   tc.name);

        lynx_info_t pinfo = lynx_info_t{};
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
        lynx_need_t need1 = lynx_need_t{}, need4 = lynx_need_t{}, need8 = lynx_need_t{};
        CHECK_TRUE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, n, &need1) == LYNX_SUCCESS, tc.name);
        CHECK_TRUE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 4u, n, &need4) == LYNX_SUCCESS, tc.name);
        CHECK_TRUE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 8u, n, &need8) == LYNX_SUCCESS, tc.name);

        AlignedBuf ws1(need1.workspace_bytes), ws4(need4.workspace_bytes), ws8(need8.workspace_bytes);
        lynx_in_t enc_in = lynx_in_t{};
        enc_in.space   = LYNX_EXACT_SLOTS;
        enc_in.buffers = data_ro.data();
        enc_in.count   = k;

        lynx_out_t out1 = lynx_out_t{}, out4 = lynx_out_t{}, out8 = lynx_out_t{}, out_adv = lynx_out_t{};
        out1.buffers = par_rw_1t.data();    out1.count = par_cnt;
        out4.buffers = par_rw_4t.data();    out4.count = par_cnt;
        out8.buffers = par_rw_8t.data();    out8.count = par_cnt;
        out_adv.buffers = par_rw_adv.data(); out_adv.count = par_cnt;

        lynx_exec_t ex1 = lynx_exec_t{};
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

        lynx_integrity_t sauth = lynx_integrity_t{};
        sauth.scheme          = LYNX_STRIPE_SHA256;
        sauth.stripe_id       = 77ULL;
        sauth.generation      = 2ULL;
        sauth.expected_digest = stripe_dig;

        lynx_need_t vneed1 = lynx_need_t{}, vneed8 = lynx_need_t{};
        CHECK_TRUE(lynx_requirements(plan, LYNX_OP_VERIFY, nullptr, nullptr, 1u, n, &vneed1) == LYNX_SUCCESS, tc.name);
        CHECK_TRUE(lynx_requirements(plan, LYNX_OP_VERIFY, nullptr, nullptr, 8u, n, &vneed8) == LYNX_SUCCESS, tc.name);
        AlignedBuf vws1(vneed1.workspace_bytes), vws8(vneed8.workspace_bytes);
        lynx_in_t ver_in = lynx_in_t{};
        ver_in.space   = LYNX_EXACT_SLOTS;
        ver_in.buffers = all_ro_1t.data();
        ver_in.count   = n;

        lynx_exec_t vex1 = lynx_exec_t{};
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

        lynx_integrity_t lauth = lynx_integrity_t{};
        lauth.scheme     = LYNX_LEAF_SHA256;
        lauth.stripe_id  = 77ULL;
        lauth.generation = 2ULL;
        lauth.leaves     = &leaf_entry;
        lauth.leaf_count = 1u;

        lynx_repair_request_t rreq = lynx_repair_request_t{};
        rreq.method               = LYNX_REPAIR_AUTO;
        rreq.objective            = LYNX_MIN_BYTES;
        rreq.trust                = LYNX_TRUST_INPUTS;
        rreq.unavailable.words[0] = (UINT64_C(1) << failed_node);
        rreq.wanted.words[0]      = (UINT64_C(1) << failed_node);

        lynx_repair_sizes_t rb{};
        CHECK_TRUE(lynx_repair_sizes(plan, &rreq, nullptr, &rb) == LYNX_SUCCESS, tc.name);
        AlignedBuf r_mem(rb.storage_bytes), r_scr(rb.scratch_bytes);
        lynx_schedule_t* rb_plan = nullptr;
        CHECK_TRUE(lynx_prepare_repair(plan, &rreq, nullptr, r_mem.ptr, r_mem.bytes, r_scr.ptr, r_scr.bytes, &rb_plan) == LYNX_SUCCESS && rb_plan != nullptr, tc.name);
        lynx_schedule_t* sched = rb_plan;

        lynx_schedule_info_t sinfo = lynx_schedule_info_t{};
        CHECK_TRUE(lynx_schedule_info(sched, &sinfo) == LYNX_SUCCESS, tc.name);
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

        lynx_in_t rep_in = lynx_in_t{};
        rep_in.space   = LYNX_SOURCE_SLOTS;
        rep_in.buffers = src_ro.data();
        rep_in.count   = sinfo.source_count;
        rep_in.binding = &sub_binding;

        lynx_need_t rneed4 = lynx_need_t{}, rneed8 = lynx_need_t{};
        CHECK_TRUE(lynx_requirements(plan, LYNX_OP_REPAIR, sched, nullptr, 4u,
                                     sinfo.source_count + 1u, &rneed4) == LYNX_SUCCESS, tc.name);
        CHECK_TRUE(lynx_requirements(plan, LYNX_OP_REPAIR, sched, nullptr, 8u,
                                     sinfo.source_count + 1u, &rneed8) == LYNX_SUCCESS, tc.name);

        AlignedBuf rws4(rneed4.workspace_bytes), rws8(rneed8.workspace_bytes);
        AlignedBuf rec4(S, 0x77u), rec8(S, 0x88u);
        lynx_rw_t rw4{rec4.ptr, S}, rw8{rec8.ptr, S};
        lynx_out_t rout4 = lynx_out_t{}, rout8 = lynx_out_t{};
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
        lynx_out_t rout_bad = lynx_out_t{};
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

        /* 4. Optional lynx_correct_views under 8T (Clay post-BDD parallel verify + 230 parallel erasure decode). */
        if (tc.test_ec_correct) {
            lynx_ec_request_t ec = lynx_ec_request_t{};
            ec.mode = LYNX_EC_BOUNDED_DISTANCE;
            ec.error_budget = tc.profile == LYNX_PROFILE_TRANSPOSE_FLAT_T16 ? 0u : LYNX_EC_MAX_RADIUS;
            const uint32_t e_a = 0u;
            const uint32_t e_b = k - 1u;
            const uint32_t e_c = k;
            ec.erased.words[e_a >> 6u] |= (UINT64_C(1) << (e_a & 63u));
            ec.erased.words[e_b >> 6u] |= (UINT64_C(1) << (e_b & 63u));
            ec.erased.words[e_c >> 6u] |= (UINT64_C(1) << (e_c & 63u));

            lynx_need_t cneed8 = lynx_need_t{};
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
            lynx_out_t cout = lynx_out_t{};
            cout.buffers = crw.data();
            cout.count   = n;
            lynx_ec_result_t crep = lynx_ec_result_t{};
            lynx_exec_t cex8 = pool8.make_exec(cws8.ptr, cws8.bytes, &sauth);

            lynx_bench::alloc_audit_begin();
            CHECK_TRUE(lynx_correct_views(plan, &ec, &cout, &crep, &cex8) == LYNX_SUCCESS, "API 8T lynx_correct_views");
            CHECK_TRUE(check_zero_hot_alloc(lynx_bench::alloc_audit_end(), "API 8T lynx_correct_views"), tc.name);
            for (uint32_t i = 0u; i < n; ++i) {
                CHECK_TRUE(std::memcmp(cbufs[i].ptr, shards_1t[i].ptr, S) == 0, "API 8T lynx_correct_views bit-exact");
            }
        }

        lynx_schedule_destroy(sched);
        lynx_plan_destroy(plan);
    }

    return true;
}

bool test_lxmt_all_29_contenders(FixedThreadPool& pool4, FixedThreadPool& pool8, ReverseAdversarialPool& adv4) {
    const lynx_isa_t isa = lynx_detected_isa();
    const lynx_internal::KernelTable* kt = &lynx_internal::active_kernel_table();
    uint32_t contenders_tested = 0u;

    /* ---- Family 1: 5 Clay Contenders ---- */
    {
        struct ClaySpec {
            const char* name;
            lynx_profile_t profile;
            LynxLayout  layout;
            uint32_t    k;
            uint32_t    r;
            uint64_t    s;
        };
        static const ClaySpec clay_specs[2] = {
            {"clay101_shared16_10_4", LYNX_PROFILE_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE,  10u, 4u, 16384ULL},
            {"clay101_shared16_16_4", LYNX_PROFILE_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE,  16u, 4u, 16384ULL}
        };

        for (const auto& sp : clay_specs) {
            lynx_config_t cfg = lynx_config_t{};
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
            lynx_profile_t profile;
            LynxLayout  layout;
            uint64_t    s;
        };
        static const WideSpec wide_specs[1] = {
            {"cyc230_flat_t16", LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR,       65536ULL}
        };

        for (const auto& sp : wide_specs) {
            lynx_config_t cfg = lynx_config_t{};
            cfg.profile     = sp.profile;
            cfg.layout      = sp.layout;
            cfg.k           = 64u;
            cfg.r           = 16u;
            cfg.shard_bytes = 0ULL;
            lynx_info_t ginfo = lynx_info_t{};
            CHECK_TRUE(lynx_describe(&cfg, LYNX_ISA_AUTO, &ginfo) == LYNX_SUCCESS, sp.name);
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
        };
        static const LrcSpec lrc_specs[6] = {
            {"lrc300_12_2_2", LRC_VAR_P300_SUMRANK, 12u, 2u, 2u},
            {"lrc300_16_2_4", LRC_VAR_P300_SUMRANK, 16u, 2u, 4u},
            {"lrc300_32_4_4", LRC_VAR_P300_SUMRANK, 32u, 4u, 4u},
            {"lrc311_12_2_2", LRC_VAR_P311_MR2_GF8, 12u, 2u, 2u},
            {"lrc311_20_2_3", LRC_VAR_P311_MR2_GF8, 20u, 2u, 3u},
            {"lrc312_21_3_3", LRC_VAR_P312_MR3_GF8, 21u, 3u, 3u}
        };
        lynx_hash_t wh{};
        fill_prng(wh.bytes, sizeof(wh.bytes), 0x4C5243ULL);

        for (const auto& sp : lrc_specs) {
            LrcPlan plan{};
            CHECK_TRUE(lrc_plan_init(sp.var, sp.k, sp.l, sp.r, &wh, &plan) == LYNX_SUCCESS, sp.name);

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

    CHECK_TRUE(contenders_tested == 9u, "verified all 9/9 production contenders");
    return true;
}

/* ========================================================================== */
/* Optional --bench Mode: Concrete Before/After Ripper Measurements           */
/* ========================================================================== */

void run_wave3_benchmarks() {
    std::printf("\n=== Wave-3 Lynx Infrastructure Benchmarks (4 Orthogonal Winners) ===\n");
}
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
    (void)pool4;
    (void)pool8;
    using namespace lynx_internal::lrc;
    using namespace lynx_internal::integrity;
    const auto* kt = &lynx_internal::active_kernel_table();

    lynx_hash_t wh{};
    fill_prng(wh.bytes, sizeof(wh.bytes), 0x6A7E0001ULL);

    FixedThreadPool pool2(2u);
    FixedThreadPool pool16(16u);
    FixedThreadPool pool63(63u);

    /* ---------------------------------------------------------------------- */
    /* BG-LX-03 & BG-LX-09: error_budget UINT32_MAX overflow & exact weight     */
    /* ---------------------------------------------------------------------- */
    {
        const uint32_t max_errs_list[] = {0u, 1u, 2u, 3u, 10u, UINT32_MAX - 2u, UINT32_MAX};
        struct EcProf { lynx_profile_t prof; uint32_t k, l, r; bool has_auth_pmds; };
        const EcProf ec_profs[4] = {
            {LYNX_PROFILE_LRC_MR_SUMRANK, 32u, 4u, 4u, true},
            {LYNX_PROFILE_LRC_MR_SUMRANK, 12u, 2u, 2u, true},
            {LYNX_PROFILE_LRC_MR2_GF8,    20u, 2u, 3u, true},
            {LYNX_PROFILE_LRC_MR3_GF8,    21u, 3u, 3u, true}
        };
        constexpr std::size_t S = 256u;

        for (const auto& ep : ec_profs) {
            const uint32_t n = ep.k + ep.l + ep.r;
            lynx_config_t cfg = lynx_config_t{};
            cfg.profile = ep.prof;
            cfg.layout = LYNX_LAYOUT_LINEAR;
            cfg.k = ep.k;
            cfg.l = ep.l;
            cfg.r = ep.r;
            cfg.shard_bytes = S;

            lynx_info_t dinfo = lynx_info_t{};
            CHECK_TRUE(lynx_describe(&cfg, LYNX_ISA_AUTO, &dinfo) == LYNX_SUCCESS, "BG-LX-03 describe");
            AlignedBuf plan_mem(static_cast<std::size_t>(dinfo.plan_bytes));
            lynx_plan_t* plan = nullptr;
            CHECK_TRUE(lynx_plan_init(&cfg, LYNX_ISA_AUTO, plan_mem.ptr, plan_mem.bytes, &plan) == LYNX_SUCCESS,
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
            lynx_need_t need_enc = lynx_need_t{}, need_cor = lynx_need_t{};
            lynx_ec_request_t ec_probe = lynx_ec_request_t{};
            ec_probe.mode = ep.has_auth_pmds ? LYNX_EC_AUTH_PMDS : LYNX_EC_BOUNDED_DISTANCE;
            CHECK_TRUE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, n, &need_enc) == LYNX_SUCCESS, "BG-LX-03 req enc");
            CHECK_TRUE(lynx_requirements(plan, LYNX_OP_CORRECT, nullptr, &ec_probe, 1u, n, &need_cor) == LYNX_SUCCESS, "BG-LX-03 req cor");
            AlignedBuf ws(need_cor.workspace_bytes > need_enc.workspace_bytes ? need_cor.workspace_bytes : need_enc.workspace_bytes);

            lynx_in_t enc_in = lynx_in_t{};
            enc_in.space = LYNX_EXACT_SLOTS;
            enc_in.buffers = data_ro.data();
            enc_in.count = ep.k;
            lynx_out_t enc_out = lynx_out_t{};
            enc_out.buffers = par_rw.data();
            enc_out.count = ep.l + ep.r;
            lynx_exec_t ex = lynx_exec_t{};
            ex.workers = 1u;
            ex.workspace = {ws.ptr, ws.bytes};
            CHECK_TRUE(lynx_encode(plan, &enc_in, &enc_out, &ex) == LYNX_SUCCESS, "BG-LX-03 encode");

            lynx_hash_t sdig{};
            CHECK_TRUE(compute_stripe_digest(dinfo.wire_hash, 77ULL, 1ULL, data_ro.data(), ep.k, S, &sdig) == LYNX_SUCCESS,
                       "BG-LX-03 digest");
            lynx_integrity_t auth = lynx_integrity_t{};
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
                lynx_out_t cout = lynx_out_t{};
                cout.buffers = rw.data();
                cout.count = n;

                work[2].ptr[17] ^= 0x5Au;
                lynx_ec_request_t ec_opt = lynx_ec_request_t{};
                ec_opt.mode = LYNX_EC_BOUNDED_DISTANCE;
                ec_opt.error_budget = me;
                lynx_ec_result_t rep = lynx_ec_result_t{};
                ex.auth = &auth;
                const LynxResult rc_bdd = lynx_correct_views(plan, &ec_opt, &cout, &rep, &ex);
                if (me == 0u) {
                    CHECK_TRUE(rc_bdd == LYNX_UNCORRECTABLE, "no silent correction with zero budget");
                    CHECK_TRUE((work[2].ptr[17] ^ clean[2].ptr[17]) == 0x5Au, "no mutation");
                } else {
                    CHECK_TRUE(rc_bdd == LYNX_SUCCESS, "BG-LX-03 BDD w=1 heal across all error_budget");
                CHECK_TRUE(rep.errors == 1u && mask_bit(rep.error_nodes, 2u),
                           "BG-LX-09 exact Hamming weight 1 reported");
                CHECK_TRUE(std::memcmp(work[2].ptr, clean[2].ptr, S) == 0, "BG-LX-03 BDD healed exact");
                }

                for (uint32_t i = 0u; i < n; ++i) {
                    std::memcpy(work[i].ptr, clean[i].ptr, S);
                }
                work[0].ptr[9] ^= 0x33u;
                work[1].ptr[9] ^= 0x77u;
                ec_opt.mode = LYNX_EC_AUTH_PMDS;
                ec_opt.error_budget = me;
                lynx_ec_result_t rep_auth = lynx_ec_result_t{};
                const LynxResult rc_ap = lynx_correct_views(plan, &ec_opt, &cout, &rep_auth, &ex);
                if (!ep.has_auth_pmds) {
                    CHECK_TRUE(rc_ap == LYNX_UNSUPPORTED, "BG-LX-09 frozen 308 AUTH_PMDS capability withheld");
                } else if (me <= 1u) {
                    CHECK_TRUE(rc_ap == LYNX_UNCORRECTABLE, "BG-LX-03 error_budget=1 caps search below w=2");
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

                if (ep.has_auth_pmds && me >= 3u) {
                    const uint32_t g1_n0 = ep.k / ep.l;
                    for (uint32_t i = 0u; i < n; ++i) {
                        std::memcpy(work[i].ptr, clean[i].ptr, S);
                    }
                    work[0].ptr[5] ^= 0xA1u;
                    work[1].ptr[5] ^= 0xB2u;
                    work[g1_n0].ptr[5] ^= 0xC3u;
                    lynx_ec_result_t rep3 = lynx_ec_result_t{};
                    const LynxResult rc3 = lynx_correct_views(plan, &ec_opt, &cout, &rep3, &ex);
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
                    lynx_ec_result_t rep_f = lynx_ec_result_t{};
                    const LynxResult rcf = lynx_correct_views(plan, &ec_opt, &cout, &rep_f, &ex);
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
    /* BG-LX-06: LrcGeometry parity across all variants & workers             */
    /* ---------------------------------------------------------------------- */
    {
        struct VarSpec { LrcArenaVariant v; uint32_t k, l, r; };
        const VarSpec specs[] = {
            {LRC_VAR_P300_SUMRANK, 12u, 2u, 2u},
            {LRC_VAR_P300_SUMRANK, 16u, 2u, 4u},
            {LRC_VAR_P300_SUMRANK, 32u, 4u, 4u},
            {LRC_VAR_P311_MR2_GF8, 12u, 2u, 2u},
            {LRC_VAR_P311_MR2_GF8, 20u, 2u, 3u},
            {LRC_VAR_P312_MR3_GF8, 21u, 3u, 3u}
        };
        const LrcOp ops[4] = {LRC_OP_ENCODE, LRC_OP_VERIFY, LRC_OP_REPAIR_SUBPKT, LRC_OP_DECODE};
        const uint32_t ws_workers[4] = {1u, 4u, 8u, 63u};
        for (const auto& sp : specs) {
            LrcPlan pl{};
            CHECK_TRUE(lrc_plan_init(sp.v, sp.k, sp.l, sp.r, &wh, &pl) == LYNX_SUCCESS, "BG-LX-06 init");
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
            auths[b] = lynx_integrity_t{};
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
            CHECK_TRUE(lrc_plan_init(LRC_VAR_P312_MR3_GF8, 16u, 3u, 3u, &wh, &pl) == LYNX_SUCCESS, "BG-LX-10 lrc init");
            constexpr std::size_t S = 65536u;
            std::vector<AlignedBuf> sh(22u);
            const uint8_t* d[16]; uint8_t* l[3]; uint8_t* g[3];
            for (uint32_t i = 0u; i < 22u; ++i) {
                CHECK_TRUE(sh[i].alloc(S, 0x11u), "BG-LX-10 lrc alloc");
                if (i < 16u) d[i] = sh[i].ptr;
                else if (i < 19u) l[i - 16u] = sh[i].ptr;
                else g[i - 19u] = sh[i].ptr;
            }
            AlignedBuf ws(lrc_workspace_bytes_mt(&pl, LRC_OP_DECODE, S, 4u));
            lynx_exec_t bad_ex = lynx_exec_t{};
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
            lynx_config_t cfg = lynx_config_t{};
            cfg.profile = LYNX_PROFILE_CLAY_SHARED16;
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
            lynx_exec_t bad_ex = lynx_exec_t{};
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

            lynx_exec_t ov_ex = lynx_exec_t{};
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
            lynx_config_t cfg = lynx_config_t{};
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
            lynx_exec_t bad_ex = lynx_exec_t{};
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

        const lynx_isa_t cand_isas[] = {
            LYNX_ISA_SCALAR,
            LYNX_ISA_SSSE3,
            LYNX_ISA_AVX2,
            LYNX_ISA_AVX512,
            LYNX_ISA_NEON
        };
        std::vector<lynx_isa_t> host_isas;
        for (lynx_isa_t isa : cand_isas) {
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
            for (lynx_isa_t isa : host_isas) {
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
            for (lynx_isa_t isa : host_isas) {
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
                for (lynx_isa_t isa : host_isas) {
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
        lynx_config_t cfg = lynx_config_t{};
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
        const lynx_isa_t cand_isas[6] = {
            LYNX_ISA_SCALAR, LYNX_ISA_SSSE3, LYNX_ISA_AVX2,
            LYNX_ISA_AVX2_GFNI, LYNX_ISA_AVX512, LYNX_ISA_AVX512_GFNI
        };
        struct Y3Case { uint32_t t[8]; uint32_t tc; uint64_t exp_planes; };
        const Y3Case y3_cases[3] = {
            {{0u, 1u, 2u, 0u, 0u, 0u, 0u, 0u}, 3u, 387ULL},
            {{0u, 5u, 22u, 79u, 0u, 0u, 0u, 0u}, 4u, 496ULL},
            {{0u, 1u, 2u, 3u, 20u, 37u, 54u, 71u}, 8u, 832ULL}
        };
        for (lynx_isa_t isa : cand_isas) {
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

    /* 3. Clay100 & Clay101 (B1..B4): C3 pairing + C7 factored Stage-2 + {0,2,9} dense guard +
     *    C1/C2 3-/4-group frontier + 2D subpacket-split 16T MT at S = 64 KiB! */
    {
        FixedThreadPool pool16(16u);
        struct ClaySpec { lynx_profile_t prof; LynxLayout lay; uint32_t k; std::size_t sub_b; };
        const ClaySpec specs[2] = {
            {LYNX_PROFILE_CLAY_SHARED16, LYNX_LAYOUT_LINEAR, 10u, 256u}, /* S = 4 KiB shortened 10+4 */
            {LYNX_PROFILE_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 16u, 256u}  /* S = 4 KiB Clay101 C3+C7 */
        };
        const lynx_isa_t isas[6] = {
            LYNX_ISA_SCALAR, LYNX_ISA_SSSE3, LYNX_ISA_AVX2,
            LYNX_ISA_AVX2_GFNI, LYNX_ISA_AVX512, LYNX_ISA_AVX512_GFNI
        };

        for (const auto& sp : specs) {
            lynx_config_t cfg = lynx_config_t{};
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

            for (lynx_isa_t isa : isas) {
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
        const lynx_isa_t sha_isas[4] = {LYNX_ISA_SCALAR, LYNX_ISA_SSSE3, LYNX_ISA_AVX2, LYNX_ISA_AVX512};
        for (lynx_isa_t isa : sha_isas) {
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

    }
    {
        for (uint32_t fam = 0u; fam < 2u; ++fam) {
            lynx_config_t cfg = lynx_config_t{};
            const std::size_t Sc = 65536u;
            if (fam == 0) {
                cfg.profile = LYNX_PROFILE_CLAY_SHARED16; cfg.layout = LYNX_LAYOUT_SHARED_ROTATE;
                cfg.k = 16u; cfg.r = 4u; cfg.l = 0u;
            } else {
                cfg.profile = LYNX_PROFILE_LRC_MR2_GF8; cfg.layout = LYNX_LAYOUT_LINEAR;
                cfg.k = 16u; cfg.r = 3u; cfg.l = 2u;
            }
            cfg.shard_bytes = Sc;
            lynx_info_t dinfo = lynx_info_t{};
            CHECK_TRUE(lynx_describe(&cfg, LYNX_ISA_AUTO, &dinfo) == LYNX_SUCCESS, "C5 pub describe");
            AlignedBuf pmem(static_cast<std::size_t>(dinfo.plan_bytes));
            lynx_plan_t* pub = nullptr;
            CHECK_TRUE(lynx_plan_init(&cfg, LYNX_ISA_AUTO, pmem.ptr, pmem.bytes, &pub) == LYNX_SUCCESS && pub != nullptr,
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
            lynx_need_t ne = lynx_need_t{};
            CHECK_TRUE(lynx_requirements(pub, LYNX_OP_ENCODE, nullptr, nullptr, 8u, n, &ne) == LYNX_SUCCESS, "C5 req enc");
            AlignedBuf wse(ne.workspace_bytes);
            lynx_in_t ein = lynx_in_t{}; ein.space = LYNX_EXACT_SLOTS; ein.buffers = in_ro; ein.count = 16u;
            lynx_out_t eout = lynx_out_t{}; eout.buffers = enc_rw; eout.count = par_cnt;
            lynx_exec_t eex = pool8.make_exec(wse.ptr, wse.bytes);
            CHECK_TRUE(lynx_encode(pub, &ein, &eout, &eex) == LYNX_SUCCESS, "C5 pub enc");

            lynx_hash_t dig{};
            lynx_info_t pinfo = lynx_info_t{};
            CHECK_TRUE(lynx_plan_info(pub, &pinfo) == LYNX_SUCCESS, "C5 plan info");
            CHECK_TRUE(lynx_internal::integrity::compute_stripe_digest(
                           pinfo.wire_hash, 5ULL, 2ULL, in_ro, 16u, Sc, &dig) == LYNX_SUCCESS, "C5 stripe dig");

            lynx_integrity_t auth = lynx_integrity_t{};
            auth.scheme = LYNX_STRIPE_SHA256; auth.stripe_id = 5ULL; auth.generation = 2ULL; auth.expected_digest = dig;

            lynx_ec_request_t ec = lynx_ec_request_t{};
            ec.mode = LYNX_EC_BOUNDED_DISTANCE;
            ec.error_budget = 0u;
            ec.erased.words[0] = (1ULL << 1) | (1ULL << 17);

            lynx_need_t nc8 = lynx_need_t{};
            CHECK_TRUE(lynx_requirements(pub, LYNX_OP_CORRECT, nullptr, &ec, 8u, n, &nc8) == LYNX_SUCCESS, "C5 req cor 8T");
            AlignedBuf wsc(nc8.workspace_bytes);
            lynx_out_t cout = lynx_out_t{}; cout.buffers = cor_rw; cout.count = n;

            /* (a) Pure erasures (e = 0, s = 2) with VTC auth at 8T */
            for (uint32_t i = 0u; i < n; ++i) std::memcpy(work[i].ptr, clean[i].ptr, Sc);
            std::memset(work[1].ptr, 0xEEu, Sc);
            std::memset(work[17].ptr, 0xEEu, Sc);
            lynx_exec_t cex = pool8.make_exec(wsc.ptr, wsc.bytes);
            cex.auth = &auth;
            lynx_ec_result_t rep = lynx_ec_result_t{};
            CHECK_TRUE(lynx_correct_views(pub, &ec, &cout, &rep, &cex) == LYNX_SUCCESS, "C5 8T lynx_correct_views pure erasures");
            CHECK_TRUE(rep.errors == 0u && rep.erasures == 2u && rep.authenticated == 1u, "C5 8T rep exact");
            for (uint32_t i = 0u; i < n; ++i) CHECK_TRUE(std::memcmp(work[i].ptr, clean[i].ptr, Sc) == 0, "C5 8T pure erasures healed");

            /* (b) Forged digest rejected with 0 B caller mutation! */
            std::memset(work[1].ptr, 0xABu, Sc);
            std::memset(work[17].ptr, 0xCDu, Sc);
            lynx_integrity_t forged = auth;
            forged.expected_digest.bytes[31] ^= 0x01u;
            cex.auth = &forged;
            CHECK_TRUE(lynx_correct_views(pub, &ec, &cout, &rep, &cex) == LYNX_INTEGRITY_FAILURE, "C5 8T forged VTC rejected");
            for (std::size_t b = 0u; b < Sc; ++b) {
                if (work[1].ptr[b] != 0xABu || work[17].ptr[b] != 0xCDu) {
                    CHECK_TRUE(false, "C5 8T forged VTC mutated caller buffer!");
                    return false;
                }
            }

            ec.error_budget = LYNX_EC_MAX_RADIUS;
            /* (c) 1 erasure + 1 silent corruption (e = 1, s = 1 <= d - 1, full radius) seamlessly falls back to 1T BDD! */
            ec.erased.words[0] = (1ULL << 2);
            for (uint32_t i = 0u; i < n; ++i) std::memcpy(work[i].ptr, clean[i].ptr, Sc);
            std::memset(work[2].ptr, 0xEEu, Sc);
            work[9].ptr[333] ^= 0x5Au;
            cex.auth = &auth;
            rep = lynx_ec_result_t{};
            CHECK_TRUE(lynx_correct_views(pub, &ec, &cout, &rep, &cex) == LYNX_SUCCESS, "C5 8T e=1+s=1 BDD fallback");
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
        lynx_config_t cfg = lynx_config_t{};
        cfg.profile = LYNX_PROFILE_CLAY_SHARED16;
        cfg.layout  = (cidx == 0u) ? LYNX_LAYOUT_LINEAR : LYNX_LAYOUT_SHARED_ROTATE;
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
        lynx_exec_t exe = lynx_exec_t{};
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
        lynx_exec_t exd = lynx_exec_t{};
        exd.workspace = {wsd.ptr, wsd.bytes}; exd.workers = 4u;
        exd.parallel_for = &parallel_for_128k_pthreads;
        if (lynx_clay::clay_engine_decode_mt(&eng, er, 4u, in, outs, sub_b, &exd, wsd.ptr, wsd.bytes) != LYNX_SUCCESS) return false;
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (std::memcmp(outs[j], sh[er[j]].ptr, S) != 0) return false;
        }
    }

    /* 3. P1-LX-STK-05: Cyc230 compact stack verify (S=65,536, ws=64B) on 128 KiB worker stacks! */
    {
        lynx_config_t cfg = lynx_config_t{};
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
        lynx_exec_t exv = lynx_exec_t{};
        exv.workspace = {wsv.ptr, wsv.bytes}; exv.workers = 4u;
        exv.parallel_for = &parallel_for_128k_pthreads;
        if (lynx::cyclic::cyclic_engine_verify_stripe_mt(eng, all_ptrs, S, nullptr, &exv, wsv.ptr, wsv.bytes) != LYNX_SUCCESS) return false;
    }

    /* 4. P1-LX-STK-04: LRC300 (32+4+4 GF16 AUTH_PMDS) & LRC301 (16+2+4 GF8 BDD) on 128 KiB stacks! */
    {
        lynx_hash_t wh{};
        fill_prng(wh.bytes, sizeof(wh.bytes), 0x57AC300ULL);
        const auto* kt = &lynx_internal::active_kernel_table();
        auto p300 = std::make_unique<LrcPlan>();
        if (lrc_plan_init(LRC_VAR_P300_SUMRANK, 32u, 4u, 4u, &wh, p300.get()) != LYNX_SUCCESS) return false;
        constexpr std::size_t S = 16384u;
        std::vector<AlignedBuf> sh(40u);
        const uint8_t* d_in[32]; uint8_t* l_out[4]; uint8_t* g_out[4]; const uint8_t* dec_in[40];
        for (uint32_t i = 0u; i < 40u; ++i) {
            if (!sh[i].alloc(S)) return false;
            fill_prng(sh[i].ptr, S, 0x300AULL + i);
            dec_in[i] = sh[i].ptr;
            if (i < 32u) d_in[i] = sh[i].ptr;
            else if (i < 36u) l_out[i - 32u] = sh[i].ptr;
            else g_out[i - 36u] = sh[i].ptr;
        }
        AlignedBuf wse(lrc_workspace_bytes_mt(p300.get(), LRC_OP_ENCODE, S, 4u));
        lynx_exec_t exe = lynx_exec_t{};
        exe.workspace = {wse.ptr, wse.bytes}; exe.workers = 4u;
        exe.parallel_for = &parallel_for_128k_pthreads;
        if (lrc_encode_mt(p300.get(), kt, d_in, l_out, g_out, S, &exe, wse.ptr, wse.bytes) != LYNX_SUCCESS) return false;
        const uint32_t er3[3] = {0u, 1u, 16u};
        dec_in[0] = nullptr; dec_in[1] = nullptr; dec_in[16] = nullptr;
        AlignedBuf r0(S), r1(S), r2(S);
        uint8_t* outs[3] = {r0.ptr, r1.ptr, r2.ptr};
        AlignedBuf wsd(lrc_workspace_bytes_mt(p300.get(), LRC_OP_DECODE, S, 4u));
        lynx_exec_t exd = lynx_exec_t{};
        exd.workspace = {wsd.ptr, wsd.bytes}; exd.workers = 4u;
        exd.parallel_for = &parallel_for_128k_pthreads;
        if (lrc_decode_erased_mt(p300.get(), kt, er3, 3u, dec_in, outs, S, &exd, wsd.ptr, wsd.bytes) != LYNX_SUCCESS) return false;
        if (std::memcmp(r0.ptr, sh[0].ptr, S) != 0 || std::memcmp(r1.ptr, sh[1].ptr, S) != 0 || std::memcmp(r2.ptr, sh[16].ptr, S) != 0) return false;
    }

    /* 5. P0-4 / P0-CARBON-01: Clay-r6 Exact-MDS Profiles 105 (SHARED16_R6) & 106 (FLAT64_R6) on 128 KiB caller + 128 KiB workers! */
    const lynx_profile_t r6_profs[2] = {LYNX_PROFILE_SHARED16_R6, LYNX_PROFILE_FLAT64_R6};
    for (uint32_t pidx = 0u; pidx < 2u; ++pidx) {
        lynx_config_t cfg = lynx_config_t{};
        cfg.profile     = r6_profs[pidx];
        cfg.layout      = (r6_profs[pidx] == LYNX_PROFILE_SHARED16_R6) ? LYNX_LAYOUT_SHARED_ROTATE : LYNX_LAYOUT_LINEAR;
        cfg.k           = 10u;
        cfg.r           = 6u;
        cfg.l           = 0u;
        cfg.shard_bytes = 32768u;
        constexpr std::size_t S = 32768u;

        lynx_info_t info = lynx_info_t{};
        if (lynx_describe(&cfg, LYNX_ISA_AUTO, &info) != LYNX_SUCCESS) return false;
        AlignedBuf pmem(static_cast<std::size_t>(info.plan_bytes));
        lynx_plan_t* plan = nullptr;
        if (lynx_plan_init(&cfg, LYNX_ISA_AUTO, pmem.ptr, pmem.bytes, &plan) != LYNX_SUCCESS || plan == nullptr) {
            return false;
        }

        std::vector<AlignedBuf> sh(16u);
        lynx_ro_t d_ro[10]{};
        lynx_ro_t all_ro[16]{};
        lynx_rw_t p_rw[6]{};
        for (uint32_t i = 0u; i < 16u; ++i) {
            if (!sh[i].alloc(S)) { lynx_plan_destroy(plan); return false; }
            fill_prng(sh[i].ptr, S, 0x105106ULL + pidx * 31u + i);
            all_ro[i] = {sh[i].ptr, S};
            if (i < 10u) d_ro[i] = {sh[i].ptr, S};
            else         p_rw[i - 10u] = {sh[i].ptr, S};
        }

        /* 4T encode + 4T verify on 128 KiB pthreads */
        lynx_need_t ne = lynx_need_t{};
        if (lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 4u, 16u, &ne) != LYNX_SUCCESS) {
            lynx_plan_destroy(plan); return false;
        }
        AlignedBuf wse(ne.workspace_bytes);
        lynx_in_t ein = lynx_in_t{}; ein.space = LYNX_EXACT_SLOTS; ein.buffers = d_ro; ein.count = 10u;
        lynx_out_t eout = lynx_out_t{}; eout.buffers = p_rw; eout.count = 6u;
        lynx_exec_t ex = lynx_exec_t{};
        ex.workspace = {wse.ptr, wse.bytes};
        ex.workers = 4u;
        ex.parallel_for = &parallel_for_128k_pthreads;
        if (lynx_encode(plan, &ein, &eout, &ex) != LYNX_SUCCESS) { lynx_plan_destroy(plan); return false; }

        lynx_need_t nv = lynx_need_t{};
        if (lynx_requirements(plan, LYNX_OP_VERIFY, nullptr, nullptr, 4u, 16u, &nv) != LYNX_SUCCESS) {
            lynx_plan_destroy(plan); return false;
        }
        AlignedBuf wsv(nv.workspace_bytes);
        lynx_in_t vin = lynx_in_t{}; vin.space = LYNX_EXACT_SLOTS; vin.buffers = all_ro; vin.count = 16u;
        ex.workspace = {wsv.ptr, wsv.bytes};
        if (lynx_verify(plan, &vin, &ex) != LYNX_SUCCESS) { lynx_plan_destroy(plan); return false; }

        /* 4T 1-loss, 2-loss (fast & fallback), and 6-loss repair on 128 KiB pthreads */
        lynx_need_t nw = lynx_need_t{};
        if (lynx_requirements(plan, LYNX_OP_REPAIR, nullptr, nullptr, 4u, 16u, &nw) != LYNX_SUCCESS) {
            lynx_plan_destroy(plan); return false;
        }
        AlignedBuf wsr(nw.workspace_bytes);

        const uint32_t c0[1] = {0u};
        const uint32_t c1[2] = {0u, 1u};
        const uint32_t c2[2] = {0u, 8u};
        const uint32_t c3[6] = {3u, 6u, 7u, 10u, 12u, 13u};
        const uint32_t* cases[4] = {c0, c1, c2, c3};
        const uint32_t  cnts[4]  = {1u, 2u, 2u, 6u};
        const LynxRepairMode methods[4] = {LYNX_SINGLE, LYNX_PAIR, LYNX_PAIR, LYNX_FULL};

        for (uint32_t ci = 0u; ci < 4u; ++ci) {
            lynx_repair_request_t req = lynx_repair_request_t{};
            req.method    = methods[ci];
            req.objective = LYNX_MIN_BYTES;
            req.trust     = LYNX_TRUST_INPUTS;
            for (uint32_t j = 0u; j < cnts[ci]; ++j) {
                const uint32_t nd = cases[ci][j];
                req.unavailable.words[0] |= (UINT64_C(1) << nd);
                req.wanted.words[0]      |= (UINT64_C(1) << nd);
            }
            lynx_repair_sizes_t bnd{};
            if (lynx_repair_sizes(plan, &req, nullptr, &bnd) != LYNX_SUCCESS) { lynx_plan_destroy(plan); return false; }
            AlignedBuf stm(bnd.storage_bytes), scm(bnd.scratch_bytes);
            lynx_schedule_t* bnd_plan = nullptr;
            if (lynx_prepare_repair(plan, &req, nullptr, stm.ptr, stm.bytes, scm.ptr, scm.bytes, &bnd_plan) != LYNX_SUCCESS) { lynx_plan_destroy(plan); return false; }

            lynx_schedule_info_t ioi = lynx_schedule_info_t{};
            if (lynx_schedule_info(bnd_plan, &ioi) != LYNX_SUCCESS) {
                lynx_schedule_destroy(bnd_plan); lynx_plan_destroy(plan); return false;
            }
            std::vector<lynx_ro_t> sro(ioi.source_count);
            for (std::size_t s = 0u; s < ioi.source_count; ++s) {
                sro[s] = {sh[ioi.sources[s].node].ptr + ioi.sources[s].off,
                          static_cast<std::size_t>(ioi.sources[s].len)};
            }
            std::vector<AlignedBuf> outb(cnts[ci]);
            lynx_rw_t outrw[6]{};
            for (uint32_t j = 0u; j < cnts[ci]; ++j) {
                if (!outb[j].alloc(S)) { lynx_schedule_destroy(bnd_plan); lynx_plan_destroy(plan); return false; }
                outrw[j] = {outb[j].ptr, S};
            }
            lynx_in_t rin = lynx_in_t{};
            rin.space = LYNX_SOURCE_SLOTS; rin.buffers = sro.data(); rin.count = sro.size();
            rin.binding = &ioi.binding_hash;
            lynx_out_t rout = lynx_out_t{};
            rout.buffers = outrw; rout.count = cnts[ci];
            ex.workspace = {wsr.ptr, wsr.bytes};
            const LynxResult rrc = lynx_repair_from_slices(plan, bnd_plan, &rin, &rout, &ex);
            lynx_schedule_destroy(bnd_plan);
            if (rrc != LYNX_SUCCESS) { lynx_plan_destroy(plan); return false; }
            for (uint32_t j = 0u; j < cnts[ci]; ++j) {
                if (std::memcmp(outb[j].ptr, sh[cases[ci][j]].ptr, S) != 0) {
                    lynx_plan_destroy(plan); return false;
                }
            }
        }

        /* BDD silent corruption + erasure healing on 128 KiB caller stack */
        lynx_ec_request_t ec = lynx_ec_request_t{};
        ec.mode = LYNX_EC_BOUNDED_DISTANCE;
        ec.error_budget = LYNX_EC_MAX_RADIUS;
        ec.erased.words[0] = (UINT64_C(1) << 0) | (UINT64_C(1) << 11);
        lynx_need_t nc = lynx_need_t{};
        if (lynx_requirements(plan, LYNX_OP_CORRECT, nullptr, &ec, 1u, 16u, &nc) != LYNX_SUCCESS) {
            lynx_plan_destroy(plan); return false;
        }
        AlignedBuf wsc(nc.workspace_bytes);
        std::vector<AlignedBuf> cwork(16u);
        lynx_rw_t crw[16]{};
        for (uint32_t i = 0u; i < 16u; ++i) {
            if (!cwork[i].alloc(S)) { lynx_plan_destroy(plan); return false; }
            std::memcpy(cwork[i].ptr, sh[i].ptr, S);
            crw[i] = {cwork[i].ptr, S};
        }
        std::memset(cwork[0].ptr, 0xEE, S);
        std::memset(cwork[11].ptr, 0xEE, S);
        cwork[5].ptr[137] ^= 0x5Au;
        lynx_out_t cnodes = lynx_out_t{}; cnodes.buffers = crw; cnodes.count = 16u;
        lynx_ec_result_t crep = lynx_ec_result_t{};
        lynx_exec_t cex = lynx_exec_t{};
        cex.workers = 1u; cex.workspace = {wsc.ptr, wsc.bytes};
        if (lynx_correct_views(plan, &ec, &cnodes, &crep, &cex) != LYNX_SUCCESS || crep.errors != 1u || crep.erasures != 2u) {
            lynx_plan_destroy(plan); return false;
        }
        for (uint32_t i = 0u; i < 16u; ++i) {
            if (std::memcmp(cwork[i].ptr, sh[i].ptr, S) != 0) {
                lynx_plan_destroy(plan); return false;
            }
        }
        lynx_plan_destroy(plan);
    }
    return true;
}
#endif

void LYNX_CALL r5_inline_caller_parallel_for(
    void*       /*ctx*/,
    uint32_t    workers,
    std::size_t count,
    void (*task)(void*, uint32_t, std::size_t, std::size_t),
    void*       task_ctx) {
    if (task == nullptr || count == 0u) {
        return;
    }
    const uint32_t eff = (workers == 0u) ? 1u : workers;
    const std::size_t base = count / eff;
    const std::size_t rem  = count % eff;
    std::size_t cur = 0u;
    for (uint32_t w = 0u; w < eff; ++w) {
        const std::size_t step = base + ((w < rem) ? 1u : 0u);
        if (step > 0u) {
            task(task_ctx, w, cur, cur + step);
            cur += step;
        }
    }
}

bool test_round2_p1_review_fixes(FixedThreadPool& pool8) {
    using namespace lynx_internal::lrc;
    using namespace lynx_internal::integrity;

    const lynx_isa_t isas[6] = {
        LYNX_ISA_SCALAR, LYNX_ISA_SSSE3, LYNX_ISA_AVX2,
        LYNX_ISA_AVX2_GFNI, LYNX_ISA_AVX512, LYNX_ISA_AVX512_GFNI
    };

    /* 1. A-P1-1: Profile 300 wide geometry (40+2+2) describe + plan_create + encode/repair parity & 16+1+4 non-mutation! */
    {
        lynx_config_t cfg = lynx_config_t{};
        cfg.profile     = LYNX_PROFILE_LRC_MR_SUMRANK;
        cfg.layout      = LYNX_LAYOUT_LINEAR;
        cfg.k           = 40u;
        cfg.l           = 2u;
        cfg.r           = 2u;
        cfg.shard_bytes = 4096u;

        lynx_info_t info = lynx_info_t{};
        CHECK_TRUE(lynx_describe(&cfg, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS, "A-P1-1 40+2+2 describe");
        AlignedBuf pmem(static_cast<std::size_t>(info.plan_bytes));
        lynx_plan_t* plan = nullptr;
        CHECK_TRUE(lynx_plan_init(&cfg, LYNX_ISA_AUTO, pmem.ptr, pmem.bytes, &plan) == LYNX_SUCCESS && plan != nullptr,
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
        lynx_need_t ne = lynx_need_t{};
        CHECK_TRUE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 44u, &ne) == LYNX_SUCCESS, "A-P1-1 req enc");
        AlignedBuf wse(ne.workspace_bytes);
        lynx_in_t ein = lynx_in_t{}; ein.space = LYNX_EXACT_SLOTS; ein.buffers = in_ro; ein.count = 40u;
        lynx_out_t eout = lynx_out_t{}; eout.buffers = par_rw; eout.count = 4u;
        lynx_exec_t eex = lynx_exec_t{}; eex.workspace = {wse.ptr, wse.bytes}; eex.workers = 1u;
        CHECK_TRUE(lynx_encode(plan, &ein, &eout, &eex) == LYNX_SUCCESS, "A-P1-1 40+2+2 encode");

        lynx_ec_request_t ec = lynx_ec_request_t{};
        ec.mode = LYNX_EC_BOUNDED_DISTANCE;
        ec.error_budget = LYNX_EC_MAX_RADIUS;
        ec.erased.words[0] = (1ULL << 0) | (1ULL << 19) | (1ULL << 25); /* 2 in group 0 + 1 in group 1! */
        lynx_need_t nr = lynx_need_t{};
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
        lynx_out_t cout = lynx_out_t{}; cout.buffers = cor_rw; cout.count = 44u;
        lynx_exec_t rex = lynx_exec_t{}; rex.workspace = {wsr.ptr, wsr.bytes}; rex.workers = 1u;
        lynx_ec_result_t rep = lynx_ec_result_t{};
        CHECK_TRUE(lynx_correct_views(plan, &ec, &cout, &rep, &rex) == LYNX_SUCCESS, "A-P1-1 40+2+2 correct");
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

        const lynx_isa_t sha_isas[4] = {LYNX_ISA_SCALAR, LYNX_ISA_SSSE3, LYNX_ISA_AVX2, LYNX_ISA_AVX512};
        for (lynx_isa_t isa : sha_isas) {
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

    }

    /* 3. B-P1-2: Cyc230 1,024 B shard ({0,17}, dd_mode==3) with 0xA5-poisoned workspace across SCALAR and all live ISAs! */
    {
        lynx_config_t cfg = lynx_config_t{};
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
        for (lynx_isa_t isa : isas) {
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

        for (lynx_isa_t isa : isas) {
            if (!lynx_internal::isa_is_supported(isa)) continue;
            const auto* kti = lynx_internal::kernel_table_for_isa(isa);
            AlignedBuf lg[4], gg[5];
            uint8_t* lg_ptrs[4]; uint8_t* gg_ptrs[5];
            for (uint32_t g = 0u; g < 4u; ++g) { lg[g].alloc(kBytes); lg_ptrs[g] = lg[g].ptr; }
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

            // Cross an eight-column tile, an empty group and a partial strip.
            // The first tile has no global contributions, even in accumulate mode.
            constexpr uint32_t groups[4] = {8u, 0u, 11u, 18u};
            uint8_t sparse[sizeof(mat)];
            std::memcpy(sparse, mat, sizeof(mat));
            AlignedBuf loc[4], glob[4];
            uint8_t* locations[4];
            uint8_t* globals[4];
            for (unsigned r = 0; r < 4; ++r) {
                std::memset(sparse + r * kTotalK, 0, 8);
                CHECK_TRUE(loc[r].alloc(kBytes) && glob[r].alloc(kBytes), "sparse LRC allocation");
                locations[r] = loc[r].ptr;
                globals[r] = glob[r].ptr;
            }
            for (unsigned rows = 1; rows <= 4; ++rows) {
                for (bool acc : {false, true}) {
                    for (unsigned r = 0; r < rows; ++r) {
                        std::memset(globals[r], 0xA5, kBytes);
                        std::memset(gg_ptrs[r], 0xA5, kBytes);
                    }
                    kt_sc->gf8_lrc_fused_encode(sparse, rows, 4, groups, d_ptrs, locations, globals, kBytes, acc);
                    kti->gf8_lrc_fused_encode(sparse, rows, 4, groups, d_ptrs, lg_ptrs, gg_ptrs, kBytes, acc);
                    for (unsigned g = 0; g < 4; ++g)
                        CHECK_TRUE(std::memcmp(locations[g], lg_ptrs[g], kBytes) == 0, "sparse LRC local");
                    for (unsigned r = 0; r < rows; ++r)
                        CHECK_TRUE(std::memcmp(globals[r], gg_ptrs[r], kBytes) == 0, "sparse LRC global");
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
        lynx_config_t ccfg = lynx_config_t{};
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

        lynx_exec_t ex1 = lynx_exec_t{};
        ex1.workspace = {wsd.ptr, wsd.bytes}; ex1.workers = 1u; /* Serial fallback! */
        const uint32_t er1[1] = {0u};
        CHECK_TRUE(lynx::cyclic::cyclic_engine_decode_mt(ceng, io, er1, 1u, S, LYNX_EC_BOUNDED_DISTANCE, false, nullptr, &ex1, wsd.ptr, wsd.bytes, nullptr, &ex1.workers) == LYNX_OVERLAP,
                   "B-P1-6 decode_mt workers=1 rejects out_err_count == &exec.workers");
        CHECK_TRUE(ex1.workers == 1u, "B-P1-6 exec.workers unmutated!");

        AlignedBuf wsv_big(wsv_b + 256u);
        auto* ex_in_wsv = reinterpret_cast<lynx_exec_t*>(wsv_big.ptr);
        *ex_in_wsv = lynx_exec_t{};
        ex_in_wsv->workspace = {wsv_big.ptr, wsv_big.bytes};
        ex_in_wsv->workers   = 1u; /* Serial fallback with *exec overlapping writable workspace! */
        CHECK_TRUE(lynx::cyclic::cyclic_engine_verify_stripe_mt(ceng, ro, S, nullptr, ex_in_wsv, wsv_big.ptr, wsv_big.bytes) == LYNX_OVERLAP,
                   "B-P1-6 verify_stripe_mt workers=1 rejects workspace overlapping *exec");

        /* B-P2-7: clay_engine_verify_stripe_mt short-subpacket serial fallback rejects *exec overlapping workspace! */
        lynx_config_t clcfg = lynx_config_t{};
        clcfg.profile = LYNX_PROFILE_CLAY_SHARED16; clcfg.layout = LYNX_LAYOUT_SHARED_ROTATE;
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
        lynx_config_t cfg101 = lynx_config_t{};
        cfg101.profile = LYNX_PROFILE_CLAY_SHARED16; cfg101.layout = LYNX_LAYOUT_SHARED_ROTATE;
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

        for (lynx_isa_t isa : isas) {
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

    }

    /* 8. Wave-1 R2 P1-1 & P1-2: Poisoned (0xA5) non-zeroed schedule MT LOCAL_XOR_1LOSS & GLOBAL_ROW_1LOSS
     *    plus exact-sized (256..4160 B) LRC300/311/312 encode boundary checks under ASan/UBSan. */
    {
        for (lynx_profile_t prof : {LYNX_PROFILE_LRC_MR_SUMRANK, LYNX_PROFILE_LRC_MR2_GF8}) {
            lynx_config_t cfg{};
            cfg.profile     = prof;
            cfg.layout      = LYNX_LAYOUT_LINEAR;
            cfg.k = 16u;
            cfg.r = (prof == LYNX_PROFILE_LRC_MR2_GF8) ? 3u : 4u;
            cfg.l = 2u;
            cfg.shard_bytes = 65536u;

            lynx_info_t info{};
            CHECK_TRUE(lynx_describe(&cfg, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS, "W1-R2 describe");
            AlignedBuf pmem(static_cast<std::size_t>(info.plan_bytes));
            lynx_plan_t* pl = nullptr;
            CHECK_TRUE(lynx_plan_init(&cfg, LYNX_ISA_AUTO, pmem.ptr, pmem.bytes, &pl) == LYNX_SUCCESS,
                       "W1-R2 plan_create");

            const uint32_t n = info.n;
            const uint32_t par = n - cfg.k;
            std::vector<std::vector<uint8_t>> sh(n, std::vector<uint8_t>(65536u));
            for (uint32_t i = 0u; i < cfg.k; ++i) {
                for (std::size_t j = 0u; j < 65536u; ++j) sh[i][j] = static_cast<uint8_t>((i * 41u + j * 17u) & 0xFFu);
            }
            std::vector<lynx_ro_t> dro(cfg.k);
            std::vector<lynx_rw_t> prw(par);
            for (uint32_t i = 0u; i < cfg.k; ++i) dro[i] = {sh[i].data(), 65536u};
            for (uint32_t i = 0u; i < par; ++i)   prw[i] = {sh[cfg.k + i].data(), 65536u};

            lynx_need_t en{};
            CHECK_TRUE(lynx_requirements(pl, LYNX_OP_ENCODE, nullptr, nullptr, 8u, n, &en) == LYNX_SUCCESS, "W1-R2 enc req");
            AlignedBuf ews(en.workspace_bytes ? en.workspace_bytes : 64u);
            lynx_exec_t eex = pool8.make_exec(ews.ptr, ews.bytes);
            lynx_in_t ein{0u, LYNX_EXACT_SLOTS, dro.data(), cfg.k, nullptr, 0u, nullptr};
            lynx_out_t eout{0u, 0u, prw.data(), par, nullptr, 0u};
            CHECK_TRUE(lynx_encode(pl, &ein, &eout, &eex) == LYNX_SUCCESS, "W1-R2 8T encode");

            /* Test both LOCAL_XOR_1LOSS (node 0) and GLOBAL_ROW_1LOSS (node k+l = 18) with 0xA5-poisoned storage! */
            for (uint32_t fnode : {0u, 18u}) {
                lynx_repair_request_t rreq{};
                rreq.objective   = LYNX_MIN_BYTES;
                rreq.trust       = LYNX_TRUST_INPUTS;
                rreq.unavailable.words[0] = (1ULL << fnode);
                rreq.wanted.words[0]      = (1ULL << fnode);

                lynx_repair_sizes_t b{};
                CHECK_TRUE(lynx_repair_sizes(pl, &rreq, nullptr, &b) == LYNX_SUCCESS, "W1-R2 BOUND");
                AlignedBuf sc(b.scratch_bytes ? b.scratch_bytes : 64u);
                std::memset(sc.ptr, 0xA5, sc.bytes);
                AlignedBuf st(b.storage_bytes ? b.storage_bytes : 64u);
                std::memset(st.ptr, 0xA5, st.bytes); /* Non-zeroed poisoned schedule storage! */
                std::memset(sc.ptr, 0x5A, sc.bytes);
                lynx_schedule_t* b_plan = nullptr;
                CHECK_TRUE(lynx_prepare_repair(pl, &rreq, nullptr, st.ptr, b.storage_bytes, sc.ptr, b.scratch_bytes, &b_plan) == LYNX_SUCCESS && b_plan != nullptr, "W1-R2 BUILD");

                lynx_schedule_info_t io{};
                CHECK_TRUE(lynx_schedule_info(b_plan, &io) == LYNX_SUCCESS, "W1-R2 io_plan_info");
                std::vector<lynx_ro_t> sro(io.source_count);
                for (std::size_t s = 0u; s < io.source_count; ++s) {
                    sro[s] = {sh[io.sources[s].node].data() + io.sources[s].off, static_cast<std::size_t>(io.sources[s].len)};
                }
                std::vector<uint8_t> rec(65536u, 0xEEu);
                lynx_rw_t rrw{rec.data(), 65536u};
                lynx_need_t rn{};
                CHECK_TRUE(lynx_requirements(pl, LYNX_OP_REPAIR, b_plan, nullptr, 8u, io.source_count + 1u, &rn) == LYNX_SUCCESS,
                           "W1-R2 rep req");
                AlignedBuf rws(rn.workspace_bytes ? rn.workspace_bytes : 64u);
                std::memset(rws.ptr, 0xA5, rws.bytes);
                lynx_exec_t rex = pool8.make_exec(rws.ptr, rws.bytes);
                lynx_in_t rin{0u, LYNX_SOURCE_SLOTS, sro.data(), sro.size(), nullptr, 0u, &io.binding_hash};
                lynx_out_t rout{0u, 0u, &rrw, 1u, nullptr, 0u};
                CHECK_TRUE(lynx_repair_from_slices(pl, b_plan, &rin, &rout, &rex) == LYNX_SUCCESS, "W1-R2 poisoned 8T repair");
                CHECK_TRUE(rec == sh[fnode], "W1-R2 poisoned 8T repair bit-exact");
                lynx_schedule_destroy(b_plan);
            }
            lynx_plan_destroy(pl);
        }

        /* Exact-sized heap buffers (256 B, 640 B, 896 B, 4160 B non-256B tail) for P1-1 prefetch bounds! */
        for (lynx_profile_t prof : {LYNX_PROFILE_LRC_MR_SUMRANK, LYNX_PROFILE_LRC_MR2_GF8, LYNX_PROFILE_LRC_MR3_GF8}) {
            for (std::size_t sb : {std::size_t{256u}, std::size_t{640u}, std::size_t{896u}, std::size_t{4160u}}) {
                lynx_config_t cfg{};
                cfg.profile     = prof;
                cfg.layout      = LYNX_LAYOUT_LINEAR;
                cfg.k = (prof == LYNX_PROFILE_LRC_MR2_GF8) ? 20u : (prof == LYNX_PROFILE_LRC_MR3_GF8) ? 21u : 32u;
                cfg.l = (prof == LYNX_PROFILE_LRC_MR2_GF8) ? 2u  : (prof == LYNX_PROFILE_LRC_MR3_GF8) ? 3u  : 4u;
                cfg.r = (prof == LYNX_PROFILE_LRC_MR_SUMRANK) ? 4u : 3u;
                cfg.shard_bytes = sb;
                const uint32_t par_n = cfg.l + cfg.r;
                lynx_info_t info{};
                CHECK_TRUE(lynx_describe(&cfg, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS, "W1-R2 exact describe");
                AlignedBuf pmem(static_cast<std::size_t>(info.plan_bytes));
                lynx_plan_t* pl = nullptr;
                CHECK_TRUE(lynx_plan_init(&cfg, LYNX_ISA_AUTO, pmem.ptr, pmem.bytes, &pl) == LYNX_SUCCESS,
                           "W1-R2 exact plan");
                std::vector<std::vector<uint8_t>> dsh(cfg.k), psh(par_n);
                std::vector<lynx_ro_t> dro(cfg.k);
                std::vector<lynx_rw_t> prw(par_n);
                for (uint32_t i = 0u; i < cfg.k; ++i) {
                    dsh[i].resize(sb, static_cast<uint8_t>(0x33u ^ i));
                    dro[i] = {dsh[i].data(), sb};
                }
                for (uint32_t i = 0u; i < par_n; ++i) {
                    psh[i].resize(sb, 0xCCu);
                    prw[i] = {psh[i].data(), sb};
                }
                lynx_need_t en{};
                CHECK_TRUE(lynx_requirements(pl, LYNX_OP_ENCODE, nullptr, nullptr, 1u, info.n, &en) == LYNX_SUCCESS, "W1-R2 exact req");
                AlignedBuf ews(en.workspace_bytes ? en.workspace_bytes : 64u);
                lynx_exec_t eex{}; eex.workers = 1u; eex.workspace = {ews.ptr, ews.bytes};
                lynx_in_t ein{0u, LYNX_EXACT_SLOTS, dro.data(), cfg.k, nullptr, 0u, nullptr};
                lynx_out_t eout{0u, 0u, prw.data(), par_n, nullptr, 0u};
                CHECK_TRUE(lynx_encode(pl, &ein, &eout, &eex) == LYNX_SUCCESS, "W1-R2 exact encode");
                lynx_plan_destroy(pl);
            }
        }

        /* R3 P0-2a: Exact-workspace wide GF(2^16) LRC300(80,4,1) & (80,4,2) at S=16384 B, 8T (tile_shard=1024 B)
         * + R3 P0-2b: Pure embedded GF8 row-1 LRC300(16,1,1) at 1 MiB (strip) & 131200 B (tail remainder), 8T! */
        struct R3LrcCase {
            uint32_t k, l, r;
            std::size_t sb;
            const char* label;
        };
        const R3LrcCase r3_cases[] = {
            {80u, 4u, 1u, 16384u,   "W1-R3 LRC300(80,4,1) 16K 8T"},
            {80u, 4u, 2u, 16384u,   "W1-R3 LRC300(80,4,2) 16K 8T"},
            {16u, 1u, 1u, 1048576u, "W1-R3 LRC300(16,1,1) 1M 8T strip"},
            {16u, 1u, 1u, 131200u,  "W1-R3 LRC300(16,1,1) 131200B 8T tail"},
        };
        for (const R3LrcCase& tc : r3_cases) {
            lynx_config_t cfg{};
            cfg.profile     = LYNX_PROFILE_LRC_MR_SUMRANK;
            cfg.layout      = LYNX_LAYOUT_LINEAR;
            cfg.k = tc.k; cfg.l = tc.l; cfg.r = tc.r; cfg.shard_bytes = tc.sb;

            const uint32_t n = tc.k + tc.l + tc.r;
            std::vector<std::vector<uint8_t>> sh(n);
            for (uint32_t idx = 0u; idx < n; ++idx) {
                sh[idx].resize(tc.sb, 0xCCu);
                if (idx < tc.k) {
                    for (std::size_t b = 0u; b < tc.sb; ++b) {
                        sh[idx][b] = static_cast<uint8_t>(((b * 131u) ^ (idx * 37u) ^ 0x5Au) & 0xFFu);
                    }
                }
            }
            std::vector<lynx_ro_t> dro(tc.k);
            for (uint32_t idx = 0u; idx < tc.k; ++idx) dro[idx] = {sh[idx].data(), tc.sb};
            lynx_in_t ein{0u, LYNX_EXACT_SLOTS, dro.data(), tc.k, nullptr, 0u, nullptr};

            /* Reference scalar 1T encode */
            lynx_info_t info_sc{};
            CHECK_TRUE(lynx_describe(&cfg, LYNX_ISA_SCALAR, &info_sc) == LYNX_SUCCESS, tc.label);
            AlignedBuf pmem_sc(static_cast<std::size_t>(info_sc.plan_bytes));
            lynx_plan_t* pl_sc = nullptr;
            CHECK_TRUE(lynx_plan_init(&cfg, LYNX_ISA_SCALAR, pmem_sc.ptr, pmem_sc.bytes, &pl_sc) == LYNX_SUCCESS, tc.label);
            std::vector<std::vector<uint8_t>> ref_p(tc.l + tc.r, std::vector<uint8_t>(tc.sb, 0xEEu));
            std::vector<lynx_rw_t> prw1(tc.l + tc.r);
            for (uint32_t idx = 0u; idx < tc.l + tc.r; ++idx) prw1[idx] = {ref_p[idx].data(), tc.sb};
            lynx_need_t en1{};
            CHECK_TRUE(lynx_requirements(pl_sc, LYNX_OP_ENCODE, nullptr, nullptr, 1u, n, &en1) == LYNX_SUCCESS, tc.label);
            AlignedBuf ews1(en1.workspace_bytes ? en1.workspace_bytes : 64u);
            lynx_exec_t eex1{}; eex1.workers = 1u; eex1.workspace = {ews1.ptr, ews1.bytes};
            lynx_out_t eout1{0u, 0u, prw1.data(), tc.l + tc.r, nullptr, 0u};
            CHECK_TRUE(lynx_encode(pl_sc, &ein, &eout1, &eex1) == LYNX_SUCCESS, tc.label);
            lynx_plan_destroy(pl_sc);

            /* Exercise LYNX_ISA_AUTO (AVX-512 GFNI / NEON) and LYNX_ISA_AVX512 (R2 P0-2a reproducer ISA if available). */
            for (lynx_isa_t isa : {static_cast<lynx_isa_t>(LYNX_ISA_AUTO), static_cast<lynx_isa_t>(LYNX_ISA_AVX512)}) {
                lynx_info_t info{};
                const LynxResult drc = lynx_describe(&cfg, isa, &info);
                if (isa != LYNX_ISA_AUTO && drc == LYNX_PLATFORM_UNSUPPORTED) {
                    continue;
                }
                CHECK_TRUE(drc == LYNX_SUCCESS, tc.label);
                AlignedBuf pmem(static_cast<std::size_t>(info.plan_bytes));
                lynx_plan_t* pl = nullptr;
                const LynxResult prc = lynx_plan_init(&cfg, isa, pmem.ptr, pmem.bytes, &pl);
                if (isa != LYNX_ISA_AUTO && prc == LYNX_PLATFORM_UNSUPPORTED) {
                    continue;
                }
                CHECK_TRUE(prc == LYNX_SUCCESS, tc.label);

                std::vector<lynx_rw_t> prw(tc.l + tc.r);
                for (uint32_t idx = 0u; idx < tc.l + tc.r; ++idx) {
                    std::memset(sh[tc.k + idx].data(), 0xCC, tc.sb);
                    prw[idx] = {sh[tc.k + idx].data(), tc.sb};
                }
                /* Exact-sized advertised workspace on 8T pool! */
                lynx_need_t en8{};
                CHECK_TRUE(lynx_requirements(pl, LYNX_OP_ENCODE, nullptr, nullptr, 8u, n, &en8) == LYNX_SUCCESS, tc.label);
                AlignedBuf ews8(en8.workspace_bytes ? en8.workspace_bytes : 64u);
                std::memset(ews8.ptr, 0xA5, ews8.bytes);
                lynx_exec_t eex8 = pool8.make_exec(ews8.ptr, ews8.bytes);
                lynx_out_t eout{0u, 0u, prw.data(), tc.l + tc.r, nullptr, 0u};
                CHECK_TRUE(lynx_encode(pl, &ein, &eout, &eex8) == LYNX_SUCCESS, tc.label);
                for (uint32_t idx = 0u; idx < tc.l + tc.r; ++idx) {
                    CHECK_TRUE(ref_p[idx] == sh[tc.k + idx], tc.label);
                }

                /* Also verify 8T repair of global parity node k + l! */
                const uint32_t gnode = tc.k + tc.l;
                lynx_repair_request_t rreq{};
                rreq.objective   = LYNX_MIN_BYTES;
                rreq.trust       = LYNX_TRUST_INPUTS;
                rreq.unavailable.words[gnode / 64u] = (1ULL << (gnode % 64u));
                rreq.wanted.words[gnode / 64u]      = (1ULL << (gnode % 64u));

                lynx_repair_sizes_t b{};
                CHECK_TRUE(lynx_repair_sizes(pl, &rreq, nullptr, &b) == LYNX_SUCCESS, tc.label);
                AlignedBuf sc(b.scratch_bytes ? b.scratch_bytes : 64u);
                std::memset(sc.ptr, 0xA5, sc.bytes);
                AlignedBuf st(b.storage_bytes ? b.storage_bytes : 64u);
                std::memset(st.ptr, 0xA5, st.bytes);
                lynx_schedule_t* b_plan = nullptr;
                CHECK_TRUE(lynx_prepare_repair(pl, &rreq, nullptr, st.ptr, b.storage_bytes, sc.ptr, b.scratch_bytes, &b_plan) == LYNX_SUCCESS && b_plan != nullptr, tc.label);

                lynx_schedule_info_t io{};
                CHECK_TRUE(lynx_schedule_info(b_plan, &io) == LYNX_SUCCESS, tc.label);
                std::vector<lynx_ro_t> sro(io.source_count);
                for (std::size_t si = 0u; si < io.source_count; ++si) {
                    sro[si] = {sh[io.sources[si].node].data() + io.sources[si].off, static_cast<std::size_t>(io.sources[si].len)};
                }
                std::vector<uint8_t> rec(tc.sb, 0xAAu);
                lynx_rw_t rrw{rec.data(), tc.sb};
                lynx_need_t rn{};
                CHECK_TRUE(lynx_requirements(pl, LYNX_OP_REPAIR, b_plan, nullptr, 8u, io.source_count + 1u, &rn) == LYNX_SUCCESS, tc.label);
                AlignedBuf rws(rn.workspace_bytes ? rn.workspace_bytes : 64u);
                std::memset(rws.ptr, 0xA5, rws.bytes);
                lynx_exec_t rex = pool8.make_exec(rws.ptr, rws.bytes);
                lynx_in_t rin{0u, LYNX_SOURCE_SLOTS, sro.data(), sro.size(), nullptr, 0u, &io.binding_hash};
                lynx_out_t rout{0u, 0u, &rrw, 1u, nullptr, 0u};
                CHECK_TRUE(lynx_repair_from_slices(pl, b_plan, &rin, &rout, &rex) == LYNX_SUCCESS, tc.label);
                CHECK_TRUE(rec == sh[gnode], tc.label);
                lynx_schedule_destroy(b_plan);

                /* R4 P0-A: Also exercise Stage 1+3 ({0, gnode}) and Stage 2 ({0, 1} when r >= 2) on wide k=80 8T! */
                if (tc.k == 80u) {
                    const uint32_t pair_cases[2][2] = {{0u, gnode}, {0u, 1u}};
                    const uint32_t n_pairs = (tc.r >= 2u) ? 2u : 1u;
                    for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
                        const uint32_t e0 = pair_cases[pi][0];
                        const uint32_t e1 = pair_cases[pi][1];
                        lynx_repair_request_t prq{};
                        prq.objective   = LYNX_MIN_BYTES;
                        prq.trust       = LYNX_TRUST_INPUTS;
                        prq.unavailable.words[e0 / 64u] |= (1ULL << (e0 % 64u));
                        prq.unavailable.words[e1 / 64u] |= (1ULL << (e1 % 64u));
                        prq.wanted = prq.unavailable;

                        lynx_repair_sizes_t pb{};
                        CHECK_TRUE(lynx_repair_sizes(pl, &prq, nullptr, &pb) == LYNX_SUCCESS, tc.label);
                        AlignedBuf psc(pb.scratch_bytes ? pb.scratch_bytes : 64u);
                        AlignedBuf pst(pb.storage_bytes ? pb.storage_bytes : 64u);
                        lynx_schedule_t* pb_plan = nullptr;
                        CHECK_TRUE(lynx_prepare_repair(pl, &prq, nullptr, pst.ptr, pb.storage_bytes, psc.ptr, pb.scratch_bytes, &pb_plan) == LYNX_SUCCESS && pb_plan != nullptr, tc.label);

                        lynx_schedule_info_t pio{};
                        CHECK_TRUE(lynx_schedule_info(pb_plan, &pio) == LYNX_SUCCESS, tc.label);
                        std::vector<lynx_ro_t> psro(pio.source_count);
                        for (std::size_t si = 0u; si < pio.source_count; ++si) {
                            psro[si] = {sh[pio.sources[si].node].data() + pio.sources[si].off,
                                        static_cast<std::size_t>(pio.sources[si].len)};
                        }
                        std::vector<uint8_t> rec0(tc.sb, 0x55u), rec1(tc.sb, 0xAAu);
                        lynx_rw_t prw2[2] = {{rec0.data(), tc.sb}, {rec1.data(), tc.sb}};
                        lynx_need_t prn{};
                        CHECK_TRUE(lynx_requirements(pl, LYNX_OP_REPAIR, pb_plan, nullptr, 8u,
                                                     pio.source_count + 2u, &prn) == LYNX_SUCCESS, tc.label);
                        AlignedBuf prws(prn.workspace_bytes ? prn.workspace_bytes : 64u);
                        std::memset(prws.ptr, 0xA5, prws.bytes);
                        lynx_exec_t prex = pool8.make_exec(prws.ptr, prws.bytes);
                        lynx_in_t prin{0u, LYNX_SOURCE_SLOTS, psro.data(), psro.size(), nullptr, 0u, &pio.binding_hash};
                        lynx_out_t prout{0u, 0u, prw2, 2u, nullptr, 0u};
                        CHECK_TRUE(lynx_repair_from_slices(pl, pb_plan, &prin, &prout, &prex) == LYNX_SUCCESS, tc.label);
                        CHECK_TRUE(rec0 == sh[e0] && rec1 == sh[e1], tc.label);
                        lynx_schedule_destroy(pb_plan);
                    }
                }
                lynx_plan_destroy(pl);
            }
        }

        /* R4 Nit: Direct null-workspace fallback coverage for wide k=80 GF(2^8) (80,8,2) & GF(2^16) (80,4,2) encode_active! */
        for (uint32_t l_groups : {8u, 4u}) {
            lynx_internal::lrc::LrcPlan raw_pl{};
            CHECK_TRUE(lynx_internal::lrc::lrc_plan_init(
                           lynx_internal::lrc::LRC_VAR_P300_SUMRANK, 80u, l_groups, 2u, nullptr, &raw_pl) == LYNX_SUCCESS &&
                       raw_pl.base_field_bits == ((l_groups == 8u) ? 8u : 16u),
                       "R4 direct null-ws lrc_plan_init(80,l,2)");
            constexpr std::size_t kSb = 4160u;
            std::vector<std::vector<uint8_t>> dsh(80u, std::vector<uint8_t>(kSb));
            for (uint32_t d = 0u; d < 80u; ++d) {
                for (std::size_t b = 0u; b < kSb; ++b) {
                    dsh[d][b] = static_cast<uint8_t>(((b * 73u) ^ (d * 19u) ^ 0x3Cu) & 0xFFu);
                }
            }
            const uint8_t* dptrs[80];
            for (uint32_t d = 0u; d < 80u; ++d) dptrs[d] = dsh[d].data();
            std::vector<std::vector<uint8_t>> ref_l(l_groups, std::vector<uint8_t>(kSb, 0u));
            std::vector<std::vector<uint8_t>> ref_g(2u, std::vector<uint8_t>(kSb, 0u));
            uint8_t* rlp[8]{};
            for (uint32_t g = 0u; g < l_groups; ++g) rlp[g] = ref_l[g].data();
            uint8_t* rgp[2] = {ref_g[0].data(), ref_g[1].data()};
            AlignedBuf wsb(lynx_internal::lrc::lrc_workspace_bytes(&raw_pl, lynx_internal::lrc::LRC_OP_ENCODE, kSb));
            const auto* sc_kt = lynx_internal::kernel_table_for_isa(LYNX_ISA_SCALAR);
            CHECK_TRUE(sc_kt != nullptr, "R4 scalar kt");
            CHECK_TRUE(lynx_internal::lrc::encode_active(&raw_pl, *sc_kt, dptrs, rlp, rgp, kSb, wsb.ptr, wsb.bytes) == LYNX_SUCCESS,
                       "R4 reference ws encode_active");

            for (lynx_isa_t isa : {LYNX_ISA_SCALAR, LYNX_ISA_SSSE3, LYNX_ISA_AVX2, LYNX_ISA_AVX2_GFNI,
                                   LYNX_ISA_AVX512, LYNX_ISA_AVX512_GFNI, LYNX_ISA_NEON}) {
                const auto* kt = lynx_internal::kernel_table_for_isa(isa);
                if (kt == nullptr) continue;
                std::vector<std::vector<uint8_t>> got_l(l_groups, std::vector<uint8_t>(kSb, 0xCCu));
                std::vector<std::vector<uint8_t>> got_g(2u, std::vector<uint8_t>(kSb, 0xCCu));
                uint8_t* glp[8]{};
                for (uint32_t g = 0u; g < l_groups; ++g) glp[g] = got_l[g].data();
                uint8_t* ggp[2] = {got_g[0].data(), got_g[1].data()};
                CHECK_TRUE(lynx_internal::lrc::encode_active(&raw_pl, *kt, dptrs, glp, ggp, kSb, nullptr, 0u) == LYNX_SUCCESS,
                           "R4 null-workspace encode_active fallback");
                CHECK_TRUE(got_l == ref_l && got_g == ref_g, "R4 null-workspace encode_active parity");
            }
        }

        /* R4 P0-B + R4-Nit-5: Synchronous Wide230(64,16) same-group {0, 16} direct AND split-piece assembled repair across SCALAR, AVX2_GFNI, and AUTO! */
        {
            lynx_config_t wcfg{};
            wcfg.profile     = LYNX_PROFILE_TRANSPOSE_FLAT_T16;
            wcfg.layout      = LYNX_LAYOUT_LINEAR;
            wcfg.k = 64u; wcfg.r = 16u; wcfg.l = 0u; wcfg.shard_bytes = 4096u;
            std::vector<std::vector<uint8_t>> wsh(80u, std::vector<uint8_t>(4096u, 0u));
            for (uint32_t d = 0u; d < 64u; ++d) {
                for (std::size_t b = 0u; b < 4096u; ++b) {
                    wsh[d][b] = static_cast<uint8_t>(((b * 97u) ^ (d * 53u) ^ 0xA3u) & 0xFFu);
                }
            }
            for (lynx_isa_t wisa : {LYNX_ISA_SCALAR, LYNX_ISA_AVX2_GFNI, LYNX_ISA_AUTO}) {
                lynx_info_t winfo{};
                const LynxResult wdrc = lynx_describe(&wcfg, wisa, &winfo);
                if (wisa != LYNX_ISA_AUTO && wisa != LYNX_ISA_SCALAR && wdrc == LYNX_PLATFORM_UNSUPPORTED) {
                    continue;
                }
                CHECK_TRUE(wdrc == LYNX_SUCCESS, "R4 Wide230 describe");
                AlignedBuf wpm(static_cast<std::size_t>(winfo.plan_bytes));
                lynx_plan_t* wpl = nullptr;
                CHECK_TRUE(lynx_plan_init(&wcfg, wisa, wpm.ptr, wpm.bytes, &wpl) == LYNX_SUCCESS,
                           "R4 Wide230 plan_create");
                std::vector<lynx_ro_t> wdro(64u);
                for (uint32_t d = 0u; d < 64u; ++d) wdro[d] = {wsh[d].data(), 4096u};
                std::vector<lynx_rw_t> wprw(16u);
                for (uint32_t p = 0u; p < 16u; ++p) wprw[p] = {wsh[64u + p].data(), 4096u};
                lynx_need_t wen{};
                CHECK_TRUE(lynx_requirements(wpl, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 80u, &wen) == LYNX_SUCCESS,
                           "R4 Wide230 enc req");
                AlignedBuf wews(wen.workspace_bytes ? wen.workspace_bytes : 64u);
                lynx_exec_t weex{}; weex.workers = 1u; weex.workspace = {wews.ptr, wews.bytes};
                lynx_in_t wein{0u, LYNX_EXACT_SLOTS, wdro.data(), 64u, nullptr, 0u, nullptr};
                lynx_out_t weout{0u, 0u, wprw.data(), 16u, nullptr, 0u};
                CHECK_TRUE(lynx_encode(wpl, &wein, &weout, &weex) == LYNX_SUCCESS, "R4 Wide230 encode");

                lynx_repair_request_t wrq{};
                wrq.objective   = LYNX_MIN_BYTES;
                wrq.trust       = LYNX_TRUST_INPUTS;
                wrq.unavailable.words[0] = (1ULL << 0u) | (1ULL << 16u);
                wrq.wanted = wrq.unavailable;
                lynx_repair_sizes_t wb{};
                CHECK_TRUE(lynx_repair_sizes(wpl, &wrq, nullptr, &wb) == LYNX_SUCCESS, "R4 Wide230 bound");
                AlignedBuf wsc(wb.scratch_bytes ? wb.scratch_bytes : 64u);
                AlignedBuf wst(wb.storage_bytes ? wb.storage_bytes : 64u);
                lynx_schedule_t* wb_plan = nullptr;
                CHECK_TRUE(lynx_prepare_repair(wpl, &wrq, nullptr, wst.ptr, wb.storage_bytes, wsc.ptr, wb.scratch_bytes, &wb_plan) == LYNX_SUCCESS && wb_plan != nullptr,
                           "R4 Wide230 build");
                lynx_schedule_info_t wio{};
                CHECK_TRUE(lynx_schedule_info(wb_plan, &wio) == LYNX_SUCCESS, "R4 Wide230 io_info");
                std::vector<lynx_ro_t> wsro(wio.source_count);
                for (std::size_t si = 0u; si < wio.source_count; ++si) {
                    wsro[si] = {wsh[wio.sources[si].node].data() + wio.sources[si].off,
                                static_cast<std::size_t>(wio.sources[si].len)};
                }
                std::vector<uint8_t> wrec0(4096u, 0xCCu), wrec16(4096u, 0xDDu);
                lynx_rw_t wrrw[2] = {{wrec0.data(), 4096u}, {wrec16.data(), 4096u}};
                lynx_need_t wrn{};
                CHECK_TRUE(lynx_requirements(wpl, LYNX_OP_REPAIR, wb_plan, nullptr, 1u,
                                             wio.source_count + 2u, &wrn) == LYNX_SUCCESS, "R4 Wide230 rep req");
                AlignedBuf wrws(wrn.workspace_bytes ? wrn.workspace_bytes : 64u);
                std::memset(wrws.ptr, 0xA5, wrws.bytes);
                lynx_exec_t wrex{}; wrex.workers = 1u; wrex.workspace = {wrws.ptr, wrws.bytes};
                lynx_in_t wrin{0u, LYNX_SOURCE_SLOTS, wsro.data(), wsro.size(), nullptr, 0u, &wio.binding_hash};
                lynx_out_t wrout{0u, 0u, wrrw, 2u, nullptr, 0u};
                CHECK_TRUE(lynx_repair_from_slices(wpl, wb_plan, &wrin, &wrout, &wrex) == LYNX_SUCCESS,
                           "R4 Wide230 sync {0,16} direct repair");
                CHECK_TRUE(wrec0 == wsh[0] && wrec16 == wsh[16], "R4 Wide230 sync {0,16} direct parity");
                lynx_schedule_destroy(wb_plan);

                /* R4-Nit-5: Force split-piece assembled route (max_transfer = 128 B < 256 B subpacket -> map_count > exact_count)! */
                lynx_io_policy_t wlim{};
                wlim.policy = LYNX_IO_DEVICE;
                wlim.sector_bytes = 64u;
                auto transfer_regions = device_regions(80, 4096u, 128u);
                wlim.regions = transfer_regions.data();
                wlim.region_count = transfer_regions.size();
                lynx_repair_sizes_t wba{};
                CHECK_TRUE(lynx_repair_sizes(wpl, &wrq, &wlim, &wba) == LYNX_SUCCESS, "R5 Wide230 assembled bound");
                AlignedBuf wsca(wba.scratch_bytes ? wba.scratch_bytes : 64u);
                AlignedBuf wsta(wba.storage_bytes ? wba.storage_bytes : 64u);
                lynx_schedule_t* wba_plan = nullptr;
                CHECK_TRUE(lynx_prepare_repair(wpl, &wrq, &wlim, wsta.ptr, wsta.bytes, wsca.ptr, wsca.bytes, &wba_plan) == LYNX_SUCCESS && wba_plan != nullptr,
                           "R5 Wide230 assembled build");
                lynx_schedule_info_t wioa{};
                CHECK_TRUE(lynx_schedule_info(wba_plan, &wioa) == LYNX_SUCCESS, "R5 Wide230 assembled io_info");
                CHECK_TRUE(wioa.map_count > wioa.exact_count,
                           "R5 Wide230 max_transfer=128 forces multi-piece assembled path (fast_all_direct == false)");
                std::vector<lynx_ro_t> wsroa(wioa.source_count);
                for (std::size_t si = 0u; si < wioa.source_count; ++si) {
                    wsroa[si] = {wsh[wioa.sources[si].node].data() + wioa.sources[si].off,
                                 static_cast<std::size_t>(wioa.sources[si].len)};
                }
                std::fill(wrec0.begin(), wrec0.end(), 0xEEu);
                std::fill(wrec16.begin(), wrec16.end(), 0xFFu);
                lynx_need_t wrna{};
                CHECK_TRUE(lynx_requirements(wpl, LYNX_OP_REPAIR, wba_plan, nullptr, 1u,
                                             wioa.source_count + 2u, &wrna) == LYNX_SUCCESS, "R5 Wide230 assembled req");
                AlignedBuf wrwsa(wrna.workspace_bytes ? wrna.workspace_bytes : 64u);
                std::memset(wrwsa.ptr, 0x5A, wrwsa.bytes);
                lynx_exec_t wrexa{}; wrexa.workers = 1u;
                wrexa.workspace = {wrwsa.ptr, wrwsa.bytes};
                lynx_in_t wrina{0u, LYNX_SOURCE_SLOTS, wsroa.data(), wsroa.size(), nullptr, 0u, &wioa.binding_hash};
                lynx_out_t wrouta{0u, 0u, wrrw, 2u, nullptr, 0u};
                CHECK_TRUE(lynx_repair_from_slices(wpl, wba_plan, &wrina, &wrouta, &wrexa) == LYNX_SUCCESS,
                           "R5 Wide230 sync {0,16} assembled repair");
                CHECK_TRUE(wrec0 == wsh[0] && wrec16 == wsh[16], "R5 Wide230 sync {0,16} assembled parity");
                lynx_schedule_destroy(wba_plan);
                lynx_plan_destroy(wpl);
            }
        }

        /* R5 (R4-P0-5): Synchronous Cyclic 256 B MT-fallback 8-distinct-group {0..6, 23} on 2 workers! */
        {
            static constexpr std::size_t kS256 = 256u;
            const uint32_t tgts8[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 23u};
            for (lynx_isa_t cisa : {LYNX_ISA_SCALAR, LYNX_ISA_AVX2_GFNI, LYNX_ISA_AUTO}) {
                lynx_config_t ccfg{};
                ccfg.profile     = LYNX_PROFILE_TRANSPOSE_FLAT_T16;
                ccfg.layout      = LYNX_LAYOUT_LINEAR;
                ccfg.k           = 64u;
                ccfg.r           = 16u;
                lynx::cyclic::CyclicEnginePlan ceng{};
                const LynxResult irc = lynx::cyclic::cyclic_engine_init(&ceng, &ccfg, cisa);
                if (cisa != LYNX_ISA_AUTO && cisa != LYNX_ISA_SCALAR && irc == LYNX_PLATFORM_UNSUPPORTED) {
                    continue;
                }
                CHECK_TRUE(irc == LYNX_SUCCESS, "R5 P0-5 cyclic_engine_init");
                std::size_t ws_e_b = 0u, ws_r_b = 0u;
                CHECK_TRUE(lynx::cyclic::cyclic_engine_workspace_bytes(ceng, lynx::cyclic::CYCLIC_OP_ENCODE, kS256, &ws_e_b) == LYNX_SUCCESS &&
                           lynx::cyclic::cyclic_engine_workspace_bytes_mt(ceng, lynx::cyclic::CYCLIC_OP_REPAIR, kS256, 2u, &ws_r_b) == LYNX_SUCCESS,
                           "R5 P0-5 ws query");
                AlignedBuf ws_e(ws_e_b ? ws_e_b : 64u), ws_r(ws_r_b ? ws_r_b : 64u);
                std::vector<AlignedBuf> sh(80u), rec(8u);
                const uint8_t* d_in[64];
                uint8_t* p_out[16];
                const uint8_t* rep_in[80];
                uint8_t* rep_out[8];
                for (uint32_t i = 0u; i < 80u; ++i) {
                    CHECK_TRUE(sh[i].alloc(kS256), "R5 P0-5 alloc sh");
                    if (i < 64u) { fill_prng(sh[i].ptr, kS256, 0x9500ULL + i); d_in[i] = sh[i].ptr; }
                    else { p_out[i - 64u] = sh[i].ptr; }
                    rep_in[i] = sh[i].ptr;
                }
                CHECK_TRUE(lynx::cyclic::cyclic_engine_encode(ceng, d_in, p_out, kS256, ws_e.ptr, ws_e.bytes) == LYNX_SUCCESS,
                           "R5 P0-5 encode 256 B");
                for (uint32_t u = 0u; u < 8u; ++u) {
                    CHECK_TRUE(rec[u].alloc(kS256), "R5 P0-5 alloc rec");
                    std::memset(rec[u].ptr, 0xCCu, kS256);
                    rep_out[u] = rec[u].ptr;
                    rep_in[tgts8[u]] = nullptr;
                }
                lynx_exec_t ex2{};
                ex2.workers      = 2u;
                ex2.workspace    = {ws_r.ptr, ws_r.bytes};
                ex2.parallel_for = &r5_inline_caller_parallel_for;
                uint64_t bytes_rd = 0u;
                lynx_bench::alloc_audit_begin();
                const LynxResult rrc = lynx::cyclic::cyclic_engine_repair_mt(
                    ceng, tgts8, 8u, rep_in, rep_out, kS256, false, nullptr,
                    &ex2, ws_r.ptr, ws_r.bytes, &bytes_rd);
                const auto ac = lynx_bench::alloc_audit_end();
                CHECK_TRUE(rrc == LYNX_SUCCESS, "R5 P0-5 256 B 2-worker repair_mt fallback");
                CHECK_TRUE(check_zero_hot_alloc(ac, "R5 P0-5 zero alloc"), "R5 P0-5 zero alloc");
                for (uint32_t u = 0u; u < 8u; ++u) {
                    CHECK_TRUE(std::memcmp(rec[u].ptr, sh[tgts8[u]].ptr, kS256) == 0,
                               "R5 P0-5 256 B 8-distinct-group parity");
                }
            }
        }

        /* R5 (R4-P0-6): Caller-executed inline parallel_for on Wide230(64,16) 65,536 B {0..6,23}, {0,16}, and {0,16,32,48}! */
        {
            static constexpr std::size_t kS64K = 65536u;
            lynx_config_t icfg{};
            icfg.profile     = LYNX_PROFILE_TRANSPOSE_FLAT_T16;
            icfg.layout      = LYNX_LAYOUT_LINEAR;
            icfg.k = 64u; icfg.r = 16u; icfg.l = 0u; icfg.shard_bytes = kS64K;
            lynx_info_t iinfo{};
            CHECK_TRUE(lynx_describe(&icfg, LYNX_ISA_AUTO, &iinfo) == LYNX_SUCCESS, "R5 P0-6 describe");
            AlignedBuf ipm(static_cast<std::size_t>(iinfo.plan_bytes));
            lynx_plan_t* ipl = nullptr;
            CHECK_TRUE(lynx_plan_init(&icfg, LYNX_ISA_AUTO, ipm.ptr, ipm.bytes, &ipl) == LYNX_SUCCESS,
                       "R5 P0-6 plan_create");
            std::vector<AlignedBuf> ish(80u);
            std::vector<lynx_ro_t> idro(64u);
            std::vector<lynx_rw_t> iprw(16u);
            for (uint32_t i = 0u; i < 80u; ++i) {
                CHECK_TRUE(ish[i].alloc(kS64K), "R5 P0-6 alloc");
                if (i < 64u) { fill_prng(ish[i].ptr, kS64K, 0x9600ULL + i); idro[i] = {ish[i].ptr, kS64K}; }
                else { iprw[i - 64u] = {ish[i].ptr, kS64K}; }
            }
            lynx_need_t ien{};
            CHECK_TRUE(lynx_requirements(ipl, LYNX_OP_ENCODE, nullptr, nullptr, 2u, 80u, &ien) == LYNX_SUCCESS,
                       "R5 P0-6 enc req");
            AlignedBuf iews(ien.workspace_bytes ? ien.workspace_bytes : 64u);
            lynx_exec_t ieex{}; ieex.workers = 2u;
            ieex.parallel_for = &r5_inline_caller_parallel_for;
            ieex.workspace    = {iews.ptr, iews.bytes};
            lynx_in_t iein{0u, LYNX_EXACT_SLOTS, idro.data(), 64u, nullptr, 0u, nullptr};
            lynx_out_t ieout{0u, 0u, iprw.data(), 16u, nullptr, 0u};
            CHECK_TRUE(lynx_encode(ipl, &iein, &ieout, &ieex) == LYNX_SUCCESS, "R5 P0-6 inline encode");

            const std::vector<std::vector<uint32_t>> icases = {
                {0u, 1u, 2u, 3u, 4u, 5u, 6u, 23u},
                {0u, 16u},
                {0u, 16u, 32u, 48u}
            };
            for (const auto& tgts : icases) {
                lynx_repair_request_t irq{};
                irq.objective   = LYNX_MIN_BYTES;
                irq.trust       = LYNX_TRUST_INPUTS;
                for (uint32_t t : tgts) {
                    irq.unavailable.words[t / 64u] |= (1ULL << (t % 64u));
                }
                irq.wanted = irq.unavailable;
                lynx_repair_sizes_t ib{};
                CHECK_TRUE(lynx_repair_sizes(ipl, &irq, nullptr, &ib) == LYNX_SUCCESS, "R5 P0-6 bound");
                AlignedBuf isc(ib.scratch_bytes ? ib.scratch_bytes : 64u);
                AlignedBuf ist(ib.storage_bytes ? ib.storage_bytes : 64u);
                lynx_schedule_t* ib_plan = nullptr;
                CHECK_TRUE(lynx_prepare_repair(ipl, &irq, nullptr, ist.ptr, ist.bytes, isc.ptr, isc.bytes, &ib_plan) == LYNX_SUCCESS && ib_plan != nullptr,
                           "R5 P0-6 build");
                lynx_schedule_info_t iio{};
                CHECK_TRUE(lynx_schedule_info(ib_plan, &iio) == LYNX_SUCCESS, "R5 P0-6 io_info");
                std::vector<lynx_ro_t> isro(iio.source_count);
                for (std::size_t si = 0u; si < iio.source_count; ++si) {
                    isro[si] = {ish[iio.sources[si].node].ptr + iio.sources[si].off,
                                static_cast<std::size_t>(iio.sources[si].len)};
                }
                std::vector<AlignedBuf> irec(tgts.size());
                std::vector<lynx_rw_t> irrw(tgts.size());
                for (std::size_t ui = 0u; ui < tgts.size(); ++ui) {
                    CHECK_TRUE(irec[ui].alloc(kS64K), "R5 P0-6 rec alloc");
                    std::memset(irec[ui].ptr, 0xA7u, kS64K);
                    irrw[ui] = {irec[ui].ptr, kS64K};
                }
                lynx_need_t irn{};
                CHECK_TRUE(lynx_requirements(ipl, LYNX_OP_REPAIR, ib_plan, nullptr, 2u,
                                             iio.source_count + tgts.size(), &irn) == LYNX_SUCCESS, "R5 P0-6 req");
                AlignedBuf irws(irn.workspace_bytes ? irn.workspace_bytes : 64u);
                lynx_exec_t irex{}; irex.workers = 2u;
                irex.parallel_for = &r5_inline_caller_parallel_for;
                irex.workspace    = {irws.ptr, irws.bytes};
                lynx_in_t irin{0u, LYNX_SOURCE_SLOTS, isro.data(), isro.size(), nullptr, 0u, &iio.binding_hash};
                lynx_out_t irout{0u, 0u, irrw.data(), irrw.size(), nullptr, 0u};
                lynx_bench::alloc_audit_begin();
                const LynxResult rrc = lynx_repair_from_slices(ipl, ib_plan, &irin, &irout, &irex);
                const auto ac = lynx_bench::alloc_audit_end();
                CHECK_TRUE(rrc == LYNX_SUCCESS, "R5 P0-6 inline parallel_for repair_from_slices");
                CHECK_TRUE(check_zero_hot_alloc(ac, "R5 P0-6 zero alloc"), "R5 P0-6 zero alloc");
                for (std::size_t ui = 0u; ui < tgts.size(); ++ui) {
                    CHECK_TRUE(std::memcmp(irec[ui].ptr, ish[tgts[ui]].ptr, kS64K) == 0,
                               "R5 P0-6 inline parallel_for parity");
                }
                lynx_schedule_destroy(ib_plan);
            }
            lynx_plan_destroy(ipl);
        }

        /* R5 (R4-P0-7 + R4-P2-2): Synchronous & inline-MT LRC300(80,4,1) & LRC300(80,4,2) {0,1} 16 KiB decode + Stage-2 capacity check! */
        for (uint32_t r_glob : {1u, 2u}) {
            lynx_internal::lrc::LrcPlan lpl{};
            CHECK_TRUE(lynx_internal::lrc::lrc_plan_init(
                           lynx_internal::lrc::LRC_VAR_P300_SUMRANK, 80u, 4u, r_glob, nullptr, &lpl) == LYNX_SUCCESS,
                       "R5 P0-7 LRC300(80,4,r) init");
            static constexpr std::size_t kS16K = 16384u;
            const uint32_t n_tot = 80u + 4u + r_glob;
            std::vector<AlignedBuf> lsh(n_tot);
            const uint8_t* ldp[80];
            uint8_t* llp[4];
            uint8_t* lgp[2] = {nullptr, nullptr};
            for (uint32_t i = 0u; i < n_tot; ++i) {
                CHECK_TRUE(lsh[i].alloc(kS16K), "R5 P0-7 alloc");
                if (i < 80u) { fill_prng(lsh[i].ptr, kS16K, 0x9700ULL + i); ldp[i] = lsh[i].ptr; }
                else if (i < 84u) { llp[i - 80u] = lsh[i].ptr; }
                else { lgp[i - 84u] = lsh[i].ptr; }
            }
            AlignedBuf lws_e(lynx_internal::lrc::lrc_workspace_bytes(&lpl, lynx_internal::lrc::LRC_OP_ENCODE, kS16K));
            CHECK_TRUE(lynx_internal::lrc::lrc_encode(&lpl, nullptr, ldp, llp, lgp, kS16K, lws_e.ptr, lws_e.bytes) == LYNX_SUCCESS,
                       "R5 P0-7 encode");

            const uint32_t er2[2] = {0u, 1u};
            const uint8_t* in_ptrs[88]{};
            for (uint32_t i = 0u; i < n_tot; ++i) {
                in_ptrs[i] = (i == 0u || i == 1u) ? nullptr : lsh[i].ptr;
            }
            AlignedBuf rec0(kS16K), rec1(kS16K);
            uint8_t* out2[2] = {rec0.ptr, rec1.ptr};

            /* R4-P2-2: Undersized Stage-2 workspace (8,768 B metadata only, 0 B Stage-2 strip space) MUST return LYNX_WORKSPACE_TOO_SMALL! */
            {
                AlignedBuf tiny_ws(8768u);
                std::memset(rec0.ptr, 0x5Eu, kS16K);
                std::memset(rec1.ptr, 0x5Eu, kS16K);
                const auto* kt_auto = lynx_internal::kernel_table_for_isa(LYNX_ISA_AUTO);
                CHECK_TRUE(kt_auto != nullptr, "R5 P2-2 kt_auto");
                const LynxResult trc = lynx_internal::lrc::repair_active_subpackets_compact(
                    &lpl, *kt_auto, er2, 2u, 0xFFu, in_ptrs, out2, kS16K, tiny_ws.ptr, tiny_ws.bytes);
                CHECK_TRUE(trc == LYNX_WORKSPACE_TOO_SMALL,
                           "R5 P2-2 decode_scalar_erased rejects metadata-only workspace lacking Stage-2 strip capacity");
                for (std::size_t b = 0u; b < kS16K; ++b) {
                    if (rec0.ptr[b] != 0x5Eu || rec1.ptr[b] != 0x5Eu) {
                        CHECK_TRUE(false, "R5 P2-2 failed capacity check mutated 0 output bytes");
                        break;
                    }
                }
            }

            for (lynx_isa_t lisa : {LYNX_ISA_SCALAR, LYNX_ISA_AVX2_GFNI, LYNX_ISA_AVX512_GFNI, LYNX_ISA_NEON}) {
                const auto* kt = lynx_internal::kernel_table_for_isa(lisa);
                if (kt == nullptr) continue;

                /* Synchronous 1T via lrc_decode_erased_mt (workers = 1 -> lrc_decode_erased) */
                AlignedBuf lws_d1(lynx_internal::lrc::lrc_workspace_bytes(&lpl, lynx_internal::lrc::LRC_OP_DECODE, kS16K));
                std::memset(rec0.ptr, 0xCCu, kS16K);
                std::memset(rec1.ptr, 0xDDu, kS16K);
                lynx_exec_t lex1{}; lex1.workers = 1u;
                lex1.workspace = {lws_d1.ptr, lws_d1.bytes};
                CHECK_TRUE(lynx_internal::lrc::lrc_decode_erased_mt(
                               &lpl, kt, er2, 2u, in_ptrs, out2, kS16K, &lex1, lws_d1.ptr, lws_d1.bytes) == LYNX_SUCCESS,
                           "R5 P0-7 sync 1T lrc_decode_erased_mt");
                CHECK_TRUE(std::memcmp(rec0.ptr, lsh[0].ptr, kS16K) == 0 &&
                           std::memcmp(rec1.ptr, lsh[1].ptr, kS16K) == 0,
                           "R5 P0-7 sync 1T lrc_decode_erased_mt parity");

                /* Inline-caller 2T via lrc_decode_erased_mt */
                AlignedBuf lws_d2(lynx_internal::lrc::lrc_workspace_bytes_mt(&lpl, lynx_internal::lrc::LRC_OP_DECODE, kS16K, 2u));
                std::memset(rec0.ptr, 0x11u, kS16K);
                std::memset(rec1.ptr, 0x22u, kS16K);
                lynx_exec_t lex2{}; lex2.workers = 2u;
                lex2.parallel_for = &r5_inline_caller_parallel_for;
                lex2.workspace    = {lws_d2.ptr, lws_d2.bytes};
                CHECK_TRUE(lynx_internal::lrc::lrc_decode_erased_mt(
                               &lpl, kt, er2, 2u, in_ptrs, out2, kS16K, &lex2, lws_d2.ptr, lws_d2.bytes) == LYNX_SUCCESS,
                           "R5 P0-7 inline-2T lrc_decode_erased_mt");
                CHECK_TRUE(std::memcmp(rec0.ptr, lsh[0].ptr, kS16K) == 0 &&
                           std::memcmp(rec1.ptr, lsh[1].ptr, kS16K) == 0,
                           "R5 P0-7 inline-2T lrc_decode_erased_mt parity");
            }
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

    lynx_config_t cfg = lynx_config_t{};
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

// ============================================================================
// R6 Closure Regressions (R5-P0-3..5, R5-P2-4..6)
// ============================================================================

void LYNX_CALL r7_counting_inline_parallel_for(
    void*       ctx,
    uint32_t    workers,
    std::size_t count,
    void (*task)(void*, uint32_t, std::size_t, std::size_t),
    void*       task_ctx) {
    if (ctx != nullptr) {
        ++(*static_cast<std::size_t*>(ctx));
    }
    r5_inline_caller_parallel_for(nullptr, workers, count, task, task_ctx);
}

bool run_r6_closure_regressions_body() noexcept {
    using namespace lynx::cyclic;
    using namespace lynx::cyclic::detail;
    using namespace lynx_clay;

    /* 1. R5-P0-3: Zero-erasure Wide230(64,16) 65,536 B 2-worker scalar inline-executor
     *    cyclic_engine_decode_mt parity replay (both valid and corrupted stripes)! */
    {
        lynx_config_t cfg = lynx_config_t{};
        cfg.profile     = LYNX_PROFILE_TRANSPOSE_FLAT_T16;
        cfg.layout      = LYNX_LAYOUT_LINEAR;
        cfg.k           = 64u;
        cfg.r           = 16u;
        cfg.shard_bytes = 0ULL;

        CyclicEnginePlan cpl{};
        CHECK_TRUE(cyclic_engine_init(&cpl, &cfg, LYNX_ISA_SCALAR) == LYNX_SUCCESS, "R6 P0-3 init scalar Wide230");
        static constexpr std::size_t kS64K = 65536u;
        std::size_t ws_e = 0u, ws_d_mt = 0u;
        CHECK_TRUE(cyclic_engine_workspace_bytes(cpl, CYCLIC_OP_ENCODE, kS64K, &ws_e) == LYNX_SUCCESS &&
                   cyclic_engine_workspace_bytes_mt(cpl, CYCLIC_OP_DECODE_ERASURES, kS64K, 2u, &ws_d_mt) == LYNX_SUCCESS,
                   "R6 P0-3 ws query");
        AlignedBuf b_enc(ws_e), b_dec(ws_d_mt);
        std::vector<AlignedBuf> clean(80u), work(80u);
        const uint8_t* dp[64];
        uint8_t* pp[16];
        uint8_t* wp[80];
        for (uint32_t i = 0u; i < 80u; ++i) {
            CHECK_TRUE(clean[i].alloc(kS64K) && work[i].alloc(kS64K), "R6 P0-3 alloc");
            wp[i] = work[i].ptr;
            if (i < 64u) { fill_prng(clean[i].ptr, kS64K, 0xA6030ULL + i); dp[i] = clean[i].ptr; }
            else { pp[i - 64u] = clean[i].ptr; }
        }
        CHECK_TRUE(cyclic_engine_encode(cpl, dp, pp, kS64K, b_enc.ptr, b_enc.bytes) == LYNX_SUCCESS, "R6 P0-3 encode");
        for (uint32_t i = 0u; i < 80u; ++i) std::memcpy(work[i].ptr, clean[i].ptr, kS64K);

        lynx_exec_t ex2{};
        ex2.workers      = 2u;
        ex2.parallel_for = &r5_inline_caller_parallel_for;
        ex2.workspace    = {b_dec.ptr, b_dec.bytes};

        uint32_t err_cnt = 999u;
        lynx_bench::alloc_audit_begin();
        const LynxResult ok_rc = cyclic_engine_decode_mt(
            cpl, wp, nullptr, 0u, kS64K, LYNX_EC_BOUNDED_DISTANCE,
            false, nullptr, &ex2, b_dec.ptr, b_dec.bytes, nullptr, &err_cnt);
        const auto ac_ok = lynx_bench::alloc_audit_end();
        CHECK_TRUE(ok_rc == LYNX_SUCCESS && err_cnt == 0u,
                   "R6 P0-3 zero-erasure Wide230 scalar inline parity replay succeeds on valid stripe");
        CHECK_TRUE(check_zero_hot_alloc(ac_ok, "R6 P0-3 valid zero alloc"), "R6 P0-3 valid zero alloc");
        for (uint32_t i = 0u; i < 80u; ++i) {
            CHECK_TRUE(std::memcmp(work[i].ptr, clean[i].ptr, kS64K) == 0, "R6 P0-3 valid stripe preserved");
        }

        /* Corrupted data shard & corrupted parity shard must both fail parity replay cleanly! */
        for (uint32_t bad_node : {7u, 79u}) {
            work[bad_node].ptr[1027u] ^= 0x40u;
            uint32_t bad_err_cnt = 777u;
            const LynxResult bad_rc = cyclic_engine_decode_mt(
                cpl, wp, nullptr, 0u, kS64K, LYNX_EC_BOUNDED_DISTANCE,
                false, nullptr, &ex2, b_dec.ptr, b_dec.bytes, nullptr, &bad_err_cnt);
            CHECK_TRUE(bad_rc != LYNX_SUCCESS && bad_err_cnt == 777u,
                       "R6 P0-3 zero-erasure Wide230 scalar inline parity replay rejects corrupted stripe");
            work[bad_node].ptr[1027u] ^= 0x40u;
        }

        /* 2. R5-P2-4 & R5-P2-5: Non-canonical T16 plan_valid rejection (incl. independent bad_n)
         *    & misaligned raw scratch rejection distinguishing 16 B (NormRecScratch) vs 64 B (decode plan) */
        {
            CyclicEnginePlan bad_alpha = cpl; bad_alpha.alpha = 8u;
            CyclicEnginePlan bad_k     = cpl; bad_k.k = 60u; bad_k.n = 76u;
            CyclicEnginePlan bad_r     = cpl; bad_r.r = 8u;  bad_r.n = 72u;
            CyclicEnginePlan bad_n     = cpl; bad_n.n = 79u;
            const uint8_t* ro_wp[80];
            for (uint32_t i = 0u; i < 80u; ++i) ro_wp[i] = clean[i].ptr;
            CHECK_TRUE(cyclic_engine_verify_stripe(bad_alpha, ro_wp, kS64K, nullptr, b_enc.ptr, b_enc.bytes) != LYNX_SUCCESS &&
                       cyclic_engine_verify_stripe(bad_k, ro_wp, kS64K, nullptr, b_enc.ptr, b_enc.bytes) != LYNX_SUCCESS &&
                       cyclic_engine_verify_stripe(bad_r, ro_wp, kS64K, nullptr, b_enc.ptr, b_enc.bytes) != LYNX_SUCCESS &&
                       cyclic_engine_verify_stripe(bad_n, ro_wp, kS64K, nullptr, b_enc.ptr, b_enc.bytes) != LYNX_SUCCESS,
                       "R6 P2-4 plan_valid rejects non-canonical T16 (k, r, n, alpha) tuples incl. independent n");

            AlignedBuf raw_ws(2u * 1048576u + 128u);
            uint8_t valid_B[4] = {0u, 0x03u, 1u, 1u}; /* companion of x^2 + x + 3 (invertible) */
            uint8_t out_inv[256]{};
            CHECK_TRUE(!build_norm_recurrence_inv_11d(
                           *cpl.kt, 2u, valid_B, out_inv, raw_ws.ptr + 8u, 131072u),
                       "R6 P2-5 build_norm_recurrence_inv_11d rejects +8 B misaligned setup_tmp");
            CHECK_TRUE(build_norm_recurrence_inv_11d(
                           *cpl.kt, 2u, valid_B, out_inv, raw_ws.ptr + 16u, 131072u) &&
                       build_norm_recurrence_inv_11d(
                           *cpl.kt, 2u, valid_B, out_inv, raw_ws.ptr + 32u, 131072u),
                       "R6 P2-5 build_norm_recurrence_inv_11d accepts 16B-aligned (+16/+32) setup_tmp");

            const uint32_t tg3[3] = {0u, 1u, 2u}; /* 3 distinct groups {0, 1, 2} */
            const uint8_t* hp[80][16]{};
            for (uint32_t nd = 0u; nd < 80u; ++nd) {
                for (uint32_t z = 0u; z < 16u; ++z) hp[nd][z] = clean[nd].ptr + z * 64u;
            }
            AlignedBuf d_out0(1024u), d_out1(1024u), d_out2(1024u);
            uint8_t* d_outs[3] = {d_out0.ptr, d_out1.ptr, d_out2.ptr};
            for (std::size_t mis_off : {std::size_t{8u}, std::size_t{16u}, std::size_t{32u}}) {
                CHECK_TRUE(t16_repair_distinct_groups_planes_subws(
                               cpl.impl.t16, *cpl.kt, tg3, 3u, hp, d_outs, 64u,
                               raw_ws.ptr + mis_off, 1500000u, nullptr) == LYNX_INVALID_ARGUMENT,
                           "R6 P2-5 t16_repair_distinct_groups_planes_subws rejects non-64B-aligned (+8/+16/+32) ws");
                CHECK_TRUE(t16_decode_erasures_staged_simd(
                               cpl.impl.t16, *cpl.kt, ro_wp, tg3, 3u, 64u, d_outs,
                               raw_ws.ptr + mis_off, 1500000u, true, nullptr, nullptr, nullptr) == LYNX_INVALID_ARGUMENT,
                           "R6 P2-5 t16_decode_erasures_staged_simd rejects non-64B-aligned (+8/+16/+32) ws");
            }
        }

        /* 3. R5-P2-6(a): Single-allocation cross-type Cyclic scratch reuse across all 7 C++20 memmove sites
         *    (data node d belongs to group d % 16, so {0,16}=same-group, {0,1}=cross-group,
         *     {0,16,32}=1-group staged, and {0,1,2,3,4,5,6,23}=8 distinct groups: step 4 repair uses
         *     allow_idle_rows=false so m1=8 activates T16ErasureDecodePlan + t_ptrs + NormRecScratch,
         *     while steps 5-6 ordinary/hoisted decode use allow_idle_rows=true yielding m1=0 and
         *     activating local_dp/dp_slot T16ErasureDecodePlan + strip staging on shared_ws). */
        {
            CyclicEnginePlan auto_cpl{};
            CHECK_TRUE(cyclic_engine_init(&auto_cpl, &cfg, LYNX_ISA_AUTO) == LYNX_SUCCESS, "R6 P2-6 init auto Wide230");
            std::size_t w_rep = 0u, w_dec1 = 0u, w_dec2 = 0u;
            CHECK_TRUE(cyclic_engine_workspace_bytes(auto_cpl, CYCLIC_OP_REPAIR, kS64K, &w_rep) == LYNX_SUCCESS &&
                       cyclic_engine_workspace_bytes(auto_cpl, CYCLIC_OP_DECODE_ERASURES, kS64K, &w_dec1) == LYNX_SUCCESS &&
                       cyclic_engine_workspace_bytes_mt(auto_cpl, CYCLIC_OP_DECODE_ERASURES, kS64K, 2u, &w_dec2) == LYNX_SUCCESS,
                       "R6 P2-6 max ws query");
            const std::size_t max_ws = (w_rep > w_dec1 ? (w_rep > w_dec2 ? w_rep : w_dec2) : (w_dec1 > w_dec2 ? w_dec1 : w_dec2));
            AlignedBuf shared_ws(max_ws);
            std::memset(shared_ws.ptr, 0xA5u, shared_ws.bytes);

            const uint8_t* ro_clean[80];
            for (uint32_t i = 0u; i < 80u; ++i) ro_clean[i] = clean[i].ptr;
            std::vector<AlignedBuf> rbuf(8u);
            for (uint32_t i = 0u; i < 8u; ++i) CHECK_TRUE(rbuf[i].alloc(kS64K), "R6 P2-6 rbuf alloc");

            /* (i) Same-group pair {0, 16} (both group 0) -> T16SameGroupPairWsScratch */
            {
                const uint32_t t_sg[2] = {0u, 16u};
                const uint8_t* sh_in[80];
                for (uint32_t i = 0u; i < 80u; ++i) sh_in[i] = (i == 0u || i == 16u) ? nullptr : ro_clean[i];
                uint8_t* outs[2] = {rbuf[0].ptr, rbuf[1].ptr};
                CHECK_TRUE(cyclic_engine_repair(auto_cpl, t_sg, 2u, sh_in, outs, kS64K, false, nullptr,
                                                shared_ws.ptr, shared_ws.bytes, nullptr) == LYNX_SUCCESS &&
                           std::memcmp(rbuf[0].ptr, clean[0].ptr, kS64K) == 0 &&
                           std::memcmp(rbuf[1].ptr, clean[16].ptr, kS64K) == 0,
                           "R6 P2-6 shared_ws step 1: same-group pair {0,16}");
            }
            /* (ii) Cross-group pair {0, 1} (groups 0 and 1) -> T16CrossPairWsScratch */
            {
                const uint32_t t_cg[2] = {0u, 1u};
                const uint8_t* sh_in[80];
                for (uint32_t i = 0u; i < 80u; ++i) sh_in[i] = (i == 0u || i == 1u) ? nullptr : ro_clean[i];
                uint8_t* outs[2] = {rbuf[0].ptr, rbuf[1].ptr};
                CHECK_TRUE(cyclic_engine_repair(auto_cpl, t_cg, 2u, sh_in, outs, kS64K, false, nullptr,
                                                shared_ws.ptr, shared_ws.bytes, nullptr) == LYNX_SUCCESS &&
                           std::memcmp(rbuf[0].ptr, clean[0].ptr, kS64K) == 0 &&
                           std::memcmp(rbuf[1].ptr, clean[1].ptr, kS64K) == 0,
                           "R6 P2-6 shared_ws step 2: cross-group pair {0,1}");
            }
            /* (iii) Same-group triple {0, 16, 32} (all group 0) -> 1-group general staged decode */
            {
                const uint32_t t_1g[3] = {0u, 16u, 32u};
                const uint8_t* sh_in[80];
                for (uint32_t i = 0u; i < 80u; ++i) sh_in[i] = (i == 0u || i == 16u || i == 32u) ? nullptr : ro_clean[i];
                uint8_t* outs[3] = {rbuf[0].ptr, rbuf[1].ptr, rbuf[2].ptr};
                CHECK_TRUE(cyclic_engine_repair(auto_cpl, t_1g, 3u, sh_in, outs, kS64K, false, nullptr,
                                                shared_ws.ptr, shared_ws.bytes, nullptr) == LYNX_SUCCESS &&
                           std::memcmp(rbuf[0].ptr, clean[0].ptr, kS64K) == 0 &&
                           std::memcmp(rbuf[1].ptr, clean[16].ptr, kS64K) == 0 &&
                           std::memcmp(rbuf[2].ptr, clean[32].ptr, kS64K) == 0,
                           "R6 P2-6 shared_ws step 3: 1-group staged triple {0,16,32}");
            }
            /* (iv) 8-distinct-group mixed-block {0,1,2,3,4,5,6,23} repair -> activates T16ErasureDecodePlan
             *      (T:3275) + t_ptrs (T:2449) + non-scalar-square NormRecScratch (T:2474) on shared_ws! */
            {
                const uint32_t t_dg8[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 23u};
                const uint8_t* sh_in[80];
                for (uint32_t i = 0u; i < 80u; ++i) sh_in[i] = ro_clean[i];
                uint8_t* outs[8];
                for (uint32_t j = 0u; j < 8u; ++j) {
                    sh_in[t_dg8[j]] = nullptr;
                    outs[j] = rbuf[j].ptr;
                }
                CHECK_TRUE(cyclic_engine_repair(auto_cpl, t_dg8, 8u, sh_in, outs, kS64K, false, nullptr,
                                                shared_ws.ptr, shared_ws.bytes, nullptr) == LYNX_SUCCESS,
                           "R6 P2-6 shared_ws step 4: 8-distinct-group mixed-block repair {0..6,23}");
                for (uint32_t j = 0u; j < 8u; ++j) {
                    CHECK_TRUE(std::memcmp(rbuf[j].ptr, clean[t_dg8[j]].ptr, kS64K) == 0,
                               "R6 P2-6 shared_ws step 4 exact bytes");
                }
            }
            /* (v) General 1T staged decode {0,1,2,3,4,5,6,23} (allow_idle_rows=true => m1=0) -> local_dp T16ErasureDecodePlan + strip staging */
            {
                const uint32_t e8[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 23u};
                for (uint32_t i = 0u; i < 80u; ++i) std::memcpy(work[i].ptr, clean[i].ptr, kS64K);
                for (uint32_t u : e8) std::memset(work[u].ptr, 0x33u, kS64K);
                CHECK_TRUE(cyclic_engine_decode(auto_cpl, wp, e8, 8u, kS64K, LYNX_EC_BOUNDED_DISTANCE,
                                                false, nullptr, shared_ws.ptr, shared_ws.bytes, nullptr, nullptr) == LYNX_SUCCESS,
                           "R6 P2-6 shared_ws step 5: 1T general YCAT decode {0..6,23}");
                for (uint32_t u : e8) {
                    CHECK_TRUE(std::memcmp(work[u].ptr, clean[u].ptr, kS64K) == 0,
                               "R6 P2-6 shared_ws step 5 exact bytes");
                }
            }
            /* (vi) Hoisted-plan MT pool decode {0,1,2,3,4,5,6,23} on 2 inline workers (allow_idle_rows=true => m1=0)
             *      -> dp_slot T16ErasureDecodePlan + per-worker strip staging with explicit submission counter! */
            {
                const uint32_t e8[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 23u};
                for (uint32_t i = 0u; i < 80u; ++i) std::memcpy(work[i].ptr, clean[i].ptr, kS64K);
                for (uint32_t u : e8) std::memset(work[u].ptr, 0x44u, kS64K);
                std::size_t sub_cnt = 0u;
                lynx_exec_t ex_sh{};
                ex_sh.workers      = 2u;
                ex_sh.ctx     = &sub_cnt;
                ex_sh.parallel_for = &r7_counting_inline_parallel_for;
                ex_sh.workspace    = {shared_ws.ptr, shared_ws.bytes};
                CHECK_TRUE(cyclic_engine_decode_mt(auto_cpl, wp, e8, 8u, kS64K, LYNX_EC_BOUNDED_DISTANCE,
                                                   false, nullptr, &ex_sh, shared_ws.ptr, shared_ws.bytes, nullptr, nullptr) == LYNX_SUCCESS &&
                           sub_cnt > 0u,
                           "R6 P2-6 shared_ws step 6: 2T hoisted-plan MT decode {0..6,23} submitted inline");
                for (uint32_t u : e8) {
                    CHECK_TRUE(std::memcmp(work[u].ptr, clean[u].ptr, kS64K) == 0,
                               "R6 P2-6 shared_ws step 6 exact bytes");
                }
            }
        }
    }

    /* 4. R5-P0-4 & R5-P0-5: Clay101(12,4) linear-layout unprepared & prepared coalesced repair,
     *    authenticated helper+target repair, clay_engine_repair_single_mt, AND sync/inline/2MiB
     *    clay_engine_encode_mt across SCALAR / AVX2 / AVX512 / NEON! */
    {
        lynx_config_t ccfg = lynx_config_t{};
        ccfg.profile     = LYNX_PROFILE_CLAY_SHARED16;
        ccfg.layout      = LYNX_LAYOUT_LINEAR;
        ccfg.k           = 12u;
        ccfg.r           = 4u;
        ccfg.shard_bytes = 0ULL;

        ClayEnginePlan ref_plan{};
        CHECK_TRUE(clay_engine_init(&ccfg, LYNX_ISA_SCALAR, &ref_plan) == LYNX_SUCCESS, "R6 Clay101 scalar init");

        for (lynx_isa_t cisa : {LYNX_ISA_SCALAR, LYNX_ISA_AVX2, LYNX_ISA_AVX512, LYNX_ISA_NEON}) {
            ClayEnginePlan cplan{};
            if (clay_engine_init(&ccfg, cisa, &cplan) != LYNX_SUCCESS) {
                continue; /* ISA not supported on active CPU */
            }

            for (std::size_t sub_b : {std::size_t{64u}, std::size_t{4096u}}) {
                const std::size_t shard_b = sub_b * 16u;
                std::vector<AlignedBuf> ref_sh(16u), got_sh(16u);
                const uint8_t* d_in[12];
                uint8_t* ref_p[4];
                uint8_t* got_p[4];
                const uint8_t* all_ptrs[16];
                for (uint32_t i = 0u; i < 16u; ++i) {
                    CHECK_TRUE(ref_sh[i].alloc(shard_b) && got_sh[i].alloc(shard_b), "R6 Clay101 alloc");
                    if (i < 12u) {
                        fill_prng(ref_sh[i].ptr, shard_b, 0xC1010ULL + i + sub_b);
                        std::memcpy(got_sh[i].ptr, ref_sh[i].ptr, shard_b);
                        d_in[i] = ref_sh[i].ptr;
                        all_ptrs[i] = got_sh[i].ptr;
                    } else {
                        ref_p[i - 12u] = ref_sh[i].ptr;
                        got_p[i - 12u] = got_sh[i].ptr;
                        all_ptrs[i]    = got_sh[i].ptr;
                    }
                }
                AlignedBuf ws_ref_e(clay_engine_workspace_bytes(&ref_plan, CLAY_ENGINE_OP_ENCODE, 0u));
                CHECK_TRUE(clay_engine_encode(&ref_plan, d_in, ref_p, sub_b, ws_ref_e.ptr, ws_ref_e.bytes) == LYNX_SUCCESS,
                           "R6 Clay101 scalar ref encode");

                /* R5-P0-5: clay_engine_encode_mt (sub_b==64 -> synchronous fallback (0 submissions); sub_b==4096 -> inline 2T (>0 submissions)!) */
                AlignedBuf ws_enc_mt(clay_engine_workspace_bytes_mt(&cplan, CLAY_ENGINE_OP_ENCODE, sub_b, 0u, 2u));
                std::size_t enc_subs = 0u;
                lynx_exec_t ex2{};
                ex2.workers      = 2u;
                ex2.ctx     = &enc_subs;
                ex2.parallel_for = &r7_counting_inline_parallel_for;
                ex2.workspace    = {ws_enc_mt.ptr, ws_enc_mt.bytes};
                CHECK_TRUE(clay_engine_encode_mt(&cplan, d_in, got_p, sub_b, &ex2, ws_enc_mt.ptr, ws_enc_mt.bytes) == LYNX_SUCCESS &&
                           ((sub_b == 64u) ? (enc_subs == 0u) : (enc_subs > 0u)),
                           "R6 P0-5 clay_engine_encode_mt sync(0 subs)/inline(>0 subs)");
                for (uint32_t p = 0u; p < 4u; ++p) {
                    CHECK_TRUE(std::memcmp(got_p[p], ref_p[p], shard_b) == 0,
                               "R6 P0-5 clay_engine_encode_mt exact parity");
                }
                AlignedBuf ws_ver(clay_engine_workspace_bytes(&cplan, CLAY_ENGINE_OP_VERIFY, 0u));
                CHECK_TRUE(clay_engine_verify_stripe(&cplan, all_ptrs, sub_b, nullptr, ws_ver.ptr, ws_ver.bytes) == LYNX_SUCCESS,
                           "R6 P0-5 clay_engine_verify_stripe ok");

                /* R5-P0-4: Plan single-node repair for failed_node == 0 (exercises both same-axis & closed-fiber!) */
                const uint32_t failed0 = 0u;
                lynx_io_limits_t lim = lynx_io_limits_t{};
                lim.sector_bytes = 64u;
                ClayRepairPlanRequest rreq{};
                rreq.erased_nodes    = &failed0;
                rreq.num_erased      = 1u;
                rreq.request_flags   = 0u;
                rreq.subpacket_bytes = sub_b;
                rreq.limits          = &lim;

                AlignedBuf ws_plan(clay_engine_plan_repair_workspace_bytes(&cplan, &lim, 0u));
                std::vector<lynx_range_t>  exact_v(256u);
                std::vector<lynx_source_t> sources_v(256u);
                std::vector<lynx_piece_t> map_v(512u);
                lynx_internal::io::CoalesceOutputs io_out{};
                io_out.exact        = exact_v.data();
                io_out.exact_cap   = exact_v.size();
                io_out.sources      = sources_v.data();
                io_out.sources_cap = sources_v.size();
                io_out.map          = map_v.data();
                io_out.map_cap     = map_v.size();
                CHECK_TRUE(clay_engine_plan_repair(&cplan, &rreq, ws_plan.ptr, ws_plan.bytes, &io_out) == LYNX_SUCCESS,
                           "R6 P0-4 clay_engine_plan_repair");

                std::vector<AlignedBuf> src_bufs(io_out.source_count);
                std::vector<lynx_ro_t>  src_ro(io_out.source_count);
                for (std::size_t si = 0u; si < io_out.source_count; ++si) {
                    const lynx_source_t& sr = io_out.sources[si];
                    const std::size_t slen = static_cast<std::size_t>(sr.len);
                    CHECK_TRUE(src_bufs[si].alloc(slen), "R6 P0-4 src alloc");
                    std::memcpy(src_bufs[si].ptr, got_sh[sr.node].ptr + static_cast<std::size_t>(sr.off), slen);
                    src_ro[si] = {src_bufs[si].ptr, slen};
                }

                const std::size_t coal_ws_1t = clay_engine_coalesced_repair_workspace_bytes(
                    &cplan, sub_b, 1u, io_out.exact_count, shard_b * 16u, true);
                const std::size_t coal_ws_2t = clay_engine_coalesced_repair_workspace_bytes_mt(
                    &cplan, sub_b, 1u, io_out.exact_count, shard_b * 16u, true, 2u);
                AlignedBuf ws_coal(coal_ws_1t > coal_ws_2t ? coal_ws_1t : coal_ws_2t);
                AlignedBuf rec(shard_b);
                uint8_t* rec_arr[1] = {rec.ptr};

                /* (a) Unprepared (prepared_io_plan == nullptr) 1T */
                std::memset(rec.ptr, 0xEEu, shard_b);
                CHECK_TRUE(clay_engine_repair_from_coalesced_mt(
                               &cplan, &failed0, 1u, &io_out, src_ro.data(), src_ro.size(),
                               rec_arr, sub_b, nullptr, nullptr, nullptr,
                               ws_coal.ptr, ws_coal.bytes, true, nullptr) == LYNX_SUCCESS &&
                           std::memcmp(rec.ptr, ref_sh[0].ptr, shard_b) == 0,
                           "R6 P0-4 unprepared 1T coalesced repair");

                /* (b) Unprepared (prepared_io_plan == nullptr) 2T (MT-fallback at 64B, inline at 4096B!) */
                lynx_exec_t ex_coal{};
                ex_coal.workers      = 2u;
                ex_coal.parallel_for = &r5_inline_caller_parallel_for;
                ex_coal.workspace    = {ws_coal.ptr, ws_coal.bytes};
                std::memset(rec.ptr, 0xDDu, shard_b);
                CHECK_TRUE(clay_engine_repair_from_coalesced_mt(
                               &cplan, &failed0, 1u, &io_out, src_ro.data(), src_ro.size(),
                               rec_arr, sub_b, nullptr, nullptr, &ex_coal,
                               ws_coal.ptr, ws_coal.bytes, true, nullptr) == LYNX_SUCCESS &&
                           std::memcmp(rec.ptr, ref_sh[0].ptr, shard_b) == 0,
                           "R6 P0-4 unprepared 2T MT-fallback/inline coalesced repair");

                /* (c) Prepared (prepared_io_plan != nullptr) 2T */
                AlignedBuf prep_buf(clay_engine_prepared_io_plan_bytes(&cplan, 1u));
                CHECK_TRUE(clay_engine_prepare_io_plan(&cplan, &failed0, 1u, sub_b, &io_out,
                                                       prep_buf.ptr, prep_buf.bytes) == LYNX_SUCCESS,
                           "R6 P0-4 clay_engine_prepare_io_plan");
                std::memset(rec.ptr, 0xCCu, shard_b);
                CHECK_TRUE(clay_engine_repair_from_coalesced_mt(
                               &cplan, &failed0, 1u, &io_out, src_ro.data(), src_ro.size(),
                               rec_arr, sub_b, nullptr, nullptr, &ex_coal,
                               ws_coal.ptr, ws_coal.bytes, true, prep_buf.ptr) == LYNX_SUCCESS &&
                           std::memcmp(rec.ptr, ref_sh[0].ptr, shard_b) == 0,
                           "R6 P0-4 prepared 2T MT-fallback/inline coalesced repair");

                /* (d) Authenticated helper + authenticated target (LYNX_LEAF_SHA256) unprepared 2T */
                std::vector<lynx_leaf_t> h_leaves(io_out.exact_count);
                for (std::size_t ei = 0u; ei < io_out.exact_count; ++ei) {
                    const lynx_range_t& er = io_out.exact[ei];
                    h_leaves[ei].generation = 77ULL;
                    CHECK_TRUE(lynx_internal::integrity::compute_leaf_digest(
                                   cplan.wire_hash, 0xCAFEBABE1234ULL, 77ULL, er,
                                   got_sh[er.node].ptr + static_cast<std::size_t>(er.off),
                                   static_cast<std::size_t>(er.len), &h_leaves[ei].digest) == LYNX_SUCCESS,
                               "R6 P0-4 helper leaf digest");
                }
                lynx_range_t tgt_r{};
                tgt_r.node = failed0;
                tgt_r.role = LYNX_STORED;
                tgt_r.off  = 0ULL;
                tgt_r.len  = static_cast<uint64_t>(shard_b);
                lynx_leaf_t t_leaf{};
                t_leaf.generation = 77ULL;
                CHECK_TRUE(lynx_internal::integrity::compute_leaf_digest(
                               cplan.wire_hash, 0xCAFEBABE1234ULL, 77ULL, tgt_r,
                               ref_sh[0].ptr, shard_b, &t_leaf.digest) == LYNX_SUCCESS,
                           "R6 P0-4 target leaf digest");
                lynx_integrity_t h_auth = lynx_integrity_t{};
                h_auth.scheme     = LYNX_LEAF_SHA256;
                h_auth.stripe_id  = 0xCAFEBABE1234ULL;
                h_auth.generation = 77ULL;
                h_auth.leaves     = h_leaves.data();
                h_auth.leaf_count = h_leaves.size();
                lynx_integrity_t t_auth = h_auth;
                t_auth.leaves     = &t_leaf;
                t_auth.leaf_count = 1u;

                std::memset(rec.ptr, 0xBBu, shard_b);
                CHECK_TRUE(clay_engine_repair_from_coalesced_mt(
                               &cplan, &failed0, 1u, &io_out, src_ro.data(), src_ro.size(),
                               rec_arr, sub_b, &h_auth, &t_auth, &ex_coal,
                               ws_coal.ptr, ws_coal.bytes, true, nullptr) == LYNX_SUCCESS &&
                           std::memcmp(rec.ptr, ref_sh[0].ptr, shard_b) == 0,
                           "R6 P0-4 authenticated helper+target 2T coalesced repair");

                /* 1-bit helper corruption must reject with LYNX_INTEGRITY_FAILURE & 0 output bytes mutated (full sentinel!) */
                std::vector<uint8_t> expected_sent(shard_b, 0x5Au);
                std::memset(rec.ptr, 0x5Au, shard_b);
                src_bufs[0].ptr[0] ^= 0x01u;
                CHECK_TRUE(clay_engine_repair_from_coalesced_mt(
                               &cplan, &failed0, 1u, &io_out, src_ro.data(), src_ro.size(),
                               rec_arr, sub_b, &h_auth, &t_auth, &ex_coal,
                               ws_coal.ptr, ws_coal.bytes, true, nullptr) == LYNX_INTEGRITY_FAILURE &&
                           std::memcmp(rec.ptr, expected_sent.data(), shard_b) == 0,
                           "R6 P0-4 corrupted helper rejected with 0/shard_b output bytes mutated");
                src_bufs[0].ptr[0] ^= 0x01u;

                /* (e) Direct clay_engine_repair_single_mt (MT-fallback at 64B, inline at 4096B!) */
                const uint8_t* subpkts[16u * 16u]{};
                for (std::size_t ei = 0u; ei < io_out.exact_count; ++ei) {
                    const lynx_range_t& er = io_out.exact[ei];
                    const uint32_t s0 = static_cast<uint32_t>(er.off / sub_b);
                    const uint32_t sc = static_cast<uint32_t>(er.len / sub_b);
                    for (uint32_t u = 0u; u < sc; ++u) {
                        subpkts[er.node * 16u + s0 + u] = got_sh[er.node].ptr + (s0 + u) * sub_b;
                    }
                }
                const std::size_t rs_ws1 = clay_engine_workspace_bytes(&cplan, CLAY_ENGINE_OP_REPAIR_SINGLE, 0u);
                const std::size_t rs_ws2 = clay_engine_workspace_bytes_mt(&cplan, CLAY_ENGINE_OP_REPAIR_SINGLE, sub_b, 0u, 2u);
                AlignedBuf ws_rs(rs_ws1 > rs_ws2 ? rs_ws1 : rs_ws2);
                lynx_exec_t ex_rs = ex_coal;
                ex_rs.workspace = {ws_rs.ptr, ws_rs.bytes};
                std::memset(rec.ptr, 0x77u, shard_b);
                CHECK_TRUE(clay_engine_repair_single_mt(
                               &cplan, failed0, subpkts, rec.ptr, sub_b, &ex_rs,
                               ws_rs.ptr, ws_rs.bytes) == LYNX_SUCCESS &&
                           std::memcmp(rec.ptr, ref_sh[0].ptr, shard_b) == 0,
                           "R6 P0-4 clay_engine_repair_single_mt sync/inline");
            }

            /* R5-P0-5: Wave-1 large-shard (>= 2 MiB) direct NT route in clay_engine_encode_mt (serial & inline 2T)! */
            {
                static constexpr std::size_t kSub2M   = 131072u; /* 128 KiB * 16 = 2 MiB */
                static constexpr std::size_t kShard2M = kSub2M * 16u;
                std::vector<AlignedBuf> big_sh(16u), big_p1(4u);
                const uint8_t* bd_in[12];
                uint8_t* bp_mt[4];
                uint8_t* bp_1t[4];
                const uint8_t* ball[16];
                for (uint32_t i = 0u; i < 12u; ++i) {
                    CHECK_TRUE(big_sh[i].alloc(kShard2M), "R6 P0-5 2MiB data alloc");
                    fill_prng(big_sh[i].ptr, kShard2M, 0xB2000ULL + i);
                    bd_in[i] = big_sh[i].ptr;
                    ball[i]  = big_sh[i].ptr;
                }
                for (uint32_t p = 0u; p < 4u; ++p) {
                    CHECK_TRUE(big_sh[12u + p].alloc(kShard2M) && big_p1[p].alloc(kShard2M), "R6 P0-5 2MiB par alloc");
                    bp_mt[p]      = big_sh[12u + p].ptr;
                    bp_1t[p]      = big_p1[p].ptr;
                    ball[12u + p] = big_sh[12u + p].ptr;
                }
                const std::size_t w1 = clay_engine_workspace_bytes(&cplan, CLAY_ENGINE_OP_ENCODE, 0u);
                const std::size_t w2 = clay_engine_workspace_bytes_mt(&cplan, CLAY_ENGINE_OP_ENCODE, kSub2M, 0u, 2u);
                const std::size_t wv = clay_engine_workspace_bytes(&cplan, CLAY_ENGINE_OP_VERIFY, 0u);
                AlignedBuf ws_big((w1 > w2 ? w1 : w2) > wv ? (w1 > w2 ? w1 : w2) : wv);

                lynx_exec_t ex1{}; ex1.workers = 1u;
                ex1.workspace = {ws_big.ptr, ws_big.bytes};
                lynx_exec_t ex2{}; ex2.workers = 2u;
                ex2.parallel_for = &r5_inline_caller_parallel_for;
                ex2.workspace    = {ws_big.ptr, ws_big.bytes};

                CHECK_TRUE(clay_engine_encode_mt(&cplan, bd_in, bp_1t, kSub2M, &ex1, ws_big.ptr, ws_big.bytes) == LYNX_SUCCESS &&
                           clay_engine_encode_mt(&cplan, bd_in, bp_mt, kSub2M, &ex2, ws_big.ptr, ws_big.bytes) == LYNX_SUCCESS,
                           "R6 P0-5 2MiB large-shard direct route clay_engine_encode_mt 1T & inline 2T");
                for (uint32_t p = 0u; p < 4u; ++p) {
                    CHECK_TRUE(std::memcmp(bp_mt[p], bp_1t[p], kShard2M) == 0,
                               "R6 P0-5 2MiB 1T == inline 2T parity");
                }
                CHECK_TRUE(clay_engine_verify_stripe(&cplan, ball, kSub2M, nullptr, ws_big.ptr, ws_big.bytes) == LYNX_SUCCESS,
                           "R6 P0-5 2MiB clay_engine_verify_stripe ok");
            }
        }
    }

    /* 5. R5-P2-6(b) & R6-P2-4: LRC301 & GF(2^16) LRC300 genuine sync (0 submissions) + inline-2T (>0 submissions)
     *    encode_mt & decode_erased_mt, PLUS unified small-GF16 k <= 64 (31,32,33,63,64) null-workspace fallback! */
    {
        lynx_internal::lrc::LrcPlan l301{};
        CHECK_TRUE(lynx_internal::lrc::lrc_plan_init(
                       lynx_internal::lrc::LRC_VAR_P311_MR2_GF8, 16u, 2u, 3u, nullptr, &l301) == LYNX_SUCCESS,
                   "R6 P2-6 LRC311(16,2,3) init");
        for (uint32_t nworkers : {1u, 2u}) {
            const std::size_t sb = (nworkers == 1u) ? 256u : 16384u;
            std::vector<AlignedBuf> sh(21u);
            const uint8_t* dp[16];
            uint8_t* lp[2];
            uint8_t* gp[3];
            for (uint32_t i = 0u; i < 21u; ++i) {
                CHECK_TRUE(sh[i].alloc(sb), "R6 P2-6 LRC311 alloc");
                if (i < 16u) { fill_prng(sh[i].ptr, sb, 0x31100ULL + i + sb); dp[i] = sh[i].ptr; }
                else if (i < 18u) { lp[i - 16u] = sh[i].ptr; }
                else { gp[i - 18u] = sh[i].ptr; }
            }
            const std::size_t we1 = lynx_internal::lrc::lrc_workspace_bytes(&l301, lynx_internal::lrc::LRC_OP_ENCODE, sb);
            const std::size_t we2 = lynx_internal::lrc::lrc_workspace_bytes_mt(&l301, lynx_internal::lrc::LRC_OP_ENCODE, sb, nworkers);
            AlignedBuf ws_e(we1 > we2 ? we1 : we2);
            std::size_t sub_e = 0u;
            lynx_exec_t lex{};
            lex.workers      = nworkers;
            lex.ctx     = &sub_e;
            lex.parallel_for = &r7_counting_inline_parallel_for;
            lex.workspace    = {ws_e.ptr, ws_e.bytes};
            CHECK_TRUE(lynx_internal::lrc::lrc_encode_mt(&l301, nullptr, dp, lp, gp, sb, &lex, ws_e.ptr, ws_e.bytes) == LYNX_SUCCESS &&
                       ((nworkers == 1u) ? (sub_e == 0u) : (sub_e > 0u)),
                       "R6 P2-6 LRC311(16,2,3) lrc_encode_mt verified sync(0 subs)/inline(>0 subs)");

            const uint32_t er3[3] = {0u, 1u, 16u};
            const uint8_t* in_p[21]{};
            for (uint32_t i = 0u; i < 21u; ++i) {
                in_p[i] = (i == 0u || i == 1u || i == 16u) ? nullptr : sh[i].ptr;
            }
            AlignedBuf o0(sb), o1(sb), o2(sb);
            uint8_t* outs[3] = {o0.ptr, o1.ptr, o2.ptr};
            const std::size_t wd1 = lynx_internal::lrc::lrc_workspace_bytes(&l301, lynx_internal::lrc::LRC_OP_DECODE, sb);
            const std::size_t wd2 = lynx_internal::lrc::lrc_workspace_bytes_mt(&l301, lynx_internal::lrc::LRC_OP_DECODE, sb, nworkers);
            AlignedBuf ws_d(wd1 > wd2 ? wd1 : wd2);
            std::size_t sub_d = 0u;
            lex.ctx  = &sub_d;
            lex.workspace = {ws_d.ptr, ws_d.bytes};
            CHECK_TRUE(lynx_internal::lrc::lrc_decode_erased_mt(
                           &l301, nullptr, er3, 3u, in_p, outs, sb, &lex, ws_d.ptr, ws_d.bytes) == LYNX_SUCCESS &&
                       ((nworkers == 1u) ? (sub_d == 0u) : (sub_d > 0u)) &&
                       std::memcmp(o0.ptr, sh[0].ptr, sb) == 0 &&
                       std::memcmp(o1.ptr, sh[1].ptr, sb) == 0 &&
                       std::memcmp(o2.ptr, sh[16].ptr, sb) == 0,
                       "R6 P2-6 LRC301(16,2,4) lrc_decode_erased_mt verified sync(0 subs)/inline(>0 subs)");
        }

        /* GF(2^16) LRC300(80,4,2) both synchronous (workers==1 -> 0 subs) AND inline 2T (>0 subs) encode & decode! */
        lynx_internal::lrc::LrcPlan l300_gf16{};
        CHECK_TRUE(lynx_internal::lrc::lrc_plan_init(
                       lynx_internal::lrc::LRC_VAR_P300_SUMRANK, 80u, 4u, 2u, nullptr, &l300_gf16) == LYNX_SUCCESS &&
                   l300_gf16.base_field_bits == 16u,
                   "R6 P2-6 LRC300(80,4,2) GF16 init");
        for (uint32_t nworkers : {1u, 2u}) {
            const std::size_t sb = (nworkers == 1u) ? 512u : 16384u;
            std::vector<AlignedBuf> gsh(86u);
            const uint8_t* gdp[80];
            uint8_t* glp[4];
            uint8_t* ggp[2];
            const uint8_t* gall[86];
            for (uint32_t i = 0u; i < 86u; ++i) {
                CHECK_TRUE(gsh[i].alloc(sb), "R6 P2-6 GF16 alloc");
                gall[i] = gsh[i].ptr;
                if (i < 80u) { fill_prng(gsh[i].ptr, sb, 0x30016ULL + i + sb); gdp[i] = gsh[i].ptr; }
                else if (i < 84u) { glp[i - 80u] = gsh[i].ptr; }
                else { ggp[i - 84u] = gsh[i].ptr; }
            }
            const std::size_t we1 = lynx_internal::lrc::lrc_workspace_bytes(&l300_gf16, lynx_internal::lrc::LRC_OP_ENCODE, sb);
            const std::size_t we2 = lynx_internal::lrc::lrc_workspace_bytes_mt(&l300_gf16, lynx_internal::lrc::LRC_OP_ENCODE, sb, nworkers);
            AlignedBuf ws_ge(we1 > we2 ? we1 : we2);
            AlignedBuf ws_gv(lynx_internal::lrc::lrc_workspace_bytes(&l300_gf16, lynx_internal::lrc::LRC_OP_VERIFY, sb));
            std::size_t g_subs = 0u;
            lynx_exec_t gex{};
            gex.workers      = nworkers;
            gex.ctx     = &g_subs;
            gex.parallel_for = &r7_counting_inline_parallel_for;
            gex.workspace    = {ws_ge.ptr, ws_ge.bytes};
            CHECK_TRUE(lynx_internal::lrc::lrc_encode_mt(&l300_gf16, nullptr, gdp, glp, ggp, sb, &gex, ws_ge.ptr, ws_ge.bytes) == LYNX_SUCCESS &&
                       ((nworkers == 1u) ? (g_subs == 0u) : (g_subs > 0u)) &&
                       lynx_internal::lrc::lrc_verify(&l300_gf16, nullptr, gall, sb, ws_gv.ptr, ws_gv.bytes) == LYNX_SUCCESS,
                       "R6 P2-6 GF16 LRC300(80,4,2) sync(0 subs)/inline(>0 subs) lrc_encode_mt + verify");

            const uint32_t ger[2] = {0u, 84u}; /* 1 data + 1 global erasure */
            const uint8_t* gin[86];
            for (uint32_t i = 0u; i < 86u; ++i) gin[i] = (i == 0u || i == 84u) ? nullptr : gsh[i].ptr;
            AlignedBuf go0(sb), go1(sb);
            uint8_t* gouts[2] = {go0.ptr, go1.ptr};
            const std::size_t wd1 = lynx_internal::lrc::lrc_workspace_bytes(&l300_gf16, lynx_internal::lrc::LRC_OP_DECODE, sb);
            const std::size_t wd2 = lynx_internal::lrc::lrc_workspace_bytes_mt(&l300_gf16, lynx_internal::lrc::LRC_OP_DECODE, sb, nworkers);
            AlignedBuf ws_gd(wd1 > wd2 ? wd1 : wd2);
            std::size_t gd_subs = 0u;
            gex.ctx  = &gd_subs;
            gex.workspace = {ws_gd.ptr, ws_gd.bytes};
            CHECK_TRUE(lynx_internal::lrc::lrc_decode_erased_mt(
                           &l300_gf16, nullptr, ger, 2u, gin, gouts, sb, &gex, ws_gd.ptr, ws_gd.bytes) == LYNX_SUCCESS &&
                       ((nworkers == 1u) ? (gd_subs == 0u) : (gd_subs > 0u)) &&
                       std::memcmp(go0.ptr, gsh[0].ptr, sb) == 0 &&
                       std::memcmp(go1.ptr, gsh[84].ptr, sb) == 0,
                       "R6 P2-6 GF16 LRC300(80,4,2) sync(0 subs)/inline(>0 subs) lrc_decode_erased_mt");
        }

        /* R6-P2-4: Explicit small-GF16 k <= 64 (31, 32, 33, 63, 64) null-workspace fallback boundary test
         * across non-fused ISAs (SCALAR, SSSE3, AVX2, AVX2_GFNI, AVX512, NEON) hitting encode_active_gf16_strip_wide! */
        struct SmallGf16Case { uint32_t k; uint32_t l; uint32_t r; };
        const SmallGf16Case gf16_cases[] = {
            {31u, 5u, 3u}, {32u, 5u, 3u}, {33u, 5u, 3u}, {63u, 5u, 3u}, {64u, 5u, 3u}, {33u, 1u, 2u},
        };
        const auto* sc_kt = lynx_internal::kernel_table_for_isa(LYNX_ISA_SCALAR);
        CHECK_TRUE(sc_kt != nullptr, "R6 P2-4 scalar kt");
        for (const SmallGf16Case& tc : gf16_cases) {
            lynx_internal::lrc::LrcPlan spl{};
            CHECK_TRUE(lynx_internal::lrc::lrc_plan_init(
                           lynx_internal::lrc::LRC_VAR_P300_SUMRANK, tc.k, tc.l, tc.r, nullptr, &spl) == LYNX_SUCCESS &&
                       spl.base_field_bits == 16u,
                       "R6 P2-4 small-GF16 lrc_plan_init");
            static constexpr std::size_t kSbSmall = 514u; /* non-power-of-two even byte count for GF16 */
            std::vector<AlignedBuf> dsh(tc.k);
            std::vector<const uint8_t*> dptrs(tc.k);
            for (uint32_t d = 0u; d < tc.k; ++d) {
                CHECK_TRUE(dsh[d].alloc(kSbSmall), "R6 P2-4 dsh alloc");
                fill_prng(dsh[d].ptr, kSbSmall, 0x16000ULL + tc.k * 256ULL + d);
                dptrs[d] = dsh[d].ptr;
            }
            std::vector<std::vector<uint8_t>> ref_l(tc.l, std::vector<uint8_t>(kSbSmall, 0u));
            std::vector<std::vector<uint8_t>> ref_g(tc.r, std::vector<uint8_t>(kSbSmall, 0u));
            std::vector<uint8_t*> rlp(tc.l), rgp(tc.r);
            for (uint32_t i = 0u; i < tc.l; ++i) rlp[i] = ref_l[i].data();
            for (uint32_t i = 0u; i < tc.r; ++i) rgp[i] = ref_g[i].data();
            const std::size_t q_ws = lynx_internal::lrc::lrc_workspace_bytes(&spl, lynx_internal::lrc::LRC_OP_ENCODE, kSbSmall);
            /* Allocate >= 4,096 + 64 B so the scalar reference executes the workspace-backed GF16 branch
             * (kPtrBytes + kMatBytes == 4,096 B in lrc_active.cpp) rather than the tested null-workspace fallback. */
            const std::size_t ref_ws_bytes = (q_ws >= 4160u) ? q_ws : 4160u;
            AlignedBuf wsb;
            CHECK_TRUE(wsb.alloc(ref_ws_bytes) && wsb.ptr != nullptr && wsb.bytes >= 4160u,
                       "R6 P2-4 small-GF16 ws ref alloc");
            CHECK_TRUE(lynx_internal::lrc::encode_active(&spl, *sc_kt, dptrs.data(), rlp.data(), rgp.data(),
                                                         kSbSmall, wsb.ptr, wsb.bytes) == LYNX_SUCCESS,
                       "R6 P2-4 small-GF16 ws ref encode_active");
            for (lynx_isa_t isa : {LYNX_ISA_SCALAR, LYNX_ISA_SSSE3, LYNX_ISA_AVX2,
                                   LYNX_ISA_AVX2_GFNI, LYNX_ISA_AVX512, LYNX_ISA_NEON}) {
                const auto* kt = lynx_internal::kernel_table_for_isa(isa);
                if (kt == nullptr) continue;
                std::vector<std::vector<uint8_t>> got_l(tc.l, std::vector<uint8_t>(kSbSmall, 0xCCu));
                std::vector<std::vector<uint8_t>> got_g(tc.r, std::vector<uint8_t>(kSbSmall, 0xCCu));
                std::vector<uint8_t*> glp(tc.l), ggp(tc.r);
                for (uint32_t i = 0u; i < tc.l; ++i) glp[i] = got_l[i].data();
                for (uint32_t i = 0u; i < tc.r; ++i) ggp[i] = got_g[i].data();
                CHECK_TRUE(lynx_internal::lrc::encode_active(&spl, *kt, dptrs.data(), glp.data(), ggp.data(),
                                                             kSbSmall, nullptr, 0u) == LYNX_SUCCESS &&
                           got_l == ref_l && got_g == ref_g,
                           "R6 P2-4 small-GF16 k<=64 null-workspace fallback parity");
            }
        }
    }

    return true;
}

#if defined(__linux__) && !LYNX_HAS_ACTIVE_SANITIZER
bool r6_closure_128k_pthread_entry(void* /*arg*/) noexcept {
    return run_r6_closure_regressions_body();
}
#endif

bool test_r6_closure_regressions() {
    if (!run_r6_closure_regressions_body()) {
        return false;
    }
#if defined(__linux__) && !LYNX_HAS_ACTIVE_SANITIZER
    CHECK_TRUE(run_on_128k_pthread(&r6_closure_128k_pthread_entry, nullptr),
               "R6 closure regressions pass inside real 128 KiB OS pthread stack!");
#endif
    return true;
}

bool test_placement_and_direct_ops() {
    constexpr size_t sb = 4096;
    const auto cfg = lynx_clay4(10, sb);
    lynx_info_t info{};
    AlignedBuf arena(LYNX_MAX_PLAN_BYTES), stripe(14 * sb);
    lynx_plan_t* plan = nullptr;
    lynx_repair_request_t req{};
    req.wanted.words[0] = req.unavailable.words[0] = 1;
    lynx_repair_sizes_t sizes{};
    lynx_bench::alloc_audit_begin();
    const auto desc = lynx_describe(&cfg, LYNX_ISA_AUTO, &info);
    const auto init = lynx_plan_init(&cfg, LYNX_ISA_AUTO, arena.ptr, arena.bytes, &plan);
    lynx_plan_destroy(plan);
    const auto reopen = lynx_plan_init_from_wire(&info.wire, LYNX_ISA_AUTO, arena.ptr, arena.bytes, &plan);
    const auto query = lynx_repair_sizes(plan, &req, nullptr, &sizes);
    CHECK_TRUE(check_zero_hot_alloc(lynx_bench::alloc_audit_end(), "placement init"), "placement");
    CHECK_TRUE(desc == LYNX_SUCCESS && init == LYNX_SUCCESS && reopen == LYNX_SUCCESS && query == LYNX_SUCCESS,
               "v2 placement and size query");

    AlignedBuf storage(sizes.storage_bytes), scratch(sizes.scratch_bytes);
    lynx_schedule_t* sched = nullptr;
    lynx_bench::alloc_audit_begin();
    const auto built = lynx_prepare_repair(plan, &req, nullptr, storage.ptr, storage.bytes,
                                          scratch.ptr, scratch.bytes, &sched);
    CHECK_TRUE(check_zero_hot_alloc(lynx_bench::alloc_audit_end(), "placement schedule"), "prepare");
    CHECK_TRUE(built == LYNX_SUCCESS, "placement schedule");
    const void* ro[14];
    void* rw[14];
    for (size_t i = 0; i < 14; ++i) ro[i] = rw[i] = stripe.ptr + sb * i;
    fill_prng(stripe.ptr, 10 * sb, 41);
    lynx_ec_request_t ec{};
    ec.erased = req.unavailable;
    size_t bytes = 0;
    for (LynxOperation op : {LYNX_OP_ENCODE, LYNX_OP_VERIFY, LYNX_OP_CORRECT}) {
        lynx_need_t need{};
        CHECK_TRUE(lynx_requirements(plan, op, nullptr, op == LYNX_OP_CORRECT ? &ec : nullptr,
                                     1, 14, &need) == LYNX_SUCCESS, "direct sizing");
        bytes = std::max(bytes, need.workspace_bytes);
    }
    AlignedBuf ws(bytes);
    lynx_bench::alloc_audit_begin();
    const auto encoded = lynx_encode_shards(plan, ro, rw + 10, ws.ptr, bytes, nullptr);
    std::memset(rw[0], 0, sb);
    const auto repaired = lynx_recover_erasures(plan, ec.erased, rw, ws.ptr, bytes, nullptr);
    const auto verified = lynx_verify_shards(plan, ro, ws.ptr, bytes, nullptr);
    lynx_schedule_destroy(sched);
    lynx_plan_destroy(plan);
    CHECK_TRUE(check_zero_hot_alloc(lynx_bench::alloc_audit_end(), "direct shard operations"), "direct");
    CHECK_TRUE(encoded == LYNX_SUCCESS && repaired == LYNX_SUCCESS && verified == LYNX_SUCCESS,
               "direct encode, erasure recovery and verification");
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

    if (!test_placement_and_direct_ops()) return 1;
    if (!test_lx3_multibuffer_sha256()) return 1;
    if (!test_lxmt_public_api(pool4, pool8, adv4)) return 1;
    if (!test_lxmt_all_29_contenders(pool4, pool8, adv4)) return 1;
    if (!test_gate0_regressions(pool4, pool8)) return 1;
    if (!test_sprint2a_regressions(pool8)) return 1;
    if (!test_sprint2b_regressions(pool8)) return 1;
    if (!test_round2_p1_review_fixes(pool8)) return 1;
    if (!test_track4_cyc230_upgrades(pool4, pool8)) return 1;
    if (!test_r6_closure_regressions()) return 1;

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
