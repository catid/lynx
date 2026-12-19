/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * test_clay_pair16.cpp — Comprehensive verification suite for strictly opt-in
 * Profile 101 (LYNX_CLAY_SHARED16, 16+4, LYNX_SHARED_ROTATE) LYNX_PAIR
 * 16-helper two-node repair:
 *   1. Exhaustive C(20,4)=4,845 4-erasure MDS check & 190/190 PAIR16 schedules
 *   2. Exhaustive 190/190 multi-ISA SOURCE_SLOTS & EXACT_SLOTS + 0-alloc audit
 *   3. LYNX_REPAIR_AUTO (0) & LYNX_FULL 18-helper byte-identical non-mutation
 *   4. Fail-closed LYNX_UNSUPPORTED / LYNX_INVALID_ARGUMENT negative checks
 *   5. Anti-forgery provenance enforcement (AUTO/FULL/direct/corrupted magic)
 *   6. Fragmented/overlapping regions & hybrid resident+region union coverage
 *   7. Single & double hard-excluded survivor deterministic omission
 *   8. Triple hard-excluded survivor & max_helpers / max_bytes fail-closed checks
 *   9. lynx_rebind_io provenance preservation & dropped-helper rejection
 *  10. LYNX_LEAF_SHA256 helper & target Verify-Then-Commit atomicity
 *  11. Strict subset wanted={e0}/{e1} & +17B misaligned 8-worker MT parity
 */

#define LYNX_BENCH_DEFINE_ALLOC_WRAP_IMPL 1
#include "../../bench/common/lynx_bench_alloc_audit.hpp"

#include "lynx/lynx.h"
#include "lynx/lynx.hpp"
#include "core/lynx_internal.hpp"
#include "integrity/lynx_sha256.hpp"
#include "io/lynx_io_coalescer.hpp"
#include "profiles/clay/clay_engine.hpp"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

uint64_t g_checks = 0u;
uint64_t g_fails  = 0u;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "[FAIL] test_clay_pair16.cpp:%d: %s\n", line, expr);
    }
}

void require_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "[FATAL] test_clay_pair16.cpp:%d: %s\n", line, expr);
        std::exit(1);
    }
}

#define CHECK(expr)   check_impl(static_cast<bool>(expr), #expr, __LINE__)
#define REQUIRE(expr) require_impl(static_cast<bool>(expr), #expr, __LINE__)

static_assert(sizeof(lynx_clay::ClayRepairPlanRequest) == 48u || sizeof(void*) != 8u,
              "ClayRepairPlanRequest ABI size must remain 48 B on 64-bit targets");

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed) : s(seed ? seed : UINT64_C(0x9E3779B97F4A7C15)) {}
    uint64_t next() noexcept {
        uint64_t x = s;
        x ^= x << 13u;
        x ^= x >> 7u;
        x ^= x << 17u;
        s = x;
        return x;
    }
    void fill(uint8_t* p, std::size_t n) noexcept {
        std::size_t i = 0u;
        while (i + 8u <= n) {
            const uint64_t v = next();
            std::memcpy(p + i, &v, 8u);
            i += 8u;
        }
        if (i < n) {
            const uint64_t v = next();
            std::memcpy(p + i, &v, n - i);
        }
    }
};

struct AlignedMem {
    uint8_t*    raw  = nullptr;
    uint8_t*    ptr  = nullptr;
    std::size_t size = 0u;

    AlignedMem() = default;
    explicit AlignedMem(std::size_t bytes, uint8_t fill_byte = 0u, std::size_t misalign = 0u) {
        reset(bytes, fill_byte, misalign);
    }
    ~AlignedMem() { release(); }
    AlignedMem(const AlignedMem&)            = delete;
    AlignedMem& operator=(const AlignedMem&) = delete;
    AlignedMem(AlignedMem&& o) noexcept : raw(o.raw), ptr(o.ptr), size(o.size) {
        o.raw  = nullptr;
        o.ptr  = nullptr;
        o.size = 0u;
    }
    AlignedMem& operator=(AlignedMem&& o) noexcept {
        if (this != &o) {
            release();
            raw    = o.raw;
            ptr    = o.ptr;
            size   = o.size;
            o.raw  = nullptr;
            o.ptr  = nullptr;
            o.size = 0u;
        }
        return *this;
    }
    void release() noexcept {
        if (raw) {
            std::free(raw);
            raw  = nullptr;
            ptr  = nullptr;
            size = 0u;
        }
    }
    void reset(std::size_t bytes, uint8_t fill_byte = 0u, std::size_t misalign = 0u) {
        release();
        const std::size_t alloc_sz = bytes + 128u + misalign;
        raw = static_cast<uint8_t*>(std::malloc(alloc_sz));
        REQUIRE(raw != nullptr);
        const std::uintptr_t base = (reinterpret_cast<std::uintptr_t>(raw) + 63u) & ~std::uintptr_t{63u};
        ptr  = reinterpret_cast<uint8_t*>(base + misalign);
        size = bytes;
        if (bytes > 0u) {
            std::memset(ptr, fill_byte, bytes);
        }
    }
};

void mask_set(lynx_mask_t* m, uint32_t bit) noexcept {
    m->words[bit >> 6u] |= (UINT64_C(1) << (bit & 63u));
}

bool mask_get(const lynx_mask_t& m, uint32_t bit) noexcept {
    return ((m.words[bit >> 6u] >> (bit & 63u)) & UINT64_C(1)) != 0u;
}

lynx_config_t make_clay101_16_4_cfg(uint64_t shard_bytes, LynxLayout layout = LYNX_SHARED_ROTATE) noexcept {
    lynx_config_t cfg = lynx::zero_init<lynx_config_t>();
    cfg.family           = LYNX_CODE_CLAY;
    cfg.profile          = LYNX_CLAY_SHARED16;
    cfg.k                = 16u;
    cfg.r                = 4u;
    cfg.l                = 0u;
    cfg.shard_bytes      = shard_bytes;
    cfg.layout           = layout;
    cfg.layout_parameter = 0u;
    return cfg;
}

struct SimplePool {
    uint32_t num_threads = 8u;
    static void LYNX_CALL run(void* ctx, uint32_t workers, std::size_t count,
                              void (*task)(void*, uint32_t, std::size_t, std::size_t), void* task_ctx) noexcept {
        (void)ctx;
        if (workers <= 1u || count <= 1u) {
            task(task_ctx, 0u, 0u, count);
            return;
        }
        const uint32_t w = (static_cast<std::size_t>(workers) < count)
                               ? workers
                               : static_cast<uint32_t>(count);
        std::atomic<std::size_t> next_idx{0u};
        std::vector<std::thread> threads;
        threads.reserve(w - 1u);
        auto worker_fn = [&](uint32_t wid) {
            for (;;) {
                const std::size_t i = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (i >= count) break;
                task(task_ctx, wid, i, i + 1u);
            }
        };
        for (uint32_t t = 1u; t < w; ++t) {
            threads.emplace_back(worker_fn, t);
        }
        worker_fn(0u);
        for (auto& th : threads) {
            th.join();
        }
    }
};

/* -------------------------------------------------------------------------- */
/* 1. Exhaustive C(20, 4) = 4,845 4-Erasure MDS & 190/190 Schedule Audit      */
/* -------------------------------------------------------------------------- */
void test_exhaustive_4845_mds_and_auto_full_invariance() {
    const std::size_t sb = 1024u; /* 16 * 64 B */
    const lynx_config_t cfg = make_clay101_16_4_cfg(sb);
    lynx_info_t info = lynx::zero_init<lynx_info_t>();
    REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS);

    AlignedMem pm(static_cast<std::size_t>(info.plan_bytes));
    LynxPlan* plan = nullptr;
    REQUIRE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, pm.ptr, pm.size, &plan) == LYNX_SUCCESS);

    XorShift64 rng(UINT64_C(0xC1A7101164000001));
    std::vector<AlignedMem> sh(20u);
    lynx_ro_t d_ro[16]{};
    lynx_rw_t p_rw[4]{};
    for (uint32_t i = 0u; i < 20u; ++i) {
        sh[i].reset(sb);
        if (i < 16u) {
            rng.fill(sh[i].ptr, sb);
            d_ro[i] = {sh[i].ptr, sb};
        } else {
            p_rw[i - 16u] = {sh[i].ptr, sb};
        }
    }

    AlignedMem ws(2u * 1024u * 1024u);
    lynx_in_t ein = lynx::zero_init<lynx_in_t>();
    ein.space = LYNX_EXACT_SLOTS; ein.buffers = d_ro; ein.count = 16u;
    lynx_out_t eout = lynx::zero_init<lynx_out_t>();
    eout.buffers = p_rw; eout.count = 4u;
    lynx_exec_t ex = lynx::zero_init<lynx_exec_t>();
    ex.workers = 1u; ex.workspace = {ws.ptr, ws.size};
    REQUIRE(lynx_encode(plan, &ein, &eout, &ex) == LYNX_SUCCESS);

    /* 1a. Exhaustive C(20, 4) = 4,845 4-erasure MDS check via lynx_clay::clay_engine_init/decode. */
    lynx_clay::ClayEnginePlan ceng{};
    REQUIRE(lynx_clay::clay_engine_init(&cfg, info.isa, &ceng) == LYNX_SUCCESS);

    AlignedMem rec_mem[4];
    uint8_t*   rec_ptrs[4];
    for (uint32_t i = 0u; i < 4u; ++i) {
        rec_mem[i].reset(sb);
        rec_ptrs[i] = rec_mem[i].ptr;
    }

    uint32_t quad_cnt = 0u;
    for (uint32_t a = 0u; a < 17u; ++a) {
        for (uint32_t b = a + 1u; b < 18u; ++b) {
            for (uint32_t c = b + 1u; c < 19u; ++c) {
                for (uint32_t d = c + 1u; d < 20u; ++d) {
                    const uint32_t E4[4] = {a, b, c, d};
                    const uint8_t* in_ptrs[20]{};
                    for (uint32_t h = 0u; h < 20u; ++h) {
                        if (h != a && h != b && h != c && h != d) {
                            in_ptrs[h] = sh[h].ptr;
                        }
                    }
                    REQUIRE(lynx_clay::clay_engine_decode(
                                &ceng, E4, 4u, in_ptrs, rec_ptrs, 64u, ws.ptr, ws.size) == LYNX_SUCCESS);
                    for (uint32_t u = 0u; u < 4u; ++u) {
                        REQUIRE(std::memcmp(rec_ptrs[u], sh[E4[u]].ptr, sb) == 0);
                    }
                    ++quad_cnt;
                }
            }
        }
    }
    REQUIRE(quad_cnt == 4845u);

    /* 1b. Exhaustive 190/190 AUTO vs FULL non-mutation + PAIR16 16-helper schedule validation. */
    AlignedMem st_auto(256u * 1024u), st_full(256u * 1024u), st_pair(256u * 1024u);
    AlignedMem sc_io(4u * 1024u * 1024u);
    uint32_t pair_cnt = 0u;
    for (uint32_t e0 = 0u; e0 < 19u; ++e0) {
        for (uint32_t e1 = e0 + 1u; e1 < 20u; ++e1) {
            ++pair_cnt;
            lynx_repair_request_t req_auto = lynx::zero_init<lynx_repair_request_t>();
            req_auto.method    = static_cast<LynxRepairMode>(0); /* LYNX_REPAIR_AUTO */
            req_auto.objective = LYNX_MIN_BYTES;
            req_auto.trust     = LYNX_TRUST_INPUTS;
            mask_set(&req_auto.unavailable, e0);
            mask_set(&req_auto.unavailable, e1);
            mask_set(&req_auto.wanted, e0);
            mask_set(&req_auto.wanted, e1);

            lynx_repair_request_t req_full = req_auto;
            req_full.method = LYNX_FULL;

            lynx_repair_request_t req_pair = req_auto;
            req_pair.method = LYNX_PAIR;

            lynx_build_t b_auto = lynx::zero_init<lynx_build_t>();
            b_auto.mode = LYNX_BUILD;
            b_auto.storage = {st_auto.ptr, st_auto.size};
            b_auto.scratch = {sc_io.ptr, sc_io.size};
            REQUIRE(lynx_plan_repair(plan, &req_auto, nullptr, &b_auto) == LYNX_SUCCESS);

            lynx_build_t b_full = lynx::zero_init<lynx_build_t>();
            b_full.mode = LYNX_BUILD;
            b_full.storage = {st_full.ptr, st_full.size};
            b_full.scratch = {sc_io.ptr, sc_io.size};
            REQUIRE(lynx_plan_repair(plan, &req_full, nullptr, &b_full) == LYNX_SUCCESS);

            lynx_io_info_t i_auto = lynx::zero_init<lynx_io_info_t>();
            lynx_io_info_t i_full = lynx::zero_init<lynx_io_info_t>();
            REQUIRE(lynx_io_plan_info(b_auto.plan, &i_auto) == LYNX_SUCCESS);
            REQUIRE(lynx_io_plan_info(b_full.plan, &i_full) == LYNX_SUCCESS);
            REQUIRE(i_auto.method == LYNX_FULL);
            REQUIRE(i_full.method == LYNX_FULL);
            REQUIRE(i_auto.helper_count == 18u);
            REQUIRE(i_auto.exact_count == 18u);
            REQUIRE(i_full.helper_count == 18u);
            REQUIRE(i_full.exact_count == 18u);
            REQUIRE(std::memcmp(&i_auto.binding_hash, &i_full.binding_hash, sizeof(lynx_hash_t)) == 0);
            REQUIRE(std::memcmp(&i_auto.recipe_hash, &i_full.recipe_hash, sizeof(lynx_hash_t)) == 0);

            lynx_build_t b_pair = lynx::zero_init<lynx_build_t>();
            b_pair.mode = LYNX_BUILD;
            b_pair.storage = {st_pair.ptr, st_pair.size};
            b_pair.scratch = {sc_io.ptr, sc_io.size};
            REQUIRE(lynx_plan_repair(plan, &req_pair, nullptr, &b_pair) == LYNX_SUCCESS);

            lynx_io_info_t i_pair = lynx::zero_init<lynx_io_info_t>();
            REQUIRE(lynx_io_plan_info(b_pair.plan, &i_pair) == LYNX_SUCCESS);
            REQUIRE(i_pair.method == LYNX_PAIR);
            REQUIRE(i_pair.helper_count == 16u);
            REQUIRE(i_pair.exact_count == 16u);
            REQUIRE(i_pair.source_count == 16u);
            REQUIRE(i_pair.logical_bytes == 16u * sb);
            REQUIRE(i_pair.physical_bytes == 16u * ((sb + 4095u) & ~std::size_t{4095u}));
            REQUIRE(!mask_get(i_pair.helpers, e0));
            REQUIRE(!mask_get(i_pair.helpers, e1));

            uint32_t omit_cnt = 0u;
            for (uint32_t h = 0u; h < 20u; ++h) {
                if (h != e0 && h != e1 && !mask_get(i_pair.helpers, h)) {
                    ++omit_cnt;
                }
            }
            REQUIRE(omit_cnt == 2u);

            lynx_io_plan_destroy(b_pair.plan);
            lynx_io_plan_destroy(b_full.plan);
            lynx_io_plan_destroy(b_auto.plan);
        }
    }
    REQUIRE(pair_cnt == 190u);
    lynx_plan_destroy(plan);
}

/* -------------------------------------------------------------------------- */
/* 2. Exhaustive 190/190 Multi-ISA + Zero-Alloc Repair (SOURCE & EXACT SLOTS) */
/* -------------------------------------------------------------------------- */
void test_multi_isa_exhaustive_190_and_zero_alloc() {
#if defined(LYNX_BENCH_WRAP_ALLOC) && LYNX_BENCH_WRAP_ALLOC && defined(__linux__)
    const lynx_bench::AllocPositiveControl pos = lynx_bench::run_alloc_positive_control();
    REQUIRE(pos.hooks_compiled && pos.total_count == 3ULL);
#endif

    const LynxCpuIsa kAllIsas[] = {
        LYNX_ISA_SCALAR,
        LYNX_ISA_SSSE3,
        LYNX_ISA_AVX2,
        LYNX_ISA_AVX2_GFNI,
        LYNX_ISA_AVX512,
        LYNX_ISA_AVX512_GFNI,
        LYNX_ISA_NEON,
    };

    const std::size_t sb = 8192u; /* 16 * 512 B */
    const lynx_config_t cfg = make_clay101_16_4_cfg(sb);

    uint32_t tested_isas = 0u;
    for (LynxCpuIsa isa : kAllIsas) {
        if (!lynx_internal::isa_is_supported(isa)) {
            continue;
        }
        ++tested_isas;

        for (uint64_t seed : {UINT64_C(0x1111222233334444), UINT64_C(0xFEDCBA9876543210)}) {
            lynx_info_t info = lynx::zero_init<lynx_info_t>();
            REQUIRE(lynx_describe(&cfg, nullptr, isa, &info) == LYNX_SUCCESS);

            AlignedMem pm(static_cast<std::size_t>(info.plan_bytes));
            AlignedMem ws(2u * 1024u * 1024u);
            AlignedMem st_io(256u * 1024u);
            AlignedMem sc_io(4u * 1024u * 1024u);

            XorShift64 rng(seed ^ static_cast<uint64_t>(isa));
            std::vector<AlignedMem> truth(20u), working(20u);
            lynx_ro_t d_ro[16]{};
            lynx_rw_t p_rw[4]{};
            for (uint32_t i = 0u; i < 20u; ++i) {
                truth[i].reset(sb);
                working[i].reset(sb);
                if (i < 16u) {
                    rng.fill(truth[i].ptr, sb);
                    d_ro[i] = {truth[i].ptr, sb};
                } else {
                    p_rw[i - 16u] = {truth[i].ptr, sb};
                }
            }

            AlignedMem out0(sb), out1(sb);
            lynx_ro_t  in_bufs[16]{};

            lynx_bench::alloc_audit_begin();
            LynxPlan* plan = nullptr;
            REQUIRE(lynx_plan_create(&cfg, nullptr, isa, pm.ptr, pm.size, &plan) == LYNX_SUCCESS);

            lynx_in_t ein = lynx::zero_init<lynx_in_t>();
            ein.space = LYNX_EXACT_SLOTS; ein.buffers = d_ro; ein.count = 16u;
            lynx_out_t eout = lynx::zero_init<lynx_out_t>();
            eout.buffers = p_rw; eout.count = 4u;
            lynx_exec_t ex = lynx::zero_init<lynx_exec_t>();
            ex.workers = 1u; ex.workspace = {ws.ptr, ws.size};
            REQUIRE(lynx_encode(plan, &ein, &eout, &ex) == LYNX_SUCCESS);

            for (uint32_t e0 = 0u; e0 < 19u; ++e0) {
                for (uint32_t e1 = e0 + 1u; e1 < 20u; ++e1) {
                    lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
                    rreq.method    = LYNX_PAIR;
                    rreq.objective = LYNX_MIN_BYTES;
                    rreq.trust     = LYNX_TRUST_INPUTS;
                    mask_set(&rreq.unavailable, e0);
                    mask_set(&rreq.unavailable, e1);
                    mask_set(&rreq.wanted, e0);
                    mask_set(&rreq.wanted, e1);

                    lynx_build_t bnd = lynx::zero_init<lynx_build_t>();
                    bnd.mode = LYNX_MEASURE;
                    bnd.scratch = {sc_io.ptr, sc_io.size};
                    REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);
                    REQUIRE(bnd.storage_bytes <= st_io.size);
                    bnd.mode = LYNX_BUILD;
                    bnd.storage = {st_io.ptr, bnd.storage_bytes};
                    REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);

                    lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
                    REQUIRE(lynx_io_plan_info(bnd.plan, &ioi) == LYNX_SUCCESS);
                    REQUIRE(ioi.helper_count == 16u && ioi.source_count == 16u && ioi.exact_count == 16u);

                    /* Poison missing & omitted shards with 0xDE in working copy! */
                    for (uint32_t h = 0u; h < 20u; ++h) {
                        if (mask_get(ioi.helpers, h)) {
                            std::memcpy(working[h].ptr, truth[h].ptr, sb);
                        } else {
                            std::memset(working[h].ptr, 0xDE, sb);
                        }
                    }

                    const bool use_exact_space = (((e0 + e1) & 1u) != 0u);
                    if (!use_exact_space) {
                        for (std::size_t s = 0u; s < ioi.source_count; ++s) {
                            const uint32_t nd = ioi.sources[s].node;
                            REQUIRE(mask_get(ioi.helpers, nd));
                            in_bufs[s] = {working[nd].ptr + ioi.sources[s].off,
                                          static_cast<std::size_t>(ioi.sources[s].len)};
                        }
                    } else {
                        for (std::size_t s = 0u; s < ioi.exact_count; ++s) {
                            const uint32_t nd = ioi.exact[s].node;
                            REQUIRE(mask_get(ioi.helpers, nd));
                            in_bufs[s] = {working[nd].ptr + ioi.exact[s].off,
                                          static_cast<std::size_t>(ioi.exact[s].len)};
                        }
                    }

                    std::memset(out0.ptr, 0x55, sb);
                    std::memset(out1.ptr, 0xAA, sb);
                    lynx_in_t rin = lynx::zero_init<lynx_in_t>();
                    rin.space   = use_exact_space ? LYNX_EXACT_SLOTS : LYNX_SOURCE_SLOTS;
                    rin.buffers = in_bufs;
                    rin.count   = 16u;
                    rin.binding = use_exact_space ? nullptr : &ioi.binding_hash;
                    lynx_rw_t out_rw[2] = {{out0.ptr, sb}, {out1.ptr, sb}};
                    lynx_out_t rout = lynx::zero_init<lynx_out_t>();
                    rout.buffers = out_rw;
                    rout.count   = 2u;

                    REQUIRE(lynx_repair_from_slices(plan, bnd.plan, &rin, &rout, &ex) == LYNX_SUCCESS);
                    REQUIRE(std::memcmp(out0.ptr, truth[e0].ptr, sb) == 0);
                    REQUIRE(std::memcmp(out1.ptr, truth[e1].ptr, sb) == 0);

                    lynx_io_plan_destroy(bnd.plan);
                }
            }

            lynx_plan_destroy(plan);
            const lynx_bench::AllocWindowCounts cnt = lynx_bench::alloc_audit_end();
#if defined(LYNX_BENCH_WRAP_ALLOC) && LYNX_BENCH_WRAP_ALLOC && defined(__linux__)
            REQUIRE(cnt.audit_enabled);
            REQUIRE(cnt.heap_allocs == 0ULL);
            REQUIRE(cnt.vm_syscalls == 0ULL);
            REQUIRE(cnt.cumulative_requested_bytes == 0ULL);
#else
            (void)cnt;
#endif
        }
    }
    REQUIRE(tested_isas >= 2u);
}

/* -------------------------------------------------------------------------- */
/* 3. Negative Validation & Anti-Forgery Provenance Enforcement               */
/* -------------------------------------------------------------------------- */
void test_negative_validation_and_provenance_antiforgery() {
    const std::size_t sb = 65536u;
    AlignedMem pm(128u * 1024u), st_io(256u * 1024u), sc_io(4u * 1024u * 1024u), ws(2u * 1024u * 1024u);

    auto make_plan = [&](LynxProfile prof, uint32_t k, uint32_t r, LynxLayout lay) -> LynxPlan* {
        lynx_config_t c = lynx::zero_init<lynx_config_t>();
        c.family      = LYNX_CODE_CLAY;
        c.profile     = prof;
        c.k           = k;
        c.r           = r;
        c.shard_bytes = (prof == LYNX_CLAY_MSR && k == 16u) ? (1024u * 64u) : sb;
        c.layout      = lay;
        lynx_info_t inf = lynx::zero_init<lynx_info_t>();
        REQUIRE(lynx_describe(&c, nullptr, LYNX_ISA_AUTO, &inf) == LYNX_SUCCESS);
        REQUIRE(inf.plan_bytes <= pm.size);
        LynxPlan* p = nullptr;
        REQUIRE(lynx_plan_create(&c, nullptr, LYNX_ISA_AUTO, pm.ptr, pm.size, &p) == LYNX_SUCCESS);
        return p;
    };

    /* 3a. Fail-closed LYNX_UNSUPPORTED on 10+4, 20+4, 16+4 LINEAR, and Profile 100. */
    struct BadCfg {
        LynxProfile prof;
        uint32_t    k;
        uint32_t    r;
        LynxLayout  lay;
    };
    const BadCfg kUnsupported[] = {
        {LYNX_CLAY_SHARED16,  6u, 4u, LYNX_SHARED_ROTATE},
        {LYNX_CLAY_SHARED16, 10u, 4u, LYNX_SHARED_ROTATE},
        {LYNX_CLAY_SHARED16, 12u, 4u, LYNX_SHARED_ROTATE},
        {LYNX_CLAY_SHARED16, 20u, 4u, LYNX_SHARED_ROTATE},
        {LYNX_CLAY_SHARED16, 16u, 4u, LYNX_LINEAR},
    };
    {
        lynx_config_t c100 = make_clay101_16_4_cfg(sb, LYNX_LINEAR);
        c100.profile = LYNX_CLAY_MSR;
        lynx_info_t inf100 = lynx::zero_init<lynx_info_t>();
        CHECK(lynx_describe(&c100, nullptr, LYNX_ISA_AUTO, &inf100) == LYNX_UNSUPPORTED);
    }
    for (const auto& bc : kUnsupported) {
        LynxPlan* p = make_plan(bc.prof, bc.k, bc.r, bc.lay);
        lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
        rreq.method    = LYNX_PAIR;
        rreq.objective = LYNX_MIN_BYTES;
        rreq.trust     = LYNX_TRUST_INPUTS;
        mask_set(&rreq.unavailable, 0u);
        mask_set(&rreq.unavailable, 1u);
        mask_set(&rreq.wanted, 0u);
        mask_set(&rreq.wanted, 1u);
        lynx_build_t b = lynx::zero_init<lynx_build_t>();
        b.mode = LYNX_BUILD;
        b.storage = {st_io.ptr, st_io.size};
        b.scratch = {sc_io.ptr, sc_io.size};
        CHECK(lynx_plan_repair(p, &rreq, nullptr, &b) == LYNX_UNSUPPORTED);
        lynx_plan_destroy(p);
    }

    /* 3b. LYNX_INVALID_ARGUMENT on unavail_cnt != 2. */
    LynxPlan* p16 = make_plan(LYNX_CLAY_SHARED16, 16u, 4u, LYNX_SHARED_ROTATE);
    {
        lynx_repair_request_t r1 = lynx::zero_init<lynx_repair_request_t>();
        r1.method = LYNX_PAIR; r1.objective = LYNX_MIN_BYTES; r1.trust = LYNX_TRUST_INPUTS;
        mask_set(&r1.unavailable, 0u);
        mask_set(&r1.wanted, 0u);
        lynx_build_t b = lynx::zero_init<lynx_build_t>();
        b.mode = LYNX_BUILD; b.storage = {st_io.ptr, st_io.size}; b.scratch = {sc_io.ptr, sc_io.size};
        CHECK(lynx_plan_repair(p16, &r1, nullptr, &b) == LYNX_INVALID_ARGUMENT);

        lynx_repair_request_t r3 = r1;
        mask_set(&r3.unavailable, 1u); mask_set(&r3.wanted, 1u);
        mask_set(&r3.unavailable, 2u); mask_set(&r3.wanted, 2u);
        CHECK(lynx_plan_repair(p16, &r3, nullptr, &b) == LYNX_INVALID_ARGUMENT);
    }

    /* 3c. Anti-forgery checks on AUTO/FULL schedules, direct engine calls, and cleared reserved0 magic. */
    std::vector<AlignedMem> sh(20u);
    lynx_ro_t d_ro[16]{};
    lynx_rw_t p_rw[4]{};
    XorShift64 rng(UINT64_C(0x55AA55AA12345678));
    for (uint32_t i = 0u; i < 20u; ++i) {
        sh[i].reset(sb);
        if (i < 16u) { rng.fill(sh[i].ptr, sb); d_ro[i] = {sh[i].ptr, sb}; }
        else { p_rw[i - 16u] = {sh[i].ptr, sb}; }
    }
    lynx_in_t ein = lynx::zero_init<lynx_in_t>();
    ein.space = LYNX_EXACT_SLOTS; ein.buffers = d_ro; ein.count = 16u;
    lynx_out_t eout = lynx::zero_init<lynx_out_t>();
    eout.buffers = p_rw; eout.count = 4u;
    lynx_exec_t ex = lynx::zero_init<lynx_exec_t>();
    ex.workers = 1u; ex.workspace = {ws.ptr, ws.size};
    REQUIRE(lynx_encode(p16, &ein, &eout, &ex) == LYNX_SUCCESS);

    AlignedMem out0(sb, 0xCD), out1(sb, 0xCD);
    lynx_rw_t out_rw[2] = {{out0.ptr, sb}, {out1.ptr, sb}};
    lynx_out_t rout = lynx::zero_init<lynx_out_t>();
    rout.buffers = out_rw; rout.count = 2u;

    /* Truncated 16-buffer call against an 18-helper LYNX_FULL schedule -> rejected, 0 mutation. */
    {
        lynx_repair_request_t rf = lynx::zero_init<lynx_repair_request_t>();
        rf.method = LYNX_FULL; rf.objective = LYNX_MIN_BYTES; rf.trust = LYNX_TRUST_INPUTS;
        mask_set(&rf.unavailable, 0u); mask_set(&rf.unavailable, 5u);
        mask_set(&rf.wanted, 0u);      mask_set(&rf.wanted, 5u);
        lynx_build_t bf = lynx::zero_init<lynx_build_t>();
        bf.mode = LYNX_BUILD; bf.storage = {st_io.ptr, st_io.size}; bf.scratch = {sc_io.ptr, sc_io.size};
        REQUIRE(lynx_plan_repair(p16, &rf, nullptr, &bf) == LYNX_SUCCESS);

        lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
        REQUIRE(lynx_io_plan_info(bf.plan, &ioi) == LYNX_SUCCESS);
        lynx_ro_t bufs16[16]{};
        for (uint32_t s = 0u; s < 16u; ++s) {
            bufs16[s] = {sh[ioi.sources[s].node].ptr, sb};
        }
        lynx_in_t rin = lynx::zero_init<lynx_in_t>();
        rin.space = LYNX_SOURCE_SLOTS; rin.buffers = bufs16; rin.count = 16u;
        rin.binding = &ioi.binding_hash;
        CHECK(lynx_repair_from_slices(p16, bf.plan, &rin, &rout, &ex) != LYNX_SUCCESS);
        for (std::size_t i = 0u; i < sb; ++i) {
            if (out0.ptr[i] != 0xCDu || out1.ptr[i] != 0xCDu) {
                CHECK(false);
                break;
            }
        }
        lynx_io_plan_destroy(bf.plan);
    }

    /* Direct clay_engine_repair_from_coalesced & clay_engine_decode without allow_pair16 -> LYNX_NEED_MORE_DATA. */
    {
        const lynx_config_t cfg16 = make_clay101_16_4_cfg(sb);
        lynx_info_t inf16 = lynx::zero_init<lynx_info_t>();
        REQUIRE(lynx_describe(&cfg16, nullptr, LYNX_ISA_AUTO, &inf16) == LYNX_SUCCESS);
        lynx_clay::ClayEnginePlan ceng{};
        REQUIRE(lynx_clay::clay_engine_init(&cfg16, inf16.isa, &ceng) == LYNX_SUCCESS);

        const uint32_t E2[2] = {0u, 5u};
        const uint8_t* in_ptrs[20]{};
        for (uint32_t h = 0u; h < 20u; ++h) {
            if (h != 0u && h != 5u && h != 2u && h != 3u) {
                in_ptrs[h] = sh[h].ptr;
            }
        }
        uint8_t* rec_ptrs[2] = {out0.ptr, out1.ptr};
        CHECK(lynx_clay::clay_engine_decode(&ceng, E2, 2u, in_ptrs, rec_ptrs, sb / 16u, ws.ptr, ws.size) ==
              LYNX_NEED_MORE_DATA);

        /* Direct 16-range CoalesceOutputs passed to clay_engine_repair_from_coalesced (allow_pair16=false). */
        lynx_range_t ex16[16]{};
        lynx_source_t src16[16]{};
        lynx_piece_t map16[16]{};
        lynx_ro_t ro16[16]{};
        uint32_t idx = 0u;
        for (uint32_t h = 0u; h < 20u; ++h) {
            if (h == 0u || h == 5u || h == 2u || h == 3u) continue;
            ex16[idx]  = {h, LYNX_STORED, 0u, sb};
            src16[idx] = {LYNX_RESIDENT, h, LYNX_NONE, 1u, 0u, sb};
            map16[idx] = {idx, idx, 0u, 0u, sb};
            ro16[idx]  = {sh[h].ptr, sb};
            ++idx;
        }
        REQUIRE(idx == 16u);
        lynx_internal::io::CoalesceOutputs co16{};
        co16.exact = ex16; co16.exact_cap = 16u; co16.exact_count = 16u;
        co16.sources = src16; co16.sources_cap = 16u; co16.source_count = 16u;
        co16.map = map16; co16.map_cap = 16u; co16.map_count = 16u;
        CHECK(lynx_clay::clay_engine_repair_from_coalesced(
                  &ceng, E2, 2u, &co16, ro16, 16u, rec_ptrs, sb / 16u,
                  nullptr, nullptr, ws.ptr, ws.size) == LYNX_NEED_MORE_DATA);

        /* Tampering with provenance tag (0x5031364Du) inside opaque PAIR16 schedule -> LYNX_NEED_MORE_DATA! */
        lynx_repair_request_t rp = lynx::zero_init<lynx_repair_request_t>();
        rp.method = LYNX_PAIR; rp.objective = LYNX_MIN_BYTES; rp.trust = LYNX_TRUST_INPUTS;
        mask_set(&rp.unavailable, 0u); mask_set(&rp.unavailable, 5u);
        mask_set(&rp.wanted, 0u);      mask_set(&rp.wanted, 5u);
        lynx_build_t bp = lynx::zero_init<lynx_build_t>();
        bp.mode = LYNX_BUILD; bp.storage = {st_io.ptr, st_io.size}; bp.scratch = {sc_io.ptr, sc_io.size};
        REQUIRE(lynx_plan_repair(p16, &rp, nullptr, &bp) == LYNX_SUCCESS);

        lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
        REQUIRE(lynx_io_plan_info(bp.plan, &ioi) == LYNX_SUCCESS);
        lynx_ro_t bufs16[16]{};
        for (uint32_t s = 0u; s < 16u; ++s) {
            bufs16[s] = {sh[ioi.sources[s].node].ptr, sb};
        }
        /* Locate and zero the 0x5031364Du provenance magic inside st_io header (< 128 B). */
        uint32_t* words = reinterpret_cast<uint32_t*>(st_io.ptr);
        bool found_magic = false;
        for (std::size_t w = 0u; w < 32u; ++w) {
            if (words[w] == 0x5031364Du) {
                words[w] = 0u;
                found_magic = true;
                break;
            }
        }
        REQUIRE(found_magic);

        lynx_in_t rin = lynx::zero_init<lynx_in_t>();
        rin.space = LYNX_SOURCE_SLOTS; rin.buffers = bufs16; rin.count = 16u;
        rin.binding = &ioi.binding_hash;
        CHECK(lynx_repair_from_slices(p16, bp.plan, &rin, &rout, &ex) == LYNX_NEED_MORE_DATA);
        for (std::size_t i = 0u; i < sb; ++i) {
            if (out0.ptr[i] != 0xCDu || out1.ptr[i] != 0xCDu) {
                CHECK(false);
                break;
            }
        }
        lynx_io_plan_destroy(bp.plan);
    }

    lynx_plan_destroy(p16);
}

/* -------------------------------------------------------------------------- */
/* 4. Normalized Interval-Union Coverage, Hard-Excluded Survivors & Rebind    */
/* -------------------------------------------------------------------------- */
void test_regions_resident_exclusion_budgets_and_rebind() {
    const std::size_t sb = 65536u;
    const lynx_config_t cfg = make_clay101_16_4_cfg(sb);
    lynx_info_t info = lynx::zero_init<lynx_info_t>();
    REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS);

    AlignedMem pm(static_cast<std::size_t>(info.plan_bytes));
    LynxPlan* plan = nullptr;
    REQUIRE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, pm.ptr, pm.size, &plan) == LYNX_SUCCESS);

    XorShift64 rng(UINT64_C(0xABCD012398765432));
    std::vector<AlignedMem> sh(20u);
    lynx_ro_t d_ro[16]{};
    lynx_rw_t p_rw[4]{};
    for (uint32_t i = 0u; i < 20u; ++i) {
        sh[i].reset(sb);
        if (i < 16u) { rng.fill(sh[i].ptr, sb); d_ro[i] = {sh[i].ptr, sb}; }
        else { p_rw[i - 16u] = {sh[i].ptr, sb}; }
    }
    AlignedMem ws(2u * 1024u * 1024u), st_io(512u * 1024u), st_reb(512u * 1024u), sc_io(4u * 1024u * 1024u);
    lynx_in_t ein = lynx::zero_init<lynx_in_t>();
    ein.space = LYNX_EXACT_SLOTS; ein.buffers = d_ro; ein.count = 16u;
    lynx_out_t eout = lynx::zero_init<lynx_out_t>();
    eout.buffers = p_rw; eout.count = 4u;
    lynx_exec_t ex = lynx::zero_init<lynx_exec_t>();
    ex.workers = 1u; ex.workspace = {ws.ptr, ws.size};
    REQUIRE(lynx_encode(plan, &ein, &eout, &ex) == LYNX_SUCCESS);

    auto make_region = [](uint32_t node, uint64_t node_off, uint64_t len, uint64_t base = 0u) -> lynx_region_t {
        lynx_region_t rg{};
        rg.node         = node;
        rg.node_off     = node_off;
        rg.len          = len;
        rg.base         = base + node_off;
        rg.lo           = base;
        rg.hi           = base + 128u * 1024u;
        rg.offset_align = 4096u;
        rg.mem_align    = 64u;
        rg.max_transfer = 0u;
        return rg;
    };

    const uint32_t e0 = 0u, e1 = 4u;
    lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
    rreq.method    = LYNX_PAIR;
    rreq.objective = LYNX_MIN_BYTES;
    rreq.trust     = LYNX_TRUST_INPUTS;
    mask_set(&rreq.unavailable, e0);
    mask_set(&rreq.unavailable, e1);
    mask_set(&rreq.wanted, e0);
    mask_set(&rreq.wanted, e1);

    auto run_and_verify_schedule = [&](const lynx_io_plan_t* io_plan, uint64_t dev_base = 0u) {
        lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
        REQUIRE(lynx_io_plan_info(io_plan, &ioi) == LYNX_SUCCESS);
        REQUIRE(ioi.method == LYNX_PAIR && ioi.helper_count == 16u && ioi.exact_count == 16u);

        std::vector<lynx_ro_t> s_ro(ioi.source_count);
        for (std::size_t s = 0u; s < ioi.source_count; ++s) {
            const lynx_source_t& src = ioi.sources[s];
            const uint64_t log_off = (src.kind == LYNX_READ && src.region != LYNX_NONE)
                                         ? (src.off - dev_base)
                                         : src.off;
            REQUIRE(log_off + src.len <= sb);
            s_ro[s] = {sh[src.node].ptr + log_off, static_cast<std::size_t>(src.len)};
        }

        AlignedMem o0(sb, 0x11), o1(sb, 0x22);
        lynx_rw_t out_rw[2] = {{o0.ptr, sb}, {o1.ptr, sb}};
        lynx_in_t rin = lynx::zero_init<lynx_in_t>();
        rin.space = LYNX_SOURCE_SLOTS; rin.buffers = s_ro.data(); rin.count = ioi.source_count;
        rin.binding = &ioi.binding_hash;
        lynx_out_t rout = lynx::zero_init<lynx_out_t>();
        rout.buffers = out_rw; rout.count = 2u;
        REQUIRE(lynx_repair_from_slices(plan, io_plan, &rin, &rout, &ex) == LYNX_SUCCESS);
        REQUIRE(std::memcmp(o0.ptr, sh[e0].ptr, sb) == 0);
        REQUIRE(std::memcmp(o1.ptr, sh[e1].ptr, sb) == 0);
    };

    /* 4a. Fragmented unsorted adjacent regions: [36K, 64K), [0, 16K), [16K, 36K) + LYNX_OVERLAP rejection. */
    {
        std::vector<lynx_region_t> regs;
        for (uint32_t h = 0u; h < 20u; ++h) {
            if (h == e0 || h == e1) continue;
            regs.push_back(make_region(h, 36864u, 28672u));
            regs.push_back(make_region(h, 0u,     16384u));
            regs.push_back(make_region(h, 16384u, 20480u));
        }
        lynx_io_limits_t lim = lynx::zero_init<lynx_io_limits_t>();
        lim.policy       = LYNX_IO_MIN_BYTES;
        lim.sector_bytes = 4096u;
        lim.regions      = regs.data();
        lim.region_count = regs.size();

        lynx_build_t b = lynx::zero_init<lynx_build_t>();
        b.mode = LYNX_BUILD; b.storage = {st_io.ptr, st_io.size}; b.scratch = {sc_io.ptr, sc_io.size};
        REQUIRE(lynx_plan_repair(plan, &rreq, &lim, &b) == LYNX_SUCCESS);
        run_and_verify_schedule(b.plan);
        lynx_io_plan_destroy(b.plan);

        /* Overlapping physical regions [0, 16K) and [8K, 36K) MUST fail closed with LYNX_OVERLAP! */
        regs[2] = make_region(regs[1].node, 8192u, 28672u);
        CHECK(lynx_plan_repair(plan, &rreq, &lim, &b) == LYNX_OVERLAP);
    }

    /* 4b. Hybrid overlapping limits->resident [0, 20K) U [8K, 36K) + limits->regions [32K, 64K) union! */
    {
        std::vector<lynx_range_t>  res;
        std::vector<lynx_region_t> regs;
        for (uint32_t h = 0u; h < 20u; ++h) {
            if (h == e0 || h == e1) continue;
            res.push_back({h, LYNX_STORED, 8192u, 28672u});
            res.push_back({h, LYNX_STORED, 0u,    20480u});
            regs.push_back(make_region(h, 32768u, 32768u));
        }
        lynx_io_limits_t lim = lynx::zero_init<lynx_io_limits_t>();
        lim.policy         = LYNX_IO_MIN_BYTES;
        lim.sector_bytes   = 4096u;
        lim.resident       = res.data();
        lim.resident_count = res.size();
        lim.regions        = regs.data();
        lim.region_count   = regs.size();

        lynx_build_t b = lynx::zero_init<lynx_build_t>();
        b.mode = LYNX_BUILD; b.storage = {st_io.ptr, st_io.size}; b.scratch = {sc_io.ptr, sc_io.size};
        REQUIRE(lynx_plan_repair(plan, &rreq, &lim, &b) == LYNX_SUCCESS);
        run_and_verify_schedule(b.plan);
        lynx_io_plan_destroy(b.plan);
    }

    /* 4c. Single hard-excluded survivor (both in and outside default {o0, o1}) -> omitted & recovered! */
    for (uint32_t bad_a : {1u, 7u, 15u, 19u}) {
        std::vector<lynx_region_t> regs;
        for (uint32_t h = 0u; h < 20u; ++h) {
            if (h == e0 || h == e1) continue;
            regs.push_back(make_region(h, 0u, (h == bad_a) ? 32768u : sb));
        }
        lynx_io_limits_t lim = lynx::zero_init<lynx_io_limits_t>();
        lim.policy = LYNX_IO_MIN_BYTES; lim.sector_bytes = 4096u;
        lim.regions = regs.data(); lim.region_count = regs.size();

        lynx_build_t b = lynx::zero_init<lynx_build_t>();
        b.mode = LYNX_BUILD; b.storage = {st_io.ptr, st_io.size}; b.scratch = {sc_io.ptr, sc_io.size};
        REQUIRE(lynx_plan_repair(plan, &rreq, &lim, &b) == LYNX_SUCCESS);

        lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
        REQUIRE(lynx_io_plan_info(b.plan, &ioi) == LYNX_SUCCESS);
        REQUIRE(!mask_get(ioi.helpers, bad_a));
        run_and_verify_schedule(b.plan);
        lynx_io_plan_destroy(b.plan);
    }

    /* 4d. Double hard-excluded survivors -> both omitted & recovered! */
    const uint32_t kDoubleExcl[][2] = {{1u, 2u}, {3u, 11u}, {15u, 18u}, {16u, 19u}};
    for (const auto& ab : kDoubleExcl) {
        std::vector<lynx_region_t> regs;
        for (uint32_t h = 0u; h < 20u; ++h) {
            if (h == e0 || h == e1) continue;
            const bool is_bad = (h == ab[0] || h == ab[1]);
            regs.push_back(make_region(h, 0u, is_bad ? 32768u : sb));
        }
        lynx_io_limits_t lim = lynx::zero_init<lynx_io_limits_t>();
        lim.policy = LYNX_IO_MIN_BYTES; lim.sector_bytes = 4096u;
        lim.regions = regs.data(); lim.region_count = regs.size();

        lynx_build_t b = lynx::zero_init<lynx_build_t>();
        b.mode = LYNX_BUILD; b.storage = {st_io.ptr, st_io.size}; b.scratch = {sc_io.ptr, sc_io.size};
        REQUIRE(lynx_plan_repair(plan, &rreq, &lim, &b) == LYNX_SUCCESS);

        lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
        REQUIRE(lynx_io_plan_info(b.plan, &ioi) == LYNX_SUCCESS);
        REQUIRE(!mask_get(ioi.helpers, ab[0]) && !mask_get(ioi.helpers, ab[1]));
        run_and_verify_schedule(b.plan);
        lynx_io_plan_destroy(b.plan);
    }

    /* 4e. Triple hard-excluded survivors -> LYNX_NEED_MORE_DATA; max_helpers & max_bytes budgets! */
    {
        std::vector<lynx_region_t> regs;
        for (uint32_t h = 0u; h < 20u; ++h) {
            if (h == e0 || h == e1) continue;
            const bool is_bad = (h == 1u || h == 7u || h == 18u);
            regs.push_back(make_region(h, 0u, is_bad ? 32768u : sb));
        }
        lynx_io_limits_t lim = lynx::zero_init<lynx_io_limits_t>();
        lim.policy = LYNX_IO_MIN_BYTES; lim.sector_bytes = 4096u;
        lim.regions = regs.data(); lim.region_count = regs.size();

        lynx_build_t b = lynx::zero_init<lynx_build_t>();
        b.mode = LYNX_BUILD; b.storage = {st_io.ptr, st_io.size}; b.scratch = {sc_io.ptr, sc_io.size};
        CHECK(lynx_plan_repair(plan, &rreq, &lim, &b) == LYNX_NEED_MORE_DATA);

        lynx_repair_request_t r15 = rreq;
        r15.max_helpers = 15u;
        CHECK(lynx_plan_repair(plan, &r15, nullptr, &b) == LYNX_IO_BUDGET_EXCEEDED);
        r15.max_helpers = 16u;
        REQUIRE(lynx_plan_repair(plan, &r15, nullptr, &b) == LYNX_SUCCESS);
        lynx_io_plan_destroy(b.plan);

        lynx_io_limits_t blim = lynx::zero_init<lynx_io_limits_t>();
        blim.policy = LYNX_IO_MIN_BYTES; blim.sector_bytes = 4096u;
        blim.max_read = 15u * sb;
        CHECK(lynx_plan_repair(plan, &rreq, &blim, &b) == LYNX_IO_BUDGET_EXCEEDED);
        blim.max_read = 16u * sb;
        REQUIRE(lynx_plan_repair(plan, &rreq, &blim, &b) == LYNX_SUCCESS);

        /* 4f. lynx_rebind_io preserves LYNX_PAIR provenance on valid shifted regions & rejects dropped helper! */
        lynx_io_info_t base_info = lynx::zero_init<lynx_io_info_t>();
        REQUIRE(lynx_io_plan_info(b.plan, &base_info) == LYNX_SUCCESS);

        std::vector<lynx_region_t> shifted_regs;
        uint32_t first_chosen_helper = UINT32_MAX;
        for (uint32_t h = 0u; h < 20u; ++h) {
            if (mask_get(base_info.helpers, h)) {
                if (first_chosen_helper == UINT32_MAX) first_chosen_helper = h;
                shifted_regs.push_back(make_region(h, 0u, sb, 4096u));
            }
        }
        lynx_io_limits_t rlim = lynx::zero_init<lynx_io_limits_t>();
        rlim.policy = LYNX_IO_MIN_BYTES; rlim.sector_bytes = 4096u;
        rlim.regions = shifted_regs.data(); rlim.region_count = shifted_regs.size();

        lynx_build_t breb = lynx::zero_init<lynx_build_t>();
        breb.mode = LYNX_BUILD; breb.storage = {st_reb.ptr, st_reb.size}; breb.scratch = {sc_io.ptr, sc_io.size};
        REQUIRE(lynx_rebind_io(plan, b.plan, &rlim, &breb) == LYNX_SUCCESS);
        run_and_verify_schedule(breb.plan, 4096u);
        lynx_io_plan_destroy(breb.plan);

        /* Drop first_chosen_helper to [0, 32 KiB) -> lynx_rebind_io fails closed! */
        shifted_regs[0].len = 32768u;
        CHECK(lynx_rebind_io(plan, b.plan, &rlim, &breb) != LYNX_SUCCESS);
        lynx_io_plan_destroy(b.plan);
    }

    lynx_plan_destroy(plan);
}

/* -------------------------------------------------------------------------- */
/* 5. LYNX_LEAF_SHA256 VTC, Strict Subset wanted & +17 B Misaligned 8-Worker  */
/* -------------------------------------------------------------------------- */
void test_leaf_sha256_subset_wanted_and_misaligned_8t() {
    const std::size_t sb = 262144u; /* 256 KiB -> triggers 8T MT! */
    const lynx_config_t cfg = make_clay101_16_4_cfg(sb);
    lynx_info_t info = lynx::zero_init<lynx_info_t>();
    REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS);

    AlignedMem pm(static_cast<std::size_t>(info.plan_bytes));
    LynxPlan* plan = nullptr;
    REQUIRE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, pm.ptr, pm.size, &plan) == LYNX_SUCCESS);

    XorShift64 rng(UINT64_C(0x777788889999AAAA));
    std::vector<AlignedMem> sh(20u);
    lynx_ro_t d_ro[16]{};
    lynx_rw_t p_rw[4]{};
    for (uint32_t i = 0u; i < 20u; ++i) {
        sh[i].reset(sb, 0u, 17u); /* +17 B misaligned shards! */
        if (i < 16u) { rng.fill(sh[i].ptr, sb); d_ro[i] = {sh[i].ptr, sb}; }
        else { p_rw[i - 16u] = {sh[i].ptr, sb}; }
    }

    AlignedMem ws(16u * 1024u * 1024u); /* 64B-aligned arena; shards/outputs are +17 B misaligned! */
    AlignedMem st_io(512u * 1024u), sc_io(4u * 1024u * 1024u);

    SimplePool pool{};
    lynx_exec_t ex1 = lynx::zero_init<lynx_exec_t>();
    ex1.workers = 1u; ex1.workspace = {ws.ptr, ws.size};
    lynx_exec_t ex8 = lynx::zero_init<lynx_exec_t>();
    ex8.workers = 8u; ex8.ctx = &pool; ex8.parallel_for = &SimplePool::run;
    ex8.workspace = {ws.ptr, ws.size};

    lynx_in_t ein = lynx::zero_init<lynx_in_t>();
    ein.space = LYNX_EXACT_SLOTS; ein.buffers = d_ro; ein.count = 16u;
    lynx_out_t eout = lynx::zero_init<lynx_out_t>();
    eout.buffers = p_rw; eout.count = 4u;
    REQUIRE(lynx_encode(plan, &ein, &eout, &ex8) == LYNX_SUCCESS);

    /* Compute frozen A3 whole-shard output leaf digests across all 20 nodes. */
    const uint64_t stripe_id  = UINT64_C(42);
    const uint64_t generation = UINT64_C(9);
    lynx_leaf_t node_leaves[20]{};
    for (uint32_t nd = 0u; nd < 20u; ++nd) {
        node_leaves[nd].generation = generation;
        const lynx_range_t tr{nd, LYNX_STORED, 0u, sb};
        REQUIRE(lynx_internal::integrity::compute_leaf_digest(
                    info.wire_hash, stripe_id, generation, tr,
                    sh[nd].ptr, sb, &node_leaves[nd].digest) == LYNX_SUCCESS);
    }

    const uint32_t e0 = 3u, e1 = 17u;

    /* 5a. Authenticated 1T & 8T +17 B misaligned PAIR16 repair + VTC atomicity on 1-bit helper/target corruption. */
    {
        lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
        rreq.method    = LYNX_PAIR;
        rreq.objective = LYNX_MIN_BYTES;
        rreq.trust     = LYNX_REQUIRE_LEAVES;
        mask_set(&rreq.unavailable, e0);
        mask_set(&rreq.unavailable, e1);
        mask_set(&rreq.wanted, e0);
        mask_set(&rreq.wanted, e1);

        lynx_build_t b = lynx::zero_init<lynx_build_t>();
        b.mode = LYNX_BUILD; b.storage = {st_io.ptr, st_io.size}; b.scratch = {sc_io.ptr, sc_io.size};
        REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &b) == LYNX_SUCCESS);

        lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
        REQUIRE(lynx_io_plan_info(b.plan, &ioi) == LYNX_SUCCESS);

        lynx_ro_t s_ro[16]{};
        for (uint32_t s = 0u; s < 16u; ++s) {
            s_ro[s] = {sh[ioi.sources[s].node].ptr, sb};
        }

        lynx_leaf_t pair_leaves[2] = {node_leaves[e0], node_leaves[e1]};
        lynx_integrity_t auth = lynx::zero_init<lynx_integrity_t>();
        auth.scheme     = LYNX_LEAF_SHA256;
        auth.stripe_id  = stripe_id;
        auth.generation = generation;
        auth.leaves     = pair_leaves;
        auth.leaf_count = 2u;

        AlignedMem o1_0(sb, 0xA5, 17u), o1_1(sb, 0xA5, 17u);
        AlignedMem o8_0(sb, 0xA5, 17u), o8_1(sb, 0xA5, 17u);

        lynx_in_t rin = lynx::zero_init<lynx_in_t>();
        rin.space = LYNX_SOURCE_SLOTS; rin.buffers = s_ro; rin.count = 16u;
        rin.binding = &ioi.binding_hash;

        lynx_rw_t rw1[2] = {{o1_0.ptr, sb}, {o1_1.ptr, sb}};
        lynx_rw_t rw8[2] = {{o8_0.ptr, sb}, {o8_1.ptr, sb}};
        lynx_out_t out1 = lynx::zero_init<lynx_out_t>(); out1.buffers = rw1; out1.count = 2u;
        lynx_out_t out8 = lynx::zero_init<lynx_out_t>(); out8.buffers = rw8; out8.count = 2u;

        /* Missing auth on LYNX_REQUIRE_LEAVES -> LYNX_AUTH_REQUIRED with 0 mutation. */
        ex8.auth = nullptr;
        CHECK(lynx_repair_from_slices(plan, b.plan, &rin, &out8, &ex8) == LYNX_AUTH_REQUIRED);

        ex1.auth = &auth;
        ex8.auth = &auth;
        REQUIRE(lynx_repair_from_slices(plan, b.plan, &rin, &out1, &ex1) == LYNX_SUCCESS);
        REQUIRE(lynx_repair_from_slices(plan, b.plan, &rin, &out8, &ex8) == LYNX_SUCCESS);
        REQUIRE(std::memcmp(o1_0.ptr, sh[e0].ptr, sb) == 0);
        REQUIRE(std::memcmp(o1_1.ptr, sh[e1].ptr, sb) == 0);
        REQUIRE(std::memcmp(o8_0.ptr, o1_0.ptr, sb) == 0);
        REQUIRE(std::memcmp(o8_1.ptr, o1_1.ptr, sb) == 0);

        /* 1-bit flip in helper 0 -> LYNX_INTEGRITY_FAILURE, zero caller output mutation! */
        std::memset(o8_0.ptr, 0xA5, sb);
        std::memset(o8_1.ptr, 0xA5, sb);
        const uint32_t h0_node = ioi.sources[0].node;
        sh[h0_node].ptr[12345] ^= 0x04u;
        CHECK(lynx_repair_from_slices(plan, b.plan, &rin, &out8, &ex8) == LYNX_INTEGRITY_FAILURE);
        sh[h0_node].ptr[12345] ^= 0x04u;
        for (std::size_t i = 0u; i < sb; ++i) {
            if (o8_0.ptr[i] != 0xA5u || o8_1.ptr[i] != 0xA5u) {
                CHECK(false);
                break;
            }
        }

        /* 1-bit flip in target e1 expected digest -> LYNX_INTEGRITY_FAILURE, zero mutation in BOTH e0 & e1! */
        pair_leaves[1].digest.bytes[3] ^= 0x80u;
        CHECK(lynx_repair_from_slices(plan, b.plan, &rin, &out8, &ex8) == LYNX_INTEGRITY_FAILURE);
        pair_leaves[1].digest.bytes[3] ^= 0x80u;
        for (std::size_t i = 0u; i < sb; ++i) {
            if (o8_0.ptr[i] != 0xA5u || o8_1.ptr[i] != 0xA5u) {
                CHECK(false);
                break;
            }
        }
        lynx_io_plan_destroy(b.plan);
    }

    /* 5b. Strict subset wanted = {e0} and wanted = {e1} with LYNX_LEAF_SHA256 on 8T. */
    for (uint32_t only_want : {e0, e1}) {
        lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
        rreq.method    = LYNX_PAIR;
        rreq.objective = LYNX_MIN_BYTES;
        rreq.trust     = LYNX_REQUIRE_LEAVES;
        mask_set(&rreq.unavailable, e0);
        mask_set(&rreq.unavailable, e1);
        mask_set(&rreq.wanted, only_want);

        lynx_build_t b = lynx::zero_init<lynx_build_t>();
        b.mode = LYNX_BUILD; b.storage = {st_io.ptr, st_io.size}; b.scratch = {sc_io.ptr, sc_io.size};
        REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &b) == LYNX_SUCCESS);

        lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
        REQUIRE(lynx_io_plan_info(b.plan, &ioi) == LYNX_SUCCESS);
        REQUIRE(ioi.output_count == 1u && ioi.helper_count == 16u);

        lynx_ro_t s_ro[16]{};
        for (uint32_t s = 0u; s < 16u; ++s) {
            s_ro[s] = {sh[ioi.sources[s].node].ptr, sb};
        }
        lynx_leaf_t single_leaf = node_leaves[only_want];
        lynx_integrity_t auth = lynx::zero_init<lynx_integrity_t>();
        auth.scheme     = LYNX_LEAF_SHA256;
        auth.stripe_id  = stripe_id;
        auth.generation = generation;
        auth.leaves     = &single_leaf;
        auth.leaf_count = 1u;
        ex8.auth = &auth;

        AlignedMem out_single(sb, 0x3C, 17u);
        lynx_rw_t rw_single = {out_single.ptr, sb};
        lynx_in_t rin = lynx::zero_init<lynx_in_t>();
        rin.space = LYNX_SOURCE_SLOTS; rin.buffers = s_ro; rin.count = 16u;
        rin.binding = &ioi.binding_hash;
        lynx_out_t rout = lynx::zero_init<lynx_out_t>();
        rout.buffers = &rw_single; rout.count = 1u;

        REQUIRE(lynx_repair_from_slices(plan, b.plan, &rin, &rout, &ex8) == LYNX_SUCCESS);
        REQUIRE(std::memcmp(out_single.ptr, sh[only_want].ptr, sb) == 0);
        lynx_io_plan_destroy(b.plan);
    }

    lynx_plan_destroy(plan);
}


/* -------------------------------------------------------------------------- */
/* 6. Exact IO_EXACT Small-Transfer Bounds, Oversized-Sector LYNX_ZERO        */
/*    Staging, and Multi-ISA Verify Stack Headroom                            */
/* -------------------------------------------------------------------------- */
void encode_pair16_helper(const LynxPlan* plan, std::vector<AlignedMem>& sh, std::size_t sb) {
    lynx_ro_t d_ro[16]{};
    lynx_rw_t p_rw[4]{};
    for (uint32_t i = 0u; i < 16u; ++i) d_ro[i] = {sh[i].ptr, sb};
    for (uint32_t i = 0u; i < 4u; ++i)  p_rw[i] = {sh[16u + i].ptr, sb};
    lynx_need_t eneed = lynx::zero_init<lynx_need_t>();
    REQUIRE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 20u, &eneed) == LYNX_SUCCESS);
    AlignedMem ews(eneed.workspace_bytes, 0x11);
    lynx_in_t ein = lynx::zero_init<lynx_in_t>();
    ein.space = LYNX_EXACT_SLOTS; ein.buffers = d_ro; ein.count = 16u;
    lynx_out_t eout = lynx::zero_init<lynx_out_t>();
    eout.buffers = p_rw; eout.count = 4u;
    lynx_exec_t eex = lynx::zero_init<lynx_exec_t>();
    eex.workers = 1u; eex.workspace = {ews.ptr, ews.size};
    REQUIRE(lynx_encode(plan, &ein, &eout, &eex) == LYNX_SUCCESS);
}

void test_exact_small_transfer_bounds_oversized_sector_zero_and_verify_stack() {
    /* (A) LYNX_IO_EXACT with max_transfer=128 and sector_bytes in {0, 4096, 32768} */
    for (uint32_t sec_cfg : {0u, 4096u, 32768u}) {
        const std::size_t sb = 8192u;
        const lynx_config_t cfg = make_clay101_16_4_cfg(sb);
        lynx_info_t info = lynx::zero_init<lynx_info_t>();
        REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS);
        AlignedMem ps(static_cast<std::size_t>(info.plan_bytes), 0x11);
        LynxPlan* plan = nullptr;
        REQUIRE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, ps.ptr, ps.size, &plan) == LYNX_SUCCESS);

        XorShift64 rng(UINT64_C(0x7700123400000001) + sec_cfg);
        std::vector<AlignedMem> sh(20u);
        for (uint32_t i = 0u; i < 20u; ++i) {
            sh[i].reset(sb, static_cast<uint8_t>(0x30u + i));
            if (i < 16u) rng.fill(sh[i].ptr, sb);
        }
        encode_pair16_helper(plan, sh, sb);

        lynx_repair_request_t req = lynx::zero_init<lynx_repair_request_t>();
        req.method    = LYNX_PAIR;
        req.objective = LYNX_MIN_BYTES;
        req.trust     = LYNX_TRUST_INPUTS;
        mask_set(&req.unavailable, 2u);
        mask_set(&req.unavailable, 17u);
        req.wanted = req.unavailable;

        lynx_io_limits_t lim = lynx::zero_init<lynx_io_limits_t>();
        lim.policy       = LYNX_IO_EXACT;
        lim.sector_bytes = sec_cfg;
        lim.max_transfer = 128u;

        lynx_build_t bnd = lynx::zero_init<lynx_build_t>();
        bnd.mode = LYNX_BOUND;
        REQUIRE(lynx_plan_repair(plan, &req, &lim, &bnd) == LYNX_SUCCESS);
        REQUIRE(bnd.scratch_bytes > 0u && bnd.storage_bytes > 0u);

        AlignedMem sc_exact(bnd.scratch_bytes, 0xCC);
        lynx_build_t meas = lynx::zero_init<lynx_build_t>();
        meas.mode    = LYNX_MEASURE;
        meas.scratch = {sc_exact.ptr, bnd.scratch_bytes};
        REQUIRE(lynx_plan_repair(plan, &req, &lim, &meas) == LYNX_SUCCESS);
        REQUIRE(meas.storage_bytes <= bnd.storage_bytes);

        AlignedMem st_exact(meas.storage_bytes, 0xDD);
        lynx_build_t bld = lynx::zero_init<lynx_build_t>();
        bld.mode    = LYNX_BUILD;
        bld.scratch = {sc_exact.ptr, bnd.scratch_bytes};
        bld.storage = {st_exact.ptr, meas.storage_bytes};
        REQUIRE(lynx_plan_repair(plan, &req, &lim, &bld) == LYNX_SUCCESS);
        REQUIRE(bld.plan != nullptr);

        lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
        REQUIRE(lynx_io_plan_info(bld.plan, &ioi) == LYNX_SUCCESS);
        REQUIRE(ioi.source_count == 1024u);

        std::vector<lynx_ro_t> src_ro(ioi.source_count);
        for (std::size_t s = 0u; s < ioi.source_count; ++s) {
            const lynx_source_t& src_s = ioi.sources[s];
            REQUIRE(src_s.len <= 128u);
            src_ro[s] = {sh[src_s.node].ptr + src_s.off, static_cast<std::size_t>(src_s.len)};
        }

        AlignedMem out0(sb, 0xEE), out1(sb, 0xFF);
        lynx_rw_t out_rw[2] = {{out0.ptr, sb}, {out1.ptr, sb}};
        lynx_in_t rin = lynx::zero_init<lynx_in_t>();
        rin.space   = LYNX_SOURCE_SLOTS;
        rin.buffers = src_ro.data();
        rin.count   = ioi.source_count;
        rin.binding = &ioi.binding_hash;
        lynx_out_t rout = lynx::zero_init<lynx_out_t>();
        rout.buffers = out_rw;
        rout.count   = 2u;

        lynx_need_t need = lynx::zero_init<lynx_need_t>();
        REQUIRE(lynx_requirements(plan, LYNX_OP_REPAIR, bld.plan, nullptr, 1u,
                                  rin.count + rout.count, &need) == LYNX_SUCCESS);
        AlignedMem rws(need.workspace_bytes, 0xAA);
        lynx_exec_t rex = lynx::zero_init<lynx_exec_t>();
        rex.workers   = 1u;
        rex.workspace = {rws.ptr, need.workspace_bytes};
        REQUIRE(lynx_repair_from_slices(plan, bld.plan, &rin, &rout, &rex) == LYNX_SUCCESS);
        REQUIRE(std::memcmp(out0.ptr, sh[2].ptr, sb) == 0);
        REQUIRE(std::memcmp(out1.ptr, sh[17].ptr, sb) == 0);

        lynx_io_plan_destroy(bld.plan);
        lynx_plan_destroy(plan);
    }

    /* (B) Oversized sector_bytes (32768 > shard_bytes=1024) with LYNX_SOURCE_SLOTS + LYNX_ZERO pieces */
    {
        const std::size_t sb = 1024u;
        const uint32_t big_sec = 32768u;
        const lynx_config_t cfg = make_clay101_16_4_cfg(sb);
        lynx_info_t info = lynx::zero_init<lynx_info_t>();
        REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS);
        AlignedMem ps(static_cast<std::size_t>(info.plan_bytes), 0x22);
        LynxPlan* plan = nullptr;
        REQUIRE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, ps.ptr, ps.size, &plan) == LYNX_SUCCESS);

        std::vector<AlignedMem> sh(20u);
        for (uint32_t i = 0u; i < 20u; ++i) {
            sh[i].reset(sb, 0x00u);
        }
        /* Case B1: all-zero valid codeword via pure LYNX_ZERO 32 KiB pieces (descriptors == min_in + want_cnt) */
        encode_pair16_helper(plan, sh, sb);

        lynx_repair_request_t req = lynx::zero_init<lynx_repair_request_t>();
        req.method    = LYNX_PAIR;
        req.objective = LYNX_MIN_BYTES;
        req.trust     = LYNX_TRUST_INPUTS;
        mask_set(&req.unavailable, 0u);
        mask_set(&req.unavailable, 5u);
        req.wanted = req.unavailable;

        lynx_io_limits_t lim = lynx::zero_init<lynx_io_limits_t>();
        lim.policy       = LYNX_IO_MIN_BYTES;
        lim.sector_bytes = big_sec;

        lynx_build_t bnd = lynx::zero_init<lynx_build_t>();
        bnd.mode = LYNX_BOUND;
        REQUIRE(lynx_plan_repair(plan, &req, &lim, &bnd) == LYNX_SUCCESS);
        AlignedMem sc(bnd.scratch_bytes, 0x55);
        AlignedMem st(bnd.storage_bytes, 0x66);
        lynx_build_t bld = lynx::zero_init<lynx_build_t>();
        bld.mode    = LYNX_BUILD;
        bld.scratch = {sc.ptr, bnd.scratch_bytes};
        bld.storage = {st.ptr, bnd.storage_bytes};
        REQUIRE(lynx_plan_repair(plan, &req, &lim, &bld) == LYNX_SUCCESS);

        lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
        REQUIRE(lynx_io_plan_info(bld.plan, &ioi) == LYNX_SUCCESS);
        REQUIRE(ioi.source_count == 16u);

        std::vector<lynx_piece_t> zpieces(ioi.source_count);
        for (std::size_t s = 0u; s < ioi.source_count; ++s) {
            REQUIRE(ioi.sources[s].len == big_sec);
            zpieces[s].slot       = static_cast<uint32_t>(s);
            zpieces[s].buffer     = LYNX_ZERO;
            zpieces[s].slot_off   = 0u;
            zpieces[s].buffer_off = 0u;
            zpieces[s].len        = ioi.sources[s].len;
        }

        AlignedMem out0(sb, 0x99), out1(sb, 0x88);
        lynx_rw_t out_rw[2] = {{out0.ptr, sb}, {out1.ptr, sb}};
        lynx_in_t zin = lynx::zero_init<lynx_in_t>();
        zin.space       = LYNX_SOURCE_SLOTS;
        zin.buffers     = nullptr;
        zin.count       = 0u;
        zin.pieces      = zpieces.data();
        zin.piece_count = zpieces.size();
        zin.binding     = &ioi.binding_hash;
        lynx_out_t rout = lynx::zero_init<lynx_out_t>();
        rout.buffers = out_rw;
        rout.count   = 2u;

        lynx_need_t zneed = lynx::zero_init<lynx_need_t>();
        REQUIRE(lynx_requirements(plan, LYNX_OP_REPAIR, bld.plan, nullptr, 1u,
                                  zin.count + zin.piece_count + rout.count, &zneed) == LYNX_SUCCESS);
        AlignedMem zws(zneed.workspace_bytes, 0x77);
        lynx_exec_t zex = lynx::zero_init<lynx_exec_t>();
        zex.workers   = 1u;
        zex.workspace = {zws.ptr, zneed.workspace_bytes};
        REQUIRE(lynx_repair_from_slices(plan, bld.plan, &zin, &rout, &zex) == LYNX_SUCCESS);
        REQUIRE(std::memcmp(out0.ptr, sh[0].ptr, sb) == 0);
        REQUIRE(std::memcmp(out1.ptr, sh[5].ptr, sb) == 0);

        /* Case B2: non-zero stripe with 1024 B real shard piece + 31744 B LYNX_ZERO sector tail */
        XorShift64 rng(UINT64_C(0x9100910000000001));
        for (uint32_t i = 0u; i < 16u; ++i) {
            rng.fill(sh[i].ptr, sb);
        }
        encode_pair16_helper(plan, sh, sb);

        std::vector<lynx_ro_t> real_ro(ioi.source_count);
        std::vector<lynx_piece_t> mpieces(ioi.source_count * 2u);
        for (std::size_t s = 0u; s < ioi.source_count; ++s) {
            real_ro[s] = {sh[ioi.sources[s].node].ptr, sb};
            mpieces[2u * s] = {
                static_cast<uint32_t>(s),
                static_cast<uint32_t>(s),
                0u,
                0u,
                sb
            };
            mpieces[2u * s + 1u] = {
                static_cast<uint32_t>(s),
                LYNX_ZERO,
                sb,
                0u,
                static_cast<uint64_t>(big_sec) - sb
            };
        }
        lynx_in_t min_in = lynx::zero_init<lynx_in_t>();
        min_in.space       = LYNX_SOURCE_SLOTS;
        min_in.buffers     = real_ro.data();
        min_in.count       = real_ro.size();
        min_in.pieces      = mpieces.data();
        min_in.piece_count = mpieces.size();
        min_in.binding     = &ioi.binding_hash;

        lynx_need_t mneed = lynx::zero_init<lynx_need_t>();
        REQUIRE(lynx_requirements(plan, LYNX_OP_REPAIR, bld.plan, nullptr, 1u,
                                  min_in.count + min_in.piece_count + rout.count, &mneed) == LYNX_SUCCESS);
        AlignedMem mws(mneed.workspace_bytes, 0x44);
        lynx_exec_t mex = lynx::zero_init<lynx_exec_t>();
        mex.workers   = 1u;
        mex.workspace = {mws.ptr, mneed.workspace_bytes};
        REQUIRE(lynx_repair_from_slices(plan, bld.plan, &min_in, &rout, &mex) == LYNX_SUCCESS);
        REQUIRE(std::memcmp(out0.ptr, sh[0].ptr, sb) == 0);
        REQUIRE(std::memcmp(out1.ptr, sh[5].ptr, sb) == 0);

        lynx_io_plan_destroy(bld.plan);
        lynx_plan_destroy(plan);
    }

    /* (C) Multi-ISA SHARED16 lynx_verify correctness (incl. AVX2 grouped fused-pair verifier) */
    {
        const LynxCpuIsa isas[] = {
            LYNX_ISA_SCALAR, LYNX_ISA_SSSE3, LYNX_ISA_AVX2,
            LYNX_ISA_AVX2_GFNI, LYNX_ISA_AVX512, LYNX_ISA_AVX512_GFNI, LYNX_ISA_NEON
        };
        const std::size_t sb = 32768u;
        const lynx_config_t cfg = make_clay101_16_4_cfg(sb);
        for (LynxCpuIsa isa : isas) {
            if (!lynx_internal::isa_is_supported(isa)) {
                continue;
            }
            lynx_info_t info = lynx::zero_init<lynx_info_t>();
            REQUIRE(lynx_describe(&cfg, nullptr, isa, &info) == LYNX_SUCCESS);
            AlignedMem ps(static_cast<std::size_t>(info.plan_bytes), 0x33);
            LynxPlan* plan = nullptr;
            REQUIRE(lynx_plan_create(&cfg, nullptr, isa, ps.ptr, ps.size, &plan) == LYNX_SUCCESS);

            XorShift64 rng(UINT64_C(0xA300A30000000001) + static_cast<uint64_t>(isa));
            std::vector<AlignedMem> sh(20u);
            for (uint32_t i = 0u; i < 20u; ++i) {
                sh[i].reset(sb, 0x00u);
                if (i < 16u) rng.fill(sh[i].ptr, sb);
            }
            encode_pair16_helper(plan, sh, sb);

            lynx_ro_t all_ro[20]{};
            for (uint32_t i = 0u; i < 20u; ++i) {
                all_ro[i] = {sh[i].ptr, sb};
            }
            lynx_in_t vin = lynx::zero_init<lynx_in_t>();
            vin.space   = LYNX_EXACT_SLOTS;
            vin.buffers = all_ro;
            vin.count   = 20u;

            lynx_need_t vneed = lynx::zero_init<lynx_need_t>();
            REQUIRE(lynx_requirements(plan, LYNX_OP_VERIFY, nullptr, nullptr, 1u, 20u, &vneed) == LYNX_SUCCESS);
            AlignedMem vws(vneed.workspace_bytes, 0xCC);
            lynx_exec_t vex = lynx::zero_init<lynx_exec_t>();
            vex.workers   = 1u;
            vex.workspace = {vws.ptr, vneed.workspace_bytes};
            REQUIRE(lynx_verify(plan, &vin, &vex) == LYNX_SUCCESS);

            sh[19].ptr[sb - 1u] ^= 0x01u;
            REQUIRE(lynx_verify(plan, &vin, &vex) == LYNX_DATA_CORRUPTED);
            sh[19].ptr[sb - 1u] ^= 0x01u;

            /* 8-worker MT verify path */
            SimplePool pool;
            lynx_need_t vneed_mt = lynx::zero_init<lynx_need_t>();
            REQUIRE(lynx_requirements(plan, LYNX_OP_VERIFY, nullptr, nullptr, 8u, 20u, &vneed_mt) == LYNX_SUCCESS);
            AlignedMem vws_mt(vneed_mt.workspace_bytes, 0xCD);
            lynx_exec_t vex_mt = lynx::zero_init<lynx_exec_t>();
            vex_mt.workers   = 8u;
            vex_mt.parallel_for = &SimplePool::run;
            vex_mt.ctx          = &pool;
            vex_mt.workspace = {vws_mt.ptr, vneed_mt.workspace_bytes};
            REQUIRE(lynx_verify(plan, &vin, &vex_mt) == LYNX_SUCCESS);

            /* Reuse identical arena across 1T <-> 2T <-> 8T (128 B scratch-origin shifts) */
            for (uint32_t w_reuse : {1u, 2u, 8u, 1u}) {
                lynx_exec_t vex_r = lynx::zero_init<lynx_exec_t>();
                vex_r.workers = w_reuse;
                if (w_reuse > 1u) {
                    vex_r.parallel_for = &SimplePool::run;
                    vex_r.ctx          = &pool;
                }
                vex_r.workspace = {vws_mt.ptr, vneed_mt.workspace_bytes};
                REQUIRE(lynx_verify(plan, &vin, &vex_r) == LYNX_SUCCESS);
            }

            lynx_plan_destroy(plan);
        }
    }
}

} // namespace

int main() {
    (void)lynx_detected_isa();
    test_exhaustive_4845_mds_and_auto_full_invariance();
    test_multi_isa_exhaustive_190_and_zero_alloc();
    test_negative_validation_and_provenance_antiforgery();
    test_regions_resident_exclusion_budgets_and_rebind();
    test_leaf_sha256_subset_wanted_and_misaligned_8t();
    test_exact_small_transfer_bounds_oversized_sector_zero_and_verify_stack();

    std::printf("[PASS] test_clay_pair16: %" PRIu64 " checks, %" PRIu64 " failures\n",
                g_checks, g_fails);
    return (g_fails == 0u) ? 0 : 1;
}
