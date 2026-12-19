/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * test_clay_r6.cpp — Exhaustive Verification Suite for Lynx r = 6 Exact-MDS
 * Regenerating Profiles:
 *   - Profile 105: LYNX_PROFILE_SHARED16_R6 (All-Node Shared16-r6-Tz, alpha=16, k in [6,18])
 *   - Profile 106: LYNX_PROFILE_FLAT64_R6   (XorSym-Flat6+Flat4, alpha=6+4, k in [6,24])
 *
 * Verifies:
 *   1. C11 ABI & C++20 lynx.hpp wire descriptor / recommender / negative validation
 *   2. Cross-ISA bit-exact equivalence across all 6 x86 ISAs (SCALAR..AVX512_GFNI)
 *   3. Exhaustive 8,008 / 8,008 10+6 6-loss real-payload MDS decode for BOTH profiles
 *   4. Multi-k scaling (6+6..18+6 & 6+6..24+6) + worst-case cyclic {3,6,7,10,12,13} + 8T MT
 *   5. Exhaustive 16/16 1-loss & 120/120 2-loss 0xDE-poisoned + nullptr partial-read repairs
 *      + exact physical 4 KiB sector counts & <= 2 extent budgets + slow_mask straggler bypass
 *   6. Bounded-distance silent corruption healing (2e + s <= 6, e = 1, 2, 3) + A3 VTC atomicity
 *   7. Mandatory negative singular controls (Shared16-r6 1B c=0x07 @ {0,2,4,7,11,13};
 *      Flat6 16+6 Cauchy 0x20 @ {0,5,9,13,18,19}) + 23-symbol --wrap=malloc zero-hot-alloc audit.
 */

#define LYNX_BENCH_DEFINE_ALLOC_WRAP_IMPL 1
#include "../../bench/common/lynx_bench_alloc_audit.hpp"

#include "lynx/lynx.h"
#include "lynx/lynx.hpp"
#include "core/lynx_internal.hpp"
#include "integrity/lynx_sha256.hpp"
#include "profiles/clay_r6/clay_r6_engine.hpp"
#include "profiles/clay_r6/clay_r6_kernels.hpp"

#include <algorithm>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <thread>
#include <numeric>
#include <vector>

namespace {

uint64_t g_checks = 0u;

void require_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FATAL] test_clay_r6.cpp:%d: %s\n", line, expr);
        std::exit(1);
    }
}

#define REQUIRE(expr) require_impl(static_cast<bool>(expr), #expr, __LINE__)

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed) noexcept
        : s(seed != 0u ? seed : UINT64_C(0x9E3779B97F4A7C15)) {}
    uint64_t next() noexcept {
        uint64_t x = s;
        x ^= x << 13u;
        x ^= x >> 7u;
        x ^= x << 17u;
        s = x;
        return x;
    }
    void fill(uint8_t* p, std::size_t n) noexcept {
        for (std::size_t i = 0u; i < n; ++i) {
            p[i] = static_cast<uint8_t>(next() & 0xFFu);
        }
    }
};

struct AlignedMem {
    uint8_t*    ptr  = nullptr;
    std::size_t size = 0u;

    explicit AlignedMem(std::size_t bytes = 0u, uint8_t fill_byte = 0u) {
        reset(bytes, fill_byte);
    }
    ~AlignedMem() {
        if (ptr != nullptr) lynx_free_aligned(ptr);
    }
    AlignedMem(const AlignedMem&) = delete;
    AlignedMem& operator=(const AlignedMem&) = delete;
    AlignedMem(AlignedMem&& o) noexcept : ptr(o.ptr), size(o.size) {
        o.ptr = nullptr;
        o.size = 0u;
    }
    AlignedMem& operator=(AlignedMem&& o) noexcept {
        if (this != &o) {
            if (ptr != nullptr) lynx_free_aligned(ptr);
            ptr = o.ptr;
            size = o.size;
            o.ptr = nullptr;
            o.size = 0u;
        }
        return *this;
    }
    void reset(std::size_t bytes, uint8_t fill_byte = 0u) {
        if (ptr != nullptr) {
            lynx_free_aligned(ptr);
            ptr = nullptr;
        }
        size = bytes;
        if (bytes > 0u) {
            ptr = static_cast<uint8_t*>(lynx_alloc_aligned(bytes));
            REQUIRE(ptr != nullptr);
            std::memset(ptr, fill_byte, bytes);
        }
    }
};

/* Adversarial reverse-order parallel_for + real std::thread parallel_for: */
void LYNX_CALL reverse_parallel_for(
    void*       /*ctx*/,
    uint32_t    workers,
    std::size_t count,
    LynxTaskFn  task,
    void*       task_arg) {
    const uint32_t w = (workers == 0u) ? 1u : workers;
    for (int32_t wi = static_cast<int32_t>(w) - 1; wi >= 0; --wi) {
        const uint32_t u = static_cast<uint32_t>(wi);
        const std::size_t b = (count * u) / w;
        const std::size_t e = (count * (u + 1u)) / w;
        if (b < e) task(task_arg, u, b, e);
    }
}

void LYNX_CALL threaded_parallel_for(
    void*       /*ctx*/,
    uint32_t    workers,
    std::size_t count,
    LynxTaskFn  task,
    void*       task_arg) {
    const uint32_t w = (workers == 0u) ? 1u : workers;
    std::vector<std::thread> ts;
    ts.reserve(w);
    for (uint32_t u = 0u; u < w; ++u) {
        const std::size_t b = (count * u) / w;
        const std::size_t e = (count * (u + 1u)) / w;
        if (b < e) {
            ts.emplace_back([=]() { task(task_arg, u, b, e); });
        }
    }
    for (auto& t : ts) t.join();
}

void mask_set_bit(lynx_mask_t* m, uint32_t bit) noexcept {
    m->words[bit >> 6u] |= (UINT64_C(1) << (bit & 63u));
}

bool mask_has_bit(const lynx_mask_t& m, uint32_t bit) noexcept {
    return ((m.words[bit >> 6u] >> (bit & 63u)) & UINT64_C(1)) != 0u;
}

/* Independent bit-by-bit GF(2^8) 0x11D oracle for negative singular controls: */
uint8_t gf256_mul_oracle(uint8_t a, uint8_t b) noexcept {
    uint8_t res = 0u;
    for (uint32_t bit = 0u; bit < 8u; ++bit) {
        if ((b & 1u) != 0u) res = static_cast<uint8_t>(res ^ a);
        const uint8_t hi = static_cast<uint8_t>(a & 0x80u);
        a = static_cast<uint8_t>(a << 1u);
        if (hi != 0u) a = static_cast<uint8_t>(a ^ 0x1Du);
        b = static_cast<uint8_t>(b >> 1u);
    }
    return res;
}

uint8_t gf256_pow_oracle(uint8_t v, uint32_t e) noexcept {
    uint8_t r = 1u;
    for (uint32_t i = 0u; i < e; ++i) r = gf256_mul_oracle(r, v);
    return r;
}

uint8_t gf256_inv_oracle(uint8_t a) noexcept {
    if (a == 0u) return 0u;
    return gf256_pow_oracle(a, 254u);
}

uint32_t gf256_rank_oracle(std::vector<std::vector<uint8_t>> m, uint32_t nrows, uint32_t ncols) {
    uint32_t rk = 0u;
    for (uint32_t col = 0u; col < ncols && rk < nrows; ++col) {
        int32_t piv = -1;
        for (uint32_t r = rk; r < nrows; ++r) {
            if (m[r][col] != 0u) {
                piv = static_cast<int32_t>(r);
                break;
            }
        }
        if (piv < 0) continue;
        std::swap(m[rk], m[static_cast<uint32_t>(piv)]);
        const uint8_t ip = gf256_inv_oracle(m[rk][col]);
        for (uint32_t j = col; j < ncols; ++j) m[rk][j] = gf256_mul_oracle(m[rk][j], ip);
        for (uint32_t r = 0u; r < nrows; ++r) {
            if (r != rk && m[r][col] != 0u) {
                const uint8_t f = m[r][col];
                for (uint32_t j = col; j < ncols; ++j) {
                    m[r][j] = static_cast<uint8_t>(m[r][j] ^ gf256_mul_oracle(f, m[rk][j]));
                }
            }
        }
        ++rk;
    }
    return rk;
}

/* ========================================================================== */
/* 1. Wire Descriptor, Recommender, C++20 Helpers & Validation Hygiene        */
/* ========================================================================== */

void test_wire_and_validation() {
    /* Confirm existing r = 4 recommender is 100% unchanged! */
    {
        lynx_config_t req = lynx::zero_init<lynx_config_t>();
        req.k = 10u;
        req.r = 4u;
        lynx_config_t rec = lynx::zero_init<lynx_config_t>();
        REQUIRE(lynx_recommend_profile(&req, nullptr, &rec) == LYNX_SUCCESS);
        REQUIRE(rec.profile == LYNX_CLAY_SHARED16);
    }

    /* Confirm r = 6 recommender selects SHARED16_R6 for 10+6, FLAT64_R6 for MUTABLE & 24+6: */
    {
        lynx_config_t req = lynx::zero_init<lynx_config_t>();
        req.k = 10u;
        req.r = 6u;
        lynx_config_t rec = lynx::zero_init<lynx_config_t>();
        REQUIRE(lynx_recommend_profile(&req, nullptr, &rec) == LYNX_SUCCESS);
        REQUIRE(rec.profile == LYNX_PROFILE_SHARED16_R6);

        lynx_workload_t wl = lynx::zero_init<lynx_workload_t>();
        wl.workload = LYNX_MUTABLE;
        REQUIRE(lynx_recommend_profile(&req, &wl, &rec) == LYNX_SUCCESS);
        REQUIRE(rec.profile == LYNX_PROFILE_FLAT64_R6);

        req.k = 24u;
        REQUIRE(lynx_recommend_profile(&req, nullptr, &rec) == LYNX_SUCCESS);
        REQUIRE(rec.profile == LYNX_PROFILE_FLAT64_R6);
    }

    /* Wire pack/unpack/inspect roundtrip & negative validation checks: */
    const lynx_config_t c105 = lynx::make_shared16_r6_config(10u, 32768u);
    const lynx_config_t c106 = lynx::make_flat64_r6_config(20u, 65536u);

    for (const lynx_config_t& cfg : {c105, c106}) {
        lynx_info_t info = lynx::zero_init<lynx_info_t>();
        REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS);
        REQUIRE(info.distance == 7u);
        REQUIRE(info.plan_bytes == 8192u);

        lynx_wire_header_t hdr{};
        REQUIRE(lynx_wire_unpack(&info.wire, &hdr) == LYNX_SUCCESS);
        REQUIRE(hdr.profile == cfg.profile);
        REQUIRE(hdr.k == cfg.k && hdr.r == 6u);

        lynx_wire_descriptor_t repacked{};
        REQUIRE(lynx_wire_pack(&hdr, &repacked) == LYNX_SUCCESS);
        REQUIRE(std::memcmp(repacked.bytes, info.wire.bytes, LYNX_WIRE_DESCRIPTOR_BYTES) == 0);

        lynx_config_t inspected = lynx::zero_init<lynx_config_t>();
        REQUIRE(lynx_inspect_wire(&repacked, &inspected) == LYNX_SUCCESS);
        REQUIRE(inspected.profile == cfg.profile && inspected.k == cfg.k && inspected.r == 6u);

        AlignedMem plan_mem(static_cast<std::size_t>(info.plan_bytes));
        LynxPlan* plan = nullptr;
        REQUIRE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, plan_mem.ptr, plan_mem.size, &plan) == LYNX_SUCCESS);
        for (uint32_t nd = 0u; nd < cfg.k + 6u; ++nd) {
            lynx_node_info_t ni = lynx::zero_init<lynx_node_info_t>();
            REQUIRE(lynx_node_info(plan, nd, &ni) == LYNX_SUCCESS);
            REQUIRE(ni.kind == ((nd < cfg.k) ? LYNX_DATA : LYNX_GLOBAL));
            for (uint32_t z = 0u; z < info.alpha; ++z) {
                uint32_t slot = UINT32_MAX;
                REQUIRE(lynx_plane_slot(plan, nd, z, &slot) == LYNX_SUCCESS);
                REQUIRE(slot < info.alpha);
            }
        }
        lynx_plan_destroy(plan);
    }

    /* Literal wire construction-tag roundtrip & stale-tag rejection across EVERY width boundary (R3-B1): */
    {
        struct WireBoundaryExpect {
            LynxProfile prof;
            uint32_t    k;
            uint32_t    alpha;
            uint32_t    ring_param;
            uint32_t    generator_tag;
            uint32_t    group_tag;
            uint32_t    stale_bad_ring;
        };
        const WireBoundaryExpect kBounds[] = {
            {static_cast<LynxProfile>(LYNX_PROFILE_SHARED16_R6),  6u, 16u, 0x00000020u, 0x00060001u,        16u, 0x0000002Bu},
            {static_cast<LynxProfile>(LYNX_PROFILE_SHARED16_R6), 10u, 16u, 0x00000020u, 0x00060001u,        16u, 0x0000002Bu},
            {static_cast<LynxProfile>(LYNX_PROFILE_SHARED16_R6), 11u, 16u, 0x0000002Bu, 0x00060002u,        20u, 0x00000020u},
            {static_cast<LynxProfile>(LYNX_PROFILE_SHARED16_R6), 14u, 16u, 0x0000002Bu, 0x00060002u,        20u, 0x00000020u},
            {static_cast<LynxProfile>(LYNX_PROFILE_SHARED16_R6), 15u, 16u, 0x0000002Bu, 0x00060002u,        24u, 0x00000020u},
            {static_cast<LynxProfile>(LYNX_PROFILE_SHARED16_R6), 18u, 16u, 0x0000002Bu, 0x00060002u,        24u, 0x00000020u},
            {static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6),    6u, 10u, 0x00200020u, 0x00000A01u, 0x00060004u, 0x0060002Bu},
            {static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6),   10u, 10u, 0x00200020u, 0x00000A01u, 0x00060004u, 0x0060002Bu},
            {static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6),   11u, 10u, 0x0060002Bu, 0x00001002u, 0x00060004u, 0x00270020u},
            {static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6),   12u, 10u, 0x0060002Bu, 0x00001002u, 0x00060004u, 0x00270020u},
            {static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6),   15u, 10u, 0x0060002Bu, 0x00001002u, 0x00060004u, 0x00230020u},
            {static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6),   16u, 10u, 0x0060002Bu, 0x00001002u, 0x00060004u, 0x00270020u},
            {static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6),   17u, 10u, 0x00040006u, 0x00001802u, 0x00060004u, 0x0060002Bu},
            {static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6),   24u, 10u, 0x00040006u, 0x00001802u, 0x00060004u, 0x0060002Bu},
        };
        for (const auto& wb : kBounds) {
            const lynx_config_t wcfg = (wb.prof == LYNX_PROFILE_SHARED16_R6)
                                           ? lynx::make_shared16_r6_config(wb.k, 32768u)
                                           : lynx::make_flat64_r6_config(wb.k, 32768u);
            lynx_info_t winfo = lynx::zero_init<lynx_info_t>();
            REQUIRE(lynx_describe(&wcfg, nullptr, LYNX_ISA_AUTO, &winfo) == LYNX_SUCCESS);
            lynx_wire_header_t wh{};
            REQUIRE(lynx_wire_unpack(&winfo.wire, &wh) == LYNX_SUCCESS);
            REQUIRE(wh.profile == static_cast<uint16_t>(wb.prof));
            REQUIRE(wh.k == wb.k && wh.r == 6u && wh.l == 0u);
            REQUIRE(wh.alpha == wb.alpha);
            REQUIRE(wh.field_tag == 0x0000011Du);
            REQUIRE(wh.ring_param == wb.ring_param);
            REQUIRE(wh.generator_tag == wb.generator_tag);
            REQUIRE(wh.group_tag == wb.group_tag);

            lynx_wire_descriptor_t rep{};
            REQUIRE(lynx_wire_pack(&wh, &rep) == LYNX_SUCCESS);
            REQUIRE(std::memcmp(rep.bytes, winfo.wire.bytes, LYNX_WIRE_DESCRIPTOR_BYTES) == 0);

            /* Mismatched / stale ring_param or generator_tag MUST fail closed with LYNX_WIRE_MISMATCH: */
            lynx_wire_header_t bad_wh = wh;
            bad_wh.ring_param = wb.stale_bad_ring;
            REQUIRE(lynx_wire_pack(&bad_wh, &rep) == LYNX_WIRE_MISMATCH);
            bad_wh = wh;
            bad_wh.generator_tag ^= 0x3u;
            REQUIRE(lynx_wire_pack(&bad_wh, &rep) == LYNX_WIRE_MISMATCH);
        }
    }

    /* Negative geometry & shard_bytes boundaries (incl. S = 3072 Frobenius gap on FLAT64_R6!): */
    {
        lynx_info_t info = lynx::zero_init<lynx_info_t>();
        lynx_config_t bad = lynx::make_flat64_r6_config(10u, 3072u);
        REQUIRE(lynx_describe(&bad, nullptr, LYNX_ISA_AUTO, &info) == LYNX_INVALID_SIZE);
        bad = lynx::make_flat64_r6_config(10u, 4608u); /* 512 * 9 -> valid! */
        REQUIRE(lynx_describe(&bad, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS);
        bad = lynx::make_flat64_r6_config(25u, 4096u);
        REQUIRE(lynx_describe(&bad, nullptr, LYNX_ISA_AUTO, &info) == LYNX_INVALID_GEOMETRY);
        bad = lynx::make_shared16_r6_config(19u, 4096u);
        REQUIRE(lynx_describe(&bad, nullptr, LYNX_ISA_AUTO, &info) == LYNX_INVALID_GEOMETRY);
        bad = lynx::make_shared16_r6_config(10u, 3072u);
        REQUIRE(lynx_describe(&bad, nullptr, LYNX_ISA_AUTO, &info) == LYNX_INVALID_SIZE);
    }
}

/* ========================================================================== */
/* 2. Cross-ISA Bit-Exact Differential Equivalence (All Supported Live ISAs)  */
/* ========================================================================== */

void test_asr_rs_tail_and_prefetch_bounds() {
    /*
     * R3-B4: Exact-sized heap buffers (incl. 129, 191, 192, 193 B) under ASan redzones
     * verify zero out-of-bounds prefetch pointer formation and exact scalar differential
     * parity across all specialized ASR-RS SIMD implementations (5-row & 6-row, accum & overwrite).
     */
    const LynxCpuIsa isas[] = {
        LYNX_ISA_SCALAR,
        LYNX_ISA_AVX512,
        LYNX_ISA_AVX512_GFNI,
        LYNX_ISA_NEON
    };
    const std::size_t kTailSizes[] = {1u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u, 191u, 192u, 193u, 255u, 256u, 257u, 385u};
    const lynx_config_t cfg16 = lynx::make_flat64_r6_config(16u, 4096u);
    lynx_info_t info16 = lynx::zero_init<lynx_info_t>();
    REQUIRE(lynx_describe(&cfg16, nullptr, LYNX_ISA_SCALAR, &info16) == LYNX_SUCCESS);
    lynx_clay_r6::ClayR6EnginePlan ep16{};
    REQUIRE(lynx_clay_r6::clay_r6_engine_init(&cfg16, LYNX_ISA_SCALAR, info16.wire_hash, &ep16) == LYNX_SUCCESS);
    uint8_t G_flat[6 * 16]{};
    for (uint32_t r = 0u; r < 6u; ++r) {
        for (uint32_t c = 0u; c < 16u; ++c) {
            G_flat[r * 16u + c] = ep16.G[r][c];
        }
    }

    XorShift64 rng(UINT64_C(0xA5A2B41291911923));
    for (std::size_t sz : kTailSizes) {
        std::vector<std::vector<uint8_t>> cols_buf(16u);
        const uint8_t* srcs[16]{};
        for (uint32_t c = 0u; c < 16u; ++c) {
            if (c == 5u) {
                srcs[c] = nullptr; /* Exercise nullptr zero-column skip as well */
            } else {
                cols_buf[c].resize(sz);
                rng.fill(cols_buf[c].data(), sz);
                srcs[c] = cols_buf[c].data();
            }
        }
        for (std::size_t rows_out : {std::size_t(4u), std::size_t(5u), std::size_t(6u)}) {
            for (bool accum : {false, true}) {
                std::vector<std::vector<uint8_t>> ref_out(rows_out, std::vector<uint8_t>(sz));
                uint8_t* ref_ptrs[6]{};
                for (std::size_t r = 0u; r < rows_out; ++r) {
                    for (std::size_t b = 0u; b < sz; ++b) {
                        ref_out[r][b] = static_cast<uint8_t>((r * 53u + b * 17u) & 0xFFu);
                    }
                    ref_ptrs[r] = ref_out[r].data();
                }
                lynx_clay_r6::clay_r6_asr_rs_encode_scalar(srcs, 16u, ref_ptrs, rows_out, G_flat, sz, accum, false);

                for (LynxCpuIsa isa : isas) {
                    if (!lynx_internal::isa_is_supported(isa)) continue;
                    const lynx_clay_r6::ClayR6AsrRsEncodeFn fn = lynx_clay_r6::clay_r6_asr_rs_for_isa(isa);
                    REQUIRE(fn != nullptr);
                    std::vector<std::vector<uint8_t>> got_out(rows_out, std::vector<uint8_t>(sz));
                    uint8_t* got_ptrs[6]{};
                    for (std::size_t r = 0u; r < rows_out; ++r) {
                        for (std::size_t b = 0u; b < sz; ++b) {
                            got_out[r][b] = static_cast<uint8_t>((r * 53u + b * 17u) & 0xFFu);
                        }
                        got_ptrs[r] = got_out[r].data();
                    }
                    fn(srcs, 16u, got_ptrs, rows_out, G_flat, sz, accum, false);
                    for (std::size_t r = 0u; r < rows_out; ++r) {
                        REQUIRE(got_out[r] == ref_out[r]);
                    }
                }
            }
        }
    }
}

void test_cross_isa_equivalence() {
    test_asr_rs_tail_and_prefetch_bounds();
    const LynxCpuIsa isas[] = {
        LYNX_ISA_SCALAR,
        LYNX_ISA_SSSE3,
        LYNX_ISA_AVX2,
        LYNX_ISA_AVX2_GFNI,
        LYNX_ISA_AVX512,
        LYNX_ISA_AVX512_GFNI,
        LYNX_ISA_NEON
    };
    const lynx_config_t cfgs[] = {
        lynx::make_shared16_r6_config(10u, 32768u, static_cast<LynxLayout>(LYNX_SHARED_ROTATE)),
        lynx::make_shared16_r6_config(10u, 65536u, static_cast<LynxLayout>(LYNX_SHARED_ROTATE)),
        lynx::make_shared16_r6_config(12u, 4096u,  static_cast<LynxLayout>(LYNX_LAYOUT_LINEAR)),
        lynx::make_shared16_r6_config(18u, 4096u,  static_cast<LynxLayout>(LYNX_SHARED_ROTATE)),
        lynx::make_flat64_r6_config(10u, 32768u),
        lynx::make_flat64_r6_config(14u, 4608u),
        lynx::make_flat64_r6_config(20u, 8192u),
        lynx::make_flat64_r6_config(24u, 8192u)
    };

    XorShift64 rng(UINT64_C(0xC1A70615A5EED01));
    for (const lynx_config_t& cfg : cfgs) {
        const uint32_t k = cfg.k;
        const uint32_t n = k + 6u;
        const std::size_t sb = static_cast<std::size_t>(cfg.shard_bytes);

        std::vector<AlignedMem> shards_ref(n);
        for (uint32_t i = 0u; i < n; ++i) {
            shards_ref[i].reset(sb);
            if (i < k) rng.fill(shards_ref[i].ptr, sb);
        }

        uint32_t tested_isas = 0u;
        for (LynxCpuIsa isa : isas) {
            lynx_info_t info = lynx::zero_init<lynx_info_t>();
            const LynxResult drc = lynx_describe(&cfg, nullptr, isa, &info);
            if (drc == LYNX_PLATFORM_UNSUPPORTED) continue;
            REQUIRE(drc == LYNX_SUCCESS);
            ++tested_isas;

            AlignedMem plan_mem(static_cast<std::size_t>(info.plan_bytes));
            LynxPlan* plan = nullptr;
            REQUIRE(lynx_plan_create(&cfg, nullptr, isa, plan_mem.ptr, plan_mem.size, &plan) == LYNX_SUCCESS);

            /* Encode: */
            lynx_need_t need = lynx::zero_init<lynx_need_t>();
            REQUIRE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, n, &need) == LYNX_SUCCESS);
            AlignedMem ws(need.workspace_bytes);

            std::vector<lynx_ro_t> d_ro(k);
            std::vector<AlignedMem> par_cur(6u);
            std::vector<lynx_rw_t> p_rw(6u);
            for (uint32_t j = 0u; j < k; ++j) d_ro[j] = {shards_ref[j].ptr, sb};
            for (uint32_t r = 0u; r < 6u; ++r) {
                par_cur[r].reset(sb, 0xA5u);
                p_rw[r] = {par_cur[r].ptr, sb};
            }
            lynx_in_t in = lynx::zero_init<lynx_in_t>();
            in.space = LYNX_EXACT_SLOTS; in.buffers = d_ro.data(); in.count = k;
            lynx_out_t out = lynx::zero_init<lynx_out_t>();
            out.buffers = p_rw.data(); out.count = 6u;
            lynx_exec_t ex = lynx::zero_init<lynx_exec_t>();
            ex.workers = 1u; ex.workspace = {ws.ptr, ws.size};
            REQUIRE(lynx_encode(plan, &in, &out, &ex) == LYNX_SUCCESS);

            if (isa == LYNX_ISA_SCALAR) {
                for (uint32_t r = 0u; r < 6u; ++r) std::memcpy(shards_ref[k + r].ptr, par_cur[r].ptr, sb);
            } else {
                for (uint32_t r = 0u; r < 6u; ++r) {
                    REQUIRE(std::memcmp(shards_ref[k + r].ptr, par_cur[r].ptr, sb) == 0);
                }
            }

            /* Verify: */
            REQUIRE(lynx_requirements(plan, LYNX_OP_VERIFY, nullptr, nullptr, 1u, n, &need) == LYNX_SUCCESS);
            AlignedMem vws(need.workspace_bytes);
            std::vector<lynx_ro_t> all_ro(n);
            for (uint32_t i = 0u; i < n; ++i) all_ro[i] = {shards_ref[i].ptr, sb};
            lynx_in_t vin = lynx::zero_init<lynx_in_t>();
            vin.space = LYNX_EXACT_SLOTS; vin.buffers = all_ro.data(); vin.count = n;
            ex.workspace = {vws.ptr, vws.size};
            REQUIRE(lynx_verify(plan, &vin, &ex) == LYNX_SUCCESS);

            /* Test 1-loss, 2-loss, and worst-case cyclic 6-loss {3,6,7,10,12,13} on this ISA! */
            const uint32_t cyc6[6] = {3u, 6u, 7u, 10u, 12u, 13u};
            const uint32_t sym6[6] = {0u, 1u, 2u, 5u, 6u, 7u};
            for (uint32_t case_id = 0u; case_id < 4u; ++case_id) {
                lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>(); rreq.objective = LYNX_MIN_BYTES; rreq.trust = LYNX_TRUST_INPUTS;
                std::vector<uint32_t> er;
                if (case_id == 0u) {
                    er = {k - 1u};
                    rreq.method = LYNX_SINGLE;
                } else if (case_id == 1u) {
                    er = {1u, k};
                    rreq.method = LYNX_PAIR;
                } else if (case_id == 2u) {
                    er.assign(cyc6, cyc6 + 6u);
                    rreq.method = LYNX_FULL;
                } else {
                    er.assign(sym6, sym6 + 6u);
                    rreq.method = LYNX_FULL;
                }
                for (uint32_t e : er) {
                    mask_set_bit(&rreq.unavailable, e);
                    mask_set_bit(&rreq.wanted, e);
                }

                lynx_build_t bnd = lynx::zero_init<lynx_build_t>();
                bnd.mode = LYNX_BOUND;
                REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);
                AlignedMem st_mem(bnd.storage_bytes), sc_mem(bnd.scratch_bytes);
                bnd.mode    = LYNX_BUILD;
                bnd.storage = {st_mem.ptr, st_mem.size};
                bnd.scratch = {sc_mem.ptr, sc_mem.size};
                REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);

                lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
                REQUIRE(lynx_io_plan_info(bnd.plan, &ioi) == LYNX_SUCCESS);

                std::vector<AlignedMem> src_bufs(ioi.source_count);
                std::vector<lynx_ro_t>  src_ro(ioi.source_count);
                for (std::size_t s = 0u; s < ioi.source_count; ++s) {
                    const lynx_source_t& sd = ioi.sources[s];
                    const std::size_t len = static_cast<std::size_t>(sd.len);
                    src_bufs[s].reset(len, 0xDEu);
                    if (sd.off < sb) {
                        const std::size_t rem = sb - static_cast<std::size_t>(sd.off);
                        const std::size_t cp  = (len < rem) ? len : rem;
                        std::memcpy(src_bufs[s].ptr, shards_ref[sd.node].ptr + sd.off, cp);
                    }
                    src_ro[s] = {src_bufs[s].ptr, len};
                }

                std::vector<AlignedMem> out_bufs(er.size());
                std::vector<lynx_rw_t>  out_rw(er.size());
                for (std::size_t i = 0u; i < er.size(); ++i) {
                    out_bufs[i].reset(sb, 0x5Au);
                    out_rw[i] = {out_bufs[i].ptr, sb};
                }

                REQUIRE(lynx_requirements(plan, LYNX_OP_REPAIR, bnd.plan, nullptr, 1u, ioi.source_count, &need) == LYNX_SUCCESS);
                AlignedMem rws(need.workspace_bytes);
                lynx_in_t rin = lynx::zero_init<lynx_in_t>();
                rin.space = LYNX_SOURCE_SLOTS; rin.buffers = src_ro.data(); rin.count = src_ro.size();
                rin.binding = &ioi.binding_hash;
                lynx_out_t rout = lynx::zero_init<lynx_out_t>();
                rout.buffers = out_rw.data(); rout.count = out_rw.size();
                ex.workspace = {rws.ptr, rws.size};
                REQUIRE(lynx_repair_from_slices(plan, bnd.plan, &rin, &rout, &ex) == LYNX_SUCCESS);

                for (std::size_t i = 0u; i < er.size(); ++i) {
                    REQUIRE(std::memcmp(out_bufs[i].ptr, shards_ref[er[i]].ptr, sb) == 0);
                }
                lynx_io_plan_destroy(bnd.plan);
            }
            lynx_plan_destroy(plan);
        }
        REQUIRE(tested_isas >= 2u);
    }
}

/* ========================================================================== */
/* 3. Exhaustive 8,008 / 8,008 Real-Payload 10+6 6-Loss MDS (Both Profiles!)  */
/* ========================================================================== */

void test_exhaustive_8008_mds(LynxProfile prof) {
    const uint64_t sb_u64 = (prof == LYNX_PROFILE_SHARED16_R6) ? 2048u : 4096u;
    const std::size_t sb  = static_cast<std::size_t>(sb_u64);
    const lynx_config_t cfg = (prof == LYNX_PROFILE_SHARED16_R6)
                                  ? lynx::make_shared16_r6_config(10u, sb_u64)
                                  : lynx::make_flat64_r6_config(10u, sb_u64);

    lynx_info_t info = lynx::zero_init<lynx_info_t>();
    REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS);
    AlignedMem plan_mem(static_cast<std::size_t>(info.plan_bytes));
    LynxPlan* plan = nullptr;
    REQUIRE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, plan_mem.ptr, plan_mem.size, &plan) == LYNX_SUCCESS);

    XorShift64 rng(UINT64_C(0x8008100600000000) ^ static_cast<uint64_t>(prof));
    std::vector<AlignedMem> ref(16u);
    std::vector<lynx_ro_t>  d_ro(10u);
    std::vector<lynx_rw_t>  p_rw(6u);
    for (uint32_t i = 0u; i < 16u; ++i) {
        ref[i].reset(sb);
        if (i < 10u) {
            rng.fill(ref[i].ptr, sb);
            d_ro[i] = {ref[i].ptr, sb};
        } else {
            p_rw[i - 10u] = {ref[i].ptr, sb};
        }
    }

    lynx_need_t need = lynx::zero_init<lynx_need_t>();
    REQUIRE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 16u, &need) == LYNX_SUCCESS);
    AlignedMem ews(need.workspace_bytes);
    lynx_in_t ein = lynx::zero_init<lynx_in_t>();
    ein.space = LYNX_EXACT_SLOTS; ein.buffers = d_ro.data(); ein.count = 10u;
    lynx_out_t eout = lynx::zero_init<lynx_out_t>();
    eout.buffers = p_rw.data(); eout.count = 6u;
    lynx_exec_t ex = lynx::zero_init<lynx_exec_t>();
    ex.workers = 1u; ex.workspace = {ews.ptr, ews.size};
    REQUIRE(lynx_encode(plan, &ein, &eout, &ex) == LYNX_SUCCESS);

    /* Direct engine plan view for zero-overhead 8,008-pattern inner loop: */
    lynx_clay_r6::ClayR6EnginePlan reng{};
    REQUIRE(lynx_clay_r6::clay_r6_engine_init(&cfg, LYNX_ISA_AUTO, info.wire_hash, &reng) == LYNX_SUCCESS);
    const std::size_t dws_b = lynx_clay_r6::clay_r6_engine_workspace_bytes(
        &reng, lynx_clay_r6::CLAY_R6_OP_DECODE, 6u, 1u);
    REQUIRE(dws_b > 0u);
    AlignedMem dws(dws_b);
    std::vector<AlignedMem> rec(6u);
    uint8_t* rec_ptrs[6];
    for (uint32_t e = 0u; e < 6u; ++e) {
        rec[e].reset(sb);
        rec_ptrs[e] = rec[e].ptr;
    }

    uint32_t tested = 0u;
    for (uint32_t e0 = 0u; e0 < 11u; ++e0)
    for (uint32_t e1 = e0 + 1u; e1 < 12u; ++e1)
    for (uint32_t e2 = e1 + 1u; e2 < 13u; ++e2)
    for (uint32_t e3 = e2 + 1u; e3 < 14u; ++e3)
    for (uint32_t e4 = e3 + 1u; e4 < 15u; ++e4)
    for (uint32_t e5 = e4 + 1u; e5 < 16u; ++e5) {
        const uint32_t E[6] = {e0, e1, e2, e3, e4, e5};
        const uint8_t* surv[16];
        for (uint32_t i = 0u; i < 16u; ++i) surv[i] = ref[i].ptr;
        for (uint32_t i = 0u; i < 6u; ++i) {
            surv[E[i]] = nullptr; /* Poison erased slots with nullptr! */
            std::memset(rec_ptrs[i], 0xEE, sb);
        }
        REQUIRE(lynx_clay_r6::clay_r6_engine_decode_mt(
                    &reng, E, 6u, surv, rec_ptrs, nullptr, dws.ptr, dws.size) == LYNX_SUCCESS);
        for (uint32_t i = 0u; i < 6u; ++i) {
            REQUIRE(std::memcmp(rec_ptrs[i], ref[E[i]].ptr, sb) == 0);
        }
        ++tested;
    }
    REQUIRE(tested == 8008u);
    lynx_plan_destroy(plan);
}

/* ========================================================================== */
/* 4. Multi-k Scaling (6+6..18+6 & 6+6..24+6) + 8T Multi-Worker Bit-Exactness */
/* ========================================================================== */

void test_multi_k_and_mt() {
    const uint32_t shared_ks[] = {6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u, 18u};
    const uint32_t flat_ks[]   = {6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u, 18u, 19u, 20u, 21u, 22u, 23u, 24u};

    XorShift64 rng(UINT64_C(0x4D545343414C4506));
    auto run_one = [&](LynxProfile prof, uint32_t k, uint64_t sb_u64, uint32_t workers, LynxParallelForFn pfn) {
        const std::size_t sb = static_cast<std::size_t>(sb_u64);
        const uint32_t n = k + 6u;
        const lynx_config_t cfg = (prof == LYNX_PROFILE_SHARED16_R6)
                                      ? lynx::make_shared16_r6_config(k, sb_u64)
                                      : lynx::make_flat64_r6_config(k, sb_u64);

        lynx_info_t info = lynx::zero_init<lynx_info_t>();
        REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS);
        AlignedMem plan_mem(static_cast<std::size_t>(info.plan_bytes));
        LynxPlan* plan = nullptr;
        REQUIRE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, plan_mem.ptr, plan_mem.size, &plan) == LYNX_SUCCESS);

        std::vector<AlignedMem> sh(n);
        std::vector<lynx_ro_t>  d_ro(k);
        std::vector<lynx_rw_t>  p_rw(6u);
        for (uint32_t i = 0u; i < n; ++i) {
            sh[i].reset(sb);
            if (i < k) { rng.fill(sh[i].ptr, sb); d_ro[i] = {sh[i].ptr, sb}; }
            else       { p_rw[i - k] = {sh[i].ptr, sb}; }
        }

        lynx_need_t need = lynx::zero_init<lynx_need_t>();
        REQUIRE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, workers, n, &need) == LYNX_SUCCESS);
        AlignedMem ews(need.workspace_bytes);
        lynx_in_t ein = lynx::zero_init<lynx_in_t>();
        ein.space = LYNX_EXACT_SLOTS; ein.buffers = d_ro.data(); ein.count = k;
        lynx_out_t eout = lynx::zero_init<lynx_out_t>();
        eout.buffers = p_rw.data(); eout.count = 6u;
        lynx_exec_t ex = lynx::zero_init<lynx_exec_t>();
        ex.workers = workers; ex.parallel_for = pfn; ex.workspace = {ews.ptr, ews.size};
        REQUIRE(lynx_encode(plan, &ein, &eout, &ex) == LYNX_SUCCESS);

        /* Verify full stripe under MT: */
        REQUIRE(lynx_requirements(plan, LYNX_OP_VERIFY, nullptr, nullptr, workers, n, &need) == LYNX_SUCCESS);
        AlignedMem vws(need.workspace_bytes);
        std::vector<lynx_ro_t> all_ro(n);
        for (uint32_t i = 0u; i < n; ++i) all_ro[i] = {sh[i].ptr, sb};
        lynx_in_t vin = lynx::zero_init<lynx_in_t>();
        vin.space = LYNX_EXACT_SLOTS; vin.buffers = all_ro.data(); vin.count = n;
        ex.workspace = {vws.ptr, vws.size};
        REQUIRE(lynx_verify(plan, &vin, &ex) == LYNX_SUCCESS);

        /* Test 1-loss, 2-loss, and 6-loss under MT! */
        const uint32_t tests[3][6] = {
            {0u, 0u, 0u, 0u, 0u, 0u},
            {1u, k + 1u, 0u, 0u, 0u, 0u},
            {0u, 2u, k - 2u, k - 1u, k + 1u, k + 4u}
        };
        const uint32_t counts[3] = {1u, 2u, 6u};
        for (uint32_t ti = 0u; ti < 3u; ++ti) {
            lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>(); rreq.objective = LYNX_MIN_BYTES; rreq.trust = LYNX_TRUST_INPUTS;
            rreq.method = (ti == 0u) ? LYNX_SINGLE : ((ti == 1u) ? LYNX_PAIR : LYNX_FULL);
            for (uint32_t j = 0u; j < counts[ti]; ++j) {
                mask_set_bit(&rreq.unavailable, tests[ti][j]);
                mask_set_bit(&rreq.wanted, tests[ti][j]);
            }
            lynx_build_t bnd = lynx::zero_init<lynx_build_t>();
            bnd.mode = LYNX_BOUND;
            REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);
            AlignedMem stm(bnd.storage_bytes), scm(bnd.scratch_bytes);
            bnd.mode = LYNX_BUILD; bnd.storage = {stm.ptr, stm.size}; bnd.scratch = {scm.ptr, scm.size};
            REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);

            lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
            REQUIRE(lynx_io_plan_info(bnd.plan, &ioi) == LYNX_SUCCESS);
            std::vector<AlignedMem> sbuf(ioi.source_count);
            std::vector<lynx_ro_t>  sro(ioi.source_count);
            for (std::size_t s = 0u; s < ioi.source_count; ++s) {
                const lynx_source_t& sd = ioi.sources[s];
                const std::size_t len = static_cast<std::size_t>(sd.len);
                sbuf[s].reset(len, 0xDEu);
                if (sd.off < sb) {
                    const std::size_t rem = sb - static_cast<std::size_t>(sd.off);
                    const std::size_t cp  = (len < rem) ? len : rem;
                    std::memcpy(sbuf[s].ptr, sh[sd.node].ptr + sd.off, cp);
                }
                sro[s] = {sbuf[s].ptr, len};
            }
            std::vector<AlignedMem> obuf(counts[ti]);
            std::vector<lynx_rw_t>  orw(counts[ti]);
            for (uint32_t j = 0u; j < counts[ti]; ++j) {
                obuf[j].reset(sb, 0xCCu);
                orw[j] = {obuf[j].ptr, sb};
            }
            REQUIRE(lynx_requirements(plan, LYNX_OP_REPAIR, bnd.plan, nullptr, workers, ioi.source_count, &need) == LYNX_SUCCESS);
            AlignedMem rws(need.workspace_bytes);
            lynx_in_t rin = lynx::zero_init<lynx_in_t>();
            rin.space = LYNX_SOURCE_SLOTS; rin.buffers = sro.data(); rin.count = sro.size();
            rin.binding = &ioi.binding_hash;
            lynx_out_t rout = lynx::zero_init<lynx_out_t>();
            rout.buffers = orw.data(); rout.count = orw.size();
            ex.workspace = {rws.ptr, rws.size};
            REQUIRE(lynx_repair_from_slices(plan, bnd.plan, &rin, &rout, &ex) == LYNX_SUCCESS);
            for (uint32_t j = 0u; j < counts[ti]; ++j) {
                REQUIRE(std::memcmp(obuf[j].ptr, sh[tests[ti][j]].ptr, sb) == 0);
            }
            lynx_io_plan_destroy(bnd.plan);
        }
        lynx_plan_destroy(plan);
    };

    for (uint32_t k : shared_ks) {
        run_one(static_cast<LynxProfile>(LYNX_PROFILE_SHARED16_R6), k, 16384u, 4u, &reverse_parallel_for);
    }
    for (uint32_t k : flat_ks) {
        run_one(static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6), k, 16384u, 4u, &reverse_parallel_for);
    }
    run_one(static_cast<LynxProfile>(LYNX_PROFILE_SHARED16_R6), 10u, 65536u,  8u, &threaded_parallel_for);
    run_one(static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6),   10u, 262144u, 8u, &threaded_parallel_for);
}

/* ========================================================================== */
/* 5. Exhaustive 16/16 1-Loss & 120/120 2-Loss 0xDE-Poisoned Partial Repairs  */
/*    + Exact Physical 4 KiB Sector Counts, <= 2 Extents & Straggler Bypass   */
/* ========================================================================== */

void test_partial_io_sectors_and_poisoned_repairs() {
    XorShift64 rng(UINT64_C(0x4B49425345435436));

    for (uint64_t sb_u64 : {UINT64_C(32768), UINT64_C(65536)}) {
        const std::size_t sb = static_cast<std::size_t>(sb_u64);
        for (LynxProfile prof : {static_cast<LynxProfile>(LYNX_PROFILE_SHARED16_R6),
                                 static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6)}) {
            const lynx_config_t cfg = (prof == LYNX_PROFILE_SHARED16_R6)
                                          ? lynx::make_shared16_r6_config(10u, sb_u64)
                                          : lynx::make_flat64_r6_config(10u, sb_u64);
            lynx_info_t info = lynx::zero_init<lynx_info_t>();
            REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS);
            AlignedMem plan_mem(static_cast<std::size_t>(info.plan_bytes));
            LynxPlan* plan = nullptr;
            REQUIRE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, plan_mem.ptr, plan_mem.size, &plan) == LYNX_SUCCESS);

            std::vector<AlignedMem> sh(16u);
            std::vector<lynx_ro_t>  d_ro(10u);
            std::vector<lynx_rw_t>  p_rw(6u);
            for (uint32_t i = 0u; i < 16u; ++i) {
                sh[i].reset(sb);
                if (i < 10u) { rng.fill(sh[i].ptr, sb); d_ro[i] = {sh[i].ptr, sb}; }
                else          { p_rw[i - 10u] = {sh[i].ptr, sb}; }
            }
            lynx_need_t need = lynx::zero_init<lynx_need_t>();
            REQUIRE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 16u, &need) == LYNX_SUCCESS);
            AlignedMem ews(need.workspace_bytes);
            lynx_in_t ein = lynx::zero_init<lynx_in_t>();
            ein.space = LYNX_EXACT_SLOTS; ein.buffers = d_ro.data(); ein.count = 10u;
            lynx_out_t eout = lynx::zero_init<lynx_out_t>();
            eout.buffers = p_rw.data(); eout.count = 6u;
            lynx_exec_t ex = lynx::zero_init<lynx_exec_t>();
            ex.workers = 1u; ex.workspace = {ews.ptr, ews.size};
            REQUIRE(lynx_encode(plan, &ein, &eout, &ex) == LYNX_SUCCESS);

            /* 5A: All 16/16 1-loss targets with 0xDE guard bands & exact 4 KiB sector checks! */
            uint64_t sum_data_sectors = 0u;
            for (uint32_t f = 0u; f < 16u; ++f) {
                lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>(); rreq.objective = LYNX_MIN_BYTES; rreq.trust = LYNX_TRUST_INPUTS;
                rreq.method = LYNX_SINGLE;
                mask_set_bit(&rreq.unavailable, f);
                mask_set_bit(&rreq.wanted, f);

                lynx_build_t bnd = lynx::zero_init<lynx_build_t>();
                bnd.mode = LYNX_BOUND;
                REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);
                AlignedMem stm(bnd.storage_bytes), scm(bnd.scratch_bytes);
                bnd.mode = LYNX_BUILD; bnd.storage = {stm.ptr, stm.size}; bnd.scratch = {scm.ptr, scm.size};
                REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);

                lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
                REQUIRE(lynx_io_plan_info(bnd.plan, &ioi) == LYNX_SUCCESS);
                REQUIRE((ioi.physical_bytes % 4096u) == 0u);
                const uint64_t sec4k = ioi.physical_bytes / 4096u;

                if (prof == LYNX_PROFILE_SHARED16_R6) {
                    /* Exact 3.50 S logical across ALL 16 drives, <= 2 extents, 36 sec @ 32K, 56 sec @ 64K! */
                    REQUIRE(ioi.helper_count == 13u);
                    REQUIRE(ioi.logical_bytes * 2u == 7u * sb_u64);
                    REQUIRE(ioi.max_helper_extents <= 2u);
                    REQUIRE(sec4k == ((sb_u64 == 32768u) ? 36u : 56u));
                } else if (f < 10u) {
                    REQUIRE(ioi.max_helper_extents <= 2u);
                    sum_data_sectors += sec4k;
                }

                std::vector<AlignedMem> sbuf(ioi.source_count);
                std::vector<lynx_ro_t>  sro(ioi.source_count);
                for (std::size_t s = 0u; s < ioi.source_count; ++s) {
                    const lynx_source_t& sd = ioi.sources[s];
                    REQUIRE(sd.node != f);
                    const std::size_t len = static_cast<std::size_t>(sd.len);
                    sbuf[s].reset(len + 128u, 0xDEu);
                    if (sd.off < sb) {
                        const std::size_t rem = sb - static_cast<std::size_t>(sd.off);
                        const std::size_t cp  = (len < rem) ? len : rem;
                        std::memcpy(sbuf[s].ptr + 64u, sh[sd.node].ptr + sd.off, cp);
                    }
                    sro[s] = {sbuf[s].ptr + 64u, len};
                }
                AlignedMem out_f(sb, 0xDEu);
                lynx_rw_t orw = {out_f.ptr, sb};
                REQUIRE(lynx_requirements(plan, LYNX_OP_REPAIR, bnd.plan, nullptr, 1u, ioi.source_count, &need) == LYNX_SUCCESS);
                AlignedMem rws(need.workspace_bytes, 0xDEu);
                lynx_in_t rin = lynx::zero_init<lynx_in_t>();
                rin.space = LYNX_SOURCE_SLOTS; rin.buffers = sro.data(); rin.count = sro.size();
                rin.binding = &ioi.binding_hash;
                lynx_out_t rout = lynx::zero_init<lynx_out_t>();
                rout.buffers = &orw; rout.count = 1u;
                ex.workspace = {rws.ptr, rws.size};
                REQUIRE(lynx_repair_from_slices(plan, bnd.plan, &rin, &rout, &ex) == LYNX_SUCCESS);
                REQUIRE(std::memcmp(out_f.ptr, sh[f].ptr, sb) == 0);
                lynx_io_plan_destroy(bnd.plan);
            }
            if (prof == LYNX_PROFILE_FLAT64_R6) {
                REQUIRE(sum_data_sectors == ((sb_u64 == 32768u) ? 336u : 558u));
            }

            /* 5B: All 120/120 2-loss (LYNX_PAIR) pairs with 0xDE poison! */
            if (sb_u64 == 32768u) {
                uint64_t sum_pair_logical = 0u;
                for (uint32_t f1 = 0u; f1 < 16u; ++f1) {
                    for (uint32_t f2 = f1 + 1u; f2 < 16u; ++f2) {
                        lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>(); rreq.objective = LYNX_MIN_BYTES; rreq.trust = LYNX_TRUST_INPUTS;
                        rreq.method = LYNX_PAIR;
                        mask_set_bit(&rreq.unavailable, f1);
                        mask_set_bit(&rreq.unavailable, f2);
                        mask_set_bit(&rreq.wanted, f1);
                        mask_set_bit(&rreq.wanted, f2);

                        lynx_build_t bnd = lynx::zero_init<lynx_build_t>();
                        bnd.mode = LYNX_BOUND;
                        REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);
                        AlignedMem stm(bnd.storage_bytes), scm(bnd.scratch_bytes);
                        bnd.mode = LYNX_BUILD; bnd.storage = {stm.ptr, stm.size}; bnd.scratch = {scm.ptr, scm.size};
                        REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);

                        lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
                        REQUIRE(lynx_io_plan_info(bnd.plan, &ioi) == LYNX_SUCCESS);
                        sum_pair_logical += ioi.logical_bytes;

                        std::vector<AlignedMem> sbuf(ioi.source_count);
                        std::vector<lynx_ro_t>  sro(ioi.source_count);
                        for (std::size_t s = 0u; s < ioi.source_count; ++s) {
                            const lynx_source_t& sd = ioi.sources[s];
                            REQUIRE(sd.node != f1 && sd.node != f2);
                            const std::size_t len = static_cast<std::size_t>(sd.len);
                            sbuf[s].reset(len + 128u, 0xDEu);
                            if (sd.off < sb) {
                                const std::size_t rem = sb - static_cast<std::size_t>(sd.off);
                                const std::size_t cp  = (len < rem) ? len : rem;
                                std::memcpy(sbuf[s].ptr + 64u, sh[sd.node].ptr + sd.off, cp);
                            }
                            sro[s] = {sbuf[s].ptr + 64u, len};
                        }
                        AlignedMem o1(sb, 0xDEu), o2(sb, 0xDEu);
                        lynx_rw_t orw[2] = {{o1.ptr, sb}, {o2.ptr, sb}};
                        REQUIRE(lynx_requirements(plan, LYNX_OP_REPAIR, bnd.plan, nullptr, 1u, ioi.source_count, &need) == LYNX_SUCCESS);
                        AlignedMem rws(need.workspace_bytes, 0xDEu);
                        lynx_in_t rin = lynx::zero_init<lynx_in_t>();
                        rin.space = LYNX_SOURCE_SLOTS; rin.buffers = sro.data(); rin.count = sro.size();
                        rin.binding = &ioi.binding_hash;
                        lynx_out_t rout = lynx::zero_init<lynx_out_t>();
                        rout.buffers = orw; rout.count = 2u;
                        ex.workspace = {rws.ptr, rws.size};
                        REQUIRE(lynx_repair_from_slices(plan, bnd.plan, &rin, &rout, &ex) == LYNX_SUCCESS);
                        REQUIRE(std::memcmp(o1.ptr, sh[f1].ptr, sb) == 0);
                        REQUIRE(std::memcmp(o2.ptr, sh[f2].ptr, sb) == 0);
                        lynx_io_plan_destroy(bnd.plan);
                    }
                }
                if (prof == LYNX_PROFILE_SHARED16_R6) {
                    REQUIRE(sum_pair_logical == 760u * sb_u64);
                }
            }
            lynx_plan_destroy(plan);
        }
    }

    /* 5C: Straggler-bypass slow_mask check on SHARED16_R6 18+6: */
    {
        const lynx_config_t cfg = lynx::make_shared16_r6_config(18u, 32768u);
        lynx_info_t info = lynx::zero_init<lynx_info_t>();
        REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS);
        AlignedMem pm(static_cast<std::size_t>(info.plan_bytes));
        LynxPlan* plan = nullptr;
        REQUIRE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, pm.ptr, pm.size, &plan) == LYNX_SUCCESS);

        lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>(); rreq.objective = LYNX_MIN_BYTES; rreq.trust = LYNX_TRUST_INPUTS;
        rreq.method = LYNX_SINGLE;
        mask_set_bit(&rreq.unavailable, 0u);
        mask_set_bit(&rreq.wanted, 0u);
        mask_set_bit(&rreq.slow, 18u);
        mask_set_bit(&rreq.slow, 19u);

        lynx_build_t bnd = lynx::zero_init<lynx_build_t>();
        bnd.mode = LYNX_BOUND;
        REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);
        AlignedMem stm(bnd.storage_bytes), scm(bnd.scratch_bytes);
        bnd.mode = LYNX_BUILD; bnd.storage = {stm.ptr, stm.size}; bnd.scratch = {scm.ptr, scm.size};
        REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);

        lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
        REQUIRE(lynx_io_plan_info(bnd.plan, &ioi) == LYNX_SUCCESS);
        REQUIRE(!mask_has_bit(ioi.helpers, 18u));
        REQUIRE(!mask_has_bit(ioi.helpers, 19u));
        lynx_io_plan_destroy(bnd.plan);
        lynx_plan_destroy(plan);
    }
}

/* ========================================================================== */
/* 6. Bounded-Distance Silent Error Healing (2e + s <= 6) & A3 VTC Atomicity  */
/* ========================================================================== */

void test_bdd_and_vtc_atomicity() {
    XorShift64 rng(UINT64_C(0xBDD2E50656544301));

    for (LynxProfile prof : {static_cast<LynxProfile>(LYNX_PROFILE_SHARED16_R6),
                             static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6)}) {
        const uint64_t sb_u64 = 4096u;
        const std::size_t sb  = 4096u;
        const lynx_config_t cfg = (prof == LYNX_PROFILE_SHARED16_R6)
                                      ? lynx::make_shared16_r6_config(10u, sb_u64)
                                      : lynx::make_flat64_r6_config(10u, sb_u64);
        lynx_info_t info = lynx::zero_init<lynx_info_t>();
        REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS);
        AlignedMem pm(static_cast<std::size_t>(info.plan_bytes));
        LynxPlan* plan = nullptr;
        REQUIRE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, pm.ptr, pm.size, &plan) == LYNX_SUCCESS);

        std::vector<AlignedMem> ref(16u);
        std::vector<lynx_ro_t>  d_ro(10u);
        std::vector<lynx_rw_t>  p_rw(6u);
        for (uint32_t i = 0u; i < 16u; ++i) {
            ref[i].reset(sb);
            if (i < 10u) { rng.fill(ref[i].ptr, sb); d_ro[i] = {ref[i].ptr, sb}; }
            else          { p_rw[i - 10u] = {ref[i].ptr, sb}; }
        }
        lynx_need_t need = lynx::zero_init<lynx_need_t>();
        REQUIRE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 16u, &need) == LYNX_SUCCESS);
        AlignedMem ews(need.workspace_bytes);
        lynx_in_t ein = lynx::zero_init<lynx_in_t>();
        ein.space = LYNX_EXACT_SLOTS; ein.buffers = d_ro.data(); ein.count = 10u;
        lynx_out_t eout = lynx::zero_init<lynx_out_t>();
        eout.buffers = p_rw.data(); eout.count = 6u;
        lynx_exec_t ex = lynx::zero_init<lynx_exec_t>();
        ex.workers = 1u; ex.workspace = {ews.ptr, ews.size};
        REQUIRE(lynx_encode(plan, &ein, &eout, &ex) == LYNX_SUCCESS);

        REQUIRE(lynx_requirements(plan, LYNX_OP_DIGEST, nullptr, nullptr, 1u, 10u, &need) == LYNX_SUCCESS);
        AlignedMem dig_ws(need.workspace_bytes);
        ex.workspace = {dig_ws.ptr, dig_ws.size};
        lynx_hash_t golden_digest{};
        REQUIRE(lynx_digest(plan, &ein, 42u, 7u, nullptr, &golden_digest, &ex) == LYNX_SUCCESS);

        lynx_ec_t ec = lynx::zero_init<lynx_ec_t>();
        ec.mode = LYNX_EC_BOUNDED_DISTANCE;
        REQUIRE(lynx_requirements(plan, LYNX_OP_CORRECT, nullptr, &ec, 1u, 16u, &need) == LYNX_SUCCESS);
        AlignedMem cws(need.workspace_bytes);

        auto clone_stripe = [&](std::vector<AlignedMem>& work, std::vector<lynx_rw_t>& rw) {
            work.resize(16u);
            rw.resize(16u);
            for (uint32_t i = 0u; i < 16u; ++i) {
                work[i].reset(sb);
                std::memcpy(work[i].ptr, ref[i].ptr, sb);
                rw[i] = {work[i].ptr, sb};
            }
        };

        /* Case A: e = 3 unknown silent corruptions at disjoint offsets, s = 0 */
        {
            std::vector<AlignedMem> work;
            std::vector<lynx_rw_t>  rw;
            clone_stripe(work, rw);
            work[1].ptr[17]        ^= 0x01u;
            work[6].ptr[sb - 33u]  ^= 0x80u;
            work[13].ptr[sb / 2u]  ^= 0x55u;

            lynx_integrity_t auth = lynx::zero_init<lynx_integrity_t>();
            auth.scheme = LYNX_STRIPE_SHA256;
            auth.stripe_id = 42u;
            auth.generation = 7u;
            auth.expected_digest = golden_digest;

            lynx_out_t nodes = lynx::zero_init<lynx_out_t>();
            nodes.buffers = rw.data(); nodes.count = 16u;
            lynx_error_report_t rep = lynx::zero_init<lynx_error_report_t>();
            ex.workspace = {cws.ptr, cws.size};
            ex.auth = &auth;
            REQUIRE(lynx_correct(plan, &ec, &nodes, &rep, &ex) == LYNX_SUCCESS);
            REQUIRE(rep.errors == 3u && rep.erasures == 0u && rep.authenticated == 1u);
            REQUIRE(mask_has_bit(rep.error_nodes, 1u) &&
                    mask_has_bit(rep.error_nodes, 6u) &&
                    mask_has_bit(rep.error_nodes, 13u));
            for (uint32_t i = 0u; i < 16u; ++i) {
                REQUIRE(std::memcmp(work[i].ptr, ref[i].ptr, sb) == 0);
            }
        }

        /* Case B: e = 2 silent corruptions + s = 2 known erasures (2*2 + 2 == 6) */
        {
            std::vector<AlignedMem> work;
            std::vector<lynx_rw_t>  rw;
            clone_stripe(work, rw);
            std::memset(work[0].ptr, 0xEE, sb);
            std::memset(work[11].ptr, 0xEE, sb);
            work[4].ptr[513]   ^= 0x40u;
            work[15].ptr[3900] ^= 0x02u;

            lynx_ec_t ec2 = lynx::zero_init<lynx_ec_t>();
            ec2.mode = LYNX_EC_BOUNDED_DISTANCE;
            mask_set_bit(&ec2.erased, 0u);
            mask_set_bit(&ec2.erased, 11u);

            lynx_out_t nodes = lynx::zero_init<lynx_out_t>();
            nodes.buffers = rw.data(); nodes.count = 16u;
            lynx_error_report_t rep = lynx::zero_init<lynx_error_report_t>();
            ex.workspace = {cws.ptr, cws.size};
            ex.auth = nullptr;
            REQUIRE(lynx_correct(plan, &ec2, &nodes, &rep, &ex) == LYNX_SUCCESS);
            REQUIRE(rep.errors == 2u && rep.erasures == 2u);
            for (uint32_t i = 0u; i < 16u; ++i) {
                REQUIRE(std::memcmp(work[i].ptr, ref[i].ptr, sb) == 0);
            }
        }

        /* Case C: Tampered A3 VTC SHA-256 MUST return LYNX_INTEGRITY_FAILURE with ZERO caller bytes mutated */
        {
            std::vector<AlignedMem> work, snap;
            std::vector<lynx_rw_t>  rw;
            clone_stripe(work, rw);
            work[2].ptr[100] ^= 0x33u;
            snap.resize(16u);
            for (uint32_t i = 0u; i < 16u; ++i) {
                snap[i].reset(sb);
                std::memcpy(snap[i].ptr, work[i].ptr, sb);
            }

            lynx_integrity_t bad_auth = lynx::zero_init<lynx_integrity_t>();
            bad_auth.scheme = LYNX_STRIPE_SHA256;
            bad_auth.stripe_id = 42u;
            bad_auth.generation = 7u;
            bad_auth.expected_digest = golden_digest;
            bad_auth.expected_digest.bytes[0] ^= 0x01u;

            lynx_out_t nodes = lynx::zero_init<lynx_out_t>();
            nodes.buffers = rw.data(); nodes.count = 16u;
            lynx_error_report_t rep = lynx::zero_init<lynx_error_report_t>();
            ex.workspace = {cws.ptr, cws.size};
            ex.auth = &bad_auth;
            REQUIRE(lynx_correct(plan, &ec, &nodes, &rep, &ex) == LYNX_INTEGRITY_FAILURE);
            for (uint32_t i = 0u; i < 16u; ++i) {
                REQUIRE(std::memcmp(work[i].ptr, snap[i].ptr, sb) == 0);
            }
        }

        /* Case D: e = 4 uncorrectable silent corruptions MUST return LYNX_UNCORRECTABLE with ZERO mutation */
        {
            std::vector<AlignedMem> work, snap;
            std::vector<lynx_rw_t>  rw;
            clone_stripe(work, rw);
            work[0].ptr[10] ^= 0x11u;
            work[3].ptr[20] ^= 0x22u;
            work[7].ptr[30] ^= 0x44u;
            work[12].ptr[40] ^= 0x88u;
            snap.resize(16u);
            for (uint32_t i = 0u; i < 16u; ++i) {
                snap[i].reset(sb);
                std::memcpy(snap[i].ptr, work[i].ptr, sb);
            }
            lynx_out_t nodes = lynx::zero_init<lynx_out_t>();
            nodes.buffers = rw.data(); nodes.count = 16u;
            lynx_error_report_t rep = lynx::zero_init<lynx_error_report_t>();
            ex.workspace = {cws.ptr, cws.size};
            ex.auth = nullptr;
            REQUIRE(lynx_correct(plan, &ec, &nodes, &rep, &ex) == LYNX_UNCORRECTABLE);
            for (uint32_t i = 0u; i < 16u; ++i) {
                REQUIRE(std::memcmp(work[i].ptr, snap[i].ptr, sb) == 0);
            }
        }

        lynx_plan_destroy(plan);
    }
}

/* ========================================================================== */
/* 7. Mandatory Negative Singular Algebraic Controls & --wrap=malloc Audit    */
/* ========================================================================== */

void test_negative_singular_controls_and_zero_alloc() {
    /*
     * Negative Control A:
     *   1-byte Shared16-r6 with c = 0x07 at erasure support E = {0, 2, 4, 7, 11, 13}
     *   is SINGULAR (rank 95 < 96)!
     */
    {
        const uint8_t c = 0x07u;
        const uint32_t E[6] = {0u, 2u, 4u, 7u, 11u, 13u};
        std::vector<std::vector<uint8_t>> H(96u, std::vector<uint8_t>(96u, 0u));
        for (uint32_t ci = 0u; ci < 6u; ++ci) {
            const uint32_t nd = E[ci];
            const uint32_t g  = nd / 4u;
            const uint32_t j  = nd & 3u;
            const uint32_t st = ((g & 1u) != 0u) ? 4u : 1u;
            for (uint32_t z = 0u; z < 16u; ++z) {
                const uint32_t t = (z / st) & 3u;
                if (j == t) {
                    for (uint32_t r = 0u; r < 6u; ++r) {
                        H[z * 6u + r][ci * 16u + z] ^= gf256_pow_oracle(static_cast<uint8_t>(nd), r);
                    }
                } else {
                    const uint32_t peer = 4u * g + t;
                    const uint32_t zp   = static_cast<uint32_t>(
                        static_cast<int32_t>(z) +
                        (static_cast<int32_t>(j) - static_cast<int32_t>(t)) * static_cast<int32_t>(st));
                    for (uint32_t r = 0u; r < 6u; ++r) {
                        H[z * 6u + r][ci * 16u + z]  ^= gf256_mul_oracle(gf256_pow_oracle(static_cast<uint8_t>(nd), r), static_cast<uint8_t>(1u ^ c));
                        H[zp * 6u + r][ci * 16u + z] ^= gf256_mul_oracle(gf256_pow_oracle(static_cast<uint8_t>(peer), r), c);
                    }
                }
            }
        }
        const uint32_t rk_bad = gf256_rank_oracle(H, 96u, 96u);
        REQUIRE(rk_bad == 95u);
    }

    /*
     * Negative Control B:
     *   Flat6 16+6 with naive Cauchy outer matrix G[p][j] = inv((16 + p) ^ j) + E_2 (a0 = 0x20)
     *   at erasure support E = {0, 5, 9, 13, 18, 19} is SINGULAR (rank < 72)!
     */
    {
        const uint32_t K = 16u;
        const uint8_t a0 = 0x20u;
        const uint32_t E[6] = {0u, 5u, 9u, 13u, 18u, 19u};
        uint8_t V_cau[6][22]{};
        for (uint32_t p = 0u; p < 6u; ++p) {
            for (uint32_t j = 0u; j < K; ++j) {
                V_cau[p][j] = gf256_inv_oracle(static_cast<uint8_t>((K + p) ^ j));
            }
            V_cau[p][K + p] = 1u;
        }
        std::vector<std::vector<uint8_t>> H(72u, std::vector<uint8_t>(72u, 0u));
        for (uint32_t ci = 0u; ci < 6u; ++ci) {
            const uint32_t nd = E[ci];
            for (uint32_t t = 0u; t < 6u; ++t) {
                for (uint32_t r = 0u; r < 6u; ++r) {
                    const uint8_t v = V_cau[r][nd];
                    const uint32_t eq = (t * 6u + r) * 2u;
                    H[eq + 0u][ci * 12u + 2u * t + 0u] ^= v;
                    H[eq + 1u][ci * 12u + 2u * t + 1u] ^= v;
                }
            }
            if (nd < K) {
                const uint32_t g = nd % 6u;
                for (uint32_t p = 0u; p < 6u; ++p) {
                    const uint32_t eq = (g * 6u + p) * 2u;
                    H[eq + 0u][ci * 12u + 2u * p + 1u] ^= a0;
                    H[eq + 1u][ci * 12u + 2u * p + 0u] ^= 1u;
                    H[eq + 1u][ci * 12u + 2u * p + 1u] ^= 1u;
                }
            }
        }
        const uint32_t rk_bad = gf256_rank_oracle(H, 72u, 72u);
        REQUIRE(rk_bad < 72u);
    }

    /*
     * 23-Symbol -Wl,--wrap=malloc/... Zero-Hot-Alloc Audit across BOTH Profiles:
     */
#if defined(LYNX_BENCH_WRAP_ALLOC) && LYNX_BENCH_WRAP_ALLOC && defined(__linux__)
    const lynx_bench::AllocPositiveControl pos = lynx_bench::run_alloc_positive_control();
    REQUIRE(pos.hooks_compiled && pos.total_count == 3ULL);
#endif

    for (LynxProfile prof : {static_cast<LynxProfile>(LYNX_PROFILE_SHARED16_R6),
                             static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6)}) {
        const lynx_config_t cfg = (prof == LYNX_PROFILE_SHARED16_R6)
                                      ? lynx::make_shared16_r6_config(16u, 32768u)
                                      : lynx::make_flat64_r6_config(16u, 32768u);
        const std::size_t sb = 32768u;
        lynx_info_t info = lynx::zero_init<lynx_info_t>();
        REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS);
        AlignedMem pm(static_cast<std::size_t>(info.plan_bytes));

        std::vector<AlignedMem> sh(22u);
        std::vector<lynx_ro_t>  d_ro(16u), all_ro(22u);
        std::vector<lynx_rw_t>  p_rw(6u);
        for (uint32_t i = 0u; i < 22u; ++i) {
            sh[i].reset(sb, static_cast<uint8_t>(i + 1u));
            all_ro[i] = {sh[i].ptr, sb};
            if (i < 16u) d_ro[i] = {sh[i].ptr, sb};
            else         p_rw[i - 16u] = {sh[i].ptr, sb};
        }

        AlignedMem ws(8u * 1024u * 1024u);
        AlignedMem st_io(1024u * 1024u);
        AlignedMem sc_io(4u * 1024u * 1024u);
        AlignedMem out6_mem[6];
        lynx_rw_t  out6_rw[6];
        for (uint32_t i = 0u; i < 6u; ++i) {
            out6_mem[i].reset(sb);
            out6_rw[i] = {out6_mem[i].ptr, sb};
        }
        lynx_ro_t src_ro[352]{};

        lynx_bench::alloc_audit_begin();
        LynxPlan* plan = nullptr;
        REQUIRE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, pm.ptr, pm.size, &plan) == LYNX_SUCCESS);

        lynx_in_t ein = lynx::zero_init<lynx_in_t>();
        ein.space = LYNX_EXACT_SLOTS; ein.buffers = d_ro.data(); ein.count = 16u;
        lynx_out_t eout = lynx::zero_init<lynx_out_t>();
        eout.buffers = p_rw.data(); eout.count = 6u;
        lynx_exec_t ex = lynx::zero_init<lynx_exec_t>();
        ex.workers = 1u; ex.workspace = {ws.ptr, ws.size};
        REQUIRE(lynx_encode(plan, &ein, &eout, &ex) == LYNX_SUCCESS);

        lynx_in_t vin = lynx::zero_init<lynx_in_t>();
        vin.space = LYNX_EXACT_SLOTS; vin.buffers = all_ro.data(); vin.count = 22u;
        REQUIRE(lynx_verify(plan, &vin, &ex) == LYNX_SUCCESS);

        const uint32_t E6[6] = {0u, 5u, 9u, 13u, 18u, 19u};
        lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>(); rreq.objective = LYNX_MIN_BYTES; rreq.trust = LYNX_TRUST_INPUTS;
        rreq.method = LYNX_FULL;
        for (uint32_t e : E6) {
            mask_set_bit(&rreq.unavailable, e);
            mask_set_bit(&rreq.wanted, e);
        }
        lynx_build_t bnd = lynx::zero_init<lynx_build_t>();
        bnd.mode = LYNX_BOUND;
        REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);
        REQUIRE(bnd.storage_bytes <= st_io.size && bnd.scratch_bytes <= sc_io.size);
        bnd.mode = LYNX_BUILD;
        bnd.storage = {st_io.ptr, bnd.storage_bytes};
        bnd.scratch = {sc_io.ptr, bnd.scratch_bytes};
        REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);

        lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
        REQUIRE(lynx_io_plan_info(bnd.plan, &ioi) == LYNX_SUCCESS);
        for (std::size_t s = 0u; s < ioi.source_count; ++s) {
            src_ro[s] = {sh[ioi.sources[s].node].ptr + ioi.sources[s].off,
                         static_cast<std::size_t>(ioi.sources[s].len)};
        }
        lynx_in_t rin = lynx::zero_init<lynx_in_t>();
        rin.space = LYNX_SOURCE_SLOTS; rin.buffers = src_ro; rin.count = ioi.source_count;
        rin.binding = &ioi.binding_hash;
        lynx_out_t rout = lynx::zero_init<lynx_out_t>();
        rout.buffers = out6_rw; rout.count = 6u;
        REQUIRE(lynx_repair_from_slices(plan, bnd.plan, &rin, &rout, &ex) == LYNX_SUCCESS);

        lynx_io_plan_destroy(bnd.plan);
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
        for (uint32_t i = 0u; i < 6u; ++i) {
            REQUIRE(std::memcmp(out6_mem[i].ptr, sh[E6[i]].ptr, sb) == 0);
        }
    }
}

/* ========================================================================== */
/* 8. Dual #613 Audit Regression Locks (P0-1, P0-3, P0-5, P1-2, P1-CARBON-01) */
/* ========================================================================== */

void test_dual_613_audit_regression_locks() {
    const LynxCpuIsa isas[6] = {
        LYNX_ISA_SCALAR,
        LYNX_ISA_SSSE3,
        LYNX_ISA_AVX2,
        LYNX_ISA_AVX2_GFNI,
        LYNX_ISA_AVX512,
        LYNX_ISA_AVX512_GFNI
    };
    XorShift64 rng(UINT64_C(0x613A0D17F1A60105));

    /* 8A [P0-1]: Exhaustive 120/120 10+6 2-loss across ALL supported ISAs on SHARED16_R6 + multi-k 2-loss! */
    {
        constexpr std::size_t sb = 2048u;
        const lynx_config_t cfg10 = lynx::make_shared16_r6_config(10u, sb);
        std::vector<AlignedMem> ref(16u);
        for (uint32_t i = 0u; i < 16u; ++i) {
            ref[i].reset(sb);
            if (i < 10u) rng.fill(ref[i].ptr, sb);
        }
        bool have_ref = false;

        for (LynxCpuIsa isa : isas) {
            lynx_info_t info = lynx::zero_init<lynx_info_t>();
            const LynxResult drc = lynx_describe(&cfg10, nullptr, isa, &info);
            if (drc == LYNX_PLATFORM_UNSUPPORTED) continue;
            REQUIRE(drc == LYNX_SUCCESS);

            AlignedMem pm(static_cast<std::size_t>(info.plan_bytes));
            LynxPlan* plan = nullptr;
            REQUIRE(lynx_plan_create(&cfg10, nullptr, isa, pm.ptr, pm.size, &plan) == LYNX_SUCCESS);

            lynx_need_t en = lynx::zero_init<lynx_need_t>();
            REQUIRE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 16u, &en) == LYNX_SUCCESS);
            AlignedMem ews(en.workspace_bytes);

            lynx_ro_t dro[10]{};
            AlignedMem pcur[6];
            lynx_rw_t prw[6]{};
            for (uint32_t j = 0u; j < 10u; ++j) dro[j] = {ref[j].ptr, sb};
            for (uint32_t r = 0u; r < 6u; ++r) {
                pcur[r].reset(sb, 0x77u);
                prw[r] = {pcur[r].ptr, sb};
            }
            lynx_in_t ein = lynx::zero_init<lynx_in_t>();
            ein.space = LYNX_EXACT_SLOTS; ein.buffers = dro; ein.count = 10u;
            lynx_out_t eout = lynx::zero_init<lynx_out_t>();
            eout.buffers = prw; eout.count = 6u;
            lynx_exec_t ex = lynx::zero_init<lynx_exec_t>();
            ex.workers = 1u; ex.workspace = {ews.ptr, ews.size};
            REQUIRE(lynx_encode(plan, &ein, &eout, &ex) == LYNX_SUCCESS);
            if (!have_ref) {
                for (uint32_t r = 0u; r < 6u; ++r) std::memcpy(ref[10u + r].ptr, pcur[r].ptr, sb);
                have_ref = true;
            } else {
                for (uint32_t r = 0u; r < 6u; ++r) REQUIRE(std::memcmp(ref[10u + r].ptr, pcur[r].ptr, sb) == 0);
            }

            lynx_need_t wc = lynx::zero_init<lynx_need_t>();
            REQUIRE(lynx_requirements(plan, LYNX_OP_REPAIR, nullptr, nullptr, 1u, 16u, &wc) == LYNX_SUCCESS);
            AlignedMem rws(wc.workspace_bytes, 0xDEu);
            AlignedMem o1(sb), o2(sb);

            uint64_t sum_pair_logical = 0u;
            for (uint32_t f1 = 0u; f1 < 16u; ++f1) {
                for (uint32_t f2 = f1 + 1u; f2 < 16u; ++f2) {
                    lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
                    rreq.method = LYNX_PAIR;
                    rreq.objective = LYNX_MIN_BYTES;
                    rreq.trust = LYNX_TRUST_INPUTS;
                    mask_set_bit(&rreq.unavailable, f1);
                    mask_set_bit(&rreq.unavailable, f2);
                    mask_set_bit(&rreq.wanted, f1);
                    mask_set_bit(&rreq.wanted, f2);

                    lynx_build_t bnd = lynx::zero_init<lynx_build_t>();
                    bnd.mode = LYNX_BOUND;
                    REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);
                    AlignedMem stm(bnd.storage_bytes), scm(bnd.scratch_bytes);
                    bnd.mode = LYNX_BUILD;
                    bnd.storage = {stm.ptr, stm.size};
                    bnd.scratch = {scm.ptr, scm.size};
                    REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);

                    lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
                    REQUIRE(lynx_io_plan_info(bnd.plan, &ioi) == LYNX_SUCCESS);
                    sum_pair_logical += ioi.logical_bytes;

                    std::vector<lynx_ro_t> sro(ioi.source_count);
                    for (std::size_t s = 0u; s < ioi.source_count; ++s) {
                        const lynx_source_t& sd = ioi.sources[s];
                        sro[s] = {ref[sd.node].ptr + sd.off, static_cast<std::size_t>(sd.len)};
                    }
                    std::memset(o1.ptr, 0xCC, sb);
                    std::memset(o2.ptr, 0xCC, sb);
                    lynx_rw_t orw[2] = {{o1.ptr, sb}, {o2.ptr, sb}};
                    lynx_in_t rin = lynx::zero_init<lynx_in_t>();
                    rin.space = LYNX_SOURCE_SLOTS; rin.buffers = sro.data(); rin.count = sro.size();
                    rin.binding = &ioi.binding_hash;
                    lynx_out_t rout = lynx::zero_init<lynx_out_t>();
                    rout.buffers = orw; rout.count = 2u;
                    ex.workspace = {rws.ptr, rws.size};
                    REQUIRE(lynx_repair_from_slices(plan, bnd.plan, &rin, &rout, &ex) == LYNX_SUCCESS);
                    REQUIRE(std::memcmp(o1.ptr, ref[f1].ptr, sb) == 0);
                    REQUIRE(std::memcmp(o2.ptr, ref[f2].ptr, sb) == 0);
                    lynx_io_plan_destroy(bnd.plan);
                }
            }
            /* Strictly ISA-independent 112/120 LYNX_PAIR + 8/120 LYNX_FULL = 760 * S across every ISA! */
            REQUIRE(sum_pair_logical == 760u * static_cast<uint64_t>(sb));
            lynx_plan_destroy(plan);
        }

        /* Multi-k 2-loss reproducer pairs across all supported ISAs for k in {6, 13, 17, 18} */
        const uint32_t crit_ks[4] = {6u, 13u, 17u, 18u};
        const uint32_t crit_pairs[5][2] = {{0u, 2u}, {0u, 3u}, {1u, 3u}, {3u, 4u}, {4u, 10u}};
        for (uint32_t k : crit_ks) {
            const uint32_t n = k + 6u;
            const lynx_config_t cfgk = lynx::make_shared16_r6_config(k, sb);
            std::vector<AlignedMem> sh(n);
            for (uint32_t i = 0u; i < n; ++i) {
                sh[i].reset(sb);
                if (i < k) rng.fill(sh[i].ptr, sb);
            }
            bool enc_done = false;
            for (LynxCpuIsa isa : isas) {
                lynx_info_t info = lynx::zero_init<lynx_info_t>();
                if (lynx_describe(&cfgk, nullptr, isa, &info) == LYNX_PLATFORM_UNSUPPORTED) continue;
                AlignedMem pm(static_cast<std::size_t>(info.plan_bytes));
                LynxPlan* plan = nullptr;
                REQUIRE(lynx_plan_create(&cfgk, nullptr, isa, pm.ptr, pm.size, &plan) == LYNX_SUCCESS);

                if (!enc_done) {
                    lynx_need_t en = lynx::zero_init<lynx_need_t>();
                    REQUIRE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, n, &en) == LYNX_SUCCESS);
                    AlignedMem ews(en.workspace_bytes);
                    std::vector<lynx_ro_t> dro(k);
                    lynx_rw_t prw[6]{};
                    for (uint32_t j = 0u; j < k; ++j) dro[j] = {sh[j].ptr, sb};
                    for (uint32_t r = 0u; r < 6u; ++r) prw[r] = {sh[k + r].ptr, sb};
                    lynx_in_t ein = lynx::zero_init<lynx_in_t>();
                    ein.space = LYNX_EXACT_SLOTS; ein.buffers = dro.data(); ein.count = k;
                    lynx_out_t eout = lynx::zero_init<lynx_out_t>();
                    eout.buffers = prw; eout.count = 6u;
                    lynx_exec_t ex = lynx::zero_init<lynx_exec_t>();
                    ex.workers = 1u; ex.workspace = {ews.ptr, ews.size};
                    REQUIRE(lynx_encode(plan, &ein, &eout, &ex) == LYNX_SUCCESS);
                    enc_done = true;
                }

                lynx_need_t wc = lynx::zero_init<lynx_need_t>();
                REQUIRE(lynx_requirements(plan, LYNX_OP_REPAIR, nullptr, nullptr, 1u, n, &wc) == LYNX_SUCCESS);
                AlignedMem rws(wc.workspace_bytes);
                AlignedMem o1(sb), o2(sb);

                for (const auto& pr : crit_pairs) {
                    if (pr[1] >= n) continue;
                    lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
                    rreq.method = LYNX_PAIR; rreq.objective = LYNX_MIN_BYTES; rreq.trust = LYNX_TRUST_INPUTS;
                    mask_set_bit(&rreq.unavailable, pr[0]); mask_set_bit(&rreq.wanted, pr[0]);
                    mask_set_bit(&rreq.unavailable, pr[1]); mask_set_bit(&rreq.wanted, pr[1]);

                    lynx_build_t bnd = lynx::zero_init<lynx_build_t>();
                    bnd.mode = LYNX_BOUND;
                    REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);
                    AlignedMem stm(bnd.storage_bytes), scm(bnd.scratch_bytes);
                    bnd.mode = LYNX_BUILD; bnd.storage = {stm.ptr, stm.size}; bnd.scratch = {scm.ptr, scm.size};
                    REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);

                    lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
                    REQUIRE(lynx_io_plan_info(bnd.plan, &ioi) == LYNX_SUCCESS);
                    std::vector<lynx_ro_t> sro(ioi.source_count);
                    for (std::size_t s = 0u; s < ioi.source_count; ++s) {
                        sro[s] = {sh[ioi.sources[s].node].ptr + ioi.sources[s].off,
                                  static_cast<std::size_t>(ioi.sources[s].len)};
                    }
                    lynx_rw_t orw[2] = {{o1.ptr, sb}, {o2.ptr, sb}};
                    lynx_in_t rin = lynx::zero_init<lynx_in_t>();
                    rin.space = LYNX_SOURCE_SLOTS; rin.buffers = sro.data(); rin.count = sro.size();
                    rin.binding = &ioi.binding_hash;
                    lynx_out_t rout = lynx::zero_init<lynx_out_t>();
                    rout.buffers = orw; rout.count = 2u;
                    lynx_exec_t ex = lynx::zero_init<lynx_exec_t>();
                    ex.workers = 1u; ex.workspace = {rws.ptr, rws.size};
                    REQUIRE(lynx_repair_from_slices(plan, bnd.plan, &rin, &rout, &ex) == LYNX_SUCCESS);
                    REQUIRE(std::memcmp(o1.ptr, sh[pr[0]].ptr, sb) == 0);
                    REQUIRE(std::memcmp(o2.ptr, sh[pr[1]].ptr, sb) == 0);
                    lynx_io_plan_destroy(bnd.plan);
                }
                lynx_plan_destroy(plan);
            }
        }
    }

    /* 8B [P0-3]: Worst-case schedule == nullptr lynx_requirements across workers in {1, 8, 63} & S */
    {
        const uint32_t worker_list[3] = {1u, 8u, 63u};
        const uint64_t sizes[5] = {2048u, 4096u, 4608u, 32768u, 65536u};
        for (LynxProfile prof : {static_cast<LynxProfile>(LYNX_PROFILE_SHARED16_R6),
                                 static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6)}) {
            for (uint64_t sb_u64 : sizes) {
                if (prof == LYNX_PROFILE_SHARED16_R6 && (sb_u64 % 2048u) != 0u) continue;
                if (prof == LYNX_PROFILE_FLAT64_R6   && (sb_u64 < 4096u || (sb_u64 % 512u) != 0u)) continue;

                const std::size_t sb = static_cast<std::size_t>(sb_u64);
                const lynx_config_t cfg = (prof == LYNX_PROFILE_SHARED16_R6)
                                              ? lynx::make_shared16_r6_config(10u, sb_u64)
                                              : lynx::make_flat64_r6_config(10u, sb_u64);
                lynx_info_t info = lynx::zero_init<lynx_info_t>();
                REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS);
                AlignedMem pm(static_cast<std::size_t>(info.plan_bytes));
                LynxPlan* plan = nullptr;
                REQUIRE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, pm.ptr, pm.size, &plan) == LYNX_SUCCESS);

                std::vector<AlignedMem> sh(16u);
                lynx_ro_t dro[10]{};
                lynx_rw_t prw[6]{};
                for (uint32_t i = 0u; i < 16u; ++i) {
                    sh[i].reset(sb);
                    if (i < 10u) { rng.fill(sh[i].ptr, sb); dro[i] = {sh[i].ptr, sb}; }
                    else         { prw[i - 10u] = {sh[i].ptr, sb}; }
                }
                lynx_need_t en = lynx::zero_init<lynx_need_t>();
                REQUIRE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 16u, &en) == LYNX_SUCCESS);
                AlignedMem ews(en.workspace_bytes);
                lynx_in_t ein = lynx::zero_init<lynx_in_t>();
                ein.space = LYNX_EXACT_SLOTS; ein.buffers = dro; ein.count = 10u;
                lynx_out_t eout = lynx::zero_init<lynx_out_t>();
                eout.buffers = prw; eout.count = 6u;
                lynx_exec_t eex = lynx::zero_init<lynx_exec_t>();
                eex.workers = 1u; eex.workspace = {ews.ptr, ews.size};
                REQUIRE(lynx_encode(plan, &ein, &eout, &eex) == LYNX_SUCCESS);

                const uint32_t c0[1] = {0u};
                const uint32_t c1[2] = {0u, 1u};
                const uint32_t c2[2] = {0u, 8u};
                const uint32_t c3[6] = {3u, 6u, 7u, 10u, 12u, 13u};
                const uint32_t* cases[4] = {c0, c1, c2, c3};
                const uint32_t  cnts[4]  = {1u, 2u, 2u, 6u};
                const LynxRepairMode methods[4] = {LYNX_SINGLE, LYNX_PAIR, LYNX_PAIR, LYNX_FULL};

                for (uint32_t w : worker_list) {
                    lynx_need_t wc = lynx::zero_init<lynx_need_t>();
                    REQUIRE(lynx_requirements(plan, LYNX_OP_REPAIR, nullptr, nullptr, w, 16u, &wc) == LYNX_SUCCESS);
                    AlignedMem wc_ws(wc.workspace_bytes);

                    for (uint32_t ci = 0u; ci < 4u; ++ci) {
                        lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
                        rreq.method = methods[ci]; rreq.objective = LYNX_MIN_BYTES; rreq.trust = LYNX_TRUST_INPUTS;
                        for (uint32_t j = 0u; j < cnts[ci]; ++j) {
                            mask_set_bit(&rreq.unavailable, cases[ci][j]);
                            mask_set_bit(&rreq.wanted, cases[ci][j]);
                        }
                        lynx_build_t bnd = lynx::zero_init<lynx_build_t>();
                        bnd.mode = LYNX_BOUND;
                        REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);
                        AlignedMem stm(bnd.storage_bytes), scm(bnd.scratch_bytes);
                        bnd.mode = LYNX_BUILD; bnd.storage = {stm.ptr, stm.size}; bnd.scratch = {scm.ptr, scm.size};
                        REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);

                        lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
                        REQUIRE(lynx_io_plan_info(bnd.plan, &ioi) == LYNX_SUCCESS);
                        lynx_need_t sn = lynx::zero_init<lynx_need_t>();
                        REQUIRE(lynx_requirements(plan, LYNX_OP_REPAIR, bnd.plan, nullptr, w, ioi.source_count, &sn) == LYNX_SUCCESS);
                        REQUIRE(wc.workspace_bytes >= sn.workspace_bytes);

                        std::vector<lynx_ro_t> sro(ioi.source_count);
                        for (std::size_t s = 0u; s < ioi.source_count; ++s) {
                            sro[s] = {sh[ioi.sources[s].node].ptr + ioi.sources[s].off,
                                      static_cast<std::size_t>(ioi.sources[s].len)};
                        }
                        std::vector<AlignedMem> ob(cnts[ci]);
                        lynx_rw_t orw[6]{};
                        for (uint32_t j = 0u; j < cnts[ci]; ++j) {
                            ob[j].reset(sb, 0x99u);
                            orw[j] = {ob[j].ptr, sb};
                        }
                        lynx_in_t rin = lynx::zero_init<lynx_in_t>();
                        rin.space = LYNX_SOURCE_SLOTS; rin.buffers = sro.data(); rin.count = sro.size();
                        rin.binding = &ioi.binding_hash;
                        lynx_out_t rout = lynx::zero_init<lynx_out_t>();
                        rout.buffers = orw; rout.count = cnts[ci];
                        lynx_exec_t rex = lynx::zero_init<lynx_exec_t>();
                        rex.workers = w;
                        rex.parallel_for = (w > 1u) ? &reverse_parallel_for : nullptr;
                        rex.workspace = {wc_ws.ptr, wc_ws.size};
                        REQUIRE(lynx_repair_from_slices(plan, bnd.plan, &rin, &rout, &rex) == LYNX_SUCCESS);
                        for (uint32_t j = 0u; j < cnts[ci]; ++j) {
                            REQUIRE(std::memcmp(ob[j].ptr, sh[cases[ci][j]].ptr, sb) == 0);
                        }
                        lynx_io_plan_destroy(bnd.plan);
                    }
                }
                lynx_plan_destroy(plan);
            }
        }
    }

    /* 8C [P0-5 & P1-2]: Non-4 KiB legal shard_bytes, exact gcd(L6, L4) subpacket_bytes,
     *                   limits == nullptr in-bounds check, LYNX_EXACT_SLOTS, and lynx_rebind_io! */
    {
        const uint64_t flat_non4k[] = {4096u, 4608u, 5120u, 6144u, 33280u, 65024u, 66048u};
        for (uint64_t sb_u64 : flat_non4k) {
            const lynx_config_t cfg = lynx::make_flat64_r6_config(10u, sb_u64);
            lynx_info_t info = lynx::zero_init<lynx_info_t>();
            REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS);
            uint64_t l6 = 0u, l4 = 0u;
            lynx_clay_r6::clay_r6_split_flat64_sizes(sb_u64, &l6, &l4);
            REQUIRE(l6 >= 256u && l4 >= 256u && (6u * l6 + 4u * l4) == sb_u64);
            REQUIRE(info.subpacket_bytes == std::gcd(l6, l4));
            REQUIRE((info.subpacket_bytes % 256u) == 0u);
        }

        struct Non4kCase { LynxProfile prof; uint64_t sb_u64; };
        const Non4kCase n4k_cases[] = {
            {static_cast<LynxProfile>(LYNX_PROFILE_SHARED16_R6), 2048u},
            {static_cast<LynxProfile>(LYNX_PROFILE_SHARED16_R6), 6144u},
            {static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6),   4608u},
            {static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6),   5120u},
            {static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6),   6144u},
            {static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6),   33280u},
            {static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6),   65024u},
            {static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6),   66048u},
        };
        for (const auto& tc : n4k_cases) {
            const std::size_t sb = static_cast<std::size_t>(tc.sb_u64);
            const lynx_config_t cfg = (tc.prof == LYNX_PROFILE_SHARED16_R6)
                                          ? lynx::make_shared16_r6_config(10u, tc.sb_u64)
                                          : lynx::make_flat64_r6_config(10u, tc.sb_u64);
            lynx_info_t info = lynx::zero_init<lynx_info_t>();
            REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS);
            AlignedMem pm(static_cast<std::size_t>(info.plan_bytes));
            LynxPlan* plan = nullptr;
            REQUIRE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, pm.ptr, pm.size, &plan) == LYNX_SUCCESS);

            std::vector<AlignedMem> sh(16u);
            lynx_ro_t dro[10]{};
            lynx_rw_t prw[6]{};
            for (uint32_t i = 0u; i < 16u; ++i) {
                sh[i].reset(sb);
                if (i < 10u) { rng.fill(sh[i].ptr, sb); dro[i] = {sh[i].ptr, sb}; }
                else         { prw[i - 10u] = {sh[i].ptr, sb}; }
            }
            lynx_need_t en = lynx::zero_init<lynx_need_t>();
            REQUIRE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 16u, &en) == LYNX_SUCCESS);
            AlignedMem ews(en.workspace_bytes);
            lynx_in_t ein = lynx::zero_init<lynx_in_t>();
            ein.space = LYNX_EXACT_SLOTS; ein.buffers = dro; ein.count = 10u;
            lynx_out_t eout = lynx::zero_init<lynx_out_t>();
            eout.buffers = prw; eout.count = 6u;
            lynx_exec_t ex = lynx::zero_init<lynx_exec_t>();
            ex.workers = 1u; ex.workspace = {ews.ptr, ews.size};
            REQUIRE(lynx_encode(plan, &ein, &eout, &ex) == LYNX_SUCCESS);

            /* limits == nullptr MUST keep every source strictly within [0, shard_bytes],
             * AND both LYNX_SOURCE_SLOTS and LYNX_EXACT_SLOTS + lynx_rebind_io MUST round-trip! */
            lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
            rreq.method = LYNX_PAIR; rreq.objective = LYNX_MIN_BYTES; rreq.trust = LYNX_TRUST_INPUTS;
            mask_set_bit(&rreq.unavailable, 1u); mask_set_bit(&rreq.wanted, 1u);
            mask_set_bit(&rreq.unavailable, 10u); mask_set_bit(&rreq.wanted, 10u);

            lynx_build_t bnd = lynx::zero_init<lynx_build_t>();
            bnd.mode = LYNX_BOUND;
            REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);
            AlignedMem stm(bnd.storage_bytes), scm(bnd.scratch_bytes);
            bnd.mode = LYNX_BUILD; bnd.storage = {stm.ptr, stm.size}; bnd.scratch = {scm.ptr, scm.size};
            REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);

            lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
            REQUIRE(lynx_io_plan_info(bnd.plan, &ioi) == LYNX_SUCCESS);
            for (std::size_t s = 0u; s < ioi.source_count; ++s) {
                REQUIRE(ioi.sources[s].off + ioi.sources[s].len <= tc.sb_u64);
            }

            /* Test LYNX_EXACT_SLOTS input space on bnd.plan */
            std::vector<lynx_ro_t> ero(ioi.exact_count);
            for (std::size_t e = 0u; e < ioi.exact_count; ++e) {
                REQUIRE(ioi.exact[e].off + ioi.exact[e].len <= tc.sb_u64);
                ero[e] = {sh[ioi.exact[e].node].ptr + ioi.exact[e].off,
                          static_cast<std::size_t>(ioi.exact[e].len)};
            }
            lynx_need_t rn = lynx::zero_init<lynx_need_t>();
            REQUIRE(lynx_requirements(plan, LYNX_OP_REPAIR, nullptr, nullptr, 1u, 16u, &rn) == LYNX_SUCCESS);
            AlignedMem rws(rn.workspace_bytes);
            AlignedMem o1(sb, 0x33u), o2(sb, 0x33u);
            lynx_rw_t orw[2] = {{o1.ptr, sb}, {o2.ptr, sb}};
            lynx_in_t rin = lynx::zero_init<lynx_in_t>();
            rin.space = LYNX_EXACT_SLOTS; rin.buffers = ero.data(); rin.count = ero.size();
            rin.binding = nullptr;
            lynx_out_t rout = lynx::zero_init<lynx_out_t>();
            rout.buffers = orw; rout.count = 2u;
            ex.workspace = {rws.ptr, rws.size};
            REQUIRE(lynx_repair_from_slices(plan, bnd.plan, &rin, &rout, &ex) == LYNX_SUCCESS);
            REQUIRE(std::memcmp(o1.ptr, sh[1].ptr, sb) == 0);
            REQUIRE(std::memcmp(o2.ptr, sh[10].ptr, sb) == 0);

            /* Test lynx_rebind_io with 4096 B sector alignment + clamped zero-padded source reads */
            lynx_io_limits_t lim = lynx::zero_init<lynx_io_limits_t>();
            lim.policy = LYNX_IO_MIN_BYTES;
            lim.sector_bytes = 4096u;
            lynx_build_t rb = lynx::zero_init<lynx_build_t>();
            rb.mode = LYNX_BOUND;
            REQUIRE(lynx_rebind_io(plan, bnd.plan, &lim, &rb) == LYNX_SUCCESS);
            AlignedMem rstm(rb.storage_bytes), rscm(rb.scratch_bytes);
            rb.mode = LYNX_BUILD; rb.storage = {rstm.ptr, rstm.size}; rb.scratch = {rscm.ptr, rscm.size};
            REQUIRE(lynx_rebind_io(plan, bnd.plan, &lim, &rb) == LYNX_SUCCESS);

            lynx_io_info_t rioi = lynx::zero_init<lynx_io_info_t>();
            REQUIRE(lynx_io_plan_info(rb.plan, &rioi) == LYNX_SUCCESS);
            std::vector<AlignedMem> sbuf(rioi.source_count);
            std::vector<lynx_ro_t>  sro(rioi.source_count);
            for (std::size_t s = 0u; s < rioi.source_count; ++s) {
                const lynx_source_t& sd = rioi.sources[s];
                const std::size_t len = static_cast<std::size_t>(sd.len);
                sbuf[s].reset(len, 0u);
                if (sd.off < tc.sb_u64) {
                    const std::size_t rem = sb - static_cast<std::size_t>(sd.off);
                    const std::size_t cp  = (len < rem) ? len : rem;
                    std::memcpy(sbuf[s].ptr, sh[sd.node].ptr + sd.off, cp);
                }
                sro[s] = {sbuf[s].ptr, len};
            }
            std::memset(o1.ptr, 0x44, sb);
            std::memset(o2.ptr, 0x44, sb);
            rin.space = LYNX_SOURCE_SLOTS; rin.buffers = sro.data(); rin.count = sro.size();
            rin.binding = &rioi.binding_hash;
            REQUIRE(lynx_repair_from_slices(plan, rb.plan, &rin, &rout, &ex) == LYNX_SUCCESS);
            REQUIRE(std::memcmp(o1.ptr, sh[1].ptr, sb) == 0);
            REQUIRE(std::memcmp(o2.ptr, sh[10].ptr, sb) == 0);

            lynx_io_plan_destroy(rb.plan);
            lynx_io_plan_destroy(bnd.plan);
            lynx_plan_destroy(plan);
        }
    }

    /* 8D [P1-CARBON-01 & P2-CARBON-02]: End-to-end slow_mask repair execution on BOTH profiles
     *     (including FLAT64_R6 parity 1-loss avoiding slow data node 0 with 0 reads from node 0!) */
    {
        for (LynxProfile prof : {static_cast<LynxProfile>(LYNX_PROFILE_SHARED16_R6),
                                 static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6)}) {
            const uint32_t k = (prof == LYNX_PROFILE_SHARED16_R6) ? 18u : 10u;
            const uint32_t n = k + 6u;
            constexpr std::size_t sb = 32768u;
            const lynx_config_t cfg = (prof == LYNX_PROFILE_SHARED16_R6)
                                          ? lynx::make_shared16_r6_config(k, sb)
                                          : lynx::make_flat64_r6_config(k, sb);
            lynx_info_t info = lynx::zero_init<lynx_info_t>();
            REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS);
            AlignedMem pm(static_cast<std::size_t>(info.plan_bytes));
            LynxPlan* plan = nullptr;
            REQUIRE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, pm.ptr, pm.size, &plan) == LYNX_SUCCESS);

            std::vector<AlignedMem> sh(n);
            std::vector<lynx_ro_t> dro(k);
            lynx_rw_t prw[6]{};
            for (uint32_t i = 0u; i < n; ++i) {
                sh[i].reset(sb);
                if (i < k) { rng.fill(sh[i].ptr, sb); dro[i] = {sh[i].ptr, sb}; }
                else       { prw[i - k] = {sh[i].ptr, sb}; }
            }
            lynx_need_t en = lynx::zero_init<lynx_need_t>();
            REQUIRE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, n, &en) == LYNX_SUCCESS);
            AlignedMem ews(en.workspace_bytes);
            lynx_in_t ein = lynx::zero_init<lynx_in_t>();
            ein.space = LYNX_EXACT_SLOTS; ein.buffers = dro.data(); ein.count = k;
            lynx_out_t eout = lynx::zero_init<lynx_out_t>();
            eout.buffers = prw; eout.count = 6u;
            lynx_exec_t ex = lynx::zero_init<lynx_exec_t>();
            ex.workers = 1u; ex.workspace = {ews.ptr, ews.size};
            REQUIRE(lynx_encode(plan, &ein, &eout, &ex) == LYNX_SUCCESS);

            const uint32_t target = (prof == LYNX_PROFILE_SHARED16_R6) ? 0u : 10u; /* data 0 vs parity 10 */
            lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
            rreq.method = LYNX_SINGLE; rreq.objective = LYNX_MIN_BYTES; rreq.trust = LYNX_TRUST_INPUTS;
            mask_set_bit(&rreq.unavailable, target);
            mask_set_bit(&rreq.wanted, target);
            if (prof == LYNX_PROFILE_SHARED16_R6) {
                mask_set_bit(&rreq.slow, 18u);
                mask_set_bit(&rreq.slow, 19u);
            } else {
                mask_set_bit(&rreq.slow, 0u);
            }

            lynx_build_t bnd = lynx::zero_init<lynx_build_t>();
            bnd.mode = LYNX_BOUND;
            REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);
            AlignedMem stm(bnd.storage_bytes), scm(bnd.scratch_bytes);
            bnd.mode = LYNX_BUILD; bnd.storage = {stm.ptr, stm.size}; bnd.scratch = {scm.ptr, scm.size};
            REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);

            lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
            REQUIRE(lynx_io_plan_info(bnd.plan, &ioi) == LYNX_SUCCESS);
            if (prof == LYNX_PROFILE_SHARED16_R6) {
                REQUIRE(!mask_has_bit(ioi.helpers, 18u));
                REQUIRE(!mask_has_bit(ioi.helpers, 19u));
            } else {
                REQUIRE(!mask_has_bit(ioi.helpers, 0u));
            }

            std::vector<lynx_ro_t> sro(ioi.source_count);
            for (std::size_t s = 0u; s < ioi.source_count; ++s) {
                if (prof == LYNX_PROFILE_FLAT64_R6) REQUIRE(ioi.sources[s].node != 0u);
                sro[s] = {sh[ioi.sources[s].node].ptr + ioi.sources[s].off,
                          static_cast<std::size_t>(ioi.sources[s].len)};
            }
            lynx_need_t rn = lynx::zero_init<lynx_need_t>();
            REQUIRE(lynx_requirements(plan, LYNX_OP_REPAIR, bnd.plan, nullptr, 1u, ioi.source_count, &rn) == LYNX_SUCCESS);
            AlignedMem rws(rn.workspace_bytes);
            AlignedMem out_sh(sb, 0xEEu);
            lynx_rw_t orw = {out_sh.ptr, sb};
            lynx_in_t rin = lynx::zero_init<lynx_in_t>();
            rin.space = LYNX_SOURCE_SLOTS; rin.buffers = sro.data(); rin.count = sro.size();
            rin.binding = &ioi.binding_hash;
            lynx_out_t rout = lynx::zero_init<lynx_out_t>();
            rout.buffers = &orw; rout.count = 1u;
            ex.workspace = {rws.ptr, rws.size};
            REQUIRE(lynx_repair_from_slices(plan, bnd.plan, &rin, &rout, &ex) == LYNX_SUCCESS);
            REQUIRE(std::memcmp(out_sh.ptr, sh[target].ptr, sb) == 0);

            lynx_io_plan_destroy(bnd.plan);
            lynx_plan_destroy(plan);
        }
    }
}

void test_p1_r2_1_cross_isa_aliasing() {
    using namespace lynx_clay_r6;
    const LynxCpuIsa isas[] = {
        LYNX_ISA_SCALAR,
        LYNX_ISA_SSSE3,
        LYNX_ISA_AVX2,
        LYNX_ISA_AVX2_GFNI,
        LYNX_ISA_AVX512,
        LYNX_ISA_AVX512_GFNI,
        LYNX_ISA_NEON
    };
    const lynx_config_t probe_cfg = lynx::make_flat64_r6_config(10u, 32768u);
    XorShift64 rng(UINT64_C(0xA11A5C0117E5702));

    for (LynxCpuIsa isa : isas) {
        lynx_info_t info = lynx::zero_init<lynx_info_t>();
        const LynxResult drc = lynx_describe(&probe_cfg, nullptr, isa, &info);
        if (drc == LYNX_PLATFORM_UNSUPPORTED) continue;
        REQUIRE(drc == LYNX_SUCCESS);

        const ClayR6KernelTable* kt = clay_r6_kernel_table_for_isa(isa);
        REQUIRE(kt != nullptr);

        if (isa == LYNX_ISA_NEON) {
            const auto* ref = clay_r6_kernel_table_for_isa(LYNX_ISA_SCALAR);
            const ClayR6XorSymPairOrd pair{{0u, 1u, 2u, 89u, 240u}, 43u, {}};
            uint8_t inputs[10][272], expected[6][272], actual[6][272];
            const uint8_t* src[10];
            uint8_t* out[6];
            uint8_t* golden[6];
            for (unsigned i = 0; i < 10; ++i) {
                rng.fill(inputs[i], sizeof(inputs[i]));
                src[i] = inputs[i] + i + 1;
            }
            for (unsigned i = 0; i < 6; ++i) {
                out[i] = actual[i] + i + 1;
                golden[i] = expected[i] + i + 1;
            }
            for (unsigned len : {0u, 1u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 257u}) {
                std::memset(expected, 0xa5, sizeof(expected));
                std::memset(actual, 0xa5, sizeof(actual));
                ref->xorsym_20mul_10to6(src, golden, len, false);
                kt->xorsym_20mul_10to6(src, out, len, false);
                REQUIRE(std::memcmp(expected, actual, sizeof(expected)) == 0);
                for (bool add : {true, false}) {
                    ref->xorsym_pair_10in(src, golden[0], golden[1], len, &pair, add, false);
                    kt->xorsym_pair_10in(src, out[0], out[1], len, &pair, add, false);
                    REQUIRE(std::memcmp(expected, actual, sizeof(expected)) == 0);
                }
            }
        }

        /* 1. Astra's minimal 1-byte dst0 == srcs[1] reproducer: {1, 2} dot {1, 1} == 3 (not 0)! */
        {
            uint8_t b0[1] = {1u};
            uint8_t b1[1] = {2u};
            const uint8_t* srcs[2] = {b0, b1};
            const uint8_t c0[2] = {1u, 1u};
            kt->matvec_3rows(srcs, 2u, b1, nullptr, nullptr, 1u, c0, nullptr, nullptr, 1u, false, false);
            REQUIRE(b1[0] == 3u);
        }

        /* 2. matvec_3rows arbitrary-column dst_r == srcs[alias_col] across all vector/tail lengths: */
        const std::size_t mv_sizes[] = {1u, 7u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 193u, 256u, 333u};
        for (std::size_t bytes : mv_sizes) {
            constexpr std::size_t kCols = 4u;
            AlignedMem src_orig[kCols];
            for (std::size_t c = 0u; c < kCols; ++c) {
                src_orig[c].reset(bytes);
                rng.fill(src_orig[c].ptr, bytes);
            }
            uint8_t coeff[3][kCols];
            for (std::size_t r = 0u; r < 3u; ++r) {
                for (std::size_t c = 0u; c < kCols; ++c) {
                    coeff[r][c] = static_cast<uint8_t>((rng.next() & 0xFFu) | 1u);
                }
            }
            for (std::size_t nr = 1u; nr <= 3u; ++nr) {
                for (int acc_i = 0; acc_i <= 1; ++acc_i) {
                    const bool accumulate = (acc_i != 0);
                    AlignedMem init_out[3], ref_out[3];
                    for (std::size_t r = 0u; r < 3u; ++r) {
                        init_out[r].reset(bytes);
                        ref_out[r].reset(bytes);
                        rng.fill(init_out[r].ptr, bytes);
                        std::memcpy(ref_out[r].ptr, init_out[r].ptr, bytes);
                    }
                    const uint8_t* ref_srcs[kCols] = {
                        src_orig[0].ptr, src_orig[1].ptr, src_orig[2].ptr, src_orig[3].ptr
                    };
                    kt->matvec_3rows(
                        ref_srcs, kCols,
                        ref_out[0].ptr, (nr >= 2u) ? ref_out[1].ptr : nullptr, (nr >= 3u) ? ref_out[2].ptr : nullptr,
                        nr, coeff[0], coeff[1], coeff[2], bytes, accumulate, false);

                    for (std::size_t alias_r = 0u; alias_r < nr; ++alias_r) {
                        for (std::size_t alias_c = 0u; alias_c < kCols; ++alias_c) {
                            AlignedMem work_src[kCols], work_out[3];
                            for (std::size_t c = 0u; c < kCols; ++c) {
                                work_src[c].reset(bytes);
                                std::memcpy(work_src[c].ptr, src_orig[c].ptr, bytes);
                            }
                            for (std::size_t r = 0u; r < 3u; ++r) {
                                work_out[r].reset(bytes);
                                std::memcpy(work_out[r].ptr, init_out[r].ptr, bytes);
                            }
                            const uint8_t* alias_srcs[kCols] = {
                                work_src[0].ptr, work_src[1].ptr, work_src[2].ptr, work_src[3].ptr
                            };
                            uint8_t* dsts[3] = {work_out[0].ptr, work_out[1].ptr, work_out[2].ptr};
                            if (!accumulate) {
                                /* Alias dsts[alias_r] directly onto srcs[alias_c]! */
                                dsts[alias_r] = work_src[alias_c].ptr;
                            } else {
                                /* In accumulate mode, seed work_src[alias_c] and ref comparison with work_src[alias_c] as initial dst! */
                                std::memcpy(init_out[alias_r].ptr, src_orig[alias_c].ptr, bytes);
                                std::memcpy(ref_out[0].ptr, init_out[0].ptr, bytes);
                                std::memcpy(ref_out[1].ptr, init_out[1].ptr, bytes);
                                std::memcpy(ref_out[2].ptr, init_out[2].ptr, bytes);
                                kt->matvec_3rows(
                                    ref_srcs, kCols,
                                    ref_out[0].ptr, (nr >= 2u) ? ref_out[1].ptr : nullptr, (nr >= 3u) ? ref_out[2].ptr : nullptr,
                                    nr, coeff[0], coeff[1], coeff[2], bytes, true, false);
                                dsts[alias_r] = work_src[alias_c].ptr;
                            }
                            kt->matvec_3rows(
                                alias_srcs, kCols,
                                dsts[0], (nr >= 2u) ? dsts[1] : nullptr, (nr >= 3u) ? dsts[2] : nullptr,
                                nr, coeff[0], coeff[1], coeff[2], bytes, accumulate, false);
                            for (std::size_t r = 0u; r < nr; ++r) {
                                REQUIRE(std::memcmp(dsts[r], ref_out[r].ptr, bytes) == 0);
                            }
                        }
                    }
                }
            }
        }

        /* 3. e2_lincomb_128 arbitrary-column dst_r == srcs[alias_col] (both pure-GF8 and general E_2 cols): */
        const std::size_t e2_sizes[] = {128u, 256u, 384u, 512u};
        for (std::size_t bytes : e2_sizes) {
            constexpr std::size_t kCols = 4u;
            AlignedMem src_orig[kCols];
            for (std::size_t c = 0u; c < kCols; ++c) {
                src_orig[c].reset(bytes);
                rng.fill(src_orig[c].ptr, bytes);
            }
            ClayR6E2Coeff rows_cf[4][kCols]{};
            for (std::size_t r = 0u; r < 4u; ++r) {
                /* Cols 0, 1: pure GF(2^8) (c1 == 0, c0 == c2); Cols 2, 3: general E_2 (c1 != 0) */
                for (std::size_t c = 0u; c < kCols; ++c) {
                    const uint8_t a = static_cast<uint8_t>((rng.next() & 0xFFu) | 1u);
                    if (c < 2u) {
                        rows_cf[r][c] = ClayR6E2Coeff{a, 0u, a, 2u};
                    } else {
                        const uint8_t b = static_cast<uint8_t>((rng.next() & 0xFFu) | 1u);
                        const uint8_t d = static_cast<uint8_t>((rng.next() & 0xFFu) | 1u);
                        rows_cf[r][c] = ClayR6E2Coeff{a, b, d, 3u};
                    }
                }
            }
            for (std::size_t nr = 1u; nr <= 4u; ++nr) {
                for (int acc_i = 0; acc_i <= 1; ++acc_i) {
                    const bool accumulate = (acc_i != 0);
                    for (std::size_t alias_r = 0u; alias_r < nr; ++alias_r) {
                        for (std::size_t alias_c = 0u; alias_c < kCols; ++alias_c) {
                            AlignedMem init_out[4], ref_out[4], work_src[kCols], work_out[4];
                            for (std::size_t c = 0u; c < kCols; ++c) {
                                work_src[c].reset(bytes);
                                std::memcpy(work_src[c].ptr, src_orig[c].ptr, bytes);
                            }
                            for (std::size_t r = 0u; r < 4u; ++r) {
                                init_out[r].reset(bytes);
                                ref_out[r].reset(bytes);
                                work_out[r].reset(bytes);
                                rng.fill(init_out[r].ptr, bytes);
                                if (accumulate && r == alias_r) {
                                    std::memcpy(init_out[r].ptr, src_orig[alias_c].ptr, bytes);
                                }
                                std::memcpy(ref_out[r].ptr, init_out[r].ptr, bytes);
                                std::memcpy(work_out[r].ptr, init_out[r].ptr, bytes);
                            }
                            const uint8_t* ref_srcs[kCols] = {
                                src_orig[0].ptr, src_orig[1].ptr, src_orig[2].ptr, src_orig[3].ptr
                            };
                            kt->e2_lincomb_128(
                                ref_srcs, kCols,
                                ref_out[0].ptr, (nr >= 2u) ? ref_out[1].ptr : nullptr,
                                (nr >= 3u) ? ref_out[2].ptr : nullptr, (nr >= 4u) ? ref_out[3].ptr : nullptr,
                                nr, rows_cf[0], rows_cf[1], rows_cf[2], rows_cf[3],
                                bytes, accumulate, false);

                            const uint8_t* alias_srcs[kCols] = {
                                work_src[0].ptr, work_src[1].ptr, work_src[2].ptr, work_src[3].ptr
                            };
                            uint8_t* dsts[4] = {work_out[0].ptr, work_out[1].ptr, work_out[2].ptr, work_out[3].ptr};
                            dsts[alias_r] = work_src[alias_c].ptr;
                            kt->e2_lincomb_128(
                                alias_srcs, kCols,
                                dsts[0], (nr >= 2u) ? dsts[1] : nullptr,
                                (nr >= 3u) ? dsts[2] : nullptr, (nr >= 4u) ? dsts[3] : nullptr,
                                nr, rows_cf[0], rows_cf[1], rows_cf[2], rows_cf[3],
                                bytes, accumulate, false);
                            for (std::size_t r = 0u; r < nr; ++r) {
                                REQUIRE(std::memcmp(dsts[r], ref_out[r].ptr, bytes) == 0);
                            }
                        }
                    }
                }
            }
        }
    }
}

void test_stage2_exhaustive_2080_rep2_and_edge_kats() {
    XorShift64 rng(UINT64_C(0x5162C4A7E2080FA1));

    /* 9A: Exhaustive 2,080 / 2,080 (100%) 2-loss pairs across every k in [6, 18]
     * with 0xDE-poisoned isolated slice buffers! */
    {
        const std::size_t sb = 2048u;
        uint32_t total_pairs = 0u;
        for (uint32_t k = 6u; k <= 18u; ++k) {
            const uint32_t n = k + 6u;
            const lynx_config_t cfg = lynx::make_shared16_r6_config(k, sb);
            lynx_info_t info = lynx::zero_init<lynx_info_t>();
            REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS);
            AlignedMem pm(static_cast<std::size_t>(info.plan_bytes));
            LynxPlan* plan = nullptr;
            REQUIRE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, pm.ptr, pm.size, &plan) == LYNX_SUCCESS);

            std::vector<AlignedMem> sh(n);
            std::vector<lynx_ro_t>  dro(k);
            lynx_rw_t prw[6]{};
            for (uint32_t i = 0u; i < n; ++i) {
                sh[i].reset(sb);
                if (i < k) {
                    rng.fill(sh[i].ptr, sb);
                    dro[i] = {sh[i].ptr, sb};
                } else {
                    prw[i - k] = {sh[i].ptr, sb};
                }
            }
            lynx_need_t en = lynx::zero_init<lynx_need_t>();
            REQUIRE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, n, &en) == LYNX_SUCCESS);
            AlignedMem ews(en.workspace_bytes);
            lynx_in_t ein = lynx::zero_init<lynx_in_t>();
            ein.space = LYNX_EXACT_SLOTS; ein.buffers = dro.data(); ein.count = k;
            lynx_out_t eout = lynx::zero_init<lynx_out_t>();
            eout.buffers = prw; eout.count = 6u;
            lynx_exec_t ex = lynx::zero_init<lynx_exec_t>();
            ex.workers = 1u; ex.workspace = {ews.ptr, ews.size};
            REQUIRE(lynx_encode(plan, &ein, &eout, &ex) == LYNX_SUCCESS);

            lynx_need_t wc = lynx::zero_init<lynx_need_t>();
            REQUIRE(lynx_requirements(plan, LYNX_OP_REPAIR, nullptr, nullptr, 1u, n, &wc) == LYNX_SUCCESS);
            AlignedMem rws(wc.workspace_bytes, 0xDEu);
            AlignedMem o1(sb, 0xDEu), o2(sb, 0xDEu);

            std::vector<AlignedMem> sbuf(n * 16u);
            std::vector<lynx_ro_t>  sro(n * 16u);

            for (uint32_t f1 = 0u; f1 < n; ++f1) {
                for (uint32_t f2 = f1 + 1u; f2 < n; ++f2) {
                    lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
                    rreq.method = LYNX_PAIR;
                    rreq.objective = LYNX_MIN_BYTES;
                    rreq.trust = LYNX_TRUST_INPUTS;
                    mask_set_bit(&rreq.unavailable, f1);
                    mask_set_bit(&rreq.unavailable, f2);
                    mask_set_bit(&rreq.wanted, f1);
                    mask_set_bit(&rreq.wanted, f2);

                    lynx_build_t bnd = lynx::zero_init<lynx_build_t>();
                    bnd.mode = LYNX_BOUND;
                    REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);
                    AlignedMem stm(bnd.storage_bytes), scm(bnd.scratch_bytes);
                    bnd.mode = LYNX_BUILD;
                    bnd.storage = {stm.ptr, stm.size};
                    bnd.scratch = {scm.ptr, scm.size};
                    REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);

                    lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
                    REQUIRE(lynx_io_plan_info(bnd.plan, &ioi) == LYNX_SUCCESS);
                    for (std::size_t si = 0u; si < ioi.source_count; ++si) {
                        const lynx_source_t& sd = ioi.sources[si];
                        REQUIRE(sd.node != f1 && sd.node != f2);
                        const std::size_t len = static_cast<std::size_t>(sd.len);
                        sbuf[si].reset(len + 128u, 0xDEu);
                        std::memcpy(sbuf[si].ptr + 64u, sh[sd.node].ptr + sd.off, len);
                        sro[si] = {sbuf[si].ptr + 64u, len};
                    }

                    std::memset(o1.ptr, 0xCC, sb);
                    std::memset(o2.ptr, 0xCC, sb);
                    lynx_rw_t orw[2] = {{o1.ptr, sb}, {o2.ptr, sb}};
                    lynx_in_t rin = lynx::zero_init<lynx_in_t>();
                    rin.space = LYNX_SOURCE_SLOTS;
                    rin.buffers = sro.data();
                    rin.count = ioi.source_count;
                    rin.binding = &ioi.binding_hash;
                    lynx_out_t rout = lynx::zero_init<lynx_out_t>();
                    rout.buffers = orw;
                    rout.count = 2u;
                    ex.workspace = {rws.ptr, rws.size};
                    REQUIRE(lynx_repair_from_slices(plan, bnd.plan, &rin, &rout, &ex) == LYNX_SUCCESS);
                    REQUIRE(std::memcmp(o1.ptr, sh[f1].ptr, sb) == 0);
                    REQUIRE(std::memcmp(o2.ptr, sh[f2].ptr, sb) == 0);
                    lynx_io_plan_destroy(bnd.plan);
                    ++total_pairs;
                }
            }
            lynx_plan_destroy(plan);
        }
        REQUIRE(total_pairs == 2080u);
    }

    /* 9B: Single-target wanted subset ({f1}-only & {f2}-only), misaligned (+17 B) outputs,
     * non-power-of-two S = 6144 & NT-active S = 32768, 8T threaded_parallel_for, and 0-alloc audit! */
    for (std::size_t sb : {std::size_t{6144u}, std::size_t{32768u}}) {
        const lynx_config_t cfg = lynx::make_shared16_r6_config(10u, sb);
        lynx_info_t info = lynx::zero_init<lynx_info_t>();
        REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS);
        AlignedMem pm(static_cast<std::size_t>(info.plan_bytes));
        LynxPlan* plan = nullptr;
        REQUIRE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, pm.ptr, pm.size, &plan) == LYNX_SUCCESS);

        std::vector<AlignedMem> sh(16u);
        lynx_ro_t dro[10]{};
        lynx_rw_t prw[6]{};
        for (uint32_t i = 0u; i < 16u; ++i) {
            sh[i].reset(sb);
            if (i < 10u) {
                rng.fill(sh[i].ptr, sb);
                dro[i] = {sh[i].ptr, sb};
            } else {
                prw[i - 10u] = {sh[i].ptr, sb};
            }
        }
        lynx_need_t en = lynx::zero_init<lynx_need_t>();
        REQUIRE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 16u, &en) == LYNX_SUCCESS);
        AlignedMem ews(en.workspace_bytes);
        lynx_in_t ein = lynx::zero_init<lynx_in_t>();
        ein.space = LYNX_EXACT_SLOTS; ein.buffers = dro; ein.count = 10u;
        lynx_out_t eout = lynx::zero_init<lynx_out_t>();
        eout.buffers = prw; eout.count = 6u;
        lynx_exec_t eex = lynx::zero_init<lynx_exec_t>();
        eex.workers = 1u; eex.workspace = {ews.ptr, ews.size};
        REQUIRE(lynx_encode(plan, &ein, &eout, &eex) == LYNX_SUCCESS);

        const uint32_t pairs4[4][2] = {{0u, 1u}, {0u, 9u}, {0u, 4u}, {0u, 8u}};
        lynx_need_t wc8 = lynx::zero_init<lynx_need_t>();
        REQUIRE(lynx_requirements(plan, LYNX_OP_REPAIR, nullptr, nullptr, 8u, 16u, &wc8) == LYNX_SUCCESS);
        AlignedMem rws8(wc8.workspace_bytes, 0xDEu);
        lynx_repair_request_t qreq = lynx::zero_init<lynx_repair_request_t>();
        qreq.method = LYNX_PAIR; qreq.objective = LYNX_MIN_BYTES; qreq.trust = LYNX_TRUST_INPUTS;
        mask_set_bit(&qreq.unavailable, 0u); mask_set_bit(&qreq.unavailable, 1u);
        mask_set_bit(&qreq.wanted, 0u);      mask_set_bit(&qreq.wanted, 1u);
        lynx_build_t qbnd = lynx::zero_init<lynx_build_t>(); qbnd.mode = LYNX_BOUND;
        REQUIRE(lynx_plan_repair(plan, &qreq, nullptr, &qbnd) == LYNX_SUCCESS);
        AlignedMem st_io(qbnd.storage_bytes + 4096u), sc_io(qbnd.scratch_bytes + 4096u);
        AlignedMem out_a(sb + 64u), out_b(sb + 64u);
        lynx_ro_t src_ro[256]{};

        for (uint32_t ci = 0u; ci < 4u; ++ci) {
            const uint32_t f1 = pairs4[ci][0];
            const uint32_t f2 = pairs4[ci][1];

            /* Zero-alloc hot-path audit on 1T aligned 2-target repair! */
            lynx_bench::alloc_audit_begin();
            {
                lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
                rreq.method = LYNX_PAIR; rreq.objective = LYNX_MIN_BYTES; rreq.trust = LYNX_TRUST_INPUTS;
                mask_set_bit(&rreq.unavailable, f1); mask_set_bit(&rreq.unavailable, f2);
                mask_set_bit(&rreq.wanted, f1);      mask_set_bit(&rreq.wanted, f2);

                lynx_build_t bnd = lynx::zero_init<lynx_build_t>();
                bnd.mode = LYNX_BOUND;
                REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);
                REQUIRE(bnd.storage_bytes <= st_io.size && bnd.scratch_bytes <= sc_io.size);
                bnd.mode = LYNX_BUILD;
                bnd.storage = {st_io.ptr, bnd.storage_bytes};
                bnd.scratch = {sc_io.ptr, bnd.scratch_bytes};
                REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);

                lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
                REQUIRE(lynx_io_plan_info(bnd.plan, &ioi) == LYNX_SUCCESS);
                for (std::size_t si = 0u; si < ioi.source_count; ++si) {
                    src_ro[si] = {sh[ioi.sources[si].node].ptr + ioi.sources[si].off,
                                  static_cast<std::size_t>(ioi.sources[si].len)};
                }
                lynx_rw_t orw[2] = {{out_a.ptr, sb}, {out_b.ptr, sb}};
                lynx_in_t rin = lynx::zero_init<lynx_in_t>();
                rin.space = LYNX_SOURCE_SLOTS; rin.buffers = src_ro; rin.count = ioi.source_count;
                rin.binding = &ioi.binding_hash;
                lynx_out_t rout = lynx::zero_init<lynx_out_t>();
                rout.buffers = orw; rout.count = 2u;
                lynx_exec_t rex = lynx::zero_init<lynx_exec_t>();
                rex.workers = 1u; rex.workspace = {rws8.ptr, rws8.size};
                REQUIRE(lynx_repair_from_slices(plan, bnd.plan, &rin, &rout, &rex) == LYNX_SUCCESS);
                lynx_io_plan_destroy(bnd.plan);
            }
            const lynx_bench::AllocWindowCounts acnt = lynx_bench::alloc_audit_end();
#if defined(LYNX_BENCH_WRAP_ALLOC) && LYNX_BENCH_WRAP_ALLOC && defined(__linux__)
            REQUIRE(acnt.audit_enabled);
            REQUIRE(acnt.heap_allocs == 0ULL);
            REQUIRE(acnt.vm_syscalls == 0ULL);
            REQUIRE(acnt.cumulative_requested_bytes == 0ULL);
#else
            (void)acnt;
#endif
            REQUIRE(std::memcmp(out_a.ptr, sh[f1].ptr, sb) == 0);
            REQUIRE(std::memcmp(out_b.ptr, sh[f2].ptr, sb) == 0);

            /* Misaligned (+17 B) 8T threaded_parallel_for + single-target wanted ({f1}-only & {f2}-only)! */
            for (uint32_t which = 0u; which < 3u; ++which) {
                lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
                rreq.method = LYNX_PAIR; rreq.objective = LYNX_MIN_BYTES; rreq.trust = LYNX_TRUST_INPUTS;
                mask_set_bit(&rreq.unavailable, f1);
                mask_set_bit(&rreq.unavailable, f2);
                if (which != 1u) mask_set_bit(&rreq.wanted, f1);
                if (which != 0u) mask_set_bit(&rreq.wanted, f2);

                lynx_build_t bnd = lynx::zero_init<lynx_build_t>();
                bnd.mode = LYNX_BOUND;
                REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);
                AlignedMem stm(bnd.storage_bytes), scm(bnd.scratch_bytes);
                bnd.mode = LYNX_BUILD;
                bnd.storage = {stm.ptr, stm.size};
                bnd.scratch = {scm.ptr, scm.size};
                REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);

                lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
                REQUIRE(lynx_io_plan_info(bnd.plan, &ioi) == LYNX_SUCCESS);
                for (std::size_t si = 0u; si < ioi.source_count; ++si) {
                    src_ro[si] = {sh[ioi.sources[si].node].ptr + ioi.sources[si].off,
                                  static_cast<std::size_t>(ioi.sources[si].len)};
                }

                std::memset(out_a.ptr, 0xEE, sb + 64u);
                std::memset(out_b.ptr, 0xEE, sb + 64u);
                lynx_rw_t orw[2]{};
                uint32_t oc = 0u;
                if (which != 1u) orw[oc++] = {out_a.ptr + 17u, sb};
                if (which != 0u) orw[oc++] = {out_b.ptr + 17u, sb};

                lynx_in_t rin = lynx::zero_init<lynx_in_t>();
                rin.space = LYNX_SOURCE_SLOTS; rin.buffers = src_ro; rin.count = ioi.source_count;
                rin.binding = &ioi.binding_hash;
                lynx_out_t rout = lynx::zero_init<lynx_out_t>();
                rout.buffers = orw; rout.count = oc;
                lynx_exec_t rex = lynx::zero_init<lynx_exec_t>();
                rex.workers = 8u;
                rex.parallel_for = &threaded_parallel_for;
                rex.workspace = {rws8.ptr, rws8.size};
                REQUIRE(lynx_repair_from_slices(plan, bnd.plan, &rin, &rout, &rex) == LYNX_SUCCESS);
                if (which != 1u) REQUIRE(std::memcmp(out_a.ptr + 17u, sh[f1].ptr, sb) == 0);
                if (which != 0u) REQUIRE(std::memcmp(out_b.ptr + 17u, sh[f2].ptr, sb) == 0);
                lynx_io_plan_destroy(bnd.plan);
            }
        }
        lynx_plan_destroy(plan);
    }

    /* 9C: Cross-ISA & 1T-vs-8T bit-exact differential equivalence on RANDOM INCONSISTENT
     * non-codeword bytes across all 4 pair classes (proving Pair10 == Rep2Dag == Portable)! */
    {
        const std::size_t sb = 32768u;
        const lynx_config_t cfg = lynx::make_shared16_r6_config(10u, sb);
        std::vector<AlignedMem> rand_sh(16u);
        for (uint32_t i = 0u; i < 16u; ++i) {
            rand_sh[i].reset(sb);
            rng.fill(rand_sh[i].ptr, sb);
        }

        const LynxCpuIsa isas[] = {
            static_cast<LynxCpuIsa>(LYNX_ISA_SCALAR),
            static_cast<LynxCpuIsa>(LYNX_ISA_SSSE3),
            static_cast<LynxCpuIsa>(LYNX_ISA_AVX2),
            static_cast<LynxCpuIsa>(LYNX_ISA_AVX2_GFNI),
            static_cast<LynxCpuIsa>(LYNX_ISA_AVX512),
            static_cast<LynxCpuIsa>(LYNX_ISA_AVX512_GFNI),
            static_cast<LynxCpuIsa>(LYNX_ISA_NEON),
        };
        const uint32_t pairs6[6][2] = {
            {0u, 1u}, {5u, 7u}, {12u, 15u}, /* Class A DD, DD-odd, PP */
            {0u, 9u},                       /* Class B */
            {0u, 4u},                       /* Class C */
            {0u, 8u}                        /* Class D */
        };

        for (uint32_t pi = 0u; pi < 6u; ++pi) {
            const uint32_t f1 = pairs6[pi][0];
            const uint32_t f2 = pairs6[pi][1];
            AlignedMem ref1(sb), ref2(sb);
            bool have_ref = false;

            for (LynxCpuIsa isa : isas) {
                lynx_info_t info = lynx::zero_init<lynx_info_t>();
                const LynxResult drc = lynx_describe(&cfg, nullptr, isa, &info);
                if (drc == LYNX_PLATFORM_UNSUPPORTED) continue;
                REQUIRE(drc == LYNX_SUCCESS);

                AlignedMem pm(static_cast<std::size_t>(info.plan_bytes));
                LynxPlan* plan = nullptr;
                REQUIRE(lynx_plan_create(&cfg, nullptr, isa, pm.ptr, pm.size, &plan) == LYNX_SUCCESS);

                lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
                rreq.method = LYNX_PAIR; rreq.objective = LYNX_MIN_BYTES; rreq.trust = LYNX_TRUST_INPUTS;
                mask_set_bit(&rreq.unavailable, f1); mask_set_bit(&rreq.unavailable, f2);
                mask_set_bit(&rreq.wanted, f1);      mask_set_bit(&rreq.wanted, f2);

                lynx_build_t bnd = lynx::zero_init<lynx_build_t>();
                bnd.mode = LYNX_BOUND;
                REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);
                AlignedMem stm(bnd.storage_bytes), scm(bnd.scratch_bytes);
                bnd.mode = LYNX_BUILD;
                bnd.storage = {stm.ptr, stm.size};
                bnd.scratch = {scm.ptr, scm.size};
                REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);

                lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
                REQUIRE(lynx_io_plan_info(bnd.plan, &ioi) == LYNX_SUCCESS);
                std::vector<lynx_ro_t> sro(ioi.source_count);
                for (std::size_t si = 0u; si < ioi.source_count; ++si) {
                    sro[si] = {rand_sh[ioi.sources[si].node].ptr + ioi.sources[si].off,
                               static_cast<std::size_t>(ioi.sources[si].len)};
                }

                for (uint32_t nw : {1u, 8u}) {
                    lynx_need_t rnd = lynx::zero_init<lynx_need_t>();
                    REQUIRE(lynx_requirements(plan, LYNX_OP_REPAIR, bnd.plan, nullptr, nw, ioi.source_count, &rnd) == LYNX_SUCCESS);
                    AlignedMem rws(rnd.workspace_bytes);
                    AlignedMem o1(sb, 0xAAu), o2(sb, 0xBBu);
                    lynx_rw_t orw[2] = {{o1.ptr, sb}, {o2.ptr, sb}};
                    lynx_in_t rin = lynx::zero_init<lynx_in_t>();
                    rin.space = LYNX_SOURCE_SLOTS; rin.buffers = sro.data(); rin.count = sro.size();
                    rin.binding = &ioi.binding_hash;
                    lynx_out_t rout = lynx::zero_init<lynx_out_t>();
                    rout.buffers = orw; rout.count = 2u;
                    lynx_exec_t rex = lynx::zero_init<lynx_exec_t>();
                    rex.workers = nw;
                    if (nw > 1u) rex.parallel_for = &reverse_parallel_for;
                    rex.workspace = {rws.ptr, rws.size};
                    REQUIRE(lynx_repair_from_slices(plan, bnd.plan, &rin, &rout, &rex) == LYNX_SUCCESS);

                    if (!have_ref) {
                        std::memcpy(ref1.ptr, o1.ptr, sb);
                        std::memcpy(ref2.ptr, o2.ptr, sb);
                        have_ref = true;
                    } else {
                        REQUIRE(std::memcmp(o1.ptr, ref1.ptr, sb) == 0);
                        REQUIRE(std::memcmp(o2.ptr, ref2.ptr, sb) == 0);
                    }
                }
                lynx_io_plan_destroy(bnd.plan);
                lynx_plan_destroy(plan);
            }
        }
    }
}


/* ========================================================================== */
/* 10. Exhaustive 6-Mother MDS Rank & SHA-256 Certificate (857,760 Patterns)  */
/* ========================================================================== */

struct CertGf8InvTable {
    uint8_t inv[256]{};
};

consteval CertGf8InvTable make_cert_gf8_inv_table() noexcept {
    CertGf8InvTable t{};
    for (uint32_t i = 1u; i < 256u; ++i) {
        t.inv[i] = lynx_internal::e16_gf8_inv_ce(static_cast<uint8_t>(i));
    }
    return t;
}

inline constexpr CertGf8InvTable kCertGf8Inv = make_cert_gf8_inv_table();

inline uint8_t cert_gf8_mul(uint8_t a, uint8_t b) noexcept {
    return static_cast<uint8_t>(
        lynx_internal::kGf8Tables.lo[a][b & 0x0Fu] ^
        lynx_internal::kGf8Tables.hi[a][b >> 4u]);
}

inline uint8_t cert_gf8_inv(uint8_t a) noexcept {
    return kCertGf8Inv.inv[a];
}

inline uint16_t cert_e2_mul(uint16_t x, uint16_t y, uint8_t a0) noexcept {
    const uint8_t x0 = static_cast<uint8_t>(x & 0xFFu);
    const uint8_t x1 = static_cast<uint8_t>(x >> 8u);
    const uint8_t y0 = static_cast<uint8_t>(y & 0xFFu);
    const uint8_t y1 = static_cast<uint8_t>(y >> 8u);
    const uint8_t p0 = cert_gf8_mul(x0, y0);
    const uint8_t p2 = cert_gf8_mul(x1, y1);
    const uint8_t pm = cert_gf8_mul(static_cast<uint8_t>(x0 ^ x1), static_cast<uint8_t>(y0 ^ y1));
    const uint8_t r0 = static_cast<uint8_t>(p0 ^ cert_gf8_mul(p2, a0));
    const uint8_t r1 = static_cast<uint8_t>(pm ^ p0);
    return static_cast<uint16_t>(static_cast<uint16_t>(r0) | static_cast<uint16_t>(static_cast<uint16_t>(r1) << 8u));
}

inline uint16_t cert_e2_inv(uint16_t x, uint8_t a0) noexcept {
    if (x == 0u) return 0u;
    const uint8_t u0 = static_cast<uint8_t>(x & 0xFFu);
    const uint8_t u1 = static_cast<uint8_t>(x >> 8u);
    const uint8_t norm = static_cast<uint8_t>(
        cert_gf8_mul(u0, static_cast<uint8_t>(u0 ^ u1)) ^
        cert_gf8_mul(a0, cert_gf8_mul(u1, u1)));
    const uint8_t inorm = cert_gf8_inv(norm);
    return static_cast<uint16_t>(
        static_cast<uint16_t>(cert_gf8_mul(static_cast<uint8_t>(u0 ^ u1), inorm)) |
        static_cast<uint16_t>(static_cast<uint16_t>(cert_gf8_mul(u1, inorm)) << 8u));
}

inline uint32_t cert_e4_mul_u(uint32_t x, uint8_t a0) noexcept {
    const uint8_t x0 = static_cast<uint8_t>(x & 0xFFu);
    const uint8_t x1 = static_cast<uint8_t>((x >> 8u) & 0xFFu);
    const uint8_t x2 = static_cast<uint8_t>((x >> 16u) & 0xFFu);
    const uint8_t x3 = static_cast<uint8_t>((x >> 24u) & 0xFFu);
    return static_cast<uint32_t>(cert_gf8_mul(a0, x3)) |
           (static_cast<uint32_t>(x0) << 8u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(x1 ^ x3)) << 16u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(x2 ^ x3)) << 24u);
}

inline uint32_t cert_e4_scale(uint32_t x, uint8_t c) noexcept {
    return static_cast<uint32_t>(cert_gf8_mul(static_cast<uint8_t>(x & 0xFFu), c)) |
           (static_cast<uint32_t>(cert_gf8_mul(static_cast<uint8_t>((x >> 8u) & 0xFFu), c)) << 8u) |
           (static_cast<uint32_t>(cert_gf8_mul(static_cast<uint8_t>((x >> 16u) & 0xFFu), c)) << 16u) |
           (static_cast<uint32_t>(cert_gf8_mul(static_cast<uint8_t>((x >> 24u) & 0xFFu), c)) << 24u);
}

inline uint32_t cert_e4_mul(uint32_t x, uint32_t y, uint8_t a0) noexcept {
    uint32_t acc = cert_e4_scale(x, static_cast<uint8_t>(y & 0xFFu));
    uint32_t xu = cert_e4_mul_u(x, a0);
    acc ^= cert_e4_scale(xu, static_cast<uint8_t>((y >> 8u) & 0xFFu));
    xu = cert_e4_mul_u(xu, a0);
    acc ^= cert_e4_scale(xu, static_cast<uint8_t>((y >> 16u) & 0xFFu));
    xu = cert_e4_mul_u(xu, a0);
    acc ^= cert_e4_scale(xu, static_cast<uint8_t>((y >> 24u) & 0xFFu));
    return acc;
}

inline uint32_t cert_e4_pow256(uint32_t x, uint8_t a0) noexcept {
    uint32_t r = x;
    for (uint32_t i = 0u; i < 8u; ++i) {
        r = cert_e4_mul(r, r, a0);
    }
    return r;
}

inline uint32_t cert_e4_inv(uint32_t x, uint8_t a0) noexcept {
    if (x == 0u) return 0u;
    const uint32_t x1 = cert_e4_pow256(x, a0);
    const uint32_t x2 = cert_e4_pow256(x1, a0);
    const uint32_t x3 = cert_e4_pow256(x2, a0);
    const uint32_t conj = cert_e4_mul(x1, cert_e4_mul(x2, x3, a0), a0);
    const uint32_t norm = cert_e4_mul(x, conj, a0);
    const uint8_t inorm = cert_gf8_inv(static_cast<uint8_t>(norm & 0xFFu));
    return cert_e4_scale(conj, inorm);
}

uint16_t cert_det_e2(uint16_t* M, uint32_t n, uint8_t a0) noexcept {
    uint16_t det = 1u;
    for (uint32_t c = 0u; c < n; ++c) {
        uint32_t piv = n;
        for (uint32_t r = c; r < n; ++r) {
            if (M[r * n + c] != 0u) {
                piv = r;
                break;
            }
        }
        if (piv == n) return 0u;
        if (piv != c) {
            for (uint32_t j = c; j < n; ++j) std::swap(M[c * n + j], M[piv * n + j]);
        }
        const uint16_t pv = M[c * n + c];
        det = cert_e2_mul(det, pv, a0);
        const uint16_t ipv = cert_e2_inv(pv, a0);
        for (uint32_t r = c + 1u; r < n; ++r) {
            const uint16_t v = M[r * n + c];
            if (v == 0u) continue;
            const uint16_t f = cert_e2_mul(v, ipv, a0);
            for (uint32_t j = c + 1u; j < n; ++j) {
                M[r * n + j] = static_cast<uint16_t>(M[r * n + j] ^ cert_e2_mul(f, M[c * n + j], a0));
            }
        }
    }
    return det;
}

uint32_t cert_det_e4(uint32_t* M, uint32_t n, uint8_t a0) noexcept {
    uint32_t det = 1u;
    for (uint32_t c = 0u; c < n; ++c) {
        uint32_t piv = n;
        for (uint32_t r = c; r < n; ++r) {
            if (M[r * n + c] != 0u) {
                piv = r;
                break;
            }
        }
        if (piv == n) return 0u;
        if (piv != c) {
            for (uint32_t j = c; j < n; ++j) std::swap(M[c * n + j], M[piv * n + j]);
        }
        const uint32_t pv = M[c * n + c];
        det = cert_e4_mul(det, pv, a0);
        const uint32_t ipv = cert_e4_inv(pv, a0);
        for (uint32_t r = c + 1u; r < n; ++r) {
            const uint32_t v = M[r * n + c];
            if (v == 0u) continue;
            const uint32_t f = cert_e4_mul(v, ipv, a0);
            for (uint32_t j = c + 1u; j < n; ++j) {
                M[r * n + j] ^= cert_e4_mul(f, M[c * n + j], a0);
            }
        }
    }
    return det;
}

bool cert_invert_6x6_gf8(const uint8_t in_m[36], uint8_t out_inv[36], uint8_t* out_det) noexcept {
    uint8_t aug[6][12]{};
    for (uint32_t r = 0u; r < 6u; ++r) {
        for (uint32_t c = 0u; c < 6u; ++c) aug[r][c] = in_m[r * 6u + c];
        aug[r][6u + r] = 1u;
    }
    uint8_t det = 1u;
    for (uint32_t c = 0u; c < 6u; ++c) {
        uint32_t piv = 6u;
        for (uint32_t r = c; r < 6u; ++r) {
            if (aug[r][c] != 0u) {
                piv = r;
                break;
            }
        }
        if (piv == 6u) {
            *out_det = 0u;
            return false;
        }
        if (piv != c) {
            for (uint32_t j = c; j < 12u; ++j) std::swap(aug[c][j], aug[piv][j]);
        }
        const uint8_t pv = aug[c][c];
        det = cert_gf8_mul(det, pv);
        const uint8_t ip = cert_gf8_inv(pv);
        for (uint32_t j = c; j < 12u; ++j) aug[c][j] = cert_gf8_mul(aug[c][j], ip);
        for (uint32_t r = 0u; r < 6u; ++r) {
            if (r != c && aug[r][c] != 0u) {
                const uint8_t f = aug[r][c];
                for (uint32_t j = c; j < 12u; ++j) {
                    aug[r][j] = static_cast<uint8_t>(aug[r][j] ^ cert_gf8_mul(f, aug[c][j]));
                }
            }
        }
    }
    for (uint32_t r = 0u; r < 6u; ++r) {
        for (uint32_t c = 0u; c < 6u; ++c) out_inv[r * 6u + c] = aug[r][6u + c];
    }
    *out_det = det;
    return true;
}

uint16_t cert_check_shared16_pattern(
    const lynx_clay_r6::ClayR6EnginePlan& plan,
    const uint32_t                        E[6]) noexcept {
    const uint32_t n_m = plan.n_mother;
    const uint32_t k0  = plan.k0_mother;
    bool is_e[24]{};
    int32_t e_loc[24]{};
    int32_t f_loc[24]{};
    for (uint32_t i = 0u; i < n_m; ++i) {
        e_loc[i] = -1;
        f_loc[i] = -1;
    }
    for (uint32_t i = 0u; i < 6u; ++i) {
        is_e[E[i]]  = true;
        e_loc[E[i]] = static_cast<int32_t>(i);
    }
    uint32_t FE[18]{};
    uint32_t fc = 0u;
    for (uint32_t m = 0u; m < n_m; ++m) {
        if (!is_e[m]) {
            FE[fc]   = m;
            f_loc[m] = static_cast<int32_t>(fc);
            ++fc;
        }
    }

    uint8_t VE[36]{};
    uint8_t VEi[36]{};
    uint8_t vdet = 0u;
    for (uint32_t r = 0u; r < 6u; ++r) {
        for (uint32_t c = 0u; c < 6u; ++c) {
            VE[r * 6u + c] = plan.V_sys[r][E[c]];
        }
    }
    if (!cert_invert_6x6_gf8(VE, VEi, &vdet)) return 0u;

    uint8_t R_E[6u * 18u]{};
    for (uint32_t r = 0u; r < 6u; ++r) {
        for (uint32_t c = 0u; c < k0; ++c) {
            uint8_t acc = 0u;
            for (uint32_t q = 0u; q < 6u; ++q) {
                acc = static_cast<uint8_t>(acc ^ cert_gf8_mul(VEi[r * 6u + q], plan.V_sys[q][FE[c]]));
            }
            R_E[r * k0 + c] = acc;
        }
    }

    struct MixedPairDesc {
        uint8_t el;
        uint8_t fl;
        uint8_t ze;
        uint8_t zf;
    };
    MixedPairDesc mps[72]{};
    uint32_t M = 0u;
    for (uint32_t g = 0u; g < plan.t_groups; ++g) {
        const uint32_t st = ((g & 1u) != 0u) ? 4u : 1u;
        for (uint32_t z = 0u; z < 16u; ++z) {
            const uint32_t d = (z / st) & 3u;
            for (uint32_t j = d + 1u; j < 4u; ++j) {
                const uint32_t n1 = 4u * g + j;
                const uint32_t z1 = z;
                const uint32_t n2 = 4u * g + d;
                const uint32_t z2 = z + (j - d) * st;
                if (is_e[n1] != is_e[n2]) {
                    const uint32_t en = is_e[n1] ? n1 : n2;
                    const uint32_t ze = is_e[n1] ? z1 : z2;
                    const uint32_t fn = is_e[n1] ? n2 : n1;
                    const uint32_t zf = is_e[n1] ? z2 : z1;
                    mps[M++] = {
                        static_cast<uint8_t>(e_loc[en]),
                        static_cast<uint8_t>(f_loc[fn]),
                        static_cast<uint8_t>(ze),
                        static_cast<uint8_t>(zf)};
                }
            }
        }
    }
    if (M == 0u) return static_cast<uint16_t>(vdet);

    uint8_t adj[72][72]{};
    uint8_t adj_cnt[72]{};
    int32_t disc[72]{};
    int32_t low[72]{};
    bool on_stk[72]{};
    for (uint32_t m = 0u; m < M; ++m) {
        disc[m] = -1;
        low[m]  = -1;
        for (uint32_t l = 0u; l < M; ++l) {
            if (mps[m].ze == mps[l].zf &&
                R_E[static_cast<uint32_t>(mps[m].el) * k0 + static_cast<uint32_t>(mps[l].fl)] != 0u) {
                adj[m][adj_cnt[m]++] = static_cast<uint8_t>(l);
            }
        }
    }

    uint8_t stk[72]{};
    uint8_t call_u[72]{};
    uint8_t call_ei[72]{};
    uint32_t stk_top  = 0u;
    uint32_t call_top = 0u;
    int32_t timer     = 0;
    const uint8_t a0  = plan.a0_6;
    const uint8_t ia0 = plan.inv_a0_6;
    const uint16_t z_inv = static_cast<uint16_t>(1u | static_cast<uint16_t>(static_cast<uint16_t>(ia0) << 8u));
    uint16_t total_det = static_cast<uint16_t>(vdet);
    uint16_t scc_mat[72u * 72u]{};

    for (uint32_t root = 0u; root < M; ++root) {
        if (disc[root] >= 0) continue;
        disc[root] = timer;
        low[root]  = timer++;
        stk[stk_top++] = static_cast<uint8_t>(root);
        on_stk[root]   = true;
        call_u[0]      = static_cast<uint8_t>(root);
        call_ei[0]     = 0u;
        call_top       = 1u;
        while (call_top > 0u) {
            const uint32_t u  = call_u[call_top - 1u];
            const uint32_t ei = call_ei[call_top - 1u];
            if (ei < adj_cnt[u]) {
                call_ei[call_top - 1u] = static_cast<uint8_t>(ei + 1u);
                const uint32_t v = adj[u][ei];
                if (disc[v] < 0) {
                    disc[v] = timer;
                    low[v]  = timer++;
                    stk[stk_top++]    = static_cast<uint8_t>(v);
                    on_stk[v]         = true;
                    call_u[call_top]  = static_cast<uint8_t>(v);
                    call_ei[call_top] = 0u;
                    ++call_top;
                } else if (on_stk[v] && disc[v] < low[u]) {
                    low[u] = disc[v];
                }
            } else {
                --call_top;
                if (call_top > 0u) {
                    const uint32_t p_u = call_u[call_top - 1u];
                    if (low[u] < low[p_u]) low[p_u] = low[u];
                }
                if (low[u] == disc[u]) {
                    uint8_t vars[72]{};
                    uint32_t cnt = 0u;
                    for (;;) {
                        const uint8_t w = stk[--stk_top];
                        on_stk[w] = false;
                        vars[cnt++] = w;
                        if (w == u) break;
                    }
                    if (cnt > 1u) {
                        for (uint32_t i = 0u; i < cnt * cnt; ++i) scc_mat[i] = 0u;
                        for (uint32_t i = 0u; i < cnt; ++i) scc_mat[i * cnt + i] = 1u;
                        for (uint32_t i = 0u; i < cnt; ++i) {
                            const uint32_t m_i = vars[i];
                            for (uint32_t j = 0u; j < cnt; ++j) {
                                const uint32_t l_j = vars[j];
                                if (mps[m_i].ze == mps[l_j].zf) {
                                    const uint8_t rc = R_E[static_cast<uint32_t>(mps[m_i].el) * k0 +
                                                           static_cast<uint32_t>(mps[l_j].fl)];
                                    if (rc != 0u) {
                                        scc_mat[i * cnt + j] = static_cast<uint16_t>(
                                            scc_mat[i * cnt + j] ^ cert_e2_mul(static_cast<uint16_t>(rc), z_inv, a0));
                                    }
                                }
                            }
                        }
                        const uint16_t sd = cert_det_e2(scc_mat, cnt, a0);
                        if (sd == 0u) return 0u;
                        total_det = cert_e2_mul(total_det, sd, a0);
                    }
                }
            }
        }
    }
    return total_det;
}

/*
 * Exact Zariski / exterior-square determinant for FLAT64_R6 operator
 * L(X) = X + z * B * X^T over E_d (d in {2, 4}):
 *   det_{E_d}(L) = det_{E_d}(I_{gE} + z B) * det_{E_d}(I_{C(gE,2)} + z^2 (\wedge^2 B)).
 */
bool cert_check_flat64_pattern_vsys(
    const uint8_t  V_sys[6][30],
    uint32_t       k,
    uint32_t       deg,
    uint8_t        a0_6,
    uint8_t        a0_4,
    const uint32_t E[6],
    uint32_t*      out_d6,
    uint32_t*      out_d4) noexcept {
    uint8_t VE[36]{};
    uint8_t VEi[36]{};
    uint8_t vdet = 0u;
    for (uint32_t r = 0u; r < 6u; ++r) {
        for (uint32_t c = 0u; c < 6u; ++c) VE[r * 6u + c] = V_sys[r][E[c]];
    }
    if (!cert_invert_6x6_gf8(VE, VEi, &vdet)) return false;

    uint32_t dets[2] = {vdet, vdet};
    for (uint32_t ci = 0u; ci < 2u; ++ci) {
        const uint32_t a = (ci == 0u) ? 6u : 4u;
        const uint8_t a0 = (ci == 0u) ? a0_6 : a0_4;
        uint32_t act[6]{};
        uint32_t gE = 0u;
        for (uint32_t g = 0u; g < a; ++g) {
            bool has = false;
            for (uint32_t e = 0u; e < 6u; ++e) {
                if (E[e] < k && (E[e] % a) == g) has = true;
            }
            if (has) act[gE++] = g;
        }
        if (gE == 0u) continue;

        uint8_t B[6][6]{};
        for (uint32_t gi = 0u; gi < gE; ++gi) {
            const uint32_t g = act[gi];
            for (uint32_t pi = 0u; pi < gE; ++pi) {
                const uint32_t p_col = act[pi];
                uint8_t acc = 0u;
                for (uint32_t e = 0u; e < 6u; ++e) {
                    if (E[e] < k && (E[e] % a) == g) acc = static_cast<uint8_t>(acc ^ VEi[e * 6u + p_col]);
                }
                B[gi][pi] = acc;
            }
        }

        uint8_t pr_i[15]{};
        uint8_t pr_j[15]{};
        uint32_t np = 0u;
        for (uint32_t i = 0u; i < gE; ++i) {
            for (uint32_t j = i + 1u; j < gE; ++j) {
                pr_i[np] = static_cast<uint8_t>(i);
                pr_j[np] = static_cast<uint8_t>(j);
                ++np;
            }
        }

        if (deg == 2u) {
            uint16_t M1[36]{};
            for (uint32_t i = 0u; i < gE; ++i) {
                M1[i * gE + i] = 1u;
                for (uint32_t j = 0u; j < gE; ++j) {
                    M1[i * gE + j] = static_cast<uint16_t>(
                        M1[i * gE + j] ^ static_cast<uint16_t>(static_cast<uint16_t>(B[i][j]) << 8u));
                }
            }
            const uint16_t d1 = cert_det_e2(M1, gE, a0);
            if (d1 == 0u) return false;
            uint16_t d2 = 1u;
            if (np > 0u) {
                uint16_t M2[225]{};
                for (uint32_t r = 0u; r < np; ++r) {
                    M2[r * np + r] = 1u;
                    const uint32_t i = pr_i[r];
                    const uint32_t j = pr_j[r];
                    for (uint32_t c = 0u; c < np; ++c) {
                        const uint32_t p_a = pr_i[c];
                        const uint32_t q_b = pr_j[c];
                        const uint8_t minor2 = static_cast<uint8_t>(
                            cert_gf8_mul(B[i][p_a], B[j][q_b]) ^
                            cert_gf8_mul(B[i][q_b], B[j][p_a]));
                        if (minor2 != 0u) {
                            const uint16_t z2_scaled = static_cast<uint16_t>(
                                static_cast<uint16_t>(cert_gf8_mul(minor2, a0)) |
                                static_cast<uint16_t>(static_cast<uint16_t>(minor2) << 8u));
                            M2[r * np + c] = static_cast<uint16_t>(M2[r * np + c] ^ z2_scaled);
                        }
                    }
                }
                d2 = cert_det_e2(M2, np, a0);
                if (d2 == 0u) return false;
            }
            dets[ci] = cert_e2_mul(static_cast<uint16_t>(vdet), cert_e2_mul(d1, d2, a0), a0);
        } else {
            uint32_t M1[36]{};
            for (uint32_t i = 0u; i < gE; ++i) {
                M1[i * gE + i] = 1u;
                for (uint32_t j = 0u; j < gE; ++j) {
                    M1[i * gE + j] ^= (static_cast<uint32_t>(B[i][j]) << 8u);
                }
            }
            const uint32_t d1 = cert_det_e4(M1, gE, a0);
            if (d1 == 0u) return false;
            uint32_t d2 = 1u;
            if (np > 0u) {
                uint32_t M2[225]{};
                for (uint32_t r = 0u; r < np; ++r) {
                    M2[r * np + r] = 1u;
                    const uint32_t i = pr_i[r];
                    const uint32_t j = pr_j[r];
                    for (uint32_t c = 0u; c < np; ++c) {
                        const uint32_t p_a = pr_i[c];
                        const uint32_t q_b = pr_j[c];
                        const uint8_t minor2 = static_cast<uint8_t>(
                            cert_gf8_mul(B[i][p_a], B[j][q_b]) ^
                            cert_gf8_mul(B[i][q_b], B[j][p_a]));
                        if (minor2 != 0u) {
                            M2[r * np + c] ^= (static_cast<uint32_t>(minor2) << 16u);
                        }
                    }
                }
                d2 = cert_det_e4(M2, np, a0);
                if (d2 == 0u) return false;
            }
            dets[ci] = cert_e4_mul(static_cast<uint32_t>(vdet), cert_e4_mul(d1, d2, a0), a0);
        }
    }
    *out_d6 = dets[0];
    *out_d4 = dets[1];
    return true;
}

void test_exhaustive_all_mothers_mds_certificate() {
    /*
     * Negative control lock on fast exterior-square determinant:
     * Naive Cauchy outer G on 16+6 with E_2 (a0 = 0x20) at E = {0, 5, 9, 13, 18, 19}
     * MUST be rejected as singular (rank < 72).
     */
    {
        uint8_t V_cau[6][30]{};
        for (uint32_t p = 0u; p < 6u; ++p) {
            for (uint32_t j = 0u; j < 16u; ++j) {
                V_cau[p][j] = gf256_inv_oracle(static_cast<uint8_t>((16u + p) ^ j));
            }
            V_cau[p][16u + p] = 1u;
        }
        const uint32_t E_bad[6] = {0u, 5u, 9u, 13u, 18u, 19u};
        uint32_t d6 = 0u;
        uint32_t d4 = 0u;
        REQUIRE(!cert_check_flat64_pattern_vsys(V_cau, 16u, 2u, 0x20u, 0x20u, E_bad, &d6, &d4));
    }
    /*
     * Helper: End-to-end public-API encode + poisoned lynx_plan_repair / lynx_repair_from_slices
     * AND direct engine nullptr-poisoned clay_r6_engine_decode_mt payload recovery check!
     */
    auto verify_end_to_end_payload_recovery = [](LynxProfile prof, uint32_t k, const uint32_t* erased, uint32_t e_cnt) {
        const uint64_t sb_u64 = 4096u;
        const std::size_t sb = static_cast<std::size_t>(sb_u64);
        const lynx_config_t cfg = (prof == LYNX_PROFILE_SHARED16_R6)
                                      ? lynx::make_shared16_r6_config(k, sb_u64)
                                      : lynx::make_flat64_r6_config(k, sb_u64);
        const uint32_t n = k + 6u;
        lynx_info_t info = lynx::zero_init<lynx_info_t>();
        REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS);
        AlignedMem plan_mem(static_cast<std::size_t>(info.plan_bytes));
        LynxPlan* plan = nullptr;
        REQUIRE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, plan_mem.ptr, plan_mem.size, &plan) == LYNX_SUCCESS);

        XorShift64 rng(UINT64_C(0xC0DEC74F00000000) ^ (static_cast<uint64_t>(prof) << 16u) ^ (k * 257u + erased[0]));
        std::vector<AlignedMem> ref(n);
        std::vector<lynx_ro_t> d_ro(k);
        std::vector<lynx_rw_t> p_rw(6u);
        for (uint32_t i = 0u; i < n; ++i) {
            ref[i].reset(sb);
            if (i < k) {
                rng.fill(ref[i].ptr, sb);
                d_ro[i] = {ref[i].ptr, sb};
            } else {
                p_rw[i - k] = {ref[i].ptr, sb};
            }
        }
        lynx_need_t eneed = lynx::zero_init<lynx_need_t>();
        REQUIRE(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, n, &eneed) == LYNX_SUCCESS);
        AlignedMem ews(eneed.workspace_bytes);
        lynx_in_t ein = lynx::zero_init<lynx_in_t>();
        ein.space = LYNX_EXACT_SLOTS; ein.buffers = d_ro.data(); ein.count = k;
        lynx_out_t eout = lynx::zero_init<lynx_out_t>();
        eout.buffers = p_rw.data(); eout.count = 6u;
        lynx_exec_t eex = lynx::zero_init<lynx_exec_t>();
        eex.workers = 1u; eex.workspace = {ews.ptr, ews.size};
        REQUIRE(lynx_encode(plan, &ein, &eout, &eex) == LYNX_SUCCESS);

        /* 1. Public-API lynx_plan_repair + lynx_repair_from_slices */
        lynx_repair_request_t req = lynx::zero_init<lynx_repair_request_t>();
        req.objective = LYNX_MIN_BYTES;
        req.trust     = LYNX_TRUST_INPUTS;
        req.route     = LYNX_DIRECT;
        for (uint32_t i = 0u; i < e_cnt; ++i) {
            const uint32_t nd = erased[i];
            req.unavailable.words[nd >> 6u] |= (1ULL << (nd & 63u));
            req.wanted.words[nd >> 6u]      |= (1ULL << (nd & 63u));
        }
        lynx_build_t b = lynx::zero_init<lynx_build_t>();
        b.mode = LYNX_BOUND;
        REQUIRE(lynx_plan_repair(plan, &req, nullptr, &b) == LYNX_SUCCESS);
        AlignedMem sc(b.scratch_bytes ? b.scratch_bytes : 64u);
        b.mode = LYNX_MEASURE; b.scratch = {sc.ptr, b.scratch_bytes};
        REQUIRE(lynx_plan_repair(plan, &req, nullptr, &b) == LYNX_SUCCESS);
        AlignedMem st_mem(b.storage_bytes);
        b.mode = LYNX_BUILD; b.storage = {st_mem.ptr, b.storage_bytes};
        REQUIRE(lynx_plan_repair(plan, &req, nullptr, &b) == LYNX_SUCCESS);
        lynx_io_plan_t* sched = b.plan;
        REQUIRE(sched != nullptr);

        lynx_io_info_t io = lynx::zero_init<lynx_io_info_t>();
        REQUIRE(lynx_io_plan_info(sched, &io) == LYNX_SUCCESS);
        REQUIRE(io.output_count == e_cnt);
        std::vector<lynx_ro_t> s_ro(io.source_count);
        for (std::size_t s = 0u; s < io.source_count; ++s) {
            const lynx_source_t& src = io.sources[s];
            for (uint32_t i = 0u; i < e_cnt; ++i) REQUIRE(src.node != erased[i]);
            REQUIRE(src.off + src.len <= sb_u64);
            s_ro[s] = {ref[src.node].ptr + src.off, static_cast<std::size_t>(src.len)};
        }
        std::vector<AlignedMem> out_bufs(e_cnt);
        std::vector<lynx_rw_t> out_rw(e_cnt);
        for (uint32_t i = 0u; i < e_cnt; ++i) {
            out_bufs[i].reset(sb);
            std::memset(out_bufs[i].ptr, 0xEE, sb);
            out_rw[i] = {out_bufs[i].ptr, sb};
        }
        lynx_need_t rneed = lynx::zero_init<lynx_need_t>();
        REQUIRE(lynx_requirements(plan, LYNX_OP_REPAIR, sched, nullptr, 1u, io.source_count + e_cnt, &rneed) == LYNX_SUCCESS);
        AlignedMem rws(rneed.workspace_bytes ? rneed.workspace_bytes : 64u);
        lynx_in_t rin = lynx::zero_init<lynx_in_t>();
        rin.space = LYNX_SOURCE_SLOTS; rin.buffers = s_ro.data(); rin.count = s_ro.size(); rin.binding = &io.binding_hash;
        lynx_out_t rout = lynx::zero_init<lynx_out_t>();
        rout.buffers = out_rw.data(); rout.count = e_cnt;
        lynx_exec_t rex = lynx::zero_init<lynx_exec_t>();
        rex.workers = 1u; rex.workspace = {rws.ptr, rws.size};
        REQUIRE(lynx_repair_from_slices(plan, sched, &rin, &rout, &rex) == LYNX_SUCCESS);
        for (uint32_t i = 0u; i < e_cnt; ++i) {
            const uint32_t target_nd = io.outputs[i].node;
            REQUIRE(std::memcmp(out_bufs[i].ptr, ref[target_nd].ptr, sb) == 0);
        }
        lynx_io_plan_destroy(sched);

        /* 2. Direct engine nullptr-poisoned clay_r6_engine_decode_mt */
        lynx_clay_r6::ClayR6EnginePlan reng{};
        REQUIRE(lynx_clay_r6::clay_r6_engine_init(&cfg, LYNX_ISA_AUTO, info.wire_hash, &reng) == LYNX_SUCCESS);
        const std::size_t dws_b = lynx_clay_r6::clay_r6_engine_workspace_bytes(
            &reng, lynx_clay_r6::CLAY_R6_OP_DECODE, e_cnt, 1u);
        AlignedMem dws(dws_b ? dws_b : 64u);
        const uint8_t* surv[30]{};
        for (uint32_t i = 0u; i < n; ++i) surv[i] = ref[i].ptr;
        uint8_t* rec_ptrs[6]{};
        for (uint32_t i = 0u; i < e_cnt; ++i) {
            surv[erased[i]] = nullptr;
            std::memset(out_bufs[i].ptr, 0xDD, sb);
            rec_ptrs[i] = out_bufs[i].ptr;
        }
        REQUIRE(lynx_clay_r6::clay_r6_engine_decode_mt(&reng, erased, e_cnt, surv, rec_ptrs, nullptr, dws.ptr, dws.size) == LYNX_SUCCESS);
        for (uint32_t i = 0u; i < e_cnt; ++i) {
            REQUIRE(std::memcmp(rec_ptrs[i], ref[erased[i]].ptr, sb) == 0);
        }
        lynx_plan_destroy(plan);
    };

    /*
     * Negative controls C & D + real-payload 6-loss & 5-loss recovery locks on ASR-RS (k > 10):
     *   - Control C (SHARED16 18+6): naive a0 = 0x20 is singular at {0,3,5,13,18,22} and {3,7,10,13,17,20},
     *     whereas production a0 = 0x2B (inv = 0x4A) is nonsingular and recovers bit-for-bit on real payloads.
     *   - Control D (FLAT64 k=11..16): naive (0x20, 0x23) is singular at 16+6 {0,5,9,10,14,20}, and
     *     (0x20, 0x27) is singular across 11 intermediate-width k=12..15 supports, whereas production
     *     (0x2B, 0x60) (inv = 0x4A, 0x24) is nonsingular across ALL 225,709 supports and recovers
     *     bit-for-bit on all 11 6-erasure supports + both 5-erasure implicit-completion cases!
     */
    {
        const lynx_config_t cfg18 = lynx::make_shared16_r6_config(18u, 32768u);
        lynx_info_t info18 = lynx::zero_init<lynx_info_t>();
        REQUIRE(lynx_describe(&cfg18, nullptr, LYNX_ISA_AUTO, &info18) == LYNX_SUCCESS);
        lynx_clay_r6::ClayR6EnginePlan ep18{};
        REQUIRE(lynx_clay_r6::clay_r6_engine_init(&cfg18, LYNX_ISA_AUTO, info18.wire_hash, &ep18) == LYNX_SUCCESS);
        REQUIRE(ep18.a0_6 == 0x2Bu && ep18.inv_a0_6 == 0x4Au);
        const uint32_t E_sh_cols[2][6] = {
            {0u, 3u, 5u, 13u, 18u, 22u},
            {3u, 7u, 10u, 13u, 17u, 20u},
        };
        lynx_clay_r6::ClayR6EnginePlan ep18_bad = ep18;
        ep18_bad.a0_6 = 0x20u;
        ep18_bad.inv_a0_6 = cert_gf8_inv(0x20u);
        REQUIRE(ep18_bad.inv_a0_6 == 0x6Cu);
        for (const auto& E_sh : E_sh_cols) {
            REQUIRE(cert_check_shared16_pattern(ep18, E_sh) != 0u);
            REQUIRE(cert_check_shared16_pattern(ep18_bad, E_sh) == 0u);
            verify_end_to_end_payload_recovery(static_cast<LynxProfile>(LYNX_PROFILE_SHARED16_R6), 18u, E_sh, 6u);
        }

        const lynx_config_t cfg16 = lynx::make_flat64_r6_config(16u, 32768u);
        lynx_info_t info16 = lynx::zero_init<lynx_info_t>();
        REQUIRE(lynx_describe(&cfg16, nullptr, LYNX_ISA_AUTO, &info16) == LYNX_SUCCESS);
        lynx_clay_r6::ClayR6EnginePlan ep16{};
        REQUIRE(lynx_clay_r6::clay_r6_engine_init(&cfg16, LYNX_ISA_AUTO, info16.wire_hash, &ep16) == LYNX_SUCCESS);
        REQUIRE(ep16.a0_6 == 0x2Bu && ep16.a0_4 == 0x60u);
        REQUIRE(ep16.inv_a0_6 == 0x4Au && ep16.inv_a0_4 == 0x24u);
        const uint32_t E_fl_col[6] = {0u, 5u, 9u, 10u, 14u, 20u};
        uint32_t d6 = 0u, d4 = 0u;
        REQUIRE(cert_check_flat64_pattern_vsys(ep16.V_sys, 16u, 2u, 0x2Bu, 0x60u, E_fl_col, &d6, &d4));
        REQUIRE(!cert_check_flat64_pattern_vsys(ep16.V_sys, 16u, 2u, 0x20u, 0x23u, E_fl_col, &d6, &d4));
        verify_end_to_end_payload_recovery(static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6), 16u, E_fl_col, 6u);

        /* All 11 R3-B1 intermediate-width k=12..15 6-erasure counterexamples: */
        struct Flat64RegCase { uint32_t k; uint32_t E[6]; };
        const Flat64RegCase kR3B1SixLoss[11] = {
            {12u, {3u, 4u, 5u, 6u, 7u, 12u}},
            {13u, {0u, 2u, 3u, 11u, 14u, 18u}},
            {13u, {2u, 5u, 10u, 12u, 15u, 16u}},
            {13u, {3u, 8u, 9u, 11u, 13u, 14u}},
            {14u, {0u, 2u, 3u, 4u, 8u, 18u}},
            {14u, {1u, 4u, 5u, 9u, 12u, 18u}},
            {14u, {1u, 4u, 8u, 9u, 12u, 13u}},
            {14u, {5u, 7u, 10u, 14u, 17u, 19u}},
            {15u, {0u, 4u, 6u, 9u, 11u, 14u}},
            {15u, {2u, 3u, 4u, 6u, 11u, 16u}},
            {15u, {3u, 6u, 11u, 13u, 18u, 19u}},
        };
        for (const auto& tc : kR3B1SixLoss) {
            const lynx_config_t kcfg = lynx::make_flat64_r6_config(tc.k, 32768u);
            lynx_info_t kinfo = lynx::zero_init<lynx_info_t>();
            REQUIRE(lynx_describe(&kcfg, nullptr, LYNX_ISA_AUTO, &kinfo) == LYNX_SUCCESS);
            lynx_clay_r6::ClayR6EnginePlan kep{};
            REQUIRE(lynx_clay_r6::clay_r6_engine_init(&kcfg, LYNX_ISA_AUTO, kinfo.wire_hash, &kep) == LYNX_SUCCESS);
            REQUIRE(kep.a0_6 == 0x2Bu && kep.a0_4 == 0x60u);
            REQUIRE(!cert_check_flat64_pattern_vsys(kep.V_sys, tc.k, 2u, 0x20u, 0x27u, tc.E, &d6, &d4));
            REQUIRE(cert_check_flat64_pattern_vsys(kep.V_sys, tc.k, 2u, 0x2Bu, 0x60u, tc.E, &d6, &d4));
            verify_end_to_end_payload_recovery(static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6), tc.k, tc.E, 6u);
        }

        /* Both R3-B2 5-erasure implicit-completion cases: */
        const uint32_t kFive13[5] = {0u, 2u, 3u, 11u, 14u};
        const uint32_t kFive14[5] = {5u, 7u, 10u, 14u, 17u};
        verify_end_to_end_payload_recovery(static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6), 13u, kFive13, 5u);
        verify_end_to_end_payload_recovery(static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6), 14u, kFive14, 5u);
    }

    struct MotherSpec {
        const char* label;
        LynxProfile profile;
        uint32_t    k;
        uint32_t    n;
        std::size_t expected_patterns;
    };
    const MotherSpec specs[6] = {
        {"SHARED16_10p6_N16", static_cast<LynxProfile>(LYNX_PROFILE_SHARED16_R6), 10u, 16u,   8008u},
        {"SHARED16_14p6_N20", static_cast<LynxProfile>(LYNX_PROFILE_SHARED16_R6), 14u, 20u,  38760u},
        {"SHARED16_18p6_N24", static_cast<LynxProfile>(LYNX_PROFILE_SHARED16_R6), 18u, 24u, 134596u},
        {"FLAT64_10p6_N16",   static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6),   10u, 16u,   8008u},
        {"FLAT64_16p6_N22",   static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6),   16u, 22u,  74613u},
        {"FLAT64_24p6_N30",   static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6),   24u, 30u, 593775u},
    };

    lynx_internal::integrity::Sha256Ctx global_sha{};
    lynx_internal::integrity::sha256_init(&global_sha);

    const unsigned hw = std::thread::hardware_concurrency();
    const uint32_t nth = (hw == 0u) ? 4u : ((hw > 8u) ? 8u : hw);
    std::size_t grand_total = 0u;
    std::size_t wide_841744 = 0u;

    for (uint32_t si = 0u; si < 6u; ++si) {
        const MotherSpec& sp = specs[si];
        const lynx_config_t cfg = (sp.profile == LYNX_PROFILE_SHARED16_R6)
                                      ? lynx::make_shared16_r6_config(sp.k, 32768u)
                                      : lynx::make_flat64_r6_config(sp.k, 32768u);
        lynx_info_t info = lynx::zero_init<lynx_info_t>();
        REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS);
        lynx_clay_r6::ClayR6EnginePlan eplan{};
        REQUIRE(lynx_clay_r6::clay_r6_engine_init(&cfg, LYNX_ISA_AUTO, info.wire_hash, &eplan) == LYNX_SUCCESS);
        REQUIRE(eplan.n == sp.n && eplan.n_mother == sp.n && eplan.k0_mother == sp.k);

        std::vector<uint32_t> pats;
        pats.reserve(sp.expected_patterns * 6u);
        for (uint32_t e0 = 0u; e0 + 5u < sp.n; ++e0) {
            for (uint32_t e1 = e0 + 1u; e1 + 4u < sp.n; ++e1) {
                for (uint32_t e2 = e1 + 1u; e2 + 3u < sp.n; ++e2) {
                    for (uint32_t e3 = e2 + 1u; e3 + 2u < sp.n; ++e3) {
                        for (uint32_t e4 = e3 + 1u; e4 + 1u < sp.n; ++e4) {
                            for (uint32_t e5 = e4 + 1u; e5 < sp.n; ++e5) {
                                pats.push_back(e0);
                                pats.push_back(e1);
                                pats.push_back(e2);
                                pats.push_back(e3);
                                pats.push_back(e4);
                                pats.push_back(e5);
                            }
                        }
                    }
                }
            }
        }
        const std::size_t total = pats.size() / 6u;
        REQUIRE(total == sp.expected_patterns);

        std::vector<uint64_t> witnesses(total, 0ULL);
        std::atomic<bool> all_ok{true};
        std::vector<std::thread> workers;
        workers.reserve(nth);
        for (uint32_t tid = 0u; tid < nth; ++tid) {
            workers.emplace_back([&, tid]() {
                const std::size_t b = (static_cast<std::size_t>(tid) * total) / nth;
                const std::size_t e = (static_cast<std::size_t>(tid + 1u) * total) / nth;
                for (std::size_t idx = b; idx < e; ++idx) {
                    const uint32_t* E_ptr = &pats[idx * 6u];
                    if (sp.profile == LYNX_PROFILE_SHARED16_R6) {
                        const uint16_t d = cert_check_shared16_pattern(eplan, E_ptr);
                        if (d == 0u) {
                            all_ok.store(false, std::memory_order_relaxed);
                            return;
                        }
                        witnesses[idx] = static_cast<uint64_t>(d);
                    } else {
                        uint32_t d6 = 0u;
                        uint32_t d4 = 0u;
                        if (!cert_check_flat64_pattern_vsys(
                                eplan.V_sys, eplan.k, eplan.symbol_bytes,
                                eplan.a0_6, eplan.a0_4, E_ptr, &d6, &d4) ||
                            d6 == 0u || d4 == 0u) {
                            all_ok.store(false, std::memory_order_relaxed);
                            return;
                        }
                        witnesses[idx] = (static_cast<uint64_t>(d6) << 32u) | static_cast<uint64_t>(d4);
                    }
                }
            });
        }
        for (auto& th : workers) th.join();
        REQUIRE(all_ok.load(std::memory_order_relaxed));

        lynx_internal::integrity::Sha256Ctx m_sha{};
        lynx_internal::integrity::sha256_init(&m_sha);
        for (std::size_t idx = 0u; idx < total; ++idx) {
            const uint32_t* E_ptr = &pats[idx * 6u];
            uint8_t rec[16];
            rec[0] = static_cast<uint8_t>(si);
            for (uint32_t j = 0u; j < 6u; ++j) rec[1u + j] = static_cast<uint8_t>(E_ptr[j]);
            rec[7] = static_cast<uint8_t>(eplan.symbol_bytes);
            const uint64_t w = witnesses[idx];
            for (uint32_t b_i = 0u; b_i < 8u; ++b_i) {
                rec[8u + b_i] = static_cast<uint8_t>((w >> (8u * b_i)) & 0xFFu);
            }
            lynx_internal::integrity::sha256_update(&m_sha, rec, sizeof(rec));
            lynx_internal::integrity::sha256_update(&global_sha, rec, sizeof(rec));
        }
        uint8_t md[32]{};
        lynx_internal::integrity::sha256_final(&m_sha, md);
        std::printf("  [MDS-CERT] %-18s : %7zu / %7zu full-rank | sha256=",
                    sp.label, total, total);
        for (uint32_t b_i = 0u; b_i < 16u; ++b_i) std::printf("%02x", md[b_i]);
        std::printf("...\n");

        grand_total += total;
        if (si == 1u || si == 2u || si == 4u || si == 5u) {
            wide_841744 += total;
        }
    }

    REQUIRE(wide_841744 == 841744u);
    REQUIRE(grand_total == 857760u);

    uint8_t gmd[32]{};
    lynx_internal::integrity::sha256_final(&global_sha, gmd);
    char ghex[65]{};
    for (uint32_t b_i = 0u; b_i < 32u; ++b_i) {
        std::snprintf(&ghex[2u * b_i], 3u, "%02x", gmd[b_i]);
    }
    static constexpr const char* kExpectedGlobalMdsCertSha256 =
        "80e0033c969e65e19d3ba1e3bbd2c6dcc7256da8643ee93b87c2101c22ef6a82";
    std::printf("  [MDS-CERT] ALL 6 MOTHERS VERIFIED (%zu total, %zu wide >10+6) | cert_sha256=%s\n",
                grand_total, wide_841744, ghex);
    REQUIRE(std::strcmp(ghex, kExpectedGlobalMdsCertSha256) == 0);

    /*
     * R3-B2: Exhaustive all-width FLAT64_R6 k = 6..16 certification (244,365 / 244,365 patterns,
     * including all 225,709 / 225,709 ASR-RS k = 11..16 patterns with 0 singular supports).
     */
    lynx_internal::integrity::Sha256Ctx allw_sha{};
    lynx_internal::integrity::sha256_init(&allw_sha);
    std::size_t allw_total = 0u;
    std::size_t allw_11_16 = 0u;
    const std::size_t kExpectedFlat64ByK[11] = {
        924u, 1716u, 3003u, 5005u, 8008u, 12376u, 18564u, 27132u, 38760u, 54264u, 74613u
    };
    for (uint32_t k = 6u; k <= 16u; ++k) {
        const uint32_t n = k + 6u;
        const lynx_config_t cfg = lynx::make_flat64_r6_config(k, 32768u);
        lynx_info_t info = lynx::zero_init<lynx_info_t>();
        REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS);
        lynx_clay_r6::ClayR6EnginePlan eplan{};
        REQUIRE(lynx_clay_r6::clay_r6_engine_init(&cfg, LYNX_ISA_AUTO, info.wire_hash, &eplan) == LYNX_SUCCESS);

        std::vector<uint32_t> pats;
        pats.reserve(kExpectedFlat64ByK[k - 6u] * 6u);
        for (uint32_t e0 = 0u; e0 + 5u < n; ++e0)
        for (uint32_t e1 = e0 + 1u; e1 + 4u < n; ++e1)
        for (uint32_t e2 = e1 + 1u; e2 + 3u < n; ++e2)
        for (uint32_t e3 = e2 + 1u; e3 + 2u < n; ++e3)
        for (uint32_t e4 = e3 + 1u; e4 + 1u < n; ++e4)
        for (uint32_t e5 = e4 + 1u; e5 < n; ++e5) {
            pats.push_back(e0); pats.push_back(e1); pats.push_back(e2);
            pats.push_back(e3); pats.push_back(e4); pats.push_back(e5);
        }
        const std::size_t total = pats.size() / 6u;
        REQUIRE(total == kExpectedFlat64ByK[k - 6u]);

        std::vector<uint64_t> witnesses(total, 0ULL);
        std::atomic<bool> all_ok{true};
        std::vector<std::thread> workers;
        workers.reserve(nth);
        for (uint32_t tid = 0u; tid < nth; ++tid) {
            workers.emplace_back([&, tid]() {
                const std::size_t b = (static_cast<std::size_t>(tid) * total) / nth;
                const std::size_t e = (static_cast<std::size_t>(tid + 1u) * total) / nth;
                for (std::size_t idx = b; idx < e; ++idx) {
                    const uint32_t* E_ptr = &pats[idx * 6u];
                    uint32_t d6 = 0u, d4 = 0u;
                    if (!cert_check_flat64_pattern_vsys(
                            eplan.V_sys, eplan.k, eplan.symbol_bytes,
                            eplan.a0_6, eplan.a0_4, E_ptr, &d6, &d4) ||
                        d6 == 0u || d4 == 0u) {
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                    witnesses[idx] = (static_cast<uint64_t>(d6) << 32u) | static_cast<uint64_t>(d4);
                }
            });
        }
        for (auto& th : workers) th.join();
        REQUIRE(all_ok.load(std::memory_order_relaxed));

        for (std::size_t idx = 0u; idx < total; ++idx) {
            const uint32_t* E_ptr = &pats[idx * 6u];
            uint8_t rec[16];
            rec[0] = static_cast<uint8_t>(k);
            for (uint32_t j = 0u; j < 6u; ++j) rec[1u + j] = static_cast<uint8_t>(E_ptr[j]);
            rec[7] = static_cast<uint8_t>(eplan.symbol_bytes);
            const uint64_t w = witnesses[idx];
            for (uint32_t b_i = 0u; b_i < 8u; ++b_i) {
                rec[8u + b_i] = static_cast<uint8_t>((w >> (8u * b_i)) & 0xFFu);
            }
            lynx_internal::integrity::sha256_update(&allw_sha, rec, sizeof(rec));
        }
        allw_total += total;
        if (k >= 11u) allw_11_16 += total;
    }
    REQUIRE(allw_11_16 == 225709u);
    REQUIRE(allw_total == 244365u);

    uint8_t amd[32]{};
    lynx_internal::integrity::sha256_final(&allw_sha, amd);
    char ahex[65]{};
    for (uint32_t b_i = 0u; b_i < 32u; ++b_i) {
        std::snprintf(&ahex[2u * b_i], 3u, "%02x", amd[b_i]);
    }
    static constexpr const char* kExpectedAllWidthFlat64CertSha256 =
        "19b8c31bfdd7be0f9237df10432ddfbf490cf1d7d8966b262781ecee56a7dcff";
    std::printf("  [MDS-CERT] FLAT64 ALL-WIDTH k=6..16 VERIFIED (%zu total, %zu k=11..16) | cert_sha256=%s\n",
                allw_total, allw_11_16, ahex);
    REQUIRE(std::strcmp(ahex, kExpectedAllWidthFlat64CertSha256) == 0);
}


void test_flat64_rep2_fused_and_e2_edge_kats() {
    XorShift64 rng(UINT64_C(0xF1A76421055E2BAD));
    const LynxCpuIsa isas[] = {
        LYNX_ISA_SCALAR,
        LYNX_ISA_SSSE3,
        LYNX_ISA_AVX2,
        LYNX_ISA_AVX2_GFNI,
        LYNX_ISA_AVX512,
        LYNX_ISA_AVX512_GFNI,
        LYNX_ISA_NEON
    };

    /* A. All 5 XOR-symmetric pairs {0,1}..{8,9}, non-pair E_2 {0,2}, and mixed fallback {0,6}
     * at NT-active S=32768 and non-4K S=4608 across ALL supported ISAs, aligned + unaligned (+1B),
     * partial wanted ({f1} / {f2} via public API discard buffers), and 8T cached MT! */
    const uint32_t pairs10[7][2] = {
        {0u, 1u}, {2u, 3u}, {4u, 5u}, {6u, 7u}, {8u, 9u}, {0u, 2u}, {0u, 6u}
    };
    const std::size_t sizes10[2] = {4608u, 32768u};
    for (std::size_t si = 0u; si < 2u; ++si) {
        const std::size_t sb = sizes10[si];
        const lynx_config_t cfg = lynx::make_flat64_r6_config(10u, sb);
        lynx_info_t info = lynx::zero_init<lynx_info_t>();
        REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_SCALAR, &info) == LYNX_SUCCESS);
        AlignedMem pm_sc(static_cast<std::size_t>(info.plan_bytes));
        LynxPlan* plan_sc = nullptr;
        REQUIRE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_SCALAR, pm_sc.ptr, pm_sc.size, &plan_sc) == LYNX_SUCCESS);

        std::vector<AlignedMem> sh(16u);
        std::vector<lynx_ro_t> dro(10u);
        lynx_rw_t prw[6]{};
        for (uint32_t i = 0u; i < 16u; ++i) {
            sh[i].reset(sb);
            if (i < 10u) { rng.fill(sh[i].ptr, sb); dro[i] = {sh[i].ptr, sb}; }
            else { prw[i - 10u] = {sh[i].ptr, sb}; }
        }
        lynx_need_t en = lynx::zero_init<lynx_need_t>();
        REQUIRE(lynx_requirements(plan_sc, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 16u, &en) == LYNX_SUCCESS);
        AlignedMem ews(en.workspace_bytes);
        lynx_in_t ein = lynx::zero_init<lynx_in_t>();
        ein.space = LYNX_EXACT_SLOTS; ein.buffers = dro.data(); ein.count = 10u;
        lynx_out_t eout = lynx::zero_init<lynx_out_t>();
        eout.buffers = prw; eout.count = 6u;
        lynx_exec_t eex = lynx::zero_init<lynx_exec_t>();
        eex.workers = 1u; eex.workspace = {ews.ptr, ews.size};
        REQUIRE(lynx_encode(plan_sc, &ein, &eout, &eex) == LYNX_SUCCESS);
        lynx_plan_destroy(plan_sc);

        for (LynxCpuIsa isa : isas) {
            lynx_info_t ii = lynx::zero_init<lynx_info_t>();
            const LynxResult drc = lynx_describe(&cfg, nullptr, isa, &ii);
            if (drc == LYNX_PLATFORM_UNSUPPORTED) continue;
            REQUIRE(drc == LYNX_SUCCESS);
            AlignedMem pm(static_cast<std::size_t>(ii.plan_bytes));
            LynxPlan* plan = nullptr;
            REQUIRE(lynx_plan_create(&cfg, nullptr, isa, pm.ptr, pm.size, &plan) == LYNX_SUCCESS);

            for (uint32_t pi = 0u; pi < 7u; ++pi) {
                const uint32_t f1 = pairs10[pi][0];
                const uint32_t f2 = pairs10[pi][1];
                /* Test mode 0: 1T aligned (NT at 32K), mode 1: 1T unaligned +1B, mode 2: 8T cached,
                 * mode 3: partial wanted={f1}, mode 4: partial wanted={f2} */
                for (uint32_t mode = 0u; mode < 5u; ++mode) {
                    if (sb == 4608u && mode == 2u) continue;
                    lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
                    rreq.method = LYNX_PAIR;
                    rreq.objective = LYNX_MIN_BYTES;
                    rreq.trust = LYNX_TRUST_INPUTS;
                    mask_set_bit(&rreq.unavailable, f1);
                    mask_set_bit(&rreq.unavailable, f2);
                    const uint32_t wc = (mode >= 3u) ? 1u : 2u;
                    if (mode != 4u) mask_set_bit(&rreq.wanted, f1);
                    if (mode != 3u) mask_set_bit(&rreq.wanted, f2);

                    lynx_build_t bnd = lynx::zero_init<lynx_build_t>();
                    bnd.mode = LYNX_BOUND;
                    REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);
                    AlignedMem stm(bnd.storage_bytes), scm(bnd.scratch_bytes);
                    bnd.mode = LYNX_BUILD;
                    bnd.storage = {stm.ptr, stm.size};
                    bnd.scratch = {scm.ptr, scm.size};
                    REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);

                    lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
                    REQUIRE(lynx_io_plan_info(bnd.plan, &ioi) == LYNX_SUCCESS);
                    std::vector<AlignedMem> sbuf(ioi.source_count);
                    std::vector<lynx_ro_t> sro(ioi.source_count);
                    for (std::size_t s_i = 0u; s_i < ioi.source_count; ++s_i) {
                        const lynx_source_t& sd = ioi.sources[s_i];
                        const std::size_t len = static_cast<std::size_t>(sd.len);
                        sbuf[s_i].reset(len + 64u, 0xDEu);
                        std::memcpy(sbuf[s_i].ptr + 16u, sh[sd.node].ptr + sd.off, len);
                        sro[s_i] = {sbuf[s_i].ptr + 16u, len};
                    }
                    const uint32_t nw = (mode == 2u) ? 8u : 1u;
                    lynx_need_t rn = lynx::zero_init<lynx_need_t>();
                    REQUIRE(lynx_requirements(plan, LYNX_OP_REPAIR, bnd.plan, nullptr, nw, ioi.source_count, &rn) == LYNX_SUCCESS);
                    AlignedMem rws(rn.workspace_bytes, 0xDEu);
                    const std::size_t uoff = (mode == 1u) ? 1u : 0u;
                    AlignedMem o1(sb + 64u, 0xCCu), o2(sb + 64u, 0xCCu);
                    lynx_rw_t outs[2] = {{o1.ptr + uoff, sb}, {o2.ptr + uoff, sb}};
                    lynx_in_t rin = lynx::zero_init<lynx_in_t>();
                    rin.space = LYNX_SOURCE_SLOTS; rin.buffers = sro.data(); rin.count = sro.size();
                    rin.binding = &ioi.binding_hash;
                    lynx_out_t rout = lynx::zero_init<lynx_out_t>();
                    rout.buffers = outs; rout.count = wc;
                    lynx_exec_t rex = lynx::zero_init<lynx_exec_t>();
                    rex.workers = nw;
                    rex.parallel_for = (nw > 1u) ? &threaded_parallel_for : nullptr;
                    rex.workspace = {rws.ptr, rws.size};
                    REQUIRE(lynx_repair_from_slices(plan, bnd.plan, &rin, &rout, &rex) == LYNX_SUCCESS);
                    if (mode == 3u) {
                        REQUIRE(std::memcmp(o1.ptr + uoff, sh[f1].ptr, sb) == 0);
                    } else if (mode == 4u) {
                        REQUIRE(std::memcmp(o1.ptr + uoff, sh[f2].ptr, sb) == 0);
                    } else {
                        REQUIRE(std::memcmp(o1.ptr + uoff, sh[f1].ptr, sb) == 0);
                        REQUIRE(std::memcmp(o2.ptr + uoff, sh[f2].ptr, sb) == 0);
                    }
                    lynx_io_plan_destroy(bnd.plan);
                }
            }
            lynx_plan_destroy(plan);
        }
    }

    /* B. Multi-k FLAT64_R6 E_2 (k=6,11,13,16) & E_4 (k=17,24) 2-loss at S=32768 across all supported ISAs: */
    const uint32_t ks[] = {6u, 11u, 13u, 16u, 17u, 24u};
    for (uint32_t k : ks) {
        const std::size_t sb = 32768u;
        const uint32_t n = k + 6u;
        const lynx_config_t cfg = lynx::make_flat64_r6_config(k, sb);
        lynx_info_t info = lynx::zero_init<lynx_info_t>();
        REQUIRE(lynx_describe(&cfg, nullptr, LYNX_ISA_SCALAR, &info) == LYNX_SUCCESS);
        AlignedMem pm_sc(static_cast<std::size_t>(info.plan_bytes));
        LynxPlan* plan_sc = nullptr;
        REQUIRE(lynx_plan_create(&cfg, nullptr, LYNX_ISA_SCALAR, pm_sc.ptr, pm_sc.size, &plan_sc) == LYNX_SUCCESS);
        std::vector<AlignedMem> sh(n);
        std::vector<lynx_ro_t> dro(k);
        lynx_rw_t prw[6]{};
        for (uint32_t i = 0u; i < n; ++i) {
            sh[i].reset(sb);
            if (i < k) { rng.fill(sh[i].ptr, sb); dro[i] = {sh[i].ptr, sb}; }
            else { prw[i - k] = {sh[i].ptr, sb}; }
        }
        lynx_need_t en = lynx::zero_init<lynx_need_t>();
        REQUIRE(lynx_requirements(plan_sc, LYNX_OP_ENCODE, nullptr, nullptr, 1u, n, &en) == LYNX_SUCCESS);
        AlignedMem ews(en.workspace_bytes);
        lynx_in_t ein = lynx::zero_init<lynx_in_t>();
        ein.space = LYNX_EXACT_SLOTS; ein.buffers = dro.data(); ein.count = k;
        lynx_out_t eout = lynx::zero_init<lynx_out_t>();
        eout.buffers = prw; eout.count = 6u;
        lynx_exec_t eex = lynx::zero_init<lynx_exec_t>();
        eex.workers = 1u; eex.workspace = {ews.ptr, ews.size};
        REQUIRE(lynx_encode(plan_sc, &ein, &eout, &eex) == LYNX_SUCCESS);
        lynx_plan_destroy(plan_sc);

        for (LynxCpuIsa isa : isas) {
            lynx_info_t ii = lynx::zero_init<lynx_info_t>();
            const LynxResult drc = lynx_describe(&cfg, nullptr, isa, &ii);
            if (drc == LYNX_PLATFORM_UNSUPPORTED) continue;
            REQUIRE(drc == LYNX_SUCCESS);
            AlignedMem pm(static_cast<std::size_t>(ii.plan_bytes));
            LynxPlan* plan = nullptr;
            REQUIRE(lynx_plan_create(&cfg, nullptr, isa, pm.ptr, pm.size, &plan) == LYNX_SUCCESS);
            lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
            rreq.method = LYNX_PAIR; rreq.objective = LYNX_MIN_BYTES; rreq.trust = LYNX_TRUST_INPUTS;
            mask_set_bit(&rreq.unavailable, 0u); mask_set_bit(&rreq.unavailable, 1u);
            mask_set_bit(&rreq.wanted, 0u);      mask_set_bit(&rreq.wanted, 1u);
            lynx_build_t bnd = lynx::zero_init<lynx_build_t>();
            bnd.mode = LYNX_BOUND;
            REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);
            AlignedMem stm(bnd.storage_bytes), scm(bnd.scratch_bytes);
            bnd.mode = LYNX_BUILD; bnd.storage = {stm.ptr, stm.size}; bnd.scratch = {scm.ptr, scm.size};
            REQUIRE(lynx_plan_repair(plan, &rreq, nullptr, &bnd) == LYNX_SUCCESS);
            lynx_io_info_t ioi = lynx::zero_init<lynx_io_info_t>();
            REQUIRE(lynx_io_plan_info(bnd.plan, &ioi) == LYNX_SUCCESS);
            std::vector<lynx_ro_t> sro(ioi.source_count);
            for (std::size_t s_i = 0u; s_i < ioi.source_count; ++s_i) {
                sro[s_i] = {sh[ioi.sources[s_i].node].ptr + ioi.sources[s_i].off, static_cast<std::size_t>(ioi.sources[s_i].len)};
            }
            lynx_need_t rn = lynx::zero_init<lynx_need_t>();
            REQUIRE(lynx_requirements(plan, LYNX_OP_REPAIR, bnd.plan, nullptr, 1u, ioi.source_count, &rn) == LYNX_SUCCESS);
            AlignedMem rws(rn.workspace_bytes, 0xDEu), o1(sb, 0xCCu), o2(sb, 0xCCu);
            lynx_rw_t outs[2] = {{o1.ptr, sb}, {o2.ptr, sb}};
            lynx_in_t rin = lynx::zero_init<lynx_in_t>();
            rin.space = LYNX_SOURCE_SLOTS; rin.buffers = sro.data(); rin.count = sro.size();
            rin.binding = &ioi.binding_hash;
            lynx_out_t rout = lynx::zero_init<lynx_out_t>();
            rout.buffers = outs; rout.count = 2u;
            lynx_exec_t rex = lynx::zero_init<lynx_exec_t>();
            rex.workers = 1u; rex.workspace = {rws.ptr, rws.size};
            REQUIRE(lynx_repair_from_slices(plan, bnd.plan, &rin, &rout, &rex) == LYNX_SUCCESS);
            REQUIRE(std::memcmp(o1.ptr, sh[0].ptr, sb) == 0);
            REQUIRE(std::memcmp(o2.ptr, sh[1].ptr, sb) == 0);
            lynx_io_plan_destroy(bnd.plan);
            lynx_plan_destroy(plan);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--mds-mothers") == 0) {
        std::printf("[clay_r6_mds_mothers] Exhaustive 6-mother MDS rank & SHA-256 certificate (857,760 patterns, incl. 841,744 >10+6)...\n");
        test_exhaustive_all_mothers_mds_certificate();
        std::printf("[clay_r6_mds_mothers] ALL TESTS PASSED (%" PRIu64 " assertions verified, 0 failures)!\n", g_checks);
        return 0;
    }

    std::printf("[clay_r6] 1/8 Wire descriptor, recommender & validation hygiene...\n");
    test_wire_and_validation();

    std::printf("[clay_r6] 2/8 Cross-ISA bit-exact differential equivalence...\n");
    test_cross_isa_equivalence();

    std::printf("[clay_r6] 3/8 Exhaustive 8,008 / 8,008 10+6 6-loss MDS (SHARED16_R6 & FLAT64_R6)...\n");
    test_exhaustive_8008_mds(static_cast<LynxProfile>(LYNX_PROFILE_SHARED16_R6));
    test_exhaustive_8008_mds(static_cast<LynxProfile>(LYNX_PROFILE_FLAT64_R6));

    std::printf("[clay_r6] 4/8 Multi-k scaling (6+6..18+6 & 6+6..24+6) & 8T parallel_for...\n");
    test_multi_k_and_mt();

    std::printf("[clay_r6] 5/8 Exhaustive 16/16 1-loss & 120/120 2-loss 0xDE-poisoned partial repairs & 4K sectors...\n");
    test_partial_io_sectors_and_poisoned_repairs();

    std::printf("[clay_r6] 6/8 Bounded-distance silent corruption healing (2e+s<=6) & A3 VTC atomicity...\n");
    test_bdd_and_vtc_atomicity();

    std::printf("[clay_r6] 7/8 Mandatory negative singular controls & 23-symbol --wrap=malloc 0-alloc audit...\n");
    test_negative_singular_controls_and_zero_alloc();

    std::printf("[clay_r6] 8/8 Dual #613 Audit regression locks (6-ISA 120/120 2-loss, schedule=NULL, non-4K, slow_mask, P1-R2-1 aliasing)...\n");
    test_dual_613_audit_regression_locks();
    test_p1_r2_1_cross_isa_aliasing();

    std::printf("[clay_r6] 9/9 Stage-2 exhaustive 2,080/2,080 k=6..18 2-loss, partial wanted, 8T, 0-alloc & cross-ISA inconsistent-input equivalence...\n");
    test_stage2_exhaustive_2080_rep2_and_edge_kats();
    test_flat64_rep2_fused_and_e2_edge_kats();

    std::printf("[clay_r6] ALL TESTS PASSED (%" PRIu64 " assertions verified, 0 failures)!\n", g_checks);
    return 0;
}
