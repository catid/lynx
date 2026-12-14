/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * Deterministic Multi-ISA Memory-Bounded PGO Training Driver for Lynx
 * (tools/pgo_train_lynx.cpp):
 *   - Strict ISA BASELINE TU (0 SIMD/VEX/EVEX/BMI/tzcnt/popcnt leaks).
 *   - Zero test hooks; builds cleanly with LYNX_BUILD_TESTS=OFF.
 *   - Exercises ALL 29 Arena contenders across ALL host-supported ISA tiers:
 *       * 5 Clay contenders (100 minimax/sector_aware, 101 shared16) via lynx.hpp
 *       * 6 Cyclic contenders (201, 202, 211, 212, 213, 230) via lynx.hpp
 *       * 8 active v1.0 LRC contenders (300x3, 301x2, 305, 308, 309) via lynx.hpp
 *       * 10 ARENA-PROMOTE LRC contenders (1001..1009, both 5B & 8B 1004) via
 *         src/profiles/lrc/lrc_arena.hpp
 *     plus A2 coalescer, A3 SHA-256 STRIPE/LEAF VTC, E-15 silent-EC locate/heal,
 *     wire pack/unpack, LXRP recipe export/import, and direct A1 kernel paths.
 *   - Peak RSS strictly bounded below 256 MiB (checked via getrusage on Unix).
 */

#if !defined(_M_ARM64EC) && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#if defined(__SSE3__) || defined(__SSSE3__) || defined(__SSE4_1__) || defined(__SSE4_2__) || \
    defined(__POPCNT__) || defined(__PCLMUL__) || defined(__AVX__) || defined(__AVX2__) || \
    defined(__GFNI__) || defined(__AVX512F__) || defined(__BMI__) || defined(__BMI2__) || \
    defined(__LZCNT__)
# error "tools/pgo_train_lynx.cpp must be compiled strictly with baseline ISA flags"
#endif
#endif

#include "lynx/lynx.hpp"
#include "core/lynx_internal.hpp"
#include "profiles/clay/clay_reference.hpp"
#include "profiles/lrc/lrc_arena.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
# include <sys/resource.h>
#endif

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
# define LYNX_PGO_UNDER_SANITIZER 1
#elif defined(__has_feature)
# if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || \
     __has_feature(memory_sanitizer)
#  define LYNX_PGO_UNDER_SANITIZER 1
# else
#  define LYNX_PGO_UNDER_SANITIZER 0
# endif
#else
# define LYNX_PGO_UNDER_SANITIZER 0
#endif

namespace {

constexpr uint64_t kSeedBase    = UINT64_C(0x4C594E5850474F32); /* "LYNXPGO2" */
[[maybe_unused]] constexpr uint64_t kRssCapKiB = 256ull * 1024ull; /* 256 MiB */

uint64_t g_checks = 0u;
uint32_t g_contenders = 0u;

[[noreturn]] void fail_at(const char* expr, int line, const char* detail = nullptr) noexcept {
    if (detail != nullptr) {
        std::fprintf(stderr, "pgo_train_lynx: FAIL line %d (%s): %s\n", line, expr, detail);
    } else {
        std::fprintf(stderr, "pgo_train_lynx: FAIL line %d: %s\n", line, expr);
    }
    std::fflush(stderr);
    std::exit(1);
}

#define PGO_CHECK(cond)                      \
    do {                                     \
        ++g_checks;                          \
        if (!(cond)) {                       \
            fail_at(#cond, __LINE__);        \
        }                                    \
    } while (false)

#define PGO_CHECK_OK(expr)                                      \
    do {                                                        \
        ++g_checks;                                             \
        const LynxResult _rc = (expr);                          \
        if (_rc != LYNX_SUCCESS) {                              \
            fail_at(#expr, __LINE__, lynx_result_string(_rc));  \
        }                                                       \
    } while (false)

uint64_t splitmix64_next(uint64_t& s) noexcept {
    s += UINT64_C(0x9E3779B97F4A7C15);
    uint64_t z = s;
    z = (z ^ (z >> 30u)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27u)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31u);
}

void fill_bytes(uint8_t* dst, std::size_t n, uint64_t seed) noexcept {
    uint64_t s = seed;
    std::size_t i = 0u;
    while (i + 8u <= n) {
        const uint64_t v = splitmix64_next(s);
        std::memcpy(dst + i, &v, 8u);
        i += 8u;
    }
    if (i < n) {
        const uint64_t v = splitmix64_next(s);
        std::memcpy(dst + i, &v, n - i);
    }
}

uint64_t current_peak_rss_kib() noexcept {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
# if defined(__APPLE__)
        return static_cast<uint64_t>(ru.ru_maxrss) / 1024ull;
# else
        return static_cast<uint64_t>(ru.ru_maxrss);
# endif
    }
#endif
    return 0ull;
}

const char* isa_label(LynxCpuIsa isa) noexcept {
    switch (isa) {
        case LYNX_ISA_SCALAR:      return "SCALAR";
        case LYNX_ISA_SSSE3:       return "SSSE3";
        case LYNX_ISA_AVX2:        return "AVX2";
        case LYNX_ISA_AVX2_GFNI:   return "AVX2_GFNI";
        case LYNX_ISA_AVX512:      return "AVX512";
        case LYNX_ISA_AVX512_GFNI: return "AVX512_GFNI";
        case LYNX_ISA_NEON:        return "NEON";
        default:                   return "AUTO";
    }
}

std::vector<LynxCpuIsa> discover_host_isas(bool smoke) {
    const LynxCpuIsa best = lynx_detected_isa();
    if (smoke) {
        std::vector<LynxCpuIsa> out;
        out.push_back(LYNX_ISA_SCALAR);
        if (best != LYNX_ISA_SCALAR) {
            out.push_back(best);
        }
        return out;
    }
    const LynxCpuIsa candidates[] = {
        LYNX_ISA_SCALAR,
        LYNX_ISA_SSSE3,
        LYNX_ISA_AVX2,
        LYNX_ISA_AVX2_GFNI,
        LYNX_ISA_AVX512,
        LYNX_ISA_AVX512_GFNI,
        LYNX_ISA_NEON
    };
    std::vector<LynxCpuIsa> out;
    for (LynxCpuIsa isa : candidates) {
        const lynx_internal::KernelTable* kt = lynx_internal::kernel_table_for_isa(isa);
        if (kt != nullptr && kt->isa == isa) {
            out.push_back(isa);
        }
    }
    PGO_CHECK(!out.empty());
    return out;
}

lynx_mask_t make_mask(std::span<const uint32_t> nodes) noexcept {
    lynx_mask_t m{};
    for (uint32_t nd : nodes) {
        m.words[nd >> 6u] |= (UINT64_C(1) << (nd & 63u));
    }
    return m;
}

struct PlanBundle {
    lynx::Workspace arena;
    lynx::Plan      plan;
    lynx_info_t     info{};
};

void create_plan(const lynx_config_t& cfg, LynxCpuIsa isa, PlanBundle& out) {
    PGO_CHECK_OK(lynx::describe(&cfg, nullptr, out.info, isa));
    PGO_CHECK_OK(out.arena.allocate(static_cast<std::size_t>(out.info.plan_bytes)));
    PGO_CHECK_OK(lynx::create(out.plan, out.arena.borrow(), &cfg, nullptr, isa));
}

struct SchedBundle {
    lynx::Workspace storage;
    lynx::Workspace scratch;
    lynx::Schedule  sched;
    lynx_io_info_t  info{};
};

void build_repair_sched(
    const lynx::Plan&            plan,
    const lynx_repair_request_t& req,
    const lynx_io_limits_t*      limits,
    SchedBundle&                 out) {
    std::size_t bound_st = 0u, bound_sc = 0u;
    PGO_CHECK_OK(lynx::bound<lynx_plan_repair>(plan, req, limits, bound_st, bound_sc));
    PGO_CHECK_OK(out.scratch.allocate(bound_sc));
    std::size_t meas_st = 0u;
    PGO_CHECK_OK(lynx::measure<lynx_plan_repair>(plan, req, limits, out.scratch.borrow(), meas_st));
    PGO_CHECK_OK(out.storage.allocate(meas_st));
    PGO_CHECK_OK(lynx::prepare<lynx_plan_repair>(
        out.sched, plan, req, limits, out.storage.borrow(), out.scratch.borrow()));
    PGO_CHECK_OK(lynx::io_plan_info(out.sched, out.info));
}

void ensure_ws(lynx::Workspace& ws, std::size_t bytes) {
    if (ws.size() >= bytes) {
        return;
    }
    ws.reset();
    PGO_CHECK_OK(ws.allocate(bytes));
}

void run_public_repair(
    const lynx::Plan&                        plan,
    const std::vector<std::vector<uint8_t>>& shards,
    std::size_t                              sb,
    std::span<const uint32_t>                erased,
    LynxRepairMode                           method,
    lynx::Workspace&                         ws,
    bool                                     test_vtc_and_flat,
    uint32_t                                 iters) {
    lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
    rreq.method      = method;
    rreq.objective   = LYNX_MIN_BYTES;
    rreq.unavailable = make_mask(erased);
    rreq.wanted      = rreq.unavailable;
    rreq.trust       = LYNX_TRUST_INPUTS;
    rreq.route       = LYNX_DIRECT;

    SchedBundle sbund;
    build_repair_sched(plan, rreq, nullptr, sbund);
    PGO_CHECK(sbund.info.output_count == erased.size());

    lynx_need_t need_rep{};
    PGO_CHECK_OK(lynx::requirements(
        plan, LYNX_OP_REPAIR, &sbund.sched, nullptr, 1u,
        sbund.info.source_count + erased.size(), need_rep));
    ensure_ws(ws, need_rep.workspace_bytes);

    std::vector<std::vector<uint8_t>> src_storage(sbund.info.source_count);
    std::vector<lynx_ro_t> src_ro(sbund.info.source_count);
    for (std::size_t s = 0u; s < sbund.info.source_count; ++s) {
        const lynx_source_t& src = sbund.info.sources[s];
        src_storage[s].assign(static_cast<std::size_t>(src.len), 0u);
        if (src.off < sb) {
            const std::size_t avail = sb - static_cast<std::size_t>(src.off);
            const std::size_t take  = std::min<std::size_t>(static_cast<std::size_t>(src.len), avail);
            std::memcpy(src_storage[s].data(),
                        shards[src.node].data() + static_cast<std::size_t>(src.off), take);
        }
        src_ro[s] = {src_storage[s].data(), src_storage[s].size()};
    }

    std::vector<std::vector<uint8_t>> rec(sbund.info.output_count, std::vector<uint8_t>(sb, 0u));
    std::vector<lynx_rw_t> rec_rw(sbund.info.output_count);
    for (std::size_t oi = 0u; oi < sbund.info.output_count; ++oi) {
        rec_rw[oi] = {rec[oi].data(), sb};
    }

    const lynx_hash_t captured_binding = sbund.info.binding_hash;
    const lynx_in_t rep_in = lynx::inputs(src_ro, {}, &captured_binding);
    const lynx_out_t rep_out = lynx::outputs(rec_rw);
    const lynx_exec_t x = lynx::exec(ws.borrow());
    for (uint32_t it = 0u; it < iters; ++it) {
        PGO_CHECK_OK(lynx::run(plan, sbund.sched, rep_in, rep_out, x));
    }
    for (std::size_t oi = 0u; oi < sbund.info.output_count; ++oi) {
        const uint32_t node = sbund.info.outputs[oi].node;
        PGO_CHECK(std::memcmp(rec[oi].data(), shards[node].data(), sb) == 0);
    }

    if (test_vtc_and_flat) {
        /* Leaf VTC digest + authenticated repair_from_slices */
        std::vector<lynx_leaf_t> leaves(sbund.info.output_count);
        for (std::size_t oi = 0u; oi < sbund.info.output_count; ++oi) {
            const lynx_range_t& out_rng = sbund.info.outputs[oi];
            std::array<lynx_ro_t, 1> lb{{{shards[out_rng.node].data(), sb}}};
            leaves[oi].generation = 3u;
            PGO_CHECK_OK(lynx::digest(plan, lynx::inputs(lb), 91u, 3u, &out_rng,
                                      leaves[oi].digest, lynx::exec(ws.borrow())));
        }
        lynx_integrity_t lauth = lynx::zero_init<lynx_integrity_t>();
        lauth.scheme     = LYNX_LEAF_SHA256;
        lauth.stripe_id  = 91u;
        lauth.generation = 3u;
        lauth.leaves     = leaves.data();
        lauth.leaf_count = leaves.size();
        const lynx_exec_t x_auth = lynx::exec(ws.borrow(), 1u, nullptr, nullptr, &lauth, nullptr);
        for (std::size_t oi = 0u; oi < sbund.info.output_count; ++oi) {
            std::fill(rec[oi].begin(), rec[oi].end(), static_cast<uint8_t>(0xA5u));
        }
        PGO_CHECK_OK(lynx::run(plan, sbund.sched, rep_in, rep_out, x_auth));
        for (std::size_t oi = 0u; oi < sbund.info.output_count; ++oi) {
            const uint32_t node = sbund.info.outputs[oi].node;
            PGO_CHECK(std::memcmp(rec[oi].data(), shards[node].data(), sb) == 0);
        }

        /* Flat pointer-free repair_flat + LXRP recipe export + rebind_io */
        std::size_t total_src = 0u;
        for (const auto& s : src_storage) total_src += s.size();
        std::vector<uint8_t> flat_src(total_src, 0u);
        std::vector<lynx_piece_t> in_pieces(sbund.info.source_count);
        std::size_t cur = 0u;
        for (std::size_t s = 0u; s < sbund.info.source_count; ++s) {
            std::memcpy(flat_src.data() + cur, src_storage[s].data(), src_storage[s].size());
            in_pieces[s].slot       = static_cast<uint32_t>(s);
            in_pieces[s].buffer     = 0u;
            in_pieces[s].slot_off   = 0u;
            in_pieces[s].buffer_off = cur;
            in_pieces[s].len        = src_storage[s].size();
            cur += src_storage[s].size();
        }
        std::vector<uint8_t> flat_dst(sbund.info.output_count * sb, 0u);
        std::vector<lynx_piece_t> out_pieces(sbund.info.output_count);
        for (std::size_t oi = 0u; oi < sbund.info.output_count; ++oi) {
            out_pieces[oi].slot       = static_cast<uint32_t>(oi);
            out_pieces[oi].buffer     = 0u;
            out_pieces[oi].slot_off   = 0u;
            out_pieces[oi].buffer_off = oi * sb;
            out_pieces[oi].len        = sb;
        }
        PGO_CHECK_OK(lynx_repair_flat(
            plan.get(), sbund.sched.get(), LYNX_SOURCE_SLOTS, &captured_binding,
            flat_src.data(), flat_src.size(), in_pieces.data(), in_pieces.size(),
            flat_dst.data(), flat_dst.size(), out_pieces.data(), out_pieces.size(),
            ws.data(), ws.size(), 91u, 3u, leaves.data(), leaves.size(), nullptr));
        for (std::size_t oi = 0u; oi < sbund.info.output_count; ++oi) {
            const uint32_t node = sbund.info.outputs[oi].node;
            PGO_CHECK(std::memcmp(flat_dst.data() + oi * sb, shards[node].data(), sb) == 0);
        }

        /* LXRP export probe + rebind_io */
        std::size_t rsz = 0u;
        const LynxResult rx = lynx_recipe_export(sbund.sched.get(), nullptr, 0u, &rsz);
        PGO_CHECK(rx == LYNX_SUCCESS || rx == LYNX_UNSUPPORTED);
        if (rx == LYNX_SUCCESS && rsz > 0u) {
            std::vector<uint8_t> rbuf(rsz, 0u);
            std::size_t rwr = 0u;
            PGO_CHECK_OK(lynx_recipe_export(sbund.sched.get(), rbuf.data(), rbuf.size(), &rwr));
            PGO_CHECK(rwr == rsz);
        }

        lynx_io_limits_t lim = lynx::zero_init<lynx_io_limits_t>();
        lim.policy       = LYNX_IO_MIN_BYTES;
        lim.sector_bytes = 4096u;
        lim.max_gap      = 4096u;
        lim.max_transfer = 131072u;
        std::size_t rb_st = 0u, rb_sc = 0u;
        PGO_CHECK_OK(lynx::rebind_io_bound(plan, sbund.sched, &lim, rb_st, rb_sc));
        lynx::Workspace rb_sc_ws, rb_st_ws;
        PGO_CHECK_OK(rb_sc_ws.allocate(rb_sc));
        std::size_t rb_meas = 0u;
        PGO_CHECK_OK(lynx::rebind_io_measure(plan, sbund.sched, &lim, rb_sc_ws.borrow(), rb_meas));
        PGO_CHECK_OK(rb_st_ws.allocate(rb_meas));
        lynx::Schedule rb_sched;
        PGO_CHECK_OK(lynx::rebind_io(
            rb_sched, plan, sbund.sched, &lim, rb_st_ws.borrow(), rb_sc_ws.borrow()));
    }
}

/* ========================================================================== */
/* Family 1: ALL 5 Clay Contenders + clay_reference.cpp                       */
/* ========================================================================== */
void train_clay(const std::vector<LynxCpuIsa>& isas, uint32_t iters) {
    struct ClaySpec {
        LynxProfile profile;
        LynxLayout  layout;
        uint32_t    k;
        uint32_t    r;
        uint64_t    shard_bytes;
    };
    /* Sizes strictly disjoint from all Microscope requested & effective tiers! */
    const ClaySpec specs[] = {
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_HELPER_MINIMAX, 10u, 4u,  49152ull}, /* 3*16384 */
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_HELPER_MINIMAX, 16u, 4u, 131072ull}, /* 2*65536 */
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_SECTOR_AWARE,   16u, 4u, 131072ull}, /* 2*65536 */
        {LYNX_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE,  10u, 4u,  24576ull}, /* 6*4096  */
        {LYNX_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE,  16u, 4u,  24576ull}  /* 6*4096  */
    };

    /* Also exercise clay_reference.cpp directly once so every TU receives profile data. */
    {
        lynx_config_t rcfg = lynx::zero_init<lynx_config_t>();
        rcfg.family      = LYNX_CODE_CLAY;
        rcfg.profile     = LYNX_PROFILE_CLAY_STANDARD;
        rcfg.layout      = LYNX_LAYOUT_HELPER_MINIMAX;
        rcfg.k           = 10u;
        rcfg.r           = 4u;
        rcfg.shard_bytes = 32768ull; /* 2*16384, holdout-disjoint */
        lynx_clay::ClayPlan cplan{};
        PGO_CHECK_OK(lynx_clay::clay_plan_init(&rcfg, &cplan));
        const std::size_t sb = static_cast<std::size_t>(rcfg.shard_bytes);
        const std::size_t sub_b = sb / cplan.geom.alpha;
        std::vector<std::vector<uint8_t>> d(10u, std::vector<uint8_t>(sb, 0u));
        std::vector<std::vector<uint8_t>> p0(4u, std::vector<uint8_t>(sb, 0u));
        std::vector<std::vector<uint8_t>> p1(4u, std::vector<uint8_t>(sb, 0u));
        std::vector<const uint8_t*> dp(10u);
        std::vector<uint8_t*> pp0(4u), pp1(4u);
        for (uint32_t i = 0u; i < 10u; ++i) { fill_bytes(d[i].data(), sb, kSeedBase + i); dp[i] = d[i].data(); }
        for (uint32_t j = 0u; j < 4u; ++j)  { pp0[j] = p0[j].data(); pp1[j] = p1[j].data(); }
        const std::size_t wb = lynx_clay::clay_workspace_bytes(&cplan, lynx_clay::CLAY_OP_ENCODE);
        lynx::Workspace rws;
        PGO_CHECK_OK(rws.allocate(wb));
        PGO_CHECK_OK(lynx_clay::clay_encode(&cplan, dp.data(), pp0.data(), sub_b, rws.data(), rws.size()));
        PGO_CHECK_OK(lynx_clay::clay_encode_fused_zero_bd(&cplan, dp.data(), pp1.data(), sub_b, rws.data(), rws.size()));
        for (uint32_t j = 0u; j < 4u; ++j) {
            PGO_CHECK(std::memcmp(p0[j].data(), p1[j].data(), sb) == 0);
        }
    }

    for (std::size_t si = 0u; si < sizeof(specs) / sizeof(specs[0]); ++si) {
        ++g_contenders;
        const ClaySpec& sp = specs[si];
        lynx_config_t cfg = lynx::zero_init<lynx_config_t>();
        cfg.family      = LYNX_CODE_CLAY;
        cfg.profile     = sp.profile;
        cfg.layout      = sp.layout;
        cfg.k           = sp.k;
        cfg.r           = sp.r;
        cfg.shard_bytes = sp.shard_bytes;

        const uint32_t n = sp.k + sp.r;
        const std::size_t sb = static_cast<std::size_t>(sp.shard_bytes);
        std::vector<std::vector<uint8_t>> shards(n, std::vector<uint8_t>(sb, 0u));
        for (uint32_t i = 0u; i < sp.k; ++i) {
            fill_bytes(shards[i].data(), sb, kSeedBase + 1000u * si + i);
        }
        std::vector<lynx_ro_t> data_ro(sp.k);
        std::vector<lynx_rw_t> par_rw(sp.r);
        std::vector<lynx_ro_t> all_ro(n);
        for (uint32_t i = 0u; i < sp.k; ++i) data_ro[i] = {shards[i].data(), sb};
        for (uint32_t j = 0u; j < sp.r; ++j) par_rw[j]  = {shards[sp.k + j].data(), sb};
        for (uint32_t i = 0u; i < n; ++i)    all_ro[i]  = {shards[i].data(), sb};

        for (std::size_t ii = 0u; ii < isas.size(); ++ii) {
            const LynxCpuIsa isa = isas[ii];
            PlanBundle pb;
            create_plan(cfg, isa, pb);

            lynx_need_t need_enc{}, need_ver{};
            PGO_CHECK_OK(lynx::requirements(pb.plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, n, need_enc));
            PGO_CHECK_OK(lynx::requirements(pb.plan, LYNX_OP_VERIFY, nullptr, nullptr, 1u, n, need_ver));
            lynx::Workspace ws;
            ensure_ws(ws, std::max(need_enc.workspace_bytes, need_ver.workspace_bytes));

            for (uint32_t it = 0u; it < iters; ++it) {
                PGO_CHECK_OK(lynx::encode(pb.plan, lynx::inputs(data_ro), lynx::outputs(par_rw), lynx::exec(ws.borrow())));
            }
            PGO_CHECK_OK(lynx::verify(pb.plan, lynx::inputs(all_ro), lynx::exec(ws.borrow())));

            const std::array<uint32_t, 1> e_d0{0u};
            const std::array<uint32_t, 1> e_p0{sp.k};
            const std::array<uint32_t, 2> e_pair{0u, 1u};
            const std::array<uint32_t, 4> e_multi{0u, 3u, sp.k, sp.k + 2u};
            const bool do_extra = (ii == isas.size() - 1u && si == 0u);
            run_public_repair(pb.plan, shards, sb, e_d0,    LYNX_REPAIR_AUTO, ws, do_extra, iters);
            run_public_repair(pb.plan, shards, sb, e_p0,    LYNX_REPAIR_AUTO, ws, false,    iters);
            run_public_repair(pb.plan, shards, sb, e_pair,  LYNX_REPAIR_AUTO, ws, false,    iters);
            run_public_repair(pb.plan, shards, sb, e_multi, LYNX_REPAIR_AUTO, ws, false,    iters);
        }
    }
}

/* ========================================================================== */
/* Family 2: ALL 6 Cyclic Contenders (64+16)                                  */
/* ========================================================================== */
void train_cyclic(const std::vector<LynxCpuIsa>& isas, uint32_t iters) {
    struct CyclicSpec {
        LynxProfile profile;
        LynxLayout  layout;
        uint32_t    k;
        uint32_t    r;
        uint64_t    shard_bytes;
    };
    /* Sizes strictly disjoint from all Microscope requested & effective tiers! */
    const CyclicSpec specs[] = {
        {LYNX_PROFILE_CYCLIC_DFT_G3,      LYNX_LAYOUT_GRAY_BUCKET, 64u, 16u,  43200ull}, /* 3*14400  */
        {LYNX_PROFILE_CYCLIC_DFT_G4,      LYNX_LAYOUT_GRAY_BUCKET, 64u, 16u, 648000ull}, /* 3*216000 */
        {LYNX_PROFILE_CYCLIC_F2_255,      LYNX_LAYOUT_LINEAR,      64u, 16u,  24576ull}, /* 3*8192   */
        {LYNX_PROFILE_CYCLIC_F2_257,      LYNX_LAYOUT_LINEAR,      64u, 16u,  32768ull}, /* 2*16384  */
        {LYNX_PROFILE_CYCLIC_F2_4369,     LYNX_LAYOUT_LINEAR,      64u, 16u, 524288ull}, /* 2*262144 */
        {LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR,      64u, 16u,  24576ull}  /* 24*1024  */
    };

    for (std::size_t si = 0u; si < sizeof(specs) / sizeof(specs[0]); ++si) {
        ++g_contenders;
        const CyclicSpec& sp = specs[si];
        lynx_config_t cfg = lynx::zero_init<lynx_config_t>();
        cfg.family      = LYNX_CODE_WIDE;
        cfg.profile     = sp.profile;
        cfg.layout      = sp.layout;
        cfg.k           = sp.k;
        cfg.r           = sp.r;
        cfg.shard_bytes = sp.shard_bytes;

        const uint32_t n = sp.k + sp.r;
        const std::size_t sb = static_cast<std::size_t>(sp.shard_bytes);
        std::vector<std::vector<uint8_t>> shards(n, std::vector<uint8_t>(sb, 0u));
        for (uint32_t i = 0u; i < sp.k; ++i) {
            fill_bytes(shards[i].data(), sb, kSeedBase + 20000u + 1000u * si + i);
        }
        std::vector<lynx_ro_t> data_ro(sp.k);
        std::vector<lynx_rw_t> par_rw(sp.r);
        std::vector<lynx_ro_t> all_ro(n);
        for (uint32_t i = 0u; i < sp.k; ++i) data_ro[i] = {shards[i].data(), sb};
        for (uint32_t j = 0u; j < sp.r; ++j) par_rw[j]  = {shards[sp.k + j].data(), sb};
        for (uint32_t i = 0u; i < n; ++i)    all_ro[i]  = {shards[i].data(), sb};

        const uint32_t cyc_iters = (sb >= 200000u) ? 1u : iters;
        for (std::size_t ii = 0u; ii < isas.size(); ++ii) {
            const LynxCpuIsa isa = isas[ii];
            PlanBundle pb;
            create_plan(cfg, isa, pb);

            lynx_need_t need_enc{}, need_ver{};
            PGO_CHECK_OK(lynx::requirements(pb.plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, n, need_enc));
            PGO_CHECK_OK(lynx::requirements(pb.plan, LYNX_OP_VERIFY, nullptr, nullptr, 1u, n, need_ver));
            lynx::Workspace ws;
            ensure_ws(ws, std::max(need_enc.workspace_bytes, need_ver.workspace_bytes));

            for (uint32_t it = 0u; it < cyc_iters; ++it) {
                PGO_CHECK_OK(lynx::encode(pb.plan, lynx::inputs(data_ro), lynx::outputs(par_rw), lynx::exec(ws.borrow())));
            }
            PGO_CHECK_OK(lynx::verify(pb.plan, lynx::inputs(all_ro), lynx::exec(ws.borrow())));

            const std::array<uint32_t, 1> e_d0{0u};
            const std::array<uint32_t, 1> e_p0{sp.k};
            const std::array<uint32_t, 2> e_pair{0u, 17u};
            run_public_repair(pb.plan, shards, sb, e_d0,   LYNX_REPAIR_AUTO, ws, false, cyc_iters);
            run_public_repair(pb.plan, shards, sb, e_p0,   LYNX_REPAIR_AUTO, ws, false, 1u);
            run_public_repair(pb.plan, shards, sb, e_pair, LYNX_REPAIR_AUTO, ws, false, 1u);
        }
    }
}

/* ========================================================================== */
/* Family 3A: ALL 8 Active v1.0 LRC Contenders (via lynx.hpp)                 */
/* ========================================================================== */
void train_lrc_active(const std::vector<LynxCpuIsa>& isas, uint32_t iters) {
    struct ActiveLrcSpec {
        LynxProfile profile;
        uint32_t    k;
        uint32_t    l;
        uint32_t    r;
        bool        auth_pmds;
    };
    const ActiveLrcSpec specs[] = {
        {LYNX_LRC_MR_SUMRANK,                12u, 2u, 2u, true},
        {LYNX_LRC_MR_SUMRANK,                16u, 2u, 4u, true},
        {LYNX_LRC_MR_SUMRANK,                32u, 4u, 4u, true},
        {LYNX_LRC_CAUCHY_OPT_DIST,           12u, 2u, 2u, false},
        {LYNX_LRC_CAUCHY_OPT_DIST,           16u, 2u, 4u, false},
        {LYNX_PROFILE_LRC_1BYTE_H3_CERTIFIED,16u, 2u, 3u, true},
        {LYNX_PROFILE_LRC_1BYTE_H4_ORBIT,    16u, 2u, 4u, false},
        {LYNX_PROFILE_LRC_1BYTE_H4_SHIFT4,   16u, 2u, 4u, false}
    };
    /* Strictly holdout-disjoint sizes (never matching Microscope {4K,16K,64K,256K,1M,4M}). */
    const uint64_t sizes[] = {12288ull, 24576ull};

    for (std::size_t si = 0u; si < sizeof(specs) / sizeof(specs[0]); ++si) {
        ++g_contenders;
        const ActiveLrcSpec& sp = specs[si];
        for (uint64_t s_req : sizes) {
            lynx_config_t cfg = lynx::zero_init<lynx_config_t>();
            cfg.family      = LYNX_CODE_LRC;
            cfg.profile     = sp.profile;
            cfg.layout      = LYNX_LAYOUT_LINEAR;
            cfg.k           = sp.k;
            cfg.l           = sp.l;
            cfg.r           = sp.r;
            cfg.shard_bytes = s_req;

            const uint32_t n = sp.k + sp.l + sp.r;
            const std::size_t sb = static_cast<std::size_t>(s_req);
            std::vector<std::vector<uint8_t>> shards(n, std::vector<uint8_t>(sb, 0u));
            for (uint32_t i = 0u; i < sp.k; ++i) {
                fill_bytes(shards[i].data(), sb, kSeedBase + 40000u + 1000u * si + i);
            }
            std::vector<lynx_ro_t> data_ro(sp.k);
            std::vector<lynx_rw_t> par_rw(sp.l + sp.r);
            std::vector<lynx_ro_t> all_ro(n);
            for (uint32_t i = 0u; i < sp.k; ++i) data_ro[i] = {shards[i].data(), sb};
            for (uint32_t j = 0u; j < sp.l + sp.r; ++j) par_rw[j] = {shards[sp.k + j].data(), sb};
            for (uint32_t i = 0u; i < n; ++i) all_ro[i] = {shards[i].data(), sb};

            for (std::size_t ii = 0u; ii < isas.size(); ++ii) {
                const LynxCpuIsa isa = isas[ii];
                if (isa == LYNX_ISA_SCALAR && s_req > 12288ull) {
                    continue;
                }
                const uint32_t isa_iters = (isa == LYNX_ISA_SCALAR) ? 1u : iters;
                PlanBundle pb;
                create_plan(cfg, isa, pb);

                lynx_need_t need_enc{}, need_ver{};
                PGO_CHECK_OK(lynx::requirements(pb.plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, n, need_enc));
                PGO_CHECK_OK(lynx::requirements(pb.plan, LYNX_OP_VERIFY, nullptr, nullptr, 1u, n, need_ver));
                lynx::Workspace ws;
                ensure_ws(ws, std::max(need_enc.workspace_bytes, need_ver.workspace_bytes));

                for (uint32_t it = 0u; it < isa_iters; ++it) {
                    PGO_CHECK_OK(lynx::encode(pb.plan, lynx::inputs(data_ro), lynx::outputs(par_rw), lynx::exec(ws.borrow())));
                }
                PGO_CHECK_OK(lynx::verify(pb.plan, lynx::inputs(all_ro), lynx::exec(ws.borrow())));

                const std::array<uint32_t, 1> e_d0{0u};
                const std::array<uint32_t, 1> e_g0{sp.k + sp.l};
                const std::array<uint32_t, 2> e_pair{0u, 1u};
                std::vector<uint32_t> e_multi;
                for (uint32_t j = 0u; j < sp.r; ++j) e_multi.push_back(j);
                const bool do_extra = (ii == isas.size() - 1u && si == 0u && s_req == 12288ull);
                run_public_repair(pb.plan, shards, sb, e_d0,    LYNX_REPAIR_AUTO, ws, do_extra, isa_iters);
                run_public_repair(pb.plan, shards, sb, e_g0,    LYNX_REPAIR_AUTO, ws, false,    isa_iters);
                run_public_repair(pb.plan, shards, sb, e_pair,  LYNX_REPAIR_AUTO, ws, false,    1u);
                run_public_repair(pb.plan, shards, sb, e_multi, LYNX_REPAIR_AUTO, ws, false,    1u);

                /* Exercise E-15 silent-EC locate + correct & scrub on S=12288 */
                if (s_req == 12288ull && ii == isas.size() - 1u) {
                    lynx_hash_t sd{};
                    PGO_CHECK_OK(lynx::digest(pb.plan, lynx::inputs(data_ro), 55u, 2u, nullptr, sd, lynx::exec(ws.borrow())));
                    lynx_integrity_t sauth = lynx::zero_init<lynx_integrity_t>();
                    sauth.scheme          = LYNX_STRIPE_SHA256;
                    sauth.stripe_id       = 55u;
                    sauth.generation      = 2u;
                    sauth.expected_digest = sd;

                    lynx_ec_t ec = lynx::zero_init<lynx_ec_t>();
                    ec.mode       = sp.auth_pmds ? LYNX_EC_AUTH_PMDS : LYNX_EC_BOUNDED_DISTANCE;
                    ec.max_errors = 1u;

                    lynx_need_t need_ec{};
                    PGO_CHECK_OK(lynx::requirements(pb.plan, LYNX_OP_CORRECT, nullptr, &ec, 1u, n, need_ec));
                    ensure_ws(ws, need_ec.workspace_bytes);

                    std::vector<std::vector<uint8_t>> mut = shards;
                    mut[1u][17u] ^= 0x5Au;
                    std::vector<lynx_ro_t> mut_ro(n);
                    std::vector<lynx_rw_t> mut_rw(n);
                    for (uint32_t i = 0u; i < n; ++i) {
                        mut_ro[i] = {mut[i].data(), sb};
                        mut_rw[i] = {mut[i].data(), sb};
                    }
                    lynx_error_report_t rep = lynx::zero_init<lynx_error_report_t>();
                    const lynx_exec_t x_ec = lynx::exec(ws.borrow(), 1u, nullptr, nullptr, &sauth, nullptr);
                    PGO_CHECK_OK(lynx::locate(pb.plan, ec, lynx::inputs(mut_ro), rep, x_ec));
                    PGO_CHECK(rep.errors == 1u);
                    lynx_error_report_t rep2 = lynx::zero_init<lynx_error_report_t>();
                    PGO_CHECK_OK(lynx::correct(pb.plan, ec, lynx::outputs(mut_rw), rep2, x_ec));
                    for (uint32_t i = 0u; i < n; ++i) {
                        PGO_CHECK(std::memcmp(mut[i].data(), shards[i].data(), sb) == 0);
                    }

                    /* Scrub probe */
                    lynx_scrub_request_t sreq = lynx::zero_init<lynx_scrub_request_t>();
                    sreq.mode = LYNX_SCRUB_FULL;
                    std::size_t sc_st = 0u, sc_sc = 0u;
                    const LynxResult sc_rc = lynx::bound<lynx_plan_scrub>(pb.plan, sreq, nullptr, sc_st, sc_sc);
                    PGO_CHECK(sc_rc == LYNX_SUCCESS || sc_rc == LYNX_UNSUPPORTED);
                    if (sc_rc == LYNX_SUCCESS) {
                        lynx::Workspace sc_sc_ws, sc_st_ws;
                        PGO_CHECK_OK(sc_sc_ws.allocate(sc_sc));
                        std::size_t sc_meas = 0u;
                        PGO_CHECK_OK(lynx::measure<lynx_plan_scrub>(pb.plan, sreq, nullptr, sc_sc_ws.borrow(), sc_meas));
                        PGO_CHECK_OK(sc_st_ws.allocate(sc_meas));
                        lynx::Schedule sc_sched;
                        PGO_CHECK_OK(lynx::prepare<lynx_plan_scrub>(
                            sc_sched, pb.plan, sreq, nullptr, sc_st_ws.borrow(), sc_sc_ws.borrow()));
                        lynx_io_info_t sc_info{};
                        PGO_CHECK_OK(lynx::io_plan_info(sc_sched, sc_info));
                        lynx_need_t need_sc{};
                        PGO_CHECK_OK(lynx::requirements(pb.plan, LYNX_OP_SCRUB, &sc_sched, nullptr, 1u, sc_info.source_count, need_sc));
                        ensure_ws(ws, need_sc.workspace_bytes);
                        std::vector<lynx_ro_t> sc_ro(sc_info.source_count);
                        for (std::size_t s = 0u; s < sc_info.source_count; ++s) {
                            const lynx_source_t& src = sc_info.sources[s];
                            sc_ro[s] = {shards[src.node].data() + static_cast<std::size_t>(src.off),
                                        static_cast<std::size_t>(src.len)};
                        }
                        lynx_scrub_result_t sres = lynx::zero_init<lynx_scrub_result_t>();
                        PGO_CHECK_OK(lynx::scrub(pb.plan, sc_sched, lynx::inputs(sc_ro), sres, lynx::exec(ws.borrow())));
                        PGO_CHECK(sres.verdict == LYNX_PASS);
                    }
                }
            }
        }
    }
}

/* ========================================================================== */
/* Family 3B: ALL 10 ARENA-PROMOTE LRC Contenders (1001..1009, 5B & 8B 1004)  */
/* ========================================================================== */
void train_lrc_arena_promote(const std::vector<LynxCpuIsa>& isas, uint32_t iters, bool smoke) {
    using namespace lynx_internal::lrc;
    struct ArenaSpec {
        LrcArenaVariant variant;
        uint32_t        k;
        uint32_t        l;
        uint32_t        r;
        Frob16KeyMode   key_mode;
    };
    const ArenaSpec specs[] = {
        {LRC_VAR_ARENA_AS_PACK4_LW,         16u, 2u, 4u, FROB16_KEY_5B_PACKED},
        {LRC_VAR_ARENA_AS_PACK4_RF,         16u, 2u, 4u, FROB16_KEY_5B_PACKED},
        {LRC_VAR_ARENA_FROB16_ONDEMAND,     32u, 4u, 4u, FROB16_KEY_5B_PACKED},
        {LRC_VAR_ARENA_FROB16_ORBIT_SORTED, 32u, 4u, 4u, FROB16_KEY_5B_PACKED},
        {LRC_VAR_ARENA_FROB16_ORBIT_SORTED, 32u, 4u, 4u, FROB16_KEY_8B_U64},
        {LRC_VAR_ARENA_D32_TRANSPOSE,       32u, 4u, 4u, FROB16_KEY_5B_PACKED},
        {LRC_VAR_ARENA_A32_TRANSPOSE,       32u, 4u, 4u, FROB16_KEY_5B_PACKED},
        {LRC_VAR_ARENA_D64_TRANSPOSE,       64u, 8u, 8u, FROB16_KEY_5B_PACKED},
        {LRC_VAR_ARENA_A64_TRANSPOSE,       64u, 8u, 8u, FROB16_KEY_5B_PACKED},
        {LRC_VAR_ARENA_SCALAR_64_8_8,       64u, 8u, 8u, FROB16_KEY_5B_PACKED}
    };

    /* Build 5B (8.89 MiB) and 8B (9.61 MiB) FROB16 orbit tables once; free scratch immediately. */
    lynx::Workspace frob5_ws, frob8_ws;
    Frob16OrbitTable frob5_tbl{}, frob8_tbl{};
    {
        const std::size_t sc_b = frob16_orbit_build_scratch_bytes();
        lynx::Workspace sc_ws;
        PGO_CHECK_OK(sc_ws.allocate(sc_b));

        const std::size_t s5 = frob16_orbit_storage_bytes(FROB16_KEY_5B_PACKED);
        PGO_CHECK_OK(frob5_ws.allocate(s5));
        PGO_CHECK_OK(frob16_orbit_table_build(
            FROB16_SEED_KUMMER_VK, FROB16_KEY_5B_PACKED,
            frob5_ws.data(), frob5_ws.size(), sc_ws.data(), sc_ws.size(), &frob5_tbl, nullptr));

        const std::size_t s8 = frob16_orbit_storage_bytes(FROB16_KEY_8B_U64);
        PGO_CHECK_OK(frob8_ws.allocate(s8));
        PGO_CHECK_OK(frob16_orbit_table_build(
            FROB16_SEED_KUMMER_VK, FROB16_KEY_8B_U64,
            frob8_ws.data(), frob8_ws.size(), sc_ws.data(), sc_ws.size(), &frob8_tbl, nullptr));
    }

    /* Strictly holdout-disjoint sizes (6144 hits 24B/48B small-plane coalescing on 1007/1008). */
    const std::vector<std::size_t> sizes = smoke
        ? std::vector<std::size_t>{6144u}
        : std::vector<std::size_t>{6144u, 12288u};

    for (std::size_t si = 0u; si < sizeof(specs) / sizeof(specs[0]); ++si) {
        ++g_contenders;
        const ArenaSpec& sp = specs[si];
        LrcPlan plan{};
        PGO_CHECK_OK(lrc_plan_init(sp.variant, sp.k, sp.l, sp.r, nullptr, &plan));
        if (sp.variant == LRC_VAR_ARENA_FROB16_ORBIT_SORTED) {
            const Frob16OrbitTable* tbl = (sp.key_mode == FROB16_KEY_5B_PACKED) ? &frob5_tbl : &frob8_tbl;
            PGO_CHECK_OK(lrc_plan_attach_frob16_orbit_table(&plan, tbl));
        }

        for (std::size_t sb : sizes) {
            const uint32_t n = plan.n;
            const std::size_t pkt_b = sb / plan.alpha;
            std::vector<std::vector<uint8_t>> shards(n, std::vector<uint8_t>(sb, 0u));
            for (uint32_t i = 0u; i < plan.k; ++i) {
                fill_bytes(shards[i].data(), sb, kSeedBase + 70000u + 1000u * si + i);
            }
            std::vector<const uint8_t*> d_ptrs(plan.k);
            std::vector<uint8_t*> l_ptrs(plan.l);
            std::vector<uint8_t*> g_ptrs(plan.r);
            std::vector<const uint8_t*> all_ptrs(n);
            for (uint32_t i = 0u; i < plan.k; ++i) d_ptrs[i] = shards[i].data();
            for (uint32_t i = 0u; i < plan.l; ++i) l_ptrs[i] = shards[plan.k + i].data();
            for (uint32_t i = 0u; i < plan.r; ++i) g_ptrs[i] = shards[plan.k + plan.l + i].data();
            for (uint32_t i = 0u; i < n; ++i)      all_ptrs[i] = shards[i].data();

            const std::size_t ws_b = std::max({
                lrc_workspace_bytes(&plan, LRC_OP_ENCODE, sb),
                lrc_workspace_bytes(&plan, LRC_OP_VERIFY, sb),
                lrc_workspace_bytes(&plan, LRC_OP_REPAIR_SUBPKT, sb),
                lrc_workspace_bytes(&plan, LRC_OP_DECODE, sb)
            });
            lynx::Workspace ws;
            ensure_ws(ws, ws_b);

            for (LynxCpuIsa isa : isas) {
                if (isa == LYNX_ISA_SCALAR && sb > 6144u) {
                    continue;
                }
                const uint32_t isa_iters = (isa == LYNX_ISA_SCALAR) ? 1u : iters;
                const lynx_internal::KernelTable* kt = lynx_internal::kernel_table_for_isa(isa);
                PGO_CHECK(kt != nullptr);

                for (uint32_t it = 0u; it < isa_iters; ++it) {
                    PGO_CHECK_OK(lrc_encode(&plan, kt, d_ptrs.data(), l_ptrs.data(), g_ptrs.data(), sb, ws.data(), ws.size()));
                }
                PGO_CHECK_OK(lrc_verify(&plan, kt, all_ptrs.data(), sb, ws.data(), ws.size()));

                /* Single data repair, single global parity repair, pair repair, multi-erasure decode */
                uint32_t g_a = 0u, g_b = 0u;
                bool has_a = false, has_b = false;
                for (uint32_t g = 0u; g < plan.l; ++g) {
                    if (plan.group_sizes[g] >= 2u) {
                        if (!has_a) { g_a = g; has_a = true; }
                        else { g_b = g; has_b = true; break; }
                    }
                }
                PGO_CHECK(has_a);
                const uint32_t a0 = plan.group_starts[g_a];
                const uint32_t a1 = a0 + 1u;
                std::vector<std::vector<uint32_t>> patterns = {
                    {a0},
                    {plan.k + plan.l},
                    {a0, a1}
                };
                if (has_b) {
                    const uint32_t b0 = plan.group_starts[g_b];
                    const uint32_t b1 = b0 + 1u;
                    patterns.push_back({a0, a1, b0, b1});
                } else {
                    patterns.push_back({a0, a1, plan.k + plan.l});
                }
                for (const auto& er : patterns) {
                    const uint32_t ec = static_cast<uint32_t>(er.size());
                    if (ec > plan.r) continue;
                    LrcRepairPlan rplan{};
                    PGO_CHECK_OK(lrc_plan_repair(&plan, er.data(), ec, &rplan));
                    std::vector<const uint8_t*> hp(static_cast<std::size_t>(n) * plan.alpha, nullptr);
                    for (uint32_t nd = 0u; nd < n; ++nd) {
                        for (uint32_t ps = 0u; ps < plan.alpha; ++ps) {
                            if (rplan.helper_mask[nd * plan.alpha + ps] != 0u) {
                                hp[nd * plan.alpha + ps] = shards[nd].data() + ps * pkt_b;
                            }
                        }
                    }
                    std::vector<std::vector<uint8_t>> rec(ec, std::vector<uint8_t>(sb, 0u));
                    std::vector<uint8_t*> rec_p(ec);
                    for (uint32_t j = 0u; j < ec; ++j) rec_p[j] = rec[j].data();
                    for (uint32_t it = 0u; it < ((ec == 1u) ? iters : 1u); ++it) {
                        PGO_CHECK_OK(lrc_repair_subpackets(
                            &plan, kt, er.data(), ec, hp.data(), rec_p.data(), sb, ws.data(), ws.size()));
                    }
                    for (uint32_t j = 0u; j < ec; ++j) {
                        PGO_CHECK(std::memcmp(rec[j].data(), shards[er[j]].data(), sb) == 0);
                    }
                }
            }
        }
    }
}

/* ========================================================================== */
/* Direct A1 Kernel & Public Helper Exercise (all host ISAs)                  */
/* ========================================================================== */
void train_direct_kernels_and_wire(const std::vector<LynxCpuIsa>& isas) {
    /* Public wire & helper coverage */
    {
        PGO_CHECK(lynx_abi_version() == LYNX_ABI_VERSION);
        lynx_config_t req = lynx::zero_init<lynx_config_t>();
        req.family      = LYNX_CODE_LRC;
        req.k           = 16u;
        req.l           = 2u;
        req.r           = 4u;
        req.shard_bytes = 49152ull; /* holdout-disjoint */
        lynx_workload_t wl = lynx::zero_init<lynx_workload_t>();
        wl.workload     = LYNX_OBJECT;
        wl.sector_bytes = 4096u;
        lynx_config_t rec = lynx::zero_init<lynx_config_t>();
        PGO_CHECK_OK(lynx_recommend_profile(&req, &wl, &rec));

        lynx_info_t info = lynx::zero_init<lynx_info_t>();
        PGO_CHECK_OK(lynx_describe(&rec, nullptr, LYNX_ISA_AUTO, &info));
        lynx_wire_header_t hdr{};
        PGO_CHECK_OK(lynx_wire_unpack(&info.wire, &hdr));
        lynx_wire_descriptor_t repacked{};
        PGO_CHECK_OK(lynx_wire_pack(&hdr, &repacked));
        PGO_CHECK(std::memcmp(info.wire.bytes, repacked.bytes, LYNX_WIRE_DESCRIPTOR_BYTES) == 0);
        lynx_config_t insp = lynx::zero_init<lynx_config_t>();
        PGO_CHECK_OK(lynx_inspect_wire(&info.wire, &insp));

        std::vector<uint8_t> a(6144u), b(6144u), d(6144u);
        fill_bytes(a.data(), a.size(), kSeedBase + 9001u);
        fill_bytes(b.data(), b.size(), kSeedBase + 9002u);
        PGO_CHECK_OK(lynx_xor_diff(a.data(), b.data(), d.data(), a.size()));
        for (std::size_t k = 0u; k < d.size(); ++k) {
            PGO_CHECK(d[k] == static_cast<uint8_t>(a[k] ^ b[k]));
        }
    }

    /* Exercise every kernel entry point across all host ISAs (incl. small-plane gf32_split) */
    const std::size_t n = 6144u;
    std::vector<std::vector<uint8_t>> ins(12u, std::vector<uint8_t>(n, 0u));
    std::vector<const uint8_t*> in_p(12u);
    for (std::size_t i = 0u; i < 12u; ++i) {
        fill_bytes(ins[i].data(), n, kSeedBase + 9100u + i);
        in_p[i] = ins[i].data();
    }
    std::vector<std::vector<uint8_t>> outs(4u, std::vector<uint8_t>(n, 0u));
    std::vector<uint8_t*> out_p(4u);
    for (std::size_t i = 0u; i < 4u; ++i) out_p[i] = outs[i].data();

    uint8_t  m8[4u * 12u];
    uint16_t m16[4u * 12u];
    uint32_t m32[4u * 12u];
    for (std::size_t i = 0u; i < 48u; ++i) {
        m8[i]  = static_cast<uint8_t>((i % 7u == 0u) ? 1u : ((i * 37u + 3u) & 0xFFu));
        m16[i] = static_cast<uint16_t>((i % 5u == 0u) ? 1u : ((i * 257u + 0x0103u) & 0xFFFFu));
        m32[i] = static_cast<uint32_t>(0x01020305u * static_cast<uint32_t>(i + 1u));
    }

    std::vector<uint8_t> aos(16u * 256u, 0u), aos_rt(16u * 256u, 0u);
    fill_bytes(aos.data(), aos.size(), kSeedBase + 9500u);
    std::vector<std::vector<uint8_t>> soa(16u, std::vector<uint8_t>(256u, 0u));
    std::vector<uint8_t*> soa_w(16u);
    std::vector<const uint8_t*> soa_r(16u);
    for (std::size_t i = 0u; i < 16u; ++i) {
        soa_w[i] = soa[i].data();
        soa_r[i] = soa[i].data();
    }

    for (LynxCpuIsa isa : isas) {
        const lynx_internal::KernelTable* kt = lynx_internal::kernel_table_for_isa(isa);
        PGO_CHECK(kt != nullptr);

        kt->xor_diff(in_p[0], in_p[1], out_p[0], n);
        kt->xor_acc(out_p[0], in_p[2], n);
        kt->xor_multi_region(out_p[0], in_p.data(), 4u, n, false);
        kt->xor_multi_region(out_p[0], in_p.data(), 8u, n, true);
        kt->xor_multi_region(out_p[0], in_p.data(), 12u, n, false);

        kt->gf8_mul(out_p[0], in_p[0], 0x53u, n);
        kt->gf8_muladd(out_p[0], in_p[1], 0xCAu, n);
        kt->gf8_muladd_4way(out_p[0], in_p[0], 0x13u, in_p[1], 0x27u, in_p[2], 0x9Du, in_p[3], 0xE1u, n);
        kt->gf8_lincomb(out_p[0], in_p.data(), m8, 12u, n, false);
        kt->gf8_mul_add_batch(m8, 4u, 12u, in_p.data(), out_p.data(), n, false);

        kt->gf16_mul(out_p[0], in_p[0], 0x1234u, n);
        kt->gf16_muladd(out_p[0], in_p[1], 0x5678u, n);
        kt->gf16_lincomb(out_p[0], in_p.data(), m16, 12u, n, false);
        kt->gf16_mul_add_batch(m16, 4u, 12u, in_p.data(), out_p.data(), n, false);

        kt->gf32_lincomb(out_p[0], in_p.data(), m32, 12u, n, false);
        kt->gf32_mul_add_batch(m32, 4u, 12u, in_p.data(), out_p.data(), n, false);
        kt->gf32_split_matvec(m32, 4u, 12u, in_p.data(), out_p.data(), 16u, 8u, false);
        kt->gf32_split_matvec(m32, 4u, 12u, in_p.data(), out_p.data(), 32u, 8u, true);
        kt->gf32_split_matvec(m32, 4u, 12u, in_p.data(), out_p.data(), 64u, 4u, false);
        kt->gf32_split_matvec(m32, 4u, 12u, in_p.data(), out_p.data(), 128u, 4u, true);

        kt->aos16_to_soa16(aos.data(), soa_w.data(), 256u);
        kt->soa16_to_aos16(soa_r.data(), aos_rt.data(), 256u);
        PGO_CHECK(std::memcmp(aos.data(), aos_rt.data(), aos.size()) == 0);
    }
}

} // namespace

int main(int argc, char** argv) {
    bool smoke = false;
    bool iters_explicit = false;
    uint32_t iters = 2u;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--smoke") {
            smoke = true;
        } else if (arg == "--iters" && i + 1 < argc) {
            const char* raw = argv[++i];
            if (raw[0] == '\0' || raw[0] < '0' || raw[0] > '9') {
                std::fprintf(stderr, "pgo_train_lynx: invalid --iters value '%s'\n", raw);
                return 2;
            }
            errno = 0;
            char* end = nullptr;
            const long v = std::strtol(raw, &end, 10);
            if (errno != 0 || end == raw || *end != '\0' || v < 1 || v > 100) {
                std::fprintf(stderr, "pgo_train_lynx: invalid --iters value '%s'\n", raw);
                return 2;
            }
            iters = static_cast<uint32_t>(v);
            iters_explicit = true;
        } else if (arg == "--help" || arg == "-h") {
            std::printf("Usage: %s [--smoke] [--iters N]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "pgo_train_lynx: unknown argument '%s'\n", arg.c_str());
            return 2;
        }
    }
    if (smoke && !iters_explicit) {
        iters = 1u;
    }

    const std::vector<LynxCpuIsa> isas = discover_host_isas(smoke);
    std::printf("[pgo_train_lynx] mode=%s iters=%u isas=%zu (",
                smoke ? "smoke" : "full", iters, isas.size());
    for (std::size_t i = 0u; i < isas.size(); ++i) {
        std::printf("%s%s", (i > 0u) ? "," : "", isa_label(isas[i]));
    }
    std::printf(")\n");
    std::fflush(stdout);

    train_direct_kernels_and_wire(isas);
    train_clay(isas, iters);
    train_cyclic(isas, iters);
    train_lrc_active(isas, iters);
    train_lrc_arena_promote(isas, iters, smoke);
    PGO_CHECK(g_contenders == 29u);

    const uint64_t peak_rss_kib = current_peak_rss_kib();
    const uint64_t mib_hundredths = (peak_rss_kib * 100ull + 512ull) / 1024ull;
    const unsigned long long mib_whole = static_cast<unsigned long long>(mib_hundredths / 100ull);
    const unsigned long long mib_frac  = static_cast<unsigned long long>(mib_hundredths % 100ull);

#if !LYNX_PGO_UNDER_SANITIZER
# if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    if (peak_rss_kib == 0ull) {
        std::fprintf(stderr, "pgo_train_lynx: FAIL unable to measure peak RSS (getrusage returned 0)\n");
        return 1;
    }
# endif
    if (peak_rss_kib > kRssCapKiB) {
        std::fprintf(stderr,
                     "pgo_train_lynx: FAIL peak RSS %llu.%02llu MiB exceeds 256.00 MiB cap!\n",
                     mib_whole, mib_frac);
        return 1;
    }
    std::printf("[pgo_train_lynx] PASS contenders=%u isas=%zu checks=%llu peak_rss=%llu.%02llu MiB (cap=256.00 MiB)\n",
                g_contenders, isas.size(), static_cast<unsigned long long>(g_checks), mib_whole, mib_frac);
#else
    std::printf("[pgo_train_lynx] PASS contenders=%u isas=%zu checks=%llu peak_rss=%llu.%02llu MiB (cap=256.00 MiB [sanitizer-exempt])\n",
                g_contenders, isas.size(), static_cast<unsigned long long>(g_checks), mib_whole, mib_frac);
#endif
    std::fflush(stdout);
    return 0;
}
