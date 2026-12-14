/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * test_a0_api.cpp — Comprehensive Public C++20 (<lynx/lynx.hpp>) End-to-End
 * API Verification Suite Against Compiled liblynx.so / liblynx.a (Zero Mocks).
 *
 * Covers ALL 13 active TIER-A v1.0 profiles across all three families:
 *   - Family 1 (Clay): 100 (Linear, Layout-6 Minimax, Sector-Aware), 101 (SHARED16)
 *   - Family 2 (Wide): 201 (DFT_G3), 202 (DFT_G4), 211 (F2_255), 212 (F2_257),
 *                      213 (F2_4369), 230 (Flat T16)
 *   - Family 3 (LRC):  300 (GF8 & GF16 Sum-Rank), 301 (Cauchy), 305 (1B h=3),
 *                      308 (1B h=4 Orbit), 309 (1B h=4 Shift4 alpha=4)
 * Plus A2 4 KiB coalescing & rebind_io, A3 SHA-256 STRIPE/LEAF VTC 1-bit-flip
 * zero-mutation gates, mandatory E-15 AUTH_PMDS security gates, segmented
 * scatter/gather + LYNX_ZERO views, repair_private / repair_flat / repair_batch,
 * and negative ABI/overlap/lifecycle/staleness checks.
 */

#include "lynx/lynx.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

namespace {

uint64_t g_checks = 0u;

#define REQ(cond, msg)                                                                  \
    do {                                                                                \
        ++g_checks;                                                                     \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));      \
            return false;                                                               \
        }                                                                               \
    } while (false)

#define REQ_RC(expr, expected, msg)                                                     \
    do {                                                                                \
        ++g_checks;                                                                     \
        const LynxResult _rc = (expr);                                                  \
        if (_rc != (expected)) {                                                        \
            std::fprintf(stderr, "FAIL [%s:%d] %s: got %d (%s), expected %d (%s)\n",    \
                         __FILE__, __LINE__, (msg),                                     \
                         _rc, lynx::result_string(_rc),                                 \
                         (expected), lynx::result_string(expected));                    \
            return false;                                                               \
        }                                                                               \
    } while (false)

void fill_pattern(std::vector<uint8_t>& buf, uint64_t seed) noexcept {
    uint64_t s = seed ^ UINT64_C(0x9E3779B97F4A7C15);
    for (std::size_t i = 0u; i < buf.size(); ++i) {
        s ^= s << 13u;
        s ^= s >> 7u;
        s ^= s << 17u;
        buf[i] = static_cast<uint8_t>((s + i * 31u) & 0xFFu);
    }
}

lynx_mask_t make_mask(std::span<const uint32_t> nodes) noexcept {
    lynx_mask_t m{};
    for (uint32_t nd : nodes) {
        m.words[nd >> 6u] |= (UINT64_C(1) << (nd & 63u));
    }
    return m;
}

bool mask_has(const lynx_mask_t& m, uint32_t bit) noexcept {
    return ((m.words[bit >> 6u] >> (bit & 63u)) & UINT64_C(1)) != 0u;
}

lynx_exec_t make_exec(
    lynx::Workspace&        ws,
    const lynx_integrity_t* auth = nullptr,
    lynx_diag_t*            diag = nullptr) noexcept {
    return lynx::exec(ws.borrow(), 1u, nullptr, nullptr, auth, diag);
}

bool ensure_ws(lynx::Workspace& ws, std::size_t bytes) noexcept {
    if (ws.size() >= bytes) {
        return true;
    }
    ws.reset();
    return ws.allocate(bytes) == LYNX_SUCCESS;
}

struct PlanBundle {
    lynx::Workspace arena;
    lynx::Plan      plan;
    lynx_info_t     info{};
};

bool create_plan_from_cfg(const lynx_config_t& cfg, PlanBundle& out,
                          LynxCpuIsa isa = LYNX_ISA_AUTO) noexcept {
    REQ_RC(lynx::describe(&cfg, nullptr, out.info, isa), LYNX_SUCCESS, "describe cfg");
    REQ_RC(out.arena.allocate(static_cast<std::size_t>(out.info.plan_bytes)),
           LYNX_SUCCESS, "alloc plan arena");
    REQ_RC(lynx::create(out.plan, out.arena.borrow(), &cfg, nullptr, isa),
           LYNX_SUCCESS, "create plan from cfg");
    lynx_info_t pinfo{};
    REQ_RC(lynx::plan_info(out.plan, pinfo), LYNX_SUCCESS, "plan_info");
    REQ(std::memcmp(pinfo.wire.bytes, out.info.wire.bytes, LYNX_WIRE_DESCRIPTOR_BYTES) == 0,
        "plan_info wire match");
    REQ(std::memcmp(pinfo.wire_hash.bytes, out.info.wire_hash.bytes, LYNX_HASH_BYTES) == 0,
        "plan_info wire_hash match");
    return true;
}

bool create_plan_from_wire(const lynx_wire_descriptor_t& wire, PlanBundle& out,
                           LynxCpuIsa isa = LYNX_ISA_AUTO) noexcept {
    REQ_RC(lynx::describe(nullptr, &wire, out.info, isa), LYNX_SUCCESS, "describe wire");
    REQ_RC(out.arena.allocate(static_cast<std::size_t>(out.info.plan_bytes)),
           LYNX_SUCCESS, "alloc wire plan arena");
    REQ_RC(lynx::create(out.plan, out.arena.borrow(), nullptr, &wire, isa),
           LYNX_SUCCESS, "create plan from wire");
    return true;
}

struct SchedBundle {
    lynx::Workspace storage;
    lynx::Workspace scratch;
    lynx::Schedule  sched;
    lynx_io_info_t  info{};
};

bool build_repair_schedule(
    const lynx::Plan&            plan,
    const lynx_repair_request_t& req,
    const lynx_io_limits_t*      limits,
    SchedBundle&                 out) noexcept {
    std::size_t bound_st = 0u, bound_sc = 0u;
    REQ_RC(lynx::bound<lynx_plan_repair>(plan, req, limits, bound_st, bound_sc),
           LYNX_SUCCESS, "repair BOUND");
    REQ(bound_st > 0u && bound_sc > 0u, "BOUND nonzero");
    REQ_RC(out.scratch.allocate(bound_sc), LYNX_SUCCESS, "alloc build scratch");

    std::size_t meas_st = 0u;
    REQ_RC(lynx::measure<lynx_plan_repair>(plan, req, limits, out.scratch.borrow(), meas_st),
           LYNX_SUCCESS, "repair MEASURE");
    REQ(meas_st > 0u && meas_st <= bound_st, "MEASURE <= BOUND");
    REQ_RC(out.storage.allocate(meas_st), LYNX_SUCCESS, "alloc sched storage");

    REQ_RC(lynx::prepare<lynx_plan_repair>(
               out.sched, plan, req, limits, out.storage.borrow(), out.scratch.borrow()),
           LYNX_SUCCESS, "repair BUILD");
    REQ_RC(lynx::io_plan_info(out.sched, out.info), LYNX_SUCCESS, "io_plan_info");
    return true;
}

bool verify_plane_slot_bijection(const lynx::Plan& plan, const lynx_info_t& info) noexcept {
    const uint32_t sample_nodes = (info.n < 8u) ? info.n : 8u;
    std::vector<uint8_t> seen(info.alpha, 0u);
    for (uint32_t nd = 0u; nd < sample_nodes; ++nd) {
        std::fill(seen.begin(), seen.end(), 0u);
        for (uint32_t z = 0u; z < info.alpha; ++z) {
            uint32_t phys = UINT32_MAX;
            REQ_RC(lynx::plane_slot(plan, nd, z, phys), LYNX_SUCCESS, "plane_slot");
            REQ(phys < info.alpha && seen[phys] == 0u, "plane_slot bijection");
            seen[phys] = 1u;
        }
    }
    return true;
}

/* Full end-to-end encode -> digest -> verify -> A2 coalesced repair -> VTC check on any profile. */
bool run_profile_roundtrip(
    const lynx_config_t&        cfg,
    std::span<const uint32_t>   erased,
    uint32_t                    repair_flags,
    LynxRepairMode              method,
    bool                        test_wire_reopen,
    bool                        test_exact_slots,
    bool                        test_vtc_flip,
    const char*                 label) noexcept {
    PlanBundle pb;
    if (!create_plan_from_cfg(cfg, pb)) return false;
    if (!verify_plane_slot_bijection(pb.plan, pb.info)) return false;

    PlanBundle wire_pb;
    if (test_wire_reopen) {
        if (!create_plan_from_wire(pb.info.wire, wire_pb)) return false;
        REQ(std::memcmp(wire_pb.info.wire_hash.bytes, pb.info.wire_hash.bytes, LYNX_HASH_BYTES) == 0,
            "wire reopen hash match");
    }
    const lynx::Plan& active_plan = test_wire_reopen ? wire_pb.plan : pb.plan;

    const uint32_t k = cfg.k;
    const uint32_t n = pb.info.n;
    const uint32_t par_cnt = n - k;
    const std::size_t sb = static_cast<std::size_t>(cfg.shard_bytes);

    std::vector<std::vector<uint8_t>> shards(n, std::vector<uint8_t>(sb, 0u));
    for (uint32_t i = 0u; i < k; ++i) {
        fill_pattern(shards[i], UINT64_C(0x1000) * cfg.profile + i * 17u + 3u);
    }

    std::vector<lynx_ro_t> data_ro(k);
    std::vector<lynx_rw_t> par_rw(par_cnt);
    std::vector<lynx_ro_t> all_ro(n);
    for (uint32_t i = 0u; i < k; ++i) {
        data_ro[i] = {shards[i].data(), sb};
    }
    for (uint32_t i = 0u; i < par_cnt; ++i) {
        par_rw[i] = {shards[k + i].data(), sb};
    }
    for (uint32_t i = 0u; i < n; ++i) {
        all_ro[i] = {shards[i].data(), sb};
    }

    /* Size and allocate execution workspace via lynx::requirements. */
    lynx_need_t need_enc{}, need_ver{};
    REQ_RC(lynx::requirements(active_plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, n, need_enc),
           LYNX_SUCCESS, label);
    REQ_RC(lynx::requirements(active_plan, LYNX_OP_VERIFY, nullptr, nullptr, 1u, n, need_ver),
           LYNX_SUCCESS, label);

    lynx::Workspace ws;
    std::size_t ws_sz = (need_enc.workspace_bytes > need_ver.workspace_bytes)
                            ? need_enc.workspace_bytes
                            : need_ver.workspace_bytes;
    REQ_RC(ws.allocate(ws_sz), LYNX_SUCCESS, "alloc encode/verify ws");

    const lynx_exec_t x = lynx::exec(ws.borrow());
    REQ_RC(lynx::encode(active_plan, lynx::inputs(data_ro), lynx::outputs(par_rw), x),
           LYNX_SUCCESS, label);

    /* Compute STRIPE-V1 digest and run authenticated + unauthenticated verify. */
    lynx_hash_t stripe_digest{};
    REQ_RC(lynx::digest(active_plan, lynx::inputs(data_ro), 77u, 5u, nullptr, stripe_digest, x),
           LYNX_SUCCESS, "stripe digest");

    REQ_RC(lynx::verify(active_plan, lynx::inputs(all_ro), x), LYNX_SUCCESS, "verify clean");

    lynx_integrity_t sauth = lynx::zero_init<lynx_integrity_t>();
    sauth.scheme          = LYNX_STRIPE_SHA256;
    sauth.stripe_id       = 77u;
    sauth.generation      = 5u;
    sauth.expected_digest = stripe_digest;
    const lynx_exec_t x_sauth = make_exec(ws, &sauth);
    REQ_RC(lynx::verify(active_plan, lynx::inputs(all_ro), x_sauth), LYNX_SUCCESS, "verify auth clean");

    /* Bad stripe digest MUST fail with LYNX_INTEGRITY_FAILURE even when parity holds! */
    lynx_integrity_t bad_sauth = sauth;
    bad_sauth.expected_digest.bytes[0] ^= 0x01u;
    const lynx_exec_t x_bad_sauth = make_exec(ws, &bad_sauth);
    REQ_RC(lynx::verify(active_plan, lynx::inputs(all_ro), x_bad_sauth),
           LYNX_INTEGRITY_FAILURE, "verify bad stripe digest");

    /* 1-bit corruption in parity MUST fail verify! */
    shards[n - 1u][sb - 1u] ^= 0x01u;
    REQ(lynx::verify(active_plan, lynx::inputs(all_ro), x) != LYNX_SUCCESS, "verify flipped parity");
    shards[n - 1u][sb - 1u] ^= 0x01u;

    /* Plan 4 KiB A2 coalesced repair. */
    lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
    rreq.method      = method;
    rreq.objective   = LYNX_MIN_BYTES;
    rreq.flags       = repair_flags;
    rreq.unavailable = make_mask(erased);
    rreq.wanted      = rreq.unavailable;
    rreq.trust       = LYNX_TRUST_INPUTS;
    rreq.route       = LYNX_DIRECT;

    SchedBundle sbund;
    if (!build_repair_schedule(active_plan, rreq, nullptr, sbund)) return false;
    REQ(sbund.info.output_count == erased.size(), "output_count == erased.size()");

    lynx_need_t need_rep{};
    REQ_RC(lynx::requirements(active_plan, LYNX_OP_REPAIR, &sbund.sched, nullptr, 1u,
                              sbund.info.source_count + erased.size(), need_rep),
           LYNX_SUCCESS, "repair requirements");
    REQ(ensure_ws(ws, need_rep.workspace_bytes), "realloc repair ws");

    /* Gather physical A2 sources from surviving shards ONLY (erased shards never touched!). */
    std::vector<std::vector<uint8_t>> src_storage(sbund.info.source_count);
    std::vector<lynx_ro_t> src_ro(sbund.info.source_count);
    for (std::size_t s = 0u; s < sbund.info.source_count; ++s) {
        const lynx_source_t& src = sbund.info.sources[s];
        REQ(!mask_has(rreq.unavailable, src.node), "source never reads erased node");
        src_storage[s].assign(static_cast<std::size_t>(src.len), 0xA5u);
        if (src.off < sb) {
            const std::size_t avail = sb - static_cast<std::size_t>(src.off);
            const std::size_t take  = (static_cast<std::size_t>(src.len) < avail)
                                          ? static_cast<std::size_t>(src.len)
                                          : avail;
            std::memcpy(src_storage[s].data(),
                        shards[src.node].data() + static_cast<std::size_t>(src.off),
                        take);
        }
        src_ro[s] = {src_storage[s].data(), src_storage[s].size()};
    }

    /* Compute expected LYNX-LEAF-V1 digests for each target shard (in ascending output order). */
    std::vector<lynx_leaf_t> leaves(sbund.info.output_count);
    for (std::size_t oi = 0u; oi < sbund.info.output_count; ++oi) {
        const lynx_range_t& out_rng = sbund.info.outputs[oi];
        std::array<lynx_ro_t, 1> leaf_buf{{{shards[out_rng.node].data(), sb}}};
        leaves[oi].generation = 5u;
        REQ_RC(lynx::digest(active_plan, lynx::inputs(leaf_buf), 77u, 5u, &out_rng,
                            leaves[oi].digest, lynx::exec(ws.borrow())),
               LYNX_SUCCESS, "compute target leaf digest");
    }

    lynx_integrity_t lauth = lynx::zero_init<lynx_integrity_t>();
    lauth.scheme     = LYNX_LEAF_SHA256;
    lauth.stripe_id  = 77u;
    lauth.generation = 5u;
    lauth.leaves     = leaves.data();
    lauth.leaf_count = leaves.size();

    std::vector<std::vector<uint8_t>> rec(sbund.info.output_count, std::vector<uint8_t>(sb, 0xCCu));
    std::vector<lynx_rw_t> rec_rw(sbund.info.output_count);
    for (std::size_t oi = 0u; oi < sbund.info.output_count; ++oi) {
        rec_rw[oi] = {rec[oi].data(), sb};
    }

    /* 1. Authenticated SOURCE_SLOTS repair with captured binding_hash. */
    const lynx_hash_t captured_binding = sbund.info.binding_hash;
    const lynx_in_t rep_in_src = lynx::inputs(src_ro, {}, &captured_binding);
    const lynx_out_t rep_out = lynx::outputs(rec_rw);
    lynx_diag_t diag = lynx::zero_init<lynx_diag_t>();
    REQ_RC(lynx::run(active_plan, sbund.sched, rep_in_src, rep_out,
                     make_exec(ws, &lauth, &diag)),
           LYNX_SUCCESS, label);
    REQ(diag.status == LYNX_SUCCESS, "diag.status == SUCCESS");
    for (std::size_t oi = 0u; oi < sbund.info.output_count; ++oi) {
        REQ(rec[oi] == shards[sbund.info.outputs[oi].node], "SOURCE_SLOTS bit-exact match");
    }

    /* 2. Stale binding_hash MUST return LYNX_STALE with ZERO output mutation! */
    lynx_hash_t stale_binding = captured_binding;
    stale_binding.bytes[31] ^= 0x80u;
    for (auto& r : rec) std::fill(r.begin(), r.end(), 0x5Au);
    const std::vector<std::vector<uint8_t>> snap_stale = rec;
    REQ_RC(lynx::run(active_plan, sbund.sched, lynx::inputs(src_ro, {}, &stale_binding),
                     rep_out, make_exec(ws, &lauth)),
           LYNX_STALE, "stale binding_hash rejected");
    REQ(rec == snap_stale, "zero mutation on LYNX_STALE");

    /* 3. A3 Leaf VTC 1-bit flip MUST fail with LYNX_INTEGRITY_FAILURE and ZERO mutation! */
    if (test_vtc_flip) {
        std::vector<lynx_leaf_t> bad_leaves = leaves;
        bad_leaves.back().digest.bytes[0] ^= 0x01u;
        lynx_integrity_t bad_lauth = lauth;
        bad_lauth.leaves = bad_leaves.data();
        for (auto& r : rec) std::fill(r.begin(), r.end(), 0xA5u);
        const std::vector<std::vector<uint8_t>> snap_vtc = rec;
        REQ_RC(lynx::run(active_plan, sbund.sched, rep_in_src, rep_out,
                         make_exec(ws, &bad_lauth)),
               LYNX_INTEGRITY_FAILURE, "VTC leaf 1-bit flip rejected");
        REQ(rec == snap_vtc, "zero mutation on VTC leaf failure");
    }

    /* 4. Optional EXACT_SLOTS repair path (binding == NULL). */
    if (test_exact_slots) {
        std::vector<std::vector<uint8_t>> ex_storage(sbund.info.exact_count);
        std::vector<lynx_ro_t> ex_ro(sbund.info.exact_count);
        for (std::size_t e = 0u; e < sbund.info.exact_count; ++e) {
            const lynx_range_t& ex = sbund.info.exact[e];
            ex_storage[e].resize(static_cast<std::size_t>(ex.len));
            std::memcpy(ex_storage[e].data(),
                        shards[ex.node].data() + static_cast<std::size_t>(ex.off),
                        static_cast<std::size_t>(ex.len));
            ex_ro[e] = {ex_storage[e].data(), ex_storage[e].size()};
        }
        for (auto& r : rec) std::fill(r.begin(), r.end(), 0x33u);
        REQ_RC(lynx::run(active_plan, sbund.sched, lynx::inputs(ex_ro), rep_out,
                         make_exec(ws, &lauth)),
               LYNX_SUCCESS, "EXACT_SLOTS repair");
        for (std::size_t oi = 0u; oi < sbund.info.output_count; ++oi) {
            REQ(rec[oi] == shards[sbund.info.outputs[oi].node], "EXACT_SLOTS bit-exact match");
        }
    }

    return true;
}

/* ========================================================================== */
/* Suite 1: A0 Baseline Checks (ABI, Workspace Move, Describe, Recommend, XOR)*/
/* ========================================================================== */

bool test_suite_1_a0_baseline() noexcept {
    REQ(lynx::abi_version() == LYNX_ABI_VERSION, "abi_version");
    REQ(std::strcmp(lynx::result_string(LYNX_SUCCESS), "LYNX_SUCCESS") == 0, "result_string");
    const LynxCpuIsa host_isa = lynx::detected_isa();
    REQ(host_isa >= LYNX_ISA_SCALAR && host_isa <= LYNX_ISA_NEON, "detected_isa");

    lynx::Workspace ws;
    REQ_RC(ws.allocate(1024u), LYNX_SUCCESS, "ws alloc");
    REQ(ws && ws.size() == 1024u, "ws valid");
    REQ((reinterpret_cast<std::uintptr_t>(ws.data()) % LYNX_ALIGNMENT) == 0u, "ws 64B aligned");
    lynx::Workspace ws_moved = std::move(ws);
    REQ(!ws && ws_moved && ws_moved.size() == 1024u, "ws move ctor");
    ws = std::move(ws_moved);
    REQ(ws && !ws_moved && ws.size() == 1024u, "ws move assign");

    const lynx_config_t cfg = lynx::make_config(
        LYNX_CODE_CLAY, LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR,
        10u, 4u, 0u, 1048576u);
    lynx_info_t info{};
    REQ_RC(lynx::describe(&cfg, nullptr, info), LYNX_SUCCESS, "describe clay 10+4");
    REQ(info.n == 14u && info.alpha == 256u, "clay 10+4 geometry");

    lynx_wire_header_t whdr{};
    lynx_wire_descriptor_t wdesc{};
    REQ_RC(lynx::wire_unpack(info.wire, whdr), LYNX_SUCCESS, "wire_unpack");
    REQ_RC(lynx::wire_pack(whdr, wdesc), LYNX_SUCCESS, "wire_pack");
    REQ(std::memcmp(wdesc.bytes, info.wire.bytes, sizeof(wdesc.bytes)) == 0, "wire roundtrip");

    lynx_config_t inspected{};
    REQ_RC(lynx::inspect_wire(wdesc, inspected), LYNX_SUCCESS, "inspect_wire");
    REQ(inspected.profile == LYNX_PROFILE_CLAY_STANDARD, "inspect profile");

    lynx_config_t rec = lynx::zero_init<lynx_config_t>();
    const lynx_workload_t empty_wl = lynx::zero_init<lynx_workload_t>();
    const lynx_config_t wide_req = lynx::make_config(
        LYNX_CODE_WIDE, LYNX_PROFILE_AUTO, LYNX_LAYOUT_AUTO, 64u, 16u, 0u, 16384u);
    lynx_workload_t wl = lynx::zero_init<lynx_workload_t>();
    wl.require_caps = LYNX_CAP_MDS | LYNX_CAP_BDD | LYNX_CAP_RANGE;
    REQ_RC(lynx::recommend_profile(wide_req, wl, rec), LYNX_SUCCESS, "recommend wide");
    REQ(rec.profile == LYNX_PROFILE_CYCLIC_F2_257, "recommend F2_257");

    const lynx_config_t clay_small = lynx::make_config(
        LYNX_CODE_CLAY, LYNX_PROFILE_AUTO, LYNX_LAYOUT_AUTO, 10u, 4u, 0u, 4096u);
    REQ_RC(lynx::recommend_profile(clay_small, empty_wl, rec), LYNX_SUCCESS, "recommend clay small");
    REQ(rec.profile == LYNX_CLAY_SHARED16, "recommend SHARED16");

    const lynx_config_t rack_req = lynx::make_config(
        LYNX_CODE_RACK, LYNX_PROFILE_AUTO, LYNX_LAYOUT_AUTO, 16u, 4u, 2u, 4096u);
    REQ_RC(lynx::recommend_profile(rack_req, empty_wl, rec), LYNX_UNSUPPORTED, "recommend rack");

    const lynx_config_t c308 = lynx::make_config(
        LYNX_CODE_LRC, LYNX_PROFILE_LRC_1BYTE_H4_ORBIT, LYNX_LAYOUT_LINEAR, 16u, 4u, 2u, 4096u);
    const lynx_config_t c309 = lynx::make_config(
        LYNX_CODE_LRC, LYNX_PROFILE_LRC_1BYTE_H4_SHIFT4, LYNX_LAYOUT_LINEAR, 16u, 4u, 2u, 4096u);
    lynx_info_t i308{}, i309{};
    REQ_RC(lynx::describe(&c308, nullptr, i308), LYNX_SUCCESS, "describe 308");
    REQ(i308.alpha == 1u && (i308.caps & LYNX_CAP_SAME_OFFSET) != 0u &&
        (i308.caps & LYNX_CAP_AUTH_PMDS) == 0u, "308 caps");
    REQ_RC(lynx::describe(&c309, nullptr, i309), LYNX_SUCCESS, "describe 309");
    REQ(i309.alpha == 4u && (i309.caps & LYNX_CAP_SAME_OFFSET) == 0u &&
        (i309.caps & LYNX_CAP_MR) != 0u, "309 caps");

    std::array<std::byte, 259> a{}, b{}, d{};
    for (std::size_t i = 0u; i < a.size(); ++i) {
        a[i] = static_cast<std::byte>((i * 13u + 7u) & 0xFFu);
        b[i] = static_cast<std::byte>((i * 29u + 3u) & 0xFFu);
    }
    REQ_RC(lynx::xor_diff(a, b, d), LYNX_SUCCESS, "xor_diff");
    for (std::size_t i = 0u; i < a.size(); ++i) {
        REQ(d[i] == (a[i] ^ b[i]), "xor_diff byte");
    }
    REQ_RC(lynx::xor_diff(a, a, a), LYNX_OVERLAP, "xor_diff 3-way overlap");
    std::array<std::byte, 128> short_buf{};
    REQ_RC(lynx::xor_diff(a, b, short_buf), LYNX_INVALID_SIZE, "xor_diff size mismatch");

    lynx::Plan empty_plan;
    lynx_ec_t ec = lynx::zero_init<lynx_ec_t>();
    ec.mode = LYNX_EC_AUTH_PMDS;
    lynx_error_report_t rep = lynx::zero_init<lynx_error_report_t>();
    const lynx_exec_t x = lynx::exec(ws.borrow());
    std::array<lynx_ro_t, 1> ro_b{{{a.data(), a.size()}}};
    std::array<lynx_rw_t, 1> rw_b{{{d.data(), d.size()}}};
    REQ_RC(lynx::locate(empty_plan, ec, lynx::inputs(ro_b), rep, x), LYNX_AUTH_REQUIRED, "preread locate");
    REQ_RC(lynx::correct(empty_plan, ec, lynx::outputs(rw_b), rep, x), LYNX_AUTH_REQUIRED, "preread correct");
    return true;
}

/* ========================================================================== */
/* Suite 2: Clay Family (100 Linear/Minimax/Sector-Aware + 101 SHARED16)      */
/* ========================================================================== */

bool test_suite_2_clay_e2e() noexcept {
    /* 2a. Clay 100 10+4 Linear + Layout-6 Minimax + 16+4 Sector-Aware. */
    {
        const lynx_config_t c100_lin = lynx::make_config(
            LYNX_CODE_CLAY, LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR, 10u, 4u, 0u, 16384u);
        const std::array<uint32_t, 1> e1{3u};
        const std::array<uint32_t, 4> e4{0u, 5u, 10u, 13u};
        if (!run_profile_roundtrip(c100_lin, e1, 0u, LYNX_REPAIR_AUTO, true, true, true, "Clay100 10+4 LIN single")) return false;
        if (!run_profile_roundtrip(c100_lin, e1, 0u, LYNX_FULL, false, true, false, "Clay100 10+4 LIN full")) return false;
        if (!run_profile_roundtrip(c100_lin, e4, 0u, LYNX_REPAIR_AUTO, false, true, true, "Clay100 10+4 LIN 4-erasure")) return false;
    }
    {
        const lynx_config_t c100_l6 = lynx::make_config(
            LYNX_CODE_CLAY, LYNX_PROFILE_CLAY_STANDARD, LYNX_HELPER_MINIMAX, 10u, 4u, 0u, 16384u);
        const std::array<uint32_t, 1> e1{7u};
        if (!run_profile_roundtrip(c100_l6, e1, 0u, LYNX_REPAIR_AUTO, true, false, true, "Clay100 10+4 L6 Minimax")) return false;
    }
    {
        const lynx_config_t c100_sa = lynx::make_config(
            LYNX_CODE_CLAY, LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_SECTOR_AWARE, 16u, 4u, 0u, 65536u);
        const std::array<uint32_t, 1> e1{2u};
        if (!run_profile_roundtrip(c100_sa, e1, 0u, LYNX_REPAIR_AUTO, true, false, true, "Clay100 16+4 SectorAware")) return false;
    }

    /* 2b. Clay 101 SHARED16 (6+4 & 10+4 SHARED_ROTATE): rebind_io, max_transfer,
     *     resident cache, repair_private, repair_flat, repair_batch, BDD locate/correct! */
    const lynx_config_t c101 = lynx::make_config(
        LYNX_CODE_CLAY, LYNX_CLAY_SHARED16, LYNX_SHARED_ROTATE, 10u, 4u, 0u, 8192u);
    {
        const std::array<uint32_t, 1> e1{4u};
        const std::array<uint32_t, 3> e3{1u, 9u, 12u};
        if (!run_profile_roundtrip(c101, e1, 0u, LYNX_REPAIR_AUTO, true, true, true, "SHARED16 10+4 single")) return false;
        if (!run_profile_roundtrip(c101, e3, 0u, LYNX_REPAIR_AUTO, false, true, true, "SHARED16 10+4 3-erasure")) return false;

        const lynx_config_t c101_6 = lynx::make_config(
            LYNX_CODE_CLAY, LYNX_CLAY_SHARED16, LYNX_SHARED_ROTATE, 6u, 4u, 0u, 4096u);
        const std::array<uint32_t, 1> e6{2u};
        if (!run_profile_roundtrip(c101_6, e6, LYNX_EQUAL_PACKED, LYNX_REPAIR_AUTO, true, true, true, "SHARED16 6+4 EQUAL_PACKED")) return false;
    }

    /* Deep feature test on SHARED16 10+4 @ 8192 B: node_info, rebind_io, max_transfer split,
     * resident slice, repair_flat, repair_batch (mixed good/bad leaf), BDD locate & correct! */
    PlanBundle pb;
    if (!create_plan_from_cfg(c101, pb)) return false;

    for (uint32_t nd = 0u; nd < pb.info.n; ++nd) {
        lynx_node_info_t ni{};
        REQ_RC(lynx::node_info(pb.plan, nd, ni), LYNX_SUCCESS, "Clay node_info");
        REQ(ni.kind == ((nd < 10u) ? LYNX_DATA : LYNX_GLOBAL), "Clay node kind");
        REQ(ni.local_group == LYNX_NONE, "Clay local_group NONE");
    }

    const std::size_t sb = 8192u;
    std::vector<std::vector<uint8_t>> shards(14u, std::vector<uint8_t>(sb, 0u));
    for (uint32_t i = 0u; i < 10u; ++i) fill_pattern(shards[i], 0xC101u + i * 29u);
    std::vector<lynx_ro_t> dro(10u), aro(14u);
    std::vector<lynx_rw_t> prw(4u), arw(14u);
    for (uint32_t i = 0u; i < 10u; ++i) dro[i] = {shards[i].data(), sb};
    for (uint32_t i = 0u; i < 4u; ++i)  prw[i] = {shards[10u + i].data(), sb};
    for (uint32_t i = 0u; i < 14u; ++i) {
        aro[i] = {shards[i].data(), sb};
        arw[i] = {shards[i].data(), sb};
    }

    lynx_need_t n_enc{}, n_cor{};
    REQ_RC(lynx::requirements(pb.plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 14u, n_enc), LYNX_SUCCESS, "req enc");
    REQ_RC(lynx::requirements(pb.plan, LYNX_OP_CORRECT, nullptr, nullptr, 1u, 14u, n_cor), LYNX_SUCCESS, "req cor");
    lynx::Workspace ws;
    REQ_RC(ws.allocate(n_enc.workspace_bytes > n_cor.workspace_bytes ? n_enc.workspace_bytes : n_cor.workspace_bytes),
           LYNX_SUCCESS, "ws clay deep");
    REQ_RC(lynx::encode(pb.plan, lynx::inputs(dro), lynx::outputs(prw), lynx::exec(ws.borrow())),
           LYNX_SUCCESS, "encode SHARED16 deep");

    lynx_hash_t stripe_digest{};
    REQ_RC(lynx::digest(pb.plan, lynx::inputs(dro), 99u, 7u, nullptr, stripe_digest, lynx::exec(ws.borrow())),
           LYNX_SUCCESS, "digest SHARED16");

    /* Plan default 4 KiB repair for node 2, then rebind_io with max_transfer=2048 + resident node 0! */
    const std::array<uint32_t, 1> er{2u};
    lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
    rreq.objective   = LYNX_MIN_BYTES;
    rreq.trust       = LYNX_TRUST_INPUTS;
    rreq.unavailable = make_mask(er);
    rreq.wanted      = rreq.unavailable;

    SchedBundle s_orig;
    if (!build_repair_schedule(pb.plan, rreq, nullptr, s_orig)) return false;

    lynx_range_t res_rng{0u, LYNX_STORED, 0u, sb};
    lynx_io_limits_t lim = lynx::zero_init<lynx_io_limits_t>();
    lim.policy         = LYNX_IO_MIN_BYTES;
    lim.sector_bytes   = 512u;
    lim.max_transfer   = 2048u;
    lim.resident       = &res_rng;
    lim.resident_count = 1u;

    SchedBundle s_rebound;
    std::size_t rb_st = 0u, rb_sc = 0u, rb_meas = 0u;
    REQ_RC(lynx::rebind_io_bound(pb.plan, s_orig.sched, &lim, rb_st, rb_sc), LYNX_SUCCESS, "rebind BOUND");
    REQ_RC(s_rebound.scratch.allocate(rb_sc), LYNX_SUCCESS, "rebind scratch");
    REQ_RC(lynx::rebind_io_measure(pb.plan, s_orig.sched, &lim, s_rebound.scratch.borrow(), rb_meas),
           LYNX_SUCCESS, "rebind MEASURE");
    REQ(rb_meas > 0u && rb_meas <= rb_st, "rebind MEASURE <= BOUND");
    REQ_RC(s_rebound.storage.allocate(rb_meas), LYNX_SUCCESS, "rebind storage");
    REQ_RC(lynx::rebind_io(s_rebound.sched, pb.plan, s_orig.sched, &lim,
                           s_rebound.storage.borrow(), s_rebound.scratch.borrow()),
           LYNX_SUCCESS, "rebind BUILD");
    REQ_RC(lynx::io_plan_info(s_rebound.sched, s_rebound.info), LYNX_SUCCESS, "rebind info");

    /* recipe_hash MUST stay identical while binding_hash changes! */
    REQ(std::memcmp(s_rebound.info.recipe_hash.bytes, s_orig.info.recipe_hash.bytes, LYNX_HASH_BYTES) == 0,
        "rebind recipe_hash invariant");
    REQ(std::memcmp(s_rebound.info.binding_hash.bytes, s_orig.info.binding_hash.bytes, LYNX_HASH_BYTES) != 0,
        "rebind binding_hash updated");
    REQ(s_rebound.info.cached_bytes > 0u, "rebind resident cached_bytes > 0");

    /* Execute rebound schedule via repair_flat (1 packed src buffer + piece tables + leaf auth)! */
    lynx_need_t n_rep{};
    REQ_RC(lynx::requirements(pb.plan, LYNX_OP_REPAIR, &s_rebound.sched, nullptr, 1u,
                              s_rebound.info.source_count + 4u, n_rep),
           LYNX_SUCCESS, "rebound requirements");
    REQ(ensure_ws(ws, n_rep.workspace_bytes), "realloc rebound ws");

    std::size_t packed_len = 0u;
    for (std::size_t s = 0u; s < s_rebound.info.source_count; ++s) {
        packed_len += static_cast<std::size_t>(s_rebound.info.sources[s].len);
    }
    std::vector<uint8_t> flat_src(packed_len, 0u);
    std::vector<lynx_piece_t> in_pcs(s_rebound.info.source_count);
    std::size_t off_cursor = 0u;
    for (std::size_t s = 0u; s < s_rebound.info.source_count; ++s) {
        const lynx_source_t& src = s_rebound.info.sources[s];
        const std::size_t slen = static_cast<std::size_t>(src.len);
        std::memcpy(flat_src.data() + off_cursor,
                    shards[src.node].data() + static_cast<std::size_t>(src.off), slen);
        in_pcs[s] = {static_cast<uint32_t>(s), 0u, 0u, static_cast<uint64_t>(off_cursor), src.len};
        off_cursor += slen;
    }
    std::vector<uint8_t> flat_dst(sb, 0xEEu);
    std::array<lynx_piece_t, 2> out_pcs{{
        {0u, 0u, 0u, 0u, sb / 2u},
        {0u, 0u, sb / 2u, sb / 2u, sb / 2u},
    }};
    lynx_leaf_t tgt_leaf{};
    tgt_leaf.generation = 7u;
    std::array<lynx_ro_t, 1> tbuf{{{shards[2u].data(), sb}}};
    REQ_RC(lynx::digest(pb.plan, lynx::inputs(tbuf), 99u, 7u, &s_rebound.info.outputs[0],
                        tgt_leaf.digest, lynx::exec(ws.borrow())),
           LYNX_SUCCESS, "flat leaf digest");
    std::array<lynx_leaf_t, 1> flat_leaves{{tgt_leaf}};

    REQ_RC(lynx::repair_flat(
               pb.plan, s_rebound.sched,
               std::as_bytes(std::span<const uint8_t>(flat_src)),
               in_pcs,
               std::as_writable_bytes(std::span<uint8_t>(flat_dst)),
               out_pcs,
               ws.borrow(),
               &s_rebound.info.binding_hash,
               99u, 7u, flat_leaves),
           LYNX_SUCCESS, "repair_flat rebound + split + resident + 2-piece out + leaf auth");
    REQ(flat_dst == shards[2u], "repair_flat bit-exact");

    /* repair_batch with 2 jobs (job 0 valid leaf, job 1 corrupted leaf -> 0 mutation on job 1!). */
    std::vector<uint8_t> b_out0(sb, 0x11u), b_out1(sb, 0x22u);
    const std::vector<uint8_t> b_out1_snap = b_out1;
    std::array<lynx_ro_t, 1> b_src_ro{{{flat_src.data(), flat_src.size()}}};
    std::array<lynx_rw_t, 1> b_dst0_rw{{{b_out0.data(), sb}}};
    std::array<lynx_rw_t, 1> b_dst1_rw{{{b_out1.data(), sb}}};
    const lynx_in_t  b_in = lynx::inputs(b_src_ro, in_pcs, &s_rebound.info.binding_hash);
    const lynx_out_t b_o0 = lynx::outputs(b_dst0_rw);
    const lynx_out_t b_o1 = lynx::outputs(b_dst1_rw);

    lynx_leaf_t bad_leaf = tgt_leaf;
    bad_leaf.digest.bytes[0] ^= 0xFFu;
    lynx_integrity_t a0 = lynx::zero_init<lynx_integrity_t>();
    a0.scheme = LYNX_LEAF_SHA256; a0.stripe_id = 99u; a0.generation = 7u;
    a0.leaves = &tgt_leaf; a0.leaf_count = 1u;
    lynx_integrity_t a1 = a0; a1.leaves = &bad_leaf;

    const lynx_exec_t bx0 = make_exec(ws, &a0);
    const lynx_exec_t bx1 = make_exec(ws, &a1);
    lynx_job_t j0 = lynx::zero_init<lynx_job_t>();
    j0.in = &b_in; j0.out = &b_o0; j0.exec = &bx0;
    lynx_job_t j1 = lynx::zero_init<lynx_job_t>();
    j1.in = &b_in; j1.out = &b_o1; j1.exec = &bx1;
    std::array<const lynx_job_t*, 2> jobs{{&j0, &j1}};
    std::array<LynxResult, 2> statuses{{LYNX_INTERNAL_ERROR, LYNX_INTERNAL_ERROR}};
    REQ_RC(lynx::repair_batch(pb.plan, s_rebound.sched, jobs, statuses),
           LYNX_INTEGRITY_FAILURE, "repair_batch mixed");
    REQ(statuses[0] == LYNX_SUCCESS && statuses[1] == LYNX_INTEGRITY_FAILURE, "batch statuses");
    REQ(b_out0 == shards[2u], "batch job 0 bit-exact");
    REQ(b_out1 == b_out1_snap, "batch job 1 zero mutation on VTC failure");

    /* Cross-job output overlap in repair_batch -> LYNX_OVERLAP with ZERO mutation on either job or statuses! */
    std::fill(b_out0.begin(), b_out0.end(), 0x44u);
    const std::vector<uint8_t> ov_b_snap = b_out0;
    lynx_job_t j_ov1 = j0;
    std::array<const lynx_job_t*, 2> ov_jobs{{&j0, &j_ov1}};
    std::array<LynxResult, 2> ov_st{{LYNX_INTERNAL_ERROR, LYNX_INTERNAL_ERROR}};
    REQ_RC(lynx::repair_batch(pb.plan, s_rebound.sched, ov_jobs, ov_st),
           LYNX_OVERLAP, "repair_batch cross-job output overlap");
    REQ(b_out0 == ov_b_snap && ov_st[0] == LYNX_INTERNAL_ERROR && ov_st[1] == LYNX_INTERNAL_ERROR,
        "repair_batch zero mutation on cross-job overlap");

    /* Clay BDD locate + correct (2 silent errors + STRIPE_SHA256 VTC, plus max_errors cap & AUTH_PMDS reject!). */
    const std::vector<std::vector<uint8_t>> clean_shards = shards;
    shards[1u][100u] ^= 0x3Cu;
    shards[8u][7000u] ^= 0xA1u;

    lynx_integrity_t sauth = lynx::zero_init<lynx_integrity_t>();
    sauth.scheme = LYNX_STRIPE_SHA256; sauth.stripe_id = 99u; sauth.generation = 7u;
    sauth.expected_digest = stripe_digest;

    /* AUTH_PMDS / AUTH_MK MUST return LYNX_UNSUPPORTED on Clay (even with valid STRIPE_SHA256!). */
    lynx_ec_t ec_pmds = lynx::zero_init<lynx_ec_t>();
    ec_pmds.mode = LYNX_EC_AUTH_PMDS;
    lynx_error_report_t rep = lynx::zero_init<lynx_error_report_t>();
    REQ_RC(lynx::correct(pb.plan, ec_pmds, lynx::outputs(arw), rep, make_exec(ws, &sauth)),
           LYNX_UNSUPPORTED, "Clay AUTH_PMDS rejected");
    ec_pmds.mode = LYNX_EC_AUTH_MK;
    REQ_RC(lynx::correct(pb.plan, ec_pmds, lynx::outputs(arw), rep, make_exec(ws, &sauth)),
           LYNX_UNSUPPORTED, "Clay AUTH_MK rejected");

    /* max_errors = 1 cap rejects 2 silent errors with ZERO mutation! */
    lynx_ec_t ec_cap1 = lynx::zero_init<lynx_ec_t>();
    ec_cap1.mode = LYNX_EC_BOUNDED_DISTANCE;
    ec_cap1.max_errors = 1u;
    const std::vector<std::vector<uint8_t>> corrupted_snap = shards;
    REQ_RC(lynx::correct(pb.plan, ec_cap1, lynx::outputs(arw), rep, make_exec(ws, &sauth)),
           LYNX_UNCORRECTABLE, "Clay max_errors=1 cap");
    REQ(shards == corrupted_snap, "Clay zero mutation on max_errors cap");

    /* Full-radius BDD locate (non-mutating!) then correct (atomic VTC!). */
    lynx_ec_t ec_bdd = lynx::zero_init<lynx_ec_t>();
    ec_bdd.mode = LYNX_EC_BOUNDED_DISTANCE;
    REQ_RC(lynx::locate(pb.plan, ec_bdd, lynx::inputs(aro), rep, make_exec(ws, &sauth)),
           LYNX_SUCCESS, "Clay BDD locate 2 errors");
    REQ(rep.errors == 2u && rep.authenticated == 1u &&
        mask_has(rep.error_nodes, 1u) && mask_has(rep.error_nodes, 8u), "Clay locate report");
    REQ(shards == corrupted_snap, "Clay locate never mutates input");

    /* Bad digest on BDD correct MUST reject with LYNX_INTEGRITY_FAILURE and ZERO mutation! */
    lynx_integrity_t bad_sauth = sauth;
    bad_sauth.expected_digest.bytes[15] ^= 0x01u;
    REQ_RC(lynx::correct(pb.plan, ec_bdd, lynx::outputs(arw), rep, make_exec(ws, &bad_sauth)),
           LYNX_INTEGRITY_FAILURE, "Clay BDD bad stripe digest");
    REQ(shards == corrupted_snap, "Clay zero mutation on bad stripe digest");

    REQ_RC(lynx::correct(pb.plan, ec_bdd, lynx::outputs(arw), rep, make_exec(ws, &sauth)),
           LYNX_SUCCESS, "Clay BDD correct 2 errors");
    REQ(shards == clean_shards, "Clay BDD healed bit-exact");
    return true;
}

/* ========================================================================== */
/* Suite 3: Cyclic & Flat Wide Family (201, 202, 211, 212, 213, 230)          */
/* ========================================================================== */

bool test_suite_3_cyclic_e2e() noexcept {
    /* 3a. Profile 201 DFT_G3 (64+16 GRAY_BUCKET + LINEAR + Row-15 LYNX_WITNESS). */
    const lynx_config_t c201 = lynx::make_config(
        LYNX_CODE_WIDE, LYNX_PROFILE_CYCLIC_DFT_G3, LYNX_LAYOUT_GRAY_BUCKET, 64u, 16u, 0u, 14400u);
    {
        const std::array<uint32_t, 1> e1{7u};
        const std::array<uint32_t, 3> e3{0u, 33u, 75u};
        if (!run_profile_roundtrip(c201, e1, LYNX_WITNESS, LYNX_REPAIR_AUTO, true, true, true, "DFT_G3 64+16 witness")) return false;
        if (!run_profile_roundtrip(c201, e3, 0u, LYNX_REPAIR_AUTO, false, false, true, "DFT_G3 64+16 3-erasure")) return false;
    }

    /* Row-15 LYNX_WITNESS negative test: corrupting a helper byte MUST fail with ZERO mutation! */
    {
        PlanBundle pb;
        if (!create_plan_from_cfg(c201, pb)) return false;
        const std::size_t sb = 14400u;
        std::vector<std::vector<uint8_t>> shards(80u, std::vector<uint8_t>(sb, 0u));
        for (uint32_t i = 0u; i < 64u; ++i) fill_pattern(shards[i], 0x201u + i * 19u);
        std::vector<lynx_ro_t> dro(64u);
        std::vector<lynx_rw_t> prw(16u);
        for (uint32_t i = 0u; i < 64u; ++i) dro[i] = {shards[i].data(), sb};
        for (uint32_t i = 0u; i < 16u; ++i) prw[i] = {shards[64u + i].data(), sb};

        lynx_need_t n_enc{};
        REQ_RC(lynx::requirements(pb.plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 80u, n_enc), LYNX_SUCCESS, "201 req enc");
        lynx::Workspace ws;
        REQ_RC(ws.allocate(n_enc.workspace_bytes), LYNX_SUCCESS, "201 enc ws");
        REQ_RC(lynx::encode(pb.plan, lynx::inputs(dro), lynx::outputs(prw), lynx::exec(ws.borrow())),
               LYNX_SUCCESS, "201 encode witness test");

        const std::array<uint32_t, 1> er{5u};
        lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
        rreq.objective   = LYNX_MIN_BYTES;
        rreq.flags       = LYNX_WITNESS;
        rreq.trust       = LYNX_TRUST_INPUTS;
        rreq.unavailable = make_mask(er);
        rreq.wanted      = rreq.unavailable;

        SchedBundle sbund;
        if (!build_repair_schedule(pb.plan, rreq, nullptr, sbund)) return false;
        REQ(sbund.info.witness_kind == LYNX_UNUSED_ROW, "201 witness_kind == UNUSED_ROW");

        lynx_need_t n_rep{};
        REQ_RC(lynx::requirements(pb.plan, LYNX_OP_REPAIR, &sbund.sched, nullptr, 1u,
                                  sbund.info.source_count + 1u, n_rep), LYNX_SUCCESS, "201 req rep");
        REQ(ensure_ws(ws, n_rep.workspace_bytes), "201 rep ws");

        std::vector<std::vector<uint8_t>> src_mem(sbund.info.source_count);
        std::vector<lynx_ro_t> src_ro(sbund.info.source_count);
        for (std::size_t s = 0u; s < sbund.info.source_count; ++s) {
            const lynx_source_t& src = sbund.info.sources[s];
            src_mem[s].assign(static_cast<std::size_t>(src.len), 0xA5u);
            if (src.off < sb) {
                const std::size_t avail = sb - static_cast<std::size_t>(src.off);
                const std::size_t take  = (static_cast<std::size_t>(src.len) < avail)
                                              ? static_cast<std::size_t>(src.len)
                                              : avail;
                std::memcpy(src_mem[s].data(),
                            shards[src.node].data() + static_cast<std::size_t>(src.off),
                            take);
            }
            src_ro[s] = {src_mem[s].data(), src_mem[s].size()};
        }
        /* Flip 1 byte in an exact mapped slice of a cross-group helper (c = beta_j^15 ^ beta_target^15 != 0)
         * -> Row-15 witness MUST catch it with 0 output writes! */
        lynx_node_info_t tgt_ni = lynx::zero_init<lynx_node_info_t>();
        REQ_RC(lynx::node_info(pb.plan, 5u, tgt_ni), LYNX_SUCCESS, "201 tgt node_info");
        bool flipped = false;
        for (std::size_t k = 0u; k < sbund.info.map_count && !flipped; ++k) {
            const lynx_piece_t& mp = sbund.info.map[k];
            if (mp.buffer == LYNX_ZERO || mp.len == 0u) continue;
            const uint32_t hnode = sbund.info.exact[mp.slot].node;
            lynx_node_info_t h_ni = lynx::zero_init<lynx_node_info_t>();
            REQ_RC(lynx::node_info(pb.plan, hnode, h_ni), LYNX_SUCCESS, "201 helper node_info");
            if (h_ni.repair_group != tgt_ni.repair_group) {
                src_mem[mp.buffer][static_cast<std::size_t>(mp.buffer_off)] ^= 0x01u;
                flipped = true;
            }
        }
        REQ(flipped, "found cross-group mapped helper byte for Row-15 witness");
        std::vector<uint8_t> rec(sb, 0x77u);
        const std::vector<uint8_t> rec_snap = rec;
        std::array<lynx_rw_t, 1> rec_rw{{{rec.data(), sb}}};
        lynx_diag_t diag = lynx::zero_init<lynx_diag_t>();
        REQ_RC(lynx::run(pb.plan, sbund.sched, lynx::inputs(src_ro, {}, &sbund.info.binding_hash),
                         lynx::outputs(rec_rw), make_exec(ws, nullptr, &diag)),
               LYNX_INTEGRITY_FAILURE, "201 Row-15 witness catches helper corruption");
        REQ(rec == rec_snap, "201 zero mutation on witness failure");
        REQ(diag.witness_kind == LYNX_UNUSED_ROW && diag.status == LYNX_INTEGRITY_FAILURE, "201 diag witness");
    }

    /* 3b. Profile 202 DFT_G4 (64+16 GRAY_BUCKET @ 216,000 B). */
    {
        const lynx_config_t c202 = lynx::make_config(
            LYNX_CODE_WIDE, LYNX_PROFILE_CYCLIC_DFT_G4, LYNX_LAYOUT_GRAY_BUCKET, 64u, 16u, 0u, 216000u);
        const std::array<uint32_t, 1> e1{12u};
        if (!run_profile_roundtrip(c202, e1, LYNX_WITNESS, LYNX_REPAIR_AUTO, true, false, true, "DFT_G4 64+16 single")) return false;
    }

    /* 3c. Profiles 211 (F2_255), 212 (F2_257), 213 (F2_4369). */
    {
        const lynx_config_t c211 = lynx::make_config(
            LYNX_CODE_WIDE, LYNX_PROFILE_CYCLIC_F2_255, LYNX_LAYOUT_LINEAR, 64u, 16u, 0u, 8192u);
        const std::array<uint32_t, 1> e1{9u};
        if (!run_profile_roundtrip(c211, e1, 0u, LYNX_REPAIR_AUTO, true, true, true, "F2_255 64+16 single")) return false;

        const lynx_config_t c212 = lynx::make_config(
            LYNX_CODE_WIDE, LYNX_PROFILE_CYCLIC_F2_257, LYNX_LAYOUT_LINEAR, 64u, 16u, 0u, 16384u);
        const std::array<uint32_t, 1> e2{15u};
        if (!run_profile_roundtrip(c212, e2, 0u, LYNX_REPAIR_AUTO, true, true, true, "F2_257 64+16 single")) return false;

        const lynx_config_t c213 = lynx::make_config(
            LYNX_CODE_WIDE, LYNX_PROFILE_CYCLIC_F2_4369, LYNX_LAYOUT_LINEAR, 64u, 16u, 0u, 262144u);
        const std::array<uint32_t, 1> e3{22u};
        if (!run_profile_roundtrip(c213, e3, 0u, LYNX_REPAIR_AUTO, false, false, true, "F2_4369 64+16 single")) return false;
    }

    /* 3d. Profile 230 Flat T16 (64+16 @ 65,536 B: 0-overread 4 KiB planes!):
     *     single (8.6875S = 139 planes), cross-group pair (268 planes), same-group pair (970 planes), 4-erasure! */
    {
        const lynx_config_t c230 = lynx::make_config(
            LYNX_CODE_WIDE, LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR, 64u, 16u, 0u, 65536u);
        const std::array<uint32_t, 1> e1{5u};
        const std::array<uint32_t, 2> e_cross{0u, 1u};   /* groups 0 & 1 -> cross-group */
        const std::array<uint32_t, 2> e_same{0u, 16u};   /* both group 0 -> same-group  */
        const std::array<uint32_t, 4> e4{3u, 19u, 64u, 79u};
        if (!run_profile_roundtrip(c230, e1, 0u, LYNX_SINGLE, true, true, true, "FlatT16 single")) return false;
        if (!run_profile_roundtrip(c230, e_cross, 0u, LYNX_PAIR, false, true, true, "FlatT16 cross-pair")) return false;
        if (!run_profile_roundtrip(c230, e_same, 0u, LYNX_PAIR, false, false, true, "FlatT16 same-pair")) return false;
        if (!run_profile_roundtrip(c230, e4, 0u, LYNX_FULL, false, false, false, "FlatT16 4-erasure")) return false;
    }

    /* 3e. Cyclic BDD locate/correct on 212 (F2_257) + Flat T16 230 BDD rejection vs erasure VTC! */
    {
        const lynx_config_t c212 = lynx::make_config(
            LYNX_CODE_WIDE, LYNX_PROFILE_CYCLIC_F2_257, LYNX_LAYOUT_LINEAR, 64u, 16u, 0u, 16384u);
        PlanBundle pb;
        if (!create_plan_from_cfg(c212, pb)) return false;
        const std::size_t sb = 16384u;
        std::vector<std::vector<uint8_t>> shards(80u, std::vector<uint8_t>(sb, 0u));
        for (uint32_t i = 0u; i < 64u; ++i) fill_pattern(shards[i], 0x212Bu + i * 11u);
        std::vector<lynx_ro_t> dro(64u), aro(80u);
        std::vector<lynx_rw_t> prw(16u), arw(80u);
        for (uint32_t i = 0u; i < 64u; ++i) dro[i] = {shards[i].data(), sb};
        for (uint32_t i = 0u; i < 16u; ++i) prw[i] = {shards[64u + i].data(), sb};
        for (uint32_t i = 0u; i < 80u; ++i) { aro[i] = {shards[i].data(), sb}; arw[i] = {shards[i].data(), sb}; }

        lynx_need_t n_cor{};
        REQ_RC(lynx::requirements(pb.plan, LYNX_OP_CORRECT, nullptr, nullptr, 1u, 80u, n_cor), LYNX_SUCCESS, "212 req cor");
        lynx::Workspace ws;
        REQ_RC(ws.allocate(n_cor.workspace_bytes), LYNX_SUCCESS, "212 cor ws");
        REQ_RC(lynx::encode(pb.plan, lynx::inputs(dro), lynx::outputs(prw), lynx::exec(ws.borrow())), LYNX_SUCCESS, "212 enc");
        lynx_hash_t sd{};
        REQ_RC(lynx::digest(pb.plan, lynx::inputs(dro), 212u, 1u, nullptr, sd, lynx::exec(ws.borrow())), LYNX_SUCCESS, "212 dig");
        lynx_integrity_t sauth = lynx::zero_init<lynx_integrity_t>();
        sauth.scheme = LYNX_STRIPE_SHA256; sauth.stripe_id = 212u; sauth.generation = 1u; sauth.expected_digest = sd;

        const std::vector<std::vector<uint8_t>> clean = shards;
        /* Inject 2 erasures + 2 silent errors (2*2 + 2 = 6 <= 16)! */
        const std::array<uint32_t, 2> era{4u, 70u};
        std::fill(shards[4u].begin(), shards[4u].end(), 0u);
        std::fill(shards[70u].begin(), shards[70u].end(), 0u);
        shards[17u][500u] ^= 0x44u;
        shards[61u][12000u] ^= 0x99u;

        lynx_ec_t ec = lynx::zero_init<lynx_ec_t>();
        ec.mode   = LYNX_EC_BOUNDED_DISTANCE;
        ec.erased = make_mask(era);
        lynx_error_report_t rep = lynx::zero_init<lynx_error_report_t>();

        /* Locate accepts NULL for erased slots! */
        std::vector<lynx_ro_t> loc_ro = aro;
        loc_ro[4u]  = {nullptr, 0u};
        loc_ro[70u] = {nullptr, 0u};
        REQ_RC(lynx::locate(pb.plan, ec, lynx::inputs(loc_ro), rep, make_exec(ws, &sauth)),
               LYNX_SUCCESS, "212 BDD locate NULL erased + 2 silent");
        REQ(rep.errors == 2u && rep.erasures == 2u && rep.authenticated == 1u &&
            mask_has(rep.error_nodes, 17u) && mask_has(rep.error_nodes, 61u), "212 locate report");

        REQ_RC(lynx::correct(pb.plan, ec, lynx::outputs(arw), rep, make_exec(ws, &sauth)),
               LYNX_SUCCESS, "212 BDD correct");
        REQ(shards == clean, "212 BDD healed bit-exact");
    }

    {
        /* Flat T16 230: BDD silent errors rejected (LYNX_UNSUPPORTED), erasure VTC succeeds! */
        const lynx_config_t c230 = lynx::make_config(
            LYNX_CODE_WIDE, LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR, 64u, 16u, 0u, 4096u);
        PlanBundle pb;
        if (!create_plan_from_cfg(c230, pb)) return false;
        const std::size_t sb = 4096u;
        std::vector<std::vector<uint8_t>> shards(80u, std::vector<uint8_t>(sb, 0u));
        for (uint32_t i = 0u; i < 64u; ++i) fill_pattern(shards[i], 0x230Eu + i * 7u);
        std::vector<lynx_ro_t> dro(64u);
        std::vector<lynx_rw_t> prw(16u), arw(80u);
        for (uint32_t i = 0u; i < 64u; ++i) dro[i] = {shards[i].data(), sb};
        for (uint32_t i = 0u; i < 16u; ++i) prw[i] = {shards[64u + i].data(), sb};
        for (uint32_t i = 0u; i < 80u; ++i) arw[i] = {shards[i].data(), sb};

        lynx_need_t n_cor{};
        REQ_RC(lynx::requirements(pb.plan, LYNX_OP_CORRECT, nullptr, nullptr, 1u, 80u, n_cor), LYNX_SUCCESS, "230 req cor");
        lynx::Workspace ws;
        REQ_RC(ws.allocate(n_cor.workspace_bytes), LYNX_SUCCESS, "230 cor ws");
        REQ_RC(lynx::encode(pb.plan, lynx::inputs(dro), lynx::outputs(prw), lynx::exec(ws.borrow())), LYNX_SUCCESS, "230 enc");

        lynx_ec_t ec_bdd_bad = lynx::zero_init<lynx_ec_t>();
        ec_bdd_bad.mode = LYNX_EC_BOUNDED_DISTANCE;
        ec_bdd_bad.max_errors = 1u;
        lynx_error_report_t rep = lynx::zero_init<lynx_error_report_t>();
        REQ_RC(lynx::correct(pb.plan, ec_bdd_bad, lynx::outputs(arw), rep, lynx::exec(ws.borrow())),
               LYNX_UNSUPPORTED, "FlatT16 BDD max_errors>0 rejected");

        const std::vector<std::vector<uint8_t>> clean = shards;
        const std::array<uint32_t, 2> era{10u, 65u};
        std::fill(shards[10u].begin(), shards[10u].end(), 0xAAu);
        std::fill(shards[65u].begin(), shards[65u].end(), 0xBBu);
        lynx_ec_t ec_er = lynx::zero_init<lynx_ec_t>();
        ec_er.mode = LYNX_EC_BOUNDED_DISTANCE;
        ec_er.erased = make_mask(era);
        REQ_RC(lynx::correct(pb.plan, ec_er, lynx::outputs(arw), rep, lynx::exec(ws.borrow())),
               LYNX_SUCCESS, "FlatT16 erasure-only VTC correct");
        REQ(shards == clean && rep.erasures == 2u && rep.errors == 0u, "FlatT16 erasure VTC exact");
    }

    return true;
}

/* ========================================================================== */
/* Suite 4: Active LRC (300, 301, 305, 308, 309) + Mandatory E-15 Security    */
/* ========================================================================== */

bool test_suite_4_lrc_e2e_and_e15() noexcept {
    /* 4a. Roundtrips on all 5 active LRC profiles (incl. 300 GF8 & GF16, 301, 305, 308, 309 alpha=4). */
    const lynx_config_t c300_f8 = lynx::make_config(
        LYNX_CODE_LRC, LYNX_LRC_MR_SUMRANK, LYNX_LAYOUT_LINEAR, 12u, 2u, 2u, 4096u);
    const lynx_config_t c300_f16 = lynx::make_config(
        LYNX_CODE_LRC, LYNX_LRC_MR_SUMRANK, LYNX_LAYOUT_LINEAR, 16u, 4u, 2u, 4096u);
    const lynx_config_t c301 = lynx::make_config(
        LYNX_CODE_LRC, LYNX_LRC_CAUCHY_OPT_DIST, LYNX_LAYOUT_LINEAR, 12u, 4u, 2u, 4096u);
    const lynx_config_t c305 = lynx::make_config(
        LYNX_CODE_LRC, LYNX_PROFILE_LRC_1BYTE_H3_CERTIFIED, LYNX_LAYOUT_LINEAR, 16u, 3u, 2u, 4096u);
    const lynx_config_t c308 = lynx::make_config(
        LYNX_CODE_LRC, LYNX_PROFILE_LRC_1BYTE_H4_ORBIT, LYNX_LAYOUT_LINEAR, 16u, 4u, 2u, 4096u);
    const lynx_config_t c309 = lynx::make_config(
        LYNX_CODE_LRC, LYNX_PROFILE_LRC_1BYTE_H4_SHIFT4, LYNX_LAYOUT_LINEAR, 16u, 4u, 2u, 4096u);

    {
        const std::array<uint32_t, 1> e1{2u};
        const std::array<uint32_t, 2> e2_same{0u, 1u};
        const std::array<uint32_t, 4> e4_mr{0u, 1u, 8u, 9u};
        if (!run_profile_roundtrip(c300_f8, e1, 0u, LYNX_LOCAL_GROUP, true, true, true, "LRC300 GF8 local")) return false;
        if (!run_profile_roundtrip(c300_f16, e4_mr, 0u, LYNX_MULTI, true, true, true, "LRC300 GF16 4-erasure")) return false;
        if (!run_profile_roundtrip(c301, e2_same, 0u, LYNX_PAIR, true, true, true, "LRC301 12+2+4 pair")) return false;
        if (!run_profile_roundtrip(c305, e2_same, 0u, LYNX_PAIR, true, true, true, "LRC305 16+2+3 pair")) return false;
        if (!run_profile_roundtrip(c308, e4_mr, 0u, LYNX_MULTI, true, true, true, "LRC308 16+2+4 4-erasure")) return false;
        if (!run_profile_roundtrip(c309, e2_same, 0u, LYNX_PAIR, true, true, true, "LRC309 16+2+4 alpha=4 pair")) return false;
        if (!run_profile_roundtrip(c309, e4_mr, 0u, LYNX_MULTI, false, true, true, "LRC309 16+2+4 alpha=4 4-erasure")) return false;
    }

    /* 4b. LRC 308: verify wanted ⊂ unavailable local-group isolation, LYNX_REQUIRE_LEAVES gate,
     *     and unrecoverable erasure set -> LYNX_UNCORRECTABLE! */
    {
        PlanBundle pb;
        if (!create_plan_from_cfg(c308, pb)) return false;

        /* Wanted = {0} (group 0), Unavailable = {0, 8} (8 is in group 1) -> purely local group 0! */
        const std::array<uint32_t, 2> unav{0u, 8u};
        const std::array<uint32_t, 1> want{0u};
        lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
        rreq.method      = LYNX_LOCAL_GROUP;
        rreq.objective   = LYNX_MIN_BYTES;
        rreq.trust       = LYNX_REQUIRE_LEAVES;
        rreq.unavailable = make_mask(unav);
        rreq.wanted      = make_mask(want);

        SchedBundle sbund;
        if (!build_repair_schedule(pb.plan, rreq, nullptr, sbund)) return false;
        REQ(sbund.info.method == LYNX_LOCAL_GROUP && sbund.info.helper_count == 8u, "LRC local isolation");
        REQ(!mask_has(sbund.info.helpers, 8u), "unavailable node 8 not read");

        /* Calling LYNX_REQUIRE_LEAVES schedule without auth MUST return LYNX_AUTH_REQUIRED! */
        std::vector<std::vector<uint8_t>> dummy_src(8u, std::vector<uint8_t>(4096u, 0u));
        std::vector<lynx_ro_t> sro(8u);
        for (std::size_t i = 0u; i < 8u; ++i) sro[i] = {dummy_src[i].data(), 4096u};
        std::vector<uint8_t> out_b(4096u, 0xCCu);
        std::array<lynx_rw_t, 1> orw{{{out_b.data(), 4096u}}};
        lynx::Workspace ws;
        REQ_RC(ws.allocate(131072u), LYNX_SUCCESS, "ws auth req");
        REQ_RC(lynx::run(pb.plan, sbund.sched, lynx::inputs(sro, {}, &sbund.info.binding_hash),
                         lynx::outputs(orw), lynx::exec(ws.borrow())),
               LYNX_AUTH_REQUIRED, "LYNX_REQUIRE_LEAVES without auth -> AUTH_REQUIRED");

        /* Unrecoverable 7-node erasure (> l + r = 6) -> LYNX_UNCORRECTABLE! */
        const std::array<uint32_t, 7> too_many{0u, 1u, 2u, 3u, 4u, 5u, 6u};
        rreq.method      = LYNX_REPAIR_AUTO;
        rreq.trust       = LYNX_TRUST_INPUTS;
        rreq.unavailable = make_mask(too_many);
        rreq.wanted      = rreq.unavailable;
        std::size_t bs = 0u, bsc = 0u;
        REQ_RC(lynx::bound<lynx_plan_repair>(pb.plan, rreq, nullptr, bs, bsc),
               LYNX_UNCORRECTABLE, "LRC > l+r -> UNCORRECTABLE");
    }

    /* 4c. Mandatory E-15 Security Gate: LYNX_EC_AUTH_PMDS on 300 (12+2+2 e=2 beyond BDD!)
     *     AND 305 (16+2+3 e=3 beyond BDD!): positive heal + silent-miscorrection 0-mutation trap! */
    const struct {
        lynx_config_t             cfg;
        std::array<uint32_t, 3>   err_pos;
        uint32_t                  err_cnt;
        const char*               name;
    } pmds_cases[2] = {
        {c300_f8, {1u, 7u, 0u}, 2u, "LRC300 12+2+2 AUTH_PMDS e=2"},
        {c305,    {2u, 9u, 18u}, 3u, "LRC305 16+2+3 AUTH_PMDS e=3"},
    };
    for (const auto& tc : pmds_cases) {
        PlanBundle pb;
        if (!create_plan_from_cfg(tc.cfg, pb)) return false;
        REQ((pb.info.caps & LYNX_CAP_AUTH_PMDS) != 0u, "300/305 advertise AUTH_PMDS");
        const uint32_t k = tc.cfg.k;
        const uint32_t n = pb.info.n;
        const std::size_t sb = 4096u;

        std::vector<std::vector<uint8_t>> shards(n, std::vector<uint8_t>(sb, 0u));
        for (uint32_t i = 0u; i < k; ++i) fill_pattern(shards[i], 0xE150u + tc.cfg.profile * 97u + i * 13u);
        std::vector<lynx_ro_t> dro(k), aro(n);
        std::vector<lynx_rw_t> prw(n - k), arw(n);
        for (uint32_t i = 0u; i < k; ++i) dro[i] = {shards[i].data(), sb};
        for (uint32_t i = 0u; i < n - k; ++i) prw[i] = {shards[k + i].data(), sb};
        for (uint32_t i = 0u; i < n; ++i) { aro[i] = {shards[i].data(), sb}; arw[i] = {shards[i].data(), sb}; }

        lynx_need_t n_cor{};
        lynx_ec_t ec = lynx::zero_init<lynx_ec_t>();
        ec.mode = LYNX_EC_AUTH_PMDS;
        REQ_RC(lynx::requirements(pb.plan, LYNX_OP_CORRECT, nullptr, &ec, 1u, n, n_cor), LYNX_SUCCESS, tc.name);
        lynx::Workspace ws;
        REQ_RC(ws.allocate(n_cor.workspace_bytes), LYNX_SUCCESS, "pmds ws");
        REQ_RC(lynx::encode(pb.plan, lynx::inputs(dro), lynx::outputs(prw), lynx::exec(ws.borrow())), LYNX_SUCCESS, tc.name);

        lynx_hash_t sd{};
        REQ_RC(lynx::digest(pb.plan, lynx::inputs(dro), 305u, 9u, nullptr, sd, lynx::exec(ws.borrow())), LYNX_SUCCESS, tc.name);
        lynx_integrity_t sauth = lynx::zero_init<lynx_integrity_t>();
        sauth.scheme = LYNX_STRIPE_SHA256; sauth.stripe_id = 305u; sauth.generation = 9u;
        sauth.expected_digest = sd;

        const std::vector<std::vector<uint8_t>> clean = shards;
        for (uint32_t ei = 0u; ei < tc.err_cnt; ++ei) {
            shards[tc.err_pos[ei]][512u + ei * 37u] ^= static_cast<uint8_t>(0x55u + ei * 17u);
        }
        const std::vector<std::vector<uint8_t>> corrupted = shards;

        /* 1. Missing auth or leaf-only auth MUST fail pre-read with LYNX_AUTH_REQUIRED! */
        lynx_error_report_t rep = lynx::zero_init<lynx_error_report_t>();
        REQ_RC(lynx::correct(pb.plan, ec, lynx::outputs(arw), rep, lynx::exec(ws.borrow())),
               LYNX_AUTH_REQUIRED, "AUTH_PMDS NULL auth");
        lynx_leaf_t dummy_leaf{};
        lynx_integrity_t leaf_only = lynx::zero_init<lynx_integrity_t>();
        leaf_only.scheme = LYNX_LEAF_SHA256; leaf_only.leaves = &dummy_leaf; leaf_only.leaf_count = 1u;
        REQ_RC(lynx::correct(pb.plan, ec, lynx::outputs(arw), rep, make_exec(ws, &leaf_only)),
               LYNX_AUTH_REQUIRED, "AUTH_PMDS leaf-only auth");
        REQ(shards == corrupted, "zero mutation on AUTH_REQUIRED");

        /* 2. Wrong stripe digest (silent-miscorrection trap!) MUST reject with ZERO mutation! */
        lynx_integrity_t wrong_sauth = sauth;
        wrong_sauth.expected_digest.bytes[0] ^= 0x01u;
        lynx_error_report_t rep_snap = rep;
        REQ_RC(lynx::correct(pb.plan, ec, lynx::outputs(arw), rep, make_exec(ws, &wrong_sauth)),
               LYNX_INTEGRITY_FAILURE, "AUTH_PMDS silent-miscorrection trap");
        REQ(shards == corrupted, "zero shard mutation on AUTH_PMDS integrity failure");
        REQ(std::memcmp(&rep, &rep_snap, sizeof(rep)) == 0, "zero out_report mutation on failure");

        /* 3. Authenticated locate (non-mutating!) then atomic VTC correct! */
        REQ_RC(lynx::locate(pb.plan, ec, lynx::inputs(aro), rep, make_exec(ws, &sauth)),
               LYNX_SUCCESS, tc.name);
        REQ(rep.errors == tc.err_cnt && rep.authenticated == 1u, "AUTH_PMDS locate count");
        for (uint32_t ei = 0u; ei < tc.err_cnt; ++ei) {
            REQ(mask_has(rep.error_nodes, tc.err_pos[ei]), "AUTH_PMDS located node");
        }
        REQ(shards == corrupted, "AUTH_PMDS locate non-mutating");

        REQ_RC(lynx::correct(pb.plan, ec, lynx::outputs(arw), rep, make_exec(ws, &sauth)),
               LYNX_SUCCESS, tc.name);
        REQ(shards == clean, "AUTH_PMDS healed bit-exact");
    }

    /* 4d. Non-AUTH_PMDS LRC profiles (301, 308, 309) MUST reject LYNX_EC_AUTH_PMDS with LYNX_UNSUPPORTED
     *     even when valid LYNX_STRIPE_SHA256 is supplied! Plus verify P309 (alpha=4) BDD locate/correct. */
    const std::array<lynx_config_t, 3> non_pmds_lrcs{{c301, c308, c309}};
    for (const auto& cfg : non_pmds_lrcs) {
        PlanBundle pb;
        if (!create_plan_from_cfg(cfg, pb)) return false;
        REQ((pb.info.caps & LYNX_CAP_AUTH_PMDS) == 0u, "301/308/309 must NOT set CAP_AUTH_PMDS");
        lynx_ec_t ec = lynx::zero_init<lynx_ec_t>();
        ec.mode = LYNX_EC_AUTH_PMDS;
        lynx_need_t need{};
        REQ_RC(lynx::requirements(pb.plan, LYNX_OP_CORRECT, nullptr, &ec, 1u, pb.info.n, need),
               LYNX_UNSUPPORTED, "301/308/309 requirements AUTH_PMDS -> UNSUPPORTED");

        std::vector<std::vector<uint8_t>> shards(pb.info.n, std::vector<uint8_t>(4096u, 0x42u));
        std::vector<lynx_rw_t> arw(pb.info.n);
        for (uint32_t i = 0u; i < pb.info.n; ++i) arw[i] = {shards[i].data(), 4096u};
        lynx::Workspace ws;
        REQ_RC(ws.allocate(262144u), LYNX_SUCCESS, "ws non-pmds");
        lynx_integrity_t sauth = lynx::zero_init<lynx_integrity_t>();
        sauth.scheme = LYNX_STRIPE_SHA256;
        lynx_error_report_t rep = lynx::zero_init<lynx_error_report_t>();
        REQ_RC(lynx::correct(pb.plan, ec, lynx::outputs(arw), rep, make_exec(ws, &sauth)),
               LYNX_UNSUPPORTED, "301/308/309 correct AUTH_PMDS -> UNSUPPORTED");
    }

    /* 4e. Profile 309 (16+2+4 alpha=4) BDD locate & atomic VTC correct (2 silent errors, 2e=4 <= d-1=5). */
    {
        PlanBundle pb;
        if (!create_plan_from_cfg(c309, pb)) return false;
        const std::size_t sb = 4096u;
        const uint32_t k = c309.k;
        const uint32_t n = pb.info.n;
        std::vector<std::vector<uint8_t>> shards(n, std::vector<uint8_t>(sb, 0u));
        for (uint32_t i = 0u; i < k; ++i) fill_pattern(shards[i], 0x309Bu + i * 29u);
        std::vector<lynx_ro_t> dro(k), aro(n);
        std::vector<lynx_rw_t> prw(n - k), arw(n);
        for (uint32_t i = 0u; i < k; ++i) dro[i] = {shards[i].data(), sb};
        for (uint32_t i = 0u; i < n - k; ++i) prw[i] = {shards[k + i].data(), sb};
        for (uint32_t i = 0u; i < n; ++i) { aro[i] = {shards[i].data(), sb}; arw[i] = {shards[i].data(), sb}; }

        lynx_need_t n_cor{};
        REQ_RC(lynx::requirements(pb.plan, LYNX_OP_CORRECT, nullptr, nullptr, 1u, n, n_cor),
               LYNX_SUCCESS, "309 req cor");
        lynx::Workspace ws;
        REQ_RC(ws.allocate(n_cor.workspace_bytes), LYNX_SUCCESS, "309 cor ws");
        REQ_RC(lynx::encode(pb.plan, lynx::inputs(dro), lynx::outputs(prw), lynx::exec(ws.borrow())),
               LYNX_SUCCESS, "309 enc");

        lynx_hash_t sd{};
        REQ_RC(lynx::digest(pb.plan, lynx::inputs(dro), 309u, 2u, nullptr, sd, lynx::exec(ws.borrow())),
               LYNX_SUCCESS, "309 dig");
        lynx_integrity_t sauth = lynx::zero_init<lynx_integrity_t>();
        sauth.scheme = LYNX_STRIPE_SHA256; sauth.stripe_id = 309u; sauth.generation = 2u;
        sauth.expected_digest = sd;

        const std::vector<std::vector<uint8_t>> clean = shards;
        shards[3u][1024u + 17u] ^= 0x5Au;
        shards[11u][2048u + 99u] ^= 0xC3u;
        const std::vector<std::vector<uint8_t>> corrupted = shards;

        lynx_ec_t ec = lynx::zero_init<lynx_ec_t>();
        ec.mode = LYNX_EC_BOUNDED_DISTANCE;
        lynx_error_report_t rep = lynx::zero_init<lynx_error_report_t>();
        REQ_RC(lynx::locate(pb.plan, ec, lynx::inputs(aro), rep, make_exec(ws, &sauth)),
               LYNX_SUCCESS, "309 alpha=4 BDD locate 2 errors");
        REQ(rep.errors == 2u && rep.authenticated == 1u &&
            mask_has(rep.error_nodes, 3u) && mask_has(rep.error_nodes, 11u), "309 locate report");
        REQ(shards == corrupted, "309 locate non-mutating");

        REQ_RC(lynx::correct(pb.plan, ec, lynx::outputs(arw), rep, make_exec(ws, &sauth)),
               LYNX_SUCCESS, "309 alpha=4 BDD correct 2 errors");
        REQ(shards == clean, "309 alpha=4 BDD healed bit-exact");
    }

    return true;
}

/* ========================================================================== */
/* Suite 5: Segmented Pieces + LYNX_ZERO + Overlap/ABI/Lifecycle Guards       */
/* ========================================================================== */

bool test_suite_5_segmented_and_negative_guards() noexcept {
    const lynx_config_t cfg = lynx::make_config(
        LYNX_CODE_LRC, LYNX_PROFILE_LRC_1BYTE_H4_ORBIT, LYNX_LAYOUT_LINEAR, 16u, 4u, 2u, 4096u);
    PlanBundle pb;
    if (!create_plan_from_cfg(cfg, pb)) return false;

    const std::size_t sb = 4096u;
    std::vector<std::vector<uint8_t>> shards(22u, std::vector<uint8_t>(sb, 0u));
    for (uint32_t i = 0u; i < 16u; ++i) {
        if (i == 3u) {
            std::fill(shards[i].begin(), shards[i].end(), 0u); /* Explicit all-zero shard */
        } else {
            fill_pattern(shards[i], 0x5050u + i * 23u);
            if (i == 5u) {
                std::memset(shards[i].data() + 1024u, 0, 1024u); /* Middle zero chunk */
            }
        }
    }

    /* Reference 1:1 encode & stripe digest. */
    std::vector<lynx_ro_t> dro(16u);
    std::vector<lynx_rw_t> prw(6u);
    for (uint32_t i = 0u; i < 16u; ++i) dro[i] = {shards[i].data(), sb};
    for (uint32_t i = 0u; i < 6u; ++i)  prw[i] = {shards[16u + i].data(), sb};

    /* Exact descriptors = 16 in_bufs + 32 in_pieces + 6 out_bufs + 12 out_pieces = 66! */
    lynx_need_t n_enc{}, n_ver{};
    REQ_RC(lynx::requirements(pb.plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 66u, n_enc),
           LYNX_SUCCESS, "seg req enc");
    REQ_RC(lynx::requirements(pb.plan, LYNX_OP_VERIFY, nullptr, nullptr, 1u, 66u, n_ver),
           LYNX_SUCCESS, "seg req ver");
    lynx::Workspace ws;
    REQ_RC(ws.allocate(n_enc.workspace_bytes > n_ver.workspace_bytes ? n_enc.workspace_bytes : n_ver.workspace_bytes),
           LYNX_SUCCESS, "seg ws");
    REQ_RC(lynx::encode(pb.plan, lynx::inputs(dro), lynx::outputs(prw), lynx::exec(ws.borrow())),
           LYNX_SUCCESS, "ref encode");
    lynx_hash_t ref_digest{};
    REQ_RC(lynx::digest(pb.plan, lynx::inputs(dro), 55u, 3u, nullptr, ref_digest, lynx::exec(ws.borrow())),
           LYNX_SUCCESS, "ref digest");

    /* Segmented encode + digest + verify using permuted buffer mappings, poisoned LYNX_ZERO backing, AND split pieces! */
    std::vector<std::vector<uint8_t>> seg_in_mem(16u);
    std::vector<lynx_ro_t> perm_dro(16u);
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t bidx = 15u - i; /* Permuted buffer index != slot index */
        seg_in_mem[bidx] = shards[i];
        if (i == 3u) {
            std::fill(seg_in_mem[bidx].begin(), seg_in_mem[bidx].end(), 0xFEu); /* Poison backing behind LYNX_ZERO! */
        } else if (i == 5u) {
            std::memset(seg_in_mem[bidx].data() + 1024u, 0xFE, 1024u); /* Poison backing behind LYNX_ZERO chunk! */
        }
        perm_dro[bidx] = {seg_in_mem[bidx].data(), sb};
    }
    std::vector<lynx_piece_t> in_pcs;
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t bidx = 15u - i;
        if (i == 3u) {
            in_pcs.push_back({i, LYNX_ZERO, 0u, 0u, sb});
        } else if (i == 5u) {
            in_pcs.push_back({i, bidx, 0u, 0u, 1024u});
            in_pcs.push_back({i, LYNX_ZERO, 1024u, 0u, 1024u});
            in_pcs.push_back({i, bidx, 2048u, 2048u, 2048u});
        } else {
            in_pcs.push_back({i, bidx, 0u, 0u, 2048u});
            in_pcs.push_back({i, bidx, 2048u, 2048u, 2048u});
        }
    }
    std::vector<std::vector<uint8_t>> seg_par(6u, std::vector<uint8_t>(sb, 0xEEu));
    std::vector<lynx_rw_t> seg_prw(6u);
    std::vector<lynx_piece_t> out_pcs;
    for (uint32_t i = 0u; i < 6u; ++i) {
        seg_prw[i] = {seg_par[i].data(), sb};
        out_pcs.push_back({i, i, 0u, 0u, 1536u});
        out_pcs.push_back({i, i, 1536u, 1536u, sb - 1536u});
    }

    lynx_hash_t seg_digest{};
    REQ_RC(lynx::digest(pb.plan, lynx::inputs(perm_dro, in_pcs), 55u, 3u, nullptr,
                        seg_digest, lynx::exec(ws.borrow())),
           LYNX_SUCCESS, "segmented digest");
    REQ(std::memcmp(seg_digest.bytes, ref_digest.bytes, LYNX_HASH_BYTES) == 0,
        "segmented digest == 1:1 digest");

    REQ_RC(lynx::encode(pb.plan, lynx::inputs(perm_dro, in_pcs), lynx::outputs(seg_prw, out_pcs),
                        lynx::exec(ws.borrow())),
           LYNX_SUCCESS, "segmented encode");
    for (uint32_t i = 0u; i < 6u; ++i) {
        REQ(seg_par[i] == shards[16u + i], "segmented parity bit-exact");
    }

    /* Segmented lynx_verify across all 22 shards (permuted data + LYNX_ZERO + split parity + STRIPE_SHA256). */
    std::vector<lynx_ro_t> ver_bufs = perm_dro;
    std::vector<lynx_piece_t> ver_pcs = in_pcs;
    for (uint32_t i = 0u; i < 6u; ++i) {
        const uint32_t bidx = 16u + i;
        ver_bufs.push_back({seg_par[i].data(), sb});
        ver_pcs.push_back({16u + i, bidx, 0u, 0u, 1536u});
        ver_pcs.push_back({16u + i, bidx, 1536u, 1536u, sb - 1536u});
    }
    lynx_integrity_t ver_auth = lynx::zero_init<lynx_integrity_t>();
    ver_auth.scheme = LYNX_STRIPE_SHA256; ver_auth.stripe_id = 55u; ver_auth.generation = 3u;
    ver_auth.expected_digest = ref_digest;
    REQ_RC(lynx::verify(pb.plan, lynx::inputs(ver_bufs, ver_pcs), make_exec(ws, &ver_auth)),
           LYNX_SUCCESS, "segmented authenticated verify");
    lynx_integrity_t bad_seg_ver_auth = ver_auth;
    bad_seg_ver_auth.expected_digest.bytes[0] ^= 0x01u;
    REQ_RC(lynx::verify(pb.plan, lynx::inputs(ver_bufs, ver_pcs), make_exec(ws, &bad_seg_ver_auth)),
           LYNX_INTEGRITY_FAILURE, "segmented authenticated verify 1-bit flipped digest");

    /* Nonzero out_report sentinel preservation on EC failure + out_report/payload overlap check! */
    lynx_need_t n_cor{};
    REQ_RC(lynx::requirements(pb.plan, LYNX_OP_CORRECT, nullptr, nullptr, 1u, 22u, n_cor),
           LYNX_SUCCESS, "seg req cor");
    REQ(ensure_ws(ws, n_cor.workspace_bytes), "seg cor ws");
    std::vector<lynx_rw_t> ec_arw(22u);
    for (uint32_t i = 0u; i < 22u; ++i) ec_arw[i] = {shards[i].data(), sb};
    lynx_error_report_t sent_rep = lynx::zero_init<lynx_error_report_t>();
    sent_rep.errors = 77u; sent_rep.erasures = 33u; sent_rep.rank = 99u; sent_rep.authenticated = 1u;
    const lynx_error_report_t sent_rep_snap = sent_rep;
    lynx_ec_t ec_bad = lynx::zero_init<lynx_ec_t>();
    ec_bad.mode = LYNX_EC_BOUNDED_DISTANCE;
    lynx_integrity_t bad_ver_auth = ver_auth;
    bad_ver_auth.expected_digest.bytes[0] ^= 0xFFu;
    REQ_RC(lynx::correct(pb.plan, ec_bad, lynx::outputs(ec_arw), sent_rep, make_exec(ws, &bad_ver_auth)),
           LYNX_INTEGRITY_FAILURE, "EC bad digest preserves nonzero out_report sentinel");
    REQ(std::memcmp(&sent_rep, &sent_rep_snap, sizeof(sent_rep)) == 0, "nonzero out_report untouched");

    /* Overlap out_report inside shard 0 buffer -> LYNX_OVERLAP + 0 mutation! */
    std::vector<uint8_t> sh0_orig = shards[0];
    lynx_error_report_t ov_rep_init = lynx::zero_init<lynx_error_report_t>();
    ov_rep_init.errors = 42u;
    auto* alias_rep = static_cast<lynx_error_report_t*>(
        std::memcpy(shards[0].data(), &ov_rep_init, sizeof(ov_rep_init)));
    const std::vector<uint8_t> sh0_pre_ov = shards[0];
    const lynx_out_t ec_out_ov = lynx::outputs(ec_arw);
    const lynx_exec_t ec_ex_ov = lynx::exec(ws.borrow());
    REQ_RC(lynx_correct(pb.plan.get(), &ec_bad, &ec_out_ov, alias_rep, &ec_ex_ov),
           LYNX_OVERLAP, "EC out_report overlapping payload -> LYNX_OVERLAP");
    REQ(shards[0] == sh0_pre_ov, "EC overlap zero mutation");
    std::memcpy(shards[0].data(), sh0_orig.data(), sb);

    /* Authenticated lynx_encode: valid STRIPE_SHA256 succeeds; bad digest fails with ZERO parity mutation! */
    lynx_integrity_t enc_auth = lynx::zero_init<lynx_integrity_t>();
    enc_auth.scheme = LYNX_STRIPE_SHA256; enc_auth.stripe_id = 55u; enc_auth.generation = 3u;
    enc_auth.expected_digest = ref_digest;
    for (auto& p : seg_par) std::fill(p.begin(), p.end(), 0x33u);
    REQ_RC(lynx::encode(pb.plan, lynx::inputs(dro), lynx::outputs(seg_prw), make_exec(ws, &enc_auth)),
           LYNX_SUCCESS, "authenticated encode");
    for (uint32_t i = 0u; i < 6u; ++i) {
        REQ(seg_par[i] == shards[16u + i], "authenticated encode bit-exact");
    }
    enc_auth.expected_digest.bytes[0] ^= 0x01u;
    for (auto& p : seg_par) std::fill(p.begin(), p.end(), 0x66u);
    const std::vector<std::vector<uint8_t>> auth_enc_snap = seg_par;
    REQ_RC(lynx::encode(pb.plan, lynx::inputs(dro), lynx::outputs(seg_prw), make_exec(ws, &enc_auth)),
           LYNX_INTEGRITY_FAILURE, "authenticated encode bad digest");
    REQ(seg_par == auth_enc_snap, "zero parity mutation on encode auth failure");

    /* Output piece with LYNX_ZERO MUST be rejected with LYNX_BAD_SLICE (zero mutation)! */
    std::vector<lynx_piece_t> bad_out_pcs = out_pcs;
    bad_out_pcs[0].buffer = LYNX_ZERO;
    for (auto& p : seg_par) std::fill(p.begin(), p.end(), 0x77u);
    const std::vector<std::vector<uint8_t>> seg_snap = seg_par;
    REQ_RC(lynx::encode(pb.plan, lynx::inputs(dro), lynx::outputs(seg_prw, bad_out_pcs),
                        lynx::exec(ws.borrow())),
           LYNX_BAD_SLICE, "output LYNX_ZERO rejected");
    REQ(seg_par == seg_snap, "zero mutation on BAD_SLICE");

    /* Overlap tests: output overlaps input, pairwise overlapping outputs, output overlaps workspace -> LYNX_OVERLAP + 0 mutation! */
    const std::vector<uint8_t> sh0_ov_snap = shards[0];
    std::vector<lynx_rw_t> ov_in_prw = seg_prw;
    ov_in_prw[0] = {shards[0].data(), sb};
    REQ_RC(lynx::encode(pb.plan, lynx::inputs(dro), lynx::outputs(ov_in_prw), lynx::exec(ws.borrow())),
           LYNX_OVERLAP, "encode out overlaps in");
    REQ(seg_par == seg_snap && shards[0] == sh0_ov_snap, "zero mutation on out/in overlap");

    std::vector<lynx_rw_t> ov_pair_prw = seg_prw;
    ov_pair_prw[1] = {seg_par[0].data() + 64u, sb};
    /* Note: ensure valid non-overflow length inside a bigger buffer for ASan cleanliness. */
    std::vector<uint8_t> big_ov(sb * 2u, 0x99u);
    const std::vector<uint8_t> big_ov_snap = big_ov;
    ov_pair_prw[0] = {big_ov.data(), sb};
    ov_pair_prw[1] = {big_ov.data() + 64u, sb};
    REQ_RC(lynx::encode(pb.plan, lynx::inputs(dro), lynx::outputs(ov_pair_prw), lynx::exec(ws.borrow())),
           LYNX_OVERLAP, "encode pairwise out overlap");
    REQ(big_ov == big_ov_snap, "zero mutation on pairwise out overlap");

    std::vector<lynx_rw_t> ov_ws_prw = seg_prw;
    ov_ws_prw[0] = {ws.data(), sb};
    REQ_RC(lynx::encode(pb.plan, lynx::inputs(dro), lynx::outputs(ov_ws_prw), lynx::exec(ws.borrow())),
           LYNX_OVERLAP, "encode out overlaps workspace");

    /* Workspace too small -> LYNX_WORKSPACE_TOO_SMALL + 0 mutation! */
    lynx::Workspace tiny_ws;
    REQ_RC(tiny_ws.allocate(64u), LYNX_SUCCESS, "tiny ws");
    REQ_RC(lynx::encode(pb.plan, lynx::inputs(dro), lynx::outputs(seg_prw), lynx::exec(tiny_ws.borrow())),
           LYNX_WORKSPACE_TOO_SMALL, "encode tiny workspace");
    REQ(seg_par == seg_snap, "zero mutation on WORKSPACE_TOO_SMALL");

    /* Schedule from Plan A passed to Plan B -> LYNX_WIRE_MISMATCH! */
    const lynx_config_t cfg_b = lynx::make_config(
        LYNX_CODE_LRC, LYNX_PROFILE_LRC_1BYTE_H3_CERTIFIED, LYNX_LAYOUT_LINEAR, 16u, 3u, 2u, 4096u);
    PlanBundle pb_b;
    if (!create_plan_from_cfg(cfg_b, pb_b)) return false;
    const std::array<uint32_t, 1> e0{0u};
    lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
    rreq.objective = LYNX_MIN_BYTES; rreq.trust = LYNX_TRUST_INPUTS;
    rreq.unavailable = make_mask(e0); rreq.wanted = rreq.unavailable;
    SchedBundle sb_a;
    if (!build_repair_schedule(pb.plan, rreq, nullptr, sb_a)) return false;

    lynx_need_t need_mismatch{};
    REQ_RC(lynx::requirements(pb_b.plan, LYNX_OP_REPAIR, &sb_a.sched, nullptr, 1u, 16u, need_mismatch),
           LYNX_WIRE_MISMATCH, "plan/schedule wire mismatch");

    /* Destroyed handles -> LYNX_NOT_INITIALIZED! */
    LynxPlan* raw_p = pb_b.plan.get();
    pb_b.plan.reset();
    lynx_info_t dead_info = lynx::zero_init<lynx_info_t>();
    REQ_RC(lynx_plan_info(raw_p, &dead_info), LYNX_NOT_INITIALIZED, "destroyed plan -> NOT_INITIALIZED");

    return true;
}

/* ========================================================================== */
/* Suite 6: R2 Regressions (P0-1, P1-2..6, P2-1..3)                           */
/* ========================================================================== */

bool test_suite_6_r2_regressions() noexcept {
    /* 6a. [AW-R1-P0-1] Clay 100 LYNX_WITNESS MUST return LYNX_UNSUPPORTED (no silent bypass!). */
    {
        const lynx_config_t c100 = lynx::make_config(
            LYNX_CODE_CLAY, LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR, 10u, 4u, 0u, 32768u);
        PlanBundle pb;
        if (!create_plan_from_cfg(c100, pb)) return false;

        const std::array<uint32_t, 1> e0{0u};
        lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
        rreq.method      = LYNX_SINGLE;
        rreq.objective   = LYNX_MIN_BYTES;
        rreq.flags       = LYNX_WITNESS;
        rreq.trust       = LYNX_TRUST_INPUTS;
        rreq.unavailable = make_mask(e0);
        rreq.wanted      = rreq.unavailable;
        std::size_t st_b = 0u, sc_b = 0u;
        REQ_RC(lynx::bound<lynx_plan_repair>(pb.plan, rreq, nullptr, st_b, sc_b),
               LYNX_UNSUPPORTED, "Clay 100 LYNX_WITNESS rejected with UNSUPPORTED");

        /* [AW-R1-P1-6] Sub-shard leaf_bytes != shard_bytes -> LYNX_UNSUPPORTED! */
        rreq.flags      = 0u;
        rreq.leaf_bytes = 4096u;
        REQ_RC(lynx::bound<lynx_plan_repair>(pb.plan, rreq, nullptr, st_b, sc_b),
               LYNX_UNSUPPORTED, "sub-shard leaf_bytes -> UNSUPPORTED");
        rreq.leaf_bytes = 32768u;
        REQ_RC(lynx::bound<lynx_plan_repair>(pb.plan, rreq, nullptr, st_b, sc_b),
               LYNX_SUCCESS, "whole-shard leaf_bytes accepted");

        /* [AW-R1-P1-5] lynx_rebind_io preserves forced LYNX_WHOLE_HELPERS on Clay single LYNX_FULL! */
        const std::size_t sb = 32768u;
        std::vector<std::vector<uint8_t>> shards(14u, std::vector<uint8_t>(sb, 0u));
        for (uint32_t i = 0u; i < 10u; ++i) fill_pattern(shards[i], 0x6A00u + i * 19u);
        std::vector<lynx_ro_t> dro(10u);
        std::vector<lynx_rw_t> prw(4u);
        for (uint32_t i = 0u; i < 10u; ++i) dro[i] = {shards[i].data(), sb};
        for (uint32_t i = 0u; i < 4u; ++i)  prw[i] = {shards[10u + i].data(), sb};
        lynx_need_t n_enc{};
        REQ_RC(lynx::requirements(pb.plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 14u, n_enc),
               LYNX_SUCCESS, "6a enc req");
        lynx::Workspace ws;
        REQ_RC(ws.allocate(n_enc.workspace_bytes), LYNX_SUCCESS, "6a enc ws");
        REQ_RC(lynx::encode(pb.plan, lynx::inputs(dro), lynx::outputs(prw), lynx::exec(ws.borrow())),
               LYNX_SUCCESS, "6a encode");

        /* Use failed node 8 (group 2, dim_stride[2] = 16 -> 2 KiB every 8 KiB = 4/8 4 KiB sectors = 16,384 B/helper
         * under LYNX_SINGLE) so partial repair strictly reads < whole helpers under rlim, proving lynx_rebind_io
         * genuinely preserves forced LYNX_WHOLE_HELPERS on Clay single LYNX_FULL! */
        const std::array<uint32_t, 1> e8{8u};
        lynx_io_limits_t rlim = lynx::zero_init<lynx_io_limits_t>();
        rlim.policy       = LYNX_IO_MIN_BYTES;
        rlim.sector_bytes = 4096u;
        rlim.max_transfer = 6144u; /* Also exercises [AW-R1-P1-3] non-sector-aligned max_transfer! */

        rreq.method      = LYNX_SINGLE;
        rreq.flags       = 0u;
        rreq.leaf_bytes  = 0u;
        rreq.unavailable = make_mask(e8);
        rreq.wanted      = rreq.unavailable;
        SchedBundle s_single;
        if (!build_repair_schedule(pb.plan, rreq, &rlim, s_single)) return false;
        REQ(s_single.info.method == LYNX_SINGLE, "Clay single control method");
        REQ(s_single.info.physical_bytes == static_cast<uint64_t>(s_single.info.helper_count) * 16384u,
            "Clay single control node 8 reads 4/8 sectors (16384 B/helper)");
        REQ(s_single.info.physical_bytes < static_cast<uint64_t>(s_single.info.helper_count) * sb,
            "Clay single control reads strictly less than whole helpers");

        rreq.method     = LYNX_FULL;
        rreq.flags      = 0u;
        rreq.leaf_bytes = 0u;
        SchedBundle s_full;
        if (!build_repair_schedule(pb.plan, rreq, nullptr, s_full)) return false;
        REQ(s_full.info.method == LYNX_FULL, "Clay single LYNX_FULL method");
        REQ(s_full.info.physical_bytes == static_cast<uint64_t>(s_full.info.helper_count) * sb,
            "Clay single LYNX_FULL reads whole helpers");

        SchedBundle s_rb;
        std::size_t rb_st = 0u, rb_sc = 0u, rb_meas = 0u;
        REQ_RC(lynx::rebind_io_bound(pb.plan, s_full.sched, &rlim, rb_st, rb_sc),
               LYNX_SUCCESS, "Clay FULL rebind BOUND (mt=6144)");
        REQ_RC(s_rb.scratch.allocate(rb_sc), LYNX_SUCCESS, "Clay FULL rebind scratch");
        REQ_RC(lynx::rebind_io_measure(pb.plan, s_full.sched, &rlim, s_rb.scratch.borrow(), rb_meas),
               LYNX_SUCCESS, "Clay FULL rebind MEASURE");
        REQ(rb_meas <= rb_st, "rebind MEASURE <= BOUND");
        REQ_RC(s_rb.storage.allocate(rb_meas), LYNX_SUCCESS, "Clay FULL rebind storage");
        REQ_RC(lynx::rebind_io(s_rb.sched, pb.plan, s_full.sched, &rlim,
                               s_rb.storage.borrow(), s_rb.scratch.borrow()),
               LYNX_SUCCESS, "Clay FULL rebind BUILD");
        REQ_RC(lynx::io_plan_info(s_rb.sched, s_rb.info), LYNX_SUCCESS, "Clay FULL rebind info");
        REQ(s_rb.info.method == LYNX_FULL, "rebound Clay FULL preserves method");
        REQ(std::memcmp(s_rb.info.recipe_hash.bytes, s_full.info.recipe_hash.bytes, LYNX_HASH_BYTES) == 0,
            "rebound Clay FULL preserves recipe_hash");
        REQ(s_rb.info.physical_bytes == static_cast<uint64_t>(s_rb.info.helper_count) * sb,
            "rebound Clay FULL STILL reads whole helpers!");

        /* Execute rebound schedule and verify bit-exact recovery! */
        lynx_need_t n_rep{};
        REQ_RC(lynx::requirements(pb.plan, LYNX_OP_REPAIR, &s_rb.sched, nullptr, 1u,
                                  s_rb.info.source_count + 1u, n_rep), LYNX_SUCCESS, "6a rep req");
        REQ(ensure_ws(ws, n_rep.workspace_bytes), "6a rep ws");
        std::vector<std::vector<uint8_t>> srcs(s_rb.info.source_count);
        std::vector<lynx_ro_t> sro(s_rb.info.source_count);
        for (std::size_t s = 0u; s < s_rb.info.source_count; ++s) {
            const lynx_source_t& src = s_rb.info.sources[s];
            srcs[s].assign(static_cast<std::size_t>(src.len), 0xA5u);
            const std::size_t take = (src.off < sb)
                                         ? ((static_cast<std::size_t>(src.len) < sb - static_cast<std::size_t>(src.off))
                                                ? static_cast<std::size_t>(src.len)
                                                : (sb - static_cast<std::size_t>(src.off)))
                                         : 0u;
            if (take > 0u) std::memcpy(srcs[s].data(), shards[src.node].data() + static_cast<std::size_t>(src.off), take);
            sro[s] = {srcs[s].data(), srcs[s].size()};
        }
        std::vector<uint8_t> rec(sb, 0xCCu);
        std::array<lynx_rw_t, 1> rec_rw{{{rec.data(), sb}}};
        REQ_RC(lynx::run(pb.plan, s_rb.sched, lynx::inputs(sro, {}, &s_rb.info.binding_hash),
                         lynx::outputs(rec_rw), lynx::exec(ws.borrow())),
               LYNX_SUCCESS, "rebound Clay FULL repair");
        REQ(rec == shards[8u], "rebound Clay FULL bit-exact");

        /* [AW-R1-P1-4(a) + P2-1] Segmented lynx_locate with erased_cnt=4, descriptors=13 <= n=14! */
        const std::array<uint32_t, 4> era4{0u, 1u, 2u, 3u};
        lynx_ec_t ec4 = lynx::zero_init<lynx_ec_t>();
        ec4.mode   = LYNX_EC_BOUNDED_DISTANCE;
        ec4.erased = make_mask(era4);
        lynx_need_t n_loc{};
        REQ_RC(lynx::requirements(pb.plan, LYNX_OP_LOCATE, nullptr, &ec4, 1u, 13u, n_loc),
               LYNX_SUCCESS, "seg locate req (descriptors=13 <= n=14)");
        lynx::Workspace loc_ws;
        REQ_RC(loc_ws.allocate(n_loc.workspace_bytes), LYNX_SUCCESS, "seg locate tight ws");

        std::vector<uint8_t> flat_surv(10u * sb, 0u);
        std::vector<lynx_piece_t> loc_pcs;
        for (uint32_t idx = 0u; idx < 10u; ++idx) {
            const uint32_t nd = 4u + idx;
            std::memcpy(flat_surv.data() + static_cast<std::size_t>(idx) * sb, shards[nd].data(), sb);
            const uint64_t boff = static_cast<uint64_t>(idx) * sb;
            if (idx < 2u) {
                /* 2 split survivors (4 pieces) + 8 single-piece survivors = 12 pieces + 1 buffer = 13 descriptors! */
                loc_pcs.push_back({nd, 0u, 0u, boff, sb / 2u});
                loc_pcs.push_back({nd, 0u, sb / 2u, boff + sb / 2u, sb / 2u});
            } else {
                loc_pcs.push_back({nd, 0u, 0u, boff, sb});
            }
        }
        REQ(loc_pcs.size() == 12u, "exact 12 locate pieces");
        std::array<lynx_ro_t, 1> flat_loc_buf{{{flat_surv.data(), flat_surv.size()}}};
        lynx_error_report_t loc_rep = lynx::zero_init<lynx_error_report_t>();
        REQ_RC(lynx::locate(pb.plan, ec4, lynx::inputs(flat_loc_buf, loc_pcs), loc_rep, lynx::exec(loc_ws.borrow())),
               LYNX_SUCCESS, "segmented locate with erased_cnt=4, descriptors=13");
        REQ(loc_rep.errors == 0u && loc_rep.erasures == 4u, "seg locate report exact");

        /* [P2-1] Direct locate with non-null dangling-style pointer and bytes==0 for erased slots! */
        lynx_need_t n_loc14{};
        REQ_RC(lynx::requirements(pb.plan, LYNX_OP_LOCATE, nullptr, &ec4, 1u, 14u, n_loc14),
               LYNX_SUCCESS, "dir locate req (descriptors=14)");
        lynx::Workspace loc_dir_ws;
        REQ_RC(loc_dir_ws.allocate(n_loc14.workspace_bytes), LYNX_SUCCESS, "dir locate ws");
        uint8_t dummy_byte = 0x55u;
        std::vector<lynx_ro_t> dir_loc(14u);
        for (uint32_t i = 0u; i < 14u; ++i) {
            dir_loc[i] = (i < 4u) ? lynx_ro_t{&dummy_byte, 0u} : lynx_ro_t{shards[i].data(), sb};
        }
        REQ_RC(lynx::locate(pb.plan, ec4, lynx::inputs(dir_loc), loc_rep, lynx::exec(loc_dir_ws.borrow())),
               LYNX_SUCCESS, "direct locate non-null 0-byte erased slot");
    }

    /* 6b. [AW-R1-P1-2] LRC 308 local subset repair when unavail_cnt > l + r (= 6) + [AW-R1-P1-4(b)] EXACT_SLOTS! */
    {
        const lynx_config_t c308 = lynx::make_config(
            LYNX_CODE_LRC, LYNX_PROFILE_LRC_1BYTE_H4_ORBIT, LYNX_LAYOUT_LINEAR, 16u, 4u, 2u, 16384u);
        PlanBundle pb;
        if (!create_plan_from_cfg(c308, pb)) return false;

        const std::size_t sb = 16384u;
        std::vector<std::vector<uint8_t>> shards(22u, std::vector<uint8_t>(sb, 0u));
        for (uint32_t i = 0u; i < 16u; ++i) fill_pattern(shards[i], 0x6B00u + i * 31u);
        std::vector<lynx_ro_t> dro(16u);
        std::vector<lynx_rw_t> prw(6u);
        for (uint32_t i = 0u; i < 16u; ++i) dro[i] = {shards[i].data(), sb};
        for (uint32_t i = 0u; i < 6u; ++i)  prw[i] = {shards[16u + i].data(), sb};
        lynx_need_t n_enc{};
        REQ_RC(lynx::requirements(pb.plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 22u, n_enc), LYNX_SUCCESS, "6b enc req");
        lynx::Workspace ws;
        REQ_RC(ws.allocate(n_enc.workspace_bytes), LYNX_SUCCESS, "6b enc ws");
        REQ_RC(lynx::encode(pb.plan, lynx::inputs(dro), lynx::outputs(prw), lynx::exec(ws.borrow())), LYNX_SUCCESS, "6b encode");

        /* unavailable has 7 nodes (> l+r=6), wanted={0} in intact group 0 -> MUST SUCCEED locally! */
        const std::array<uint32_t, 7> unav7{0u, 8u, 9u, 10u, 11u, 12u, 13u};
        const std::array<uint32_t, 1> want0{0u};
        lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
        rreq.method      = LYNX_REPAIR_AUTO;
        rreq.objective   = LYNX_MIN_BYTES;
        rreq.trust       = LYNX_TRUST_INPUTS;
        rreq.unavailable = make_mask(unav7);
        rreq.wanted      = make_mask(want0);

        /* Also split sources via max_transfer=4096 so exact_count (8) < source_count (32) for [AW-R1-P1-4(b)]! */
        lynx_io_limits_t lim = lynx::zero_init<lynx_io_limits_t>();
        lim.policy       = LYNX_IO_MIN_BYTES;
        lim.sector_bytes = 4096u;
        lim.max_transfer = 4096u;

        SchedBundle sbund;
        if (!build_repair_schedule(pb.plan, rreq, &lim, sbund)) return false;
        REQ(sbund.info.method == LYNX_LOCAL_GROUP, "LRC unavail=7>l+r local subset succeeds");
        REQ(sbund.info.exact_count == 8u && sbund.info.source_count == 32u,
            "exact_count (8) < source_count (32)");

        /* [AW-R1-P1-4(b)] Segmented EXACT_SLOTS with 1 buf + 16 pieces + 1 out = 18 descriptors < 32+1! */
        lynx_need_t n_ex{};
        REQ_RC(lynx::requirements(pb.plan, LYNX_OP_REPAIR, &sbund.sched, nullptr, 1u, 18u, n_ex),
               LYNX_SUCCESS, "6b EXACT_SLOTS req (desc=18 < src_cnt+1=33)");
        REQ(n_ex.staging_bytes >= 9u * sb, "EXACT_SLOTS staging includes all 8 stitched inputs + 1 target");
        lynx::Workspace tight_ws;
        REQ_RC(tight_ws.allocate(n_ex.workspace_bytes), LYNX_SUCCESS, "6b tight ws");

        std::vector<uint8_t> flat_ex(8u * sb, 0u);
        std::vector<lynx_piece_t> ex_pcs;
        for (std::size_t e = 0u; e < 8u; ++e) {
            const lynx_range_t& rng = sbund.info.exact[e];
            REQ(rng.off == 0u && rng.len == sb, "6b exact range covers full shard");
            std::memcpy(flat_ex.data() + e * sb, shards[rng.node].data() + static_cast<std::size_t>(rng.off), sb);
            ex_pcs.push_back({static_cast<uint32_t>(e), 0u, 0u, static_cast<uint64_t>(e * sb), sb / 2u});
            ex_pcs.push_back({static_cast<uint32_t>(e), 0u, sb / 2u, static_cast<uint64_t>(e * sb + sb / 2u), sb / 2u});
        }
        std::array<lynx_ro_t, 1> ex_buf{{{flat_ex.data(), flat_ex.size()}}};
        std::vector<uint8_t> rec(sb, 0xCCu);
        std::array<lynx_rw_t, 1> rec_rw{{{rec.data(), sb}}};
        lynx_diag_t diag = lynx::zero_init<lynx_diag_t>();
        diag.status = LYNX_INTERNAL_ERROR;
        REQ_RC(lynx::run(pb.plan, sbund.sched, lynx::inputs(ex_buf, ex_pcs),
                         lynx::outputs(rec_rw), make_exec(tight_ws, nullptr, &diag)),
               LYNX_SUCCESS, "6b segmented EXACT_SLOTS repair");
        REQ(rec == shards[0u] && diag.status == LYNX_SUCCESS, "6b bit-exact + diag overwritten to SUCCESS");

        /* [P2-2] Post-overlap failure MUST overwrite stale diag.status == LYNX_SUCCESS! */
        std::vector<lynx_piece_t> bad_pcs = ex_pcs;
        bad_pcs.pop_back();
        REQ_RC(lynx::run(pb.plan, sbund.sched, lynx::inputs(ex_buf, bad_pcs),
                         lynx::outputs(rec_rw), make_exec(tight_ws, nullptr, &diag)),
               LYNX_BAD_SLICE, "6b post-overlap BAD_SLICE");
        REQ(diag.status == LYNX_BAD_SLICE, "diag.status overwritten on post-overlap error");

        /* Unavailable has 7 nodes with group 0 broken ({0, 1, 8..12}) -> MUST reject with UNCORRECTABLE! */
        const std::array<uint32_t, 7> unav_broken{0u, 1u, 8u, 9u, 10u, 11u, 12u};
        rreq.unavailable = make_mask(unav_broken);
        std::size_t b_st = 0u, b_sc = 0u;
        REQ_RC(lynx::bound<lynx_plan_repair>(pb.plan, rreq, nullptr, b_st, b_sc), LYNX_SUCCESS, "broken bound");
        lynx::Workspace b_ws;
        REQ_RC(b_ws.allocate(b_sc), LYNX_SUCCESS, "broken scratch");
        std::size_t meas_st = 0u;
        REQ_RC(lynx::measure<lynx_plan_repair>(pb.plan, rreq, nullptr, b_ws.borrow(), meas_st),
               LYNX_UNCORRECTABLE, "LRC unavail=7 broken group 0 -> UNCORRECTABLE");
    }

    /* 6c. [AW-R1-P1-3] Wide 64+16 Cyclic non-sector-aligned max_transfer=6144 with sector_bytes=4096
     *     at S=256 KiB (64 chunks/helper >= 4,096 sources, exceeding naive S/6144 bound!). */
    {
        const lynx_config_t c211 = lynx::make_config(
            LYNX_CODE_WIDE, LYNX_PROFILE_CYCLIC_F2_255, LYNX_LAYOUT_LINEAR, 64u, 16u, 0u, 262144u);
        PlanBundle pb;
        if (!create_plan_from_cfg(c211, pb)) return false;

        const std::array<uint32_t, 1> e0{3u};
        lynx_repair_request_t rreq = lynx::zero_init<lynx_repair_request_t>();
        rreq.method      = LYNX_FULL;
        rreq.objective   = LYNX_MIN_BYTES;
        rreq.trust       = LYNX_TRUST_INPUTS;
        rreq.unavailable = make_mask(e0);
        rreq.wanted      = rreq.unavailable;

        lynx_io_limits_t lim = lynx::zero_init<lynx_io_limits_t>();
        lim.policy       = LYNX_IO_MIN_BYTES;
        lim.sector_bytes = 4096u;
        lim.max_transfer = 6144u; /* Rounds down to 4096 -> 64 chunks/helper! */

        SchedBundle sbund;
        if (!build_repair_schedule(pb.plan, rreq, &lim, sbund)) return false;
        REQ(sbund.info.helper_count >= 64u &&
            sbund.info.source_count == static_cast<std::size_t>(sbund.info.helper_count) * 64u,
            "64+16 mt=6144 rounds down to 4096 -> 64 chunks/helper");
        for (std::size_t s = 0u; s < sbund.info.source_count; ++s) {
            REQ(sbund.info.sources[s].len == 4096u, "each split chunk == 4096 B");
        }
    }

    return true;
}

} // namespace

int main() {
    if (!test_suite_1_a0_baseline()) return 1;
    if (!test_suite_2_clay_e2e()) return 2;
    if (!test_suite_3_cyclic_e2e()) return 3;
    if (!test_suite_4_lrc_e2e_and_e15()) return 4;
    if (!test_suite_5_segmented_and_negative_guards()) return 5;
    if (!test_suite_6_r2_regressions()) return 6;

    std::printf("test_a0_api (C++20): PASS (%llu checks across all 13 active profiles: Clay 100/101, "
                "Cyclic 201/202/211..213/230, LRC 300/301/305/308/309, A2 4KiB + rebind, "
                "A3 VTC + E-15 AUTH_PMDS, flat/batch/segmented/overlap + R2 regressions verified)\n",
                static_cast<unsigned long long>(g_checks));
    return 0;
}
