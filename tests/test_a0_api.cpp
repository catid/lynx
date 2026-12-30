/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * test_a0_api.cpp — Comprehensive Public C++20 (<lynx/lynx.hpp>) End-to-End
 * API Verification Suite Against Compiled liblynx.so / liblynx.a (Zero Mocks).
 *
 * Exercises the seven active profiles, exact and device reads, rebinding,
 * authenticated repair, segmented buffers, placement and owning handles.
 */

#include "lynx/lynx.hpp"
#include "device_regions.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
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
                          lynx_isa_t isa = LYNX_ISA_AUTO) noexcept {
    REQ_RC(lynx::describe(cfg, out.info, isa), LYNX_SUCCESS, "describe cfg");
    REQ_RC(out.arena.allocate(static_cast<std::size_t>(out.info.plan_bytes)),
           LYNX_SUCCESS, "alloc plan arena");
    REQ_RC(out.plan.init(cfg, out.arena.borrow(), isa),
           LYNX_SUCCESS, "create plan from cfg");
    lynx_info_t pinfo{};
    REQ_RC(lynx::plan_info(out.plan, pinfo), LYNX_SUCCESS, "plan_info");
    REQ(std::memcmp(pinfo.wire.bytes, out.info.wire.bytes, LYNX_WIRE_DESCRIPTOR_BYTES) == 0,
        "plan_info wire match");
    REQ(std::memcmp(pinfo.wire_hash.bytes, out.info.wire_hash.bytes, LYNX_HASH_BYTES) == 0,
        "plan_info wire_hash match");
    return true;
}

bool create_plan_from_wire(const lynx_wire_t& wire, PlanBundle& out,
                           lynx_isa_t isa = LYNX_ISA_AUTO) noexcept {
    REQ_RC(lynx::inspect_wire(wire, out.info, isa), LYNX_SUCCESS, "describe wire");
    REQ_RC(out.arena.allocate(static_cast<std::size_t>(out.info.plan_bytes)),
           LYNX_SUCCESS, "alloc wire plan arena");
    REQ_RC(out.plan.init_from_wire(wire, out.arena.borrow(), isa),
           LYNX_SUCCESS, "create plan from wire");
    return true;
}

struct SchedBundle {
    lynx::Workspace storage;
    lynx::Workspace scratch;
    lynx::Schedule  sched;
    lynx_schedule_info_t  info{};
};

bool build_repair_schedule(
    const lynx::Plan&            plan,
    const lynx_repair_request_t& req,
    const lynx_io_policy_t*      limits,
    SchedBundle&                 out) noexcept {
    lynx_repair_sizes_t sizes{};
    REQ_RC(lynx_repair_sizes(plan.get(), &req, limits, &sizes), LYNX_SUCCESS, "repair sizes");
    REQ(sizes.storage_bytes && sizes.scratch_bytes, "nonzero sizes");
    REQ_RC(out.scratch.allocate(sizes.scratch_bytes), LYNX_SUCCESS, "alloc build scratch");
    REQ_RC(out.storage.allocate(sizes.storage_bytes), LYNX_SUCCESS, "alloc sched storage");
    REQ_RC(out.sched.init(plan, req, out.storage.borrow(), out.scratch.borrow(), limits),
           LYNX_SUCCESS, "prepare repair");
    REQ_RC(out.sched.info(out.info), LYNX_SUCCESS, "schedule info");

    return true;
}

bool verify_plane_slot_bijection(const lynx::Plan& plan, const lynx_info_t& info) noexcept {
    const uint32_t sample_nodes = (info.n < 8u) ? info.n : 8u;
    std::vector<uint8_t> seen(info.alpha, 0u);
    for (uint32_t nd = 0u; nd < sample_nodes; ++nd) {
        std::fill(seen.begin(), seen.end(), 0u);
        for (uint32_t z = 0u; z < info.alpha; ++z) {
            lynx_plane_extent_t extent{};
            REQ_RC(lynx_plane_info(plan.get(), nd, z, &extent), LYNX_SUCCESS, "plane_info");
            REQ(extent.length == info.subpacket_bytes && extent.length != 0, "uniform length");
            const auto phys = extent.offset / extent.length;

            REQ(phys < info.alpha && seen[static_cast<std::size_t>(phys)] == 0u, "plane_slot bijection");
            seen[static_cast<std::size_t>(phys)] = 1u;
        }
    }
    return true;
}

/* Full end-to-end encode -> digest -> verify -> A2 coalesced repair -> VTC check on any profile. */
bool run_profile_roundtrip(
    const lynx_config_t&        cfg,
    std::span<const uint32_t>   erased,
    LynxRepairMode              method,
    bool                        test_wire_reopen,
    bool                        test_exact_slots,
    bool                        test_vtc_flip,
    const char*                 label,
    uint64_t                    slow = 0u,
    uint32_t                    cap = 0u) noexcept {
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

    /* Compute STRIPE-V2 digest and run authenticated + unauthenticated verify. */
    lynx_hash_t stripe_digest{};
    REQ_RC(lynx::digest(active_plan, lynx::inputs(data_ro), 77u, 5u, nullptr, stripe_digest, x),
           LYNX_SUCCESS, "stripe digest");

    REQ_RC(lynx::verify(active_plan, lynx::inputs(all_ro), x), LYNX_SUCCESS, "verify clean");

    lynx_integrity_t sauth = lynx_integrity_t{};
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
    lynx_repair_request_t rreq = lynx_repair_request_t{};
    rreq.method      = method;
    rreq.slow.words[0] = slow;
    rreq.max_helpers = cap;
    rreq.objective   = LYNX_MIN_BYTES;
    rreq.unavailable = make_mask(erased);
    rreq.wanted      = rreq.unavailable;
    rreq.trust       = LYNX_TRUST_INPUTS;

    SchedBundle sbund;
    if (!build_repair_schedule(active_plan, rreq, nullptr, sbund)) return false;
    REQ(!(sbund.info.helpers.words[0] & slow), "no slow helpers in selected recipe");
    if (cap) REQ(sbund.info.helper_count == cap, "exact requested helper cap");
    if (cfg.profile == 230u && erased.size() >= 9u && erased.size() <= 12u &&
        cfg.shard_bytes >= 262144u && !cap) {
        const auto e = erased.size();
        REQ(sbund.info.logical_bytes == (64u * e + (80u - 5u * e) * e) * (sb / 16u),
            "distinct groups read exactly the required planes");
    }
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

    lynx_integrity_t lauth = lynx_integrity_t{};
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
    lynx_diag_t diag = lynx_diag_t{};
    REQ_RC(sbund.sched.repair_into(active_plan, rep_in_src, rep_out,
                     make_exec(ws, &lauth, &diag)),
           LYNX_SUCCESS, label);
    REQ(diag.status == LYNX_SUCCESS, "diag.status == SUCCESS");
    for (std::size_t oi = 0u; oi < sbund.info.output_count; ++oi) {
        REQ(rec[oi] == shards[sbund.info.outputs[oi].node], "SOURCE_SLOTS bit-exact match");
    }

    if (test_vtc_flip && sbund.info.exact_count) {
        std::vector<lynx_leaf_t> manifest(sbund.info.exact_count);
        std::vector<lynx_ro_t> exact;
        for (std::size_t i = 0; i < manifest.size(); ++i) {
            const auto& range = sbund.info.exact[i];
            REQ(range.off < sb && range.len <= sb - range.off, "helper in shard");
            std::array<lynx_ro_t, 1> buf{{{shards[range.node].data() + static_cast<std::size_t>(range.off), static_cast<std::size_t>(range.len)}}};
            exact.push_back(buf[0]);
            manifest[i].generation = 5u;
            REQ_RC(lynx::digest(active_plan, lynx::inputs(buf), 77u, 5u, &range,
                                manifest[i].digest, lynx::exec(ws.borrow())), LYNX_SUCCESS, "helper leaf");
        }
        manifest.insert(manifest.end(), leaves.begin(), leaves.end());
        lynx_integrity_t combined = lauth;
        combined.scheme = LYNX_HELPER_AND_TARGET_SHA256;
        combined.leaves = manifest.data();
        combined.leaf_count = manifest.size();
        REQ_RC(sbund.sched.repair_into(active_plan, rep_in_src, rep_out, make_exec(ws, &combined)),
               LYNX_SUCCESS, "helper and target authentication");
        for (auto& r : rec) std::fill(r.begin(), r.end(), 0xA5u);
        const auto before = rec;
        const auto& first = sbund.info.exact[0];
        shards[first.node][static_cast<std::size_t>(first.off)] ^= 1u;
        REQ_RC(sbund.sched.repair_into(active_plan, lynx::inputs(exact), rep_out, make_exec(ws, &combined)),
               LYNX_INTEGRITY_FAILURE, "reject corrupt exact helper");
        shards[first.node][static_cast<std::size_t>(first.off)] ^= 1u;
        REQ(rec == before, "no mutation on corrupt exact helper");
        manifest.front().digest.bytes[0] ^= 1u;
        REQ_RC(sbund.sched.repair_into(active_plan, rep_in_src, rep_out, make_exec(ws, &combined)),
               LYNX_INTEGRITY_FAILURE, "reject mismatched helper");
        REQ(rec == before, "no mutation on helper failure");
    }

    /* 2. Stale binding_hash MUST return LYNX_STALE with ZERO output mutation! */
    lynx_hash_t stale_binding = captured_binding;
    stale_binding.bytes[31] ^= 0x80u;
    for (auto& r : rec) std::fill(r.begin(), r.end(), 0x5Au);
    const std::vector<std::vector<uint8_t>> snap_stale = rec;
    REQ_RC(sbund.sched.repair_into(active_plan, lynx::inputs(src_ro, {}, &stale_binding),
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
        REQ_RC(sbund.sched.repair_into(active_plan, rep_in_src, rep_out,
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
        REQ_RC(sbund.sched.repair_into(active_plan, lynx::inputs(ex_ro), rep_out,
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
    const lynx_isa_t host_isa = lynx::detected_isa();
#if defined(__wasm__)
    REQ(host_isa >= LYNX_ISA_SCALAR && host_isa <= LYNX_ISA_WASM_SIMD128, "detected_isa");
#else
    REQ(host_isa >= LYNX_ISA_SCALAR && host_isa <= LYNX_ISA_NEON, "detected_isa");
#endif

    lynx::Workspace ws;
    REQ_RC(ws.allocate(1024u), LYNX_SUCCESS, "ws alloc");
    REQ(ws && ws.size() == 1024u, "ws valid");
    REQ((reinterpret_cast<std::uintptr_t>(ws.data()) % LYNX_ALIGNMENT) == 0u, "ws 64B aligned");
    lynx::Workspace ws_moved = std::move(ws);
    REQ(!ws && ws_moved && ws_moved.size() == 1024u, "ws move ctor");
    ws = std::move(ws_moved);
    REQ(ws && !ws_moved && ws.size() == 1024u, "ws move assign");

    const lynx_config_t cfg = lynx_config_t{LYNX_PROFILE_CLAY_SHARED16, LYNX_LAYOUT_LINEAR, 0u, 10u, 4u, 0u, 1048576u};
    lynx_info_t info{};
    REQ_RC(lynx::describe(cfg, info), LYNX_SUCCESS, "describe clay101 10+4");
    REQ(info.n == 14u && info.alpha == 16u, "clay101 10+4 geometry");

    lynx_wire_header_t whdr{};
    lynx_wire_t wdesc{};
    REQ_RC(lynx::wire_unpack(info.wire, whdr), LYNX_SUCCESS, "wire_unpack");
    REQ_RC(lynx::wire_pack(whdr, wdesc), LYNX_SUCCESS, "wire_pack");
    REQ(std::memcmp(wdesc.bytes, info.wire.bytes, sizeof(wdesc.bytes)) == 0, "wire roundtrip");

    lynx_info_t inspected{};
    REQ_RC(lynx::inspect_wire(wdesc, inspected), LYNX_SUCCESS, "inspect_wire");
    REQ(inspected.profile == LYNX_PROFILE_CLAY_SHARED16, "inspect profile");

    lynx_config_t rec = lynx_config_t{};
    const lynx_workload_t empty_wl = lynx_workload_t{};
    const lynx_config_t wide_req = lynx_config_t{LYNX_PROFILE_AUTO, LYNX_LAYOUT_AUTO, 0u, 64u, 16u, 0u, 16384u};
    REQ_RC(lynx::recommend_profile(wide_req, empty_wl, rec), LYNX_SUCCESS, "recommend wide");
    REQ(rec.profile == LYNX_PROFILE_TRANSPOSE_FLAT_T16, "recommend TRANSPOSE_FLAT_T16");

    const lynx_config_t clay_small = lynx_config_t{LYNX_PROFILE_AUTO, LYNX_LAYOUT_AUTO, 0u, 10u, 4u, 0u, 4096u};
    REQ_RC(lynx::recommend_profile(clay_small, empty_wl, rec), LYNX_SUCCESS, "recommend clay small");
    REQ(rec.profile == LYNX_PROFILE_CLAY_SHARED16, "recommend SHARED16");

    const lynx_config_t c100_ret = lynx_config_t{100u, LYNX_LAYOUT_LINEAR, 0u, 10u, 4u, 0u, 16384u};
    const lynx_config_t c308_ret = lynx_config_t{308u, LYNX_LAYOUT_LINEAR, 0u, 16u, 4u, 2u, 4096u};
    lynx_info_t iret{};
    REQ_RC(lynx::describe(c100_ret, iret), LYNX_UNSUPPORTED, "retired 100");
    REQ_RC(lynx::describe(c308_ret, iret), LYNX_UNSUPPORTED, "retired 308");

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
    lynx_ec_request_t ec = lynx_ec_request_t{};
    ec.mode = LYNX_EC_AUTH_PMDS;
    ec.error_budget = LYNX_EC_MAX_RADIUS;
    lynx_ec_result_t rep = lynx_ec_result_t{};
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
    /* 2a. Clay 101 SHARED16 10+4 Linear + 16+4 SHARED_ROTATE. */
    {
        const lynx_config_t c101_lin = lynx_config_t{LYNX_PROFILE_CLAY_SHARED16, LYNX_LAYOUT_LINEAR, 0u, 10u, 4u, 0u, 16384u};
        const std::array<uint32_t, 1> e1{3u};
        const std::array<uint32_t, 4> e4{0u, 5u, 10u, 13u};
        if (!run_profile_roundtrip(c101_lin, e1, LYNX_REPAIR_AUTO, true, true, true, "Clay101 10+4 LIN single")) return false;
        if (!run_profile_roundtrip(c101_lin, e1, LYNX_FULL, false, true, false, "Clay101 10+4 LIN full")) return false;
        if (!run_profile_roundtrip(c101_lin, e4, LYNX_REPAIR_AUTO, false, true, true, "Clay101 10+4 LIN 4-erasure")) return false;
    }
    {
        const lynx_config_t c101_16 = lynx_config_t{LYNX_PROFILE_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 0u, 16u, 4u, 0u, 16384u};
        const std::array<uint32_t, 1> e1{2u};
        if (!run_profile_roundtrip(c101_16, e1, LYNX_REPAIR_AUTO, true, false, true, "Clay101 16+4 SharedRotate")) return false;
    }

    /* 2b. Clay 101 SHARED16 (6+4 & 10+4 SHARED_ROTATE): rebind_io, max_transfer,
     *     resident cache, repair_private, repair_flat, repair_batch, BDD locate/correct! */
    const lynx_config_t c101 = lynx_config_t{LYNX_PROFILE_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 0u, 10u, 4u, 0u, 8192u};
    {
        const std::array<uint32_t, 1> e1{4u};
        const std::array<uint32_t, 3> e3{1u, 9u, 12u};
        if (!run_profile_roundtrip(c101, e1, LYNX_REPAIR_AUTO, true, true, true, "SHARED16 10+4 single")) return false;
        if (!run_profile_roundtrip(c101, e3, LYNX_REPAIR_AUTO, false, true, true, "SHARED16 10+4 3-erasure")) return false;

        const lynx_config_t c101_6 = lynx_config_t{LYNX_PROFILE_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 0u, 6u, 4u, 0u, 4096u};
        const std::array<uint32_t, 1> e6{2u};
        if (!run_profile_roundtrip(c101_6, e6, LYNX_REPAIR_AUTO, true, true, true, "SHARED16 6+4 EQUAL_PACKED")) return false;
    }

    /* Deep feature test on SHARED16 10+4 @ 8192 B: node_info, rebind_io, max_transfer split,
     * resident slice, repair_flat, repair_batch (mixed good/bad leaf), BDD locate & correct! */
    PlanBundle pb;
    if (!create_plan_from_cfg(c101, pb)) return false;

    for (uint32_t nd = 0u; nd < pb.info.n; ++nd) {
        lynx_node_info_t ni{};
        REQ_RC(lynx::node_info(pb.plan, nd, ni), LYNX_SUCCESS, "Clay node_info");
        REQ(ni.kind == ((nd < 10u) ? LYNX_DATA : LYNX_GLOBAL), "Clay node kind");
        REQ(ni.local_group == UINT32_MAX, "Clay local_group NONE");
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
    lynx_repair_request_t rreq = lynx_repair_request_t{};
    rreq.objective   = LYNX_MIN_BYTES;
    rreq.trust       = LYNX_TRUST_INPUTS;
    rreq.unavailable = make_mask(er);
    rreq.wanted      = rreq.unavailable;

    SchedBundle s_orig;
    if (!build_repair_schedule(pb.plan, rreq, nullptr, s_orig)) return false;

    lynx_range_t res_rng{0u, LYNX_STORED, 0u, sb};
    lynx_io_policy_t lim = lynx_io_policy_t{};
    lim.policy         = LYNX_IO_DEVICE;
    lim.sector_bytes   = 512u;
    auto transfer_regions = device_regions(pb.info.n, sb, 2048u);
    lim.regions = transfer_regions.data();
    lim.region_count = transfer_regions.size();
    lim.resident       = &res_rng;
    lim.resident_count = 1u;

    SchedBundle s_rebound;
    lynx_repair_sizes_t sizes{};
    REQ_RC(lynx_rebind_sizes(pb.plan.get(), s_orig.sched.get(), &lim, &sizes), LYNX_SUCCESS, "rebind sizes");
    REQ_RC(s_rebound.scratch.allocate(sizes.scratch_bytes), LYNX_SUCCESS, "rebind scratch");
    REQ_RC(s_rebound.storage.allocate(sizes.storage_bytes), LYNX_SUCCESS, "rebind storage");
    REQ_RC(s_rebound.sched.rebind(pb.plan, s_orig.sched, &lim,
                                 s_rebound.storage.borrow(), s_rebound.scratch.borrow()), LYNX_SUCCESS, "rebind");
    REQ_RC(s_rebound.sched.info(s_rebound.info), LYNX_SUCCESS, "rebind info");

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

    lynx_flat_io_t fio{LYNX_SOURCE_SLOTS, 0, &s_rebound.info.binding_hash,
                       flat_src.data(), flat_src.size(), in_pcs.data(), in_pcs.size(),
                       flat_dst.data(), flat_dst.size(), out_pcs.data(), out_pcs.size()};
    lynx_integrity_t flat_auth{};
    flat_auth.scheme = LYNX_LEAF_SHA256;
    flat_auth.stripe_id = 99u;
    flat_auth.generation = 7u;
    flat_auth.leaves = flat_leaves.data();
    flat_auth.leaf_count = flat_leaves.size();
    REQ_RC(s_rebound.sched.repair_into(pb.plan, fio, lynx::exec(ws.borrow(), 1, nullptr, nullptr, &flat_auth)),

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
    lynx_integrity_t a0 = lynx_integrity_t{};
    a0.scheme = LYNX_LEAF_SHA256; a0.stripe_id = 99u; a0.generation = 7u;
    a0.leaves = &tgt_leaf; a0.leaf_count = 1u;
    lynx_integrity_t a1 = a0; a1.leaves = &bad_leaf;

    const lynx_exec_t bx0 = make_exec(ws, &a0);
    const lynx_exec_t bx1 = make_exec(ws, &a1);
    lynx_job_t j0 = lynx_job_t{};
    j0.in = &b_in; j0.out = &b_o0; j0.exec = &bx0;
    lynx_job_t j1 = lynx_job_t{};
    j1.in = &b_in; j1.out = &b_o1; j1.exec = &bx1;
    std::array<const lynx_job_t*, 2> jobs{{&j0, &j1}};
    std::array<LynxResult, 2> statuses{{LYNX_INTERNAL_ERROR, LYNX_INTERNAL_ERROR}};
    REQ_RC(lynx::repair_batch(pb.plan, s_rebound.sched, jobs, statuses),
           LYNX_INTEGRITY_FAILURE, "repair_batch mixed");
    REQ(statuses[0] == LYNX_SUCCESS && statuses[1] == LYNX_INTEGRITY_FAILURE, "batch statuses");
    REQ(b_out0 == shards[2u], "batch job 0 bit-exact");
    REQ(b_out1 == b_out1_snap, "batch job 1 zero mutation on VTC failure");

    // The same pool may run independent jobs concurrently. Authentication
    // failures must leave the affected job untouched, irrespective of order.
    lynx_need_t mt_need{};
    REQ_RC(lynx::requirements(pb.plan, LYNX_OP_REPAIR, &s_rebound.sched, nullptr, 2u,
                              s_rebound.info.source_count + 4u, mt_need),
           LYNX_SUCCESS, "parallel repair requirements");
    lynx::Workspace left, right;
    REQ(ensure_ws(left, mt_need.workspace_bytes) && ensure_ws(right, mt_need.workspace_bytes),
        "two disjoint workspaces");
    unsigned calls = 0;
    const auto pool = +[](void* ctx, uint32_t workers, std::size_t count, LynxTaskFn task, void* arg) {
        ++*static_cast<unsigned*>(ctx);
        if (workers < 2u) {
            task(arg, 0, 0, count);
            return;
        }
        std::thread other(task, arg, 1u, count / 2u, count);
        task(arg, 0u, 0u, count / 2u);
        other.join();
    };
    auto x0 = lynx::exec(left.borrow(), 2u, pool, &calls, &a0);
    auto x1 = lynx::exec(right.borrow(), 2u, pool, &calls, &a1);
    j0.exec = &x0;
    j1.exec = &x1;
    std::fill(b_out0.begin(), b_out0.end(), 0x33u);
    REQ_RC(lynx::repair_batch(pb.plan, s_rebound.sched, jobs, statuses),
           LYNX_INTEGRITY_FAILURE, "parallel batch mixed");
    REQ(calls == 1u && statuses[0] == LYNX_SUCCESS && statuses[1] == LYNX_INTEGRITY_FAILURE,
        "one batch callback with independent status slots");
    REQ(b_out0 == shards[2u] && b_out1 == b_out1_snap, "parallel batch mutation boundaries");
    b_dst0_rw[0].bytes = sb - 1u;
    REQ_RC(lynx::repair_batch(pb.plan, s_rebound.sched, jobs, statuses),
           LYNX_INVALID_SIZE, "first batch failure in input order");
    REQ(statuses[0] == LYNX_INVALID_SIZE && statuses[1] == LYNX_INTEGRITY_FAILURE,
        "parallel batch distinct failures");
    b_dst0_rw[0].bytes = sb;
    x1.workspace = x0.workspace;
    REQ_RC(lynx::repair_batch(pb.plan, s_rebound.sched, jobs, statuses),
           LYNX_INTEGRITY_FAILURE, "serial reuse of shared workspace");
    REQ(b_out0 == shards[2u] && b_out1 == b_out1_snap, "shared scratch mutation boundaries");
    j0.exec = &bx0;
    j1.exec = &bx1;
    std::fill(flat_dst.begin(), flat_dst.end(), 0x77u);
    calls = 0;
    REQ_RC(s_rebound.sched.repair_into(pb.plan, fio, x0), LYNX_SUCCESS, "parallel flat repair");
    REQ(flat_dst == shards[2u] && calls > 0, "flat repair forwards the executor");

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

    /* Clay BDD locate + correct (2 silent errors + STRIPE_SHA256 VTC, plus error_budget cap & AUTH_PMDS reject!). */
    const std::vector<std::vector<uint8_t>> clean_shards = shards;
    shards[1u][100u] ^= 0x3Cu;
    shards[8u][7000u] ^= 0xA1u;

    lynx_integrity_t sauth = lynx_integrity_t{};
    sauth.scheme = LYNX_STRIPE_SHA256; sauth.stripe_id = 99u; sauth.generation = 7u;
    sauth.expected_digest = stripe_digest;

    /* AUTH_PMDS MUST return LYNX_UNSUPPORTED on Clay (even with valid STRIPE_SHA256!). */
    lynx_ec_request_t ec_pmds = lynx_ec_request_t{};
    ec_pmds.mode = LYNX_EC_AUTH_PMDS;
    ec_pmds.error_budget = LYNX_EC_MAX_RADIUS;
    lynx_ec_result_t rep = lynx_ec_result_t{};
    REQ_RC(lynx::correct(pb.plan, ec_pmds, lynx::outputs(arw), rep, make_exec(ws, &sauth)),
           LYNX_UNSUPPORTED, "Clay AUTH_PMDS rejected");

    /* error_budget = 1 cap rejects 2 silent errors with ZERO mutation! */
    lynx_ec_request_t ec_cap1 = lynx_ec_request_t{};
    ec_cap1.mode = LYNX_EC_BOUNDED_DISTANCE;
    ec_cap1.error_budget = 1u;
    const std::vector<std::vector<uint8_t>> corrupted_snap = shards;
    REQ_RC(lynx::correct(pb.plan, ec_cap1, lynx::outputs(arw), rep, make_exec(ws, &sauth)),
           LYNX_UNCORRECTABLE, "Clay error_budget=1 cap");
    REQ(shards == corrupted_snap, "Clay zero mutation on error_budget cap");

    /* Full-radius BDD locate (non-mutating!) then correct (atomic VTC!). */
    lynx_ec_request_t ec_bdd = lynx_ec_request_t{};
    ec_bdd.mode = LYNX_EC_BOUNDED_DISTANCE;
    ec_bdd.error_budget = LYNX_EC_MAX_RADIUS;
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
    /* 3d. Profile 230 Flat T16 (64+16 @ 65,536 B: 0-overread 4 KiB planes!):
     *     single (8.6875S = 139 planes), cross-group pair (268 planes), same-group pair (970 planes), 4-erasure! */
    {
        const lynx_config_t c230 = lynx_config_t{LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR, 0u, 64u, 16u, 0u, 65536u};
        const std::array<uint32_t, 1> e1{5u};
        const std::array<uint32_t, 2> e_cross{0u, 1u};   /* groups 0 & 1 -> cross-group */
        const std::array<uint32_t, 2> e_same{0u, 16u};   /* both group 0 -> same-group  */
        const std::array<uint32_t, 4> e4{3u, 19u, 64u, 79u};
        if (!run_profile_roundtrip(c230, e1, LYNX_SINGLE, true, true, true, "FlatT16 single")) return false;
        if (!run_profile_roundtrip(c230, e_cross, LYNX_PAIR, false, true, true, "FlatT16 cross-pair")) return false;
        if (!run_profile_roundtrip(c230, e_same, LYNX_PAIR, false, false, true, "FlatT16 same-pair")) return false;
        if (!run_profile_roundtrip(c230, e4, LYNX_FULL, false, false, false, "FlatT16 4-erasure")) return false;
    }

    {
        /* Flat T16 230 single error location, correction and erasure VTC. */
        const lynx_config_t c230 = lynx_config_t{LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR, 0u, 64u, 16u, 0u, 4096u};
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

        REQ(pb.info.caps & LYNX_CAP_BDD, "Flat T16 single-error support");
        lynx_ec_request_t ec{};
        ec.error_budget = 1u;
        lynx_ec_result_t rep{};
        const auto clean = shards;
        std::vector<lynx_ro_t> aro(80);
        for (unsigned i = 0; i < 80u; ++i) aro[i] = {shards[i].data(), sb};
        lynx_integrity_t auth{};
        auth.scheme = LYNX_STRIPE_SHA256;
        REQ_RC(lynx::digest(pb.plan, lynx::inputs(dro), 0, 0, nullptr, auth.expected_digest,
                            lynx::exec(ws.borrow())), LYNX_SUCCESS, "T16 auth");
        auto ex = make_exec(ws, &auth);
        for (unsigned f = 0; f < 80u; ++f) {
            for (unsigned dense = 0; dense < 2u; ++dense) {
                if (dense) {
                    for (auto& v : shards[f]) v ^= 0xa5u;
                } else shards[f][sb - 1u - f] ^= 1u;
                const auto damaged = shards[f];
                REQ_RC(lynx::locate(pb.plan, ec, lynx::inputs(aro), rep, ex),
                       LYNX_SUCCESS, "T16 locate");
                REQ(rep.errors == 1 && mask_has(rep.error_nodes, f) && shards[f] == damaged,
                    "T16 read-only location");
                if (!f) {
                    auth.expected_digest.bytes[0] ^= 1u;
                    REQ_RC(lynx::correct(pb.plan, ec, lynx::outputs(arw), rep, ex),
                           LYNX_INTEGRITY_FAILURE, "T16 bad digest");
                    REQ(shards[f] == damaged, "T16 atomic auth failure");
                    auth.expected_digest.bytes[0] ^= 1u;
                }
                REQ_RC(lynx::correct(pb.plan, ec, lynx::outputs(arw), rep, ex),
                       LYNX_SUCCESS, "T16 correction");
                REQ(shards == clean && rep.errors == 1 && mask_has(rep.error_nodes, f), "T16 exact");
            }
        }
        for (std::size_t pos : {0u, 4095u}) {
            shards[0][0] ^= 1u;
            shards[79][pos] ^= 2u;
            const auto bad = shards;
            REQ_RC(lynx::correct(pb.plan, ec, lynx::outputs(arw), rep, lynx::exec(ws.borrow())),
                   LYNX_UNCORRECTABLE, "T16 reject double error");
            REQ_RC(lynx::correct(pb.plan, ec, lynx::outputs(arw), rep, ex),
                   LYNX_UNCORRECTABLE, "T16 reject authenticated double error");
            REQ(shards == bad, "T16 atomic double error");
            shards[0][0] ^= 1u;
            shards[79][pos] ^= 2u;
        }
        const std::array<uint32_t, 2> era{10u, 65u};
        std::fill(shards[10u].begin(), shards[10u].end(), 0xAAu);
        std::fill(shards[65u].begin(), shards[65u].end(), 0xBBu);
        lynx_ec_request_t ec_er = lynx_ec_request_t{};
        ec_er.mode = LYNX_EC_BOUNDED_DISTANCE;
        ec_er.erased = make_mask(era);
        REQ_RC(lynx::correct(pb.plan, ec_er, lynx::outputs(arw), rep, lynx::exec(ws.borrow())),
               LYNX_SUCCESS, "FlatT16 erasure-only VTC correct");
        REQ(shards == clean && rep.erasures == 2u && rep.errors == 0u, "FlatT16 erasure VTC exact");
    }

    return true;
}

/* ========================================================================== */
/* Suite 4: Active MR-LRC (300, 311, 312) + Mandatory E-15 Security           */
/* ========================================================================== */

bool test_suite_4_lrc_e2e_and_e15() noexcept {
    /* 4a. Roundtrips on active MR-LRC profiles (300 GF8 & GF16, 311 MR2 GF8, 312 MR3 GF8). */
    const lynx_config_t c300_f8 = lynx_config_t{LYNX_PROFILE_LRC_MR_SUMRANK, LYNX_LAYOUT_LINEAR, 0u, 12u, 2u, 2u, 4096u};
    const lynx_config_t c300_f16 = lynx_config_t{LYNX_PROFILE_LRC_MR_SUMRANK, LYNX_LAYOUT_LINEAR, 0u, 16u, 4u, 2u, 4096u};
    const lynx_config_t c311_20 = lynx_config_t{LYNX_PROFILE_LRC_MR2_GF8, LYNX_LAYOUT_CIRCULAR_INTERLEAVED, 0u, 20u, 3u, 2u, 4096u};
    const lynx_config_t c311_16 = lynx_config_t{LYNX_PROFILE_LRC_MR2_GF8, LYNX_LAYOUT_LINEAR, 0u, 16u, 3u, 2u, 4096u};
    const lynx_config_t c312_21 = lynx_config_t{LYNX_PROFILE_LRC_MR3_GF8, LYNX_LAYOUT_LINEAR, 0u, 21u, 3u, 3u, 4096u};

    {
        const std::array<uint32_t, 1> e1{2u};
        const std::array<uint32_t, 2> e2_same{0u, 1u};
        const std::array<uint32_t, 4> e4_mr{0u, 1u, 8u, 9u};
        const std::array<uint32_t, 5> e5_mr20{0u, 1u, 2u, 10u, 11u};
        const std::array<uint32_t, 6> e6_mr21{0u, 1u, 7u, 8u, 14u, 15u};
        if (!run_profile_roundtrip(c300_f8, e1, LYNX_LOCAL_GROUP, true, true, true, "LRC300 GF8 local")) return false;
        if (!run_profile_roundtrip(c300_f16, e4_mr, LYNX_MULTI, true, true, true, "LRC300 GF16 4-erasure")) return false;
        if (!run_profile_roundtrip(c311_16, e2_same, LYNX_PAIR, true, true, true, "LRC311 16+2+3 pair")) return false;
        if (!run_profile_roundtrip(c311_20, e5_mr20, LYNX_MULTI, true, true, true, "LRC311 20+2+3 5-erasure")) return false;
        if (!run_profile_roundtrip(c312_21, e6_mr21, LYNX_MULTI, true, true, true, "LRC312 21+3+3 6-erasure")) return false;
    }

    /* 4b. LRC 311: verify wanted ⊂ unavailable local-group isolation, LYNX_REQUIRE_LEAVES gate,
     *     and unrecoverable erasure set -> LYNX_UNCORRECTABLE! */
    {
        PlanBundle pb;
        if (!create_plan_from_cfg(c311_16, pb)) return false;

        /* Wanted = {0} (group 0), Unavailable = {0, 8} (8 is in group 1) -> purely local group 0! */
        const std::array<uint32_t, 2> unav{0u, 8u};
        const std::array<uint32_t, 1> want{0u};
        lynx_repair_request_t rreq = lynx_repair_request_t{};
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
        REQ_RC(sbund.sched.repair_into(pb.plan, lynx::inputs(sro, {}, &sbund.info.binding_hash),
                         lynx::outputs(orw), lynx::exec(ws.borrow())),
               LYNX_AUTH_REQUIRED, "LYNX_REQUIRE_LEAVES without auth -> AUTH_REQUIRED");

        /* Unrecoverable 7-node erasure (> l + r = 6) -> LYNX_UNCORRECTABLE! */
        const std::array<uint32_t, 7> too_many{0u, 1u, 2u, 3u, 4u, 5u, 6u};
        rreq.method      = LYNX_REPAIR_AUTO;
        rreq.trust       = LYNX_TRUST_INPUTS;
        rreq.unavailable = make_mask(too_many);
        rreq.wanted      = rreq.unavailable;
        lynx_repair_sizes_t sizes{};
        REQ_RC(lynx_repair_sizes(pb.plan.get(), &rreq, nullptr, &sizes),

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
        {c300_f8,  {1u, 7u, 0u},  2u, "LRC300 12+2+2 AUTH_PMDS e=2"},
        {c300_f16, {2u, 9u, 18u}, 3u, "LRC300 16+2+4 AUTH_PMDS e=3"},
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
        lynx_ec_request_t ec = lynx_ec_request_t{};
        ec.mode = LYNX_EC_AUTH_PMDS;
        ec.error_budget = LYNX_EC_MAX_RADIUS;
        REQ_RC(lynx::requirements(pb.plan, LYNX_OP_CORRECT, nullptr, &ec, 1u, n, n_cor), LYNX_SUCCESS, tc.name);
        lynx::Workspace ws;
        REQ_RC(ws.allocate(n_cor.workspace_bytes), LYNX_SUCCESS, "pmds ws");
        REQ_RC(lynx::encode(pb.plan, lynx::inputs(dro), lynx::outputs(prw), lynx::exec(ws.borrow())), LYNX_SUCCESS, tc.name);

        lynx_hash_t sd{};
        REQ_RC(lynx::digest(pb.plan, lynx::inputs(dro), 305u, 9u, nullptr, sd, lynx::exec(ws.borrow())), LYNX_SUCCESS, tc.name);
        lynx_integrity_t sauth = lynx_integrity_t{};
        sauth.scheme = LYNX_STRIPE_SHA256; sauth.stripe_id = 305u; sauth.generation = 9u;
        sauth.expected_digest = sd;

        const std::vector<std::vector<uint8_t>> clean = shards;
        for (uint32_t ei = 0u; ei < tc.err_cnt; ++ei) {
            shards[tc.err_pos[ei]][512u + ei * 37u] ^= static_cast<uint8_t>(0x55u + ei * 17u);
        }
        const std::vector<std::vector<uint8_t>> corrupted = shards;

        /* 1. Missing auth or leaf-only auth MUST fail pre-read with LYNX_AUTH_REQUIRED! */
        lynx_ec_result_t rep = lynx_ec_result_t{};
        REQ_RC(lynx::correct(pb.plan, ec, lynx::outputs(arw), rep, lynx::exec(ws.borrow())),
               LYNX_AUTH_REQUIRED, "AUTH_PMDS NULL auth");
        lynx_leaf_t dummy_leaf{};
        lynx_integrity_t leaf_only = lynx_integrity_t{};
        leaf_only.scheme = LYNX_LEAF_SHA256; leaf_only.leaves = &dummy_leaf; leaf_only.leaf_count = 1u;
        REQ_RC(lynx::correct(pb.plan, ec, lynx::outputs(arw), rep, make_exec(ws, &leaf_only)),
               LYNX_AUTH_REQUIRED, "AUTH_PMDS leaf-only auth");
        REQ(shards == corrupted, "zero mutation on AUTH_REQUIRED");

        /* 2. Wrong stripe digest (silent-miscorrection trap!) MUST reject with ZERO mutation! */
        lynx_integrity_t wrong_sauth = sauth;
        wrong_sauth.expected_digest.bytes[0] ^= 0x01u;
        lynx_ec_result_t rep_snap = rep;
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

    /* 4d. Non-AUTH_PMDS profiles (e.g. Flat64-R6 106, which sets BDD without AUTH_PMDS) MUST reject
     *     LYNX_EC_AUTH_PMDS with LYNX_UNSUPPORTED; while Exact-MR 311 & 312 set CAP_MR | CAP_AUTH_PMDS | CAP_BDD! */
    for (const auto& mr_cfg : {c311_20, c312_21}) {
        PlanBundle pb;
        if (!create_plan_from_cfg(mr_cfg, pb)) return false;
        REQ((pb.info.caps & (LYNX_CAP_MR | LYNX_CAP_AUTH_PMDS | LYNX_CAP_BDD)) ==
            (LYNX_CAP_MR | LYNX_CAP_AUTH_PMDS | LYNX_CAP_BDD), "311/312 set CAP_MR|CAP_AUTH_PMDS|CAP_BDD");
    }
    {
        PlanBundle pb;
        if (!create_plan_from_cfg(lynx::flat6(10, 4096u), pb)) return false;
        REQ((pb.info.caps & LYNX_CAP_AUTH_PMDS) == 0u, "106 must NOT set CAP_AUTH_PMDS");
        lynx_ec_request_t ec = lynx_ec_request_t{};
        ec.mode = LYNX_EC_AUTH_PMDS;
        ec.error_budget = LYNX_EC_MAX_RADIUS;
        lynx_need_t need{};
        REQ_RC(lynx::requirements(pb.plan, LYNX_OP_CORRECT, nullptr, &ec, 1u, pb.info.n, need),
               LYNX_UNSUPPORTED, "non-PMDS requirements AUTH_PMDS -> UNSUPPORTED");

        std::vector<std::vector<uint8_t>> shards(pb.info.n, std::vector<uint8_t>(4096u, 0x42u));
        std::vector<lynx_rw_t> arw(pb.info.n);
        for (uint32_t i = 0u; i < pb.info.n; ++i) arw[i] = {shards[i].data(), 4096u};
        lynx::Workspace ws;
        REQ_RC(ws.allocate(262144u), LYNX_SUCCESS, "ws non-pmds");
        lynx_integrity_t sauth = lynx_integrity_t{};
        sauth.scheme = LYNX_STRIPE_SHA256;
        lynx_ec_result_t rep = lynx_ec_result_t{};
        REQ_RC(lynx::correct(pb.plan, ec, lynx::outputs(arw), rep, make_exec(ws, &sauth)),
               LYNX_UNSUPPORTED, "non-PMDS correct AUTH_PMDS -> UNSUPPORTED");
    }

    /* 4e. Profile 311 (16+2+3, d=5) BDD locate & atomic VTC correct (2 silent errors, 2e=4 <= d-1=4). */
    {
        PlanBundle pb;
        if (!create_plan_from_cfg(c311_16, pb)) return false;
        const std::size_t sb = 4096u;
        const uint32_t k = c311_16.k;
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
        lynx_integrity_t sauth = lynx_integrity_t{};
        sauth.scheme = LYNX_STRIPE_SHA256; sauth.stripe_id = 309u; sauth.generation = 2u;
        sauth.expected_digest = sd;

        const std::vector<std::vector<uint8_t>> clean = shards;
        shards[3u][1024u + 17u] ^= 0x5Au;
        shards[11u][2048u + 99u] ^= 0xC3u;
        const std::vector<std::vector<uint8_t>> corrupted = shards;

        lynx_ec_request_t ec = lynx_ec_request_t{};
        ec.mode = LYNX_EC_BOUNDED_DISTANCE;
        ec.error_budget = LYNX_EC_MAX_RADIUS;
        lynx_ec_result_t rep = lynx_ec_result_t{};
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
    const lynx_config_t cfg = lynx_config_t{LYNX_PROFILE_LRC_MR_SUMRANK, LYNX_LAYOUT_LINEAR, 0u, 16u, 4u, 2u, 4096u};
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
    lynx_integrity_t ver_auth = lynx_integrity_t{};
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
    lynx_ec_result_t sent_rep = lynx_ec_result_t{};
    sent_rep.errors = 77u; sent_rep.erasures = 33u; sent_rep.rank = 99u; sent_rep.authenticated = 1u;
    const lynx_ec_result_t sent_rep_snap = sent_rep;
    lynx_ec_request_t ec_bad = lynx_ec_request_t{};
    ec_bad.mode = LYNX_EC_BOUNDED_DISTANCE;
    ec_bad.error_budget = LYNX_EC_MAX_RADIUS;
    lynx_integrity_t bad_ver_auth = ver_auth;
    bad_ver_auth.expected_digest.bytes[0] ^= 0xFFu;
    REQ_RC(lynx::correct(pb.plan, ec_bad, lynx::outputs(ec_arw), sent_rep, make_exec(ws, &bad_ver_auth)),
           LYNX_INTEGRITY_FAILURE, "EC bad digest preserves nonzero out_report sentinel");
    REQ(std::memcmp(&sent_rep, &sent_rep_snap, sizeof(sent_rep)) == 0, "nonzero out_report untouched");

    /* Overlap out_report inside shard 0 buffer -> LYNX_OVERLAP + 0 mutation! */
    std::vector<uint8_t> sh0_orig = shards[0];
    lynx_ec_result_t ov_rep_init = lynx_ec_result_t{};
    ov_rep_init.errors = 42u;
    auto* alias_rep = static_cast<lynx_ec_result_t*>(
        std::memcpy(shards[0].data(), &ov_rep_init, sizeof(ov_rep_init)));
    const std::vector<uint8_t> sh0_pre_ov = shards[0];
    const lynx_out_t ec_out_ov = lynx::outputs(ec_arw);
    const lynx_exec_t ec_ex_ov = lynx::exec(ws.borrow());
    REQ_RC(lynx_correct_views(pb.plan.get(), &ec_bad, &ec_out_ov, alias_rep, &ec_ex_ov),
           LYNX_OVERLAP, "EC out_report overlapping payload -> LYNX_OVERLAP");
    REQ(shards[0] == sh0_pre_ov, "EC overlap zero mutation");
    std::memcpy(shards[0].data(), sh0_orig.data(), sb);

    /* Authenticated lynx_encode: valid STRIPE_SHA256 succeeds; bad digest fails with ZERO parity mutation! */
    lynx_integrity_t enc_auth = lynx_integrity_t{};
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
    const lynx_config_t cfg_b = lynx_config_t{LYNX_PROFILE_LRC_MR_SUMRANK, LYNX_LAYOUT_LINEAR, 0u, 12u, 2u, 2u, 4096u};
    PlanBundle pb_b;
    if (!create_plan_from_cfg(cfg_b, pb_b)) return false;
    const std::array<uint32_t, 1> e0{0u};
    lynx_repair_request_t rreq = lynx_repair_request_t{};
    rreq.objective = LYNX_MIN_BYTES; rreq.trust = LYNX_TRUST_INPUTS;
    rreq.unavailable = make_mask(e0); rreq.wanted = rreq.unavailable;
    SchedBundle sb_a;
    if (!build_repair_schedule(pb.plan, rreq, nullptr, sb_a)) return false;

    lynx_need_t need_mismatch{};
    REQ_RC(lynx::requirements(pb_b.plan, LYNX_OP_REPAIR, &sb_a.sched, nullptr, 1u, 16u, need_mismatch),
           LYNX_WIRE_MISMATCH, "plan/schedule wire mismatch");

    /* Destroyed handles -> LYNX_NOT_INITIALIZED! */
    lynx_plan_t* raw_p = pb_b.plan.get();
    pb_b.plan.reset();
    lynx_info_t dead_info = lynx_info_t{};
    REQ_RC(lynx_plan_info(raw_p, &dead_info), LYNX_NOT_INITIALIZED, "destroyed plan -> NOT_INITIALIZED");

    return true;
}

/* ========================================================================== */
/* Suite 6: R2 Regressions (P0-1, P1-2..6, P2-1..3)                           */
/* ========================================================================== */

bool test_suite_6_r2_regressions() noexcept {
    /* 6a. [AW-R1-P0-1] Clay 100 LYNX_WITNESS MUST return LYNX_UNSUPPORTED (no silent bypass!). */
    {
        const lynx_config_t c100 = lynx_config_t{LYNX_PROFILE_CLAY_SHARED16, LYNX_LAYOUT_LINEAR, 0u, 10u, 4u, 0u, 32768u};
        PlanBundle pb;
        if (!create_plan_from_cfg(c100, pb)) return false;

        const std::array<uint32_t, 1> e0{0u};
        lynx_repair_request_t rreq = lynx_repair_request_t{};
        rreq.method      = LYNX_SINGLE;
        rreq.objective   = LYNX_MIN_BYTES;
        rreq.trust       = LYNX_TRUST_INPUTS;
        rreq.unavailable = make_mask(e0);
        rreq.wanted      = rreq.unavailable;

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
        lynx_io_policy_t rlim = lynx_io_policy_t{};
        rlim.policy       = LYNX_IO_DEVICE;
        rlim.sector_bytes = 4096u;
        auto transfer_regions = device_regions(pb.info.n, sb, 6144u);
        rlim.regions = transfer_regions.data();
        rlim.region_count = transfer_regions.size();

        rreq.method      = LYNX_SINGLE;
        rreq.unavailable = make_mask(e8);
        rreq.wanted      = rreq.unavailable;
        SchedBundle s_single;
        if (!build_repair_schedule(pb.plan, rreq, &rlim, s_single)) return false;
        REQ(s_single.info.method == LYNX_SINGLE, "Clay single control method");
        REQ(s_single.info.logical_bytes == 131072u && s_single.info.physical_bytes == 229376u,
            "Clay SHARED16 LINEAR single control node 8 exact logical/physical bytes (131072/229376)");
        REQ(s_single.info.physical_bytes < static_cast<uint64_t>(s_single.info.helper_count) * sb,
            "Clay single control reads strictly less than whole helpers");

        rreq.method     = LYNX_FULL;
        SchedBundle s_full;
        if (!build_repair_schedule(pb.plan, rreq, nullptr, s_full)) return false;
        REQ(s_full.info.method == LYNX_FULL, "Clay single LYNX_FULL method");
        REQ(s_full.info.physical_bytes == static_cast<uint64_t>(s_full.info.helper_count) * sb,
            "Clay single LYNX_FULL reads whole helpers");

        SchedBundle s_rb;
        lynx_repair_sizes_t sizes{};
        REQ_RC(lynx_rebind_sizes(pb.plan.get(), s_full.sched.get(), &rlim, &sizes), LYNX_SUCCESS, "rebind sizes");
        REQ_RC(s_rb.scratch.allocate(sizes.scratch_bytes), LYNX_SUCCESS, "rebind scratch");
        REQ_RC(s_rb.storage.allocate(sizes.storage_bytes), LYNX_SUCCESS, "rebind storage");
        REQ_RC(s_rb.sched.rebind(pb.plan, s_full.sched, &rlim,
                                     s_rb.storage.borrow(), s_rb.scratch.borrow()), LYNX_SUCCESS, "rebind");
        REQ_RC(s_rb.sched.info(s_rb.info), LYNX_SUCCESS, "rebind info");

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
        REQ_RC(s_rb.sched.repair_into(pb.plan, lynx::inputs(sro, {}, &s_rb.info.binding_hash),
                         lynx::outputs(rec_rw), lynx::exec(ws.borrow())),
               LYNX_SUCCESS, "rebound Clay FULL repair");
        REQ(rec == shards[8u], "rebound Clay FULL bit-exact");

        /* [AW-R1-P1-4(a) + P2-1] Segmented lynx_locate with erased_cnt=4, descriptors=13 <= n=14! */
        const std::array<uint32_t, 4> era4{0u, 1u, 2u, 3u};
        lynx_ec_request_t ec4 = lynx_ec_request_t{};
        ec4.mode   = LYNX_EC_BOUNDED_DISTANCE;
        ec4.error_budget = LYNX_EC_MAX_RADIUS;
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
        lynx_ec_result_t loc_rep = lynx_ec_result_t{};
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
        const lynx_config_t c301_16 = lynx_config_t{LYNX_PROFILE_LRC_MR_SUMRANK, LYNX_LAYOUT_LINEAR, 0u, 16u, 4u, 2u, 16384u};
        PlanBundle pb;
        if (!create_plan_from_cfg(c301_16, pb)) return false;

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
        lynx_repair_request_t rreq = lynx_repair_request_t{};
        rreq.method      = LYNX_REPAIR_AUTO;
        rreq.objective   = LYNX_MIN_BYTES;
        rreq.trust       = LYNX_TRUST_INPUTS;
        rreq.unavailable = make_mask(unav7);
        rreq.wanted      = make_mask(want0);

        /* Also split sources via max_transfer=4096 so exact_count (8) < source_count (32) for [AW-R1-P1-4(b)]! */
        lynx_io_policy_t lim = lynx_io_policy_t{};
        lim.policy       = LYNX_IO_DEVICE;
        lim.sector_bytes = 4096u;
        auto transfer_regions = device_regions(pb.info.n, sb, 4096u);
        lim.regions = transfer_regions.data();
        lim.region_count = transfer_regions.size();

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
        lynx_diag_t diag = lynx_diag_t{};
        diag.status = LYNX_INTERNAL_ERROR;
        REQ_RC(sbund.sched.repair_into(pb.plan, lynx::inputs(ex_buf, ex_pcs),
                         lynx::outputs(rec_rw), make_exec(tight_ws, nullptr, &diag)),
               LYNX_SUCCESS, "6b segmented EXACT_SLOTS repair");
        REQ(rec == shards[0u] && diag.status == LYNX_SUCCESS, "6b bit-exact + diag overwritten to SUCCESS");

        /* [P2-2] Post-overlap failure MUST overwrite stale diag.status == LYNX_SUCCESS! */
        std::vector<lynx_piece_t> bad_pcs = ex_pcs;
        bad_pcs.pop_back();
        REQ_RC(sbund.sched.repair_into(pb.plan, lynx::inputs(ex_buf, bad_pcs),
                         lynx::outputs(rec_rw), make_exec(tight_ws, nullptr, &diag)),
               LYNX_BAD_SLICE, "6b post-overlap BAD_SLICE");
        REQ(diag.status == LYNX_BAD_SLICE, "diag.status overwritten on post-overlap error");

        /* Unavailable has 7 nodes with group 0 broken ({0, 1, 8..12}) -> MUST reject with UNCORRECTABLE! */
        const std::array<uint32_t, 7> unav_broken{0u, 1u, 8u, 9u, 10u, 11u, 12u};
        rreq.unavailable = make_mask(unav_broken);
        lynx::Schedule broken;
        REQ_RC(broken.create(pb.plan, rreq),

               LYNX_UNCORRECTABLE, "LRC unavail=7 broken group 0 -> UNCORRECTABLE");
    }

    /* 6c. [AW-R1-P1-3] Wide 64+16 Cyclic non-sector-aligned max_transfer=6144 with sector_bytes=4096
     *     at S=256 KiB (64 chunks/helper >= 4,096 sources, exceeding naive S/6144 bound!). */
    {
        const lynx_config_t c211 = lynx_config_t{LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR, 0u, 64u, 16u, 0u, 262144u};
        PlanBundle pb;
        if (!create_plan_from_cfg(c211, pb)) return false;

        const std::array<uint32_t, 1> e0{3u};
        lynx_repair_request_t rreq = lynx_repair_request_t{};
        rreq.method      = LYNX_FULL;
        rreq.objective   = LYNX_MIN_BYTES;
        rreq.trust       = LYNX_TRUST_INPUTS;
        rreq.unavailable = make_mask(e0);
        rreq.wanted      = rreq.unavailable;

        lynx_io_policy_t lim = lynx_io_policy_t{};
        lim.policy       = LYNX_IO_DEVICE;
        lim.sector_bytes = 4096u;
        auto transfer_regions = device_regions(pb.info.n, 262144u, 6144u);
        lim.regions = transfer_regions.data();
        lim.region_count = transfer_regions.size();

        SchedBundle sbund;
        if (!build_repair_schedule(pb.plan, rreq, &lim, sbund)) return false;
        REQ(sbund.info.helper_count >= 64u &&
            sbund.info.source_count == static_cast<std::size_t>(sbund.info.helper_count) * 64u,
            "64+16 mt=6144 rounds down to 4096 -> 64 chunks/helper");
        for (std::size_t s = 0u; s < sbund.info.source_count; ++s) {
            REQ(sbund.info.sources[s].len == 4096u, "each split chunk == 4096 B");
        }
    }

    /* 6d. Undersized 192-byte aligned workspace on prepared LRC 2-loss and 1-loss local-XOR repair
     *     MUST deterministically reject with LYNX_WORKSPACE_TOO_SMALL across both fast & general paths. */
    {
        const lynx_config_t c301 = lynx_config_t{LYNX_PROFILE_LRC_MR_SUMRANK, LYNX_LAYOUT_LINEAR, 0u, 16u, 4u, 2u, 16384u};
        PlanBundle pb;
        if (!create_plan_from_cfg(c301, pb)) return false;

        const std::size_t sb = 16384u;
        std::vector<std::vector<uint8_t>> shards(22u, std::vector<uint8_t>(sb, 0u));
        for (uint32_t i = 0u; i < 16u; ++i) fill_pattern(shards[i], 0x6D00u + i * 29u);
        std::vector<lynx_ro_t> dro(16u);
        std::vector<lynx_rw_t> prw(6u);
        for (uint32_t i = 0u; i < 16u; ++i) dro[i] = {shards[i].data(), sb};
        for (uint32_t i = 0u; i < 6u; ++i)  prw[i] = {shards[16u + i].data(), sb};

        lynx_need_t n_enc{};
        REQ_RC(lynx::requirements(pb.plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 22u, n_enc),
               LYNX_SUCCESS, "6d enc req");
        lynx::Workspace enc_ws;
        REQ_RC(enc_ws.allocate(n_enc.workspace_bytes), LYNX_SUCCESS, "6d enc ws");
        REQ_RC(lynx::encode(pb.plan, lynx::inputs(dro), lynx::outputs(prw), lynx::exec(enc_ws.borrow())),
               LYNX_SUCCESS, "6d encode");

        alignas(64) std::byte tiny_ws_buf[192]{};
        const std::span<std::byte> tiny_ws(tiny_ws_buf, sizeof(tiny_ws_buf));
        const std::span<const lynx_piece_t, 0> no_pcs{};

        /* Distinct-group 2-loss {0, 8} -> prepared LRC_PREP_LOCAL_XOR_2LOSS */
        {
            const std::array<uint32_t, 2> e2{0u, 8u};
            lynx_repair_request_t rreq = lynx_repair_request_t{};
            rreq.method      = LYNX_REPAIR_AUTO;
            rreq.objective   = LYNX_MIN_BYTES;
            rreq.trust       = LYNX_TRUST_INPUTS;
            rreq.unavailable = make_mask(e2);
            rreq.wanted      = rreq.unavailable;

            SchedBundle sbund;
            if (!build_repair_schedule(pb.plan, rreq, nullptr, sbund)) return false;

            const std::size_t scnt = sbund.info.source_count;
            std::vector<std::vector<uint8_t>> src_bufs(scnt);
            std::vector<lynx_ro_t>            src_ros(scnt);
            for (std::size_t s = 0u; s < scnt; ++s) {
                const auto& src = sbund.info.sources[s];
                const std::size_t slen = static_cast<std::size_t>(src.len);
                src_bufs[s].resize(slen);
                std::memcpy(src_bufs[s].data(), shards[src.node].data() + static_cast<std::size_t>(src.off), slen);
                src_ros[s] = lynx_ro_t{src_bufs[s].data(), slen};
            }
            std::vector<uint8_t> out0(sb, 0xEEu), out1(sb, 0xEEu);
            std::array<lynx_rw_t, 2> out_rws{{{out0.data(), sb}, {out1.data(), sb}}};
            const lynx_in_t in_view = lynx::inputs(src_ros, no_pcs, &sbund.info.binding_hash);

            REQ_RC(sbund.sched.repair_into(pb.plan, in_view,
                             lynx::outputs(out_rws), lynx::exec(tiny_ws, 1u)),
                   LYNX_WORKSPACE_TOO_SMALL, "6d 2-loss tiny 192B ws (no diag)");

            lynx_diag_t diag = lynx_diag_t{};
            diag.status = LYNX_SUCCESS;
            REQ_RC(sbund.sched.repair_into(pb.plan, in_view,
                             lynx::outputs(out_rws), lynx::exec(tiny_ws, 1u, nullptr, nullptr, nullptr, &diag)),
                   LYNX_WORKSPACE_TOO_SMALL, "6d 2-loss tiny 192B ws (with diag)");
            REQ(diag.status == LYNX_WORKSPACE_TOO_SMALL, "6d 2-loss diag.status");

            /* Proper workspace succeeds and recovers exact bytes. */
            lynx_need_t n_rep{};
            REQ_RC(lynx::requirements(pb.plan, LYNX_OP_REPAIR, &sbund.sched, nullptr, 1u, scnt + 2u, n_rep),
                   LYNX_SUCCESS, "6d 2-loss req");
            lynx::Workspace rep_ws;
            REQ_RC(rep_ws.allocate(n_rep.workspace_bytes), LYNX_SUCCESS, "6d 2-loss ws");
            REQ_RC(sbund.sched.repair_into(pb.plan, in_view,
                             lynx::outputs(out_rws), lynx::exec(rep_ws.borrow(), 1u)),
                   LYNX_SUCCESS, "6d 2-loss proper ws");
            REQ(out0 == shards[0u] && out1 == shards[8u], "6d 2-loss exact recovery");
        }

        /* Single-loss {0} -> prepared LRC_PREP_LOCAL_XOR_1LOSS */
        {
            const std::array<uint32_t, 1> e1{0u};
            lynx_repair_request_t rreq = lynx_repair_request_t{};
            rreq.method      = LYNX_REPAIR_AUTO;
            rreq.objective   = LYNX_MIN_BYTES;
            rreq.trust       = LYNX_TRUST_INPUTS;
            rreq.unavailable = make_mask(e1);
            rreq.wanted      = rreq.unavailable;

            SchedBundle sbund;
            if (!build_repair_schedule(pb.plan, rreq, nullptr, sbund)) return false;

            const std::size_t scnt = sbund.info.source_count;
            std::vector<std::vector<uint8_t>> src_bufs(scnt);
            std::vector<lynx_ro_t>            src_ros(scnt);
            for (std::size_t s = 0u; s < scnt; ++s) {
                const auto& src = sbund.info.sources[s];
                const std::size_t slen = static_cast<std::size_t>(src.len);
                src_bufs[s].resize(slen);
                std::memcpy(src_bufs[s].data(), shards[src.node].data() + static_cast<std::size_t>(src.off), slen);
                src_ros[s] = lynx_ro_t{src_bufs[s].data(), slen};
            }
            std::vector<uint8_t> out0(sb, 0xEEu);
            std::array<lynx_rw_t, 1> out_rws{{{out0.data(), sb}}};
            const lynx_in_t in_view = lynx::inputs(src_ros, no_pcs, &sbund.info.binding_hash);

            REQ_RC(sbund.sched.repair_into(pb.plan, in_view,
                             lynx::outputs(out_rws), lynx::exec(tiny_ws, 1u)),
                   LYNX_WORKSPACE_TOO_SMALL, "6d 1-loss tiny 192B ws (no diag)");

            lynx_diag_t diag = lynx_diag_t{};
            diag.status = LYNX_SUCCESS;
            REQ_RC(sbund.sched.repair_into(pb.plan, in_view,
                             lynx::outputs(out_rws), lynx::exec(tiny_ws, 1u, nullptr, nullptr, nullptr, &diag)),
                   LYNX_WORKSPACE_TOO_SMALL, "6d 1-loss tiny 192B ws (with diag)");
            REQ(diag.status == LYNX_WORKSPACE_TOO_SMALL, "6d 1-loss diag.status");
        }
    }

    return true;
}

bool test_v2_planning() {
    auto cfg = lynx::flat6(10, 4608);
    cfg.profile = LYNX_PROFILE_AUTO;
    lynx_config_t recommended{};
    REQ_RC(lynx_recommend_profile(&cfg, nullptr, &recommended), LYNX_SUCCESS, "AUTO recommendation");
    REQ(recommended.profile == LYNX_PROFILE_FLAT64_R6, "10+6 4608 uses Flat64");
    PlanBundle placement;
    if (!create_plan_from_cfg(cfg, placement)) return false;
    lynx::Plan owned;
    REQ_RC(owned.create(cfg), LYNX_SUCCESS, "AUTO owner");
    lynx_info_t info{};
    REQ_RC(lynx::plan_info(owned, info), LYNX_SUCCESS, "AUTO plan info");
    REQ(info.profile == recommended.profile && placement.info.profile == info.profile, "one AUTO choice");
    uint64_t end = 0;
    for (uint32_t plane = 0; plane < info.alpha; ++plane) {
        lynx_plane_extent_t x{};
        REQ_RC(lynx_plane_info(owned.get(), 9, plane, &x), LYNX_SUCCESS, "Flat64 extent");
        REQ(x.offset == end && x.length && x.component == (plane < 6 ? 0u : 1u), "Flat64 components");
        REQ(x.repair_group == (plane < 6 ? 3u : 1u), "Flat64 repair group");
        end += x.length;
    }
    REQ(end == cfg.shard_bytes, "Flat64 coverage");
    uint64_t rounded = 0;
    REQ_RC(lynx_round_shard_bytes(&recommended, 4097, &rounded), LYNX_SUCCESS, "round up");
    REQ(rounded == 4608, "512-byte rounding");
    REQ_RC(lynx_round_shard_bytes(&cfg, 4097, &rounded), LYNX_SUCCESS, "AUTO rounding");
    REQ(rounded == 4608, "smallest bindable AUTO size");
    REQ_RC(lynx_round_shard_bytes(&recommended, UINT64_MAX, &rounded), LYNX_OVERFLOW, "round overflow");

    for (const auto& small : {lynx::clay4(10, 1024), lynx::clay4(10, 3072), lynx::shared6(10, 2048),
                              lynx::flat6(10, 4608), lynx::wide16(1024), lynx::wide16(3072),
                              lynx::lrc(LYNX_PROFILE_LRC_MR_SUMRANK, 12, 2, 4, 3072),
                              lynx::lrc(LYNX_PROFILE_LRC_MR2_GF8, 20, 2, 3, 1024),
                              lynx::lrc(LYNX_PROFILE_LRC_MR3_GF8, 21, 3, 3, 1024)}) {
        lynx::Plan plan;
        REQ_RC(plan.create(small), LYNX_SUCCESS, "small plan");
        lynx_repair_request_t req{};
        req.unavailable.words[0] = req.wanted.words[0] = 1;
        lynx::Schedule exact;
        REQ_RC(exact.create(plan, req), LYNX_SUCCESS, "default exact");
        lynx_schedule_info_t base{};
        REQ_RC(exact.info(base), LYNX_SUCCESS, "exact info");
        REQ(base.logical_bytes == base.physical_bytes && !base.overread_bytes, "no implicit rounding");
        for (unsigned mode = 0; mode < 3; ++mode) {
            lynx_io_policy_t policy{};
            policy.policy = mode ? LYNX_IO_DEVICE : LYNX_IO_EXACT;
            policy.sector_bytes = mode == 1 ? 0u : 8192u;
            lynx::Schedule scheduled;
            REQ_RC(scheduled.create(plan, req, &policy), LYNX_SUCCESS, "device schedule");
            lynx_schedule_info_t bound{};
            REQ_RC(scheduled.info(bound), LYNX_SUCCESS, "device info");
            if (!mode) REQ(base.physical_bytes == bound.physical_bytes, "EXACT ignores sector");
            for (size_t i = 0; i < bound.source_count; ++i) {
                const auto& src = bound.sources[i];
                REQ(src.off + src.len <= small.shard_bytes, "device read within shard");
                REQ(src.node == bound.source_nodes[i], "ordered sources");
            }
        }
    }

    const auto wide = lynx::wide16(4096);
    REQ_RC(owned.create(wide), LYNX_SUCCESS, "Wide plan");
    lynx_repair_request_t req{};
    req.unavailable.words[0] = req.wanted.words[0] = 7;
    lynx::Schedule first, replay;
    REQ_RC(first.create(owned, req), LYNX_SUCCESS, "distinct groups");
    lynx_schedule_info_t a{}, b{};
    REQ_RC(first.info(a), LYNX_SUCCESS, "distinct info");
    REQ(a.method == LYNX_MULTI && 16 * a.logical_bytes == 387 * wide.shard_bytes, "24.1875 S");
    req.method = a.method;
    REQ_RC(replay.create(owned, req), LYNX_SUCCESS, "distinct replay");
    REQ_RC(replay.info(b), LYNX_SUCCESS, "replayed info");
    REQ(a.exact_count == b.exact_count && a.logical_bytes == b.logical_bytes &&
        !std::memcmp(a.exact, b.exact, a.exact_count * sizeof(*a.exact)), "same partial reads");
    req.slow.words[0] = 8;
    lynx::Schedule changed;
    REQ_RC(changed.create(owned, req), LYNX_SUCCESS, "slow mask");
    lynx_schedule_info_t c{};
    REQ_RC(changed.info(c), LYNX_SUCCESS, "changed request info");
    REQ(std::memcmp(&c.recipe_hash, &b.recipe_hash, sizeof(lynx_hash_t)), "recipe binds slow mask");
    return true;
}

bool test_v2_targeted_lrc() {
    constexpr size_t sb = 4096;
    constexpr uint32_t n = 20;
    lynx::Plan plan;
    REQ_RC(plan.create(lynx::lrc(LYNX_PROFILE_LRC_MR_SUMRANK, 11, 6, 3, sb)), LYNX_SUCCESS, "11+6+3");
    std::vector<std::vector<uint8_t>> shards(n, std::vector<uint8_t>(sb));
    std::array<const void*, 11> data{};
    std::array<void*, 9> parity{};
    for (uint32_t j = 0; j < 11; ++j) {
        fill_pattern(shards[j], 71u * j + 11u);
        data[j] = shards[j].data();
    }
    for (size_t i = 0; i < parity.size(); ++i) parity[i] = shards[11 + i].data();
    lynx::ParallelExecutor pool;
    REQ_RC(lynx::ParallelExecutor::create(4u, pool), LYNX_SUCCESS, "create pool");
    lynx_need_t need{};
    lynx::Workspace ws;
    REQ_RC(lynx::requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, pool.workers(), n, need),
           LYNX_SUCCESS, "MT encode sizes");
    REQ_RC(ws.allocate(need.workspace_bytes), LYNX_SUCCESS, "MT workspace");
    auto ex = pool.exec();
    REQ_RC(lynx_encode_shards(plan.get(), data.data(), parity.data(), ws.data(), ws.size(), &ex),
           LYNX_SUCCESS, "threaded direct encode");
    lynx_repair_request_t req{};
    req.unavailable = make_mask(std::array<uint32_t, 10>{0, 1, 2, 3, 4, 5, 6, 7, 9, 10});
    for (uint64_t wanted : {UINT64_C(1024), UINT64_C(1536), UINT64_C(2), req.unavailable.words[0]}) {
        req.wanted.words[0] = wanted;
        lynx::Schedule sched;
        if (wanted & 2u) {
            REQ_RC(sched.create(plan, req), LYNX_UNCORRECTABLE, "unresolved symbol rejected");
            continue;
        }
        REQ_RC(sched.create(plan, req), LYNX_SUCCESS, "isolated symbols");
        lynx_schedule_info_t info{};
        REQ_RC(sched.info(info), LYNX_SUCCESS, "subset info");
        REQ(info.output_count == (wanted == 1024 ? 1u : 2u), "target count");
        std::vector<lynx_ro_t> sources(info.source_count);
        for (size_t i = 0; i < info.source_count; ++i) {
            const auto& src = info.sources[i];
            REQ(!(req.unavailable.words[0] & (UINT64_C(1) << src.node)), "only readable helpers");
            sources[i] = {shards[src.node].data() + src.off, static_cast<size_t>(src.len)};
        }
        std::vector<std::vector<uint8_t>> result(info.output_count, std::vector<uint8_t>(sb, 0xab));
        std::vector<lynx_rw_t> outputs(info.output_count);
        for (size_t i = 0; i < outputs.size(); ++i) outputs[i] = {result[i].data(), sb};
        REQ_RC(lynx::requirements(plan, LYNX_OP_REPAIR, &sched, nullptr, pool.workers(),
                                  sources.size() + outputs.size(), need), LYNX_SUCCESS, "subset sizes");
        ws.reset();
        REQ_RC(ws.allocate(need.workspace_bytes), LYNX_SUCCESS, "subset workspace");
        REQ_RC(sched.repair_into(plan, lynx::inputs(sources, {}, &info.binding_hash),
                                 lynx::outputs(outputs), pool.exec(ws.borrow())), LYNX_SUCCESS, "MT subset");
        for (size_t i = 0; i < outputs.size(); ++i) {
            const auto nd = info.output_nodes[i];
            REQ(nd == 11u - outputs.size() + i && result[i] == shards[nd], "ordered target restored");
        }

        lynx_repair_sizes_t sizes{};
        REQ_RC(lynx_rebind_sizes(plan.get(), sched.get(), nullptr, &sizes), LYNX_SUCCESS, "subset rebind sizes");
        lynx::Workspace storage, scratch;
        REQ_RC(storage.allocate(sizes.storage_bytes), LYNX_SUCCESS, "subset storage");
        REQ_RC(scratch.allocate(sizes.scratch_bytes), LYNX_SUCCESS, "subset scratch");
        lynx::Schedule rebound;
        REQ_RC(rebound.rebind(plan, sched, nullptr, storage.borrow(), scratch.borrow()), LYNX_SUCCESS, "subset rebind");
        const lynx_hash_t hash = info.recipe_hash;
        scratch.reset();
        sched.reset();
        REQ_RC(rebound.info(info), LYNX_SUCCESS, "independent subset state");
        REQ(!std::memcmp(&hash, &info.recipe_hash, sizeof(hash)), "rebind preserves recipe");
        for (auto& restored : result) std::fill(restored.begin(), restored.end(), 0);
        REQ_RC(rebound.repair_into(plan, lynx::inputs(sources, {}, &info.binding_hash),
                                   lynx::outputs(outputs), pool.exec(ws.borrow())), LYNX_SUCCESS, "rebound subset");
        for (size_t i = 0; i < outputs.size(); ++i)
            REQ(result[i] == shards[info.output_nodes[i]], "coefficients survive original destruction");

        // Force the flat path to assemble an all-zero stripe with no source buffer.
        // Both null and non-null zero-length pointers must produce identical results.
        std::vector<lynx_piece_t> zero(info.source_count), dest(info.output_count);
        for (uint32_t i = 0; i < zero.size(); ++i)
            zero[i] = {i, LYNX_ZERO, 0, 0, info.sources[i].len};
        for (uint32_t i = 0; i < dest.size(); ++i) dest[i] = {i, 0, 0, i * sb, sb};
        std::vector<uint8_t> flat(dest.size() * sb);
        lynx_flat_io_t io{LYNX_SOURCE_SLOTS, 0, &info.binding_hash, nullptr, 0,
                          zero.data(), zero.size(), flat.data(), flat.size(), dest.data(), dest.size()};
        uint32_t calls = 0;
        const auto parallel = [](void* context, uint32_t workers, size_t count, LynxTaskFn task, void* arg) {
            ++*static_cast<uint32_t*>(context);
            for (uint32_t i = 0; i < workers; ++i)
                task(arg, i, count * i / workers, count * (i + 1u) / workers);
        };
        lynx::ParallelExecutor callback;
        REQ_RC(lynx::ParallelExecutor::create(3, callback, parallel, &calls), LYNX_SUCCESS, "caller executor");
        REQ_RC(lynx::requirements(plan, LYNX_OP_REPAIR, &rebound, nullptr, callback.workers(),
                                  zero.size() + dest.size() + 1, need), LYNX_SUCCESS, "flat sizes");
        ws.reset();
        REQ_RC(ws.allocate(need.workspace_bytes), LYNX_SUCCESS, "flat workspace");
        for (unsigned i = 0; i < 2; ++i) {
            io.src_data = i ? reinterpret_cast<void*>(uintptr_t{1}) : nullptr;
            std::fill(flat.begin(), flat.end(), 0xa5);
            calls = 0;
            REQ_RC(rebound.repair_into(plan, io, callback.exec(ws.borrow())), LYNX_SUCCESS, "flat zero source");
            REQ(calls > 0 && std::all_of(flat.begin(), flat.end(), [](uint8_t x) { return x == 0; }),
                "flat uses caller executor and ignores empty source");
        }
        io.dst_data = nullptr;
        io.dst_bytes = 0;
        const auto status = rebound.repair_into(plan, io, callback.exec(ws.borrow()));
        io.dst_data = reinterpret_cast<void*>(uintptr_t{1});
        REQ(status != LYNX_SUCCESS && status == rebound.repair_into(plan, io, callback.exec(ws.borrow())),
            "empty destination result independent of pointer");
    }
    return true;
}

bool test_single_repair_equivalence() {
    // A nonbinding read cap forces the general coalescer. The cap is not
    // part of either hash, so the entire resulting binding must be identical.
    for (const uint32_t k : {6u, 10u, 12u, 16u, 20u}) {
        for (const auto layout : {LYNX_LAYOUT_LINEAR, LYNX_LAYOUT_SHARED_ROTATE}) {
            for (const uint64_t sb : {3072u, 16384u, 1048576u}) {
                auto cfg = lynx_clay4(k, sb);
                cfg.layout = static_cast<LynxLayout>(layout);
                PlanBundle pb;
                if (!create_plan_from_cfg(cfg, pb)) return false;
                REQ(pb.info.plan_bytes == 4096u, "unchanged Clay plan arena");
                for (uint32_t h = 0u; h < pb.info.n; ++h) {
                    lynx_repair_request_t req{};
                    req.wanted.words[0] = req.unavailable.words[0] = UINT64_C(1) << h;
                    for (uint32_t sector : {0u, 512u, 4096u, 8192u}) {
                        lynx_io_policy_t io{};
                        io.policy = sector ? LYNX_IO_DEVICE : LYNX_IO_EXACT;
                        io.sector_bytes = sector;
                        SchedBundle fast, general;
                        if (!build_repair_schedule(pb.plan, req, &io, fast)) return false;
                        io.max_read_bytes = UINT64_MAX;
                        if (!build_repair_schedule(pb.plan, req, &io, general)) return false;
                        const auto& a = fast.info;
                        const auto& b = general.info;
                        REQ(a.exact_count == b.exact_count && a.source_count == b.source_count &&
                            a.map_count == b.map_count && a.logical_bytes == b.logical_bytes &&
                            a.physical_bytes == b.physical_bytes && a.overread_bytes == b.overread_bytes &&
                            a.max_helper_bytes == b.max_helper_bytes && a.max_helper_extents == b.max_helper_extents,
                            "Clay single byte counts");
                        REQ(!std::memcmp(a.exact, b.exact, a.exact_count * sizeof(*a.exact)) &&
                            !std::memcmp(a.sources, b.sources, a.source_count * sizeof(*a.sources)) &&
                            !std::memcmp(a.map, b.map, a.map_count * sizeof(*a.map)), "identical reads and maps");
                        REQ(!std::memcmp(&a.recipe_hash, &b.recipe_hash, sizeof(a.recipe_hash)) &&
                            !std::memcmp(&a.binding_hash, &b.binding_hash, sizeof(a.binding_hash)), "identical hashes");
                        for (size_t i = 0u; i < a.source_count; ++i) {
                            REQ(a.sources[i].off + a.sources[i].len <= sb, "sector clamp stays within shard");
                        }
                    }
                }
            }
        }
    }
    return true;
}

bool test_one_sided_pieces() {
    constexpr size_t sb = 65536;
    lynx::Plan owner;
    REQ_RC(owner.create(lynx_clay4(16, sb)), LYNX_SUCCESS, "Clay101 plan");
    auto* plan = owner.get();
    std::vector<uint8_t> stripe(20 * sb);
    fill_pattern(stripe, 123);
    std::array<lynx_ro_t, 16> data{};
    std::array<lynx_rw_t, 4> parity{};
    std::vector<lynx_piece_t> in_pieces, out_pieces;
    for (uint32_t i = 0; i < data.size(); ++i) {
        data[i] = {stripe.data() + i * sb, sb};
        const size_t step = i < 2 ? sb / 2 : sb;
        for (size_t off = 0; off < sb; off += step)
            in_pieces.push_back({i, i, off, off, step});
    }
    for (uint32_t i = 0; i < parity.size(); ++i) {
        parity[i] = {stripe.data() + (16 + i) * sb, sb};
        for (size_t off : {size_t{0}, sb / 2})
            out_pieces.push_back({i, i, off, off, sb / 2});
    }
    REQ(in_pieces.size() == 18 && out_pieces.size() == 8, "asymmetric descriptor counts");
    const auto encode = [&](lynx_in_t in, lynx_out_t out) {
        lynx_need_t need{};
        const size_t count = in.piece_count + out.piece_count;
        REQ_RC(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1, count, &need),
               LYNX_SUCCESS, "one-sided encode size");
        REQ(need.staging_bytes == (count ? 21 * sb : 0), "encode staging");
        lynx::Workspace ws;
        REQ_RC(ws.allocate(need.workspace_bytes), LYNX_SUCCESS, "exact encode workspace");
        auto x = make_exec(ws);
        std::fill(stripe.begin() + 16 * sb, stripe.end(), 0xa5);
        REQ_RC(lynx_encode(plan, &in, &out, &x), LYNX_SUCCESS, "one-sided encode");
        return true;
    };
    // Use a real zero shard for the reference, then poison its backing
    // bytes to ensure LYNX_ZERO is honored in the two-sided case.
    std::fill(stripe.begin() + 15 * sb, stripe.begin() + 16 * sb, 0);
    const auto in = lynx::inputs(data);
    const auto out = lynx::outputs(parity);
    if (!encode(in, out)) return false;
    const auto reference = stripe;
    if (!encode(in, lynx::outputs(parity, out_pieces))) return false;
    REQ(stripe == reference, "direct inputs and eight output pieces");
    if (!encode(lynx::inputs(data, in_pieces), out)) return false;
    REQ(stripe == reference, "eighteen input pieces and direct outputs");
    in_pieces.back().buffer = LYNX_ZERO;
    stripe[15 * sb] = 1;
    if (!encode(lynx::inputs(data, in_pieces), lynx::outputs(parity, out_pieces))) return false;
    stripe[15 * sb] = 0;
    REQ(stripe == reference, "split inputs with LYNX_ZERO and split outputs");

    lynx_repair_request_t req{};
    req.wanted.words[0] = req.unavailable.words[0] = 3;
    req.method = LYNX_FULL;
    SchedBundle s;
    if (!build_repair_schedule(owner, req, nullptr, s)) return false;
    std::vector<lynx_ro_t> sources(s.info.source_count);
    in_pieces.clear();
    for (uint32_t i = 0; i < sources.size(); ++i) {
        const auto& r = s.info.sources[i];
        sources[i] = {stripe.data() + r.node * sb + r.off, static_cast<size_t>(r.len)};
        const size_t step = i < 2 ? sources[i].bytes / 2 : sources[i].bytes;
        for (size_t off = 0; off < sources[i].bytes; off += step)
            in_pieces.push_back({i, i, off, off, step});
    }
    REQ(in_pieces.size() == sources.size() + 2, "two split repair sources");
    const auto src = lynx::inputs(sources, in_pieces, &s.info.binding_hash);
    std::array<lynx_rw_t, 2> targets{{{stripe.data(), sb}, {stripe.data() + sb, sb}}};
    const auto dst = lynx::outputs(targets);
    std::fill_n(stripe.begin(), 2 * sb, 0);
    lynx_need_t need{};
    REQ_RC(lynx_requirements(plan, LYNX_OP_REPAIR, s.sched.get(), nullptr, 1, src.piece_count, &need),
           LYNX_SUCCESS, "one-sided repair size");
    REQ(need.staging_bytes >= 4 * sb, "allow two stitched sources and two targets");
    lynx::Workspace ws;
    REQ_RC(ws.allocate(need.workspace_bytes), LYNX_SUCCESS, "exact repair workspace");
    auto x = make_exec(ws);
    REQ_RC(lynx_repair_from_slices(plan, s.sched.get(), &src, &dst, &x), LYNX_SUCCESS, "one-sided repair");
    REQ(stripe == reference, "split repair sources and direct targets");
    return true;
}

bool test_executor_worker_counts() {
    lynx::ParallelExecutor pool;
    REQ_RC(lynx::ParallelExecutor::create(0, pool), LYNX_INVALID_ARGUMENT, "reject zero workers");
    REQ_RC(lynx::ParallelExecutor::create(257, pool), LYNX_INVALID_ARGUMENT, "reject too many workers");
    REQ_RC(lynx::ParallelExecutor::create(2, pool), LYNX_SUCCESS, "two physical workers");
    REQ_RC(lynx::ParallelExecutor::create(2, pool), LYNX_BAD_STATE, "reject active executor reuse");
    constexpr size_t sb = 1u << 20;
    lynx::Plan plan;
    REQ_RC(plan.create(lynx_flat6(10, sb)), LYNX_SUCCESS, "Flat64_R6 plan");
    std::vector<uint8_t> stripe(16 * sb);
    fill_pattern(stripe, 68);
    std::array<const void*, 10> data{};
    std::array<void*, 6> parity{};
    for (size_t i = 0; i < data.size(); ++i) data[i] = stripe.data() + i * sb;
    for (size_t i = 0; i < parity.size(); ++i) parity[i] = stripe.data() + (10 + i) * sb;
    const auto encode = [&](lynx_exec_t x) {
        lynx_need_t need{};
        REQ_RC(lynx_requirements(plan.get(), LYNX_OP_ENCODE, nullptr, nullptr, x.workers, 0, &need),
               LYNX_SUCCESS, "size by logical worker count");
        lynx::Workspace ws;
        REQ_RC(ws.allocate(need.workspace_bytes), LYNX_SUCCESS, "Flat64_R6 workspace");
        REQ_RC(lynx_encode_shards(plan.get(), data.data(), parity.data(), ws.data(), ws.size(), &x),
               LYNX_SUCCESS, "Flat64_R6 encode");
        return true;
    };
    if (!encode(lynx::exec({}))) return false;
    const std::vector<uint8_t> reference(stripe.begin() + 10 * sb, stripe.end());
    lynx::ParallelExecutor serial;
    REQ_RC(lynx::ParallelExecutor::create(1, serial), LYNX_SUCCESS, "inline executor");
    for (auto* executor : {&pool, &serial}) {
        auto x = executor->exec();
        for (uint32_t workers : {4u, 3u, 1u, 2u}) {
            x.workers = workers;
            std::fill(stripe.begin() + 10 * sb, stripe.end(), 0xa5);
            if (!encode(x)) return false;
            REQ(std::equal(reference.begin(), reference.end(), stripe.begin() + 10 * sb),
                "all parity bytes match single-threaded encode");
        }
    }
    return true;
}

bool test_direct_workspace_and_ec() {
    constexpr size_t sb = 65536u;
    lynx::ParallelExecutor pool;
    REQ_RC(lynx::ParallelExecutor::create(4u, pool), LYNX_SUCCESS, "create pool");
    for (const auto& cfg : {lynx_clay4(10, sb), lynx_wide16(sb), lynx_shared6(10, sb), lynx_flat6(10, sb),
                            lynx_lrc(300, 12, 2, 2, sb), lynx_lrc(300, 12, 2, 4, sb),
                            lynx_lrc(311, 20, 2, 3, sb), lynx_lrc(312, 21, 3, 3, sb),
                            lynx_lrc(300, 72, 6, 4, sb), lynx_lrc(300, 72, 6, 2, sb)}) {
        PlanBundle pb;
        if (!create_plan_from_cfg(cfg, pb)) return false;
        const auto* plan = pb.plan.get();
        const uint32_t n = pb.info.n;
        std::vector<uint8_t> bytes(n * sb);
        fill_pattern(bytes, cfg.profile);
        std::vector<void*> rw(n);
        std::vector<const void*> ro(n);
        std::vector<lynx_ro_t> views(n);
        for (size_t i = 0; i < n; ++i) {
            ro[i] = rw[i] = bytes.data() + i * sb;
            views[i] = {ro[i], sb};
        }
        for (uint32_t workers : {1u, pool.workers()}) {
            auto x = workers == 1u ? lynx::exec({}) : pool.exec();
            lynx_need_t need{};
            for (LynxOperation op : {LYNX_OP_ENCODE, LYNX_OP_VERIFY}) {
                REQ_RC(lynx_requirements(plan, op, nullptr, nullptr, workers, 0u, &need),
                       LYNX_SUCCESS, "direct requirements");
                REQ(!need.staging_bytes, "direct encode and verify need no staging");
                lynx::Workspace ws;
                REQ_RC(ws.allocate(need.workspace_bytes), LYNX_SUCCESS, "exact allocation");
                if (op == LYNX_OP_ENCODE) {
                    REQ_RC(lynx_encode_shards(plan, ro.data(), rw.data() + cfg.k, ws.data(), ws.size(), &x),
                           LYNX_SUCCESS, "direct encode with tight workspace");
                } else {
                    REQ_RC(lynx_verify_shards(plan, ro.data(), ws.data(), ws.size(), &x),
                           LYNX_SUCCESS, "direct verify with tight workspace");
                }
            }
            const auto clean = bytes;
            lynx_integrity_t auth{};
            auth.scheme = LYNX_STRIPE_SHA256;
            auto in = lynx::inputs(views);
            in.count = cfg.k;
            REQ_RC(lynx_digest(plan, &in, 0u, 0u, nullptr, &auth.expected_digest, &x), LYNX_SUCCESS, "digest");
            in.count = n;
            x.auth = &auth;
            lynx_ec_request_t ec{};
            lynx_ec_result_t report{};
            for (uint32_t losses : {0u, 1u}) {
                ec.erased.words[0] = losses;
                if (losses) bytes[0] ^= 0x55u;
                const auto received = bytes;
                REQ_RC(lynx_requirements(plan, LYNX_OP_CORRECT, nullptr, &ec, workers, 0u, &need),
                       LYNX_SUCCESS, "erasure workspace");
                REQ(need.staging_bytes <= losses * sb, "only erased destinations require API staging");
                lynx::Workspace ws;
                REQ_RC(ws.allocate(need.workspace_bytes), LYNX_SUCCESS, "exact EC allocation");
                lynx_need_t loc{};
                REQ_RC(lynx_requirements(plan, LYNX_OP_LOCATE, nullptr, &ec, workers, 0u, &loc),
                       LYNX_SUCCESS, "locate workspace");
                REQ(loc.workspace_bytes <= ws.size(), "locate fits correction workspace");
                x.workspace = {ws.data(), loc.workspace_bytes};
                if (losses) views[0] = {nullptr, 0u};
                REQ_RC(lynx_locate(plan, &ec, &in, &report, &x), LYNX_SUCCESS, "read-only locate");
                REQ(bytes == received && report.erasures == losses && report.authenticated, "locate leaves data alone");
                views[0] = {ro[0], sb};
                if (!losses && (pb.info.caps & LYNX_CAP_BDD)) {
                    // The clean path must succeed before reserving a private
                    // BDD stripe, even when a silent-error search is allowed.
                    ec.error_budget = 1u;
                    REQ_RC(lynx_locate(plan, &ec, &in, &report, &x), LYNX_SUCCESS, "clean locate with budget");
                    REQ_RC(lynx_correct_errors(plan, &ec, rw.data(), ws.data(), ws.size(), &report, &x),
                           LYNX_SUCCESS, "clean correction with erasure-only workspace");
                    REQ(bytes == clean && !report.errors && !report.rank, "clean correction is read-only");
                    ec.error_budget = 0u;
                }
                auth.expected_digest.bytes[0] ^= 0x80u;
                report.rank = UINT32_MAX;
                const auto sentinel = report;
                REQ_RC(lynx_locate(plan, &ec, &in, &report, &x), LYNX_INTEGRITY_FAILURE, "bad locate digest");
                REQ_RC(lynx_correct_errors(plan, &ec, rw.data(), ws.data(), ws.size(), &report, &x),
                       LYNX_INTEGRITY_FAILURE, "bad correction digest");
                REQ_RC(lynx_recover_erasures(plan, ec.erased, rw.data(), ws.data(), ws.size(), &x),
                       LYNX_INTEGRITY_FAILURE, "bad erasure digest");
                REQ(bytes == received && !std::memcmp(&sentinel, &report, sizeof(report)), "atomic digest rejection");
                auth.expected_digest.bytes[0] ^= 0x80u;
                REQ_RC(lynx_recover_erasures(plan, ec.erased, rw.data(), ws.data(), ws.size(), &x),
                       LYNX_SUCCESS, "authenticated direct recovery");
                REQ(bytes == clean, "recovered exact stripe");
            }
            if (!(pb.info.caps & LYNX_CAP_BDD) || cfg.k > 64u) continue;
            if (cfg.profile == LYNX_PROFILE_TRANSPOSE_FLAT_T16) ec.erased = {};
            else bytes[0] ^= 1u;
            bytes[2u * sb + 7u] ^= 3u;
            const auto damaged = bytes;
            ec.error_budget = 1u;
            REQ_RC(lynx_requirements(plan, LYNX_OP_CORRECT, nullptr, &ec, workers, 0u, &need),
                   LYNX_SUCCESS, "BDD workspace");
            lynx::Workspace ws;
            REQ_RC(ws.allocate(need.workspace_bytes), LYNX_SUCCESS, "tight BDD allocation");
            x.workspace = {ws.data(), ws.size()};
            ec.error_budget = 0u;
            REQ(lynx_correct_errors(plan, &ec, rw.data(), ws.data(), ws.size(), &report, &x) != LYNX_SUCCESS &&
                bytes == damaged, "reject unexpected corruption without mutating erased slot");
            ec.error_budget = 1u;
            REQ_RC(lynx_locate(plan, &ec, &in, &report, &x), LYNX_SUCCESS, "locate fallback");
            REQ(report.errors == 1u && mask_has(report.error_nodes, 2u) && bytes == damaged,
                "locate fallback is private");
            REQ_RC(lynx_correct_errors(plan, &ec, rw.data(), ws.data(), ws.size(), &report, &x),
                   LYNX_SUCCESS, "correction fallback");
            REQ(bytes == clean, "erasure plus error restored");
        }
    }
    return true;
}

bool test_repair_recipes() {
    const std::array<uint32_t, 1> one{0};
    const std::array<uint32_t, 2> pair{0, 1};
    const std::array<uint32_t, 3> repeated{0, 1, 16};
    const std::array<uint32_t, 3> distinct{0, 1, 2};
    if (!run_profile_roundtrip(lynx_clay4(16, 65536), pair, LYNX_PAIR, false, true, true,
                               "Pair16 slow", 0xc00u)) return false;
    if (!run_profile_roundtrip(lynx_shared6(18, 65536), std::array<uint32_t, 1>{4},
                               LYNX_SINGLE, false, true, true, "R6 slow", 0xc00000u)) return false;
    // Both partners can omit one marked node, but 14 is already resident.
    PlanBundle pb;
    if (!create_plan_from_cfg(lynx_shared6(18, 65536), pb)) return false;
    lynx_repair_request_t req{};
    req.unavailable.words[0] = req.wanted.words[0] = 1u << 4u;
    req.slow.words[0] = (1u << 14u) | (1u << 22u);
    lynx_range_t resident{14u, LYNX_STORED, 0u, 65536u};
    lynx_io_policy_t policy{};
    policy.policy = LYNX_IO_DEVICE;
    policy.sector_bytes = 4096u;
    policy.resident = &resident;
    policy.resident_count = 1u;
    SchedBundle schedule;
    if (!build_repair_schedule(pb.plan, req, &policy, schedule)) return false;
    REQ(!mask_has(schedule.info.helpers, 22u) && schedule.info.cached_bytes > 0u,
        "prioritize a slow disk read over a resident helper");
    const auto wide = lynx_wide16(65536);
    if (!run_profile_roundtrip(wide, one, LYNX_SINGLE, false, true, true, "slow foreign", 2u) ||
        !run_profile_roundtrip(wide, distinct, LYNX_MULTI, false, true, false, "slow multi", 8u) ||
        !run_profile_roundtrip(wide, one, LYNX_SINGLE, false, true, false, "15 slow", 0xfffeu) ||
        !run_profile_roundtrip(wide, repeated, LYNX_REPAIR_AUTO, false, true, true,
                               "capped repeated group", 0x30u, 64u) ||
        !run_profile_roundtrip(wide, pair, LYNX_FULL, true, true, true, "capped FULL", 0u, 64u))
        return false;
    const std::array<uint32_t, 12> mixed{0, 17, 34, 51, 68, 5, 22, 39, 56, 73, 10, 27};
    for (std::size_t count = 9; count <= 12; ++count) {
        if (!run_profile_roundtrip(lynx_wide16(262144), std::span(mixed).first(count),
                                   LYNX_MULTI, false, true, false, "T16 mixed distinct")) return false;
    }
    return true;
}

bool test_error_supports() {
    for (uint32_t profile : {300u, 311u, 312u, 106u}) {
        for (uint32_t r : {3u, 4u, 6u}) {
            if ((profile == 106u) != (r == 6u)) continue;
            if ((profile == 311u || profile == 312u) && r != 3u) continue;
            constexpr std::size_t sb = 4096;
            const auto cfg = r == 6u ? lynx_flat6(24, sb)
                           : profile == 311u ? lynx_lrc(311u, 20, 2, 3, sb)
                           : profile == 312u ? lynx_lrc(312u, 21, 3, 3, sb)
                           : lynx_lrc(300u, 32, 4, r, sb);
            PlanBundle pb;
            if (!create_plan_from_cfg(cfg, pb)) return false;
            const auto n = pb.info.n;
            std::vector<uint8_t> stripe(n * sb);
            fill_pattern(stripe, profile + r);
            std::vector<lynx_ro_t> data(cfg.k);
            std::vector<lynx_rw_t> all(n);
            for (uint32_t i = 0; i < n; ++i) {
                all[i] = {stripe.data() + i * sb, sb};
                if (i < cfg.k) data[i] = {all[i].data, sb};
            }
            lynx_need_t need{};
            lynx::Workspace ws;
            REQ_RC(lynx::requirements(pb.plan, LYNX_OP_ENCODE, nullptr, nullptr, 1, 0, need),
                   LYNX_SUCCESS, "support encode size");
            REQ(ensure_ws(ws, need.workspace_bytes), "encode scratch");
            REQ_RC(lynx::encode(pb.plan, lynx::inputs(data), lynx::outputs(std::span(all).subspan(cfg.k)),
                                make_exec(ws)), LYNX_SUCCESS, "support encode");
            const auto clean = stripe;
            for (uint32_t erased = 0; erased <= (r == 4u ? 1u : 0u); ++erased) {
                lynx_ec_request_t req{};
                req.erased.words[0] = erased;
                req.error_budget = r == 6u ? 3u : 2u;
                REQ_RC(lynx::requirements(pb.plan, LYNX_OP_CORRECT, nullptr, &req, 1, 0, need),
                       LYNX_SUCCESS, "support correction size");
                REQ(ensure_ws(ws, need.workspace_bytes), "correction scratch");
                for (unsigned kind = 0; kind < (r == 6u ? 4u : 7u); ++kind) {
                    if (erased) std::memset(stripe.data(), 0, sb);
                    auto* a = stripe.data() + (cfg.k - 1u) * sb;
                    // Identical errors within a data group, across
                    // groups, and on a data node and its local parity.
                    const uint32_t other = kind == 4u ? cfg.k - 2u : kind == 5u ? 1u :
                                           kind == 6u ? cfg.k + cfg.l - 1u : n - 1u;
                    auto* b = stripe.data() + other * sb;
                    if (kind == 0) {
                        a[sb - 1] ^= 1; b[sb - 3] ^= 2;
                    } else {
                        for (std::size_t j = 0; j < sb; ++j) {
                            if (kind != 2 || j < sb / 2) a[j] ^= 0x61;
                            if (kind != 2 || j >= sb / 2)
                                b[j] ^= static_cast<uint8_t>(kind == 3 ? 1 + j % 251 : 0x61);
                        }
                    }
                    if (r == 6u) stripe[sb + 63] ^= 0xfau;
                    lynx_ec_result_t result{};
                    REQ_RC(lynx::correct(pb.plan, req, lynx::outputs(all), result, make_exec(ws)),
                           LYNX_SUCCESS, "sparse, identical, disjoint or independent values");
                    REQ(result.errors == req.error_budget && result.erasures == erased &&
                        mask_has(result.error_nodes, cfg.k - 1u) && mask_has(result.error_nodes, other) &&
                        stripe == clean, "exact error nodes and bytes");
                }
                if (r == 6u) {
                    for (unsigned i = 0; i < 4; ++i) stripe[i * sb + 7u * i] ^= 1u;
                    const auto damaged = stripe;
                    lynx_ec_result_t result{};
                    REQ_RC(lynx::correct(pb.plan, req, lynx::outputs(all), result, make_exec(ws)),
                           LYNX_UNCORRECTABLE, "R6 four disjoint errors exceed radius");
                    REQ(stripe == damaged, "R6 no publication outside radius");
                }
            }
        }
    }
    return true;
}

bool test_unsorted_piece_sweep() {
    constexpr size_t sb = 4096u;
    PlanBundle pb;
    if (!create_plan_from_cfg(lynx_lrc(312, 12, 3, 3, sb), pb)) return false;
    std::vector<uint8_t> data(12u * sb), parity(6u * sb, 0xa5);
    fill_pattern(data, 36u);
    std::fill_n(data.begin(), sb, uint8_t{0});
    std::vector<lynx_ro_t> direct(12);
    std::vector<lynx_piece_t> pieces, outputs;
    for (uint32_t h = 0; h < 12u; ++h) {
        direct[h] = {data.data() + h * sb, sb};
        for (size_t off = 0; off < sb; off += 16u) {
            pieces.push_back({h, h ? 0u : LYNX_ZERO, off, h * sb + off, 16u});
            if (h < 6u) outputs.push_back({h, 0u, off, h * sb + off, 16u});
        }
    }
    std::reverse(pieces.begin(), pieces.end());
    std::reverse(outputs.begin(), outputs.end());
    const std::array<lynx_ro_t, 1> src{{{data.data(), data.size()}}};
    const std::array<lynx_rw_t, 1> dst{{{parity.data(), parity.size()}}};
    auto in = lynx::inputs(src, pieces);
    auto out = lynx::outputs(dst, outputs);
    lynx_need_t need{};
    lynx::Workspace ws;
    const auto* plan = pb.plan.get();
    REQ_RC(lynx_requirements(plan, LYNX_OP_DIGEST, nullptr, nullptr, 1u, pieces.size() + 1u, &need),
           LYNX_SUCCESS, "digest size");
    REQ_RC(ws.allocate(need.workspace_bytes), LYNX_SUCCESS, "digest allocation");
    auto x = make_exec(ws);
    lynx_hash_t ref{}, got{};
    auto full = lynx::inputs(direct);
    REQ_RC(lynx_digest(plan, &full, 1, 2, nullptr, &ref, &x), LYNX_SUCCESS, "direct digest");
    uint32_t calls = 0;
    x.workers = 3u;
    x.ctx = &calls;
    x.parallel_for = [](void* context, uint32_t, size_t count, LynxTaskFn task, void* arg) {
        ++*static_cast<uint32_t*>(context);
        task(arg, 2u, 5u, count);
        task(arg, 1u, 1u, 5u);
        task(arg, 0u, 0u, 1u);
    };
    REQ_RC(lynx_digest(plan, &in, 1, 2, nullptr, &got, &x), LYNX_SUCCESS, "reverse digest");
    REQ(calls == 1u && !std::memcmp(&ref, &got, sizeof(got)), "identical parallel piece digest");
    REQ_RC(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u,
                             pieces.size() + outputs.size() + 2u, &need), LYNX_SUCCESS, "piece sizing");
    ws.reset();
    REQ_RC(ws.allocate(need.workspace_bytes), LYNX_SUCCESS, "piece allocation");
    x = make_exec(ws);
    const auto before = parity;
    pieces[0].slot_off = pieces[1].slot_off;
    REQ_RC(lynx_digest(plan, &in, 1, 2, nullptr, &got, &x), LYNX_BAD_SLICE, "duplicate offset");
    REQ_RC(lynx_encode(plan, &in, &out, &x), LYNX_BAD_SLICE, "duplicate input");
    pieces[0].slot_off += 16u;
    outputs[0].buffer_off -= 1u;
    REQ_RC(lynx_encode(plan, &in, &out, &x), LYNX_OVERLAP, "one-byte output overlap");
    outputs[0].buffer_off += 1u;
    outputs.back().len -= 1u;
    REQ_RC(lynx_encode(plan, &in, &out, &x), LYNX_BAD_SLICE, "output gap");
    outputs.back().len += 1u;
    REQ(parity == before && !std::memcmp(&ref, &got, sizeof(got)), "rejection preserves outputs");
    REQ_RC(lynx_encode(plan, &in, &out, &x), LYNX_SUCCESS, "reverse encode with zero pieces");
    for (uint32_t h = 0; h < 6u; ++h) direct.push_back({parity.data() + h * sb, sb});
    REQ_RC(lynx::verify(pb.plan, lynx::inputs(direct), x), LYNX_SUCCESS, "reverse parity");
    const std::array<lynx_ro_t, 2> stripe{{src[0], {parity.data(), parity.size()}}};
    for (auto pc : outputs) {
        pc.buffer = 1u;
        pc.slot += 12u;
        pieces.push_back(pc);
    }
    auto segmented = lynx::inputs(stripe, pieces);
    REQ_RC(lynx_requirements(plan, LYNX_OP_VERIFY, nullptr, nullptr, 1u,
                             pieces.size() + stripe.size(), &need), LYNX_SUCCESS, "verify piece sizing");
    ws.reset();
    REQ_RC(ws.allocate(need.workspace_bytes), LYNX_SUCCESS, "verify piece allocation");
    x = make_exec(ws);
    REQ_RC(lynx_verify(plan, &segmented, &x), LYNX_SUCCESS, "segmented verify with zero pieces");
    lynx_ec_request_t ec{};
    ec.erased.words[0] = 2u;
    ec.error_budget = 1u;
    lynx_ec_result_t report{};
    REQ_RC(lynx_requirements(plan, LYNX_OP_LOCATE, nullptr, &ec, 1u,
                             pieces.size() + stripe.size(), &need), LYNX_SUCCESS, "locate piece sizing");
    ws.reset();
    REQ_RC(ws.allocate(need.workspace_bytes), LYNX_SUCCESS, "locate piece allocation");
    x = make_exec(ws);
    data[2u * sb] ^= 1u;
    const auto damaged = data;
    const auto original_parity = parity;
    REQ_RC(lynx_locate(plan, &ec, &segmented, &report, &x), LYNX_SUCCESS, "segmented locate");
    REQ(report.errors == 1u && mask_has(report.error_nodes, 2u) && data == damaged &&
        parity == original_parity, "segmented locate preserves caller data");
    return true;
}

bool test_tri_audit_isa_and_lrc_bounds() {
    const lynx_config_t cfg = lynx_clay4(10u, 65536u);
    lynx_info_t base_info{};
    REQ_RC(lynx_describe(&cfg, LYNX_ISA_AUTO, &base_info), LYNX_SUCCESS, "describe AUTO");

    alignas(LYNX_ALIGNMENT) uint8_t arena[LYNX_MAX_PLAN_BYTES]{};

    // 1. Every defined lynx_isa_t in [0..8] must either succeed (supported on host)
    //    or fail with LYNX_PLATFORM_UNSUPPORTED (-6), NEVER LYNX_INVALID_ARGUMENT (-1).
    for (uint32_t raw_isa = 0u; raw_isa <= static_cast<uint32_t>(LYNX_ISA_WASM_SIMD128); ++raw_isa) {
        const auto isa = static_cast<lynx_isa_t>(raw_isa);
        lynx_info_t info{};
        const LynxResult drc = lynx_describe(&cfg, isa, &info);
        REQ(drc == LYNX_SUCCESS || drc == LYNX_PLATFORM_UNSUPPORTED, "defined ISA describe status");

#if !defined(__wasm__)
        if (isa == LYNX_ISA_WASM_SIMD128) {
            REQ_RC(drc, LYNX_PLATFORM_UNSUPPORTED, "WASM_SIMD128 describe on native host");
        }
#endif
#if defined(__x86_64__) || defined(_M_X64)
        if (isa == LYNX_ISA_NEON) {
            REQ_RC(drc, LYNX_PLATFORM_UNSUPPORTED, "NEON describe on x86-64 host");
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        if (isa >= LYNX_ISA_SSSE3 && isa <= LYNX_ISA_AVX512_GFNI) {
            REQ_RC(drc, LYNX_PLATFORM_UNSUPPORTED, "x86 ISA describe on ARM64 host");
        }
#endif

        lynx_info_t winfo{};
        REQ_RC(lynx_inspect_wire(&base_info.wire, isa, &winfo), drc, "inspect_wire matches describe ISA status");

        lynx_plan_t* p = nullptr;
        const LynxResult crc = lynx_plan_create(&cfg, isa, &p);
        REQ_RC(crc, drc, "plan_create matches describe ISA status");
        if (crc == LYNX_SUCCESS) {
            REQ(p != nullptr, "plan_create non-null");
            lynx_plan_destroy(p);
        } else {
            REQ(p == nullptr, "failed plan_create leaves pointer null");
        }

        lynx_plan_t* pw = nullptr;
        const LynxResult wrc = lynx_plan_from_wire(&base_info.wire, isa, &pw);
        REQ_RC(wrc, drc, "plan_from_wire matches describe ISA status");
        if (wrc == LYNX_SUCCESS) {
            lynx_plan_destroy(pw);
        }

        lynx_plan_t* pi = nullptr;
        const LynxResult irc = lynx_plan_init(&cfg, isa, arena, sizeof(arena), &pi);
        REQ_RC(irc, drc, "plan_init matches describe ISA status");
        if (irc == LYNX_SUCCESS) {
            lynx_plan_destroy(pi);
        }

        lynx_plan_t* piw = nullptr;
        const LynxResult iwrc = lynx_plan_init_from_wire(&base_info.wire, isa, arena, sizeof(arena), &piw);
        REQ_RC(iwrc, drc, "plan_init_from_wire matches describe ISA status");
        if (iwrc == LYNX_SUCCESS) {
            lynx_plan_destroy(piw);
        }
    }

    // 2. Out-of-range ISA selectors (> LYNX_ISA_WASM_SIMD128) must fail with LYNX_INVALID_ARGUMENT (-1).
    for (uint32_t bad_raw : {9u, 10u, 255u, 0xFFFFFFFFu}) {
        const auto bad_isa = static_cast<lynx_isa_t>(bad_raw);
        lynx_info_t info{};
        lynx_plan_t* p = nullptr;
        REQ_RC(lynx_describe(&cfg, bad_isa, &info), LYNX_INVALID_ARGUMENT, "bad ISA describe");
        REQ_RC(lynx_inspect_wire(&base_info.wire, bad_isa, &info), LYNX_INVALID_ARGUMENT, "bad ISA inspect_wire");
        REQ_RC(lynx_plan_create(&cfg, bad_isa, &p), LYNX_INVALID_ARGUMENT, "bad ISA plan_create");
        REQ_RC(lynx_plan_from_wire(&base_info.wire, bad_isa, &p), LYNX_INVALID_ARGUMENT, "bad ISA plan_from_wire");
        REQ_RC(lynx_plan_init(&cfg, bad_isa, arena, sizeof(arena), &p), LYNX_INVALID_ARGUMENT, "bad ISA plan_init");
        REQ_RC(lynx_plan_init_from_wire(&base_info.wire, bad_isa, arena, sizeof(arena), &p), LYNX_INVALID_ARGUMENT, "bad ISA plan_init_from_wire");
    }

    // 3. TA-L07: Large LRC shard sizes (>= 16 MiB & 32 MiB) must succeed across Profiles 300, 311, 312,
    //    while grid-aligned size_t overflow returns LYNX_OVERFLOW (-14).
    const std::array<lynx_config_t, 3> lrc_cfgs{{
        lynx_lrc(LYNX_PROFILE_LRC_MR_SUMRANK, 16u, 2u, 4u, 16ULL * 1024ULL * 1024ULL),
        lynx_lrc(LYNX_PROFILE_LRC_MR2_GF8,    20u, 2u, 3u, 32ULL * 1024ULL * 1024ULL),
        lynx_lrc(LYNX_PROFILE_LRC_MR3_GF8,    21u, 3u, 3u, 32ULL * 1024ULL * 1024ULL),
    }};
    for (const auto& lc : lrc_cfgs) {
        uint64_t rounded = 0u;
        REQ_RC(lynx_round_shard_bytes(&lc, lc.shard_bytes, &rounded), LYNX_SUCCESS, "round large LRC shard");
        REQ(rounded == lc.shard_bytes, "large LRC shard already grid-aligned");
        lynx_plan_t* lp = nullptr;
        REQ_RC(lynx_plan_create(&lc, LYNX_ISA_AUTO, &lp), LYNX_SUCCESS, "create large LRC plan");
        lynx_need_t need{};
        REQ_RC(lynx_requirements(lp, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 0u, &need), LYNX_SUCCESS, "large LRC encode reqs");
        REQ(need.workspace_bytes > 0u, "large LRC encode ws > 0");
        lynx_plan_destroy(lp);
    }

    lynx_config_t ovf_lrc = lynx_lrc(LYNX_PROFILE_LRC_MR2_GF8, 20u, 2u, 3u,
                                     static_cast<uint64_t>(SIZE_MAX & ~static_cast<std::size_t>(63u)));
    lynx_plan_t* ovf_p = nullptr;
    REQ_RC(lynx_plan_create(&ovf_lrc, LYNX_ISA_SCALAR, &ovf_p), LYNX_OVERFLOW, "grid-aligned size_t overflow LRC plan_create");
    REQ(ovf_p == nullptr, "overflow plan_create leaves pointer null");

    // 4. Clay-R6 (Profiles 105 SHARED16_R6 k=10 & k=12, 106 FLAT64_R6 k=12) custom executor
    //    passing out-of-bounds worker >= eff_workers must fail closed with LYNX_INVALID_ARGUMENT (-1).
    auto oob_parallel_for = +[](void* /*ctx*/, uint32_t workers, size_t count, LynxTaskFn fn, void* arg) {
        if (count == 0u) return;
        const size_t mid = count / 2u;
        if (mid > 0u) fn(arg, workers, 0u, mid);          // worker == eff_workers (1 past bound!)
        fn(arg, workers + 17u, mid, count);               // worker >> eff_workers
    };
    const std::array<lynx_config_t, 3> r6_cfgs{{
        lynx_shared6(10u, 32768u),
        lynx_shared6(12u, 32768u),
        lynx_flat6(12u,   32768u),
    }};
    struct ScopedWs {
        void* ptr = nullptr;
        std::size_t bytes = 0u;
        ~ScopedWs() { if (ptr) lynx_free_aligned(ptr); }
        bool alloc(std::size_t n) {
            ptr = lynx_alloc_aligned(n);
            bytes = n;
            return n == 0u || ptr != nullptr;
        }
    };
    for (const auto& rc_cfg : r6_cfgs) {
        lynx_plan_t* r6_plan = nullptr;
        REQ_RC(lynx_plan_create(&rc_cfg, LYNX_ISA_AUTO, &r6_plan), LYNX_SUCCESS, "create Clay-R6 plan for OOB worker test");
        const uint32_t k = rc_cfg.k;
        const uint32_t r = rc_cfg.r;
        const uint32_t n = k + r;
        const std::size_t sb = static_cast<std::size_t>(rc_cfg.shard_bytes);

        std::vector<std::vector<uint8_t>> shards(n, std::vector<uint8_t>(sb, 0u));
        std::vector<const void*> data_ptrs(k);
        std::vector<void*> parity_ptrs(r);
        std::vector<void*> all_rw(n);
        for (uint32_t i = 0u; i < k; ++i) {
            for (std::size_t b = 0u; b < sb; ++b) shards[i][b] = static_cast<uint8_t>((i * 37u + b * 13u) & 0xFFu);
            data_ptrs[i] = shards[i].data();
            all_rw[i]    = shards[i].data();
        }
        for (uint32_t i = 0u; i < r; ++i) {
            parity_ptrs[i] = shards[k + i].data();
            all_rw[k + i]  = shards[k + i].data();
        }

        lynx_need_t need1{};
        REQ_RC(lynx_requirements(r6_plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 0u, &need1), LYNX_SUCCESS, "1T R6 enc req");
        ScopedWs ws1;
        REQ(ws1.alloc(need1.workspace_bytes), "1T R6 enc ws");
        REQ_RC(lynx_encode_shards(r6_plan, data_ptrs.data(), parity_ptrs.data(), ws1.ptr, ws1.bytes, nullptr),
               LYNX_SUCCESS, "1T R6 baseline encode");

        lynx_need_t need_mt{};
        REQ_RC(lynx_requirements(r6_plan, LYNX_OP_ENCODE, nullptr, nullptr, 2u, 0u, &need_mt), LYNX_SUCCESS, "2T R6 enc req");
        ScopedWs ws_mt;
        REQ(ws_mt.alloc(need_mt.workspace_bytes), "2T R6 enc ws");
        lynx_exec_t bad_exec{};
        bad_exec.workers      = 2u;
        bad_exec.workspace    = lynx_rw_t{ws_mt.ptr, ws_mt.bytes};
        bad_exec.parallel_for = oob_parallel_for;

        std::vector<std::vector<uint8_t>> bad_par(r, std::vector<uint8_t>(sb, 0xA5u));
        std::vector<void*> bad_par_ptrs(r);
        for (uint32_t i = 0u; i < r; ++i) bad_par_ptrs[i] = bad_par[i].data();
        REQ_RC(lynx_encode_shards(r6_plan, data_ptrs.data(), bad_par_ptrs.data(), ws_mt.ptr, ws_mt.bytes, &bad_exec),
               LYNX_INVALID_ARGUMENT, "Clay-R6 OOB worker encode rejected");

        for (uint32_t losses : {1u, 2u, 3u}) {
            lynx_repair_request_t rreq{};
            for (uint32_t e = 0u; e < losses; ++e) {
                rreq.unavailable.words[0] |= (1ULL << e);
                rreq.wanted.words[0]      |= (1ULL << e);
            }
            lynx_io_policy_t pol{};
            pol.policy = LYNX_IO_EXACT;
            lynx_schedule_t* sched = nullptr;
            REQ_RC(lynx_schedule_create(r6_plan, &rreq, &pol, &sched), LYNX_SUCCESS, "Clay-R6 schedule_create");
            lynx_schedule_info_t sinfo{};
            REQ_RC(lynx_schedule_info(sched, &sinfo), LYNX_SUCCESS, "Clay-R6 schedule_info");

            std::vector<lynx_ro_t> src_ro(sinfo.source_count);
            for (std::size_t s = 0u; s < sinfo.source_count; ++s) {
                src_ro[s] = lynx_ro_t{shards[sinfo.sources[s].node].data() + sinfo.sources[s].off,
                                      static_cast<std::size_t>(sinfo.sources[s].len)};
            }
            std::vector<std::vector<uint8_t>> rep_out(sinfo.output_count, std::vector<uint8_t>(sb, 0x5Au));
            std::vector<lynx_rw_t> dst_rw(sinfo.output_count);
            for (std::size_t o = 0u; o < sinfo.output_count; ++o) {
                dst_rw[o] = lynx_rw_t{rep_out[o].data(), static_cast<std::size_t>(sinfo.outputs[o].len)};
            }

            lynx_need_t rneed{};
            REQ_RC(lynx_requirements(r6_plan, LYNX_OP_REPAIR, sched, nullptr, 2u, 0u, &rneed), LYNX_SUCCESS, "Clay-R6 repair req");
            ScopedWs rws;
            REQ(rws.alloc(rneed.workspace_bytes), "Clay-R6 repair ws");
            lynx_exec_t rex{};
            rex.workers      = 2u;
            rex.workspace    = lynx_rw_t{rws.ptr, rws.bytes};
            rex.parallel_for = oob_parallel_for;

            lynx_in_t rin{};
            rin.space   = LYNX_SOURCE_SLOTS;
            rin.buffers = src_ro.data();
            rin.count   = src_ro.size();
            rin.binding = &sinfo.binding_hash;
            lynx_out_t rout{};
            rout.buffers = dst_rw.data();
            rout.count   = dst_rw.size();

            REQ_RC(lynx_repair_from_slices(r6_plan, sched, &rin, &rout, &rex),
                   LYNX_INVALID_ARGUMENT, "Clay-R6 OOB worker repair rejected");
            lynx_schedule_destroy(sched);
        }

        lynx_ec_request_t ecr{};
        ecr.erased.words[0] = (1ULL << 0u) | (1ULL << 1u);
        lynx_need_t dneed{};
        REQ_RC(lynx_requirements(r6_plan, LYNX_OP_CORRECT, nullptr, &ecr, 2u, n, &dneed), LYNX_SUCCESS, "Clay-R6 decode req");
        ScopedWs dws;
        REQ(dws.alloc(dneed.workspace_bytes), "Clay-R6 decode ws");
        lynx_exec_t dex{};
        dex.workers      = 2u;
        dex.workspace    = lynx_rw_t{dws.ptr, dws.bytes};
        dex.parallel_for = oob_parallel_for;
        REQ_RC(lynx_recover_erasures(r6_plan, ecr.erased, all_rw.data(), dws.ptr, dws.bytes, &dex),
               LYNX_INVALID_ARGUMENT, "Clay-R6 OOB worker recover_erasures rejected");
        lynx_plan_destroy(r6_plan);
    }
    return true;
}


struct DiagMtPool {
    uint32_t workers = 1u;
    static void LYNX_CALL run(void* ctx, uint32_t, size_t count, LynxTaskFn task, void* task_ctx) noexcept {
        const uint32_t w = *static_cast<const uint32_t*>(ctx);
        const uint32_t eff = (w == 0u) ? 1u : ((static_cast<size_t>(w) < count) ? w : static_cast<uint32_t>(count));
        if (eff <= 1u) {
            task(task_ctx, 0u, 0u, count);
            return;
        }
        std::vector<std::thread> threads;
        threads.reserve(eff - 1u);
        for (uint32_t tid = 1u; tid < eff; ++tid) {
            const size_t b = (count * tid) / eff;
            const size_t e = (count * (tid + 1u)) / eff;
            threads.emplace_back([=]() {
                if (b < e) task(task_ctx, tid, b, e);
            });
        }
        const size_t e0 = count / eff;
        if (0u < e0) task(task_ctx, 0u, 0u, e0);
        for (auto& th : threads) th.join();
    }
};

bool run_diag_burst_case(
    lynx_plan_t*                     plan,
    const std::vector<uint8_t>&      orig_slab,
    std::size_t                      shard_bytes,
    const lynx_mask_t&               unavail_mask,
    const lynx_mask_t&               wanted_mask,
    const std::vector<lynx_range_t>& resident_ranges,
    uint32_t                         workers,
    bool                             use_exact_slots,
    bool                             use_flat_io,
    bool                             use_leaf_auth,
    bool                             corrupt_leaf_auth,
    uint32_t                         expected_max_extents = 0u) {
    lynx_repair_request_t req{};
    req.unavailable = unavail_mask;
    req.wanted      = wanted_mask;
    req.method      = LYNX_REPAIR_AUTO;
    req.objective   = LYNX_MIN_BYTES;
    req.trust       = use_leaf_auth ? LYNX_REQUIRE_LEAVES : LYNX_TRUST_INPUTS;

    lynx_io_policy_t io{};
    io.policy         = LYNX_IO_DEVICE;
    io.sector_bytes   = 4096u;
    io.resident       = resident_ranges.empty() ? nullptr : resident_ranges.data();
    io.resident_count = resident_ranges.size();

    lynx_schedule_t* sched = nullptr;
    REQ_RC(lynx_schedule_create(plan, &req, &io, &sched), LYNX_SUCCESS, "diag burst schedule_create");
    lynx_schedule_info_t sinfo{};
    REQ_RC(lynx_schedule_info(sched, &sinfo), LYNX_SUCCESS, "diag burst schedule_info");
    if (expected_max_extents > 0u) {
        uint32_t data_ext_cnt[64] = {};
        for (std::size_t s = 0u; s < sinfo.source_count; ++s) {
            if (sinfo.sources[s].node < 64u) {
                ++data_ext_cnt[sinfo.sources[s].node];
            }
        }
        for (uint32_t d = 0u; d < 64u; ++d) {
            REQ(data_ext_cnt[d] <= expected_max_extents, "diag burst data-disk extent bound");
        }
    }

    // Build poisoned disk image: start with 0xDE everywhere on unavailable disks, copy ONLY resident surviving sectors!
    std::vector<uint8_t> disk_img(80u * shard_bytes, 0xDEu);
    for (uint32_t nd = 0u; nd < 80u; ++nd) {
        if (!mask_has(unavail_mask, nd)) {
            std::memcpy(disk_img.data() + nd * shard_bytes,
                        orig_slab.data() + nd * shard_bytes,
                        shard_bytes);
        }
    }
    for (const auto& r : resident_ranges) {
        std::memcpy(disk_img.data() + static_cast<std::size_t>(r.node) * shard_bytes + static_cast<std::size_t>(r.off),
                    orig_slab.data() + static_cast<std::size_t>(r.node) * shard_bytes + static_cast<std::size_t>(r.off),
                    static_cast<std::size_t>(r.len));
    }

    // Gather ONLY scheduled input slices from disk_img (proving zero dependency on erased sectors!)
    const std::size_t in_cnt = use_exact_slots ? sinfo.exact_count : sinfo.source_count;
    std::vector<std::vector<uint8_t>> in_vecs(in_cnt);
    std::vector<lynx_ro_t> in_ro(in_cnt);
    std::size_t packed_in_bytes = 0u;
    for (std::size_t i = 0u; i < in_cnt; ++i) {
        const uint32_t nd  = use_exact_slots ? sinfo.exact[i].node : sinfo.sources[i].node;
        const uint64_t off = use_exact_slots ? sinfo.exact[i].off  : sinfo.sources[i].off;
        const std::size_t len = static_cast<std::size_t>(
            use_exact_slots ? sinfo.exact[i].len : sinfo.sources[i].len);
        in_vecs[i].resize(len);
        std::memcpy(in_vecs[i].data(), disk_img.data() + static_cast<std::size_t>(nd) * shard_bytes + static_cast<std::size_t>(off), len);
        in_ro[i] = lynx_ro_t{in_vecs[i].data(), len};
        packed_in_bytes += len;
    }

    // Optional HELPER_AND_TARGET_SHA256 leaf commitments
    std::vector<lynx_leaf_t> leaves;
    lynx_integrity_t auth{};
    if (use_leaf_auth) {
        const uint64_t stripe_id = 0x4203ULL;
        const uint64_t gen = 7ULL;
        lynx_need_t dneed{};
        REQ_RC(lynx_requirements(plan, LYNX_OP_DIGEST, nullptr, nullptr, 1u, 0u, &dneed), LYNX_SUCCESS, "digest req");
        lynx::Workspace dws;
        REQ(ensure_ws(dws, dneed.workspace_bytes), "digest ws");
        lynx_exec_t dex = make_exec(dws);

        leaves.resize(sinfo.exact_count + sinfo.output_count);
        for (std::size_t e = 0u; e < sinfo.exact_count; ++e) {
            const auto& r = sinfo.exact[e];
            lynx_ro_t one_ro{orig_slab.data() + static_cast<std::size_t>(r.node) * shard_bytes + static_cast<std::size_t>(r.off),
                             static_cast<std::size_t>(r.len)};
            lynx_in_t one_in{LYNX_EXACT_SLOTS, 0u, &one_ro, 1u, nullptr, 0u, nullptr};
            leaves[e].generation = gen;
            REQ_RC(lynx_digest(plan, &one_in, stripe_id, gen, &r, &leaves[e].digest, &dex),
                   LYNX_SUCCESS, "helper leaf digest");
        }
        for (std::size_t o = 0u; o < sinfo.output_count; ++o) {
            const auto& r = sinfo.outputs[o];
            lynx_ro_t one_ro{orig_slab.data() + static_cast<std::size_t>(r.node) * shard_bytes + static_cast<std::size_t>(r.off),
                             static_cast<std::size_t>(r.len)};
            lynx_in_t one_in{LYNX_EXACT_SLOTS, 0u, &one_ro, 1u, nullptr, 0u, nullptr};
            leaves[sinfo.exact_count + o].generation = gen;
            REQ_RC(lynx_digest(plan, &one_in, stripe_id, gen, &r,
                               &leaves[sinfo.exact_count + o].digest, &dex),
                   LYNX_SUCCESS, "target leaf digest");
        }
        if (corrupt_leaf_auth) {
            leaves.back().digest.bytes[0] ^= 0x01u;
        }
        auth.scheme     = LYNX_HELPER_AND_TARGET_SHA256;
        auth.stripe_id  = stripe_id;
        auth.generation = gen;
        auth.leaves     = leaves.data();
        auth.leaf_count = leaves.size();
    }

    const std::size_t desc_cnt = use_flat_io ? (in_cnt + sinfo.output_count + 2u) : 0u;
    lynx_need_t rneed{};
    REQ_RC(lynx_requirements(plan, LYNX_OP_REPAIR, sched, nullptr, workers, desc_cnt, &rneed),
           LYNX_SUCCESS, "diag burst repair requirements");
    lynx::Workspace rws;
    REQ(ensure_ws(rws, rneed.workspace_bytes), "diag burst repair ws");

    DiagMtPool pool{workers};
    lynx_exec_t rex = lynx::exec(
        rws.borrow(), workers,
        (workers > 1u) ? &DiagMtPool::run : nullptr,
        (workers > 1u) ? &pool.workers : nullptr,
        use_leaf_auth ? &auth : nullptr);

    LynxResult run_rc = LYNX_INTERNAL_ERROR;
    if (!use_flat_io) {
        std::vector<std::vector<uint8_t>> out_vecs(sinfo.output_count);
        std::vector<lynx_rw_t> out_rw(sinfo.output_count);
        for (std::size_t o = 0u; o < sinfo.output_count; ++o) {
            const std::size_t len = static_cast<std::size_t>(sinfo.outputs[o].len);
            out_vecs[o].assign(len, 0xAAu);
            out_rw[o] = lynx_rw_t{out_vecs[o].data(), len};
        }
        lynx_in_t rin{};
        rin.space   = use_exact_slots ? LYNX_EXACT_SLOTS : LYNX_SOURCE_SLOTS;
        rin.buffers = in_ro.data();
        rin.count   = in_ro.size();
        rin.binding = use_exact_slots ? nullptr : &sinfo.binding_hash;
        lynx_out_t rout{};
        rout.buffers = out_rw.data();
        rout.count   = out_rw.size();

        run_rc = lynx_repair_from_slices(plan, sched, &rin, &rout, &rex);
        if (corrupt_leaf_auth) {
            REQ_RC(run_rc, LYNX_INTEGRITY_FAILURE, "corrupted target leaf rejected");
            for (std::size_t o = 0u; o < sinfo.output_count; ++o) {
                for (uint8_t b : out_vecs[o]) {
                    REQ(b == 0xAAu, "zero mutation on target leaf VTC failure");
                }
            }
            lynx_schedule_destroy(sched);
            return true;
        }
        REQ_RC(run_rc, LYNX_SUCCESS, "diag burst repair_from_slices");
        for (std::size_t o = 0u; o < sinfo.output_count; ++o) {
            const auto& sp = sinfo.outputs[o];
            REQ(std::memcmp(out_vecs[o].data(),
                            orig_slab.data() + static_cast<std::size_t>(sp.node) * shard_bytes + static_cast<std::size_t>(sp.off),
                            static_cast<std::size_t>(sp.len)) == 0,
                "diag burst output extent bit-exact");
        }
    } else {
        std::vector<uint8_t> flat_src(packed_in_bytes);
        std::vector<lynx_piece_t> in_pcs(in_cnt);
        std::size_t cur = 0u;
        for (std::size_t i = 0u; i < in_cnt; ++i) {
            std::memcpy(flat_src.data() + cur, in_vecs[i].data(), in_vecs[i].size());
            in_pcs[i] = lynx_piece_t{static_cast<uint32_t>(i), 0u, 0u, cur, in_vecs[i].size()};
            cur += in_vecs[i].size();
        }
        std::vector<uint8_t> flat_dst(static_cast<std::size_t>(sinfo.output_bytes), 0xAAu);
        std::vector<lynx_piece_t> out_pcs(sinfo.output_count);
        std::size_t ocur = 0u;
        for (std::size_t o = 0u; o < sinfo.output_count; ++o) {
            const std::size_t olen = static_cast<std::size_t>(sinfo.outputs[o].len);
            out_pcs[o] = lynx_piece_t{static_cast<uint32_t>(o), 0u, 0u, ocur, olen};
            ocur += olen;
        }
        lynx_flat_io_t fio{};
        fio.space              = use_exact_slots ? LYNX_EXACT_SLOTS : LYNX_SOURCE_SLOTS;
        fio.binding            = use_exact_slots ? nullptr : &sinfo.binding_hash;
        fio.src_data           = flat_src.data();
        fio.src_bytes          = flat_src.size();
        fio.input_pieces       = in_pcs.data();
        fio.input_piece_count  = in_pcs.size();
        fio.dst_data           = flat_dst.data();
        fio.dst_bytes          = flat_dst.size();
        fio.output_pieces      = out_pcs.data();
        fio.output_piece_count = out_pcs.size();

        run_rc = lynx_repair_flat(plan, sched, &fio, rws.data(), rws.size(), &rex);
        REQ_RC(run_rc, LYNX_SUCCESS, "diag burst repair_flat");
        ocur = 0u;
        for (std::size_t o = 0u; o < sinfo.output_count; ++o) {
            const auto& sp = sinfo.outputs[o];
            const std::size_t olen = static_cast<std::size_t>(sp.len);
            REQ(std::memcmp(flat_dst.data() + ocur,
                            orig_slab.data() + static_cast<std::size_t>(sp.node) * shard_bytes + static_cast<std::size_t>(sp.off),
                            olen) == 0,
                "diag burst flat output extent bit-exact");
            ocur += olen;
        }
    }

    lynx_schedule_destroy(sched);
    return true;
}

bool test_r4_diagonal_mds_burst_e2e() {
    // 1. Default wide16 remains LINEAR (1024 B grid); opt-in wide16_diagonal resolves to DIAGONAL_MDS (65536 B grid)
    {
        lynx_info_t def_info{}, diag_info{};
        const lynx_config_t def_cfg  = lynx::wide16(1024u);
        const lynx_config_t diag_cfg = lynx::wide16_diagonal(65536u);
        REQ_RC(lynx_describe(&def_cfg, LYNX_ISA_AUTO, &def_info), LYNX_SUCCESS, "default wide16 1024B valid");
        REQ_RC(lynx_describe(&diag_cfg, LYNX_ISA_AUTO, &diag_info), LYNX_SUCCESS, "wide16_diagonal 64KiB valid");
        REQ(def_info.min_shard_bytes == 1024u && def_info.shard_multiple == 1024u, "default wide16 grid 1024B");
        REQ(diag_info.min_shard_bytes == 65536u && diag_info.shard_multiple == 65536u, "diagonal wide16 grid 64KiB");

        const lynx_config_t bad_cfg = lynx::wide16_diagonal(32768u);
        REQ_RC(lynx_describe(&bad_cfg, LYNX_ISA_AUTO, &diag_info), LYNX_INVALID_SIZE, "diagonal wide16 <64KiB rejected");
        uint64_t rounded = 0u;
        const lynx_config_t unb_cfg = lynx::wide16_diagonal(0u);
        REQ_RC(lynx_round_shard_bytes(&unb_cfg, 70000u, &rounded), LYNX_SUCCESS, "round_shard_bytes diagonal");
        REQ(rounded == 131072u, "round_shard_bytes 70000 -> 131072");

        // Wire roundtrip & plane_info check
        lynx_plan_t* pl = nullptr;
        REQ_RC(lynx_plan_create(&diag_cfg, LYNX_ISA_AUTO, &pl), LYNX_SUCCESS, "diag plan_create");
        lynx_plan_t* pl_w = nullptr;
        REQ_RC(lynx_plan_from_wire(&diag_info.wire, LYNX_ISA_AUTO, &pl_w), LYNX_SUCCESS, "diag plan_from_wire");
        lynx_info_t inspected{};
        REQ_RC(lynx_inspect_wire(&diag_info.wire, LYNX_ISA_AUTO, &inspected), LYNX_SUCCESS, "diag inspect_wire");
        lynx_wire_header_t wh{};
        std::memcpy(&wh, diag_info.wire.bytes, sizeof(wh));
        REQ(wh.layout == LYNX_LAYOUT_DIAGONAL_MDS, "wire layout == DIAGONAL_MDS");
        for (uint32_t nd : {0u, 7u, 23u, 64u, 79u}) {
            for (uint32_t t = 0u; t < 16u; ++t) {
                lynx_plane_extent_t pe{};
                REQ_RC(lynx_plane_info(pl_w, nd, t, &pe), LYNX_SUCCESS, "diag plane_info");
                REQ(pe.offset == static_cast<uint64_t>(t ^ (nd & 15u)) * 4096ULL && pe.length == 4096ULL,
                    "diag plane_info slot == t ^ g");
            }
        }
        lynx_plan_destroy(pl_w);
        lynx_plan_destroy(pl);
    }

    lynx_mask_t all80{};
    all80.words[0] = ~UINT64_C(0);
    all80.words[1] = UINT64_C(0xFFFF);
    lynx_mask_t data64{};
    data64.words[0] = ~UINT64_C(0);

    auto make_common_survivor_ranges = [](uint32_t total_sec, const std::vector<uint8_t>& erased_sec,
                                          uint32_t n_nodes = 80u) {
        std::vector<lynx_range_t> res;
        for (uint32_t nd = 0u; nd < n_nodes; ++nd) {
            uint32_t ps = 0u;
            while (ps < total_sec) {
                if (erased_sec[ps] != 0u) { ++ps; continue; }
                const uint32_t st = ps;
                while (ps < total_sec && erased_sec[ps] == 0u) ++ps;
                res.push_back(lynx_range_t{nd, LYNX_STORED,
                                           static_cast<uint64_t>(st) * 4096ULL,
                                           static_cast<uint64_t>(ps - st) * 4096ULL});
            }
        }
        return res;
    };

    // 2. S = 64 KiB (N = 16, L = 1): all 16 circular 3/16 common-sector bursts + 4/16 over-capacity rejection + kc=16 single-bank lane erasure
    {
        const std::size_t sb = 65536u;
        const lynx_config_t cfg = lynx::wide16_diagonal(sb);
        lynx_plan_t* plan = nullptr;
        REQ_RC(lynx_plan_create(&cfg, LYNX_ISA_AUTO, &plan), LYNX_SUCCESS, "64K diag plan");
        std::vector<uint8_t> slab(80u * sb);
        fill_pattern(slab, 0x64001ULL);
        std::vector<const void*> dptrs(64u);
        std::vector<void*> pptrs(16u);
        for (uint32_t i = 0u; i < 64u; ++i) dptrs[i] = slab.data() + i * sb;
        for (uint32_t j = 0u; j < 16u; ++j) pptrs[j] = slab.data() + (64u + j) * sb;
        lynx_need_t eneed{};
        REQ_RC(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 0u, &eneed), LYNX_SUCCESS, "64K encode req");
        lynx::Workspace ews;
        REQ(ensure_ws(ews, eneed.workspace_bytes), "64K encode ws");
        REQ_RC(lynx_encode_shards(plan, dptrs.data(), pptrs.data(), ews.data(), ews.size(), nullptr),
               LYNX_SUCCESS, "64K diag encode_shards");

        for (uint32_t s0 = 0u; s0 < 16u; ++s0) {
            std::vector<uint8_t> er(16u, 0u);
            for (uint32_t k = 0u; k < 3u; ++k) er[(s0 + k) % 16u] = 1u;
            auto res = make_common_survivor_ranges(16u, er);
            if (!run_diag_burst_case(plan, slab, sb, all80, (s0 & 1u) ? data64 : all80, res,
                                     1u, (s0 & 2u) != 0u, (s0 & 4u) != 0u, false, false, 2u)) {
                lynx_plan_destroy(plan);
                return false;
            }
        }

        // Over-capacity: 4/16 common sectors touches 4 * 5 = 20 > 16 diagonals -> LYNX_UNCORRECTABLE
        {
            std::vector<uint8_t> er4(16u, 0u);
            er4[2] = er4[3] = er4[4] = er4[5] = 1u;
            auto res4 = make_common_survivor_ranges(16u, er4);
            lynx_repair_request_t req{};
            req.unavailable = all80;
            req.wanted      = all80;
            lynx_io_policy_t io{};
            io.policy = LYNX_IO_DEVICE;
            io.sector_bytes = 4096u;
            io.resident = res4.data();
            io.resident_count = res4.size();
            lynx_schedule_t* bad_sched = nullptr;
            REQ_RC(lynx_schedule_create(plan, &req, &io, &bad_sched), LYNX_UNCORRECTABLE,
                   "4/16 common sectors rejected as LYNX_UNCORRECTABLE");
        }

        // Force kc = 16 (maximal Schur coupling!): erase ALL 16 physical sectors on data bank 1 (nodes 0..15),
        // while keeping banks 2, 3, 4 and parity bank 0 intact -> d = 16, R_s = {0..15}, kc = 16!
        {
            std::vector<lynx_range_t> res_kc16;
            for (uint32_t nd = 16u; nd < 80u; ++nd) {
                res_kc16.push_back(lynx_range_t{nd, LYNX_STORED, 0u, sb});
            }
            if (!run_diag_burst_case(plan, slab, sb, all80, data64, res_kc16, 1u, false, false, false, false)) {
                lynx_plan_destroy(plan);
                return false;
            }
        }
        lynx_plan_destroy(plan);
    }

    // 3. S = 256 KiB (N = 64, L = 4): 12/64 common-sector burst + non-contiguous masks + VTC SHA-256 + rebind_io
    {
        const std::size_t sb = 262144u;
        const lynx_config_t cfg = lynx::wide16_diagonal(sb);
        lynx_plan_t* plan = nullptr;
        REQ_RC(lynx_plan_create(&cfg, LYNX_ISA_AUTO, &plan), LYNX_SUCCESS, "256K diag plan");
        std::vector<uint8_t> slab(80u * sb);
        fill_pattern(slab, 0x256002ULL);
        std::vector<const void*> dptrs(64u);
        std::vector<void*> pptrs(16u);
        for (uint32_t i = 0u; i < 64u; ++i) dptrs[i] = slab.data() + i * sb;
        for (uint32_t j = 0u; j < 16u; ++j) pptrs[j] = slab.data() + (64u + j) * sb;
        lynx_need_t eneed{};
        REQ_RC(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 0u, &eneed), LYNX_SUCCESS, "256K encode req");
        lynx::Workspace ews;
        REQ(ensure_ws(ews, eneed.workspace_bytes), "256K encode ws");
        REQ_RC(lynx_encode_shards(plan, dptrs.data(), pptrs.data(), ews.data(), ews.size(), nullptr),
               LYNX_SUCCESS, "256K diag encode_shards");

        for (uint32_t s0 : {0u, 3u, 11u, 27u, 58u}) {
            std::vector<uint8_t> er(64u, 0u);
            for (uint32_t k = 0u; k < 12u; ++k) er[(s0 + k) % 64u] = 1u;
            auto res = make_common_survivor_ranges(64u, er);
            const bool auth_on = (s0 == 11u);
            if (!run_diag_burst_case(plan, slab, sb, all80, all80, res, (s0 == 27u) ? 4u : 1u,
                                     false, (s0 == 58u), auth_on, false, 2u)) {
                lynx_plan_destroy(plan);
                return false;
            }
            if (auth_on) {
                // Verify 1-bit corrupted leaf digest fails closed with zero output mutation!
                if (!run_diag_burst_case(plan, slab, sb, all80, all80, res, 1u,
                                         false, false, true, true, 2u)) {
                    lynx_plan_destroy(plan);
                    return false;
                }
            }
        }

        // Non-contiguous lane-overload check (6 sectors == 1 mod 4 + 5 sectors == 2 mod 4 -> 18 > 16 diagonals in lane 1)
        {
            std::vector<uint8_t> er_ov(64u, 0u);
            for (uint32_t ps : {1u, 6u, 9u, 14u, 19u, 25u, 30u, 37u, 42u, 49u, 54u, 61u}) er_ov[ps] = 1u;
            auto res_ov = make_common_survivor_ranges(64u, er_ov);
            lynx_repair_request_t req_ov{};
            req_ov.unavailable = all80;
            req_ov.wanted      = all80;
            lynx_io_policy_t io_ov{};
            io_ov.policy = LYNX_IO_EXACT;
            io_ov.resident = res_ov.data();
            io_ov.resident_count = res_ov.size();
            lynx_schedule_t* bad_ov = nullptr;
            REQ_RC(lynx_schedule_create(plan, &req_ov, &io_ov, &bad_ov), LYNX_UNCORRECTABLE,
                   "non-contiguous 18-diagonal lane overload rejected");
        }

        // Non-contiguous 12-sector common erasure mask (15 <= 16 diagonals/lane) across all 80 drives + lynx_rebind_io
        {
            std::vector<uint8_t> er_nc(64u, 0u);
            for (uint32_t ps : {0u, 5u, 10u, 15u, 20u, 25u, 30u, 35u, 44u, 49u, 54u, 59u}) {
                er_nc[ps] = 1u;
            }
            auto res_nc = make_common_survivor_ranges(64u, er_nc);
            lynx_repair_request_t req{};
            req.unavailable = all80;
            req.wanted      = all80;
            lynx_io_policy_t io{};
            io.policy         = LYNX_IO_EXACT;
            io.resident       = res_nc.data();
            io.resident_count = res_nc.size();
            lynx_schedule_t* s1 = nullptr;
            REQ_RC(lynx_schedule_create(plan, &req, &io, &s1), LYNX_SUCCESS, "nc burst schedule");

            // Rebind with 16 KiB region max_transfer across all 80 drives to force multi-piece stitching!
            std::vector<lynx_region_t> regs16(80u);
            for (uint32_t nd = 0u; nd < 80u; ++nd) {
                regs16[nd].node         = nd;
                regs16[nd].device       = nd;
                regs16[nd].offset_align = 4096u;
                regs16[nd].mem_align    = 64u;
                regs16[nd].node_off     = 0u;
                regs16[nd].len          = sb;
                regs16[nd].base         = 0u;
                regs16[nd].lo           = 0u;
                regs16[nd].hi           = sb;
                regs16[nd].max_transfer = 16384u;
            }
            lynx_io_policy_t reb_io{};
            reb_io.policy       = LYNX_IO_DEVICE;
            reb_io.sector_bytes = 4096u;
            reb_io.regions      = regs16.data();
            reb_io.region_count = regs16.size();
            lynx_repair_sizes_t rsz{};
            REQ_RC(lynx_rebind_sizes(plan, s1, &reb_io, &rsz), LYNX_SUCCESS, "nc burst rebind_sizes");
            lynx::Workspace rst, rsc;
            REQ(ensure_ws(rst, rsz.storage_bytes) && ensure_ws(rsc, rsz.scratch_bytes), "nc burst rebind arenas");
            lynx_schedule_t* s2 = nullptr;
            REQ_RC(lynx_rebind_io(plan, s1, &reb_io, rst.data(), rst.size(), rsc.data(), rsc.size(), &s2),
                   LYNX_SUCCESS, "nc burst rebind_io");
            lynx_schedule_info_t si1{}, si2{};
            REQ_RC(lynx_schedule_info(s1, &si1), LYNX_SUCCESS, "si1");
            REQ_RC(lynx_schedule_info(s2, &si2), LYNX_SUCCESS, "si2");
            REQ(std::memcmp(si1.recipe_hash.bytes, si2.recipe_hash.bytes, 32u) == 0, "rebind preserves recipe_hash");
            REQ(si2.source_count > si1.source_count, "max_read_bytes=16K splits source reads");

            std::vector<std::vector<uint8_t>> in_vecs(si2.source_count);
            std::vector<lynx_ro_t> in_ro(si2.source_count);
            for (std::size_t i = 0u; i < si2.source_count; ++i) {
                const auto& sc = si2.sources[i];
                in_vecs[i].resize(static_cast<std::size_t>(sc.len));
                std::memcpy(in_vecs[i].data(),
                            slab.data() + static_cast<std::size_t>(sc.node) * sb + static_cast<std::size_t>(sc.off),
                            static_cast<std::size_t>(sc.len));
                in_ro[i] = lynx_ro_t{in_vecs[i].data(), static_cast<std::size_t>(sc.len)};
            }
            std::vector<std::vector<uint8_t>> out_vecs(si2.output_count);
            std::vector<lynx_rw_t> out_rw(si2.output_count);
            for (std::size_t o = 0u; o < si2.output_count; ++o) {
                const std::size_t olen = static_cast<std::size_t>(si2.outputs[o].len);
                out_vecs[o].assign(olen, 0u);
                out_rw[o] = lynx_rw_t{out_vecs[o].data(), olen};
            }
            lynx_need_t need{};
            REQ_RC(lynx_requirements(plan, LYNX_OP_REPAIR, s2, nullptr, 2u, 0u, &need), LYNX_SUCCESS, "rebind req");
            lynx::Workspace xws;
            REQ(ensure_ws(xws, need.workspace_bytes), "rebind ws");
            DiagMtPool pool{2u};
            lynx_exec_t rex = lynx::exec(xws.borrow(), 2u, &DiagMtPool::run, &pool.workers);
            lynx_in_t rin{};
            rin.space = LYNX_SOURCE_SLOTS;
            rin.buffers = in_ro.data();
            rin.count = in_ro.size();
            rin.binding = &si2.binding_hash;
            lynx_out_t rout{};
            rout.buffers = out_rw.data();
            rout.count = out_rw.size();
            REQ_RC(lynx_repair_from_slices(plan, s2, &rin, &rout, &rex), LYNX_SUCCESS, "rebind burst repair");
            for (std::size_t o = 0u; o < si2.output_count; ++o) {
                const auto& sp = si2.outputs[o];
                REQ(std::memcmp(out_vecs[o].data(),
                                slab.data() + static_cast<std::size_t>(sp.node) * sb + static_cast<std::size_t>(sp.off),
                                static_cast<std::size_t>(sp.len)) == 0,
                    "rebind stitched burst output bit-exact");
            }
            lynx_schedule_destroy(s2);
            lynx_schedule_destroy(s1);
        }
        lynx_plan_destroy(plan);
    }

    // 4. S = 1 MiB (N = 256, L = 16): MAXIMAL 51/256 (19.92% = 15.94 MiB across all 80 drives!) in 1T & 8T
    //    + wrap-around burst + mixed 4-whole-disk + 35/256 common-sector burst + 52/256 rejection
    {
        const std::size_t sb = 1048576u;
        const lynx_config_t cfg = lynx::wide16_diagonal(sb);
        lynx_plan_t* plan = nullptr;
        REQ_RC(lynx_plan_create(&cfg, LYNX_ISA_AUTO, &plan), LYNX_SUCCESS, "1MiB diag plan");
        std::vector<uint8_t> slab(80u * sb);
        fill_pattern(slab, 0x1048576ULL);
        std::vector<const void*> dptrs(64u);
        std::vector<void*> pptrs(16u);
        for (uint32_t i = 0u; i < 64u; ++i) dptrs[i] = slab.data() + i * sb;
        for (uint32_t j = 0u; j < 16u; ++j) pptrs[j] = slab.data() + (64u + j) * sb;
        lynx_need_t eneed{};
        REQ_RC(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 0u, &eneed), LYNX_SUCCESS, "1MiB encode req");
        lynx::Workspace ews;
        REQ(ensure_ws(ews, eneed.workspace_bytes), "1MiB encode ws");
        REQ_RC(lynx_encode_shards(plan, dptrs.data(), pptrs.data(), ews.data(), ews.size(), nullptr),
               LYNX_SUCCESS, "1MiB diag encode_shards");

        // 51/256 interior burst [20..71) across all 80 drives (1T and 8T) -> <= 2 extents/disk
        {
            std::vector<uint8_t> er51(256u, 0u);
            for (uint32_t ps = 20u; ps < 71u; ++ps) er51[ps] = 1u;
            auto res51 = make_common_survivor_ranges(256u, er51);
            if (!run_diag_burst_case(plan, slab, sb, all80, all80, res51, 1u, false, false, false, false, 2u)) {
                lynx_plan_destroy(plan);
                return false;
            }
            if (!run_diag_burst_case(plan, slab, sb, all80, all80, res51, 8u, false, false, false, false, 2u)) {
                lynx_plan_destroy(plan);
                return false;
            }
        }

        // 51/256 circular wrap-around burst [230..256) U [0..25) across all 80 drives -> 1 extent/disk!
        {
            std::vector<uint8_t> er_wrap(256u, 0u);
            for (uint32_t k = 0u; k < 51u; ++k) er_wrap[(230u + k) % 256u] = 1u;
            auto res_wrap = make_common_survivor_ranges(256u, er_wrap);
            if (!run_diag_burst_case(plan, slab, sb, all80, data64, res_wrap, 4u, false, false, false, false, 1u)) {
                lynx_plan_destroy(plan);
                return false;
            }
        }

        // Asymmetric + common burst: bank 1 (16 drives 0..15) loses 50% of disk [0..128) + all 80 drives lose [32..64) (16/16 diagonals)!
        {
            std::vector<lynx_range_t> res_mix;
            for (uint32_t nd = 0u; nd < 80u; ++nd) {
                if (nd < 16u) {
                    res_mix.push_back(lynx_range_t{nd, LYNX_STORED, 128ULL * 4096ULL, 128ULL * 4096ULL});
                } else {
                    res_mix.push_back(lynx_range_t{nd, LYNX_STORED, 0u, 32ULL * 4096ULL});
                    res_mix.push_back(lynx_range_t{nd, LYNX_STORED, 64ULL * 4096ULL, (256ULL - 64ULL) * 4096ULL});
                }
            }
            if (!run_diag_burst_case(plan, slab, sb, all80, all80, res_mix, 4u, false, false, false, false, 2u)) {
                lynx_plan_destroy(plan);
                return false;
            }
        }

        // Over-capacity: 52/256 common sectors -> LYNX_UNCORRECTABLE
        {
            std::vector<uint8_t> er52(256u, 0u);
            for (uint32_t ps = 20u; ps < 72u; ++ps) er52[ps] = 1u;
            auto res52 = make_common_survivor_ranges(256u, er52);
            lynx_repair_request_t req{};
            req.unavailable = all80;
            req.wanted      = all80;
            lynx_io_policy_t io{};
            io.policy         = LYNX_IO_DEVICE;
            io.sector_bytes   = 4096u;
            io.resident       = res52.data();
            io.resident_count = res52.size();
            lynx_schedule_t* bad_sched = nullptr;
            REQ_RC(lynx_schedule_create(plan, &req, &io, &bad_sched), LYNX_UNCORRECTABLE,
                   "52/256 common sectors rejected as LYNX_UNCORRECTABLE");
        }
        lynx_plan_destroy(plan);
    }

    // 5. S = 4 MiB (N = 1024, L = 64): MAXIMAL 204/1024 (63.75 MiB erased across all 80 drives!) in 8T
    {
        const std::size_t sb = 4194304u;
        const lynx_config_t cfg = lynx::wide16_diagonal(sb);
        lynx_plan_t* plan = nullptr;
        REQ_RC(lynx_plan_create(&cfg, LYNX_ISA_AUTO, &plan), LYNX_SUCCESS, "4MiB diag plan");
        std::vector<uint8_t> slab(80u * sb);
        fill_pattern(slab, 0x4194304ULL);
        std::vector<const void*> dptrs(64u);
        std::vector<void*> pptrs(16u);
        for (uint32_t i = 0u; i < 64u; ++i) dptrs[i] = slab.data() + i * sb;
        for (uint32_t j = 0u; j < 16u; ++j) pptrs[j] = slab.data() + (64u + j) * sb;
        lynx_need_t eneed{};
        REQ_RC(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 0u, &eneed), LYNX_SUCCESS, "4MiB encode req");
        lynx::Workspace ews;
        REQ(ensure_ws(ews, eneed.workspace_bytes), "4MiB encode ws");
        REQ_RC(lynx_encode_shards(plan, dptrs.data(), pptrs.data(), ews.data(), ews.size(), nullptr),
               LYNX_SUCCESS, "4MiB diag encode_shards");

        std::vector<uint8_t> er204(1024u, 0u);
        for (uint32_t ps = 100u; ps < 304u; ++ps) er204[ps] = 1u;
        auto res204 = make_common_survivor_ranges(1024u, er204);
        if (!run_diag_burst_case(plan, slab, sb, all80, data64, res204, 8u, false, false, false, false, 2u)) {
            lynx_plan_destroy(plan);
            return false;
        }
        lynx_plan_destroy(plan);
    }

    return true;
}

bool test_r4_mrlrc_fused_cost_and_direct_solver() {
    lynx::ParallelExecutor pool;
    REQ_RC(lynx::ParallelExecutor::create(4u, pool), LYNX_SUCCESS, "create 4T pool");

    /* 1. >18-node MR-LRC fused 16-bit encode bit-exact parity vs SCALAR across 1T & 4T
     *    including 1408 B, 4 KiB, 4160 B (256 B + 64 B tail), 16 KiB (2 KiB 4T tiles), 64 KiB, 1 MiB. */
    struct Geom { uint32_t k, l, r; };
    const Geom geoms[] = {{14u, 2u, 4u}, {16u, 2u, 4u}, {24u, 3u, 4u}, {32u, 4u, 4u}, {48u, 6u, 4u}};
    const std::size_t sizes[] = {1408u, 4096u, 4160u, 16384u, 65536u, 1048576u};
    for (const auto& g : geoms) {
        const uint32_t n = g.k + g.l + g.r;
        const uint32_t p = g.l + g.r;
        for (const std::size_t sb : sizes) {
            if (g.k >= 32u && sb == 1048576u && g.k != 32u) continue;
            const auto cfg = lynx::lrc(LYNX_PROFILE_LRC_MR_SUMRANK, g.k, g.l, g.r, sb);
            lynx_plan_t* p_auto   = nullptr;
            lynx_plan_t* p_scalar = nullptr;
            REQ_RC(lynx_plan_create(&cfg, LYNX_ISA_AUTO, &p_auto), LYNX_SUCCESS, "lrc auto plan");
            REQ_RC(lynx_plan_create(&cfg, LYNX_ISA_SCALAR, &p_scalar), LYNX_SUCCESS, "lrc scalar plan");

            std::vector<std::vector<uint8_t>> data_bufs(g.k, std::vector<uint8_t>(sb));
            std::vector<const void*> data_ptrs(g.k);
            for (uint32_t d = 0u; d < g.k; ++d) {
                fill_pattern(data_bufs[d], 0x51A00ULL + g.k * 101ULL + sb + d * 17ULL);
                data_ptrs[d] = data_bufs[d].data();
            }
            std::vector<std::vector<uint8_t>> ref_par(p, std::vector<uint8_t>(sb, 0u));
            std::vector<void*> ref_ptrs(p);
            for (uint32_t j = 0u; j < p; ++j) ref_ptrs[j] = ref_par[j].data();

            lynx_need_t n_sc{}, n_1t{}, n_4t{};
            REQ_RC(lynx_requirements(p_scalar, LYNX_OP_ENCODE, nullptr, nullptr, 1u, n, &n_sc), LYNX_SUCCESS, "sc req");
            REQ_RC(lynx_requirements(p_auto,   LYNX_OP_ENCODE, nullptr, nullptr, 1u, n, &n_1t), LYNX_SUCCESS, "1t req");
            REQ_RC(lynx_requirements(p_auto,   LYNX_OP_ENCODE, nullptr, nullptr, 4u, n, &n_4t), LYNX_SUCCESS, "4t req");
            lynx::Workspace ws_sc, ws_1t, ws_4t;
            REQ_RC(ws_sc.allocate(n_sc.workspace_bytes), LYNX_SUCCESS, "ws_sc");
            REQ_RC(ws_1t.allocate(n_1t.workspace_bytes), LYNX_SUCCESS, "ws_1t");
            REQ_RC(ws_4t.allocate(n_4t.workspace_bytes), LYNX_SUCCESS, "ws_4t");

            REQ_RC(lynx_encode_shards(p_scalar, data_ptrs.data(), ref_ptrs.data(), ws_sc.data(), ws_sc.size(), nullptr),
                   LYNX_SUCCESS, "scalar encode");

            std::vector<std::vector<uint8_t>> got_1t(p, std::vector<uint8_t>(sb, 0xCCu));
            std::vector<std::vector<uint8_t>> got_4t(p, std::vector<uint8_t>(sb, 0xDDu));
            std::vector<void*> ptrs_1t(p), ptrs_4t(p);
            for (uint32_t j = 0u; j < p; ++j) {
                ptrs_1t[j] = got_1t[j].data();
                ptrs_4t[j] = got_4t[j].data();
            }
            REQ_RC(lynx_encode_shards(p_auto, data_ptrs.data(), ptrs_1t.data(), ws_1t.data(), ws_1t.size(), nullptr),
                   LYNX_SUCCESS, "auto 1T encode");
            const auto ex4 = pool.exec();
            REQ_RC(lynx_encode_shards(p_auto, data_ptrs.data(), ptrs_4t.data(), ws_4t.data(), ws_4t.size(), &ex4),
                   LYNX_SUCCESS, "auto 4T encode");

            for (uint32_t j = 0u; j < p; ++j) {
                REQ(got_1t[j] == ref_par[j], "1T fused >18-node encode matches SCALAR");
                REQ(got_4t[j] == ref_par[j], "4T fused >18-node encode matches SCALAR");
            }
            lynx_plan_destroy(p_scalar);
            lynx_plan_destroy(p_auto);
        }
    }

    /* 2. Two-Candidate Cost-Aware MR-LRC Helper Selector (LYNX_MIN_COST, max_helpers, LYNX_LOCAL_GROUP)
     *    + Direct Requested-Row Target Solver (1..8 losses, W=1..3, 1T & 4T, SHA-256 VTC, split rebind). */
    {
        constexpr std::size_t sb = 65536u;
        constexpr uint32_t k = 32u, l = 4u, r = 4u, n = 40u;
        lynx::Plan plan;
        REQ_RC(plan.create(lynx::lrc(LYNX_PROFILE_LRC_MR_SUMRANK, k, l, r, sb)), LYNX_SUCCESS, "32+4+4 plan");

        std::vector<std::vector<uint8_t>> shards(n, std::vector<uint8_t>(sb));
        std::array<const void*, k> data_ptrs{};
        std::array<void*, l + r>   par_ptrs{};
        for (uint32_t i = 0u; i < k; ++i) {
            fill_pattern(shards[i], 0x99320ULL + i * 43ULL);
            data_ptrs[i] = shards[i].data();
        }
        for (uint32_t j = 0u; j < l + r; ++j) par_ptrs[j] = shards[k + j].data();

        lynx_need_t eneed{};
        lynx::Workspace ews;
        REQ_RC(lynx::requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, n, eneed), LYNX_SUCCESS, "32+4+4 enc req");
        REQ_RC(ews.allocate(eneed.workspace_bytes), LYNX_SUCCESS, "32+4+4 enc ws");
        REQ_RC(lynx_encode_shards(plan.get(), data_ptrs.data(), par_ptrs.data(), ews.data(), ews.size(), nullptr),
               LYNX_SUCCESS, "32+4+4 encode");

        /* 2a. 1-loss {0} with 4 WAN nodes {1,2,3,4} in Group 0 (price 22900 vs 250). */
        std::array<lynx_cost_t, n> costs{};
        for (uint32_t i = 0u; i < n; ++i) {
            costs[i] = lynx_cost_t{};
            costs[i].price = (i >= 1u && i <= 4u) ? 22900ULL : 250ULL;
        }
        lynx_io_policy_t io_cost{};
        io_cost.policy             = LYNX_OBJECT;
        io_cost.helper_price       = costs.data();
        io_cost.helper_price_count = costs.size();

        lynx_repair_request_t req1{};
        req1.method      = LYNX_REPAIR_AUTO;
        req1.objective   = LYNX_MIN_COST;
        req1.unavailable = make_mask(std::array<uint32_t, 1>{0u});
        req1.wanted      = req1.unavailable;

        lynx::Schedule sched_cost;
        REQ_RC(sched_cost.create(plan, req1, &io_cost), LYNX_SUCCESS, "cost-aware 1-loss schedule");
        lynx_schedule_info_t info_cost{};
        REQ_RC(sched_cost.info(info_cost), LYNX_SUCCESS, "cost-aware info");
        REQ(info_cost.helper_count == 32u && info_cost.method == LYNX_SINGLE, "cost-aware switches to 32 cheap helpers");
        for (uint32_t wan = 1u; wan <= 4u; ++wan) {
            REQ(!mask_has(info_cost.helpers, wan), "all 4 WAN nodes avoided");
        }

        auto run_and_verify = [&](const lynx::Schedule& sc, const lynx_schedule_info_t& inf,
                                  uint32_t workers, bool check_sha256) -> bool {
            std::vector<lynx_ro_t> srcs(inf.source_count);
            for (std::size_t i = 0u; i < inf.source_count; ++i) {
                const auto& s = inf.sources[i];
                REQ(!mask_has(inf.helpers, s.node) == false, "source is in helpers mask");
                srcs[i] = {shards[s.node].data() + static_cast<std::size_t>(s.off), static_cast<std::size_t>(s.len)};
            }
            std::vector<std::vector<uint8_t>> out_bufs(inf.output_count, std::vector<uint8_t>(sb, 0xCCu));
            std::vector<lynx_rw_t> outs(inf.output_count);
            for (std::size_t i = 0u; i < inf.output_count; ++i) outs[i] = {out_bufs[i].data(), sb};

            lynx_need_t rneed{};
            REQ_RC(lynx::requirements(plan, LYNX_OP_REPAIR, &sc, nullptr, workers,
                                      srcs.size() + outs.size(), rneed), LYNX_SUCCESS, "repair req");
            lynx::Workspace rws;
            REQ_RC(rws.allocate(rneed.workspace_bytes), LYNX_SUCCESS, "repair ws");
            const lynx_exec_t rex = (workers > 1u) ? pool.exec(rws.borrow()) : lynx::exec(rws.borrow());
            REQ_RC(sc.repair_into(plan, lynx::inputs(srcs, {}, &inf.binding_hash),
                                  lynx::outputs(outs), rex), LYNX_SUCCESS, "execute repair");
            for (std::size_t i = 0u; i < inf.output_count; ++i) {
                REQ(out_bufs[i] == shards[inf.output_nodes[i]], "reconstructed target bit-exact");
            }

            if (check_sha256) {
                lynx_need_t dneed{};
                REQ_RC(lynx::requirements(plan, LYNX_OP_DIGEST, nullptr, nullptr, 1u, 1u, dneed), LYNX_SUCCESS, "dig req");
                lynx::Workspace dws;
                REQ_RC(dws.allocate(dneed.workspace_bytes), LYNX_SUCCESS, "dig ws");
                std::vector<lynx_leaf_t> manifest(inf.exact_count + inf.output_count);
                for (std::size_t i = 0u; i < inf.exact_count; ++i) {
                    const auto& er = inf.exact[i];
                    std::array<lynx_ro_t, 1> eb{{{shards[er.node].data() + static_cast<std::size_t>(er.off),
                                                  static_cast<std::size_t>(er.len)}}};
                    manifest[i].generation = 9u;
                    REQ_RC(lynx::digest(plan, lynx::inputs(eb), 314u, 9u, &er, manifest[i].digest,
                                        lynx::exec(dws.borrow())), LYNX_SUCCESS, "helper sha256");
                }
                for (std::size_t i = 0u; i < inf.output_count; ++i) {
                    const auto& orng = inf.outputs[i];
                    std::array<lynx_ro_t, 1> ob{{{shards[orng.node].data(), sb}}};
                    manifest[inf.exact_count + i].generation = 9u;
                    REQ_RC(lynx::digest(plan, lynx::inputs(ob), 314u, 9u, &orng,
                                        manifest[inf.exact_count + i].digest,
                                        lynx::exec(dws.borrow())), LYNX_SUCCESS, "target sha256");
                }
                lynx_integrity_t auth{};
                auth.scheme     = LYNX_HELPER_AND_TARGET_SHA256;
                auth.stripe_id  = 314u;
                auth.generation = 9u;
                auth.leaves     = manifest.data();
                auth.leaf_count = manifest.size();

                lynx_need_t aneed{};
                REQ_RC(lynx::requirements(plan, LYNX_OP_REPAIR, &sc, nullptr, workers,
                                          srcs.size() + outs.size(), aneed), LYNX_SUCCESS, "auth repair req");
                lynx::Workspace aws;
                REQ_RC(aws.allocate(aneed.workspace_bytes), LYNX_SUCCESS, "auth repair ws");
                for (auto& b : out_bufs) std::fill(b.begin(), b.end(), 0xEEu);
                lynx_exec_t aex = (workers > 1u) ? pool.exec(aws.borrow()) : lynx::exec(aws.borrow());
                aex.auth = &auth;
                REQ_RC(sc.repair_into(plan, lynx::inputs(srcs, {}, &inf.binding_hash),
                                      lynx::outputs(outs), aex), LYNX_SUCCESS, "auth repair pass");
                for (std::size_t i = 0u; i < inf.output_count; ++i) {
                    REQ(out_bufs[i] == shards[inf.output_nodes[i]], "auth target bit-exact");
                }

                /* Flip 1 bit in target leaf digest -> LYNX_INTEGRITY_FAILURE & zero output mutation! */
                for (auto& b : out_bufs) std::fill(b.begin(), b.end(), 0x5Au);
                const auto snap = out_bufs;
                manifest.back().digest.bytes[0] ^= 0x01u;
                REQ_RC(sc.repair_into(plan, lynx::inputs(srcs, {}, &inf.binding_hash),
                                      lynx::outputs(outs), aex), LYNX_INTEGRITY_FAILURE, "reject bad target sha256");
                REQ(out_bufs == snap, "zero output mutation on target sha256 failure");
                manifest.back().digest.bytes[0] ^= 0x01u;

                /* Flip 1 bit in helper leaf digest -> LYNX_INTEGRITY_FAILURE & zero output mutation! */
                manifest.front().digest.bytes[0] ^= 0x01u;
                REQ_RC(sc.repair_into(plan, lynx::inputs(srcs, {}, &inf.binding_hash),
                                      lynx::outputs(outs), aex), LYNX_INTEGRITY_FAILURE, "reject bad helper sha256");
                REQ(out_bufs == snap, "zero output mutation on helper sha256 failure");
            }
            return true;
        };

        if (!run_and_verify(sched_cost, info_cost, 1u, true)) return false;
        if (!run_and_verify(sched_cost, info_cost, 4u, false)) return false;

        /* max_helpers = 10 & explicit LYNX_LOCAL_GROUP both keep the 8-helper local group. */
        lynx_repair_request_t req_cap = req1;
        req_cap.max_helpers = 10u;
        lynx::Schedule sched_cap;
        REQ_RC(sched_cap.create(plan, req_cap, &io_cost), LYNX_SUCCESS, "max_helpers=10 keeps local group");
        lynx_schedule_info_t info_cap{};
        REQ_RC(sched_cap.info(info_cap), LYNX_SUCCESS, "cap info");
        REQ(info_cap.helper_count == 8u && info_cap.method == LYNX_LOCAL_GROUP, "max_helpers=10 -> 8 local helpers");

        lynx_repair_request_t req_loc = req1;
        req_loc.method = LYNX_LOCAL_GROUP;
        lynx::Schedule sched_loc;
        REQ_RC(sched_loc.create(plan, req_loc, &io_cost), LYNX_SUCCESS, "explicit LYNX_LOCAL_GROUP");
        lynx_schedule_info_t info_loc{};
        REQ_RC(sched_loc.info(info_loc), LYNX_SUCCESS, "loc info");
        REQ(info_loc.helper_count == 8u && info_loc.method == LYNX_LOCAL_GROUP, "LYNX_LOCAL_GROUP -> 8 helpers");

        /* 2b. 8-loss global repair {0,1,8,9,16,17,24,25} with W={0} (1 target), W={0,1} (same-group row1+XOR),
         *     and W={0,8,16} (3 cross-group targets), verifying reduced workspace & 1T/4T + SHA-256 VTC! */
        const std::array<uint32_t, 8> unav8{0u, 1u, 8u, 9u, 16u, 17u, 24u, 25u};
        lynx_repair_request_t req8_all{};
        req8_all.unavailable = make_mask(unav8);
        req8_all.wanted      = req8_all.unavailable;
        lynx::Schedule sched8_all;
        REQ_RC(sched8_all.create(plan, req8_all), LYNX_SUCCESS, "8-loss W=8 schedule");
        lynx_need_t need8_all{};
        REQ_RC(lynx::requirements(plan, LYNX_OP_REPAIR, &sched8_all, nullptr, 1u, 40u, need8_all),
               LYNX_SUCCESS, "8-loss W=8 req");

        /* W = {0} (1 target out of 8 losses) */
        lynx_repair_request_t req8_w1{};
        req8_w1.unavailable = make_mask(unav8);
        req8_w1.wanted      = make_mask(std::array<uint32_t, 1>{0u});
        lynx::Schedule sched8_w1;
        REQ_RC(sched8_w1.create(plan, req8_w1), LYNX_SUCCESS, "8-loss W=1 schedule");
        lynx_schedule_info_t info8_w1{};
        REQ_RC(sched8_w1.info(info8_w1), LYNX_SUCCESS, "8-loss W=1 info");
        REQ(info8_w1.output_count == 1u && info8_w1.helper_count == 32u, "8-loss W=1 outputs=1 helpers=32");
        lynx_need_t need8_w1{};
        REQ_RC(lynx::requirements(plan, LYNX_OP_REPAIR, &sched8_w1, nullptr, 1u, 33u, need8_w1),
               LYNX_SUCCESS, "8-loss W=1 req");
        REQ(need8_w1.workspace_bytes + 7u * sb <= need8_all.workspace_bytes,
            "8-loss W=1 eliminates 7 full-shard discard buffers");
        if (!run_and_verify(sched8_w1, info8_w1, 1u, true)) return false;
        if (!run_and_verify(sched8_w1, info8_w1, 4u, true)) return false;

        /* Rebind 8-loss W=1 onto 4 KiB max_transfer=16384 split device policy -> verifies stitching fallback too! */
        auto split_regs = device_regions(n, sb, 16384u);
        lynx_io_policy_t split_io{};
        split_io.policy       = LYNX_IO_DEVICE;
        split_io.sector_bytes = 4096u;
        split_io.regions      = split_regs.data();
        split_io.region_count = split_regs.size();
        lynx_repair_sizes_t rbsz{};
        REQ_RC(lynx_rebind_sizes(plan.get(), sched8_w1.get(), &split_io, &rbsz), LYNX_SUCCESS, "rebind sizes");
        lynx::Workspace rbst, rbsc;
        REQ_RC(rbst.allocate(rbsz.storage_bytes), LYNX_SUCCESS, "rebind storage");
        REQ_RC(rbsc.allocate(rbsz.scratch_bytes), LYNX_SUCCESS, "rebind scratch");
        lynx::Schedule sched8_split;
        REQ_RC(sched8_split.rebind(plan, sched8_w1, &split_io, rbst.borrow(), rbsc.borrow()),
               LYNX_SUCCESS, "rebind split");
        lynx_schedule_info_t info8_split{};
        REQ_RC(sched8_split.info(info8_split), LYNX_SUCCESS, "split info");
        REQ(info8_split.source_count == 32u * 4u, "32 helpers * 4 chunks");
        if (!run_and_verify(sched8_split, info8_split, 1u, true)) return false;
        if (!run_and_verify(sched8_split, info8_split, 4u, false)) return false;

        /* W = {0, 1} (same-group 2 targets -> exercises row1 + binary XOR diff fastpath!) */
        lynx_repair_request_t req8_w2_same{};
        req8_w2_same.unavailable = make_mask(unav8);
        req8_w2_same.wanted      = make_mask(std::array<uint32_t, 2>{0u, 1u});
        lynx::Schedule sched8_w2s;
        REQ_RC(sched8_w2s.create(plan, req8_w2_same), LYNX_SUCCESS, "8-loss W={0,1} schedule");
        lynx_schedule_info_t info8_w2s{};
        REQ_RC(sched8_w2s.info(info8_w2s), LYNX_SUCCESS, "8-loss W={0,1} info");
        if (!run_and_verify(sched8_w2s, info8_w2s, 1u, true)) return false;
        if (!run_and_verify(sched8_w2s, info8_w2s, 4u, true)) return false;

        /* W = {0, 8, 16} (3 cross-group targets -> exercises multi-row LRC_PREP_SUBSET_ROWS!) */
        lynx_repair_request_t req8_w3{};
        req8_w3.unavailable = make_mask(unav8);
        req8_w3.wanted      = make_mask(std::array<uint32_t, 3>{0u, 8u, 16u});
        lynx::Schedule sched8_w3;
        REQ_RC(sched8_w3.create(plan, req8_w3), LYNX_SUCCESS, "8-loss W={0,8,16} schedule");
        lynx_schedule_info_t info8_w3{};
        REQ_RC(sched8_w3.info(info8_w3), LYNX_SUCCESS, "8-loss W={0,8,16} info");
        if (!run_and_verify(sched8_w3, info8_w3, 1u, true)) return false;
        if (!run_and_verify(sched8_w3, info8_w3, 4u, true)) return false;
    }

    /* 3. GF(2^8) MR-LRC Profile 311 (20+2+3) cost-aware & W=1..2 direct requested-row solver parity. */
    {
        constexpr std::size_t sb = 16384u;
        lynx::Plan p311;
        REQ_RC(p311.create(lynx::lrc(LYNX_PROFILE_LRC_MR2_GF8, 20u, 2u, 3u, sb)), LYNX_SUCCESS, "311 20+2+3 plan");
        std::vector<std::vector<uint8_t>> shards(25u, std::vector<uint8_t>(sb));
        std::array<const void*, 20> dptrs{};
        std::array<void*, 5> pptrs{};
        for (uint32_t i = 0u; i < 20u; ++i) {
            fill_pattern(shards[i], 0x31100ULL + i * 19ULL);
            dptrs[i] = shards[i].data();
        }
        for (uint32_t j = 0u; j < 5u; ++j) pptrs[j] = shards[20u + j].data();
        lynx_need_t en{};
        lynx::Workspace ews;
        REQ_RC(lynx::requirements(p311, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 25u, en), LYNX_SUCCESS, "311 enc req");
        REQ_RC(ews.allocate(en.workspace_bytes), LYNX_SUCCESS, "311 enc ws");
        REQ_RC(lynx_encode_shards(p311.get(), dptrs.data(), pptrs.data(), ews.data(), ews.size(), nullptr),
               LYNX_SUCCESS, "311 encode");

        std::array<lynx_cost_t, 25> costs{};
        for (uint32_t i = 0u; i < 25u; ++i) {
            costs[i] = lynx_cost_t{};
            costs[i].price = (i == 1u || i == 2u || i == 3u) ? 50000ULL : 100ULL;
        }
        lynx_io_policy_t io{};
        io.policy             = LYNX_OBJECT;
        io.helper_price       = costs.data();
        io.helper_price_count = costs.size();

        lynx_repair_request_t req{};
        req.objective   = LYNX_MIN_COST;
        req.unavailable = make_mask(std::array<uint32_t, 2>{0u, 10u});
        req.wanted      = make_mask(std::array<uint32_t, 1>{0u});
        lynx::Schedule sc;
        REQ_RC(sc.create(p311, req, &io), LYNX_SUCCESS, "311 cost-aware W=1");
        lynx_schedule_info_t inf{};
        REQ_RC(sc.info(inf), LYNX_SUCCESS, "311 info");
        REQ(!mask_has(inf.helpers, 1u) && !mask_has(inf.helpers, 2u) && !mask_has(inf.helpers, 3u),
            "311 avoids all 3 expensive nodes in Group 0 while cancelling unavailable node 10");
        std::vector<lynx_ro_t> srcs(inf.source_count);
        for (std::size_t i = 0u; i < inf.source_count; ++i) {
            srcs[i] = {shards[inf.sources[i].node].data(), sb};
        }
        std::vector<uint8_t> out0(sb, 0x77u);
        std::array<lynx_rw_t, 1> outs{{{out0.data(), sb}}};
        lynx_need_t rn{};
        lynx::Workspace rws;
        REQ_RC(lynx::requirements(p311, LYNX_OP_REPAIR, &sc, nullptr, 4u, srcs.size() + 1u, rn), LYNX_SUCCESS, "311 rep req");
        REQ_RC(rws.allocate(rn.workspace_bytes), LYNX_SUCCESS, "311 rep ws");
        REQ_RC(sc.repair_into(p311, lynx::inputs(srcs, {}, &inf.binding_hash),
                              lynx::outputs(outs), pool.exec(rws.borrow())), LYNX_SUCCESS, "311 4T repair");
        REQ(out0 == shards[0u], "311 bit-exact");
    }

    return true;
}

bool test_r5_cpp20_parity_wrappers() {
    {
        /* C++20 parity wrappers: round_shard_bytes, recommend_profile(2-arg), plane_info,
         * repair_sizes, rebind_sizes, encode_shards, verify_shards, recover_erasures, correct_errors. */
        lynx_config_t req = lynx::clay4(10u, 4096u);
        req.profile = LYNX_PROFILE_AUTO;
        lynx_config_t rec{};
        REQ_RC(lynx::recommend_profile(req, rec), LYNX_SUCCESS, "cpp20 recommend_profile 2-arg");
        REQ(rec.profile == LYNX_PROFILE_CLAY_SHARED16, "cpp20 recommended 101");
        uint64_t rounded = 0u;
        REQ_RC(lynx::round_shard_bytes(rec, 3000u, rounded), LYNX_SUCCESS, "cpp20 round_shard_bytes");
        REQ(rounded == 3072u, "cpp20 rounded 3072");

        lynx_config_t lrc_cfg = lynx::lrc(LYNX_PROFILE_LRC_MR2_GF8, 8u, 2u, 3u, 4096u);
        lynx::Plan pl;
        REQ_RC(pl.create(lrc_cfg), LYNX_SUCCESS, "cpp20 plan create");
        lynx_plane_extent_t pext{};
        REQ_RC(lynx::plane_info(pl, 0u, 0u, pext), LYNX_SUCCESS, "cpp20 plane_info");
        REQ(pext.length == 4096u, "cpp20 plane_info length");

        lynx_repair_request_t rreq{};
        rreq.unavailable = make_mask(std::array<uint32_t, 1>{0u});
        rreq.wanted      = make_mask(std::array<uint32_t, 1>{0u});
        lynx_repair_sizes_t rsz{}, rbsz{};
        REQ_RC(lynx::repair_sizes(pl, rreq, nullptr, rsz), LYNX_SUCCESS, "cpp20 repair_sizes");
        REQ(rsz.storage_bytes > 0u, "cpp20 repair_sizes storage");
        lynx::Schedule sc;
        REQ_RC(sc.create(pl, rreq), LYNX_SUCCESS, "cpp20 schedule create");
        lynx_io_policy_t dev_io{};
        dev_io.policy = LYNX_IO_DEVICE;
        dev_io.sector_bytes = 4096u;
        REQ_RC(lynx::rebind_sizes(pl, sc, &dev_io, rbsz), LYNX_SUCCESS, "cpp20 rebind_sizes");
        REQ(rbsz.storage_bytes > 0u, "cpp20 rebind_sizes storage");

        std::vector<std::vector<uint8_t>> bufs(13u, std::vector<uint8_t>(4096u));
        for (uint32_t i = 0u; i < 8u; ++i) {
            for (std::size_t b = 0u; b < 4096u; ++b) {
                bufs[i][b] = static_cast<uint8_t>((i * 41u + b * 17u) & 0xFFu);
            }
        }
        std::array<const void*, 8> dptrs{};
        std::array<void*, 5> pptrs{};
        std::array<const void*, 13> all_ro{};
        std::array<void*, 13> all_rw{};
        for (std::size_t i = 0u; i < 8u; ++i) dptrs[i] = bufs[i].data();
        for (std::size_t i = 0u; i < 5u; ++i) pptrs[i] = bufs[8u + i].data();
        for (std::size_t i = 0u; i < 13u; ++i) {
            all_ro[i] = bufs[i].data();
            all_rw[i] = bufs[i].data();
        }
        lynx_need_t need{};
        lynx_ec_request_t ec{};
        ec.mode = LYNX_EC_BOUNDED_DISTANCE;
        ec.error_budget = 1u;
        REQ_RC(lynx::requirements(pl, LYNX_OP_CORRECT, nullptr, &ec, 1u, 13u, need), LYNX_SUCCESS, "cpp20 reqs");
        lynx::Workspace ws;
        REQ_RC(ws.allocate(need.workspace_bytes + 65536u), LYNX_SUCCESS, "cpp20 ws alloc");
        const auto x = lynx::exec(ws.borrow());
        REQ_RC(lynx::encode_shards(pl, dptrs, pptrs, x), LYNX_SUCCESS, "cpp20 encode_shards");
        REQ_RC(lynx::verify_shards(pl, all_ro, x), LYNX_SUCCESS, "cpp20 verify_shards");

        const auto saved2 = bufs[2];
        std::fill(bufs[2].begin(), bufs[2].end(), 0xEEu);
        const auto er_mask = make_mask(std::array<uint32_t, 1>{2u});
        REQ_RC(lynx::recover_erasures(pl, er_mask, all_rw, x), LYNX_SUCCESS, "cpp20 recover_erasures");
        REQ(bufs[2] == saved2, "cpp20 recover_erasures exact");

        bufs[3][17] ^= 0xA5u;
        lynx_ec_result_t rep{};
        REQ_RC(lynx::correct_errors(pl, ec, all_rw, rep, x), LYNX_SUCCESS, "cpp20 correct_errors");
        REQ(rep.errors == 1u && mask_has(rep.error_nodes, 3u), "cpp20 correct_errors report");
        REQ_RC(lynx::verify_shards(pl, all_ro, x), LYNX_SUCCESS, "cpp20 verify after correct_errors");

        // Wrong (data, parity) split whose sum equals n=13 MUST fail closed with LYNX_INVALID_SIZE!
        std::array<const void*, 9> bad_d9{};
        std::array<void*, 4> bad_p4{};
        std::array<const void*, 7> bad_d7{};
        std::array<void*, 6> bad_p6{};
        for (std::size_t i = 0u; i < 9u; ++i) bad_d9[i] = bufs[i].data();
        for (std::size_t i = 0u; i < 4u; ++i) bad_p4[i] = bufs[9u + i].data();
        for (std::size_t i = 0u; i < 7u; ++i) bad_d7[i] = bufs[i].data();
        for (std::size_t i = 0u; i < 6u; ++i) bad_p6[i] = bufs[7u + i].data();
        REQ_RC(lynx::encode_shards(pl, bad_d9, bad_p4, x), LYNX_INVALID_SIZE, "cpp20 encode_shards 9+4!=8+5");
        REQ_RC(lynx::encode_shards(pl, bad_d7, bad_p6, x), LYNX_INVALID_SIZE, "cpp20 encode_shards 7+6!=8+5");
        REQ_RC(lynx::encode_shards(pl, all_ro, std::span<void* const>{}, x), LYNX_INVALID_SIZE, "cpp20 encode_shards 13+0");
        REQ_RC(lynx::encode_shards(pl, std::span<const void* const>{}, all_rw, x), LYNX_INVALID_SIZE, "cpp20 encode_shards 0+13");
    }
    return true;
}

bool test_r6_adversarial_contracts() {
    // 1. Strict reserved / flags == 0 enforcement across lynx_in_t, lynx_out_t, lynx_exec_t, lynx_integrity_t, lynx_job_t
    const lynx_config_t cfg = lynx::clay4(6u, 4096ULL);
    lynx::Plan pl;
    REQ_RC(pl.create(cfg), LYNX_SUCCESS, "r6 plan create");
    std::vector<std::vector<uint8_t>> bufs(10u, std::vector<uint8_t>(4096u, 0x3Cu));
    std::array<lynx_ro_t, 6> dro{};
    std::array<lynx_rw_t, 4> prw{};
    std::array<lynx_ro_t, 10> nro{};
    std::array<lynx_rw_t, 10> nrw{};
    for (std::size_t i = 0u; i < 6u; ++i) dro[i] = {bufs[i].data(), 4096u};
    for (std::size_t i = 0u; i < 4u; ++i) prw[i] = {bufs[6u + i].data(), 4096u};
    for (std::size_t i = 0u; i < 10u; ++i) {
        nro[i] = {bufs[i].data(), 4096u};
        nrw[i] = {bufs[i].data(), 4096u};
    }
    lynx_need_t need{};
    REQ_RC(lynx::requirements(pl, LYNX_OP_ENCODE, nullptr, nullptr, 1u, 10u, need), LYNX_SUCCESS, "r6 enc reqs");
    lynx::Workspace ws;
    REQ_RC(ws.allocate(need.workspace_bytes + 131072u), LYNX_SUCCESS, "r6 ws alloc");
    lynx_in_t in = lynx::inputs(dro);
    lynx_out_t out = lynx::outputs(prw);
    lynx_exec_t x = lynx::exec(ws.borrow());

    in.reserved = 1u;
    REQ_RC(lynx_encode(pl.get(), &in, &out, &x), LYNX_INVALID_ARGUMENT, "r6 lynx_in_t.reserved != 0");
    in.reserved = 0u;
    out.reserved = 1u;
    REQ_RC(lynx_encode(pl.get(), &in, &out, &x), LYNX_INVALID_ARGUMENT, "r6 lynx_out_t.reserved != 0");
    out.reserved = 0u;
    out.flags = 1u;
    REQ_RC(lynx_encode(pl.get(), &in, &out, &x), LYNX_INVALID_ARGUMENT, "r6 lynx_out_t.flags != 0");
    out.flags = 0u;
    x.reserved = 1u;
    REQ_RC(lynx_encode(pl.get(), &in, &out, &x), LYNX_INVALID_ARGUMENT, "r6 lynx_exec_t.reserved != 0");
    x.reserved = 0u;
    REQ_RC(lynx_encode(pl.get(), &in, &out, &x), LYNX_SUCCESS, "r6 valid encode");

    lynx_hash_t dig{};
    REQ_RC(lynx_digest(pl.get(), &in, 11ULL, 2ULL, nullptr, &dig, &x), LYNX_SUCCESS, "r6 digest");
    lynx_integrity_t auth{1u, LYNX_STRIPE_SHA256, 11ULL, 2ULL, dig, nullptr, 0u};
    lynx_exec_t ax = x;
    ax.auth = &auth;
    lynx_in_t vin = lynx::inputs(nro);
    lynx_out_t vout = lynx::outputs(nrw);
    REQ_RC(lynx_verify(pl.get(), &vin, &ax), LYNX_INVALID_ARGUMENT, "r6 lynx_integrity_t.reserved != 0 verify");
    lynx_ec_request_t ec{LYNX_EC_AUTH_PMDS, 1u, {}};
    lynx_ec_result_t ecrep{};
    REQ_RC(lynx_correct_views(pl.get(), &ec, &vout, &ecrep, &ax), LYNX_INVALID_ARGUMENT, "r6 lynx_integrity_t.reserved != 0 pmds");

    lynx_repair_request_t rreq{};
    rreq.unavailable = make_mask(std::array<uint32_t, 1>{0u});
    rreq.wanted = rreq.unavailable;
    lynx::Schedule sch;
    REQ_RC(sch.create(pl, rreq), LYNX_SUCCESS, "r6 sched create");
    lynx_schedule_info_t sinfo{};
    REQ_RC(sch.info(sinfo), LYNX_SUCCESS, "r6 sched info");
    std::vector<std::vector<uint8_t>> sbufs(sinfo.source_count);
    std::vector<lynx_ro_t> sro(sinfo.source_count);
    for (std::size_t i = 0u; i < sinfo.source_count; ++i) {
        const auto& s = sinfo.sources[i];
        sbufs[i].assign(bufs[s.node].data() + s.off, bufs[s.node].data() + s.off + s.len);
        sro[i] = {sbufs[i].data(), static_cast<std::size_t>(s.len)};
    }
    std::vector<uint8_t> obuf(4096u, 0u);
    lynx_rw_t orw{obuf.data(), 4096u};
    lynx_in_t bin{0u, LYNX_SOURCE_SLOTS, sro.data(), sro.size(), nullptr, 0u, &sinfo.binding_hash};
    lynx_out_t bout{0u, 0u, &orw, 1u, nullptr, 0u};
    lynx_job_t jb{1u, 0u, &bin, &bout, &x};
    const lynx_job_t* jptrs[1] = {&jb};
    LynxResult jst[1] = {LYNX_INTERNAL_ERROR};
    REQ_RC(lynx_repair_batch(pl.get(), sch.get(), jptrs, 1u, jst), LYNX_INVALID_ARGUMENT, "r6 lynx_job_t.reserved != 0");

    // 2. DIAGONAL_MDS unavailable-node resident slice len == 0 and uint64 overflow rejection
    {
        lynx::Plan dpl;
        REQ_RC(dpl.create(lynx::wide16_diagonal(65536ULL)), LYNX_SUCCESS, "r6 diag plan");
        lynx_repair_request_t dreq{};
        dreq.unavailable = make_mask(std::array<uint32_t, 1>{0u});
        dreq.wanted = dreq.unavailable;
        lynx_range_t zero_res{0u, LYNX_STORED, 4096ULL, 0ULL};
        lynx_io_policy_t pol{};
        pol.policy = LYNX_IO_DEVICE;
        pol.sector_bytes = 4096u;
        pol.resident = &zero_res;
        pol.resident_count = 1u;
        lynx_schedule_t* raw_sch = nullptr;
        REQ_RC(lynx_schedule_create(dpl.get(), &dreq, &pol, &raw_sch), LYNX_BAD_SLICE, "r6 diag zero-len resident");
        lynx_range_t ovf_res{0u, LYNX_STORED, UINT64_MAX - 1024ULL, 4096ULL};
        pol.resident = &ovf_res;
        REQ_RC(lynx_schedule_create(dpl.get(), &dreq, &pol, &raw_sch), LYNX_OVERFLOW, "r6 diag overflow resident");
    }

    // 3. Concurrent multi-thread callers sharing a single lynx::ParallelExecutor (TSan + deadlock regression)
    {
        lynx::ParallelExecutor pool;
        REQ_RC(lynx::ParallelExecutor::create(3u, pool), LYNX_SUCCESS, "r6 pool create");
        lynx::Workspace ws_a, ws_b;
        REQ_RC(ws_a.allocate(need.workspace_bytes + 65536u), LYNX_SUCCESS, "r6 ws_a");
        REQ_RC(ws_b.allocate(need.workspace_bytes + 65536u), LYNX_SUCCESS, "r6 ws_b");
        bool ok_a = true, ok_b = true;
        auto worker_fn = [&](lynx::Workspace& w, bool& ok_out) {
            std::vector<std::vector<uint8_t>> local_p(4u, std::vector<uint8_t>(4096u, 0u));
            std::array<lynx_rw_t, 4> lrw{};
            for (std::size_t i = 0u; i < 4u; ++i) lrw[i] = {local_p[i].data(), 4096u};
            lynx_out_t lout = lynx::outputs(lrw);
            const lynx_exec_t lx = pool.exec(w.borrow());
            for (int iter = 0; iter < 24; ++iter) {
                if (lynx_encode(pl.get(), &in, &lout, &lx) != LYNX_SUCCESS) {
                    ok_out = false;
                    return;
                }
                for (std::size_t i = 0u; i < 4u; ++i) {
                    if (local_p[i] != bufs[6u + i]) {
                        ok_out = false;
                        return;
                    }
                }
            }
        };
        std::thread t1(worker_fn, std::ref(ws_a), std::ref(ok_a));
        std::thread t2(worker_fn, std::ref(ws_b), std::ref(ok_b));
        t1.join();
        t2.join();
        REQ(ok_a && ok_b, "r6 concurrent shared ParallelExecutor");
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

    if (!test_v2_planning()) return 7;
    if (!test_v2_targeted_lrc()) return 8;
    if (!test_single_repair_equivalence()) return 9;
    if (!test_direct_workspace_and_ec()) return 10;
    if (!test_unsorted_piece_sweep()) return 11;
    if (!test_repair_recipes()) return 12;
    if (!test_error_supports()) return 13;
    if (!test_one_sided_pieces()) return 14;
    if (!test_executor_worker_counts()) return 15;
    if (!test_tri_audit_isa_and_lrc_bounds()) return 16;
    if (!test_r4_diagonal_mds_burst_e2e()) return 17;
    if (!test_r4_mrlrc_fused_cost_and_direct_solver()) return 18;
    if (!test_r5_cpp20_parity_wrappers()) return 19;
    if (!test_r6_adversarial_contracts()) return 20;
    std::printf("C++20 API passed %llu checks\n", static_cast<unsigned long long>(g_checks));
    return 0;
}
