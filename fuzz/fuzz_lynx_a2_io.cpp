/*
 * fuzz_lynx_a2_io.cpp — Coverage-guided libFuzzer harness for Lynx's physical
 * I/O planner, sector coalescer, region bounds, resident-cache subtraction,
 * rebind_io, range-encode planning, parity-update planning, and scrub planning.
 */
#include <lynx/lynx.h>

#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

struct ByteReader {
    const uint8_t* p;
    std::size_t    rem;

    uint8_t u8() noexcept {
        if (rem == 0u) return 0u;
        const uint8_t v = *p++;
        --rem;
        return v;
    }
    uint16_t u16() noexcept {
        const uint16_t lo = u8();
        const uint16_t hi = u8();
        return static_cast<uint16_t>(lo | static_cast<uint16_t>(hi << 8u));
    }
    uint32_t u32() noexcept {
        const uint32_t b0 = u8();
        const uint32_t b1 = u8();
        const uint32_t b2 = u8();
        const uint32_t b3 = u8();
        return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    }
    uint64_t u64() noexcept {
        const uint64_t lo = u32();
        const uint64_t hi = u32();
        return lo | (hi << 32u);
    }
};

inline void require_true_at(bool cond, int line, const char* expr) noexcept {
    if (!cond) {
        std::fprintf(stderr, "FUZZ REQUIRE_TRUE failed at line %d: %s\n", line, expr);
        std::abort();
    }
}
#define require_true(cond) require_true_at((cond), __LINE__, #cond)

struct PlanPreset {
    LynxCode    fam;
    LynxProfile prof;
    LynxLayout  lay;
    uint32_t    k;
    uint32_t    r;
    uint32_t    l;
    uint64_t    sb;
};

static constexpr PlanPreset kPresets[6] = {
    {LYNX_CODE_CLAY, LYNX_CLAY_SHARED16,             LYNX_SHARED_ROTATE, 10u,  4u, 0u, 65536ULL},
    {LYNX_CODE_CLAY, LYNX_PROFILE_SHARED16_R6,       LYNX_SHARED_ROTATE, 10u,  6u, 0u, 32768ULL},
    {LYNX_CODE_CLAY, LYNX_PROFILE_FLAT64_R6,         LYNX_LAYOUT_LINEAR, 16u,  6u, 0u, 32768ULL},
    {LYNX_CODE_WIDE, LYNX_PROFILE_TRANSPOSE_FLAT_T16,LYNX_LAYOUT_LINEAR, 64u, 16u, 0u, 16384ULL},
    {LYNX_CODE_LRC,  LYNX_LRC_MR_SUMRANK,            LYNX_LAYOUT_LINEAR, 12u,  2u, 2u,  8192ULL},
    {LYNX_CODE_LRC,  LYNX_LRC_CAUCHY_OPT_DIST,       LYNX_LAYOUT_LINEAR, 12u,  2u, 2u,  8192ULL},
};

template <typename PlanFn>
lynx_io_plan_t* try_three_stage_build(PlanFn&& fn, uint8_t fault_flags, void** out_storage) noexcept {
    *out_storage = nullptr;
    lynx_build_t b{};
    b.struct_size = sizeof(b);
    b.mode        = LYNX_BOUND;
    if (fn(&b) != LYNX_SUCCESS) return nullptr;
    if (b.scratch_bytes > (8ULL << 20) || b.storage_bytes > (8ULL << 20)) return nullptr;

    void* scratch = b.scratch_bytes ? lynx_alloc_aligned(b.scratch_bytes) : nullptr;
    if (b.scratch_bytes && scratch == nullptr) return nullptr;
    if (scratch != nullptr) std::memset(scratch, 0xDE, b.scratch_bytes);

    if ((fault_flags & 1u) != 0u && b.scratch_bytes > 0u) {
        lynx_build_t bad = b;
        bad.mode    = LYNX_MEASURE;
        bad.scratch = {scratch, b.scratch_bytes - 1u};
        require_true(fn(&bad) == LYNX_WORKSPACE_TOO_SMALL || fn(&bad) == LYNX_STORAGE_TOO_SMALL);
    }

    b.mode    = LYNX_MEASURE;
    b.scratch = {scratch, b.scratch_bytes};
    const LynxResult mrc = fn(&b);
    if (mrc != LYNX_SUCCESS || b.storage_bytes == 0u || b.storage_bytes > (8ULL << 20)) {
        if (scratch != nullptr) lynx_free_aligned(scratch);
        return nullptr;
    }

    void* storage = lynx_alloc_aligned(b.storage_bytes);
    if (storage == nullptr) {
        if (scratch != nullptr) lynx_free_aligned(scratch);
        return nullptr;
    }
    std::memset(storage, 0xDE, b.storage_bytes);

    if ((fault_flags & 2u) != 0u && b.storage_bytes > 0u) {
        lynx_build_t bad = b;
        bad.mode    = LYNX_BUILD;
        bad.storage = {storage, b.storage_bytes - 1u};
        require_true(fn(&bad) == LYNX_STORAGE_TOO_SMALL);
    }

    b.mode    = LYNX_BUILD;
    b.storage = {storage, b.storage_bytes};
    const LynxResult brc = fn(&b);
    if (scratch != nullptr) lynx_free_aligned(scratch);
    if (brc != LYNX_SUCCESS || b.plan == nullptr) {
        lynx_free_aligned(storage);
        return nullptr;
    }
    *out_storage = storage;
    return b.plan;
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size) {
    ByteReader br{data, size};
    const PlanPreset& pr = kPresets[br.u8() % 6u];

    lynx_config_t cfg{};
    cfg.struct_size = sizeof(cfg);
    cfg.family      = pr.fam;
    cfg.profile     = pr.prof;
    cfg.layout      = pr.lay;
    cfg.k           = pr.k;
    cfg.r           = pr.r;
    cfg.l           = pr.l;
    cfg.shard_bytes = pr.sb;

    lynx_info_t info{};
    info.struct_size = sizeof(info);
    if (lynx_describe(&cfg, nullptr, LYNX_ISA_SCALAR, &info) != LYNX_SUCCESS) return 0;

    void* plan_mem = lynx_alloc_aligned(static_cast<std::size_t>(info.plan_bytes));
    if (plan_mem == nullptr) return 0;
    LynxPlan* plan = nullptr;
    if (lynx_plan_create(&cfg, nullptr, LYNX_ISA_SCALAR, plan_mem, static_cast<std::size_t>(info.plan_bytes), &plan) !=
        LYNX_SUCCESS) {
        lynx_free_aligned(plan_mem);
        return 0;
    }

    // Build fuzzed lynx_io_limits_t (sector sizes, budgets, regions, resident ranges)
    lynx_region_t regs[4]{};
    const std::size_t reg_cnt = br.u8() % 5u;
    for (std::size_t i = 0u; i < reg_cnt; ++i) {
        regs[i].node         = br.u8() % (info.n + 4u);
        regs[i].device       = br.u8() & 3u;
        regs[i].offset_align = (br.u8() & 1u) ? 4096u : br.u16();
        regs[i].mem_align    = (br.u8() & 1u) ? 64u : br.u16();
        regs[i].node_off     = (br.u8() & 1u) ? 0u : br.u64();
        regs[i].len          = (br.u8() & 1u) ? pr.sb : br.u64();
        regs[i].base         = (br.u8() & 1u) ? 4096u : br.u64();
        regs[i].lo           = (br.u8() & 1u) ? 0u : br.u64();
        regs[i].hi           = (br.u8() & 1u) ? (pr.sb + 65536ULL) : br.u64();
        regs[i].max_transfer = (br.u8() & 1u) ? 0u : (static_cast<uint64_t>(br.u16()) * 256ULL);
    }

    lynx_range_t res[3]{};
    const std::size_t res_cnt = br.u8() % 4u;
    for (std::size_t i = 0u; i < res_cnt; ++i) {
        res[i].node = br.u8() % (info.n + 2u);
        res[i].role = br.u8() % 4u;
        res[i].off  = (br.u8() & 1u) ? (static_cast<uint64_t>(br.u8() % 16u) * 1024ULL) : br.u64();
        res[i].len  = (br.u8() & 1u) ? (static_cast<uint64_t>(br.u8() % 16u) * 1024ULL) : br.u64();
    }

    static constexpr uint32_t kSectors[6] = {0u, 512u, 4096u, 8192u, 333u, 0xFFFFFFFFu};
    lynx_io_limits_t lim{};
    lim.struct_size            = sizeof(lim);
    lim.policy                 = static_cast<LynxIoPolicy>(br.u8() % 5u);
    lim.sector_bytes           = kSectors[br.u8() % 6u];
    lim.max_extents_per_helper = (br.u8() & 3u) == 0u ? (br.u8() % 6u) : 0u;
    lim.max_extents            = (br.u8() & 3u) == 0u ? br.u8() : 0u;
    lim.max_transfer           = (br.u8() & 3u) == 0u ? (static_cast<uint64_t>(br.u8()) * 4096ULL) : 0u;
    lim.max_gap                = (br.u8() & 1u) ? (static_cast<uint64_t>(br.u8()) * 1024ULL) : 0u;
    lim.overread_budget        = (br.u8() & 3u) == 0u ? (static_cast<uint64_t>(br.u8()) * 4096ULL) : 0u;
    lim.max_read               = (br.u8() & 7u) == 0u ? (static_cast<uint64_t>(br.u16()) * 1024ULL) : 0u;
    lim.max_helper_read        = (br.u8() & 7u) == 0u ? (static_cast<uint64_t>(br.u16()) * 1024ULL) : 0u;
    lim.regions                = (reg_cnt > 0u) ? regs : nullptr;
    lim.region_count           = reg_cnt;
    lim.resident               = (res_cnt > 0u) ? res : nullptr;
    lim.resident_count         = res_cnt;
    const lynx_io_limits_t* lim_ptr = (br.u8() & 3u) ? &lim : nullptr;

    // 1. Fuzz lynx_plan_repair + lynx_io_plan_info + lynx_rebind_io
    lynx_repair_request_t rreq{};
    rreq.struct_size = sizeof(rreq);
    rreq.method      = static_cast<LynxRepairMode>(br.u8() % 10u);
    rreq.objective   = br.u8() % 8u;
    rreq.flags       = br.u8() & 0x0Fu;
    const uint32_t n_unavail = 1u + (br.u8() % 8u);
    for (uint32_t i = 0u; i < n_unavail; ++i) {
        const uint32_t nd = br.u8() % (info.n + 4u);
        if (nd < 256u) {
            rreq.unavailable.words[nd >> 6u] |= (1ULL << (nd & 63u));
            if ((i & 1u) == 0u || i == 0u) {
                rreq.wanted.words[nd >> 6u] |= (1ULL << (nd & 63u));
            }
        }
    }
    if ((br.u8() & 1u) != 0u) {
        const uint32_t sl = br.u8() % (info.n + 2u);
        if (sl < 256u) rreq.slow.words[sl >> 6u] |= (1ULL << (sl & 63u));
    }
    rreq.max_helpers  = (br.u8() & 3u) == 0u ? br.u8() : 0u;
    rreq.trust        = br.u8() % 3u;
    rreq.leaf_bytes   = (rreq.trust == LYNX_REQUIRE_LEAVES) ? 4096u : 0u;
    rreq.route        = static_cast<LynxRoute>(br.u8() % 5u);
    rreq.target_rack  = br.u8() & 7u;
    rreq.packet_bytes = (br.u8() & 1u) ? 4096u : 0u;
    rreq.slow_penalty = br.u16();

    lynx_range_t targs[2]{};
    const std::size_t targ_cnt = (br.u8() & 1u) ? (br.u8() % 3u) : 0u;
    for (std::size_t i = 0u; i < targ_cnt; ++i) {
        targs[i].node = br.u8() % (info.n + 2u);
        targs[i].role = br.u8() % 4u;
        targs[i].off  = (br.u8() & 1u) ? (static_cast<uint64_t>(br.u8() % 8u) * 4096ULL) : br.u64();
        targs[i].len  = (br.u8() & 1u) ? 4096ULL : br.u64();
    }
    rreq.targets      = (targ_cnt > 0u) ? targs : nullptr;
    rreq.target_count = targ_cnt;

    const uint8_t fault_flags = br.u8();
    void* rep_mem = nullptr;
    lynx_io_plan_t* rep_sched = try_three_stage_build(
        [&](lynx_build_t* b) { return lynx_plan_repair(plan, &rreq, lim_ptr, b); }, fault_flags, &rep_mem);
    if (rep_sched != nullptr) {
        lynx_io_info_t io{};
        io.struct_size = sizeof(io);
        require_true(lynx_io_plan_info(rep_sched, &io) == LYNX_SUCCESS);
        require_true(io.physical_bytes >= io.logical_bytes || io.cached_bytes > 0u);

        // Exercise lynx_rebind_io onto clean 4 KiB sector limits
        lynx_io_limits_t lim4k{};
        lim4k.struct_size  = sizeof(lim4k);
        lim4k.policy       = LYNX_IO_MIN_BYTES;
        lim4k.sector_bytes = 4096u;
        void* reb_mem = nullptr;
        lynx_io_plan_t* reb = try_three_stage_build(
            [&](lynx_build_t* b) { return lynx_rebind_io(plan, rep_sched, &lim4k, b); }, 0u, &reb_mem);
        if (reb != nullptr) {
            lynx_io_plan_destroy(reb);
            lynx_free_aligned(reb_mem);
        }
        lynx_io_plan_destroy(rep_sched);
        lynx_free_aligned(rep_mem);
    }

    // 2. Fuzz lynx_plan_update
    lynx_range_t chg[2]{};
    const std::size_t chg_cnt = 1u + (br.u8() & 1u);
    for (std::size_t i = 0u; i < chg_cnt; ++i) {
        chg[i].node = br.u8() % (pr.k + 2u);
        chg[i].role = LYNX_DATA;
        chg[i].off  = (br.u8() & 1u) ? (static_cast<uint64_t>(br.u8() % 8u) * 4096ULL) : br.u64();
        chg[i].len  = (br.u8() & 1u) ? 4096ULL : br.u64();
    }
    lynx_update_request_t ureq{};
    ureq.struct_size  = sizeof(ureq);
    ureq.input        = br.u8() % 4u;
    ureq.result       = br.u8() % 4u;
    ureq.flags        = br.u8() & 3u;
    ureq.changes      = chg;
    ureq.change_count = chg_cnt;
    void* upd_mem = nullptr;
    lynx_io_plan_t* upd_sched = try_three_stage_build(
        [&](lynx_build_t* b) { return lynx_plan_update(plan, &ureq, lim_ptr, b); }, 0u, &upd_mem);
    if (upd_sched != nullptr) {
        lynx_io_plan_destroy(upd_sched);
        lynx_free_aligned(upd_mem);
    }

    // 3. Fuzz lynx_plan_scrub
    lynx_scrub_request_t sreq{};
    sreq.struct_size = sizeof(sreq);
    sreq.mode        = static_cast<LynxScrubMode>(br.u8() % 6u);
    sreq.index       = br.u8() % (info.n + 2u);
    sreq.value       = br.u8() % 8u;
    sreq.first_plane = br.u8() % (info.alpha + 2u);
    sreq.plane_count = br.u8() % (info.alpha + 2u);
    sreq.lane_off    = (br.u8() & 1u) ? 0u : br.u64();
    sreq.lane_len    = (br.u8() & 1u) ? 0u : br.u64();
    void* scr_mem = nullptr;
    lynx_io_plan_t* scr_sched = try_three_stage_build(
        [&](lynx_build_t* b) { return lynx_plan_scrub(plan, &sreq, lim_ptr, b); }, 0u, &scr_mem);
    if (scr_sched != nullptr) {
        lynx_io_plan_destroy(scr_sched);
        lynx_free_aligned(scr_mem);
    }

    // 4. Fuzz lynx_plan_encode_range
    lynx_tile_t tile{};
    tile.struct_size = sizeof(tile);
    tile.flags       = br.u8() & 3u;
    tile.lane_off    = (br.u8() & 1u) ? 0u : br.u64();
    tile.lane_len    = (br.u8() & 1u) ? (pr.sb / info.alpha) : br.u64();
    void* enc_mem = nullptr;
    lynx_io_plan_t* enc_sched = try_three_stage_build(
        [&](lynx_build_t* b) { return lynx_plan_encode_range(plan, &tile, lim_ptr, b); }, 0u, &enc_mem);
    if (enc_sched != nullptr) {
        lynx_io_plan_destroy(enc_sched);
        lynx_free_aligned(enc_mem);
    }

    lynx_io_plan_destroy(nullptr);
    lynx_plan_destroy(plan);
    lynx_free_aligned(plan_mem);
    return 0;
}
