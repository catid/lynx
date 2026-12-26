/*
 * fuzz_lynx_a2_io.cpp — Coverage-guided libFuzzer harness for Lynx's physical
 * I/O planner, sector coalescer, region bounds, resident-cache subtraction,
 * Diagonal-MDS sector-burst planning, helper_price cost/latency objectives,
 * and schedule rebinding with exact or device I/O.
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
    LynxCode       fam;
    lynx_profile_t prof;
    LynxLayout     lay;
    uint32_t       k;
    uint32_t       r;
    uint32_t       l;
    uint64_t       sb;
};

static constexpr PlanPreset kPresets[8] = {
    {LYNX_CODE_CLAY, LYNX_PROFILE_CLAY_SHARED16,      LYNX_LAYOUT_SHARED_ROTATE,        10u,  4u, 0u, 65536ULL},
    {LYNX_CODE_CLAY, LYNX_PROFILE_SHARED16_R6,        LYNX_LAYOUT_SHARED_ROTATE,        10u,  6u, 0u, 32768ULL},
    {LYNX_CODE_CLAY, LYNX_PROFILE_FLAT64_R6,          LYNX_LAYOUT_LINEAR,               16u,  6u, 0u, 32768ULL},
    {LYNX_CODE_WIDE, LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR,               64u, 16u, 0u, 16384ULL},
    {LYNX_CODE_WIDE, LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_DIAGONAL_MDS,         64u, 16u, 0u, 65536ULL},
    {LYNX_CODE_LRC,  LYNX_PROFILE_LRC_MR_SUMRANK,     LYNX_LAYOUT_LINEAR,               12u,  2u, 2u,  8192ULL},
    {LYNX_CODE_LRC,  LYNX_PROFILE_LRC_MR2_GF8,        LYNX_LAYOUT_CIRCULAR_INTERLEAVED, 20u,  3u, 2u,  8192ULL},
    {LYNX_CODE_LRC,  LYNX_PROFILE_LRC_MR3_GF8,        LYNX_LAYOUT_LINEAR,               21u,  3u, 3u,  8192ULL},
};

lynx_schedule_t* try_schedule(const lynx_plan_t* plan, const lynx_repair_request_t& req,
                              const lynx_io_policy_t* io, const lynx_schedule_t* previous,
                              uint8_t fault_flags, void** out_storage) noexcept {
    *out_storage = nullptr;
    lynx_repair_sizes_t sizes{};
    const auto rc = previous ? lynx_rebind_sizes(plan, previous, io, &sizes)
                             : lynx_repair_sizes(plan, &req, io, &sizes);
    if (rc != LYNX_SUCCESS || sizes.scratch_bytes > (8u << 20) || sizes.storage_bytes > (8u << 20))
        return nullptr;
    void* scratch = lynx_alloc_aligned(sizes.scratch_bytes);
    void* storage = lynx_alloc_aligned(sizes.storage_bytes);
    lynx_schedule_t* out = nullptr;
    if (storage && scratch) {
        std::memset(storage, 0xde, sizes.storage_bytes);
        std::memset(scratch, 0xde, sizes.scratch_bytes);
        const auto build = [&](size_t st, size_t sc) {
            return previous ? lynx_rebind_io(plan, previous, io, storage, st, scratch, sc, &out)
                            : lynx_prepare_repair(plan, &req, io, storage, st, scratch, sc, &out);
        };
        if (fault_flags & 1u) require_true(build(sizes.storage_bytes, 0) != LYNX_SUCCESS);
        if (fault_flags & 2u) require_true(build(0, sizes.scratch_bytes) != LYNX_SUCCESS);
        if ((fault_flags & 4u) && sizes.storage_bytes > 64u) {
            lynx_schedule_t* bad_out = nullptr;
            const auto bad_rc = previous
                ? lynx_rebind_io(plan, previous, io, static_cast<uint8_t*>(storage) + 1u, sizes.storage_bytes - 1u, scratch, sizes.scratch_bytes, &bad_out)
                : lynx_prepare_repair(plan, &req, io, static_cast<uint8_t*>(storage) + 1u, sizes.storage_bytes - 1u, scratch, sizes.scratch_bytes, &bad_out);
            require_true(bad_rc == LYNX_BAD_ALIGNMENT);
        }
        if (build(sizes.storage_bytes, sizes.scratch_bytes) == LYNX_SUCCESS) *out_storage = storage;
    }
    lynx_free_aligned(scratch);
    if (!*out_storage) lynx_free_aligned(storage);
    return *out_storage ? out : nullptr;
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size) {
    ByteReader br{data, size};
    const PlanPreset& pr = kPresets[br.u8() % 8u];

    lynx_config_t cfg{};
    cfg.profile     = pr.prof;
    cfg.layout      = pr.lay;
    cfg.k           = pr.k;
    cfg.r           = pr.r;
    cfg.l           = pr.l;
    cfg.shard_bytes = pr.sb;

    lynx_info_t info{};
    if (lynx_describe(&cfg, LYNX_ISA_SCALAR, &info) != LYNX_SUCCESS) return 0;

    void* plan_mem = lynx_alloc_aligned(static_cast<std::size_t>(info.plan_bytes));
    if (plan_mem == nullptr) return 0;
    lynx_plan_t* plan = nullptr;
    if (lynx_plan_init(&cfg, LYNX_ISA_SCALAR, plan_mem, static_cast<std::size_t>(info.plan_bytes), &plan) !=
        LYNX_SUCCESS) {
        lynx_free_aligned(plan_mem);
        return 0;
    }

    // Build fuzzed lynx_io_policy_t (sector sizes, budgets, regions, resident ranges, helper_price)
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

    lynx_range_t res[6]{};
    const std::size_t res_cnt = br.u8() % 7u;
    for (std::size_t i = 0u; i < res_cnt; ++i) {
        res[i].node = br.u8() % (info.n + 2u);
        res[i].role = (br.u8() & 7u) == 0u ? (1u + (br.u8() % 4u)) : LYNX_STORED;
        res[i].off  = (br.u8() & 3u) != 0u ? (static_cast<uint64_t>(br.u8() % 16u) * 4096ULL) : br.u64();
        res[i].len  = (br.u8() & 3u) != 0u ? (static_cast<uint64_t>(br.u8() % 17u) * 4096ULL) : br.u64();
    }

    static constexpr uint64_t kHostileCosts[6] = {
        0ULL, 1ULL, 100ULL, UINT32_MAX, UINT64_MAX - 1ULL, UINT64_MAX
    };
    lynx_cost_t costs[80]{};
    const bool use_costs = (br.u8() & 1u) != 0u;
    const std::size_t cost_cnt = use_costs
        ? ((br.u8() & 3u) == 0u ? static_cast<std::size_t>(br.u8() % (info.n + 3u)) : static_cast<std::size_t>(info.n))
        : 0u;
    const std::size_t capped_cost_cnt = cost_cnt <= 80u ? cost_cnt : 80u;
    for (std::size_t i = 0u; i < capped_cost_cnt; ++i) {
        costs[i].rack          = br.u8() & 7u;
        costs[i].reserved      = (br.u8() & 31u) == 0u ? 1u : 0u;
        costs[i].price         = (br.u8() & 1u) ? kHostileCosts[br.u8() % 6u] : br.u16();
        costs[i].setup_ns      = (br.u8() & 1u) ? kHostileCosts[br.u8() % 6u] : (static_cast<uint64_t>(br.u8()) * 1000ULL);
        costs[i].request_ns    = (br.u8() & 1u) ? kHostileCosts[br.u8() % 6u] : (static_cast<uint64_t>(br.u8()) * 500ULL);
        costs[i].bytes_per_sec = kHostileCosts[br.u8() % 6u];
    }

    static constexpr uint32_t kSectors[6] = {0u, 512u, 4096u, 8192u, 333u, 0xFFFFFFFFu};
    lynx_io_policy_t lim{};
    lim.policy                 = br.u8() % 3u;
    lim.sector_bytes           = kSectors[br.u8() % 6u];
    lim.max_extents_per_helper = (br.u8() & 3u) == 0u ? (br.u8() % 6u) : 0u;
    lim.reserved               = (br.u8() & 31u) == 0u ? (1u | br.u32()) : 0u;
    lim.max_overread_bytes     = (br.u8() & 3u) == 0u ? (static_cast<uint64_t>(br.u8()) * 4096ULL) : 0u;
    lim.max_read_bytes         = (br.u8() & 7u) == 0u ? (static_cast<uint64_t>(br.u16()) * 1024ULL) : 0u;
    lim.regions                = (reg_cnt > 0u) ? regs : nullptr;
    lim.region_count           = reg_cnt;
    lim.resident               = (res_cnt > 0u) ? res : nullptr;
    lim.resident_count         = res_cnt;
    lim.helper_price           = (capped_cost_cnt > 0u) ? costs : nullptr;
    lim.helper_price_count     = capped_cost_cnt;
    const lynx_io_policy_t* lim_ptr = (br.u8() & 7u) != 0u ? &lim : nullptr;

    // 1. Fuzz lynx_prepare_repair + lynx_schedule_info + lynx_rebind_io
    lynx_repair_request_t rreq{};
    rreq.method    = static_cast<LynxRepairMode>(br.u8() % 10u);
    rreq.objective = br.u8() % 6u;
    const uint32_t max_burst = (pr.lay == LYNX_LAYOUT_DIAGONAL_MDS) ? 24u : 10u;
    const uint32_t n_unavail = 1u + (br.u8() % max_burst);
    for (uint32_t i = 0u; i < n_unavail; ++i) {
        const uint32_t nd = br.u8() % (info.n + 4u);
        if (nd < 256u) {
            rreq.unavailable.words[nd >> 6u] |= (1ULL << (nd & 63u));
            if ((i & 1u) == 0u || i == 0u) {
                rreq.wanted.words[nd >> 6u] |= (1ULL << (nd & 63u));
            }
        }
    }
    const uint32_t n_slow = br.u8() % 4u;
    for (uint32_t i = 0u; i < n_slow; ++i) {
        const uint32_t sl = br.u8() % (info.n + 2u);
        if (sl < 256u) rreq.slow.words[sl >> 6u] |= (1ULL << (sl & 63u));
    }
    rreq.max_helpers = (br.u8() & 3u) == 0u ? br.u8() : 0u;
    rreq.trust       = br.u8() % 4u;

    if (lim_ptr != nullptr && lim.reserved != 0u) {
        lynx_repair_sizes_t bad_sz{};
        require_true(lynx_repair_sizes(plan, &rreq, lim_ptr, &bad_sz) == LYNX_INVALID_ARGUMENT);
    }

    const uint8_t fault_flags = br.u8();
    void* rep_mem = nullptr;
    lynx_schedule_t* rep_sched = try_schedule(plan, rreq, lim_ptr, nullptr, fault_flags, &rep_mem);
    if (rep_sched != nullptr) {
        lynx_schedule_info_t io{};
        require_true(lynx_schedule_info(rep_sched, &io) == LYNX_SUCCESS);
        require_true(io.physical_bytes >= io.logical_bytes || io.cached_bytes > 0u);

        // Exercise lynx_rebind_io onto clean 4 KiB sector limits
        lynx_io_policy_t lim4k{};
        lim4k.policy       = LYNX_IO_DEVICE;
        lim4k.sector_bytes = 4096u;
        void* reb_mem = nullptr;
        lynx_schedule_t* reb = try_schedule(plan, rreq, &lim4k, rep_sched, 0u, &reb_mem);
        if (reb != nullptr) {
            lynx_schedule_info_t reb_io{};
            require_true(lynx_schedule_info(reb, &reb_io) == LYNX_SUCCESS);
            require_true(std::memcmp(reb_io.recipe_hash.bytes, io.recipe_hash.bytes, LYNX_HASH_BYTES) == 0);
            lynx_schedule_destroy(reb);
            lynx_free_aligned(reb_mem);
        }
        lynx_schedule_destroy(rep_sched);
        lynx_free_aligned(rep_mem);
    }

    lynx_plan_destroy(plan);
    lynx_free_aligned(plan_mem);
    return 0;
}
