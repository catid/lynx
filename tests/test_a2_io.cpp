/*
 * test_a2_io.cpp — Exhaustive Unit & Adversarial Tests for Three-Level
 * 4 KiB-Aligned Storage I/O Coalescer (src/io/lynx_io_coalescer.{hpp,cpp}).
 */

#include "io/lynx_io_coalescer.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

namespace io = lynx_internal::io;

struct AlignedBuf {
    std::vector<uint8_t> raw;
    void*       ptr   = nullptr;
    std::size_t bytes = 0u;

    explicit AlignedBuf(std::size_t n) : raw(n + 64u, 0u), bytes(n) {
        const auto addr = reinterpret_cast<std::uintptr_t>(raw.data());
        const auto aligned = (addr + 63u) & ~std::uintptr_t(63u);
        ptr = reinterpret_cast<void*>(aligned);
    }
};

/* Verify exact hole-free, overlap-free Level-3 bijection + full source & map validation. */
bool verify_piece_bijection(
    const io::CoalesceOutputs& out,
    const lynx_region_t*       regions,
    std::size_t                region_count,
    const char*                label) {
    /* 1. Independently validate EVERY source (including padding-only sources with 0 mapped pieces!). */
    for (std::size_t s = 0u; s < out.source_count; ++s) {
        const lynx_source_t& src = out.sources[s];
        if (src.node >= LYNX_MAX_NODES || src.len == 0u) {
            std::fprintf(stderr, "FAIL [%s]: invalid source %zu node/len\n", label, s);
            return false;
        }
        if (src.off > UINT64_MAX - src.len) {
            std::fprintf(stderr, "FAIL [%s]: source %zu off+len overflow\n", label, s);
            return false;
        }
        if (src.kind != LYNX_READ && src.kind != LYNX_RESIDENT && src.kind != LYNX_SUPPLIED) {
            std::fprintf(stderr, "FAIL [%s]: invalid source %zu kind=%u\n", label, s, src.kind);
            return false;
        }
        if (src.kind == LYNX_READ && src.region != LYNX_NONE) {
            if (src.region >= region_count || regions == nullptr) {
                std::fprintf(stderr, "FAIL [%s]: source %zu region OOB\n", label, s);
                return false;
            }
            const lynx_region_t& rg = regions[src.region];
            if (rg.node != src.node || src.off < rg.lo || (src.off + src.len) > rg.hi) {
                std::fprintf(stderr, "FAIL [%s]: source %zu outside authorized region [lo,hi)\n", label, s);
                return false;
            }
            if (rg.max_transfer > 0u && src.len > rg.max_transfer) {
                std::fprintf(stderr, "FAIL [%s]: source %zu exceeds region max_transfer\n", label, s);
                return false;
            }
        }
    }

    /* 2. Independently validate EVERY map entry before iterating logical slots. */
    for (std::size_t p = 0u; p < out.map_count; ++p) {
        const lynx_piece_t& pc = out.map[p];
        if (pc.slot >= out.exact_count || pc.buffer >= out.source_count || pc.len == 0u) {
            std::fprintf(stderr, "FAIL [%s]: malformed map entry %zu\n", label, p);
            return false;
        }
        const lynx_range_t& ex = out.exact[pc.slot];
        const lynx_source_t& src = out.sources[pc.buffer];
        if (pc.slot_off > ex.len || pc.len > ex.len - pc.slot_off ||
            pc.buffer_off > src.len || pc.len > src.len - pc.buffer_off) {
            std::fprintf(stderr, "FAIL [%s]: map entry %zu bounds overflow\n", label, p);
            return false;
        }
        if ((ex.role == LYNX_STORED && src.kind == LYNX_SUPPLIED) ||
            (ex.role != LYNX_STORED && src.kind != LYNX_SUPPLIED)) {
            std::fprintf(stderr, "FAIL [%s]: map entry %zu role/kind mismatch\n", label, p);
            return false;
        }
    }

    /* 3. Verify hole-free, overlap-free slot coverage and byte-offset correspondence. */
    for (std::size_t slot = 0u; slot < out.exact_count; ++slot) {
        const lynx_range_t& ex = out.exact[slot];
        uint64_t expected_slot_off = 0u;
        for (std::size_t p = 0u; p < out.map_count; ++p) {
            const lynx_piece_t& pc = out.map[p];
            if (pc.slot != static_cast<uint32_t>(slot)) {
                continue;
            }
            if (pc.slot_off != expected_slot_off) {
                std::fprintf(stderr, "FAIL [%s]: hole/overlap on slot %zu (got off=%llu want=%llu)\n",
                             label, slot,
                             static_cast<unsigned long long>(pc.slot_off),
                             static_cast<unsigned long long>(expected_slot_off));
                return false;
            }
            const lynx_source_t& src = out.sources[pc.buffer];
            if (src.node != ex.node) {
                std::fprintf(stderr, "FAIL [%s]: piece node mismatch on slot %zu\n", label, slot);
                return false;
            }
            const uint64_t shard_off = ex.off + pc.slot_off;
            if (src.kind == LYNX_READ) {
                if (src.region == LYNX_NONE) {
                    if (src.off + pc.buffer_off != shard_off) {
                        std::fprintf(stderr, "FAIL [%s]: shard offset mismatch on slot %zu\n", label, slot);
                        return false;
                    }
                } else {
                    const lynx_region_t& rg = regions[src.region];
                    const uint64_t want_dev_off = rg.base + (shard_off - rg.node_off);
                    if (src.off + pc.buffer_off != want_dev_off) {
                        std::fprintf(stderr, "FAIL [%s]: device offset mismatch on slot %zu\n", label, slot);
                        return false;
                    }
                }
            } else {
                if (src.off + pc.buffer_off != shard_off) {
                    std::fprintf(stderr, "FAIL [%s]: non-read offset mismatch on slot %zu\n", label, slot);
                    return false;
                }
            }
            expected_slot_off += pc.len;
        }
        if (expected_slot_off != ex.len) {
            std::fprintf(stderr, "FAIL [%s]: incomplete coverage on slot %zu (%llu/%llu)\n",
                         label, slot,
                         static_cast<unsigned long long>(expected_slot_off),
                         static_cast<unsigned long long>(ex.len));
            return false;
        }
    }
    return true;
}

bool test_basic_merge_and_4k_sector() {
    /* Unsorted, overlapping, and adjacent ranges on node 2 + two sub-blocks in same 4 KiB sector on node 0. */
    const lynx_range_t raw[] = {
        {2u, LYNX_STORED, 5120u, 512u},
        {2u, LYNX_STORED, 4096u, 1024u}, /* adjacent to 5120 -> [4096, 5632) */
        {2u, LYNX_STORED, 4500u, 1000u}, /* overlapping -> still [4096, 5632) */
        {0u, LYNX_STORED, 4000u, 64u},
        {0u, LYNX_STORED, 0u,    64u},   /* same 4 KiB sector [0, 4096) as [4000, 4064) */
    };
    io::CoalesceRequest req{};
    req.ranges      = raw;
    req.range_count = 5u;
    req.limits      = nullptr; /* Defaults to 4 KiB LYNX_IO_MIN_BYTES */
    req.shard_bytes = 65536u;

    AlignedBuf scratch(io::coalesce_scratch_bytes(5u, 0u, 0u, 0u));
    lynx_range_t  exact[16]{};
    lynx_source_t sources[16]{};
    lynx_piece_t  map[32]{};
    io::CoalesceOutputs out{};
    out.exact       = exact;   out.exact_cap   = 16u;
    out.sources     = sources; out.sources_cap = 16u;
    out.map         = map;     out.map_cap     = 32u;

    const LynxResult rc = io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out);
    if (rc != LYNX_SUCCESS) {
        std::fprintf(stderr, "FAIL [basic_4k]: rc=%d\n", rc);
        return false;
    }
    if (out.exact_count != 3u || out.source_count != 2u || out.map_count != 3u) {
        std::fprintf(stderr, "FAIL [basic_4k]: counts exact=%zu src=%zu map=%zu\n",
                     out.exact_count, out.source_count, out.map_count);
        return false;
    }
    /* Node 0 logical = 64 + 64 = 128, physical = 4096 [0, 4096)
       Node 2 logical = 1536 [4096, 5632), physical = 4096 [4096, 8192) */
    if (out.stats.helper_count != 2u ||
        out.stats.read_count != 2u ||
        out.stats.logical_bytes != 1664u ||
        out.stats.physical_bytes != 8192u ||
        out.stats.overread_bytes != 8192u - 1664u ||
        out.stats.max_helper_bytes != 4096u ||
        out.stats.max_helper_extents != 1u) {
        std::fprintf(stderr, "FAIL [basic_4k]: stats mismatch\n");
        return false;
    }
    if (!verify_piece_bijection(out, nullptr, 0u, "basic_4k")) {
        return false;
    }
    return true;
}

bool test_policies_and_budgets() {
    /* Node 1 has three 64B sub-blocks at 0, 8192, 20480 -> 4 KiB sectors [0,4096), [8192,12288), [20480,24576).
       Gaps between sectors are 4096 B and 8192 B. */
    const lynx_range_t raw[] = {
        {1u, LYNX_STORED, 0u,     64u},
        {1u, LYNX_STORED, 8192u,  64u},
        {1u, LYNX_STORED, 20480u, 64u},
    };
    AlignedBuf scratch(io::coalesce_scratch_bytes(3u, 0u, 0u, 0u));
    lynx_range_t  exact[8]{};
    lynx_source_t sources[8]{};
    lynx_piece_t  map[16]{};

    auto run = [&](const lynx_io_limits_t& lim, io::CoalesceOutputs& out) -> LynxResult {
        io::CoalesceRequest req{};
        req.ranges      = raw;
        req.range_count = 3u;
        req.limits      = &lim;
        req.shard_bytes = 65536u;
        out.exact       = exact;   out.exact_cap   = 8u;
        out.sources     = sources; out.sources_cap = 8u;
        out.map         = map;     out.map_cap     = 16u;
        return io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out);
    };

    /* 1. LYNX_IO_EXACT: 0 sector rounding, 0 overread. */
    {
        lynx_io_limits_t lim{};
        lim.struct_size  = sizeof(lim);
        lim.policy       = LYNX_IO_EXACT;
        lim.sector_bytes = 4096u; /* ignored under EXACT */
        io::CoalesceOutputs out{};
        if (run(lim, out) != LYNX_SUCCESS ||
            out.stats.read_count != 3u ||
            out.stats.physical_bytes != 192u ||
            out.stats.overread_bytes != 0u ||
            !verify_piece_bijection(out, nullptr, 0u, "exact")) {
            std::fprintf(stderr, "FAIL [policy_exact]\n");
            return false;
        }
    }

    /* 2. LYNX_IO_MIN_BYTES + max_extents_per_helper = 2: merges ONLY smaller 4096 gap -> 16384 B, 2 reads! */
    {
        lynx_io_limits_t lim{};
        lim.struct_size            = sizeof(lim);
        lim.policy                 = LYNX_IO_MIN_BYTES;
        lim.sector_bytes           = 4096u;
        lim.max_extents_per_helper = 2u;
        io::CoalesceOutputs out{};
        if (run(lim, out) != LYNX_SUCCESS ||
            out.stats.read_count != 2u ||
            out.stats.physical_bytes != 16384u ||
            out.sources[0].off != 0u || out.sources[0].len != 12288u ||
            out.sources[1].off != 20480u || out.sources[1].len != 4096u ||
            !verify_piece_bijection(out, nullptr, 0u, "min_bytes_2ext")) {
            std::fprintf(stderr, "FAIL [min_bytes_2ext]\n");
            return false;
        }
    }

    /* 3. LYNX_IO_MIN_BYTES + max_extents_per_helper = 1 + max_gap = 4096 -> impossible (8192 > max_gap)
          MUST fail LYNX_IO_BUDGET_EXCEEDED with ZERO output mutation! */
    {
        lynx_io_limits_t lim{};
        lim.struct_size            = sizeof(lim);
        lim.policy                 = LYNX_IO_MIN_BYTES;
        lim.sector_bytes           = 4096u;
        lim.max_extents_per_helper = 1u;
        lim.max_gap                = 4096u;

        std::memset(exact, 0x5A, sizeof(exact));
        std::memset(sources, 0x5A, sizeof(sources));
        std::memset(map, 0x5A, sizeof(map));
        lynx_range_t  snap_exact[8];
        lynx_source_t snap_src[8];
        lynx_piece_t  snap_map[16];
        std::memcpy(snap_exact, exact, sizeof(exact));
        std::memcpy(snap_src, sources, sizeof(sources));
        std::memcpy(snap_map, map, sizeof(map));

        io::CoalesceOutputs out{};
        out.exact_count  = 77u;
        out.source_count = 88u;
        out.map_count    = 99u;
        out.stats.physical_bytes = 12345u;

        const LynxResult rc = run(lim, out);
        if (rc != LYNX_IO_BUDGET_EXCEEDED ||
            out.exact_count != 77u || out.source_count != 88u || out.map_count != 99u ||
            out.stats.physical_bytes != 12345u ||
            std::memcmp(exact, snap_exact, sizeof(exact)) != 0 ||
            std::memcmp(sources, snap_src, sizeof(sources)) != 0 ||
            std::memcmp(map, snap_map, sizeof(map)) != 0) {
            std::fprintf(stderr, "FAIL [budget_zero_mutation]: rc=%d\n", rc);
            return false;
        }
    }

    /* 4. LYNX_IO_MIN_REQUESTS with max_gap = 8192 -> merges into 1 read of 24576 B. */
    {
        lynx_io_limits_t lim{};
        lim.struct_size  = sizeof(lim);
        lim.policy       = LYNX_IO_MIN_REQUESTS;
        lim.sector_bytes = 4096u;
        lim.max_gap      = 8192u;
        io::CoalesceOutputs out{};
        if (run(lim, out) != LYNX_SUCCESS ||
            out.stats.read_count != 1u ||
            out.stats.physical_bytes != 24576u ||
            !verify_piece_bijection(out, nullptr, 0u, "min_req")) {
            std::fprintf(stderr, "FAIL [min_req]\n");
            return false;
        }
    }

    /* 5. LYNX_IO_MIN_ESTIMATED_TIME: request_ns=2000ns @ 3 GB/s -> break-even = 6000 B:
          merges 4096 B gap (4096 <= 6000) but keeps 8192 B gap separate! */
    {
        lynx_cost_t cost{};
        cost.request_ns    = 2000u;
        cost.bytes_per_sec = UINT64_C(3000000000);
        lynx_io_limits_t lim{};
        lim.struct_size  = sizeof(lim);
        lim.policy       = LYNX_IO_MIN_ESTIMATED_TIME;
        lim.sector_bytes = 4096u;
        lim.costs        = &cost;
        lim.cost_count   = 1u;
        io::CoalesceOutputs out{};
        if (run(lim, out) != LYNX_SUCCESS ||
            out.stats.read_count != 2u ||
            out.stats.physical_bytes != 16384u ||
            !verify_piece_bijection(out, nullptr, 0u, "min_time")) {
            std::fprintf(stderr, "FAIL [min_time]\n");
            return false;
        }
    }

    return true;
}

bool test_global_max_extents_picks_smallest_gap() {
    /* Helper 0 has 2 extents with 8 KiB gap; Helper 1 has 2 extents with 4 KiB gap.
       Global max_extents = 3 MUST merge Helper 1's 4 KiB gap! */
    const lynx_range_t raw[] = {
        {0u, LYNX_STORED, 0u,     64u},
        {0u, LYNX_STORED, 12288u, 64u}, /* sectors [0,4096) & [12288,16384) -> gap 8192 */
        {1u, LYNX_STORED, 0u,     64u},
        {1u, LYNX_STORED, 8192u,  64u}, /* sectors [0,4096) & [8192,12288)  -> gap 4096 */
    };
    lynx_io_limits_t lim{};
    lim.struct_size  = sizeof(lim);
    lim.policy       = LYNX_IO_MIN_BYTES;
    lim.sector_bytes = 4096u;
    lim.max_extents  = 3u;

    io::CoalesceRequest req{};
    req.ranges      = raw;
    req.range_count = 4u;
    req.limits      = &lim;

    AlignedBuf scratch(io::coalesce_scratch_bytes(4u, 0u, 0u, 0u));
    lynx_range_t  exact[8]{};
    lynx_source_t sources[8]{};
    lynx_piece_t  map[16]{};
    io::CoalesceOutputs out{};
    out.exact = exact; out.exact_cap = 8u;
    out.sources = sources; out.sources_cap = 8u;
    out.map = map; out.map_cap = 16u;

    if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
        out.stats.read_count != 3u ||
        out.stats.physical_bytes != 20480u || /* 4096+4096 + 12288 */
        !verify_piece_bijection(out, nullptr, 0u, "global_max_ext")) {
        std::fprintf(stderr, "FAIL [global_max_ext]\n");
        return false;
    }
    return true;
}

bool test_odirect_regions_and_subpacket_split() {
    /* Reproduces PRE_UNIFICATION_AUDIT.md §4.1 (verify_pre_unif_researcher1_api.py:858-863):
       base = 1000, node_off = 0, align = 4096, z = 48 [3072, 3136) -> dev [4072, 4136).
       With max_transfer = 4096 and authorized [0, 20480), splits into TWO 4 KiB pages
       [0, 4096) and [4096, 8192), splitting logical slot 0 into 2 lynx_piece_t pieces (24B + 40B)! */
    const lynx_range_t raw[] = {
        {0u, LYNX_STORED, 3072u, 64u},
    };
    const lynx_region_t reg_ok = {
        0u, 0u, 4096u, 4096u,
        0u, 16384u, 1000u,
        0u, 20480u, 4096u
    };
    lynx_io_limits_t lim{};
    lim.struct_size  = sizeof(lim);
    lim.policy       = LYNX_IO_MIN_BYTES;
    lim.sector_bytes = 4096u;
    lim.regions      = &reg_ok;
    lim.region_count = 1u;

    io::CoalesceRequest req{};
    req.ranges      = raw;
    req.range_count = 1u;
    req.limits      = &lim;

    AlignedBuf scratch(io::coalesce_scratch_bytes(1u, 0u, 1u, 0u));
    lynx_range_t  exact[4]{};
    lynx_source_t sources[4]{};
    lynx_piece_t  map[8]{};
    io::CoalesceOutputs out{};
    out.exact = exact; out.exact_cap = 4u;
    out.sources = sources; out.sources_cap = 4u;
    out.map = map; out.map_cap = 8u;

    if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS) {
        std::fprintf(stderr, "FAIL [odirect_split]: unexpected error\n");
        return false;
    }
    if (out.source_count != 2u || out.map_count != 2u ||
        out.sources[0].off != 0u || out.sources[0].len != 4096u ||
        out.sources[1].off != 4096u || out.sources[1].len != 4096u ||
        out.map[0].slot != 0u || out.map[0].buffer != 0u ||
        out.map[0].slot_off != 0u || out.map[0].buffer_off != 4072u || out.map[0].len != 24u ||
        out.map[1].slot != 0u || out.map[1].buffer != 1u ||
        out.map[1].slot_off != 24u || out.map[1].buffer_off != 0u || out.map[1].len != 40u ||
        !verify_piece_bijection(out, &reg_ok, 1u, "odirect_split")) {
        std::fprintf(stderr, "FAIL [odirect_split]: piece split mismatch\n");
        return false;
    }

    /* P0-5 rejection: base = 1000, authorized [1000, 17384) -> outward rounding to 0 < lo=1000
       MUST fail LYNX_IO_BUDGET_EXCEEDED (NEVER silently clamp!). */
    const lynx_region_t reg_unauth = {
        0u, 0u, 4096u, 4096u,
        0u, 16384u, 1000u,
        1000u, 17384u, 0u
    };
    const lynx_range_t raw0[] = {{0u, LYNX_STORED, 0u, 64u}};
    lim.regions = &reg_unauth;
    req.ranges  = raw0;
    if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_IO_BUDGET_EXCEEDED) {
        std::fprintf(stderr, "FAIL [odirect_p05_reject_lo]\n");
        return false;
    }
    return true;
}

bool test_equal_packed_and_whole_helpers() {
    /* Helper 0 reads 8 KiB ([0, 8192)), Helper 1 reads 4 KiB ([0, 4096)). */
    const lynx_range_t raw[] = {
        {0u, LYNX_STORED, 0u, 8192u},
        {1u, LYNX_STORED, 0u, 4096u},
    };
    AlignedBuf scratch(io::coalesce_scratch_bytes(2u, 0u, 0u, 0u));
    lynx_range_t  exact[8]{};
    lynx_source_t sources[8]{};
    lynx_piece_t  map[16]{};

    /* 1. LYNX_EQUAL_PACKED under LYNX_IO_MIN_BYTES equalizes Helper 1 to 8192 B! */
    {
        lynx_io_limits_t lim{};
        lim.struct_size  = sizeof(lim);
        lim.policy       = LYNX_IO_MIN_BYTES;
        lim.sector_bytes = 4096u;
        io::CoalesceRequest req{};
        req.ranges        = raw;
        req.range_count   = 2u;
        req.limits        = &lim;
        req.shard_bytes   = 16384u;
        req.request_flags = LYNX_EQUAL_PACKED;

        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 8u;
        out.map = map; out.map_cap = 16u;
        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.source_count != 2u ||
            out.sources[0].len != 8192u || out.sources[1].len != 8192u ||
            out.stats.physical_bytes != 16384u ||
            out.stats.overread_bytes != 4096u ||
            !verify_piece_bijection(out, nullptr, 0u, "equal_packed_ok")) {
            std::fprintf(stderr, "FAIL [equal_packed_ok]\n");
            return false;
        }
    }

    /* 2. LYNX_EQUAL_PACKED with tight overread_budget = 2048 MUST fail LYNX_IO_BUDGET_EXCEEDED. */
    {
        lynx_io_limits_t lim{};
        lim.struct_size     = sizeof(lim);
        lim.policy          = LYNX_IO_MIN_BYTES;
        lim.sector_bytes    = 4096u;
        lim.overread_budget = 2048u;
        io::CoalesceRequest req{};
        req.ranges        = raw;
        req.range_count   = 2u;
        req.limits        = &lim;
        req.shard_bytes   = 16384u;
        req.request_flags = LYNX_EQUAL_PACKED;
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 8u;
        out.map = map; out.map_cap = 16u;
        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_IO_BUDGET_EXCEEDED) {
            std::fprintf(stderr, "FAIL [equal_packed_overread_reject]\n");
            return false;
        }
    }

    /* 3. LYNX_EQUAL_PACKED under LYNX_IO_EXACT with unequal helpers MUST fail LYNX_IO_BUDGET_EXCEEDED. */
    {
        lynx_io_limits_t lim{};
        lim.struct_size = sizeof(lim);
        lim.policy      = LYNX_IO_EXACT;
        io::CoalesceRequest req{};
        req.ranges        = raw;
        req.range_count   = 2u;
        req.limits        = &lim;
        req.shard_bytes   = 16384u;
        req.request_flags = LYNX_EQUAL_PACKED;
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 8u;
        out.map = map; out.map_cap = 16u;
        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_IO_BUDGET_EXCEEDED) {
            std::fprintf(stderr, "FAIL [equal_packed_exact_reject]\n");
            return false;
        }
    }

    /* 4. LYNX_WHOLE_HELPERS expands both helpers to full 16384 B shards. */
    {
        io::CoalesceRequest req{};
        req.ranges        = raw;
        req.range_count   = 2u;
        req.limits        = nullptr;
        req.shard_bytes   = 16384u;
        req.request_flags = LYNX_WHOLE_HELPERS;
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 8u;
        out.map = map; out.map_cap = 16u;
        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.source_count != 2u ||
            out.sources[0].off != 0u || out.sources[0].len != 16384u ||
            out.sources[1].off != 0u || out.sources[1].len != 16384u ||
            out.stats.physical_bytes != 32768u ||
            !verify_piece_bijection(out, nullptr, 0u, "whole_helpers")) {
            std::fprintf(stderr, "FAIL [whole_helpers]\n");
            return false;
        }
    }

    return true;
}

bool test_resident_supplied_and_errors() {
    /* Mix LYNX_STORED (partially resident) + LYNX_NEW_DATA (supplied). */
    const lynx_range_t raw[] = {
        {0u, LYNX_STORED,   0u,    12288u},
        {0u, LYNX_NEW_DATA, 4096u, 4096u},
    };
    const lynx_range_t resident[] = {
        {0u, LYNX_STORED, 4096u, 4096u}, /* middle 4 KiB cached -> splits into [0,4096) & [8192,12288) reads! */
    };
    lynx_io_limits_t lim{};
    lim.struct_size    = sizeof(lim);
    lim.policy         = LYNX_IO_MIN_BYTES;
    lim.sector_bytes   = 4096u;
    lim.resident       = resident;
    lim.resident_count = 1u;

    io::CoalesceRequest req{};
    req.ranges      = raw;
    req.range_count = 2u;
    req.limits      = &lim;
    req.shard_bytes = 16384u;

    AlignedBuf scratch(io::coalesce_scratch_bytes(2u, 1u, 0u, 0u));

    /* 1. Sizing query mode -> LYNX_STORAGE_TOO_SMALL returns exact required counts. */
    io::CoalesceOutputs query{};
    if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &query) != LYNX_STORAGE_TOO_SMALL ||
        query.exact_count != 2u || query.source_count != 4u || query.map_count != 4u) {
        std::fprintf(stderr, "FAIL [sizing_query]\n");
        return false;
    }

    lynx_range_t  exact[8]{};
    lynx_source_t sources[8]{};
    lynx_piece_t  map[16]{};
    io::CoalesceOutputs out{};
    out.exact = exact; out.exact_cap = 8u;
    out.sources = sources; out.sources_cap = 8u;
    out.map = map; out.map_cap = 16u;

    if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
        out.stats.logical_bytes != 16384u ||
        out.stats.cached_bytes != 4096u ||
        out.stats.physical_bytes != 8192u ||
        out.stats.overread_bytes != 0u ||
        out.stats.read_count != 2u ||
        !verify_piece_bijection(out, nullptr, 0u, "resident_supplied")) {
        std::fprintf(stderr, "FAIL [resident_supplied]\n");
        return false;
    }

    /* 2. Negative / adversarial error checks. */
    /* Overflow on off + len */
    const lynx_range_t ovf[] = {{0u, LYNX_STORED, UINT64_MAX - 10u, 64u}};
    req.ranges = ovf; req.range_count = 1u; req.limits = nullptr; req.shard_bytes = 0u;
    if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_OVERFLOW) {
        std::fprintf(stderr, "FAIL [overflow_reject]\n");
        return false;
    }
    /* Non-power-of-two sector_bytes */
    lynx_io_limits_t bad_sec{};
    bad_sec.struct_size  = sizeof(bad_sec);
    bad_sec.sector_bytes = 3000u;
    req.ranges = raw; req.range_count = 1u; req.limits = &bad_sec;
    if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_INVALID_ARGUMENT) {
        std::fprintf(stderr, "FAIL [non_pow2_sector]\n");
        return false;
    }
    /* Bad ABI struct_size */
    bad_sec.struct_size = 12u;
    bad_sec.sector_bytes = 4096u;
    if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_ABI_MISMATCH) {
        std::fprintf(stderr, "FAIL [abi_mismatch]\n");
        return false;
    }
    /* Unaligned scratch pointer */
    req.limits = nullptr;
    if (io::coalesce_io_ranges(&req, static_cast<uint8_t*>(scratch.ptr) + 1u, scratch.bytes - 1u, &out) != LYNX_BAD_ALIGNMENT &&
        io::coalesce_io_ranges(&req, static_cast<uint8_t*>(scratch.ptr) + 1u, scratch.bytes - 1u, &out) != LYNX_WORKSPACE_TOO_SMALL) {
        std::fprintf(stderr, "FAIL [unaligned_scratch]\n");
        return false;
    }
    /* Empty range -> LYNX_SUCCESS with zero counts */
    req.ranges = nullptr; req.range_count = 0u;
    if (io::coalesce_io_ranges(&req, nullptr, 0u, &out) != LYNX_SUCCESS ||
        out.exact_count != 0u || out.source_count != 0u || out.map_count != 0u) {
        std::fprintf(stderr, "FAIL [empty_request]\n");
        return false;
    }

    return true;
}

bool test_r2_regression_triggers() {
    /* 1. [P1-2] Split endpoint near UINT64_MAX must NOT wrap cur + chunk. */
    {
        const lynx_range_t raw[] = {
            {0u, LYNX_STORED, UINT64_MAX - 10u, 10u},
        };
        lynx_io_limits_t lim{};
        lim.struct_size  = sizeof(lim);
        lim.policy       = LYNX_IO_EXACT;
        lim.max_transfer = 8u;
        io::CoalesceRequest req{};
        req.ranges      = raw;
        req.range_count = 1u;
        req.limits      = &lim;

        AlignedBuf scratch(io::coalesce_scratch_bytes(1u, 0u, 0u, 0u));
        lynx_range_t  exact[4]{};
        lynx_source_t sources[4]{};
        lynx_piece_t  map[4]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 4u;
        out.sources = sources; out.sources_cap = 4u;
        out.map = map; out.map_cap = 4u;

        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.source_count != 2u ||
            out.sources[0].off != UINT64_MAX - 10u || out.sources[0].len != 8u ||
            out.sources[1].off != UINT64_MAX - 2u  || out.sources[1].len != 2u ||
            !verify_piece_bijection(out, nullptr, 0u, "p1_2_u64max_split")) {
            std::fprintf(stderr, "FAIL [p1_2_u64max_split]\n");
            return false;
        }
    }

    /* 2. [P1-3] Scratch sizing overflow MUST return SIZE_MAX. */
    if (io::coalesce_scratch_bytes(SIZE_MAX, 0u, 0u, 0u) != SIZE_MAX ||
        io::coalesce_scratch_bytes(0u, SIZE_MAX, 0u, 0u) != SIZE_MAX ||
        io::coalesce_scratch_bytes(0u, 0u, SIZE_MAX, 0u) != SIZE_MAX ||
        io::coalesce_scratch_bytes(1u, 0u, 0u, SIZE_MAX) != SIZE_MAX) {
        std::fprintf(stderr, "FAIL [p1_3_scratch_overflow]\n");
        return false;
    }

    /* 3. [P1-4] Exact advertised workspace for (2, 1, 0, 257) MUST succeed with 257 reads. */
    {
        const lynx_range_t raw[] = {
            {0u, LYNX_STORED, 0u, 257u},
            {1u, LYNX_STORED, 0u, 1u},
        };
        const lynx_range_t res[] = {
            {0u, LYNX_STORED, 0u, 1u},
        };
        lynx_io_limits_t lim{};
        lim.struct_size    = sizeof(lim);
        lim.policy         = LYNX_IO_EXACT;
        lim.max_transfer   = 1u;
        lim.resident       = res;
        lim.resident_count = 1u;
        io::CoalesceRequest req{};
        req.ranges      = raw;
        req.range_count = 2u;
        req.limits      = &lim;

        const std::size_t exact_scratch = io::coalesce_scratch_bytes(2u, 1u, 0u, 257u);
        AlignedBuf scratch(exact_scratch);
        std::vector<lynx_range_t>  exact(8u);
        std::vector<lynx_source_t> sources(300u);
        std::vector<lynx_piece_t>  map(300u);
        io::CoalesceOutputs out{};
        out.exact = exact.data(); out.exact_cap = exact.size();
        out.sources = sources.data(); out.sources_cap = sources.size();
        out.map = map.data(); out.map_cap = map.size();

        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 257u ||
            out.source_count != 258u ||
            out.map_count != 258u ||
            !verify_piece_bijection(out, nullptr, 0u, "p1_4_exact_257")) {
            std::fprintf(stderr, "FAIL [p1_4_exact_257]\n");
            return false;
        }
    }

    /* 4. [P1-5] 1 MiB + 11 1B resident ranges + 4 KiB sector/max_transfer -> 278 pieces fits default scratch! */
    {
        const lynx_range_t raw[] = {
            {0u, LYNX_STORED, 0u, 1048576u},
        };
        lynx_range_t res[11]{};
        for (std::size_t i = 0u; i < 11u; ++i) {
            res[i] = {0u, LYNX_STORED, 1u + 2u * i, 1u};
        }
        lynx_io_limits_t lim{};
        lim.struct_size    = sizeof(lim);
        lim.policy         = LYNX_IO_MIN_BYTES;
        lim.sector_bytes   = 4096u;
        lim.max_transfer   = 4096u;
        lim.resident       = res;
        lim.resident_count = 11u;
        io::CoalesceRequest req{};
        req.ranges      = raw;
        req.range_count = 1u;
        req.limits      = &lim;

        AlignedBuf scratch(io::coalesce_scratch_bytes(1u, 11u, 0u, 0u));
        std::vector<lynx_range_t>  exact(8u);
        std::vector<lynx_source_t> sources(300u);
        std::vector<lynx_piece_t>  map(300u);
        io::CoalesceOutputs out{};
        out.exact = exact.data(); out.exact_cap = exact.size();
        out.sources = sources.data(); out.sources_cap = sources.size();
        out.map = map.data(); out.map_cap = map.size();

        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 256u ||
            out.source_count != 267u ||
            out.map_count != 278u ||
            !verify_piece_bijection(out, nullptr, 0u, "p1_5_278_pieces")) {
            std::fprintf(stderr, "FAIL [p1_5_278_pieces]\n");
            return false;
        }
    }

    /* 5. [P1-6] Post-split extent reduction bridges beyond single max_transfer when it reduces split count! */
    {
        /* 5a. Exact trigger: [0, 5*4K) + [6*4K, 7*4K), max_transfer=4*4K, max_extents_per_helper=2 -> 2 reads! */
        const lynx_range_t raw[] = {
            {0u, LYNX_STORED, 0u,       5u * 4096u},
            {0u, LYNX_STORED, 6u * 4096u, 4096u},
        };
        lynx_io_limits_t lim{};
        lim.struct_size            = sizeof(lim);
        lim.policy                 = LYNX_IO_MIN_BYTES;
        lim.sector_bytes           = 4096u;
        lim.max_transfer           = 4u * 4096u;
        lim.max_extents_per_helper = 2u;
        io::CoalesceRequest req{};
        req.ranges      = raw;
        req.range_count = 2u;
        req.limits      = &lim;

        AlignedBuf scratch(io::coalesce_scratch_bytes(2u, 0u, 0u, 0u));
        lynx_range_t  exact[8]{};
        lynx_source_t sources[8]{};
        lynx_piece_t  map[16]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 8u;
        out.map = map; out.map_cap = 16u;

        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 2u ||
            out.sources[0].off != 0u || out.sources[0].len != 16384u ||
            out.sources[1].off != 16384u || out.sources[1].len != 12288u ||
            !verify_piece_bijection(out, nullptr, 0u, "p1_6_post_split_pair")) {
            std::fprintf(stderr, "FAIL [p1_6_post_split_pair]\n");
            return false;
        }

        /* 5b. Triple-span merge: [0,2), [3,5), [6,8) in 4K units, max_transfer=4*4K, max_extents_per_helper=2 */
        const lynx_range_t raw3[] = {
            {0u, LYNX_STORED, 0u,         2u * 4096u},
            {0u, LYNX_STORED, 3u * 4096u, 2u * 4096u},
            {0u, LYNX_STORED, 6u * 4096u, 2u * 4096u},
        };
        req.ranges      = raw3;
        req.range_count = 3u;
        AlignedBuf scratch3(io::coalesce_scratch_bytes(3u, 0u, 0u, 0u));
        if (io::coalesce_io_ranges(&req, scratch3.ptr, scratch3.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 2u ||
            out.sources[0].off != 0u || out.sources[0].len != 16384u ||
            out.sources[1].off != 16384u || out.sources[1].len != 16384u ||
            !verify_piece_bijection(out, nullptr, 0u, "p1_6_post_split_triple")) {
            std::fprintf(stderr, "FAIL [p1_6_post_split_triple]\n");
            return false;
        }
    }

    /* 6. [P1-7] Equal packing BEFORE max_transfer splitting, multi-align deficits & mutually attainable target! */
    {
        /* 6a. Helper 0 = 8 KiB, Helper 1 = 4 KiB, max_transfer = 4 KiB, LYNX_EQUAL_PACKED */
        const lynx_range_t raw[] = {
            {0u, LYNX_STORED, 0u, 8192u},
            {1u, LYNX_STORED, 0u, 4096u},
        };
        lynx_io_limits_t lim{};
        lim.struct_size  = sizeof(lim);
        lim.policy       = LYNX_IO_MIN_BYTES;
        lim.sector_bytes = 4096u;
        lim.max_transfer = 4096u;
        io::CoalesceRequest req{};
        req.ranges        = raw;
        req.range_count   = 2u;
        req.limits        = &lim;
        req.shard_bytes   = 16384u;
        req.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch(io::coalesce_scratch_bytes(2u, 0u, 0u, 0u));
        lynx_range_t  exact[8]{};
        lynx_source_t sources[8]{};
        lynx_piece_t  map[16]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 8u;
        out.map = map; out.map_cap = 16u;

        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 4u ||
            out.stats.physical_bytes != 16384u ||
            !verify_piece_bijection(out, nullptr, 0u, "p1_7_pre_split_eq")) {
            std::fprintf(stderr, "FAIL [p1_7_pre_split_eq]\n");
            return false;
        }

        /* 6b. 12 KiB deficit across 8 KiB-aligned region (8 KiB spare) + 4 KiB-aligned region (4 KiB spare)! */
        const lynx_region_t regs[] = {
            /* Node 0: [0, 24 KiB) @ 4 KiB align */
            {0u, 0u, 4096u, 4096u, 0u, 24576u, 0u, 0u, 24576u, 0u},
            /* Node 1 Region A: [0, 16 KiB) @ 8 KiB align */
            {1u, 1u, 8192u, 4096u, 0u, 16384u, 0u, 0u, 16384u, 0u},
            /* Node 1 Region B: [16 KiB, 24 KiB) @ 4 KiB align */
            {1u, 2u, 4096u, 4096u, 16384u, 8192u, 0u, 0u, 8192u, 0u},
        };
        const lynx_range_t raw_ma[] = {
            {0u, LYNX_STORED, 0u,     24576u}, /* 24 KiB */
            {1u, LYNX_STORED, 0u,     8192u},  /* 8 KiB in Region A (8 KiB spare) */
            {1u, LYNX_STORED, 16384u, 4096u},  /* 4 KiB in Region B (4 KiB spare) -> deficit 12 KiB */
        };
        lynx_io_limits_t lim_ma{};
        lim_ma.struct_size  = sizeof(lim_ma);
        lim_ma.policy       = LYNX_IO_MIN_BYTES;
        lim_ma.sector_bytes = 4096u;
        lim_ma.regions      = regs;
        lim_ma.region_count = 3u;
        io::CoalesceRequest req_ma{};
        req_ma.ranges        = raw_ma;
        req_ma.range_count   = 3u;
        req_ma.limits        = &lim_ma;
        req_ma.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch_ma(io::coalesce_scratch_bytes(3u, 0u, 3u, 0u));
        if (io::coalesce_io_ranges(&req_ma, scratch_ma.ptr, scratch_ma.bytes, &out) != LYNX_SUCCESS ||
            out.stats.physical_bytes != 49152u ||
            out.stats.max_helper_bytes != 24576u ||
            !verify_piece_bijection(out, regs, 3u, "p1_7_multi_align_12k")) {
            std::fprintf(stderr, "FAIL [p1_7_multi_align_12k]\n");
            return false;
        }

        /* 6c. Mutually attainable target bump: Node 0=12 KiB @ 4 KiB align, Node 1=8 KiB @ 8 KiB align -> 16 KiB! */
        const lynx_region_t regs_bump[] = {
            {0u, 0u, 4096u, 4096u, 0u, 16384u, 0u, 0u, 16384u, 0u},
            {1u, 1u, 8192u, 4096u, 0u, 16384u, 0u, 0u, 16384u, 0u},
        };
        const lynx_range_t raw_bump[] = {
            {0u, LYNX_STORED, 0u, 12288u},
            {1u, LYNX_STORED, 0u, 8192u},
        };
        lim_ma.regions      = regs_bump;
        lim_ma.region_count = 2u;
        req_ma.ranges       = raw_bump;
        req_ma.range_count  = 2u;
        if (io::coalesce_io_ranges(&req_ma, scratch_ma.ptr, scratch_ma.bytes, &out) != LYNX_SUCCESS ||
            out.stats.physical_bytes != 32768u ||
            out.stats.max_helper_bytes != 16384u ||
            !verify_piece_bijection(out, regs_bump, 2u, "p1_7_mutual_target_16k")) {
            std::fprintf(stderr, "FAIL [p1_7_mutual_target_16k]\n");
            return false;
        }
    }

    /* 7. [P2-5] Overlap between scratch / output / input buffers -> LYNX_OVERLAP with ZERO mutations! */
    {
        const lynx_range_t raw[] = {{0u, LYNX_STORED, 0u, 4096u}};
        lynx_io_limits_t lim{};
        lim.struct_size  = sizeof(lim);
        lim.policy       = LYNX_IO_MIN_BYTES;
        lim.sector_bytes = 4096u;
        lim.max_read     = 1024u; /* Would fail late if scratch were touched! */
        io::CoalesceRequest req{};
        req.ranges      = raw;
        req.range_count = 1u;
        req.limits      = &lim;

        AlignedBuf scratch(io::coalesce_scratch_bytes(1u, 0u, 0u, 0u));
        std::memset(scratch.ptr, 0x3C, scratch.bytes);
        std::vector<uint8_t> snap(scratch.bytes, 0x3Cu);

        lynx_source_t sources[4]{};
        lynx_piece_t  map[4]{};
        io::CoalesceOutputs out{};
        out.exact       = static_cast<lynx_range_t*>(scratch.ptr); /* Overlapping scratch! */
        out.exact_cap   = 4u;
        out.sources     = sources; out.sources_cap = 4u;
        out.map         = map;     out.map_cap     = 4u;
        out.exact_count = 55u;

        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_OVERLAP ||
            out.exact_count != 55u ||
            std::memcmp(scratch.ptr, snap.data(), scratch.bytes) != 0) {
            std::fprintf(stderr, "FAIL [p2_5_scratch_overlap]\n");
            return false;
        }
    }

    /* 8. [P2-6] LYNX_EQUAL_PACKED & LYNX_WHOLE_HELPERS interaction with LYNX_RESIDENT helpers. */
    {
        const lynx_range_t raw[] = {
            {0u, LYNX_STORED, 0u, 4096u},
            {1u, LYNX_STORED, 0u, 8192u},
        };
        const lynx_range_t res[] = {
            {0u, LYNX_STORED, 0u, 4096u}, /* Helper 0 fully resident for its 4K request! */
        };
        lynx_io_limits_t lim{};
        lim.struct_size    = sizeof(lim);
        lim.policy         = LYNX_IO_MIN_BYTES;
        lim.sector_bytes   = 4096u;
        lim.resident       = res;
        lim.resident_count = 1u;
        io::CoalesceRequest req{};
        req.ranges        = raw;
        req.range_count   = 2u;
        req.limits        = &lim;
        req.shard_bytes   = 16384u;
        req.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch(io::coalesce_scratch_bytes(2u, 1u, 0u, 0u));
        lynx_range_t  exact[8]{};
        lynx_source_t sources[8]{};
        lynx_piece_t  map[16]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 8u;
        out.map = map; out.map_cap = 16u;

        /* 8a. Helper 0 gets a 4 KiB padding read (4K res + 4K read == 8K packed == Helper 1's 8K read)! */
        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.cached_bytes != 4096u ||
            out.stats.physical_bytes != 12288u ||
            !verify_piece_bijection(out, nullptr, 0u, "p2_6_eq_packed_resident")) {
            std::fprintf(stderr, "FAIL [p2_6_eq_packed_resident]\n");
            return false;
        }

        /* 8b. Under EXACT, unequal resident-only vs read helper MUST fail LYNX_IO_BUDGET_EXCEEDED! */
        lim.policy = LYNX_IO_EXACT;
        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_IO_BUDGET_EXCEEDED) {
            std::fprintf(stderr, "FAIL [p2_6_eq_packed_resident_exact_reject]\n");
            return false;
        }

        /* 8c. LYNX_WHOLE_HELPERS expands partially-resident Helper 0 (only 4K of 16K resident) to 16K read! */
        lim.policy        = LYNX_IO_MIN_BYTES;
        req.request_flags = LYNX_WHOLE_HELPERS | LYNX_EQUAL_PACKED;
        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.cached_bytes != 0u ||
            out.stats.physical_bytes != 32768u ||
            out.stats.read_count != 2u ||
            !verify_piece_bijection(out, nullptr, 0u, "p2_6_whole_partial_res")) {
            std::fprintf(stderr, "FAIL [p2_6_whole_partial_res]\n");
            return false;
        }

        /* 8d. Combined LYNX_WHOLE_HELPERS | LYNX_EQUAL_PACKED with 100%-resident Helper 0 (full 16K) -> 0 disk reads on Helper 0! */
        const lynx_range_t raw_full[] = {
            {0u, LYNX_STORED, 0u, 16384u},
            {1u, LYNX_STORED, 0u, 4096u},
        };
        const lynx_range_t res_full[] = {
            {0u, LYNX_STORED, 0u, 16384u},
        };
        lim.resident = res_full;
        req.ranges   = raw_full;
        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.cached_bytes != 16384u ||
            out.stats.physical_bytes != 16384u ||
            out.stats.read_count != 1u ||
            !verify_piece_bijection(out, nullptr, 0u, "p2_6_whole_full_res")) {
            std::fprintf(stderr, "FAIL [p2_6_whole_full_res]\n");
            return false;
        }
    }

    /* 9. [P2-7] Per-rack cost selection via node_racks + costs[] in LYNX_IO_MIN_ESTIMATED_TIME! */
    {
        /* Both nodes have 8 KiB gap ([0,4K) and [12K,16K)).
           Rack 10 (Node 0): 10 us @ 2 GB/s -> break-even 20 KiB -> MERGES to 1 read (16 KiB).
           Rack 20 (Node 1):  1 us @ 2 GB/s -> break-even  2 KiB -> KEEPS 2 reads (8 KiB). */
        const lynx_range_t raw[] = {
            {0u, LYNX_STORED, 0u,     64u},
            {0u, LYNX_STORED, 12288u, 64u},
            {1u, LYNX_STORED, 0u,     64u},
            {1u, LYNX_STORED, 12288u, 64u},
        };
        const lynx_cost_t costs[2] = {
            {10u, 0u, 0u, 0u, 10000u, UINT64_C(2000000000)},
            {20u, 0u, 0u, 0u,  1000u, UINT64_C(2000000000)},
        };
        const uint32_t node_racks[2] = {10u, 20u};
        lynx_io_limits_t lim{};
        lim.struct_size  = sizeof(lim);
        lim.policy       = LYNX_IO_MIN_ESTIMATED_TIME;
        lim.sector_bytes = 4096u;
        lim.costs        = costs;
        lim.cost_count   = 2u;
        io::CoalesceRequest req{};
        req.ranges          = raw;
        req.range_count     = 4u;
        req.limits          = &lim;
        req.node_racks      = node_racks;
        req.node_rack_count = 2u;

        AlignedBuf scratch(io::coalesce_scratch_bytes(4u, 0u, 0u, 0u));
        lynx_range_t  exact[8]{};
        lynx_source_t sources[8]{};
        lynx_piece_t  map[16]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 8u;
        out.map = map; out.map_cap = 16u;

        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 3u ||
            out.stats.physical_bytes != 24576u || /* 16384 (node 0) + 4096 + 4096 (node 1) */
            out.sources[0].node != 0u || out.sources[0].off != 0u || out.sources[0].len != 16384u ||
            out.sources[1].node != 1u || out.sources[1].off != 0u || out.sources[1].len != 4096u ||
            out.sources[2].node != 1u || out.sources[2].off != 12288u || out.sources[2].len != 4096u ||
            !verify_piece_bijection(out, nullptr, 0u, "p2_7_per_rack_costs")) {
            std::fprintf(stderr, "FAIL [p2_7_per_rack_costs]\n");
            return false;
        }
    }

    /* 10. [P2-8] Nonzero reserved fields rejected with LYNX_INVALID_ARGUMENT! */
    {
        const lynx_range_t raw[] = {{0u, LYNX_STORED, 0u, 4096u}};
        AlignedBuf scratch(io::coalesce_scratch_bytes(1u, 0u, 0u, 0u));
        lynx_range_t exact[4]{}; lynx_source_t sources[4]{}; lynx_piece_t map[4]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 4u;
        out.sources = sources; out.sources_cap = 4u;
        out.map = map; out.map_cap = 4u;

        io::CoalesceRequest req{};
        req.ranges = raw; req.range_count = 1u; req.reserved = 1u;
        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_INVALID_ARGUMENT) {
            std::fprintf(stderr, "FAIL [p2_8_req_reserved]\n");
            return false;
        }
        req.reserved = 0u;
        lynx_io_limits_t lim{};
        lim.struct_size = sizeof(lim);
        lim.reserved    = 1u;
        req.limits = &lim;
        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_INVALID_ARGUMENT) {
            std::fprintf(stderr, "FAIL [p2_8_lim_reserved]\n");
            return false;
        }
        lim.reserved = 0u;
        lynx_cost_t bad_cost{};
        bad_cost.reserved = 1u;
        lim.costs = &bad_cost;
        lim.cost_count = 1u;
        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_INVALID_ARGUMENT) {
            std::fprintf(stderr, "FAIL [p2_8_cost_reserved]\n");
            return false;
        }
    }

    return true;
}

bool test_r3_a2_regressions() {
    constexpr uint64_t B = 4096u;

    /* 1. [A2-P1-1] LYNX_WHOLE_HELPERS | LYNX_EQUAL_PACKED MUST emit 0 disk reads on 100%-resident helpers! */
    {
        const lynx_range_t raw[] = {
            {0u, LYNX_STORED, 0u, 4096u},
            {1u, LYNX_STORED, 0u, 4096u},
        };
        const lynx_range_t res[] = {
            {0u, LYNX_STORED, 0u, 16384u},
        };
        lynx_io_limits_t lim{};
        lim.struct_size    = sizeof(lim);
        lim.policy         = LYNX_IO_MIN_BYTES;
        lim.sector_bytes   = 4096u;
        lim.resident       = res;
        lim.resident_count = 1u;
        io::CoalesceRequest req{};
        req.ranges        = raw;
        req.range_count   = 2u;
        req.limits        = &lim;
        req.shard_bytes   = 16384u;
        req.request_flags = LYNX_WHOLE_HELPERS | LYNX_EQUAL_PACKED;

        AlignedBuf scratch(io::coalesce_scratch_bytes(2u, 1u, 0u, 0u));
        lynx_range_t exact[8]{}; lynx_source_t sources[8]{}; lynx_piece_t map[16]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 8u;
        out.map = map; out.map_cap = 16u;

        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 1u ||
            out.stats.physical_bytes != 16384u ||
            out.stats.cached_bytes != 4096u ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_p1_1_whole_eq_full_res")) {
            std::fprintf(stderr, "FAIL [a2_p1_1_whole_eq_full_res]\n");
            return false;
        }
        uint64_t n0_read = 0u, n0_res = 0u, n1_read = 0u;
        for (std::size_t s = 0u; s < out.source_count; ++s) {
            if (out.sources[s].node == 0u && out.sources[s].kind == LYNX_READ) n0_read += out.sources[s].len;
            if (out.sources[s].node == 0u && out.sources[s].kind == LYNX_RESIDENT) n0_res += out.sources[s].len;
            if (out.sources[s].node == 1u && out.sources[s].kind == LYNX_READ) n1_read += out.sources[s].len;
        }
        if (n0_read != 0u || n0_res != 16384u || n1_read != 16384u) {
            std::fprintf(stderr, "FAIL [a2_p1_1_zero_disk_read_invariant]\n");
            return false;
        }

        /* 1b. Sub-sector request [0, 1000) on 100%-resident 16384 B shard also succeeds with 0 disk reads! */
        const lynx_range_t raw_sub[] = {
            {0u, LYNX_STORED, 0u, 1000u},
            {1u, LYNX_STORED, 0u, 1000u},
        };
        req.ranges = raw_sub;
        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 1u ||
            out.stats.physical_bytes != 16384u ||
            out.stats.cached_bytes != 1000u ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_p1_1_subsector_full_res")) {
            std::fprintf(stderr, "FAIL [a2_p1_1_subsector_full_res]\n");
            return false;
        }

        /* 1c. Unaligned shard_bytes=5000 (Node 1 reads 8192 B, Node 0 only has 5000 B resident) -> REJECT! */
        const lynx_range_t res_5000[] = {{0u, LYNX_STORED, 0u, 5000u}};
        lim.resident    = res_5000;
        req.ranges      = raw;
        req.shard_bytes = 5000u;
        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_IO_BUDGET_EXCEEDED) {
            std::fprintf(stderr, "FAIL [a2_p1_1_unaligned_5000_reject]\n");
            return false;
        }
    }

    /* 2. [A2-P1-2] LYNX_EQUAL_PACKED MUST NOT bridge original gaps exceeding max_gap! */
    {
        const lynx_range_t raw[] = {
            {0u, LYNX_STORED, 0u,     B},
            {0u, LYNX_STORED, 3u * B, B},
            {1u, LYNX_STORED, 0u,     4u * B},
        };
        lynx_io_limits_t lim{};
        lim.struct_size  = sizeof(lim);
        lim.policy       = LYNX_IO_MIN_BYTES;
        lim.sector_bytes = static_cast<uint32_t>(B);
        lim.max_gap      = B;
        io::CoalesceRequest req{};
        req.ranges        = raw;
        req.range_count   = 3u;
        req.limits        = &lim;
        req.shard_bytes   = 6u * B;
        req.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch(io::coalesce_scratch_bytes(3u, 0u, 0u, 0u));
        lynx_range_t exact[8]{}; lynx_source_t sources[8]{}; lynx_piece_t map[16]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 8u;
        out.map = map; out.map_cap = 16u;

        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.physical_bytes != 8u * B ||
            out.stats.read_count != 3u || /* Node 0 MUST remain 2 separate reads (gap [B, 3B) NOT bridged!) */
            !verify_piece_bijection(out, nullptr, 0u, "a2_p1_2_preserve_max_gap")) {
            std::fprintf(stderr, "FAIL [a2_p1_2_preserve_max_gap]\n");
            return false;
        }
        /* Confirm no source on node 0 spans across [B, 3B). */
        for (std::size_t s = 0u; s < out.source_count; ++s) {
            if (out.sources[s].node == 0u &&
                out.sources[s].off <= B && (out.sources[s].off + out.sources[s].len) >= 3u * B) {
                std::fprintf(stderr, "FAIL [a2_p1_2_gap_was_bridged]\n");
                return false;
            }
        }
    }

    /* 3. [A2-P1-3] Contiguous-partition DP solves [0,1),[4,5),[6,7),[10,11) @ max_transfer=5B in 2 reads! */
    {
        const lynx_range_t raw[] = {
            {0u, LYNX_STORED, 0u,      B},
            {0u, LYNX_STORED, 4u * B,  B},
            {0u, LYNX_STORED, 6u * B,  B},
            {0u, LYNX_STORED, 10u * B, B},
        };
        lynx_io_limits_t lim{};
        lim.struct_size            = sizeof(lim);
        lim.policy                 = LYNX_IO_MIN_BYTES;
        lim.sector_bytes           = static_cast<uint32_t>(B);
        lim.max_transfer           = 5u * B;
        lim.max_extents_per_helper = 2u;
        io::CoalesceRequest req{};
        req.ranges      = raw;
        req.range_count = 4u;
        req.limits      = &lim;

        AlignedBuf scratch(io::coalesce_scratch_bytes(4u, 0u, 0u, 0u));
        lynx_range_t exact[8]{}; lynx_source_t sources[8]{}; lynx_piece_t map[16]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 8u;
        out.map = map; out.map_cap = 16u;

        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 2u ||
            out.sources[0].off != 0u || out.sources[0].len != 5u * B ||
            out.sources[1].off != 6u * B || out.sources[1].len != 5u * B ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_p1_3_dp_mandatory")) {
            std::fprintf(stderr, "FAIL [a2_p1_3_dp_mandatory]\n");
            return false;
        }
        /* Also under LYNX_IO_MIN_REQUESTS without explicit extent limit -> optimal 2 reads! */
        lim.policy = LYNX_IO_MIN_REQUESTS;
        lim.max_extents_per_helper = 0u;
        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 2u ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_p1_3_dp_min_requests")) {
            std::fprintf(stderr, "FAIL [a2_p1_3_dp_min_requests]\n");
            return false;
        }
    }

    /* 4. [A2-P1-4] Mandatory limits & LYNX_EQUAL_PACKED take precedence over optional proactive merges! */
    {
        /* 4a. MIN_REQUESTS + max_extents_per_helper=2 + overread_budget=2B */
        const lynx_range_t raw_a[] = {
            {0u, LYNX_STORED, 0u,     B},
            {0u, LYNX_STORED, 2u * B, B},
            {1u, LYNX_STORED, 0u,     B},
            {1u, LYNX_STORED, 3u * B, B},
            {1u, LYNX_STORED, 6u * B, B},
        };
        lynx_io_limits_t lim{};
        lim.struct_size            = sizeof(lim);
        lim.policy                 = LYNX_IO_MIN_REQUESTS;
        lim.sector_bytes           = static_cast<uint32_t>(B);
        lim.max_extents_per_helper = 2u;
        lim.overread_budget        = 2u * B;
        io::CoalesceRequest req{};
        req.ranges      = raw_a;
        req.range_count = 5u;
        req.limits      = &lim;

        AlignedBuf scratch(io::coalesce_scratch_bytes(5u, 0u, 0u, 0u));
        lynx_range_t exact[8]{}; lynx_source_t sources[8]{}; lynx_piece_t map[16]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 8u;
        out.map = map; out.map_cap = 16u;

        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.max_helper_extents != 2u ||
            out.stats.overread_bytes != 2u * B ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_p1_4a_mandatory_before_opt")) {
            std::fprintf(stderr, "FAIL [a2_p1_4a_mandatory_before_opt]\n");
            return false;
        }

        /* 4b. MIN_REQUESTS + LYNX_EQUAL_PACKED + max_read=5B -> rolls back optional merge to feasible 4B! */
        const lynx_range_t raw_b[] = {
            {0u, LYNX_STORED, 0u,     B},
            {0u, LYNX_STORED, 2u * B, B},
            {1u, LYNX_STORED, 0u,     2u * B},
        };
        lynx_io_limits_t lim_b{};
        lim_b.struct_size  = sizeof(lim_b);
        lim_b.policy       = LYNX_IO_MIN_REQUESTS;
        lim_b.sector_bytes = static_cast<uint32_t>(B);
        lim_b.max_read     = 5u * B;
        io::CoalesceRequest req_b{};
        req_b.ranges        = raw_b;
        req_b.range_count   = 3u;
        req_b.limits        = &lim_b;
        req_b.shard_bytes   = 4u * B;
        req_b.request_flags = LYNX_EQUAL_PACKED;

        if (io::coalesce_io_ranges(&req_b, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.physical_bytes != 4u * B ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_p1_4b_rollback_equal_packed")) {
            std::fprintf(stderr, "FAIL [a2_p1_4b_rollback_equal_packed]\n");
            return false;
        }
    }

    /* 5. [A2-P1-5] LYNX_EQUAL_PACKED consumes zero-extent split slack BEFORE crossing max_transfer! */
    {
        const lynx_range_t raw[] = {
            {0u, LYNX_STORED, 0u,     2u * B},
            {0u, LYNX_STORED, 4u * B, B},
            {1u, LYNX_STORED, 0u,     4u * B},
        };
        lynx_io_limits_t lim{};
        lim.struct_size            = sizeof(lim);
        lim.policy                 = LYNX_IO_MIN_BYTES;
        lim.sector_bytes           = static_cast<uint32_t>(B);
        lim.max_transfer           = 2u * B;
        lim.max_extents_per_helper = 2u;
        io::CoalesceRequest req{};
        req.ranges        = raw;
        req.range_count   = 3u;
        req.limits        = &lim;
        req.shard_bytes   = 6u * B;
        req.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch(io::coalesce_scratch_bytes(3u, 0u, 0u, 0u));
        lynx_range_t exact[8]{}; lynx_source_t sources[8]{}; lynx_piece_t map[16]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 8u;
        out.map = map; out.map_cap = 16u;

        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.max_helper_extents != 2u ||
            out.stats.physical_bytes != 8u * B ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_p1_5_split_slack")) {
            std::fprintf(stderr, "FAIL [a2_p1_5_split_slack]\n");
            return false;
        }
    }

    /* 6. [A2-P1-6] Exact 129-helper LYNX_EQUAL_PACKED converges cleanly on pass 129 to target = 384B! */
    {
        std::vector<lynx_range_t> raw(129u);
        std::vector<lynx_region_t> regs;
        regs.reserve(257u);
        for (uint32_t i = 0u; i < 128u; ++i) {
            const uint64_t b = 128u - i;
            raw[i] = {i, LYNX_STORED, 0u, b * B};
            const uint64_t len_a = (b + 254u) * B;
            regs.push_back({i, i * 2u, static_cast<uint32_t>(B), static_cast<uint32_t>(B),
                            0u, len_a, 0u, 0u, len_a, 0u});
            regs.push_back({i, i * 2u + 1u, static_cast<uint32_t>(256u * B), static_cast<uint32_t>(B),
                            len_a, 256u * B, 0u, 0u, 256u * B, 0u});
        }
        raw[128] = {128u, LYNX_STORED, 0u, 256u * B};
        regs.push_back({128u, 256u, static_cast<uint32_t>(B), static_cast<uint32_t>(B),
                        0u, 384u * B, 0u, 0u, 384u * B, 0u});

        lynx_io_limits_t lim{};
        lim.struct_size  = sizeof(lim);
        lim.policy       = LYNX_IO_MIN_BYTES;
        lim.sector_bytes = static_cast<uint32_t>(B);
        lim.regions      = regs.data();
        lim.region_count = regs.size();
        io::CoalesceRequest req{};
        req.ranges        = raw.data();
        req.range_count   = raw.size();
        req.limits        = &lim;
        req.shard_bytes   = 638u * B;
        req.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch(io::coalesce_scratch_bytes(raw.size(), 0u, regs.size(), 0u));
        std::vector<lynx_range_t>  exact(256u);
        std::vector<lynx_source_t> sources(512u);
        std::vector<lynx_piece_t>  map(512u);
        io::CoalesceOutputs out{};
        out.exact = exact.data(); out.exact_cap = exact.size();
        out.sources = sources.data(); out.sources_cap = sources.size();
        out.map = map.data(); out.map_cap = map.size();

        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.max_helper_bytes != 384u * B ||
            out.stats.physical_bytes != UINT64_C(129) * 384u * B ||
            !verify_piece_bijection(out, regs.data(), regs.size(), "a2_p1_6_129_helpers")) {
            std::fprintf(stderr, "FAIL [a2_p1_6_129_helpers]\n");
            return false;
        }
    }

    /* 7. [A2-P2-1] Non-duplicating resident-aware padding (existing span backward & resident-only hole)! */
    {
        const lynx_range_t raw[] = {
            {0u, LYNX_STORED, B, 2u * B},
            {1u, LYNX_STORED, 0u, 3u * B},
        };
        const lynx_range_t res[] = {
            {0u, LYNX_STORED, 2u * B, B},
        };
        lynx_io_limits_t lim{};
        lim.struct_size    = sizeof(lim);
        lim.policy         = LYNX_IO_MIN_BYTES;
        lim.sector_bytes   = static_cast<uint32_t>(B);
        lim.resident       = res;
        lim.resident_count = 1u;
        io::CoalesceRequest req{};
        req.ranges        = raw;
        req.range_count   = 2u;
        req.limits        = &lim;
        req.shard_bytes   = 3u * B;
        req.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch(io::coalesce_scratch_bytes(2u, 1u, 0u, 0u));
        lynx_range_t exact[8]{}; lynx_source_t sources[8]{}; lynx_piece_t map[16]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 8u;
        out.map = map; out.map_cap = 16u;

        /* Node 0 grows BACKWARD to [0, 2B) instead of duplicating resident [2B, 3B)! */
        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.sources[0].node != 0u || out.sources[0].off != 0u || out.sources[0].len != 2u * B ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_p2_1_backward_avoid_res")) {
            std::fprintf(stderr, "FAIL [a2_p2_1_backward_avoid_res]\n");
            return false;
        }

        /* Resident-only Node 0 with [0, B) and [2B, 3B) resident -> padding picks non-resident hole [B, 2B)! */
        const lynx_range_t raw_h[] = {
            {0u, LYNX_STORED, 0u,     B},
            {0u, LYNX_STORED, 2u * B, B},
            {1u, LYNX_STORED, 0u,     3u * B},
        };
        const lynx_range_t res_h[] = {
            {0u, LYNX_STORED, 0u,     B},
            {0u, LYNX_STORED, 2u * B, B},
        };
        lim.resident       = res_h;
        lim.resident_count = 2u;
        req.ranges         = raw_h;
        req.range_count    = 3u;
        AlignedBuf scratch_h(io::coalesce_scratch_bytes(3u, 2u, 0u, 0u));
        if (io::coalesce_io_ranges(&req, scratch_h.ptr, scratch_h.bytes, &out) != LYNX_SUCCESS ||
            out.sources[0].node != 0u || out.sources[0].off != B || out.sources[0].len != B ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_p2_1_hole_avoid_res")) {
            std::fprintf(stderr, "FAIL [a2_p2_1_hole_avoid_res]\n");
            return false;
        }
    }

    /* 8. [A2-P2-2] Implicit shard_bytes = UINT64_MAX with aligned [0, 4096) request succeeds! */
    {
        const lynx_range_t raw[] = {{0u, LYNX_STORED, 0u, B}};
        io::CoalesceRequest req{};
        req.ranges      = raw;
        req.range_count = 1u;
        req.shard_bytes = UINT64_MAX;
        AlignedBuf scratch(io::coalesce_scratch_bytes(1u, 0u, 0u, 0u));
        lynx_range_t exact[4]{}; lynx_source_t sources[4]{}; lynx_piece_t map[4]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 4u;
        out.sources = sources; out.sources_cap = 4u;
        out.map = map; out.map_cap = 4u;
        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.physical_bytes != B ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_p2_2_u64max_shard")) {
            std::fprintf(stderr, "FAIL [a2_p2_2_u64max_shard]\n");
            return false;
        }
    }

    /* 9. [A2-P2-3] Empty request with scratch == &out MUST fail LYNX_OVERLAP without mutating *out! */
    {
        io::CoalesceRequest req{};
        alignas(64) io::CoalesceOutputs out{};
        out.exact_count = 77u;
        if (io::coalesce_io_ranges(&req, &out, sizeof(out), &out) != LYNX_OVERLAP ||
            out.exact_count != 77u) {
            std::fprintf(stderr, "FAIL [a2_p2_3_empty_scratch_overlap]\n");
            return false;
        }
    }

    /* 10. [A2-P2-4] MIN_ESTIMATED_TIME ranks bridges by net time saved across racks (picks Node 1: 95904 ns > 904 ns)! */
    {
        const lynx_range_t raw[] = {
            {0u, LYNX_STORED, 0u,     B},
            {0u, LYNX_STORED, 2u * B, B},
            {1u, LYNX_STORED, 0u,     B},
            {1u, LYNX_STORED, 2u * B, B},
        };
        const lynx_cost_t costs[2] = {
            {0u, 0u, 0u, 0u,   5000u, UINT64_C(1000000000)},
            {1u, 0u, 0u, 0u, 100000u, UINT64_C(1000000000)},
        };
        lynx_io_limits_t lim{};
        lim.struct_size     = sizeof(lim);
        lim.policy          = LYNX_IO_MIN_ESTIMATED_TIME;
        lim.sector_bytes    = static_cast<uint32_t>(B);
        lim.overread_budget = B;
        lim.costs           = costs;
        lim.cost_count      = 2u;
        io::CoalesceRequest req{};
        req.ranges      = raw;
        req.range_count = 4u;
        req.limits      = &lim;

        AlignedBuf scratch(io::coalesce_scratch_bytes(4u, 0u, 0u, 0u));
        lynx_range_t exact[8]{}; lynx_source_t sources[8]{}; lynx_piece_t map[16]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 8u;
        out.map = map; out.map_cap = 16u;

        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 3u ||
            out.sources[0].node != 0u || out.sources[0].len != B ||
            out.sources[1].node != 0u || out.sources[1].len != B ||
            out.sources[2].node != 1u || out.sources[2].len != 3u * B ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_p2_4_net_time_rank")) {
            std::fprintf(stderr, "FAIL [a2_p2_4_net_time_rank]\n");
            return false;
        }
    }

    return true;
}

bool test_r4_a2_regressions() {
    /* 1. [A2-R3-P1-1] Exact Q = 2^31 3-helper trigger (must finish instantly, NOT 536M passes!). */
    {
        /*
         * sector_bytes = 1, 3 helpers with mixed alignment regions:
         *   Node 0: packed = 1 ([0,1) in reg0 of len 2 -> c0 = 1), plus reg1 align=4 len=2^32 (c2 = 2^32)
         *   Node 1: packed = 3 ([0,3) in reg2 of len 4 -> c0 = 1), plus reg3 align=4 len=2^32 (c2 = 2^32)
         *   Node 2: packed = 3 ([0,3) in reg4 of len 2^31+3 -> c0 = 2^31), plus reg5 align=2^31 len=2^31 (c31 = 2^31)
         */
        const uint64_t g31 = UINT64_C(1) << 31u;
        const uint64_t g32 = UINT64_C(1) << 32u;
        /* {node, device, offset_align, mem_align, node_off, len, base, lo, hi, max_transfer} */
        const lynx_region_t regs[] = {
            {0u, 0u, 1u,                        1u, 0u,        2u,       0u, 0u, 2u,       0u},
            {0u, 0u, 4u,                        4u, 10u,       g32,      0u, 0u, g32,      0u},
            {1u, 0u, 1u,                        1u, 0u,        4u,       0u, 0u, 4u,       0u},
            {1u, 0u, 4u,                        4u, 10u,       g32,      0u, 0u, g32,      0u},
            {2u, 0u, 1u,                        1u, 0u,        g31 + 3u, 0u, 0u, g31 + 3u, 0u},
            {2u, 0u, static_cast<uint32_t>(g31), 1u, g31 + 10u, g31,     0u, 0u, g31,      0u},
        };
        const lynx_range_t raw[] = {
            {0u, LYNX_STORED, 0u, 1u},
            {1u, LYNX_STORED, 0u, 3u},
            {2u, LYNX_STORED, 0u, 3u},
        };
        lynx_io_limits_t lim{};
        lim.struct_size  = sizeof(lim);
        lim.policy       = LYNX_IO_MIN_BYTES;
        lim.sector_bytes = 1u;
        lim.regions      = regs;
        lim.region_count = 6u;
        io::CoalesceRequest req{};
        req.ranges        = raw;
        req.range_count   = 3u;
        req.limits        = &lim;
        req.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch(io::coalesce_scratch_bytes(3u, 0u, 6u, 0u));
        lynx_range_t exact[8]{}; lynx_source_t sources[16]{}; lynx_piece_t map[16]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 16u;
        out.map = map; out.map_cap = 16u;

        /* Node 0 mod 4 in {1,2}, Node 1 mod 4 in {3,0} -> disjoint mod 4 -> immediate BUDGET_EXCEEDED! */
        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_IO_BUDGET_EXCEEDED) {
            std::fprintf(stderr, "FAIL [a2_r4_p1_1_q2p31_cyclic_reject]\n");
            return false;
        }
    }

    /* 2. [A2-R3-P1-2 Trigger A] Joint per-helper + global mandatory DP preserves global feasibility! */
    {
        const lynx_range_t raw[] = {
            {0u, LYNX_STORED, 0u, 1u},
            {0u, LYNX_STORED, 3u, 1u},
            {0u, LYNX_STORED, 5u, 1u},
            {0u, LYNX_STORED, 8u, 1u},
        };
        lynx_io_limits_t lim{};
        lim.struct_size            = sizeof(lim);
        lim.policy                 = LYNX_IO_MIN_BYTES;
        lim.sector_bytes           = 1u;
        lim.max_transfer           = 4u;
        lim.max_gap                = 2u;
        lim.overread_budget        = 4u;
        lim.max_extents_per_helper = 3u;
        lim.max_extents            = 2u;
        io::CoalesceRequest req{};
        req.ranges      = raw;
        req.range_count = 4u;
        req.limits      = &lim;

        AlignedBuf scratch(io::coalesce_scratch_bytes(4u, 0u, 0u, 0u));
        lynx_range_t exact[8]{}; lynx_source_t sources[8]{}; lynx_piece_t map[16]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 8u;
        out.map = map; out.map_cap = 16u;

        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 2u ||
            out.stats.overread_bytes != 4u ||
            out.sources[0].off != 0u || out.sources[0].len != 4u ||
            out.sources[1].off != 5u || out.sources[1].len != 4u ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_r4_p1_2a_joint_mandatory")) {
            std::fprintf(stderr, "FAIL [a2_r4_p1_2a_joint_mandatory]\n");
            return false;
        }
    }

    /* 3. [A2-R3-P1-2 Trigger B] Mandatory optimization respects LYNX_EQUAL_PACKED target ceiling! */
    {
        const lynx_range_t raw[] = {
            {0u, LYNX_STORED, 0u, 1u},
            {0u, LYNX_STORED, 2u, 3u},
            {1u, LYNX_STORED, 0u, 1u},
            {1u, LYNX_STORED, 3u, 1u},
        };
        lynx_io_limits_t lim{};
        lim.struct_size  = sizeof(lim);
        lim.policy       = LYNX_IO_MIN_BYTES;
        lim.sector_bytes = 1u;
        lim.max_extents  = 3u;
        lim.max_read     = 8u;
        lim.max_gap      = 2u;
        io::CoalesceRequest req{};
        req.ranges        = raw;
        req.range_count   = 4u;
        req.limits        = &lim;
        req.shard_bytes   = 5u;
        req.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch(io::coalesce_scratch_bytes(4u, 0u, 0u, 0u));
        lynx_range_t exact[8]{}; lynx_source_t sources[8]{}; lynx_piece_t map[16]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 8u;
        out.map = map; out.map_cap = 16u;

        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 3u ||
            out.stats.physical_bytes != 8u ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_r4_p1_2b_eq_packed_ceiling")) {
            std::fprintf(stderr, "FAIL [a2_r4_p1_2b_eq_packed_ceiling]\n");
            return false;
        }
    }

    /* 4. [A2-R3-P1-3] LYNX_IO_MIN_REQUESTS saves all 93 extents (3 helpers x 32 ranges -> 3 reads)! */
    {
        std::vector<lynx_range_t> raw;
        for (uint32_t nd = 0u; nd < 3u; ++nd) {
            for (uint64_t i = 0u; i < 32u; ++i) {
                raw.push_back({nd, LYNX_STORED, 2u * i, 1u});
            }
        }
        lynx_io_limits_t lim{};
        lim.struct_size  = sizeof(lim);
        lim.policy       = LYNX_IO_MIN_REQUESTS;
        lim.sector_bytes = 1u;
        lim.max_gap      = 1u;
        io::CoalesceRequest req{};
        req.ranges      = raw.data();
        req.range_count = raw.size();
        req.limits      = &lim;

        AlignedBuf scratch(io::coalesce_scratch_bytes(raw.size(), 0u, 0u, 0u));
        std::vector<lynx_range_t>  exact(128u);
        std::vector<lynx_source_t> sources(128u);
        std::vector<lynx_piece_t>  map(256u);
        io::CoalesceOutputs out{};
        out.exact = exact.data(); out.exact_cap = exact.size();
        out.sources = sources.data(); out.sources_cap = sources.size();
        out.map = map.data(); out.map_cap = map.size();

        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 3u ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_r4_p1_3_min_requests_93_saved")) {
            std::fprintf(stderr, "FAIL [a2_r4_p1_3_min_requests_93_saved] got read_count=%u\n",
                         out.stats.read_count);
            return false;
        }
    }

    /* 5. [A2-R3-P1-4] Large group (m = 33 > 32) exact savings DP finds feasible 30-read partition! */
    {
        const uint64_t prefix[7] = {0u, 5u, 10u, 14u, 16u, 19u, 22u};
        std::vector<lynx_range_t> raw;
        for (std::size_t i = 0u; i < 7u; ++i) {
            raw.push_back({0u, LYNX_STORED, prefix[i], 1u});
        }
        for (uint64_t i = 0u; i < 26u; ++i) {
            raw.push_back({0u, LYNX_STORED, 28u + 6u * i, 1u});
        }
        lynx_io_limits_t lim{};
        lim.struct_size     = sizeof(lim);
        lim.policy          = LYNX_IO_MIN_BYTES;
        lim.sector_bytes    = 1u;
        lim.max_transfer    = 7u;
        lim.max_gap         = 4u;
        lim.overread_budget = 6u;
        lim.max_extents     = 30u;
        io::CoalesceRequest req{};
        req.ranges      = raw.data();
        req.range_count = raw.size();
        req.limits      = &lim;

        AlignedBuf scratch(io::coalesce_scratch_bytes(raw.size(), 0u, 0u, 0u));
        std::vector<lynx_range_t>  exact(64u);
        std::vector<lynx_source_t> sources(64u);
        std::vector<lynx_piece_t>  map(128u);
        io::CoalesceOutputs out{};
        out.exact = exact.data(); out.exact_cap = exact.size();
        out.sources = sources.data(); out.sources_cap = sources.size();
        out.map = map.data(); out.map_cap = map.size();

        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 30u ||
            out.stats.overread_bytes != 6u ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_r4_p1_4_large_group_33")) {
            std::fprintf(stderr, "FAIL [a2_r4_p1_4_large_group_33]\n");
            return false;
        }
    }

    /* 6. [A2-R3-P1-5 Trigger A] Transient Tier 4 spans (257 > split_cap=256) fit work_span_cap! */
    {
        const lynx_range_t raw[] = {
            {0u, LYNX_STORED, 0u, 257u},
            {1u, LYNX_STORED, 1u, 1u},
        };
        std::vector<lynx_range_t> res;
        for (uint64_t i = 0u; i < 128u; ++i) {
            res.push_back({1u, LYNX_STORED, 2u * i + 1u, 1u});
        }
        lynx_io_limits_t lim{};
        lim.struct_size    = sizeof(lim);
        lim.policy         = LYNX_IO_MIN_BYTES;
        lim.sector_bytes   = 1u;
        lim.resident       = res.data();
        lim.resident_count = res.size();
        io::CoalesceRequest req{};
        req.ranges        = raw;
        req.range_count   = 2u;
        req.limits        = &lim;
        req.shard_bytes   = 257u;
        req.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch(io::coalesce_scratch_bytes(2u, 128u, 0u, 3u));
        lynx_range_t exact[8]{}; lynx_source_t sources[16]{}; lynx_piece_t map[16]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 16u;
        out.map = map; out.map_cap = 16u;

        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 3u ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_r4_p1_5a_work_span_cap")) {
            std::fprintf(stderr, "FAIL [a2_r4_p1_5a_work_span_cap]\n");
            return false;
        }
    }

    /* 7. [A2-R3-P1-5 Trigger B] Tier 4 prefers single contiguous non-resident hole >= want ([2,4))! */
    {
        const lynx_range_t raw[] = {
            {0u, LYNX_STORED, 1u, 1u},
            {1u, LYNX_STORED, 0u, 3u},
        };
        const lynx_range_t res[] = {
            {0u, LYNX_STORED, 1u, 1u},
        };
        lynx_io_limits_t lim{};
        lim.struct_size            = sizeof(lim);
        lim.policy                 = LYNX_IO_MIN_BYTES;
        lim.sector_bytes           = 1u;
        lim.max_extents_per_helper = 1u;
        lim.resident               = res;
        lim.resident_count         = 1u;
        io::CoalesceRequest req{};
        req.ranges        = raw;
        req.range_count   = 2u;
        req.limits        = &lim;
        req.shard_bytes   = 4u;
        req.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch(io::coalesce_scratch_bytes(2u, 1u, 0u, 0u));
        lynx_range_t exact[8]{}; lynx_source_t sources[8]{}; lynx_piece_t map[16]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 8u;
        out.map = map; out.map_cap = 16u;

        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 2u ||
            out.stats.max_helper_extents != 1u ||
            out.sources[0].node != 0u || out.sources[0].off != 2u || out.sources[0].len != 2u ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_r4_p1_5b_single_hole")) {
            std::fprintf(stderr, "FAIL [a2_r4_p1_5b_single_hole]\n");
            return false;
        }
    }

    /* 8. [A2-R3-P1-5 Trigger C] Directional barrier slack grows outer boundary first -> [0,2),[3,5)! */
    {
        const lynx_range_t raw[] = {
            {0u, LYNX_STORED, 1u, 1u},
            {0u, LYNX_STORED, 4u, 1u},
            {1u, LYNX_STORED, 0u, 4u},
        };
        lynx_io_limits_t lim{};
        lim.struct_size            = sizeof(lim);
        lim.policy                 = LYNX_IO_MIN_BYTES;
        lim.sector_bytes           = 1u;
        lim.max_gap                = 1u;
        lim.max_transfer           = 2u;
        lim.max_extents_per_helper = 2u;
        io::CoalesceRequest req{};
        req.ranges        = raw;
        req.range_count   = 3u;
        req.limits        = &lim;
        req.shard_bytes   = 5u;
        req.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch(io::coalesce_scratch_bytes(3u, 0u, 0u, 0u));
        lynx_range_t exact[8]{}; lynx_source_t sources[8]{}; lynx_piece_t map[16]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 8u;
        out.map = map; out.map_cap = 16u;

        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.max_helper_extents != 2u ||
            out.stats.read_count != 4u ||
            out.sources[0].node != 0u || out.sources[0].off != 0u || out.sources[0].len != 2u ||
            out.sources[1].node != 0u || out.sources[1].off != 3u || out.sources[1].len != 2u ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_r4_p1_5c_barrier_slack")) {
            std::fprintf(stderr, "FAIL [a2_r4_p1_5c_barrier_slack]\n");
            return false;
        }
    }

    /* 9. [A2-R3-P1-6 Triggers (a)-(d)] Full rollback, headroom cap & post-equalization objective guard! */
    {
        /* 9a. Workspace exhaustion on optional merge -> rolls back to feasible 4-read baseline! */
        const lynx_region_t regs_a[] = {
            {0u, 0u, 1u, 1u, 0u, 257u, 0u, 0u, 257u, 0u},
            {1u, 0u, 1u, 1u, 0u, 257u, 0u, 0u, 257u, 1u},
        };
        const lynx_range_t raw_a[] = {
            {0u, LYNX_STORED, 0u,   1u},
            {0u, LYNX_STORED, 256u, 1u},
            {1u, LYNX_STORED, 0u,   2u},
        };
        lynx_io_limits_t lim_a{};
        lim_a.struct_size  = sizeof(lim_a);
        lim_a.policy       = LYNX_IO_MIN_REQUESTS;
        lim_a.sector_bytes = 1u;
        lim_a.max_extents  = 4u;
        lim_a.regions      = regs_a;
        lim_a.region_count = 2u;
        io::CoalesceRequest req_a{};
        req_a.ranges        = raw_a;
        req_a.range_count   = 3u;
        req_a.limits        = &lim_a;
        req_a.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch_a(io::coalesce_scratch_bytes(3u, 0u, 2u, 4u));
        lynx_range_t exact[8]{}; lynx_source_t sources[16]{}; lynx_piece_t map[16]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 16u;
        out.map = map; out.map_cap = 16u;

        if (io::coalesce_io_ranges(&req_a, scratch_a.ptr, scratch_a.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 4u ||
            !verify_piece_bijection(out, regs_a, 2u, "a2_r4_p1_6a_ws_rollback")) {
            std::fprintf(stderr, "FAIL [a2_r4_p1_6a_ws_rollback]\n");
            return false;
        }

        /* 9b. 2^64 physical-byte overflow on optional merge -> stays at feasible 4B baseline! */
        const uint64_t half_u64 = UINT64_C(1) << 63u;
        const lynx_range_t raw_b[] = {
            {0u, LYNX_STORED, 0u,            1u},
            {0u, LYNX_STORED, half_u64 - 1u, 1u},
            {1u, LYNX_STORED, 0u,            2u},
        };
        lynx_io_limits_t lim_b{};
        lim_b.struct_size  = sizeof(lim_b);
        lim_b.policy       = LYNX_IO_MIN_REQUESTS;
        lim_b.sector_bytes = 1u;
        io::CoalesceRequest req_b{};
        req_b.ranges        = raw_b;
        req_b.range_count   = 3u;
        req_b.limits        = &lim_b;
        req_b.shard_bytes   = half_u64;
        req_b.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch_b(io::coalesce_scratch_bytes(3u, 0u, 0u, 0u));
        if (io::coalesce_io_ranges(&req_b, scratch_b.ptr, scratch_b.bytes, &out) != LYNX_SUCCESS ||
            out.stats.physical_bytes != 4u ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_r4_p1_6b_ovf_rollback")) {
            std::fprintf(stderr, "FAIL [a2_r4_p1_6b_ovf_rollback]\n");
            return false;
        }

        /* 9c. Representable uint64_t physical-byte headroom (cur_phys == UINT64_MAX) -> 0 overflow! */
        const lynx_range_t raw_c[] = {
            {0u, LYNX_STORED, 0u, 1u},
            {0u, LYNX_STORED, 2u, 1u},
            {1u, LYNX_STORED, 0u, UINT64_MAX - UINT64_C(2)},
        };
        lynx_io_limits_t lim_c{};
        lim_c.struct_size  = sizeof(lim_c);
        lim_c.policy       = LYNX_IO_MIN_REQUESTS;
        lim_c.sector_bytes = 1u;
        io::CoalesceRequest req_c{};
        req_c.ranges      = raw_c;
        req_c.range_count = 3u;
        req_c.limits      = &lim_c;

        if (io::coalesce_io_ranges(&req_c, scratch_b.ptr, scratch_b.bytes, &out) != LYNX_SUCCESS ||
            out.stats.physical_bytes != UINT64_MAX ||
            out.stats.read_count != 3u ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_r4_p1_6c_u64_headroom")) {
            std::fprintf(stderr, "FAIL [a2_r4_p1_6c_u64_headroom]\n");
            return false;
        }

        /* 9d. MIN_REQUESTS + EQUAL_PACKED retains 4-read baseline instead of worsening to 6 reads! */
        const lynx_region_t regs_d[] = {
            {0u, 0u, 1u, 1u, 0u, 5u, 0u, 0u, 5u, 0u},
            {1u, 0u, 1u, 1u, 0u, 5u, 0u, 0u, 5u, 1u},
        };
        const lynx_range_t raw_d[] = {
            {0u, LYNX_STORED, 0u, 1u},
            {0u, LYNX_STORED, 4u, 1u},
            {1u, LYNX_STORED, 0u, 2u},
        };
        lynx_io_limits_t lim_d{};
        lim_d.struct_size  = sizeof(lim_d);
        lim_d.policy       = LYNX_IO_MIN_REQUESTS;
        lim_d.sector_bytes = 1u;
        lim_d.regions      = regs_d;
        lim_d.region_count = 2u;
        io::CoalesceRequest req_d{};
        req_d.ranges        = raw_d;
        req_d.range_count   = 3u;
        req_d.limits        = &lim_d;
        req_d.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch_d(io::coalesce_scratch_bytes(3u, 0u, 2u, 0u));
        if (io::coalesce_io_ranges(&req_d, scratch_d.ptr, scratch_d.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 4u ||
            out.stats.physical_bytes != 4u ||
            !verify_piece_bijection(out, regs_d, 2u, "a2_r4_p1_6d_no_worse_reads")) {
            std::fprintf(stderr, "FAIL [a2_r4_p1_6d_no_worse_reads] got read_count=%u\n",
                         out.stats.read_count);
            return false;
        }

        /* 9e. MIN_ESTIMATED_TIME + EQUAL_PACKED retains lower-time 4-read baseline over 6-read merge! */
        lim_d.policy = LYNX_IO_MIN_ESTIMATED_TIME;
        if (io::coalesce_io_ranges(&req_d, scratch_d.ptr, scratch_d.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 4u ||
            out.stats.physical_bytes != 4u ||
            !verify_piece_bijection(out, regs_d, 2u, "a2_r4_p1_6e_no_worse_time")) {
            std::fprintf(stderr, "FAIL [a2_r4_p1_6e_no_worse_time] got read_count=%u\n",
                         out.stats.read_count);
            return false;
        }
    }

    /* 10. [A2-R4-P1-1] 128-bit carry wrapping in add_u128 (compute_plan_est_time & compute_eq_target_cap)! */
    {
        /*
         * 10a. Exact carry across 2^64 in compute_plan_est_time:
         *   req_ns = 2^62 - 1, bw = 1e9 (1 ns/B).
         *   Baseline (4 reads, 4B): A = 2*(2^62-1)+2 = 2^63; B = +2*(2^62-1)+2 = (1, 0) [CARRIES!].
         *   Optional (6 reads, 10B): (1, 0x8000000000000004) > (1, 0).
         *   Buggy add_u128 left lo = 0xFFFFFFFFFFFFFFFE > 0x8000000000000004 and picked slower 6-read plan!
         */
        const lynx_region_t regs_c[] = {
            {0u, 0u, 1u, 1u, 0u, 5u, 0u, 0u, 5u, 0u},
            {1u, 0u, 1u, 1u, 0u, 5u, 0u, 0u, 5u, 1u},
        };
        const lynx_range_t raw_c[] = {
            {0u, LYNX_STORED, 0u, 1u},
            {0u, LYNX_STORED, 4u, 1u},
            {1u, LYNX_STORED, 0u, 2u},
        };
        const lynx_cost_t cost_carry[1] = {
            {0u, 0u, 0u, 0u, (UINT64_C(1) << 62u) - UINT64_C(1), UINT64_C(1000000000)},
        };
        lynx_io_limits_t lim_c{};
        lim_c.struct_size  = sizeof(lim_c);
        lim_c.policy       = LYNX_IO_MIN_ESTIMATED_TIME;
        lim_c.sector_bytes = 1u;
        lim_c.regions      = regs_c;
        lim_c.region_count = 2u;
        lim_c.costs        = cost_carry;
        lim_c.cost_count   = 1u;
        io::CoalesceRequest req_c{};
        req_c.ranges        = raw_c;
        req_c.range_count   = 3u;
        req_c.limits        = &lim_c;
        req_c.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch_c(io::coalesce_scratch_bytes(3u, 0u, 2u, 0u));
        lynx_range_t exact[8]{}; lynx_source_t sources[16]{}; lynx_piece_t map[16]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 16u;
        out.map = map; out.map_cap = 16u;

        if (io::coalesce_io_ranges(&req_c, scratch_c.ptr, scratch_c.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 4u ||
            out.stats.physical_bytes != 4u ||
            !verify_piece_bijection(out, regs_c, 2u, "a2_r5_p1_1a_add_u128_time_carry")) {
            std::fprintf(stderr, "FAIL [a2_r5_p1_1a_add_u128_time_carry] got read_count=%u\n",
                         out.stats.read_count);
            return false;
        }

        /*
         * 10b. Exact carry across 2^64 in compute_eq_target_cap:
         *   max_read = UINT64_MAX, sum_res = 2 on 2 helpers -> exact global_t_cap = floor((2^64+1)/2) = 2^63.
         *   Bridging A to packed = 2^63+1 must be rejected as LYNX_IO_BUDGET_EXCEEDED (NOT LYNX_OVERFLOW!).
         */
        const uint64_t half_u64 = UINT64_C(1) << 63u;
        const lynx_range_t raw_cap[] = {
            {0u, LYNX_STORED, 0u,       2u},
            {0u, LYNX_STORED, 2u,       1u},
            {0u, LYNX_STORED, half_u64, 1u},
            {1u, LYNX_STORED, 0u,       half_u64},
        };
        const lynx_range_t res_cap[] = {
            {0u, LYNX_STORED, 0u, 2u},
        };
        lynx_io_limits_t lim_cap{};
        lim_cap.struct_size    = sizeof(lim_cap);
        lim_cap.policy         = LYNX_IO_MIN_BYTES;
        lim_cap.sector_bytes   = 1u;
        lim_cap.max_read       = UINT64_MAX;
        lim_cap.max_extents    = 2u;
        lim_cap.resident       = res_cap;
        lim_cap.resident_count = 1u;
        io::CoalesceRequest req_cap{};
        req_cap.ranges        = raw_cap;
        req_cap.range_count   = 4u;
        req_cap.limits        = &lim_cap;
        req_cap.shard_bytes   = half_u64 + UINT64_C(1);
        req_cap.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch_cap(io::coalesce_scratch_bytes(4u, 1u, 0u, 0u));
        if (io::coalesce_io_ranges(&req_cap, scratch_cap.ptr, scratch_cap.bytes, &out) != LYNX_IO_BUDGET_EXCEEDED) {
            std::fprintf(stderr, "FAIL [a2_r5_p1_1b_add_u128_eq_cap_carry]\n");
            return false;
        }

        /*
         * 10c. [A2-R6-P2-1] Aggregate-bandwidth exact rational comparison in compute_plan_est_time:
         *   req_ns = 1, bw = 2,999,999,996 -> baseline (4 reads, 12B) = 8 + 16/D ns
         *   < optional (3 reads, 15B) = 8 + 20/D ns (per-helper truncation reversed this!).
         */
        const lynx_range_t raw_rat[] = {
            {0u, LYNX_STORED, 0u, 1u},
            {0u, LYNX_STORED, 2u, 3u},
            {1u, LYNX_STORED, 0u, 4u},
            {2u, LYNX_STORED, 0u, 4u},
        };
        const lynx_cost_t cost_rat[1] = {
            {0u, 0u, 0u, 0u, UINT64_C(1), UINT64_C(2999999996)},
        };
        lynx_io_limits_t lim_rat{};
        lim_rat.struct_size  = sizeof(lim_rat);
        lim_rat.policy       = LYNX_IO_MIN_ESTIMATED_TIME;
        lim_rat.sector_bytes = 1u;
        lim_rat.costs        = cost_rat;
        lim_rat.cost_count   = 1u;
        io::CoalesceRequest req_rat{};
        req_rat.ranges        = raw_rat;
        req_rat.range_count   = 4u;
        req_rat.limits        = &lim_rat;
        req_rat.shard_bytes   = 5u;
        req_rat.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch_rat(io::coalesce_scratch_bytes(4u, 0u, 0u, 0u));
        if (io::coalesce_io_ranges(&req_rat, scratch_rat.ptr, scratch_rat.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 4u ||
            out.source_count != 4u ||
            out.map_count != 4u ||
            out.stats.physical_bytes != 12u ||
            out.stats.overread_bytes != 0u ||
            out.stats.max_helper_extents != 2u ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_r7_p2_1_exact_rational_time")) {
            std::fprintf(stderr, "FAIL [a2_r7_p2_1_exact_rational_time] got read_count=%u phys=%llu\n",
                         out.stats.read_count, static_cast<unsigned long long>(out.stats.physical_bytes));
            return false;
        }

        /*
         * 10d. [A2-R7-P2-3] Companion exact-rational witness where sub_as/sub_ys coincide
         * (optional is strictly 1 / bw_bps ns faster, isolating exact_rem/exact_den!).
         */
        const lynx_range_t raw_rat2[] = {
            {0u, LYNX_STORED, 0u,                    1u},
            {0u, LYNX_STORED, UINT64_C(1000000001),  3u},
            {1u, LYNX_STORED, 0u,                    4u},
            {2u, LYNX_STORED, 0u,                    4u},
        };
        const lynx_cost_t cost_rat2[1] = {
            {0u, 0u, 0u, 0u, UINT64_C(1), UINT64_C(3000000000000000001)},
        };
        lynx_io_limits_t lim_rat2{};
        lim_rat2.struct_size  = sizeof(lim_rat2);
        lim_rat2.policy       = LYNX_IO_MIN_ESTIMATED_TIME;
        lim_rat2.sector_bytes = 1u;
        lim_rat2.costs        = cost_rat2;
        lim_rat2.cost_count   = 1u;
        io::CoalesceRequest req_rat2{};
        req_rat2.ranges        = raw_rat2;
        req_rat2.range_count   = 4u;
        req_rat2.limits        = &lim_rat2;
        req_rat2.shard_bytes   = UINT64_C(1000000004);
        req_rat2.request_flags = LYNX_EQUAL_PACKED;

        if (io::coalesce_io_ranges(&req_rat2, scratch_rat.ptr, scratch_rat.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 3u ||
            out.source_count != 3u ||
            out.map_count != 4u ||
            out.stats.physical_bytes != UINT64_C(3000000012) ||
            out.stats.overread_bytes != UINT64_C(3000000000) ||
            out.stats.max_helper_extents != 1u ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_r8_p2_3_isolate_exact_rational")) {
            std::fprintf(stderr, "FAIL [a2_r8_p2_3_isolate_exact_rational] got read_count=%u phys=%llu\n",
                         out.stats.read_count, static_cast<unsigned long long>(out.stats.physical_bytes));
            return false;
        }
    }

    /* 11. [A2-R4-P1-2] Multi-helper Tier 4 fragmentation collapse + force_tier4_collapse retry! */
    {
        /* 11a. Exact 3-helper implicit-shard trigger (shard=6, max_extents=4 -> <= 4 reads!) */
        const lynx_range_t raw[] = {
            {0u, LYNX_STORED, 1u, 1u},
            {1u, LYNX_STORED, 0u, 1u},
            {2u, LYNX_STORED, 0u, 4u},
        };
        const lynx_range_t res[] = {
            {0u, LYNX_STORED, 1u, 1u},
            {0u, LYNX_STORED, 3u, 1u},
            {1u, LYNX_STORED, 0u, 1u},
        };
        lynx_io_limits_t lim{};
        lim.struct_size    = sizeof(lim);
        lim.policy         = LYNX_IO_MIN_BYTES;
        lim.sector_bytes   = 1u;
        lim.max_extents    = 4u;
        lim.resident       = res;
        lim.resident_count = 3u;
        io::CoalesceRequest req{};
        req.ranges        = raw;
        req.range_count   = 3u;
        req.limits        = &lim;
        req.shard_bytes   = 6u;
        req.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch(io::coalesce_scratch_bytes(3u, 3u, 0u, 0u));
        lynx_range_t exact[8]{}; lynx_source_t sources[16]{}; lynx_piece_t map[16]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 16u;
        out.map = map; out.map_cap = 16u;

        if (io::coalesce_io_ranges(&req, scratch.ptr, scratch.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count > 4u ||
            !verify_piece_bijection(out, nullptr, 0u, "a2_r5_p1_2a_multi_helper_tier4")) {
            std::fprintf(stderr, "FAIL [a2_r5_p1_2a_multi_helper_tier4] got read_count=%u\n",
                         out.stats.read_count);
            return false;
        }

        /* 11b. Multi-region case triggering force_tier4_collapse retry across non-empty helpers! */
        const lynx_region_t regs_mr[] = {
            {0u, 0u, 1u, 1u, 0u,  1u, 0u,  0u,  1u, 0u},
            {0u, 0u, 1u, 1u, 10u, 6u, 10u, 10u, 16u, 0u},
            {1u, 0u, 1u, 1u, 0u,  1u, 0u,  0u,  1u, 0u},
            {1u, 0u, 1u, 1u, 10u, 6u, 10u, 10u, 16u, 0u},
            {2u, 0u, 1u, 1u, 0u,  4u, 0u,  0u,  4u, 0u},
        };
        const lynx_range_t raw_mr[] = {
            {0u, LYNX_STORED, 0u, 1u},
            {1u, LYNX_STORED, 0u, 1u},
            {2u, LYNX_STORED, 0u, 4u},
        };
        const lynx_range_t res_mr[] = {
            {0u, LYNX_STORED, 11u, 1u},
            {0u, LYNX_STORED, 13u, 1u},
            {1u, LYNX_STORED, 10u, 1u},
        };
        lynx_io_limits_t lim_mr{};
        lim_mr.struct_size    = sizeof(lim_mr);
        lim_mr.policy         = LYNX_IO_MIN_BYTES;
        lim_mr.sector_bytes   = 1u;
        lim_mr.max_extents    = 6u; /* Pass 1 allows nd0's 6<=6 & sets tier4_multi_used; nd1 hits 7>6 -> forced retry -> 5! */
        lim_mr.regions        = regs_mr;
        lim_mr.region_count   = 5u;
        lim_mr.resident       = res_mr;
        lim_mr.resident_count = 3u;
        io::CoalesceRequest req_mr{};
        req_mr.ranges        = raw_mr;
        req_mr.range_count   = 3u;
        req_mr.limits        = &lim_mr;
        req_mr.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch_mr(io::coalesce_scratch_bytes(3u, 3u, 5u, 0u));
        if (io::coalesce_io_ranges(&req_mr, scratch_mr.ptr, scratch_mr.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 5u ||
            out.source_count != 5u ||
            out.map_count != 3u ||
            out.stats.physical_bytes != 12u ||
            out.stats.overread_bytes != 6u ||
            out.stats.max_helper_extents != 2u ||
            out.sources[1].kind != LYNX_READ || out.sources[1].node != 0u ||
            out.sources[1].region != 1u || out.sources[1].off != 10u || out.sources[1].len != 3u ||
            out.sources[3].kind != LYNX_READ || out.sources[3].node != 1u ||
            out.sources[3].region != 3u || out.sources[3].off != 11u || out.sources[3].len != 3u ||
            !verify_piece_bijection(out, regs_mr, 5u, "a2_r5_p1_2b_force_collapse_retry")) {
            std::fprintf(stderr, "FAIL [a2_r5_p1_2b_force_collapse_retry] got read_count=%u\n",
                         out.stats.read_count);
            return false;
        }

        /* 11c. [A2-R5-P1-1 / A2-R6-P2-2] Public-API Tier 4 split_cap exhaustion -> retry collapses to 254 reads + exact descriptors! */
        const lynx_range_t raw_ws[] = {
            {0u, LYNX_STORED, 0u, 25000u},
            {2u, LYNX_STORED, 0u, 25200u},
        };
        const lynx_range_t res_ws[] = {
            {0u, LYNX_STORED, 0u,     25000u},
            {0u, LYNX_STORED, 25040u, 1u},
            {0u, LYNX_STORED, 25081u, 1u},
            {0u, LYNX_STORED, 25122u, 1u},
            {0u, LYNX_STORED, 25163u, 1u},
        };
        lynx_io_limits_t lim_ws{};
        lim_ws.struct_size    = sizeof(lim_ws);
        lim_ws.policy         = LYNX_IO_MIN_BYTES;
        lim_ws.sector_bytes   = 1u;
        lim_ws.max_transfer   = 100u;
        lim_ws.max_extents    = 0u;
        lim_ws.resident       = res_ws;
        lim_ws.resident_count = 5u;
        io::CoalesceRequest req_ws{};
        req_ws.ranges        = raw_ws;
        req_ws.range_count   = 2u;
        req_ws.limits        = &lim_ws;
        req_ws.shard_bytes   = 25205u;
        req_ws.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch_ws(io::coalesce_scratch_bytes(2u, 5u, 0u, 0u));
        std::vector<lynx_range_t>  ex_ws(16u);
        std::vector<lynx_source_t> src_ws(300u);
        std::vector<lynx_piece_t>  map_ws(300u);
        io::CoalesceOutputs out_ws{};
        out_ws.exact = ex_ws.data(); out_ws.exact_cap = ex_ws.size();
        out_ws.sources = src_ws.data(); out_ws.sources_cap = src_ws.size();
        out_ws.map = map_ws.data(); out_ws.map_cap = map_ws.size();

        if (io::coalesce_io_ranges(&req_ws, scratch_ws.ptr, scratch_ws.bytes, &out_ws) != LYNX_SUCCESS ||
            out_ws.stats.read_count != 254u ||
            out_ws.source_count != 255u ||
            out_ws.map_count != 253u ||
            out_ws.stats.physical_bytes != 25400u ||
            out_ws.stats.overread_bytes != 200u ||
            out_ws.stats.max_helper_extents != 252u ||
            out_ws.sources[0].kind != LYNX_READ || out_ws.sources[0].node != 0u ||
            out_ws.sources[0].off != 0u || out_ws.sources[0].len != 100u ||
            out_ws.sources[1].kind != LYNX_READ || out_ws.sources[1].node != 0u ||
            out_ws.sources[1].off != 100u || out_ws.sources[1].len != 100u ||
            !verify_piece_bijection(out_ws, nullptr, 0u, "a2_r6_p1_1_tier4_ws_retry")) {
            std::fprintf(stderr, "FAIL [a2_r6_p1_1_tier4_ws_retry] got read_count=%u\n",
                         out_ws.stats.read_count);
            return false;
        }

        /* 11d. [A2-R6-P1-1 / A2-R7-P2-2] No resident obstacle on nd0 -> transfer-aware brick ranking strictly decisive! */
        const lynx_region_t regs_mr6[] = {
            {0u, 0u, 1u, 1u, 0u,  1u, 0u,  0u,  1u,  0u},
            {0u, 0u, 1u, 1u, 10u, 6u, 10u, 10u, 16u, 1u}, /* Restrictive max_transfer = 1 */
            {1u, 0u, 1u, 1u, 0u,  1u, 0u,  0u,  1u,  0u},
            {1u, 0u, 1u, 1u, 10u, 6u, 10u, 10u, 16u, 0u},
            {2u, 0u, 1u, 1u, 0u,  4u, 0u,  0u,  4u,  0u},
            {0u, 0u, 1u, 1u, 20u, 3u, 20u, 20u, 23u, 0u}, /* Unlimited [20,23) -> 1 extent! */
        };
        lynx_io_limits_t lim_mr6 = lim_mr;
        lim_mr6.regions        = regs_mr6;
        lim_mr6.region_count   = 6u;
        lim_mr6.resident       = res_mr + 2u; /* Retain only nd1 resident [10,11); nd0 has 0 resident obstacles! */
        lim_mr6.resident_count = 1u;
        io::CoalesceRequest req_mr6 = req_mr;
        req_mr6.limits = &lim_mr6;

        AlignedBuf scratch_mr6(io::coalesce_scratch_bytes(3u, 1u, 6u, 0u));
        if (io::coalesce_io_ranges(&req_mr6, scratch_mr6.ptr, scratch_mr6.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 5u ||
            out.source_count != 5u ||
            out.map_count != 3u ||
            out.stats.physical_bytes != 12u ||
            out.stats.overread_bytes != 6u ||
            out.stats.max_helper_extents != 2u ||
            out.sources[1].kind != LYNX_READ || out.sources[1].node != 0u ||
            out.sources[1].region != 5u || out.sources[1].off != 20u || out.sources[1].len != 3u ||
            out.sources[3].kind != LYNX_READ || out.sources[3].node != 1u ||
            out.sources[3].region != 3u || out.sources[3].off != 11u || out.sources[3].len != 3u ||
            !verify_piece_bijection(out, regs_mr6, 6u, "a2_r7_p1_1_region_rank_max_transfer")) {
            std::fprintf(stderr, "FAIL [a2_r7_p1_1_region_rank_max_transfer] got read_count=%u\n",
                         out.stats.read_count);
            return false;
        }

        /*
         * 11e. [A2-R7-P1-1] Marginal brick decomposition: nd0 deficit=6 across [10,12) (unlim)
         * and [20,25) (max_transfer=4) takes 4B from [20,24) + 2B from [10,12) -> 4 reads (NOT 5+1=5)!
         */
        const lynx_region_t regs_brick[] = {
            {0u, 0u, 1u, 1u, 0u,  1u, 0u,  0u,  1u,  0u},
            {0u, 0u, 1u, 1u, 10u, 2u, 10u, 10u, 12u, 0u},
            {0u, 0u, 1u, 1u, 20u, 5u, 20u, 20u, 25u, 4u},
            {1u, 0u, 1u, 1u, 0u,  7u, 0u,  0u,  7u,  0u},
        };
        const lynx_range_t raw_brick[] = {
            {0u, LYNX_STORED, 0u, 1u},
            {1u, LYNX_STORED, 0u, 7u},
        };
        lynx_io_limits_t lim_brick{};
        lim_brick.struct_size  = sizeof(lim_brick);
        lim_brick.policy       = LYNX_IO_MIN_BYTES;
        lim_brick.sector_bytes = 1u;
        lim_brick.max_extents  = 4u;
        lim_brick.regions      = regs_brick;
        lim_brick.region_count = 4u;
        io::CoalesceRequest req_brick{};
        req_brick.ranges        = raw_brick;
        req_brick.range_count   = 2u;
        req_brick.limits        = &lim_brick;
        req_brick.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch_brick(io::coalesce_scratch_bytes(2u, 0u, 4u, 0u));
        if (io::coalesce_io_ranges(&req_brick, scratch_brick.ptr, scratch_brick.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 4u ||
            out.source_count != 4u ||
            out.map_count != 2u ||
            out.stats.physical_bytes != 14u ||
            out.stats.overread_bytes != 6u ||
            out.stats.max_helper_extents != 3u ||
            out.sources[1].kind != LYNX_READ || out.sources[1].node != 0u ||
            out.sources[1].region != 1u || out.sources[1].off != 10u || out.sources[1].len != 2u ||
            out.sources[2].kind != LYNX_READ || out.sources[2].node != 0u ||
            out.sources[2].region != 2u || out.sources[2].off != 20u || out.sources[2].len != 4u ||
            !verify_piece_bijection(out, regs_brick, 4u, "a2_r8_p1_1_brick_decomposition")) {
            std::fprintf(stderr, "FAIL [a2_r8_p1_1_brick_decomposition] got read_count=%u\n",
                         out.stats.read_count);
            return false;
        }

        /*
         * 11f. [A2-R8-P1-1] Joint-alignment Tier 4 brick selection across mixed alignments:
         *   nd0 deficit=6 across [10,16) (align=2, max_transfer=2) and [20,25) (align=1, max_transfer=4)
         *   picks [10,12) (2B) + [20,24) (4B) -> 4 reads (NOT 6B from [10,16) = 5 > max_extents=4!).
         */
        const lynx_region_t regs_mix[] = {
            {0u, 0u, 1u, 1u, 0u,  1u, 0u,  0u,  1u,  0u},
            {0u, 0u, 2u, 1u, 10u, 6u, 10u, 10u, 16u, 2u},
            {0u, 0u, 1u, 1u, 20u, 5u, 20u, 20u, 25u, 4u},
            {1u, 0u, 1u, 1u, 0u,  7u, 0u,  0u,  7u,  0u},
        };
        lynx_io_limits_t lim_mix = lim_brick;
        lim_mix.regions = regs_mix;
        io::CoalesceRequest req_mix = req_brick;
        req_mix.limits = &lim_mix;

        if (io::coalesce_io_ranges(&req_mix, scratch_brick.ptr, scratch_brick.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 4u ||
            out.source_count != 4u ||
            out.map_count != 2u ||
            out.stats.physical_bytes != 14u ||
            out.stats.overread_bytes != 6u ||
            out.stats.max_helper_extents != 3u ||
            out.sources[1].kind != LYNX_READ || out.sources[1].node != 0u ||
            out.sources[1].region != 1u || out.sources[1].off != 10u || out.sources[1].len != 2u ||
            out.sources[2].kind != LYNX_READ || out.sources[2].node != 0u ||
            out.sources[2].region != 2u || out.sources[2].off != 20u || out.sources[2].len != 4u ||
            !verify_piece_bijection(out, regs_mix, 4u, "a2_r9_p1_1_mixed_align_bricks")) {
            std::fprintf(stderr, "FAIL [a2_r9_p1_1_mixed_align_bricks] got read_count=%u\n",
                         out.stats.read_count);
            return false;
        }

        /*
         * 11g. [A2-R8-P1-2] Hole-aware Tier 4 avoids resident fragmentation under MIN_REQUESTS + max_extents=0:
         *   [10,13) + [20,25) (max_transfer=4) + resident [21,22) -> picks [10,13) + [22,25) (4 reads, 0 res dup!).
         */
        const lynx_region_t regs_hole[] = {
            {0u, 0u, 1u, 1u, 0u,  1u, 0u,  0u,  1u,  0u},
            {0u, 0u, 1u, 1u, 10u, 3u, 10u, 10u, 13u, 0u},
            {0u, 0u, 1u, 1u, 20u, 5u, 20u, 20u, 25u, 4u},
            {1u, 0u, 1u, 1u, 0u,  7u, 0u,  0u,  7u,  0u},
        };
        const lynx_range_t res_hole[] = {
            {0u, LYNX_STORED, 21u, 1u},
        };
        lynx_io_limits_t lim_hole{};
        lim_hole.struct_size    = sizeof(lim_hole);
        lim_hole.policy         = LYNX_IO_MIN_REQUESTS;
        lim_hole.sector_bytes   = 1u;
        lim_hole.max_extents    = 0u;
        lim_hole.regions        = regs_hole;
        lim_hole.region_count   = 4u;
        lim_hole.resident       = res_hole;
        lim_hole.resident_count = 1u;
        io::CoalesceRequest req_hole = req_brick;
        req_hole.limits = &lim_hole;

        AlignedBuf scratch_hole(io::coalesce_scratch_bytes(2u, 1u, 4u, 0u));
        if (io::coalesce_io_ranges(&req_hole, scratch_hole.ptr, scratch_hole.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 4u ||
            out.source_count != 4u ||
            out.map_count != 2u ||
            out.stats.physical_bytes != 14u ||
            out.stats.overread_bytes != 6u ||
            out.stats.max_helper_extents != 3u ||
            out.sources[1].kind != LYNX_READ || out.sources[1].node != 0u ||
            out.sources[1].region != 1u || out.sources[1].off != 10u || out.sources[1].len != 3u ||
            out.sources[2].kind != LYNX_READ || out.sources[2].node != 0u ||
            out.sources[2].region != 2u || out.sources[2].off != 22u || out.sources[2].len != 3u ||
            !verify_piece_bijection(out, regs_hole, 4u, "a2_r9_p1_2_hole_aware_tier4")) {
            std::fprintf(stderr, "FAIL [a2_r9_p1_2_hole_aware_tier4] got read_count=%u\n",
                         out.stats.read_count);
            return false;
        }

        /*
         * 11h. [A2-R8-P2-1] Final-brick tie-break runs even when deficit is an exact multiple of brick_size:
         *   nd0 deficit=6, [10,17) (max_transfer=3) + [20,23) (unlim) + resident [11,12) -> [12,15) + [20,23) (0 res dup!).
         */
        const lynx_region_t regs_tie[] = {
            {0u, 0u, 1u, 1u, 0u,  1u, 0u,  0u,  1u,  0u},
            {0u, 0u, 1u, 1u, 10u, 7u, 10u, 10u, 17u, 3u},
            {0u, 0u, 1u, 1u, 20u, 3u, 20u, 20u, 23u, 0u},
            {1u, 0u, 1u, 1u, 0u,  7u, 0u,  0u,  7u,  0u},
        };
        const lynx_range_t res_tie[] = {
            {0u, LYNX_STORED, 11u, 1u},
        };
        lynx_io_limits_t lim_tie{};
        lim_tie.struct_size    = sizeof(lim_tie);
        lim_tie.policy         = LYNX_IO_MIN_BYTES;
        lim_tie.sector_bytes   = 1u;
        lim_tie.max_extents    = 0u;
        lim_tie.regions        = regs_tie;
        lim_tie.region_count   = 4u;
        lim_tie.resident       = res_tie;
        lim_tie.resident_count = 1u;
        io::CoalesceRequest req_tie = req_brick;
        req_tie.limits = &lim_tie;

        if (io::coalesce_io_ranges(&req_tie, scratch_hole.ptr, scratch_hole.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 4u ||
            out.source_count != 4u ||
            out.map_count != 2u ||
            out.stats.physical_bytes != 14u ||
            out.stats.overread_bytes != 6u ||
            out.stats.max_helper_extents != 3u ||
            out.sources[1].kind != LYNX_READ || out.sources[1].node != 0u ||
            out.sources[1].region != 1u || out.sources[1].off != 12u || out.sources[1].len != 3u ||
            out.sources[2].kind != LYNX_READ || out.sources[2].node != 0u ||
            out.sources[2].region != 2u || out.sources[2].off != 20u || out.sources[2].len != 3u ||
            !verify_piece_bijection(out, regs_tie, 4u, "a2_r9_p2_1_exact_mult_tiebreak")) {
            std::fprintf(stderr, "FAIL [a2_r9_p2_1_exact_mult_tiebreak] got read_count=%u\n",
                         out.stats.read_count);
            return false;
        }

        /*
         * 11h2. [A2-R9-P2-3] Isolates (need_p - 1) / bsz when hole-only needs 3 extents:
         *   nd0 deficit=8, [10,18) (max_transfer=4) + [20,24) (unlim) + res [13,15) -> [10,14) + [20,24)!
         */
        const lynx_region_t regs_tie2[] = {
            {0u, 0u, 1u, 1u, 0u,  1u, 0u,  0u,  1u,  0u},
            {0u, 0u, 1u, 1u, 10u, 8u, 10u, 10u, 18u, 4u},
            {0u, 0u, 1u, 1u, 20u, 4u, 20u, 20u, 24u, 0u},
            {1u, 0u, 1u, 1u, 0u,  9u, 0u,  0u,  9u,  0u},
        };
        const lynx_range_t raw_tie2[] = {
            {0u, LYNX_STORED, 0u, 1u},
            {1u, LYNX_STORED, 0u, 9u},
        };
        const lynx_range_t res_tie2[] = {
            {0u, LYNX_STORED, 13u, 2u},
        };
        lynx_io_limits_t lim_tie2 = lim_tie;
        lim_tie2.regions        = regs_tie2;
        lim_tie2.region_count   = 4u;
        lim_tie2.resident       = res_tie2;
        lim_tie2.resident_count = 1u;
        io::CoalesceRequest req_tie2 = req_tie;
        req_tie2.ranges      = raw_tie2;
        req_tie2.range_count = 2u;
        req_tie2.limits      = &lim_tie2;

        if (io::coalesce_io_ranges(&req_tie2, scratch_hole.ptr, scratch_hole.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 4u ||
            out.source_count != 4u ||
            out.map_count != 2u ||
            out.stats.physical_bytes != 18u ||
            out.stats.overread_bytes != 8u ||
            out.stats.max_helper_extents != 3u ||
            out.sources[1].kind != LYNX_READ || out.sources[1].node != 0u ||
            out.sources[1].region != 1u || out.sources[1].off != 10u || out.sources[1].len != 4u ||
            out.sources[2].kind != LYNX_READ || out.sources[2].node != 0u ||
            out.sources[2].region != 2u || out.sources[2].off != 20u || out.sources[2].len != 4u ||
            !verify_piece_bijection(out, regs_tie2, 4u, "a2_r10_p2_3_isolate_exact_mult")) {
            std::fprintf(stderr, "FAIL [a2_r10_p2_3_isolate_exact_mult] got read_count=%u\n",
                         out.stats.read_count);
            return false;
        }

        /*
         * 11i. [A2-R9-P1-1] Unified Tiers 1-4 leaves [0,1) ungrown and allocates [10,16) in 3 reads
         *   (eager 1B free-slack growth in [0,2) forced deficit=5 -> 4 > max_extents=3!).
         */
        const lynx_region_t regs_uni[] = {
            {0u, 0u, 1u, 1u, 0u,  2u, 0u,  0u,  2u,  0u},
            {0u, 0u, 2u, 1u, 10u, 6u, 10u, 10u, 16u, 6u},
            {0u, 0u, 1u, 1u, 20u, 1u, 20u, 20u, 21u, 0u},
            {1u, 0u, 1u, 1u, 0u,  7u, 0u,  0u,  7u,  0u},
        };
        lynx_io_limits_t lim_uni{};
        lim_uni.struct_size  = sizeof(lim_uni);
        lim_uni.policy       = LYNX_IO_MIN_BYTES;
        lim_uni.sector_bytes = 1u;
        lim_uni.max_extents  = 3u;
        lim_uni.regions      = regs_uni;
        lim_uni.region_count = 4u;
        io::CoalesceRequest req_uni = req_brick;
        req_uni.limits = &lim_uni;

        if (io::coalesce_io_ranges(&req_uni, scratch_brick.ptr, scratch_brick.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 3u ||
            out.source_count != 3u ||
            out.map_count != 2u ||
            out.stats.physical_bytes != 14u ||
            out.stats.overread_bytes != 6u ||
            out.stats.max_helper_extents != 2u ||
            out.sources[0].kind != LYNX_READ || out.sources[0].node != 0u ||
            out.sources[0].region != 0u || out.sources[0].off != 0u || out.sources[0].len != 1u ||
            out.sources[1].kind != LYNX_READ || out.sources[1].node != 0u ||
            out.sources[1].region != 1u || out.sources[1].off != 10u || out.sources[1].len != 6u ||
            !verify_piece_bijection(out, regs_uni, 4u, "a2_r10_p1_1_unified_tiers14")) {
            std::fprintf(stderr, "FAIL [a2_r10_p1_1_unified_tiers14] got read_count=%u\n",
                         out.stats.read_count);
            return false;
        }

        /*
         * 11j. [A2-R9-P2-1] Final-brick win_need_al keeps [10,14) within its 2B non-resident hole:
         *   deficit=8, [10,14) res [10,12), [20,26) res [20,23), [30,32) -> [12,14) + [20,26)!
         */
        const lynx_region_t regs_need[] = {
            {0u, 0u, 1u, 1u, 0u,  1u, 0u,  0u,  1u,  0u},
            {0u, 0u, 1u, 1u, 10u, 4u, 10u, 10u, 14u, 0u},
            {0u, 0u, 1u, 1u, 20u, 6u, 20u, 20u, 26u, 0u},
            {0u, 0u, 1u, 1u, 30u, 2u, 30u, 30u, 32u, 0u},
            {1u, 0u, 1u, 1u, 0u,  9u, 0u,  0u,  9u,  0u},
        };
        const lynx_range_t res_need[] = {
            {0u, LYNX_STORED, 10u, 2u},
            {0u, LYNX_STORED, 20u, 3u},
        };
        lynx_io_limits_t lim_need{};
        lim_need.struct_size    = sizeof(lim_need);
        lim_need.policy         = LYNX_IO_MIN_BYTES;
        lim_need.sector_bytes   = 1u;
        lim_need.max_extents    = 0u;
        lim_need.regions        = regs_need;
        lim_need.region_count   = 5u;
        lim_need.resident       = res_need;
        lim_need.resident_count = 2u;
        io::CoalesceRequest req_need = req_tie2;
        req_need.limits = &lim_need;

        AlignedBuf scratch_need(io::coalesce_scratch_bytes(2u, 2u, 5u, 0u));
        if (io::coalesce_io_ranges(&req_need, scratch_need.ptr, scratch_need.bytes, &out) != LYNX_SUCCESS ||
            out.stats.read_count != 4u ||
            out.source_count != 4u ||
            out.map_count != 2u ||
            out.stats.physical_bytes != 18u ||
            out.stats.overread_bytes != 8u ||
            out.stats.max_helper_extents != 3u ||
            out.sources[1].kind != LYNX_READ || out.sources[1].node != 0u ||
            out.sources[1].region != 1u || out.sources[1].off != 12u || out.sources[1].len != 2u ||
            out.sources[2].kind != LYNX_READ || out.sources[2].node != 0u ||
            out.sources[2].region != 2u || out.sources[2].off != 20u || out.sources[2].len != 6u ||
            !verify_piece_bijection(out, regs_need, 5u, "a2_r10_p2_1_win_need_al")) {
            std::fprintf(stderr, "FAIL [a2_r10_p2_1_win_need_al] got read_count=%u\n",
                         out.stats.read_count);
            return false;
        }
    }

    /* 12. Live p = 31 (2^31) level execution in eq_intersect_cyclic & eq_next_valid_iter (congruent mod 2^30)! */
    {
        const uint64_t g30 = UINT64_C(1) << 30u;
        const uint64_t g31 = UINT64_C(1) << 31u;
        /*
         * Negative p = 31:
         *   Node 0: resident [0, g30) (0 spans, packed = g30), empty reg align=2^31 len=2^31 -> {g30, g30+g31}.
         *   Node 1: physical [0, g31) (packed = g31) in reg align=2^31 len=2*g31 -> {g31, 2*g31}.
         *   Congruent mod 2^30 (both 0 mod 2^30!), disjoint mod 2^31 -> fails ONLY at level p = 31!
         */
        const lynx_region_t regs_31_neg[] = {
            {0u, 0u, static_cast<uint32_t>(g31), 1u, g30, g31,     0u, 0u, g31,     0u},
            {1u, 0u, static_cast<uint32_t>(g31), 1u, 0u,  2u * g31, 0u, 0u, 2u * g31, 0u},
        };
        const lynx_range_t raw_31[] = {
            {0u, LYNX_STORED, 0u, g30},
            {1u, LYNX_STORED, 0u, g31},
        };
        const lynx_range_t res_31[] = {
            {0u, LYNX_STORED, 0u, g30},
        };
        lynx_io_limits_t lim_31{};
        lim_31.struct_size    = sizeof(lim_31);
        lim_31.policy         = LYNX_IO_MIN_BYTES;
        lim_31.sector_bytes   = 1u;
        lim_31.regions        = regs_31_neg;
        lim_31.region_count   = 2u;
        lim_31.resident       = res_31;
        lim_31.resident_count = 1u;
        io::CoalesceRequest req_31{};
        req_31.ranges        = raw_31;
        req_31.range_count   = 2u;
        req_31.limits        = &lim_31;
        req_31.request_flags = LYNX_EQUAL_PACKED;

        AlignedBuf scratch_31(io::coalesce_scratch_bytes(2u, 1u, 3u, 0u));
        lynx_range_t exact[8]{}; lynx_source_t sources[16]{}; lynx_piece_t map[16]{};
        io::CoalesceOutputs out{};
        out.exact = exact; out.exact_cap = 8u;
        out.sources = sources; out.sources_cap = 16u;
        out.map = map; out.map_cap = 16u;

        if (io::coalesce_io_ranges(&req_31, scratch_31.ptr, scratch_31.bytes, &out) != LYNX_IO_BUDGET_EXCEEDED) {
            std::fprintf(stderr, "FAIL [a2_r5_p31_level_reject]\n");
            return false;
        }

        /*
         * Positive p = 31 lift: give Node 1 an extra c_{30} = 2^30 coin (S_{<31} = 2^30).
         * Levels 1..30 pass with d == 0 mod 2^30; level 31 intersects Node 0 (d == 2^30 mod 2^31)
         * with Node 1 (d in [0, 2^30]) -> exact d_min = 2^30 -> target = 3 * 2^30 (3 GiB)!
         */
        const lynx_region_t regs_31_pos[] = {
            {0u, 0u, static_cast<uint32_t>(g31), 1u, g30,      g31,     0u, 0u, g31,     0u},
            {1u, 0u, static_cast<uint32_t>(g31), 1u, 0u,       2u * g31, 0u, 0u, 2u * g31, 0u},
            {1u, 0u, static_cast<uint32_t>(g30), 1u, 2u * g31, g30,     0u, 0u, g30,     0u},
        };
        lim_31.regions      = regs_31_pos;
        lim_31.region_count = 3u;
        if (io::coalesce_io_ranges(&req_31, scratch_31.ptr, scratch_31.bytes, &out) != LYNX_SUCCESS ||
            out.stats.physical_bytes != (g31 + g31 + g30) || /* Node 0 adds 2^31, Node 1 reads 2^31+2^30 -> both packed=3*2^30 */
            !verify_piece_bijection(out, regs_31_pos, 3u, "a2_r5_p31_level_lift")) {
            std::fprintf(stderr, "FAIL [a2_r5_p31_level_lift]\n");
            return false;
        }
    }

    return true;
}

bool test_exact_dp_16k_cell_capacity_regression() {
    /* Feasible 5-extent schedule requiring 16,122 exact-DP cells (< 16,384 kOptCellsMin):
     *   - 4 KiB sectors, max_transfer = 256 sectors, max_extents = 5, overread_budget = 125 sectors.
     *   - Node 0: single sectors at offsets {0, 7}.
     *   - Node 1: 122 single sectors at even offsets 0, 2, ..., 242, followed by four 120-sector
     *     ranges starting at sector offsets 512, 634, 755, and 877.
     * Greedy fallback yields 6 extents and linear DP retry yields 8 extents -> BUDGET_EXCEEDED;
     * full 16,384-cell exact joint DP solves in 5 extents within the 125-sector overread budget. */
    constexpr uint64_t kSec = 4096u;
    lynx_range_t raw[128]{};
    std::size_t idx = 0u;
    raw[idx++] = {0u, LYNX_STORED, 0u * kSec, kSec};
    raw[idx++] = {0u, LYNX_STORED, 7u * kSec, kSec};
    for (uint64_t i = 0u; i < 122u; ++i) {
        raw[idx++] = {1u, LYNX_STORED, (2u * i) * kSec, kSec};
    }
    const uint64_t big_starts[4] = {512u, 634u, 755u, 877u};
    for (uint32_t b = 0u; b < 4u; ++b) {
        raw[idx++] = {1u, LYNX_STORED, big_starts[b] * kSec, 120u * kSec};
    }
    if (idx != 128u) return false;

    /* Reuse one shared workspace buffer across alternating LYNX_EQUAL_PACKED equalization
     * (exercising eq_s_below + EqNodeScratch + EstTimeScratch in opt_raw) and 16,122-cell exact DP
     * (exercising Stage-4 opt_u64 array lifetime restart on the same storage). */
    const lynx_range_t eq_raw[4] = {
        {0u, LYNX_STORED, 0u * kSec, kSec},
        {0u, LYNX_STORED, 2u * kSec, kSec},
        {0u, LYNX_STORED, 5u * kSec, kSec},
        {1u, LYNX_STORED, 0u * kSec, kSec},
    };
    const std::size_t eq_ws = io::coalesce_scratch_bytes(4u, 0u, 0u, 0u);
    const std::size_t dp_ws = io::coalesce_scratch_bytes(idx, 0u, 0u, 0u);
    AlignedBuf scratch((dp_ws > eq_ws) ? dp_ws : eq_ws);

    for (unsigned round = 0u; round < 2u; ++round) {
        for (const LynxIoPolicy eq_pol : {LYNX_IO_MIN_ESTIMATED_TIME, LYNX_IO_MIN_REQUESTS}) {
            lynx_io_limits_t eq_lim{};
            eq_lim.struct_size     = sizeof(eq_lim);
            eq_lim.policy          = eq_pol;
            eq_lim.sector_bytes    = static_cast<uint32_t>(kSec);
            eq_lim.overread_budget = 8u * kSec;

            io::CoalesceRequest eq_req{};
            eq_req.ranges        = eq_raw;
            eq_req.range_count   = 4u;
            eq_req.limits        = &eq_lim;
            eq_req.shard_bytes   = 16u * kSec;
            eq_req.request_flags = LYNX_EQUAL_PACKED;

            lynx_range_t  eq_exact[16]{};
            lynx_source_t eq_sources[16]{};
            lynx_piece_t  eq_map[32]{};
            io::CoalesceOutputs eq_out{};
            eq_out.exact   = eq_exact;   eq_out.exact_cap   = 16u;
            eq_out.sources = eq_sources; eq_out.sources_cap = 16u;
            eq_out.map     = eq_map;     eq_out.map_cap     = 32u;

            if (io::coalesce_io_ranges(&eq_req, scratch.ptr, scratch.bytes, &eq_out) != LYNX_SUCCESS ||
                !verify_piece_bijection(eq_out, nullptr, 0u, "shared_ws_eq_packed")) {
                std::fprintf(stderr, "FAIL [shared_ws_eq_packed]: round=%u pol=%d\n",
                             round, static_cast<int>(eq_pol));
                return false;
            }
        }

        for (const LynxIoPolicy pol : {LYNX_IO_MIN_BYTES, LYNX_IO_MIN_REQUESTS}) {
            lynx_io_limits_t lim{};
            lim.struct_size     = sizeof(lim);
            lim.policy          = pol;
            lim.sector_bytes    = static_cast<uint32_t>(kSec);
            lim.max_extents     = 5u;
            lim.max_transfer    = 256u * kSec;
            lim.overread_budget = 125u * kSec;

            io::CoalesceRequest req{};
            req.ranges      = raw;
            req.range_count = idx;
            req.limits      = &lim;

            lynx_range_t  exact[160]{};
            lynx_source_t sources[32]{};
            lynx_piece_t  map[320]{};
            io::CoalesceOutputs out{};
            out.exact   = exact;   out.exact_cap   = 160u;
            out.sources = sources; out.sources_cap = 32u;
            out.map     = map;     out.map_cap     = 320u;

            const LynxResult rc = io::coalesce_io_ranges(&req, scratch.ptr, dp_ws, &out);
            if (rc != LYNX_SUCCESS ||
                out.stats.read_count > 5u ||
                out.stats.overread_bytes > 125u * kSec ||
                !verify_piece_bijection(out, nullptr, 0u, "exact_dp_16122_cells")) {
                std::fprintf(stderr, "FAIL [exact_dp_16122_cells]: round=%u pol=%d rc=%d reads=%llu overread=%llu\n",
                             round, static_cast<int>(pol), static_cast<int>(rc),
                             static_cast<unsigned long long>(out.stats.read_count),
                             static_cast<unsigned long long>(out.stats.overread_bytes));
                return false;
            }
        }
    }
    return true;
}

} // namespace

int main() {
    if (!test_basic_merge_and_4k_sector()) return 1;
    if (!test_policies_and_budgets()) return 2;
    if (!test_global_max_extents_picks_smallest_gap()) return 3;
    if (!test_odirect_regions_and_subpacket_split()) return 4;
    if (!test_equal_packed_and_whole_helpers()) return 5;
    if (!test_resident_supplied_and_errors()) return 6;
    if (!test_r2_regression_triggers()) return 7;
    if (!test_r3_a2_regressions()) return 8;
    if (!test_r4_a2_regressions()) return 9;
    if (!test_exact_dp_16k_cell_capacity_regression()) return 10;

    std::printf(
        "test_a2_io (C++20): PASS (4 KiB sector coalescing, 4 policies, O_DIRECT [lo,hi) P0-5, "
        "scratch-backed joint DP/knapsack, O(31*N^2) cyclic LYNX_EQUAL_PACKED + 129-helper convergence, "
        "0-disk-read full-resident whole helpers, directional barrier slack & R3/R4 regressions verified)\n");
    return 0;
}
