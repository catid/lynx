/*
 * lynx_io_coalescer.hpp — Three-Level 4 KiB-Aligned Storage I/O Coalescer.
 *
 * Strictly zero inline definitions or templates in this header so every
 * library TU emits 0 .text COMDAT groups and 0 WEAK/UNIQUE FUNC symbols at -O0.
 */

#ifndef LYNX_IO_COALESCER_HPP
#define LYNX_IO_COALESCER_HPP

#include "lynx/lynx.h"

#include <cstddef>
#include <cstdint>

/* Internal device planner constraints, including the engine's optional
 * coalescing strategies and geometry flags. */
typedef uint32_t LynxIoPolicy;
enum {
    LYNX_IO_MIN_BYTES = LYNX_IO_DEVICE,
    LYNX_IO_MIN_REQUESTS = 2, LYNX_IO_MIN_ESTIMATED_TIME = 3,
    LYNX_WHOLE_HELPERS = 2, LYNX_EQUAL_PACKED = 4,
    LYNX_NEW_DATA = 1, LYNX_DATA_XOR = 2, LYNX_PARITY_XOR = 3, LYNX_FRAME = 4, LYNX_SUPPLIED = 3
};

typedef struct lynx_io_limits_t {
    LynxIoPolicy         policy;
    uint32_t             sector_bytes;
    uint32_t             max_extents_per_helper;
    uint32_t             max_extents;
    uint32_t             reserved;
    uint64_t             max_transfer;
    uint64_t             max_gap;
    uint64_t             overread_budget;
    uint64_t             max_read;
    uint64_t             max_helper_read;
    const lynx_region_t *regions;
    size_t               region_count;
    const lynx_range_t  *resident;
    size_t               resident_count;
    const lynx_cost_t   *costs;
    size_t               cost_count;
} lynx_io_limits_t;

namespace lynx_internal {
namespace io {

constexpr uint32_t kDefaultSectorBytes = 4096u;

struct CoalesceRequest {
    const lynx_range_t*     ranges;
    std::size_t             range_count;
    const lynx_io_limits_t* limits;          /* Nullable; defaults to 4 KiB LYNX_IO_MIN_BYTES */
    uint64_t                shard_bytes;     /* 0 = unbounded logical shard size              */
    uint32_t                request_flags;   /* LYNX_WHOLE_HELPERS | LYNX_EQUAL_PACKED        */
    uint32_t                reserved;        /* Must be 0 in v1                               */
    const uint32_t*         node_racks;      /* Optional [node_rack_count] map: node -> rack  */
    std::size_t             node_rack_count; /* Must be 0 iff node_racks == nullptr           */
};

struct CoalesceStats {
    uint32_t    helper_count;
    uint32_t    read_count;
    lynx_mask_t helpers;
    uint64_t    logical_bytes;
    uint64_t    cached_bytes;
    uint64_t    physical_bytes;
    uint64_t    overread_bytes;
    uint64_t    max_helper_bytes;
    uint32_t    max_helper_extents;
    uint32_t    reserved;
};

struct CoalesceOutputs {
    lynx_range_t*  exact;
    std::size_t    exact_cap;
    std::size_t    exact_count;

    lynx_source_t* sources;
    std::size_t    sources_cap;
    std::size_t    source_count;

    lynx_piece_t*  map;
    std::size_t    map_cap;
    std::size_t    map_count;

    CoalesceStats  stats;
};

/*
 * Return exact 64B-aligned temporary scratch size required by coalesce_io_ranges().
 * `max_split_sources` bounds total physical read sources after max_transfer splitting
 * (pass 0 to use the built-in default bound). Returns SIZE_MAX on size_t overflow.
 */
std::size_t coalesce_scratch_bytes(
    std::size_t raw_range_count,
    std::size_t resident_count,
    std::size_t region_count,
    std::size_t max_split_sources) noexcept;

/*
 * Canonicalize logical ranges into Level-1 exact ranges, Level-2 sector-aligned
 * & policy-coalesced physical/resident/supplied sources, and Level-3 many-to-many
 * lynx_piece_t mappings.
 *
 * Contract & Guarantees:
 *   - Strictly BASELINE ISA (0 SIMD) and 0 hidden heap allocations.
 *   - Zero-required v1 reserved fields (CoalesceRequest::reserved,
 *     lynx_io_limits_t::reserved, lynx_cost_t::reserved) fail with
 *     LYNX_INVALID_ARGUMENT if nonzero.
 *   - Outward O_DIRECT alignment strictly validates [region.lo, region.hi) and
 *     fails explicitly with LYNX_IO_BUDGET_EXCEEDED (never silently clamps).
 *   - Cost-table lookup for LYNX_IO_MIN_ESTIMATED_TIME:
 *       * For helper `node`, rack_id = (node_racks != nullptr && node < node_rack_count)
 *         ? node_racks[node] : node.
 *       * Selects the first costs[j] with costs[j].rack == rack_id; if none matches
 *         and cost_count == 1, uses costs[0] as the uniform default; otherwise falls
 *         back to built-in NVMe defaults (10 us, 3.5 GB/s).
 *   - Flag semantics across participating LYNX_STORED helpers (including resident):
 *       * LYNX_WHOLE_HELPERS: every participating LYNX_STORED helper whose full
 *         [0, shard_bytes) shard is NOT 100% resident expands to a whole-shard
 *         aligned physical read (superseding partial resident slices on that node);
 *         a helper whose full [0, shard_bytes) IS 100% resident emits 0 disk reads
 *         (including under LYNX_EQUAL_PACKED, where it equalizes solely from its
 *         certified resident bytes up to shard_bytes or fails with
 *         LYNX_IO_BUDGET_EXCEEDED if target cannot be attained without disk I/O).
 *       * LYNX_EQUAL_PACKED: enforces equal total packed source bytes
 *         (physical_read_bytes + resident_source_bytes) across ALL participating
 *         LYNX_STORED helpers, computing the exact minimum mutually attainable
 *         target BEFORE max_transfer splitting, preserving forbidden gaps (> max_gap),
 *         prioritizing zero-extent split slack and non-resident padding, and
 *         revalidating every hard budget after splitting.
 *   - Hard budgets (max_extents_per_helper, max_extents, overread_budget,
 *     max_read, max_helper_read, max_gap, max_transfer, LYNX_EQUAL_PACKED)
 *     fail explicitly with LYNX_IO_BUDGET_EXCEEDED.
 *   - Overlap & transactional outputs:
 *       * Any overlap between writable buffers (scratch, out, out->exact,
 *         out->sources, out->map) and each other or any input/metadata buffer
 *         fails immediately with LYNX_OVERLAP before touching scratch or *out.
 *       * LYNX_STORAGE_TOO_SMALL writes only required {exact_count, source_count,
 *         map_count} and leaves exact[], sources[], map[], stats untouched.
 *       * Every other error leaves *out completely untouched.
 */
LynxResult coalesce_io_ranges(
    const CoalesceRequest* req,
    void*                  scratch,
    std::size_t            scratch_bytes,
    CoalesceOutputs*       out) noexcept;

} // namespace io
} // namespace lynx_internal

#endif /* LYNX_IO_COALESCER_HPP */
