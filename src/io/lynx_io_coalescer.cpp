/*
 * lynx_io_coalescer.cpp — Strictly Baseline Three-Level 4 KiB-Aligned I/O Coalescer.
 * Zero SIMD, zero hidden heap allocations, zero templates/COMDATs, zero .init_array.
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "core/lynx_internal.hpp"
#include "io/lynx_io_coalescer.hpp"

#include <cstring>
#include <new>

namespace lynx_internal {
namespace io {

namespace {

constexpr uint64_t    kDefaultReqNs       = UINT64_C(10000);      /* 10 us NVMe latency  */
constexpr uint64_t    kDefaultBytesPerSec = UINT64_C(3500000000); /* 3.5 GB/s sequential */
constexpr uint64_t    kNsPerSec           = UINT64_C(1000000000);
constexpr std::size_t kOptCellsMin        = 16384u;
constexpr std::size_t kOptCellsMax        = 131072u;
constexpr std::size_t kEqMaxLevels        = 32u;

struct EqInterval {
    uint32_t lo;
    uint32_t hi;
};

constexpr uint32_t kT4ItemContig = 0u;
constexpr uint32_t kT4ItemHole   = 1u;
constexpr uint32_t kT4ItemT3Grow = 2u;

struct Tier4Item {
    uint64_t    al_lo;
    uint64_t    al_hi;
    uint64_t    eff_max_x;
    uint64_t    eff_chunk;
    uint64_t    max_single_hole;
    uint64_t    max_single_hole_lo;
    uint64_t    sel_bytes;
    uint64_t    alloc_bytes;
    std::size_t reg_idx;       /* reg_buf index for T4; rg.orig_idx for kT4ItemT3Grow */
    std::size_t next_in_level; /* SIZE_MAX = end of alignment-level list              */
    uint32_t    align_p;
    uint32_t    kind;          /* kT4ItemContig / kT4ItemHole / kT4ItemT3Grow         */
};

struct Tier4Brick {
    uint64_t    brick_size;
    uint64_t    brick_count;
    std::size_t item_idx;
    uint32_t    align_p;
    uint32_t    reserved;
};

inline bool is_pow2_u64(uint64_t v) noexcept {
    return (v != 0u) && ((v & (v - UINT64_C(1))) == 0u);
}

inline unsigned pow2_log2_u64(uint64_t v) noexcept {
    unsigned p = 0u;
    while ((v >> 1u) != 0u) {
        v >>= 1u;
        ++p;
    }
    return p;
}

inline uint64_t max_u64(uint64_t a, uint64_t b) noexcept {
    return (a > b) ? a : b;
}

inline uint64_t min_u64(uint64_t a, uint64_t b) noexcept {
    return (a < b) ? a : b;
}

inline bool checked_add_sz(std::size_t a, std::size_t b, std::size_t* out) noexcept {
    if (a > SIZE_MAX - b) {
        return false;
    }
    *out = a + b;
    return true;
}

inline bool checked_mul_sz(std::size_t a, std::size_t b, std::size_t* out) noexcept {
    if (b != 0u && a > SIZE_MAX / b) {
        return false;
    }
    *out = a * b;
    return true;
}

inline std::size_t align_up_sz(std::size_t v, std::size_t align) noexcept {
    const std::size_t mask = align - 1u;
    if (v > SIZE_MAX - mask) {
        return SIZE_MAX;
    }
    return (v + mask) & ~mask;
}

inline bool add_overflow_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (a > UINT64_MAX - b) {
        return true;
    }
    *out = a + b;
    return false;
}

/* [A2-R4-P1-1] Exact wrapping 128-bit addition with carry propagation. */
inline void add_u128(uint64_t* hi, uint64_t* lo, uint64_t add_hi, uint64_t add_lo) noexcept {
    const uint64_t next_lo = *lo + add_lo;
    if (next_lo < *lo) {
        ++(*hi);
    }
    *lo = next_lo;
    *hi += add_hi;
}

inline uint64_t sat_add_u64(uint64_t a, uint64_t b) noexcept {
    return (a > UINT64_MAX - b) ? UINT64_MAX : (a + b);
}

inline uint64_t sat_mul_u64(uint64_t a, uint64_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    if (a > UINT64_MAX / b) {
        return UINT64_MAX;
    }
    return a * b;
}

inline bool round_up_pow2_u64(uint64_t v, uint64_t align, uint64_t* out) noexcept {
    const uint64_t mask = align - UINT64_C(1);
    if (v > UINT64_MAX - mask) {
        return false;
    }
    *out = (v + mask) & ~mask;
    return true;
}

inline uint64_t round_down_pow2_u64(uint64_t v, uint64_t align) noexcept {
    return v & ~(align - UINT64_C(1));
}

/* Representable aligned upper bound for implicit shard space when region_count == 0. */
inline uint64_t implicit_shard_bound_hi(uint64_t shard_bytes, uint64_t align) noexcept {
    if (shard_bytes == 0u) {
        return round_down_pow2_u64(UINT64_MAX, align);
    }
    uint64_t out = 0u;
    if (!round_up_pow2_u64(shard_bytes, align, &out)) {
        return round_down_pow2_u64(UINT64_MAX, align);
    }
    return out;
}

inline void mask_set(lynx_mask_t* m, uint32_t node) noexcept {
    m->words[node >> 6u] |= (UINT64_C(1) << (node & 63u));
}

inline bool mask_test(const lynx_mask_t* m, uint32_t node) noexcept {
    return (m->words[node >> 6u] & (UINT64_C(1) << (node & 63u))) != 0u;
}

/* Portable exact 64x64 -> 128-bit unsigned product (zero __uint128_t dependency). */
inline void mul_u64_wide(uint64_t a, uint64_t b, uint64_t* out_hi, uint64_t* out_lo) noexcept {
    const uint64_t a_lo = a & UINT64_C(0xFFFFFFFF);
    const uint64_t a_hi = a >> 32u;
    const uint64_t b_lo = b & UINT64_C(0xFFFFFFFF);
    const uint64_t b_hi = b >> 32u;

    const uint64_t p0 = a_lo * b_lo;
    const uint64_t p1 = a_lo * b_hi;
    const uint64_t p2 = a_hi * b_lo;
    const uint64_t p3 = a_hi * b_hi;

    const uint64_t mid1 = (p0 >> 32u) + (p1 & UINT64_C(0xFFFFFFFF)) + (p2 & UINT64_C(0xFFFFFFFF));
    *out_lo = (p0 & UINT64_C(0xFFFFFFFF)) | (mid1 << 32u);
    *out_hi = p3 + (p1 >> 32u) + (p2 >> 32u) + (mid1 >> 32u);
}

/* Portable exact 128-bit / 64-bit unsigned division (d > 0). */
void div_u128_by_u64(
    uint64_t  hi,
    uint64_t  lo,
    uint64_t  d,
    uint64_t* out_q_hi,
    uint64_t* out_q_lo,
    uint64_t* out_rem) noexcept {
    const uint64_t q_hi = hi / d;
    uint64_t r = hi % d;
    uint64_t q_lo = 0u;
    for (int bit = 63; bit >= 0; --bit) {
        const uint64_t carry = r >> 63u;
        r = (r << 1u) | ((lo >> static_cast<unsigned>(bit)) & UINT64_C(1));
        if (carry != 0u || r >= d) {
            r -= d;
            q_lo |= (UINT64_C(1) << static_cast<unsigned>(bit));
        }
    }
    *out_q_hi = q_hi;
    *out_q_lo = q_lo;
    *out_rem  = r;
}

/* Exact comparison (a / b) < (c / d) for b > 0, d > 0. */
inline bool ratio_less_u64(uint64_t a, uint64_t b, uint64_t c, uint64_t d) noexcept {
    uint64_t lhs_hi = 0u, lhs_lo = 0u;
    uint64_t rhs_hi = 0u, rhs_lo = 0u;
    mul_u64_wide(a, d, &lhs_hi, &lhs_lo);
    mul_u64_wide(c, b, &rhs_hi, &rhs_lo);
    if (lhs_hi != rhs_hi) {
        return lhs_hi < rhs_hi;
    }
    return lhs_lo < rhs_lo;
}

/* Overflow-safe check: gap_bytes * 1e9 <= request_ns * bytes_per_sec. */
inline bool gap_beats_request_time(
    uint64_t gap_bytes,
    uint64_t request_ns,
    uint64_t bytes_per_sec) noexcept {
    if (request_ns == 0u || bytes_per_sec == 0u) {
        return false;
    }
    uint64_t lhs_hi = 0u, lhs_lo = 0u;
    uint64_t rhs_hi = 0u, rhs_lo = 0u;
    mul_u64_wide(gap_bytes, kNsPerSec, &lhs_hi, &lhs_lo);
    mul_u64_wide(request_ns, bytes_per_sec, &rhs_hi, &rhs_lo);
    if (lhs_hi != rhs_hi) {
        return lhs_hi < rhs_hi;
    }
    return lhs_lo <= rhs_lo;
}

/* Exact net estimated time saving = saved * req_ns - (gap * 1e9) / bw_bps. */
bool compute_net_time_saving(
    uint64_t  gap_bytes,
    uint64_t  saved_extents,
    uint64_t  request_ns,
    uint64_t  bytes_per_sec,
    uint64_t* out_net_int,
    uint64_t* out_net_rem,
    uint64_t* out_net_den) noexcept {
    const uint64_t total_req_ns = sat_mul_u64(saved_extents, request_ns);
    if (!gap_beats_request_time(gap_bytes, total_req_ns, bytes_per_sec)) {
        return false;
    }
    uint64_t g_hi = 0u, g_lo = 0u;
    mul_u64_wide(gap_bytes, kNsPerSec, &g_hi, &g_lo);
    uint64_t x_hi = 0u, x_lo = 0u, x_rem = 0u;
    div_u128_by_u64(g_hi, g_lo, bytes_per_sec, &x_hi, &x_lo, &x_rem);
    if (x_hi != 0u) {
        return false;
    }
    if (x_rem == 0u) {
        if (x_lo > total_req_ns) {
            return false;
        }
        *out_net_int = total_req_ns - x_lo;
        *out_net_rem = 0u;
    } else {
        if (x_lo >= total_req_ns) {
            return false;
        }
        *out_net_int = total_req_ns - x_lo - UINT64_C(1);
        *out_net_rem = bytes_per_sec - x_rem;
    }
    *out_net_den = bytes_per_sec;
    return true;
}

inline bool net_time_greater(
    uint64_t a_int, uint64_t a_rem, uint64_t a_den,
    uint64_t b_int, uint64_t b_rem, uint64_t b_den) noexcept {
    if (a_int != b_int) {
        return a_int > b_int;
    }
    return ratio_less_u64(b_rem, b_den, a_rem, a_den);
}

/* ========================================================================== */
/* Overflow-Safe Memory Interval Overlap Validation                           */
/* ========================================================================== */

struct ByteSpan {
    std::uintptr_t lo;
    std::uintptr_t hi; /* Half-open [lo, hi); empty iff lo == hi */
};

bool make_byte_span(
    const void* ptr,
    std::size_t count,
    std::size_t elem_size,
    ByteSpan*   out) noexcept {
    if (count == 0u || elem_size == 0u) {
        out->lo = 0u;
        out->hi = 0u;
        return true;
    }
    if (ptr == nullptr) {
        return false;
    }
    std::size_t bytes = 0u;
    if (!checked_mul_sz(count, elem_size, &bytes)) {
        return false;
    }
    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(ptr);
    if (base > UINTPTR_MAX - bytes) {
        return false;
    }
    out->lo = base;
    out->hi = base + bytes;
    return true;
}

inline bool byte_spans_overlap(const ByteSpan& a, const ByteSpan& b) noexcept {
    if (a.lo == a.hi || b.lo == b.hi) {
        return false;
    }
    return a.lo < b.hi && b.lo < a.hi;
}

/* ========================================================================== */
/* Internal Scratch Record Types & Non-Template Heapsort (0 COMDAT at -O0)    */
/* ========================================================================== */

struct RegionEntry {
    uint32_t orig_idx;
    uint32_t node;
    uint64_t node_off;
    uint64_t node_end;
    uint64_t base;
    uint64_t lo;
    uint64_t hi;
    uint64_t offset_align;
    uint32_t mem_align;
    uint32_t reserved;
    uint64_t max_transfer;
};

struct ReadFragment {
    uint32_t exact_slot;
    uint32_t node;
    uint32_t region_idx; /* UINT32_MAX if shard-offset space */
    uint32_t mem_align;
    uint64_t slot_off;
    uint64_t len;
    uint64_t dev_lo;
    uint64_t dev_hi;
    uint64_t align;
    uint64_t bound_lo;
    uint64_t bound_hi;
    uint64_t max_transfer;
};

struct ResFragment {
    uint32_t exact_slot;
    uint32_t node;
    uint64_t slot_off;
    uint64_t off;
    uint64_t len;
};

struct ResPadSpan {
    uint32_t node;
    uint32_t reserved;
    uint64_t off;
    uint64_t len;
};

struct SuppliedFragment {
    uint32_t exact_slot;
    uint32_t node;
    uint64_t off;
    uint64_t len;
};

struct PhysSpan {
    uint32_t node;
    uint32_t region_idx; /* UINT32_MAX if shard-offset space */
    uint32_t mem_align;
    uint32_t active;
    uint64_t lo;
    uint64_t hi;
    uint64_t align;
    uint64_t bound_lo;
    uint64_t bound_hi;
    uint64_t max_transfer;
};

inline bool range_less(const lynx_range_t& a, const lynx_range_t& b) noexcept {
    if (a.node != b.node) return a.node < b.node;
    if (a.role != b.role) return a.role < b.role;
    if (a.off != b.off)   return a.off < b.off;
    return a.len < b.len;
}

void heapsort_ranges(lynx_range_t* arr, std::size_t n) noexcept {
    if (n < 2u) return;
    for (std::size_t start = n / 2u; start > 0u; --start) {
        std::size_t root = start - 1u;
        while (true) {
            const std::size_t left = 2u * root + 1u;
            if (left >= n) break;
            std::size_t largest = root;
            if (range_less(arr[largest], arr[left])) largest = left;
            const std::size_t right = left + 1u;
            if (right < n && range_less(arr[largest], arr[right])) largest = right;
            if (largest == root) break;
            const lynx_range_t tmp = arr[root];
            arr[root] = arr[largest];
            arr[largest] = tmp;
            root = largest;
        }
    }
    for (std::size_t end = n - 1u; end > 0u; --end) {
        const lynx_range_t tmp = arr[0];
        arr[0] = arr[end];
        arr[end] = tmp;
        std::size_t root = 0u;
        while (true) {
            const std::size_t left = 2u * root + 1u;
            if (left >= end) break;
            std::size_t largest = root;
            if (range_less(arr[largest], arr[left])) largest = left;
            const std::size_t right = left + 1u;
            if (right < end && range_less(arr[largest], arr[right])) largest = right;
            if (largest == root) break;
            const lynx_range_t sw = arr[root];
            arr[root] = arr[largest];
            arr[largest] = sw;
            root = largest;
        }
    }
}

inline bool region_less(const RegionEntry& a, const RegionEntry& b) noexcept {
    if (a.node != b.node) return a.node < b.node;
    if (a.node_off != b.node_off) return a.node_off < b.node_off;
    return a.node_end < b.node_end;
}

void heapsort_regions(RegionEntry* arr, std::size_t n) noexcept {
    if (n < 2u) return;
    for (std::size_t start = n / 2u; start > 0u; --start) {
        std::size_t root = start - 1u;
        while (true) {
            const std::size_t left = 2u * root + 1u;
            if (left >= n) break;
            std::size_t largest = root;
            if (region_less(arr[largest], arr[left])) largest = left;
            const std::size_t right = left + 1u;
            if (right < n && region_less(arr[largest], arr[right])) largest = right;
            if (largest == root) break;
            const RegionEntry tmp = arr[root];
            arr[root] = arr[largest];
            arr[largest] = tmp;
            root = largest;
        }
    }
    for (std::size_t end = n - 1u; end > 0u; --end) {
        const RegionEntry tmp = arr[0];
        arr[0] = arr[end];
        arr[end] = tmp;
        std::size_t root = 0u;
        while (true) {
            const std::size_t left = 2u * root + 1u;
            if (left >= end) break;
            std::size_t largest = root;
            if (region_less(arr[largest], arr[left])) largest = left;
            const std::size_t right = left + 1u;
            if (right < end && region_less(arr[largest], arr[right])) largest = right;
            if (largest == root) break;
            const RegionEntry sw = arr[root];
            arr[root] = arr[largest];
            arr[largest] = sw;
            root = largest;
        }
    }
}

inline bool span_less(const PhysSpan& a, const PhysSpan& b) noexcept {
    if (a.node != b.node) return a.node < b.node;
    if (a.region_idx != b.region_idx) return a.region_idx < b.region_idx;
    if (a.lo != b.lo) return a.lo < b.lo;
    return a.hi < b.hi;
}

void heapsort_spans(PhysSpan* arr, std::size_t n) noexcept {
    if (n < 2u) return;
    for (std::size_t start = n / 2u; start > 0u; --start) {
        std::size_t root = start - 1u;
        while (true) {
            const std::size_t left = 2u * root + 1u;
            if (left >= n) break;
            std::size_t largest = root;
            if (span_less(arr[largest], arr[left])) largest = left;
            const std::size_t right = left + 1u;
            if (right < n && span_less(arr[largest], arr[right])) largest = right;
            if (largest == root) break;
            const PhysSpan tmp = arr[root];
            arr[root] = arr[largest];
            arr[largest] = tmp;
            root = largest;
        }
    }
    for (std::size_t end = n - 1u; end > 0u; --end) {
        const PhysSpan tmp = arr[0];
        arr[0] = arr[end];
        arr[end] = tmp;
        std::size_t root = 0u;
        while (true) {
            const std::size_t left = 2u * root + 1u;
            if (left >= end) break;
            std::size_t largest = root;
            if (span_less(arr[largest], arr[left])) largest = left;
            const std::size_t right = left + 1u;
            if (right < end && span_less(arr[largest], arr[right])) largest = right;
            if (largest == root) break;
            const PhysSpan sw = arr[root];
            arr[root] = arr[largest];
            arr[largest] = sw;
            root = largest;
        }
    }
}

/* Max-heap ordering: descending brick_size, ascending item_idx (0 COMDAT at -O0). */
inline bool tier4_heap_better(const Tier4Brick& a, const Tier4Brick& b) noexcept {
    if (a.brick_size != b.brick_size) return a.brick_size > b.brick_size;
    return a.item_idx < b.item_idx;
}

void tier4_heap_push(Tier4Brick* heap, std::size_t* sz, const Tier4Brick& v) noexcept {
    std::size_t pos = (*sz)++;
    heap[pos] = v;
    while (pos > 0u) {
        const std::size_t parent = (pos - 1u) >> 1u;
        if (!tier4_heap_better(heap[pos], heap[parent])) break;
        const Tier4Brick tmp = heap[parent];
        heap[parent] = heap[pos];
        heap[pos] = tmp;
        pos = parent;
    }
}

void tier4_heap_pop(Tier4Brick* heap, std::size_t* sz) noexcept {
    const std::size_t n = --(*sz);
    if (n == 0u) return;
    heap[0] = heap[n];
    std::size_t pos = 0u;
    while (true) {
        const std::size_t left = 2u * pos + 1u;
        if (left >= n) break;
        std::size_t best = pos;
        if (tier4_heap_better(heap[left], heap[best])) best = left;
        const std::size_t right = left + 1u;
        if (right < n && tier4_heap_better(heap[right], heap[best])) best = right;
        if (best == pos) break;
        const Tier4Brick tmp = heap[pos];
        heap[pos] = heap[best];
        heap[best] = tmp;
        pos = best;
    }
}

inline bool piece_less(const lynx_piece_t& a, const lynx_piece_t& b) noexcept {
    if (a.slot != b.slot) return a.slot < b.slot;
    if (a.slot_off != b.slot_off) return a.slot_off < b.slot_off;
    return a.buffer < b.buffer;
}

void heapsort_pieces(lynx_piece_t* arr, std::size_t n) noexcept {
    if (n < 2u) return;
    for (std::size_t start = n / 2u; start > 0u; --start) {
        std::size_t root = start - 1u;
        while (true) {
            const std::size_t left = 2u * root + 1u;
            if (left >= n) break;
            std::size_t largest = root;
            if (piece_less(arr[largest], arr[left])) largest = left;
            const std::size_t right = left + 1u;
            if (right < n && piece_less(arr[largest], arr[right])) largest = right;
            if (largest == root) break;
            const lynx_piece_t tmp = arr[root];
            arr[root] = arr[largest];
            arr[largest] = tmp;
            root = largest;
        }
    }
    for (std::size_t end = n - 1u; end > 0u; --end) {
        const lynx_piece_t tmp = arr[0];
        arr[0] = arr[end];
        arr[end] = tmp;
        std::size_t root = 0u;
        while (true) {
            const std::size_t left = 2u * root + 1u;
            if (left >= end) break;
            std::size_t largest = root;
            if (piece_less(arr[largest], arr[left])) largest = left;
            const std::size_t right = left + 1u;
            if (right < end && piece_less(arr[largest], arr[right])) largest = right;
            if (largest == root) break;
            const lynx_piece_t sw = arr[root];
            arr[root] = arr[largest];
            arr[largest] = sw;
            root = largest;
        }
    }
}

/* ========================================================================== */
/* Checked Scratch Sizing, Arena Allocator & Exact Binary-Search Inverse      */
/* ========================================================================== */

struct ScratchArena {
    unsigned char* base;
    std::size_t    cap;
    std::size_t    used;
};

/* Disjoint-lifetime phase scratch structs hosted in dead/post-phase arena regions
 * so opt_cells retains full >= kOptCellsMin (16,384) capacity without increasing
 * coalesce_scratch_bytes() or stack usage. */
struct Stage1To5NodeScratch {
    uint64_t helper_res_bytes[LYNX_MAX_NODES];
    bool     node_has_stored[LYNX_MAX_NODES];
    bool     node_whole_read[LYNX_MAX_NODES];
    bool     node_fully_cached[LYNX_MAX_NODES];
};

struct Stage4NodeScratch {
    uint64_t helper_bytes[LYNX_MAX_NODES];
    uint64_t helper_extents[LYNX_MAX_NODES];
    uint64_t packed_before[LYNX_MAX_NODES];
    uint64_t req_min_save[LYNX_MAX_NODES];
};

struct OptNodeScratch {
    uint64_t    opt_node_possible[LYNX_MAX_NODES];
    uint64_t    opt_node_h_budget[LYNX_MAX_NODES];
    uint32_t    opt_node_ids[LYNX_MAX_NODES];
    uint32_t    opt_node_save[LYNX_MAX_NODES];
    std::size_t opt_node_g_lo[LYNX_MAX_NODES];
    std::size_t opt_node_g_hi[LYNX_MAX_NODES];
    std::size_t opt_node_s_cap[LYNX_MAX_NODES];
    std::size_t opt_node_curve_off[LYNX_MAX_NODES];
};

struct EqNodeScratch {
    uint64_t eq_helper_bytes[LYNX_MAX_NODES];
    uint64_t eq_helper_extents[LYNX_MAX_NODES];
    uint64_t eq_helper_res_pad_bytes[LYNX_MAX_NODES];
    uint64_t eq_packed_bytes[LYNX_MAX_NODES];
    uint32_t eq_phys_nodes[LYNX_MAX_NODES];
    bool     eq_node_has_orig_span[LYNX_MAX_NODES];
};

struct EstTimeScratch {
    uint64_t est_h_bytes[LYNX_MAX_NODES];
    uint64_t est_h_ext[LYNX_MAX_NODES];
    uint64_t est_uniq_bw[LYNX_MAX_NODES];
    uint64_t est_bw_bytes[LYNX_MAX_NODES];
};

constexpr std::size_t kEqSBelowCells          = static_cast<std::size_t>(LYNX_MAX_NODES) * 32u;
constexpr std::size_t kEqSBelowBytes          = kEqSBelowCells * sizeof(uint64_t);
constexpr std::size_t kEqNodeScratchOffBytes  = (kEqSBelowBytes + 63u) & ~std::size_t(63u);
constexpr std::size_t kEstTimeScratchOffBytes =
    (kEqNodeScratchOffBytes + sizeof(EqNodeScratch) + 63u) & ~std::size_t(63u);

static_assert(sizeof(Stage1To5NodeScratch) <= 264u * sizeof(lynx_source_t),
              "Stage1To5NodeScratch must fit in minimum final_srcs capacity");
static_assert(sizeof(Stage4NodeScratch) <= 268u * sizeof(lynx_piece_t),
              "Stage4NodeScratch must fit in minimum final_map capacity");
static_assert(sizeof(OptNodeScratch) <= 256u * sizeof(PhysSpan),
              "OptNodeScratch must fit in minimum opt_spans capacity");
static_assert(kEstTimeScratchOffBytes + sizeof(EstTimeScratch) <=
                  kOptCellsMin * sizeof(uint64_t),
              "Stage-5 eq_s_below, EqNodeScratch, and EstTimeScratch must fit disjointly in opt_raw");

struct ScratchLayout {
    std::size_t raw_cap;
    std::size_t res_cap;
    std::size_t reg_cap;
    std::size_t t4_hole_cap;
    std::size_t t4_heap_cap;
    std::size_t frag_cap;
    std::size_t work_span_cap;
    std::size_t res_pad_cap;
    std::size_t split_cap;
    std::size_t dp_cap;
    std::size_t eq_iv_cap;
    std::size_t opt_cells;
    std::size_t src_cap;
    std::size_t map_cap;
    std::size_t total_bytes;
};

unsigned char* arena_alloc(ScratchArena* a, std::size_t count, std::size_t elem_size, std::size_t align) noexcept {
    if (count == 0u) {
        return a->base + a->used;
    }
    std::size_t bytes = 0u;
    if (elem_size == 0u || !checked_mul_sz(count, elem_size, &bytes)) {
        return nullptr;
    }
    const std::size_t off = align_up_sz(a->used, align);
    if (off == SIZE_MAX || bytes > a->cap || off > a->cap - bytes) {
        return nullptr;
    }
    a->used = off + bytes;
    return a->base + off;
}

bool resolve_split_cap_checked(
    std::size_t  raw_count,
    std::size_t  res_count,
    std::size_t  reg_count,
    std::size_t  max_split_sources,
    std::size_t* out_cap) noexcept {
    std::size_t base = 0u;
    if (!checked_add_sz(raw_count, res_count, &base) ||
        !checked_add_sz(base, reg_count, &base) ||
        !checked_add_sz(base, 16u, &base)) {
        return false;
    }
    std::size_t def_cap = 256u;
    if (base >= 256u) {
        if (!checked_mul_sz(base, 2u, &def_cap)) {
            return false;
        }
    }
    *out_cap = (max_split_sources > def_cap) ? max_split_sources : def_cap;
    return true;
}

bool add_scratch_array(std::size_t* total, std::size_t cnt, std::size_t elem_sz) noexcept {
    std::size_t bytes = 0u;
    if (!checked_mul_sz(cnt, elem_sz, &bytes)) {
        return false;
    }
    const std::size_t aligned = align_up_sz(*total, 64u);
    if (aligned == SIZE_MAX || bytes > SIZE_MAX - aligned) {
        return false;
    }
    *total = aligned + bytes;
    return true;
}

bool compute_scratch_layout(
    std::size_t    raw_count,
    std::size_t    res_count,
    std::size_t    reg_count,
    std::size_t    split_cap,
    ScratchLayout* out) noexcept {
    std::size_t raw_cap       = 0u;
    std::size_t res_cap       = 0u;
    std::size_t reg_cap       = 0u;
    std::size_t two_reg       = 0u;
    std::size_t t4_hole_cap   = 0u;
    std::size_t t4_heap_cap   = 0u;
    std::size_t frag_cap      = 0u;
    std::size_t four_frag     = 0u;
    std::size_t work_span_cap = 0u;
    std::size_t two_raw       = 0u;
    std::size_t res_pad_cap   = 0u;
    std::size_t dp_cap        = 0u;
    std::size_t two_frag      = 0u;
    std::size_t src_cap       = 0u;
    std::size_t map_cap       = 0u;

    if (!checked_add_sz(raw_count, 1u, &raw_cap) ||
        !checked_add_sz(res_count, 1u, &res_cap) ||
        !checked_add_sz(reg_count, 1u, &reg_cap) ||
        !checked_mul_sz(reg_cap, 2u, &two_reg) ||
        !checked_add_sz(two_reg, res_cap, &t4_hole_cap) ||
        !checked_mul_sz(t4_hole_cap, 2u, &t4_heap_cap) ||
        !checked_add_sz(raw_count, res_count, &frag_cap) ||
        !checked_add_sz(frag_cap, reg_count, &frag_cap) ||
        !checked_add_sz(frag_cap, 4u, &frag_cap) ||
        !checked_mul_sz(frag_cap, 4u, &four_frag) ||
        !checked_mul_sz(raw_count, 2u, &two_raw) ||
        !checked_add_sz(two_raw, 4u, &res_pad_cap) ||
        !checked_mul_sz(frag_cap, 2u, &two_frag) ||
        !checked_add_sz(split_cap, frag_cap, &src_cap) ||
        !checked_add_sz(src_cap, res_pad_cap, &src_cap) ||
        !checked_add_sz(two_frag, split_cap, &map_cap) ||
        !checked_add_sz(map_cap, raw_count, &map_cap) ||
        !checked_add_sz(map_cap, 4u, &map_cap)) {
        return false;
    }

    work_span_cap = (split_cap > four_frag) ? split_cap : four_frag;
    if (!checked_add_sz(work_span_cap, 1u, &dp_cap)) {
        return false;
    }

    const std::size_t active_nodes_bound =
        (raw_count < static_cast<std::size_t>(LYNX_MAX_NODES))
            ? raw_count
            : static_cast<std::size_t>(LYNX_MAX_NODES);
    const std::size_t eq_iv_cap = active_nodes_bound + 2u;
    std::size_t eq_all_cap = 0u;
    if (!checked_mul_sz(kEqMaxLevels, eq_iv_cap, &eq_all_cap)) {
        return false;
    }

    /* Monotone bounded DP/knapsack scratch pool (eliminates ~100 KiB stack frames & 32/64 cliffs). */
    std::size_t opt_cells = kOptCellsMin;
    if (split_cap >= (kOptCellsMax / 64u)) {
        opt_cells = kOptCellsMax;
    } else if (split_cap * 64u > opt_cells) {
        opt_cells = split_cap * 64u;
    }

    std::size_t total = 0u;
    if (!add_scratch_array(&total, raw_cap,       sizeof(lynx_range_t)))     return false;
    if (!add_scratch_array(&total, res_cap,       sizeof(lynx_range_t)))     return false;
    if (!add_scratch_array(&total, reg_cap,       sizeof(RegionEntry)))      return false;
    if (reg_count != 0u &&
        (!add_scratch_array(&total, LYNX_MAX_NODES + 1u, sizeof(uint32_t)) ||
         !add_scratch_array(&total, reg_count, sizeof(uint32_t)))) return false;
    if (!add_scratch_array(&total, reg_cap,       sizeof(uint8_t)))          return false; /* reg_used    */
    if (!add_scratch_array(&total, reg_cap,       sizeof(Tier4Item)))        return false; /* t4_contigs  */
    if (!add_scratch_array(&total, t4_hole_cap,   sizeof(Tier4Item)))        return false; /* t4_holes    */
    if (!add_scratch_array(&total, t4_heap_cap,   sizeof(Tier4Brick)))       return false; /* t4_heap     */
    if (!add_scratch_array(&total, frag_cap,      sizeof(ReadFragment)))     return false;
    if (!add_scratch_array(&total, frag_cap,      sizeof(ResFragment)))      return false;
    if (!add_scratch_array(&total, res_pad_cap,   sizeof(ResPadSpan)))       return false;
    if (!add_scratch_array(&total, raw_cap,       sizeof(SuppliedFragment))) return false;
    if (!add_scratch_array(&total, work_span_cap, sizeof(PhysSpan)))         return false; /* spans_a     */
    if (!add_scratch_array(&total, split_cap,     sizeof(PhysSpan)))         return false; /* spans_b     */
    if (!add_scratch_array(&total, work_span_cap, sizeof(PhysSpan)))         return false; /* orig_spans  */
    if (!add_scratch_array(&total, work_span_cap, sizeof(PhysSpan)))         return false; /* saved_spans */
    if (!add_scratch_array(&total, work_span_cap, sizeof(PhysSpan)))         return false; /* opt_spans   */
    if (!add_scratch_array(&total, work_span_cap, sizeof(uint8_t)))          return false; /* forbid_gap  */
    if (!add_scratch_array(&total, dp_cap,        sizeof(uint64_t)))         return false; /* dp_ext      */
    if (!add_scratch_array(&total, dp_cap,        sizeof(uint64_t)))         return false; /* dp_gap      */
    if (!add_scratch_array(&total, dp_cap,        sizeof(uint32_t)))         return false; /* dp_prev     */
    if (!add_scratch_array(&total, eq_all_cap,    sizeof(EqInterval)))       return false; /* eq_levels   */
    if (!add_scratch_array(&total, eq_iv_cap,     sizeof(EqInterval)))       return false; /* eq_tmp      */
    if (!add_scratch_array(&total, work_span_cap, sizeof(std::size_t)))      return false; /* grp_starts  */
    if (!add_scratch_array(&total, work_span_cap, sizeof(std::size_t)))      return false; /* grp_lens    */
    if (!add_scratch_array(&total, work_span_cap, sizeof(uint32_t)))         return false; /* grp_nodes   */
    if (!add_scratch_array(&total, work_span_cap, sizeof(uint32_t)))         return false; /* grp_save    */
    if (!add_scratch_array(&total, opt_cells,     sizeof(uint64_t)))         return false; /* opt_u64     */
    if (!add_scratch_array(&total, opt_cells,     sizeof(uint32_t)))         return false; /* opt_u32_a   */
    if (!add_scratch_array(&total, opt_cells,     sizeof(uint32_t)))         return false; /* opt_u32_b   */
    if (!add_scratch_array(&total, src_cap,       sizeof(lynx_source_t)))    return false;
    if (!add_scratch_array(&total, map_cap,       sizeof(lynx_piece_t)))     return false;

    total = align_up_sz(total, 64u);
    if (total == SIZE_MAX) {
        return false;
    }

    out->raw_cap       = raw_cap;
    out->res_cap       = res_cap;
    out->reg_cap       = reg_cap;
    out->t4_hole_cap   = t4_hole_cap;
    out->t4_heap_cap   = t4_heap_cap;
    out->frag_cap      = frag_cap;
    out->work_span_cap = work_span_cap;
    out->res_pad_cap   = res_pad_cap;
    out->split_cap     = split_cap;
    out->dp_cap        = dp_cap;
    out->eq_iv_cap     = eq_iv_cap;
    out->opt_cells     = opt_cells;
    out->src_cap       = src_cap;
    out->map_cap       = map_cap;
    out->total_bytes   = total;
    return true;
}

bool find_max_scratch_layout(
    std::size_t          raw_count,
    std::size_t          res_count,
    std::size_t          reg_count,
    std::size_t          min_cap,
    const ScratchLayout& min_layout,
    std::size_t          scratch_bytes,
    ScratchLayout*       out_layout) noexcept {
    if (scratch_bytes < min_layout.total_bytes) {
        return false;
    }
    ScratchLayout best = min_layout;
    std::size_t lo = min_cap;
    std::size_t hi = min_cap;
    std::size_t step = 1u;

    while (true) {
        std::size_t cand = 0u;
        if (!checked_add_sz(lo, step, &cand)) {
            hi = SIZE_MAX;
            break;
        }
        ScratchLayout probe{};
        if (!compute_scratch_layout(raw_count, res_count, reg_count, cand, &probe) ||
            probe.total_bytes > scratch_bytes) {
            hi = cand;
            break;
        }
        lo = cand;
        best = probe;
        if (step > (SIZE_MAX >> 1u)) {
            hi = SIZE_MAX;
            break;
        }
        step <<= 1u;
    }

    while (lo + 1u < hi) {
        const std::size_t mid = lo + (hi - lo) / 2u;
        ScratchLayout probe{};
        if (compute_scratch_layout(raw_count, res_count, reg_count, mid, &probe) &&
            probe.total_bytes <= scratch_bytes) {
            lo = mid;
            best = probe;
        } else {
            hi = mid;
        }
    }

    *out_layout = best;
    return true;
}

/* ========================================================================== */
/* Span Utilities, Post-Split Extent Accounting & Cost Selection              */
/* ========================================================================== */

std::size_t compact_spans(PhysSpan* spans, std::size_t n) noexcept {
    std::size_t w = 0u;
    for (std::size_t i = 0u; i < n; ++i) {
        if (spans[i].active != 0u) {
            if (w != i) {
                spans[w] = spans[i];
            }
            ++w;
        }
    }
    return w;
}

inline uint64_t span_split_chunk(const PhysSpan& sp) noexcept {
    if (sp.max_transfer == 0u) {
        return 0u;
    }
    return round_down_pow2_u64(sp.max_transfer, sp.align);
}

inline uint64_t span_post_split_extents(uint64_t len, uint64_t chunk) noexcept {
    if (len == 0u) {
        return 0u;
    }
    if (chunk == 0u) {
        return UINT64_C(1);
    }
    return UINT64_C(1) + (len - UINT64_C(1)) / chunk;
}

inline uint64_t span_zero_ext_slack(const PhysSpan& sp) noexcept {
    const uint64_t chunk = span_split_chunk(sp);
    if (chunk == 0u) {
        return UINT64_MAX;
    }
    const uint64_t len = sp.hi - sp.lo;
    const uint64_t rem = len % chunk;
    return (rem == 0u) ? UINT64_C(0) : (chunk - rem);
}

void resolve_node_cost(
    const CoalesceRequest* req,
    const lynx_cost_t*     costs,
    std::size_t            cost_count,
    uint32_t               node,
    uint64_t*              out_req_ns,
    uint64_t*              out_bw_bps) noexcept {
    uint64_t req_ns = kDefaultReqNs;
    uint64_t bw_bps = kDefaultBytesPerSec;

    if (costs != nullptr && cost_count > 0u) {
        const uint32_t rack_id =
            (req->node_racks != nullptr && node < req->node_rack_count)
            ? req->node_racks[node]
            : node;
        const lynx_cost_t* chosen = nullptr;
        for (std::size_t j = 0u; j < cost_count; ++j) {
            if (costs[j].rack == rack_id) {
                chosen = &costs[j];
                break;
            }
        }
        if (chosen == nullptr && cost_count == 1u) {
            chosen = &costs[0];
        }
        if (chosen != nullptr) {
            if (chosen->request_ns > 0u) {
                req_ns = chosen->request_ns;
            }
            if (chosen->bytes_per_sec > 0u) {
                bw_bps = chosen->bytes_per_sec;
            }
        }
    }

    *out_req_ns = req_ns;
    *out_bw_bps = bw_bps;
}

// Sorted regions for node h occupy [begin[h], begin[h+1]). Physical spans
// retain caller region IDs, so the inverse index must survive finalization.
struct RegionIndex {
    const uint32_t* begin;
    const uint32_t* by_orig;
};

struct EmitReadCtx {
    const RegionEntry* reg_buf;
    std::size_t        region_count;
    RegionIndex        index;
    uint64_t           shard_bytes;
    uint64_t           base_align;
    uint64_t           max_transfer_global;
    ReadFragment*      read_frags;
    std::size_t        frag_cap;
    std::size_t*       read_frag_count;
};

LynxResult emit_need_read_interval(
    const EmitReadCtx* ctx,
    uint32_t           exact_slot,
    uint32_t           node,
    uint64_t           slot_off,
    uint64_t           seg_lo,
    uint64_t           seg_hi) noexcept {
    if (ctx->region_count == 0u) {
        if (*ctx->read_frag_count >= ctx->frag_cap) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
        const uint64_t shard_bound_hi = implicit_shard_bound_hi(ctx->shard_bytes, ctx->base_align);
        ReadFragment& f = ctx->read_frags[(*ctx->read_frag_count)++];
        f.exact_slot   = exact_slot;
        f.node         = node;
        f.region_idx   = UINT32_MAX;
        f.mem_align    = static_cast<uint32_t>(ctx->base_align);
        f.slot_off     = slot_off;
        f.len          = seg_hi - seg_lo;
        f.dev_lo       = seg_lo;
        f.dev_hi       = seg_hi;
        f.align        = ctx->base_align;
        f.bound_lo     = 0u;
        f.bound_hi     = shard_bound_hi;
        f.max_transfer = ctx->max_transfer_global;
        return LYNX_SUCCESS;
    }

    uint64_t cursor = seg_lo;
    std::size_t first = ctx->index.begin[node];
    const std::size_t last = ctx->index.begin[node + 1u];
    std::size_t end = last;
    while (first < end) {
        const std::size_t mid = first + (end - first) / 2u;
        if (ctx->reg_buf[mid].node_end <= cursor) first = mid + 1u;
        else end = mid;
    }
    for (std::size_t ri = first; ri < last && cursor < seg_hi; ++ri) {
        const RegionEntry& rg = ctx->reg_buf[ri];
        if (rg.node_off > cursor) {
            return LYNX_BAD_SLICE;
        }
        const uint64_t piece_hi  = min_u64(seg_hi, rg.node_end);
        const uint64_t piece_len = piece_hi - cursor;
        const uint64_t dev_lo    = rg.base + (cursor - rg.node_off);
        const uint64_t dev_hi    = dev_lo + piece_len;
        const uint64_t eff_align = max_u64(ctx->base_align, rg.offset_align);
        uint64_t eff_max_x = ctx->max_transfer_global;
        if (rg.max_transfer > 0u) {
            eff_max_x = (eff_max_x == 0u) ? rg.max_transfer : min_u64(eff_max_x, rg.max_transfer);
        }

        if (*ctx->read_frag_count >= ctx->frag_cap) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
        ReadFragment& f = ctx->read_frags[(*ctx->read_frag_count)++];
        f.exact_slot   = exact_slot;
        f.node         = node;
        f.region_idx   = rg.orig_idx;
        f.mem_align    = rg.mem_align;
        f.slot_off     = slot_off + (cursor - seg_lo);
        f.len          = piece_len;
        f.dev_lo       = dev_lo;
        f.dev_hi       = dev_hi;
        f.align        = eff_align;
        f.bound_lo     = rg.lo;
        f.bound_hi     = rg.hi;
        f.max_transfer = eff_max_x;
        cursor = piece_hi;
    }
    if (cursor < seg_hi) {
        return LYNX_BAD_SLICE;
    }
    return LYNX_SUCCESS;
}

/* Merge sorted ranges in-place; returns merged count. */
std::size_t merge_sorted_ranges(lynx_range_t* arr, std::size_t n) noexcept {
    if (n == 0u) {
        return 0u;
    }
    std::size_t out_n = 0u;
    for (std::size_t i = 0u; i < n; ++i) {
        const lynx_range_t cur = arr[i];
        const uint64_t cur_end = cur.off + cur.len;
        if (out_n > 0u &&
            arr[out_n - 1u].node == cur.node &&
            arr[out_n - 1u].role == cur.role) {
            const uint64_t prev_end = arr[out_n - 1u].off + arr[out_n - 1u].len;
            if (cur.off <= prev_end) {
                if (cur_end > prev_end) {
                    arr[out_n - 1u].len = cur_end - arr[out_n - 1u].off;
                }
                continue;
            }
        }
        arr[out_n++] = cur;
    }
    return out_n;
}

/* Return true iff merged resident ranges for (node, LYNX_STORED) cover all of [0, shard_bytes). */
bool node_fully_resident(
    const lynx_range_t* res_buf,
    std::size_t         res_merged_count,
    uint32_t            node,
    uint64_t            shard_bytes) noexcept {
    if (shard_bytes == 0u) {
        return false;
    }
    for (std::size_t i = 0u; i < res_merged_count; ++i) {
        const lynx_range_t& r = res_buf[i];
        if (r.node < node) continue;
        if (r.node > node) break;
        if (r.role != LYNX_STORED) continue;
        if (r.off == 0u && r.len >= shard_bytes) {
            return true;
        }
    }
    return false;
}

/* Union overlapping and 0-gap adjacent sorted PhysSpans sharing (node, region_idx). */
std::size_t union_sorted_spans(PhysSpan* spans, std::size_t n) noexcept {
    if (n == 0u) {
        return 0u;
    }
    std::size_t w = 0u;
    for (std::size_t i = 0u; i < n; ++i) {
        if (w > 0u &&
            spans[w - 1u].node == spans[i].node &&
            spans[w - 1u].region_idx == spans[i].region_idx &&
            spans[i].lo <= spans[w - 1u].hi) {
            if (spans[i].hi > spans[w - 1u].hi) {
                spans[w - 1u].hi = spans[i].hi;
            }
            if (spans[i].mem_align > spans[w - 1u].mem_align) {
                spans[w - 1u].mem_align = spans[i].mem_align;
            }
            continue;
        }
        spans[w++] = spans[i];
    }
    return w;
}

/* ========================================================================== */
/* Exact Contiguous-Partition DP, Knapsack & Time-Ranked Bridge Optimization  */
/* ========================================================================== */

struct BridgeState {
    PhysSpan*              spans;
    std::size_t            span_count;
    uint64_t               max_gap;
    uint64_t               overread_budget;
    uint64_t               max_read;
    uint64_t               max_helper_read;
    uint64_t               cur_phys_bytes;
    uint64_t               logical_read_bytes;
    uint64_t*              helper_bytes;
    uint64_t*              helper_extents;
    uint64_t               total_extents;
    const CoalesceRequest* req;
    const lynx_cost_t*     costs;
    std::size_t            cost_count;
    uint64_t*              dp_ext;
    uint64_t*              dp_gap;
    uint32_t*              dp_prev;
    std::size_t*           grp_starts;
    std::size_t*           grp_lens;
    uint32_t*              grp_nodes;
    uint32_t*              grp_save;
    std::size_t            grp_cap;
    uint64_t*              opt_u64;
    uint32_t*              opt_u32_a;
    uint32_t*              opt_u32_b;
    std::size_t            opt_cells;
    OptNodeScratch*        opt_nsc;
};

struct BridgeCandidate {
    std::size_t first;
    std::size_t last;
    uint64_t    gap;
    uint64_t    saved;
    uint64_t    net_int;
    uint64_t    net_rem;
    uint64_t    net_den;
};

/* [A2-R3-P1-6 / P1-7] Always cap gap budgets by representable uint64_t headroom! */
inline uint64_t remaining_global_gap_budget(const BridgeState* st) noexcept {
    uint64_t cap = UINT64_MAX - st->cur_phys_bytes;
    if (st->max_read > 0u) {
        const uint64_t rem_r = (st->max_read > st->cur_phys_bytes)
            ? (st->max_read - st->cur_phys_bytes)
            : UINT64_C(0);
        cap = min_u64(cap, rem_r);
    }
    if (st->overread_budget > 0u) {
        const uint64_t cur_ov = (st->cur_phys_bytes >= st->logical_read_bytes)
            ? (st->cur_phys_bytes - st->logical_read_bytes)
            : UINT64_C(0);
        const uint64_t rem_ov = (st->overread_budget > cur_ov) ? (st->overread_budget - cur_ov) : UINT64_C(0);
        cap = min_u64(cap, rem_ov);
    }
    return cap;
}

inline uint64_t remaining_helper_gap_budget(const BridgeState* st, uint32_t node) noexcept {
    uint64_t cap = remaining_global_gap_budget(st);
    cap = min_u64(cap, UINT64_MAX - st->helper_bytes[node]);
    if (st->max_helper_read > 0u) {
        const uint64_t rem_h = (st->max_helper_read > st->helper_bytes[node])
            ? (st->max_helper_read - st->helper_bytes[node])
            : UINT64_C(0);
        cap = min_u64(cap, rem_h);
    }
    return cap;
}

/* Recompute cur_phys_bytes, helper_bytes[], helper_extents[], total_extents from spans. */
bool recompute_bridge_accounting(BridgeState* st) noexcept {
    std::memset(st->helper_bytes, 0, sizeof(uint64_t) * LYNX_MAX_NODES);
    std::memset(st->helper_extents, 0, sizeof(uint64_t) * LYNX_MAX_NODES);
    st->cur_phys_bytes = 0u;
    st->total_extents  = 0u;
    for (std::size_t i = 0u; i < st->span_count; ++i) {
        const uint64_t slen = st->spans[i].hi - st->spans[i].lo;
        const uint64_t sext = span_post_split_extents(slen, span_split_chunk(st->spans[i]));
        if (add_overflow_u64(st->cur_phys_bytes, slen, &st->cur_phys_bytes) ||
            add_overflow_u64(st->helper_bytes[st->spans[i].node], slen, &st->helper_bytes[st->spans[i].node]) ||
            add_overflow_u64(st->helper_extents[st->spans[i].node], sext, &st->helper_extents[st->spans[i].node]) ||
            add_overflow_u64(st->total_extents, sext, &st->total_extents)) {
            return false;
        }
    }
    return true;
}

/*
 * Scratch-backed exact contiguous-partition DP for one (node, region_idx)
 * group g[0..m-1] up to saving cap `s_max` (0 <= s_max < m), zero large stack!
 *   - dp_cost: (m + 1) * (s_max + 1) uint64_t
 *   - prev_i / prev_s: (m + 1) * (s_max + 1) uint32_t (accessed iff reconstruct)
 *   - out_min_gap[0..s_max]: exact minimum gap bytes to save >= s extents.
 *   - If reconstruct && target_s <= s_max, writes chosen exact_s to *out_exact_s.
 */
void run_group_dp_scratch(
    const PhysSpan* g,
    std::size_t     m,
    std::size_t     s_max,
    uint64_t        max_gap,
    uint64_t        gap_cap,
    uint64_t*       dp_cost,
    uint32_t*       prev_i,
    uint32_t*       prev_s,
    bool            reconstruct,
    std::size_t     target_s,
    uint64_t*       out_min_gap,
    uint32_t*       out_exact_s) noexcept {
    const std::size_t stride = s_max + 1u;
    const std::size_t cells  = (m + 1u) * stride;
    for (std::size_t c = 0u; c < cells; ++c) {
        dp_cost[c] = UINT64_MAX;
    }
    if (reconstruct) {
        std::memset(prev_i, 0, cells * sizeof(uint32_t));
        std::memset(prev_s, 0, cells * sizeof(uint32_t));
    }
    dp_cost[0] = 0u;
    const uint64_t chunk = span_split_chunk(g[0]);

    for (std::size_t i = 1u; i <= m; ++i) {
        uint64_t run_gap = 0u;
        uint64_t run_single_ext = 0u;
        for (std::size_t a = i; a > 0u; --a) {
            const std::size_t idx = a - 1u;
            if (idx + 1u < i) {
                if (g[idx + 1u].lo < g[idx].hi) {
                    break;
                }
                const uint64_t step = g[idx + 1u].lo - g[idx].hi;
                if (max_gap > 0u && step > max_gap) {
                    break;
                }
                if (add_overflow_u64(run_gap, step, &run_gap) || run_gap > gap_cap) {
                    break;
                }
            }
            const uint64_t ext_cur = span_post_split_extents(g[idx].hi - g[idx].lo, chunk);
            if (add_overflow_u64(run_single_ext, ext_cur, &run_single_ext)) {
                break;
            }
            const uint64_t merged_ext = span_post_split_extents(g[i - 1u].hi - g[idx].lo, chunk);
            const uint64_t run_save   = (run_single_ext > merged_ext) ? (run_single_ext - merged_ext) : UINT64_C(0);
            const std::size_t add_s   = static_cast<std::size_t>(min_u64(run_save, static_cast<uint64_t>(s_max)));
            const std::size_t max_sp  = (idx == 0u) ? 0u : ((idx - 1u < s_max) ? (idx - 1u) : s_max);

            const uint64_t* src_row = dp_cost + idx * stride;
            uint64_t*       dst_row = dp_cost + i * stride;
            for (std::size_t sp = 0u; sp <= max_sp; ++sp) {
                const uint64_t base_g = src_row[sp];
                if (base_g == UINT64_MAX) {
                    continue;
                }
                uint64_t cand_gap = 0u;
                if (add_overflow_u64(base_g, run_gap, &cand_gap) || cand_gap > gap_cap) {
                    continue;
                }
                std::size_t ns = sp + add_s;
                if (ns > s_max) {
                    ns = s_max;
                }
                if (cand_gap < dst_row[ns]) {
                    dst_row[ns] = cand_gap;
                    if (reconstruct) {
                        prev_i[i * stride + ns] = static_cast<uint32_t>(idx);
                        prev_s[i * stride + ns] = static_cast<uint32_t>(sp);
                    }
                }
            }
        }
    }

    uint64_t best_g = UINT64_MAX;
    uint32_t best_s = 0u;
    const uint64_t* final_row = dp_cost + m * stride;
    for (std::size_t k = stride; k > 0u; --k) {
        const std::size_t s = k - 1u;
        if (final_row[s] < best_g) {
            best_g = final_row[s];
            best_s = static_cast<uint32_t>(s);
        }
        if (out_min_gap != nullptr) {
            out_min_gap[s] = best_g;
        }
        if (out_exact_s != nullptr && s == target_s) {
            *out_exact_s = best_s;
        }
    }
}

/* Apply chosen saving `exact_s` from scratch group DP onto spans[grp_start .. grp_start + m). */
void apply_group_dp_scratch(
    PhysSpan*       spans,
    std::size_t     grp_start,
    std::size_t     m,
    std::size_t     s_max,
    uint32_t        exact_s,
    const uint32_t* prev_i,
    const uint32_t* prev_s) noexcept {
    if (m < 2u || exact_s == 0u) {
        return;
    }
    const std::size_t stride = s_max + 1u;
    std::size_t cur_i = m;
    std::size_t cur_s = static_cast<std::size_t>(exact_s);
    while (cur_i > 0u) {
        const std::size_t a  = prev_i[cur_i * stride + cur_s];
        const std::size_t ps = prev_s[cur_i * stride + cur_s];
        if (a + 1u < cur_i) {
            PhysSpan& dst = spans[grp_start + a];
            dst.hi = spans[grp_start + cur_i - 1u].hi;
            for (std::size_t k = a + 1u; k < cur_i; ++k) {
                if (spans[grp_start + k].mem_align > dst.mem_align) {
                    dst.mem_align = spans[grp_start + k].mem_align;
                }
                spans[grp_start + k].active = 0u;
            }
        }
        cur_i = a;
        cur_s = ps;
    }
}

/* Linear-space O(m) lexicographic (min_ext, min_gap) partition DP for large groups (m > 32). */
bool apply_large_group_linear_dp(
    BridgeState* st,
    std::size_t  grp_start,
    std::size_t  m,
    uint64_t     gap_cap) noexcept {
    if (m < 2u) {
        return false;
    }
    PhysSpan* g = st->spans + grp_start;
    const uint64_t chunk = span_split_chunk(g[0]);
    uint64_t orig_ext = 0u;
    for (std::size_t i = 0u; i < m; ++i) {
        if (add_overflow_u64(orig_ext, span_post_split_extents(g[i].hi - g[i].lo, chunk), &orig_ext)) {
            return false;
        }
    }

    st->dp_ext[0]  = 0u;
    st->dp_gap[0]  = 0u;
    st->dp_prev[0] = 0u;
    for (std::size_t i = 1u; i <= m; ++i) {
        st->dp_ext[i]  = UINT64_MAX;
        st->dp_gap[i]  = UINT64_MAX;
        st->dp_prev[i] = static_cast<uint32_t>(i - 1u);

        uint64_t run_gap = 0u;
        for (std::size_t a = i; a > 0u; --a) {
            const std::size_t idx = a - 1u;
            if (idx + 1u < i) {
                if (g[idx + 1u].lo < g[idx].hi) break;
                const uint64_t step = g[idx + 1u].lo - g[idx].hi;
                if (st->max_gap > 0u && step > st->max_gap) break;
                if (add_overflow_u64(run_gap, step, &run_gap) || run_gap > gap_cap) break;
            }
            if (st->dp_ext[idx] == UINT64_MAX) continue;
            uint64_t cand_gap = 0u;
            if (add_overflow_u64(st->dp_gap[idx], run_gap, &cand_gap) || cand_gap > gap_cap) continue;
            const uint64_t seg_ext = span_post_split_extents(g[i - 1u].hi - g[idx].lo, chunk);
            uint64_t cand_ext = 0u;
            if (add_overflow_u64(st->dp_ext[idx], seg_ext, &cand_ext)) continue;

            if (cand_ext < st->dp_ext[i] ||
                (cand_ext == st->dp_ext[i] && cand_gap < st->dp_gap[i])) {
                st->dp_ext[i]  = cand_ext;
                st->dp_gap[i]  = cand_gap;
                st->dp_prev[i] = static_cast<uint32_t>(idx);
            }
        }
    }

    if (st->dp_ext[m] >= orig_ext) {
        return false;
    }
    std::size_t cur = m;
    while (cur > 0u) {
        const std::size_t a = st->dp_prev[cur];
        if (a + 1u < cur) {
            PhysSpan& dst = g[a];
            dst.hi = g[cur - 1u].hi;
            for (std::size_t k = a + 1u; k < cur; ++k) {
                if (g[k].mem_align > dst.mem_align) {
                    dst.mem_align = g[k].mem_align;
                }
                g[k].active = 0u;
            }
        }
        cur = a;
    }
    st->span_count = compact_spans(st->spans, st->span_count);
    return recompute_bridge_accounting(st);
}

/*
 * Find the best minimal contiguous run [first..last] on one (node, region_idx).
 * When check_est_time == true, ranks profitable merges by exact net estimated
 * time saved across racks (saved * req_ns - gap * 1e9 / bw_bps).
 */
bool find_best_bridge_run(
    const BridgeState* st,
    bool               restrict_node,
    uint32_t           target_node,
    bool               check_est_time,
    BridgeCandidate*   out) noexcept {
    bool found = false;
    BridgeCandidate best = {0u, 0u, UINT64_MAX, 1u, 0u, 0u, 1u};

    for (std::size_t i = 0u; i + 1u < st->span_count; ++i) {
        const PhysSpan& first_sp = st->spans[i];
        if (restrict_node && first_sp.node != target_node) {
            continue;
        }
        const uint64_t chunk = span_split_chunk(first_sp);
        uint64_t run_gap = 0u;
        uint64_t ext_before = span_post_split_extents(first_sp.hi - first_sp.lo, chunk);

        uint64_t req_ns = 0u;
        uint64_t bw_bps = 0u;
        if (check_est_time) {
            resolve_node_cost(st->req, st->costs, st->cost_count, first_sp.node, &req_ns, &bw_bps);
        }

        for (std::size_t j = i + 1u; j < st->span_count; ++j) {
            const PhysSpan& prev_sp = st->spans[j - 1u];
            const PhysSpan& cur_sp  = st->spans[j];
            if (cur_sp.node != first_sp.node || cur_sp.region_idx != first_sp.region_idx) {
                break;
            }
            if (cur_sp.lo < prev_sp.hi) {
                break;
            }
            const uint64_t step_gap = cur_sp.lo - prev_sp.hi;
            if (st->max_gap > 0u && step_gap > st->max_gap) {
                break;
            }
            if (add_overflow_u64(run_gap, step_gap, &run_gap)) {
                break;
            }
            uint64_t next_phys = 0u;
            if (add_overflow_u64(st->cur_phys_bytes, run_gap, &next_phys)) {
                break;
            }
            if (st->max_read > 0u && next_phys > st->max_read) {
                break;
            }
            uint64_t next_helper = 0u;
            if (add_overflow_u64(st->helper_bytes[first_sp.node], run_gap, &next_helper) ||
                (st->max_helper_read > 0u && next_helper > st->max_helper_read)) {
                break;
            }
            if (st->overread_budget > 0u &&
                next_phys >= st->logical_read_bytes &&
                (next_phys - st->logical_read_bytes) > st->overread_budget) {
                break;
            }

            const uint64_t cur_ext = span_post_split_extents(cur_sp.hi - cur_sp.lo, chunk);
            if (add_overflow_u64(ext_before, cur_ext, &ext_before)) {
                break;
            }
            const uint64_t ext_after = span_post_split_extents(cur_sp.hi - first_sp.lo, chunk);
            if (ext_before > ext_after) {
                const uint64_t saved = ext_before - ext_after;
                uint64_t net_int = 0u, net_rem = 0u, net_den = 1u;
                bool accept = true;
                if (check_est_time) {
                    accept = compute_net_time_saving(
                        run_gap, saved, req_ns, bw_bps, &net_int, &net_rem, &net_den);
                }
                if (accept) {
                    bool better = !found;
                    if (found) {
                        if (check_est_time) {
                            if (net_time_greater(net_int, net_rem, net_den,
                                                 best.net_int, best.net_rem, best.net_den)) {
                                better = true;
                            } else if (!net_time_greater(best.net_int, best.net_rem, best.net_den,
                                                         net_int, net_rem, net_den) &&
                                       run_gap < best.gap) {
                                better = true;
                            }
                        } else {
                            better = ratio_less_u64(run_gap, saved, best.gap, best.saved) ||
                                     (!ratio_less_u64(best.gap, best.saved, run_gap, saved) &&
                                      run_gap < best.gap);
                        }
                    }
                    if (better) {
                        best.first   = i;
                        best.last    = j;
                        best.gap     = run_gap;
                        best.saved   = saved;
                        best.net_int = net_int;
                        best.net_rem = net_rem;
                        best.net_den = net_den;
                        found = true;
                    }
                }
                break;
            }
            if (chunk == 0u) {
                break;
            }
        }
    }

    if (found) {
        *out = best;
    }
    return found;
}

void apply_bridge_run(BridgeState* st, const BridgeCandidate& cand) noexcept {
    PhysSpan& dst = st->spans[cand.first];
    dst.hi = st->spans[cand.last].hi;
    for (std::size_t k = cand.first + 1u; k <= cand.last; ++k) {
        if (st->spans[k].mem_align > dst.mem_align) {
            dst.mem_align = st->spans[k].mem_align;
        }
        st->spans[k].active = 0u;
    }
    st->cur_phys_bytes += cand.gap;
    st->helper_bytes[dst.node] += cand.gap;
    st->helper_extents[dst.node] -= cand.saved;
    st->total_extents -= cand.saved;
    st->span_count = compact_spans(st->spans, st->span_count);
}

enum OptStatus {
    OPT_SOLVED     = 0,
    OPT_INFEASIBLE = 1,
    OPT_FALLBACK   = 2
};

/*
 * Exact necessary upper bound on common packed length T under LYNX_EQUAL_PACKED:
 *   H_phys * T - sum_{!cached} helper_res_bytes <= max_final_phys,
 *   plus per-helper shard/region/max_helper_read ceilings.
 * 100% sound: never excludes any feasible LYNX_EQUAL_PACKED schedule.
 */
uint64_t compute_eq_target_cap(
    const bool*        node_has_stored,
    const bool*        node_fully_cached,
    const uint64_t*    helper_res_bytes,
    uint64_t           max_read,
    uint64_t           overread_budget,
    uint64_t           logical_read_bytes,
    uint64_t           max_helper_read,
    uint64_t           shard_bytes,
    uint64_t           base_align,
    uint64_t           max_transfer_global,
    const RegionEntry* reg_buf,
    RegionIndex        index) noexcept {
    uint64_t h_phys = 0u;
    uint64_t sum_res_hi = 0u;
    uint64_t sum_res_lo = 0u;
    uint64_t eq_cap = UINT64_MAX;

    for (uint32_t nd = 0u; nd < LYNX_MAX_NODES; ++nd) {
        if (!node_has_stored[nd]) {
            continue;
        }
        if (node_fully_cached[nd]) {
            eq_cap = min_u64(eq_cap, shard_bytes);
            continue;
        }
        ++h_phys;
        add_u128(&sum_res_hi, &sum_res_lo, UINT64_C(0), helper_res_bytes[nd]);
        if (max_helper_read > 0u) {
            eq_cap = min_u64(eq_cap, sat_add_u64(helper_res_bytes[nd], max_helper_read));
        }
        if (!index.begin) {
            const uint64_t al_hi = (max_transfer_global > 0u && max_transfer_global < base_align)
                ? UINT64_C(0)
                : implicit_shard_bound_hi(shard_bytes, base_align);
            eq_cap = min_u64(eq_cap, sat_add_u64(helper_res_bytes[nd], al_hi));
        } else {
            uint64_t auth_cap = 0u;
            for (std::size_t ri = index.begin[nd]; ri < index.begin[nd + 1u]; ++ri) {
                const RegionEntry& rg = reg_buf[ri];
                const uint64_t eff_align = max_u64(base_align, rg.offset_align);
                uint64_t eff_max_x = max_transfer_global;
                if (rg.max_transfer > 0u) {
                    eff_max_x = (eff_max_x == 0u) ? rg.max_transfer : min_u64(eff_max_x, rg.max_transfer);
                }
                if (eff_max_x > 0u && eff_max_x < eff_align) continue;
                uint64_t al_lo = 0u;
                if (!round_up_pow2_u64(rg.lo, eff_align, &al_lo)) continue;
                const uint64_t al_hi = round_down_pow2_u64(rg.hi, eff_align);
                if (al_hi > al_lo) {
                    auth_cap = sat_add_u64(auth_cap, al_hi - al_lo);
                }
            }
            eq_cap = min_u64(eq_cap, sat_add_u64(helper_res_bytes[nd], auth_cap));
        }
    }

    if (h_phys > 0u) {
        uint64_t max_final_phys = UINT64_MAX;
        if (max_read > 0u) {
            max_final_phys = min_u64(max_final_phys, max_read);
        }
        if (overread_budget > 0u) {
            max_final_phys = min_u64(max_final_phys, sat_add_u64(logical_read_bytes, overread_budget));
        }
        uint64_t num_hi = sum_res_hi;
        uint64_t num_lo = sum_res_lo;
        add_u128(&num_hi, &num_lo, UINT64_C(0), max_final_phys);
        uint64_t q_hi = 0u, q_lo = 0u, q_rem = 0u;
        div_u128_by_u64(num_hi, num_lo, h_phys, &q_hi, &q_lo, &q_rem);
        const uint64_t global_t_cap = (q_hi != 0u) ? UINT64_MAX : q_lo;
        eq_cap = min_u64(eq_cap, global_t_cap);
    }
    return eq_cap;
}

/* Helper for one 2-row global knapsack pass across node curves (with optional T_cap & choice recording). */
uint64_t run_global_knap_pass(
    std::size_t        node_cnt,
    const uint32_t*    node_ids,
    const std::size_t* node_s_cap,
    const std::size_t* node_curve_off,
    const uint64_t*    all_curves,
    const uint64_t*    min_save_by_node,
    const uint64_t*    packed_before,
    std::size_t        s_target,
    bool               minimize_to_target,
    uint64_t           g_budget,
    uint64_t           t_cap,
    uint64_t*          prev_cost,
    uint64_t*          cur_cost,
    uint32_t*          choice_ds,
    uint32_t*          choice_sp,
    bool               record_choices,
    std::size_t*       out_chosen_s) noexcept {
    const std::size_t stride = s_target + 1u;
    for (std::size_t s = 0u; s < stride; ++s) {
        prev_cost[s] = UINT64_MAX;
    }
    prev_cost[0] = 0u;
    if (record_choices) {
        std::memset(choice_ds, 0, (node_cnt + 1u) * stride * sizeof(uint32_t));
        std::memset(choice_sp, 0, (node_cnt + 1u) * stride * sizeof(uint32_t));
    }

    for (std::size_t ni = 0u; ni < node_cnt; ++ni) {
        const uint32_t    nd    = node_ids[ni];
        const std::size_t s_ni  = node_s_cap[ni];
        const std::size_t ds_lo = minimize_to_target ? static_cast<std::size_t>(min_save_by_node[nd]) : 0u;
        const uint64_t*   nc    = all_curves + node_curve_off[ni];

        for (std::size_t s = 0u; s < stride; ++s) {
            cur_cost[s] = UINT64_MAX;
        }
        const std::size_t row_off = (ni + 1u) * stride;

        for (std::size_t sp = 0u; sp <= s_target; ++sp) {
            const uint64_t base_c = prev_cost[sp];
            if (base_c == UINT64_MAX) {
                continue;
            }
            for (std::size_t ds = ds_lo; ds <= s_ni; ++ds) {
                const uint64_t add_c = nc[ds];
                if (add_c == UINT64_MAX) {
                    continue;
                }
                if (t_cap != UINT64_MAX) {
                    uint64_t next_p = 0u;
                    if (add_overflow_u64(packed_before[nd], add_c, &next_p) || next_p > t_cap) {
                        continue;
                    }
                }
                uint64_t tot_c = 0u;
                if (add_overflow_u64(base_c, add_c, &tot_c) || tot_c > g_budget) {
                    continue;
                }
                std::size_t ns = sp + ds;
                if (ns > s_target) {
                    ns = s_target;
                }
                if (tot_c < cur_cost[ns]) {
                    cur_cost[ns] = tot_c;
                    if (record_choices) {
                        choice_ds[row_off + ns] = static_cast<uint32_t>(ds);
                        choice_sp[row_off + ns] = static_cast<uint32_t>(sp);
                    }
                }
            }
        }
        std::memcpy(prev_cost, cur_cost, stride * sizeof(uint64_t));
    }

    if (minimize_to_target) {
        if (out_chosen_s != nullptr) {
            *out_chosen_s = (prev_cost[s_target] != UINT64_MAX) ? s_target : 0u;
        }
        return prev_cost[s_target];
    }

    for (std::size_t s = s_target; s > 0u; --s) {
        if (prev_cost[s] != UINT64_MAX) {
            if (out_chosen_s != nullptr) {
                *out_chosen_s = s;
            }
            return prev_cost[s];
        }
    }
    if (out_chosen_s != nullptr) {
        *out_chosen_s = 0u;
    }
    return prev_cost[0];
}

/*
 * Unified scratch-backed exact DP + joint knapsack across ALL multi-span groups
 * and ALL helpers (0 large stack arrays, no m<=32 / s<=64 / g<=64 cliffs!):
 *   - minimize_to_target == true: jointly enforces per-helper `min_save_by_node[nd]`
 *     AND global `global_need` from original unmerged spans; under LYNX_EQUAL_PACKED
 *     also enforces `eq_target_cap` and minimizes resulting packed target T first.
 *   - minimize_to_target == false: globally maximizes saved extents for MIN_REQUESTS
 *     without ever clamping & returning OPT_SOLVED early.
 *   - 100% transactional: returns OPT_INFEASIBLE or OPT_FALLBACK with ZERO mutations!
 */
OptStatus optimize_joint_exact(
    BridgeState*    st,
    const uint64_t  min_save_by_node[LYNX_MAX_NODES],
    uint64_t        global_need,
    bool            minimize_to_target,
    bool            use_eq_cap,
    uint64_t        eq_target_cap,
    const bool*     node_has_stored,
    const uint64_t  packed_before[LYNX_MAX_NODES]) noexcept {
    uint64_t t0 = 0u;
    if (use_eq_cap) {
        for (uint32_t nd = 0u; nd < LYNX_MAX_NODES; ++nd) {
            if (node_has_stored[nd] && packed_before[nd] > t0) {
                t0 = packed_before[nd];
            }
        }
        if (minimize_to_target && t0 > eq_target_cap) {
            return OPT_INFEASIBLE;
        }
    }

    std::size_t grp_cnt = 0u;
    uint64_t total_possible = 0u;
    auto& node_possible = st->opt_nsc->opt_node_possible;
    std::memset(node_possible, 0, sizeof(node_possible));

    for (std::size_t i = 0u; i < st->span_count; ) {
        std::size_t j = i + 1u;
        while (j < st->span_count &&
               st->spans[j].node == st->spans[i].node &&
               st->spans[j].region_idx == st->spans[i].region_idx) {
            ++j;
        }
        if ((j - i) >= 2u) {
            if (grp_cnt >= st->grp_cap) {
                return OPT_FALLBACK;
            }
            const std::size_t m = j - i;
            const uint32_t nd = st->spans[i].node;
            st->grp_starts[grp_cnt] = i;
            st->grp_lens[grp_cnt]   = m;
            st->grp_nodes[grp_cnt]  = nd;
            ++grp_cnt;
            node_possible[nd] += static_cast<uint64_t>(m - 1u);
            total_possible    += static_cast<uint64_t>(m - 1u);
        }
        i = j;
    }

    std::size_t s_target = 0u;
    if (minimize_to_target) {
        uint64_t sum_min_save = 0u;
        for (uint32_t nd = 0u; nd < LYNX_MAX_NODES; ++nd) {
            if (min_save_by_node[nd] > node_possible[nd]) {
                return OPT_INFEASIBLE;
            }
            sum_min_save += min_save_by_node[nd];
        }
        const uint64_t req_save = max_u64(global_need, sum_min_save);
        if (req_save == 0u) {
            return OPT_SOLVED;
        }
        if (req_save > total_possible) {
            return OPT_INFEASIBLE;
        }
        s_target = static_cast<std::size_t>(req_save);
    } else {
        if (grp_cnt == 0u || total_possible == 0u) {
            return OPT_SOLVED;
        }
        s_target = static_cast<std::size_t>(total_possible);
    }

    /* Group consecutive multi-span groups by node (node_cnt <= LYNX_MAX_NODES). */
    auto& node_ids       = st->opt_nsc->opt_node_ids;
    auto& node_g_lo      = st->opt_nsc->opt_node_g_lo;
    auto& node_g_hi      = st->opt_nsc->opt_node_g_hi;
    auto& node_s_cap     = st->opt_nsc->opt_node_s_cap;
    auto& node_curve_off = st->opt_nsc->opt_node_curve_off;
    std::size_t node_cnt = 0u;

    for (std::size_t g = 0u; g < grp_cnt; ) {
        std::size_t g2 = g + 1u;
        while (g2 < grp_cnt && st->grp_nodes[g2] == st->grp_nodes[g]) {
            ++g2;
        }
        if (node_cnt >= LYNX_MAX_NODES) {
            return OPT_FALLBACK;
        }
        const uint32_t nd = st->grp_nodes[g];
        node_ids[node_cnt]   = nd;
        node_g_lo[node_cnt]  = g;
        node_g_hi[node_cnt]  = g2;
        node_s_cap[node_cnt] = static_cast<std::size_t>(
            min_u64(node_possible[nd], static_cast<uint64_t>(s_target)));
        ++node_cnt;
        g = g2;
    }

    /* Up-front scratch-pool feasibility check (guarantees 100% transactionality!). */
    std::size_t curves_end = 0u;
    for (std::size_t ni = 0u; ni < node_cnt; ++ni) {
        node_curve_off[ni] = curves_end;
        std::size_t add_len = 0u;
        if (!checked_add_sz(node_s_cap[ni], 1u, &add_len) ||
            !checked_add_sz(curves_end, add_len, &curves_end)) {
            return OPT_FALLBACK;
        }
    }

    std::size_t stride_g = 0u;
    std::size_t two_stride_g = 0u;
    std::size_t need_u64_global = 0u;
    std::size_t need_u32_global = 0u;
    if (!checked_add_sz(s_target, 1u, &stride_g) ||
        !checked_mul_sz(2u, stride_g, &two_stride_g) ||
        !checked_add_sz(curves_end, two_stride_g, &need_u64_global) ||
        !checked_mul_sz(node_cnt + 1u, stride_g, &need_u32_global) ||
        need_u64_global > st->opt_cells ||
        need_u32_global > st->opt_cells) {
        return OPT_FALLBACK;
    }

    for (std::size_t ni = 0u; ni < node_cnt; ++ni) {
        const std::size_t s_ni = node_s_cap[ni];
        const std::size_t g_ni = node_g_hi[ni] - node_g_lo[ni];
        std::size_t ni_stride = 0u;
        std::size_t ni_two = 0u;
        std::size_t ni_u32 = 0u;
        if (!checked_add_sz(s_ni, 1u, &ni_stride) ||
            !checked_mul_sz(2u, ni_stride, &ni_two) ||
            !checked_mul_sz(g_ni + 1u, ni_stride, &ni_u32) ||
            ni_u32 > st->opt_cells) {
            return OPT_FALLBACK;
        }
        for (std::size_t g = node_g_lo[ni]; g < node_g_hi[ni]; ++g) {
            const std::size_t m = st->grp_lens[g];
            const std::size_t s_g = ((m - 1u) < s_ni) ? (m - 1u) : s_ni;
            std::size_t g_stride = 0u;
            std::size_t dp_cells = 0u;
            std::size_t p1a_u64  = 0u;
            std::size_t p1c_u64  = 0u;
            if (!checked_add_sz(s_g, 1u, &g_stride) ||
                !checked_mul_sz(m + 1u, g_stride, &dp_cells) ||
                !checked_add_sz(curves_end, ni_stride, &p1a_u64) ||
                !checked_add_sz(p1a_u64, g_stride, &p1a_u64) ||
                !checked_add_sz(p1a_u64, dp_cells, &p1a_u64) ||
                !checked_add_sz(ni_two, g_stride, &p1c_u64) ||
                !checked_add_sz(p1c_u64, dp_cells, &p1c_u64) ||
                p1a_u64 > st->opt_cells ||
                p1c_u64 > st->opt_cells ||
                dp_cells > st->opt_cells) {
                return OPT_FALLBACK;
            }
        }
    }

    const uint64_t g_budget = remaining_global_gap_budget(st);
    auto& node_h_budget = st->opt_nsc->opt_node_h_budget;

    /* Phase 1A: Build each node's exact min-gap curve node_curve[0..node_s_cap[ni]]. */
    for (std::size_t ni = 0u; ni < node_cnt; ++ni) {
        const uint32_t nd = node_ids[ni];
        uint64_t h_budget = remaining_helper_gap_budget(st, nd);
        if (use_eq_cap) {
            const uint64_t eq_rem = (eq_target_cap > packed_before[nd])
                ? (eq_target_cap - packed_before[nd])
                : UINT64_C(0);
            h_budget = min_u64(h_budget, eq_rem);
        }
        node_h_budget[ni] = h_budget;

        const std::size_t s_ni = node_s_cap[ni];
        uint64_t* cur_curve  = st->opt_u64 + node_curve_off[ni];
        uint64_t* next_curve = st->opt_u64 + curves_end;
        for (std::size_t s = 0u; s <= s_ni; ++s) {
            cur_curve[s] = UINT64_MAX;
        }
        cur_curve[0] = 0u;

        for (std::size_t g = node_g_lo[ni]; g < node_g_hi[ni]; ++g) {
            const std::size_t m = st->grp_lens[g];
            const std::size_t s_g = ((m - 1u) < s_ni) ? (m - 1u) : s_ni;
            uint64_t* grp_curve = next_curve + (s_ni + 1u);
            uint64_t* dp_buf    = grp_curve + (s_g + 1u);

            run_group_dp_scratch(
                st->spans + st->grp_starts[g], m, s_g,
                st->max_gap, h_budget, dp_buf, nullptr, nullptr,
                false, 0u, grp_curve, nullptr);

            for (std::size_t s = 0u; s <= s_ni; ++s) {
                next_curve[s] = UINT64_MAX;
            }
            for (std::size_t sp = 0u; sp <= s_ni; ++sp) {
                if (cur_curve[sp] == UINT64_MAX) continue;
                for (std::size_t ds = 0u; ds <= s_g; ++ds) {
                    const uint64_t ag = grp_curve[ds];
                    if (ag == UINT64_MAX) continue;
                    uint64_t tg = 0u;
                    if (add_overflow_u64(cur_curve[sp], ag, &tg) || tg > h_budget) continue;
                    std::size_t ns = sp + ds;
                    if (ns > s_ni) ns = s_ni;
                    if (tg < next_curve[ns]) {
                        next_curve[ns] = tg;
                    }
                }
            }
            std::memcpy(cur_curve, next_curve, (s_ni + 1u) * sizeof(uint64_t));
        }

        if (minimize_to_target && cur_curve[min_save_by_node[nd]] == UINT64_MAX) {
            return OPT_INFEASIBLE;
        }
    }

    /* Phase 1B: Global knapsack across all nodes (minimizing T first under LYNX_EQUAL_PACKED). */
    uint64_t* prev_cost = st->opt_u64 + curves_end;
    uint64_t* cur_cost  = prev_cost + stride_g;
    uint64_t  best_t_cap = UINT64_MAX;
    std::size_t chosen_total = 0u;

    if (minimize_to_target && use_eq_cap) {
        const uint64_t cost_t0 = run_global_knap_pass(
            node_cnt, node_ids, node_s_cap, node_curve_off, st->opt_u64,
            min_save_by_node, packed_before, s_target, true, g_budget, t0,
            prev_cost, cur_cost, nullptr, nullptr, false, nullptr);
        if (cost_t0 != UINT64_MAX) {
            best_t_cap = t0;
        } else {
            const uint64_t cost_hi = run_global_knap_pass(
                node_cnt, node_ids, node_s_cap, node_curve_off, st->opt_u64,
                min_save_by_node, packed_before, s_target, true, g_budget, eq_target_cap,
                prev_cost, cur_cost, nullptr, nullptr, false, nullptr);
            if (cost_hi == UINT64_MAX) {
                return OPT_INFEASIBLE;
            }
            uint64_t hi = t0;
            for (std::size_t ni = 0u; ni < node_cnt; ++ni) {
                const uint32_t nd = node_ids[ni];
                const uint64_t* nc = st->opt_u64 + node_curve_off[ni];
                for (std::size_t ds = 0u; ds <= node_s_cap[ni]; ++ds) {
                    if (nc[ds] == UINT64_MAX) continue;
                    uint64_t cand_p = 0u;
                    if (!add_overflow_u64(packed_before[nd], nc[ds], &cand_p) &&
                        cand_p <= eq_target_cap && cand_p > hi) {
                        hi = cand_p;
                    }
                }
            }
            uint64_t lo = t0 + UINT64_C(1);
            best_t_cap = hi;
            while (lo <= hi) {
                const uint64_t mid = lo + ((hi - lo) >> 1u);
                const uint64_t cm = run_global_knap_pass(
                    node_cnt, node_ids, node_s_cap, node_curve_off, st->opt_u64,
                    min_save_by_node, packed_before, s_target, true, g_budget, mid,
                    prev_cost, cur_cost, nullptr, nullptr, false, nullptr);
                if (cm != UINT64_MAX) {
                    best_t_cap = mid;
                    if (mid == lo) break;
                    hi = mid - UINT64_C(1);
                } else {
                    if (mid == UINT64_MAX) break;
                    lo = mid + UINT64_C(1);
                }
            }
        }
        const uint64_t final_cost = run_global_knap_pass(
            node_cnt, node_ids, node_s_cap, node_curve_off, st->opt_u64,
            min_save_by_node, packed_before, s_target, true, g_budget, best_t_cap,
            prev_cost, cur_cost, st->opt_u32_a, st->opt_u32_b, true, &chosen_total);
        if (final_cost == UINT64_MAX) {
            return OPT_INFEASIBLE;
        }
    } else {
        const uint64_t final_cost = run_global_knap_pass(
            node_cnt, node_ids, node_s_cap, node_curve_off, st->opt_u64,
            min_save_by_node, packed_before, s_target, minimize_to_target, g_budget, UINT64_MAX,
            prev_cost, cur_cost, st->opt_u32_a, st->opt_u32_b, true, &chosen_total);
        if (minimize_to_target && final_cost == UINT64_MAX) {
            return OPT_INFEASIBLE;
        }
        if (!minimize_to_target && chosen_total == 0u) {
            return OPT_SOLVED;
        }
    }

    /* Phase 1C: Backtrack exact node savings, then per-group savings (still 0 span mutations!). */
    auto& node_save = st->opt_nsc->opt_node_save;
    std::size_t rem_s = chosen_total;
    for (std::size_t ni = node_cnt; ni > 0u; --ni) {
        const std::size_t idx = ni * stride_g + rem_s;
        node_save[ni - 1u] = st->opt_u32_a[idx];
        rem_s = st->opt_u32_b[idx];
    }

    std::memset(st->grp_save, 0, grp_cnt * sizeof(uint32_t));
    for (std::size_t ni = 0u; ni < node_cnt; ++ni) {
        const uint32_t ns_req = node_save[ni];
        if (ns_req == 0u) continue;
        const std::size_t g_lo = node_g_lo[ni];
        const std::size_t g_hi = node_g_hi[ni];
        const std::size_t g_ni = g_hi - g_lo;
        if (g_ni == 1u) {
            st->grp_save[g_lo] = ns_req;
            continue;
        }

        const std::size_t s_ni = node_s_cap[ni];
        const std::size_t ni_stride = s_ni + 1u;
        const uint64_t h_budget = node_h_budget[ni];
        uint64_t* p_row = st->opt_u64;
        uint64_t* c_row = p_row + ni_stride;
        for (std::size_t s = 0u; s < ni_stride; ++s) {
            p_row[s] = UINT64_MAX;
        }
        p_row[0] = 0u;
        std::memset(st->opt_u32_a, 0, (g_ni + 1u) * ni_stride * sizeof(uint32_t));
        std::memset(st->opt_u32_b, 0, (g_ni + 1u) * ni_stride * sizeof(uint32_t));

        for (std::size_t gi = 0u; gi < g_ni; ++gi) {
            const std::size_t g = g_lo + gi;
            const std::size_t m = st->grp_lens[g];
            const std::size_t s_g = ((m - 1u) < s_ni) ? (m - 1u) : s_ni;
            uint64_t* grp_curve = c_row + ni_stride;
            uint64_t* dp_buf    = grp_curve + (s_g + 1u);

            run_group_dp_scratch(
                st->spans + st->grp_starts[g], m, s_g,
                st->max_gap, h_budget, dp_buf, nullptr, nullptr,
                false, 0u, grp_curve, nullptr);

            for (std::size_t s = 0u; s < ni_stride; ++s) {
                c_row[s] = UINT64_MAX;
            }
            const std::size_t row_off = (gi + 1u) * ni_stride;
            for (std::size_t sp = 0u; sp <= s_ni; ++sp) {
                if (p_row[sp] == UINT64_MAX) continue;
                for (std::size_t ds = 0u; ds <= s_g; ++ds) {
                    const uint64_t ag = grp_curve[ds];
                    if (ag == UINT64_MAX) continue;
                    uint64_t tg = 0u;
                    if (add_overflow_u64(p_row[sp], ag, &tg) || tg > h_budget) continue;
                    std::size_t ns = sp + ds;
                    if (ns > s_ni) ns = s_ni;
                    if (tg < c_row[ns]) {
                        c_row[ns] = tg;
                        st->opt_u32_a[row_off + ns] = static_cast<uint32_t>(ds);
                        st->opt_u32_b[row_off + ns] = static_cast<uint32_t>(sp);
                    }
                }
            }
            std::memcpy(p_row, c_row, ni_stride * sizeof(uint64_t));
        }

        std::size_t rem_ni = static_cast<std::size_t>(ns_req);
        for (std::size_t gi = g_ni; gi > 0u; --gi) {
            const std::size_t idx = gi * ni_stride + rem_ni;
            st->grp_save[g_lo + gi - 1u] = st->opt_u32_a[idx];
            rem_ni = st->opt_u32_b[idx];
        }
    }

    /* Phase 2: Apply every chosen group partition using the exact same (s_g, h_budget). */
    for (std::size_t ni = 0u; ni < node_cnt; ++ni) {
        const std::size_t s_ni = node_s_cap[ni];
        const uint64_t h_budget = node_h_budget[ni];
        for (std::size_t g = node_g_lo[ni]; g < node_g_hi[ni]; ++g) {
            const uint32_t gs = st->grp_save[g];
            if (gs == 0u) continue;
            const std::size_t m = st->grp_lens[g];
            const std::size_t s_g = ((m - 1u) < s_ni) ? (m - 1u) : s_ni;
            uint32_t exact_s = 0u;
            run_group_dp_scratch(
                st->spans + st->grp_starts[g], m, s_g,
                st->max_gap, h_budget,
                st->opt_u64, st->opt_u32_a, st->opt_u32_b,
                true, static_cast<std::size_t>(gs), nullptr, &exact_s);
            apply_group_dp_scratch(
                st->spans, st->grp_starts[g], m, s_g, exact_s,
                st->opt_u32_a, st->opt_u32_b);
        }
    }

    st->span_count = compact_spans(st->spans, st->span_count);
    if (!recompute_bridge_accounting(st)) {
        return OPT_FALLBACK;
    }
    return OPT_SOLVED;
}

/* ========================================================================== */
/* Resident-Aware Non-Duplicating Free Space & Equalization Helpers           */
/* ========================================================================== */

/* Largest aligned end in [start_dev, max_hi] whose [start_dev, end) avoids mapped resident ranges. */
uint64_t non_res_forward_limit(
    const lynx_range_t* res_buf,
    std::size_t         res_merged_count,
    const RegionEntry*  rg,
    uint32_t            node,
    uint64_t            start_dev,
    uint64_t            max_hi,
    uint64_t            align) noexcept {
    if (max_hi <= start_dev || res_merged_count == 0u) {
        return max_hi;
    }
    uint64_t lim = max_hi;
    for (std::size_t ri = 0u; ri < res_merged_count; ++ri) {
        const lynx_range_t& r = res_buf[ri];
        if (r.node < node) continue;
        if (r.node > node) break;
        if (r.role != LYNX_STORED) continue;
        uint64_t r_dev_lo = r.off;
        uint64_t r_dev_hi = r.off + r.len;
        if (rg != nullptr) {
            const uint64_t c_lo = max_u64(r_dev_lo, rg->node_off);
            const uint64_t c_hi = min_u64(r_dev_hi, rg->node_end);
            if (c_hi <= c_lo) continue;
            r_dev_lo = rg->base + (c_lo - rg->node_off);
            r_dev_hi = rg->base + (c_hi - rg->node_off);
        }
        if (r_dev_hi <= start_dev) continue;
        if (r_dev_lo >= lim) break;
        if (r_dev_lo <= start_dev) {
            return start_dev;
        }
        const uint64_t cut = round_down_pow2_u64(r_dev_lo, align);
        if (cut < lim) {
            lim = cut;
        }
        if (lim <= start_dev) {
            return start_dev;
        }
    }
    return lim;
}

/* Smallest aligned start in [min_lo, end_dev] whose [start, end_dev) avoids mapped resident ranges. */
uint64_t non_res_backward_limit(
    const lynx_range_t* res_buf,
    std::size_t         res_merged_count,
    const RegionEntry*  rg,
    uint32_t            node,
    uint64_t            min_lo,
    uint64_t            end_dev,
    uint64_t            align) noexcept {
    if (end_dev <= min_lo || res_merged_count == 0u) {
        return min_lo;
    }
    uint64_t lim = min_lo;
    for (std::size_t ri = 0u; ri < res_merged_count; ++ri) {
        const lynx_range_t& r = res_buf[ri];
        if (r.node < node) continue;
        if (r.node > node) break;
        if (r.role != LYNX_STORED) continue;
        uint64_t r_dev_lo = r.off;
        uint64_t r_dev_hi = r.off + r.len;
        if (rg != nullptr) {
            const uint64_t c_lo = max_u64(r_dev_lo, rg->node_off);
            const uint64_t c_hi = min_u64(r_dev_hi, rg->node_end);
            if (c_hi <= c_lo) continue;
            r_dev_lo = rg->base + (c_lo - rg->node_off);
            r_dev_hi = rg->base + (c_hi - rg->node_off);
        }
        if (r_dev_hi <= lim) continue;
        if (r_dev_lo >= end_dev) break;
        if (r_dev_hi >= end_dev) {
            return end_dev;
        }
        uint64_t cut = 0u;
        if (!round_up_pow2_u64(r_dev_hi, align, &cut)) {
            return end_dev;
        }
        if (cut > lim) {
            lim = cut;
        }
        if (lim >= end_dev) {
            return end_dev;
        }
    }
    return lim;
}

/* O(1) amortized next aligned non-resident hole in implicit shard [cur, al_hi) via monotonic r_cur. */
bool next_implicit_non_res_hole(
    const lynx_range_t* nd_res,
    std::size_t         nd_res_cnt,
    std::size_t*        r_cur_io,
    uint64_t*           cur_io,
    uint64_t            al_hi,
    uint64_t            eff_align,
    uint64_t*           out_lo,
    uint64_t*           out_hi) noexcept {
    std::size_t r_cur = *r_cur_io;
    uint64_t    cur   = *cur_io;
    while (cur < al_hi && (al_hi - cur) >= eff_align) {
        while (r_cur < nd_res_cnt && (nd_res[r_cur].off + nd_res[r_cur].len) <= cur) {
            ++r_cur;
        }
        if (r_cur >= nd_res_cnt || nd_res[r_cur].off >= al_hi) {
            *out_lo   = cur;
            *out_hi   = al_hi;
            *cur_io   = al_hi;
            *r_cur_io = r_cur;
            return true;
        }
        const uint64_t hole_end = min_u64(al_hi, round_down_pow2_u64(nd_res[r_cur].off, eff_align));
        if (hole_end > cur) {
            *out_lo   = cur;
            *out_hi   = hole_end;
            *cur_io   = hole_end;
            *r_cur_io = r_cur;
            return true;
        }
        uint64_t next_cur = 0u;
        if (!round_up_pow2_u64(nd_res[r_cur].off + nd_res[r_cur].len, eff_align, &next_cur) ||
            next_cur >= al_hi) {
            *cur_io   = al_hi;
            *r_cur_io = r_cur;
            return false;
        }
        if (next_cur > cur) {
            cur = next_cur;
        }
        ++r_cur;
    }
    *cur_io   = al_hi;
    *r_cur_io = r_cur;
    return false;
}

struct NodeSpareCtx {
    const PhysSpan*    spans;
    std::size_t        span_count;
    const uint8_t*     forbid_gap_after;
    const RegionEntry* reg_buf;
    std::size_t        region_count;
    RegionIndex        index;
    uint64_t           shard_bytes;
    uint64_t           base_align;
    uint64_t           max_transfer_global;
    const bool*        node_fully_cached;
};

/*
 * Populate spare_by_pow2[p] with exact aligned free physical bytes available on
 * `node` (honoring zero-disk-read node_fully_cached[] AND forbidden max_gap barriers!).
 */
void compute_node_spare_pow2(
    const NodeSpareCtx* ctx,
    uint32_t            node,
    uint64_t            spare_by_pow2[64]) noexcept {
    std::memset(spare_by_pow2, 0, sizeof(uint64_t) * 64u);

    /* 100%-resident whole helpers NEVER issue disk reads. */
    if (ctx->node_fully_cached[node]) {
        return;
    }

    if (ctx->region_count == 0u) {
        if (ctx->max_transfer_global > 0u && ctx->max_transfer_global < ctx->base_align) {
            return;
        }
        const uint64_t al_hi = implicit_shard_bound_hi(ctx->shard_bytes, ctx->base_align);
        uint64_t used = 0u;
        uint64_t reserved_barriers = 0u;
        for (std::size_t i = 0u; i < ctx->span_count; ++i) {
            if (ctx->spans[i].node == node) {
                used += (ctx->spans[i].hi - ctx->spans[i].lo);
                if (ctx->forbid_gap_after[i] != 0u) {
                    reserved_barriers += ctx->base_align;
                }
            }
        }
        if (al_hi > used && (al_hi - used) > reserved_barriers) {
            const uint64_t avail = round_down_pow2_u64((al_hi - used) - reserved_barriers, ctx->base_align);
            if (avail >= ctx->base_align) {
                spare_by_pow2[pow2_log2_u64(ctx->base_align)] = avail;
            }
        }
        return;
    }

    for (std::size_t ri = ctx->index.begin[node]; ri < ctx->index.begin[node + 1u]; ++ri) {
        const RegionEntry& rg = ctx->reg_buf[ri];
        const uint64_t eff_align = max_u64(ctx->base_align, rg.offset_align);
        uint64_t eff_max_x = ctx->max_transfer_global;
        if (rg.max_transfer > 0u) {
            eff_max_x = (eff_max_x == 0u) ? rg.max_transfer : min_u64(eff_max_x, rg.max_transfer);
        }
        if (eff_max_x > 0u && eff_max_x < eff_align) {
            continue;
        }
        uint64_t al_lo = 0u;
        if (!round_up_pow2_u64(rg.lo, eff_align, &al_lo)) {
            continue;
        }
        const uint64_t al_hi = round_down_pow2_u64(rg.hi, eff_align);
        if (al_hi <= al_lo) {
            continue;
        }
        uint64_t used = 0u;
        uint64_t reserved_barriers = 0u;
        for (std::size_t i = 0u; i < ctx->span_count; ++i) {
            if (ctx->spans[i].node == node && ctx->spans[i].region_idx == rg.orig_idx) {
                used += (ctx->spans[i].hi - ctx->spans[i].lo);
                if (ctx->forbid_gap_after[i] != 0u) {
                    reserved_barriers += eff_align;
                }
            }
        }
        const uint64_t total_rg = al_hi - al_lo;
        if (total_rg > used && (total_rg - used) > reserved_barriers) {
            const uint64_t avail = round_down_pow2_u64((total_rg - used) - reserved_barriers, eff_align);
            if (avail >= eff_align) {
                const unsigned p = pow2_log2_u64(eff_align);
                spare_by_pow2[p] = sat_add_u64(spare_by_pow2[p], avail);
            }
        }
    }
}

/*
 * Iterative O(p log N) next_valid(p, x) for cyclic residue-interval lifting
 * (zero recursion, guaranteed depth <= 31).
 */
uint64_t eq_next_valid_iter(
    const EqInterval*  eq_levels,
    const std::size_t* level_cnt,
    std::size_t        eq_iv_cap,
    unsigned           start_p,
    uint64_t           x) noexcept {
    uint64_t frame_bq[kEqMaxLevels];
    uint64_t frame_en[kEqMaxLevels];
    uint64_t frame_fb[kEqMaxLevels];
    unsigned depth = 0u;

    unsigned p = start_p;
    uint64_t cur_x = x;
    uint64_t res = 0u;

    while (true) {
        if (p == 0u) {
            res = cur_x;
            break;
        }
        const uint64_t q = UINT64_C(1) << p;
        const uint64_t block_q = (cur_x >> p) << p;
        const uint64_t r = cur_x & (q - UINT64_C(1));
        const EqInterval* ivs = eq_levels + static_cast<std::size_t>(p) * eq_iv_cap;
        const std::size_t cnt = level_cnt[p];

        std::size_t lo = 0u;
        std::size_t hi = cnt;
        while (lo < hi) {
            const std::size_t mid = lo + ((hi - lo) >> 1u);
            if (static_cast<uint64_t>(ivs[mid].hi) < r) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        if (lo == cnt) {
            res = block_q + q + static_cast<uint64_t>(ivs[0].lo);
            break;
        }
        const uint64_t st = static_cast<uint64_t>(ivs[lo].lo);
        const uint64_t en = static_cast<uint64_t>(ivs[lo].hi);
        if (r <= st) {
            res = block_q + st;
            break;
        }
        const uint64_t fb = (lo + 1u < cnt)
            ? static_cast<uint64_t>(ivs[lo + 1u].lo)
            : (q + static_cast<uint64_t>(ivs[0].lo));
        frame_bq[depth] = block_q;
        frame_en[depth] = en;
        frame_fb[depth] = fb;
        ++depth;
        --p;
        cur_x = r;
    }

    while (depth > 0u) {
        --depth;
        res = (res <= frame_en[depth])
            ? (frame_bq[depth] + res)
            : (frame_bq[depth] + frame_fb[depth]);
    }
    return res;
}

/* Intersect sorted disjoint intervals `cur[0..cur_cnt)` with cyclic interval [lo, hi] mod q. */
bool eq_intersect_cyclic(
    const EqInterval* cur,
    std::size_t       cur_cnt,
    uint64_t          lo,
    uint64_t          hi,
    uint64_t          q,
    EqInterval*       dst,
    std::size_t       dst_cap,
    std::size_t*      out_cnt) noexcept {
    std::size_t w = 0u;
    if (hi < q) {
        for (std::size_t i = 0u; i < cur_cnt; ++i) {
            const uint64_t a  = static_cast<uint64_t>(cur[i].lo);
            const uint64_t b  = static_cast<uint64_t>(cur[i].hi);
            const uint64_t na = (a > lo) ? a : lo;
            const uint64_t nb = (b < hi) ? b : hi;
            if (na <= nb) {
                if (w >= dst_cap) return false;
                dst[w].lo = static_cast<uint32_t>(na);
                dst[w].hi = static_cast<uint32_t>(nb);
                ++w;
            }
        }
    } else {
        const uint64_t wrap_hi = hi - q;
        for (std::size_t i = 0u; i < cur_cnt; ++i) {
            const uint64_t a = static_cast<uint64_t>(cur[i].lo);
            const uint64_t b = static_cast<uint64_t>(cur[i].hi);
            if (a > wrap_hi) break;
            const uint64_t nb = (b < wrap_hi) ? b : wrap_hi;
            if (a <= nb) {
                if (w >= dst_cap) return false;
                dst[w].lo = static_cast<uint32_t>(a);
                dst[w].hi = static_cast<uint32_t>(nb);
                ++w;
            }
        }
        for (std::size_t i = 0u; i < cur_cnt; ++i) {
            const uint64_t a = static_cast<uint64_t>(cur[i].lo);
            const uint64_t b = static_cast<uint64_t>(cur[i].hi);
            if (b < lo) continue;
            const uint64_t na = (a > lo) ? a : lo;
            if (na <= b) {
                if (w >= dst_cap) return false;
                dst[w].lo = static_cast<uint32_t>(na);
                dst[w].hi = static_cast<uint32_t>(b);
                ++w;
            }
        }
    }
    *out_cnt = w;
    return true;
}

/* ========================================================================== */
/* Stage 4C-Pre..5 Execution Bundle (Supports Rollback of Optional Stage 4.2) */
/* ========================================================================== */

struct FinalizeCtx {
    const CoalesceRequest* req;
    LynxIoPolicy           policy;
    uint64_t               base_align;
    uint64_t               max_transfer_global;
    uint64_t               max_gap;
    uint64_t               overread_budget;
    uint64_t               max_read;
    uint64_t               max_helper_read;
    uint32_t               max_extents_per_h;
    uint32_t               max_extents_global;
    uint64_t               logical_read_bytes;

    const RegionEntry*     reg_buf;
    std::size_t            region_count;
    RegionIndex            index;
    uint8_t*               reg_used;
    Tier4Item*             t4_contigs;
    std::size_t            t4_contig_cap;
    Tier4Item*             t4_holes;
    std::size_t            t4_hole_cap;
    Tier4Brick*            t4_heap;
    std::size_t            t4_heap_cap;
    const lynx_range_t*    res_buf;
    std::size_t            res_merged_count;
    const ResFragment*     res_frags;
    std::size_t            res_frag_count;

    const bool*            node_has_stored;
    const bool*            node_fully_cached;
    const uint64_t*        helper_res_bytes;

    const PhysSpan*        orig_spans;
    std::size_t            orig_span_count;

    PhysSpan*              spans_a;
    std::size_t*           span_count_io;
    std::size_t            work_span_cap;
    PhysSpan*              spans_b;
    std::size_t            split_cap;
    uint8_t*               forbid_gap_after;

    EqInterval*            eq_levels;
    EqInterval*            eq_tmp;
    std::size_t            eq_iv_cap;
    uint64_t*              eq_s_below; /* >= LYNX_MAX_NODES * 32 entries (disjoint Stage-5 slice of opt_raw) */

    ResPadSpan*            res_pads;
    std::size_t            res_pad_cap;
    std::size_t*           res_pad_count_out;

    std::size_t*           split_count_out;
    CoalesceStats*         stats_io;

    bool                   force_tier4_collapse;
    bool                   tier4_multi_used;
    EqNodeScratch*         eq_nsc;
};

/*
 * Grow existing spans on (node, cur_align) in 3 directional side-priority tiers:
 *   tier 0: outer shard/region boundary sides (no neighbor on that side)
 *   tier 1: sides adjacent to a non-barrier neighbor (forbid_gap_after == 0)
 *   tier 2: sides adjacent to a barrier neighbor (forbid_gap_after == 1)
 * Avoids starving a barrier-constrained neighbor span of zero-extent split slack!
 */
void grow_existing_spans_pass(
    PhysSpan*           spans_a,
    std::size_t         orig_count,
    const uint8_t*      forbid_gap_after,
    const RegionEntry*  reg_buf,
    RegionIndex         index,
    const lynx_range_t* res_buf,
    std::size_t         res_merged_count,
    uint32_t            nd,
    uint64_t            cur_align,
    uint32_t            target_region_idx,
    bool                zero_ext_only,
    bool                avoid_res,
    uint64_t*           deficit_io,
    uint64_t*           helper_bytes_nd,
    uint64_t*           packed_bytes_nd) noexcept {
    for (int side_tier = 0; side_tier < 3 && *deficit_io >= cur_align; ++side_tier) {
        for (std::size_t i = 0u; i < orig_count && *deficit_io >= cur_align; ++i) {
            if (spans_a[i].node != nd || spans_a[i].align != cur_align) {
                continue;
            }
            if (target_region_idx != UINT32_MAX && spans_a[i].region_idx != target_region_idx) {
                continue;
            }
            PhysSpan& sp = spans_a[i];
            const RegionEntry* rg = (sp.region_idx == UINT32_MAX)
                ? nullptr
                : &reg_buf[index.by_orig[sp.region_idx]];

            const bool has_next = (i + 1u < orig_count &&
                                   spans_a[i + 1u].node == sp.node &&
                                   spans_a[i + 1u].region_idx == sp.region_idx);
            const int fwd_tier = !has_next ? 0 : ((forbid_gap_after[i] != 0u) ? 2 : 1);

            const bool has_prev = (i > 0u &&
                                   spans_a[i - 1u].node == sp.node &&
                                   spans_a[i - 1u].region_idx == sp.region_idx);
            const int bwd_tier = !has_prev ? 0 : ((forbid_gap_after[i - 1u] != 0u) ? 2 : 1);

            /* Forward growth (only if forward side matches current side_tier) */
            if (fwd_tier == side_tier) {
                const uint64_t slack = zero_ext_only ? span_zero_ext_slack(sp) : UINT64_MAX;
                const uint64_t cap_def = min_u64(*deficit_io, slack);
                if (cap_def >= cur_align) {
                    uint64_t max_hi = sp.bound_hi;
                    if (has_next) {
                        uint64_t next_lo = spans_a[i + 1u].lo;
                        if (forbid_gap_after[i] != 0u) {
                            next_lo = (next_lo >= cur_align) ? (next_lo - cur_align) : 0u;
                        }
                        max_hi = min_u64(max_hi, next_lo);
                    }
                    max_hi = round_down_pow2_u64(max_hi, cur_align);
                    if (avoid_res && max_hi > sp.hi) {
                        max_hi = non_res_forward_limit(res_buf, res_merged_count, rg, nd, sp.hi, max_hi, cur_align);
                    }
                    if (max_hi > sp.hi) {
                        const uint64_t want = round_down_pow2_u64(cap_def, cur_align);
                        const uint64_t add  = min_u64(want, max_hi - sp.hi);
                        sp.hi += add;
                        *deficit_io -= add;
                        *helper_bytes_nd += add;
                        *packed_bytes_nd += add;
                    }
                }
            }
            if (*deficit_io < cur_align) {
                break;
            }

            /* Backward growth (only if backward side matches current side_tier) */
            if (bwd_tier == side_tier) {
                const uint64_t slack = zero_ext_only ? span_zero_ext_slack(sp) : UINT64_MAX;
                const uint64_t cap_def = min_u64(*deficit_io, slack);
                if (cap_def >= cur_align) {
                    uint64_t min_lo = sp.bound_lo;
                    if (has_prev) {
                        uint64_t prev_hi = spans_a[i - 1u].hi;
                        if (forbid_gap_after[i - 1u] != 0u) {
                            prev_hi = sat_add_u64(prev_hi, cur_align);
                        }
                        min_lo = max_u64(min_lo, prev_hi);
                    }
                    uint64_t aligned_min_lo = 0u;
                    if (round_up_pow2_u64(min_lo, cur_align, &aligned_min_lo) &&
                        aligned_min_lo < sp.lo) {
                        if (avoid_res) {
                            aligned_min_lo = non_res_backward_limit(
                                res_buf, res_merged_count, rg, nd, aligned_min_lo, sp.lo, cur_align);
                        }
                        if (aligned_min_lo < sp.lo) {
                            const uint64_t want = round_down_pow2_u64(cap_def, cur_align);
                            const uint64_t add  = min_u64(want, sp.lo - aligned_min_lo);
                            sp.lo -= add;
                            *deficit_io -= add;
                            *helper_bytes_nd += add;
                            *packed_bytes_nd += add;
                        }
                    }
                }
            }
        }
    }
}

/*
 * Compute exact 0-extent free slack achievable on a sorted existing-span group [grp_lo..grp_hi)
 * inside aligned [al_lo, al_hi) via exact left-to-right gap-chain sweep (respecting barriers).
 */
uint64_t compute_group_free_slack(
    const PhysSpan* spans_a,
    const uint8_t*  forbid_gap_after,
    std::size_t     grp_lo,
    std::size_t     grp_hi,
    uint64_t        al_lo,
    uint64_t        al_hi,
    uint64_t        eff_align,
    uint64_t        eff_chunk,
    uint64_t        avail_rg) noexcept {
    if (eff_chunk == 0u) {
        return avail_rg;
    }
    uint64_t free_rg = 0u;
    uint64_t g_left  = spans_a[grp_lo].lo - al_lo;
    for (std::size_t idx = grp_lo; idx < grp_hi; ++idx) {
        uint64_t g_right = 0u;
        if (idx + 1u < grp_hi) {
            const uint64_t raw_g = spans_a[idx + 1u].lo - spans_a[idx].hi;
            g_right = (forbid_gap_after[idx] != 0u)
                ? ((raw_g >= eff_align) ? (raw_g - eff_align) : UINT64_C(0))
                : raw_g;
        } else {
            g_right = al_hi - spans_a[idx].hi;
        }
        const uint64_t cap_i  = span_zero_ext_slack(spans_a[idx]);
        const uint64_t take_l = min_u64(cap_i, g_left);
        const uint64_t take_r = min_u64(cap_i - take_l, g_right);
        free_rg += take_l + take_r;
        g_left   = g_right - take_r;
    }
    return min_u64(free_rg, avail_rg);
}

/*
 * [A2-R9-P1-1 / A2-R8-P1-1 / A2-R8-P1-2 / A2-R9-P2-1]
 * Provably optimal unified Tiers 1-4 joint-alignment brick selector:
 *   - Ascending p = 0..31 credits 0-extent free_cap[p] first, pushes level-p bricks (T3_GROW + T4)
 *     into a max-heap, and selects minimum bricks meeting req_p = deficit mod 2^(p+1) (deficit at p=31).
 *   - Uses (need_p - 1) / bsz when top.brick_size < need_p so exact multiples run final-brick tie-break,
 *     and records exact win_need_al (never exceeding evaluated single hole) on the final brick.
 *   - Descending p = 31..0 assigns free_used[p] BEFORE bricks so T3_GROW only activates after 100% of
 *     free_cap[p] is consumed at +0 extents!
 */
void select_tier4_bricks_optimal(
    Tier4Item*        items,
    std::size_t       item_cnt,
    const std::size_t level_head[kEqMaxLevels],
    const uint64_t    free_cap[kEqMaxLevels],
    uint64_t          deficit,
    Tier4Brick*       heap,
    std::size_t       heap_cap,
    uint64_t          free_used_out[kEqMaxLevels],
    bool*             ok_out,
    uint64_t*         extents_out) noexcept {
    *ok_out      = false;
    *extents_out = 0u;
    std::memset(free_used_out, 0, sizeof(uint64_t) * kEqMaxLevels);
    for (std::size_t i = 0u; i < item_cnt; ++i) {
        items[i].sel_bytes   = 0u;
        items[i].alloc_bytes = 0u;
    }
    if (deficit == 0u) {
        *ok_out = true;
        return;
    }

    uint64_t sel_cap_by_p[kEqMaxLevels];
    std::memset(sel_cap_by_p, 0, sizeof(sel_cap_by_p));
    std::size_t heap_sz      = 0u;
    uint64_t    selected_cap = 0u;

    for (unsigned p = 0u; p < kEqMaxLevels; ++p) {
        if (free_cap[p] > 0u) {
            selected_cap = sat_add_u64(selected_cap, free_cap[p]);
            if (selected_cap >= deficit) {
                selected_cap = deficit;
                break;
            }
        }

        const uint64_t al = UINT64_C(1) << p;
        for (std::size_t it_i = level_head[p]; it_i != SIZE_MAX; it_i = items[it_i].next_in_level) {
            const Tier4Item& it = items[it_i];
            const uint64_t avail = it.al_hi - it.al_lo;
            if (avail < al) continue;
            const uint64_t full_sz  = (it.eff_chunk == 0u) ? avail : min_u64(it.eff_chunk, avail);
            const uint64_t full_cnt = avail / full_sz;
            const uint64_t rem_sz   = avail % full_sz;
            if (heap_sz >= heap_cap) return;
            tier4_heap_push(heap, &heap_sz, {full_sz, full_cnt, it_i, p, 0u});
            if (rem_sz >= al) {
                if (heap_sz >= heap_cap) return;
                tier4_heap_push(heap, &heap_sz, {rem_sz, UINT64_C(1), it_i, p, 0u});
            }
        }

        const uint64_t req_p = (p + 1u < kEqMaxLevels)
            ? (deficit & ((UINT64_C(1) << (p + 1u)) - UINT64_C(1)))
            : deficit;

        while (selected_cap < req_p) {
            if (heap_sz == 0u) {
                return;
            }
            const uint64_t need_p   = req_p - selected_cap;
            const uint64_t need_tot = deficit - selected_cap;
            Tier4Brick& top = heap[0];

            if (top.brick_size >= need_tot) {
                std::size_t win_k       = 0u;
                bool        have_win    = false;
                bool        win_single  = false;
                std::size_t win_item    = SIZE_MAX;
                uint64_t    win_need_al = 0u;
                for (std::size_t k = 0u; k < heap_sz; ++k) {
                    const Tier4Brick& cb = heap[k];
                    if (cb.brick_count == 0u || cb.brick_size < need_tot) continue;
                    const Tier4Item& cit = items[cb.item_idx];
                    const uint64_t cb_al = UINT64_C(1) << cb.align_p;
                    uint64_t need_al = need_tot;
                    if (!round_up_pow2_u64(need_tot, cb_al, &need_al) || need_al > cb.brick_size) {
                        need_al = cb.brick_size;
                    }
                    const uint64_t cand_tot = cit.sel_bytes + need_al;
                    const bool cand_single  = (cit.max_single_hole >= cand_tot);
                    if (!have_win ||
                        (cand_single != win_single ? cand_single : (cb.item_idx < win_item))) {
                        have_win    = true;
                        win_k       = k;
                        win_single  = cand_single;
                        win_item    = cb.item_idx;
                        win_need_al = need_al;
                    }
                }
                if (!have_win) return;
                const Tier4Brick& wcb = heap[win_k];
                items[wcb.item_idx].sel_bytes += win_need_al;
                sel_cap_by_p[wcb.align_p] = sat_add_u64(sel_cap_by_p[wcb.align_p], win_need_al);
                selected_cap = deficit;
                break;
            }

            if (top.brick_size >= need_p) {
                const uint64_t    bsz = top.brick_size;
                const std::size_t iti = top.item_idx;
                const uint32_t    bp  = top.align_p;
                items[iti].sel_bytes += bsz;
                sel_cap_by_p[bp] = sat_add_u64(sel_cap_by_p[bp], bsz);
                selected_cap     = sat_add_u64(selected_cap, bsz);
                --top.brick_count;
                if (top.brick_count == 0u) {
                    tier4_heap_pop(heap, &heap_sz);
                }
            } else {
                const uint64_t    bsz      = top.brick_size;
                const std::size_t iti      = top.item_idx;
                const uint32_t    bp       = top.align_p;
                const uint64_t    take_cnt = min_u64(top.brick_count, (need_p - UINT64_C(1)) / bsz);
                const uint64_t    add_b    = take_cnt * bsz;
                items[iti].sel_bytes += add_b;
                sel_cap_by_p[bp] = sat_add_u64(sel_cap_by_p[bp], add_b);
                selected_cap     = sat_add_u64(selected_cap, add_b);
                top.brick_count -= take_cnt;
                if (top.brick_count == 0u) {
                    tier4_heap_pop(heap, &heap_sz);
                }
            }
        }
        if (selected_cap >= deficit) {
            break;
        }
    }

    if (selected_cap < deficit) {
        return;
    }

    uint64_t rem = deficit;
    uint64_t actual_ext = 0u;
    for (int p = static_cast<int>(kEqMaxLevels) - 1; p >= 0 && rem > 0u; --p) {
        const uint64_t avail_p = sat_add_u64(free_cap[p], sel_cap_by_p[p]);
        if (avail_p == 0u) continue;
        const uint64_t al = UINT64_C(1) << static_cast<unsigned>(p);
        const uint64_t take_p = min_u64(avail_p, round_down_pow2_u64(rem, al));
        if (take_p == 0u) continue;
        rem -= take_p;
        const uint64_t fu = min_u64(free_cap[p], take_p);
        free_used_out[p] = fu;
        uint64_t brick_take_p = take_p - fu;
        for (std::size_t it_i = level_head[p]; it_i != SIZE_MAX && brick_take_p > 0u;
             it_i = items[it_i].next_in_level) {
            const uint64_t sb = items[it_i].sel_bytes;
            if (sb == 0u) continue;
            const uint64_t give = min_u64(sb, brick_take_p);
            items[it_i].alloc_bytes = give;
            brick_take_p -= give;
            if (give > 0u) {
                actual_ext = sat_add_u64(actual_ext, span_post_split_extents(give, items[it_i].eff_chunk));
            }
        }
        if (brick_take_p != 0u) {
            return;
        }
    }
    if (rem != 0u) {
        return;
    }

    *ok_out      = true;
    *extents_out = actual_ext;
}

/*
 * Emit Tier 4 aligned padding spans inside an empty implicit shard [al_lo, al_hi):
 *   1. Prefer a SINGLE contiguous non-resident hole >= want (0 resident overlap, 1 span, O(M_nd)).
 *   2. Otherwise collect multiple non-resident holes (O(M_nd)), then fill remaining deficit from gaps
 *      into spans_a (working capacity `work_span_cap >= max(split_cap, 4 * frag_cap)`).
 *   3. Collapse [added_start..span_count) into a single contiguous [al_lo, al_lo + taken)
 *      if working capacity is reached OR if multi-hole fragmentation would break max_extents_per_h.
 */
LynxResult emit_tier4_padding_range(
    PhysSpan*           spans_a,
    std::size_t*        span_count_io,
    std::size_t         work_span_cap,
    const lynx_range_t* nd_res,
    std::size_t         nd_res_cnt,
    uint32_t            nd,
    uint32_t            region_idx,
    uint32_t            mem_align,
    uint64_t            al_lo,
    uint64_t            al_hi,
    uint64_t            eff_align,
    uint64_t            bound_lo,
    uint64_t            bound_hi,
    uint64_t            eff_max_x,
    uint32_t            max_extents_per_h,
    uint32_t            max_extents_global,
    uint64_t            remaining_empty_helpers,
    bool                force_tier4_collapse,
    bool*               tier4_multi_used_out,
    uint64_t*           deficit_io,
    uint64_t*           helper_bytes_nd,
    uint64_t*           packed_bytes_nd) noexcept {
    if (al_hi <= al_lo || *deficit_io < eff_align) {
        return LYNX_SUCCESS;
    }
    const uint64_t want = min_u64(round_down_pow2_u64(*deficit_io, eff_align), al_hi - al_lo);
    if (want < eff_align) {
        return LYNX_SUCCESS;
    }

    /* 4a-Single: Prefer a single contiguous non-resident hole >= want (O(M_nd) monotonic sweep)! */
    {
        std::size_t r_cur = 0u;
        uint64_t scan_lo  = al_lo;
        uint64_t hole_lo  = 0u, hole_hi = 0u;
        while (scan_lo < al_hi && (al_hi - scan_lo) >= want &&
               next_implicit_non_res_hole(nd_res, nd_res_cnt, &r_cur, &scan_lo,
                                          al_hi, eff_align, &hole_lo, &hole_hi)) {
            if ((hole_hi - hole_lo) >= want) {
                if (*span_count_io >= work_span_cap) {
                    return LYNX_WORKSPACE_TOO_SMALL;
                }
                PhysSpan& nsp = spans_a[(*span_count_io)++];
                nsp.node         = nd;
                nsp.region_idx   = region_idx;
                nsp.mem_align    = mem_align;
                nsp.active       = 1u;
                nsp.lo           = hole_lo;
                nsp.hi           = hole_lo + want;
                nsp.align        = eff_align;
                nsp.bound_lo     = bound_lo;
                nsp.bound_hi     = bound_hi;
                nsp.max_transfer = eff_max_x;
                *deficit_io -= want;
                *helper_bytes_nd += want;
                *packed_bytes_nd += want;
                return LYNX_SUCCESS;
            }
        }
    }

    /* 4a-Multi + 4b: Collect non-resident holes (O(M_nd)), then fallback gaps if needed (or collapse). */
    const std::size_t added_start = *span_count_io;
    uint64_t rem     = want;
    std::size_t r_cur = 0u;
    uint64_t scan_lo = al_lo;
    uint64_t hole_lo = 0u, hole_hi = 0u;
    bool collapsed   = force_tier4_collapse;

    while (!collapsed && rem >= eff_align &&
           next_implicit_non_res_hole(nd_res, nd_res_cnt, &r_cur, &scan_lo,
                                      al_hi, eff_align, &hole_lo, &hole_hi)) {
        const uint64_t add = min_u64(rem, hole_hi - hole_lo);
        if (add < eff_align) break;
        if (*span_count_io >= work_span_cap) {
            collapsed = true;
            break;
        }
        PhysSpan& nsp = spans_a[(*span_count_io)++];
        nsp.node         = nd;
        nsp.region_idx   = region_idx;
        nsp.mem_align    = mem_align;
        nsp.active       = 1u;
        nsp.lo           = hole_lo;
        nsp.hi           = hole_lo + add;
        nsp.align        = eff_align;
        nsp.bound_lo     = bound_lo;
        nsp.bound_hi     = bound_hi;
        nsp.max_transfer = eff_max_x;
        rem -= add;
    }

    if (!collapsed && rem >= eff_align) {
        const std::size_t added_end = *span_count_io;
        uint64_t fb_cur = al_lo;
        for (std::size_t k = added_start; k <= added_end && rem >= eff_align; ++k) {
            const uint64_t seg_hi = (k < added_end) ? spans_a[k].lo : al_hi;
            if (seg_hi > fb_cur) {
                const uint64_t add = min_u64(rem, seg_hi - fb_cur);
                if (add >= eff_align) {
                    if (*span_count_io >= work_span_cap) {
                        collapsed = true;
                        break;
                    }
                    PhysSpan& nsp = spans_a[(*span_count_io)++];
                    nsp.node         = nd;
                    nsp.region_idx   = region_idx;
                    nsp.mem_align    = mem_align;
                    nsp.active       = 1u;
                    nsp.lo           = fb_cur;
                    nsp.hi           = fb_cur + add;
                    nsp.align        = eff_align;
                    nsp.bound_lo     = bound_lo;
                    nsp.bound_hi     = bound_hi;
                    nsp.max_transfer = eff_max_x;
                    rem -= add;
                }
            }
            if (k < added_end) {
                fb_cur = spans_a[k].hi;
            }
        }
    }

    if (!collapsed && (*span_count_io - added_start) > 1u &&
        (max_extents_per_h > 0u || max_extents_global > 0u)) {
        /* Union our newly added spans locally and check if fragmentation breaks extent caps. */
        heapsort_spans(spans_a + added_start, *span_count_io - added_start);
        const std::size_t merged_new = union_sorted_spans(spans_a + added_start, *span_count_io - added_start);
        *span_count_io = added_start + merged_new;
        if (merged_new > 1u) {
            uint64_t est_node_ext  = 0u;
            uint64_t est_total_ext = 0u;
            for (std::size_t i = 0u; i < *span_count_io; ++i) {
                const uint64_t ext = span_post_split_extents(
                    spans_a[i].hi - spans_a[i].lo, span_split_chunk(spans_a[i]));
                est_total_ext = sat_add_u64(est_total_ext, ext);
                if (spans_a[i].node == nd) {
                    est_node_ext = sat_add_u64(est_node_ext, ext);
                }
            }
            if ((max_extents_per_h > 0u && est_node_ext > static_cast<uint64_t>(max_extents_per_h)) ||
                (max_extents_global > 0u &&
                 sat_add_u64(est_total_ext, remaining_empty_helpers) > static_cast<uint64_t>(max_extents_global))) {
                collapsed = true;
            }
        }
    }

    if (collapsed) {
        if (added_start >= work_span_cap) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
        *span_count_io = added_start;
        PhysSpan& nsp = spans_a[(*span_count_io)++];
        nsp.node         = nd;
        nsp.region_idx   = region_idx;
        nsp.mem_align    = mem_align;
        nsp.active       = 1u;
        nsp.lo           = al_lo;
        nsp.hi           = al_lo + want;
        nsp.align        = eff_align;
        nsp.bound_lo     = bound_lo;
        nsp.bound_hi     = bound_hi;
        nsp.max_transfer = eff_max_x;
        rem = 0u;
    } else if ((*span_count_io - added_start) > 1u && tier4_multi_used_out != nullptr) {
        *tier4_multi_used_out = true;
    }

    const uint64_t added_total = want - rem;
    *deficit_io -= added_total;
    *helper_bytes_nd += added_total;
    *packed_bytes_nd += added_total;
    return LYNX_SUCCESS;
}

/* Emit certified resident padding spans for a 100%-resident whole helper inside [0, shard_bytes). */
LynxResult emit_resident_padding_for_node(
    const ResFragment* res_frags,
    std::size_t        res_frag_count,
    uint32_t           nd,
    uint64_t           shard_bytes,
    uint64_t           deficit,
    ResPadSpan*        res_pads,
    std::size_t        res_pad_cap,
    std::size_t*       res_pad_count,
    uint64_t*          helper_res_pad_bytes_nd) noexcept {
    uint64_t cursor = 0u;
    for (std::size_t i = 0u; i < res_frag_count && deficit > 0u && cursor < shard_bytes; ++i) {
        if (res_frags[i].node != nd) continue;
        const uint64_t f_lo = res_frags[i].off;
        const uint64_t f_hi = res_frags[i].off + res_frags[i].len;
        if (f_lo > cursor) {
            const uint64_t take = min_u64(deficit, f_lo - cursor);
            if (*res_pad_count >= res_pad_cap) {
                return LYNX_WORKSPACE_TOO_SMALL;
            }
            res_pads[(*res_pad_count)++] = {nd, 0u, cursor, take};
            *helper_res_pad_bytes_nd += take;
            deficit -= take;
        }
        if (f_hi > cursor) {
            cursor = f_hi;
        }
    }
    if (deficit > 0u && cursor < shard_bytes) {
        const uint64_t take = min_u64(deficit, shard_bytes - cursor);
        if (*res_pad_count >= res_pad_cap) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
        res_pads[(*res_pad_count)++] = {nd, 0u, cursor, take};
        *helper_res_pad_bytes_nd += take;
        deficit -= take;
    }
    return (deficit == 0u) ? LYNX_SUCCESS : LYNX_IO_BUDGET_EXCEEDED;
}

/* Execute Stage 4C-Pre (Equalization) + Stage 4C (Split) + Stage 5 (Hard Budgets & Revalidation). */
LynxResult equalize_split_and_verify(FinalizeCtx* ctx) noexcept {
    std::size_t span_count = *ctx->span_count_io;
    *ctx->res_pad_count_out = 0u;
    ctx->tier4_multi_used   = false;

    auto& helper_bytes         = ctx->eq_nsc->eq_helper_bytes;
    auto& helper_extents       = ctx->eq_nsc->eq_helper_extents;
    auto& helper_res_pad_bytes = ctx->eq_nsc->eq_helper_res_pad_bytes;
    std::memset(helper_bytes, 0, sizeof(helper_bytes));
    std::memset(helper_extents, 0, sizeof(helper_extents));
    std::memset(helper_res_pad_bytes, 0, sizeof(helper_res_pad_bytes));

    for (std::size_t i = 0u; i < span_count; ++i) {
        const uint64_t slen = ctx->spans_a[i].hi - ctx->spans_a[i].lo;
        if (add_overflow_u64(helper_bytes[ctx->spans_a[i].node], slen, &helper_bytes[ctx->spans_a[i].node])) {
            return LYNX_OVERFLOW;
        }
    }

    /* Mark forbidden gaps (> max_gap) between adjacent spans on the same (node, region_idx). */
    for (std::size_t i = 0u; i < span_count; ++i) {
        ctx->forbid_gap_after[i] = 0u;
        if (ctx->max_gap > 0u && i + 1u < span_count &&
            ctx->spans_a[i].node == ctx->spans_a[i + 1u].node &&
            ctx->spans_a[i].region_idx == ctx->spans_a[i + 1u].region_idx &&
            ctx->spans_a[i + 1u].lo > ctx->spans_a[i].hi &&
            (ctx->spans_a[i + 1u].lo - ctx->spans_a[i].hi) > ctx->max_gap) {
            ctx->forbid_gap_after[i] = 1u;
        }
    }

    /* 4C-Pre: LYNX_EQUAL_PACKED equalization BEFORE max_transfer splitting. */
    if ((ctx->req->request_flags & LYNX_EQUAL_PACKED) != 0u) {
        auto& packed_bytes = ctx->eq_nsc->eq_packed_bytes;
        std::memset(packed_bytes, 0, sizeof(packed_bytes));
        uint64_t target_bytes = 0u;
        bool any_unequal = false;
        bool seen_first  = false;
        uint64_t first_packed = 0u;

        for (uint32_t nd = 0u; nd < LYNX_MAX_NODES; ++nd) {
            if (!ctx->node_has_stored[nd]) continue;
            if (add_overflow_u64(helper_bytes[nd], ctx->helper_res_bytes[nd], &packed_bytes[nd])) {
                return LYNX_OVERFLOW;
            }
            if (!seen_first) {
                first_packed = packed_bytes[nd];
                seen_first = true;
            } else if (packed_bytes[nd] != first_packed) {
                any_unequal = true;
            }
            if (packed_bytes[nd] > target_bytes) {
                target_bytes = packed_bytes[nd];
            }
        }

        if (any_unequal) {
            if (ctx->policy == LYNX_IO_EXACT) {
                return LYNX_IO_BUDGET_EXCEEDED;
            }

            const NodeSpareCtx spare_ctx = {
                ctx->spans_a,
                span_count,
                ctx->forbid_gap_after,
                ctx->reg_buf,
                ctx->region_count,
                ctx->index,
                ctx->req->shard_bytes,
                ctx->base_align,
                ctx->max_transfer_global,
                ctx->node_fully_cached
            };

            /*
             * [A2-R3-P1-1] Exact O(31 * N^2) cyclic residue-interval intersection:
             *   1. Compute each non-fully-cached helper's spare_p[0..31] ONCE and
             *      record S_{<p}(nd) into scratch `eq_s_below` (0 stack bloat!).
             *   2. Intersect allowed cyclic residue intervals modulo 2^p for p=1..max_p
             *      and lift via iterative `eq_next_valid_iter(p - 1, st)`.
             *   3. Minimum mutually attainable target is `t0 + L[max_p][0].lo`.
             */
            const uint64_t t0 = target_bytes;
            uint64_t upper_bound = UINT64_MAX;
            auto& phys_nodes = ctx->eq_nsc->eq_phys_nodes;
            std::size_t phys_cnt = 0u;
            unsigned max_p = 0u;

            for (uint32_t nd = 0u; nd < LYNX_MAX_NODES; ++nd) {
                if (!ctx->node_has_stored[nd]) continue;
                if (ctx->node_fully_cached[nd]) {
                    upper_bound = min_u64(upper_bound, ctx->req->shard_bytes);
                    continue;
                }
                if (ctx->max_helper_read > 0u && helper_bytes[nd] > ctx->max_helper_read) {
                    return LYNX_IO_BUDGET_EXCEEDED;
                }
                uint64_t spare_p[64];
                compute_node_spare_pow2(&spare_ctx, nd, spare_p);
                uint64_t tot_spare = 0u;
                for (unsigned p = 0u; p < kEqMaxLevels; ++p) {
                    const uint64_t coin = UINT64_C(1) << p;
                    if (spare_p[p] >= coin) {
                        if (p > max_p) max_p = p;
                        tot_spare = sat_add_u64(tot_spare, spare_p[p]);
                    }
                }
                uint64_t node_cap = sat_add_u64(packed_bytes[nd], tot_spare);
                if (ctx->max_helper_read > 0u) {
                    const uint64_t hr_cap = sat_add_u64(ctx->helper_res_bytes[nd], ctx->max_helper_read);
                    node_cap = min_u64(node_cap, hr_cap);
                }
                upper_bound = min_u64(upper_bound, node_cap);

                uint64_t acc = 0u;
                uint64_t* s_row = ctx->eq_s_below + phys_cnt * kEqMaxLevels;
                s_row[0] = 0u;
                for (unsigned p = 1u; p < kEqMaxLevels; ++p) {
                    acc = sat_add_u64(acc, spare_p[p - 1u]);
                    s_row[p] = acc;
                }
                phys_nodes[phys_cnt++] = nd;
            }

            if (t0 > upper_bound) {
                return LYNX_IO_BUDGET_EXCEEDED;
            }

            if (max_p > 0u && phys_cnt > 0u) {
                std::size_t level_cnt[kEqMaxLevels];
                std::memset(level_cnt, 0, sizeof(level_cnt));

                for (unsigned p = 1u; p <= max_p; ++p) {
                    const uint64_t q = UINT64_C(1) << p;
                    EqInterval* cur = ctx->eq_levels + static_cast<std::size_t>(p) * ctx->eq_iv_cap;
                    cur[0].lo = 0u;
                    cur[0].hi = static_cast<uint32_t>(q - UINT64_C(1));
                    std::size_t cur_cnt = 1u;

                    for (std::size_t idx = 0u; idx < phys_cnt; ++idx) {
                        const uint64_t s = ctx->eq_s_below[idx * kEqMaxLevels + p];
                        if (s >= q - UINT64_C(1)) {
                            continue;
                        }
                        const uint64_t base_nd = t0 - packed_bytes[phys_nodes[idx]];
                        const uint64_t b  = base_nd & (q - UINT64_C(1));
                        const uint64_t lo = (b == 0u) ? UINT64_C(0) : (q - b);
                        const uint64_t hi = lo + s;
                        std::size_t next_cnt = 0u;
                        if (!eq_intersect_cyclic(
                                cur, cur_cnt, lo, hi, q,
                                ctx->eq_tmp, ctx->eq_iv_cap, &next_cnt)) {
                            return LYNX_WORKSPACE_TOO_SMALL;
                        }
                        if (next_cnt == 0u) {
                            return LYNX_IO_BUDGET_EXCEEDED;
                        }
                        std::memcpy(cur, ctx->eq_tmp, next_cnt * sizeof(EqInterval));
                        cur_cnt = next_cnt;
                    }

                    std::size_t keep = 0u;
                    for (std::size_t k = 0u; k < cur_cnt; ++k) {
                        const uint64_t st2 = eq_next_valid_iter(
                            ctx->eq_levels, level_cnt, ctx->eq_iv_cap,
                            p - 1u, static_cast<uint64_t>(cur[k].lo));
                        if (st2 <= static_cast<uint64_t>(cur[k].hi)) {
                            cur[keep].lo = static_cast<uint32_t>(st2);
                            cur[keep].hi = cur[k].hi;
                            ++keep;
                        }
                    }
                    if (keep == 0u) {
                        return LYNX_IO_BUDGET_EXCEEDED;
                    }
                    level_cnt[p] = keep;
                }

                const uint64_t d_min = static_cast<uint64_t>(
                    ctx->eq_levels[static_cast<std::size_t>(max_p) * ctx->eq_iv_cap].lo);
                if (add_overflow_u64(t0, d_min, &target_bytes) || target_bytes > upper_bound) {
                    return LYNX_IO_BUDGET_EXCEEDED;
                }
            }

            /* Allocate exact padding per helper: resident-only for fully cached, prioritized physical for others. */
            const std::size_t orig_count = span_count;
            auto& node_has_orig_span = ctx->eq_nsc->eq_node_has_orig_span;
            std::memset(node_has_orig_span, 0, sizeof(node_has_orig_span));
            if (ctx->region_count > 0u) {
                std::memset(ctx->reg_used, 0, ctx->region_count * sizeof(uint8_t));
            }
            for (std::size_t i = 0u; i < orig_count; ++i) {
                node_has_orig_span[ctx->spans_a[i].node] = true;
                if (ctx->region_count > 0u && ctx->spans_a[i].region_idx < ctx->region_count) {
                    ctx->reg_used[ctx->spans_a[i].region_idx] = 1u;
                }
            }
            std::size_t res_cursor  = 0u;
            std::size_t span_cursor = 0u;
            for (uint32_t nd = 0u; nd < LYNX_MAX_NODES; ++nd) {
                if (!ctx->node_has_stored[nd] || packed_bytes[nd] == target_bytes) {
                    continue;
                }
                uint64_t deficit = target_bytes - packed_bytes[nd];

                if (ctx->node_fully_cached[nd]) {
                    const LynxResult prc = emit_resident_padding_for_node(
                        ctx->res_frags, ctx->res_frag_count, nd, ctx->req->shard_bytes, deficit,
                        ctx->res_pads, ctx->res_pad_cap, ctx->res_pad_count_out,
                        &helper_res_pad_bytes[nd]);
                    if (prc != LYNX_SUCCESS) {
                        return prc;
                    }
                    packed_bytes[nd] += deficit;
                    continue;
                }

                const std::size_t nd_reg_lo = ctx->index.begin ? ctx->index.begin[nd] : 0u;
                const std::size_t nd_reg_hi = ctx->index.begin ? ctx->index.begin[nd + 1u] : 0u;

                while (res_cursor < ctx->res_merged_count &&
                       (ctx->res_buf[res_cursor].node < nd ||
                        (ctx->res_buf[res_cursor].node == nd && ctx->res_buf[res_cursor].role < LYNX_STORED))) {
                    ++res_cursor;
                }
                const std::size_t nd_res_lo = res_cursor;
                while (res_cursor < ctx->res_merged_count &&
                       ctx->res_buf[res_cursor].node == nd &&
                       ctx->res_buf[res_cursor].role == LYNX_STORED) {
                    ++res_cursor;
                }
                const std::size_t nd_res_hi = res_cursor;

                while (span_cursor < orig_count && ctx->spans_a[span_cursor].node < nd) {
                    ++span_cursor;
                }
                const std::size_t nd_span_lo = span_cursor;
                while (span_cursor < orig_count && ctx->spans_a[span_cursor].node == nd) {
                    ++span_cursor;
                }
                const std::size_t nd_span_hi = span_cursor;

                uint64_t rem_empty_helpers = 0u;
                for (uint32_t nd2 = nd + 1u; nd2 < LYNX_MAX_NODES; ++nd2) {
                    if (ctx->node_has_stored[nd2] && !ctx->node_fully_cached[nd2] &&
                        packed_bytes[nd2] < target_bytes && !node_has_orig_span[nd2]) {
                        ++rem_empty_helpers;
                    }
                }

                if (ctx->region_count == 0u) {
                    if (node_has_orig_span[nd]) {
                        const uint64_t cur_align = ctx->base_align;
                        const uint64_t eff_chunk = (ctx->max_transfer_global == 0u)
                            ? UINT64_C(0)
                            : round_down_pow2_u64(ctx->max_transfer_global, cur_align);
                        const uint64_t al_hi = implicit_shard_bound_hi(ctx->req->shard_bytes, cur_align);
                        const std::size_t grp_k = nd_span_hi - nd_span_lo;
                        uint64_t used = 0u;
                        uint64_t reserved_barriers = 0u;
                        for (std::size_t si = nd_span_lo; si < nd_span_hi; ++si) {
                            used += (ctx->spans_a[si].hi - ctx->spans_a[si].lo);
                            if (ctx->forbid_gap_after[si] != 0u) {
                                reserved_barriers += cur_align;
                            }
                        }
                        const uint64_t avail_sh = (al_hi > used && (al_hi - used) > reserved_barriers)
                            ? round_down_pow2_u64((al_hi - used) - reserved_barriers, cur_align)
                            : UINT64_C(0);
                        const uint64_t free_sh = compute_group_free_slack(
                            ctx->spans_a, ctx->forbid_gap_after, nd_span_lo, nd_span_hi,
                            UINT64_C(0), al_hi, cur_align, eff_chunk, avail_sh);
                        const uint64_t give_free = min_u64(free_sh, round_down_pow2_u64(deficit, cur_align));
                        if (give_free >= cur_align) {
                            const bool can_snap = (eff_chunk > 0u && grp_k > 1u);
                            if (can_snap) {
                                if (grp_k > ctx->split_cap) return LYNX_WORKSPACE_TOO_SMALL;
                                std::memcpy(ctx->spans_b, ctx->spans_a + nd_span_lo, grp_k * sizeof(PhysSpan));
                            }
                            uint64_t sub_def = give_free;
                            grow_existing_spans_pass(
                                ctx->spans_a, orig_count, ctx->forbid_gap_after,
                                ctx->reg_buf, ctx->index, ctx->res_buf, ctx->res_merged_count,
                                nd, cur_align, UINT32_MAX, true, true, &sub_def, &helper_bytes[nd], &packed_bytes[nd]);
                            grow_existing_spans_pass(
                                ctx->spans_a, orig_count, ctx->forbid_gap_after,
                                ctx->reg_buf, ctx->index, ctx->res_buf, ctx->res_merged_count,
                                nd, cur_align, UINT32_MAX, true, false, &sub_def, &helper_bytes[nd], &packed_bytes[nd]);
                            if (sub_def > 0u && can_snap) {
                                const uint64_t grew = give_free - sub_def;
                                std::memcpy(ctx->spans_a + nd_span_lo, ctx->spans_b, grp_k * sizeof(PhysSpan));
                                helper_bytes[nd] -= grew;
                                packed_bytes[nd] -= grew;
                                uint64_t rem_c  = give_free;
                                uint64_t g_left = ctx->spans_a[nd_span_lo].lo;
                                for (std::size_t idx = nd_span_lo; idx < nd_span_hi && rem_c >= cur_align; ++idx) {
                                    PhysSpan& sp = ctx->spans_a[idx];
                                    uint64_t g_right = 0u;
                                    if (idx + 1u < nd_span_hi) {
                                        const uint64_t raw_g = ctx->spans_a[idx + 1u].lo - sp.hi;
                                        g_right = (ctx->forbid_gap_after[idx] != 0u)
                                            ? ((raw_g >= cur_align) ? (raw_g - cur_align) : UINT64_C(0))
                                            : raw_g;
                                    } else {
                                        g_right = al_hi - sp.hi;
                                    }
                                    const uint64_t cap_i  = min_u64(span_zero_ext_slack(sp), rem_c);
                                    const uint64_t take_l = min_u64(cap_i, g_left);
                                    const uint64_t take_r = min_u64(cap_i - take_l, g_right);
                                    sp.lo -= take_l;
                                    sp.hi += take_r;
                                    const uint64_t took = take_l + take_r;
                                    rem_c -= took;
                                    helper_bytes[nd] += took;
                                    packed_bytes[nd] += took;
                                    g_left = g_right - take_r;
                                }
                                sub_def = rem_c;
                            }
                            deficit -= (give_free - sub_def);
                        }
                        if (deficit >= cur_align) {
                            grow_existing_spans_pass(
                                ctx->spans_a, orig_count, ctx->forbid_gap_after,
                                ctx->reg_buf, ctx->index, ctx->res_buf, ctx->res_merged_count,
                                nd, cur_align, UINT32_MAX, false, true, &deficit, &helper_bytes[nd], &packed_bytes[nd]);
                            grow_existing_spans_pass(
                                ctx->spans_a, orig_count, ctx->forbid_gap_after,
                                ctx->reg_buf, ctx->index, ctx->res_buf, ctx->res_merged_count,
                                nd, cur_align, UINT32_MAX, false, false, &deficit, &helper_bytes[nd], &packed_bytes[nd]);
                        }
                    } else if (ctx->max_transfer_global == 0u || ctx->max_transfer_global >= ctx->base_align) {
                        const uint64_t al_hi = implicit_shard_bound_hi(ctx->req->shard_bytes, ctx->base_align);
                        const bool collapse_implicit =
                            ctx->force_tier4_collapse || (ctx->policy != LYNX_IO_MIN_BYTES);
                        const LynxResult t4_rc = emit_tier4_padding_range(
                            ctx->spans_a, &span_count, ctx->work_span_cap,
                            ctx->res_buf + nd_res_lo, nd_res_hi - nd_res_lo,
                            nd, UINT32_MAX, static_cast<uint32_t>(ctx->base_align),
                            UINT64_C(0), al_hi, ctx->base_align,
                            UINT64_C(0), al_hi, ctx->max_transfer_global,
                            ctx->max_extents_per_h, ctx->max_extents_global,
                            rem_empty_helpers, collapse_implicit, &ctx->tier4_multi_used,
                            &deficit, &helper_bytes[nd], &packed_bytes[nd]);
                        if (t4_rc != LYNX_SUCCESS) {
                            return t4_rc;
                        }
                    }
                } else {
                    /*
                     * [A2-R9-P1-1 / A2-R8-P1-1 / A2-R8-P1-2 / A2-R9-P2-1]
                     * Unified Tiers 1-4 globally optimal joint-alignment solver:
                     *   Pass A (O(S_nd)): existing-span regions -> 0-extent free_cap[p] + T3_GROW items.
                     *   Pass B (O(R_nd + M_nd)): empty regions + monotonic resident sweep -> T4 items.
                     *   Select optimal plan on contigs & holes, commit free_used[p] -> T3_GROW -> T4!
                     */
                    uint64_t free_cap[kEqMaxLevels];
                    std::memset(free_cap, 0, sizeof(free_cap));
                    std::size_t contig_cnt = 0u;
                    std::size_t hole_cnt   = 0u;
                    std::size_t contig_head[kEqMaxLevels];
                    std::size_t contig_tail[kEqMaxLevels];
                    std::size_t hole_head[kEqMaxLevels];
                    std::size_t hole_tail[kEqMaxLevels];
                    for (unsigned p = 0u; p < kEqMaxLevels; ++p) {
                        contig_head[p] = SIZE_MAX;
                        contig_tail[p] = SIZE_MAX;
                        hole_head[p]   = SIZE_MAX;
                        hole_tail[p]   = SIZE_MAX;
                    }

                    /* Pass A: existing-span regions on nd */
                    for (std::size_t si = nd_span_lo; si < nd_span_hi; ) {
                        const std::size_t grp_lo = si;
                        const uint32_t ridx      = ctx->spans_a[si].region_idx;
                        const uint64_t eff_align = ctx->spans_a[si].align;
                        const uint64_t eff_max_x = ctx->spans_a[si].max_transfer;
                        const uint64_t b_lo      = ctx->spans_a[si].bound_lo;
                        const uint64_t b_hi      = ctx->spans_a[si].bound_hi;
                        uint64_t used = 0u;
                        uint64_t reserved_barriers = 0u;
                        while (si < nd_span_hi && ctx->spans_a[si].region_idx == ridx) {
                            used += (ctx->spans_a[si].hi - ctx->spans_a[si].lo);
                            if (ctx->forbid_gap_after[si] != 0u) {
                                reserved_barriers += eff_align;
                            }
                            ++si;
                        }
                        const std::size_t grp_hi = si;
                        if (eff_max_x > 0u && eff_max_x < eff_align) continue;
                        uint64_t al_lo = 0u;
                        if (!round_up_pow2_u64(b_lo, eff_align, &al_lo)) continue;
                        const uint64_t al_hi = round_down_pow2_u64(b_hi, eff_align);
                        if (al_hi <= al_lo) continue;
                        const uint64_t total_rg = al_hi - al_lo;
                        if (total_rg <= used || (total_rg - used) <= reserved_barriers) continue;
                        const uint64_t avail_rg = round_down_pow2_u64(
                            (total_rg - used) - reserved_barriers, eff_align);
                        if (avail_rg < eff_align) continue;

                        const unsigned align_p   = pow2_log2_u64(eff_align);
                        const uint64_t eff_chunk = (eff_max_x == 0u)
                            ? UINT64_C(0)
                            : round_down_pow2_u64(eff_max_x, eff_align);
                        const uint64_t free_rg = compute_group_free_slack(
                            ctx->spans_a, ctx->forbid_gap_after, grp_lo, grp_hi,
                            al_lo, al_hi, eff_align, eff_chunk, avail_rg);
                        free_cap[align_p] = sat_add_u64(free_cap[align_p], free_rg);

                        const uint64_t cross_rg = avail_rg - free_rg;
                        if (cross_rg >= eff_align && eff_chunk > 0u) {
                            if (contig_cnt >= ctx->t4_contig_cap || hole_cnt >= ctx->t4_hole_cap) {
                                return LYNX_WORKSPACE_TOO_SMALL;
                            }
                            const std::size_t ci_idx = contig_cnt++;
                            ctx->t4_contigs[ci_idx] = {
                                UINT64_C(0), cross_rg, eff_max_x, eff_chunk,
                                UINT64_C(0), UINT64_C(0), UINT64_C(0), UINT64_C(0),
                                static_cast<std::size_t>(ridx), SIZE_MAX, align_p, kT4ItemT3Grow
                            };
                            if (contig_head[align_p] == SIZE_MAX) {
                                contig_head[align_p] = ci_idx;
                            } else {
                                ctx->t4_contigs[contig_tail[align_p]].next_in_level = ci_idx;
                            }
                            contig_tail[align_p] = ci_idx;

                            const std::size_t hi_idx = hole_cnt++;
                            ctx->t4_holes[hi_idx] = {
                                UINT64_C(0), cross_rg, eff_max_x, eff_chunk,
                                UINT64_C(0), UINT64_C(0), UINT64_C(0), UINT64_C(0),
                                static_cast<std::size_t>(ridx), SIZE_MAX, align_p, kT4ItemT3Grow
                            };
                            if (hole_head[align_p] == SIZE_MAX) {
                                hole_head[align_p] = hi_idx;
                            } else {
                                ctx->t4_holes[hole_tail[align_p]].next_in_level = hi_idx;
                            }
                            hole_tail[align_p] = hi_idx;
                        }
                    }

                    /* Pass B: unused empty regions on nd with O(R_nd + M_nd) monotonic resident sweep */
                    std::size_t r_sweep = nd_res_lo;
                    for (std::size_t ri = nd_reg_lo; ri < nd_reg_hi; ++ri) {
                        const RegionEntry& rg = ctx->reg_buf[ri];
                        if (ctx->reg_used[rg.orig_idx] != 0u) continue;
                        const uint64_t eff_align = max_u64(ctx->base_align, rg.offset_align);
                        uint64_t eff_max_x = ctx->max_transfer_global;
                        if (rg.max_transfer > 0u) {
                            eff_max_x = (eff_max_x == 0u) ? rg.max_transfer : min_u64(eff_max_x, rg.max_transfer);
                        }
                        if (eff_max_x > 0u && eff_max_x < eff_align) continue;
                        uint64_t al_lo = 0u;
                        if (!round_up_pow2_u64(rg.lo, eff_align, &al_lo)) continue;
                        const uint64_t al_hi = round_down_pow2_u64(rg.hi, eff_align);
                        if (al_hi <= al_lo || (al_hi - al_lo) < eff_align) continue;

                        const unsigned align_p   = pow2_log2_u64(eff_align);
                        const uint64_t eff_chunk = (eff_max_x == 0u)
                            ? UINT64_C(0)
                            : round_down_pow2_u64(eff_max_x, eff_align);

                        while (r_sweep < nd_res_hi &&
                               (ctx->res_buf[r_sweep].off + ctx->res_buf[r_sweep].len) <= rg.node_off) {
                            ++r_sweep;
                        }

                        uint64_t cur         = al_lo;
                        uint64_t max_hole    = 0u;
                        uint64_t max_hole_lo = al_lo;
                        for (std::size_t rj = r_sweep;
                             rj < nd_res_hi && ctx->res_buf[rj].off < rg.node_end && cur < al_hi;
                             ++rj) {
                            const lynx_range_t& r = ctx->res_buf[rj];
                            const uint64_t c_lo = max_u64(r.off, rg.node_off);
                            const uint64_t c_hi = min_u64(r.off + r.len, rg.node_end);
                            if (c_hi <= c_lo) continue;
                            const uint64_t r_dev_lo = rg.base + (c_lo - rg.node_off);
                            const uint64_t r_dev_hi = rg.base + (c_hi - rg.node_off);
                            if (r_dev_hi <= cur) continue;
                            if (r_dev_lo >= al_hi) break;
                            const uint64_t hole_end = min_u64(al_hi, round_down_pow2_u64(r_dev_lo, eff_align));
                            if (hole_end > cur) {
                                const uint64_t hlen = hole_end - cur;
                                if (hlen > max_hole) {
                                    max_hole    = hlen;
                                    max_hole_lo = cur;
                                }
                                if (hole_cnt >= ctx->t4_hole_cap) return LYNX_WORKSPACE_TOO_SMALL;
                                const std::size_t hi_idx = hole_cnt++;
                                ctx->t4_holes[hi_idx] = {
                                    cur, hole_end, eff_max_x, eff_chunk,
                                    hlen, cur, UINT64_C(0), UINT64_C(0),
                                    ri, SIZE_MAX, align_p, kT4ItemHole
                                };
                                if (hole_head[align_p] == SIZE_MAX) {
                                    hole_head[align_p] = hi_idx;
                                } else {
                                    ctx->t4_holes[hole_tail[align_p]].next_in_level = hi_idx;
                                }
                                hole_tail[align_p] = hi_idx;
                            }
                            uint64_t next_cur = 0u;
                            if (!round_up_pow2_u64(r_dev_hi, eff_align, &next_cur) || next_cur >= al_hi) {
                                cur = al_hi;
                                break;
                            }
                            if (next_cur > cur) {
                                cur = next_cur;
                            }
                        }
                        if (cur < al_hi) {
                            const uint64_t hlen = al_hi - cur;
                            if (hlen > max_hole) {
                                max_hole    = hlen;
                                max_hole_lo = cur;
                            }
                            if (hole_cnt >= ctx->t4_hole_cap) return LYNX_WORKSPACE_TOO_SMALL;
                            const std::size_t hi_idx = hole_cnt++;
                            ctx->t4_holes[hi_idx] = {
                                cur, al_hi, eff_max_x, eff_chunk,
                                hlen, cur, UINT64_C(0), UINT64_C(0),
                                ri, SIZE_MAX, align_p, kT4ItemHole
                            };
                            if (hole_head[align_p] == SIZE_MAX) {
                                hole_head[align_p] = hi_idx;
                            } else {
                                ctx->t4_holes[hole_tail[align_p]].next_in_level = hi_idx;
                            }
                            hole_tail[align_p] = hi_idx;
                        }

                        if (contig_cnt >= ctx->t4_contig_cap) return LYNX_WORKSPACE_TOO_SMALL;
                        const std::size_t ci_idx = contig_cnt++;
                        ctx->t4_contigs[ci_idx] = {
                            al_lo, al_hi, eff_max_x, eff_chunk,
                            max_hole, max_hole_lo, UINT64_C(0), UINT64_C(0),
                            ri, SIZE_MAX, align_p, kT4ItemContig
                        };
                        if (contig_head[align_p] == SIZE_MAX) {
                            contig_head[align_p] = ci_idx;
                        } else {
                            ctx->t4_contigs[contig_tail[align_p]].next_in_level = ci_idx;
                        }
                        contig_tail[align_p] = ci_idx;
                    }

                    uint64_t free_used_c[kEqMaxLevels];
                    uint64_t free_used_h[kEqMaxLevels];
                    bool     ok_c  = false;
                    uint64_t ext_c = 0u;
                    select_tier4_bricks_optimal(
                        ctx->t4_contigs, contig_cnt, contig_head, free_cap, deficit,
                        ctx->t4_heap, ctx->t4_heap_cap, free_used_c, &ok_c, &ext_c);
                    if (!ok_c) {
                        return LYNX_IO_BUDGET_EXCEEDED;
                    }

                    bool     ok_h  = false;
                    uint64_t ext_h = 0u;
                    select_tier4_bricks_optimal(
                        ctx->t4_holes, hole_cnt, hole_head, free_cap, deficit,
                        ctx->t4_heap, ctx->t4_heap_cap, free_used_h, &ok_h, &ext_h);

                    const bool use_holes = (ok_h && ext_h <= ext_c);
                    uint64_t*         free_used = use_holes ? free_used_h : free_used_c;
                    const Tier4Item*  win_items = use_holes ? ctx->t4_holes : ctx->t4_contigs;
                    const std::size_t win_cnt   = use_holes ? hole_cnt : contig_cnt;

                    /* Commit 0-extent free slack first (Tiers 1-2 + exact gap-chain fallback!). */
                    for (std::size_t si = nd_span_lo; si < nd_span_hi; ) {
                        const std::size_t grp_lo = si;
                        const uint32_t ridx      = ctx->spans_a[si].region_idx;
                        const uint64_t eff_align = ctx->spans_a[si].align;
                        const uint64_t eff_max_x = ctx->spans_a[si].max_transfer;
                        const uint64_t b_lo      = ctx->spans_a[si].bound_lo;
                        const uint64_t b_hi      = ctx->spans_a[si].bound_hi;
                        uint64_t used = 0u;
                        uint64_t reserved_barriers = 0u;
                        while (si < nd_span_hi && ctx->spans_a[si].region_idx == ridx) {
                            used += (ctx->spans_a[si].hi - ctx->spans_a[si].lo);
                            if (ctx->forbid_gap_after[si] != 0u) {
                                reserved_barriers += eff_align;
                            }
                            ++si;
                        }
                        const std::size_t grp_hi = si;
                        const unsigned align_p   = pow2_log2_u64(eff_align);
                        if (free_used[align_p] < eff_align) continue;
                        if (eff_max_x > 0u && eff_max_x < eff_align) continue;
                        uint64_t al_lo = 0u;
                        if (!round_up_pow2_u64(b_lo, eff_align, &al_lo)) continue;
                        const uint64_t al_hi = round_down_pow2_u64(b_hi, eff_align);
                        if (al_hi <= al_lo) continue;
                        const uint64_t total_rg = al_hi - al_lo;
                        if (total_rg <= used || (total_rg - used) <= reserved_barriers) continue;
                        const uint64_t avail_rg = round_down_pow2_u64(
                            (total_rg - used) - reserved_barriers, eff_align);
                        if (avail_rg < eff_align) continue;

                        const uint64_t eff_chunk = (eff_max_x == 0u)
                            ? UINT64_C(0)
                            : round_down_pow2_u64(eff_max_x, eff_align);
                        const uint64_t free_rg = compute_group_free_slack(
                            ctx->spans_a, ctx->forbid_gap_after, grp_lo, grp_hi,
                            al_lo, al_hi, eff_align, eff_chunk, avail_rg);
                        const uint64_t give_free = min_u64(free_rg, free_used[align_p]);
                        if (give_free < eff_align) continue;

                        const std::size_t grp_k = grp_hi - grp_lo;
                        const bool can_snap = (eff_chunk > 0u && grp_k > 1u);
                        if (can_snap) {
                            if (grp_k > ctx->split_cap) return LYNX_WORKSPACE_TOO_SMALL;
                            std::memcpy(ctx->spans_b, ctx->spans_a + grp_lo, grp_k * sizeof(PhysSpan));
                        }
                        uint64_t sub_def = give_free;
                        grow_existing_spans_pass(
                            ctx->spans_a, orig_count, ctx->forbid_gap_after,
                            ctx->reg_buf, ctx->index, ctx->res_buf, ctx->res_merged_count,
                            nd, eff_align, ridx, true, true, &sub_def, &helper_bytes[nd], &packed_bytes[nd]);
                        grow_existing_spans_pass(
                            ctx->spans_a, orig_count, ctx->forbid_gap_after,
                            ctx->reg_buf, ctx->index, ctx->res_buf, ctx->res_merged_count,
                            nd, eff_align, ridx, true, false, &sub_def, &helper_bytes[nd], &packed_bytes[nd]);
                        if (sub_def > 0u && can_snap) {
                            const uint64_t grew = give_free - sub_def;
                            std::memcpy(ctx->spans_a + grp_lo, ctx->spans_b, grp_k * sizeof(PhysSpan));
                            helper_bytes[nd] -= grew;
                            packed_bytes[nd] -= grew;
                            uint64_t rem_c  = give_free;
                            uint64_t g_left = ctx->spans_a[grp_lo].lo - al_lo;
                            for (std::size_t idx = grp_lo; idx < grp_hi && rem_c >= eff_align; ++idx) {
                                PhysSpan& sp = ctx->spans_a[idx];
                                uint64_t g_right = 0u;
                                if (idx + 1u < grp_hi) {
                                    const uint64_t raw_g = ctx->spans_a[idx + 1u].lo - sp.hi;
                                    g_right = (ctx->forbid_gap_after[idx] != 0u)
                                        ? ((raw_g >= eff_align) ? (raw_g - eff_align) : UINT64_C(0))
                                        : raw_g;
                                } else {
                                    g_right = al_hi - sp.hi;
                                }
                                const uint64_t cap_i  = min_u64(span_zero_ext_slack(sp), rem_c);
                                const uint64_t take_l = min_u64(cap_i, g_left);
                                const uint64_t take_r = min_u64(cap_i - take_l, g_right);
                                sp.lo -= take_l;
                                sp.hi += take_r;
                                const uint64_t took = take_l + take_r;
                                rem_c -= took;
                                helper_bytes[nd] += took;
                                packed_bytes[nd] += took;
                                g_left = g_right - take_r;
                            }
                            sub_def = rem_c;
                        }
                        const uint64_t consumed = give_free - sub_def;
                        free_used[align_p] -= consumed;
                        deficit            -= consumed;
                    }

                    /* Commit winning T3_GROW and T4_HOLE / T4_CONTIG items. */
                    for (std::size_t i = 0u; i < win_cnt; ++i) {
                        const Tier4Item& it = win_items[i];
                        if (it.alloc_bytes == 0u) continue;
                        if (it.kind == kT4ItemT3Grow) {
                            const uint32_t ridx      = static_cast<uint32_t>(it.reg_idx);
                            const uint64_t cur_align = UINT64_C(1) << it.align_p;
                            uint64_t sub_def = it.alloc_bytes;
                            grow_existing_spans_pass(
                                ctx->spans_a, orig_count, ctx->forbid_gap_after,
                                ctx->reg_buf, ctx->index, ctx->res_buf, ctx->res_merged_count,
                                nd, cur_align, ridx, false, true, &sub_def, &helper_bytes[nd], &packed_bytes[nd]);
                            grow_existing_spans_pass(
                                ctx->spans_a, orig_count, ctx->forbid_gap_after,
                                ctx->reg_buf, ctx->index, ctx->res_buf, ctx->res_merged_count,
                                nd, cur_align, ridx, false, false, &sub_def, &helper_bytes[nd], &packed_bytes[nd]);
                            deficit -= (it.alloc_bytes - sub_def);
                        } else {
                            if (span_count >= ctx->work_span_cap) {
                                return LYNX_WORKSPACE_TOO_SMALL;
                            }
                            const RegionEntry& rg = ctx->reg_buf[it.reg_idx];
                            const uint64_t emit_lo = (it.kind == kT4ItemHole)
                                ? it.al_lo
                                : ((it.max_single_hole >= it.alloc_bytes) ? it.max_single_hole_lo : it.al_lo);
                            PhysSpan& nsp = ctx->spans_a[span_count++];
                            nsp.node         = nd;
                            nsp.region_idx   = rg.orig_idx;
                            nsp.mem_align    = rg.mem_align;
                            nsp.active       = 1u;
                            nsp.lo           = emit_lo;
                            nsp.hi           = emit_lo + it.alloc_bytes;
                            nsp.align        = UINT64_C(1) << it.align_p;
                            nsp.bound_lo     = rg.lo;
                            nsp.bound_hi     = rg.hi;
                            nsp.max_transfer = it.eff_max_x;
                            deficit -= it.alloc_bytes;
                            helper_bytes[nd] += it.alloc_bytes;
                            packed_bytes[nd] += it.alloc_bytes;
                            ctx->reg_used[rg.orig_idx] = 1u;
                        }
                    }
                }

                if (deficit > 0u) {
                    return LYNX_IO_BUDGET_EXCEEDED;
                }
            }

            heapsort_spans(ctx->spans_a, span_count);
            span_count = union_sorted_spans(ctx->spans_a, span_count);
        }
    }

    /* Stage 5 pre-split check: verify NO original forbidden gap (> max_gap) was bridged! */
    if (ctx->max_gap > 0u && ctx->orig_span_count > 1u) {
        for (std::size_t p = 0u; p + 1u < ctx->orig_span_count; ++p) {
            const PhysSpan& a = ctx->orig_spans[p];
            const PhysSpan& b = ctx->orig_spans[p + 1u];
            if (a.node != b.node || a.region_idx != b.region_idx) continue;
            if (b.lo <= a.hi || (b.lo - a.hi) <= ctx->max_gap) continue;
            for (std::size_t s = 0u; s < span_count; ++s) {
                const PhysSpan& cur = ctx->spans_a[s];
                if (cur.node < a.node || (cur.node == a.node && cur.region_idx < a.region_idx)) continue;
                if (cur.node > a.node || (cur.node == a.node && cur.region_idx > a.region_idx)) break;
                if (cur.lo <= a.hi && cur.hi >= b.lo) {
                    return LYNX_IO_BUDGET_EXCEEDED;
                }
            }
        }
    }

    /* 4C: Split spans exceeding eff_max_transfer into aligned chunks (overflow-safe near UINT64_MAX). */
    std::size_t split_count = 0u;
    for (std::size_t i = 0u; i < span_count; ++i) {
        const PhysSpan& sp = ctx->spans_a[i];
        const uint64_t total_len = sp.hi - sp.lo;
        if (sp.max_transfer == 0u || total_len <= sp.max_transfer) {
            if (split_count >= ctx->split_cap) return LYNX_WORKSPACE_TOO_SMALL;
            ctx->spans_b[split_count++] = sp;
            continue;
        }
        const uint64_t chunk = round_down_pow2_u64(sp.max_transfer, sp.align);
        if (chunk == 0u) {
            return LYNX_IO_BUDGET_EXCEEDED;
        }
        uint64_t cur = sp.lo;
        while (cur < sp.hi) {
            const uint64_t step = min_u64(chunk, sp.hi - cur);
            const uint64_t next = cur + step;
            if (split_count >= ctx->split_cap) return LYNX_WORKSPACE_TOO_SMALL;
            PhysSpan piece = sp;
            piece.lo = cur;
            piece.hi = next;
            ctx->spans_b[split_count++] = piece;
            cur = next;
        }
    }
    if (split_count >= UINT32_MAX) {
        return LYNX_OVERFLOW;
    }

    /* Stage 5: Final exact accounting & hard budget verification. */
    std::memset(helper_bytes, 0, sizeof(helper_bytes));
    std::memset(helper_extents, 0, sizeof(helper_extents));
    ctx->stats_io->read_count         = static_cast<uint32_t>(split_count);
    ctx->stats_io->physical_bytes     = 0u;
    ctx->stats_io->max_helper_bytes   = 0u;
    ctx->stats_io->max_helper_extents = 0u;

    for (std::size_t i = 0u; i < split_count; ++i) {
        const uint64_t slen = ctx->spans_b[i].hi - ctx->spans_b[i].lo;
        const uint32_t nd   = ctx->spans_b[i].node;
        if (add_overflow_u64(ctx->stats_io->physical_bytes, slen, &ctx->stats_io->physical_bytes) ||
            add_overflow_u64(helper_bytes[nd], slen, &helper_bytes[nd])) {
            return LYNX_OVERFLOW;
        }
        ++helper_extents[nd];
        if (helper_extents[nd] > UINT32_MAX) {
            return LYNX_OVERFLOW;
        }
        if (helper_bytes[nd] > ctx->stats_io->max_helper_bytes) {
            ctx->stats_io->max_helper_bytes = helper_bytes[nd];
        }
        if (static_cast<uint32_t>(helper_extents[nd]) > ctx->stats_io->max_helper_extents) {
            ctx->stats_io->max_helper_extents = static_cast<uint32_t>(helper_extents[nd]);
        }
    }

    ctx->stats_io->overread_bytes = (ctx->stats_io->physical_bytes >= ctx->logical_read_bytes)
        ? (ctx->stats_io->physical_bytes - ctx->logical_read_bytes)
        : 0u;

    if ((ctx->max_extents_per_h > 0u && ctx->stats_io->max_helper_extents > ctx->max_extents_per_h) ||
        (ctx->max_extents_global > 0u && ctx->stats_io->read_count > ctx->max_extents_global) ||
        (ctx->overread_budget > 0u && ctx->stats_io->overread_bytes > ctx->overread_budget) ||
        (ctx->max_read > 0u && ctx->stats_io->physical_bytes > ctx->max_read) ||
        (ctx->max_helper_read > 0u && ctx->stats_io->max_helper_bytes > ctx->max_helper_read)) {
        return LYNX_IO_BUDGET_EXCEEDED;
    }

    /* Enforce zero physical reads on 100%-resident whole helpers and uniform packed lengths. */
    bool have_ref = false;
    uint64_t ref_packed = 0u;
    for (uint32_t nd = 0u; nd < LYNX_MAX_NODES; ++nd) {
        if (ctx->node_fully_cached[nd] && helper_bytes[nd] != 0u) {
            return LYNX_INTERNAL_ERROR;
        }
        if ((ctx->req->request_flags & LYNX_EQUAL_PACKED) != 0u && ctx->node_has_stored[nd]) {
            uint64_t tot = 0u;
            if (add_overflow_u64(helper_bytes[nd], ctx->helper_res_bytes[nd], &tot) ||
                add_overflow_u64(tot, helper_res_pad_bytes[nd], &tot)) {
                return LYNX_OVERFLOW;
            }
            if (!have_ref) {
                ref_packed = tot;
                have_ref = true;
            } else if (tot != ref_packed) {
                return LYNX_IO_BUDGET_EXCEEDED;
            }
        }
    }

    *ctx->span_count_io   = span_count;
    *ctx->split_count_out = split_count;
    return LYNX_SUCCESS;
}

/* [A2-R4-P1-2] Retry equalization once with collapsed Tier 4 if multi-hole padding broke extent limits. */
LynxResult finalize_plan_with_tier4_retry(
    FinalizeCtx*    ctx,
    const PhysSpan* src_spans,
    std::size_t     src_count) noexcept {
    *ctx->span_count_io = src_count;
    if (src_count > 0u) {
        std::memcpy(ctx->spans_a, src_spans, src_count * sizeof(PhysSpan));
    }
    ctx->force_tier4_collapse = false;
    ctx->tier4_multi_used     = false;
    LynxResult rc = equalize_split_and_verify(ctx);
    if (ctx->tier4_multi_used &&
        (rc == LYNX_IO_BUDGET_EXCEEDED || rc == LYNX_WORKSPACE_TOO_SMALL)) {
        *ctx->span_count_io = src_count;
        if (src_count > 0u) {
            std::memcpy(ctx->spans_a, src_spans, src_count * sizeof(PhysSpan));
        }
        ctx->force_tier4_collapse = true;
        ctx->tier4_multi_used     = false;
        rc = equalize_split_and_verify(ctx);
    }
    return rc;
}

/*
 * [A2-R6-P2-1] Overflow-safe 128-bit nanosecond plan time aggregating transfer bytes
 * per distinct bandwidth before division. Retains exact rational remainder when all
 * active helpers share a bandwidth (zero truncation error) and 1e-27 s resolution
 * across heterogeneous bandwidths.
 */
struct PlanTime {
    uint64_t ns_hi;
    uint64_t ns_lo;
    uint64_t exact_rem;
    uint64_t exact_den; /* > 0 iff single-bandwidth exact rational remainder is valid */
    uint64_t sub_as;    /* [0, kNsPerSec) = 1e-18 s units */
    uint64_t sub_ys;    /* [0, kNsPerSec) = 1e-27 s units */
};

PlanTime compute_plan_est_time(
    const CoalesceRequest* req,
    const lynx_cost_t*     costs,
    std::size_t            cost_count,
    const PhysSpan*        spans_b,
    std::size_t            split_count,
    EstTimeScratch*        est_nsc) noexcept {
    auto& h_bytes = est_nsc->est_h_bytes;
    auto& h_ext   = est_nsc->est_h_ext;
    std::memset(h_bytes, 0, sizeof(h_bytes));
    std::memset(h_ext, 0, sizeof(h_ext));
    for (std::size_t i = 0u; i < split_count; ++i) {
        const uint32_t nd = spans_b[i].node;
        h_bytes[nd] += (spans_b[i].hi - spans_b[i].lo);
        ++h_ext[nd];
    }

    PlanTime t = {0u, 0u, 0u, 1u, 0u, 0u};
    auto& uniq_bw  = est_nsc->est_uniq_bw;
    auto& bw_bytes = est_nsc->est_bw_bytes;
    std::size_t uniq_cnt = 0u;

    for (uint32_t nd = 0u; nd < LYNX_MAX_NODES; ++nd) {
        if (h_ext[nd] == 0u) continue;
        uint64_t req_ns = 0u, bw_bps = 0u;
        resolve_node_cost(req, costs, cost_count, nd, &req_ns, &bw_bps);

        uint64_t r_hi = 0u, r_lo = 0u;
        mul_u64_wide(h_ext[nd], req_ns, &r_hi, &r_lo);
        add_u128(&t.ns_hi, &t.ns_lo, r_hi, r_lo);

        if (bw_bps > 0u && h_bytes[nd] > 0u) {
            std::size_t slot = uniq_cnt;
            for (std::size_t k = 0u; k < uniq_cnt; ++k) {
                if (uniq_bw[k] == bw_bps) {
                    slot = k;
                    break;
                }
            }
            if (slot == uniq_cnt) {
                uniq_bw[uniq_cnt]  = bw_bps;
                bw_bytes[uniq_cnt] = h_bytes[nd];
                ++uniq_cnt;
            } else {
                bw_bytes[slot] += h_bytes[nd];
            }
        }
    }

    if (uniq_cnt > 1u) {
        t.exact_den = 0u;
    }
    for (std::size_t k = 0u; k < uniq_cnt; ++k) {
        const uint64_t bw_bps = uniq_bw[k];
        uint64_t b_hi = 0u, b_lo = 0u;
        mul_u64_wide(bw_bytes[k], kNsPerSec, &b_hi, &b_lo);
        uint64_t q_hi = 0u, q_lo = 0u, rem = 0u;
        div_u128_by_u64(b_hi, b_lo, bw_bps, &q_hi, &q_lo, &rem);
        add_u128(&t.ns_hi, &t.ns_lo, q_hi, q_lo);

        if (uniq_cnt == 1u) {
            t.exact_rem = rem;
            t.exact_den = bw_bps;
        }

        uint64_t f_hi = 0u, f_lo = 0u, fq_hi = 0u, fq_lo = 0u, f_rem = 0u;
        mul_u64_wide(rem, kNsPerSec, &f_hi, &f_lo);
        div_u128_by_u64(f_hi, f_lo, bw_bps, &fq_hi, &fq_lo, &f_rem);

        uint64_t y_hi = 0u, y_lo = 0u, yq_hi = 0u, yq_lo = 0u, y_rem = 0u;
        mul_u64_wide(f_rem, kNsPerSec, &y_hi, &y_lo);
        div_u128_by_u64(y_hi, y_lo, bw_bps, &yq_hi, &yq_lo, &y_rem);

        t.sub_ys += yq_lo;
        if (t.sub_ys >= kNsPerSec) {
            t.sub_ys -= kNsPerSec;
            ++fq_lo;
        }
        t.sub_as += fq_lo;
        if (t.sub_as >= kNsPerSec) {
            t.sub_as -= kNsPerSec;
            add_u128(&t.ns_hi, &t.ns_lo, UINT64_C(0), UINT64_C(1));
        }
    }
    return t;
}

inline bool plan_time_less(const PlanTime& a, const PlanTime& b) noexcept {
    if (a.ns_hi != b.ns_hi) return a.ns_hi < b.ns_hi;
    if (a.ns_lo != b.ns_lo) return a.ns_lo < b.ns_lo;
    if (a.exact_den != 0u && b.exact_den != 0u) {
        return ratio_less_u64(a.exact_rem, a.exact_den, b.exact_rem, b.exact_den);
    }
    if (a.sub_as != b.sub_as) return a.sub_as < b.sub_as;
    return a.sub_ys < b.sub_ys;
}

} // namespace

std::size_t coalesce_scratch_bytes(
    std::size_t raw_range_count,
    std::size_t resident_count,
    std::size_t region_count,
    std::size_t max_split_sources) noexcept {
    std::size_t split_cap = 0u;
    if (!resolve_split_cap_checked(
            raw_range_count, resident_count, region_count, max_split_sources, &split_cap)) {
        return SIZE_MAX;
    }
    ScratchLayout layout{};
    if (!compute_scratch_layout(raw_range_count, resident_count, region_count, split_cap, &layout)) {
        return SIZE_MAX;
    }
    return layout.total_bytes;
}

LynxResult coalesce_io_ranges(
    const CoalesceRequest* req,
    void*                  scratch,
    std::size_t            scratch_bytes,
    CoalesceOutputs*       out) noexcept {
    /* ---------------------------------------------------------------------- */
    /* Stage 0: Strict Input, Reserved, Limits, Overflow & Overlap Validation */
    /* ---------------------------------------------------------------------- */
    if (req == nullptr || out == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (req->reserved != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if ((req->ranges == nullptr) != (req->range_count == 0u)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if ((req->node_racks == nullptr) != (req->node_rack_count == 0u) ||
        req->node_rack_count > LYNX_MAX_NODES) {
        return LYNX_INVALID_ARGUMENT;
    }
    if ((out->exact == nullptr && out->exact_cap > 0u) ||
        (out->sources == nullptr && out->sources_cap > 0u) ||
        (out->map == nullptr && out->map_cap > 0u)) {
        return LYNX_INVALID_ARGUMENT;
    }
    constexpr uint32_t kAllowedReqFlags =
        static_cast<uint32_t>(LYNX_WHOLE_HELPERS | LYNX_EQUAL_PACKED);
    if ((req->request_flags & ~kAllowedReqFlags) != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if ((req->request_flags & LYNX_WHOLE_HELPERS) != 0u && req->shard_bytes == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }

    LynxIoPolicy policy                = LYNX_IO_MIN_BYTES;
    uint32_t     sector_bytes_cfg      = kDefaultSectorBytes;
    uint32_t     max_extents_per_h     = 0u;
    uint32_t     max_extents_global    = 0u;
    uint64_t     max_transfer_global   = 0u;
    uint64_t     max_gap               = 0u;
    uint64_t     overread_budget       = 0u;
    uint64_t     max_read              = 0u;
    uint64_t     max_helper_read       = 0u;
    const lynx_region_t* regions       = nullptr;
    std::size_t  region_count          = 0u;
    const lynx_range_t*  resident      = nullptr;
    std::size_t  resident_count        = 0u;
    const lynx_cost_t*   costs         = nullptr;
    std::size_t  cost_count            = 0u;

    if (req->limits != nullptr) {
        const lynx_io_limits_t* lim = req->limits;
        if (lim->reserved != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (lim->policy > LYNX_IO_MIN_ESTIMATED_TIME) {
            return LYNX_INVALID_ARGUMENT;
        }
        if ((lim->regions == nullptr) != (lim->region_count == 0u) ||
            (lim->resident == nullptr) != (lim->resident_count == 0u) ||
            (lim->costs == nullptr) != (lim->cost_count == 0u)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (lim->sector_bytes != 0u && !is_pow2_u64(lim->sector_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        policy              = lim->policy;
        sector_bytes_cfg    = (lim->sector_bytes == 0u) ? kDefaultSectorBytes : lim->sector_bytes;
        max_extents_per_h   = lim->max_extents_per_helper;
        max_extents_global  = lim->max_extents;
        max_transfer_global = lim->max_transfer;
        max_gap             = lim->max_gap;
        overread_budget     = lim->overread_budget;
        max_read            = lim->max_read;
        max_helper_read     = lim->max_helper_read;
        regions             = lim->regions;
        region_count        = lim->region_count;
        resident            = lim->resident;
        resident_count      = lim->resident_count;
        costs               = lim->costs;
        cost_count          = lim->cost_count;
    }

    if (req->range_count >= UINT32_MAX ||
        region_count >= UINT32_MAX ||
        resident_count >= UINT32_MAX) {
        return LYNX_OVERFLOW;
    }

    /* Strict overflow-safe overlap validation (including scratch even when range_count == 0). */
    ByteSpan w_spans[5];
    ByteSpan r_spans[7];
    if (!make_byte_span(out, 1u, sizeof(CoalesceOutputs), &w_spans[0]) ||
        !make_byte_span(out->exact, out->exact_cap, sizeof(lynx_range_t), &w_spans[1]) ||
        !make_byte_span(out->sources, out->sources_cap, sizeof(lynx_source_t), &w_spans[2]) ||
        !make_byte_span(out->map, out->map_cap, sizeof(lynx_piece_t), &w_spans[3])) {
        return LYNX_OVERFLOW;
    }
    if (scratch != nullptr && scratch_bytes > 0u) {
        if (!make_byte_span(scratch, scratch_bytes, 1u, &w_spans[4])) {
            return LYNX_OVERFLOW;
        }
    } else {
        w_spans[4] = {0u, 0u};
    }

    if (!make_byte_span(req, 1u, sizeof(CoalesceRequest), &r_spans[0]) ||
        !make_byte_span(req->ranges, req->range_count, sizeof(lynx_range_t), &r_spans[1]) ||
        !make_byte_span(req->limits, (req->limits != nullptr) ? 1u : 0u, sizeof(lynx_io_limits_t), &r_spans[2]) ||
        !make_byte_span(regions, region_count, sizeof(lynx_region_t), &r_spans[3]) ||
        !make_byte_span(resident, resident_count, sizeof(lynx_range_t), &r_spans[4]) ||
        !make_byte_span(costs, cost_count, sizeof(lynx_cost_t), &r_spans[5]) ||
        !make_byte_span(req->node_racks, req->node_rack_count, sizeof(uint32_t), &r_spans[6])) {
        return LYNX_OVERFLOW;
    }

    for (std::size_t i = 0u; i < 5u; ++i) {
        for (std::size_t j = i + 1u; j < 5u; ++j) {
            if (byte_spans_overlap(w_spans[i], w_spans[j])) {
                return LYNX_OVERLAP;
            }
        }
        for (std::size_t j = 0u; j < 7u; ++j) {
            if (byte_spans_overlap(w_spans[i], r_spans[j])) {
                return LYNX_OVERLAP;
            }
        }
    }

    for (std::size_t i = 0u; i < cost_count; ++i) {
        if (costs[i].reserved != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
    }

    const uint64_t base_align = (policy == LYNX_IO_EXACT)
        ? UINT64_C(1)
        : static_cast<uint64_t>(sector_bytes_cfg);

    for (std::size_t i = 0u; i < req->range_count; ++i) {
        const lynx_range_t& r = req->ranges[i];
        if (r.node >= LYNX_MAX_NODES || r.role > LYNX_FRAME) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (r.len == 0u) {
            return LYNX_BAD_SLICE;
        }
        uint64_t end = 0u;
        if (add_overflow_u64(r.off, r.len, &end)) {
            return LYNX_OVERFLOW;
        }
        if (req->shard_bytes > 0u && end > req->shard_bytes) {
            return LYNX_BAD_SLICE;
        }
    }

    for (std::size_t i = 0u; i < resident_count; ++i) {
        const lynx_range_t& r = resident[i];
        if (r.node >= LYNX_MAX_NODES || r.role > LYNX_FRAME) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (r.len == 0u) {
            return LYNX_BAD_SLICE;
        }
        uint64_t end = 0u;
        if (add_overflow_u64(r.off, r.len, &end)) {
            return LYNX_OVERFLOW;
        }
        if (req->shard_bytes > 0u && end > req->shard_bytes) {
            return LYNX_BAD_SLICE;
        }
    }

    for (std::size_t i = 0u; i < region_count; ++i) {
        const lynx_region_t& rg = regions[i];
        if (rg.node >= LYNX_MAX_NODES) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (rg.len == 0u) {
            return LYNX_BAD_SLICE;
        }
        if ((rg.offset_align != 0u && !is_pow2_u64(rg.offset_align)) ||
            (rg.mem_align != 0u && !is_pow2_u64(rg.mem_align))) {
            return LYNX_INVALID_ARGUMENT;
        }
        uint64_t node_end = 0u;
        uint64_t dev_end  = 0u;
        if (add_overflow_u64(rg.node_off, rg.len, &node_end) ||
            add_overflow_u64(rg.base, rg.len, &dev_end)) {
            return LYNX_OVERFLOW;
        }
        if (rg.lo > rg.hi || rg.base < rg.lo || dev_end > rg.hi) {
            return LYNX_BAD_SLICE;
        }
    }

    /* Fast path for empty request (overlap already validated above). */
    if (req->range_count == 0u) {
        out->exact_count  = 0u;
        out->source_count = 0u;
        out->map_count    = 0u;
        std::memset(&out->stats, 0, sizeof(out->stats));
        return LYNX_SUCCESS;
    }

    std::size_t min_split_cap = 0u;
    ScratchLayout min_layout{};
    if (!resolve_split_cap_checked(req->range_count, resident_count, region_count, 0u, &min_split_cap) ||
        !compute_scratch_layout(req->range_count, resident_count, region_count, min_split_cap, &min_layout)) {
        return LYNX_OVERFLOW;
    }
    if (scratch == nullptr || scratch_bytes < min_layout.total_bytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if ((reinterpret_cast<std::uintptr_t>(scratch) % LYNX_ALIGNMENT) != 0u) {
        return LYNX_BAD_ALIGNMENT;
    }

    ScratchLayout layout{};
    if (!find_max_scratch_layout(
            req->range_count, resident_count, region_count,
            min_split_cap, min_layout, scratch_bytes, &layout)) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    unsigned char* const scratch_raw = ::new (scratch) unsigned char[scratch_bytes];
    ScratchArena arena = {scratch_raw, scratch_bytes, 0u};
    const std::size_t frag_cap      = layout.frag_cap;
    const std::size_t work_span_cap = layout.work_span_cap;
    const std::size_t res_pad_cap   = layout.res_pad_cap;
    const std::size_t split_cap     = layout.split_cap;
    const std::size_t dp_cap        = layout.dp_cap;
    const std::size_t eq_iv_cap     = layout.eq_iv_cap;
    const std::size_t opt_cells     = layout.opt_cells;
    const std::size_t max_src_cap   = layout.src_cap;
    const std::size_t max_map_cap   = layout.map_cap;
    const std::size_t eq_all_cap    = kEqMaxLevels * eq_iv_cap;

    unsigned char* exact_buf_raw        = arena_alloc(&arena, layout.raw_cap, sizeof(lynx_range_t), 64u);
    unsigned char* res_buf_raw          = arena_alloc(&arena, layout.res_cap, sizeof(lynx_range_t), 64u);
    unsigned char* reg_buf_raw          = arena_alloc(&arena, layout.reg_cap, sizeof(RegionEntry), 64u);
    uint32_t* reg_begin = nullptr;
    uint32_t* reg_by_orig = nullptr;
    if (region_count != 0u) {
        auto* bounds = arena_alloc(&arena, LYNX_MAX_NODES + 1u, sizeof(uint32_t), 64u);
        auto* inverse = arena_alloc(&arena, region_count, sizeof(uint32_t), 64u);
        if (!bounds || !inverse) return LYNX_WORKSPACE_TOO_SMALL;
        reg_begin = ::new (bounds) uint32_t[LYNX_MAX_NODES + 1u];
        reg_by_orig = ::new (inverse) uint32_t[region_count];
    }
    const RegionIndex index{reg_begin, reg_by_orig};
    unsigned char* reg_used_raw         = arena_alloc(&arena, layout.reg_cap, sizeof(uint8_t), 64u);
    unsigned char* t4_contigs_raw       = arena_alloc(&arena, layout.reg_cap, sizeof(Tier4Item), 64u);
    unsigned char* t4_holes_raw         = arena_alloc(&arena, layout.t4_hole_cap, sizeof(Tier4Item), 64u);
    unsigned char* t4_heap_raw          = arena_alloc(&arena, layout.t4_heap_cap, sizeof(Tier4Brick), 64u);
    unsigned char* read_frags_raw       = arena_alloc(&arena, frag_cap, sizeof(ReadFragment), 64u);
    unsigned char* res_frags_raw        = arena_alloc(&arena, frag_cap, sizeof(ResFragment), 64u);
    unsigned char* res_pads_raw         = arena_alloc(&arena, res_pad_cap, sizeof(ResPadSpan), 64u);
    unsigned char* sup_frags_raw        = arena_alloc(&arena, layout.raw_cap, sizeof(SuppliedFragment), 64u);
    unsigned char* spans_a_raw          = arena_alloc(&arena, work_span_cap, sizeof(PhysSpan), 64u);
    unsigned char* spans_b_raw          = arena_alloc(&arena, split_cap, sizeof(PhysSpan), 64u);
    unsigned char* orig_spans_raw       = arena_alloc(&arena, work_span_cap, sizeof(PhysSpan), 64u);
    unsigned char* saved_spans_raw      = arena_alloc(&arena, work_span_cap, sizeof(PhysSpan), 64u);
    unsigned char* opt_spans_raw        = arena_alloc(&arena, work_span_cap, sizeof(PhysSpan), 64u);
    unsigned char* forbid_gap_after_raw = arena_alloc(&arena, work_span_cap, sizeof(uint8_t), 64u);
    unsigned char* dp_ext_raw           = arena_alloc(&arena, dp_cap, sizeof(uint64_t), 64u);
    unsigned char* dp_gap_raw           = arena_alloc(&arena, dp_cap, sizeof(uint64_t), 64u);
    unsigned char* dp_prev_raw          = arena_alloc(&arena, dp_cap, sizeof(uint32_t), 64u);
    unsigned char* eq_levels_raw        = arena_alloc(&arena, eq_all_cap, sizeof(EqInterval), 64u);
    unsigned char* eq_tmp_raw           = arena_alloc(&arena, eq_iv_cap, sizeof(EqInterval), 64u);
    unsigned char* grp_starts_raw       = arena_alloc(&arena, work_span_cap, sizeof(std::size_t), 64u);
    unsigned char* grp_lens_raw         = arena_alloc(&arena, work_span_cap, sizeof(std::size_t), 64u);
    unsigned char* grp_nodes_raw        = arena_alloc(&arena, work_span_cap, sizeof(uint32_t), 64u);
    unsigned char* grp_save_raw         = arena_alloc(&arena, work_span_cap, sizeof(uint32_t), 64u);
    unsigned char* opt_raw              = arena_alloc(&arena, opt_cells, sizeof(uint64_t), 64u);
    unsigned char* opt_u32_a_raw        = arena_alloc(&arena, opt_cells, sizeof(uint32_t), 64u);
    unsigned char* opt_u32_b_raw        = arena_alloc(&arena, opt_cells, sizeof(uint32_t), 64u);
    unsigned char* final_srcs_raw       = arena_alloc(&arena, max_src_cap, sizeof(lynx_source_t), 64u);
    unsigned char* final_map_raw        = arena_alloc(&arena, max_map_cap, sizeof(lynx_piece_t), 64u);

    if (exact_buf_raw == nullptr || res_buf_raw == nullptr || reg_buf_raw == nullptr ||
        reg_used_raw == nullptr || t4_contigs_raw == nullptr || t4_holes_raw == nullptr || t4_heap_raw == nullptr ||
        read_frags_raw == nullptr || res_frags_raw == nullptr || res_pads_raw == nullptr ||
        sup_frags_raw == nullptr || spans_a_raw == nullptr || spans_b_raw == nullptr ||
        orig_spans_raw == nullptr || saved_spans_raw == nullptr || opt_spans_raw == nullptr ||
        forbid_gap_after_raw == nullptr || dp_ext_raw == nullptr || dp_gap_raw == nullptr ||
        dp_prev_raw == nullptr || eq_levels_raw == nullptr || eq_tmp_raw == nullptr ||
        grp_starts_raw == nullptr || grp_lens_raw == nullptr || grp_nodes_raw == nullptr ||
        grp_save_raw == nullptr || opt_raw == nullptr || opt_u32_a_raw == nullptr ||
        opt_u32_b_raw == nullptr || final_srcs_raw == nullptr || final_map_raw == nullptr ||
        max_src_cap * sizeof(lynx_source_t) < sizeof(Stage1To5NodeScratch) ||
        max_map_cap * sizeof(lynx_piece_t) < sizeof(Stage4NodeScratch) ||
        work_span_cap * sizeof(PhysSpan) < sizeof(OptNodeScratch) ||
        opt_cells * sizeof(uint64_t) < kEstTimeScratchOffBytes + sizeof(EstTimeScratch)) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    auto* exact_buf        = ::new (static_cast<void*>(exact_buf_raw)) lynx_range_t[layout.raw_cap];
    auto* res_buf          = ::new (static_cast<void*>(res_buf_raw)) lynx_range_t[layout.res_cap];
    auto* reg_buf          = ::new (static_cast<void*>(reg_buf_raw)) RegionEntry[layout.reg_cap];
    auto* reg_used         = ::new (static_cast<void*>(reg_used_raw)) uint8_t[layout.reg_cap];
    auto* t4_contigs       = ::new (static_cast<void*>(t4_contigs_raw)) Tier4Item[layout.reg_cap];
    auto* t4_holes         = ::new (static_cast<void*>(t4_holes_raw)) Tier4Item[layout.t4_hole_cap];
    auto* t4_heap          = ::new (static_cast<void*>(t4_heap_raw)) Tier4Brick[layout.t4_heap_cap];
    auto* read_frags       = ::new (static_cast<void*>(read_frags_raw)) ReadFragment[frag_cap];
    auto* res_frags        = ::new (static_cast<void*>(res_frags_raw)) ResFragment[frag_cap];
    auto* res_pads         = ::new (static_cast<void*>(res_pads_raw)) ResPadSpan[res_pad_cap];
    auto* sup_frags        = ::new (static_cast<void*>(sup_frags_raw)) SuppliedFragment[layout.raw_cap];
    auto* spans_a          = ::new (static_cast<void*>(spans_a_raw)) PhysSpan[work_span_cap];
    auto* spans_b          = ::new (static_cast<void*>(spans_b_raw)) PhysSpan[split_cap];
    auto* orig_spans       = ::new (static_cast<void*>(orig_spans_raw)) PhysSpan[work_span_cap];
    auto* saved_spans      = ::new (static_cast<void*>(saved_spans_raw)) PhysSpan[work_span_cap];
    auto* forbid_gap_after = ::new (static_cast<void*>(forbid_gap_after_raw)) uint8_t[work_span_cap];
    auto* dp_ext           = ::new (static_cast<void*>(dp_ext_raw)) uint64_t[dp_cap];
    auto* dp_gap           = ::new (static_cast<void*>(dp_gap_raw)) uint64_t[dp_cap];
    auto* dp_prev          = ::new (static_cast<void*>(dp_prev_raw)) uint32_t[dp_cap];
    auto* eq_levels        = ::new (static_cast<void*>(eq_levels_raw)) EqInterval[eq_all_cap];
    auto* eq_tmp           = ::new (static_cast<void*>(eq_tmp_raw)) EqInterval[eq_iv_cap];
    auto* grp_starts       = ::new (static_cast<void*>(grp_starts_raw)) std::size_t[work_span_cap];
    auto* grp_lens         = ::new (static_cast<void*>(grp_lens_raw)) std::size_t[work_span_cap];
    auto* grp_nodes        = ::new (static_cast<void*>(grp_nodes_raw)) uint32_t[work_span_cap];
    auto* grp_save         = ::new (static_cast<void*>(grp_save_raw)) uint32_t[work_span_cap];
    auto* opt_u32_a        = ::new (static_cast<void*>(opt_u32_a_raw)) uint32_t[opt_cells];
    auto* opt_u32_b        = ::new (static_cast<void*>(opt_u32_b_raw)) uint32_t[opt_cells];
    auto* nsc              = ::new (static_cast<void*>(final_srcs_raw)) Stage1To5NodeScratch;

    for (std::size_t i = 0u; i < region_count; ++i) {
        const lynx_region_t& rg = regions[i];
        reg_buf[i].orig_idx     = static_cast<uint32_t>(i);
        reg_buf[i].node         = rg.node;
        reg_buf[i].node_off     = rg.node_off;
        reg_buf[i].node_end     = rg.node_off + rg.len;
        reg_buf[i].base         = rg.base;
        reg_buf[i].lo           = rg.lo;
        reg_buf[i].hi           = rg.hi;
        reg_buf[i].offset_align = (rg.offset_align == 0u) ? UINT64_C(1) : static_cast<uint64_t>(rg.offset_align);
        reg_buf[i].mem_align    = (rg.mem_align == 0u) ? 1u : rg.mem_align;
        reg_buf[i].reserved     = 0u;
        reg_buf[i].max_transfer = rg.max_transfer;
    }
    heapsort_regions(reg_buf, region_count);
    if (region_count != 0u) {
        uint32_t i = 0u;
        for (uint32_t node = 0u; node < LYNX_MAX_NODES; ++node) {
            reg_begin[node] = i;
            while (i < region_count && reg_buf[i].node == node) {
                if (i > reg_begin[node] && reg_buf[i].node_off < reg_buf[i - 1u].node_end)
                    return LYNX_OVERLAP;
                reg_by_orig[reg_buf[i].orig_idx] = i;
                ++i;
            }
        }
        reg_begin[LYNX_MAX_NODES] = i;
    }

    /* ---------------------------------------------------------------------- */
    /* Stage 1: Level-1 Exact Logical Canonicalization                        */
    /* ---------------------------------------------------------------------- */
    std::memcpy(exact_buf, req->ranges, req->range_count * sizeof(lynx_range_t));
    heapsort_ranges(exact_buf, req->range_count);
    const std::size_t exact_count = merge_sorted_ranges(exact_buf, req->range_count);

    CoalesceStats stats{};
    auto& node_has_stored = nsc->node_has_stored;
    std::memset(node_has_stored, 0, sizeof(node_has_stored));

    for (std::size_t i = 0u; i < exact_count; ++i) {
        if (add_overflow_u64(stats.logical_bytes, exact_buf[i].len, &stats.logical_bytes)) {
            return LYNX_OVERFLOW;
        }
        if (exact_buf[i].role == LYNX_STORED) {
            node_has_stored[exact_buf[i].node] = true;
        }
        if (!mask_test(&stats.helpers, exact_buf[i].node)) {
            mask_set(&stats.helpers, exact_buf[i].node);
            ++stats.helper_count;
        }
    }

    std::size_t res_merged_count = 0u;
    if (resident_count > 0u) {
        std::memcpy(res_buf, resident, resident_count * sizeof(lynx_range_t));
        heapsort_ranges(res_buf, resident_count);
        res_merged_count = merge_sorted_ranges(res_buf, resident_count);
    }

    auto& node_whole_read   = nsc->node_whole_read;
    auto& node_fully_cached = nsc->node_fully_cached;
    std::memset(node_whole_read, 0, sizeof(node_whole_read));
    std::memset(node_fully_cached, 0, sizeof(node_fully_cached));
    if ((req->request_flags & LYNX_WHOLE_HELPERS) != 0u) {
        for (uint32_t nd = 0u; nd < LYNX_MAX_NODES; ++nd) {
            if (!node_has_stored[nd]) continue;
            if (node_fully_resident(res_buf, res_merged_count, nd, req->shard_bytes)) {
                node_fully_cached[nd] = true;
            } else {
                node_whole_read[nd] = true;
            }
        }
    }

    /* ---------------------------------------------------------------------- */
    /* Stage 2 & 3: Resident Subtraction + O_DIRECT Region Mapping            */
    /* ---------------------------------------------------------------------- */
    std::size_t read_frag_count = 0u;
    std::size_t res_frag_count  = 0u;
    std::size_t sup_frag_count  = 0u;

    auto& helper_res_bytes = nsc->helper_res_bytes;
    std::memset(helper_res_bytes, 0, sizeof(helper_res_bytes));

    const EmitReadCtx emit_ctx = {
        reg_buf,
        region_count,
        index,
        req->shard_bytes,
        base_align,
        max_transfer_global,
        read_frags,
        frag_cap,
        &read_frag_count
    };

    for (std::size_t e = 0u; e < exact_count; ++e) {
        const lynx_range_t& ex = exact_buf[e];
        if (ex.role != LYNX_STORED) {
            sup_frags[sup_frag_count++] = {
                static_cast<uint32_t>(e), ex.node, ex.off, ex.len
            };
            continue;
        }
        const uint64_t ex_lo = ex.off;
        const uint64_t ex_hi = ex.off + ex.len;

        if (node_whole_read[ex.node]) {
            const LynxResult rc = emit_need_read_interval(
                &emit_ctx, static_cast<uint32_t>(e), ex.node, 0u, ex_lo, ex_hi);
            if (rc != LYNX_SUCCESS) return rc;
            continue;
        }

        uint64_t cursor = ex_lo;
        for (std::size_t ri = 0u; ri < res_merged_count && cursor < ex_hi; ++ri) {
            const lynx_range_t& rr = res_buf[ri];
            if (rr.node < ex.node || (rr.node == ex.node && rr.role < ex.role)) continue;
            if (rr.node > ex.node || (rr.node == ex.node && rr.role > ex.role)) break;
            const uint64_t r_lo = rr.off;
            const uint64_t r_hi = rr.off + rr.len;
            if (r_hi <= cursor) continue;
            if (r_lo >= ex_hi) break;

            if (r_lo > cursor) {
                const LynxResult rc = emit_need_read_interval(
                    &emit_ctx, static_cast<uint32_t>(e), ex.node, cursor - ex_lo, cursor, r_lo);
                if (rc != LYNX_SUCCESS) return rc;
            }
            const uint64_t hit_lo  = max_u64(cursor, r_lo);
            const uint64_t hit_hi  = min_u64(ex_hi, r_hi);
            const uint64_t hit_len = hit_hi - hit_lo;
            if (res_frag_count >= frag_cap) {
                return LYNX_WORKSPACE_TOO_SMALL;
            }
            res_frags[res_frag_count++] = {
                static_cast<uint32_t>(e), ex.node, hit_lo - ex_lo, hit_lo, hit_len
            };
            if (add_overflow_u64(stats.cached_bytes, hit_len, &stats.cached_bytes) ||
                add_overflow_u64(helper_res_bytes[ex.node], hit_len, &helper_res_bytes[ex.node])) {
                return LYNX_OVERFLOW;
            }
            cursor = hit_hi;
        }

        if (cursor < ex_hi) {
            const LynxResult rc = emit_need_read_interval(
                &emit_ctx, static_cast<uint32_t>(e), ex.node, cursor - ex_lo, cursor, ex_hi);
            if (rc != LYNX_SUCCESS) return rc;
        }
    }

    std::size_t span_count = 0u;
    for (std::size_t i = 0u; i < read_frag_count; ++i) {
        const ReadFragment& f = read_frags[i];
        if (node_whole_read[f.node]) {
            continue;
        }
        const uint64_t al_lo = round_down_pow2_u64(f.dev_lo, f.align);
        uint64_t al_hi = 0u;
        if (!round_up_pow2_u64(f.dev_hi, f.align, &al_hi)) {
            return LYNX_OVERFLOW;
        }
        if (al_lo < f.bound_lo || al_hi > f.bound_hi) {
            return LYNX_IO_BUDGET_EXCEEDED;
        }
        if (span_count >= work_span_cap) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
        PhysSpan& sp = spans_a[span_count++];
        sp.node         = f.node;
        sp.region_idx   = f.region_idx;
        sp.mem_align    = f.mem_align;
        sp.active       = 1u;
        sp.lo           = al_lo;
        sp.hi           = al_hi;
        sp.align        = f.align;
        sp.bound_lo     = f.bound_lo;
        sp.bound_hi     = f.bound_hi;
        sp.max_transfer = f.max_transfer;
    }

    if ((req->request_flags & LYNX_WHOLE_HELPERS) != 0u) {
        for (uint32_t nd = 0u; nd < LYNX_MAX_NODES; ++nd) {
            if (!node_whole_read[nd]) continue;
            if (region_count == 0u) {
                uint64_t al_hi = 0u;
                if (!round_up_pow2_u64(req->shard_bytes, base_align, &al_hi)) {
                    return LYNX_OVERFLOW;
                }
                if (span_count >= work_span_cap) return LYNX_WORKSPACE_TOO_SMALL;
                PhysSpan& sp = spans_a[span_count++];
                sp.node         = nd;
                sp.region_idx   = UINT32_MAX;
                sp.mem_align    = static_cast<uint32_t>(base_align);
                sp.active       = 1u;
                sp.lo           = 0u;
                sp.hi           = al_hi;
                sp.align        = base_align;
                sp.bound_lo     = 0u;
                sp.bound_hi     = al_hi;
                sp.max_transfer = max_transfer_global;
            } else {
                uint64_t cursor = 0u;
                for (std::size_t ri = reg_begin[nd]; ri < reg_begin[nd + 1u] && cursor < req->shard_bytes; ++ri) {
                    const RegionEntry& rg = reg_buf[ri];
                    if (rg.node_end <= cursor) continue;
                    if (rg.node_off > cursor) return LYNX_BAD_SLICE;
                    const uint64_t piece_hi  = min_u64(req->shard_bytes, rg.node_end);
                    const uint64_t dev_lo    = rg.base + (cursor - rg.node_off);
                    const uint64_t dev_hi    = dev_lo + (piece_hi - cursor);
                    const uint64_t eff_align = max_u64(base_align, rg.offset_align);
                    const uint64_t al_lo     = round_down_pow2_u64(dev_lo, eff_align);
                    uint64_t al_hi = 0u;
                    if (!round_up_pow2_u64(dev_hi, eff_align, &al_hi)) return LYNX_OVERFLOW;
                    if (al_lo < rg.lo || al_hi > rg.hi) return LYNX_IO_BUDGET_EXCEEDED;
                    uint64_t eff_max_x = max_transfer_global;
                    if (rg.max_transfer > 0u) {
                        eff_max_x = (eff_max_x == 0u) ? rg.max_transfer : min_u64(eff_max_x, rg.max_transfer);
                    }
                    if (span_count >= work_span_cap) return LYNX_WORKSPACE_TOO_SMALL;
                    PhysSpan& sp = spans_a[span_count++];
                    sp.node         = nd;
                    sp.region_idx   = rg.orig_idx;
                    sp.mem_align    = rg.mem_align;
                    sp.active       = 1u;
                    sp.lo           = al_lo;
                    sp.hi           = al_hi;
                    sp.align        = eff_align;
                    sp.bound_lo     = rg.lo;
                    sp.bound_hi     = rg.hi;
                    sp.max_transfer = eff_max_x;
                    cursor = piece_hi;
                }
                if (cursor < req->shard_bytes) return LYNX_BAD_SLICE;
            }
        }
    }

    heapsort_spans(spans_a, span_count);
    span_count = union_sorted_spans(spans_a, span_count);

    for (std::size_t i = 0u; i < span_count; ++i) {
        if (spans_a[i].max_transfer > 0u && spans_a[i].max_transfer < spans_a[i].align) {
            return LYNX_IO_BUDGET_EXCEEDED;
        }
    }

    /* Snapshot original physical spans for Stage 5 forbidden-gap revalidation. */
    const std::size_t orig_span_count = span_count;
    if (orig_span_count > 0u) {
        std::memcpy(orig_spans, spans_a, orig_span_count * sizeof(PhysSpan));
    }

    /* ---------------------------------------------------------------------- */
    /* Stage 4: Mandatory Limits FIRST -> Optional Policy (w/ Rollback)       */
    /* ---------------------------------------------------------------------- */
    auto* s4_nsc  = ::new (static_cast<void*>(final_map_raw)) Stage4NodeScratch;
    auto* opt_nsc = ::new (static_cast<void*>(opt_spans_raw)) OptNodeScratch;
    auto* opt_u64 = ::new (static_cast<void*>(opt_raw)) uint64_t[opt_cells];
    auto& helper_bytes   = s4_nsc->helper_bytes;
    auto& helper_extents = s4_nsc->helper_extents;
    uint64_t logical_read_bytes = 0u;
    for (std::size_t i = 0u; i < read_frag_count; ++i) {
        if (add_overflow_u64(logical_read_bytes, read_frags[i].len, &logical_read_bytes)) {
            return LYNX_OVERFLOW;
        }
    }

    BridgeState bstate = {
        spans_a,
        span_count,
        max_gap,
        overread_budget,
        max_read,
        max_helper_read,
        0u,
        logical_read_bytes,
        helper_bytes,
        helper_extents,
        0u,
        req,
        costs,
        cost_count,
        dp_ext,
        dp_gap,
        dp_prev,
        grp_starts,
        grp_lens,
        grp_nodes,
        grp_save,
        work_span_cap,
        opt_u64,
        opt_u32_a,
        opt_u32_b,
        opt_cells,
        opt_nsc
    };
    if (!recompute_bridge_accounting(&bstate)) {
        return LYNX_OVERFLOW;
    }

    const bool use_eq_cap = ((req->request_flags & LYNX_EQUAL_PACKED) != 0u);
    const uint64_t eq_target_cap = use_eq_cap
        ? compute_eq_target_cap(
              node_has_stored, node_fully_cached, helper_res_bytes,
              max_read, overread_budget, logical_read_bytes, max_helper_read,
              req->shard_bytes, base_align, max_transfer_global,
              reg_buf, index)
        : UINT64_MAX;

    auto& packed_before = s4_nsc->packed_before;
    std::memset(packed_before, 0, sizeof(packed_before));
    if (use_eq_cap) {
        for (uint32_t nd = 0u; nd < LYNX_MAX_NODES; ++nd) {
            if (!node_has_stored[nd]) continue;
            if (add_overflow_u64(helper_bytes[nd], helper_res_bytes[nd], &packed_before[nd])) {
                return LYNX_OVERFLOW;
            }
        }
    }

    /*
     * 4.1 Unified mandatory per-helper & global post-split extent reduction:
     *   - Built from original unmerged spans in ONE joint global DP/knapsack pass
     *     (fixes [A2-R3-P1-2], [A2-R3-P1-4], and P2-1!).
     *   - Under LYNX_EQUAL_PACKED, enforces eq_target_cap and minimizes resulting T.
     */
    if (policy != LYNX_IO_EXACT && (max_extents_per_h > 0u || max_extents_global > 0u)) {
        auto& min_save_by_node = s4_nsc->req_min_save;
        std::memset(min_save_by_node, 0, sizeof(min_save_by_node));
        bool any_mandatory_need = false;
        if (max_extents_per_h > 0u) {
            for (uint32_t nd = 0u; nd < LYNX_MAX_NODES; ++nd) {
                if (helper_extents[nd] > static_cast<uint64_t>(max_extents_per_h)) {
                    min_save_by_node[nd] = helper_extents[nd] - static_cast<uint64_t>(max_extents_per_h);
                    any_mandatory_need = true;
                }
            }
        }
        uint64_t global_need = 0u;
        if (max_extents_global > 0u && bstate.total_extents > static_cast<uint64_t>(max_extents_global)) {
            global_need = bstate.total_extents - static_cast<uint64_t>(max_extents_global);
            any_mandatory_need = true;
        }

        if (any_mandatory_need) {
            const OptStatus m_rc = optimize_joint_exact(
                &bstate, min_save_by_node, global_need, true,
                use_eq_cap, eq_target_cap, node_has_stored, packed_before);
            if (m_rc == OPT_INFEASIBLE) {
                return LYNX_IO_BUDGET_EXCEEDED;
            }
            if (m_rc == OPT_FALLBACK) {
                /*
                 * Very large fallback (> opt_cells): try greedy first; if greedy fails,
                 * restore original unmerged spans before invoking linear-space DP
                 * (never run DP on greedy-mutated spans!).
                 */
                bool greedy_ok = true;
                if (max_extents_per_h > 0u) {
                    for (uint32_t nd = 0u; nd < LYNX_MAX_NODES && greedy_ok; ++nd) {
                        while (helper_extents[nd] > static_cast<uint64_t>(max_extents_per_h)) {
                            BridgeCandidate cand{};
                            if (find_best_bridge_run(&bstate, true, nd, false, &cand)) {
                                apply_bridge_run(&bstate, cand);
                            } else {
                                greedy_ok = false;
                                break;
                            }
                        }
                    }
                }
                while (greedy_ok && max_extents_global > 0u &&
                       bstate.total_extents > static_cast<uint64_t>(max_extents_global)) {
                    BridgeCandidate cand{};
                    if (find_best_bridge_run(&bstate, false, 0u, false, &cand)) {
                        apply_bridge_run(&bstate, cand);
                    } else {
                        greedy_ok = false;
                        break;
                    }
                }

                if (!greedy_ok) {
                    bstate.span_count = orig_span_count;
                    if (orig_span_count > 0u) {
                        std::memcpy(bstate.spans, orig_spans, orig_span_count * sizeof(PhysSpan));
                    }
                    if (!recompute_bridge_accounting(&bstate)) {
                        return LYNX_OVERFLOW;
                    }
                    if (max_extents_per_h > 0u) {
                        for (uint32_t nd = 0u; nd < LYNX_MAX_NODES; ++nd) {
                            while (helper_extents[nd] > static_cast<uint64_t>(max_extents_per_h)) {
                                bool dp_prog = false;
                                for (std::size_t gi = 0u; gi < bstate.span_count; ) {
                                    std::size_t gj = gi + 1u;
                                    while (gj < bstate.span_count &&
                                           bstate.spans[gj].node == bstate.spans[gi].node &&
                                           bstate.spans[gj].region_idx == bstate.spans[gi].region_idx) {
                                        ++gj;
                                    }
                                    if (bstate.spans[gi].node == nd && (gj - gi) >= 2u) {
                                        const uint64_t hcap = remaining_helper_gap_budget(&bstate, nd);
                                        if (apply_large_group_linear_dp(&bstate, gi, gj - gi, hcap)) {
                                            dp_prog = true;
                                            break;
                                        }
                                    }
                                    gi = gj;
                                }
                                if (!dp_prog) {
                                    return LYNX_IO_BUDGET_EXCEEDED;
                                }
                            }
                        }
                    }
                    while (max_extents_global > 0u &&
                           bstate.total_extents > static_cast<uint64_t>(max_extents_global)) {
                        bool dp_prog = false;
                        for (std::size_t gi = 0u; gi < bstate.span_count; ) {
                            std::size_t gj = gi + 1u;
                            while (gj < bstate.span_count &&
                                   bstate.spans[gj].node == bstate.spans[gi].node &&
                                   bstate.spans[gj].region_idx == bstate.spans[gi].region_idx) {
                                ++gj;
                            }
                            if ((gj - gi) >= 2u) {
                                const uint64_t hcap = remaining_helper_gap_budget(&bstate, bstate.spans[gi].node);
                                if (apply_large_group_linear_dp(&bstate, gi, gj - gi, hcap)) {
                                    dp_prog = true;
                                    break;
                                }
                            }
                            gi = gj;
                        }
                        if (!dp_prog) {
                            return LYNX_IO_BUDGET_EXCEEDED;
                        }
                    }
                }
            }
        }
    }

    /* Save mandatory-feasible baseline for optional Stage 4.2 rollback & objective guard! */
    const std::size_t saved_span_count = bstate.span_count;
    if (saved_span_count > 0u) {
        std::memcpy(saved_spans, bstate.spans, saved_span_count * sizeof(PhysSpan));
    }

    /* 4.2 Optional proactive policy optimization (AFTER mandatory limits!). */
    bool optional_modified = false;
    if (policy == LYNX_IO_MIN_REQUESTS && bstate.span_count > 1u) {
        if (use_eq_cap) {
            for (uint32_t nd = 0u; nd < LYNX_MAX_NODES; ++nd) {
                if (!node_has_stored[nd]) continue;
                if (add_overflow_u64(helper_bytes[nd], helper_res_bytes[nd], &packed_before[nd])) {
                    return LYNX_OVERFLOW;
                }
            }
        }
        const std::size_t before_cnt = bstate.span_count;
        const uint64_t    before_ext = bstate.total_extents;
        auto& zero_mins = s4_nsc->req_min_save;
        std::memset(zero_mins, 0, sizeof(zero_mins));
        const OptStatus o_rc = optimize_joint_exact(
            &bstate, zero_mins, UINT64_C(0), false,
            use_eq_cap, eq_target_cap, node_has_stored, packed_before);
        if (o_rc == OPT_FALLBACK) {
            BridgeCandidate cand{};
            while (bstate.span_count > 1u &&
                   find_best_bridge_run(&bstate, false, 0u, false, &cand)) {
                apply_bridge_run(&bstate, cand);
            }
        }
        optional_modified = (bstate.span_count != before_cnt || bstate.total_extents != before_ext);
    } else if (policy == LYNX_IO_MIN_ESTIMATED_TIME && bstate.span_count > 1u) {
        BridgeCandidate cand{};
        while (bstate.span_count > 1u &&
               find_best_bridge_run(&bstate, false, 0u, true, &cand)) {
            apply_bridge_run(&bstate, cand);
            optional_modified = true;
        }
    }
    span_count = bstate.span_count;

    /* Snapshot unequalized Stage-4.2 spans for Tier 4 retry and post-equalization comparison
     * (OptNodeScratch in opt_spans_raw is dead once Stage 4 completes). */
    auto* opt_spans = ::new (static_cast<void*>(opt_spans_raw)) PhysSpan[work_span_cap];
    const std::size_t opt_span_count = span_count;
    if (opt_span_count > 0u) {
        std::memcpy(opt_spans, spans_a, opt_span_count * sizeof(PhysSpan));
    }

    /* Stage 4C-Pre (Equalization) + Stage 4C (Split) + Stage 5 (Hard Budgets), w/ full rollback!
     * Stage-4 opt_u64 is now dead; establish independent typed lifetimes in strictly disjoint
     * 64B-aligned byte sub-slices of opt_raw so eq_s_below remains live across equalization/retries. */
    auto* eq_s_below = ::new (static_cast<void*>(opt_raw)) uint64_t[kEqSBelowCells];
    auto* eq_nsc     = ::new (static_cast<void*>(opt_raw + kEqNodeScratchOffBytes)) EqNodeScratch;
    auto* est_nsc    = ::new (static_cast<void*>(opt_raw + kEstTimeScratchOffBytes)) EstTimeScratch;

    std::size_t res_pad_count = 0u;
    std::size_t split_count   = 0u;
    FinalizeCtx fctx = {
        req,
        policy,
        base_align,
        max_transfer_global,
        max_gap,
        overread_budget,
        max_read,
        max_helper_read,
        max_extents_per_h,
        max_extents_global,
        logical_read_bytes,
        reg_buf,
        region_count,
        index,
        reg_used,
        t4_contigs,
        layout.reg_cap,
        t4_holes,
        layout.t4_hole_cap,
        t4_heap,
        layout.t4_heap_cap,
        res_buf,
        res_merged_count,
        res_frags,
        res_frag_count,
        node_has_stored,
        node_fully_cached,
        helper_res_bytes,
        orig_spans,
        orig_span_count,
        spans_a,
        &span_count,
        work_span_cap,
        spans_b,
        split_cap,
        forbid_gap_after,
        eq_levels,
        eq_tmp,
        eq_iv_cap,
        eq_s_below,
        res_pads,
        res_pad_cap,
        &res_pad_count,
        &split_count,
        &stats,
        false,
        false,
        eq_nsc
    };

    LynxResult fin_rc = finalize_plan_with_tier4_retry(&fctx, opt_spans, opt_span_count);
    if (optional_modified &&
        (fin_rc == LYNX_IO_BUDGET_EXCEEDED ||
         fin_rc == LYNX_WORKSPACE_TOO_SMALL ||
         fin_rc == LYNX_OVERFLOW)) {
        /* [A2-R3-P1-6] Roll back optional merges on ANY equalization/split/budget failure! */
        fin_rc = finalize_plan_with_tier4_retry(&fctx, saved_spans, saved_span_count);
    } else if (fin_rc == LYNX_SUCCESS && optional_modified && use_eq_cap) {
        /*
         * [A2-R3-P1-6] Post-equalization objective guard:
         * Ensure optional Stage 4.2 merging never worsens finalized read_count
         * (MIN_REQUESTS) or estimated time (MIN_ESTIMATED_TIME) under LYNX_EQUAL_PACKED!
         */
        const CoalesceStats opt_stats = stats;
        PlanTime opt_time = {0u, 0u, 0u, 1u, 0u, 0u};
        if (policy == LYNX_IO_MIN_ESTIMATED_TIME) {
            opt_time = compute_plan_est_time(req, costs, cost_count, spans_b, split_count, est_nsc);
        }

        const LynxResult base_rc = finalize_plan_with_tier4_retry(&fctx, saved_spans, saved_span_count);

        bool keep_baseline = false;
        if (base_rc == LYNX_SUCCESS) {
            if (policy == LYNX_IO_MIN_REQUESTS) {
                keep_baseline = (stats.read_count < opt_stats.read_count) ||
                    (stats.read_count == opt_stats.read_count &&
                     stats.physical_bytes < opt_stats.physical_bytes);
            } else if (policy == LYNX_IO_MIN_ESTIMATED_TIME) {
                const PlanTime base_time = compute_plan_est_time(req, costs, cost_count, spans_b, split_count, est_nsc);
                keep_baseline = plan_time_less(base_time, opt_time) ||
                    (!plan_time_less(opt_time, base_time) &&
                     stats.physical_bytes < opt_stats.physical_bytes);
            }
        }
        if (!keep_baseline) {
            fin_rc = finalize_plan_with_tier4_retry(&fctx, opt_spans, opt_span_count);
        }
    }
    if (fin_rc != LYNX_SUCCESS) {
        return fin_rc;
    }

    /* ---------------------------------------------------------------------- */
    /* Stage 6: Build Final Sources & Level-3 Many-to-Many Piece Map          */
    /* ---------------------------------------------------------------------- */
    auto* final_srcs = ::new (static_cast<void*>(final_srcs_raw)) lynx_source_t[max_src_cap];
    auto* final_map  = ::new (static_cast<void*>(final_map_raw)) lynx_piece_t[max_map_cap];
    std::size_t src_count = 0u;
    std::size_t map_count = 0u;

    /* 6A. Emit LYNX_READ sources first [0..split_count). */
    for (std::size_t i = 0u; i < split_count; ++i) {
        if (src_count >= max_src_cap) return LYNX_WORKSPACE_TOO_SMALL;
        if (src_count >= UINT32_MAX)  return LYNX_OVERFLOW;
        final_srcs[src_count++] = {
            LYNX_READ,
            spans_b[i].node,
            spans_b[i].region_idx,
            spans_b[i].mem_align,
            spans_b[i].lo,
            spans_b[i].hi - spans_b[i].lo
        };
    }

    for (std::size_t fi = 0u; fi < read_frag_count; ++fi) {
        const ReadFragment& f = read_frags[fi];
        uint64_t cur = f.dev_lo;
        // Fragments follow logical order, but sources sort by original region
        // ID and device offset. Find the first possible covering split.
        std::size_t first = 0u, end = split_count;
        while (first < end) {
            const std::size_t mid = first + (end - first) / 2u;
            const PhysSpan& sp = spans_b[mid];
            if (sp.node < f.node || (sp.node == f.node &&
                (sp.region_idx < f.region_idx || (sp.region_idx == f.region_idx && sp.hi <= cur))))
                first = mid + 1u;
            else end = mid;
        }
        for (std::size_t si = first; si < split_count && cur < f.dev_hi; ++si) {
            const PhysSpan& sp = spans_b[si];
            if (sp.node < f.node || (sp.node == f.node && sp.region_idx < f.region_idx)) continue;
            if (sp.node > f.node || (sp.node == f.node && sp.region_idx > f.region_idx)) break;
            if (sp.hi <= cur) continue;
            if (sp.lo > cur) return LYNX_INTERNAL_ERROR;
            const uint64_t hi  = min_u64(f.dev_hi, sp.hi);
            const uint64_t len = hi - cur;
            if (map_count >= max_map_cap) return LYNX_WORKSPACE_TOO_SMALL;
            final_map[map_count++] = {
                f.exact_slot,
                static_cast<uint32_t>(si),
                f.slot_off + (cur - f.dev_lo),
                cur - sp.lo,
                len
            };
            cur = hi;
        }
        if (cur < f.dev_hi) {
            return LYNX_INTERNAL_ERROR;
        }
    }

    /* 6B. Emit LYNX_RESIDENT sources & pieces (plus resident-only padding sources for 100%-cached whole helpers). */
    for (std::size_t i = 0u; i < res_frag_count; ++i) {
        if (src_count >= max_src_cap || map_count >= max_map_cap) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
        if (src_count >= UINT32_MAX) {
            return LYNX_OVERFLOW;
        }
        const uint32_t buf_idx = static_cast<uint32_t>(src_count);
        final_srcs[src_count++] = {
            LYNX_RESIDENT,
            res_frags[i].node,
            UINT32_MAX,
            1u,
            res_frags[i].off,
            res_frags[i].len
        };
        final_map[map_count++] = {
            res_frags[i].exact_slot,
            buf_idx,
            res_frags[i].slot_off,
            0u,
            res_frags[i].len
        };
    }
    for (std::size_t i = 0u; i < res_pad_count; ++i) {
        if (src_count >= max_src_cap) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
        if (src_count >= UINT32_MAX) {
            return LYNX_OVERFLOW;
        }
        final_srcs[src_count++] = {
            LYNX_RESIDENT,
            res_pads[i].node,
            UINT32_MAX,
            1u,
            res_pads[i].off,
            res_pads[i].len
        };
    }

    /* 6C. Emit LYNX_SUPPLIED sources & pieces (non-LYNX_STORED roles). */
    for (std::size_t i = 0u; i < sup_frag_count; ++i) {
        if (src_count >= max_src_cap || map_count >= max_map_cap) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
        if (src_count >= UINT32_MAX) {
            return LYNX_OVERFLOW;
        }
        const uint32_t buf_idx = static_cast<uint32_t>(src_count);
        final_srcs[src_count++] = {
            LYNX_SUPPLIED,
            sup_frags[i].node,
            UINT32_MAX,
            1u,
            sup_frags[i].off,
            sup_frags[i].len
        };
        final_map[map_count++] = {
            sup_frags[i].exact_slot,
            buf_idx,
            0u,
            0u,
            sup_frags[i].len
        };
    }

    heapsort_pieces(final_map, map_count);

    /* ---------------------------------------------------------------------- */
    /* Atomic Output Publication (Zero Mutation on Capacity Error!)           */
    /* ---------------------------------------------------------------------- */
    if (out->exact_cap < exact_count ||
        out->sources_cap < src_count ||
        out->map_cap < map_count) {
        out->exact_count  = exact_count;
        out->source_count = src_count;
        out->map_count    = map_count;
        return LYNX_STORAGE_TOO_SMALL;
    }

    if (exact_count > 0u) {
        std::memcpy(out->exact, exact_buf, exact_count * sizeof(lynx_range_t));
    }
    if (src_count > 0u) {
        std::memcpy(out->sources, final_srcs, src_count * sizeof(lynx_source_t));
    }
    if (map_count > 0u) {
        std::memcpy(out->map, final_map, map_count * sizeof(lynx_piece_t));
    }
    out->exact_count  = exact_count;
    out->source_count = src_count;
    out->map_count    = map_count;
    out->stats        = stats;
    return LYNX_SUCCESS;
}

} // namespace io
} // namespace lynx_internal
