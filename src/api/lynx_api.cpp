/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * lynx_api.cpp — Public C11/C++20 Lynx API Integration (Track A-Wire).
 *
 * Wires the frozen 47-symbol public ABI end-to-end into all three real profile
 * engines (Clay 100/101, Cyclic 201/202/211..213 + Flat T16 230, Active LRC
 * 300/301/305/308/309), A1 7-ISA KernelTable, A2 4 KiB I/O Coalescer, and
 * A3 SHA-256 / Verify-Then-Commit Integrity Engine.
 *
 * Strictly BASELINE ISA (#define LYNX_ENFORCE_BASELINE_TU 1): literal 0 SIMD,
 * 0 .text COMDAT groups, 0 WEAK/UNIQUE FUNC symbols, 0 .init_array, 0 hidden
 * heap allocations, strict overflow-safe overlap validation & zero-mutation
 * transaction discipline on every error path.
 */

#define LYNX_ENFORCE_BASELINE_TU 1

#include "core/lynx_internal.hpp"
#include "integrity/lynx_sha256.hpp"
#include "io/lynx_io_coalescer.hpp"
#include "profiles/clay/clay_engine.hpp"
#include "profiles/clay_r6/clay_r6_engine.hpp"
#include "profiles/cyclic/cyclic_engine.hpp"
#include "profiles/lrc/lrc_arena.hpp"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>

/* ========================================================================== */
/* Concrete Opaque Handle Definitions (Pure Trivial Standard-Layout POD)      */
/* ========================================================================== */

struct LynxPlan {
    uint32_t                          magic;
    uint32_t                          family;
    uint32_t                          profile;
    uint32_t                          layout;
    uint32_t                          layout_parameter;
    uint32_t                          k;
    uint32_t                          r;
    uint32_t                          l;
    uint32_t                          n;
    uint32_t                          alpha;
    uint32_t                          symbol_bytes;
    uint32_t                          distance;
    uint64_t                          shard_bytes;
    uint64_t                          subpacket_bytes;
    LynxCpuIsa                        isa;
    uint32_t                          reserved0;
    const lynx_internal::KernelTable* kt;
    lynx_info_t                       info;
};

struct alignas(64) ClayLynxPlan {
    LynxPlan                  base;
    lynx_clay::ClayEnginePlan engine;
};

struct alignas(64) CyclicLynxPlan {
    LynxPlan                      base;
    lynx::cyclic::CyclicEnginePlan engine;
};

struct alignas(64) LrcLynxPlan {
    LynxPlan    base;
    uint32_t    variant;
    uint32_t    base_field_bits;
    uint32_t    same_offset;
    uint32_t    is_all_symbol;
    uint32_t    pkt_phys_order[8];
    uint32_t    pkt_to_phys[8];
    uint16_t    group_sizes[LYNX_MAX_NODES];
    uint16_t    group_starts[LYNX_MAX_NODES];
    std::size_t ws_encode;
    std::size_t ws_verify;
    std::size_t ws_repair;
    std::size_t ws_decode;
    std::size_t ws_locate;
    union {
        uint8_t  c8[4][256];
        uint16_t c16[4][256];
    };
    uint16_t    sr_W[4][4];
    uint16_t    sr_a_class[16];
    uint16_t    sr_raw_b[16][16];
};

static_assert(sizeof(ClayLynxPlan) <= 4096u, "ClayLynxPlan must fit within 4096 B plan_bytes");
static_assert(sizeof(CyclicLynxPlan) <= 8192u, "CyclicLynxPlan must fit within 8192 B plan_bytes");
struct alignas(64) ClayR6LynxPlan {
    LynxPlan                      base;
    lynx_clay_r6::ClayR6EnginePlan engine;
};

static_assert(sizeof(LrcLynxPlan) <= 4096u, "LrcLynxPlan must fit within 4096 B plan_bytes");
static_assert(sizeof(ClayR6LynxPlan) <= 8192u, "ClayR6LynxPlan must fit within 8192 B plan_bytes");

struct alignas(64) lynx_io_plan {
    uint32_t       magic;
    uint32_t       family;
    uint32_t       profile;
    uint32_t       n;
    uint64_t       shard_bytes;
    uint64_t       subpacket_bytes;
    uint32_t       request_flags;
    uint32_t       repair_erased_count;
    uint32_t       wanted_count;
    uint32_t       reserved0;
    uint32_t       repair_erased[LYNX_MAX_NODES];
    uint32_t       wanted_nodes[LYNX_MAX_NODES];
    std::size_t    total_storage_bytes;
    const void*    engine_prepared;
    std::size_t    engine_prepared_bytes;
    lynx_io_info_t info;
};

namespace {

constexpr uint32_t kLynxPlanMagic              = 0x4C585031u; /* "LXP1" */
constexpr uint32_t kLynxIoPlanMagic            = 0x4C585331u; /* "LXS1" */
constexpr uint32_t kClayPair16ProvenanceMagic  = 0x5031364Du; /* "P16M" */

bool plan_supports_clay_pair16(const LynxPlan* plan) noexcept {
    return plan != nullptr &&
           plan->family == LYNX_CODE_CLAY &&
           plan->profile == LYNX_CLAY_SHARED16 &&
           plan->k == 16u &&
           plan->r == 4u &&
           plan->layout == LYNX_SHARED_ROTATE;
}

/* Static .rodata zero block for streaming LYNX_ZERO pieces into SHA-256. */
alignas(64) constexpr uint8_t kZeroChunk[4096] = {};

/* ========================================================================== */
/* Checked Arithmetic, Span Validation & 64-Byte Arena Bump Allocator         */
/* ========================================================================== */

bool checked_add_sz(std::size_t a, std::size_t b, std::size_t* out) noexcept {
    if (a > SIZE_MAX - b) {
        return false;
    }
    *out = a + b;
    return true;
}

bool checked_mul_sz(std::size_t a, std::size_t b, std::size_t* out) noexcept {
    if (b != 0u && a > SIZE_MAX / b) {
        return false;
    }
    *out = a * b;
    return true;
}

bool checked_align64_sz(std::size_t x, std::size_t* out) noexcept {
    if (x > SIZE_MAX - 63u) {
        return false;
    }
    *out = (x + 63u) & ~static_cast<std::size_t>(63u);
    return true;
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (a > UINT64_MAX - b) {
        return false;
    }
    *out = a + b;
    return true;
}

bool addr_range_valid(const void* ptr, std::size_t bytes) noexcept {
    if (bytes == 0u) {
        return true;
    }
    if (ptr == nullptr) {
        return false;
    }
    const auto base = reinterpret_cast<std::uintptr_t>(ptr);
    return bytes <= (UINTPTR_MAX - base);
}

LynxResult check_buf_span(const void* ptr, std::size_t bytes) noexcept {
    if (bytes == 0u) {
        return LYNX_SUCCESS;
    }
    if (ptr == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(ptr, bytes)) {
        return LYNX_OVERFLOW;
    }
    return LYNX_SUCCESS;
}

/* Non-template array-span check (prevents -O0 weak COMDAT instantiation). */
LynxResult check_elem_span(
    const void* ptr,
    std::size_t count,
    std::size_t elem_size,
    bool        strict_pairing) noexcept {
    if (count == 0u) {
        return (strict_pairing && ptr != nullptr) ? LYNX_INVALID_ARGUMENT : LYNX_SUCCESS;
    }
    if (ptr == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (elem_size == 0u || count > (SIZE_MAX / elem_size)) {
        return LYNX_OVERFLOW;
    }
    return check_buf_span(ptr, count * elem_size);
}

/* Nonempty caller-owned arenas MUST satisfy 64-byte alignment (LYNX_ALIGNMENT). */
LynxResult check_arena_span(const void* ptr, std::size_t bytes) noexcept {
    const LynxResult rc = check_buf_span(ptr, bytes);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    if (bytes > 0u && (reinterpret_cast<std::uintptr_t>(ptr) % LYNX_ALIGNMENT) != 0u) {
        return LYNX_BAD_ALIGNMENT;
    }
    return LYNX_SUCCESS;
}

bool ranges_overlap(const void* a, std::size_t na, const void* b, std::size_t nb) noexcept {
    if (na == 0u || nb == 0u || a == nullptr || b == nullptr) {
        return false;
    }
    const auto a0 = reinterpret_cast<std::uintptr_t>(a);
    const auto a1 = a0 + na;
    const auto b0 = reinterpret_cast<std::uintptr_t>(b);
    const auto b1 = b0 + nb;
    return (a0 < b1) && (b0 < a1);
}

struct ByteSpan {
    const void* ptr;
    std::size_t len;
};

bool span_overlaps_list(const void* ptr, std::size_t len, const ByteSpan* list, std::size_t count) noexcept {
    if (ptr == nullptr || len == 0u) {
        return false;
    }
    for (std::size_t i = 0u; i < count; ++i) {
        if (ranges_overlap(ptr, len, list[i].ptr, list[i].len)) {
            return true;
        }
    }
    return false;
}

struct BumpArena {
    uint8_t*    base;
    std::size_t cap;
    std::size_t off;
};

BumpArena make_bump_arena(void* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr || bytes == 0u) {
        return BumpArena{nullptr, 0u, 0u};
    }
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
    const std::size_t pad = (64u - static_cast<std::size_t>(addr & 63u)) & 63u;
    if (pad >= bytes) {
        return BumpArena{nullptr, 0u, 0u};
    }
    return BumpArena{static_cast<uint8_t*>(ptr) + pad, bytes - pad, 0u};
}

uint8_t* bump_alloc(BumpArena& a, std::size_t bytes) noexcept {
    if (a.base == nullptr) {
        return nullptr;
    }
    std::size_t aligned_off = 0u;
    if (!checked_align64_sz(a.off, &aligned_off) || aligned_off > a.cap || bytes > a.cap - aligned_off) {
        return nullptr;
    }
    uint8_t* out = a.base + aligned_off;
    a.off = aligned_off + bytes;
    return out;
}

/*
 * Allocate `bytes` from 64B-aligned `BumpArena`, zero-fill, and start C++20
 * P0593R6 implicit-lifetime trivial object/array lifetime via std::memmove
 * (zero `#include <new>`, literal 0 weak COMDATs at -O0 on GCC 13 & Clang 20).
 */
/* Non-zeroing C++20 P0593R6 implicit-lifetime allocation helper from BumpArena. */
void* bump_alloc_pod(BumpArena& a, std::size_t bytes) noexcept {
    uint8_t* out = bump_alloc(a, bytes);
    if (out == nullptr) {
        return nullptr;
    }
    if (bytes > 0u) {
        return std::memmove(out, out, bytes);
    }
    return static_cast<void*>(out);
}

void* bump_alloc_zero(BumpArena& a, std::size_t bytes) noexcept {
    uint8_t* out = bump_alloc(a, bytes);
    if (out == nullptr) {
        return nullptr;
    }
    if (bytes > 0u) {
        std::memset(out, 0, bytes);
        return std::memmove(out, out, bytes);
    }
    return static_cast<void*>(out);
}

void bump_remaining(BumpArena& a, void** out_ptr, std::size_t* out_bytes) noexcept {
    if (a.base == nullptr) {
        *out_ptr   = nullptr;
        *out_bytes = 0u;
        return;
    }
    std::size_t aligned_off = 0u;
    if (!checked_align64_sz(a.off, &aligned_off) || aligned_off >= a.cap) {
        *out_ptr   = nullptr;
        *out_bytes = 0u;
        return;
    }
    *out_ptr   = a.base + aligned_off;
    *out_bytes = a.cap - aligned_off;
}

void put_le32_buf(uint8_t out[4], uint32_t v) noexcept {
    out[0] = static_cast<uint8_t>(v & 0xFFu);
    out[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    out[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    out[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

void put_le64_buf(uint8_t out[8], uint64_t v) noexcept {
    for (uint32_t i = 0u; i < 8u; ++i) {
        out[i] = static_cast<uint8_t>((v >> (8u * i)) & 0xFFu);
    }
}

void sha_u32(lynx_internal::integrity::Sha256Ctx* ctx, uint32_t v) noexcept {
    uint8_t b[4];
    put_le32_buf(b, v);
    lynx_internal::integrity::sha256_update(ctx, b, 4u);
}

void sha_u64(lynx_internal::integrity::Sha256Ctx* ctx, uint64_t v) noexcept {
    uint8_t b[8];
    put_le64_buf(b, v);
    lynx_internal::integrity::sha256_update(ctx, b, 8u);
}

bool mask_test(const lynx_mask_t& m, uint32_t bit) noexcept {
    return ((m.words[bit >> 6u] >> (bit & 63u)) & UINT64_C(1)) != 0u;
}

void mask_set(lynx_mask_t* m, uint32_t bit) noexcept {
    m->words[bit >> 6u] |= (UINT64_C(1) << (bit & 63u));
}

bool mask_has_bits_ge(const lynx_mask_t& m, uint32_t limit) noexcept {
    for (uint32_t bit = limit; bit < LYNX_MAX_NODES; ++bit) {
        if (mask_test(m, bit)) {
            return true;
        }
    }
    return false;
}

uint32_t mask_count_bits(const lynx_mask_t& m, uint32_t n) noexcept {
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        if (mask_test(m, i)) {
            ++cnt;
        }
    }
    return cnt;
}

uint32_t mask_extract_sorted(const lynx_mask_t& m, uint32_t n, uint32_t out_nodes[LYNX_MAX_NODES]) noexcept {
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        if (mask_test(m, i)) {
            out_nodes[cnt++] = i;
        }
    }
    return cnt;
}

/* ========================================================================== */
/* Handle Validity & ABI Pre-Validation Helpers                               */
/* ========================================================================== */

bool plan_is_valid(const LynxPlan* plan) noexcept {
    if (plan == nullptr || plan->magic != kLynxPlanMagic || plan->kt == nullptr) {
        return false;
    }
    if (plan->n == 0u || plan->n > LYNX_MAX_NODES ||
        plan->n != plan->k + plan->r + plan->l ||
        plan->alpha == 0u || plan->shard_bytes == 0u ||
        plan->shard_bytes > static_cast<uint64_t>(SIZE_MAX) ||
        plan->subpacket_bytes == 0u ||
        plan->info.plan_bytes > static_cast<uint64_t>(SIZE_MAX)) {
        return false;
    }
    return plan->family == LYNX_CODE_CLAY ||
           plan->family == LYNX_CODE_WIDE ||
           plan->family == LYNX_CODE_LRC;
}

std::size_t plan_arena_bytes(const LynxPlan* plan) noexcept {
    return static_cast<std::size_t>(plan->info.plan_bytes);
}

bool calc_io_plan_storage_bytes(
    std::size_t  region_count,
    std::size_t  exact_count,
    std::size_t  source_count,
    std::size_t  map_count,
    std::size_t  output_count,
    std::size_t  extra_engine_bytes,
    std::size_t* out_bytes) noexcept;

bool schedule_is_valid(const lynx_io_plan_t* sched) noexcept {
    if (sched == nullptr || sched->magic != kLynxIoPlanMagic) {
        return false;
    }
    if (sched->total_storage_bytes < sizeof(lynx_io_plan_t) ||
        sched->n == 0u || sched->n > LYNX_MAX_NODES ||
        sched->shard_bytes == 0u || sched->shard_bytes > static_cast<uint64_t>(SIZE_MAX) ||
        sched->repair_erased_count == 0u || sched->repair_erased_count > sched->n ||
        sched->wanted_count == 0u || sched->wanted_count > sched->repair_erased_count ||
        sched->info.output_count != static_cast<std::size_t>(sched->wanted_count) ||
        (sched->engine_prepared_bytes > 0u && sched->engine_prepared == nullptr)) {
        return false;
    }
    std::size_t need_bytes = 0u;
    if (!calc_io_plan_storage_bytes(
            sched->info.region_count, sched->info.exact_count,
            sched->info.source_count, sched->info.map_count,
            sched->info.output_count, sched->engine_prepared_bytes, &need_bytes) ||
        need_bytes > sched->total_storage_bytes) {
        return false;
    }
    return true;
}

LynxResult check_plan_schedule_match(const LynxPlan* plan, const lynx_io_plan_t* sched) noexcept {
    if (!plan_is_valid(plan) || !schedule_is_valid(sched)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (!lynx_internal::integrity::digest_equal_ct(
            plan->info.wire_hash.bytes, sched->info.wire_hash.bytes)) {
        return LYNX_WIRE_MISMATCH;
    }
    return LYNX_SUCCESS;
}

const ClayLynxPlan* as_clay_plan(const LynxPlan* p) noexcept {
    return reinterpret_cast<const ClayLynxPlan*>(p);
}

const ClayR6LynxPlan* as_clay_r6_plan(const LynxPlan* p) noexcept {
    return reinterpret_cast<const ClayR6LynxPlan*>(p);
}

const CyclicLynxPlan* as_cyclic_plan(const LynxPlan* p) noexcept {
    return reinterpret_cast<const CyclicLynxPlan*>(p);
}

const LrcLynxPlan* as_lrc_plan(const LynxPlan* p) noexcept {
    return reinterpret_cast<const LrcLynxPlan*>(p);
}

/* Witness verification is enforced only on DFT profiles with Row-15 witness support. */
bool plan_supports_witness(const LynxPlan* plan) noexcept {
    if (plan == nullptr || plan->family != LYNX_CODE_WIDE) {
        return false;
    }
    (void)plan;
    return false;
}

LynxResult record_repair_diag(
    const lynx_exec_t* exec,
    uint32_t           witness_kind,
    LynxResult         status) noexcept {
    if (exec != nullptr && exec->diag != nullptr) {
        lynx_diag_t d{};
        d.struct_size  = static_cast<uint32_t>(sizeof(lynx_diag_t));
        d.witness_kind = witness_kind;
        d.status       = status;
        d.first_frame  = LYNX_NONE;
        *exec->diag = d;
    }
    return status;
}

LynxResult validate_ec_mode(const lynx_ec_t* ec) noexcept {
    if (ec == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(ec, sizeof(lynx_ec_t))) {
        return LYNX_OVERFLOW;
    }
    if (ec->struct_size != sizeof(lynx_ec_t)) {
        return LYNX_ABI_MISMATCH;
    }
    if (ec->mode != LYNX_EC_BOUNDED_DISTANCE &&
        ec->mode != LYNX_EC_AUTH_MK &&
        ec->mode != LYNX_EC_AUTH_PMDS) {
        return LYNX_INVALID_ARGUMENT;
    }
    return LYNX_SUCCESS;
}

LynxResult validate_integrity(const lynx_integrity_t* auth) noexcept {
    if (auth == nullptr) {
        return LYNX_SUCCESS;
    }
    if (!addr_range_valid(auth, sizeof(lynx_integrity_t))) {
        return LYNX_OVERFLOW;
    }
    if (auth->struct_size != sizeof(lynx_integrity_t)) {
        return LYNX_ABI_MISMATCH;
    }
    if (auth->scheme == LYNX_STRIPE_SHA256) {
        if (auth->leaves != nullptr || auth->leaf_count != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
        return LYNX_SUCCESS;
    }
    if (auth->scheme == LYNX_LEAF_SHA256) {
        return check_elem_span(auth->leaves, auth->leaf_count, sizeof(lynx_leaf_t), true);
    }
    return LYNX_INVALID_ARGUMENT;
}

LynxResult validate_exec(const lynx_exec_t* exec) noexcept {
    if (exec == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(exec, sizeof(lynx_exec_t))) {
        return LYNX_OVERFLOW;
    }
    if (exec->struct_size != sizeof(lynx_exec_t)) {
        return LYNX_ABI_MISMATCH;
    }
    if (exec->workers == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (exec->parallel_for == nullptr && exec->workers != 1u) {
        return LYNX_INVALID_ARGUMENT;
    }
    const LynxResult ws_rc = check_arena_span(exec->workspace.data, exec->workspace.bytes);
    if (ws_rc != LYNX_SUCCESS) {
        return ws_rc;
    }
    const LynxResult auth_rc = validate_integrity(exec->auth);
    if (auth_rc != LYNX_SUCCESS) {
        return auth_rc;
    }
    if (exec->diag != nullptr) {
        if (!addr_range_valid(exec->diag, sizeof(lynx_diag_t))) {
            return LYNX_OVERFLOW;
        }
        if (exec->diag->struct_size != sizeof(lynx_diag_t)) {
            return LYNX_ABI_MISMATCH;
        }
    }
    return LYNX_SUCCESS;
}

LynxResult validate_in(const lynx_in_t* in) noexcept {
    if (in == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(in, sizeof(lynx_in_t))) {
        return LYNX_OVERFLOW;
    }
    if (in->struct_size != sizeof(lynx_in_t)) {
        return LYNX_ABI_MISMATCH;
    }
    LynxResult rc = check_elem_span(in->buffers, in->count, sizeof(lynx_ro_t), false);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    rc = check_elem_span(in->pieces, in->piece_count, sizeof(lynx_piece_t), true);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    if (in->space == LYNX_EXACT_SLOTS) {
        if (in->binding != nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
    } else if (in->space == LYNX_SOURCE_SLOTS) {
        if (in->binding == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!addr_range_valid(in->binding, sizeof(lynx_hash_t))) {
            return LYNX_OVERFLOW;
        }
    } else {
        return LYNX_INVALID_ARGUMENT;
    }
    for (std::size_t i = 0u; i < in->count; ++i) {
        rc = check_buf_span(in->buffers[i].data, in->buffers[i].bytes);
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
    }
    return LYNX_SUCCESS;
}

LynxResult validate_out(const lynx_out_t* out) noexcept {
    if (out == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(out, sizeof(lynx_out_t))) {
        return LYNX_OVERFLOW;
    }
    if (out->struct_size != sizeof(lynx_out_t)) {
        return LYNX_ABI_MISMATCH;
    }
    LynxResult rc = check_elem_span(out->buffers, out->count, sizeof(lynx_rw_t), false);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    rc = check_elem_span(out->pieces, out->piece_count, sizeof(lynx_piece_t), true);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    for (std::size_t i = 0u; i < out->count; ++i) {
        rc = check_buf_span(out->buffers[i].data, out->buffers[i].bytes);
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
    }
    return LYNX_SUCCESS;
}

LynxResult validate_limits(const lynx_io_limits_t* limits) noexcept {
    if (limits == nullptr) {
        return LYNX_SUCCESS;
    }
    if (!addr_range_valid(limits, sizeof(lynx_io_limits_t))) {
        return LYNX_OVERFLOW;
    }
    if (limits->struct_size != sizeof(lynx_io_limits_t)) {
        return LYNX_ABI_MISMATCH;
    }
    if (limits->reserved != 0u || limits->policy > LYNX_IO_MIN_ESTIMATED_TIME) {
        return LYNX_INVALID_ARGUMENT;
    }
    LynxResult rc = check_elem_span(limits->regions, limits->region_count, sizeof(lynx_region_t), true);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    rc = check_elem_span(limits->resident, limits->resident_count, sizeof(lynx_range_t), true);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    rc = check_elem_span(limits->costs, limits->cost_count, sizeof(lynx_cost_t), true);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    for (std::size_t i = 0u; i < limits->cost_count; ++i) {
        if (limits->costs[i].reserved != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
    }
    return LYNX_SUCCESS;
}

LynxResult validate_build(const lynx_build_t* build) noexcept {
    if (build == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(build, sizeof(lynx_build_t))) {
        return LYNX_OVERFLOW;
    }
    if (build->struct_size != sizeof(lynx_build_t)) {
        return LYNX_ABI_MISMATCH;
    }
    if (build->mode > LYNX_BUILD) {
        return LYNX_INVALID_ARGUMENT;
    }
    const LynxResult st_rc = check_arena_span(build->storage.data, build->storage.bytes);
    if (st_rc != LYNX_SUCCESS) {
        return st_rc;
    }
    return check_arena_span(build->scratch.data, build->scratch.bytes);
}

LynxResult check_ec_auth_preread(const lynx_ec_t* ec, const lynx_exec_t* exec) noexcept {
    if (ec == nullptr || exec == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(ec, sizeof(lynx_ec_t)) || !addr_range_valid(exec, sizeof(lynx_exec_t))) {
        return LYNX_OVERFLOW;
    }
    if (ec->struct_size != sizeof(lynx_ec_t) || exec->struct_size != sizeof(lynx_exec_t)) {
        return LYNX_ABI_MISMATCH;
    }
    const LynxResult mode_rc = validate_ec_mode(ec);
    if (mode_rc != LYNX_SUCCESS) {
        return mode_rc;
    }
    return lynx_internal::integrity::validate_ec_auth_preread(ec->mode, exec->auth);
}

/* ========================================================================== */
/* Cold LRC Plan Initialization Helper (NOINLINE: Isolates ~20 KiB Frame)     */
/* ========================================================================== */

LYNX_NOINLINE LynxResult init_lrc_plan_cold(
    const lynx_wire_header_t& hdr,
    const lynx_hash_t&        wire_hash,
    std::size_t               shard_bytes,
    LrcLynxPlan*              out_plan) noexcept {
    lynx_internal::lrc::LrcPlan tmp_lrc;
    std::memset(&tmp_lrc, 0, sizeof(tmp_lrc));
    const auto variant = static_cast<lynx_internal::lrc::LrcArenaVariant>(hdr.profile);
    const LynxResult rc = lynx_internal::lrc::lrc_plan_init(
        variant, hdr.k, hdr.l, hdr.r, &wire_hash, &tmp_lrc);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    if (tmp_lrc.k != hdr.k || tmp_lrc.l != hdr.l || tmp_lrc.r != hdr.r ||
        tmp_lrc.n != hdr.k + hdr.l + hdr.r || tmp_lrc.alpha != hdr.alpha ||
        tmp_lrc.alpha > 8u || tmp_lrc.l > LYNX_MAX_NODES) {
        return LYNX_INTERNAL_ERROR;
    }

    const std::size_t ws_enc = lynx_internal::lrc::lrc_workspace_bytes(
        &tmp_lrc, lynx_internal::lrc::LRC_OP_ENCODE, shard_bytes);
    const std::size_t ws_ver = lynx_internal::lrc::lrc_workspace_bytes(
        &tmp_lrc, lynx_internal::lrc::LRC_OP_VERIFY, shard_bytes);
    const std::size_t ws_rep = lynx_internal::lrc::lrc_workspace_bytes(
        &tmp_lrc, lynx_internal::lrc::LRC_OP_REPAIR_SUBPKT, shard_bytes);
    const std::size_t ws_dec = lynx_internal::lrc::lrc_workspace_bytes(
        &tmp_lrc, lynx_internal::lrc::LRC_OP_DECODE, shard_bytes);
    const std::size_t ws_loc = lynx_internal::lrc::lrc_workspace_bytes(
        &tmp_lrc, lynx_internal::lrc::LRC_OP_LOCATE_EC, shard_bytes);
    if (ws_enc == 0u || ws_ver == 0u || ws_rep == 0u || ws_dec == 0u || ws_loc == 0u) {
        return LYNX_INVALID_SIZE;
    }

    out_plan->variant         = hdr.profile;
    out_plan->base_field_bits = tmp_lrc.base_field_bits;
    out_plan->same_offset     = tmp_lrc.same_offset;
    out_plan->is_all_symbol   = tmp_lrc.is_all_symbol;
    for (uint32_t i = 0u; i < 8u; ++i) {
        out_plan->pkt_phys_order[i] = tmp_lrc.pkt_phys_order[i];
        out_plan->pkt_to_phys[i]    = tmp_lrc.pkt_to_phys[i];
    }
    std::memset(out_plan->group_sizes, 0, sizeof(out_plan->group_sizes));
    std::memset(out_plan->group_starts, 0, sizeof(out_plan->group_starts));
    for (uint32_t g = 0u; g < tmp_lrc.l; ++g) {
        out_plan->group_sizes[g]  = static_cast<uint16_t>(tmp_lrc.group_sizes[g]);
        out_plan->group_starts[g] = static_cast<uint16_t>(tmp_lrc.group_starts[g]);
    }
    if (tmp_lrc.base_field_bits == 8u) {
        std::memset(out_plan->c16, 0, sizeof(out_plan->c16));
        std::memcpy(out_plan->c8, tmp_lrc.c8, sizeof(out_plan->c8));
    } else {
        std::memcpy(out_plan->c16, tmp_lrc.c16, sizeof(out_plan->c16));
    }
    std::memcpy(out_plan->sr_W, tmp_lrc.sr_W, sizeof(out_plan->sr_W));
    std::memcpy(out_plan->sr_a_class, tmp_lrc.sr_a_class, sizeof(out_plan->sr_a_class));
    std::memcpy(out_plan->sr_raw_b, tmp_lrc.sr_raw_b, sizeof(out_plan->sr_raw_b));
    out_plan->ws_encode = ws_enc;
    out_plan->ws_verify = ws_ver;
    out_plan->ws_repair = ws_rep;
    out_plan->ws_decode = ws_dec;
    out_plan->ws_locate = ws_loc;
    return LYNX_SUCCESS;
}

void populate_lrc_plan_from_cached(
    const LrcLynxPlan*           lrc_plan,
    lynx_internal::lrc::LrcPlan* p) noexcept {
    p->magic           = lynx_internal::lrc::kLrcPlanMagic;
    p->variant         = static_cast<lynx_internal::lrc::LrcArenaVariant>(lrc_plan->variant);
    p->k               = lrc_plan->base.k;
    p->l               = lrc_plan->base.l;
    p->r               = lrc_plan->base.r;
    p->n               = lrc_plan->base.n;
    p->alpha           = lrc_plan->base.alpha;
    p->symbol_bytes    = lrc_plan->base.symbol_bytes;
    p->base_field_bits = lrc_plan->base_field_bits;
    p->distance        = lrc_plan->base.distance;
    p->caps            = lrc_plan->base.info.caps;
    p->same_offset     = lrc_plan->same_offset;
    p->is_all_symbol   = lrc_plan->is_all_symbol;
    p->wire_hash       = lrc_plan->base.info.wire_hash;
    p->has_wire_hash   = 1u;
    p->reserved        = 0u;
    const uint32_t l_cnt = (p->l < lynx_internal::lrc::kLrcMaxGroups)
                               ? p->l
                               : lynx_internal::lrc::kLrcMaxGroups;
    for (uint32_t g = 0u; g < l_cnt; ++g) {
        p->group_sizes[g]  = lrc_plan->group_sizes[g];
        p->group_starts[g] = lrc_plan->group_starts[g];
    }
    for (uint32_t i = 0u; i < 8u; ++i) {
        p->pkt_phys_order[i] = lrc_plan->pkt_phys_order[i];
        p->pkt_to_phys[i]    = lrc_plan->pkt_to_phys[i];
    }
    if (p->base_field_bits == 8u) {
        p->c8[0][0] = 0u;
        for (uint32_t row = 0u; row < p->r; ++row) {
            std::memcpy(p->c8[row], lrc_plan->c8[row], p->k);
        }
    } else {
        p->c16[0][0] = 0u;
        for (uint32_t row = 0u; row < p->r; ++row) {
            std::memcpy(p->c16[row], lrc_plan->c16[row], static_cast<std::size_t>(p->k) * sizeof(uint16_t));
        }
    }
    std::memcpy(p->sr_W, lrc_plan->sr_W, sizeof(p->sr_W));
    std::memcpy(p->sr_a_class, lrc_plan->sr_a_class, sizeof(p->sr_a_class));
    std::memcpy(p->sr_raw_b, lrc_plan->sr_raw_b, sizeof(p->sr_raw_b));
}

/* BG-LX-06: Materialize cached active-v1.0 LrcPlan inside caller workspace without 5.8 KiB memset. */
LynxResult alloc_and_init_lrc_plan(
    const LrcLynxPlan*            lrc_plan,
    BumpArena&                    arena,
    lynx_internal::lrc::LrcPlan** out_lrc) noexcept {
    void* raw = bump_alloc(arena, sizeof(lynx_internal::lrc::LrcPlan));
    if (raw == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    auto* p = static_cast<lynx_internal::lrc::LrcPlan*>(raw);
    populate_lrc_plan_from_cached(lrc_plan, p);
    *out_lrc = p;
    return LYNX_SUCCESS;
}

constexpr uint32_t kLrcPreparedIoMagic = 0x4C524350u; /* 'LRCP' */

enum LrcPreparedDispatchKind : uint32_t {
    LRC_PREP_NONE             = 0u,
    LRC_PREP_GENERAL          = 1u,
    LRC_PREP_LOCAL_XOR_1LOSS  = 2u,
    LRC_PREP_GLOBAL_ROW_1LOSS = 3u,
    LRC_PREP_LOCAL_XOR_2LOSS  = 4u
};

struct LrcBoundSlot {
    uint16_t    dst_pkt_slot;
    uint16_t    exact_slot;
    uint32_t    source_buf;
    std::size_t source_buf_off;
    std::size_t exact_rel_off;
    std::size_t pkt_len;
};

struct alignas(64) LrcPreparedIoPlan {
    uint32_t                    magic;
    LrcPreparedDispatchKind     kind;
    uint32_t                    num_bound_slots;
    uint32_t                    direct_cnt;
    uint32_t                    global_row;
    uint32_t                    reserved0;
    uint16_t                    direct_bound_idx[lynx_internal::lrc::kLrcMaxNodes];
    LrcBoundSlot                bound_slots[lynx_internal::lrc::kLrcMaxNodes];
    lynx_internal::lrc::LrcPlan cached_lrc;
};

std::size_t lrc_prepared_io_plan_bytes() noexcept {
    std::size_t out = 0u;
    (void)checked_align64_sz(sizeof(LrcPreparedIoPlan), &out);
    return out;
}

void build_lrc_prepared_io_plan(
    const LrcLynxPlan*                        lrc_plan,
    const uint32_t*                           repair_erased,
    uint32_t                                  repair_erased_cnt,
    const lynx_internal::io::CoalesceOutputs* co,
    void*                                     out_mem) noexcept {
    auto* prep = static_cast<LrcPreparedIoPlan*>(std::memmove(out_mem, out_mem, sizeof(LrcPreparedIoPlan)));
    prep->magic           = 0u;
    prep->kind            = LRC_PREP_NONE;
    prep->num_bound_slots = 0u;
    prep->direct_cnt      = 0u;
    prep->global_row      = 0u;
    prep->reserved0       = 0u;
    populate_lrc_plan_from_cached(lrc_plan, &prep->cached_lrc);
    const uint32_t n     = lrc_plan->base.n;
    const uint32_t alpha = lrc_plan->base.alpha;
    const uint64_t sub_b = lrc_plan->base.subpacket_bytes;
    const uint32_t total_slots = n * alpha;
    if (sub_b == 0u || sub_b > static_cast<uint64_t>(SIZE_MAX) ||
        total_slots > lynx_internal::lrc::kLrcMaxNodes ||
        co->exact_count != co->map_count || co->exact_count > UINT16_MAX) {
        return;
    }
    int32_t pkt_to_bound[lynx_internal::lrc::kLrcMaxNodes];
    for (uint32_t i = 0u; i < lynx_internal::lrc::kLrcMaxNodes; ++i) {
        pkt_to_bound[i] = -1;
    }
    uint32_t bc = 0u;
    for (std::size_t e = 0u; e < co->exact_count; ++e) {
        const lynx_range_t& ex = co->exact[e];
        const lynx_piece_t& mp = co->map[e];
        if (mp.slot != e || mp.slot_off != 0u || mp.len == 0u || mp.len != ex.len ||
            mp.buffer == LYNX_ZERO || mp.buffer >= co->source_count ||
            (ex.off % sub_b) != 0u || (ex.len % sub_b) != 0u) {
            return;
        }
        const uint32_t first_slot = static_cast<uint32_t>(ex.off / sub_b);
        const uint32_t slot_cnt   = static_cast<uint32_t>(ex.len / sub_b);
        const std::size_t sub_sz  = static_cast<std::size_t>(sub_b);
        for (uint32_t u = 0u; u < slot_cnt; ++u) {
            const uint32_t dst_idx = ex.node * alpha + first_slot + u;
            if (dst_idx >= total_slots || pkt_to_bound[dst_idx] >= 0 ||
                bc >= lynx_internal::lrc::kLrcMaxNodes) {
                return;
            }
            const std::size_t u_off = static_cast<std::size_t>(u) * sub_sz;
            pkt_to_bound[dst_idx] = static_cast<int32_t>(bc);
            LrcBoundSlot& bs      = prep->bound_slots[bc++];
            bs.dst_pkt_slot       = static_cast<uint16_t>(dst_idx);
            bs.exact_slot         = static_cast<uint16_t>(e);
            bs.source_buf         = mp.buffer;
            bs.source_buf_off     = static_cast<std::size_t>(mp.buffer_off) + u_off;
            bs.exact_rel_off      = u_off;
            bs.pkt_len            = sub_sz;
        }
    }
    prep->num_bound_slots = bc;
    prep->kind            = LRC_PREP_GENERAL;

    if (repair_erased_cnt == 1u && alpha == 1u) {
        const uint32_t f = repair_erased[0];
        const uint32_t k = prep->cached_lrc.k;
        const uint32_t l = prep->cached_lrc.l;
        const uint32_t r = prep->cached_lrc.r;
        if (f < k + l) {
            uint32_t target_g = UINT32_MAX;
            if (f >= k) {
                target_g = f - k;
            } else {
                for (uint32_t g = 0u; g < l; ++g) {
                    const uint32_t st = prep->cached_lrc.group_starts[g];
                    const uint32_t sz = prep->cached_lrc.group_sizes[g];
                    if (f >= st && f < st + sz) {
                        target_g = g;
                        break;
                    }
                }
            }
            if (target_g < l) {
                const uint32_t st = prep->cached_lrc.group_starts[target_g];
                const uint32_t sz = prep->cached_lrc.group_sizes[target_g];
                uint32_t dcnt = 0u;
                bool all_ok = true;
                for (uint32_t i = 0u; i < sz; ++i) {
                    const uint32_t nd = st + i;
                    if (nd == f) continue;
                    if (pkt_to_bound[nd] < 0) { all_ok = false; break; }
                    prep->direct_bound_idx[dcnt++] = static_cast<uint16_t>(pkt_to_bound[nd]);
                }
                const uint32_t loc_nd = k + target_g;
                if (all_ok && loc_nd != f) {
                    if (pkt_to_bound[loc_nd] < 0) {
                        all_ok = false;
                    } else {
                        prep->direct_bound_idx[dcnt++] = static_cast<uint16_t>(pkt_to_bound[loc_nd]);
                    }
                }
                if (all_ok && dcnt == sz && dcnt == bc && dcnt <= 64u) {
                    prep->direct_cnt = dcnt;
                    prep->global_row = 0u;
                    prep->kind       = LRC_PREP_LOCAL_XOR_1LOSS;
                }
            }
        } else if (f < k + l + r) {
            bool all_ok = (bc == k && k <= 64u);
            for (uint32_t d = 0u; d < k && all_ok; ++d) {
                if (pkt_to_bound[d] < 0) {
                    all_ok = false;
                } else {
                    prep->direct_bound_idx[d] = static_cast<uint16_t>(pkt_to_bound[d]);
                }
            }
            if (all_ok) {
                prep->direct_cnt = k;
                prep->global_row = f - (k + l);
                prep->kind       = LRC_PREP_GLOBAL_ROW_1LOSS;
            }
        }
    } else if (repair_erased_cnt == 2u && alpha == 1u) {
        const uint32_t k = prep->cached_lrc.k;
        const uint32_t l = prep->cached_lrc.l;
        const uint32_t f0 = repair_erased[0];
        const uint32_t f1 = repair_erased[1];
        auto find_grp = [&](uint32_t f) noexcept -> uint32_t {
            if (f >= k && f < k + l) return f - k;
            if (f < k) {
                for (uint32_t g = 0u; g < l; ++g) {
                    const uint32_t st = prep->cached_lrc.group_starts[g];
                    const uint32_t sz = prep->cached_lrc.group_sizes[g];
                    if (f >= st && f < st + sz) return g;
                }
            }
            return UINT32_MAX;
        };
        const uint32_t g0 = find_grp(f0);
        const uint32_t g1 = find_grp(f1);
        if (g0 < l && g1 < l && g0 != g1) {
            const uint32_t sz0 = prep->cached_lrc.group_sizes[g0];
            const uint32_t sz1 = prep->cached_lrc.group_sizes[g1];
            if (sz0 + sz1 == bc && sz0 + sz1 <= 64u) {
                uint32_t dcnt = 0u;
                bool all_ok = true;
                const uint32_t gs[2] = {g0, g1};
                const uint32_t fs[2] = {f0, f1};
                for (uint32_t ti = 0u; ti < 2u && all_ok; ++ti) {
                    const uint32_t st = prep->cached_lrc.group_starts[gs[ti]];
                    const uint32_t sz = prep->cached_lrc.group_sizes[gs[ti]];
                    for (uint32_t i = 0u; i < sz; ++i) {
                        const uint32_t nd = st + i;
                        if (nd == fs[ti]) continue;
                        if (pkt_to_bound[nd] < 0) { all_ok = false; break; }
                        prep->direct_bound_idx[dcnt++] = static_cast<uint16_t>(pkt_to_bound[nd]);
                    }
                    const uint32_t loc_nd = k + gs[ti];
                    if (all_ok && loc_nd != fs[ti]) {
                        if (pkt_to_bound[loc_nd] < 0) all_ok = false;
                        else prep->direct_bound_idx[dcnt++] = static_cast<uint16_t>(pkt_to_bound[loc_nd]);
                    }
                }
                if (all_ok && dcnt == sz0 + sz1) {
                    prep->direct_cnt = sz0;
                    prep->global_row = sz1;
                    prep->kind       = LRC_PREP_LOCAL_XOR_2LOSS;
                }
            }
        }
    }
    prep->magic = kLrcPreparedIoMagic;
}

struct LrcPrep1LossMtCtx {
    const lynx_internal::KernelTable*  kt;
    const lynx_internal::lrc::LrcPlan* lrc;
    const uint8_t* const*              srcs;
    uint8_t*                           dst;
    std::size_t                        shard_bytes;
    std::size_t                        tile_strip;
    uint32_t                           src_cnt;
    uint32_t                           global_row;
    uint32_t                           eff_workers;
    LrcPreparedDispatchKind            kind;
    uint32_t                           bad_worker;
};

void LYNX_CALL lrc_prep_1loss_mt_task(
    void*       arg,
    uint32_t    worker,
    std::size_t begin,
    std::size_t end) noexcept {
    auto* ctx = static_cast<LrcPrep1LossMtCtx*>(arg);
    if (worker >= ctx->eff_workers) {
        LYNX_ATOMIC_STORE_U32_RELAXED(&ctx->bad_worker, 1u);
        return;
    }
    if (begin >= end) return;
    const std::size_t off_beg = begin * ctx->tile_strip;
    if (off_beg >= ctx->shard_bytes) return;
    std::size_t off_end = end * ctx->tile_strip;
    if (off_end > ctx->shard_bytes) off_end = ctx->shard_bytes;
    const std::size_t len = off_end - off_beg;
    if (ctx->src_cnt > 64u) {
        LYNX_ATOMIC_STORE_U32_RELAXED(&ctx->bad_worker, 1u);
        return;
    }
    const uint8_t* w_srcs[64];
    for (uint32_t i = 0u; i < ctx->src_cnt; ++i) {
        w_srcs[i] = ctx->srcs[i] + off_beg;
    }
    uint8_t* w_dst = ctx->dst + off_beg;
    if (ctx->kind == LRC_PREP_LOCAL_XOR_1LOSS) {
        ctx->kt->xor_multi_region(w_dst, w_srcs, ctx->src_cnt, len, false);
    } else if (ctx->lrc->base_field_bits == 8u) {
        ctx->kt->gf8_matvec(ctx->lrc->c8[ctx->global_row], 1u, ctx->src_cnt, w_srcs, &w_dst, len, false);
    } else {
        ctx->kt->gf16_mul_add_batch(ctx->lrc->c16[ctx->global_row], 1u, ctx->src_cnt, w_srcs, &w_dst, len, false);
    }
}

/* Non-inlined 1-loss LRC prepared fastpath (direct_cnt <= 64, never bloats execute_repair_core stack). */
static LYNX_NOINLINE LynxResult execute_lrc_prepared_1loss(
    const lynx_internal::KernelTable* kt,
    const LrcPreparedIoPlan*          lrc_prep,
    const lynx_ro_t*                  in_ro,
    std::size_t                       expected_in_slots,
    bool                              is_src_space,
    uint8_t*                          dst0,
    std::size_t                       shard_bytes,
    const lynx_exec_t*                exec,
    void*                             sub_ws,
    std::size_t                       sub_ws_bytes) noexcept {
    if (lrc_prep->direct_cnt > 64u) {
        return LYNX_BAD_SLICE;
    }
    const uint8_t* srcs[64];
    for (uint32_t i = 0u; i < lrc_prep->direct_cnt; ++i) {
        const LrcBoundSlot& bs = lrc_prep->bound_slots[lrc_prep->direct_bound_idx[i]];
        if (is_src_space) {
            if (bs.source_buf >= expected_in_slots ||
                in_ro[bs.source_buf].data == nullptr ||
                bs.source_buf_off + bs.pkt_len > in_ro[bs.source_buf].bytes) {
                return LYNX_BAD_SLICE;
            }
            srcs[i] = static_cast<const uint8_t*>(in_ro[bs.source_buf].data) + bs.source_buf_off;
        } else {
            if (bs.exact_slot >= expected_in_slots ||
                in_ro[bs.exact_slot].data == nullptr ||
                bs.exact_rel_off + bs.pkt_len > in_ro[bs.exact_slot].bytes) {
                return LYNX_BAD_SLICE;
            }
            srcs[i] = static_cast<const uint8_t*>(in_ro[bs.exact_slot].data) + bs.exact_rel_off;
        }
    }
    const uint32_t workers = (exec != nullptr) ? exec->workers : 1u;
    const std::size_t unit = (lrc_prep->cached_lrc.base_field_bits == 16u) ? 256u : 64u;
    if (workers > 1u && exec != nullptr && exec->parallel_for != nullptr &&
        shard_bytes >= 2u * unit) {
        const std::size_t w_sz = static_cast<std::size_t>(workers);
        const std::size_t ceil_per_w = (shard_bytes + w_sz - 1u) / w_sz;
        std::size_t tile_strip = ((ceil_per_w + (unit - 1u)) & ~(unit - 1u));
        if (tile_strip < unit) tile_strip = unit;
        if (tile_strip >= shard_bytes) {
            tile_strip = ((shard_bytes / 2u) / unit) * unit;
            if (tile_strip < unit) tile_strip = unit;
        }
        const std::size_t tile_cnt = (shard_bytes + tile_strip - 1u) / tile_strip;
        const uint32_t eff_w = (static_cast<std::size_t>(workers) < tile_cnt)
                                   ? workers
                                   : static_cast<uint32_t>(tile_cnt);
        if (eff_w > 1u) {
            const uint32_t eff_grow =
                (lrc_prep->kind == LRC_PREP_GLOBAL_ROW_1LOSS) ? lrc_prep->global_row : 0u;
            LrcPrep1LossMtCtx mctx{
                kt, &lrc_prep->cached_lrc, srcs, dst0,
                shard_bytes, tile_strip, lrc_prep->direct_cnt,
                eff_grow, eff_w, lrc_prep->kind, 0u
            };
            exec->parallel_for(exec->ctx, eff_w, tile_cnt, &lrc_prep_1loss_mt_task, &mctx);
            return (LYNX_ATOMIC_LOAD_U32_RELAXED(&mctx.bad_worker) != 0u)
                       ? LYNX_INVALID_ARGUMENT
                       : LYNX_SUCCESS;
        }
    }
    if (lrc_prep->kind == LRC_PREP_LOCAL_XOR_1LOSS) {
        kt->xor_multi_region(dst0, srcs, lrc_prep->direct_cnt, shard_bytes, false);
        return LYNX_SUCCESS;
    }
    if (lrc_prep->cached_lrc.base_field_bits == 8u) {
        kt->gf8_matvec(lrc_prep->cached_lrc.c8[lrc_prep->global_row], 1u, lrc_prep->direct_cnt, srcs, &dst0, shard_bytes, false);
        return LYNX_SUCCESS;
    }
    if (!lynx_internal::gf16_row1_ws_fast(
            kt->isa, lrc_prep->cached_lrc.c16[lrc_prep->global_row],
            lrc_prep->direct_cnt, srcs, dst0, shard_bytes,
            static_cast<uint8_t*>(sub_ws), sub_ws_bytes)) {
        kt->gf16_mul_add_batch(lrc_prep->cached_lrc.c16[lrc_prep->global_row], 1u, lrc_prep->direct_cnt, srcs, &dst0, shard_bytes, false);
    }
    return LYNX_SUCCESS;
}

static LYNX_NOINLINE LynxResult execute_lrc_prepared_2loss_xor(
    const lynx_internal::KernelTable* kt,
    const LrcPreparedIoPlan*          lrc_prep,
    const lynx_ro_t*                  in_ro,
    std::size_t                       expected_in_slots,
    bool                              is_src_space,
    uint8_t*                          dst0,
    uint8_t*                          dst1,
    std::size_t                       shard_bytes) noexcept {
    const uint32_t sz0 = lrc_prep->direct_cnt;
    const uint32_t sz1 = lrc_prep->global_row;
    const uint32_t tot = sz0 + sz1;
    if (sz0 == 0u || sz1 == 0u || tot > 64u) {
        return LYNX_BAD_SLICE;
    }
    const uint8_t* srcs[64];
    for (uint32_t i = 0u; i < tot; ++i) {
        const LrcBoundSlot& bs = lrc_prep->bound_slots[lrc_prep->direct_bound_idx[i]];
        if (is_src_space) {
            if (bs.source_buf >= expected_in_slots ||
                in_ro[bs.source_buf].data == nullptr ||
                bs.source_buf_off + bs.pkt_len > in_ro[bs.source_buf].bytes) {
                return LYNX_BAD_SLICE;
            }
            srcs[i] = static_cast<const uint8_t*>(in_ro[bs.source_buf].data) + bs.source_buf_off;
        } else {
            if (bs.exact_slot >= expected_in_slots ||
                in_ro[bs.exact_slot].data == nullptr ||
                bs.exact_rel_off + bs.pkt_len > in_ro[bs.exact_slot].bytes) {
                return LYNX_BAD_SLICE;
            }
            srcs[i] = static_cast<const uint8_t*>(in_ro[bs.exact_slot].data) + bs.exact_rel_off;
        }
    }
    kt->xor_multi_region(dst0, srcs, sz0, shard_bytes, false);
    kt->xor_multi_region(dst1, srcs + sz0, sz1, shard_bytes, false);
    return LYNX_SUCCESS;
}

std::size_t query_lrc_mt_workspace(
    const LrcLynxPlan*        lrc_plan,
    lynx_internal::lrc::LrcOp op,
    std::size_t               shard_bytes,
    uint32_t                  workers) noexcept {
    const lynx_internal::lrc::LrcGeometry geom{
        static_cast<lynx_internal::lrc::LrcArenaVariant>(lrc_plan->variant),
        lrc_plan->base.k,
        lrc_plan->base.l,
        lrc_plan->base.r,
        lrc_plan->base.n,
        lrc_plan->base.alpha,
        lrc_plan->base.symbol_bytes,
        lrc_plan->base_field_bits
    };
    return lynx_internal::lrc::lrc_workspace_bytes_mt_geom(geom, op, shard_bytes, workers);
}

/* ========================================================================== */
/* Segmented Input / Output Validation, Overlap & Materialization Engine      */
/* ========================================================================== */

bool view_overlaps_span(const lynx_in_t* in, const void* ptr, std::size_t len) noexcept {
    if (in == nullptr || ptr == nullptr || len == 0u) {
        return false;
    }
    if (ranges_overlap(ptr, len, in, sizeof(lynx_in_t))) {
        return true;
    }
    if (in->buffers != nullptr && in->count > 0u &&
        ranges_overlap(ptr, len, in->buffers, in->count * sizeof(lynx_ro_t))) {
        return true;
    }
    if (in->pieces != nullptr && in->piece_count > 0u &&
        ranges_overlap(ptr, len, in->pieces, in->piece_count * sizeof(lynx_piece_t))) {
        return true;
    }
    if (in->binding != nullptr &&
        ranges_overlap(ptr, len, in->binding, sizeof(lynx_hash_t))) {
        return true;
    }
    for (std::size_t i = 0u; i < in->count; ++i) {
        if (ranges_overlap(ptr, len, in->buffers[i].data, in->buffers[i].bytes)) {
            return true;
        }
    }
    return false;
}

bool out_meta_overlaps_span(const lynx_out_t* out, const void* ptr, std::size_t len) noexcept {
    if (out == nullptr || ptr == nullptr || len == 0u) {
        return false;
    }
    if (ranges_overlap(ptr, len, out, sizeof(lynx_out_t))) {
        return true;
    }
    if (out->buffers != nullptr && out->count > 0u &&
        ranges_overlap(ptr, len, out->buffers, out->count * sizeof(lynx_rw_t))) {
        return true;
    }
    if (out->pieces != nullptr && out->piece_count > 0u &&
        ranges_overlap(ptr, len, out->pieces, out->piece_count * sizeof(lynx_piece_t))) {
        return true;
    }
    return false;
}

bool exec_meta_overlaps_span(const lynx_exec_t* exec, const void* ptr, std::size_t len) noexcept {
    if (exec == nullptr || ptr == nullptr || len == 0u) {
        return false;
    }
    if (ranges_overlap(ptr, len, exec, sizeof(lynx_exec_t))) {
        return true;
    }
    if (exec->auth != nullptr) {
        if (ranges_overlap(ptr, len, exec->auth, sizeof(lynx_integrity_t))) {
            return true;
        }
        if (exec->auth->leaves != nullptr && exec->auth->leaf_count > 0u &&
            ranges_overlap(ptr, len, exec->auth->leaves, exec->auth->leaf_count * sizeof(lynx_leaf_t))) {
            return true;
        }
    }
    if (exec->diag != nullptr && ranges_overlap(ptr, len, exec->diag, sizeof(lynx_diag_t))) {
        return true;
    }
    return false;
}

/*
 * Check workspace & output payload spans against all inputs, metadata, and each
 * other BEFORE touching workspace or any output buffer.
 * `in` may be nullptr (e.g. in-place `lynx_correct` where `out` is both in & out).
 */
LynxResult preflight_io_overlaps(
    const LynxPlan*       plan,
    const lynx_io_plan_t* sched,
    const lynx_in_t*      in,
    const lynx_out_t*     out,
    const lynx_exec_t*    exec,
    const void*           extra_ro,
    std::size_t           extra_ro_bytes,
    const void*           extra_rw,
    std::size_t           extra_rw_bytes) noexcept {
    const void* ws_ptr   = exec->workspace.data;
    const std::size_t ws_len = exec->workspace.bytes;
    const std::size_t plan_len = plan_arena_bytes(plan);
    const std::size_t sched_len = (sched != nullptr) ? sched->total_storage_bytes : 0u;

    const ByteSpan fixed_meta[5] = {
        {plan, plan_len},
        {plan->kt, sizeof(*plan->kt)},
        {sched, sched_len},
        {extra_ro, extra_ro_bytes},
        {extra_rw, extra_rw_bytes},
    };

    /* 1. Workspace disjoint from fixed metadata, exec metadata, in, out metadata. */
    if (ws_len > 0u) {
        if (span_overlaps_list(ws_ptr, ws_len, fixed_meta, 5u) ||
            exec_meta_overlaps_span(exec, ws_ptr, ws_len) ||
            view_overlaps_span(in, ws_ptr, ws_len) ||
            out_meta_overlaps_span(out, ws_ptr, ws_len)) {
            return LYNX_OVERLAP;
        }
    }

    /* 2. Extra writable output record (e.g. out_report / out_hash) disjoint from everything. */
    if (extra_rw != nullptr && extra_rw_bytes > 0u) {
        if (span_overlaps_list(extra_rw, extra_rw_bytes, fixed_meta, 4u) ||
            exec_meta_overlaps_span(exec, extra_rw, extra_rw_bytes) ||
            view_overlaps_span(in, extra_rw, extra_rw_bytes) ||
            out_meta_overlaps_span(out, extra_rw, extra_rw_bytes)) {
            return LYNX_OVERLAP;
        }
    }

    /* 3. exec->diag disjoint from fixed metadata, in, out metadata, workspace, auth. */
    if (exec->diag != nullptr) {
        if (span_overlaps_list(exec->diag, sizeof(lynx_diag_t), fixed_meta, 5u) ||
            view_overlaps_span(in, exec->diag, sizeof(lynx_diag_t)) ||
            out_meta_overlaps_span(out, exec->diag, sizeof(lynx_diag_t)) ||
            ranges_overlap(exec->diag, sizeof(lynx_diag_t), exec, sizeof(lynx_exec_t))) {
            return LYNX_OVERLAP;
        }
        if (exec->auth != nullptr) {
            if (ranges_overlap(exec->diag, sizeof(lynx_diag_t), exec->auth, sizeof(lynx_integrity_t)) ||
                (exec->auth->leaves != nullptr && exec->auth->leaf_count > 0u &&
                 ranges_overlap(exec->diag, sizeof(lynx_diag_t), exec->auth->leaves,
                                exec->auth->leaf_count * sizeof(lynx_leaf_t)))) {
                return LYNX_OVERLAP;
            }
        }
    }

    /* 4. Output payload spans disjoint from workspace, metadata, inputs, and each other! */
    if (out != nullptr) {
        if (out->pieces == nullptr) {
            /* Direct 1:1 output buffers. */
            for (std::size_t i = 0u; i < out->count; ++i) {
                const void* p = out->buffers[i].data;
                const std::size_t n = out->buffers[i].bytes;
                if (n == 0u) {
                    continue;
                }
                if (ranges_overlap(p, n, ws_ptr, ws_len) ||
                    span_overlaps_list(p, n, fixed_meta, 5u) ||
                    exec_meta_overlaps_span(exec, p, n) ||
                    view_overlaps_span(in, p, n) ||
                    out_meta_overlaps_span(out, p, n)) {
                    return LYNX_OVERLAP;
                }
                for (std::size_t j = 0u; j < i; ++j) {
                    if (ranges_overlap(p, n, out->buffers[j].data, out->buffers[j].bytes)) {
                        return LYNX_OVERLAP;
                    }
                }
            }
        } else {
            /* Segmented output pieces: validate bounds first, then exact piece byte spans! */
            for (std::size_t i = 0u; i < out->piece_count; ++i) {
                const lynx_piece_t& pc = out->pieces[i];
                if (pc.buffer == LYNX_ZERO || pc.buffer >= out->count || pc.len == 0u) {
                    return LYNX_BAD_SLICE;
                }
                const lynx_rw_t& buf = out->buffers[pc.buffer];
                if (pc.buffer_off > static_cast<uint64_t>(buf.bytes) ||
                    pc.len > static_cast<uint64_t>(buf.bytes) - pc.buffer_off ||
                    buf.data == nullptr) {
                    return LYNX_BAD_SLICE;
                }
                const uint8_t* p = static_cast<const uint8_t*>(buf.data) +
                                   static_cast<std::size_t>(pc.buffer_off);
                const std::size_t n = static_cast<std::size_t>(pc.len);
                if (ranges_overlap(p, n, ws_ptr, ws_len) ||
                    span_overlaps_list(p, n, fixed_meta, 5u) ||
                    exec_meta_overlaps_span(exec, p, n) ||
                    view_overlaps_span(in, p, n) ||
                    out_meta_overlaps_span(out, p, n)) {
                    return LYNX_OVERLAP;
                }
                for (std::size_t j = 0u; j < i; ++j) {
                    const lynx_piece_t& prev = out->pieces[j];
                    const uint8_t* q = static_cast<const uint8_t*>(out->buffers[prev.buffer].data) +
                                       static_cast<std::size_t>(prev.buffer_off);
                    if (ranges_overlap(p, n, q, static_cast<std::size_t>(prev.len))) {
                        return LYNX_OVERLAP;
                    }
                }
            }
        }
    }

    return LYNX_SUCCESS;
}

/*
 * Materialize an input view `in` into `slot_count` contiguous read-only views
 * `out_slots[0..slot_count)`, each matching `slot_lens[s]`.
 *   - `optional_null_mask`: if non-null, slots where `optional_null_mask[s] != 0`
 *     may be NULL/empty (sets `out_slots[s] = {nullptr, 0}`).
 *   - Zero-copy for 1:1 direct buffers and single non-LYNX_ZERO pieces.
 *   - Reuses a single shared zeroed buffer for all-LYNX_ZERO slots of uniform length
 *     or allocates exact stitch buffers inside `arena`.
 */
LynxResult materialize_inputs(
    const lynx_in_t*   in,
    std::size_t        slot_count,
    const std::size_t* slot_lens,
    const uint8_t*     optional_null_mask,
    BumpArena&         arena,
    lynx_ro_t*         out_slots) noexcept {
    if (in->pieces == nullptr) {
        if (in->count != slot_count) {
            return LYNX_INVALID_ARGUMENT;
        }
        for (std::size_t s = 0u; s < slot_count; ++s) {
            const lynx_ro_t& b = in->buffers[s];
            const bool opt_null = (optional_null_mask != nullptr && optional_null_mask[s] != 0u);
            if (opt_null && b.bytes == 0u) {
                out_slots[s] = {nullptr, 0u};
                continue;
            }
            if (b.bytes != slot_lens[s]) {
                return LYNX_INVALID_SIZE;
            }
            if (b.bytes > 0u && b.data == nullptr) {
                return LYNX_INVALID_ARGUMENT;
            }
            out_slots[s] = b;
        }
        return LYNX_SUCCESS;
    }

    /* Segmented piece-table validation & single-pass max-zero-slot prescan. */
    const std::size_t pc_cnt = in->piece_count;
    std::size_t max_zero_len = 0u;
    for (std::size_t i = 0u; i < pc_cnt; ++i) {
        const lynx_piece_t& pc = in->pieces[i];
        if (pc.slot >= slot_count || pc.len == 0u) {
            return LYNX_BAD_SLICE;
        }
        const uint64_t slen = static_cast<uint64_t>(slot_lens[pc.slot]);
        if (pc.slot_off > slen || pc.len > slen - pc.slot_off) {
            return LYNX_BAD_SLICE;
        }
        if (pc.buffer == LYNX_ZERO) {
            if (slot_lens[pc.slot] > max_zero_len) {
                max_zero_len = slot_lens[pc.slot];
            }
        } else {
            if (pc.buffer >= in->count) {
                return LYNX_BAD_SLICE;
            }
            const lynx_ro_t& b = in->buffers[pc.buffer];
            if (pc.buffer_off > static_cast<uint64_t>(b.bytes) ||
                pc.len > static_cast<uint64_t>(b.bytes) - pc.buffer_off ||
                b.data == nullptr) {
                return LYNX_BAD_SLICE;
            }
        }
    }

    /* Fast O(slot_count + pc_cnt) check when pieces are canonically sorted. */
    bool sorted = true;
    for (std::size_t i = 1u; i < pc_cnt; ++i) {
        const lynx_piece_t& prev = in->pieces[i - 1u];
        const lynx_piece_t& cur  = in->pieces[i];
        if (cur.slot < prev.slot ||
            (cur.slot == prev.slot && cur.slot_off < prev.slot_off + prev.len)) {
            sorted = false;
            break;
        }
    }

    uint8_t* shared_zero_buf = nullptr;

    std::size_t matched_total = 0u;
    std::size_t scan_k = 0u;

    for (std::size_t s = 0u; s < slot_count; ++s) {
        const uint64_t slen = static_cast<uint64_t>(slot_lens[s]);
        const bool opt_null = (optional_null_mask != nullptr && optional_null_mask[s] != 0u);
        uint64_t cursor = 0u;
        std::size_t cnt = 0u;
        std::size_t first_idx = SIZE_MAX;
        bool all_zero = true;

        if (sorted) {
            first_idx = scan_k;
            while (scan_k < pc_cnt && in->pieces[scan_k].slot == s) {
                const lynx_piece_t& pc = in->pieces[scan_k];
                if (pc.slot_off != cursor || pc.len > slen - cursor) {
                    return LYNX_BAD_SLICE;
                }
                if (pc.buffer != LYNX_ZERO) {
                    all_zero = false;
                }
                cursor += pc.len;
                ++cnt;
                ++scan_k;
            }
        } else {
            while (cursor < slen) {
                std::size_t found = SIZE_MAX;
                for (std::size_t k = 0u; k < pc_cnt; ++k) {
                    const lynx_piece_t& pc = in->pieces[k];
                    if (pc.slot == s && pc.slot_off == cursor) {
                        if (found != SIZE_MAX) {
                            return LYNX_BAD_SLICE;
                        }
                        found = k;
                    }
                }
                if (found == SIZE_MAX) {
                    break;
                }
                const lynx_piece_t& pc = in->pieces[found];
                if (pc.len > slen - cursor) {
                    return LYNX_BAD_SLICE;
                }
                if (cnt == 0u) {
                    first_idx = found;
                }
                if (pc.buffer != LYNX_ZERO) {
                    all_zero = false;
                }
                cursor += pc.len;
                ++cnt;
            }
        }

        if (cnt == 0u && opt_null) {
            out_slots[s] = {nullptr, 0u};
            continue;
        }
        if (cursor != slen || cnt == 0u) {
            return LYNX_BAD_SLICE;
        }
        matched_total += cnt;

        if (cnt == 1u && in->pieces[first_idx].buffer != LYNX_ZERO) {
            const lynx_piece_t& pc = in->pieces[first_idx];
            const uint8_t* base = static_cast<const uint8_t*>(in->buffers[pc.buffer].data);
            out_slots[s] = {base + static_cast<std::size_t>(pc.buffer_off), slot_lens[s]};
        } else if (all_zero) {
            if (shared_zero_buf == nullptr) {
                const std::size_t alloc_len = (max_zero_len >= slot_lens[s]) ? max_zero_len : slot_lens[s];
                uint8_t* z = bump_alloc(arena, alloc_len);
                if (z == nullptr) {
                    return LYNX_WORKSPACE_TOO_SMALL;
                }
                std::memset(z, 0, alloc_len);
                shared_zero_buf = z;
            }
            out_slots[s] = {shared_zero_buf, slot_lens[s]};
        } else {
            uint8_t* stitch = bump_alloc(arena, slot_lens[s]);
            if (stitch == nullptr) {
                return LYNX_WORKSPACE_TOO_SMALL;
            }
            if (sorted) {
                for (std::size_t k = first_idx; k < first_idx + cnt; ++k) {
                    const lynx_piece_t& pc = in->pieces[k];
                    uint8_t* dst = stitch + static_cast<std::size_t>(pc.slot_off);
                    const std::size_t plen = static_cast<std::size_t>(pc.len);
                    if (pc.buffer == LYNX_ZERO) {
                        std::memset(dst, 0, plen);
                    } else {
                        const uint8_t* src = static_cast<const uint8_t*>(in->buffers[pc.buffer].data) +
                                             static_cast<std::size_t>(pc.buffer_off);
                        std::memcpy(dst, src, plen);
                    }
                }
            } else {
                for (std::size_t k = 0u; k < pc_cnt; ++k) {
                    const lynx_piece_t& pc = in->pieces[k];
                    if (pc.slot != s) {
                        continue;
                    }
                    uint8_t* dst = stitch + static_cast<std::size_t>(pc.slot_off);
                    const std::size_t plen = static_cast<std::size_t>(pc.len);
                    if (pc.buffer == LYNX_ZERO) {
                        std::memset(dst, 0, plen);
                    } else {
                        const uint8_t* src = static_cast<const uint8_t*>(in->buffers[pc.buffer].data) +
                                             static_cast<std::size_t>(pc.buffer_off);
                        std::memcpy(dst, src, plen);
                    }
                }
            }
            out_slots[s] = {stitch, slot_lens[s]};
        }
    }

    if (matched_total != pc_cnt) {
        return LYNX_BAD_SLICE;
    }
    return LYNX_SUCCESS;
}

/*
 * Stage locate inputs directly into `n` workspace buffers (exactly `n * shard_a64`
 * total — zero double allocation for segmented pieces, zero stack bloat in
 * `execute_ec_core`, and accepts zero-length erased slots regardless of `data`).
 */
LynxResult stage_locate_inputs(
    const lynx_in_t* in,
    std::size_t      slot_count,
    std::size_t      shard_bytes,
    const uint8_t*   is_erased,
    BumpArena&       arena,
    uint8_t**        staged_ptrs,
    uint8_t*         slot_staged) noexcept {
    if (in->pieces == nullptr) {
        if (in->count != slot_count) {
            return LYNX_INVALID_ARGUMENT;
        }
        for (std::size_t s = 0u; s < slot_count; ++s) {
            const lynx_ro_t& b = in->buffers[s];
            const bool opt_null = (is_erased != nullptr && is_erased[s] != 0u);
            if (opt_null && b.bytes == 0u) {
                continue;
            }
            if (b.bytes != shard_bytes) {
                return LYNX_INVALID_SIZE;
            }
            if (b.bytes > 0u && b.data == nullptr) {
                return LYNX_INVALID_ARGUMENT;
            }
        }
        for (std::size_t s = 0u; s < slot_count; ++s) {
            uint8_t* buf = bump_alloc(arena, shard_bytes);
            if (buf == nullptr) {
                return LYNX_WORKSPACE_TOO_SMALL;
            }
            const lynx_ro_t& b = in->buffers[s];
            const bool opt_null = (is_erased != nullptr && is_erased[s] != 0u);
            if (opt_null && b.bytes == 0u) {
                std::memset(buf, 0, shard_bytes);
            } else {
                std::memcpy(buf, b.data, shard_bytes);
            }
            staged_ptrs[s] = buf;
            slot_staged[s] = 1u;
        }
        return LYNX_SUCCESS;
    }

    const std::size_t pc_cnt = in->piece_count;
    const uint64_t slen = static_cast<uint64_t>(shard_bytes);
    for (std::size_t i = 0u; i < pc_cnt; ++i) {
        const lynx_piece_t& pc = in->pieces[i];
        if (pc.slot >= slot_count || pc.len == 0u) {
            return LYNX_BAD_SLICE;
        }
        if (pc.slot_off > slen || pc.len > slen - pc.slot_off) {
            return LYNX_BAD_SLICE;
        }
        if (pc.buffer != LYNX_ZERO) {
            if (pc.buffer >= in->count) {
                return LYNX_BAD_SLICE;
            }
            const lynx_ro_t& b = in->buffers[pc.buffer];
            if (pc.buffer_off > static_cast<uint64_t>(b.bytes) ||
                pc.len > static_cast<uint64_t>(b.bytes) - pc.buffer_off ||
                b.data == nullptr) {
                return LYNX_BAD_SLICE;
            }
        }
    }

    bool sorted = true;
    for (std::size_t i = 1u; i < pc_cnt; ++i) {
        const lynx_piece_t& prev = in->pieces[i - 1u];
        const lynx_piece_t& cur  = in->pieces[i];
        if (cur.slot < prev.slot ||
            (cur.slot == prev.slot && cur.slot_off < prev.slot_off + prev.len)) {
            sorted = false;
            break;
        }
    }

    std::size_t matched_total = 0u;
    std::size_t scan_k = 0u;
    for (std::size_t s = 0u; s < slot_count; ++s) {
        const bool opt_null = (is_erased != nullptr && is_erased[s] != 0u);
        uint64_t cursor = 0u;
        std::size_t cnt = 0u;
        std::size_t first_idx = SIZE_MAX;

        if (sorted) {
            first_idx = scan_k;
            while (scan_k < pc_cnt && in->pieces[scan_k].slot == s) {
                const lynx_piece_t& pc = in->pieces[scan_k];
                if (pc.slot_off != cursor || pc.len > slen - cursor) {
                    return LYNX_BAD_SLICE;
                }
                cursor += pc.len;
                ++cnt;
                ++scan_k;
            }
        } else {
            while (cursor < slen) {
                std::size_t found = SIZE_MAX;
                for (std::size_t k = 0u; k < pc_cnt; ++k) {
                    const lynx_piece_t& pc = in->pieces[k];
                    if (pc.slot == s && pc.slot_off == cursor) {
                        if (found != SIZE_MAX) {
                            return LYNX_BAD_SLICE;
                        }
                        found = k;
                    }
                }
                if (found == SIZE_MAX) {
                    break;
                }
                const lynx_piece_t& pc = in->pieces[found];
                if (pc.len > slen - cursor) {
                    return LYNX_BAD_SLICE;
                }
                cursor += pc.len;
                ++cnt;
            }
        }

        if (cnt == 0u && !opt_null) {
            return LYNX_BAD_SLICE;
        }
        if (cnt > 0u && cursor != slen) {
            return LYNX_BAD_SLICE;
        }
        matched_total += cnt;

        uint8_t* dst_buf = bump_alloc(arena, shard_bytes);
        if (dst_buf == nullptr) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
        if (cnt == 0u) {
            std::memset(dst_buf, 0, shard_bytes);
        } else if (sorted) {
            for (std::size_t k = first_idx; k < first_idx + cnt; ++k) {
                const lynx_piece_t& pc = in->pieces[k];
                uint8_t* dst = dst_buf + static_cast<std::size_t>(pc.slot_off);
                const std::size_t plen = static_cast<std::size_t>(pc.len);
                if (pc.buffer == LYNX_ZERO) {
                    std::memset(dst, 0, plen);
                } else {
                    const uint8_t* src = static_cast<const uint8_t*>(in->buffers[pc.buffer].data) +
                                         static_cast<std::size_t>(pc.buffer_off);
                    std::memcpy(dst, src, plen);
                }
            }
        } else {
            for (std::size_t k = 0u; k < pc_cnt; ++k) {
                const lynx_piece_t& pc = in->pieces[k];
                if (pc.slot != s) {
                    continue;
                }
                uint8_t* dst = dst_buf + static_cast<std::size_t>(pc.slot_off);
                const std::size_t plen = static_cast<std::size_t>(pc.len);
                if (pc.buffer == LYNX_ZERO) {
                    std::memset(dst, 0, plen);
                } else {
                    const uint8_t* src = static_cast<const uint8_t*>(in->buffers[pc.buffer].data) +
                                         static_cast<std::size_t>(pc.buffer_off);
                    std::memcpy(dst, src, plen);
                }
            }
        }
        staged_ptrs[s] = dst_buf;
        slot_staged[s] = 1u;
    }

    if (matched_total != pc_cnt) {
        return LYNX_BAD_SLICE;
    }
    return LYNX_SUCCESS;
}

/*
 * Prepare output view `out` for `slot_count` contiguous shards of `shard_bytes`:
 *   - Validates exact complete non-overlapping coverage of `[0, shard_bytes)` per slot.
 *   - Sets `out_ptrs[s]` to direct caller pointer when 1:1 or 1-piece AND `!force_stage`,
 *     otherwise allocates a 64B-aligned staged buffer in `arena` and marks `slot_staged[s] = 1`.
 *   - If `preload_from_caller` is true (in-place `lynx_correct` with segmented pieces),
 *     gathers existing caller bytes into staged buffers.
 */
LynxResult prepare_outputs(
    const lynx_out_t* out,
    std::size_t       slot_count,
    std::size_t       shard_bytes,
    bool              force_stage,
    bool              preload_from_caller,
    BumpArena&        arena,
    uint8_t**         out_ptrs,
    uint8_t*          slot_staged) noexcept {
    if (out->flags != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (out->pieces == nullptr) {
        if (out->count != slot_count) {
            return LYNX_INVALID_ARGUMENT;
        }
        for (std::size_t s = 0u; s < slot_count; ++s) {
            const lynx_rw_t& b = out->buffers[s];
            if (b.bytes != shard_bytes) {
                return LYNX_INVALID_SIZE;
            }
            if (b.bytes > 0u && b.data == nullptr) {
                return LYNX_INVALID_ARGUMENT;
            }
            if (force_stage) {
                uint8_t* st = bump_alloc(arena, shard_bytes);
                if (st == nullptr) {
                    return LYNX_WORKSPACE_TOO_SMALL;
                }
                if (preload_from_caller) {
                    std::memcpy(st, b.data, shard_bytes);
                }
                out_ptrs[s]    = st;
                slot_staged[s] = 1u;
            } else {
                out_ptrs[s]    = static_cast<uint8_t*>(b.data);
                slot_staged[s] = 0u;
            }
        }
        return LYNX_SUCCESS;
    }

    const std::size_t pc_cnt = out->piece_count;
    const uint64_t slen = static_cast<uint64_t>(shard_bytes);
    for (std::size_t i = 0u; i < pc_cnt; ++i) {
        const lynx_piece_t& pc = out->pieces[i];
        if (pc.slot >= slot_count || pc.buffer == LYNX_ZERO || pc.buffer >= out->count || pc.len == 0u) {
            return LYNX_BAD_SLICE;
        }
        if (pc.slot_off > slen || pc.len > slen - pc.slot_off) {
            return LYNX_BAD_SLICE;
        }
        const lynx_rw_t& b = out->buffers[pc.buffer];
        if (pc.buffer_off > static_cast<uint64_t>(b.bytes) ||
            pc.len > static_cast<uint64_t>(b.bytes) - pc.buffer_off ||
            b.data == nullptr) {
            return LYNX_BAD_SLICE;
        }
    }

    bool sorted = true;
    for (std::size_t i = 1u; i < pc_cnt; ++i) {
        const lynx_piece_t& prev = out->pieces[i - 1u];
        const lynx_piece_t& cur  = out->pieces[i];
        if (cur.slot < prev.slot ||
            (cur.slot == prev.slot && cur.slot_off < prev.slot_off + prev.len)) {
            sorted = false;
            break;
        }
    }

    std::size_t matched_total = 0u;
    std::size_t scan_k = 0u;
    for (std::size_t s = 0u; s < slot_count; ++s) {
        uint64_t cursor = 0u;
        std::size_t cnt = 0u;
        std::size_t first_idx = SIZE_MAX;

        if (sorted) {
            first_idx = scan_k;
            while (scan_k < pc_cnt && out->pieces[scan_k].slot == s) {
                const lynx_piece_t& pc = out->pieces[scan_k];
                if (pc.slot_off != cursor || pc.len > slen - cursor) {
                    return LYNX_BAD_SLICE;
                }
                cursor += pc.len;
                ++cnt;
                ++scan_k;
            }
        } else {
            while (cursor < slen) {
                std::size_t found = SIZE_MAX;
                for (std::size_t k = 0u; k < pc_cnt; ++k) {
                    const lynx_piece_t& pc = out->pieces[k];
                    if (pc.slot == s && pc.slot_off == cursor) {
                        if (found != SIZE_MAX) {
                            return LYNX_BAD_SLICE;
                        }
                        found = k;
                    }
                }
                if (found == SIZE_MAX) {
                    return LYNX_BAD_SLICE;
                }
                const lynx_piece_t& pc = out->pieces[found];
                if (pc.len > slen - cursor) {
                    return LYNX_BAD_SLICE;
                }
                if (cnt == 0u) {
                    first_idx = found;
                }
                cursor += pc.len;
                ++cnt;
            }
        }

        if (cursor != slen || cnt == 0u) {
            return LYNX_BAD_SLICE;
        }
        matched_total += cnt;

        if (!force_stage && cnt == 1u) {
            const lynx_piece_t& pc = out->pieces[first_idx];
            out_ptrs[s] = static_cast<uint8_t*>(out->buffers[pc.buffer].data) +
                          static_cast<std::size_t>(pc.buffer_off);
            slot_staged[s] = 0u;
        } else {
            uint8_t* st = bump_alloc(arena, shard_bytes);
            if (st == nullptr) {
                return LYNX_WORKSPACE_TOO_SMALL;
            }
            if (preload_from_caller) {
                for (std::size_t k = 0u; k < pc_cnt; ++k) {
                    const lynx_piece_t& pc = out->pieces[k];
                    if (pc.slot != s) {
                        continue;
                    }
                    const uint8_t* src = static_cast<const uint8_t*>(out->buffers[pc.buffer].data) +
                                         static_cast<std::size_t>(pc.buffer_off);
                    std::memcpy(st + static_cast<std::size_t>(pc.slot_off), src,
                                static_cast<std::size_t>(pc.len));
                }
            }
            out_ptrs[s]    = st;
            slot_staged[s] = 1u;
        }
    }

    if (matched_total != pc_cnt) {
        return LYNX_BAD_SLICE;
    }
    return LYNX_SUCCESS;
}

void scatter_outputs(
    const lynx_out_t* out,
    std::size_t       slot_count,
    std::size_t       shard_bytes,
    uint8_t* const*   staged_ptrs,
    const uint8_t*    slot_staged,
    const lynx_mask_t* only_mask) noexcept {
    if (out->pieces == nullptr) {
        for (std::size_t s = 0u; s < slot_count; ++s) {
            if (slot_staged[s] == 0u) {
                continue;
            }
            if (only_mask != nullptr && !mask_test(*only_mask, static_cast<uint32_t>(s))) {
                continue;
            }
            if (out->buffers[s].data != staged_ptrs[s]) {
                std::memcpy(out->buffers[s].data, staged_ptrs[s], shard_bytes);
            }
        }
        return;
    }
    for (std::size_t k = 0u; k < out->piece_count; ++k) {
        const lynx_piece_t& pc = out->pieces[k];
        if (slot_staged[pc.slot] == 0u) {
            continue;
        }
        if (only_mask != nullptr && !mask_test(*only_mask, pc.slot)) {
            continue;
        }
        uint8_t* dst = static_cast<uint8_t*>(out->buffers[pc.buffer].data) +
                       static_cast<std::size_t>(pc.buffer_off);
        const uint8_t* src = staged_ptrs[pc.slot] + static_cast<std::size_t>(pc.slot_off);
        std::memcpy(dst, src, static_cast<std::size_t>(pc.len));
    }
}

/* ========================================================================== */
/* Schedule Storage Sizing & Canonical Recipe / Binding Hashing               */
/* ========================================================================== */

bool calc_io_plan_storage_bytes(
    std::size_t  region_count,
    std::size_t  exact_count,
    std::size_t  source_count,
    std::size_t  map_count,
    std::size_t  output_count,
    std::size_t  extra_engine_bytes,
    std::size_t* out_bytes) noexcept {
    std::size_t hdr_a = 0u;
    std::size_t reg_raw = 0u, reg_a = 0u;
    std::size_t ex_raw = 0u, ex_a = 0u;
    std::size_t src_raw = 0u, src_a = 0u;
    std::size_t map_raw = 0u, map_a = 0u;
    std::size_t out_raw = 0u, out_a = 0u;
    std::size_t eng_a = 0u;
    if (!checked_align64_sz(sizeof(lynx_io_plan_t), &hdr_a) ||
        !checked_mul_sz(region_count, sizeof(lynx_region_t), &reg_raw) ||
        !checked_align64_sz(reg_raw, &reg_a) ||
        !checked_mul_sz(exact_count, sizeof(lynx_range_t), &ex_raw) ||
        !checked_align64_sz(ex_raw, &ex_a) ||
        !checked_mul_sz(source_count, sizeof(lynx_source_t), &src_raw) ||
        !checked_align64_sz(src_raw, &src_a) ||
        !checked_mul_sz(map_count, sizeof(lynx_piece_t), &map_raw) ||
        !checked_align64_sz(map_raw, &map_a) ||
        !checked_mul_sz(output_count, sizeof(lynx_range_t), &out_raw) ||
        !checked_align64_sz(out_raw, &out_a) ||
        !checked_align64_sz(extra_engine_bytes, &eng_a)) {
        return false;
    }
    std::size_t total = hdr_a;
    if (!checked_add_sz(total, reg_a, &total) ||
        !checked_add_sz(total, ex_a, &total) ||
        !checked_add_sz(total, src_a, &total) ||
        !checked_add_sz(total, map_a, &total) ||
        !checked_add_sz(total, out_a, &total) ||
        !checked_add_sz(total, eng_a, &total)) {
        return false;
    }
    *out_bytes = total;
    return true;
}

void compute_recipe_hash(
    const lynx_hash_t&  wire_hash,
    LynxOperation       op,
    LynxRepairMode      method,
    uint32_t            flags,
    uint32_t            trust,
    LynxRoute           route,
    const uint32_t*     repair_erased,
    uint32_t            repair_erased_count,
    const lynx_range_t* exact,
    std::size_t         exact_count,
    const lynx_range_t* outputs,
    std::size_t         output_count,
    lynx_hash_t*        out_hash) noexcept {
    lynx_internal::integrity::Sha256Ctx ctx;
    lynx_internal::integrity::sha256_init(&ctx);
    static constexpr char kDomain[15] = "LYNX-RECIPE-V1";
    lynx_internal::integrity::sha256_update(&ctx, kDomain, sizeof(kDomain));
    lynx_internal::integrity::sha256_update(&ctx, wire_hash.bytes, LYNX_HASH_BYTES);
    sha_u32(&ctx, op);
    sha_u32(&ctx, method);
    sha_u32(&ctx, flags);
    sha_u32(&ctx, trust);
    sha_u32(&ctx, route);
    sha_u32(&ctx, repair_erased_count);
    for (uint32_t i = 0u; i < repair_erased_count; ++i) {
        sha_u32(&ctx, repair_erased[i]);
    }
    sha_u64(&ctx, static_cast<uint64_t>(exact_count));
    for (std::size_t i = 0u; i < exact_count; ++i) {
        sha_u32(&ctx, exact[i].node);
        sha_u32(&ctx, exact[i].role);
        sha_u64(&ctx, exact[i].off);
        sha_u64(&ctx, exact[i].len);
    }
    sha_u64(&ctx, static_cast<uint64_t>(output_count));
    for (std::size_t i = 0u; i < output_count; ++i) {
        sha_u32(&ctx, outputs[i].node);
        sha_u32(&ctx, outputs[i].role);
        sha_u64(&ctx, outputs[i].off);
        sha_u64(&ctx, outputs[i].len);
    }
    lynx_internal::integrity::sha256_final(&ctx, out_hash->bytes);
}

void compute_binding_hash(
    const lynx_hash_t&   recipe_hash,
    const lynx_region_t* regions,
    std::size_t          region_count,
    const lynx_source_t* sources,
    std::size_t          source_count,
    const lynx_piece_t*  map,
    std::size_t          map_count,
    lynx_hash_t*         out_hash) noexcept {
    lynx_internal::integrity::Sha256Ctx ctx;
    lynx_internal::integrity::sha256_init(&ctx);
    static constexpr char kDomain[16] = "LYNX-BINDING-V1";
    lynx_internal::integrity::sha256_update(&ctx, kDomain, sizeof(kDomain));
    lynx_internal::integrity::sha256_update(&ctx, recipe_hash.bytes, LYNX_HASH_BYTES);
    sha_u64(&ctx, static_cast<uint64_t>(region_count));
    for (std::size_t i = 0u; i < region_count; ++i) {
        sha_u32(&ctx, regions[i].node);
        sha_u32(&ctx, regions[i].device);
        sha_u32(&ctx, regions[i].offset_align);
        sha_u32(&ctx, regions[i].mem_align);
        sha_u64(&ctx, regions[i].node_off);
        sha_u64(&ctx, regions[i].len);
        sha_u64(&ctx, regions[i].base);
        sha_u64(&ctx, regions[i].lo);
        sha_u64(&ctx, regions[i].hi);
        sha_u64(&ctx, regions[i].max_transfer);
    }
    sha_u64(&ctx, static_cast<uint64_t>(source_count));
    for (std::size_t i = 0u; i < source_count; ++i) {
        sha_u32(&ctx, sources[i].kind);
        sha_u32(&ctx, sources[i].node);
        sha_u32(&ctx, sources[i].region);
        sha_u32(&ctx, sources[i].mem_align);
        sha_u64(&ctx, sources[i].off);
        sha_u64(&ctx, sources[i].len);
    }
    sha_u64(&ctx, static_cast<uint64_t>(map_count));
    for (std::size_t i = 0u; i < map_count; ++i) {
        sha_u32(&ctx, map[i].slot);
        sha_u32(&ctx, map[i].buffer);
        sha_u64(&ctx, map[i].slot_off);
        sha_u64(&ctx, map[i].buffer_off);
        sha_u64(&ctx, map[i].len);
    }
    lynx_internal::integrity::sha256_final(&ctx, out_hash->bytes);
}

bool is_pow2_u64(uint64_t v) noexcept {
    return (v != 0u) && ((v & (v - UINT64_C(1))) == 0u);
}

/* Compute worst-case (max_exact, max_sources, max_map) bounds for repair/rebind. */
LynxResult compute_coalesce_bounds(
    const LynxPlan*         plan,
    std::size_t             max_raw_ranges,
    const lynx_io_limits_t* limits,
    std::size_t*            out_max_exact,
    std::size_t*            out_max_sources,
    std::size_t*            out_max_map) noexcept {
    const std::size_t n_sz = static_cast<std::size_t>(plan->n);
    const std::size_t res_cnt = (limits != nullptr) ? limits->resident_count : 0u;
    const std::size_t reg_cnt = (limits != nullptr) ? limits->region_count : 0u;

    const bool is_exact_policy = (limits != nullptr && limits->policy == LYNX_IO_EXACT);
    const uint64_t sector_align = (limits != nullptr && limits->sector_bytes > 0u)
                                      ? static_cast<uint64_t>(limits->sector_bytes)
                                      : static_cast<uint64_t>(lynx_internal::io::kDefaultSectorBytes);
    const uint64_t def_align = is_exact_policy ? UINT64_C(1) : sector_align;
    const uint64_t global_mt = (limits != nullptr) ? limits->max_transfer : 0u;

    uint64_t max_align = is_pow2_u64(def_align) ? def_align : UINT64_C(1);
    uint64_t min_chunk = 0u;
    if (global_mt > 0u) {
        const uint64_t g_chunk = is_pow2_u64(def_align)
                                     ? (global_mt & ~(def_align - UINT64_C(1)))
                                     : global_mt;
        min_chunk = (g_chunk > 0u) ? g_chunk : def_align;
    }

    if (limits != nullptr) {
        for (std::size_t i = 0u; i < reg_cnt; ++i) {
            const uint64_t rg_off_align = (limits->regions[i].offset_align > 0u)
                                              ? static_cast<uint64_t>(limits->regions[i].offset_align)
                                              : UINT64_C(1);
            const uint64_t ralign = (rg_off_align > def_align) ? rg_off_align : def_align;
            if (is_pow2_u64(ralign) && ralign > max_align) {
                max_align = ralign;
            }
            const uint64_t rmt_raw = limits->regions[i].max_transfer;
            uint64_t eff_rmt = global_mt;
            if (rmt_raw > 0u && (eff_rmt == 0u || rmt_raw < eff_rmt)) {
                eff_rmt = rmt_raw;
            }
            if (eff_rmt > 0u) {
                const uint64_t r_chunk = is_pow2_u64(ralign)
                                             ? (eff_rmt & ~(ralign - UINT64_C(1)))
                                             : eff_rmt;
                const uint64_t c = (r_chunk > 0u) ? r_chunk : ralign;
                if (min_chunk == 0u || c < min_chunk) {
                    min_chunk = c;
                }
            }
        }
    }

    std::size_t base_splits = 0u;
    if (!checked_add_sz(max_raw_ranges, n_sz, &base_splits) ||
        !checked_add_sz(base_splits, reg_cnt, &base_splits)) {
        return LYNX_OVERFLOW;
    }
    if (min_chunk > 0u) {
        uint64_t aligned_shard = plan->shard_bytes;
        if (max_align > UINT64_C(1)) {
            if (aligned_shard > UINT64_MAX - (max_align - UINT64_C(1))) {
                return LYNX_OVERFLOW;
            }
            aligned_shard = (aligned_shard + (max_align - UINT64_C(1))) & ~(max_align - UINT64_C(1));
        }
        const uint64_t per_shard = (aligned_shard - UINT64_C(1)) / min_chunk + UINT64_C(1);
        if (per_shard > UINT64_MAX / static_cast<uint64_t>(plan->n)) {
            return LYNX_OVERFLOW;
        }
        const uint64_t split_est = per_shard * static_cast<uint64_t>(plan->n);
        uint64_t total_est = 0u;
        if (!checked_add_u64(split_est, static_cast<uint64_t>(base_splits), &total_est) ||
            total_est > static_cast<uint64_t>(SIZE_MAX)) {
            return LYNX_OVERFLOW;
        }
        base_splits = static_cast<std::size_t>(total_est);
    }

    std::size_t two_res = 0u;
    std::size_t max_src = 0u;
    std::size_t max_map = 0u;
    if (!checked_mul_sz(res_cnt, 2u, &two_res) ||
        !checked_add_sz(base_splits, two_res, &max_src) ||
        !checked_add_sz(max_src, n_sz, &max_src) ||
        !checked_add_sz(max_raw_ranges, max_src, &max_map) ||
        !checked_add_sz(max_map, two_res, &max_map)) {
        return LYNX_OVERFLOW;
    }

    *out_max_exact   = max_raw_ranges;
    *out_max_sources = max_src;
    *out_max_map     = max_map;
    return LYNX_SUCCESS;
}

std::size_t clay_max_raw_ranges(const lynx_clay::ClayGeometry& g) noexcept {
    if (g.profile == LYNX_CLAY_SHARED16) {
        return static_cast<std::size_t>(g.n_real) * 16u;
    }
    const std::size_t per_h = static_cast<std::size_t>(g.alpha / g.r);
    return (per_h > 0u) ? (static_cast<std::size_t>(g.n_real) * per_h)
                        : static_cast<std::size_t>(g.n_real);
}

/* Pack finalized schedule into caller's 64B-aligned `build->storage` arena. */
LynxResult materialize_io_plan(
    const LynxPlan*                           plan,
    LynxRepairMode                            resolved_method,
    uint32_t                                  request_flags,
    uint32_t                                  trust,
    uint32_t                                  leaf_bytes,
    LynxRoute                                 route,
    const uint32_t*                           repair_erased,
    uint32_t                                  repair_erased_count,
    const uint32_t*                           wanted_nodes,
    uint32_t                                  wanted_count,
    const lynx_region_t*                      regions,
    std::size_t                               region_count,
    const lynx_internal::io::CoalesceOutputs& co,
    const lynx_hash_t*                        reuse_recipe_hash,
    lynx_build_t*                             build,
    std::size_t                               exact_storage_bytes,
    std::size_t                               bound_scratch_bytes,
    uint32_t                                  provenance_tag = 0u) noexcept {
    BumpArena st_arena = make_bump_arena(build->storage.data, build->storage.bytes);
    void* hdr_raw = bump_alloc_zero(st_arena, sizeof(lynx_io_plan_t));
    if (hdr_raw == nullptr) {
        return LYNX_STORAGE_TOO_SMALL;
    }
    auto* sched = static_cast<lynx_io_plan_t*>(hdr_raw);
    /* Copy caller/scratch-backed node lists into `sched` BEFORE touching `build->scratch`. */
    sched->repair_erased_count = repair_erased_count;
    sched->wanted_count        = wanted_count;
    sched->reserved0           = provenance_tag;
    for (uint32_t i = 0u; i < repair_erased_count; ++i) {
        sched->repair_erased[i] = repair_erased[i];
    }
    for (uint32_t i = 0u; i < wanted_count; ++i) {
        sched->wanted_nodes[i] = wanted_nodes[i];
    }
    repair_erased = nullptr;
    wanted_nodes  = nullptr;

    lynx_region_t* dst_regions = nullptr;
    if (region_count > 0u) {
        void* raw = bump_alloc(st_arena, region_count * sizeof(lynx_region_t));
        if (raw == nullptr) {
            return LYNX_STORAGE_TOO_SMALL;
        }
        dst_regions = static_cast<lynx_region_t*>(
            std::memcpy(raw, regions, region_count * sizeof(lynx_region_t)));
    }

    lynx_range_t* dst_exact = nullptr;
    if (co.exact_count > 0u) {
        void* raw = bump_alloc(st_arena, co.exact_count * sizeof(lynx_range_t));
        if (raw == nullptr) {
            return LYNX_STORAGE_TOO_SMALL;
        }
        dst_exact = static_cast<lynx_range_t*>(
            std::memcpy(raw, co.exact, co.exact_count * sizeof(lynx_range_t)));
    }

    lynx_source_t* dst_sources = nullptr;
    if (co.source_count > 0u) {
        void* raw = bump_alloc(st_arena, co.source_count * sizeof(lynx_source_t));
        if (raw == nullptr) {
            return LYNX_STORAGE_TOO_SMALL;
        }
        dst_sources = static_cast<lynx_source_t*>(
            std::memcpy(raw, co.sources, co.source_count * sizeof(lynx_source_t)));
    }

    lynx_piece_t* dst_map = nullptr;
    if (co.map_count > 0u) {
        void* raw = bump_alloc(st_arena, co.map_count * sizeof(lynx_piece_t));
        if (raw == nullptr) {
            return LYNX_STORAGE_TOO_SMALL;
        }
        dst_map = static_cast<lynx_piece_t*>(
            std::memcpy(raw, co.map, co.map_count * sizeof(lynx_piece_t)));
    }

    auto* dst_outputs = static_cast<lynx_range_t*>(
        bump_alloc_zero(st_arena, static_cast<std::size_t>(wanted_count) * sizeof(lynx_range_t)));
    if (dst_outputs == nullptr) {
        return LYNX_STORAGE_TOO_SMALL;
    }
    for (uint32_t i = 0u; i < wanted_count; ++i) {
        dst_outputs[i].node = sched->wanted_nodes[i];
        dst_outputs[i].role = LYNX_STORED;
        dst_outputs[i].off  = 0u;
        dst_outputs[i].len  = plan->shard_bytes;
    }

    void* dst_eng_prep = nullptr;
    std::size_t dst_eng_prep_bytes = 0u;
    if (lynx_clay_r6::is_clay_r6_profile(static_cast<LynxProfile>(plan->profile))) {
        dst_eng_prep_bytes = lynx_clay_r6::clay_r6_engine_prepared_io_plan_bytes(
            &as_clay_r6_plan(plan)->engine, repair_erased_count);
        if (dst_eng_prep_bytes == 0u) {
            return LYNX_OVERFLOW;
        }
        dst_eng_prep = bump_alloc_zero(st_arena, dst_eng_prep_bytes);
        if (dst_eng_prep == nullptr) {
            return LYNX_STORAGE_TOO_SMALL;
        }
        lynx_internal::io::CoalesceOutputs dst_co{};
        dst_co.exact        = dst_exact;
        dst_co.exact_cap    = co.exact_count;
        dst_co.exact_count  = co.exact_count;
        dst_co.sources      = dst_sources;
        dst_co.sources_cap  = co.source_count;
        dst_co.source_count = co.source_count;
        dst_co.map          = dst_map;
        dst_co.map_cap      = co.map_count;
        dst_co.map_count    = co.map_count;
        dst_co.stats        = co.stats;
        /* `co` and node lists have already been copied into `st_arena`; `build->scratch` is 100% free! */
        const LynxResult prc = lynx_clay_r6::clay_r6_engine_prepare_io_plan(
            &as_clay_r6_plan(plan)->engine,
            sched->repair_erased,
            repair_erased_count,
            &dst_co,
            build->scratch.data,
            build->scratch.bytes,
            dst_eng_prep,
            dst_eng_prep_bytes);
        if (prc != LYNX_SUCCESS) {
            return prc;
        }
    } else if (plan->family == LYNX_CODE_CLAY) {
        dst_eng_prep_bytes = lynx_clay::clay_engine_prepared_io_plan_bytes(
            &as_clay_plan(plan)->engine, repair_erased_count);
        if (dst_eng_prep_bytes > 0u) {
            dst_eng_prep = bump_alloc_zero(st_arena, dst_eng_prep_bytes);
            if (dst_eng_prep == nullptr) {
                return LYNX_STORAGE_TOO_SMALL;
            }
            lynx_internal::io::CoalesceOutputs dst_co{};
            dst_co.exact        = dst_exact;
            dst_co.exact_cap    = co.exact_count;
            dst_co.exact_count  = co.exact_count;
            dst_co.sources      = dst_sources;
            dst_co.sources_cap  = co.source_count;
            dst_co.source_count = co.source_count;
            dst_co.map          = dst_map;
            dst_co.map_cap      = co.map_count;
            dst_co.map_count    = co.map_count;
            dst_co.stats        = co.stats;
            const LynxResult prc = lynx_clay::clay_engine_prepare_io_plan(
                &as_clay_plan(plan)->engine,
                sched->repair_erased,
                repair_erased_count,
                static_cast<std::size_t>(plan->subpacket_bytes),
                &dst_co,
                dst_eng_prep,
                dst_eng_prep_bytes);
            if (prc != LYNX_SUCCESS) {
                return prc;
            }
        }
    } else if (plan->family == LYNX_CODE_LRC) {
        dst_eng_prep_bytes = lrc_prepared_io_plan_bytes();
        if (dst_eng_prep_bytes == 0u) {
            return LYNX_OVERFLOW;
        }
        dst_eng_prep = bump_alloc(st_arena, dst_eng_prep_bytes);
        if (dst_eng_prep == nullptr) {
            return LYNX_STORAGE_TOO_SMALL;
        }
        lynx_internal::io::CoalesceOutputs dst_co{};
        dst_co.exact        = dst_exact;
        dst_co.exact_cap    = co.exact_count;
        dst_co.exact_count  = co.exact_count;
        dst_co.sources      = dst_sources;
        dst_co.sources_cap  = co.source_count;
        dst_co.source_count = co.source_count;
        dst_co.map          = dst_map;
        dst_co.map_cap      = co.map_count;
        dst_co.map_count    = co.map_count;
        dst_co.stats        = co.stats;
        build_lrc_prepared_io_plan(
            as_lrc_plan(plan), sched->repair_erased, repair_erased_count, &dst_co, dst_eng_prep);
    }

    sched->magic                 = kLynxIoPlanMagic;
    sched->engine_prepared       = dst_eng_prep;
    sched->engine_prepared_bytes = dst_eng_prep_bytes;
    sched->family              = plan->family;
    sched->profile             = plan->profile;
    sched->n                   = plan->n;
    sched->shard_bytes         = plan->shard_bytes;
    sched->subpacket_bytes     = plan->subpacket_bytes;
    sched->request_flags       = request_flags;
    sched->total_storage_bytes = exact_storage_bytes;

    lynx_io_info_t& info = sched->info;
    info.struct_size        = static_cast<uint32_t>(sizeof(lynx_io_info_t));
    info.op                 = LYNX_OP_REPAIR;
    info.method             = resolved_method;
    info.flags              = request_flags;
    info.helper_count       = co.stats.helper_count;
    info.read_count         = co.stats.read_count;
    info.helpers            = co.stats.helpers;
    info.logical_bytes      = co.stats.logical_bytes;
    info.cached_bytes       = co.stats.cached_bytes;
    info.physical_bytes     = co.stats.physical_bytes;
    info.overread_bytes     = co.stats.overread_bytes;
    if (wanted_count > 0u &&
        static_cast<uint64_t>(wanted_count) > UINT64_MAX / plan->shard_bytes) {
        return LYNX_OVERFLOW;
    }
    info.output_bytes       = static_cast<uint64_t>(wanted_count) * plan->shard_bytes;
    info.network_bytes      = co.stats.logical_bytes;
    info.cross_rack_bytes   = 0u;
    info.root_ingress       = co.stats.logical_bytes;
    info.max_helper_bytes   = co.stats.max_helper_bytes;
    info.max_helper_extents = co.stats.max_helper_extents;
    info.witness_kind       = ((request_flags & LYNX_WITNESS) != 0u && plan_supports_witness(plan))
                                  ? LYNX_UNUSED_ROW
                                  : LYNX_NO_WITNESS;
    info.trust              = trust;
    info.leaf_bytes         = leaf_bytes;
    info.route              = route;
    info.frame              = LYNX_NONE;
    info.regions            = dst_regions;
    info.region_count       = region_count;
    info.exact              = dst_exact;
    info.exact_count        = co.exact_count;
    info.sources            = dst_sources;
    info.source_count       = co.source_count;
    info.map                = dst_map;
    info.map_count          = co.map_count;
    info.outputs            = dst_outputs;
    info.output_count       = wanted_count;
    info.wire_hash          = plan->info.wire_hash;

    if (reuse_recipe_hash != nullptr) {
        info.recipe_hash = *reuse_recipe_hash;
    } else {
        compute_recipe_hash(
            plan->info.wire_hash, LYNX_OP_REPAIR, resolved_method, request_flags,
            trust, route, sched->repair_erased, repair_erased_count,
            dst_exact, co.exact_count, dst_outputs, wanted_count, &info.recipe_hash);
    }
    compute_binding_hash(
        info.recipe_hash, dst_regions, region_count,
        dst_sources, co.source_count, dst_map, co.map_count, &info.binding_hash);

    build->storage_bytes = exact_storage_bytes;
    build->scratch_bytes = bound_scratch_bytes;
    build->plan          = sched;
    return LYNX_SUCCESS;
}

/* ========================================================================== */
/* Clay VTC Parity Callback for lynx_correct()                                */
/* ========================================================================== */

struct ClayR6ApiParityCtx {
    const lynx_clay_r6::ClayR6EnginePlan* engine;
    const lynx_exec_t*                    exec;
    void*                                 verify_ws;
    std::size_t                           verify_ws_bytes;
};

LynxResult clay_r6_api_parity_verify_cb(
    const void*      ctx,
    std::size_t      ctx_bytes,
    const lynx_ro_t* staged_shards,
    std::size_t      k,
    std::size_t      n,
    std::size_t      shard_bytes) noexcept {
    if (ctx == nullptr || ctx_bytes != sizeof(ClayR6ApiParityCtx) || staged_shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const auto* pctx = static_cast<const ClayR6ApiParityCtx*>(ctx);
    if (k != static_cast<std::size_t>(pctx->engine->k) ||
        n != static_cast<std::size_t>(pctx->engine->n) ||
        shard_bytes != static_cast<std::size_t>(pctx->engine->shard_bytes)) {
        return LYNX_INVALID_SIZE;
    }
    const uint8_t* ptrs[lynx_clay_r6::kClayR6MaxN];
    for (std::size_t i = 0u; i < n; ++i) {
        if (staged_shards[i].data == nullptr || staged_shards[i].bytes != shard_bytes) {
            return LYNX_INVALID_ARGUMENT;
        }
        ptrs[i] = static_cast<const uint8_t*>(staged_shards[i].data);
    }
    return lynx_clay_r6::clay_r6_engine_verify_stripe_mt(
        pctx->engine, ptrs, nullptr, pctx->exec, pctx->verify_ws, pctx->verify_ws_bytes);
}

struct ClayApiParityCtx {
    const lynx_clay::ClayEnginePlan* engine;
    std::size_t                      subpacket_bytes;
    const lynx_exec_t*               exec;
    void*                            verify_ws;
    std::size_t                      verify_ws_bytes;
};

LynxResult clay_api_parity_verify_cb(
    const void*      ctx,
    std::size_t      ctx_bytes,
    const lynx_ro_t* staged_shards,
    std::size_t      k,
    std::size_t      n,
    std::size_t      shard_bytes) noexcept {
    if (ctx == nullptr || ctx_bytes != sizeof(ClayApiParityCtx) || staged_shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const auto* pctx = static_cast<const ClayApiParityCtx*>(ctx);
    const lynx_clay::ClayGeometry& g = pctx->engine->base.geom;
    if (k != static_cast<std::size_t>(g.k) ||
        n != static_cast<std::size_t>(g.n_real) ||
        shard_bytes != pctx->subpacket_bytes * static_cast<std::size_t>(g.alpha)) {
        return LYNX_INVALID_SIZE;
    }
    const uint8_t* ptrs[lynx_clay::kClayMaxMotherN];
    for (std::size_t i = 0u; i < n; ++i) {
        if (staged_shards[i].data == nullptr || staged_shards[i].bytes != shard_bytes) {
            return LYNX_INVALID_ARGUMENT;
        }
        ptrs[i] = static_cast<const uint8_t*>(staged_shards[i].data);
    }
    return lynx_clay::clay_engine_verify_stripe_mt(
        pctx->engine, ptrs, pctx->subpacket_bytes, nullptr,
        pctx->exec, pctx->verify_ws, pctx->verify_ws_bytes);
}

/* ========================================================================== */
/* Shared Repair Execution Core (from_slices / private / flat / batch)        */
/* ========================================================================== */

LynxResult execute_repair_core(
    const LynxPlan*       plan,
    const lynx_io_plan_t* schedule,
    const lynx_in_t*      in,
    const lynx_out_t*     out,
    const lynx_exec_t*    exec) noexcept {
    if (plan == nullptr || schedule == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    LynxResult rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_out(out);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;

    rc = check_plan_schedule_match(plan, schedule);
    if (rc != LYNX_SUCCESS) return rc;
    if (schedule->info.op != LYNX_OP_REPAIR) {
        return LYNX_BAD_STATE;
    }
    if (out->flags != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if ((schedule->request_flags & LYNX_WITNESS) != 0u &&
        (!plan_supports_witness(plan) || schedule->repair_erased_count != 1u)) {
        return LYNX_UNSUPPORTED;
    }

    /* Enforce binding_hash freshness for LYNX_SOURCE_SLOTS. */
    if (in->space == LYNX_SOURCE_SLOTS) {
        if (!lynx_internal::integrity::digest_equal_ct(
                in->binding->bytes, schedule->info.binding_hash.bytes)) {
            return LYNX_STALE;
        }
    }

    /* Enforce trust & leaf integrity pre-read checks BEFORE touching payloads. */
    if (schedule->info.trust == LYNX_REQUIRE_LEAVES) {
        if (exec->auth == nullptr || exec->auth->scheme != LYNX_LEAF_SHA256) {
            return LYNX_AUTH_REQUIRED;
        }
    }
    if (exec->auth != nullptr) {
        if (exec->auth->scheme != LYNX_LEAF_SHA256) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (exec->auth->leaves == nullptr ||
            exec->auth->leaf_count != static_cast<std::size_t>(schedule->wanted_count)) {
            return LYNX_INVALID_ARGUMENT;
        }
    }

    rc = preflight_io_overlaps(plan, schedule, in, out, exec, nullptr, 0u, nullptr, 0u);
    if (rc != LYNX_SUCCESS) return rc;

    if (plan->family == LYNX_CODE_LRC && exec->auth == nullptr && exec->diag == nullptr &&
        in->pieces == nullptr && out->pieces == nullptr &&
        schedule->engine_prepared != nullptr &&
        schedule->engine_prepared_bytes >= sizeof(LrcPreparedIoPlan)) {
        const auto* lp2 = static_cast<const LrcPreparedIoPlan*>(schedule->engine_prepared);
        if (out->count == 2u && exec->workers <= 1u &&
            schedule->repair_erased_count == 2u && schedule->wanted_count == 2u &&
            schedule->repair_erased[0] == schedule->wanted_nodes[0] &&
            schedule->repair_erased[1] == schedule->wanted_nodes[1] &&
            lp2->magic == kLrcPreparedIoMagic && lp2->kind == LRC_PREP_LOCAL_XOR_2LOSS &&
            exec->workspace.data != nullptr && exec->workspace.bytes >= as_lrc_plan(plan)->ws_repair) {
            const std::size_t exp_slots = (in->space == LYNX_SOURCE_SLOTS)
                                              ? schedule->info.source_count
                                              : schedule->info.exact_count;
            const std::size_t sb = static_cast<std::size_t>(plan->shard_bytes);
            if (in->count == exp_slots &&
                out->buffers[0].bytes == sb && out->buffers[1].bytes == sb &&
                (sb == 0u || (out->buffers[0].data != nullptr && out->buffers[1].data != nullptr))) {
                const bool src_sp = (in->space == LYNX_SOURCE_SLOTS);
                bool slots_ok = true;
                for (std::size_t i = 0u; i < exp_slots; ++i) {
                    const uint64_t l = src_sp ? schedule->info.sources[i].len : schedule->info.exact[i].len;
                    if (in->buffers[i].bytes != l || (l > 0u && in->buffers[i].data == nullptr)) {
                        slots_ok = false;
                        break;
                    }
                }
                if (slots_ok) {
                    return execute_lrc_prepared_2loss_xor(
                        plan->kt, lp2, in->buffers, exp_slots, src_sp,
                        static_cast<uint8_t*>(out->buffers[0].data),
                        static_cast<uint8_t*>(out->buffers[1].data), sb);
                }
            }
        }
    }
    if (plan->family == LYNX_CODE_LRC && exec->auth == nullptr && exec->diag == nullptr &&
        in->pieces == nullptr && out->pieces == nullptr && out->count == 1u &&
        schedule->repair_erased_count == 1u && schedule->wanted_count == 1u &&
        schedule->repair_erased[0] == schedule->wanted_nodes[0] &&
        schedule->engine_prepared != nullptr &&
        schedule->engine_prepared_bytes >= sizeof(LrcPreparedIoPlan)) {
        const auto* lp = static_cast<const LrcPreparedIoPlan*>(schedule->engine_prepared);
        const std::size_t exp_slots = (in->space == LYNX_SOURCE_SLOTS)
                                          ? schedule->info.source_count
                                          : schedule->info.exact_count;
        const std::size_t sb = static_cast<std::size_t>(plan->shard_bytes);
        const std::size_t need_lrc_ws1 =
            (exec->workers > 1u)
                ? query_lrc_mt_workspace(
                      as_lrc_plan(plan), lynx_internal::lrc::LRC_OP_REPAIR_SUBPKT, sb, exec->workers)
                : as_lrc_plan(plan)->ws_repair;
        if (lp->magic == kLrcPreparedIoMagic &&
            (lp->kind == LRC_PREP_LOCAL_XOR_1LOSS || lp->kind == LRC_PREP_GLOBAL_ROW_1LOSS) &&
            in->count == exp_slots &&
            out->buffers[0].bytes == sb && (sb == 0u || out->buffers[0].data != nullptr) &&
            need_lrc_ws1 > 0u &&
            exec->workspace.data != nullptr && exec->workspace.bytes >= need_lrc_ws1) {
            const bool src_sp = (in->space == LYNX_SOURCE_SLOTS);
            bool slots_ok = true;
            for (std::size_t i = 0u; i < exp_slots; ++i) {
                const uint64_t l = src_sp ? schedule->info.sources[i].len : schedule->info.exact[i].len;
                if (in->buffers[i].bytes != l || (l > 0u && in->buffers[i].data == nullptr)) {
                    slots_ok = false;
                    break;
                }
            }
            if (slots_ok) {
                uint8_t* dst0 = static_cast<uint8_t*>(out->buffers[0].data);
                return execute_lrc_prepared_1loss(
                    plan->kt, lp, in->buffers, exp_slots, src_sp, dst0, sb,
                    exec, exec->workspace.data, exec->workspace.bytes);
            }
        }
    }

    const std::size_t shard_bytes = static_cast<std::size_t>(plan->shard_bytes);
    const std::size_t sub_bytes   = static_cast<std::size_t>(plan->subpacket_bytes);
    const uint32_t    rep_cnt     = schedule->repair_erased_count;
    const uint32_t    want_cnt    = schedule->wanted_count;
    const bool        strict_subset = (want_cnt < rep_cnt);
    const uint32_t    wk          = schedule->info.witness_kind;

    BumpArena arena = make_bump_arena(exec->workspace.data, exec->workspace.bytes);

    /* Materialize input slots (LYNX_SOURCE_SLOTS or LYNX_EXACT_SLOTS). */
    const std::size_t expected_in_slots = (in->space == LYNX_SOURCE_SLOTS)
                                              ? schedule->info.source_count
                                              : schedule->info.exact_count;

    const lynx_ro_t* in_ro = nullptr;
    if (in->pieces == nullptr) {
        if (in->count != expected_in_slots) {
            return record_repair_diag(exec, wk, LYNX_INVALID_ARGUMENT);
        }
        const bool src_sp = (in->space == LYNX_SOURCE_SLOTS);
        for (std::size_t i = 0u; i < expected_in_slots; ++i) {
            const uint64_t l = src_sp ? schedule->info.sources[i].len : schedule->info.exact[i].len;
            if (l > static_cast<uint64_t>(SIZE_MAX)) {
                return record_repair_diag(exec, wk, LYNX_OVERFLOW);
            }
            const lynx_ro_t& b = in->buffers[i];
            if (b.bytes != static_cast<std::size_t>(l)) {
                return record_repair_diag(exec, wk, LYNX_INVALID_SIZE);
            }
            if (b.bytes > 0u && b.data == nullptr) {
                return record_repair_diag(exec, wk, LYNX_INVALID_ARGUMENT);
            }
        }
        in_ro = in->buffers;
    } else {
        std::size_t in_lens_bytes = 0u, in_ro_bytes = 0u;
        if (!checked_mul_sz(expected_in_slots, sizeof(std::size_t), &in_lens_bytes) ||
            !checked_mul_sz(expected_in_slots, sizeof(lynx_ro_t), &in_ro_bytes)) {
            return record_repair_diag(exec, wk, LYNX_OVERFLOW);
        }
        auto* in_lens    = static_cast<std::size_t*>(bump_alloc_pod(arena, in_lens_bytes));
        auto* in_ro_mut  = static_cast<lynx_ro_t*>(bump_alloc_pod(arena, in_ro_bytes));
        if (expected_in_slots > 0u && (in_lens == nullptr || in_ro_mut == nullptr)) {
            return record_repair_diag(exec, wk, LYNX_WORKSPACE_TOO_SMALL);
        }
        for (std::size_t i = 0u; i < expected_in_slots; ++i) {
            const uint64_t l = (in->space == LYNX_SOURCE_SLOTS)
                                   ? schedule->info.sources[i].len
                                   : schedule->info.exact[i].len;
            if (l > static_cast<uint64_t>(SIZE_MAX)) {
                return record_repair_diag(exec, wk, LYNX_OVERFLOW);
            }
            in_lens[i] = static_cast<std::size_t>(l);
        }
        rc = materialize_inputs(in, expected_in_slots, in_lens, nullptr, arena, in_ro_mut);
        if (rc != LYNX_SUCCESS) return record_repair_diag(exec, wk, rc);
        in_ro = in_ro_mut;
    }

    /* Prepare CoalesceOutputs view (schedule's map for SOURCE_SLOTS, identity for EXACT_SLOTS). */
    lynx_internal::io::CoalesceOutputs co_view{};
    co_view.exact        = const_cast<lynx_range_t*>(schedule->info.exact);
    co_view.exact_cap    = schedule->info.exact_count;
    co_view.exact_count  = schedule->info.exact_count;
    bool has_active_prep = false;
    if (schedule->engine_prepared != nullptr && schedule->engine_prepared_bytes >= sizeof(uint32_t)) {
        uint32_t prep_magic = 0u;
        std::memcpy(&prep_magic, schedule->engine_prepared, sizeof(prep_magic));
        if (lynx_clay_r6::is_clay_r6_profile(static_cast<LynxProfile>(plan->profile))) {
            constexpr uint32_t kClayR6PrepMagic = 0x43523649u; /* "CR6I" */
            const std::size_t need_r6 = lynx_clay_r6::clay_r6_engine_prepared_io_plan_bytes(
                &as_clay_r6_plan(plan)->engine, rep_cnt);
            has_active_prep = (prep_magic == kClayR6PrepMagic &&
                               need_r6 > 0u &&
                               schedule->engine_prepared_bytes >= need_r6);
        } else if (plan->family == LYNX_CODE_CLAY) {
            const std::size_t need_clay = lynx_clay::clay_engine_prepared_io_plan_bytes(
                &as_clay_plan(plan)->engine, rep_cnt);
            has_active_prep = (prep_magic == lynx_clay::kClayShared16PrepMagic &&
                               rep_cnt == 1u &&
                               need_clay > 0u &&
                               schedule->engine_prepared_bytes >= need_clay);
        } else if (plan->family == LYNX_CODE_LRC) {
            if (prep_magic == kLrcPreparedIoMagic &&
                schedule->engine_prepared_bytes >= sizeof(LrcPreparedIoPlan)) {
                const auto* lp = static_cast<const LrcPreparedIoPlan*>(schedule->engine_prepared);
                has_active_prep = (lp->kind != LRC_PREP_NONE);
            }
        }
    }
    const void* const valid_engine_prep = has_active_prep ? schedule->engine_prepared : nullptr;
    if (in->space == LYNX_SOURCE_SLOTS) {
        co_view.sources      = const_cast<lynx_source_t*>(schedule->info.sources);
        co_view.sources_cap  = schedule->info.source_count;
        co_view.source_count = schedule->info.source_count;
        co_view.map          = const_cast<lynx_piece_t*>(schedule->info.map);
        co_view.map_cap      = schedule->info.map_count;
        co_view.map_count    = schedule->info.map_count;
    } else if (!has_active_prep) {
        const std::size_t ex_cnt = schedule->info.exact_count;
        std::size_t id_src_bytes = 0u, id_map_bytes = 0u;
        if (!checked_mul_sz(ex_cnt, sizeof(lynx_source_t), &id_src_bytes) ||
            !checked_mul_sz(ex_cnt, sizeof(lynx_piece_t), &id_map_bytes)) {
            return record_repair_diag(exec, wk, LYNX_OVERFLOW);
        }
        auto* id_src = static_cast<lynx_source_t*>(bump_alloc_zero(arena, id_src_bytes));
        auto* id_map = static_cast<lynx_piece_t*>(bump_alloc_zero(arena, id_map_bytes));
        if (ex_cnt > 0u && (id_src == nullptr || id_map == nullptr)) {
            return record_repair_diag(exec, wk, LYNX_WORKSPACE_TOO_SMALL);
        }
        for (std::size_t i = 0u; i < ex_cnt; ++i) {
            id_src[i].kind      = LYNX_RESIDENT;
            id_src[i].node      = schedule->info.exact[i].node;
            id_src[i].region    = LYNX_NONE;
            id_src[i].mem_align = 1u;
            id_src[i].off       = schedule->info.exact[i].off;
            id_src[i].len       = schedule->info.exact[i].len;
            id_map[i].slot       = static_cast<uint32_t>(i);
            id_map[i].buffer     = static_cast<uint32_t>(i);
            id_map[i].slot_off   = 0u;
            id_map[i].buffer_off = 0u;
            id_map[i].len        = schedule->info.exact[i].len;
        }
        co_view.sources      = id_src;
        co_view.sources_cap  = ex_cnt;
        co_view.source_count = ex_cnt;
        co_view.map          = id_map;
        co_view.map_cap      = ex_cnt;
        co_view.map_count    = ex_cnt;
    }

    /* Prepare caller output targets (stage if LRC + auth, or strict_subset + auth, or multi-piece). */
    const bool force_stage_out = (exec->auth != nullptr) &&
                                 (plan->family == LYNX_CODE_LRC || strict_subset);
    auto* want_ptrs = static_cast<uint8_t**>(
        bump_alloc_pod(arena, static_cast<std::size_t>(want_cnt) * sizeof(uint8_t*)));
    auto* want_staged = static_cast<uint8_t*>(
        bump_alloc_pod(arena, static_cast<std::size_t>(want_cnt) * sizeof(uint8_t)));
    auto* decode_dst = static_cast<uint8_t**>(
        bump_alloc_pod(arena, static_cast<std::size_t>(rep_cnt) * sizeof(uint8_t*)));
    if ((want_cnt > 0u && (want_ptrs == nullptr || want_staged == nullptr)) ||
        (rep_cnt > 0u && decode_dst == nullptr)) {
        return record_repair_diag(exec, wk, LYNX_WORKSPACE_TOO_SMALL);
    }
    lynx_range_t* target_ranges = nullptr;
    lynx_ro_t*    staged_ro     = nullptr;
    if (force_stage_out && want_cnt > 0u) {
        target_ranges = static_cast<lynx_range_t*>(
            bump_alloc_pod(arena, static_cast<std::size_t>(want_cnt) * sizeof(lynx_range_t)));
        staged_ro = static_cast<lynx_ro_t*>(
            bump_alloc_pod(arena, static_cast<std::size_t>(want_cnt) * sizeof(lynx_ro_t)));
        if (target_ranges == nullptr || staged_ro == nullptr) {
            return record_repair_diag(exec, wk, LYNX_WORKSPACE_TOO_SMALL);
        }
    }
    rc = prepare_outputs(out, want_cnt, shard_bytes, force_stage_out, false, arena,
                         want_ptrs, want_staged);
    if (rc != LYNX_SUCCESS) return record_repair_diag(exec, wk, rc);

    /* Map repair_erased[0..rep_cnt) -> decode destination pointers. */
    uint32_t wi = 0u;
    for (uint32_t ri = 0u; ri < rep_cnt; ++ri) {
        if (wi < want_cnt && schedule->repair_erased[ri] == schedule->wanted_nodes[wi]) {
            decode_dst[ri] = want_ptrs[wi];
            ++wi;
        } else {
            uint8_t* discard = bump_alloc(arena, shard_bytes);
            if (discard == nullptr) {
                return record_repair_diag(exec, wk, LYNX_WORKSPACE_TOO_SMALL);
            }
            decode_dst[ri] = discard;
        }
    }

    const lynx_integrity_t* engine_target_auth = strict_subset ? nullptr : exec->auth;
    LynxResult run_rc = LYNX_INTERNAL_ERROR;

    if (lynx_clay_r6::is_clay_r6_profile(static_cast<LynxProfile>(plan->profile))) {
        void* sub_ws = nullptr;
        std::size_t sub_ws_bytes = 0u;
        bump_remaining(arena, &sub_ws, &sub_ws_bytes);
        if (sub_ws == nullptr) {
            return record_repair_diag(exec, wk, LYNX_WORKSPACE_TOO_SMALL);
        }
        run_rc = lynx_clay_r6::clay_r6_engine_repair_from_coalesced_mt(
            &as_clay_r6_plan(plan)->engine,
            schedule->repair_erased,
            rep_cnt,
            &co_view,
            in_ro,
            expected_in_slots,
            (in->space == LYNX_SOURCE_SLOTS),
            valid_engine_prep,
            decode_dst,
            engine_target_auth,
            exec,
            sub_ws,
            sub_ws_bytes);
    } else if (plan->family == LYNX_CODE_CLAY) {
        void* sub_ws = nullptr;
        std::size_t sub_ws_bytes = 0u;
        bump_remaining(arena, &sub_ws, &sub_ws_bytes);
        if (sub_ws == nullptr) {
            return record_repair_diag(exec, wk, LYNX_WORKSPACE_TOO_SMALL);
        }
        const bool allow_pair16 =
            (schedule->reserved0 == kClayPair16ProvenanceMagic &&
             plan_supports_clay_pair16(plan) &&
             schedule->info.method == LYNX_PAIR &&
             rep_cnt == 2u &&
             co_view.exact_count == 16u);
        run_rc = lynx_clay::clay_engine_repair_from_coalesced_mt(
            &as_clay_plan(plan)->engine,
            schedule->repair_erased,
            rep_cnt,
            &co_view,
            in_ro,
            expected_in_slots,
            decode_dst,
            sub_bytes,
            nullptr,
            engine_target_auth,
            exec,
            sub_ws,
            sub_ws_bytes,
            (in->space == LYNX_SOURCE_SLOTS),
            valid_engine_prep,
            allow_pair16);
    } else if (plan->family == LYNX_CODE_WIDE) {
        void* sub_ws = nullptr;
        std::size_t sub_ws_bytes = 0u;
        bump_remaining(arena, &sub_ws, &sub_ws_bytes);
        if (sub_ws == nullptr) {
            return record_repair_diag(exec, wk, LYNX_WORKSPACE_TOO_SMALL);
        }
        const bool verify_witness = (schedule->request_flags & LYNX_WITNESS) != 0u;
        run_rc = lynx::cyclic::cyclic_engine_repair_from_sources_mt(
            as_cyclic_plan(plan)->engine,
            schedule->repair_erased,
            rep_cnt,
            &co_view,
            in_ro,
            expected_in_slots,
            decode_dst,
            shard_bytes,
            verify_witness,
            engine_target_auth,
            exec,
            sub_ws,
            sub_ws_bytes);
    } else if (plan->family == LYNX_CODE_LRC && valid_engine_prep != nullptr) {
        const auto* lrc_prep = static_cast<const LrcPreparedIoPlan*>(valid_engine_prep);
        const bool is_src_space = (in->space == LYNX_SOURCE_SLOTS);
        const std::size_t need_lrc_ws =
            (exec->workers > 1u)
                ? query_lrc_mt_workspace(
                      as_lrc_plan(plan), lynx_internal::lrc::LRC_OP_REPAIR_SUBPKT, shard_bytes, exec->workers)
                : as_lrc_plan(plan)->ws_repair;
        if (lrc_prep->kind == LRC_PREP_LOCAL_XOR_2LOSS && rep_cnt == 2u && exec->workers <= 1u) {
            void* sub_ws = nullptr;
            std::size_t sub_ws_bytes = 0u;
            bump_remaining(arena, &sub_ws, &sub_ws_bytes);
            if (sub_ws == nullptr || need_lrc_ws == 0u || sub_ws_bytes < need_lrc_ws) {
                return record_repair_diag(exec, wk, LYNX_WORKSPACE_TOO_SMALL);
            }
            run_rc = execute_lrc_prepared_2loss_xor(
                plan->kt, lrc_prep, in_ro, expected_in_slots, is_src_space,
                decode_dst[0], decode_dst[1], shard_bytes);
            if (run_rc == LYNX_BAD_SLICE) {
                return record_repair_diag(exec, wk, LYNX_BAD_SLICE);
            }
        } else if (lrc_prep->kind == LRC_PREP_LOCAL_XOR_1LOSS ||
                   lrc_prep->kind == LRC_PREP_GLOBAL_ROW_1LOSS) {
            void* sub_ws = nullptr;
            std::size_t sub_ws_bytes = 0u;
            bump_remaining(arena, &sub_ws, &sub_ws_bytes);
            if (sub_ws == nullptr || need_lrc_ws == 0u || sub_ws_bytes < need_lrc_ws) {
                return record_repair_diag(exec, wk, LYNX_WORKSPACE_TOO_SMALL);
            }
            run_rc = execute_lrc_prepared_1loss(
                plan->kt, lrc_prep, in_ro, expected_in_slots, is_src_space,
                decode_dst[0], shard_bytes, exec, sub_ws, sub_ws_bytes);
            if (run_rc == LYNX_BAD_SLICE) {
                return record_repair_diag(exec, wk, LYNX_BAD_SLICE);
            }
        } else {
            const std::size_t total_slots = static_cast<std::size_t>(plan->n) *
                                            static_cast<std::size_t>(plan->alpha);
            std::size_t helper_pkts_bytes = 0u;
            if (!checked_mul_sz(total_slots, sizeof(const uint8_t*), &helper_pkts_bytes)) {
                return record_repair_diag(exec, wk, LYNX_OVERFLOW);
            }
            auto* helper_pkts = static_cast<const uint8_t**>(bump_alloc_zero(arena, helper_pkts_bytes));
            if (helper_pkts == nullptr) {
                return record_repair_diag(exec, wk, LYNX_WORKSPACE_TOO_SMALL);
            }
            for (uint32_t i = 0u; i < lrc_prep->num_bound_slots; ++i) {
                const LrcBoundSlot& bs = lrc_prep->bound_slots[i];
                if (is_src_space) {
                    if (bs.source_buf >= expected_in_slots ||
                        in_ro[bs.source_buf].data == nullptr ||
                        bs.source_buf_off + bs.pkt_len > in_ro[bs.source_buf].bytes) {
                        return record_repair_diag(exec, wk, LYNX_BAD_SLICE);
                    }
                    helper_pkts[bs.dst_pkt_slot] =
                        static_cast<const uint8_t*>(in_ro[bs.source_buf].data) + bs.source_buf_off;
                } else {
                    if (bs.exact_slot >= expected_in_slots ||
                        in_ro[bs.exact_slot].data == nullptr ||
                        bs.exact_rel_off + bs.pkt_len > in_ro[bs.exact_slot].bytes) {
                        return record_repair_diag(exec, wk, LYNX_BAD_SLICE);
                    }
                    helper_pkts[bs.dst_pkt_slot] =
                        static_cast<const uint8_t*>(in_ro[bs.exact_slot].data) + bs.exact_rel_off;
                }
            }
            void* sub_ws = nullptr;
            std::size_t sub_ws_bytes = 0u;
            bump_remaining(arena, &sub_ws, &sub_ws_bytes);
            if (sub_ws == nullptr) {
                return record_repair_diag(exec, wk, LYNX_WORKSPACE_TOO_SMALL);
            }
            run_rc = lynx_internal::lrc::lrc_repair_subpackets_mt(
                &lrc_prep->cached_lrc,
                plan->kt,
                schedule->repair_erased,
                rep_cnt,
                helper_pkts,
                decode_dst,
                shard_bytes,
                exec,
                sub_ws,
                sub_ws_bytes);
        }
    } else {
        /* Active LRC (300, 301, 305, 308, 309): stitch exact ranges into None-poisoned grid. */
        lynx_internal::lrc::LrcPlan* lrc_plan = nullptr;
        rc = alloc_and_init_lrc_plan(as_lrc_plan(plan), arena, &lrc_plan);
        if (rc != LYNX_SUCCESS) return record_repair_diag(exec, wk, rc);

        const std::size_t ex_cnt = co_view.exact_count;
        const std::size_t total_slots = static_cast<std::size_t>(plan->n) *
                                        static_cast<std::size_t>(plan->alpha);
        std::size_t exact_ro_bytes = 0u, helper_pkts_bytes = 0u;
        if (!checked_mul_sz(ex_cnt, sizeof(lynx_ro_t), &exact_ro_bytes) ||
            !checked_mul_sz(total_slots, sizeof(const uint8_t*), &helper_pkts_bytes)) {
            return record_repair_diag(exec, wk, LYNX_OVERFLOW);
        }
        auto* exact_ro    = static_cast<lynx_ro_t*>(bump_alloc_zero(arena, exact_ro_bytes));
        auto* helper_pkts = static_cast<const uint8_t**>(bump_alloc_zero(arena, helper_pkts_bytes));
        if ((ex_cnt > 0u && exact_ro == nullptr) || helper_pkts == nullptr) {
            return record_repair_diag(exec, wk, LYNX_WORKSPACE_TOO_SMALL);
        }

        /* Map physical/source buffers -> exact logical slices using A2 map[]. */
        std::size_t mk = 0u;
        for (std::size_t e = 0u; e < ex_cnt; ++e) {
            const lynx_range_t& ex = co_view.exact[e];
            uint64_t cursor = 0u;
            std::size_t cnt = 0u;
            const std::size_t first_idx = mk;
            while (mk < co_view.map_count && co_view.map[mk].slot == e) {
                const lynx_piece_t& mp = co_view.map[mk];
                if (mp.slot_off != cursor || mp.len == 0u || mp.len > ex.len - cursor) {
                    return record_repair_diag(exec, wk, LYNX_BAD_SLICE);
                }
                cursor += mp.len;
                ++cnt;
                ++mk;
            }
            if (cursor != ex.len || cnt == 0u) {
                return record_repair_diag(exec, wk, LYNX_BAD_SLICE);
            }
            const lynx_piece_t& mp = co_view.map[first_idx];
            if (cnt == 1u && mp.buffer != LYNX_ZERO) {
                if (mp.buffer >= expected_in_slots ||
                    mp.buffer_off > static_cast<uint64_t>(in_ro[mp.buffer].bytes) ||
                    mp.len > static_cast<uint64_t>(in_ro[mp.buffer].bytes) - mp.buffer_off) {
                    return record_repair_diag(exec, wk, LYNX_BAD_SLICE);
                }
                const uint8_t* base = static_cast<const uint8_t*>(in_ro[mp.buffer].data);
                exact_ro[e] = {base + static_cast<std::size_t>(mp.buffer_off),
                               static_cast<std::size_t>(ex.len)};
            } else {
                uint8_t* stitch = bump_alloc(arena, static_cast<std::size_t>(ex.len));
                if (stitch == nullptr) {
                    return record_repair_diag(exec, wk, LYNX_WORKSPACE_TOO_SMALL);
                }
                for (std::size_t k = first_idx; k < first_idx + cnt; ++k) {
                    const lynx_piece_t& piece = co_view.map[k];
                    uint8_t* dst = stitch + static_cast<std::size_t>(piece.slot_off);
                    const std::size_t plen = static_cast<std::size_t>(piece.len);
                    if (piece.buffer == LYNX_ZERO) {
                        std::memset(dst, 0, plen);
                    } else {
                        if (piece.buffer >= expected_in_slots ||
                            piece.buffer_off > static_cast<uint64_t>(in_ro[piece.buffer].bytes) ||
                            piece.len > static_cast<uint64_t>(in_ro[piece.buffer].bytes) - piece.buffer_off) {
                            return record_repair_diag(exec, wk, LYNX_BAD_SLICE);
                        }
                        const uint8_t* src = static_cast<const uint8_t*>(in_ro[piece.buffer].data) +
                                             static_cast<std::size_t>(piece.buffer_off);
                        std::memcpy(dst, src, plen);
                    }
                }
                exact_ro[e] = {stitch, static_cast<std::size_t>(ex.len)};
            }

            if ((ex.off % static_cast<uint64_t>(sub_bytes)) != 0u ||
                (ex.len % static_cast<uint64_t>(sub_bytes)) != 0u) {
                return record_repair_diag(exec, wk, LYNX_BAD_SLICE);
            }
            const uint32_t first_slot = static_cast<uint32_t>(ex.off / static_cast<uint64_t>(sub_bytes));
            const uint32_t slot_cnt   = static_cast<uint32_t>(ex.len / static_cast<uint64_t>(sub_bytes));
            const uint8_t* base       = static_cast<const uint8_t*>(exact_ro[e].data);
            for (uint32_t u = 0u; u < slot_cnt; ++u) {
                const std::size_t idx = static_cast<std::size_t>(ex.node) * plan->alpha +
                                        static_cast<std::size_t>(first_slot + u);
                if (idx >= total_slots) {
                    return record_repair_diag(exec, wk, LYNX_BAD_SLICE);
                }
                helper_pkts[idx] = base + static_cast<std::size_t>(u) * sub_bytes;
            }
        }
        if (mk != co_view.map_count) {
            return record_repair_diag(exec, wk, LYNX_BAD_SLICE);
        }

        void* sub_ws = nullptr;
        std::size_t sub_ws_bytes = 0u;
        bump_remaining(arena, &sub_ws, &sub_ws_bytes);
        if (sub_ws == nullptr) {
            return record_repair_diag(exec, wk, LYNX_WORKSPACE_TOO_SMALL);
        }
        run_rc = lynx_internal::lrc::lrc_repair_subpackets_mt(
            lrc_plan,
            plan->kt,
            schedule->repair_erased,
            rep_cnt,
            helper_pkts,
            decode_dst,
            shard_bytes,
            exec,
            sub_ws,
            sub_ws_bytes);
    }

    /* Atomic A3 leaf verification for LRC or strict wanted subset BEFORE committing outputs! */
    if (run_rc == LYNX_SUCCESS && exec->auth != nullptr &&
        (plan->family == LYNX_CODE_LRC || strict_subset)) {
        for (uint32_t i = 0u; i < want_cnt; ++i) {
            target_ranges[i].node = schedule->wanted_nodes[i];
            target_ranges[i].role = LYNX_STORED;
            target_ranges[i].off  = 0u;
            target_ranges[i].len  = plan->shard_bytes;
            staged_ro[i].data     = want_ptrs[i];
            staged_ro[i].bytes    = shard_bytes;
        }
        run_rc = lynx_internal::integrity::verify_leaf_digests_for_isa(
            plan->info.wire_hash, exec->auth, target_ranges, staged_ro, want_cnt, plan->isa);
    }

    if (run_rc == LYNX_SUCCESS) {
        scatter_outputs(out, want_cnt, shard_bytes, want_ptrs, want_staged, nullptr);
    }

    return record_repair_diag(exec, wk, run_rc);
}

/* ========================================================================== */
/* Shared Locate / Correct Core (All 3 Families + Mandatory E-15 VTC Gate)    */
/* ========================================================================== */

struct ApiPreverifiedParityCtx {
    uint32_t magic;
};

LynxResult api_preverified_parity_ok_cb(
    const void*      ctx,
    std::size_t      ctx_bytes,
    const lynx_ro_t* staged_shards,
    std::size_t      k,
    std::size_t      n,
    std::size_t      shard_bytes) noexcept {
    if (ctx == nullptr || ctx_bytes != sizeof(ApiPreverifiedParityCtx) ||
        staged_shards == nullptr || k == 0u || n < k || shard_bytes == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    return LYNX_SUCCESS;
}

LynxResult execute_ec_core(
    const LynxPlan*      plan,
    const lynx_ec_t*     ec,
    const lynx_in_t*     in_view,
    const lynx_out_t*    out_view,
    lynx_error_report_t* out_report,
    const lynx_exec_t*   exec,
    bool                 apply_correction) noexcept {
    /* Step 1: Mandatory pre-read authentication gate BEFORE reading payload! */
    LynxResult rc = check_ec_auth_preread(ec, exec);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    if (plan == nullptr || out_report == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(out_report, sizeof(lynx_error_report_t))) {
        return LYNX_OVERFLOW;
    }
    if (out_report->struct_size != sizeof(lynx_error_report_t)) {
        return LYNX_ABI_MISMATCH;
    }
    if (apply_correction) {
        rc = validate_out(out_view);
        if (rc != LYNX_SUCCESS) return rc;
        if (out_view->flags != 0u) return LYNX_INVALID_ARGUMENT;
    } else {
        rc = validate_in(in_view);
        if (rc != LYNX_SUCCESS) return rc;
        if (in_view->space != LYNX_EXACT_SLOTS) return LYNX_INVALID_ARGUMENT;
    }

    if (!plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }

    /* Step 2: Mode & capability gating BEFORE reading payload! */
    if (ec->mode == LYNX_EC_AUTH_MK) {
        return LYNX_UNSUPPORTED;
    }
    if (ec->mode == LYNX_EC_AUTH_PMDS && (plan->info.caps & LYNX_CAP_AUTH_PMDS) == 0u) {
        return LYNX_UNSUPPORTED;
    }
    if (ec->flags != 0u || mask_has_bits_ge(ec->erased, plan->n)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (plan->profile == LYNX_PROFILE_TRANSPOSE_FLAT_T16 && ec->max_errors > 0u) {
        return LYNX_UNSUPPORTED;
    }

    rc = preflight_io_overlaps(
        plan, nullptr,
        apply_correction ? nullptr : in_view,
        apply_correction ? out_view : nullptr,
        exec,
        ec, sizeof(lynx_ec_t),
        out_report, sizeof(lynx_error_report_t));
    if (rc != LYNX_SUCCESS) return rc;

    const uint32_t    n           = plan->n;
    const std::size_t shard_bytes = static_cast<std::size_t>(plan->shard_bytes);
    const std::size_t sub_bytes   = static_cast<std::size_t>(plan->subpacket_bytes);

    BumpArena arena = make_bump_arena(exec->workspace.data, exec->workspace.bytes);

    auto* erased_nodes = static_cast<uint32_t*>(
        bump_alloc_pod(arena, static_cast<std::size_t>(n) * sizeof(uint32_t)));
    auto* is_erased = static_cast<uint8_t*>(
        bump_alloc_zero(arena, static_cast<std::size_t>(n) * sizeof(uint8_t)));
    auto* staged_ptrs = static_cast<uint8_t**>(
        bump_alloc_pod(arena, static_cast<std::size_t>(n) * sizeof(uint8_t*)));
    auto* slot_staged = static_cast<uint8_t*>(
        bump_alloc_pod(arena, static_cast<std::size_t>(n) * sizeof(uint8_t)));
    auto* ec_in_ptrs = static_cast<const uint8_t**>(
        bump_alloc_pod(arena, static_cast<std::size_t>(n) * sizeof(const uint8_t*)));
    auto* ec_out_ptrs = static_cast<uint8_t**>(
        bump_alloc_pod(arena, static_cast<std::size_t>(n) * sizeof(uint8_t*)));
    auto* ec_ro_tmp = static_cast<lynx_ro_t*>(
        bump_alloc_pod(arena, static_cast<std::size_t>(n) * sizeof(lynx_ro_t)));
    auto* ec_rw_tmp = static_cast<lynx_rw_t*>(
        bump_alloc_pod(arena, static_cast<std::size_t>(n) * sizeof(lynx_rw_t)));
    if (erased_nodes == nullptr || is_erased == nullptr || staged_ptrs == nullptr ||
        slot_staged == nullptr || ec_in_ptrs == nullptr || ec_out_ptrs == nullptr ||
        ec_ro_tmp == nullptr || ec_rw_tmp == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    const uint32_t erased_cnt = mask_extract_sorted(ec->erased, n, erased_nodes);
    for (uint32_t i = 0u; i < erased_cnt; ++i) {
        is_erased[erased_nodes[i]] = 1u;
    }

    /* Materialize / stage all n shards inside workspace for zero-mutation safety. */
    bool direct_caller_rw = false;

    if (!apply_correction) {
        rc = stage_locate_inputs(in_view, n, shard_bytes, is_erased, arena,
                                 staged_ptrs, slot_staged);
        if (rc != LYNX_SUCCESS) return rc;
    } else {
        /* For direct 1:1 LRC, pass caller rw directly (LRC stages internally);
         * for Clay/Cyclic or segmented pieces, stage cleanly in workspace. */
        const bool can_direct_lrc = (plan->family == LYNX_CODE_LRC && out_view->pieces == nullptr && exec->workers <= 1u);
        rc = prepare_outputs(out_view, n, shard_bytes, !can_direct_lrc, true,
                             arena, staged_ptrs, slot_staged);
        if (rc != LYNX_SUCCESS) return rc;
        if (out_view->pieces == nullptr) {
            direct_caller_rw = true;
        }
    }

    lynx_error_report_t rep{};
    rep.struct_size = static_cast<uint32_t>(sizeof(lynx_error_report_t));
    rep.mode        = ec->mode;

    if (plan->family == LYNX_CODE_LRC) {
        lynx_internal::lrc::LrcPlan* lrc_plan = nullptr;
        rc = alloc_and_init_lrc_plan(as_lrc_plan(plan), arena, &lrc_plan);
        if (rc != LYNX_SUCCESS) return rc;

        auto* lrc_shards = static_cast<lynx_rw_t*>(
            bump_alloc_pod(arena, static_cast<std::size_t>(n) * sizeof(lynx_rw_t)));
        if (lrc_shards == nullptr) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
        for (uint32_t i = 0u; i < n; ++i) {
            lrc_shards[i].data  = staged_ptrs[i];
            lrc_shards[i].bytes = shard_bytes;
        }
        void* sub_ws = nullptr;
        std::size_t sub_ws_bytes = 0u;
        bump_remaining(arena, &sub_ws, &sub_ws_bytes);
        if (sub_ws == nullptr) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }

        const bool is_p309_bdd = false;
        const bool is_scalar_ec =
            (lrc_plan->alpha == 1u &&
             (lrc_plan->base_field_bits == 8u || lrc_plan->base_field_bits == 16u));
        if (exec->workers > 1u && ec->mode == LYNX_EC_BOUNDED_DISTANCE &&
            (lrc_plan->caps & LYNX_CAP_BDD) != 0u && (is_p309_bdd || is_scalar_ec) &&
            (exec->auth == nullptr || lrc_plan->has_wire_hash != 0u)) {
            if (erased_cnt > lrc_plan->distance - 1u) {
                return LYNX_UNCORRECTABLE;
            }
            LynxResult mt_rc = LYNX_SUCCESS;
            if (erased_cnt > 0u) {
                for (uint32_t i = 0u; i < n; ++i) {
                    ec_in_ptrs[i] = (is_erased[i] != 0u) ? nullptr : staged_ptrs[i];
                }
                for (uint32_t j = 0u; j < erased_cnt; ++j) {
                    ec_out_ptrs[j] = staged_ptrs[erased_nodes[j]];
                }
                mt_rc = lynx_internal::lrc::lrc_decode_erased_mt(
                    lrc_plan, plan->kt, erased_nodes, erased_cnt,
                    ec_in_ptrs, ec_out_ptrs, shard_bytes, exec, sub_ws, sub_ws_bytes);
            }
            if (mt_rc != LYNX_SUCCESS) {
                return mt_rc;
            }
            for (uint32_t i = 0u; i < n; ++i) {
                ec_in_ptrs[i] = staged_ptrs[i];
            }
            const LynxResult vrc = lynx_internal::lrc::lrc_verify_mt(
                lrc_plan, plan->kt, ec_in_ptrs, shard_bytes, exec, sub_ws, sub_ws_bytes);
            if (vrc == LYNX_SUCCESS) {
                if (apply_correction && direct_caller_rw) {
                    for (uint32_t i = 0u; i < n; ++i) {
                        ec_ro_tmp[i] = {staged_ptrs[i], shard_bytes};
                        ec_rw_tmp[i] = out_view->buffers[i];
                    }
                    const ApiPreverifiedParityCtx pctx{0x4C524330u};
                    const lynx_ro_t pctx_ro = {&pctx, sizeof(pctx)};
                    rc = lynx_internal::integrity::verify_and_commit_stripe(
                        ec->mode, plan->info.wire_hash, exec->auth, (erased_cnt == 0u),
                        plan->k, n, shard_bytes, ec_ro_tmp, ec->erased, ec_rw_tmp,
                        &api_preverified_parity_ok_cb, pctx_ro);
                    if (rc != LYNX_SUCCESS) {
                        return rc;
                    }
                } else {
                    if (exec->auth != nullptr) {
                        for (uint32_t i = 0u; i < plan->k; ++i) {
                            ec_ro_tmp[i] = {staged_ptrs[i], shard_bytes};
                        }
                        rc = lynx_internal::integrity::verify_stripe_digest(
                            plan->info.wire_hash, exec->auth, ec_ro_tmp, plan->k, shard_bytes);
                        if (rc != LYNX_SUCCESS) {
                            return rc;
                        }
                    }
                    if (apply_correction) {
                        scatter_outputs(out_view, n, shard_bytes, staged_ptrs, slot_staged, &ec->erased);
                    }
                }
                rep.errors        = 0u;
                rep.erasures      = erased_cnt;
                rep.rank          = erased_cnt;
                rep.authenticated = (exec->auth != nullptr) ? 1u : 0u;
                rep.erased_nodes  = ec->erased;
                *out_report       = rep;
                return LYNX_SUCCESS;
            }
            if (vrc != LYNX_DATA_CORRUPTED && vrc != LYNX_INTEGRITY_FAILURE) {
                return vrc;
            }
            /* Silent error exists (e >= 1): reject immediately if BDD error budget is 0, else fall back to 1T BDD! */
            if ((lrc_plan->distance - 1u - erased_cnt) < 2u) {
                return LYNX_UNCORRECTABLE;
            }
        }

        rc = lynx_internal::lrc::lrc_locate_and_correct(
            lrc_plan,
            plan->kt,
            ec,
            exec->auth,
            (erased_cnt > 0u) ? erased_nodes : nullptr,
            erased_cnt,
            lrc_shards,
            shard_bytes,
            &rep,
            apply_correction,
            sub_ws,
            sub_ws_bytes);
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
        if (apply_correction) {
            lynx_mask_t commit_mask{};
            for (uint32_t w = 0u; w < 4u; ++w) {
                commit_mask.words[w] = rep.error_nodes.words[w] | rep.erased_nodes.words[w];
            }
            scatter_outputs(out_view, n, shard_bytes, staged_ptrs, slot_staged, &commit_mask);
        }
        *out_report = rep;
        return LYNX_SUCCESS;
    }

    if (lynx_clay_r6::is_clay_r6_profile(static_cast<LynxProfile>(plan->profile))) {
        const lynx_clay_r6::ClayR6EnginePlan& reng = as_clay_r6_plan(plan)->engine;
        void* sub_ws = nullptr;
        std::size_t sub_ws_bytes = 0u;
        bump_remaining(arena, &sub_ws, &sub_ws_bytes);
        if (sub_ws == nullptr) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
        if (ec->mode != LYNX_EC_BOUNDED_DISTANCE) {
            return LYNX_UNSUPPORTED;
        }
        if (erased_cnt > plan->r) {
            return LYNX_UNCORRECTABLE;
        }

        if (exec->workers > 1u) {
            LynxResult mt_rc = LYNX_SUCCESS;
            if (erased_cnt > 0u) {
                for (uint32_t i = 0u; i < n; ++i) {
                    ec_in_ptrs[i] = (is_erased[i] != 0u) ? nullptr : staged_ptrs[i];
                }
                for (uint32_t j = 0u; j < erased_cnt; ++j) {
                    ec_out_ptrs[j] = staged_ptrs[erased_nodes[j]];
                }
                mt_rc = lynx_clay_r6::clay_r6_engine_decode_mt(
                    &reng, erased_nodes, erased_cnt, ec_in_ptrs, ec_out_ptrs,
                    exec, sub_ws, sub_ws_bytes);
            }
            if (mt_rc != LYNX_SUCCESS) {
                return mt_rc;
            }
            for (uint32_t i = 0u; i < n; ++i) ec_in_ptrs[i] = staged_ptrs[i];
            const LynxResult vrc = lynx_clay_r6::clay_r6_engine_verify_stripe_mt(
                &reng, ec_in_ptrs, nullptr, exec, sub_ws, sub_ws_bytes);
            if (vrc == LYNX_SUCCESS) {
                if (apply_correction && direct_caller_rw) {
                    for (uint32_t i = 0u; i < n; ++i) {
                        ec_ro_tmp[i] = {staged_ptrs[i], shard_bytes};
                        ec_rw_tmp[i] = out_view->buffers[i];
                    }
                    const ApiPreverifiedParityCtx pctx{0x434C4159u};
                    const lynx_ro_t pctx_ro = {&pctx, sizeof(pctx)};
                    rc = lynx_internal::integrity::verify_and_commit_stripe(
                        ec->mode, plan->info.wire_hash, exec->auth, (erased_cnt == 0u),
                        plan->k, n, shard_bytes, ec_ro_tmp, ec->erased, ec_rw_tmp,
                        &api_preverified_parity_ok_cb, pctx_ro);
                    if (rc != LYNX_SUCCESS) return rc;
                } else {
                    if (exec->auth != nullptr) {
                        for (uint32_t i = 0u; i < plan->k; ++i) ec_ro_tmp[i] = {staged_ptrs[i], shard_bytes};
                        rc = lynx_internal::integrity::verify_stripe_digest(
                            plan->info.wire_hash, exec->auth, ec_ro_tmp, plan->k, shard_bytes);
                        if (rc != LYNX_SUCCESS) return rc;
                    }
                    if (apply_correction) {
                        scatter_outputs(out_view, n, shard_bytes, staged_ptrs, slot_staged, &ec->erased);
                    }
                }
                rep.errors        = 0u;
                rep.erasures      = erased_cnt;
                rep.rank          = erased_cnt;
                rep.authenticated = (exec->auth != nullptr) ? 1u : 0u;
                rep.erased_nodes  = ec->erased;
                *out_report       = rep;
                return LYNX_SUCCESS;
            }
            if (vrc != LYNX_DATA_CORRUPTED && vrc != LYNX_INTEGRITY_FAILURE) {
                return vrc;
            }
            if ((plan->r - erased_cnt) < 2u) {
                return LYNX_UNCORRECTABLE;
            }
        }

        uint32_t err_nodes[lynx_clay_r6::kClayR6Parity];
        uint32_t err_cnt = 0u;
        rc = lynx_clay_r6::clay_r6_engine_locate_and_correct_bdd(
            &reng,
            (erased_cnt > 0u) ? erased_nodes : nullptr,
            erased_cnt,
            staged_ptrs,
            err_nodes,
            &err_cnt,
            sub_ws,
            sub_ws_bytes);
        if (rc != LYNX_SUCCESS) return rc;
        if (ec->max_errors > 0u && err_cnt > ec->max_errors) {
            return LYNX_UNCORRECTABLE;
        }

        lynx_mask_t err_mask{};
        lynx_mask_t commit_mask = ec->erased;
        for (uint32_t i = 0u; i < err_cnt; ++i) {
            mask_set(&err_mask, err_nodes[i]);
            mask_set(&commit_mask, err_nodes[i]);
        }

        const bool syndrome_is_zero = (erased_cnt == 0u && err_cnt == 0u);
        if (apply_correction && direct_caller_rw) {
            for (uint32_t i = 0u; i < n; ++i) {
                ec_ro_tmp[i] = {staged_ptrs[i], shard_bytes};
                ec_rw_tmp[i] = out_view->buffers[i];
            }
            ClayR6ApiParityCtx pctx{&reng, exec, sub_ws, sub_ws_bytes};
            const lynx_ro_t pctx_ro = {&pctx, sizeof(pctx)};
            rc = lynx_internal::integrity::verify_and_commit_stripe(
                ec->mode, plan->info.wire_hash, exec->auth, syndrome_is_zero,
                plan->k, n, shard_bytes, ec_ro_tmp, commit_mask, ec_rw_tmp,
                &clay_r6_api_parity_verify_cb, pctx_ro);
            if (rc != LYNX_SUCCESS) return rc;
        } else {
            for (uint32_t i = 0u; i < n; ++i) ec_in_ptrs[i] = staged_ptrs[i];
            rc = lynx_clay_r6::clay_r6_engine_verify_stripe_mt(
                &reng, ec_in_ptrs, exec->auth, exec, sub_ws, sub_ws_bytes);
            if (rc != LYNX_SUCCESS) return rc;
            if (apply_correction) {
                scatter_outputs(out_view, n, shard_bytes, staged_ptrs, slot_staged, &commit_mask);
            }
        }

        rep.errors        = err_cnt;
        rep.erasures      = erased_cnt;
        rep.rank          = err_cnt + erased_cnt;
        rep.authenticated = (exec->auth != nullptr) ? 1u : 0u;
        rep.error_nodes   = err_mask;
        rep.erased_nodes  = ec->erased;
        *out_report       = rep;
        return LYNX_SUCCESS;
    }

    if (plan->family == LYNX_CODE_CLAY) {
        const lynx_clay::ClayEnginePlan& ceng = as_clay_plan(plan)->engine;
        void* sub_ws = nullptr;
        std::size_t sub_ws_bytes = 0u;
        bump_remaining(arena, &sub_ws, &sub_ws_bytes);
        if (sub_ws == nullptr) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }

        const std::size_t need_ver_1t = lynx_clay::clay_engine_workspace_bytes(
            &ceng, lynx_clay::CLAY_ENGINE_OP_VERIFY, 0u);
        const std::size_t need_rs_1t = (erased_cnt == 1u)
            ? lynx_clay::clay_engine_workspace_bytes(&ceng, lynx_clay::CLAY_ENGINE_OP_REPAIR_SINGLE, 0u)
            : 0u;
        const std::size_t need_dec_1t = (erased_cnt > 1u)
            ? lynx_clay::clay_engine_workspace_bytes(&ceng, lynx_clay::CLAY_ENGINE_OP_DECODE, erased_cnt)
            : 0u;
        const bool can_fast_1t =
            (exec->workers == 1u && need_ver_1t > 0u && sub_ws_bytes >= need_ver_1t &&
             (erased_cnt == 0u ||
              (erased_cnt == 1u && need_rs_1t > 0u && sub_ws_bytes >= need_rs_1t) ||
              (erased_cnt > 1u && need_dec_1t > 0u && sub_ws_bytes >= need_dec_1t)));
        if ((exec->workers > 1u || can_fast_1t) && ec->mode == LYNX_EC_BOUNDED_DISTANCE) {
            if (erased_cnt > plan->r) {
                return LYNX_UNCORRECTABLE;
            }
            LynxResult mt_rc = LYNX_SUCCESS;
            if (erased_cnt > 0u) {
                for (uint32_t i = 0u; i < n; ++i) {
                    ec_in_ptrs[i] = (is_erased[i] != 0u) ? nullptr : staged_ptrs[i];
                }
                if (exec->workers == 1u && erased_cnt == 1u) {
                    mt_rc = lynx_clay::clay_engine_repair_single_shards(
                        &ceng, erased_nodes[0], ec_in_ptrs, staged_ptrs[erased_nodes[0]],
                        sub_bytes, sub_ws, sub_ws_bytes);
                } else {
                    for (uint32_t j = 0u; j < erased_cnt; ++j) {
                        ec_out_ptrs[j] = staged_ptrs[erased_nodes[j]];
                    }
                    mt_rc = lynx_clay::clay_engine_decode_mt(
                        &ceng, erased_nodes, erased_cnt, ec_in_ptrs, ec_out_ptrs,
                        sub_bytes, exec, sub_ws, sub_ws_bytes);
                }
            }
            if (mt_rc != LYNX_SUCCESS) {
                return mt_rc;
            }
            for (uint32_t i = 0u; i < n; ++i) {
                ec_in_ptrs[i] = staged_ptrs[i];
            }
            const LynxResult vrc = lynx_clay::clay_engine_verify_stripe_mt(
                &ceng, ec_in_ptrs, sub_bytes, nullptr, exec, sub_ws, sub_ws_bytes);
            if (vrc == LYNX_SUCCESS) {
                if (apply_correction && direct_caller_rw) {
                    for (uint32_t i = 0u; i < n; ++i) {
                        ec_ro_tmp[i] = {staged_ptrs[i], shard_bytes};
                        ec_rw_tmp[i] = out_view->buffers[i];
                    }
                    const ApiPreverifiedParityCtx pctx{0x434C4159u};
                    const lynx_ro_t pctx_ro = {&pctx, sizeof(pctx)};
                    rc = lynx_internal::integrity::verify_and_commit_stripe(
                        ec->mode, plan->info.wire_hash, exec->auth, (erased_cnt == 0u),
                        plan->k, n, shard_bytes, ec_ro_tmp, ec->erased, ec_rw_tmp,
                        &api_preverified_parity_ok_cb, pctx_ro);
                    if (rc != LYNX_SUCCESS) {
                        return rc;
                    }
                } else {
                    if (exec->auth != nullptr) {
                        for (uint32_t i = 0u; i < plan->k; ++i) {
                            ec_ro_tmp[i] = {staged_ptrs[i], shard_bytes};
                        }
                        rc = lynx_internal::integrity::verify_stripe_digest(
                            plan->info.wire_hash, exec->auth, ec_ro_tmp, plan->k, shard_bytes);
                        if (rc != LYNX_SUCCESS) {
                            return rc;
                        }
                    }
                    if (apply_correction) {
                        scatter_outputs(out_view, n, shard_bytes, staged_ptrs, slot_staged, &ec->erased);
                    }
                }
                rep.errors        = 0u;
                rep.erasures      = erased_cnt;
                rep.rank          = erased_cnt;
                rep.authenticated = (exec->auth != nullptr) ? 1u : 0u;
                rep.erased_nodes  = ec->erased;
                *out_report       = rep;
                return LYNX_SUCCESS;
            }
            if (vrc != LYNX_DATA_CORRUPTED && vrc != LYNX_INTEGRITY_FAILURE) {
                return vrc;
            }
            if ((plan->r - erased_cnt) < 2u) {
                return LYNX_UNCORRECTABLE;
            }
        }

        uint32_t err_nodes[lynx_clay::kClayMaxR];
        uint32_t err_cnt = 0u;
        rc = lynx_clay::clay_locate_and_correct_bdd(
            &ceng.base,
            (erased_cnt > 0u) ? erased_nodes : nullptr,
            erased_cnt,
            staged_ptrs,
            sub_bytes,
            err_nodes,
            &err_cnt,
            sub_ws,
            sub_ws_bytes);
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
        if (ec->max_errors > 0u && err_cnt > ec->max_errors) {
            return LYNX_UNCORRECTABLE;
        }

        lynx_mask_t err_mask{};
        lynx_mask_t commit_mask = ec->erased;
        for (uint32_t i = 0u; i < err_cnt; ++i) {
            mask_set(&err_mask, err_nodes[i]);
            mask_set(&commit_mask, err_nodes[i]);
        }

        const bool syndrome_is_zero = (erased_cnt == 0u && err_cnt == 0u);
        if (apply_correction && direct_caller_rw) {
            for (uint32_t i = 0u; i < n; ++i) {
                ec_ro_tmp[i] = {staged_ptrs[i], shard_bytes};
                ec_rw_tmp[i] = out_view->buffers[i];
            }
            ClayApiParityCtx pctx{&ceng, sub_bytes, exec, sub_ws, sub_ws_bytes};
            const lynx_ro_t pctx_ro = {&pctx, sizeof(pctx)};
            rc = lynx_internal::integrity::verify_and_commit_stripe(
                ec->mode, plan->info.wire_hash, exec->auth, syndrome_is_zero,
                plan->k, n, shard_bytes, ec_ro_tmp, commit_mask, ec_rw_tmp,
                &clay_api_parity_verify_cb, pctx_ro);
            if (rc != LYNX_SUCCESS) {
                return rc;
            }
        } else {
            for (uint32_t i = 0u; i < n; ++i) {
                ec_in_ptrs[i] = staged_ptrs[i];
            }
            rc = lynx_clay::clay_engine_verify_stripe_mt(
                &ceng, ec_in_ptrs, sub_bytes, exec->auth, exec, sub_ws, sub_ws_bytes);
            if (rc != LYNX_SUCCESS) {
                return rc;
            }
            if (apply_correction) {
                scatter_outputs(out_view, n, shard_bytes, staged_ptrs, slot_staged, &commit_mask);
            }
        }

        rep.errors        = err_cnt;
        rep.erasures      = erased_cnt;
        rep.rank          = err_cnt + erased_cnt;
        rep.authenticated = (exec->auth != nullptr) ? 1u : 0u;
        rep.error_nodes   = err_mask;
        rep.erased_nodes  = ec->erased;
        *out_report = rep;
        return LYNX_SUCCESS;
    }

    /* Family 2: Cyclic 201/202/211..213 + Flat T16 230. */
    const lynx::cyclic::CyclicEnginePlan& cyc = as_cyclic_plan(plan)->engine;
    const bool allow_silent = (plan->profile != LYNX_PROFILE_TRANSPOSE_FLAT_T16);

    auto* err_nodes = static_cast<uint32_t*>(
        bump_alloc_pod(arena, static_cast<std::size_t>(lynx::cyclic::kMaxParity) * sizeof(uint32_t)));
    if (err_nodes == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    void* sub_ws = nullptr;
    std::size_t sub_ws_bytes = 0u;
    bump_remaining(arena, &sub_ws, &sub_ws_bytes);
    if (sub_ws == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    uint32_t err_cnt = 0u;
    rc = lynx::cyclic::cyclic_engine_decode_mt(
        cyc,
        staged_ptrs,
        (erased_cnt > 0u) ? erased_nodes : nullptr,
        erased_cnt,
        shard_bytes,
        ec->mode,
        allow_silent,
        exec->auth,
        exec,
        sub_ws,
        sub_ws_bytes,
        allow_silent ? err_nodes : nullptr,
        allow_silent ? &err_cnt : nullptr);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    if (ec->max_errors > 0u && err_cnt > ec->max_errors) {
        return LYNX_UNCORRECTABLE;
    }

    lynx_mask_t err_mask{};
    lynx_mask_t commit_mask = ec->erased;
    for (uint32_t i = 0u; i < err_cnt; ++i) {
        mask_set(&err_mask, err_nodes[i]);
        mask_set(&commit_mask, err_nodes[i]);
    }
    if (apply_correction) {
        scatter_outputs(out_view, n, shard_bytes, staged_ptrs, slot_staged, &commit_mask);
    }

    rep.errors        = err_cnt;
    rep.erasures      = erased_cnt;
    rep.rank          = err_cnt + erased_cnt;
    rep.authenticated = (exec->auth != nullptr) ? 1u : 0u;
    rep.error_nodes   = err_mask;
    rep.erased_nodes  = ec->erased;
    *out_report = rep;
    return LYNX_SUCCESS;
}

/* Stream exact validated pieces of `slot_idx` (length `slot_len`) into `ctx`. */
LynxResult sha_stream_slot_pieces(
    lynx_internal::integrity::Sha256Ctx* ctx,
    const lynx_in_t*                     in,
    std::size_t                          slot_idx,
    uint64_t                             slot_len,
    std::size_t*                         io_matched_total) noexcept {
    const std::size_t pc_cnt = in->piece_count;
    uint64_t cursor = 0u;
    while (cursor < slot_len) {
        std::size_t found = SIZE_MAX;
        for (std::size_t k = 0u; k < pc_cnt; ++k) {
            const lynx_piece_t& pc = in->pieces[k];
            if (pc.slot == slot_idx && pc.slot_off == cursor) {
                if (found != SIZE_MAX) {
                    return LYNX_BAD_SLICE;
                }
                found = k;
            }
        }
        if (found == SIZE_MAX) {
            return LYNX_BAD_SLICE;
        }
        const lynx_piece_t& pc = in->pieces[found];
        if (pc.len == 0u || pc.len > slot_len - cursor) {
            return LYNX_BAD_SLICE;
        }
        if (pc.buffer == LYNX_ZERO) {
            uint64_t rem = pc.len;
            while (rem > 0u) {
                const std::size_t take = (rem > sizeof(kZeroChunk))
                                             ? sizeof(kZeroChunk)
                                             : static_cast<std::size_t>(rem);
                if (!lynx_internal::integrity::sha256_update_checked(ctx, kZeroChunk, take)) {
                    return LYNX_OVERFLOW;
                }
                rem -= take;
            }
        } else {
            if (pc.buffer >= in->count) {
                return LYNX_BAD_SLICE;
            }
            const lynx_ro_t& b = in->buffers[pc.buffer];
            if (pc.buffer_off > static_cast<uint64_t>(b.bytes) ||
                pc.len > static_cast<uint64_t>(b.bytes) - pc.buffer_off ||
                b.data == nullptr) {
                return LYNX_BAD_SLICE;
            }
            const uint8_t* ptr = static_cast<const uint8_t*>(b.data) +
                                 static_cast<std::size_t>(pc.buffer_off);
            if (!lynx_internal::integrity::sha256_update_checked(
                    ctx, ptr, static_cast<std::size_t>(pc.len))) {
                return LYNX_OVERFLOW;
            }
        }
        cursor += pc.len;
        (*io_matched_total) += 1u;
    }
    return LYNX_SUCCESS;
}

LYNX_NOINLINE LynxResult cyclic_plan_repair_ws_bound(
    const LynxPlan*    plan,
    const lynx_mask_t& unavail,
    LynxRepairMode     method,
    uint32_t           coal_flags,
    std::size_t*       out_ws) noexcept {
    uint32_t unavail_nodes[LYNX_MAX_NODES];
    const uint32_t unavail_cnt = mask_extract_sorted(unavail, plan->n, unavail_nodes);
    lynx::cyclic::CyclicRepairPlanRequest creq{};
    creq.targets       = unavail_nodes;
    creq.target_count  = unavail_cnt;
    creq.method        = (method == LYNX_MULTI)
                             ? static_cast<LynxRepairMode>(LYNX_FULL)
                             : method;
    creq.request_flags = coal_flags;
    creq.limits        = nullptr;
    return lynx::cyclic::cyclic_engine_plan_repair_workspace_bytes(
        as_cyclic_plan(plan)->engine,
        static_cast<std::size_t>(plan->shard_bytes),
        &creq,
        out_ws);
}

} // namespace

extern "C" {

/* ========================================================================== */
/* Version & Status Introspection                                             */
/* ========================================================================== */

LYNX_API uint32_t LYNX_CALL lynx_abi_version(void) {
    return LYNX_ABI_VERSION;
}

LYNX_API const char* LYNX_CALL lynx_result_string(LynxResult result) {
    switch (result) {
        case LYNX_SUCCESS:                   return "LYNX_SUCCESS";
        case LYNX_INVALID_ARGUMENT:          return "LYNX_INVALID_ARGUMENT";
        case LYNX_INVALID_SIZE:              return "LYNX_INVALID_SIZE";
        case LYNX_BAD_ALIGNMENT:             return "LYNX_BAD_ALIGNMENT";
        case LYNX_INVALID_GEOMETRY:          return "LYNX_INVALID_GEOMETRY";
        case LYNX_UNSUPPORTED:               return "LYNX_UNSUPPORTED";
        case LYNX_PLATFORM_UNSUPPORTED:      return "LYNX_PLATFORM_UNSUPPORTED";
        case LYNX_NOT_INITIALIZED:           return "LYNX_NOT_INITIALIZED";
        case LYNX_WORKSPACE_TOO_SMALL:       return "LYNX_WORKSPACE_TOO_SMALL";
        case LYNX_STORAGE_TOO_SMALL:         return "LYNX_STORAGE_TOO_SMALL";
        case LYNX_NEED_MORE_DATA:            return "LYNX_NEED_MORE_DATA";
        case LYNX_DATA_CORRUPTED:            return "LYNX_DATA_CORRUPTED";
        case LYNX_UNCORRECTABLE:             return "LYNX_UNCORRECTABLE";
        case LYNX_OVERLAP:                   return "LYNX_OVERLAP";
        case LYNX_OVERFLOW:                  return "LYNX_OVERFLOW";
        case LYNX_BAD_SLICE:                 return "LYNX_BAD_SLICE";
        case LYNX_IO_BUDGET_EXCEEDED:        return "LYNX_IO_BUDGET_EXCEEDED";
        case LYNX_WIRE_MISMATCH:             return "LYNX_WIRE_MISMATCH";
        case LYNX_INTEGRITY_FAILURE:         return "LYNX_INTEGRITY_FAILURE";
        case LYNX_OUT_OF_MEMORY:             return "LYNX_OUT_OF_MEMORY";
        case LYNX_INTERNAL_ERROR:            return "LYNX_INTERNAL_ERROR";
        case LYNX_ABI_MISMATCH:              return "LYNX_ABI_MISMATCH";
        case LYNX_AUTH_REQUIRED:             return "LYNX_AUTH_REQUIRED";
        case LYNX_BYZANTINE_HELPER_DETECTED: return "LYNX_BYZANTINE_HELPER_DETECTED";
        case LYNX_STALE:                     return "LYNX_STALE";
        case LYNX_DUPLICATE:                 return "LYNX_DUPLICATE";
        case LYNX_BAD_STATE:                 return "LYNX_BAD_STATE";
        case LYNX_BAD_RECIPE:                return "LYNX_BAD_RECIPE";
        case LYNX_AMBIGUOUS:                 return "LYNX_AMBIGUOUS";
        case LYNX_SEARCH_LIMIT:              return "LYNX_SEARCH_LIMIT";
        default:                             return "LYNX_UNKNOWN_ERROR";
    }
}

/* ========================================================================== */
/* Real Dispatched Primitive: lynx_xor_diff                                   */
/* ========================================================================== */

LYNX_API LynxResult LYNX_CALL lynx_xor_diff(
    const void* old_data,
    const void* new_data,
    void*       diff,
    size_t      bytes) {
    if (bytes == 0u) {
        return LYNX_SUCCESS;
    }
    if (old_data == nullptr || new_data == nullptr || diff == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(old_data, bytes) ||
        !addr_range_valid(new_data, bytes) ||
        !addr_range_valid(diff, bytes)) {
        return LYNX_OVERFLOW;
    }
    if (diff != old_data && ranges_overlap(diff, bytes, old_data, bytes)) {
        return LYNX_OVERLAP;
    }
    if (ranges_overlap(diff, bytes, new_data, bytes)) {
        return LYNX_OVERLAP;
    }
    lynx_internal::xor_diff_dispatch(
        static_cast<const uint8_t*>(old_data),
        static_cast<const uint8_t*>(new_data),
        static_cast<uint8_t*>(diff),
        bytes);
    return LYNX_SUCCESS;
}

/* ========================================================================== */
/* In-Place Destroyers (NULL-safe, never free caller arenas)                  */
/* ========================================================================== */

LYNX_API void LYNX_CALL lynx_plan_destroy(LynxPlan* plan) {
    if (plan != nullptr && plan->magic == kLynxPlanMagic) {
        plan->magic = 0u;
    }
}

LYNX_API void LYNX_CALL lynx_io_plan_destroy(lynx_io_plan_t* schedule) {
    if (schedule != nullptr && schedule->magic == kLynxIoPlanMagic) {
        schedule->magic = 0u;
    }
}

LYNX_API void LYNX_CALL lynx_repair_destroy(lynx_accum_t* accum) {
    (void)accum;
}

/* ========================================================================== */
/* Plan Lifecycle & Introspection                                             */
/* ========================================================================== */

LYNX_API LynxResult LYNX_CALL lynx_plan_create(
    const lynx_config_t*          cfg,
    const lynx_wire_descriptor_t* wire,
    LynxCpuIsa                    isa,
    void*                         plan_storage,
    size_t                        plan_storage_bytes,
    LynxPlan**                    out_plan) {
    if (((cfg == nullptr) == (wire == nullptr)) || out_plan == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(out_plan, sizeof(LynxPlan*)) ||
        (cfg != nullptr && !addr_range_valid(cfg, sizeof(lynx_config_t))) ||
        (wire != nullptr && !addr_range_valid(wire, sizeof(lynx_wire_descriptor_t)))) {
        return LYNX_OVERFLOW;
    }

    lynx_info_t info{};
    info.struct_size = static_cast<uint32_t>(sizeof(info));
    const LynxResult rc = lynx_internal::describe_config_or_wire(cfg, wire, isa, &info);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    /* Bound shard_bytes > 0 is mandatory for concrete plan creation. */
    if (cfg != nullptr && cfg->shard_bytes == 0u) {
        return LYNX_INVALID_SIZE;
    }

    lynx_wire_header_t hdr{};
    const LynxResult urc = lynx_internal::wire_unpack_checked(&info.wire, &hdr);
    if (urc != LYNX_SUCCESS) {
        return urc;
    }
    if (hdr.shard_bytes == 0u) {
        return LYNX_INVALID_SIZE;
    }
    if (hdr.shard_bytes > static_cast<uint64_t>(SIZE_MAX) ||
        info.plan_bytes > static_cast<uint64_t>(SIZE_MAX)) {
        return LYNX_OVERFLOW;
    }

    if (plan_storage == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const LynxResult arena_rc = check_arena_span(plan_storage, plan_storage_bytes);
    if (arena_rc != LYNX_SUCCESS) {
        return arena_rc;
    }
    if ((reinterpret_cast<std::uintptr_t>(plan_storage) % LYNX_ALIGNMENT) != 0u) {
        return LYNX_BAD_ALIGNMENT;
    }
    if (plan_storage_bytes < static_cast<std::size_t>(info.plan_bytes)) {
        return LYNX_STORAGE_TOO_SMALL;
    }

    if (ranges_overlap(plan_storage, plan_storage_bytes, out_plan, sizeof(LynxPlan*)) ||
        (cfg != nullptr &&
         (ranges_overlap(plan_storage, plan_storage_bytes, cfg, sizeof(lynx_config_t)) ||
          ranges_overlap(out_plan, sizeof(LynxPlan*), cfg, sizeof(lynx_config_t)))) ||
        (wire != nullptr &&
         (ranges_overlap(plan_storage, plan_storage_bytes, wire, sizeof(lynx_wire_descriptor_t)) ||
          ranges_overlap(out_plan, sizeof(LynxPlan*), wire, sizeof(lynx_wire_descriptor_t))))) {
        return LYNX_OVERLAP;
    }

    const lynx_internal::KernelTable* kt = lynx_internal::kernel_table_for_isa(info.isa);
    if (kt == nullptr) {
        return LYNX_PLATFORM_UNSUPPORTED;
    }

    lynx_config_t resolved_cfg{};
    resolved_cfg.struct_size      = static_cast<uint32_t>(sizeof(resolved_cfg));
    resolved_cfg.family           = hdr.family;
    resolved_cfg.profile          = hdr.profile;
    resolved_cfg.layout           = hdr.layout;
    resolved_cfg.layout_parameter = hdr.layout_parameter;
    resolved_cfg.k                = hdr.k;
    resolved_cfg.r                = hdr.r;
    resolved_cfg.l                = hdr.l;
    resolved_cfg.shard_bytes      = hdr.shard_bytes;

    LynxPlan base{};
    base.magic            = kLynxPlanMagic;
    base.family           = hdr.family;
    base.profile          = hdr.profile;
    base.layout           = hdr.layout;
    base.layout_parameter = hdr.layout_parameter;
    base.k                = hdr.k;
    base.r                = hdr.r;
    base.l                = hdr.l;
    base.n                = info.n;
    base.alpha            = info.alpha;
    base.symbol_bytes     = info.symbol_bytes;
    base.distance         = info.distance;
    base.shard_bytes      = hdr.shard_bytes;
    base.subpacket_bytes  = info.subpacket_bytes;
    base.isa              = info.isa;
    base.reserved0        = 0u;
    base.kt               = kt;
    base.info             = info;

    if (lynx_clay_r6::is_clay_r6_profile(static_cast<LynxProfile>(hdr.profile))) {
        if (plan_storage_bytes < sizeof(ClayR6LynxPlan)) {
            return LYNX_STORAGE_TOO_SMALL;
        }
        lynx_clay_r6::ClayR6EnginePlan eng{};
        const LynxResult erc = lynx_clay_r6::clay_r6_engine_init(
            &resolved_cfg, info.isa, info.wire_hash, &eng);
        if (erc != LYNX_SUCCESS) {
            return erc;
        }
        std::memset(plan_storage, 0, sizeof(ClayR6LynxPlan));
        auto* p = static_cast<ClayR6LynxPlan*>(
            std::memmove(plan_storage, plan_storage, sizeof(ClayR6LynxPlan)));
        p->base   = base;
        p->engine = eng;
        *out_plan = &p->base;
        return LYNX_SUCCESS;
    }

    if (hdr.family == LYNX_CODE_CLAY) {
        if (plan_storage_bytes < sizeof(ClayLynxPlan)) {
            return LYNX_STORAGE_TOO_SMALL;
        }
        lynx_clay::ClayEnginePlan eng{};
        const LynxResult erc = lynx_clay::clay_engine_init(&resolved_cfg, info.isa, &eng);
        if (erc != LYNX_SUCCESS) {
            return erc;
        }
        std::memset(plan_storage, 0, sizeof(ClayLynxPlan));
        auto* p = static_cast<ClayLynxPlan*>(
            std::memmove(plan_storage, plan_storage, sizeof(ClayLynxPlan)));
        p->base   = base;
        p->engine = eng;
        *out_plan = &p->base;
        return LYNX_SUCCESS;
    }

    if (hdr.family == LYNX_CODE_WIDE) {
        if (plan_storage_bytes < sizeof(CyclicLynxPlan)) {
            return LYNX_STORAGE_TOO_SMALL;
        }
        lynx::cyclic::CyclicEnginePlan eng{};
        const LynxResult erc = lynx::cyclic::cyclic_engine_init(&eng, &resolved_cfg, info.isa);
        if (erc != LYNX_SUCCESS) {
            return erc;
        }
        std::memset(plan_storage, 0, sizeof(CyclicLynxPlan));
        auto* p = static_cast<CyclicLynxPlan*>(
            std::memmove(plan_storage, plan_storage, sizeof(CyclicLynxPlan)));
        p->base   = base;
        p->engine = eng;
        *out_plan = &p->base;
        return LYNX_SUCCESS;
    }

    if (hdr.family == LYNX_CODE_LRC) {
        if (plan_storage_bytes < sizeof(LrcLynxPlan)) {
            return LYNX_STORAGE_TOO_SMALL;
        }
        LrcLynxPlan tmp_lrc{};
        tmp_lrc.base = base;
        const LynxResult erc = init_lrc_plan_cold(
            hdr, info.wire_hash, static_cast<std::size_t>(hdr.shard_bytes), &tmp_lrc);
        if (erc != LYNX_SUCCESS) {
            return erc;
        }
        auto* p = static_cast<LrcLynxPlan*>(std::memcpy(plan_storage, &tmp_lrc, sizeof(LrcLynxPlan)));
        *out_plan = &p->base;
        return LYNX_SUCCESS;
    }

    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_plan_info(
    const LynxPlan* plan,
    lynx_info_t*    out_info) {
    if (plan == nullptr || out_info == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(out_info, sizeof(lynx_info_t))) {
        return LYNX_OVERFLOW;
    }
    if (out_info->struct_size != sizeof(lynx_info_t)) {
        return LYNX_ABI_MISMATCH;
    }
    if (!plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (ranges_overlap(out_info, sizeof(lynx_info_t), plan, plan_arena_bytes(plan))) {
        return LYNX_OVERLAP;
    }
    *out_info = plan->info;
    return LYNX_SUCCESS;
}

LYNX_API LynxResult LYNX_CALL lynx_node_info(
    const LynxPlan*   plan,
    uint32_t          node_index,
    lynx_node_info_t* out_info) {
    if (plan == nullptr || out_info == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(out_info, sizeof(lynx_node_info_t))) {
        return LYNX_OVERFLOW;
    }
    if (out_info->struct_size != sizeof(lynx_node_info_t)) {
        return LYNX_ABI_MISMATCH;
    }
    if (!plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (node_index >= plan->n) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (ranges_overlap(out_info, sizeof(lynx_node_info_t), plan, plan_arena_bytes(plan))) {
        return LYNX_OVERLAP;
    }

    lynx_node_info_t tmp{};
    tmp.struct_size  = static_cast<uint32_t>(sizeof(lynx_node_info_t));
    tmp.local_group  = LYNX_NONE;
    tmp.rack_group   = LYNX_NONE;
    tmp.repair_group = LYNX_NONE;
    tmp.position     = node_index;
    tmp.caps         = plan->info.caps;

    if (lynx_clay_r6::is_clay_r6_profile(static_cast<LynxProfile>(plan->profile))) {
        const lynx_clay_r6::ClayR6EnginePlan& reng = as_clay_r6_plan(plan)->engine;
        tmp.kind = (node_index < plan->k) ? LYNX_DATA : LYNX_GLOBAL;
        if (plan->profile == LYNX_PROFILE_SHARED16_R6) {
            const uint32_t m = lynx_clay_r6::clay_r6_external_to_mother(&reng, node_index);
            tmp.repair_group = m / 4u;
            tmp.position     = m % 4u;
        } else {
            tmp.repair_group = (node_index < plan->k) ? (node_index % 6u) : LYNX_NONE;
            tmp.position     = (node_index < plan->k) ? (node_index / 6u) : (node_index - plan->k);
        }
    } else if (plan->family == LYNX_CODE_CLAY) {
        const lynx_clay::ClayGeometry& g = as_clay_plan(plan)->engine.base.geom;
        const uint32_t m = lynx_clay::clay_external_to_mother(g, node_index);
        tmp.kind         = (node_index < plan->k) ? LYNX_DATA : LYNX_GLOBAL;
        tmp.repair_group = m / g.r;
        tmp.position     = m % g.r;
    } else if (plan->family == LYNX_CODE_WIDE) {
        const lynx::cyclic::CyclicEnginePlan& cyc = as_cyclic_plan(plan)->engine;
        tmp.kind = (node_index < plan->k) ? LYNX_DATA : LYNX_GLOBAL;
        (void)cyc;
        if (plan->profile == LYNX_PROFILE_TRANSPOSE_FLAT_T16) {
            const uint32_t alg = lynx::cyclic::t16_ext_to_alg(node_index);
            tmp.repair_group = alg % lynx::cyclic::kT16Alpha;
            tmp.position     = alg / lynx::cyclic::kT16Alpha;
        } else {
            tmp.repair_group = 0u;
            tmp.position     = node_index;
        }
    } else {
        const LrcLynxPlan* lp = as_lrc_plan(plan);
        if (node_index < plan->k) {
            tmp.kind = LYNX_DATA;
            for (uint32_t g = 0u; g < plan->l; ++g) {
                const uint32_t start = lp->group_starts[g];
                const uint32_t sz    = lp->group_sizes[g];
                if (node_index >= start && node_index < start + sz) {
                    tmp.local_group  = g;
                    tmp.repair_group = g;
                    tmp.position     = node_index - start;
                    break;
                }
            }
        } else if (node_index < plan->k + plan->l) {
            const uint32_t g = node_index - plan->k;
            tmp.kind         = LYNX_LOCAL;
            tmp.local_group  = g;
            tmp.repair_group = g;
            tmp.position     = lp->group_sizes[g];
        } else {
            tmp.kind         = LYNX_GLOBAL;
            tmp.local_group  = LYNX_NONE;
            tmp.repair_group = LYNX_NONE;
            tmp.position     = node_index - (plan->k + plan->l);
        }
    }

    *out_info = tmp;
    return LYNX_SUCCESS;
}

LYNX_API LynxResult LYNX_CALL lynx_plane_slot(
    const LynxPlan* plan,
    uint32_t        node_index,
    uint32_t        logical_plane,
    uint32_t*       out_physical_slot) {
    if (plan == nullptr || out_physical_slot == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(out_physical_slot, sizeof(uint32_t))) {
        return LYNX_OVERFLOW;
    }
    if (!plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (node_index >= plan->n || logical_plane >= plan->alpha) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (ranges_overlap(out_physical_slot, sizeof(uint32_t), plan, plan_arena_bytes(plan))) {
        return LYNX_OVERLAP;
    }

    if (lynx_clay_r6::is_clay_r6_profile(static_cast<LynxProfile>(plan->profile))) {
        return lynx_clay_r6::clay_r6_plane_slot(
            &as_clay_r6_plan(plan)->engine, node_index, logical_plane, out_physical_slot);
    }
    if (plan->family == LYNX_CODE_CLAY) {
        return lynx_clay::clay_layout_plane_slot(
            as_clay_plan(plan)->engine.base.geom, node_index, logical_plane, out_physical_slot);
    }
    if (plan->family == LYNX_CODE_WIDE) {

        *out_physical_slot = logical_plane;
        return LYNX_SUCCESS;
    }

    const LrcLynxPlan* lp = as_lrc_plan(plan);
    *out_physical_slot = lp->pkt_to_phys[logical_plane];
    return LYNX_SUCCESS;
}

LYNX_API LynxResult LYNX_CALL lynx_io_plan_info(
    const lynx_io_plan_t* schedule,
    lynx_io_info_t*       out_info) {
    if (schedule == nullptr || out_info == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(out_info, sizeof(lynx_io_info_t))) {
        return LYNX_OVERFLOW;
    }
    if (out_info->struct_size != sizeof(lynx_io_info_t)) {
        return LYNX_ABI_MISMATCH;
    }
    if (!schedule_is_valid(schedule)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (ranges_overlap(out_info, sizeof(lynx_io_info_t), schedule, schedule->total_storage_bytes)) {
        return LYNX_OVERLAP;
    }
    *out_info = schedule->info;
    return LYNX_SUCCESS;
}

/* ========================================================================== */
/* Execution Workspace Sizing: lynx_requirements                              */
/* ========================================================================== */

LYNX_API LynxResult LYNX_CALL lynx_requirements(
    const LynxPlan*       plan,
    LynxOperation         op,
    const lynx_io_plan_t* schedule,
    const lynx_ec_t*      ec,
    uint32_t              workers,
    size_t                descriptors,
    lynx_need_t*          out_need) {
    if (plan == nullptr || out_need == nullptr || workers == 0u ||
        op < LYNX_OP_ENCODE || op > LYNX_OP_PRIVATE) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(out_need, sizeof(lynx_need_t))) {
        return LYNX_OVERFLOW;
    }
    if (out_need->struct_size != sizeof(lynx_need_t)) {
        return LYNX_ABI_MISMATCH;
    }
    if (ec != nullptr) {
        const LynxResult ec_rc = validate_ec_mode(ec);
        if (ec_rc != LYNX_SUCCESS) {
            return ec_rc;
        }
    }
    if (!plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (schedule != nullptr) {
        const LynxResult mrc = check_plan_schedule_match(plan, schedule);
        if (mrc != LYNX_SUCCESS) {
            return mrc;
        }
    }
    if (ranges_overlap(out_need, sizeof(lynx_need_t), plan, plan_arena_bytes(plan)) ||
        (schedule != nullptr &&
         ranges_overlap(out_need, sizeof(lynx_need_t), schedule, schedule->total_storage_bytes)) ||
        (ec != nullptr && ranges_overlap(out_need, sizeof(lynx_need_t), ec, sizeof(lynx_ec_t)))) {
        return LYNX_OVERLAP;
    }

    const std::size_t shard_bytes = static_cast<std::size_t>(plan->shard_bytes);
    const std::size_t sub_bytes   = static_cast<std::size_t>(plan->subpacket_bytes);
    std::size_t shard_a64 = 0u;
    std::size_t desc_bytes = 0u;
    std::size_t desc_a64 = 0u;
    if (!checked_align64_sz(shard_bytes, &shard_a64) ||
        !checked_mul_sz(descriptors, 64u, &desc_bytes) ||
        !checked_align64_sz(desc_bytes, &desc_a64)) {
        return LYNX_OVERFLOW;
    }

    std::size_t eng_ws = 0u;
    std::size_t staging = 0u;
    std::size_t extra = 0u;

    switch (op) {
        case LYNX_OP_ENCODE: {
            if (lynx_clay_r6::is_clay_r6_profile(static_cast<LynxProfile>(plan->profile))) {
                eng_ws = lynx_clay_r6::clay_r6_engine_workspace_bytes(
                    &as_clay_r6_plan(plan)->engine, lynx_clay_r6::CLAY_R6_OP_ENCODE, 0u, workers);
                if (eng_ws == 0u) return LYNX_OVERFLOW;
            } else if (plan->family == LYNX_CODE_CLAY) {
                eng_ws = (workers > 1u)
                             ? lynx_clay::clay_engine_workspace_bytes_mt(
                                   &as_clay_plan(plan)->engine, lynx_clay::CLAY_ENGINE_OP_ENCODE,
                                   sub_bytes, 0u, workers)
                             : lynx_clay::clay_engine_workspace_bytes(
                                   &as_clay_plan(plan)->engine, lynx_clay::CLAY_ENGINE_OP_ENCODE, 0u);
                if (eng_ws == 0u) return LYNX_OVERFLOW;
            } else if (plan->family == LYNX_CODE_WIDE) {
                const LynxResult crc = (workers > 1u)
                                           ? lynx::cyclic::cyclic_engine_workspace_bytes_mt(
                                                 as_cyclic_plan(plan)->engine,
                                                 lynx::cyclic::CYCLIC_OP_ENCODE,
                                                 shard_bytes, workers, &eng_ws)
                                           : lynx::cyclic::cyclic_engine_workspace_bytes(
                                                 as_cyclic_plan(plan)->engine,
                                                 lynx::cyclic::CYCLIC_OP_ENCODE,
                                                 shard_bytes, &eng_ws);
                if (crc != LYNX_SUCCESS) return crc;
            } else {
                const std::size_t lrc_ws =
                    (workers > 1u)
                        ? query_lrc_mt_workspace(
                              as_lrc_plan(plan), lynx_internal::lrc::LRC_OP_ENCODE, shard_bytes, workers)
                        : as_lrc_plan(plan)->ws_encode;
                std::size_t lrc_p = 0u;
                if (lrc_ws == 0u ||
                    !checked_align64_sz(sizeof(lynx_internal::lrc::LrcPlan), &lrc_p) ||
                    !checked_add_sz(lrc_p, lrc_ws, &eng_ws)) {
                    return LYNX_OVERFLOW;
                }
            }
            if (descriptors > static_cast<std::size_t>(plan->n)) {
                if (!checked_mul_sz(static_cast<std::size_t>(plan->n), shard_a64, &staging)) {
                    return LYNX_OVERFLOW;
                }
            } else {
                staging = shard_a64; /* Covers single shared LYNX_ZERO buffer if needed */
            }
            {
                std::size_t enc_meta = 0u;
                if (!checked_align64_sz(static_cast<std::size_t>(plan->n) * 32u + 320u, &enc_meta) ||
                    !checked_add_sz(1024u, enc_meta, &extra)) {
                    return LYNX_OVERFLOW;
                }
            }
            break;
        }

        case LYNX_OP_VERIFY: {
            if (lynx_clay_r6::is_clay_r6_profile(static_cast<LynxProfile>(plan->profile))) {
                eng_ws = lynx_clay_r6::clay_r6_engine_workspace_bytes(
                    &as_clay_r6_plan(plan)->engine, lynx_clay_r6::CLAY_R6_OP_VERIFY, 0u, workers);
                if (eng_ws == 0u) return LYNX_OVERFLOW;
            } else if (plan->family == LYNX_CODE_CLAY) {
                eng_ws = (workers > 1u)
                             ? lynx_clay::clay_engine_workspace_bytes_mt(
                                   &as_clay_plan(plan)->engine, lynx_clay::CLAY_ENGINE_OP_VERIFY,
                                   sub_bytes, 0u, workers)
                             : lynx_clay::clay_engine_workspace_bytes(
                                   &as_clay_plan(plan)->engine, lynx_clay::CLAY_ENGINE_OP_VERIFY, 0u);
                if (eng_ws == 0u) return LYNX_OVERFLOW;
            } else if (plan->family == LYNX_CODE_WIDE) {
                const LynxResult crc = (workers > 1u)
                                           ? lynx::cyclic::cyclic_engine_workspace_bytes_mt(
                                                 as_cyclic_plan(plan)->engine,
                                                 lynx::cyclic::CYCLIC_OP_VERIFY,
                                                 shard_bytes, workers, &eng_ws)
                                           : lynx::cyclic::cyclic_engine_workspace_bytes(
                                                 as_cyclic_plan(plan)->engine,
                                                 lynx::cyclic::CYCLIC_OP_VERIFY,
                                                 shard_bytes, &eng_ws);
                if (crc != LYNX_SUCCESS) return crc;
            } else {
                const std::size_t lrc_ws =
                    (workers > 1u)
                        ? query_lrc_mt_workspace(
                              as_lrc_plan(plan), lynx_internal::lrc::LRC_OP_VERIFY, shard_bytes, workers)
                        : as_lrc_plan(plan)->ws_verify;
                std::size_t lrc_p = 0u;
                if (lrc_ws == 0u ||
                    !checked_align64_sz(sizeof(lynx_internal::lrc::LrcPlan), &lrc_p) ||
                    !checked_add_sz(lrc_p, lrc_ws, &eng_ws)) {
                    return LYNX_OVERFLOW;
                }
            }
            if (descriptors > static_cast<std::size_t>(plan->n)) {
                if (!checked_mul_sz(static_cast<std::size_t>(plan->n), shard_a64, &staging)) {
                    return LYNX_OVERFLOW;
                }
            } else {
                staging = shard_a64;
            }
            {
                std::size_t ver_meta = 0u;
                if (!checked_align64_sz(static_cast<std::size_t>(plan->n) * 32u + 192u, &ver_meta) ||
                    !checked_add_sz(1024u, ver_meta, &extra)) {
                    return LYNX_OVERFLOW;
                }
            }
            break;
        }

        case LYNX_OP_DIGEST: {
            std::size_t k_ro = 0u;
            if (!checked_mul_sz(static_cast<std::size_t>(plan->k), sizeof(lynx_ro_t), &k_ro) ||
                !checked_align64_sz(k_ro, &eng_ws)) {
                return LYNX_OVERFLOW;
            }
            staging = 0u;
            extra   = 512u;
            break;
        }

        case LYNX_OP_REPAIR:
        case LYNX_OP_PRIVATE: {
            const uint32_t rep_cnt = (schedule != nullptr)
                                         ? schedule->repair_erased_count
                                         : ((plan->family == LYNX_CODE_LRC)
                                                ? (plan->l + plan->r)
                                                : plan->r);
            const std::size_t ex_cnt = (schedule != nullptr)
                                           ? schedule->info.exact_count
                                           : (static_cast<std::size_t>(plan->n) *
                                              static_cast<std::size_t>(plan->alpha));
            const std::size_t src_cnt = (schedule != nullptr)
                                            ? schedule->info.source_count
                                            : ex_cnt;
            const std::size_t max_in = (ex_cnt > src_cnt) ? ex_cnt : src_cnt;

            std::size_t logical_b    = 0u;
            std::size_t source_b     = 0u;
            std::size_t max_slot_a64 = shard_a64;
            if (schedule != nullptr) {
                if (schedule->info.logical_bytes > static_cast<uint64_t>(SIZE_MAX) ||
                    schedule->info.physical_bytes > static_cast<uint64_t>(SIZE_MAX) ||
                    schedule->info.cached_bytes > static_cast<uint64_t>(SIZE_MAX)) {
                    return LYNX_OVERFLOW;
                }
                logical_b = static_cast<std::size_t>(schedule->info.logical_bytes);
                if (!checked_add_sz(static_cast<std::size_t>(schedule->info.physical_bytes),
                                    static_cast<std::size_t>(schedule->info.cached_bytes),
                                    &source_b)) {
                    return LYNX_OVERFLOW;
                }
                if (source_b < logical_b) {
                    source_b = logical_b;
                }
                std::size_t sum_src_a64 = 0u;
                for (std::size_t s = 0u; s < src_cnt; ++s) {
                    const uint64_t slen = schedule->info.sources[s].len;
                    if (slen > static_cast<uint64_t>(SIZE_MAX)) {
                        return LYNX_OVERFLOW;
                    }
                    std::size_t sa64 = 0u;
                    if (!checked_align64_sz(static_cast<std::size_t>(slen), &sa64) ||
                        !checked_add_sz(sum_src_a64, sa64, &sum_src_a64)) {
                        return LYNX_OVERFLOW;
                    }
                    if (sa64 > max_slot_a64) {
                        max_slot_a64 = sa64;
                    }
                }
                if (sum_src_a64 > source_b) {
                    source_b = sum_src_a64;
                }
                std::size_t sum_ex_a64 = 0u;
                for (std::size_t e = 0u; e < ex_cnt; ++e) {
                    const uint64_t elen = schedule->info.exact[e].len;
                    if (elen > static_cast<uint64_t>(SIZE_MAX)) {
                        return LYNX_OVERFLOW;
                    }
                    std::size_t ea64 = 0u;
                    if (!checked_align64_sz(static_cast<std::size_t>(elen), &ea64) ||
                        !checked_add_sz(sum_ex_a64, ea64, &sum_ex_a64)) {
                        return LYNX_OVERFLOW;
                    }
                    if (ea64 > max_slot_a64) {
                        max_slot_a64 = ea64;
                    }
                }
                if (sum_ex_a64 > source_b) {
                    source_b = sum_ex_a64;
                }
            } else {
                if (!checked_mul_sz(static_cast<std::size_t>(plan->n), shard_a64, &logical_b)) {
                    return LYNX_OVERFLOW;
                }
                source_b = logical_b;
            }

            /* Staging for targets + multi-piece/split input stitching + shared LYNX_ZERO + identity map. */
            std::size_t tgt_stage = 0u;
            std::size_t in_meta_b = 0u;
            std::size_t id_map_b  = 0u;
            std::size_t in_stitch = 0u;
            std::size_t slot_pad  = 0u;
            if (!checked_mul_sz(static_cast<std::size_t>(rep_cnt), shard_a64, &tgt_stage) ||
                !checked_mul_sz(max_in, sizeof(std::size_t) + sizeof(lynx_ro_t), &in_meta_b) ||
                !checked_mul_sz(ex_cnt, sizeof(lynx_source_t) + sizeof(lynx_piece_t), &id_map_b) ||
                !checked_mul_sz(max_in, 64u, &slot_pad) ||
                !checked_add_sz(source_b, max_slot_a64, &in_stitch) ||
                !checked_add_sz(in_stitch, slot_pad, &in_stitch)) {
                return LYNX_OVERFLOW;
            }
            if (!checked_align64_sz(in_meta_b, &in_meta_b) ||
                !checked_align64_sz(id_map_b, &id_map_b) ||
                !checked_align64_sz(in_stitch, &in_stitch)) {
                return LYNX_OVERFLOW;
            }

            const std::size_t want_cnt = (schedule != nullptr)
                                             ? static_cast<std::size_t>(schedule->wanted_count)
                                             : static_cast<std::size_t>(rep_cnt);
            const std::size_t min_in = (ex_cnt < src_cnt) ? ex_cnt : src_cnt;
            const std::size_t in_stage_need = (descriptors > min_in + want_cnt)
                                                  ? in_stitch
                                                  : max_slot_a64;

            if (!checked_add_sz(tgt_stage, in_stage_need, &staging)) {
                return LYNX_OVERFLOW;
            }
            std::size_t rep_meta = 0u;
            if (!checked_align64_sz(static_cast<std::size_t>(rep_cnt) * 57u + 320u, &rep_meta) ||
                !checked_add_sz(in_meta_b, id_map_b, &extra) ||
                !checked_add_sz(extra, rep_meta, &extra) ||
                !checked_add_sz(extra, 1024u, &extra)) {
                return LYNX_OVERFLOW;
            }

            if (lynx_clay_r6::is_clay_r6_profile(static_cast<LynxProfile>(plan->profile))) {
                eng_ws = lynx_clay_r6::clay_r6_engine_coalesced_repair_workspace_bytes(
                    &as_clay_r6_plan(plan)->engine, rep_cnt, true, workers);
                if (eng_ws == 0u) return LYNX_OVERFLOW;
            } else if (plan->family == LYNX_CODE_CLAY) {
                eng_ws = (workers > 1u)
                             ? lynx_clay::clay_engine_coalesced_repair_workspace_bytes_mt(
                                   &as_clay_plan(plan)->engine,
                                   sub_bytes,
                                   rep_cnt,
                                   ex_cnt,
                                   logical_b,
                                   true,
                                   workers)
                             : lynx_clay::clay_engine_coalesced_repair_workspace_bytes(
                                   &as_clay_plan(plan)->engine,
                                   sub_bytes,
                                   rep_cnt,
                                   ex_cnt,
                                   logical_b,
                                   true);
                if (eng_ws == 0u) {
                    return LYNX_OVERFLOW;
                }
            } else if (plan->family == LYNX_CODE_WIDE) {
                const lynx::cyclic::CyclicEnginePlan& cyc = as_cyclic_plan(plan)->engine;
                if (schedule != nullptr) {
                    lynx_internal::io::CoalesceOutputs tmp_co{};
                    tmp_co.exact        = const_cast<lynx_range_t*>(schedule->info.exact);
                    tmp_co.exact_cap    = schedule->info.exact_count;
                    tmp_co.exact_count  = schedule->info.exact_count;
                    tmp_co.sources      = const_cast<lynx_source_t*>(schedule->info.sources);
                    tmp_co.sources_cap  = schedule->info.source_count;
                    tmp_co.source_count = schedule->info.source_count;
                    tmp_co.map          = const_cast<lynx_piece_t*>(schedule->info.map);
                    tmp_co.map_cap      = schedule->info.map_count;
                    tmp_co.map_count    = schedule->info.map_count;
                    const LynxResult crc = (workers > 1u)
                                               ? lynx::cyclic::cyclic_engine_repair_from_sources_workspace_bytes_mt(
                                                     cyc, rep_cnt, &tmp_co, shard_bytes, workers, &eng_ws)
                                               : lynx::cyclic::cyclic_engine_repair_from_sources_workspace_bytes(
                                                     cyc, rep_cnt, &tmp_co, shard_bytes, &eng_ws);
                    if (crc != LYNX_SUCCESS) return crc;
                } else {
                    std::size_t base_rep = 0u;
                    const LynxResult crc = (workers > 1u)
                                               ? lynx::cyclic::cyclic_engine_workspace_bytes_mt(
                                                     cyc, lynx::cyclic::CYCLIC_OP_REPAIR, shard_bytes, workers, &base_rep)
                                               : lynx::cyclic::cyclic_engine_workspace_bytes(
                                                     cyc, lynx::cyclic::CYCLIC_OP_REPAIR, shard_bytes, &base_rep);
                    if (crc != LYNX_SUCCESS) return crc;
                    std::size_t sub_ptrs = 0u;
                    if (!checked_mul_sz(static_cast<std::size_t>(plan->n) * plan->alpha,
                                        sizeof(const uint8_t*), &sub_ptrs) ||
                        !checked_align64_sz(sub_ptrs, &sub_ptrs) ||
                        !checked_add_sz(base_rep, sub_ptrs, &eng_ws) ||
                        !checked_add_sz(eng_ws, logical_b, &eng_ws)) {
                        return LYNX_OVERFLOW;
                    }
                }
                /* Also ensure exact-slot assembly headroom if caller switches to EXACT_SLOTS. */
                std::size_t ex_pad = 0u;
                if (!checked_mul_sz(ex_cnt, 64u, &ex_pad) ||
                    !checked_add_sz(eng_ws, ex_pad, &eng_ws) ||
                    !checked_add_sz(eng_ws, logical_b, &eng_ws)) {
                    return LYNX_OVERFLOW;
                }
            } else {
                const std::size_t lrc_ws =
                    (workers > 1u)
                        ? query_lrc_mt_workspace(
                              as_lrc_plan(plan), lynx_internal::lrc::LRC_OP_REPAIR_SUBPKT, shard_bytes, workers)
                        : as_lrc_plan(plan)->ws_repair;
                if (lrc_ws == 0u) {
                    return LYNX_OVERFLOW;
                }
                std::size_t lrc_p = 0u;
                std::size_t ex_ro_b = 0u;
                std::size_t h_ptrs = 0u;
                std::size_t ex_pad = 0u;
                if (!checked_align64_sz(sizeof(lynx_internal::lrc::LrcPlan), &lrc_p) ||
                    !checked_mul_sz(ex_cnt, sizeof(lynx_ro_t), &ex_ro_b) ||
                    !checked_align64_sz(ex_ro_b, &ex_ro_b) ||
                    !checked_mul_sz(static_cast<std::size_t>(plan->n) * plan->alpha,
                                    sizeof(const uint8_t*), &h_ptrs) ||
                    !checked_align64_sz(h_ptrs, &h_ptrs) ||
                    !checked_mul_sz(ex_cnt, 64u, &ex_pad)) {
                    return LYNX_OVERFLOW;
                }
                eng_ws = lrc_p;
                if (!checked_add_sz(eng_ws, ex_ro_b, &eng_ws) ||
                    !checked_add_sz(eng_ws, h_ptrs, &eng_ws) ||
                    !checked_add_sz(eng_ws, logical_b, &eng_ws) ||
                    !checked_add_sz(eng_ws, ex_pad, &eng_ws) ||
                    !checked_add_sz(eng_ws, lrc_ws, &eng_ws)) {
                    return LYNX_OVERFLOW;
                }
            }
            break;
        }

        case LYNX_OP_LOCATE:
        case LYNX_OP_CORRECT: {
            if (ec != nullptr) {
                if (ec->mode == LYNX_EC_AUTH_MK) {
                    return LYNX_UNSUPPORTED;
                }
                if (ec->mode == LYNX_EC_AUTH_PMDS && (plan->info.caps & LYNX_CAP_AUTH_PMDS) == 0u) {
                    return LYNX_UNSUPPORTED;
                }
                if (plan->profile == LYNX_PROFILE_TRANSPOSE_FLAT_T16 && ec->max_errors > 0u) {
                    return LYNX_UNSUPPORTED;
                }
            }
            if (!checked_mul_sz(static_cast<std::size_t>(plan->n), shard_a64, &staging)) {
                return LYNX_OVERFLOW;
            }
            if (lynx_clay_r6::is_clay_r6_profile(static_cast<LynxProfile>(plan->profile))) {
                const lynx_clay_r6::ClayR6EnginePlan& reng = as_clay_r6_plan(plan)->engine;
                const std::size_t bdd_ws = lynx_clay_r6::clay_r6_engine_workspace_bytes(
                    &reng, lynx_clay_r6::CLAY_R6_OP_CORRECT_BDD, plan->r, 1u);
                const std::size_t ver_ws = lynx_clay_r6::clay_r6_engine_workspace_bytes(
                    &reng, lynx_clay_r6::CLAY_R6_OP_VERIFY, 0u, workers);
                const std::size_t dec_ws = lynx_clay_r6::clay_r6_engine_workspace_bytes(
                    &reng, lynx_clay_r6::CLAY_R6_OP_DECODE, plan->r, workers);
                if (bdd_ws == 0u || ver_ws == 0u || dec_ws == 0u) return LYNX_OVERFLOW;
                eng_ws = (bdd_ws > ver_ws) ? bdd_ws : ver_ws;
                if (dec_ws > eng_ws) eng_ws = dec_ws;
            } else if (plan->family == LYNX_CODE_CLAY) {
                const std::size_t bdd_ws = lynx_clay::clay_workspace_bytes(
                    &as_clay_plan(plan)->engine.base, lynx_clay::CLAY_OP_CORRECT);
                const std::size_t ver_ws =
                    (workers > 1u)
                        ? lynx_clay::clay_engine_workspace_bytes_mt(
                              &as_clay_plan(plan)->engine, lynx_clay::CLAY_ENGINE_OP_VERIFY,
                              sub_bytes, 0u, workers)
                        : lynx_clay::clay_engine_workspace_bytes(
                              &as_clay_plan(plan)->engine, lynx_clay::CLAY_ENGINE_OP_VERIFY, 0u);
                if (ver_ws == 0u) return LYNX_OVERFLOW;
                eng_ws = (bdd_ws > ver_ws) ? bdd_ws : ver_ws;
                if (workers > 1u) {
                    const std::size_t dec_ws = lynx_clay::clay_engine_workspace_bytes_mt(
                        &as_clay_plan(plan)->engine, lynx_clay::CLAY_ENGINE_OP_DECODE,
                        sub_bytes, plan->r, workers);
                    if (dec_ws == 0u) return LYNX_OVERFLOW;
                    if (dec_ws > eng_ws) eng_ws = dec_ws;
                }
            } else if (plan->family == LYNX_CODE_WIDE) {
                const lynx::cyclic::CyclicEngineOp cop =
                    (plan->profile == LYNX_PROFILE_TRANSPOSE_FLAT_T16)
                        ? lynx::cyclic::CYCLIC_OP_DECODE_ERASURES
                        : lynx::cyclic::CYCLIC_OP_DECODE_BDD;
                const LynxResult crc =
                    (workers > 1u && cop == lynx::cyclic::CYCLIC_OP_DECODE_ERASURES)
                        ? lynx::cyclic::cyclic_engine_workspace_bytes_mt(
                              as_cyclic_plan(plan)->engine, cop, shard_bytes, workers, &eng_ws)
                        : lynx::cyclic::cyclic_engine_workspace_bytes(
                              as_cyclic_plan(plan)->engine, cop, shard_bytes, &eng_ws);
                if (crc != LYNX_SUCCESS) return crc;
            } else {
                std::size_t lrc_p = 0u;
                std::size_t sub_need = as_lrc_plan(plan)->ws_locate;
                if (workers > 1u) {
                    const std::size_t dec_mt = query_lrc_mt_workspace(
                        as_lrc_plan(plan), lynx_internal::lrc::LRC_OP_DECODE, shard_bytes, workers);
                    const std::size_t ver_mt = query_lrc_mt_workspace(
                        as_lrc_plan(plan), lynx_internal::lrc::LRC_OP_VERIFY, shard_bytes, workers);
                    if (dec_mt == 0u || ver_mt == 0u) return LYNX_OVERFLOW;
                    if (dec_mt > sub_need) sub_need = dec_mt;
                    if (ver_mt > sub_need) sub_need = ver_mt;
                }
                if (!checked_align64_sz(sizeof(lynx_internal::lrc::LrcPlan), &lrc_p) ||
                    !checked_add_sz(lrc_p, sub_need, &eng_ws)) {
                    return LYNX_OVERFLOW;
                }
            }
            {
                std::size_t ec_meta = 0u;
                constexpr std::size_t kCyclicErrNodesBytes =
                    static_cast<std::size_t>(lynx::cyclic::kMaxParity) * sizeof(uint32_t) + 64u;
                if (!checked_align64_sz(static_cast<std::size_t>(plan->n) * 78u + 576u + kCyclicErrNodesBytes,
                                        &ec_meta) ||
                    !checked_add_sz(1024u, ec_meta, &extra)) {
                    return LYNX_OVERFLOW;
                }
            }
            break;
        }

        default:
            return LYNX_UNSUPPORTED;
    }

    std::size_t ws_total = 0u;
    if (!checked_add_sz(eng_ws, staging, &ws_total) ||
        !checked_add_sz(ws_total, desc_a64, &ws_total) ||
        !checked_add_sz(ws_total, extra, &ws_total) ||
        !checked_align64_sz(ws_total, &ws_total)) {
        return LYNX_OVERFLOW;
    }

    lynx_need_t need{};
    need.struct_size     = static_cast<uint32_t>(sizeof(lynx_need_t));
    need.alignment       = LYNX_ALIGNMENT;
    need.workspace_bytes = ws_total;
    need.staging_bytes   = staging;
    need.state_bytes     = 0u;
    *out_need = need;
    return LYNX_SUCCESS;
}

/* ========================================================================== */
/* Core Layer 1: Encode, Plan Repair, Repair From Slices, Verify, Locate/Heal */
/* ========================================================================== */

LYNX_API LynxResult LYNX_CALL lynx_encode(
    const LynxPlan*    plan,
    const lynx_in_t*   in,
    const lynx_out_t*  out,
    const lynx_exec_t* exec) {
    if (plan == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_out(out);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;

    if (!plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (in->space != LYNX_EXACT_SLOTS || out->flags != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (exec->auth != nullptr) {
        rc = lynx_internal::integrity::validate_ec_auth_preread(LYNX_EC_BOUNDED_DISTANCE, exec->auth);
        if (rc != LYNX_SUCCESS) return rc;
    }

    rc = preflight_io_overlaps(plan, nullptr, in, out, exec, nullptr, 0u, nullptr, 0u);
    if (rc != LYNX_SUCCESS) return rc;

    const std::size_t shard_bytes = static_cast<std::size_t>(plan->shard_bytes);
    const std::size_t sub_bytes   = static_cast<std::size_t>(plan->subpacket_bytes);
    const uint32_t    k           = plan->k;
    const uint32_t    par_cnt     = plan->l + plan->r;

    BumpArena arena = make_bump_arena(exec->workspace.data, exec->workspace.bytes);

    auto* in_lens = static_cast<std::size_t*>(
        bump_alloc_pod(arena, static_cast<std::size_t>(k) * sizeof(std::size_t)));
    auto* in_ro = static_cast<lynx_ro_t*>(
        bump_alloc_pod(arena, static_cast<std::size_t>(k) * sizeof(lynx_ro_t)));
    auto* par_ptrs = static_cast<uint8_t**>(
        bump_alloc_pod(arena, static_cast<std::size_t>(par_cnt) * sizeof(uint8_t*)));
    auto* par_staged = static_cast<uint8_t*>(
        bump_alloc_pod(arena, static_cast<std::size_t>(par_cnt) * sizeof(uint8_t)));
    auto* data_ptrs = static_cast<const uint8_t**>(
        bump_alloc_pod(arena, static_cast<std::size_t>(k) * sizeof(const uint8_t*)));
    if ((k > 0u && (in_lens == nullptr || in_ro == nullptr || data_ptrs == nullptr)) ||
        (par_cnt > 0u && (par_ptrs == nullptr || par_staged == nullptr))) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    for (uint32_t i = 0u; i < k; ++i) {
        in_lens[i] = shard_bytes;
    }
    rc = materialize_inputs(in, k, in_lens, nullptr, arena, in_ro);
    if (rc != LYNX_SUCCESS) return rc;

    /* Optional pre-encode input authentication BEFORE writing any parity output! */
    if (exec->auth != nullptr) {
        rc = lynx_internal::integrity::verify_stripe_digest(
            plan->info.wire_hash, exec->auth, in_ro, k, shard_bytes);
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
    }

    rc = prepare_outputs(out, par_cnt, shard_bytes, false, false, arena, par_ptrs, par_staged);
    if (rc != LYNX_SUCCESS) return rc;

    for (uint32_t i = 0u; i < k; ++i) {
        data_ptrs[i] = static_cast<const uint8_t*>(in_ro[i].data);
    }

    if (lynx_clay_r6::is_clay_r6_profile(static_cast<LynxProfile>(plan->profile))) {
        void* sub_ws = nullptr;
        std::size_t sub_ws_bytes = 0u;
        bump_remaining(arena, &sub_ws, &sub_ws_bytes);
        if (sub_ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
        rc = lynx_clay_r6::clay_r6_engine_encode_mt(
            &as_clay_r6_plan(plan)->engine, data_ptrs, par_ptrs, exec, sub_ws, sub_ws_bytes);
    } else if (plan->family == LYNX_CODE_CLAY) {
        void* sub_ws = nullptr;
        std::size_t sub_ws_bytes = 0u;
        bump_remaining(arena, &sub_ws, &sub_ws_bytes);
        if (sub_ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
        rc = lynx_clay::clay_engine_encode_mt(
            &as_clay_plan(plan)->engine, data_ptrs, par_ptrs, sub_bytes, exec, sub_ws, sub_ws_bytes);
    } else if (plan->family == LYNX_CODE_WIDE) {
        void* sub_ws = nullptr;
        std::size_t sub_ws_bytes = 0u;
        bump_remaining(arena, &sub_ws, &sub_ws_bytes);
        if (sub_ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
        rc = lynx::cyclic::cyclic_engine_encode_mt(
            as_cyclic_plan(plan)->engine, data_ptrs, par_ptrs, shard_bytes, exec, sub_ws, sub_ws_bytes);
    } else {
        lynx_internal::lrc::LrcPlan* lrc_plan = nullptr;
        rc = alloc_and_init_lrc_plan(as_lrc_plan(plan), arena, &lrc_plan);
        if (rc != LYNX_SUCCESS) return rc;
        void* sub_ws = nullptr;
        std::size_t sub_ws_bytes = 0u;
        bump_remaining(arena, &sub_ws, &sub_ws_bytes);
        if (sub_ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
        rc = lynx_internal::lrc::lrc_encode_mt(
            lrc_plan, plan->kt, data_ptrs, par_ptrs, par_ptrs + plan->l,
            shard_bytes, exec, sub_ws, sub_ws_bytes);
    }

    if (rc == LYNX_SUCCESS) {
        scatter_outputs(out, par_cnt, shard_bytes, par_ptrs, par_staged, nullptr);
    }
    return rc;
}

LYNX_API LynxResult LYNX_CALL lynx_plan_repair(
    const LynxPlan*              plan,
    const lynx_repair_request_t* request,
    const lynx_io_limits_t*      limits,
    lynx_build_t*                build) {
    if (plan == nullptr || request == nullptr) return LYNX_INVALID_ARGUMENT;
    if (!addr_range_valid(request, sizeof(lynx_repair_request_t))) return LYNX_OVERFLOW;
    if (request->struct_size != sizeof(lynx_repair_request_t)) return LYNX_ABI_MISMATCH;

    constexpr uint32_t kRepairFlagMask =
        static_cast<uint32_t>(LYNX_WITNESS | LYNX_WHOLE_HELPERS | LYNX_EQUAL_PACKED);
    if (request->method == 3u || request->method == 5u || request->method > LYNX_MULTI ||
        request->objective < LYNX_MIN_COST || request->objective > LYNX_MIN_BYTES ||
        request->trust < LYNX_TRUST_INPUTS || request->trust > LYNX_REQUIRE_LEAVES ||
        request->route > LYNX_RACK_TREE ||
        (request->flags & ~kRepairFlagMask) != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }

    /* wanted MUST be a nonempty subset of unavailable (lynx.h). */
    uint64_t wanted_any = 0u;
    for (std::size_t i = 0u; i < 4u; ++i) {
        wanted_any |= request->wanted.words[i];
        if ((request->wanted.words[i] & ~request->unavailable.words[i]) != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
    }
    if (wanted_any == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }

    LynxResult rc = check_elem_span(request->targets, request->target_count, sizeof(lynx_range_t), true);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_limits(limits);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_build(build);
    if (rc != LYNX_SUCCESS) return rc;

    if (!plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }

    if (mask_has_bits_ge(request->unavailable, plan->n) ||
        mask_has_bits_ge(request->wanted, plan->n) ||
        mask_has_bits_ge(request->slow, plan->n)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (request->route != LYNX_DIRECT && request->route != LYNX_STAR) {
        return LYNX_UNSUPPORTED;
    }
    if (request->target_count > 0u) {
        return LYNX_UNSUPPORTED; /* Sub-shard degraded range read is deferred */
    }
    if (request->leaf_bytes != 0u &&
        static_cast<uint64_t>(request->leaf_bytes) != plan->shard_bytes) {
        return LYNX_UNSUPPORTED; /* Sub-shard leaf granularity is deferred */
    }

    const uint32_t unavail_cnt = mask_count_bits(request->unavailable, plan->n);
    const uint32_t wanted_cnt  = mask_count_bits(request->wanted, plan->n);

    if ((request->flags & LYNX_WITNESS) != 0u) {
        if (!plan_supports_witness(plan) ||
            unavail_cnt != 1u ||
            request->method == LYNX_FULL) {
            return LYNX_UNSUPPORTED;
        }
    }
    if (request->method == LYNX_PROJECTED) {
        return LYNX_UNSUPPORTED;
    }
    if (request->method == LYNX_SINGLE && unavail_cnt != 1u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (request->method == LYNX_PAIR) {
        if (unavail_cnt != 2u) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (plan->profile != LYNX_PROFILE_TRANSPOSE_FLAT_T16 &&
            !lynx_clay_r6::is_clay_r6_profile(static_cast<LynxProfile>(plan->profile)) &&
            !plan_supports_clay_pair16(plan) &&
            plan->family != LYNX_CODE_LRC) {
            return LYNX_UNSUPPORTED;
        }
    }
    if (request->method == LYNX_LOCAL_GROUP && plan->family != LYNX_CODE_LRC) {
        return LYNX_UNSUPPORTED;
    }

    /* MDS / LRC hard erasure-count capacity checks (allow LRC local subsets when unavail_cnt > l + r). */
    if ((plan->family == LYNX_CODE_CLAY || plan->family == LYNX_CODE_WIDE) &&
        unavail_cnt > plan->r) {
        return LYNX_UNCORRECTABLE;
    }
    if (plan->family == LYNX_CODE_LRC) {
        if (wanted_cnt > plan->l + plan->r ||
            (wanted_cnt == unavail_cnt && unavail_cnt > plan->l + plan->r)) {
            return LYNX_UNCORRECTABLE;
        }
    }

    /* Validate overlap of build struct & arenas against all read-only metadata. */
    const std::size_t reg_cnt = (limits != nullptr) ? limits->region_count : 0u;
    const std::size_t res_cnt = (limits != nullptr) ? limits->resident_count : 0u;
    const std::size_t cst_cnt = (limits != nullptr) ? limits->cost_count : 0u;
    const ByteSpan ro_spans[8] = {
        {plan, plan_arena_bytes(plan)},
        {plan->kt, sizeof(*plan->kt)},
        {request, sizeof(lynx_repair_request_t)},
        {request->targets, request->target_count * sizeof(lynx_range_t)},
        {limits, (limits != nullptr) ? sizeof(lynx_io_limits_t) : 0u},
        {(limits != nullptr) ? limits->regions : nullptr, reg_cnt * sizeof(lynx_region_t)},
        {(limits != nullptr) ? limits->resident : nullptr, res_cnt * sizeof(lynx_range_t)},
        {(limits != nullptr) ? limits->costs : nullptr, cst_cnt * sizeof(lynx_cost_t)},
    };
    if (span_overlaps_list(build, sizeof(lynx_build_t), ro_spans, 8u)) {
        return LYNX_OVERLAP;
    }

    /* Compute worst-case bounds & required build scratch. */
    std::size_t max_raw_ranges = 0u;
    if (lynx_clay_r6::is_clay_r6_profile(static_cast<LynxProfile>(plan->profile))) {
        max_raw_ranges = lynx_clay_r6::clay_r6_max_raw_ranges(&as_clay_r6_plan(plan)->engine);
    } else if (plan->family == LYNX_CODE_CLAY) {
        max_raw_ranges = clay_max_raw_ranges(as_clay_plan(plan)->engine.base.geom);
    } else if (plan->family == LYNX_CODE_WIDE) {
        std::size_t c_ex = 0u, c_src = 0u, c_map = 0u;
        rc = lynx::cyclic::cyclic_engine_plan_repair_bounds(
            as_cyclic_plan(plan)->engine, unavail_cnt, &c_ex, &c_src, &c_map);
        if (rc != LYNX_SUCCESS) return rc;
        max_raw_ranges = c_ex;
    } else {
        max_raw_ranges = static_cast<std::size_t>(plan->n) * static_cast<std::size_t>(plan->alpha);
    }

    /* P0-5: Clamp default sector alignment on non-4K shard_bytes for clay_r6 when limits == nullptr */
    lynx_io_limits_t r6_def_limits{};
    const lynx_io_limits_t* eff_limits = limits;
    const bool is_r6 = lynx_clay_r6::is_clay_r6_profile(static_cast<LynxProfile>(plan->profile));
    if (is_r6 && limits == nullptr && (plan->shard_bytes & UINT64_C(4095)) != 0u) {
        r6_def_limits.struct_size  = static_cast<uint32_t>(sizeof(lynx_io_limits_t));
        r6_def_limits.policy       = LYNX_IO_MIN_BYTES;
        r6_def_limits.sector_bytes = static_cast<uint32_t>(
            plan->shard_bytes & (~plan->shard_bytes + UINT64_C(1)));
        eff_limits = &r6_def_limits;
    }

    std::size_t max_exact = 0u, max_sources = 0u, max_map = 0u;
    rc = compute_coalesce_bounds(plan, max_raw_ranges, eff_limits, &max_exact, &max_sources, &max_map);
    if (rc != LYNX_SUCCESS) return rc;

    std::size_t extra_eng_b = 0u;
    if (is_r6) {
        extra_eng_b = lynx_clay_r6::clay_r6_engine_prepared_io_plan_bytes(
            &as_clay_r6_plan(plan)->engine, unavail_cnt);
        if (extra_eng_b == 0u) return LYNX_OVERFLOW;
    } else if (plan->family == LYNX_CODE_CLAY) {
        extra_eng_b = lynx_clay::clay_engine_prepared_io_plan_bytes(
            &as_clay_plan(plan)->engine, unavail_cnt);
    } else if (plan->family == LYNX_CODE_LRC) {
        extra_eng_b = lrc_prepared_io_plan_bytes();
        if (extra_eng_b == 0u) return LYNX_OVERFLOW;
    }

    std::size_t bound_storage = 0u;
    if (!calc_io_plan_storage_bytes(reg_cnt, max_exact, max_sources, max_map, wanted_cnt, extra_eng_b, &bound_storage)) {
        return LYNX_OVERFLOW;
    }

    const std::size_t a2_ws = lynx_internal::io::coalesce_scratch_bytes(
        max_exact, res_cnt, reg_cnt, max_sources);
    if (a2_ws == SIZE_MAX) {
        return LYNX_OVERFLOW;
    }

    std::size_t eng_plan_ws = 0u;
    const uint32_t coal_flags = request->flags & (LYNX_WHOLE_HELPERS | LYNX_EQUAL_PACKED);
    if (is_r6) {
        const std::size_t r6_ws = lynx_clay_r6::clay_r6_engine_plan_repair_workspace_bytes(
            &as_clay_r6_plan(plan)->engine, eff_limits, max_sources);
        const std::size_t prep_ws = lynx_clay_r6::clay_r6_engine_prepare_io_plan_scratch_bytes(
            &as_clay_r6_plan(plan)->engine, unavail_cnt);
        if (r6_ws == 0u || prep_ws == 0u) return LYNX_OVERFLOW;
        std::size_t raw_b = 0u, full_ws = 0u;
        if (!checked_mul_sz(max_exact, sizeof(lynx_range_t), &raw_b) ||
            !checked_align64_sz(raw_b, &raw_b) ||
            !checked_add_sz(raw_b, a2_ws, &full_ws)) {
            return LYNX_OVERFLOW;
        }
        eng_plan_ws = (r6_ws > full_ws) ? r6_ws : full_ws;
        if (prep_ws > eng_plan_ws) eng_plan_ws = prep_ws;
    } else if (plan->family == LYNX_CODE_CLAY) {
        const std::size_t clay_ws = lynx_clay::clay_engine_plan_repair_workspace_bytes(
            &as_clay_plan(plan)->engine, limits, max_sources);
        if (clay_ws == 0u) return LYNX_OVERFLOW;
        std::size_t raw_b = 0u, full_ws = 0u;
        if (!checked_mul_sz(max_exact, sizeof(lynx_range_t), &raw_b) ||
            !checked_align64_sz(raw_b, &raw_b) ||
            !checked_add_sz(raw_b, a2_ws, &full_ws)) {
            return LYNX_OVERFLOW;
        }
        eng_plan_ws = (clay_ws > full_ws) ? clay_ws : full_ws;
    } else if (plan->family == LYNX_CODE_WIDE) {
        std::size_t cyc_nolim_ws = 0u;
        rc = cyclic_plan_repair_ws_bound(
            plan, request->unavailable, request->method, coal_flags, &cyc_nolim_ws);
        if (rc != LYNX_SUCCESS) return rc;
        const std::size_t work_ws = (cyc_nolim_ws > a2_ws) ? cyc_nolim_ws : a2_ws;
        if (limits != nullptr) {
            std::size_t step_a_ex_b = 0u;
            if (!checked_mul_sz(max_exact, sizeof(lynx_range_t), &step_a_ex_b) ||
                !checked_align64_sz(step_a_ex_b, &step_a_ex_b) ||
                !checked_add_sz(step_a_ex_b, work_ws, &eng_plan_ws)) {
                return LYNX_OVERFLOW;
            }
        } else {
            eng_plan_ws = work_ws;
        }
    } else {
        std::size_t lrc_p = 0u, rp_a = 0u, raw_b = 0u;
        if (!checked_align64_sz(sizeof(lynx_internal::lrc::LrcPlan), &lrc_p) ||
            !checked_align64_sz(sizeof(lynx_internal::lrc::LrcRepairPlan), &rp_a) ||
            !checked_mul_sz(max_exact, sizeof(lynx_range_t), &raw_b) ||
            !checked_align64_sz(raw_b, &raw_b) ||
            !checked_add_sz(lrc_p, rp_a, &eng_plan_ws) ||
            !checked_add_sz(eng_plan_ws, raw_b, &eng_plan_ws) ||
            !checked_add_sz(eng_plan_ws, a2_ws, &eng_plan_ws)) {
            return LYNX_OVERFLOW;
        }
    }

    std::size_t tmp_ex_b = 0u, tmp_src_b = 0u, tmp_map_b = 0u, node_arr_b = 0u, node_meta_b = 0u, bound_scratch = 0u;
    if (!checked_mul_sz(max_exact, sizeof(lynx_range_t), &tmp_ex_b) ||
        !checked_align64_sz(tmp_ex_b, &tmp_ex_b) ||
        !checked_mul_sz(max_sources, sizeof(lynx_source_t), &tmp_src_b) ||
        !checked_align64_sz(tmp_src_b, &tmp_src_b) ||
        !checked_mul_sz(max_map, sizeof(lynx_piece_t), &tmp_map_b) ||
        !checked_align64_sz(tmp_map_b, &tmp_map_b) ||
        !checked_mul_sz(static_cast<std::size_t>(plan->n), sizeof(uint32_t), &node_arr_b) ||
        !checked_align64_sz(node_arr_b, &node_arr_b) ||
        !checked_mul_sz(node_arr_b, 3u, &node_meta_b) ||
        !checked_add_sz(tmp_ex_b, tmp_src_b, &bound_scratch) ||
        !checked_add_sz(bound_scratch, tmp_map_b, &bound_scratch) ||
        !checked_add_sz(bound_scratch, node_meta_b, &bound_scratch) ||
        !checked_add_sz(bound_scratch, eng_plan_ws, &bound_scratch) ||
        !checked_add_sz(bound_scratch, 512u, &bound_scratch) ||
        !checked_align64_sz(bound_scratch, &bound_scratch)) {
        return LYNX_OVERFLOW;
    }

    if (build->mode == LYNX_BOUND) {
        build->storage_bytes = bound_storage;
        build->scratch_bytes = bound_scratch;
        return LYNX_SUCCESS;
    }

    /* LYNX_MEASURE / LYNX_BUILD: validate scratch & (if BUILD) storage overlap BEFORE writing! */
    if (build->scratch.data == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (build->scratch.bytes < bound_scratch) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (ranges_overlap(build->scratch.data, build->scratch.bytes, build, sizeof(lynx_build_t)) ||
        span_overlaps_list(build->scratch.data, build->scratch.bytes, ro_spans, 8u)) {
        return LYNX_OVERLAP;
    }
    if (build->mode == LYNX_BUILD) {
        if (build->storage.data == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (ranges_overlap(build->storage.data, build->storage.bytes, build, sizeof(lynx_build_t)) ||
            ranges_overlap(build->storage.data, build->storage.bytes,
                           build->scratch.data, build->scratch.bytes) ||
            span_overlaps_list(build->storage.data, build->storage.bytes, ro_spans, 8u)) {
            return LYNX_OVERLAP;
        }
    }

    BumpArena sc_arena = make_bump_arena(build->scratch.data, build->scratch.bytes);
    auto* tmp_exact = static_cast<lynx_range_t*>(
        bump_alloc_zero(sc_arena, max_exact * sizeof(lynx_range_t)));
    auto* tmp_sources = static_cast<lynx_source_t*>(
        bump_alloc_zero(sc_arena, max_sources * sizeof(lynx_source_t)));
    auto* tmp_map = static_cast<lynx_piece_t*>(
        bump_alloc_zero(sc_arena, max_map * sizeof(lynx_piece_t)));
    if (tmp_exact == nullptr || tmp_sources == nullptr || tmp_map == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    lynx_internal::io::CoalesceOutputs co{};
    co.exact       = tmp_exact;
    co.exact_cap   = max_exact;
    co.sources     = tmp_sources;
    co.sources_cap = max_sources;
    co.map         = tmp_map;
    co.map_cap     = max_map;

    auto* unavail_nodes = static_cast<uint32_t*>(
        bump_alloc_pod(sc_arena, static_cast<std::size_t>(plan->n) * sizeof(uint32_t)));
    auto* wanted_nodes = static_cast<uint32_t*>(
        bump_alloc_pod(sc_arena, static_cast<std::size_t>(plan->n) * sizeof(uint32_t)));
    auto* repair_erased = static_cast<uint32_t*>(
        bump_alloc_pod(sc_arena, static_cast<std::size_t>(plan->n) * sizeof(uint32_t)));
    if (unavail_nodes == nullptr || wanted_nodes == nullptr || repair_erased == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    (void)mask_extract_sorted(request->unavailable, plan->n, unavail_nodes);
    (void)mask_extract_sorted(request->wanted, plan->n, wanted_nodes);
    uint32_t repair_erased_cnt = unavail_cnt;
    for (uint32_t i = 0u; i < unavail_cnt; ++i) {
        repair_erased[i] = unavail_nodes[i];
    }
    LynxRepairMode resolved_method = LYNX_FULL;
    uint32_t       provenance_tag  = 0u;

    if (lynx_clay_r6::is_clay_r6_profile(static_cast<LynxProfile>(plan->profile))) {
        void* sub_sc = nullptr;
        std::size_t sub_sc_bytes = 0u;
        bump_remaining(sc_arena, &sub_sc, &sub_sc_bytes);
        lynx_clay_r6::ClayR6RepairPlanRequest rreq{};
        rreq.erased_nodes  = repair_erased;
        rreq.num_erased    = repair_erased_cnt;
        rreq.request_flags = coal_flags;
        rreq.method        = request->method;
        rreq.reserved0     = 0u;
        rreq.slow_mask     = request->slow;
        rreq.limits        = eff_limits;
        rc = lynx_clay_r6::clay_r6_engine_plan_repair(
            &as_clay_r6_plan(plan)->engine, &rreq, sub_sc, sub_sc_bytes, &co, &resolved_method);
    } else if (plan->family == LYNX_CODE_CLAY) {
        void* sub_sc = nullptr;
        std::size_t sub_sc_bytes = 0u;
        bump_remaining(sc_arena, &sub_sc, &sub_sc_bytes);
        lynx_clay::ClayRepairPlanRequest creq{};
        creq.erased_nodes    = repair_erased;
        creq.num_erased      = repair_erased_cnt;
        creq.request_flags   = (request->method == LYNX_FULL && repair_erased_cnt == 1u)
                                   ? (coal_flags | static_cast<uint32_t>(LYNX_WHOLE_HELPERS))
                                   : coal_flags;
        creq.subpacket_bytes = static_cast<std::size_t>(plan->subpacket_bytes);
        creq.limits          = limits;
        if (request->method == LYNX_PAIR) {
            rc = lynx_clay::clay_engine_plan_pair16_repair(
                &as_clay_plan(plan)->engine, &creq, sub_sc, sub_sc_bytes, &co);
            resolved_method = static_cast<LynxRepairMode>(LYNX_PAIR);
            if (rc == LYNX_SUCCESS && co.exact_count == 16u) {
                provenance_tag = kClayPair16ProvenanceMagic;
            }
        } else {
            rc = lynx_clay::clay_engine_plan_repair(
                &as_clay_plan(plan)->engine, &creq, sub_sc, sub_sc_bytes, &co);
            resolved_method = (request->method == LYNX_FULL)
                                  ? static_cast<LynxRepairMode>(LYNX_FULL)
                                  : ((repair_erased_cnt == 1u)
                                         ? static_cast<LynxRepairMode>(LYNX_SINGLE)
                                         : static_cast<LynxRepairMode>(LYNX_FULL));
        }
    } else if (plan->family == LYNX_CODE_WIDE) {
        lynx::cyclic::CyclicRepairPlanRequest creq{};
        creq.targets       = repair_erased;
        creq.target_count  = repair_erased_cnt;
        creq.method        = (request->method == LYNX_MULTI)
                                 ? static_cast<LynxRepairMode>(LYNX_FULL)
                                 : request->method;
        creq.request_flags = coal_flags;
        creq.limits        = nullptr;
        if (limits == nullptr) {
            void* sub_sc = nullptr;
            std::size_t sub_sc_bytes = 0u;
            bump_remaining(sc_arena, &sub_sc, &sub_sc_bytes);
            rc = lynx::cyclic::cyclic_engine_plan_repair(
                as_cyclic_plan(plan)->engine,
                static_cast<std::size_t>(plan->shard_bytes),
                &creq,
                sub_sc,
                sub_sc_bytes,
                &co);
        } else {
            /* Two-stage exact extraction + direct alignment-aware A2 coalesce so non-sector
             * max_transfer and region-level caps use our full alignment-aware A2 scratch. */
            auto* step_a_exact = static_cast<lynx_range_t*>(
                bump_alloc_zero(sc_arena, max_exact * sizeof(lynx_range_t)));
            if (step_a_exact == nullptr) {
                return LYNX_WORKSPACE_TOO_SMALL;
            }
            void* sub_sc = nullptr;
            std::size_t sub_sc_bytes = 0u;
            bump_remaining(sc_arena, &sub_sc, &sub_sc_bytes);
            lynx_internal::io::CoalesceOutputs co_a{};
            co_a.exact       = step_a_exact;
            co_a.exact_cap   = max_exact;
            co_a.sources     = tmp_sources;
            co_a.sources_cap = max_sources;
            co_a.map         = tmp_map;
            co_a.map_cap     = max_map;
            rc = lynx::cyclic::cyclic_engine_plan_repair(
                as_cyclic_plan(plan)->engine,
                static_cast<std::size_t>(plan->shard_bytes),
                &creq,
                sub_sc,
                sub_sc_bytes,
                &co_a);
            if (rc == LYNX_SUCCESS) {
                lynx_internal::io::CoalesceRequest a2_req{};
                a2_req.ranges        = co_a.exact;
                a2_req.range_count   = co_a.exact_count;
                a2_req.limits        = limits;
                a2_req.shard_bytes   = plan->shard_bytes;
                a2_req.request_flags = coal_flags;
                rc = lynx_internal::io::coalesce_io_ranges(&a2_req, sub_sc, sub_sc_bytes, &co);
            }
        }
        if (creq.method == LYNX_FULL) {
            resolved_method = LYNX_FULL;
        } else if (repair_erased_cnt == 1u) {
            resolved_method = LYNX_SINGLE;
        } else if (repair_erased_cnt == 2u && plan->profile == LYNX_PROFILE_TRANSPOSE_FLAT_T16) {
            resolved_method = LYNX_PAIR;
        } else {
            resolved_method = LYNX_FULL;
        }
    } else {
        /* Active LRC (300, 301, 305, 308, 309). */
        lynx_internal::lrc::LrcPlan* lrc_plan = nullptr;
        rc = alloc_and_init_lrc_plan(as_lrc_plan(plan), sc_arena, &lrc_plan);
        if (rc != LYNX_SUCCESS) return rc;

        auto* rp = static_cast<lynx_internal::lrc::LrcRepairPlan*>(
            bump_alloc_zero(sc_arena, sizeof(lynx_internal::lrc::LrcRepairPlan)));
        auto* raw_rng = static_cast<lynx_range_t*>(
            bump_alloc_zero(sc_arena, max_exact * sizeof(lynx_range_t)));
        if (rp == nullptr || raw_rng == nullptr) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }

        /* When wanted is a strict subset of unavailable, try wanted alone first if
         * its helper_mask avoids every other unavailable node (e.g. local group). */
        bool planned = false;
        if (wanted_cnt < unavail_cnt) {
            const LynxResult pr_w = lynx_internal::lrc::lrc_plan_repair(
                lrc_plan, wanted_nodes, wanted_cnt, rp);
            if (pr_w == LYNX_SUCCESS) {
                bool touches_unavail = false;
                for (uint32_t nd = 0u; nd < plan->n && !touches_unavail; ++nd) {
                    if (!mask_test(request->unavailable, nd)) continue;
                    for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
                        if (rp->helper_mask[nd * plan->alpha + ps] != 0u) {
                            touches_unavail = true;
                            break;
                        }
                    }
                }
                if (!touches_unavail) {
                    repair_erased_cnt = wanted_cnt;
                    for (uint32_t i = 0u; i < wanted_cnt; ++i) {
                        repair_erased[i] = wanted_nodes[i];
                    }
                    planned = true;
                }
            }
        }
        if (!planned) {
            if (repair_erased_cnt > plan->l + plan->r) {
                return LYNX_UNCORRECTABLE;
            }
            rc = lynx_internal::lrc::lrc_plan_repair(lrc_plan, repair_erased, repair_erased_cnt, rp);
            if (rc != LYNX_SUCCESS) {
                return rc;
            }
        }

        if (request->method == LYNX_LOCAL_GROUP && rp->remote_packets_read != 0u) {
            return LYNX_UNSUPPORTED;
        }

        /* Convert helper_mask into maximal contiguous physical-slot byte ranges. */
        std::size_t raw_cnt = 0u;
        const uint64_t sub_b = plan->subpacket_bytes;
        const bool force_full_lrc = (request->method == LYNX_FULL);
        for (uint32_t nd = 0u; nd < plan->n; ++nd) {
            if (force_full_lrc) {
                bool any = false;
                for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
                    if (rp->helper_mask[nd * plan->alpha + ps] != 0u) {
                        any = true;
                        break;
                    }
                }
                if (any) {
                    raw_rng[raw_cnt].node = nd;
                    raw_rng[raw_cnt].role = LYNX_STORED;
                    raw_rng[raw_cnt].off  = 0u;
                    raw_rng[raw_cnt].len  = plan->shard_bytes;
                    ++raw_cnt;
                }
                continue;
            }
            uint32_t ps = 0u;
            while (ps < plan->alpha) {
                if (rp->helper_mask[nd * plan->alpha + ps] == 0u) {
                    ++ps;
                    continue;
                }
                const uint32_t start = ps;
                while (ps < plan->alpha && rp->helper_mask[nd * plan->alpha + ps] != 0u) {
                    ++ps;
                }
                raw_rng[raw_cnt].node = nd;
                raw_rng[raw_cnt].role = LYNX_STORED;
                raw_rng[raw_cnt].off  = static_cast<uint64_t>(start) * sub_b;
                raw_rng[raw_cnt].len  = static_cast<uint64_t>(ps - start) * sub_b;
                ++raw_cnt;
            }
        }

        void* a2_ptr = nullptr;
        std::size_t a2_avail = 0u;
        bump_remaining(sc_arena, &a2_ptr, &a2_avail);
        lynx_internal::io::CoalesceRequest creq{};
        creq.ranges        = raw_rng;
        creq.range_count   = raw_cnt;
        creq.limits        = limits;
        creq.shard_bytes   = plan->shard_bytes;
        creq.request_flags = coal_flags;
        rc = lynx_internal::io::coalesce_io_ranges(&creq, a2_ptr, a2_avail, &co);

        if (force_full_lrc) {
            resolved_method = LYNX_FULL;
        } else if (rp->remote_packets_read == 0u) {
            resolved_method = LYNX_LOCAL_GROUP;
        } else if (repair_erased_cnt == 1u) {
            resolved_method = LYNX_SINGLE;
        } else if (repair_erased_cnt == 2u) {
            resolved_method = LYNX_PAIR;
        } else {
            resolved_method = LYNX_MULTI;
        }
    }

    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    if (request->max_helpers > 0u && co.stats.helper_count > request->max_helpers) {
        return LYNX_IO_BUDGET_EXCEEDED;
    }

    std::size_t exact_storage = 0u;
    if (!calc_io_plan_storage_bytes(
            reg_cnt, co.exact_count, co.source_count, co.map_count, wanted_cnt, extra_eng_b, &exact_storage)) {
        return LYNX_OVERFLOW;
    }

    if (build->mode == LYNX_MEASURE) {
        build->storage_bytes = exact_storage;
        build->scratch_bytes = bound_scratch;
        return LYNX_SUCCESS;
    }

    if (build->storage.bytes < exact_storage) {
        build->storage_bytes = exact_storage;
        build->scratch_bytes = bound_scratch;
        return LYNX_STORAGE_TOO_SMALL;
    }

    return materialize_io_plan(
        plan, resolved_method, request->flags, request->trust, request->leaf_bytes,
        request->route, repair_erased, repair_erased_cnt, wanted_nodes, wanted_cnt,
        (limits != nullptr) ? limits->regions : nullptr, reg_cnt,
        co, nullptr, build, exact_storage, bound_scratch, provenance_tag);
}

LYNX_API LynxResult LYNX_CALL lynx_rebind_io(
    const LynxPlan*         plan,
    const lynx_io_plan_t*   schedule,
    const lynx_io_limits_t* limits,
    lynx_build_t*           build) {
    if (plan == nullptr || schedule == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_limits(limits);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_build(build);
    if (rc != LYNX_SUCCESS) return rc;

    rc = check_plan_schedule_match(plan, schedule);
    if (rc != LYNX_SUCCESS) return rc;
    if (schedule->info.op != LYNX_OP_REPAIR) {
        return LYNX_UNSUPPORTED;
    }

    const std::size_t reg_cnt = (limits != nullptr) ? limits->region_count : 0u;
    const std::size_t res_cnt = (limits != nullptr) ? limits->resident_count : 0u;
    const std::size_t cst_cnt = (limits != nullptr) ? limits->cost_count : 0u;
    const ByteSpan ro_spans[7] = {
        {plan, plan_arena_bytes(plan)},
        {plan->kt, sizeof(*plan->kt)},
        {schedule, schedule->total_storage_bytes},
        {limits, (limits != nullptr) ? sizeof(lynx_io_limits_t) : 0u},
        {(limits != nullptr) ? limits->regions : nullptr, reg_cnt * sizeof(lynx_region_t)},
        {(limits != nullptr) ? limits->resident : nullptr, res_cnt * sizeof(lynx_range_t)},
        {(limits != nullptr) ? limits->costs : nullptr, cst_cnt * sizeof(lynx_cost_t)},
    };
    if (span_overlaps_list(build, sizeof(lynx_build_t), ro_spans, 7u)) {
        return LYNX_OVERLAP;
    }

    lynx_io_limits_t r6_def_limits{};
    const lynx_io_limits_t* eff_limits = limits;
    const bool is_r6 = lynx_clay_r6::is_clay_r6_profile(static_cast<LynxProfile>(plan->profile));
    if (is_r6 && limits == nullptr && (plan->shard_bytes & UINT64_C(4095)) != 0u) {
        r6_def_limits.struct_size  = static_cast<uint32_t>(sizeof(lynx_io_limits_t));
        r6_def_limits.policy       = LYNX_IO_MIN_BYTES;
        r6_def_limits.sector_bytes = static_cast<uint32_t>(
            plan->shard_bytes & (~plan->shard_bytes + UINT64_C(1)));
        eff_limits = &r6_def_limits;
    }

    std::size_t max_exact = 0u, max_sources = 0u, max_map = 0u;
    rc = compute_coalesce_bounds(
        plan, schedule->info.exact_count, eff_limits, &max_exact, &max_sources, &max_map);
    if (rc != LYNX_SUCCESS) return rc;

    std::size_t extra_eng_b = 0u;
    std::size_t r6_prep_ws  = 0u;
    if (is_r6) {
        extra_eng_b = lynx_clay_r6::clay_r6_engine_prepared_io_plan_bytes(
            &as_clay_r6_plan(plan)->engine, schedule->repair_erased_count);
        r6_prep_ws  = lynx_clay_r6::clay_r6_engine_prepare_io_plan_scratch_bytes(
            &as_clay_r6_plan(plan)->engine, schedule->repair_erased_count);
        if (extra_eng_b == 0u || r6_prep_ws == 0u) return LYNX_OVERFLOW;
    } else if (plan->family == LYNX_CODE_CLAY) {
        extra_eng_b = lynx_clay::clay_engine_prepared_io_plan_bytes(
            &as_clay_plan(plan)->engine, schedule->repair_erased_count);
    } else if (plan->family == LYNX_CODE_LRC) {
        extra_eng_b = lrc_prepared_io_plan_bytes();
        if (extra_eng_b == 0u) return LYNX_OVERFLOW;
    }

    std::size_t bound_storage = 0u;
    if (!calc_io_plan_storage_bytes(
            reg_cnt, max_exact, max_sources, max_map, schedule->wanted_count, extra_eng_b, &bound_storage)) {
        return LYNX_OVERFLOW;
    }

    const std::size_t a2_ws = lynx_internal::io::coalesce_scratch_bytes(
        max_exact, res_cnt, reg_cnt, max_sources);
    if (a2_ws == SIZE_MAX) {
        return LYNX_OVERFLOW;
    }

    std::size_t tmp_ex_b = 0u, tmp_src_b = 0u, tmp_map_b = 0u, bound_scratch = 0u;
    if (!checked_mul_sz(max_exact, sizeof(lynx_range_t), &tmp_ex_b) ||
        !checked_align64_sz(tmp_ex_b, &tmp_ex_b) ||
        !checked_mul_sz(max_sources, sizeof(lynx_source_t), &tmp_src_b) ||
        !checked_align64_sz(tmp_src_b, &tmp_src_b) ||
        !checked_mul_sz(max_map, sizeof(lynx_piece_t), &tmp_map_b) ||
        !checked_align64_sz(tmp_map_b, &tmp_map_b) ||
        !checked_add_sz(tmp_ex_b, tmp_src_b, &bound_scratch) ||
        !checked_add_sz(bound_scratch, tmp_map_b, &bound_scratch) ||
        !checked_add_sz(bound_scratch, a2_ws, &bound_scratch) ||
        !checked_add_sz(bound_scratch, 512u, &bound_scratch) ||
        !checked_align64_sz(bound_scratch, &bound_scratch)) {
        return LYNX_OVERFLOW;
    }
    if (r6_prep_ws > bound_scratch) {
        bound_scratch = r6_prep_ws;
    }

    if (build->mode == LYNX_BOUND) {
        build->storage_bytes = bound_storage;
        build->scratch_bytes = bound_scratch;
        return LYNX_SUCCESS;
    }

    if (build->scratch.data == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (build->scratch.bytes < bound_scratch) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (ranges_overlap(build->scratch.data, build->scratch.bytes, build, sizeof(lynx_build_t)) ||
        span_overlaps_list(build->scratch.data, build->scratch.bytes, ro_spans, 7u)) {
        return LYNX_OVERLAP;
    }
    if (build->mode == LYNX_BUILD) {
        if (build->storage.data == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (ranges_overlap(build->storage.data, build->storage.bytes, build, sizeof(lynx_build_t)) ||
            ranges_overlap(build->storage.data, build->storage.bytes,
                           build->scratch.data, build->scratch.bytes) ||
            span_overlaps_list(build->storage.data, build->storage.bytes, ro_spans, 7u)) {
            return LYNX_OVERLAP;
        }
    }

    BumpArena sc_arena = make_bump_arena(build->scratch.data, build->scratch.bytes);
    auto* tmp_exact = static_cast<lynx_range_t*>(
        bump_alloc_zero(sc_arena, max_exact * sizeof(lynx_range_t)));
    auto* tmp_sources = static_cast<lynx_source_t*>(
        bump_alloc_zero(sc_arena, max_sources * sizeof(lynx_source_t)));
    auto* tmp_map = static_cast<lynx_piece_t*>(
        bump_alloc_zero(sc_arena, max_map * sizeof(lynx_piece_t)));
    if (tmp_exact == nullptr || tmp_sources == nullptr || tmp_map == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    lynx_internal::io::CoalesceOutputs co{};
    co.exact       = tmp_exact;
    co.exact_cap   = max_exact;
    co.sources     = tmp_sources;
    co.sources_cap = max_sources;
    co.map         = tmp_map;
    co.map_cap     = max_map;

    void* a2_ptr = nullptr;
    std::size_t a2_avail = 0u;
    bump_remaining(sc_arena, &a2_ptr, &a2_avail);

    uint32_t rebind_flags = schedule->request_flags & (LYNX_WHOLE_HELPERS | LYNX_EQUAL_PACKED);
    if (plan->family == LYNX_CODE_CLAY &&
        !lynx_clay_r6::is_clay_r6_profile(static_cast<LynxProfile>(plan->profile)) &&
        schedule->info.method == LYNX_FULL &&
        schedule->repair_erased_count == 1u) {
        rebind_flags |= static_cast<uint32_t>(LYNX_WHOLE_HELPERS);
    }

    lynx_internal::io::CoalesceRequest creq{};
    creq.ranges        = schedule->info.exact;
    creq.range_count   = schedule->info.exact_count;
    creq.limits        = eff_limits;
    creq.shard_bytes   = plan->shard_bytes;
    creq.request_flags = rebind_flags;

    rc = lynx_internal::io::coalesce_io_ranges(&creq, a2_ptr, a2_avail, &co);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }

    std::size_t exact_storage = 0u;
    if (!calc_io_plan_storage_bytes(
            reg_cnt, co.exact_count, co.source_count, co.map_count,
            schedule->wanted_count, extra_eng_b, &exact_storage)) {
        return LYNX_OVERFLOW;
    }

    if (build->mode == LYNX_MEASURE) {
        build->storage_bytes = exact_storage;
        build->scratch_bytes = bound_scratch;
        return LYNX_SUCCESS;
    }

    if (build->storage.bytes < exact_storage) {
        build->storage_bytes = exact_storage;
        build->scratch_bytes = bound_scratch;
        return LYNX_STORAGE_TOO_SMALL;
    }

    const uint32_t reb_provenance =
        (schedule->reserved0 == kClayPair16ProvenanceMagic &&
         plan_supports_clay_pair16(plan) &&
         schedule->info.method == LYNX_PAIR &&
         schedule->repair_erased_count == 2u &&
         co.exact_count == 16u)
            ? kClayPair16ProvenanceMagic
            : 0u;
    return materialize_io_plan(
        plan, schedule->info.method, schedule->request_flags,
        schedule->info.trust, schedule->info.leaf_bytes, schedule->info.route,
        schedule->repair_erased, schedule->repair_erased_count,
        schedule->wanted_nodes, schedule->wanted_count,
        (limits != nullptr) ? limits->regions : nullptr, reg_cnt,
        co, &schedule->info.recipe_hash, build, exact_storage, bound_scratch, reb_provenance);
}

LYNX_API LynxResult LYNX_CALL lynx_repair_from_slices(
    const LynxPlan*       plan,
    const lynx_io_plan_t* schedule,
    const lynx_in_t*      in,
    const lynx_out_t*     out,
    const lynx_exec_t*    exec) {
    return execute_repair_core(plan, schedule, in, out, exec);
}

LYNX_API LynxResult LYNX_CALL lynx_repair_private(
    const LynxPlan*       plan,
    const lynx_io_plan_t* schedule,
    const lynx_in_t*      in,
    const lynx_out_t*     scratch_pages,
    const lynx_exec_t*    exec) {
    return execute_repair_core(plan, schedule, in, scratch_pages, exec);
}

LYNX_API LynxResult LYNX_CALL lynx_repair_batch(
    const LynxPlan*          plan,
    const lynx_io_plan_t*    schedule,
    const lynx_job_t* const* jobs,
    size_t                   count,
    LynxResult*              out_statuses) {
    if (plan == nullptr || schedule == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    LynxResult rc = check_elem_span(jobs, count, sizeof(const lynx_job_t*), true);
    if (rc != LYNX_SUCCESS) return rc;
    rc = check_elem_span(out_statuses, count, sizeof(LynxResult), true);
    if (rc != LYNX_SUCCESS) return rc;

    for (size_t i = 0u; i < count; ++i) {
        if (jobs[i] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!addr_range_valid(jobs[i], sizeof(lynx_job_t))) {
            return LYNX_OVERFLOW;
        }
        if (jobs[i]->struct_size != sizeof(lynx_job_t)) {
            return LYNX_ABI_MISMATCH;
        }
        if (jobs[i]->flags != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
        rc = validate_in(jobs[i]->in);
        if (rc != LYNX_SUCCESS) return rc;
        rc = validate_out(jobs[i]->out);
        if (rc != LYNX_SUCCESS) return rc;
        rc = validate_exec(jobs[i]->exec);
        if (rc != LYNX_SUCCESS) return rc;
    }

    rc = check_plan_schedule_match(plan, schedule);
    if (rc != LYNX_SUCCESS) return rc;
    if (schedule->info.op != LYNX_OP_REPAIR) {
        return LYNX_BAD_STATE;
    }
    if (count == 0u) {
        return LYNX_SUCCESS;
    }

    const std::size_t st_bytes = count * sizeof(LynxResult);
    const std::size_t jb_bytes = count * sizeof(const lynx_job_t*);
    if (ranges_overlap(out_statuses, st_bytes, plan, plan_arena_bytes(plan)) ||
        ranges_overlap(out_statuses, st_bytes, schedule, schedule->total_storage_bytes) ||
        ranges_overlap(out_statuses, st_bytes, jobs, jb_bytes)) {
        return LYNX_OVERLAP;
    }

    /* Cross-job & batch-metadata overlap preflight BEFORE mutating any output or status! */
    for (size_t i = 0u; i < count; ++i) {
        const lynx_job_t* jb = jobs[i];
        const void* ws_p = jb->exec->workspace.data;
        const std::size_t ws_n = jb->exec->workspace.bytes;
        const void* dg_p = jb->exec->diag;
        const std::size_t dg_n = (dg_p != nullptr) ? sizeof(lynx_diag_t) : 0u;

        if (ranges_overlap(out_statuses, st_bytes, jb, sizeof(lynx_job_t)) ||
            ranges_overlap(out_statuses, st_bytes, ws_p, ws_n) ||
            exec_meta_overlaps_span(jb->exec, out_statuses, st_bytes) ||
            view_overlaps_span(jb->in, out_statuses, st_bytes) ||
            out_meta_overlaps_span(jb->out, out_statuses, st_bytes) ||
            ranges_overlap(ws_p, ws_n, jobs, jb_bytes) ||
            ranges_overlap(dg_p, dg_n, jobs, jb_bytes)) {
            return LYNX_OVERLAP;
        }
        for (size_t b = 0u; b < jb->out->count; ++b) {
            const void* op = jb->out->buffers[b].data;
            const std::size_t on = jb->out->buffers[b].bytes;
            if (ranges_overlap(out_statuses, st_bytes, op, on) ||
                ranges_overlap(jobs, jb_bytes, op, on)) {
                return LYNX_OVERLAP;
            }
        }
        for (size_t j = 0u; j < count; ++j) {
            const lynx_job_t* other = jobs[j];
            if (ranges_overlap(ws_p, ws_n, other, sizeof(lynx_job_t)) ||
                ranges_overlap(dg_p, dg_n, other, sizeof(lynx_job_t)) ||
                view_overlaps_span(other->in, ws_p, ws_n) ||
                out_meta_overlaps_span(other->out, ws_p, ws_n) ||
                exec_meta_overlaps_span(other->exec, ws_p, ws_n)) {
                return LYNX_OVERLAP;
            }
            if (j != i) {
                if (view_overlaps_span(other->in, dg_p, dg_n) ||
                    out_meta_overlaps_span(other->out, dg_p, dg_n) ||
                    exec_meta_overlaps_span(other->exec, dg_p, dg_n)) {
                    return LYNX_OVERLAP;
                }
            }
            for (size_t b = 0u; b < jb->out->count; ++b) {
                const void* op = jb->out->buffers[b].data;
                const std::size_t on = jb->out->buffers[b].bytes;
                if (on == 0u) continue;
                if (ranges_overlap(op, on, other, sizeof(lynx_job_t)) ||
                    view_overlaps_span(other->in, op, on) ||
                    out_meta_overlaps_span(other->out, op, on) ||
                    exec_meta_overlaps_span(other->exec, op, on) ||
                    ranges_overlap(op, on, other->exec->workspace.data, other->exec->workspace.bytes)) {
                    return LYNX_OVERLAP;
                }
                if (j > i) {
                    for (size_t ob = 0u; ob < other->out->count; ++ob) {
                        if (ranges_overlap(op, on, other->out->buffers[ob].data, other->out->buffers[ob].bytes)) {
                            return LYNX_OVERLAP;
                        }
                    }
                }
            }
        }
    }

    LynxResult first_err = LYNX_SUCCESS;
    for (size_t i = 0u; i < count; ++i) {
        const LynxResult jrc = execute_repair_core(plan, schedule, jobs[i]->in, jobs[i]->out, jobs[i]->exec);
        out_statuses[i] = jrc;
        if (jrc != LYNX_SUCCESS && first_err == LYNX_SUCCESS) {
            first_err = jrc;
        }
    }
    return first_err;
}

LYNX_API LynxResult LYNX_CALL lynx_repair_flat(
    const LynxPlan*       plan,
    const lynx_io_plan_t* schedule,
    LynxSlotSpace         space,
    const lynx_hash_t*    binding,
    const void*           src_data,
    size_t                src_bytes,
    const lynx_piece_t*   input_pieces,
    size_t                input_piece_count,
    void*                 dst_data,
    size_t                dst_bytes,
    const lynx_piece_t*   output_pieces,
    size_t                output_piece_count,
    void*                 workspace,
    size_t                workspace_bytes,
    uint64_t              stripe_id,
    uint64_t              generation,
    const lynx_leaf_t*    leaves,
    size_t                leaf_count,
    lynx_diag_t*          out_diag) {
    if (plan == nullptr || schedule == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (out_diag != nullptr) {
        if (!addr_range_valid(out_diag, sizeof(lynx_diag_t))) {
            return LYNX_OVERFLOW;
        }
        if (out_diag->struct_size != sizeof(lynx_diag_t)) {
            return LYNX_ABI_MISMATCH;
        }
    }
    if (space == LYNX_EXACT_SLOTS) {
        if (binding != nullptr) return LYNX_INVALID_ARGUMENT;
    } else if (space == LYNX_SOURCE_SLOTS) {
        if (binding == nullptr) return LYNX_INVALID_ARGUMENT;
        if (!addr_range_valid(binding, sizeof(lynx_hash_t))) return LYNX_OVERFLOW;
    } else {
        return LYNX_INVALID_ARGUMENT;
    }
    LynxResult rc = check_buf_span(src_data, src_bytes);
    if (rc != LYNX_SUCCESS) return rc;
    rc = check_buf_span(dst_data, dst_bytes);
    if (rc != LYNX_SUCCESS) return rc;
    rc = check_arena_span(workspace, workspace_bytes);
    if (rc != LYNX_SUCCESS) return rc;
    rc = check_elem_span(input_pieces, input_piece_count, sizeof(lynx_piece_t), true);
    if (rc != LYNX_SUCCESS) return rc;
    rc = check_elem_span(output_pieces, output_piece_count, sizeof(lynx_piece_t), true);
    if (rc != LYNX_SUCCESS) return rc;
    rc = check_elem_span(leaves, leaf_count, sizeof(lynx_leaf_t), true);
    if (rc != LYNX_SUCCESS) return rc;

    const lynx_ro_t src_buf = {src_data, src_bytes};
    const lynx_rw_t dst_buf = {dst_data, dst_bytes};

    lynx_in_t in{};
    in.struct_size = static_cast<uint32_t>(sizeof(lynx_in_t));
    in.space       = space;
    in.buffers     = (src_bytes > 0u || src_data != nullptr) ? &src_buf : nullptr;
    in.count       = (in.buffers != nullptr) ? 1u : 0u;
    in.pieces      = input_pieces;
    in.piece_count = input_piece_count;
    in.binding     = binding;

    lynx_out_t out{};
    out.struct_size = static_cast<uint32_t>(sizeof(lynx_out_t));
    out.flags       = 0u;
    out.buffers     = (dst_bytes > 0u || dst_data != nullptr) ? &dst_buf : nullptr;
    out.count       = (out.buffers != nullptr) ? 1u : 0u;
    out.pieces      = output_pieces;
    out.piece_count = output_piece_count;

    lynx_integrity_t auth{};
    const lynx_integrity_t* auth_ptr = nullptr;
    if (leaves != nullptr && leaf_count > 0u) {
        auth.struct_size = static_cast<uint32_t>(sizeof(lynx_integrity_t));
        auth.scheme      = LYNX_LEAF_SHA256;
        auth.stripe_id   = stripe_id;
        auth.generation  = generation;
        auth.leaves      = leaves;
        auth.leaf_count  = leaf_count;
        auth_ptr         = &auth;
    }

    lynx_exec_t exec{};
    exec.struct_size     = static_cast<uint32_t>(sizeof(lynx_exec_t));
    exec.workers         = 1u;
    exec.workspace.data  = workspace;
    exec.workspace.bytes = workspace_bytes;
    exec.auth            = auth_ptr;
    exec.diag            = out_diag;

    return execute_repair_core(plan, schedule, &in, &out, &exec);
}

LYNX_API LynxResult LYNX_CALL lynx_verify(
    const LynxPlan*    plan,
    const lynx_in_t*   in,
    const lynx_exec_t* exec) {
    if (plan == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;

    if (!plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (in->space != LYNX_EXACT_SLOTS) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (exec->auth != nullptr) {
        rc = lynx_internal::integrity::validate_ec_auth_preread(LYNX_EC_BOUNDED_DISTANCE, exec->auth);
        if (rc != LYNX_SUCCESS) return rc;
    }

    rc = preflight_io_overlaps(plan, nullptr, in, nullptr, exec, nullptr, 0u, nullptr, 0u);
    if (rc != LYNX_SUCCESS) return rc;

    const std::size_t shard_bytes = static_cast<std::size_t>(plan->shard_bytes);
    const std::size_t sub_bytes   = static_cast<std::size_t>(plan->subpacket_bytes);
    const uint32_t    n           = plan->n;

    BumpArena arena = make_bump_arena(exec->workspace.data, exec->workspace.bytes);

    auto* lens = static_cast<std::size_t*>(
        bump_alloc_pod(arena, static_cast<std::size_t>(n) * sizeof(std::size_t)));
    auto* all_ro = static_cast<lynx_ro_t*>(
        bump_alloc_pod(arena, static_cast<std::size_t>(n) * sizeof(lynx_ro_t)));
    auto* ptrs = static_cast<const uint8_t**>(
        bump_alloc_pod(arena, static_cast<std::size_t>(n) * sizeof(const uint8_t*)));
    if (n > 0u && (lens == nullptr || all_ro == nullptr || ptrs == nullptr)) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    for (uint32_t i = 0u; i < n; ++i) {
        lens[i] = shard_bytes;
    }
    rc = materialize_inputs(in, n, lens, nullptr, arena, all_ro);
    if (rc != LYNX_SUCCESS) return rc;

    for (uint32_t i = 0u; i < n; ++i) {
        ptrs[i] = static_cast<const uint8_t*>(all_ro[i].data);
    }

    if (lynx_clay_r6::is_clay_r6_profile(static_cast<LynxProfile>(plan->profile))) {
        void* sub_ws = nullptr;
        std::size_t sub_ws_bytes = 0u;
        bump_remaining(arena, &sub_ws, &sub_ws_bytes);
        if (sub_ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
        return lynx_clay_r6::clay_r6_engine_verify_stripe_mt(
            &as_clay_r6_plan(plan)->engine, ptrs, exec->auth, exec, sub_ws, sub_ws_bytes);
    }
    if (plan->family == LYNX_CODE_CLAY) {
        void* sub_ws = nullptr;
        std::size_t sub_ws_bytes = 0u;
        bump_remaining(arena, &sub_ws, &sub_ws_bytes);
        if (sub_ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
        return lynx_clay::clay_engine_verify_stripe_mt(
            &as_clay_plan(plan)->engine, ptrs, sub_bytes, exec->auth, exec, sub_ws, sub_ws_bytes);
    }
    if (plan->family == LYNX_CODE_WIDE) {
        void* sub_ws = nullptr;
        std::size_t sub_ws_bytes = 0u;
        bump_remaining(arena, &sub_ws, &sub_ws_bytes);
        if (sub_ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
        return lynx::cyclic::cyclic_engine_verify_stripe_mt(
            as_cyclic_plan(plan)->engine, ptrs, shard_bytes, exec->auth, exec, sub_ws, sub_ws_bytes);
    }

    /* Active LRC: full parity verify + mandatory A3 stripe SHA-256 when auth != NULL. */
    lynx_internal::lrc::LrcPlan* lrc_plan = nullptr;
    rc = alloc_and_init_lrc_plan(as_lrc_plan(plan), arena, &lrc_plan);
    if (rc != LYNX_SUCCESS) return rc;
    void* sub_ws = nullptr;
    std::size_t sub_ws_bytes = 0u;
    bump_remaining(arena, &sub_ws, &sub_ws_bytes);
    if (sub_ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;

    rc = lynx_internal::lrc::lrc_verify_mt(
        lrc_plan, plan->kt, ptrs, shard_bytes, exec, sub_ws, sub_ws_bytes);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    if (exec->auth != nullptr) {
        return lynx_internal::integrity::verify_stripe_digest(
            plan->info.wire_hash, exec->auth, all_ro, plan->k, shard_bytes);
    }
    return LYNX_SUCCESS;
}

LYNX_API LynxResult LYNX_CALL lynx_locate(
    const LynxPlan*      plan,
    const lynx_ec_t*     ec,
    const lynx_in_t*     in,
    lynx_error_report_t* out_report,
    const lynx_exec_t*   exec) {
    return execute_ec_core(plan, ec, in, nullptr, out_report, exec, false);
}

LYNX_API LynxResult LYNX_CALL lynx_correct(
    const LynxPlan*      plan,
    const lynx_ec_t*     ec,
    const lynx_out_t*    nodes,
    lynx_error_report_t* out_report,
    const lynx_exec_t*   exec) {
    return execute_ec_core(plan, ec, nullptr, nodes, out_report, exec, true);
}

LYNX_API LynxResult LYNX_CALL lynx_digest(
    const LynxPlan*     plan,
    const lynx_in_t*    in,
    uint64_t            stripe_id,
    uint64_t            generation,
    const lynx_range_t* leaf,
    lynx_hash_t*        out_hash,
    const lynx_exec_t*  exec) {
    if (plan == nullptr || out_hash == nullptr) return LYNX_INVALID_ARGUMENT;
    if (!addr_range_valid(out_hash, sizeof(lynx_hash_t)) ||
        (leaf != nullptr && !addr_range_valid(leaf, sizeof(lynx_range_t)))) {
        return LYNX_OVERFLOW;
    }
    LynxResult rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;

    if (!plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (in->space != LYNX_EXACT_SLOTS) {
        return LYNX_INVALID_ARGUMENT;
    }

    rc = preflight_io_overlaps(
        plan, nullptr, in, nullptr, exec,
        leaf, (leaf != nullptr) ? sizeof(lynx_range_t) : 0u,
        out_hash, sizeof(lynx_hash_t));
    if (rc != LYNX_SUCCESS) return rc;

    const std::size_t shard_bytes = static_cast<std::size_t>(plan->shard_bytes);
    lynx_hash_t tmp_hash{};

    if (leaf == nullptr) {
        /* Full-stripe "LYNX-STRIPE-V1\0" digest over K data shards. */
        if (in->pieces == nullptr) {
            if (in->count != static_cast<std::size_t>(plan->k)) {
                return LYNX_INVALID_ARGUMENT;
            }
            for (uint32_t i = 0u; i < plan->k; ++i) {
                if (in->buffers[i].bytes != shard_bytes) {
                    return LYNX_INVALID_SIZE;
                }
                if (in->buffers[i].data == nullptr) {
                    return LYNX_INVALID_ARGUMENT;
                }
            }
            rc = lynx_internal::integrity::compute_stripe_digest(
                plan->info.wire_hash, stripe_id, generation, in->buffers, plan->k, shard_bytes, &tmp_hash);
            if (rc != LYNX_SUCCESS) return rc;
        } else {
            /* Validate every piece references a valid slot in [0, K). */
            for (std::size_t i = 0u; i < in->piece_count; ++i) {
                if (in->pieces[i].slot >= plan->k || in->pieces[i].len == 0u) {
                    return LYNX_BAD_SLICE;
                }
            }
            lynx_internal::integrity::Sha256Ctx ctx;
            lynx_internal::integrity::stripe_digest_begin(&ctx, plan->info.wire_hash, stripe_id, generation);
            std::size_t matched = 0u;
            for (uint32_t s = 0u; s < plan->k; ++s) {
                rc = sha_stream_slot_pieces(&ctx, in, s, plan->shard_bytes, &matched);
                if (rc != LYNX_SUCCESS) return rc;
            }
            if (matched != in->piece_count) {
                return LYNX_BAD_SLICE;
            }
            if (!lynx_internal::integrity::sha256_final_checked(&ctx, tmp_hash.bytes)) {
                return LYNX_OVERFLOW;
            }
        }
        *out_hash = tmp_hash;
        return LYNX_SUCCESS;
    }

    /* Partial-repair leaf "LYNX-LEAF-V1\0" digest. */
    if (leaf->role != LYNX_STORED) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (leaf->len == 0u) {
        return LYNX_INVALID_SIZE;
    }
    if (leaf->off > UINT64_MAX - leaf->len) {
        return LYNX_OVERFLOW;
    }
    if (leaf->node >= plan->n ||
        leaf->off > plan->shard_bytes ||
        leaf->len > plan->shard_bytes - leaf->off) {
        return LYNX_BAD_SLICE;
    }
    if (leaf->len > static_cast<uint64_t>(SIZE_MAX)) {
        return LYNX_OVERFLOW;
    }

    if (in->pieces == nullptr) {
        if (in->count != 1u) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (in->buffers[0].bytes != static_cast<std::size_t>(leaf->len)) {
            return LYNX_INVALID_SIZE;
        }
        if (in->buffers[0].data == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        rc = lynx_internal::integrity::compute_leaf_digest(
            plan->info.wire_hash, stripe_id, generation, *leaf,
            in->buffers[0].data, in->buffers[0].bytes, &tmp_hash);
        if (rc != LYNX_SUCCESS) return rc;
    } else {
        for (std::size_t i = 0u; i < in->piece_count; ++i) {
            if (in->pieces[i].slot != 0u || in->pieces[i].len == 0u) {
                return LYNX_BAD_SLICE;
            }
        }
        lynx_internal::integrity::Sha256Ctx ctx;
        lynx_internal::integrity::leaf_digest_begin(&ctx, plan->info.wire_hash, stripe_id, generation, *leaf);
        std::size_t matched = 0u;
        rc = sha_stream_slot_pieces(&ctx, in, 0u, leaf->len, &matched);
        if (rc != LYNX_SUCCESS) return rc;
        if (matched != in->piece_count) {
            return LYNX_BAD_SLICE;
        }
        if (!lynx_internal::integrity::sha256_final_checked(&ctx, tmp_hash.bytes)) {
            return LYNX_OVERFLOW;
        }
    }

    *out_hash = tmp_hash;
    return LYNX_SUCCESS;
}

/* ========================================================================== */
/* Deferred Layer-2 / Distributed Entry Points (ABI-Validated UNSUPPORTED)    */
/* ========================================================================== */

LYNX_API LynxResult LYNX_CALL lynx_plan_update(
    const LynxPlan*              plan,
    const lynx_update_request_t* request,
    const lynx_io_limits_t*      limits,
    lynx_build_t*                build) {
    if (plan == nullptr || request == nullptr) return LYNX_INVALID_ARGUMENT;
    if (!addr_range_valid(request, sizeof(lynx_update_request_t))) return LYNX_OVERFLOW;
    if (request->struct_size != sizeof(lynx_update_request_t)) return LYNX_ABI_MISMATCH;
    if (request->input < LYNX_OLD_NEW || request->input > LYNX_RECOMPUTE ||
        request->result < LYNX_EMIT || request->result > LYNX_REPLACE) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (request->input == LYNX_RECOMPUTE && request->result != LYNX_REPLACE) {
        return LYNX_INVALID_ARGUMENT;
    }
    LynxResult rc = check_elem_span(request->changes, request->change_count, sizeof(lynx_range_t), true);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_limits(limits);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_build(build);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_update_delta(
    const LynxPlan*       plan,
    const lynx_io_plan_t* schedule,
    const lynx_in_t*      in,
    const lynx_out_t*     out,
    const lynx_exec_t*    exec) {
    if (plan == nullptr || schedule == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_out(out);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_plan_scrub(
    const LynxPlan*             plan,
    const lynx_scrub_request_t* request,
    const lynx_io_limits_t*     limits,
    lynx_build_t*               build) {
    if (plan == nullptr || request == nullptr) return LYNX_INVALID_ARGUMENT;
    if (!addr_range_valid(request, sizeof(lynx_scrub_request_t))) return LYNX_OVERFLOW;
    if (request->struct_size != sizeof(lynx_scrub_request_t)) return LYNX_ABI_MISMATCH;
    if (request->mode < LYNX_SCRUB_TARGET || request->mode > LYNX_SCRUB_FULL) {
        return LYNX_INVALID_ARGUMENT;
    }
    LynxResult rc = validate_limits(limits);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_build(build);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_scrub(
    const LynxPlan*       plan,
    const lynx_io_plan_t* schedule,
    const lynx_in_t*      in,
    lynx_scrub_result_t*  out_result,
    const lynx_exec_t*    exec) {
    if (plan == nullptr || schedule == nullptr || out_result == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(out_result, sizeof(lynx_scrub_result_t))) return LYNX_OVERFLOW;
    if (out_result->struct_size != sizeof(lynx_scrub_result_t)) {
        return LYNX_ABI_MISMATCH;
    }
    LynxResult rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_plan_encode_range(
    const LynxPlan*         plan,
    const lynx_tile_t*      tile,
    const lynx_io_limits_t* limits,
    lynx_build_t*           build) {
    if (plan == nullptr || tile == nullptr) return LYNX_INVALID_ARGUMENT;
    if (!addr_range_valid(tile, sizeof(lynx_tile_t))) return LYNX_OVERFLOW;
    if (tile->struct_size != sizeof(lynx_tile_t)) return LYNX_ABI_MISMATCH;
    LynxResult rc = check_elem_span(tile->targets, tile->target_count, sizeof(lynx_range_t), true);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_limits(limits);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_build(build);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_encode_range(
    const LynxPlan*       plan,
    const lynx_io_plan_t* schedule,
    const lynx_in_t*      in,
    const lynx_out_t*     out,
    const lynx_exec_t*    exec) {
    if (plan == nullptr || schedule == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_out(out);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_degraded_read_range(
    const LynxPlan*       plan,
    const lynx_io_plan_t* schedule,
    const lynx_in_t*      in,
    const lynx_out_t*     out,
    const lynx_exec_t*    exec) {
    if (plan == nullptr || schedule == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_out(out);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_recipe_export(
    const lynx_io_plan_t* schedule,
    void*                 out_buf,
    size_t                out_cap,
    size_t*               out_written) {
    if (schedule == nullptr || out_written == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const LynxResult rc = check_buf_span(out_buf, out_cap);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_recipe_import(
    const LynxPlan* plan,
    const void*     recipe_buf,
    size_t          recipe_bytes,
    lynx_build_t*   build) {
    if (plan == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = check_buf_span(recipe_buf, recipe_bytes);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_build(build);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_graph(
    const lynx_io_plan_t* schedule,
    lynx_graph_t*         out_graph) {
    if (schedule == nullptr || out_graph == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(out_graph, sizeof(lynx_graph_t))) return LYNX_OVERFLOW;
    if (out_graph->struct_size != sizeof(lynx_graph_t)) {
        return LYNX_ABI_MISMATCH;
    }
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_helper_plan(
    const LynxPlan*         plan,
    const lynx_io_plan_t*   schedule,
    uint32_t                frame_index,
    const lynx_io_limits_t* limits,
    lynx_build_t*           build) {
    (void)frame_index;
    if (plan == nullptr || schedule == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_limits(limits);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_build(build);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_helper_project(
    const LynxPlan*       plan,
    const lynx_io_plan_t* schedule,
    const lynx_in_t*      in,
    const lynx_out_t*     out,
    const lynx_exec_t*    exec) {
    if (plan == nullptr || schedule == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_out(out);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_rack_aggregate(
    const LynxPlan*         plan,
    const lynx_io_plan_t*   schedule,
    const lynx_packet_id_t* result_id,
    const lynx_packet_id_t* parent_ids,
    size_t                  parent_count,
    const lynx_in_t*        in,
    const lynx_out_t*       out,
    const lynx_exec_t*      exec) {
    if (plan == nullptr || schedule == nullptr || result_id == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    LynxResult rc = check_elem_span(parent_ids, parent_count, sizeof(lynx_packet_id_t), true);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_out(out);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_repair_begin(
    const LynxPlan*       plan,
    const lynx_io_plan_t* schedule,
    const lynx_epoch_t*   epoch,
    void*                 state_storage,
    size_t                state_bytes,
    lynx_accum_t**        out_accum) {
    if (plan == nullptr || schedule == nullptr || epoch == nullptr || out_accum == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const LynxResult rc = check_arena_span(state_storage, state_bytes);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_repair_accumulate(
    lynx_accum_t*           accum,
    const lynx_packet_id_t* packet_id,
    const lynx_in_t*        in,
    const lynx_exec_t*      exec) {
    if (accum == nullptr || packet_id == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_in(in);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

LYNX_API LynxResult LYNX_CALL lynx_repair_finalize(
    lynx_accum_t*      accum,
    const lynx_out_t*  out,
    const lynx_exec_t* exec) {
    if (accum == nullptr) return LYNX_INVALID_ARGUMENT;
    LynxResult rc = validate_out(out);
    if (rc != LYNX_SUCCESS) return rc;
    rc = validate_exec(exec);
    if (rc != LYNX_SUCCESS) return rc;
    return LYNX_UNSUPPORTED;
}

} // extern "C"
