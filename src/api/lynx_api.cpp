/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * Lynx C11 ABI v2. Only owning factories acquire storage.
 * The seven profiles are Clay (101, 105, 106), Wide (230) and MR-LRC (300, 311, 312).
 * Plans bind the resolved wire grid. Call lynx_round_shard_bytes for
 * b * ceil(max(requested, min_shard_bytes) / b), b = shard_multiple.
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
#include "profiles/cyclic/diagonal_mds_t16.hpp"
#include "profiles/lrc/lrc_arena.hpp"

#include <bit>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>

/* ========================================================================== */
/* Concrete Opaque Handle Definitions (Pure Trivial Standard-Layout POD)      */
/* ========================================================================== */

struct lynx_plan {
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
    lynx_isa_t                        isa;
    bool                              owns_arena;
    const lynx_internal::KernelTable* kt;
    lynx_info_t                       info;
};

struct alignas(64) ClayLynxPlan {
    lynx_plan_t                  base;
    lynx_clay::ClayEnginePlan engine;
};

struct alignas(64) CyclicLynxPlan {
    lynx_plan_t                      base;
    lynx::cyclic::CyclicEnginePlan engine;
};

struct alignas(64) LrcLynxPlan {
    lynx_plan_t    base;
    lynx_internal::lrc::LrcPlan engine;
    std::size_t ws_encode;
    std::size_t ws_verify;
    std::size_t ws_repair;
    std::size_t ws_decode;
    std::size_t ws_locate;
};

static_assert(sizeof(ClayLynxPlan) <= 4096u, "ClayLynxPlan must fit within 4096 B plan_bytes");
static_assert(sizeof(CyclicLynxPlan) <= 8192u, "CyclicLynxPlan must fit within 8192 B plan_bytes");
struct alignas(64) ClayR6LynxPlan {
    lynx_plan_t                      base;
    lynx_clay_r6::ClayR6EnginePlan engine;
};

static_assert(sizeof(LrcLynxPlan) <= 4096u, "LrcLynxPlan must fit within 4096 B plan_bytes");
static_assert(sizeof(ClayR6LynxPlan) <= 8192u, "ClayR6LynxPlan must fit within 8192 B plan_bytes");

struct alignas(64) lynx_schedule {
    uint32_t       magic;
    uint32_t       family;
    uint32_t       profile;
    uint32_t       n;
    uint64_t       shard_bytes;
    uint64_t       subpacket_bytes;
    bool           owns_arena;
    uint32_t       repair_erased_count;
    uint32_t       wanted_count;
    uint32_t       reserved0;
    lynx_repair_request_t request;
    const void*    subset_coefficients;
    uint32_t       repair_erased[LYNX_MAX_NODES];
    uint32_t       wanted_nodes[LYNX_MAX_NODES];
    std::size_t    total_storage_bytes;
    const void*    engine_prepared;
    std::size_t    engine_prepared_bytes;
    lynx_schedule_info_t info;
};

namespace {

constexpr uint32_t kLynxPlanMagic              = 0x4C585031u; /* "LXP1" */
constexpr uint32_t kLynxIoPlanMagic            = 0x4C585331u; /* "LXS1" */
constexpr uint32_t kClayPair16ProvenanceMagic  = 0x5031364Du; /* "P16M" */

bool plan_supports_clay_pair16(const lynx_plan_t* plan) noexcept {
    return plan != nullptr &&
           plan->family == LYNX_CODE_CLAY &&
           plan->profile == LYNX_PROFILE_CLAY_SHARED16 &&
           plan->k == 16u &&
           plan->r == 4u &&
           plan->layout == LYNX_LAYOUT_SHARED_ROTATE;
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
    if (len == 0u || ptr == nullptr) {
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
    if (bytes == 0u || ptr == nullptr) {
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
    uint32_t word = limit >> 6u;
    if (word >= 4u) return false;
    if (m.words[word] >> (limit & 63u)) return true;
    while (++word < 4u) {
        if (m.words[word]) return true;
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

bool plan_is_valid(const lynx_plan_t* plan) noexcept {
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

std::size_t plan_arena_bytes(const lynx_plan_t* plan) noexcept {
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

bool schedule_is_valid(const lynx_schedule_t* sched) noexcept {
    if (sched == nullptr || sched->magic != kLynxIoPlanMagic) {
        return false;
    }
    const bool is_diag_burst =
        (sched->reserved0 == lynx::cyclic::detail::kT16DiagBurstProvenance);
    const bool out_cnt_ok = is_diag_burst
        ? (sched->info.output_count >= 1u &&
           sched->info.outputs != nullptr &&
           sched->info.output_nodes != nullptr)
        : (sched->info.output_count == static_cast<std::size_t>(sched->wanted_count));
    if (sched->total_storage_bytes < sizeof(lynx_schedule_t) ||
        sched->n == 0u || sched->n > LYNX_MAX_NODES ||
        sched->shard_bytes == 0u || sched->shard_bytes > static_cast<uint64_t>(SIZE_MAX) ||
        sched->repair_erased_count == 0u || sched->repair_erased_count > sched->n ||
        sched->wanted_count == 0u || sched->wanted_count > sched->repair_erased_count ||
        !out_cnt_ok ||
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

LynxResult check_plan_schedule_match(const lynx_plan_t* plan, const lynx_schedule_t* sched) noexcept {
    if (!plan_is_valid(plan) || !schedule_is_valid(sched)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (!lynx_internal::integrity::digest_equal_ct(
            plan->info.wire_hash.bytes, sched->info.wire_hash.bytes)) {
        return LYNX_WIRE_MISMATCH;
    }
    return LYNX_SUCCESS;
}

const ClayLynxPlan* as_clay_plan(const lynx_plan_t* p) noexcept {
    return reinterpret_cast<const ClayLynxPlan*>(p);
}

const ClayR6LynxPlan* as_clay_r6_plan(const lynx_plan_t* p) noexcept {
    return reinterpret_cast<const ClayR6LynxPlan*>(p);
}

const CyclicLynxPlan* as_cyclic_plan(const lynx_plan_t* p) noexcept {
    return reinterpret_cast<const CyclicLynxPlan*>(p);
}

const LrcLynxPlan* as_lrc_plan(const lynx_plan_t* p) noexcept {
    return reinterpret_cast<const LrcLynxPlan*>(p);
}

LynxResult record_repair_diag(const lynx_exec_t* exec, LynxResult status) noexcept {
    if (exec->diag != nullptr) exec->diag->status = status;
    return status;
}

LynxResult validate_ec_mode(const lynx_ec_request_t* ec) noexcept {
    if (ec == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(ec, sizeof(lynx_ec_request_t))) {
        return LYNX_OVERFLOW;
    }
    if (ec->mode != LYNX_EC_BOUNDED_DISTANCE &&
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
    if (auth->reserved != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (auth->scheme == LYNX_STRIPE_SHA256) {
        if (auth->leaves != nullptr || auth->leaf_count != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
        return LYNX_SUCCESS;
    }
    if (auth->scheme == LYNX_LEAF_SHA256 || auth->scheme == LYNX_HELPER_AND_TARGET_SHA256) {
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
    if (exec->reserved != 0u || exec->workers == 0u) {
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
    if (in->reserved != 0u) {
        return LYNX_INVALID_ARGUMENT;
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
    if (out->reserved != 0u || out->flags != 0u) {
        return LYNX_INVALID_ARGUMENT;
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

struct ScheduleBuild {
    lynx_rw_t storage, scratch;
    lynx_repair_sizes_t* sizes;
    lynx_schedule_t** out;
};

LynxResult validate_build(const ScheduleBuild* build, const ByteSpan* inputs, size_t count) noexcept {
    const void* result = build->sizes != nullptr ? static_cast<void*>(build->sizes) : build->out;
    const size_t bytes = build->sizes != nullptr ? sizeof(*build->sizes) : sizeof(*build->out);
    if (!result) return LYNX_INVALID_ARGUMENT;
    if (!addr_range_valid(result, bytes)) return LYNX_OVERFLOW;
    if (span_overlaps_list(result, bytes, inputs, count)) return LYNX_OVERLAP;
    if (build->sizes) return LYNX_SUCCESS;
    const auto& st = build->storage;
    const auto& sc = build->scratch;
    LynxResult rc = check_arena_span(st.data, st.bytes);
    if (rc != LYNX_SUCCESS) return rc;
    rc = check_arena_span(sc.data, sc.bytes);
    if (rc != LYNX_SUCCESS) return rc;
    if (ranges_overlap(st.data, st.bytes, sc.data, sc.bytes) ||
        ranges_overlap(st.data, st.bytes, result, bytes) ||
        ranges_overlap(sc.data, sc.bytes, result, bytes) ||
        span_overlaps_list(st.data, st.bytes, inputs, count) ||
        span_overlaps_list(sc.data, sc.bytes, inputs, count)) return LYNX_OVERLAP;
    return LYNX_SUCCESS;
}

LynxResult device_limits(const lynx_plan_t* plan, const lynx_io_policy_t* io,
                         lynx_io_limits_t& limits) noexcept {
    if (io != nullptr) {
        if (!addr_range_valid(io, sizeof(*io))) return LYNX_OVERFLOW;
        if (io->policy > LYNX_IO_DEVICE || io->reserved != 0u) return LYNX_INVALID_ARGUMENT;
        limits.policy = io->policy;
        limits.max_extents_per_helper = io->max_extents_per_helper;
        limits.max_read = io->max_read_bytes;
        limits.overread_budget = io->max_overread_bytes;
        limits.regions = io->regions;
        limits.region_count = io->region_count;
        limits.resident = io->resident;
        limits.resident_count = io->resident_count;
        limits.costs = io->helper_price;
        limits.cost_count = io->helper_price_count;
    }
    limits.sector_bytes = 1u;
    if (io && io->policy == LYNX_IO_DEVICE) {
        const uint32_t sector = io->sector_bytes ? io->sector_bytes : lynx_internal::io::kDefaultSectorBytes;
        if ((sector & (sector - 1u)) != 0u) return LYNX_INVALID_ARGUMENT;
        const uint64_t alignment = plan->shard_bytes & (0u - plan->shard_bytes);
        limits.sector_bytes = sector > alignment ? static_cast<uint32_t>(alignment) : sector;
    }
    return validate_limits(&limits);
}

LynxResult check_ec_auth_preread(const lynx_ec_request_t* ec, const lynx_exec_t* exec) noexcept {
    if (ec == nullptr || exec == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(ec, sizeof(lynx_ec_request_t)) || !addr_range_valid(exec, sizeof(lynx_exec_t))) {
        return LYNX_OVERFLOW;
    }
    const LynxResult mode_rc = validate_ec_mode(ec);
    if (mode_rc != LYNX_SUCCESS) {
        return mode_rc;
    }
    return lynx_internal::integrity::validate_ec_auth_preread(ec->mode, exec->auth);
}

/* ========================================================================== */
/* Cold LRC plan initialization in the caller-provided arena                  */
/* ========================================================================== */

LYNX_NOINLINE LynxResult init_lrc_plan_cold(
    const lynx_wire_header_t& hdr,
    const lynx_hash_t&        wire_hash,
    std::size_t               shard_bytes,
    LrcLynxPlan*              out_plan) noexcept {
    auto& engine = out_plan->engine;
    const auto variant = static_cast<lynx_internal::lrc::LrcArenaVariant>(hdr.profile);
    const LynxResult rc = lynx_internal::lrc::lrc_plan_init(
        variant, hdr.k, hdr.l, hdr.r, &wire_hash, &engine);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    if (engine.k != hdr.k || engine.l != hdr.l || engine.r != hdr.r ||
        engine.n != hdr.k + hdr.l + hdr.r || engine.alpha != hdr.alpha ||
        engine.alpha > 8u || engine.l > LYNX_MAX_NODES) {
        return LYNX_INTERNAL_ERROR;
    }

    const std::size_t ws_enc = lynx_internal::lrc::lrc_workspace_bytes(
        &engine, lynx_internal::lrc::LRC_OP_ENCODE, shard_bytes);
    const std::size_t ws_ver = lynx_internal::lrc::lrc_workspace_bytes(
        &engine, lynx_internal::lrc::LRC_OP_VERIFY, shard_bytes);
    const std::size_t ws_rep = lynx_internal::lrc::lrc_workspace_bytes(
        &engine, lynx_internal::lrc::LRC_OP_REPAIR_SUBPKT, shard_bytes);
    const std::size_t ws_dec = lynx_internal::lrc::lrc_workspace_bytes(
        &engine, lynx_internal::lrc::LRC_OP_DECODE, shard_bytes);
    const std::size_t ws_loc = lynx_internal::lrc::lrc_workspace_bytes(
        &engine, lynx_internal::lrc::LRC_OP_LOCATE_EC, shard_bytes);
    if (ws_enc == 0u) {
        return LYNX_OVERFLOW;
    }

    out_plan->ws_encode = ws_enc;
    out_plan->ws_verify = ws_ver;
    out_plan->ws_repair = ws_rep;
    out_plan->ws_decode = ws_dec;
    out_plan->ws_locate = ws_loc;
    return LYNX_SUCCESS;
}

constexpr uint32_t kLrcPreparedIoMagic = 0x4C524350u; /* 'LRCP' */

enum LrcPreparedDispatchKind : uint32_t {
    LRC_PREP_NONE             = 0u,
    LRC_PREP_GENERAL          = 1u,
    LRC_PREP_LOCAL_XOR_1LOSS  = 2u,
    LRC_PREP_GLOBAL_ROW_1LOSS = 3u,
    LRC_PREP_LOCAL_XOR_2LOSS  = 4u,
    LRC_PREP_SUBSET_ROWS      = 5u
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
    void*                                     out_mem,
    const void*                               subset_coeffs = nullptr) noexcept {
    auto* prep = static_cast<LrcPreparedIoPlan*>(std::memmove(out_mem, out_mem, sizeof(LrcPreparedIoPlan)));
    prep->magic           = 0u;
    prep->kind            = LRC_PREP_NONE;
    prep->num_bound_slots = 0u;
    prep->direct_cnt      = 0u;
    prep->global_row      = 0u;
    prep->reserved0       = 0u;
    prep->cached_lrc = lrc_plan->engine;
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

    if (subset_coeffs != nullptr) {
        if (alpha != 1u || repair_erased_cnt == 0u || repair_erased_cnt > 4u ||
            bc == 0u || bc > 64u) {
            prep->kind = LRC_PREP_NONE;
            return;
        }
        const uint32_t bits = prep->cached_lrc.base_field_bits;
        if (repair_erased_cnt == 1u) {
            uint32_t dcnt = 0u;
            bool all_ones = true;
            for (uint32_t b = 0u; b < bc; ++b) {
                const uint32_t nd = prep->bound_slots[b].dst_pkt_slot;
                const uint16_t cf = (bits == 8u)
                    ? static_cast<uint16_t>(static_cast<const uint8_t*>(subset_coeffs)[nd])
                    : static_cast<const uint16_t*>(subset_coeffs)[nd];
                if (cf == 0u) continue;
                if (cf != 1u) all_ones = false;
                prep->direct_bound_idx[dcnt] = static_cast<uint16_t>(b);
                if (bits == 8u) prep->cached_lrc.c8[0][dcnt] = static_cast<uint8_t>(cf);
                else            prep->cached_lrc.c16[0][dcnt] = cf;
                ++dcnt;
            }
            if (dcnt == 0u) {
                prep->kind = LRC_PREP_NONE;
                return;
            }
            prep->direct_cnt = dcnt;
            prep->global_row = 0u;
            prep->kind       = all_ones ? LRC_PREP_LOCAL_XOR_1LOSS : LRC_PREP_GLOBAL_ROW_1LOSS;
            prep->magic      = kLrcPreparedIoMagic;
            return;
        }
        if (repair_erased_cnt == 2u) {
            bool both_bin = true;
            uint32_t sz0 = 0u, sz1 = 0u;
            for (uint32_t b = 0u; b < bc; ++b) {
                const uint32_t nd = prep->bound_slots[b].dst_pkt_slot;
                const uint16_t cf0 = (bits == 8u)
                    ? static_cast<uint16_t>(static_cast<const uint8_t*>(subset_coeffs)[nd])
                    : static_cast<const uint16_t*>(subset_coeffs)[nd];
                const uint16_t cf1 = (bits == 8u)
                    ? static_cast<uint16_t>(static_cast<const uint8_t*>(subset_coeffs)[n + nd])
                    : static_cast<const uint16_t*>(subset_coeffs)[n + nd];
                if (cf0 > 1u || cf1 > 1u) {
                    both_bin = false;
                    break;
                }
                if (cf0 == 1u) ++sz0;
                if (cf1 == 1u) ++sz1;
            }
            if (both_bin && sz0 > 0u && sz1 > 0u && sz0 + sz1 <= 64u) {
                uint32_t pos = 0u;
                for (uint32_t r0 = 0u; r0 < 2u; ++r0) {
                    for (uint32_t b = 0u; b < bc; ++b) {
                        const uint32_t nd = prep->bound_slots[b].dst_pkt_slot;
                        const uint16_t cf = (bits == 8u)
                            ? static_cast<uint16_t>(static_cast<const uint8_t*>(subset_coeffs)[r0 * n + nd])
                            : static_cast<const uint16_t*>(subset_coeffs)[r0 * n + nd];
                        if (cf == 1u) prep->direct_bound_idx[pos++] = static_cast<uint16_t>(b);
                    }
                }
                prep->direct_cnt = sz0;
                prep->global_row = sz1;
                prep->kind       = LRC_PREP_LOCAL_XOR_2LOSS;
                prep->magic      = kLrcPreparedIoMagic;
                return;
            }
        }
        bool diff01_bin = (repair_erased_cnt == 2u);
        uint32_t xor_cnt = 0u;
        for (uint32_t b = 0u; b < bc; ++b) {
            prep->direct_bound_idx[b] = static_cast<uint16_t>(b);
            const uint32_t nd = prep->bound_slots[b].dst_pkt_slot;
            uint16_t cf0 = 0u, cf1 = 0u;
            for (uint32_t r0 = 0u; r0 < repair_erased_cnt; ++r0) {
                const uint16_t cf = (bits == 8u)
                    ? static_cast<uint16_t>(static_cast<const uint8_t*>(subset_coeffs)[r0 * n + nd])
                    : static_cast<const uint16_t*>(subset_coeffs)[r0 * n + nd];
                if (r0 == 0u) cf0 = cf;
                else if (r0 == 1u) cf1 = cf;
                if (bits == 8u) (&prep->cached_lrc.c8[0][0])[r0 * bc + b] = static_cast<uint8_t>(cf);
                else            (&prep->cached_lrc.c16[0][0])[r0 * bc + b] = cf;
            }
            if (diff01_bin) {
                const uint16_t df = static_cast<uint16_t>(cf0 ^ cf1);
                if (df > 1u) {
                    diff01_bin = false;
                } else if (df == 1u) {
                    if (xor_cnt < 63u) {
                        prep->direct_bound_idx[64u + xor_cnt] = static_cast<uint16_t>(b);
                    }
                    ++xor_cnt;
                }
            }
        }
        prep->direct_cnt = bc;
        prep->global_row = repair_erased_cnt;
        prep->reserved0  = (diff01_bin && xor_cnt > 0u && xor_cnt <= 63u) ? xor_cnt : 0u;
        prep->kind       = LRC_PREP_SUBSET_ROWS;
        prep->magic      = kLrcPreparedIoMagic;
        return;
    }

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
    uint8_t*                           scratch;
    std::size_t                        stride;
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
    } else if (!lynx_internal::gf16_row1_ws_fast(
                   ctx->kt->isa, ctx->lrc->c16[ctx->global_row], ctx->src_cnt, w_srcs,
                   w_dst, len, ctx->scratch ? ctx->scratch + worker * ctx->stride : nullptr, ctx->stride)) {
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
                bs.source_buf_off + bs.pkt_len > in_ro[bs.source_buf].bytes ||
                in_ro[bs.source_buf].data == nullptr) {
                return LYNX_BAD_SLICE;
            }
            srcs[i] = static_cast<const uint8_t*>(in_ro[bs.source_buf].data) + bs.source_buf_off;
        } else {
            if (bs.exact_slot >= expected_in_slots ||
                bs.exact_rel_off + bs.pkt_len > in_ro[bs.exact_slot].bytes ||
                in_ro[bs.exact_slot].data == nullptr) {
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
                eff_grow, eff_w, lrc_prep->kind, static_cast<uint8_t*>(sub_ws),
                (sub_ws_bytes / eff_w) & ~std::size_t{63u}, 0u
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

static void execute_lrc_subset_tile_leaf(
    const lynx_internal::KernelTable*  kt,
    const lynx_internal::lrc::LrcPlan* lrc,
    const uint16_t*                    xor_idx,
    uint32_t                           xor_cnt,
    uint32_t                           src_cnt,
    uint32_t                           row_cnt,
    const uint8_t* const*              w_srcs,
    uint8_t* const*                    w_dsts,
    std::size_t                        len,
    uint8_t*                           ws,
    std::size_t                        ws_bytes) noexcept {
    if (row_cnt == 2u && xor_cnt > 0u && xor_cnt <= 63u) {
        if (lrc->base_field_bits == 8u) {
            uint8_t        nz_c8[64];
            const uint8_t* nz_in[64];
            uint32_t       nz = 0u;
            for (uint32_t i = 0u; i < src_cnt; ++i) {
                const uint8_t c = (&lrc->c8[0][0])[i];
                if (c != 0u) {
                    nz_c8[nz] = c;
                    nz_in[nz] = w_srcs[i];
                    ++nz;
                }
            }
            uint8_t* d0 = w_dsts[0];
            if (nz > 0u) {
                kt->gf8_matvec(nz_c8, 1u, nz, nz_in, &d0, len, false);
            } else {
                std::memset(d0, 0, len);
            }
        } else {
            uint16_t       nz_c16[64];
            const uint8_t* nz_in[64];
            uint32_t       nz = 0u;
            for (uint32_t i = 0u; i < src_cnt; ++i) {
                const uint16_t c = (&lrc->c16[0][0])[i];
                if (c != 0u) {
                    nz_c16[nz] = c;
                    nz_in[nz]  = w_srcs[i];
                    ++nz;
                }
            }
            uint8_t* d0 = w_dsts[0];
            if (nz == 0u) {
                std::memset(d0, 0, len);
            } else if (!lynx_internal::gf16_row1_ws_fast(
                           kt->isa, nz_c16, nz, nz_in, d0, len, ws, ws_bytes)) {
                kt->gf16_mul_add_batch(nz_c16, 1u, nz, nz_in, &d0, len, false);
            }
        }
        const uint8_t* x_srcs[64];
        x_srcs[0] = w_dsts[0];
        for (uint32_t j = 0u; j < xor_cnt; ++j) {
            x_srcs[1u + j] = w_srcs[xor_idx[j]];
        }
        kt->xor_multi_region(w_dsts[1], x_srcs, 1u + xor_cnt, len, false);
        return;
    }
    if (lrc->base_field_bits == 8u) {
        kt->gf8_matvec(&lrc->c8[0][0], row_cnt, src_cnt, w_srcs, w_dsts, len, false);
    } else {
        kt->gf16_mul_add_batch(&lrc->c16[0][0], row_cnt, src_cnt, w_srcs, w_dsts, len, false);
    }
}

struct LrcPrepSubsetMtCtx {
    const lynx_internal::KernelTable*  kt;
    const lynx_internal::lrc::LrcPlan* lrc;
    const uint16_t*                    xor_idx;
    const uint8_t* const*              srcs;
    uint8_t* const*                    dsts;
    std::size_t                        shard_bytes;
    std::size_t                        tile_strip;
    uint32_t                           src_cnt;
    uint32_t                           row_cnt;
    uint32_t                           xor_cnt;
    uint32_t                           eff_workers;
    uint8_t*                           scratch;
    std::size_t                        stride;
    uint32_t                           bad_worker;
};

void LYNX_CALL lrc_prep_subset_mt_task(
    void*       arg,
    uint32_t    worker,
    std::size_t begin,
    std::size_t end) noexcept {
    auto* ctx = static_cast<LrcPrepSubsetMtCtx*>(arg);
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
    if (ctx->src_cnt > 64u || ctx->row_cnt == 0u || ctx->row_cnt > 4u) {
        LYNX_ATOMIC_STORE_U32_RELAXED(&ctx->bad_worker, 1u);
        return;
    }
    const uint8_t* w_srcs[64];
    for (uint32_t i = 0u; i < ctx->src_cnt; ++i) {
        w_srcs[i] = ctx->srcs[i] + off_beg;
    }
    uint8_t* w_dsts[4];
    for (uint32_t r0 = 0u; r0 < ctx->row_cnt; ++r0) {
        w_dsts[r0] = ctx->dsts[r0] + off_beg;
    }
    execute_lrc_subset_tile_leaf(
        ctx->kt, ctx->lrc, ctx->xor_idx, ctx->xor_cnt, ctx->src_cnt, ctx->row_cnt,
        w_srcs, w_dsts, len,
        ctx->scratch ? ctx->scratch + worker * ctx->stride : nullptr, ctx->stride);
}

static LYNX_NOINLINE LynxResult execute_lrc_prepared_subset_rows(
    const lynx_internal::KernelTable* kt,
    const LrcPreparedIoPlan*          lrc_prep,
    const lynx_ro_t*                  in_ro,
    std::size_t                       expected_in_slots,
    bool                              is_src_space,
    uint8_t* const*                   dsts,
    std::size_t                       shard_bytes,
    const lynx_exec_t*                exec,
    void*                             sub_ws,
    std::size_t                       sub_ws_bytes) noexcept {
    if (lrc_prep->direct_cnt > 64u || lrc_prep->global_row == 0u || lrc_prep->global_row > 4u) {
        return LYNX_BAD_SLICE;
    }
    const uint8_t* srcs[64];
    for (uint32_t i = 0u; i < lrc_prep->direct_cnt; ++i) {
        const LrcBoundSlot& bs = lrc_prep->bound_slots[lrc_prep->direct_bound_idx[i]];
        if (is_src_space) {
            if (bs.source_buf >= expected_in_slots ||
                bs.source_buf_off + bs.pkt_len > in_ro[bs.source_buf].bytes ||
                in_ro[bs.source_buf].data == nullptr) {
                return LYNX_BAD_SLICE;
            }
            srcs[i] = static_cast<const uint8_t*>(in_ro[bs.source_buf].data) + bs.source_buf_off;
        } else {
            if (bs.exact_slot >= expected_in_slots ||
                bs.exact_rel_off + bs.pkt_len > in_ro[bs.exact_slot].bytes ||
                in_ro[bs.exact_slot].data == nullptr) {
                return LYNX_BAD_SLICE;
            }
            srcs[i] = static_cast<const uint8_t*>(in_ro[bs.exact_slot].data) + bs.exact_rel_off;
        }
    }
    const uint16_t* xor_idx = &lrc_prep->direct_bound_idx[64u];
    const uint32_t  xor_cnt = lrc_prep->reserved0;
    const uint32_t  workers = (exec != nullptr) ? exec->workers : 1u;
    const std::size_t unit  = (lrc_prep->cached_lrc.base_field_bits == 16u) ? 256u : 64u;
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
            LrcPrepSubsetMtCtx mctx{
                kt, &lrc_prep->cached_lrc, xor_idx, srcs, dsts,
                shard_bytes, tile_strip, lrc_prep->direct_cnt, lrc_prep->global_row,
                xor_cnt, eff_w, static_cast<uint8_t*>(sub_ws),
                (sub_ws_bytes / eff_w) & ~std::size_t{63u}, 0u
            };
            exec->parallel_for(exec->ctx, eff_w, tile_cnt, &lrc_prep_subset_mt_task, &mctx);
            return (LYNX_ATOMIC_LOAD_U32_RELAXED(&mctx.bad_worker) != 0u)
                       ? LYNX_INVALID_ARGUMENT
                       : LYNX_SUCCESS;
        }
    }
    execute_lrc_subset_tile_leaf(
        kt, &lrc_prep->cached_lrc, xor_idx, xor_cnt, lrc_prep->direct_cnt, lrc_prep->global_row,
        srcs, dsts, shard_bytes, static_cast<uint8_t*>(sub_ws), sub_ws_bytes);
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
                bs.source_buf_off + bs.pkt_len > in_ro[bs.source_buf].bytes ||
                in_ro[bs.source_buf].data == nullptr) {
                return LYNX_BAD_SLICE;
            }
            srcs[i] = static_cast<const uint8_t*>(in_ro[bs.source_buf].data) + bs.source_buf_off;
        } else {
            if (bs.exact_slot >= expected_in_slots ||
                bs.exact_rel_off + bs.pkt_len > in_ro[bs.exact_slot].bytes ||
                in_ro[bs.exact_slot].data == nullptr) {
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
        lrc_plan->engine.variant,
        lrc_plan->base.k,
        lrc_plan->base.l,
        lrc_plan->base.r,
        lrc_plan->base.n,
        lrc_plan->base.alpha,
        lrc_plan->base.symbol_bytes,
        lrc_plan->engine.base_field_bits
    };
    return lynx_internal::lrc::lrc_workspace_bytes_mt_geom(geom, op, shard_bytes, workers);
}

/* ========================================================================== */
/* Segmented Input / Output Validation, Overlap & Materialization Engine      */
/* ========================================================================== */

bool view_overlaps_span(const lynx_in_t* in, const void* ptr, std::size_t len,
                        bool include_payload = true) noexcept {
    if (in == nullptr || len == 0u || ptr == nullptr) {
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
    if (!include_payload) return false;
    for (std::size_t i = 0u; i < in->count; ++i) {
        if (ranges_overlap(ptr, len, in->buffers[i].data, in->buffers[i].bytes)) {
            return true;
        }
    }
    return false;
}

bool out_meta_overlaps_span(const lynx_out_t* out, const void* ptr, std::size_t len) noexcept {
    if (out == nullptr || len == 0u || ptr == nullptr) {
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
    if (exec == nullptr || len == 0u || ptr == nullptr) {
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

// Iterative heapsort has bounded stack use and needs no allocator, including
// for adversarial permutations. Already ordered descriptor tables stay borrowed.
template<class T, class Less>
void sort_descriptors(T* a, std::size_t count, Less less) noexcept {
    auto sift = [&](std::size_t root, std::size_t end) {
        const T value = a[root];
        while (root < end / 2u) {
            std::size_t child = root * 2u + 1u;
            if (child + 1u < end && less(a[child], a[child + 1u])) ++child;
            if (!less(value, a[child])) break;
            a[root] = a[child];
            root = child;
        }
        a[root] = value;
    };
    for (std::size_t i = count / 2u; i > 0u; --i) sift(i - 1u, count);
    for (std::size_t end = count; end > 1u; ) {
        --end;
        const T value = a[end];
        a[end] = a[0];
        a[0] = value;
        sift(0u, end);
    }
}

LynxResult order_pieces(const lynx_piece_t*& pieces, std::size_t count, BumpArena& arena) noexcept {
    auto less = [](const lynx_piece_t& a, const lynx_piece_t& b) {
        return a.slot < b.slot || (a.slot == b.slot && a.slot_off < b.slot_off);
    };
    for (std::size_t i = 1u; i < count; ++i) {
        if (!less(pieces[i], pieces[i - 1u])) continue;
        // validate_in/out checked the descriptor array size and address range.
        const std::size_t bytes = count * sizeof(lynx_piece_t);
        auto* copy = reinterpret_cast<lynx_piece_t*>(bump_alloc(arena, bytes));
        if (!copy) return LYNX_WORKSPACE_TOO_SMALL;
        std::memcpy(copy, pieces, bytes);
        sort_descriptors(copy, count, less);
        pieces = copy;
        break;
    }
    return LYNX_SUCCESS;
}

// Consume one whole slot. Equal offsets, nested overlaps, holes and tails
// all fail the same cursor check, independent of original descriptor order.
LynxResult take_slot(const lynx_piece_t* pieces, std::size_t count, std::size_t slot,
                     uint64_t len, bool optional, std::size_t& next) noexcept {
    uint64_t cursor = 0u;
    while (next < count && pieces[next].slot == slot) {
        const auto& pc = pieces[next++];
        if (!pc.len || pc.slot_off != cursor || pc.len > len - cursor) return LYNX_BAD_SLICE;
        cursor += pc.len;
    }
    if (cursor == 0u && optional) return LYNX_SUCCESS;
    return cursor == len && cursor != 0u ? LYNX_SUCCESS : LYNX_BAD_SLICE;
}

struct OutputSpan {
    std::uintptr_t lo;
    std::uintptr_t hi;
};

/*
 * Check workspace & output payload spans against all inputs, metadata, and each
 * other. Prove workspace disjoint before using it for temporary descriptors.
 * `in` may be nullptr (e.g. in-place `lynx_correct_views` where `out` is both in & out).
 */
LynxResult preflight_io_overlaps(
    const lynx_plan_t*       plan,
    const lynx_schedule_t* sched,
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

    if (!out) return LYNX_SUCCESS;

    // Check every referenced byte range against workspace before writing
    // scratch. Unused gaps in segmented output buffers may alias other data.
    const std::size_t count = out->pieces ? out->piece_count : out->count;
    auto output_span = [&](std::size_t i, ByteSpan& span) {
        if (!out->pieces) {
            span = {out->buffers[i].data, out->buffers[i].bytes};
            return true;
        }
        const auto& pc = out->pieces[i];
        if (pc.buffer == LYNX_ZERO || pc.buffer >= out->count || !pc.len) return false;
        const auto& b = out->buffers[pc.buffer];
        if (!b.data || pc.buffer_off > b.bytes || pc.len > b.bytes - pc.buffer_off) return false;
        span = {static_cast<const uint8_t*>(b.data) + pc.buffer_off, static_cast<std::size_t>(pc.len)};
        return true;
    };
    for (std::size_t i = 0u; i < count; ++i) {
        ByteSpan b{};
        if (!output_span(i, b)) return LYNX_BAD_SLICE;
        if (ranges_overlap(b.ptr, b.len, ws_ptr, ws_len) ||
            span_overlaps_list(b.ptr, b.len, fixed_meta, 5u) ||
            exec_meta_overlaps_span(exec, b.ptr, b.len) ||
            view_overlaps_span(in, b.ptr, b.len, false) ||
            out_meta_overlaps_span(out, b.ptr, b.len)) return LYNX_OVERLAP;
    }

    OutputSpan small[8];
    OutputSpan* spans = small;
    if (count > 8u) {
        auto arena = make_bump_arena(exec->workspace.data, ws_len);
        std::size_t bytes = 0u;
        if (!checked_mul_sz(count, sizeof(OutputSpan), &bytes)) return LYNX_OVERFLOW;
        spans = static_cast<OutputSpan*>(bump_alloc_pod(arena, bytes));
        if (!spans) return LYNX_WORKSPACE_TOO_SMALL;
    }
    std::size_t used = 0u;
    bool ordered = true;
    for (std::size_t i = 0u; i < count; ++i) {
        ByteSpan b{};
        if (!output_span(i, b)) return LYNX_BAD_SLICE;
        if (!b.len) continue;
        const auto lo = reinterpret_cast<std::uintptr_t>(b.ptr);
        if (used && lo < spans[used - 1u].lo) ordered = false;
        spans[used++] = {lo, lo + b.len};
    }
    if (!ordered) {
        sort_descriptors(spans, used, [](OutputSpan a, OutputSpan b) { return a.lo < b.lo; });
    }
    for (std::size_t i = 1u; i < used; ++i) {
        if (spans[i].lo < spans[i - 1u].hi) return LYNX_OVERLAP;
    }
    // Read-only buffers may overlap each other. Probe the disjoint output
    // intervals once per input, including bytes outside input pieces.
    if (in && used) {
        for (std::size_t i = 0u; i < in->count; ++i) {
            const auto& b = in->buffers[i];
            if (!b.bytes) continue;
            const auto lo = reinterpret_cast<std::uintptr_t>(b.data);
            if (lo >= spans[used - 1u].hi || lo + b.bytes <= spans[0].lo) continue;
            std::size_t first = 0u, last = used;
            while (first < last) {
                const std::size_t mid = first + (last - first) / 2u;
                if (spans[mid].hi <= lo) first = mid + 1u;
                else last = mid;
            }
            if (first < used && spans[first].lo < lo + b.bytes) return LYNX_OVERLAP;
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

    const auto* pieces = in->pieces;
    LynxResult rc = order_pieces(pieces, pc_cnt, arena);
    if (rc != LYNX_SUCCESS) return rc;
    uint8_t* shared_zero_buf = nullptr;
    std::size_t next = 0u;
    for (std::size_t s = 0u; s < slot_count; ++s) {
        const std::size_t first = next;
        const bool erased = optional_null_mask && optional_null_mask[s];
        rc = take_slot(pieces, pc_cnt, s, slot_lens[s], erased, next);
        if (rc != LYNX_SUCCESS) return rc;
        if (erased) {
            out_slots[s] = {nullptr, 0u};
            continue;
        }
        const auto& head = pieces[first];
        if (next == first + 1u && head.buffer != LYNX_ZERO) {
            const auto* base = static_cast<const uint8_t*>(in->buffers[head.buffer].data);
            out_slots[s] = {base + head.buffer_off, slot_lens[s]};
            continue;
        }
        bool all_zero = true;
        for (std::size_t i = first; i < next; ++i) {
            if (pieces[i].buffer != LYNX_ZERO) {
                all_zero = false;
                break;
            }
        }
        // A locate candidate may later be modified by the BDD decoder.
        // In that case even zero slots must have independent storage.
        if (all_zero && !optional_null_mask) {
            if (!shared_zero_buf) {
                shared_zero_buf = bump_alloc(arena, max_zero_len);
                if (!shared_zero_buf) return LYNX_WORKSPACE_TOO_SMALL;
                std::memset(shared_zero_buf, 0, max_zero_len);
            }
            out_slots[s] = {shared_zero_buf, slot_lens[s]};
            continue;
        }
        uint8_t* stitch = bump_alloc(arena, slot_lens[s]);
        if (!stitch) return LYNX_WORKSPACE_TOO_SMALL;
        for (std::size_t i = first; i < next; ++i) {
            const auto& pc = pieces[i];
            if (pc.buffer == LYNX_ZERO) {
                std::memset(stitch + pc.slot_off, 0, static_cast<std::size_t>(pc.len));
            } else {
                const auto* base = static_cast<const uint8_t*>(in->buffers[pc.buffer].data);
                std::memcpy(stitch + pc.slot_off, base + pc.buffer_off, static_cast<std::size_t>(pc.len));
            }
        }
        out_slots[s] = {stitch, slot_lens[s]};
    }
    return next == pc_cnt ? LYNX_SUCCESS : LYNX_BAD_SLICE;
}

// Borrow direct and single-piece inputs. Only fragmented slots need gathering.
// The mutable engine pointer table may reference a borrowed slot only for
// read-only operations. Erasure outputs and mutating BDD candidates are private.
LynxResult stage_locate_inputs(
    const lynx_in_t* in, std::size_t n, std::size_t shard_bytes, const uint8_t* is_erased,
    BumpArena& arena, lynx_ro_t* slots, uint8_t** ptrs, uint8_t* staged) noexcept {
    auto* lens = static_cast<std::size_t*>(bump_alloc_pod(arena, n * sizeof(std::size_t)));
    if (!lens) return LYNX_WORKSPACE_TOO_SMALL;
    for (std::size_t i = 0u; i < n; ++i) lens[i] = shard_bytes;
    const LynxResult rc = materialize_inputs(in, n, lens, is_erased, arena, slots);
    if (rc != LYNX_SUCCESS) return rc;
    for (std::size_t i = 0u; i < n; ++i) {
        ptrs[i] = static_cast<uint8_t*>(const_cast<void*>(slots[i].data));
        staged[i] = ranges_overlap(slots[i].data, slots[i].bytes, arena.base, arena.off) ? 1u : 0u;
    }
    return LYNX_SUCCESS;
}

/*
 * Prepare output view `out` for `slot_count` contiguous shards of `shard_bytes`:
 *   - Validates exact complete non-overlapping coverage of `[0, shard_bytes)` per slot.
 *   - Sets `out_ptrs[s]` to direct caller pointer when 1:1 or 1-piece AND `!force_stage`,
 *     otherwise allocates a 64B-aligned staged buffer in `arena` and marks `slot_staged[s] = 1`.
 *   - If `preload_from_caller` is true (in-place `lynx_correct_views` with segmented pieces),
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
    uint8_t*          slot_staged,
    const uint8_t*    is_erased = nullptr) noexcept {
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
                if (preload_from_caller && (!is_erased || !is_erased[s])) {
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

    const auto* pieces = out->pieces;
    LynxResult rc = order_pieces(pieces, pc_cnt, arena);
    if (rc != LYNX_SUCCESS) return rc;
    std::size_t next = 0u;
    for (std::size_t s = 0u; s < slot_count; ++s) {
        const std::size_t first = next;
        rc = take_slot(pieces, pc_cnt, s, slen, false, next);
        if (rc != LYNX_SUCCESS) return rc;
        if (!force_stage && next == first + 1u) {
            const auto& pc = pieces[first];
            out_ptrs[s] = static_cast<uint8_t*>(out->buffers[pc.buffer].data) + pc.buffer_off;
            slot_staged[s] = 0u;
            continue;
        }
        uint8_t* st = bump_alloc(arena, shard_bytes);
        if (!st) return LYNX_WORKSPACE_TOO_SMALL;
        if (preload_from_caller && (!is_erased || !is_erased[s])) {
            for (std::size_t i = first; i < next; ++i) {
                const auto& pc = pieces[i];
                const auto* src = static_cast<const uint8_t*>(out->buffers[pc.buffer].data);
                std::memcpy(st + pc.slot_off, src + pc.buffer_off, static_cast<std::size_t>(pc.len));
            }
        }
        out_ptrs[s] = st;
        slot_staged[s] = 1u;
    }
    return next == pc_cnt ? LYNX_SUCCESS : LYNX_BAD_SLICE;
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

LynxResult prepare_variable_outputs(
    const lynx_out_t*   out,
    const lynx_range_t* out_specs,
    std::size_t         slot_count,
    bool                force_stage,
    BumpArena&          arena,
    uint8_t**           out_ptrs,
    uint8_t*            slot_staged) noexcept {
    if (out->flags != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (out->pieces == nullptr) {
        if (out->count != slot_count) {
            return LYNX_INVALID_ARGUMENT;
        }
        for (std::size_t s = 0u; s < slot_count; ++s) {
            const uint64_t spec_len = out_specs[s].len;
            if (spec_len > static_cast<uint64_t>(SIZE_MAX)) {
                return LYNX_OVERFLOW;
            }
            const std::size_t slen = static_cast<std::size_t>(spec_len);
            const lynx_rw_t& b = out->buffers[s];
            if (b.bytes != slen) {
                return LYNX_INVALID_SIZE;
            }
            if (b.bytes > 0u && b.data == nullptr) {
                return LYNX_INVALID_ARGUMENT;
            }
            if (force_stage) {
                uint8_t* st = bump_alloc(arena, slen);
                if (st == nullptr) {
                    return LYNX_WORKSPACE_TOO_SMALL;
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
    for (std::size_t i = 0u; i < pc_cnt; ++i) {
        const lynx_piece_t& pc = out->pieces[i];
        if (pc.slot >= slot_count || pc.buffer == LYNX_ZERO || pc.buffer >= out->count || pc.len == 0u) {
            return LYNX_BAD_SLICE;
        }
        const uint64_t slen = out_specs[pc.slot].len;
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

    const auto* pieces = out->pieces;
    LynxResult rc = order_pieces(pieces, pc_cnt, arena);
    if (rc != LYNX_SUCCESS) return rc;
    std::size_t next = 0u;
    for (std::size_t s = 0u; s < slot_count; ++s) {
        const uint64_t spec_len = out_specs[s].len;
        if (spec_len > static_cast<uint64_t>(SIZE_MAX)) {
            return LYNX_OVERFLOW;
        }
        const std::size_t slen = static_cast<std::size_t>(spec_len);
        const std::size_t first = next;
        rc = take_slot(pieces, pc_cnt, s, spec_len, false, next);
        if (rc != LYNX_SUCCESS) return rc;
        if (!force_stage && next == first + 1u) {
            const auto& pc = pieces[first];
            out_ptrs[s]    = static_cast<uint8_t*>(out->buffers[pc.buffer].data) + pc.buffer_off;
            slot_staged[s] = 0u;
            continue;
        }
        uint8_t* st = bump_alloc(arena, slen);
        if (!st) return LYNX_WORKSPACE_TOO_SMALL;
        out_ptrs[s]    = st;
        slot_staged[s] = 1u;
    }
    return next == pc_cnt ? LYNX_SUCCESS : LYNX_BAD_SLICE;
}

void scatter_variable_outputs(
    const lynx_out_t*   out,
    const lynx_range_t* out_specs,
    std::size_t         slot_count,
    uint8_t* const*     staged_ptrs,
    const uint8_t*      slot_staged) noexcept {
    if (out->pieces == nullptr) {
        for (std::size_t s = 0u; s < slot_count; ++s) {
            if (slot_staged[s] == 0u) {
                continue;
            }
            if (out->buffers[s].data != staged_ptrs[s]) {
                std::memcpy(out->buffers[s].data, staged_ptrs[s], static_cast<std::size_t>(out_specs[s].len));
            }
        }
        return;
    }
    for (std::size_t k = 0u; k < out->piece_count; ++k) {
        const lynx_piece_t& pc = out->pieces[k];
        if (slot_staged[pc.slot] == 0u) {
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
    std::size_t src_raw = 0u, src_a = 0u, nodes_raw = 0u, nodes_a = 0u;
    std::size_t map_raw = 0u, map_a = 0u;
    std::size_t out_raw = 0u, out_a = 0u, out_nodes_raw = 0u, out_nodes_a = 0u;
    std::size_t eng_a = 0u;
    if (!checked_align64_sz(sizeof(lynx_schedule_t), &hdr_a) ||
        !checked_mul_sz(region_count, sizeof(lynx_region_t), &reg_raw) ||
        !checked_align64_sz(reg_raw, &reg_a) ||
        !checked_mul_sz(exact_count, sizeof(lynx_range_t), &ex_raw) ||
        !checked_align64_sz(ex_raw, &ex_a) ||
        !checked_mul_sz(source_count, sizeof(lynx_source_t), &src_raw) ||
        !checked_align64_sz(src_raw, &src_a) ||
        !checked_mul_sz(source_count, sizeof(uint32_t), &nodes_raw) ||
        !checked_align64_sz(nodes_raw, &nodes_a) ||
        !checked_mul_sz(map_count, sizeof(lynx_piece_t), &map_raw) ||
        !checked_align64_sz(map_raw, &map_a) ||
        !checked_mul_sz(output_count, sizeof(lynx_range_t), &out_raw) ||
        !checked_align64_sz(out_raw, &out_a) ||
        !checked_mul_sz(output_count, sizeof(uint32_t), &out_nodes_raw) ||
        !checked_align64_sz(out_nodes_raw, &out_nodes_a) ||
        !checked_align64_sz(extra_engine_bytes, &eng_a)) {
        return false;
    }
    std::size_t total = hdr_a;
    if (!checked_add_sz(total, reg_a, &total) ||
        !checked_add_sz(total, ex_a, &total) ||
        !checked_add_sz(total, src_a, &total) ||
        !checked_add_sz(total, nodes_a, &total) ||
        !checked_add_sz(total, map_a, &total) ||
        !checked_add_sz(total, out_a, &total) ||
        !checked_add_sz(total, out_nodes_a, &total) ||
        !checked_add_sz(total, eng_a, &total)) {
        return false;
    }
    *out_bytes = total;
    return true;
}

// These ABI records contain only fixed-width unsigned integers in hash
// order. On little-endian hosts the padding-free bytes are already canonical.
static_assert(sizeof(lynx_range_t) == 24u && sizeof(lynx_region_t) == 64u &&
              sizeof(lynx_source_t) == 32u && sizeof(lynx_piece_t) == 32u);

void compute_recipe_hash(
    const lynx_hash_t&  wire_hash,
    LynxOperation       op,
    LynxRepairMode      method,
    const lynx_repair_request_t& request,
    const uint32_t*     repair_erased,
    uint32_t            repair_erased_count,
    const lynx_range_t* exact,
    std::size_t         exact_count,
    const lynx_range_t* outputs,
    std::size_t         output_count,
    lynx_hash_t*        out_hash) noexcept {
    lynx_internal::integrity::Sha256Ctx ctx;
    lynx_internal::integrity::sha256_init(&ctx);
    static constexpr char kDomain[15] = "LYNX-RECIPE-V2";
    lynx_internal::integrity::sha256_update(&ctx, kDomain, sizeof(kDomain));
    lynx_internal::integrity::sha256_update(&ctx, wire_hash.bytes, LYNX_HASH_BYTES);
    // Batch the fixed-width little-endian prefix in wire order.
    uint8_t prefix[6u * 4u + 4u * 3u * 8u + 4u];
    put_le32_buf(prefix, op);
    put_le32_buf(prefix + 4u, method);
    put_le32_buf(prefix + 8u, request.method);
    put_le32_buf(prefix + 12u, request.objective);
    put_le32_buf(prefix + 16u, request.trust);
    put_le32_buf(prefix + 20u, request.max_helpers);
    for (size_t i = 0; i < 4; ++i) {
        auto* masks = prefix + 24u + 24u * i;
        put_le64_buf(masks, request.unavailable.words[i]);
        put_le64_buf(masks + 8u, request.wanted.words[i]);
        put_le64_buf(masks + 16u, request.slow.words[i]);
    }
    put_le32_buf(prefix + sizeof(prefix) - 4u, repair_erased_count);
    lynx_internal::integrity::sha256_update(&ctx, prefix, sizeof(prefix));
    for (uint32_t i = 0u; i < repair_erased_count; ++i) {
        sha_u32(&ctx, repair_erased[i]);
    }
    sha_u64(&ctx, static_cast<uint64_t>(exact_count));
    if constexpr (std::endian::native == std::endian::little) {
        lynx_internal::integrity::sha256_update(&ctx, exact, exact_count * sizeof(*exact));
    } else {
    for (std::size_t i = 0u; i < exact_count; ++i) {
            sha_u32(&ctx, exact[i].node);
            sha_u32(&ctx, exact[i].role);
            sha_u64(&ctx, exact[i].off);
            sha_u64(&ctx, exact[i].len);
        }
    }
    sha_u64(&ctx, static_cast<uint64_t>(output_count));
    if constexpr (std::endian::native == std::endian::little) {
        lynx_internal::integrity::sha256_update(&ctx, outputs, output_count * sizeof(*outputs));
    } else {
    for (std::size_t i = 0u; i < output_count; ++i) {
            sha_u32(&ctx, outputs[i].node);
            sha_u32(&ctx, outputs[i].role);
            sha_u64(&ctx, outputs[i].off);
            sha_u64(&ctx, outputs[i].len);
        }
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
    if constexpr (std::endian::native == std::endian::little) {
        lynx_internal::integrity::sha256_update(&ctx, regions, region_count * sizeof(*regions));
    } else {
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
    }
    sha_u64(&ctx, static_cast<uint64_t>(source_count));
    if constexpr (std::endian::native == std::endian::little) {
        lynx_internal::integrity::sha256_update(&ctx, sources, source_count * sizeof(*sources));
    } else {
    for (std::size_t i = 0u; i < source_count; ++i) {
            sha_u32(&ctx, sources[i].kind);
            sha_u32(&ctx, sources[i].node);
            sha_u32(&ctx, sources[i].region);
            sha_u32(&ctx, sources[i].mem_align);
            sha_u64(&ctx, sources[i].off);
            sha_u64(&ctx, sources[i].len);
        }
    }
    sha_u64(&ctx, static_cast<uint64_t>(map_count));
    if constexpr (std::endian::native == std::endian::little) {
        lynx_internal::integrity::sha256_update(&ctx, map, map_count * sizeof(*map));
    } else {
    for (std::size_t i = 0u; i < map_count; ++i) {
            sha_u32(&ctx, map[i].slot);
            sha_u32(&ctx, map[i].buffer);
            sha_u64(&ctx, map[i].slot_off);
            sha_u64(&ctx, map[i].buffer_off);
            sha_u64(&ctx, map[i].len);
        }
    }
    lynx_internal::integrity::sha256_final(&ctx, out_hash->bytes);
}

bool is_pow2_u64(uint64_t v) noexcept {
    return (v != 0u) && ((v & (v - UINT64_C(1))) == 0u);
}

/* Compute worst-case (max_exact, max_sources, max_map) bounds for repair/rebind. */
LynxResult compute_coalesce_bounds(
    const lynx_plan_t*         plan,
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
    if (g.profile == LYNX_PROFILE_CLAY_SHARED16) {
        return static_cast<std::size_t>(g.n_real) * 16u;
    }
    const std::size_t per_h = static_cast<std::size_t>(g.alpha / g.r);
    return (per_h > 0u) ? (static_cast<std::size_t>(g.n_real) * per_h)
                        : static_cast<std::size_t>(g.n_real);
}

/* Pack finalized schedule into caller's 64B-aligned `build->storage` arena. */
LynxResult materialize_io_plan(
    const lynx_plan_t*                           plan,
    LynxRepairMode                            resolved_method,
    const lynx_repair_request_t&              request,
    const void*                               coefficients,
    const uint32_t*                           repair_erased,
    uint32_t                                  repair_erased_count,
    const uint32_t*                           wanted_nodes,
    uint32_t                                  wanted_count,
    const lynx_region_t*                      regions,
    std::size_t                               region_count,
    const lynx_internal::io::CoalesceOutputs& co,
    const lynx_hash_t*                        reuse_recipe_hash,
    ScheduleBuild*                             build,
    std::size_t                               exact_storage_bytes,
    uint32_t                                  provenance_tag = 0u,
    const lynx_range_t*                       custom_outputs = nullptr,
    std::size_t                               custom_output_count = 0u,
    const void*                               custom_eng_prep = nullptr,
    std::size_t                               custom_eng_prep_bytes = 0u) noexcept {
    BumpArena st_arena = make_bump_arena(build->storage.data, build->storage.bytes);
    void* hdr_raw = bump_alloc_zero(st_arena, sizeof(lynx_schedule_t));
    if (hdr_raw == nullptr) {
        return LYNX_STORAGE_TOO_SMALL;
    }
    auto* sched = static_cast<lynx_schedule_t*>(hdr_raw);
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

    auto* source_nodes = static_cast<uint32_t*>(bump_alloc_pod(st_arena, co.source_count * sizeof(uint32_t)));
    if (co.source_count && !source_nodes) return LYNX_STORAGE_TOO_SMALL;
    for (size_t i = 0; i < co.source_count; ++i) source_nodes[i] = dst_sources[i].node;

    lynx_piece_t* dst_map = nullptr;
    if (co.map_count > 0u) {
        void* raw = bump_alloc(st_arena, co.map_count * sizeof(lynx_piece_t));
        if (raw == nullptr) {
            return LYNX_STORAGE_TOO_SMALL;
        }
        dst_map = static_cast<lynx_piece_t*>(
            std::memcpy(raw, co.map, co.map_count * sizeof(lynx_piece_t)));
    }

    const std::size_t eff_out_cnt =
        (custom_outputs != nullptr) ? custom_output_count : static_cast<std::size_t>(wanted_count);
    auto* dst_outputs = static_cast<lynx_range_t*>(
        bump_alloc_zero(st_arena, eff_out_cnt * sizeof(lynx_range_t)));
    if (eff_out_cnt > 0u && dst_outputs == nullptr) {
        return LYNX_STORAGE_TOO_SMALL;
    }
    uint32_t* dst_output_nodes = sched->wanted_nodes;
    if (custom_outputs != nullptr) {
        if (eff_out_cnt > 0u) {
            std::memcpy(dst_outputs, custom_outputs, eff_out_cnt * sizeof(lynx_range_t));
        }
        dst_output_nodes = static_cast<uint32_t*>(
            bump_alloc_pod(st_arena, eff_out_cnt * sizeof(uint32_t)));
        if (eff_out_cnt > 0u && dst_output_nodes == nullptr) {
            return LYNX_STORAGE_TOO_SMALL;
        }
        for (std::size_t i = 0u; i < eff_out_cnt; ++i) {
            dst_output_nodes[i] = dst_outputs[i].node;
        }
    } else {
        for (uint32_t i = 0u; i < wanted_count; ++i) {
            dst_outputs[i].node = sched->wanted_nodes[i];
            dst_outputs[i].role = LYNX_STORED;
            dst_outputs[i].off  = 0u;
            dst_outputs[i].len  = plan->shard_bytes;
        }
    }

    void* dst_eng_prep = nullptr;
    std::size_t dst_eng_prep_bytes = 0u;
    if (custom_eng_prep != nullptr && custom_eng_prep_bytes > 0u) {
        dst_eng_prep_bytes = custom_eng_prep_bytes;
        dst_eng_prep = bump_alloc_pod(st_arena, dst_eng_prep_bytes);
        if (dst_eng_prep == nullptr) {
            return LYNX_STORAGE_TOO_SMALL;
        }
        std::memcpy(dst_eng_prep, custom_eng_prep, dst_eng_prep_bytes);
    } else if (lynx_clay_r6::is_clay_r6_profile(static_cast<lynx_profile_t>(plan->profile))) {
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
            // clay_engine_prepare_io_plan clears its own destination.
            dst_eng_prep = bump_alloc_pod(st_arena, dst_eng_prep_bytes);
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
        const size_t coeff_bytes = coefficients ? plan->symbol_bytes * plan->n * wanted_count : 0u;
        dst_eng_prep_bytes += coeff_bytes;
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
        if (coefficients) {
            sched->subset_coefficients = std::memcpy(
                static_cast<uint8_t*>(dst_eng_prep) + lrc_prepared_io_plan_bytes(), coefficients, coeff_bytes);
            if (wanted_count <= 4u && plan->alpha == 1u) {
                build_lrc_prepared_io_plan(
                    as_lrc_plan(plan), sched->repair_erased, repair_erased_count,
                    &dst_co, dst_eng_prep, coefficients);
                const auto* lp = static_cast<const LrcPreparedIoPlan*>(dst_eng_prep);
                if (lp->kind != LRC_PREP_LOCAL_XOR_1LOSS &&
                    lp->kind != LRC_PREP_GLOBAL_ROW_1LOSS &&
                    lp->kind != LRC_PREP_LOCAL_XOR_2LOSS &&
                    lp->kind != LRC_PREP_SUBSET_ROWS) {
                    std::memset(dst_eng_prep, 0, sizeof(LrcPreparedIoPlan));
                }
            } else {
                std::memset(dst_eng_prep, 0, sizeof(LrcPreparedIoPlan));
            }
        } else {
            build_lrc_prepared_io_plan(
                as_lrc_plan(plan), sched->repair_erased, repair_erased_count, &dst_co, dst_eng_prep);
        }
    }

    sched->magic                 = kLynxIoPlanMagic;
    sched->engine_prepared       = dst_eng_prep;
    sched->engine_prepared_bytes = dst_eng_prep_bytes;
    sched->family              = plan->family;
    sched->profile             = plan->profile;
    sched->n                   = plan->n;
    sched->shard_bytes         = plan->shard_bytes;
    sched->subpacket_bytes     = plan->subpacket_bytes;
    sched->request             = request;
    sched->total_storage_bytes = exact_storage_bytes;

    lynx_schedule_info_t& info = sched->info;
    info.op                 = LYNX_OP_REPAIR;
    info.method             = resolved_method;
    info.objective          = request.objective;
    info.max_helpers        = request.max_helpers;
    info.output_nodes       = dst_output_nodes;
    info.source_nodes       = source_nodes;
    info.helper_count       = co.stats.helper_count;
    info.read_count         = co.stats.read_count;
    info.helpers            = co.stats.helpers;
    info.logical_bytes      = co.stats.logical_bytes;
    info.cached_bytes       = co.stats.cached_bytes;
    info.physical_bytes     = co.stats.physical_bytes;
    info.overread_bytes     = co.stats.overread_bytes;
    uint64_t out_bytes_sum = 0u;
    for (std::size_t i = 0u; i < eff_out_cnt; ++i) {
        if (!checked_add_u64(out_bytes_sum, dst_outputs[i].len, &out_bytes_sum)) {
            return LYNX_OVERFLOW;
        }
    }
    info.output_bytes       = out_bytes_sum;
    info.max_helper_bytes   = co.stats.max_helper_bytes;
    info.max_helper_extents = co.stats.max_helper_extents;
    info.trust              = request.trust;
    info.regions            = dst_regions;
    info.region_count       = region_count;
    info.exact              = dst_exact;
    info.exact_count        = co.exact_count;
    info.sources            = dst_sources;
    info.source_count       = co.source_count;
    info.map                = dst_map;
    info.map_count          = co.map_count;
    info.outputs            = dst_outputs;
    info.output_count       = eff_out_cnt;
    info.wire_hash          = plan->info.wire_hash;

    if (reuse_recipe_hash != nullptr) {
        info.recipe_hash = *reuse_recipe_hash;
    } else {
        compute_recipe_hash(
            plan->info.wire_hash, LYNX_OP_REPAIR, resolved_method, request,
            sched->repair_erased, repair_erased_count,
            dst_exact, co.exact_count, dst_outputs, eff_out_cnt, &info.recipe_hash);
    }
    compute_binding_hash(
        info.recipe_hash, dst_regions, region_count,
        dst_sources, co.source_count, dst_map, co.map_count, &info.binding_hash);

    *build->out = sched;
    return LYNX_SUCCESS;
}

/* ========================================================================== */
/* Clay VTC Parity Callback for lynx_correct_views()                                */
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
        if (staged_shards[i].bytes != shard_bytes || staged_shards[i].data == nullptr) {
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
        if (staged_shards[i].bytes != shard_bytes || staged_shards[i].data == nullptr) {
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

LynxResult sha_stream_slot_pieces(lynx_internal::integrity::Sha256Ctx*, const lynx_in_t*,
                                  std::size_t, uint64_t, std::size_t*) noexcept;

LynxResult execute_repair_core(
    const lynx_plan_t*       plan,
    const lynx_schedule_t* schedule,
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
    /* Enforce binding_hash freshness for LYNX_SOURCE_SLOTS. */
    if (in->space == LYNX_SOURCE_SLOTS) {
        if (!lynx_internal::integrity::digest_equal_ct(
                in->binding->bytes, schedule->info.binding_hash.bytes)) {
            return LYNX_STALE;
        }
    }

    const bool with_helpers = exec->auth && exec->auth->scheme == LYNX_HELPER_AND_TARGET_SHA256;
    if (schedule->info.trust == LYNX_REQUIRE_LEAVES && !with_helpers &&
        (!exec->auth || exec->auth->scheme != LYNX_LEAF_SHA256)) return LYNX_AUTH_REQUIRED;
    lynx_integrity_t helpers{}, targets{};
    const lynx_integrity_t* target_auth = exec->auth;
    if (exec->auth) {
        const std::size_t extra = with_helpers ? schedule->info.exact_count : 0u;
        if ((!with_helpers && exec->auth->scheme != LYNX_LEAF_SHA256) ||
            !exec->auth->leaves || exec->auth->leaf_count != extra + schedule->info.output_count)
            return LYNX_INVALID_ARGUMENT;
        if (with_helpers) {
            helpers = targets = *exec->auth;
            helpers.scheme = targets.scheme = LYNX_LEAF_SHA256;
            helpers.leaf_count = extra;
            targets.leaves += extra;
            targets.leaf_count -= extra;
            target_auth = &targets;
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
            exec->workspace.bytes >= as_lrc_plan(plan)->ws_repair) {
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
        in->pieces == nullptr && out->pieces == nullptr &&
        out->count >= 2u && out->count <= 4u &&
        schedule->repair_erased_count == out->count && schedule->wanted_count == out->count &&
        schedule->engine_prepared != nullptr &&
        schedule->engine_prepared_bytes >= sizeof(LrcPreparedIoPlan)) {
        const auto* lps = static_cast<const LrcPreparedIoPlan*>(schedule->engine_prepared);
        const std::size_t exp_slots = (in->space == LYNX_SOURCE_SLOTS)
                                          ? schedule->info.source_count
                                          : schedule->info.exact_count;
        const std::size_t sb = static_cast<std::size_t>(plan->shard_bytes);
        const std::size_t need_lrc_wss =
            (exec->workers > 1u)
                ? query_lrc_mt_workspace(
                      as_lrc_plan(plan), lynx_internal::lrc::LRC_OP_REPAIR_SUBPKT, sb, exec->workers)
                : as_lrc_plan(plan)->ws_repair;
        if (lps->magic == kLrcPreparedIoMagic && lps->kind == LRC_PREP_SUBSET_ROWS &&
            lps->global_row == out->count && in->count == exp_slots &&
            need_lrc_wss > 0u && exec->workspace.bytes >= need_lrc_wss) {
            bool nodes_ok = true;
            uint8_t* dsts_fast[4]{};
            for (std::size_t oi = 0u; oi < out->count; ++oi) {
                if (schedule->repair_erased[oi] != schedule->wanted_nodes[oi] ||
                    out->buffers[oi].bytes != sb ||
                    (sb > 0u && out->buffers[oi].data == nullptr)) {
                    nodes_ok = false;
                    break;
                }
                dsts_fast[oi] = static_cast<uint8_t*>(out->buffers[oi].data);
            }
            const bool src_sp = (in->space == LYNX_SOURCE_SLOTS);
            for (std::size_t i = 0u; i < exp_slots && nodes_ok; ++i) {
                const uint64_t l = src_sp ? schedule->info.sources[i].len : schedule->info.exact[i].len;
                if (in->buffers[i].bytes != l || (l > 0u && in->buffers[i].data == nullptr)) {
                    nodes_ok = false;
                }
            }
            if (nodes_ok) {
                return execute_lrc_prepared_subset_rows(
                    plan->kt, lps, in->buffers, exp_slots, src_sp, dsts_fast, sb,
                    exec, exec->workspace.data, exec->workspace.bytes);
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
            exec->workspace.bytes >= need_lrc_ws1) {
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

    BumpArena arena = make_bump_arena(exec->workspace.data, exec->workspace.bytes);

    /* Materialize input slots (LYNX_SOURCE_SLOTS or LYNX_EXACT_SLOTS). */
    const std::size_t expected_in_slots = (in->space == LYNX_SOURCE_SLOTS)
                                              ? schedule->info.source_count
                                              : schedule->info.exact_count;

    const lynx_ro_t* in_ro = nullptr;
    if (in->pieces == nullptr) {
        if (in->count != expected_in_slots) {
            return record_repair_diag(exec, LYNX_INVALID_ARGUMENT);
        }
        const bool src_sp = (in->space == LYNX_SOURCE_SLOTS);
        for (std::size_t i = 0u; i < expected_in_slots; ++i) {
            const uint64_t l = src_sp ? schedule->info.sources[i].len : schedule->info.exact[i].len;
            if (l > static_cast<uint64_t>(SIZE_MAX)) {
                return record_repair_diag(exec, LYNX_OVERFLOW);
            }
            const lynx_ro_t& b = in->buffers[i];
            if (b.bytes != static_cast<std::size_t>(l)) {
                return record_repair_diag(exec, LYNX_INVALID_SIZE);
            }
            if (b.bytes > 0u && b.data == nullptr) {
                return record_repair_diag(exec, LYNX_INVALID_ARGUMENT);
            }
        }
        in_ro = in->buffers;
    } else {
        std::size_t in_lens_bytes = 0u, in_ro_bytes = 0u;
        if (!checked_mul_sz(expected_in_slots, sizeof(std::size_t), &in_lens_bytes) ||
            !checked_mul_sz(expected_in_slots, sizeof(lynx_ro_t), &in_ro_bytes)) {
            return record_repair_diag(exec, LYNX_OVERFLOW);
        }
        auto* in_lens    = static_cast<std::size_t*>(bump_alloc_pod(arena, in_lens_bytes));
        auto* in_ro_mut  = static_cast<lynx_ro_t*>(bump_alloc_pod(arena, in_ro_bytes));
        if (expected_in_slots > 0u && (in_lens == nullptr || in_ro_mut == nullptr)) {
            return record_repair_diag(exec, LYNX_WORKSPACE_TOO_SMALL);
        }
        for (std::size_t i = 0u; i < expected_in_slots; ++i) {
            const uint64_t l = (in->space == LYNX_SOURCE_SLOTS)
                                   ? schedule->info.sources[i].len
                                   : schedule->info.exact[i].len;
            if (l > static_cast<uint64_t>(SIZE_MAX)) {
                return record_repair_diag(exec, LYNX_OVERFLOW);
            }
            in_lens[i] = static_cast<std::size_t>(l);
        }
        rc = materialize_inputs(in, expected_in_slots, in_lens, nullptr, arena, in_ro_mut);
        if (rc != LYNX_SUCCESS) return record_repair_diag(exec, rc);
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
        if (lynx_clay_r6::is_clay_r6_profile(static_cast<lynx_profile_t>(plan->profile))) {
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
            return record_repair_diag(exec, LYNX_OVERFLOW);
        }
        auto* id_src = static_cast<lynx_source_t*>(bump_alloc_zero(arena, id_src_bytes));
        auto* id_map = static_cast<lynx_piece_t*>(bump_alloc_zero(arena, id_map_bytes));
        if (ex_cnt > 0u && (id_src == nullptr || id_map == nullptr)) {
            return record_repair_diag(exec, LYNX_WORKSPACE_TOO_SMALL);
        }
        for (std::size_t i = 0u; i < ex_cnt; ++i) {
            id_src[i].kind      = LYNX_RESIDENT;
            id_src[i].node      = schedule->info.exact[i].node;
            id_src[i].region    = UINT32_MAX;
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

    // Authenticate logical ranges. Sector padding is outside the commitment.
    if (with_helpers) {
        if (in->space == LYNX_EXACT_SLOTS) {
            // Mixing full peers with single planes in a SIMD batch runs
            // every lane for the longest peer. Batch equal-length runs and
            // let the native backend use SHA instructions for short tails.
            const lynx_isa_t isa = (plan->isa != LYNX_ISA_SCALAR &&
                                    plan->isa == lynx_internal::active_kernel_table().isa)
                ? static_cast<lynx_isa_t>(LYNX_ISA_AUTO) : plan->isa;
            for (std::size_t i = 0; i < co_view.exact_count; ) {
                std::size_t end = i + 1;
                while (end < co_view.exact_count && in_ro[end].bytes == in_ro[i].bytes) ++end;
                helpers.leaf_count = end - i;
                rc = lynx_internal::integrity::verify_leaf_digests_for_isa(
                    plan->info.wire_hash, &helpers, co_view.exact + i, in_ro + i, end - i, isa);
                if (rc != LYNX_SUCCESS) break;
                helpers.leaves += end - i;
                i = end;
            }
        } else {
            lynx_in_t mapped{};
            mapped.buffers = in_ro;
            mapped.count = expected_in_slots;
            mapped.pieces = co_view.map;
            mapped.piece_count = co_view.map_count;
            std::size_t matched = 0u;
            for (std::size_t i = 0; i < co_view.exact_count; ++i) {
                const auto& leaf = helpers.leaves[i];
                if (leaf.generation > helpers.generation)
                    return record_repair_diag(exec, LYNX_INTEGRITY_FAILURE);
                lynx_internal::integrity::Sha256Ctx ctx;
                lynx_internal::integrity::leaf_digest_begin(
                    &ctx, plan->info.wire_hash, helpers.stripe_id, leaf.generation, co_view.exact[i],
                    plan->isa == LYNX_ISA_SCALAR);
                rc = sha_stream_slot_pieces(&ctx, &mapped, i, co_view.exact[i].len, &matched);
                if (rc != LYNX_SUCCESS) break;
                lynx_hash_t got;
                if (!lynx_internal::integrity::sha256_final_checked(&ctx, got.bytes)) return LYNX_OVERFLOW;
                if (!lynx_internal::integrity::digest_equal_ct(got.bytes, leaf.digest.bytes)) {
                    rc = LYNX_INTEGRITY_FAILURE;
                    break;
                }
            }
            if (rc == LYNX_SUCCESS && matched != mapped.piece_count) rc = LYNX_BAD_SLICE;
        }
        if (rc != LYNX_SUCCESS) return record_repair_diag(exec, rc);
    }

    /* Diagonal-MDS 4 KiB sector-burst repair execution path (variable-length sector extents). */
    if (schedule->reserved0 == lynx::cyclic::detail::kT16DiagBurstProvenance) {
        if (plan->profile != LYNX_PROFILE_TRANSPOSE_FLAT_T16 ||
            plan->layout != LYNX_LAYOUT_DIAGONAL_MDS ||
            schedule->engine_prepared == nullptr) {
            return record_repair_diag(exec, LYNX_BAD_STATE);
        }
        const std::size_t   out_cnt   = schedule->info.output_count;
        const lynx_range_t* out_specs = schedule->info.outputs;
        const bool          stage_out = (exec->auth != nullptr);

        auto* out_ptrs = static_cast<uint8_t**>(
            bump_alloc_pod(arena, out_cnt * sizeof(uint8_t*)));
        auto* out_staged = static_cast<uint8_t*>(
            bump_alloc_pod(arena, out_cnt * sizeof(uint8_t)));
        lynx_ro_t* burst_staged_ro = nullptr;
        if (stage_out && out_cnt > 0u) {
            burst_staged_ro = static_cast<lynx_ro_t*>(
                bump_alloc_pod(arena, out_cnt * sizeof(lynx_ro_t)));
        }
        if (out_cnt > 0u &&
            (out_ptrs == nullptr || out_staged == nullptr || (stage_out && burst_staged_ro == nullptr))) {
            return record_repair_diag(exec, LYNX_WORKSPACE_TOO_SMALL);
        }
        rc = prepare_variable_outputs(
            out, out_specs, out_cnt, stage_out, arena, out_ptrs, out_staged);
        if (rc != LYNX_SUCCESS) {
            return record_repair_diag(exec, rc);
        }

        void* sub_ws = nullptr;
        std::size_t sub_ws_bytes = 0u;
        bump_remaining(arena, &sub_ws, &sub_ws_bytes);
        if (sub_ws == nullptr) {
            return record_repair_diag(exec, LYNX_WORKSPACE_TOO_SMALL);
        }

        LynxResult run_rc = lynx::cyclic::detail::t16_diag_execute_burst_repair_mt(
            as_cyclic_plan(plan)->engine.impl.t16,
            *plan->kt,
            schedule->engine_prepared,
            schedule->engine_prepared_bytes,
            &co_view,
            in_ro,
            expected_in_slots,
            out_specs,
            out_cnt,
            out_ptrs,
            exec,
            sub_ws,
            sub_ws_bytes);

        if (run_rc == LYNX_SUCCESS && target_auth != nullptr) {
            for (std::size_t i = 0u; i < out_cnt; ++i) {
                burst_staged_ro[i].data  = out_ptrs[i];
                burst_staged_ro[i].bytes = static_cast<std::size_t>(out_specs[i].len);
            }
            const lynx_isa_t auth_isa =
                (plan->isa != LYNX_ISA_SCALAR &&
                 plan->isa == lynx_internal::active_kernel_table().isa)
                    ? static_cast<lynx_isa_t>(LYNX_ISA_AUTO)
                    : plan->isa;
            lynx_integrity_t batch_auth = *target_auth;
            for (std::size_t i = 0u; i < out_cnt;) {
                std::size_t end = i + 1u;
                while (end < out_cnt && burst_staged_ro[end].bytes == burst_staged_ro[i].bytes) {
                    ++end;
                }
                batch_auth.leaf_count = end - i;
                run_rc = lynx_internal::integrity::verify_leaf_digests_for_isa(
                    plan->info.wire_hash, &batch_auth, out_specs + i, burst_staged_ro + i, end - i, auth_isa);
                if (run_rc != LYNX_SUCCESS) {
                    break;
                }
                batch_auth.leaves += (end - i);
                i = end;
            }
        }

        if (run_rc == LYNX_SUCCESS) {
            scatter_variable_outputs(out, out_specs, out_cnt, out_ptrs, out_staged);
        }
        return record_repair_diag(exec, run_rc);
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
        return record_repair_diag(exec, LYNX_WORKSPACE_TOO_SMALL);
    }
    lynx_range_t* target_ranges = nullptr;
    lynx_ro_t*    staged_ro     = nullptr;
    if (force_stage_out && want_cnt > 0u) {
        target_ranges = static_cast<lynx_range_t*>(
            bump_alloc_pod(arena, static_cast<std::size_t>(want_cnt) * sizeof(lynx_range_t)));
        staged_ro = static_cast<lynx_ro_t*>(
            bump_alloc_pod(arena, static_cast<std::size_t>(want_cnt) * sizeof(lynx_ro_t)));
        if (target_ranges == nullptr || staged_ro == nullptr) {
            return record_repair_diag(exec, LYNX_WORKSPACE_TOO_SMALL);
        }
    }
    rc = prepare_outputs(out, want_cnt, shard_bytes, force_stage_out, false, arena,
                         want_ptrs, want_staged);
    if (rc != LYNX_SUCCESS) return record_repair_diag(exec, rc);

    /* Map repair_erased[0..rep_cnt) -> decode destination pointers. */
    uint32_t wi = 0u;
    for (uint32_t ri = 0u; ri < rep_cnt; ++ri) {
        if (wi < want_cnt && schedule->repair_erased[ri] == schedule->wanted_nodes[wi]) {
            decode_dst[ri] = want_ptrs[wi];
            ++wi;
        } else {
            uint8_t* discard = bump_alloc(arena, shard_bytes);
            if (discard == nullptr) {
                return record_repair_diag(exec, LYNX_WORKSPACE_TOO_SMALL);
            }
            decode_dst[ri] = discard;
        }
    }

    const lynx_integrity_t* engine_target_auth = strict_subset ? nullptr : target_auth;
    LynxResult run_rc = LYNX_INTERNAL_ERROR;

    if (lynx_clay_r6::is_clay_r6_profile(static_cast<lynx_profile_t>(plan->profile))) {
        void* sub_ws = nullptr;
        std::size_t sub_ws_bytes = 0u;
        bump_remaining(arena, &sub_ws, &sub_ws_bytes);
        if (sub_ws == nullptr) {
            return record_repair_diag(exec, LYNX_WORKSPACE_TOO_SMALL);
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
            return record_repair_diag(exec, LYNX_WORKSPACE_TOO_SMALL);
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
            return record_repair_diag(exec, LYNX_WORKSPACE_TOO_SMALL);
        }
        run_rc = lynx::cyclic::cyclic_engine_repair_from_sources_mt(
            as_cyclic_plan(plan)->engine,
            schedule->repair_erased,
            rep_cnt,
            &co_view,
            in_ro,
            expected_in_slots,
            decode_dst,
            shard_bytes,
            false,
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
                return record_repair_diag(exec, LYNX_WORKSPACE_TOO_SMALL);
            }
            run_rc = execute_lrc_prepared_2loss_xor(
                plan->kt, lrc_prep, in_ro, expected_in_slots, is_src_space,
                decode_dst[0], decode_dst[1], shard_bytes);
            if (run_rc == LYNX_BAD_SLICE) {
                return record_repair_diag(exec, LYNX_BAD_SLICE);
            }
        } else if (lrc_prep->kind == LRC_PREP_SUBSET_ROWS && rep_cnt == lrc_prep->global_row) {
            void* sub_ws = nullptr;
            std::size_t sub_ws_bytes = 0u;
            bump_remaining(arena, &sub_ws, &sub_ws_bytes);
            if (sub_ws == nullptr || need_lrc_ws == 0u || sub_ws_bytes < need_lrc_ws) {
                return record_repair_diag(exec, LYNX_WORKSPACE_TOO_SMALL);
            }
            run_rc = execute_lrc_prepared_subset_rows(
                plan->kt, lrc_prep, in_ro, expected_in_slots, is_src_space,
                decode_dst, shard_bytes, exec, sub_ws, sub_ws_bytes);
            if (run_rc == LYNX_BAD_SLICE) {
                return record_repair_diag(exec, LYNX_BAD_SLICE);
            }
        } else if (lrc_prep->kind == LRC_PREP_LOCAL_XOR_1LOSS ||
                   lrc_prep->kind == LRC_PREP_GLOBAL_ROW_1LOSS) {
            void* sub_ws = nullptr;
            std::size_t sub_ws_bytes = 0u;
            bump_remaining(arena, &sub_ws, &sub_ws_bytes);
            if (sub_ws == nullptr || need_lrc_ws == 0u || sub_ws_bytes < need_lrc_ws) {
                return record_repair_diag(exec, LYNX_WORKSPACE_TOO_SMALL);
            }
            run_rc = execute_lrc_prepared_1loss(
                plan->kt, lrc_prep, in_ro, expected_in_slots, is_src_space,
                decode_dst[0], shard_bytes, exec, sub_ws, sub_ws_bytes);
            if (run_rc == LYNX_BAD_SLICE) {
                return record_repair_diag(exec, LYNX_BAD_SLICE);
            }
        } else {
            const std::size_t total_slots = static_cast<std::size_t>(plan->n) *
                                            static_cast<std::size_t>(plan->alpha);
            std::size_t helper_pkts_bytes = 0u;
            if (!checked_mul_sz(total_slots, sizeof(const uint8_t*), &helper_pkts_bytes)) {
                return record_repair_diag(exec, LYNX_OVERFLOW);
            }
            auto* helper_pkts = static_cast<const uint8_t**>(bump_alloc_zero(arena, helper_pkts_bytes));
            if (helper_pkts == nullptr) {
                return record_repair_diag(exec, LYNX_WORKSPACE_TOO_SMALL);
            }
            for (uint32_t i = 0u; i < lrc_prep->num_bound_slots; ++i) {
                const LrcBoundSlot& bs = lrc_prep->bound_slots[i];
                if (is_src_space) {
                    if (bs.source_buf >= expected_in_slots ||
                        bs.source_buf_off + bs.pkt_len > in_ro[bs.source_buf].bytes ||
                        in_ro[bs.source_buf].data == nullptr) {
                        return record_repair_diag(exec, LYNX_BAD_SLICE);
                    }
                    helper_pkts[bs.dst_pkt_slot] =
                        static_cast<const uint8_t*>(in_ro[bs.source_buf].data) + bs.source_buf_off;
                } else {
                    if (bs.exact_slot >= expected_in_slots ||
                        bs.exact_rel_off + bs.pkt_len > in_ro[bs.exact_slot].bytes ||
                        in_ro[bs.exact_slot].data == nullptr) {
                        return record_repair_diag(exec, LYNX_BAD_SLICE);
                    }
                    helper_pkts[bs.dst_pkt_slot] =
                        static_cast<const uint8_t*>(in_ro[bs.exact_slot].data) + bs.exact_rel_off;
                }
            }
            void* sub_ws = nullptr;
            std::size_t sub_ws_bytes = 0u;
            bump_remaining(arena, &sub_ws, &sub_ws_bytes);
            if (sub_ws == nullptr) {
                return record_repair_diag(exec, LYNX_WORKSPACE_TOO_SMALL);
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
        /* LRC (300, 311, 312): stitch exact ranges into the sparse input grid. */
        const auto* lrc_plan = &as_lrc_plan(plan)->engine;

        const std::size_t ex_cnt = co_view.exact_count;
        const std::size_t total_slots = static_cast<std::size_t>(plan->n) *
                                        static_cast<std::size_t>(plan->alpha);
        std::size_t exact_ro_bytes = 0u, helper_pkts_bytes = 0u;
        if (!checked_mul_sz(ex_cnt, sizeof(lynx_ro_t), &exact_ro_bytes) ||
            !checked_mul_sz(total_slots, sizeof(const uint8_t*), &helper_pkts_bytes)) {
            return record_repair_diag(exec, LYNX_OVERFLOW);
        }
        auto* exact_ro    = static_cast<lynx_ro_t*>(bump_alloc_zero(arena, exact_ro_bytes));
        auto* helper_pkts = static_cast<const uint8_t**>(bump_alloc_zero(arena, helper_pkts_bytes));
        if ((ex_cnt > 0u && exact_ro == nullptr) || helper_pkts == nullptr) {
            return record_repair_diag(exec, LYNX_WORKSPACE_TOO_SMALL);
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
                    return record_repair_diag(exec, LYNX_BAD_SLICE);
                }
                cursor += mp.len;
                ++cnt;
                ++mk;
            }
            if (cursor != ex.len || cnt == 0u) {
                return record_repair_diag(exec, LYNX_BAD_SLICE);
            }
            const lynx_piece_t& mp = co_view.map[first_idx];
            if (cnt == 1u && mp.buffer != LYNX_ZERO) {
                if (mp.buffer >= expected_in_slots ||
                    mp.buffer_off > static_cast<uint64_t>(in_ro[mp.buffer].bytes) ||
                    mp.len > static_cast<uint64_t>(in_ro[mp.buffer].bytes) - mp.buffer_off) {
                    return record_repair_diag(exec, LYNX_BAD_SLICE);
                }
                const uint8_t* base = static_cast<const uint8_t*>(in_ro[mp.buffer].data);
                exact_ro[e] = {base + static_cast<std::size_t>(mp.buffer_off),
                               static_cast<std::size_t>(ex.len)};
            } else {
                uint8_t* stitch = bump_alloc(arena, static_cast<std::size_t>(ex.len));
                if (stitch == nullptr) {
                    return record_repair_diag(exec, LYNX_WORKSPACE_TOO_SMALL);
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
                            return record_repair_diag(exec, LYNX_BAD_SLICE);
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
                return record_repair_diag(exec, LYNX_BAD_SLICE);
            }
            const uint32_t first_slot = static_cast<uint32_t>(ex.off / static_cast<uint64_t>(sub_bytes));
            const uint32_t slot_cnt   = static_cast<uint32_t>(ex.len / static_cast<uint64_t>(sub_bytes));
            const uint8_t* base       = static_cast<const uint8_t*>(exact_ro[e].data);
            for (uint32_t u = 0u; u < slot_cnt; ++u) {
                const std::size_t idx = static_cast<std::size_t>(ex.node) * plan->alpha +
                                        static_cast<std::size_t>(first_slot + u);
                if (idx >= total_slots) {
                    return record_repair_diag(exec, LYNX_BAD_SLICE);
                }
                helper_pkts[idx] = base + static_cast<std::size_t>(u) * sub_bytes;
            }
        }
        if (mk != co_view.map_count) {
            return record_repair_diag(exec, LYNX_BAD_SLICE);
        }

        void* sub_ws = nullptr;
        std::size_t sub_ws_bytes = 0u;
        bump_remaining(arena, &sub_ws, &sub_ws_bytes);
        if (sub_ws == nullptr) {
            return record_repair_diag(exec, LYNX_WORKSPACE_TOO_SMALL);
        }
        if (schedule->subset_coefficients) {
            run_rc = lynx_internal::lrc::repair_subset(
                *plan->kt, plan->symbol_bytes, schedule->subset_coefficients, want_cnt,
                helper_pkts, plan->n, decode_dst, shard_bytes, exec);
        } else {
            run_rc = lynx_internal::lrc::lrc_repair_subpackets_mt(
                lrc_plan, plan->kt, schedule->repair_erased, rep_cnt, helper_pkts,
                decode_dst, shard_bytes, exec, sub_ws, sub_ws_bytes);
        }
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
            plan->info.wire_hash, target_auth, target_ranges, staged_ro, want_cnt, plan->isa);
    }

    if (run_rc == LYNX_SUCCESS) {
        scatter_outputs(out, want_cnt, shard_bytes, want_ptrs, want_staged, nullptr);
    }

    return record_repair_diag(exec, run_rc);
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
    const lynx_plan_t*      plan,
    const lynx_ec_request_t*     ec,
    const lynx_in_t*     in_view,
    const lynx_out_t*    out_view,
    lynx_ec_result_t* out_report,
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
    if (!addr_range_valid(out_report, sizeof(lynx_ec_result_t))) {
        return LYNX_OVERFLOW;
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
    if (ec->mode == LYNX_EC_AUTH_PMDS && (plan->info.caps & LYNX_CAP_AUTH_PMDS) == 0u) {
        return LYNX_UNSUPPORTED;
    }
    if (mask_has_bits_ge(ec->erased, plan->n)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (plan->profile == LYNX_PROFILE_TRANSPOSE_FLAT_T16 && ec->error_budget > 0u &&
        mask_count_bits(ec->erased, plan->n) != 0u) {
        return LYNX_UNSUPPORTED;
    }

    rc = preflight_io_overlaps(
        plan, nullptr,
        apply_correction ? nullptr : in_view,
        apply_correction ? out_view : nullptr,
        exec,
        ec, sizeof(lynx_ec_request_t),
        out_report, sizeof(lynx_ec_result_t));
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

    const bool direct_rw = apply_correction && out_view->pieces == nullptr;
    if (apply_correction) {
        rc = prepare_outputs(out_view, n, shard_bytes, false, true, arena,
                             staged_ptrs, slot_staged, is_erased);
    } else {
        rc = stage_locate_inputs(in_view, n, shard_bytes, is_erased, arena,
                                 ec_ro_tmp, staged_ptrs, slot_staged);
    }
    if (rc != LYNX_SUCCESS) return rc;

    lynx_ec_result_t rep{};
    rep.mode          = ec->mode;
    rep.erasures      = erased_cnt;
    rep.rank          = erased_cnt;
    rep.authenticated = exec->auth ? 1u : 0u;
    rep.erased_nodes  = ec->erased;

    const bool wide = plan->family == LYNX_CODE_WIDE;
    const bool r6 = lynx_clay_r6::is_clay_r6_profile(static_cast<lynx_profile_t>(plan->profile));
    const lynx_internal::lrc::LrcPlan* lrc = nullptr;
    if (plan->family == LYNX_CODE_LRC) {
        lrc = &as_lrc_plan(plan)->engine;
        if (ec->mode == LYNX_EC_BOUNDED_DISTANCE) {
            if (!(lrc->caps & LYNX_CAP_BDD)) return LYNX_UNSUPPORTED;
            if (ec->error_budget && erased_cnt >= lrc->distance) return LYNX_UNCORRECTABLE;
        }
        if (erased_cnt > lrc->l + lrc->r) return LYNX_UNCORRECTABLE;
    } else if (erased_cnt > plan->r) {
        return LYNX_UNCORRECTABLE;
    }

    // Flat-T16 already stages and verifies its erased targets internally.
    // Its locate mode verifies the same private slots without committing.
    if (!wide) {
        for (uint32_t j = 0u; j < erased_cnt; ++j) {
            const uint32_t h = erased_nodes[j];
            if (!slot_staged[h]) {
                staged_ptrs[h] = bump_alloc(arena, shard_bytes);
                if (!staged_ptrs[h]) return LYNX_WORKSPACE_TOO_SMALL;
                slot_staged[h] = 1u;
            }
            ec_out_ptrs[j] = staged_ptrs[h];
        }
    }

    void* sub_ws = nullptr;
    std::size_t sub_ws_bytes = 0u;
    bump_remaining(arena, &sub_ws, &sub_ws_bytes);
    if (!sub_ws) return LYNX_WORKSPACE_TOO_SMALL;

    if (wide) {
        uint32_t node = 0, errors = 0;
        const bool search = ec->error_budget != 0u;
        rc = lynx::cyclic::cyclic_engine_decode_mt(
            as_cyclic_plan(plan)->engine, staged_ptrs, erased_cnt ? erased_nodes : nullptr,
            erased_cnt, shard_bytes, ec->mode, search, exec->auth, exec, sub_ws,
            sub_ws_bytes, search ? &node : nullptr, search ? &errors : nullptr, !apply_correction);
        if (!exec->auth && (rc == LYNX_INTEGRITY_FAILURE || rc == LYNX_DATA_CORRUPTED))
            return LYNX_UNCORRECTABLE;
        if (rc != LYNX_SUCCESS) return rc;
        if (errors) {
            rep.errors = rep.rank = errors;
            mask_set(&rep.error_nodes, node);
        }
        if (apply_correction && !direct_rw) {
            scatter_outputs(out_view, n, shard_bytes, staged_ptrs, slot_staged,
                            search ? &rep.error_nodes : &ec->erased);
        }
        *out_report = rep;
        return LYNX_SUCCESS;
    }

    // First try the stated erasures. All other pointers are borrowed for
    // reading only. No caller bytes are written until verification succeeds.
    if (erased_cnt) {
        for (uint32_t i = 0u; i < n; ++i) {
            ec_in_ptrs[i] = is_erased[i] ? nullptr : staged_ptrs[i];
        }
        if (lrc) {
            if (as_lrc_plan(plan)->ws_decode == 0u) return LYNX_OVERFLOW;
            rc = lynx_internal::lrc::lrc_decode_erased_mt(
                lrc, plan->kt, erased_nodes, erased_cnt, ec_in_ptrs, ec_out_ptrs,
                shard_bytes, exec, sub_ws, sub_ws_bytes);
        } else if (r6) {
            rc = lynx_clay_r6::clay_r6_engine_decode_mt(
                &as_clay_r6_plan(plan)->engine, erased_nodes, erased_cnt, ec_in_ptrs,
                ec_out_ptrs, exec, sub_ws, sub_ws_bytes);
        } else if (exec->workers == 1u && erased_cnt == 1u) {
            rc = lynx_clay::clay_engine_repair_single_shards(
                &as_clay_plan(plan)->engine, erased_nodes[0], ec_in_ptrs, ec_out_ptrs[0],
                sub_bytes, sub_ws, sub_ws_bytes);
        } else {
            rc = lynx_clay::clay_engine_decode_mt(
                &as_clay_plan(plan)->engine, erased_nodes, erased_cnt, ec_in_ptrs,
                ec_out_ptrs, sub_bytes, exec, sub_ws, sub_ws_bytes);
        }
        if (rc != LYNX_SUCCESS) return rc;
    }
    for (uint32_t i = 0u; i < n; ++i) ec_in_ptrs[i] = staged_ptrs[i];
    if (lrc) {
        if (as_lrc_plan(plan)->ws_verify == 0u) return LYNX_OVERFLOW;
        rc = lynx_internal::lrc::lrc_verify_mt(
            lrc, plan->kt, ec_in_ptrs, shard_bytes, exec, sub_ws, sub_ws_bytes);
    } else if (r6) {
        rc = lynx_clay_r6::clay_r6_engine_verify_stripe_mt(
            &as_clay_r6_plan(plan)->engine, ec_in_ptrs, nullptr, exec, sub_ws, sub_ws_bytes);
    } else {
        rc = lynx_clay::clay_engine_verify_stripe_mt(
            &as_clay_plan(plan)->engine, ec_in_ptrs, sub_bytes, nullptr, exec, sub_ws, sub_ws_bytes);
    }
    if (rc == LYNX_SUCCESS) {
        if (direct_rw && erased_cnt) {
            for (uint32_t i = 0u; i < n; ++i) ec_ro_tmp[i] = {staged_ptrs[i], shard_bytes};
            const ApiPreverifiedParityCtx pctx{plan->profile};
            rc = lynx_internal::integrity::verify_and_commit_stripe(
                ec->mode, plan->info.wire_hash, exec->auth, false, plan->k, n,
                shard_bytes, ec_ro_tmp, ec->erased, out_view->buffers,
                &api_preverified_parity_ok_cb, {&pctx, sizeof(pctx)}, exec, plan->isa);
        } else if (exec->auth) {
            for (uint32_t i = 0u; i < plan->k; ++i) ec_ro_tmp[i] = {staged_ptrs[i], shard_bytes};
            rc = lynx_internal::integrity::verify_stripe_digest(
                plan->info.wire_hash, exec->auth, ec_ro_tmp, plan->k, shard_bytes, exec, plan->isa);
        }
        if (rc == LYNX_SUCCESS) {
            if (apply_correction && !direct_rw && erased_cnt) {
                scatter_outputs(out_view, n, shard_bytes, staged_ptrs, slot_staged, &ec->erased);
            }
            *out_report = rep;
            return LYNX_SUCCESS;
        }
        // Only authenticated PMDS search can disambiguate additional
        // candidates beyond the bounded-distance radius.
        if (rc != LYNX_INTEGRITY_FAILURE || ec->mode != LYNX_EC_AUTH_PMDS ||
            !erased_cnt || !ec->error_budget) return rc;
    } else if (rc != LYNX_DATA_CORRUPTED && rc != LYNX_INTEGRITY_FAILURE) {
        return rc;
    }
    const uint32_t distance = lrc ? lrc->distance : plan->r + 1u;
    if (!ec->error_budget ||
        (ec->mode == LYNX_EC_BOUNDED_DISTANCE && erased_cnt + 2u >= distance)) {
        return LYNX_UNCORRECTABLE;
    }

    if (lrc) {
        // The LRC search owns its candidate storage. Its internal API
        // requires distinct shard buffers, whereas read-only views can
        // legitimately reuse one input for several slots.
        if (!apply_correction) {
            for (uint32_t i = 0u; i < n; ++i) {
                if (slot_staged[i]) continue;
                for (uint32_t j = 0u; j < i; ++j) {
                    if (!ranges_overlap(staged_ptrs[i], shard_bytes, staged_ptrs[j], shard_bytes)) continue;
                    uint8_t* copy = bump_alloc(arena, shard_bytes);
                    if (!copy) return LYNX_WORKSPACE_TOO_SMALL;
                    std::memcpy(copy, staged_ptrs[i], shard_bytes);
                    staged_ptrs[i] = copy;
                    break;
                }
            }
            bump_remaining(arena, &sub_ws, &sub_ws_bytes);
            if (!sub_ws) return LYNX_WORKSPACE_TOO_SMALL;
        }
        if (as_lrc_plan(plan)->ws_locate == 0u) return LYNX_OVERFLOW;
        for (uint32_t i = 0u; i < n; ++i) ec_rw_tmp[i] = {staged_ptrs[i], shard_bytes};
        rc = lynx_internal::lrc::lrc_locate_and_correct(
            lrc, plan->kt, ec, exec->auth, erased_cnt ? erased_nodes : nullptr, erased_cnt,
            ec_rw_tmp, shard_bytes, &rep, apply_correction, sub_ws, sub_ws_bytes, nullptr, exec, ec_ro_tmp);
        if (rc != LYNX_SUCCESS) return rc;
        if (apply_correction) {
            lynx_mask_t commit_mask = ec->erased;
            for (uint32_t w = 0u; w < 4u; ++w) commit_mask.words[w] |= rep.error_nodes.words[w];
            scatter_outputs(out_view, n, shard_bytes, staged_ptrs, slot_staged, &commit_mask);
        }
        *out_report = rep;
        return LYNX_SUCCESS;
    }

    // Clay BDD can mutate any shard. Privatize only the remaining borrowed
    // slots, reusing all erased and stitched storage from the first attempt.
    for (uint32_t i = 0u; i < n; ++i) {
        if (slot_staged[i]) continue;
        uint8_t* copy = bump_alloc(arena, shard_bytes);
        if (!copy) return LYNX_WORKSPACE_TOO_SMALL;
        std::memcpy(copy, staged_ptrs[i], shard_bytes);
        staged_ptrs[i] = copy;
        slot_staged[i] = 1u;
    }
    bump_remaining(arena, &sub_ws, &sub_ws_bytes);
    if (!sub_ws) return LYNX_WORKSPACE_TOO_SMALL;
    uint32_t err_nodes[lynx_clay_r6::kClayR6Parity];
    uint32_t err_cnt = 0u;
    if (r6) {
        rc = lynx_clay_r6::clay_r6_engine_locate_and_correct_bdd(
            &as_clay_r6_plan(plan)->engine, erased_cnt ? erased_nodes : nullptr,
            erased_cnt, staged_ptrs, err_nodes, &err_cnt, sub_ws, sub_ws_bytes);
    } else {
        rc = lynx_clay::clay_locate_and_correct_bdd(
            &as_clay_plan(plan)->engine.base, erased_cnt ? erased_nodes : nullptr,
            erased_cnt, staged_ptrs, sub_bytes, err_nodes, &err_cnt, sub_ws, sub_ws_bytes);
    }
    if (rc != LYNX_SUCCESS) return rc;
    if (err_cnt > ec->error_budget) return LYNX_UNCORRECTABLE;

    lynx_mask_t commit_mask = ec->erased;
    for (uint32_t i = 0u; i < err_cnt; ++i) {
        mask_set(&rep.error_nodes, err_nodes[i]);
        mask_set(&commit_mask, err_nodes[i]);
    }
    if (direct_rw) {
        for (uint32_t i = 0u; i < n; ++i) ec_ro_tmp[i] = {staged_ptrs[i], shard_bytes};
        const ClayR6ApiParityCtx ctx6{r6 ? &as_clay_r6_plan(plan)->engine : nullptr,
                                      exec, sub_ws, sub_ws_bytes};
        const ClayApiParityCtx ctx4{r6 ? nullptr : &as_clay_plan(plan)->engine,
                                    sub_bytes, exec, sub_ws, sub_ws_bytes};
        rc = lynx_internal::integrity::verify_and_commit_stripe(
            ec->mode, plan->info.wire_hash, exec->auth, !erased_cnt && !err_cnt,
            plan->k, n, shard_bytes, ec_ro_tmp, commit_mask, out_view->buffers,
            r6 ? &clay_r6_api_parity_verify_cb : &clay_api_parity_verify_cb,
            r6 ? lynx_ro_t{&ctx6, sizeof(ctx6)} : lynx_ro_t{&ctx4, sizeof(ctx4)}, exec, plan->isa);
    } else {
        for (uint32_t i = 0u; i < n; ++i) ec_in_ptrs[i] = staged_ptrs[i];
        rc = r6 ? lynx_clay_r6::clay_r6_engine_verify_stripe_mt(
                      &as_clay_r6_plan(plan)->engine, ec_in_ptrs, exec->auth,
                      exec, sub_ws, sub_ws_bytes)
                : lynx_clay::clay_engine_verify_stripe_mt(
                      &as_clay_plan(plan)->engine, ec_in_ptrs, sub_bytes, exec->auth,
                      exec, sub_ws, sub_ws_bytes);
        if (rc == LYNX_SUCCESS && apply_correction) {
            scatter_outputs(out_view, n, shard_bytes, staged_ptrs, slot_staged, &commit_mask);
        }
    }
    if (rc != LYNX_SUCCESS) return rc;
    rep.errors = err_cnt;
    rep.rank += err_cnt;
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
    const std::size_t first = *io_matched_total;
    const LynxResult rc = take_slot(in->pieces, in->piece_count, slot_idx, slot_len, false, *io_matched_total);
    if (rc != LYNX_SUCCESS) return rc;
    for (std::size_t i = first; i < *io_matched_total; ++i) {
        const auto& pc = in->pieces[i];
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
    }
    return LYNX_SUCCESS;
}

// Ordered pieces need no payload assembly. Each task starts at its
// first slot and writes only the corresponding leaf and result slots.
struct PieceDigestJob {
    const lynx_plan_t* plan;
    const lynx_in_t* in;
    uint64_t id, gen;
    uint32_t base;
    std::size_t starts[32];
    lynx_hash_t hashes[32];
    LynxResult results[32];
};

void LYNX_CALL hash_piece_slots(void* arg, uint32_t, std::size_t first, std::size_t end) noexcept {
    auto& job = *static_cast<PieceDigestJob*>(arg);
    for (std::size_t i = first; i < end; ++i) {
        const uint32_t slot = job.base + static_cast<uint32_t>(i);
        lynx_internal::integrity::Sha256Ctx leaf;
        lynx_internal::integrity::shard_digest_begin(
            &leaf, job.plan->info.wire_hash, job.id, job.gen, slot, job.plan->isa == LYNX_ISA_SCALAR);
        std::size_t cursor = job.starts[i];
        job.results[i] = sha_stream_slot_pieces(&leaf, job.in, slot, job.plan->shard_bytes, &cursor);
        if (job.results[i] == LYNX_SUCCESS &&
            !lynx_internal::integrity::sha256_final_checked(&leaf, job.hashes[i].bytes))
            job.results[i] = LYNX_OVERFLOW;
    }
}

LYNX_NOINLINE LynxResult digest_piece_slots(
    const lynx_plan_t* plan, const lynx_in_t* in, uint64_t id, uint64_t gen,
    const lynx_exec_t* exec, lynx_hash_t& hash) noexcept {
    lynx_internal::integrity::Sha256Ctx root;
    lynx_internal::integrity::stripe_digest_begin(
        &root, plan->info.wire_hash, id, gen, plan->isa == LYNX_ISA_SCALAR);
    PieceDigestJob job{};
    job.plan = plan;
    job.in = in;
    job.id = id;
    job.gen = gen;
    std::size_t cursor = 0;
    for (job.base = 0; job.base < plan->k; job.base += 32u) {
        const uint32_t left = plan->k - job.base;
        const uint32_t count = left < 32u ? left : 32u;
        for (uint32_t i = 0; i < count; ++i) {
            job.starts[i] = cursor;
            while (cursor < in->piece_count && in->pieces[cursor].slot == job.base + i) ++cursor;
        }
        const uint32_t eff_w = exec->workers > count ? count : exec->workers;
        if (eff_w > 1u && exec->parallel_for)
            exec->parallel_for(exec->ctx, eff_w, count, hash_piece_slots, &job);
        else
            hash_piece_slots(&job, 0u, 0u, count);
        for (uint32_t i = 0; i < count; ++i)
            if (job.results[i] != LYNX_SUCCESS) return job.results[i];
        lynx_internal::integrity::sha256_update(&root, job.hashes, count * sizeof(lynx_hash_t));
    }
    if (cursor != in->piece_count) return LYNX_BAD_SLICE;
    return lynx_internal::integrity::sha256_final_checked(&root, hash.bytes) ? LYNX_SUCCESS : LYNX_OVERFLOW;
}

// A T16 partial solve has no spare parity rows. To bypass a helper,
// solve for it as a virtual erasure and discard its private output. Keep
// this choice identical in the size query and schedule construction.
lynx_mask_t t16_repair_mask(const lynx_repair_request_t& request) noexcept {
    using namespace lynx::cyclic;
    lynx_mask_t missing = request.unavailable;
    uint32_t count = mask_count_bits(missing, kT16N);
    for (uint32_t h = 0; h < kT16N && count < kT16R; ++h) {
        if (!mask_test(missing, h) && mask_test(request.slow, h)) {
            mask_set(&missing, h);
            ++count;
        }
    }
    // Decoding extra targets trades CPU time for fewer reads. Only
    // impose the 64-helper limit when the caller requests this fanout.
    if (request.max_helpers == kT16K) {
        uint32_t groups = 0;
        for (uint32_t h = 0; h < kT16N; ++h)
            if (mask_test(missing, h)) groups |= 1u << t16_ext_group(h);
        // Fill existing groups before opening more recurrence rows.
        for (uint32_t pass = 0; pass < 2u; ++pass) {
            for (uint32_t g = 0; g < kT16Alpha && count < kT16R; ++g) {
                if (!pass && !(groups & (1u << g))) continue;
                for (uint32_t c = g; c < kT16N && count < kT16R; c += kT16Alpha) {
                    const uint32_t h = t16_alg_to_ext(c);
                    if (mask_test(missing, h)) continue;
                    mask_set(&missing, h);
                    ++count;
                }
            }
        }
    }
    return missing;
}

LYNX_NOINLINE LynxResult cyclic_plan_repair_ws_bound(
    const lynx_plan_t*    plan,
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
                             ? static_cast<LynxRepairMode>(LYNX_REPAIR_AUTO)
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
        case LYNX_AUTH_REQUIRED:             return "LYNX_AUTH_REQUIRED";
        case LYNX_STALE:                     return "LYNX_STALE";
        case LYNX_DUPLICATE:                 return "LYNX_DUPLICATE";
        case LYNX_BAD_STATE:                 return "LYNX_BAD_STATE";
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

LYNX_API void LYNX_CALL lynx_plan_destroy(lynx_plan_t* plan) {
    if (plan != nullptr && plan->magic == kLynxPlanMagic) {
        plan->magic = 0u;
        if (plan->owns_arena) lynx_free_aligned(plan);
    }
}

LYNX_API void LYNX_CALL lynx_schedule_destroy(lynx_schedule_t* schedule) {
    if (schedule != nullptr && schedule->magic == kLynxIoPlanMagic) {
        schedule->magic = 0u;
        if (schedule->owns_arena) lynx_free_aligned(schedule);
    }
}

static LynxResult init_plan(
    const lynx_config_t*          cfg,
    const lynx_wire_t* wire,
    lynx_isa_t                    isa,
    void*                         plan_storage,
    size_t                        plan_storage_bytes,
    lynx_plan_t**                    out_plan) {
    if (((cfg == nullptr) == (wire == nullptr)) || out_plan == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(out_plan, sizeof(lynx_plan_t*)) ||
        (cfg != nullptr && !addr_range_valid(cfg, sizeof(lynx_config_t))) ||
        (wire != nullptr && !addr_range_valid(wire, sizeof(lynx_wire_t)))) {
        return LYNX_OVERFLOW;
    }

    lynx_info_t info{};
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

    if (ranges_overlap(plan_storage, plan_storage_bytes, out_plan, sizeof(lynx_plan_t*)) ||
        (cfg != nullptr &&
         (ranges_overlap(plan_storage, plan_storage_bytes, cfg, sizeof(lynx_config_t)) ||
          ranges_overlap(out_plan, sizeof(lynx_plan_t*), cfg, sizeof(lynx_config_t)))) ||
        (wire != nullptr &&
         (ranges_overlap(plan_storage, plan_storage_bytes, wire, sizeof(lynx_wire_t)) ||
          ranges_overlap(out_plan, sizeof(lynx_plan_t*), wire, sizeof(lynx_wire_t))))) {
        return LYNX_OVERLAP;
    }

    const lynx_internal::KernelTable* kt = lynx_internal::kernel_table_for_isa(info.isa);
    if (kt == nullptr) {
        return LYNX_PLATFORM_UNSUPPORTED;
    }

    lynx_config_t resolved_cfg{};
    resolved_cfg.profile          = hdr.profile;
    resolved_cfg.layout           = hdr.layout;
    resolved_cfg.layout_parameter = hdr.layout_parameter;
    resolved_cfg.k                = hdr.k;
    resolved_cfg.r                = hdr.r;
    resolved_cfg.l                = hdr.l;
    resolved_cfg.shard_bytes      = hdr.shard_bytes;

    lynx_plan_t base{};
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
    base.kt               = kt;
    base.info             = info;

    if (lynx_clay_r6::is_clay_r6_profile(static_cast<lynx_profile_t>(hdr.profile))) {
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

LYNX_API LynxResult LYNX_CALL lynx_plan_init(
    const lynx_config_t* cfg, lynx_isa_t isa, void* arena, size_t bytes, lynx_plan_t** out) {
    return init_plan(cfg, nullptr, isa, arena, bytes, out);
}

LYNX_API LynxResult LYNX_CALL lynx_plan_init_from_wire(
    const lynx_wire_t* wire, lynx_isa_t isa, void* arena, size_t bytes, lynx_plan_t** out) {
    return init_plan(nullptr, wire, isa, arena, bytes, out);
}

static LynxResult create_plan(const lynx_config_t* cfg, const lynx_wire_t* wire,
                              lynx_isa_t isa, lynx_plan_t** out) {
    if (out == nullptr || (cfg == nullptr && wire == nullptr)) return LYNX_INVALID_ARGUMENT;
    void* arena = lynx_alloc_aligned(LYNX_MAX_PLAN_BYTES);
    if (arena == nullptr) return LYNX_OUT_OF_MEMORY;
    const auto rc = init_plan(cfg, wire, isa, arena, LYNX_MAX_PLAN_BYTES, out);
    if (rc == LYNX_SUCCESS) (*out)->owns_arena = true;
    else lynx_free_aligned(arena);
    return rc;
}

LYNX_API LynxResult LYNX_CALL lynx_plan_create(
    const lynx_config_t* cfg, lynx_isa_t isa, lynx_plan_t** out) {
    return create_plan(cfg, nullptr, isa, out);
}

LYNX_API LynxResult LYNX_CALL lynx_plan_from_wire(
    const lynx_wire_t* wire, lynx_isa_t isa, lynx_plan_t** out) {
    return create_plan(nullptr, wire, isa, out);
}

LYNX_API LynxResult LYNX_CALL lynx_plan_info(
    const lynx_plan_t* plan,
    lynx_info_t*    out_info) {
    if (plan == nullptr || out_info == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(out_info, sizeof(lynx_info_t))) {
        return LYNX_OVERFLOW;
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
    const lynx_plan_t*   plan,
    uint32_t          node_index,
    lynx_node_info_t* out_info) {
    if (plan == nullptr || out_info == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(out_info, sizeof(lynx_node_info_t))) {
        return LYNX_OVERFLOW;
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
    tmp.node = node_index;
    tmp.local_group  = UINT32_MAX;
    tmp.rack_group   = UINT32_MAX;
    tmp.repair_group = UINT32_MAX;
    tmp.position     = node_index;
    tmp.caps         = plan->info.caps;

    if (lynx_clay_r6::is_clay_r6_profile(static_cast<lynx_profile_t>(plan->profile))) {
        const lynx_clay_r6::ClayR6EnginePlan& reng = as_clay_r6_plan(plan)->engine;
        tmp.kind = (node_index < plan->k) ? LYNX_DATA : LYNX_GLOBAL;
        if (plan->profile == LYNX_PROFILE_SHARED16_R6) {
            const uint32_t m = lynx_clay_r6::clay_r6_external_to_mother(&reng, node_index);
            tmp.repair_group = m / 4u;
            tmp.position     = m % 4u;
        } else {
            tmp.repair_group = (node_index < plan->k) ? (node_index % 6u) : UINT32_MAX;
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
                const uint32_t start = lp->engine.group_starts[g];
                const uint32_t sz    = lp->engine.group_sizes[g];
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
            tmp.position     = lp->engine.group_sizes[g];
        } else {
            tmp.kind         = LYNX_GLOBAL;
            tmp.local_group  = UINT32_MAX;
            tmp.repair_group = UINT32_MAX;
            tmp.position     = node_index - (plan->k + plan->l);
        }
        if (plan->layout == LYNX_LAYOUT_CIRCULAR_INTERLEAVED) {
            tmp.rack_group = tmp.local_group;
            tmp.position   = lynx_lrc_logical_to_ring_slot(plan->k, plan->l, plan->r, node_index);
        }
    }

    *out_info = tmp;
    return LYNX_SUCCESS;
}

LYNX_API LynxResult LYNX_CALL lynx_plane_info(
    const lynx_plan_t* plan, uint32_t node, uint32_t plane, lynx_plane_extent_t* out) {
    if (out == nullptr) return LYNX_INVALID_ARGUMENT;
    if (!addr_range_valid(out, sizeof(*out))) return LYNX_OVERFLOW;
    lynx_node_info_t ni{};
    LynxResult rc = lynx_node_info(plan, node, &ni);
    if (rc != LYNX_SUCCESS) return rc;
    if (plane >= plan->alpha) return LYNX_INVALID_ARGUMENT;
    if (ranges_overlap(out, sizeof(*out), plan, plan_arena_bytes(plan))) return LYNX_OVERLAP;

    lynx_plane_extent_t extent{};
    extent.repair_group = ni.repair_group;
    uint32_t slot = plane;
    if (lynx_clay_r6::is_clay_r6_profile(plan->profile)) {
        const auto* engine = &as_clay_r6_plan(plan)->engine;
        rc = lynx_clay_r6::clay_r6_plane_slot(engine, node, plane, &slot);
        if (rc != LYNX_SUCCESS) return rc;
        lynx_clay_r6::slot_off_len(engine, slot, &extent.offset, &extent.length);
        if (plan->profile == LYNX_PROFILE_FLAT64_R6 && slot >= 6u) {
            extent.component = 1u;
            if (node < plan->k) extent.repair_group = node % 4u;
        }
    } else {
        if (plan->family == LYNX_CODE_CLAY) {
            rc = lynx_clay::clay_layout_plane_slot(as_clay_plan(plan)->engine.base.geom, node, plane, &slot);
            if (rc != LYNX_SUCCESS) return rc;
        } else if (plan->profile == LYNX_PROFILE_TRANSPOSE_FLAT_T16 &&
                   plan->layout == LYNX_LAYOUT_DIAGONAL_MDS) {
            slot = plane ^ lynx::cyclic::t16_ext_group(node);
        }
        extent.offset = slot * plan->subpacket_bytes;
        extent.length = plan->subpacket_bytes;
    }
    *out = extent;
    return LYNX_SUCCESS;
}

LYNX_API LynxResult LYNX_CALL lynx_schedule_info(
    const lynx_schedule_t* schedule,
    lynx_schedule_info_t*       out_info) {
    if (schedule == nullptr || out_info == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(out_info, sizeof(lynx_schedule_info_t))) {
        return LYNX_OVERFLOW;
    }
    if (!schedule_is_valid(schedule)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (ranges_overlap(out_info, sizeof(lynx_schedule_info_t), schedule, schedule->total_storage_bytes)) {
        return LYNX_OVERLAP;
    }
    *out_info = schedule->info;
    return LYNX_SUCCESS;
}

/* ========================================================================== */
/* Execution Workspace Sizing: lynx_requirements                              */
/* ========================================================================== */

LYNX_API LynxResult LYNX_CALL lynx_requirements(
    const lynx_plan_t*       plan,
    LynxOperation         op,
    const lynx_schedule_t* schedule,
    const lynx_ec_request_t*      ec,
    uint32_t              workers,
    size_t                descriptors,
    lynx_need_t*          out_need) {
    if (plan == nullptr || out_need == nullptr || workers == 0u ||
        op < LYNX_OP_ENCODE || op > LYNX_OP_DIGEST) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!addr_range_valid(out_need, sizeof(lynx_need_t))) {
        return LYNX_OVERFLOW;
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
        (ec != nullptr && ranges_overlap(out_need, sizeof(lynx_need_t), ec, sizeof(lynx_ec_request_t)))) {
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
            if (lynx_clay_r6::is_clay_r6_profile(static_cast<lynx_profile_t>(plan->profile))) {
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
                if (lrc_ws == 0u) return LYNX_OVERFLOW;
                eng_ws = lrc_ws;
            }
            // Either view can be segmented independently. Allow all inputs,
            // a shared LYNX_ZERO buffer and all parity outputs to be staged.
            if (descriptors != 0u &&
                !checked_mul_sz(static_cast<std::size_t>(plan->n) + 1u, shard_a64, &staging)) {
                return LYNX_OVERFLOW;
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
            if (lynx_clay_r6::is_clay_r6_profile(static_cast<lynx_profile_t>(plan->profile))) {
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
                if (lrc_ws == 0u) return LYNX_OVERFLOW;
                eng_ws = lrc_ws;
            }
            if (descriptors > static_cast<std::size_t>(plan->n)) {
                if (!checked_mul_sz(static_cast<std::size_t>(plan->n), shard_a64, &staging)) {
                    return LYNX_OVERFLOW;
                }
            } else if (descriptors != 0u) {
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

        case LYNX_OP_REPAIR: {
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

            const bool is_diag_burst_sched =
                (schedule != nullptr &&
                 schedule->reserved0 == lynx::cyclic::detail::kT16DiagBurstProvenance);

            /* Staging for targets + multi-piece/split input stitching + shared LYNX_ZERO + identity map. */
            std::size_t tgt_stage = 0u;
            std::size_t in_meta_b = 0u;
            std::size_t id_map_b  = 0u;
            std::size_t in_stitch = 0u;
            std::size_t slot_pad  = 0u;
            if (is_diag_burst_sched) {
                for (std::size_t o = 0u; o < schedule->info.output_count; ++o) {
                    const uint64_t olen = schedule->info.outputs[o].len;
                    if (olen > static_cast<uint64_t>(SIZE_MAX)) {
                        return LYNX_OVERFLOW;
                    }
                    std::size_t oa64 = 0u;
                    if (!checked_align64_sz(static_cast<std::size_t>(olen), &oa64) ||
                        !checked_add_sz(tgt_stage, oa64, &tgt_stage)) {
                        return LYNX_OVERFLOW;
                    }
                }
            } else {
                if (!checked_mul_sz(static_cast<std::size_t>(rep_cnt), shard_a64, &tgt_stage)) {
                    return LYNX_OVERFLOW;
                }
            }
            if (!checked_mul_sz(max_in, sizeof(std::size_t) + sizeof(lynx_ro_t), &in_meta_b) ||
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

            // Direct outputs need no pieces, even when every input is split.
            const std::size_t in_stage_need = descriptors == 0u ? 0u : in_stitch;

            if (!checked_add_sz(tgt_stage, in_stage_need, &staging)) {
                return LYNX_OVERFLOW;
            }
            const std::size_t meta_slots = is_diag_burst_sched
                ? schedule->info.output_count
                : static_cast<std::size_t>(rep_cnt);
            std::size_t rep_meta = 0u, rep_meta_raw = 0u;
            if (!checked_mul_sz(meta_slots, 64u, &rep_meta_raw) ||
                !checked_add_sz(rep_meta_raw, 512u, &rep_meta_raw) ||
                !checked_align64_sz(rep_meta_raw, &rep_meta) ||
                !checked_add_sz(in_meta_b, id_map_b, &extra) ||
                !checked_add_sz(extra, rep_meta, &extra) ||
                !checked_add_sz(extra, 1024u, &extra)) {
                return LYNX_OVERFLOW;
            }

            if (is_diag_burst_sched) {
                const LynxResult drc = lynx::cyclic::detail::t16_diag_burst_exec_workspace_bytes(
                    plan->shard_bytes,
                    schedule->engine_prepared,
                    schedule->engine_prepared_bytes,
                    ex_cnt,
                    workers,
                    &eng_ws);
                if (drc != LYNX_SUCCESS) {
                    return drc;
                }
                /* Only multi-piece or LYNX_ZERO exact ranges need assembly scratch; 1:1 slices are zero-copy! */
                std::size_t asm_need = 0u;
                std::size_t mi = 0u;
                const std::size_t map_cnt = schedule->info.map_count;
                for (std::size_t e = 0u; e < ex_cnt; ++e) {
                    std::size_t cnt = 0u;
                    bool has_zero = false;
                    while (mi < map_cnt && schedule->info.map[mi].slot == e) {
                        if (schedule->info.map[mi].buffer == LYNX_ZERO) {
                            has_zero = true;
                        }
                        ++cnt;
                        ++mi;
                    }
                    if (cnt != 1u || has_zero) {
                        std::size_t ea64 = 0u;
                        if (!checked_align64_sz(static_cast<std::size_t>(schedule->info.exact[e].len), &ea64) ||
                            !checked_add_sz(asm_need, ea64, &asm_need)) {
                            return LYNX_OVERFLOW;
                        }
                    }
                }
                if (mi != map_cnt) {
                    /* Unsorted map fallback: conservatively reserve logical_b + ex_cnt * 64. */
                    std::size_t ex_pad = 0u;
                    if (!checked_mul_sz(ex_cnt, 64u, &ex_pad) ||
                        !checked_add_sz(logical_b, ex_pad, &asm_need)) {
                        return LYNX_OVERFLOW;
                    }
                }
                if (!checked_add_sz(eng_ws, asm_need, &eng_ws)) {
                    return LYNX_OVERFLOW;
                }
            } else if (lynx_clay_r6::is_clay_r6_profile(static_cast<lynx_profile_t>(plan->profile))) {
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
                std::size_t ex_ro_b = 0u;
                std::size_t h_ptrs = 0u;
                std::size_t ex_pad = 0u;
                if (!checked_mul_sz(ex_cnt, sizeof(lynx_ro_t), &ex_ro_b) ||
                    !checked_align64_sz(ex_ro_b, &ex_ro_b) ||
                    !checked_mul_sz(static_cast<std::size_t>(plan->n) * plan->alpha,
                                    sizeof(const uint8_t*), &h_ptrs) ||
                    !checked_align64_sz(h_ptrs, &h_ptrs) ||
                    !checked_mul_sz(ex_cnt, 64u, &ex_pad)) {
                    return LYNX_OVERFLOW;
                }
                if (!checked_add_sz(ex_ro_b, h_ptrs, &eng_ws) ||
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
                if (ec->mode == LYNX_EC_AUTH_PMDS && (plan->info.caps & LYNX_CAP_AUTH_PMDS) == 0u) {
                    return LYNX_UNSUPPORTED;
                }
                if (plan->profile == LYNX_PROFILE_TRANSPOSE_FLAT_T16 && ec->error_budget > 0u &&
                    mask_count_bits(ec->erased, plan->n) != 0u) {
                    return LYNX_UNSUPPORTED;
                }
            }
            // Segmented views may need every slot stitched. Direct erasure
            // requests need only their targets. Flat-T16 stages those itself.
            const bool may_search = !ec || ec->error_budget != 0u;
            std::size_t stage_count = plan->n;
            if (!descriptors) {
                if (plan->family == LYNX_CODE_WIDE) stage_count = 0u;
                else if (!may_search) stage_count = mask_count_bits(ec->erased, plan->n);
            }
            if (!checked_mul_sz(stage_count, shard_a64, &staging)) return LYNX_OVERFLOW;
            if (lynx_clay_r6::is_clay_r6_profile(static_cast<lynx_profile_t>(plan->profile))) {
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
                const auto* engine = &as_clay_plan(plan)->engine;
                const std::size_t dec_ws = lynx_clay::clay_engine_workspace_bytes_mt(
                    engine, lynx_clay::CLAY_ENGINE_OP_DECODE, sub_bytes, plan->r, workers);
                const std::size_t single_ws = lynx_clay::clay_engine_workspace_bytes(
                    engine, lynx_clay::CLAY_ENGINE_OP_REPAIR_SINGLE, 0u);
                if (!dec_ws || !single_ws) return LYNX_OVERFLOW;
                if (dec_ws > eng_ws) eng_ws = dec_ws;
                if (single_ws > eng_ws) eng_ws = single_ws;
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
                const auto* lp = as_lrc_plan(plan);
                // View callers can reuse their allocation across error budgets.
                std::size_t sub_need = (descriptors || may_search) ? lp->ws_locate : lp->ws_verify;
                if (sub_need == 0u || lp->ws_decode == 0u) return LYNX_OVERFLOW;
                if (lp->ws_decode > sub_need) sub_need = lp->ws_decode;
                if (workers > 1u) {
                    const std::size_t dec_mt = query_lrc_mt_workspace(
                        as_lrc_plan(plan), lynx_internal::lrc::LRC_OP_DECODE, shard_bytes, workers);
                    const std::size_t ver_mt = query_lrc_mt_workspace(
                        as_lrc_plan(plan), lynx_internal::lrc::LRC_OP_VERIFY, shard_bytes, workers);
                    if (dec_mt == 0u || ver_mt == 0u) return LYNX_OVERFLOW;
                    if (dec_mt > sub_need) sub_need = dec_mt;
                    if (ver_mt > sub_need) sub_need = ver_mt;
                }
                eng_ws = sub_need;
            }
            {
                std::size_t ec_meta = 0u;
                // Node indices, two flags, three pointer tables, RO/RW
                // views and locate lengths, with alignment per allocation.
                if (!checked_align64_sz(static_cast<std::size_t>(plan->n) * 70u + 576u,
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

    // Direct shard entry points construct their views in caller workspace.
    if (op == LYNX_OP_ENCODE || op == LYNX_OP_VERIFY || op == LYNX_OP_CORRECT) {
        if (!checked_add_sz(ws_total, plan->n * sizeof(lynx_ro_t) + 128u, &ws_total) ||
            !checked_align64_sz(ws_total, &ws_total)) return LYNX_OVERFLOW;
    }
    lynx_need_t need{};
    need.alignment       = LYNX_ALIGNMENT;
    need.workspace_bytes = ws_total;
    need.staging_bytes   = staging;
    *out_need = need;
    return LYNX_SUCCESS;
}

/* ========================================================================== */
/* Core Layer 1: Encode, Plan Repair, Repair From Slices, Verify, Locate/Heal */
/* ========================================================================== */

LYNX_API LynxResult LYNX_CALL lynx_encode(
    const lynx_plan_t*    plan,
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
            plan->info.wire_hash, exec->auth, in_ro, k, shard_bytes, exec, plan->isa);
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
    }

    rc = prepare_outputs(out, par_cnt, shard_bytes, false, false, arena, par_ptrs, par_staged);
    if (rc != LYNX_SUCCESS) return rc;

    for (uint32_t i = 0u; i < k; ++i) {
        data_ptrs[i] = static_cast<const uint8_t*>(in_ro[i].data);
    }

    if (lynx_clay_r6::is_clay_r6_profile(static_cast<lynx_profile_t>(plan->profile))) {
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
        const auto* lrc_plan = &as_lrc_plan(plan)->engine;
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

static uint64_t recipe_score(const lynx_internal::io::CoalesceOutputs& co,
                             const lynx_io_limits_t& limits, uint32_t objective) {
    if (objective == LYNX_MIN_FANOUT) return co.stats.helper_count;
    if (objective == LYNX_MIN_BYTES || !limits.cost_count) return co.stats.physical_bytes;
    uint64_t score = 0;
    for (size_t i = 0; i < co.source_count; ++i) {
        const auto& src = co.sources[i];
        if (src.kind != LYNX_READ) continue;
        uint64_t term = src.len;
        if (src.node < limits.cost_count) {
            const auto& price = limits.costs[src.node];
            if (objective == LYNX_MIN_COST) {
                if (price.price && term > UINT64_MAX / price.price) return UINT64_MAX;
                term *= price.price;
            } else {
                if (price.bytes_per_sec) {
                    if (term > UINT64_MAX / 1000000000u) return UINT64_MAX;
                    term = term * 1000000000u / price.bytes_per_sec;
                }
                if (!checked_add_u64(term, price.request_ns, &term)) return UINT64_MAX;
                if ((!i || co.sources[i-1].node != src.node) &&
                    !checked_add_u64(term, price.setup_ns, &term)) return UINT64_MAX;
            }
        }
        if (!checked_add_u64(score, term, &score)) return UINT64_MAX;
    }
    return score;
}

static LynxResult prepare_schedule(
    const lynx_plan_t*              plan,
    const lynx_repair_request_t* request,
    const lynx_io_policy_t*      io,
    ScheduleBuild*                build) {
    if (plan == nullptr || request == nullptr) return LYNX_INVALID_ARGUMENT;
    if (!addr_range_valid(request, sizeof(lynx_repair_request_t))) return LYNX_OVERFLOW;

    const auto* input_request = request;
    lynx_repair_request_t normalized = *request;
    if (!normalized.objective) normalized.objective = LYNX_MIN_BYTES;
    if (!normalized.trust) normalized.trust = LYNX_TRUST_INPUTS;
    request = &normalized;
    switch (request->method) {
        case LYNX_REPAIR_AUTO: case LYNX_SINGLE: case LYNX_PAIR: case LYNX_FULL:
        case LYNX_LOCAL_GROUP: case LYNX_MULTI: break;
        default: return LYNX_INVALID_ARGUMENT;
    }
    if (request->objective > LYNX_MIN_BYTES ||
        request->trust > LYNX_REQUIRE_LEAVES) {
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

    if (!plan_is_valid(plan)) return LYNX_NOT_INITIALIZED;
    lynx_io_limits_t policy{};
    LynxResult rc = device_limits(plan, io, policy);
    if (rc != LYNX_SUCCESS) return rc;
    const auto* limits = &policy;

    if (mask_has_bits_ge(request->unavailable, plan->n) ||
        mask_has_bits_ge(request->wanted, plan->n) ||
        mask_has_bits_ge(request->slow, plan->n)) {
        return LYNX_INVALID_ARGUMENT;
    }
    const uint32_t unavail_cnt = mask_count_bits(request->unavailable, plan->n);
    const uint32_t wanted_cnt  = mask_count_bits(request->wanted, plan->n);

    if (request->method == LYNX_SINGLE && unavail_cnt != 1u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (request->method == LYNX_PAIR) {
        if (unavail_cnt != 2u) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (plan->profile != LYNX_PROFILE_TRANSPOSE_FLAT_T16 &&
            !lynx_clay_r6::is_clay_r6_profile(static_cast<lynx_profile_t>(plan->profile)) &&
            !plan_supports_clay_pair16(plan) &&
            plan->family != LYNX_CODE_LRC) {
            return LYNX_UNSUPPORTED;
        }
    }
    if (request->method == LYNX_LOCAL_GROUP && plan->family != LYNX_CODE_LRC) {
        return LYNX_UNSUPPORTED;
    }

    const bool is_diag_burst =
        (plan->profile == LYNX_PROFILE_TRANSPOSE_FLAT_T16 &&
         plan->layout == LYNX_LAYOUT_DIAGONAL_MDS &&
         lynx::cyclic::detail::t16_diag_has_unavailable_resident(
             request->unavailable, plan->n, limits));

    /* MDS / LRC hard erasure-count capacity checks (allow LRC local subsets when unavail_cnt > l + r). */
    if (!is_diag_burst &&
        (plan->family == LYNX_CODE_CLAY || plan->family == LYNX_CODE_WIDE) &&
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
    const std::size_t reg_cnt = limits->region_count;
    const std::size_t res_cnt = limits->resident_count;
    const std::size_t cst_cnt = limits->cost_count;
    const ByteSpan ro_spans[7] = {
        {plan, plan_arena_bytes(plan)},
        {plan->kt, sizeof(*plan->kt)},
        {input_request, sizeof(*input_request)},
        {io, io ? sizeof(*io) : 0u},
        {limits->regions, reg_cnt * sizeof(lynx_region_t)},
        {limits->resident, res_cnt * sizeof(lynx_range_t)},
        {limits->costs, cst_cnt * sizeof(lynx_cost_t)},
    };
    rc = validate_build(build, ro_spans, 7u);
    if (rc != LYNX_SUCCESS) return rc;

    const bool wide = plan->family == LYNX_CODE_WIDE;
    const lynx_mask_t decode_mask = wide ? t16_repair_mask(*request) : request->unavailable;
    const uint32_t decode_count = wide ? mask_count_bits(decode_mask, plan->n) : unavail_cnt;
    const LynxRepairMode wide_method = decode_count == unavail_cnt || request->method == LYNX_FULL
        ? request->method : static_cast<LynxRepairMode>(LYNX_REPAIR_AUTO);

    /* Compute worst-case bounds & required build scratch. */
    std::size_t diag_max_raw_ex  = 0u;
    std::size_t diag_max_outputs = 0u;
    std::size_t diag_prep_b      = 0u;
    std::size_t diag_plan_sc_b   = 0u;
    std::size_t max_raw_ranges   = 0u;
    if (is_diag_burst) {
        rc = lynx::cyclic::detail::t16_diag_burst_bounds(
            plan->shard_bytes, limits,
            &diag_max_raw_ex, &diag_max_outputs, &diag_prep_b, &diag_plan_sc_b);
        if (rc != LYNX_SUCCESS) return rc;
        max_raw_ranges = diag_max_raw_ex;
    } else if (lynx_clay_r6::is_clay_r6_profile(static_cast<lynx_profile_t>(plan->profile))) {
        max_raw_ranges = lynx_clay_r6::clay_r6_max_raw_ranges(&as_clay_r6_plan(plan)->engine);
    } else if (plan->family == LYNX_CODE_CLAY) {
        max_raw_ranges = clay_max_raw_ranges(as_clay_plan(plan)->engine.base.geom);
    } else if (plan->family == LYNX_CODE_WIDE) {
        std::size_t c_ex = 0u, c_src = 0u, c_map = 0u;
        rc = lynx::cyclic::cyclic_engine_plan_repair_bounds(
            as_cyclic_plan(plan)->engine, decode_count, &c_ex, &c_src, &c_map);
        if (rc != LYNX_SUCCESS) return rc;
        max_raw_ranges = c_ex;
    } else {
        max_raw_ranges = static_cast<std::size_t>(plan->n) * static_cast<std::size_t>(plan->alpha);
    }

    const bool is_r6 = lynx_clay_r6::is_clay_r6_profile(plan->profile);
    std::size_t max_exact = 0u, max_sources = 0u, max_map = 0u;
    rc = compute_coalesce_bounds(plan, max_raw_ranges, limits, &max_exact, &max_sources, &max_map);
    if (rc != LYNX_SUCCESS) return rc;

    std::size_t extra_eng_b = 0u;
    if (is_diag_burst) {
        extra_eng_b = diag_prep_b;
    } else if (is_r6) {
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

    const bool lrc_use_subset_solver =
        (plan->family == LYNX_CODE_LRC && plan->alpha == 1u && request->method != LYNX_FULL) &&
        (wanted_cnt < unavail_cnt ||
         limits->resident_count > 0u ||
         (limits->cost_count > 0u &&
          (request->objective == LYNX_MIN_COST || request->objective == LYNX_MIN_TIME)) ||
         mask_count_bits(request->slow, plan->n) > 0u);
    const size_t subset_bytes = lrc_use_subset_solver
        ? static_cast<size_t>(plan->symbol_bytes) * plan->n * wanted_cnt : 0u;
    extra_eng_b += subset_bytes;
    const std::size_t bound_out_cnt = is_diag_burst
        ? diag_max_outputs
        : static_cast<std::size_t>(wanted_cnt);
    std::size_t bound_storage = 0u;
    if (!calc_io_plan_storage_bytes(reg_cnt, max_exact, max_sources, max_map, bound_out_cnt, extra_eng_b, &bound_storage)) {
        return LYNX_OVERFLOW;
    }

    const std::size_t a2_ws = lynx_internal::io::coalesce_scratch_bytes(
        max_exact, res_cnt, reg_cnt, max_sources);
    if (a2_ws == SIZE_MAX) {
        return LYNX_OVERFLOW;
    }

    std::size_t eng_plan_ws = 0u;
    const uint32_t coal_flags = 0u;
    if (is_diag_burst) {
        std::size_t d_raw_b = 0u, d_out_b = 0u, d_fres_b = 0u, d_prep_a = 0u;
        const std::size_t work_ws = (diag_plan_sc_b > a2_ws) ? diag_plan_sc_b : a2_ws;
        if (!checked_mul_sz(diag_max_raw_ex, sizeof(lynx_range_t), &d_raw_b) ||
            !checked_align64_sz(d_raw_b, &d_raw_b) ||
            !checked_mul_sz(diag_max_outputs, sizeof(lynx_range_t), &d_out_b) ||
            !checked_align64_sz(d_out_b, &d_out_b) ||
            !checked_mul_sz(res_cnt, sizeof(lynx_range_t), &d_fres_b) ||
            !checked_align64_sz(d_fres_b, &d_fres_b) ||
            !checked_align64_sz(diag_prep_b, &d_prep_a) ||
            !checked_add_sz(d_raw_b, d_out_b, &eng_plan_ws) ||
            !checked_add_sz(eng_plan_ws, d_fres_b, &eng_plan_ws) ||
            !checked_add_sz(eng_plan_ws, d_prep_a, &eng_plan_ws) ||
            !checked_add_sz(eng_plan_ws, work_ws, &eng_plan_ws) ||
            !checked_add_sz(eng_plan_ws, 512u, &eng_plan_ws)) {
            return LYNX_OVERFLOW;
        }
    } else if (is_r6) {
        const std::size_t r6_ws = lynx_clay_r6::clay_r6_engine_plan_repair_workspace_bytes(
            &as_clay_r6_plan(plan)->engine, limits, max_sources);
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
            plan, decode_mask, wide_method, coal_flags, &cyc_nolim_ws);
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
        std::size_t raw_b = 0u;
        if (!checked_align64_sz(sizeof(lynx_internal::lrc::LrcRepairPlan), &eng_plan_ws) ||
            !checked_mul_sz(max_exact, sizeof(lynx_range_t), &raw_b) ||
            !checked_align64_sz(raw_b, &raw_b) ||
            !checked_add_sz(eng_plan_ws, subset_bytes ? subset_bytes + 256u +
                sizeof(uint16_t) * (plan->l + plan->r) * plan->n +
                sizeof(uint64_t) * plan->n : 0u, &eng_plan_ws) ||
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

    if (build->sizes) {
        *build->sizes = {bound_storage, bound_scratch};
        return LYNX_SUCCESS;
    }
    if (build->scratch.bytes < bound_scratch) return LYNX_WORKSPACE_TOO_SMALL;

    BumpArena sc_arena = make_bump_arena(build->scratch.data, build->scratch.bytes);
    // Each planner writes complete records and publishes only the initialized
    // prefixes. Clearing worst-case capacity here dominates small repairs.
    auto* tmp_exact = static_cast<lynx_range_t*>(
        bump_alloc_pod(sc_arena, max_exact * sizeof(lynx_range_t)));
    auto* tmp_sources = static_cast<lynx_source_t*>(
        bump_alloc_pod(sc_arena, max_sources * sizeof(lynx_source_t)));
    auto* tmp_map = static_cast<lynx_piece_t*>(
        bump_alloc_pod(sc_arena, max_map * sizeof(lynx_piece_t)));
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
    uint32_t repair_erased_cnt = mask_extract_sorted(decode_mask, plan->n, repair_erased);
    LynxRepairMode resolved_method = LYNX_FULL;
    uint32_t       provenance_tag  = 0u;
    void*          coefficients    = nullptr;
    const lynx_range_t* custom_outputs      = nullptr;
    std::size_t         custom_output_count = 0u;
    const void*         custom_eng_prep     = nullptr;
    std::size_t         custom_eng_prep_b   = 0u;

    if (is_diag_burst) {
        auto* diag_raw_ex = static_cast<lynx_range_t*>(
            bump_alloc_pod(sc_arena, diag_max_raw_ex * sizeof(lynx_range_t)));
        auto* diag_outputs = static_cast<lynx_range_t*>(
            bump_alloc_pod(sc_arena, diag_max_outputs * sizeof(lynx_range_t)));
        lynx_range_t* diag_filt_res = nullptr;
        if (res_cnt > 0u) {
            diag_filt_res = static_cast<lynx_range_t*>(
                bump_alloc_pod(sc_arena, res_cnt * sizeof(lynx_range_t)));
        }
        void* diag_prep_buf = bump_alloc_zero(sc_arena, diag_prep_b);
        if ((diag_max_raw_ex > 0u && diag_raw_ex == nullptr) ||
            (diag_max_outputs > 0u && diag_outputs == nullptr) ||
            (res_cnt > 0u && diag_filt_res == nullptr) ||
            diag_prep_buf == nullptr) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
        void* sub_sc = nullptr;
        std::size_t sub_sc_bytes = 0u;
        bump_remaining(sc_arena, &sub_sc, &sub_sc_bytes);
        std::size_t raw_ex_cnt = 0u;
        std::size_t out_cnt    = 0u;
        std::size_t filt_cnt   = 0u;
        lynx_io_limits_t coal_limits{};
        rc = lynx::cyclic::detail::t16_diag_plan_burst_repair(
            as_cyclic_plan(plan)->engine.impl.t16,
            plan->shard_bytes,
            request->unavailable,
            request->wanted,
            limits,
            sub_sc,
            sub_sc_bytes,
            diag_raw_ex,
            diag_max_raw_ex,
            &raw_ex_cnt,
            diag_outputs,
            diag_max_outputs,
            &out_cnt,
            &coal_limits,
            diag_filt_res,
            &filt_cnt,
            diag_prep_buf,
            diag_prep_b);
        if (rc == LYNX_SUCCESS) {
            lynx_internal::io::CoalesceRequest a2_req{};
            a2_req.ranges        = diag_raw_ex;
            a2_req.range_count   = raw_ex_cnt;
            a2_req.limits        = &coal_limits;
            a2_req.shard_bytes   = plan->shard_bytes;
            a2_req.request_flags = coal_flags;
            rc = lynx_internal::io::coalesce_io_ranges(&a2_req, sub_sc, sub_sc_bytes, &co);
        }
        if (rc == LYNX_SUCCESS) {
            repair_erased     = unavail_nodes;
            repair_erased_cnt = unavail_cnt;
            provenance_tag    = lynx::cyclic::detail::kT16DiagBurstProvenance;
            custom_outputs      = diag_outputs;
            custom_output_count = out_cnt;
            custom_eng_prep     = diag_prep_buf;
            custom_eng_prep_b   = diag_prep_b;
            if (request->method == LYNX_FULL) {
                resolved_method = LYNX_FULL;
            } else if (unavail_cnt == 1u) {
                resolved_method = LYNX_SINGLE;
            } else if (unavail_cnt == 2u && request->method == LYNX_PAIR) {
                resolved_method = LYNX_PAIR;
            } else {
                resolved_method = LYNX_MULTI;
            }
        }
    } else if (lynx_clay_r6::is_clay_r6_profile(static_cast<lynx_profile_t>(plan->profile))) {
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
        rreq.limits        = limits;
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
        const auto* engine = &as_clay_plan(plan)->engine;
        const bool compare = request->method == LYNX_REPAIR_AUTO &&
                             repair_erased_cnt == 2u && plan_supports_clay_pair16(plan);
        const bool explicit_pair = request->method == LYNX_PAIR;
        if (!explicit_pair) {
            rc = lynx_clay::clay_engine_plan_repair(engine, &creq, sub_sc, sub_sc_bytes, &co);
            resolved_method = repair_erased_cnt == 1u && request->method != LYNX_FULL
                ? LYNX_SINGLE : LYNX_FULL;
        }
        if (compare || explicit_pair) {
            // Reuse the same scratch for both candidates. Rebuild the first
            // only if it wins. Reject infeasible fanout before comparing cost.
            const bool full_ok = compare && rc == LYNX_SUCCESS &&
                (!request->max_helpers || co.stats.helper_count <= request->max_helpers);
            const auto slow_reads = [&]() noexcept {
                uint32_t touched = 0;
                if (request->slow.words[0]) {
                    for (std::size_t i = 0; i < co.source_count; ++i) {
                        const auto& source = co.sources[i];
                        if (source.kind == LYNX_READ && mask_test(request->slow, source.node))
                            touched |= 1u << source.node;
                    }
                }
                uint32_t count = 0;
                for (; touched; touched &= touched - 1u) ++count;
                return count;
            };
            const auto full_slow = full_ok ? slow_reads() : UINT32_MAX;
            const auto score = full_ok ? recipe_score(co, *limits, request->objective) : UINT64_MAX;
            const auto full_bytes = co.stats.physical_bytes;
            const auto prc = lynx_clay::clay_engine_plan_pair16_repair(
                engine, &creq, sub_sc, sub_sc_bytes, &co, request->slow.words[0]);
            const bool pair_ok = prc == LYNX_SUCCESS &&
                (!request->max_helpers || co.stats.helper_count <= request->max_helpers);
            const auto pair_score = pair_ok ? recipe_score(co, *limits, request->objective) : UINT64_MAX;
            const auto pair_slow = pair_ok ? slow_reads() : UINT32_MAX;
            const bool pair = pair_ok && (!full_ok || pair_slow < full_slow ||
                (pair_slow == full_slow && (pair_score < score ||
                 (pair_score == score && co.stats.physical_bytes <= full_bytes))));
            if (pair) {
                rc = LYNX_SUCCESS;
                resolved_method = LYNX_PAIR;
                provenance_tag = kClayPair16ProvenanceMagic;
            } else if (full_ok) {
                rc = lynx_clay::clay_engine_plan_repair(engine, &creq, sub_sc, sub_sc_bytes, &co);
            } else {
                return prc == LYNX_SUCCESS ? LYNX_IO_BUDGET_EXCEEDED : prc;
            }
        }
    } else if (plan->family == LYNX_CODE_WIDE) {
        lynx::cyclic::CyclicRepairPlanRequest creq{};
        creq.targets       = repair_erased;
        creq.target_count  = repair_erased_cnt;
        creq.method        = (wide_method == LYNX_MULTI)
                                 ? static_cast<LynxRepairMode>(LYNX_REPAIR_AUTO)
                                 : wide_method;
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
        } else if (repair_erased_cnt >= 3u && repair_erased_cnt <= lynx::cyclic::kT16MaxDistinctRepair &&
                   co.stats.logical_bytes / plan->shard_bytes < plan->n - repair_erased_cnt) {
            resolved_method = LYNX_MULTI;
        } else {
            resolved_method = LYNX_FULL;
        }
    } else {
        /* Active scalar LRC profiles. */
        const auto* lrc_plan = &as_lrc_plan(plan)->engine;

        auto* rp = static_cast<lynx_internal::lrc::LrcRepairPlan*>(
            bump_alloc_zero(sc_arena, sizeof(lynx_internal::lrc::LrcRepairPlan)));
        auto* raw_rng = static_cast<lynx_range_t*>(
            bump_alloc_zero(sc_arena, max_exact * sizeof(lynx_range_t)));
        if (rp == nullptr || raw_rng == nullptr) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }

        bool planned = false;
        if (lrc_use_subset_solver && subset_bytes != 0u) {
            coefficients = bump_alloc_zero(sc_arena, subset_bytes);
            auto* rows = static_cast<uint16_t*>(bump_alloc_pod(sc_arena,
                sizeof(uint16_t) * (plan->l + plan->r) * plan->n));
            auto* sc_costs = static_cast<uint64_t*>(bump_alloc_pod(sc_arena,
                sizeof(uint64_t) * plan->n));
            if (!coefficients || !rows || !sc_costs) return LYNX_WORKSPACE_TOO_SMALL;
            lynx_mask_t resident_mask{};
            for (std::size_t ri = 0u; ri < limits->resident_count; ++ri) {
                const lynx_range_t& rr = limits->resident[ri];
                if (rr.node < plan->n && rr.role == LYNX_STORED &&
                    rr.off == 0u && rr.len >= plan->shard_bytes &&
                    !mask_test(request->unavailable, rr.node)) {
                    resident_mask.words[rr.node >> 6u] |= (1ULL << (rr.node & 63u));
                }
            }
            rc = lynx_internal::lrc::plan_subset_cost_aware(
                lrc_plan, unavail_nodes, unavail_cnt, wanted_nodes, wanted_cnt,
                request->objective, request->max_helpers,
                request->method == LYNX_LOCAL_GROUP,
                request->slow, resident_mask,
                limits->costs, limits->cost_count, plan->shard_bytes,
                sc_costs, rows, coefficients, rp);
            if (rc != LYNX_SUCCESS) return rc;
            repair_erased_cnt = wanted_cnt;
            for (uint32_t i = 0u; i < wanted_cnt; ++i) {
                repair_erased[i] = wanted_nodes[i];
            }
            planned = true;
        }
        if (!planned) {
            rc = repair_erased_cnt > plan->l + plan->r ? LYNX_UNCORRECTABLE :
                lynx_internal::lrc::lrc_plan_repair(lrc_plan, repair_erased, repair_erased_cnt, rp);
            if (rc != LYNX_SUCCESS) return rc;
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
        } else if (unavail_cnt == 1u) {
            resolved_method = LYNX_SINGLE;
        } else if (unavail_cnt == 2u) {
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

    const std::size_t exact_out_cnt =
        (custom_outputs != nullptr) ? custom_output_count : static_cast<std::size_t>(wanted_cnt);
    std::size_t exact_storage = 0u;
    if (!calc_io_plan_storage_bytes(
            reg_cnt, co.exact_count, co.source_count, co.map_count, exact_out_cnt, extra_eng_b, &exact_storage)) {
        return LYNX_OVERFLOW;
    }

    if (build->storage.bytes < exact_storage) {
        return LYNX_STORAGE_TOO_SMALL;
    }

    return materialize_io_plan(
        plan, resolved_method, *request, coefficients,
        repair_erased, repair_erased_cnt, wanted_nodes, wanted_cnt,
        limits->regions, reg_cnt,
        co, nullptr, build, exact_storage, provenance_tag,
        custom_outputs, custom_output_count, custom_eng_prep, custom_eng_prep_b);
}

static LynxResult rebind_schedule(
    const lynx_plan_t*         plan,
    const lynx_schedule_t*   schedule,
    const lynx_io_policy_t* io,
    ScheduleBuild*           build) {
    if (plan == nullptr || schedule == nullptr) return LYNX_INVALID_ARGUMENT;
    lynx_io_limits_t policy{};
    LynxResult rc = check_plan_schedule_match(plan, schedule);
    if (rc != LYNX_SUCCESS) return rc;
    rc = device_limits(plan, io, policy);
    const auto* limits = &policy;
    if (rc != LYNX_SUCCESS) return rc;
    if (schedule->info.op != LYNX_OP_REPAIR) {
        return LYNX_UNSUPPORTED;
    }

    const std::size_t reg_cnt = limits->region_count;
    const std::size_t res_cnt = limits->resident_count;
    const std::size_t cst_cnt = limits->cost_count;
    const ByteSpan ro_spans[7] = {
        {plan, plan_arena_bytes(plan)},
        {plan->kt, sizeof(*plan->kt)},
        {schedule, schedule->total_storage_bytes},
        {io, io ? sizeof(*io) : 0u},
        {limits->regions, reg_cnt * sizeof(lynx_region_t)},
        {limits->resident, res_cnt * sizeof(lynx_range_t)},
        {limits->costs, cst_cnt * sizeof(lynx_cost_t)},
    };
    rc = validate_build(build, ro_spans, 7u);
    if (rc != LYNX_SUCCESS) return rc;

    const bool is_diag_burst_reb =
        (schedule->reserved0 == lynx::cyclic::detail::kT16DiagBurstProvenance);
    const bool is_r6 = lynx_clay_r6::is_clay_r6_profile(plan->profile);
    std::size_t max_exact = 0u, max_sources = 0u, max_map = 0u;
    rc = compute_coalesce_bounds(
        plan, schedule->info.exact_count, limits, &max_exact, &max_sources, &max_map);
    if (rc != LYNX_SUCCESS) return rc;

    std::size_t extra_eng_b = 0u;
    std::size_t r6_prep_ws  = 0u;
    if (is_diag_burst_reb) {
        extra_eng_b = schedule->engine_prepared_bytes;
        if (extra_eng_b == 0u || schedule->engine_prepared == nullptr) return LYNX_BAD_STATE;
    } else if (is_r6) {
        extra_eng_b = lynx_clay_r6::clay_r6_engine_prepared_io_plan_bytes(
            &as_clay_r6_plan(plan)->engine, schedule->repair_erased_count);
        r6_prep_ws  = lynx_clay_r6::clay_r6_engine_prepare_io_plan_scratch_bytes(
            &as_clay_r6_plan(plan)->engine, schedule->repair_erased_count);
        if (extra_eng_b == 0u || r6_prep_ws == 0u) return LYNX_OVERFLOW;
    } else if (plan->family == LYNX_CODE_CLAY) {
        extra_eng_b = lynx_clay::clay_engine_prepared_io_plan_bytes(
            &as_clay_plan(plan)->engine, schedule->repair_erased_count);
    } else if (plan->family == LYNX_CODE_LRC) {
        extra_eng_b = schedule->engine_prepared_bytes;
        if (extra_eng_b == 0u) return LYNX_OVERFLOW;
    }

    const std::size_t reb_out_cnt = is_diag_burst_reb
        ? schedule->info.output_count
        : static_cast<std::size_t>(schedule->wanted_count);
    std::size_t bound_storage = 0u;
    if (!calc_io_plan_storage_bytes(
            reg_cnt, max_exact, max_sources, max_map, reb_out_cnt, extra_eng_b, &bound_storage)) {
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

    if (build->sizes) {
        *build->sizes = {bound_storage, bound_scratch};
        return LYNX_SUCCESS;
    }
    if (build->scratch.bytes < bound_scratch) return LYNX_WORKSPACE_TOO_SMALL;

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

    uint32_t rebind_flags = 0u;
    if (plan->family == LYNX_CODE_CLAY &&
        !lynx_clay_r6::is_clay_r6_profile(static_cast<lynx_profile_t>(plan->profile)) &&
        schedule->info.method == LYNX_FULL &&
        schedule->repair_erased_count == 1u) {
        rebind_flags |= static_cast<uint32_t>(LYNX_WHOLE_HELPERS);
    }

    lynx_internal::io::CoalesceRequest creq{};
    creq.ranges        = schedule->info.exact;
    creq.range_count   = schedule->info.exact_count;
    creq.limits        = limits;
    creq.shard_bytes   = plan->shard_bytes;
    creq.request_flags = rebind_flags;

    rc = lynx_internal::io::coalesce_io_ranges(&creq, a2_ptr, a2_avail, &co);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }

    std::size_t exact_storage = 0u;
    if (!calc_io_plan_storage_bytes(
            reg_cnt, co.exact_count, co.source_count, co.map_count,
            reb_out_cnt, extra_eng_b, &exact_storage)) {
        return LYNX_OVERFLOW;
    }

    if (build->storage.bytes < exact_storage) {
        return LYNX_STORAGE_TOO_SMALL;
    }

    const uint32_t reb_provenance =
        is_diag_burst_reb
            ? lynx::cyclic::detail::kT16DiagBurstProvenance
            : ((schedule->reserved0 == kClayPair16ProvenanceMagic &&
                plan_supports_clay_pair16(plan) &&
                schedule->info.method == LYNX_PAIR &&
                schedule->repair_erased_count == 2u &&
                co.exact_count == 16u)
                   ? kClayPair16ProvenanceMagic
                   : 0u);
    return materialize_io_plan(
        plan, schedule->info.method, schedule->request, schedule->subset_coefficients,
        schedule->repair_erased, schedule->repair_erased_count,
        schedule->wanted_nodes, schedule->wanted_count,
        limits->regions, reg_cnt,
        co, &schedule->info.recipe_hash, build, exact_storage, reb_provenance,
        is_diag_burst_reb ? schedule->info.outputs : nullptr,
        is_diag_burst_reb ? schedule->info.output_count : 0u,
        is_diag_burst_reb ? schedule->engine_prepared : nullptr,
        is_diag_burst_reb ? schedule->engine_prepared_bytes : 0u);
}

LYNX_API LynxResult LYNX_CALL lynx_repair_sizes(
    const lynx_plan_t* plan, const lynx_repair_request_t* req, const lynx_io_policy_t* io,
    lynx_repair_sizes_t* out) {
    ScheduleBuild build{{}, {}, out, nullptr};
    return prepare_schedule(plan, req, io, &build);
}

LYNX_API LynxResult LYNX_CALL lynx_prepare_repair(
    const lynx_plan_t* plan, const lynx_repair_request_t* req, const lynx_io_policy_t* io,
    void* storage, size_t storage_bytes, void* scratch, size_t scratch_bytes, lynx_schedule_t** out) {
    ScheduleBuild build{{storage, storage_bytes}, {scratch, scratch_bytes}, nullptr, out};
    return prepare_schedule(plan, req, io, &build);
}

LYNX_API LynxResult LYNX_CALL lynx_schedule_create(
    const lynx_plan_t* plan, const lynx_repair_request_t* req, const lynx_io_policy_t* io,
    lynx_schedule_t** out) {
    if (!out) return LYNX_INVALID_ARGUMENT;
    lynx_repair_sizes_t sizes{};
    auto rc = lynx_repair_sizes(plan, req, io, &sizes);
    if (rc != LYNX_SUCCESS) return rc;
    void* storage = lynx_alloc_aligned(sizes.storage_bytes);
    if (!storage) return LYNX_OUT_OF_MEMORY;
    void* scratch = lynx_alloc_aligned(sizes.scratch_bytes);
    rc = scratch ? lynx_prepare_repair(plan, req, io, storage, sizes.storage_bytes,
                                       scratch, sizes.scratch_bytes, out) : LYNX_OUT_OF_MEMORY;
    lynx_free_aligned(scratch);
    if (rc == LYNX_SUCCESS) (*out)->owns_arena = true;
    else lynx_free_aligned(storage);
    return rc;
}

LYNX_API LynxResult LYNX_CALL lynx_rebind_sizes(
    const lynx_plan_t* plan, const lynx_schedule_t* schedule, const lynx_io_policy_t* io,
    lynx_repair_sizes_t* out) {
    ScheduleBuild build{{}, {}, out, nullptr};
    return rebind_schedule(plan, schedule, io, &build);
}

LYNX_API LynxResult LYNX_CALL lynx_rebind_io(
    const lynx_plan_t* plan, const lynx_schedule_t* schedule, const lynx_io_policy_t* io,
    void* storage, size_t storage_bytes, void* scratch, size_t scratch_bytes, lynx_schedule_t** out) {
    ScheduleBuild build{{storage, storage_bytes}, {scratch, scratch_bytes}, nullptr, out};
    return rebind_schedule(plan, schedule, io, &build);
}

LYNX_API LynxResult LYNX_CALL lynx_repair_from_slices(
    const lynx_plan_t*       plan,
    const lynx_schedule_t* schedule,
    const lynx_in_t*      in,
    const lynx_out_t*     out,
    const lynx_exec_t*    exec) {
    return execute_repair_core(plan, schedule, in, out, exec);
}

struct RepairBatchCtx {
    const lynx_plan_t*        plan;
    const lynx_schedule_t*    schedule;
    const lynx_job_t* const* jobs;
    LynxResult*               statuses;
};

static void LYNX_CALL repair_batch_task(
    void* arg, uint32_t, size_t begin, size_t end) noexcept {
    const auto& batch = *static_cast<const RepairBatchCtx*>(arg);
    for (size_t i = begin; i < end; ++i) {
        const auto& job = *batch.jobs[i];
        lynx_exec_t local = *job.exec;
        local.workers = 1u;
        local.parallel_for = nullptr;
        local.ctx = nullptr;
        batch.statuses[i] = execute_repair_core(batch.plan, batch.schedule, job.in, job.out, &local);
    }
}

LYNX_API LynxResult LYNX_CALL lynx_repair_batch(
    const lynx_plan_t*          plan,
    const lynx_schedule_t*    schedule,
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
        if (jobs[i]->reserved != 0u || jobs[i]->flags != 0u) {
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

    // The batch ABI supplies one executor per job. Preserve serial workspace
    // reuse and heterogeneous executors, including their per-job parallelism.
    const auto& pool = *jobs[0]->exec;
    bool independent = count > 1u && pool.workers > 1u && pool.parallel_for != nullptr;

    /* Cross-job & batch-metadata overlap preflight BEFORE mutating any output or status! */
    for (size_t i = 0u; i < count; ++i) {
        const lynx_job_t* jb = jobs[i];
        independent = independent && jb->exec->workers == pool.workers &&
                      jb->exec->parallel_for == pool.parallel_for && jb->exec->ctx == pool.ctx;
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
            if (independent && j > i && ranges_overlap(ws_p, ws_n, other->exec->workspace.data,
                                                        other->exec->workspace.bytes)) {
                independent = false;
            }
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

    if (independent) {
        RepairBatchCtx batch{plan, schedule, jobs, out_statuses};
        const uint32_t workers = count < pool.workers ? static_cast<uint32_t>(count) : pool.workers;
        pool.parallel_for(pool.ctx, workers, count, &repair_batch_task, &batch);
    } else {
        for (size_t i = 0u; i < count; ++i) {
            const auto& job = *jobs[i];
            out_statuses[i] = execute_repair_core(plan, schedule, job.in, job.out, job.exec);
        }
    }
    // The synchronous join makes the first failure deterministic in input order.
    for (size_t i = 0u; i < count; ++i) {
        if (out_statuses[i] != LYNX_SUCCESS) return out_statuses[i];
    }
    return LYNX_SUCCESS;
}

static LynxResult bind_exec(lynx_exec_t* bound, const lynx_exec_t* exec, void* workspace, size_t bytes) {
    if (exec != nullptr) {
        if (!addr_range_valid(exec, sizeof(*exec))) return LYNX_OVERFLOW;
        *bound = *exec;
    } else {
        bound->workers = 1u;
    }
    bound->workspace = {bytes == 0u ? nullptr : workspace, bytes};
    return validate_exec(bound);
}

LYNX_API LynxResult LYNX_CALL lynx_repair_flat(
    const lynx_plan_t* plan, const lynx_schedule_t* schedule, const lynx_flat_io_t* io,
    void* workspace, size_t bytes, const lynx_exec_t* exec) {
    if (io == nullptr) return LYNX_INVALID_ARGUMENT;
    if (!addr_range_valid(io, sizeof(*io))) return LYNX_OVERFLOW;
    lynx_exec_t x{};
    const auto rc = bind_exec(&x, exec, workspace, bytes);
    if (rc != LYNX_SUCCESS) return rc;
    if (io->reserved) return LYNX_INVALID_ARGUMENT;
    const lynx_ro_t src{io->src_bytes ? io->src_data : nullptr, io->src_bytes};
    const lynx_rw_t dst{io->dst_bytes ? io->dst_data : nullptr, io->dst_bytes};
    lynx_in_t in{};
    in.space = io->space;
    in.binding = io->binding;
    in.pieces = io->input_pieces;
    in.piece_count = io->input_piece_count;
    if (src.bytes != 0u) {
        in.buffers = &src;
        in.count = 1u;
    }
    lynx_out_t out{};
    out.pieces = io->output_pieces;
    out.piece_count = io->output_piece_count;
    if (dst.bytes != 0u) {
        out.buffers = &dst;
        out.count = 1u;
    }
    return execute_repair_core(plan, schedule, &in, &out, &x);
}

LYNX_API LynxResult LYNX_CALL lynx_verify(
    const lynx_plan_t*    plan,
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

    if (lynx_clay_r6::is_clay_r6_profile(static_cast<lynx_profile_t>(plan->profile))) {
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

    /* LRC: verify all parities and check the V2 stripe digest when auth != NULL. */
    const auto* lrc_plan = &as_lrc_plan(plan)->engine;
    void* sub_ws = nullptr;
    std::size_t sub_ws_bytes = 0u;
    bump_remaining(arena, &sub_ws, &sub_ws_bytes);
    if (sub_ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;

    if (as_lrc_plan(plan)->ws_verify == 0u) return LYNX_OVERFLOW;
    rc = lynx_internal::lrc::lrc_verify_mt(
        lrc_plan, plan->kt, ptrs, shard_bytes, exec, sub_ws, sub_ws_bytes);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    if (exec->auth != nullptr) {
        return lynx_internal::integrity::verify_stripe_digest(
            plan->info.wire_hash, exec->auth, all_ro, plan->k, shard_bytes, exec, plan->isa);
    }
    return LYNX_SUCCESS;
}

LYNX_API LynxResult LYNX_CALL lynx_locate(
    const lynx_plan_t*      plan,
    const lynx_ec_request_t*     ec,
    const lynx_in_t*     in,
    lynx_ec_result_t* out_report,
    const lynx_exec_t*   exec) {
    return execute_ec_core(plan, ec, in, nullptr, out_report, exec, false);
}

LYNX_API LynxResult LYNX_CALL lynx_correct_views(
    const lynx_plan_t*      plan,
    const lynx_ec_request_t*     ec,
    const lynx_out_t*    nodes,
    lynx_ec_result_t* out_report,
    const lynx_exec_t*   exec) {
    return execute_ec_core(plan, ec, nullptr, nodes, out_report, exec, true);
}

LYNX_API LynxResult LYNX_CALL lynx_digest(
    const lynx_plan_t*     plan,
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
    lynx_in_t ordered = *in;
    auto arena = make_bump_arena(exec->workspace.data, exec->workspace.bytes);
    rc = order_pieces(ordered.pieces, ordered.piece_count, arena);
    if (rc != LYNX_SUCCESS) return rc;
    in = &ordered;
    lynx_hash_t tmp_hash{};

    if (leaf == nullptr) {
        /* Full-stripe "LYNX-STRIPE-V2\0" digest over K data shards. */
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
                plan->info.wire_hash, stripe_id, generation, in->buffers, plan->k, shard_bytes, &tmp_hash, plan->isa, exec);
            if (rc != LYNX_SUCCESS) return rc;
        } else {
            rc = digest_piece_slots(plan, in, stripe_id, generation, exec, tmp_hash);
            if (rc != LYNX_SUCCESS) return rc;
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
            in->buffers[0].data, in->buffers[0].bytes, &tmp_hash,
            plan->isa == LYNX_ISA_SCALAR);
        if (rc != LYNX_SUCCESS) return rc;
    } else {
        for (std::size_t i = 0u; i < in->piece_count; ++i) {
            if (in->pieces[i].slot != 0u || in->pieces[i].len == 0u) {
                return LYNX_BAD_SLICE;
            }
        }
        lynx_internal::integrity::Sha256Ctx ctx;
        lynx_internal::integrity::leaf_digest_begin(
            &ctx, plan->info.wire_hash, stripe_id, generation, *leaf,
            plan->isa == LYNX_ISA_SCALAR);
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

// Reserve the view tables from workspace, never from a worker's stack.
// Check the entire span before writing any descriptors into it.
static LynxResult run_shards(const lynx_plan_t* plan, LynxOperation op,
    const void* const* inputs, void* const* outputs, const lynx_ec_request_t* req,
    lynx_ec_result_t* result, void* workspace, size_t bytes, const lynx_exec_t* exec) {
    lynx_exec_t x{};
    LynxResult rc = bind_exec(&x, exec, workspace, bytes);
    if (rc != LYNX_SUCCESS) return rc;
    if (op == LYNX_OP_CORRECT) {
        rc = check_ec_auth_preread(req, &x);
        if (rc != LYNX_SUCCESS) return rc;
        if (!result) return LYNX_INVALID_ARGUMENT;
    }
    if (!plan) return LYNX_INVALID_ARGUMENT;
    if (!plan_is_valid(plan)) return LYNX_NOT_INITIALIZED;
    const size_t nin = op == LYNX_OP_ENCODE ? plan->k : (op == LYNX_OP_VERIFY ? plan->n : 0u);
    const size_t nout = plan->n - nin;
    rc = check_elem_span(inputs, nin, sizeof(*inputs), false);
    if (rc != LYNX_SUCCESS) return rc;
    rc = check_elem_span(outputs, nout, sizeof(*outputs), false);
    if (rc != LYNX_SUCCESS) return rc;
    const ByteSpan meta[] = {
        {plan, plan_arena_bytes(plan)}, {inputs, nin * sizeof(*inputs)}, {outputs, nout * sizeof(*outputs)},
        {req, req ? sizeof(*req) : 0u}, {result, result ? sizeof(*result) : 0u}, {exec, exec ? sizeof(*exec) : 0u}
    };
    if (span_overlaps_list(workspace, bytes, meta, 6u) || exec_meta_overlaps_span(&x, workspace, bytes))
        return LYNX_OVERLAP;
    const size_t len = static_cast<size_t>(plan->shard_bytes);
    for (size_t i = 0; i < plan->n; ++i) {
        const void* ptr = i < nin ? inputs[i] : outputs[i - nin];
        rc = check_buf_span(ptr, len);
        if (rc != LYNX_SUCCESS) return rc;
        if (ranges_overlap(ptr, len, workspace, bytes) ||
            (i >= nin && span_overlaps_list(ptr, len, meta, 6u))) return LYNX_OVERLAP;
    }
    auto arena = make_bump_arena(workspace, bytes);
    auto* ro = static_cast<lynx_ro_t*>(bump_alloc_pod(arena, nin * sizeof(lynx_ro_t)));
    auto* rw = static_cast<lynx_rw_t*>(bump_alloc_pod(arena, nout * sizeof(lynx_rw_t)));
    if ((nin && !ro) || (nout && !rw)) return LYNX_WORKSPACE_TOO_SMALL;
    for (size_t i = 0; i < nin; ++i) ro[i] = {inputs[i], len};
    for (size_t i = 0; i < nout; ++i) rw[i] = {outputs[i], len};
    bump_remaining(arena, &x.workspace.data, &x.workspace.bytes);
    lynx_in_t in{};
    in.buffers = ro;
    in.count = nin;
    lynx_out_t out{};
    out.buffers = rw;
    out.count = nout;
    if (op == LYNX_OP_VERIFY) return lynx_verify(plan, &in, &x);
    if (op == LYNX_OP_ENCODE) return lynx_encode(plan, &in, &out, &x);
    return lynx_correct_views(plan, req, &out, result, &x);
}

LYNX_API LynxResult LYNX_CALL lynx_encode_shards(const lynx_plan_t* plan,
    const void* const* data, void* const* parity, void* ws, size_t bytes, const lynx_exec_t* exec) {
    return run_shards(plan, LYNX_OP_ENCODE, data, parity, nullptr, nullptr, ws, bytes, exec);
}

LYNX_API LynxResult LYNX_CALL lynx_verify_shards(const lynx_plan_t* plan,
    const void* const* shards, void* ws, size_t bytes, const lynx_exec_t* exec) {
    return run_shards(plan, LYNX_OP_VERIFY, shards, nullptr, nullptr, nullptr, ws, bytes, exec);
}

LYNX_API LynxResult LYNX_CALL lynx_correct_errors(const lynx_plan_t* plan, const lynx_ec_request_t* req,
    void* const* shards, void* ws, size_t bytes, lynx_ec_result_t* result, const lynx_exec_t* exec) {
    return run_shards(plan, LYNX_OP_CORRECT, nullptr, shards, req, result, ws, bytes, exec);
}

LYNX_API LynxResult LYNX_CALL lynx_recover_erasures(const lynx_plan_t* plan, lynx_mask_t erased,
    void* const* shards, void* ws, size_t bytes, const lynx_exec_t* exec) {
    lynx_ec_request_t req{};
    req.erased = erased;
    lynx_ec_result_t result{};
    return lynx_correct_errors(plan, &req, shards, ws, bytes, &result, exec);
}

} // extern "C"
