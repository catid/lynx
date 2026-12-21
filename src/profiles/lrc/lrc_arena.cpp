/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * lrc_arena.cpp — Top-level Track D Unified LRC Arena Dispatchers, Workspace
 * Sizing, Strict Overlap/Boundary Validation & Write-Histogram Measurement.
 *
 * Compiles strictly as ISA BASELINE (literal 0 SIMD instructions, 0 .init_array,
 * 0 .text COMDATs, 0 hot-path heap allocations).
 */

#define LYNX_ENFORCE_BASELINE_TU 1

#include "profiles/lrc/lrc_internal.hpp"

#include <cstring>

namespace lynx_internal {
namespace lrc {

namespace {

bool is_active_variant(LrcArenaVariant v) noexcept {
    return v == LRC_VAR_P300_SUMRANK ||
           v == LRC_VAR_P301_CAUCHY;
}

bool lrc_geom_valid(const LrcGeometry& geom) noexcept {
    if (!is_active_variant(geom.variant)) {
        return false;
    }
    if (geom.k == 0u || geom.l == 0u || geom.r == 0u ||
        geom.l > LrcPlan::kGroupCapacity || geom.r > kLrcMaxGlobalR ||
        geom.n != geom.k + geom.l + geom.r || geom.n > kLrcMaxNodes ||
        geom.alpha == 0u || geom.alpha > kLrcMaxAlpha ||
        geom.symbol_bytes == 0u ||
        (geom.base_field_bits != 8u && geom.base_field_bits != 16u)) {
        return false;
    }
    return true;
}

bool shard_bytes_valid_for_geom(const LrcGeometry& geom, std::size_t shard_bytes) noexcept {
    if (shard_bytes == 0u) {
        return false;
    }
    const std::size_t unit = static_cast<std::size_t>(geom.alpha) * static_cast<std::size_t>(geom.symbol_bytes);
    if (unit == 0u || (shard_bytes % unit) != 0u) {
        return false;
    }
    if (shard_bytes > (SIZE_MAX / 256u)) {
        return false;
    }
    return true;
}

bool shard_bytes_valid_for_plan(const LrcPlan* plan, std::size_t shard_bytes) noexcept {
    if (shard_bytes == 0u) {
        return false;
    }
    const std::size_t unit = static_cast<std::size_t>(plan->alpha) * static_cast<std::size_t>(plan->symbol_bytes);
    if (unit == 0u || (shard_bytes % unit) != 0u) {
        return false;
    }
    if (shard_bytes > (SIZE_MAX / 256u)) {
        return false;
    }
    return true;
}

LrcGeometry geom_from_plan(const LrcPlan* plan) noexcept {
    return LrcGeometry{
        plan->variant,
        plan->k,
        plan->l,
        plan->r,
        plan->n,
        plan->alpha,
        plan->symbol_bytes,
        plan->base_field_bits
    };
}

bool preflight_active_geometry(LrcArenaVariant variant, uint32_t k, uint32_t l, uint32_t r) noexcept {
    if (variant == LRC_VAR_P300_SUMRANK) {
        const uint64_t k64 = k, l64 = l, r64 = r;
        if (l == 0u || l > LrcPlan::kGroupCapacity || r == 0u || r > 4u || k < l ||
            (k64 + l64 + r64) > static_cast<uint64_t>(kLrcMaxNodes)) {
            return false;
        }
        const uint32_t max_kg = (k + l - 1u) / l;
        const bool fits_q16   = (max_kg <= 15u && l <= 14u);
        const bool fits_q256  = (r <= 2u && max_kg <= 255u && l <= 254u);
        return fits_q16 || fits_q256;
    }
    if (variant == LRC_VAR_P301_CAUCHY) {
        const uint64_t k64 = k, l64 = l, r64 = r;
        return !(l == 0u || l > LrcPlan::kGroupCapacity || r == 0u || r > 4u || k < l ||
                 (k64 + r64 + 1u) > static_cast<uint64_t>(kLrcMaxNodes) ||
                 (k64 + l64 + r64) > static_cast<uint64_t>(kLrcMaxNodes));
    }
    return false;
}

bool safe_mul_size(std::size_t a, std::size_t b, std::size_t* out) noexcept {
    if (a != 0u && b > (SIZE_MAX / a)) {
        return false;
    }
    *out = a * b;
    return true;
}

bool safe_add_size(std::size_t a, std::size_t b, std::size_t* out) noexcept {
    if (b > (SIZE_MAX - a)) {
        return false;
    }
    *out = a + b;
    return true;
}

} // namespace

LynxResult lrc_plan_init(
    LrcArenaVariant    variant,
    uint32_t           k,
    uint32_t           l,
    uint32_t           r,
    const lynx_hash_t* wire_hash,
    LrcPlan*           out_plan) noexcept {
    if (out_plan == nullptr || !span_valid(out_plan, sizeof(*out_plan))) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (wire_hash != nullptr) {
        if (!span_valid(wire_hash, sizeof(*wire_hash))) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(wire_hash, sizeof(*wire_hash), out_plan, sizeof(*out_plan))) {
            return LYNX_OVERLAP;
        }
    }

    if (!is_active_variant(variant)) {
        return LYNX_UNSUPPORTED;
    }
    if (!preflight_active_geometry(variant, k, l, r)) {
        return LYNX_INVALID_GEOMETRY;
    }

    lynx_hash_t wh_copy{};
    const bool has_wh = (wire_hash != nullptr);
    if (has_wh) {
        wh_copy = *wire_hash;
    }

    std::memset(out_plan, 0, sizeof(*out_plan));
    out_plan->variant = variant;
    const LynxResult rc = init_active_plan(variant, k, l, r, out_plan);
    if (rc != LYNX_SUCCESS) {
        std::memset(out_plan, 0, sizeof(*out_plan));
        return rc;
    }
    out_plan->magic = kLrcPlanMagic;
    if (has_wh) {
        out_plan->wire_hash     = wh_copy;
        out_plan->has_wire_hash = 1u;
    }
    return LYNX_SUCCESS;
}

std::size_t lrc_workspace_bytes_geom(
    const LrcGeometry& geom,
    LrcOp              op,
    std::size_t        shard_bytes) noexcept {
    if (!lrc_geom_valid(geom) || !shard_bytes_valid_for_geom(geom, shard_bytes)) {
        return 0u;
    }
    const std::size_t stride = round_up_64(shard_bytes);
    if (stride == SIZE_MAX) {
        return 0u;
    }

    std::size_t need = 0u;
    switch (op) {
        case LRC_OP_ENCODE: {
            // Small GF8 is register/stack only. Small GF16 may use the fused
            // kernel, and wide strips need 256 pointers plus four GF16 rows.
            // The common alignment allowance below also keeps zero-scratch
            // encode queries nonzero. MT allocates this amount per worker.
            need = geom.k > 64u ? 4096u : (geom.base_field_bits == 16u ? 18432u : 0u);
            break;
        }

        case LRC_OP_VERIFY: {
            const std::size_t enc_need = lrc_workspace_bytes_geom(geom, LRC_OP_ENCODE, shard_bytes);
            if (enc_need == 0u) {
                return 0u;
            }
            std::size_t par_bufs = 0u;
            if (!safe_mul_size(static_cast<std::size_t>(geom.l + geom.r + 2u), stride, &par_bufs) ||
                !safe_add_size(par_bufs, enc_need, &need)) {
                return 0u;
            }
            break;
        }

        case LRC_OP_REPAIR_SUBPKT:
        case LRC_OP_DECODE: {
            /* Multi-group strip staging ((l + r + 2) * stride); wide/multi-alpha geometries also
             * reserve 12,288 B 64B-aligned metadata scratch for ScalarDecodeScratch in workspace,
             * while compact alpha==1 (n<=64, l<=16, r<=4, field<=16b) uses ScalarDecodeScratch64. */
            const bool compact_n64 =
                (geom.alpha == 1u && geom.n <= 64u && geom.l <= 16u && geom.r <= 4u &&
                 geom.base_field_bits <= 16u);
            const std::size_t meta_bytes = compact_n64 ? 3072u : 12288u;
            std::size_t strip_need = 0u;
            if (!safe_mul_size(static_cast<std::size_t>(geom.l + geom.r + 2u), stride, &strip_need) ||
                !safe_add_size(strip_need, meta_bytes, &need)) {
                return 0u;
            }
            break;
        }

        case LRC_OP_LOCATE_EC: {
            /* Reserve 6,144 B 64B-aligned metadata (4,096 B staged_ro[256] + 2,048 B ptrs[256])
             * ahead of verify_ws so commit_located / lrc_vtc_parity_cb / verify_only_located
             * keep zero [kLrcMaxNodes] pointer arrays on caller/worker stacks. */
            constexpr std::size_t kEcVerifyMetaBytes = 6144u;
            constexpr std::size_t kEcSearchMinBytes  = 12288u;
            const std::size_t ver_need = lrc_workspace_bytes_geom(geom, LRC_OP_VERIFY, shard_bytes);
            const std::size_t dec_need = lrc_workspace_bytes_geom(geom, LRC_OP_DECODE, shard_bytes);
            if (ver_need == 0u || dec_need == 0u) {
                return 0u;
            }
            std::size_t ver_ec_need = 0u;
            if (!safe_add_size(ver_need, kEcVerifyMetaBytes, &ver_ec_need)) {
                return 0u;
            }
            std::size_t sub_need = (ver_ec_need > dec_need) ? ver_ec_need : dec_need;
            if (sub_need < kEcSearchMinBytes) {
                sub_need = kEcSearchMinBytes;
            }
            std::size_t stage_and_syn = 0u;
            if (!safe_mul_size(static_cast<std::size_t>(geom.n + geom.l + geom.r + 2u), stride, &stage_and_syn) ||
                !safe_add_size(stage_and_syn, sub_need, &need)) {
                return 0u;
            }
            break;
        }

        default:
            return 0u;
    }

    std::size_t total = 0u;
    if (!safe_add_size(need, 64u, &total)) {
        return 0u;
    }
    return total;
}

std::size_t lrc_workspace_bytes(
    const LrcPlan* plan,
    LrcOp          op,
    std::size_t    shard_bytes) noexcept {
    if (!lrc_plan_valid(plan)) {
        return 0u;
    }
    return lrc_workspace_bytes_geom(geom_from_plan(plan), op, shard_bytes);
}

namespace {

struct alignas(64) LrcMtStatusSlot {
    std::size_t fail_tile;
    LynxResult  fail_rc;
    uint32_t    pad_u32;
    uint8_t     pad_bytes[64u - sizeof(std::size_t) - sizeof(LynxResult) - sizeof(uint32_t)];
};
static_assert(sizeof(LrcMtStatusSlot) == 64u, "LrcMtStatusSlot must occupy one 64B cache line");

struct LrcMtGeometry {
    bool        use_mt;
    uint32_t    eff_workers;
    std::size_t pkt_bytes;
    std::size_t tile_pkt_bytes;
    std::size_t tile_shard_bytes;
    std::size_t tile_count;
    std::size_t ptr_block_bytes;
    std::size_t stage_shards_per_worker;
    std::size_t tile_engine_ws_bytes;
    std::size_t worker_stride_bytes;
    std::size_t status_array_bytes;
    std::size_t mt_total_bytes;
};

LynxResult lrc_mt_validate_exec(const lynx_exec_t* exec, uint32_t* out_workers) noexcept {
    if (exec == nullptr) {
        *out_workers = 1u;
        return LYNX_SUCCESS;
    }
    if (!span_valid(exec, sizeof(*exec))) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (exec->workers == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (exec->parallel_for == nullptr && exec->workers != 1u) {
        return LYNX_INVALID_ARGUMENT;
    }
    *out_workers = exec->workers;
    return LYNX_SUCCESS;
}

bool lrc_mt_compute_geometry_geom(
    const LrcGeometry& geom,
    LrcOp              op,
    std::size_t        shard_bytes,
    uint32_t           workers,
    LrcMtGeometry*     out) noexcept {
    LrcMtGeometry g{};
    if (!lrc_geom_valid(geom) || !shard_bytes_valid_for_geom(geom, shard_bytes) || workers == 0u) {
        return false;
    }
    const std::size_t ws_1t = lrc_workspace_bytes_geom(geom, op, shard_bytes);
    if (ws_1t == 0u) {
        return false;
    }
    g.pkt_bytes = shard_bytes / geom.alpha;
    if (workers <= 1u || op == LRC_OP_LOCATE_EC) {
        g.use_mt         = false;
        g.eff_workers    = 1u;
        g.mt_total_bytes = ws_1t;
        *out             = g;
        return true;
    }

    const bool is_transpose_4k = false;
    const bool is_sector_4k = false;
    const std::size_t pkt_unit = is_sector_4k
                                     ? 4096u
                                     : round_up_64(static_cast<std::size_t>(geom.symbol_bytes));
    if (pkt_unit == 0u || pkt_unit == SIZE_MAX || g.pkt_bytes < 2u * pkt_unit) {
        g.use_mt         = false;
        g.eff_workers    = 1u;
        g.mt_total_bytes = ws_1t;
        *out             = g;
        return true;
    }

    std::size_t min_tile_pkt = pkt_unit;
    if (shard_bytes >= 65536u) {
        const std::size_t min_target_shard =
            (!is_sector_4k && workers > 16u && shard_bytes <= 131072u) ? 1024u : 4096u;
        const std::size_t min_from_shard = (min_target_shard + geom.alpha - 1u) / geom.alpha;
        const std::size_t min_aligned    = ((min_from_shard + pkt_unit - 1u) / pkt_unit) * pkt_unit;
        if (min_aligned > min_tile_pkt) {
            min_tile_pkt = min_aligned;
        }
    }

    std::size_t max_tile_shard = 65536u;
    if (geom.alpha > 1u && !is_transpose_4k) {
        max_tile_shard = (op == LRC_OP_REPAIR_SUBPKT || op == LRC_OP_DECODE) ? 32768u : 16384u;
    }
    std::size_t max_tile_pkt = (max_tile_shard / geom.alpha / pkt_unit) * pkt_unit;
    if (max_tile_pkt < min_tile_pkt) {
        max_tile_pkt = min_tile_pkt;
    }

    std::size_t target_tiles = static_cast<std::size_t>(workers);
    if (target_tiles <= (SIZE_MAX / 2u)) {
        target_tiles *= 2u;
    }
    std::size_t tile_pkt = (g.pkt_bytes / target_tiles / pkt_unit) * pkt_unit;
    if (tile_pkt < min_tile_pkt) {
        tile_pkt = min_tile_pkt;
    }
    if (tile_pkt > max_tile_pkt) {
        tile_pkt = max_tile_pkt;
    }

    if (tile_pkt >= g.pkt_bytes) {
        g.use_mt         = false;
        g.eff_workers    = 1u;
        g.mt_total_bytes = ws_1t;
        *out             = g;
        return true;
    }

    const std::size_t tile_count = (g.pkt_bytes + tile_pkt - 1u) / tile_pkt;
    const uint32_t eff_w = (static_cast<std::size_t>(workers) < tile_count)
                               ? workers
                               : static_cast<uint32_t>(tile_count);
    if (eff_w <= 1u) {
        g.use_mt         = false;
        g.eff_workers    = 1u;
        g.mt_total_bytes = ws_1t;
        *out             = g;
        return true;
    }

    std::size_t tile_shard = 0u;
    if (!safe_mul_size(static_cast<std::size_t>(geom.alpha), tile_pkt, &tile_shard)) {
        return false;
    }
    const LrcOp sub_op = (op == LRC_OP_DECODE) ? LRC_OP_REPAIR_SUBPKT : op;
    const std::size_t sub_ws_raw = lrc_workspace_bytes_geom(geom, sub_op, tile_shard);
    if (sub_ws_raw == 0u) {
        return false;
    }
    const std::size_t tile_eng_ws = round_up_64(sub_ws_raw);
    if (tile_eng_ws == SIZE_MAX) {
        return false;
    }

    std::size_t ptr_cnt = 0u;
    std::size_t stage_shards = 0u;
    if (op == LRC_OP_ENCODE) {
        ptr_cnt = is_transpose_4k
                      ? (static_cast<std::size_t>(geom.k) * static_cast<std::size_t>(geom.alpha) +
                         static_cast<std::size_t>(geom.l + geom.r))
                      : static_cast<std::size_t>(geom.k + geom.l + geom.r);
        stage_shards = (geom.alpha == 1u || is_transpose_4k)
                           ? 0u
                           : static_cast<std::size_t>(geom.k + geom.l + geom.r);
    } else if (op == LRC_OP_VERIFY) {
        ptr_cnt      = static_cast<std::size_t>(geom.n);
        stage_shards = (geom.alpha == 1u || is_transpose_4k) ? 0u : static_cast<std::size_t>(geom.n);
    } else {
        ptr_cnt      = static_cast<std::size_t>(geom.n) * static_cast<std::size_t>(geom.alpha) +
                       static_cast<std::size_t>(geom.l + geom.r);
        stage_shards = (geom.alpha == 1u) ? 0u : static_cast<std::size_t>(geom.l + geom.r);
    }

    std::size_t ptr_raw = 0u;
    if (!safe_mul_size(ptr_cnt, sizeof(void*), &ptr_raw)) {
        return false;
    }
    const std::size_t ptr_block = round_up_64(ptr_raw);
    if (ptr_block == SIZE_MAX) {
        return false;
    }

    std::size_t stage_bytes = 0u;
    std::size_t worker_stride = 0u;
    std::size_t all_workers_ws = 0u;
    std::size_t status_bytes = 0u;
    std::size_t mt_need = 0u;
    std::size_t mt_total = 0u;
    if (!safe_mul_size(stage_shards, tile_shard, &stage_bytes) ||
        !safe_add_size(ptr_block, stage_bytes, &worker_stride) ||
        !safe_add_size(worker_stride, tile_eng_ws, &worker_stride) ||
        !safe_mul_size(static_cast<std::size_t>(eff_w), worker_stride, &all_workers_ws) ||
        !safe_mul_size(static_cast<std::size_t>(eff_w), sizeof(LrcMtStatusSlot), &status_bytes) ||
        !safe_add_size(status_bytes, all_workers_ws, &mt_need) ||
        !safe_add_size(mt_need, 64u, &mt_total)) {
        return false;
    }

    g.use_mt                  = true;
    g.eff_workers             = eff_w;
    g.tile_pkt_bytes          = tile_pkt;
    g.tile_shard_bytes        = tile_shard;
    g.tile_count              = tile_count;
    g.ptr_block_bytes         = ptr_block;
    g.stage_shards_per_worker = stage_shards;
    g.tile_engine_ws_bytes    = tile_eng_ws;
    g.worker_stride_bytes     = worker_stride;
    g.status_array_bytes      = status_bytes;
    g.mt_total_bytes          = (mt_total > ws_1t) ? mt_total : ws_1t;
    *out                      = g;
    return true;
}

bool lrc_mt_compute_geometry(
    const LrcPlan* plan,
    LrcOp          op,
    std::size_t    shard_bytes,
    uint32_t       workers,
    LrcMtGeometry* out) noexcept {
    if (!lrc_plan_valid(plan)) {
        return false;
    }
    return lrc_mt_compute_geometry_geom(geom_from_plan(plan), op, shard_bytes, workers, out);
}

LrcMtStatusSlot* lrc_mt_init_status_slots(uint8_t* base, uint32_t eff_workers) noexcept {
    const std::size_t bytes = static_cast<std::size_t>(eff_workers) * sizeof(LrcMtStatusSlot);
    auto* slots = static_cast<LrcMtStatusSlot*>(std::memmove(base, base, bytes));
    for (uint32_t w = 0u; w < eff_workers; ++w) {
        slots[w].fail_tile = SIZE_MAX;
        slots[w].fail_rc   = LYNX_SUCCESS;
        slots[w].pad_u32   = 0u;
    }
    return slots;
}

LynxResult lrc_mt_reduce_status(const LrcMtStatusSlot* slots, uint32_t eff_workers) noexcept {
    std::size_t best_tile = SIZE_MAX;
    LynxResult  best_rc   = LYNX_SUCCESS;
    for (uint32_t w = 0u; w < eff_workers; ++w) {
        if (slots[w].fail_rc != LYNX_SUCCESS && slots[w].fail_tile < best_tile) {
            best_tile = slots[w].fail_tile;
            best_rc   = slots[w].fail_rc;
        }
    }
    return best_rc;
}

void lrc_mt_pack_shard_tile(
    const uint8_t* src_shard,
    uint8_t*       dst_tile,
    uint32_t       alpha,
    std::size_t    full_pkt_bytes,
    std::size_t    pkt_off,
    std::size_t    cur_pkt_len) noexcept {
    for (uint32_t ps = 0u; ps < alpha; ++ps) {
        std::memcpy(
            dst_tile + static_cast<std::size_t>(ps) * cur_pkt_len,
            src_shard + static_cast<std::size_t>(ps) * full_pkt_bytes + pkt_off,
            cur_pkt_len);
    }
}

void lrc_mt_unpack_shard_tile(
    const uint8_t* src_tile,
    uint8_t*       dst_shard,
    uint32_t       alpha,
    std::size_t    full_pkt_bytes,
    std::size_t    pkt_off,
    std::size_t    cur_pkt_len) noexcept {
    for (uint32_t ps = 0u; ps < alpha; ++ps) {
        std::memcpy(
            dst_shard + static_cast<std::size_t>(ps) * full_pkt_bytes + pkt_off,
            src_tile + static_cast<std::size_t>(ps) * cur_pkt_len,
            cur_pkt_len);
    }
}

struct LrcMtEncodeCtx {
    const LrcPlan*        plan;
    const KernelTable*    kt;
    const uint8_t* const* data_shards;
    uint8_t* const*       local_parities;
    uint8_t* const*       global_parities;
    LrcMtGeometry         geom;
    LrcMtStatusSlot*      status;
    uint8_t*              workers_base;
    uint32_t              bad_worker;
};

void LYNX_CALL lrc_mt_encode_task(
    void*       arg,
    uint32_t    worker,
    std::size_t begin,
    std::size_t end) noexcept {
    auto* ctx = static_cast<LrcMtEncodeCtx*>(arg);
    if (worker >= ctx->geom.eff_workers) {
        LYNX_ATOMIC_STORE_U32_RELAXED(&ctx->bad_worker, 1u);
        return;
    }
    const LrcPlan*     plan   = ctx->plan;
    const KernelTable& kref   = *ctx->kt;
    const bool         active = is_active_variant(plan->variant);
    uint8_t* const     wbase  = ctx->workers_base + static_cast<std::size_t>(worker) * ctx->geom.worker_stride_bytes;

    const bool is_tr4k = false;
    const std::size_t k_slots = is_tr4k
                                    ? (static_cast<std::size_t>(plan->k) * static_cast<std::size_t>(plan->alpha))
                                    : static_cast<std::size_t>(plan->k);
    const std::size_t k_b = k_slots * sizeof(const uint8_t*);
    const std::size_t p_b = static_cast<std::size_t>(plan->l + plan->r) * sizeof(uint8_t*);
    auto** d_ptrs = static_cast<const uint8_t**>(std::memmove(wbase, wbase, k_b));
    auto** l_ptrs = static_cast<uint8_t**>(std::memmove(wbase + k_b, wbase + k_b, p_b));
    uint8_t** g_ptrs = l_ptrs + plan->l;

    uint8_t* const stage_base = wbase + ctx->geom.ptr_block_bytes;
    uint8_t* const sub_ws     = stage_base + ctx->geom.stage_shards_per_worker * ctx->geom.tile_shard_bytes;
    const std::size_t sub_ws_avail = ctx->geom.tile_engine_ws_bytes;

    if (begin < end && plan->alpha == 1u && active &&
        kref.isa == LYNX_ISA_AVX512_GFNI &&
        plan->r >= 1u && plan->r <= 4u && plan->k <= 64u) {
        const std::size_t off_beg = begin * ctx->geom.tile_pkt_bytes;
        if (off_beg < ctx->geom.pkt_bytes) {
            std::size_t off_end = end * ctx->geom.tile_pkt_bytes;
            if (off_end > ctx->geom.pkt_bytes) {
                off_end = ctx->geom.pkt_bytes;
            }
            for (uint32_t i = 0u; i < plan->k; ++i) {
                d_ptrs[i] = ctx->data_shards[i] + off_beg;
            }
            for (uint32_t g = 0u; g < plan->l; ++g) {
                l_ptrs[g] = ctx->local_parities[g] + off_beg;
            }
            for (uint32_t j = 0u; j < plan->r; ++j) {
                g_ptrs[j] = ctx->global_parities[j] + off_beg;
            }
#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
            // Dispatch on the full stripe size, even when a worker owns a short range.
            if (plan->base_field_bits == 8u && plan->k == 16u && plan->l == 2u && plan->r == 4u &&
                ctx->geom.pkt_bytes >= 65536u && (off_end - off_beg) % 256u == 0u) {
                gf8_lrc_fused_encode_avx512_gfni(*plan, d_ptrs, l_ptrs, g_ptrs, off_end - off_beg);
                return;
            }
#endif
            const LynxResult rc = encode_active(
                plan, kref, d_ptrs, l_ptrs, g_ptrs, off_end - off_beg, sub_ws, sub_ws_avail, true);
            if (rc != LYNX_SUCCESS) {
                ctx->status[worker].fail_tile = begin;
                ctx->status[worker].fail_rc   = rc;
            }
        }
        return;
    }

    for (std::size_t t = begin; t < end; ++t) {
        if (ctx->status[worker].fail_rc != LYNX_SUCCESS ||
            LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx->bad_worker) != 0u) {
            break;
        }
        const std::size_t pkt_off = t * ctx->geom.tile_pkt_bytes;
        if (pkt_off >= ctx->geom.pkt_bytes) {
            break;
        }
        const std::size_t rem_pkt = ctx->geom.pkt_bytes - pkt_off;
        const std::size_t cur_pkt = (rem_pkt < ctx->geom.tile_pkt_bytes) ? rem_pkt : ctx->geom.tile_pkt_bytes;
        const std::size_t cur_shard = static_cast<std::size_t>(plan->alpha) * cur_pkt;

        LynxResult rc = LYNX_SUCCESS;
        if (plan->alpha == 1u) {
            for (uint32_t i = 0u; i < plan->k; ++i) {
                d_ptrs[i] = ctx->data_shards[i] + pkt_off;
            }
            for (uint32_t g = 0u; g < plan->l; ++g) {
                l_ptrs[g] = ctx->local_parities[g] + pkt_off;
            }
            for (uint32_t j = 0u; j < plan->r; ++j) {
                g_ptrs[j] = ctx->global_parities[j] + pkt_off;
            }
            (void)active;
            rc = encode_active(plan, kref, d_ptrs, l_ptrs, g_ptrs, cur_shard, sub_ws, sub_ws_avail, true);
        } else if (is_tr4k) {
            const uint32_t h = plan->alpha;
            for (uint32_t i = 0u; i < plan->k; ++i) {
                for (uint32_t ps = 0u; ps < h; ++ps) {
                    d_ptrs[i * h + ps] =
                        ctx->data_shards[i] + static_cast<std::size_t>(ps) * ctx->geom.pkt_bytes + pkt_off;
                }
            }
            for (uint32_t g = 0u; g < plan->l; ++g) {
                l_ptrs[g] = ctx->local_parities[g] + pkt_off;
            }
            for (uint32_t j = 0u; j < plan->r; ++j) {
                g_ptrs[j] = ctx->global_parities[j] + pkt_off;
            }
            (void)is_tr4k;
            rc = LYNX_SUCCESS;
        } else {
            for (uint32_t i = 0u; i < plan->k; ++i) {
                uint8_t* dt = stage_base + static_cast<std::size_t>(i) * ctx->geom.tile_shard_bytes;
                lrc_mt_pack_shard_tile(ctx->data_shards[i], dt, plan->alpha, ctx->geom.pkt_bytes, pkt_off, cur_pkt);
                d_ptrs[i] = dt;
            }
            for (uint32_t g = 0u; g < plan->l; ++g) {
                l_ptrs[g] = stage_base + static_cast<std::size_t>(plan->k + g) * ctx->geom.tile_shard_bytes;
            }
            for (uint32_t j = 0u; j < plan->r; ++j) {
                g_ptrs[j] = stage_base + static_cast<std::size_t>(plan->k + plan->l + j) * ctx->geom.tile_shard_bytes;
            }
            (void)active;
            rc = encode_active(plan, kref, d_ptrs, l_ptrs, g_ptrs, cur_shard, sub_ws, sub_ws_avail, true);
            if (rc == LYNX_SUCCESS && LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx->bad_worker) == 0u) {
                for (uint32_t g = 0u; g < plan->l; ++g) {
                    lrc_mt_unpack_shard_tile(l_ptrs[g], ctx->local_parities[g], plan->alpha, ctx->geom.pkt_bytes, pkt_off, cur_pkt);
                }
                for (uint32_t j = 0u; j < plan->r; ++j) {
                    lrc_mt_unpack_shard_tile(g_ptrs[j], ctx->global_parities[j], plan->alpha, ctx->geom.pkt_bytes, pkt_off, cur_pkt);
                }
            }
        }
        if (rc != LYNX_SUCCESS) {
            ctx->status[worker].fail_tile = t;
            ctx->status[worker].fail_rc   = rc;
            break;
        }
    }
}

struct LrcMtVerifyCtx {
    const LrcPlan*        plan;
    const KernelTable*    kt;
    const uint8_t* const* all_shards;
    LrcMtGeometry         geom;
    LrcMtStatusSlot*      status;
    uint8_t*              workers_base;
    uint32_t              bad_worker;
};

void LYNX_CALL lrc_mt_verify_task(
    void*       arg,
    uint32_t    worker,
    std::size_t begin,
    std::size_t end) noexcept {
    auto* ctx = static_cast<LrcMtVerifyCtx*>(arg);
    if (worker >= ctx->geom.eff_workers) {
        LYNX_ATOMIC_STORE_U32_RELAXED(&ctx->bad_worker, 1u);
        return;
    }
    const LrcPlan*     plan   = ctx->plan;
    const KernelTable& kref   = *ctx->kt;
    const bool         active = is_active_variant(plan->variant);
    uint8_t* const     wbase  = ctx->workers_base + static_cast<std::size_t>(worker) * ctx->geom.worker_stride_bytes;

    auto** s_ptrs = static_cast<const uint8_t**>(
        std::memmove(wbase, wbase, static_cast<std::size_t>(plan->n) * sizeof(const uint8_t*)));
    uint8_t* const stage_base = wbase + ctx->geom.ptr_block_bytes;
    uint8_t* const sub_ws     = stage_base + ctx->geom.stage_shards_per_worker * ctx->geom.tile_shard_bytes;
    const std::size_t sub_ws_avail = ctx->geom.tile_engine_ws_bytes;

    for (std::size_t t = begin; t < end; ++t) {
        if (ctx->status[worker].fail_rc != LYNX_SUCCESS ||
            LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx->bad_worker) != 0u) {
            break;
        }
        const std::size_t pkt_off = t * ctx->geom.tile_pkt_bytes;
        if (pkt_off >= ctx->geom.pkt_bytes) {
            break;
        }
        const std::size_t rem_pkt = ctx->geom.pkt_bytes - pkt_off;
        const std::size_t cur_pkt = (rem_pkt < ctx->geom.tile_pkt_bytes) ? rem_pkt : ctx->geom.tile_pkt_bytes;
        const std::size_t cur_shard = static_cast<std::size_t>(plan->alpha) * cur_pkt;

        const bool is_tr4k = false;
        LynxResult rc = LYNX_SUCCESS;
        if (plan->alpha == 1u) {
            for (uint32_t i = 0u; i < plan->n; ++i) {
                s_ptrs[i] = ctx->all_shards[i] + pkt_off;
            }
            (void)active;
            rc = verify_active(plan, kref, s_ptrs, cur_shard, sub_ws, sub_ws_avail);
        } else if (is_tr4k) {
            for (uint32_t i = 0u; i < plan->n; ++i) {
                s_ptrs[i] = ctx->all_shards[i] + pkt_off;
            }
            (void)is_tr4k;
            rc = LYNX_UNSUPPORTED;
        } else {
            for (uint32_t i = 0u; i < plan->n; ++i) {
                uint8_t* st = stage_base + static_cast<std::size_t>(i) * ctx->geom.tile_shard_bytes;
                lrc_mt_pack_shard_tile(ctx->all_shards[i], st, plan->alpha, ctx->geom.pkt_bytes, pkt_off, cur_pkt);
                s_ptrs[i] = st;
            }
            (void)active;
            rc = verify_active(plan, kref, s_ptrs, cur_shard, sub_ws, sub_ws_avail);
        }
        if (rc != LYNX_SUCCESS) {
            ctx->status[worker].fail_tile = t;
            ctx->status[worker].fail_rc   = rc;
            break;
        }
    }
}

struct LrcMtRepairCtx {
    const LrcPlan*        plan;
    const KernelTable*    kt;
    const LrcRepairPlan*  challenger_rp;
    const uint8_t*        helper_mask;
    const uint32_t*       erased_nodes;
    uint32_t              erased_count;
    uint8_t               glob_helper_mask;
    const uint8_t* const* helper_packets;
    uint8_t* const*       out_recovered;
    LrcMtGeometry         geom;
    LrcMtStatusSlot*      status;
    uint8_t*              workers_base;
    uint32_t              bad_worker;
};

template <bool ActiveVariant>
void lrc_mt_repair_task_impl(
    void*       arg,
    uint32_t    worker,
    std::size_t begin,
    std::size_t end) noexcept {
    auto* ctx = static_cast<LrcMtRepairCtx*>(arg);
    if (worker >= ctx->geom.eff_workers) {
        LYNX_ATOMIC_STORE_U32_RELAXED(&ctx->bad_worker, 1u);
        return;
    }
    const LrcPlan*     plan   = ctx->plan;
    const KernelTable& kref   = *ctx->kt;
    const uint8_t*     hmask  = ctx->helper_mask;
    const uint32_t     total_slots = plan->n * plan->alpha;
    uint8_t* const     wbase  = ctx->workers_base + static_cast<std::size_t>(worker) * ctx->geom.worker_stride_bytes;

    const std::size_t h_b   = static_cast<std::size_t>(total_slots) * sizeof(const uint8_t*);
    const std::size_t out_b = static_cast<std::size_t>(ctx->erased_count) * sizeof(uint8_t*);
    auto** h_ptrs   = static_cast<const uint8_t**>(std::memmove(wbase, wbase, h_b));
    auto** out_ptrs = static_cast<uint8_t**>(std::memmove(wbase + h_b, wbase + h_b, out_b));

    uint8_t* const stage_base = wbase + ctx->geom.ptr_block_bytes;
    uint8_t* const sub_ws     = stage_base + ctx->geom.stage_shards_per_worker * ctx->geom.tile_shard_bytes;
    const std::size_t sub_ws_avail = ctx->geom.tile_engine_ws_bytes;

    for (std::size_t t = begin; t < end; ++t) {
        if (ctx->status[worker].fail_rc != LYNX_SUCCESS ||
            LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx->bad_worker) != 0u) {
            break;
        }
        const std::size_t pkt_off = t * ctx->geom.tile_pkt_bytes;
        if (pkt_off >= ctx->geom.pkt_bytes) {
            break;
        }
        const std::size_t rem_pkt = ctx->geom.pkt_bytes - pkt_off;
        const std::size_t cur_pkt = (rem_pkt < ctx->geom.tile_pkt_bytes) ? rem_pkt : ctx->geom.tile_pkt_bytes;
        const std::size_t cur_shard = static_cast<std::size_t>(plan->alpha) * cur_pkt;

        /* Zero-copy helper subpacket pointers across ALL 14 LRC variants (alpha == 1 and alpha > 1)! */
        for (uint32_t idx = 0u; idx < total_slots; ++idx) {
            h_ptrs[idx] = (hmask[idx] != 0u && ctx->helper_packets[idx] != nullptr)
                              ? (ctx->helper_packets[idx] + pkt_off)
                              : nullptr;
        }
        if (plan->alpha == 1u) {
            for (uint32_t i = 0u; i < ctx->erased_count; ++i) {
                out_ptrs[i] = ctx->out_recovered[i] + pkt_off;
            }
        } else {
            for (uint32_t i = 0u; i < ctx->erased_count; ++i) {
                out_ptrs[i] = stage_base + static_cast<std::size_t>(i) * ctx->geom.tile_shard_bytes;
            }
        }

        LynxResult rc;
        (void)ActiveVariant;
        rc = repair_active_subpackets_compact(
            plan, kref, ctx->erased_nodes, ctx->erased_count,
            ctx->glob_helper_mask, h_ptrs, out_ptrs, cur_shard, sub_ws, sub_ws_avail);
        if (rc != LYNX_SUCCESS) {
            ctx->status[worker].fail_tile = t;
            ctx->status[worker].fail_rc   = rc;
            break;
        }
        if (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx->bad_worker) != 0u) {
            break;
        }
        if (plan->alpha > 1u) {
            for (uint32_t i = 0u; i < ctx->erased_count; ++i) {
                lrc_mt_unpack_shard_tile(out_ptrs[i], ctx->out_recovered[i], plan->alpha, ctx->geom.pkt_bytes, pkt_off, cur_pkt);
            }
        }
    }
}

void LYNX_CALL lrc_mt_repair_active_task(
    void* arg, uint32_t worker, std::size_t begin, std::size_t end) noexcept {
    lrc_mt_repair_task_impl<true>(arg, worker, begin, end);
}

} // namespace

std::size_t lrc_workspace_bytes_mt_geom(
    const LrcGeometry& geom,
    LrcOp              op,
    std::size_t        shard_bytes,
    uint32_t           workers) noexcept {
    LrcMtGeometry mtg{};
    if (!lrc_mt_compute_geometry_geom(geom, op, shard_bytes, workers, &mtg)) {
        return 0u;
    }
    return mtg.mt_total_bytes;
}

std::size_t lrc_workspace_bytes_mt(
    const LrcPlan* plan,
    LrcOp          op,
    std::size_t    shard_bytes,
    uint32_t       workers) noexcept {
    LrcMtGeometry geom{};
    if (!lrc_mt_compute_geometry(plan, op, shard_bytes, workers, &geom)) {
        return 0u;
    }
    return geom.mt_total_bytes;
}

namespace {

LYNX_NOINLINE LynxResult preflight_lrc_encode(
    const LrcPlan*        plan,
    const KernelTable&    kref,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes,
    uint8_t**             out_ws,
    std::size_t*          out_ws_avail) noexcept {
    if (!shard_bytes_valid_for_plan(plan, shard_bytes)) {
        return LYNX_INVALID_SIZE;
    }
    const std::size_t need_ws = lrc_workspace_bytes(plan, LRC_OP_ENCODE, shard_bytes);
    if (workspace == nullptr || !span_valid(workspace, workspace_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (workspace_bytes < need_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const std::size_t data_arr_bytes = static_cast<std::size_t>(plan->k) * sizeof(const uint8_t*);
    const std::size_t loc_arr_bytes  = static_cast<std::size_t>(plan->l) * sizeof(uint8_t*);
    const std::size_t glob_arr_bytes = static_cast<std::size_t>(plan->r) * sizeof(uint8_t*);
    if (!span_valid(data_shards, data_arr_bytes) ||
        !span_valid(local_parities, loc_arr_bytes) ||
        !span_valid(global_parities, glob_arr_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }

    if (spans_overlap(workspace, workspace_bytes, plan, sizeof(*plan)) ||
        spans_overlap(workspace, workspace_bytes, &kref, sizeof(kref)) ||
        spans_overlap(workspace, workspace_bytes, data_shards, data_arr_bytes) ||
        spans_overlap(workspace, workspace_bytes, local_parities, loc_arr_bytes) ||
        spans_overlap(workspace, workspace_bytes, global_parities, glob_arr_bytes)) {
        return LYNX_OVERLAP;
    }

    for (uint32_t i = 0u; i < plan->k; ++i) {
        if (data_shards[i] == nullptr || !span_valid(data_shards[i], shard_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(data_shards[i], shard_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
    }

    uint8_t* all_out[kLrcMaxGroups + kLrcMaxGlobalR];
    uint32_t out_cnt = 0u;
    for (uint32_t g = 0u; g < plan->l; ++g) {
        if (local_parities[g] == nullptr || !span_valid(local_parities[g], shard_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        all_out[out_cnt++] = local_parities[g];
    }
    for (uint32_t j = 0u; j < plan->r; ++j) {
        if (global_parities[j] == nullptr || !span_valid(global_parities[j], shard_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        all_out[out_cnt++] = global_parities[j];
    }
    for (uint32_t a = 0u; a < out_cnt; ++a) {
        if (spans_overlap(all_out[a], shard_bytes, workspace, workspace_bytes) ||
            spans_overlap(all_out[a], shard_bytes, plan, sizeof(*plan)) ||
            spans_overlap(all_out[a], shard_bytes, &kref, sizeof(kref)) ||
            spans_overlap(all_out[a], shard_bytes, data_shards, data_arr_bytes) ||
            spans_overlap(all_out[a], shard_bytes, local_parities, loc_arr_bytes) ||
            spans_overlap(all_out[a], shard_bytes, global_parities, glob_arr_bytes)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t b = a + 1u; b < out_cnt; ++b) {
            if (spans_overlap(all_out[a], shard_bytes, all_out[b], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
        for (uint32_t d = 0u; d < plan->k; ++d) {
            if (spans_overlap(all_out[a], shard_bytes, data_shards[d], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }

    std::size_t ws_avail = 0u;
    uint8_t* ws = align_up_64(workspace, workspace_bytes, &ws_avail);
    if (ws == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    *out_ws = ws;
    *out_ws_avail = ws_avail;
    return LYNX_SUCCESS;
}

} // namespace

LynxResult lrc_encode(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    if (!lrc_plan_valid(plan) || data_shards == nullptr ||
        local_parities == nullptr || global_parities == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const KernelTable& kref = resolve_kt(kt);
    uint8_t* ws = nullptr;
    std::size_t ws_avail = 0u;
    const LynxResult prc = preflight_lrc_encode(
        plan, kref, data_shards, local_parities, global_parities,
        shard_bytes, workspace, workspace_bytes, &ws, &ws_avail);
    if (prc != LYNX_SUCCESS) {
        return prc;
    }
    if (is_active_variant(plan->variant)) {
        return encode_active(plan, kref, data_shards, local_parities, global_parities, shard_bytes, ws, ws_avail);
    }
    return LYNX_UNSUPPORTED;
}

LynxResult lrc_verify(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    if (!lrc_plan_valid(plan) || all_shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!shard_bytes_valid_for_plan(plan, shard_bytes)) {
        return LYNX_INVALID_SIZE;
    }
    const std::size_t need_ws = lrc_workspace_bytes(plan, LRC_OP_VERIFY, shard_bytes);
    if (workspace == nullptr || !span_valid(workspace, workspace_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (workspace_bytes < need_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    const std::size_t all_arr_bytes = static_cast<std::size_t>(plan->n) * sizeof(const uint8_t*);
    if (!span_valid(all_shards, all_arr_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    const KernelTable& kref = resolve_kt(kt);
    if (spans_overlap(workspace, workspace_bytes, plan, sizeof(*plan)) ||
        spans_overlap(workspace, workspace_bytes, &kref, sizeof(kref)) ||
        spans_overlap(workspace, workspace_bytes, all_shards, all_arr_bytes)) {
        return LYNX_OVERLAP;
    }
    for (uint32_t i = 0u; i < plan->n; ++i) {
        if (all_shards[i] == nullptr || !span_valid(all_shards[i], shard_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(all_shards[i], shard_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
    }

    std::size_t ws_avail = 0u;
    uint8_t* ws = align_up_64(workspace, workspace_bytes, &ws_avail);
    if (ws == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    if (is_active_variant(plan->variant)) {
        return verify_active(plan, kref, all_shards, shard_bytes, ws, ws_avail);
    }
    return LYNX_UNSUPPORTED;
}

LynxResult lrc_plan_repair(
    const LrcPlan*  plan,
    const uint32_t* erased_nodes,
    uint32_t        erased_count,
    LrcRepairPlan*  out_repair_plan) noexcept {
    if (!lrc_plan_valid(plan) || erased_nodes == nullptr || out_repair_plan == nullptr || erased_count == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (erased_count > plan->n) {
        return LYNX_UNCORRECTABLE;
    }
    const std::size_t erased_arr_bytes = static_cast<std::size_t>(erased_count) * sizeof(uint32_t);
    if (!span_valid(erased_nodes, erased_arr_bytes) || !span_valid(out_repair_plan, sizeof(*out_repair_plan))) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (spans_overlap(out_repair_plan, sizeof(*out_repair_plan), plan, sizeof(*plan)) ||
        spans_overlap(out_repair_plan, sizeof(*out_repair_plan), erased_nodes, erased_arr_bytes)) {
        return LYNX_OVERLAP;
    }
    bool seen[kLrcMaxNodes];
    std::memset(seen, 0, sizeof(seen));
    for (uint32_t i = 0u; i < erased_count; ++i) {
        if (erased_nodes[i] >= plan->n || seen[erased_nodes[i]]) {
            return LYNX_INVALID_ARGUMENT;
        }
        seen[erased_nodes[i]] = true;
    }

    if (is_active_variant(plan->variant)) {
        return plan_repair_active(plan, erased_nodes, erased_count, out_repair_plan);
    }
    return LYNX_UNSUPPORTED;
}

namespace {

LYNX_NOINLINE LynxResult preflight_lrc_repair_subpackets_spans(
    const LrcPlan*        plan,
    const KernelTable&    kref,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes,
    LrcRepairPlan*        rp,
    uint8_t*              out_glob_helper_mask,
    uint8_t**             out_ws,
    std::size_t*          out_ws_avail) noexcept {
    const LynxResult pr = lrc_plan_repair(plan, erased_nodes, erased_count, rp);
    if (pr != LYNX_SUCCESS) {
        return pr;
    }

    const uint32_t total_slots         = plan->n * plan->alpha;
    const std::size_t erased_arr_bytes = static_cast<std::size_t>(erased_count) * sizeof(uint32_t);
    const std::size_t helper_arr_bytes = static_cast<std::size_t>(total_slots) * sizeof(const uint8_t*);
    const std::size_t out_arr_bytes    = static_cast<std::size_t>(erased_count) * sizeof(uint8_t*);
    if (!span_valid(helper_packets, helper_arr_bytes) ||
        !span_valid(out_recovered, out_arr_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }

    /* Validate workspace disjointness from all live metadata & attached table storage */
    if (spans_overlap(workspace, workspace_bytes, plan, sizeof(*plan)) ||
        spans_overlap(workspace, workspace_bytes, &kref, sizeof(kref)) ||
        spans_overlap(workspace, workspace_bytes, erased_nodes, erased_arr_bytes) ||
        spans_overlap(workspace, workspace_bytes, helper_packets, helper_arr_bytes) ||
        spans_overlap(workspace, workspace_bytes, out_recovered, out_arr_bytes)) {
        return LYNX_OVERLAP;
    }

    const std::size_t pkt_bytes = shard_bytes / plan->alpha;
    /* Validate outputs & complete disjointness */
    for (uint32_t i = 0u; i < erased_count; ++i) {
        if (out_recovered[i] == nullptr || !span_valid(out_recovered[i], shard_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(out_recovered[i], shard_bytes, workspace, workspace_bytes) ||
            spans_overlap(out_recovered[i], shard_bytes, plan, sizeof(*plan)) ||
            spans_overlap(out_recovered[i], shard_bytes, &kref, sizeof(kref)) ||
            spans_overlap(out_recovered[i], shard_bytes, erased_nodes, erased_arr_bytes) ||
            spans_overlap(out_recovered[i], shard_bytes, helper_packets, helper_arr_bytes) ||
            spans_overlap(out_recovered[i], shard_bytes, out_recovered, out_arr_bytes)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t j = i + 1u; j < erased_count; ++j) {
            if (spans_overlap(out_recovered[i], shard_bytes, out_recovered[j], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }
    /* Validate ONLY requested helper packets (None-poisoned contract!) */
    for (uint32_t idx = 0u; idx < total_slots; ++idx) {
        if (rp->helper_mask[idx] == 0u) {
            continue;
        }
        const uint8_t* hp = helper_packets[idx];
        if (hp == nullptr) {
            return LYNX_NEED_MORE_DATA;
        }
        if (!span_valid(hp, pkt_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(hp, pkt_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t i = 0u; i < erased_count; ++i) {
            if (spans_overlap(out_recovered[i], shard_bytes, hp, pkt_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }

    std::size_t ws_avail = 0u;
    uint8_t* ws = align_up_64(workspace, workspace_bytes, &ws_avail);
    if (ws == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    uint8_t gmask = 0u;
    for (uint32_t j = 0u; j < plan->r && j < 8u; ++j) {
        const uint32_t gslot = (plan->k + plan->l + j) * plan->alpha;
        if (gslot < total_slots && rp->helper_mask[gslot] != 0u) {
            gmask = static_cast<uint8_t>(gmask | static_cast<uint8_t>(1u << j));
        }
    }
    if (out_glob_helper_mask != nullptr) {
        *out_glob_helper_mask = gmask;
    }
    *out_ws       = ws;
    *out_ws_avail = ws_avail;
    return LYNX_SUCCESS;
}

LYNX_NOINLINE LynxResult check_lrc_decode_solvable(
    const LrcPlan*  plan,
    const uint32_t* erased_nodes,
    uint32_t        erased_count) noexcept {
    LrcRepairPlan rp;
    return lrc_plan_repair(plan, erased_nodes, erased_count, &rp);
}

} // namespace

namespace {

LYNX_NOINLINE LynxResult lrc_repair_subpackets_local1(
    const LrcPlan*        plan,
    const KernelTable&    kref,
    const uint32_t*       erased_nodes,
    uint32_t              e,
    uint32_t              g,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    const std::size_t helper_arr_bytes = static_cast<std::size_t>(plan->n) * sizeof(const uint8_t*);
    if (!span_valid(helper_packets, helper_arr_bytes) || !span_valid(out_recovered, sizeof(uint8_t*))) {
        return LYNX_INVALID_ARGUMENT;
    }
    uint8_t* const out0 = out_recovered[0];
    if (spans_overlap(workspace, workspace_bytes, plan, sizeof(*plan)) ||
        spans_overlap(workspace, workspace_bytes, &kref, sizeof(kref)) ||
        spans_overlap(workspace, workspace_bytes, erased_nodes, sizeof(uint32_t)) ||
        spans_overlap(workspace, workspace_bytes, helper_packets, helper_arr_bytes) ||
        spans_overlap(workspace, workspace_bytes, out_recovered, sizeof(uint8_t*))) {
        return LYNX_OVERLAP;
    }
    if (out0 == nullptr || !span_valid(out0, shard_bytes)) return LYNX_INVALID_ARGUMENT;
    if (spans_overlap(out0, shard_bytes, workspace, workspace_bytes) ||
        spans_overlap(out0, shard_bytes, plan, sizeof(*plan)) ||
        spans_overlap(out0, shard_bytes, &kref, sizeof(kref)) ||
        spans_overlap(out0, shard_bytes, erased_nodes, sizeof(uint32_t)) ||
        spans_overlap(out0, shard_bytes, helper_packets, helper_arr_bytes) ||
        spans_overlap(out0, shard_bytes, out_recovered, sizeof(uint8_t*))) {
        return LYNX_OVERLAP;
    }
    const uint32_t st = plan->group_starts[g], sz = plan->group_sizes[g];
    const uint8_t* srcs[64];
    std::size_t scnt = 0u;
    auto chk_hp = [&](uint32_t nd) noexcept -> LynxResult {
        const uint8_t* const hp = helper_packets[nd];
        if (hp == nullptr) return LYNX_NEED_MORE_DATA;
        if (!span_valid(hp, shard_bytes)) return LYNX_INVALID_ARGUMENT;
        if (spans_overlap(hp, shard_bytes, workspace, workspace_bytes) ||
            spans_overlap(out0, shard_bytes, hp, shard_bytes)) {
            return LYNX_OVERLAP;
        }
        srcs[scnt++] = hp;
        return LYNX_SUCCESS;
    };
    for (uint32_t i = 0u; i < sz; ++i) {
        if (st + i != e) {
            const LynxResult hr = chk_hp(st + i);
            if (hr != LYNX_SUCCESS) return hr;
        }
    }
    if (plan->k + g != e) {
        const LynxResult hr = chk_hp(plan->k + g);
        if (hr != LYNX_SUCCESS) return hr;
    }
    std::size_t ws_avail = 0u;
    if (align_up_64(workspace, workspace_bytes, &ws_avail) == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (scnt == 0u) std::memset(out0, 0, shard_bytes);
    else kref.xor_multi_region(out0, srcs, scnt, shard_bytes, false);
    return LYNX_SUCCESS;
}

LYNX_NOINLINE LynxResult lrc_repair_subpackets_global1(
    const LrcPlan*        plan,
    const KernelTable&    kref,
    const uint32_t*       erased_nodes,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    const std::size_t helper_arr_bytes = static_cast<std::size_t>(plan->n) * sizeof(const uint8_t*);
    if (!span_valid(helper_packets, helper_arr_bytes) || !span_valid(out_recovered, sizeof(uint8_t*))) {
        return LYNX_INVALID_ARGUMENT;
    }
    uint8_t* const out0 = out_recovered[0];
    if (spans_overlap(workspace, workspace_bytes, plan, sizeof(*plan)) ||
        spans_overlap(workspace, workspace_bytes, &kref, sizeof(kref)) ||
        spans_overlap(workspace, workspace_bytes, erased_nodes, sizeof(uint32_t)) ||
        spans_overlap(workspace, workspace_bytes, helper_packets, helper_arr_bytes) ||
        spans_overlap(workspace, workspace_bytes, out_recovered, sizeof(uint8_t*))) {
        return LYNX_OVERLAP;
    }
    if (out0 == nullptr || !span_valid(out0, shard_bytes)) return LYNX_INVALID_ARGUMENT;
    if (spans_overlap(out0, shard_bytes, workspace, workspace_bytes) ||
        spans_overlap(out0, shard_bytes, plan, sizeof(*plan)) ||
        spans_overlap(out0, shard_bytes, &kref, sizeof(kref)) ||
        spans_overlap(out0, shard_bytes, erased_nodes, sizeof(uint32_t)) ||
        spans_overlap(out0, shard_bytes, helper_packets, helper_arr_bytes) ||
        spans_overlap(out0, shard_bytes, out_recovered, sizeof(uint8_t*))) {
        return LYNX_OVERLAP;
    }
    for (uint32_t d = 0u; d < plan->k; ++d) {
        const uint8_t* const hp = helper_packets[d];
        if (hp == nullptr) return LYNX_NEED_MORE_DATA;
        if (!span_valid(hp, shard_bytes)) return LYNX_INVALID_ARGUMENT;
        if (spans_overlap(hp, shard_bytes, workspace, workspace_bytes) ||
            spans_overlap(out0, shard_bytes, hp, shard_bytes)) {
            return LYNX_OVERLAP;
        }
    }
    std::size_t ws_avail = 0u;
    uint8_t* const ws = align_up_64(workspace, workspace_bytes, &ws_avail);
    if (ws == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    const uint32_t e = erased_nodes[0];
    if (e < plan->k + plan->l || (e - (plan->k + plan->l)) >= plan->r) {
        return LYNX_INVALID_ARGUMENT;
    }
    const uint32_t row = e - (plan->k + plan->l);
    uint8_t* out_s = out0;
    if (plan->base_field_bits == 8u) {
        const bool is_wide_strip = (kref.isa == LYNX_ISA_AVX512_GFNI || kref.isa == LYNX_ISA_AVX512 ||
                                    kref.isa == LYNX_ISA_AVX2_GFNI);
        const std::size_t strip_b = is_wide_strip ? 32768u : 4096u;
        if (shard_bytes <= strip_b) {
            kref.gf8_matvec(plan->c8[row], 1u, plan->k, helper_packets, &out_s, shard_bytes, false);
            return LYNX_SUCCESS;
        }
        const uint8_t* in_s[64];
        for (std::size_t off = 0u; off < shard_bytes; off += strip_b) {
            const std::size_t len = (shard_bytes - off < strip_b) ? (shard_bytes - off) : strip_b;
            for (uint32_t d = 0u; d < plan->k; ++d) in_s[d] = helper_packets[d] + off;
            uint8_t* os = out0 + off;
            kref.gf8_matvec(plan->c8[row], 1u, plan->k, in_s, &os, len, false);
        }
        return LYNX_SUCCESS;
    }
    const uint16_t* const row16 = plan->c16[row];
    if (lynx_internal::gf16_row1_ws_fast(kref.isa, row16, plan->k, helper_packets, out0, shard_bytes, ws, ws_avail)) {
        return LYNX_SUCCESS;
    }
    const bool is_gfni = (kref.isa == LYNX_ISA_AVX512_GFNI || kref.isa == LYNX_ISA_AVX2_GFNI);
    const std::size_t strip_b = is_gfni
        ? ((plan->k <= 16u) ? 32768u : 65536u)
        : ((plan->k <= 16u) ? 16384u : 8192u);
    if (shard_bytes <= strip_b) {
        kref.gf16_mul_add_batch(row16, 1u, plan->k, helper_packets, &out_s, shard_bytes, false);
        return LYNX_SUCCESS;
    }
    const uint8_t* in_s[64];
    for (std::size_t off = 0u; off < shard_bytes; off += strip_b) {
        const std::size_t len = (shard_bytes - off < strip_b) ? (shard_bytes - off) : strip_b;
        for (uint32_t d = 0u; d < plan->k; ++d) in_s[d] = helper_packets[d] + off;
        uint8_t* os = out0 + off;
        kref.gf16_mul_add_batch(row16, 1u, plan->k, in_s, &os, len, false);
    }
    return LYNX_SUCCESS;
}

LYNX_NOINLINE LynxResult lrc_repair_subpackets_local2(
    const LrcPlan*        plan,
    const KernelTable&    kref,
    const uint32_t*       erased_nodes,
    uint32_t              e0,
    uint32_t              g0,
    uint32_t              e1,
    uint32_t              g1,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    const std::size_t helper_arr_bytes = static_cast<std::size_t>(plan->n) * sizeof(const uint8_t*);
    constexpr std::size_t out_arr_bytes = 2u * sizeof(uint8_t*);
    if (!span_valid(helper_packets, helper_arr_bytes) || !span_valid(out_recovered, out_arr_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (spans_overlap(workspace, workspace_bytes, plan, sizeof(*plan)) ||
        spans_overlap(workspace, workspace_bytes, &kref, sizeof(kref)) ||
        spans_overlap(workspace, workspace_bytes, erased_nodes, 2u * sizeof(uint32_t)) ||
        spans_overlap(workspace, workspace_bytes, helper_packets, helper_arr_bytes) ||
        spans_overlap(workspace, workspace_bytes, out_recovered, out_arr_bytes)) {
        return LYNX_OVERLAP;
    }
    uint8_t* const out0 = out_recovered[0];
    uint8_t* const out1 = out_recovered[1];
    for (uint32_t i = 0u; i < 2u; ++i) {
        uint8_t* const oi = out_recovered[i];
        if (oi == nullptr || !span_valid(oi, shard_bytes)) return LYNX_INVALID_ARGUMENT;
        if (spans_overlap(oi, shard_bytes, workspace, workspace_bytes) ||
            spans_overlap(oi, shard_bytes, plan, sizeof(*plan)) ||
            spans_overlap(oi, shard_bytes, &kref, sizeof(kref)) ||
            spans_overlap(oi, shard_bytes, erased_nodes, 2u * sizeof(uint32_t)) ||
            spans_overlap(oi, shard_bytes, helper_packets, helper_arr_bytes) ||
            spans_overlap(oi, shard_bytes, out_recovered, out_arr_bytes)) {
            return LYNX_OVERLAP;
        }
    }
    if (spans_overlap(out0, shard_bytes, out1, shard_bytes)) return LYNX_OVERLAP;
    const uint8_t* srcs0[64];
    const uint8_t* srcs1[64];
    std::size_t c0 = 0u, c1 = 0u;
    auto chk2 = [&](uint32_t nd, const uint8_t** dst_s, std::size_t& cnt) noexcept -> LynxResult {
        const uint8_t* const hp = helper_packets[nd];
        if (hp == nullptr) return LYNX_NEED_MORE_DATA;
        if (!span_valid(hp, shard_bytes)) return LYNX_INVALID_ARGUMENT;
        if (spans_overlap(hp, shard_bytes, workspace, workspace_bytes) ||
            spans_overlap(out0, shard_bytes, hp, shard_bytes) ||
            spans_overlap(out1, shard_bytes, hp, shard_bytes)) {
            return LYNX_OVERLAP;
        }
        dst_s[cnt++] = hp;
        return LYNX_SUCCESS;
    };
    const bool g0_first = (g0 < g1);
    const uint32_t ga = g0_first ? g0 : g1, gb = g0_first ? g1 : g0;
    const uint32_t ea = g0_first ? e0 : e1, eb = g0_first ? e1 : e0;
    const uint8_t** sa = g0_first ? srcs0 : srcs1;
    const uint8_t** sb = g0_first ? srcs1 : srcs0;
    std::size_t& ca = g0_first ? c0 : c1;
    std::size_t& cb = g0_first ? c1 : c0;
    const uint32_t sta = plan->group_starts[ga], sza = plan->group_sizes[ga];
    const uint32_t stb = plan->group_starts[gb], szb = plan->group_sizes[gb];
    for (uint32_t i = 0u; i < sza; ++i) {
        if (sta + i != ea) { const LynxResult hr = chk2(sta + i, sa, ca); if (hr != LYNX_SUCCESS) return hr; }
    }
    for (uint32_t i = 0u; i < szb; ++i) {
        if (stb + i != eb) { const LynxResult hr = chk2(stb + i, sb, cb); if (hr != LYNX_SUCCESS) return hr; }
    }
    if (plan->k + ga != ea) { const LynxResult hr = chk2(plan->k + ga, sa, ca); if (hr != LYNX_SUCCESS) return hr; }
    if (plan->k + gb != eb) { const LynxResult hr = chk2(plan->k + gb, sb, cb); if (hr != LYNX_SUCCESS) return hr; }
    std::size_t ws_avail = 0u;
    if (align_up_64(workspace, workspace_bytes, &ws_avail) == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (c0 == 0u) std::memset(out0, 0, shard_bytes);
    else kref.xor_multi_region(out0, srcs0, c0, shard_bytes, false);
    if (c1 == 0u) std::memset(out1, 0, shard_bytes);
    else kref.xor_multi_region(out1, srcs1, c1, shard_bytes, false);
    return LYNX_SUCCESS;
}

} // namespace

LynxResult lrc_repair_subpackets(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    if (!lrc_plan_valid(plan) || erased_nodes == nullptr ||
        helper_packets == nullptr || out_recovered == nullptr || erased_count == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!shard_bytes_valid_for_plan(plan, shard_bytes)) {
        return LYNX_INVALID_SIZE;
    }
    const std::size_t need_ws = lrc_workspace_bytes(plan, LRC_OP_REPAIR_SUBPKT, shard_bytes);
    if (workspace == nullptr || !span_valid(workspace, workspace_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (workspace_bytes < need_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const KernelTable& kref = resolve_kt(kt);
    uint8_t*    ws               = nullptr;
    std::size_t ws_avail         = 0u;
    uint8_t     glob_helper_mask = 0u;

    if (is_active_variant(plan->variant) && plan->n * plan->alpha <= 256u) {
        const uint32_t total_slots = plan->n * plan->alpha;
        const std::size_t erased_arr_bytes = static_cast<std::size_t>(erased_count) * sizeof(uint32_t);
        if (!span_valid(erased_nodes, erased_arr_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (plan->alpha == 1u && plan->n <= 64u && plan->l <= 16u && plan->r <= 4u &&
            plan->base_field_bits <= 16u && (erased_count == 1u || erased_count == 2u)) {
            auto find_lg = [&](uint32_t e) noexcept -> uint32_t {
                if (e >= plan->k && e < plan->k + plan->l) return e - plan->k;
                if (e < plan->k) {
                    for (uint32_t gi = 0u; gi < plan->l; ++gi) {
                        const uint32_t st = plan->group_starts[gi];
                        if (e >= st && e < st + plan->group_sizes[gi]) return gi;
                    }
                }
                return UINT32_MAX;
            };
            if (erased_count == 1u && (plan->l + plan->r) >= 1u) {
                const uint32_t e = erased_nodes[0];
                if (e >= plan->n) return LYNX_INVALID_ARGUMENT;
                const uint32_t g = (e < plan->k + plan->l) ? find_lg(e) : UINT32_MAX;
                if (g < plan->l) {
                    return lrc_repair_subpackets_local1(
                        plan, kref, erased_nodes, e, g, helper_packets,
                        out_recovered, shard_bytes, workspace, workspace_bytes);
                }
                if (e >= plan->k + plan->l && plan->r >= 1u) {
                    return lrc_repair_subpackets_global1(
                        plan, kref, erased_nodes, helper_packets,
                        out_recovered, shard_bytes, workspace, workspace_bytes);
                }
            } else if (erased_count == 2u && (plan->l + plan->r) >= 2u) {
                const uint32_t e0 = erased_nodes[0], e1 = erased_nodes[1];
                if (e0 >= plan->n || e1 >= plan->n || e0 == e1) return LYNX_INVALID_ARGUMENT;
                const uint32_t g0 = (e0 < plan->k + plan->l) ? find_lg(e0) : UINT32_MAX;
                const uint32_t g1 = (e1 < plan->k + plan->l) ? find_lg(e1) : UINT32_MAX;
                if (g0 < plan->l && g1 < plan->l && g0 != g1) {
                    return lrc_repair_subpackets_local2(
                        plan, kref, erased_nodes, e0, g0, e1, g1, helper_packets,
                        out_recovered, shard_bytes, workspace, workspace_bytes);
                }
            }
        }
        uint8_t hmask[256];
        const LynxResult pr = plan_repair_active_mask(
            plan, erased_nodes, erased_count, hmask, 256u, &glob_helper_mask);
        if (pr != LYNX_SUCCESS) {
            return pr;
        }
        const std::size_t helper_arr_bytes = static_cast<std::size_t>(total_slots) * sizeof(const uint8_t*);
        const std::size_t out_arr_bytes    = static_cast<std::size_t>(erased_count) * sizeof(uint8_t*);
        if (!span_valid(helper_packets, helper_arr_bytes) || !span_valid(out_recovered, out_arr_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(workspace, workspace_bytes, plan, sizeof(*plan)) ||
            spans_overlap(workspace, workspace_bytes, &kref, sizeof(kref)) ||
            spans_overlap(workspace, workspace_bytes, erased_nodes, erased_arr_bytes) ||
            spans_overlap(workspace, workspace_bytes, helper_packets, helper_arr_bytes) ||
            spans_overlap(workspace, workspace_bytes, out_recovered, out_arr_bytes)) {
            return LYNX_OVERLAP;
        }
        const std::size_t pkt_bytes = shard_bytes / plan->alpha;
        for (uint32_t i = 0u; i < erased_count; ++i) {
            if (out_recovered[i] == nullptr || !span_valid(out_recovered[i], shard_bytes)) {
                return LYNX_INVALID_ARGUMENT;
            }
            if (spans_overlap(out_recovered[i], shard_bytes, workspace, workspace_bytes) ||
                spans_overlap(out_recovered[i], shard_bytes, plan, sizeof(*plan)) ||
                spans_overlap(out_recovered[i], shard_bytes, &kref, sizeof(kref)) ||
                spans_overlap(out_recovered[i], shard_bytes, erased_nodes, erased_arr_bytes) ||
                spans_overlap(out_recovered[i], shard_bytes, helper_packets, helper_arr_bytes) ||
                spans_overlap(out_recovered[i], shard_bytes, out_recovered, out_arr_bytes)) {
                return LYNX_OVERLAP;
            }
            for (uint32_t j = i + 1u; j < erased_count; ++j) {
                if (spans_overlap(out_recovered[i], shard_bytes, out_recovered[j], shard_bytes)) {
                    return LYNX_OVERLAP;
                }
            }
        }
        for (uint32_t idx = 0u; idx < total_slots; ++idx) {
            if (hmask[idx] == 0u) continue;
            const uint8_t* hp = helper_packets[idx];
            if (hp == nullptr) return LYNX_NEED_MORE_DATA;
            if (!span_valid(hp, pkt_bytes)) return LYNX_INVALID_ARGUMENT;
            if (spans_overlap(hp, pkt_bytes, workspace, workspace_bytes)) return LYNX_OVERLAP;
            for (uint32_t i = 0u; i < erased_count; ++i) {
                if (spans_overlap(out_recovered[i], shard_bytes, hp, pkt_bytes)) return LYNX_OVERLAP;
            }
        }
        ws = align_up_64(workspace, workspace_bytes, &ws_avail);
        if (ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
        return repair_active_subpackets_compact(
            plan, kref, erased_nodes, erased_count, glob_helper_mask,
            helper_packets, out_recovered, shard_bytes, ws, ws_avail);
    }

    return LYNX_UNSUPPORTED;
}

namespace {

LYNX_NOINLINE LynxResult preflight_lrc_decode_erased_spans(
    const LrcPlan*        plan,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    const uint8_t* const* in_shards,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    const lynx_exec_t*    exec,
    void*                 workspace,
    std::size_t           workspace_bytes,
    bool                  is_erased[kLrcMaxNodes]) noexcept {
    const LynxResult pr = check_lrc_decode_solvable(plan, erased_nodes, erased_count);
    if (pr != LYNX_SUCCESS) {
        return pr;
    }

    const std::size_t in_arr_bytes  = static_cast<std::size_t>(plan->n) * sizeof(const uint8_t*);
    const std::size_t out_arr_bytes = static_cast<std::size_t>(erased_count) * sizeof(uint8_t*);
    if (!span_valid(in_shards, in_arr_bytes) || !span_valid(out_recovered, out_arr_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (spans_overlap(workspace, workspace_bytes, in_shards, in_arr_bytes) ||
        (exec != nullptr && spans_overlap(workspace, workspace_bytes, exec, sizeof(*exec)))) {
        return LYNX_OVERLAP;
    }
    for (uint32_t i = 0u; i < erased_count; ++i) {
        if (out_recovered[i] == nullptr || !span_valid(out_recovered[i], shard_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(out_recovered[i], shard_bytes, in_shards, in_arr_bytes) ||
            (exec != nullptr && spans_overlap(out_recovered[i], shard_bytes, exec, sizeof(*exec)))) {
            return LYNX_OVERLAP;
        }
    }

    std::memset(is_erased, 0, kLrcMaxNodes * sizeof(bool));
    for (uint32_t i = 0u; i < erased_count; ++i) {
        is_erased[erased_nodes[i]] = true;
    }
    for (uint32_t nd = 0u; nd < plan->n; ++nd) {
        if (is_erased[nd] || in_shards[nd] == nullptr) {
            continue;
        }
        if (!span_valid(in_shards[nd], shard_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(in_shards[nd], shard_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t i = 0u; i < erased_count; ++i) {
            if (spans_overlap(out_recovered[i], shard_bytes, in_shards[nd], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }
    return LYNX_SUCCESS;
}

LYNX_NOINLINE LynxResult preflight_lrc_encode_mt_spans(
    const LrcPlan*        plan,
    const KernelTable&    kref,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    const lynx_exec_t*    exec,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    const std::size_t data_arr_bytes = static_cast<std::size_t>(plan->k) * sizeof(const uint8_t*);
    const std::size_t loc_arr_bytes  = static_cast<std::size_t>(plan->l) * sizeof(uint8_t*);
    const std::size_t glob_arr_bytes = static_cast<std::size_t>(plan->r) * sizeof(uint8_t*);
    if (!span_valid(data_shards, data_arr_bytes) ||
        !span_valid(local_parities, loc_arr_bytes) ||
        !span_valid(global_parities, glob_arr_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (spans_overlap(workspace, workspace_bytes, plan, sizeof(*plan)) ||
        spans_overlap(workspace, workspace_bytes, &kref, sizeof(kref)) ||
        spans_overlap(workspace, workspace_bytes, exec, sizeof(*exec)) ||
        spans_overlap(workspace, workspace_bytes, data_shards, data_arr_bytes) ||
        spans_overlap(workspace, workspace_bytes, local_parities, loc_arr_bytes) ||
        spans_overlap(workspace, workspace_bytes, global_parities, glob_arr_bytes)) {
        return LYNX_OVERLAP;
    }
    for (uint32_t i = 0u; i < plan->k; ++i) {
        if (data_shards[i] == nullptr || !span_valid(data_shards[i], shard_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(data_shards[i], shard_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
    }
    uint8_t* all_out[kLrcMaxGroups + kLrcMaxGlobalR];
    uint32_t out_cnt = 0u;
    for (uint32_t g = 0u; g < plan->l; ++g) {
        if (local_parities[g] == nullptr || !span_valid(local_parities[g], shard_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        all_out[out_cnt++] = local_parities[g];
    }
    for (uint32_t j = 0u; j < plan->r; ++j) {
        if (global_parities[j] == nullptr || !span_valid(global_parities[j], shard_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        all_out[out_cnt++] = global_parities[j];
    }
    for (uint32_t a = 0u; a < out_cnt; ++a) {
        if (spans_overlap(all_out[a], shard_bytes, workspace, workspace_bytes) ||
            spans_overlap(all_out[a], shard_bytes, plan, sizeof(*plan)) ||
            spans_overlap(all_out[a], shard_bytes, &kref, sizeof(kref)) ||
            spans_overlap(all_out[a], shard_bytes, exec, sizeof(*exec)) ||
            spans_overlap(all_out[a], shard_bytes, data_shards, data_arr_bytes) ||
            spans_overlap(all_out[a], shard_bytes, local_parities, loc_arr_bytes) ||
            spans_overlap(all_out[a], shard_bytes, global_parities, glob_arr_bytes)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t b = a + 1u; b < out_cnt; ++b) {
            if (spans_overlap(all_out[a], shard_bytes, all_out[b], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
        for (uint32_t d = 0u; d < plan->k; ++d) {
            if (spans_overlap(all_out[a], shard_bytes, data_shards[d], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }
    return LYNX_SUCCESS;
}

} // namespace

namespace {

LYNX_NOINLINE LynxResult preflight_active_decode_erased(
    const LrcPlan*        plan,
    const KernelTable&    kref,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    const uint8_t* const* in_shards,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes,
    uint8_t*              out_glob_helper_mask,
    uint8_t**             out_ws,
    std::size_t*          out_ws_avail) noexcept {
    const std::size_t erased_arr_bytes = static_cast<std::size_t>(erased_count) * sizeof(uint32_t);
    const std::size_t in_arr_bytes     = static_cast<std::size_t>(plan->n) * sizeof(const uint8_t*);
    const std::size_t out_arr_bytes    = static_cast<std::size_t>(erased_count) * sizeof(uint8_t*);
    if (!span_valid(erased_nodes, erased_arr_bytes) ||
        !span_valid(in_shards, in_arr_bytes) ||
        !span_valid(out_recovered, out_arr_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    uint8_t hmask[256];
    const LynxResult pr = plan_repair_active_mask(
        plan, erased_nodes, erased_count, hmask, 256u, out_glob_helper_mask);
    if (pr != LYNX_SUCCESS) {
        return pr;
    }
    if (spans_overlap(workspace, workspace_bytes, plan, sizeof(*plan)) ||
        spans_overlap(workspace, workspace_bytes, &kref, sizeof(kref)) ||
        spans_overlap(workspace, workspace_bytes, erased_nodes, erased_arr_bytes) ||
        spans_overlap(workspace, workspace_bytes, in_shards, in_arr_bytes) ||
        spans_overlap(workspace, workspace_bytes, out_recovered, out_arr_bytes)) {
        return LYNX_OVERLAP;
    }
    for (uint32_t i = 0u; i < erased_count; ++i) {
        if (out_recovered[i] == nullptr || !span_valid(out_recovered[i], shard_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(out_recovered[i], shard_bytes, workspace, workspace_bytes) ||
            spans_overlap(out_recovered[i], shard_bytes, plan, sizeof(*plan)) ||
            spans_overlap(out_recovered[i], shard_bytes, &kref, sizeof(kref)) ||
            spans_overlap(out_recovered[i], shard_bytes, erased_nodes, erased_arr_bytes) ||
            spans_overlap(out_recovered[i], shard_bytes, in_shards, in_arr_bytes) ||
            spans_overlap(out_recovered[i], shard_bytes, out_recovered, out_arr_bytes)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t j = i + 1u; j < erased_count; ++j) {
            if (spans_overlap(out_recovered[i], shard_bytes, out_recovered[j], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }
    bool act_erased[kLrcMaxNodes]{};
    for (uint32_t i = 0u; i < erased_count; ++i) act_erased[erased_nodes[i]] = true;
    for (uint32_t nd = 0u; nd < plan->n; ++nd) {
        if (act_erased[nd]) continue;
        bool needed = false;
        for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
            if (hmask[nd * plan->alpha + ps] != 0u) { needed = true; break; }
        }
        if (in_shards[nd] == nullptr) {
            if (needed) return LYNX_NEED_MORE_DATA;
            continue;
        }
        if (!span_valid(in_shards[nd], shard_bytes)) return LYNX_INVALID_ARGUMENT;
        if (spans_overlap(in_shards[nd], shard_bytes, workspace, workspace_bytes)) return LYNX_OVERLAP;
        for (uint32_t i = 0u; i < erased_count; ++i) {
            if (spans_overlap(out_recovered[i], shard_bytes, in_shards[nd], shard_bytes)) return LYNX_OVERLAP;
        }
    }
    *out_ws = align_up_64(workspace, workspace_bytes, out_ws_avail);
    if (*out_ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
    return LYNX_SUCCESS;
}

LYNX_NOINLINE LynxResult decode_active_multi_alpha(
    const LrcPlan*        plan,
    const KernelTable&    kref,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    uint8_t               glob_helper_mask,
    const uint8_t* const* in_shards,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_avail) noexcept {
    static constexpr std::size_t kHelperPktsBytes = 256u * sizeof(const uint8_t*);
    if (ws == nullptr || ws_avail < kHelperPktsBytes + 8768u) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    auto* const helper_pkts = static_cast<const uint8_t**>(
        std::memmove(ws, ws, kHelperPktsBytes));
    std::memset(helper_pkts, 0, kHelperPktsBytes);
    uint64_t act_erased_bits[4]{};
    for (uint32_t i = 0u; i < erased_count; ++i) {
        const uint32_t nd = erased_nodes[i];
        act_erased_bits[nd >> 6u] |= (uint64_t{1u} << (nd & 63u));
    }
    const std::size_t pkt_bytes = shard_bytes / plan->alpha;
    for (uint32_t nd = 0u; nd < plan->n; ++nd) {
        if (((act_erased_bits[nd >> 6u] >> (nd & 63u)) & 1ULL) != 0ULL || in_shards[nd] == nullptr) {
            continue;
        }
        for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
            helper_pkts[nd * plan->alpha + ps] = in_shards[nd] + static_cast<std::size_t>(ps) * pkt_bytes;
        }
    }
    return repair_active_subpackets_compact(
        plan, kref, erased_nodes, erased_count, glob_helper_mask,
        helper_pkts, out_recovered, shard_bytes,
        ws + kHelperPktsBytes, ws_avail - kHelperPktsBytes);
}

LYNX_NOINLINE LynxResult preflight_lrc_decode_erased_check(
    const LrcPlan*        plan,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    const uint8_t* const* in_shards,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    const lynx_exec_t*    exec,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    bool is_erased[kLrcMaxNodes];
    return preflight_lrc_decode_erased_spans(
        plan, erased_nodes, erased_count, in_shards, out_recovered,
        shard_bytes, exec, workspace, workspace_bytes, is_erased);
}

} // namespace

LynxResult lrc_decode_erased(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    const uint8_t* const* in_shards,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    if (!lrc_plan_valid(plan) || erased_nodes == nullptr ||
        in_shards == nullptr || out_recovered == nullptr || erased_count == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!shard_bytes_valid_for_plan(plan, shard_bytes)) {
        return LYNX_INVALID_SIZE;
    }
    const std::size_t need_ws = lrc_workspace_bytes(plan, LRC_OP_DECODE, shard_bytes);
    if (workspace == nullptr || !span_valid(workspace, workspace_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (workspace_bytes < need_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (is_active_variant(plan->variant) && plan->n * plan->alpha <= 256u) {
        const KernelTable& kref             = resolve_kt(kt);
        uint8_t            glob_helper_mask = 0u;
        uint8_t*           ws               = nullptr;
        std::size_t        ws_avail         = 0u;
        const LynxResult prc = preflight_active_decode_erased(
            plan, kref, erased_nodes, erased_count, in_shards, out_recovered,
            shard_bytes, workspace, workspace_bytes, &glob_helper_mask, &ws, &ws_avail);
        if (prc != LYNX_SUCCESS) {
            return prc;
        }
        if (plan->alpha == 1u) {
            return repair_active_subpackets_compact(
                plan, kref, erased_nodes, erased_count, glob_helper_mask,
                in_shards, out_recovered, shard_bytes, ws, ws_avail);
        }
        return decode_active_multi_alpha(
            plan, kref, erased_nodes, erased_count, glob_helper_mask,
            in_shards, out_recovered, shard_bytes, ws, ws_avail);
    }

    const LynxResult pf_rc = preflight_lrc_decode_erased_check(
        plan, erased_nodes, erased_count, in_shards, out_recovered,
        shard_bytes, nullptr, workspace, workspace_bytes);
    if (pf_rc != LYNX_SUCCESS) {
        return pf_rc;
    }
    if (plan->alpha == 1u) {
        return lrc_repair_subpackets(
            plan, kt, erased_nodes, erased_count, in_shards, out_recovered,
            shard_bytes, workspace, workspace_bytes);
    }
    return LYNX_UNSUPPORTED;
}

namespace {

LYNX_NOINLINE LynxResult prepare_lrc_encode_mt_ctx(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    const lynx_exec_t*    exec,
    void*                 workspace,
    std::size_t           workspace_bytes,
    bool*                 out_use_mt,
    LrcMtEncodeCtx*       out_ctx) noexcept {
    *out_use_mt = false;
    uint32_t workers = 1u;
    const LynxResult erc = lrc_mt_validate_exec(exec, &workers);
    if (erc != LYNX_SUCCESS) {
        return erc;
    }
    if (!lrc_plan_valid(plan) || data_shards == nullptr ||
        local_parities == nullptr || global_parities == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!shard_bytes_valid_for_plan(plan, shard_bytes)) {
        return LYNX_INVALID_SIZE;
    }
    LrcMtGeometry geom{};
    if (!lrc_mt_compute_geometry(plan, LRC_OP_ENCODE, shard_bytes, workers, &geom)) {
        return LYNX_INVALID_SIZE;
    }
    if (!geom.use_mt) {
        return LYNX_SUCCESS;
    }
    if (workspace == nullptr || !span_valid(workspace, workspace_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (workspace_bytes < geom.mt_total_bytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    const KernelTable& kref = resolve_kt(kt);
    const LynxResult pf_rc = preflight_lrc_encode_mt_spans(
        plan, kref, data_shards, local_parities, global_parities,
        shard_bytes, exec, workspace, workspace_bytes);
    if (pf_rc != LYNX_SUCCESS) {
        return pf_rc;
    }
    std::size_t ws_avail = 0u;
    uint8_t* ws = align_up_64(workspace, workspace_bytes, &ws_avail);
    if (ws == nullptr || ws_avail < geom.status_array_bytes + static_cast<std::size_t>(geom.eff_workers) * geom.worker_stride_bytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    LrcMtStatusSlot* slots = lrc_mt_init_status_slots(ws, geom.eff_workers);
    *out_ctx = LrcMtEncodeCtx{
        plan, &kref, data_shards, local_parities, global_parities,
        geom, slots, ws + geom.status_array_bytes, 0u
    };
    *out_use_mt = true;
    return LYNX_SUCCESS;
}

} // namespace

LynxResult lrc_encode_mt(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    const lynx_exec_t*    exec,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    bool use_mt = false;
    LrcMtEncodeCtx ctx{};
    const LynxResult prc = prepare_lrc_encode_mt_ctx(
        plan, kt, data_shards, local_parities, global_parities,
        shard_bytes, exec, workspace, workspace_bytes, &use_mt, &ctx);
    if (prc != LYNX_SUCCESS) {
        return prc;
    }
    if (!use_mt) {
        return lrc_encode(
            plan, kt, data_shards, local_parities, global_parities,
            shard_bytes, workspace, workspace_bytes);
    }
    exec->parallel_for(exec->ctx, ctx.geom.eff_workers, ctx.geom.tile_count, &lrc_mt_encode_task, &ctx);
    if (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    return lrc_mt_reduce_status(ctx.status, ctx.geom.eff_workers);
}

LynxResult lrc_verify_mt(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    const lynx_exec_t*    exec,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    uint32_t workers = 1u;
    const LynxResult erc = lrc_mt_validate_exec(exec, &workers);
    if (erc != LYNX_SUCCESS) {
        return erc;
    }
    if (!lrc_plan_valid(plan) || all_shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!shard_bytes_valid_for_plan(plan, shard_bytes)) {
        return LYNX_INVALID_SIZE;
    }
    LrcMtGeometry geom{};
    if (!lrc_mt_compute_geometry(plan, LRC_OP_VERIFY, shard_bytes, workers, &geom)) {
        return LYNX_INVALID_SIZE;
    }
    if (!geom.use_mt) {
        return lrc_verify(plan, kt, all_shards, shard_bytes, workspace, workspace_bytes);
    }
    if (workspace == nullptr || !span_valid(workspace, workspace_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (workspace_bytes < geom.mt_total_bytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    const std::size_t all_arr_bytes = static_cast<std::size_t>(plan->n) * sizeof(const uint8_t*);
    if (!span_valid(all_shards, all_arr_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    const KernelTable& kref = resolve_kt(kt);
    if (spans_overlap(workspace, workspace_bytes, plan, sizeof(*plan)) ||
        spans_overlap(workspace, workspace_bytes, &kref, sizeof(kref)) ||
        spans_overlap(workspace, workspace_bytes, exec, sizeof(*exec)) ||
        spans_overlap(workspace, workspace_bytes, all_shards, all_arr_bytes)) {
        return LYNX_OVERLAP;
    }
    for (uint32_t i = 0u; i < plan->n; ++i) {
        if (all_shards[i] == nullptr || !span_valid(all_shards[i], shard_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(all_shards[i], shard_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
    }

    std::size_t ws_avail = 0u;
    uint8_t* ws = align_up_64(workspace, workspace_bytes, &ws_avail);
    if (ws == nullptr || ws_avail < geom.status_array_bytes + static_cast<std::size_t>(geom.eff_workers) * geom.worker_stride_bytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    LrcMtStatusSlot* slots = lrc_mt_init_status_slots(ws, geom.eff_workers);
    LrcMtVerifyCtx ctx{
        plan, &kref, all_shards, geom, slots, ws + geom.status_array_bytes, 0u
    };
    exec->parallel_for(exec->ctx, geom.eff_workers, geom.tile_count, &lrc_mt_verify_task, &ctx);
    if (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    return lrc_mt_reduce_status(slots, geom.eff_workers);
}

namespace {

LYNX_NOINLINE LynxResult lrc_repair_subpackets_mt_run(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    const lynx_exec_t*    exec,
    const LrcMtGeometry&  geom,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    if (workspace == nullptr || !span_valid(workspace, workspace_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (workspace_bytes < geom.mt_total_bytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    const KernelTable& kref = resolve_kt(kt);
    auto check_mt_exec_disjoint = [&]() noexcept -> LynxResult {
        if (spans_overlap(workspace, workspace_bytes, exec, sizeof(*exec))) {
            return LYNX_OVERLAP;
        }
        const std::size_t out_arr_bytes = static_cast<std::size_t>(erased_count) * sizeof(uint8_t*);
        if (!span_valid(out_recovered, out_arr_bytes)) {
            return LYNX_INVALID_ARGUMENT;
        }
        for (uint32_t i = 0u; i < erased_count; ++i) {
            if (out_recovered[i] != nullptr && span_valid(out_recovered[i], shard_bytes) &&
                spans_overlap(out_recovered[i], shard_bytes, exec, sizeof(*exec))) {
                return LYNX_OVERLAP;
            }
        }
        return LYNX_SUCCESS;
    };

    if (is_active_variant(plan->variant)) {
        /* Supported active variants (LRC300/LRC301) enforce alpha==1 and n<=256 (total_slots <= 256). Unwind rp before parallel_for! */
        uint8_t     active_hmask[kLrcMaxNodes]{};
        uint8_t     glob_helper_mask = 0u;
        uint8_t*    ws               = nullptr;
        std::size_t ws_avail         = 0u;
        const LynxResult pr = ([&]() LYNX_NOINLINE -> LynxResult {
            LrcRepairPlan rp;
            const LynxResult r0 = preflight_lrc_repair_subpackets_spans(
                plan, kref, erased_nodes, erased_count, helper_packets, out_recovered,
                shard_bytes, workspace, workspace_bytes, &rp, &glob_helper_mask, &ws, &ws_avail);
            if (r0 != LYNX_SUCCESS) {
                return r0;
            }
            const LynxResult r1 = check_mt_exec_disjoint();
            if (r1 != LYNX_SUCCESS) {
                return r1;
            }
            const uint32_t total_slots = plan->n * plan->alpha;
            std::memcpy(active_hmask, rp.helper_mask, total_slots);
            return LYNX_SUCCESS;
        })();
        if (pr != LYNX_SUCCESS) {
            return pr;
        }
        if (ws_avail < geom.status_array_bytes + static_cast<std::size_t>(geom.eff_workers) * geom.worker_stride_bytes) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
        LrcMtStatusSlot* slots = lrc_mt_init_status_slots(ws, geom.eff_workers);
        LrcMtRepairCtx ctx{
            plan, &kref, nullptr, active_hmask, erased_nodes, erased_count, glob_helper_mask,
            helper_packets, out_recovered, geom, slots, ws + geom.status_array_bytes, 0u
        };
        exec->parallel_for(exec->ctx, geom.eff_workers, geom.tile_count, &lrc_mt_repair_active_task, &ctx);
        if (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
        return lrc_mt_reduce_status(slots, geom.eff_workers);
    }

    return LYNX_UNSUPPORTED;
}

} // namespace

LynxResult lrc_repair_subpackets_mt(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    const lynx_exec_t*    exec,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    uint32_t workers = 1u;
    const LynxResult erc = lrc_mt_validate_exec(exec, &workers);
    if (erc != LYNX_SUCCESS) {
        return erc;
    }
    if (!lrc_plan_valid(plan) || erased_nodes == nullptr ||
        helper_packets == nullptr || out_recovered == nullptr || erased_count == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!shard_bytes_valid_for_plan(plan, shard_bytes)) {
        return LYNX_INVALID_SIZE;
    }
    LrcMtGeometry geom{};
    if (!lrc_mt_compute_geometry(plan, LRC_OP_REPAIR_SUBPKT, shard_bytes, workers, &geom)) {
        return LYNX_INVALID_SIZE;
    }
    if (!geom.use_mt) {
        return lrc_repair_subpackets(
            plan, kt, erased_nodes, erased_count, helper_packets, out_recovered,
            shard_bytes, workspace, workspace_bytes);
    }
    return lrc_repair_subpackets_mt_run(
        plan, kt, erased_nodes, erased_count, helper_packets, out_recovered,
        shard_bytes, exec, geom, workspace, workspace_bytes);
}

LynxResult lrc_decode_erased_mt(
    const LrcPlan*        plan,
    const KernelTable*    kt,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    const uint8_t* const* in_shards,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    const lynx_exec_t*    exec,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    uint32_t workers = 1u;
    const LynxResult erc = lrc_mt_validate_exec(exec, &workers);
    if (erc != LYNX_SUCCESS) {
        return erc;
    }
    if (workers <= 1u) {
        return lrc_decode_erased(
            plan, kt, erased_nodes, erased_count, in_shards, out_recovered,
            shard_bytes, workspace, workspace_bytes);
    }
    if (!lrc_plan_valid(plan) || erased_nodes == nullptr ||
        in_shards == nullptr || out_recovered == nullptr || erased_count == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!shard_bytes_valid_for_plan(plan, shard_bytes)) {
        return LYNX_INVALID_SIZE;
    }
    const std::size_t need_ws = lrc_workspace_bytes_mt(plan, LRC_OP_DECODE, shard_bytes, workers);
    if (workspace == nullptr || !span_valid(workspace, workspace_bytes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (workspace_bytes < need_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    const LynxResult pf_rc = preflight_lrc_decode_erased_check(
        plan, erased_nodes, erased_count, in_shards, out_recovered,
        shard_bytes, exec, workspace, workspace_bytes);
    if (pf_rc != LYNX_SUCCESS) {
        return pf_rc;
    }
    if (plan->alpha == 1u) {
        return lrc_repair_subpackets_mt(
            plan, kt, erased_nodes, erased_count, in_shards, out_recovered,
            shard_bytes, exec, workspace, workspace_bytes);
    }
    return LYNX_UNSUPPORTED;
}

LynxResult lrc_measure_write_histogram(
    const LrcPlan* plan,
    bool           paired_2b_sectors,
    uint32_t       out_hist[32],
    uint32_t*      out_max_writes) noexcept {
    (void)paired_2b_sectors;
    if (!lrc_plan_valid(plan) || out_hist == nullptr ||
        !span_valid(out_hist, 32u * sizeof(uint32_t))) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (spans_overlap(out_hist, 32u * sizeof(uint32_t), plan, sizeof(*plan))) {
        return LYNX_OVERLAP;
    }
    if (out_max_writes != nullptr) {
        if (!span_valid(out_max_writes, sizeof(*out_max_writes))) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (spans_overlap(out_max_writes, sizeof(*out_max_writes), plan, sizeof(*plan)) ||
            spans_overlap(out_max_writes, sizeof(*out_max_writes), out_hist, 32u * sizeof(uint32_t))) {
            return LYNX_OVERLAP;
        }
    }

    uint32_t hist[32]{};
    uint32_t max_w = 0u;
    for (uint32_t d = 0u; d < plan->k; ++d) {
        uint32_t w = 2u; /* data + its local XOR */
        for (uint32_t j = 0u; j < plan->r; ++j) {
            const uint32_t c = (plan->base_field_bits == 8u) ? plan->c8[j][d] : plan->c16[j][d];
            if (c != 0u) {
                ++w;
            }
        }
        if (w < 32u) {
            hist[w] += plan->alpha;
        }
        if (w > max_w) {
            max_w = w;
        }
    }
    std::memcpy(out_hist, hist, sizeof(hist));
    if (out_max_writes != nullptr) {
        *out_max_writes = max_w;
    }
    return LYNX_SUCCESS;
}

} // namespace lrc
} // namespace lynx_internal
