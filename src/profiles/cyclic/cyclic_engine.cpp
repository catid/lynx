// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Track C1..C2 Unified Cyclic (201, 202, 211..213) & Flat Transposed-Parity
// (230) Engine: 7-ISA A1 KernelTable Dispatch + A2 4 KiB I/O Coalescer +
// A3 Verify-Then-Commit (VTC) Full-Stripe & Leaf Integrity Engine.
//
// Strictly BASELINE TU (literal 0 SIMD, 0 .init_array, 0 COMDAT/weak FUNC,
// 0 hidden heap allocations). All bulk GF(2^8), GF(2^16), and XOR math routes
// through frozen A1 KernelTable via cyclic_simd_{dft,f2,t16}.cpp.

#ifndef LYNX_ENFORCE_BASELINE_TU
#  define LYNX_ENFORCE_BASELINE_TU 1
#endif

#include "cyclic_simd_internal.hpp"

#include <limits.h>
#include <string.h>

namespace lynx {
namespace cyclic {
namespace detail {

bool checked_add_sz(size_t a, size_t b, size_t* out) noexcept {
    if (a > SIZE_MAX - b) {
        return false;
    }
    *out = a + b;
    return true;
}

bool checked_mul_sz(size_t a, size_t b, size_t* out) noexcept {
    if (a != 0u && b > SIZE_MAX / a) {
        return false;
    }
    *out = a * b;
    return true;
}

bool checked_align64_sz(size_t n, size_t* out) noexcept {
    if (n > SIZE_MAX - 63u) {
        return false;
    }
    *out = (n + 63u) & ~size_t{63u};
    return true;
}

bool addr_span_valid(const void* ptr, size_t bytes) noexcept {
    if (bytes == 0u) {
        return true;
    }
    if (ptr == nullptr) {
        return false;
    }
    const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
    if (static_cast<uint64_t>(bytes) > static_cast<uint64_t>(UINTPTR_MAX)) {
        return false;
    }
    return static_cast<uintptr_t>(bytes) <= (UINTPTR_MAX - base);
}

} // namespace detail

namespace {

bool is_aligned64(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) % kCyclicEngineAlignment) == 0u;
}

bool is_dft_profile(LynxProfile p) noexcept {
    return p == LYNX_PROFILE_CYCLIC_DFT_G3 || p == LYNX_PROFILE_CYCLIC_DFT_G4;
}

bool is_f2_profile(LynxProfile p) noexcept {
    return p == LYNX_PROFILE_CYCLIC_F2_255 ||
           p == LYNX_PROFILE_CYCLIC_F2_257 ||
           p == LYNX_PROFILE_CYCLIC_F2_4369;
}

bool is_t16_profile(LynxProfile p) noexcept {
    return p == LYNX_PROFILE_TRANSPOSE_FLAT_T16;
}

bool plan_valid(const CyclicEnginePlan& plan) noexcept {
    if (plan.magic != kCyclicEngineMagic || plan.kt == nullptr) {
        return false;
    }
    if (plan.r == 0u || plan.r > kMaxParity ||
        plan.n == 0u || plan.n > kMaxNodes ||
        plan.r >= plan.n || plan.k != (plan.n - plan.r) ||
        plan.alpha == 0u) {
        return false;
    }
    return is_dft_profile(plan.profile) || is_f2_profile(plan.profile) || is_t16_profile(plan.profile);
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (a > UINT64_MAX - b) {
        return false;
    }
    *out = a + b;
    return true;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (a != 0u && b > UINT64_MAX / a) {
        return false;
    }
    *out = a * b;
    return true;
}

// C++20 P0593R6 [cstring.syn] implicit-lifetime array activation in caller
// workspace without `#include <new>` placement `::new[]` (which emits weak
// COMDAT `_ZnamPv` under GCC/Clang `-O0`, failing strict ELF COMDAT audits).
lynx_range_t* start_range_array(void* p, size_t count) noexcept {
    return static_cast<lynx_range_t*>(memmove(p, p, count * sizeof(lynx_range_t)));
}

DftHelperReadPlan* start_dft_helper_array(void* p, size_t count) noexcept {
    return static_cast<DftHelperReadPlan*>(memmove(p, p, count * sizeof(DftHelperReadPlan)));
}

DftExtent* start_dft_extent_array(void* p, size_t count) noexcept {
    return static_cast<DftExtent*>(memmove(p, p, count * sizeof(DftExtent)));
}

const uint8_t** start_u8_ptr_array(void* p, size_t count) noexcept {
    return static_cast<const uint8_t**>(memmove(p, p, count * sizeof(const uint8_t*)));
}

size_t* start_size_array(void* p, size_t count) noexcept {
    return static_cast<size_t*>(memmove(p, p, count * sizeof(size_t)));
}

bool exact_range_less(const lynx_range_t* exact, size_t a, size_t b) noexcept {
    if (exact[a].node != exact[b].node) {
        return exact[a].node < exact[b].node;
    }
    return exact[a].off < exact[b].off;
}

void exact_heap_sift_down(const lynx_range_t* exact, size_t* idx, size_t start, size_t count) noexcept {
    size_t root = start;
    for (;;) {
        const size_t left = root * 2u + 1u;
        if (left >= count) {
            break;
        }
        size_t largest = root;
        if (exact_range_less(exact, idx[largest], idx[left])) {
            largest = left;
        }
        const size_t right = left + 1u;
        if (right < count && exact_range_less(exact, idx[largest], idx[right])) {
            largest = right;
        }
        if (largest == root) {
            break;
        }
        const size_t tmp = idx[root];
        idx[root] = idx[largest];
        idx[largest] = tmp;
        root = largest;
    }
}

// Verify every exact[e] is on a non-target node and no two exact[] ranges on the
// same node duplicate or overlap. O(E) fast-path when already sorted; O(E log E)
// non-template heapsort fallback reusing caller's workspace `order_buf[exact_count]`.
bool exact_ranges_disjoint_and_nontarget(const lynx_range_t* exact,
                                         size_t              exact_count,
                                         const uint8_t*      is_target,
                                         size_t*             order_buf) noexcept {
    bool sorted_disjoint = true;
    for (size_t e = 0u; e < exact_count; ++e) {
        if (is_target[exact[e].node] != 0u) {
            return false;
        }
        if (e > 0u && sorted_disjoint) {
            const lynx_range_t& prev = exact[e - 1u];
            const lynx_range_t& cur  = exact[e];
            if (prev.node > cur.node ||
                (prev.node == cur.node && prev.off + prev.len > cur.off)) {
                sorted_disjoint = false;
            }
        }
    }
    if (sorted_disjoint) {
        return true;
    }
    for (size_t e = 0u; e < exact_count; ++e) {
        order_buf[e] = e;
    }
    for (size_t i = exact_count / 2u; i > 0u; --i) {
        exact_heap_sift_down(exact, order_buf, i - 1u, exact_count);
    }
    for (size_t end = exact_count; end > 1u; --end) {
        const size_t tmp = order_buf[0];
        order_buf[0] = order_buf[end - 1u];
        order_buf[end - 1u] = tmp;
        exact_heap_sift_down(exact, order_buf, 0u, end - 1u);
    }
    for (size_t i = 1u; i < exact_count; ++i) {
        const lynx_range_t& prev = exact[order_buf[i - 1u]];
        const lynx_range_t& cur  = exact[order_buf[i]];
        if (prev.node == cur.node && prev.off + prev.len > cur.off) {
            return false;
        }
    }
    return true;
}

LynxResult check_engine_shard_bytes(const CyclicEnginePlan& plan,
                                    size_t                  shard_bytes,
                                    size_t*                 out_subpacket_bytes) noexcept {
    if (shard_bytes == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (plan.bound_shard_bytes != 0u &&
        static_cast<uint64_t>(shard_bytes) != plan.bound_shard_bytes) {
        return LYNX_INVALID_SIZE;
    }
    if ((shard_bytes % plan.alpha) != 0u) {
        return LYNX_INVALID_SIZE;
    }
    const size_t sub_bytes = shard_bytes / plan.alpha;
    if (sub_bytes == 0u) {
        return LYNX_INVALID_SIZE;
    }
    if (is_t16_profile(plan.profile)) {
        if (sub_bytes < kT16SymbolBytes || (sub_bytes % kT16SymbolBytes) != 0u) {
            return LYNX_INVALID_SIZE;
        }
    }
    *out_subpacket_bytes = sub_bytes;
    return LYNX_SUCCESS;
}

bool f2_supports_sub_k_single_repair(const F2Plan& plan) noexcept {
    return (plan.p == 255u) ? (plan.r >= 16u) : (plan.r >= 2u);
}

void sort_u32_small(uint32_t* arr, uint32_t count) noexcept {
    for (uint32_t i = 1u; i < count; ++i) {
        const uint32_t v = arr[i];
        uint32_t j = i;
        while (j > 0u && arr[j - 1u] > v) {
            arr[j] = arr[j - 1u];
            --j;
        }
        arr[j] = v;
    }
}

void set_mask_bit(lynx_mask_t& mask, uint32_t node) noexcept {
    mask.words[node >> 6u] |= (uint64_t{1u} << (node & 63u));
}

LynxResult validate_distinct_targets(const CyclicEnginePlan& plan,
                                     const uint32_t*         targets,
                                     uint32_t                target_count,
                                     uint32_t*               out_local,
                                     uint8_t*                out_is_target) noexcept {
    if (targets == nullptr || target_count == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (target_count > plan.r || target_count > kMaxParity) {
        return LYNX_UNCORRECTABLE;
    }
    if (!detail::addr_span_valid(targets, static_cast<size_t>(target_count) * sizeof(uint32_t))) {
        return LYNX_OVERFLOW;
    }
    memset(out_is_target, 0, plan.n);
    for (uint32_t i = 0u; i < target_count; ++i) {
        const uint32_t t = targets[i];
        if (t >= plan.n) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (out_is_target[t] != 0u) {
            return LYNX_DUPLICATE;
        }
        out_is_target[t] = 1u;
        out_local[i] = t;
    }
    return LYNX_SUCCESS;
}

LynxResult validate_leaf_auth_header(const lynx_integrity_t* auth,
                                     uint32_t                target_count) noexcept {
    if (auth == nullptr) {
        return LYNX_SUCCESS;
    }
    if (!detail::addr_span_valid(auth, sizeof(lynx_integrity_t))) {
        return LYNX_OVERFLOW;
    }
    if (auth->struct_size != sizeof(lynx_integrity_t)) {
        return LYNX_ABI_MISMATCH;
    }
    if (auth->scheme != LYNX_LEAF_SHA256) {
        return LYNX_AUTH_REQUIRED;
    }
    if ((auth->leaves == nullptr) != (auth->leaf_count == 0u)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (auth->leaves == nullptr || auth->leaf_count != static_cast<size_t>(target_count)) {
        return LYNX_INVALID_ARGUMENT;
    }
    size_t leaves_bytes = 0u;
    if (!detail::checked_mul_sz(auth->leaf_count, sizeof(lynx_leaf_t), &leaves_bytes) ||
        !detail::addr_span_valid(auth->leaves, leaves_bytes)) {
        return LYNX_OVERFLOW;
    }
    return LYNX_SUCCESS;
}

size_t backend_encode_ws_bytes(const CyclicEnginePlan& plan) noexcept {
    if (is_dft_profile(plan.profile)) return detail::dft_simd_encode_ws_bytes(plan.impl.dft);
    if (is_f2_profile(plan.profile))  return detail::f2_simd_encode_ws_bytes(plan.impl.f2);
    return detail::t16_simd_encode_ws_bytes();
}

size_t backend_verify_ws_bytes(const CyclicEnginePlan& plan) noexcept {
    if (is_dft_profile(plan.profile)) return detail::dft_simd_verify_ws_bytes(plan.impl.dft);
    if (is_f2_profile(plan.profile))  return detail::f2_simd_verify_ws_bytes(plan.impl.f2);
    return detail::t16_simd_verify_ws_bytes();
}

size_t backend_repair_ws_bytes(const CyclicEnginePlan& plan) noexcept {
    if (is_dft_profile(plan.profile)) return detail::dft_simd_repair_ws_bytes(plan.impl.dft);
    if (is_f2_profile(plan.profile))  return detail::f2_simd_repair_ws_bytes(plan.impl.f2);
    return detail::t16_simd_repair_ws_bytes();
}

size_t backend_decode_ws_bytes(const CyclicEnginePlan& plan) noexcept {
    if (is_dft_profile(plan.profile)) return detail::dft_simd_decode_ws_bytes(plan.impl.dft);
    if (is_f2_profile(plan.profile))  return detail::f2_simd_decode_ws_bytes(plan.impl.f2);
    return detail::t16_simd_decode_ws_bytes();
}

size_t max_logical_extents_for_repair(const CyclicEnginePlan& plan,
                                      uint32_t                target_count) noexcept {
    const size_t full_cnt = static_cast<size_t>(plan.n - target_count);
    size_t sub_cnt = full_cnt;
    if (target_count == 1u) {
        if (is_dft_profile(plan.profile)) {
            sub_cnt = dft_single_repair_max_extents(plan.impl.dft);
        } else if (plan.profile == LYNX_PROFILE_CYCLIC_F2_255) {
            sub_cnt = static_cast<size_t>(plan.n - 1u) * 9u;
        } else if (plan.profile == LYNX_PROFILE_CYCLIC_F2_257) {
            sub_cnt = static_cast<size_t>(plan.n - 1u) * 128u;
        } else if (plan.profile == LYNX_PROFILE_CYCLIC_F2_4369) {
            // Opposite-parity helpers have <= 2049 runs; same-parity helpers have 1 run.
            const size_t opp = static_cast<size_t>((plan.n + 1u) / 2u);
            const size_t same = static_cast<size_t>(plan.n / 2u);
            sub_cnt = opp * 2049u + same;
        } else if (is_t16_profile(plan.profile)) {
            sub_cnt = 79u;
        }
    } else if (target_count == 2u && is_t16_profile(plan.profile)) {
        // Cross-group: 8 peers * 1 + 70 foreign * <= 2 = 148; Same-group: <= 78 * 1.
        sub_cnt = 148u;
    } else if (target_count >= 3u && target_count <= 8u && is_t16_profile(plan.profile)) {
        // Y3 distinct-group repair: 4e peers * 1 + (80 - 5e) foreign * <= e runs.
        sub_cnt = static_cast<size_t>(4u * target_count + (80u - 5u * target_count) * target_count);
    }
    return (sub_cnt > full_cnt) ? sub_cnt : full_cnt;
}

bool t16_targets_distinct_groups(const uint32_t* targets_local,
                                 uint32_t        target_count,
                                 uint16_t*       out_g_mask) noexcept {
    if (target_count < 3u || target_count > 8u) {
        if (out_g_mask != nullptr) *out_g_mask = 0u;
        return false;
    }
    uint16_t mask = 0u;
    for (uint32_t i = 0u; i < target_count; ++i) {
        const uint16_t bit = static_cast<uint16_t>(uint16_t{1u} << t16_ext_group(targets_local[i]));
        if ((mask & bit) != 0u) {
            if (out_g_mask != nullptr) *out_g_mask = 0u;
            return false;
        }
        mask = static_cast<uint16_t>(mask | bit);
    }
    if (out_g_mask != nullptr) {
        *out_g_mask = mask;
    }
    return true;
}

// Compute exact plane mask [0..15] required from every external helper `ext` for
// 230 Flat T16 same-group 2-node repair (exact 970 planes = 60.625S, matching
// t16_repair_two_same_group_planes_simd bit-for-bit).
void build_t16_same_group_plane_masks(uint32_t target1_ext,
                                      uint32_t target2_ext,
                                      uint16_t out_masks[kT16N]) noexcept {
    memset(out_masks, 0, kT16N * sizeof(uint16_t));
    const uint32_t fa = t16_ext_to_alg(target1_ext);
    const uint32_t fb = t16_ext_to_alg(target2_ext);
    const uint32_t g = fa % kT16Alpha;

    uint8_t in_T[16];
    memset(in_T, 0, sizeof(in_T));
    if (g > 2u) {
        in_T[0] = 1u; in_T[1] = 1u; in_T[2] = 1u;
    } else {
        in_T[13] = 1u; in_T[14] = 1u; in_T[15] = 1u;
    }

    uint32_t Q_list[13];
    uint32_t q_cnt = 0u;
    for (uint32_t pl = 0u; pl < 16u; ++pl) {
        if (in_T[pl] == 0u) {
            Q_list[q_cnt++] = pl;
        }
    }
    uint32_t h_keep = 0u;
    for (uint32_t i = 0u; i < 13u; ++i) {
        if (Q_list[i] != g) {
            h_keep = Q_list[i];
            break;
        }
    }

    uint8_t in_EQ[kT16N];
    memset(in_EQ, 0, sizeof(in_EQ));
    in_EQ[fa] = 1u;
    in_EQ[fb] = 1u;
    for (uint32_t i = 0u; i < 13u; ++i) {
        if (Q_list[i] != g && Q_list[i] != h_keep) {
            in_EQ[Q_list[i]] = 1u;
        }
    }

    const uint32_t diff_ab = fa ^ fb;
    const uint32_t bits3[3] = {16u, 32u, 64u};
    uint32_t rem_bit = 0u;
    for (uint32_t i = 0u; i < 3u; ++i) {
        if ((diff_ab & bits3[i]) != 0u) {
            rem_bit = bits3[i];
            break;
        }
    }
    uint32_t j_bit = 0u;
    uint32_t k_bit = 0u;
    for (uint32_t i = 0u; i < 3u; ++i) {
        if (bits3[i] != rem_bit) {
            if (j_bit == 0u) j_bit = bits3[i];
            else             k_bit = bits3[i];
        }
    }

    uint8_t is_omit_T[kT16N];
    memset(is_omit_T, 0, sizeof(is_omit_T));
    is_omit_T[fa] = 1u;
    is_omit_T[fb] = 1u;
    for (uint32_t r_grp = 0u; r_grp < 16u; ++r_grp) {
        if (r_grp != g) {
            is_omit_T[r_grp] = 1u;
            is_omit_T[r_grp ^ j_bit] = 1u;
            is_omit_T[r_grp ^ k_bit] = 1u;
        }
    }

    for (uint32_t c = 0u; c < kT16N; ++c) {
        const uint32_t ext = t16_alg_to_ext(c);
        uint16_t m = 0u;
        for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
            const bool need = (in_T[pl] != 0u) ? (is_omit_T[c] == 0u) : (in_EQ[c] == 0u);
            if (need) {
                m = static_cast<uint16_t>(m | (uint16_t{1u} << pl));
            }
        }
        out_masks[ext] = m;
    }
}

void emit_contiguous_bitmask_ranges(uint32_t      node,
                                    uint16_t      plane_mask,
                                    size_t        subpacket_bytes,
                                    lynx_range_t* out_ranges,
                                    size_t*       io_count) noexcept {
    uint32_t pl = 0u;
    while (pl < kT16Alpha) {
        if (((plane_mask >> pl) & 1u) == 0u) {
            ++pl;
            continue;
        }
        const uint32_t start = pl;
        while (pl < kT16Alpha && ((plane_mask >> pl) & 1u) != 0u) {
            ++pl;
        }
        lynx_range_t r{};
        r.node = node;
        r.role = LYNX_STORED;
        r.off  = static_cast<uint64_t>(start) * static_cast<uint64_t>(subpacket_bytes);
        r.len  = static_cast<uint64_t>(pl - start) * static_cast<uint64_t>(subpacket_bytes);
        out_ranges[(*io_count)++] = r;
    }
}

// Compute exact workspace layout offsets for cyclic_engine_plan_repair().
struct PlanRepairWsLayout {
    size_t ranges_off;
    size_t dft_helpers_off;
    size_t dft_extents_off;
    size_t coal_scratch_off;
    size_t coal_scratch_bytes;
    size_t max_raw_ranges;
    size_t dft_max_extents;
    size_t total_bytes;
};

LynxResult compute_plan_repair_ws_layout(const CyclicEnginePlan&        plan,
                                         size_t                         shard_bytes,
                                         const CyclicRepairPlanRequest* req,
                                         PlanRepairWsLayout*            out) noexcept {
    size_t sub_bytes = 0u;
    const LynxResult sz_rc = check_engine_shard_bytes(plan, shard_bytes, &sub_bytes);
    if (sz_rc != LYNX_SUCCESS) {
        return sz_rc;
    }
    if (req != nullptr) {
        if (!detail::addr_span_valid(req, sizeof(*req))) {
            return LYNX_OVERFLOW;
        }
        if (req->limits != nullptr) {
            if (!detail::addr_span_valid(req->limits, sizeof(lynx_io_limits_t))) {
                return LYNX_OVERFLOW;
            }
            if (req->limits->struct_size != sizeof(lynx_io_limits_t)) {
                return LYNX_ABI_MISMATCH;
            }
        }
    }
    const uint32_t tc = (req != nullptr && req->target_count > 0u) ? req->target_count : 1u;
    if (tc > plan.r) {
        return LYNX_UNCORRECTABLE;
    }

    const size_t max_raw = max_logical_extents_for_repair(plan, tc);
    const size_t resident_cnt = (req != nullptr && req->limits != nullptr)
                                    ? req->limits->resident_count
                                    : 0u;
    const size_t region_cnt = (req != nullptr && req->limits != nullptr)
                                  ? req->limits->region_count
                                  : 0u;

    // Overflow-safe additive split bound when caller sets global or per-region max_transfer.
    // Matches coalescer's aligned-down effective transfer chunk `(eff_mt / eff_align) * eff_align`
    // while keeping `max_splits == 0` (+0 B) on canonical default plans (no max_transfer set)!
    size_t max_splits = 0u;
    if (req != nullptr && req->limits != nullptr) {
        const uint64_t base_align = (req->limits->policy == LYNX_IO_EXACT)
                                        ? UINT64_C(1)
                                        : ((req->limits->sector_bytes > 0u)
                                               ? static_cast<uint64_t>(req->limits->sector_bytes)
                                               : static_cast<uint64_t>(lynx_internal::io::kDefaultSectorBytes));
        const uint64_t global_mt = req->limits->max_transfer;
        uint64_t max_align = base_align;
        uint64_t min_eff_chunk = 0u;
        auto consider_limit = [&](uint64_t mt, uint64_t align) noexcept {
            if (mt == 0u || align == 0u) {
                return;
            }
            const uint64_t chunk = (mt / align) * align;
            if (chunk > 0u && (min_eff_chunk == 0u || chunk < min_eff_chunk)) {
                min_eff_chunk = chunk;
            }
        };
        if (region_cnt == 0u || req->limits->regions == nullptr) {
            consider_limit(global_mt, base_align);
        } else {
            size_t reg_arr_bytes = 0u;
            if (!detail::checked_mul_sz(region_cnt, sizeof(lynx_region_t), &reg_arr_bytes) ||
                !detail::addr_span_valid(req->limits->regions, reg_arr_bytes)) {
                return LYNX_OVERFLOW;
            }
            // Also consider global_mt at base_align in case any node falls outside listed regions.
            consider_limit(global_mt, base_align);
            for (size_t ri = 0u; ri < region_cnt; ++ri) {
                const lynx_region_t& rg = req->limits->regions[ri];
                const uint64_t eff_align = (rg.offset_align > base_align)
                                               ? rg.offset_align
                                               : base_align;
                if (eff_align > max_align) {
                    max_align = eff_align;
                }
                uint64_t eff_mt = global_mt;
                if (rg.max_transfer > 0u) {
                    eff_mt = (eff_mt == 0u || rg.max_transfer < eff_mt)
                                 ? rg.max_transfer
                                 : eff_mt;
                }
                consider_limit(eff_mt, eff_align);
            }
        }
        if (min_eff_chunk > 0u) {
            const uint64_t sb64 = static_cast<uint64_t>(shard_bytes);
            const uint64_t rem = sb64 % max_align;
            const uint64_t pad = (rem == 0u) ? 0u : (max_align - rem);
            uint64_t sb_aligned = 0u;
            if (!checked_add_u64(sb64, pad, &sb_aligned)) {
                sb_aligned = UINT64_MAX - (UINT64_MAX % max_align);
            }
            const uint64_t per_shard = (sb_aligned == 0u) ? 1u : (1u + (sb_aligned - 1u) / min_eff_chunk);
            uint64_t n_splits = 0u;
            uint64_t est = 0u;
            if (!checked_mul_u64(per_shard, static_cast<uint64_t>(plan.n), &n_splits) ||
                !checked_add_u64(static_cast<uint64_t>(max_raw), static_cast<uint64_t>(resident_cnt), &est) ||
                !checked_add_u64(est, static_cast<uint64_t>(region_cnt), &est) ||
                !checked_add_u64(est, n_splits, &est) ||
                est > static_cast<uint64_t>(SIZE_MAX)) {
                return LYNX_OVERFLOW;
            }
            max_splits = static_cast<size_t>(est);
        }
    }

    const size_t coal_bytes = lynx_internal::io::coalesce_scratch_bytes(
        max_raw, resident_cnt, region_cnt, max_splits);
    if (coal_bytes == SIZE_MAX) {
        return LYNX_OVERFLOW;
    }

    size_t ranges_bytes = 0u;
    size_t ranges_aligned = 0u;
    if (!detail::checked_mul_sz(max_raw, sizeof(lynx_range_t), &ranges_bytes) ||
        !detail::checked_align64_sz(ranges_bytes, &ranges_aligned)) {
        return LYNX_OVERFLOW;
    }

    size_t dft_helpers_aligned = 0u;
    size_t dft_extents_aligned = 0u;
    size_t dft_max_ext = 0u;
    if (is_dft_profile(plan.profile)) {
        dft_max_ext = dft_single_repair_max_extents(plan.impl.dft);
        size_t h_bytes = 0u;
        size_t e_bytes = 0u;
        if (!detail::checked_mul_sz(static_cast<size_t>(plan.n), sizeof(DftHelperReadPlan), &h_bytes) ||
            !detail::checked_align64_sz(h_bytes, &dft_helpers_aligned) ||
            !detail::checked_mul_sz(dft_max_ext, sizeof(DftExtent), &e_bytes) ||
            !detail::checked_align64_sz(e_bytes, &dft_extents_aligned)) {
            return LYNX_OVERFLOW;
        }
    }

    size_t off = 0u;
    PlanRepairWsLayout lay{};
    lay.ranges_off = off;
    if (!detail::checked_add_sz(off, ranges_aligned, &off)) return LYNX_OVERFLOW;
    lay.dft_helpers_off = off;
    if (!detail::checked_add_sz(off, dft_helpers_aligned, &off)) return LYNX_OVERFLOW;
    lay.dft_extents_off = off;
    if (!detail::checked_add_sz(off, dft_extents_aligned, &off)) return LYNX_OVERFLOW;
    lay.coal_scratch_off = off;
    if (!detail::checked_add_sz(off, coal_bytes, &off)) return LYNX_OVERFLOW;

    lay.coal_scratch_bytes = coal_bytes;
    lay.max_raw_ranges     = max_raw;
    lay.dft_max_extents    = dft_max_ext;
    lay.total_bytes        = off;
    *out = lay;
    return LYNX_SUCCESS;
}

// Atomic A3 leaf VTC commit helper for 1..R target shards.
// Kept noinline so its [kMaxParity] hash buffers do not stack onto callers in Clang -O2!
LYNX_NOINLINE LynxResult commit_repaired_targets(const CyclicEnginePlan& plan,
                                   const uint32_t*         targets,
                                   uint32_t                target_count,
                                   uint8_t* const*         staged_targets,
                                   uint8_t* const*         caller_target_outs,
                                   size_t                  shard_bytes,
                                   const lynx_integrity_t* auth) noexcept {
    if (auth == nullptr) {
        for (uint32_t i = 0u; i < target_count; ++i) {
            if (caller_target_outs[i] != staged_targets[i]) {
                memcpy(caller_target_outs[i], staged_targets[i], shard_bytes);
            }
        }
        return LYNX_SUCCESS;
    }

    // Sort targets into strict canonical ascending node order required by verify_and_commit_leaves().
    uint32_t order[kMaxParity];
    for (uint32_t i = 0u; i < target_count; ++i) {
        order[i] = i;
    }
    for (uint32_t i = 1u; i < target_count; ++i) {
        const uint32_t idx = order[i];
        const uint32_t node = targets[idx];
        uint32_t j = i;
        while (j > 0u && targets[order[j - 1u]] > node) {
            order[j] = order[j - 1u];
            --j;
        }
        order[j] = idx;
    }

    lynx_range_t ranges[kMaxParity];
    lynx_ro_t    staged_ro[kMaxParity];
    lynx_rw_t    caller_rw[kMaxParity];
    for (uint32_t i = 0u; i < target_count; ++i) {
        const uint32_t orig = order[i];
        ranges[i].node = targets[orig];
        ranges[i].role = LYNX_STORED;
        ranges[i].off  = 0u;
        ranges[i].len  = static_cast<uint64_t>(shard_bytes);
        staged_ro[i].data  = staged_targets[orig];
        staged_ro[i].bytes = shard_bytes;
        caller_rw[i].data  = caller_target_outs[orig];
        caller_rw[i].bytes = shard_bytes;
    }

    return lynx_internal::integrity::verify_and_commit_leaves(
        plan.wire_hash, auth, ranges, staged_ro, caller_rw, target_count);
}

struct CyclicVerifyCtx {
    const CyclicEnginePlan* plan;
    void*                   ws;
    size_t                  ws_bytes;
    bool                    has_preverified_parity;
    LynxResult              preverified_parity_rc;
};

// Full-stripe read-only SIMD parity replay callback for A3 verify_and_commit_stripe().
LynxResult cyclic_parity_verify_cb(const void*      ctx,
                                   std::size_t      ctx_bytes,
                                   const lynx_ro_t* staged_shards,
                                   std::size_t      k,
                                   std::size_t      n,
                                   std::size_t      shard_bytes) noexcept {
    if (ctx == nullptr || ctx_bytes != sizeof(CyclicVerifyCtx) || staged_shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const CyclicVerifyCtx& vctx = *static_cast<const CyclicVerifyCtx*>(ctx);
    if (vctx.plan == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const CyclicEnginePlan& plan = *vctx.plan;
    if (!plan_valid(plan) || k != static_cast<size_t>(plan.k) || n != static_cast<size_t>(plan.n)) {
        return LYNX_INTERNAL_ERROR;
    }
    size_t sub_bytes = 0u;
    const LynxResult sz_rc = check_engine_shard_bytes(plan, shard_bytes, &sub_bytes);
    if (sz_rc != LYNX_SUCCESS) {
        return sz_rc;
    }

    const uint8_t* ptrs[kMaxNodes];
    for (uint32_t i = 0u; i < plan.n; ++i) {
        if (staged_shards[i].data == nullptr || staged_shards[i].bytes != shard_bytes) {
            return LYNX_INVALID_ARGUMENT;
        }
        ptrs[i] = static_cast<const uint8_t*>(staged_shards[i].data);
    }

    if (vctx.has_preverified_parity) {
        return vctx.preverified_parity_rc;
    }
    if (is_dft_profile(plan.profile)) {
        return detail::dft_verify_simd(plan.impl.dft, *plan.kt, ptrs, sub_bytes, vctx.ws, vctx.ws_bytes);
    }
    if (is_f2_profile(plan.profile)) {
        return detail::f2_verify_simd(plan.impl.f2, *plan.kt, ptrs, sub_bytes, vctx.ws, vctx.ws_bytes);
    }
    return detail::t16_verify_simd(plan.impl.t16, *plan.kt, ptrs, sub_bytes, vctx.ws, vctx.ws_bytes);
}

// Compute workspace layout for cyclic_engine_repair_from_sources().
struct FromSourcesWsLayout {
    size_t exact_arr_bytes;
    size_t sources_arr_bytes;
    size_t map_arr_bytes;
    size_t staged_off;
    size_t staged_stride;
    size_t subpkt_ptrs_off;
    size_t slot_meta_off;
    size_t asm_off;
    size_t asm_bytes;
    size_t backend_off;
    size_t backend_bytes;
    size_t total_bytes;
    bool   fast_all_direct;
};

LynxResult compute_from_sources_ws_layout(const CyclicEnginePlan&                   plan,
                                          uint32_t                                  target_count,
                                          const lynx_internal::io::CoalesceOutputs* io_plan,
                                          size_t                                    shard_bytes,
                                          FromSourcesWsLayout*                      out) noexcept {
    size_t sub_bytes = 0u;
    const LynxResult sz_rc = check_engine_shard_bytes(plan, shard_bytes, &sub_bytes);
    if (sz_rc != LYNX_SUCCESS) {
        return sz_rc;
    }
    if (target_count == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (target_count > plan.r || target_count > kMaxParity) {
        return LYNX_UNCORRECTABLE;
    }
    if (io_plan == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!detail::addr_span_valid(io_plan, sizeof(*io_plan))) {
        return LYNX_OVERFLOW;
    }
    // Validate CoalesceOutputs capacities & pointer pairing BEFORE indexing any element!
    // Allows valid all-LYNX_ZERO plans where source_count == 0 && sources == nullptr && sources_cap == 0.
    if (io_plan->exact_count == 0u || io_plan->exact == nullptr ||
        io_plan->exact_count > io_plan->exact_cap ||
        io_plan->map_count == 0u || io_plan->map == nullptr ||
        io_plan->map_count > io_plan->map_cap ||
        io_plan->source_count > io_plan->sources_cap ||
        ((io_plan->source_count > 0u || io_plan->sources_cap > 0u) && io_plan->sources == nullptr)) {
        return LYNX_INVALID_ARGUMENT;
    }

    size_t exact_arr_bytes = 0u;
    size_t sources_arr_bytes = 0u;
    size_t map_arr_bytes = 0u;
    if (!detail::checked_mul_sz(io_plan->exact_count, sizeof(lynx_range_t), &exact_arr_bytes) ||
        !detail::addr_span_valid(io_plan->exact, exact_arr_bytes) ||
        !detail::checked_mul_sz(io_plan->source_count, sizeof(lynx_source_t), &sources_arr_bytes) ||
        (sources_arr_bytes > 0u && !detail::addr_span_valid(io_plan->sources, sources_arr_bytes)) ||
        !detail::checked_mul_sz(io_plan->map_count, sizeof(lynx_piece_t), &map_arr_bytes) ||
        !detail::addr_span_valid(io_plan->map, map_arr_bytes)) {
        return LYNX_OVERFLOW;
    }

    size_t staged_stride = 0u;
    size_t staged_total = 0u;
    if (!detail::checked_align64_sz(shard_bytes, &staged_stride) ||
        !detail::checked_mul_sz(static_cast<size_t>(target_count), staged_stride, &staged_total)) {
        return LYNX_OVERFLOW;
    }

    // Flat pointer table [plan.n * plan.alpha] for unread-poisoned subpacket lookup.
    size_t total_sub_ptrs = 0u;
    size_t subpkt_ptrs_bytes = 0u;
    size_t subpkt_ptrs_aligned = 0u;
    if (!detail::checked_mul_sz(static_cast<size_t>(plan.n), static_cast<size_t>(plan.alpha), &total_sub_ptrs) ||
        !detail::checked_mul_sz(total_sub_ptrs, sizeof(const uint8_t*), &subpkt_ptrs_bytes) ||
        !detail::checked_align64_sz(subpkt_ptrs_bytes, &subpkt_ptrs_aligned)) {
        return LYNX_OVERFLOW;
    }

    // Per-exact-slot piece count + first map index (2 x size_t per exact range; zero u32 truncation).
    size_t slot_meta_raw = 0u;
    size_t slot_meta_aligned = 0u;
    if (!detail::checked_mul_sz(io_plan->exact_count, 2u * sizeof(size_t), &slot_meta_raw) ||
        !detail::checked_align64_sz(slot_meta_raw, &slot_meta_aligned)) {
        return LYNX_OVERFLOW;
    }

    // Validate exact ranges and count how many bytes require multi-piece / LYNX_ZERO assembly.
    for (size_t e = 0u; e < io_plan->exact_count; ++e) {
        const lynx_range_t& er = io_plan->exact[e];
        if (er.role != LYNX_STORED || er.node >= plan.n || er.len == 0u ||
            er.off > static_cast<uint64_t>(shard_bytes) ||
            er.len > static_cast<uint64_t>(shard_bytes) - er.off) {
            return LYNX_BAD_SLICE;
        }
    }

    // Single pass over map[] to enforce bounds, physical-source identity binding
    // (kind, node, off overflow, and region == LYNX_NONE shard-offset alignment),
    // and detect split / zero-filled exact slots.
    bool fast_all_direct = (io_plan->map_count == io_plan->exact_count);
    for (size_t m = 0u; m < io_plan->map_count; ++m) {
        const lynx_piece_t& mp = io_plan->map[m];
        if (mp.slot >= io_plan->exact_count || mp.len == 0u) {
            return LYNX_BAD_SLICE;
        }
        const lynx_range_t& er = io_plan->exact[mp.slot];
        if (mp.slot_off > er.len || mp.len > er.len - mp.slot_off) {
            return LYNX_BAD_SLICE;
        }
        if (mp.buffer != LYNX_ZERO) {
            if (mp.buffer >= io_plan->source_count) {
                return LYNX_BAD_SLICE;
            }
            const lynx_source_t& src = io_plan->sources[mp.buffer];
            if ((src.kind != LYNX_READ && src.kind != LYNX_RESIDENT) ||
                src.len == 0u ||
                src.off > UINT64_MAX - src.len ||
                src.node != er.node ||
                mp.buffer_off > src.len ||
                mp.len > src.len - mp.buffer_off) {
                return LYNX_BAD_SLICE;
            }
            if (src.region == LYNX_NONE) {
                if (src.off + mp.buffer_off != er.off + mp.slot_off) {
                    return LYNX_BAD_SLICE;
                }
            }
        }
        if (fast_all_direct) {
            if (mp.slot != m || mp.slot_off != 0u || mp.len != er.len || mp.buffer == LYNX_ZERO) {
                fast_all_direct = false;
            }
        }
    }

    size_t asm_bytes = 0u;
    if (!fast_all_direct) {
        for (size_t e = 0u; e < io_plan->exact_count; ++e) {
            size_t a_len = 0u;
            if (!detail::checked_align64_sz(static_cast<size_t>(io_plan->exact[e].len), &a_len) ||
                !detail::checked_add_sz(asm_bytes, a_len, &asm_bytes)) {
                return LYNX_OVERFLOW;
            }
        }
    }

    const size_t rep_ws = backend_repair_ws_bytes(plan);
    const size_t dec_ws = backend_decode_ws_bytes(plan);
    const size_t backend_ws = (rep_ws > dec_ws) ? rep_ws : dec_ws;

    size_t off = 0u;
    FromSourcesWsLayout lay{};
    lay.exact_arr_bytes   = exact_arr_bytes;
    lay.sources_arr_bytes = sources_arr_bytes;
    lay.map_arr_bytes     = map_arr_bytes;
    lay.staged_off    = off;
    lay.staged_stride = staged_stride;
    if (!detail::checked_add_sz(off, staged_total, &off)) return LYNX_OVERFLOW;
    lay.subpkt_ptrs_off = off;
    if (!detail::checked_add_sz(off, subpkt_ptrs_aligned, &off)) return LYNX_OVERFLOW;
    lay.slot_meta_off = off;
    if (!detail::checked_add_sz(off, slot_meta_aligned, &off)) return LYNX_OVERFLOW;
    lay.asm_off   = off;
    lay.asm_bytes = asm_bytes;
    if (!detail::checked_add_sz(off, asm_bytes, &off)) return LYNX_OVERFLOW;
    lay.backend_off   = off;
    lay.backend_bytes = backend_ws;
    if (!detail::checked_add_sz(off, backend_ws, &off)) return LYNX_OVERFLOW;
    lay.total_bytes     = off;
    lay.fast_all_direct = fast_all_direct;
    *out = lay;
    return LYNX_SUCCESS;
}

// ============================================================================
// Cycle-2 O(raw) 4 KiB Default Coalescer & Closed-Form F2 Range Emitters
// ============================================================================

inline bool f2_bit_test(const uint64_t* words, uint32_t bit) noexcept {
    return ((words[bit >> 6u] >> (bit & 63u)) & uint64_t{1u}) != 0u;
}

// Emit sorted maximal logical ranges for F2 single-node repair without scanning 4096-byte masks!
void emit_f2_single_raw_ranges(const F2Plan& plan,
                               uint32_t      target,
                               size_t        sub_bytes,
                               size_t        shard_bytes,
                               lynx_range_t* raw_ranges,
                               size_t*       out_count) noexcept {
    size_t cnt = 0u;
    const uint64_t sb = static_cast<uint64_t>(sub_bytes);
    const uint64_t shb = static_cast<uint64_t>(shard_bytes);
    if (plan.p == 4369u) {
        const uint32_t max_a = (4095u - (plan.n - 1u)) / 2u;
        const uint32_t m_end = target + 2u * max_a;
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (j == target) {
                continue;
            }
            if (((j ^ target) & 1u) == 0u) {
                raw_ranges[cnt++] = {j, LYNX_STORED, 0u, shb};
            } else {
                if (target > 0u) {
                    raw_ranges[cnt++] = {j, LYNX_STORED, 0u, static_cast<uint64_t>(target) * sb};
                }
                for (uint32_t a = 0u; a < max_a; ++a) {
                    const uint32_t u = target + 2u * a + 1u;
                    raw_ranges[cnt++] = {j, LYNX_STORED, static_cast<uint64_t>(u) * sb, sb};
                }
                if (m_end + 1u < 4096u) {
                    raw_ranges[cnt++] = {j, LYNX_STORED,
                                         static_cast<uint64_t>(m_end + 1u) * sb,
                                         static_cast<uint64_t>(4095u - m_end) * sb};
                }
            }
        }
    } else if (plan.p == 255u) {
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (j == target) {
                continue;
            }
            const uint32_t d17 = (j + 17u * 16u - target) % 17u;
            uint32_t cur_start = 0u;
            for (uint32_t a = 0u; a < 8u; ++a) {
                const uint32_t shifted = (a + d17) % 17u;
                if (shifted >= 8u && shifted <= 15u) {
                    const uint32_t hole_s = 15u * a;
                    const uint32_t hole_e = hole_s + 8u;
                    if (hole_s > cur_start) {
                        raw_ranges[cnt++] = {j, LYNX_STORED,
                                             static_cast<uint64_t>(cur_start) * sb,
                                             static_cast<uint64_t>(hole_s - cur_start) * sb};
                    }
                    cur_start = hole_e;
                }
            }
            if (cur_start < 128u) {
                raw_ranges[cnt++] = {j, LYNX_STORED,
                                     static_cast<uint64_t>(cur_start) * sb,
                                     static_cast<uint64_t>(128u - cur_start) * sb};
            }
        }
    } else {
        // p == 257: direct bit-test on plan.is_qr257_bits (no 4096 B mask buffer!).
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (j == target) {
                continue;
            }
            const uint32_t d = (j + 257u - target) % 257u;
            bool in_run = false;
            uint32_t run_s = 0u;
            for (uint32_t a = 0u; a < 256u; ++a) {
                const uint32_t x = a + 1u;
                bool need = true;
                if (f2_bit_test(plan.is_qr257_bits, x)) {
                    const uint32_t y = (x + d >= 257u) ? (x + d - 257u) : (x + d);
                    if (y != 0u && !f2_bit_test(plan.is_qr257_bits, y)) {
                        need = false;
                    }
                }
                if (need && !in_run) {
                    in_run = true;
                    run_s = a;
                } else if (!need && in_run) {
                    raw_ranges[cnt++] = {j, LYNX_STORED,
                                         static_cast<uint64_t>(run_s) * sb,
                                         static_cast<uint64_t>(a - run_s) * sb};
                    in_run = false;
                }
            }
            if (in_run) {
                raw_ranges[cnt++] = {j, LYNX_STORED,
                                     static_cast<uint64_t>(run_s) * sb,
                                     static_cast<uint64_t>(256u - run_s) * sb};
            }
        }
    }
    *out_count = cnt;
}

// Validate default-4KiB CoalesceOutputs pointer pairing & pairwise output overlap
// (bit-exact match to lynx_internal::io::coalesce_io_ranges Stage 0).
LynxResult validate_fast_coalesce_outputs(const lynx_internal::io::CoalesceOutputs* out,
                                          size_t                                    exact_cap_bytes,
                                          size_t                                    sources_cap_bytes,
                                          size_t                                    map_cap_bytes) noexcept {
    if ((out->exact == nullptr && out->exact_cap > 0u) ||
        (out->sources == nullptr && out->sources_cap > 0u) ||
        (out->map == nullptr && out->map_cap > 0u)) {
        return LYNX_INVALID_ARGUMENT;
    }
    const ByteSpan w_spans[4] = {
        {out, sizeof(*out)},
        {out->exact, (out->exact != nullptr) ? exact_cap_bytes : 0u},
        {out->sources, (out->sources != nullptr) ? sources_cap_bytes : 0u},
        {out->map, (out->map != nullptr) ? map_cap_bytes : 0u},
    };
    if (spans_pairwise_overlap(w_spans, 4u)) {
        return LYNX_OVERLAP;
    }
    return LYNX_SUCCESS;
}

// Bit-exact O(raw_count) fast path for default 4 KiB LYNX_IO_MIN_BYTES coalescing
// (limits == nullptr, request_flags == 0, node_racks == nullptr).
// Precondition: `raw_ranges[0..raw_count-1]` is strictly sorted by (node, off),
// disjoint, non-empty, within shard_bytes, and `LYNX_STORED`.
LYNX_NOINLINE LynxResult fast_default_4k_coalesce(const lynx_range_t*                 raw_ranges,
                                                  size_t                              raw_count,
                                                  uint32_t                            n_nodes,
                                                  lynx_internal::io::CoalesceOutputs* out) noexcept {
    if (raw_count >= UINT32_MAX) {
        return LYNX_OVERFLOW;
    }
    static constexpr uint64_t kAlign = UINT64_C(4096);
    static constexpr uint64_t kMask  = kAlign - UINT64_C(1);

    // Pass 1: count coalesced 4 KiB physical sources & check aggregate byte sums atomically.
    size_t   src_count        = 0u;
    uint32_t cur_node         = UINT32_MAX;
    uint64_t cur_hi           = 0u;
    uint64_t total_logical    = 0u;
    uint64_t total_physical   = 0u;
    uint64_t cur_helper_bytes = 0u;
    for (size_t s = 0u; s < raw_count; ++s) {
        const lynx_range_t& ex = raw_ranges[s];
        if (ex.off > UINT64_MAX - ex.len) {
            return LYNX_OVERFLOW;
        }
        const uint64_t end = ex.off + ex.len;
        if (end > UINT64_MAX - kMask || ex.len > UINT64_MAX - total_logical) {
            return LYNX_OVERFLOW;
        }
        total_logical += ex.len;

        const uint64_t lo = ex.off & ~kMask;
        const uint64_t hi = (end + kMask) & ~kMask;
        uint64_t add_phys = 0u;
        if (src_count > 0u && ex.node == cur_node && lo <= cur_hi) {
            if (hi > cur_hi) {
                add_phys = hi - cur_hi;
                cur_hi   = hi;
            }
        } else {
            if (ex.node != cur_node) {
                cur_helper_bytes = 0u;
            }
            ++src_count;
            cur_node = ex.node;
            cur_hi   = hi;
            add_phys = hi - lo;
        }
        if (add_phys > UINT64_MAX - total_physical ||
            add_phys > UINT64_MAX - cur_helper_bytes) {
            return LYNX_OVERFLOW;
        }
        total_physical   += add_phys;
        cur_helper_bytes += add_phys;
    }

    if (out->exact_cap < raw_count ||
        out->sources_cap < src_count ||
        out->map_cap < raw_count) {
        out->exact_count  = raw_count;
        out->source_count = src_count;
        out->map_count    = raw_count;
        return LYNX_STORAGE_TOO_SMALL;
    }

    memcpy(out->exact, raw_ranges, raw_count * sizeof(lynx_range_t));

    lynx_internal::io::CoalesceStats stats{};
    memset(&stats, 0, sizeof(stats));
    uint64_t helper_bytes[kMaxNodes];
    uint32_t helper_extents[kMaxNodes];
    memset(helper_bytes, 0, static_cast<size_t>(n_nodes) * sizeof(uint64_t));
    memset(helper_extents, 0, static_cast<size_t>(n_nodes) * sizeof(uint32_t));

    size_t si = 0u;
    for (size_t s = 0u; s < raw_count; ++s) {
        const lynx_range_t& ex = raw_ranges[s];
        stats.logical_bytes += ex.len;
        const uint64_t hbit = UINT64_C(1) << (ex.node & 63u);
        if ((stats.helpers.words[ex.node >> 6u] & hbit) == 0u) {
            stats.helpers.words[ex.node >> 6u] |= hbit;
            ++stats.helper_count;
        }

        const uint64_t lo = ex.off & ~kMask;
        const uint64_t hi = (ex.off + ex.len + kMask) & ~kMask;
        if (si > 0u && out->sources[si - 1u].node == ex.node &&
            lo <= out->sources[si - 1u].off + out->sources[si - 1u].len) {
            lynx_source_t& prev = out->sources[si - 1u];
            const uint64_t prev_hi = prev.off + prev.len;
            if (hi > prev_hi) {
                prev.len = hi - prev.off;
            }
        } else {
            out->sources[si] = {
                LYNX_READ,
                ex.node,
                LYNX_NONE,
                static_cast<uint32_t>(kAlign),
                lo,
                hi - lo
            };
            ++si;
        }
        const size_t cur_si = si - 1u;
        out->map[s] = {
            static_cast<uint32_t>(s),
            static_cast<uint32_t>(cur_si),
            0u,
            ex.off - out->sources[cur_si].off,
            ex.len
        };
    }

    for (size_t i = 0u; i < si; ++i) {
        const lynx_source_t& sc = out->sources[i];
        stats.physical_bytes    += sc.len;
        helper_bytes[sc.node]   += sc.len;
        helper_extents[sc.node] += 1u;
    }
    stats.read_count     = static_cast<uint32_t>(si);
    stats.cached_bytes   = 0u;
    stats.overread_bytes = (stats.physical_bytes >= stats.logical_bytes)
                               ? (stats.physical_bytes - stats.logical_bytes)
                               : 0u;
    for (uint32_t nd = 0u; nd < n_nodes; ++nd) {
        if (helper_bytes[nd] > stats.max_helper_bytes) {
            stats.max_helper_bytes = helper_bytes[nd];
        }
        if (helper_extents[nd] > stats.max_helper_extents) {
            stats.max_helper_extents = helper_extents[nd];
        }
    }

    out->exact_count  = raw_count;
    out->source_count = si;
    out->map_count    = raw_count;
    out->stats        = stats;
    return LYNX_SUCCESS;
}

// Zero-copy single-pass default 4 KiB emitter for F2 p=4369 single-node repair when sub_bytes < 4096
// (all 79 helpers coalesce to 1 single 4 KiB source each; writes out->exact/sources/map ONCE directly!).
LYNX_NOINLINE LynxResult fast_default_4k_f2_4369(const F2Plan&                       plan,
                                                 uint32_t                            target,
                                                 size_t                              sub_bytes,
                                                 size_t                              shard_bytes,
                                                 lynx_internal::io::CoalesceOutputs* out) noexcept {
    static constexpr uint64_t kAlign = UINT64_C(4096);
    static constexpr uint64_t kMask  = kAlign - UINT64_C(1);

    const uint32_t max_a = (4095u - (plan.n - 1u)) / 2u;
    const uint32_t m_end = target + 2u * max_a;
    const uint64_t sb = static_cast<uint64_t>(sub_bytes);
    const uint64_t shb = static_cast<uint64_t>(shard_bytes);
    if (shb > UINT64_MAX - kMask) {
        return LYNX_OVERFLOW;
    }

    const size_t opp_runs = (target > 0u ? size_t{1u} : size_t{0u}) +
                            static_cast<size_t>(max_a) +
                            ((m_end + 1u < 4096u) ? size_t{1u} : size_t{0u});
    const uint64_t opp_first_u = (target > 0u) ? 0u : 1u;
    const uint64_t opp_last_end_u = (m_end + 1u < 4096u) ? 4096u : static_cast<uint64_t>(m_end);
    const uint64_t opp_lo = (opp_first_u * sb) & ~kMask;
    const uint64_t opp_hi = (opp_last_end_u * sb + kMask) & ~kMask;
    const uint64_t opp_phys = opp_hi - opp_lo;
    const uint64_t same_phys = (shb + kMask) & ~kMask;

    size_t raw_count = 0u;
    size_t src_count = static_cast<size_t>(plan.n - 1u);
    uint64_t total_logical = 0u;
    uint64_t total_physical = 0u;
    uint64_t max_hb = 0u;
    const uint64_t opp_log = static_cast<uint64_t>(4096u - (max_a + 1u)) * sb;

    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) {
            continue;
        }
        const bool same = (((j ^ target) & 1u) == 0u);
        raw_count += same ? size_t{1u} : opp_runs;
        const uint64_t add_log = same ? shb : opp_log;
        const uint64_t add_phy = same ? same_phys : opp_phys;
        if (add_log > UINT64_MAX - total_logical || add_phy > UINT64_MAX - total_physical) {
            return LYNX_OVERFLOW;
        }
        total_logical  += add_log;
        total_physical += add_phy;
        if (add_phy > max_hb) {
            max_hb = add_phy;
        }
    }
    if (raw_count >= UINT32_MAX) {
        return LYNX_OVERFLOW;
    }
    if (out->exact_cap < raw_count ||
        out->sources_cap < src_count ||
        out->map_cap < raw_count) {
        out->exact_count  = raw_count;
        out->source_count = src_count;
        out->map_count    = raw_count;
        return LYNX_STORAGE_TOO_SMALL;
    }

    lynx_internal::io::CoalesceStats stats{};
    memset(&stats, 0, sizeof(stats));
    stats.helper_count       = plan.n - 1u;
    stats.read_count         = plan.n - 1u;
    stats.logical_bytes      = total_logical;
    stats.cached_bytes       = 0u;
    stats.physical_bytes     = total_physical;
    stats.overread_bytes     = (total_physical >= total_logical) ? (total_physical - total_logical) : 0u;
    stats.max_helper_bytes   = max_hb;
    stats.max_helper_extents = 1u;

    lynx_range_t*  ex_p = out->exact;
    lynx_source_t* sc_p = out->sources;
    lynx_piece_t*  mp_p = out->map;
    uint32_t s_idx = 0u;
    uint32_t e_idx = 0u;

    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) {
            continue;
        }
        stats.helpers.words[j >> 6u] |= (UINT64_C(1) << (j & 63u));
        const bool same = (((j ^ target) & 1u) == 0u);
        if (same) {
            sc_p[s_idx] = {LYNX_READ, j, LYNX_NONE, static_cast<uint32_t>(kAlign), 0u, same_phys};
            ex_p[e_idx] = {j, LYNX_STORED, 0u, shb};
            mp_p[e_idx] = {e_idx, s_idx, 0u, 0u, shb};
            ++e_idx;
            ++s_idx;
        } else {
            sc_p[s_idx] = {LYNX_READ, j, LYNX_NONE, static_cast<uint32_t>(kAlign), opp_lo, opp_phys};
            if (target > 0u) {
                const uint64_t len = static_cast<uint64_t>(target) * sb;
                ex_p[e_idx] = {j, LYNX_STORED, 0u, len};
                mp_p[e_idx] = {e_idx, s_idx, 0u, 0u, len};
                ++e_idx;
            }
            uint64_t cur_off = static_cast<uint64_t>(target + 1u) * sb;
            const uint64_t step2 = 2u * sb;
            for (uint32_t a = 0u; a < max_a; ++a) {
                ex_p[e_idx] = {j, LYNX_STORED, cur_off, sb};
                mp_p[e_idx] = {e_idx, s_idx, 0u, cur_off - opp_lo, sb};
                ++e_idx;
                cur_off += step2;
            }
            if (m_end + 1u < 4096u) {
                const uint64_t tail_off = static_cast<uint64_t>(m_end + 1u) * sb;
                const uint64_t tail_len = static_cast<uint64_t>(4095u - m_end) * sb;
                ex_p[e_idx] = {j, LYNX_STORED, tail_off, tail_len};
                mp_p[e_idx] = {e_idx, s_idx, 0u, tail_off - opp_lo, tail_len};
                ++e_idx;
            }
            ++s_idx;
        }
    }

    out->exact_count  = raw_count;
    out->source_count = src_count;
    out->map_count    = raw_count;
    out->stats        = stats;
    return LYNX_SUCCESS;
}

// Verify sorted disjoint exact[] ranges for node `j` cover every required subpacket of F2 single repair.
bool exact_covers_f2_helper(const F2Plan&       plan,
                            uint32_t            target,
                            uint32_t            j,
                            const lynx_range_t* exact,
                            size_t              e_begin,
                            size_t              e_end,
                            size_t              sub_bytes) noexcept {
    if (e_begin >= e_end) {
        return false;
    }
    const uint64_t sb = static_cast<uint64_t>(sub_bytes);
    size_t cur = e_begin;
    auto check_u = [&](uint32_t u) noexcept -> bool {
        const uint64_t u_lo = static_cast<uint64_t>(u) * sb;
        const uint64_t u_hi = u_lo + sb;
        while (cur < e_end && exact[cur].off + exact[cur].len < u_hi) {
            ++cur;
        }
        return (cur < e_end && exact[cur].off <= u_lo && exact[cur].off + exact[cur].len >= u_hi);
    };

    if (plan.p == 4369u) {
        if (((j ^ target) & 1u) == 0u) {
            const uint64_t need_len = static_cast<uint64_t>(4096u) * sb;
            if (exact[e_begin].off == 0u && exact[e_begin].len >= need_len) {
                return true;
            }
            for (uint32_t u = 0u; u < 4096u; ++u) {
                if (!check_u(u)) return false;
            }
            return true;
        }
        const uint32_t max_a = (4095u - (plan.n - 1u)) / 2u;
        const uint32_t m_end = target + 2u * max_a;
        for (uint32_t u = 0u; u < target; ++u) {
            if (!check_u(u)) return false;
        }
        for (uint32_t a = 0u; a < max_a; ++a) {
            if (!check_u(target + 2u * a + 1u)) return false;
        }
        for (uint32_t u = m_end + 1u; u < 4096u; ++u) {
            if (!check_u(u)) return false;
        }
        return true;
    }
    if (plan.p == 255u) {
        const uint32_t d17 = (j + 17u * 16u - target) % 17u;
        uint32_t cur_u = 0u;
        for (uint32_t a = 0u; a < 8u; ++a) {
            const uint32_t shifted = (a + d17) % 17u;
            if (shifted >= 8u && shifted <= 15u) {
                const uint32_t hole_s = 15u * a;
                for (uint32_t u = cur_u; u < hole_s; ++u) {
                    if (!check_u(u)) return false;
                }
                cur_u = hole_s + 8u;
            }
        }
        for (uint32_t u = cur_u; u < 128u; ++u) {
            if (!check_u(u)) return false;
        }
        return true;
    }
    // p == 257
    const uint32_t d = (j + 257u - target) % 257u;
    for (uint32_t a = 0u; a < 256u; ++a) {
        const uint32_t x = a + 1u;
        bool need = true;
        if (f2_bit_test(plan.is_qr257_bits, x)) {
            const uint32_t y = (x + d >= 257u) ? (x + d - 257u) : (x + d);
            if (y != 0u && !f2_bit_test(plan.is_qr257_bits, y)) {
                need = false;
            }
        }
        if (need && !check_u(a)) {
            return false;
        }
    }
    return true;
}

// Fast zero-sub_grid F2 single repair when every helper has a single contiguous [0, shard_bytes) source!
LYNX_NOINLINE LynxResult repair_from_sources_f2_contig(
    const CyclicEnginePlan&                   plan,
    uint32_t                                  target,
    const lynx_internal::io::CoalesceOutputs* io_plan,
    const uint8_t* const*                     contig_base,
    const size_t*                             node_e_begin,
    const size_t*                             node_e_end,
    uint8_t*                                  out_target,
    size_t                                    sub_bytes,
    void*                                     backend_ws,
    size_t                                    backend_ws_bytes) noexcept {
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) {
            continue;
        }
        if (!exact_covers_f2_helper(plan.impl.f2, target, j, io_plan->exact,
                                    node_e_begin[j], node_e_end[j], sub_bytes)) {
            return LYNX_BAD_SLICE;
        }
    }
    return detail::f2_repair_single_simd(
        plan.impl.f2, *plan.kt, target, contig_base, out_target,
        sub_bytes, backend_ws, backend_ws_bytes, nullptr);
}

// Fast zero-sub_grid DFT single repair when every helper has <= 2 direct contiguous exact[] spans!
LYNX_NOINLINE LynxResult repair_from_sources_dft_spans(
    const CyclicEnginePlan&                   plan,
    uint32_t                                  target,
    const lynx_internal::io::CoalesceOutputs* io_plan,
    const lynx_ro_t*                          source_buffers,
    const size_t*                             node_e_begin,
    const size_t*                             node_e_end,
    uint8_t*                                  out_target,
    size_t                                    sub_bytes,
    bool                                      verify_witness) noexcept {
    detail::DftHelperSpan spans[kMaxNodes];
    const uint64_t sb = static_cast<uint64_t>(sub_bytes);
    for (uint32_t j = 0u; j < plan.n; ++j) {
        spans[j].span_count = 0u;
        if (j == target) {
            continue;
        }
        const size_t eb = node_e_begin[j];
        const size_t ee = node_e_end[j];
        uint8_t sc = 0u;
        for (size_t e = eb; e < ee; ++e) {
            const lynx_range_t& er = io_plan->exact[e];
            const lynx_piece_t& mp = io_plan->map[e];
            const uint64_t u_begin = (er.off == 0u) ? 0u : (1u + (er.off - 1u) / sb);
            const uint64_t u_end   = (er.off + er.len) / sb;
            if (u_end <= u_begin || u_begin >= static_cast<uint64_t>(plan.alpha)) {
                continue;
            }
            const uint64_t clamped_end = (u_end > static_cast<uint64_t>(plan.alpha))
                                             ? static_cast<uint64_t>(plan.alpha)
                                             : u_end;
            if (sc >= 2u) {
                return LYNX_BAD_SLICE;
            }
            const uint8_t* src_base = static_cast<const uint8_t*>(source_buffers[mp.buffer].data);
            const uint8_t* exact_ptr = src_base + static_cast<size_t>(mp.buffer_off);
            const uint64_t rel_off = u_begin * sb - er.off;
            spans[j].ptr[sc]        = exact_ptr + static_cast<size_t>(rel_off);
            spans[j].start_phys[sc] = static_cast<uint16_t>(u_begin);
            spans[j].count[sc]      = static_cast<uint16_t>(clamped_end - u_begin);
            ++sc;
        }
        spans[j].span_count = sc;
    }
    const LynxResult rc = detail::dft_repair_single_spans_simd(
        plan.impl.dft, *plan.kt, target, spans, out_target,
        sub_bytes, verify_witness, nullptr);
    return (rc == LYNX_INVALID_ARGUMENT) ? LYNX_BAD_SLICE : rc;
}

// Fast zero-sub_grid T16 single/pair repair directly from sorted 1:1 exact[] ranges!
LYNX_NOINLINE LynxResult repair_from_sources_t16_direct(
    const CyclicEnginePlan&                   plan,
    const uint32_t*                           targets_local,
    uint32_t                                  target_count,
    const lynx_internal::io::CoalesceOutputs* io_plan,
    const lynx_ro_t*                          source_buffers,
    uint8_t* const*                           out_targets,
    size_t                                    sub_bytes,
    void*                                     backend_ws,
    size_t                                    backend_ws_bytes) noexcept {
    const uint8_t* helper_planes[kT16N][kT16Alpha];
    memset(helper_planes, 0, sizeof(helper_planes));
    const uint64_t sb = static_cast<uint64_t>(sub_bytes);
    for (size_t e = 0u; e < io_plan->exact_count; ++e) {
        const lynx_range_t& er = io_plan->exact[e];
        const lynx_piece_t& mp = io_plan->map[e];
        const uint8_t* exact_ptr =
            static_cast<const uint8_t*>(source_buffers[mp.buffer].data) +
            static_cast<size_t>(mp.buffer_off);
        const uint64_t u_begin = (er.off == 0u) ? 0u : (1u + (er.off - 1u) / sb);
        const uint64_t u_end   = (er.off + er.len) / sb;
        for (uint64_t u = u_begin; u < u_end && u < static_cast<uint64_t>(kT16Alpha); ++u) {
            helper_planes[er.node][static_cast<size_t>(u)] =
                exact_ptr + static_cast<size_t>(u * sb - er.off);
        }
    }

    if (target_count == 1u) {
        const uint32_t t = targets_local[0];
        const uint32_t g = t16_ext_group(t);
        for (uint32_t j = 0u; j < kT16N; ++j) {
            for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
                const bool need = (j != t) && (t16_ext_group(j) == g || pl == g);
                if (need && helper_planes[j][pl] == nullptr) {
                    return LYNX_BAD_SLICE;
                }
                if (!need) {
                    helper_planes[j][pl] = nullptr;
                }
            }
        }
        return detail::t16_repair_single_planes_simd(
            plan.impl.t16, *plan.kt, t, helper_planes, out_targets[0],
            sub_bytes, backend_ws, backend_ws_bytes, nullptr);
    }

    if (target_count >= 3u) {
        uint16_t g_mask = 0u;
        if (!t16_targets_distinct_groups(targets_local, target_count, &g_mask)) {
            return LYNX_BAD_SLICE;
        }
        uint8_t is_tgt[kT16N] = {};
        for (uint32_t i = 0u; i < target_count; ++i) {
            is_tgt[targets_local[i]] = 1u;
        }
        for (uint32_t j = 0u; j < kT16N; ++j) {
            const bool is_peer = (((g_mask >> t16_ext_group(j)) & 1u) != 0u);
            for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
                const bool need = (is_tgt[j] == 0u) && (is_peer || (((g_mask >> pl) & 1u) != 0u));
                if (need && helper_planes[j][pl] == nullptr) {
                    return LYNX_BAD_SLICE;
                }
                if (!need) {
                    helper_planes[j][pl] = nullptr;
                }
            }
        }
        return detail::t16_repair_distinct_groups_planes_simd(
            plan.impl.t16, *plan.kt, targets_local, target_count, helper_planes,
            out_targets, sub_bytes, backend_ws, backend_ws_bytes, nullptr);
    }

    const uint32_t t1 = targets_local[0];
    const uint32_t t2 = targets_local[1];
    const uint32_t g1 = t16_ext_group(t1);
    const uint32_t g2 = t16_ext_group(t2);
    if (g1 != g2) {
        for (uint32_t j = 0u; j < kT16N; ++j) {
            const uint32_t gj = t16_ext_group(j);
            for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
                const bool need = (j != t1 && j != t2) &&
                                  (gj == g1 || gj == g2 || pl == g1 || pl == g2);
                if (need && helper_planes[j][pl] == nullptr) {
                    return LYNX_BAD_SLICE;
                }
                if (!need) {
                    helper_planes[j][pl] = nullptr;
                }
            }
        }
        return detail::t16_repair_two_cross_group_planes_simd(
            plan.impl.t16, *plan.kt, t1, t2, helper_planes, out_targets[0], out_targets[1],
            sub_bytes, backend_ws, backend_ws_bytes, nullptr);
    }

    uint16_t masks[kT16N];
    build_t16_same_group_plane_masks(t1, t2, masks);
    for (uint32_t j = 0u; j < kT16N; ++j) {
        for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
            const bool need = (((masks[j] >> pl) & 1u) != 0u);
            if (need && helper_planes[j][pl] == nullptr) {
                return LYNX_BAD_SLICE;
            }
            if (!need) {
                helper_planes[j][pl] = nullptr;
            }
        }
    }
    return detail::t16_repair_two_same_group_planes_simd(
        plan.impl.t16, *plan.kt, t1, t2, helper_planes, out_targets[0], out_targets[1],
        sub_bytes, backend_ws, backend_ws_bytes, nullptr);
}

// Out-of-line fast direct-mapped dispatcher so its [kMaxNodes] index arrays never stack
// onto cyclic_engine_repair_from_sources (keeps frame < 10 KiB with commit_repaired_targets noinline).
// Returns true if handled (result stored in *out_rc), false to fall back to general path.
LYNX_NOINLINE bool try_repair_from_sources_direct(
    const CyclicEnginePlan&                   plan,
    const uint32_t*                           targets_local,
    uint32_t                                  target_count,
    const uint8_t*                            is_target,
    const lynx_internal::io::CoalesceOutputs* io_plan,
    const lynx_ro_t*                          source_buffers,
    uint8_t* const*                           staged,
    uint8_t* const*                           target_outs,
    size_t                                    shard_bytes,
    size_t                                    sub_bytes,
    bool                                      verify_witness,
    const lynx_integrity_t*                   auth,
    void*                                     backend_ws,
    size_t                                    backend_ws_bytes,
    LynxResult*                               out_rc) noexcept {
    size_t node_e_begin[kMaxNodes];
    size_t node_e_end[kMaxNodes];
    const uint8_t* contig_base[kMaxNodes];
    uint32_t contig_src[kMaxNodes];
    for (uint32_t j = 0u; j < plan.n; ++j) {
        node_e_begin[j] = 0u;
        node_e_end[j]   = 0u;
        contig_base[j]  = nullptr;
        contig_src[j]   = UINT32_MAX;
    }
    bool all_contig = true;
    bool all_le2_spans = true;
    for (size_t e = 0u; e < io_plan->exact_count; ++e) {
        const lynx_range_t& er = io_plan->exact[e];
        if (is_target[er.node] != 0u) {
            *out_rc = LYNX_BAD_SLICE;
            return true;
        }
        if (e > 0u) {
            const lynx_range_t& prev = io_plan->exact[e - 1u];
            if (prev.node > er.node ||
                (prev.node == er.node && prev.off + prev.len > er.off)) {
                return false;
            }
        }
        const uint32_t nd = er.node;
        if (node_e_end[nd] == 0u) {
            node_e_begin[nd] = e;
        }
        node_e_end[nd] = e + 1u;
        if (node_e_end[nd] - node_e_begin[nd] > 2u) {
            all_le2_spans = false;
        }
        const uint32_t sidx = io_plan->map[e].buffer;
        if (contig_src[nd] == UINT32_MAX) {
            const lynx_source_t& sc = io_plan->sources[sidx];
            if (sc.region == LYNX_NONE && sc.off == 0u &&
                sc.len >= static_cast<uint64_t>(shard_bytes)) {
                contig_src[nd]  = sidx;
                contig_base[nd] = static_cast<const uint8_t*>(source_buffers[sidx].data);
            } else {
                contig_src[nd] = UINT32_MAX - 1u;
                all_contig = false;
            }
        } else if (contig_src[nd] != sidx) {
            contig_base[nd] = nullptr;
            all_contig = false;
        }
    }
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (is_target[j] == 0u && contig_base[j] == nullptr) {
            all_contig = false;
            break;
        }
    }

    uint8_t* direct_outs[kMaxParity];
    const bool write_direct = (auth == nullptr && !verify_witness);
    for (uint32_t i = 0u; i < target_count; ++i) {
        direct_outs[i] = write_direct ? target_outs[i] : staged[i];
    }

    if (target_count == 1u && is_f2_profile(plan.profile) &&
        f2_supports_sub_k_single_repair(plan.impl.f2) && all_contig) {
        const LynxResult rc = repair_from_sources_f2_contig(
            plan, targets_local[0], io_plan, contig_base,
            node_e_begin, node_e_end, direct_outs[0],
            sub_bytes, backend_ws, backend_ws_bytes);
        *out_rc = (rc != LYNX_SUCCESS)
                      ? rc
                      : commit_repaired_targets(
                            plan, targets_local, target_count, direct_outs, target_outs, shard_bytes, auth);
        return true;
    }
    if (is_t16_profile(plan.profile) &&
        (target_count == 1u || target_count == 2u ||
         t16_targets_distinct_groups(targets_local, target_count, nullptr))) {
        const LynxResult rc = repair_from_sources_t16_direct(
            plan, targets_local, target_count, io_plan, source_buffers,
            direct_outs, sub_bytes, backend_ws, backend_ws_bytes);
        *out_rc = (rc != LYNX_SUCCESS)
                      ? rc
                      : commit_repaired_targets(
                            plan, targets_local, target_count, direct_outs, target_outs, shard_bytes, auth);
        return true;
    }
    if (target_count == 1u && is_dft_profile(plan.profile) && all_le2_spans) {
        const LynxResult rc = repair_from_sources_dft_spans(
            plan, targets_local[0], io_plan, source_buffers,
            node_e_begin, node_e_end, direct_outs[0],
            sub_bytes, verify_witness);
        *out_rc = (rc != LYNX_SUCCESS)
                      ? rc
                      : commit_repaired_targets(
                            plan, targets_local, target_count, direct_outs, target_outs, shard_bytes, auth);
        return true;
    }
    return false;
}

// Kept noinline so `mask[4096]` and `helper_planes[80][16]` never stack inside `cyclic_engine_repair_from_sources`!
LYNX_NOINLINE LynxResult repair_from_sources_f2_single(const CyclicEnginePlan& plan,
                                                       uint32_t                target,
                                                       const uint8_t**         sub_grid,
                                                       const uint8_t* const*   whole_shards,
                                                       uint8_t*                staged0,
                                                       size_t                  sub_bytes,
                                                       void*                   backend_ws,
                                                       size_t                  backend_ws_bytes) noexcept {
    const uint8_t* const* helper_rows[kMaxNodes];
    for (uint32_t j = 0u; j < plan.n; ++j) {
        helper_rows[j] = (j == target)
            ? nullptr
            : (sub_grid + static_cast<size_t>(j) * plan.alpha);
    }
    uint8_t mask[kF2MaxAlpha];
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) {
            continue;
        }
        const LynxResult mr = f2_single_repair_helper_mask(
            plan.impl.f2, target, j, mask, nullptr);
        if (mr != LYNX_SUCCESS) {
            return mr;
        }
        for (uint32_t u = 0u; u < plan.alpha; ++u) {
            if (mask[u] != 0u && helper_rows[j][u] == nullptr) {
                return LYNX_BAD_SLICE;
            }
        }
    }
    return detail::f2_repair_single_subpackets_simd(
        plan.impl.f2, *plan.kt, target, helper_rows, staged0,
        sub_bytes, backend_ws, backend_ws_bytes, nullptr, whole_shards);
}

LYNX_NOINLINE LynxResult repair_from_sources_t16_subk(const CyclicEnginePlan& plan,
                                                      const uint32_t*         targets_local,
                                                      uint32_t                target_count,
                                                      const uint8_t**         sub_grid,
                                                      uint8_t* const*         staged,
                                                      size_t                  sub_bytes,
                                                      void*                   backend_ws,
                                                      size_t                  backend_ws_bytes) noexcept {
    const uint8_t* helper_planes[kT16N][kT16Alpha];
    if (target_count == 1u) {
        const uint32_t t = targets_local[0];
        const uint32_t g = t16_ext_group(t);
        for (uint32_t j = 0u; j < kT16N; ++j) {
            const uint8_t** row = sub_grid + static_cast<size_t>(j) * kT16Alpha;
            for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
                const bool need = (j != t) && (t16_ext_group(j) == g || pl == g);
                if (need && row[pl] == nullptr) {
                    return LYNX_BAD_SLICE;
                }
                helper_planes[j][pl] = need ? row[pl] : nullptr;
            }
        }
        return detail::t16_repair_single_planes_simd(
            plan.impl.t16, *plan.kt, t, helper_planes, staged[0],
            sub_bytes, backend_ws, backend_ws_bytes, nullptr);
    }

    if (target_count >= 3u) {
        uint16_t g_mask = 0u;
        if (!t16_targets_distinct_groups(targets_local, target_count, &g_mask)) {
            return LYNX_BAD_SLICE;
        }
        uint8_t is_tgt[kT16N] = {};
        for (uint32_t i = 0u; i < target_count; ++i) {
            is_tgt[targets_local[i]] = 1u;
        }
        for (uint32_t j = 0u; j < kT16N; ++j) {
            const uint8_t** row = sub_grid + static_cast<size_t>(j) * kT16Alpha;
            const bool is_peer = (((g_mask >> t16_ext_group(j)) & 1u) != 0u);
            for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
                const bool need = (is_tgt[j] == 0u) && (is_peer || (((g_mask >> pl) & 1u) != 0u));
                if (need && row[pl] == nullptr) {
                    return LYNX_BAD_SLICE;
                }
                helper_planes[j][pl] = need ? row[pl] : nullptr;
            }
        }
        return detail::t16_repair_distinct_groups_planes_simd(
            plan.impl.t16, *plan.kt, targets_local, target_count, helper_planes,
            staged, sub_bytes, backend_ws, backend_ws_bytes, nullptr);
    }

    const uint32_t t1 = targets_local[0];
    const uint32_t t2 = targets_local[1];
    const uint32_t g1 = t16_ext_group(t1);
    const uint32_t g2 = t16_ext_group(t2);
    if (g1 != g2) {
        for (uint32_t j = 0u; j < kT16N; ++j) {
            const uint32_t gj = t16_ext_group(j);
            const uint8_t** row = sub_grid + static_cast<size_t>(j) * kT16Alpha;
            for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
                const bool need = (j != t1 && j != t2) &&
                                  (gj == g1 || gj == g2 || pl == g1 || pl == g2);
                if (need && row[pl] == nullptr) {
                    return LYNX_BAD_SLICE;
                }
                helper_planes[j][pl] = need ? row[pl] : nullptr;
            }
        }
        return detail::t16_repair_two_cross_group_planes_simd(
            plan.impl.t16, *plan.kt, t1, t2, helper_planes, staged[0], staged[1],
            sub_bytes, backend_ws, backend_ws_bytes, nullptr);
    }

    uint16_t masks[kT16N];
    build_t16_same_group_plane_masks(t1, t2, masks);
    for (uint32_t j = 0u; j < kT16N; ++j) {
        const uint8_t** row = sub_grid + static_cast<size_t>(j) * kT16Alpha;
        for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
            const bool need = (((masks[j] >> pl) & 1u) != 0u);
            if (need && row[pl] == nullptr) {
                return LYNX_BAD_SLICE;
            }
            helper_planes[j][pl] = need ? row[pl] : nullptr;
        }
    }
    return detail::t16_repair_two_same_group_planes_simd(
        plan.impl.t16, *plan.kt, t1, t2, helper_planes, staged[0], staged[1],
        sub_bytes, backend_ws, backend_ws_bytes, nullptr);
}

} // namespace

// ============================================================================
// Public Unified Engine API
// ============================================================================

LynxResult cyclic_engine_init(CyclicEnginePlan*    plan,
                              const lynx_config_t* cfg,
                              LynxCpuIsa           isa) noexcept {
    if (plan == nullptr || cfg == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!detail::addr_span_valid(plan, sizeof(CyclicEnginePlan)) ||
        !detail::addr_span_valid(cfg, sizeof(lynx_config_t))) {
        return LYNX_OVERFLOW;
    }
    if (spans_overlap(plan, sizeof(CyclicEnginePlan), cfg, sizeof(lynx_config_t))) {
        return LYNX_OVERLAP;
    }
    if (cfg->struct_size != sizeof(lynx_config_t)) {
        return LYNX_ABI_MISMATCH;
    }
    if (cfg->family != 0u && cfg->family != LYNX_CODE_WIDE) {
        return LYNX_UNSUPPORTED;
    }

    // Resolve geometry, wire descriptor, wire_hash, and host ISA via frozen A0 lynx_wire.cpp
    // so wire + wire_hash match lynx_describe() bit-for-bit.
    lynx_info_t info{};
    info.struct_size = static_cast<uint32_t>(sizeof(lynx_info_t));
    const LynxResult d_rc = lynx_internal::describe_config_or_wire(cfg, nullptr, isa, &info);
    if (d_rc != LYNX_SUCCESS) {
        return d_rc;
    }

    // Read canonical resolved fields directly from the little-endian wire descriptor
    // packed by describe_config_or_wire (works for both unbound shard_bytes == 0 and bound > 0).
    const uint8_t* wb = info.wire.bytes;
    const uint16_t raw_profile = static_cast<uint16_t>(
        static_cast<uint16_t>(wb[LYNX_WIRE_OFF_PROFILE]) |
        (static_cast<uint16_t>(wb[LYNX_WIRE_OFF_PROFILE + 1u]) << 8u));
    const uint16_t raw_layout = static_cast<uint16_t>(
        static_cast<uint16_t>(wb[LYNX_WIRE_OFF_LAYOUT]) |
        (static_cast<uint16_t>(wb[LYNX_WIRE_OFF_LAYOUT + 1u]) << 8u));
    const uint32_t raw_k =
        static_cast<uint32_t>(wb[LYNX_WIRE_OFF_K]) |
        (static_cast<uint32_t>(wb[LYNX_WIRE_OFF_K + 1u]) << 8u) |
        (static_cast<uint32_t>(wb[LYNX_WIRE_OFF_K + 2u]) << 16u) |
        (static_cast<uint32_t>(wb[LYNX_WIRE_OFF_K + 3u]) << 24u);
    const uint32_t raw_r =
        static_cast<uint32_t>(wb[LYNX_WIRE_OFF_R]) |
        (static_cast<uint32_t>(wb[LYNX_WIRE_OFF_R + 1u]) << 8u) |
        (static_cast<uint32_t>(wb[LYNX_WIRE_OFF_R + 2u]) << 16u) |
        (static_cast<uint32_t>(wb[LYNX_WIRE_OFF_R + 3u]) << 24u);

    const LynxProfile resolved_profile = static_cast<LynxProfile>(raw_profile);
    const LynxLayout  resolved_layout  = static_cast<LynxLayout>(raw_layout);
    if (!is_dft_profile(resolved_profile) &&
        !is_f2_profile(resolved_profile) &&
        !is_t16_profile(resolved_profile)) {
        return LYNX_UNSUPPORTED;
    }

    const lynx_internal::KernelTable* kt = lynx_internal::kernel_table_for_isa(info.isa);
    if (kt == nullptr) {
        return LYNX_PLATFORM_UNSUPPORTED;
    }

    CyclicEnginePlan tmp{};
    tmp.magic             = kCyclicEngineMagic;
    tmp.profile           = resolved_profile;
    tmp.layout            = resolved_layout;
    tmp.isa               = info.isa;
    tmp.k                 = raw_k;
    tmp.r                 = raw_r;
    tmp.n                 = raw_k + raw_r;
    tmp.alpha             = info.alpha;
    tmp.symbol_bytes      = info.symbol_bytes;
    tmp.reserved          = 0u;
    tmp.bound_shard_bytes = cfg->shard_bytes;
    tmp.wire              = info.wire;
    tmp.wire_hash         = info.wire_hash;
    tmp.kt                = kt;

    LynxResult init_rc = LYNX_UNSUPPORTED;
    if (is_dft_profile(resolved_profile)) {
        tmp.impl.dft = DftPlan{};
        init_rc = dft_plan_init(&tmp.impl.dft, resolved_profile, raw_k, raw_r, resolved_layout);
    } else if (is_f2_profile(resolved_profile)) {
        tmp.impl.f2 = F2Plan{};
        init_rc = f2_plan_init(&tmp.impl.f2, resolved_profile, raw_k, raw_r);
    } else {
        tmp.impl.t16 = FlatT16Plan{};
        init_rc = t16_plan_init(&tmp.impl.t16);
    }
    if (init_rc != LYNX_SUCCESS) {
        return init_rc;
    }

    *plan = tmp;
    return LYNX_SUCCESS;
}

LynxResult cyclic_engine_workspace_bytes(const CyclicEnginePlan& plan,
                                         CyclicEngineOp          op,
                                         size_t                  shard_bytes,
                                         size_t*                 out_bytes) noexcept {
    if (!plan_valid(plan) || out_bytes == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    size_t sub_bytes = 0u;
    const LynxResult sz_rc = check_engine_shard_bytes(plan, shard_bytes, &sub_bytes);
    if (sz_rc != LYNX_SUCCESS) {
        return sz_rc;
    }

    switch (op) {
        case CYCLIC_OP_ENCODE:
            *out_bytes = backend_encode_ws_bytes(plan);
            return LYNX_SUCCESS;

        case CYCLIC_OP_VERIFY:
            *out_bytes = backend_verify_ws_bytes(plan);
            return LYNX_SUCCESS;

        case CYCLIC_OP_PLAN_REPAIR: {
            // Single-target default plan-repair query (req == nullptr, preserving +0 B C0 parity);
            // multi-target / custom-limits callers use `cyclic_engine_plan_repair_workspace_bytes`.
            PlanRepairWsLayout lay{};
            const LynxResult rc = compute_plan_repair_ws_layout(plan, shard_bytes, nullptr, &lay);
            if (rc != LYNX_SUCCESS) {
                return rc;
            }
            *out_bytes = lay.total_bytes;
            return LYNX_SUCCESS;
        }

        case CYCLIC_OP_REPAIR: {
            // Supports staging up to plan.r targets (1 for single, 2 for T16 pair, <= r for MDS).
            size_t stride = 0u;
            size_t staged = 0u;
            size_t total = 0u;
            const size_t rep_ws = backend_repair_ws_bytes(plan);
            const size_t dec_ws = backend_decode_ws_bytes(plan);
            const size_t b_ws = (rep_ws > dec_ws) ? rep_ws : dec_ws;
            if (!detail::checked_align64_sz(shard_bytes, &stride) ||
                !detail::checked_mul_sz(static_cast<size_t>(plan.r), stride, &staged) ||
                !detail::checked_add_sz(staged, b_ws, &total)) {
                return LYNX_OVERFLOW;
            }
            *out_bytes = total;
            return LYNX_SUCCESS;
        }

        case CYCLIC_OP_DECODE_ERASURES:
        case CYCLIC_OP_DECODE_BDD: {
            if (op == CYCLIC_OP_DECODE_BDD && is_t16_profile(plan.profile)) {
                return LYNX_UNSUPPORTED;
            }
            size_t stride = 0u;
            size_t staged = 0u;
            size_t total = 0u;
            if (!detail::checked_align64_sz(shard_bytes, &stride) ||
                !detail::checked_mul_sz(static_cast<size_t>(plan.r), stride, &staged) ||
                !detail::checked_add_sz(staged, backend_decode_ws_bytes(plan), &total)) {
                return LYNX_OVERFLOW;
            }
            *out_bytes = total;
            return LYNX_SUCCESS;
        }

        default:
            return LYNX_INVALID_ARGUMENT;
    }
}

LynxResult cyclic_engine_plan_repair_workspace_bytes(
    const CyclicEnginePlan&        plan,
    size_t                         shard_bytes,
    const CyclicRepairPlanRequest* req,
    size_t*                        out_bytes) noexcept {
    if (!plan_valid(plan) || out_bytes == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    PlanRepairWsLayout lay{};
    const LynxResult rc = compute_plan_repair_ws_layout(plan, shard_bytes, req, &lay);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    *out_bytes = lay.total_bytes;
    return LYNX_SUCCESS;
}

LynxResult cyclic_engine_plan_repair_bounds(const CyclicEnginePlan& plan,
                                            uint32_t                target_count,
                                            size_t*                 out_max_exact,
                                            size_t*                 out_max_sources,
                                            size_t*                 out_max_map) noexcept {
    if (!plan_valid(plan) || out_max_exact == nullptr ||
        out_max_sources == nullptr || out_max_map == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (target_count == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (target_count > plan.r) {
        return LYNX_UNCORRECTABLE;
    }

    const size_t max_exact = max_logical_extents_for_repair(plan, target_count);
    size_t max_sources = 0u;
    size_t max_map = 0u;
    size_t twice_exact = 0u;
    if (!detail::checked_add_sz(max_exact, static_cast<size_t>(plan.n), &max_sources) ||
        !detail::checked_mul_sz(max_exact, 2u, &twice_exact) ||
        !detail::checked_add_sz(twice_exact, static_cast<size_t>(plan.n), &max_map)) {
        return LYNX_OVERFLOW;
    }
    *out_max_exact   = max_exact;
    *out_max_sources = max_sources;
    *out_max_map     = max_map;
    return LYNX_SUCCESS;
}

LynxResult cyclic_engine_repair_from_sources_workspace_bytes(
    const CyclicEnginePlan&                   plan,
    uint32_t                                  target_count,
    const lynx_internal::io::CoalesceOutputs* io_plan,
    size_t                                    shard_bytes,
    size_t*                                   out_bytes) noexcept {
    if (!plan_valid(plan) || out_bytes == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    FromSourcesWsLayout lay{};
    const LynxResult rc = compute_from_sources_ws_layout(
        plan, target_count, io_plan, shard_bytes, &lay);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    *out_bytes = lay.total_bytes;
    return LYNX_SUCCESS;
}

LynxResult cyclic_engine_encode_impl(const CyclicEnginePlan& plan,
                                     const uint8_t* const*   data_shards,
                                     uint8_t* const*         parity_shards,
                                     size_t                  shard_bytes,
                                     void*                   workspace,
                                     size_t                  workspace_bytes,
                                     const lynx_exec_t*      exec_ro) noexcept {
    if (!plan_valid(plan) || data_shards == nullptr || parity_shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    size_t sub_bytes = 0u;
    const LynxResult sz_rc = check_engine_shard_bytes(plan, shard_bytes, &sub_bytes);
    if (sz_rc != LYNX_SUCCESS) {
        return sz_rc;
    }
    const size_t req = backend_encode_ws_bytes(plan);
    if (workspace == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!is_aligned64(workspace)) {
        return LYNX_BAD_ALIGNMENT;
    }
    if (workspace_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (!detail::addr_span_valid(workspace, workspace_bytes) ||
        !detail::addr_span_valid(&plan, sizeof(plan)) ||
        !detail::addr_span_valid(plan.kt, sizeof(*plan.kt)) ||
        !detail::addr_span_valid(data_shards, static_cast<size_t>(plan.k) * sizeof(const uint8_t*)) ||
        !detail::addr_span_valid(parity_shards, static_cast<size_t>(plan.r) * sizeof(uint8_t*))) {
        return LYNX_OVERFLOW;
    }

    const ByteSpan meta_in[5] = {
        {&plan, sizeof(plan)},
        {plan.kt, sizeof(*plan.kt)},
        {data_shards, static_cast<size_t>(plan.k) * sizeof(const uint8_t*)},
        {parity_shards, static_cast<size_t>(plan.r) * sizeof(uint8_t*)},
        {exec_ro, (exec_ro != nullptr) ? sizeof(lynx_exec_t) : 0u},
    };
    const ByteSpan ws_span[1] = {{workspace, workspace_bytes}};
    if (spans_lists_overlap(ws_span, 1u, meta_in, 5u)) {
        return LYNX_OVERLAP;
    }

    for (uint32_t d = 0u; d < plan.k; ++d) {
        if (data_shards[d] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!detail::addr_span_valid(data_shards[d], shard_bytes)) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(data_shards[d], shard_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
    }
    for (uint32_t p = 0u; p < plan.r; ++p) {
        if (parity_shards[p] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!detail::addr_span_valid(parity_shards[p], shard_bytes)) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(parity_shards[p], shard_bytes, workspace, workspace_bytes) ||
            span_overlaps_any(parity_shards[p], shard_bytes, meta_in, 5u)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t d = 0u; d < plan.k; ++d) {
            if (spans_overlap(parity_shards[p], shard_bytes, data_shards[d], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
        for (uint32_t q = p + 1u; q < plan.r; ++q) {
            if (parity_shards[q] != nullptr &&
                spans_overlap(parity_shards[p], shard_bytes, parity_shards[q], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }

    if (is_dft_profile(plan.profile)) {
        return detail::dft_encode_simd(plan.impl.dft, *plan.kt, data_shards, parity_shards,
                                       sub_bytes, workspace, workspace_bytes);
    }
    if (is_f2_profile(plan.profile)) {
        return detail::f2_encode_simd(plan.impl.f2, *plan.kt, data_shards, parity_shards,
                                      sub_bytes, workspace, workspace_bytes);
    }
    return detail::t16_encode_simd(plan.impl.t16, *plan.kt, data_shards, parity_shards,
                                   sub_bytes, workspace, workspace_bytes);
}

LynxResult cyclic_engine_encode(const CyclicEnginePlan& plan,
                                const uint8_t* const*   data_shards,
                                uint8_t* const*         parity_shards,
                                size_t                  shard_bytes,
                                void*                   workspace,
                                size_t                  workspace_bytes) noexcept {
    return cyclic_engine_encode_impl(plan, data_shards, parity_shards, shard_bytes,
                                     workspace, workspace_bytes, nullptr);
}

LynxResult cyclic_engine_verify_stripe_impl(const CyclicEnginePlan& plan,
                                            const uint8_t* const*   shards,
                                            size_t                  shard_bytes,
                                            const lynx_integrity_t* auth,
                                            void*                   workspace,
                                            size_t                  workspace_bytes,
                                            const lynx_exec_t*      exec_ro) noexcept {
    if (!plan_valid(plan) || shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    size_t sub_bytes = 0u;
    const LynxResult sz_rc = check_engine_shard_bytes(plan, shard_bytes, &sub_bytes);
    if (sz_rc != LYNX_SUCCESS) {
        return sz_rc;
    }
    const size_t req = backend_verify_ws_bytes(plan);
    if (workspace == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!is_aligned64(workspace)) {
        return LYNX_BAD_ALIGNMENT;
    }
    if (workspace_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (!detail::addr_span_valid(workspace, workspace_bytes) ||
        !detail::addr_span_valid(&plan, sizeof(plan)) ||
        !detail::addr_span_valid(plan.kt, sizeof(*plan.kt)) ||
        !detail::addr_span_valid(shards, static_cast<size_t>(plan.n) * sizeof(const uint8_t*))) {
        return LYNX_OVERFLOW;
    }

    // Pre-validate auth header BEFORE reading payload bytes.
    if (auth != nullptr) {
        if (!detail::addr_span_valid(auth, sizeof(lynx_integrity_t))) {
            return LYNX_OVERFLOW;
        }
        if (auth->struct_size != sizeof(lynx_integrity_t)) {
            return LYNX_ABI_MISMATCH;
        }
        if (auth->scheme != LYNX_STRIPE_SHA256) {
            return LYNX_AUTH_REQUIRED;
        }
        if (auth->leaves != nullptr || auth->leaf_count != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
    }

    const ByteSpan meta_in[5] = {
        {&plan, sizeof(plan)},
        {plan.kt, sizeof(*plan.kt)},
        {shards, static_cast<size_t>(plan.n) * sizeof(const uint8_t*)},
        {auth, (auth != nullptr) ? sizeof(lynx_integrity_t) : 0u},
        {exec_ro, (exec_ro != nullptr) ? sizeof(lynx_exec_t) : 0u},
    };
    const ByteSpan ws_span[1] = {{workspace, workspace_bytes}};
    if (spans_lists_overlap(ws_span, 1u, meta_in, 5u)) {
        return LYNX_OVERLAP;
    }

    for (uint32_t i = 0u; i < plan.n; ++i) {
        if (shards[i] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!detail::addr_span_valid(shards[i], shard_bytes)) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(shards[i], shard_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
    }

    LynxResult par_rc = LYNX_INTERNAL_ERROR;
    if (is_dft_profile(plan.profile)) {
        par_rc = detail::dft_verify_simd(plan.impl.dft, *plan.kt, shards, sub_bytes, workspace, workspace_bytes);
    } else if (is_f2_profile(plan.profile)) {
        par_rc = detail::f2_verify_simd(plan.impl.f2, *plan.kt, shards, sub_bytes, workspace, workspace_bytes);
    } else {
        par_rc = detail::t16_verify_simd(plan.impl.t16, *plan.kt, shards, sub_bytes, workspace, workspace_bytes);
    }
    if (par_rc != LYNX_SUCCESS) {
        return par_rc;
    }

    // Mandatory A3 "LYNX-STRIPE-V1\0" SHA-256 verification whenever auth != nullptr,
    // even though syndrome == 0!
    if (auth != nullptr) {
        lynx_ro_t data_ro[kMaxNodes];
        for (uint32_t d = 0u; d < plan.k; ++d) {
            data_ro[d].data  = shards[d];
            data_ro[d].bytes = shard_bytes;
        }
        return lynx_internal::integrity::verify_stripe_digest(
            plan.wire_hash, auth, data_ro, plan.k, shard_bytes);
    }
    return LYNX_SUCCESS;
}

LynxResult cyclic_engine_verify_stripe(const CyclicEnginePlan& plan,
                                       const uint8_t* const*   shards,
                                       size_t                  shard_bytes,
                                       const lynx_integrity_t* auth,
                                       void*                   workspace,
                                       size_t                  workspace_bytes) noexcept {
    return cyclic_engine_verify_stripe_impl(plan, shards, shard_bytes, auth,
                                            workspace, workspace_bytes, nullptr);
}

LynxResult cyclic_engine_plan_repair(const CyclicEnginePlan&             plan,
                                     size_t                              shard_bytes,
                                     const CyclicRepairPlanRequest*      req,
                                     void*                               workspace,
                                     size_t                              workspace_bytes,
                                     lynx_internal::io::CoalesceOutputs* out) noexcept {
    if (!plan_valid(plan) || req == nullptr || out == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!detail::addr_span_valid(req, sizeof(*req)) ||
        !detail::addr_span_valid(out, sizeof(*out))) {
        return LYNX_OVERFLOW;
    }
    size_t sub_bytes = 0u;
    const LynxResult sz_rc = check_engine_shard_bytes(plan, shard_bytes, &sub_bytes);
    if (sz_rc != LYNX_SUCCESS) {
        return sz_rc;
    }
    if ((req->node_racks == nullptr) != (req->node_rack_count == 0u)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (req->method != LYNX_REPAIR_AUTO &&
        req->method != LYNX_SINGLE &&
        req->method != LYNX_PAIR &&
        req->method != LYNX_FULL) {
        return LYNX_UNSUPPORTED;
    }
    if (req->method == LYNX_SINGLE && req->target_count != 1u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (req->method == LYNX_PAIR && (req->target_count != 2u || !is_t16_profile(plan.profile))) {
        return LYNX_UNSUPPORTED;
    }

    uint32_t targets_local[kMaxParity];
    uint8_t  is_target[kMaxNodes];
    const LynxResult t_rc = validate_distinct_targets(
        plan, req->targets, req->target_count, targets_local, is_target);
    if (t_rc != LYNX_SUCCESS) {
        return t_rc;
    }

    PlanRepairWsLayout lay{};
    const LynxResult lay_rc = compute_plan_repair_ws_layout(plan, shard_bytes, req, &lay);
    if (lay_rc != LYNX_SUCCESS) {
        return lay_rc;
    }
    if (workspace == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!is_aligned64(workspace)) {
        return LYNX_BAD_ALIGNMENT;
    }
    if (workspace_bytes < lay.total_bytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (!detail::addr_span_valid(workspace, workspace_bytes) ||
        !detail::addr_span_valid(req, sizeof(*req)) ||
        !detail::addr_span_valid(out, sizeof(*out))) {
        return LYNX_OVERFLOW;
    }

    // Validate nested request arrays and guard workspace against ALL inputs & outputs
    // BEFORE writing raw_ranges or scratch into workspace!
    size_t racks_bytes = 0u;
    size_t regions_bytes = 0u;
    size_t resident_bytes = 0u;
    size_t costs_bytes = 0u;
    if (req->node_racks != nullptr) {
        if (!detail::checked_mul_sz(req->node_rack_count, sizeof(uint32_t), &racks_bytes) ||
            !detail::addr_span_valid(req->node_racks, racks_bytes)) {
            return LYNX_OVERFLOW;
        }
    }
    if (req->limits != nullptr) {
        if (!detail::addr_span_valid(req->limits, sizeof(lynx_io_limits_t))) {
            return LYNX_OVERFLOW;
        }
        if ((req->limits->regions == nullptr) != (req->limits->region_count == 0u) ||
            (req->limits->resident == nullptr) != (req->limits->resident_count == 0u) ||
            (req->limits->costs == nullptr) != (req->limits->cost_count == 0u)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (req->limits->regions != nullptr &&
            (!detail::checked_mul_sz(req->limits->region_count, sizeof(lynx_region_t), &regions_bytes) ||
             !detail::addr_span_valid(req->limits->regions, regions_bytes))) {
            return LYNX_OVERFLOW;
        }
        if (req->limits->resident != nullptr &&
            (!detail::checked_mul_sz(req->limits->resident_count, sizeof(lynx_range_t), &resident_bytes) ||
             !detail::addr_span_valid(req->limits->resident, resident_bytes))) {
            return LYNX_OVERFLOW;
        }
        if (req->limits->costs != nullptr &&
            (!detail::checked_mul_sz(req->limits->cost_count, sizeof(lynx_cost_t), &costs_bytes) ||
             !detail::addr_span_valid(req->limits->costs, costs_bytes))) {
            return LYNX_OVERFLOW;
        }
    }

    const ByteSpan ws_span[1] = {{workspace, workspace_bytes}};
    const ByteSpan req_spans[9] = {
        {&plan, sizeof(plan)},
        {req, sizeof(*req)},
        {req->targets, static_cast<size_t>(req->target_count) * sizeof(uint32_t)},
        {req->node_racks, racks_bytes},
        {req->limits, (req->limits != nullptr) ? sizeof(lynx_io_limits_t) : 0u},
        {(req->limits != nullptr) ? req->limits->regions : nullptr, regions_bytes},
        {(req->limits != nullptr) ? req->limits->resident : nullptr, resident_bytes},
        {(req->limits != nullptr) ? req->limits->costs : nullptr, costs_bytes},
        {out, sizeof(*out)},
    };
    if (spans_lists_overlap(ws_span, 1u, req_spans, 9u)) {
        return LYNX_OVERLAP;
    }
    size_t exact_cap_bytes = 0u;
    size_t sources_cap_bytes = 0u;
    size_t map_cap_bytes = 0u;
    if ((out->exact != nullptr &&
         (!detail::checked_mul_sz(out->exact_cap, sizeof(lynx_range_t), &exact_cap_bytes) ||
          !detail::addr_span_valid(out->exact, exact_cap_bytes))) ||
        (out->sources != nullptr &&
         (!detail::checked_mul_sz(out->sources_cap, sizeof(lynx_source_t), &sources_cap_bytes) ||
          !detail::addr_span_valid(out->sources, sources_cap_bytes))) ||
        (out->map != nullptr &&
         (!detail::checked_mul_sz(out->map_cap, sizeof(lynx_piece_t), &map_cap_bytes) ||
          !detail::addr_span_valid(out->map, map_cap_bytes)))) {
        return LYNX_OVERFLOW;
    }
    if ((out->exact != nullptr &&
         spans_overlap(workspace, workspace_bytes, out->exact, exact_cap_bytes)) ||
        (out->sources != nullptr &&
         spans_overlap(workspace, workspace_bytes, out->sources, sources_cap_bytes)) ||
        (out->map != nullptr &&
         spans_overlap(workspace, workspace_bytes, out->map, map_cap_bytes))) {
        return LYNX_OVERLAP;
    }

    // Also verify writable output spans (out, out->exact, out->sources, out->map)
    // do not overlap caller's const plan, req, or req->targets!
    const ByteSpan out_spans[4] = {
        {out, sizeof(*out)},
        {out->exact, (out->exact != nullptr) ? exact_cap_bytes : 0u},
        {out->sources, (out->sources != nullptr) ? sources_cap_bytes : 0u},
        {out->map, (out->map != nullptr) ? map_cap_bytes : 0u},
    };
    const ByteSpan plan_req_spans[3] = {
        {&plan, sizeof(plan)},
        {req, sizeof(*req)},
        {req->targets, static_cast<size_t>(req->target_count) * sizeof(uint32_t)},
    };
    if (spans_lists_overlap(out_spans, 4u, plan_req_spans, 3u)) {
        return LYNX_OVERLAP;
    }

    const bool is_default_4k = (req->limits == nullptr &&
                                req->request_flags == 0u &&
                                req->node_racks == nullptr);
    if (is_default_4k) {
        const LynxResult ov_rc = validate_fast_coalesce_outputs(
            out, exact_cap_bytes, sources_cap_bytes, map_cap_bytes);
        if (ov_rc != LYNX_SUCCESS) {
            return ov_rc;
        }
    }

    const bool force_full = (req->method == LYNX_FULL);

    // Ultra-fast zero-copy single-pass default 4 KiB path for F2 p=4369 (sub_bytes < 4096):
    // skips writing & copying ~80,000 intermediate raw_ranges (~1.9 MiB)!
    if (is_default_4k && !force_full && req->target_count == 1u &&
        plan.profile == LYNX_PROFILE_CYCLIC_F2_4369 &&
        f2_supports_sub_k_single_repair(plan.impl.f2) &&
        sub_bytes < 4096u) {
        return fast_default_4k_f2_4369(plan.impl.f2, targets_local[0], sub_bytes, shard_bytes, out);
    }

    uint8_t* ws_u8 = static_cast<uint8_t*>(workspace);
    lynx_range_t* raw_ranges = start_range_array(ws_u8 + lay.ranges_off, lay.max_raw_ranges);
    size_t raw_count = 0u;

    if (!force_full && req->target_count == 1u && is_dft_profile(plan.profile)) {
        DftHelperReadPlan* h_plans = start_dft_helper_array(ws_u8 + lay.dft_helpers_off, plan.n);
        DftExtent* ext_buf = start_dft_extent_array(ws_u8 + lay.dft_extents_off, lay.dft_max_extents);
        uint32_t h_cnt = 0u;
        size_t e_cnt = 0u;
        const LynxResult pr = dft_plan_single_repair(
            plan.impl.dft, targets_local[0], h_plans, ext_buf, lay.dft_max_extents,
            &h_cnt, &e_cnt, nullptr, nullptr);
        if (pr != LYNX_SUCCESS) {
            return pr;
        }
        for (uint32_t h = 0u; h < h_cnt; ++h) {
            for (uint32_t e = 0u; e < h_plans[h].extent_count; ++e) {
                const DftExtent& ext = ext_buf[h_plans[h].extent_offset + e];
                lynx_range_t r{};
                r.node = h_plans[h].node;
                r.role = LYNX_STORED;
                r.off  = static_cast<uint64_t>(ext.start_phys) * static_cast<uint64_t>(sub_bytes);
                r.len  = static_cast<uint64_t>(ext.count) * static_cast<uint64_t>(sub_bytes);
                raw_ranges[raw_count++] = r;
            }
        }
    } else if (!force_full && req->target_count == 1u && is_f2_profile(plan.profile) &&
               f2_supports_sub_k_single_repair(plan.impl.f2)) {
        emit_f2_single_raw_ranges(plan.impl.f2, targets_local[0], sub_bytes, shard_bytes,
                                  raw_ranges, &raw_count);
    } else if (!force_full && req->target_count == 1u && is_t16_profile(plan.profile)) {
        const uint32_t t = targets_local[0];
        const uint32_t g = t16_ext_group(t);
        for (uint32_t j = 0u; j < kT16N; ++j) {
            if (j == t) {
                continue;
            }
            lynx_range_t r{};
            r.node = j;
            r.role = LYNX_STORED;
            if (t16_ext_group(j) == g) {
                r.off = 0u;
                r.len = static_cast<uint64_t>(shard_bytes);
            } else {
                r.off = static_cast<uint64_t>(g) * static_cast<uint64_t>(sub_bytes);
                r.len = static_cast<uint64_t>(sub_bytes);
            }
            raw_ranges[raw_count++] = r;
        }
    } else if (!force_full && req->target_count == 2u && is_t16_profile(plan.profile)) {
        const uint32_t t1 = targets_local[0];
        const uint32_t t2 = targets_local[1];
        const uint32_t g1 = t16_ext_group(t1);
        const uint32_t g2 = t16_ext_group(t2);
        if (g1 != g2) {
            for (uint32_t j = 0u; j < kT16N; ++j) {
                if (j == t1 || j == t2) {
                    continue;
                }
                const uint32_t gj = t16_ext_group(j);
                uint16_t pm = 0u;
                if (gj == g1 || gj == g2) {
                    pm = 0xFFFFu;
                } else {
                    pm = static_cast<uint16_t>((uint16_t{1u} << g1) | (uint16_t{1u} << g2));
                }
                emit_contiguous_bitmask_ranges(j, pm, sub_bytes, raw_ranges, &raw_count);
            }
        } else {
            uint16_t masks[kT16N];
            build_t16_same_group_plane_masks(t1, t2, masks);
            for (uint32_t j = 0u; j < kT16N; ++j) {
                if (masks[j] != 0u) {
                    emit_contiguous_bitmask_ranges(j, masks[j], sub_bytes, raw_ranges, &raw_count);
                }
            }
        }
    } else if (!force_full && is_t16_profile(plan.profile) &&
               t16_targets_distinct_groups(targets_local, req->target_count, nullptr)) {
        uint16_t g_mask = 0u;
        (void)t16_targets_distinct_groups(targets_local, req->target_count, &g_mask);
        for (uint32_t j = 0u; j < kT16N; ++j) {
            if (is_target[j] != 0u) {
                continue;
            }
            const uint32_t gj = t16_ext_group(j);
            const uint16_t pm = (((g_mask >> gj) & 1u) != 0u) ? uint16_t{0xFFFFu} : g_mask;
            emit_contiguous_bitmask_ranges(j, pm, sub_bytes, raw_ranges, &raw_count);
        }
    } else {
        // Full-shard MDS repair: emit all surviving nodes [0, shard_bytes).
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (is_target[j] != 0u) {
                continue;
            }
            lynx_range_t r{};
            r.node = j;
            r.role = LYNX_STORED;
            r.off  = 0u;
            r.len  = static_cast<uint64_t>(shard_bytes);
            raw_ranges[raw_count++] = r;
        }
    }

    if (is_default_4k && raw_count > 0u) {
        return fast_default_4k_coalesce(raw_ranges, raw_count, plan.n, out);
    }

    lynx_internal::io::CoalesceRequest creq{};
    creq.ranges          = raw_ranges;
    creq.range_count     = raw_count;
    creq.limits          = req->limits;
    creq.shard_bytes     = static_cast<uint64_t>(shard_bytes);
    creq.request_flags   = req->request_flags;
    creq.reserved        = 0u;
    creq.node_racks      = req->node_racks;
    creq.node_rack_count = req->node_rack_count;

    return lynx_internal::io::coalesce_io_ranges(
        &creq, ws_u8 + lay.coal_scratch_off, lay.coal_scratch_bytes, out);
}

LynxResult cyclic_engine_repair_impl(const CyclicEnginePlan& plan,
                                     const uint32_t*         targets,
                                     uint32_t                target_count,
                                     const uint8_t* const*   shards,
                                     uint8_t* const*         target_outs,
                                     size_t                  shard_bytes,
                                     bool                    verify_witness,
                                     const lynx_integrity_t* auth,
                                     void*                   workspace,
                                     size_t                  workspace_bytes,
                                     uint64_t*               out_logical_bytes_read,
                                     const lynx_exec_t*      exec_ro) noexcept {
    if (!plan_valid(plan) || shards == nullptr || target_outs == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    size_t sub_bytes = 0u;
    const LynxResult sz_rc = check_engine_shard_bytes(plan, shard_bytes, &sub_bytes);
    if (sz_rc != LYNX_SUCCESS) {
        return sz_rc;
    }

    uint32_t targets_local[kMaxParity];
    uint8_t  is_target[kMaxNodes];
    const LynxResult t_rc = validate_distinct_targets(
        plan, targets, target_count, targets_local, is_target);
    if (t_rc != LYNX_SUCCESS) {
        return t_rc;
    }

    if (verify_witness) {
        if (target_count != 1u || !is_dft_profile(plan.profile) || !plan.impl.dft.has_witness) {
            return LYNX_UNSUPPORTED;
        }
    }

    const LynxResult auth_rc = validate_leaf_auth_header(auth, target_count);
    if (auth_rc != LYNX_SUCCESS) {
        return auth_rc;
    }

    size_t staged_stride = 0u;
    size_t staged_total = 0u;
    const size_t rep_ws = backend_repair_ws_bytes(plan);
    const size_t dec_ws = backend_decode_ws_bytes(plan);
    const size_t b_ws = (rep_ws > dec_ws) ? rep_ws : dec_ws;
    size_t req_ws = 0u;
    if (!detail::checked_align64_sz(shard_bytes, &staged_stride) ||
        !detail::checked_mul_sz(static_cast<size_t>(target_count), staged_stride, &staged_total) ||
        !detail::checked_add_sz(staged_total, b_ws, &req_ws)) {
        return LYNX_OVERFLOW;
    }
    if (workspace == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!is_aligned64(workspace)) {
        return LYNX_BAD_ALIGNMENT;
    }
    if (workspace_bytes < req_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    if (!detail::addr_span_valid(workspace, workspace_bytes) ||
        !detail::addr_span_valid(&plan, sizeof(plan)) ||
        !detail::addr_span_valid(plan.kt, sizeof(*plan.kt)) ||
        !detail::addr_span_valid(shards, static_cast<size_t>(plan.n) * sizeof(const uint8_t*)) ||
        !detail::addr_span_valid(target_outs, static_cast<size_t>(target_count) * sizeof(uint8_t*)) ||
        (out_logical_bytes_read != nullptr && !detail::addr_span_valid(out_logical_bytes_read, sizeof(uint64_t)))) {
        return LYNX_OVERFLOW;
    }

    const ByteSpan meta_in[8] = {
        {&plan, sizeof(plan)},
        {plan.kt, sizeof(*plan.kt)},
        {targets, static_cast<size_t>(target_count) * sizeof(uint32_t)},
        {shards, static_cast<size_t>(plan.n) * sizeof(const uint8_t*)},
        {target_outs, static_cast<size_t>(target_count) * sizeof(uint8_t*)},
        {auth, (auth != nullptr) ? sizeof(lynx_integrity_t) : 0u},
        {(auth != nullptr) ? auth->leaves : nullptr,
         (auth != nullptr) ? auth->leaf_count * sizeof(lynx_leaf_t) : 0u},
        {exec_ro, (exec_ro != nullptr) ? sizeof(lynx_exec_t) : 0u},
    };
    const ByteSpan meta_out[2] = {
        {workspace, workspace_bytes},
        {out_logical_bytes_read, (out_logical_bytes_read != nullptr) ? sizeof(uint64_t) : 0u},
    };
    if (spans_pairwise_overlap(meta_out, 2u) ||
        spans_lists_overlap(meta_out, 2u, meta_in, 8u)) {
        return LYNX_OVERLAP;
    }

    for (uint32_t i = 0u; i < target_count; ++i) {
        if (target_outs[i] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!detail::addr_span_valid(target_outs[i], shard_bytes)) {
            return LYNX_OVERFLOW;
        }
    }
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (is_target[j] != 0u) {
            continue;
        }
        if (shards[j] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!detail::addr_span_valid(shards[j], shard_bytes)) {
            return LYNX_OVERFLOW;
        }
        if (span_overlaps_any(shards[j], shard_bytes, meta_out, 2u)) {
            return LYNX_OVERLAP;
        }
    }
    for (uint32_t i = 0u; i < target_count; ++i) {
        if (span_overlaps_any(target_outs[i], shard_bytes, meta_out, 2u) ||
            span_overlaps_any(target_outs[i], shard_bytes, meta_in, 8u)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t k = i + 1u; k < target_count; ++k) {
            if (spans_overlap(target_outs[i], shard_bytes, target_outs[k], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (is_target[j] == 0u &&
                spans_overlap(target_outs[i], shard_bytes, shards[j], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }

    uint8_t* ws_u8 = static_cast<uint8_t*>(workspace);
    uint8_t* staged[kMaxParity];
    // Write directly to caller's target_outs on infallible sub-K paths when auth == nullptr
    // and !verify_witness (all preflight/overlap/pointer validation has already succeeded!).
    uint16_t t16_dist_gmask = 0u;
    const bool t16_dist_subk =
        is_t16_profile(plan.profile) &&
        t16_targets_distinct_groups(targets_local, target_count, &t16_dist_gmask);
    const bool can_direct_out =
        (auth == nullptr && !verify_witness) &&
        ((target_count == 1u &&
          (is_dft_profile(plan.profile) ||
           (is_f2_profile(plan.profile) && f2_supports_sub_k_single_repair(plan.impl.f2)) ||
           is_t16_profile(plan.profile))) ||
         (target_count == 2u && is_t16_profile(plan.profile)) ||
         t16_dist_subk);
    for (uint32_t i = 0u; i < target_count; ++i) {
        staged[i] = can_direct_out
                        ? target_outs[i]
                        : (ws_u8 + static_cast<size_t>(i) * staged_stride);
    }
    void* backend_ws = ws_u8 + staged_total;
    const size_t backend_ws_bytes = workspace_bytes - staged_total;

    uint64_t logical_bytes_read = 0u;
    LynxResult rec_rc = LYNX_INTERNAL_ERROR;

    if (target_count == 1u && is_dft_profile(plan.profile)) {
        uint64_t sub_read = 0u;
        rec_rc = detail::dft_repair_single_simd(
            plan.impl.dft, *plan.kt, targets_local[0], shards, staged[0],
            sub_bytes, verify_witness, &sub_read);
        logical_bytes_read = sub_read * static_cast<uint64_t>(sub_bytes);
    } else if (target_count == 1u && is_f2_profile(plan.profile) &&
               f2_supports_sub_k_single_repair(plan.impl.f2)) {
        uint64_t sub_read = 0u;
        rec_rc = detail::f2_repair_single_simd(
            plan.impl.f2, *plan.kt, targets_local[0], shards, staged[0],
            sub_bytes, backend_ws, backend_ws_bytes, &sub_read);
        logical_bytes_read = sub_read * static_cast<uint64_t>(sub_bytes);
    } else if ((target_count == 1u || target_count == 2u || t16_dist_subk) && is_t16_profile(plan.profile)) {
        // Shared helper_planes table across 1- and 2-target T16 repair keeps Clang -O0 frame < 16 KiB!
        const uint8_t* helper_planes[kT16N][kT16Alpha];
        uint32_t planes_read = 0u;
        if (target_count == 1u) {
            const uint32_t t = targets_local[0];
            const uint32_t g = t16_ext_group(t);
            for (uint32_t j = 0u; j < kT16N; ++j) {
                for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
                    if (j != t && (t16_ext_group(j) == g || pl == g)) {
                        helper_planes[j][pl] = shards[j] + static_cast<size_t>(pl) * sub_bytes;
                    } else {
                        helper_planes[j][pl] = nullptr;
                    }
                }
            }
            rec_rc = detail::t16_repair_single_planes_simd(
                plan.impl.t16, *plan.kt, t, helper_planes, staged[0],
                sub_bytes, backend_ws, backend_ws_bytes, &planes_read);
        } else if (target_count >= 3u) {
            for (uint32_t j = 0u; j < kT16N; ++j) {
                const bool is_peer = (((t16_dist_gmask >> t16_ext_group(j)) & 1u) != 0u);
                for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
                    const bool need = (is_target[j] == 0u) &&
                                      (is_peer || (((t16_dist_gmask >> pl) & 1u) != 0u));
                    helper_planes[j][pl] = need
                        ? (shards[j] + static_cast<size_t>(pl) * sub_bytes)
                        : nullptr;
                }
            }
            rec_rc = detail::t16_repair_distinct_groups_planes_simd(
                plan.impl.t16, *plan.kt, targets_local, target_count, helper_planes,
                staged, sub_bytes, backend_ws, backend_ws_bytes, &planes_read);
        } else {
            const uint32_t t1 = targets_local[0];
            const uint32_t t2 = targets_local[1];
            const uint32_t g1 = t16_ext_group(t1);
            const uint32_t g2 = t16_ext_group(t2);
            if (g1 != g2) {
                for (uint32_t j = 0u; j < kT16N; ++j) {
                    const uint32_t gj = t16_ext_group(j);
                    for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
                        const bool need = (j != t1 && j != t2) &&
                                          (gj == g1 || gj == g2 || pl == g1 || pl == g2);
                        helper_planes[j][pl] = need
                            ? (shards[j] + static_cast<size_t>(pl) * sub_bytes)
                            : nullptr;
                    }
                }
                rec_rc = detail::t16_repair_two_cross_group_planes_simd(
                    plan.impl.t16, *plan.kt, t1, t2, helper_planes, staged[0], staged[1],
                    sub_bytes, backend_ws, backend_ws_bytes, &planes_read);
            } else {
                uint16_t masks[kT16N];
                build_t16_same_group_plane_masks(t1, t2, masks);
                for (uint32_t j = 0u; j < kT16N; ++j) {
                    for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
                        const bool need = (((masks[j] >> pl) & 1u) != 0u);
                        helper_planes[j][pl] = need
                            ? (shards[j] + static_cast<size_t>(pl) * sub_bytes)
                            : nullptr;
                    }
                }
                rec_rc = detail::t16_repair_two_same_group_planes_simd(
                    plan.impl.t16, *plan.kt, t1, t2, helper_planes, staged[0], staged[1],
                    sub_bytes, backend_ws, backend_ws_bytes, &planes_read);
            }
        }
        logical_bytes_read = static_cast<uint64_t>(planes_read) * static_cast<uint64_t>(sub_bytes);
    } else {
        // Multi-erasure / full-MDS fallback into staged target buffers.
        if (is_dft_profile(plan.profile)) {
            rec_rc = detail::dft_decode_erasures_staged_simd(
                plan.impl.dft, *plan.kt, shards, targets_local, target_count,
                sub_bytes, staged, backend_ws, backend_ws_bytes, false);
        } else if (is_f2_profile(plan.profile)) {
            rec_rc = detail::f2_decode_erasures_staged_simd(
                plan.impl.f2, *plan.kt, shards, targets_local, target_count,
                sub_bytes, staged, backend_ws, backend_ws_bytes, false);
        } else {
            rec_rc = detail::t16_decode_erasures_staged_simd(
                plan.impl.t16, *plan.kt, shards, targets_local, target_count,
                sub_bytes, staged, backend_ws, backend_ws_bytes, false);
        }
        logical_bytes_read = static_cast<uint64_t>(plan.n - target_count) *
                             static_cast<uint64_t>(shard_bytes);
    }

    if (rec_rc != LYNX_SUCCESS) {
        return rec_rc;
    }

    const LynxResult c_rc = commit_repaired_targets(
        plan, targets_local, target_count, staged, target_outs, shard_bytes, auth);
    if (c_rc != LYNX_SUCCESS) {
        return c_rc;
    }

    if (out_logical_bytes_read != nullptr) {
        *out_logical_bytes_read = logical_bytes_read;
    }
    return LYNX_SUCCESS;
}

LynxResult cyclic_engine_repair(const CyclicEnginePlan& plan,
                                const uint32_t*         targets,
                                uint32_t                target_count,
                                const uint8_t* const*   shards,
                                uint8_t* const*         target_outs,
                                size_t                  shard_bytes,
                                bool                    verify_witness,
                                const lynx_integrity_t* auth,
                                void*                   workspace,
                                size_t                  workspace_bytes,
                                uint64_t*               out_logical_bytes_read) noexcept {
    return cyclic_engine_repair_impl(
        plan, targets, target_count, shards, target_outs, shard_bytes,
        verify_witness, auth, workspace, workspace_bytes, out_logical_bytes_read, nullptr);
}

LynxResult cyclic_engine_repair_from_sources_impl(
    const CyclicEnginePlan&                   plan,
    const uint32_t*                           targets,
    uint32_t                                  target_count,
    const lynx_internal::io::CoalesceOutputs* io_plan,
    const lynx_ro_t*                          source_buffers,
    size_t                                    source_count,
    uint8_t* const*                           target_outs,
    size_t                                    shard_bytes,
    bool                                      verify_witness,
    const lynx_integrity_t*                   auth,
    void*                                     workspace,
    size_t                                    workspace_bytes,
    const lynx_exec_t*                        exec_ro) noexcept {
    if (!plan_valid(plan) || io_plan == nullptr || target_outs == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    size_t sub_bytes = 0u;
    const LynxResult sz_rc = check_engine_shard_bytes(plan, shard_bytes, &sub_bytes);
    if (sz_rc != LYNX_SUCCESS) {
        return sz_rc;
    }

    uint32_t targets_local[kMaxParity];
    uint8_t  is_target[kMaxNodes];
    const LynxResult t_rc = validate_distinct_targets(
        plan, targets, target_count, targets_local, is_target);
    if (t_rc != LYNX_SUCCESS) {
        return t_rc;
    }

    if (verify_witness) {
        if (target_count != 1u || !is_dft_profile(plan.profile) || !plan.impl.dft.has_witness) {
            return LYNX_UNSUPPORTED;
        }
    }

    const LynxResult auth_rc = validate_leaf_auth_header(auth, target_count);
    if (auth_rc != LYNX_SUCCESS) {
        return auth_rc;
    }

    FromSourcesWsLayout lay{};
    const LynxResult lay_rc = compute_from_sources_ws_layout(
        plan, target_count, io_plan, shard_bytes, &lay);
    if (lay_rc != LYNX_SUCCESS) {
        return lay_rc;
    }
    if (source_count != io_plan->source_count ||
        (source_count > 0u && source_buffers == nullptr)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (workspace == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!is_aligned64(workspace)) {
        return LYNX_BAD_ALIGNMENT;
    }
    if (workspace_bytes < lay.total_bytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    size_t source_bufs_bytes = 0u;
    if (!detail::checked_mul_sz(source_count, sizeof(lynx_ro_t), &source_bufs_bytes)) {
        return LYNX_OVERFLOW;
    }
    if (!detail::addr_span_valid(workspace, workspace_bytes) ||
        !detail::addr_span_valid(&plan, sizeof(plan)) ||
        !detail::addr_span_valid(plan.kt, sizeof(*plan.kt)) ||
        (source_count > 0u && !detail::addr_span_valid(source_buffers, source_bufs_bytes)) ||
        !detail::addr_span_valid(target_outs, static_cast<size_t>(target_count) * sizeof(uint8_t*))) {
        return LYNX_OVERFLOW;
    }

    const ByteSpan meta_in[12] = {
        {&plan, sizeof(plan)},
        {plan.kt, sizeof(*plan.kt)},
        {targets, static_cast<size_t>(target_count) * sizeof(uint32_t)},
        {io_plan, sizeof(*io_plan)},
        {io_plan->exact, lay.exact_arr_bytes},
        {io_plan->sources, lay.sources_arr_bytes},
        {io_plan->map, lay.map_arr_bytes},
        {(source_count > 0u) ? source_buffers : nullptr, source_bufs_bytes},
        {target_outs, static_cast<size_t>(target_count) * sizeof(uint8_t*)},
        {auth, (auth != nullptr) ? sizeof(lynx_integrity_t) : 0u},
        {(auth != nullptr) ? auth->leaves : nullptr,
         (auth != nullptr) ? auth->leaf_count * sizeof(lynx_leaf_t) : 0u},
        {exec_ro, (exec_ro != nullptr) ? sizeof(lynx_exec_t) : 0u},
    };
    const ByteSpan ws_span[1] = {{workspace, workspace_bytes}};
    if (spans_lists_overlap(ws_span, 1u, meta_in, 12u)) {
        return LYNX_OVERLAP;
    }

    for (size_t s = 0u; s < source_count; ++s) {
        if (source_buffers[s].bytes != io_plan->sources[s].len) {
            return LYNX_INVALID_SIZE;
        }
        if (source_buffers[s].bytes > 0u && source_buffers[s].data == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!detail::addr_span_valid(source_buffers[s].data, source_buffers[s].bytes)) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(source_buffers[s].data, source_buffers[s].bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
    }
    for (uint32_t i = 0u; i < target_count; ++i) {
        if (target_outs[i] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!detail::addr_span_valid(target_outs[i], shard_bytes)) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(target_outs[i], shard_bytes, workspace, workspace_bytes) ||
            span_overlaps_any(target_outs[i], shard_bytes, meta_in, 12u)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t k = i + 1u; k < target_count; ++k) {
            if (target_outs[k] != nullptr &&
                spans_overlap(target_outs[i], shard_bytes, target_outs[k], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
        for (size_t s = 0u; s < source_count; ++s) {
            if (spans_overlap(target_outs[i], shard_bytes,
                              source_buffers[s].data, source_buffers[s].bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }

    uint8_t* ws_u8 = static_cast<uint8_t*>(workspace);
    uint8_t* staged[kMaxParity];
    for (uint32_t i = 0u; i < target_count; ++i) {
        staged[i] = ws_u8 + lay.staged_off + static_cast<size_t>(i) * lay.staged_stride;
    }
    void* backend_ws = ws_u8 + lay.backend_off;
    const size_t backend_ws_bytes = lay.backend_bytes;

    // Fast 1:1 direct-mapped path (zero sub_grid 2.6 MiB memmove/zero, zero slot_meta 1.28 MiB!):
    if (lay.fast_all_direct) {
        LynxResult fast_rc = LYNX_INTERNAL_ERROR;
        if (try_repair_from_sources_direct(
                plan, targets_local, target_count, is_target, io_plan, source_buffers,
                staged, target_outs, shard_bytes, sub_bytes, verify_witness, auth,
                backend_ws, backend_ws_bytes, &fast_rc)) {
            return fast_rc;
        }
    }

    // Start C++20 P0593R6 implicit-lifetime typed arrays cleanly in workspace (0 COMDAT at -O0).
    const size_t total_sub_ptrs = static_cast<size_t>(plan.n) * static_cast<size_t>(plan.alpha);
    const uint8_t** sub_grid = start_u8_ptr_array(ws_u8 + lay.subpkt_ptrs_off, total_sub_ptrs);
    for (size_t i = 0u; i < total_sub_ptrs; ++i) {
        sub_grid[i] = nullptr;
    }

    size_t* slot_counts = start_size_array(ws_u8 + lay.slot_meta_off, 2u * io_plan->exact_count);
    size_t* slot_first = slot_counts + io_plan->exact_count;

    // Reject any exact[] on a target node or overlapping/duplicate exact[] on the same node.
    if (!exact_ranges_disjoint_and_nontarget(
            io_plan->exact, io_plan->exact_count, is_target, slot_counts)) {
        return LYNX_BAD_SLICE;
    }

    // Count map pieces per exact slot and remember first map index for O(1) sorted lookup.
    for (size_t e = 0u; e < io_plan->exact_count; ++e) {
        slot_counts[e] = 0u;
        slot_first[e]  = SIZE_MAX;
    }
    for (size_t m = 0u; m < io_plan->map_count; ++m) {
        const size_t sl = static_cast<size_t>(io_plan->map[m].slot);
        if (slot_counts[sl] == 0u) {
            slot_first[sl] = m;
        }
        slot_counts[sl] += 1u;
    }

    // Track whole contiguous shards [0, shard_bytes) if available for full-MDS fallback.
    const uint8_t* whole_shards[kMaxNodes];
    for (uint32_t j = 0u; j < plan.n; ++j) {
        whole_shards[j] = nullptr;
    }

    uint8_t* asm_cursor = ws_u8 + lay.asm_off;
    size_t asm_used = 0u;

    for (size_t e = 0u; e < io_plan->exact_count; ++e) {
        const lynx_range_t& er = io_plan->exact[e];
        const size_t cnt = slot_counts[e];
        if (cnt == 0u) {
            return LYNX_BAD_SLICE;
        }

        const uint8_t* exact_ptr = nullptr;
        if (cnt == 1u) {
            const lynx_piece_t& mp = io_plan->map[slot_first[e]];
            if (mp.slot_off != 0u || mp.len != er.len) {
                return LYNX_BAD_SLICE;
            }
            if (mp.buffer == LYNX_ZERO) {
                size_t aligned_len = 0u;
                (void)detail::checked_align64_sz(static_cast<size_t>(er.len), &aligned_len);
                if (asm_used + aligned_len > lay.asm_bytes) {
                    return LYNX_INTERNAL_ERROR;
                }
                uint8_t* dst = asm_cursor + asm_used;
                memset(dst, 0, static_cast<size_t>(er.len));
                asm_used += aligned_len;
                exact_ptr = dst;
            } else {
                const uint8_t* src_base = static_cast<const uint8_t*>(source_buffers[mp.buffer].data);
                exact_ptr = src_base + static_cast<size_t>(mp.buffer_off);
            }
        } else {
            // Multi-piece exact range: verify exact contiguous non-overlapping coverage
            // of [0, er.len) and assemble into workspace.
            size_t aligned_len = 0u;
            (void)detail::checked_align64_sz(static_cast<size_t>(er.len), &aligned_len);
            if (asm_used + aligned_len > lay.asm_bytes) {
                return LYNX_INTERNAL_ERROR;
            }
            uint8_t* dst = asm_cursor + asm_used;
            uint64_t covered = 0u;
            size_t matched = 0u;
            size_t hint = slot_first[e];
            while (covered < er.len) {
                size_t found = SIZE_MAX;
                if (hint < io_plan->map_count &&
                    io_plan->map[hint].slot == e &&
                    io_plan->map[hint].slot_off == covered) {
                    found = hint;
                    ++hint;
                } else {
                    for (size_t m = slot_first[e]; m < io_plan->map_count; ++m) {
                        if (io_plan->map[m].slot == e && io_plan->map[m].slot_off == covered) {
                            found = m;
                            hint = m + 1u;
                            break;
                        }
                    }
                }
                if (found == SIZE_MAX) {
                    return LYNX_BAD_SLICE;
                }
                const lynx_piece_t& mp = io_plan->map[found];
                if (mp.len == 0u || mp.len > er.len - covered) {
                    return LYNX_BAD_SLICE;
                }
                if (mp.buffer == LYNX_ZERO) {
                    memset(dst + static_cast<size_t>(covered), 0, static_cast<size_t>(mp.len));
                } else {
                    const uint8_t* src_base =
                        static_cast<const uint8_t*>(source_buffers[mp.buffer].data);
                    memcpy(dst + static_cast<size_t>(covered),
                           src_base + static_cast<size_t>(mp.buffer_off),
                           static_cast<size_t>(mp.len));
                }
                covered += mp.len;
                ++matched;
            }
            if (matched != cnt) {
                return LYNX_BAD_SLICE;
            }
            asm_used += aligned_len;
            exact_ptr = dst;
        }

        if (er.off == 0u && er.len == static_cast<uint64_t>(shard_bytes)) {
            whole_shards[er.node] = exact_ptr;
        }

        // Populate every complete subpacket contained inside [er.off, er.off + er.len).
        const uint64_t sb = static_cast<uint64_t>(sub_bytes);
        const uint64_t u_begin = (er.off == 0u) ? 0u : (1u + (er.off - 1u) / sb);
        const uint64_t u_end = (er.off + er.len) / sb;
        const uint8_t** node_row = sub_grid + static_cast<size_t>(er.node) * plan.alpha;
        for (uint64_t u = u_begin; u < u_end && u < static_cast<uint64_t>(plan.alpha); ++u) {
            const uint64_t rel_off = u * sb - er.off;
            node_row[static_cast<size_t>(u)] = exact_ptr + static_cast<size_t>(rel_off);
        }
    }

    LynxResult rec_rc = LYNX_INTERNAL_ERROR;

    // Check if every surviving node has a whole shard [0, shard_bytes) available.
    bool have_all_whole_survivors = true;
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (is_target[j] == 0u && whole_shards[j] == nullptr) {
            have_all_whole_survivors = false;
            break;
        }
    }

    if (target_count == 1u && is_dft_profile(plan.profile)) {
        const uint8_t* const* helper_rows[kMaxNodes];
        for (uint32_t j = 0u; j < plan.n; ++j) {
            helper_rows[j] = (j == targets_local[0])
                ? nullptr
                : (sub_grid + static_cast<size_t>(j) * plan.alpha);
        }
        rec_rc = detail::dft_repair_single_subpackets_simd(
            plan.impl.dft, *plan.kt, targets_local[0], helper_rows, staged[0],
            sub_bytes, verify_witness, nullptr);
        if (rec_rc == LYNX_INVALID_ARGUMENT) {
            rec_rc = LYNX_BAD_SLICE;
        }
    } else if (target_count == 1u && is_f2_profile(plan.profile) &&
               f2_supports_sub_k_single_repair(plan.impl.f2)) {
        rec_rc = repair_from_sources_f2_single(
            plan, targets_local[0], sub_grid, whole_shards, staged[0],
            sub_bytes, backend_ws, backend_ws_bytes);
    } else if (is_t16_profile(plan.profile) &&
               (target_count == 1u || target_count == 2u ||
                t16_targets_distinct_groups(targets_local, target_count, nullptr))) {
        rec_rc = repair_from_sources_t16_subk(
            plan, targets_local, target_count, sub_grid, staged, sub_bytes, backend_ws, backend_ws_bytes);
    } else {
        if (!have_all_whole_survivors) {
            return LYNX_BAD_SLICE;
        }
        if (is_dft_profile(plan.profile)) {
            rec_rc = detail::dft_decode_erasures_staged_simd(
                plan.impl.dft, *plan.kt, whole_shards, targets_local, target_count,
                sub_bytes, staged, backend_ws, backend_ws_bytes, false);
        } else if (is_f2_profile(plan.profile)) {
            rec_rc = detail::f2_decode_erasures_staged_simd(
                plan.impl.f2, *plan.kt, whole_shards, targets_local, target_count,
                sub_bytes, staged, backend_ws, backend_ws_bytes, false);
        } else {
            rec_rc = detail::t16_decode_erasures_staged_simd(
                plan.impl.t16, *plan.kt, whole_shards, targets_local, target_count,
                sub_bytes, staged, backend_ws, backend_ws_bytes, false);
        }
    }

    if (rec_rc != LYNX_SUCCESS) {
        return rec_rc;
    }

    return commit_repaired_targets(
        plan, targets_local, target_count, staged, target_outs, shard_bytes, auth);
}

LynxResult cyclic_engine_repair_from_sources(
    const CyclicEnginePlan&                   plan,
    const uint32_t*                           targets,
    uint32_t                                  target_count,
    const lynx_internal::io::CoalesceOutputs* io_plan,
    const lynx_ro_t*                          source_buffers,
    size_t                                    source_count,
    uint8_t* const*                           target_outs,
    size_t                                    shard_bytes,
    bool                                      verify_witness,
    const lynx_integrity_t*                   auth,
    void*                                     workspace,
    size_t                                    workspace_bytes) noexcept {
    return cyclic_engine_repair_from_sources_impl(
        plan, targets, target_count, io_plan, source_buffers, source_count,
        target_outs, shard_bytes, verify_witness, auth, workspace, workspace_bytes, nullptr);
}

LynxResult cyclic_engine_decode_impl(const CyclicEnginePlan& plan,
                                     uint8_t* const*         shards,
                                     const uint32_t*         erasure_pos,
                                     uint32_t                erasure_count,
                                     size_t                  shard_bytes,
                                     LynxEcMode              ec_mode,
                                     bool                    allow_silent_errors,
                                     const lynx_integrity_t* auth,
                                     void*                   workspace,
                                     size_t                  workspace_bytes,
                                     uint32_t*               out_err_pos,
                                     uint32_t*               out_err_count,
                                     const lynx_exec_t*      exec_ro) noexcept {
    if (!plan_valid(plan) || shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }

    // Mandatory A3 pre-read authentication gate BEFORE reading any payload byte!
    const LynxResult auth_rc = lynx_internal::integrity::validate_ec_auth_preread(ec_mode, auth);
    if (auth_rc != LYNX_SUCCESS) {
        return auth_rc;
    }
    if (ec_mode == LYNX_EC_AUTH_MK || ec_mode == LYNX_EC_AUTH_PMDS) {
        return LYNX_UNSUPPORTED;
    }
    if (allow_silent_errors && is_t16_profile(plan.profile)) {
        return LYNX_UNSUPPORTED;
    }
    if (allow_silent_errors && out_err_count == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }

    size_t sub_bytes = 0u;
    const LynxResult sz_rc = check_engine_shard_bytes(plan, shard_bytes, &sub_bytes);
    if (sz_rc != LYNX_SUCCESS) {
        return sz_rc;
    }

    if ((erasure_pos == nullptr) != (erasure_count == 0u)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (erasure_count > plan.r || erasure_count > kMaxParity) {
        return LYNX_UNCORRECTABLE;
    }

    uint32_t eras_local[kMaxParity];
    uint8_t  is_erased[kMaxNodes];
    memset(is_erased, 0, plan.n);
    if (erasure_count > 0u) {
        if (!detail::addr_span_valid(erasure_pos, static_cast<size_t>(erasure_count) * sizeof(uint32_t))) {
            return LYNX_OVERFLOW;
        }
        for (uint32_t i = 0u; i < erasure_count; ++i) {
            const uint32_t e = erasure_pos[i];
            if (e >= plan.n) {
                return LYNX_INVALID_ARGUMENT;
            }
            if (is_erased[e] != 0u) {
                return LYNX_DUPLICATE;
            }
            is_erased[e] = 1u;
            eras_local[i] = e;
        }
    }

    size_t staged_stride = 0u;
    size_t staged_total = 0u;
    size_t req_ws = 0u;
    const size_t b_ws = backend_decode_ws_bytes(plan);
    if (!detail::checked_align64_sz(shard_bytes, &staged_stride) ||
        !detail::checked_mul_sz(static_cast<size_t>(plan.r), staged_stride, &staged_total) ||
        !detail::checked_add_sz(staged_total, b_ws, &req_ws)) {
        return LYNX_OVERFLOW;
    }
    if (workspace == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!is_aligned64(workspace)) {
        return LYNX_BAD_ALIGNMENT;
    }
    if (workspace_bytes < req_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const uint32_t max_errs = allow_silent_errors ? ((plan.r - erasure_count) / 2u) : 0u;
    const size_t err_pos_bytes = (out_err_pos != nullptr && max_errs > 0u)
                                     ? static_cast<size_t>(max_errs) * sizeof(uint32_t)
                                     : 0u;
    if (!detail::addr_span_valid(workspace, workspace_bytes) ||
        !detail::addr_span_valid(&plan, sizeof(plan)) ||
        !detail::addr_span_valid(plan.kt, sizeof(*plan.kt)) ||
        !detail::addr_span_valid(shards, static_cast<size_t>(plan.n) * sizeof(uint8_t*)) ||
        (auth != nullptr && !detail::addr_span_valid(auth, sizeof(lynx_integrity_t))) ||
        (out_err_count != nullptr && !detail::addr_span_valid(out_err_count, sizeof(uint32_t))) ||
        (err_pos_bytes > 0u && !detail::addr_span_valid(out_err_pos, err_pos_bytes))) {
        return LYNX_OVERFLOW;
    }

    const ByteSpan meta_in[6] = {
        {&plan, sizeof(plan)},
        {plan.kt, sizeof(*plan.kt)},
        {shards, static_cast<size_t>(plan.n) * sizeof(uint8_t*)},
        {erasure_pos, static_cast<size_t>(erasure_count) * sizeof(uint32_t)},
        {auth, (auth != nullptr) ? sizeof(lynx_integrity_t) : 0u},
        {exec_ro, (exec_ro != nullptr) ? sizeof(lynx_exec_t) : 0u},
    };
    const ByteSpan meta_out[3] = {
        {workspace, workspace_bytes},
        {out_err_count, (out_err_count != nullptr) ? sizeof(uint32_t) : 0u},
        {out_err_pos, err_pos_bytes},
    };
    if (spans_pairwise_overlap(meta_out, 3u) ||
        spans_lists_overlap(meta_out, 3u, meta_in, 6u)) {
        return LYNX_OVERLAP;
    }

    for (uint32_t i = 0u; i < plan.n; ++i) {
        if (shards[i] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!detail::addr_span_valid(shards[i], shard_bytes)) {
            return LYNX_OVERFLOW;
        }
    }
    for (uint32_t i = 0u; i < plan.n; ++i) {
        if (span_overlaps_any(shards[i], shard_bytes, meta_out, 3u)) {
            return LYNX_OVERLAP;
        }
        if (allow_silent_errors || is_erased[i] != 0u) {
            if (span_overlaps_any(shards[i], shard_bytes, meta_in, 6u)) {
                return LYNX_OVERLAP;
            }
            for (uint32_t j = 0u; j < plan.n; ++j) {
                if (j != i && spans_overlap(shards[i], shard_bytes, shards[j], shard_bytes)) {
                    return LYNX_OVERLAP;
                }
            }
        }
    }

    uint8_t* ws_u8 = static_cast<uint8_t*>(workspace);
    uint8_t* staged_pool[kMaxParity];
    for (uint32_t i = 0u; i < plan.r; ++i) {
        staged_pool[i] = ws_u8 + static_cast<size_t>(i) * staged_stride;
    }
    // Reclaim idle (plan.r - erasure_count) * staged_stride workspace when !allow_silent_errors
    // (+0 B API workspace; 100% disjoint from active staged_pool[0..erasure_count-1])!
    const size_t active_staged = allow_silent_errors
                                     ? staged_total
                                     : (static_cast<size_t>(erasure_count) * staged_stride);
    void* backend_ws = ws_u8 + active_staged;
    const size_t backend_ws_bytes = workspace_bytes - active_staged;

    const uint8_t* const* ro_shards = const_cast<const uint8_t* const*>(shards);
    lynx_ro_t staged_shards[kMaxNodes];
    lynx_rw_t caller_shards[kMaxNodes];
    for (uint32_t i = 0u; i < plan.n; ++i) {
        staged_shards[i].data  = shards[i];
        staged_shards[i].bytes = shard_bytes;
        caller_shards[i].data  = shards[i];
        caller_shards[i].bytes = shard_bytes;
    }

    lynx_mask_t commit_mask{};
    uint32_t real_err_pos[kMaxParity];
    uint32_t real_err_count = 0u;
    bool syndrome_is_zero = false;
    bool has_preverified_parity = false;
    LynxResult preverified_parity_rc = LYNX_SUCCESS;

    if (!allow_silent_errors) {
        if (erasure_count == 0u) {
            syndrome_is_zero = true;
        } else {
            LynxResult dec_rc = LYNX_INTERNAL_ERROR;
            if (is_dft_profile(plan.profile)) {
                dec_rc = detail::dft_decode_erasures_staged_simd(
                    plan.impl.dft, *plan.kt, ro_shards, eras_local, erasure_count,
                    sub_bytes, staged_pool, backend_ws, backend_ws_bytes, true);
            } else if (is_f2_profile(plan.profile)) {
                dec_rc = detail::f2_decode_erasures_staged_simd(
                    plan.impl.f2, *plan.kt, ro_shards, eras_local, erasure_count,
                    sub_bytes, staged_pool, backend_ws, backend_ws_bytes, true);
            } else {
                dec_rc = detail::t16_decode_erasures_staged_simd(
                    plan.impl.t16, *plan.kt, ro_shards, eras_local, erasure_count,
                    sub_bytes, staged_pool, backend_ws, backend_ws_bytes, true,
                    &has_preverified_parity, &preverified_parity_rc);
            }
            if (dec_rc != LYNX_SUCCESS) {
                return dec_rc;
            }
            for (uint32_t i = 0u; i < erasure_count; ++i) {
                const uint32_t node = eras_local[i];
                staged_shards[node].data  = staged_pool[i];
                staged_shards[node].bytes = shard_bytes;
                set_mask_bit(commit_mask, node);
            }
        }
    } else {
        uint32_t union_pos[kMaxParity];
        uint32_t union_count = 0u;
        LynxResult bdd_rc = LYNX_INTERNAL_ERROR;
        if (is_dft_profile(plan.profile)) {
            bdd_rc = detail::dft_decode_bdd_staged_simd(
                plan.impl.dft, *plan.kt, ro_shards, eras_local, erasure_count,
                sub_bytes, staged_pool, union_pos, &union_count,
                real_err_pos, &real_err_count, backend_ws, backend_ws_bytes);
        } else {
            bdd_rc = detail::f2_decode_bdd_staged_simd(
                plan.impl.f2, *plan.kt, ro_shards, eras_local, erasure_count,
                sub_bytes, staged_pool, union_pos, &union_count,
                real_err_pos, &real_err_count, backend_ws, backend_ws_bytes);
        }
        if (bdd_rc != LYNX_SUCCESS) {
            return bdd_rc;
        }

        uint8_t is_real_err[kMaxNodes];
        memset(is_real_err, 0, plan.n);
        for (uint32_t i = 0u; i < real_err_count; ++i) {
            is_real_err[real_err_pos[i]] = 1u;
        }
        for (uint32_t u = 0u; u < union_count; ++u) {
            const uint32_t node = union_pos[u];
            if (is_erased[node] != 0u || is_real_err[node] != 0u) {
                staged_shards[node].data  = staged_pool[u];
                staged_shards[node].bytes = shard_bytes;
                set_mask_bit(commit_mask, node);
            }
        }
        syndrome_is_zero = (erasure_count == 0u && real_err_count == 0u);
    }

    // Mandatory A3 Atomic Verify-Then-Commit:
    //   1. Checks non-commit survivors byte-identical
    //   2. Invokes full-lane SIMD parity replay (`cyclic_parity_verify_cb`)
    //   3. Whenever `auth != nullptr`, checks "LYNX-STRIPE-V1\0" SHA-256 EVEN IF syndrome_is_zero
    //   4. Commits `commit_mask` shards ONLY after every check passes!
    const CyclicVerifyCtx vctx{&plan, backend_ws, backend_ws_bytes, has_preverified_parity, preverified_parity_rc};
    const lynx_ro_t parity_ctx = {&vctx, sizeof(vctx)};
    const LynxResult vtc_rc = lynx_internal::integrity::verify_and_commit_stripe(
        ec_mode, plan.wire_hash, auth, syndrome_is_zero,
        plan.k, plan.n, shard_bytes,
        staged_shards, commit_mask, caller_shards,
        &cyclic_parity_verify_cb, parity_ctx);
    if (vtc_rc != LYNX_SUCCESS) {
        return vtc_rc;
    }

    // Publish error locations ONLY after VTC commit succeeded.
    if (out_err_count != nullptr) {
        *out_err_count = real_err_count;
    }
    if (out_err_pos != nullptr && real_err_count > 0u) {
        sort_u32_small(real_err_pos, real_err_count);
        for (uint32_t i = 0u; i < real_err_count; ++i) {
            out_err_pos[i] = real_err_pos[i];
        }
    }
    return LYNX_SUCCESS;
}

// ============================================================================
// Strip-Parallel (LX-MT) Engine Implementation (0 edits to DFT/T16 SIMD leaves)
// ============================================================================

LynxResult cyclic_engine_decode(const CyclicEnginePlan& plan,
                                uint8_t* const*         shards,
                                const uint32_t*         erasure_pos,
                                uint32_t                erasure_count,
                                size_t                  shard_bytes,
                                LynxEcMode              ec_mode,
                                bool                    allow_silent_errors,
                                const lynx_integrity_t* auth,
                                void*                   workspace,
                                size_t                  workspace_bytes,
                                uint32_t*               out_err_pos,
                                uint32_t*               out_err_count) noexcept {
    return cyclic_engine_decode_impl(
        plan, shards, erasure_pos, erasure_count, shard_bytes,
        ec_mode, allow_silent_errors, auth, workspace, workspace_bytes,
        out_err_pos, out_err_count, nullptr);
}

namespace {

struct alignas(64) CycMtStatusSlot {
    size_t     fail_tile;
    LynxResult fail_rc;
    uint32_t   has_tile0;
    uint64_t   tile0_units_read;
    uint32_t   all_preverified;
    LynxResult preverified_fail_rc;
    uint8_t    pad_bytes[64u - sizeof(size_t) - 2u * sizeof(LynxResult) - 2u * sizeof(uint32_t) - sizeof(uint64_t)];
};
static_assert(sizeof(CycMtStatusSlot) == 64u, "CycMtStatusSlot must occupy one 64B cache line");

struct CycMtGeometry {
    bool     use_mt;
    uint32_t eff_workers;
    size_t   sub_bytes;
    size_t   tile_sub_bytes;
    size_t   tile_shard_bytes;
    size_t   tile_count;
    size_t   ptr_block_bytes;
    size_t   stage_shards_per_worker;
    size_t   backend_ws_bytes;
    size_t   worker_stride_bytes;
    size_t   status_bytes;
    size_t   workers_pool_bytes;
};

LynxResult cyc_mt_validate_exec(const lynx_exec_t* exec, uint32_t* out_workers) noexcept {
    if (exec == nullptr) {
        *out_workers = 1u;
        return LYNX_SUCCESS;
    }
    if (!detail::addr_span_valid(exec, sizeof(lynx_exec_t))) {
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
    *out_workers = exec->workers;
    return LYNX_SUCCESS;
}

bool cyc_is_subk_repair(const CyclicEnginePlan& plan, uint32_t target_count) noexcept {
    if (target_count == 1u) {
        if (is_dft_profile(plan.profile) || is_t16_profile(plan.profile)) {
            return true;
        }
        if (is_f2_profile(plan.profile) && f2_supports_sub_k_single_repair(plan.impl.f2)) {
            return true;
        }
        return false;
    }
    if (target_count == 2u && is_t16_profile(plan.profile)) {
        return true;
    }
    return false;
}

LynxResult cyc_mt_compute_pool_geometry(
    const CyclicEnginePlan& plan,
    CyclicEngineOp          op,
    bool                    subk_mode,
    uint32_t                stage_targets,
    size_t                  shard_bytes,
    uint32_t                workers,
    CycMtGeometry*          out) noexcept {
    CycMtGeometry g{};
    size_t sub_bytes = 0u;
    const LynxResult sz_rc = check_engine_shard_bytes(plan, shard_bytes, &sub_bytes);
    if (sz_rc != LYNX_SUCCESS) {
        return sz_rc;
    }
    g.sub_bytes = sub_bytes;
    if (workers <= 1u || op == CYCLIC_OP_PLAN_REPAIR || op == CYCLIC_OP_DECODE_BDD) {
        g.use_mt      = false;
        g.eff_workers = 1u;
        *out          = g;
        return LYNX_SUCCESS;
    }

    const size_t sub_unit = (plan.alpha >= 1020u || sub_bytes < 128u) ? 16u : 64u;
    if (sub_bytes < 2u * sub_unit) {
        g.use_mt      = false;
        g.eff_workers = 1u;
        *out          = g;
        return LYNX_SUCCESS;
    }

    size_t max_tile_shard = 16384u;
    if (subk_mode) {
        max_tile_shard = 65536u;
    } else if (plan.alpha >= 1020u) {
        max_tile_shard = 65536u;
    }
    size_t max_tile_sub = (max_tile_shard / plan.alpha / sub_unit) * sub_unit;
    if (max_tile_sub < sub_unit) {
        max_tile_sub = sub_unit;
    }

    size_t target_tiles = static_cast<size_t>(workers);
    if (target_tiles <= (SIZE_MAX / 2u)) {
        target_tiles *= 2u;
    }
    size_t tile_sub = (sub_bytes / target_tiles / sub_unit) * sub_unit;
    if (tile_sub < sub_unit) {
        tile_sub = sub_unit;
    }
    if (tile_sub > max_tile_sub) {
        tile_sub = max_tile_sub;
    }
    if (tile_sub >= sub_bytes) {
        tile_sub = ((sub_bytes / 2u) / sub_unit) * sub_unit;
        if (tile_sub < sub_unit) {
            tile_sub = sub_unit;
        }
    }

    const size_t tile_count = (sub_bytes + tile_sub - 1u) / tile_sub;
    const uint32_t eff_w = (static_cast<size_t>(workers) < tile_count)
                               ? workers
                               : static_cast<uint32_t>(tile_count);
    if (eff_w <= 1u) {
        g.use_mt      = false;
        g.eff_workers = 1u;
        *out          = g;
        return LYNX_SUCCESS;
    }

    size_t tile_shard_raw = 0u;
    size_t tile_shard_a64 = 0u;
    if (!detail::checked_mul_sz(static_cast<size_t>(plan.alpha), tile_sub, &tile_shard_raw) ||
        !detail::checked_align64_sz(tile_shard_raw, &tile_shard_a64)) {
        return LYNX_OVERFLOW;
    }

    size_t ptr_cnt = 0u;
    size_t stage_shards = 0u;
    size_t b_ws = 0u;
    if (op == CYCLIC_OP_ENCODE) {
        ptr_cnt      = static_cast<size_t>(plan.k + plan.r);
        stage_shards = static_cast<size_t>(plan.k + plan.r);
        b_ws         = backend_encode_ws_bytes(plan);
    } else if (op == CYCLIC_OP_VERIFY) {
        ptr_cnt      = static_cast<size_t>(plan.n);
        stage_shards = static_cast<size_t>(plan.n);
        b_ws         = backend_verify_ws_bytes(plan);
    } else if (op == CYCLIC_OP_REPAIR && subk_mode) {
        // Zero-copy helper subpacket pointers + only 1 or 2 output tile shards!
        ptr_cnt      = static_cast<size_t>(plan.n) * static_cast<size_t>(plan.alpha) +
                       static_cast<size_t>(plan.n) + static_cast<size_t>(stage_targets);
        stage_shards = static_cast<size_t>(stage_targets);
        b_ws         = backend_repair_ws_bytes(plan);
    } else {
        const size_t rep_ws = backend_repair_ws_bytes(plan);
        const size_t dec_ws = backend_decode_ws_bytes(plan);
        const size_t ver_ws = backend_verify_ws_bytes(plan);
        b_ws = (op == CYCLIC_OP_REPAIR)
                   ? ((rep_ws > dec_ws) ? rep_ws : dec_ws)
                   : ((dec_ws > ver_ws) ? dec_ws : ver_ws);
        // Reserve max(subk ptrs, full-MDS ptrs) & full-MDS n + r tile shards when Worst-Case sizing.
        const size_t subk_ptrs = static_cast<size_t>(plan.n) * static_cast<size_t>(plan.alpha) +
                                 static_cast<size_t>(plan.n) + static_cast<size_t>(plan.r);
        const size_t mds_ptrs  = static_cast<size_t>(plan.n + plan.r);
        ptr_cnt      = (op == CYCLIC_OP_REPAIR && subk_ptrs > mds_ptrs) ? subk_ptrs : mds_ptrs;
        stage_shards = static_cast<size_t>(plan.n) + static_cast<size_t>(stage_targets);
    }

    size_t ptr_raw = 0u, ptr_a64 = 0u, b_ws_a64 = 0u;
    size_t stage_b = 0u, w_stride = 0u, status_b = 0u, all_w = 0u, pool_b = 0u;
    if (!detail::checked_mul_sz(ptr_cnt, sizeof(void*), &ptr_raw) ||
        !detail::checked_align64_sz(ptr_raw, &ptr_a64) ||
        !detail::checked_align64_sz(b_ws, &b_ws_a64) ||
        !detail::checked_mul_sz(stage_shards, tile_shard_a64, &stage_b) ||
        !detail::checked_add_sz(ptr_a64, stage_b, &w_stride) ||
        !detail::checked_add_sz(w_stride, b_ws_a64, &w_stride) ||
        !detail::checked_mul_sz(static_cast<size_t>(eff_w), sizeof(CycMtStatusSlot), &status_b) ||
        !detail::checked_mul_sz(static_cast<size_t>(eff_w), w_stride, &all_w) ||
        !detail::checked_add_sz(status_b, all_w, &pool_b)) {
        return LYNX_OVERFLOW;
    }

    g.use_mt                  = true;
    g.eff_workers             = eff_w;
    g.tile_sub_bytes          = tile_sub;
    g.tile_shard_bytes        = tile_shard_a64;
    g.tile_count              = tile_count;
    g.ptr_block_bytes         = ptr_a64;
    g.stage_shards_per_worker = stage_shards;
    g.backend_ws_bytes        = b_ws_a64;
    g.worker_stride_bytes     = w_stride;
    g.status_bytes            = status_b;
    g.workers_pool_bytes      = pool_b;
    *out                      = g;
    return LYNX_SUCCESS;
}

CycMtStatusSlot* cyc_mt_init_status(uint8_t* base, uint32_t eff_workers) noexcept {
    const size_t bytes = static_cast<size_t>(eff_workers) * sizeof(CycMtStatusSlot);
    auto* slots = static_cast<CycMtStatusSlot*>(memmove(base, base, bytes));
    for (uint32_t w = 0u; w < eff_workers; ++w) {
        slots[w].fail_tile        = SIZE_MAX;
        slots[w].fail_rc          = LYNX_SUCCESS;
        slots[w].has_tile0        = 0u;
        slots[w].tile0_units_read = 0u;
        slots[w].all_preverified = 1u;
        slots[w].preverified_fail_rc = LYNX_SUCCESS;
    }
    return slots;
}

LynxResult cyc_mt_reduce_status(
    const CycMtStatusSlot* slots,
    uint32_t               eff_workers,
    uint64_t*              out_tile0_units = nullptr) noexcept {
    size_t     best_tile = SIZE_MAX;
    LynxResult best_rc   = LYNX_SUCCESS;
    for (uint32_t w = 0u; w < eff_workers; ++w) {
        if (out_tile0_units != nullptr && slots[w].has_tile0 != 0u) {
            *out_tile0_units = slots[w].tile0_units_read;
        }
        if (slots[w].fail_rc != LYNX_SUCCESS && slots[w].fail_tile < best_tile) {
            best_tile = slots[w].fail_tile;
            best_rc   = slots[w].fail_rc;
        }
    }
    return best_rc;
}

void cyc_mt_pack_shard(
    const uint8_t* src_shard,
    uint8_t*       dst_tile,
    uint32_t       alpha,
    size_t         full_sub_bytes,
    size_t         sub_off,
    size_t         cur_sub_len) noexcept {
    for (uint32_t u = 0u; u < alpha; ++u) {
        memcpy(
            dst_tile + static_cast<size_t>(u) * cur_sub_len,
            src_shard + static_cast<size_t>(u) * full_sub_bytes + sub_off,
            cur_sub_len);
    }
}

void cyc_mt_unpack_shard(
    const uint8_t* src_tile,
    uint8_t*       dst_shard,
    uint32_t       alpha,
    size_t         full_sub_bytes,
    size_t         sub_off,
    size_t         cur_sub_len) noexcept {
    for (uint32_t u = 0u; u < alpha; ++u) {
        memcpy(
            dst_shard + static_cast<size_t>(u) * full_sub_bytes + sub_off,
            src_tile + static_cast<size_t>(u) * cur_sub_len,
            cur_sub_len);
    }
}

struct CycMtEncodeCtx {
    const CyclicEnginePlan* plan;
    const uint8_t* const*   data_shards;
    uint8_t* const*         parity_shards;
    CycMtGeometry           geom;
    CycMtStatusSlot*        status;
    uint8_t*                workers_base;
    uint32_t                bad_worker;
};

void LYNX_CALL cyc_mt_encode_task(
    void*    arg,
    uint32_t worker,
    size_t   begin,
    size_t   end) noexcept {
    auto* ctx = static_cast<CycMtEncodeCtx*>(arg);
    if (worker >= ctx->geom.eff_workers) {
        LYNX_ATOMIC_STORE_U32_RELAXED(&ctx->bad_worker, 1u);
        return;
    }
    if (begin >= end) {
        return;
    }
    const CyclicEnginePlan& plan = *ctx->plan;
    uint8_t* const wbase = ctx->workers_base + static_cast<size_t>(worker) * ctx->geom.worker_stride_bytes;

    const size_t k_b = static_cast<size_t>(plan.k) * sizeof(const uint8_t*);
    const size_t r_b = static_cast<size_t>(plan.r) * sizeof(uint8_t*);
    auto** d_ptrs = static_cast<const uint8_t**>(memmove(wbase, wbase, k_b));
    auto** p_ptrs = static_cast<uint8_t**>(memmove(wbase + k_b, wbase + k_b, r_b));

    uint8_t* const stage_base = wbase + ctx->geom.ptr_block_bytes;
    void* const    b_ws       = stage_base + ctx->geom.stage_shards_per_worker * ctx->geom.tile_shard_bytes;
    const size_t   b_ws_bytes = ctx->geom.backend_ws_bytes;

    for (uint32_t p = 0u; p < plan.r; ++p) {
        p_ptrs[p] = stage_base + static_cast<size_t>(plan.k + p) * ctx->geom.tile_shard_bytes;
    }

    for (size_t t = begin; t < end; ++t) {
        if (ctx->status[worker].fail_rc != LYNX_SUCCESS) {
            break;
        }
        const size_t sub_off = t * ctx->geom.tile_sub_bytes;
        if (sub_off >= ctx->geom.sub_bytes) {
            break;
        }
        const size_t rem_sub = ctx->geom.sub_bytes - sub_off;
        const size_t cur_sub = (rem_sub < ctx->geom.tile_sub_bytes) ? rem_sub : ctx->geom.tile_sub_bytes;

        for (uint32_t d = 0u; d < plan.k; ++d) {
            uint8_t* dt = stage_base + static_cast<size_t>(d) * ctx->geom.tile_shard_bytes;
            cyc_mt_pack_shard(ctx->data_shards[d], dt, plan.alpha, ctx->geom.sub_bytes, sub_off, cur_sub);
            d_ptrs[d] = dt;
        }

        LynxResult rc = LYNX_INTERNAL_ERROR;
        if (is_dft_profile(plan.profile)) {
            rc = detail::dft_encode_simd(plan.impl.dft, *plan.kt, d_ptrs, p_ptrs, cur_sub, b_ws, b_ws_bytes);
        } else if (is_f2_profile(plan.profile)) {
            rc = detail::f2_encode_simd(plan.impl.f2, *plan.kt, d_ptrs, p_ptrs, cur_sub, b_ws, b_ws_bytes);
        } else {
            rc = detail::t16_encode_simd(plan.impl.t16, *plan.kt, d_ptrs, p_ptrs, cur_sub, b_ws, b_ws_bytes);
        }
        if (rc != LYNX_SUCCESS) {
            ctx->status[worker].fail_tile = t;
            ctx->status[worker].fail_rc   = rc;
            break;
        }
        if (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx->bad_worker) != 0u) {
            return;
        }
        for (uint32_t p = 0u; p < plan.r; ++p) {
            cyc_mt_unpack_shard(p_ptrs[p], ctx->parity_shards[p], plan.alpha, ctx->geom.sub_bytes, sub_off, cur_sub);
        }
    }
}

struct CycMtVerifyCtx {
    const CyclicEnginePlan* plan;
    const uint8_t* const*   shards;
    CycMtGeometry           geom;
    CycMtStatusSlot*        status;
    uint8_t*                workers_base;
    uint32_t                bad_worker;
};

void LYNX_CALL cyc_mt_verify_task(
    void*    arg,
    uint32_t worker,
    size_t   begin,
    size_t   end) noexcept {
    auto* ctx = static_cast<CycMtVerifyCtx*>(arg);
    if (worker >= ctx->geom.eff_workers) {
        LYNX_ATOMIC_STORE_U32_RELAXED(&ctx->bad_worker, 1u);
        return;
    }
    if (begin >= end) {
        return;
    }
    const CyclicEnginePlan& plan = *ctx->plan;
    uint8_t* const wbase = ctx->workers_base + static_cast<size_t>(worker) * ctx->geom.worker_stride_bytes;

    auto** s_ptrs = start_u8_ptr_array(wbase, plan.n);
    uint8_t* const stage_base = wbase + ctx->geom.ptr_block_bytes;
    void* const    b_ws       = stage_base + ctx->geom.stage_shards_per_worker * ctx->geom.tile_shard_bytes;
    const size_t   b_ws_bytes = ctx->geom.backend_ws_bytes;

    for (size_t t = begin; t < end; ++t) {
        if (ctx->status[worker].fail_rc != LYNX_SUCCESS) {
            break;
        }
        const size_t sub_off = t * ctx->geom.tile_sub_bytes;
        if (sub_off >= ctx->geom.sub_bytes) {
            break;
        }
        const size_t rem_sub = ctx->geom.sub_bytes - sub_off;
        const size_t cur_sub = (rem_sub < ctx->geom.tile_sub_bytes) ? rem_sub : ctx->geom.tile_sub_bytes;

        for (uint32_t i = 0u; i < plan.n; ++i) {
            uint8_t* st = stage_base + static_cast<size_t>(i) * ctx->geom.tile_shard_bytes;
            cyc_mt_pack_shard(ctx->shards[i], st, plan.alpha, ctx->geom.sub_bytes, sub_off, cur_sub);
            s_ptrs[i] = st;
        }

        LynxResult rc = LYNX_INTERNAL_ERROR;
        if (is_dft_profile(plan.profile)) {
            rc = detail::dft_verify_simd(plan.impl.dft, *plan.kt, s_ptrs, cur_sub, b_ws, b_ws_bytes);
        } else if (is_f2_profile(plan.profile)) {
            rc = detail::f2_verify_simd(plan.impl.f2, *plan.kt, s_ptrs, cur_sub, b_ws, b_ws_bytes);
        } else {
            rc = detail::t16_verify_simd(plan.impl.t16, *plan.kt, s_ptrs, cur_sub, b_ws, b_ws_bytes);
        }
        if (rc != LYNX_SUCCESS) {
            ctx->status[worker].fail_tile = t;
            ctx->status[worker].fail_rc   = rc;
            break;
        }
    }
}

struct CycMtSubkRepairCtx {
    const CyclicEnginePlan* plan;
    const uint32_t*         targets_local;
    uint32_t                target_count;
    const uint8_t* const*   whole_shards;  // Non-null when called from cyclic_engine_repair_mt
    const uint8_t* const*   base_sub_grid; // Non-null when called from cyclic_engine_repair_from_sources_mt
    const uint16_t*         t16_same_masks;
    uint8_t* const*         staged_outs;
    bool                    verify_witness;
    bool                    map_inv_arg_to_bad_slice;
    CycMtGeometry           geom;
    CycMtStatusSlot*        status;
    uint8_t*                workers_base;
    uint32_t                bad_worker;
};

void LYNX_CALL cyc_mt_subk_repair_task(
    void*    arg,
    uint32_t worker,
    size_t   begin,
    size_t   end) noexcept {
    auto* ctx = static_cast<CycMtSubkRepairCtx*>(arg);
    if (worker >= ctx->geom.eff_workers) {
        LYNX_ATOMIC_STORE_U32_RELAXED(&ctx->bad_worker, 1u);
        return;
    }
    if (begin >= end) {
        return;
    }
    const CyclicEnginePlan& plan = *ctx->plan;
    uint8_t* const wbase = ctx->workers_base + static_cast<size_t>(worker) * ctx->geom.worker_stride_bytes;

    const size_t total_sub = static_cast<size_t>(plan.n) * static_cast<size_t>(plan.alpha);
    using T16PlaneRow = const uint8_t*[kT16Alpha];
    T16PlaneRow* const w_t16_planes = is_t16_profile(plan.profile)
        ? static_cast<T16PlaneRow*>(memmove(wbase, wbase, static_cast<size_t>(kT16N) * sizeof(T16PlaneRow)))
        : nullptr;
    auto** w_sub_grid = is_t16_profile(plan.profile) ? nullptr : start_u8_ptr_array(wbase, total_sub);
    auto** w_rows = is_t16_profile(plan.profile)
        ? nullptr
        : static_cast<const uint8_t* const**>(
              memmove(wbase + total_sub * sizeof(const uint8_t*),
                      wbase + total_sub * sizeof(const uint8_t*),
                      static_cast<size_t>(plan.n) * sizeof(const uint8_t* const*)));

    uint8_t* const stage_base = wbase + ctx->geom.ptr_block_bytes;
    void* const    b_ws       = stage_base + ctx->geom.stage_shards_per_worker * ctx->geom.tile_shard_bytes;
    const size_t   b_ws_bytes = ctx->geom.backend_ws_bytes;

    if (ctx->target_count > kT16Alpha) {
        ctx->status[worker].fail_rc = LYNX_INTERNAL_ERROR;
        return;
    }
    uint8_t* tile_outs[kT16Alpha];
    for (uint32_t i = 0u; i < ctx->target_count; ++i) {
        tile_outs[i] = stage_base + static_cast<size_t>(i) * ctx->geom.tile_shard_bytes;
    }

    for (size_t t = begin; t < end; ++t) {
        if (ctx->status[worker].fail_rc != LYNX_SUCCESS) {
            break;
        }
        const size_t sub_off = t * ctx->geom.tile_sub_bytes;
        if (sub_off >= ctx->geom.sub_bytes) {
            break;
        }
        const size_t rem_sub = ctx->geom.sub_bytes - sub_off;
        const size_t cur_sub = (rem_sub < ctx->geom.tile_sub_bytes) ? rem_sub : ctx->geom.tile_sub_bytes;

        LynxResult rc = LYNX_INTERNAL_ERROR;
        uint64_t units_read = 0u;

        if (is_t16_profile(plan.profile)) {
            T16PlaneRow* const helper_planes = w_t16_planes;
            if (ctx->target_count == 1u) {
                const uint32_t tgt = ctx->targets_local[0];
                const uint32_t grp = t16_ext_group(tgt);
                for (uint32_t j = 0u; j < kT16N; ++j) {
                    for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
                        const bool need = (j != tgt) && (t16_ext_group(j) == grp || pl == grp);
                        if (!need) {
                            helper_planes[j][pl] = nullptr;
                        } else if (ctx->whole_shards != nullptr) {
                            helper_planes[j][pl] = ctx->whole_shards[j] +
                                                   static_cast<size_t>(pl) * ctx->geom.sub_bytes + sub_off;
                        } else {
                            const uint8_t* bp = ctx->base_sub_grid[static_cast<size_t>(j) * kT16Alpha + pl];
                            helper_planes[j][pl] = (bp != nullptr) ? (bp + sub_off) : nullptr;
                        }
                    }
                }
                uint32_t planes_rd = 0u;
                rc = detail::t16_repair_single_planes_simd(
                    plan.impl.t16, *plan.kt, tgt, helper_planes, tile_outs[0],
                    cur_sub, b_ws, b_ws_bytes, (t == 0u) ? &planes_rd : nullptr);
                units_read = static_cast<uint64_t>(planes_rd);
            } else if (ctx->target_count >= 3u) {
                uint16_t g_mask = 0u;
                (void)t16_targets_distinct_groups(ctx->targets_local, ctx->target_count, &g_mask);
                uint8_t is_tgt[kT16N] = {};
                for (uint32_t i = 0u; i < ctx->target_count; ++i) {
                    is_tgt[ctx->targets_local[i]] = 1u;
                }
                for (uint32_t j = 0u; j < kT16N; ++j) {
                    const bool is_peer = (((g_mask >> t16_ext_group(j)) & 1u) != 0u);
                    for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
                        const bool need = (is_tgt[j] == 0u) &&
                                          (is_peer || (((g_mask >> pl) & 1u) != 0u));
                        if (!need) {
                            helper_planes[j][pl] = nullptr;
                        } else if (ctx->whole_shards != nullptr) {
                            helper_planes[j][pl] = ctx->whole_shards[j] +
                                                   static_cast<size_t>(pl) * ctx->geom.sub_bytes + sub_off;
                        } else {
                            const uint8_t* bp = ctx->base_sub_grid[static_cast<size_t>(j) * kT16Alpha + pl];
                            helper_planes[j][pl] = (bp != nullptr) ? (bp + sub_off) : nullptr;
                        }
                    }
                }
                uint32_t planes_rd = 0u;
                rc = detail::t16_repair_distinct_groups_planes_simd(
                    plan.impl.t16, *plan.kt, ctx->targets_local, ctx->target_count,
                    helper_planes, tile_outs, cur_sub, b_ws, b_ws_bytes,
                    (t == 0u) ? &planes_rd : nullptr);
                units_read = static_cast<uint64_t>(planes_rd);
            } else {
                const uint32_t t1 = ctx->targets_local[0];
                const uint32_t t2 = ctx->targets_local[1];
                const uint32_t g1 = t16_ext_group(t1);
                const uint32_t g2 = t16_ext_group(t2);
                uint32_t planes_rd = 0u;
                if (g1 != g2) {
                    for (uint32_t j = 0u; j < kT16N; ++j) {
                        const uint32_t gj = t16_ext_group(j);
                        for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
                            const bool need = (j != t1 && j != t2) &&
                                              (gj == g1 || gj == g2 || pl == g1 || pl == g2);
                            if (!need) {
                                helper_planes[j][pl] = nullptr;
                            } else if (ctx->whole_shards != nullptr) {
                                helper_planes[j][pl] = ctx->whole_shards[j] +
                                                       static_cast<size_t>(pl) * ctx->geom.sub_bytes + sub_off;
                            } else {
                                const uint8_t* bp = ctx->base_sub_grid[static_cast<size_t>(j) * kT16Alpha + pl];
                                helper_planes[j][pl] = (bp != nullptr) ? (bp + sub_off) : nullptr;
                            }
                        }
                    }
                    rc = detail::t16_repair_two_cross_group_planes_simd(
                        plan.impl.t16, *plan.kt, t1, t2, helper_planes, tile_outs[0], tile_outs[1],
                        cur_sub, b_ws, b_ws_bytes, (t == 0u) ? &planes_rd : nullptr);
                } else {
                    for (uint32_t j = 0u; j < kT16N; ++j) {
                        for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
                            const bool need = (((ctx->t16_same_masks[j] >> pl) & 1u) != 0u);
                            if (!need) {
                                helper_planes[j][pl] = nullptr;
                            } else if (ctx->whole_shards != nullptr) {
                                helper_planes[j][pl] = ctx->whole_shards[j] +
                                                       static_cast<size_t>(pl) * ctx->geom.sub_bytes + sub_off;
                            } else {
                                const uint8_t* bp = ctx->base_sub_grid[static_cast<size_t>(j) * kT16Alpha + pl];
                                helper_planes[j][pl] = (bp != nullptr) ? (bp + sub_off) : nullptr;
                            }
                        }
                    }
                    rc = detail::t16_repair_two_same_group_planes_simd(
                        plan.impl.t16, *plan.kt, t1, t2, helper_planes, tile_outs[0], tile_outs[1],
                        cur_sub, b_ws, b_ws_bytes, (t == 0u) ? &planes_rd : nullptr);
                }
                units_read = static_cast<uint64_t>(planes_rd);
            }
        } else {
            const uint32_t tgt = ctx->targets_local[0];
            for (uint32_t j = 0u; j < plan.n; ++j) {
                if (j == tgt) {
                    w_rows[j] = nullptr;
                    continue;
                }
                const uint8_t** row = w_sub_grid + static_cast<size_t>(j) * plan.alpha;
                if (ctx->whole_shards != nullptr) {
                    const uint8_t* base = ctx->whole_shards[j] + sub_off;
                    for (uint32_t u = 0u; u < plan.alpha; ++u) {
                        row[u] = base + static_cast<size_t>(u) * ctx->geom.sub_bytes;
                    }
                } else {
                    const uint8_t* const* src_row = ctx->base_sub_grid + static_cast<size_t>(j) * plan.alpha;
                    for (uint32_t u = 0u; u < plan.alpha; ++u) {
                        row[u] = (src_row[u] != nullptr) ? (src_row[u] + sub_off) : nullptr;
                    }
                }
                w_rows[j] = row;
            }

            if (is_dft_profile(plan.profile)) {
                rc = detail::dft_repair_single_subpackets_simd(
                    plan.impl.dft, *plan.kt, tgt, w_rows, tile_outs[0],
                    cur_sub, ctx->verify_witness, (t == 0u) ? &units_read : nullptr);
                if (rc == LYNX_INVALID_ARGUMENT && ctx->map_inv_arg_to_bad_slice) {
                    rc = LYNX_BAD_SLICE;
                }
            } else {
                rc = detail::f2_repair_single_subpackets_simd(
                    plan.impl.f2, *plan.kt, tgt, w_rows, tile_outs[0],
                    cur_sub, b_ws, b_ws_bytes, (t == 0u) ? &units_read : nullptr, nullptr);
            }
        }

        if (rc != LYNX_SUCCESS) {
            ctx->status[worker].fail_tile = t;
            ctx->status[worker].fail_rc   = rc;
            break;
        }
        if (t == 0u) {
            ctx->status[worker].has_tile0        = 1u;
            ctx->status[worker].tile0_units_read = units_read;
        }
        for (uint32_t i = 0u; i < ctx->target_count; ++i) {
            cyc_mt_unpack_shard(tile_outs[i], ctx->staged_outs[i], plan.alpha, ctx->geom.sub_bytes, sub_off, cur_sub);
        }
    }
}

struct CycMtDecodeErasuresCtx {
    const CyclicEnginePlan*              plan;
    const uint8_t* const*                in_shards;
    const uint32_t*                      eras_local;
    uint32_t                             erasure_count;
    const uint8_t*                       is_erased;
    uint8_t* const*                      staged_outs;
    bool                                 skip_final_verify;
    CycMtGeometry                        geom;
    CycMtStatusSlot*                     status;
    uint8_t*                             workers_base;
    uint32_t                             bad_worker;
    const detail::T16ErasureDecodePlan*  t16_plan;
};

// Precompute immutable T16ErasureDecodePlan once before parallel_for inside the unused
// high tail [1,179,648 .. 1,352,192) of worker 0's backend workspace (+0 B ws growth!).
const detail::T16ErasureDecodePlan* cyc_mt_try_hoist_t16_plan(
    const CyclicEnginePlan& plan,
    const uint32_t*         eras_local,
    uint32_t                erasure_count,
    const CycMtGeometry&    geom,
    uint8_t*                workers_base) noexcept {
    if (!is_t16_profile(plan.profile) || erasure_count == 0u || geom.eff_workers == 0u) {
        return nullptr;
    }
    static constexpr size_t kHoistOff = 1179648u; // >= 1,031,808 B max worker tile scratch + 144 KiB guard!
    if (geom.backend_ws_bytes < kHoistOff + sizeof(detail::T16ErasureDecodePlan)) {
        return nullptr;
    }
    uint8_t* const w0_b_ws = workers_base + geom.ptr_block_bytes +
                             geom.stage_shards_per_worker * geom.tile_shard_bytes;
    auto* dp_slot = reinterpret_cast<detail::T16ErasureDecodePlan*>(w0_b_ws + kHoistOff);
    if (!detail::build_t16_erasure_decode_plan(
            plan.impl.t16, *plan.kt, eras_local, erasure_count, dp_slot, w0_b_ws, kHoistOff)) {
        return nullptr;
    }
    return dp_slot;
}

void LYNX_CALL cyc_mt_decode_erasures_task(
    void*    arg,
    uint32_t worker,
    size_t   begin,
    size_t   end) noexcept {
    auto* ctx = static_cast<CycMtDecodeErasuresCtx*>(arg);
    if (worker >= ctx->geom.eff_workers) {
        LYNX_ATOMIC_STORE_U32_RELAXED(&ctx->bad_worker, 1u);
        return;
    }
    if (begin >= end) {
        return;
    }
    const CyclicEnginePlan& plan = *ctx->plan;
    uint8_t* const wbase = ctx->workers_base + static_cast<size_t>(worker) * ctx->geom.worker_stride_bytes;

    const size_t n_b = static_cast<size_t>(plan.n) * sizeof(const uint8_t*);
    const size_t e_b = static_cast<size_t>(ctx->erasure_count) * sizeof(uint8_t*);
    auto** in_ptrs  = static_cast<const uint8_t**>(memmove(wbase, wbase, n_b));
    auto** out_ptrs = (e_b > 0u)
                          ? static_cast<uint8_t**>(memmove(wbase + n_b, wbase + n_b, e_b))
                          : nullptr;

    uint8_t* const stage_base = wbase + ctx->geom.ptr_block_bytes;
    void* const    b_ws       = stage_base + ctx->geom.stage_shards_per_worker * ctx->geom.tile_shard_bytes;
    const size_t   b_ws_bytes = ctx->geom.backend_ws_bytes;

    for (uint32_t i = 0u; i < ctx->erasure_count; ++i) {
        out_ptrs[i] = stage_base + static_cast<size_t>(plan.n + i) * ctx->geom.tile_shard_bytes;
    }

    for (size_t t = begin; t < end; ++t) {
        if (ctx->status[worker].fail_rc != LYNX_SUCCESS) {
            break;
        }
        const size_t sub_off = t * ctx->geom.tile_sub_bytes;
        if (sub_off >= ctx->geom.sub_bytes) {
            break;
        }
        const size_t rem_sub = ctx->geom.sub_bytes - sub_off;
        const size_t cur_sub = (rem_sub < ctx->geom.tile_sub_bytes) ? rem_sub : ctx->geom.tile_sub_bytes;

        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (ctx->is_erased[j] != 0u) {
                in_ptrs[j] = nullptr;
            } else {
                uint8_t* st = stage_base + static_cast<size_t>(j) * ctx->geom.tile_shard_bytes;
                cyc_mt_pack_shard(ctx->in_shards[j], st, plan.alpha, ctx->geom.sub_bytes, sub_off, cur_sub);
                in_ptrs[j] = st;
            }
        }

        LynxResult rc = LYNX_INTERNAL_ERROR;
        if (is_dft_profile(plan.profile)) {
            rc = detail::dft_decode_erasures_staged_simd(
                plan.impl.dft, *plan.kt, in_ptrs, ctx->eras_local, ctx->erasure_count,
                cur_sub, out_ptrs, b_ws, b_ws_bytes, ctx->skip_final_verify);
        } else if (is_f2_profile(plan.profile)) {
            rc = detail::f2_decode_erasures_staged_simd(
                plan.impl.f2, *plan.kt, in_ptrs, ctx->eras_local, ctx->erasure_count,
                cur_sub, out_ptrs, b_ws, b_ws_bytes, ctx->skip_final_verify);
        } else {
            bool tile_pre = false;
            LynxResult tile_pre_rc = LYNX_SUCCESS;
            rc = detail::t16_decode_erasures_staged_simd(
                plan.impl.t16, *plan.kt, in_ptrs, ctx->eras_local, ctx->erasure_count,
                cur_sub, out_ptrs, b_ws, b_ws_bytes, ctx->skip_final_verify,
                &tile_pre, &tile_pre_rc, ctx->t16_plan);
            if (!tile_pre) {
                ctx->status[worker].all_preverified = 0u;
            } else if (tile_pre_rc != LYNX_SUCCESS && ctx->status[worker].preverified_fail_rc == LYNX_SUCCESS) {
                ctx->status[worker].preverified_fail_rc = tile_pre_rc;
            }
        }
        if (rc != LYNX_SUCCESS) {
            ctx->status[worker].fail_tile = t;
            ctx->status[worker].fail_rc   = rc;
            break;
        }
        for (uint32_t i = 0u; i < ctx->erasure_count; ++i) {
            cyc_mt_unpack_shard(out_ptrs[i], ctx->staged_outs[i], plan.alpha, ctx->geom.sub_bytes, sub_off, cur_sub);
        }
    }
}

struct CyclicVerifyMtCbCtx {
    const CyclicEnginePlan* plan;
    const lynx_exec_t*      exec;
    void*                   ws;
    size_t                  ws_bytes;
    bool                    has_preverified_parity;
    LynxResult              preverified_parity_rc;
};

LynxResult cyclic_parity_verify_mt_cb(
    const void*      ctx,
    std::size_t      ctx_bytes,
    const lynx_ro_t* staged_shards,
    std::size_t      k,
    std::size_t      n,
    std::size_t      shard_bytes) noexcept {
    if (ctx == nullptr || ctx_bytes != sizeof(CyclicVerifyMtCbCtx) || staged_shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const auto& vctx = *static_cast<const CyclicVerifyMtCbCtx*>(ctx);
    if (vctx.plan == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const CyclicEnginePlan& plan = *vctx.plan;
    if (!plan_valid(plan) || k != static_cast<size_t>(plan.k) || n != static_cast<size_t>(plan.n)) {
        return LYNX_INTERNAL_ERROR;
    }
    const uint8_t* ptrs[kMaxNodes];
    for (uint32_t i = 0u; i < plan.n; ++i) {
        if (staged_shards[i].data == nullptr || staged_shards[i].bytes != shard_bytes) {
            return LYNX_INVALID_ARGUMENT;
        }
        ptrs[i] = static_cast<const uint8_t*>(staged_shards[i].data);
    }
    if (vctx.has_preverified_parity) {
        return vctx.preverified_parity_rc;
    }
    if (vctx.exec != nullptr && vctx.exec->workers > 1u && vctx.exec->parallel_for != nullptr) {
        CycMtGeometry geom{};
        if (cyc_mt_compute_pool_geometry(
                plan, CYCLIC_OP_VERIFY, false, 0u, shard_bytes, vctx.exec->workers, &geom) == LYNX_SUCCESS &&
            geom.use_mt && vctx.ws_bytes >= geom.workers_pool_bytes) {
            uint8_t* const ws_u8 = static_cast<uint8_t*>(vctx.ws);
            CycMtStatusSlot* slots = cyc_mt_init_status(ws_u8, geom.eff_workers);
            CycMtVerifyCtx pctx{&plan, ptrs, geom, slots, ws_u8 + geom.status_bytes, 0u};
            vctx.exec->parallel_for(vctx.exec->ctx, geom.eff_workers, geom.tile_count, &cyc_mt_verify_task, &pctx);
            if (LYNX_ATOMIC_LOAD_U32_RELAXED(&pctx.bad_worker) != 0u) {
                return LYNX_INVALID_ARGUMENT;
            }
            return cyc_mt_reduce_status(slots, geom.eff_workers);
        }
    }
    size_t sub_bytes = 0u;
    const LynxResult sz_rc = check_engine_shard_bytes(plan, shard_bytes, &sub_bytes);
    if (sz_rc != LYNX_SUCCESS) {
        return sz_rc;
    }
    if (is_dft_profile(plan.profile)) {
        return detail::dft_verify_simd(plan.impl.dft, *plan.kt, ptrs, sub_bytes, vctx.ws, vctx.ws_bytes);
    }
    if (is_f2_profile(plan.profile)) {
        return detail::f2_verify_simd(plan.impl.f2, *plan.kt, ptrs, sub_bytes, vctx.ws, vctx.ws_bytes);
    }
    return detail::t16_verify_simd(plan.impl.t16, *plan.kt, ptrs, sub_bytes, vctx.ws, vctx.ws_bytes);
}

} // namespace

LynxResult cyclic_engine_workspace_bytes_mt(
    const CyclicEnginePlan& plan,
    CyclicEngineOp          op,
    size_t                  shard_bytes,
    uint32_t                workers,
    size_t*                 out_bytes) noexcept {
    if (!plan_valid(plan) || out_bytes == nullptr || workers == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    size_t base_1t = 0u;
    const LynxResult rc_1t = cyclic_engine_workspace_bytes(plan, op, shard_bytes, &base_1t);
    if (rc_1t != LYNX_SUCCESS) {
        return rc_1t;
    }
    if (workers <= 1u || op == CYCLIC_OP_PLAN_REPAIR || op == CYCLIC_OP_DECODE_BDD) {
        *out_bytes = base_1t;
        return LYNX_SUCCESS;
    }

    CycMtGeometry geom{};
    const uint32_t stage_targets = (op == CYCLIC_OP_REPAIR || op == CYCLIC_OP_DECODE_ERASURES) ? plan.r : 0u;
    const LynxResult grc = cyc_mt_compute_pool_geometry(
        plan, op, false, stage_targets, shard_bytes, workers, &geom);
    if (grc != LYNX_SUCCESS) {
        return grc;
    }
    if (!geom.use_mt) {
        *out_bytes = base_1t;
        return LYNX_SUCCESS;
    }

    size_t mt_total = geom.workers_pool_bytes;
    if (op == CYCLIC_OP_REPAIR || op == CYCLIC_OP_DECODE_ERASURES) {
        size_t stride = 0u, staged = 0u;
        if (!detail::checked_align64_sz(shard_bytes, &stride) ||
            !detail::checked_mul_sz(static_cast<size_t>(plan.r), stride, &staged) ||
            !detail::checked_add_sz(staged, geom.workers_pool_bytes, &mt_total)) {
            return LYNX_OVERFLOW;
        }
    }
    *out_bytes = (mt_total > base_1t) ? mt_total : base_1t;
    return LYNX_SUCCESS;
}

LynxResult cyclic_engine_repair_from_sources_workspace_bytes_mt(
    const CyclicEnginePlan&                   plan,
    uint32_t                                  target_count,
    const lynx_internal::io::CoalesceOutputs* io_plan,
    size_t                                    shard_bytes,
    uint32_t                                  workers,
    size_t*                                   out_bytes) noexcept {
    if (!plan_valid(plan) || out_bytes == nullptr || workers == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    FromSourcesWsLayout lay{};
    const LynxResult lrc = compute_from_sources_ws_layout(
        plan, target_count, io_plan, shard_bytes, &lay);
    if (lrc != LYNX_SUCCESS) {
        return lrc;
    }
    if (workers <= 1u) {
        *out_bytes = lay.total_bytes;
        return LYNX_SUCCESS;
    }

    const bool subk = cyc_is_subk_repair(plan, target_count);
    CycMtGeometry geom{};
    const LynxResult grc = cyc_mt_compute_pool_geometry(
        plan, CYCLIC_OP_REPAIR, subk, target_count, shard_bytes, workers, &geom);
    if (grc != LYNX_SUCCESS) {
        return grc;
    }
    if (!geom.use_mt || geom.workers_pool_bytes <= lay.backend_bytes) {
        *out_bytes = lay.total_bytes;
        return LYNX_SUCCESS;
    }
    size_t mt_total = 0u;
    if (!detail::checked_add_sz(lay.backend_off, geom.workers_pool_bytes, &mt_total)) {
        return LYNX_OVERFLOW;
    }
    *out_bytes = (mt_total > lay.total_bytes) ? mt_total : lay.total_bytes;
    return LYNX_SUCCESS;
}

LynxResult cyclic_engine_encode_mt(
    const CyclicEnginePlan& plan,
    const uint8_t* const*   data_shards,
    uint8_t* const*         parity_shards,
    size_t                  shard_bytes,
    const lynx_exec_t*      exec,
    void*                   workspace,
    size_t                  workspace_bytes) noexcept {
    uint32_t workers = 1u;
    const LynxResult erc = cyc_mt_validate_exec(exec, &workers);
    if (erc != LYNX_SUCCESS) {
        return erc;
    }
    if (!plan_valid(plan) || data_shards == nullptr || parity_shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    CycMtGeometry geom{};
    const LynxResult grc = cyc_mt_compute_pool_geometry(
        plan, CYCLIC_OP_ENCODE, false, 0u, shard_bytes, workers, &geom);
    if (grc != LYNX_SUCCESS) {
        return grc;
    }
    if (!geom.use_mt) {
        return cyclic_engine_encode_impl(plan, data_shards, parity_shards, shard_bytes, workspace, workspace_bytes, exec);
    }

    size_t req_ws = 0u;
    const LynxResult wrc = cyclic_engine_workspace_bytes_mt(
        plan, CYCLIC_OP_ENCODE, shard_bytes, workers, &req_ws);
    if (wrc != LYNX_SUCCESS) {
        return wrc;
    }
    if (workspace == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!is_aligned64(workspace)) {
        return LYNX_BAD_ALIGNMENT;
    }
    if (workspace_bytes < req_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (!detail::addr_span_valid(workspace, workspace_bytes) ||
        !detail::addr_span_valid(&plan, sizeof(plan)) ||
        !detail::addr_span_valid(plan.kt, sizeof(*plan.kt)) ||
        !detail::addr_span_valid(data_shards, static_cast<size_t>(plan.k) * sizeof(const uint8_t*)) ||
        !detail::addr_span_valid(parity_shards, static_cast<size_t>(plan.r) * sizeof(uint8_t*))) {
        return LYNX_OVERFLOW;
    }

    const ByteSpan meta_in[5] = {
        {&plan, sizeof(plan)},
        {plan.kt, sizeof(*plan.kt)},
        {data_shards, static_cast<size_t>(plan.k) * sizeof(const uint8_t*)},
        {parity_shards, static_cast<size_t>(plan.r) * sizeof(uint8_t*)},
        {exec, sizeof(lynx_exec_t)},
    };
    const ByteSpan ws_span[1] = {{workspace, workspace_bytes}};
    if (spans_lists_overlap(ws_span, 1u, meta_in, 5u)) {
        return LYNX_OVERLAP;
    }
    for (uint32_t d = 0u; d < plan.k; ++d) {
        if (data_shards[d] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!detail::addr_span_valid(data_shards[d], shard_bytes)) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(data_shards[d], shard_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
    }
    for (uint32_t p = 0u; p < plan.r; ++p) {
        if (parity_shards[p] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!detail::addr_span_valid(parity_shards[p], shard_bytes)) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(parity_shards[p], shard_bytes, workspace, workspace_bytes) ||
            span_overlaps_any(parity_shards[p], shard_bytes, meta_in, 5u)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t d = 0u; d < plan.k; ++d) {
            if (spans_overlap(parity_shards[p], shard_bytes, data_shards[d], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
        for (uint32_t q = p + 1u; q < plan.r; ++q) {
            if (parity_shards[q] != nullptr &&
                spans_overlap(parity_shards[p], shard_bytes, parity_shards[q], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }

    uint8_t* const ws_u8  = static_cast<uint8_t*>(workspace);
    CycMtStatusSlot* slots = cyc_mt_init_status(ws_u8, geom.eff_workers);
    CycMtEncodeCtx ctx{&plan, data_shards, parity_shards, geom, slots, ws_u8 + geom.status_bytes, 0u};
    exec->parallel_for(exec->ctx, geom.eff_workers, geom.tile_count, &cyc_mt_encode_task, &ctx);
    if (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    return cyc_mt_reduce_status(slots, geom.eff_workers);
}

LynxResult cyclic_engine_verify_stripe_mt(
    const CyclicEnginePlan& plan,
    const uint8_t* const*   shards,
    size_t                  shard_bytes,
    const lynx_integrity_t* auth,
    const lynx_exec_t*      exec,
    void*                   workspace,
    size_t                  workspace_bytes) noexcept {
    uint32_t workers = 1u;
    const LynxResult erc = cyc_mt_validate_exec(exec, &workers);
    if (erc != LYNX_SUCCESS) {
        return erc;
    }
    if (!plan_valid(plan) || shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    CycMtGeometry geom{};
    const LynxResult grc = cyc_mt_compute_pool_geometry(
        plan, CYCLIC_OP_VERIFY, false, 0u, shard_bytes, workers, &geom);
    if (grc != LYNX_SUCCESS) {
        return grc;
    }
    if (!geom.use_mt) {
        return cyclic_engine_verify_stripe_impl(plan, shards, shard_bytes, auth, workspace, workspace_bytes, exec);
    }

    size_t req_ws = 0u;
    const LynxResult wrc = cyclic_engine_workspace_bytes_mt(
        plan, CYCLIC_OP_VERIFY, shard_bytes, workers, &req_ws);
    if (wrc != LYNX_SUCCESS) {
        return wrc;
    }
    if (workspace == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!is_aligned64(workspace)) {
        return LYNX_BAD_ALIGNMENT;
    }
    if (workspace_bytes < req_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (!detail::addr_span_valid(workspace, workspace_bytes) ||
        !detail::addr_span_valid(&plan, sizeof(plan)) ||
        !detail::addr_span_valid(plan.kt, sizeof(*plan.kt)) ||
        !detail::addr_span_valid(shards, static_cast<size_t>(plan.n) * sizeof(const uint8_t*))) {
        return LYNX_OVERFLOW;
    }
    if (auth != nullptr) {
        if (!detail::addr_span_valid(auth, sizeof(lynx_integrity_t))) {
            return LYNX_OVERFLOW;
        }
        if (auth->struct_size != sizeof(lynx_integrity_t)) {
            return LYNX_ABI_MISMATCH;
        }
        if (auth->scheme != LYNX_STRIPE_SHA256) {
            return LYNX_AUTH_REQUIRED;
        }
        if (auth->leaves != nullptr || auth->leaf_count != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
    }

    const ByteSpan meta_in[5] = {
        {&plan, sizeof(plan)},
        {plan.kt, sizeof(*plan.kt)},
        {shards, static_cast<size_t>(plan.n) * sizeof(const uint8_t*)},
        {auth, (auth != nullptr) ? sizeof(lynx_integrity_t) : 0u},
        {exec, sizeof(lynx_exec_t)},
    };
    const ByteSpan ws_span[1] = {{workspace, workspace_bytes}};
    if (spans_lists_overlap(ws_span, 1u, meta_in, 5u)) {
        return LYNX_OVERLAP;
    }
    for (uint32_t i = 0u; i < plan.n; ++i) {
        if (shards[i] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!detail::addr_span_valid(shards[i], shard_bytes)) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(shards[i], shard_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
    }

    uint8_t* const ws_u8   = static_cast<uint8_t*>(workspace);
    CycMtStatusSlot* slots = cyc_mt_init_status(ws_u8, geom.eff_workers);
    CycMtVerifyCtx ctx{&plan, shards, geom, slots, ws_u8 + geom.status_bytes, 0u};
    exec->parallel_for(exec->ctx, geom.eff_workers, geom.tile_count, &cyc_mt_verify_task, &ctx);
    if (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    const LynxResult par_rc = cyc_mt_reduce_status(slots, geom.eff_workers);
    if (par_rc != LYNX_SUCCESS) {
        return par_rc;
    }

    if (auth != nullptr) {
        lynx_ro_t data_ro[kMaxNodes];
        for (uint32_t d = 0u; d < plan.k; ++d) {
            data_ro[d].data  = shards[d];
            data_ro[d].bytes = shard_bytes;
        }
        return lynx_internal::integrity::verify_stripe_digest(
            plan.wire_hash, auth, data_ro, plan.k, shard_bytes);
    }
    return LYNX_SUCCESS;
}

LynxResult cyclic_engine_repair_mt(
    const CyclicEnginePlan& plan,
    const uint32_t*         targets,
    uint32_t                target_count,
    const uint8_t* const*   shards,
    uint8_t* const*         target_outs,
    size_t                  shard_bytes,
    bool                    verify_witness,
    const lynx_integrity_t* auth,
    const lynx_exec_t*      exec,
    void*                   workspace,
    size_t                  workspace_bytes,
    uint64_t*               out_logical_bytes_read) noexcept {
    uint32_t workers = 1u;
    const LynxResult erc = cyc_mt_validate_exec(exec, &workers);
    if (erc != LYNX_SUCCESS) {
        return erc;
    }
    if (workers <= 1u) {
        return cyclic_engine_repair_impl(
            plan, targets, target_count, shards, target_outs, shard_bytes,
            verify_witness, auth, workspace, workspace_bytes, out_logical_bytes_read, exec);
    }
    if (!plan_valid(plan) || shards == nullptr || target_outs == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    size_t sub_bytes = 0u;
    const LynxResult sz_rc = check_engine_shard_bytes(plan, shard_bytes, &sub_bytes);
    if (sz_rc != LYNX_SUCCESS) {
        return sz_rc;
    }
    uint32_t targets_local[kMaxParity];
    uint8_t  is_target[kMaxNodes];
    const LynxResult t_rc = validate_distinct_targets(
        plan, targets, target_count, targets_local, is_target);
    if (t_rc != LYNX_SUCCESS) {
        return t_rc;
    }
    if (verify_witness &&
        (target_count != 1u || !is_dft_profile(plan.profile) || !plan.impl.dft.has_witness)) {
        return LYNX_UNSUPPORTED;
    }
    const LynxResult auth_rc = validate_leaf_auth_header(auth, target_count);
    if (auth_rc != LYNX_SUCCESS) {
        return auth_rc;
    }

    const bool subk = cyc_is_subk_repair(plan, target_count);
    CycMtGeometry geom{};
    const LynxResult grc = cyc_mt_compute_pool_geometry(
        plan, CYCLIC_OP_REPAIR, subk, target_count, shard_bytes, workers, &geom);
    if (grc != LYNX_SUCCESS) {
        return grc;
    }
    if (!geom.use_mt) {
        return cyclic_engine_repair_impl(
            plan, targets, target_count, shards, target_outs, shard_bytes,
            verify_witness, auth, workspace, workspace_bytes, out_logical_bytes_read, exec);
    }

    size_t staged_stride = 0u, staged_total = 0u, req_ws = 0u;
    if (!detail::checked_align64_sz(shard_bytes, &staged_stride) ||
        !detail::checked_mul_sz(static_cast<size_t>(plan.r), staged_stride, &staged_total) ||
        !detail::checked_add_sz(staged_total, geom.workers_pool_bytes, &req_ws)) {
        return LYNX_OVERFLOW;
    }
    if (workspace == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!is_aligned64(workspace)) {
        return LYNX_BAD_ALIGNMENT;
    }
    if (workspace_bytes < req_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (!detail::addr_span_valid(workspace, workspace_bytes) ||
        !detail::addr_span_valid(&plan, sizeof(plan)) ||
        !detail::addr_span_valid(plan.kt, sizeof(*plan.kt)) ||
        !detail::addr_span_valid(shards, static_cast<size_t>(plan.n) * sizeof(const uint8_t*)) ||
        !detail::addr_span_valid(target_outs, static_cast<size_t>(target_count) * sizeof(uint8_t*)) ||
        (out_logical_bytes_read != nullptr && !detail::addr_span_valid(out_logical_bytes_read, sizeof(uint64_t)))) {
        return LYNX_OVERFLOW;
    }

    const ByteSpan meta_in[8] = {
        {&plan, sizeof(plan)},
        {plan.kt, sizeof(*plan.kt)},
        {targets, static_cast<size_t>(target_count) * sizeof(uint32_t)},
        {shards, static_cast<size_t>(plan.n) * sizeof(const uint8_t*)},
        {target_outs, static_cast<size_t>(target_count) * sizeof(uint8_t*)},
        {auth, (auth != nullptr) ? sizeof(lynx_integrity_t) : 0u},
        {(auth != nullptr) ? auth->leaves : nullptr,
         (auth != nullptr) ? auth->leaf_count * sizeof(lynx_leaf_t) : 0u},
        {exec, sizeof(lynx_exec_t)},
    };
    const ByteSpan meta_out[2] = {
        {workspace, workspace_bytes},
        {out_logical_bytes_read, (out_logical_bytes_read != nullptr) ? sizeof(uint64_t) : 0u},
    };
    if (spans_pairwise_overlap(meta_out, 2u) ||
        spans_lists_overlap(meta_out, 2u, meta_in, 8u)) {
        return LYNX_OVERLAP;
    }
    for (uint32_t i = 0u; i < target_count; ++i) {
        if (target_outs[i] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!detail::addr_span_valid(target_outs[i], shard_bytes)) {
            return LYNX_OVERFLOW;
        }
    }
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (is_target[j] != 0u) {
            continue;
        }
        if (shards[j] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!detail::addr_span_valid(shards[j], shard_bytes)) {
            return LYNX_OVERFLOW;
        }
        if (span_overlaps_any(shards[j], shard_bytes, meta_out, 2u)) {
            return LYNX_OVERLAP;
        }
    }
    for (uint32_t i = 0u; i < target_count; ++i) {
        if (span_overlaps_any(target_outs[i], shard_bytes, meta_out, 2u) ||
            span_overlaps_any(target_outs[i], shard_bytes, meta_in, 8u)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t k = i + 1u; k < target_count; ++k) {
            if (spans_overlap(target_outs[i], shard_bytes, target_outs[k], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (is_target[j] == 0u &&
                spans_overlap(target_outs[i], shard_bytes, shards[j], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }

    uint8_t* const ws_u8 = static_cast<uint8_t*>(workspace);
    uint8_t* staged[kMaxParity];
    const bool can_direct_out = (auth == nullptr && !verify_witness && subk);
    for (uint32_t i = 0u; i < target_count; ++i) {
        staged[i] = can_direct_out
                        ? target_outs[i]
                        : (ws_u8 + static_cast<size_t>(i) * staged_stride);
    }
    uint8_t* const pool_base = ws_u8 + staged_total;
    CycMtStatusSlot* slots   = cyc_mt_init_status(pool_base, geom.eff_workers);

    uint64_t logical_bytes_read = 0u;
    LynxResult rec_rc = LYNX_INTERNAL_ERROR;

    const bool run_subk =
        subk || (is_t16_profile(plan.profile) &&
                 t16_targets_distinct_groups(targets_local, target_count, nullptr));
    if (run_subk) {
        uint16_t t16_masks[kT16N]{};
        if (target_count == 2u && is_t16_profile(plan.profile) &&
            t16_ext_group(targets_local[0]) == t16_ext_group(targets_local[1])) {
            build_t16_same_group_plane_masks(targets_local[0], targets_local[1], t16_masks);
        }
        CycMtSubkRepairCtx ctx{
            &plan, targets_local, target_count, shards, nullptr, t16_masks,
            staged, verify_witness, false, geom, slots, pool_base + geom.status_bytes, 0u
        };
        exec->parallel_for(exec->ctx, geom.eff_workers, geom.tile_count, &cyc_mt_subk_repair_task, &ctx);
        if (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
        uint64_t tile0_units = 0u;
        rec_rc = cyc_mt_reduce_status(slots, geom.eff_workers, &tile0_units);
        logical_bytes_read = tile0_units * static_cast<uint64_t>(sub_bytes);
    } else {
        uint8_t* const w_base = pool_base + geom.status_bytes;
        const detail::T16ErasureDecodePlan* hoisted_t16 =
            cyc_mt_try_hoist_t16_plan(plan, targets_local, target_count, geom, w_base);
        CycMtDecodeErasuresCtx ctx{
            &plan, shards, targets_local, target_count, is_target,
            staged, false, geom, slots, w_base, 0u, hoisted_t16
        };
        exec->parallel_for(exec->ctx, geom.eff_workers, geom.tile_count, &cyc_mt_decode_erasures_task, &ctx);
        if (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
        rec_rc = cyc_mt_reduce_status(slots, geom.eff_workers);
        logical_bytes_read = static_cast<uint64_t>(plan.n - target_count) *
                             static_cast<uint64_t>(shard_bytes);
    }

    if (rec_rc != LYNX_SUCCESS) {
        return rec_rc;
    }
    const LynxResult c_rc = commit_repaired_targets(
        plan, targets_local, target_count, staged, target_outs, shard_bytes, auth);
    if (c_rc != LYNX_SUCCESS) {
        return c_rc;
    }
    if (out_logical_bytes_read != nullptr) {
        *out_logical_bytes_read = logical_bytes_read;
    }
    return LYNX_SUCCESS;
}

LynxResult cyclic_engine_repair_from_sources_mt(
    const CyclicEnginePlan&                   plan,
    const uint32_t*                           targets,
    uint32_t                                  target_count,
    const lynx_internal::io::CoalesceOutputs* io_plan,
    const lynx_ro_t*                          source_buffers,
    size_t                                    source_count,
    uint8_t* const*                           target_outs,
    size_t                                    shard_bytes,
    bool                                      verify_witness,
    const lynx_integrity_t*                   auth,
    const lynx_exec_t*                        exec,
    void*                                     workspace,
    size_t                                    workspace_bytes) noexcept {
    uint32_t workers = 1u;
    const LynxResult erc = cyc_mt_validate_exec(exec, &workers);
    if (erc != LYNX_SUCCESS) {
        return erc;
    }
    if (workers <= 1u) {
        return cyclic_engine_repair_from_sources_impl(
            plan, targets, target_count, io_plan, source_buffers, source_count,
            target_outs, shard_bytes, verify_witness, auth, workspace, workspace_bytes, exec);
    }
    if (!plan_valid(plan) || io_plan == nullptr || target_outs == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    size_t sub_bytes = 0u;
    const LynxResult sz_rc = check_engine_shard_bytes(plan, shard_bytes, &sub_bytes);
    if (sz_rc != LYNX_SUCCESS) {
        return sz_rc;
    }
    uint32_t targets_local[kMaxParity];
    uint8_t  is_target[kMaxNodes];
    const LynxResult t_rc = validate_distinct_targets(
        plan, targets, target_count, targets_local, is_target);
    if (t_rc != LYNX_SUCCESS) {
        return t_rc;
    }
    if (verify_witness &&
        (target_count != 1u || !is_dft_profile(plan.profile) || !plan.impl.dft.has_witness)) {
        return LYNX_UNSUPPORTED;
    }
    const LynxResult auth_rc = validate_leaf_auth_header(auth, target_count);
    if (auth_rc != LYNX_SUCCESS) {
        return auth_rc;
    }

    FromSourcesWsLayout lay{};
    const LynxResult lay_rc = compute_from_sources_ws_layout(
        plan, target_count, io_plan, shard_bytes, &lay);
    if (lay_rc != LYNX_SUCCESS) {
        return lay_rc;
    }

    const bool subk = cyc_is_subk_repair(plan, target_count);
    CycMtGeometry geom{};
    const LynxResult grc = cyc_mt_compute_pool_geometry(
        plan, CYCLIC_OP_REPAIR, subk, target_count, shard_bytes, workers, &geom);
    if (grc != LYNX_SUCCESS) {
        return grc;
    }
    if (!geom.use_mt) {
        return cyclic_engine_repair_from_sources_impl(
            plan, targets, target_count, io_plan, source_buffers, source_count,
            target_outs, shard_bytes, verify_witness, auth, workspace, workspace_bytes, exec);
    }

    size_t req_ws = lay.total_bytes;
    if (geom.workers_pool_bytes > lay.backend_bytes) {
        if (!detail::checked_add_sz(lay.backend_off, geom.workers_pool_bytes, &req_ws)) {
            return LYNX_OVERFLOW;
        }
    }
    if (source_count != io_plan->source_count ||
        (source_count > 0u && source_buffers == nullptr)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (workspace == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!is_aligned64(workspace)) {
        return LYNX_BAD_ALIGNMENT;
    }
    if (workspace_bytes < req_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    size_t source_bufs_bytes = 0u;
    if (!detail::checked_mul_sz(source_count, sizeof(lynx_ro_t), &source_bufs_bytes)) {
        return LYNX_OVERFLOW;
    }
    if (!detail::addr_span_valid(workspace, workspace_bytes) ||
        !detail::addr_span_valid(&plan, sizeof(plan)) ||
        !detail::addr_span_valid(plan.kt, sizeof(*plan.kt)) ||
        (source_count > 0u && !detail::addr_span_valid(source_buffers, source_bufs_bytes)) ||
        !detail::addr_span_valid(target_outs, static_cast<size_t>(target_count) * sizeof(uint8_t*))) {
        return LYNX_OVERFLOW;
    }

    const ByteSpan meta_in[12] = {
        {&plan, sizeof(plan)},
        {plan.kt, sizeof(*plan.kt)},
        {targets, static_cast<size_t>(target_count) * sizeof(uint32_t)},
        {io_plan, sizeof(*io_plan)},
        {io_plan->exact, lay.exact_arr_bytes},
        {io_plan->sources, lay.sources_arr_bytes},
        {io_plan->map, lay.map_arr_bytes},
        {(source_count > 0u) ? source_buffers : nullptr, source_bufs_bytes},
        {target_outs, static_cast<size_t>(target_count) * sizeof(uint8_t*)},
        {auth, (auth != nullptr) ? sizeof(lynx_integrity_t) : 0u},
        {(auth != nullptr) ? auth->leaves : nullptr,
         (auth != nullptr) ? auth->leaf_count * sizeof(lynx_leaf_t) : 0u},
        {exec, sizeof(lynx_exec_t)},
    };
    const ByteSpan ws_span[1] = {{workspace, workspace_bytes}};
    if (spans_lists_overlap(ws_span, 1u, meta_in, 12u)) {
        return LYNX_OVERLAP;
    }
    for (size_t s = 0u; s < source_count; ++s) {
        if (source_buffers[s].bytes != io_plan->sources[s].len) {
            return LYNX_INVALID_SIZE;
        }
        if (source_buffers[s].bytes > 0u && source_buffers[s].data == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!detail::addr_span_valid(source_buffers[s].data, source_buffers[s].bytes)) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(source_buffers[s].data, source_buffers[s].bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
    }
    for (uint32_t i = 0u; i < target_count; ++i) {
        if (target_outs[i] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!detail::addr_span_valid(target_outs[i], shard_bytes)) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(target_outs[i], shard_bytes, workspace, workspace_bytes) ||
            span_overlaps_any(target_outs[i], shard_bytes, meta_in, 12u)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t k = i + 1u; k < target_count; ++k) {
            if (target_outs[k] != nullptr &&
                spans_overlap(target_outs[i], shard_bytes, target_outs[k], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
        for (size_t s = 0u; s < source_count; ++s) {
            if (spans_overlap(target_outs[i], shard_bytes,
                              source_buffers[s].data, source_buffers[s].bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }

    uint8_t* const ws_u8 = static_cast<uint8_t*>(workspace);
    uint8_t* staged[kMaxParity];
    for (uint32_t i = 0u; i < target_count; ++i) {
        staged[i] = ws_u8 + lay.staged_off + static_cast<size_t>(i) * lay.staged_stride;
    }

    // Assemble & validate sub_grid once on main thread (zero-copy views for direct pieces!).
    const size_t total_sub_ptrs = static_cast<size_t>(plan.n) * static_cast<size_t>(plan.alpha);
    const uint8_t** sub_grid = start_u8_ptr_array(ws_u8 + lay.subpkt_ptrs_off, total_sub_ptrs);
    for (size_t i = 0u; i < total_sub_ptrs; ++i) {
        sub_grid[i] = nullptr;
    }

    size_t* slot_counts = start_size_array(ws_u8 + lay.slot_meta_off, 2u * io_plan->exact_count);
    size_t* slot_first  = slot_counts + io_plan->exact_count;
    if (!exact_ranges_disjoint_and_nontarget(
            io_plan->exact, io_plan->exact_count, is_target, slot_counts)) {
        return LYNX_BAD_SLICE;
    }
    for (size_t e = 0u; e < io_plan->exact_count; ++e) {
        slot_counts[e] = 0u;
        slot_first[e]  = SIZE_MAX;
    }
    for (size_t m = 0u; m < io_plan->map_count; ++m) {
        const size_t sl = static_cast<size_t>(io_plan->map[m].slot);
        if (slot_counts[sl] == 0u) {
            slot_first[sl] = m;
        }
        slot_counts[sl] += 1u;
    }

    const uint8_t* whole_shards[kMaxNodes];
    for (uint32_t j = 0u; j < plan.n; ++j) {
        whole_shards[j] = nullptr;
    }

    uint8_t* asm_cursor = ws_u8 + lay.asm_off;
    size_t asm_used = 0u;
    for (size_t e = 0u; e < io_plan->exact_count; ++e) {
        const lynx_range_t& er = io_plan->exact[e];
        const size_t cnt = slot_counts[e];
        if (cnt == 0u) {
            return LYNX_BAD_SLICE;
        }
        const uint8_t* exact_ptr = nullptr;
        if (cnt == 1u) {
            const lynx_piece_t& mp = io_plan->map[slot_first[e]];
            if (mp.slot_off != 0u || mp.len != er.len) {
                return LYNX_BAD_SLICE;
            }
            if (mp.buffer == LYNX_ZERO) {
                size_t aligned_len = 0u;
                (void)detail::checked_align64_sz(static_cast<size_t>(er.len), &aligned_len);
                if (asm_used + aligned_len > lay.asm_bytes) {
                    return LYNX_INTERNAL_ERROR;
                }
                uint8_t* dst = asm_cursor + asm_used;
                memset(dst, 0, static_cast<size_t>(er.len));
                asm_used += aligned_len;
                exact_ptr = dst;
            } else {
                const uint8_t* src_base = static_cast<const uint8_t*>(source_buffers[mp.buffer].data);
                exact_ptr = src_base + static_cast<size_t>(mp.buffer_off);
            }
        } else {
            size_t aligned_len = 0u;
            (void)detail::checked_align64_sz(static_cast<size_t>(er.len), &aligned_len);
            if (asm_used + aligned_len > lay.asm_bytes) {
                return LYNX_INTERNAL_ERROR;
            }
            uint8_t* dst = asm_cursor + asm_used;
            uint64_t covered = 0u;
            size_t matched = 0u;
            size_t hint = slot_first[e];
            while (covered < er.len) {
                size_t found = SIZE_MAX;
                if (hint < io_plan->map_count &&
                    io_plan->map[hint].slot == e &&
                    io_plan->map[hint].slot_off == covered) {
                    found = hint;
                    ++hint;
                } else {
                    for (size_t m = slot_first[e]; m < io_plan->map_count; ++m) {
                        if (io_plan->map[m].slot == e && io_plan->map[m].slot_off == covered) {
                            found = m;
                            hint = m + 1u;
                            break;
                        }
                    }
                }
                if (found == SIZE_MAX) {
                    return LYNX_BAD_SLICE;
                }
                const lynx_piece_t& mp = io_plan->map[found];
                if (mp.len == 0u || mp.len > er.len - covered) {
                    return LYNX_BAD_SLICE;
                }
                if (mp.buffer == LYNX_ZERO) {
                    memset(dst + static_cast<size_t>(covered), 0, static_cast<size_t>(mp.len));
                } else {
                    const uint8_t* src_base =
                        static_cast<const uint8_t*>(source_buffers[mp.buffer].data);
                    memcpy(dst + static_cast<size_t>(covered),
                           src_base + static_cast<size_t>(mp.buffer_off),
                           static_cast<size_t>(mp.len));
                }
                covered += mp.len;
                ++matched;
            }
            if (matched != cnt) {
                return LYNX_BAD_SLICE;
            }
            asm_used += aligned_len;
            exact_ptr = dst;
        }

        if (er.off == 0u && er.len == static_cast<uint64_t>(shard_bytes)) {
            whole_shards[er.node] = exact_ptr;
        }
        const uint64_t sb = static_cast<uint64_t>(sub_bytes);
        const uint64_t u_begin = (er.off == 0u) ? 0u : (1u + (er.off - 1u) / sb);
        const uint64_t u_end = (er.off + er.len) / sb;
        const uint8_t** node_row = sub_grid + static_cast<size_t>(er.node) * plan.alpha;
        for (uint64_t u = u_begin; u < u_end && u < static_cast<uint64_t>(plan.alpha); ++u) {
            const uint64_t rel_off = u * sb - er.off;
            node_row[static_cast<size_t>(u)] = exact_ptr + static_cast<size_t>(rel_off);
        }
    }

    // Validate required subpacket coverage upfront before launching workers!
    uint16_t t16_dist_gmask_mt = 0u;
    const bool run_subk_mt =
        subk || (is_t16_profile(plan.profile) &&
                 t16_targets_distinct_groups(targets_local, target_count, &t16_dist_gmask_mt));
    uint16_t t16_masks[kT16N]{};
    if (run_subk_mt) {
        if (is_f2_profile(plan.profile)) {
            uint8_t mask[kF2MaxAlpha];
            for (uint32_t j = 0u; j < plan.n; ++j) {
                if (j == targets_local[0]) {
                    continue;
                }
                const LynxResult mr = f2_single_repair_helper_mask(
                    plan.impl.f2, targets_local[0], j, mask, nullptr);
                if (mr != LYNX_SUCCESS) {
                    return mr;
                }
                const uint8_t* const* row = sub_grid + static_cast<size_t>(j) * plan.alpha;
                for (uint32_t u = 0u; u < plan.alpha; ++u) {
                    if (mask[u] != 0u && row[u] == nullptr) {
                        return LYNX_BAD_SLICE;
                    }
                }
            }
        } else if (is_t16_profile(plan.profile)) {
            if (target_count == 1u) {
                const uint32_t tgt = targets_local[0];
                const uint32_t grp = t16_ext_group(tgt);
                for (uint32_t j = 0u; j < kT16N; ++j) {
                    for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
                        const bool need = (j != tgt) && (t16_ext_group(j) == grp || pl == grp);
                        if (need && sub_grid[static_cast<size_t>(j) * kT16Alpha + pl] == nullptr) {
                            return LYNX_BAD_SLICE;
                        }
                    }
                }
            } else if (target_count >= 3u) {
                for (uint32_t j = 0u; j < kT16N; ++j) {
                    const bool is_peer = (((t16_dist_gmask_mt >> t16_ext_group(j)) & 1u) != 0u);
                    for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
                        const bool need = (is_target[j] == 0u) &&
                                          (is_peer || (((t16_dist_gmask_mt >> pl) & 1u) != 0u));
                        if (need && sub_grid[static_cast<size_t>(j) * kT16Alpha + pl] == nullptr) {
                            return LYNX_BAD_SLICE;
                        }
                    }
                }
            } else {
                const uint32_t t1 = targets_local[0];
                const uint32_t t2 = targets_local[1];
                const uint32_t g1 = t16_ext_group(t1);
                const uint32_t g2 = t16_ext_group(t2);
                if (g1 != g2) {
                    for (uint32_t j = 0u; j < kT16N; ++j) {
                        const uint32_t gj = t16_ext_group(j);
                        for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
                            const bool need = (j != t1 && j != t2) &&
                                              (gj == g1 || gj == g2 || pl == g1 || pl == g2);
                            if (need && sub_grid[static_cast<size_t>(j) * kT16Alpha + pl] == nullptr) {
                                return LYNX_BAD_SLICE;
                            }
                        }
                    }
                } else {
                    build_t16_same_group_plane_masks(t1, t2, t16_masks);
                    for (uint32_t j = 0u; j < kT16N; ++j) {
                        for (uint32_t pl = 0u; pl < kT16Alpha; ++pl) {
                            if (((t16_masks[j] >> pl) & 1u) != 0u &&
                                sub_grid[static_cast<size_t>(j) * kT16Alpha + pl] == nullptr) {
                                return LYNX_BAD_SLICE;
                            }
                        }
                    }
                }
            }
        }
    } else {
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (is_target[j] == 0u && whole_shards[j] == nullptr) {
                return LYNX_BAD_SLICE;
            }
        }
    }

    uint8_t* const pool_base = ws_u8 + lay.backend_off;
    CycMtStatusSlot* slots   = cyc_mt_init_status(pool_base, geom.eff_workers);
    LynxResult rec_rc        = LYNX_INTERNAL_ERROR;

    if (run_subk_mt) {
        CycMtSubkRepairCtx ctx{
            &plan, targets_local, target_count, nullptr, sub_grid, t16_masks,
            staged, verify_witness, true, geom, slots, pool_base + geom.status_bytes, 0u
        };
        exec->parallel_for(exec->ctx, geom.eff_workers, geom.tile_count, &cyc_mt_subk_repair_task, &ctx);
        if (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
        rec_rc = cyc_mt_reduce_status(slots, geom.eff_workers);
    } else {
        uint8_t* const w_base = pool_base + geom.status_bytes;
        const detail::T16ErasureDecodePlan* hoisted_t16 =
            cyc_mt_try_hoist_t16_plan(plan, targets_local, target_count, geom, w_base);
        CycMtDecodeErasuresCtx ctx{
            &plan, whole_shards, targets_local, target_count, is_target,
            staged, false, geom, slots, w_base, 0u, hoisted_t16
        };
        exec->parallel_for(exec->ctx, geom.eff_workers, geom.tile_count, &cyc_mt_decode_erasures_task, &ctx);
        if (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
        rec_rc = cyc_mt_reduce_status(slots, geom.eff_workers);
    }

    if (rec_rc != LYNX_SUCCESS) {
        return rec_rc;
    }
    return commit_repaired_targets(
        plan, targets_local, target_count, staged, target_outs, shard_bytes, auth);
}

LynxResult cyclic_engine_decode_mt(
    const CyclicEnginePlan& plan,
    uint8_t* const*         shards,
    const uint32_t*         erasure_pos,
    uint32_t                erasure_count,
    size_t                  shard_bytes,
    LynxEcMode              ec_mode,
    bool                    allow_silent_errors,
    const lynx_integrity_t* auth,
    const lynx_exec_t*      exec,
    void*                   workspace,
    size_t                  workspace_bytes,
    uint32_t*               out_err_pos,
    uint32_t*               out_err_count) noexcept {
    uint32_t workers = 1u;
    const LynxResult erc = cyc_mt_validate_exec(exec, &workers);
    if (erc != LYNX_SUCCESS) {
        return erc;
    }
    if (workers <= 1u || allow_silent_errors) {
        return cyclic_engine_decode_impl(
            plan, shards, erasure_pos, erasure_count, shard_bytes,
            ec_mode, allow_silent_errors, auth, workspace, workspace_bytes,
            out_err_pos, out_err_count, exec);
    }
    if (!plan_valid(plan) || shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const LynxResult auth_rc = lynx_internal::integrity::validate_ec_auth_preread(ec_mode, auth);
    if (auth_rc != LYNX_SUCCESS) {
        return auth_rc;
    }
    if (ec_mode == LYNX_EC_AUTH_MK || ec_mode == LYNX_EC_AUTH_PMDS) {
        return LYNX_UNSUPPORTED;
    }

    CycMtGeometry geom{};
    const LynxResult grc = cyc_mt_compute_pool_geometry(
        plan, CYCLIC_OP_DECODE_ERASURES, false, erasure_count, shard_bytes, workers, &geom);
    if (grc != LYNX_SUCCESS) {
        return grc;
    }
    if (!geom.use_mt) {
        return cyclic_engine_decode_impl(
            plan, shards, erasure_pos, erasure_count, shard_bytes,
            ec_mode, false, auth, workspace, workspace_bytes,
            out_err_pos, out_err_count, exec);
    }

    if ((erasure_pos == nullptr) != (erasure_count == 0u)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (erasure_count > plan.r || erasure_count > kMaxParity) {
        return LYNX_UNCORRECTABLE;
    }
    uint32_t eras_local[kMaxParity];
    uint8_t  is_erased[kMaxNodes];
    memset(is_erased, 0, plan.n);
    if (erasure_count > 0u) {
        if (!detail::addr_span_valid(erasure_pos, static_cast<size_t>(erasure_count) * sizeof(uint32_t))) {
            return LYNX_OVERFLOW;
        }
        for (uint32_t i = 0u; i < erasure_count; ++i) {
            const uint32_t e = erasure_pos[i];
            if (e >= plan.n) {
                return LYNX_INVALID_ARGUMENT;
            }
            if (is_erased[e] != 0u) {
                return LYNX_DUPLICATE;
            }
            is_erased[e]  = 1u;
            eras_local[i] = e;
        }
    }

    size_t req_ws = 0u;
    const LynxResult wrc = cyclic_engine_workspace_bytes_mt(
        plan, CYCLIC_OP_DECODE_ERASURES, shard_bytes, workers, &req_ws);
    if (wrc != LYNX_SUCCESS) {
        return wrc;
    }
    if (workspace == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!is_aligned64(workspace)) {
        return LYNX_BAD_ALIGNMENT;
    }
    if (workspace_bytes < req_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (!detail::addr_span_valid(workspace, workspace_bytes) ||
        !detail::addr_span_valid(&plan, sizeof(plan)) ||
        !detail::addr_span_valid(plan.kt, sizeof(*plan.kt)) ||
        !detail::addr_span_valid(shards, static_cast<size_t>(plan.n) * sizeof(uint8_t*)) ||
        (auth != nullptr && !detail::addr_span_valid(auth, sizeof(lynx_integrity_t))) ||
        (out_err_count != nullptr && !detail::addr_span_valid(out_err_count, sizeof(uint32_t)))) {
        return LYNX_OVERFLOW;
    }

    const ByteSpan meta_in[6] = {
        {&plan, sizeof(plan)},
        {plan.kt, sizeof(*plan.kt)},
        {shards, static_cast<size_t>(plan.n) * sizeof(uint8_t*)},
        {erasure_pos, static_cast<size_t>(erasure_count) * sizeof(uint32_t)},
        {auth, (auth != nullptr) ? sizeof(lynx_integrity_t) : 0u},
        {exec, sizeof(lynx_exec_t)},
    };
    const ByteSpan meta_out[2] = {
        {workspace, workspace_bytes},
        {out_err_count, (out_err_count != nullptr) ? sizeof(uint32_t) : 0u},
    };
    if (spans_pairwise_overlap(meta_out, 2u) ||
        spans_lists_overlap(meta_out, 2u, meta_in, 6u)) {
        return LYNX_OVERLAP;
    }
    for (uint32_t i = 0u; i < plan.n; ++i) {
        if (shards[i] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!detail::addr_span_valid(shards[i], shard_bytes)) {
            return LYNX_OVERFLOW;
        }
        if (span_overlaps_any(shards[i], shard_bytes, meta_out, 2u)) {
            return LYNX_OVERLAP;
        }
        if (is_erased[i] != 0u) {
            if (span_overlaps_any(shards[i], shard_bytes, meta_in, 6u)) {
                return LYNX_OVERLAP;
            }
            for (uint32_t j = 0u; j < plan.n; ++j) {
                if (j != i && spans_overlap(shards[i], shard_bytes, shards[j], shard_bytes)) {
                    return LYNX_OVERLAP;
                }
            }
        }
    }

    size_t staged_stride = 0u;
    (void)detail::checked_align64_sz(shard_bytes, &staged_stride);
    uint8_t* const ws_u8 = static_cast<uint8_t*>(workspace);
    uint8_t* staged_pool[kMaxParity];
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        staged_pool[i] = ws_u8 + static_cast<size_t>(i) * staged_stride;
    }
    const size_t active_staged = static_cast<size_t>(erasure_count) * staged_stride;
    uint8_t* const pool_base   = ws_u8 + active_staged;
    const size_t pool_avail    = workspace_bytes - active_staged;

    const uint8_t* const* ro_shards = const_cast<const uint8_t* const*>(shards);
    lynx_ro_t staged_shards[kMaxNodes];
    lynx_rw_t caller_shards[kMaxNodes];
    for (uint32_t i = 0u; i < plan.n; ++i) {
        staged_shards[i].data  = shards[i];
        staged_shards[i].bytes = shard_bytes;
        caller_shards[i].data  = shards[i];
        caller_shards[i].bytes = shard_bytes;
    }

    lynx_mask_t commit_mask{};
    bool syndrome_is_zero = false;
    bool has_preverified_parity = false;
    LynxResult preverified_parity_rc = LYNX_SUCCESS;
    if (erasure_count == 0u) {
        syndrome_is_zero = true;
    } else {
        CycMtStatusSlot* slots = cyc_mt_init_status(pool_base, geom.eff_workers);
        uint8_t* const w_base = pool_base + geom.status_bytes;
        const detail::T16ErasureDecodePlan* hoisted_t16 =
            cyc_mt_try_hoist_t16_plan(plan, eras_local, erasure_count, geom, w_base);
        CycMtDecodeErasuresCtx ctx{
            &plan, ro_shards, eras_local, erasure_count, is_erased,
            staged_pool, true, geom, slots, w_base, 0u, hoisted_t16
        };
        exec->parallel_for(exec->ctx, geom.eff_workers, geom.tile_count, &cyc_mt_decode_erasures_task, &ctx);
        if (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
        const LynxResult dec_rc = cyc_mt_reduce_status(slots, geom.eff_workers);
        if (dec_rc != LYNX_SUCCESS) {
            return dec_rc;
        }
        if (is_t16_profile(plan.profile)) {
            bool all_pre = true;
            for (uint32_t w = 0u; w < geom.eff_workers; ++w) {
                if (slots[w].all_preverified == 0u) {
                    all_pre = false;
                    break;
                }
                if (slots[w].preverified_fail_rc != LYNX_SUCCESS && preverified_parity_rc == LYNX_SUCCESS) {
                    preverified_parity_rc = slots[w].preverified_fail_rc;
                }
            }
            has_preverified_parity = all_pre;
        }
        for (uint32_t i = 0u; i < erasure_count; ++i) {
            const uint32_t node = eras_local[i];
            staged_shards[node].data  = staged_pool[i];
            staged_shards[node].bytes = shard_bytes;
            set_mask_bit(commit_mask, node);
        }
    }

    const CyclicVerifyMtCbCtx vctx{&plan, exec, pool_base, pool_avail, has_preverified_parity, preverified_parity_rc};
    const lynx_ro_t parity_ctx = {&vctx, sizeof(vctx)};
    const LynxResult vtc_rc = lynx_internal::integrity::verify_and_commit_stripe(
        ec_mode, plan.wire_hash, auth, syndrome_is_zero,
        plan.k, plan.n, shard_bytes,
        staged_shards, commit_mask, caller_shards,
        &cyclic_parity_verify_mt_cb, parity_ctx);
    if (vtc_rc != LYNX_SUCCESS) {
        return vtc_rc;
    }
    if (out_err_count != nullptr) {
        *out_err_count = 0u;
    }
    return LYNX_SUCCESS;
}

} // namespace cyclic
} // namespace lynx
