/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * lrc_write_histogram.cpp — Test/benchmark-only LRC write-fanout histogram helper
 * (moved out of production liblynx in Round 3 LX-DEAD-06).
 */

#include "profiles/lrc/lrc_internal.hpp"

#include <cstring>

namespace lynx_internal {
namespace lrc {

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
