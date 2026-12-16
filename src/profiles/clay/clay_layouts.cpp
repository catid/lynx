/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_layouts.cpp — Persistent subpacket storage layouts for Clay SHARED16 (Profile 101).
 * Strictly ISA BASELINE (0 SIMD, 0 .init_array, 0 COMDATs, 0 heap allocations).
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "core/lynx_internal.hpp"
#include "profiles/clay/clay_layouts.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace lynx_clay {
namespace {

bool layout_spans_overlap(
    const void* a,
    std::size_t a_bytes,
    const void* b,
    std::size_t b_bytes) noexcept {
    if (a_bytes == 0u || b_bytes == 0u || a == nullptr || b == nullptr) {
        return false;
    }
    const auto a0 = reinterpret_cast<std::uintptr_t>(a);
    const auto b0 = reinterpret_cast<std::uintptr_t>(b);
    return (a0 < b0 + b_bytes) && (b0 < a0 + a_bytes);
}

/* Base 16-pair sequence for LYNX_SHARED_ROTATE (d0 + 4*d1). */
constexpr uint8_t kShared16BaseD0[16] = {
    0u, 1u, 1u, 2u, 2u, 3u, 3u, 0u,
    0u, 3u, 3u, 2u, 2u, 1u, 1u, 0u,
};
constexpr uint8_t kShared16BaseD1[16] = {
    0u, 0u, 1u, 1u, 2u, 2u, 3u, 3u,
    1u, 1u, 0u, 0u, 3u, 3u, 2u, 2u,
};

struct ClayStaticLayoutTables {
    uint16_t linear[kShared16Alpha];
    uint16_t shared_rotate_p2l[8][kShared16Alpha];
    uint16_t shared_rotate_l2p[8][kShared16Alpha];
};

consteval ClayStaticLayoutTables make_static_layout_tables() noexcept {
    ClayStaticLayoutTables tbl{};
    for (uint32_t p = 0u; p < kShared16Alpha; ++p) {
        tbl.linear[p] = static_cast<uint16_t>(p);
    }
    for (uint32_t odd_group = 0u; odd_group < 2u; ++odd_group) {
        for (uint32_t uh = 0u; uh < 4u; ++uh) {
            const uint32_t tid = (odd_group << 2u) | uh;
            for (uint32_t slot = 0u; slot < kShared16Alpha; ++slot) {
                const uint32_t ar = (static_cast<uint32_t>(kShared16BaseD0[slot]) + uh) & 3u;
                const uint32_t b0 = static_cast<uint32_t>(kShared16BaseD1[slot]);
                const uint32_t z0 = (odd_group != 0u) ? b0 : ar;
                const uint32_t z1 = (odd_group != 0u) ? ar : b0;
                const uint32_t z  = z0 + 4u * z1;
                tbl.shared_rotate_p2l[tid][slot] = static_cast<uint16_t>(z);
                tbl.shared_rotate_l2p[tid][z]    = static_cast<uint16_t>(slot);
            }
        }
    }
    return tbl;
}

constexpr ClayStaticLayoutTables kStaticLayouts = make_static_layout_tables();

} // namespace

LynxResult clay_resolve_geometry(
    const lynx_config_t* cfg,
    ClayGeometry*        out_geom) noexcept {
    if (!cfg || !out_geom) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (cfg->struct_size != sizeof(lynx_config_t)) {
        return LYNX_ABI_MISMATCH;
    }

    LynxCode    fam  = cfg->family;
    LynxProfile prof = cfg->profile;
    LynxLayout  lay  = cfg->layout;

    if (fam == 0u) {
        if (prof == LYNX_CLAY_SHARED16) {
            fam = LYNX_CODE_CLAY;
        } else if (prof == LYNX_PROFILE_AUTO &&
                   cfg->l == 0u && cfg->r >= 2u && cfg->r <= 4u &&
                   cfg->k >= 2u && cfg->k <= 20u) {
            fam = LYNX_CODE_CLAY;
        } else {
            return LYNX_UNSUPPORTED;
        }
    }
    if (fam != LYNX_CODE_CLAY) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (prof == LYNX_PROFILE_AUTO) {
        prof = LYNX_CLAY_SHARED16;
    }
    if (prof != LYNX_CLAY_SHARED16) {
        return LYNX_UNSUPPORTED;
    }
    if (cfg->l != 0u || cfg->r != 4u ||
        (cfg->k != 6u && cfg->k != 10u && cfg->k != 12u &&
         cfg->k != 16u && cfg->k != 20u)) {
        return LYNX_INVALID_GEOMETRY;
    }
    if (lay == LYNX_LAYOUT_AUTO) {
        if (cfg->layout_parameter != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
        lay = LYNX_SHARED_ROTATE;
    }
    if (lay != LYNX_LAYOUT_LINEAR && lay != LYNX_SHARED_ROTATE) {
        return LYNX_UNSUPPORTED;
    }
    if (cfg->layout_parameter != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }

    const uint32_t t = (cfg->k + cfg->r + cfg->r - 1u) / cfg->r;
    ClayGeometry g{};
    g.profile          = LYNX_CLAY_SHARED16;
    g.layout           = lay;
    g.layout_parameter = 0u;
    g.k                = cfg->k;
    g.r                = cfg->r;
    g.l                = 0u;
    g.t                = t;
    g.n_real           = cfg->k + cfg->r;
    g.n_mother         = cfg->r * t;
    g.k0               = cfg->r * (t - 1u);
    g.alpha            = kShared16Alpha;
    g.coupling_c       = kClayShared16C;

    if (cfg->shard_bytes != 0u) {
        if (cfg->shard_bytes < 1024u || (cfg->shard_bytes % 1024u) != 0u) {
            return LYNX_INVALID_SIZE;
        }
        g.shard_bytes     = cfg->shard_bytes;
        g.subpacket_bytes = cfg->shard_bytes / kShared16Alpha;
    }

    *out_geom = g;
    return LYNX_SUCCESS;
}

uint32_t clay_external_to_mother(
    const ClayGeometry& geom,
    uint32_t            ext_node) noexcept {
    if (ext_node < geom.k) {
        return ext_node;
    }
    return geom.k0 + (ext_node - geom.k);
}

const uint16_t* clay_layout_static_p2l(
    const ClayGeometry& geom,
    uint32_t            ext_node) noexcept {
    if (geom.profile != LYNX_CLAY_SHARED16 || geom.alpha != kShared16Alpha ||
        ext_node >= geom.n_real) {
        return nullptr;
    }
    switch (geom.layout) {
        case LYNX_LAYOUT_LINEAR:
            return kStaticLayouts.linear;
        case LYNX_SHARED_ROTATE: {
            const uint32_t m   = clay_external_to_mother(geom, ext_node);
            const uint32_t tid = (((m >> 2u) & 1u) << 2u) | (m & 3u);
            return kStaticLayouts.shared_rotate_p2l[tid];
        }
        default:
            return nullptr;
    }
}

const uint16_t* clay_layout_static_l2p(
    const ClayGeometry& geom,
    uint32_t            ext_node) noexcept {
    if (geom.profile != LYNX_CLAY_SHARED16 || geom.alpha != kShared16Alpha ||
        ext_node >= geom.n_real) {
        return nullptr;
    }
    switch (geom.layout) {
        case LYNX_LAYOUT_LINEAR:
            return kStaticLayouts.linear;
        case LYNX_SHARED_ROTATE: {
            const uint32_t m   = clay_external_to_mother(geom, ext_node);
            const uint32_t tid = (((m >> 2u) & 1u) << 2u) | (m & 3u);
            return kStaticLayouts.shared_rotate_l2p[tid];
        }
        default:
            return nullptr;
    }
}

LynxResult clay_layout_phys_to_logical(
    const ClayGeometry& geom,
    uint32_t            ext_node,
    uint16_t*           out_p2l,
    std::size_t         cap) noexcept {
    if (!out_p2l || ext_node >= geom.n_real || geom.alpha != kShared16Alpha) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (cap < static_cast<std::size_t>(geom.alpha)) {
        return LYNX_STORAGE_TOO_SMALL;
    }
    const uint16_t* st = clay_layout_static_p2l(geom, ext_node);
    if (st != nullptr) {
        std::memcpy(out_p2l, st, static_cast<std::size_t>(geom.alpha) * sizeof(uint16_t));
        return LYNX_SUCCESS;
    }
    return LYNX_UNSUPPORTED;
}

LynxResult clay_layout_logical_to_phys(
    const ClayGeometry& geom,
    uint32_t            ext_node,
    uint16_t*           out_l2p,
    std::size_t         cap) noexcept {
    if (!out_l2p || ext_node >= geom.n_real || geom.alpha != kShared16Alpha) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (cap < static_cast<std::size_t>(geom.alpha)) {
        return LYNX_STORAGE_TOO_SMALL;
    }
    const uint16_t* st = clay_layout_static_l2p(geom, ext_node);
    if (st != nullptr) {
        std::memcpy(out_l2p, st, static_cast<std::size_t>(geom.alpha) * sizeof(uint16_t));
        return LYNX_SUCCESS;
    }
    return LYNX_UNSUPPORTED;
}

LynxResult clay_layout_plane_slot(
    const ClayGeometry& geom,
    uint32_t            ext_node,
    uint32_t            logical_plane,
    uint32_t*           out_phys_slot) noexcept {
    if (!out_phys_slot || ext_node >= geom.n_real || logical_plane >= geom.alpha) {
        return LYNX_INVALID_ARGUMENT;
    }
    const uint16_t* st = clay_layout_static_l2p(geom, ext_node);
    if (st != nullptr) {
        *out_phys_slot = static_cast<uint32_t>(st[logical_plane]);
        return LYNX_SUCCESS;
    }
    uint16_t l2p[kClayMaxAlpha];
    const LynxResult rc = clay_layout_logical_to_phys(geom, ext_node, l2p, geom.alpha);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    *out_phys_slot = static_cast<uint32_t>(l2p[logical_plane]);
    return LYNX_SUCCESS;
}

LynxResult clay_layout_enumerate_runs(
    const ClayGeometry& geom,
    uint32_t            ext_node,
    const uint8_t*      logical_mask,
    std::size_t         mask_len,
    uint64_t            subpacket_bytes,
    uint64_t            sector_bytes,
    ClaySlotRun*        out_runs,
    std::size_t         runs_cap,
    ClayHelperExtents*  out_stats) noexcept {
    if (!logical_mask || ext_node >= geom.n_real ||
        mask_len != static_cast<std::size_t>(geom.alpha)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!out_runs && runs_cap > 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (out_runs != nullptr && runs_cap > (SIZE_MAX / sizeof(ClaySlotRun))) {
        return LYNX_OVERFLOW;
    }
    const std::size_t runs_bytes = runs_cap * sizeof(ClaySlotRun);
    if (out_runs != nullptr &&
        layout_spans_overlap(out_runs, runs_bytes, logical_mask, mask_len)) {
        return LYNX_OVERLAP;
    }
    if (out_stats != nullptr &&
        (layout_spans_overlap(out_stats, sizeof(ClayHelperExtents), logical_mask, mask_len) ||
         (out_runs != nullptr &&
          layout_spans_overlap(out_stats, sizeof(ClayHelperExtents), out_runs, runs_bytes)))) {
        return LYNX_OVERLAP;
    }
    if (subpacket_bytes > 0u &&
        subpacket_bytes > UINT64_MAX / static_cast<uint64_t>(geom.alpha)) {
        return LYNX_OVERFLOW;
    }

    uint16_t p2l_stack[kClayMaxAlpha];
    const uint16_t* p2l = clay_layout_static_p2l(geom, ext_node);
    if (p2l == nullptr) {
        const LynxResult rc = clay_layout_phys_to_logical(geom, ext_node, p2l_stack, geom.alpha);
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
        p2l = p2l_stack;
    }

    /* Single-pass fast path when sector accounting is off and runs_cap >= alpha (cannot overflow). */
    if (sector_bytes == 0u && out_runs != nullptr && runs_cap >= static_cast<std::size_t>(geom.alpha)) {
        uint32_t logical_planes = 0u;
        uint32_t r_idx          = 0u;
        uint32_t cur_start      = 0u;
        uint32_t cur_len        = 0u;
        for (uint32_t slot = 0u; slot < geom.alpha; ++slot) {
            if (logical_mask[p2l[slot]] != 0u) {
                ++logical_planes;
                if (cur_len == 0u) {
                    cur_start = slot;
                }
                ++cur_len;
            } else if (cur_len > 0u) {
                out_runs[r_idx].start_slot = static_cast<uint16_t>(cur_start);
                out_runs[r_idx].slot_count = static_cast<uint16_t>(cur_len);
                ++r_idx;
                cur_len = 0u;
            }
        }
        if (cur_len > 0u) {
            out_runs[r_idx].start_slot = static_cast<uint16_t>(cur_start);
            out_runs[r_idx].slot_count = static_cast<uint16_t>(cur_len);
            ++r_idx;
        }
        if (out_stats != nullptr) {
            out_stats->node           = ext_node;
            out_stats->logical_planes = static_cast<uint16_t>(logical_planes);
            out_stats->run_count      = static_cast<uint16_t>(r_idx);
            out_stats->sector_count   = 0u;
        }
        return LYNX_SUCCESS;
    }

    /* First pass: compute exact logical count, run count, and distinct sectors. */
    uint32_t logical_planes = 0u;
    uint32_t run_count = 0u;
    uint64_t sector_count = 0u;
    bool in_run = false;
    bool has_last_sector = false;
    uint64_t last_sector = 0u;

    for (uint32_t slot = 0u; slot < geom.alpha; ++slot) {
        const uint32_t z = static_cast<uint32_t>(p2l[slot]);
        const bool active = (logical_mask[z] != 0u);
        if (active) {
            ++logical_planes;
            if (!in_run) {
                ++run_count;
                in_run = true;
            }
            if (subpacket_bytes > 0u && sector_bytes > 0u) {
                const uint64_t byte_start = static_cast<uint64_t>(slot) * subpacket_bytes;
                const uint64_t byte_end   = byte_start + subpacket_bytes - 1u;
                const uint64_t s_first    = byte_start / sector_bytes;
                const uint64_t s_last     = byte_end / sector_bytes;
                if (!has_last_sector) {
                    const uint64_t diff = s_last - s_first;
                    if (diff == UINT64_MAX || (diff + 1u) > UINT64_MAX - sector_count) {
                        return LYNX_OVERFLOW;
                    }
                    sector_count += (diff + 1u);
                    last_sector = s_last;
                    has_last_sector = true;
                } else if (s_last > last_sector) {
                    const uint64_t new_first = (s_first > last_sector + 1u)
                                                   ? s_first
                                                   : (last_sector + 1u);
                    const uint64_t diff = s_last - new_first;
                    if (diff == UINT64_MAX || (diff + 1u) > UINT64_MAX - sector_count) {
                        return LYNX_OVERFLOW;
                    }
                    sector_count += (diff + 1u);
                    last_sector = s_last;
                }
            }
        } else {
            in_run = false;
        }
    }

    if (out_runs != nullptr && runs_cap < static_cast<std::size_t>(run_count)) {
        return LYNX_STORAGE_TOO_SMALL;
    }

    /* Second pass: emit maximal contiguous runs only after capacity is verified. */
    if (out_runs != nullptr) {
        uint32_t r_idx = 0u;
        uint32_t cur_start = 0u;
        uint32_t cur_len = 0u;
        for (uint32_t slot = 0u; slot < geom.alpha; ++slot) {
            const uint32_t z = static_cast<uint32_t>(p2l[slot]);
            if (logical_mask[z] != 0u) {
                if (cur_len == 0u) {
                    cur_start = slot;
                }
                ++cur_len;
            } else if (cur_len > 0u) {
                out_runs[r_idx].start_slot = static_cast<uint16_t>(cur_start);
                out_runs[r_idx].slot_count = static_cast<uint16_t>(cur_len);
                ++r_idx;
                cur_len = 0u;
            }
        }
        if (cur_len > 0u) {
            out_runs[r_idx].start_slot = static_cast<uint16_t>(cur_start);
            out_runs[r_idx].slot_count = static_cast<uint16_t>(cur_len);
        }
    }

    if (out_stats != nullptr) {
        out_stats->node           = ext_node;
        out_stats->logical_planes = static_cast<uint16_t>(logical_planes);
        out_stats->run_count      = static_cast<uint16_t>(run_count);
        out_stats->sector_count   = sector_count;
    }
    return LYNX_SUCCESS;
}

} // namespace lynx_clay
