/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_layouts.hpp — Persistent subpacket storage layouts for Clay Standard (100)
 * and Clay SHARED16 (101).
 *
 * Pure declarations & POD types (no inline function bodies in headers so -O0
 * builds never emit .text COMDAT groups or WEAK FUNC symbols).
 */

#ifndef LYNX_PROFILES_CLAY_LAYOUTS_HPP
#define LYNX_PROFILES_CLAY_LAYOUTS_HPP

#include "lynx/lynx.h"

#include <cstddef>
#include <cstdint>

namespace lynx_clay {

inline constexpr uint32_t kClayMaxR         = 4u;
inline constexpr uint32_t kClayMaxT         = 12u; /* q=2, t=12 -> alpha=4096 */
inline constexpr uint32_t kClayMaxMotherN   = 24u;
inline constexpr uint32_t kClayMaxAlpha     = 4096u;
inline constexpr uint32_t kShared16Alpha    = 16u;
inline constexpr uint8_t  kClayStandardC    = 0x02u;
inline constexpr uint8_t  kClayShared16C    = 0x07u;

/* Validated geometry and layout parameters for Clay (100) or SHARED16 (101). */
struct ClayGeometry {
    lynx_profile_t profile;
    LynxLayout  layout;
    uint32_t    layout_parameter;
    uint32_t    k;
    uint32_t    r;
    uint32_t    l;
    uint32_t    t;               /* Number of mother groups = ceil((k + r) / r) */
    uint32_t    n_real;          /* k + r */
    uint32_t    n_mother;        /* r * t */
    uint32_t    k0;              /* Mother data count = r * (t - 1) */
    uint32_t    alpha;           /* Subpacketization (r^t for 100; 16 for 101) */
    uint8_t     coupling_c;      /* 0x02 for 100; 0x07 for 101 */
    uint8_t     reserved0[3];
    uint64_t    shard_bytes;     /* Bound shard bytes (0 if size-agnostic query) */
    uint64_t    subpacket_bytes; /* shard_bytes / alpha (0 if shard_bytes == 0) */
};

/* Maximal contiguous physical slot run [start_slot, start_slot + slot_count). */
struct ClaySlotRun {
    uint16_t start_slot;
    uint16_t slot_count;
};

/* Per-helper logical plane, contiguous run, and device-sector access summary. */
struct ClayHelperExtents {
    uint32_t node;
    uint16_t logical_planes;
    uint16_t run_count;
    uint64_t sector_count;
};

/*
 * Validate and resolve Clay (100) or SHARED16 (101) configuration identically
 * to src/wire/lynx_wire.cpp (including LYNX_LAYOUT_AUTO resolution and
 * shard_bytes == 0 geometry-query mode).
 */
LynxResult clay_resolve_geometry(
    const lynx_config_t* cfg,
    ClayGeometry*        out_geom) noexcept;

/* Map external node index [0, k + r) -> mother node index [0, r * t). */
uint32_t clay_external_to_mother(
    const ClayGeometry& geom,
    uint32_t            ext_node) noexcept;

/*
 * Fill `out_p2l[phys_slot] = logical_plane` for all `phys_slot in [0, alpha)`
 * on external node `ext_node` (`cap >= geom.alpha`).
 */
LynxResult clay_layout_phys_to_logical(
    const ClayGeometry& geom,
    uint32_t            ext_node,
    uint16_t*           out_p2l,
    std::size_t         cap) noexcept;

/*
 * Fill `out_l2p[logical_plane] = phys_slot` for all `logical_plane in [0, alpha)`
 * on external node `ext_node` (`cap >= geom.alpha`).
 */
LynxResult clay_layout_logical_to_phys(
    const ClayGeometry& geom,
    uint32_t            ext_node,
    uint16_t*           out_l2p,
    std::size_t         cap) noexcept;

/*
 * Return a direct pointer to an immutable static `.rodata` physical-to-logical
 * or logical-to-physical table of length `geom.alpha` for static layouts
 * (`LINEAR`, `BALANCED`, `SECTOR_AWARE`, `SHARED_ROTATE`), or nullptr for
 * dynamic layouts (`HOT_GROUP`, `HELPER_MINIMAX`) or invalid arguments.
 */
const uint16_t* clay_layout_static_p2l(
    const ClayGeometry& geom,
    uint32_t            ext_node) noexcept;

const uint16_t* clay_layout_static_l2p(
    const ClayGeometry& geom,
    uint32_t            ext_node) noexcept;

/*
 * Query physical slot for a single `(ext_node, logical_plane)` matching
 * `lynx_plane_info` semantics.
 */
LynxResult clay_layout_plane_slot(
    const ClayGeometry& geom,
    uint32_t            ext_node,
    uint32_t            logical_plane,
    uint32_t*           out_phys_slot) noexcept;

/*
 * Enumerate maximal contiguous physical slot runs for a helper node given a
 * boolean mask `logical_mask[z] != 0` (`mask_len == geom.alpha`).
 *
 * `out_runs` may be NULL if only `out_stats` is needed; otherwise `runs_cap`
 * must be large enough to hold all runs (returns LYNX_STORAGE_TOO_SMALL with
 * zero caller mutation if `out_runs != NULL && runs_cap < run_count`).
 * If `subpacket_bytes > 0 && sector_bytes > 0`, computes exact distinct device
 * sectors touched by the requested physical slots.
 */
LynxResult clay_layout_enumerate_runs(
    const ClayGeometry& geom,
    uint32_t            ext_node,
    const uint8_t*      logical_mask,
    std::size_t         mask_len,
    uint64_t            subpacket_bytes,
    uint64_t            sector_bytes,
    ClaySlotRun*        out_runs,
    std::size_t         runs_cap,
    ClayHelperExtents*  out_stats) noexcept;

} // namespace lynx_clay

#endif /* LYNX_PROFILES_CLAY_LAYOUTS_HPP */
