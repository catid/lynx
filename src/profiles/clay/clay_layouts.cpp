/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_layouts.cpp — Persistent subpacket storage layouts for Clay Standard
 * (Profile 100) and Clay SHARED16 (Profile 101).
 *
 * Strictly portable baseline scalar C++20: zero SIMD instructions, zero heap
 * allocations, zero .init_array, zero COMDAT / WEAK FUNC symbols.
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "core/lynx_internal.hpp"
#include "profiles/clay/clay_layouts.hpp"
#include "profiles/clay/clay_minimax_tables.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace lynx_clay {
namespace {

/* Checked integer power base^exp returning 0 if result exceeds limit. */
uint32_t ipow_u32_checked(uint32_t base, uint32_t exp, uint32_t limit) noexcept {
    uint64_t acc = 1u;
    for (uint32_t i = 0u; i < exp; ++i) {
        acc *= static_cast<uint64_t>(base);
        if (acc > static_cast<uint64_t>(limit)) {
            return 0u;
        }
    }
    return static_cast<uint32_t>(acc);
}

bool layout_spans_overlap(
    const void* p1,
    std::size_t l1,
    const void* p2,
    std::size_t l2) noexcept {
    if (!p1 || !p2 || l1 == 0u || l2 == 0u) {
        return false;
    }
    const std::uintptr_t a0 = reinterpret_cast<std::uintptr_t>(p1);
    const std::uintptr_t b0 = reinterpret_cast<std::uintptr_t>(p2);
    const std::uintptr_t a1 = (l1 > UINTPTR_MAX - a0) ? UINTPTR_MAX : (a0 + l1);
    const std::uintptr_t b1 = (l2 > UINTPTR_MAX - b0) ? UINTPTR_MAX : (b0 + l2);
    return (a0 < b1) && (b0 < a1);
}

/* Cyclic 2-digit quaternary Gray sequence G2[0..15] (d0 + 4*d1). */
constexpr uint8_t kGray2[16] = {
    0u, 1u, 5u, 6u, 10u, 11u, 15u, 12u,
    4u, 7u, 3u, 2u, 14u, 13u,  9u,  8u,
};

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
    uint16_t linear[kClayMaxAlpha];
    uint16_t balanced_c4_p2l[256];
    uint16_t balanced_c4_l2p[256];
    uint16_t balanced_c5_p2l[1024];
    uint16_t balanced_c5_l2p[1024];
    uint16_t sector_q4_t5_p2l[1024];
    uint16_t sector_q4_t5_l2p[1024];
    uint16_t shared_rotate_p2l[8][16];
    uint16_t shared_rotate_l2p[8][16];
};

consteval ClayStaticLayoutTables make_static_layout_tables() noexcept {
    ClayStaticLayoutTables tbl{};

    for (uint32_t p = 0u; p < kClayMaxAlpha; ++p) {
        tbl.linear[p] = static_cast<uint16_t>(p);
    }

    /* Balanced C4 (q=4, t=4, alpha=256). */
    {
        uint32_t i0 = 0u;
        uint32_t i1 = 0u;
        uint32_t slot = 0u;
        for (uint32_t cyc = 0u; cyc < 16u; ++cyc) {
            for (uint32_t s = 0u; s < 16u; ++s) {
                const uint32_t z = static_cast<uint32_t>(kGray2[i0]) |
                                   (static_cast<uint32_t>(kGray2[i1]) << 4u);
                tbl.balanced_c4_p2l[slot] = static_cast<uint16_t>(z);
                tbl.balanced_c4_l2p[z]    = static_cast<uint16_t>(slot);
                ++slot;
                if (s < 9u) {
                    i0 = (i0 + 1u) & 15u;
                } else {
                    i1 = (i1 + 1u) & 15u;
                }
            }
        }
    }

    /* Balanced C5 (q=4, t=5, alpha=1024). */
    {
        uint32_t k = 0u;
        uint32_t d4 = 0u;
        uint32_t slot = 0u;
        for (uint32_t cyc = 0u; cyc < 256u; ++cyc) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t z = static_cast<uint32_t>(tbl.balanced_c4_p2l[k]) | (d4 << 8u);
                tbl.balanced_c5_p2l[slot] = static_cast<uint16_t>(z);
                tbl.balanced_c5_l2p[z]    = static_cast<uint16_t>(slot);
                ++slot;
                if (s < 3u) {
                    k = (k + 1u) & 255u;
                } else {
                    d4 = (d4 + 1u) & 3u;
                }
            }
        }
    }

    /*
     * 32-class 2x2 low-bit block packing for q=4, t=5 (alpha=1024) matching
     * ARCHITECTURE.md:202 (84..92 of 256 4 KiB blocks/helper at 1 MiB shards).
     */
    {
        uint32_t slot = 0u;
        for (uint32_t h = 0u; h < 32u; ++h) {
            const uint32_t a = h % 5u;
            const uint32_t b = (h + 1u) % 5u;
            uint32_t fixed[3] = {0u, 0u, 0u};
            uint32_t f_idx = 0u;
            for (uint32_t g = 0u; g < 5u; ++g) {
                if (g != a && g != b) {
                    fixed[f_idx++] = g;
                }
            }
            uint32_t hi[5] = {0u, 0u, 0u, 0u, 0u};
            for (uint32_t g = 0u; g < 5u; ++g) {
                hi[g] = (h >> g) & 1u;
            }
            for (uint32_t m = 0u; m < 8u; ++m) {
                uint32_t lo[5] = {0u, 0u, 0u, 0u, 0u};
                for (uint32_t idx = 0u; idx < 3u; ++idx) {
                    lo[fixed[idx]] = (m >> idx) & 1u;
                }
                for (uint32_t lb = 0u; lb < 2u; ++lb) {
                    for (uint32_t la = 0u; la < 2u; ++la) {
                        lo[a] = la;
                        lo[b] = lb;
                        uint32_t z = 0u;
                        for (uint32_t g = 0u; g < 5u; ++g) {
                            const uint32_t digit = (hi[g] << 1u) | lo[g];
                            z |= (digit << (2u * g));
                        }
                        tbl.sector_q4_t5_p2l[slot] = static_cast<uint16_t>(z);
                        tbl.sector_q4_t5_l2p[z]    = static_cast<uint16_t>(slot);
                        ++slot;
                    }
                }
            }
        }
    }

    /* SHARED_ROTATE (8 distinct tables indexed by ((gh & 1) << 2) | uh). */
    for (uint32_t odd_group = 0u; odd_group < 2u; ++odd_group) {
        for (uint32_t uh = 0u; uh < 4u; ++uh) {
            const uint32_t tid = (odd_group << 2u) | uh;
            for (uint32_t slot = 0u; slot < 16u; ++slot) {
                const uint32_t ar = (static_cast<uint32_t>(kShared16BaseD0[slot]) + uh) & 3u;
                const uint32_t b0 = static_cast<uint32_t>(kShared16BaseD1[slot]);
                const uint32_t z0 = (odd_group != 0u) ? b0 : ar;
                const uint32_t z1 = (odd_group != 0u) ? ar : b0;
                const uint32_t z  = z0 | (z1 << 2u);
                tbl.shared_rotate_p2l[tid][slot] = static_cast<uint16_t>(z);
                tbl.shared_rotate_l2p[tid][z]    = static_cast<uint16_t>(slot);
            }
        }
    }

    return tbl;
}

/* Look up immutable canonical compressed signature table for HELPER_MINIMAX. */
constexpr bool select_minimax_table(
    uint32_t         t,
    const uint32_t   sizes[5],
    const uint16_t** out_tbl,
    uint32_t*        out_len) noexcept {
    if (t == 4u) {
        const uint32_t s0 = sizes[0];
        const uint32_t s3 = sizes[3];
        if (s0 == 3u && s3 == 1u) {
            *out_tbl = tables::k_hm_t4_3441;
            *out_len = 128u;
            return true;
        }
        if (s0 == 4u && s3 == 0u) {
            *out_tbl = tables::k_hm_t4_4440;
            *out_len = 64u;
            return true;
        }
        if (s0 == 3u && s3 == 2u) {
            *out_tbl = tables::k_hm_t4_3442;
            *out_len = 192u;
            return true;
        }
        if (s0 == 4u && s3 == 1u) {
            *out_tbl = tables::k_hm_t4_4441;
            *out_len = 128u;
            return true;
        }
        if (s0 == 3u && s3 == 3u) {
            *out_tbl = tables::k_hm_t4_3443;
            *out_len = 256u;
            return true;
        }
        if (s0 == 4u && s3 == 2u) {
            *out_tbl = tables::k_hm_t4_4442;
            *out_len = 192u;
            return true;
        }
        if (s0 == 3u && s3 == 4u) {
            *out_tbl = tables::k_hm_t4_3444;
            *out_len = 256u;
            return true;
        }
        return false;
    }
    if (t == 5u) {
        const uint32_t s0 = sizes[0];
        const uint32_t s4 = sizes[4];
        if (s0 == 3u && s4 == 1u) {
            *out_tbl = tables::k_hm_t5_34441;
            *out_len = 512u;
            return true;
        }
        if (s0 == 4u && s4 == 0u) {
            *out_tbl = tables::k_hm_t5_44440;
            *out_len = 256u;
            return true;
        }
        if (s0 == 3u && s4 == 2u) {
            *out_tbl = tables::k_hm_t5_34442;
            *out_len = 768u;
            return true;
        }
        if (s0 == 4u && s4 == 1u) {
            *out_tbl = tables::k_hm_t5_44441;
            *out_len = 512u;
            return true;
        }
        if (s0 == 3u && s4 == 3u) {
            *out_tbl = tables::k_hm_t5_34443;
            *out_len = 1024u;
            return true;
        }
        if (s0 == 4u && s4 == 2u) {
            *out_tbl = tables::k_hm_t5_44442;
            *out_len = 768u;
            return true;
        }
        if (s0 == 3u && s4 == 4u) {
            *out_tbl = tables::k_hm_t5_34444;
            *out_len = 1024u;
            return true;
        }
        return false;
    }
    return false;
}

/*
 * Expand canonical HELPER_MINIMAX compressed signature table into physical-slot
 * logical plane order (`out_p2l`, nullable) and/or logical-to-physical slot
 * order (`out_l2p`, nullable) for mother node `mother_node` (q = 4, t in {4, 5}).
 */
constexpr LynxResult build_helper_minimax_impl(
    const ClayGeometry& geom,
    uint32_t            mother_node,
    uint16_t*           out_p2l,
    uint16_t*           out_l2p) noexcept {
    const uint32_t q = 4u;
    const uint32_t t = geom.t;
    const uint32_t k = geom.k;
    const uint32_t k0 = geom.k0;
    const uint32_t n_mother = geom.n_mother;
    const bool has_short = ((k & 3u) != 0u);
    const uint32_t short_g = t - 2u;
    const uint32_t self_g = mother_node >> 2u;

    uint8_t grp_vals[5][4]{};
    uint32_t grp_cnt[5] = {0u, 0u, 0u, 0u, 0u};
    for (uint32_t g = 0u; g < t; ++g) {
        for (uint32_t u = 0u; u < q; ++u) {
            const uint32_t m = (g << 2u) | u;
            const bool is_real = (m < k) || (m >= k0 && m < n_mother);
            if (is_real && m != mother_node) {
                grp_vals[g][grp_cnt[g]++] = static_cast<uint8_t>(u);
            }
        }
    }

    uint32_t order[5]{};
    uint32_t key_pri[5]{};
    for (uint32_t g = 0u; g < t; ++g) {
        order[g] = g;
        if (has_short && g == short_g) {
            key_pri[g] = 2u;
        } else if (g == self_g) {
            key_pri[g] = 0u;
        } else {
            key_pri[g] = 1u;
        }
    }
    for (uint32_t i = 1u; i < t; ++i) {
        const uint32_t og = order[i];
        const uint32_t kp = key_pri[og];
        uint32_t j = i;
        while (j > 0u) {
            const uint32_t prev_g = order[j - 1u];
            const uint32_t prev_p = key_pri[prev_g];
            if (prev_p > kp || (prev_p == kp && prev_g > og)) {
                order[j] = prev_g;
                --j;
            } else {
                break;
            }
        }
        order[j] = og;
    }

    uint32_t sizes[5] = {0u, 0u, 0u, 0u, 0u};
    for (uint32_t h = 0u; h < t; ++h) {
        sizes[h] = grp_cnt[order[h]];
    }

    const uint16_t* tbl = nullptr;
    uint32_t tbl_len = 0u;
    if (!select_minimax_table(t, sizes, &tbl, &tbl_len)) {
        return LYNX_INTERNAL_ERROR;
    }

    uint8_t wild_vals[5][4]{};
    uint32_t wild_cnt[5] = {0u, 0u, 0u, 0u, 0u};
    for (uint32_t g = 0u; g < t; ++g) {
        for (uint32_t d = 0u; d < q; ++d) {
            bool found = false;
            for (uint32_t idx = 0u; idx < grp_cnt[g]; ++idx) {
                if (grp_vals[g][idx] == static_cast<uint8_t>(d)) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                wild_vals[g][wild_cnt[g]++] = static_cast<uint8_t>(d);
            }
        }
    }

    uint16_t lut[5][4]{};
    const uint32_t h_last = t - 1u;
    for (uint32_t h = 0u; h < h_last; ++h) {
        const uint32_t g  = order[h];
        const uint32_t sh = 2u * g;
        if (grp_cnt[g] < 3u || wild_cnt[g] > 1u) {
            return LYNX_INTERNAL_ERROR;
        }
        for (uint32_t v = 0u; v < 4u; ++v) {
            const uint32_t digit = (v < grp_cnt[g])
                                       ? static_cast<uint32_t>(grp_vals[g][v])
                                       : static_cast<uint32_t>(wild_vals[g][0]);
            lut[h][v] = static_cast<uint16_t>(digit << sh);
        }
    }

    const uint32_t g_last  = order[h_last];
    const uint32_t sh_last = 2u * g_last;
    const uint32_t g_lcnt  = grp_cnt[g_last];
    const uint32_t g_wcnt  = wild_cnt[g_last];

    if (g_wcnt <= 1u) {
        if (tbl_len != geom.alpha) {
            return LYNX_INTERNAL_ERROR;
        }
        for (uint32_t v = 0u; v < 4u; ++v) {
            const uint32_t digit = (v < g_lcnt)
                                       ? static_cast<uint32_t>(grp_vals[g_last][v])
                                       : static_cast<uint32_t>(wild_vals[g_last][0]);
            lut[h_last][v] = static_cast<uint16_t>(digit << sh_last);
        }
        const uint16_t* const l0 = lut[0];
        const uint16_t* const l1 = lut[1];
        const uint16_t* const l2 = lut[2];
        const uint16_t* const l3 = lut[3];
        if (t == 5u) {
            const uint16_t* const l4 = lut[4];
            if (out_p2l != nullptr && out_l2p != nullptr) {
                for (uint32_t ti = 0u; ti < 1024u; ++ti) {
                    const uint32_t sig = static_cast<uint32_t>(tbl[ti]);
                    const uint16_t z = static_cast<uint16_t>(
                        l0[sig & 3u] |
                        l1[(sig >> 2u) & 3u] |
                        l2[(sig >> 4u) & 3u] |
                        l3[(sig >> 6u) & 3u] |
                        l4[(sig >> 8u) & 3u]);
                    out_p2l[ti] = z;
                    out_l2p[z]  = static_cast<uint16_t>(ti);
                }
            } else if (out_p2l != nullptr) {
                for (uint32_t ti = 0u; ti < 1024u; ++ti) {
                    const uint32_t sig = static_cast<uint32_t>(tbl[ti]);
                    out_p2l[ti] = static_cast<uint16_t>(
                        l0[sig & 3u] |
                        l1[(sig >> 2u) & 3u] |
                        l2[(sig >> 4u) & 3u] |
                        l3[(sig >> 6u) & 3u] |
                        l4[(sig >> 8u) & 3u]);
                }
            } else if (out_l2p != nullptr) {
                for (uint32_t ti = 0u; ti < 1024u; ++ti) {
                    const uint32_t sig = static_cast<uint32_t>(tbl[ti]);
                    const uint32_t z = static_cast<uint32_t>(
                        l0[sig & 3u] |
                        l1[(sig >> 2u) & 3u] |
                        l2[(sig >> 4u) & 3u] |
                        l3[(sig >> 6u) & 3u] |
                        l4[(sig >> 8u) & 3u]);
                    out_l2p[z] = static_cast<uint16_t>(ti);
                }
            }
            return LYNX_SUCCESS;
        }
        if (out_p2l != nullptr && out_l2p != nullptr) {
            for (uint32_t ti = 0u; ti < 256u; ++ti) {
                const uint32_t sig = static_cast<uint32_t>(tbl[ti]);
                const uint16_t z = static_cast<uint16_t>(
                    l0[sig & 3u] |
                    l1[(sig >> 2u) & 3u] |
                    l2[(sig >> 4u) & 3u] |
                    l3[(sig >> 6u) & 3u]);
                out_p2l[ti] = z;
                out_l2p[z]  = static_cast<uint16_t>(ti);
            }
        } else if (out_p2l != nullptr) {
            for (uint32_t ti = 0u; ti < 256u; ++ti) {
                const uint32_t sig = static_cast<uint32_t>(tbl[ti]);
                out_p2l[ti] = static_cast<uint16_t>(
                    l0[sig & 3u] |
                    l1[(sig >> 2u) & 3u] |
                    l2[(sig >> 4u) & 3u] |
                    l3[(sig >> 6u) & 3u]);
            }
        } else if (out_l2p != nullptr) {
            for (uint32_t ti = 0u; ti < 256u; ++ti) {
                const uint32_t sig = static_cast<uint32_t>(tbl[ti]);
                const uint32_t z = static_cast<uint32_t>(
                    l0[sig & 3u] |
                    l1[(sig >> 2u) & 3u] |
                    l2[(sig >> 4u) & 3u] |
                    l3[(sig >> 6u) & 3u]);
                out_l2p[z] = static_cast<uint16_t>(ti);
            }
        }
        return LYNX_SUCCESS;
    }

    uint16_t last_grp[4]{};
    uint16_t last_wild[4]{};
    for (uint32_t v = 0u; v < g_lcnt; ++v) {
        last_grp[v] = static_cast<uint16_t>(static_cast<uint32_t>(grp_vals[g_last][v]) << sh_last);
    }
    for (uint32_t w = 0u; w < g_wcnt; ++w) {
        last_wild[w] = static_cast<uint16_t>(static_cast<uint32_t>(wild_vals[g_last][w]) << sh_last);
    }

    const uint16_t* const l0 = lut[0];
    const uint16_t* const l1 = lut[1];
    const uint16_t* const l2 = lut[2];
    const uint16_t* const l3 = lut[3];
    const uint32_t sig_last_sh = 2u * h_last;
    uint32_t out_pos = 0u;

    for (uint32_t ti = 0u; ti < tbl_len; ++ti) {
        const uint32_t sig = static_cast<uint32_t>(tbl[ti]);
        uint16_t z_lo = static_cast<uint16_t>(
            l0[sig & 3u] |
            l1[(sig >> 2u) & 3u] |
            l2[(sig >> 4u) & 3u]);
        if (t == 5u) {
            z_lo = static_cast<uint16_t>(z_lo | l3[(sig >> 6u) & 3u]);
        }
        const uint32_t v_last = sig >> sig_last_sh;
        if (v_last < g_lcnt) {
            if (out_pos >= geom.alpha) {
                return LYNX_INTERNAL_ERROR;
            }
            const uint16_t z = static_cast<uint16_t>(z_lo | last_grp[v_last]);
            if (out_p2l != nullptr) {
                out_p2l[out_pos] = z;
            }
            if (out_l2p != nullptr) {
                out_l2p[z] = static_cast<uint16_t>(out_pos);
            }
            ++out_pos;
        } else {
            if (out_pos + g_wcnt > geom.alpha) {
                return LYNX_INTERNAL_ERROR;
            }
            for (uint32_t w = 0u; w < g_wcnt; ++w) {
                const uint16_t z = static_cast<uint16_t>(z_lo | last_wild[w]);
                if (out_p2l != nullptr) {
                    out_p2l[out_pos] = z;
                }
                if (out_l2p != nullptr) {
                    out_l2p[z] = static_cast<uint16_t>(out_pos);
                }
                ++out_pos;
            }
        }
    }
    if (out_pos != geom.alpha) {
        return LYNX_INTERNAL_ERROR;
    }
    return LYNX_SUCCESS;
}

template <uint32_t kNodes, uint32_t kAlpha>
struct ClayStaticMinimaxTable {
    uint16_t p2l[kNodes][kAlpha];
    uint16_t l2p[kNodes][kAlpha];
    bool     ok;
};

template <uint32_t kData, uint32_t kT, uint32_t kAlpha>
consteval ClayStaticMinimaxTable<kData + 4u, kAlpha> make_static_minimax_table() noexcept {
    ClayStaticMinimaxTable<kData + 4u, kAlpha> out{};
    out.ok = true;
    ClayGeometry g{};
    g.profile  = LYNX_PROFILE_CLAY_STANDARD;
    g.layout   = LYNX_HELPER_MINIMAX;
    g.k        = kData;
    g.r        = 4u;
    g.t        = kT;
    g.n_real   = kData + 4u;
    g.n_mother = 4u * kT;
    g.k0       = 4u * (kT - 1u);
    g.alpha    = kAlpha;
    for (uint32_t ext = 0u; ext < kData + 4u; ++ext) {
        const uint32_t m = (ext < kData) ? ext : (g.k0 + (ext - kData));
        if (build_helper_minimax_impl(g, m, out.p2l[ext], out.l2p[ext]) != LYNX_SUCCESS) {
            out.ok = false;
        }
    }
    return out;
}

constexpr ClayStaticLayoutTables kStaticLayouts = make_static_layout_tables();
constexpr ClayStaticMinimaxTable<14u, 256u>  kStaticMinimax10_4 = make_static_minimax_table<10u, 4u, 256u>();
constexpr ClayStaticMinimaxTable<16u, 256u>  kStaticMinimax12_4 = make_static_minimax_table<12u, 4u, 256u>();
constexpr ClayStaticMinimaxTable<20u, 1024u> kStaticMinimax16_4 = make_static_minimax_table<16u, 5u, 1024u>();
static_assert(kStaticMinimax10_4.ok && kStaticMinimax12_4.ok && kStaticMinimax16_4.ok,
              "consteval HELPER_MINIMAX table generation failed");

void build_hot_group(
    uint32_t  q,
    uint32_t  t,
    uint32_t  alpha,
    uint32_t  hot_g,
    uint16_t* out_p2l) noexcept {
    const uint32_t msb_g = t - 1u;
    if (hot_g == msb_g) {
        std::memcpy(out_p2l, kStaticLayouts.linear, static_cast<std::size_t>(alpha) * sizeof(uint16_t));
        return;
    }
    uint32_t w_hot = 1u;
    for (uint32_t i = 0u; i < hot_g; ++i) {
        w_hot *= q;
    }
    const uint32_t w_msb = alpha / q;
    if (q == 4u) {
        const uint32_t sh_hot = 2u * hot_g;
        const uint32_t sh_msb = 2u * msb_g;
        const uint32_t keep_mask = ~((3u << sh_hot) | (3u << sh_msb));
        for (uint32_t p = 0u; p < alpha; ++p) {
            const uint32_t d_hot = (p >> sh_hot) & 3u;
            const uint32_t d_msb = (p >> sh_msb) & 3u;
            out_p2l[p] = static_cast<uint16_t>(
                (p & keep_mask) | (d_msb << sh_hot) | (d_hot << sh_msb));
        }
        return;
    }
    if (q == 2u) {
        const uint32_t sh_hot = hot_g;
        const uint32_t sh_msb = msb_g;
        const uint32_t keep_mask = ~((1u << sh_hot) | (1u << sh_msb));
        for (uint32_t p = 0u; p < alpha; ++p) {
            const uint32_t d_hot = (p >> sh_hot) & 1u;
            const uint32_t d_msb = (p >> sh_msb) & 1u;
            out_p2l[p] = static_cast<uint16_t>(
                (p & keep_mask) | (d_msb << sh_hot) | (d_hot << sh_msb));
        }
        return;
    }
    for (uint32_t p = 0u; p < alpha; ++p) {
        const uint32_t d_hot = (p / w_hot) % q;
        const uint32_t d_msb = p / w_msb;
        const uint32_t z = p - d_hot * w_hot - d_msb * w_msb +
                           d_msb * w_hot + d_hot * w_msb;
        out_p2l[p] = static_cast<uint16_t>(z);
    }
}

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
        if (prof == LYNX_PROFILE_CLAY_STANDARD || prof == LYNX_CLAY_SHARED16) {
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
        prof = LYNX_PROFILE_CLAY_STANDARD;
    }

    ClayGeometry g;
    std::memset(&g, 0, sizeof(g));
    g.profile          = prof;
    g.layout_parameter = cfg->layout_parameter;
    g.k                = cfg->k;
    g.r                = cfg->r;
    g.l                = cfg->l;

    if (prof == LYNX_PROFILE_CLAY_STANDARD) {
        if (cfg->l != 0u || cfg->k < 2u || cfg->k > kClayMaxMotherN ||
            cfg->r < 2u || cfg->r > 4u) {
            return LYNX_INVALID_GEOMETRY;
        }
        const uint32_t t = (cfg->k + cfg->r + cfg->r - 1u) / cfg->r;
        const uint32_t alpha = ipow_u32_checked(cfg->r, t, kClayMaxAlpha);
        if (alpha == 0u || t > kClayMaxT) {
            return LYNX_INVALID_GEOMETRY;
        }
        const uint32_t n_mother = cfg->r * t;
        if (n_mother > kClayMaxMotherN) {
            return LYNX_INVALID_GEOMETRY;
        }

        const bool supports_c4_c5  = (cfg->r == 4u && (t == 4u || t == 5u));
        const bool supports_sector = (cfg->r == 4u && t == 5u);

        if (lay == LYNX_LAYOUT_AUTO) {
            if (cfg->layout_parameter != 0u) {
                return LYNX_INVALID_ARGUMENT;
            }
            lay = supports_c4_c5 ? LYNX_LAYOUT_BALANCED : LYNX_LAYOUT_LINEAR;
        }
        if (lay == LYNX_LAYOUT_LINEAR) {
            if (cfg->layout_parameter != 0u) {
                return LYNX_INVALID_ARGUMENT;
            }
        } else if (lay == LYNX_LAYOUT_BALANCED || lay == LYNX_HELPER_MINIMAX) {
            if (!supports_c4_c5) {
                return LYNX_UNSUPPORTED;
            }
            if (cfg->layout_parameter != 0u) {
                return LYNX_INVALID_ARGUMENT;
            }
        } else if (lay == LYNX_LAYOUT_SECTOR_AWARE) {
            if (!supports_sector) {
                return LYNX_UNSUPPORTED;
            }
            if (cfg->layout_parameter != 0u) {
                return LYNX_INVALID_ARGUMENT;
            }
        } else if (lay == LYNX_LAYOUT_HOT_GROUP) {
            if (cfg->layout_parameter >= t) {
                return LYNX_INVALID_GEOMETRY;
            }
        } else {
            return LYNX_UNSUPPORTED;
        }

        g.layout     = lay;
        g.t          = t;
        g.n_real     = cfg->k + cfg->r;
        g.n_mother   = n_mother;
        g.k0         = cfg->r * (t - 1u);
        g.alpha      = alpha;
        g.coupling_c = kClayStandardC;
    } else if (prof == LYNX_CLAY_SHARED16) {
        if (cfg->l != 0u || cfg->r != 4u ||
            (cfg->k != 6u && cfg->k != 10u && cfg->k != 12u &&
             cfg->k != 16u && cfg->k != 20u)) {
            return LYNX_INVALID_GEOMETRY;
        }
        if (lay == LYNX_LAYOUT_AUTO) {
            lay = LYNX_SHARED_ROTATE;
        }
        if (lay != LYNX_LAYOUT_LINEAR && lay != LYNX_SHARED_ROTATE) {
            return LYNX_UNSUPPORTED;
        }
        if (cfg->layout_parameter != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
        const uint32_t t = (cfg->k + cfg->r + cfg->r - 1u) / cfg->r;
        g.layout     = lay;
        g.t          = t;
        g.n_real     = cfg->k + cfg->r;
        g.n_mother   = cfg->r * t;
        g.k0         = cfg->r * (t - 1u);
        g.alpha      = kShared16Alpha;
        g.coupling_c = kClayShared16C;
    } else {
        return LYNX_UNSUPPORTED;
    }

    const uint64_t shard_mult = 64u * static_cast<uint64_t>(g.alpha);
    if (cfg->shard_bytes != 0u) {
        if (cfg->shard_bytes < shard_mult || (cfg->shard_bytes % shard_mult) != 0u) {
            return LYNX_INVALID_SIZE;
        }
        g.shard_bytes     = cfg->shard_bytes;
        g.subpacket_bytes = cfg->shard_bytes / static_cast<uint64_t>(g.alpha);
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
    if (ext_node >= geom.n_real || geom.alpha == 0u || geom.alpha > kClayMaxAlpha) {
        return nullptr;
    }
    switch (geom.layout) {
        case LYNX_LAYOUT_LINEAR:
            return kStaticLayouts.linear;
        case LYNX_LAYOUT_BALANCED:
            if (geom.profile == LYNX_PROFILE_CLAY_STANDARD && geom.r == 4u) {
                if (geom.t == 4u && geom.alpha == 256u) {
                    return kStaticLayouts.balanced_c4_p2l;
                }
                if (geom.t == 5u && geom.alpha == 1024u) {
                    return kStaticLayouts.balanced_c5_p2l;
                }
            }
            return nullptr;
        case LYNX_LAYOUT_SECTOR_AWARE:
            if (geom.profile == LYNX_PROFILE_CLAY_STANDARD &&
                geom.r == 4u && geom.t == 5u && geom.alpha == 1024u) {
                return kStaticLayouts.sector_q4_t5_p2l;
            }
            return nullptr;
        case LYNX_HELPER_MINIMAX:
            if (geom.profile == LYNX_PROFILE_CLAY_STANDARD && geom.r == 4u) {
                if (geom.k == 10u && geom.t == 4u && geom.alpha == 256u && ext_node < 14u) {
                    return kStaticMinimax10_4.p2l[ext_node];
                }
                if (geom.k == 12u && geom.t == 4u && geom.alpha == 256u && ext_node < 16u) {
                    return kStaticMinimax12_4.p2l[ext_node];
                }
                if (geom.k == 16u && geom.t == 5u && geom.alpha == 1024u && ext_node < 20u) {
                    return kStaticMinimax16_4.p2l[ext_node];
                }
            }
            return nullptr;
        case LYNX_SHARED_ROTATE:
            if (geom.profile == LYNX_CLAY_SHARED16 && geom.alpha == 16u) {
                const uint32_t m   = clay_external_to_mother(geom, ext_node);
                const uint32_t tid = (((m >> 2u) & 1u) << 2u) | (m & 3u);
                return kStaticLayouts.shared_rotate_p2l[tid];
            }
            return nullptr;
        default:
            return nullptr;
    }
}

const uint16_t* clay_layout_static_l2p(
    const ClayGeometry& geom,
    uint32_t            ext_node) noexcept {
    if (ext_node >= geom.n_real || geom.alpha == 0u || geom.alpha > kClayMaxAlpha) {
        return nullptr;
    }
    switch (geom.layout) {
        case LYNX_LAYOUT_LINEAR:
            return kStaticLayouts.linear;
        case LYNX_LAYOUT_BALANCED:
            if (geom.profile == LYNX_PROFILE_CLAY_STANDARD && geom.r == 4u) {
                if (geom.t == 4u && geom.alpha == 256u) {
                    return kStaticLayouts.balanced_c4_l2p;
                }
                if (geom.t == 5u && geom.alpha == 1024u) {
                    return kStaticLayouts.balanced_c5_l2p;
                }
            }
            return nullptr;
        case LYNX_LAYOUT_SECTOR_AWARE:
            if (geom.profile == LYNX_PROFILE_CLAY_STANDARD &&
                geom.r == 4u && geom.t == 5u && geom.alpha == 1024u) {
                return kStaticLayouts.sector_q4_t5_l2p;
            }
            return nullptr;
        case LYNX_HELPER_MINIMAX:
            if (geom.profile == LYNX_PROFILE_CLAY_STANDARD && geom.r == 4u) {
                if (geom.k == 10u && geom.t == 4u && geom.alpha == 256u && ext_node < 14u) {
                    return kStaticMinimax10_4.l2p[ext_node];
                }
                if (geom.k == 12u && geom.t == 4u && geom.alpha == 256u && ext_node < 16u) {
                    return kStaticMinimax12_4.l2p[ext_node];
                }
                if (geom.k == 16u && geom.t == 5u && geom.alpha == 1024u && ext_node < 20u) {
                    return kStaticMinimax16_4.l2p[ext_node];
                }
            }
            return nullptr;
        case LYNX_SHARED_ROTATE:
            if (geom.profile == LYNX_CLAY_SHARED16 && geom.alpha == 16u) {
                const uint32_t m   = clay_external_to_mother(geom, ext_node);
                const uint32_t tid = (((m >> 2u) & 1u) << 2u) | (m & 3u);
                return kStaticLayouts.shared_rotate_l2p[tid];
            }
            return nullptr;
        default:
            return nullptr;
    }
}

LynxResult clay_layout_phys_to_logical(
    const ClayGeometry& geom,
    uint32_t            ext_node,
    uint16_t*           out_p2l,
    std::size_t         cap) noexcept {
    if (!out_p2l || ext_node >= geom.n_real || geom.alpha == 0u ||
        geom.alpha > kClayMaxAlpha) {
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

    switch (geom.layout) {
        case LYNX_LAYOUT_HOT_GROUP:
            if (geom.profile != LYNX_PROFILE_CLAY_STANDARD ||
                geom.layout_parameter >= geom.t) {
                return LYNX_INVALID_GEOMETRY;
            }
            build_hot_group(geom.r, geom.t, geom.alpha, geom.layout_parameter, out_p2l);
            return LYNX_SUCCESS;

        case LYNX_HELPER_MINIMAX:
            if (geom.profile != LYNX_PROFILE_CLAY_STANDARD ||
                geom.r != 4u || (geom.t != 4u && geom.t != 5u)) {
                return LYNX_UNSUPPORTED;
            }
            return build_helper_minimax_impl(
                geom, clay_external_to_mother(geom, ext_node), out_p2l, nullptr);

        default:
            return LYNX_UNSUPPORTED;
    }
}

LynxResult clay_layout_logical_to_phys(
    const ClayGeometry& geom,
    uint32_t            ext_node,
    uint16_t*           out_l2p,
    std::size_t         cap) noexcept {
    if (!out_l2p || ext_node >= geom.n_real || geom.alpha == 0u ||
        geom.alpha > kClayMaxAlpha) {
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

    if (geom.layout == LYNX_HELPER_MINIMAX) {
        if (geom.profile != LYNX_PROFILE_CLAY_STANDARD ||
            geom.r != 4u || (geom.t != 4u && geom.t != 5u)) {
            return LYNX_UNSUPPORTED;
        }
        return build_helper_minimax_impl(
            geom, clay_external_to_mother(geom, ext_node), nullptr, out_l2p);
    }

    /* HOT_GROUP is an involution (swapping two digits), so l2p == p2l! */
    if (geom.layout == LYNX_LAYOUT_HOT_GROUP) {
        if (geom.profile != LYNX_PROFILE_CLAY_STANDARD ||
            geom.layout_parameter >= geom.t) {
            return LYNX_INVALID_GEOMETRY;
        }
        build_hot_group(geom.r, geom.t, geom.alpha, geom.layout_parameter, out_l2p);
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
