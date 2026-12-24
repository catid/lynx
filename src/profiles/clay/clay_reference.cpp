/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_reference.cpp — Minimal portable C++20 scalar engine for Clay SHARED16
 * (Profile 101) plan geometry & bounded-distance silent-error locator/corrector.
 *
 * Strictly zero SIMD instructions, zero heap allocations (caller-owned workspace),
 * zero exceptions/RTTI, zero .init_array, zero COMDAT / WEAK FUNC symbols, and
 * strict zero-mutation-on-error transaction discipline.
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "core/lynx_internal.hpp"
#include "profiles/clay/clay_reference.hpp"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace lynx_clay {
namespace {

struct Gf256Tables {
    uint8_t exp[512];
    uint8_t log[256];
    uint8_t inv[256];
};

consteval uint8_t gf_mul_slow_ct(uint8_t a, uint8_t b) noexcept {
    uint8_t res = 0u;
    for (uint32_t bit = 0u; bit < 8u; ++bit) {
        if ((b & 1u) != 0u) {
            res = static_cast<uint8_t>(res ^ a);
        }
        const uint8_t hi = static_cast<uint8_t>(a & 0x80u);
        a = static_cast<uint8_t>(a << 1u);
        if (hi != 0u) {
            a = static_cast<uint8_t>(a ^ 0x1Du);
        }
        b = static_cast<uint8_t>(b >> 1u);
    }
    return res;
}

consteval Gf256Tables make_gf256_tables() noexcept {
    Gf256Tables t{};
    uint8_t cur = 1u;
    for (uint32_t i = 0u; i < 255u; ++i) {
        t.exp[i]        = cur;
        t.exp[i + 255u] = cur;
        t.log[cur]      = static_cast<uint8_t>(i);
        cur = gf_mul_slow_ct(cur, 0x02u);
    }
    t.exp[510] = t.exp[0];
    t.exp[511] = t.exp[1];
    t.log[0]   = 0u;
    t.inv[0]   = 0u;
    for (uint32_t a = 1u; a < 256u; ++a) {
        t.inv[a] = t.exp[255u - static_cast<uint32_t>(t.log[a])];
    }
    return t;
}

constexpr Gf256Tables kGf = make_gf256_tables();

uint8_t gf_xtime(uint8_t a) noexcept {
    const uint8_t hi = static_cast<uint8_t>((a & 0x80u) ? 0x1Du : 0x00u);
    return static_cast<uint8_t>((a << 1u) ^ hi);
}

uint8_t gf_mul(uint8_t a, uint8_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    return kGf.exp[static_cast<uint32_t>(kGf.log[a]) + static_cast<uint32_t>(kGf.log[b])];
}

uint8_t gf_inv(uint8_t a) noexcept {
    return kGf.inv[a];
}

uint8_t gf_pow(uint8_t base, uint32_t exp) noexcept {
    if (exp == 0u) {
        return 1u;
    }
    if (base == 0u) {
        return 0u;
    }
    uint8_t res = 1u;
    uint8_t cur = base;
    uint32_t e = exp;
    while (e > 0u) {
        if ((e & 1u) != 0u) {
            res = gf_mul(res, cur);
        }
        cur = gf_mul(cur, cur);
        e >>= 1u;
    }
    return res;
}

uint8_t gf_mul_c(uint8_t c, uint8_t x) noexcept {
    if (c == 0x02u) {
        return gf_xtime(x);
    }
    return gf_mul(c, x);
}

uint8_t clay_couple_one(uint8_t c, uint8_t a, uint8_t b) noexcept {
    const uint8_t u = gf_mul_c(c, static_cast<uint8_t>(a ^ b));
    return static_cast<uint8_t>(a ^ u);
}

bool gf_invert_small(uint32_t n, const uint8_t* mat_in, uint8_t* mat_inv) noexcept {
    if (n == 0u || n > kClayMaxR) {
        return false;
    }
    uint8_t aug[kClayMaxR][2u * kClayMaxR];
    for (uint32_t r = 0u; r < n; ++r) {
        for (uint32_t c = 0u; c < n; ++c) {
            aug[r][c]     = mat_in[r * n + c];
            aug[r][n + c] = (r == c) ? 1u : 0u;
        }
    }
    for (uint32_t col = 0u; col < n; ++col) {
        uint32_t piv = n;
        for (uint32_t r = col; r < n; ++r) {
            if (aug[r][col] != 0u) {
                piv = r;
                break;
            }
        }
        if (piv == n) {
            return false;
        }
        if (piv != col) {
            for (uint32_t j = col; j < 2u * n; ++j) {
                const uint8_t tmp = aug[col][j];
                aug[col][j] = aug[piv][j];
                aug[piv][j] = tmp;
            }
        }
        const uint8_t inv_p = gf_inv(aug[col][col]);
        for (uint32_t j = col; j < 2u * n; ++j) {
            aug[col][j] = gf_mul(aug[col][j], inv_p);
        }
        for (uint32_t r = 0u; r < n; ++r) {
            if (r != col && aug[r][col] != 0u) {
                const uint8_t f = aug[r][col];
                for (uint32_t j = col; j < 2u * n; ++j) {
                    aug[r][j] = static_cast<uint8_t>(aug[r][j] ^ gf_mul(f, aug[col][j]));
                }
            }
        }
    }
    for (uint32_t r = 0u; r < n; ++r) {
        for (uint32_t c = 0u; c < n; ++c) {
            mat_inv[r * n + c] = aug[r][n + c];
        }
    }
    return true;
}

std::size_t align64(std::size_t x) noexcept {
    return (x + 63u) & ~static_cast<std::size_t>(63u);
}

struct WorkspaceArena {
    uint8_t*    base;
    std::size_t cap;
    std::size_t off;
};

WorkspaceArena make_arena(void* ws, std::size_t ws_bytes) noexcept {
    if (!ws || ws_bytes == 0u) {
        return WorkspaceArena{nullptr, 0u, 0u};
    }
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ws);
    const std::size_t pad = (64u - static_cast<std::size_t>(addr & 63u)) & 63u;
    if (pad >= ws_bytes) {
        return WorkspaceArena{nullptr, 0u, 0u};
    }
    return WorkspaceArena{
        static_cast<uint8_t*>(ws) + pad,
        ws_bytes - pad,
        0u
    };
}

uint8_t* arena_alloc_bytes(WorkspaceArena& a, std::size_t bytes) noexcept {
    if (!a.base) {
        return nullptr;
    }
    const std::size_t aligned_off = align64(a.off);
    if (aligned_off > a.cap || bytes > a.cap - aligned_off) {
        return nullptr;
    }
    uint8_t* ptr = a.base + aligned_off;
    a.off = aligned_off + bytes;
    return ptr;
}

uint16_t* arena_alloc_u16(WorkspaceArena& a, std::size_t count) noexcept {
    const std::size_t bytes = count * sizeof(uint16_t);
    uint8_t* p = arena_alloc_bytes(a, bytes);
    return reinterpret_cast<uint16_t*>(p);
}

bool ranges_overlap(
    const void* p1,
    std::size_t len1,
    const void* p2,
    std::size_t len2) noexcept {
    if (!p1 || !p2 || len1 == 0u || len2 == 0u) {
        return false;
    }
    const std::uintptr_t a0 = reinterpret_cast<std::uintptr_t>(p1);
    const std::uintptr_t b0 = reinterpret_cast<std::uintptr_t>(p2);
    const std::uintptr_t a1 = (len1 > UINTPTR_MAX - a0) ? UINTPTR_MAX : (a0 + len1);
    const std::uintptr_t b1 = (len2 > UINTPTR_MAX - b0) ? UINTPTR_MAX : (b0 + len2);
    return (a0 < b1) && (b0 < a1);
}

bool layout_is_node_dependent(LynxLayout lay) noexcept {
    return (lay == LYNX_LAYOUT_SHARED_ROTATE);
}

bool plan_is_valid(const ClayPlan* plan) noexcept {
    if (!plan || plan->magic != kClayPlanMagic) {
        return false;
    }
    const ClayGeometry& g = plan->geom;
    if (g.profile != LYNX_PROFILE_CLAY_SHARED16 || g.alpha != kShared16Alpha ||
        g.r != 4u || g.coupling_c != kClayShared16C ||
        (g.layout != LYNX_LAYOUT_LINEAR && g.layout != LYNX_LAYOUT_SHARED_ROTATE) ||
        g.layout_parameter != 0u ||
        g.n_real == 0u || g.n_mother > kClayMaxMotherN ||
        g.t < 2u || g.t > kClayMaxT) {
        return false;
    }
    return true;
}

LynxResult validate_subpacket_bytes(
    const ClayPlan* plan,
    std::size_t     subpacket_bytes,
    std::size_t*    out_shard_bytes) noexcept {
    if (subpacket_bytes == 0u) {
        return LYNX_INVALID_SIZE;
    }
    const ClayGeometry& g = plan->geom;
    if (g.shard_bytes != 0u) {
        if (static_cast<uint64_t>(subpacket_bytes) != g.subpacket_bytes) {
            return LYNX_INVALID_SIZE;
        }
    }
    const std::size_t alpha_sz = static_cast<std::size_t>(g.alpha);
    if (subpacket_bytes > SIZE_MAX / alpha_sz) {
        return LYNX_OVERFLOW;
    }
    *out_shard_bytes = subpacket_bytes * alpha_sz;
    return LYNX_SUCCESS;
}

struct LayoutMaps {
    uint16_t* l2p_table;
    uint32_t  alpha;
    bool      per_node;
};

LynxResult build_layout_maps(
    const ClayPlan* plan,
    WorkspaceArena& arena,
    LayoutMaps*     out_maps) noexcept {
    const ClayGeometry& g = plan->geom;
    const bool per_node = layout_is_node_dependent(g.layout);
    const std::size_t num_maps = per_node ? static_cast<std::size_t>(g.n_real) : 1u;
    uint16_t* l2p = arena_alloc_u16(arena, num_maps * static_cast<std::size_t>(g.alpha));
    if (!l2p) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    for (std::size_t idx = 0u; idx < num_maps; ++idx) {
        const LynxResult rc = clay_layout_logical_to_phys(
            g, static_cast<uint32_t>(idx),
            l2p + idx * static_cast<std::size_t>(g.alpha),
            g.alpha);
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
    }
    out_maps->l2p_table = l2p;
    out_maps->alpha     = g.alpha;
    out_maps->per_node  = per_node;
    return LYNX_SUCCESS;
}

uint32_t map_l2p(const LayoutMaps& m, uint32_t ext_node, uint32_t z) noexcept {
    const std::size_t row = m.per_node ? static_cast<std::size_t>(ext_node) : 0u;
    return static_cast<uint32_t>(m.l2p_table[row * static_cast<std::size_t>(m.alpha) + z]);
}

uint32_t plane_digit(const ClayPlan* plan, uint32_t z, uint32_t g) noexcept {
    return (z / plan->dim_stride[g]) % plan->geom.r;
}

uint32_t plane_replace_digit(
    const ClayPlan* plan,
    uint32_t        z,
    uint32_t        g,
    uint32_t        old_d,
    uint32_t        new_d) noexcept {
    const uint32_t s = plan->dim_stride[g];
    return z - old_d * s + new_d * s;
}

void build_shared16_node_block_raw(
    uint32_t k,
    uint8_t  coupling_c,
    const uint8_t h_sc[4][kClayMaxMotherN],
    uint32_t ext_node,
    uint8_t  out_block[64][16]) noexcept {
    std::memset(out_block, 0, 64u * 16u);
    const uint32_t t = (k + 7u) / 4u;
    const uint32_t k0 = 4u * (t - 1u);
    const uint32_t m_idx = (ext_node < k) ? ext_node : (k0 + (ext_node - k));
    const uint32_t g = m_idx >> 2u;
    const uint32_t u = m_idx & 3u;
    const uint32_t d = g & 1u;
    const uint32_t sh = 2u * d;
    const uint8_t c1 = static_cast<uint8_t>(1u ^ coupling_c);

    for (uint32_t z = 0u; z < 16u; ++z) {
        const uint32_t zd = (z >> sh) & 3u;
        if (u == zd) {
            for (uint32_t r = 0u; r < 4u; ++r) {
                out_block[4u * z + r][z] = static_cast<uint8_t>(
                    out_block[4u * z + r][z] ^ h_sc[r][m_idx]);
            }
        } else {
            const uint32_t zc = (z & ~(3u << sh)) | (u << sh);
            const uint32_t m_comp = (g << 2u) | zd;
            for (uint32_t r = 0u; r < 4u; ++r) {
                out_block[4u * z + r][z] = static_cast<uint8_t>(
                    out_block[4u * z + r][z] ^ gf_mul(c1, h_sc[r][m_idx]));
                out_block[4u * zc + r][z] = static_cast<uint8_t>(
                    out_block[4u * zc + r][z] ^ gf_mul(coupling_c, h_sc[r][m_comp]));
            }
        }
    }
}

bool build_shared16_left_inverse(
    const ClayPlan* plan,
    const uint32_t* nodes,
    uint32_t        num_nodes,
    uint8_t*        aug_buf,
    uint8_t*        out_left_inv,
    uint8_t*        out_left_null) noexcept {
    if (num_nodes == 0u || num_nodes > 4u) {
        return false;
    }
    const uint32_t k_cols = 16u * num_nodes;
    const uint32_t stride = k_cols + 64u;
    std::memset(aug_buf, 0, 64u * static_cast<std::size_t>(stride));

    uint8_t blk[64][16];
    for (uint32_t ni = 0u; ni < num_nodes; ++ni) {
        build_shared16_node_block_raw(
            plan->geom.k, plan->geom.coupling_c, plan->v_raw, nodes[ni], blk);
        for (uint32_t r = 0u; r < 64u; ++r) {
            uint8_t* dst = aug_buf + r * stride + ni * 16u;
            std::memcpy(dst, blk[r], 16u);
        }
    }
    for (uint32_t r = 0u; r < 64u; ++r) {
        aug_buf[r * stride + k_cols + r] = 1u;
    }

    uint32_t r_piv = 0u;
    for (uint32_t c = 0u; c < k_cols; ++c) {
        uint32_t piv = 64u;
        for (uint32_t r = r_piv; r < 64u; ++r) {
            if (aug_buf[r * stride + c] != 0u) {
                piv = r;
                break;
            }
        }
        if (piv == 64u) {
            return false;
        }
        if (piv != r_piv) {
            uint8_t* row_a = aug_buf + r_piv * stride;
            uint8_t* row_b = aug_buf + piv * stride;
            for (uint32_t j = c; j < stride; ++j) {
                const uint8_t tmp = row_a[j];
                row_a[j] = row_b[j];
                row_b[j] = tmp;
            }
        }
        uint8_t* row_p = aug_buf + r_piv * stride;
        const uint8_t inv_p = gf_inv(row_p[c]);
        if (inv_p != 1u) {
            for (uint32_t j = c; j < stride; ++j) {
                row_p[j] = gf_mul(row_p[j], inv_p);
            }
        }
        for (uint32_t r = 0u; r < 64u; ++r) {
            if (r != r_piv) {
                uint8_t* row_r = aug_buf + r * stride;
                const uint8_t f = row_r[c];
                if (f != 0u) {
                    for (uint32_t j = c; j < stride; ++j) {
                        row_r[j] = static_cast<uint8_t>(row_r[j] ^ gf_mul(f, row_p[j]));
                    }
                }
            }
        }
        ++r_piv;
    }

    if (out_left_inv != nullptr) {
        for (uint32_t r = 0u; r < k_cols; ++r) {
            std::memcpy(out_left_inv + r * 64u, aug_buf + r * stride + k_cols, 64u);
        }
    }
    if (out_left_null != nullptr && k_cols < 64u) {
        for (uint32_t r = k_cols; r < 64u; ++r) {
            std::memcpy(out_left_null + (r - k_cols) * 64u, aug_buf + r * stride + k_cols, 64u);
        }
    }
    return true;
}

void compute_shared16_syndrome_lane(
    const ClayPlan* plan,
    const uint8_t*  a_lane,
    uint8_t         out_syn[64]) noexcept {
    const uint32_t t = plan->geom.t;
    const uint8_t  c = plan->geom.coupling_c;
    uint8_t b_z[kClayMaxMotherN];

    for (uint32_t z = 0u; z < 16u; ++z) {
        for (uint32_t g = 0u; g < t; ++g) {
            const uint32_t d = g & 1u;
            const uint32_t sh = 2u * d;
            const uint32_t zd = (z >> sh) & 3u;
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t m = (g << 2u) | u;
                if (u == zd) {
                    b_z[m] = a_lane[m * 16u + z];
                } else {
                    const uint32_t zc = (z & ~(3u << sh)) | (u << sh);
                    const uint32_t mc = (g << 2u) | zd;
                    b_z[m] = clay_couple_one(c, a_lane[m * 16u + z], a_lane[mc * 16u + zc]);
                }
            }
        }
        for (uint32_t r = 0u; r < 4u; ++r) {
            uint8_t acc = 0u;
            for (uint32_t m = 0u; m < plan->geom.n_mother; ++m) {
                if (b_z[m] != 0u && plan->v_raw[r][m] != 0u) {
                    acc = static_cast<uint8_t>(acc ^ gf_mul(plan->v_raw[r][m], b_z[m]));
                }
            }
            out_syn[4u * z + r] = acc;
        }
    }
}

bool verify_lane_all_planes(const ClayPlan* plan, const uint8_t* a_lane) noexcept {
    const ClayGeometry& g = plan->geom;
    const uint32_t q = g.r;
    const uint32_t t = g.t;
    const uint32_t alpha = g.alpha;
    const uint8_t  c = g.coupling_c;
    uint8_t b_z[kClayMaxMotherN];

    for (uint32_t z = 0u; z < alpha; ++z) {
        for (uint32_t grp = 0u; grp < t; ++grp) {
            const uint32_t zd = plane_digit(plan, z, grp);
            for (uint32_t j = 0u; j < q; ++j) {
                const uint32_t m = grp * q + j;
                if (j == zd) {
                    b_z[m] = a_lane[m * alpha + z];
                } else {
                    const uint32_t zc = plane_replace_digit(plan, z, grp, zd, j);
                    const uint32_t mc = grp * q + zd;
                    b_z[m] = clay_couple_one(c, a_lane[m * alpha + z], a_lane[mc * alpha + zc]);
                }
            }
        }
        for (uint32_t r = 0u; r < q; ++r) {
            uint8_t acc = 0u;
            for (uint32_t m = 0u; m < g.n_mother; ++m) {
                const uint8_t h = plan->v_raw[r][m];
                if (h != 0u && b_z[m] != 0u) {
                    acc = static_cast<uint8_t>(acc ^ gf_mul(h, b_z[m]));
                }
            }
            if (acc != 0u) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

LynxResult clay_plan_init(
    const lynx_config_t* cfg,
    ClayPlan*            out_plan) noexcept {
    if (!cfg || !out_plan) {
        return LYNX_INVALID_ARGUMENT;
    }
    ClayGeometry g;
    const LynxResult rc = clay_resolve_geometry(cfg, &g);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    if (g.profile != LYNX_PROFILE_CLAY_SHARED16) {
        return LYNX_UNSUPPORTED;
    }

    ClayPlan tmp;
    std::memset(&tmp, 0, sizeof(tmp));
    tmp.magic = kClayPlanMagic;
    tmp.geom  = g;

    for (uint32_t grp = 0u; grp < g.t; ++grp) {
        tmp.dim_stride[grp] = ((grp & 1u) == 0u) ? 1u : 4u;
    }
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t i = 0u; i < g.n_mother; ++i) {
            tmp.v_raw[r][i] = gf_pow(static_cast<uint8_t>(i), r);
        }
    }
    uint8_t vp[16];
    uint8_t vp_inv[16];
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t p = 0u; p < 4u; ++p) {
            vp[r * 4u + p] = tmp.v_raw[r][g.k0 + p];
        }
    }
    if (!gf_invert_small(4u, vp, vp_inv)) {
        return LYNX_INTERNAL_ERROR;
    }
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t i = 0u; i < g.n_mother; ++i) {
            uint8_t acc = 0u;
            for (uint32_t m = 0u; m < 4u; ++m) {
                acc = static_cast<uint8_t>(
                    acc ^ gf_mul(vp_inv[r * 4u + m], tmp.v_raw[m][i]));
            }
            tmp.h_sys[r][i] = acc;
        }
    }

    *out_plan = tmp;
    return LYNX_SUCCESS;
}

std::size_t clay_workspace_bytes(
    const ClayPlan* plan,
    ClayOp          op) noexcept {
    if (!plan_is_valid(plan)) {
        return 0u;
    }
    const ClayGeometry& g = plan->geom;
    const std::size_t alpha = static_cast<std::size_t>(g.alpha);
    const std::size_t n_m   = static_cast<std::size_t>(g.n_mother);
    const std::size_t r     = static_cast<std::size_t>(g.r);
    const std::size_t num_maps = layout_is_node_dependent(g.layout)
                                     ? static_cast<std::size_t>(g.n_real)
                                     : 1u;
    const std::size_t map_bytes = align64(num_maps * alpha * sizeof(uint16_t));
    const std::size_t align_slack = 64u;

    switch (op) {
        case CLAY_OP_ENCODE:
            return align_slack + map_bytes + align64(n_m * alpha) + align64(r * alpha) + 128u;
        case CLAY_OP_REPAIR_SINGLE:
            return align_slack + map_bytes + align64(alpha) + align64(n_m * (alpha / r)) + align64(alpha) + 128u;
        case CLAY_OP_DECODE_MULTI:
            return align_slack + map_bytes + align64(64u * 128u) + align64(64u * 64u) + align64(n_m * alpha) + 128u;
        case CLAY_OP_UPDATE:
            return align_slack + map_bytes + align64(alpha * sizeof(uint16_t)) +
                   3u * align64(r * alpha) + 2u * align64(alpha) + align64(n_m * alpha) + 128u;
        case CLAY_OP_VERIFY:
            return align_slack + map_bytes + align64(n_m * alpha) + 128u;
        case CLAY_OP_CORRECT:
            return align_slack + map_bytes + align64(64u * 128u) + 2u * align64(64u * 64u) +
                   2u * align64(n_m * alpha) + 256u;
        default:
            return 0u;
    }
}

LynxResult clay_locate_and_correct_bdd(
    const ClayPlan* plan,
    const uint32_t* erased_nodes,
    uint32_t        num_erased,
    uint8_t* const* shards,
    std::size_t     subpacket_bytes,
    uint32_t*       out_error_nodes,
    uint32_t*       out_num_errors,
    void*           workspace,
    std::size_t     workspace_bytes) noexcept {
    if (!plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (!shards || !out_num_errors || !workspace || (num_erased > 0u && !erased_nodes)) {
        return LYNX_INVALID_ARGUMENT;
    }
    const ClayGeometry& g = plan->geom;
    if (num_erased > g.r) {
        return LYNX_UNCORRECTABLE;
    }
    const uint32_t max_e = (g.r - num_erased) / 2u;
    if (max_e > 0u && !out_error_nodes) {
        return LYNX_INVALID_ARGUMENT;
    }

    std::size_t shard_bytes = 0u;
    LynxResult rc = validate_subpacket_bytes(plan, subpacket_bytes, &shard_bytes);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    if (workspace_bytes < clay_workspace_bytes(plan, CLAY_OP_CORRECT)) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    bool is_erased_ext[kClayMaxMotherN];
    std::memset(is_erased_ext, 0, sizeof(is_erased_ext));
    for (uint32_t i = 0u; i < num_erased; ++i) {
        if (erased_nodes[i] >= g.n_real) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (is_erased_ext[erased_nodes[i]]) {
            return LYNX_DUPLICATE;
        }
        is_erased_ext[erased_nodes[i]] = true;
    }

    const std::size_t err_nodes_bytes = static_cast<std::size_t>(max_e) * sizeof(uint32_t);
    if (ranges_overlap(out_num_errors, sizeof(uint32_t), workspace, workspace_bytes) ||
        (max_e > 0u &&
         (ranges_overlap(out_error_nodes, err_nodes_bytes, workspace, workspace_bytes) ||
          ranges_overlap(out_error_nodes, err_nodes_bytes, out_num_errors, sizeof(uint32_t))))) {
        return LYNX_OVERLAP;
    }

    for (uint32_t i = 0u; i < g.n_real; ++i) {
        if (!shards[i]) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (ranges_overlap(shards[i], shard_bytes, workspace, workspace_bytes) ||
            ranges_overlap(shards[i], shard_bytes, out_num_errors, sizeof(uint32_t)) ||
            (max_e > 0u && ranges_overlap(shards[i], shard_bytes, out_error_nodes, err_nodes_bytes))) {
            return LYNX_OVERLAP;
        }
        for (uint32_t j = 0u; j < i; ++j) {
            if (ranges_overlap(shards[i], shard_bytes, shards[j], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }

    WorkspaceArena arena = make_arena(workspace, workspace_bytes);
    LayoutMaps maps{};
    rc = build_layout_maps(plan, arena, &maps);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }

    const uint32_t alpha = g.alpha;
    const uint32_t n_m   = g.n_mother;
    const uint32_t n_r   = g.n_real;

    uint32_t surv[kClayMaxMotherN];
    uint32_t n_surv = 0u;
    for (uint32_t i = 0u; i < n_r; ++i) {
        if (!is_erased_ext[i]) {
            surv[n_surv++] = i;
        }
    }

    uint8_t* a_rx      = arena_alloc_bytes(arena, static_cast<std::size_t>(n_m) * alpha);
    uint8_t* a_rec     = arena_alloc_bytes(arena, static_cast<std::size_t>(n_m) * alpha);
    uint8_t* aug_buf   = arena_alloc_bytes(arena, 64u * 128u);
    uint8_t* left_inv  = arena_alloc_bytes(arena, 64u * 64u);
    uint8_t* left_null = arena_alloc_bytes(arena, 64u * 64u);
    if (!a_rx || !a_rec || !aug_buf || !left_inv || !left_null) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    std::size_t witness_lanes[4];
    uint32_t num_witnesses = 0u;

    if (num_erased == 0u) {
        bool any_bad = false;
        for (std::size_t lane = 0u; lane < subpacket_bytes; ++lane) {
            std::memset(a_rx, 0, static_cast<std::size_t>(n_m) * alpha);
            for (uint32_t ext = 0u; ext < n_r; ++ext) {
                const uint32_t m = clay_external_to_mother(g, ext);
                for (uint32_t z = 0u; z < alpha; ++z) {
                    a_rx[m * alpha + z] = shards[ext][map_l2p(maps, ext, z) * subpacket_bytes + lane];
                }
            }
            if (!verify_lane_all_planes(plan, a_rx)) {
                witness_lanes[num_witnesses++] = lane;
                any_bad = true;
                break;
            }
        }
        if (!any_bad) {
            *out_num_errors = 0u;
            return LYNX_SUCCESS;
        }
    } else {
        witness_lanes[num_witnesses++] = 0u;
    }

    uint32_t cand_u[kClayMaxR];
    bool     u_erased_ext[kClayMaxMotherN];

    for (uint32_t e_sz = (num_erased == 0u ? 1u : 0u); e_sz <= max_e; ++e_sz) {
        const uint32_t idx0_max = (e_sz >= 1u) ? n_surv : 1u;
        for (uint32_t i0 = 0u; i0 < idx0_max; ++i0) {
            const uint32_t idx1_start = (e_sz == 2u) ? (i0 + 1u) : 0u;
            const uint32_t idx1_end   = (e_sz == 2u) ? n_surv : 1u;
            for (uint32_t i1 = idx1_start; i1 < idx1_end; ++i1) {
                uint32_t u_cnt = 0u;
                std::memset(u_erased_ext, 0, sizeof(u_erased_ext));
                for (uint32_t ei = 0u; ei < num_erased; ++ei) {
                    const uint32_t node = erased_nodes[ei];
                    cand_u[u_cnt++] = node;
                    u_erased_ext[node] = true;
                }
                uint32_t err_cand[2] = {0u, 0u};
                if (e_sz >= 1u) {
                    const uint32_t node = surv[i0];
                    err_cand[0] = node;
                    cand_u[u_cnt++] = node;
                    u_erased_ext[node] = true;
                }
                if (e_sz == 2u) {
                    const uint32_t node = surv[i1];
                    err_cand[1] = node;
                    cand_u[u_cnt++] = node;
                    u_erased_ext[node] = true;
                }
                if (u_cnt == 0u || u_cnt > g.r) {
                    continue;
                }
                if (!build_shared16_left_inverse(plan, cand_u, u_cnt, aug_buf, left_inv, left_null)) {
                    continue;
                }

                bool witness_ok = true;
                for (uint32_t wi = 0u; wi < num_witnesses && witness_ok; ++wi) {
                    const std::size_t wlane = witness_lanes[wi];
                    std::memset(a_rx, 0, static_cast<std::size_t>(n_m) * alpha);
                    for (uint32_t ext = 0u; ext < n_r; ++ext) {
                        if (u_erased_ext[ext]) continue;
                        const uint32_t m = clay_external_to_mother(g, ext);
                        for (uint32_t z = 0u; z < alpha; ++z) {
                            a_rx[m * alpha + z] = shards[ext][map_l2p(maps, ext, z) * subpacket_bytes + wlane];
                        }
                    }
                    uint8_t syn[64];
                    compute_shared16_syndrome_lane(plan, a_rx, syn);
                    const uint32_t null_rows = 64u - 16u * u_cnt;
                    for (uint32_t nr = 0u; nr < null_rows; ++nr) {
                        uint8_t acc = 0u;
                        const uint8_t* nrow = left_null + nr * 64u;
                        for (uint32_t j = 0u; j < 64u; ++j) {
                            if (nrow[j] != 0u && syn[j] != 0u) {
                                acc = static_cast<uint8_t>(acc ^ gf_mul(nrow[j], syn[j]));
                            }
                        }
                        if (acc != 0u) {
                            witness_ok = false;
                            break;
                        }
                    }
                }
                if (!witness_ok) {
                    continue;
                }

                bool full_ok = true;
                bool err_changed[2] = {false, false};
                std::size_t fail_lane = 0u;

                for (std::size_t lane = 0u; lane < subpacket_bytes; ++lane) {
                    std::memset(a_rx, 0, static_cast<std::size_t>(n_m) * alpha);
                    for (uint32_t ext = 0u; ext < n_r; ++ext) {
                        if (u_erased_ext[ext]) continue;
                        const uint32_t m = clay_external_to_mother(g, ext);
                        for (uint32_t z = 0u; z < alpha; ++z) {
                            a_rx[m * alpha + z] = shards[ext][map_l2p(maps, ext, z) * subpacket_bytes + lane];
                        }
                    }
                    uint8_t syn[64];
                    compute_shared16_syndrome_lane(plan, a_rx, syn);
                    const uint32_t null_rows = 64u - 16u * u_cnt;
                    for (uint32_t nr = 0u; nr < null_rows; ++nr) {
                        uint8_t acc = 0u;
                        const uint8_t* nrow = left_null + nr * 64u;
                        for (uint32_t j = 0u; j < 64u; ++j) {
                            if (nrow[j] != 0u && syn[j] != 0u) {
                                acc = static_cast<uint8_t>(acc ^ gf_mul(nrow[j], syn[j]));
                            }
                        }
                        if (acc != 0u) {
                            full_ok = false;
                            fail_lane = lane;
                            break;
                        }
                    }
                    if (!full_ok) {
                        break;
                    }
                    std::memcpy(a_rec, a_rx, static_cast<std::size_t>(n_m) * 16u);
                    const uint32_t k_cols = 16u * u_cnt;
                    for (uint32_t row = 0u; row < k_cols; ++row) {
                        uint8_t acc = 0u;
                        const uint8_t* lrow = left_inv + row * 64u;
                        for (uint32_t j = 0u; j < 64u; ++j) {
                            if (lrow[j] != 0u && syn[j] != 0u) {
                                acc = static_cast<uint8_t>(acc ^ gf_mul(lrow[j], syn[j]));
                            }
                        }
                        const uint32_t m = clay_external_to_mother(g, cand_u[row >> 4u]);
                        a_rec[m * 16u + (row & 15u)] = acc;
                    }
                    if (!verify_lane_all_planes(plan, a_rec)) {
                        full_ok = false;
                        fail_lane = lane;
                        break;
                    }

                    for (uint32_t ei = 0u; ei < e_sz; ++ei) {
                        if (err_changed[ei]) continue;
                        const uint32_t en = err_cand[ei];
                        const uint32_t m = clay_external_to_mother(g, en);
                        for (uint32_t z = 0u; z < alpha; ++z) {
                            const uint8_t orig = shards[en][map_l2p(maps, en, z) * subpacket_bytes + lane];
                            if (a_rec[m * alpha + z] != orig) {
                                err_changed[ei] = true;
                                break;
                            }
                        }
                    }
                }

                if (!full_ok) {
                    if (num_witnesses < 4u) {
                        bool dup = false;
                        for (uint32_t wi = 0u; wi < num_witnesses; ++wi) {
                            if (witness_lanes[wi] == fail_lane) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) {
                            witness_lanes[num_witnesses++] = fail_lane;
                        }
                    }
                    continue;
                }

                for (std::size_t lane = 0u; lane < subpacket_bytes; ++lane) {
                    std::memset(a_rx, 0, static_cast<std::size_t>(n_m) * alpha);
                    for (uint32_t ext = 0u; ext < n_r; ++ext) {
                        if (u_erased_ext[ext]) continue;
                        const uint32_t m = clay_external_to_mother(g, ext);
                        for (uint32_t z = 0u; z < alpha; ++z) {
                            a_rx[m * alpha + z] = shards[ext][map_l2p(maps, ext, z) * subpacket_bytes + lane];
                        }
                    }
                    uint8_t syn[64];
                    compute_shared16_syndrome_lane(plan, a_rx, syn);
                    const uint32_t k_cols = 16u * u_cnt;
                    for (uint32_t row = 0u; row < k_cols; ++row) {
                        uint8_t acc = 0u;
                        const uint8_t* lrow = left_inv + row * 64u;
                        for (uint32_t j = 0u; j < 64u; ++j) {
                            if (lrow[j] != 0u && syn[j] != 0u) {
                                acc = static_cast<uint8_t>(acc ^ gf_mul(lrow[j], syn[j]));
                            }
                        }
                        const uint32_t ext = cand_u[row >> 4u];
                        const uint32_t z   = row & 15u;
                        const uint32_t pslot = map_l2p(maps, ext, z);
                        shards[ext][pslot * subpacket_bytes + lane] = acc;
                    }
                }

                uint32_t true_errs = 0u;
                for (uint32_t ei = 0u; ei < e_sz; ++ei) {
                    if (err_changed[ei]) {
                        out_error_nodes[true_errs++] = err_cand[ei];
                    }
                }
                *out_num_errors = true_errs;
                return LYNX_SUCCESS;
            }
        }
    }

    return LYNX_UNCORRECTABLE;
}

} // namespace lynx_clay
