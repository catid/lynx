/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_reference.cpp — Complete portable C++20 scalar reference engine for:
 *   - Profile 100 (LYNX_PROFILE_CLAY_STANDARD / LYNX_CLAY_MSR)
 *   - Profile 101 (LYNX_CLAY_SHARED16, Vandermonde H_{r,i} = i^r, c = 0x07, d(g) = g % 2)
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

/* ========================================================================== */
/* Compile-Time Exact RS GF(2^8) (0x11D, generator 0x02) Tables               */
/* ========================================================================== */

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

/* Involutory Clay pair transform T_c: u = c*(a ^ b), out_a = a ^ u, out_b = b ^ u. */
void clay_couple_pair(
    uint8_t  c,
    uint8_t  a,
    uint8_t  b,
    uint8_t& out_a,
    uint8_t& out_b) noexcept {
    const uint8_t u = gf_mul_c(c, static_cast<uint8_t>(a ^ b));
    out_a = static_cast<uint8_t>(a ^ u);
    out_b = static_cast<uint8_t>(b ^ u);
}

uint8_t clay_couple_one(uint8_t c, uint8_t a, uint8_t b) noexcept {
    const uint8_t u = gf_mul_c(c, static_cast<uint8_t>(a ^ b));
    return static_cast<uint8_t>(a ^ u);
}

/* ========================================================================== */
/* Linear Algebra Helpers over GF(2^8) (Small Stack-Bounded Matrices)         */
/* ========================================================================== */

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
            for (uint32_t j = 0u; j < 2u * n; ++j) {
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

bool gf_solve_small(
    uint32_t       n,
    const uint8_t* mat_in,
    const uint8_t* rhs_in,
    uint8_t*       x_out) noexcept {
    if (n == 0u || n > kClayMaxR) {
        return false;
    }
    uint8_t aug[kClayMaxR][kClayMaxR + 1u];
    for (uint32_t r = 0u; r < n; ++r) {
        for (uint32_t c = 0u; c < n; ++c) {
            aug[r][c] = mat_in[r * n + c];
        }
        aug[r][n] = rhs_in[r];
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
            for (uint32_t j = col; j <= n; ++j) {
                const uint8_t tmp = aug[col][j];
                aug[col][j] = aug[piv][j];
                aug[piv][j] = tmp;
            }
        }
        const uint8_t inv_p = gf_inv(aug[col][col]);
        for (uint32_t j = col; j <= n; ++j) {
            aug[col][j] = gf_mul(aug[col][j], inv_p);
        }
        for (uint32_t r = 0u; r < n; ++r) {
            if (r != col && aug[r][col] != 0u) {
                const uint8_t f = aug[r][col];
                for (uint32_t j = col; j <= n; ++j) {
                    aug[r][j] = static_cast<uint8_t>(aug[r][j] ^ gf_mul(f, aug[col][j]));
                }
            }
        }
    }
    for (uint32_t r = 0u; r < n; ++r) {
        x_out[r] = aug[r][n];
    }
    return true;
}

/* ========================================================================== */
/* Pointer, Size, Alignment & Workspace Bump Allocator Helpers                */
/* ========================================================================== */

std::size_t align64(std::size_t x) noexcept {
    return (x + 63u) & ~static_cast<std::size_t>(63u);
}

struct WorkspaceArena {
    uint8_t*    base;
    std::size_t cap;
    std::size_t off;
};

/*
 * Align caller workspace upward to 64 bytes so every arena_alloc_bytes /
 * arena_alloc_u16 pointer is provably 64-byte aligned even when the caller
 * supplies an arbitrarily (e.g. odd-) aligned buffer.
 */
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
    return (lay == LYNX_HELPER_MINIMAX) || (lay == LYNX_SHARED_ROTATE);
}

bool plan_is_valid(const ClayPlan* plan) noexcept {
    if (!plan || plan->magic != kClayPlanMagic) {
        return false;
    }
    const ClayGeometry& g = plan->geom;
    if (g.alpha == 0u || g.alpha > kClayMaxAlpha ||
        g.r < 2u || g.r > kClayMaxR ||
        g.n_real == 0u || g.n_mother > kClayMaxMotherN ||
        g.t == 0u || g.t > kClayMaxT) {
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

/* Populate l2p maps in workspace (1 shared map or n_real per-node maps). */
struct LayoutMaps {
    uint16_t* l2p_table; /* [num_maps * alpha] */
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

/* Base-q digit extraction & replacement along group g's coupled dimension. */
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

/* ========================================================================== */
/* SHARED16 (101) Global 64 x 16 Node-Block Matrix & Left-Inverse Solver      */
/* ========================================================================== */

void build_shared16_node_block_raw(
    uint32_t k,
    uint8_t  coupling_c,
    bool     data_only,
    const uint8_t h_sc[4][kClayMaxMotherN],
    uint32_t ext_node,
    uint8_t  out_block[64][16]) noexcept {
    std::memset(out_block, 0, 64u * 16u);
    const uint32_t t = (k + 7u) / 4u;
    const uint32_t k0 = 4u * (t - 1u);
    const uint32_t m_idx = (ext_node < k) ? ext_node : (k0 + (ext_node - k));
    const uint32_t g = m_idx >> 2u;
    const uint32_t u = m_idx & 3u;
    const bool is_par_group = (g == t - 1u);
    const uint32_t d = g & 1u;
    const uint32_t sh = 2u * d;
    const uint8_t c1 = static_cast<uint8_t>(1u ^ coupling_c);

    for (uint32_t z = 0u; z < 16u; ++z) {
        if (is_par_group && data_only) {
            for (uint32_t r = 0u; r < 4u; ++r) {
                out_block[4u * z + r][z] = static_cast<uint8_t>(
                    out_block[4u * z + r][z] ^ h_sc[r][m_idx]);
            }
            continue;
        }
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

/*
 * Build exact left-inverse L_E (k_cols x 64) and left-nullspace N_E
 * ((64 - k_cols) x 64) for `num_nodes` SHARED16 nodes (1 <= num_nodes <= 4),
 * using caller workspace `aug` of size `64 * 128` bytes.
 */
bool build_shared16_left_inverse(
    const ClayPlan* plan,
    const uint32_t* nodes,
    uint32_t        num_nodes,
    uint8_t*        aug_buf,       /* 64 * 128 bytes */
    uint8_t*        out_left_inv,  /* k_cols * 64 bytes */
    uint8_t*        out_left_null) /* (64 - k_cols) * 64 bytes (may be NULL) */ noexcept {
    if (num_nodes == 0u || num_nodes > 4u) {
        return false;
    }
    const uint32_t k_cols = 16u * num_nodes;
    const uint32_t stride = k_cols + 64u;
    std::memset(aug_buf, 0, 64u * static_cast<std::size_t>(stride));

    uint8_t blk[64][16];
    for (uint32_t ni = 0u; ni < num_nodes; ++ni) {
        build_shared16_node_block_raw(
            plan->geom.k, plan->geom.coupling_c, false, plan->v_raw, nodes[ni], blk);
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

/* Compute 64-byte SHARED16 syndrome H_full * A_lane for one byte lane (A_lane[n_mother][16]). */
void compute_shared16_syndrome_lane(
    const ClayPlan* plan,
    const uint8_t*  a_lane, /* [n_mother * 16] */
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

/* ========================================================================== */
/* Core Lane-Level Clay 100 & SHARED16 Check / MDS Decode Primitives          */
/* ========================================================================== */

/* Verify all alpha * R scalar equations H B_z == 0 for one byte lane A[n_mother][alpha]. */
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

/*
 * Score-ordered Clay 100 MDS decode on a single byte lane (incorporating P0-FIX-2).
 * `a_lane` enters with surviving real nodes populated and virtual [K, K0) = 0;
 * on return, `a_lane` has all erased nodes reconstructed.
 * If `check_unused_rows` is true, also verifies all unused parity equations vanish.
 */
bool clay100_mds_decode_lane(
    const ClayPlan* plan,
    const uint8_t   is_erased_mother[kClayMaxMotherN],
    const uint16_t* plane_order,
    uint8_t*        a_lane,  /* [n_mother * alpha] */
    uint8_t*        b_lane,  /* [n_mother * alpha] */
    uint8_t*        a_known, /* [n_mother * alpha] */
    uint8_t*        b_known, /* [n_mother * alpha] */
    bool            check_unused_rows) noexcept {
    const ClayGeometry& geom = plan->geom;
    const uint32_t q = geom.r;
    const uint32_t t = geom.t;
    const uint32_t alpha = geom.alpha;
    const uint32_t n_m = geom.n_mother;
    const uint32_t k0 = geom.k0;
    const uint8_t  c = geom.coupling_c;
    const uint8_t  inv_c1 = gf_inv(static_cast<uint8_t>(1u ^ c));

    for (uint32_t m = 0u; m < n_m; ++m) {
        const uint8_t kn = is_erased_mother[m] ? 0u : 1u;
        std::memset(a_known + m * alpha, kn, alpha);
    }
    std::memset(b_known, 0, static_cast<std::size_t>(n_m) * alpha);

    for (uint32_t pi = 0u; pi < alpha; ++pi) {
        const uint32_t z = static_cast<uint32_t>(plane_order[pi]);

        /* Step 1: Populate every B[m, z] whose two A companions are now known. */
        for (uint32_t grp = 0u; grp < t; ++grp) {
            const uint32_t zd = plane_digit(plan, z, grp);
            for (uint32_t j = 0u; j < q; ++j) {
                const uint32_t m = grp * q + j;
                if (b_known[m * alpha + z] != 0u) {
                    continue;
                }
                if (j == zd) {
                    if (a_known[m * alpha + z] != 0u) {
                        b_lane[m * alpha + z]  = a_lane[m * alpha + z];
                        b_known[m * alpha + z] = 1u;
                    }
                } else {
                    const uint32_t zc = plane_replace_digit(plan, z, grp, zd, j);
                    const uint32_t mc = grp * q + zd;
                    if (a_known[m * alpha + z] != 0u && a_known[mc * alpha + zc] != 0u) {
                        b_lane[m * alpha + z] = clay_couple_one(
                            c, a_lane[m * alpha + z], a_lane[mc * alpha + zc]);
                        b_known[m * alpha + z] = 1u;
                    }
                }
            }
        }

        /* Step 2: Partition unknowns into data U_D (< k0) and parity U_P (>= k0). */
        uint32_t u_data[kClayMaxR];
        uint32_t u_par[kClayMaxR];
        uint32_t n_ud = 0u;
        uint32_t n_up = 0u;
        bool par_erased[kClayMaxR] = {false, false, false, false};

        for (uint32_t m = 0u; m < n_m; ++m) {
            if (b_known[m * alpha + z] == 0u) {
                if (n_ud + n_up >= q) {
                    return false;
                }
                if (m < k0) {
                    u_data[n_ud++] = m;
                } else {
                    u_par[n_up++] = m;
                    par_erased[m - k0] = true;
                }
            }
        }

        /* Step 3 (P0-FIX-2): Solve a x a Cauchy data block using surviving parity rows. */
        if (n_ud > 0u) {
            uint32_t surv_rows[kClayMaxR];
            uint32_t n_sr = 0u;
            for (uint32_t r = 0u; r < q && n_sr < n_ud; ++r) {
                if (!par_erased[r]) {
                    surv_rows[n_sr++] = r;
                }
            }
            if (n_sr < n_ud) {
                return false;
            }
            uint8_t mat[kClayMaxR * kClayMaxR]{};
            uint8_t rhs[kClayMaxR]{};
            uint8_t sol[kClayMaxR]{};
            for (uint32_t ri = 0u; ri < n_ud; ++ri) {
                const uint32_t row = surv_rows[ri];
                uint8_t acc = 0u;
                for (uint32_t m = 0u; m < n_m; ++m) {
                    if (b_known[m * alpha + z] != 0u) {
                        const uint8_t h = plan->h_sys[row][m];
                        if (h != 0u && b_lane[m * alpha + z] != 0u) {
                            acc = static_cast<uint8_t>(acc ^ gf_mul(h, b_lane[m * alpha + z]));
                        }
                    }
                }
                rhs[ri] = acc;
                for (uint32_t ci = 0u; ci < n_ud; ++ci) {
                    mat[ri * n_ud + ci] = plan->h_sys[row][u_data[ci]];
                }
            }
            if (!gf_solve_small(n_ud, mat, rhs, sol)) {
                return false;
            }
            for (uint32_t ci = 0u; ci < n_ud; ++ci) {
                const uint32_t m = u_data[ci];
                b_lane[m * alpha + z]  = sol[ci];
                b_known[m * alpha + z] = 1u;
            }
        }

        /* Step 3b: Compute any erased parity unknowns directly from their row of H_sys. */
        for (uint32_t ui = 0u; ui < n_up; ++ui) {
            const uint32_t m = u_par[ui];
            const uint32_t row = m - k0;
            uint8_t acc = 0u;
            for (uint32_t j = 0u; j < k0; ++j) {
                const uint8_t h = plan->h_sys[row][j];
                if (h != 0u && b_lane[j * alpha + z] != 0u) {
                    acc = static_cast<uint8_t>(acc ^ gf_mul(h, b_lane[j * alpha + z]));
                }
            }
            b_lane[m * alpha + z]  = acc;
            b_known[m * alpha + z] = 1u;
        }

        /* Optional residual check across all q rows (used by silent-EC verification). */
        if (check_unused_rows) {
            for (uint32_t r = 0u; r < q; ++r) {
                uint8_t acc = 0u;
                for (uint32_t m = 0u; m < n_m; ++m) {
                    const uint8_t h = plan->h_sys[r][m];
                    if (h != 0u && b_lane[m * alpha + z] != 0u) {
                        acc = static_cast<uint8_t>(acc ^ gf_mul(h, b_lane[m * alpha + z]));
                    }
                }
                if (acc != 0u) {
                    return false;
                }
            }
        }

        /* Step 4: Uncouple all newly solved B[m, z] into A[m, z]. */
        const uint32_t total_u = n_ud + n_up;
        for (uint32_t ui = 0u; ui < total_u; ++ui) {
            const uint32_t m = (ui < n_ud) ? u_data[ui] : u_par[ui - n_ud];
            const uint32_t grp = m / q;
            const uint32_t j   = m % q;
            const uint32_t zd  = plane_digit(plan, z, grp);
            if (j == zd) {
                a_lane[m * alpha + z]  = b_lane[m * alpha + z];
                a_known[m * alpha + z] = 1u;
            } else {
                const uint32_t zc = plane_replace_digit(plan, z, grp, zd, j);
                const uint32_t mc = grp * q + zd;
                if (a_known[mc * alpha + zc] != 0u) {
                    const uint8_t num = static_cast<uint8_t>(
                        b_lane[m * alpha + z] ^ gf_mul_c(c, a_lane[mc * alpha + zc]));
                    a_lane[m * alpha + z]  = gf_mul(num, inv_c1);
                    a_known[m * alpha + z] = 1u;
                } else if (b_known[mc * alpha + zc] != 0u) {
                    uint8_t a1 = 0u;
                    uint8_t a2 = 0u;
                    clay_couple_pair(c, b_lane[m * alpha + z], b_lane[mc * alpha + zc], a1, a2);
                    a_lane[m * alpha + z]    = a1;
                    a_lane[mc * alpha + zc]  = a2;
                    a_known[m * alpha + z]   = 1u;
                    a_known[mc * alpha + zc] = 1u;
                }
            }
        }
    }

    for (uint32_t m = 0u; m < n_m; ++m) {
        if (is_erased_mother[m]) {
            for (uint32_t z = 0u; z < alpha; ++z) {
                if (a_known[m * alpha + z] == 0u) {
                    return false;
                }
            }
        }
    }
    return true;
}

void build_clay100_score_order(
    const ClayPlan* plan,
    const uint8_t   is_erased_mother[kClayMaxMotherN],
    uint16_t*       out_order) noexcept {
    const ClayGeometry& geom = plan->geom;
    const uint32_t q = geom.r;
    const uint32_t alpha = geom.alpha;
    const uint32_t n_m = geom.n_mother;

    uint32_t buckets[kClayMaxR + 1u] = {0u, 0u, 0u, 0u, 0u};
    for (uint32_t z = 0u; z < alpha; ++z) {
        uint32_t sc = 0u;
        for (uint32_t m = 0u; m < n_m; ++m) {
            if (is_erased_mother[m] && plane_digit(plan, z, m / q) == (m % q)) {
                ++sc;
            }
        }
        ++buckets[sc];
    }
    uint32_t offsets[kClayMaxR + 1u];
    uint32_t sum = 0u;
    for (uint32_t s = 0u; s <= q; ++s) {
        offsets[s] = sum;
        sum += buckets[s];
    }
    for (uint32_t z = 0u; z < alpha; ++z) {
        uint32_t sc = 0u;
        for (uint32_t m = 0u; m < n_m; ++m) {
            if (is_erased_mother[m] && plane_digit(plan, z, m / q) == (m % q)) {
                ++sc;
            }
        }
        out_order[offsets[sc]++] = static_cast<uint16_t>(z);
    }
}

/* ========================================================================== */
/* Single-Node Repair Logical Mask Helper                                     */
/* ========================================================================== */

void build_single_repair_logical_mask(
    const ClayPlan* plan,
    uint32_t        failed_node,
    uint32_t        helper_node,
    uint8_t*        out_logical_mask) noexcept {
    const ClayGeometry& g = plan->geom;
    std::memset(out_logical_mask, 0, g.alpha);
    if (helper_node == failed_node) {
        return;
    }
    const uint32_t q = g.r;
    const uint32_t mf = clay_external_to_mother(g, failed_node);
    const uint32_t gf = mf / q;
    const uint32_t uf = mf % q;

    if (g.profile == LYNX_CLAY_SHARED16) {
        const uint32_t mh = clay_external_to_mother(g, helper_node);
        const uint32_t gh = mh / q;
        const uint32_t uh = mh % q;
        const uint32_t df = gf & 1u;
        const uint32_t dh = gh & 1u;
        if (dh == df && uh == uf) {
            std::memset(out_logical_mask, 1u, g.alpha);
            return;
        }
        for (uint32_t z = 0u; z < g.alpha; ++z) {
            if (((z >> (2u * df)) & 3u) == uf) {
                out_logical_mask[z] = 1u;
            }
        }
        return;
    }

    /* Profile 100: every helper supplies exact slice z_{gf} == uf. */
    for (uint32_t z = 0u; z < g.alpha; ++z) {
        if (plane_digit(plan, z, gf) == uf) {
            out_logical_mask[z] = 1u;
        }
    }
}

/* ========================================================================== */
/* Update Dependency & Affected Parity Logical Plane Computation              */
/* ========================================================================== */

void mark_update_affected_logical(
    const ClayPlan* plan,
    uint32_t        data_node,
    uint32_t        logical_z,
    uint8_t*        bp_dirty_planes,  /* [alpha] */
    uint8_t*        par_dirty_logical /* [R * alpha] */) noexcept {
    const ClayGeometry& geom = plan->geom;
    const uint32_t q = geom.r;
    const uint32_t alpha = geom.alpha;
    const uint32_t g_d = data_node / q;
    const uint32_t j_d = data_node % q;
    const uint32_t zd_d = plane_digit(plan, logical_z, g_d);
    const uint32_t g_par = geom.t - 1u;

    if (geom.profile == LYNX_CLAY_SHARED16) {
        /*
         * Exact unit-impulse (delta = 0x01) parity transfer on SHARED16 (alpha = 16):
         * when d(g_d) == d(g_par), two coupled contributions to a parity slot can
         * cancel identically in GF(2^8) for all 256 deltas. Marking only slots with
         * nonzero unit-impulse coefficient avoids spurious parity writes.
         */
        const uint8_t c  = geom.coupling_c;
        const uint8_t c1 = static_cast<uint8_t>(1u ^ c);
        uint8_t imp_bp[4][16]{};
        uint8_t imp_ap[4][16]{};

        if (j_d == zd_d) {
            if (bp_dirty_planes != nullptr) {
                bp_dirty_planes[logical_z] = 1u;
            }
            for (uint32_t r = 0u; r < 4u; ++r) {
                imp_bp[r][logical_z] = plan->h_sys[r][data_node];
            }
        } else {
            const uint32_t zc = plane_replace_digit(plan, logical_z, g_d, zd_d, j_d);
            const uint32_t m_comp = g_d * 4u + zd_d;
            if (bp_dirty_planes != nullptr) {
                bp_dirty_planes[logical_z] = 1u;
                bp_dirty_planes[zc] = 1u;
            }
            for (uint32_t r = 0u; r < 4u; ++r) {
                imp_bp[r][logical_z] = static_cast<uint8_t>(
                    imp_bp[r][logical_z] ^ gf_mul(plan->h_sys[r][data_node], c1));
                imp_bp[r][zc] = static_cast<uint8_t>(
                    imp_bp[r][zc] ^ gf_mul_c(c, plan->h_sys[r][m_comp]));
            }
        }

        for (uint32_t w = 0u; w < 16u; ++w) {
            bool any_nz = false;
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (imp_bp[r][w] != 0u) {
                    any_nz = true;
                    break;
                }
            }
            if (!any_nz) {
                continue;
            }
            const uint32_t rp = plane_digit(plan, w, g_par);
            imp_ap[rp][w] = static_cast<uint8_t>(imp_ap[rp][w] ^ imp_bp[rp][w]);
            for (uint32_t a = 0u; a < 4u; ++a) {
                if (a == rp) {
                    continue;
                }
                const uint8_t ba = imp_bp[a][w];
                if (ba != 0u) {
                    const uint32_t wc = plane_replace_digit(plan, w, g_par, rp, a);
                    imp_ap[a][w] = static_cast<uint8_t>(imp_ap[a][w] ^ gf_mul(c1, ba));
                    imp_ap[rp][wc] = static_cast<uint8_t>(imp_ap[rp][wc] ^ gf_mul_c(c, ba));
                }
            }
        }

        for (uint32_t p = 0u; p < 4u; ++p) {
            for (uint32_t z = 0u; z < 16u; ++z) {
                if (imp_ap[p][z] != 0u) {
                    par_dirty_logical[p * 16u + z] = 1u;
                }
            }
        }
        return;
    }

    /* Profile 100: g_d < t - 1 == g_par are distinct digits, so fibers are disjoint and all Cauchy entries != 0. */
    uint32_t planes[2];
    uint32_t n_planes = 1u;
    planes[0] = logical_z;
    if (j_d != zd_d) {
        planes[1] = plane_replace_digit(plan, logical_z, g_d, zd_d, j_d);
        n_planes = 2u;
    }

    for (uint32_t pi = 0u; pi < n_planes; ++pi) {
        const uint32_t w = planes[pi];
        if (bp_dirty_planes != nullptr) {
            bp_dirty_planes[w] = 1u;
        }
        const uint32_t rp = plane_digit(plan, w, g_par);
        par_dirty_logical[rp * alpha + w] = 1u;
        for (uint32_t a = 0u; a < q; ++a) {
            if (a != rp) {
                par_dirty_logical[a * alpha + w] = 1u;
                const uint32_t wc = plane_replace_digit(plan, w, g_par, rp, a);
                par_dirty_logical[rp * alpha + wc] = 1u;
            }
        }
    }
}

} // namespace

/* ========================================================================== */
/* Public Clay Reference Engine Functions                                     */
/* ========================================================================== */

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

    ClayPlan tmp;
    std::memset(&tmp, 0, sizeof(tmp));
    tmp.magic = kClayPlanMagic;
    tmp.geom  = g;

    if (g.profile == LYNX_PROFILE_CLAY_STANDARD) {
        uint32_t stride = 1u;
        for (uint32_t grp = 0u; grp < g.t; ++grp) {
            tmp.dim_stride[grp] = stride;
            stride *= g.r;
        }
        /* Normalized mother Cauchy C_{r,j} = (x_r * (K0 ^ y_j)) / (K0 * (x_r ^ y_j)). */
        for (uint32_t r = 0u; r < g.r; ++r) {
            const uint8_t xr = static_cast<uint8_t>(g.k0 + r);
            for (uint32_t j = 0u; j < g.k0; ++j) {
                const uint8_t yj  = static_cast<uint8_t>(j);
                const uint8_t num = gf_mul(xr, static_cast<uint8_t>(g.k0 ^ yj));
                const uint8_t den = gf_mul(static_cast<uint8_t>(g.k0),
                                           static_cast<uint8_t>(xr ^ yj));
                const uint8_t val = gf_mul(num, gf_inv(den));
                tmp.h_sys[r][j] = val;
                tmp.v_raw[r][j] = val;
            }
            for (uint32_t p = 0u; p < g.r; ++p) {
                const uint8_t id = (r == p) ? 1u : 0u;
                tmp.h_sys[r][g.k0 + p] = id;
                tmp.v_raw[r][g.k0 + p] = id;
            }
        }
    } else if (g.profile == LYNX_CLAY_SHARED16) {
        for (uint32_t grp = 0u; grp < g.t; ++grp) {
            tmp.dim_stride[grp] = ((grp & 1u) == 0u) ? 1u : 4u;
        }
        /* GF(2^8) (0x11D) Vandermonde V_{r, i} = i^r (0^0 = 1), systematic H_sys = V_P^{-1} V. */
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
    } else {
        return LYNX_UNSUPPORTED;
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

    /* +64 B alignment slack guarantees make_arena() fits even odd-aligned caller pointers. */
    const std::size_t align_slack = 64u;

    switch (op) {
        case CLAY_OP_ENCODE:
            /* l2p maps + B_D[K0][alpha] + B_P[R][alpha] (3-stage) or B_P[R][alpha] (fused). */
            return align_slack + map_bytes + align64(n_m * alpha) + align64(r * alpha) + 128u;

        case CLAY_OP_REPAIR_SINGLE:
            /* l2p maps + logical_mask[alpha] + helper_b[N][alpha/R] + out_lane[alpha]. */
            return align_slack + map_bytes + align64(alpha) + align64(n_m * (alpha / r)) + align64(alpha) + 128u;

        case CLAY_OP_DECODE_MULTI:
            if (g.profile == LYNX_CLAY_SHARED16) {
                return align_slack + map_bytes + align64(64u * 128u) + align64(64u * 64u) +
                       align64(n_m * alpha) + 128u;
            }
            return align_slack + map_bytes + align64(alpha * sizeof(uint16_t)) +
                   4u * align64(n_m * alpha) + 128u;

        case CLAY_OP_UPDATE:
            /* l2p + p2l + delta_bp + delta_ap + bp_dirty + par_dirty + need_bp + b_d_plane. */
            return align_slack + map_bytes + align64(alpha * sizeof(uint16_t)) +
                   3u * align64(r * alpha) + 2u * align64(alpha) +
                   align64(n_m * alpha) + 128u;

        case CLAY_OP_VERIFY:
            return align_slack + map_bytes + align64(n_m * alpha) + 128u;

        case CLAY_OP_CORRECT:
            if (g.profile == LYNX_CLAY_SHARED16) {
                return align_slack + map_bytes + align64(64u * 128u) + 2u * align64(64u * 64u) +
                       2u * align64(n_m * alpha) + 256u;
            }
            return align_slack + map_bytes + align64(alpha * sizeof(uint16_t)) +
                   6u * align64(n_m * alpha) + 256u;

        default:
            return 0u;
    }
}

/* ========================================================================== */
/* 1. Systematic Full-Stripe Encode & Zero-B_D Fused Encode                   */
/* ========================================================================== */

LynxResult clay_encode(
    const ClayPlan*       plan,
    const uint8_t* const* data_shards,
    uint8_t* const*       parity_shards,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    if (!plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (!data_shards || !parity_shards || !workspace) {
        return LYNX_INVALID_ARGUMENT;
    }
    std::size_t shard_bytes = 0u;
    LynxResult rc = validate_subpacket_bytes(plan, subpacket_bytes, &shard_bytes);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    if (workspace_bytes < clay_workspace_bytes(plan, CLAY_OP_ENCODE)) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const ClayGeometry& g = plan->geom;
    for (uint32_t i = 0u; i < g.k; ++i) {
        if (!data_shards[i]) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (ranges_overlap(data_shards[i], shard_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
    }
    for (uint32_t p = 0u; p < g.r; ++p) {
        if (!parity_shards[p]) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (ranges_overlap(parity_shards[p], shard_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t i = 0u; i < g.k; ++i) {
            if (ranges_overlap(parity_shards[p], shard_bytes, data_shards[i], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
        for (uint32_t q = 0u; q < p; ++q) {
            if (ranges_overlap(parity_shards[p], shard_bytes, parity_shards[q], shard_bytes)) {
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

    const uint32_t q = g.r;
    const uint32_t t = g.t;
    const uint32_t k = g.k;
    const uint32_t k0 = g.k0;
    const uint32_t alpha = g.alpha;
    const uint8_t  c = g.coupling_c;

    uint8_t* b_data = arena_alloc_bytes(arena, static_cast<std::size_t>(k0) * alpha);
    uint8_t* b_par  = arena_alloc_bytes(arena, static_cast<std::size_t>(q) * alpha);
    if (!b_data || !b_par) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    for (std::size_t lane = 0u; lane < subpacket_bytes; ++lane) {
        /* Stage 1: Couple data groups 0 .. t - 2 (virtual [K, K0) are 0). */
        for (uint32_t grp = 0u; grp < t - 1u; ++grp) {
            for (uint32_t z = 0u; z < alpha; ++z) {
                const uint32_t zd = plane_digit(plan, z, grp);
                for (uint32_t j = 0u; j < q; ++j) {
                    const uint32_t m1 = grp * q + j;
                    const uint8_t a1 = (m1 < k)
                        ? data_shards[m1][map_l2p(maps, m1, z) * subpacket_bytes + lane]
                        : 0u;
                    if (j == zd) {
                        b_data[m1 * alpha + z] = a1;
                    } else {
                        const uint32_t m2 = grp * q + zd;
                        const uint32_t zc = plane_replace_digit(plan, z, grp, zd, j);
                        const uint8_t a2 = (m2 < k)
                            ? data_shards[m2][map_l2p(maps, m2, zc) * subpacket_bytes + lane]
                            : 0u;
                        b_data[m1 * alpha + z] = clay_couple_one(c, a1, a2);
                    }
                }
            }
        }

        /* Stage 2: Scalar MDS parity projection B_P[r, z] = sum_{j=0}^{K0-1} H_sys[r][j] * B_D[j, z]. */
        for (uint32_t z = 0u; z < alpha; ++z) {
            for (uint32_t r = 0u; r < q; ++r) {
                uint8_t acc = 0u;
                for (uint32_t j = 0u; j < k0; ++j) {
                    const uint8_t v = b_data[j * alpha + z];
                    const uint8_t h = plan->h_sys[r][j];
                    if (v != 0u && h != 0u) {
                        acc = static_cast<uint8_t>(acc ^ gf_mul(h, v));
                    }
                }
                b_par[r * alpha + z] = acc;
            }
        }

        /* Stage 3: Uncouple parity group t - 1 via T_c (involution) into stored physical slots. */
        const uint32_t g_par = t - 1u;
        for (uint32_t z = 0u; z < alpha; ++z) {
            const uint32_t zd = plane_digit(plan, z, g_par);
            for (uint32_t j = 0u; j < q; ++j) {
                uint8_t out_val = 0u;
                if (j == zd) {
                    out_val = b_par[j * alpha + z];
                } else {
                    const uint32_t zc = plane_replace_digit(plan, z, g_par, zd, j);
                    out_val = clay_couple_one(c, b_par[j * alpha + z], b_par[zd * alpha + zc]);
                }
                const uint32_t pslot = map_l2p(maps, k + j, z);
                parity_shards[j][pslot * subpacket_bytes + lane] = out_val;
            }
        }
    }

    return LYNX_SUCCESS;
}

LynxResult clay_encode_fused_zero_bd(
    const ClayPlan*       plan,
    const uint8_t* const* data_shards,
    uint8_t* const*       parity_shards,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    if (!plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (!data_shards || !parity_shards || !workspace) {
        return LYNX_INVALID_ARGUMENT;
    }
    std::size_t shard_bytes = 0u;
    LynxResult rc = validate_subpacket_bytes(plan, subpacket_bytes, &shard_bytes);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    if (workspace_bytes < clay_workspace_bytes(plan, CLAY_OP_ENCODE)) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const ClayGeometry& g = plan->geom;
    for (uint32_t i = 0u; i < g.k; ++i) {
        if (!data_shards[i]) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (ranges_overlap(data_shards[i], shard_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
    }
    for (uint32_t p = 0u; p < g.r; ++p) {
        if (!parity_shards[p]) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (ranges_overlap(parity_shards[p], shard_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t i = 0u; i < g.k; ++i) {
            if (ranges_overlap(parity_shards[p], shard_bytes, data_shards[i], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
        for (uint32_t q = 0u; q < p; ++q) {
            if (ranges_overlap(parity_shards[p], shard_bytes, parity_shards[q], shard_bytes)) {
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

    const uint32_t q = g.r;
    const uint32_t t = g.t;
    const uint32_t k = g.k;
    const uint32_t alpha = g.alpha;
    const uint8_t  c = g.coupling_c;
    const uint8_t  c1 = static_cast<uint8_t>(1u ^ c);

    /* Zero B_D buffer allocated! Only B_P[R][alpha] <= 16 KiB. */
    uint8_t* b_par = arena_alloc_bytes(arena, static_cast<std::size_t>(q) * alpha);
    if (!b_par) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    for (std::size_t lane = 0u; lane < subpacket_bytes; ++lane) {
        std::memset(b_par, 0, static_cast<std::size_t>(q) * alpha);

        /* Fused couple + accumulate directly into B_P with pre-folded virtual columns. */
        for (uint32_t grp = 0u; grp < t - 1u; ++grp) {
            for (uint32_t z = 0u; z < alpha; ++z) {
                const uint32_t zd = plane_digit(plan, z, grp);
                const uint32_t idx_fix = grp * q + zd;
                if (idx_fix < k) {
                    const uint8_t x = data_shards[idx_fix][
                        map_l2p(maps, idx_fix, z) * subpacket_bytes + lane];
                    if (x != 0u) {
                        for (uint32_t r = 0u; r < q; ++r) {
                            b_par[r * alpha + z] = static_cast<uint8_t>(
                                b_par[r * alpha + z] ^ gf_mul(plan->h_sys[r][idx_fix], x));
                        }
                    }
                }
                for (uint32_t j = 0u; j < zd; ++j) {
                    const uint32_t idx1 = grp * q + j;
                    const uint32_t idx2 = grp * q + zd;
                    if (idx1 >= k) {
                        continue;
                    }
                    const uint32_t zc = plane_replace_digit(plan, z, grp, zd, j);
                    const uint8_t x = data_shards[idx1][
                        map_l2p(maps, idx1, z) * subpacket_bytes + lane];
                    if (idx2 < k) {
                        const uint8_t y = data_shards[idx2][
                            map_l2p(maps, idx2, zc) * subpacket_bytes + lane];
                        uint8_t b1 = 0u;
                        uint8_t b2 = 0u;
                        clay_couple_pair(c, x, y, b1, b2);
                        for (uint32_t r = 0u; r < q; ++r) {
                            b_par[r * alpha + z] = static_cast<uint8_t>(
                                b_par[r * alpha + z] ^ gf_mul(plan->h_sys[r][idx1], b1));
                            b_par[r * alpha + zc] = static_cast<uint8_t>(
                                b_par[r * alpha + zc] ^ gf_mul(plan->h_sys[r][idx2], b2));
                        }
                    } else if (x != 0u) {
                        /* Pre-folded virtual partner idx2 in [K, K0): b1 = (1^c)*x, b2 = c*x. */
                        const uint8_t b1 = gf_mul(c1, x);
                        const uint8_t b2 = gf_mul_c(c, x);
                        for (uint32_t r = 0u; r < q; ++r) {
                            b_par[r * alpha + z] = static_cast<uint8_t>(
                                b_par[r * alpha + z] ^ gf_mul(plan->h_sys[r][idx1], b1));
                            b_par[r * alpha + zc] = static_cast<uint8_t>(
                                b_par[r * alpha + zc] ^ gf_mul(plan->h_sys[r][idx2], b2));
                        }
                    }
                }
            }
        }

        /* Uncouple parity group t - 1 into stored physical slots. */
        const uint32_t g_par = t - 1u;
        for (uint32_t z = 0u; z < alpha; ++z) {
            const uint32_t zd = plane_digit(plan, z, g_par);
            const uint32_t pslot_fix = map_l2p(maps, k + zd, z);
            parity_shards[zd][pslot_fix * subpacket_bytes + lane] = b_par[zd * alpha + z];
            for (uint32_t j = 0u; j < zd; ++j) {
                const uint32_t zc = plane_replace_digit(plan, z, g_par, zd, j);
                uint8_t a1 = 0u;
                uint8_t a2 = 0u;
                clay_couple_pair(c, b_par[j * alpha + z], b_par[zd * alpha + zc], a1, a2);
                parity_shards[j][map_l2p(maps, k + j, z) * subpacket_bytes + lane] = a1;
                parity_shards[zd][map_l2p(maps, k + zd, zc) * subpacket_bytes + lane] = a2;
            }
        }
    }

    return LYNX_SUCCESS;
}

/* ========================================================================== */
/* 2. Single-Node Minimum-Bandwidth Repair Planner & Executor                 */
/* ========================================================================== */

LynxResult clay_plan_single_repair(
    const ClayPlan*       plan,
    uint32_t              failed_node,
    std::size_t           subpacket_bytes,
    std::size_t           sector_bytes,
    ClaySingleRepairPlan* out_repair_plan,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    if (!plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (!out_repair_plan || !workspace || failed_node >= plan->geom.n_real) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (workspace_bytes < clay_workspace_bytes(plan, CLAY_OP_REPAIR_SINGLE)) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (ranges_overlap(out_repair_plan, sizeof(ClaySingleRepairPlan), workspace, workspace_bytes)) {
        return LYNX_OVERLAP;
    }
    if (subpacket_bytes > 0u) {
        std::size_t sb = 0u;
        const LynxResult rc = validate_subpacket_bytes(plan, subpacket_bytes, &sb);
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
    }

    WorkspaceArena arena = make_arena(workspace, workspace_bytes);
    uint8_t* lmask = arena_alloc_bytes(arena, plan->geom.alpha);
    if (!lmask) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    ClaySingleRepairPlan rp;
    std::memset(&rp, 0, sizeof(rp));
    rp.failed_node = failed_node;

    for (uint32_t h = 0u; h < plan->geom.n_real; ++h) {
        rp.helpers[h].node = h;
        if (h == failed_node) {
            continue;
        }
        build_single_repair_logical_mask(plan, failed_node, h, lmask);
        ClayHelperExtents stats{};
        const LynxResult rc = clay_layout_enumerate_runs(
            plan->geom, h, lmask, plan->geom.alpha,
            static_cast<uint64_t>(subpacket_bytes),
            static_cast<uint64_t>(sector_bytes),
            nullptr, 0u, &stats);
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
        rp.helpers[h] = stats;
        rp.total_logical_subpackets += static_cast<uint32_t>(stats.logical_planes);
        rp.total_runs += static_cast<uint32_t>(stats.run_count);
        if (static_cast<uint32_t>(stats.run_count) > rp.max_helper_runs) {
            rp.max_helper_runs = static_cast<uint32_t>(stats.run_count);
        }
        if (stats.sector_count > UINT64_MAX - rp.total_sectors) {
            return LYNX_OVERFLOW;
        }
        rp.total_sectors += stats.sector_count;
        if (stats.sector_count > rp.max_helper_sectors) {
            rp.max_helper_sectors = stats.sector_count;
        }
    }

    *out_repair_plan = rp;
    return LYNX_SUCCESS;
}

LynxResult clay_single_repair_helper_mask(
    const ClayPlan* plan,
    uint32_t        failed_node,
    uint32_t        helper_node,
    uint8_t*        out_phys_slot_mask,
    std::size_t     mask_cap,
    void*           workspace,
    std::size_t     workspace_bytes) noexcept {
    if (!plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (!out_phys_slot_mask || !workspace ||
        failed_node >= plan->geom.n_real || helper_node >= plan->geom.n_real) {
        return LYNX_INVALID_ARGUMENT;
    }
    const ClayGeometry& g = plan->geom;
    if (mask_cap < static_cast<std::size_t>(g.alpha)) {
        return LYNX_STORAGE_TOO_SMALL;
    }
    if (workspace_bytes < clay_workspace_bytes(plan, CLAY_OP_REPAIR_SINGLE)) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (ranges_overlap(out_phys_slot_mask, g.alpha, workspace, workspace_bytes)) {
        return LYNX_OVERLAP;
    }

    WorkspaceArena arena = make_arena(workspace, workspace_bytes);
    uint8_t* lmask = arena_alloc_bytes(arena, g.alpha);
    uint16_t* l2p  = arena_alloc_u16(arena, g.alpha);
    if (!lmask || !l2p) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    const LynxResult rc = clay_layout_logical_to_phys(g, helper_node, l2p, g.alpha);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    build_single_repair_logical_mask(plan, failed_node, helper_node, lmask);
    std::memset(out_phys_slot_mask, 0, g.alpha);
    for (uint32_t z = 0u; z < g.alpha; ++z) {
        if (lmask[z] != 0u) {
            out_phys_slot_mask[l2p[z]] = 1u;
        }
    }
    return LYNX_SUCCESS;
}

LynxResult clay_repair_single_subpackets(
    const ClayPlan*       plan,
    uint32_t              failed_node,
    const uint8_t* const* helper_subpackets,
    uint8_t*              out_repaired_shard,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    if (!plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (!helper_subpackets || !out_repaired_shard || !workspace ||
        failed_node >= plan->geom.n_real) {
        return LYNX_INVALID_ARGUMENT;
    }
    std::size_t shard_bytes = 0u;
    LynxResult rc = validate_subpacket_bytes(plan, subpacket_bytes, &shard_bytes);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    if (workspace_bytes < clay_workspace_bytes(plan, CLAY_OP_REPAIR_SINGLE)) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (ranges_overlap(out_repaired_shard, shard_bytes, workspace, workspace_bytes)) {
        return LYNX_OVERLAP;
    }

    WorkspaceArena arena = make_arena(workspace, workspace_bytes);
    LayoutMaps maps{};
    rc = build_layout_maps(plan, arena, &maps);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }

    const ClayGeometry& g = plan->geom;
    const uint32_t q = g.r;
    const uint32_t t = g.t;
    const uint32_t k = g.k;
    const uint32_t k0 = g.k0;
    const uint32_t alpha = g.alpha;
    const uint8_t  c = g.coupling_c;
    const uint8_t  c1 = static_cast<uint8_t>(1u ^ c);
    const uint8_t  inv_c = gf_inv(c);

    uint8_t* lmask = arena_alloc_bytes(arena, alpha);
    if (!lmask) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    /* Strictly validate ONLY requested helper subpackets (unrequested may be NULL!). */
    for (uint32_t h = 0u; h < g.n_real; ++h) {
        if (h == failed_node) {
            continue;
        }
        build_single_repair_logical_mask(plan, failed_node, h, lmask);
        for (uint32_t z = 0u; z < alpha; ++z) {
            if (lmask[z] == 0u) {
                continue;
            }
            const uint32_t pslot = map_l2p(maps, h, z);
            const uint8_t* ptr = helper_subpackets[
                static_cast<std::size_t>(h) * alpha + pslot];
            if (!ptr) {
                return LYNX_NEED_MORE_DATA;
            }
            if (ranges_overlap(ptr, subpacket_bytes, out_repaired_shard, shard_bytes) ||
                ranges_overlap(ptr, subpacket_bytes, workspace, workspace_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }

    /* Precompute dual recovery matrix: B[gf*q .. gf*q+q-1] = dual * B[other_nodes]. */
    const uint32_t mf = clay_external_to_mother(g, failed_node);
    const uint32_t gf = mf / q;
    const uint32_t uf = mf % q;

    uint8_t h_l[kClayMaxR * kClayMaxR]{};
    uint8_t h_l_inv[kClayMaxR * kClayMaxR]{};
    for (uint32_t r = 0u; r < q; ++r) {
        for (uint32_t j = 0u; j < q; ++j) {
            h_l[r * q + j] = plan->h_sys[r][gf * q + j];
        }
    }
    if (!gf_invert_small(q, h_l, h_l_inv)) {
        return LYNX_INTERNAL_ERROR;
    }

    uint8_t dual[kClayMaxR][kClayMaxMotherN];
    for (uint32_t j = 0u; j < q; ++j) {
        for (uint32_t m = 0u; m < g.n_mother; ++m) {
            uint8_t acc = 0u;
            for (uint32_t r = 0u; r < q; ++r) {
                acc = static_cast<uint8_t>(
                    acc ^ gf_mul(h_l_inv[j * q + r], plan->h_sys[r][m]));
            }
            dual[j][m] = acc;
        }
    }

    /* Map mother index -> external index (UINT32_MAX for virtual [K, K0)). */
    uint32_t mother_to_ext[kClayMaxMotherN];
    for (uint32_t m = 0u; m < g.n_mother; ++m) {
        if (m < k) {
            mother_to_ext[m] = m;
        } else if (m >= k0) {
            mother_to_ext[m] = k + (m - k0);
        } else {
            mother_to_ext[m] = UINT32_MAX;
        }
    }

    /* Reconstruct lane by lane touching ONLY requested helper subpackets. */
    uint8_t b_other[kClayMaxMotherN];
    uint8_t b_failed_grp[kClayMaxR];

    for (std::size_t lane = 0u; lane < subpacket_bytes; ++lane) {
        for (uint32_t z = 0u; z < alpha; ++z) {
            if (plane_digit(plan, z, gf) != uf) {
                continue;
            }
            /* Compute B[m, z] for all helper groups grp != gf. */
            for (uint32_t grp = 0u; grp < t; ++grp) {
                if (grp == gf) {
                    continue;
                }
                const uint32_t zd = plane_digit(plan, z, grp);
                for (uint32_t j = 0u; j < q; ++j) {
                    const uint32_t m1 = grp * q + j;
                    const uint32_t ext1 = mother_to_ext[m1];
                    const uint8_t a1 = (ext1 != UINT32_MAX)
                        ? helper_subpackets[static_cast<std::size_t>(ext1) * alpha +
                                            map_l2p(maps, ext1, z)][lane]
                        : 0u;
                    if (j == zd) {
                        b_other[m1] = a1;
                    } else {
                        const uint32_t m2 = grp * q + zd;
                        const uint32_t zc = plane_replace_digit(plan, z, grp, zd, j);
                        const uint32_t ext2 = mother_to_ext[m2];
                        const uint8_t a2 = (ext2 != UINT32_MAX)
                            ? helper_subpackets[static_cast<std::size_t>(ext2) * alpha +
                                                map_l2p(maps, ext2, zc)][lane]
                            : 0u;
                        b_other[m1] = clay_couple_one(c, a1, a2);
                    }
                }
            }

            /* Recover all q coupled values B[gf*q + j, z] for failed group gf. */
            for (uint32_t j = 0u; j < q; ++j) {
                uint8_t acc = 0u;
                for (uint32_t m = 0u; m < g.n_mother; ++m) {
                    if ((m / q) == gf) {
                        continue;
                    }
                    const uint8_t d = dual[j][m];
                    if (d != 0u && b_other[m] != 0u) {
                        acc = static_cast<uint8_t>(acc ^ gf_mul(d, b_other[m]));
                    }
                }
                b_failed_grp[j] = acc;
            }

            /* Uncouple q subpackets of failed node f: z (j==uf) and z[gf<-j] (j!=uf). */
            for (uint32_t j = 0u; j < q; ++j) {
                if (j == uf) {
                    const uint32_t pslot = map_l2p(maps, failed_node, z);
                    out_repaired_shard[pslot * subpacket_bytes + lane] = b_failed_grp[uf];
                } else {
                    const uint32_t m_peer = gf * q + j;
                    const uint32_t ext_peer = mother_to_ext[m_peer];
                    const uint8_t a_peer = (ext_peer != UINT32_MAX)
                        ? helper_subpackets[static_cast<std::size_t>(ext_peer) * alpha +
                                            map_l2p(maps, ext_peer, z)][lane]
                        : 0u;
                    const uint8_t num = static_cast<uint8_t>(
                        b_failed_grp[j] ^ gf_mul(c1, a_peer));
                    const uint8_t a_rec = gf_mul(num, inv_c);
                    const uint32_t z_target = plane_replace_digit(plan, z, gf, uf, j);
                    const uint32_t pslot = map_l2p(maps, failed_node, z_target);
                    out_repaired_shard[pslot * subpacket_bytes + lane] = a_rec;
                }
            }
        }
    }

    return LYNX_SUCCESS;
}

LynxResult clay_repair_single(
    const ClayPlan*       plan,
    uint32_t              failed_node,
    const uint8_t* const* shards,
    uint8_t*              out_repaired_shard,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    if (!plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (!shards || !out_repaired_shard || !workspace ||
        failed_node >= plan->geom.n_real) {
        return LYNX_INVALID_ARGUMENT;
    }
    std::size_t shard_bytes = 0u;
    LynxResult rc = validate_subpacket_bytes(plan, subpacket_bytes, &shard_bytes);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    if (workspace_bytes < clay_workspace_bytes(plan, CLAY_OP_REPAIR_SINGLE)) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    const ClayGeometry& g = plan->geom;
    for (uint32_t h = 0u; h < g.n_real; ++h) {
        if (h == failed_node) {
            continue;
        }
        if (!shards[h]) {
            return LYNX_NEED_MORE_DATA;
        }
        if (ranges_overlap(shards[h], shard_bytes, out_repaired_shard, shard_bytes) ||
            ranges_overlap(shards[h], shard_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
    }
    if (ranges_overlap(out_repaired_shard, shard_bytes, workspace, workspace_bytes)) {
        return LYNX_OVERLAP;
    }

    /* Direct contiguous-shard fast path using exact same single-node repair math. */
    WorkspaceArena arena = make_arena(workspace, workspace_bytes);
    LayoutMaps maps{};
    rc = build_layout_maps(plan, arena, &maps);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }

    const uint32_t q = g.r;
    const uint32_t t = g.t;
    const uint32_t k = g.k;
    const uint32_t k0 = g.k0;
    const uint32_t alpha = g.alpha;
    const uint8_t  c = g.coupling_c;
    const uint8_t  c1 = static_cast<uint8_t>(1u ^ c);
    const uint8_t  inv_c = gf_inv(c);
    const uint32_t mf = clay_external_to_mother(g, failed_node);
    const uint32_t gf = mf / q;
    const uint32_t uf = mf % q;

    uint8_t h_l[kClayMaxR * kClayMaxR]{};
    uint8_t h_l_inv[kClayMaxR * kClayMaxR]{};
    for (uint32_t r = 0u; r < q; ++r) {
        for (uint32_t j = 0u; j < q; ++j) {
            h_l[r * q + j] = plan->h_sys[r][gf * q + j];
        }
    }
    if (!gf_invert_small(q, h_l, h_l_inv)) {
        return LYNX_INTERNAL_ERROR;
    }
    uint8_t dual[kClayMaxR][kClayMaxMotherN];
    for (uint32_t j = 0u; j < q; ++j) {
        for (uint32_t m = 0u; m < g.n_mother; ++m) {
            uint8_t acc = 0u;
            for (uint32_t r = 0u; r < q; ++r) {
                acc = static_cast<uint8_t>(
                    acc ^ gf_mul(h_l_inv[j * q + r], plan->h_sys[r][m]));
            }
            dual[j][m] = acc;
        }
    }
    uint32_t mother_to_ext[kClayMaxMotherN];
    for (uint32_t m = 0u; m < g.n_mother; ++m) {
        mother_to_ext[m] = (m < k) ? m : ((m >= k0) ? (k + (m - k0)) : UINT32_MAX);
    }

    uint8_t b_other[kClayMaxMotherN];
    uint8_t b_failed_grp[kClayMaxR];
    for (std::size_t lane = 0u; lane < subpacket_bytes; ++lane) {
        for (uint32_t z = 0u; z < alpha; ++z) {
            if (plane_digit(plan, z, gf) != uf) {
                continue;
            }
            for (uint32_t grp = 0u; grp < t; ++grp) {
                if (grp == gf) {
                    continue;
                }
                const uint32_t zd = plane_digit(plan, z, grp);
                for (uint32_t j = 0u; j < q; ++j) {
                    const uint32_t m1 = grp * q + j;
                    const uint32_t ext1 = mother_to_ext[m1];
                    const uint8_t a1 = (ext1 != UINT32_MAX)
                        ? shards[ext1][map_l2p(maps, ext1, z) * subpacket_bytes + lane]
                        : 0u;
                    if (j == zd) {
                        b_other[m1] = a1;
                    } else {
                        const uint32_t m2 = grp * q + zd;
                        const uint32_t zc = plane_replace_digit(plan, z, grp, zd, j);
                        const uint32_t ext2 = mother_to_ext[m2];
                        const uint8_t a2 = (ext2 != UINT32_MAX)
                            ? shards[ext2][map_l2p(maps, ext2, zc) * subpacket_bytes + lane]
                            : 0u;
                        b_other[m1] = clay_couple_one(c, a1, a2);
                    }
                }
            }
            for (uint32_t j = 0u; j < q; ++j) {
                uint8_t acc = 0u;
                for (uint32_t m = 0u; m < g.n_mother; ++m) {
                    if ((m / q) == gf) {
                        continue;
                    }
                    const uint8_t d = dual[j][m];
                    if (d != 0u && b_other[m] != 0u) {
                        acc = static_cast<uint8_t>(acc ^ gf_mul(d, b_other[m]));
                    }
                }
                b_failed_grp[j] = acc;
            }
            for (uint32_t j = 0u; j < q; ++j) {
                if (j == uf) {
                    const uint32_t pslot = map_l2p(maps, failed_node, z);
                    out_repaired_shard[pslot * subpacket_bytes + lane] = b_failed_grp[uf];
                } else {
                    const uint32_t m_peer = gf * q + j;
                    const uint32_t ext_peer = mother_to_ext[m_peer];
                    const uint8_t a_peer = (ext_peer != UINT32_MAX)
                        ? shards[ext_peer][map_l2p(maps, ext_peer, z) * subpacket_bytes + lane]
                        : 0u;
                    const uint8_t num = static_cast<uint8_t>(
                        b_failed_grp[j] ^ gf_mul(c1, a_peer));
                    const uint8_t a_rec = gf_mul(num, inv_c);
                    const uint32_t z_target = plane_replace_digit(plan, z, gf, uf, j);
                    const uint32_t pslot = map_l2p(maps, failed_node, z_target);
                    out_repaired_shard[pslot * subpacket_bytes + lane] = a_rec;
                }
            }
        }
    }

    return LYNX_SUCCESS;
}

/* ========================================================================== */
/* 3. Arbitrary Multi-Node MDS Erasure Decode (1 <= |E| <= R)                 */
/* ========================================================================== */

LynxResult clay_decode_erased(
    const ClayPlan*       plan,
    const uint32_t*       erased_nodes,
    uint32_t              num_erased,
    const uint8_t* const* in_shards,
    uint8_t* const*       out_recovered,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    if (!plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (!erased_nodes || !in_shards || !out_recovered || !workspace) {
        return LYNX_INVALID_ARGUMENT;
    }
    const ClayGeometry& g = plan->geom;
    if (num_erased == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (num_erased > g.r) {
        return LYNX_UNCORRECTABLE;
    }

    std::size_t shard_bytes = 0u;
    LynxResult rc = validate_subpacket_bytes(plan, subpacket_bytes, &shard_bytes);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    if (workspace_bytes < clay_workspace_bytes(plan, CLAY_OP_DECODE_MULTI)) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    bool is_erased_ext[kClayMaxMotherN];
    uint8_t is_erased_mother[kClayMaxMotherN];
    std::memset(is_erased_ext, 0, sizeof(is_erased_ext));
    std::memset(is_erased_mother, 0, sizeof(is_erased_mother));

    for (uint32_t i = 0u; i < num_erased; ++i) {
        const uint32_t e = erased_nodes[i];
        if (e >= g.n_real) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (is_erased_ext[e]) {
            return LYNX_DUPLICATE;
        }
        is_erased_ext[e] = true;
        is_erased_mother[clay_external_to_mother(g, e)] = 1u;
    }

    for (uint32_t i = 0u; i < num_erased; ++i) {
        if (!out_recovered[i]) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (ranges_overlap(out_recovered[i], shard_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t j = 0u; j < i; ++j) {
            if (ranges_overlap(out_recovered[i], shard_bytes, out_recovered[j], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
    }
    for (uint32_t s = 0u; s < g.n_real; ++s) {
        if (is_erased_ext[s]) {
            continue;
        }
        if (!in_shards[s]) {
            return LYNX_NEED_MORE_DATA;
        }
        if (ranges_overlap(in_shards[s], shard_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t i = 0u; i < num_erased; ++i) {
            if (ranges_overlap(in_shards[s], shard_bytes, out_recovered[i], shard_bytes)) {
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

    if (g.profile == LYNX_CLAY_SHARED16) {
        uint8_t* aug_buf  = arena_alloc_bytes(arena, 64u * 128u);
        uint8_t* left_inv = arena_alloc_bytes(arena, 64u * 64u);
        uint8_t* a_lane   = arena_alloc_bytes(arena, static_cast<std::size_t>(n_m) * 16u);
        if (!aug_buf || !left_inv || !a_lane) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
        if (!build_shared16_left_inverse(
                plan, erased_nodes, num_erased, aug_buf, left_inv, nullptr)) {
            return LYNX_UNCORRECTABLE;
        }
        const uint32_t k_cols = 16u * num_erased;
        uint8_t syn[64];
        for (std::size_t lane = 0u; lane < subpacket_bytes; ++lane) {
            std::memset(a_lane, 0, static_cast<std::size_t>(n_m) * 16u);
            for (uint32_t ext = 0u; ext < g.n_real; ++ext) {
                if (is_erased_ext[ext]) {
                    continue;
                }
                const uint32_t m = clay_external_to_mother(g, ext);
                for (uint32_t z = 0u; z < 16u; ++z) {
                    const uint32_t pslot = map_l2p(maps, ext, z);
                    a_lane[m * 16u + z] = in_shards[ext][pslot * subpacket_bytes + lane];
                }
            }
            compute_shared16_syndrome_lane(plan, a_lane, syn);
            for (uint32_t row = 0u; row < k_cols; ++row) {
                uint8_t acc = 0u;
                const uint8_t* lrow = left_inv + row * 64u;
                for (uint32_t j = 0u; j < 64u; ++j) {
                    if (lrow[j] != 0u && syn[j] != 0u) {
                        acc = static_cast<uint8_t>(acc ^ gf_mul(lrow[j], syn[j]));
                    }
                }
                const uint32_t ei = row >> 4u;
                const uint32_t z  = row & 15u;
                const uint32_t pslot = map_l2p(maps, erased_nodes[ei], z);
                out_recovered[ei][pslot * subpacket_bytes + lane] = acc;
            }
        }
        return LYNX_SUCCESS;
    }

    /* Profile 100: Score-ordered Clay MDS erasure decode with P0-FIX-2. */
    uint16_t* plane_order = arena_alloc_u16(arena, alpha);
    uint8_t*  a_lane      = arena_alloc_bytes(arena, static_cast<std::size_t>(n_m) * alpha);
    uint8_t*  b_lane      = arena_alloc_bytes(arena, static_cast<std::size_t>(n_m) * alpha);
    uint8_t*  a_known     = arena_alloc_bytes(arena, static_cast<std::size_t>(n_m) * alpha);
    uint8_t*  b_known     = arena_alloc_bytes(arena, static_cast<std::size_t>(n_m) * alpha);
    if (!plane_order || !a_lane || !b_lane || !a_known || !b_known) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    build_clay100_score_order(plan, is_erased_mother, plane_order);

    for (std::size_t lane = 0u; lane < subpacket_bytes; ++lane) {
        std::memset(a_lane, 0, static_cast<std::size_t>(n_m) * alpha);
        for (uint32_t ext = 0u; ext < g.n_real; ++ext) {
            if (is_erased_ext[ext]) {
                continue;
            }
            const uint32_t m = clay_external_to_mother(g, ext);
            for (uint32_t z = 0u; z < alpha; ++z) {
                const uint32_t pslot = map_l2p(maps, ext, z);
                a_lane[m * alpha + z] = in_shards[ext][pslot * subpacket_bytes + lane];
            }
        }
        if (!clay100_mds_decode_lane(
                plan, is_erased_mother, plane_order,
                a_lane, b_lane, a_known, b_known, false)) {
            return LYNX_INTERNAL_ERROR;
        }
        for (uint32_t ei = 0u; ei < num_erased; ++ei) {
            const uint32_t ext = erased_nodes[ei];
            const uint32_t m = clay_external_to_mother(g, ext);
            for (uint32_t z = 0u; z < alpha; ++z) {
                const uint32_t pslot = map_l2p(maps, ext, z);
                out_recovered[ei][pslot * subpacket_bytes + lane] = a_lane[m * alpha + z];
            }
        }
    }

    return LYNX_SUCCESS;
}

/* ========================================================================== */
/* 4. Delta & Recompute Updates (OLD_NEW/PREXOR/RECOMPUTE x EMIT/APPLY/REPL)  */
/* ========================================================================== */

LynxResult clay_plan_update_affected(
    const ClayPlan*  plan,
    const uint32_t*  data_nodes,
    const uint32_t*  phys_slots,
    std::size_t      item_count,
    uint8_t*         out_parity_phys_mask,
    std::size_t      mask_cap,
    ClayUpdateStats* out_stats,
    void*            workspace,
    std::size_t      workspace_bytes) noexcept {
    if (!plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (!workspace || (item_count > 0u && (!data_nodes || !phys_slots))) {
        return LYNX_INVALID_ARGUMENT;
    }
    const ClayGeometry& g = plan->geom;
    const std::size_t total_mask = static_cast<std::size_t>(g.r) * g.alpha;
    if (out_parity_phys_mask != nullptr && mask_cap < total_mask) {
        return LYNX_STORAGE_TOO_SMALL;
    }
    if (!out_parity_phys_mask && mask_cap > 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (workspace_bytes < clay_workspace_bytes(plan, CLAY_OP_UPDATE)) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (out_parity_phys_mask != nullptr &&
        ranges_overlap(out_parity_phys_mask, total_mask, workspace, workspace_bytes)) {
        return LYNX_OVERLAP;
    }
    if (out_stats != nullptr &&
        (ranges_overlap(out_stats, sizeof(ClayUpdateStats), workspace, workspace_bytes) ||
         (out_parity_phys_mask != nullptr &&
          ranges_overlap(out_stats, sizeof(ClayUpdateStats), out_parity_phys_mask, total_mask)))) {
        return LYNX_OVERLAP;
    }
    if (item_count > 0u) {
        const std::size_t idx_bytes = item_count * sizeof(uint32_t);
        if (out_parity_phys_mask != nullptr &&
            (ranges_overlap(out_parity_phys_mask, total_mask, data_nodes, idx_bytes) ||
             ranges_overlap(out_parity_phys_mask, total_mask, phys_slots, idx_bytes))) {
            return LYNX_OVERLAP;
        }
        if (out_stats != nullptr &&
            (ranges_overlap(out_stats, sizeof(ClayUpdateStats), data_nodes, idx_bytes) ||
             ranges_overlap(out_stats, sizeof(ClayUpdateStats), phys_slots, idx_bytes))) {
            return LYNX_OVERLAP;
        }
    }

    for (std::size_t i = 0u; i < item_count; ++i) {
        if (data_nodes[i] >= g.k || phys_slots[i] >= g.alpha) {
            return LYNX_INVALID_ARGUMENT;
        }
    }

    WorkspaceArena arena = make_arena(workspace, workspace_bytes);
    LayoutMaps maps{};
    LynxResult rc = build_layout_maps(plan, arena, &maps);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    uint16_t* p2l = arena_alloc_u16(arena, g.alpha);
    uint8_t* par_dirty_logical = arena_alloc_bytes(arena, total_mask);
    if (!p2l || !par_dirty_logical) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    std::memset(par_dirty_logical, 0, total_mask);

    uint32_t cached_node = UINT32_MAX;
    for (std::size_t i = 0u; i < item_count; ++i) {
        const uint32_t dn = data_nodes[i];
        if (dn != cached_node) {
            rc = clay_layout_phys_to_logical(g, dn, p2l, g.alpha);
            if (rc != LYNX_SUCCESS) {
                return rc;
            }
            cached_node = dn;
        }
        const uint32_t z = static_cast<uint32_t>(p2l[phys_slots[i]]);
        mark_update_affected_logical(plan, dn, z, nullptr, par_dirty_logical);
    }

    ClayUpdateStats st{};
    std::memset(&st, 0, sizeof(st));
    if (out_parity_phys_mask != nullptr) {
        std::memset(out_parity_phys_mask, 0, total_mask);
    }
    for (uint32_t p = 0u; p < g.r; ++p) {
        for (uint32_t z = 0u; z < g.alpha; ++z) {
            if (par_dirty_logical[p * g.alpha + z] != 0u) {
                ++st.affected_parity_subpackets;
                ++st.affected_per_parity[p];
                if (out_parity_phys_mask != nullptr) {
                    const uint32_t pslot = map_l2p(maps, g.k + p, z);
                    out_parity_phys_mask[p * g.alpha + pslot] = 1u;
                }
            }
        }
    }
    if (out_stats != nullptr) {
        *out_stats = st;
    }
    return LYNX_SUCCESS;
}

LynxResult clay_update_delta(
    const ClayPlan*       plan,
    uint32_t              input_mode,
    uint32_t              result_mode,
    const ClayUpdateItem* items,
    std::size_t           item_count,
    const uint8_t* const* old_parity_shards,
    uint8_t* const*       out_parity_shards,
    std::size_t           subpacket_bytes,
    ClayUpdateStats*      out_stats,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    if (!plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (!out_parity_shards || !workspace || (item_count > 0u && !items)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (input_mode != LYNX_OLD_NEW && input_mode != LYNX_PREXOR) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (result_mode != LYNX_EMIT && result_mode != LYNX_APPLY && result_mode != LYNX_REPLACE) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (result_mode != LYNX_EMIT && !old_parity_shards) {
        return LYNX_INVALID_ARGUMENT;
    }

    std::size_t shard_bytes = 0u;
    LynxResult rc = validate_subpacket_bytes(plan, subpacket_bytes, &shard_bytes);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    if (workspace_bytes < clay_workspace_bytes(plan, CLAY_OP_UPDATE)) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (out_stats != nullptr &&
        ranges_overlap(out_stats, sizeof(ClayUpdateStats), workspace, workspace_bytes)) {
        return LYNX_OVERLAP;
    }

    const ClayGeometry& g = plan->geom;
    for (uint32_t p = 0u; p < g.r; ++p) {
        if (!out_parity_shards[p]) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (ranges_overlap(out_parity_shards[p], shard_bytes, workspace, workspace_bytes) ||
            (out_stats != nullptr &&
             ranges_overlap(out_stats, sizeof(ClayUpdateStats), out_parity_shards[p], shard_bytes))) {
            return LYNX_OVERLAP;
        }
        for (uint32_t q = 0u; q < p; ++q) {
            if (ranges_overlap(out_parity_shards[p], shard_bytes,
                               out_parity_shards[q], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
        if (old_parity_shards != nullptr) {
            if (!old_parity_shards[p]) {
                return LYNX_INVALID_ARGUMENT;
            }
            if (ranges_overlap(old_parity_shards[p], shard_bytes, workspace, workspace_bytes) ||
                (out_stats != nullptr &&
                 ranges_overlap(out_stats, sizeof(ClayUpdateStats), old_parity_shards[p], shard_bytes))) {
                return LYNX_OVERLAP;
            }
            for (uint32_t q = 0u; q < g.r; ++q) {
                if (result_mode == LYNX_APPLY && q == p &&
                    out_parity_shards[p] == old_parity_shards[p]) {
                    continue; /* Exact in-place alias explicitly allowed for LYNX_APPLY. */
                }
                if (ranges_overlap(out_parity_shards[p], shard_bytes,
                                   old_parity_shards[q], shard_bytes)) {
                    return LYNX_OVERLAP;
                }
            }
        }
    }

    /* Validate all items and check for overlap BEFORE mutating any output. */
    for (std::size_t i = 0u; i < item_count; ++i) {
        const ClayUpdateItem& it = items[i];
        if (it.data_node >= g.k || it.phys_slot >= g.alpha || !it.old_or_xor) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (input_mode == LYNX_OLD_NEW && !it.new_data) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (input_mode == LYNX_PREXOR && it.new_data != nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (ranges_overlap(it.old_or_xor, subpacket_bytes, workspace, workspace_bytes) ||
            (it.new_data && ranges_overlap(it.new_data, subpacket_bytes, workspace, workspace_bytes)) ||
            (out_stats != nullptr &&
             (ranges_overlap(it.old_or_xor, subpacket_bytes, out_stats, sizeof(ClayUpdateStats)) ||
              (it.new_data && ranges_overlap(it.new_data, subpacket_bytes,
                                             out_stats, sizeof(ClayUpdateStats)))))) {
            return LYNX_OVERLAP;
        }
        for (std::size_t j = 0u; j < i; ++j) {
            if (items[j].data_node == it.data_node && items[j].phys_slot == it.phys_slot) {
                return LYNX_DUPLICATE;
            }
        }
        for (uint32_t p = 0u; p < g.r; ++p) {
            if (ranges_overlap(it.old_or_xor, subpacket_bytes, out_parity_shards[p], shard_bytes) ||
                (it.new_data && ranges_overlap(it.new_data, subpacket_bytes,
                                               out_parity_shards[p], shard_bytes))) {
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
    const uint32_t q = g.r;
    const uint32_t alpha = g.alpha;
    const uint8_t  c = g.coupling_c;
    const uint8_t  c1 = static_cast<uint8_t>(1u ^ c);

    uint16_t* p2l       = arena_alloc_u16(arena, alpha);
    uint8_t*  delta_bp  = arena_alloc_bytes(arena, static_cast<std::size_t>(q) * alpha);
    uint8_t*  delta_ap  = arena_alloc_bytes(arena, static_cast<std::size_t>(q) * alpha);
    uint8_t*  bp_dirty  = arena_alloc_bytes(arena, alpha);
    uint8_t*  par_dirty = arena_alloc_bytes(arena, static_cast<std::size_t>(q) * alpha);
    if (!p2l || !delta_bp || !delta_ap || !bp_dirty || !par_dirty) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    std::memset(bp_dirty, 0, alpha);
    std::memset(par_dirty, 0, static_cast<std::size_t>(q) * alpha);

    /* Identify affected planes & parity slots (also validate layouts). */
    uint32_t cached_node = UINT32_MAX;
    for (std::size_t i = 0u; i < item_count; ++i) {
        const uint32_t dn = items[i].data_node;
        if (dn != cached_node) {
            rc = clay_layout_phys_to_logical(g, dn, p2l, alpha);
            if (rc != LYNX_SUCCESS) {
                return rc;
            }
            cached_node = dn;
        }
        const uint32_t z = static_cast<uint32_t>(p2l[items[i].phys_slot]);
        mark_update_affected_logical(plan, dn, z, bp_dirty, par_dirty);
    }

    /* Pre-initialize output parity buffers per result_mode. */
    if (result_mode == LYNX_EMIT) {
        for (uint32_t p = 0u; p < q; ++p) {
            std::memset(out_parity_shards[p], 0, shard_bytes);
        }
    } else if (result_mode == LYNX_REPLACE) {
        for (uint32_t p = 0u; p < q; ++p) {
            std::memcpy(out_parity_shards[p], old_parity_shards[p], shard_bytes);
        }
    } else {
        /* LYNX_APPLY: copy if non-aliased; leave untouched if exact alias. */
        for (uint32_t p = 0u; p < q; ++p) {
            if (out_parity_shards[p] != old_parity_shards[p]) {
                std::memcpy(out_parity_shards[p], old_parity_shards[p], shard_bytes);
            }
        }
    }

    if (item_count > 0u) {
        const uint32_t g_par = g.t - 1u;
        for (std::size_t lane = 0u; lane < subpacket_bytes; ++lane) {
            for (uint32_t w = 0u; w < alpha; ++w) {
                if (bp_dirty[w] != 0u) {
                    const uint32_t rp = plane_digit(plan, w, g_par);
                    for (uint32_t r = 0u; r < q; ++r) {
                        delta_bp[r * alpha + w] = 0u;
                        delta_ap[r * alpha + w] = 0u;
                        if (r != rp) {
                            const uint32_t wc = plane_replace_digit(plan, w, g_par, rp, r);
                            delta_ap[rp * alpha + wc] = 0u;
                        }
                    }
                }
            }

            /* Accumulate coupled data deltas into delta_bp. */
            cached_node = UINT32_MAX;
            for (std::size_t i = 0u; i < item_count; ++i) {
                const ClayUpdateItem& it = items[i];
                const uint8_t dval = (input_mode == LYNX_OLD_NEW)
                    ? static_cast<uint8_t>(it.old_or_xor[lane] ^ it.new_data[lane])
                    : it.old_or_xor[lane];
                if (dval == 0u) {
                    continue;
                }
                if (it.data_node != cached_node) {
                    (void)clay_layout_phys_to_logical(g, it.data_node, p2l, alpha);
                    cached_node = it.data_node;
                }
                const uint32_t z = static_cast<uint32_t>(p2l[it.phys_slot]);
                const uint32_t g_d = it.data_node / q;
                const uint32_t j_d = it.data_node % q;
                const uint32_t zd  = plane_digit(plan, z, g_d);
                if (j_d == zd) {
                    for (uint32_t r = 0u; r < q; ++r) {
                        delta_bp[r * alpha + z] = static_cast<uint8_t>(
                            delta_bp[r * alpha + z] ^ gf_mul(plan->h_sys[r][it.data_node], dval));
                    }
                } else {
                    const uint32_t zc = plane_replace_digit(plan, z, g_d, zd, j_d);
                    const uint32_t m_comp = g_d * q + zd; /* May be virtual in [K, K0)! */
                    const uint8_t e1 = gf_mul(c1, dval);
                    const uint8_t e2 = gf_mul_c(c, dval);
                    for (uint32_t r = 0u; r < q; ++r) {
                        delta_bp[r * alpha + z] = static_cast<uint8_t>(
                            delta_bp[r * alpha + z] ^ gf_mul(plan->h_sys[r][it.data_node], e1));
                        delta_bp[r * alpha + zc] = static_cast<uint8_t>(
                            delta_bp[r * alpha + zc] ^ gf_mul(plan->h_sys[r][m_comp], e2));
                    }
                }
            }

            /* Uncouple parity group t - 1 deltas into delta_ap. */
            for (uint32_t w = 0u; w < alpha; ++w) {
                if (bp_dirty[w] == 0u) {
                    continue;
                }
                const uint32_t rp = plane_digit(plan, w, g_par);
                delta_ap[rp * alpha + w] = static_cast<uint8_t>(
                    delta_ap[rp * alpha + w] ^ delta_bp[rp * alpha + w]);
                for (uint32_t a = 0u; a < q; ++a) {
                    if (a == rp) {
                        continue;
                    }
                    const uint8_t ba = delta_bp[a * alpha + w];
                    if (ba != 0u) {
                        const uint32_t wc = plane_replace_digit(plan, w, g_par, rp, a);
                        delta_ap[a * alpha + w] = static_cast<uint8_t>(
                            delta_ap[a * alpha + w] ^ gf_mul(c1, ba));
                        delta_ap[rp * alpha + wc] = static_cast<uint8_t>(
                            delta_ap[rp * alpha + wc] ^ gf_mul_c(c, ba));
                    }
                }
            }

            /* Apply delta_ap to physical parity slots. */
            for (uint32_t p = 0u; p < q; ++p) {
                for (uint32_t z = 0u; z < alpha; ++z) {
                    if (par_dirty[p * alpha + z] == 0u) {
                        continue;
                    }
                    const uint8_t dv = delta_ap[p * alpha + z];
                    if (dv != 0u) {
                        const uint32_t pslot = map_l2p(maps, g.k + p, z);
                        out_parity_shards[p][pslot * subpacket_bytes + lane] =
                            static_cast<uint8_t>(
                                out_parity_shards[p][pslot * subpacket_bytes + lane] ^ dv);
                    }
                }
            }
        }
    }

    if (out_stats != nullptr) {
        ClayUpdateStats st{};
        std::memset(&st, 0, sizeof(st));
        for (uint32_t p = 0u; p < q; ++p) {
            for (uint32_t z = 0u; z < alpha; ++z) {
                if (par_dirty[p * alpha + z] != 0u) {
                    ++st.affected_parity_subpackets;
                    ++st.affected_per_parity[p];
                }
            }
        }
        *out_stats = st;
    }
    return LYNX_SUCCESS;
}

LynxResult clay_update_recompute(
    const ClayPlan*       plan,
    uint32_t              result_mode,
    const uint32_t*       modified_data_nodes,
    const uint32_t*       modified_phys_slots,
    std::size_t           item_count,
    const uint8_t* const* new_data_shards,
    const uint8_t* const* old_parity_shards,
    uint8_t* const*       out_parity_shards,
    std::size_t           subpacket_bytes,
    ClayUpdateStats*      out_stats,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    if (!plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    /* LYNX_RECOMPUTE is strictly valid ONLY with LYNX_REPLACE! */
    if (result_mode != LYNX_REPLACE) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!new_data_shards || !old_parity_shards || !out_parity_shards || !workspace ||
        (item_count > 0u && (!modified_data_nodes || !modified_phys_slots))) {
        return LYNX_INVALID_ARGUMENT;
    }

    std::size_t shard_bytes = 0u;
    LynxResult rc = validate_subpacket_bytes(plan, subpacket_bytes, &shard_bytes);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    if (workspace_bytes < clay_workspace_bytes(plan, CLAY_OP_UPDATE)) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    if (out_stats != nullptr &&
        ranges_overlap(out_stats, sizeof(ClayUpdateStats), workspace, workspace_bytes)) {
        return LYNX_OVERLAP;
    }

    const ClayGeometry& g = plan->geom;
    for (std::size_t i = 0u; i < item_count; ++i) {
        if (modified_data_nodes[i] >= g.k || modified_phys_slots[i] >= g.alpha) {
            return LYNX_INVALID_ARGUMENT;
        }
    }
    for (uint32_t d = 0u; d < g.k; ++d) {
        if (!new_data_shards[d]) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (ranges_overlap(new_data_shards[d], shard_bytes, workspace, workspace_bytes) ||
            (out_stats != nullptr &&
             ranges_overlap(out_stats, sizeof(ClayUpdateStats), new_data_shards[d], shard_bytes))) {
            return LYNX_OVERLAP;
        }
    }
    for (uint32_t p = 0u; p < g.r; ++p) {
        if (!old_parity_shards[p] || !out_parity_shards[p]) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (ranges_overlap(old_parity_shards[p], shard_bytes, workspace, workspace_bytes) ||
            ranges_overlap(out_parity_shards[p], shard_bytes, workspace, workspace_bytes) ||
            (out_stats != nullptr &&
             (ranges_overlap(out_stats, sizeof(ClayUpdateStats), old_parity_shards[p], shard_bytes) ||
              ranges_overlap(out_stats, sizeof(ClayUpdateStats), out_parity_shards[p], shard_bytes)))) {
            return LYNX_OVERLAP;
        }
        for (uint32_t q = 0u; q < g.r; ++q) {
            if (ranges_overlap(out_parity_shards[p], shard_bytes,
                               old_parity_shards[q], shard_bytes)) {
                return LYNX_OVERLAP;
            }
            if (q < p && ranges_overlap(out_parity_shards[p], shard_bytes,
                                        out_parity_shards[q], shard_bytes)) {
                return LYNX_OVERLAP;
            }
        }
        for (uint32_t d = 0u; d < g.k; ++d) {
            if (ranges_overlap(out_parity_shards[p], shard_bytes,
                               new_data_shards[d], shard_bytes)) {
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

    const uint32_t q = g.r;
    const uint32_t t = g.t;
    const uint32_t k = g.k;
    const uint32_t k0 = g.k0;
    const uint32_t alpha = g.alpha;
    const uint8_t  c = g.coupling_c;
    const uint32_t g_par = t - 1u;

    uint16_t* p2l       = arena_alloc_u16(arena, alpha);
    uint8_t*  bp_vals   = arena_alloc_bytes(arena, static_cast<std::size_t>(q) * alpha);
    uint8_t*  par_dirty = arena_alloc_bytes(arena, static_cast<std::size_t>(q) * alpha);
    uint8_t*  need_bp   = arena_alloc_bytes(arena, alpha);
    if (!p2l || !bp_vals || !par_dirty || !need_bp) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    std::memset(par_dirty, 0, static_cast<std::size_t>(q) * alpha);
    std::memset(need_bp, 0, alpha);

    uint32_t cached_node = UINT32_MAX;
    for (std::size_t i = 0u; i < item_count; ++i) {
        const uint32_t dn = modified_data_nodes[i];
        if (dn != cached_node) {
            rc = clay_layout_phys_to_logical(g, dn, p2l, alpha);
            if (rc != LYNX_SUCCESS) {
                return rc;
            }
            cached_node = dn;
        }
        const uint32_t z = static_cast<uint32_t>(p2l[modified_phys_slots[i]]);
        mark_update_affected_logical(plan, dn, z, nullptr, par_dirty);
    }

    /* Determine minimal set of B_P planes needed to uncouple every dirty parity slot. */
    for (uint32_t p = 0u; p < q; ++p) {
        for (uint32_t z = 0u; z < alpha; ++z) {
            if (par_dirty[p * alpha + z] != 0u) {
                need_bp[z] = 1u;
                const uint32_t zd = plane_digit(plan, z, g_par);
                if (p != zd) {
                    need_bp[plane_replace_digit(plan, z, g_par, zd, p)] = 1u;
                }
            }
        }
    }

    /* Start CoW replacement parity buffers from old_parity_shards. */
    for (uint32_t p = 0u; p < q; ++p) {
        std::memcpy(out_parity_shards[p], old_parity_shards[p], shard_bytes);
    }

    if (item_count > 0u) {
        uint8_t bd_w[kClayMaxMotherN];
        for (std::size_t lane = 0u; lane < subpacket_bytes; ++lane) {
            /* Recompute B_P ONLY for needed planes w from new_data_shards. */
            for (uint32_t w = 0u; w < alpha; ++w) {
                if (need_bp[w] == 0u) {
                    continue;
                }
                for (uint32_t grp = 0u; grp < t - 1u; ++grp) {
                    const uint32_t zd = plane_digit(plan, w, grp);
                    for (uint32_t j = 0u; j < q; ++j) {
                        const uint32_t m1 = grp * q + j;
                        const uint8_t a1 = (m1 < k)
                            ? new_data_shards[m1][map_l2p(maps, m1, w) * subpacket_bytes + lane]
                            : 0u;
                        if (j == zd) {
                            bd_w[m1] = a1;
                        } else {
                            const uint32_t m2 = grp * q + zd;
                            const uint32_t zc = plane_replace_digit(plan, w, grp, zd, j);
                            const uint8_t a2 = (m2 < k)
                                ? new_data_shards[m2][map_l2p(maps, m2, zc) * subpacket_bytes + lane]
                                : 0u;
                            bd_w[m1] = clay_couple_one(c, a1, a2);
                        }
                    }
                }
                for (uint32_t r = 0u; r < q; ++r) {
                    uint8_t acc = 0u;
                    for (uint32_t m = 0u; m < k0; ++m) {
                        if (bd_w[m] != 0u && plan->h_sys[r][m] != 0u) {
                            acc = static_cast<uint8_t>(acc ^ gf_mul(plan->h_sys[r][m], bd_w[m]));
                        }
                    }
                    bp_vals[r * alpha + w] = acc;
                }
            }

            /* Uncouple ONLY dirty parity slots into out_parity_shards. */
            for (uint32_t p = 0u; p < q; ++p) {
                for (uint32_t z = 0u; z < alpha; ++z) {
                    if (par_dirty[p * alpha + z] == 0u) {
                        continue;
                    }
                    const uint32_t zd = plane_digit(plan, z, g_par);
                    uint8_t val = 0u;
                    if (p == zd) {
                        val = bp_vals[p * alpha + z];
                    } else {
                        const uint32_t zc = plane_replace_digit(plan, z, g_par, zd, p);
                        val = clay_couple_one(c, bp_vals[p * alpha + z], bp_vals[zd * alpha + zc]);
                    }
                    const uint32_t pslot = map_l2p(maps, k + p, z);
                    out_parity_shards[p][pslot * subpacket_bytes + lane] = val;
                }
            }
        }
    }

    if (out_stats != nullptr) {
        ClayUpdateStats st{};
        std::memset(&st, 0, sizeof(st));
        for (uint32_t p = 0u; p < q; ++p) {
            for (uint32_t z = 0u; z < alpha; ++z) {
                if (par_dirty[p * alpha + z] != 0u) {
                    ++st.affected_parity_subpackets;
                    ++st.affected_per_parity[p];
                }
            }
        }
        *out_stats = st;
    }
    return LYNX_SUCCESS;
}

/* ========================================================================== */
/* 5. Full-Stripe Verification & Bounded-Distance Silent-EC (2e + s <= R)     */
/* ========================================================================== */

LynxResult clay_verify(
    const ClayPlan*       plan,
    const uint8_t* const* all_shards,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    if (!plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (!all_shards || !workspace) {
        return LYNX_INVALID_ARGUMENT;
    }
    std::size_t shard_bytes = 0u;
    LynxResult rc = validate_subpacket_bytes(plan, subpacket_bytes, &shard_bytes);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    if (workspace_bytes < clay_workspace_bytes(plan, CLAY_OP_VERIFY)) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    const ClayGeometry& g = plan->geom;
    for (uint32_t i = 0u; i < g.n_real; ++i) {
        if (!all_shards[i]) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (ranges_overlap(all_shards[i], shard_bytes, workspace, workspace_bytes)) {
            return LYNX_OVERLAP;
        }
    }

    WorkspaceArena arena = make_arena(workspace, workspace_bytes);
    LayoutMaps maps{};
    rc = build_layout_maps(plan, arena, &maps);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    uint8_t* a_lane = arena_alloc_bytes(arena, static_cast<std::size_t>(g.n_mother) * g.alpha);
    if (!a_lane) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    for (std::size_t lane = 0u; lane < subpacket_bytes; ++lane) {
        std::memset(a_lane, 0, static_cast<std::size_t>(g.n_mother) * g.alpha);
        for (uint32_t ext = 0u; ext < g.n_real; ++ext) {
            const uint32_t m = clay_external_to_mother(g, ext);
            for (uint32_t z = 0u; z < g.alpha; ++z) {
                const uint32_t pslot = map_l2p(maps, ext, z);
                a_lane[m * g.alpha + z] = all_shards[ext][pslot * subpacket_bytes + lane];
            }
        }
        if (!verify_lane_all_planes(plan, a_lane)) {
            return LYNX_DATA_CORRUPTED;
        }
    }
    return LYNX_SUCCESS;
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

    /* Surviving node list (candidates for silent error support L). */
    uint32_t surv[kClayMaxMotherN];
    uint32_t n_surv = 0u;
    for (uint32_t i = 0u; i < n_r; ++i) {
        if (!is_erased_ext[i]) {
            surv[n_surv++] = i;
        }
    }

    /* Helper lambda-free lane loader into a_lane[n_m * alpha] with erased zeroed. */
    uint8_t* a_rx = arena_alloc_bytes(arena, static_cast<std::size_t>(n_m) * alpha);
    uint8_t* a_rec = arena_alloc_bytes(arena, static_cast<std::size_t>(n_m) * alpha);
    if (!a_rx || !a_rec) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    /* Profile-specific scratch allocations. */
    uint16_t* plane_order = nullptr;
    uint8_t*  b_lane = nullptr;
    uint8_t*  a_known = nullptr;
    uint8_t*  b_known = nullptr;
    uint8_t*  aug_buf = nullptr;
    uint8_t*  left_inv = nullptr;
    uint8_t*  left_null = nullptr;

    if (g.profile == LYNX_CLAY_SHARED16) {
        aug_buf   = arena_alloc_bytes(arena, 64u * 128u);
        left_inv  = arena_alloc_bytes(arena, 64u * 64u);
        left_null = arena_alloc_bytes(arena, 64u * 64u);
        if (!aug_buf || !left_inv || !left_null) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
    } else {
        plane_order = arena_alloc_u16(arena, alpha);
        b_lane      = arena_alloc_bytes(arena, static_cast<std::size_t>(n_m) * alpha);
        a_known     = arena_alloc_bytes(arena, static_cast<std::size_t>(n_m) * alpha);
        b_known     = arena_alloc_bytes(arena, static_cast<std::size_t>(n_m) * alpha);
        if (!plane_order || !b_lane || !a_known || !b_known) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
    }

    /* Witness lanes discovered during full-stripe verification (up to 4). */
    std::size_t witness_lanes[4];
    uint32_t num_witnesses = 0u;

    /* Fast path when s == 0: scan for first nonzero-syndrome lane. */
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

    /* Test admissible physical supports L (|L| = 0, 1, ..., max_e) in weight order. */
    uint32_t cand_u[kClayMaxR];
    uint8_t  u_erased_mother[kClayMaxMotherN];
    bool     u_erased_ext[kClayMaxMotherN];

    for (uint32_t e_sz = (num_erased == 0u ? 1u : 0u); e_sz <= max_e; ++e_sz) {
        /* Enumerate combinations of size e_sz from surv[0..n_surv-1] (e_sz in {0, 1, 2}). */
        uint32_t idx0_max = (e_sz >= 1u) ? n_surv : 1u;
        for (uint32_t i0 = 0u; i0 < idx0_max; ++i0) {
            uint32_t idx1_start = (e_sz == 2u) ? (i0 + 1u) : 0u;
            uint32_t idx1_end   = (e_sz == 2u) ? n_surv : 1u;
            for (uint32_t i1 = idx1_start; i1 < idx1_end; ++i1) {
                uint32_t u_cnt = 0u;
                std::memset(u_erased_mother, 0, sizeof(u_erased_mother));
                std::memset(u_erased_ext, 0, sizeof(u_erased_ext));
                for (uint32_t ei = 0u; ei < num_erased; ++ei) {
                    const uint32_t node = erased_nodes[ei];
                    cand_u[u_cnt++] = node;
                    u_erased_ext[node] = true;
                    u_erased_mother[clay_external_to_mother(g, node)] = 1u;
                }
                uint32_t err_cand[2] = {0u, 0u};
                if (e_sz >= 1u) {
                    const uint32_t node = surv[i0];
                    err_cand[0] = node;
                    cand_u[u_cnt++] = node;
                    u_erased_ext[node] = true;
                    u_erased_mother[clay_external_to_mother(g, node)] = 1u;
                }
                if (e_sz == 2u) {
                    const uint32_t node = surv[i1];
                    err_cand[1] = node;
                    cand_u[u_cnt++] = node;
                    u_erased_ext[node] = true;
                    u_erased_mother[clay_external_to_mother(g, node)] = 1u;
                }
                if (u_cnt == 0u || u_cnt > g.r) {
                    continue;
                }

                bool pre_ok = true;
                if (g.profile == LYNX_CLAY_SHARED16) {
                    pre_ok = build_shared16_left_inverse(
                        plan, cand_u, u_cnt, aug_buf, left_inv, left_null);
                } else {
                    build_clay100_score_order(plan, u_erased_mother, plane_order);
                }
                if (!pre_ok) {
                    continue;
                }

                /* Phase 1: Quick witness-lane filter across all known dirty lanes. */
                bool witness_ok = true;
                for (uint32_t wi = 0u; wi < num_witnesses && witness_ok; ++wi) {
                    const std::size_t wlane = witness_lanes[wi];
                    std::memset(a_rx, 0, static_cast<std::size_t>(n_m) * alpha);
                    for (uint32_t ext = 0u; ext < n_r; ++ext) {
                        if (u_erased_ext[ext]) {
                            continue;
                        }
                        const uint32_t m = clay_external_to_mother(g, ext);
                        for (uint32_t z = 0u; z < alpha; ++z) {
                            a_rx[m * alpha + z] = shards[ext][
                                map_l2p(maps, ext, z) * subpacket_bytes + wlane];
                        }
                    }
                    if (g.profile == LYNX_CLAY_SHARED16) {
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
                    } else {
                        std::memcpy(a_rec, a_rx, static_cast<std::size_t>(n_m) * alpha);
                        if (!clay100_mds_decode_lane(
                                plan, u_erased_mother, plane_order,
                                a_rec, b_lane, a_known, b_known, true)) {
                            witness_ok = false;
                        } else if (!verify_lane_all_planes(plan, a_rec)) {
                            witness_ok = false;
                        }
                    }
                }
                if (!witness_ok) {
                    continue;
                }

                /* Phase 2: Full-stripe atomic Verify BEFORE committing a single byte! */
                bool full_ok = true;
                bool err_changed[2] = {false, false};
                std::size_t fail_lane = 0u;

                for (std::size_t lane = 0u; lane < subpacket_bytes; ++lane) {
                    std::memset(a_rx, 0, static_cast<std::size_t>(n_m) * alpha);
                    for (uint32_t ext = 0u; ext < n_r; ++ext) {
                        if (u_erased_ext[ext]) {
                            continue;
                        }
                        const uint32_t m = clay_external_to_mother(g, ext);
                        for (uint32_t z = 0u; z < alpha; ++z) {
                            a_rx[m * alpha + z] = shards[ext][
                                map_l2p(maps, ext, z) * subpacket_bytes + lane];
                        }
                    }
                    if (g.profile == LYNX_CLAY_SHARED16) {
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
                    } else {
                        std::memcpy(a_rec, a_rx, static_cast<std::size_t>(n_m) * alpha);
                        if (!clay100_mds_decode_lane(
                                plan, u_erased_mother, plane_order,
                                a_rec, b_lane, a_known, b_known, true) ||
                            !verify_lane_all_planes(plan, a_rec)) {
                            full_ok = false;
                            fail_lane = lane;
                            break;
                        }
                    }

                    /* Track which candidate error nodes actually changed vs received bytes. */
                    for (uint32_t ei = 0u; ei < e_sz; ++ei) {
                        if (err_changed[ei]) {
                            continue;
                        }
                        const uint32_t en = err_cand[ei];
                        const uint32_t m = clay_external_to_mother(g, en);
                        for (uint32_t z = 0u; z < alpha; ++z) {
                            const uint8_t orig = shards[en][
                                map_l2p(maps, en, z) * subpacket_bytes + lane];
                            if (a_rec[m * alpha + z] != orig) {
                                err_changed[ei] = true;
                                break;
                            }
                        }
                    }
                }

                if (!full_ok) {
                    /* Record newly discovered dirty lane to accelerate higher-weight search. */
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

                /* Phase 3: Full stripe 100% verified! Atomically commit U to caller shards. */
                for (std::size_t lane = 0u; lane < subpacket_bytes; ++lane) {
                    std::memset(a_rx, 0, static_cast<std::size_t>(n_m) * alpha);
                    for (uint32_t ext = 0u; ext < n_r; ++ext) {
                        if (u_erased_ext[ext]) {
                            continue;
                        }
                        const uint32_t m = clay_external_to_mother(g, ext);
                        for (uint32_t z = 0u; z < alpha; ++z) {
                            a_rx[m * alpha + z] = shards[ext][
                                map_l2p(maps, ext, z) * subpacket_bytes + lane];
                        }
                    }
                    if (g.profile == LYNX_CLAY_SHARED16) {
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
                    } else {
                        std::memcpy(a_rec, a_rx, static_cast<std::size_t>(n_m) * alpha);
                        (void)clay100_mds_decode_lane(
                            plan, u_erased_mother, plane_order,
                            a_rec, b_lane, a_known, b_known, false);
                        for (uint32_t ui = 0u; ui < u_cnt; ++ui) {
                            const uint32_t ext = cand_u[ui];
                            const uint32_t m = clay_external_to_mother(g, ext);
                            for (uint32_t z = 0u; z < alpha; ++z) {
                                const uint32_t pslot = map_l2p(maps, ext, z);
                                shards[ext][pslot * subpacket_bytes + lane] = a_rec[m * alpha + z];
                            }
                        }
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

/* ========================================================================== */
/* 6. SHARED16 64x64 GF(256) MDS Minor Verification Helper                    */
/* ========================================================================== */

LynxResult clay_shared16_check_minor(
    uint32_t       k,
    uint8_t        coupling_c,
    bool           data_only,
    bool           use_norm_cauchy,
    const uint32_t erased[4],
    bool*          out_nonsingular) noexcept {
    if (!out_nonsingular || !erased) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (k != 6u && k != 10u && k != 12u && k != 16u && k != 20u) {
        return LYNX_INVALID_GEOMETRY;
    }
    const uint32_t n_real = k + 4u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (erased[i] >= n_real) {
            return LYNX_INVALID_ARGUMENT;
        }
        for (uint32_t j = 0u; j < i; ++j) {
            if (erased[i] == erased[j]) {
                return LYNX_DUPLICATE;
            }
        }
    }

    const uint32_t t = (k + 7u) / 4u;
    const uint32_t n_mother = 4u * t;
    const uint32_t k0 = n_mother - 4u;

    uint8_t h_sc[4][kClayMaxMotherN];
    std::memset(h_sc, 0, sizeof(h_sc));
    if (!use_norm_cauchy) {
        for (uint32_t r = 0u; r < 4u; ++r) {
            for (uint32_t i = 0u; i < n_mother; ++i) {
                h_sc[r][i] = gf_pow(static_cast<uint8_t>(i), r);
            }
        }
    } else {
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint8_t xr = static_cast<uint8_t>(k0 + r);
            for (uint32_t j = 0u; j < k0; ++j) {
                const uint8_t yj  = static_cast<uint8_t>(j);
                const uint8_t num = gf_mul(xr, static_cast<uint8_t>(k0 ^ yj));
                const uint8_t den = gf_mul(static_cast<uint8_t>(k0),
                                           static_cast<uint8_t>(xr ^ yj));
                h_sc[r][j] = gf_mul(num, gf_inv(den));
            }
            h_sc[r][k0 + r] = 1u;
        }
    }

    uint8_t mat[64][64];
    uint8_t blk[64][16];
    for (uint32_t ei = 0u; ei < 4u; ++ei) {
        build_shared16_node_block_raw(k, coupling_c, data_only, h_sc, erased[ei], blk);
        for (uint32_t r = 0u; r < 64u; ++r) {
            std::memcpy(&mat[r][ei * 16u], blk[r], 16u);
        }
    }

    /* Fast in-place Gaussian elimination rank check over GF(256). */
    for (uint32_t col = 0u; col < 64u; ++col) {
        uint32_t piv = 64u;
        for (uint32_t r = col; r < 64u; ++r) {
            if (mat[r][col] != 0u) {
                piv = r;
                break;
            }
        }
        if (piv == 64u) {
            *out_nonsingular = false;
            return LYNX_SUCCESS;
        }
        if (piv != col) {
            for (uint32_t j = col; j < 64u; ++j) {
                const uint8_t tmp = mat[col][j];
                mat[col][j] = mat[piv][j];
                mat[piv][j] = tmp;
            }
        }
        const uint8_t pv = mat[col][col];
        if (pv != 1u) {
            const uint8_t inv_p = gf_inv(pv);
            for (uint32_t j = col; j < 64u; ++j) {
                mat[col][j] = gf_mul(mat[col][j], inv_p);
            }
        }
        for (uint32_t r = col + 1u; r < 64u; ++r) {
            const uint8_t f = mat[r][col];
            if (f != 0u) {
                for (uint32_t j = col; j < 64u; ++j) {
                    mat[r][j] = static_cast<uint8_t>(mat[r][j] ^ gf_mul(f, mat[col][j]));
                }
            }
        }
    }

    *out_nonsingular = true;
    return LYNX_SUCCESS;
}

} // namespace lynx_clay
