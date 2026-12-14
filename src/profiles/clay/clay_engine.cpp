/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_engine.cpp — High-Performance 7-ISA SIMD + A2 Coalescer + A3 VTC
 * Engine for Clay Standard (Profile 100) and Clay SHARED16 (Profile 101).
 *
 * Strictly BASELINE ISA (#define LYNX_ENFORCE_BASELINE_TU 1): all hot data
 * plane arithmetic dispatches through frozen A1 `KernelTable` and 7-ISA
 * `ClayKernelTable`. Zero hidden heap allocations, zero lambdas, zero
 * templates, zero .init_array, zero COMDAT / WEAK FUNC symbols.
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "profiles/clay/clay_engine.hpp"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace lynx_clay {
namespace {

constexpr std::size_t kRepairStripBytes = 4096u;
constexpr std::size_t kVerifyStripBytes = 4096u;
constexpr std::size_t kShared16DecStrip = 1024u;

/* ========================================================================== */
/* Compile-Time Exact AES GF(2^8) (0x11B, generator 0x03) Tables (.rodata)    */
/* ========================================================================== */

struct EngineGf256Tables {
    uint8_t exp[512];
    uint8_t log[256];
    uint8_t inv[256];
};

consteval uint8_t eng_gf_mul_ct(uint8_t a, uint8_t b) noexcept {
    uint8_t res = 0u;
    for (uint32_t bit = 0u; bit < 8u; ++bit) {
        if ((b & 1u) != 0u) {
            res = static_cast<uint8_t>(res ^ a);
        }
        const uint8_t hi = static_cast<uint8_t>(a & 0x80u);
        a = static_cast<uint8_t>(a << 1u);
        if (hi != 0u) {
            a = static_cast<uint8_t>(a ^ 0x1Bu);
        }
        b = static_cast<uint8_t>(b >> 1u);
    }
    return res;
}

consteval EngineGf256Tables make_eng_gf256_tables() noexcept {
    EngineGf256Tables t{};
    uint8_t cur = 1u;
    for (uint32_t i = 0u; i < 255u; ++i) {
        t.exp[i]        = cur;
        t.exp[i + 255u] = cur;
        t.log[cur]      = static_cast<uint8_t>(i);
        cur = eng_gf_mul_ct(cur, 0x03u);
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

constexpr EngineGf256Tables kGf = make_eng_gf256_tables();

uint8_t gf_mul(uint8_t a, uint8_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    return kGf.exp[static_cast<uint32_t>(kGf.log[a]) + static_cast<uint32_t>(kGf.log[b])];
}

uint8_t gf_inv(uint8_t a) noexcept {
    return kGf.inv[a];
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

/* ========================================================================== */
/* Checked Arithmetic, Span Overlap & 64B-Aligned Bump Arena Helpers          */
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

std::size_t align64_checked(std::size_t x) noexcept {
    if (x > SIZE_MAX - 63u) {
        return SIZE_MAX;
    }
    return (x + 63u) & ~static_cast<std::size_t>(63u);
}

struct AddrSpan {
    std::uintptr_t lo;
    std::uintptr_t hi;
};

bool make_span(const void* ptr, std::size_t len, AddrSpan* out) noexcept {
    if (len == 0u) {
        out->lo = 0u;
        out->hi = 0u;
        return true;
    }
    if (ptr == nullptr) {
        return false;
    }
    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(ptr);
    if (base > UINTPTR_MAX - len) {
        return false;
    }
    out->lo = base;
    out->hi = base + len;
    return true;
}

bool spans_overlap(const AddrSpan& a, const AddrSpan& b) noexcept {
    if (a.lo == a.hi || b.lo == b.hi) {
        return false;
    }
    return (a.lo < b.hi) && (b.lo < a.hi);
}

bool make_array_span(
    const void* ptr,
    std::size_t count,
    std::size_t elem_sz,
    AddrSpan*   out) noexcept {
    if (count == 0u) {
        out->lo = 0u;
        out->hi = 0u;
        return true;
    }
    std::size_t bytes = 0u;
    if (!checked_mul_sz(count, elem_sz, &bytes)) {
        return false;
    }
    return make_span(ptr, bytes, out);
}

std::size_t sum_checked_parts(const std::size_t* parts, std::size_t count) noexcept {
    std::size_t total = 0u;
    for (std::size_t i = 0u; i < count; ++i) {
        if (parts[i] == SIZE_MAX || !checked_add_sz(total, parts[i], &total)) {
            return 0u;
        }
    }
    return total;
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
    const std::size_t aligned_off = align64_checked(a.off);
    if (aligned_off == SIZE_MAX || aligned_off > a.cap || bytes > a.cap - aligned_off) {
        return nullptr;
    }
    uint8_t* ptr = a.base + aligned_off;
    a.off = aligned_off + bytes;
    return ptr;
}

/*
 * C++20 P0593R6 / P2590R2 implicit-lifetime array starters for bump-arena reuse.
 * Using zero-init + std::memmove(raw, raw, bytes) explicitly begins the C++20
 * object lifetime of trivial implicit-lifetime arrays without triggering
 * libstdc++ <new> inline operator new[] COMDAT/WEAK FUNC symbols at GCC -O0.
 */
uint16_t* arena_alloc_u16(WorkspaceArena& a, std::size_t count) noexcept {
    if (count == 0u) {
        return nullptr;
    }
    std::size_t bytes = 0u;
    if (!checked_mul_sz(count, sizeof(uint16_t), &bytes)) {
        return nullptr;
    }
    uint8_t* raw = arena_alloc_bytes(a, bytes);
    if (!raw) {
        return nullptr;
    }
    std::memset(raw, 0, bytes);
    return static_cast<uint16_t*>(std::memmove(raw, raw, bytes));
}

ClaySlotRun* arena_alloc_slot_runs(WorkspaceArena& a, std::size_t count) noexcept {
    if (count == 0u) {
        return nullptr;
    }
    std::size_t bytes = 0u;
    if (!checked_mul_sz(count, sizeof(ClaySlotRun), &bytes)) {
        return nullptr;
    }
    uint8_t* raw = arena_alloc_bytes(a, bytes);
    if (!raw) {
        return nullptr;
    }
    std::memset(raw, 0, bytes);
    return static_cast<ClaySlotRun*>(std::memmove(raw, raw, bytes));
}

lynx_range_t* arena_alloc_ranges(WorkspaceArena& a, std::size_t count) noexcept {
    if (count == 0u) {
        return nullptr;
    }
    std::size_t bytes = 0u;
    if (!checked_mul_sz(count, sizeof(lynx_range_t), &bytes)) {
        return nullptr;
    }
    uint8_t* raw = arena_alloc_bytes(a, bytes);
    if (!raw) {
        return nullptr;
    }
    std::memset(raw, 0, bytes);
    return static_cast<lynx_range_t*>(std::memmove(raw, raw, bytes));
}

lynx_ro_t* arena_alloc_ro_slices(WorkspaceArena& a, std::size_t count) noexcept {
    if (count == 0u) {
        return nullptr;
    }
    std::size_t bytes = 0u;
    if (!checked_mul_sz(count, sizeof(lynx_ro_t), &bytes)) {
        return nullptr;
    }
    uint8_t* raw = arena_alloc_bytes(a, bytes);
    if (!raw) {
        return nullptr;
    }
    std::memset(raw, 0, bytes);
    return static_cast<lynx_ro_t*>(std::memmove(raw, raw, bytes));
}

const uint8_t** arena_alloc_u8_ptrs(WorkspaceArena& a, std::size_t count) noexcept {
    if (count == 0u) {
        return nullptr;
    }
    std::size_t bytes = 0u;
    if (!checked_mul_sz(count, sizeof(const uint8_t*), &bytes)) {
        return nullptr;
    }
    uint8_t* raw = arena_alloc_bytes(a, bytes);
    if (!raw) {
        return nullptr;
    }
    std::memset(raw, 0, bytes);
    const uint8_t** ptrs = static_cast<const uint8_t**>(std::memmove(raw, raw, bytes));
    for (std::size_t i = 0u; i < count; ++i) {
        ptrs[i] = nullptr;
    }
    return ptrs;
}

void arena_remaining(WorkspaceArena& a, void** out_ptr, std::size_t* out_bytes) noexcept {
    if (!a.base) {
        *out_ptr   = nullptr;
        *out_bytes = 0u;
        return;
    }
    const std::size_t aligned_off = align64_checked(a.off);
    if (aligned_off == SIZE_MAX || aligned_off >= a.cap) {
        *out_ptr   = nullptr;
        *out_bytes = 0u;
        return;
    }
    *out_ptr   = a.base + aligned_off;
    *out_bytes = a.cap - aligned_off;
}

/* ========================================================================== */
/* Geometry, Layout Maps & Plan Validation Helpers                            */
/* ========================================================================== */

bool layout_is_node_dependent(LynxLayout lay) noexcept {
    return (lay == LYNX_HELPER_MINIMAX) || (lay == LYNX_SHARED_ROTATE);
}

uint32_t choose_strip_bytes(uint32_t alpha) noexcept {
    if (alpha <= 16u) {
        return 2048u;
    }
    if (alpha <= 64u) {
        return 512u;
    }
    if (alpha <= 256u) {
        return 128u;
    }
    return 64u;
}

bool engine_plan_is_valid(const ClayEnginePlan* plan) noexcept {
    if (!plan || plan->magic != kClayEngineMagic || plan->base.magic != kClayPlanMagic) {
        return false;
    }
    const ClayGeometry& g = plan->base.geom;
    if (g.profile != LYNX_PROFILE_CLAY_STANDARD && g.profile != LYNX_CLAY_SHARED16) {
        return false;
    }
    if (g.r < 2u || g.r > kClayMaxR ||
        g.t < 2u || g.t > kClayMaxT ||
        g.k == 0u || g.k > g.k0 ||
        g.k0 != g.r * (g.t - 1u) ||
        g.n_mother != g.r * g.t ||
        g.k0 + g.r != g.n_mother ||
        g.n_mother > kClayMaxMotherN ||
        g.n_real != g.k + g.r ||
        g.n_real > kClayMaxMotherN ||
        g.t != (g.k + 2u * g.r - 1u) / g.r ||
        g.l != 0u) {
        return false;
    }
    if (g.profile == LYNX_PROFILE_CLAY_STANDARD) {
        if (g.coupling_c != kClayStandardC) {
            return false;
        }
        uint32_t stride = 1u;
        for (uint32_t grp = 0u; grp < g.t; ++grp) {
            if (plan->base.dim_stride[grp] != stride) {
                return false;
            }
            if (stride > kClayMaxAlpha / g.r) {
                return false;
            }
            stride *= g.r;
        }
        if (g.alpha != stride || g.alpha > kClayMaxAlpha) {
            return false;
        }
    } else {
        if (g.r != 4u || g.alpha != kShared16Alpha || g.coupling_c != kClayShared16C) {
            return false;
        }
        for (uint32_t grp = 0u; grp < g.t; ++grp) {
            const uint32_t expected_stride = ((grp & 1u) == 0u) ? 1u : 4u;
            if (plan->base.dim_stride[grp] != expected_stride) {
                return false;
            }
        }
    }
    if (g.shard_bytes != 0u) {
        if (g.subpacket_bytes == 0u ||
            (g.shard_bytes % static_cast<uint64_t>(g.alpha)) != 0u ||
            (g.shard_bytes / static_cast<uint64_t>(g.alpha)) != g.subpacket_bytes) {
            return false;
        }
    }
    if (plan->strip_bytes != choose_strip_bytes(g.alpha)) {
        return false;
    }
    if (plan->isa == LYNX_ISA_AUTO) {
        return false;
    }
    const lynx_internal::KernelTable* expected_kt  = lynx_internal::kernel_table_for_isa(plan->isa);
    const ClayKernelTable*            expected_ckt = clay_kernel_table_for_isa(plan->isa);
    if (!expected_kt || !expected_ckt || plan->kt != expected_kt || plan->ckt != expected_ckt) {
        return false;
    }
    if (!plan->kt->xor_acc || !plan->kt->gf8_mul || !plan->kt->gf8_muladd ||
        !plan->kt->gf8_muladd_2way || !plan->kt->gf8_muladd_4way || !plan->kt->gf8_matvec ||
        !plan->ckt->couple_pair || !plan->ckt->couple_one || !plan->ckt->lincomb2) {
        return false;
    }
    return true;
}

LynxResult validate_subpacket_bytes(
    const ClayGeometry& g,
    std::size_t         subpacket_bytes,
    std::size_t*        out_shard_bytes) noexcept {
    if (subpacket_bytes == 0u) {
        return LYNX_INVALID_SIZE;
    }
    if (g.shard_bytes != 0u &&
        static_cast<uint64_t>(subpacket_bytes) != g.subpacket_bytes) {
        return LYNX_INVALID_SIZE;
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

std::size_t layout_map_bytes(const ClayGeometry& g) noexcept {
    const std::size_t num_maps = layout_is_node_dependent(g.layout)
                                     ? static_cast<std::size_t>(g.n_real)
                                     : 1u;
    std::size_t slots = 0u;
    std::size_t bytes = 0u;
    if (!checked_mul_sz(num_maps, static_cast<std::size_t>(g.alpha), &slots) ||
        !checked_mul_sz(slots, sizeof(uint16_t), &bytes)) {
        return SIZE_MAX;
    }
    return align64_checked(bytes);
}

LynxResult build_layout_maps(
    const ClayGeometry& g,
    WorkspaceArena&     arena,
    LayoutMaps*         out_maps) noexcept {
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

uint32_t plane_digit(const ClayPlan& plan, uint32_t z, uint32_t g) noexcept {
    return (z / plan.dim_stride[g]) % plan.geom.r;
}

uint32_t plane_replace_digit(
    const ClayPlan& plan,
    uint32_t        z,
    uint32_t        g,
    uint32_t        old_d,
    uint32_t        new_d) noexcept {
    const uint32_t s = plan.dim_stride[g];
    return z - old_d * s + new_d * s;
}

void build_single_repair_logical_mask(
    const ClayPlan& plan,
    uint32_t        failed_node,
    uint32_t        helper_node,
    uint8_t*        out_logical_mask) noexcept {
    const ClayGeometry& g = plan.geom;
    std::memset(out_logical_mask, 0, g.alpha);
    if (helper_node == failed_node) {
        return;
    }
    const uint32_t q  = g.r;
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

    for (uint32_t z = 0u; z < g.alpha; ++z) {
        if (plane_digit(plan, z, gf) == uf) {
            out_logical_mask[z] = 1u;
        }
    }
}

std::size_t max_raw_repair_ranges(const ClayGeometry& g) noexcept {
    if (g.profile == LYNX_CLAY_SHARED16) {
        const std::size_t per_h = 16u;
        return static_cast<std::size_t>(g.n_real) * per_h;
    }
    const std::size_t per_h = static_cast<std::size_t>(g.alpha / g.r);
    const std::size_t n_h   = static_cast<std::size_t>(g.n_real);
    return (per_h > 0u) ? (n_h * per_h) : n_h;
}

void build_mother_to_ext(const ClayGeometry& g, uint32_t out_map[kClayMaxMotherN]) noexcept {
    for (uint32_t m = 0u; m < g.n_mother; ++m) {
        if (m < g.k) {
            out_map[m] = m;
        } else if (m >= g.k0) {
            out_map[m] = g.k + (m - g.k0);
        } else {
            out_map[m] = UINT32_MAX;
        }
    }
}

/* ========================================================================== */
/* SHARED16 64 x 16|E| Left-Inverse Builder & Clay 100 Score Order            */
/* ========================================================================== */

void build_shared16_node_block_raw(
    uint32_t      k,
    uint8_t       coupling_c,
    const uint8_t v_raw[4][kClayMaxMotherN],
    uint32_t      ext_node,
    uint8_t       out_block[64][16]) noexcept {
    std::memset(out_block, 0, 64u * 16u);
    const uint32_t t  = (k + 7u) / 4u;
    const uint32_t k0 = 4u * (t - 1u);
    const uint32_t m_idx = (ext_node < k) ? ext_node : (k0 + (ext_node - k));
    const uint32_t g  = m_idx >> 2u;
    const uint32_t u  = m_idx & 3u;
    const uint32_t d  = g & 1u;
    const uint32_t sh = 2u * d;
    const uint8_t  c1 = static_cast<uint8_t>(1u ^ coupling_c);

    for (uint32_t z = 0u; z < 16u; ++z) {
        const uint32_t zd = (z >> sh) & 3u;
        if (u == zd) {
            for (uint32_t r = 0u; r < 4u; ++r) {
                out_block[4u * z + r][z] = static_cast<uint8_t>(
                    out_block[4u * z + r][z] ^ v_raw[r][m_idx]);
            }
        } else {
            const uint32_t zc     = (z & ~(3u << sh)) | (u << sh);
            const uint32_t m_comp = (g << 2u) | zd;
            for (uint32_t r = 0u; r < 4u; ++r) {
                out_block[4u * z + r][z] = static_cast<uint8_t>(
                    out_block[4u * z + r][z] ^ gf_mul(c1, v_raw[r][m_idx]));
                out_block[4u * zc + r][z] = static_cast<uint8_t>(
                    out_block[4u * zc + r][z] ^ gf_mul(coupling_c, v_raw[r][m_comp]));
            }
        }
    }
}

bool build_shared16_left_inverse(
    const ClayPlan& plan,
    const uint32_t* nodes,
    uint32_t        num_nodes,
    uint8_t*        aug_buf,       /* 64 * 128 bytes */
    uint8_t*        out_left_inv) noexcept {
    if (num_nodes == 0u || num_nodes > 4u) {
        return false;
    }
    const uint32_t k_cols = 16u * num_nodes;
    const uint32_t stride = k_cols + 64u;
    std::memset(aug_buf, 0, 64u * static_cast<std::size_t>(stride));

    uint8_t blk[64][16];
    for (uint32_t ni = 0u; ni < num_nodes; ++ni) {
        build_shared16_node_block_raw(
            plan.geom.k, plan.geom.coupling_c, plan.v_raw, nodes[ni], blk);
        for (uint32_t r = 0u; r < 64u; ++r) {
            std::memcpy(aug_buf + r * stride + ni * 16u, blk[r], 16u);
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

    for (uint32_t r = 0u; r < k_cols; ++r) {
        std::memcpy(out_left_inv + r * 64u, aug_buf + r * stride + k_cols, 64u);
    }
    return true;
}

void build_clay100_score_order(
    const ClayPlan& plan,
    const uint8_t   is_erased_mother[kClayMaxMotherN],
    uint16_t*       out_order) noexcept {
    const ClayGeometry& geom = plan.geom;
    const uint32_t q     = geom.r;
    const uint32_t alpha = geom.alpha;
    const uint32_t n_m   = geom.n_mother;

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

/* Pure-boolean dry run guaranteeing Clay 100 MDS solvability BEFORE touching outputs. */
bool clay100_dry_run_solvable(
    const ClayPlan& plan,
    const uint8_t   is_erased_mother[kClayMaxMotherN],
    const uint8_t   erased_slot[kClayMaxMotherN],
    uint32_t        num_erased,
    const uint16_t* plane_order,
    uint8_t*        a_erased_known, /* [num_erased * alpha] */
    uint8_t*        b_erased_known) /* [num_erased * alpha] */ noexcept {
    const ClayGeometry& geom = plan.geom;
    const uint32_t q     = geom.r;
    const uint32_t t     = geom.t;
    const uint32_t alpha = geom.alpha;
    const uint32_t n_m   = geom.n_mother;
    const uint32_t k0    = geom.k0;

    std::memset(a_erased_known, 0, static_cast<std::size_t>(num_erased) * alpha);
    std::memset(b_erased_known, 0, static_cast<std::size_t>(num_erased) * alpha);

    for (uint32_t pi = 0u; pi < alpha; ++pi) {
        const uint32_t z = static_cast<uint32_t>(plane_order[pi]);
        uint8_t b_known_cur[kClayMaxMotherN];
        std::memset(b_known_cur, 0, n_m);

        for (uint32_t grp = 0u; grp < t; ++grp) {
            const uint32_t zd = plane_digit(plan, z, grp);
            for (uint32_t j = 0u; j < q; ++j) {
                const uint32_t m = grp * q + j;
                const bool m_ak = !is_erased_mother[m] ||
                    (a_erased_known[static_cast<std::size_t>(erased_slot[m]) * alpha + z] != 0u);
                if (j == zd) {
                    if (m_ak) {
                        b_known_cur[m] = 1u;
                    }
                } else {
                    const uint32_t zc = plane_replace_digit(plan, z, grp, zd, j);
                    const uint32_t mc = grp * q + zd;
                    const bool mc_ak = !is_erased_mother[mc] ||
                        (a_erased_known[static_cast<std::size_t>(erased_slot[mc]) * alpha + zc] != 0u);
                    if (m_ak && mc_ak) {
                        b_known_cur[m] = 1u;
                    }
                }
            }
        }

        uint32_t u_data[kClayMaxR];
        uint32_t u_par[kClayMaxR];
        uint32_t n_ud = 0u;
        uint32_t n_up = 0u;
        bool par_erased[kClayMaxR] = {false, false, false, false};

        for (uint32_t m = 0u; m < n_m; ++m) {
            if (b_known_cur[m] == 0u) {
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
            uint8_t inv[kClayMaxR * kClayMaxR]{};
            for (uint32_t ri = 0u; ri < n_ud; ++ri) {
                for (uint32_t ci = 0u; ci < n_ud; ++ci) {
                    mat[ri * n_ud + ci] = plan.h_sys[surv_rows[ri]][u_data[ci]];
                }
            }
            if (!gf_invert_small(n_ud, mat, inv)) {
                return false;
            }
        }

        const uint32_t total_u = n_ud + n_up;
        for (uint32_t ui = 0u; ui < total_u; ++ui) {
            const uint32_t m   = (ui < n_ud) ? u_data[ui] : u_par[ui - n_ud];
            const uint32_t grp = m / q;
            const uint32_t j   = m % q;
            const uint32_t zd  = plane_digit(plan, z, grp);
            if (j == zd) {
                if (is_erased_mother[m]) {
                    a_erased_known[static_cast<std::size_t>(erased_slot[m]) * alpha + z] = 1u;
                }
            } else {
                const uint32_t zc = plane_replace_digit(plan, z, grp, zd, j);
                const uint32_t mc = grp * q + zd;
                const bool mc_ak = !is_erased_mother[mc] ||
                    (a_erased_known[static_cast<std::size_t>(erased_slot[mc]) * alpha + zc] != 0u);
                if (mc_ak) {
                    if (is_erased_mother[m]) {
                        a_erased_known[static_cast<std::size_t>(erased_slot[m]) * alpha + z] = 1u;
                    }
                } else if (is_erased_mother[mc] &&
                           b_erased_known[static_cast<std::size_t>(erased_slot[mc]) * alpha + zc] != 0u) {
                    if (is_erased_mother[m]) {
                        a_erased_known[static_cast<std::size_t>(erased_slot[m]) * alpha + z] = 1u;
                    }
                    a_erased_known[static_cast<std::size_t>(erased_slot[mc]) * alpha + zc] = 1u;
                } else if (is_erased_mother[m]) {
                    b_erased_known[static_cast<std::size_t>(erased_slot[m]) * alpha + z] = 1u;
                }
            }
        }
    }

    for (uint32_t ei = 0u; ei < num_erased; ++ei) {
        for (uint32_t z = 0u; z < alpha; ++z) {
            if (a_erased_known[static_cast<std::size_t>(ei) * alpha + z] == 0u) {
                return false;
            }
        }
    }
    return true;
}

/* Fast baseline zero-check (0 SIMD). */
bool buffer_is_all_zero(const uint8_t* ptr, std::size_t bytes) noexcept {
    std::size_t i = 0u;
    uint64_t acc = 0u;
    for (; i + 8u <= bytes; i += 8u) {
        uint64_t v = 0u;
        std::memcpy(&v, ptr + i, sizeof(v));
        acc |= v;
    }
    if (acc != 0u) {
        return false;
    }
    uint8_t tail = 0u;
    for (; i < bytes; ++i) {
        tail = static_cast<uint8_t>(tail | ptr[i]);
    }
    return tail == 0u;
}

/* Multi-way SIMD GF(2^8) muladd dispatch into `dst` for up to 4 active (ptr, coeff) terms. */
void simd_accum_up_to_4(
    const lynx_internal::KernelTable* kt,
    uint8_t*                          dst,
    const uint8_t* const              ptrs[4],
    const uint8_t                     coeffs[4],
    uint32_t                          count,
    std::size_t                       len) noexcept {
    if (count == 4u) {
        kt->gf8_muladd_4way(
            dst,
            ptrs[0], coeffs[0],
            ptrs[1], coeffs[1],
            ptrs[2], coeffs[2],
            ptrs[3], coeffs[3],
            len);
    } else if (count == 3u) {
        kt->gf8_muladd_2way(dst, ptrs[0], coeffs[0], ptrs[1], coeffs[1], len);
        if (coeffs[2] == 1u) {
            kt->xor_acc(dst, ptrs[2], len);
        } else {
            kt->gf8_muladd(dst, ptrs[2], coeffs[2], len);
        }
    } else if (count == 2u) {
        kt->gf8_muladd_2way(dst, ptrs[0], coeffs[0], ptrs[1], coeffs[1], len);
    } else if (count == 1u) {
        if (coeffs[0] == 1u) {
            kt->xor_acc(dst, ptrs[0], len);
        } else {
            kt->gf8_muladd(dst, ptrs[0], coeffs[0], len);
        }
    }
}

/* ========================================================================== */
/* Shared Single-Node Repair Core (Per-Subpacket or Whole-Shard Inputs)       */
/* ========================================================================== */

/*
 * Non-inlined stack-local preflight for per-subpacket helper pointers so
 * repair_single_core validates ALL requested helpers BEFORE writing a single
 * byte of caller workspace (0 workspace corruption on LYNX_OVERLAP / NEED_MORE_DATA).
 */
LYNX_NOINLINE LynxResult preflight_repair_single_subpackets(
    const ClayEnginePlan* plan,
    uint32_t              failed_node,
    const uint8_t* const* helper_subpackets,
    std::size_t           subpacket_bytes,
    const AddrSpan&       out_span,
    const AddrSpan&       ws_span) noexcept {
    const ClayGeometry& g = plan->base.geom;
    const uint32_t alpha  = g.alpha;
    const bool per_node   = layout_is_node_dependent(g.layout);

    uint8_t  lmask_tmp[kClayMaxAlpha];
    uint16_t l2p_tmp[kClayMaxAlpha];
    if (!per_node) {
        const LynxResult rc = clay_layout_logical_to_phys(g, 0u, l2p_tmp, alpha);
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
    }

    for (uint32_t h = 0u; h < g.n_real; ++h) {
        if (h == failed_node) {
            continue;
        }
        if (per_node) {
            const LynxResult rc = clay_layout_logical_to_phys(g, h, l2p_tmp, alpha);
            if (rc != LYNX_SUCCESS) {
                return rc;
            }
        }
        build_single_repair_logical_mask(plan->base, failed_node, h, lmask_tmp);
        for (uint32_t z = 0u; z < alpha; ++z) {
            if (lmask_tmp[z] == 0u) {
                continue;
            }
            const uint32_t pslot = static_cast<uint32_t>(l2p_tmp[z]);
            const uint8_t* ptr   = helper_subpackets[
                static_cast<std::size_t>(h) * alpha + pslot];
            if (!ptr) {
                return LYNX_NEED_MORE_DATA;
            }
            AddrSpan h_span{};
            if (!make_span(ptr, subpacket_bytes, &h_span)) {
                return LYNX_OVERFLOW;
            }
            if (spans_overlap(h_span, out_span) || spans_overlap(h_span, ws_span)) {
                return LYNX_OVERLAP;
            }
        }
    }
    return LYNX_SUCCESS;
}

/*
 * Non-inlined stack-local exact-mask validator for single-node coalesced repair
 * (enforces exact 1:1 coverage of the required physical subpacket mask: rejects
 * duplicate slots and surplus/unrequested slots with LYNX_BAD_SLICE, and missing
 * required slots with LYNX_NEED_MORE_DATA, BEFORE writing caller workspace).
 */
LYNX_NOINLINE LynxResult validate_single_repair_exact_ranges(
    const ClayEnginePlan* plan,
    uint32_t              failed_node,
    const lynx_range_t*   exact,
    std::size_t           exact_count,
    std::size_t           subpacket_bytes) noexcept {
    const ClayGeometry& g = plan->base.geom;
    const uint32_t alpha  = g.alpha;
    const bool per_node   = layout_is_node_dependent(g.layout);

    uint8_t  lmask_tmp[kClayMaxAlpha];
    uint8_t  req_pmask[kClayMaxAlpha];
    uint8_t  got_pmask[kClayMaxAlpha];
    uint16_t l2p_tmp[kClayMaxAlpha];
    if (!per_node) {
        const LynxResult rc = clay_layout_logical_to_phys(g, 0u, l2p_tmp, alpha);
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
    }

    for (uint32_t h = 0u; h < g.n_real; ++h) {
        if (h == failed_node) {
            continue;
        }
        if (per_node) {
            const LynxResult rc = clay_layout_logical_to_phys(g, h, l2p_tmp, alpha);
            if (rc != LYNX_SUCCESS) {
                return rc;
            }
        }
        build_single_repair_logical_mask(plan->base, failed_node, h, lmask_tmp);
        std::memset(req_pmask, 0, alpha);
        std::memset(got_pmask, 0, alpha);
        for (uint32_t z = 0u; z < alpha; ++z) {
            if (lmask_tmp[z] != 0u) {
                req_pmask[l2p_tmp[z]] = 1u;
            }
        }

        for (std::size_t s = 0u; s < exact_count; ++s) {
            if (exact[s].node != h) {
                continue;
            }
            const uint32_t first_slot = static_cast<uint32_t>(
                exact[s].off / static_cast<uint64_t>(subpacket_bytes));
            const uint32_t slot_cnt = static_cast<uint32_t>(
                exact[s].len / static_cast<uint64_t>(subpacket_bytes));
            for (uint32_t u = 0u; u < slot_cnt; ++u) {
                const uint32_t pslot = first_slot + u;
                if (pslot >= alpha || got_pmask[pslot] != 0u || req_pmask[pslot] == 0u) {
                    return LYNX_BAD_SLICE;
                }
                got_pmask[pslot] = 1u;
            }
        }
        for (uint32_t slot = 0u; slot < alpha; ++slot) {
            if (req_pmask[slot] != 0u && got_pmask[slot] == 0u) {
                return LYNX_NEED_MORE_DATA;
            }
        }
    }
    return LYNX_SUCCESS;
}

LynxResult repair_single_core(
    const ClayEnginePlan* plan,
    uint32_t              failed_node,
    const uint8_t* const* helper_subpackets, /* Non-null iff per-subpacket mode */
    const uint8_t* const* whole_shards,      /* Non-null iff whole-shard mode   */
    uint8_t*              out_repaired_shard,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    if (!engine_plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (((helper_subpackets == nullptr) == (whole_shards == nullptr)) ||
        !out_repaired_shard || !workspace || failed_node >= plan->base.geom.n_real) {
        return LYNX_INVALID_ARGUMENT;
    }

    const ClayGeometry& g = plan->base.geom;
    std::size_t shard_bytes = 0u;
    LynxResult rc = validate_subpacket_bytes(g, subpacket_bytes, &shard_bytes);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    const std::size_t need_ws = clay_engine_workspace_bytes(plan, CLAY_ENGINE_OP_REPAIR_SINGLE, 0u);
    if (need_ws == 0u) {
        return LYNX_OVERFLOW;
    }
    if (workspace_bytes < need_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    AddrSpan ws_span{};
    AddrSpan out_span{};
    AddrSpan plan_span{};
    if (!make_span(workspace, workspace_bytes, &ws_span) ||
        !make_span(out_repaired_shard, shard_bytes, &out_span) ||
        !make_span(plan, sizeof(ClayEnginePlan), &plan_span)) {
        return LYNX_OVERFLOW;
    }
    if (spans_overlap(out_span, ws_span) ||
        spans_overlap(out_span, plan_span) ||
        spans_overlap(ws_span, plan_span)) {
        return LYNX_OVERLAP;
    }

    if (helper_subpackets != nullptr) {
        std::size_t arr_bytes = 0u;
        if (!checked_mul_sz(
                static_cast<std::size_t>(g.n_real) * static_cast<std::size_t>(g.alpha),
                sizeof(const uint8_t*),
                &arr_bytes)) {
            return LYNX_OVERFLOW;
        }
        AddrSpan arr_span{};
        if (!make_span(helper_subpackets, arr_bytes, &arr_span)) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(out_span, arr_span) || spans_overlap(ws_span, arr_span)) {
            return LYNX_OVERLAP;
        }
        /* Preflight ALL requested helper pointers BEFORE touching workspace! */
        rc = preflight_repair_single_subpackets(
            plan, failed_node, helper_subpackets, subpacket_bytes, out_span, ws_span);
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
    } else {
        AddrSpan arr_span{};
        if (!make_span(whole_shards, static_cast<std::size_t>(g.n_real) * sizeof(const uint8_t*), &arr_span)) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(out_span, arr_span) || spans_overlap(ws_span, arr_span)) {
            return LYNX_OVERLAP;
        }
        /* Preflight ALL surviving whole shards BEFORE touching workspace! */
        for (uint32_t h = 0u; h < g.n_real; ++h) {
            if (h == failed_node) {
                continue;
            }
            if (!whole_shards[h]) {
                return LYNX_NEED_MORE_DATA;
            }
            AddrSpan h_span{};
            if (!make_span(whole_shards[h], shard_bytes, &h_span)) {
                return LYNX_OVERFLOW;
            }
            if (spans_overlap(h_span, out_span) || spans_overlap(h_span, ws_span)) {
                return LYNX_OVERLAP;
            }
        }
    }

    WorkspaceArena arena = make_arena(workspace, workspace_bytes);
    LayoutMaps maps{};
    rc = build_layout_maps(g, arena, &maps);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }

    const uint32_t q     = g.r;
    const uint32_t t     = g.t;
    const uint32_t alpha = g.alpha;
    const uint32_t n_m   = g.n_mother;
    const uint8_t  c     = g.coupling_c;
    const uint8_t  c1    = static_cast<uint8_t>(1u ^ c);
    const uint8_t  inv_c = gf_inv(c);
    const uint8_t  inv_c_c1 = gf_mul(inv_c, c1);

    uint8_t* b_other_buf  = arena_alloc_bytes(arena, static_cast<std::size_t>(n_m) * kRepairStripBytes);
    uint8_t* b_failed_buf = arena_alloc_bytes(arena, static_cast<std::size_t>(q) * kRepairStripBytes);
    if (!b_other_buf || !b_failed_buf) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    /* Precompute dual recovery matrix: B[gf*q .. gf*q+q-1] = dual * B[other_nodes]. */
    const uint32_t mf = clay_external_to_mother(g, failed_node);
    const uint32_t gf = mf / q;
    const uint32_t uf = mf % q;

    uint8_t h_l[kClayMaxR * kClayMaxR]{};
    uint8_t h_l_inv[kClayMaxR * kClayMaxR]{};
    for (uint32_t r = 0u; r < q; ++r) {
        for (uint32_t j = 0u; j < q; ++j) {
            h_l[r * q + j] = plan->base.h_sys[r][gf * q + j];
        }
    }
    if (!gf_invert_small(q, h_l, h_l_inv)) {
        return LYNX_INTERNAL_ERROR;
    }

    uint8_t dual[kClayMaxR][kClayMaxMotherN];
    for (uint32_t j = 0u; j < q; ++j) {
        for (uint32_t m = 0u; m < n_m; ++m) {
            uint8_t acc = 0u;
            for (uint32_t r = 0u; r < q; ++r) {
                acc = static_cast<uint8_t>(
                    acc ^ gf_mul(h_l_inv[j * q + r], plan->base.h_sys[r][m]));
            }
            dual[j][m] = acc;
        }
    }

    uint32_t mother_to_ext[kClayMaxMotherN];
    build_mother_to_ext(g, mother_to_ext);

    const lynx_internal::KernelTable* kt  = plan->kt;
    const ClayKernelTable*            ckt = plan->ckt;

    uint8_t* b_failed_ptrs[kClayMaxR];
    for (uint32_t j = 0u; j < q; ++j) {
        b_failed_ptrs[j] = b_failed_buf + static_cast<std::size_t>(j) * kRepairStripBytes;
    }

    /* Cache-blocked horizontal strip loop (4 KiB per strip, 1 plane at a time). */
    for (std::size_t off = 0u; off < subpacket_bytes; off += kRepairStripBytes) {
        const std::size_t len = (subpacket_bytes - off < kRepairStripBytes)
                                    ? (subpacket_bytes - off)
                                    : kRepairStripBytes;

        for (uint32_t z = 0u; z < alpha; ++z) {
            if (plane_digit(plan->base, z, gf) != uf) {
                continue;
            }

            const uint8_t* active_in[kClayMaxMotherN];
            uint32_t       active_m[kClayMaxMotherN];
            std::size_t    n_active = 0u;

            for (uint32_t grp = 0u; grp < t; ++grp) {
                if (grp == gf) {
                    continue;
                }
                const uint32_t zd = plane_digit(plan->base, z, grp);
                for (uint32_t j = 0u; j < q; ++j) {
                    const uint32_t m1   = grp * q + j;
                    const uint32_t ext1 = mother_to_ext[m1];
                    const uint8_t* p1   = nullptr;
                    if (ext1 != UINT32_MAX) {
                        const uint32_t s1 = map_l2p(maps, ext1, z);
                        p1 = (helper_subpackets != nullptr)
                                 ? (helper_subpackets[static_cast<std::size_t>(ext1) * alpha + s1] + off)
                                 : (whole_shards[ext1] + static_cast<std::size_t>(s1) * subpacket_bytes + off);
                    }

                    if (j == zd) {
                        if (p1 != nullptr) {
                            active_in[n_active] = p1;
                            active_m[n_active]  = m1;
                            ++n_active;
                        }
                    } else {
                        const uint32_t m2   = grp * q + zd;
                        const uint32_t zc   = plane_replace_digit(plan->base, z, grp, zd, j);
                        const uint32_t ext2 = mother_to_ext[m2];
                        const uint8_t* p2   = nullptr;
                        if (ext2 != UINT32_MAX) {
                            const uint32_t s2 = map_l2p(maps, ext2, zc);
                            p2 = (helper_subpackets != nullptr)
                                     ? (helper_subpackets[static_cast<std::size_t>(ext2) * alpha + s2] + off)
                                     : (whole_shards[ext2] + static_cast<std::size_t>(s2) * subpacket_bytes + off);
                        }
                        if (p1 == nullptr && p2 == nullptr) {
                            continue;
                        }
                        uint8_t* dst = b_other_buf + static_cast<std::size_t>(m1) * kRepairStripBytes;
                        if (p1 != nullptr && p2 != nullptr) {
                            ckt->couple_one(dst, p1, p2, c, len);
                        } else if (p1 != nullptr) {
                            kt->gf8_mul(dst, p1, c1, len);
                        } else {
                            kt->gf8_mul(dst, p2, c, len);
                        }
                        active_in[n_active] = dst;
                        active_m[n_active]  = m1;
                        ++n_active;
                    }
                }
            }

            if (n_active == 0u) {
                for (uint32_t j = 0u; j < q; ++j) {
                    std::memset(b_failed_ptrs[j], 0, len);
                }
            } else {
                uint8_t active_mat[kClayMaxR * kClayMaxMotherN];
                for (uint32_t j = 0u; j < q; ++j) {
                    for (std::size_t col = 0u; col < n_active; ++col) {
                        active_mat[static_cast<std::size_t>(j) * n_active + col] =
                            dual[j][active_m[col]];
                    }
                }
                kt->gf8_matvec(active_mat, q, n_active, active_in, b_failed_ptrs, len, false);
            }

            for (uint32_t j = 0u; j < q; ++j) {
                if (j == uf) {
                    const uint32_t pslot = map_l2p(maps, failed_node, z);
                    std::memcpy(
                        out_repaired_shard + static_cast<std::size_t>(pslot) * subpacket_bytes + off,
                        b_failed_ptrs[uf],
                        len);
                } else {
                    const uint32_t z_target = plane_replace_digit(plan->base, z, gf, uf, j);
                    const uint32_t pslot    = map_l2p(maps, failed_node, z_target);
                    uint8_t*       dst      = out_repaired_shard +
                                              static_cast<std::size_t>(pslot) * subpacket_bytes + off;
                    const uint32_t m_peer   = gf * q + j;
                    const uint32_t ext_peer = mother_to_ext[m_peer];
                    if (ext_peer != UINT32_MAX) {
                        const uint32_t sp = map_l2p(maps, ext_peer, z);
                        const uint8_t* a_peer = (helper_subpackets != nullptr)
                            ? (helper_subpackets[static_cast<std::size_t>(ext_peer) * alpha + sp] + off)
                            : (whole_shards[ext_peer] + static_cast<std::size_t>(sp) * subpacket_bytes + off);
                        ckt->lincomb2(dst, b_failed_ptrs[j], inv_c, a_peer, inv_c_c1, len);
                    } else {
                        kt->gf8_mul(dst, b_failed_ptrs[j], inv_c, len);
                    }
                }
            }
        }
    }

    return LYNX_SUCCESS;
}

/* ========================================================================== */
/* Vectorized Full-Stripe Syndrome Verifier & A3 VTC Parity Callback          */
/* ========================================================================== */

LynxResult verify_syndrome_only(
    const ClayEnginePlan* plan,
    const uint8_t* const* all_shards,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    if (!engine_plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (!all_shards || !workspace) {
        return LYNX_INVALID_ARGUMENT;
    }
    const ClayGeometry& g = plan->base.geom;
    std::size_t shard_bytes = 0u;
    LynxResult rc = validate_subpacket_bytes(g, subpacket_bytes, &shard_bytes);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    const std::size_t need_ws = clay_engine_workspace_bytes(plan, CLAY_ENGINE_OP_VERIFY, 0u);
    if (need_ws == 0u) {
        return LYNX_OVERFLOW;
    }
    if (workspace_bytes < need_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    AddrSpan ws_span{};
    AddrSpan plan_span{};
    AddrSpan arr_span{};
    std::size_t arr_bytes = 0u;
    if (!checked_mul_sz(static_cast<std::size_t>(g.n_real), sizeof(const uint8_t*), &arr_bytes) ||
        !make_span(workspace, workspace_bytes, &ws_span) ||
        !make_span(plan, sizeof(ClayEnginePlan), &plan_span) ||
        !make_span(all_shards, arr_bytes, &arr_span)) {
        return LYNX_OVERFLOW;
    }
    if (spans_overlap(ws_span, plan_span) || spans_overlap(ws_span, arr_span)) {
        return LYNX_OVERLAP;
    }
    for (uint32_t i = 0u; i < g.n_real; ++i) {
        if (!all_shards[i]) {
            return LYNX_INVALID_ARGUMENT;
        }
        AddrSpan s_span{};
        if (!make_span(all_shards[i], shard_bytes, &s_span)) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(s_span, ws_span)) {
            return LYNX_OVERLAP;
        }
    }

    WorkspaceArena arena = make_arena(workspace, workspace_bytes);
    LayoutMaps maps{};
    rc = build_layout_maps(g, arena, &maps);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }

    const uint32_t q     = g.r;
    const uint32_t t     = g.t;
    const uint32_t alpha = g.alpha;
    const uint32_t n_m   = g.n_mother;
    const uint8_t  c     = g.coupling_c;
    const uint8_t  c1    = static_cast<uint8_t>(1u ^ c);

    uint8_t* b_buf   = arena_alloc_bytes(arena, static_cast<std::size_t>(n_m) * kVerifyStripBytes);
    uint8_t* syn_buf = arena_alloc_bytes(arena, static_cast<std::size_t>(q) * kVerifyStripBytes);
    if (!b_buf || !syn_buf) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    uint32_t mother_to_ext[kClayMaxMotherN];
    build_mother_to_ext(g, mother_to_ext);

    uint8_t* syn_ptrs[kClayMaxR];
    for (uint32_t r = 0u; r < q; ++r) {
        syn_ptrs[r] = syn_buf + static_cast<std::size_t>(r) * kVerifyStripBytes;
    }

    const lynx_internal::KernelTable* kt  = plan->kt;
    const ClayKernelTable*            ckt = plan->ckt;

    for (std::size_t off = 0u; off < subpacket_bytes; off += kVerifyStripBytes) {
        const std::size_t len = (subpacket_bytes - off < kVerifyStripBytes)
                                    ? (subpacket_bytes - off)
                                    : kVerifyStripBytes;

        for (uint32_t z = 0u; z < alpha; ++z) {
            const uint8_t* active_in[kClayMaxMotherN];
            uint32_t       active_m[kClayMaxMotherN];
            std::size_t    n_active = 0u;

            for (uint32_t grp = 0u; grp < t; ++grp) {
                const uint32_t zd = plane_digit(plan->base, z, grp);
                for (uint32_t j = 0u; j < q; ++j) {
                    const uint32_t m1   = grp * q + j;
                    const uint32_t ext1 = mother_to_ext[m1];
                    const uint8_t* p1   = (ext1 != UINT32_MAX)
                        ? (all_shards[ext1] +
                           static_cast<std::size_t>(map_l2p(maps, ext1, z)) * subpacket_bytes + off)
                        : nullptr;

                    if (j == zd) {
                        if (p1 != nullptr) {
                            active_in[n_active] = p1;
                            active_m[n_active]  = m1;
                            ++n_active;
                        }
                    } else {
                        const uint32_t m2   = grp * q + zd;
                        const uint32_t zc   = plane_replace_digit(plan->base, z, grp, zd, j);
                        const uint32_t ext2 = mother_to_ext[m2];
                        const uint8_t* p2   = (ext2 != UINT32_MAX)
                            ? (all_shards[ext2] +
                               static_cast<std::size_t>(map_l2p(maps, ext2, zc)) * subpacket_bytes + off)
                            : nullptr;
                        if (p1 == nullptr && p2 == nullptr) {
                            continue;
                        }
                        uint8_t* dst = b_buf + static_cast<std::size_t>(m1) * kVerifyStripBytes;
                        if (p1 != nullptr && p2 != nullptr) {
                            ckt->couple_one(dst, p1, p2, c, len);
                        } else if (p1 != nullptr) {
                            kt->gf8_mul(dst, p1, c1, len);
                        } else {
                            kt->gf8_mul(dst, p2, c, len);
                        }
                        active_in[n_active] = dst;
                        active_m[n_active]  = m1;
                        ++n_active;
                    }
                }
            }

            if (n_active == 0u) {
                continue;
            }
            uint8_t active_mat[kClayMaxR * kClayMaxMotherN];
            for (uint32_t r = 0u; r < q; ++r) {
                for (std::size_t col = 0u; col < n_active; ++col) {
                    active_mat[static_cast<std::size_t>(r) * n_active + col] =
                        plan->base.v_raw[r][active_m[col]];
                }
            }
            kt->gf8_matvec(active_mat, q, n_active, active_in, syn_ptrs, len, false);
            for (uint32_t r = 0u; r < q; ++r) {
                if (!buffer_is_all_zero(syn_ptrs[r], len)) {
                    return LYNX_DATA_CORRUPTED;
                }
            }
        }
    }

    return LYNX_SUCCESS;
}

struct ClayVtcParityCtx {
    const ClayEnginePlan* plan;
    std::size_t           subpacket_bytes;
    void*                 verify_ws;
    std::size_t           verify_ws_bytes;
};

LynxResult clay_vtc_parity_verify_cb(
    const void*      ctx,
    std::size_t      ctx_bytes,
    const lynx_ro_t* staged_shards,
    std::size_t      k,
    std::size_t      n,
    std::size_t      shard_bytes) noexcept {
    if (!ctx || ctx_bytes != sizeof(ClayVtcParityCtx) || !staged_shards) {
        return LYNX_INVALID_ARGUMENT;
    }
    const ClayVtcParityCtx* vctx = static_cast<const ClayVtcParityCtx*>(ctx);
    if (!engine_plan_is_valid(vctx->plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    const ClayGeometry& g = vctx->plan->base.geom;
    if (k != static_cast<std::size_t>(g.k) ||
        n != static_cast<std::size_t>(g.n_real) ||
        shard_bytes != vctx->subpacket_bytes * static_cast<std::size_t>(g.alpha)) {
        return LYNX_INVALID_SIZE;
    }
    const uint8_t* ptrs[kClayMaxMotherN];
    for (std::size_t i = 0u; i < n; ++i) {
        if (!staged_shards[i].data || staged_shards[i].bytes != shard_bytes) {
            return LYNX_INVALID_ARGUMENT;
        }
        ptrs[i] = static_cast<const uint8_t*>(staged_shards[i].data);
    }
    return verify_syndrome_only(
        vctx->plan, ptrs, vctx->subpacket_bytes, vctx->verify_ws, vctx->verify_ws_bytes);
}

/* Pre-validate LYNX_LEAF_SHA256 integrity struct BEFORE reading/decoding payloads. */
LynxResult precheck_leaf_auth(
    const lynx_integrity_t* auth,
    std::size_t             expected_count) noexcept {
    if (auth->struct_size != sizeof(lynx_integrity_t)) {
        return LYNX_ABI_MISMATCH;
    }
    if (auth->scheme != LYNX_LEAF_SHA256) {
        return LYNX_AUTH_REQUIRED;
    }
    if ((auth->leaves == nullptr) != (auth->leaf_count == 0u)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (expected_count == 0u || auth->leaves == nullptr || auth->leaf_count != expected_count) {
        return LYNX_INVALID_ARGUMENT;
    }
    return LYNX_SUCCESS;
}

} // namespace

/* ========================================================================== */
/* Public Engine Initialization & Workspace Sizing                            */
/* ========================================================================== */

LynxResult clay_engine_init(
    const lynx_config_t* cfg,
    LynxCpuIsa           isa,
    ClayEnginePlan*      out_plan) noexcept {
    if (!cfg || !out_plan) {
        return LYNX_INVALID_ARGUMENT;
    }
    AddrSpan cfg_span{};
    AddrSpan out_span{};
    if (!make_span(cfg, sizeof(lynx_config_t), &cfg_span) ||
        !make_span(out_plan, sizeof(ClayEnginePlan), &out_span)) {
        return LYNX_OVERFLOW;
    }
    if (spans_overlap(cfg_span, out_span)) {
        return LYNX_OVERLAP;
    }

    ClayPlan base_plan{};
    const LynxResult base_rc = clay_plan_init(cfg, &base_plan);
    if (base_rc != LYNX_SUCCESS) {
        return base_rc;
    }

    lynx_info_t info{};
    info.struct_size = static_cast<uint32_t>(sizeof(lynx_info_t));
    const LynxResult info_rc = lynx_internal::describe_config_or_wire(cfg, nullptr, isa, &info);
    if (info_rc != LYNX_SUCCESS) {
        return info_rc;
    }

    const lynx_internal::KernelTable* kt  = lynx_internal::kernel_table_for_isa(info.isa);
    const ClayKernelTable*            ckt = clay_kernel_table_for_isa(info.isa);
    if (!kt || !ckt) {
        return LYNX_PLATFORM_UNSUPPORTED;
    }

    ClayEnginePlan tmp{};
    tmp.magic       = kClayEngineMagic;
    tmp.strip_bytes = choose_strip_bytes(base_plan.geom.alpha);
    tmp.base        = base_plan;
    tmp.wire_hash   = info.wire_hash;
    tmp.isa         = info.isa;
    tmp.reserved0   = 0u;
    tmp.kt          = kt;
    tmp.ckt         = ckt;

    *out_plan = tmp;
    return LYNX_SUCCESS;
}

std::size_t clay_engine_plan_repair_workspace_bytes(
    const ClayEnginePlan*   plan,
    const lynx_io_limits_t* limits,
    std::size_t             max_split_sources) noexcept {
    if (!engine_plan_is_valid(plan)) {
        return 0u;
    }
    const ClayGeometry& g = plan->base.geom;
    const std::size_t max_raw = max_raw_repair_ranges(g);

    std::size_t res_cnt = 0u;
    std::size_t reg_cnt = 0u;
    if (limits != nullptr) {
        if (limits->struct_size != sizeof(lynx_io_limits_t)) {
            return 0u;
        }
        res_cnt = limits->resident_count;
        reg_cnt = limits->region_count;
    }

    const std::size_t a2_bytes = lynx_internal::io::coalesce_scratch_bytes(
        max_raw, res_cnt, reg_cnt, max_split_sources);
    if (a2_bytes == SIZE_MAX) {
        return 0u;
    }

    std::size_t raw_bytes = 0u;
    std::size_t runs_bytes = 0u;
    if (!checked_mul_sz(max_raw, sizeof(lynx_range_t), &raw_bytes) ||
        !checked_mul_sz(static_cast<std::size_t>(g.alpha), sizeof(ClaySlotRun), &runs_bytes)) {
        return 0u;
    }

    std::size_t total = 64u; /* Upward alignment slack */
    const std::size_t parts[5] = {
        align64_checked(static_cast<std::size_t>(g.alpha)),
        align64_checked(runs_bytes),
        align64_checked(raw_bytes),
        align64_checked(a2_bytes),
        128u
    };
    for (std::size_t i = 0u; i < 5u; ++i) {
        if (parts[i] == SIZE_MAX || !checked_add_sz(total, parts[i], &total)) {
            return 0u;
        }
    }
    return total;
}

std::size_t clay_engine_coalesced_repair_workspace_bytes(
    const ClayEnginePlan* plan,
    std::size_t           subpacket_bytes,
    uint32_t              num_erased,
    std::size_t           exact_count,
    std::size_t           max_stitched_bytes,
    bool                  with_target_vtc) noexcept {
    if (!engine_plan_is_valid(plan)) {
        return 0u;
    }
    const ClayGeometry& g = plan->base.geom;
    if (num_erased == 0u || num_erased > g.r) {
        return 0u;
    }
    std::size_t shard_bytes = 0u;
    if (validate_subpacket_bytes(g, subpacket_bytes, &shard_bytes) != LYNX_SUCCESS) {
        return 0u;
    }

    const std::size_t eff_exact = (exact_count > 0u) ? exact_count : max_raw_repair_ranges(g);
    std::size_t exact_ro_bytes = 0u;
    if (!checked_mul_sz(eff_exact, sizeof(lynx_ro_t), &exact_ro_bytes)) {
        return 0u;
    }

    std::size_t subpkt_table_bytes = 0u;
    if (num_erased == 1u) {
        std::size_t slots = 0u;
        if (!checked_mul_sz(static_cast<std::size_t>(g.n_real), static_cast<std::size_t>(g.alpha), &slots) ||
            !checked_mul_sz(slots, sizeof(const uint8_t*), &subpkt_table_bytes)) {
            return 0u;
        }
    }

    std::size_t staged_bytes = 0u;
    if (with_target_vtc) {
        const std::size_t shard_a64 = align64_checked(shard_bytes);
        if (shard_a64 == SIZE_MAX ||
            !checked_mul_sz(static_cast<std::size_t>(num_erased), shard_a64, &staged_bytes)) {
            return 0u;
        }
    }

    const std::size_t sub_op_bytes = clay_engine_workspace_bytes(
        plan,
        (num_erased == 1u) ? CLAY_ENGINE_OP_REPAIR_SINGLE : CLAY_ENGINE_OP_DECODE,
        0u);
    if (sub_op_bytes == 0u) {
        return 0u;
    }

    /* Extra 64 B per potential stitched exact range to cover per-range alignment padding. */
    std::size_t stitch_pad = 0u;
    if (max_stitched_bytes > 0u) {
        std::size_t per_slot_pad = 0u;
        if (!checked_mul_sz(eff_exact, 64u, &per_slot_pad) ||
            !checked_add_sz(max_stitched_bytes, per_slot_pad, &stitch_pad)) {
            return 0u;
        }
    }

    std::size_t total = 64u;
    const std::size_t parts[6] = {
        align64_checked(exact_ro_bytes),
        align64_checked(subpkt_table_bytes),
        align64_checked(stitch_pad),
        align64_checked(staged_bytes),
        align64_checked(sub_op_bytes),
        128u
    };
    for (std::size_t i = 0u; i < 6u; ++i) {
        if (parts[i] == SIZE_MAX || !checked_add_sz(total, parts[i], &total)) {
            return 0u;
        }
    }
    return total;
}

std::size_t clay_engine_decode_vtc_workspace_bytes(
    const ClayEnginePlan* plan,
    std::size_t           subpacket_bytes,
    uint32_t              num_erased) noexcept {
    if (!engine_plan_is_valid(plan)) {
        return 0u;
    }
    const ClayGeometry& g = plan->base.geom;
    if (num_erased > g.r) {
        return 0u;
    }
    std::size_t shard_bytes = 0u;
    if (validate_subpacket_bytes(g, subpacket_bytes, &shard_bytes) != LYNX_SUCCESS) {
        return 0u;
    }
    std::size_t staged_bytes = 0u;
    if (!checked_mul_sz(static_cast<std::size_t>(num_erased), shard_bytes, &staged_bytes)) {
        return 0u;
    }
    return clay_engine_workspace_bytes(plan, CLAY_ENGINE_OP_DECODE_VTC, staged_bytes);
}

std::size_t clay_engine_workspace_bytes(
    const ClayEnginePlan* plan,
    ClayEngineOp          op,
    std::size_t           aux_param) noexcept {
    if (!engine_plan_is_valid(plan)) {
        return 0u;
    }
    const ClayGeometry& g = plan->base.geom;
    const std::size_t alpha  = static_cast<std::size_t>(g.alpha);
    const std::size_t n_m    = static_cast<std::size_t>(g.n_mother);
    const std::size_t r      = static_cast<std::size_t>(g.r);
    const std::size_t strip  = static_cast<std::size_t>(plan->strip_bytes);
    const std::size_t maps_b = layout_map_bytes(g);
    if (maps_b == SIZE_MAX) {
        return 0u;
    }
    const std::size_t slack = 64u;

    switch (op) {
        case CLAY_ENGINE_OP_ENCODE: {
            /* l2p maps + b_par[R * alpha * strip] + fiber_buf[R * (R - 1) * strip]. */
            std::size_t ra = 0u, bpar_raw = 0u, rr1 = 0u, fiber_raw = 0u;
            if (!checked_mul_sz(r, alpha, &ra) ||
                !checked_mul_sz(ra, strip, &bpar_raw) ||
                !checked_mul_sz(r, r - 1u, &rr1) ||
                !checked_mul_sz(rr1, strip, &fiber_raw)) {
                return 0u;
            }
            const std::size_t parts[5] = {
                slack,
                maps_b,
                align64_checked(bpar_raw),
                align64_checked(fiber_raw),
                128u
            };
            return sum_checked_parts(parts, 5u);
        }

        case CLAY_ENGINE_OP_PLAN_REPAIR:
            return clay_engine_plan_repair_workspace_bytes(plan, nullptr, aux_param);

        case CLAY_ENGINE_OP_REPAIR_SINGLE: {
            /* l2p maps + lmask[alpha] + b_other[n_m * 4096] + b_failed[R * 4096]. */
            std::size_t oth_raw = 0u, fail_raw = 0u;
            if (!checked_mul_sz(n_m, kRepairStripBytes, &oth_raw) ||
                !checked_mul_sz(r, kRepairStripBytes, &fail_raw)) {
                return 0u;
            }
            const std::size_t parts[6] = {
                slack,
                maps_b,
                align64_checked(alpha),
                align64_checked(oth_raw),
                align64_checked(fail_raw),
                128u
            };
            return sum_checked_parts(parts, 6u);
        }

        case CLAY_ENGINE_OP_REPAIR_FROM_COALESCED: {
            const std::size_t max_raw = max_raw_repair_ranges(g);
            std::size_t exact_ro_b = 0u;
            std::size_t n_slots    = 0u;
            std::size_t subpkt_b   = 0u;
            if (!checked_mul_sz(max_raw, sizeof(lynx_ro_t), &exact_ro_b) ||
                !checked_mul_sz(static_cast<std::size_t>(g.n_real), alpha, &n_slots) ||
                !checked_mul_sz(n_slots, sizeof(const uint8_t*), &subpkt_b)) {
                return 0u;
            }
            const std::size_t rs_b  = clay_engine_workspace_bytes(plan, CLAY_ENGINE_OP_REPAIR_SINGLE, 0u);
            const std::size_t dec_b = clay_engine_workspace_bytes(plan, CLAY_ENGINE_OP_DECODE, 0u);
            if (rs_b == 0u || dec_b == 0u) {
                return 0u;
            }
            const std::size_t sub_b = (rs_b > dec_b) ? rs_b : dec_b;
            std::size_t stitch_b = 0u;
            if (aux_param > 0u) {
                std::size_t pad = 0u;
                if (!checked_mul_sz(max_raw, 64u, &pad) || !checked_add_sz(aux_param, pad, &stitch_b)) {
                    return 0u;
                }
            }
            const std::size_t parts[6] = {
                slack,
                align64_checked(exact_ro_b),
                align64_checked(subpkt_b),
                align64_checked(stitch_b),
                align64_checked(sub_b),
                128u
            };
            return sum_checked_parts(parts, 6u);
        }

        case CLAY_ENGINE_OP_DECODE: {
            if (g.profile == LYNX_CLAY_SHARED16) {
                std::size_t bz_raw = 0u;
                if (!checked_mul_sz(n_m, kShared16DecStrip, &bz_raw)) {
                    return 0u;
                }
                const std::size_t parts[7] = {
                    slack,
                    maps_b,
                    align64_checked(64u * 128u),
                    align64_checked(64u * 64u),
                    align64_checked(64u * kShared16DecStrip),
                    align64_checked(bz_raw),
                    128u
                };
                return sum_checked_parts(parts, 7u);
            }
            std::size_t ord_raw = 0u, flg_raw = 0u, ber_raw = 0u, bcur_raw = 0u, rhs_raw = 0u;
            if (!checked_mul_sz(alpha, sizeof(uint16_t), &ord_raw) ||
                !checked_mul_sz(r, alpha, &flg_raw) ||
                !checked_mul_sz(flg_raw, strip, &ber_raw) ||
                !checked_mul_sz(n_m, strip, &bcur_raw) ||
                !checked_mul_sz(r, strip, &rhs_raw)) {
                return 0u;
            }
            const std::size_t flg_b = align64_checked(flg_raw);
            const std::size_t parts[9] = {
                slack,
                maps_b,
                align64_checked(ord_raw),
                flg_b,
                flg_b,
                align64_checked(ber_raw),
                align64_checked(bcur_raw),
                align64_checked(rhs_raw),
                128u
            };
            return sum_checked_parts(parts, 9u);
        }

        case CLAY_ENGINE_OP_VERIFY: {
            std::size_t bz_raw = 0u, syn_raw = 0u;
            if (!checked_mul_sz(n_m, kVerifyStripBytes, &bz_raw) ||
                !checked_mul_sz(r, kVerifyStripBytes, &syn_raw)) {
                return 0u;
            }
            const std::size_t parts[5] = {
                slack,
                maps_b,
                align64_checked(bz_raw),
                align64_checked(syn_raw),
                128u
            };
            return sum_checked_parts(parts, 5u);
        }

        case CLAY_ENGINE_OP_DECODE_VTC: {
            if (g.shard_bytes != 0u) {
                if ((static_cast<uint64_t>(aux_param) % g.shard_bytes) != 0u ||
                    (static_cast<uint64_t>(aux_param) / g.shard_bytes) > static_cast<uint64_t>(g.r)) {
                    return 0u;
                }
            }
            const std::size_t dec_b = clay_engine_workspace_bytes(plan, CLAY_ENGINE_OP_DECODE, 0u);
            const std::size_t ver_b = clay_engine_workspace_bytes(plan, CLAY_ENGINE_OP_VERIFY, 0u);
            if (dec_b == 0u || ver_b == 0u) {
                return 0u;
            }
            const std::size_t sub_b = (dec_b > ver_b) ? dec_b : ver_b;
            const std::size_t parts[4] = {
                slack,
                align64_checked(aux_param),
                align64_checked(sub_b),
                128u
            };
            return sum_checked_parts(parts, 4u);
        }

        default:
            return 0u;
    }
}

/* ========================================================================== */
/* 1. 7-ISA Cache-Blocked Zero-B_D Fiber-Fused Encoder                        */
/* ========================================================================== */

LynxResult clay_engine_encode(
    const ClayEnginePlan* plan,
    const uint8_t* const* data_shards,
    uint8_t* const*       parity_shards,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    if (!engine_plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (!data_shards || !parity_shards || !workspace) {
        return LYNX_INVALID_ARGUMENT;
    }
    const ClayGeometry& g = plan->base.geom;
    std::size_t shard_bytes = 0u;
    LynxResult rc = validate_subpacket_bytes(g, subpacket_bytes, &shard_bytes);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    const std::size_t need_ws = clay_engine_workspace_bytes(plan, CLAY_ENGINE_OP_ENCODE, 0u);
    if (need_ws == 0u) {
        return LYNX_OVERFLOW;
    }
    if (workspace_bytes < need_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    AddrSpan ws_span{};
    AddrSpan plan_span{};
    AddrSpan d_arr_span{};
    AddrSpan p_arr_span{};
    if (!make_span(workspace, workspace_bytes, &ws_span) ||
        !make_span(plan, sizeof(ClayEnginePlan), &plan_span) ||
        !make_span(data_shards, static_cast<std::size_t>(g.k) * sizeof(const uint8_t*), &d_arr_span) ||
        !make_span(parity_shards, static_cast<std::size_t>(g.r) * sizeof(uint8_t*), &p_arr_span)) {
        return LYNX_OVERFLOW;
    }
    if (spans_overlap(ws_span, plan_span) ||
        spans_overlap(ws_span, d_arr_span) ||
        spans_overlap(ws_span, p_arr_span)) {
        return LYNX_OVERLAP;
    }

    AddrSpan d_spans[kClayMaxMotherN];
    for (uint32_t i = 0u; i < g.k; ++i) {
        if (!data_shards[i]) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!make_span(data_shards[i], shard_bytes, &d_spans[i])) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(d_spans[i], ws_span)) {
            return LYNX_OVERLAP;
        }
    }
    AddrSpan p_spans[kClayMaxR];
    for (uint32_t p = 0u; p < g.r; ++p) {
        if (!parity_shards[p]) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!make_span(parity_shards[p], shard_bytes, &p_spans[p])) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(p_spans[p], ws_span) ||
            spans_overlap(p_spans[p], plan_span) ||
            spans_overlap(p_spans[p], d_arr_span) ||
            spans_overlap(p_spans[p], p_arr_span)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t i = 0u; i < g.k; ++i) {
            if (spans_overlap(p_spans[p], d_spans[i])) {
                return LYNX_OVERLAP;
            }
        }
        for (uint32_t q = 0u; q < p; ++q) {
            if (spans_overlap(p_spans[p], p_spans[q])) {
                return LYNX_OVERLAP;
            }
        }
    }

    WorkspaceArena arena = make_arena(workspace, workspace_bytes);
    LayoutMaps maps{};
    rc = build_layout_maps(g, arena, &maps);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }

    const uint32_t    q     = g.r;
    const uint32_t    t     = g.t;
    const uint32_t    k     = g.k;
    const uint32_t    alpha = g.alpha;
    const uint8_t     c     = g.coupling_c;
    const uint8_t     c1    = static_cast<uint8_t>(1u ^ c);
    const std::size_t strip = static_cast<std::size_t>(plan->strip_bytes);

    /* Zero full B_D! Only L2-resident B_P[R][alpha][strip] + tiny L1 fiber_buf[R*(R-1)*strip]. */
    uint8_t* b_par = arena_alloc_bytes(arena, static_cast<std::size_t>(q) * alpha * strip);
    uint8_t* fiber_buf = arena_alloc_bytes(
        arena, static_cast<std::size_t>(q) * static_cast<std::size_t>(q - 1u) * strip);
    if (!b_par || !fiber_buf) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const lynx_internal::KernelTable* kt  = plan->kt;
    const ClayKernelTable*            ckt = plan->ckt;

    for (std::size_t off = 0u; off < subpacket_bytes; off += strip) {
        const std::size_t len = (subpacket_bytes - off < strip)
                                    ? (subpacket_bytes - off)
                                    : strip;
        std::memset(b_par, 0, static_cast<std::size_t>(q) * alpha * len);

        /* Stage 1 + Stage 2 Fused: fiber-by-fiber couple_pair + 4-way SIMD MDS projection. */
        for (uint32_t grp = 0u; grp < t - 1u; ++grp) {
            const uint32_t s = plan->base.dim_stride[grp];
            for (uint32_t z_base = 0u; z_base < alpha; ++z_base) {
                if (plane_digit(plan->base, z_base, grp) != 0u) {
                    continue;
                }

                uint32_t z_f[kClayMaxR];
                for (uint32_t u = 0u; u < q; ++u) {
                    z_f[u] = z_base + u * s;
                }

                const uint8_t* in_ptr[kClayMaxR][kClayMaxR]{};
                uint8_t        in_scale[kClayMaxR][kClayMaxR]{};

                /* Diagonal (unpaired) slots: 0-copy direct pointers to data_shards. */
                for (uint32_t u = 0u; u < q; ++u) {
                    const uint32_t m = grp * q + u;
                    if (m < k) {
                        const uint32_t pslot = map_l2p(maps, m, z_f[u]);
                        in_ptr[u][u]   = data_shards[m] + static_cast<std::size_t>(pslot) * subpacket_bytes + off;
                        in_scale[u][u] = 1u;
                    }
                }

                /* Off-diagonal coupled pairs (j < u): 1.0x data read, virtual partners pre-folded! */
                uint32_t fslot = 0u;
                for (uint32_t u = 1u; u < q; ++u) {
                    for (uint32_t j = 0u; j < u; ++j) {
                        const uint32_t idx1 = grp * q + j;
                        const uint32_t idx2 = grp * q + u;
                        if (idx1 >= k) {
                            continue;
                        }
                        const uint8_t* src1 = data_shards[idx1] +
                            static_cast<std::size_t>(map_l2p(maps, idx1, z_f[u])) * subpacket_bytes + off;
                        if (idx2 < k) {
                            const uint8_t* src2 = data_shards[idx2] +
                                static_cast<std::size_t>(map_l2p(maps, idx2, z_f[j])) * subpacket_bytes + off;
                            uint8_t* b1 = fiber_buf + static_cast<std::size_t>(fslot++) * strip;
                            uint8_t* b2 = fiber_buf + static_cast<std::size_t>(fslot++) * strip;
                            ckt->couple_pair(b1, b2, src1, src2, c, len);
                            in_ptr[u][j]   = b1;
                            in_scale[u][j] = 1u;
                            in_ptr[j][u]   = b2;
                            in_scale[j][u] = 1u;
                        } else {
                            /* Virtual shortened partner idx2 in [K, K0): b1 = (1^c)*x, b2 = c*x. */
                            in_ptr[u][j]   = src1;
                            in_scale[u][j] = c1;
                            in_ptr[j][u]   = src1;
                            in_scale[j][u] = c;
                        }
                    }
                }

                /* Accumulate all q nodes of this group into B_P[r, z_f[u]] via 4-way SIMD. */
                for (uint32_t u = 0u; u < q; ++u) {
                    const uint32_t zu = z_f[u];
                    for (uint32_t r = 0u; r < q; ++r) {
                        const uint8_t* term_p[4];
                        uint8_t        term_c[4];
                        uint32_t       cnt = 0u;
                        for (uint32_t j = 0u; j < q; ++j) {
                            if (in_ptr[u][j] == nullptr) {
                                continue;
                            }
                            const uint8_t h = plan->base.h_sys[r][grp * q + j];
                            const uint8_t cf = (in_scale[u][j] == 1u)
                                                   ? h
                                                   : gf_mul(h, in_scale[u][j]);
                            if (cf != 0u) {
                                term_p[cnt] = in_ptr[u][j];
                                term_c[cnt] = cf;
                                ++cnt;
                            }
                        }
                        uint8_t* bp_dst = b_par +
                            (static_cast<std::size_t>(r) * alpha + zu) * len;
                        simd_accum_up_to_4(kt, bp_dst, term_p, term_c, cnt, len);
                    }
                }
            }
        }

        /* Stage 3: Uncouple parity group g_par = t - 1 directly into parity_shards (1.0x write). */
        const uint32_t g_par = t - 1u;
        const uint32_t s_par = plan->base.dim_stride[g_par];
        for (uint32_t z_base = 0u; z_base < alpha; ++z_base) {
            if (plane_digit(plan->base, z_base, g_par) != 0u) {
                continue;
            }
            for (uint32_t u = 0u; u < q; ++u) {
                const uint32_t zu    = z_base + u * s_par;
                const uint32_t pslot = map_l2p(maps, k + u, zu);
                std::memcpy(
                    parity_shards[u] + static_cast<std::size_t>(pslot) * subpacket_bytes + off,
                    b_par + (static_cast<std::size_t>(u) * alpha + zu) * len,
                    len);
            }
            for (uint32_t u = 1u; u < q; ++u) {
                const uint32_t zu = z_base + u * s_par;
                for (uint32_t j = 0u; j < u; ++j) {
                    const uint32_t zj = z_base + j * s_par;
                    uint8_t* out1 = parity_shards[j] +
                        static_cast<std::size_t>(map_l2p(maps, k + j, zu)) * subpacket_bytes + off;
                    uint8_t* out2 = parity_shards[u] +
                        static_cast<std::size_t>(map_l2p(maps, k + u, zj)) * subpacket_bytes + off;
                    const uint8_t* bp1 = b_par + (static_cast<std::size_t>(j) * alpha + zu) * len;
                    const uint8_t* bp2 = b_par + (static_cast<std::size_t>(u) * alpha + zj) * len;
                    ckt->couple_pair(out1, out2, bp1, bp2, c, len);
                }
            }
        }
    }

    return LYNX_SUCCESS;
}

/* ========================================================================== */
/* 2. A2 Coalesced Repair Planner                                             */
/* ========================================================================== */

LynxResult clay_engine_plan_repair(
    const ClayEnginePlan*               plan,
    const ClayRepairPlanRequest*        req,
    void*                               workspace,
    std::size_t                         workspace_bytes,
    lynx_internal::io::CoalesceOutputs* out_io) noexcept {
    if (!engine_plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (!req || !out_io || !workspace || !req->erased_nodes) {
        return LYNX_INVALID_ARGUMENT;
    }
    const ClayGeometry& g = plan->base.geom;
    if (req->num_erased == 0u || req->num_erased > g.r) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (req->limits != nullptr) {
        const lynx_io_limits_t* lim = req->limits;
        if (lim->struct_size != sizeof(lynx_io_limits_t)) {
            return LYNX_ABI_MISMATCH;
        }
        if ((lim->regions == nullptr) != (lim->region_count == 0u) ||
            (lim->resident == nullptr) != (lim->resident_count == 0u) ||
            (lim->costs == nullptr) != (lim->cost_count == 0u)) {
            return LYNX_INVALID_ARGUMENT;
        }
    }
    if ((req->node_racks == nullptr) != (req->node_rack_count == 0u) ||
        req->node_rack_count > LYNX_MAX_NODES) {
        return LYNX_INVALID_ARGUMENT;
    }
    if ((out_io->exact == nullptr && out_io->exact_cap > 0u) ||
        (out_io->sources == nullptr && out_io->sources_cap > 0u) ||
        (out_io->map == nullptr && out_io->map_cap > 0u)) {
        return LYNX_INVALID_ARGUMENT;
    }

    std::size_t shard_bytes = 0u;
    const LynxResult sz_rc = validate_subpacket_bytes(g, req->subpacket_bytes, &shard_bytes);
    if (sz_rc != LYNX_SUCCESS) {
        return sz_rc;
    }

    AddrSpan er_span{};
    if (!make_array_span(req->erased_nodes, static_cast<std::size_t>(req->num_erased), sizeof(uint32_t), &er_span)) {
        return LYNX_OVERFLOW;
    }

    uint8_t is_erased[kClayMaxMotherN];
    std::memset(is_erased, 0, sizeof(is_erased));
    for (uint32_t i = 0u; i < req->num_erased; ++i) {
        const uint32_t en = req->erased_nodes[i];
        if (en >= g.n_real) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (is_erased[en] != 0u) {
            return LYNX_DUPLICATE;
        }
        is_erased[en] = 1u;
    }

    /*
     * Validate pairwise disjointness of ALL writable outputs against ALL live
     * inputs (including limits, regions, resident, costs, node_racks) and each
     * other BEFORE writing a single byte of workspace or *out_io.
     */
    const lynx_region_t* regions        = (req->limits != nullptr) ? req->limits->regions : nullptr;
    const std::size_t    region_count   = (req->limits != nullptr) ? req->limits->region_count : 0u;
    const lynx_range_t*  resident       = (req->limits != nullptr) ? req->limits->resident : nullptr;
    const std::size_t    resident_count = (req->limits != nullptr) ? req->limits->resident_count : 0u;
    const lynx_cost_t*   costs          = (req->limits != nullptr) ? req->limits->costs : nullptr;
    const std::size_t    cost_count     = (req->limits != nullptr) ? req->limits->cost_count : 0u;

    AddrSpan w_spans[5];
    AddrSpan r_spans[8];
    if (!make_span(workspace, workspace_bytes, &w_spans[0]) ||
        !make_span(out_io, sizeof(lynx_internal::io::CoalesceOutputs), &w_spans[1]) ||
        !make_array_span(out_io->exact, out_io->exact_cap, sizeof(lynx_range_t), &w_spans[2]) ||
        !make_array_span(out_io->sources, out_io->sources_cap, sizeof(lynx_source_t), &w_spans[3]) ||
        !make_array_span(out_io->map, out_io->map_cap, sizeof(lynx_piece_t), &w_spans[4])) {
        return LYNX_OVERFLOW;
    }
    r_spans[2] = er_span;
    if (!make_span(plan, sizeof(ClayEnginePlan), &r_spans[0]) ||
        !make_span(req, sizeof(ClayRepairPlanRequest), &r_spans[1]) ||
        !make_array_span(req->node_racks, req->node_rack_count, sizeof(uint32_t), &r_spans[3]) ||
        !make_array_span(req->limits, (req->limits != nullptr) ? 1u : 0u, sizeof(lynx_io_limits_t), &r_spans[4]) ||
        !make_array_span(regions, region_count, sizeof(lynx_region_t), &r_spans[5]) ||
        !make_array_span(resident, resident_count, sizeof(lynx_range_t), &r_spans[6]) ||
        !make_array_span(costs, cost_count, sizeof(lynx_cost_t), &r_spans[7])) {
        return LYNX_OVERFLOW;
    }
    for (std::size_t i = 0u; i < 5u; ++i) {
        for (std::size_t j = i + 1u; j < 5u; ++j) {
            if (spans_overlap(w_spans[i], w_spans[j])) {
                return LYNX_OVERLAP;
            }
        }
        for (std::size_t j = 0u; j < 8u; ++j) {
            if (spans_overlap(w_spans[i], r_spans[j])) {
                return LYNX_OVERLAP;
            }
        }
    }

    WorkspaceArena arena = make_arena(workspace, workspace_bytes);
    const std::size_t max_raw = max_raw_repair_ranges(g);

    uint8_t*      lmask      = arena_alloc_bytes(arena, g.alpha);
    ClaySlotRun*  runs       = arena_alloc_slot_runs(arena, g.alpha);
    lynx_range_t* raw_ranges = arena_alloc_ranges(arena, max_raw);
    if (!lmask || !runs || !raw_ranges) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    std::size_t raw_count = 0u;
    if (req->num_erased == 1u) {
        const uint32_t failed_node = req->erased_nodes[0];
        for (uint32_t h = 0u; h < g.n_real; ++h) {
            if (h == failed_node) {
                continue;
            }
            build_single_repair_logical_mask(plan->base, failed_node, h, lmask);
            ClayHelperExtents stats{};
            const LynxResult rrc = clay_layout_enumerate_runs(
                g, h, lmask, g.alpha,
                static_cast<uint64_t>(req->subpacket_bytes),
                0u,
                runs, g.alpha, &stats);
            if (rrc != LYNX_SUCCESS) {
                return rrc;
            }
            for (uint16_t ri = 0u; ri < stats.run_count; ++ri) {
                if (raw_count >= max_raw) {
                    return LYNX_INTERNAL_ERROR;
                }
                lynx_range_t rng{};
                rng.node = h;
                rng.role = LYNX_STORED;
                rng.off  = static_cast<uint64_t>(runs[ri].start_slot) *
                           static_cast<uint64_t>(req->subpacket_bytes);
                rng.len  = static_cast<uint64_t>(runs[ri].slot_count) *
                           static_cast<uint64_t>(req->subpacket_bytes);
                raw_ranges[raw_count++] = rng;
            }
        }
    } else {
        for (uint32_t h = 0u; h < g.n_real; ++h) {
            if (is_erased[h] != 0u) {
                continue;
            }
            lynx_range_t rng{};
            rng.node = h;
            rng.role = LYNX_STORED;
            rng.off  = 0u;
            rng.len  = static_cast<uint64_t>(shard_bytes);
            raw_ranges[raw_count++] = rng;
        }
    }

    void*       a2_ws       = nullptr;
    std::size_t a2_ws_bytes = 0u;
    arena_remaining(arena, &a2_ws, &a2_ws_bytes);
    if (!a2_ws || a2_ws_bytes == 0u) {
        return LYNX_WORKSPACE_TOO_SMALL;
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

    return lynx_internal::io::coalesce_io_ranges(&creq, a2_ws, a2_ws_bytes, out_io);
}

/* ========================================================================== */
/* 3. 7-ISA Cache-Blocked Single-Node Minimum-Bandwidth Repair                */
/* ========================================================================== */

LynxResult clay_engine_repair_single(
    const ClayEnginePlan* plan,
    uint32_t              failed_node,
    const uint8_t* const* helper_subpackets,
    uint8_t*              out_repaired_shard,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    return repair_single_core(
        plan, failed_node, helper_subpackets, nullptr,
        out_repaired_shard, subpacket_bytes, workspace, workspace_bytes);
}

LynxResult clay_engine_repair_single_shards(
    const ClayEnginePlan* plan,
    uint32_t              failed_node,
    const uint8_t* const* shards,
    uint8_t*              out_repaired_shard,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    return repair_single_core(
        plan, failed_node, nullptr, shards,
        out_repaired_shard, subpacket_bytes, workspace, workspace_bytes);
}

/* ========================================================================== */
/* 4. Reconstruct Directly From A2 4 KiB CoalesceOutputs + A3 Leaf VTC        */
/* ========================================================================== */

LynxResult clay_engine_repair_from_coalesced(
    const ClayEnginePlan*                     plan,
    const uint32_t*                           erased_nodes,
    uint32_t                                  num_erased,
    const lynx_internal::io::CoalesceOutputs* io_plan,
    const lynx_ro_t*                          source_buffers,
    std::size_t                               source_buffer_count,
    uint8_t* const*                           out_recovered,
    std::size_t                               subpacket_bytes,
    const lynx_integrity_t*                   helper_auth,
    const lynx_integrity_t*                   target_auth,
    void*                                     workspace,
    std::size_t                               workspace_bytes) noexcept {
    if (!engine_plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (!erased_nodes || !io_plan || !out_recovered || !workspace) {
        return LYNX_INVALID_ARGUMENT;
    }
    const ClayGeometry& g = plan->base.geom;
    if (num_erased == 0u || num_erased > g.r) {
        return LYNX_INVALID_ARGUMENT;
    }
    std::size_t shard_bytes = 0u;
    const LynxResult sz_rc = validate_subpacket_bytes(g, subpacket_bytes, &shard_bytes);
    if (sz_rc != LYNX_SUCCESS) {
        return sz_rc;
    }

    if ((io_plan->exact == nullptr && io_plan->exact_cap > 0u) ||
        (io_plan->sources == nullptr && io_plan->sources_cap > 0u) ||
        (io_plan->map == nullptr && io_plan->map_cap > 0u)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (io_plan->exact_count > io_plan->exact_cap ||
        io_plan->source_count > io_plan->sources_cap ||
        io_plan->map_count > io_plan->map_cap) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (io_plan->exact_count == 0u || io_plan->exact == nullptr ||
        (io_plan->sources == nullptr && io_plan->source_count > 0u) ||
        (io_plan->map == nullptr && io_plan->map_count > 0u) ||
        (source_buffers == nullptr) != (source_buffer_count == 0u)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (source_buffer_count != io_plan->source_count) {
        return LYNX_INVALID_ARGUMENT;
    }

    /* Pre-validate optional A3 leaf auth structs BEFORE reading payload buffers. */
    if (helper_auth != nullptr) {
        const LynxResult hrc = precheck_leaf_auth(helper_auth, io_plan->exact_count);
        if (hrc != LYNX_SUCCESS) {
            return hrc;
        }
    }
    if (target_auth != nullptr) {
        const LynxResult trc = precheck_leaf_auth(target_auth, num_erased);
        if (trc != LYNX_SUCCESS) {
            return trc;
        }
    }

    AddrSpan er_span{};
    if (!make_array_span(erased_nodes, static_cast<std::size_t>(num_erased), sizeof(uint32_t), &er_span)) {
        return LYNX_OVERFLOW;
    }

    uint8_t is_erased[kClayMaxMotherN];
    std::memset(is_erased, 0, sizeof(is_erased));
    for (uint32_t i = 0u; i < num_erased; ++i) {
        if (erased_nodes[i] >= g.n_real) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (is_erased[erased_nodes[i]] != 0u) {
            return LYNX_DUPLICATE;
        }
        is_erased[erased_nodes[i]] = 1u;
    }

    /* Validate spans & non-overlap for workspace, metadata, outputs, and source buffers. */
    AddrSpan ws_span{};
    AddrSpan plan_span{};
    AddrSpan io_span{};
    AddrSpan out_arr_span{};
    if (!make_span(workspace, workspace_bytes, &ws_span) ||
        !make_span(plan, sizeof(ClayEnginePlan), &plan_span) ||
        !make_span(io_plan, sizeof(lynx_internal::io::CoalesceOutputs), &io_span) ||
        !make_array_span(out_recovered, static_cast<std::size_t>(num_erased), sizeof(uint8_t*), &out_arr_span)) {
        return LYNX_OVERFLOW;
    }
    if (spans_overlap(ws_span, plan_span) ||
        spans_overlap(ws_span, io_span) ||
        spans_overlap(ws_span, er_span) ||
        spans_overlap(ws_span, out_arr_span)) {
        return LYNX_OVERLAP;
    }

    AddrSpan out_spans[kClayMaxR];
    for (uint32_t i = 0u; i < num_erased; ++i) {
        if (!out_recovered[i]) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!make_span(out_recovered[i], shard_bytes, &out_spans[i])) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(out_spans[i], ws_span) ||
            spans_overlap(out_spans[i], plan_span) ||
            spans_overlap(out_spans[i], io_span) ||
            spans_overlap(out_spans[i], er_span) ||
            spans_overlap(out_spans[i], out_arr_span)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t j = 0u; j < i; ++j) {
            if (spans_overlap(out_spans[i], out_spans[j])) {
                return LYNX_OVERLAP;
            }
        }
    }

    /* Validate exact[] / sources[] / map[] / source_buffers[] / auth->leaves metadata spans. */
    {
        std::size_t ex_bytes = 0u, src_bytes = 0u, mp_bytes = 0u, sb_arr_bytes = 0u;
        AddrSpan ex_sp{}, src_sp{}, mp_sp{}, sb_arr_sp{};
        if (!checked_mul_sz(io_plan->exact_count, sizeof(lynx_range_t), &ex_bytes) ||
            !checked_mul_sz(io_plan->source_count, sizeof(lynx_source_t), &src_bytes) ||
            !checked_mul_sz(io_plan->map_count, sizeof(lynx_piece_t), &mp_bytes) ||
            !checked_mul_sz(source_buffer_count, sizeof(lynx_ro_t), &sb_arr_bytes) ||
            !make_span(io_plan->exact, ex_bytes, &ex_sp) ||
            !make_span(io_plan->sources, src_bytes, &src_sp) ||
            !make_span(io_plan->map, mp_bytes, &mp_sp) ||
            !make_span(source_buffers, sb_arr_bytes, &sb_arr_sp)) {
            return LYNX_OVERFLOW;
        }
        const AddrSpan meta_list[4] = { ex_sp, src_sp, mp_sp, sb_arr_sp };
        for (std::size_t m = 0u; m < 4u; ++m) {
            if (spans_overlap(meta_list[m], ws_span)) {
                return LYNX_OVERLAP;
            }
            for (uint32_t i = 0u; i < num_erased; ++i) {
                if (spans_overlap(meta_list[m], out_spans[i])) {
                    return LYNX_OVERLAP;
                }
            }
        }
    }

    if (helper_auth != nullptr) {
        std::size_t hl_bytes = 0u;
        AddrSpan ha_span{}, hl_span{};
        if (!checked_mul_sz(helper_auth->leaf_count, sizeof(lynx_leaf_t), &hl_bytes) ||
            !make_span(helper_auth, sizeof(lynx_integrity_t), &ha_span) ||
            !make_span(helper_auth->leaves, hl_bytes, &hl_span)) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(ha_span, ws_span) || spans_overlap(hl_span, ws_span)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t i = 0u; i < num_erased; ++i) {
            if (spans_overlap(ha_span, out_spans[i]) || spans_overlap(hl_span, out_spans[i])) {
                return LYNX_OVERLAP;
            }
        }
    }
    if (target_auth != nullptr) {
        std::size_t tl_bytes = 0u;
        AddrSpan ta_span{}, tl_span{};
        if (!checked_mul_sz(target_auth->leaf_count, sizeof(lynx_leaf_t), &tl_bytes) ||
            !make_span(target_auth, sizeof(lynx_integrity_t), &ta_span) ||
            !make_span(target_auth->leaves, tl_bytes, &tl_span)) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(ta_span, ws_span) || spans_overlap(tl_span, ws_span)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t i = 0u; i < num_erased; ++i) {
            if (spans_overlap(ta_span, out_spans[i]) || spans_overlap(tl_span, out_spans[i])) {
                return LYNX_OVERLAP;
            }
        }
    }

    for (std::size_t b = 0u; b < source_buffer_count; ++b) {
        if (io_plan->sources[b].len > static_cast<uint64_t>(SIZE_MAX)) {
            return LYNX_OVERFLOW;
        }
        if (source_buffers[b].bytes != static_cast<std::size_t>(io_plan->sources[b].len)) {
            return LYNX_INVALID_SIZE;
        }
        if (source_buffers[b].bytes > 0u && source_buffers[b].data == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        AddrSpan sb_span{};
        if (!make_span(source_buffers[b].data, source_buffers[b].bytes, &sb_span)) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(sb_span, ws_span)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t i = 0u; i < num_erased; ++i) {
            if (spans_overlap(sb_span, out_spans[i])) {
                return LYNX_OVERLAP;
            }
        }
    }

    /* Validate exact[] ranges, required coverage, and source/map binding BEFORE touching workspace. */
    const std::size_t exact_count = io_plan->exact_count;
    const std::size_t map_count   = io_plan->map_count;
    for (std::size_t s = 0u; s < exact_count; ++s) {
        const lynx_range_t& ex = io_plan->exact[s];
        if (ex.node >= g.n_real || is_erased[ex.node] != 0u ||
            ex.role != LYNX_STORED || ex.len == 0u) {
            return LYNX_BAD_SLICE;
        }
        if (ex.off > static_cast<uint64_t>(shard_bytes) ||
            ex.len > static_cast<uint64_t>(shard_bytes) - ex.off) {
            return LYNX_BAD_SLICE;
        }
        if ((ex.off % static_cast<uint64_t>(subpacket_bytes)) != 0u ||
            (ex.len % static_cast<uint64_t>(subpacket_bytes)) != 0u) {
            return LYNX_BAD_SLICE;
        }
    }
    if (num_erased == 1u) {
        const LynxResult ex_rc = validate_single_repair_exact_ranges(
            plan, erased_nodes[0], io_plan->exact, exact_count, subpacket_bytes);
        if (ex_rc != LYNX_SUCCESS) {
            return ex_rc;
        }
    } else {
        uint8_t seen_node[kClayMaxMotherN];
        std::memset(seen_node, 0, sizeof(seen_node));
        for (std::size_t s = 0u; s < exact_count; ++s) {
            const lynx_range_t& ex = io_plan->exact[s];
            if (ex.off != 0u || ex.len != static_cast<uint64_t>(shard_bytes)) {
                return LYNX_BAD_SLICE;
            }
            if (seen_node[ex.node] != 0u) {
                return LYNX_BAD_SLICE;
            }
            seen_node[ex.node] = 1u;
        }
        for (uint32_t h = 0u; h < g.n_real; ++h) {
            if (is_erased[h] == 0u && seen_node[h] == 0u) {
                return LYNX_NEED_MORE_DATA;
            }
        }
    }
    struct RegionAffine {
        uint32_t node;
        uint32_t region;
        uint64_t abs_delta;
        bool     dev_ge_log;
    };
    RegionAffine seen_regions[64];
    std::size_t  seen_region_count = 0u;

    for (std::size_t k = 0u; k < map_count; ++k) {
        const lynx_piece_t& mp = io_plan->map[k];
        if (mp.slot >= exact_count || mp.len == 0u) {
            return LYNX_BAD_SLICE;
        }
        const lynx_range_t& ex = io_plan->exact[mp.slot];
        if (mp.slot_off > ex.len || mp.len > ex.len - mp.slot_off) {
            return LYNX_BAD_SLICE;
        }
        if (mp.buffer != LYNX_ZERO) {
            if (mp.buffer >= source_buffer_count) {
                return LYNX_BAD_SLICE;
            }
            const lynx_source_t& src = io_plan->sources[mp.buffer];
            if (src.kind != LYNX_READ && src.kind != LYNX_RESIDENT) {
                return LYNX_BAD_SLICE;
            }
            if (src.kind == LYNX_RESIDENT && src.region != LYNX_NONE) {
                return LYNX_BAD_SLICE;
            }
            if (src.len == 0u || src.off > UINT64_MAX - src.len) {
                return LYNX_BAD_SLICE;
            }
            if (src.node != ex.node) {
                return LYNX_BAD_SLICE;
            }
            if (mp.buffer_off > src.len || mp.len > src.len - mp.buffer_off) {
                return LYNX_BAD_SLICE;
            }
            if (src.off > UINT64_MAX - mp.buffer_off ||
                ex.off > UINT64_MAX - mp.slot_off) {
                return LYNX_BAD_SLICE;
            }
            const uint64_t dev_pos = src.off + mp.buffer_off;
            const uint64_t log_pos = ex.off + mp.slot_off;
            if (src.region == LYNX_NONE) {
                if (dev_pos != log_pos) {
                    return LYNX_BAD_SLICE;
                }
            } else {
                /*
                 * Every piece referencing the same (src.node, src.region) must
                 * obey a single constant signed affine device-to-logical offset
                 * translation: dev_pos - log_pos == region.base - region.node_off.
                 */
                const bool     dev_ge = (dev_pos >= log_pos);
                const uint64_t delta  = dev_ge ? (dev_pos - log_pos) : (log_pos - dev_pos);
                bool matched = false;
                for (std::size_t ri = 0u; ri < seen_region_count; ++ri) {
                    if (seen_regions[ri].node == src.node &&
                        seen_regions[ri].region == src.region) {
                        if (seen_regions[ri].dev_ge_log != dev_ge ||
                            seen_regions[ri].abs_delta != delta) {
                            return LYNX_BAD_SLICE;
                        }
                        matched = true;
                        break;
                    }
                }
                if (!matched) {
                    if (seen_region_count < 64u) {
                        seen_regions[seen_region_count++] = {
                            src.node, src.region, delta, dev_ge
                        };
                    } else {
                        for (std::size_t j = 0u; j < k; ++j) {
                            const lynx_piece_t& prev_mp = io_plan->map[j];
                            if (prev_mp.buffer == LYNX_ZERO) {
                                continue;
                            }
                            const lynx_source_t& prev_src = io_plan->sources[prev_mp.buffer];
                            if (prev_src.node == src.node && prev_src.region == src.region) {
                                const lynx_range_t& prev_ex = io_plan->exact[prev_mp.slot];
                                const uint64_t p_dev = prev_src.off + prev_mp.buffer_off;
                                const uint64_t p_log = prev_ex.off + prev_mp.slot_off;
                                const bool     p_ge  = (p_dev >= p_log);
                                const uint64_t p_del = p_ge ? (p_dev - p_log) : (p_log - p_dev);
                                if (p_ge != dev_ge || p_del != delta) {
                                    return LYNX_BAD_SLICE;
                                }
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    WorkspaceArena arena = make_arena(workspace, workspace_bytes);
    lynx_ro_t* exact_ro = arena_alloc_ro_slices(arena, exact_count);
    if (!exact_ro) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    /*
     * Fast O(exact + map) check for canonical sorted map[] (emitted by A2);
     * unsorted caller-supplied map[] falls back to O(map^2) worst-case when
     * slots are heavily fragmented across pieces.
     */
    bool map_sorted = true;
    for (std::size_t k = 1u; k < map_count; ++k) {
        const lynx_piece_t& prev = io_plan->map[k - 1u];
        const lynx_piece_t& cur  = io_plan->map[k];
        if (cur.slot < prev.slot) {
            map_sorted = false;
            break;
        }
        if (cur.slot == prev.slot && cur.slot_off < prev.slot_off + prev.len) {
            map_sorted = false;
            break;
        }
    }

    /* Verify exact partition of every exact[s] and build zero-copy or stitched views. */
    std::size_t total_matched_pieces = 0u;
    std::size_t sorted_k = 0u;
    for (std::size_t s = 0u; s < exact_count; ++s) {
        const lynx_range_t& ex = io_plan->exact[s];
        uint64_t    cursor     = 0u;
        std::size_t slot_cnt   = 0u;
        std::size_t first_idx  = SIZE_MAX;

        if (map_sorted) {
            first_idx = sorted_k;
            while (sorted_k < map_count && io_plan->map[sorted_k].slot == s) {
                const lynx_piece_t& mp = io_plan->map[sorted_k];
                if (mp.slot_off != cursor || mp.len > ex.len - cursor) {
                    return LYNX_BAD_SLICE;
                }
                cursor += mp.len;
                ++slot_cnt;
                ++sorted_k;
            }
            if (cursor != ex.len) {
                return LYNX_BAD_SLICE;
            }
            total_matched_pieces += slot_cnt;

            if (slot_cnt == 1u && io_plan->map[first_idx].buffer != LYNX_ZERO) {
                const lynx_piece_t& mp = io_plan->map[first_idx];
                const uint8_t* base = static_cast<const uint8_t*>(source_buffers[mp.buffer].data);
                exact_ro[s].data  = base + static_cast<std::size_t>(mp.buffer_off);
                exact_ro[s].bytes = static_cast<std::size_t>(ex.len);
            } else {
                uint8_t* stitch = arena_alloc_bytes(arena, static_cast<std::size_t>(ex.len));
                if (!stitch) {
                    return LYNX_WORKSPACE_TOO_SMALL;
                }
                for (std::size_t k = first_idx; k < first_idx + slot_cnt; ++k) {
                    const lynx_piece_t& mp = io_plan->map[k];
                    uint8_t* dst = stitch + static_cast<std::size_t>(mp.slot_off);
                    const std::size_t plen = static_cast<std::size_t>(mp.len);
                    if (mp.buffer == LYNX_ZERO) {
                        std::memset(dst, 0, plen);
                    } else {
                        const uint8_t* src = static_cast<const uint8_t*>(source_buffers[mp.buffer].data) +
                                             static_cast<std::size_t>(mp.buffer_off);
                        std::memcpy(dst, src, plen);
                    }
                }
                exact_ro[s].data  = stitch;
                exact_ro[s].bytes = static_cast<std::size_t>(ex.len);
            }
        } else {
            while (cursor < ex.len) {
                std::size_t found = SIZE_MAX;
                for (std::size_t k = 0u; k < map_count; ++k) {
                    const lynx_piece_t& mp = io_plan->map[k];
                    if (mp.slot == s && mp.slot_off == cursor) {
                        if (found != SIZE_MAX) {
                            return LYNX_BAD_SLICE; /* Duplicate / overlapping piece */
                        }
                        found = k;
                    }
                }
                if (found == SIZE_MAX) {
                    return LYNX_BAD_SLICE; /* Hole in exact[s] coverage */
                }
                const lynx_piece_t& mp = io_plan->map[found];
                if (mp.len > ex.len - cursor) {
                    return LYNX_BAD_SLICE;
                }
                if (slot_cnt == 0u) {
                    first_idx = found;
                }
                cursor += mp.len;
                ++slot_cnt;
            }
            total_matched_pieces += slot_cnt;

            if (slot_cnt == 1u && io_plan->map[first_idx].buffer != LYNX_ZERO) {
                const lynx_piece_t& mp = io_plan->map[first_idx];
                const uint8_t* base = static_cast<const uint8_t*>(source_buffers[mp.buffer].data);
                exact_ro[s].data  = base + static_cast<std::size_t>(mp.buffer_off);
                exact_ro[s].bytes = static_cast<std::size_t>(ex.len);
            } else {
                uint8_t* stitch = arena_alloc_bytes(arena, static_cast<std::size_t>(ex.len));
                if (!stitch) {
                    return LYNX_WORKSPACE_TOO_SMALL;
                }
                for (std::size_t k = 0u; k < map_count; ++k) {
                    const lynx_piece_t& mp = io_plan->map[k];
                    if (mp.slot != s) {
                        continue;
                    }
                    uint8_t* dst = stitch + static_cast<std::size_t>(mp.slot_off);
                    const std::size_t plen = static_cast<std::size_t>(mp.len);
                    if (mp.buffer == LYNX_ZERO) {
                        std::memset(dst, 0, plen);
                    } else {
                        const uint8_t* src = static_cast<const uint8_t*>(source_buffers[mp.buffer].data) +
                                             static_cast<std::size_t>(mp.buffer_off);
                        std::memcpy(dst, src, plen);
                    }
                }
                exact_ro[s].data  = stitch;
                exact_ro[s].bytes = static_cast<std::size_t>(ex.len);
            }
        }
    }
    if (total_matched_pieces != map_count) {
        return LYNX_BAD_SLICE; /* Extra overlapping or out-of-range piece in map[] */
    }

    /* Optional A3 "LYNX-LEAF-V1\0" helper leaf verification BEFORE decode (0 output mutations!). */
    if (helper_auth != nullptr) {
        const LynxResult hrc = lynx_internal::integrity::verify_leaf_digests(
            plan->wire_hash, helper_auth, io_plan->exact, exact_ro, exact_count);
        if (hrc != LYNX_SUCCESS) {
            return hrc;
        }
    }

    /* Optional staged buffers for A3 target Verify-Then-Commit. */
    uint8_t* decode_dst[kClayMaxR];
    for (uint32_t i = 0u; i < num_erased; ++i) {
        if (target_auth != nullptr) {
            uint8_t* stg = arena_alloc_bytes(arena, shard_bytes);
            if (!stg) {
                return LYNX_WORKSPACE_TOO_SMALL;
            }
            decode_dst[i] = stg;
        } else {
            decode_dst[i] = out_recovered[i];
        }
    }

    /* Execute 7-ISA SIMD repair/decode using remaining workspace arena. */
    LynxResult dec_rc = LYNX_SUCCESS;
    if (num_erased == 1u) {
        const std::size_t total_slots = static_cast<std::size_t>(g.n_real) * static_cast<std::size_t>(g.alpha);
        const uint8_t** subpkts = arena_alloc_u8_ptrs(arena, total_slots);
        if (!subpkts) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }

        for (std::size_t s = 0u; s < exact_count; ++s) {
            const lynx_range_t& ex = io_plan->exact[s];
            const uint32_t first_slot = static_cast<uint32_t>(ex.off / static_cast<uint64_t>(subpacket_bytes));
            const uint32_t slot_cnt   = static_cast<uint32_t>(ex.len / static_cast<uint64_t>(subpacket_bytes));
            const uint8_t* base       = static_cast<const uint8_t*>(exact_ro[s].data);
            for (uint32_t u = 0u; u < slot_cnt; ++u) {
                const std::size_t idx = static_cast<std::size_t>(ex.node) * g.alpha +
                                        static_cast<std::size_t>(first_slot + u);
                if (subpkts[idx] != nullptr) {
                    return LYNX_BAD_SLICE; /* Duplicate subpacket coverage across exact[] */
                }
                subpkts[idx] = base + static_cast<std::size_t>(u) * subpacket_bytes;
            }
        }

        void*       sub_ws = nullptr;
        std::size_t sub_ws_bytes = 0u;
        arena_remaining(arena, &sub_ws, &sub_ws_bytes);
        if (!sub_ws) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
        dec_rc = repair_single_core(
            plan, erased_nodes[0], subpkts, nullptr,
            decode_dst[0], subpacket_bytes, sub_ws, sub_ws_bytes);
    } else {
        const uint8_t* in_shards[kClayMaxMotherN];
        for (uint32_t i = 0u; i < kClayMaxMotherN; ++i) {
            in_shards[i] = nullptr;
        }
        for (std::size_t s = 0u; s < exact_count; ++s) {
            const lynx_range_t& ex = io_plan->exact[s];
            if (ex.off == 0u && ex.len == static_cast<uint64_t>(shard_bytes)) {
                if (in_shards[ex.node] != nullptr) {
                    return LYNX_BAD_SLICE;
                }
                in_shards[ex.node] = static_cast<const uint8_t*>(exact_ro[s].data);
            }
        }
        for (uint32_t h = 0u; h < g.n_real; ++h) {
            if (is_erased[h] == 0u && in_shards[h] == nullptr) {
                return LYNX_NEED_MORE_DATA;
            }
        }
        void*       sub_ws = nullptr;
        std::size_t sub_ws_bytes = 0u;
        arena_remaining(arena, &sub_ws, &sub_ws_bytes);
        if (!sub_ws) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
        dec_rc = clay_engine_decode(
            plan, erased_nodes, num_erased, in_shards,
            decode_dst, subpacket_bytes, sub_ws, sub_ws_bytes);
    }

    if (dec_rc != LYNX_SUCCESS) {
        return dec_rc;
    }

    /* Optional A3 target Verify-Then-Commit in canonical ascending node order. */
    if (target_auth != nullptr) {
        uint32_t order[kClayMaxR];
        for (uint32_t i = 0u; i < num_erased; ++i) {
            order[i] = i;
        }
        for (uint32_t i = 1u; i < num_erased; ++i) {
            const uint32_t key = order[i];
            uint32_t j = i;
            while (j > 0u && erased_nodes[order[j - 1u]] > erased_nodes[key]) {
                order[j] = order[j - 1u];
                --j;
            }
            order[j] = key;
        }

        lynx_range_t target_ranges[kClayMaxR];
        lynx_ro_t    staged_ro[kClayMaxR];
        lynx_rw_t    caller_rw[kClayMaxR];
        for (uint32_t i = 0u; i < num_erased; ++i) {
            const uint32_t idx = order[i];
            target_ranges[i].node = erased_nodes[idx];
            target_ranges[i].role = LYNX_STORED;
            target_ranges[i].off  = 0u;
            target_ranges[i].len  = static_cast<uint64_t>(shard_bytes);
            staged_ro[i].data     = decode_dst[idx];
            staged_ro[i].bytes    = shard_bytes;
            caller_rw[i].data     = out_recovered[idx];
            caller_rw[i].bytes    = shard_bytes;
        }
        return lynx_internal::integrity::verify_and_commit_leaves(
            plan->wire_hash, target_auth, target_ranges, staged_ro, caller_rw, num_erased);
    }

    return LYNX_SUCCESS;
}

/* ========================================================================== */
/* 5. 7-ISA Cache-Blocked Multi-Node MDS Erasure Decode                       */
/* ========================================================================== */

LynxResult clay_engine_decode(
    const ClayEnginePlan* plan,
    const uint32_t*       erased_nodes,
    uint32_t              num_erased,
    const uint8_t* const* in_shards,
    uint8_t* const*       out_recovered,
    std::size_t           subpacket_bytes,
    void*                 workspace,
    std::size_t           workspace_bytes) noexcept {
    if (!engine_plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (!erased_nodes || !in_shards || !out_recovered || !workspace) {
        return LYNX_INVALID_ARGUMENT;
    }
    const ClayGeometry& g = plan->base.geom;
    if (num_erased == 0u || num_erased > g.r) {
        return LYNX_INVALID_ARGUMENT;
    }
    std::size_t shard_bytes = 0u;
    LynxResult rc = validate_subpacket_bytes(g, subpacket_bytes, &shard_bytes);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    const std::size_t need_ws = clay_engine_workspace_bytes(plan, CLAY_ENGINE_OP_DECODE, 0u);
    if (need_ws == 0u) {
        return LYNX_OVERFLOW;
    }
    if (workspace_bytes < need_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    AddrSpan er_span{};
    if (!make_array_span(erased_nodes, static_cast<std::size_t>(num_erased), sizeof(uint32_t), &er_span)) {
        return LYNX_OVERFLOW;
    }

    uint8_t is_erased_ext[kClayMaxMotherN];
    uint8_t is_erased_mother[kClayMaxMotherN];
    uint8_t erased_slot[kClayMaxMotherN];
    std::memset(is_erased_ext, 0, sizeof(is_erased_ext));
    std::memset(is_erased_mother, 0, sizeof(is_erased_mother));
    std::memset(erased_slot, 0xFF, sizeof(erased_slot));

    for (uint32_t i = 0u; i < num_erased; ++i) {
        const uint32_t e = erased_nodes[i];
        if (e >= g.n_real) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (is_erased_ext[e] != 0u) {
            return LYNX_DUPLICATE;
        }
        is_erased_ext[e] = 1u;
        const uint32_t em = clay_external_to_mother(g, e);
        is_erased_mother[em] = 1u;
        erased_slot[em] = static_cast<uint8_t>(i);
    }

    AddrSpan ws_span{};
    AddrSpan plan_span{};
    AddrSpan in_arr_span{};
    AddrSpan out_arr_span{};
    if (!make_span(workspace, workspace_bytes, &ws_span) ||
        !make_span(plan, sizeof(ClayEnginePlan), &plan_span) ||
        !make_array_span(in_shards, static_cast<std::size_t>(g.n_real), sizeof(const uint8_t*), &in_arr_span) ||
        !make_array_span(out_recovered, static_cast<std::size_t>(num_erased), sizeof(uint8_t*), &out_arr_span)) {
        return LYNX_OVERFLOW;
    }
    if (spans_overlap(ws_span, plan_span) ||
        spans_overlap(ws_span, er_span) ||
        spans_overlap(ws_span, in_arr_span) ||
        spans_overlap(ws_span, out_arr_span)) {
        return LYNX_OVERLAP;
    }

    AddrSpan out_spans[kClayMaxR];
    for (uint32_t i = 0u; i < num_erased; ++i) {
        if (!out_recovered[i]) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (!make_span(out_recovered[i], shard_bytes, &out_spans[i])) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(out_spans[i], ws_span) ||
            spans_overlap(out_spans[i], plan_span) ||
            spans_overlap(out_spans[i], er_span) ||
            spans_overlap(out_spans[i], in_arr_span) ||
            spans_overlap(out_spans[i], out_arr_span)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t j = 0u; j < i; ++j) {
            if (spans_overlap(out_spans[i], out_spans[j])) {
                return LYNX_OVERLAP;
            }
        }
    }
    for (uint32_t s = 0u; s < g.n_real; ++s) {
        if (is_erased_ext[s] != 0u) {
            continue;
        }
        if (!in_shards[s]) {
            return LYNX_NEED_MORE_DATA;
        }
        AddrSpan in_sp{};
        if (!make_span(in_shards[s], shard_bytes, &in_sp)) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(in_sp, ws_span)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t i = 0u; i < num_erased; ++i) {
            if (spans_overlap(in_sp, out_spans[i])) {
                return LYNX_OVERLAP;
            }
        }
    }

    WorkspaceArena arena = make_arena(workspace, workspace_bytes);
    LayoutMaps maps{};
    rc = build_layout_maps(g, arena, &maps);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }

    uint32_t mother_to_ext[kClayMaxMotherN];
    build_mother_to_ext(g, mother_to_ext);

    const lynx_internal::KernelTable* kt  = plan->kt;
    const ClayKernelTable*            ckt = plan->ckt;
    const uint32_t q     = g.r;
    const uint32_t t     = g.t;
    const uint32_t alpha = g.alpha;
    const uint32_t n_m   = g.n_mother;
    const uint32_t k0    = g.k0;
    const uint8_t  c     = g.coupling_c;
    const uint8_t  c1    = static_cast<uint8_t>(1u ^ c);

    /* ---------------- Profile 101: SHARED16 Dual 7-ISA SIMD Matvec ---------------- */
    if (g.profile == LYNX_CLAY_SHARED16) {
        uint8_t* aug_buf  = arena_alloc_bytes(arena, 64u * 128u);
        uint8_t* left_inv = arena_alloc_bytes(arena, 64u * 64u);
        uint8_t* syn_buf  = arena_alloc_bytes(arena, 64u * kShared16DecStrip);
        uint8_t* bz_buf   = arena_alloc_bytes(arena, static_cast<std::size_t>(n_m) * kShared16DecStrip);
        if (!aug_buf || !left_inv || !syn_buf || !bz_buf) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
        if (!build_shared16_left_inverse(plan->base, erased_nodes, num_erased, aug_buf, left_inv)) {
            return LYNX_UNCORRECTABLE;
        }

        const uint32_t k_cols = 16u * num_erased;
        uint8_t*       syn_ptrs[64];
        const uint8_t* syn_ro_ptrs[64];
        for (uint32_t r = 0u; r < 64u; ++r) {
            syn_ptrs[r]    = syn_buf + static_cast<std::size_t>(r) * kShared16DecStrip;
            syn_ro_ptrs[r] = syn_ptrs[r];
        }

        for (std::size_t off = 0u; off < subpacket_bytes; off += kShared16DecStrip) {
            const std::size_t len = (subpacket_bytes - off < kShared16DecStrip)
                                        ? (subpacket_bytes - off)
                                        : kShared16DecStrip;

            for (uint32_t z = 0u; z < 16u; ++z) {
                const uint8_t* active_in[kClayMaxMotherN];
                uint32_t       active_m[kClayMaxMotherN];
                std::size_t    n_active = 0u;

                for (uint32_t grp = 0u; grp < t; ++grp) {
                    const uint32_t sh = 2u * (grp & 1u);
                    const uint32_t zd = (z >> sh) & 3u;
                    for (uint32_t u = 0u; u < 4u; ++u) {
                        const uint32_t m1   = (grp << 2u) | u;
                        const uint32_t ext1 = mother_to_ext[m1];
                        const uint8_t* p1   = (ext1 != UINT32_MAX && !is_erased_mother[m1])
                            ? (in_shards[ext1] +
                               static_cast<std::size_t>(map_l2p(maps, ext1, z)) * subpacket_bytes + off)
                            : nullptr;
                        if (u == zd) {
                            if (p1 != nullptr) {
                                active_in[n_active] = p1;
                                active_m[n_active]  = m1;
                                ++n_active;
                            }
                        } else {
                            const uint32_t zc   = (z & ~(3u << sh)) | (u << sh);
                            const uint32_t mc   = (grp << 2u) | zd;
                            const uint32_t ext2 = mother_to_ext[mc];
                            const uint8_t* p2   = (ext2 != UINT32_MAX && !is_erased_mother[mc])
                                ? (in_shards[ext2] +
                                   static_cast<std::size_t>(map_l2p(maps, ext2, zc)) * subpacket_bytes + off)
                                : nullptr;
                            if (p1 == nullptr && p2 == nullptr) {
                                continue;
                            }
                            uint8_t* dst = bz_buf + static_cast<std::size_t>(m1) * kShared16DecStrip;
                            if (p1 != nullptr && p2 != nullptr) {
                                ckt->couple_one(dst, p1, p2, c, len);
                            } else if (p1 != nullptr) {
                                kt->gf8_mul(dst, p1, c1, len);
                            } else {
                                kt->gf8_mul(dst, p2, c, len);
                            }
                            active_in[n_active] = dst;
                            active_m[n_active]  = m1;
                            ++n_active;
                        }
                    }
                }

                if (n_active == 0u) {
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        std::memset(syn_ptrs[4u * z + r], 0, len);
                    }
                } else {
                    uint8_t v_act[4u * kClayMaxMotherN];
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        for (std::size_t col = 0u; col < n_active; ++col) {
                            v_act[static_cast<std::size_t>(r) * n_active + col] =
                                plan->base.v_raw[r][active_m[col]];
                        }
                    }
                    kt->gf8_matvec(v_act, 4u, n_active, active_in, &syn_ptrs[4u * z], len, false);
                }
            }

            uint8_t* out_ptrs[64];
            for (uint32_t ei = 0u; ei < num_erased; ++ei) {
                for (uint32_t z = 0u; z < 16u; ++z) {
                    const uint32_t pslot = map_l2p(maps, erased_nodes[ei], z);
                    out_ptrs[ei * 16u + z] = out_recovered[ei] +
                        static_cast<std::size_t>(pslot) * subpacket_bytes + off;
                }
            }
            kt->gf8_matvec(left_inv, k_cols, 64u, syn_ro_ptrs, out_ptrs, len, false);
        }

        return LYNX_SUCCESS;
    }

    /* --------- Profile 100: Score-Ordered Clay MDS Solver (P0-FIX-2) --------- */
    const std::size_t strip = static_cast<std::size_t>(plan->strip_bytes);
    uint16_t* plane_order    = arena_alloc_u16(arena, alpha);
    uint8_t*  a_erased_known = arena_alloc_bytes(arena, static_cast<std::size_t>(num_erased) * alpha);
    uint8_t*  b_erased_known = arena_alloc_bytes(arena, static_cast<std::size_t>(num_erased) * alpha);
    uint8_t*  b_erased_buf   = arena_alloc_bytes(arena, static_cast<std::size_t>(num_erased) * alpha * strip);
    uint8_t*  b_cur_buf      = arena_alloc_bytes(arena, static_cast<std::size_t>(n_m) * strip);
    uint8_t*  rhs_buf        = arena_alloc_bytes(arena, static_cast<std::size_t>(q) * strip);
    if (!plane_order || !a_erased_known || !b_erased_known || !b_erased_buf || !b_cur_buf || !rhs_buf) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    build_clay100_score_order(plan->base, is_erased_mother, plane_order);
    if (!clay100_dry_run_solvable(
            plan->base, is_erased_mother, erased_slot, num_erased,
            plane_order, a_erased_known, b_erased_known)) {
        return LYNX_UNCORRECTABLE;
    }

    const uint8_t inv_c1   = gf_inv(c1);
    const uint8_t inv_c1_c = gf_mul(inv_c1, c);

    uint8_t*       rhs_ptrs[kClayMaxR];
    const uint8_t* rhs_ro_ptrs[kClayMaxR];
    for (uint32_t r = 0u; r < q; ++r) {
        rhs_ptrs[r]    = rhs_buf + static_cast<std::size_t>(r) * strip;
        rhs_ro_ptrs[r] = rhs_ptrs[r];
    }

    for (std::size_t off = 0u; off < subpacket_bytes; off += strip) {
        const std::size_t len = (subpacket_bytes - off < strip)
                                    ? (subpacket_bytes - off)
                                    : strip;
        std::memset(a_erased_known, 0, static_cast<std::size_t>(num_erased) * alpha);
        std::memset(b_erased_known, 0, static_cast<std::size_t>(num_erased) * alpha);

        for (uint32_t pi = 0u; pi < alpha; ++pi) {
            const uint32_t z = static_cast<uint32_t>(plane_order[pi]);
            uint8_t        b_known_cur[kClayMaxMotherN];
            const uint8_t* b_cur_ptr[kClayMaxMotherN];
            std::memset(b_known_cur, 0, n_m);
            for (uint32_t i = 0u; i < n_m; ++i) {
                b_cur_ptr[i] = nullptr;
            }

            /* Step 1: Populate known B[m, z] on current plane z. */
            for (uint32_t grp = 0u; grp < t; ++grp) {
                const uint32_t zd = plane_digit(plan->base, z, grp);
                for (uint32_t j = 0u; j < q; ++j) {
                    const uint32_t m = grp * q + j;
                    const bool m_ak = !is_erased_mother[m] ||
                        (a_erased_known[static_cast<std::size_t>(erased_slot[m]) * alpha + z] != 0u);
                    const uint8_t* p1 = nullptr;
                    if (m_ak) {
                        if (is_erased_mother[m]) {
                            const uint32_t ei = erased_slot[m];
                            p1 = out_recovered[ei] +
                                 static_cast<std::size_t>(map_l2p(maps, erased_nodes[ei], z)) *
                                     subpacket_bytes + off;
                        } else if (mother_to_ext[m] != UINT32_MAX) {
                            const uint32_t ext1 = mother_to_ext[m];
                            p1 = in_shards[ext1] +
                                 static_cast<std::size_t>(map_l2p(maps, ext1, z)) *
                                     subpacket_bytes + off;
                        }
                    }

                    if (j == zd) {
                        if (m_ak) {
                            b_cur_ptr[m]   = p1; /* nullptr => virtual zero */
                            b_known_cur[m] = 1u;
                        }
                    } else {
                        const uint32_t zc = plane_replace_digit(plan->base, z, grp, zd, j);
                        const uint32_t mc = grp * q + zd;
                        const bool mc_ak = !is_erased_mother[mc] ||
                            (a_erased_known[static_cast<std::size_t>(erased_slot[mc]) * alpha + zc] != 0u);
                        if (m_ak && mc_ak) {
                            const uint8_t* p2 = nullptr;
                            if (is_erased_mother[mc]) {
                                const uint32_t ei = erased_slot[mc];
                                p2 = out_recovered[ei] +
                                     static_cast<std::size_t>(map_l2p(maps, erased_nodes[ei], zc)) *
                                         subpacket_bytes + off;
                            } else if (mother_to_ext[mc] != UINT32_MAX) {
                                const uint32_t ext2 = mother_to_ext[mc];
                                p2 = in_shards[ext2] +
                                     static_cast<std::size_t>(map_l2p(maps, ext2, zc)) *
                                         subpacket_bytes + off;
                            }
                            uint8_t* dst = b_cur_buf + static_cast<std::size_t>(m) * strip;
                            if (p1 != nullptr && p2 != nullptr) {
                                ckt->couple_one(dst, p1, p2, c, len);
                                b_cur_ptr[m] = dst;
                            } else if (p1 != nullptr) {
                                kt->gf8_mul(dst, p1, c1, len);
                                b_cur_ptr[m] = dst;
                            } else if (p2 != nullptr) {
                                kt->gf8_mul(dst, p2, c, len);
                                b_cur_ptr[m] = dst;
                            } else {
                                b_cur_ptr[m] = nullptr;
                            }
                            b_known_cur[m] = 1u;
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
                if (b_known_cur[m] == 0u) {
                    if (m < k0) {
                        u_data[n_ud++] = m;
                    } else {
                        u_par[n_up++] = m;
                        par_erased[m - k0] = true;
                    }
                }
            }

            /* Step 3 (P0-FIX-2): Solve a x a Cauchy block via surviving parity rows. */
            if (n_ud > 0u) {
                uint32_t surv_rows[kClayMaxR];
                uint32_t n_sr = 0u;
                for (uint32_t r = 0u; r < q && n_sr < n_ud; ++r) {
                    if (!par_erased[r]) {
                        surv_rows[n_sr++] = r;
                    }
                }
                const uint8_t* active_in[kClayMaxMotherN];
                uint32_t       active_m[kClayMaxMotherN];
                std::size_t    n_active = 0u;
                for (uint32_t m = 0u; m < n_m; ++m) {
                    if (b_known_cur[m] != 0u && b_cur_ptr[m] != nullptr) {
                        active_in[n_active] = b_cur_ptr[m];
                        active_m[n_active]  = m;
                        ++n_active;
                    }
                }
                if (n_active == 0u) {
                    for (uint32_t ri = 0u; ri < n_ud; ++ri) {
                        std::memset(rhs_ptrs[ri], 0, len);
                    }
                } else {
                    uint8_t h_known[kClayMaxR * kClayMaxMotherN];
                    for (uint32_t ri = 0u; ri < n_ud; ++ri) {
                        const uint32_t row = surv_rows[ri];
                        for (std::size_t col = 0u; col < n_active; ++col) {
                            h_known[static_cast<std::size_t>(ri) * n_active + col] =
                                plan->base.h_sys[row][active_m[col]];
                        }
                    }
                    kt->gf8_matvec(h_known, n_ud, n_active, active_in, rhs_ptrs, len, false);
                }

                uint8_t mat[kClayMaxR * kClayMaxR]{};
                uint8_t mat_inv[kClayMaxR * kClayMaxR]{};
                for (uint32_t ri = 0u; ri < n_ud; ++ri) {
                    for (uint32_t ci = 0u; ci < n_ud; ++ci) {
                        mat[ri * n_ud + ci] = plan->base.h_sys[surv_rows[ri]][u_data[ci]];
                    }
                }
                (void)gf_invert_small(n_ud, mat, mat_inv);

                uint8_t* sol_ptrs[kClayMaxR];
                for (uint32_t ci = 0u; ci < n_ud; ++ci) {
                    sol_ptrs[ci] = b_cur_buf + static_cast<std::size_t>(u_data[ci]) * strip;
                }
                kt->gf8_matvec(mat_inv, n_ud, n_ud, rhs_ro_ptrs, sol_ptrs, len, false);
                for (uint32_t ci = 0u; ci < n_ud; ++ci) {
                    const uint32_t m = u_data[ci];
                    b_cur_ptr[m]   = sol_ptrs[ci];
                    b_known_cur[m] = 1u;
                }
            }

            /* Step 3b: Compute any erased parity unknowns from their row of H_sys. */
            if (n_up > 0u) {
                const uint8_t* active_in[kClayMaxMotherN];
                uint32_t       active_m[kClayMaxMotherN];
                std::size_t    n_active = 0u;
                for (uint32_t j = 0u; j < k0; ++j) {
                    if (b_cur_ptr[j] != nullptr) {
                        active_in[n_active] = b_cur_ptr[j];
                        active_m[n_active]  = j;
                        ++n_active;
                    }
                }
                uint8_t* par_ptrs[kClayMaxR];
                for (uint32_t ui = 0u; ui < n_up; ++ui) {
                    par_ptrs[ui] = b_cur_buf + static_cast<std::size_t>(u_par[ui]) * strip;
                }
                if (n_active == 0u) {
                    for (uint32_t ui = 0u; ui < n_up; ++ui) {
                        std::memset(par_ptrs[ui], 0, len);
                    }
                } else {
                    uint8_t h_par[kClayMaxR * kClayMaxMotherN];
                    for (uint32_t ui = 0u; ui < n_up; ++ui) {
                        const uint32_t row = u_par[ui] - k0;
                        for (std::size_t col = 0u; col < n_active; ++col) {
                            h_par[static_cast<std::size_t>(ui) * n_active + col] =
                                plan->base.h_sys[row][active_m[col]];
                        }
                    }
                    kt->gf8_matvec(h_par, n_up, n_active, active_in, par_ptrs, len, false);
                }
                for (uint32_t ui = 0u; ui < n_up; ++ui) {
                    const uint32_t m = u_par[ui];
                    b_cur_ptr[m]   = par_ptrs[ui];
                    b_known_cur[m] = 1u;
                }
            }

            /* Step 4: Uncouple all newly solved B[m, z] directly into out_recovered. */
            const uint32_t total_u = n_ud + n_up;
            for (uint32_t ui = 0u; ui < total_u; ++ui) {
                const uint32_t m   = (ui < n_ud) ? u_data[ui] : u_par[ui - n_ud];
                const uint32_t grp = m / q;
                const uint32_t j   = m % q;
                const uint32_t zd  = plane_digit(plan->base, z, grp);
                const uint8_t* bm  = b_cur_buf + static_cast<std::size_t>(m) * strip;

                if (j == zd) {
                    if (is_erased_mother[m]) {
                        const uint32_t ei = erased_slot[m];
                        uint8_t* dst = out_recovered[ei] +
                            static_cast<std::size_t>(map_l2p(maps, erased_nodes[ei], z)) *
                                subpacket_bytes + off;
                        std::memcpy(dst, bm, len);
                        a_erased_known[static_cast<std::size_t>(ei) * alpha + z] = 1u;
                    }
                } else {
                    const uint32_t zc = plane_replace_digit(plan->base, z, grp, zd, j);
                    const uint32_t mc = grp * q + zd;
                    const bool mc_ak = !is_erased_mother[mc] ||
                        (a_erased_known[static_cast<std::size_t>(erased_slot[mc]) * alpha + zc] != 0u);
                    if (mc_ak) {
                        if (is_erased_mother[m]) {
                            const uint32_t ei = erased_slot[m];
                            uint8_t* dst = out_recovered[ei] +
                                static_cast<std::size_t>(map_l2p(maps, erased_nodes[ei], z)) *
                                    subpacket_bytes + off;
                            const uint8_t* p_mc = nullptr;
                            if (is_erased_mother[mc]) {
                                const uint32_t ei_c = erased_slot[mc];
                                p_mc = out_recovered[ei_c] +
                                       static_cast<std::size_t>(map_l2p(maps, erased_nodes[ei_c], zc)) *
                                           subpacket_bytes + off;
                            } else if (mother_to_ext[mc] != UINT32_MAX) {
                                const uint32_t ext_c = mother_to_ext[mc];
                                p_mc = in_shards[ext_c] +
                                       static_cast<std::size_t>(map_l2p(maps, ext_c, zc)) *
                                           subpacket_bytes + off;
                            }
                            if (p_mc != nullptr) {
                                ckt->lincomb2(dst, bm, inv_c1, p_mc, inv_c1_c, len);
                            } else {
                                kt->gf8_mul(dst, bm, inv_c1, len);
                            }
                            a_erased_known[static_cast<std::size_t>(ei) * alpha + z] = 1u;
                        }
                    } else if (is_erased_mother[mc] &&
                               b_erased_known[static_cast<std::size_t>(erased_slot[mc]) * alpha + zc] != 0u) {
                        const uint32_t ei_c = erased_slot[mc];
                        const uint8_t* b_mc = b_erased_buf +
                            (static_cast<std::size_t>(ei_c) * alpha + zc) * strip;
                        uint8_t* dst_mc = out_recovered[ei_c] +
                            static_cast<std::size_t>(map_l2p(maps, erased_nodes[ei_c], zc)) *
                                subpacket_bytes + off;
                        if (is_erased_mother[m]) {
                            const uint32_t ei = erased_slot[m];
                            uint8_t* dst_m = out_recovered[ei] +
                                static_cast<std::size_t>(map_l2p(maps, erased_nodes[ei], z)) *
                                    subpacket_bytes + off;
                            ckt->couple_pair(dst_m, dst_mc, bm, b_mc, c, len);
                            a_erased_known[static_cast<std::size_t>(ei) * alpha + z] = 1u;
                        } else {
                            /* m is a surviving shard (read-only); recover only mc directly. */
                            ckt->couple_one(dst_mc, b_mc, bm, c, len);
                        }
                        a_erased_known[static_cast<std::size_t>(ei_c) * alpha + zc] = 1u;
                    } else if (is_erased_mother[m]) {
                        const uint32_t ei = erased_slot[m];
                        std::memcpy(
                            b_erased_buf + (static_cast<std::size_t>(ei) * alpha + z) * strip,
                            bm,
                            len);
                        b_erased_known[static_cast<std::size_t>(ei) * alpha + z] = 1u;
                    }
                }
            }
        }
    }

    return LYNX_SUCCESS;
}

/* ========================================================================== */
/* 6. 7-ISA Full-Stripe Verify & A3 Atomic Verify-Then-Commit Decode          */
/* ========================================================================== */

LynxResult clay_engine_verify_stripe(
    const ClayEnginePlan*   plan,
    const uint8_t* const*   all_shards,
    std::size_t             subpacket_bytes,
    const lynx_integrity_t* auth,
    void*                   workspace,
    std::size_t             workspace_bytes) noexcept {
    if (!engine_plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }
    if (auth != nullptr) {
        /* Pre-read integrity validation BEFORE touching payload bytes. */
        const LynxResult arc = lynx_internal::integrity::validate_ec_auth_preread(
            LYNX_EC_BOUNDED_DISTANCE, auth);
        if (arc != LYNX_SUCCESS) {
            return arc;
        }
        if (workspace != nullptr) {
            AddrSpan ws_sp{}, auth_sp{};
            if (!make_span(workspace, workspace_bytes, &ws_sp) ||
                !make_span(auth, sizeof(lynx_integrity_t), &auth_sp)) {
                return LYNX_OVERFLOW;
            }
            if (spans_overlap(ws_sp, auth_sp)) {
                return LYNX_OVERLAP;
            }
        }
    }

    const LynxResult syn_rc = verify_syndrome_only(
        plan, all_shards, subpacket_bytes, workspace, workspace_bytes);
    if (syn_rc != LYNX_SUCCESS) {
        return syn_rc;
    }

    if (auth != nullptr) {
        const ClayGeometry& g = plan->base.geom;
        const std::size_t shard_bytes = subpacket_bytes * static_cast<std::size_t>(g.alpha);
        lynx_ro_t data_ro[kClayMaxMotherN];
        for (uint32_t i = 0u; i < g.k; ++i) {
            data_ro[i].data  = all_shards[i];
            data_ro[i].bytes = shard_bytes;
        }
        return lynx_internal::integrity::verify_stripe_digest(
            plan->wire_hash, auth, data_ro, g.k, shard_bytes);
    }

    return LYNX_SUCCESS;
}

LynxResult clay_engine_decode_vtc(
    const ClayEnginePlan*   plan,
    LynxEcMode              ec_mode,
    const lynx_integrity_t* auth,
    const uint32_t*         erased_nodes,
    uint32_t                num_erased,
    const lynx_rw_t*        caller_shards,
    std::size_t             subpacket_bytes,
    void*                   workspace,
    std::size_t             workspace_bytes) noexcept {
    if (!engine_plan_is_valid(plan)) {
        return LYNX_NOT_INITIALIZED;
    }

    /* Step 1: Mandatory A3 pre-read auth gate BEFORE reading any payload byte! */
    const LynxResult auth_rc = lynx_internal::integrity::validate_ec_auth_preread(ec_mode, auth);
    if (auth_rc != LYNX_SUCCESS) {
        return auth_rc;
    }

    /*
     * Clay 100 / SHARED16 101 do not advertise LYNX_CAP_AUTH_MK or
     * LYNX_CAP_AUTH_PMDS: reject authenticated beyond-radius EC modes cleanly
     * after the pre-read gate (zero caller mutation).
     */
    if (ec_mode != LYNX_EC_BOUNDED_DISTANCE) {
        return LYNX_UNSUPPORTED;
    }

    if (!caller_shards || !workspace) {
        return LYNX_INVALID_ARGUMENT;
    }
    const ClayGeometry& g = plan->base.geom;
    if (num_erased > g.r) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (num_erased > 0u && !erased_nodes) {
        return LYNX_INVALID_ARGUMENT;
    }

    std::size_t shard_bytes = 0u;
    const LynxResult sz_rc = validate_subpacket_bytes(g, subpacket_bytes, &shard_bytes);
    if (sz_rc != LYNX_SUCCESS) {
        return sz_rc;
    }

    const std::size_t need_ws = clay_engine_decode_vtc_workspace_bytes(plan, subpacket_bytes, num_erased);
    if (need_ws == 0u) {
        return LYNX_OVERFLOW;
    }
    if (workspace_bytes < need_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    AddrSpan er_span{0u, 0u};
    if (num_erased > 0u) {
        if (!make_array_span(erased_nodes, static_cast<std::size_t>(num_erased), sizeof(uint32_t), &er_span)) {
            return LYNX_OVERFLOW;
        }
    }

    uint8_t is_erased[kClayMaxMotherN];
    std::memset(is_erased, 0, sizeof(is_erased));
    lynx_mask_t commit_mask{};
    for (uint32_t i = 0u; i < num_erased; ++i) {
        const uint32_t e = erased_nodes[i];
        if (e >= g.n_real) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (is_erased[e] != 0u) {
            return LYNX_DUPLICATE;
        }
        is_erased[e] = 1u;
        commit_mask.words[e >> 6u] |= (UINT64_C(1) << (e & 63u));
    }

    AddrSpan ws_span{};
    AddrSpan plan_span{};
    AddrSpan cl_arr_span{};
    AddrSpan auth_span{0u, 0u};
    if (!make_span(workspace, workspace_bytes, &ws_span) ||
        !make_span(plan, sizeof(ClayEnginePlan), &plan_span) ||
        !make_array_span(caller_shards, static_cast<std::size_t>(g.n_real), sizeof(lynx_rw_t), &cl_arr_span)) {
        return LYNX_OVERFLOW;
    }
    if (auth != nullptr) {
        if (!make_span(auth, sizeof(lynx_integrity_t), &auth_span)) {
            return LYNX_OVERFLOW;
        }
    }
    if (spans_overlap(ws_span, plan_span) ||
        spans_overlap(ws_span, cl_arr_span) ||
        spans_overlap(ws_span, er_span) ||
        spans_overlap(ws_span, auth_span)) {
        return LYNX_OVERLAP;
    }

    AddrSpan shard_spans[kClayMaxMotherN];
    for (uint32_t i = 0u; i < g.n_real; ++i) {
        if (!caller_shards[i].data) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (caller_shards[i].bytes != shard_bytes) {
            return LYNX_INVALID_SIZE;
        }
        if (!make_span(caller_shards[i].data, shard_bytes, &shard_spans[i])) {
            return LYNX_OVERFLOW;
        }
        if (spans_overlap(shard_spans[i], ws_span) ||
            spans_overlap(shard_spans[i], plan_span) ||
            spans_overlap(shard_spans[i], cl_arr_span) ||
            spans_overlap(shard_spans[i], er_span) ||
            spans_overlap(shard_spans[i], auth_span)) {
            return LYNX_OVERLAP;
        }
        for (uint32_t j = 0u; j < i; ++j) {
            if (spans_overlap(shard_spans[i], shard_spans[j])) {
                return LYNX_OVERLAP;
            }
        }
    }

    /* Step 2: Allocate one contiguous staging slab inside workspace (0 caller_shards writes!). */
    WorkspaceArena arena = make_arena(workspace, workspace_bytes);
    uint8_t* staged_erased[kClayMaxR];
    for (uint32_t i = 0u; i < kClayMaxR; ++i) {
        staged_erased[i] = nullptr;
    }
    if (num_erased > 0u) {
        std::size_t total_staged = 0u;
        if (!checked_mul_sz(static_cast<std::size_t>(num_erased), shard_bytes, &total_staged)) {
            return LYNX_OVERFLOW;
        }
        uint8_t* staged_all = arena_alloc_bytes(arena, total_staged);
        if (!staged_all) {
            return LYNX_WORKSPACE_TOO_SMALL;
        }
        for (uint32_t i = 0u; i < num_erased; ++i) {
            staged_erased[i] = staged_all + static_cast<std::size_t>(i) * shard_bytes;
        }
    }

    void*       sub_ws       = nullptr;
    std::size_t sub_ws_bytes = 0u;
    arena_remaining(arena, &sub_ws, &sub_ws_bytes);
    if (!sub_ws) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    if (num_erased > 0u) {
        const uint8_t* in_ptrs[kClayMaxMotherN];
        for (uint32_t i = 0u; i < g.n_real; ++i) {
            in_ptrs[i] = (is_erased[i] != 0u)
                             ? nullptr
                             : static_cast<const uint8_t*>(caller_shards[i].data);
        }
        const LynxResult dec_rc = clay_engine_decode(
            plan, erased_nodes, num_erased, in_ptrs, staged_erased,
            subpacket_bytes, sub_ws, sub_ws_bytes);
        if (dec_rc != LYNX_SUCCESS) {
            return dec_rc;
        }
    }

    lynx_ro_t staged_ro[kClayMaxMotherN];
    for (uint32_t i = 0u; i < g.n_real; ++i) {
        staged_ro[i].data  = caller_shards[i].data;
        staged_ro[i].bytes = shard_bytes;
    }
    for (uint32_t i = 0u; i < num_erased; ++i) {
        staged_ro[erased_nodes[i]].data  = staged_erased[i];
        staged_ro[erased_nodes[i]].bytes = shard_bytes;
    }

    /* Step 3: Atomic A3 verify_and_commit_stripe with 7-ISA vectorized parity replay. */
    const ClayVtcParityCtx vctx = {
        plan,
        subpacket_bytes,
        sub_ws,
        sub_ws_bytes
    };
    const lynx_ro_t parity_ctx = { &vctx, sizeof(vctx) };
    const bool syndrome_is_zero = (num_erased == 0u);

    return lynx_internal::integrity::verify_and_commit_stripe(
        ec_mode,
        plan->wire_hash,
        auth,
        syndrome_is_zero,
        g.k,
        g.n_real,
        shard_bytes,
        staged_ro,
        commit_mask,
        caller_shards,
        &clay_vtc_parity_verify_cb,
        parity_ctx);
}

} // namespace lynx_clay
