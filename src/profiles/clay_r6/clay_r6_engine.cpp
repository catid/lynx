/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_r6_engine.cpp — 7-ISA Zero-Spill + A2 Coalescer + A3 VTC Engine for
 * Lynx r = 6 Exact-MDS Regenerating Profiles:
 *   - Profile 105: LYNX_PROFILE_SHARED16_R6 (All-Node Shared16-r6-Tz, alpha=16, k in [6,18])
 *   - Profile 106: LYNX_PROFILE_FLAT64_R6   (XorSym-Flat6+Flat4, alpha=6+4, k in [6,24])
 *
 * Strictly ISA BASELINE (0 SIMD instructions in this TU; all payload SIMD
 * dispatched through ClayR6KernelTable), 0 heap allocations, 0 C++ <new> headers,
 * 0 .init_array, 0 COMDATs, and tiny stack frames (<= 2 KiB per function).
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "core/lynx_internal.hpp"
#include "integrity/lynx_sha256.hpp"
#include "io/lynx_io_coalescer.hpp"
#include "profiles/clay_r6/clay_r6_engine.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace lynx_clay_r6 {

namespace {

/* ========================================================================== */
/* Overflow-Safe Arithmetic, BumpArena & GF(2^8) 0x11D Baseline Helpers       */
/* ========================================================================== */

bool add_sz(std::size_t a, std::size_t b, std::size_t* out) noexcept {
    if (a > SIZE_MAX - b) return false;
    *out = a + b;
    return true;
}

bool mul_sz(std::size_t a, std::size_t b, std::size_t* out) noexcept {
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

bool align64_sz(std::size_t x, std::size_t* out) noexcept {
    if (x > SIZE_MAX - 63u) return false;
    *out = (x + 63u) & ~static_cast<std::size_t>(63u);
    return true;
}

struct Arena {
    uint8_t*    base;
    std::size_t cap;
    std::size_t off;
};

Arena make_arena(void* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr || bytes == 0u) return Arena{nullptr, 0u, 0u};
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
    const std::size_t pad = (64u - static_cast<std::size_t>(addr & 63u)) & 63u;
    if (pad >= bytes) return Arena{nullptr, 0u, 0u};
    return Arena{static_cast<uint8_t*>(ptr) + pad, bytes - pad, 0u};
}

uint8_t* arena_alloc(Arena& a, std::size_t bytes) noexcept {
    if (a.base == nullptr) return nullptr;
    std::size_t aoff = 0u;
    if (!align64_sz(a.off, &aoff) || aoff > a.cap || bytes > a.cap - aoff) {
        return nullptr;
    }
    uint8_t* p = a.base + aoff;
    a.off = aoff + bytes;
    return p;
}

void* arena_alloc_zero(Arena& a, std::size_t bytes) noexcept {
    uint8_t* p = arena_alloc(a, bytes);
    if (p == nullptr) return nullptr;
    if (bytes > 0u) {
        std::memset(p, 0, bytes);
    }
    return static_cast<void*>(p);
}

void arena_remaining(Arena& a, void** out_ptr, std::size_t* out_bytes) noexcept {
    if (a.base == nullptr) {
        *out_ptr = nullptr;
        *out_bytes = 0u;
        return;
    }
    std::size_t aoff = 0u;
    if (!align64_sz(a.off, &aoff) || aoff >= a.cap) {
        *out_ptr = nullptr;
        *out_bytes = 0u;
        return;
    }
    *out_ptr = a.base + aoff;
    *out_bytes = a.cap - aoff;
}

uint8_t gf_mul(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        lynx_internal::kGf8Tables.lo[c][x & 0x0Fu] ^
        lynx_internal::kGf8Tables.hi[c][x >> 4u]);
}

uint8_t gf_pow(uint8_t v, uint32_t e) noexcept {
    uint8_t res = 1u;
    for (uint32_t i = 0u; i < e; ++i) {
        res = gf_mul(res, v);
    }
    return res;
}

uint8_t gf_inv(uint8_t a) noexcept {
    if (a == 0u) return 0u;
    /* a^{254} in GF(2^8): */
    uint8_t a2   = gf_mul(a, a);
    uint8_t a4   = gf_mul(a2, a2);
    uint8_t a8   = gf_mul(a4, a4);
    uint8_t a16  = gf_mul(a8, a8);
    uint8_t a32  = gf_mul(a16, a16);
    uint8_t a64  = gf_mul(a32, a32);
    uint8_t a128 = gf_mul(a64, a64);
    return gf_mul(gf_mul(gf_mul(a2, a4), gf_mul(a8, a16)),
                  gf_mul(gf_mul(a32, a64), a128));
}

bool invert_matrix_6x6(const uint8_t in_m[36], uint8_t out_inv[36]) noexcept {
    uint8_t aug[6][12];
    for (uint32_t r = 0u; r < 6u; ++r) {
        for (uint32_t c = 0u; c < 6u; ++c) {
            aug[r][c]      = in_m[r * 6u + c];
            aug[r][6u + c] = (r == c) ? 1u : 0u;
        }
    }
    for (uint32_t col = 0u; col < 6u; ++col) {
        int32_t piv = -1;
        for (uint32_t r = col; r < 6u; ++r) {
            if (aug[r][col] != 0u) {
                piv = static_cast<int32_t>(r);
                break;
            }
        }
        if (piv < 0) return false;
        const uint32_t upiv = static_cast<uint32_t>(piv);
        if (upiv != col) {
            for (uint32_t j = col; j < 12u; ++j) {
                const uint8_t t = aug[col][j];
                aug[col][j] = aug[upiv][j];
                aug[upiv][j] = t;
            }
        }
        const uint8_t ip = gf_inv(aug[col][col]);
        for (uint32_t j = col; j < 12u; ++j) {
            aug[col][j] = gf_mul(aug[col][j], ip);
        }
        for (uint32_t r = 0u; r < 6u; ++r) {
            if (r != col && aug[r][col] != 0u) {
                const uint8_t f = aug[r][col];
                for (uint32_t j = col; j < 12u; ++j) {
                    aug[r][j] = static_cast<uint8_t>(aug[r][j] ^ gf_mul(f, aug[col][j]));
                }
            }
        }
    }
    for (uint32_t r = 0u; r < 6u; ++r) {
        for (uint32_t c = 0u; c < 6u; ++c) {
            out_inv[r * 6u + c] = aug[r][6u + c];
        }
    }
    return true;
}

/* General n x n GF(2^8) matrix inversion using caller-arena scratch aug [n * 2 * n]. */
bool invert_matrix_arena(
    uint32_t       n,
    const uint8_t* in_m,
    uint8_t*       out_inv,
    uint8_t*       aug) noexcept {
    if (n == 0u) return true;
    const uint32_t w = 2u * n;
    for (uint32_t r = 0u; r < n; ++r) {
        for (uint32_t c = 0u; c < n; ++c) {
            aug[r * w + c]     = in_m[r * n + c];
            aug[r * w + n + c] = (r == c) ? 1u : 0u;
        }
    }
    for (uint32_t col = 0u; col < n; ++col) {
        int32_t piv = -1;
        for (uint32_t r = col; r < n; ++r) {
            if (aug[r * w + col] != 0u) {
                piv = static_cast<int32_t>(r);
                break;
            }
        }
        if (piv < 0) return false;
        const uint32_t upiv = static_cast<uint32_t>(piv);
        if (upiv != col) {
            for (uint32_t j = col; j < w; ++j) {
                const uint8_t t = aug[col * w + j];
                aug[col * w + j]  = aug[upiv * w + j];
                aug[upiv * w + j] = t;
            }
        }
        const uint8_t ip = gf_inv(aug[col * w + col]);
        for (uint32_t j = col; j < w; ++j) {
            aug[col * w + j] = gf_mul(aug[col * w + j], ip);
        }
        for (uint32_t r = 0u; r < n; ++r) {
            if (r != col && aug[r * w + col] != 0u) {
                const uint8_t f = aug[r * w + col];
                for (uint32_t j = col; j < w; ++j) {
                    aug[r * w + j] = static_cast<uint8_t>(
                        aug[r * w + j] ^ gf_mul(f, aug[col * w + j]));
                }
            }
        }
    }
    for (uint32_t r = 0u; r < n; ++r) {
        for (uint32_t c = 0u; c < n; ++c) {
            out_inv[r * n + c] = aug[r * w + n + c];
        }
    }
    return true;
}

bool plan_valid(const ClayR6EnginePlan* p) noexcept {
    return p != nullptr &&
           p->magic == kClayR6PlanMagic &&
           p->kt != nullptr &&
           is_clay_r6_profile(p->profile) &&
           p->r == 6u &&
           p->n == p->k + 6u;
}

LynxResult validate_exec_workers(const lynx_exec_t* exec, uint32_t* out_workers) noexcept {
    if (exec == nullptr) {
        *out_workers = 1u;
        return LYNX_SUCCESS;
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

bool should_stream_out(std::size_t stripe_bytes, uint32_t workers) noexcept {
    /* Cache-size-gated NT streaming: activate when working set > 16 MiB (half of 32 MiB CCD L3). */
    return (stripe_bytes * static_cast<std::size_t>(workers)) > (16u * 1024u * 1024u);
}

inline ClayR6E2Coeff make_e2_coeff(uint8_t m00, uint8_t m01, uint8_t m10, uint8_t m11) noexcept {
    if ((m00 | m01 | m10 | m11) == 0u) {
        return ClayR6E2Coeff{0u, 0u, 0u, 0u};
    }
    if (m01 == 0u && m10 == 0u && m00 == m11) {
        if (m00 == 1u) {
            return ClayR6E2Coeff{1u, 0u, 1u, 1u};
        }
        return ClayR6E2Coeff{m00, 0u, m11, 2u};
    }
    return ClayR6E2Coeff{m00, m01, m11, 3u};
}

inline uint32_t popcnt64_portable(uint64_t v) noexcept {
    static constexpr uint8_t kNib[16] = {
        0u, 1u, 1u, 2u, 1u, 2u, 2u, 3u,
        1u, 2u, 2u, 3u, 2u, 3u, 3u, 4u
    };
    uint32_t acc = 0u;
    for (uint32_t b = 0u; b < 8u; ++b) {
        const uint8_t byte = static_cast<uint8_t>((v >> (b * 8u)) & 0xFFu);
        acc += static_cast<uint32_t>(kNib[byte & 0x0Fu]) + static_cast<uint32_t>(kNib[byte >> 4u]);
    }
    return acc;
}

void run_matvec(
    const ClayR6KernelTable* kt,
    std::size_t              rows,
    std::size_t              cols,
    const uint8_t*           mat,
    const uint8_t* const*    srcs,
    uint8_t* const*          dsts,
    std::size_t              bytes,
    bool                     accumulate,
    bool                     stream_out) noexcept {
    std::size_t r = 0u;
    for (; r + 3u <= rows; r += 3u) {
        kt->matvec_3rows(
            srcs, cols,
            dsts[r], dsts[r + 1u], dsts[r + 2u],
            3u,
            mat + r * cols,
            mat + (r + 1u) * cols,
            mat + (r + 2u) * cols,
            bytes, accumulate, stream_out);
    }
    const std::size_t rem = rows - r;
    if (rem == 2u) {
        kt->matvec_3rows(
            srcs, cols,
            dsts[r], dsts[r + 1u], nullptr,
            2u,
            mat + r * cols,
            mat + (r + 1u) * cols,
            nullptr,
            bytes, accumulate, stream_out);
    } else if (rem == 1u) {
        kt->matvec_3rows(
            srcs, cols,
            dsts[r], nullptr, nullptr,
            1u,
            mat + r * cols,
            nullptr, nullptr,
            bytes, accumulate, stream_out);
    }
}

/* ========================================================================== */
/* 21-Mul XOR-Symmetric 6x10 Detector & Evaluator (840 Symmetric 6-Losses!)   */
/* ========================================================================== */

struct XorSym6x10Plan {
    ClayR6XorSymPairOrd pairs[3];
    uint8_t             rp_in[3][10];
    uint8_t             perm_out[6];
    bool                valid;
};

bool try_build_xorsym_6x10(
    const uint32_t E[6],
    const uint32_t FE[10],
    const uint8_t  R_E[6][10],
    XorSym6x10Plan* out) noexcept {
    out->valid = false;
    bool e_mask[16]{};
    for (uint32_t i = 0u; i < 6u; ++i) {
        if (E[i] >= 16u) return false;
        e_mask[E[i]] = true;
    }
    for (uint32_t i = 0u; i < 10u; ++i) {
        if (FE[i] >= 16u) return false;
    }
    int32_t delta = -1;
    for (uint32_t d = 1u; d < 16u; ++d) {
        bool ok = true;
        for (uint32_t i = 0u; i < 6u; ++i) {
            if (!e_mask[E[i] ^ d]) {
                ok = false;
                break;
            }
        }
        if (ok) {
            delta = static_cast<int32_t>(d);
            break;
        }
    }
    if (delta < 0) return false;
    const uint32_t ud = static_cast<uint32_t>(delta);

    int32_t fe_pos[16], e_pos[16];
    for (uint32_t i = 0u; i < 16u; ++i) {
        fe_pos[i] = -1;
        e_pos[i]  = -1;
    }
    for (uint32_t i = 0u; i < 10u; ++i) fe_pos[FE[i]] = static_cast<int32_t>(i);
    for (uint32_t i = 0u; i < 6u;  ++i) e_pos[E[i]]   = static_cast<int32_t>(i);

    uint8_t perm_in[10]{};
    bool used_f[10]{};
    uint32_t pc = 0u;
    for (uint32_t i = 0u; i < 10u; ++i) {
        if (used_f[i]) continue;
        const int32_t mate = fe_pos[FE[i] ^ ud];
        if (mate < 0) return false;
        used_f[i] = true;
        used_f[mate] = true;
        perm_in[2u * pc]      = static_cast<uint8_t>(i);
        perm_in[2u * pc + 1u] = static_cast<uint8_t>(mate);
        ++pc;
    }

    bool used_e[6]{};
    uint32_t oc = 0u;
    for (uint32_t i = 0u; i < 6u; ++i) {
        if (used_e[i]) continue;
        const int32_t mate = e_pos[E[i] ^ ud];
        if (mate < 0) return false;
        used_e[i] = true;
        used_e[mate] = true;
        out->perm_out[2u * oc]      = static_cast<uint8_t>(i);
        out->perm_out[2u * oc + 1u] = static_cast<uint8_t>(mate);
        ++oc;
    }

    for (uint32_t rp = 0u; rp < 3u; ++rp) {
        const uint32_t r0 = out->perm_out[2u * rp];
        const uint32_t r1 = out->perm_out[2u * rp + 1u];
        uint8_t a_raw[5]{};
        uint8_t h[5]{};
        for (uint32_t j = 0u; j < 5u; ++j) {
            const uint32_t c0 = perm_in[2u * j];
            const uint32_t c1 = perm_in[2u * j + 1u];
            if (R_E[r0][c0] != R_E[r1][c1] || R_E[r0][c1] != R_E[r1][c0]) {
                return false;
            }
            a_raw[j] = R_E[r0][c0];
            h[j]     = static_cast<uint8_t>(R_E[r0][c0] ^ R_E[r0][c1]);
        }

        int32_t singleton = -1;
        uint8_t lam_val = 0u;
        for (uint32_t j = 0u; j < 5u; ++j) {
            if (h[j] != 1u) continue;
            uint8_t rem[4];
            uint32_t rc = 0u;
            for (uint32_t k = 0u; k < 5u; ++k) {
                if (k != j) rem[rc++] = h[k];
            }
            /* Sort 4 bytes */
            for (uint32_t a = 0u; a < 4u; ++a) {
                for (uint32_t b = a + 1u; b < 4u; ++b) {
                    if (rem[b] < rem[a]) {
                        const uint8_t t = rem[a];
                        rem[a] = rem[b];
                        rem[b] = t;
                    }
                }
            }
            if (rem[0] == rem[1] && rem[2] == rem[3] && (rem[0] ^ rem[2]) == 1u) {
                singleton = static_cast<int32_t>(j);
                lam_val   = rem[0];
                break;
            }
        }
        if (singleton < 0) return false;
        const uint32_t us = static_cast<uint32_t>(singleton);
        uint32_t lams[2]{}, ds[2]{};
        uint32_t lc = 0u, dc = 0u;
        for (uint32_t j = 0u; j < 5u; ++j) {
            if (j == us) continue;
            if (h[j] == lam_val) {
                if (lc >= 2u) return false;
                lams[lc++] = j;
            } else if (h[j] == static_cast<uint8_t>(lam_val ^ 1u)) {
                if (dc >= 2u) return false;
                ds[dc++] = j;
            } else {
                return false;
            }
        }
        if (lc != 2u || dc != 2u) return false;
        const uint32_t ord5[5] = {us, lams[0], lams[1], ds[0], ds[1]};
        for (uint32_t k = 0u; k < 5u; ++k) {
            const uint32_t pj = ord5[k];
            out->rp_in[rp][2u * k]      = perm_in[2u * pj];
            out->rp_in[rp][2u * k + 1u] = perm_in[2u * pj + 1u];
            out->pairs[rp].a_ord[k]     = a_raw[pj];
        }
        out->pairs[rp].lam = lam_val;
    }
    out->valid = true;
    return true;
}

void eval_xorsym_6x10(
    const ClayR6KernelTable* kt,
    const XorSym6x10Plan&    xs,
    const uint8_t* const     raw_in[10],
    uint8_t* const           raw_out[6],
    std::size_t              bytes,
    bool                     accumulate,
    bool                     stream_out) noexcept {
    for (uint32_t rp = 0u; rp < 3u; ++rp) {
        const uint8_t* p_ord[10];
        for (uint32_t k = 0u; k < 10u; ++k) {
            p_ord[k] = raw_in[xs.rp_in[rp][k]];
        }
        kt->xorsym_pair_10in(
            p_ord,
            raw_out[xs.perm_out[2u * rp]],
            raw_out[xs.perm_out[2u * rp + 1u]],
            bytes, &xs.pairs[rp], accumulate, stream_out);
    }
}

/* Also detect 14-mul 4x10 XOR-symmetric pair decomposition for SHARED16_R6 10+6 1-loss! */
struct XorSym4x10Plan {
    ClayR6XorSymPairOrd pairs[2];
    uint8_t             rp_in[2][10];
    bool                valid;
};

bool try_build_xorsym_4x10_rows0123(
    const uint8_t   M4x10[4][10],
    XorSym4x10Plan* out) noexcept {
    /* Input columns 0..9 are already 5 consecutive xor-1 pairs (0,1),(2,3),(4,5),(6,7),(8,9),
     * and output rows are pairs (0,1) and (2,3). */
    out->valid = false;
    for (uint32_t rp = 0u; rp < 2u; ++rp) {
        const uint32_t r0 = 2u * rp;
        const uint32_t r1 = r0 + 1u;
        uint8_t a_raw[5]{};
        uint8_t h[5]{};
        for (uint32_t j = 0u; j < 5u; ++j) {
            const uint32_t c0 = 2u * j;
            const uint32_t c1 = c0 + 1u;
            if (M4x10[r0][c0] != M4x10[r1][c1] || M4x10[r0][c1] != M4x10[r1][c0]) {
                return false;
            }
            a_raw[j] = M4x10[r0][c0];
            h[j]     = static_cast<uint8_t>(M4x10[r0][c0] ^ M4x10[r0][c1]);
        }
        int32_t singleton = -1;
        uint8_t lam_val = 0u;
        for (uint32_t j = 0u; j < 5u; ++j) {
            if (h[j] != 1u) continue;
            uint8_t rem[4];
            uint32_t rc = 0u;
            for (uint32_t k = 0u; k < 5u; ++k) {
                if (k != j) rem[rc++] = h[k];
            }
            for (uint32_t a = 0u; a < 4u; ++a) {
                for (uint32_t b = a + 1u; b < 4u; ++b) {
                    if (rem[b] < rem[a]) {
                        const uint8_t t = rem[a];
                        rem[a] = rem[b];
                        rem[b] = t;
                    }
                }
            }
            if (rem[0] == rem[1] && rem[2] == rem[3] && (rem[0] ^ rem[2]) == 1u) {
                singleton = static_cast<int32_t>(j);
                lam_val   = rem[0];
                break;
            }
        }
        if (singleton < 0) return false;
        const uint32_t us = static_cast<uint32_t>(singleton);
        uint32_t lams[2]{}, ds[2]{};
        uint32_t lc = 0u, dc = 0u;
        for (uint32_t j = 0u; j < 5u; ++j) {
            if (j == us) continue;
            if (h[j] == lam_val) {
                if (lc >= 2u) return false;
                lams[lc++] = j;
            } else if (h[j] == static_cast<uint8_t>(lam_val ^ 1u)) {
                if (dc >= 2u) return false;
                ds[dc++] = j;
            } else {
                return false;
            }
        }
        if (lc != 2u || dc != 2u) return false;
        const uint32_t ord5[5] = {us, lams[0], lams[1], ds[0], ds[1]};
        for (uint32_t k = 0u; k < 5u; ++k) {
            const uint32_t pj = ord5[k];
            out->rp_in[rp][2u * k]      = static_cast<uint8_t>(2u * pj);
            out->rp_in[rp][2u * k + 1u] = static_cast<uint8_t>(2u * pj + 1u);
            out->pairs[rp].a_ord[k]     = a_raw[pj];
        }
        out->pairs[rp].lam = lam_val;
    }
    out->valid = true;
    return true;
}

/* ========================================================================== */
/* Coalesced Exact-Plane Resolver (Zero-Copy Single-Piece + Multi-Piece Safe) */
/* ========================================================================== */

LynxResult resolve_coalesced_range_ptr(
    const lynx_internal::io::CoalesceOutputs* co,
    const lynx_ro_t*                          sources,
    std::size_t                               source_count,
    uint32_t                                  node,
    uint64_t                                  req_off,
    std::size_t                               req_len,
    Arena&                                    stitch_arena,
    const uint8_t**                           out_ptr) noexcept {
    if (req_len == 0u) {
        *out_ptr = nullptr;
        return LYNX_SUCCESS;
    }
    /* Find exact slot covering [req_off, req_off + req_len) on `node`. */
    std::size_t found_slot = SIZE_MAX;
    for (std::size_t s = 0u; s < co->exact_count; ++s) {
        const lynx_range_t& ex = co->exact[s];
        if (ex.node == node &&
            req_off >= ex.off &&
            req_off + req_len <= ex.off + ex.len) {
            found_slot = s;
            break;
        }
    }
    if (found_slot == SIZE_MAX) {
        return LYNX_BAD_SLICE;
    }
    const uint64_t rel_start = req_off - co->exact[found_slot].off;
    const uint64_t rel_end   = rel_start + req_len;

    /* Fast zero-copy check: single map piece covers [rel_start, rel_end). */
    for (std::size_t m = 0u; m < co->map_count; ++m) {
        const lynx_piece_t& mp = co->map[m];
        if (mp.slot != found_slot) continue;
        if (rel_start >= mp.slot_off && rel_end <= mp.slot_off + mp.len) {
            if (mp.buffer >= source_count || sources[mp.buffer].data == nullptr) {
                return LYNX_BAD_SLICE;
            }
            const uint64_t boff = mp.buffer_off + (rel_start - mp.slot_off);
            if (boff + req_len > sources[mp.buffer].bytes) {
                return LYNX_BAD_SLICE;
            }
            *out_ptr = static_cast<const uint8_t*>(sources[mp.buffer].data) + boff;
            return LYNX_SUCCESS;
        }
    }

    /* Multi-piece stitch into stitch_arena. */
    uint8_t* buf = arena_alloc(stitch_arena, req_len);
    if (buf == nullptr) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    std::size_t copied = 0u;
    for (std::size_t m = 0u; m < co->map_count; ++m) {
        const lynx_piece_t& mp = co->map[m];
        if (mp.slot != found_slot) continue;
        const uint64_t p0 = mp.slot_off;
        const uint64_t p1 = mp.slot_off + mp.len;
        const uint64_t c0 = (p0 > rel_start) ? p0 : rel_start;
        const uint64_t c1 = (p1 < rel_end)   ? p1 : rel_end;
        if (c0 >= c1) continue;
        if (mp.buffer >= source_count || sources[mp.buffer].data == nullptr) {
            return LYNX_BAD_SLICE;
        }
        const uint64_t boff = mp.buffer_off + (c0 - p0);
        const std::size_t chunk = static_cast<std::size_t>(c1 - c0);
        if (boff + chunk > sources[mp.buffer].bytes) {
            return LYNX_BAD_SLICE;
        }
        std::memcpy(buf + static_cast<std::size_t>(c0 - rel_start),
                    static_cast<const uint8_t*>(sources[mp.buffer].data) + boff,
                    chunk);
        copied += chunk;
    }
    if (copied != req_len) {
        return LYNX_BAD_SLICE;
    }
    *out_ptr = buf;
    return LYNX_SUCCESS;
}

/* ========================================================================== */
/* ENGINE 1: FLAT64_R6 (Profile 106 — XorSym-Flat6+Flat4, k in [6, 24])       */
/* ========================================================================== */

constexpr std::size_t kFlatEncTileBytes = 2048u; /* 6 * 2048 = 12 KiB L1D / worker */
constexpr std::size_t kFlatDecTileBytes = 1024u; /* 4 * 256 B superblocks */

struct FlatEncWorkerWs {
    alignas(64) uint8_t l1_p[6][kFlatEncTileBytes];
};

void flat64_apply_twist_and_store(
    const ClayR6EnginePlan* plan,
    uint32_t                alpha_comp,
    uint32_t                t_plane,
    const uint8_t* const*   data_shards,
    uint8_t* const          l1_p[6],
    uint8_t* const*         parity_shards,
    std::size_t             base_off,
    std::size_t             L_a,
    std::size_t             b_off,
    std::size_t             blk,
    bool                    stream_out) noexcept {
    const ClayR6KernelTable* kt = plan->kt;
    const uint8_t a0 = (alpha_comp == 6u) ? plan->a0_6 : plan->a0_4;
    const std::size_t p_dst_off = base_off + static_cast<std::size_t>(t_plane) * L_a + b_off;

    for (uint32_t p = 0u; p < 6u; ++p) {
        uint8_t* dp = parity_shards[p] + p_dst_off;
        if (p >= alpha_comp) {
            if (l1_p[p] != dp) {
                kt->copy_stream(dp, l1_p[p], blk, 1u, 0u, stream_out);
            }
            continue;
        }
        const uint8_t* grp_ptrs[6]{};
        uint32_t cnt = 0u;
        const std::size_t d_plane_off = base_off + static_cast<std::size_t>(p) * L_a + b_off;
        for (uint32_t j = t_plane; j < plan->k; j += alpha_comp) {
            grp_ptrs[cnt++] = data_shards[j] + d_plane_off;
        }
        if (cnt == 0u) {
            kt->copy_stream(dp, l1_p[p], blk, 1u, 0u, stream_out);
        } else if (plan->symbol_bytes == 2u) {
            /* cnt in 1..4 for k <= 16 */
            kt->flat_e2_twist_add(
                grp_ptrs[0],
                (cnt >= 2u) ? grp_ptrs[1] : nullptr,
                (cnt >= 3u) ? grp_ptrs[2] : nullptr,
                l1_p[p], dp, a0, blk, stream_out && (cnt <= 3u));
            if (cnt >= 4u) {
                kt->flat_e2_twist_add(grp_ptrs[3], nullptr, nullptr, nullptr, dp, a0, blk, false);
            }
        } else {
            kt->flat_e4_twist_add(grp_ptrs, cnt, l1_p[p], dp, a0, blk, stream_out);
        }
    }
}

void flat64_encode_comp_range(
    const ClayR6EnginePlan* plan,
    uint32_t                alpha_comp,
    std::size_t             base_off,
    std::size_t             L_a,
    std::size_t             b0,
    std::size_t             b1,
    const uint8_t* const*   data_shards,
    uint8_t* const*         parity_shards,
    FlatEncWorkerWs*        ws,
    bool                    stream_out) noexcept {
    const ClayR6KernelTable* kt = plan->kt;
    uint8_t* l1_ptrs[6] = {
        ws->l1_p[0], ws->l1_p[1], ws->l1_p[2],
        ws->l1_p[3], ws->l1_p[4], ws->l1_p[5]
    };
    for (std::size_t b_off = b0; b_off < b1; b_off += kFlatEncTileBytes) {
        const std::size_t blk = (b1 - b_off < kFlatEncTileBytes) ? (b1 - b_off) : kFlatEncTileBytes;
        for (uint32_t t = 0u; t < alpha_comp; ++t) {
            const std::size_t d_off = base_off + static_cast<std::size_t>(t) * L_a + b_off;
            if (!stream_out && alpha_comp == 4u) {
                l1_ptrs[4] = parity_shards[4] + d_off;
                l1_ptrs[5] = parity_shards[5] + d_off;
            } else {
                l1_ptrs[4] = ws->l1_p[4];
                l1_ptrs[5] = ws->l1_p[5];
            }
            const uint8_t* d_in[24];
            for (uint32_t j = 0u; j < plan->k; ++j) {
                d_in[j] = data_shards[j] + d_off;
            }
            if (plan->k == 10u) {
                kt->xorsym_20mul_10to6(d_in, l1_ptrs, blk, false);
            } else {
                uint8_t G_comp[6 * 24];
                for (uint32_t r = 0u; r < 6u; ++r) {
                    for (uint32_t j = 0u; j < plan->k; ++j) {
                        G_comp[r * plan->k + j] = plan->G[r][j];
                    }
                }
                run_matvec(kt, 6u, plan->k, G_comp, d_in, l1_ptrs, blk, false, false);
            }
            flat64_apply_twist_and_store(
                plan, alpha_comp, t, data_shards, l1_ptrs, parity_shards,
                base_off, L_a, b_off, blk, stream_out);
        }
    }
}

struct FlatEncTaskCtx {
    const ClayR6EnginePlan* plan;
    const uint8_t* const*   data_shards;
    uint8_t* const*         parity_shards;
    FlatEncWorkerWs*        workers_ws;
    std::size_t             L6;
    std::size_t             L4;
    std::size_t             super_unit;
    std::size_t             n6;
    bool                    stream_out;
};

void LYNX_CALL flat64_encode_task(
    void*       arg,
    uint32_t    worker,
    std::size_t begin,
    std::size_t end) noexcept {
    auto* ctx = static_cast<FlatEncTaskCtx*>(arg);
    FlatEncWorkerWs* ws = &ctx->workers_ws[worker];
    const std::size_t su = ctx->super_unit;

    if (begin < ctx->n6) {
        const std::size_t e6 = (end < ctx->n6) ? end : ctx->n6;
        flat64_encode_comp_range(
            ctx->plan, 6u, 0u, ctx->L6, begin * su, e6 * su,
            ctx->data_shards, ctx->parity_shards, ws, ctx->stream_out);
    }
    if (end > ctx->n6) {
        const std::size_t s4 = (begin > ctx->n6) ? (begin - ctx->n6) : 0u;
        const std::size_t e4 = end - ctx->n6;
        flat64_encode_comp_range(
            ctx->plan, 4u, 6u * ctx->L6, ctx->L4, s4 * su, e4 * su,
            ctx->data_shards, ctx->parity_shards, ws, ctx->stream_out);
    }
}

/* Universal FLAT64_R6 6-Loss Plan & Worker Scratch (works for both E_2 and E_4, all k in [6,24]!) */
struct FlatDec6CompPlan {
    uint32_t       alpha;
    uint32_t       deg; /* 2 for E_2, 4 for E_4 */
    uint8_t        a0;
    uint8_t        R_E[6 * 24]; /* 6 x k */
    XorSym6x10Plan xorsym;
    uint8_t        Q_E[6][6];
    uint32_t       active_grps[6];
    uint32_t       num_grps;
    int32_t        grp_to_idx[6];
    uint8_t        B_full[6][6];
    uint32_t       dim_bytes; /* deg * gE * gE <= 144 */
    uint8_t        L_inv[144 * 144];
};

struct FlatDec6Plan {
    uint32_t         k;
    uint32_t         E[6];
    uint32_t         FE[24];
    bool             is_e[30];
    int32_t          f_loc[30];
    int32_t          e_loc[30];
    FlatDec6CompPlan comp[2]; /* [0]=Flat6, [1]=Flat4 */
};

struct FlatDec6WorkerWs {
    alignas(64) uint8_t p_adj[6][6][kFlatDecTileBytes];   /* 36 KiB */
    alignas(64) uint8_t S_buf[6][6][kFlatDecTileBytes];   /* 36 KiB */
    alignas(64) uint8_t Y_full[6][6][kFlatDecTileBytes];  /* 36 KiB */
    alignas(64) uint8_t c_adj[kFlatDecTileBytes];         /*  1 KiB */
    alignas(64) uint8_t W_tmp[6][kFlatDecTileBytes];      /*  6 KiB */
    alignas(64) uint8_t C_deint[144][kFlatDecTileBytes / 2u]; /* 72 KiB */
    alignas(64) uint8_t Y_deint[144][kFlatDecTileBytes / 2u]; /* 72 KiB */
    const uint8_t*      cin_ptrs[144];
    uint8_t*            yout_ptrs[144];
    const uint8_t*      fb_surv_ptrs[24 * 10];
}; /* Total = ~263 KiB per worker in caller workspace, 0 large stack arrays! */

bool build_flat64_dec6_plan(
    const ClayR6EnginePlan* plan,
    const uint32_t          E_in[6],
    FlatDec6Plan*           pl,
    Arena&                  arena) noexcept {
    const uint32_t k = plan->k;
    const uint32_t n = plan->n;
    const uint32_t deg = plan->symbol_bytes; /* 2 or 4 */
    pl->k = k;

    for (uint32_t i = 0u; i < 30u; ++i) {
        pl->is_e[i]  = false;
        pl->f_loc[i] = -1;
        pl->e_loc[i] = -1;
    }
    for (uint32_t i = 0u; i < 6u; ++i) {
        pl->E[i]          = E_in[i];
        pl->is_e[E_in[i]] = true;
        pl->e_loc[E_in[i]] = static_cast<int32_t>(i);
    }
    uint32_t fc = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        if (!pl->is_e[i]) {
            pl->FE[fc]   = i;
            pl->f_loc[i] = static_cast<int32_t>(fc);
            ++fc;
        }
    }
    if (fc != k) return false;

    uint8_t VE[36], VEi[36];
    for (uint32_t r = 0u; r < 6u; ++r) {
        for (uint32_t c = 0u; c < 6u; ++c) {
            VE[r * 6u + c] = plan->V_sys[r][pl->E[c]];
        }
    }
    if (!invert_matrix_6x6(VE, VEi)) return false;

    uint8_t R_shared[6 * 24]{};
    uint8_t R_10[6][10]{};
    for (uint32_t r = 0u; r < 6u; ++r) {
        for (uint32_t c = 0u; c < k; ++c) {
            uint8_t acc = 0u;
            for (uint32_t q = 0u; q < 6u; ++q) {
                acc = static_cast<uint8_t>(acc ^ gf_mul(VEi[r * 6u + q], plan->V_sys[q][pl->FE[c]]));
            }
            R_shared[r * k + c] = acc;
            if (k == 10u) R_10[r][c] = acc;
        }
    }
    XorSym6x10Plan xs{};
    if (k == 10u) {
        (void)try_build_xorsym_6x10(pl->E, pl->FE, R_10, &xs);
    }

    uint8_t* L_mat = arena_alloc(arena, 144u * 144u);
    uint8_t* aug   = arena_alloc(arena, 144u * 288u);
    if (L_mat == nullptr || aug == nullptr) return false;

    for (uint32_t ci = 0u; ci < 2u; ++ci) {
        FlatDec6CompPlan& cp = pl->comp[ci];
        const uint32_t a = (ci == 0u) ? 6u : 4u;
        const uint8_t a0 = (ci == 0u) ? plan->a0_6 : plan->a0_4;
        cp.alpha  = a;
        cp.deg    = deg;
        cp.a0     = a0;
        std::memcpy(cp.R_E, R_shared, sizeof(R_shared));
        cp.xorsym = xs;

        std::memset(cp.Q_E, 0, sizeof(cp.Q_E));
        for (uint32_t e = 0u; e < 6u; ++e) {
            for (uint32_t p = 0u; p < a; ++p) {
                cp.Q_E[e][p] = VEi[e * 6u + p];
            }
        }

        cp.num_grps = 0u;
        for (uint32_t g = 0u; g < 6u; ++g) cp.grp_to_idx[g] = -1;
        for (uint32_t g = 0u; g < a; ++g) {
            bool has = false;
            for (uint32_t e = 0u; e < 6u; ++e) {
                if (pl->E[e] < k && (pl->E[e] % a) == g) has = true;
            }
            if (has) {
                cp.grp_to_idx[g] = static_cast<int32_t>(cp.num_grps);
                cp.active_grps[cp.num_grps++] = g;
            }
        }
        const uint32_t gE = cp.num_grps;
        cp.dim_bytes = deg * gE * gE;
        if (gE == 0u) continue;

        std::memset(cp.B_full, 0, sizeof(cp.B_full));
        for (uint32_t gi = 0u; gi < gE; ++gi) {
            const uint32_t g = cp.active_grps[gi];
            for (uint32_t p = 0u; p < a; ++p) {
                uint8_t acc = 0u;
                for (uint32_t e = 0u; e < 6u; ++e) {
                    if (pl->E[e] < k && (pl->E[e] % a) == g) {
                        acc = static_cast<uint8_t>(acc ^ cp.Q_E[e][p]);
                    }
                }
                cp.B_full[gi][p] = acc;
            }
        }

        const uint32_t D = cp.dim_bytes;
        std::memset(L_mat, 0, D * D);
        for (uint32_t gi = 0u; gi < gE; ++gi) {
            for (uint32_t ti = 0u; ti < gE; ++ti) {
                const uint32_t row0 = (gi * gE + ti) * deg;
                for (uint32_t b = 0u; b < deg; ++b) {
                    L_mat[(row0 + b) * D + (row0 + b)] ^= 1u;
                }
                for (uint32_t pi = 0u; pi < gE; ++pi) {
                    const uint8_t bval = cp.B_full[gi][cp.active_grps[pi]];
                    if (bval == 0u) continue;
                    const uint32_t col0 = (ti * gE + pi) * deg;
                    if (deg == 2u) {
                        /* + bval * z * (u0, u1) = (bval*a0*u1, bval*u0 ^ bval*u1) */
                        L_mat[(row0 + 0u) * D + (col0 + 1u)] ^= gf_mul(bval, a0);
                        L_mat[(row0 + 1u) * D + (col0 + 0u)] ^= bval;
                        L_mat[(row0 + 1u) * D + (col0 + 1u)] ^= bval;
                    } else {
                        /* + bval * u * (x0, x1, x2, x3) = bval * (a0*x3, x0, x1^x3, x2^x3) */
                        L_mat[(row0 + 0u) * D + (col0 + 3u)] ^= gf_mul(bval, a0);
                        L_mat[(row0 + 1u) * D + (col0 + 0u)] ^= bval;
                        L_mat[(row0 + 2u) * D + (col0 + 1u)] ^= bval;
                        L_mat[(row0 + 2u) * D + (col0 + 3u)] ^= bval;
                        L_mat[(row0 + 3u) * D + (col0 + 2u)] ^= bval;
                        L_mat[(row0 + 3u) * D + (col0 + 3u)] ^= bval;
                    }
                }
            }
        }
        if (!invert_matrix_arena(D, L_mat, cp.L_inv, aug)) {
            return false;
        }
    }
    return true;
}

/* Helper: apply twist of surviving data shards in group `t` on plane `p` into `dst_buf[0..blk)`. */
void flat64_xor_surv_twist_into(
    const ClayR6EnginePlan* plan,
    const FlatDec6Plan&     pl,
    const uint8_t* const*   surv_ptrs, /* [k][alpha_total] plane pointers! */
    uint32_t                plane_base_slot,
    uint32_t                a,
    uint8_t                 a0,
    uint32_t                p_plane,
    uint32_t                t_grp,
    std::size_t             b_off,
    std::size_t             blk,
    uint8_t*                dst_buf) noexcept {
    const ClayR6KernelTable* kt = plan->kt;
    const uint8_t* grp_srcs[6]{};
    uint32_t cnt = 0u;
    for (uint32_t j = t_grp; j < pl.k; j += a) {
        if (!pl.is_e[j]) {
            const uint32_t fl = static_cast<uint32_t>(pl.f_loc[j]);
            grp_srcs[cnt++] = surv_ptrs[fl * plan->alpha + plane_base_slot + p_plane] + b_off;
        }
    }
    if (cnt == 0u) return;
    if (plan->symbol_bytes == 2u) {
        kt->flat_e2_twist_add(
            grp_srcs[0],
            (cnt >= 2u) ? grp_srcs[1] : nullptr,
            (cnt >= 3u) ? grp_srcs[2] : nullptr,
            nullptr, dst_buf, a0, blk, false);
        if (cnt >= 4u) {
            kt->flat_e2_twist_add(grp_srcs[3], nullptr, nullptr, nullptr, dst_buf, a0, blk, false);
        }
    } else {
        kt->flat_e4_twist_add(grp_srcs, cnt, nullptr, dst_buf, a0, blk, false);
    }
}

void flat64_decode6_comp_range(
    const ClayR6EnginePlan* plan,
    const FlatDec6Plan&     pl,
    uint32_t                ci,
    const uint8_t* const*   surv_plane_ptrs, /* [k * 10] */
    uint8_t* const          out_shards[6],   /* nullable for unwanted augmented erasures! */
    std::size_t             base_off,
    std::size_t             L_a,
    std::size_t             b0,
    std::size_t             b1,
    FlatDec6WorkerWs*       ws,
    bool                    stream_out) noexcept {
    const ClayR6KernelTable* kt = plan->kt;
    const FlatDec6CompPlan& cp = pl.comp[ci];
    const uint32_t a   = cp.alpha;
    const uint32_t deg = cp.deg;
    const uint8_t  a0  = cp.a0;
    const uint32_t k   = pl.k;
    const uint32_t gE  = cp.num_grps;
    const uint32_t p_slot_base = (ci == 0u) ? 0u : 6u;

    for (std::size_t b_off = b0; b_off < b1; b_off += kFlatDecTileBytes) {
        const std::size_t blk = (b1 - b_off < kFlatDecTileBytes) ? (b1 - b_off) : kFlatDecTileBytes;
        const std::size_t coord_blk = blk / deg; /* multiple of 64! */
        const std::size_t n_sb = coord_blk / 64u;

        /* Step A: Adjust surviving twisted parities (k <= node < k + a) by subtracting surviving data twists! */
        int32_t surv_p_map[24];
        for (uint32_t f = 0u; f < k; ++f) surv_p_map[f] = -1;
        uint32_t p_adj_idx = 0u;
        for (uint32_t f = 0u; f < k; ++f) {
            const uint32_t node = pl.FE[f];
            if (node >= k && (node - k) < a) {
                const uint32_t p = node - k;
                surv_p_map[f] = static_cast<int32_t>(p_adj_idx);
                for (uint32_t t = 0u; t < a; ++t) {
                    const uint8_t* sp = surv_plane_ptrs[f * plan->alpha + p_slot_base + t] + b_off;
                    uint8_t* dp = ws->p_adj[p_adj_idx][t];
                    const uint8_t* grp_srcs[6]{};
                    uint32_t cnt = 0u;
                    for (uint32_t j = t; j < pl.k; j += a) {
                        if (!pl.is_e[j]) {
                            const uint32_t fl = static_cast<uint32_t>(pl.f_loc[j]);
                            grp_srcs[cnt++] = surv_plane_ptrs[fl * plan->alpha + p_slot_base + p] + b_off;
                        }
                    }
                    if (cnt == 0u) {
                        std::memcpy(dp, sp, blk);
                    } else if (plan->symbol_bytes == 2u) {
                        kt->flat_e2_twist_add(
                            grp_srcs[0], (cnt >= 2u) ? grp_srcs[1] : nullptr, (cnt >= 3u) ? grp_srcs[2] : nullptr,
                            sp, dp, a0, blk, false);
                        if (cnt >= 4u) {
                            kt->flat_e2_twist_add(grp_srcs[3], nullptr, nullptr, nullptr, dp, a0, blk, false);
                        }
                    } else {
                        kt->flat_e4_twist_add(grp_srcs, cnt, sp, dp, a0, blk, false);
                    }
                }
                ++p_adj_idx;
            }
        }

        /* Step B: Compute S_buf[0..5][t] = R_E * raw_in on each plane t in 0..a-1! */
        for (uint32_t t = 0u; t < a; ++t) {
            const uint8_t* raw_in[24];
            for (uint32_t f = 0u; f < k; ++f) {
                raw_in[f] = (surv_p_map[f] >= 0)
                                ? ws->p_adj[surv_p_map[f]][t]
                                : (surv_plane_ptrs[f * plan->alpha + p_slot_base + t] + b_off);
            }
            uint8_t* raw_out[6];
            for (uint32_t e = 0u; e < 6u; ++e) raw_out[e] = ws->S_buf[e][t];
            if (k == 10u && cp.xorsym.valid) {
                eval_xorsym_6x10(kt, cp.xorsym, raw_in, raw_out, blk, false, false);
            } else {
                run_matvec(kt, 6u, k, cp.R_E, raw_in, raw_out, blk, false, false);
            }
        }

        if (gE == 0u) {
            /* Pure parity erasures: add surviving data twist back into erased twisted parities! */
            for (uint32_t e = 0u; e < 6u; ++e) {
                if (out_shards[e] == nullptr) continue;
                for (uint32_t t = 0u; t < a; ++t) {
                    uint8_t* s_src = ws->S_buf[e][t];
                    if (pl.E[e] >= k && (pl.E[e] - k) < a) {
                        flat64_xor_surv_twist_into(
                            plan, pl, surv_plane_ptrs, p_slot_base, a, a0,
                            pl.E[e] - k, t, b_off, blk, s_src);
                    }
                    kt->copy_stream(out_shards[e] + base_off + static_cast<std::size_t>(t) * L_a + b_off,
                                    s_src, blk, 1u, 0u, stream_out);
                }
            }
            continue;
        }

        /* Step C1: Form C_{gi, t} = sum_{e: E[e]<k, E[e]%a == active_grps[gi]} S_buf[e][t] in Y_full[gi][t]! */
        for (uint32_t gi = 0u; gi < gE; ++gi) {
            const uint32_t g = cp.active_grps[gi];
            for (uint32_t t = 0u; t < a; ++t) {
                uint8_t* c_dst = ws->Y_full[gi][t];
                bool first = true;
                for (uint32_t e = 0u; e < 6u; ++e) {
                    if (pl.E[e] < k && (pl.E[e] % a) == g) {
                        if (first) {
                            std::memcpy(c_dst, ws->S_buf[e][t], blk);
                            first = false;
                        } else {
                            lynx_internal::xor_dispatch(c_dst, ws->S_buf[e][t], blk);
                        }
                    }
                }
            }
        }

        /* Step C2: Subtract known non-G_E contribution & de-interleave 64B chunks into C_deint! */
        for (uint32_t gi = 0u; gi < gE; ++gi) {
            for (uint32_t ti = 0u; ti < gE; ++ti) {
                const uint32_t t = cp.active_grps[ti];
                std::memcpy(ws->c_adj, ws->Y_full[gi][t], blk);
                for (uint32_t p = 0u; p < a; ++p) {
                    if (cp.grp_to_idx[p] >= 0) continue;
                    const uint8_t b_gp = cp.B_full[gi][p];
                    if (b_gp == 0u) continue;
                    const uint8_t* yp = ws->Y_full[ti][p];
                    if (deg == 2u) {
                        /* XOR b_gp * z * yp = (0*yl ^ (b_gp*a0)*yh, b_gp*yl ^ b_gp*yh) into c_adj */
                        const uint8_t* e2_src[1] = {yp};
                        const ClayR6E2Coeff e2_cf = make_e2_coeff(0u, gf_mul(b_gp, a0), b_gp, b_gp);
                        kt->e2_lincomb_128(e2_src, 1u, ws->c_adj, nullptr, nullptr, nullptr,
                                           1u, &e2_cf, nullptr, nullptr, nullptr, blk, true, false);
                    } else {
                        /* Scale yp by b_gp into W_tmp[0], then twist-add u * W_tmp[0] into c_adj */
                        const uint8_t* s1[1] = {yp};
                        uint8_t* d1[1] = {ws->W_tmp[0]};
                        run_matvec(kt, 1u, 1u, &b_gp, s1, d1, blk, false, false);
                        const uint8_t* w1[1] = {ws->W_tmp[0]};
                        kt->flat_e4_twist_add(w1, 1u, nullptr, ws->c_adj, a0, blk, false);
                    }
                }
                const uint32_t base_d = (gi * gE + ti) * deg;
                const std::size_t sb_bytes = deg * 64u;
                for (std::size_t sb = 0u; sb < n_sb; ++sb) {
                    for (uint32_t b = 0u; b < deg; ++b) {
                        std::memcpy(ws->C_deint[base_d + b] + sb * 64u,
                                    ws->c_adj + sb * sb_bytes + b * 64u, 64u);
                    }
                }
            }
        }

        /* Step C3: Solve Y_deint = L_inv * C_deint via 7-ISA 0-spill matvec_3rows! */
        for (uint32_t d = 0u; d < cp.dim_bytes; ++d) {
            ws->cin_ptrs[d]  = ws->C_deint[d];
            ws->yout_ptrs[d] = ws->Y_deint[d];
        }
        run_matvec(kt, cp.dim_bytes, cp.dim_bytes, cp.L_inv, ws->cin_ptrs, ws->yout_ptrs, coord_blk, false, false);

        /* Re-interleave solved Y_deint back into Y_full[gi][t] for t in G_E: */
        for (uint32_t gi = 0u; gi < gE; ++gi) {
            for (uint32_t ti = 0u; ti < gE; ++ti) {
                uint8_t* ydst = ws->Y_full[gi][cp.active_grps[ti]];
                const uint32_t base_d = (gi * gE + ti) * deg;
                const std::size_t sb_bytes = deg * 64u;
                for (std::size_t sb = 0u; sb < n_sb; ++sb) {
                    for (uint32_t b = 0u; b < deg; ++b) {
                        std::memcpy(ydst + sb * sb_bytes + b * 64u,
                                    ws->Y_deint[base_d + b] + sb * 64u, 64u);
                    }
                }
            }
        }

        /* Step D: Reconstruct erased outputs on each plane t in 0..a-1! */
        for (uint32_t t = 0u; t < a; ++t) {
            const int32_t ti = cp.grp_to_idx[t];
            for (uint32_t e = 0u; e < 6u; ++e) {
                if (out_shards[e] != nullptr && pl.E[e] >= k && (pl.E[e] - k) < a) {
                    flat64_xor_surv_twist_into(
                        plan, pl, surv_plane_ptrs, p_slot_base, a, a0,
                        pl.E[e] - k, t, b_off, blk, ws->S_buf[e][t]);
                }
            }
            if (ti < 0) {
                for (uint32_t e = 0u; e < 6u; ++e) {
                    if (out_shards[e] == nullptr) continue;
                    kt->copy_stream(out_shards[e] + base_off + static_cast<std::size_t>(t) * L_a + b_off,
                                    ws->S_buf[e][t], blk, 1u, 0u, stream_out);
                }
            } else {
                const uint8_t* yin[6];
                for (uint32_t p = 0u; p < a; ++p) yin[p] = ws->Y_full[ti][p];
                uint8_t  Q_act[6 * 6];
                uint8_t* w_act[6];
                uint32_t act_e[6];
                uint32_t ac = 0u;
                for (uint32_t e = 0u; e < 6u; ++e) {
                    if (out_shards[e] == nullptr) continue;
                    for (uint32_t p = 0u; p < a; ++p) Q_act[ac * a + p] = cp.Q_E[e][p];
                    w_act[ac] = ws->W_tmp[ac];
                    act_e[ac] = e;
                    ++ac;
                }
                if (ac > 0u) {
                    run_matvec(kt, ac, a, Q_act, yin, w_act, blk, false, false);
                    for (uint32_t ai = 0u; ai < ac; ++ai) {
                        const uint32_t e = act_e[ai];
                        uint8_t* dst = out_shards[e] + base_off + static_cast<std::size_t>(t) * L_a + b_off;
                        if (deg == 2u) {
                            kt->flat_e2_twist_add(ws->W_tmp[ai], nullptr, nullptr,
                                                  ws->S_buf[e][t], dst, a0, blk, stream_out);
                        } else {
                            const uint8_t* ws1[1] = {ws->W_tmp[ai]};
                            kt->flat_e4_twist_add(ws1, 1u, ws->S_buf[e][t], dst, a0, blk, stream_out);
                        }
                    }
                }
            }
        }
    }
}

/* FLAT64_R6 Closed-Form O(1) Triangular 1-Loss Data/Parity Repair (E_2 & E_4, all k in [6,24]!) */
struct FlatRep1Plan {
    uint32_t f;
    uint8_t  g_surv[2][6 * 24]; /* [ci]: a x (k-1) surviving data columns */
    uint8_t  g_f[2][6];         /* [ci][p] = G[p][f] */
    uint8_t  diag_inv[2][16];   /* [ci]: 2x2 (E_2) or 4x4 (E_4) inverse of (G[gf][f]*I + M_twist) */
};

struct FlatRep1WorkerWs {
    alignas(64) uint8_t zero_tile[kFlatEncTileBytes];
    alignas(64) uint8_t tmp_xs[6][kFlatEncTileBytes];
    alignas(64) uint8_t rhs[6][kFlatEncTileBytes];
    alignas(64) uint8_t diag_f[kFlatEncTileBytes];
    alignas(64) uint8_t deint_in[4][512];
    alignas(64) uint8_t deint_out[4][512];
};

bool build_flat64_rep1_plan(
    const ClayR6EnginePlan* plan,
    uint32_t                f,
    FlatRep1Plan*           rp) noexcept {
    rp->f = f;
    if (f >= plan->k) return true; /* Parity 1-loss uses plan->G[f - k] directly! */

    const uint32_t deg = plan->symbol_bytes;
    for (uint32_t ci = 0u; ci < 2u; ++ci) {
        const uint32_t a  = (ci == 0u) ? 6u : 4u;
        const uint8_t  a0 = (ci == 0u) ? plan->a0_6 : plan->a0_4;
        const uint32_t gf = f % a;
        const uint32_t km1 = plan->k - 1u;
        for (uint32_t p = 0u; p < a; ++p) {
            rp->g_f[ci][p] = plan->G[p][f];
            uint32_t sc = 0u;
            for (uint32_t j = 0u; j < plan->k; ++j) {
                if (j == f) continue;
                rp->g_surv[ci][p * km1 + sc] = plan->G[p][j];
                ++sc;
            }
        }
        const uint8_t g_diag = plan->G[gf][f];
        if (deg == 2u) {
            /* M = [[g_diag, a0], [1, g_diag ^ 1]] */
            const uint8_t m00 = g_diag, m01 = a0;
            const uint8_t m10 = 1u,     m11 = static_cast<uint8_t>(g_diag ^ 1u);
            const uint8_t det = static_cast<uint8_t>(gf_mul(m00, m11) ^ m01);
            if (det == 0u) return false;
            const uint8_t idet = gf_inv(det);
            rp->diag_inv[ci][0] = gf_mul(m11, idet);
            rp->diag_inv[ci][1] = gf_mul(m01, idet);
            rp->diag_inv[ci][2] = gf_mul(m10, idet);
            rp->diag_inv[ci][3] = gf_mul(m00, idet);
        } else {
            /* E_4: M = g_diag * I_4 + [[0,0,0,a0],[1,0,0,0],[0,1,0,1],[0,0,1,1]] */
            uint8_t M4[16]{};
            uint8_t aug4[32]{};
            for (uint32_t b = 0u; b < 4u; ++b) M4[b * 4u + b] = g_diag;
            M4[0u * 4u + 3u] ^= a0;
            M4[1u * 4u + 0u] ^= 1u;
            M4[2u * 4u + 1u] ^= 1u;
            M4[2u * 4u + 3u] ^= 1u;
            M4[3u * 4u + 2u] ^= 1u;
            M4[3u * 4u + 3u] ^= 1u;
            if (!invert_matrix_arena(4u, M4, rp->diag_inv[ci], aug4)) return false;
        }
    }
    return true;
}

void flat64_repair1_comp_range(
    const ClayR6EnginePlan* plan,
    const FlatRep1Plan&     rp,
    uint32_t                ci,
    const uint8_t* const*   node_plane_ptrs,
    uint8_t*                dst_shard,
    std::size_t             base_off,
    std::size_t             L_a,
    std::size_t             b0,
    std::size_t             b1,
    FlatRep1WorkerWs*       ws,
    bool                    stream_out) noexcept {
    const ClayR6KernelTable* kt = plan->kt;
    const uint32_t a   = (ci == 0u) ? 6u : 4u;
    const uint8_t  a0  = (ci == 0u) ? plan->a0_6 : plan->a0_4;
    const uint8_t  ia0 = (ci == 0u) ? plan->inv_a0_6 : plan->inv_a0_4;
    const uint32_t deg = plan->symbol_bytes;
    const uint32_t f   = rp.f;
    const uint32_t gf  = f % a;
    const uint32_t km1 = plan->k - 1u;
    const uint32_t p_slot_base = (ci == 0u) ? 0u : 6u;

    for (std::size_t b_off = b0; b_off < b1; b_off += kFlatEncTileBytes) {
        const std::size_t blk = (b1 - b_off < kFlatEncTileBytes) ? (b1 - b_off) : kFlatEncTileBytes;

        for (uint32_t p = 0u; p < a; ++p) {
            const uint8_t* pp = node_plane_ptrs[(plan->k + p) * plan->alpha + p_slot_base + gf] + b_off;
            const uint8_t* sib_srcs[6]{};
            uint32_t sc = 0u;
            for (uint32_t j = gf; j < plan->k; j += a) {
                if (j == f) continue;
                sib_srcs[sc++] = node_plane_ptrs[j * plan->alpha + p_slot_base + p] + b_off;
            }
            if (sc == 0u) {
                std::memcpy(ws->rhs[p], pp, blk);
            } else if (deg == 2u) {
                kt->flat_e2_twist_add(
                    sib_srcs[0],
                    (sc >= 2u) ? sib_srcs[1] : nullptr,
                    (sc >= 3u) ? sib_srcs[2] : nullptr,
                    pp, ws->rhs[p], a0, blk, false);
                if (sc >= 4u) {
                    kt->flat_e2_twist_add(sib_srcs[3], nullptr, nullptr, nullptr, ws->rhs[p], a0, blk, false);
                }
            } else {
                kt->flat_e4_twist_add(sib_srcs, sc, pp, ws->rhs[p], a0, blk, false);
            }
        }

        if (plan->k == 10u) {
            const uint8_t* d10[10];
            for (uint32_t j = 0u; j < 10u; ++j) {
                d10[j] = (j == f)
                             ? ws->zero_tile
                             : (node_plane_ptrs[j * plan->alpha + p_slot_base + gf] + b_off);
            }
            uint8_t* xs_out[6] = {
                ws->tmp_xs[0], ws->tmp_xs[1], ws->tmp_xs[2],
                ws->tmp_xs[3], ws->tmp_xs[4], ws->tmp_xs[5]
            };
            kt->xorsym_20mul_10to6(d10, xs_out, blk, false);
            for (uint32_t p = 0u; p < a; ++p) {
                lynx_internal::xor_dispatch(ws->rhs[p], ws->tmp_xs[p], blk);
            }
        } else {
            const uint8_t* surv_in[24];
            uint32_t sc = 0u;
            for (uint32_t j = 0u; j < plan->k; ++j) {
                if (j == f) continue;
                surv_in[sc++] = node_plane_ptrs[j * plan->alpha + p_slot_base + gf] + b_off;
            }
            uint8_t* rhs_ptrs[6] = {ws->rhs[0], ws->rhs[1], ws->rhs[2], ws->rhs[3], ws->rhs[4], ws->rhs[5]};
            run_matvec(kt, a, km1, rp.g_surv[ci], surv_in, rhs_ptrs, blk, true, false);
        }

        uint8_t* dst_gf = dst_shard + base_off + static_cast<std::size_t>(gf) * L_a + b_off;
        const uint8_t* diag_ptr = ws->diag_f;
        if (deg == 2u) {
            uint8_t* diag_dst = stream_out ? ws->diag_f : dst_gf;
            const uint8_t* e2_src[1] = {ws->rhs[gf]};
            const ClayR6E2Coeff e2_cf = make_e2_coeff(
                rp.diag_inv[ci][0], rp.diag_inv[ci][1],
                rp.diag_inv[ci][2], rp.diag_inv[ci][3]);
            kt->e2_lincomb_128(
                e2_src, 1u, diag_dst, nullptr, nullptr, nullptr,
                1u, &e2_cf, nullptr, nullptr, nullptr, blk, false, false);
            if (stream_out) {
                kt->copy_stream(dst_gf, ws->diag_f, blk, 1u, 0u, true);
            } else {
                diag_ptr = dst_gf;
            }
        } else {
            const std::size_t coord_blk = blk / 4u;
            const std::size_t n_sb = coord_blk / 64u;
            for (std::size_t sb = 0u; sb < n_sb; ++sb) {
                for (uint32_t b = 0u; b < 4u; ++b) {
                    std::memcpy(ws->deint_in[b] + sb * 64u, ws->rhs[gf] + sb * 256u + b * 64u, 64u);
                }
            }
            const uint8_t* din[4] = {ws->deint_in[0], ws->deint_in[1], ws->deint_in[2], ws->deint_in[3]};
            uint8_t* dout[4] = {ws->deint_out[0], ws->deint_out[1], ws->deint_out[2], ws->deint_out[3]};
            run_matvec(kt, 4u, 4u, rp.diag_inv[ci], din, dout, coord_blk, false, false);
            for (std::size_t sb = 0u; sb < n_sb; ++sb) {
                for (uint32_t b = 0u; b < 4u; ++b) {
                    std::memcpy(ws->diag_f + sb * 256u + b * 64u, ws->deint_out[b] + sb * 64u, 64u);
                }
            }
            kt->copy_stream(dst_gf, ws->diag_f, blk, 1u, 0u, stream_out);
        }

        for (uint32_t p = 0u; p < a; ++p) {
            if (p == gf) continue;
            uint8_t* dp = dst_shard + base_off + static_cast<std::size_t>(p) * L_a + b_off;
            const uint8_t g_pf = rp.g_f[ci][p];
            if (deg == 2u) {
                kt->e2_inv_z_peel(ws->rhs[p], diag_ptr, nullptr, dp, g_pf, 0u, ia0, blk, stream_out);
            } else {
                kt->e4_inv_u_peel(ws->rhs[p], ws->diag_f, dp, g_pf, ia0, blk, stream_out);
            }
        }
    }
}

struct FlatDec6TaskCtx {
    const ClayR6EnginePlan* plan;
    const FlatDec6Plan*     dec_plan;
    const uint8_t* const*   surv_plane_ptrs;
    uint8_t* const*         out_shards;
    FlatDec6WorkerWs*       workers_ws;
    std::size_t             L6;
    std::size_t             L4;
    std::size_t             super_unit;
    std::size_t             n6;
    bool                    stream_out;
};

void LYNX_CALL flat64_decode6_task(
    void*       arg,
    uint32_t    worker,
    std::size_t begin,
    std::size_t end) noexcept {
    auto* ctx = static_cast<FlatDec6TaskCtx*>(arg);
    FlatDec6WorkerWs* ws = &ctx->workers_ws[worker];
    const std::size_t su = ctx->super_unit;
    if (begin < ctx->n6) {
        const std::size_t e6 = (end < ctx->n6) ? end : ctx->n6;
        flat64_decode6_comp_range(
            ctx->plan, *ctx->dec_plan, 0u, ctx->surv_plane_ptrs, ctx->out_shards,
            0u, ctx->L6, begin * su, e6 * su, ws, ctx->stream_out);
    }
    if (end > ctx->n6) {
        const std::size_t s4 = (begin > ctx->n6) ? (begin - ctx->n6) : 0u;
        const std::size_t e4 = end - ctx->n6;
        flat64_decode6_comp_range(
            ctx->plan, *ctx->dec_plan, 1u, ctx->surv_plane_ptrs, ctx->out_shards,
            6u * ctx->L6, ctx->L4, s4 * su, e4 * su, ws, ctx->stream_out);
    }
}

struct FlatRep1TaskCtx {
    const ClayR6EnginePlan* plan;
    const FlatRep1Plan*     rep_plan;
    const uint8_t* const*   node_plane_ptrs;
    uint8_t*                dst_shard;
    FlatRep1WorkerWs*       workers_ws;
    std::size_t             L6;
    std::size_t             L4;
    std::size_t             super_unit;
    std::size_t             n6;
    bool                    stream_out;
};

void LYNX_CALL flat64_rep1_parity_comp_range(
    const ClayR6EnginePlan* plan,
    uint32_t                p_idx,
    uint32_t                ci,
    const uint8_t* const*   node_plane_ptrs,
    uint8_t*                dst_shard,
    std::size_t             base_off,
    std::size_t             L_a,
    std::size_t             b0,
    std::size_t             b1,
    FlatRep1WorkerWs*       ws,
    bool                    stream_out) noexcept {
    const ClayR6KernelTable* kt = plan->kt;
    const uint32_t a  = (ci == 0u) ? 6u : 4u;
    const uint8_t  a0 = (ci == 0u) ? plan->a0_6 : plan->a0_4;
    const uint32_t p_slot_base = (ci == 0u) ? 0u : 6u;
    uint8_t row_g[24];
    for (uint32_t j = 0u; j < plan->k; ++j) row_g[j] = plan->G[p_idx][j];

    for (std::size_t b_off = b0; b_off < b1; b_off += kFlatEncTileBytes) {
        const std::size_t blk = (b1 - b_off < kFlatEncTileBytes) ? (b1 - b_off) : kFlatEncTileBytes;
        for (uint32_t t = 0u; t < a; ++t) {
            const uint8_t* d_in[24];
            for (uint32_t j = 0u; j < plan->k; ++j) {
                d_in[j] = node_plane_ptrs[j * plan->alpha + p_slot_base + t] + b_off;
            }
            uint8_t* dp = dst_shard + base_off + static_cast<std::size_t>(t) * L_a + b_off;
            if (p_idx >= a) {
                uint8_t* d1[1] = {dp};
                run_matvec(kt, 1u, plan->k, row_g, d_in, d1, blk, false, stream_out);
            } else {
                uint8_t* l1[1] = {ws->diag_f};
                run_matvec(kt, 1u, plan->k, row_g, d_in, l1, blk, false, false);
                const uint8_t* grp_ptrs[6]{};
                uint32_t cnt = 0u;
                for (uint32_t j = t; j < plan->k; j += a) {
                    grp_ptrs[cnt++] = node_plane_ptrs[j * plan->alpha + p_slot_base + p_idx] + b_off;
                }
                if (cnt == 0u) {
                    kt->copy_stream(dp, ws->diag_f, blk, 1u, 0u, stream_out);
                } else if (plan->symbol_bytes == 2u) {
                    kt->flat_e2_twist_add(
                        grp_ptrs[0],
                        (cnt >= 2u) ? grp_ptrs[1] : nullptr,
                        (cnt >= 3u) ? grp_ptrs[2] : nullptr,
                        ws->diag_f, dp, a0, blk, (cnt <= 3u) ? stream_out : false);
                    if (cnt >= 4u) {
                        kt->flat_e2_twist_add(grp_ptrs[3], nullptr, nullptr, nullptr, dp, a0, blk, false);
                    }
                } else {
                    kt->flat_e4_twist_add(grp_ptrs, cnt, ws->diag_f, dp, a0, blk, stream_out);
                }
            }
        }
    }
}

void LYNX_CALL flat64_rep1_task(
    void*       arg,
    uint32_t    worker,
    std::size_t begin,
    std::size_t end) noexcept {
    auto* ctx = static_cast<FlatRep1TaskCtx*>(arg);
    FlatRep1WorkerWs* ws = &ctx->workers_ws[worker];
    const std::size_t su = ctx->super_unit;
    const uint32_t f = ctx->rep_plan->f;
    if (begin < ctx->n6) {
        const std::size_t e6 = (end < ctx->n6) ? end : ctx->n6;
        if (f < ctx->plan->k) {
            flat64_repair1_comp_range(
                ctx->plan, *ctx->rep_plan, 0u, ctx->node_plane_ptrs, ctx->dst_shard,
                0u, ctx->L6, begin * su, e6 * su, ws, ctx->stream_out);
        } else {
            flat64_rep1_parity_comp_range(
                ctx->plan, f - ctx->plan->k, 0u, ctx->node_plane_ptrs, ctx->dst_shard,
                0u, ctx->L6, begin * su, e6 * su, ws, ctx->stream_out);
        }
    }
    if (end > ctx->n6) {
        const std::size_t s4 = (begin > ctx->n6) ? (begin - ctx->n6) : 0u;
        const std::size_t e4 = end - ctx->n6;
        if (f < ctx->plan->k) {
            flat64_repair1_comp_range(
                ctx->plan, *ctx->rep_plan, 1u, ctx->node_plane_ptrs, ctx->dst_shard,
                6u * ctx->L6, ctx->L4, s4 * su, e4 * su, ws, ctx->stream_out);
        } else {
            flat64_rep1_parity_comp_range(
                ctx->plan, f - ctx->plan->k, 1u, ctx->node_plane_ptrs, ctx->dst_shard,
                6u * ctx->L6, ctx->L4, s4 * su, e4 * su, ws, ctx->stream_out);
        }
    }
}

/* FLAT64_R6 Partial-Plane 2-Loss Repair (E_2 & E_4, all k in [6,24]) */
struct FlatRep2CompPlan {
    uint32_t alpha;
    bool     fast_2plane;
    uint32_t g1;
    uint32_t g2;
    uint32_t surv_nodes[24];
    uint8_t  G_surv[6 * 24]; /* a x (k - 2) */
    uint8_t  M_inv[16 * 16]; /* (4*deg) x (4*deg) <= 16 x 16 */
    uint32_t fb_out1;
    uint32_t fb_out2;
};

struct FlatRep2Plan {
    uint32_t         f1;
    uint32_t         f2;
    FlatRep2CompPlan comp[2];
    FlatDec6Plan     dec6_fb;
    bool             need_dec6_fb;
};

struct FlatRep2FastWs {
    alignas(64) uint8_t zero_tile[kFlatDecTileBytes];
    alignas(64) uint8_t tmp_xs[6][kFlatDecTileBytes];
    alignas(64) uint8_t rhs1[6][kFlatDecTileBytes];
    alignas(64) uint8_t rhs2[6][kFlatDecTileBytes];
    alignas(64) uint8_t u_sol[4][kFlatDecTileBytes];
    alignas(64) uint8_t deint_in[16][kFlatDecTileBytes / 2u];
    alignas(64) uint8_t deint_out[16][kFlatDecTileBytes / 2u];
};

bool build_flat64_rep2_plan(
    const ClayR6EnginePlan* plan,
    uint32_t                in_f1,
    uint32_t                in_f2,
    FlatRep2Plan*           rp,
    Arena&                  arena) noexcept {
    rp->f1 = (in_f1 < in_f2) ? in_f1 : in_f2;
    rp->f2 = (in_f1 < in_f2) ? in_f2 : in_f1;
    rp->need_dec6_fb = false;
    const uint32_t k   = plan->k;
    const uint32_t deg = plan->symbol_bytes;

    for (uint32_t ci = 0u; ci < 2u; ++ci) {
        FlatRep2CompPlan& cp = rp->comp[ci];
        const uint32_t a  = (ci == 0u) ? 6u : 4u;
        const uint8_t  a0 = (ci == 0u) ? plan->a0_6 : plan->a0_4;
        cp.alpha = a;
        cp.fast_2plane = false;

        if (rp->f1 < k && rp->f2 < k && (rp->f1 % a) != (rp->f2 % a)) {
            const uint32_t g1 = rp->f1 % a;
            const uint32_t g2 = rp->f2 % a;
            const uint32_t D  = 4u * deg;
            uint8_t M_mat[16 * 16]{};
            uint8_t aug[16 * 32]{};

            auto add_sc = [&](uint32_t eq, uint32_t uk, uint8_t c) noexcept {
                for (uint32_t b = 0u; b < deg; ++b) {
                    M_mat[(eq * deg + b) * D + (uk * deg + b)] ^= c;
                }
            };
            auto add_tw = [&](uint32_t eq, uint32_t uk) noexcept {
                const uint32_t r0 = eq * deg;
                const uint32_t c0 = uk * deg;
                if (deg == 2u) {
                    M_mat[(r0 + 0u) * D + (c0 + 1u)] ^= a0;
                    M_mat[(r0 + 1u) * D + (c0 + 0u)] ^= 1u;
                    M_mat[(r0 + 1u) * D + (c0 + 1u)] ^= 1u;
                } else {
                    M_mat[(r0 + 0u) * D + (c0 + 3u)] ^= a0;
                    M_mat[(r0 + 1u) * D + (c0 + 0u)] ^= 1u;
                    M_mat[(r0 + 2u) * D + (c0 + 1u)] ^= 1u;
                    M_mat[(r0 + 2u) * D + (c0 + 3u)] ^= 1u;
                    M_mat[(r0 + 3u) * D + (c0 + 2u)] ^= 1u;
                    M_mat[(r0 + 3u) * D + (c0 + 3u)] ^= 1u;
                }
            };
            add_sc(0u, 0u, plan->G[g1][rp->f1]); add_tw(0u, 0u);
            add_sc(0u, 1u, plan->G[g1][rp->f2]);
            add_sc(1u, 0u, plan->G[g2][rp->f1]);
            add_sc(1u, 1u, plan->G[g2][rp->f2]); add_tw(1u, 2u);
            add_sc(2u, 2u, plan->G[g1][rp->f1]);
            add_sc(2u, 3u, plan->G[g1][rp->f2]); add_tw(2u, 1u);
            add_sc(3u, 2u, plan->G[g2][rp->f1]);
            add_sc(3u, 3u, plan->G[g2][rp->f2]); add_tw(3u, 3u);

            if (invert_matrix_arena(D, M_mat, cp.M_inv, aug)) {
                cp.fast_2plane = true;
                cp.g1 = g1;
                cp.g2 = g2;
                uint32_t sc = 0u;
                for (uint32_t j = 0u; j < k; ++j) {
                    if (j != rp->f1 && j != rp->f2) cp.surv_nodes[sc++] = j;
                }
                const uint32_t km2 = k - 2u;
                for (uint32_t p = 0u; p < a; ++p) {
                    for (uint32_t s = 0u; s < km2; ++s) {
                        cp.G_surv[p * km2 + s] = plan->G[p][cp.surv_nodes[s]];
                    }
                }
            }
        }
        if (!cp.fast_2plane) {
            rp->need_dec6_fb = true;
        }
    }

    if (rp->need_dec6_fb) {
        uint32_t E6[6];
        uint32_t ec = 0u;
        E6[ec++] = rp->f1;
        E6[ec++] = rp->f2;
        for (int32_t h = static_cast<int32_t>(plan->n) - 1; h >= 0 && ec < 6u; --h) {
            const uint32_t uh = static_cast<uint32_t>(h);
            if (uh != rp->f1 && uh != rp->f2) E6[ec++] = uh;
        }
        for (uint32_t a = 0u; a < 6u; ++a) {
            for (uint32_t b = a + 1u; b < 6u; ++b) {
                if (E6[b] < E6[a]) {
                    const uint32_t t = E6[a];
                    E6[a] = E6[b];
                    E6[b] = t;
                }
            }
        }
        if (!build_flat64_dec6_plan(plan, E6, &rp->dec6_fb, arena)) return false;
        for (uint32_t ci = 0u; ci < 2u; ++ci) {
            rp->comp[ci].fb_out1 = static_cast<uint32_t>(rp->dec6_fb.e_loc[rp->f1]);
            rp->comp[ci].fb_out2 = static_cast<uint32_t>(rp->dec6_fb.e_loc[rp->f2]);
        }
    }
    return true;
}

void flat64_repair2_comp_range(
    const ClayR6EnginePlan* plan,
    const FlatRep2Plan&     rp,
    uint32_t                ci,
    const uint8_t* const*   node_plane_ptrs,
    uint8_t*                dst1,
    uint8_t*                dst2,
    std::size_t             base_off,
    std::size_t             L_a,
    std::size_t             b0,
    std::size_t             b1,
    FlatRep2FastWs*         ws,
    FlatDec6WorkerWs*       fb_ws,
    bool                    stream_out) noexcept {
    const FlatRep2CompPlan& cp = rp.comp[ci];
    if (!cp.fast_2plane) {
        for (uint32_t f = 0u; f < plan->k; ++f) {
            const uint32_t nd = rp.dec6_fb.FE[f];
            for (uint32_t p = 0u; p < plan->alpha; ++p) {
                fb_ws->fb_surv_ptrs[f * plan->alpha + p] = node_plane_ptrs[nd * plan->alpha + p];
            }
        }
        uint8_t* out6[6]{};
        out6[cp.fb_out1] = dst1;
        out6[cp.fb_out2] = dst2;
        flat64_decode6_comp_range(
            plan, rp.dec6_fb, ci, fb_ws->fb_surv_ptrs, out6, base_off, L_a, b0, b1, fb_ws, stream_out);
        return;
    }

    const ClayR6KernelTable* kt = plan->kt;
    const uint32_t a   = cp.alpha;
    const uint8_t  a0  = (ci == 0u) ? plan->a0_6 : plan->a0_4;
    const uint8_t  ia0 = (ci == 0u) ? plan->inv_a0_6 : plan->inv_a0_4;
    const uint32_t deg = plan->symbol_bytes;
    const uint32_t D   = 4u * deg;
    const uint32_t g1  = cp.g1;
    const uint32_t g2  = cp.g2;
    const uint32_t km2 = plan->k - 2u;
    const uint32_t p_slot_base = (ci == 0u) ? 0u : 6u;

    for (std::size_t b_off = b0; b_off < b1; b_off += kFlatDecTileBytes) {
        const std::size_t blk = (b1 - b_off < kFlatDecTileBytes) ? (b1 - b_off) : kFlatDecTileBytes;
        const std::size_t coord_blk = blk / deg;
        const std::size_t n_sb = coord_blk / 64u;
        const std::size_t sb_bytes = deg * 64u;

        for (uint32_t p = 0u; p < a; ++p) {
            for (uint32_t which = 0u; which < 2u; ++which) {
                const uint32_t gf = (which == 0u) ? g1 : g2;
                const uint32_t fn = (which == 0u) ? rp.f1 : rp.f2;
                uint8_t* rdst = (which == 0u) ? ws->rhs1[p] : ws->rhs2[p];
                const uint8_t* pp = node_plane_ptrs[(plan->k + p) * plan->alpha + p_slot_base + gf] + b_off;
                const uint8_t* sibs[6]{};
                uint32_t sc = 0u;
                for (uint32_t j = gf; j < plan->k; j += a) {
                    if (j == fn) continue;
                    sibs[sc++] = node_plane_ptrs[j * plan->alpha + p_slot_base + p] + b_off;
                }
                if (sc == 0u) {
                    std::memcpy(rdst, pp, blk);
                } else if (deg == 2u) {
                    kt->flat_e2_twist_add(
                        sibs[0], (sc >= 2u) ? sibs[1] : nullptr, (sc >= 3u) ? sibs[2] : nullptr,
                        pp, rdst, a0, blk, false);
                    if (sc >= 4u) {
                        kt->flat_e2_twist_add(sibs[3], nullptr, nullptr, nullptr, rdst, a0, blk, false);
                    }
                } else {
                    kt->flat_e4_twist_add(sibs, sc, pp, rdst, a0, blk, false);
                }
            }
        }

        if (plan->k == 10u) {
            uint8_t* xs_out[6] = {
                ws->tmp_xs[0], ws->tmp_xs[1], ws->tmp_xs[2],
                ws->tmp_xs[3], ws->tmp_xs[4], ws->tmp_xs[5]
            };
            for (uint32_t which = 0u; which < 2u; ++which) {
                const uint32_t gf = (which == 0u) ? g1 : g2;
                const uint8_t* d10[10];
                for (uint32_t j = 0u; j < 10u; ++j) {
                    d10[j] = (j == rp.f1 || j == rp.f2)
                                 ? ws->zero_tile
                                 : (node_plane_ptrs[j * plan->alpha + p_slot_base + gf] + b_off);
                }
                kt->xorsym_20mul_10to6(d10, xs_out, blk, false);
                for (uint32_t p = 0u; p < a; ++p) {
                    uint8_t* rdst = (which == 0u) ? ws->rhs1[p] : ws->rhs2[p];
                    lynx_internal::xor_dispatch(rdst, ws->tmp_xs[p], blk);
                }
            }
        } else {
            const uint8_t* s1_in[24];
            const uint8_t* s2_in[24];
            for (uint32_t s = 0u; s < km2; ++s) {
                const uint32_t j = cp.surv_nodes[s];
                s1_in[s] = node_plane_ptrs[j * plan->alpha + p_slot_base + g1] + b_off;
                s2_in[s] = node_plane_ptrs[j * plan->alpha + p_slot_base + g2] + b_off;
            }
            uint8_t* r1_ptrs[6] = {ws->rhs1[0], ws->rhs1[1], ws->rhs1[2], ws->rhs1[3], ws->rhs1[4], ws->rhs1[5]};
            uint8_t* r2_ptrs[6] = {ws->rhs2[0], ws->rhs2[1], ws->rhs2[2], ws->rhs2[3], ws->rhs2[4], ws->rhs2[5]};
            run_matvec(kt, a, km2, cp.G_surv, s1_in, r1_ptrs, blk, true, false);
            run_matvec(kt, a, km2, cp.G_surv, s2_in, r2_ptrs, blk, true, false);
        }

        const uint8_t* eq_srcs[4] = {ws->rhs1[g1], ws->rhs1[g2], ws->rhs2[g1], ws->rhs2[g2]};
        for (uint32_t eq = 0u; eq < 4u; ++eq) {
            for (std::size_t sb = 0u; sb < n_sb; ++sb) {
                for (uint32_t b = 0u; b < deg; ++b) {
                    std::memcpy(ws->deint_in[eq * deg + b] + sb * 64u,
                                eq_srcs[eq] + sb * sb_bytes + b * 64u, 64u);
                }
            }
        }
        const uint8_t* din[16];
        uint8_t* dout[16];
        for (uint32_t d = 0u; d < D; ++d) {
            din[d]  = ws->deint_in[d];
            dout[d] = ws->deint_out[d];
        }
        run_matvec(kt, D, D, cp.M_inv, din, dout, coord_blk, false, false);
        for (uint32_t uk = 0u; uk < 4u; ++uk) {
            for (std::size_t sb = 0u; sb < n_sb; ++sb) {
                for (uint32_t b = 0u; b < deg; ++b) {
                    std::memcpy(ws->u_sol[uk] + sb * sb_bytes + b * 64u,
                                ws->deint_out[uk * deg + b] + sb * 64u, 64u);
                }
            }
        }
        if (dst1 != nullptr) {
            kt->copy_stream(dst1 + base_off + static_cast<std::size_t>(g1) * L_a + b_off, ws->u_sol[0], blk, 1u, 0u, stream_out);
            kt->copy_stream(dst1 + base_off + static_cast<std::size_t>(g2) * L_a + b_off, ws->u_sol[2], blk, 1u, 0u, stream_out);
        }
        if (dst2 != nullptr) {
            kt->copy_stream(dst2 + base_off + static_cast<std::size_t>(g1) * L_a + b_off, ws->u_sol[1], blk, 1u, 0u, stream_out);
            kt->copy_stream(dst2 + base_off + static_cast<std::size_t>(g2) * L_a + b_off, ws->u_sol[3], blk, 1u, 0u, stream_out);
        }

        for (uint32_t p = 0u; p < a; ++p) {
            if (p == g1 || p == g2) continue;
            const uint8_t c_p_f1 = plan->G[p][rp.f1];
            const uint8_t c_p_f2 = plan->G[p][rp.f2];
            if (dst1 != nullptr) {
                uint8_t* dp1 = dst1 + base_off + static_cast<std::size_t>(p) * L_a + b_off;
                if (deg == 2u) {
                    kt->e2_inv_z_peel(ws->rhs1[p], ws->u_sol[0], ws->u_sol[1], dp1, c_p_f1, c_p_f2, ia0, blk, stream_out);
                } else {
                    const uint8_t cs[1] = {c_p_f2};
                    const uint8_t* us[1] = {ws->u_sol[1]};
                    uint8_t* r1[1] = {ws->rhs1[p]};
                    run_matvec(kt, 1u, 1u, cs, us, r1, blk, true, false);
                    kt->e4_inv_u_peel(ws->rhs1[p], ws->u_sol[0], dp1, c_p_f1, ia0, blk, stream_out);
                }
            }
            if (dst2 != nullptr) {
                uint8_t* dp2 = dst2 + base_off + static_cast<std::size_t>(p) * L_a + b_off;
                if (deg == 2u) {
                    kt->e2_inv_z_peel(ws->rhs2[p], ws->u_sol[2], ws->u_sol[3], dp2, c_p_f1, c_p_f2, ia0, blk, stream_out);
                } else {
                    const uint8_t cs[1] = {c_p_f1};
                    const uint8_t* us[1] = {ws->u_sol[2]};
                    uint8_t* r2[1] = {ws->rhs2[p]};
                    run_matvec(kt, 1u, 1u, cs, us, r2, blk, true, false);
                    kt->e4_inv_u_peel(ws->rhs2[p], ws->u_sol[3], dp2, c_p_f2, ia0, blk, stream_out);
                }
            }
        }
    }
}

struct FlatRep2TaskCtx {
    const ClayR6EnginePlan* plan;
    const FlatRep2Plan*     rep_plan;
    const uint8_t* const*   node_plane_ptrs;
    uint8_t*                dst1;
    uint8_t*                dst2;
    FlatRep2FastWs*         workers_ws;
    FlatDec6WorkerWs*       fb_workers_ws;
    std::size_t             L6;
    std::size_t             L4;
    std::size_t             super_unit;
    std::size_t             n6;
    bool                    stream_out;
};

void LYNX_CALL flat64_rep2_task(
    void*       arg,
    uint32_t    worker,
    std::size_t begin,
    std::size_t end) noexcept {
    auto* ctx = static_cast<FlatRep2TaskCtx*>(arg);
    FlatRep2FastWs* ws = &ctx->workers_ws[worker];
    FlatDec6WorkerWs* fb_ws = (ctx->fb_workers_ws != nullptr) ? &ctx->fb_workers_ws[worker] : nullptr;
    const std::size_t su = ctx->super_unit;
    if (begin < ctx->n6) {
        const std::size_t e6 = (end < ctx->n6) ? end : ctx->n6;
        flat64_repair2_comp_range(
            ctx->plan, *ctx->rep_plan, 0u, ctx->node_plane_ptrs, ctx->dst1, ctx->dst2,
            0u, ctx->L6, begin * su, e6 * su, ws, fb_ws, ctx->stream_out);
    }
    if (end > ctx->n6) {
        const std::size_t s4 = (begin > ctx->n6) ? (begin - ctx->n6) : 0u;
        const std::size_t e4 = end - ctx->n6;
        flat64_repair2_comp_range(
            ctx->plan, *ctx->rep_plan, 1u, ctx->node_plane_ptrs, ctx->dst1, ctx->dst2,
            6u * ctx->L6, ctx->L4, s4 * su, e4 * su, ws, fb_ws, ctx->stream_out);
    }
}

/* ========================================================================== */
/* ENGINE 2: SHARED16_R6 (Profile 105 — All-Node Shared16-r6-Tz, k in [6,18]) */
/* ========================================================================== */

constexpr std::size_t kSharedEncTileBytes = 4096u; /* 1 full 4 KiB page per plane, <= 32 streams/fiber */
constexpr std::size_t kSharedRepTileBytes = 1024u; /* 8 x 128 B E_2 blocks, L1D-hot */
constexpr std::size_t kSharedDecTileBytes = 512u;  /* 4 x 128 B E_2 blocks, L1D-hot */

struct SharedEnc10WorkerWs {
    alignas(64) uint8_t ws_B[4][16][kSharedEncTileBytes];   /* 256 KiB (L2) */
    alignas(64) uint8_t ws_D[4][16][kSharedEncTileBytes];   /* 256 KiB (L2) */
    alignas(64) uint8_t ws_rowA[4][4][kSharedEncTileBytes]; /*  64 KiB (L2) */
    alignas(64) uint8_t ws_rowC[6][kSharedEncTileBytes];    /*  24 KiB (L1D/L2) */
    alignas(64) uint8_t b10_w1[kSharedEncTileBytes];
    alignas(64) uint8_t b11_w1[kSharedEncTileBytes];
    alignas(64) uint8_t b10_z3[kSharedEncTileBytes];
    alignas(64) uint8_t b11_z2[kSharedEncTileBytes];
    alignas(64) uint8_t D_stage[10][16u * 2048u];              /* 320 KiB linear gather for S <= 32 KiB */
    alignas(64) uint8_t P_stage[6][16u * 2048u];               /* 192 KiB linear NT stage for S <= 32 KiB */
    const uint8_t*      viewB[4][16];
};

struct SharedEncWorkerWs {
    alignas(64) uint8_t zero_tile[kSharedEncTileBytes];
    alignas(64) uint8_t C_dat[18][16][kSharedEncTileBytes];
    alignas(64) uint8_t C_par[6][16][kSharedEncTileBytes];
    const uint8_t*      C_view[18][16];
};

void shared16_encode_10to6_range(
    const ClayR6EnginePlan* plan,
    const uint8_t* const*   data_shards,
    uint8_t* const*         parity_shards,
    std::size_t             w0,
    std::size_t             w1,
    SharedEnc10WorkerWs*    ws,
    bool                    stream_out) noexcept {
    const ClayR6KernelTable* kt = plan->kt;
    const std::size_t L16 = static_cast<std::size_t>(plan->L16);
    const uint8_t a0  = plan->a0_6;
    const uint8_t ia0 = plan->inv_a0_6;

    for (std::size_t t_off = w0; t_off < w1; t_off += kSharedEncTileBytes) {
        const std::size_t blk = (w1 - t_off < kSharedEncTileBytes) ? (w1 - t_off) : kSharedEncTileBytes;
        /* For sub-page planes (S = 32 KiB, L16 == 2048 B), stream 10 linear 32 KiB reads + 6 linear 32 KiB NT writes! */
        const bool stage_32k = stream_out && (t_off == 0u) && (blk == L16) && (L16 <= 2048u);
        const bool inner_stream = stream_out && !stage_32k;

        if (stage_32k) {
            for (uint32_t j = 0u; j < 10u; ++j) {
                kt->copy_stream(ws->D_stage[j], data_shards[j], 16u * blk, 1u, 0u, false);
            }
        }

        auto d_plane = [&](uint32_t j, uint32_t z, std::size_t off) noexcept -> const uint8_t* {
            const std::size_t ps = static_cast<std::size_t>(plan->l2p[j][z]);
            return stage_32k ? (ws->D_stage[j] + ps * blk) : (data_shards[j] + ps * L16 + off);
        };
        auto p_plane = [&](uint32_t r, uint32_t z) noexcept -> uint8_t* {
            const std::size_t ps = static_cast<std::size_t>(plan->l2p[10u + r][z]);
            return stage_32k ? (ws->P_stage[r] + ps * blk) : (parity_shards[r] + ps * L16 + t_off);
        };

        /* Fiber Pass 1 (x = 0..3): <= 12 DRAM input streams active per x! */
        for (uint32_t x = 0u; x < 4u; ++x) {
            for (uint32_t a = 0u; a < 4u; ++a) {
                ws->viewB[a][x + 4u * a] = d_plane(4u + a, x + 4u * a, t_off);
                for (uint32_t b = a + 1u; b < 4u; ++b) {
                    const uint32_t za = x + 4u * b;
                    const uint32_t zb = x + 4u * a;
                    kt->shared16_couple_tz(
                        d_plane(4u + a, za, t_off), d_plane(4u + b, zb, t_off),
                        ws->ws_B[a][za], ws->ws_B[b][zb], a0, blk, false);
                    ws->viewB[a][za] = ws->ws_B[a][za];
                    ws->viewB[b][zb] = ws->ws_B[b][zb];
                }
            }
        }

        /* Fiber Pass 2 (y = 0..3): <= 24 DRAM reads + 12 parity streams per y! */
        for (uint32_t y = 0u; y < 4u; ++y) {
            const uint8_t* viewA[4][4];
            for (uint32_t a = 0u; a < 4u; ++a) {
                viewA[a][a] = d_plane(a, a + 4u * y, t_off);
                for (uint32_t b = a + 1u; b < 4u; ++b) {
                    kt->shared16_couple_tz(
                        d_plane(a, b + 4u * y, t_off), d_plane(b, a + 4u * y, t_off),
                        ws->ws_rowA[a][b], ws->ws_rowA[b][a], a0, blk, false);
                    viewA[a][b] = ws->ws_rowA[a][b];
                    viewA[b][a] = ws->ws_rowA[b][a];
                }
            }

            kt->shared16_couple_tz(
                d_plane(8u, 1u + 4u * y, t_off), d_plane(9u, 0u + 4u * y, t_off),
                ws->ws_rowC[0], ws->ws_rowC[1], a0, blk, false);
            const uint8_t* viewC8[4] = {
                d_plane(8u, 0u + 4u * y, t_off), ws->ws_rowC[0], ws->ws_rowC[2], ws->ws_rowC[3]
            };
            const uint8_t* viewC9[4] = {
                ws->ws_rowC[1], d_plane(9u, 1u + 4u * y, t_off), ws->ws_rowC[4], ws->ws_rowC[5]
            };

            for (uint32_t x = 0u; x < 2u; ++x) {
                const uint32_t z = x + 4u * y;
                const uint8_t* Bin[10] = {
                    viewA[0][x], viewA[1][x], viewA[2][x], viewA[3][x],
                    ws->viewB[0][z], ws->viewB[1][z], ws->viewB[2][z], ws->viewB[3][z],
                    viewC8[x], viewC9[x]
                };
                uint8_t* Bout[6] = {
                    ws->b10_w1, ws->b11_w1,
                    (!inner_stream && y == 0u) ? p_plane(2u, z) : ws->ws_D[0][z],
                    (!inner_stream && y == 1u) ? p_plane(3u, z) : ws->ws_D[1][z],
                    (!inner_stream && y == 2u) ? p_plane(4u, z) : ws->ws_D[2][z],
                    (!inner_stream && y == 3u) ? p_plane(5u, z) : ws->ws_D[3][z]
                };
                kt->xorsym_20mul_10to6(Bin, Bout, blk, false);
                if (inner_stream) {
                    kt->copy_stream(p_plane(2u + y, z), ws->ws_D[y][z], blk, 1u, 0u, true);
                }
                kt->shared16_peel_mixed_tz(
                    d_plane(8u + x, 2u + 4u * y, t_off), ws->b10_w1,
                    p_plane(0u, z), (x == 0u) ? ws->ws_rowC[2] : ws->ws_rowC[4],
                    ia0, blk, inner_stream);
                kt->shared16_peel_mixed_tz(
                    d_plane(8u + x, 3u + 4u * y, t_off), ws->b11_w1,
                    p_plane(1u, z), (x == 0u) ? ws->ws_rowC[3] : ws->ws_rowC[5],
                    ia0, blk, inner_stream);
            }

            for (uint32_t x = 2u; x < 4u; ++x) {
                const uint32_t z = x + 4u * y;
                const uint8_t* Bin[10] = {
                    viewA[0][x], viewA[1][x], viewA[2][x], viewA[3][x],
                    ws->viewB[0][z], ws->viewB[1][z], ws->viewB[2][z], ws->viewB[3][z],
                    viewC8[x], viewC9[x]
                };
                uint8_t* b10_out = (x == 2u) ? (inner_stream ? ws->P_stage[0] : p_plane(0u, z)) : ws->b10_z3;
                uint8_t* b11_out = (x == 3u) ? (inner_stream ? ws->P_stage[0] : p_plane(1u, z)) : ws->b11_z2;
                uint8_t* Bout[6] = {
                    b10_out, b11_out,
                    (!inner_stream && y == 0u) ? p_plane(2u, z) : ws->ws_D[0][z],
                    (!inner_stream && y == 1u) ? p_plane(3u, z) : ws->ws_D[1][z],
                    (!inner_stream && y == 2u) ? p_plane(4u, z) : ws->ws_D[2][z],
                    (!inner_stream && y == 3u) ? p_plane(5u, z) : ws->ws_D[3][z]
                };
                kt->xorsym_20mul_10to6(Bin, Bout, blk, false);
                if (inner_stream) {
                    kt->copy_stream(p_plane(x - 2u, z), ws->P_stage[0], blk, 1u, 0u, true);
                    kt->copy_stream(p_plane(2u + y, z), ws->ws_D[y][z], blk, 1u, 0u, true);
                }
            }

            kt->shared16_couple_tz(
                ws->b10_z3, ws->b11_z2,
                p_plane(0u, 3u + 4u * y), p_plane(1u, 2u + 4u * y),
                a0, blk, inner_stream);
        }

        /* Fiber Pass 3 (x = 0..3): <= 12 parity output streams per x! */
        for (uint32_t x = 0u; x < 4u; ++x) {
            for (uint32_t a = 0u; a < 4u; ++a) {
                for (uint32_t b = a + 1u; b < 4u; ++b) {
                    const uint32_t za = x + 4u * b;
                    const uint32_t zb = x + 4u * a;
                    kt->shared16_couple_tz(
                        ws->ws_D[a][za], ws->ws_D[b][zb],
                        p_plane(2u + a, za), p_plane(2u + b, zb),
                        a0, blk, inner_stream);
                }
            }
        }

        if (stage_32k) {
            for (uint32_t r = 0u; r < 6u; ++r) {
                kt->copy_stream(parity_shards[r], ws->P_stage[r], 16u * blk, 1u, 0u, true);
            }
        }
    }
}

struct SharedEnc10TaskCtx {
    const ClayR6EnginePlan* plan;
    const uint8_t* const*   data_shards;
    uint8_t* const*         parity_shards;
    SharedEnc10WorkerWs*    workers_ws;
    std::size_t             super_unit;
    bool                    stream_out;
};

void LYNX_CALL shared16_encode_10_task(
    void*       arg,
    uint32_t    worker,
    std::size_t begin,
    std::size_t end) noexcept {
    auto* ctx = static_cast<SharedEnc10TaskCtx*>(arg);
    const std::size_t su = ctx->super_unit;
    shared16_encode_10to6_range(
        ctx->plan, ctx->data_shards, ctx->parity_shards,
        begin * su, end * su, &ctx->workers_ws[worker], ctx->stream_out);
}

void shared16_encode_range(
    const ClayR6EnginePlan* plan,
    const uint8_t* const*   data_shards,
    uint8_t* const*         parity_shards,
    std::size_t             w0,
    std::size_t             w1,
    SharedEncWorkerWs*      ws,
    bool                    stream_out) noexcept {
    const ClayR6KernelTable* kt = plan->kt;
    const std::size_t L16 = static_cast<std::size_t>(plan->L16);
    const uint32_t k0     = plan->k0_mother;
    const uint32_t t_grps = plan->t_groups;
    const uint32_t g_mix  = t_grps - 2u;
    const uint32_t g_par  = t_grps - 1u;
    const uint8_t  a0     = plan->a0_6;
    const uint8_t  ia0    = plan->inv_a0_6;

    std::memset(ws->zero_tile, 0, sizeof(ws->zero_tile));

    uint8_t G_m[6 * 18]{};
    for (uint32_t r = 0u; r < 6u; ++r) {
        for (uint32_t c = 0u; c < k0; ++c) {
            G_m[r * k0 + c] = plan->G[r][c];
        }
    }

    auto z_mix = [&](uint32_t f, uint32_t u) noexcept -> uint32_t {
        return ((g_mix & 1u) != 0u) ? (f + 4u * u) : (u + 4u * f);
    };

    for (std::size_t t_off = w0; t_off < w1; t_off += kSharedEncTileBytes) {
        const std::size_t blk = (w1 - t_off < kSharedEncTileBytes) ? (w1 - t_off) : kSharedEncTileBytes;

        auto u_src = [&](uint32_t m, uint32_t z) noexcept -> const uint8_t* {
            if (m < plan->k) {
                return data_shards[m] + static_cast<std::size_t>(plan->l2p[m][z]) * L16 + t_off;
            }
            return ws->zero_tile;
        };
        auto p_dst = [&](uint32_t r, uint32_t z) noexcept -> uint8_t* {
            return parity_shards[r] + static_cast<std::size_t>(plan->l2p[k0 + r][z]) * L16 + t_off;
        };

        for (uint32_t g = 0u; g < g_mix; ++g) {
            const uint32_t st = ((g & 1u) != 0u) ? 4u : 1u;
            for (uint32_t z = 0u; z < 16u; ++z) {
                const uint32_t d = (z / st) & 3u;
                ws->C_view[4u * g + d][z] = u_src(4u * g + d, z);
                for (uint32_t j = d + 1u; j < 4u; ++j) {
                    const uint32_t n1 = 4u * g + j, z1 = z;
                    const uint32_t n2 = 4u * g + d, z2 = z + (j - d) * st;
                    if (n1 >= plan->k && n2 >= plan->k) {
                        ws->C_view[n1][z1] = ws->zero_tile;
                        ws->C_view[n2][z2] = ws->zero_tile;
                    } else {
                        kt->shared16_couple_tz(
                            u_src(n1, z1), u_src(n2, z2),
                            ws->C_dat[n1][z1], ws->C_dat[n2][z2], a0, blk, false);
                        ws->C_view[n1][z1] = ws->C_dat[n1][z1];
                        ws->C_view[n2][z2] = ws->C_dat[n2][z2];
                    }
                }
            }
        }

        const uint32_t m0 = 4u * g_mix;
        const uint32_t m1 = m0 + 1u;
        for (uint32_t f = 0u; f < 4u; ++f) {
            const uint32_t z0 = z_mix(f, 0u);
            const uint32_t z1 = z_mix(f, 1u);
            ws->C_view[m0][z0] = u_src(m0, z0);
            ws->C_view[m1][z1] = u_src(m1, z1);
            if (m0 >= plan->k && m1 >= plan->k) {
                ws->C_view[m0][z1] = ws->zero_tile;
                ws->C_view[m1][z0] = ws->zero_tile;
            } else {
                kt->shared16_couple_tz(
                    u_src(m0, z1), u_src(m1, z0),
                    ws->C_dat[m0][z1], ws->C_dat[m1][z0], a0, blk, false);
                ws->C_view[m0][z1] = ws->C_dat[m0][z1];
                ws->C_view[m1][z0] = ws->C_dat[m1][z0];
            }
        }

        const uint32_t st_par = ((g_par & 1u) != 0u) ? 4u : 1u;

        for (uint32_t f = 0u; f < 4u; ++f) {
            for (uint32_t u = 0u; u < 2u; ++u) {
                const uint32_t z = z_mix(f, u);
                const uint32_t d_par = (z / st_par) & 3u;
                const uint8_t* in_p[18];
                for (uint32_t c = 0u; c < k0; ++c) in_p[c] = ws->C_view[c][z];
                uint8_t* out_p[6];
                for (uint32_t r = 0u; r < 6u; ++r) {
                    out_p[r] = (!stream_out && r == 2u + d_par) ? p_dst(r, z) : ws->C_par[r][z];
                }
                if (k0 == 10u) {
                    kt->xorsym_20mul_10to6(in_p, out_p, blk, false);
                } else {
                    run_matvec(kt, 6u, k0, G_m, in_p, out_p, blk, false, false);
                }
                if (stream_out) {
                    kt->copy_stream(p_dst(2u + d_par, z), ws->C_par[2u + d_par][z], blk, 1u, 0u, true);
                }
            }
            for (uint32_t u = 0u; u < 2u; ++u) {
                const uint32_t z_u   = z_mix(f, u);
                const uint32_t m_dat = 4u * g_mix + u;
                for (uint32_t w = 2u; w < 4u; ++w) {
                    const uint32_t z_w   = z_mix(f, w);
                    const uint32_t r_par = w - 2u;
                    const uint8_t* d_kn  = (m_dat < plan->k) ? u_src(m_dat, z_w) : nullptr;
                    kt->shared16_peel_mixed_tz(
                        d_kn, ws->C_par[r_par][z_u],
                        p_dst(r_par, z_u), ws->C_dat[m_dat][z_w],
                        ia0, blk, stream_out);
                    ws->C_view[m_dat][z_w] = ws->C_dat[m_dat][z_w];
                }
            }
        }

        for (uint32_t f = 0u; f < 4u; ++f) {
            for (uint32_t u = 2u; u < 4u; ++u) {
                const uint32_t z = z_mix(f, u);
                const uint32_t d_par = (z / st_par) & 3u;
                const uint8_t* in_p[18];
                for (uint32_t c = 0u; c < k0; ++c) in_p[c] = ws->C_view[c][z];
                uint8_t* out_p[6];
                for (uint32_t r = 0u; r < 6u; ++r) {
                    out_p[r] = (!stream_out && ((r == 0u && u == 2u) || (r == 1u && u == 3u) || (r == 2u + d_par)))
                                   ? p_dst(r, z)
                                   : ws->C_par[r][z];
                }
                if (k0 == 10u) {
                    kt->xorsym_20mul_10to6(in_p, out_p, blk, false);
                } else {
                    run_matvec(kt, 6u, k0, G_m, in_p, out_p, blk, false, false);
                }
                if (stream_out) {
                    kt->copy_stream(p_dst(u - 2u, z), ws->C_par[u - 2u][z], blk, 1u, 0u, true);
                    kt->copy_stream(p_dst(2u + d_par, z), ws->C_par[2u + d_par][z], blk, 1u, 0u, true);
                }
            }
            const uint32_t z2 = z_mix(f, 2u);
            const uint32_t z3 = z_mix(f, 3u);
            kt->shared16_couple_tz(
                ws->C_par[0][z3], ws->C_par[1][z2],
                p_dst(0u, z3), p_dst(1u, z2), a0, blk, stream_out);
        }

        for (uint32_t z = 0u; z < 16u; ++z) {
            const uint32_t d = (z / st_par) & 3u;
            for (uint32_t j = d + 1u; j < 4u; ++j) {
                const uint32_t z1 = z;
                const uint32_t z2 = z + (j - d) * st_par;
                kt->shared16_couple_tz(
                    ws->C_par[2u + j][z1], ws->C_par[2u + d][z2],
                    p_dst(2u + j, z1), p_dst(2u + d, z2), a0, blk, stream_out);
            }
        }
    }
}

struct SharedEncTaskCtx {
    const ClayR6EnginePlan* plan;
    const uint8_t* const*   data_shards;
    uint8_t* const*         parity_shards;
    SharedEncWorkerWs*      workers_ws;
    std::size_t             super_unit;
    bool                    stream_out;
};

void LYNX_CALL shared16_encode_task(
    void*       arg,
    uint32_t    worker,
    std::size_t begin,
    std::size_t end) noexcept {
    auto* ctx = static_cast<SharedEncTaskCtx*>(arg);
    const std::size_t su = ctx->super_unit;
    shared16_encode_range(
        ctx->plan, ctx->data_shards, ctx->parity_shards,
        begin * su, end * su, &ctx->workers_ws[worker], ctx->stream_out);
}

/* SHARED16_R6 All-Node Asymmetric Sibling-Projection 1-Loss Repair (3.50 S @ 10+6, <= 2 extents) */
struct SharedRep1Plan {
    uint32_t       ext_f;
    uint32_t       mf;
    uint32_t       gf;
    uint32_t       uf;
    uint32_t       df;
    uint32_t       st_f;
    uint32_t       gp;
    uint32_t       bf;
    uint32_t       FE[18];      /* k0 = N_m - 6 known mother slots */
    int32_t        m_to_ext[24];/* mother -> ext_node, or -1 if virtual zero */
    uint8_t        M4[4 * 18];  /* 4 x k0 scalar Vandermonde projection rows for group gf */
    XorSym4x10Plan xs4;
};

struct SharedRep1WorkerWs {
    alignas(64) uint8_t zero_tile[kSharedRepTileBytes];
    alignas(64) uint8_t C_kn[18][4][kSharedRepTileBytes];
    alignas(64) uint8_t C_fg[4][kSharedRepTileBytes];
};

bool mask_bit_is_set(const lynx_mask_t& m, uint32_t bit) noexcept {
    if (bit >= 256u) return false;
    return ((m.words[bit >> 6u] >> (bit & 63u)) & UINT64_C(1)) != 0u;
}

void build_mother_to_ext_map(const ClayR6EnginePlan* plan, int32_t m_to_ext[24]) noexcept {
    for (uint32_t i = 0u; i < 24u; ++i) m_to_ext[i] = -1;
    for (uint32_t j = 0u; j < plan->k; ++j) m_to_ext[j] = static_cast<int32_t>(j);
    for (uint32_t r = 0u; r < 6u; ++r) m_to_ext[plan->k0_mother + r] = static_cast<int32_t>(plan->k + r);
}

uint32_t select_shared16_rep1_partner_group(
    const ClayR6EnginePlan* plan,
    uint32_t                gf,
    uint32_t                uf,
    const lynx_mask_t&      slow_mask) noexcept {
    const uint32_t df = gf & 1u;
    const uint32_t u1 = uf ^ 2u;
    const uint32_t u2 = uf ^ 3u;
    int32_t m_to_ext[24];
    build_mother_to_ext_map(plan, m_to_ext);

    uint32_t best_gp    = (gf ^ 2u) < plan->t_groups ? (gf ^ 2u) : ((df == 0u) ? 0u : 1u);
    int32_t  best_score = -1;
    for (uint32_t g = df; g < plan->t_groups; g += 2u) {
        if (g == gf) continue;
        const int32_t e1  = m_to_ext[4u * g + u1];
        const int32_t e2  = m_to_ext[4u * g + u2];
        const int32_t eh  = m_to_ext[4u * g + uf];
        int32_t real_omit = ((e1 >= 0) ? 1 : 0) + ((e2 >= 0) ? 1 : 0);
        int32_t slow_save = 0;
        if (e1 >= 0 && mask_bit_is_set(slow_mask, static_cast<uint32_t>(e1))) slow_save += 2;
        if (e2 >= 0 && mask_bit_is_set(slow_mask, static_cast<uint32_t>(e2))) slow_save += 2;
        if (eh >= 0 && mask_bit_is_set(slow_mask, static_cast<uint32_t>(eh))) slow_save += 1;
        const int32_t score = slow_save * 16 + real_omit;
        if (score > best_score) {
            best_score = score;
            best_gp    = g;
        }
    }
    return best_gp;
}

bool build_shared16_rep1_plan(
    const ClayR6EnginePlan* plan,
    uint32_t                ext_f,
    const lynx_mask_t&      slow_mask,
    SharedRep1Plan*         rp) noexcept {
    rp->ext_f = ext_f;
    rp->mf    = clay_r6_external_to_mother(plan, ext_f);
    rp->gf    = rp->mf / 4u;
    rp->uf    = rp->mf & 3u;
    rp->df    = rp->gf & 1u;
    rp->st_f  = (rp->df != 0u) ? 4u : 1u;
    rp->bf    = rp->uf ^ 1u;
    rp->gp    = select_shared16_rep1_partner_group(plan, rp->gf, rp->uf, slow_mask);
    build_mother_to_ext_map(plan, rp->m_to_ext);

    const uint32_t E6[6] = {
        4u * rp->gf + 0u,
        4u * rp->gf + 1u,
        4u * rp->gf + 2u,
        4u * rp->gf + 3u,
        4u * rp->gp + (rp->uf ^ 2u),
        4u * rp->gp + (rp->uf ^ 3u)
    };
    bool in_e6[24]{};
    for (uint32_t i = 0u; i < 6u; ++i) in_e6[E6[i]] = true;

    const uint32_t k0 = plan->k0_mother;
    uint32_t fc = 0u;
    for (uint32_t m = 0u; m < plan->n_mother; ++m) {
        if (!in_e6[m]) rp->FE[fc++] = m;
    }
    if (fc != k0) return false;

    /* Invert 6x6 Consecutive Vandermonde V_{E6}[r, c] = E6[c]^r: */
    uint8_t VE[36], VEi[36];
    for (uint32_t r = 0u; r < 6u; ++r) {
        for (uint32_t c = 0u; c < 6u; ++c) {
            VE[r * 6u + c] = gf_pow(static_cast<uint8_t>(E6[c]), r);
        }
    }
    if (!invert_matrix_6x6(VE, VEi)) return false;

    uint8_t M4_10[4][10]{};
    for (uint32_t row = 0u; row < 4u; ++row) {
        for (uint32_t c = 0u; c < k0; ++c) {
            uint8_t acc = 0u;
            const uint8_t x = static_cast<uint8_t>(rp->FE[c]);
            for (uint32_t r = 0u; r < 6u; ++r) {
                acc = static_cast<uint8_t>(acc ^ gf_mul(VEi[row * 6u + r], gf_pow(x, r)));
            }
            rp->M4[row * k0 + c] = acc;
            if (k0 == 10u) M4_10[row][c] = acc;
        }
    }
    rp->xs4.valid = false;
    if (k0 == 10u) {
        (void)try_build_xorsym_4x10_rows0123(M4_10, &rp->xs4);
    }
    return true;
}

void shared16_repair1_logical_mask(
    const ClayR6EnginePlan* plan,
    const SharedRep1Plan&   rp,
    uint32_t                ext_h,
    uint8_t                 out_mask[16]) noexcept {
    std::memset(out_mask, 0, 16u);
    if (ext_h == rp.ext_f) return;
    const uint32_t mh = clay_r6_external_to_mother(plan, ext_h);
    const uint32_t gh = mh / 4u;
    const uint32_t uh = mh & 3u;
    const uint32_t dh = gh & 1u;

    if (gh == rp.gp) {
        if (uh == rp.uf) {
            for (uint32_t z = 0u; z < 16u; ++z) {
                const uint32_t d = (z / rp.st_f) & 3u;
                if (d == rp.uf || d == rp.bf) out_mask[z] = 1u;
            }
        } else if (uh == rp.bf) {
            for (uint32_t z = 0u; z < 16u; ++z) {
                if (((z / rp.st_f) & 3u) == rp.uf) out_mask[z] = 1u;
            }
        }
        return; /* Other 2 siblings in partner group gp read 0 bytes! */
    }
    if (dh == rp.df && gh != rp.gf && uh == rp.uf) {
        /* Third same-axis group (only when N_m >= 20): hub reads all 16 planes (1 extent). */
        std::memset(out_mask, 1u, 16u);
        return;
    }
    for (uint32_t z = 0u; z < 16u; ++z) {
        if (((z / rp.st_f) & 3u) == rp.uf) out_mask[z] = 1u;
    }
}

void shared16_repair1_range(
    const ClayR6EnginePlan* plan,
    const SharedRep1Plan&   rp,
    const uint8_t* const*   node_phys_ptrs,
    uint8_t*                dst_shard,
    std::size_t             w0,
    std::size_t             w1,
    SharedRep1WorkerWs*     ws,
    bool                    stream_out) noexcept {
    const ClayR6KernelTable* kt = plan->kt;
    const std::size_t L16 = static_cast<std::size_t>(plan->L16);
    const uint32_t k0     = plan->k0_mother;
    const uint8_t  a0     = plan->a0_6;
    const uint8_t  ia0    = plan->inv_a0_6;

    std::memset(ws->zero_tile, 0, sizeof(ws->zero_tile));

    uint32_t z_slice[4];
    int32_t  z_to_q[16];
    for (uint32_t z = 0u; z < 16u; ++z) z_to_q[z] = -1;
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t z = (rp.df == 0u) ? (rp.uf + 4u * q) : (q + 4u * rp.uf);
        z_slice[q] = z;
        z_to_q[z]  = static_cast<int32_t>(q);
    }

    int32_t fe_idx[24];
    for (uint32_t m = 0u; m < 24u; ++m) fe_idx[m] = -1;
    for (uint32_t c = 0u; c < k0; ++c) fe_idx[rp.FE[c]] = static_cast<int32_t>(c);

    for (std::size_t t_off = w0; t_off < w1; t_off += kSharedRepTileBytes) {
        const std::size_t blk = (w1 - t_off < kSharedRepTileBytes) ? (w1 - t_off) : kSharedRepTileBytes;
        const uint8_t* C_view[18][4]{};

        auto m_raw = [&](uint32_t m, uint32_t z) noexcept -> const uint8_t* {
            const int32_t ext = rp.m_to_ext[m];
            if (ext < 0) return ws->zero_tile;
            const uint32_t pslot = plan->l2p[m][z];
            return node_phys_ptrs[static_cast<uint32_t>(ext) * 16u + pslot] + t_off;
        };

        for (uint32_t g = 0u; g < plan->t_groups; ++g) {
            if (g == rp.gf) continue;
            const uint32_t dg = g & 1u;
            const uint32_t st = (dg != 0u) ? 4u : 1u;

            if (dg != rp.df) {
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t z = z_slice[q];
                    const uint32_t d = (z / st) & 3u;
                    const int32_t cd = fe_idx[4u * g + d];
                    C_view[cd][q] = m_raw(4u * g + d, z);
                    for (uint32_t j = d + 1u; j < 4u; ++j) {
                        const uint32_t n1 = 4u * g + j, z1 = z;
                        const uint32_t n2 = 4u * g + d, z2 = z + (j - d) * st;
                        const int32_t q1 = z_to_q[z1];
                        const int32_t q2 = z_to_q[z2];
                        const int32_t c1 = fe_idx[n1];
                        const int32_t c2 = fe_idx[n2];
                        kt->shared16_couple_tz(
                            m_raw(n1, z1), m_raw(n2, z2),
                            ws->C_kn[c1][q1], ws->C_kn[c2][q2], a0, blk, false);
                        C_view[c1][q1] = ws->C_kn[c1][q1];
                        C_view[c2][q2] = ws->C_kn[c2][q2];
                    }
                }
            } else {
                const uint32_t m_hub = 4u * g + rp.uf;
                const int32_t  c_hub = fe_idx[m_hub];
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t z = z_slice[q];
                    C_view[c_hub][q] = m_raw(m_hub, z);
                    for (uint32_t u = 0u; u < 4u; ++u) {
                        if (u == rp.uf) continue;
                        const uint32_t m_sib = 4u * g + u;
                        const int32_t  c_sib = fe_idx[m_sib];
                        if (c_sib < 0) continue;
                        const uint32_t z_hub_partner = static_cast<uint32_t>(
                            static_cast<int32_t>(z) +
                            (static_cast<int32_t>(u) - static_cast<int32_t>(rp.uf)) * static_cast<int32_t>(st));
                        kt->shared16_couple_tz(
                            m_raw(m_sib, z), m_raw(m_hub, z_hub_partner),
                            ws->C_kn[c_sib][q], nullptr, a0, blk, false);
                        C_view[c_sib][q] = ws->C_kn[c_sib][q];
                    }
                }
            }
        }

        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t z = z_slice[q];
            const uint8_t* in_p[18];
            for (uint32_t c = 0u; c < k0; ++c) in_p[c] = C_view[c][q];
            uint8_t* d_diag = dst_shard + static_cast<std::size_t>(plan->l2p[rp.mf][z]) * L16 + t_off;
            uint8_t* out_fg[4] = {ws->C_fg[0], ws->C_fg[1], ws->C_fg[2], ws->C_fg[3]};
            if (!stream_out) {
                out_fg[rp.uf] = d_diag;
            }

            if (k0 == 10u && rp.xs4.valid) {
                for (uint32_t pair_i = 0u; pair_i < 2u; ++pair_i) {
                    const uint8_t* p_ord[10];
                    for (uint32_t j = 0u; j < 10u; ++j) p_ord[j] = in_p[rp.xs4.rp_in[pair_i][j]];
                    kt->xorsym_pair_10in(
                        p_ord, out_fg[2u * pair_i], out_fg[2u * pair_i + 1u],
                        blk, &rp.xs4.pairs[pair_i], false, false);
                }
            } else {
                run_matvec(kt, 4u, k0, rp.M4, in_p, out_fg, blk, false, false);
            }

            if (stream_out) {
                kt->copy_stream(d_diag, ws->C_fg[rp.uf], blk, 1u, 0u, true);
            }

            for (uint32_t u = 0u; u < 4u; ++u) {
                if (u == rp.uf) continue;
                const uint32_t m_peer = 4u * rp.gf + u;
                const uint32_t z_tgt  = static_cast<uint32_t>(
                    static_cast<int32_t>(z) +
                    (static_cast<int32_t>(u) - static_cast<int32_t>(rp.uf)) * static_cast<int32_t>(rp.st_f));
                uint8_t* d_tgt = dst_shard + static_cast<std::size_t>(plan->l2p[rp.mf][z_tgt]) * L16 + t_off;
                const uint8_t* u_peer = (rp.m_to_ext[m_peer] >= 0) ? m_raw(m_peer, z) : nullptr;
                kt->shared16_peel_offdiag_tz(ws->C_fg[u], u_peer, d_tgt, ia0, blk, stream_out);
            }
        }
    }
}

struct SharedRep1TaskCtx {
    const ClayR6EnginePlan* plan;
    const SharedRep1Plan*   rep_plan;
    const uint8_t* const*   node_phys_ptrs;
    uint8_t*                dst_shard;
    SharedRep1WorkerWs*     workers_ws;
    std::size_t             super_unit;
    bool                    stream_out;
};

void LYNX_CALL shared16_rep1_task(
    void*       arg,
    uint32_t    worker,
    std::size_t begin,
    std::size_t end) noexcept {
    auto* ctx = static_cast<SharedRep1TaskCtx*>(arg);
    const std::size_t su = ctx->super_unit;
    shared16_repair1_range(
        ctx->plan, *ctx->rep_plan, ctx->node_phys_ptrs, ctx->dst_shard,
        begin * su, end * su, &ctx->workers_ws[worker], ctx->stream_out);
}

/* SHARED16_R6 Tarjan-SCC + 21-Mul XorSym + matvec_3rows 6-Loss Solver (all k in [6, 18]) */
constexpr uint32_t kMaxMixedPairs  = 72u;
constexpr uint32_t kMaxMixedCoords = 144u;

struct SharedMixedPair {
    uint8_t e_loc;
    uint8_t e_node;
    uint8_t z_e;
    uint8_t f_loc;
    uint8_t f_node;
    uint8_t z_f;
    uint8_t pad[2];
};

struct SharedSccBlock {
    uint16_t var_beg;
    uint16_t var_cnt;
    uint16_t in_beg;
    uint16_t in_cnt;
    uint32_t inv_off;
    uint32_t in_mat_off;
};

struct SharedDec6Plan {
    uint32_t        E[6];        /* 6 erased mother nodes */
    uint32_t        FE[18];      /* k0 known mother nodes (real survivors + virtual zeros) */
    bool            is_e[24];
    int32_t         f_loc[24];
    int32_t         e_loc[24];
    int32_t         m_to_ext[24];
    uint8_t         R_E[6 * 18]; /* 6 x k0 */
    XorSym6x10Plan  xorsym;
    uint32_t        num_mps;
    SharedMixedPair mps[kMaxMixedPairs];
    uint32_t        num_sccs;
    SharedSccBlock  sccs[kMaxMixedPairs];
    uint8_t         scc_vars[kMaxMixedPairs];
    uint8_t         scc_in_vars[kMaxMixedPairs * kMaxMixedPairs];
    uint8_t         inv_pool[kMaxMixedCoords * kMaxMixedCoords];
    uint8_t         in_mat_pool[kMaxMixedCoords * kMaxMixedCoords];
};

struct SharedDec6WorkerWs {
    alignas(64) uint8_t zero_tile[kSharedDecTileBytes];
    alignas(64) uint8_t BF[18][16][kSharedDecTileBytes];
    alignas(64) uint8_t BE[6][16][kSharedDecTileBytes];
    alignas(64) uint8_t X_deint[kMaxMixedCoords][kSharedDecTileBytes / 2u];
    alignas(64) uint8_t rhs_scc[kMaxMixedCoords][kSharedDecTileBytes / 2u];
    alignas(64) uint8_t x_inter[kSharedDecTileBytes];
    alignas(64) uint8_t tmp_inter[kSharedDecTileBytes];
    const uint8_t*      BF_view[18][16];
    bool                has_dBF[18][16];
    uint8_t*            r_ptrs[kMaxMixedCoords];
    const uint8_t*      in_p[kMaxMixedCoords];
    uint8_t*            x_out[kMaxMixedCoords];
    const uint8_t*      r_c[kMaxMixedCoords];
};

struct SharedDec6BuildScratch {
    uint8_t adj[kMaxMixedPairs][kMaxMixedPairs];
    uint8_t adj_cnt[kMaxMixedPairs];
    int32_t disc[kMaxMixedPairs];
    int32_t low[kMaxMixedPairs];
    bool    on_stk[kMaxMixedPairs];
    uint8_t stk[kMaxMixedPairs];
    uint8_t call_u[kMaxMixedPairs];
    uint8_t call_ei[kMaxMixedPairs];
    uint8_t solved_list[kMaxMixedPairs];
};

bool build_shared16_dec6_plan(
    const ClayR6EnginePlan* plan,
    const uint32_t          E_mother[6],
    SharedDec6Plan*         pl,
    Arena&                  arena) noexcept {
    const std::size_t saved_arena_off = arena.off;
    const uint32_t n_m = plan->n_mother;
    const uint32_t k0  = plan->k0_mother;
    build_mother_to_ext_map(plan, pl->m_to_ext);

    for (uint32_t i = 0u; i < 24u; ++i) {
        pl->is_e[i]  = false;
        pl->f_loc[i] = -1;
        pl->e_loc[i] = -1;
    }
    for (uint32_t i = 0u; i < 6u; ++i) {
        const uint32_t m = E_mother[i];
        if (m >= n_m || pl->m_to_ext[m] < 0) return false;
        pl->E[i]     = m;
        pl->is_e[m]  = true;
        pl->e_loc[m] = static_cast<int32_t>(i);
    }
    uint32_t fc = 0u;
    for (uint32_t m = 0u; m < n_m; ++m) {
        if (!pl->is_e[m]) {
            pl->FE[fc]   = m;
            pl->f_loc[m] = static_cast<int32_t>(fc);
            ++fc;
        }
    }
    if (fc != k0) return false;

    uint8_t VE[36], VEi[36];
    for (uint32_t r = 0u; r < 6u; ++r) {
        for (uint32_t c = 0u; c < 6u; ++c) {
            VE[r * 6u + c] = gf_pow(static_cast<uint8_t>(pl->E[c]), r);
        }
    }
    if (!invert_matrix_6x6(VE, VEi)) return false;

    uint8_t R_10[6][10]{};
    for (uint32_t r = 0u; r < 6u; ++r) {
        for (uint32_t c = 0u; c < k0; ++c) {
            uint8_t acc = 0u;
            const uint8_t x = static_cast<uint8_t>(pl->FE[c]);
            for (uint32_t q = 0u; q < 6u; ++q) {
                acc = static_cast<uint8_t>(acc ^ gf_mul(VEi[r * 6u + q], gf_pow(x, q)));
            }
            pl->R_E[r * k0 + c] = acc;
            if (k0 == 10u) R_10[r][c] = acc;
        }
    }
    pl->xorsym.valid = false;
    if (n_m == 16u && k0 == 10u) {
        (void)try_build_xorsym_6x10(pl->E, pl->FE, R_10, &pl->xorsym);
    }

    pl->num_mps = 0u;
    for (uint32_t g = 0u; g < plan->t_groups; ++g) {
        const uint32_t st = ((g & 1u) != 0u) ? 4u : 1u;
        for (uint32_t z = 0u; z < 16u; ++z) {
            const uint32_t d = (z / st) & 3u;
            for (uint32_t j = d + 1u; j < 4u; ++j) {
                const uint32_t n1 = 4u * g + j, z1 = z;
                const uint32_t n2 = 4u * g + d, z2 = z + (j - d) * st;
                if (pl->is_e[n1] != pl->is_e[n2]) {
                    const uint32_t en = pl->is_e[n1] ? n1 : n2;
                    const uint32_t ze = pl->is_e[n1] ? z1 : z2;
                    const uint32_t fn = pl->is_e[n1] ? n2 : n1;
                    const uint32_t zf = pl->is_e[n1] ? z2 : z1;
                    if (pl->num_mps >= kMaxMixedPairs) return false;
                    SharedMixedPair& mp = pl->mps[pl->num_mps++];
                    mp.e_loc  = static_cast<uint8_t>(pl->e_loc[en]);
                    mp.e_node = static_cast<uint8_t>(en);
                    mp.z_e    = static_cast<uint8_t>(ze);
                    mp.f_loc  = static_cast<uint8_t>(pl->f_loc[fn]);
                    mp.f_node = static_cast<uint8_t>(fn);
                    mp.z_f    = static_cast<uint8_t>(zf);
                }
            }
        }
    }

    const uint32_t M = pl->num_mps;
    pl->num_sccs = 0u;
    if (M == 0u) return true;

    auto* bsc = reinterpret_cast<SharedDec6BuildScratch*>(
        arena_alloc(arena, sizeof(SharedDec6BuildScratch)));
    uint8_t* mat_tmp = arena_alloc(arena, kMaxMixedCoords * kMaxMixedCoords);
    uint8_t* aug_tmp = arena_alloc(arena, kMaxMixedCoords * 2u * kMaxMixedCoords);
    if (bsc == nullptr || mat_tmp == nullptr || aug_tmp == nullptr) {
        arena.off = saved_arena_off;
        return false;
    }

    for (uint32_t m = 0u; m < M; ++m) {
        bsc->adj_cnt[m] = 0u;
        bsc->disc[m]    = -1;
        bsc->low[m]     = -1;
        bsc->on_stk[m]  = false;
        for (uint32_t l = 0u; l < M; ++l) {
            if (pl->mps[m].z_e == pl->mps[l].z_f &&
                pl->R_E[static_cast<uint32_t>(pl->mps[m].e_loc) * k0 + pl->mps[l].f_loc] != 0u) {
                bsc->adj[m][bsc->adj_cnt[m]++] = static_cast<uint8_t>(l);
            }
        }
    }

    uint32_t stk_top    = 0u;
    int32_t  timer      = 0;
    uint32_t call_top   = 0u;
    uint16_t var_cursor = 0u;

    for (uint32_t root = 0u; root < M; ++root) {
        if (bsc->disc[root] >= 0) continue;
        bsc->disc[root]      = timer;
        bsc->low[root]       = timer++;
        bsc->stk[stk_top++]  = static_cast<uint8_t>(root);
        bsc->on_stk[root]    = true;
        bsc->call_u[0]       = static_cast<uint8_t>(root);
        bsc->call_ei[0]      = 0u;
        call_top             = 1u;

        while (call_top > 0u) {
            const uint32_t u  = bsc->call_u[call_top - 1u];
            const uint32_t ei = bsc->call_ei[call_top - 1u];
            if (ei < bsc->adj_cnt[u]) {
                bsc->call_ei[call_top - 1u] = static_cast<uint8_t>(ei + 1u);
                const uint32_t v = bsc->adj[u][ei];
                if (bsc->disc[v] < 0) {
                    bsc->disc[v]         = timer;
                    bsc->low[v]          = timer++;
                    bsc->stk[stk_top++]  = static_cast<uint8_t>(v);
                    bsc->on_stk[v]       = true;
                    bsc->call_u[call_top]  = static_cast<uint8_t>(v);
                    bsc->call_ei[call_top] = 0u;
                    ++call_top;
                } else if (bsc->on_stk[v] && bsc->disc[v] < bsc->low[u]) {
                    bsc->low[u] = bsc->disc[v];
                }
            } else {
                --call_top;
                if (call_top > 0u) {
                    const uint32_t p = bsc->call_u[call_top - 1u];
                    if (bsc->low[u] < bsc->low[p]) bsc->low[p] = bsc->low[u];
                }
                if (bsc->low[u] == bsc->disc[u]) {
                    SharedSccBlock& sb = pl->sccs[pl->num_sccs++];
                    sb.var_beg = var_cursor;
                    uint16_t cnt = 0u;
                    for (;;) {
                        const uint8_t w = bsc->stk[--stk_top];
                        bsc->on_stk[w] = false;
                        pl->scc_vars[var_cursor + cnt] = w;
                        ++cnt;
                        if (w == u) break;
                    }
                    for (uint16_t a = 0u; a < cnt; ++a) {
                        for (uint16_t b = a + 1u; b < cnt; ++b) {
                            if (pl->scc_vars[var_cursor + b] < pl->scc_vars[var_cursor + a]) {
                                const uint8_t t = pl->scc_vars[var_cursor + a];
                                pl->scc_vars[var_cursor + a] = pl->scc_vars[var_cursor + b];
                                pl->scc_vars[var_cursor + b] = t;
                            }
                        }
                    }
                    sb.var_cnt = cnt;
                    var_cursor = static_cast<uint16_t>(var_cursor + cnt);
                }
            }
        }
    }

    const uint8_t ia0 = plan->inv_a0_6;
    auto add_rho_blk = [&](uint8_t* dst, uint32_t stride, uint32_t r0, uint32_t c0, uint8_t rc) noexcept {
        if (rc == 0u) return;
        const uint8_t ra = gf_mul(rc, ia0);
        dst[(r0 + 0u) * stride + (c0 + 0u)] ^= rc;
        dst[(r0 + 0u) * stride + (c0 + 1u)] ^= rc;
        dst[(r0 + 1u) * stride + (c0 + 0u)] ^= ra;
        dst[(r0 + 1u) * stride + (c0 + 1u)] ^= static_cast<uint8_t>(rc ^ ra);
    };

    uint32_t solved_cnt = 0u;
    uint16_t in_cursor  = 0u;
    uint32_t inv_off    = 0u;
    uint32_t in_mat_off = 0u;

    for (uint32_t si = 0u; si < pl->num_sccs; ++si) {
        SharedSccBlock& sb = pl->sccs[si];
        const uint32_t S_sz = sb.var_cnt;
        const uint32_t BD   = 2u * S_sz;
        sb.inv_off = inv_off;
        if (S_sz > 1u) {
            std::memset(mat_tmp, 0, BD * BD);
            for (uint32_t bi = 0u; bi < BD; ++bi) mat_tmp[bi * BD + bi] = 1u;
            for (uint32_t i = 0u; i < S_sz; ++i) {
                const uint32_t m = pl->scc_vars[sb.var_beg + i];
                for (uint32_t j = 0u; j < S_sz; ++j) {
                    const uint32_t l = pl->scc_vars[sb.var_beg + j];
                    if (pl->mps[m].z_e == pl->mps[l].z_f) {
                        const uint8_t rc = pl->R_E[static_cast<uint32_t>(pl->mps[m].e_loc) * k0 + pl->mps[l].f_loc];
                        add_rho_blk(mat_tmp, BD, 2u * i, 2u * j, rc);
                    }
                }
            }
            if (inv_off + BD * BD > sizeof(pl->inv_pool) ||
                !invert_matrix_arena(BD, mat_tmp, pl->inv_pool + inv_off, aug_tmp)) {
                arena.off = saved_arena_off;
                return false;
            }
            inv_off += BD * BD;
        }

        sb.in_beg = in_cursor;
        uint16_t ic = 0u;
        for (uint32_t p = 0u; p < solved_cnt; ++p) {
            const uint32_t l = bsc->solved_list[p];
            bool touches = false;
            for (uint32_t i = 0u; i < S_sz; ++i) {
                const uint32_t m = pl->scc_vars[sb.var_beg + i];
                if (pl->mps[m].z_e == pl->mps[l].z_f &&
                    pl->R_E[static_cast<uint32_t>(pl->mps[m].e_loc) * k0 + pl->mps[l].f_loc] != 0u) {
                    touches = true;
                    break;
                }
            }
            if (touches) {
                pl->scc_in_vars[in_cursor + ic] = static_cast<uint8_t>(l);
                ++ic;
            }
        }
        sb.in_cnt = ic;
        in_cursor = static_cast<uint16_t>(in_cursor + ic);

        if (ic > 0u) {
            const uint32_t ID = 2u * static_cast<uint32_t>(ic);
            if (in_mat_off + BD * ID > sizeof(pl->in_mat_pool)) {
                arena.off = saved_arena_off;
                return false;
            }
            sb.in_mat_off = in_mat_off;
            uint8_t* imat = pl->in_mat_pool + in_mat_off;
            std::memset(imat, 0, BD * ID);
            for (uint32_t i = 0u; i < S_sz; ++i) {
                const uint32_t m = pl->scc_vars[sb.var_beg + i];
                for (uint32_t j = 0u; j < ic; ++j) {
                    const uint32_t l = pl->scc_in_vars[sb.in_beg + j];
                    if (pl->mps[m].z_e == pl->mps[l].z_f) {
                        const uint8_t rc = pl->R_E[static_cast<uint32_t>(pl->mps[m].e_loc) * k0 + pl->mps[l].f_loc];
                        add_rho_blk(imat, ID, 2u * i, 2u * j, rc);
                    }
                }
            }
            in_mat_off += BD * ID;
        } else {
            sb.in_mat_off = 0u;
        }

        for (uint32_t i = 0u; i < S_sz; ++i) {
            bsc->solved_list[solved_cnt++] = pl->scc_vars[sb.var_beg + i];
        }
    }
    arena.off = saved_arena_off;
    return true;
}

void shared16_decode6_range(
    const ClayR6EnginePlan* plan,
    const SharedDec6Plan&   pl,
    const uint8_t* const*   node_phys_ptrs,
    uint8_t* const          out_shards[6],
    std::size_t             w0,
    std::size_t             w1,
    SharedDec6WorkerWs*     ws,
    bool                    stream_out) noexcept {
    const ClayR6KernelTable* kt = plan->kt;
    const std::size_t L16 = static_cast<std::size_t>(plan->L16);
    const uint32_t k0     = plan->k0_mother;
    const uint8_t  a0     = plan->a0_6;
    const uint8_t  ia0    = plan->inv_a0_6;

    std::memset(ws->zero_tile, 0, sizeof(ws->zero_tile));

    for (std::size_t t_off = w0; t_off < w1; t_off += kSharedDecTileBytes) {
        const std::size_t blk = (w1 - t_off < kSharedDecTileBytes) ? (w1 - t_off) : kSharedDecTileBytes;
        const std::size_t coord_len = blk / 2u;
        const std::size_t n_sb = coord_len / 64u;
        std::memset(ws->has_dBF, 0, sizeof(ws->has_dBF));

        auto s_ptr = [&](uint32_t floc, uint32_t z) noexcept -> const uint8_t* {
            const uint32_t m = pl.FE[floc];
            const int32_t ext = pl.m_to_ext[m];
            if (ext < 0) return ws->zero_tile;
            const uint32_t pslot = plan->l2p[m][z];
            return node_phys_ptrs[static_cast<uint32_t>(ext) * 16u + pslot] + t_off;
        };

        for (uint32_t g = 0u; g < plan->t_groups; ++g) {
            const uint32_t st = ((g & 1u) != 0u) ? 4u : 1u;
            for (uint32_t z = 0u; z < 16u; ++z) {
                const uint32_t d  = (z / st) & 3u;
                const uint32_t nd = 4u * g + d;
                if (!pl.is_e[nd]) {
                    const uint32_t fl = static_cast<uint32_t>(pl.f_loc[nd]);
                    ws->BF_view[fl][z] = s_ptr(fl, z);
                }
                for (uint32_t j = d + 1u; j < 4u; ++j) {
                    const uint32_t n1 = 4u * g + j, z1 = z;
                    const uint32_t n2 = 4u * g + d, z2 = z + (j - d) * st;
                    if (!pl.is_e[n1] && !pl.is_e[n2]) {
                        const uint32_t f1 = static_cast<uint32_t>(pl.f_loc[n1]);
                        const uint32_t f2 = static_cast<uint32_t>(pl.f_loc[n2]);
                        if (pl.m_to_ext[n1] < 0 && pl.m_to_ext[n2] < 0) {
                            ws->BF_view[f1][z1] = ws->zero_tile;
                            ws->BF_view[f2][z2] = ws->zero_tile;
                        } else {
                            kt->shared16_couple_tz(
                                s_ptr(f1, z1), s_ptr(f2, z2),
                                ws->BF[f1][z1], ws->BF[f2][z2], a0, blk, false);
                            ws->BF_view[f1][z1] = ws->BF[f1][z1];
                            ws->BF_view[f2][z2] = ws->BF[f2][z2];
                        }
                    } else if (pl.is_e[n1] != pl.is_e[n2]) {
                        const uint32_t fn = pl.is_e[n1] ? n2 : n1;
                        const uint32_t zf = pl.is_e[n1] ? z2 : z1;
                        const uint32_t fl = static_cast<uint32_t>(pl.f_loc[fn]);
                        if (pl.m_to_ext[fn] < 0) {
                            ws->BF_view[fl][zf] = ws->zero_tile;
                        } else {
                            const uint8_t* e2_src[1] = {s_ptr(fl, zf)};
                            const ClayR6E2Coeff e2_cf = make_e2_coeff(0u, 1u, ia0, ia0);
                            kt->e2_lincomb_128(e2_src, 1u, ws->BF[fl][zf], nullptr, nullptr, nullptr,
                                               1u, &e2_cf, nullptr, nullptr, nullptr, blk, false, false);
                            ws->BF_view[fl][zf] = ws->BF[fl][zf];
                        }
                    }
                }
            }
        }

        for (uint32_t z = 0u; z < 16u; ++z) {
            const uint8_t* bin[18];
            for (uint32_t f = 0u; f < k0; ++f) bin[f] = ws->BF_view[f][z];
            uint8_t* bout[6];
            for (uint32_t e = 0u; e < 6u; ++e) bout[e] = ws->BE[e][z];
            if (k0 == 10u && pl.xorsym.valid) {
                eval_xorsym_6x10(kt, pl.xorsym, bin, bout, blk, false, false);
            } else {
                run_matvec(kt, 6u, k0, pl.R_E, bin, bout, blk, false, false);
            }
        }

        for (uint32_t si = 0u; si < pl.num_sccs; ++si) {
            const SharedSccBlock& sb = pl.sccs[si];
            const uint32_t S_sz = sb.var_cnt;
            const uint32_t BD   = 2u * S_sz;
            for (uint32_t i = 0u; i < S_sz; ++i) {
                const uint32_t m = pl.scc_vars[sb.var_beg + i];
                const uint8_t* be_src = ws->BE[pl.mps[m].e_loc][pl.mps[m].z_e];
                uint8_t* rlo = ws->rhs_scc[2u * i];
                uint8_t* rhi = ws->rhs_scc[2u * i + 1u];
                for (std::size_t k = 0u; k < n_sb; ++k) {
                    std::memcpy(rlo + k * 64u, be_src + k * 128u,       64u);
                    std::memcpy(rhi + k * 64u, be_src + k * 128u + 64u, 64u);
                }
                ws->r_ptrs[2u * i]      = rlo;
                ws->r_ptrs[2u * i + 1u] = rhi;
            }
            if (sb.in_cnt > 0u) {
                const uint32_t ID = 2u * static_cast<uint32_t>(sb.in_cnt);
                for (uint32_t j = 0u; j < sb.in_cnt; ++j) {
                    const uint32_t lv = pl.scc_in_vars[sb.in_beg + j];
                    ws->in_p[2u * j]      = ws->X_deint[2u * lv];
                    ws->in_p[2u * j + 1u] = ws->X_deint[2u * lv + 1u];
                }
                run_matvec(kt, BD, ID, pl.in_mat_pool + sb.in_mat_off,
                           ws->in_p, ws->r_ptrs, coord_len, true, false);
            }
            for (uint32_t i = 0u; i < S_sz; ++i) {
                const uint32_t m = pl.scc_vars[sb.var_beg + i];
                ws->x_out[2u * i]      = ws->X_deint[2u * m];
                ws->x_out[2u * i + 1u] = ws->X_deint[2u * m + 1u];
            }
            if (S_sz == 1u) {
                std::memcpy(ws->x_out[0], ws->r_ptrs[0], coord_len);
                std::memcpy(ws->x_out[1], ws->r_ptrs[1], coord_len);
            } else {
                for (uint32_t b = 0u; b < BD; ++b) ws->r_c[b] = ws->r_ptrs[b];
                run_matvec(kt, BD, BD, pl.inv_pool + sb.inv_off,
                           ws->r_c, ws->x_out, coord_len, false, false);
            }
        }

        for (uint32_t m = 0u; m < pl.num_mps; ++m) {
            const SharedMixedPair& mp = pl.mps[m];
            const uint8_t* xlo = ws->X_deint[2u * m];
            const uint8_t* xhi = ws->X_deint[2u * m + 1u];
            for (std::size_t k = 0u; k < n_sb; ++k) {
                std::memcpy(ws->x_inter + k * 128u,       xlo + k * 64u, 64u);
                std::memcpy(ws->x_inter + k * 128u + 64u, xhi + k * 64u, 64u);
            }

            uint8_t* dbf = ws->BF[mp.f_loc][mp.z_f];
            ws->has_dBF[mp.f_loc][mp.z_f] = true;
            const uint8_t* s_kn = (pl.m_to_ext[mp.f_node] >= 0) ? s_ptr(mp.f_loc, mp.z_f) : nullptr;
            uint8_t* out_e = out_shards[mp.e_loc];

            if (out_e != nullptr && s_kn == nullptr) {
                uint8_t* de = out_e + static_cast<std::size_t>(plan->l2p[mp.e_node][mp.z_e]) * L16 + t_off;
                kt->shared16_peel_mixed_tz(nullptr, ws->x_inter, de, dbf, ia0, blk, stream_out);
            } else {
                kt->shared16_peel_mixed_tz(nullptr, ws->x_inter, ws->tmp_inter, dbf, ia0, blk, false);
                if (out_e != nullptr) {
                    uint8_t* de = out_e + static_cast<std::size_t>(plan->l2p[mp.e_node][mp.z_e]) * L16 + t_off;
                    kt->shared16_peel_mixed_tz(s_kn, ws->x_inter, de, nullptr, ia0, blk, stream_out);
                }
            }
        }

        for (uint32_t z = 0u; z < 16u; ++z) {
            const uint8_t* din[18];
            uint32_t act_f[18];
            uint32_t ac = 0u;
            for (uint32_t f = 0u; f < k0; ++f) {
                if (ws->has_dBF[f][z]) {
                    din[ac]   = ws->BF[f][z];
                    act_f[ac] = f;
                    ++ac;
                }
            }
            if (ac > 0u) {
                uint8_t R_sub[6 * 18];
                for (uint32_t e = 0u; e < 6u; ++e) {
                    for (uint32_t c = 0u; c < ac; ++c) {
                        R_sub[e * ac + c] = pl.R_E[e * k0 + act_f[c]];
                    }
                }
                uint8_t* bout[6];
                for (uint32_t e = 0u; e < 6u; ++e) bout[e] = ws->BE[e][z];
                run_matvec(kt, 6u, ac, R_sub, din, bout, blk, true, false);
            }
        }

        for (uint32_t g = 0u; g < plan->t_groups; ++g) {
            const uint32_t st = ((g & 1u) != 0u) ? 4u : 1u;
            for (uint32_t z = 0u; z < 16u; ++z) {
                const uint32_t d  = (z / st) & 3u;
                const uint32_t nd = 4u * g + d;
                if (pl.is_e[nd]) {
                    const uint32_t el = static_cast<uint32_t>(pl.e_loc[nd]);
                    if (out_shards[el] != nullptr) {
                        uint8_t* dst = out_shards[el] + static_cast<std::size_t>(plan->l2p[nd][z]) * L16 + t_off;
                        kt->copy_stream(dst, ws->BE[el][z], blk, 1u, 0u, stream_out);
                    }
                }
                for (uint32_t j = d + 1u; j < 4u; ++j) {
                    const uint32_t n1 = 4u * g + j, z1 = z;
                    const uint32_t n2 = 4u * g + d, z2 = z + (j - d) * st;
                    if (pl.is_e[n1] && pl.is_e[n2]) {
                        const uint32_t e1 = static_cast<uint32_t>(pl.e_loc[n1]);
                        const uint32_t e2 = static_cast<uint32_t>(pl.e_loc[n2]);
                        if (out_shards[e1] == nullptr && out_shards[e2] == nullptr) continue;
                        if (out_shards[e1] != nullptr && out_shards[e2] == nullptr) {
                            uint8_t* d1 = out_shards[e1] + static_cast<std::size_t>(plan->l2p[n1][z1]) * L16 + t_off;
                            kt->shared16_couple_tz(ws->BE[e1][z1], ws->BE[e2][z2], d1, nullptr, a0, blk, stream_out);
                        } else if (out_shards[e1] == nullptr && out_shards[e2] != nullptr) {
                            uint8_t* d2 = out_shards[e2] + static_cast<std::size_t>(plan->l2p[n2][z2]) * L16 + t_off;
                            kt->shared16_couple_tz(ws->BE[e2][z2], ws->BE[e1][z1], d2, nullptr, a0, blk, stream_out);
                        } else {
                            uint8_t* d1 = out_shards[e1] + static_cast<std::size_t>(plan->l2p[n1][z1]) * L16 + t_off;
                            uint8_t* d2 = out_shards[e2] + static_cast<std::size_t>(plan->l2p[n2][z2]) * L16 + t_off;
                            kt->shared16_couple_tz(ws->BE[e1][z1], ws->BE[e2][z2], d1, d2, a0, blk, stream_out);
                        }
                    }
                }
            }
        }
    }
}

struct SharedDec6TaskCtx {
    const ClayR6EnginePlan* plan;
    const SharedDec6Plan*   dec_plan;
    const uint8_t* const*   node_phys_ptrs;
    uint8_t* const*         out_shards;
    SharedDec6WorkerWs*     workers_ws;
    std::size_t             super_unit;
    bool                    stream_out;
};

void LYNX_CALL shared16_decode6_task(
    void*       arg,
    uint32_t    worker,
    std::size_t begin,
    std::size_t end) noexcept {
    auto* ctx = static_cast<SharedDec6TaskCtx*>(arg);
    const std::size_t su = ctx->super_unit;
    shared16_decode6_range(
        ctx->plan, *ctx->dec_plan, ctx->node_phys_ptrs, ctx->out_shards,
        begin * su, end * su, &ctx->workers_ws[worker], ctx->stream_out);
}

/* SHARED16_R6 Centralized 6.33 S 2-Loss Partial-Read Planner & Solver (all k in [6, 18]) */
constexpr uint32_t kMaxRep2ReadPlanes = 352u; /* <= 22 surviving nodes * 16 planes */

struct SharedRep2ReadPlane {
    uint8_t ext_h;
    uint8_t mh;
    uint8_t z;
    uint8_t pslot;
};

struct SharedRep2E2Grp {
    uint8_t  out_which[4];
    uint8_t  out_pslot[4];
    uint16_t nrows;
    uint16_t act_cnt;
    uint32_t act_off;
    uint32_t coeff_off;
};

struct SharedRep2Plan {
    uint32_t            ext_f1;
    uint32_t            ext_f2;
    uint32_t            mf1;
    uint32_t            mf2;
    bool                fast_partial;
    uint8_t             req_ext[24][16]; /* [ext_node][logical_z] */
    uint32_t            num_read_planes;
    SharedRep2ReadPlane read_planes[kMaxRep2ReadPlanes];
    uint32_t            num_groups;
    SharedRep2E2Grp     groups[8];
    uint16_t            act_pool[8 * kMaxRep2ReadPlanes];
    ClayR6E2Coeff       coeff_pool[32 * kMaxRep2ReadPlanes];
    SharedDec6Plan      dec6_fb;
    uint32_t            fb_out1;
    uint32_t            fb_out2;
};

constexpr std::size_t kSharedRep2L2Tile = 8192u; /* 24 * 8 KiB = 192 KiB <= 1 MiB L2 quartet reuse! */

struct SharedRep2FastWs {
    const uint8_t*      rd_ptrs[kMaxRep2ReadPlanes];
    const uint8_t*      in_sub[kMaxRep2ReadPlanes];
};

struct SharedRep2BuildLocals {
    int32_t       col_of[24][16];
    uint8_t       req_m[24][16];
    uint8_t       is_pair_free[24][16];
    uint8_t       V_sys_m[6][24];
    uint64_t      supp[32][6];
    ClayR6E2Coeff row_cf[32][kMaxRep2ReadPlanes];
};

bool build_shared16_rep2_plan(
    const ClayR6EnginePlan* plan,
    uint32_t                in_ext_f1,
    uint32_t                in_ext_f2,
    bool                    force_full,
    SharedRep2Plan*         rp,
    Arena&                  arena) noexcept {
    rp->ext_f1 = (in_ext_f1 < in_ext_f2) ? in_ext_f1 : in_ext_f2;
    rp->ext_f2 = (in_ext_f1 < in_ext_f2) ? in_ext_f2 : in_ext_f1;
    rp->mf1    = clay_r6_external_to_mother(plan, rp->ext_f1);
    rp->mf2    = clay_r6_external_to_mother(plan, rp->ext_f2);
    rp->fast_partial = false;
    std::memset(rp->req_ext, 0, sizeof(rp->req_ext));

    int32_t m_to_ext[24];
    build_mother_to_ext_map(plan, m_to_ext);

    const uint32_t g1 = rp->mf1 / 4u, j1 = rp->mf1 & 3u, ax1 = g1 & 1u;
    const uint32_t g2 = rp->mf2 / 4u, j2 = rp->mf2 & 3u, ax2 = g2 & 1u;

    if (!force_full && !(ax1 == ax2 && g1 != g2 && j1 == j2)) {
        const std::size_t saved_off = arena.off;
        auto* loc = static_cast<SharedRep2BuildLocals*>(arena_alloc_zero(arena, sizeof(SharedRep2BuildLocals)));
        if (loc == nullptr) return false;
        auto& req_m = loc->req_m;
        uint32_t K1[3]{}, K2[3]{};
        uint32_t len1 = 0u, len2 = 0u;
        if (ax1 == ax2) {
            K1[0] = j1; K1[1] = j2; len1 = 2u;
            K2[0] = j1; K2[1] = j2; len2 = 2u;
        } else {
            K1[0] = j1; K1[1] = j1 ^ 1u; len1 = 2u;
            K2[0] = j2; K2[1] = j2 ^ 1u; K2[2] = j2 ^ 2u; len2 = 3u;
        }

        auto add_tgt = [&](uint32_t mf, const uint32_t* Kset, uint32_t Klen) noexcept {
            const uint32_t gf  = mf / 4u;
            const uint32_t jf  = mf & 3u;
            const uint32_t axf = gf & 1u;
            const uint32_t st  = (axf != 0u) ? 4u : 1u;
            const uint32_t gp  = ((gf ^ 2u) < plan->t_groups) ? (gf ^ 2u) : ((axf == 0u) ? 0u : 1u);
            bool inK[4]{};
            for (uint32_t i = 0u; i < Klen; ++i) inK[Kset[i]] = true;

            for (uint32_t mh = 0u; mh < plan->n_mother; ++mh) {
                if (mh == rp->mf1 || mh == rp->mf2 || m_to_ext[mh] < 0) continue;
                const uint32_t gh = mh / 4u;
                const uint32_t jh = mh & 3u;
                const uint32_t dh = gh & 1u;
                if (gh == gp) {
                    if (!inK[jh]) continue;
                    if (jh == jf) {
                        for (uint32_t z = 0u; z < 16u; ++z) {
                            if (inK[(z / st) & 3u]) req_m[mh][z] = 1u;
                        }
                    } else {
                        for (uint32_t z = 0u; z < 16u; ++z) {
                            if (((z / st) & 3u) == jf) req_m[mh][z] = 1u;
                        }
                    }
                } else if (dh == axf && gh != gf && jh == jf) {
                    std::memset(req_m[mh], 1u, 16u);
                } else {
                    for (uint32_t z = 0u; z < 16u; ++z) {
                        if (((z / st) & 3u) == jf) req_m[mh][z] = 1u;
                    }
                }
            }
        };
        add_tgt(rp->mf1, K1, len1);
        add_tgt(rp->mf2, K2, len2);

        /*
         * Exact Pair-Free Decoupling + 7-ISA SIMD Row-Elimination:
         * Any unread real survivor (m, z) whose T_z partner (peer, zp) is ALSO an
         * unread real survivor (or fixed j == t) maps bijectively under T_z to an
         * independent free coupled symbol C_{m, z} appearing ONLY on plane z!
         * Since V_sys_m is MDS (any 6 columns invertible), any plane z with >= 6
         * pair-free symbols absorbs all 6 parity equations and can be dropped!
         */
        auto& is_pair_free = loc->is_pair_free;
        uint32_t free_per_z[16]{};
        for (uint32_t m = 0u; m < plan->n_mother; ++m) {
            if (m == rp->mf1 || m == rp->mf2 || m_to_ext[m] < 0) continue;
            const uint32_t g  = m / 4u;
            const uint32_t j  = m & 3u;
            const uint32_t st = ((g & 1u) != 0u) ? 4u : 1u;
            for (uint32_t z = 0u; z < 16u; ++z) {
                if (req_m[m][z] != 0u) continue;
                const uint32_t t = (z / st) & 3u;
                if (j == t) {
                    is_pair_free[m][z] = 1u;
                    ++free_per_z[z];
                } else {
                    const uint32_t peer = 4u * g + t;
                    const uint32_t zp   = static_cast<uint32_t>(
                        static_cast<int32_t>(z) +
                        (static_cast<int32_t>(j) - static_cast<int32_t>(t)) * static_cast<int32_t>(st));
                    if (peer != rp->mf1 && peer != rp->mf2 && m_to_ext[peer] >= 0 && req_m[peer][zp] == 0u) {
                        is_pair_free[m][z] = 1u;
                        ++free_per_z[z];
                    }
                }
            }
        }

        uint32_t kept_z[16];
        uint32_t num_kept_z = 0u;
        int32_t  z_to_kepti[16];
        for (uint32_t z = 0u; z < 16u; ++z) {
            if (free_per_z[z] < 6u) {
                z_to_kepti[z] = static_cast<int32_t>(num_kept_z);
                kept_z[num_kept_z++] = z;
            } else {
                z_to_kepti[z] = -1;
            }
        }

        uint32_t un_cnt = 0u;
        uint32_t rd_cnt = 0u;
        auto&    col_of = loc->col_of;
        for (uint32_t m = 0u; m < 24u; ++m) {
            for (uint32_t z = 0u; z < 16u; ++z) col_of[m][z] = -1;
        }
        for (uint32_t mh = 0u; mh < plan->n_mother; ++mh) {
            if (mh == rp->mf1 || mh == rp->mf2 || m_to_ext[mh] < 0) continue;
            for (uint32_t z = 0u; z < 16u; ++z) {
                if (req_m[mh][z] == 0u) {
                    if (is_pair_free[mh][z] != 0u && z_to_kepti[z] < 0) continue;
                    col_of[mh][z] = static_cast<int32_t>(2u * un_cnt);
                    ++un_cnt;
                }
            }
        }
        const uint32_t N_un = 2u * un_cnt;
        const uint32_t N_tg = 64u;
        for (uint32_t z = 0u; z < 16u; ++z) {
            col_of[rp->mf1][z] = static_cast<int32_t>(N_un + 2u * z);
            col_of[rp->mf2][z] = static_cast<int32_t>(N_un + 32u + 2u * z);
        }
        /* Enumerate required helper planes in ascending physical (ext_h, pslot) order! */
        for (uint32_t ext_h = 0u; ext_h < plan->n; ++ext_h) {
            if (ext_h == rp->ext_f1 || ext_h == rp->ext_f2) continue;
            const uint32_t mh = clay_r6_external_to_mother(plan, ext_h);
            for (uint32_t ps = 0u; ps < 16u; ++ps) {
                const uint32_t z = plan->p2l[mh][ps];
                if (req_m[mh][z] != 0u) {
                    if (rd_cnt >= kMaxRep2ReadPlanes) { arena.off = saved_off; return false; }
                    col_of[mh][z] = static_cast<int32_t>(N_un + N_tg + 2u * rd_cnt);
                    rp->read_planes[rd_cnt].ext_h = static_cast<uint8_t>(ext_h);
                    rp->read_planes[rd_cnt].mh    = static_cast<uint8_t>(mh);
                    rp->read_planes[rd_cnt].z     = static_cast<uint8_t>(z);
                    rp->read_planes[rd_cnt].pslot = static_cast<uint8_t>(ps);
                    ++rd_cnt;
                }
            }
        }
        const uint32_t N_rd     = 2u * rd_cnt;
        const uint32_t N_tot    = N_un + N_tg + N_rd;
        const uint32_t N_stride = (N_tot + 63u) & ~63u;
        const uint32_t R_eq     = 12u * num_kept_z;

        auto* H = static_cast<uint8_t*>(arena_alloc_zero(arena, static_cast<std::size_t>(R_eq) * N_stride + 64u));
        if (H == nullptr) { arena.off = saved_off; return false; }

        auto& V_sys_m = loc->V_sys_m;
        for (uint32_t r = 0u; r < 6u; ++r) {
            for (uint32_t c = 0u; c < plan->k0_mother; ++c) V_sys_m[r][c] = plan->G[r][c];
            V_sys_m[r][plan->k0_mother + r] = 1u;
        }

        const uint8_t a0 = plan->a0_6;
        auto add_blk = [&](uint32_t r0, int32_t c0_s, uint8_t v, uint32_t mode) noexcept {
            if (v == 0u || c0_s < 0) return;
            const uint32_t c0 = static_cast<uint32_t>(c0_s);
            if (mode == 0u) {
                H[r0 * N_stride + c0]            ^= v;
                H[(r0 + 1u) * N_stride + c0 + 1u] ^= v;
            } else if (mode == 1u) {
                /* z * v */
                H[r0 * N_stride + c0 + 1u]       ^= gf_mul(v, a0);
                H[(r0 + 1u) * N_stride + c0]     ^= v;
                H[(r0 + 1u) * N_stride + c0 + 1u] ^= v;
            } else {
                /* (1 + z) * v */
                H[r0 * N_stride + c0]            ^= v;
                H[r0 * N_stride + c0 + 1u]       ^= gf_mul(v, a0);
                H[(r0 + 1u) * N_stride + c0]     ^= v;
            }
        };

        for (uint32_t ki = 0u; ki < num_kept_z; ++ki) {
            const uint32_t z = kept_z[ki];
            for (uint32_t r = 0u; r < 6u; ++r) {
                const uint32_t eq0 = (ki * 6u + r) * 2u;
                for (uint32_t m = 0u; m < plan->n_mother; ++m) {
                    const uint8_t v = V_sys_m[r][m];
                    if (v == 0u) continue;
                    const uint32_t g  = m / 4u;
                    const uint32_t j  = m & 3u;
                    const uint32_t st = ((g & 1u) != 0u) ? 4u : 1u;
                    const uint32_t t  = (z / st) & 3u;
                    if (j == t || is_pair_free[m][z] != 0u) {
                        add_blk(eq0, col_of[m][z], v, 0u);
                    } else {
                        const uint32_t peer = 4u * g + t;
                        const uint32_t zp   = static_cast<uint32_t>(
                            static_cast<int32_t>(z) +
                            (static_cast<int32_t>(j) - static_cast<int32_t>(t)) * static_cast<int32_t>(st));
                        add_blk(eq0, col_of[m][z],    v, 2u);
                        add_blk(eq0, col_of[peer][zp], v, 1u);
                    }
                }
            }
        }

        auto elim_pivot = [&](uint32_t pr, uint32_t r_from, uint32_t col) noexcept {
            uint8_t* piv_row_p = H + pr * N_stride;
            const uint8_t ip = gf_inv(piv_row_p[col]);
            if (ip != 1u) {
                const uint8_t* tlo = lynx_internal::kGf8Tables.lo[ip];
                const uint8_t* thi = lynx_internal::kGf8Tables.hi[ip];
                for (uint32_t c = col; c < N_tot; ++c) {
                    const uint8_t x = piv_row_p[c];
                    piv_row_p[c] = static_cast<uint8_t>(tlo[x & 0x0Fu] ^ thi[x >> 4u]);
                }
            }
            for (uint32_t r = r_from; r < R_eq; ++r) {
                if (r == pr) continue;
                const uint8_t f = H[r * N_stride + col];
                if (f == 0u) continue;
                uint8_t* dst_r = H + r * N_stride;
                if (f == 1u) {
                    for (uint32_t c = col; c < N_tot; ++c) {
                        dst_r[c] = static_cast<uint8_t>(dst_r[c] ^ piv_row_p[c]);
                    }
                } else {
                    const uint8_t* tlo = lynx_internal::kGf8Tables.lo[f];
                    const uint8_t* thi = lynx_internal::kGf8Tables.hi[f];
                    for (uint32_t c = col; c < N_tot; ++c) {
                        const uint8_t x = piv_row_p[c];
                        dst_r[c] = static_cast<uint8_t>(dst_r[c] ^ tlo[x & 0x0Fu] ^ thi[x >> 4u]);
                    }
                }
            }
        };

        /* Eliminate unread columns 0 .. N_un - 1: */
        uint32_t piv_row = 0u;
        for (uint32_t col = 0u; col < N_un && piv_row < R_eq; ++col) {
            int32_t sel = -1;
            for (uint32_t r = piv_row; r < R_eq; ++r) {
                if (H[r * N_stride + col] != 0u) {
                    sel = static_cast<int32_t>(r);
                    break;
                }
            }
            if (sel < 0) continue;
            const uint32_t usel = static_cast<uint32_t>(sel);
            if (usel != piv_row) {
                for (uint32_t c = col; c < N_tot; ++c) {
                    const uint8_t t = H[piv_row * N_stride + c];
                    H[piv_row * N_stride + c] = H[usel * N_stride + c];
                    H[usel * N_stride + c]    = t;
                }
            }
            elim_pivot(piv_row, 0u, col);
            ++piv_row;
        }

        const uint32_t r_start = piv_row;
        bool full_rank = (r_start + N_tg <= R_eq);
        for (uint32_t tc = 0u; tc < N_tg && full_rank; ++tc) {
            const uint32_t col = N_un + tc;
            int32_t sel = -1;
            for (uint32_t r = r_start + tc; r < R_eq; ++r) {
                if (H[r * N_stride + col] != 0u) {
                    sel = static_cast<int32_t>(r);
                    break;
                }
            }
            if (sel < 0) {
                full_rank = false;
                break;
            }
            const uint32_t pr   = r_start + tc;
            const uint32_t usel = static_cast<uint32_t>(sel);
            if (usel != pr) {
                for (uint32_t c = col; c < N_tot; ++c) {
                    const uint8_t t = H[pr * N_stride + c];
                    H[pr * N_stride + c]   = H[usel * N_stride + c];
                    H[usel * N_stride + c] = t;
                }
            }
            elim_pivot(pr, r_start, col);
        }

        if (full_rank) {
            rp->fast_partial    = true;
            rp->num_read_planes = rd_cnt;
            rp->num_groups      = 8u;

            for (uint32_t er = 0u; er < 32u; ++er) {
                const uint32_t hr0 = r_start + 2u * er;
                const uint32_t hr1 = hr0 + 1u;
                for (uint32_t j = 0u; j < rd_cnt; ++j) {
                    const uint32_t hc0 = N_un + N_tg + 2u * j;
                    const ClayR6E2Coeff cf = make_e2_coeff(
                        H[hr0 * N_stride + hc0],
                        H[hr0 * N_stride + hc0 + 1u],
                        H[hr1 * N_stride + hc0],
                        H[hr1 * N_stride + hc0 + 1u]);
                    loc->row_cf[er][j] = cf;
                    if (cf.kind != 0u) {
                        loc->supp[er][j >> 6u] |= (uint64_t{1} << (j & 63u));
                    }
                }
            }

            /* Greedy 8-row quartet clustering -> 4 decoupled quartets of paired (2*q, 2*q+1) 4-row groups! */
            bool used[32]{};
            uint32_t act_off   = 0u;
            uint32_t coeff_off = 0u;
            for (uint32_t q = 0u; q < 4u; ++q) {
                uint32_t seed = 32u;
                uint32_t best_seed_pop = 0xFFFFFFFFu;
                for (uint32_t er = 0u; er < 32u; ++er) {
                    if (used[er]) continue;
                    uint32_t pop = 0u;
                    for (uint32_t w = 0u; w < 6u; ++w) pop += popcnt64_portable(loc->supp[er][w]);
                    if (pop < best_seed_pop) {
                        best_seed_pop = pop;
                        seed = er;
                    }
                }
                used[seed] = true;
                uint32_t q_chosen[8] = {seed, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                uint64_t qmask[6];
                for (uint32_t w = 0u; w < 6u; ++w) qmask[w] = loc->supp[seed][w];

                for (uint32_t dr = 1u; dr < 8u; ++dr) {
                    uint32_t best_er  = 32u;
                    uint32_t best_pop = 0xFFFFFFFFu;
                    for (uint32_t er = 0u; er < 32u; ++er) {
                        if (used[er]) continue;
                        uint32_t pop = 0u;
                        for (uint32_t w = 0u; w < 6u; ++w) {
                            pop += popcnt64_portable(qmask[w] | loc->supp[er][w]);
                        }
                        if (pop < best_pop) {
                            best_pop = pop;
                            best_er  = er;
                        }
                    }
                    used[best_er] = true;
                    q_chosen[dr] = best_er;
                    for (uint32_t w = 0u; w < 6u; ++w) qmask[w] |= loc->supp[best_er][w];
                }

                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t gi = 2u * q + sub;
                    const uint32_t* chosen = q_chosen + 4u * sub;
                    uint64_t gmask[6]{};
                    for (uint32_t dr = 0u; dr < 4u; ++dr) {
                        for (uint32_t w = 0u; w < 6u; ++w) gmask[w] |= loc->supp[chosen[dr]][w];
                    }

                    SharedRep2E2Grp& grp = rp->groups[gi];
                    grp.nrows     = 4u;
                    grp.act_off   = act_off;
                    grp.coeff_off = coeff_off;
                    for (uint32_t dr = 0u; dr < 4u; ++dr) {
                        const uint32_t er = chosen[dr];
                        const uint32_t mf = (er < 16u) ? rp->mf1 : rp->mf2;
                        grp.out_which[dr] = static_cast<uint8_t>(er >> 4u);
                        grp.out_pslot[dr] = plan->l2p[mf][er & 15u];
                    }

                    uint16_t ac = 0u;
                    /* Partition pure-GF(2^8) columns (c1 == 0 across all 4 rows) ahead of general E_2 columns! */
                    for (uint32_t pass = 0u; pass < 2u; ++pass) {
                        for (uint32_t j = 0u; j < rd_cnt; ++j) {
                            if (((gmask[j >> 6u] >> (j & 63u)) & 1ULL) == 0ULL) continue;
                            const uint8_t any_c1 = static_cast<uint8_t>(
                                loc->row_cf[chosen[0]][j].c1 | loc->row_cf[chosen[1]][j].c1 |
                                loc->row_cf[chosen[2]][j].c1 | loc->row_cf[chosen[3]][j].c1);
                            if ((pass == 0u) ? (any_c1 == 0u) : (any_c1 != 0u)) {
                                rp->act_pool[act_off + ac] = static_cast<uint16_t>(j);
                                ++ac;
                            }
                        }
                    }
                    grp.act_cnt = ac;
                    act_off += ac;

                    for (uint32_t dr = 0u; dr < 4u; ++dr) {
                        const uint32_t er = chosen[dr];
                        for (uint16_t k = 0u; k < ac; ++k) {
                            const uint32_t j = rp->act_pool[grp.act_off + k];
                            rp->coeff_pool[coeff_off + dr * ac + k] = loc->row_cf[er][j];
                        }
                    }
                    coeff_off += 4u * static_cast<uint32_t>(ac);
                }
            }

            for (uint32_t i = 0u; i < rd_cnt; ++i) {
                rp->req_ext[rp->read_planes[i].ext_h][rp->read_planes[i].z] = 1u;
            }
            arena.off = saved_off;
            return true;
        }
        arena.off = saved_off;
    }

    /* Full k-survivor fallback (8/120 supports at 10+6, or explicit LYNX_FULL): */
    uint32_t E_m[6];
    uint32_t ec = 0u;
    E_m[ec++] = rp->mf1;
    E_m[ec++] = rp->mf2;
    for (int32_t ext = static_cast<int32_t>(plan->n) - 1; ext >= 0 && ec < 6u; --ext) {
        const uint32_t uext = static_cast<uint32_t>(ext);
        if (uext != rp->ext_f1 && uext != rp->ext_f2) {
            E_m[ec++] = clay_r6_external_to_mother(plan, uext);
        }
    }
    for (uint32_t a = 0u; a < 6u; ++a) {
        for (uint32_t b = a + 1u; b < 6u; ++b) {
            if (E_m[b] < E_m[a]) {
                const uint32_t t = E_m[a];
                E_m[a] = E_m[b];
                E_m[b] = t;
            }
        }
    }
    if (!build_shared16_dec6_plan(plan, E_m, &rp->dec6_fb, arena)) return false;
    rp->fb_out1 = static_cast<uint32_t>(rp->dec6_fb.e_loc[rp->mf1]);
    rp->fb_out2 = static_cast<uint32_t>(rp->dec6_fb.e_loc[rp->mf2]);
    for (uint32_t f = 0u; f < plan->k0_mother; ++f) {
        const int32_t ext = m_to_ext[rp->dec6_fb.FE[f]];
        if (ext >= 0) {
            std::memset(rp->req_ext[ext], 1u, 16u);
        }
    }
    return true;
}

void shared16_repair2_range(
    const ClayR6EnginePlan* plan,
    const SharedRep2Plan&   rp,
    const uint8_t* const*   node_phys_ptrs,
    uint8_t*                dst1,
    uint8_t*                dst2,
    std::size_t             w0,
    std::size_t             w1,
    SharedRep2FastWs*       ws,
    SharedDec6WorkerWs*     fb_ws,
    bool                    stream_out) noexcept {
    if (!rp.fast_partial) {
        uint8_t* out6[6]{};
        out6[rp.fb_out1] = dst1;
        out6[rp.fb_out2] = dst2;
        shared16_decode6_range(plan, rp.dec6_fb, node_phys_ptrs, out6, w0, w1, fb_ws, stream_out);
        return;
    }

    const ClayR6KernelTable* kt = plan->kt;
    const std::size_t L16 = static_cast<std::size_t>(plan->L16);
    if (w1 <= w0) return;
    const uint32_t K_rd = rp.num_read_planes;

    auto run_group = [&](uint32_t gi, std::size_t m_off, std::size_t m_blk, bool inner_stream) noexcept {
        const SharedRep2E2Grp& grp = rp.groups[gi];
        const uint32_t ac = grp.act_cnt;
        const ClayR6E2Coeff* cbase = rp.coeff_pool + grp.coeff_off;

        uint8_t*             act_dst[4]{};
        const ClayR6E2Coeff* act_row[4]{};
        std::size_t          nr = 0u;
        for (uint16_t dr = 0u; dr < grp.nrows; ++dr) {
            const uint32_t wh = grp.out_which[dr];
            uint8_t* base_dst = (wh == 0u) ? dst1 : dst2;
            if (base_dst == nullptr) continue;
            const std::size_t ps = static_cast<std::size_t>(grp.out_pslot[dr]);
            act_dst[nr] = base_dst + ps * L16 + m_off;
            act_row[nr] = cbase + static_cast<std::size_t>(dr) * ac;
            ++nr;
        }
        if (nr == 0u) return;
        if (ac == 0u) {
            for (std::size_t r = 0u; r < nr; ++r) {
                std::memset(act_dst[r], 0, m_blk);
            }
            return;
        }
        for (uint32_t k = 0u; k < ac; ++k) {
            const uint32_t ridx = rp.act_pool[grp.act_off + k];
            ws->in_sub[k] = ws->rd_ptrs[ridx] + m_off;
        }
        kt->e2_lincomb_128(
            ws->in_sub, ac,
            act_dst[0], act_dst[1], act_dst[2], act_dst[3],
            nr,
            act_row[0], act_row[1], act_row[2], act_row[3],
            m_blk, false, inner_stream);
    };

    for (uint32_t i = 0u; i < K_rd; ++i) {
        const uint32_t ext_h = rp.read_planes[i].ext_h;
        const uint32_t pslot = rp.read_planes[i].pslot;
        ws->rd_ptrs[i] = node_phys_ptrs[ext_h * 16u + pslot];
    }

    for (std::size_t m_off = w0; m_off < w1; m_off += kSharedRep2L2Tile) {
        const std::size_t m_blk = (w1 - m_off < kSharedRep2L2Tile) ? (w1 - m_off) : kSharedRep2L2Tile;
        for (uint32_t gi = 0u; gi < rp.num_groups; ++gi) {
            run_group(gi, m_off, m_blk, stream_out);
        }
    }
}

struct SharedRep2TaskCtx {
    const ClayR6EnginePlan* plan;
    const SharedRep2Plan*   rep_plan;
    const uint8_t* const*   node_phys_ptrs;
    uint8_t*                dst1;
    uint8_t*                dst2;
    SharedRep2FastWs*       workers_ws;
    SharedDec6WorkerWs*     fb_workers_ws;
    std::size_t             super_unit;
    bool                    stream_out;
};

void LYNX_CALL shared16_rep2_task(
    void*       arg,
    uint32_t    worker,
    std::size_t begin,
    std::size_t end) noexcept {
    auto* ctx = static_cast<SharedRep2TaskCtx*>(arg);
    const std::size_t su = ctx->super_unit;
    SharedRep2FastWs* ws = (ctx->workers_ws != nullptr) ? &ctx->workers_ws[worker] : nullptr;
    SharedDec6WorkerWs* fb_ws = (ctx->fb_workers_ws != nullptr) ? &ctx->fb_workers_ws[worker] : nullptr;
    shared16_repair2_range(
        ctx->plan, *ctx->rep_plan, ctx->node_phys_ptrs, ctx->dst1, ctx->dst2,
        begin * su, end * su, ws, fb_ws, ctx->stream_out);
}

constexpr uint32_t kClayR6PreparedMagic = 0x43523649u; /* "CR6I" */

enum ClayR6DispatchKind : uint32_t {
    CLAY_R6_DISP_NONE        = 0u,
    CLAY_R6_DISP_SHARED_REP1 = 1u,
    CLAY_R6_DISP_SHARED_REP2 = 2u,
    CLAY_R6_DISP_SHARED_DEC6 = 3u,
    CLAY_R6_DISP_FLAT_REP1   = 4u,
    CLAY_R6_DISP_FLAT_REP2   = 5u,
    CLAY_R6_DISP_FLAT_DEC6   = 6u
};

struct ClayR6BoundSlot {
    uint16_t dst_slot;
    uint16_t exact_slot;
    uint16_t source_buf;
    uint8_t  single_source_ok;
    uint8_t  node;
    uint64_t req_off;
    uint64_t req_len;
    uint64_t exact_rel_off;
    uint64_t source_buf_off;
};

struct alignas(64) ClayR6PreparedHeader {
    uint32_t           magic;
    ClayR6DispatchKind kind;
    uint32_t           num_erased;
    uint32_t           num_bound_slots;
    uint32_t           erased_nodes[6];
    int32_t            dec6_caller_idx[6];
    ClayR6BoundSlot    bound_slots[kClayR6MaxN * 16u];
};

} // namespace

/* ========================================================================== */
/* Public Engine API Entry Points (lynx_clay_r6 namespace)                    */
/* ========================================================================== */

bool is_clay_r6_profile(LynxProfile profile) noexcept {
    return profile == LYNX_PROFILE_SHARED16_R6 ||
           profile == LYNX_PROFILE_FLAT64_R6;
}

void clay_r6_split_flat64_sizes(
    uint64_t  shard_bytes,
    uint64_t* out_L6,
    uint64_t* out_L4) noexcept {
    if (out_L6 == nullptr || out_L4 == nullptr) return;
    if (shard_bytes < 4096u || (shard_bytes % 512u) != 0u) {
        *out_L6 = 0u;
        *out_L4 = 0u;
        return;
    }
    /* Prefer 4 KiB L4 when >= 64 KiB and (S - 16 KiB) is divisible by 6 * 256 B: */
    if (shard_bytes >= (4u * 4096u + 6u * 256u) &&
        ((shard_bytes - 4u * 4096u) % (6u * 256u)) == 0u) {
        *out_L4 = 4096u;
        *out_L6 = (shard_bytes - 4u * 4096u) / 6u;
        return;
    }
    /* Exact 32 KiB (and matching multiples) operating point: L4 = 2 KiB, L6 = 4 KiB: */
    if (shard_bytes >= (4u * 2048u + 6u * 256u) &&
        ((shard_bytes - 4u * 2048u) % (6u * 256u)) == 0u) {
        *out_L4 = 2048u;
        *out_L6 = (shard_bytes - 4u * 2048u) / 6u;
        return;
    }
    /* General 0-tail 256 B-aligned Frobenius decomposition: S = 512 * m = 6*(256*a) + 4*(256*b), 3a + 2b = m (m >= 8): */
    const uint64_t m = shard_bytes / 512u;
    uint64_t b = (2u * (m % 3u)) % 3u;
    if (b == 0u) b = 3u;
    const uint64_t a = (m - 2u * b) / 3u;
    *out_L6 = 256u * a;
    *out_L4 = 256u * b;
}

uint32_t clay_r6_external_to_mother(
    const ClayR6EnginePlan* plan,
    uint32_t                ext_node) noexcept {
    if (plan == nullptr) return ext_node;
    if (plan->profile == LYNX_PROFILE_SHARED16_R6) {
        return (ext_node < plan->k) ? ext_node : (plan->k0_mother + (ext_node - plan->k));
    }
    return ext_node;
}

LynxResult clay_r6_plane_slot(
    const ClayR6EnginePlan* plan,
    uint32_t                ext_node,
    uint32_t                logical_plane,
    uint32_t*               out_phys_slot) noexcept {
    if (!plan_valid(plan)) return LYNX_NOT_INITIALIZED;
    if (out_phys_slot == nullptr || ext_node >= plan->n || logical_plane >= plan->alpha) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (plan->profile == LYNX_PROFILE_SHARED16_R6) {
        const uint32_t m = clay_r6_external_to_mother(plan, ext_node);
        *out_phys_slot = plan->l2p[m][logical_plane];
    } else {
        *out_phys_slot = logical_plane;
    }
    return LYNX_SUCCESS;
}

std::size_t clay_r6_max_raw_ranges(const ClayR6EnginePlan* plan) noexcept {
    if (plan == nullptr) return 0u;
    return static_cast<std::size_t>(plan->n) * static_cast<std::size_t>(plan->alpha);
}

LynxResult clay_r6_engine_init(
    const lynx_config_t* cfg,
    LynxCpuIsa           isa,
    const lynx_hash_t&   wire_hash,
    ClayR6EnginePlan*    out_plan) noexcept {
    if (cfg == nullptr || out_plan == nullptr) return LYNX_INVALID_ARGUMENT;
    if (cfg->struct_size != sizeof(lynx_config_t)) return LYNX_ABI_MISMATCH;
    if (cfg->l != 0u || cfg->r != 6u || cfg->shard_bytes == 0u) return LYNX_INVALID_GEOMETRY;
    if (cfg->layout_parameter != 0u) return LYNX_INVALID_ARGUMENT;

    LynxCpuIsa resolved_isa = isa;
    if (resolved_isa == LYNX_ISA_AUTO) {
        resolved_isa = lynx_internal::detect_host_isa();
    }
    const ClayR6KernelTable* kt = clay_r6_kernel_table_for_isa(resolved_isa);
    if (kt == nullptr) return LYNX_PLATFORM_UNSUPPORTED;

    ClayR6EnginePlan p{};
    p.magic       = kClayR6PlanMagic;
    p.profile     = cfg->profile;
    p.isa         = resolved_isa;
    p.k           = cfg->k;
    p.r           = 6u;
    p.n           = cfg->k + 6u;
    p.shard_bytes = cfg->shard_bytes;
    p.wire_hash   = wire_hash;
    p.kt          = kt;

    if (cfg->profile == LYNX_PROFILE_SHARED16_R6) {
        if (cfg->k < 6u || cfg->k > 18u) return LYNX_INVALID_GEOMETRY;
        if (cfg->shard_bytes < 2048u || (cfg->shard_bytes % 2048u) != 0u) {
            return LYNX_INVALID_SIZE;
        }
        LynxLayout lay = cfg->layout;
        if (lay == LYNX_LAYOUT_AUTO) lay = LYNX_SHARED_ROTATE;
        if (lay != LYNX_SHARED_ROTATE && lay != LYNX_LAYOUT_LINEAR) {
            return LYNX_UNSUPPORTED;
        }
        const uint32_t raw_t = (cfg->k + 6u + 3u) / 4u;
        p.layout       = lay;
        p.alpha        = 16u;
        p.symbol_bytes = 2u;
        p.t_groups     = (raw_t < 4u) ? 4u : raw_t;
        p.n_mother     = 4u * p.t_groups;
        p.k0_mother    = p.n_mother - 6u;
        p.L16          = cfg->shard_bytes / 16u;
        p.a0_6         = 0x20u;
        p.a0_4         = 0x20u;
        p.inv_a0_6     = gf_inv(0x20u);
        p.inv_a0_4     = p.inv_a0_6;

        /* Generator G = V_P^{-1} * V_D on Mother [0 .. n_mother - 1], P = [k0 .. n_mother - 1]: */
        uint8_t VP[36], VPi[36];
        for (uint32_t r = 0u; r < 6u; ++r) {
            for (uint32_t c = 0u; c < 6u; ++c) {
                VP[r * 6u + c] = gf_pow(static_cast<uint8_t>(p.k0_mother + c), r);
            }
        }
        if (!invert_matrix_6x6(VP, VPi)) return LYNX_INTERNAL_ERROR;
        for (uint32_t r = 0u; r < 6u; ++r) {
            for (uint32_t c = 0u; c < p.k0_mother; ++c) {
                uint8_t acc = 0u;
                for (uint32_t q = 0u; q < 6u; ++q) {
                    acc = static_cast<uint8_t>(acc ^ gf_mul(VPi[r * 6u + q], gf_pow(static_cast<uint8_t>(c), q)));
                }
                p.G[r][c] = acc;
            }
            for (uint32_t j = 0u; j < p.k; ++j) p.V_sys[r][j] = p.G[r][j];
            for (uint32_t q = 0u; q < 6u; ++q) p.V_sys[r][p.k + q] = (r == q) ? 1u : 0u;
        }

        /* Initialize physical <-> logical plane maps for all mother nodes 0 .. n_mother - 1: */
        static constexpr uint8_t kAw32[8][2] = {
            {0u, 0u}, {0u, 1u}, {1u, 1u}, {1u, 2u},
            {0u, 2u}, {0u, 3u}, {1u, 3u}, {1u, 0u}
        };
        static constexpr uint8_t kUw64[16][2] = {
            {0u, 0u}, {0u, 1u}, {1u, 1u}, {1u, 0u},
            {2u, 0u}, {3u, 0u}, {3u, 1u}, {2u, 1u},
            {2u, 2u}, {2u, 3u}, {0u, 3u}, {1u, 3u},
            {1u, 2u}, {0u, 2u}, {3u, 2u}, {3u, 3u}
        };
        for (uint32_t m = 0u; m < p.n_mother; ++m) {
            if (lay == LYNX_LAYOUT_LINEAR) {
                for (uint32_t z = 0u; z < 16u; ++z) {
                    p.l2p[m][z] = static_cast<uint8_t>(z);
                    p.p2l[m][z] = static_cast<uint8_t>(z);
                }
            } else if (p.L16 < 4096u) {
                /* Layout-32K (L16 = 2 KiB -> 2 planes per 4 KiB sector, 0 overread on cross-axis!) */
                const uint32_t g = m / 4u, v = m & 3u;
                for (uint32_t idx = 0u; idx < 8u; ++idx) {
                    const uint32_t a = kAw32[idx][0], w = kAw32[idx][1];
                    for (uint32_t s = 0u; s < 2u; ++s) {
                        const uint32_t slot = 2u * idx + s;
                        const uint32_t u    = 2u * a + s;
                        const uint32_t x    = ((g & 1u) == 0u) ? (u ^ v) : (w ^ v);
                        const uint32_t y    = ((g & 1u) == 0u) ? (w ^ v) : (u ^ v);
                        const uint32_t z    = x + 4u * y;
                        p.p2l[m][slot] = static_cast<uint8_t>(z);
                        p.l2p[m][z]    = static_cast<uint8_t>(slot);
                    }
                }
            } else {
                /* Layout-64K+ (L16 >= 4 KiB -> <= 2 extents across all 16 helpers!) */
                const uint32_t g = m / 4u, v = m & 3u;
                for (uint32_t slot = 0u; slot < 16u; ++slot) {
                    const uint32_t u = kUw64[slot][0], w = kUw64[slot][1];
                    const uint32_t x = ((g & 1u) == 0u) ? (u ^ v) : (w ^ v);
                    const uint32_t y = ((g & 1u) == 0u) ? (w ^ v) : (u ^ v);
                    const uint32_t z = x + 4u * y;
                    p.p2l[m][slot] = static_cast<uint8_t>(z);
                    p.l2p[m][z]    = static_cast<uint8_t>(slot);
                }
            }
        }
    } else if (cfg->profile == LYNX_PROFILE_FLAT64_R6) {
        if (cfg->k < 6u || cfg->k > 24u) return LYNX_INVALID_GEOMETRY;
        LynxLayout lay = cfg->layout;
        if (lay == LYNX_LAYOUT_AUTO) lay = LYNX_LAYOUT_LINEAR;
        if (lay != LYNX_LAYOUT_LINEAR) return LYNX_UNSUPPORTED;

        uint64_t L6 = 0u, L4 = 0u;
        clay_r6_split_flat64_sizes(cfg->shard_bytes, &L6, &L4);
        if (L6 < 256u || L4 < 256u || (6u * L6 + 4u * L4) != cfg->shard_bytes) {
            return LYNX_INVALID_SIZE;
        }
        p.layout    = lay;
        p.alpha     = 10u;
        p.t_groups  = 2u;
        p.n_mother  = cfg->k + 6u;
        p.k0_mother = cfg->k;
        p.L6        = L6;
        p.L4        = L4;

        uint32_t p_start = 10u;
        if (cfg->k <= 10u) {
            p_start        = 10u;
            p.symbol_bytes = 2u;
            p.a0_6         = 0x20u;
            p.a0_4         = 0x20u;
        } else if (cfg->k <= 16u) {
            p_start        = 16u;
            p.symbol_bytes = 2u;
            p.a0_6         = 0x20u;
            p.a0_4         = 0x23u;
        } else {
            p_start        = 24u;
            p.symbol_bytes = 4u;
            p.a0_6         = 0x06u;
            p.a0_4         = 0x06u;
        }
        p.inv_a0_6 = gf_inv(p.a0_6);
        p.inv_a0_4 = gf_inv(p.a0_4);

        /* Prefix-shortened Consecutive Vandermonde: D = [0 .. k-1], P = [p_start .. p_start+5]: */
        uint8_t VP[36], VPi[36];
        for (uint32_t r = 0u; r < 6u; ++r) {
            for (uint32_t c = 0u; c < 6u; ++c) {
                VP[r * 6u + c] = gf_pow(static_cast<uint8_t>(p_start + c), r);
            }
        }
        if (!invert_matrix_6x6(VP, VPi)) return LYNX_INTERNAL_ERROR;
        for (uint32_t r = 0u; r < 6u; ++r) {
            for (uint32_t j = 0u; j < p.k; ++j) {
                uint8_t acc = 0u;
                for (uint32_t q = 0u; q < 6u; ++q) {
                    acc = static_cast<uint8_t>(acc ^ gf_mul(VPi[r * 6u + q], gf_pow(static_cast<uint8_t>(j), q)));
                }
                p.G[r][j]     = acc;
                p.V_sys[r][j] = acc;
            }
            for (uint32_t q = 0u; q < 6u; ++q) p.V_sys[r][p.k + q] = (r == q) ? 1u : 0u;
        }
        for (uint32_t nd = 0u; nd < p.n; ++nd) {
            for (uint32_t z = 0u; z < 10u; ++z) {
                p.l2p[nd][z] = static_cast<uint8_t>(z);
                p.p2l[nd][z] = static_cast<uint8_t>(z);
            }
        }
    } else {
        return LYNX_UNSUPPORTED;
    }

    *out_plan = p;
    return LYNX_SUCCESS;
}

std::size_t clay_r6_engine_plan_repair_workspace_bytes(
    const ClayR6EnginePlan* plan,
    const lynx_io_limits_t* limits,
    std::size_t             max_split_sources) noexcept {
    if (!plan_valid(plan)) return 0u;
    const std::size_t max_raw = clay_r6_max_raw_ranges(plan);
    const std::size_t res_cnt = (limits != nullptr) ? limits->resident_count : 0u;
    const std::size_t reg_cnt = (limits != nullptr) ? limits->region_count   : 0u;
    const std::size_t a2_ws   = lynx_internal::io::coalesce_scratch_bytes(
        max_raw, res_cnt, reg_cnt, max_split_sources);
    if (a2_ws == SIZE_MAX) return 0u;

    const std::size_t rep_plan_b = sizeof(SharedRep2Plan) + sizeof(FlatRep2Plan) +
                                   sizeof(SharedDec6BuildScratch) +
                                   (sizeof(SharedRep2BuildLocals) + 192u * 768u) + (144u * 432u) +
                                   max_raw * sizeof(lynx_range_t) + 8192u;
    std::size_t total = 0u;
    if (!add_sz(a2_ws, rep_plan_b, &total) || !align64_sz(total, &total)) return 0u;
    return total;
}

std::size_t clay_r6_engine_prepared_io_plan_bytes(
    const ClayR6EnginePlan* plan,
    uint32_t                num_erased) noexcept {
    if (!plan_valid(plan) || num_erased == 0u || num_erased > 6u) return 0u;
    const bool is_shared = (plan->profile == LYNX_PROFILE_SHARED16_R6);
    std::size_t payload = is_shared ? sizeof(SharedDec6Plan) : sizeof(FlatDec6Plan);
    if (num_erased == 1u) {
        const std::size_t r1 = is_shared ? sizeof(SharedRep1Plan) : sizeof(FlatRep1Plan);
        if (r1 > payload) payload = r1;
    } else if (num_erased == 2u) {
        const std::size_t r2 = is_shared ? sizeof(SharedRep2Plan) : sizeof(FlatRep2Plan);
        if (r2 > payload) payload = r2;
    }
    std::size_t hdr_a = 0u, pay_a = 0u, tot = 0u;
    if (!align64_sz(sizeof(ClayR6PreparedHeader), &hdr_a) ||
        !align64_sz(payload, &pay_a) ||
        !add_sz(hdr_a, pay_a, &tot) ||
        !add_sz(tot, 128u, &tot) ||
        !align64_sz(tot, &tot)) {
        return 0u;
    }
    return tot;
}

std::size_t clay_r6_engine_prepare_io_plan_scratch_bytes(
    const ClayR6EnginePlan* plan,
    uint32_t                num_erased) noexcept {
    if (!plan_valid(plan) || num_erased == 0u || num_erased > 6u) return 0u;
    const std::size_t b = sizeof(SharedRep2Plan) + sizeof(FlatRep2Plan) +
                          sizeof(SharedDec6BuildScratch) +
                          (sizeof(SharedRep2BuildLocals) + 192u * 768u) + (144u * 432u) + 8192u;
    std::size_t out = 0u;
    return align64_sz(b, &out) ? out : 0u;
}

std::size_t clay_r6_engine_workspace_bytes(
    const ClayR6EnginePlan* plan,
    ClayR6EngineOp          op,
    uint32_t                num_erased,
    uint32_t                workers) noexcept {
    if (!plan_valid(plan) || workers == 0u) return 0u;
    if (plan->shard_bytes > static_cast<uint64_t>(SIZE_MAX)) return 0u;
    const std::size_t sb = static_cast<std::size_t>(plan->shard_bytes);
    std::size_t sb_a64 = 0u;
    if (!align64_sz(sb, &sb_a64)) return 0u;

    const bool is_shared = (plan->profile == LYNX_PROFILE_SHARED16_R6);
    std::size_t plan_b   = 8192u;
    std::size_t per_w    = 0u;
    std::size_t extra    = 16384u;

    switch (op) {
        case CLAY_R6_OP_ENCODE:
            per_w = is_shared
                        ? ((plan->k == 10u) ? sizeof(SharedEnc10WorkerWs) : sizeof(SharedEncWorkerWs))
                        : sizeof(FlatEncWorkerWs);
            break;
        case CLAY_R6_OP_PLAN_REPAIR:
            return clay_r6_engine_plan_repair_workspace_bytes(plan, nullptr, 0u);
        case CLAY_R6_OP_REPAIR_SINGLE:
            plan_b = is_shared ? sizeof(SharedRep1Plan) : sizeof(FlatRep1Plan);
            per_w  = is_shared ? sizeof(SharedRep1WorkerWs) : sizeof(FlatRep1WorkerWs);
            break;
        case CLAY_R6_OP_REPAIR_PAIR: {
            plan_b = (is_shared ? sizeof(SharedRep2Plan) : sizeof(FlatRep2Plan)) +
                     sizeof(SharedDec6BuildScratch) + (sizeof(SharedRep2BuildLocals) + 192u * 768u) + (144u * 432u);
            const std::size_t fast_w = is_shared ? sizeof(SharedRep2FastWs) : sizeof(FlatRep2FastWs);
            const std::size_t fb_w   = is_shared ? sizeof(SharedDec6WorkerWs) : (sizeof(FlatRep2FastWs) + sizeof(FlatDec6WorkerWs));
            per_w = (fast_w > fb_w) ? fast_w : fb_w;
            break;
        }
        case CLAY_R6_OP_DECODE: {
            const std::size_t dec_plan  = (is_shared ? sizeof(SharedDec6Plan) : sizeof(FlatDec6Plan)) +
                                          sizeof(SharedDec6BuildScratch) + (144u * 432u);
            const std::size_t rep2_plan = (is_shared ? sizeof(SharedRep2Plan) : sizeof(FlatRep2Plan)) +
                                          sizeof(SharedDec6BuildScratch) + (sizeof(SharedRep2BuildLocals) + 192u * 768u) + (144u * 432u);
            plan_b = (num_erased >= 2u && rep2_plan > dec_plan) ? rep2_plan : dec_plan;
            const std::size_t dec_w  = is_shared ? sizeof(SharedDec6WorkerWs) : sizeof(FlatDec6WorkerWs);
            const std::size_t rep2_w = is_shared ? sizeof(SharedRep2FastWs) : (sizeof(FlatRep2FastWs) + sizeof(FlatDec6WorkerWs));
            per_w = (num_erased >= 2u && rep2_w > dec_w) ? rep2_w : dec_w;
            break;
        }
        case CLAY_R6_OP_VERIFY:
            per_w = is_shared
                        ? ((plan->k == 10u) ? sizeof(SharedEnc10WorkerWs) : sizeof(SharedEncWorkerWs))
                        : sizeof(FlatEncWorkerWs);
            if (!mul_sz(6u, sb_a64, &extra)) return 0u;
            if (!add_sz(extra, 16384u, &extra)) return 0u;
            break;
        case CLAY_R6_OP_CORRECT_BDD: {
            const std::size_t enc_w = is_shared
                                          ? ((plan->k == 10u) ? sizeof(SharedEnc10WorkerWs) : sizeof(SharedEncWorkerWs))
                                          : sizeof(FlatEncWorkerWs);
            plan_b = (is_shared ? sizeof(SharedDec6Plan) : sizeof(FlatDec6Plan)) +
                     enc_w + sizeof(SharedDec6BuildScratch) + (144u * 432u);
            per_w  = is_shared ? sizeof(SharedDec6WorkerWs) : sizeof(FlatDec6WorkerWs);
            workers = 1u;
            if (!mul_sz(6u, sb_a64, &extra)) return 0u;
            if (!add_sz(extra, 24576u, &extra)) return 0u;
            break;
        }
        default:
            return 0u;
    }

    std::size_t per_w_a64 = 0u, w_tot = 0u, plan_a64 = 0u, tot = 0u;
    if (!align64_sz(per_w, &per_w_a64) ||
        !mul_sz(per_w_a64, static_cast<std::size_t>(workers), &w_tot) ||
        !align64_sz(plan_b, &plan_a64) ||
        !add_sz(plan_a64, w_tot, &tot) ||
        !add_sz(tot, extra, &tot) ||
        !align64_sz(tot, &tot)) {
        return 0u;
    }
    return tot;
}

std::size_t clay_r6_engine_coalesced_repair_workspace_bytes(
    const ClayR6EnginePlan* plan,
    uint32_t                num_erased,
    bool                    with_target_auth,
    uint32_t                workers) noexcept {
    if (!plan_valid(plan) || num_erased == 0u || num_erased > 6u || workers == 0u) return 0u;
    if (plan->shard_bytes > static_cast<uint64_t>(SIZE_MAX)) return 0u;
    const std::size_t sb = static_cast<std::size_t>(plan->shard_bytes);
    std::size_t sb_a64 = 0u;
    if (!align64_sz(sb, &sb_a64)) return 0u;

    const std::size_t ws_s1  = clay_r6_engine_workspace_bytes(plan, CLAY_R6_OP_REPAIR_SINGLE, 1u, workers);
    const std::size_t ws_dec = clay_r6_engine_workspace_bytes(plan, CLAY_R6_OP_DECODE, num_erased, workers);
    if (ws_s1 == 0u || ws_dec == 0u) return 0u;
    std::size_t base = (ws_dec > ws_s1) ? ws_dec : ws_s1;
    if (num_erased >= 2u) {
        const std::size_t ws_p2 = clay_r6_engine_workspace_bytes(plan, CLAY_R6_OP_REPAIR_PAIR, 2u, workers);
        if (ws_p2 == 0u) return 0u;
        if (ws_p2 > base) base = ws_p2;
    }

    std::size_t stitch_b = 0u, stage_b = 0u;
    if (!mul_sz(static_cast<std::size_t>(plan->k) + 2u, sb_a64, &stitch_b)) return 0u;
    if (with_target_auth && !mul_sz(static_cast<std::size_t>(num_erased), sb_a64, &stage_b)) return 0u;

    std::size_t tot = 0u;
    if (!add_sz(base, stitch_b, &tot) ||
        !add_sz(tot, stage_b, &tot) ||
        !add_sz(tot, 16384u, &tot) ||
        !align64_sz(tot, &tot)) {
        return 0u;
    }
    return tot;
}

namespace {

LynxResult clay_r6_encode_internal(
    const ClayR6EnginePlan* plan,
    const uint8_t* const*   data_shards,
    uint8_t* const*         parity_shards,
    const lynx_exec_t*      exec,
    void*                   workspace,
    std::size_t             workspace_bytes,
    bool                    allow_stream) noexcept {
    if (!plan_valid(plan)) return LYNX_NOT_INITIALIZED;
    uint32_t workers = 1u;
    const LynxResult erc = validate_exec_workers(exec, &workers);
    if (erc != LYNX_SUCCESS) return erc;
    if (data_shards == nullptr || parity_shards == nullptr || workspace == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    for (uint32_t j = 0u; j < plan->k; ++j) {
        if (data_shards[j] == nullptr) return LYNX_INVALID_ARGUMENT;
    }
    for (uint32_t r = 0u; r < 6u; ++r) {
        if (parity_shards[r] == nullptr) return LYNX_INVALID_ARGUMENT;
    }

    Arena arena = make_arena(workspace, workspace_bytes);
    const std::size_t stripe_b = static_cast<std::size_t>(plan->n) * static_cast<std::size_t>(plan->shard_bytes);
    const bool stream_out =
        allow_stream &&
        ((plan->profile == LYNX_PROFILE_SHARED16_R6)
             ? (plan->shard_bytes >= 32768u)
             : should_stream_out(stripe_b, workers));

    if (plan->profile == LYNX_PROFILE_SHARED16_R6) {
        const std::size_t su = 128u;
        const std::size_t n_units = static_cast<std::size_t>(plan->L16) / su;
        const uint32_t eff_w = (static_cast<std::size_t>(workers) < n_units)
                                   ? workers
                                   : static_cast<uint32_t>(n_units);
        if (plan->k == 10u) {
            auto* ws = reinterpret_cast<SharedEnc10WorkerWs*>(
                arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(SharedEnc10WorkerWs)));
            if (ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
            if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
                shared16_encode_10to6_range(
                    plan, data_shards, parity_shards, 0u, static_cast<std::size_t>(plan->L16), &ws[0], stream_out);
            } else {
                SharedEnc10TaskCtx ctx{plan, data_shards, parity_shards, ws, su, stream_out};
                exec->parallel_for(exec->ctx, eff_w, n_units, &shared16_encode_10_task, &ctx);
            }
            return LYNX_SUCCESS;
        }
        auto* ws = reinterpret_cast<SharedEncWorkerWs*>(
            arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(SharedEncWorkerWs)));
        if (ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;

        if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
            shared16_encode_range(plan, data_shards, parity_shards, 0u, static_cast<std::size_t>(plan->L16), &ws[0], stream_out);
        } else {
            SharedEncTaskCtx ctx{plan, data_shards, parity_shards, ws, su, stream_out};
            exec->parallel_for(exec->ctx, eff_w, n_units, &shared16_encode_task, &ctx);
        }
        return LYNX_SUCCESS;
    }

    const std::size_t su = static_cast<std::size_t>(plan->symbol_bytes) * 64u;
    const std::size_t L6 = static_cast<std::size_t>(plan->L6);
    const std::size_t L4 = static_cast<std::size_t>(plan->L4);
    const std::size_t n6 = L6 / su;
    const std::size_t n4 = L4 / su;
    const std::size_t n_tot = n6 + n4;
    const uint32_t eff_w = (static_cast<std::size_t>(workers) < n_tot)
                               ? workers
                               : static_cast<uint32_t>(n_tot);
    auto* ws = reinterpret_cast<FlatEncWorkerWs*>(
        arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(FlatEncWorkerWs)));
    if (ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;

    if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
        flat64_encode_comp_range(plan, 6u, 0u,      L6, 0u, L6, data_shards, parity_shards, &ws[0], stream_out);
        flat64_encode_comp_range(plan, 4u, 6u * L6, L4, 0u, L4, data_shards, parity_shards, &ws[0], stream_out);
    } else {
        FlatEncTaskCtx ctx{plan, data_shards, parity_shards, ws, L6, L4, su, n6, stream_out};
        exec->parallel_for(exec->ctx, eff_w, n_tot, &flat64_encode_task, &ctx);
    }
    return LYNX_SUCCESS;
}

void slot_off_len(
    const ClayR6EnginePlan* plan,
    uint32_t                ps,
    uint64_t*               out_off,
    uint64_t*               out_len) noexcept {
    if (plan->profile == LYNX_PROFILE_SHARED16_R6) {
        *out_off = static_cast<uint64_t>(ps) * plan->L16;
        *out_len = plan->L16;
    } else if (ps < 6u) {
        *out_off = static_cast<uint64_t>(ps) * plan->L6;
        *out_len = plan->L6;
    } else {
        *out_off = 6u * plan->L6 + static_cast<uint64_t>(ps - 6u) * plan->L4;
        *out_len = plan->L4;
    }
}

bool try_bind_slot_meta(
    const lynx_internal::io::CoalesceOutputs* co,
    uint32_t                                  node,
    uint32_t                                  dst_slot,
    uint64_t                                  req_off,
    uint64_t                                  req_len,
    ClayR6BoundSlot*                          out_bs) noexcept {
    std::size_t found_slot = SIZE_MAX;
    for (std::size_t s = 0u; s < co->exact_count; ++s) {
        const lynx_range_t& ex = co->exact[s];
        if (ex.node == node && req_off >= ex.off && req_off + req_len <= ex.off + ex.len) {
            found_slot = s;
            break;
        }
    }
    if (found_slot == SIZE_MAX || found_slot > 0xFFFFu) return false;
    const uint64_t rel_start = req_off - co->exact[found_slot].off;
    const uint64_t rel_end   = rel_start + req_len;

    out_bs->dst_slot         = static_cast<uint16_t>(dst_slot);
    out_bs->exact_slot       = static_cast<uint16_t>(found_slot);
    out_bs->source_buf       = 0u;
    out_bs->single_source_ok = 0u;
    out_bs->node             = static_cast<uint8_t>(node);
    out_bs->req_off          = req_off;
    out_bs->req_len          = req_len;
    out_bs->exact_rel_off    = rel_start;
    out_bs->source_buf_off   = 0u;

    for (std::size_t m = 0u; m < co->map_count; ++m) {
        const lynx_piece_t& mp = co->map[m];
        if (mp.slot != found_slot) continue;
        if (rel_start >= mp.slot_off && rel_end <= mp.slot_off + mp.len) {
            if (mp.buffer != LYNX_ZERO && mp.buffer < co->source_count && mp.buffer <= 0xFFFFu) {
                const uint64_t boff = mp.buffer_off + (rel_start - mp.slot_off);
                if (boff + req_len <= co->sources[mp.buffer].len) {
                    out_bs->source_buf       = static_cast<uint16_t>(mp.buffer);
                    out_bs->source_buf_off   = boff;
                    out_bs->single_source_ok = 1u;
                }
            }
            break;
        }
    }
    return true;
}

} // namespace

LynxResult clay_r6_engine_encode_mt(
    const ClayR6EnginePlan* plan,
    const uint8_t* const*   data_shards,
    uint8_t* const*         parity_shards,
    const lynx_exec_t*      exec,
    void*                   workspace,
    std::size_t             workspace_bytes) noexcept {
    return clay_r6_encode_internal(plan, data_shards, parity_shards, exec, workspace, workspace_bytes, true);
}

LynxResult clay_r6_engine_plan_repair(
    const ClayR6EnginePlan*             plan,
    const ClayR6RepairPlanRequest*      req,
    void*                               scratch,
    std::size_t                         scratch_bytes,
    lynx_internal::io::CoalesceOutputs* out_coalesced,
    LynxRepairMode*                     out_resolved_method) noexcept {
    if (!plan_valid(plan)) return LYNX_NOT_INITIALIZED;
    if (req == nullptr || req->erased_nodes == nullptr || scratch == nullptr || out_coalesced == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (req->num_erased == 0u || req->num_erased > 6u) {
        return (req->num_erased > 6u) ? LYNX_UNCORRECTABLE : LYNX_INVALID_ARGUMENT;
    }

    bool is_erased[kClayR6MaxN]{};
    uint32_t erased_sorted[6]{};
    for (uint32_t i = 0u; i < req->num_erased; ++i) {
        const uint32_t nd = req->erased_nodes[i];
        if (nd >= plan->n) return LYNX_INVALID_ARGUMENT;
        if (is_erased[nd]) return LYNX_DUPLICATE;
        is_erased[nd] = true;
        erased_sorted[i] = nd;
    }
    for (uint32_t a = 0u; a < req->num_erased; ++a) {
        for (uint32_t b = a + 1u; b < req->num_erased; ++b) {
            if (erased_sorted[b] < erased_sorted[a]) {
                const uint32_t t = erased_sorted[a];
                erased_sorted[a] = erased_sorted[b];
                erased_sorted[b] = t;
            }
        }
    }

    Arena arena = make_arena(scratch, scratch_bytes);
    const std::size_t max_raw = clay_r6_max_raw_ranges(plan);
    auto* raw_rng = reinterpret_cast<lynx_range_t*>(
        arena_alloc_zero(arena, max_raw * sizeof(lynx_range_t)));
    if (raw_rng == nullptr) return LYNX_WORKSPACE_TOO_SMALL;

    std::size_t raw_cnt = 0u;
    LynxRepairMode resolved = LYNX_FULL;
    const bool force_full = (req->method == LYNX_FULL || req->method == LYNX_MULTI);

    auto push_range = [&](uint32_t node, uint64_t off, uint64_t len) noexcept {
        if (len == 0u) return;
        if (raw_cnt > 0u &&
            raw_rng[raw_cnt - 1u].node == node &&
            raw_rng[raw_cnt - 1u].off + raw_rng[raw_cnt - 1u].len == off) {
            raw_rng[raw_cnt - 1u].len += len;
        } else {
            raw_rng[raw_cnt].node = node;
            raw_rng[raw_cnt].role = LYNX_STORED;
            raw_rng[raw_cnt].off  = off;
            raw_rng[raw_cnt].len  = len;
            ++raw_cnt;
        }
    };

    auto emit_full_k_helpers = [&]() noexcept {
        uint32_t chosen = 0u;
        for (uint32_t pass = 0u; pass < 2u && chosen < plan->k; ++pass) {
            for (uint32_t h = 0u; h < plan->n && chosen < plan->k; ++h) {
                if (is_erased[h]) continue;
                const bool is_slow = mask_bit_is_set(req->slow_mask, h);
                if ((pass == 0u && !is_slow) || (pass == 1u && is_slow)) {
                    push_range(h, 0u, plan->shard_bytes);
                    ++chosen;
                }
            }
        }
    };

    if (!force_full && req->num_erased == 1u) {
        const uint32_t f = erased_sorted[0];
        if (plan->profile == LYNX_PROFILE_SHARED16_R6) {
            auto* rp = reinterpret_cast<SharedRep1Plan*>(arena_alloc_zero(arena, sizeof(SharedRep1Plan)));
            if (rp == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
            if (!build_shared16_rep1_plan(plan, f, req->slow_mask, rp)) {
                return LYNX_INTERNAL_ERROR;
            }
            for (uint32_t h = 0u; h < plan->n; ++h) {
                if (h == f) continue;
                uint8_t lmask[16];
                shared16_repair1_logical_mask(plan, *rp, h, lmask);
                const uint32_t mh = clay_r6_external_to_mother(plan, h);
                for (uint32_t ps = 0u; ps < 16u; ++ps) {
                    const uint32_t z = plan->p2l[mh][ps];
                    if (lmask[z] != 0u) {
                        push_range(h, static_cast<uint64_t>(ps) * plan->L16, plan->L16);
                    }
                }
            }
            resolved = LYNX_SINGLE;
        } else {
            if (f >= plan->k) {
                bool data_has_slow = false;
                for (uint32_t j = 0u; j < plan->k; ++j) {
                    if (mask_bit_is_set(req->slow_mask, j)) {
                        data_has_slow = true;
                        break;
                    }
                }
                bool clean_parity_exists = false;
                if (data_has_slow) {
                    for (uint32_t h = plan->k; h < plan->n; ++h) {
                        if (h != f && !mask_bit_is_set(req->slow_mask, h)) {
                            clean_parity_exists = true;
                            break;
                        }
                    }
                }
                if (data_has_slow && clean_parity_exists) {
                    emit_full_k_helpers();
                    resolved = LYNX_FULL;
                } else {
                    for (uint32_t j = 0u; j < plan->k; ++j) {
                        push_range(j, 0u, plan->shard_bytes);
                    }
                    resolved = LYNX_SINGLE;
                }
            } else {
                const uint32_t g6 = f % 6u;
                const uint32_t g4 = f % 4u;
                const uint64_t L6 = plan->L6;
                const uint64_t L4 = plan->L4;
                for (uint32_t h = 0u; h < plan->n; ++h) {
                    if (h == f) continue;
                    if (h < plan->k) {
                        if ((h % 6u) == g6) push_range(h, 0u, 6u * L6);
                        else                push_range(h, static_cast<uint64_t>(g6) * L6, L6);
                        if ((h % 4u) == g4) push_range(h, 6u * L6, 4u * L4);
                        else                push_range(h, 6u * L6 + static_cast<uint64_t>(g4) * L4, L4);
                    } else {
                        const uint32_t p = h - plan->k;
                        push_range(h, static_cast<uint64_t>(g6) * L6, L6);
                        if (p < 4u) {
                            push_range(h, 6u * L6 + static_cast<uint64_t>(g4) * L4, L4);
                        }
                    }
                }
                resolved = LYNX_SINGLE;
            }
        }
    } else if (!force_full && req->num_erased == 2u) {
        const uint32_t f1 = erased_sorted[0];
        const uint32_t f2 = erased_sorted[1];
        if (plan->profile == LYNX_PROFILE_SHARED16_R6) {
            const std::size_t saved = arena.off;
            auto* rp = reinterpret_cast<SharedRep2Plan*>(arena_alloc_zero(arena, sizeof(SharedRep2Plan)));
            if (rp == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
            if (!build_shared16_rep2_plan(plan, f1, f2, false, rp, arena)) {
                return LYNX_WORKSPACE_TOO_SMALL;
            }
            for (uint32_t h = 0u; h < plan->n; ++h) {
                if (h == f1 || h == f2) continue;
                const uint32_t mh = clay_r6_external_to_mother(plan, h);
                for (uint32_t ps = 0u; ps < 16u; ++ps) {
                    const uint32_t z = plan->p2l[mh][ps];
                    if (rp->req_ext[h][z] != 0u) {
                        push_range(h, static_cast<uint64_t>(ps) * plan->L16, plan->L16);
                    }
                }
            }
            resolved = rp->fast_partial ? LYNX_PAIR : LYNX_FULL;
            arena.off = saved;
        } else {
            const std::size_t saved = arena.off;
            auto* rp = reinterpret_cast<FlatRep2Plan*>(arena_alloc_zero(arena, sizeof(FlatRep2Plan)));
            if (rp == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
            if (!build_flat64_rep2_plan(plan, f1, f2, rp, arena)) {
                return LYNX_WORKSPACE_TOO_SMALL;
            }
            const uint64_t L6 = plan->L6;
            const uint64_t L4 = plan->L4;
            for (uint32_t h = 0u; h < plan->n; ++h) {
                if (h == f1 || h == f2) continue;
                for (uint32_t ci = 0u; ci < 2u; ++ci) {
                    const FlatRep2CompPlan& cp = rp->comp[ci];
                    const uint64_t base = (ci == 0u) ? 0u : (6u * L6);
                    const uint64_t La   = (ci == 0u) ? L6 : L4;
                    const uint32_t a    = cp.alpha;
                    if (cp.fast_2plane) {
                        const uint32_t ga = (cp.g1 < cp.g2) ? cp.g1 : cp.g2;
                        const uint32_t gb = (cp.g1 < cp.g2) ? cp.g2 : cp.g1;
                        if (h < plan->k) {
                            if ((h % a) == cp.g1 || (h % a) == cp.g2) {
                                push_range(h, base, static_cast<uint64_t>(a) * La);
                            } else {
                                push_range(h, base + static_cast<uint64_t>(ga) * La, La);
                                push_range(h, base + static_cast<uint64_t>(gb) * La, La);
                            }
                        } else if ((h - plan->k) < a) {
                            push_range(h, base + static_cast<uint64_t>(ga) * La, La);
                            push_range(h, base + static_cast<uint64_t>(gb) * La, La);
                        }
                    } else if (rp->dec6_fb.f_loc[h] >= 0) {
                        push_range(h, base, static_cast<uint64_t>(a) * La);
                    }
                }
            }
            resolved = (rp->comp[0].fast_2plane || rp->comp[1].fast_2plane) ? LYNX_PAIR : LYNX_FULL;
            arena.off = saved;
        }
    } else {
        emit_full_k_helpers();
    }

    void* a2_sc = nullptr;
    std::size_t a2_sc_bytes = 0u;
    arena_remaining(arena, &a2_sc, &a2_sc_bytes);
    if (a2_sc == nullptr) return LYNX_WORKSPACE_TOO_SMALL;

    lynx_io_limits_t default_non4k_limits{};
    const lynx_io_limits_t* eff_limits = req->limits;
    if (eff_limits == nullptr && (plan->shard_bytes & UINT64_C(4095)) != 0u) {
        default_non4k_limits.struct_size  = static_cast<uint32_t>(sizeof(lynx_io_limits_t));
        default_non4k_limits.policy       = LYNX_IO_MIN_BYTES;
        default_non4k_limits.sector_bytes = static_cast<uint32_t>(
            plan->shard_bytes & (~plan->shard_bytes + UINT64_C(1)));
        eff_limits = &default_non4k_limits;
    }

    lynx_internal::io::CoalesceRequest creq{};
    creq.ranges        = raw_rng;
    creq.range_count   = raw_cnt;
    creq.limits        = eff_limits;
    creq.shard_bytes   = plan->shard_bytes;
    creq.request_flags = req->request_flags;
    const LynxResult crc = lynx_internal::io::coalesce_io_ranges(&creq, a2_sc, a2_sc_bytes, out_coalesced);
    if (crc != LYNX_SUCCESS) return crc;

    if (out_resolved_method != nullptr) {
        *out_resolved_method = resolved;
    }
    return LYNX_SUCCESS;
}

LynxResult clay_r6_engine_prepare_io_plan(
    const ClayR6EnginePlan*                   plan,
    const uint32_t*                           erased_nodes,
    uint32_t                                  num_erased,
    const lynx_internal::io::CoalesceOutputs* coalesced,
    void*                                     scratch,
    std::size_t                               scratch_bytes,
    void*                                     out_prepared,
    std::size_t                               out_prepared_bytes) noexcept {
    if (!plan_valid(plan)) return LYNX_NOT_INITIALIZED;
    if (erased_nodes == nullptr || coalesced == nullptr || scratch == nullptr || out_prepared == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (num_erased == 0u || num_erased > 6u) return LYNX_INVALID_ARGUMENT;

    const std::size_t need_out = clay_r6_engine_prepared_io_plan_bytes(plan, num_erased);
    if (need_out == 0u || out_prepared_bytes < need_out) return LYNX_STORAGE_TOO_SMALL;

    Arena out_arena = make_arena(out_prepared, out_prepared_bytes);
    auto* hdr = reinterpret_cast<ClayR6PreparedHeader*>(
        arena_alloc_zero(out_arena, sizeof(ClayR6PreparedHeader)));
    if (hdr == nullptr) return LYNX_STORAGE_TOO_SMALL;

    Arena sc_arena = make_arena(scratch, scratch_bytes);

    bool is_erased[kClayR6MaxN]{};
    int32_t caller_idx_of[kClayR6MaxN];
    for (uint32_t i = 0u; i < kClayR6MaxN; ++i) caller_idx_of[i] = -1;
    for (uint32_t i = 0u; i < num_erased; ++i) {
        const uint32_t nd = erased_nodes[i];
        if (nd >= plan->n || is_erased[nd]) return LYNX_INVALID_ARGUMENT;
        is_erased[nd] = true;
        caller_idx_of[nd] = static_cast<int32_t>(i);
        hdr->erased_nodes[i] = nd;
    }
    hdr->num_erased = num_erased;

    /* P0-4: Allocate temporary all_meta array in sc_arena (0 large stack arrays!) */
    auto* all_meta = reinterpret_cast<ClayR6BoundSlot*>(
        arena_alloc_zero(sc_arena, static_cast<std::size_t>(kClayR6MaxN * 16u) * sizeof(ClayR6BoundSlot)));
    if (all_meta == nullptr) return LYNX_WORKSPACE_TOO_SMALL;

    uint8_t slot_present[kClayR6MaxN * 16u]{};
    for (uint32_t h = 0u; h < plan->n; ++h) {
        if (is_erased[h]) continue;
        for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
            uint64_t off = 0u, len = 0u;
            slot_off_len(plan, ps, &off, &len);
            const uint32_t idx = h * plan->alpha + ps;
            if (try_bind_slot_meta(coalesced, h, idx, off, len, &all_meta[idx])) {
                slot_present[idx] = 1u;
            }
        }
    }

    uint8_t slot_needed[kClayR6MaxN * 16u]{};
    auto has_full = [&](uint32_t h) noexcept -> bool {
        if (is_erased[h]) return false;
        for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
            if (slot_present[h * plan->alpha + ps] == 0u) return false;
        }
        return true;
    };

    std::size_t hdr_a64 = 0u;
    (void)align64_sz(sizeof(ClayR6PreparedHeader), &hdr_a64);

    if (plan->profile == LYNX_PROFILE_SHARED16_R6) {
        bool ok = false;
        if (num_erased == 1u) {
            const uint32_t f  = erased_nodes[0];
            const uint32_t mf = clay_r6_external_to_mother(plan, f);
            const uint32_t gf = mf / 4u, df = gf & 1u;
            auto* rp = reinterpret_cast<SharedRep1Plan*>(
                arena_alloc_zero(out_arena, sizeof(SharedRep1Plan)));
            if (rp == nullptr) return LYNX_STORAGE_TOO_SMALL;

            int32_t m2e[24];
            build_mother_to_ext_map(plan, m2e);
            for (uint32_t cand_gp = df; cand_gp < plan->t_groups; cand_gp += 2u) {
                if (cand_gp == gf) continue;
                lynx_mask_t force_gp_mask{};
                for (uint32_t u = 0u; u < 4u; ++u) {
                    const int32_t eh = m2e[4u * cand_gp + u];
                    if (eh >= 0) {
                        force_gp_mask.words[static_cast<uint32_t>(eh) >> 6u] |=
                            (UINT64_C(1) << (static_cast<uint32_t>(eh) & 63u));
                    }
                }
                if (!build_shared16_rep1_plan(plan, f, force_gp_mask, rp)) continue;
                bool avail = true;
                for (uint32_t h = 0u; h < plan->n && avail; ++h) {
                    if (h == f) continue;
                    uint8_t lmask[16];
                    shared16_repair1_logical_mask(plan, *rp, h, lmask);
                    const uint32_t mh = clay_r6_external_to_mother(plan, h);
                    for (uint32_t z = 0u; z < 16u; ++z) {
                        if (lmask[z] != 0u && slot_present[h * 16u + plan->l2p[mh][z]] == 0u) {
                            avail = false;
                            break;
                        }
                    }
                }
                if (avail) {
                    for (uint32_t h = 0u; h < plan->n; ++h) {
                        if (h == f) continue;
                        uint8_t lmask[16];
                        shared16_repair1_logical_mask(plan, *rp, h, lmask);
                        const uint32_t mh = clay_r6_external_to_mother(plan, h);
                        for (uint32_t z = 0u; z < 16u; ++z) {
                            if (lmask[z] != 0u) slot_needed[h * 16u + plan->l2p[mh][z]] = 1u;
                        }
                    }
                    hdr->kind = CLAY_R6_DISP_SHARED_REP1;
                    ok = true;
                    break;
                }
            }
            if (!ok) out_arena.off = hdr_a64;
        } else if (num_erased == 2u) {
            auto* rp = reinterpret_cast<SharedRep2Plan*>(
                arena_alloc_zero(out_arena, sizeof(SharedRep2Plan)));
            if (rp == nullptr) return LYNX_STORAGE_TOO_SMALL;
            if (build_shared16_rep2_plan(plan, erased_nodes[0], erased_nodes[1], false, rp, sc_arena) &&
                rp->fast_partial) {
                bool avail = true;
                for (uint32_t i = 0u; i < rp->num_read_planes; ++i) {
                    const uint32_t eh = rp->read_planes[i].ext_h;
                    const uint32_t mh = rp->read_planes[i].mh;
                    const uint32_t z  = rp->read_planes[i].z;
                    if (slot_present[eh * 16u + plan->l2p[mh][z]] == 0u) {
                        avail = false;
                        break;
                    }
                }
                if (avail) {
                    for (uint32_t i = 0u; i < rp->num_read_planes; ++i) {
                        const uint32_t eh = rp->read_planes[i].ext_h;
                        const uint32_t mh = rp->read_planes[i].mh;
                        const uint32_t z  = rp->read_planes[i].z;
                        slot_needed[eh * 16u + plan->l2p[mh][z]] = 1u;
                    }
                    hdr->kind = CLAY_R6_DISP_SHARED_REP2;
                    ok = true;
                }
            }
            if (!ok) out_arena.off = hdr_a64;
        }
        if (!ok) {
            bool chosen_surv[kClayR6MaxN]{};
            uint32_t sf_cnt = 0u;
            for (uint32_t h = 0u; h < plan->n && sf_cnt < plan->k; ++h) {
                if (has_full(h)) {
                    chosen_surv[h] = true;
                    ++sf_cnt;
                }
            }
            if (sf_cnt == plan->k) {
                uint32_t E_m[6];
                uint32_t ec = 0u;
                for (uint32_t h = 0u; h < plan->n; ++h) {
                    if (!chosen_surv[h]) {
                        E_m[ec] = clay_r6_external_to_mother(plan, h);
                        hdr->dec6_caller_idx[ec] = caller_idx_of[h];
                        ++ec;
                    } else {
                        for (uint32_t ps = 0u; ps < 16u; ++ps) slot_needed[h * 16u + ps] = 1u;
                    }
                }
                auto* pl = reinterpret_cast<SharedDec6Plan*>(
                    arena_alloc_zero(out_arena, sizeof(SharedDec6Plan)));
                if (pl == nullptr) return LYNX_STORAGE_TOO_SMALL;
                if (ec == 6u && build_shared16_dec6_plan(plan, E_m, pl, sc_arena)) {
                    hdr->kind = CLAY_R6_DISP_SHARED_DEC6;
                    ok = true;
                }
            }
        }
        if (!ok) {
            hdr->magic = 0u;
            return LYNX_SUCCESS;
        }
    } else {
        bool ok = false;
        if (num_erased == 1u) {
            const uint32_t f = erased_nodes[0];
            bool avail = true;
            if (f >= plan->k) {
                for (uint32_t j = 0u; j < plan->k && avail; ++j) {
                    if (!has_full(j)) avail = false;
                }
            } else {
                const uint32_t g6 = f % 6u;
                const uint32_t g4 = f % 4u;
                for (uint32_t h = 0u; h < plan->n && avail; ++h) {
                    if (h == f) continue;
                    if (h < plan->k) {
                        if ((h % 6u) == g6) {
                            for (uint32_t p = 0u; p < 6u; ++p) if (!slot_present[h * 10u + p]) avail = false;
                        } else if (!slot_present[h * 10u + g6]) avail = false;
                        if ((h % 4u) == g4) {
                            for (uint32_t p = 0u; p < 4u; ++p) if (!slot_present[h * 10u + 6u + p]) avail = false;
                        } else if (!slot_present[h * 10u + 6u + g4]) avail = false;
                    } else {
                        const uint32_t p = h - plan->k;
                        if (!slot_present[h * 10u + g6]) avail = false;
                        if (p < 4u && !slot_present[h * 10u + 6u + g4]) avail = false;
                    }
                }
            }
            if (avail) {
                auto* rp = reinterpret_cast<FlatRep1Plan*>(
                    arena_alloc_zero(out_arena, sizeof(FlatRep1Plan)));
                if (rp == nullptr) return LYNX_STORAGE_TOO_SMALL;
                if (build_flat64_rep1_plan(plan, f, rp)) {
                    if (f >= plan->k) {
                        for (uint32_t j = 0u; j < plan->k; ++j) {
                            for (uint32_t p = 0u; p < 10u; ++p) slot_needed[j * 10u + p] = 1u;
                        }
                    } else {
                        const uint32_t g6 = f % 6u, g4 = f % 4u;
                        for (uint32_t h = 0u; h < plan->n; ++h) {
                            if (h == f) continue;
                            if (h < plan->k) {
                                if ((h % 6u) == g6) { for (uint32_t p = 0u; p < 6u; ++p) slot_needed[h * 10u + p] = 1u; }
                                else slot_needed[h * 10u + g6] = 1u;
                                if ((h % 4u) == g4) { for (uint32_t p = 0u; p < 4u; ++p) slot_needed[h * 10u + 6u + p] = 1u; }
                                else slot_needed[h * 10u + 6u + g4] = 1u;
                            } else {
                                slot_needed[h * 10u + g6] = 1u;
                                if ((h - plan->k) < 4u) slot_needed[h * 10u + 6u + g4] = 1u;
                            }
                        }
                    }
                    hdr->kind = CLAY_R6_DISP_FLAT_REP1;
                    ok = true;
                }
            }
            if (!ok) out_arena.off = hdr_a64;
        } else if (num_erased == 2u) {
            auto* rp = reinterpret_cast<FlatRep2Plan*>(
                arena_alloc_zero(out_arena, sizeof(FlatRep2Plan)));
            if (rp == nullptr) return LYNX_STORAGE_TOO_SMALL;
            if (build_flat64_rep2_plan(plan, erased_nodes[0], erased_nodes[1], rp, sc_arena) &&
                (rp->comp[0].fast_2plane || rp->comp[1].fast_2plane)) {
                bool avail = true;
                for (uint32_t ci = 0u; ci < 2u && avail; ++ci) {
                    const FlatRep2CompPlan& cp = rp->comp[ci];
                    const uint32_t p_base = (ci == 0u) ? 0u : 6u;
                    const uint32_t a      = cp.alpha;
                    if (cp.fast_2plane) {
                        for (uint32_t h = 0u; h < plan->n && avail; ++h) {
                            if (h == rp->f1 || h == rp->f2) continue;
                            if (h < plan->k) {
                                if ((h % a) == cp.g1 || (h % a) == cp.g2) {
                                    for (uint32_t p = 0u; p < a; ++p) if (!slot_present[h * 10u + p_base + p]) avail = false;
                                } else if (!slot_present[h * 10u + p_base + cp.g1] || !slot_present[h * 10u + p_base + cp.g2]) {
                                    avail = false;
                                }
                            } else if ((h - plan->k) < a) {
                                if (!slot_present[h * 10u + p_base + cp.g1] || !slot_present[h * 10u + p_base + cp.g2]) avail = false;
                            }
                        }
                    } else {
                        for (uint32_t f = 0u; f < plan->k && avail; ++f) {
                            const uint32_t h = rp->dec6_fb.FE[f];
                            for (uint32_t p = 0u; p < a; ++p) if (!slot_present[h * 10u + p_base + p]) avail = false;
                        }
                    }
                }
                if (avail) {
                    for (uint32_t ci = 0u; ci < 2u; ++ci) {
                        const FlatRep2CompPlan& cp = rp->comp[ci];
                        const uint32_t p_base = (ci == 0u) ? 0u : 6u;
                        const uint32_t a      = cp.alpha;
                        if (cp.fast_2plane) {
                            for (uint32_t h = 0u; h < plan->n; ++h) {
                                if (h == rp->f1 || h == rp->f2) continue;
                                if (h < plan->k) {
                                    if ((h % a) == cp.g1 || (h % a) == cp.g2) {
                                        for (uint32_t p = 0u; p < a; ++p) slot_needed[h * 10u + p_base + p] = 1u;
                                    } else {
                                        slot_needed[h * 10u + p_base + cp.g1] = 1u;
                                        slot_needed[h * 10u + p_base + cp.g2] = 1u;
                                    }
                                } else if ((h - plan->k) < a) {
                                    slot_needed[h * 10u + p_base + cp.g1] = 1u;
                                    slot_needed[h * 10u + p_base + cp.g2] = 1u;
                                }
                            }
                        } else {
                            for (uint32_t f = 0u; f < plan->k; ++f) {
                                const uint32_t h = rp->dec6_fb.FE[f];
                                for (uint32_t p = 0u; p < a; ++p) slot_needed[h * 10u + p_base + p] = 1u;
                            }
                        }
                    }
                    hdr->kind = CLAY_R6_DISP_FLAT_REP2;
                    ok = true;
                }
            }
            if (!ok) out_arena.off = hdr_a64;
        }
        if (!ok) {
            bool chosen_surv[kClayR6MaxN]{};
            uint32_t sf_cnt = 0u;
            for (uint32_t h = 0u; h < plan->n && sf_cnt < plan->k; ++h) {
                if (has_full(h)) {
                    chosen_surv[h] = true;
                    ++sf_cnt;
                }
            }
            if (sf_cnt == plan->k) {
                uint32_t E6[6];
                uint32_t ec = 0u;
                for (uint32_t h = 0u; h < plan->n; ++h) {
                    if (!chosen_surv[h]) {
                        E6[ec] = h;
                        hdr->dec6_caller_idx[ec] = caller_idx_of[h];
                        ++ec;
                    } else {
                        for (uint32_t ps = 0u; ps < 10u; ++ps) slot_needed[h * 10u + ps] = 1u;
                    }
                }
                auto* pl = reinterpret_cast<FlatDec6Plan*>(
                    arena_alloc_zero(out_arena, sizeof(FlatDec6Plan)));
                if (pl == nullptr) return LYNX_STORAGE_TOO_SMALL;
                if (ec == 6u && build_flat64_dec6_plan(plan, E6, pl, sc_arena)) {
                    hdr->kind = CLAY_R6_DISP_FLAT_DEC6;
                    ok = true;
                }
            }
        }
        if (!ok) {
            hdr->magic = 0u;
            return LYNX_SUCCESS;
        }
    }

    uint32_t bc = 0u;
    for (uint32_t idx = 0u; idx < plan->n * plan->alpha; ++idx) {
        if (slot_needed[idx] != 0u) {
            hdr->bound_slots[bc++] = all_meta[idx];
        }
    }
    hdr->num_bound_slots = bc;
    hdr->magic           = kClayR6PreparedMagic;
    return LYNX_SUCCESS;
}

LynxResult clay_r6_engine_repair_from_coalesced_mt(
    const ClayR6EnginePlan*                   plan,
    const uint32_t*                           erased_nodes,
    uint32_t                                  num_erased,
    const lynx_internal::io::CoalesceOutputs* coalesced,
    const lynx_ro_t*                          source_buffers,
    std::size_t                               source_buffer_count,
    bool                                      in_is_source_slots,
    const void*                               prepared_io_plan,
    uint8_t* const*                           target_outputs,
    const lynx_integrity_t*                   target_auth,
    const lynx_exec_t*                        exec,
    void*                                     workspace,
    std::size_t                               workspace_bytes) noexcept {
    if (!plan_valid(plan)) return LYNX_NOT_INITIALIZED;
    uint32_t workers = 1u;
    const LynxResult erc = validate_exec_workers(exec, &workers);
    if (erc != LYNX_SUCCESS) return erc;
    if (erased_nodes == nullptr || coalesced == nullptr || target_outputs == nullptr || workspace == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (num_erased == 0u || num_erased > 6u) {
        return (num_erased > 6u) ? LYNX_UNCORRECTABLE : LYNX_INVALID_ARGUMENT;
    }
    const std::size_t sb = static_cast<std::size_t>(plan->shard_bytes);
    std::size_t sb_a64 = 0u;
    if (!align64_sz(sb, &sb_a64)) return LYNX_OVERFLOW;

    bool is_erased[kClayR6MaxN]{};
    int32_t caller_idx_of[kClayR6MaxN];
    for (uint32_t i = 0u; i < kClayR6MaxN; ++i) caller_idx_of[i] = -1;
    for (uint32_t i = 0u; i < num_erased; ++i) {
        const uint32_t nd = erased_nodes[i];
        if (nd >= plan->n || target_outputs[i] == nullptr) return LYNX_INVALID_ARGUMENT;
        if (is_erased[nd]) return LYNX_DUPLICATE;
        is_erased[nd] = true;
        caller_idx_of[nd] = static_cast<int32_t>(i);
    }

    Arena arena = make_arena(workspace, workspace_bytes);

    uint8_t* decode_dst[6]{};
    for (uint32_t i = 0u; i < num_erased; ++i) {
        if (target_auth != nullptr) {
            uint8_t* st = arena_alloc(arena, sb_a64);
            if (st == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
            decode_dst[i] = st;
        } else {
            decode_dst[i] = target_outputs[i];
        }
    }

    auto* slot_ptrs = reinterpret_cast<const uint8_t**>(
        arena_alloc_zero(arena, static_cast<std::size_t>(kClayR6MaxN * 16u) * sizeof(const uint8_t*)));
    if (slot_ptrs == nullptr) return LYNX_WORKSPACE_TOO_SMALL;

    const std::size_t stripe_b = static_cast<std::size_t>(num_erased) * sb;
    const bool stream_out =
        (target_auth == nullptr) &&
        ((num_erased >= 2u && plan->profile == LYNX_PROFILE_SHARED16_R6)
             ? (sb >= 32768u)
             : should_stream_out(stripe_b, workers));
    LynxResult run_rc = LYNX_BAD_SLICE;

    const auto* prep = static_cast<const ClayR6PreparedHeader*>(prepared_io_plan);
    bool use_prep = (prep != nullptr && prep->magic == kClayR6PreparedMagic &&
                     prep->kind != CLAY_R6_DISP_NONE && prep->num_erased == num_erased);
    if (use_prep) {
        for (uint32_t i = 0u; i < num_erased; ++i) {
            if (prep->erased_nodes[i] != erased_nodes[i]) {
                use_prep = false;
                break;
            }
        }
    }

    if (use_prep) {
        for (uint32_t i = 0u; i < prep->num_bound_slots; ++i) {
            const ClayR6BoundSlot& bs = prep->bound_slots[i];
            const std::size_t len = static_cast<std::size_t>(bs.req_len);
            if (in_is_source_slots && bs.single_source_ok != 0u) {
                if (bs.source_buf >= source_buffer_count ||
                    source_buffers[bs.source_buf].data == nullptr ||
                    bs.source_buf_off + len > source_buffers[bs.source_buf].bytes) {
                    return LYNX_BAD_SLICE;
                }
                slot_ptrs[bs.dst_slot] =
                    static_cast<const uint8_t*>(source_buffers[bs.source_buf].data) + bs.source_buf_off;
            } else if (!in_is_source_slots) {
                if (bs.exact_slot >= source_buffer_count ||
                    source_buffers[bs.exact_slot].data == nullptr ||
                    bs.exact_rel_off + len > source_buffers[bs.exact_slot].bytes) {
                    return LYNX_BAD_SLICE;
                }
                slot_ptrs[bs.dst_slot] =
                    static_cast<const uint8_t*>(source_buffers[bs.exact_slot].data) + bs.exact_rel_off;
            } else {
                const uint8_t* p = nullptr;
                const LynxResult rrc = resolve_coalesced_range_ptr(
                    coalesced, source_buffers, source_buffer_count,
                    bs.node, bs.req_off, len, arena, &p);
                if (rrc != LYNX_SUCCESS) return rrc;
                slot_ptrs[bs.dst_slot] = p;
            }
        }

        std::size_t pay_off = 0u;
        (void)align64_sz(sizeof(ClayR6PreparedHeader), &pay_off);
        const uint8_t* pay_base = reinterpret_cast<const uint8_t*>(prep) + pay_off;

        if (plan->profile == LYNX_PROFILE_SHARED16_R6) {
            const std::size_t su = 128u;
            const std::size_t n_units = static_cast<std::size_t>(plan->L16) / su;
            const uint32_t eff_w = (static_cast<std::size_t>(workers) < n_units)
                                       ? workers
                                       : static_cast<uint32_t>(n_units);
            if (prep->kind == CLAY_R6_DISP_SHARED_REP1) {
                const auto* rp = reinterpret_cast<const SharedRep1Plan*>(pay_base);
                auto* ws = reinterpret_cast<SharedRep1WorkerWs*>(
                    arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(SharedRep1WorkerWs)));
                if (ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
                    shared16_repair1_range(plan, *rp, slot_ptrs, decode_dst[0], 0u, static_cast<std::size_t>(plan->L16), &ws[0], stream_out);
                } else {
                    SharedRep1TaskCtx ctx{plan, rp, slot_ptrs, decode_dst[0], ws, su, stream_out};
                    exec->parallel_for(exec->ctx, eff_w, n_units, &shared16_rep1_task, &ctx);
                }
                run_rc = LYNX_SUCCESS;
            } else if (prep->kind == CLAY_R6_DISP_SHARED_REP2) {
                const auto* rp = reinterpret_cast<const SharedRep2Plan*>(pay_base);
                auto* ws = reinterpret_cast<SharedRep2FastWs*>(
                    arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(SharedRep2FastWs)));
                if (ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                uint8_t* dst1 = decode_dst[caller_idx_of[rp->ext_f1]];
                uint8_t* dst2 = decode_dst[caller_idx_of[rp->ext_f2]];
                if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
                    shared16_repair2_range(plan, *rp, slot_ptrs, dst1, dst2, 0u, static_cast<std::size_t>(plan->L16), &ws[0], nullptr, stream_out);
                } else {
                    SharedRep2TaskCtx ctx{plan, rp, slot_ptrs, dst1, dst2, ws, nullptr, su, stream_out};
                    exec->parallel_for(exec->ctx, eff_w, n_units, &shared16_rep2_task, &ctx);
                }
                run_rc = LYNX_SUCCESS;
            } else if (prep->kind == CLAY_R6_DISP_SHARED_DEC6) {
                const auto* pl = reinterpret_cast<const SharedDec6Plan*>(pay_base);
                auto* ws = reinterpret_cast<SharedDec6WorkerWs*>(
                    arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(SharedDec6WorkerWs)));
                if (ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                uint8_t* out6[6]{};
                for (uint32_t e = 0u; e < 6u; ++e) {
                    out6[e] = (prep->dec6_caller_idx[e] >= 0) ? decode_dst[prep->dec6_caller_idx[e]] : nullptr;
                }
                if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
                    shared16_decode6_range(plan, *pl, slot_ptrs, out6, 0u, static_cast<std::size_t>(plan->L16), &ws[0], stream_out);
                } else {
                    SharedDec6TaskCtx ctx{plan, pl, slot_ptrs, out6, ws, su, stream_out};
                    exec->parallel_for(exec->ctx, eff_w, n_units, &shared16_decode6_task, &ctx);
                }
                run_rc = LYNX_SUCCESS;
            }
        } else {
            const std::size_t su = static_cast<std::size_t>(plan->symbol_bytes) * 64u;
            const std::size_t L6 = static_cast<std::size_t>(plan->L6);
            const std::size_t L4 = static_cast<std::size_t>(plan->L4);
            const std::size_t n6 = L6 / su;
            const std::size_t n4 = L4 / su;
            const std::size_t n_tot = n6 + n4;
            const uint32_t eff_w = (static_cast<std::size_t>(workers) < n_tot)
                                       ? workers
                                       : static_cast<uint32_t>(n_tot);
            if (prep->kind == CLAY_R6_DISP_FLAT_REP1) {
                const auto* rp = reinterpret_cast<const FlatRep1Plan*>(pay_base);
                auto* ws = reinterpret_cast<FlatRep1WorkerWs*>(
                    arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(FlatRep1WorkerWs)));
                if (ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                for (uint32_t w = 0u; w < eff_w; ++w) std::memset(ws[w].zero_tile, 0, sizeof(ws[w].zero_tile));
                const uint32_t f = rp->f;
                if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
                    if (f < plan->k) {
                        flat64_repair1_comp_range(plan, *rp, 0u, slot_ptrs, decode_dst[0], 0u,      L6, 0u, L6, &ws[0], stream_out);
                        flat64_repair1_comp_range(plan, *rp, 1u, slot_ptrs, decode_dst[0], 6u * L6, L4, 0u, L4, &ws[0], stream_out);
                    } else {
                        flat64_rep1_parity_comp_range(plan, f - plan->k, 0u, slot_ptrs, decode_dst[0], 0u,      L6, 0u, L6, &ws[0], stream_out);
                        flat64_rep1_parity_comp_range(plan, f - plan->k, 1u, slot_ptrs, decode_dst[0], 6u * L6, L4, 0u, L4, &ws[0], stream_out);
                    }
                } else {
                    FlatRep1TaskCtx ctx{plan, rp, slot_ptrs, decode_dst[0], ws, L6, L4, su, n6, stream_out};
                    exec->parallel_for(exec->ctx, eff_w, n_tot, &flat64_rep1_task, &ctx);
                }
                run_rc = LYNX_SUCCESS;
            } else if (prep->kind == CLAY_R6_DISP_FLAT_REP2) {
                const auto* rp = reinterpret_cast<const FlatRep2Plan*>(pay_base);
                auto* ws = reinterpret_cast<FlatRep2FastWs*>(
                    arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(FlatRep2FastWs)));
                if (ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                for (uint32_t w = 0u; w < eff_w; ++w) std::memset(ws[w].zero_tile, 0, sizeof(ws[w].zero_tile));
                FlatDec6WorkerWs* fb_ws = nullptr;
                if (!rp->comp[0].fast_2plane || !rp->comp[1].fast_2plane) {
                    fb_ws = reinterpret_cast<FlatDec6WorkerWs*>(
                        arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(FlatDec6WorkerWs)));
                    if (fb_ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                }
                uint8_t* dst1 = decode_dst[caller_idx_of[rp->f1]];
                uint8_t* dst2 = decode_dst[caller_idx_of[rp->f2]];
                if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
                    flat64_repair2_comp_range(plan, *rp, 0u, slot_ptrs, dst1, dst2, 0u,      L6, 0u, L6, &ws[0], fb_ws, stream_out);
                    flat64_repair2_comp_range(plan, *rp, 1u, slot_ptrs, dst1, dst2, 6u * L6, L4, 0u, L4, &ws[0], fb_ws, stream_out);
                } else {
                    FlatRep2TaskCtx ctx{plan, rp, slot_ptrs, dst1, dst2, ws, fb_ws, L6, L4, su, n6, stream_out};
                    exec->parallel_for(exec->ctx, eff_w, n_tot, &flat64_rep2_task, &ctx);
                }
                run_rc = LYNX_SUCCESS;
            } else if (prep->kind == CLAY_R6_DISP_FLAT_DEC6) {
                const auto* pl = reinterpret_cast<const FlatDec6Plan*>(pay_base);
                auto* surv_ptrs = reinterpret_cast<const uint8_t**>(
                    arena_alloc(arena, 240u * sizeof(const uint8_t*)));
                auto* ws = reinterpret_cast<FlatDec6WorkerWs*>(
                    arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(FlatDec6WorkerWs)));
                if (surv_ptrs == nullptr || ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                for (uint32_t f = 0u; f < plan->k; ++f) {
                    const uint32_t h = pl->FE[f];
                    for (uint32_t p = 0u; p < 10u; ++p) surv_ptrs[f * 10u + p] = slot_ptrs[h * 10u + p];
                }
                uint8_t* out6[6]{};
                for (uint32_t e = 0u; e < 6u; ++e) {
                    out6[e] = (prep->dec6_caller_idx[e] >= 0) ? decode_dst[prep->dec6_caller_idx[e]] : nullptr;
                }
                if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
                    flat64_decode6_comp_range(plan, *pl, 0u, surv_ptrs, out6, 0u,      L6, 0u, L6, &ws[0], stream_out);
                    flat64_decode6_comp_range(plan, *pl, 1u, surv_ptrs, out6, 6u * L6, L4, 0u, L4, &ws[0], stream_out);
                } else {
                    FlatDec6TaskCtx ctx{plan, pl, surv_ptrs, out6, ws, L6, L4, su, n6, stream_out};
                    exec->parallel_for(exec->ctx, eff_w, n_tot, &flat64_decode6_task, &ctx);
                }
                run_rc = LYNX_SUCCESS;
            }
        }
    } else {
        auto range_in_exact = [&](uint32_t node, uint64_t off, uint64_t len) noexcept -> bool {
            for (std::size_t s = 0u; s < coalesced->exact_count; ++s) {
                const lynx_range_t& ex = coalesced->exact[s];
                if (ex.node == node && off >= ex.off && off + len <= ex.off + ex.len) {
                    return true;
                }
            }
            return false;
        };

        for (uint32_t h = 0u; h < plan->n; ++h) {
            if (is_erased[h]) continue;
            for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
                uint64_t off = 0u, len = 0u;
                slot_off_len(plan, ps, &off, &len);
                if (range_in_exact(h, off, len)) {
                    const uint8_t* p = nullptr;
                    const LynxResult rrc = resolve_coalesced_range_ptr(
                        coalesced, source_buffers, source_buffer_count,
                        h, off, static_cast<std::size_t>(len), arena, &p);
                    if (rrc != LYNX_SUCCESS) return rrc;
                    slot_ptrs[h * plan->alpha + ps] = p;
                }
            }
        }

        auto has_full_node = [&](uint32_t h) noexcept -> bool {
            if (is_erased[h]) return false;
            for (uint32_t ps = 0u; ps < plan->alpha; ++ps) {
                if (slot_ptrs[h * plan->alpha + ps] == nullptr) return false;
            }
            return true;
        };

        if (plan->profile == LYNX_PROFILE_SHARED16_R6) {
            const std::size_t su = 128u;
            const std::size_t n_units = static_cast<std::size_t>(plan->L16) / su;
            const uint32_t eff_w = (static_cast<std::size_t>(workers) < n_units)
                                       ? workers
                                       : static_cast<uint32_t>(n_units);
            bool dispatched = false;

            if (num_erased == 1u) {
                const uint32_t f  = erased_nodes[0];
                const uint32_t mf = clay_r6_external_to_mother(plan, f);
                const uint32_t gf = mf / 4u, df = gf & 1u;
                auto* rp = reinterpret_cast<SharedRep1Plan*>(arena_alloc_zero(arena, sizeof(SharedRep1Plan)));
                if (rp == nullptr) return LYNX_WORKSPACE_TOO_SMALL;

                int32_t m2e[24];
                build_mother_to_ext_map(plan, m2e);
                for (uint32_t cand_gp = df; cand_gp < plan->t_groups; cand_gp += 2u) {
                    if (cand_gp == gf) continue;
                    lynx_mask_t force_gp_mask{};
                    for (uint32_t u = 0u; u < 4u; ++u) {
                        const int32_t eh = m2e[4u * cand_gp + u];
                        if (eh >= 0) {
                            force_gp_mask.words[static_cast<uint32_t>(eh) >> 6u] |=
                                (UINT64_C(1) << (static_cast<uint32_t>(eh) & 63u));
                        }
                    }
                    if (!build_shared16_rep1_plan(plan, f, force_gp_mask, rp)) continue;
                    bool all_avail = true;
                    for (uint32_t h = 0u; h < plan->n && all_avail; ++h) {
                        if (h == f) continue;
                        uint8_t lmask[16];
                        shared16_repair1_logical_mask(plan, *rp, h, lmask);
                        const uint32_t mh = clay_r6_external_to_mother(plan, h);
                        for (uint32_t z = 0u; z < 16u; ++z) {
                            if (lmask[z] != 0u && slot_ptrs[h * 16u + plan->l2p[mh][z]] == nullptr) {
                                all_avail = false;
                                break;
                            }
                        }
                    }
                    if (all_avail) {
                        auto* ws = reinterpret_cast<SharedRep1WorkerWs*>(
                            arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(SharedRep1WorkerWs)));
                        if (ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                        if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
                            shared16_repair1_range(plan, *rp, slot_ptrs, decode_dst[0], 0u, static_cast<std::size_t>(plan->L16), &ws[0], stream_out);
                        } else {
                            SharedRep1TaskCtx ctx{plan, rp, slot_ptrs, decode_dst[0], ws, su, stream_out};
                            exec->parallel_for(exec->ctx, eff_w, n_units, &shared16_rep1_task, &ctx);
                        }
                        dispatched = true;
                        run_rc = LYNX_SUCCESS;
                        break;
                    }
                }
            } else if (num_erased == 2u) {
                const std::size_t saved = arena.off;
                auto* rp = reinterpret_cast<SharedRep2Plan*>(arena_alloc_zero(arena, sizeof(SharedRep2Plan)));
                if (rp == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                if (build_shared16_rep2_plan(plan, erased_nodes[0], erased_nodes[1], false, rp, arena) &&
                    rp->fast_partial) {
                    bool all_avail = true;
                    for (uint32_t i = 0u; i < rp->num_read_planes; ++i) {
                        const uint32_t eh = rp->read_planes[i].ext_h;
                        const uint32_t mh = rp->read_planes[i].mh;
                        const uint32_t z  = rp->read_planes[i].z;
                        if (slot_ptrs[eh * 16u + plan->l2p[mh][z]] == nullptr) {
                            all_avail = false;
                            break;
                        }
                    }
                    if (all_avail) {
                        auto* ws = reinterpret_cast<SharedRep2FastWs*>(
                            arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(SharedRep2FastWs)));
                        if (ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                        uint8_t* dst1 = decode_dst[caller_idx_of[rp->ext_f1]];
                        uint8_t* dst2 = decode_dst[caller_idx_of[rp->ext_f2]];
                        if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
                            shared16_repair2_range(plan, *rp, slot_ptrs, dst1, dst2, 0u, static_cast<std::size_t>(plan->L16), &ws[0], nullptr, stream_out);
                        } else {
                            SharedRep2TaskCtx ctx{plan, rp, slot_ptrs, dst1, dst2, ws, nullptr, su, stream_out};
                            exec->parallel_for(exec->ctx, eff_w, n_units, &shared16_rep2_task, &ctx);
                        }
                        dispatched = true;
                        run_rc = LYNX_SUCCESS;
                    }
                }
                if (!dispatched) arena.off = saved;
            }

            if (!dispatched) {
                uint32_t sf_cnt = 0u;
                bool chosen_surv[kClayR6MaxN]{};
                for (uint32_t h = 0u; h < plan->n && sf_cnt < plan->k; ++h) {
                    if (has_full_node(h)) {
                        ++sf_cnt;
                        chosen_surv[h] = true;
                    }
                }
                if (sf_cnt < plan->k) return LYNX_BAD_SLICE;

                uint32_t E_m[6];
                uint8_t* out6[6]{};
                uint32_t ec = 0u;
                for (uint32_t h = 0u; h < plan->n; ++h) {
                    if (!chosen_surv[h]) {
                        if (ec >= 6u) return LYNX_INTERNAL_ERROR;
                        E_m[ec]  = clay_r6_external_to_mother(plan, h);
                        out6[ec] = (caller_idx_of[h] >= 0) ? decode_dst[caller_idx_of[h]] : nullptr;
                        ++ec;
                    }
                }
                if (ec != 6u) return LYNX_INTERNAL_ERROR;

                auto* pl = reinterpret_cast<SharedDec6Plan*>(arena_alloc_zero(arena, sizeof(SharedDec6Plan)));
                if (pl == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                if (!build_shared16_dec6_plan(plan, E_m, pl, arena)) return LYNX_WORKSPACE_TOO_SMALL;

                auto* ws = reinterpret_cast<SharedDec6WorkerWs*>(
                    arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(SharedDec6WorkerWs)));
                if (ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;

                if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
                    shared16_decode6_range(plan, *pl, slot_ptrs, out6, 0u, static_cast<std::size_t>(plan->L16), &ws[0], stream_out);
                } else {
                    SharedDec6TaskCtx ctx{plan, pl, slot_ptrs, out6, ws, su, stream_out};
                    exec->parallel_for(exec->ctx, eff_w, n_units, &shared16_decode6_task, &ctx);
                }
                run_rc = LYNX_SUCCESS;
            }
        } else {
            const std::size_t su = static_cast<std::size_t>(plan->symbol_bytes) * 64u;
            const std::size_t L6 = static_cast<std::size_t>(plan->L6);
            const std::size_t L4 = static_cast<std::size_t>(plan->L4);
            const std::size_t n6 = L6 / su;
            const std::size_t n4 = L4 / su;
            const std::size_t n_tot = n6 + n4;
            const uint32_t eff_w = (static_cast<std::size_t>(workers) < n_tot)
                                       ? workers
                                       : static_cast<uint32_t>(n_tot);
            bool dispatched = false;

            if (num_erased == 1u) {
                const uint32_t f = erased_nodes[0];
                bool rep1_avail = true;
                if (f >= plan->k) {
                    for (uint32_t j = 0u; j < plan->k && rep1_avail; ++j) {
                        if (!has_full_node(j)) rep1_avail = false;
                    }
                } else {
                    const uint32_t g6 = f % 6u;
                    const uint32_t g4 = f % 4u;
                    for (uint32_t h = 0u; h < plan->n && rep1_avail; ++h) {
                        if (h == f) continue;
                        if (h < plan->k) {
                            if ((h % 6u) == g6) {
                                for (uint32_t p = 0u; p < 6u; ++p) if (!slot_ptrs[h * 10u + p]) rep1_avail = false;
                            } else if (!slot_ptrs[h * 10u + g6]) rep1_avail = false;
                            if ((h % 4u) == g4) {
                                for (uint32_t p = 0u; p < 4u; ++p) if (!slot_ptrs[h * 10u + 6u + p]) rep1_avail = false;
                            } else if (!slot_ptrs[h * 10u + 6u + g4]) rep1_avail = false;
                        } else {
                            const uint32_t p = h - plan->k;
                            if (!slot_ptrs[h * 10u + g6]) rep1_avail = false;
                            if (p < 4u && !slot_ptrs[h * 10u + 6u + g4]) rep1_avail = false;
                        }
                    }
                }
                if (rep1_avail) {
                    auto* rp = reinterpret_cast<FlatRep1Plan*>(arena_alloc_zero(arena, sizeof(FlatRep1Plan)));
                    auto* ws = reinterpret_cast<FlatRep1WorkerWs*>(
                        arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(FlatRep1WorkerWs)));
                    if (rp == nullptr || ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                    if (!build_flat64_rep1_plan(plan, f, rp)) return LYNX_INTERNAL_ERROR;
                    for (uint32_t w = 0u; w < eff_w; ++w) std::memset(ws[w].zero_tile, 0, sizeof(ws[w].zero_tile));

                    if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
                        if (f < plan->k) {
                            flat64_repair1_comp_range(plan, *rp, 0u, slot_ptrs, decode_dst[0], 0u,      L6, 0u, L6, &ws[0], stream_out);
                            flat64_repair1_comp_range(plan, *rp, 1u, slot_ptrs, decode_dst[0], 6u * L6, L4, 0u, L4, &ws[0], stream_out);
                        } else {
                            flat64_rep1_parity_comp_range(plan, f - plan->k, 0u, slot_ptrs, decode_dst[0], 0u,      L6, 0u, L6, &ws[0], stream_out);
                            flat64_rep1_parity_comp_range(plan, f - plan->k, 1u, slot_ptrs, decode_dst[0], 6u * L6, L4, 0u, L4, &ws[0], stream_out);
                        }
                    } else {
                        FlatRep1TaskCtx ctx{plan, rp, slot_ptrs, decode_dst[0], ws, L6, L4, su, n6, stream_out};
                        exec->parallel_for(exec->ctx, eff_w, n_tot, &flat64_rep1_task, &ctx);
                    }
                    dispatched = true;
                    run_rc = LYNX_SUCCESS;
                }
            } else if (num_erased == 2u) {
                const std::size_t saved = arena.off;
                auto* rp = reinterpret_cast<FlatRep2Plan*>(arena_alloc_zero(arena, sizeof(FlatRep2Plan)));
                if (rp == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                if (build_flat64_rep2_plan(plan, erased_nodes[0], erased_nodes[1], rp, arena) &&
                    (rp->comp[0].fast_2plane || rp->comp[1].fast_2plane)) {
                    bool rep2_avail = true;
                    for (uint32_t ci = 0u; ci < 2u && rep2_avail; ++ci) {
                        const FlatRep2CompPlan& cp = rp->comp[ci];
                        const uint32_t p_base = (ci == 0u) ? 0u : 6u;
                        const uint32_t a      = cp.alpha;
                        if (cp.fast_2plane) {
                            for (uint32_t h = 0u; h < plan->n && rep2_avail; ++h) {
                                if (h == rp->f1 || h == rp->f2) continue;
                                if (h < plan->k) {
                                    if ((h % a) == cp.g1 || (h % a) == cp.g2) {
                                        for (uint32_t p = 0u; p < a; ++p) if (!slot_ptrs[h * 10u + p_base + p]) rep2_avail = false;
                                    } else if (!slot_ptrs[h * 10u + p_base + cp.g1] || !slot_ptrs[h * 10u + p_base + cp.g2]) {
                                        rep2_avail = false;
                                    }
                                } else if ((h - plan->k) < a) {
                                    if (!slot_ptrs[h * 10u + p_base + cp.g1] || !slot_ptrs[h * 10u + p_base + cp.g2]) rep2_avail = false;
                                }
                            }
                        } else {
                            for (uint32_t f = 0u; f < plan->k && rep2_avail; ++f) {
                                const uint32_t h = rp->dec6_fb.FE[f];
                                for (uint32_t p = 0u; p < a; ++p) if (!slot_ptrs[h * 10u + p_base + p]) rep2_avail = false;
                            }
                        }
                    }
                    if (rep2_avail) {
                        auto* ws = reinterpret_cast<FlatRep2FastWs*>(
                            arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(FlatRep2FastWs)));
                        if (ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                        for (uint32_t w = 0u; w < eff_w; ++w) std::memset(ws[w].zero_tile, 0, sizeof(ws[w].zero_tile));
                        FlatDec6WorkerWs* fb_ws = nullptr;
                        if (!rp->comp[0].fast_2plane || !rp->comp[1].fast_2plane) {
                            fb_ws = reinterpret_cast<FlatDec6WorkerWs*>(
                                arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(FlatDec6WorkerWs)));
                            if (fb_ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                        }
                        uint8_t* dst1 = decode_dst[caller_idx_of[rp->f1]];
                        uint8_t* dst2 = decode_dst[caller_idx_of[rp->f2]];
                        if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
                            flat64_repair2_comp_range(plan, *rp, 0u, slot_ptrs, dst1, dst2, 0u,      L6, 0u, L6, &ws[0], fb_ws, stream_out);
                            flat64_repair2_comp_range(plan, *rp, 1u, slot_ptrs, dst1, dst2, 6u * L6, L4, 0u, L4, &ws[0], fb_ws, stream_out);
                        } else {
                            FlatRep2TaskCtx ctx{plan, rp, slot_ptrs, dst1, dst2, ws, fb_ws, L6, L4, su, n6, stream_out};
                            exec->parallel_for(exec->ctx, eff_w, n_tot, &flat64_rep2_task, &ctx);
                        }
                        dispatched = true;
                        run_rc = LYNX_SUCCESS;
                    }
                }
                if (!dispatched) arena.off = saved;
            }

            if (!dispatched) {
                bool chosen_surv[kClayR6MaxN]{};
                uint32_t sf_cnt = 0u;
                for (uint32_t h = 0u; h < plan->n && sf_cnt < plan->k; ++h) {
                    if (has_full_node(h)) {
                        chosen_surv[h] = true;
                        ++sf_cnt;
                    }
                }
                if (sf_cnt < plan->k) return LYNX_BAD_SLICE;

                uint32_t E6[6];
                uint8_t* out6[6]{};
                uint32_t ec = 0u;
                for (uint32_t h = 0u; h < plan->n; ++h) {
                    if (!chosen_surv[h]) {
                        if (ec >= 6u) return LYNX_INTERNAL_ERROR;
                        E6[ec]   = h;
                        out6[ec] = (caller_idx_of[h] >= 0) ? decode_dst[caller_idx_of[h]] : nullptr;
                        ++ec;
                    }
                }
                if (ec != 6u) return LYNX_INTERNAL_ERROR;

                auto* pl = reinterpret_cast<FlatDec6Plan*>(arena_alloc_zero(arena, sizeof(FlatDec6Plan)));
                auto* surv_ptrs = reinterpret_cast<const uint8_t**>(arena_alloc(arena, 240u * sizeof(const uint8_t*)));
                if (pl == nullptr || surv_ptrs == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                if (!build_flat64_dec6_plan(plan, E6, pl, arena)) return LYNX_WORKSPACE_TOO_SMALL;

                for (uint32_t f = 0u; f < plan->k; ++f) {
                    const uint32_t h = pl->FE[f];
                    for (uint32_t p = 0u; p < 10u; ++p) {
                        surv_ptrs[f * 10u + p] = slot_ptrs[h * 10u + p];
                    }
                }
                auto* ws = reinterpret_cast<FlatDec6WorkerWs*>(
                    arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(FlatDec6WorkerWs)));
                if (ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;

                if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
                    flat64_decode6_comp_range(plan, *pl, 0u, surv_ptrs, out6, 0u,      L6, 0u, L6, &ws[0], stream_out);
                    flat64_decode6_comp_range(plan, *pl, 1u, surv_ptrs, out6, 6u * L6, L4, 0u, L4, &ws[0], stream_out);
                } else {
                    FlatDec6TaskCtx ctx{plan, pl, surv_ptrs, out6, ws, L6, L4, su, n6, stream_out};
                    exec->parallel_for(exec->ctx, eff_w, n_tot, &flat64_decode6_task, &ctx);
                }
                run_rc = LYNX_SUCCESS;
            }
        }
    }

    if (run_rc != LYNX_SUCCESS) return run_rc;

    if (target_auth != nullptr) {
        uint32_t order[6];
        for (uint32_t i = 0u; i < num_erased; ++i) order[i] = i;
        for (uint32_t i = 1u; i < num_erased; ++i) {
            const uint32_t key = order[i];
            uint32_t j = i;
            while (j > 0u && erased_nodes[order[j - 1u]] > erased_nodes[key]) {
                order[j] = order[j - 1u];
                --j;
            }
            order[j] = key;
        }
        lynx_range_t tgt_ranges[6];
        lynx_ro_t    staged_ro[6];
        lynx_rw_t    caller_rw[6];
        for (uint32_t i = 0u; i < num_erased; ++i) {
            const uint32_t idx  = order[i];
            tgt_ranges[i].node  = erased_nodes[idx];
            tgt_ranges[i].role  = LYNX_STORED;
            tgt_ranges[i].off   = 0u;
            tgt_ranges[i].len   = plan->shard_bytes;
            staged_ro[i].data   = decode_dst[idx];
            staged_ro[i].bytes  = sb;
            caller_rw[i].data   = target_outputs[idx];
            caller_rw[i].bytes  = sb;
        }
        return lynx_internal::integrity::verify_and_commit_leaves(
            plan->wire_hash, target_auth, tgt_ranges, staged_ro, caller_rw, num_erased);
    }
    return LYNX_SUCCESS;
}

namespace {

LynxResult clay_r6_decode_internal(
    const ClayR6EnginePlan* plan,
    const uint32_t*         erased_nodes,
    uint32_t                num_erased,
    const uint8_t* const*   surviving_shards,
    uint8_t* const*         reconstructed_out,
    const lynx_exec_t*      exec,
    void*                   workspace,
    std::size_t             workspace_bytes,
    bool                    allow_stream) noexcept {
    if (!plan_valid(plan)) return LYNX_NOT_INITIALIZED;
    uint32_t workers = 1u;
    const LynxResult erc = validate_exec_workers(exec, &workers);
    if (erc != LYNX_SUCCESS) return erc;
    if (num_erased == 0u) return LYNX_SUCCESS;
    if (num_erased > 6u) return LYNX_UNCORRECTABLE;
    if (erased_nodes == nullptr || surviving_shards == nullptr || reconstructed_out == nullptr || workspace == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }

    bool is_erased[kClayR6MaxN]{};
    int32_t caller_idx_of[kClayR6MaxN];
    for (uint32_t i = 0u; i < kClayR6MaxN; ++i) caller_idx_of[i] = -1;
    for (uint32_t i = 0u; i < num_erased; ++i) {
        const uint32_t nd = erased_nodes[i];
        if (nd >= plan->n || reconstructed_out[i] == nullptr) return LYNX_INVALID_ARGUMENT;
        if (is_erased[nd]) return LYNX_DUPLICATE;
        is_erased[nd] = true;
        caller_idx_of[nd] = static_cast<int32_t>(i);
    }

    bool chosen_surv[kClayR6MaxN]{};
    uint32_t sf_cnt = 0u;
    for (uint32_t h = 0u; h < plan->n && sf_cnt < plan->k; ++h) {
        if (!is_erased[h] && surviving_shards[h] != nullptr) {
            chosen_surv[h] = true;
            ++sf_cnt;
        }
    }
    if (sf_cnt < plan->k) return LYNX_NEED_MORE_DATA;

    Arena arena = make_arena(workspace, workspace_bytes);
    auto* slot_ptrs = reinterpret_cast<const uint8_t**>(
        arena_alloc_zero(arena, static_cast<std::size_t>(kClayR6MaxN * 16u) * sizeof(const uint8_t*)));
    if (slot_ptrs == nullptr) return LYNX_WORKSPACE_TOO_SMALL;

    for (uint32_t h = 0u; h < plan->n; ++h) {
        if (!chosen_surv[h]) continue;
        const uint8_t* base = surviving_shards[h];
        if (plan->profile == LYNX_PROFILE_SHARED16_R6) {
            for (uint32_t ps = 0u; ps < 16u; ++ps) {
                slot_ptrs[h * 16u + ps] = base + static_cast<std::size_t>(ps) * static_cast<std::size_t>(plan->L16);
            }
        } else {
            const std::size_t L6 = static_cast<std::size_t>(plan->L6);
            const std::size_t L4 = static_cast<std::size_t>(plan->L4);
            for (uint32_t p = 0u; p < 6u; ++p) slot_ptrs[h * 10u + p] = base + static_cast<std::size_t>(p) * L6;
            for (uint32_t p = 0u; p < 4u; ++p) slot_ptrs[h * 10u + 6u + p] = base + 6u * L6 + static_cast<std::size_t>(p) * L4;
        }
    }

    const std::size_t stripe_b = static_cast<std::size_t>(num_erased) * static_cast<std::size_t>(plan->shard_bytes);
    const bool stream_out = allow_stream && should_stream_out(stripe_b, workers);

    uint32_t E6[6];
    uint8_t* out6[6]{};
    uint32_t ec = 0u;
    for (uint32_t h = 0u; h < plan->n; ++h) {
        if (!chosen_surv[h]) {
            if (ec >= 6u) return LYNX_INTERNAL_ERROR;
            E6[ec]   = h;
            out6[ec] = (caller_idx_of[h] >= 0) ? reconstructed_out[caller_idx_of[h]] : nullptr;
            ++ec;
        }
    }
    if (ec != 6u) return LYNX_INTERNAL_ERROR;

    if (plan->profile == LYNX_PROFILE_SHARED16_R6) {
        uint32_t E_m[6];
        for (uint32_t e = 0u; e < 6u; ++e) E_m[e] = clay_r6_external_to_mother(plan, E6[e]);

        auto* pl = reinterpret_cast<SharedDec6Plan*>(arena_alloc_zero(arena, sizeof(SharedDec6Plan)));
        if (pl == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
        if (!build_shared16_dec6_plan(plan, E_m, pl, arena)) return LYNX_WORKSPACE_TOO_SMALL;

        const std::size_t su = 128u;
        const std::size_t n_units = static_cast<std::size_t>(plan->L16) / su;
        const uint32_t eff_w = (static_cast<std::size_t>(workers) < n_units)
                                   ? workers
                                   : static_cast<uint32_t>(n_units);
        auto* ws = reinterpret_cast<SharedDec6WorkerWs*>(
            arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(SharedDec6WorkerWs)));
        if (ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;

        if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
            shared16_decode6_range(plan, *pl, slot_ptrs, out6, 0u, static_cast<std::size_t>(plan->L16), &ws[0], stream_out);
        } else {
            SharedDec6TaskCtx ctx{plan, pl, slot_ptrs, out6, ws, su, stream_out};
            exec->parallel_for(exec->ctx, eff_w, n_units, &shared16_decode6_task, &ctx);
        }
        return LYNX_SUCCESS;
    }

    auto* pl = reinterpret_cast<FlatDec6Plan*>(arena_alloc_zero(arena, sizeof(FlatDec6Plan)));
    auto* surv_ptrs = reinterpret_cast<const uint8_t**>(arena_alloc(arena, 240u * sizeof(const uint8_t*)));
    if (pl == nullptr || surv_ptrs == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
    if (!build_flat64_dec6_plan(plan, E6, pl, arena)) return LYNX_WORKSPACE_TOO_SMALL;

    for (uint32_t f = 0u; f < plan->k; ++f) {
        const uint32_t h = pl->FE[f];
        for (uint32_t p = 0u; p < 10u; ++p) surv_ptrs[f * 10u + p] = slot_ptrs[h * 10u + p];
    }
    const std::size_t su = static_cast<std::size_t>(plan->symbol_bytes) * 64u;
    const std::size_t L6 = static_cast<std::size_t>(plan->L6);
    const std::size_t L4 = static_cast<std::size_t>(plan->L4);
    const std::size_t n6 = L6 / su;
    const std::size_t n4 = L4 / su;
    const std::size_t n_tot = n6 + n4;
    const uint32_t eff_w = (static_cast<std::size_t>(workers) < n_tot)
                               ? workers
                               : static_cast<uint32_t>(n_tot);
    auto* ws = reinterpret_cast<FlatDec6WorkerWs*>(
        arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(FlatDec6WorkerWs)));
    if (ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;

    if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
        flat64_decode6_comp_range(plan, *pl, 0u, surv_ptrs, out6, 0u,      L6, 0u, L6, &ws[0], stream_out);
        flat64_decode6_comp_range(plan, *pl, 1u, surv_ptrs, out6, 6u * L6, L4, 0u, L4, &ws[0], stream_out);
    } else {
        FlatDec6TaskCtx ctx{plan, pl, surv_ptrs, out6, ws, L6, L4, su, n6, stream_out};
        exec->parallel_for(exec->ctx, eff_w, n_tot, &flat64_decode6_task, &ctx);
    }
    return LYNX_SUCCESS;
}

} // namespace

LynxResult clay_r6_engine_decode_mt(
    const ClayR6EnginePlan* plan,
    const uint32_t*         erased_nodes,
    uint32_t                num_erased,
    const uint8_t* const*   surviving_shards,
    uint8_t* const*         reconstructed_out,
    const lynx_exec_t*      exec,
    void*                   workspace,
    std::size_t             workspace_bytes) noexcept {
    return clay_r6_decode_internal(
        plan, erased_nodes, num_erased, surviving_shards, reconstructed_out,
        exec, workspace, workspace_bytes, true);
}

LynxResult clay_r6_engine_verify_stripe_mt(
    const ClayR6EnginePlan* plan,
    const uint8_t* const*   all_shards,
    const lynx_integrity_t* auth,
    const lynx_exec_t*      exec,
    void*                   workspace,
    std::size_t             workspace_bytes) noexcept {
    if (!plan_valid(plan)) return LYNX_NOT_INITIALIZED;
    uint32_t workers = 1u;
    const LynxResult erc = validate_exec_workers(exec, &workers);
    if (erc != LYNX_SUCCESS) return erc;
    if (auth != nullptr) {
        const LynxResult arc = lynx_internal::integrity::validate_ec_auth_preread(
            LYNX_EC_BOUNDED_DISTANCE, auth);
        if (arc != LYNX_SUCCESS) return arc;
    }
    if (all_shards == nullptr || workspace == nullptr) return LYNX_INVALID_ARGUMENT;
    for (uint32_t i = 0u; i < plan->n; ++i) {
        if (all_shards[i] == nullptr) return LYNX_INVALID_ARGUMENT;
    }

    const std::size_t sb = static_cast<std::size_t>(plan->shard_bytes);
    std::size_t sb_a64 = 0u;
    if (!align64_sz(sb, &sb_a64)) return LYNX_OVERFLOW;

    Arena arena = make_arena(workspace, workspace_bytes);
    uint8_t* par_chk[6];
    for (uint32_t r = 0u; r < 6u; ++r) {
        par_chk[r] = arena_alloc(arena, sb_a64);
        if (par_chk[r] == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
    }
    void* sub_ws = nullptr;
    std::size_t sub_ws_b = 0u;
    arena_remaining(arena, &sub_ws, &sub_ws_b);
    if (sub_ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;

    const LynxResult enc_rc = clay_r6_encode_internal(
        plan, all_shards, par_chk, exec, sub_ws, sub_ws_b, false);
    if (enc_rc != LYNX_SUCCESS) return enc_rc;

    for (uint32_t r = 0u; r < 6u; ++r) {
        if (std::memcmp(par_chk[r], all_shards[plan->k + r], sb) != 0) {
            return LYNX_DATA_CORRUPTED;
        }
    }

    if (auth != nullptr) {
        lynx_ro_t data_ro[kClayR6MaxK];
        for (uint32_t j = 0u; j < plan->k; ++j) {
            data_ro[j].data  = all_shards[j];
            data_ro[j].bytes = sb;
        }
        return lynx_internal::integrity::verify_stripe_digest(
            plan->wire_hash, auth, data_ro, plan->k, sb);
    }
    return LYNX_SUCCESS;
}

LynxResult clay_r6_engine_locate_and_correct_bdd(
    const ClayR6EnginePlan* plan,
    const uint32_t*         erased_nodes,
    uint32_t                num_erased,
    uint8_t* const*         shards,
    uint32_t*               out_error_nodes,
    uint32_t*               out_num_errors,
    void*                   workspace,
    std::size_t             workspace_bytes) noexcept {
    if (!plan_valid(plan)) return LYNX_NOT_INITIALIZED;
    if (shards == nullptr || out_num_errors == nullptr || workspace == nullptr ||
        (num_erased > 0u && erased_nodes == nullptr)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (num_erased > 6u) return LYNX_UNCORRECTABLE;
    const uint32_t max_e = (6u - num_erased) / 2u;
    if (max_e > 0u && out_error_nodes == nullptr) return LYNX_INVALID_ARGUMENT;

    bool is_erased[kClayR6MaxN]{};
    for (uint32_t i = 0u; i < num_erased; ++i) {
        if (erased_nodes[i] >= plan->n) return LYNX_INVALID_ARGUMENT;
        if (is_erased[erased_nodes[i]]) return LYNX_DUPLICATE;
        is_erased[erased_nodes[i]] = true;
    }
    for (uint32_t i = 0u; i < plan->n; ++i) {
        if (shards[i] == nullptr) return LYNX_INVALID_ARGUMENT;
    }

    const std::size_t sb = static_cast<std::size_t>(plan->shard_bytes);
    std::size_t sb_a64 = 0u;
    if (!align64_sz(sb, &sb_a64)) return LYNX_OVERFLOW;

    Arena arena = make_arena(workspace, workspace_bytes);
    uint8_t* staged[6];
    for (uint32_t e = 0u; e < 6u; ++e) {
        staged[e] = arena_alloc(arena, sb_a64);
        if (staged[e] == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
    }

    const bool is_shared = (plan->profile == LYNX_PROFILE_SHARED16_R6);
    const std::size_t su = is_shared ? 128u : (static_cast<std::size_t>(plan->symbol_bytes) * 64u);
    const std::size_t L16 = static_cast<std::size_t>(plan->L16);
    const std::size_t L6  = static_cast<std::size_t>(plan->L6);
    const std::size_t L4  = static_cast<std::size_t>(plan->L4);

    struct WitnessLoc {
        uint32_t    ci;
        std::size_t b_off;
    };
    WitnessLoc witnesses[8]{};
    uint32_t   num_wit = 0u;

    auto extract_witness = [&](std::size_t byte_pos) noexcept -> WitnessLoc {
        if (is_shared) {
            const std::size_t in_plane = byte_pos % L16;
            return WitnessLoc{0u, (in_plane / su) * su};
        }
        if (byte_pos < 6u * L6) {
            const std::size_t in_plane = byte_pos % L6;
            return WitnessLoc{0u, (in_plane / su) * su};
        }
        const std::size_t in_plane = (byte_pos - 6u * L6) % L4;
        return WitnessLoc{1u, (in_plane / su) * su};
    };

    auto push_witness = [&](WitnessLoc w) noexcept {
        for (uint32_t i = 0u; i < num_wit; ++i) {
            if (witnesses[i].ci == w.ci && witnesses[i].b_off == w.b_off) return;
        }
        if (num_wit < 8u) witnesses[num_wit++] = w;
    };

    if (num_erased == 0u) {
        void* enc_ws = nullptr;
        std::size_t enc_ws_b = 0u;
        arena_remaining(arena, &enc_ws, &enc_ws_b);
        if (enc_ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
        const uint8_t* ro_data[kClayR6MaxK];
        for (uint32_t j = 0u; j < plan->k; ++j) ro_data[j] = shards[j];
        const LynxResult enc_rc = clay_r6_encode_internal(plan, ro_data, staged, nullptr, enc_ws, enc_ws_b, false);
        if (enc_rc != LYNX_SUCCESS) return enc_rc;

        bool found_diff = false;
        for (uint32_t r = 0u; r < 6u && !found_diff; ++r) {
            const uint8_t* p_rx = shards[plan->k + r];
            for (std::size_t pos = 0u; pos < sb; ++pos) {
                if (staged[r][pos] != p_rx[pos]) {
                    push_witness(extract_witness(pos));
                    found_diff = true;
                    break;
                }
            }
        }
        if (!found_diff) {
            *out_num_errors = 0u;
            return LYNX_SUCCESS;
        }
    } else if (num_erased == 6u) {
        void* dec_ws = nullptr;
        std::size_t dec_ws_b = 0u;
        arena_remaining(arena, &dec_ws, &dec_ws_b);
        if (dec_ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
        const uint8_t* surv_in[kClayR6MaxN]{};
        for (uint32_t h = 0u; h < plan->n; ++h) {
            surv_in[h] = is_erased[h] ? nullptr : shards[h];
        }
        const LynxResult drc = clay_r6_decode_internal(
            plan, erased_nodes, 6u, surv_in, staged, nullptr, dec_ws, dec_ws_b, false);
        if (drc != LYNX_SUCCESS) return drc;
        for (uint32_t i = 0u; i < 6u; ++i) {
            std::memcpy(shards[erased_nodes[i]], staged[i], sb);
        }
        *out_num_errors = 0u;
        return LYNX_SUCCESS;
    } else {
        push_witness(WitnessLoc{0u, 0u});
    }

    auto* slot_ptrs = reinterpret_cast<const uint8_t**>(
        arena_alloc_zero(arena, static_cast<std::size_t>(kClayR6MaxN * 16u) * sizeof(const uint8_t*)));
    auto* surv_ptrs = reinterpret_cast<const uint8_t**>(
        arena_alloc(arena, 240u * sizeof(const uint8_t*)));
    if (slot_ptrs == nullptr || surv_ptrs == nullptr) return LYNX_WORKSPACE_TOO_SMALL;

    SharedDec6Plan*     s_pl = nullptr;
    SharedDec6WorkerWs* s_ws = nullptr;
    FlatDec6Plan*       f_pl = nullptr;
    FlatDec6WorkerWs*   f_ws = nullptr;
    if (is_shared) {
        s_pl = reinterpret_cast<SharedDec6Plan*>(arena_alloc(arena, sizeof(SharedDec6Plan)));
        s_ws = reinterpret_cast<SharedDec6WorkerWs*>(arena_alloc(arena, sizeof(SharedDec6WorkerWs)));
        if (s_pl == nullptr || s_ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
    } else {
        f_pl = reinterpret_cast<FlatDec6Plan*>(arena_alloc(arena, sizeof(FlatDec6Plan)));
        f_ws = reinterpret_cast<FlatDec6WorkerWs*>(arena_alloc(arena, sizeof(FlatDec6WorkerWs)));
        if (f_pl == nullptr || f_ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
    }

    const std::size_t loop_arena_off = arena.off;

    for (uint32_t h = 0u; h < plan->n; ++h) {
        if (is_shared) {
            for (uint32_t ps = 0u; ps < 16u; ++ps) {
                slot_ptrs[h * 16u + ps] = shards[h] + static_cast<std::size_t>(ps) * L16;
            }
        } else {
            for (uint32_t p = 0u; p < 6u; ++p) slot_ptrs[h * 10u + p] = shards[h] + static_cast<std::size_t>(p) * L6;
            for (uint32_t p = 0u; p < 4u; ++p) slot_ptrs[h * 10u + 6u + p] = shards[h] + 6u * L6 + static_cast<std::size_t>(p) * L4;
        }
    }

    uint32_t surv_list[kClayR6MaxN];
    uint32_t n_surv = 0u;
    for (uint32_t h = 0u; h < plan->n; ++h) {
        if (!is_erased[h]) surv_list[n_surv++] = h;
    }

    for (uint32_t e_sz = (num_erased == 0u ? 1u : 0u); e_sz <= max_e; ++e_sz) {
        const uint32_t c0_end = (e_sz >= 1u) ? n_surv : 1u;
        for (uint32_t i0 = 0u; i0 < c0_end; ++i0) {
            const uint32_t c1_beg = (e_sz >= 2u) ? (i0 + 1u) : 0u;
            const uint32_t c1_end = (e_sz >= 2u) ? n_surv    : 1u;
            for (uint32_t i1 = c1_beg; i1 < c1_end; ++i1) {
                const uint32_t c2_beg = (e_sz == 3u) ? (i1 + 1u) : 0u;
                const uint32_t c2_end = (e_sz == 3u) ? n_surv    : 1u;
                for (uint32_t i2 = c2_beg; i2 < c2_end; ++i2) {
                    arena.off = loop_arena_off;

                    bool in_u[kClayR6MaxN]{};
                    for (uint32_t ei = 0u; ei < num_erased; ++ei) in_u[erased_nodes[ei]] = true;
                    uint32_t err_cand[3]{};
                    if (e_sz >= 1u) { err_cand[0] = surv_list[i0]; in_u[err_cand[0]] = true; }
                    if (e_sz >= 2u) { err_cand[1] = surv_list[i1]; in_u[err_cand[1]] = true; }
                    if (e_sz == 3u) { err_cand[2] = surv_list[i2]; in_u[err_cand[2]] = true; }

                    bool in_basis[kClayR6MaxN]{};
                    uint32_t basis_cnt = 0u;
                    for (uint32_t h = 0u; h < plan->n && basis_cnt < plan->k; ++h) {
                        if (!in_u[h]) {
                            in_basis[h] = true;
                            ++basis_cnt;
                        }
                    }
                    if (basis_cnt != plan->k) continue;

                    uint32_t E6_ext[6];
                    uint32_t E6_m[6];
                    bool     e_is_check[6]{};
                    uint32_t ec = 0u;
                    for (uint32_t h = 0u; h < plan->n; ++h) {
                        if (!in_basis[h]) {
                            E6_ext[ec]     = h;
                            E6_m[ec]       = clay_r6_external_to_mother(plan, h);
                            e_is_check[ec] = !in_u[h];
                            ++ec;
                        }
                    }
                    if (ec != 6u) continue;

                    if (is_shared) {
                        if (!build_shared16_dec6_plan(plan, E6_m, s_pl, arena)) continue;

                        uint8_t* wit_out[6]{};
                        for (uint32_t e = 0u; e < 6u; ++e) wit_out[e] = e_is_check[e] ? staged[e] : nullptr;

                        bool wit_ok = true;
                        for (uint32_t wi = 0u; wi < num_wit && wit_ok; ++wi) {
                            const std::size_t boff = witnesses[wi].b_off;
                            shared16_decode6_range(plan, *s_pl, slot_ptrs, wit_out, boff, boff + su, s_ws, false);
                            for (uint32_t e = 0u; e < 6u && wit_ok; ++e) {
                                if (!e_is_check[e]) continue;
                                const uint32_t h = E6_ext[e];
                                for (uint32_t ps = 0u; ps < 16u; ++ps) {
                                    const std::size_t off = static_cast<std::size_t>(ps) * L16 + boff;
                                    if (std::memcmp(staged[e] + off, shards[h] + off, su) != 0) {
                                        wit_ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                        if (!wit_ok) continue;

                        shared16_decode6_range(plan, *s_pl, slot_ptrs, staged, 0u, L16, s_ws, false);
                    } else {
                        if (!build_flat64_dec6_plan(plan, E6_ext, f_pl, arena)) continue;

                        for (uint32_t f = 0u; f < plan->k; ++f) {
                            const uint32_t h = f_pl->FE[f];
                            for (uint32_t p = 0u; p < 10u; ++p) surv_ptrs[f * 10u + p] = slot_ptrs[h * 10u + p];
                        }
                        uint8_t* wit_out[6]{};
                        for (uint32_t e = 0u; e < 6u; ++e) wit_out[e] = e_is_check[e] ? staged[e] : nullptr;

                        bool wit_ok = true;
                        for (uint32_t wi = 0u; wi < num_wit && wit_ok; ++wi) {
                            const uint32_t    ci   = witnesses[wi].ci;
                            const std::size_t boff = witnesses[wi].b_off;
                            const std::size_t base = (ci == 0u) ? 0u : (6u * L6);
                            const std::size_t La   = (ci == 0u) ? L6 : L4;
                            const uint32_t    a    = (ci == 0u) ? 6u : 4u;
                            flat64_decode6_comp_range(plan, *f_pl, ci, surv_ptrs, wit_out, base, La, boff, boff + su, f_ws, false);
                            for (uint32_t e = 0u; e < 6u && wit_ok; ++e) {
                                if (!e_is_check[e]) continue;
                                const uint32_t h = E6_ext[e];
                                for (uint32_t t = 0u; t < a; ++t) {
                                    const std::size_t off = base + static_cast<std::size_t>(t) * La + boff;
                                    if (std::memcmp(staged[e] + off, shards[h] + off, su) != 0) {
                                        wit_ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                        if (!wit_ok) continue;

                        flat64_decode6_comp_range(plan, *f_pl, 0u, surv_ptrs, staged, 0u,      L6, 0u, L6, f_ws, false);
                        flat64_decode6_comp_range(plan, *f_pl, 1u, surv_ptrs, staged, 6u * L6, L4, 0u, L4, f_ws, false);
                    }

                    bool full_ok = true;
                    for (uint32_t e = 0u; e < 6u && full_ok; ++e) {
                        if (!e_is_check[e]) continue;
                        const uint32_t h = E6_ext[e];
                        for (std::size_t pos = 0u; pos < sb; ++pos) {
                            if (staged[e][pos] != shards[h][pos]) {
                                push_witness(extract_witness(pos));
                                full_ok = false;
                                break;
                            }
                        }
                    }
                    if (!full_ok) continue;

                    uint32_t actual_errs[3]{};
                    uint32_t actual_cnt = 0u;
                    for (uint32_t e = 0u; e < 6u; ++e) {
                        if (e_is_check[e]) continue;
                        const uint32_t h = E6_ext[e];
                        if (is_erased[h]) {
                            std::memcpy(shards[h], staged[e], sb);
                        } else if (std::memcmp(staged[e], shards[h], sb) != 0) {
                            std::memcpy(shards[h], staged[e], sb);
                            actual_errs[actual_cnt++] = h;
                        }
                    }
                    for (uint32_t i = 0u; i < actual_cnt; ++i) {
                        out_error_nodes[i] = actual_errs[i];
                    }
                    *out_num_errors = actual_cnt;
                    return LYNX_SUCCESS;
                }
            }
        }
    }

    return LYNX_UNCORRECTABLE;
}

} // namespace lynx_clay_r6
