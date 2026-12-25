/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_r6_engine.cpp — 8-ISA Zero-Spill + A2 Coalescer + A3 VTC Engine for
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

/*
 * Build exact systematic 6 x K generator matrix for Augmented Self-Reciprocal RS
 * (ASR-RS, r = 6) over GF(2^8) (0x11D, alpha = 2):
 *   g_5(x) = x^5 + 206 x^4 + 230 x^3 + 230 x^2 + 206 x + 1 (roots alpha^{-2..+2}),
 *   P_5 = C_5(alpha^3 = 0x08).
 * Verified 100% Exact MDS (0 singular minors across all 14+6, 16+6, 18+6, 24+6).
 *
 * Self-reciprocal polynomial constant-sharing & 128 B paired-ZMM schedule:
 * Correspondence with Jeff Reid
 */
void build_asr_rs_generator(uint32_t cols, uint8_t out_G[6][24]) noexcept {
    static constexpr uint8_t kC1   = 206u; /* 0xCE */
    static constexpr uint8_t kC2   = 230u; /* 0xE6 */
    static constexpr uint8_t kBeta = 8u;   /* alpha^3 = 0x08 */
    static constexpr uint8_t kB1   = 8u;
    static constexpr uint8_t kB2   = 64u;
    static constexpr uint8_t kB3   = 58u;
    static constexpr uint8_t kB4   = 205u;
    static constexpr uint8_t kB5   = 38u;

    for (uint32_t j = 0u; j < cols; ++j) {
        uint8_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, acc = 0u;
        for (uint32_t t = 0u; t < cols; ++t) {
            const uint8_t d  = (t == j) ? 1u : 0u;
            const uint8_t f  = static_cast<uint8_t>(d ^ p4);
            const uint8_t t1 = gf_mul(kC1, f);
            const uint8_t t2 = gf_mul(kC2, f);
            p4  = static_cast<uint8_t>(p3 ^ t1);
            p3  = static_cast<uint8_t>(p2 ^ t2);
            p2  = static_cast<uint8_t>(p1 ^ t2);
            p1  = static_cast<uint8_t>(p0 ^ t1);
            p0  = f;
            acc = static_cast<uint8_t>(gf_mul(kBeta, acc) ^ d);
        }
        const uint8_t p5 = static_cast<uint8_t>(
            gf_mul(kB5, acc) ^ gf_mul(kB4, p4) ^ gf_mul(kB3, p3) ^
            gf_mul(kB2, p2)  ^ gf_mul(kB1, p1) ^ p0);
        out_G[0][j] = p0;
        out_G[1][j] = p1;
        out_G[2][j] = p2;
        out_G[3][j] = p3;
        out_G[4][j] = p4;
        out_G[5][j] = p5;
    }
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
#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
    if (!stream_out && plan->k == 10u && plan->symbol_bytes == 2u && kt->isa == LYNX_ISA_AVX512_GFNI) {
        const uint8_t a0 = (alpha_comp == 6u) ? plan->a0_6 : plan->a0_4;
        clay_r6_flat64_enc10_strip_avx512_gfni(
            data_shards, parity_shards, alpha_comp, base_off, L_a, b0, b1, a0);
        return;
    }
#endif
    uint8_t* l1_ptrs[6] = {
        ws->l1_p[0], ws->l1_p[1], ws->l1_p[2],
        ws->l1_p[3], ws->l1_p[4], ws->l1_p[5]
    };
    const ClayR6AsrRsEncodeFn asr_fn = (plan->k > 10u) ? clay_r6_asr_rs_for_isa(kt->isa) : nullptr;
    uint8_t G_comp[6 * 24];
    if (plan->k != 10u && asr_fn == nullptr) {
        for (uint32_t r = 0u; r < 6u; ++r) {
            for (uint32_t j = 0u; j < plan->k; ++j) {
                G_comp[r * plan->k + j] = plan->G[r][j];
            }
        }
    }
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
#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
            } else if (kt->isa == LYNX_ISA_AVX512_GFNI && plan->k == 24u && (b0 != 0u || b1 != L_a)) {
                clay_r6_asr_rs_flat24_mt_avx512_gfni(d_in, l1_ptrs, blk);
#endif
            } else if (asr_fn != nullptr) {
                asr_fn(d_in, plan->k, l1_ptrs, 6u, blk, false, false);
            } else {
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
    std::size_t             n_tot;
    bool                    stream_out;
    uint32_t                eff_workers;
    uint32_t                bad_worker;
};

void LYNX_CALL flat64_encode_task(
    void*       arg,
    uint32_t    worker,
    std::size_t begin,
    std::size_t end) noexcept {
    auto* ctx = static_cast<FlatEncTaskCtx*>(arg);
    if (worker >= ctx->eff_workers) {
        LYNX_ATOMIC_STORE_U32_RELAXED(&ctx->bad_worker, 1u);
        return;
    }
    if (begin >= end || begin >= ctx->n_tot) return;
    if (end > ctx->n_tot) end = ctx->n_tot;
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
    Arena&                  arena,
    uint32_t                components = 3u) noexcept {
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
        if (!(components & (1u << ci))) continue;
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
                            lynx_internal::kernel_table_for_isa(kt->isa)->xor_acc(c_dst, ws->S_buf[e][t], blk);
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

    const ClayR6AsrRsEncodeFn asr_r1_fn = (plan->k > 10u) ? clay_r6_asr_rs_for_isa(kt->isa) : nullptr;
    const auto xor_acc = lynx_internal::kernel_table_for_isa(kt->isa)->xor_acc;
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
                xor_acc(ws->rhs[p], ws->tmp_xs[p], blk);
            }
        } else if (asr_r1_fn != nullptr) {
            const uint8_t* d_all[24];
            for (uint32_t j = 0u; j < plan->k; ++j) {
                d_all[j] = (j == f) ? nullptr : (node_plane_ptrs[j * plan->alpha + p_slot_base + gf] + b_off);
            }
            uint8_t* rhs_ptrs[6] = {ws->rhs[0], ws->rhs[1], ws->rhs[2], ws->rhs[3], ws->rhs[4], ws->rhs[5]};
            asr_r1_fn(d_all, plan->k, rhs_ptrs, a, blk, true, false);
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
    std::size_t             n_tot;
    bool                    stream_out;
    uint32_t                eff_workers;
    uint32_t                bad_worker;
};

void LYNX_CALL flat64_decode6_task(
    void*       arg,
    uint32_t    worker,
    std::size_t begin,
    std::size_t end) noexcept {
    auto* ctx = static_cast<FlatDec6TaskCtx*>(arg);
    if (worker >= ctx->eff_workers) {
        LYNX_ATOMIC_STORE_U32_RELAXED(&ctx->bad_worker, 1u);
        return;
    }
    if (begin >= end || begin >= ctx->n_tot) return;
    if (end > ctx->n_tot) end = ctx->n_tot;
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
    std::size_t             n_tot;
    bool                    stream_out;
    uint32_t                eff_workers;
    uint32_t                bad_worker;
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
    if (worker >= ctx->eff_workers) {
        LYNX_ATOMIC_STORE_U32_RELAXED(&ctx->bad_worker, 1u);
        return;
    }
    if (begin >= end || begin >= ctx->n_tot) return;
    if (end > ctx->n_tot) end = ctx->n_tot;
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
    uint32_t      alpha;
    bool          fast_2plane;
    bool          has_e2_solve;
    bool          has_pair10_fast;
    uint8_t       pair10_m;
    uint8_t       pair10_sc;
    uint8_t       pair10_row_order[6];
    uint8_t       pair10_surv_pairs[4];
    uint8_t       pair10_sib1[2];
    uint8_t       pair10_sib2[2];
    uint32_t      g1;
    uint32_t      g2;
    uint32_t      surv_nodes[24];
    uint8_t       G_surv[6 * 24]; /* a x (k - 2) */
    uint8_t       M_inv[16 * 16]; /* (4*deg) x (4*deg) <= 16 x 16 */
    ClayR6E2Coeff M_e2[4][4];     /* pre-extracted 4x4 E_2 Karatsuba solve */
    uint64_t      pair10_kmat[27];
    uint32_t      fb_out1;
    uint32_t      fb_out2;
};

struct FlatRep2Plan {
    uint32_t         f1;
    uint32_t         f2;
    FlatRep2CompPlan comp[2];
    FlatDec6Plan     dec6_fb;
    bool             need_dec6_fb;
};

struct FlatRep2FastWs {
    alignas(64) uint8_t tmp_xs[6][kFlatDecTileBytes];
    alignas(64) uint8_t rhs1[6][kFlatDecTileBytes];
    alignas(64) uint8_t rhs2[6][kFlatDecTileBytes];
    alignas(64) uint8_t u_sol[4][kFlatDecTileBytes];
    alignas(64) uint8_t deint_in[16][kFlatDecTileBytes / 2u];
    alignas(64) uint8_t deint_out[16][kFlatDecTileBytes / 2u];
};

alignas(64) constexpr uint8_t kFlatRep2ZeroTile[kFlatDecTileBytes]{};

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
        const uint32_t a   = (ci == 0u) ? 6u : 4u;
        const uint8_t  a0  = (ci == 0u) ? plan->a0_6 : plan->a0_4;
        const uint8_t  ia0 = (ci == 0u) ? plan->inv_a0_6 : plan->inv_a0_4;
        cp.alpha           = a;
        cp.fast_2plane     = false;
        cp.has_e2_solve    = false;
        cp.has_pair10_fast = false;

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
                if (deg == 2u) {
                    bool e2_ok = true;
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        for (uint32_t c = 0u; c < 4u; ++c) {
                            const uint8_t* m = cp.M_inv + (2u * r) * 8u + 2u * c;
                            if (m[1] != gf_mul(a0, m[8]) || m[9] != static_cast<uint8_t>(m[0] ^ m[8])) {
                                e2_ok = false;
                            }
                            cp.M_e2[r][c] = make_e2_coeff(m[0], m[1], m[8], m[9]);
                        }
                    }
                    cp.has_e2_solve = e2_ok;
                }

                /* Prebuild fused 5-pair XOR-Symmetric descriptor for k=10, {2m, 2m+1}: */
                if (k == 10u && deg == 2u && ((rp->f1 & 1u) == 0u) && rp->f2 == (rp->f1 + 1u) &&
                    ((g1 & 1u) == 0u) && g2 == (g1 + 1u)) {
                    const uint32_t m_idx  = rp->f1 / 2u;
                    const uint32_t diag_b = g1 / 2u;
                    const uint32_t n_rp   = a / 2u;
                    uint32_t row_pair[3]{};
                    row_pair[0] = diag_b;
                    uint32_t rc = 1u;
                    for (uint32_t b = 0u; b < n_rp; ++b) {
                        if (b != diag_b) row_pair[rc++] = b;
                    }
                    for (uint32_t slot = 0u; slot < n_rp; ++slot) {
                        cp.pair10_row_order[2u * slot]      = static_cast<uint8_t>(2u * row_pair[slot]);
                        cp.pair10_row_order[2u * slot + 1u] = static_cast<uint8_t>(2u * row_pair[slot] + 1u);
                    }
                    uint32_t spc = 0u;
                    for (uint32_t j = 0u; j < 5u; ++j) {
                        if (j != m_idx) cp.pair10_surv_pairs[spc++] = static_cast<uint8_t>(j);
                    }
                    uint32_t s1c = 0u;
                    uint32_t s2c = 0u;
                    for (uint32_t j = g1; j < 10u; j += a) {
                        if (j != rp->f1) cp.pair10_sib1[s1c++] = static_cast<uint8_t>(j);
                    }
                    for (uint32_t j = g2; j < 10u; j += a) {
                        if (j != rp->f2) cp.pair10_sib2[s2c++] = static_cast<uint8_t>(j);
                    }

                    /* XorSym Column-Pairing Invariant (Why Component-1 Offset Permutations Are Banned):
                     * pair10_fast collapses (2*orig_p, 2*orig_p+1) plane pairs via plan->G[2*ob][2*orig_p]
                     * and requires plan->G[g2][f1] == B && plan->G[g2][f2] == A across both components.
                     * Permuting Flat64-R6's 4-plane component via (a + o_b) mod 4 with o = (0,2,1,3)
                     * eliminates the 12 dual collisions at K = 24 ((192,48,24,12) -> (180,60,36,0)),
                     * which yields 0.00% additive mean read reduction (96 == 96 component fallbacks),
                     * increases pairs hitting >= 1 component collision by +14.3% (84 -> 96), and breaks
                     * shared-(a,b) XorSym column pairing here. Both components must keep identical (a,b). */
                    const uint8_t A = plan->G[g1][rp->f1];
                    const uint8_t B = plan->G[g1][rp->f2];
                    const uint8_t h = static_cast<uint8_t>(A ^ B);
                    const uint8_t den_in = static_cast<uint8_t>(gf_mul(h, h) ^ h ^ a0);
                    if (s1c == s2c && s1c <= 2u && den_in != 0u &&
                        plan->G[g2][rp->f1] == B && plan->G[g2][rp->f2] == A) {
                        const uint8_t lams_orig[3] = {22u, 104u, 126u};
                        const uint64_t* mm = lynx_internal::kGf8Tables.mul_mat_11d;
                        for (uint32_t slot = 0u; slot < 3u; ++slot) {
                            if (slot < n_rp) {
                                const uint32_t ob = row_pair[slot];
                                for (uint32_t si = 0u; si < 4u; ++si) {
                                    const uint32_t orig_p = cp.pair10_surv_pairs[si];
                                    cp.pair10_kmat[slot * 5u + si] = mm[plan->G[2u * ob][2u * orig_p]];
                                }
                                cp.pair10_kmat[slot * 5u + 4u] = mm[lams_orig[ob]];
                            } else {
                                for (uint32_t si = 0u; si < 5u; ++si) cp.pair10_kmat[slot * 5u + si] = 0u;
                            }
                        }
                        cp.pair10_kmat[15] = mm[a0];
                        cp.pair10_kmat[16] = mm[ia0];

                        const uint8_t den  = gf_inv(den_in);
                        const uint8_t P0   = gf_mul(static_cast<uint8_t>(h ^ 1u), den);
                        const uint8_t P1   = den;
                        const uint8_t P1sq = gf_mul(P1, P1);
                        const uint8_t Psq0 = static_cast<uint8_t>(gf_mul(P0, P0) ^ gf_mul(P1sq, a0));
                        const uint8_t Q0   = gf_mul(B, Psq0);
                        const uint8_t Q1   = gf_mul(B, P1sq);
                        cp.pair10_kmat[17] = mm[P0];
                        cp.pair10_kmat[18] = mm[gf_mul(a0, P1)];
                        cp.pair10_kmat[19] = mm[static_cast<uint8_t>(P0 ^ P1)];
                        cp.pair10_kmat[20] = mm[Q0];
                        cp.pair10_kmat[21] = mm[gf_mul(a0, Q1)];
                        cp.pair10_kmat[22] = mm[static_cast<uint8_t>(Q0 ^ Q1)];

                        const uint32_t ob1 = row_pair[1];
                        const uint8_t ca1  = plan->G[2u * ob1][rp->f1];
                        const uint8_t ch1  = static_cast<uint8_t>(ca1 ^ plan->G[2u * ob1][rp->f2]);
                        cp.pair10_kmat[23] = mm[ca1];
                        cp.pair10_kmat[24] = mm[ch1];
                        if (a == 6u) {
                            const uint32_t ob2 = row_pair[2];
                            const uint8_t ca2  = plan->G[2u * ob2][rp->f1];
                            const uint8_t ch2  = static_cast<uint8_t>(ca2 ^ plan->G[2u * ob2][rp->f2]);
                            cp.pair10_kmat[25] = mm[ca2];
                            cp.pair10_kmat[26] = mm[ch2];
                        } else {
                            cp.pair10_kmat[25] = 0u;
                            cp.pair10_kmat[26] = 0u;
                        }

                        cp.pair10_m        = static_cast<uint8_t>(m_idx);
                        cp.pair10_sc       = static_cast<uint8_t>(s1c);
                        cp.has_pair10_fast = true;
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

#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
    if (kt->isa == LYNX_ISA_AVX512_GFNI && cp.has_pair10_fast &&
        dst1 != nullptr && dst2 != nullptr && b1 > b0 && (((b1 - b0) & 127u) == 0u)) {
        ClayR6FlatRep2Pair10Job job{};
        for (uint32_t si = 0u; si < 4u; ++si) {
            const uint32_t op = cp.pair10_surv_pairs[si];
            job.data_q0[2u * si]      = node_plane_ptrs[(2u * op) * plan->alpha + p_slot_base + g1];
            job.data_q0[2u * si + 1u] = node_plane_ptrs[(2u * op + 1u) * plan->alpha + p_slot_base + g1];
            job.data_q1[2u * si]      = node_plane_ptrs[(2u * op) * plan->alpha + p_slot_base + g2];
            job.data_q1[2u * si + 1u] = node_plane_ptrs[(2u * op + 1u) * plan->alpha + p_slot_base + g2];
        }
        for (uint32_t r = 0u; r < a; ++r) {
            const uint32_t p = cp.pair10_row_order[r];
            job.par_q0[r] = node_plane_ptrs[(10u + p) * plan->alpha + p_slot_base + g1];
            job.par_q1[r] = node_plane_ptrs[(10u + p) * plan->alpha + p_slot_base + g2];
            job.dst1[r]   = dst1 + base_off + static_cast<std::size_t>(p) * L_a;
            job.dst2[r]   = dst2 + base_off + static_cast<std::size_t>(p) * L_a;
        }
        for (uint32_t o = 0u; o < a - 2u; ++o) {
            const uint32_t p = cp.pair10_row_order[2u + o];
            for (uint32_t s = 0u; s < cp.pair10_sc; ++s) {
                job.sib1_off[o][s] = node_plane_ptrs[static_cast<uint32_t>(cp.pair10_sib1[s]) * plan->alpha + p_slot_base + p];
                job.sib2_off[o][s] = node_plane_ptrs[static_cast<uint32_t>(cp.pair10_sib2[s]) * plan->alpha + p_slot_base + p];
            }
        }
        static_assert(kFlatDecTileBytes == 1024u, "ClayR6FlatRep2Pair10Job::scratch expects 1024 B rows");
        job.kmat    = cp.pair10_kmat;
        job.scratch = ws->rhs1;
        job.alpha   = a;
        job.pair_m  = cp.pair10_m;
        job.sc      = cp.pair10_sc;
        clay_r6_flat64_rep2_pair10_avx512_gfni(&job, b0, b1, stream_out);
        return;
    }
#endif

    /* Hoist sibling node indices, surviving base pointers, xor_acc, and ASR-RS G outside the tile loop: */
    uint32_t sib_nodes[2][6]{};
    uint32_t sib_cnt[2] = {0u, 0u};
    for (uint32_t j = g1; j < plan->k; j += a) {
        if (j != rp.f1) sib_nodes[0][sib_cnt[0]++] = j;
    }
    for (uint32_t j = g2; j < plan->k; j += a) {
        if (j != rp.f2) sib_nodes[1][sib_cnt[1]++] = j;
    }

    const uint8_t* par_base[2][6]{};
    const uint8_t* sib_base[2][6][6]{};
    for (uint32_t p = 0u; p < a; ++p) {
        par_base[0][p] = node_plane_ptrs[(plan->k + p) * plan->alpha + p_slot_base + g1];
        par_base[1][p] = node_plane_ptrs[(plan->k + p) * plan->alpha + p_slot_base + g2];
        for (uint32_t s = 0u; s < sib_cnt[0]; ++s) {
            sib_base[0][p][s] = node_plane_ptrs[sib_nodes[0][s] * plan->alpha + p_slot_base + p];
        }
        for (uint32_t s = 0u; s < sib_cnt[1]; ++s) {
            sib_base[1][p][s] = node_plane_ptrs[sib_nodes[1][s] * plan->alpha + p_slot_base + p];
        }
    }

    const auto asr_fn = (plan->k > 10u) ? clay_r6_asr_rs_for_isa(kt->isa) : nullptr;
    const auto xor_acc = lynx_internal::kernel_table_for_isa(kt->isa)->xor_acc;

    const uint8_t* d10_base[2][10]{};
    const uint8_t* asr_base[2][24]{};
    const uint8_t* surv_base[2][24]{};
    if (plan->k == 10u) {
        for (uint32_t j = 0u; j < 10u; ++j) {
            const bool er = (j == rp.f1 || j == rp.f2);
            d10_base[0][j] = er ? nullptr : node_plane_ptrs[j * plan->alpha + p_slot_base + g1];
            d10_base[1][j] = er ? nullptr : node_plane_ptrs[j * plan->alpha + p_slot_base + g2];
        }
    } else if (asr_fn != nullptr) {
        for (uint32_t j = 0u; j < plan->k; ++j) {
            const bool er = (j == rp.f1 || j == rp.f2);
            asr_base[0][j] = er ? nullptr : node_plane_ptrs[j * plan->alpha + p_slot_base + g1];
            asr_base[1][j] = er ? nullptr : node_plane_ptrs[j * plan->alpha + p_slot_base + g2];
        }
    } else {
        for (uint32_t s = 0u; s < km2; ++s) {
            const uint32_t j = cp.surv_nodes[s];
            surv_base[0][s] = node_plane_ptrs[j * plan->alpha + p_slot_base + g1];
            surv_base[1][s] = node_plane_ptrs[j * plan->alpha + p_slot_base + g2];
        }
    }

    for (std::size_t b_off = b0; b_off < b1; b_off += kFlatDecTileBytes) {
        const std::size_t blk = (b1 - b_off < kFlatDecTileBytes) ? (b1 - b_off) : kFlatDecTileBytes;

        for (uint32_t p = 0u; p < a; ++p) {
            for (uint32_t which = 0u; which < 2u; ++which) {
                uint8_t* rdst = (which == 0u) ? ws->rhs1[p] : ws->rhs2[p];
                const uint8_t* pp = par_base[which][p] + b_off;
                const uint32_t sc = sib_cnt[which];
                if (sc == 0u) {
                    std::memcpy(rdst, pp, blk);
                } else {
                    const uint8_t* sibs[6]{};
                    for (uint32_t s = 0u; s < sc; ++s) {
                        sibs[s] = sib_base[which][p][s] + b_off;
                    }
                    if (deg == 2u) {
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
        }

        if (plan->k == 10u) {
            uint8_t* xs_out[6] = {
                ws->tmp_xs[0], ws->tmp_xs[1], ws->tmp_xs[2],
                ws->tmp_xs[3], ws->tmp_xs[4], ws->tmp_xs[5]
            };
            for (uint32_t which = 0u; which < 2u; ++which) {
                const uint8_t* d10[10];
                for (uint32_t j = 0u; j < 10u; ++j) {
                    d10[j] = (d10_base[which][j] != nullptr)
                                 ? (d10_base[which][j] + b_off)
                                 : kFlatRep2ZeroTile;
                }
                kt->xorsym_20mul_10to6(d10, xs_out, blk, false);
                for (uint32_t p = 0u; p < a; ++p) {
                    uint8_t* rdst = (which == 0u) ? ws->rhs1[p] : ws->rhs2[p];
                    xor_acc(rdst, ws->tmp_xs[p], blk);
                }
            }
        } else if (asr_fn != nullptr) {
            const uint8_t* d1_all[24];
            const uint8_t* d2_all[24];
            for (uint32_t j = 0u; j < plan->k; ++j) {
                d1_all[j] = (asr_base[0][j] != nullptr) ? (asr_base[0][j] + b_off) : nullptr;
                d2_all[j] = (asr_base[1][j] != nullptr) ? (asr_base[1][j] + b_off) : nullptr;
            }
            uint8_t* r1_ptrs[6] = {ws->rhs1[0], ws->rhs1[1], ws->rhs1[2], ws->rhs1[3], ws->rhs1[4], ws->rhs1[5]};
            uint8_t* r2_ptrs[6] = {ws->rhs2[0], ws->rhs2[1], ws->rhs2[2], ws->rhs2[3], ws->rhs2[4], ws->rhs2[5]};
            asr_fn(d1_all, plan->k, r1_ptrs, a, blk, true, false);
            asr_fn(d2_all, plan->k, r2_ptrs, a, blk, true, false);
        } else {
            const uint8_t* s1_in[24];
            const uint8_t* s2_in[24];
            for (uint32_t s = 0u; s < km2; ++s) {
                s1_in[s] = surv_base[0][s] + b_off;
                s2_in[s] = surv_base[1][s] + b_off;
            }
            uint8_t* r1_ptrs[6] = {ws->rhs1[0], ws->rhs1[1], ws->rhs1[2], ws->rhs1[3], ws->rhs1[4], ws->rhs1[5]};
            uint8_t* r2_ptrs[6] = {ws->rhs2[0], ws->rhs2[1], ws->rhs2[2], ws->rhs2[3], ws->rhs2[4], ws->rhs2[5]};
            run_matvec(kt, a, km2, cp.G_surv, s1_in, r1_ptrs, blk, true, false);
            run_matvec(kt, a, km2, cp.G_surv, s2_in, r2_ptrs, blk, true, false);
        }

        const uint8_t* eq_srcs[4] = {ws->rhs1[g1], ws->rhs1[g2], ws->rhs2[g1], ws->rhs2[g2]};
        const uint8_t* u0_ptr = ws->u_sol[0];
        const uint8_t* u1_ptr = ws->u_sol[1];
        const uint8_t* u2_ptr = ws->u_sol[2];
        const uint8_t* u3_ptr = ws->u_sol[3];

        if (deg == 2u && cp.has_e2_solve) {
            const bool direct_diag = (!stream_out && dst1 != nullptr && dst2 != nullptr);
            uint8_t* out0 = direct_diag ? (dst1 + base_off + static_cast<std::size_t>(g1) * L_a + b_off) : ws->u_sol[0];
            uint8_t* out1 = direct_diag ? (dst2 + base_off + static_cast<std::size_t>(g1) * L_a + b_off) : ws->u_sol[1];
            uint8_t* out2 = direct_diag ? (dst1 + base_off + static_cast<std::size_t>(g2) * L_a + b_off) : ws->u_sol[2];
            uint8_t* out3 = direct_diag ? (dst2 + base_off + static_cast<std::size_t>(g2) * L_a + b_off) : ws->u_sol[3];
            kt->e2_lincomb_128(
                eq_srcs, 4u,
                out0, out1, out2, out3, 4u,
                cp.M_e2[0], cp.M_e2[1], cp.M_e2[2], cp.M_e2[3],
                blk, false, false);
            u0_ptr = out0;
            u1_ptr = out1;
            u2_ptr = out2;
            u3_ptr = out3;
            if (!direct_diag) {
                if (dst1 != nullptr) {
                    kt->copy_stream(dst1 + base_off + static_cast<std::size_t>(g1) * L_a + b_off, ws->u_sol[0], blk, 1u, 0u, stream_out);
                    kt->copy_stream(dst1 + base_off + static_cast<std::size_t>(g2) * L_a + b_off, ws->u_sol[2], blk, 1u, 0u, stream_out);
                }
                if (dst2 != nullptr) {
                    kt->copy_stream(dst2 + base_off + static_cast<std::size_t>(g1) * L_a + b_off, ws->u_sol[1], blk, 1u, 0u, stream_out);
                    kt->copy_stream(dst2 + base_off + static_cast<std::size_t>(g2) * L_a + b_off, ws->u_sol[3], blk, 1u, 0u, stream_out);
                }
            }
        } else {
            const std::size_t coord_blk = blk / deg;
            const std::size_t n_sb = coord_blk / 64u;
            const std::size_t sb_bytes = deg * 64u;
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
        }

        for (uint32_t p = 0u; p < a; ++p) {
            if (p == g1 || p == g2) continue;
            const uint8_t c_p_f1 = plan->G[p][rp.f1];
            const uint8_t c_p_f2 = plan->G[p][rp.f2];
            if (dst1 != nullptr) {
                uint8_t* dp1 = dst1 + base_off + static_cast<std::size_t>(p) * L_a + b_off;
                if (deg == 2u) {
                    kt->e2_inv_z_peel(ws->rhs1[p], u0_ptr, u1_ptr, dp1, c_p_f1, c_p_f2, ia0, blk, stream_out);
                } else {
                    const uint8_t cs[1] = {c_p_f2};
                    const uint8_t* us[1] = {u1_ptr};
                    uint8_t* r1[1] = {ws->rhs1[p]};
                    run_matvec(kt, 1u, 1u, cs, us, r1, blk, true, false);
                    kt->e4_inv_u_peel(ws->rhs1[p], u0_ptr, dp1, c_p_f1, ia0, blk, stream_out);
                }
            }
            if (dst2 != nullptr) {
                uint8_t* dp2 = dst2 + base_off + static_cast<std::size_t>(p) * L_a + b_off;
                if (deg == 2u) {
                    kt->e2_inv_z_peel(ws->rhs2[p], u2_ptr, u3_ptr, dp2, c_p_f1, c_p_f2, ia0, blk, stream_out);
                } else {
                    const uint8_t cs[1] = {c_p_f1};
                    const uint8_t* us[1] = {u2_ptr};
                    uint8_t* r2[1] = {ws->rhs2[p]};
                    run_matvec(kt, 1u, 1u, cs, us, r2, blk, true, false);
                    kt->e4_inv_u_peel(ws->rhs2[p], u3_ptr, dp2, c_p_f2, ia0, blk, stream_out);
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
    std::size_t             n_tot;
    bool                    stream_out;
    uint32_t                eff_workers;
    uint32_t                bad_worker;
};

void LYNX_CALL flat64_rep2_task(
    void*       arg,
    uint32_t    worker,
    std::size_t begin,
    std::size_t end) noexcept {
    auto* ctx = static_cast<FlatRep2TaskCtx*>(arg);
    if (worker >= ctx->eff_workers) {
        LYNX_ATOMIC_STORE_U32_RELAXED(&ctx->bad_worker, 1u);
        return;
    }
    if (begin >= end || begin >= ctx->n_tot) return;
    if (end > ctx->n_tot) end = ctx->n_tot;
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
    std::size_t             n_units;
    bool                    stream_out;
    uint32_t                eff_workers;
    uint32_t                bad_worker;
};

void LYNX_CALL shared16_encode_10_task(
    void*       arg,
    uint32_t    worker,
    std::size_t begin,
    std::size_t end) noexcept {
    auto* ctx = static_cast<SharedEnc10TaskCtx*>(arg);
    if (worker >= ctx->eff_workers) {
        LYNX_ATOMIC_STORE_U32_RELAXED(&ctx->bad_worker, 1u);
        return;
    }
    if (begin >= end || begin >= ctx->n_units) return;
    if (end > ctx->n_units) end = ctx->n_units;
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

    const ClayR6AsrRsEncodeFn asr_sh_fn = (k0 != 10u) ? clay_r6_asr_rs_for_isa(kt->isa) : nullptr;
    uint8_t G_m[6 * 18]{};
    if (k0 != 10u && asr_sh_fn == nullptr) {
        for (uint32_t r = 0u; r < 6u; ++r) {
            for (uint32_t c = 0u; c < k0; ++c) {
                G_m[r * k0 + c] = plan->G[r][c];
            }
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
                } else if (asr_sh_fn != nullptr) {
                    for (uint32_t c = 0u; c < k0; ++c) {
                        if (in_p[c] == ws->zero_tile) in_p[c] = nullptr;
                    }
                    asr_sh_fn(in_p, k0, out_p, 6u, blk, false, false);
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
                } else if (asr_sh_fn != nullptr) {
                    for (uint32_t c = 0u; c < k0; ++c) {
                        if (in_p[c] == ws->zero_tile) in_p[c] = nullptr;
                    }
                    asr_sh_fn(in_p, k0, out_p, 6u, blk, false, false);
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
    std::size_t             n_units;
    bool                    stream_out;
    uint32_t                eff_workers;
    uint32_t                bad_worker;
};

void LYNX_CALL shared16_encode_task(
    void*       arg,
    uint32_t    worker,
    std::size_t begin,
    std::size_t end) noexcept {
    auto* ctx = static_cast<SharedEncTaskCtx*>(arg);
    if (worker >= ctx->eff_workers) {
        LYNX_ATOMIC_STORE_U32_RELAXED(&ctx->bad_worker, 1u);
        return;
    }
    if (begin >= end || begin >= ctx->n_units) return;
    if (end > ctx->n_units) end = ctx->n_units;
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

inline uint8_t mother_h_sys(const ClayR6EnginePlan* plan, uint32_t r, uint32_t col) noexcept {
    if (col < plan->k0_mother) return plan->G[r][col];
    return (col - plan->k0_mother == r) ? 1u : 0u;
}

bool build_shared16_rep1_plan(
    const ClayR6EnginePlan* plan,
    uint32_t                ext_f,
    uint32_t                partner_group,
    SharedRep1Plan*         rp) noexcept {
    rp->ext_f = ext_f;
    rp->mf    = clay_r6_external_to_mother(plan, ext_f);
    rp->gf    = rp->mf / 4u;
    rp->uf    = rp->mf & 3u;
    rp->df    = rp->gf & 1u;
    rp->st_f  = (rp->df != 0u) ? 4u : 1u;
    rp->bf    = rp->uf ^ 1u;
    rp->gp    = partner_group;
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

    /* Invert 6x6 systematic parity-check submatrix H_{E6} = [G | I_6]_{E6}: */
    uint8_t VE[36], VEi[36];
    for (uint32_t r = 0u; r < 6u; ++r) {
        for (uint32_t c = 0u; c < 6u; ++c) {
            VE[r * 6u + c] = mother_h_sys(plan, r, E6[c]);
        }
    }
    if (!invert_matrix_6x6(VE, VEi)) return false;

    uint8_t M4_10[4][10]{};
    for (uint32_t row = 0u; row < 4u; ++row) {
        for (uint32_t c = 0u; c < k0; ++c) {
            uint8_t acc = 0u;
            const uint32_t col_m = rp->FE[c];
            for (uint32_t r = 0u; r < 6u; ++r) {
                acc = static_cast<uint8_t>(acc ^ gf_mul(VEi[row * 6u + r], mother_h_sys(plan, r, col_m)));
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
    std::size_t             n_units;
    bool                    stream_out;
    uint32_t                eff_workers;
    uint32_t                bad_worker;
};

void LYNX_CALL shared16_rep1_task(
    void*       arg,
    uint32_t    worker,
    std::size_t begin,
    std::size_t end) noexcept {
    auto* ctx = static_cast<SharedRep1TaskCtx*>(arg);
    if (worker >= ctx->eff_workers) {
        LYNX_ATOMIC_STORE_U32_RELAXED(&ctx->bad_worker, 1u);
        return;
    }
    if (begin >= end || begin >= ctx->n_units) return;
    if (end > ctx->n_units) end = ctx->n_units;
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
            VE[r * 6u + c] = mother_h_sys(plan, r, pl->E[c]);
        }
    }
    if (!invert_matrix_6x6(VE, VEi)) return false;

    uint8_t R_10[6][10]{};
    for (uint32_t r = 0u; r < 6u; ++r) {
        for (uint32_t c = 0u; c < k0; ++c) {
            uint8_t acc = 0u;
            const uint32_t col_m = pl->FE[c];
            for (uint32_t q = 0u; q < 6u; ++q) {
                acc = static_cast<uint8_t>(acc ^ gf_mul(VEi[r * 6u + q], mother_h_sys(plan, q, col_m)));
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
    std::size_t             n_units;
    bool                    stream_out;
    uint32_t                eff_workers;
    uint32_t                bad_worker;
};

void LYNX_CALL shared16_decode6_task(
    void*       arg,
    uint32_t    worker,
    std::size_t begin,
    std::size_t end) noexcept {
    auto* ctx = static_cast<SharedDec6TaskCtx*>(arg);
    if (worker >= ctx->eff_workers) {
        LYNX_ATOMIC_STORE_U32_RELAXED(&ctx->bad_worker, 1u);
        return;
    }
    if (begin >= end || begin >= ctx->n_units) return;
    if (end > ctx->n_units) end = ctx->n_units;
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

struct SharedPair10Plan {
    uint16_t src_slot[8][10];  /* < 256: ext_h*16+pslot; >= 256: 256 + carry_panel */
    uint16_t mate_slot[8][10]; /* ext_h*16+pslot */
    uint16_t sib_slot[8][2];   /* ext_h*16+pslot */
    uint8_t  dst_which[8][5];  /* 0 = dst1, 1 = dst2 */
    uint8_t  dst_pslot[8][5];
    uint8_t  carry_panel[8][10];
    uint8_t  cross_panel[8];
    uint64_t kmat[14];
};

constexpr uint32_t kMaxRep2DagSteps  = 160u;
constexpr uint32_t kMaxRep2XorSyms   = 16u;
constexpr uint32_t kMaxRep2CoeffPool = 1280u;

struct SharedRep2Plan {
    uint32_t             ext_f1;
    uint32_t             ext_f2;
    uint32_t             mf1;
    uint32_t             mf2;
    bool                 is_partial_io;
    bool                 dag_ready;
    bool                 has_pair10;
    bool                 uses_zero_slot;
    uint8_t              req_ext[24][16]; /* [ext_node][logical_z] */
    uint32_t             num_read_planes;
    SharedRep2ReadPlane  read_planes[kMaxRep2ReadPlanes];
    uint32_t             num_temps;
    uint32_t             num_steps;
    uint32_t             num_xs;
    SharedPair10Plan     pair10;
    ClayR6Rep2DagStep    steps[kMaxRep2DagSteps];
    ClayR6Rep2XorSym6x10 xs_pool[kMaxRep2XorSyms];
    uint8_t              mds_coeff_pool[kMaxRep2CoeffPool];
};

constexpr std::size_t kSharedRep2Max4KTemps = 50u;
constexpr std::size_t kSharedRep2PoolBytes  = kSharedRep2Max4KTemps * 4096u; /* 200 KiB */
#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
constexpr std::size_t kSharedPair10Tile     = 2048u;
#endif

struct alignas(64) SharedRep2FastWs {
    alignas(64) uint8_t strip_pool[kSharedRep2PoolBytes];
    alignas(64) uint8_t zero_strip[4096];
    alignas(64) uint8_t discard_strip[4096];
    const uint8_t*      rd_base[kMaxRep2ReadPlanes];
    const uint8_t*      ins_scratch[18];
    const uint8_t*      p_ord_scratch[10];
    uint8_t*            outs_scratch[6];
    ClayR6Pair10Job     pair10_job;
    ClayR6Rep2DagJob    dag_job;
};

static_assert(
    sizeof(SharedRep2FastWs) <= sizeof(SharedDec6WorkerWs),
    "SharedRep2FastWs must fit strictly within SharedDec6WorkerWs per-worker budget");

struct SharedRep2BuildLocals {
    uint8_t           req_m[24][16];
    uint16_t          slotU[24][16];
    uint16_t          slotC[24][16];
    bool              knU[24][16];
    bool              knC[24][16];
    ClayR6Rep2DagStep raw_steps[384];
    ClayR6Rep2DagStep expanded[384];
    ClayR6Rep2DagStep sched[384];
    bool              keep[384];
    bool              emitted[384];
    uint32_t          dfs_stk[384];
    bool              slot_needed[2048];
    int32_t           def_step[2048];
    int32_t           first_def[1024];
    int32_t           last_use[1024];
    int32_t           phys_end[1024];
    uint16_t          remap[1024];
};

void sort_u32_small(uint32_t* arr, uint32_t n) noexcept {
    for (uint32_t i = 1u; i < n; ++i) {
        const uint32_t key = arr[i];
        uint32_t j = i;
        while (j > 0u && arr[j - 1u] > key) {
            arr[j] = arr[j - 1u];
            --j;
        }
        arr[j] = key;
    }
}

bool invert_matrix_4x4(const uint8_t A[4][4], uint8_t Ainv[4][4]) noexcept {
    uint8_t aug[4][8]{};
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t c = 0u; c < 4u; ++c) {
            aug[r][c] = A[r][c];
        }
        aug[r][4u + r] = 1u;
    }
    for (uint32_t col = 0u; col < 4u; ++col) {
        int32_t piv = -1;
        for (uint32_t r = col; r < 4u; ++r) {
            if (aug[r][col] != 0u) {
                piv = static_cast<int32_t>(r);
                break;
            }
        }
        if (piv < 0) return false;
        const uint32_t upiv = static_cast<uint32_t>(piv);
        if (upiv != col) {
            for (uint32_t c = 0u; c < 8u; ++c) {
                const uint8_t tmp = aug[col][c];
                aug[col][c] = aug[upiv][c];
                aug[upiv][c] = tmp;
            }
        }
        const uint8_t ip = gf_inv(aug[col][col]);
        for (uint32_t c = col; c < 8u; ++c) {
            aug[col][c] = gf_mul(aug[col][c], ip);
        }
        for (uint32_t r = 0u; r < 4u; ++r) {
            if (r == col || aug[r][col] == 0u) continue;
            const uint8_t f = aug[r][col];
            for (uint32_t c = col; c < 8u; ++c) {
                aug[r][c] = static_cast<uint8_t>(aug[r][c] ^ gf_mul(f, aug[col][c]));
            }
        }
    }
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t c = 0u; c < 4u; ++c) {
            Ainv[r][c] = aug[r][4u + c];
        }
    }
    return true;
}

uint32_t pair10_foreign_panel(uint32_t a, uint32_t b) noexcept {
    if (a > b) {
        const uint32_t t = a;
        a = b;
        b = t;
    }
    if (a == 0u) return b - 1u;
    if (a == 1u) return 3u + (b - 2u);
    return 5u;
}

bool try_build_shared16_pair10_plan(
    const ClayR6EnginePlan* plan,
    uint32_t                ma,
    uint32_t                mb,
    const int32_t           m_to_ext[24],
    SharedPair10Plan*       pp) noexcept {
    if (plan->k != 10u || plan->n != 16u || plan->n_mother != 16u) return false;
    if ((ma / 4u) != (mb / 4u) || ma == mb) return false;

    const uint32_t f0 = (ma < mb) ? ma : mb;
    const uint32_t f1 = (ma < mb) ? mb : ma;
    const uint32_t g0 = f0 / 4u;
    const uint32_t ax = g0 & 1u;
    const uint32_t st_same  = (ax != 0u) ? 4u : 1u;
    const uint32_t st_other = (ax != 0u) ? 1u : 4u;
    auto plane_z = [&](uint32_t u_same, uint32_t q_for) noexcept -> uint32_t {
        return u_same * st_same + q_for * st_other;
    };

    const uint32_t j0 = f0 & 3u;
    const uint32_t j1 = f1 & 3u;
    const uint32_t d  = j0 ^ j1;
    const uint32_t e  = (d == 1u) ? 2u : 1u;
    const uint32_t v[4] = {0u, d, e, e ^ d};

    const uint32_t H[6] = {f0, f0 ^ d, f0 ^ e, f0 ^ e ^ d, f0 ^ 8u ^ e, f0 ^ 8u ^ e ^ d};
    const uint32_t FH[10] = {
        f0 ^ 8u,      f0 ^ 8u ^ d,
        f0 ^ 4u,      f0 ^ 4u ^ d,
        f0 ^ 4u ^ e,  f0 ^ 4u ^ e ^ d,
        f0 ^ 12u,     f0 ^ 12u ^ d,
        f0 ^ 12u ^ e, f0 ^ 12u ^ e ^ d
    };

    uint8_t VH[36], VHi[36];
    for (uint32_t r = 0u; r < 6u; ++r) {
        for (uint32_t c = 0u; c < 6u; ++c) {
            VH[r * 6u + c] = gf_pow(static_cast<uint8_t>(H[c]), r);
        }
    }
    if (!invert_matrix_6x6(VH, VHi)) return false;

    uint8_t R[4][10]{};
    for (uint32_t row = 0u; row < 4u; ++row) {
        for (uint32_t col = 0u; col < 10u; ++col) {
            uint8_t acc = 0u;
            for (uint32_t r = 0u; r < 6u; ++r) {
                acc = static_cast<uint8_t>(
                    acc ^ gf_mul(VHi[row * 6u + r], gf_pow(static_cast<uint8_t>(FH[col]), r)));
            }
            R[row][col] = acc;
        }
    }

    const uint8_t lam0 = static_cast<uint8_t>(R[0][2] ^ R[0][3]);
    const uint8_t lam1 = static_cast<uint8_t>(R[2][2] ^ R[2][3]);
    const uint8_t exp_h0[5] = {
        1u, lam0, static_cast<uint8_t>(lam0 ^ 1u), lam0, static_cast<uint8_t>(lam0 ^ 1u)
    };
    const uint8_t exp_h1[5] = {
        1u, lam1, static_cast<uint8_t>(lam1 ^ 1u), static_cast<uint8_t>(lam1 ^ 1u), lam1
    };
    for (uint32_t p = 0u; p < 5u; ++p) {
        if (R[1][2u * p] != R[0][2u * p + 1u] || R[1][2u * p + 1u] != R[0][2u * p]) return false;
        if (static_cast<uint8_t>(R[0][2u * p] ^ R[0][2u * p + 1u]) != exp_h0[p]) return false;
        if (R[3][2u * p] != R[2][2u * p + 1u] || R[3][2u * p + 1u] != R[2][2u * p]) return false;
        if (static_cast<uint8_t>(R[2][2u * p] ^ R[2][2u * p + 1u]) != exp_h1[p]) return false;
    }

    uint8_t coeff14[14];
    for (uint32_t p = 0u; p < 5u; ++p) {
        coeff14[p]      = R[0][2u * p];
        coeff14[6u + p] = R[2][2u * p];
    }
    coeff14[5]  = lam0;
    coeff14[11] = lam1;
    coeff14[12] = plan->a0_6;
    coeff14[13] = plan->inv_a0_6;
    for (uint32_t i = 0u; i < 14u; ++i) {
        pp->kmat[i] = lynx_internal::kGf8Tables.mul_mat_11d[coeff14[i]];
    }

    auto wire_slot = [&](uint32_t m, uint32_t z) noexcept -> uint16_t {
        const uint32_t eh = static_cast<uint32_t>(m_to_ext[m]);
        return static_cast<uint16_t>(eh * 16u + static_cast<uint32_t>(plan->l2p[m][z]));
    };

    for (uint32_t si = 0u; si < 8u; ++si) {
        for (uint32_t k = 0u; k < 10u; ++k) {
            pp->src_slot[si][k]  = 0xFFFFu;
            pp->mate_slot[si][k] = 0xFFFFu;
        }
    }

    for (uint32_t td = 0u; td < 2u; ++td) {
        const uint32_t u_ret = (td == 0u) ? j0 : j1;
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t si = td * 4u + q;
            const uint32_t qf = j0 ^ v[q];
            const uint32_t z  = plane_z(u_ret, qf);

            if (td == 0u) {
                pp->src_slot[si][0]    = wire_slot(FH[0], plane_z(j0, qf));
                pp->src_slot[si][1]    = wire_slot(FH[1], plane_z(j0, qf));
                pp->mate_slot[si][1]   = wire_slot(FH[0], plane_z(j1, qf));
                pp->carry_panel[si][1] = static_cast<uint8_t>(12u + q);
            } else {
                pp->src_slot[si][0]    = static_cast<uint16_t>(256u + 12u + q);
                pp->src_slot[si][1]    = wire_slot(FH[1], plane_z(j1, qf));
            }

            for (uint32_t fg = 0u; fg < 2u; ++fg) {
                const uint32_t k_base = 2u + fg * 4u;
                const uint32_t p_base = fg * 6u;
                for (uint32_t idx = 0u; idx < 4u; ++idx) {
                    const uint32_t col   = k_base + idx;
                    const uint32_t m_idx = FH[col];
                    const uint32_t m_q   = FH[k_base + q];
                    const uint32_t q_idx = j0 ^ v[idx];
                    if (idx < q) {
                        pp->src_slot[si][col] = static_cast<uint16_t>(
                            256u + p_base + pair10_foreign_panel(idx, q));
                    } else if (idx == q) {
                        pp->src_slot[si][col] = wire_slot(m_idx, z);
                    } else {
                        pp->src_slot[si][col]    = wire_slot(m_idx, plane_z(u_ret, qf));
                        pp->mate_slot[si][col]   = wire_slot(m_q,   plane_z(u_ret, q_idx));
                        pp->carry_panel[si][col] = static_cast<uint8_t>(
                            p_base + pair10_foreign_panel(q, idx));
                    }
                }
            }

            pp->sib_slot[si][0] = wire_slot(H[2], z);
            pp->sib_slot[si][1] = wire_slot(H[3], z);
            pp->cross_panel[si] = static_cast<uint8_t>(16u + q);

            const uint8_t wh_f0  = (f0 == ma) ? 0u : 1u;
            const uint8_t wh_f1  = (f1 == ma) ? 0u : 1u;
            const uint8_t wh_cur = (td == 0u) ? wh_f0 : wh_f1;
            const uint32_t m_cur = (td == 0u) ? f0 : f1;

            pp->dst_which[si][0] = wh_cur;
            pp->dst_pslot[si][0] = plan->l2p[m_cur][z];
            pp->dst_which[si][1] = wh_cur;
            pp->dst_pslot[si][1] = plan->l2p[m_cur][plane_z(j0 ^ e, qf)];
            pp->dst_which[si][2] = wh_cur;
            pp->dst_pslot[si][2] = plan->l2p[m_cur][plane_z(j0 ^ e ^ d, qf)];

            if (td == 1u) {
                pp->dst_which[si][3] = wh_f0;
                pp->dst_pslot[si][3] = plan->l2p[f0][plane_z(j1, qf)];
                pp->dst_which[si][4] = wh_f1;
                pp->dst_pslot[si][4] = plan->l2p[f1][plane_z(j0, qf)];
            }
        }
    }
    return true;
}

bool optimize_shared16_rep2_dag(
    SharedRep2Plan*       rp,
    SharedRep2BuildLocals* loc,
    uint32_t              raw_cnt,
    uint32_t              k0) noexcept {
    if (raw_cnt > 384u) return false;

    for (uint32_t i = 0u; i < 2048u; ++i) loc->slot_needed[i] = false;
    for (uint32_t i = 0u; i < 384u; ++i) loc->keep[i] = false;
    for (uint16_t s = kClayR6Rep2SlotOut1Base; s < kClayR6Rep2SlotOut2Base + 16u; ++s) {
        loc->slot_needed[s] = true;
    }

    for (int32_t si = static_cast<int32_t>(raw_cnt) - 1; si >= 0; --si) {
        ClayR6Rep2DagStep& st = loc->raw_steps[si];
        bool produces_needed = false;

        if (st.op == CLAY_R6_PSTEP_COUPLE_U2C ||
            st.op == CLAY_R6_PSTEP_COUPLE_C2U ||
            st.op == CLAY_R6_PSTEP_PEEL_CROSS) {
            const bool na = (st.out_a != kClayR6Rep2SlotNone && loc->slot_needed[st.out_a]);
            const bool nb = (st.out_b != kClayR6Rep2SlotNone && loc->slot_needed[st.out_b]);
            if (na || nb) {
                produces_needed = true;
                if (st.op == CLAY_R6_PSTEP_COUPLE_U2C || st.op == CLAY_R6_PSTEP_COUPLE_C2U) {
                    if (!na && nb) {
                        const uint16_t tmp_in = st.in_a;
                        st.in_a  = st.in_b;
                        st.in_b  = tmp_in;
                        st.out_a = st.out_b;
                        st.out_b = kClayR6Rep2SlotNone;
                    } else if (na && !nb) {
                        st.out_b = kClayR6Rep2SlotNone;
                    }
                } else if (na && !nb) {
                    st.out_b = kClayR6Rep2SlotNone;
                }
            }
        } else if (st.op == CLAY_R6_PSTEP_PEEL_OFFDIAG) {
            if (st.out_a != kClayR6Rep2SlotNone && loc->slot_needed[st.out_a]) {
                produces_needed = true;
            } else if (st.out_a >= kClayR6Rep2SlotTempBase && st.out_a < kClayR6Rep2SlotOut1Base) {
                st.out_a = kClayR6Rep2SlotNone;
            }
        } else if (st.op == CLAY_R6_PSTEP_E2_2X4) {
            if ((st.out_a != kClayR6Rep2SlotNone && loc->slot_needed[st.out_a]) ||
                (st.out_b != kClayR6Rep2SlotNone && loc->slot_needed[st.out_b])) {
                produces_needed = true;
            }
        } else if (st.op == CLAY_R6_PSTEP_PLANE_MDS) {
            if (st.use_xorsym != 0u) {
                uint8_t new_mask = 0u;
                for (uint32_t rpi = 0u; rpi < 3u; ++rpi) {
                    if (((st.xs_mask >> rpi) & 1u) == 0u) continue;
                    const uint16_t o0 = st.xs_pair_out[2u * rpi];
                    const uint16_t o1 = st.xs_pair_out[2u * rpi + 1u];
                    if ((o0 != kClayR6Rep2SlotNone && loc->slot_needed[o0]) ||
                        (o1 != kClayR6Rep2SlotNone && loc->slot_needed[o1])) {
                        new_mask = static_cast<uint8_t>(new_mask | static_cast<uint8_t>(1u << rpi));
                        produces_needed = true;
                    }
                }
                st.xs_mask = new_mask;
            } else {
                for (uint32_t r = 0u; r < st.nrows; ++r) {
                    if (st.mds_out[r] != kClayR6Rep2SlotNone && loc->slot_needed[st.mds_out[r]]) {
                        produces_needed = true;
                    }
                }
            }
        }

        if (!produces_needed) continue;
        loc->keep[si] = true;
        auto mark_in = [&](uint16_t sl) noexcept {
            if (sl != kClayR6Rep2SlotNone && sl < 2048u) loc->slot_needed[sl] = true;
        };
        if (st.op <= CLAY_R6_PSTEP_PEEL_CROSS) {
            mark_in(st.in_a);
            mark_in(st.in_b);
        } else if (st.op == CLAY_R6_PSTEP_E2_2X4) {
            for (uint32_t c = 0u; c < 4u; ++c) mark_in(st.mds_in[c]);
        } else if (st.op == CLAY_R6_PSTEP_PLANE_MDS) {
            const uint32_t nc = (st.ncols > 0u) ? static_cast<uint32_t>(st.ncols) : k0;
            for (uint32_t c = 0u; c < nc; ++c) mark_in(st.mds_in[c]);
        }
    }

    uint32_t kept_cnt = 0u;
    for (uint32_t si = 0u; si < raw_cnt; ++si) {
        if (loc->keep[si]) {
            loc->raw_steps[kept_cnt++] = loc->raw_steps[si];
        }
    }

    /* Step A: Mirror any external output slot that is later read back into an L1D temp slot! */
    bool ext_is_read[32]{};
    auto check_ext_read = [&](uint16_t sl) noexcept {
        if (sl >= kClayR6Rep2SlotOut1Base && sl < kClayR6Rep2SlotOut2Base + 16u) {
            ext_is_read[sl - kClayR6Rep2SlotOut1Base] = true;
        }
    };
    for (uint32_t si = 0u; si < kept_cnt; ++si) {
        const ClayR6Rep2DagStep& st = loc->raw_steps[si];
        if (st.op <= CLAY_R6_PSTEP_PEEL_CROSS || st.op == CLAY_R6_PSTEP_EXT_COPY) {
            check_ext_read(st.in_a);
            check_ext_read(st.in_b);
        } else if (st.op == CLAY_R6_PSTEP_E2_2X4) {
            for (uint32_t c = 0u; c < 4u; ++c) check_ext_read(st.mds_in[c]);
        } else if (st.op == CLAY_R6_PSTEP_PLANE_MDS) {
            const uint32_t nc = (st.ncols > 0u) ? static_cast<uint32_t>(st.ncols) : k0;
            for (uint32_t c = 0u; c < nc; ++c) check_ext_read(st.mds_in[c]);
        }
    }

    uint16_t ext_mirror[32];
    for (uint32_t e = 0u; e < 32u; ++e) {
        if (ext_is_read[e]) {
            if (rp->num_temps >= 1024u) return false;
            ext_mirror[e] = static_cast<uint16_t>(kClayR6Rep2SlotTempBase + (rp->num_temps++));
        } else {
            ext_mirror[e] = kClayR6Rep2SlotNone;
        }
    }

    uint32_t exp_cnt = 0u;
    for (uint32_t si = 0u; si < kept_cnt; ++si) {
        ClayR6Rep2DagStep st = loc->raw_steps[si];
        auto sub_in = [&](uint16_t& sl) noexcept {
            if (sl >= kClayR6Rep2SlotOut1Base && sl < kClayR6Rep2SlotOut2Base + 16u) {
                const uint16_t mir = ext_mirror[sl - kClayR6Rep2SlotOut1Base];
                if (mir != kClayR6Rep2SlotNone) sl = mir;
            }
        };
        if (st.op <= CLAY_R6_PSTEP_PEEL_CROSS) {
            sub_in(st.in_a);
            sub_in(st.in_b);
        } else if (st.op == CLAY_R6_PSTEP_E2_2X4) {
            for (uint32_t c = 0u; c < 4u; ++c) sub_in(st.mds_in[c]);
        } else if (st.op == CLAY_R6_PSTEP_PLANE_MDS) {
            const uint32_t nc = (st.ncols > 0u) ? static_cast<uint32_t>(st.ncols) : k0;
            for (uint32_t c = 0u; c < nc; ++c) sub_in(st.mds_in[c]);
        }

        uint16_t pending_ext[6];
        uint16_t pending_tmp[6];
        uint32_t pend_n = 0u;
        auto sub_out = [&](uint16_t& sl) noexcept {
            if (sl >= kClayR6Rep2SlotOut1Base && sl < kClayR6Rep2SlotOut2Base + 16u) {
                const uint16_t mir = ext_mirror[sl - kClayR6Rep2SlotOut1Base];
                if (mir != kClayR6Rep2SlotNone) {
                    pending_ext[pend_n] = sl;
                    pending_tmp[pend_n] = mir;
                    sl = mir;
                    ++pend_n;
                }
            }
        };
        if (st.op <= CLAY_R6_PSTEP_PEEL_CROSS || st.op == CLAY_R6_PSTEP_E2_2X4) {
            sub_out(st.out_a);
            sub_out(st.out_b);
        } else if (st.op == CLAY_R6_PSTEP_PLANE_MDS) {
            if (st.use_xorsym != 0u) {
                for (uint32_t i = 0u; i < 6u; ++i) sub_out(st.xs_pair_out[i]);
            } else {
                for (uint32_t r = 0u; r < st.nrows; ++r) sub_out(st.mds_out[r]);
            }
        }
        if (exp_cnt + 1u + pend_n > 384u) return false;
        loc->expanded[exp_cnt++] = st;
        for (uint32_t pi = 0u; pi < pend_n; ++pi) {
            ClayR6Rep2DagStep cp_st{};
            cp_st.op    = CLAY_R6_PSTEP_EXT_COPY;
            cp_st.in_a  = pending_tmp[pi];
            cp_st.out_a = pending_ext[pi];
            cp_st.in_b  = kClayR6Rep2SlotNone;
            cp_st.out_b = kClayR6Rep2SlotNone;
            loc->expanded[exp_cnt++] = cp_st;
        }
    }

    /* Step B: Demand-driven topological schedule (Lazy-U2C + Eager-Peel/Copy)! */
    for (uint32_t i = 0u; i < 2048u; ++i) loc->def_step[i] = -1;
    auto reg_def = [&](uint16_t sl, int32_t idx) noexcept {
        if (sl != kClayR6Rep2SlotNone && sl >= kClayR6Rep2SlotTempBase && sl < kClayR6Rep2SlotZero) {
            loc->def_step[sl] = idx;
        }
    };
    for (uint32_t si = 0u; si < exp_cnt; ++si) {
        const ClayR6Rep2DagStep& st = loc->expanded[si];
        if (st.op <= CLAY_R6_PSTEP_PEEL_CROSS ||
            st.op == CLAY_R6_PSTEP_E2_2X4 ||
            st.op == CLAY_R6_PSTEP_EXT_COPY) {
            reg_def(st.out_a, static_cast<int32_t>(si));
            reg_def(st.out_b, static_cast<int32_t>(si));
        } else if (st.op == CLAY_R6_PSTEP_PLANE_MDS) {
            if (st.use_xorsym != 0u) {
                for (uint32_t rpi = 0u; rpi < 3u; ++rpi) {
                    if (((st.xs_mask >> rpi) & 1u) == 0u) continue;
                    reg_def(st.xs_pair_out[2u * rpi],      static_cast<int32_t>(si));
                    reg_def(st.xs_pair_out[2u * rpi + 1u], static_cast<int32_t>(si));
                }
            } else {
                for (uint32_t r = 0u; r < st.nrows; ++r) {
                    reg_def(st.mds_out[r], static_cast<int32_t>(si));
                }
            }
        }
        loc->emitted[si] = false;
    }

    uint32_t sched_cnt = 0u;
    auto gather_deps = [&](uint32_t si, uint32_t deps[24]) noexcept -> uint32_t {
        uint32_t dn = 0u;
        auto add_d = [&](uint16_t sl) noexcept {
            if (sl != kClayR6Rep2SlotNone && sl < 2048u && loc->def_step[sl] >= 0) {
                const uint32_t d_idx = static_cast<uint32_t>(loc->def_step[sl]);
                if (!loc->emitted[d_idx]) {
                    deps[dn++] = d_idx;
                }
            }
        };
        const ClayR6Rep2DagStep& st = loc->expanded[si];
        if (st.op <= CLAY_R6_PSTEP_PEEL_CROSS || st.op == CLAY_R6_PSTEP_EXT_COPY) {
            add_d(st.in_a);
            add_d(st.in_b);
        } else if (st.op == CLAY_R6_PSTEP_E2_2X4) {
            for (uint32_t c = 0u; c < 4u; ++c) add_d(st.mds_in[c]);
        } else if (st.op == CLAY_R6_PSTEP_PLANE_MDS) {
            const uint32_t nc = (st.ncols > 0u) ? static_cast<uint32_t>(st.ncols) : k0;
            for (uint32_t c = 0u; c < nc; ++c) add_d(st.mds_in[c]);
        }
        return dn;
    };

    auto drain_eager = [&]() noexcept {
        bool prog = true;
        while (prog) {
            prog = false;
            for (uint32_t pi = 0u; pi < exp_cnt; ++pi) {
                if (loc->emitted[pi]) continue;
                const uint8_t op = loc->expanded[pi].op;
                if (op == CLAY_R6_PSTEP_EXT_COPY ||
                    op == CLAY_R6_PSTEP_COUPLE_C2U ||
                    op == CLAY_R6_PSTEP_PEEL_OFFDIAG ||
                    op == CLAY_R6_PSTEP_PEEL_CROSS ||
                    (op == CLAY_R6_PSTEP_PLANE_MDS &&
                     loc->expanded[pi].use_xorsym == 0u &&
                     loc->expanded[pi].nrows == 1u &&
                     loc->expanded[pi].ncols == 1u)) {
                    uint32_t deps[24];
                    if (gather_deps(pi, deps) == 0u) {
                        loc->emitted[pi] = true;
                        loc->sched[sched_cnt++] = loc->expanded[pi];
                        prog = true;
                    }
                }
            }
        }
    };

    bool dfs_overflow = false;
    auto emit_with_deps = [&](uint32_t root) noexcept {
        if (loc->emitted[root] || dfs_overflow) return;
        uint32_t sp = 0u;
        loc->dfs_stk[sp++] = root;
        while (sp > 0u) {
            const uint32_t cur = loc->dfs_stk[sp - 1u];
            if (loc->emitted[cur]) {
                --sp;
                continue;
            }
            uint32_t deps[24];
            const uint32_t dn = gather_deps(cur, deps);
            if (dn == 0u) {
                if (sched_cnt >= kMaxRep2DagSteps) {
                    dfs_overflow = true;
                    return;
                }
                loc->emitted[cur] = true;
                loc->sched[sched_cnt++] = loc->expanded[cur];
                --sp;
                drain_eager();
            } else {
                for (int32_t di = static_cast<int32_t>(dn) - 1; di >= 0; --di) {
                    if (sp >= 384u) {
                        dfs_overflow = true;
                        return;
                    }
                    loc->dfs_stk[sp++] = deps[di];
                }
            }
        }
    };

    for (uint32_t si = 0u; si < exp_cnt; ++si) {
        if (loc->emitted[si]) continue;
        const ClayR6Rep2DagStep& st = loc->expanded[si];
        const bool is_temp_u2c =
            (st.op == CLAY_R6_PSTEP_COUPLE_U2C) &&
            !(st.out_a >= kClayR6Rep2SlotOut1Base && st.out_a < kClayR6Rep2SlotOut2Base + 16u) &&
            !(st.out_b >= kClayR6Rep2SlotOut1Base && st.out_b < kClayR6Rep2SlotOut2Base + 16u);
        if (is_temp_u2c) continue;
        emit_with_deps(si);
    }
    for (uint32_t si = 0u; si < exp_cnt; ++si) {
        if (!loc->emitted[si]) emit_with_deps(si);
    }
    if (dfs_overflow || sched_cnt > kMaxRep2DagSteps) return false;

    for (uint32_t si = 0u; si < sched_cnt; ++si) {
        rp->steps[si] = loc->sched[si];
    }
    rp->num_steps = sched_cnt;

    /* Step C: Linear-scan liveness compaction of temp strip slots! */
    for (uint32_t t = 0u; t < 1024u; ++t) {
        loc->first_def[t] = -1;
        loc->last_use[t]  = -1;
        loc->phys_end[t]  = -1;
        loc->remap[t]     = 0u;
    }
    bool zero_used = false;
    auto touch_def = [&](uint16_t sl, int32_t step_idx) noexcept {
        if (sl >= kClayR6Rep2SlotTempBase && sl < kClayR6Rep2SlotOut1Base) {
            const uint32_t t = static_cast<uint32_t>(sl - kClayR6Rep2SlotTempBase);
            if (loc->first_def[t] < 0) loc->first_def[t] = step_idx;
            if (step_idx > loc->last_use[t]) loc->last_use[t] = step_idx;
        }
    };
    auto touch_use = [&](uint16_t sl, int32_t step_idx) noexcept {
        if (sl == kClayR6Rep2SlotZero) zero_used = true;
        if (sl >= kClayR6Rep2SlotTempBase && sl < kClayR6Rep2SlotOut1Base) {
            const uint32_t t = static_cast<uint32_t>(sl - kClayR6Rep2SlotTempBase);
            if (step_idx > loc->last_use[t]) loc->last_use[t] = step_idx;
        }
    };

    for (uint32_t si = 0u; si < rp->num_steps; ++si) {
        const ClayR6Rep2DagStep& st = rp->steps[si];
        const int32_t s_i = static_cast<int32_t>(si);
        if (st.op <= CLAY_R6_PSTEP_PEEL_CROSS || st.op == CLAY_R6_PSTEP_EXT_COPY) {
            touch_use(st.in_a, s_i);
            touch_use(st.in_b, s_i);
            touch_def(st.out_a, s_i);
            touch_def(st.out_b, s_i);
        } else if (st.op == CLAY_R6_PSTEP_E2_2X4) {
            for (uint32_t c = 0u; c < 4u; ++c) touch_use(st.mds_in[c], s_i);
            touch_def(st.out_a, s_i);
            touch_def(st.out_b, s_i);
        } else if (st.op == CLAY_R6_PSTEP_PLANE_MDS) {
            const uint32_t nc = (st.ncols > 0u) ? static_cast<uint32_t>(st.ncols) : k0;
            for (uint32_t c = 0u; c < nc; ++c) touch_use(st.mds_in[c], s_i);
            if (st.use_xorsym != 0u) {
                for (uint32_t rpi = 0u; rpi < 3u; ++rpi) {
                    if (((st.xs_mask >> rpi) & 1u) == 0u) continue;
                    touch_def(st.xs_pair_out[2u * rpi],      s_i);
                    touch_def(st.xs_pair_out[2u * rpi + 1u], s_i);
                }
            } else {
                for (uint32_t r = 0u; r < st.nrows; ++r) touch_def(st.mds_out[r], s_i);
            }
        }
    }

    uint32_t max_phys = 0u;
    for (uint32_t si = 0u; si < rp->num_steps; ++si) {
        const int32_t s_i = static_cast<int32_t>(si);
        for (uint32_t t = 0u; t < rp->num_temps; ++t) {
            if (loc->first_def[t] == s_i) {
                uint32_t p = 0u;
                while (p < max_phys && loc->phys_end[p] >= s_i) ++p;
                if (p == max_phys) ++max_phys;
                loc->phys_end[p] = loc->last_use[t];
                loc->remap[t] = static_cast<uint16_t>(kClayR6Rep2SlotTempBase + p);
            }
        }
    }
    if (max_phys > (kSharedRep2PoolBytes / 2048u)) return false;

    auto map_slot = [&](uint16_t& sl) noexcept {
        if (sl >= kClayR6Rep2SlotTempBase && sl < kClayR6Rep2SlotOut1Base) {
            sl = loc->remap[sl - kClayR6Rep2SlotTempBase];
        }
    };
    for (uint32_t si = 0u; si < rp->num_steps; ++si) {
        ClayR6Rep2DagStep& st = rp->steps[si];
        map_slot(st.in_a);
        map_slot(st.in_b);
        map_slot(st.out_a);
        map_slot(st.out_b);
        const uint32_t nc = (st.ncols > 0u) ? static_cast<uint32_t>(st.ncols) : k0;
        if (st.op == CLAY_R6_PSTEP_PLANE_MDS || st.op == CLAY_R6_PSTEP_E2_2X4) {
            const uint32_t lim = (st.op == CLAY_R6_PSTEP_E2_2X4) ? 4u : nc;
            for (uint32_t c = 0u; c < lim; ++c) map_slot(st.mds_in[c]);
        }
        if (st.op == CLAY_R6_PSTEP_PLANE_MDS) {
            if (st.use_xorsym != 0u) {
                for (uint32_t i = 0u; i < 6u; ++i) map_slot(st.xs_pair_out[i]);
            } else {
                for (uint32_t r = 0u; r < st.nrows; ++r) map_slot(st.mds_out[r]);
            }
        }
    }

    rp->num_temps      = max_phys;
    rp->uses_zero_slot = zero_used;
    return true;
}

bool build_shared16_rep2_plan(
    const ClayR6EnginePlan* plan,
    uint32_t                in_ext_f1,
    uint32_t                in_ext_f2,
    bool                    force_full,
    SharedRep2Plan*         rp,
    Arena&                  arena) noexcept {
    std::memset(rp, 0, sizeof(*rp));
    rp->ext_f1 = (in_ext_f1 < in_ext_f2) ? in_ext_f1 : in_ext_f2;
    rp->ext_f2 = (in_ext_f1 < in_ext_f2) ? in_ext_f2 : in_ext_f1;
    rp->mf1    = clay_r6_external_to_mother(plan, rp->ext_f1);
    rp->mf2    = clay_r6_external_to_mother(plan, rp->ext_f2);

    const std::size_t saved_off = arena.off;
    auto* loc = static_cast<SharedRep2BuildLocals*>(arena_alloc_zero(arena, sizeof(SharedRep2BuildLocals)));
    if (loc == nullptr) return false;

    int32_t m_to_ext[24];
    build_mother_to_ext_map(plan, m_to_ext);

    const uint32_t g1 = rp->mf1 / 4u, j1 = rp->mf1 & 3u, ax1 = g1 & 1u;
    const uint32_t g2 = rp->mf2 / 4u, j2 = rp->mf2 & 3u, ax2 = g2 & 1u;

    /* 1. Compute byte-for-byte identical req_ext slice I/O schedule! */
    if (!force_full && !(ax1 == ax2 && g1 != g2 && j1 == j2)) {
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

        for (uint32_t mh = 0u; mh < plan->n_mother; ++mh) {
            if (mh == rp->mf1 || mh == rp->mf2 || m_to_ext[mh] < 0) continue;
            const uint32_t eh = static_cast<uint32_t>(m_to_ext[mh]);
            for (uint32_t z = 0u; z < 16u; ++z) {
                if (req_m[mh][z] != 0u) {
                    rp->req_ext[eh][z] = 1u;
                }
            }
        }
        rp->is_partial_io = true;
    } else {
        /* Exact same k surviving helpers as dec6_fb (first k external survivors)! */
        uint32_t kept_ext = 0u;
        for (uint32_t eh = 0u; eh < plan->n && kept_ext < plan->k; ++eh) {
            if (eh == rp->ext_f1 || eh == rp->ext_f2) continue;
            std::memset(rp->req_ext[eh], 1u, 16u);
            ++kept_ext;
        }
        rp->is_partial_io = false;
    }

    if (force_full) {
        arena.off = saved_off;
        return true;
    }

    /* 2. Build fused 272-GFNI Pair10 descriptor when k == 10 Class A (same-group)! */
    rp->has_pair10 = try_build_shared16_pair10_plan(plan, rp->mf1, rp->mf2, m_to_ext, &rp->pair10);

    /* 3. Build universal factored coupled-plane + quartet-projected 2x4 E_2 DAG! */
    const uint32_t k0 = plan->k0_mother;
    for (uint32_t m = 0u; m < 24u; ++m) {
        for (uint32_t z = 0u; z < 16u; ++z) {
            loc->slotU[m][z] = kClayR6Rep2SlotNone;
            loc->slotC[m][z] = kClayR6Rep2SlotNone;
            loc->knU[m][z]   = false;
            loc->knC[m][z]   = false;
        }
    }

    uint32_t rd_cnt = 0u;
    for (uint32_t m = 0u; m < plan->n_mother; ++m) {
        if (m == rp->mf1 || m == rp->mf2) {
            const uint16_t base_s = (m == rp->mf1) ? kClayR6Rep2SlotOut1Base : kClayR6Rep2SlotOut2Base;
            for (uint32_t z = 0u; z < 16u; ++z) {
                loc->slotU[m][z] = static_cast<uint16_t>(base_s + static_cast<uint16_t>(plan->l2p[m][z]));
            }
            continue;
        }
        const int32_t ext = m_to_ext[m];
        if (ext < 0) {
            /* Punctured mother node: U_{m, z} == 0, while C_{m, z} couples with any live partner! */
            for (uint32_t z = 0u; z < 16u; ++z) {
                loc->slotU[m][z] = kClayR6Rep2SlotZero;
                loc->knU[m][z]   = true;
            }
            continue;
        }
        const uint32_t eh = static_cast<uint32_t>(ext);
        for (uint32_t z = 0u; z < 16u; ++z) {
            if (rp->req_ext[eh][z] != 0u) {
                if (rd_cnt >= kMaxRep2ReadPlanes) {
                    arena.off = saved_off;
                    return false;
                }
                const uint16_t sid = static_cast<uint16_t>(rd_cnt);
                rp->read_planes[rd_cnt++] = {
                    static_cast<uint8_t>(eh),
                    static_cast<uint8_t>(m),
                    static_cast<uint8_t>(z),
                    plan->l2p[m][z]
                };
                loc->slotU[m][z] = sid;
                loc->knU[m][z]   = true;
            }
        }
    }
    rp->num_read_planes = rd_cnt;

    auto alloc_temp = [&]() noexcept -> uint16_t {
        if (rp->num_temps >= 1000u) return kClayR6Rep2SlotNone;
        return static_cast<uint16_t>(kClayR6Rep2SlotTempBase + (rp->num_temps++));
    };

    uint32_t raw_cnt   = 0u;
    uint32_t coeff_off = 0u;
    bool progress = true;
    while (progress) {
        progress = false;
        for (uint32_t m = 0u; m < plan->n_mother; ++m) {
            const uint32_t g  = m / 4u;
            const uint32_t j  = m & 3u;
            const uint32_t st = ((g & 1u) != 0u) ? 4u : 1u;
            for (uint32_t z = 0u; z < 16u; ++z) {
                const uint32_t t = (z / st) & 3u;
                if (j == t) {
                    if (loc->knU[m][z] && !loc->knC[m][z]) {
                        loc->slotC[m][z] = loc->slotU[m][z];
                        loc->knC[m][z]   = true;
                        progress = true;
                    } else if (loc->knC[m][z] && !loc->knU[m][z]) {
                        if (loc->slotU[m][z] >= kClayR6Rep2SlotOut1Base &&
                            loc->slotU[m][z] < kClayR6Rep2SlotOut2Base + 16u &&
                            loc->slotC[m][z] != loc->slotU[m][z]) {
                            if (raw_cnt >= 384u || coeff_off + 1u > kMaxRep2CoeffPool) {
                                arena.off = saved_off;
                                return false;
                            }
                            ClayR6Rep2DagStep& stp = loc->raw_steps[raw_cnt++];
                            std::memset(&stp, 0, sizeof(stp));
                            stp.op        = CLAY_R6_PSTEP_PLANE_MDS;
                            stp.nrows     = 1u;
                            stp.ncols     = 1u;
                            stp.mds_in[0] = loc->slotC[m][z];
                            stp.mds_out[0]= loc->slotU[m][z];
                            stp.mat_off   = coeff_off;
                            rp->mds_coeff_pool[coeff_off++] = 1u;
                        }
                        loc->knU[m][z] = true;
                        progress = true;
                    }
                } else if (j > t) {
                    const uint32_t p  = 4u * g + t;
                    const uint32_t zp = z + (j - t) * st;
                    if (loc->knU[m][z] && loc->knU[p][zp] && (!loc->knC[m][z] || !loc->knC[p][zp])) {
                        if (loc->slotU[m][z] == kClayR6Rep2SlotZero &&
                            loc->slotU[p][zp] == kClayR6Rep2SlotZero) {
                            loc->slotC[m][z]  = kClayR6Rep2SlotZero;
                            loc->slotC[p][zp] = kClayR6Rep2SlotZero;
                        } else {
                            if (loc->slotC[m][z] == kClayR6Rep2SlotNone)  loc->slotC[m][z]  = alloc_temp();
                            if (loc->slotC[p][zp] == kClayR6Rep2SlotNone) loc->slotC[p][zp] = alloc_temp();
                            if (raw_cnt >= 384u ||
                                loc->slotC[m][z] == kClayR6Rep2SlotNone ||
                                loc->slotC[p][zp] == kClayR6Rep2SlotNone) {
                                arena.off = saved_off;
                                return false;
                            }
                            ClayR6Rep2DagStep& stp = loc->raw_steps[raw_cnt++];
                            std::memset(&stp, 0, sizeof(stp));
                            stp.op    = CLAY_R6_PSTEP_COUPLE_U2C;
                            stp.in_a  = loc->slotU[m][z];
                            stp.in_b  = loc->slotU[p][zp];
                            stp.out_a = loc->slotC[m][z];
                            stp.out_b = loc->slotC[p][zp];
                        }
                        loc->knC[m][z]  = true;
                        loc->knC[p][zp] = true;
                        progress = true;
                    } else if (loc->knC[m][z] && loc->knC[p][zp] && (!loc->knU[m][z] || !loc->knU[p][zp])) {
                        const bool need_a = !loc->knU[m][z] && (m == rp->mf1 || m == rp->mf2);
                        const bool need_b = !loc->knU[p][zp] && (p == rp->mf1 || p == rp->mf2);
                        if (need_a || need_b) {
                            if (raw_cnt >= 384u) {
                                arena.off = saved_off;
                                return false;
                            }
                            ClayR6Rep2DagStep& stp = loc->raw_steps[raw_cnt++];
                            std::memset(&stp, 0, sizeof(stp));
                            stp.op = CLAY_R6_PSTEP_COUPLE_C2U;
                            if (need_a && need_b) {
                                stp.in_a  = loc->slotC[m][z];
                                stp.in_b  = loc->slotC[p][zp];
                                stp.out_a = loc->slotU[m][z];
                                stp.out_b = loc->slotU[p][zp];
                            } else if (need_a) {
                                stp.in_a  = loc->slotC[m][z];
                                stp.in_b  = loc->slotC[p][zp];
                                stp.out_a = loc->slotU[m][z];
                                stp.out_b = kClayR6Rep2SlotNone;
                            } else {
                                stp.in_a  = loc->slotC[p][zp];
                                stp.in_b  = loc->slotC[m][z];
                                stp.out_a = loc->slotU[p][zp];
                                stp.out_b = kClayR6Rep2SlotNone;
                            }
                        }
                        loc->knU[m][z]  = true;
                        loc->knU[p][zp] = true;
                        progress = true;
                    } else if (loc->knC[m][z] && loc->knU[m][z] && !loc->knU[p][zp]) {
                        if (loc->slotU[p][zp] == kClayR6Rep2SlotNone) loc->slotU[p][zp] = alloc_temp();
                        if (raw_cnt >= 384u || loc->slotU[p][zp] == kClayR6Rep2SlotNone) {
                            arena.off = saved_off;
                            return false;
                        }
                        ClayR6Rep2DagStep& stp = loc->raw_steps[raw_cnt++];
                        std::memset(&stp, 0, sizeof(stp));
                        stp.op    = CLAY_R6_PSTEP_PEEL_OFFDIAG;
                        stp.in_a  = loc->slotC[m][z];
                        stp.in_b  = loc->slotU[m][z];
                        stp.out_a = loc->slotU[p][zp];
                        stp.out_b = kClayR6Rep2SlotNone;
                        loc->knU[p][zp] = true;
                        progress = true;
                    } else if (loc->knC[p][zp] && loc->knU[p][zp] && !loc->knU[m][z]) {
                        if (loc->slotU[m][z] == kClayR6Rep2SlotNone) loc->slotU[m][z] = alloc_temp();
                        if (raw_cnt >= 384u || loc->slotU[m][z] == kClayR6Rep2SlotNone) {
                            arena.off = saved_off;
                            return false;
                        }
                        ClayR6Rep2DagStep& stp = loc->raw_steps[raw_cnt++];
                        std::memset(&stp, 0, sizeof(stp));
                        stp.op    = CLAY_R6_PSTEP_PEEL_OFFDIAG;
                        stp.in_a  = loc->slotC[p][zp];
                        stp.in_b  = loc->slotU[p][zp];
                        stp.out_a = loc->slotU[m][z];
                        stp.out_b = kClayR6Rep2SlotNone;
                        loc->knU[m][z] = true;
                        progress = true;
                    } else if (loc->knU[m][z] && loc->knC[p][zp] && (!loc->knU[p][zp] || !loc->knC[m][z])) {
                        if (loc->slotU[p][zp] == kClayR6Rep2SlotNone) loc->slotU[p][zp] = alloc_temp();
                        if (loc->slotC[m][z] == kClayR6Rep2SlotNone)  loc->slotC[m][z]  = alloc_temp();
                        if (raw_cnt >= 384u ||
                            loc->slotU[p][zp] == kClayR6Rep2SlotNone ||
                            loc->slotC[m][z] == kClayR6Rep2SlotNone) {
                            arena.off = saved_off;
                            return false;
                        }
                        ClayR6Rep2DagStep& stp = loc->raw_steps[raw_cnt++];
                        std::memset(&stp, 0, sizeof(stp));
                        stp.op    = CLAY_R6_PSTEP_PEEL_CROSS;
                        stp.in_a  = loc->slotU[m][z];
                        stp.in_b  = loc->slotC[p][zp];
                        stp.out_a = loc->slotU[p][zp];
                        stp.out_b = loc->slotC[m][z];
                        loc->knU[p][zp] = true;
                        loc->knC[m][z]  = true;
                        progress = true;
                    } else if (loc->knU[p][zp] && loc->knC[m][z] && (!loc->knU[m][z] || !loc->knC[p][zp])) {
                        if (loc->slotU[m][z] == kClayR6Rep2SlotNone)  loc->slotU[m][z]  = alloc_temp();
                        if (loc->slotC[p][zp] == kClayR6Rep2SlotNone) loc->slotC[p][zp] = alloc_temp();
                        if (raw_cnt >= 384u ||
                            loc->slotU[m][z] == kClayR6Rep2SlotNone ||
                            loc->slotC[p][zp] == kClayR6Rep2SlotNone) {
                            arena.off = saved_off;
                            return false;
                        }
                        ClayR6Rep2DagStep& stp = loc->raw_steps[raw_cnt++];
                        std::memset(&stp, 0, sizeof(stp));
                        stp.op    = CLAY_R6_PSTEP_PEEL_CROSS;
                        stp.in_a  = loc->slotU[p][zp];
                        stp.in_b  = loc->slotC[m][z];
                        stp.out_a = loc->slotU[m][z];
                        stp.out_b = loc->slotC[p][zp];
                        loc->knU[m][z]  = true;
                        loc->knC[p][zp] = true;
                        progress = true;
                    }
                }
            }
        }
        if (progress) continue;

        bool all_done = true;
        for (uint32_t z = 0u; z < 16u; ++z) {
            if (!loc->knU[rp->mf1][z] || !loc->knU[rp->mf2][z]) {
                all_done = false;
                break;
            }
        }
        if (all_done) {
            const bool opt_ok = optimize_shared16_rep2_dag(rp, loc, raw_cnt, k0);
            arena.off = saved_off;
            if (!opt_ok) return false;
            rp->dag_ready = true;
            return true;
        }

        /* Pure-GF(2^8) plane MDS solve whenever 1 <= uc <= 6! */
        bool did_plane = false;
        for (uint32_t z = 0u; z < 16u; ++z) {
            uint32_t unkn_list[24], kn_list[24];
            uint32_t uc = 0u, kc = 0u;
            for (uint32_t m = 0u; m < plan->n_mother; ++m) {
                if (loc->knC[m][z]) kn_list[kc++] = m;
                else                unkn_list[uc++] = m;
            }
            if (uc == 0u || uc > 6u) continue;

            uint32_t E6[6], FE[18];
            for (uint32_t i = 0u; i < uc; ++i) E6[i] = unkn_list[i];
            const uint32_t pad_need = 6u - uc;
            uint32_t fc = 0u;
            for (uint32_t i = 0u; i < kc; ++i) {
                if (i < pad_need) E6[uc + i] = kn_list[i];
                else              FE[fc++]   = kn_list[i];
            }
            sort_u32_small(E6, 6u);
            sort_u32_small(FE, k0);

            uint8_t VE[36], VEi[36];
            for (uint32_t r = 0u; r < 6u; ++r) {
                for (uint32_t c = 0u; c < 6u; ++c) {
                    VE[r * 6u + c] = mother_h_sys(plan, r, E6[c]);
                }
            }
            if (!invert_matrix_6x6(VE, VEi)) {
                arena.off = saved_off;
                return false;
            }

            uint8_t R_E[6][18]{}, R_E10[6][10]{};
            for (uint32_t row = 0u; row < 6u; ++row) {
                for (uint32_t c = 0u; c < k0; ++c) {
                    uint8_t acc = 0u;
                    const uint32_t col_m = FE[c];
                    for (uint32_t r = 0u; r < 6u; ++r) {
                        acc = static_cast<uint8_t>(acc ^ gf_mul(VEi[row * 6u + r], mother_h_sys(plan, r, col_m)));
                    }
                    R_E[row][c] = acc;
                    if (k0 == 10u) R_E10[row][c] = acc;
                }
            }

            bool row_needed[6]{};
            uint32_t nr = 0u;
            for (uint32_t row = 0u; row < 6u; ++row) {
                const uint32_t m = E6[row];
                if (loc->knC[m][z]) continue;
                const uint32_t g  = m / 4u;
                const uint32_t j  = m & 3u;
                const uint32_t st = ((g & 1u) != 0u) ? 4u : 1u;
                const uint32_t t  = (z / st) & 3u;
                bool useful = false;
                if (j == t) {
                    useful = (m == rp->mf1 || m == rp->mf2);
                } else {
                    const uint32_t p  = 4u * g + t;
                    const uint32_t zp = static_cast<uint32_t>(
                        static_cast<int32_t>(z) +
                        (static_cast<int32_t>(j) - static_cast<int32_t>(t)) * static_cast<int32_t>(st));
                    useful = (m == rp->mf1 || m == rp->mf2 ||
                              p == rp->mf1 || p == rp->mf2 ||
                              loc->knU[m][z] || loc->knU[p][zp]);
                }
                if (useful) {
                    row_needed[row] = true;
                    ++nr;
                }
            }

            if (nr > 0u) {
                if (raw_cnt >= 384u) {
                    arena.off = saved_off;
                    return false;
                }
                ClayR6Rep2DagStep& stp = loc->raw_steps[raw_cnt++];
                std::memset(&stp, 0, sizeof(stp));
                stp.op    = CLAY_R6_PSTEP_PLANE_MDS;
                stp.ncols = static_cast<uint8_t>(k0);
                for (uint32_t c = 0u; c < k0; ++c) {
                    stp.mds_in[c] = loc->slotC[FE[c]][z];
                }

                uint16_t e6_slot[6];
                for (uint32_t row = 0u; row < 6u; ++row) {
                    const uint32_t m  = E6[row];
                    const uint32_t g  = m / 4u;
                    const uint32_t j  = m & 3u;
                    const uint32_t st = ((g & 1u) != 0u) ? 4u : 1u;
                    const uint32_t t  = (z / st) & 3u;
                    if (row_needed[row]) {
                        if (j == t && (m == rp->mf1 || m == rp->mf2)) {
                            loc->slotC[m][z] = loc->slotU[m][z];
                            loc->knU[m][z]   = true;
                        } else if (loc->slotC[m][z] == kClayR6Rep2SlotNone) {
                            loc->slotC[m][z] = alloc_temp();
                            if (loc->slotC[m][z] == kClayR6Rep2SlotNone) {
                                arena.off = saved_off;
                                return false;
                            }
                        }
                        e6_slot[row] = loc->slotC[m][z];
                    } else {
                        e6_slot[row] = kClayR6Rep2SlotNone;
                    }
                    loc->knC[m][z] = true;
                }

                XorSym6x10Plan xs_tmp{};
                if (k0 == 10u && nr >= 2u && rp->num_xs < kMaxRep2XorSyms &&
                    try_build_xorsym_6x10(E6, FE, R_E10, &xs_tmp)) {
                    const uint8_t x_idx = static_cast<uint8_t>(rp->num_xs++);
                    ClayR6Rep2XorSym6x10& dst_xs = rp->xs_pool[x_idx];
                    std::memcpy(dst_xs.rp_in,    xs_tmp.rp_in,    sizeof(dst_xs.rp_in));
                    std::memcpy(dst_xs.perm_out, xs_tmp.perm_out, sizeof(dst_xs.perm_out));
                    std::memcpy(dst_xs.pairs,    xs_tmp.pairs,    sizeof(dst_xs.pairs));

                    stp.use_xorsym = 1u;
                    stp.xs_idx     = x_idx;
                    stp.xs_mask    = 0u;
                    uint16_t discard_slot = kClayR6Rep2SlotNone;
                    for (uint32_t rpi = 0u; rpi < 3u; ++rpi) {
                        const uint32_t r0 = dst_xs.perm_out[2u * rpi];
                        const uint32_t r1 = dst_xs.perm_out[2u * rpi + 1u];
                        if (e6_slot[r0] != kClayR6Rep2SlotNone || e6_slot[r1] != kClayR6Rep2SlotNone) {
                            stp.xs_mask = static_cast<uint8_t>(stp.xs_mask | static_cast<uint8_t>(1u << rpi));
                            if (e6_slot[r0] == kClayR6Rep2SlotNone || e6_slot[r1] == kClayR6Rep2SlotNone) {
                                if (discard_slot == kClayR6Rep2SlotNone) {
                                    discard_slot = alloc_temp();
                                    if (discard_slot == kClayR6Rep2SlotNone) {
                                        arena.off = saved_off;
                                        return false;
                                    }
                                }
                            }
                            stp.xs_pair_out[2u * rpi] =
                                (e6_slot[r0] != kClayR6Rep2SlotNone) ? e6_slot[r0] : discard_slot;
                            stp.xs_pair_out[2u * rpi + 1u] =
                                (e6_slot[r1] != kClayR6Rep2SlotNone) ? e6_slot[r1] : discard_slot;
                        }
                    }
                } else {
                    if (coeff_off + nr * k0 > kMaxRep2CoeffPool) {
                        arena.off = saved_off;
                        return false;
                    }
                    stp.use_xorsym = 0u;
                    stp.nrows      = static_cast<uint8_t>(nr);
                    stp.mat_off    = coeff_off;
                    uint32_t out_i = 0u;
                    for (uint32_t row = 0u; row < 6u; ++row) {
                        if (!row_needed[row]) continue;
                        stp.mds_out[out_i] = e6_slot[row];
                        for (uint32_t c = 0u; c < k0; ++c) {
                            rp->mds_coeff_pool[coeff_off + out_i * k0 + c] = R_E[row][c];
                        }
                        ++out_i;
                    }
                    coeff_off += nr * k0;
                }
            } else {
                for (uint32_t row = 0u; row < 6u; ++row) {
                    loc->knC[E6[row]][z] = true;
                }
            }
            did_plane = true;
            progress  = true;
        }
        if (did_plane) continue;

        /* Case 2 (ax1 == ax2, g1 != g2, j1 != j2): 1-row scalar projection + 2x4 E_2 quartet link! */
        if (ax1 == ax2 && g1 != g2 && j1 != j2) {
            const uint32_t link0 = 4u * g1 + j2;
            const uint32_t link1 = 4u * g2 + j1;

            auto build_proj_E = [&](uint32_t z, uint32_t target_m, uint32_t link_m, uint32_t E_out[6]) noexcept -> bool {
                E_out[0] = target_m;
                uint32_t ec = 1u;
                for (uint32_t m = 0u; m < plan->n_mother; ++m) {
                    if (m == target_m || m == link_m || loc->knC[m][z]) continue;
                    if (ec >= 6u) return false;
                    E_out[ec++] = m;
                }
                for (uint32_t m = 0u; m < plan->n_mother && ec < 6u; ++m) {
                    if (m == target_m || m == link_m || !loc->knC[m][z]) continue;
                    E_out[ec++] = m;
                }
                return (ec == 6u);
            };

            auto emit_1row_proj = [&](uint32_t z, const uint32_t E[6], uint32_t link_m, uint8_t* out_alpha, uint16_t* out_slot) noexcept -> bool {
                uint8_t VE[36], VEi[36];
                for (uint32_t r = 0u; r < 6u; ++r) {
                    for (uint32_t c = 0u; c < 6u; ++c) {
                        VE[r * 6u + c] = mother_h_sys(plan, r, E[c]);
                    }
                }
                if (!invert_matrix_6x6(VE, VEi)) return false;

                auto eval_row0 = [&](uint32_t col_m) noexcept -> uint8_t {
                    uint8_t acc = 0u;
                    for (uint32_t r = 0u; r < 6u; ++r) {
                        acc = static_cast<uint8_t>(
                            acc ^ gf_mul(VEi[r], mother_h_sys(plan, r, col_m)));
                    }
                    return acc;
                };
                *out_alpha = eval_row0(link_m);

                const uint16_t s_slot = alloc_temp();
                if (s_slot == kClayR6Rep2SlotNone || raw_cnt >= 384u) return false;
                ClayR6Rep2DagStep& stp = loc->raw_steps[raw_cnt++];
                std::memset(&stp, 0, sizeof(stp));
                stp.op         = CLAY_R6_PSTEP_PLANE_MDS;
                stp.nrows      = 1u;
                stp.use_xorsym = 0u;
                stp.mds_out[0] = s_slot;
                stp.mat_off    = coeff_off;
                uint32_t nc = 0u;
                for (uint32_t m = 0u; m < plan->n_mother; ++m) {
                    bool in_e = (m == link_m);
                    for (uint32_t i = 0u; i < 6u; ++i) {
                        if (E[i] == m) in_e = true;
                    }
                    if (in_e || loc->slotC[m][z] == kClayR6Rep2SlotZero) continue;
                    if (coeff_off + nc >= kMaxRep2CoeffPool) return false;
                    stp.mds_in[nc] = loc->slotC[m][z];
                    rp->mds_coeff_pool[coeff_off + nc] = eval_row0(m);
                    ++nc;
                }
                if (nc == 0u) {
                    /* All known columns punctured -> 1x1 zero input */
                    if (coeff_off + 1u >= kMaxRep2CoeffPool) return false;
                    stp.mds_in[0] = kClayR6Rep2SlotZero;
                    rp->mds_coeff_pool[coeff_off] = 0u;
                    nc = 1u;
                }
                stp.ncols = static_cast<uint8_t>(nc);
                coeff_off += nc;
                *out_slot = s_slot;
                return true;
            };

            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t z0 = (ax1 == 0u) ? (4u * q + j1) : (q + 4u * j1);
                const uint32_t z1 = (ax1 == 0u) ? (4u * q + j2) : (q + 4u * j2);
                if (loc->knU[rp->mf1][z1] && loc->knU[rp->mf2][z0]) continue;

                uint32_t E0[6], E1[6];
                if (!build_proj_E(z0, 4u * g2 + j2, link0, E0) ||
                    !build_proj_E(z1, 4u * g1 + j1, link1, E1)) {
                    arena.off = saved_off;
                    return false;
                }

                uint8_t alpha = 0u, beta = 0u;
                uint16_t s0_slot = kClayR6Rep2SlotNone, s1_slot = kClayR6Rep2SlotNone;
                if (!emit_1row_proj(z0, E0, link0, &alpha, &s0_slot) ||
                    !emit_1row_proj(z1, E1, link1, &beta,  &s1_slot)) {
                    arena.off = saved_off;
                    return false;
                }

                const uint8_t a0  = plan->a0_6;
                const uint8_t aa0 = gf_mul(alpha, a0);
                const uint8_t ba0 = gf_mul(beta,  a0);
                const uint8_t M_link[4][4] = {
                    {0u,    aa0,   1u,   a0  },
                    {alpha, alpha, 1u,   0u  },
                    {1u,    a0,    0u,   ba0 },
                    {1u,    0u,    beta, beta}
                };
                uint8_t Minv[4][4]{};
                if (!invert_matrix_4x4(M_link, Minv) || raw_cnt >= 384u) {
                    arena.off = saved_off;
                    return false;
                }

                const uint8_t RHS[4][8] = {
                    {1u, 0u, 0u, 0u, alpha, aa0, 0u,   a0 },
                    {0u, 1u, 0u, 0u, alpha, 0u,  1u,   1u },
                    {0u, 0u, 1u, 0u, 0u,    a0,  beta, ba0},
                    {0u, 0u, 0u, 1u, 1u,    1u,  beta, 0u }
                };
                uint8_t Sol[4][8]{};
                for (uint32_t r = 0u; r < 4u; ++r) {
                    for (uint32_t c = 0u; c < 8u; ++c) {
                        uint8_t acc = 0u;
                        for (uint32_t ki = 0u; ki < 4u; ++ki) {
                            acc = static_cast<uint8_t>(acc ^ gf_mul(Minv[r][ki], RHS[ki][c]));
                        }
                        Sol[r][c] = acc;
                    }
                }

                ClayR6Rep2DagStep& e2s = loc->raw_steps[raw_cnt++];
                std::memset(&e2s, 0, sizeof(e2s));
                e2s.op        = CLAY_R6_PSTEP_E2_2X4;
                e2s.mds_in[0] = s0_slot;
                e2s.mds_in[1] = s1_slot;
                e2s.mds_in[2] = loc->slotU[link0][z0];
                e2s.mds_in[3] = loc->slotU[link1][z1];
                e2s.out_a     = loc->slotU[rp->mf1][z1];
                e2s.out_b     = loc->slotU[rp->mf2][z0];
                for (uint32_t er = 0u; er < 2u; ++er) {
                    for (uint32_t col = 0u; col < 4u; ++col) {
                        e2s.e2_2x4[er][col] = make_e2_coeff(
                            Sol[2u * er][2u * col],      Sol[2u * er][2u * col + 1u],
                            Sol[2u * er + 1u][2u * col], Sol[2u * er + 1u][2u * col + 1u]);
                    }
                }
                loc->knU[rp->mf1][z1] = true;
                loc->knU[rp->mf2][z0] = true;
                progress = true;
                break; /* Immediately peel & recycle quartet q temps before starting q + 1! */
            }
        }
    }

    arena.off = saved_off;
    return false;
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
    bool                    stream_out) noexcept {
    if (w1 <= w0 || ws == nullptr) return;
    const ClayR6KernelTable* kt = plan->kt;
    const std::size_t L16 = static_cast<std::size_t>(plan->L16);

#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
    if (kt->isa == LYNX_ISA_AVX512_GFNI) {
        if (rp.has_pair10 && dst1 != nullptr && dst2 != nullptr) {
            const std::size_t span_b = w1 - w0;
            const std::size_t max_tile = (L16 <= 4096u) ? 1024u : kSharedPair10Tile;
            const std::size_t tile_b = (span_b < max_tile) ? span_b : max_tile;
            const std::size_t pitch_b = tile_b + 64u;
            ClayR6Pair10Job& job = ws->pair10_job;
            job.kmat       = rp.pair10.kmat;
            job.tile_bytes = tile_b;
            job.pitch      = pitch_b;
            uint8_t* p_base[20];
            uint8_t* p_cur = ws->strip_pool;
            for (uint32_t p = 0u; p < 20u; ++p, p_cur += pitch_b) {
                p_base[p] = p_cur;
            }
            uint8_t* d_arr[2] = {dst1, dst2};
            for (uint32_t si = 0u; si < 8u; ++si) {
                ClayR6Pair10Step& st = job.steps[si];
                for (uint32_t k = 0u; k < 10u; ++k) {
                    const uint16_t ss = rp.pair10.src_slot[si][k];
                    const uint16_t ms = rp.pair10.mate_slot[si][k];
                    st.src[k]   = (ss >= 256u) ? p_base[ss - 256u] : node_phys_ptrs[ss];
                    st.mate[k]  = (ms < 256u) ? node_phys_ptrs[ms] : nullptr;
                    st.carry[k] = p_base[rp.pair10.carry_panel[si][k]];
                }
                st.sib[0] = node_phys_ptrs[rp.pair10.sib_slot[si][0]];
                st.sib[1] = node_phys_ptrs[rp.pair10.sib_slot[si][1]];
                st.cross  = p_base[rp.pair10.cross_panel[si]];
                const uint32_t nd = (si < 4u) ? 3u : 5u;
                for (uint32_t d = 0u; d < nd; ++d) {
                    st.dst[d] = d_arr[rp.pair10.dst_which[si][d]] +
                                static_cast<std::size_t>(rp.pair10.dst_pslot[si][d]) * L16;
                }
            }
            clay_r6_shared16_pair10_avx512_gfni(&job, w0, w1, stream_out);
            return;
        }

        const std::size_t strip_b = (rp.num_temps <= kSharedRep2Max4KTemps) ? 4096u : 2048u;
        if (rp.uses_zero_slot) {
            const std::size_t zlen = ((w1 - w0) < strip_b) ? (w1 - w0) : strip_b;
            std::memset(ws->zero_strip, 0, zlen);
        }
        for (uint32_t i = 0u; i < rp.num_read_planes; ++i) {
            ws->rd_base[i] = node_phys_ptrs[static_cast<uint32_t>(rp.read_planes[i].ext_h) * 16u +
                                            static_cast<uint32_t>(rp.read_planes[i].pslot)];
        }
        ClayR6Rep2DagJob& djob = ws->dag_job;
        djob.rd_base        = ws->rd_base;
        djob.dst1           = dst1;
        djob.dst2           = dst2;
        djob.strip_pool     = ws->strip_pool;
        djob.zero_strip     = ws->zero_strip;
        djob.discard_strip  = ws->discard_strip;
        djob.L16            = L16;
        djob.strip_bytes    = strip_b;
        djob.steps          = rp.steps;
        djob.num_steps      = rp.num_steps;
        djob.k0             = plan->k0_mother;
        djob.xs_pool        = rp.xs_pool;
        djob.mds_coeff_pool = rp.mds_coeff_pool;
        djob.ins_scratch    = ws->ins_scratch;
        djob.p_ord_scratch  = ws->p_ord_scratch;
        djob.outs_scratch   = ws->outs_scratch;
        djob.a0             = plan->a0_6;
        djob.inv_a0         = plan->inv_a0_6;
        clay_r6_shared16_rep2_dag_avx512_gfni(&djob, w0, w1, stream_out);
        return;
    }
#endif

    /* Portable 7-ISA execution path over the universal factored DAG: */
    const std::size_t strip_b = (rp.num_temps <= kSharedRep2Max4KTemps) ? 4096u : 2048u;
    if (rp.uses_zero_slot) {
        const std::size_t zlen = ((w1 - w0) < strip_b) ? (w1 - w0) : strip_b;
        std::memset(ws->zero_strip, 0, zlen);
    }
    for (uint32_t i = 0u; i < rp.num_read_planes; ++i) {
        ws->rd_base[i] = node_phys_ptrs[static_cast<uint32_t>(rp.read_planes[i].ext_h) * 16u +
                                        static_cast<uint32_t>(rp.read_planes[i].pslot)];
    }

    const uint32_t k0 = plan->k0_mother;
    const uint8_t  a0 = plan->a0_6;
    const uint8_t  ia0 = plan->inv_a0_6;

    for (std::size_t off = w0; off < w1; off += strip_b) {
        const std::size_t blk = (w1 - off < strip_b) ? (w1 - off) : strip_b;

        auto get_ro = [&](uint16_t slot) noexcept -> const uint8_t* {
            if (slot < kClayR6Rep2SlotTempBase) {
                return ws->rd_base[slot] + off;
            }
            if (slot < kClayR6Rep2SlotOut1Base) {
                return ws->strip_pool + static_cast<std::size_t>(slot - kClayR6Rep2SlotTempBase) * strip_b;
            }
            if (slot < kClayR6Rep2SlotOut2Base) {
                return (dst1 != nullptr)
                           ? (dst1 + static_cast<std::size_t>(slot - kClayR6Rep2SlotOut1Base) * L16 + off)
                           : ws->discard_strip;
            }
            if (slot < kClayR6Rep2SlotOut2Base + 16u) {
                return (dst2 != nullptr)
                           ? (dst2 + static_cast<std::size_t>(slot - kClayR6Rep2SlotOut2Base) * L16 + off)
                           : ws->discard_strip;
            }
            return ws->zero_strip;
        };

        auto is_live_ext = [&](uint16_t slot) noexcept -> bool {
            if (slot >= kClayR6Rep2SlotOut1Base && slot < kClayR6Rep2SlotOut2Base) {
                return dst1 != nullptr;
            }
            if (slot >= kClayR6Rep2SlotOut2Base && slot < kClayR6Rep2SlotOut2Base + 16u) {
                return dst2 != nullptr;
            }
            return false;
        };

        auto get_rw = [&](uint16_t slot) noexcept -> uint8_t* {
            if (slot == kClayR6Rep2SlotNone) return nullptr;
            if (slot < kClayR6Rep2SlotOut1Base) {
                return ws->strip_pool + static_cast<std::size_t>(slot - kClayR6Rep2SlotTempBase) * strip_b;
            }
            if (slot < kClayR6Rep2SlotOut2Base) {
                return (dst1 != nullptr)
                           ? (dst1 + static_cast<std::size_t>(slot - kClayR6Rep2SlotOut1Base) * L16 + off)
                           : ws->discard_strip;
            }
            return (dst2 != nullptr)
                       ? (dst2 + static_cast<std::size_t>(slot - kClayR6Rep2SlotOut2Base) * L16 + off)
                       : ws->discard_strip;
        };

        for (uint32_t si = 0u; si < rp.num_steps; ++si) {
            const ClayR6Rep2DagStep& stp = rp.steps[si];
            if (stp.op == CLAY_R6_PSTEP_COUPLE_U2C || stp.op == CLAY_R6_PSTEP_COUPLE_C2U) {
                uint8_t* da = (stp.out_a == kClayR6Rep2SlotNone) ? ws->discard_strip : get_rw(stp.out_a);
                uint8_t* db = get_rw(stp.out_b);
                const bool st_nt = stream_out && is_live_ext(stp.out_a) && (db == nullptr || is_live_ext(stp.out_b));
                kt->shared16_couple_tz(get_ro(stp.in_a), get_ro(stp.in_b), da, db, a0, blk, st_nt);
            } else if (stp.op == CLAY_R6_PSTEP_EXT_COPY) {
                kt->copy_stream(get_rw(stp.out_a), get_ro(stp.in_a), blk, 1u, 0u,
                                stream_out && is_live_ext(stp.out_a));
            } else if (stp.op == CLAY_R6_PSTEP_PEEL_OFFDIAG) {
                const uint8_t* up = (stp.in_b == kClayR6Rep2SlotZero) ? nullptr : get_ro(stp.in_b);
                kt->shared16_peel_offdiag_tz(
                    get_ro(stp.in_a), up, get_rw(stp.out_a), ia0, blk,
                    stream_out && is_live_ext(stp.out_a));
            } else if (stp.op == CLAY_R6_PSTEP_PEEL_CROSS) {
                const uint8_t* dk = (stp.in_a == kClayR6Rep2SlotZero) ? nullptr : get_ro(stp.in_a);
                kt->shared16_peel_mixed_tz(
                    dk, get_ro(stp.in_b), get_rw(stp.out_a), get_rw(stp.out_b), ia0, blk,
                    stream_out && is_live_ext(stp.out_a));
            } else if (stp.op == CLAY_R6_PSTEP_E2_2X4) {
                ws->ins_scratch[0] = get_ro(stp.mds_in[0]);
                ws->ins_scratch[1] = get_ro(stp.mds_in[1]);
                ws->ins_scratch[2] = get_ro(stp.mds_in[2]);
                ws->ins_scratch[3] = get_ro(stp.mds_in[3]);
                kt->e2_lincomb_128(
                    ws->ins_scratch, 4u,
                    get_rw(stp.out_a), get_rw(stp.out_b), nullptr, nullptr, 2u,
                    stp.e2_2x4[0], stp.e2_2x4[1], nullptr, nullptr, blk, false,
                    stream_out && is_live_ext(stp.out_a) && is_live_ext(stp.out_b));
            } else if (stp.op == CLAY_R6_PSTEP_PLANE_MDS) {
                const uint32_t nc = (stp.ncols > 0u) ? static_cast<uint32_t>(stp.ncols) : k0;
                for (uint32_t c = 0u; c < nc; ++c) {
                    ws->ins_scratch[c] = get_ro(stp.mds_in[c]);
                }
                if (stp.use_xorsym != 0u) {
                    const ClayR6Rep2XorSym6x10& xs = rp.xs_pool[stp.xs_idx];
                    for (uint32_t rpi = 0u; rpi < 3u; ++rpi) {
                        if (((stp.xs_mask >> rpi) & 1u) == 0u) continue;
                        for (uint32_t c = 0u; c < 10u; ++c) {
                            ws->p_ord_scratch[c] = ws->ins_scratch[xs.rp_in[rpi][c]];
                        }
                        const uint16_t s0 = stp.xs_pair_out[2u * rpi];
                        const uint16_t s1 = stp.xs_pair_out[2u * rpi + 1u];
                        kt->xorsym_pair_10in(
                            ws->p_ord_scratch, get_rw(s0), get_rw(s1), blk, &xs.pairs[rpi], false,
                            stream_out && is_live_ext(s0) && is_live_ext(s1) && s0 != s1);
                    }
                } else {
                    bool all_ext = true;
                    for (uint32_t r = 0u; r < stp.nrows; ++r) {
                        if (!is_live_ext(stp.mds_out[r])) all_ext = false;
                        ws->outs_scratch[r] = get_rw(stp.mds_out[r]);
                    }
                    run_matvec(
                        kt, stp.nrows, nc, rp.mds_coeff_pool + stp.mat_off,
                        ws->ins_scratch, ws->outs_scratch, blk, false, stream_out && all_ext);
                }
            }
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
    std::size_t             super_unit;
    std::size_t             n_units;
    bool                    stream_out;
    uint32_t                eff_workers;
    uint32_t                bad_worker;
};

void LYNX_CALL shared16_rep2_task(
    void*       arg,
    uint32_t    worker,
    std::size_t begin,
    std::size_t end) noexcept {
    auto* ctx = static_cast<SharedRep2TaskCtx*>(arg);
    if (worker >= ctx->eff_workers) {
        LYNX_ATOMIC_STORE_U32_RELAXED(&ctx->bad_worker, 1u);
        return;
    }
    if (begin >= end || begin >= ctx->n_units) return;
    if (end > ctx->n_units) end = ctx->n_units;
    const std::size_t su = ctx->super_unit;
    SharedRep2FastWs* ws = (ctx->workers_ws != nullptr) ? &ctx->workers_ws[worker] : nullptr;
    shared16_repair2_range(
        ctx->plan, *ctx->rep_plan, ctx->node_phys_ptrs, ctx->dst1, ctx->dst2,
        begin * su, end * su, ws, ctx->stream_out);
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

bool is_clay_r6_profile(lynx_profile_t profile) noexcept {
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
    /* Prefer 4 KiB L4 when S >= 17,920 B and (S - 16 KiB) is divisible by 6 * 256 B. */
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
    lynx_isa_t           isa,
    const lynx_hash_t&   wire_hash,
    ClayR6EnginePlan*    out_plan) noexcept {
    if (cfg == nullptr || out_plan == nullptr) return LYNX_INVALID_ARGUMENT;
    if (cfg->l != 0u || cfg->r != 6u || cfg->shard_bytes == 0u) return LYNX_INVALID_GEOMETRY;
    if (cfg->layout_parameter != 0u) return LYNX_INVALID_ARGUMENT;

    lynx_isa_t resolved_isa = isa;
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
        if (lay == LYNX_LAYOUT_AUTO) lay = LYNX_LAYOUT_SHARED_ROTATE;
        if (lay != LYNX_LAYOUT_SHARED_ROTATE && lay != LYNX_LAYOUT_LINEAR) {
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
        /*
         * Coupled E_2 = GF(2^8)[z]/(z^2 + z + a0) parameter:
         *   - k0_mother == 10 (k <= 10, Vandermonde XorSym): a0 = 0x20 (8,008 / 8,008 full-rank).
         *   - k0_mother > 10  (k > 10, ASR-RS): a0 = 0x2B (38,760 / 38,760 on 14+6 & 134,596 / 134,596
         *     on 18+6 full-rank; avoids the 2/134,596 coupled-SCC root collision of ASR-RS at a0 = 0x20).
         */
        const uint8_t sh_a0 = (p.k0_mother > 10u) ? 0x2Bu : 0x20u;
        p.a0_6         = sh_a0;
        p.a0_4         = sh_a0;
        p.inv_a0_6     = gf_inv(sh_a0);
        p.inv_a0_4     = p.inv_a0_6;

        /*
         * Generator G on Mother [0 .. n_mother - 1]:
         *   - k0_mother == 10 (k <= 10): exact Vandermonde V_P^{-1} * V_D (preserves XorSym Pair10!).
         *   - k0_mother > 10  (k > 10):  Augmented Self-Reciprocal RS (ASR-RS, 3 constants).
         * Correspondence with Jeff Reid
         */
        if (p.k0_mother > 10u) {
            build_asr_rs_generator(p.k0_mother, p.G);
            for (uint32_t r = 0u; r < 6u; ++r) {
                for (uint32_t j = 0u; j < p.k; ++j) p.V_sys[r][j] = p.G[r][j];
                for (uint32_t q = 0u; q < 6u; ++q) p.V_sys[r][p.k + q] = (r == q) ? 1u : 0u;
            }
        } else {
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
            /* (a0_6, a0_4) = (0x2B, 0x60) achieves 225,709 / 225,709 full-rank across ALL k in [11, 16] under ASR-RS. */
            p.a0_6         = 0x2Bu;
            p.a0_4         = 0x60u;
        } else {
            p_start        = 24u;
            p.symbol_bytes = 4u;
            p.a0_6         = 0x06u;
            p.a0_4         = 0x06u;
        }
        p.inv_a0_6 = gf_inv(p.a0_6);
        p.inv_a0_4 = gf_inv(p.a0_4);

        /*
         * Generator G for FLAT64_R6:
         *   - k <= 10: exact Vandermonde V_P^{-1} * V_D (preserves XorSym Pair10!).
         *   - k > 10:  Augmented Self-Reciprocal RS (ASR-RS, 3 constants, exact MDS up to 24+6).
         * Correspondence with Jeff Reid
         */
        if (p.k > 10u) {
            build_asr_rs_generator(p.k, p.G);
            for (uint32_t r = 0u; r < 6u; ++r) {
                for (uint32_t j = 0u; j < p.k; ++j) p.V_sys[r][j] = p.G[r][j];
                for (uint32_t q = 0u; q < 6u; ++q) p.V_sys[r][p.k + q] = (r == q) ? 1u : 0u;
            }
        } else {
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
                                   sizeof(SharedRep2BuildLocals) + (144u * 432u) +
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
                          sizeof(SharedRep2BuildLocals) + (144u * 432u) + 8192u;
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
        case CLAY_R6_OP_REPAIR_SINGLE:
            plan_b = is_shared ? sizeof(SharedRep1Plan) : sizeof(FlatRep1Plan);
            per_w  = is_shared ? sizeof(SharedRep1WorkerWs) : sizeof(FlatRep1WorkerWs);
            break;
        case CLAY_R6_OP_REPAIR_PAIR: {
            plan_b = (is_shared ? sizeof(SharedRep2Plan) : sizeof(FlatRep2Plan)) +
                     sizeof(SharedDec6BuildScratch) + sizeof(SharedRep2BuildLocals) + (144u * 432u);
            const std::size_t fast_w = is_shared ? sizeof(SharedRep2FastWs) : sizeof(FlatRep2FastWs);
            const std::size_t fb_w   = is_shared ? sizeof(SharedDec6WorkerWs) : (sizeof(FlatRep2FastWs) + sizeof(FlatDec6WorkerWs));
            per_w = (fast_w > fb_w) ? fast_w : fb_w;
            break;
        }
        case CLAY_R6_OP_DECODE: {
            const std::size_t dec_plan  = (is_shared ? sizeof(SharedDec6Plan) : sizeof(FlatDec6Plan)) +
                                          sizeof(SharedDec6BuildScratch) + (144u * 432u);
            const std::size_t rep1_plan = is_shared ? sizeof(SharedRep1Plan) : sizeof(FlatRep1Plan);
            const std::size_t rep2_plan = (is_shared ? sizeof(SharedRep2Plan) : sizeof(FlatRep2Plan)) +
                                          sizeof(SharedDec6BuildScratch) + sizeof(SharedRep2BuildLocals) + (144u * 432u);
            plan_b = (rep1_plan > dec_plan) ? rep1_plan : dec_plan;
            if (num_erased >= 2u && rep2_plan > plan_b) plan_b = rep2_plan;
            const std::size_t dec_w  = is_shared ? sizeof(SharedDec6WorkerWs) : sizeof(FlatDec6WorkerWs);
            const std::size_t rep1_w = is_shared ? sizeof(SharedRep1WorkerWs) : sizeof(FlatRep1WorkerWs);
            const std::size_t rep2_w = is_shared ? sizeof(SharedRep2FastWs) : (sizeof(FlatRep2FastWs) + sizeof(FlatDec6WorkerWs));
            per_w = (rep1_w > dec_w) ? rep1_w : dec_w;
            if (num_erased >= 2u && rep2_w > per_w) per_w = rep2_w;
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
                SharedEnc10TaskCtx ctx{plan, data_shards, parity_shards, ws, su, n_units, stream_out, eff_w, 0u};
                exec->parallel_for(exec->ctx, eff_w, n_units, &shared16_encode_10_task, &ctx);
                if (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) return LYNX_INVALID_ARGUMENT;
            }
            return LYNX_SUCCESS;
        }
        auto* ws = reinterpret_cast<SharedEncWorkerWs*>(
            arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(SharedEncWorkerWs)));
        if (ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;

        if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
            shared16_encode_range(plan, data_shards, parity_shards, 0u, static_cast<std::size_t>(plan->L16), &ws[0], stream_out);
        } else {
            SharedEncTaskCtx ctx{plan, data_shards, parity_shards, ws, su, n_units, stream_out, eff_w, 0u};
            exec->parallel_for(exec->ctx, eff_w, n_units, &shared16_encode_task, &ctx);
            if (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) return LYNX_INVALID_ARGUMENT;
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
        FlatEncTaskCtx ctx{plan, data_shards, parity_shards, ws, L6, L4, su, n6, n_tot, stream_out, eff_w, 0u};
        exec->parallel_for(exec->ctx, eff_w, n_tot, &flat64_encode_task, &ctx);
        if (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) return LYNX_INVALID_ARGUMENT;
    }
    return LYNX_SUCCESS;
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
            // Score the actual coalesced requests, including alignment,
            // resident ranges and fragmented regions. Reuse the output arena.
            const uint32_t gf = clay_r6_external_to_mother(plan, f) / 4u;
            void* ws = nullptr;
            std::size_t bytes = 0;
            arena_remaining(arena, &ws, &bytes);
            if (!ws) return LYNX_WORKSPACE_TOO_SMALL;
            auto evaluate = [&](uint32_t partner) noexcept -> LynxResult {
                raw_cnt = 0;
                if (!build_shared16_rep1_plan(plan, f, partner, rp)) return LYNX_INTERNAL_ERROR;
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
                lynx_internal::io::CoalesceRequest trial{};
                trial.ranges = raw_rng;
                trial.range_count = raw_cnt;
                trial.limits = req->limits;
                trial.shard_bytes = plan->shard_bytes;
                trial.request_flags = req->request_flags;
                lynx_io_limits_t fallback{};
                if (!trial.limits && plan->shard_bytes % 4096u) {
                    fallback.policy = LYNX_IO_MIN_BYTES;
                    fallback.sector_bytes = 2048u;
                    trial.limits = &fallback;
                }
                return lynx_internal::io::coalesce_io_ranges(&trial, ws, bytes, out_coalesced);
            };
            uint32_t best = UINT32_MAX, last = UINT32_MAX, best_slow = UINT32_MAX;
            uint64_t best_bytes = UINT64_MAX, best_logical = UINT64_MAX;
            LynxResult rc = LYNX_NEED_MORE_DATA;
            for (uint32_t g = gf & 1u; g < plan->t_groups; g += 2u) {
                if (g == gf) continue;
                last = g;
                rc = evaluate(g);
                if (rc != LYNX_SUCCESS) continue;
                uint32_t touched = 0;
                for (std::size_t i = 0; i < out_coalesced->source_count; ++i) {
                    const auto& src = out_coalesced->sources[i];
                    if (src.kind == LYNX_READ && mask_bit_is_set(req->slow_mask, src.node))
                        touched |= 1u << src.node;
                }
                uint32_t slow = 0;
                for (; touched; touched &= touched - 1u) ++slow;
                const auto& stats = out_coalesced->stats;
                if (slow < best_slow || (slow == best_slow &&
                    (stats.physical_bytes < best_bytes ||
                     (stats.physical_bytes == best_bytes && stats.logical_bytes < best_logical)))) {
                    best = g;
                    best_slow = slow;
                    best_bytes = stats.physical_bytes;
                    best_logical = stats.logical_bytes;
                }
            }
            if (best == UINT32_MAX) return rc;
            if (out_resolved_method) *out_resolved_method = LYNX_SINGLE;
            return best == last ? LYNX_SUCCESS : evaluate(best);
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
            resolved = rp->is_partial_io ? LYNX_PAIR : LYNX_FULL;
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

            for (uint32_t cand_gp = df; cand_gp < plan->t_groups; cand_gp += 2u) {
                if (cand_gp == gf) continue;
                if (!build_shared16_rep1_plan(plan, f, cand_gp, rp)) continue;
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
                rp->dag_ready) {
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

    const std::size_t stripe_b = static_cast<std::size_t>(num_erased) * sb;
    const bool stream_out =
        (target_auth == nullptr) &&
        ((plan->profile == LYNX_PROFILE_SHARED16_R6 && num_erased == 2u && workers > 1u)
             ? should_stream_out(stripe_b, workers)
             : ((num_erased >= 2u && plan->profile == LYNX_PROFILE_SHARED16_R6)
                    ? (sb >= 32768u)
                    : should_stream_out(stripe_b, workers)));
    const bool flat_pair10_1t_nt =
        (target_auth == nullptr) &&
        (plan->profile == LYNX_PROFILE_FLAT64_R6) &&
        (num_erased == 2u) &&
        (workers == 1u) &&
        (sb >= 32768u) &&
        (plan->kt->isa == LYNX_ISA_AVX512_GFNI);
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

    bool skip_slot_zero = (use_prep && prep->kind == CLAY_R6_DISP_SHARED_REP2);
    if (use_prep && prep->kind == CLAY_R6_DISP_FLAT_REP2) {
        std::size_t p_off = 0u;
        (void)align64_sz(sizeof(ClayR6PreparedHeader), &p_off);
        const auto* rp_chk = reinterpret_cast<const FlatRep2Plan*>(
            reinterpret_cast<const uint8_t*>(prep) + p_off);
        if (!rp_chk->need_dec6_fb) {
            skip_slot_zero = true;
        }
    }

    const std::size_t slot_ptrs_bytes =
        static_cast<std::size_t>(kClayR6MaxN * 16u) * sizeof(const uint8_t*);
    auto* slot_ptrs = reinterpret_cast<const uint8_t**>(
        skip_slot_zero
            ? arena_alloc(arena, slot_ptrs_bytes)
            : arena_alloc_zero(arena, slot_ptrs_bytes));
    if (slot_ptrs == nullptr) return LYNX_WORKSPACE_TOO_SMALL;

    if (use_prep) {
        for (uint32_t i = 0u; i < prep->num_bound_slots; ++i) {
            const ClayR6BoundSlot& bs = prep->bound_slots[i];
            if (bs.dst_slot >= kClayR6MaxN * 16u) {
                return LYNX_INTERNAL_ERROR;
            }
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
                    run_rc = LYNX_SUCCESS;
                } else {
                    SharedRep1TaskCtx ctx{plan, rp, slot_ptrs, decode_dst[0], ws, su, n_units, stream_out, eff_w, 0u};
                    exec->parallel_for(exec->ctx, eff_w, n_units, &shared16_rep1_task, &ctx);
                    run_rc = (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) ? LYNX_INVALID_ARGUMENT : LYNX_SUCCESS;
                }
            } else if (prep->kind == CLAY_R6_DISP_SHARED_REP2) {
                const auto* rp = reinterpret_cast<const SharedRep2Plan*>(pay_base);
                auto* ws = reinterpret_cast<SharedRep2FastWs*>(
                    arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(SharedRep2FastWs)));
                if (ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                uint8_t* dst1 = (caller_idx_of[rp->ext_f1] >= 0) ? decode_dst[caller_idx_of[rp->ext_f1]] : nullptr;
                uint8_t* dst2 = (caller_idx_of[rp->ext_f2] >= 0) ? decode_dst[caller_idx_of[rp->ext_f2]] : nullptr;
                if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
                    shared16_repair2_range(plan, *rp, slot_ptrs, dst1, dst2, 0u, static_cast<std::size_t>(plan->L16), &ws[0], stream_out);
                    run_rc = LYNX_SUCCESS;
                } else {
                    SharedRep2TaskCtx ctx{plan, rp, slot_ptrs, dst1, dst2, ws, su, n_units, stream_out, eff_w, 0u};
                    exec->parallel_for(exec->ctx, eff_w, n_units, &shared16_rep2_task, &ctx);
                    run_rc = (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) ? LYNX_INVALID_ARGUMENT : LYNX_SUCCESS;
                }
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
                    run_rc = LYNX_SUCCESS;
                } else {
                    SharedDec6TaskCtx ctx{plan, pl, slot_ptrs, out6, ws, su, n_units, stream_out, eff_w, 0u};
                    exec->parallel_for(exec->ctx, eff_w, n_units, &shared16_decode6_task, &ctx);
                    run_rc = (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) ? LYNX_INVALID_ARGUMENT : LYNX_SUCCESS;
                }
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
                    run_rc = LYNX_SUCCESS;
                } else {
                    FlatRep1TaskCtx ctx{plan, rp, slot_ptrs, decode_dst[0], ws, L6, L4, su, n6, n_tot, stream_out, eff_w, 0u};
                    exec->parallel_for(exec->ctx, eff_w, n_tot, &flat64_rep1_task, &ctx);
                    run_rc = (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) ? LYNX_INVALID_ARGUMENT : LYNX_SUCCESS;
                }
            } else if (prep->kind == CLAY_R6_DISP_FLAT_REP2) {
                const auto* rp = reinterpret_cast<const FlatRep2Plan*>(pay_base);
                auto* ws = reinterpret_cast<FlatRep2FastWs*>(
                    arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(FlatRep2FastWs)));
                if (ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                FlatDec6WorkerWs* fb_ws = nullptr;
                if (!rp->comp[0].fast_2plane || !rp->comp[1].fast_2plane) {
                    fb_ws = reinterpret_cast<FlatDec6WorkerWs*>(
                        arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(FlatDec6WorkerWs)));
                    if (fb_ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                }
                uint8_t* dst1 = decode_dst[caller_idx_of[rp->f1]];
                uint8_t* dst2 = decode_dst[caller_idx_of[rp->f2]];
                if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
                    const bool s0 = stream_out || (flat_pair10_1t_nt && rp->comp[0].has_pair10_fast);
                    const bool s1 = stream_out || (flat_pair10_1t_nt && rp->comp[1].has_pair10_fast);
                    flat64_repair2_comp_range(plan, *rp, 0u, slot_ptrs, dst1, dst2, 0u,      L6, 0u, L6, &ws[0], fb_ws, s0);
                    flat64_repair2_comp_range(plan, *rp, 1u, slot_ptrs, dst1, dst2, 6u * L6, L4, 0u, L4, &ws[0], fb_ws, s1);
                    run_rc = LYNX_SUCCESS;
                } else {
                    FlatRep2TaskCtx ctx{plan, rp, slot_ptrs, dst1, dst2, ws, fb_ws, L6, L4, su, n6, n_tot, stream_out, eff_w, 0u};
                    exec->parallel_for(exec->ctx, eff_w, n_tot, &flat64_rep2_task, &ctx);
                    run_rc = (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) ? LYNX_INVALID_ARGUMENT : LYNX_SUCCESS;
                }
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
                    run_rc = LYNX_SUCCESS;
                } else {
                    FlatDec6TaskCtx ctx{plan, pl, surv_ptrs, out6, ws, L6, L4, su, n6, n_tot, stream_out, eff_w, 0u};
                    exec->parallel_for(exec->ctx, eff_w, n_tot, &flat64_decode6_task, &ctx);
                    run_rc = (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) ? LYNX_INVALID_ARGUMENT : LYNX_SUCCESS;
                }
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

                for (uint32_t cand_gp = df; cand_gp < plan->t_groups; cand_gp += 2u) {
                    if (cand_gp == gf) continue;
                    if (!build_shared16_rep1_plan(plan, f, cand_gp, rp)) continue;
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
                            run_rc = LYNX_SUCCESS;
                        } else {
                            SharedRep1TaskCtx ctx{plan, rp, slot_ptrs, decode_dst[0], ws, su, n_units, stream_out, eff_w, 0u};
                            exec->parallel_for(exec->ctx, eff_w, n_units, &shared16_rep1_task, &ctx);
                            run_rc = (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) ? LYNX_INVALID_ARGUMENT : LYNX_SUCCESS;
                        }
                        dispatched = true;
                        break;
                    }
                }
            } else if (num_erased == 2u) {
                const std::size_t saved = arena.off;
                auto* rp = reinterpret_cast<SharedRep2Plan*>(arena_alloc_zero(arena, sizeof(SharedRep2Plan)));
                if (rp == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                if (build_shared16_rep2_plan(plan, erased_nodes[0], erased_nodes[1], false, rp, arena) &&
                    rp->dag_ready) {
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
                        uint8_t* dst1 = (caller_idx_of[rp->ext_f1] >= 0) ? decode_dst[caller_idx_of[rp->ext_f1]] : nullptr;
                        uint8_t* dst2 = (caller_idx_of[rp->ext_f2] >= 0) ? decode_dst[caller_idx_of[rp->ext_f2]] : nullptr;
                        if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
                            shared16_repair2_range(plan, *rp, slot_ptrs, dst1, dst2, 0u, static_cast<std::size_t>(plan->L16), &ws[0], stream_out);
                            run_rc = LYNX_SUCCESS;
                        } else {
                            SharedRep2TaskCtx ctx{plan, rp, slot_ptrs, dst1, dst2, ws, su, n_units, stream_out, eff_w, 0u};
                            exec->parallel_for(exec->ctx, eff_w, n_units, &shared16_rep2_task, &ctx);
                            run_rc = (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) ? LYNX_INVALID_ARGUMENT : LYNX_SUCCESS;
                        }
                        dispatched = true;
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
                    run_rc = LYNX_SUCCESS;
                } else {
                    SharedDec6TaskCtx ctx{plan, pl, slot_ptrs, out6, ws, su, n_units, stream_out, eff_w, 0u};
                    exec->parallel_for(exec->ctx, eff_w, n_units, &shared16_decode6_task, &ctx);
                    run_rc = (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) ? LYNX_INVALID_ARGUMENT : LYNX_SUCCESS;
                }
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
                        run_rc = LYNX_SUCCESS;
                    } else {
                        FlatRep1TaskCtx ctx{plan, rp, slot_ptrs, decode_dst[0], ws, L6, L4, su, n6, n_tot, stream_out, eff_w, 0u};
                        exec->parallel_for(exec->ctx, eff_w, n_tot, &flat64_rep1_task, &ctx);
                        run_rc = (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) ? LYNX_INVALID_ARGUMENT : LYNX_SUCCESS;
                    }
                    dispatched = true;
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
                        FlatDec6WorkerWs* fb_ws = nullptr;
                        if (!rp->comp[0].fast_2plane || !rp->comp[1].fast_2plane) {
                            fb_ws = reinterpret_cast<FlatDec6WorkerWs*>(
                                arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(FlatDec6WorkerWs)));
                            if (fb_ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                        }
                        uint8_t* dst1 = decode_dst[caller_idx_of[rp->f1]];
                        uint8_t* dst2 = decode_dst[caller_idx_of[rp->f2]];
                        if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
                            const bool s0 = stream_out || (flat_pair10_1t_nt && rp->comp[0].has_pair10_fast);
                            const bool s1 = stream_out || (flat_pair10_1t_nt && rp->comp[1].has_pair10_fast);
                            flat64_repair2_comp_range(plan, *rp, 0u, slot_ptrs, dst1, dst2, 0u,      L6, 0u, L6, &ws[0], fb_ws, s0);
                            flat64_repair2_comp_range(plan, *rp, 1u, slot_ptrs, dst1, dst2, 6u * L6, L4, 0u, L4, &ws[0], fb_ws, s1);
                            run_rc = LYNX_SUCCESS;
                        } else {
                            FlatRep2TaskCtx ctx{plan, rp, slot_ptrs, dst1, dst2, ws, fb_ws, L6, L4, su, n6, n_tot, stream_out, eff_w, 0u};
                            exec->parallel_for(exec->ctx, eff_w, n_tot, &flat64_rep2_task, &ctx);
                            run_rc = (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) ? LYNX_INVALID_ARGUMENT : LYNX_SUCCESS;
                        }
                        dispatched = true;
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
                    run_rc = LYNX_SUCCESS;
                } else {
                    FlatDec6TaskCtx ctx{plan, pl, surv_ptrs, out6, ws, L6, L4, su, n6, n_tot, stream_out, eff_w, 0u};
                    exec->parallel_for(exec->ctx, eff_w, n_tot, &flat64_decode6_task, &ctx);
                    run_rc = (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) ? LYNX_INVALID_ARGUMENT : LYNX_SUCCESS;
                }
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
            plan->wire_hash, target_auth, tgt_ranges, staged_ro, caller_rw, num_erased, plan->isa);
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

    uint32_t all_surv_cnt = 0u;
    bool chosen_surv[kClayR6MaxN]{};
    uint32_t sf_cnt = 0u;
    for (uint32_t h = 0u; h < plan->n; ++h) {
        if (!is_erased[h] && surviving_shards[h] != nullptr) {
            ++all_surv_cnt;
            if (sf_cnt < plan->k) {
                chosen_surv[h] = true;
                ++sf_cnt;
            }
        }
    }
    if (sf_cnt < plan->k) return LYNX_NEED_MORE_DATA;

    Arena arena = make_arena(workspace, workspace_bytes);
    auto* slot_ptrs = reinterpret_cast<const uint8_t**>(
        arena_alloc_zero(arena, static_cast<std::size_t>(kClayR6MaxN * 16u) * sizeof(const uint8_t*)));
    if (slot_ptrs == nullptr) return LYNX_WORKSPACE_TOO_SMALL;

    const bool full_surv_fast = (num_erased <= 2u && all_surv_cnt == (plan->n - num_erased));
    auto bind_node_slots = [&](uint32_t h, const uint8_t* base) noexcept {
        if (plan->profile == LYNX_PROFILE_SHARED16_R6) {
            for (uint32_t ps = 0u; ps < 16u; ++ps) {
                slot_ptrs[h * 16u + ps] = (base != nullptr)
                    ? (base + static_cast<std::size_t>(ps) * static_cast<std::size_t>(plan->L16))
                    : nullptr;
            }
        } else {
            const std::size_t L6 = static_cast<std::size_t>(plan->L6);
            const std::size_t L4 = static_cast<std::size_t>(plan->L4);
            for (uint32_t p = 0u; p < 6u; ++p) {
                slot_ptrs[h * 10u + p] = (base != nullptr) ? (base + static_cast<std::size_t>(p) * L6) : nullptr;
            }
            for (uint32_t p = 0u; p < 4u; ++p) {
                slot_ptrs[h * 10u + 6u + p] = (base != nullptr) ? (base + 6u * L6 + static_cast<std::size_t>(p) * L4) : nullptr;
            }
        }
    };

    for (uint32_t h = 0u; h < plan->n; ++h) {
        if (full_surv_fast ? (!is_erased[h] && surviving_shards[h] != nullptr) : chosen_surv[h]) {
            bind_node_slots(h, surviving_shards[h]);
        }
    }

    const std::size_t stripe_b = static_cast<std::size_t>(num_erased) * static_cast<std::size_t>(plan->shard_bytes);
    const bool stream_out = allow_stream && should_stream_out(stripe_b, workers);

    if (full_surv_fast) {
        const std::size_t saved_off = arena.off;
        if (plan->profile == LYNX_PROFILE_SHARED16_R6) {
            const std::size_t su = 128u;
            const std::size_t n_units = static_cast<std::size_t>(plan->L16) / su;
            const uint32_t eff_w = (static_cast<std::size_t>(workers) < n_units)
                                       ? workers
                                       : static_cast<uint32_t>(n_units);
            if (num_erased == 1u) {
                const uint32_t f  = erased_nodes[0];
                const uint32_t mf = clay_r6_external_to_mother(plan, f);
                const uint32_t gf = mf / 4u, df = gf & 1u;
                auto* rp = reinterpret_cast<SharedRep1Plan*>(arena_alloc_zero(arena, sizeof(SharedRep1Plan)));
                if (rp == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                for (uint32_t cand_gp = df; cand_gp < plan->t_groups; cand_gp += 2u) {
                    if (cand_gp == gf) continue;
                    if (!build_shared16_rep1_plan(plan, f, cand_gp, rp)) continue;
                    auto* ws = reinterpret_cast<SharedRep1WorkerWs*>(
                        arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(SharedRep1WorkerWs)));
                    if (ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                    if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
                        shared16_repair1_range(plan, *rp, slot_ptrs, reconstructed_out[0], 0u, static_cast<std::size_t>(plan->L16), &ws[0], stream_out);
                    } else {
                        SharedRep1TaskCtx ctx{plan, rp, slot_ptrs, reconstructed_out[0], ws, su, n_units, stream_out, eff_w, 0u};
                        exec->parallel_for(exec->ctx, eff_w, n_units, &shared16_rep1_task, &ctx);
                        if (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) return LYNX_INVALID_ARGUMENT;
                    }
                    return LYNX_SUCCESS;
                }
            } else {
                auto* rp = reinterpret_cast<SharedRep2Plan*>(arena_alloc_zero(arena, sizeof(SharedRep2Plan)));
                if (rp == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                if (build_shared16_rep2_plan(plan, erased_nodes[0], erased_nodes[1], false, rp, arena) && rp->dag_ready) {
                    auto* ws = reinterpret_cast<SharedRep2FastWs*>(
                        arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(SharedRep2FastWs)));
                    if (ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                    uint8_t* dst1 = (caller_idx_of[rp->ext_f1] >= 0) ? reconstructed_out[caller_idx_of[rp->ext_f1]] : nullptr;
                    uint8_t* dst2 = (caller_idx_of[rp->ext_f2] >= 0) ? reconstructed_out[caller_idx_of[rp->ext_f2]] : nullptr;
                    if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
                        shared16_repair2_range(plan, *rp, slot_ptrs, dst1, dst2, 0u, static_cast<std::size_t>(plan->L16), &ws[0], stream_out);
                    } else {
                        SharedRep2TaskCtx ctx{plan, rp, slot_ptrs, dst1, dst2, ws, su, n_units, stream_out, eff_w, 0u};
                        exec->parallel_for(exec->ctx, eff_w, n_units, &shared16_rep2_task, &ctx);
                        if (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) return LYNX_INVALID_ARGUMENT;
                    }
                    return LYNX_SUCCESS;
                }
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
            if (num_erased == 1u) {
                const uint32_t f = erased_nodes[0];
                auto* rp = reinterpret_cast<FlatRep1Plan*>(arena_alloc_zero(arena, sizeof(FlatRep1Plan)));
                auto* ws = reinterpret_cast<FlatRep1WorkerWs*>(
                    arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(FlatRep1WorkerWs)));
                if (rp == nullptr || ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                if (build_flat64_rep1_plan(plan, f, rp)) {
                    for (uint32_t w = 0u; w < eff_w; ++w) std::memset(ws[w].zero_tile, 0, sizeof(ws[w].zero_tile));
                    if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
                        if (f < plan->k) {
                            flat64_repair1_comp_range(plan, *rp, 0u, slot_ptrs, reconstructed_out[0], 0u,      L6, 0u, L6, &ws[0], stream_out);
                            flat64_repair1_comp_range(plan, *rp, 1u, slot_ptrs, reconstructed_out[0], 6u * L6, L4, 0u, L4, &ws[0], stream_out);
                        } else {
                            flat64_rep1_parity_comp_range(plan, f - plan->k, 0u, slot_ptrs, reconstructed_out[0], 0u,      L6, 0u, L6, &ws[0], stream_out);
                            flat64_rep1_parity_comp_range(plan, f - plan->k, 1u, slot_ptrs, reconstructed_out[0], 6u * L6, L4, 0u, L4, &ws[0], stream_out);
                        }
                    } else {
                        FlatRep1TaskCtx ctx{plan, rp, slot_ptrs, reconstructed_out[0], ws, L6, L4, su, n6, n_tot, stream_out, eff_w, 0u};
                        exec->parallel_for(exec->ctx, eff_w, n_tot, &flat64_rep1_task, &ctx);
                        if (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) return LYNX_INVALID_ARGUMENT;
                    }
                    return LYNX_SUCCESS;
                }
            } else {
                auto* rp = reinterpret_cast<FlatRep2Plan*>(arena_alloc_zero(arena, sizeof(FlatRep2Plan)));
                if (rp == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                if (build_flat64_rep2_plan(plan, erased_nodes[0], erased_nodes[1], rp, arena) &&
                    (rp->comp[0].fast_2plane || rp->comp[1].fast_2plane)) {
                    auto* ws = reinterpret_cast<FlatRep2FastWs*>(
                        arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(FlatRep2FastWs)));
                    if (ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                    FlatDec6WorkerWs* fb_ws = nullptr;
                    if (!rp->comp[0].fast_2plane || !rp->comp[1].fast_2plane) {
                        fb_ws = reinterpret_cast<FlatDec6WorkerWs*>(
                            arena_alloc(arena, static_cast<std::size_t>(eff_w) * sizeof(FlatDec6WorkerWs)));
                        if (fb_ws == nullptr) return LYNX_WORKSPACE_TOO_SMALL;
                    }
                    uint8_t* dst1 = reconstructed_out[caller_idx_of[rp->f1]];
                    uint8_t* dst2 = reconstructed_out[caller_idx_of[rp->f2]];
                    if (eff_w <= 1u || exec == nullptr || exec->parallel_for == nullptr) {
                        const bool flat_pair10_1t_nt =
                            allow_stream && (plan->k == 10u) && (plan->isa == LYNX_ISA_AVX512_GFNI) &&
                            (plan->shard_bytes >= 524288u);
                        const bool s0 = stream_out || (flat_pair10_1t_nt && rp->comp[0].has_pair10_fast);
                        const bool s1 = stream_out || (flat_pair10_1t_nt && rp->comp[1].has_pair10_fast);
                        flat64_repair2_comp_range(plan, *rp, 0u, slot_ptrs, dst1, dst2, 0u,      L6, 0u, L6, &ws[0], fb_ws, s0);
                        flat64_repair2_comp_range(plan, *rp, 1u, slot_ptrs, dst1, dst2, 6u * L6, L4, 0u, L4, &ws[0], fb_ws, s1);
                    } else {
                        FlatRep2TaskCtx ctx{plan, rp, slot_ptrs, dst1, dst2, ws, fb_ws, L6, L4, su, n6, n_tot, stream_out, eff_w, 0u};
                        exec->parallel_for(exec->ctx, eff_w, n_tot, &flat64_rep2_task, &ctx);
                        if (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) return LYNX_INVALID_ARGUMENT;
                    }
                    return LYNX_SUCCESS;
                }
            }
        }
        arena.off = saved_off;
        for (uint32_t h = 0u; h < plan->n; ++h) {
            if (!chosen_surv[h]) bind_node_slots(h, nullptr);
        }
    }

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
            SharedDec6TaskCtx ctx{plan, pl, slot_ptrs, out6, ws, su, n_units, stream_out, eff_w, 0u};
            exec->parallel_for(exec->ctx, eff_w, n_units, &shared16_decode6_task, &ctx);
            if (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) return LYNX_INVALID_ARGUMENT;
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
        FlatDec6TaskCtx ctx{plan, pl, surv_ptrs, out6, ws, L6, L4, su, n6, n_tot, stream_out, eff_w, 0u};
        exec->parallel_for(exec->ctx, eff_w, n_tot, &flat64_decode6_task, &ctx);
        if (LYNX_ATOMIC_LOAD_U32_RELAXED(&ctx.bad_worker) != 0u) return LYNX_INVALID_ARGUMENT;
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
            plan->wire_hash, auth, data_ro, plan->k, sb, exec, plan->isa);
    }
    return LYNX_SUCCESS;
}

// Ten base blocks greedily covering translation orbits of triples in Z/30.
// Shortening intersects each block with the real nodes. Pad to six with
// arbitrary real nodes, which cannot remove a covered triple.
uint32_t clay_r6_triple_cover(uint32_t n, uint32_t trial) noexcept {
    // Seed with three adjacent data and three parity nodes. This
    // preserves the inexpensive first trial of lexicographic search.
    static constexpr uint8_t blocks[][6] = {
        {0, 1, 2, 24, 25, 26},
        {0, 2, 12, 18, 22, 27},
        {0, 2, 4, 16, 19, 23},
        {0, 1, 4, 12, 20, 21},
        {0, 3, 6, 12, 17, 23},
        {0, 1, 5, 18, 19, 27},
        {0, 1, 3, 10, 16, 24},
        {0, 2, 4, 7, 20, 25},
        {0, 2, 4, 10, 13, 27},
        {0, 1, 5, 15, 22, 28},
    };
    static_assert(sizeof(blocks) / sizeof(blocks[0]) * 30u == kTripleCoverCount);
    uint32_t mask = 0, count = 0;
    for (uint32_t base : blocks[trial % 10u]) {
        const uint32_t node = (base + trial / 10u) % 30u;
        if (node < n) {
            mask |= 1u << node;
            ++count;
        }
    }
    if (count < 3u) return 0;
    for (uint32_t i = 0; count < 6u; ++i) {
        if (mask & (1u << i)) continue;
        mask |= 1u << i;
        ++count;
    }
    return mask;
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
        constexpr std::size_t kCmpChunk = 4096u;
        for (uint32_t r = 0u; r < 6u && !found_diff; ++r) {
            const uint8_t* p_rx = shards[plan->k + r];
            for (std::size_t base = 0u; base < sb; base += kCmpChunk) {
                const std::size_t clen = (sb - base < kCmpChunk) ? (sb - base) : kCmpChunk;
                if (std::memcmp(staged[r] + base, p_rx + base, clen) != 0) {
                    for (std::size_t pos = base; pos < base + clen; ++pos) {
                        if (staged[r][pos] != p_rx[pos]) {
                            push_witness(extract_witness(pos));
                            found_diff = true;
                            break;
                        }
                    }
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

    const auto popcount6 = [](uint32_t mask) noexcept {
        uint32_t count = 0;
        for (; mask; mask &= mask - 1u) ++count;
        return count;
    };
    // Keep singleton and pair passes. Their smaller data complements
    // are much cheaper to solve than arbitrary six-node complements.
    for (uint32_t e_sz = (num_erased ? 0u : 1u); e_sz <= max_e; ++e_sz) {
        const bool cover = e_sz == 3u;
        const uint32_t trials = cover ? kTripleCoverCount : (e_sz ? n_surv : 1u);
        for (uint32_t i0 = 0; i0 < trials; ++i0) {
            const uint32_t last = e_sz == 2u ? n_surv : 1u;
            for (uint32_t i1 = e_sz == 2u ? i0 + 1u : 0u; i1 < last; ++i1) {
                arena.off = loop_arena_off;
                bool in_u[kClayR6MaxN]{};
                if (cover) {
                    const uint32_t mask = clay_r6_triple_cover(plan->n, i0);
                    if (!mask) continue;
                    for (uint32_t h = 0; h < plan->n; ++h) in_u[h] = (mask & (1u << h)) != 0;
                } else {
                    for (uint32_t ei = 0; ei < num_erased; ++ei) in_u[erased_nodes[ei]] = true;
                    if (e_sz) in_u[surv_list[i0]] = true;
                    if (e_sz == 2u) in_u[surv_list[i1]] = true;
                }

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
                        e_is_check[ec] = cover || !in_u[h];
                        ++ec;
                    }
                }
                if (ec != 6u) continue;

                if (is_shared) {
                    if (!build_shared16_dec6_plan(plan, E6_m, s_pl, arena)) continue;

                    uint8_t* wit_out[6]{};
                    for (uint32_t e = 0u; e < 6u; ++e) wit_out[e] = e_is_check[e] ? staged[e] : nullptr;

                    bool wit_ok = true;
                    uint32_t disagreements = 0;
                    for (uint32_t wi = 0u; wi < num_wit && wit_ok; ++wi) {
                        const std::size_t boff = witnesses[wi].b_off;
                        shared16_decode6_range(plan, *s_pl, slot_ptrs, wit_out, boff, boff + su, s_ws, false);
                        for (uint32_t e = 0u; e < 6u && wit_ok; ++e) {
                            if (!e_is_check[e]) continue;
                            const uint32_t h = E6_ext[e];
                            for (uint32_t ps = 0u; ps < 16u; ++ps) {
                                const std::size_t off = static_cast<std::size_t>(ps) * L16 + boff;
                                if (std::memcmp(staged[e] + off, shards[h] + off, su) != 0) {
                                    disagreements |= 1u << e;
                                    wit_ok = cover && popcount6(disagreements) <= 3u;
                                    break;
                                }
                            }
                        }
                    }
                    if (!wit_ok) continue;

                    shared16_decode6_range(plan, *s_pl, slot_ptrs, staged, 0u, L16, s_ws, false);
                } else {
                    // The two uncoupled Flat components have independent
                    // matrix inverses. For multi-error trials build only those
                    // needed to reject it on the observed syndrome slices.
                    uint32_t components = e_sz >= 2u && !num_erased ? 0u : 3u;
                    for (uint32_t w = 0; w < num_wit; ++w)
                        components |= 1u << witnesses[w].ci;
                    if (!build_flat64_dec6_plan(plan, E6_ext, f_pl, arena, components)) continue;

                    for (uint32_t f = 0u; f < plan->k; ++f) {
                        const uint32_t h = f_pl->FE[f];
                        for (uint32_t p = 0u; p < 10u; ++p) surv_ptrs[f * 10u + p] = slot_ptrs[h * 10u + p];
                    }
                    uint8_t* wit_out[6]{};
                    for (uint32_t e = 0u; e < 6u; ++e) wit_out[e] = e_is_check[e] ? staged[e] : nullptr;

                    bool wit_ok = true;
                    uint32_t disagreements = 0;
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
                                    disagreements |= 1u << e;
                                    wit_ok = cover && popcount6(disagreements) <= 3u;
                                    break;
                                }
                            }
                        }
                    }
                    if (!wit_ok) continue;

                    if (components != 3u) {
                        arena.off = loop_arena_off;
                        if (!build_flat64_dec6_plan(plan, E6_ext, f_pl, arena, 3u ^ components)) continue;
                    }
                    flat64_decode6_comp_range(plan, *f_pl, 0u, surv_ptrs, staged, 0u,      L6, 0u, L6, f_ws, false);
                    flat64_decode6_comp_range(plan, *f_pl, 1u, surv_ptrs, staged, 6u * L6, L4, 0u, L4, f_ws, false);
                }

                // The complement fixes a unique MDS codeword. Compare every
                // byte of all six reconstructed nodes before publishing any.
                // The API also replays parity and optional authentication.
                uint32_t actual_errs[3]{};
                uint32_t actual_cnt = 0;
                bool full_ok = true;
                for (uint32_t e = 0; e < 6u; ++e) {
                    const uint32_t h = E6_ext[e];
                    if (is_erased[h] || std::memcmp(staged[e], shards[h], sb) == 0) continue;
                    if ((!cover && e_is_check[e]) || actual_cnt == max_e) {
                        std::size_t pos = 0;
                        while (staged[e][pos] == shards[h][pos]) ++pos;
                        push_witness(extract_witness(pos));
                        full_ok = false;
                        break;
                    }
                    actual_errs[actual_cnt++] = h;
                }
                if (!full_ok || 2u * actual_cnt + num_erased > 6u) continue;
                for (uint32_t e = 0; e < 6u; ++e) {
                    const uint32_t h = E6_ext[e];
                    if (!e_is_check[e] || (cover && std::memcmp(shards[h], staged[e], sb) != 0))
                        std::memcpy(shards[h], staged[e], sb);
                }
                for (uint32_t i = 0; i < actual_cnt; ++i) out_error_nodes[i] = actual_errs[i];
                *out_num_errors = actual_cnt;
                return LYNX_SUCCESS;
            }
        }
    }

    return LYNX_UNCORRECTABLE;
}

} // namespace lynx_clay_r6
