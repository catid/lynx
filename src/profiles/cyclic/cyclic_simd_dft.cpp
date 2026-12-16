// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Track C1/Cycle-1 7-ISA SIMD Backend for Profiles 201 (LYNX_PROFILE_CYCLIC_DFT_G3)
// and 202 (LYNX_PROFILE_CYCLIC_DFT_G4).
//
// Strictly BASELINE TU (literal 0 SIMD, 0 .init_array, 0 COMDAT/weak FUNC, +0 B ws):
// - Group-factorized 15-subpacket fiber closure reads each data shard once per strip in encode,
//   single-node repair, fast-WS verify, and multi-erasure decode with 0 inner /15 divisions.
// - Multi-row-packed ping-pong 2D/3D DFT uses 15x15 kt.gf8_mul_add_batch (0 line_buf memcpy,
//   1 forward + 1 inverse DFT across all e rows at packed vector width).
// - Single-node repair processes each foreign helper subpacket once via 15x(cnt_g) gf8_mul_add_batch
//   directly into 15 pairwise-disjoint target subpackets.

#ifndef LYNX_ENFORCE_BASELINE_TU
#  define LYNX_ENFORCE_BASELINE_TU 1
#endif

#include "cyclic_simd_internal.hpp"

#include <string.h>

namespace lynx {
namespace cyclic {
namespace detail {

namespace {

static constexpr size_t kDftEncStripBytes = 256u;
static constexpr size_t kDftVerStripBytes = 256u;

constexpr uint8_t dft_gf8_mul_ce(uint8_t a, uint8_t b) noexcept {
    uint8_t p = 0u;
    uint8_t aa = a;
    uint8_t bb = b;
    for (int i = 0; i < 8; ++i) {
        if ((bb & 1u) != 0u) {
            p = static_cast<uint8_t>(p ^ aa);
        }
        const uint8_t hi = static_cast<uint8_t>(aa & 0x80u);
        aa = static_cast<uint8_t>(aa << 1u);
        if (hi != 0u) {
            aa = static_cast<uint8_t>(aa ^ 0x1Du);
        }
        bb = static_cast<uint8_t>(bb >> 1u);
    }
    return p;
}

struct DftOmega15Simd {
    uint8_t pow[15];
    uint8_t f15_fwd[15u * 15u];
    uint8_t f15_inv[15u * 15u];
    uint8_t w3;
    uint8_t w5_zeta[4];
};

constexpr DftOmega15Simd make_omega15_simd() noexcept {
    DftOmega15Simd t{};
    uint8_t cur = 1u;
    for (uint32_t i = 0u; i < 15u; ++i) {
        t.pow[i] = cur;
        cur = dft_gf8_mul_ce(cur, kGf8Omega15);
    }
    for (uint32_t k = 0u; k < 15u; ++k) {
        for (uint32_t n = 0u; n < 15u; ++n) {
            const uint32_t kn = (k * n) % 15u;
            t.f15_fwd[k * 15u + n] = t.pow[kn];
            t.f15_inv[k * 15u + n] = t.pow[(15u - kn) % 15u];
        }
    }
    t.w3 = t.pow[5];
    const uint8_t b0 = t.pow[3];
    const uint8_t b1 = t.pow[6];
    const uint8_t b2 = t.pow[12];
    const uint8_t b3 = t.pow[9];
    t.w5_zeta[0] = static_cast<uint8_t>(b0 ^ b1 ^ b2 ^ b3);
    t.w5_zeta[1] = static_cast<uint8_t>(b1 ^ b3);
    t.w5_zeta[2] = static_cast<uint8_t>(b2 ^ b3);
    t.w5_zeta[3] = b3;
    return t;
}

constexpr DftOmega15Simd kOm15 = make_omega15_simd();

// O(e^2) exact Vandermonde inverse V^{-1} over GF(2^8), where V[r][c] = x[c]^r.
bool gf8_vander_inv(const uint8_t* x, uint32_t e, uint8_t* inv) noexcept {
    uint8_t poly[kDftMaxGroupSize + 1u];
    uint8_t q[kDftMaxGroupSize];
    poly[0] = 1u;
    for (uint32_t m = 0u; m < e; ++m) {
        poly[m + 1u] = 1u;
        const uint8_t xm = x[m];
        for (uint32_t k = m; k > 0u; --k) {
            poly[k] = static_cast<uint8_t>(poly[k - 1u] ^ gf8_mul(xm, poly[k]));
        }
        poly[0] = gf8_mul(xm, poly[0]);
    }
    for (uint32_t c = 0u; c < e; ++c) {
        const uint8_t xc = x[c];
        q[e - 1u] = 1u;
        uint8_t denom = 1u;
        for (uint32_t k = e - 1u; k > 0u; --k) {
            q[k - 1u] = static_cast<uint8_t>(poly[k] ^ gf8_mul(xc, q[k]));
            denom = static_cast<uint8_t>(gf8_mul(denom, xc) ^ q[k - 1u]);
        }
        if (denom == 0u) {
            return false;
        }
        const uint8_t inv_d = gf8_inv(denom);
        uint8_t* row = inv + static_cast<size_t>(c) * e;
        for (uint32_t r = 0u; r < e; ++r) {
            row[r] = gf8_mul(q[r], inv_d);
        }
    }
    return true;
}

inline uint32_t log_of_phys_fast(const DftPlan& plan, uint32_t grp, uint32_t phys) noexcept {
    if (plan.layout == static_cast<uint32_t>(LYNX_LAYOUT_LINEAR)) {
        return phys;
    }
    return dft_logical_of_phys(plan, grp, phys);
}

// Vectorized 20-mul Good-Thomas PFA-15 (3x5, 11.25x fewer GF8 muls than dense 15x15!)
// Used on non-GFNI ISAs (SCALAR..AVX512); scratch requires `20 * len` bytes.
void dft15_pfa20_line(const lynx_internal::KernelTable& kt,
                      bool                              inverse,
                      const uint8_t* const              in_p[15],
                      uint8_t* const                    out_p[15],
                      size_t                            len,
                      uint8_t*                          scratch) noexcept {
    uint8_t* tmp = scratch;            // 15 * len
    uint8_t* w   = scratch + 15u * len; // 5 * len
    uint8_t* u0  = w + 0u * len;
    uint8_t* u1  = w + 1u * len;
    uint8_t* u2  = w + 2u * len;
    uint8_t* u3  = w + 3u * len;
    uint8_t* u4  = w + 4u * len;

    // 1. Five 3-point DFTs (1 mul each = 5 muls total!): n = (5*n3 + 3*n5) % 15
    for (uint32_t n5 = 0u; n5 < 5u; ++n5) {
        const uint8_t* x0 = in_p[(3u * n5) % 15u];
        const uint8_t* x1 = in_p[(5u + 3u * n5) % 15u];
        const uint8_t* x2 = in_p[(10u + 3u * n5) % 15u];
        uint8_t* y0 = tmp + static_cast<size_t>(n5) * len;
        uint8_t* y1 = tmp + static_cast<size_t>(5u + n5) * len;
        uint8_t* y2 = tmp + static_cast<size_t>(10u + n5) * len;
        kt.xor_diff(x1, x2, u0, len);         // s = x1 ^ x2
        kt.xor_diff(x0, u0, y0, len);         // y0 = x0 ^ s
        kt.gf8_mul(u1, u0, kOm15.w3, len);    // w3 * s
        const uint8_t* s3[3] = {x0, x2, u1};
        kt.xor_multi_region(y1, s3, 3u, len, false); // y1 = x0 ^ x2 ^ w3*s
        kt.xor_diff(y1, u0, y2, len);         // y2 = y1 ^ s
    }

    // 2. Three 5-point Rader-Zeta DFTs (5 muls each = 15 muls total!):
    //    k = (10*k3 + 6*k5) % 15 for forward; inverse maps k -> (15 - k) % 15!
    const uint8_t W1 = kOm15.w5_zeta[1];
    const uint8_t W2 = kOm15.w5_zeta[2];
    const uint8_t W3 = kOm15.w5_zeta[3];
    const uint8_t W12 = static_cast<uint8_t>(W1 ^ W2);
    for (uint32_t k3 = 0u; k3 < 3u; ++k3) {
        const uint8_t* x0 = tmp + static_cast<size_t>(k3 * 5u + 0u) * len;
        const uint8_t* a0 = tmp + static_cast<size_t>(k3 * 5u + 1u) * len;
        const uint8_t* a1 = tmp + static_cast<size_t>(k3 * 5u + 3u) * len;
        const uint8_t* a2 = tmp + static_cast<size_t>(k3 * 5u + 4u) * len;
        const uint8_t* a3 = tmp + static_cast<size_t>(k3 * 5u + 2u) * len;

        uint32_t oidx[5];
        for (uint32_t k5 = 0u; k5 < 5u; ++k5) {
            const uint32_t kf = (10u * k3 + 6u * k5) % 15u;
            oidx[k5] = inverse ? ((15u - kf) % 15u) : kf;
        }
        uint8_t* y0 = out_p[oidx[0]];
        uint8_t* y1 = out_p[oidx[1]];
        uint8_t* y2 = out_p[oidx[2]];
        uint8_t* y3 = out_p[oidx[3]];
        uint8_t* y4 = out_p[oidx[4]];

        // Forward 2-bit Zeta into y0..y3 (using u0..u4 as scratch):
        // A0 = a0^a1^a2^a3 (in y1), A1 = a1^a3 (in y2), A2 = a2^a3 (in y4), A3 = a3
        const uint8_t* sa[4] = {a0, a1, a2, a3};
        kt.xor_multi_region(y1, sa, 4u, len, false); // A0
        kt.xor_diff(a1, a3, y2, len);                // A1
        kt.xor_diff(a2, a3, y4, len);                // A2
        kt.xor_diff(x0, y1, y0, len);                // final y[0] = x0 ^ A0!

        // 5 GF8 multiplies: p0=A0*W1, p1=A1*W2, p2=(A0^A1)*(W1^W2), p3=A0*W3, p4=A2*W1
        kt.gf8_mul(u0, y1, W1, len);                 // p0
        kt.gf8_mul(u1, y2, W2, len);                 // p1
        kt.xor_diff(y1, y2, u4, len);                // A0 ^ A1
        kt.gf8_mul(u2, u4, W12, len);                // p2
        kt.gf8_mul(u3, y1, W3, len);                 // p3
        kt.gf8_mul(u4, y4, W1, len);                 // p4

        // C0 = A0 (already in y1)
        // C1 = A1 ^ p0 (in y2)
        kt.xor_acc(y2, u0, len);
        // C2 = A2 ^ p2 ^ p0 ^ p1 (in y4)
        const uint8_t* sc2[3] = {u2, u0, u1};
        kt.xor_multi_region(y4, sc2, 3u, len, true);
        // C3 = a3 ^ p3 ^ p1 ^ p4 ^ x0 (in y3 = final z3!)
        const uint8_t* sc3[5] = {a3, u3, u1, u4, x0};
        kt.xor_multi_region(y3, sc3, 5u, len, false);

        // Inverse 2-bit Superset-Zeta:
        // z0 = (C0^C2) ^ (C1^C3) -> y1
        // z1 = C1 ^ C3           -> y2
        // z2 = C2 ^ C3           -> y4
        // z3 = C3                -> y3 (already in place!)
        kt.xor_acc(y2, y3, len);                     // z1 = C1 ^ C3
        kt.xor_acc(y4, y3, len);                     // z2 = C2 ^ C3
        // Note: z0 = C0 ^ C2 ^ C1 ^ C3 = C0 ^ (C2^C3) ^ (C1^C3) ^ C3 = y1 ^ y4 ^ y2 ^ y3!
        const uint8_t* sz0[3] = {y4, y2, y3};
        kt.xor_multi_region(y1, sz0, 3u, len, true);
    }
}

inline size_t align64(size_t n) noexcept {
    return (n + 63u) & ~size_t{63u};
}

inline size_t dft_dec_legacy_stride(const DftPlan& plan) noexcept {
    if (plan.dims == 2u) {
        return 64u;
    }
    return (plan.r <= 20u) ? 32u : 16u;
}

inline void unpack_coords(uint32_t dims, uint32_t w, uint32_t z[3]) noexcept {
    z[0] = w % kDftM;
    const uint32_t q = w / kDftM;
    z[1] = q % kDftM;
    z[2] = (dims == 3u) ? (q / kDftM) : 0u;
}

inline uint32_t pack_coords(uint32_t dims, const uint32_t z[3]) noexcept {
    if (dims == 2u) {
        return z[1] * kDftM + z[0];
    }
    return (z[2] * kDftM + z[1]) * kDftM + z[0];
}

inline uint8_t freq_eval_point(const DftPlan& plan,
                               uint32_t node,
                               const uint32_t k_coords[3]) noexcept {
    const uint32_t grp = plan.node_group[node];
    if (grp >= plan.dims) {
        return plan.beta[node];
    }
    const uint32_t neg_k = (kDftM - k_coords[grp]) % kDftM;
    return gf8_mul(plan.beta[node], kOm15.pow[neg_k]);
}

inline uint32_t phys_of_log_fast(const DftPlan& plan, uint32_t grp, uint32_t w) noexcept {
    if (plan.layout == static_cast<uint32_t>(LYNX_LAYOUT_LINEAR)) {
        return w;
    }
    return dft_phys_of_logical(plan, grp, w);
}

// Check whether buffer [0..len) is all zero using 64-bit word loads (strictly baseline).
bool is_all_zero_u8(const uint8_t* p, size_t len) noexcept {
    size_t i = 0u;
    uint64_t acc = 0u;
    for (; i + 8u <= len; i += 8u) {
        uint64_t v = 0u;
        memcpy(&v, p + i, 8u);
        acc |= v;
    }
    if (acc != 0u) {
        return false;
    }
    uint8_t tail = 0u;
    for (; i < len; ++i) {
        tail = static_cast<uint8_t>(tail | p[i]);
    }
    return tail == 0u;
}

// Multi-row-packed axis-pruned (g-1)-D ping-pong DFT over (Z/15Z)^dims!
// Runs ONLY along axes where `(active_axes & (1u << ax)) != 0u`.
// On GFNI ISAs uses 15x15 kt.gf8_mul_add_batch; on non-GFNI ISAs (SCALAR..AVX512) uses exact
// 20-mul Good-Thomas PFA-15 (11.25x fewer GF8 muls!) when `pfa_scratch != nullptr`.
uint8_t* dft_nd_packed_pingpong(uint32_t                          dims,
                                bool                              inverse,
                                uint32_t                          active_axes,
                                const lynx_internal::KernelTable& kt,
                                uint8_t*                          bufA,
                                uint8_t*                          bufB,
                                size_t                            packed_len,
                                uint8_t*                          pfa_scratch) noexcept {
    const uint8_t* const f15 = inverse ? kOm15.f15_inv : kOm15.f15_fwd;
    const uint32_t alpha = (dims == 2u) ? kDftAlphaG3 : kDftAlphaG4;
    const uint8_t* in_p[15];
    uint8_t* out_p[15];
    uint8_t* cur_in  = bufA;
    uint8_t* cur_out = bufB;

    auto run_line = [&]() noexcept {
        if (kt.dft15_pfa != nullptr) {
            kt.dft15_pfa(inverse, in_p, out_p, packed_len);
        } else if (pfa_scratch != nullptr) {
            dft15_pfa20_line(kt, inverse, in_p, out_p, packed_len, pfa_scratch);
        } else {
            kt.gf8_mul_add_batch(f15, 15u, 15u, in_p, out_p, packed_len, false);
        }
    };

    // Axis 0
    if ((active_axes & 1u) != 0u) {
        for (uint32_t base = 0u; base < alpha; base += kDftM) {
            for (uint32_t z0 = 0u; z0 < kDftM; ++z0) {
                const size_t off = static_cast<size_t>(base + z0) * packed_len;
                in_p[z0]  = cur_in + off;
                out_p[z0] = cur_out + off;
            }
            run_line();
        }
        uint8_t* t = cur_in; cur_in = cur_out; cur_out = t;
    }

    // Axis 1
    if ((active_axes & 2u) != 0u) {
        const uint32_t z2_lim = (dims == 2u) ? 1u : kDftM;
        for (uint32_t z2 = 0u; z2 < z2_lim; ++z2) {
            const uint32_t plane = z2 * (kDftM * kDftM);
            for (uint32_t z0 = 0u; z0 < kDftM; ++z0) {
                for (uint32_t z1 = 0u; z1 < kDftM; ++z1) {
                    const size_t off = static_cast<size_t>(plane + z1 * kDftM + z0) * packed_len;
                    in_p[z1]  = cur_in + off;
                    out_p[z1] = cur_out + off;
                }
                run_line();
            }
        }
        uint8_t* t = cur_in; cur_in = cur_out; cur_out = t;
    }

    // Axis 2 (G4 only)
    if (dims == 3u && (active_axes & 4u) != 0u) {
        for (uint32_t xy = 0u; xy < kDftAlphaG3; ++xy) {
            for (uint32_t z2 = 0u; z2 < kDftM; ++z2) {
                const size_t off = static_cast<size_t>(z2 * kDftAlphaG3 + xy) * packed_len;
                in_p[z2]  = cur_in + off;
                out_p[z2] = cur_out + off;
            }
            run_line();
        }
        uint8_t* t = cur_in; cur_in = cur_out; cur_out = t;
    }

    return cur_in;
}

// Helper: partition a set of active nodes into per-group node lists + packed Vandermonde beta^row matrices.
// Since sum_g cnt[g] <= kMaxNodes (256), packing all groups sequentially into `mat_pool` cuts
// stack usage from ~37 KiB down to ~9.3 KiB!
static constexpr uint32_t kDftMaxTotalNodes = kDftMaxGroups * kDftMaxGroupSize; // 4 * 30 = 120

struct DftGroupPartition {
    uint8_t        nodes[kDftMaxGroups][kDftMaxGroupSize];
    uint32_t       cnt[kDftMaxGroups];
    const uint8_t* mat[kDftMaxGroups];
    uint8_t        mat_pool[kDftMaxGroupSize * kDftMaxTotalNodes]; // [row * cnt + ci] = beta^row (3,600 B)
};

void build_group_partition(const DftPlan& plan,
                           uint32_t       node_limit,
                           const uint8_t* skip_mask, // nullable
                           uint32_t       num_rows,
                           DftGroupPartition* out) noexcept {
    for (uint32_t g = 0u; g < kDftMaxGroups; ++g) {
        out->cnt[g] = 0u;
        out->mat[g] = out->mat_pool;
    }
    for (uint32_t j = 0u; j < node_limit; ++j) {
        if (skip_mask != nullptr && skip_mask[j] != 0u) {
            continue;
        }
        const uint32_t gj = plan.node_group[j];
        if (gj >= kDftMaxGroups || out->cnt[gj] >= kDftMaxGroupSize) {
            continue;
        }
        const uint32_t ci = out->cnt[gj]++;
        out->nodes[gj][ci] = static_cast<uint8_t>(j);
    }
    size_t pool_off = 0u;
    for (uint32_t g = 0u; g <= plan.dims; ++g) {
        const uint32_t cg = out->cnt[g];
        uint8_t* dst = out->mat_pool + pool_off;
        out->mat[g] = dst;
        for (uint32_t ci = 0u; ci < cg; ++ci) {
            const uint8_t b = plan.beta[out->nodes[g][ci]];
            uint8_t cur = 1u;
            for (uint32_t row = 0u; row < num_rows; ++row) {
                dst[static_cast<size_t>(row) * cg + ci] = cur;
                cur = gf8_mul(cur, b);
            }
        }
        pool_off += static_cast<size_t>(num_rows) * static_cast<size_t>(cg);
    }
}

// A4.2 (Y10 Phase 1/2): 2-coset Good-Thomas 3x5 PFA 16-row group evaluator (70 muls vs 320..432 muls!).
struct DftGroupCoset16Plan {
    int16_t ci_of_slot[2][kDftM]; // index ci in [0..cg-1], or -1 if empty
    uint8_t mu_pow[2][16];        // mu_{g,q}^row for row = 0..15
    bool    has_coset[2];
    bool    valid;
};

inline void build_dft_group_coset16_plan(const DftPlan&         plan,
                                         uint32_t               g,
                                         uint32_t               cg,
                                         const uint8_t*         nodes_g,
                                         uint32_t               num_rows,
                                         DftGroupCoset16Plan*   out) noexcept {
    out->valid = false;
    if ((num_rows != 15u && num_rows != 16u) || cg < 8u || plan.group_size[g] > 30u) {
        return;
    }
    for (uint32_t q = 0u; q < 2u; ++q) {
        out->has_coset[q] = false;
        for (uint32_t s = 0u; s < kDftM; ++s) out->ci_of_slot[q][s] = -1;
        for (uint32_t r = 0u; r < 16u; ++r) out->mu_pow[q][r] = 0u;
    }
    for (uint32_t ci = 0u; ci < cg; ++ci) {
        const uint32_t node = nodes_g[ci];
        const uint32_t u    = plan.node_local[node];
        const uint32_t q    = u / kDftM;
        const uint32_t slot = u % kDftM;
        if (q >= 2u || out->ci_of_slot[q][slot] >= 0) {
            return;
        }
        out->ci_of_slot[q][slot] = static_cast<int16_t>(ci);
        out->has_coset[q] = true;
    }
    for (uint32_t q = 0u; q < 2u; ++q) {
        if (!out->has_coset[q]) continue;
        const uint8_t mu = gf8_pow(kGf8Gamma, 2u * g + q);
        uint8_t cur = 1u;
        for (uint32_t r = 0u; r < 16u; ++r) {
            out->mu_pow[q][r] = cur;
            cur = gf8_mul(cur, mu);
        }
    }
    out->valid = true;
}

// Evaluates 15 or 16 Vandermonde rows across `len` bytes using 256 B L1d strips & 1 shared coset buffer (~4.6 KiB frame).
LYNX_NOINLINE void eval_dft_group_coset16(const lynx_internal::KernelTable& kt,
                                          const DftGroupCoset16Plan&        cplan,
                                          uint32_t                          num_rows,
                                          const uint8_t* const*             in_ci,
                                          uint8_t* const*                   out_rows,
                                          size_t                            total_len,
                                          bool                              accumulate) noexcept {
    static constexpr size_t kStrip = 256u;
    alignas(64) uint8_t zero_s[kStrip] = {};
    alignas(64) uint8_t f_buf[kDftM * kStrip];

    uint8_t* f_p[kDftM];
    for (uint32_t r = 0u; r < kDftM; ++r) {
        f_p[r] = f_buf + static_cast<size_t>(r) * kStrip;
    }
    const uint8_t* in_q[kDftM];

    for (size_t off = 0u; off < total_len; off += kStrip) {
        const size_t len = (total_len - off < kStrip) ? (total_len - off) : kStrip;
        bool cur_acc = accumulate;
        for (uint32_t q = 0u; q < 2u; ++q) {
            if (!cplan.has_coset[q]) {
                continue;
            }
            for (uint32_t s = 0u; s < kDftM; ++s) {
                const int16_t ci = cplan.ci_of_slot[q][s];
                in_q[s] = (ci >= 0) ? (in_ci[ci] + off) : zero_s;
            }
            kt.dft15_pfa(false, in_q, f_p, len);
            if (cur_acc) kt.xor_acc(out_rows[0] + off, f_p[0], len);
            else         memcpy(out_rows[0] + off, f_p[0], len);
            for (uint32_t row = 1u; row < kDftM; ++row) {
                uint8_t* dst = out_rows[row] + off;
                if (cur_acc) kt.gf8_muladd(dst, f_p[row], cplan.mu_pow[q][row], len);
                else         kt.gf8_mul(dst, f_p[row], cplan.mu_pow[q][row], len);
            }
            if (num_rows == 16u) {
                uint8_t* dst15 = out_rows[15] + off;
                if (cur_acc) kt.gf8_muladd(dst15, f_p[0], cplan.mu_pow[q][15], len);
                else         kt.gf8_mul(dst15, f_p[0], cplan.mu_pow[q][15], len);
            }
            cur_acc = true;
        }
    }
}

// Inline strictly-baseline 64-bit word XOR accumulate for small scatter tiles (<= 256 B).
inline void xor_acc_small(uint8_t* dst, const uint8_t* src, size_t len) noexcept {
    size_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        uint64_t a = 0u;
        uint64_t b = 0u;
        memcpy(&a, dst + i, 8u);
        memcpy(&b, src + i, 8u);
        a ^= b;
        memcpy(dst + i, &a, 8u);
    }
    for (; i < len; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
    }
}

// Inline 64-bit word multi-stream XOR for SCALAR row-0 fast paths (avoids byte-loop dispatch!).
inline void xor_multi_scalar(uint8_t*              dst,
                             const uint8_t* const* srcs,
                             uint32_t              cnt,
                             size_t                len,
                             bool                  acc) noexcept {
    if (cnt == 0u) {
        if (!acc) {
            memset(dst, 0, len);
        }
        return;
    }
    uint32_t s0 = 0u;
    if (!acc) {
        memcpy(dst, srcs[0], len);
        s0 = 1u;
    }
    for (uint32_t i = s0; i < cnt; ++i) {
        xor_acc_small(dst, srcs[i], len);
    }
}

// Physical-batched syndrome assembly for small subpackets (off == 0, len == subpacket_bytes,
// num_rows * subpacket_bytes * 2 <= 8192): batches B >= 2 contiguous physical subpackets per
// group into ONE wide gf8_mul_add_batch call (8x-64x fewer calls on 202!), then scatters into out_buf!
LYNX_NOINLINE void assemble_syndromes_packed_batched(const DftPlan&                    plan,
                                                     const lynx_internal::KernelTable& kt,
                                                     const DftGroupPartition&          gp,
                                                     const uint8_t* const*             shards,
                                                     uint32_t                          num_rows,
                                                     size_t                            subpacket_bytes,
                                                     size_t                            row_stride,
                                                     uint8_t*                          out_buf,
                                                     uint8_t*                          tmp,
                                                     size_t                            tmp_bytes) noexcept {
    const uint8_t* in_p[kDftMaxGroupSize];
    uint8_t* tmp_p[kDftMaxGroupSize];

    const size_t w_stride = static_cast<size_t>(num_rows) * row_stride;
    const size_t eff_tmp = (tmp_bytes > 32768u) ? size_t{32768u} : tmp_bytes;
    const size_t row_cap = eff_tmp / static_cast<size_t>(num_rows);
    const uint32_t B = static_cast<uint32_t>(row_cap / subpacket_bytes);
    const size_t batch_row_stride = static_cast<size_t>(B) * subpacket_bytes;
    for (uint32_t row = 0u; row < num_rows; ++row) {
        tmp_p[row] = tmp + static_cast<size_t>(row) * batch_row_stride;
    }

    const bool allow_batched_coset = (kt.dft15_pfa != nullptr) &&
                                     (kt.isa != LYNX_ISA_AVX512_GFNI && kt.isa != LYNX_ISA_AVX2_GFNI);
    DftGroupCoset16Plan cplans[kDftMaxGroups];
    for (uint32_t g = 0u; g <= plan.dims; ++g) {
        if (allow_batched_coset) {
            build_dft_group_coset16_plan(plan, g, gp.cnt[g], gp.nodes[g], num_rows, &cplans[g]);
        } else {
            cplans[g].valid = false;
        }
    }

    // 1. Group same_g == plan.dims (shift == 0): initialize out_buf via sequential B-subpacket batches.
    const uint32_t same_g = plan.dims;
    const uint32_t same_cnt = gp.cnt[same_g];
    if (same_cnt > 0u) {
        for (uint32_t p0 = 0u; p0 < plan.alpha; p0 += B) {
            const uint32_t cnt = (plan.alpha - p0 < B) ? (plan.alpha - p0) : B;
            const size_t blen = static_cast<size_t>(cnt) * subpacket_bytes;
            const size_t soff = static_cast<size_t>(p0) * subpacket_bytes;
            for (uint32_t ci = 0u; ci < same_cnt; ++ci) {
                in_p[ci] = shards[gp.nodes[same_g][ci]] + soff;
            }
            if (cplans[same_g].valid) {
                eval_dft_group_coset16(kt, cplans[same_g], num_rows, in_p, tmp_p, blen, false);
            } else {
                kt.gf8_mul_add_batch(gp.mat[same_g], num_rows, same_cnt, in_p, tmp_p, blen, false);
            }
            for (uint32_t b = 0u; b < cnt; ++b) {
                const uint32_t w_src = log_of_phys_fast(plan, same_g, p0 + b);
                uint8_t* w_base = out_buf + static_cast<size_t>(w_src) * w_stride;
                const size_t boff = static_cast<size_t>(b) * subpacket_bytes;
                for (uint32_t row = 0u; row < num_rows; ++row) {
                    memcpy(w_base + static_cast<size_t>(row) * row_stride,
                           tmp_p[row] + boff, subpacket_bytes);
                }
            }
        }
    } else {
        memset(out_buf, 0, static_cast<size_t>(plan.alpha) * w_stride);
    }

    // 2. Off-groups g < plan.dims: strictly sequential 1x shard reads in B-subpacket batches!
    uint32_t row_shift[kDftMaxGroupSize];
    for (uint32_t row = 0u; row < num_rows; ++row) {
        row_shift[row] = row % kDftM;
    }

    for (uint32_t g = 0u; g < plan.dims; ++g) {
        const uint32_t cg = gp.cnt[g];
        if (cg == 0u) {
            continue;
        }
        for (uint32_t p0 = 0u; p0 < plan.alpha; p0 += B) {
            const uint32_t cnt = (plan.alpha - p0 < B) ? (plan.alpha - p0) : B;
            const size_t blen = static_cast<size_t>(cnt) * subpacket_bytes;
            const size_t soff = static_cast<size_t>(p0) * subpacket_bytes;
            for (uint32_t ci = 0u; ci < cg; ++ci) {
                in_p[ci] = shards[gp.nodes[g][ci]] + soff;
            }
            if (cplans[g].valid) {
                eval_dft_group_coset16(kt, cplans[g], num_rows, in_p, tmp_p, blen, false);
            } else {
                kt.gf8_mul_add_batch(gp.mat[g], num_rows, cg, in_p, tmp_p, blen, false);
            }
            for (uint32_t b = 0u; b < cnt; ++b) {
                const uint32_t w_src = log_of_phys_fast(plan, g, p0 + b);
                uint32_t z[3];
                unpack_coords(plan.dims, w_src, z);
                const size_t boff = static_cast<size_t>(b) * subpacket_bytes;
                for (uint32_t row = 0u; row < num_rows; ++row) {
                    const uint32_t sh = row_shift[row];
                    uint32_t zd[3] = {z[0], z[1], z[2]};
                    zd[g] = (z[g] >= sh) ? (z[g] - sh) : (z[g] + kDftM - sh);
                    const uint32_t w_dst = pack_coords(plan.dims, zd);
                    kt.xor_acc(out_buf + static_cast<size_t>(w_dst) * w_stride +
                                   static_cast<size_t>(row) * row_stride,
                               tmp_p[row] + boff, subpacket_bytes);
                }
            }
        }
    }
}

// Assemble spatial syndromes into `out_buf[w * num_rows * row_stride + row * row_stride + 0..len]`
// (each entry has `len` bytes) reading every active shard STRICTLY ONCE!
void assemble_syndromes_packed(const DftPlan&                    plan,
                               const lynx_internal::KernelTable& kt,
                               const DftGroupPartition&          gp,
                               const uint8_t* const*             shards,
                               uint32_t                          num_rows,
                               size_t                            subpacket_bytes,
                               size_t                            off,
                               size_t                            len,
                               size_t                            row_stride,
                               uint8_t*                          out_buf,
                               uint8_t*                          batch_scratch = nullptr,
                               size_t                            batch_scratch_bytes = 0u) noexcept {
    const size_t min_batch_b = subpacket_bytes * static_cast<size_t>(num_rows) * 2u;
    if (off == 0u && len == subpacket_bytes && num_rows > 0u &&
        batch_scratch != nullptr && batch_scratch_bytes >= min_batch_b && min_batch_b <= 32768u) {
        assemble_syndromes_packed_batched(plan, kt, gp, shards, num_rows,
                                          subpacket_bytes, row_stride, out_buf,
                                          batch_scratch, batch_scratch_bytes);
        return;
    }
    const size_t w_stride = static_cast<size_t>(num_rows) * row_stride;
    const uint8_t* in_p[kDftMaxGroupSize];
    uint8_t* dst_p[kDftMaxGroupSize];

    // 1. Group g == plan.dims (shift == 0 for every row!): initialize out_buf directly (acc = false).
    const bool allow_unbatched_coset = (kt.dft15_pfa != nullptr) &&
                                       (kt.isa != LYNX_ISA_AVX512_GFNI && kt.isa != LYNX_ISA_AVX2_GFNI);
    DftGroupCoset16Plan cplans[kDftMaxGroups];
    for (uint32_t g = 0u; g <= plan.dims; ++g) {
        if (allow_unbatched_coset) {
            build_dft_group_coset16_plan(plan, g, gp.cnt[g], gp.nodes[g], num_rows, &cplans[g]);
        } else {
            cplans[g].valid = false;
        }
    }
    const uint32_t same_g = plan.dims;
    const uint32_t same_cnt = gp.cnt[same_g];
    if (same_cnt > 0u) {
        for (uint32_t w = 0u; w < plan.alpha; ++w) {
            const size_t p_src_off = static_cast<size_t>(phys_of_log_fast(plan, same_g, w)) * subpacket_bytes + off;
            for (uint32_t ci = 0u; ci < same_cnt; ++ci) {
                in_p[ci] = shards[gp.nodes[same_g][ci]] + p_src_off;
            }
            uint8_t* w_base = out_buf + static_cast<size_t>(w) * w_stride;
            for (uint32_t row = 0u; row < num_rows; ++row) {
                dst_p[row] = w_base + static_cast<size_t>(row) * row_stride;
            }
            if (cplans[same_g].valid) {
                eval_dft_group_coset16(kt, cplans[same_g], num_rows, in_p, dst_p, len, false);
            } else {
                kt.gf8_mul_add_batch(gp.mat[same_g], num_rows, same_cnt, in_p, dst_p, len, false);
            }
        }
    } else {
        for (uint32_t w = 0u; w < plan.alpha; ++w) {
            uint8_t* w_base = out_buf + static_cast<size_t>(w) * w_stride;
            for (uint32_t row = 0u; row < num_rows; ++row) {
                memset(w_base + static_cast<size_t>(row) * row_stride, 0, len);
            }
        }
    }

    // 2. Off-groups g < plan.dims: 15-subpacket fiber closure along axis g (0 /15 divisions, 1x shard read!).
    uint32_t row_shift[kDftMaxGroupSize];
    for (uint32_t row = 0u; row < num_rows; ++row) {
        row_shift[row] = row % kDftM;
    }

    const uint32_t z2_lim = (plan.dims == 2u) ? 1u : kDftM;
    for (uint32_t g = 0u; g < plan.dims; ++g) {
        const uint32_t cg = gp.cnt[g];
        if (cg == 0u) {
            continue;
        }
        // Iterate over all fibers orthogonal to axis g.
        const uint32_t a1 = (g == 0u) ? 1u : 0u;
        const uint32_t a2 = (plan.dims == 2u) ? 2u : ((g == 2u) ? 1u : 2u);
        for (uint32_t c2 = 0u; c2 < z2_lim; ++c2) {
            for (uint32_t c1 = 0u; c1 < kDftM; ++c1) {
                uint32_t z[3] = {0u, 0u, 0u};
                z[a1] = c1;
                if (plan.dims == 3u) {
                    z[a2] = c2;
                }
                uint32_t w_line[kDftM];
                uint32_t p_src_line[kDftM];
                for (uint32_t zg = 0u; zg < kDftM; ++zg) {
                    z[g] = zg;
                    const uint32_t w = pack_coords(plan.dims, z);
                    w_line[zg] = w;
                    p_src_line[zg] = phys_of_log_fast(plan, g, w);
                }
                for (uint32_t z_src = 0u; z_src < kDftM; ++z_src) {
                    const size_t src_off = static_cast<size_t>(p_src_line[z_src]) * subpacket_bytes + off;
                    for (uint32_t ci = 0u; ci < cg; ++ci) {
                        in_p[ci] = shards[gp.nodes[g][ci]] + src_off;
                    }
                    for (uint32_t row = 0u; row < num_rows; ++row) {
                        const uint32_t sh = row_shift[row];
                        const uint32_t z_dst = (z_src >= sh) ? (z_src - sh) : (z_src + kDftM - sh);
                        dst_p[row] = out_buf + static_cast<size_t>(w_line[z_dst]) * w_stride +
                                     static_cast<size_t>(row) * row_stride;
                    }
                    if (cplans[g].valid) {
                        eval_dft_group_coset16(kt, cplans[g], num_rows, in_p, dst_p, len, true);
                    } else {
                        kt.gf8_mul_add_batch(gp.mat[g], num_rows, cg, in_p, dst_p, len, true);
                    }
                }
            }
        }
    }
}

// Build compact O(e^2) Vandermonde inverses ONLY for active frequency axes (`15^popcount(active_axes)`).
bool build_erasure_inverses_dft(const DftPlan&  plan,
                                const uint32_t* erasure_pos,
                                uint32_t        erasure_count,
                                uint32_t        active_axes,
                                uint8_t*        inv_tables) noexcept {
    uint32_t inv_count = 1u;
    for (uint32_t ax = 0u; ax < plan.dims; ++ax) {
        if ((active_axes & (1u << ax)) != 0u) {
            inv_count *= kDftM;
        }
    }
    const size_t mat_stride = static_cast<size_t>(erasure_count) * erasure_count;

    for (uint32_t inv_idx = 0u; inv_idx < inv_count; ++inv_idx) {
        uint32_t k_coords[3] = {0u, 0u, 0u};
        uint32_t rem = inv_idx;
        for (uint32_t ax_r = plan.dims; ax_r > 0u; --ax_r) {
            const uint32_t ax = ax_r - 1u;
            if ((active_axes & (1u << ax)) != 0u) {
                k_coords[ax] = rem % kDftM;
                rem /= kDftM;
            }
        }
        uint8_t x_e[kDftMaxGroupSize];
        for (uint32_t c = 0u; c < erasure_count; ++c) {
            x_e[c] = freq_eval_point(plan, erasure_pos[c], k_coords);
        }
        if (!gf8_vander_inv(x_e, erasure_count,
                            inv_tables + static_cast<size_t>(inv_idx) * mat_stride)) {
            return false;
        }
    }
    return true;
}

// Y9 + P3: 2-coset Good-Thomas 3x5 PFA foreign-group Phase-2 repair (34/68 muls vs 300..405 muls!).
// Strip-mined in <= 256 B L1d strips (< 8.5 KiB stack, +0 B workspace, works at ALL shard sizes!).
struct DftForeignCosetPlan {
    int16_t ci_of_slot[2][kDftM]; // helper index ci in [0, cg), or -1 if absent/erased
    uint8_t mu_pow[2][kDftM];     // mu_{g,q}^row for row = 0..14
    bool    has_coset[2];
    bool    valid;
};

inline void build_dft_foreign_coset_plan(const DftPlan&       plan,
                                         uint32_t             target,
                                         uint32_t             g,
                                         uint32_t             cg,
                                         const uint8_t*       g_nodes_g,
                                         DftForeignCosetPlan* out) noexcept {
    out->valid = false;
    if (plan.group_size[g] > 30u || cg == 0u) {
        return;
    }
    for (uint32_t q = 0u; q < 2u; ++q) {
        out->has_coset[q] = false;
        for (uint32_t s = 0u; s < kDftM; ++s) {
            out->ci_of_slot[q][s] = -1;
            out->mu_pow[q][s]     = 0u;
        }
    }
    const uint32_t a_star = plan.node_group[target];
    const uint32_t u_star = plan.node_local[target];
    const uint32_t c_star = 2u * a_star + (u_star / kDftM);
    const uint32_t t_star = u_star % kDftM;
    const uint8_t  inv_gc = gf8_inv(gf8_pow(kGf8Gamma, c_star));

    for (uint32_t ci = 0u; ci < cg; ++ci) {
        const uint32_t node = g_nodes_g[ci];
        const uint32_t u    = plan.node_local[node];
        const uint32_t q    = u / kDftM;
        if (q >= 2u) {
            return;
        }
        const uint32_t slot = (kDftM + (u % kDftM) - t_star) % kDftM;
        out->ci_of_slot[q][slot] = static_cast<int16_t>(ci);
        out->has_coset[q] = true;
    }
    for (uint32_t q = 0u; q < 2u; ++q) {
        if (!out->has_coset[q]) {
            continue;
        }
        const uint8_t mu = gf8_mul(gf8_pow(kGf8Gamma, 2u * g + q), inv_gc);
        uint8_t cur = 1u;
        for (uint32_t row = 0u; row < kDftM; ++row) {
            out->mu_pow[q][row] = cur;
            cur = gf8_mul(cur, mu);
        }
    }
    out->valid = true;
}

LYNX_NOINLINE void dft_repair_foreign_coset2_subpkt(const lynx_internal::KernelTable& kt,
                                                    const DftForeignCosetPlan&        cplan,
                                                    const uint8_t* const*             src_p,
                                                    uint8_t* const                    dst_p[kDftM],
                                                    size_t                            subpacket_bytes) noexcept {
    static constexpr size_t kStrip = 256u;
    alignas(64) uint8_t zero_s[kStrip] = {};
    alignas(64) uint8_t f0_buf[kDftM * kStrip];
    alignas(64) uint8_t f1_buf[kDftM * kStrip];

    uint8_t* f0_p[kDftM];
    uint8_t* f1_p[kDftM];
    for (uint32_t r = 0u; r < kDftM; ++r) {
        f0_p[r] = f0_buf + static_cast<size_t>(r) * kStrip;
        f1_p[r] = f1_buf + static_cast<size_t>(r) * kStrip;
    }
    const uint8_t* in0[kDftM];
    const uint8_t* in1[kDftM];

    for (size_t off = 0u; off < subpacket_bytes; off += kStrip) {
        const size_t len = (subpacket_bytes - off < kStrip) ? (subpacket_bytes - off) : kStrip;
        if (cplan.has_coset[0]) {
            for (uint32_t s = 0u; s < kDftM; ++s) {
                const int16_t ci = cplan.ci_of_slot[0][s];
                in0[s] = (ci >= 0) ? (src_p[ci] + off) : zero_s;
            }
            kt.dft15_pfa(false, in0, f0_p, len);
        }
        if (cplan.has_coset[1]) {
            for (uint32_t s = 0u; s < kDftM; ++s) {
                const int16_t ci = cplan.ci_of_slot[1][s];
                in1[s] = (ci >= 0) ? (src_p[ci] + off) : zero_s;
            }
            kt.dft15_pfa(false, in1, f1_p, len);
        }

        if (cplan.has_coset[0] && cplan.has_coset[1]) {
            const uint8_t* x2[2] = {f0_p[0], f1_p[0]};
            if (kt.isa == LYNX_ISA_SCALAR) {
                xor_multi_scalar(dst_p[0] + off, x2, 2u, len, true);
            } else {
                kt.xor_multi_region(dst_p[0] + off, x2, 2u, len, true);
            }
            for (uint32_t row = 1u; row < kDftM; ++row) {
                kt.gf8_muladd_2way(dst_p[row] + off,
                                   f0_p[row], cplan.mu_pow[0][row],
                                   f1_p[row], cplan.mu_pow[1][row], len);
            }
        } else if (cplan.has_coset[0]) {
            kt.xor_acc(dst_p[0] + off, f0_p[0], len);
            for (uint32_t row = 1u; row < kDftM; ++row) {
                kt.gf8_muladd(dst_p[row] + off, f0_p[row], cplan.mu_pow[0][row], len);
            }
        } else if (cplan.has_coset[1]) {
            kt.xor_acc(dst_p[0] + off, f1_p[0], len);
            for (uint32_t row = 1u; row < kDftM; ++row) {
                kt.gf8_muladd(dst_p[row] + off, f1_p[row], cplan.mu_pow[1][row], len);
            }
        }
    }
}

// Multi-subpacket batched 2-coset Phase-2 runner when subpacket_bytes <= 256 (packs B = 256 / subpacket_bytes
// sequential physical subpackets per PFA-15 call so 202 at small S gets BOTH 6x fewer muls AND batched SIMD!).
LYNX_NOINLINE void dft_repair_phase2_run_coset2_batched(const DftPlan&                    plan,
                                                        const lynx_internal::KernelTable& kt,
                                                        const DftForeignCosetPlan&        cplan,
                                                        uint32_t                          a_star,
                                                        uint32_t                          g,
                                                        const uint8_t* const*             run_base,
                                                        uint32_t                          r_start,
                                                        uint32_t                          r_cnt,
                                                        uint8_t*                          target_out,
                                                        size_t                            subpacket_bytes) noexcept {
    static constexpr size_t kStrip = 96u;  /* 31 * 96 = 2,976 B (< 3.4 KiB frame, B = 96/subpacket_bytes >= 1!) */
    alignas(64) uint8_t zero_s[kStrip] = {};
    alignas(64) uint8_t f_buf[kDftM * kStrip];
    alignas(64) uint8_t tmp_out[kDftM * kStrip];

    const uint32_t B = static_cast<uint32_t>(kStrip / subpacket_bytes);
    uint8_t* f_p[kDftM];
    uint8_t* to_p[kDftM];
    for (uint32_t r = 0u; r < kDftM; ++r) {
        f_p[r]  = f_buf   + static_cast<size_t>(r) * kStrip;
        to_p[r] = tmp_out + static_cast<size_t>(r) * kStrip;
    }
    const uint8_t* in_q[kDftM];

    for (uint32_t off_p = 0u; off_p < r_cnt; off_p += B) {
        const uint32_t cnt = (r_cnt - off_p < B) ? (r_cnt - off_p) : B;
        const size_t blen  = static_cast<size_t>(cnt) * subpacket_bytes;
        const size_t soff  = static_cast<size_t>(off_p) * subpacket_bytes;
        bool cur_acc = false;
        for (uint32_t q = 0u; q < 2u; ++q) {
            if (!cplan.has_coset[q]) continue;
            for (uint32_t s = 0u; s < kDftM; ++s) {
                const int16_t ci = cplan.ci_of_slot[q][s];
                in_q[s] = (ci >= 0) ? (run_base[ci] + soff) : zero_s;
            }
            kt.dft15_pfa(false, in_q, f_p, blen);
            if (cur_acc) kt.xor_acc(to_p[0], f_p[0], blen);
            else         memcpy(to_p[0], f_p[0], blen);
            for (uint32_t row = 1u; row < kDftM; ++row) {
                if (cur_acc) kt.gf8_muladd(to_p[row], f_p[row], cplan.mu_pow[q][row], blen);
                else         kt.gf8_mul(to_p[row], f_p[row], cplan.mu_pow[q][row], blen);
            }
            cur_acc = true;
        }
        for (uint32_t b = 0u; b < cnt; ++b) {
            const uint32_t p_src = r_start + off_p + b;
            const uint32_t ws_w  = log_of_phys_fast(plan, g, p_src);
            uint32_t zs[3];
            unpack_coords(plan.dims, ws_w, zs);
            const size_t boff = static_cast<size_t>(b) * subpacket_bytes;
            for (uint32_t row = 0u; row < kDftM; ++row) {
                uint32_t zt[3] = {zs[0], zs[1], zs[2]};
                if (a_star < plan.dims) {
                    zt[a_star] = row;
                    if (g < plan.dims) {
                        zt[g] = (zs[g] >= row) ? (zs[g] - row) : (zs[g] + kDftM - row);
                    }
                } else {
                    zt[g] = (zs[g] >= row) ? (zs[g] - row) : (zs[g] + kDftM - row);
                }
                const uint32_t p_dst = phys_of_log_fast(plan, a_star, pack_coords(plan.dims, zt));
                kt.xor_acc(target_out + static_cast<size_t>(p_dst) * subpacket_bytes,
                           to_p[row] + boff, subpacket_bytes);
            }
        }
    }
}

// Batched foreign-group Phase 2 for single-node repair (GRAY_BUCKET, subpacket_bytes <= 256,
// shards or contiguous helper spans): batches B = (8192 / 15) / subpacket_bytes sequential
// physical subpackets into ONE wide 15 x cg gf8_mul_add_batch call (8x fewer calls on 202!).
LYNX_NOINLINE void dft_repair_phase2_run_batched(const DftPlan&                    plan,
                                                 const lynx_internal::KernelTable& kt,
                                                 uint32_t                          a_star,
                                                 uint32_t                          g,
                                                 uint32_t                          cg,
                                                 const uint8_t*                    g_coef_g,
                                                 const uint8_t* const*             run_base,
                                                 uint32_t                          r_start,
                                                 uint32_t                          r_cnt,
                                                 uint8_t*                          target_out,
                                                 size_t                            subpacket_bytes) noexcept {
    static constexpr size_t kTmpBytes = 9600u;
    alignas(64) uint8_t tmp[kTmpBytes];
    const uint8_t* in_p[kDftMaxGroupSize];
    uint8_t* tmp_p[kDftM];

    const uint32_t B = static_cast<uint32_t>((kTmpBytes / kDftM) / subpacket_bytes);
    const size_t batch_row_stride = static_cast<size_t>(B) * subpacket_bytes;
    for (uint32_t row = 0u; row < kDftM; ++row) {
        tmp_p[row] = tmp + static_cast<size_t>(row) * batch_row_stride;
    }

    for (uint32_t off_p = 0u; off_p < r_cnt; off_p += B) {
        const uint32_t cnt = (r_cnt - off_p < B) ? (r_cnt - off_p) : B;
        const size_t blen = static_cast<size_t>(cnt) * subpacket_bytes;
        const size_t soff = static_cast<size_t>(off_p) * subpacket_bytes;
        for (uint32_t ci = 0u; ci < cg; ++ci) {
            in_p[ci] = run_base[ci] + soff;
        }
        if (kt.isa == LYNX_ISA_SCALAR) {
            xor_multi_scalar(tmp_p[0], in_p, cg, blen, false);
            kt.gf8_mul_add_batch(g_coef_g + cg, kDftM - 1u, cg, in_p, tmp_p + 1, blen, false);
        } else {
            kt.gf8_mul_add_batch(g_coef_g, kDftM, cg, in_p, tmp_p, blen, false);
        }
        for (uint32_t b = 0u; b < cnt; ++b) {
            const uint32_t p_src = r_start + off_p + b;
            const uint32_t ws_w = log_of_phys_fast(plan, g, p_src);
            uint32_t zs[3];
            unpack_coords(plan.dims, ws_w, zs);
            const size_t boff = static_cast<size_t>(b) * subpacket_bytes;
            for (uint32_t row = 0u; row < kDftM; ++row) {
                uint32_t zt[3] = {zs[0], zs[1], zs[2]};
                if (a_star < plan.dims) {
                    zt[a_star] = row;
                    if (g < plan.dims) {
                        zt[g] = (zs[g] >= row) ? (zs[g] - row) : (zs[g] + kDftM - row);
                    }
                } else {
                    zt[g] = (zs[g] >= row) ? (zs[g] - row) : (zs[g] + kDftM - row);
                }
                const uint32_t p_dst = phys_of_log_fast(plan, a_star, pack_coords(plan.dims, zt));
                uint8_t* dst_sub = target_out + static_cast<size_t>(p_dst) * subpacket_bytes;
                if (kt.isa == LYNX_ISA_SCALAR || subpacket_bytes <= 64u) {
                    xor_acc_small(dst_sub, tmp_p[row] + boff, subpacket_bytes);
                } else {
                    kt.xor_acc(dst_sub, tmp_p[row] + boff, subpacket_bytes);
                }
            }
        }
    }
}

LYNX_NOINLINE LynxResult dft_repair_verify_row15_witness(
    const DftPlan&                    plan,
    const lynx_internal::KernelTable& kt,
    uint32_t                          target,
    uint32_t                          a_star,
    uint32_t                          z2_lim,
    const uint8_t* const* const*      helper_subpkts,
    const DftHelperSpan*              helper_spans,
    const uint8_t* const*             shards,
    size_t                            subpacket_bytes) noexcept {
    auto span_lookup = [&](uint32_t node, uint32_t phys) noexcept -> const uint8_t* {
        const DftHelperSpan& sp = helper_spans[node];
        if (sp.span_count >= 1u && phys >= sp.start_phys[0] && phys - sp.start_phys[0] < sp.count[0]) {
            return sp.ptr[0] + static_cast<size_t>(phys - sp.start_phys[0]) * subpacket_bytes;
        }
        if (sp.span_count >= 2u && phys >= sp.start_phys[1] && phys - sp.start_phys[1] < sp.count[1]) {
            return sp.ptr[1] + static_cast<size_t>(phys - sp.start_phys[1]) * subpacket_bytes;
        }
        return nullptr;
    };
    auto subpkt_ptr = [&](uint32_t node, uint32_t phys) noexcept -> const uint8_t* {
        if (helper_subpkts != nullptr) return helper_subpkts[node][phys];
        if (helper_spans != nullptr)   return span_lookup(node, phys);
        return shards[node] + static_cast<size_t>(phys) * subpacket_bytes;
    };
    const uint8_t bf15 = plan.beta_pow15[target];
    uint32_t wit_nodes[kDftMaxTotalNodes];
    uint8_t wit_coeffs[kDftMaxTotalNodes];
    uint32_t wit_cnt = 0u;
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) continue;
        const uint8_t c = static_cast<uint8_t>(plan.beta_pow15[j] ^ bf15);
        if (c != 0u && wit_cnt < kDftMaxTotalNodes) {
            wit_nodes[wit_cnt] = j;
            wit_coeffs[wit_cnt] = c;
            ++wit_cnt;
        }
    }
    if (wit_cnt == 0u) return LYNX_SUCCESS;
    // Group wit_nodes by distinct wit_coeffs (beta_j^15 = mu_{g,q}^15 -> at most 8 cosets!).
    static constexpr uint32_t kMaxBuckets = 8u;
    uint8_t  b_coeff[kMaxBuckets]{};
    uint8_t  b_cnt[kMaxBuckets]{};
    uint8_t  b_members[kMaxBuckets][kDftMaxTotalNodes]{};
    uint32_t n_buckets = 0u;
    bool     can_bucket = true;
    for (uint32_t ci = 0u; ci < wit_cnt; ++ci) {
        const uint8_t c = wit_coeffs[ci];
        uint32_t bi = 0u;
        while (bi < n_buckets && b_coeff[bi] != c) ++bi;
        if (bi == n_buckets) {
            if (n_buckets >= kMaxBuckets) {
                can_bucket = false;
                break;
            }
            b_coeff[n_buckets++] = c;
        }
        b_members[bi][b_cnt[bi]++] = static_cast<uint8_t>(ci);
    }
    static constexpr size_t kWitStrip = 512u;
    alignas(64) uint8_t bucket_sum[kMaxBuckets][kWitStrip];
    alignas(64) uint8_t witness_acc[kWitStrip];
    const uint8_t* wit_base[kDftMaxTotalNodes];
    const uint8_t* wit_ptrs[kDftMaxTotalNodes];
    for (uint32_t c2 = 0u; c2 < z2_lim; ++c2) {
        for (uint32_t c1 = 0u; c1 < kDftM; ++c1) {
            uint32_t z[3] = {0u, 0u, 0u};
            if (a_star < plan.dims) {
                const uint32_t o1 = (a_star == 0u) ? 1u : 0u;
                const uint32_t o2 = (plan.dims == 2u) ? 2u : ((a_star == 2u) ? 1u : 2u);
                z[o1] = c1;
                if (plan.dims == 3u) z[o2] = c2;
                z[a_star] = 0u;
            } else {
                z[0] = c1;
                if (plan.dims == 2u) z[1] = (kDftM - c1) % kDftM;
                else { z[1] = c2; z[2] = (2u * kDftM - c1 - c2) % kDftM; }
            }
            const uint32_t w = pack_coords(plan.dims, z);
            uint32_t phys_g[kDftMaxGroups];
            for (uint32_t g = 0u; g <= plan.dims; ++g) phys_g[g] = phys_of_log_fast(plan, g, w);
            for (uint32_t ci = 0u; ci < wit_cnt; ++ci) {
                const uint32_t j = wit_nodes[ci];
                wit_base[ci] = subpkt_ptr(j, phys_g[plan.node_group[j]]);
            }
            if (can_bucket) {
                const uint8_t* b_ptrs[kMaxBuckets];
                for (size_t off = 0u; off < subpacket_bytes; off += kWitStrip) {
                    const size_t len = (subpacket_bytes - off < kWitStrip) ? (subpacket_bytes - off) : kWitStrip;
                    for (uint32_t bi = 0u; bi < n_buckets; ++bi) {
                        const uint32_t mc = b_cnt[bi];
                        if (mc == 1u) {
                            b_ptrs[bi] = wit_base[b_members[bi][0]] + off;
                        } else {
                            for (uint32_t m = 0u; m < mc; ++m) {
                                wit_ptrs[m] = wit_base[b_members[bi][m]] + off;
                            }
                            if (kt.isa == LYNX_ISA_SCALAR) {
                                xor_multi_scalar(bucket_sum[bi], wit_ptrs, mc, len, false);
                            } else {
                                kt.xor_multi_region(bucket_sum[bi], wit_ptrs, mc, len, false);
                            }
                            b_ptrs[bi] = bucket_sum[bi];
                        }
                    }
                    kt.gf8_lincomb(witness_acc, b_ptrs, b_coeff, n_buckets, len, false);
                    if (!is_all_zero_u8(witness_acc, len)) return LYNX_INTEGRITY_FAILURE;
                }
            } else {
                for (size_t off = 0u; off < subpacket_bytes; off += kWitStrip) {
                    const size_t len = (subpacket_bytes - off < kWitStrip) ? (subpacket_bytes - off) : kWitStrip;
                    for (uint32_t ci = 0u; ci < wit_cnt; ++ci) wit_ptrs[ci] = wit_base[ci] + off;
                    kt.gf8_lincomb(witness_acc, wit_ptrs, wit_coeffs, wit_cnt, len, false);
                    if (!is_all_zero_u8(witness_acc, len)) return LYNX_INTEGRITY_FAILURE;
                }
            }
        }
    }
    return LYNX_SUCCESS;
}

// Helper for single-node repair (shared core for subpacket-table, compact-span, and contiguous-shard APIs).
LynxResult dft_repair_single_core(const DftPlan&                    plan,
                                  const lynx_internal::KernelTable& kt,
                                  uint32_t                          target,
                                  const uint8_t* const* const*      helper_subpkts, // non-null iff subpacket mode
                                  const DftHelperSpan*              helper_spans,   // non-null iff <=2-span mode
                                  const uint8_t* const*             shards,         // non-null iff contiguous mode
                                  uint8_t*                          target_out,
                                  size_t                            subpacket_bytes,
                                  bool                              verify_row15_witness,
                                  uint64_t*                         out_subpackets_read) noexcept {
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, nullptr);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (verify_row15_witness && !plan.has_witness) {
        return LYNX_UNSUPPORTED;
    }
    const uint32_t a_star = plan.node_group[target];
    const uint32_t z2_lim = (plan.dims == 2u) ? 1u : kDftM;

    auto span_lookup = [&](uint32_t node, uint32_t phys) noexcept -> const uint8_t* {
        const DftHelperSpan& sp = helper_spans[node];
        if (sp.span_count >= 1u &&
            phys >= sp.start_phys[0] &&
            phys - sp.start_phys[0] < sp.count[0]) {
            return sp.ptr[0] + static_cast<size_t>(phys - sp.start_phys[0]) * subpacket_bytes;
        }
        if (sp.span_count >= 2u &&
            phys >= sp.start_phys[1] &&
            phys - sp.start_phys[1] < sp.count[1]) {
            return sp.ptr[1] + static_cast<size_t>(phys - sp.start_phys[1]) * subpacket_bytes;
        }
        return nullptr;
    };

    // Validate helper pointers and count logical subpackets read (zero /15 in predicate traversal!).
    uint64_t total_read = 0u;
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) {
            continue;
        }
        if (helper_subpkts != nullptr) {
            if (helper_subpkts[j] == nullptr) {
                return LYNX_INVALID_ARGUMENT;
            }
            const uint32_t gj = plan.node_group[j];
            if (gj == a_star) {
                for (uint32_t phys = 0u; phys < plan.alpha; ++phys) {
                    if (helper_subpkts[j][phys] == nullptr) {
                        return LYNX_INVALID_ARGUMENT;
                    }
                }
                total_read += plan.alpha;
            } else {
                // Traverse ONLY the alpha/15 hyperplane subpackets where eval_predicate(dims, w, a_star) holds!
                for (uint32_t c2 = 0u; c2 < z2_lim; ++c2) {
                    for (uint32_t c1 = 0u; c1 < kDftM; ++c1) {
                        uint32_t z[3] = {0u, 0u, 0u};
                        if (a_star < plan.dims) {
                            const uint32_t o1 = (a_star == 0u) ? 1u : 0u;
                            const uint32_t o2 = (plan.dims == 2u) ? 2u : ((a_star == 2u) ? 1u : 2u);
                            z[o1] = c1;
                            if (plan.dims == 3u) {
                                z[o2] = c2;
                            }
                            z[a_star] = 0u;
                        } else {
                            z[0] = c1;
                            if (plan.dims == 2u) {
                                z[1] = (kDftM - c1) % kDftM;
                            } else {
                                z[1] = c2;
                                z[2] = (2u * kDftM - c1 - c2) % kDftM;
                            }
                        }
                        const uint32_t w = pack_coords(plan.dims, z);
                        const uint32_t phys = phys_of_log_fast(plan, gj, w);
                        if (helper_subpkts[j][phys] == nullptr) {
                            return LYNX_INVALID_ARGUMENT;
                        }
                    }
                }
                total_read += plan.alpha / kDftM;
            }
        } else if (helper_spans != nullptr) {
            const uint32_t gj = plan.node_group[j];
            const DftHelperSpan& sp = helper_spans[j];
            if (sp.span_count == 0u || sp.ptr[0] == nullptr ||
                (sp.span_count >= 2u && sp.ptr[1] == nullptr)) {
                return LYNX_INVALID_ARGUMENT;
            }
            if (gj == a_star) {
                if (sp.span_count == 1u && sp.start_phys[0] == 0u && sp.count[0] == plan.alpha) {
                    // O(1) full-shard contiguous check!
                } else {
                    for (uint32_t phys = 0u; phys < plan.alpha; ++phys) {
                        if (span_lookup(j, phys) == nullptr) {
                            return LYNX_INVALID_ARGUMENT;
                        }
                    }
                }
                total_read += plan.alpha;
            } else {
                for (uint32_t c2 = 0u; c2 < z2_lim; ++c2) {
                    for (uint32_t c1 = 0u; c1 < kDftM; ++c1) {
                        uint32_t z[3] = {0u, 0u, 0u};
                        if (a_star < plan.dims) {
                            const uint32_t o1 = (a_star == 0u) ? 1u : 0u;
                            const uint32_t o2 = (plan.dims == 2u) ? 2u : ((a_star == 2u) ? 1u : 2u);
                            z[o1] = c1;
                            if (plan.dims == 3u) {
                                z[o2] = c2;
                            }
                            z[a_star] = 0u;
                        } else {
                            z[0] = c1;
                            if (plan.dims == 2u) {
                                z[1] = (kDftM - c1) % kDftM;
                            } else {
                                z[1] = c2;
                                z[2] = (2u * kDftM - c1 - c2) % kDftM;
                            }
                        }
                        const uint32_t w = pack_coords(plan.dims, z);
                        const uint32_t phys = phys_of_log_fast(plan, gj, w);
                        if (span_lookup(j, phys) == nullptr) {
                            return LYNX_INVALID_ARGUMENT;
                        }
                    }
                }
                total_read += plan.alpha / kDftM;
            }
        } else {
            if (shards == nullptr || shards[j] == nullptr) {
                return LYNX_INVALID_ARGUMENT;
            }
            total_read += (plan.node_group[j] == a_star) ? plan.alpha : (plan.alpha / kDftM);
        }
    }

    auto subpkt_ptr = [&](uint32_t node, uint32_t phys) noexcept -> const uint8_t* {
        if (helper_subpkts != nullptr) {
            return helper_subpkts[node][phys];
        }
        if (helper_spans != nullptr) {
            return span_lookup(node, phys);
        }
        return shards[node] + static_cast<size_t>(phys) * subpacket_bytes;
    };

    // Row-15 zero-extra-I/O witness check (strictly BEFORE mutating a single byte of target_out!).
    if (verify_row15_witness) {
        const LynxResult wrc = dft_repair_verify_row15_witness(
            plan, kt, target, a_star, z2_lim, helper_subpkts, helper_spans, shards, subpacket_bytes);
        if (wrc != LYNX_SUCCESS) {
            return wrc;
        }
    }

    // Partition helpers by group g and precompute packed ratio^row matrices [15][cnt_g] ONCE!
    // Packing all 4 groups sequentially into `g_coef_pool[15 * 256]` keeps stack < 9 KiB!
    uint8_t  g_nodes[kDftMaxGroups][kDftMaxGroupSize];
    uint32_t g_cnt[kDftMaxGroups] = {0u, 0u, 0u, 0u};
    uint8_t  g_coef_pool[kDftM * kDftMaxTotalNodes];
    uint8_t* g_coef[kDftMaxGroups] = {g_coef_pool, g_coef_pool, g_coef_pool, g_coef_pool};
    const uint8_t inv_bf = gf8_inv(plan.beta[target]);
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) {
            continue;
        }
        const uint32_t gj = plan.node_group[j];
        if (gj >= kDftMaxGroups || g_cnt[gj] >= kDftMaxGroupSize) {
            continue;
        }
        const uint32_t ci = g_cnt[gj]++;
        g_nodes[gj][ci] = static_cast<uint8_t>(j);
    }
    size_t coef_off = 0u;
    for (uint32_t g = 0u; g <= plan.dims; ++g) {
        const uint32_t cg = g_cnt[g];
        uint8_t* dst = g_coef_pool + coef_off;
        g_coef[g] = dst;
        for (uint32_t ci = 0u; ci < cg; ++ci) {
            const uint8_t ratio = gf8_mul(plan.beta[g_nodes[g][ci]], inv_bf);
            uint8_t cur = 1u;
            for (uint32_t row = 0u; row < kDftM; ++row) {
                dst[static_cast<size_t>(row) * cg + ci] = cur;
                cur = gf8_mul(cur, ratio);
            }
        }
        coef_off += static_cast<size_t>(kDftM) * static_cast<size_t>(cg);
    }

    const uint8_t* src_p[kDftMaxGroupSize];
    uint8_t* dst_p[kDftM];

    // Phase 1: Same-group helpers (g == a_star) stream STRICTLY SEQUENTIALLY over physical
    // subpackets `0..alpha-1`, coalescing consecutive subpackets sharing the same `row` into
    // ONE wide call (zero memset, pure XOR on row == 0, precomputed base pointers for spans!).
    const uint32_t same_cnt = g_cnt[a_star];
    if (same_cnt > 0u) {
        auto row_of_phys_same = [&](uint32_t phys) noexcept -> uint32_t {
            const uint32_t w_t = log_of_phys_fast(plan, a_star, phys);
            uint32_t z[3];
            unpack_coords(plan.dims, w_t, z);
            if (a_star < plan.dims) {
                return z[a_star];
            }
            const uint32_t s = (plan.dims == 2u) ? (z[0] + z[1]) : (z[0] + z[1] + z[2]);
            return (kDftM - (s % kDftM)) % kDftM;
        };

        bool same_contig = (shards != nullptr);
        const uint8_t* same_base[kDftMaxGroupSize];
        if (shards != nullptr) {
            for (uint32_t ci = 0u; ci < same_cnt; ++ci) {
                same_base[ci] = shards[g_nodes[a_star][ci]];
            }
        } else if (helper_spans != nullptr) {
            same_contig = true;
            for (uint32_t ci = 0u; ci < same_cnt; ++ci) {
                const DftHelperSpan& sp = helper_spans[g_nodes[a_star][ci]];
                if (sp.span_count == 1u && sp.start_phys[0] == 0u && sp.count[0] == plan.alpha) {
                    same_base[ci] = sp.ptr[0];
                } else {
                    same_contig = false;
                    break;
                }
            }
        }

        if (same_contig) {
            uint32_t phys = 0u;
            while (phys < plan.alpha) {
                const uint32_t row = row_of_phys_same(phys);
                uint32_t run = 1u;
                while (phys + run < plan.alpha && row_of_phys_same(phys + run) == row) {
                    ++run;
                }
                const size_t boff = static_cast<size_t>(phys) * subpacket_bytes;
                const size_t blen = static_cast<size_t>(run) * subpacket_bytes;
                for (uint32_t ci = 0u; ci < same_cnt; ++ci) {
                    src_p[ci] = same_base[ci] + boff;
                }
                uint8_t* dst = target_out + boff;
                if (row == 0u) {
                    if (kt.isa == LYNX_ISA_SCALAR) {
                        xor_multi_scalar(dst, src_p, same_cnt, blen, false);
                    } else {
                        kt.xor_multi_region(dst, src_p, same_cnt, blen, false);
                    }
                } else {
                    kt.gf8_lincomb(dst, src_p,
                                   g_coef[a_star] + static_cast<size_t>(row) * same_cnt,
                                   same_cnt, blen, false);
                }
                phys += run;
            }
        } else {
            for (uint32_t phys = 0u; phys < plan.alpha; ++phys) {
                const uint32_t row = row_of_phys_same(phys);
                uint8_t* dst = target_out + static_cast<size_t>(phys) * subpacket_bytes;
                for (uint32_t ci = 0u; ci < same_cnt; ++ci) {
                    src_p[ci] = subpkt_ptr(g_nodes[a_star][ci], phys);
                }
                if (row == 0u) {
                    if (kt.isa == LYNX_ISA_SCALAR) {
                        xor_multi_scalar(dst, src_p, same_cnt, subpacket_bytes, false);
                    } else {
                        kt.xor_multi_region(dst, src_p, same_cnt, subpacket_bytes, false);
                    }
                } else {
                    kt.gf8_lincomb(dst, src_p,
                                   g_coef[a_star] + static_cast<size_t>(row) * same_cnt,
                                   same_cnt, subpacket_bytes, false);
                }
            }
        }
    } else {
        memset(target_out, 0, static_cast<size_t>(plan.alpha) * subpacket_bytes);
    }

    // Phase 2: Foreign-group helpers (g != a_star) — EACH foreign helper subpacket on the
    // hyperplane `eval_predicate(dims, ws_w, a_star)` is read STRICTLY ONCE!
    // In GRAY_BUCKET, stream sequentially along the 1-2 physical runs (and batch B subpackets
    // per call when subpacket_bytes <= 256 so 202 runs 8x fewer gf8_mul_add_batch calls!).
    const bool use_foreign_coset = (kt.dft15_pfa != nullptr) &&
                                   ((kt.isa != LYNX_ISA_AVX512_GFNI && kt.isa != LYNX_ISA_AVX2_GFNI) ||
                                    subpacket_bytes > 320u);
    DftForeignCosetPlan coset_plans[kDftMaxGroups];
    for (uint32_t g = 0u; g <= plan.dims; ++g) {
        if (g != a_star && g_cnt[g] > 0u && use_foreign_coset) {
            build_dft_foreign_coset_plan(plan, target, g, g_cnt[g], g_nodes[g], &coset_plans[g]);
        } else {
            coset_plans[g].valid = false;
        }
    }
    const bool allow_p2_batch = (helper_subpkts == nullptr &&
                                 plan.layout == static_cast<uint32_t>(LYNX_LAYOUT_GRAY_BUCKET) &&
                                 subpacket_bytes <= (use_foreign_coset ? size_t{96u} : size_t{320u}));
    auto run_single_foreign_subpkt = [&](uint32_t g, uint32_t cg, uint32_t p_src,
                                         const uint32_t zs[3]) noexcept {
        for (uint32_t ci = 0u; ci < cg; ++ci) {
            src_p[ci] = subpkt_ptr(g_nodes[g][ci], p_src);
        }
        for (uint32_t row = 0u; row < kDftM; ++row) {
            uint32_t zt[3] = {zs[0], zs[1], zs[2]};
            if (a_star < plan.dims) {
                zt[a_star] = row;
                if (g < plan.dims) {
                    zt[g] = (zs[g] >= row) ? (zs[g] - row) : (zs[g] + kDftM - row);
                }
            } else {
                zt[g] = (zs[g] >= row) ? (zs[g] - row) : (zs[g] + kDftM - row);
            }
            const uint32_t w_t = pack_coords(plan.dims, zt);
            const uint32_t p_dst = phys_of_log_fast(plan, a_star, w_t);
            dst_p[row] = target_out + static_cast<size_t>(p_dst) * subpacket_bytes;
        }
        if (coset_plans[g].valid) {
            dft_repair_foreign_coset2_subpkt(kt, coset_plans[g], src_p, dst_p, subpacket_bytes);
        } else if (kt.isa == LYNX_ISA_SCALAR) {
            xor_multi_scalar(dst_p[0], src_p, cg, subpacket_bytes, true);
            kt.gf8_mul_add_batch(g_coef[g] + cg, kDftM - 1u, cg, src_p, dst_p + 1, subpacket_bytes, true);
        } else {
            kt.gf8_mul_add_batch(g_coef[g], kDftM, cg, src_p, dst_p, subpacket_bytes, true);
        }
    };

    for (uint32_t g = 0u; g <= plan.dims; ++g) {
        if (g == a_star || g_cnt[g] == 0u) {
            continue;
        }
        const uint32_t cg = g_cnt[g];
        if (plan.layout == static_cast<uint32_t>(LYNX_LAYOUT_GRAY_BUCKET)) {
            uint32_t run_start[2] = {0u, 0u};
            uint32_t run_cnt[2] = {0u, 0u};
            const uint32_t n_runs = dft_gray_foreign_runs(plan.dims, g, a_star, run_start, run_cnt);
            for (uint32_t ri = 0u; ri < n_runs; ++ri) {
                const uint32_t rs = run_start[ri];
                const uint32_t rc = run_cnt[ri];
                bool run_contig = false;
                const uint8_t* run_base[kDftMaxGroupSize];
                if (allow_p2_batch) {
                    if (shards != nullptr) {
                        run_contig = true;
                        const size_t roff = static_cast<size_t>(rs) * subpacket_bytes;
                        for (uint32_t ci = 0u; ci < cg; ++ci) {
                            run_base[ci] = shards[g_nodes[g][ci]] + roff;
                        }
                    } else if (helper_spans != nullptr) {
                        run_contig = true;
                        for (uint32_t ci = 0u; ci < cg; ++ci) {
                            const DftHelperSpan& sp = helper_spans[g_nodes[g][ci]];
                            const uint8_t* bp = nullptr;
                            for (uint32_t si = 0u; si < sp.span_count && si < 2u; ++si) {
                                if (rs >= sp.start_phys[si] &&
                                    (rs - sp.start_phys[si]) + rc <= sp.count[si]) {
                                    bp = sp.ptr[si] +
                                         static_cast<size_t>(rs - sp.start_phys[si]) * subpacket_bytes;
                                    break;
                                }
                            }
                            if (bp == nullptr) {
                                run_contig = false;
                                break;
                            }
                            run_base[ci] = bp;
                        }
                    }
                }
                if (run_contig) {
                    if (coset_plans[g].valid) {
                        dft_repair_phase2_run_coset2_batched(plan, kt, coset_plans[g], a_star, g, run_base,
                                                             rs, rc, target_out, subpacket_bytes);
                    } else {
                        dft_repair_phase2_run_batched(plan, kt, a_star, g, cg, g_coef[g], run_base,
                                                      rs, rc, target_out, subpacket_bytes);
                    }
                } else {
                    for (uint32_t p_src = rs; p_src < rs + rc; ++p_src) {
                        const uint32_t ws_w = log_of_phys_fast(plan, g, p_src);
                        uint32_t zs[3];
                        unpack_coords(plan.dims, ws_w, zs);
                        run_single_foreign_subpkt(g, cg, p_src, zs);
                    }
                }
            }
            continue;
        }

        for (uint32_t c2 = 0u; c2 < z2_lim; ++c2) {
            for (uint32_t c1 = 0u; c1 < kDftM; ++c1) {
                uint32_t zs[3] = {0u, 0u, 0u};
                if (a_star < plan.dims) {
                    const uint32_t o1 = (a_star == 0u) ? 1u : 0u;
                    const uint32_t o2 = (plan.dims == 2u) ? 2u : ((a_star == 2u) ? 1u : 2u);
                    zs[o1] = c1;
                    if (plan.dims == 3u) {
                        zs[o2] = c2;
                    }
                    zs[a_star] = 0u;
                } else {
                    zs[0] = c1;
                    if (plan.dims == 2u) {
                        zs[1] = (kDftM - c1) % kDftM;
                    } else {
                        zs[1] = c2;
                        zs[2] = (2u * kDftM - c1 - c2) % kDftM;
                    }
                }
                const uint32_t ws_w = pack_coords(plan.dims, zs);
                const uint32_t p_src = phys_of_log_fast(plan, g, ws_w);
                run_single_foreign_subpkt(g, cg, p_src, zs);
            }
        }
    }

    if (out_subpackets_read != nullptr) {
        *out_subpackets_read = total_read;
    }
    return LYNX_SUCCESS;
}

// Batched Phase 2 encode for small subpackets (r * subpacket_bytes * 2 <= 8192):
// Streams each off-group strictly sequentially in B-subpacket batches (8x fewer calls on 202!).
LYNX_NOINLINE void dft_encode_phase2_batched(const DftPlan&                    plan,
                                             const lynx_internal::KernelTable& kt,
                                             const DftGroupPartition&          gp,
                                             const uint8_t* const*             data_shards,
                                             uint8_t* const*                   parity_shards,
                                             size_t                            subpacket_bytes,
                                             uint8_t*                          tmp,
                                             size_t                            tmp_bytes) noexcept {
    const uint8_t* in_p[kDftMaxGroupSize];
    uint8_t* tmp_p[kDftMaxGroupSize];
    uint32_t row_shift[kDftMaxGroupSize];

    alignas(64) uint8_t stack_tmp[4096];
    const bool allow_coset = (kt.dft15_pfa != nullptr &&
                              kt.isa != LYNX_ISA_AVX512_GFNI && kt.isa != LYNX_ISA_AVX2_GFNI);
    const uint32_t same_g = plan.dims;
    const bool split_ws_stack = (!allow_coset && tmp_bytes < 8192u && plan.r <= 16u);
    uint32_t B = 1u;
    size_t batch_row_stride = subpacket_bytes;
    if (split_ws_stack) {
        const uint32_t ws_rows = plan.r / 2u;
        const uint32_t st_rows = plan.r - ws_rows;
        const size_t cap_ws = (ws_rows > 0u) ? (tmp_bytes / ws_rows) : sizeof(stack_tmp);
        const size_t cap_st = (st_rows > 0u) ? (sizeof(stack_tmp) / st_rows) : tmp_bytes;
        const size_t row_cap = (cap_ws < cap_st) ? cap_ws : cap_st;
        B = static_cast<uint32_t>(row_cap / subpacket_bytes);
        if (B == 0u) B = 1u;
        batch_row_stride = static_cast<size_t>(B) * subpacket_bytes;
        for (uint32_t row = 0u; row < ws_rows; ++row) {
            tmp_p[row] = tmp + static_cast<size_t>(row) * batch_row_stride;
            row_shift[row] = row % kDftM;
        }
        for (uint32_t row = ws_rows; row < plan.r; ++row) {
            tmp_p[row] = stack_tmp + static_cast<size_t>(row - ws_rows) * batch_row_stride;
            row_shift[row] = row % kDftM;
        }
    } else {
        const size_t eff_tmp = (tmp_bytes > 32768u) ? size_t{32768u} : tmp_bytes;
        const size_t row_cap = eff_tmp / static_cast<size_t>(plan.r);
        B = static_cast<uint32_t>(row_cap / subpacket_bytes);
        if (B == 0u) B = 1u;
        batch_row_stride = static_cast<size_t>(B) * subpacket_bytes;
        for (uint32_t row = 0u; row < plan.r; ++row) {
            tmp_p[row] = tmp + static_cast<size_t>(row) * batch_row_stride;
            row_shift[row] = row % kDftM;
        }
    }

    for (uint32_t g = 0u; g < plan.dims; ++g) {
        const uint32_t cg = gp.cnt[g];
        if (cg == 0u) {
            continue;
        }
        DftGroupCoset16Plan cplan{};
        if (kt.dft15_pfa != nullptr &&
            kt.isa != LYNX_ISA_AVX512_GFNI && kt.isa != LYNX_ISA_AVX2_GFNI) {
            build_dft_group_coset16_plan(plan, g, cg, gp.nodes[g], plan.r, &cplan);
        }
        for (uint32_t p0 = 0u; p0 < plan.alpha; p0 += B) {
            const uint32_t cnt = (plan.alpha - p0 < B) ? (plan.alpha - p0) : B;
            const size_t blen = static_cast<size_t>(cnt) * subpacket_bytes;
            const size_t soff = static_cast<size_t>(p0) * subpacket_bytes;
            for (uint32_t ci = 0u; ci < cg; ++ci) {
                in_p[ci] = data_shards[gp.nodes[g][ci]] + soff;
            }
            if (cplan.valid) {
                eval_dft_group_coset16(kt, cplan, plan.r, in_p, tmp_p, blen, false);
            } else {
                kt.gf8_mul_add_batch(gp.mat[g], plan.r, cg, in_p, tmp_p, blen, false);
            }
            for (uint32_t b = 0u; b < cnt; ++b) {
                const uint32_t w_src = log_of_phys_fast(plan, g, p0 + b);
                uint32_t z[3];
                unpack_coords(plan.dims, w_src, z);
                const size_t boff = static_cast<size_t>(b) * subpacket_bytes;
                for (uint32_t row = 0u; row < plan.r; ++row) {
                    const uint32_t sh = row_shift[row];
                    uint32_t zd[3] = {z[0], z[1], z[2]};
                    zd[g] = (z[g] >= sh) ? (z[g] - sh) : (z[g] + kDftM - sh);
                    const uint32_t p_dst = phys_of_log_fast(plan, same_g, pack_coords(plan.dims, zd));
                    uint8_t* dst_sub = parity_shards[row] + static_cast<size_t>(p_dst) * subpacket_bytes;
                    if (kt.isa == LYNX_ISA_SCALAR || subpacket_bytes <= 64u) {
                        xor_acc_small(dst_sub, tmp_p[row] + boff, subpacket_bytes);
                    } else {
                        kt.xor_acc(dst_sub, tmp_p[row] + boff, subpacket_bytes);
                    }
                }
            }
        }
    }
}

// Fast 1x-read row-major batched verify using caller's decode workspace (`r * shard_bytes + r * 2048`):
// 1 single contiguous call for `same_g` + B=32 (2048 B) sequential batching for off-groups!
LYNX_NOINLINE LynxResult dft_verify_rowmajor_batched(const DftPlan&                    plan,
                                                     const lynx_internal::KernelTable& kt,
                                                     const DftGroupPartition&          gp,
                                                     const uint8_t* const*             shards,
                                                     size_t                            subpacket_bytes,
                                                     uint8_t*                          ws) noexcept {
    const size_t shard_bytes = static_cast<size_t>(plan.alpha) * subpacket_bytes;
    const size_t synd_bytes = align64(static_cast<size_t>(plan.r) * shard_bytes);
    uint8_t* synd = ws;
    uint8_t* tmp  = ws + synd_bytes;

    const uint8_t* in_p[kDftMaxGroupSize];
    uint8_t* synd_p[kDftMaxGroupSize];
    uint8_t* tmp_p[kDftMaxGroupSize];
    uint32_t row_shift[kDftMaxGroupSize];
    const uint32_t B = static_cast<uint32_t>(2048u / subpacket_bytes);
    const size_t batch_row_stride = static_cast<size_t>(B) * subpacket_bytes;
    for (uint32_t row = 0u; row < plan.r; ++row) {
        synd_p[row] = synd + static_cast<size_t>(row) * shard_bytes;
        tmp_p[row]  = tmp  + static_cast<size_t>(row) * batch_row_stride;
        row_shift[row] = row % kDftM;
    }

    const uint32_t same_g = plan.dims;
    const uint32_t same_cnt = gp.cnt[same_g];
    if (same_cnt > 0u) {
        for (uint32_t ci = 0u; ci < same_cnt; ++ci) {
            in_p[ci] = shards[gp.nodes[same_g][ci]];
        }
        kt.gf8_mul_add_batch(gp.mat[same_g], plan.r, same_cnt, in_p, synd_p, shard_bytes, false);
    } else {
        memset(synd, 0, static_cast<size_t>(plan.r) * shard_bytes);
    }

    for (uint32_t g = 0u; g < plan.dims; ++g) {
        const uint32_t cg = gp.cnt[g];
        if (cg == 0u) {
            continue;
        }
        for (uint32_t p0 = 0u; p0 < plan.alpha; p0 += B) {
            const uint32_t cnt = (plan.alpha - p0 < B) ? (plan.alpha - p0) : B;
            const size_t blen = static_cast<size_t>(cnt) * subpacket_bytes;
            const size_t soff = static_cast<size_t>(p0) * subpacket_bytes;
            for (uint32_t ci = 0u; ci < cg; ++ci) {
                in_p[ci] = shards[gp.nodes[g][ci]] + soff;
            }
            kt.gf8_mul_add_batch(gp.mat[g], plan.r, cg, in_p, tmp_p, blen, false);
            for (uint32_t b = 0u; b < cnt; ++b) {
                const uint32_t w_src = log_of_phys_fast(plan, g, p0 + b);
                uint32_t z[3];
                unpack_coords(plan.dims, w_src, z);
                const size_t boff = static_cast<size_t>(b) * subpacket_bytes;
                for (uint32_t row = 0u; row < plan.r; ++row) {
                    const uint32_t sh = row_shift[row];
                    uint32_t zd[3] = {z[0], z[1], z[2]};
                    zd[g] = (z[g] >= sh) ? (z[g] - sh) : (z[g] + kDftM - sh);
                    const uint32_t p_dst = phys_of_log_fast(plan, same_g, pack_coords(plan.dims, zd));
                    xor_acc_small(synd_p[row] + static_cast<size_t>(p_dst) * subpacket_bytes,
                                  tmp_p[row] + boff, subpacket_bytes);
                }
            }
        }
    }

    return is_all_zero_u8(synd, static_cast<size_t>(plan.r) * shard_bytes)
               ? LYNX_SUCCESS
               : LYNX_INTEGRITY_FAILURE;
}

// Phase 3 helper kept noinline so its 8 KiB stack tile does not stack onto DftGroupPartition.
// A4.2 (Y10): 115-mul 5-unknown coset parity solve for V_P * P = S (vs 256 muls = 2.23x speedup!).
struct DftPhase3CosetPlan {
    uint32_t cA;
    uint32_t cB;
    uint8_t  p_A[15];
    uint8_t  slot_A[15];
    uint8_t  empty_A[15];
    uint32_t empty_cnt;
    uint8_t  p_B[15];
    uint8_t  slot_B[15];
    uint8_t  muA_inv_pow[15]; // mu_A^{-r} for r = 0..14
    uint8_t  muA_pow15;       // mu_A^{15}
    uint8_t  M_B_inv[25];     // cB x cB (cB == 5)
    uint8_t  C_AB[15u * 5u];  // cA x cB (11 x 5)
    bool     valid;
};

inline void build_dft_phase3_coset_plan(const DftPlan& plan, DftPhase3CosetPlan* out) noexcept {
    out->valid = false;
    if (plan.r != 16u) return;
    const uint32_t same_g = plan.dims;
    uint8_t p_by_q[2][16]{};
    uint8_t s_by_q[2][16]{};
    uint32_t cnt_q[2] = {0u, 0u};
    int16_t occ[2][15];
    for (uint32_t q = 0u; q < 2u; ++q) {
        for (uint32_t s = 0u; s < 15u; ++s) occ[q][s] = -1;
    }
    for (uint32_t p = 0u; p < 16u; ++p) {
        const uint32_t node = plan.k + p;
        if (plan.node_group[node] != same_g) return;
        const uint32_t u    = plan.node_local[node];
        const uint32_t q    = u / kDftM;
        const uint32_t slot = u % kDftM;
        if (q >= 2u || occ[q][slot] >= 0) return;
        occ[q][slot] = static_cast<int16_t>(p);
        const uint32_t idx = cnt_q[q]++;
        p_by_q[q][idx] = static_cast<uint8_t>(p);
        s_by_q[q][idx] = static_cast<uint8_t>(slot);
    }
    const uint32_t qA = (cnt_q[0] >= cnt_q[1]) ? 0u : 1u;
    const uint32_t qB = 1u - qA;
    if (cnt_q[qA] != 11u || cnt_q[qB] != 5u) return;

    out->cA = 11u;
    out->cB = 5u;
    for (uint32_t i = 0u; i < 11u; ++i) {
        out->p_A[i]    = p_by_q[qA][i];
        out->slot_A[i] = s_by_q[qA][i];
    }
    for (uint32_t j = 0u; j < 5u; ++j) {
        out->p_B[j]    = p_by_q[qB][j];
        out->slot_B[j] = s_by_q[qB][j];
    }
    out->empty_cnt = 0u;
    for (uint32_t s = 0u; s < 15u; ++s) {
        if (occ[qA][s] < 0) {
            out->empty_A[out->empty_cnt++] = static_cast<uint8_t>(s);
        }
    }
    if (out->empty_cnt != 4u) return;

    const uint8_t muA = gf8_pow(kGf8Gamma, 2u * same_g + qA);
    const uint8_t muB = gf8_pow(kGf8Gamma, 2u * same_g + qB);
    const uint8_t muA_inv = gf8_inv(muA);
    const uint8_t nu = gf8_mul(muB, muA_inv);

    uint8_t cur_inv = 1u;
    uint8_t nu_pow[15];
    uint8_t cur_nu = 1u;
    for (uint32_t r = 0u; r < 15u; ++r) {
        out->muA_inv_pow[r] = cur_inv;
        cur_inv = gf8_mul(cur_inv, muA_inv);
        nu_pow[r] = cur_nu;
        cur_nu = gf8_mul(cur_nu, nu);
    }
    out->muA_pow15 = gf8_pow(muA, 15u);
    const uint8_t muB_pow15 = gf8_pow(muB, 15u);
    const uint8_t row15_coeff = static_cast<uint8_t>(out->muA_pow15 ^ muB_pow15);

    // Build Coupling[slot][j] = sum_{r=0..14} nu^r * omega^{r * ((slot_B[j] - slot) % 15)}
    // (Note: in GF(2^8), 15^-1 == 1^-1 == 1 because 15 = 1 mod 2!)
    uint8_t coup[15][5]{};
    for (uint32_t s = 0u; s < 15u; ++s) {
        for (uint32_t j = 0u; j < 5u; ++j) {
            const uint32_t dslot = (15u + out->slot_B[j] - s) % 15u;
            uint8_t acc = 0u;
            for (uint32_t r = 0u; r < 15u; ++r) {
                acc = static_cast<uint8_t>(acc ^ gf8_mul(nu_pow[r], kOm15.pow[(r * dslot) % 15u]));
            }
            coup[s][j] = acc;
        }
    }

    uint8_t M_B[25]{};
    for (uint32_t ei = 0u; ei < 4u; ++ei) {
        const uint32_t es = out->empty_A[ei];
        for (uint32_t j = 0u; j < 5u; ++j) {
            M_B[ei * 5u + j] = coup[es][j];
        }
    }
    for (uint32_t j = 0u; j < 5u; ++j) {
        M_B[4u * 5u + j] = row15_coeff;
    }
    uint8_t work5[50]{};
    if (!gf8_mat_inv(M_B, out->M_B_inv, 5u, work5)) {
        return;
    }
    for (uint32_t i = 0u; i < 11u; ++i) {
        const uint32_t sa = out->slot_A[i];
        for (uint32_t j = 0u; j < 5u; ++j) {
            out->C_AB[i * 5u + j] = coup[sa][j];
        }
    }
    out->valid = true;
}

LYNX_NOINLINE void dft_encode_phase3_vpinv_dense(const DftPlan&                    plan,
                                                 const lynx_internal::KernelTable& kt,
                                                 uint8_t* const*                   parity_shards,
                                                 size_t                            shard_bytes,
                                                 uint8_t*                          ws_base) noexcept {
    alignas(64) uint8_t p3_stk[8u * 512u];
    const bool split_512 = (plan.r <= 16u);
    const size_t p3_strip = split_512 ? size_t{512u} : kDftEncStripBytes;
    uint8_t* s_ptrs[kDftMaxGroupSize];
    const uint8_t* s_ro[kDftMaxGroupSize];
    uint8_t* par_p[kDftMaxGroupSize];
    for (uint32_t row = 0u; row < plan.r; ++row) {
        if (split_512) {
            s_ptrs[row] = (row < 8u)
                              ? (ws_base + static_cast<size_t>(row) * 512u)
                              : (p3_stk + static_cast<size_t>(row - 8u) * 512u);
        } else {
            s_ptrs[row] = ws_base + static_cast<size_t>(row) * p3_strip;
        }
        s_ro[row] = s_ptrs[row];
    }
    for (size_t boff = 0u; boff < shard_bytes; boff += p3_strip) {
        const size_t len = (shard_bytes - boff < p3_strip) ? (shard_bytes - boff) : p3_strip;
        for (uint32_t row = 0u; row < plan.r; ++row) {
            uint8_t* pr = parity_shards[row] + boff;
            memcpy(s_ptrs[row], pr, len);
            par_p[row] = pr;
        }
        kt.gf8_mul_add_batch(plan.vp_inv, plan.r, plan.r, s_ro, par_p, len, false);
    }
}

LYNX_NOINLINE void dft_encode_phase3_vpinv(const DftPlan&                    plan,
                                           const lynx_internal::KernelTable& kt,
                                           uint8_t* const*                   parity_shards,
                                           size_t                            shard_bytes,
                                           uint8_t*                          ws_base) noexcept {
    const bool use_p3_coset = (kt.dft15_pfa != nullptr) &&
                              (kt.isa != LYNX_ISA_AVX512_GFNI && kt.isa != LYNX_ISA_AVX2_GFNI) &&
                              (shard_bytes <= 32768u || kt.isa != LYNX_ISA_AVX512);
    if (plan.r == 16u && use_p3_coset) {
        DftPhase3CosetPlan cp{};
        build_dft_phase3_coset_plan(plan, &cp);
        if (cp.valid) {
            static constexpr size_t kStrip = 256u; /* s_tilde + eq4_buf (4,096 B) in ws_base; y_buf (3,840 B) on stack! */
            uint8_t* s_tilde = ws_base;
            uint8_t* eq4_buf = ws_base + 15u * kStrip;
            alignas(64) uint8_t y_buf[15u * kStrip];
            uint8_t* st_p[15];
            const uint8_t* st_ro[15];
            uint8_t* y_p[15];
            for (uint32_t r = 0u; r < 15u; ++r) {
                st_p[r]  = s_tilde + static_cast<size_t>(r) * kStrip;
                st_ro[r] = st_p[r];
                y_p[r]   = y_buf   + static_cast<size_t>(r) * kStrip;
            }
            for (size_t boff = 0u; boff < shard_bytes; boff += kStrip) {
                const size_t len = (shard_bytes - boff < kStrip) ? (shard_bytes - boff) : kStrip;
                // 1. S_tilde[0] = S[0], S_tilde[r] = mu_A^{-r} * S[r] (14 muls) + eq4 = S[15] ^ mu_A^{15} * S[0] (1 mul)
                memcpy(st_p[0], parity_shards[0] + boff, len);
                for (uint32_t r = 1u; r < 15u; ++r) {
                    kt.gf8_mul(st_p[r], parity_shards[r] + boff, cp.muA_inv_pow[r], len);
                }
                memcpy(eq4_buf, parity_shards[15] + boff, len);
                kt.gf8_muladd(eq4_buf, st_p[0], cp.muA_pow15, len);

                // 2. Inverse PFA-15 (20 muls): Y = IDFT_15(S_tilde)
                kt.dft15_pfa(true, st_ro, y_p, len);

                // 3. Solve P_B[0..4] directly into parity_shards[p_B[0..4]] via 5x5 M_B_inv (25 muls)
                const uint8_t* rhs5[5] = {
                    y_p[cp.empty_A[0]], y_p[cp.empty_A[1]],
                    y_p[cp.empty_A[2]], y_p[cp.empty_A[3]], eq4_buf
                };
                uint8_t* pb_out[5];
                const uint8_t* pb_ro[5];
                for (uint32_t j = 0u; j < 5u; ++j) {
                    pb_out[j] = parity_shards[cp.p_B[j]] + boff;
                    pb_ro[j]  = pb_out[j];
                }
                kt.gf8_mul_add_batch(cp.M_B_inv, 5u, 5u, rhs5, pb_out, len, false);

                // 4. Back-substitute P_A[0..10] = Y[slot_A[i]] ^ C_AB * P_B (55 muls, total 115 vs 256 muls!)
                uint8_t* pa_out[11];
                for (uint32_t i = 0u; i < 11u; ++i) {
                    pa_out[i] = parity_shards[cp.p_A[i]] + boff;
                    memcpy(pa_out[i], y_p[cp.slot_A[i]], len);
                }
                kt.gf8_mul_add_batch(cp.C_AB, 11u, 5u, pb_ro, pa_out, len, true);
            }
            return;
        }
    }

    dft_encode_phase3_vpinv_dense(plan, kt, parity_shards, shard_bytes, ws_base);
}

// Compact stack verify path A (subpacket_bytes <= 192, e.g. 202 @ 256K): 6/8-row fiber-tiled
// batching so same_g + g == 0 are read once per row block with zero/minimal strip splitting.
LYNX_NOINLINE LynxResult dft_verify_compact_fiber(const DftPlan&                    plan,
                                                  const lynx_internal::KernelTable& kt,
                                                  const DftGroupPartition&          gp,
                                                  const uint8_t* const*             shards,
                                                  size_t                            subpacket_bytes) noexcept {
    static constexpr size_t kFBufBytes = 3840u;
    alignas(64) uint8_t fbuf[kFBufBytes];
    const uint8_t* in_p[kDftMaxGroupSize];
    uint8_t* dst_p[kDftMaxGroupSize];

    size_t strip = (subpacket_bytes <= 80u) ? subpacket_bytes : size_t{64u};
    if (strip == 0u) strip = 1u;
    uint32_t row_blk = static_cast<uint32_t>(kFBufBytes / (static_cast<size_t>(kDftM) * strip));
    if (row_blk > plan.r) row_blk = plan.r;
    if (row_blk > kDftMaxGroupSize) row_blk = kDftMaxGroupSize;
    if (row_blk == 0u) row_blk = 1u;

    const uint32_t z2_lim = (plan.dims == 2u) ? 1u : kDftM;
    const uint32_t same_g = plan.dims;
    const uint32_t same_cnt = gp.cnt[same_g];
    const uint32_t g0_cnt = gp.cnt[0];

    for (uint32_t r0 = 0u; r0 < plan.r; r0 += row_blk) {
        const uint32_t rc = (plan.r - r0 < row_blk) ? (plan.r - r0) : row_blk;
        uint32_t row_sh[kDftMaxGroupSize];
        for (uint32_t ri = 0u; ri < rc; ++ri) {
            row_sh[ri] = (r0 + ri) % kDftM;
        }
        for (uint32_t c2 = 0u; c2 < z2_lim; ++c2) {
            for (uint32_t c1 = 0u; c1 < kDftM; ++c1) {
                uint32_t p_same[kDftM];
                uint32_t p_g0[kDftM];
                for (uint32_t c0 = 0u; c0 < kDftM; ++c0) {
                    const uint32_t z[3] = {c0, c1, c2};
                    const uint32_t w = pack_coords(plan.dims, z);
                    p_same[c0] = phys_of_log_fast(plan, same_g, w);
                    p_g0[c0]   = phys_of_log_fast(plan, 0u, w);
                }
                for (size_t off = 0u; off < subpacket_bytes; off += strip) {
                    const size_t len = (subpacket_bytes - off < strip)
                                           ? (subpacket_bytes - off)
                                           : strip;
                    if (same_cnt > 0u) {
                        for (uint32_t c0 = 0u; c0 < kDftM; ++c0) {
                            const size_t soff = static_cast<size_t>(p_same[c0]) * subpacket_bytes + off;
                            for (uint32_t ci = 0u; ci < same_cnt; ++ci) {
                                in_p[ci] = shards[gp.nodes[same_g][ci]] + soff;
                            }
                            uint8_t* base = fbuf + static_cast<size_t>(c0 * rc) * strip;
                            for (uint32_t ri = 0u; ri < rc; ++ri) {
                                dst_p[ri] = base + static_cast<size_t>(ri) * strip;
                            }
                            kt.gf8_mul_add_batch(gp.mat[same_g] + static_cast<size_t>(r0) * same_cnt,
                                                 rc, same_cnt, in_p, dst_p, len, false);
                        }
                    } else {
                        memset(fbuf, 0, static_cast<size_t>(kDftM) * rc * strip);
                    }

                    if (g0_cnt > 0u) {
                        for (uint32_t z_src = 0u; z_src < kDftM; ++z_src) {
                            const size_t soff = static_cast<size_t>(p_g0[z_src]) * subpacket_bytes + off;
                            for (uint32_t ci = 0u; ci < g0_cnt; ++ci) {
                                in_p[ci] = shards[gp.nodes[0][ci]] + soff;
                            }
                            for (uint32_t ri = 0u; ri < rc; ++ri) {
                                const uint32_t sh = row_sh[ri];
                                const uint32_t z_dst = (z_src >= sh) ? (z_src - sh) : (z_src + kDftM - sh);
                                dst_p[ri] = fbuf + static_cast<size_t>(z_dst * rc + ri) * strip;
                            }
                            kt.gf8_mul_add_batch(gp.mat[0] + static_cast<size_t>(r0) * g0_cnt,
                                                 rc, g0_cnt, in_p, dst_p, len, true);
                        }
                    }

                    for (uint32_t g = 1u; g < plan.dims; ++g) {
                        const uint32_t cg = gp.cnt[g];
                        if (cg == 0u) continue;
                        for (uint32_t ri = 0u; ri < rc; ++ri) {
                            const uint32_t sh = row_sh[ri];
                            const uint32_t s_c1 = (g == 1u) ? ((c1 + sh) % kDftM) : c1;
                            const uint32_t s_c2 = (g == 2u) ? ((c2 + sh) % kDftM) : c2;
                            const uint8_t* mrow = gp.mat[g] + static_cast<size_t>(r0 + ri) * cg;
                            for (uint32_t c0 = 0u; c0 < kDftM; ++c0) {
                                const uint32_t zs[3] = {c0, s_c1, s_c2};
                                const size_t soff = static_cast<size_t>(
                                    phys_of_log_fast(plan, g, pack_coords(plan.dims, zs))) * subpacket_bytes + off;
                                for (uint32_t ci = 0u; ci < cg; ++ci) {
                                    in_p[ci] = shards[gp.nodes[g][ci]] + soff;
                                }
                                uint8_t* dst = fbuf + static_cast<size_t>(c0 * rc + ri) * strip;
                                kt.gf8_lincomb(dst, in_p, mrow, cg, len, true);
                            }
                        }
                    }

                    for (uint32_t idx = 0u; idx < kDftM * rc; ++idx) {
                        if (!is_all_zero_u8(fbuf + static_cast<size_t>(idx) * strip, len)) {
                            return LYNX_INTEGRITY_FAILURE;
                        }
                    }
                }
            }
        }
    }
    return LYNX_SUCCESS;
}

// Compact stack verify path B (subpacket_bytes > 192, e.g. 201 @ 256K/1M, 202 @ 1M):
// Wide 512 B strips (when r <= 16, else 256 B) into an 8 KiB stack tile so `same_g` runs
// 1x-read `gf8_mul_add_batch(r, same_cnt, 512)` and off-groups use wide SIMD strips!
LYNX_NOINLINE LynxResult dft_verify_compact_wide(const DftPlan&                    plan,
                                                 const lynx_internal::KernelTable& kt,
                                                 const DftGroupPartition&          gp,
                                                 const uint8_t* const*             shards,
                                                 size_t                            subpacket_bytes) noexcept {
    static constexpr size_t kSyndBytes = 3840u;
    alignas(64) uint8_t synd[kSyndBytes];
    const size_t strip = (plan.r <= 16u) ? size_t{240u} : size_t{128u};
    const uint8_t* in_p[kDftMaxGroupSize];
    uint8_t* s_ptrs[kDftMaxGroupSize];
    uint32_t row_sh[kDftMaxGroupSize];
    for (uint32_t row = 0u; row < plan.r; ++row) {
        s_ptrs[row] = synd + static_cast<size_t>(row) * strip;
        row_sh[row] = row % kDftM;
    }

    const uint32_t same_g = plan.dims;
    const uint32_t same_cnt = gp.cnt[same_g];

    for (uint32_t w = 0u; w < plan.alpha; ++w) {
        uint32_t z[3];
        unpack_coords(plan.dims, w, z);
        const uint32_t p_same = phys_of_log_fast(plan, same_g, w);

        for (size_t off = 0u; off < subpacket_bytes; off += strip) {
            const size_t len = (subpacket_bytes - off < strip) ? (subpacket_bytes - off) : strip;
            if (same_cnt > 0u) {
                const size_t soff = static_cast<size_t>(p_same) * subpacket_bytes + off;
                for (uint32_t ci = 0u; ci < same_cnt; ++ci) {
                    in_p[ci] = shards[gp.nodes[same_g][ci]] + soff;
                }
                kt.gf8_mul_add_batch(gp.mat[same_g], plan.r, same_cnt, in_p, s_ptrs, len, false);
            } else {
                for (uint32_t row = 0u; row < plan.r; ++row) {
                    memset(s_ptrs[row], 0, len);
                }
            }

            for (uint32_t g = 0u; g < plan.dims; ++g) {
                const uint32_t cg = gp.cnt[g];
                if (cg == 0u) continue;
                for (uint32_t row = 0u; row < plan.r; ++row) {
                    uint32_t zs[3] = {z[0], z[1], z[2]};
                    zs[g] = (z[g] + row_sh[row]) % kDftM;
                    const size_t soff = static_cast<size_t>(
                        phys_of_log_fast(plan, g, pack_coords(plan.dims, zs))) * subpacket_bytes + off;
                    for (uint32_t ci = 0u; ci < cg; ++ci) {
                        in_p[ci] = shards[gp.nodes[g][ci]] + soff;
                    }
                    kt.gf8_lincomb(s_ptrs[row], in_p,
                                   gp.mat[g] + static_cast<size_t>(row) * cg,
                                   cg, len, true);
                }
            }

            for (uint32_t row = 0u; row < plan.r; ++row) {
                if (!is_all_zero_u8(s_ptrs[row], len)) {
                    return LYNX_INTEGRITY_FAILURE;
                }
            }
        }
    }
    return LYNX_SUCCESS;
}

} // namespace

// ============================================================================
// Preserved +0 B Workspace Size Contracts
// ============================================================================

size_t dft_simd_encode_ws_bytes(const DftPlan& plan) noexcept {
    return align64(static_cast<size_t>(plan.r) * kDftEncStripBytes);
}

size_t dft_simd_verify_ws_bytes(const DftPlan&) noexcept {
    return align64(kDftVerStripBytes);
}

size_t dft_simd_repair_ws_bytes(const DftPlan&) noexcept {
    return align64(kDftVerStripBytes);
}

size_t dft_simd_decode_ws_bytes(const DftPlan& plan) noexcept {
    const size_t stride = dft_dec_legacy_stride(plan);
    const size_t inv_bytes = align64(static_cast<size_t>(plan.alpha) *
                                     static_cast<size_t>(plan.r) *
                                     static_cast<size_t>(plan.r));
    const size_t alpha_s = align64(static_cast<size_t>(plan.alpha) * stride);
    const size_t r_alpha_s = align64(static_cast<size_t>(plan.r) *
                                     static_cast<size_t>(plan.alpha) * stride);
    const size_t pfa_s = align64(47u * stride);
    return inv_bytes + 2u * r_alpha_s + 2u * alpha_s + pfa_s;
}

// ============================================================================
// 1. Group-Factorized 1x-Read Systematic Encode (+0 B ws!)
// ============================================================================

LynxResult dft_encode_simd(const DftPlan&                    plan,
                           const lynx_internal::KernelTable& kt,
                           const uint8_t* const*             data_shards,
                           uint8_t* const*                   parity_shards,
                           size_t                            subpacket_bytes,
                           void*                             ws,
                           size_t                            ws_bytes) noexcept {
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, nullptr);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    const size_t req = dft_simd_encode_ws_bytes(plan);
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    DftGroupPartition gp{};
    build_group_partition(plan, plan.k, nullptr, plan.r, &gp);

    uint32_t row_shift[kDftMaxGroupSize];
    for (uint32_t row = 0u; row < plan.r; ++row) {
        row_shift[row] = row % kDftM;
    }

    const uint8_t* in_p[kDftMaxGroupSize];
    uint8_t* par_p[kDftMaxGroupSize];
    const uint32_t z2_lim = (plan.dims == 2u) ? 1u : kDftM;
    const uint32_t same_g = plan.dims;
    const uint32_t same_cnt = gp.cnt[same_g];
    const size_t shard_bytes = static_cast<size_t>(plan.alpha) * subpacket_bytes;

    const bool use_enc_coset = (kt.dft15_pfa != nullptr) &&
                               (kt.isa != LYNX_ISA_AVX512_GFNI && kt.isa != LYNX_ISA_AVX2_GFNI) &&
                               (shard_bytes <= 32768u || kt.isa != LYNX_ISA_AVX512);
    DftGroupCoset16Plan enc_cplans[kDftMaxGroups];
    for (uint32_t g = 0u; g <= plan.dims; ++g) {
        if (use_enc_coset) {
            build_dft_group_coset16_plan(plan, g, gp.cnt[g], gp.nodes[g], plan.r, &enc_cplans[g]);
        } else {
            enc_cplans[g].valid = false;
        }
    }

    // Phase 1: Same-group data nodes (shift == 0, identical phys layout to parity_shards!)
    if (same_cnt > 0u) {
        for (uint32_t ci = 0u; ci < same_cnt; ++ci) {
            in_p[ci] = data_shards[gp.nodes[same_g][ci]];
        }
        if (enc_cplans[same_g].valid) {
            eval_dft_group_coset16(kt, enc_cplans[same_g], plan.r, in_p, parity_shards, shard_bytes, false);
        } else {
            kt.gf8_mul_add_batch(gp.mat[same_g], plan.r, same_cnt, in_p, parity_shards, shard_bytes, false);
        }
    } else {
        for (uint32_t row = 0u; row < plan.r; ++row) {
            memset(parity_shards[row], 0, shard_bytes);
        }
    }

    // Phase 2: Off-group data nodes — sequential physical batching inside caller ws (<= 32 KiB, 0 stack tmp!),
    // else 15-subpacket fiber closure in wide 2 KiB strips with 70-mul 2-coset PFA!
    const size_t min_p2_b = subpacket_bytes * static_cast<size_t>(plan.r) * 2u;
    const size_t p2_eff_ws = (!use_enc_coset && ws_bytes < 8192u && plan.r <= 16u) ? (ws_bytes + 4096u) : ws_bytes;
    const size_t p2_batch_cap = use_enc_coset ? size_t{32768u} : size_t{8192u};
    if (min_p2_b <= p2_eff_ws && min_p2_b <= p2_batch_cap) {
        dft_encode_phase2_batched(plan, kt, gp, data_shards, parity_shards, subpacket_bytes,
                                  static_cast<uint8_t*>(ws), ws_bytes);
    } else {
        static constexpr size_t kPhase2Strip = 2048u;
        for (size_t off = 0u; off < subpacket_bytes; off += kPhase2Strip) {
            const size_t len = (subpacket_bytes - off < kPhase2Strip)
                                   ? (subpacket_bytes - off)
                                   : kPhase2Strip;
            for (uint32_t g = 0u; g < plan.dims; ++g) {
                const uint32_t cg = gp.cnt[g];
                if (cg == 0u) {
                    continue;
                }
                const uint32_t a1 = (g == 0u) ? 1u : 0u;
                const uint32_t a2 = (plan.dims == 2u) ? 2u : ((g == 2u) ? 1u : 2u);
                for (uint32_t c2 = 0u; c2 < z2_lim; ++c2) {
                    for (uint32_t c1 = 0u; c1 < kDftM; ++c1) {
                        uint32_t z[3] = {0u, 0u, 0u};
                        z[a1] = c1;
                        if (plan.dims == 3u) {
                            z[a2] = c2;
                        }
                        uint32_t p_src_line[kDftM];
                        uint32_t p_dst_line[kDftM];
                        for (uint32_t zg = 0u; zg < kDftM; ++zg) {
                            z[g] = zg;
                            const uint32_t w = pack_coords(plan.dims, z);
                            p_src_line[zg] = phys_of_log_fast(plan, g, w);
                            p_dst_line[zg] = phys_of_log_fast(plan, same_g, w);
                        }
                        for (uint32_t z_src = 0u; z_src < kDftM; ++z_src) {
                            const size_t src_off = static_cast<size_t>(p_src_line[z_src]) * subpacket_bytes + off;
                            for (uint32_t ci = 0u; ci < cg; ++ci) {
                                in_p[ci] = data_shards[gp.nodes[g][ci]] + src_off;
                            }
                            for (uint32_t row = 0u; row < plan.r; ++row) {
                                const uint32_t sh = row_shift[row];
                                const uint32_t z_dst = (z_src >= sh) ? (z_src - sh) : (z_src + kDftM - sh);
                                par_p[row] = parity_shards[row] +
                                             static_cast<size_t>(p_dst_line[z_dst]) * subpacket_bytes + off;
                            }
                            if (enc_cplans[g].valid) {
                                eval_dft_group_coset16(kt, enc_cplans[g], plan.r, in_p, par_p, len, true);
                            } else {
                                kt.gf8_mul_add_batch(gp.mat[g], plan.r, cg, in_p, par_p, len, true);
                            }
                        }
                    }
                }
            }
        }
    }

    // Phase 3: Contiguous streaming V_P^-1 across the ENTIRE shard_bytes (0 alpha loop!).
    dft_encode_phase3_vpinv(plan, kt, parity_shards, shard_bytes, static_cast<uint8_t*>(ws));
    return LYNX_SUCCESS;
}

// ============================================================================
// 2. Group-Factorized 1x-Read Verification (Fast WS Path + Compact Stack Path)
// ============================================================================

LynxResult dft_verify_simd(const DftPlan&                    plan,
                           const lynx_internal::KernelTable& kt,
                           const uint8_t* const*             shards,
                           size_t                            subpacket_bytes,
                           void*                             ws,
                           size_t                            ws_bytes) noexcept {
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, nullptr);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    DftGroupPartition gp{};
    build_group_partition(plan, plan.n, nullptr, plan.r, &gp);

    // Fast 1x-read row-major batched path when caller provides >= r * shard_bytes + r * 2048
    // (holds for BOTH 201 & 202 inside decode VTC!): 1 call for same_g + 32x batched off-groups!
    const size_t shard_bytes = static_cast<size_t>(plan.alpha) * subpacket_bytes;
    const size_t rm_need = align64(static_cast<size_t>(plan.r) * shard_bytes) +
                           align64(static_cast<size_t>(plan.r) * 2048u);
    if (ws != nullptr && subpacket_bytes <= 512u && ws_bytes >= rm_need) {
        return dft_verify_rowmajor_batched(plan, kt, gp, shards, subpacket_bytes,
                                           static_cast<uint8_t*>(ws));
    }

    // Fast 1x-read packed path when caller provides >= r * alpha * 64 B (e.g. decode VTC!).
    const size_t min_ws_strip = (plan.dims == 2u) ? size_t{64u} : size_t{32u};
    const size_t min_ws_need  = static_cast<size_t>(plan.r) * static_cast<size_t>(plan.alpha) * min_ws_strip;
    if (ws != nullptr && ws_bytes >= min_ws_need) {
        size_t strip = (ws_bytes / (static_cast<size_t>(plan.r) * static_cast<size_t>(plan.alpha))) & ~size_t{63u};
        if (strip < min_ws_strip) {
            strip = min_ws_strip;
        }
        if (strip > 2048u) {
            strip = 2048u;
        }
        uint8_t* synd_buf = static_cast<uint8_t*>(ws);
        for (size_t off = 0u; off < subpacket_bytes; off += strip) {
            const size_t len = (subpacket_bytes - off < strip) ? (subpacket_bytes - off) : strip;
            assemble_syndromes_packed(plan, kt, gp, shards, plan.r,
                                      subpacket_bytes, off, len, strip, synd_buf);
            const size_t w_stride = static_cast<size_t>(plan.r) * strip;
            for (uint32_t w = 0u; w < plan.alpha; ++w) {
                const uint8_t* wb = synd_buf + static_cast<size_t>(w) * w_stride;
                for (uint32_t row = 0u; row < plan.r; ++row) {
                    if (!is_all_zero_u8(wb + static_cast<size_t>(row) * strip, len)) {
                        return LYNX_INTEGRITY_FAILURE;
                    }
                }
            }
        }
        return LYNX_SUCCESS;
    }

    if (subpacket_bytes <= 192u) {
        return dft_verify_compact_fiber(plan, kt, gp, shards, subpacket_bytes);
    }
    return dft_verify_compact_wide(plan, kt, gp, shards, subpacket_bytes);
}

// ============================================================================
// 3. 1x-Read Group-Batched Single-Node Repair (201 / 202)
// ============================================================================

LynxResult dft_repair_single_spans_simd(const DftPlan&                    plan,
                                        const lynx_internal::KernelTable& kt,
                                        uint32_t                          target,
                                        const DftHelperSpan*              helper_spans,
                                        uint8_t*                          target_out,
                                        size_t                            subpacket_bytes,
                                        bool                              verify_row15_witness,
                                        uint64_t*                         out_subpackets_read) noexcept {
    if (helper_spans == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    return dft_repair_single_core(plan, kt, target, nullptr, helper_spans, nullptr, target_out,
                                  subpacket_bytes, verify_row15_witness, out_subpackets_read);
}

LynxResult dft_repair_single_subpackets_simd(const DftPlan&                    plan,
                                             const lynx_internal::KernelTable& kt,
                                             uint32_t                          target,
                                             const uint8_t* const* const*      helper_subpkts,
                                             uint8_t*                          target_out,
                                             size_t                            subpacket_bytes,
                                             bool                              verify_row15_witness,
                                             uint64_t*                         out_subpackets_read) noexcept {
    if (helper_subpkts == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    return dft_repair_single_core(plan, kt, target, helper_subpkts, nullptr, nullptr, target_out,
                                  subpacket_bytes, verify_row15_witness, out_subpackets_read);
}

LynxResult dft_repair_single_simd(const DftPlan&                    plan,
                                  const lynx_internal::KernelTable& kt,
                                  uint32_t                          target,
                                  const uint8_t* const*             shards,
                                  uint8_t*                          target_out,
                                  size_t                            subpacket_bytes,
                                  bool                              verify_row15_witness,
                                  uint64_t*                         out_subpackets_read) noexcept {
    if (shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    return dft_repair_single_core(plan, kt, target, nullptr, nullptr, shards, target_out,
                                  subpacket_bytes, verify_row15_witness, out_subpackets_read);
}

// ============================================================================
// 4. Multi-Row-Packed Ping-Pong Spectral MDS Erasure Decode (+0 B ws!)
// ============================================================================

namespace {

LYNX_NOINLINE LynxResult dft_verify_with_staged(
    const DftPlan&                    plan,
    const lynx_internal::KernelTable& kt,
    const uint8_t* const*             shards,
    const uint32_t*                   erasure_pos,
    uint32_t                          erasure_count,
    uint8_t* const*                   staged_outs,
    size_t                            subpacket_bytes,
    void*                             ws,
    size_t                            ws_bytes) noexcept {
    const uint8_t* cand[kMaxNodes];
    for (uint32_t j = 0u; j < plan.n; ++j) {
        cand[j] = shards[j];
    }
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        cand[erasure_pos[i]] = staged_outs[i];
    }
    return dft_verify_simd(plan, kt, cand, subpacket_bytes, ws, ws_bytes);
}

LYNX_NOINLINE LynxResult dft_decode_same_group_core(
    const DftPlan&                    plan,
    const lynx_internal::KernelTable& kt,
    const DftGroupPartition&          gp,
    const uint8_t* const*             shards,
    const uint32_t*                   erasure_pos,
    uint32_t                          erasure_count,
    uint32_t                          g0,
    size_t                            subpacket_bytes,
    uint8_t* const*                   staged_outs,
    uint8_t*                          ws_rem,
    size_t                            ws_rem_bytes) noexcept {
    uint8_t x_e[kDftMaxGroupSize];
    uint8_t inv0[kDftMaxGroupSize * kDftMaxGroupSize];
    for (uint32_t c = 0u; c < erasure_count; ++c) {
        x_e[c] = plan.beta[erasure_pos[c]];
    }
    if (!gf8_vander_inv(x_e, erasure_count, inv0)) {
        return LYNX_INTERNAL_ERROR;
    }

    const size_t per_byte = static_cast<size_t>(plan.alpha) * static_cast<size_t>(erasure_count);
    const size_t max_stride = ws_rem_bytes / per_byte;
    size_t stride = (subpacket_bytes <= max_stride && subpacket_bytes <= 1024u)
                        ? subpacket_bytes
                        : ((max_stride & ~size_t{63u}) > 0u ? (max_stride & ~size_t{63u}) : max_stride);
    if (stride > 1024u) {
        stride = 1024u;
    }
    if (stride == 0u || per_byte * stride > ws_rem_bytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    uint8_t* bufA = ws_rem;

    uint32_t row_shift[kDftMaxGroupSize];
    for (uint32_t r = 0u; r < erasure_count; ++r) {
        row_shift[r] = r % kDftM;
    }

    const uint8_t* in_k[kDftMaxGroupSize];
    uint8_t* out_k[kDftMaxGroupSize];

    for (size_t off = 0u; off < subpacket_bytes; off += stride) {
        const size_t len = (subpacket_bytes - off < stride) ? (subpacket_bytes - off) : stride;
        const size_t active_packed = static_cast<size_t>(erasure_count) * len;
        const size_t used_a = align64(per_byte * stride);
        uint8_t* free_sc    = (used_a < ws_rem_bytes) ? (bufA + used_a) : nullptr;
        const size_t free_b = (used_a < ws_rem_bytes) ? (ws_rem_bytes - used_a) : 0u;
        assemble_syndromes_packed(plan, kt, gp, shards, erasure_count,
                                  subpacket_bytes, off, len, len, bufA, free_sc, free_b);
        for (uint32_t w_dst = 0u; w_dst < plan.alpha; ++w_dst) {
            const uint32_t p_dst = phys_of_log_fast(plan, g0, w_dst);
            const size_t dst_off = static_cast<size_t>(p_dst) * subpacket_bytes + off;
            for (uint32_t i = 0u; i < erasure_count; ++i) {
                out_k[i] = staged_outs[i] + dst_off;
            }
            if (g0 == plan.dims) {
                const uint8_t* sp = bufA + static_cast<size_t>(w_dst) * active_packed;
                for (uint32_t r = 0u; r < erasure_count; ++r) {
                    in_k[r] = sp + static_cast<size_t>(r) * len;
                }
            } else {
                uint32_t z[3];
                unpack_coords(plan.dims, w_dst, z);
                for (uint32_t r = 0u; r < erasure_count; ++r) {
                    const uint32_t sh = row_shift[r];
                    uint32_t zs[3] = {z[0], z[1], z[2]};
                    zs[g0] = (z[g0] >= sh) ? (z[g0] - sh) : (z[g0] + kDftM - sh);
                    in_k[r] = bufA + static_cast<size_t>(pack_coords(plan.dims, zs)) * active_packed +
                              static_cast<size_t>(r) * len;
                }
            }
            kt.gf8_mul_add_batch(inv0, erasure_count, erasure_count, in_k, out_k, len, false);
        }
    }
    return LYNX_SUCCESS;
}

LYNX_NOINLINE LynxResult dft_decode_multigroup_core(
    const DftPlan&                    plan,
    const lynx_internal::KernelTable& kt,
    const DftGroupPartition&          gp,
    const uint8_t* const*             shards,
    const uint32_t*                   erasure_pos,
    uint32_t                          erasure_count,
    uint32_t                          active_axes,
    bool                              use_anchor_shift,
    uint32_t                          g_anc,
    size_t                            subpacket_bytes,
    uint8_t* const*                   staged_outs,
    uint8_t*                          ws_rem,
    size_t                            ws_rem_bytes) noexcept {
    uint32_t inv_count = 1u;
    for (uint32_t ax = 0u; ax < plan.dims; ++ax) {
        if ((active_axes & (1u << ax)) != 0u) {
            inv_count *= kDftM;
        }
    }
    const size_t mat_stride = static_cast<size_t>(erasure_count) * erasure_count;
    const size_t inv_bytes = align64(static_cast<size_t>(inv_count) * mat_stride);
    if (inv_bytes >= ws_rem_bytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    uint8_t* ptr = ws_rem;
    uint8_t* inv_tables = ptr;
    ptr += inv_bytes;
    const size_t rem_ws = ws_rem_bytes - inv_bytes;

    const bool want_pfa = (kt.dft15_pfa == nullptr && active_axes != 0u);
    const size_t per_byte = static_cast<size_t>(plan.alpha) * static_cast<size_t>(erasure_count);
    const size_t pfa_per_byte = want_pfa ? (20u * static_cast<size_t>(erasure_count)) : 0u;
    const size_t total_per_byte = 2u * per_byte + pfa_per_byte;
    const size_t safe_ws = (rem_ws >= 192u) ? (rem_ws - 192u) : 0u;
    const size_t max_stride = safe_ws / total_per_byte;

    size_t stride = (subpacket_bytes <= max_stride && subpacket_bytes <= 1024u)
                        ? subpacket_bytes
                        : ((max_stride & ~size_t{63u}) > 0u
                               ? (max_stride & ~size_t{63u})
                               : ((max_stride & ~size_t{15u}) > 0u ? (max_stride & ~size_t{15u}) : max_stride));
    if (stride > 1024u) {
        stride = 1024u;
    }
    if (stride == 0u) {
        const size_t half_ws = (rem_ws / 2u) & ~size_t{63u};
        stride = half_ws / per_byte;
    }
    if (stride == 0u) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const size_t buf_bytes = align64(per_byte * stride);
    const size_t pfa_bytes = want_pfa ? align64(20u * static_cast<size_t>(erasure_count) * stride) : 0u;
    if (inv_bytes + buf_bytes + per_byte * stride > ws_rem_bytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    uint8_t* bufA = ptr;
    uint8_t* bufB = ptr + buf_bytes;
    uint8_t* pfa_scratch = (want_pfa && inv_bytes + 2u * buf_bytes + pfa_bytes <= ws_rem_bytes)
                               ? (bufB + buf_bytes)
                               : nullptr;

    if (!build_erasure_inverses_dft(plan, erasure_pos, erasure_count, active_axes, inv_tables)) {
        return LYNX_INTERNAL_ERROR;
    }

    const uint32_t z2_lim = (plan.dims == 2u) ? 1u : kDftM;
    const bool ax0 = (active_axes & 1u) != 0u;
    const bool ax1 = (active_axes & 2u) != 0u;
    const bool ax2 = (plan.dims == 3u && (active_axes & 4u) != 0u);

    const uint8_t* in_k[kDftMaxGroupSize];
    uint8_t* out_k[kDftMaxGroupSize];

    for (size_t off = 0u; off < subpacket_bytes; off += stride) {
        const size_t len = (subpacket_bytes - off < stride) ? (subpacket_bytes - off) : stride;
        const size_t active_packed = static_cast<size_t>(erasure_count) * len;

        assemble_syndromes_packed(plan, kt, gp, shards, erasure_count,
                                  subpacket_bytes, off, len, len, bufA, bufB, per_byte * stride);

        uint8_t* dft_in  = bufA;
        uint8_t* dft_alt = bufB;
        if (use_anchor_shift) {
            for (uint32_t w_u = 0u; w_u < plan.alpha; ++w_u) {
                uint32_t u_c[3] = {0u, 0u, 0u};
                unpack_coords(plan.dims, w_u, u_c);
                uint32_t s_rem = 0u;
                for (uint32_t ax = 0u; ax < plan.dims; ++ax) {
                    if ((active_axes & (1u << ax)) != 0u) s_rem += u_c[ax];
                }
                uint8_t* dst_wu = bufB + static_cast<size_t>(w_u) * active_packed;
                for (uint32_t r = 0u; r < erasure_count; ++r) {
                    uint32_t z_c[3] = {u_c[0], u_c[1], u_c[2]};
                    z_c[g_anc] = (u_c[g_anc] + 4u * kDftM - s_rem - (r % kDftM)) % kDftM;
                    const uint32_t w_z = pack_coords(plan.dims, z_c);
                    memcpy(dst_wu + static_cast<size_t>(r) * len,
                           bufA + static_cast<size_t>(w_z) * active_packed + static_cast<size_t>(r) * len,
                           len);
                }
            }
            dft_in  = bufB;
            dft_alt = bufA;
        }

        uint8_t* spec_buf = dft_nd_packed_pingpong(
            plan.dims, false, active_axes, kt, dft_in, dft_alt, active_packed, pfa_scratch);
        uint8_t* rec_buf  = (spec_buf == bufA) ? bufB : bufA;

        uint32_t k_idx = 0u;
        for (uint32_t k2 = 0u; k2 < z2_lim; ++k2) {
            for (uint32_t k1 = 0u; k1 < kDftM; ++k1) {
                for (uint32_t k0 = 0u; k0 < kDftM; ++k0, ++k_idx) {
                    uint32_t inv_idx = 0u;
                    if (ax0) { inv_idx = k0; }
                    if (ax1) { inv_idx = inv_idx * kDftM + k1; }
                    if (ax2) { inv_idx = inv_idx * kDftM + k2; }
                    const uint8_t* inv_k = inv_tables + static_cast<size_t>(inv_idx) * mat_stride;
                    const uint8_t* sp_k  = spec_buf + static_cast<size_t>(k_idx) * active_packed;
                    uint8_t* rp_k        = rec_buf  + static_cast<size_t>(k_idx) * active_packed;
                    for (uint32_t r = 0u; r < erasure_count; ++r) {
                        in_k[r]  = sp_k + static_cast<size_t>(r) * len;
                        out_k[r] = rp_k + static_cast<size_t>(r) * len;
                    }
                    kt.gf8_mul_add_batch(inv_k, erasure_count, erasure_count, in_k, out_k, len, false);
                }
            }
        }

        uint8_t* other_buf = (rec_buf == bufA) ? bufB : bufA;
        uint8_t* spatial_buf = dft_nd_packed_pingpong(
            plan.dims, true, active_axes, kt, rec_buf, other_buf, active_packed, pfa_scratch);

        for (uint32_t i = 0u; i < erasure_count; ++i) {
            const uint32_t gj = plan.node_group[erasure_pos[i]];
            uint8_t* dst_shard = staged_outs[i];
            if (!use_anchor_shift) {
                for (uint32_t w = 0u; w < plan.alpha; ++w) {
                    const uint32_t phys = phys_of_log_fast(plan, gj, w);
                    memcpy(dst_shard + static_cast<size_t>(phys) * subpacket_bytes + off,
                           spatial_buf + static_cast<size_t>(w) * active_packed + static_cast<size_t>(i) * len,
                           len);
                }
            } else {
                for (uint32_t w_u = 0u; w_u < plan.alpha; ++w_u) {
                    uint32_t u_c[3] = {0u, 0u, 0u};
                    unpack_coords(plan.dims, w_u, u_c);
                    uint32_t s_rem = 0u;
                    for (uint32_t ax = 0u; ax < plan.dims; ++ax) {
                        if ((active_axes & (1u << ax)) != 0u) s_rem += u_c[ax];
                    }
                    u_c[g_anc] = (u_c[g_anc] + 3u * kDftM - s_rem) % kDftM;
                    const uint32_t w_z = pack_coords(plan.dims, u_c);
                    const uint32_t phys = phys_of_log_fast(plan, gj, w_z);
                    memcpy(dst_shard + static_cast<size_t>(phys) * subpacket_bytes + off,
                           spatial_buf + static_cast<size_t>(w_u) * active_packed + static_cast<size_t>(i) * len,
                           len);
                }
            }
        }
    }
    return LYNX_SUCCESS;
}

LYNX_NOINLINE LynxResult dft_decode_multi_dispatch(
    const DftPlan&                    plan,
    const lynx_internal::KernelTable& kt,
    const uint8_t* const*             shards,
    const uint32_t*                   erasure_pos,
    uint32_t                          erasure_count,
    size_t                            subpacket_bytes,
    uint8_t* const*                   staged_outs,
    void*                             ws,
    size_t                            ws_bytes) noexcept {
    static constexpr size_t kGpBytes = (sizeof(DftGroupPartition) + 63u) & ~size_t{63u};
    uintptr_t u = reinterpret_cast<uintptr_t>(ws);
    const uintptr_t al = (u + 63u) & ~uintptr_t{63u};
    const size_t pad = static_cast<size_t>(al - u);
    if (ws_bytes <= pad + kGpBytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    uint8_t* base = static_cast<uint8_t*>(ws) + pad;
    auto* gp = static_cast<DftGroupPartition*>(memmove(base, base, sizeof(DftGroupPartition)));
    uint8_t* ws_rem = base + kGpBytes;
    const size_t ws_rem_bytes = ws_bytes - pad - kGpBytes;

    bool all_same_group = true;
    bool has_same_g_erasure = false;
    const uint32_t g0 = plan.node_group[erasure_pos[0]];
    uint32_t active_axes = 0u;
    uint8_t is_erased[kDftMaxTotalNodes] = {};
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        const uint32_t ep = erasure_pos[i];
        if (ep < kDftMaxTotalNodes) {
            is_erased[ep] = 1u;
        }
        const uint32_t gi = plan.node_group[ep];
        if (gi != g0) {
            all_same_group = false;
        }
        if (gi < plan.dims) {
            active_axes |= (1u << gi);
        } else {
            has_same_g_erasure = true;
        }
    }
    const bool use_anchor_shift = (!all_same_group && !has_same_g_erasure && g0 < plan.dims);
    const uint32_t g_anc = g0;
    if (use_anchor_shift) {
        active_axes &= ~(1u << g_anc);
    }
    build_group_partition(plan, plan.n, is_erased, erasure_count, gp);

    if (all_same_group) {
        return dft_decode_same_group_core(
            plan, kt, *gp, shards, erasure_pos, erasure_count, g0,
            subpacket_bytes, staged_outs, ws_rem, ws_rem_bytes);
    }
    return dft_decode_multigroup_core(
        plan, kt, *gp, shards, erasure_pos, erasure_count, active_axes,
        use_anchor_shift, g_anc, subpacket_bytes, staged_outs, ws_rem, ws_rem_bytes);
}

} // namespace

LynxResult dft_decode_erasures_staged_simd(const DftPlan&                    plan,
                                           const lynx_internal::KernelTable& kt,
                                           const uint8_t* const*             shards,
                                           const uint32_t*                   erasure_pos,
                                           uint32_t                          erasure_count,
                                           size_t                            subpacket_bytes,
                                           uint8_t* const*                   staged_outs,
                                           void*                             ws,
                                           size_t                            ws_bytes,
                                           bool                              skip_final_verify) noexcept {
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, nullptr);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    if (erasure_count == 0u) {
        return skip_final_verify
            ? LYNX_SUCCESS
            : dft_verify_simd(plan, kt, shards, subpacket_bytes, ws, ws_bytes);
    }
    if (erasure_count > plan.r) {
        return LYNX_UNCORRECTABLE;
    }
    const size_t req = dft_simd_decode_ws_bytes(plan);
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    LynxResult rc = LYNX_SUCCESS;
    if (erasure_count == 1u) {
        rc = dft_repair_single_simd(
            plan, kt, erasure_pos[0], shards, staged_outs[0], subpacket_bytes, false, nullptr);
    } else {
        rc = dft_decode_multi_dispatch(
            plan, kt, shards, erasure_pos, erasure_count, subpacket_bytes, staged_outs, ws, ws_bytes);
    }
    if (rc != LYNX_SUCCESS || skip_final_verify) {
        return rc;
    }
    return dft_verify_with_staged(
        plan, kt, shards, erasure_pos, erasure_count, staged_outs, subpacket_bytes, ws, ws_bytes);
}

// ============================================================================
// 5. Multi-Row-Packed Spectral GRS Bounded-Distance Decode (2e + s <= R)
// ============================================================================

namespace {

LYNX_NOINLINE LynxResult dft_bdd_discover_errors(
    const DftPlan&             plan,
    const lynx_internal::KernelTable& kt,
    const uint8_t* const*             shards,
    const uint32_t*                   erasure_pos,
    uint32_t                          erasure_count,
    size_t                            subpacket_bytes,
    void*                             ws,
    size_t                            ws_bytes,
    uint32_t                          out_err_pos[kDftMaxGroupSize],
    uint32_t*                         out_err_count,
    uint32_t                          out_union_pos[kDftMaxGroupSize],
    uint32_t*                         out_union_count) noexcept {
    const size_t stride     = dft_dec_legacy_stride(plan);
    const size_t packed_len = static_cast<size_t>(plan.r) * stride;
    const size_t buf_bytes  = align64(static_cast<size_t>(plan.alpha) * packed_len);
    const size_t pfa_bytes  = align64(20u * packed_len);
    uint8_t* bufA = static_cast<uint8_t*>(ws);
    uint8_t* bufB = bufA + buf_bytes;
    uint8_t* pfa_scratch = (kt.dft15_pfa == nullptr && 2u * buf_bytes + pfa_bytes <= ws_bytes)
                               ? (bufB + buf_bytes)
                               : nullptr;
    const uint32_t full_axes = (1u << plan.dims) - 1u;

    uint8_t is_erased[kMaxNodes];
    memset(is_erased, 0, sizeof(is_erased));
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        is_erased[erasure_pos[i]] = 1u;
    }

    DftGroupPartition gp{};
    build_group_partition(plan, plan.n, is_erased, plan.r, &gp);

    uint8_t err_seen[kMaxNodes];
    memset(err_seen, 0, sizeof(err_seen));

    uint8_t x_k[kMaxNodes];
    uint8_t s_k[kDftMaxGroupSize];
    uint32_t local_err[kDftMaxGroupSize];

    // Pass 1: packed syndrome assembly (stride == len so tail strips leave 0 uninit bytes) +
    // ONE multi-row-packed forward DFT + per-freq GRS BDD.
    for (size_t off = 0u; off < subpacket_bytes; off += stride) {
        const size_t len = (subpacket_bytes - off < stride) ? (subpacket_bytes - off) : stride;
        const size_t active_packed = static_cast<size_t>(plan.r) * len;
        assemble_syndromes_packed(plan, kt, gp, shards, plan.r,
                                  subpacket_bytes, off, len, len, bufA, bufB, buf_bytes);
        uint8_t* synd_spec = dft_nd_packed_pingpong(
            plan.dims, false, full_axes, kt, bufA, bufB, active_packed, pfa_scratch);

        for (uint32_t k_idx = 0u; k_idx < plan.alpha; ++k_idx) {
            const uint8_t* sk_base = synd_spec + static_cast<size_t>(k_idx) * active_packed;
            bool any_nz = false;
            for (uint32_t row = 0u; row < plan.r; ++row) {
                if (!is_all_zero_u8(sk_base + static_cast<size_t>(row) * len, len)) {
                    any_nz = true;
                    break;
                }
            }
            if (!any_nz) {
                continue;
            }
            uint32_t k_coords[3];
            unpack_coords(plan.dims, k_idx, k_coords);
            for (uint32_t j = 0u; j < plan.n; ++j) {
                x_k[j] = freq_eval_point(plan, j, k_coords);
            }
            for (size_t b = 0u; b < len; ++b) {
                bool nz_b = false;
                for (uint32_t row = 0u; row < plan.r; ++row) {
                    const uint8_t sv = sk_base[static_cast<size_t>(row) * len + b];
                    s_k[row] = sv;
                    if (sv != 0u) {
                        nz_b = true;
                    }
                }
                if (!nz_b) {
                    continue;
                }
                uint32_t local_cnt = 0u;
                if (!grs_bdd_gf8(plan.n, plan.r, x_k, s_k, erasure_pos, erasure_count,
                                 local_err, nullptr, &local_cnt, nullptr)) {
                    return LYNX_UNCORRECTABLE;
                }
                for (uint32_t i = 0u; i < local_cnt; ++i) {
                    err_seen[local_err[i]] = 1u;
                }
            }
        }
    }

    uint32_t err_count = 0u;
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (err_seen[j] != 0u) {
            if (err_count >= plan.r) {
                return LYNX_UNCORRECTABLE;
            }
            out_err_pos[err_count++] = j;
        }
    }
    if (2u * err_count + erasure_count > plan.r) {
        return LYNX_UNCORRECTABLE;
    }

    uint32_t union_count = 0u;
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        out_union_pos[union_count++] = erasure_pos[i];
    }
    for (uint32_t i = 0u; i < err_count; ++i) {
        out_union_pos[union_count++] = out_err_pos[i];
    }
    *out_err_count   = err_count;
    *out_union_count = union_count;
    return LYNX_SUCCESS;
}

} // namespace

LynxResult dft_decode_bdd_staged_simd(const DftPlan&             plan,
                                      const lynx_internal::KernelTable& kt,
                                      const uint8_t* const*             shards,
                                      const uint32_t*                   erasure_pos,
                                      uint32_t                          erasure_count,
                                      size_t                            subpacket_bytes,
                                      uint8_t* const*                   staged_pool,
                                      uint32_t*                         out_union_pos,
                                      uint32_t*                         out_union_count,
                                      uint32_t*                         out_err_pos,
                                      uint32_t*                         out_err_count,
                                      void*                             ws,
                                      size_t                            ws_bytes) noexcept {
    const LynxResult sz_r = check_subpacket_bytes(subpacket_bytes, plan.alpha, nullptr);
    if (sz_r != LYNX_SUCCESS) {
        return sz_r;
    }
    const size_t req = dft_simd_decode_ws_bytes(plan);
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    uint32_t err_pos[kDftMaxGroupSize];
    uint32_t err_count = 0u;
    uint32_t union_pos[kDftMaxGroupSize];
    uint32_t union_count = 0u;
    const LynxResult disc_r = dft_bdd_discover_errors(
        plan, kt, shards, erasure_pos, erasure_count, subpacket_bytes,
        ws, ws_bytes, err_pos, &err_count, union_pos, &union_count);
    if (disc_r != LYNX_SUCCESS) {
        return disc_r;
    }

    if (union_count == 0u) {
        if (dft_verify_simd(plan, kt, shards, subpacket_bytes, ws, ws_bytes) != LYNX_SUCCESS) {
            return LYNX_UNCORRECTABLE;
        }
        *out_union_count = 0u;
        *out_err_count = 0u;
        return LYNX_SUCCESS;
    }

    const LynxResult dec_r = dft_decode_erasures_staged_simd(
        plan, kt, shards, union_pos, union_count, subpacket_bytes,
        staged_pool, ws, ws_bytes, false);
    if (dec_r != LYNX_SUCCESS) {
        return (dec_r == LYNX_INTEGRITY_FAILURE) ? LYNX_UNCORRECTABLE : dec_r;
    }

    const size_t shard_bytes = static_cast<size_t>(plan.alpha) * subpacket_bytes;
    uint32_t real_cnt = 0u;
    for (uint32_t i = 0u; i < err_count; ++i) {
        const uint32_t node = err_pos[i];
        if (memcmp(shards[node], staged_pool[erasure_count + i], shard_bytes) != 0) {
            if (out_err_pos != nullptr) {
                out_err_pos[real_cnt] = node;
            }
            ++real_cnt;
        }
    }
    if (2u * real_cnt + erasure_count > plan.r) {
        return LYNX_UNCORRECTABLE;
    }

    for (uint32_t i = 0u; i < union_count; ++i) {
        out_union_pos[i] = union_pos[i];
    }
    *out_union_count = union_count;
    *out_err_count = real_cnt;
    return LYNX_SUCCESS;
}

} // namespace detail
} // namespace cyclic
} // namespace lynx
