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
            aa = static_cast<uint8_t>(aa ^ 0x1Bu);
        }
        bb = static_cast<uint8_t>(bb >> 1u);
    }
    return p;
}

struct DftOmega15Simd {
    uint8_t pow[15];
    uint8_t f15_fwd[15u * 15u];
    uint8_t f15_inv[15u * 15u];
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
    return t;
}

constexpr DftOmega15Simd kOm15 = make_omega15_simd();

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

// Multi-row-packed (g-1)-D ping-pong DFT over (Z/15Z)^dims via 15x15 kt.gf8_mul_add_batch!
// `bufA` and `bufB` each have `alpha * packed_len` bytes (`packed_len = num_rows * stride`).
// Zero line_buf copies: Axis 0 reads bufA -> writes bufB; Axis 1 reads bufB -> writes bufA;
// Axis 2 (dims==3) reads bufA -> writes bufB! Returns pointer to final output buffer (bufA or bufB).
uint8_t* dft_nd_packed_pingpong(uint32_t                          dims,
                                bool                              inverse,
                                const lynx_internal::KernelTable& kt,
                                uint8_t*                          bufA,
                                uint8_t*                          bufB,
                                size_t                            packed_len) noexcept {
    const uint8_t* const f15 = inverse ? kOm15.f15_inv : kOm15.f15_fwd;
    const uint32_t alpha = (dims == 2u) ? kDftAlphaG3 : kDftAlphaG4;
    const uint8_t* in_p[15];
    uint8_t* out_p[15];

    // Axis 0: bufA -> bufB
    for (uint32_t base = 0u; base < alpha; base += kDftM) {
        for (uint32_t z0 = 0u; z0 < kDftM; ++z0) {
            const size_t off = static_cast<size_t>(base + z0) * packed_len;
            in_p[z0]  = bufA + off;
            out_p[z0] = bufB + off;
        }
        kt.gf8_mul_add_batch(f15, 15u, 15u, in_p, out_p, packed_len, false);
    }

    // Axis 1: bufB -> bufA
    const uint32_t z2_lim = (dims == 2u) ? 1u : kDftM;
    for (uint32_t z2 = 0u; z2 < z2_lim; ++z2) {
        const uint32_t plane = z2 * (kDftM * kDftM);
        for (uint32_t z0 = 0u; z0 < kDftM; ++z0) {
            for (uint32_t z1 = 0u; z1 < kDftM; ++z1) {
                const size_t off = static_cast<size_t>(plane + z1 * kDftM + z0) * packed_len;
                in_p[z1]  = bufB + off;
                out_p[z1] = bufA + off;
            }
            kt.gf8_mul_add_batch(f15, 15u, 15u, in_p, out_p, packed_len, false);
        }
    }

    if (dims == 2u) {
        return bufA;
    }

    // Axis 2 (G4 only): bufA -> bufB
    for (uint32_t xy = 0u; xy < kDftAlphaG3; ++xy) {
        for (uint32_t z2 = 0u; z2 < kDftM; ++z2) {
            const size_t off = static_cast<size_t>(z2 * kDftAlphaG3 + xy) * packed_len;
            in_p[z2]  = bufA + off;
            out_p[z2] = bufB + off;
        }
        kt.gf8_mul_add_batch(f15, 15u, 15u, in_p, out_p, packed_len, false);
    }
    return bufB;
}

// Helper: partition a set of active nodes into per-group node lists + packed Vandermonde beta^row matrices.
// Since sum_g cnt[g] <= kMaxNodes (256), packing all groups sequentially into `mat_pool` cuts
// stack usage from ~37 KiB down to ~9.3 KiB!
struct DftGroupPartition {
    uint8_t        nodes[kDftMaxGroups][kMaxNodes];
    uint32_t       cnt[kDftMaxGroups];
    const uint8_t* mat[kDftMaxGroups];
    uint8_t        mat_pool[kDftMaxGroupSize * kMaxNodes]; // [row * cnt + ci] = beta^row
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

// Assemble spatial syndromes S[w][0..num_rows-1] packed as `out_buf[(w * num_rows + row) * row_stride]`
// (each entry has `len` bytes) reading every active shard STRICTLY ONCE via group-factorized
// 15-subpacket fiber closure!
void assemble_syndromes_packed(const DftPlan&                    plan,
                               const lynx_internal::KernelTable& kt,
                               const DftGroupPartition&          gp,
                               const uint8_t* const*             shards,
                               uint32_t                          num_rows,
                               size_t                            subpacket_bytes,
                               size_t                            off,
                               size_t                            len,
                               size_t                            row_stride,
                               uint8_t*                          out_buf) noexcept {
    const size_t w_stride = static_cast<size_t>(num_rows) * row_stride;
    const uint8_t* in_p[kMaxNodes];
    uint8_t* dst_p[kDftMaxGroupSize];

    // 1. Group g == plan.dims (shift == 0 for every row!): initialize out_buf directly (acc = false).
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
            kt.gf8_mul_add_batch(gp.mat[same_g], num_rows, same_cnt, in_p, dst_p, len, false);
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
                    kt.gf8_mul_add_batch(gp.mat[g], num_rows, cg, in_p, dst_p, len, true);
                }
            }
        }
    }
}

bool build_erasure_inverses_dft(const DftPlan& plan,
                                const uint32_t* erasure_pos,
                                uint32_t erasure_count,
                                uint8_t* inv_tables) noexcept {
    uint8_t mat[kDftMaxGroupSize * kDftMaxGroupSize];
    uint8_t work[kDftMaxGroupSize * kDftMaxGroupSize];
    const size_t mat_stride = static_cast<size_t>(erasure_count) * erasure_count;

    for (uint32_t k_idx = 0u; k_idx < plan.alpha; ++k_idx) {
        uint32_t k_coords[3];
        unpack_coords(plan.dims, k_idx, k_coords);

        uint8_t x_e[kDftMaxGroupSize];
        for (uint32_t c = 0u; c < erasure_count; ++c) {
            x_e[c] = freq_eval_point(plan, erasure_pos[c], k_coords);
            mat[c] = 1u;
        }
        for (uint32_t row = 1u; row < erasure_count; ++row) {
            for (uint32_t c = 0u; c < erasure_count; ++c) {
                mat[static_cast<size_t>(row) * erasure_count + c] =
                    gf8_mul(mat[static_cast<size_t>(row - 1u) * erasure_count + c], x_e[c]);
            }
        }
        if (!gf8_mat_inv(mat, inv_tables + static_cast<size_t>(k_idx) * mat_stride,
                         erasure_count, work)) {
            return false;
        }
    }
    return true;
}

// Helper for single-node repair (shared core for both subpacket-table and contiguous-shard APIs).
LynxResult dft_repair_single_core(const DftPlan&                    plan,
                                  const lynx_internal::KernelTable& kt,
                                  uint32_t                          target,
                                  const uint8_t* const* const*      helper_subpkts, // non-null iff subpacket mode
                                  const uint8_t* const*             shards,         // non-null iff contiguous mode
                                  uint8_t*                          target_out,
                                  size_t                            subpacket_bytes,
                                  bool                              verify_row15_witness,
                                  uint64_t*                         out_subpackets_read) noexcept {
    if (verify_row15_witness && !plan.has_witness) {
        return LYNX_UNSUPPORTED;
    }
    const uint32_t a_star = plan.node_group[target];
    const uint32_t z2_lim = (plan.dims == 2u) ? 1u : kDftM;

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
        return shards[node] + static_cast<size_t>(phys) * subpacket_bytes;
    };

    // Row-15 zero-extra-I/O witness check (strictly BEFORE mutating a single byte of target_out!).
    if (verify_row15_witness) {
        const uint8_t bf15 = plan.beta_pow15[target];
        uint32_t wit_nodes[kMaxNodes];
        uint8_t wit_coeffs[kMaxNodes];
        uint32_t wit_cnt = 0u;
        for (uint32_t j = 0u; j < plan.n; ++j) {
            if (j == target) {
                continue;
            }
            const uint8_t c = static_cast<uint8_t>(plan.beta_pow15[j] ^ bf15);
            if (c != 0u) {
                wit_nodes[wit_cnt] = j;
                wit_coeffs[wit_cnt] = c;
                ++wit_cnt;
            }
        }
        static constexpr size_t kWitStrip = 1024u;
        alignas(64) uint8_t witness_acc[kWitStrip];
        const uint8_t* wit_base[kMaxNodes];
        const uint8_t* wit_ptrs[kMaxNodes];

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
                uint32_t phys_g[kDftMaxGroups];
                for (uint32_t g = 0u; g <= plan.dims; ++g) {
                    phys_g[g] = phys_of_log_fast(plan, g, w);
                }
                for (uint32_t ci = 0u; ci < wit_cnt; ++ci) {
                    const uint32_t j = wit_nodes[ci];
                    wit_base[ci] = subpkt_ptr(j, phys_g[plan.node_group[j]]);
                }
                for (size_t off = 0u; off < subpacket_bytes; off += kWitStrip) {
                    const size_t len = (subpacket_bytes - off < kWitStrip)
                                           ? (subpacket_bytes - off)
                                           : kWitStrip;
                    for (uint32_t ci = 0u; ci < wit_cnt; ++ci) {
                        wit_ptrs[ci] = wit_base[ci] + off;
                    }
                    kt.gf8_lincomb(witness_acc, wit_ptrs, wit_coeffs, wit_cnt, len, false);
                    if (!is_all_zero_u8(witness_acc, len)) {
                        return LYNX_INTEGRITY_FAILURE;
                    }
                }
            }
        }
    }

    // Partition helpers by group g and precompute packed ratio^row matrices [15][cnt_g] ONCE!
    // Packing all 4 groups sequentially into `g_coef_pool[15 * 256]` keeps stack < 9 KiB!
    uint8_t  g_nodes[kDftMaxGroups][kMaxNodes];
    uint32_t g_cnt[kDftMaxGroups] = {0u, 0u, 0u, 0u};
    uint8_t  g_coef_pool[kDftM * kMaxNodes];
    uint8_t* g_coef[kDftMaxGroups] = {g_coef_pool, g_coef_pool, g_coef_pool, g_coef_pool};
    const uint8_t inv_bf = gf8_inv(plan.beta[target]);
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (j == target) {
            continue;
        }
        const uint32_t gj = plan.node_group[j];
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

    const uint8_t* src_p[kMaxNodes];
    uint8_t* dst_p[kDftM];

    // Phase 1: Same-group helpers (g == a_star) initialize ALL alpha target subpackets directly
    // (0 memset pass, pure XOR on row == 0, gf8_lincomb on row > 0!).
    const uint32_t same_cnt = g_cnt[a_star];
    if (same_cnt > 0u) {
        for (uint32_t c2 = 0u; c2 < z2_lim; ++c2) {
            for (uint32_t c1 = 0u; c1 < kDftM; ++c1) {
                for (uint32_t c0 = 0u; c0 < kDftM; ++c0) {
                    const uint32_t z[3] = {c0, c1, c2};
                    const uint32_t w_t = pack_coords(plan.dims, z);
                    uint32_t row = 0u;
                    if (a_star < plan.dims) {
                        row = z[a_star];
                    } else {
                        const uint32_t s = (plan.dims == 2u) ? (c0 + c1) : (c0 + c1 + c2);
                        row = (kDftM - (s % kDftM)) % kDftM;
                    }
                    const uint32_t phys = phys_of_log_fast(plan, a_star, w_t);
                    uint8_t* dst = target_out + static_cast<size_t>(phys) * subpacket_bytes;
                    for (uint32_t ci = 0u; ci < same_cnt; ++ci) {
                        src_p[ci] = subpkt_ptr(g_nodes[a_star][ci], phys);
                    }
                    if (row == 0u) {
                        kt.xor_multi_region(dst, src_p, same_cnt, subpacket_bytes, false);
                    } else {
                        kt.gf8_lincomb(dst, src_p,
                                       g_coef[a_star] + static_cast<size_t>(row) * same_cnt,
                                       same_cnt, subpacket_bytes, false);
                    }
                }
            }
        }
    } else {
        memset(target_out, 0, static_cast<size_t>(plan.alpha) * subpacket_bytes);
    }

    // Phase 2: Foreign-group helpers (g != a_star) — EACH foreign helper subpacket `ws_w`
    // on the hyperplane `eval_predicate(dims, ws_w, a_star)` is read STRICTLY ONCE and
    // distributed to 15 pairwise-disjoint target subpackets via ONE 15 x cnt_g gf8_mul_add_batch!
    for (uint32_t g = 0u; g <= plan.dims; ++g) {
        if (g == a_star || g_cnt[g] == 0u) {
            continue;
        }
        const uint32_t cg = g_cnt[g];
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
                        // a_star == dims => g < dims
                        zt[g] = (zs[g] >= row) ? (zs[g] - row) : (zs[g] + kDftM - row);
                    }
                    const uint32_t w_t = pack_coords(plan.dims, zt);
                    const uint32_t p_dst = phys_of_log_fast(plan, a_star, w_t);
                    dst_p[row] = target_out + static_cast<size_t>(p_dst) * subpacket_bytes;
                }
                kt.gf8_mul_add_batch(g_coef[g], kDftM, cg, src_p, dst_p, subpacket_bytes, true);
            }
        }
    }

    if (out_subpackets_read != nullptr) {
        *out_subpackets_read = total_read;
    }
    return LYNX_SUCCESS;
}

// Phase 3 helper kept noinline so its 8 KiB stack tile does not stack onto DftGroupPartition.
LYNX_NOINLINE void dft_encode_phase3_vpinv(const DftPlan&                    plan,
                                           const lynx_internal::KernelTable& kt,
                                           uint8_t* const*                   parity_shards,
                                           size_t                            shard_bytes,
                                           uint8_t*                          ws_base) noexcept {
    alignas(64) uint8_t p3_stk[16u * 512u];
    const bool use_stk = (plan.r <= 16u);
    const size_t p3_strip = use_stk ? size_t{512u} : kDftEncStripBytes;
    uint8_t* p3_base = use_stk ? p3_stk : ws_base;
    uint8_t* s_ptrs[kDftMaxGroupSize];
    const uint8_t* s_ro[kDftMaxGroupSize];
    uint8_t* par_p[kDftMaxGroupSize];
    for (uint32_t row = 0u; row < plan.r; ++row) {
        s_ptrs[row] = p3_base + static_cast<size_t>(row) * p3_strip;
        s_ro[row]   = s_ptrs[row];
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

// Compact stack verify path A (subpacket_bytes <= 192, e.g. 202 @ 256K): 6/8-row fiber-tiled
// batching so same_g + g == 0 are read once per row block with zero/minimal strip splitting.
LYNX_NOINLINE LynxResult dft_verify_compact_fiber(const DftPlan&                    plan,
                                                  const lynx_internal::KernelTable& kt,
                                                  const DftGroupPartition&          gp,
                                                  const uint8_t* const*             shards,
                                                  size_t                            subpacket_bytes) noexcept {
    static constexpr size_t kFBufBytes = 8192u;
    alignas(64) uint8_t fbuf[kFBufBytes];
    const uint8_t* in_p[kMaxNodes];
    uint8_t* dst_p[8];

    const size_t strip = (subpacket_bytes <= 80u) ? size_t{80u} : size_t{64u};
    const uint32_t row_blk = (strip == 80u) ? 6u : 8u; // 15*6*80=7200 <= 8192, 15*8*64=7680 <= 8192!

    const uint32_t z2_lim = (plan.dims == 2u) ? 1u : kDftM;
    const uint32_t same_g = plan.dims;
    const uint32_t same_cnt = gp.cnt[same_g];
    const uint32_t g0_cnt = gp.cnt[0];

    for (uint32_t r0 = 0u; r0 < plan.r; r0 += row_blk) {
        const uint32_t rc = (plan.r - r0 < row_blk) ? (plan.r - r0) : row_blk;
        uint32_t row_sh[8];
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
    static constexpr size_t kSyndBytes = 8192u;
    alignas(64) uint8_t synd[kSyndBytes];
    const size_t strip = (plan.r <= 16u) ? size_t{512u} : size_t{256u};
    const uint8_t* in_p[kMaxNodes];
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

    const uint8_t* in_p[kMaxNodes];
    uint8_t* par_p[kDftMaxGroupSize];
    const uint32_t z2_lim = (plan.dims == 2u) ? 1u : kDftM;
    const uint32_t same_g = plan.dims;
    const uint32_t same_cnt = gp.cnt[same_g];
    const size_t shard_bytes = static_cast<size_t>(plan.alpha) * subpacket_bytes;

    // Phase 1: Same-group data nodes (shift == 0, identical phys layout to parity_shards!)
    // initialize ALL parity_shards in ONE contiguous gf8_mul_add_batch call over shard_bytes!
    if (same_cnt > 0u) {
        for (uint32_t ci = 0u; ci < same_cnt; ++ci) {
            in_p[ci] = data_shards[gp.nodes[same_g][ci]];
        }
        kt.gf8_mul_add_batch(gp.mat[same_g], plan.r, same_cnt, in_p, parity_shards, shard_bytes, false);
    } else {
        for (uint32_t row = 0u; row < plan.r; ++row) {
            memset(parity_shards[row], 0, shard_bytes);
        }
    }

    // Phase 2: Off-group data nodes via 15-subpacket fiber closure in wide 2 KiB strips
    // (0 /15 divisions, 1x data read; NO artificial 256 B strip chopping!).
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
                        kt.gf8_mul_add_batch(gp.mat[g], plan.r, cg, in_p, par_p, len, true);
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
    DftGroupPartition gp{};
    build_group_partition(plan, plan.n, nullptr, plan.r, &gp);

    // Fast 1x-read path when caller provides >= r * alpha * 64 B (e.g. decode VTC!).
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
    return dft_repair_single_core(plan, kt, target, helper_subpkts, nullptr, target_out,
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
    return dft_repair_single_core(plan, kt, target, nullptr, shards, target_out,
                                  subpacket_bytes, verify_row15_witness, out_subpackets_read);
}

// ============================================================================
// 4. Multi-Row-Packed Ping-Pong Spectral MDS Erasure Decode (+0 B ws!)
// ============================================================================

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

    // Fast sub-K single-erasure dispatch (reads ~30-40% of stripe instead of full N-1!)
    if (erasure_count == 1u) {
        const LynxResult rc = dft_repair_single_simd(
            plan, kt, erasure_pos[0], shards, staged_outs[0], subpacket_bytes, false, nullptr);
        if (rc != LYNX_SUCCESS || skip_final_verify) {
            return rc;
        }
        const uint8_t* cand[kMaxNodes];
        for (uint32_t j = 0u; j < plan.n; ++j) {
            cand[j] = shards[j];
        }
        cand[erasure_pos[0]] = staged_outs[0];
        return dft_verify_simd(plan, kt, cand, subpacket_bytes, ws, ws_bytes);
    }

    const size_t inv_bytes = align64(static_cast<size_t>(plan.alpha) *
                                     static_cast<size_t>(erasure_count) *
                                     static_cast<size_t>(erasure_count));
    uint8_t* ptr = static_cast<uint8_t*>(ws);
    uint8_t* inv_tables = ptr;
    ptr += inv_bytes;
    const size_t rem_ws = ws_bytes - inv_bytes;

    // Dynamically size strip width to fill existing +0 B workspace for 2 ping-pong buffers
    // `bufA` & `bufB` of size `align64(alpha * erasure_count * stride)`.
    // Using `half_ws = (rem_ws / 2) & ~63` guarantees `align64(alpha * e * stride) <= half_ws`,
    // so `inv_bytes + 2 * align64(alpha * e * stride) <= ws_bytes` for EVERY valid 64B-aligned ws!
    const size_t half_ws = (rem_ws / 2u) & ~size_t{63u};
    const size_t per_byte = static_cast<size_t>(plan.alpha) * static_cast<size_t>(erasure_count);
    size_t stride = (half_ws / per_byte) & ~size_t{63u};
    if (stride == 0u) {
        stride = (half_ws / per_byte) & ~size_t{15u};
    }
    if (stride == 0u) {
        stride = half_ws / per_byte;
    }
    if (stride > 256u) {
        stride = 256u;
    }
    if (stride == 0u) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const size_t buf_bytes = align64(per_byte * stride);
    if (inv_bytes + buf_bytes + per_byte * stride > ws_bytes) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }
    uint8_t* bufA = ptr;
    uint8_t* bufB = ptr + buf_bytes;

    if (!build_erasure_inverses_dft(plan, erasure_pos, erasure_count, inv_tables)) {
        return LYNX_INTERNAL_ERROR;
    }

    uint8_t is_erased[kMaxNodes];
    memset(is_erased, 0, sizeof(is_erased));
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        is_erased[erasure_pos[i]] = 1u;
    }
    DftGroupPartition gp{};
    build_group_partition(plan, plan.n, is_erased, erasure_count, &gp);

    const size_t mat_stride = static_cast<size_t>(erasure_count) * erasure_count;
    const uint8_t* in_k[kDftMaxGroupSize];
    uint8_t* out_k[kDftMaxGroupSize];

    for (size_t off = 0u; off < subpacket_bytes; off += stride) {
        const size_t len = (subpacket_bytes - off < stride) ? (subpacket_bytes - off) : stride;
        const size_t active_packed = static_cast<size_t>(erasure_count) * len;

        // 1. Assemble all `erasure_count` spatial syndrome rows densely packed with stride `len`
        //    so tail strips (`len < stride`) never leave indeterminate padding bytes in bufA!
        assemble_syndromes_packed(plan, kt, gp, shards, erasure_count,
                                  subpacket_bytes, off, len, len, bufA);

        // 2. ONE multi-row-packed forward 2D/3D DFT (0 line_buf copies, 15x15 gf8_mul_add_batch!).
        uint8_t* spec_buf = dft_nd_packed_pingpong(plan.dims, false, kt, bufA, bufB, active_packed);
        uint8_t* rec_buf  = (spec_buf == bufA) ? bufB : bufA;

        // 3. Per-frequency e x e Vandermonde inverse directly from spec_buf -> rec_buf (0 copies!).
        for (uint32_t k_idx = 0u; k_idx < plan.alpha; ++k_idx) {
            const uint8_t* inv_k = inv_tables + static_cast<size_t>(k_idx) * mat_stride;
            const uint8_t* sp_k  = spec_buf + static_cast<size_t>(k_idx) * active_packed;
            uint8_t* rp_k        = rec_buf  + static_cast<size_t>(k_idx) * active_packed;
            for (uint32_t r = 0u; r < erasure_count; ++r) {
                in_k[r]  = sp_k + static_cast<size_t>(r) * len;
                out_k[r] = rp_k + static_cast<size_t>(r) * len;
            }
            kt.gf8_mul_add_batch(inv_k, erasure_count, erasure_count, in_k, out_k, len, false);
        }

        // 4. ONE multi-row-packed inverse 2D/3D DFT!
        uint8_t* other_buf = (rec_buf == bufA) ? bufB : bufA;
        uint8_t* spatial_buf = dft_nd_packed_pingpong(plan.dims, true, kt, rec_buf, other_buf, active_packed);

        // 5. Scatter reconstructed subpackets into staged_outs[0..erasure_count-1].
        for (uint32_t i = 0u; i < erasure_count; ++i) {
            const uint32_t gj = plan.node_group[erasure_pos[i]];
            uint8_t* dst_shard = staged_outs[i];
            for (uint32_t w = 0u; w < plan.alpha; ++w) {
                const uint32_t phys = phys_of_log_fast(plan, gj, w);
                memcpy(dst_shard + static_cast<size_t>(phys) * subpacket_bytes + off,
                       spatial_buf + static_cast<size_t>(w) * active_packed + static_cast<size_t>(i) * len,
                       len);
            }
        }
    }

    if (skip_final_verify) {
        return LYNX_SUCCESS;
    }

    const uint8_t* cand[kMaxNodes];
    for (uint32_t j = 0u; j < plan.n; ++j) {
        cand[j] = shards[j];
    }
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        cand[erasure_pos[i]] = staged_outs[i];
    }
    return dft_verify_simd(plan, kt, cand, subpacket_bytes, ws, ws_bytes);
}

// ============================================================================
// 5. Multi-Row-Packed Spectral GRS Bounded-Distance Decode (2e + s <= R)
// ============================================================================

LynxResult dft_decode_bdd_staged_simd(const DftPlan&                    plan,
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
    const size_t req = dft_simd_decode_ws_bytes(plan);
    if (ws == nullptr || ws_bytes < req) {
        return LYNX_WORKSPACE_TOO_SMALL;
    }

    const size_t stride = dft_dec_legacy_stride(plan);
    const size_t packed_len = static_cast<size_t>(plan.r) * stride;
    const size_t buf_bytes  = align64(static_cast<size_t>(plan.alpha) * packed_len);
    uint8_t* bufA = static_cast<uint8_t*>(ws);
    uint8_t* bufB = bufA + buf_bytes;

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
                                  subpacket_bytes, off, len, len, bufA);
        uint8_t* synd_spec = dft_nd_packed_pingpong(plan.dims, false, kt, bufA, bufB, active_packed);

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

    uint32_t err_pos[kDftMaxGroupSize];
    uint32_t err_count = 0u;
    for (uint32_t j = 0u; j < plan.n; ++j) {
        if (err_seen[j] != 0u) {
            if (err_count >= plan.r) {
                return LYNX_UNCORRECTABLE;
            }
            err_pos[err_count++] = j;
        }
    }
    if (2u * err_count + erasure_count > plan.r) {
        return LYNX_UNCORRECTABLE;
    }

    uint32_t union_pos[kDftMaxGroupSize];
    uint32_t union_count = 0u;
    for (uint32_t i = 0u; i < erasure_count; ++i) {
        union_pos[union_count++] = erasure_pos[i];
    }
    for (uint32_t i = 0u; i < err_count; ++i) {
        union_pos[union_count++] = err_pos[i];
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
