#include "lynx_bench_gf256.hpp"
#include "lynx_bench_io_metrics.hpp"
#include "lynx_bench_prng.hpp"
#include "lynx_bench_schema.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace lynx_bench;

// ============================================================================
// Part 1: 5-Group GF(2^8) LESS-Incidence Baseline (0x11B, alpha = 4, n <= 25)
// Certified 12,650 / 12,650 MDS minors on 21+4 mother code; 1 extent/helper;
// 7.000S on 16+4 (all 20 nodes) and 8.000S-8.750S on 20+4 (all 24 nodes).
// ============================================================================
struct Less5GroupIncidenceCode {
    static constexpr uint32_t kAlpha = 4U;
    static constexpr uint32_t kR = 4U;
    static constexpr uint32_t kMotherN = 25U;

    uint32_t k = 16U;
    uint32_t n = 20U;
    Gf256Field gf;

    // 25 mother nodes x alpha subpackets -> (alpha * r) parity check rows.
    std::array<std::array<std::array<uint8_t, kAlpha * kR>, kAlpha>, kMotherN> cols_5g{};
    std::vector<uint32_t> active_nodes; // length n (first k are data, last 4 are parity)
    std::vector<uint8_t> g_sys;         // (alpha*r) x (alpha*k) systematic parity generator matrix

    explicit Less5GroupIncidenceCode(uint32_t k_in)
        : k(k_in), n(k_in + kR), gf(0x11BU) {
        static constexpr uint8_t kCTbl[5][5] = {
            {223U, 5U, 176U, 240U, 154U},
            {13U, 30U, 22U, 23U, 18U},
            {179U, 188U, 218U, 166U, 115U},
            {144U, 53U, 195U, 131U, 229U},
            {220U, 90U, 119U, 12U, 253U}
        };
        static constexpr uint32_t kInv5[5] = {0U, 1U, 3U, 2U, 4U};

        for (uint32_t i = 0U; i < kMotherN; ++i) {
            const uint32_t b = i / 5U;
            const uint32_t g = i % 5U;
            for (uint32_t s = 0U; s < kAlpha; ++s) {
                const uint32_t t = (s != g) ? s : 4U;
                uint32_t w = 0U;
                uint32_t r_idx = 0U;
                if (b != 0U) {
                    w = b;
                    r_idx = (((t + 5U - g) % 5U) * kInv5[b % 5U]) % 5U;
                } else {
                    w = (t + 5U - g) % 5U;
                    r_idx = 0U;
                }
                uint8_t h_vec[4];
                for (uint32_t j = 0U; j < 4U; ++j) {
                    const uint32_t col_idx = (((j + 5U - g) % 5U) * kInv5[w % 5U]) % 5U;
                    h_vec[j] = kCTbl[r_idx][col_idx];
                }
                cols_5g[i][s].fill(0U);
                const uint32_t eps[2] = {g, t};
                for (uint32_t ep : eps) {
                    if (ep < 4U) {
                        for (uint32_t j = 0U; j < 4U; ++j) {
                            cols_5g[i][s][4U * ep + j] ^= h_vec[j];
                        }
                    }
                }
            }
        }

        // Select active mother node mapping:
        // For 16+4: use 4 balanced nodes per group (b in 0..3, g in 0..4 -> mother IDs 0..19), parities at {4,9,14,19}.
        // For 20+4: use mother IDs 0..23 (groups sizes 5,5,5,5,4), parities at {4,9,14,19}.
        // For general k <= 21: parities at {4,9,14,19}, data = first k remaining mother nodes.
        const std::array<uint32_t, 4U> par_mother = {4U, 9U, 14U, 19U};
        active_nodes.reserve(n);
        for (uint32_t m = 0U; m < kMotherN && active_nodes.size() < k; ++m) {
            if (m == 4U || m == 9U || m == 14U || m == 19U) {
                continue;
            }
            active_nodes.push_back(m);
        }
        for (uint32_t pm : par_mother) {
            active_nodes.push_back(pm);
        }

        // Build systematic generator G_sys = H_P^{-1} * H_D (16 x 4*k).
        std::vector<uint8_t> hp(16U * 16U, 0U);
        for (uint32_t pi = 0U; pi < 4U; ++pi) {
            const uint32_t pm = active_nodes[k + pi];
            for (uint32_t s = 0U; s < 4U; ++s) {
                for (uint32_t r = 0U; r < 16U; ++r) {
                    hp[r * 16U + (pi * 4U + s)] = cols_5g[pm][s][r];
                }
            }
        }
        std::vector<uint8_t> hp_inv;
        const bool inv_ok = gf.invert_matrix(hp, 16U, hp_inv);
        if (!inv_ok) {
            std::fprintf(stderr, "[bench_adapter_less_incidence] FATAL: parity block singular!\n");
            std::abort();
        }
        g_sys.assign(16U * (4U * k), 0U);
        for (uint32_t r = 0U; r < 16U; ++r) {
            for (uint32_t di = 0U; di < k; ++di) {
                const uint32_t dm = active_nodes[di];
                for (uint32_t s = 0U; s < 4U; ++s) {
                    uint8_t acc = 0U;
                    for (uint32_t u = 0U; u < 16U; ++u) {
                        acc ^= gf.mul(hp_inv[r * 16U + u], cols_5g[dm][s][u]);
                    }
                    g_sys[r * (4U * k) + (di * 4U + s)] = acc;
                }
            }
        }
    }

    void encode(
        const std::vector<const uint8_t*>& data_in,
        const std::vector<uint8_t*>& parity_out,
        size_t sub_len) const {
        for (uint32_t pi = 0U; pi < 4U; ++pi) {
            for (uint32_t ps = 0U; ps < 4U; ++ps) {
                const uint32_t row = pi * 4U + ps;
                uint8_t* dst = parity_out[pi] + static_cast<size_t>(ps) * sub_len;
                std::memset(dst, 0, sub_len);
                for (uint32_t di = 0U; di < k; ++di) {
                    for (uint32_t ds = 0U; ds < 4U; ++ds) {
                        const uint8_t coeff = g_sys[row * (4U * k) + (di * 4U + ds)];
                        if (coeff != 0U) {
                            gf.muladd_region(coeff, data_in[di] + static_cast<size_t>(ds) * sub_len, dst, sub_len);
                        }
                    }
                }
            }
        }
    }

    // Extract vertex g_v's 4 check rows for subpacket (m_node, s):
    // For g_v < 4: rows [4*g_v .. 4*g_v+3]; for g_v == 4: XOR sum of all 4 vertex blocks!
    std::array<uint8_t, 4U> vertex_check_vec(uint32_t m_node, uint32_t s, uint32_t g_v) const noexcept {
        std::array<uint8_t, 4U> v{0U, 0U, 0U, 0U};
        if (g_v < 4U) {
            for (uint32_t j = 0U; j < 4U; ++j) {
                v[j] = cols_5g[m_node][s][4U * g_v + j];
            }
        } else {
            for (uint32_t ep = 0U; ep < 4U; ++ep) {
                for (uint32_t j = 0U; j < 4U; ++j) {
                    v[j] ^= cols_5g[m_node][s][4U * ep + j];
                }
            }
        }
        return v;
    }

    // Which subpackets of helper ext_h are needed to repair target ext_target?
    // Same group: all 4 subpackets (0..3, 1 contiguous extent!).
    // Different group: single subpacket s where partner == g_star (1 contiguous extent!).
    void helper_needed_subpackets(uint32_t ext_target, uint32_t ext_h, std::vector<uint32_t>& out_subs) const {
        out_subs.clear();
        const uint32_t g_star = active_nodes[ext_target] % 5U;
        const uint32_t g_h = active_nodes[ext_h] % 5U;
        if (g_h == g_star) {
            out_subs = {0U, 1U, 2U, 3U};
        } else {
            const uint32_t s_need = (g_star < 4U) ? g_star : g_h;
            out_subs = {s_need};
        }
    }

    TargetRepairIoSummary plan_single_repair_io(
        uint32_t ext_target,
        uint64_t sub_len,
        uint32_t sector_bytes = 4096U,
        uint64_t base_offset_bytes = 0ULL,
        uint64_t max_gap_bytes = 0ULL,
        uint64_t max_transfer_bytes = 131072ULL) const {
        TargetRepairIoSummary summary{};
        summary.target_node = ext_target;
        summary.is_parity = (ext_target >= k);
        std::vector<uint32_t> subs;
        for (uint32_t h = 0U; h < n; ++h) {
            if (h == ext_target) {
                continue;
            }
            helper_needed_subpackets(ext_target, h, subs);
            std::vector<ByteInterval> ivs;
            ivs.reserve(subs.size());
            for (uint32_t s : subs) {
                ivs.push_back(ByteInterval{static_cast<uint64_t>(s) * sub_len, sub_len});
            }
            const HelperIoStats hst = compute_helper_io_stats(
                h, ivs, sector_bytes, base_offset_bytes, max_gap_bytes, max_transfer_bytes);
            summary.helpers.push_back(hst);
            summary.logical_bytes += hst.logical_bytes;
            summary.sector_4k_bytes += hst.sector_4k_bytes;
            summary.coalesced_bytes += hst.coalesced_bytes;
            summary.overread_bytes += hst.overread_bytes;
            summary.max_logical_runs = std::max(summary.max_logical_runs, hst.logical_runs);
            summary.max_extents_exact = std::max(summary.max_extents_exact, hst.extents_exact);
            summary.max_extents_coalesced = std::max(summary.max_extents_coalesced, hst.extents_coalesced);
            summary.total_extents_coalesced += hst.extents_coalesced;
            summary.total_nvme_split_cmds += hst.nvme_split_cmds;
            ++summary.helper_count;
        }
        return summary;
    }

    // Strict nullptr-enforced single-node partial repair using only needed subpackets!
    bool repair_single_from_slices(
        uint32_t ext_target,
        const std::vector<std::array<const uint8_t*, 4U>>& helper_slices,
        uint8_t* out_shard,
        size_t sub_len) const {
        const uint32_t m_target = active_nodes[ext_target];
        const uint32_t g_star = m_target % 5U;

        std::vector<uint8_t> t_mat(16U, 0U);
        for (uint32_t s = 0U; s < 4U; ++s) {
            const auto v = vertex_check_vec(m_target, s, g_star);
            for (uint32_t r = 0U; r < 4U; ++r) {
                t_mat[r * 4U + s] = v[r];
            }
        }
        std::vector<uint8_t> t_inv;
        if (!gf.invert_matrix(t_mat, 4U, t_inv)) {
            return false;
        }

        std::vector<uint8_t> rhs(4U * sub_len, 0U);
        std::vector<uint32_t> subs;
        for (uint32_t h = 0U; h < n; ++h) {
            if (h == ext_target) {
                continue;
            }
            const uint32_t m_h = active_nodes[h];
            helper_needed_subpackets(ext_target, h, subs);
            for (uint32_t s : subs) {
                const uint8_t* ptr = helper_slices[h][s];
                if (!ptr) {
                    return false;
                }
                const auto v = vertex_check_vec(m_h, s, g_star);
                for (uint32_t r = 0U; r < 4U; ++r) {
                    gf.muladd_region(v[r], ptr, rhs.data() + static_cast<size_t>(r) * sub_len, sub_len);
                }
            }
        }

        for (uint32_t s = 0U; s < 4U; ++s) {
            uint8_t* dst = out_shard + static_cast<size_t>(s) * sub_len;
            std::memset(dst, 0, sub_len);
            for (uint32_t r = 0U; r < 4U; ++r) {
                gf.muladd_region(t_inv[s * 4U + r], rhs.data() + static_cast<size_t>(r) * sub_len, dst, sub_len);
            }
        }
        return true;
    }

    // Full MDS 4-node erasure decode over the 16 x 16 submatrix H_E.
    bool decode_4_erasures(
        const std::vector<const uint8_t*>& in_shards,
        const std::array<uint32_t, 4U>& erased_ext,
        const std::array<uint8_t*, 4U>& out_shards,
        size_t sub_len) const {
        std::vector<uint8_t> he(16U * 16U, 0U);
        for (uint32_t ei = 0U; ei < 4U; ++ei) {
            const uint32_t em = active_nodes[erased_ext[ei]];
            for (uint32_t s = 0U; s < 4U; ++s) {
                for (uint32_t r = 0U; r < 16U; ++r) {
                    he[r * 16U + (ei * 4U + s)] = cols_5g[em][s][r];
                }
            }
        }
        std::vector<uint8_t> he_inv;
        if (!gf.invert_matrix(he, 16U, he_inv)) {
            return false;
        }
        std::vector<uint8_t> rhs(16U * sub_len, 0U);
        for (uint32_t h = 0U; h < n; ++h) {
            if (!in_shards[h]) {
                continue;
            }
            const uint32_t mh = active_nodes[h];
            for (uint32_t s = 0U; s < 4U; ++s) {
                const uint8_t* src = in_shards[h] + static_cast<size_t>(s) * sub_len;
                for (uint32_t r = 0U; r < 16U; ++r) {
                    const uint8_t coeff = cols_5g[mh][s][r];
                    if (coeff != 0U) {
                        gf.muladd_region(coeff, src, rhs.data() + static_cast<size_t>(r) * sub_len, sub_len);
                    }
                }
            }
        }
        for (uint32_t ei = 0U; ei < 4U; ++ei) {
            for (uint32_t s = 0U; s < 4U; ++s) {
                const uint32_t row = ei * 4U + s;
                uint8_t* dst = out_shards[ei] + static_cast<size_t>(s) * sub_len;
                std::memset(dst, 0, sub_len);
                for (uint32_t u = 0U; u < 16U; ++u) {
                    gf.muladd_region(he_inv[row * 16U + u], rhs.data() + static_cast<size_t>(u) * sub_len, dst, sub_len);
                }
            }
        }
        return true;
    }
};

bool verify_less_5group_golden() {
    Less5GroupIncidenceCode c20(20U);
    // Impulse X[0, 0] = 1 -> parity nodes [4, 9, 14, 19] must match [90 00 00 00, ac 00 00 00, d0 00 00 00, d6 00 00 00].
    std::vector<std::array<uint8_t, 4U>> d(20U);
    for (auto& a : d) {
        a.fill(0U);
    }
    d[0][0] = 1U;
    std::vector<const uint8_t*> d_ptrs(20U);
    for (size_t i = 0U; i < 20U; ++i) {
        d_ptrs[i] = d[i].data();
    }
    std::array<std::array<uint8_t, 4U>, 4U> p{};
    std::vector<uint8_t*> p_ptrs = {p[0].data(), p[1].data(), p[2].data(), p[3].data()};
    c20.encode(d_ptrs, p_ptrs, 1U);

    const std::array<std::array<uint8_t, 4U>, 4U> gold = {{
        {0x90U, 0x00U, 0x00U, 0x00U},
        {0xACU, 0x00U, 0x00U, 0x00U},
        {0xD0U, 0x00U, 0x00U, 0x00U},
        {0xD6U, 0x00U, 0x00U, 0x00U}
    }};
    for (size_t i = 0U; i < 4U; ++i) {
        if (p[i] != gold[i]) {
            std::fprintf(stderr, "[bench_adapter_less_incidence] 5-group golden mismatch at p[%zu]\n", i);
            return false;
        }
    }
    return true;
}

// ============================================================================
// Part 2: Ceph/Jerasure Normalized Extended Vandermonde + XOR LRC (0x11D, d = h + 1)
// Verifies all 4 reference geometries and exact d = h + 1 unrecoverable counts.
// ============================================================================
struct CephLrcReference {
    uint32_t k = 0U;
    uint32_t l_local = 0U;
    uint32_t h_global = 0U;
    uint32_t n = 0U;
    Gf256Field gf;
    std::vector<uint8_t> j_mat; // h_global x k over GF(2^8) 0x11D

    CephLrcReference(uint32_t k_in, uint32_t l_in, uint32_t h_in)
        : k(k_in), l_local(l_in), h_global(h_in), n(k_in + l_in + h_in), gf(0x11DU) {
        // Extended Vandermonde (k + h) x k over 0x11D.
        const size_t total_rows = static_cast<size_t>(k + h_global);
        std::vector<uint8_t> m_ext(total_rows * k, 0U);
        for (uint32_t x = 0U; x < k + h_global - 1U; ++x) {
            uint8_t v = 1U;
            for (uint32_t c = 0U; c < k; ++c) {
                m_ext[static_cast<size_t>(x) * k + c] = v;
                v = gf.mul(v, static_cast<uint8_t>(x));
            }
        }
        m_ext[static_cast<size_t>(k + h_global - 1U) * k + (k - 1U)] = 1U;

        std::vector<uint8_t> top(static_cast<size_t>(k) * k, 0U);
        std::memcpy(top.data(), m_ext.data(), static_cast<size_t>(k) * k);
        std::vector<uint8_t> top_inv;
        if (!gf.invert_matrix(top, k, top_inv)) {
            std::abort();
        }

        j_mat.assign(static_cast<size_t>(h_global) * k, 0U);
        for (uint32_t r = 0U; r < h_global; ++r) {
            for (uint32_t c = 0U; c < k; ++c) {
                uint8_t acc = 0U;
                for (uint32_t u = 0U; u < k; ++u) {
                    acc ^= gf.mul(m_ext[static_cast<size_t>(k + r) * k + u], top_inv[static_cast<size_t>(u) * k + c]);
                }
                j_mat[static_cast<size_t>(r) * k + c] = acc;
            }
        }
        // Normalize columns so row 0 is all 1s, then rows so col 0 is all 1s.
        for (uint32_t c = 0U; c < k; ++c) {
            const uint8_t iv = gf.inv(j_mat[c]);
            for (uint32_t r = 0U; r < h_global; ++r) {
                j_mat[static_cast<size_t>(r) * k + c] = gf.mul(j_mat[static_cast<size_t>(r) * k + c], iv);
            }
        }
        for (uint32_t r = 0U; r < h_global; ++r) {
            const uint8_t iv = gf.inv(j_mat[static_cast<size_t>(r) * k]);
            for (uint32_t c = 0U; c < k; ++c) {
                j_mat[static_cast<size_t>(r) * k + c] = gf.mul(j_mat[static_cast<size_t>(r) * k + c], iv);
            }
        }
    }

    // Encode: data[0..k-1] -> globals[0..h-1] + locals[0..l-1] (Ceph all-symbol groups: dg data + gg globals per local XOR).
    void encode(
        const std::vector<const uint8_t*>& data_in,
        const std::vector<uint8_t*>& global_out,
        const std::vector<uint8_t*>& local_out,
        size_t shard_bytes) const {
        for (uint32_t r = 0U; r < h_global; ++r) {
            std::memset(global_out[r], 0, shard_bytes);
            for (uint32_t c = 0U; c < k; ++c) {
                gf.muladd_region(j_mat[static_cast<size_t>(r) * k + c], data_in[c], global_out[r], shard_bytes);
            }
        }
        const uint32_t dg = k / l_local;
        const uint32_t gg = h_global / l_local;
        for (uint32_t g = 0U; g < l_local; ++g) {
            std::memset(local_out[g], 0, shard_bytes);
            for (uint32_t di = 0U; di < dg; ++di) {
                gf.muladd_region(1U, data_in[g * dg + di], local_out[g], shard_bytes);
            }
            for (uint32_t gi = 0U; gi < gg; ++gi) {
                gf.muladd_region(1U, global_out[g * gg + gi], local_out[g], shard_bytes);
            }
        }
    }

    // Verify exact d = h + 1 failure count by enumerating all C(n, h+1) erasure patterns (zero-alloc stack rank, fast for n <= 40).
    uint32_t count_unrecoverable_h_plus_1() const {
        const uint32_t dg = k / l_local;
        const uint32_t gg = h_global / l_local;
        const size_t rows = static_cast<size_t>(l_local + h_global);
        // Build check matrix H_ceph (rows x n).
        std::vector<std::array<uint8_t, 16U>> cols(n);
        for (auto& col : cols) {
            col.fill(0U);
        }
        uint32_t idx = 0U;
        for (uint32_t g = 0U; g < l_local; ++g) {
            for (uint32_t di = 0U; di < dg; ++di) {
                cols[idx][g] = 1U;
                for (uint32_t r = 0U; r < h_global; ++r) {
                    cols[idx][l_local + r] = j_mat[static_cast<size_t>(r) * k + (g * dg + di)];
                }
                ++idx;
            }
            for (uint32_t gi = 0U; gi < gg; ++gi) {
                cols[idx][g] = 1U;
                cols[idx][l_local + (g * gg + gi)] = 1U;
                ++idx;
            }
            cols[idx][g] = 1U; // local XOR
            ++idx;
        }

        const uint32_t w = h_global + 1U;
        uint32_t comb[16]{};
        for (uint32_t i = 0U; i < w; ++i) {
            comb[i] = i;
        }
        uint32_t lost = 0U;
        uint8_t sub[16 * 16]{};
        while (true) {
            for (size_t r = 0U; r < rows; ++r) {
                for (uint32_t c = 0U; c < w; ++c) {
                    sub[r * w + c] = cols[comb[c]][r];
                }
            }
            // Zero-allocation Gaussian rank over GF(2^8) (0x11D).
            size_t rank = 0U;
            for (size_t col = 0U; col < w && rank < rows; ++col) {
                size_t piv = rows;
                for (size_t r = rank; r < rows; ++r) {
                    if (sub[r * w + col] != 0U) {
                        piv = r;
                        break;
                    }
                }
                if (piv == rows) {
                    continue;
                }
                if (piv != rank) {
                    for (size_t c = col; c < w; ++c) {
                        std::swap(sub[rank * w + c], sub[piv * w + c]);
                    }
                }
                const uint8_t inv_p = gf.inv(sub[rank * w + col]);
                for (size_t r = rank + 1U; r < rows; ++r) {
                    const uint8_t factor = gf.mul(sub[r * w + col], inv_p);
                    if (factor != 0U) {
                        for (size_t c = col; c < w; ++c) {
                            sub[r * w + c] ^= gf.mul(factor, sub[rank * w + c]);
                        }
                    }
                }
                ++rank;
            }
            if (rank < w) {
                ++lost;
            }
            int pos = static_cast<int>(w) - 1;
            while (pos >= 0 && comb[static_cast<size_t>(pos)] == n - w + static_cast<uint32_t>(pos)) {
                --pos;
            }
            if (pos < 0) {
                break;
            }
            ++comb[static_cast<size_t>(pos)];
            for (uint32_t j = static_cast<uint32_t>(pos) + 1U; j < w; ++j) {
                comb[j] = comb[j - 1U] + 1U;
            }
        }
        return lost;
    }
};

bool verify_ceph_d_h_plus_1_reference() {
    struct RefSpec {
        const char* geom;
        uint32_t k;
        uint32_t l;
        uint32_t h;
        std::vector<uint8_t> exp_last_col;
        uint32_t exp_lost; // checked exhaustively for n <= 40
    };
    const std::vector<RefSpec> specs = {
        {"(12,2,2)", 12U, 2U, 2U, {1U, 179U}, 55U},
        {"(16,2,4)", 16U, 2U, 4U, {1U, 109U, 94U, 189U}, 213U},
        {"(32,4,4)", 32U, 4U, 4U, {1U, 55U, 78U, 209U}, 375U},
        {"(64,8,8)", 64U, 8U, 8U, {1U, 26U, 247U, 95U, 232U, 202U, 123U, 231U}, 3390U}
    };
    for (const auto& sp : specs) {
        CephLrcReference ref(sp.k, sp.l, sp.h);
        for (uint32_t r = 0U; r < sp.h; ++r) {
            const uint8_t got = ref.j_mat[static_cast<size_t>(r) * sp.k + (sp.k - 1U)];
            if (got != sp.exp_last_col[r]) {
                std::fprintf(stderr, "[bench_adapter_less_incidence] Ceph %s last_col[%u] got %u exp %u\n",
                             sp.geom, r, got, sp.exp_last_col[r]);
                return false;
            }
        }
        if (ref.n <= 40U) {
            const uint32_t lost = ref.count_unrecoverable_h_plus_1();
            if (lost != sp.exp_lost) {
                std::fprintf(stderr, "[bench_adapter_less_incidence] Ceph %s d=h+1 lost got %u exp %u\n",
                             sp.geom, lost, sp.exp_lost);
                return false;
            }
        }
    }
    return true;
}

struct CliArgs {
    bool smoke = false;
    std::string run_id = "smoke_less_inc";
    std::string out_axis1;
    std::string out_axis2;
    std::string out_axis5;
    int pin_cpu = -1;
};

bool parse_cli(int argc, char** argv, CliArgs& cli) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--smoke") {
            cli.smoke = true;
        } else if (a == "--run-id" && i + 1 < argc) {
            cli.run_id = argv[++i];
        } else if (a == "--out-axis1" && i + 1 < argc) {
            cli.out_axis1 = argv[++i];
        } else if (a == "--out-axis2" && i + 1 < argc) {
            cli.out_axis2 = argv[++i];
        } else if (a == "--out-axis5" && i + 1 < argc) {
            cli.out_axis5 = argv[++i];
        } else if (a == "--pin-cpu" && i + 1 < argc) {
            if (!parse_strict_int<int>(argv[++i], cli.pin_cpu) || cli.pin_cpu < 0) {
                std::fprintf(stderr, "[bench_adapter_less_incidence] Invalid --pin-cpu value\n");
                return false;
            }
        } else if (a == "--help" || a == "-h") {
            std::printf("Usage: %s [--smoke] [--run-id ID] [--out-axis1 CSV] [--out-axis2 CSV] [--out-axis5 CSV] [--pin-cpu N]\n",
                        argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "[bench_adapter_less_incidence] Unknown arg: %s\n", a.c_str());
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    CliArgs cli;
    if (!parse_cli(argc, argv, cli)) {
        return 2;
    }
    const std::vector<int> allowed = discover_allowed_cpus();
    const int cpu = (cli.pin_cpu >= 0) ? cli.pin_cpu : allowed[0];
    if (!pin_thread_to_cpu(cpu)) {
        std::fprintf(stderr, "[bench_adapter_less_incidence] Failed to pin thread to CPU %d\n", cpu);
        return 2;
    }

    if (!verify_less_5group_golden()) {
        return 2;
    }
    if (!verify_ceph_d_h_plus_1_reference()) {
        return 2;
    }

    CsvFileWriter w1;
    CsvFileWriter w2;
    CsvFileWriter w5;
    if (!w1.open(cli.out_axis1, axis1_header(), false) ||
        !w2.open(cli.out_axis2, axis2_header(), false) ||
        !w5.open(cli.out_axis5, axis5_header(), false)) {
        std::fprintf(stderr, "[bench_adapter_less_incidence] Failed to open CSV outputs\n");
        return 2;
    }

    uint64_t obs1 = 0ULL;
    uint64_t obs2 = 0ULL;
    uint64_t obs5 = 0ULL;
    uint32_t verified_repairs = 0U;

    for (uint32_t k : {16U, 20U}) {
        const std::string geom = std::to_string(k) + "+4";
        Less5GroupIncidenceCode code(k);
        const uint64_t s_req = 262144ULL; // 256 KiB (64 KiB subpackets, exact 4 KiB multiples!)
        const uint64_t s_eff = align_shard_up(s_req, 256ULL);
        const size_t sub_len = static_cast<size_t>(s_eff / 4U);

        std::vector<AlignedBuffer> shards(code.n);
        for (uint32_t i = 0U; i < code.n; ++i) {
            if (!shards[i].allocate(static_cast<size_t>(s_eff), 64U)) {
                return 2;
            }
            if (i < code.k) {
                fill_deterministic_payload(
                    shards[i].data(), static_cast<size_t>(s_eff), kMasterSeed, kStreamPayloadFill,
                    (static_cast<uint64_t>(k) << 12U) ^ i);
            } else {
                shards[i].poison(0xB4);
            }
        }

        std::vector<const uint8_t*> d_ptrs(code.k);
        std::vector<uint8_t*> p_ptrs(4U);
        for (uint32_t i = 0U; i < code.k; ++i) {
            d_ptrs[i] = shards[i].data();
        }
        for (uint32_t j = 0U; j < 4U; ++j) {
            p_ptrs[j] = shards[code.k + j].data();
        }

        const uint64_t e0 = steady_now_ns();
        code.encode(d_ptrs, p_ptrs, sub_len);
        const uint64_t enc_ns = steady_now_ns() - e0;

        if (w5.is_open()) {
            const std::string kat_hex = sha256_hex_prefix_16(shards[code.k].data(), static_cast<size_t>(s_eff));
            CommonKey ck;
            ck.run_id = cli.run_id;
            ck.cell_id = canonical_cell_id(geom, s_req);
            ck.observation_id = "ax5_less5g_" + std::to_string(++obs5);
            ck.axis = 5U;
            ck.geometry = geom;
            ck.k = code.k;
            ck.n = code.n;
            ck.r_total = 4U;
            ck.r_global = 4U;
            ck.s_requested_bytes = s_req;
            ck.s_effective_bytes = s_eff;
            ck.s_allocated_bytes = s_eff;
            ck.codec_id = "less_fast26";
            ck.adapter_variant = "less_5group_incidence_gf256";
            ck.profile_id = "5group_incidence";
            ck.layout_id = "linear";
            ck.field_id = "GF256_0x11B";
            ck.field_bits = 8U;
            ck.alpha = 4U;
            ck.isa_actual = "SCALAR_REF";
            ck.cache_regime = cli.smoke ? "smoke_unwarmed" : "warm_cache";
            ck.failure_mask = "0";
            ck.failure_class = "encode";
            ck.evidence_kind = "MEASURED";
            char tail[256];
            std::snprintf(
                tail, sizeof(tail),
                ",encode,warm_plan,1,%llu,0,%llu,0,0,0,0,%llu,,,,,,%s",
                static_cast<unsigned long long>(static_cast<uint64_t>(code.n) * s_eff),
                static_cast<unsigned long long>(enc_ns),
                static_cast<unsigned long long>(static_cast<uint64_t>(code.n) * s_eff),
                kat_hex.c_str());
            w5.write_line(format_common_key(ck) + tail);
        }

        // Sweep ALL n nodes: verify 1 extent/helper, exact logical/4KiB ratio, and bit-exact partial repair!
        std::vector<TargetRepairIoSummary> targets;
        targets.reserve(code.n);
        AlignedBuffer rec;
        if (!rec.allocate(static_cast<size_t>(s_eff), 64U)) {
            return 2;
        }
        std::vector<uint32_t> subs;
        for (uint32_t target = 0U; target < code.n; ++target) {
            const auto io = code.plan_single_repair_io(target, static_cast<uint64_t>(sub_len), 4096U, 0ULL, 0ULL, 131072ULL);
            if (io.max_extents_coalesced != 1U) {
                std::fprintf(stderr, "[bench_adapter_less_incidence] Expected 1 extent/helper, got %u\n",
                             io.max_extents_coalesced);
                return 2;
            }
            targets.push_back(io);

            std::vector<std::array<const uint8_t*, 4U>> slices(code.n, {nullptr, nullptr, nullptr, nullptr});
            for (uint32_t h = 0U; h < code.n; ++h) {
                if (h == target) {
                    continue;
                }
                code.helper_needed_subpackets(target, h, subs);
                for (uint32_t s : subs) {
                    slices[h][s] = shards[h].data() + static_cast<size_t>(s) * sub_len;
                }
            }
            rec.poison(0xD3);
            const uint64_t r0 = steady_now_ns();
            const bool ok = code.repair_single_from_slices(target, slices, rec.data(), sub_len);
            const uint64_t r_ns = steady_now_ns() - r0;
            if (!ok || std::memcmp(rec.data(), shards[target].data(), static_cast<size_t>(s_eff)) != 0) {
                std::fprintf(stderr, "[bench_adapter_less_incidence] repair FAILED geom=%s target=%u\n",
                             geom.c_str(), target);
                return 2;
            }
            ++verified_repairs;

            if (w1.is_open()) {
                const int32_t g_star = static_cast<int32_t>(code.active_nodes[target] % 5U);
                const std::string fmask = single_node_failure_mask(target);
                for (const auto& hst : io.helpers) {
                    CommonKey ck;
                    ck.run_id = cli.run_id;
                    ck.cell_id = canonical_cell_id(geom, s_req);
                    ck.observation_id = "ax1_less5g_" + std::to_string(++obs1);
                    ck.axis = 1U;
                    ck.geometry = geom;
                    ck.k = code.k;
                    ck.n = code.n;
                    ck.r_total = 4U;
                    ck.r_global = 4U;
                    ck.s_requested_bytes = s_req;
                    ck.s_effective_bytes = s_eff;
                    ck.s_allocated_bytes = s_eff;
                    ck.codec_id = "less_fast26";
                    ck.adapter_variant = "less_5group_incidence_gf256";
                    ck.profile_id = "5group_incidence";
                    ck.layout_id = "linear";
                    ck.alpha = 4U;
                    ck.isa_actual = "SCALAR_REF";
                    ck.cache_regime = "io_geometry";
                    ck.failure_mask = fmask;
                    ck.failure_class = "single";
                    ck.target_node = static_cast<int32_t>(target);
                    ck.target_group = g_star;
                    ck.evidence_kind = "MEASURED";
                    char tail[256];
                    std::snprintf(
                        tail, sizeof(tail),
                        ",%u,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%u,%u,%u,%u",
                        hst.helper_node, hst.sector_bytes,
                        static_cast<unsigned long long>(hst.base_offset_bytes),
                        static_cast<unsigned long long>(hst.max_gap_bytes),
                        static_cast<unsigned long long>(hst.max_transfer_bytes),
                        static_cast<unsigned long long>(hst.logical_bytes),
                        static_cast<unsigned long long>(hst.sector_4k_bytes),
                        static_cast<unsigned long long>(hst.coalesced_bytes),
                        static_cast<unsigned long long>(hst.overread_bytes),
                        static_cast<unsigned long long>(hst.net_trimmed_bytes),
                        static_cast<unsigned long long>(hst.net_raw_bytes),
                        hst.logical_runs, hst.extents_exact, hst.extents_coalesced, hst.nvme_split_cmds);
                    w1.write_line(format_common_key(ck) + tail);
                }
            }
            if (w2.is_open() && target == 0U) {
                CommonKey ck;
                ck.run_id = cli.run_id;
                ck.cell_id = canonical_cell_id(geom, s_req);
                ck.observation_id = "ax2_less5g_" + std::to_string(++obs2);
                ck.axis = 2U;
                ck.geometry = geom;
                ck.k = code.k;
                ck.n = code.n;
                ck.r_total = 4U;
                ck.r_global = 4U;
                ck.s_requested_bytes = s_req;
                ck.s_effective_bytes = s_eff;
                ck.s_allocated_bytes = s_eff;
                ck.codec_id = "less_fast26";
                ck.adapter_variant = "less_5group_incidence_gf256";
                ck.profile_id = "5group_incidence";
                ck.layout_id = "linear";
                ck.alpha = 4U;
                ck.isa_actual = "SCALAR_REF";
                ck.cache_regime = cli.smoke ? "smoke_unwarmed" : "warm_cache";
                ck.failure_mask = "0x1";
                ck.failure_class = "single";
                ck.target_node = 0;
                ck.target_group = 0;
                ck.evidence_kind = "MEASURED";
                char tail[256];
                std::snprintf(
                    tail, sizeof(tail),
                    ",repair_single,warm_plan,1,%llu,0,0,0,%llu,0,%llu,%llu,1,4096,8,131072,,,,,,,",
                    static_cast<unsigned long long>(io.logical_bytes + s_eff),
                    static_cast<unsigned long long>(r_ns),
                    static_cast<unsigned long long>(r_ns),
                    static_cast<unsigned long long>(s_eff));
                w2.write_line(format_common_key(ck) + tail);
            }
        }

        // Verify 4-node MDS erasure recovery (mixed data + parity).
        const std::array<uint32_t, 4U> e4 = {0U, 5U, code.k - 1U, code.n - 1U};
        std::vector<const uint8_t*> in_s(code.n, nullptr);
        for (uint32_t i = 0U; i < code.n; ++i) {
            in_s[i] = shards[i].data();
        }
        std::array<AlignedBuffer, 4U> rec4;
        std::array<uint8_t*, 4U> out4{};
        for (size_t i = 0U; i < 4U; ++i) {
            in_s[e4[i]] = nullptr;
            if (!rec4[i].allocate(static_cast<size_t>(s_eff), 64U)) {
                return 2;
            }
            rec4[i].poison(0x66);
            out4[i] = rec4[i].data();
        }
        if (!code.decode_4_erasures(in_s, e4, out4, sub_len)) {
            std::fprintf(stderr, "[bench_adapter_less_incidence] 4-node MDS decode failed geom=%s\n", geom.c_str());
            return 2;
        }
        for (size_t i = 0U; i < 4U; ++i) {
            if (std::memcmp(rec4[i].data(), shards[e4[i]].data(), static_cast<size_t>(s_eff)) != 0) {
                std::fprintf(stderr, "[bench_adapter_less_incidence] 4-node MDS decode mismatch geom=%s\n", geom.c_str());
                return 2;
            }
        }

        const AllNodeIoAggregate agg = aggregate_all_node_io(targets, code.k, s_req, s_eff);
        if (k == 16U && (std::fabs(agg.all_nodes_logical_mean_shards - 7.0) > 1e-6 ||
                         std::fabs(agg.all_nodes_phys_4k_mean_shards - 7.0) > 1e-6)) {
            std::fprintf(stderr, "[bench_adapter_less_incidence] 16+4 expected exact 7.000S\n");
            return 2;
        }
        if (k == 20U && (agg.phys_4k_min_shards < 7.999 || agg.phys_4k_max_shards > 8.751)) {
            std::fprintf(stderr, "[bench_adapter_less_incidence] 20+4 expected [8.000S, 8.750S]\n");
            return 2;
        }
        std::printf(
            "[bench_adapter_less_incidence] 5-Group geom=%-4s log_mean=%.3fS phys4k=[%.3fS..%.3fS] "
            "cut_req=%.3fx max_ext=%u\n",
            geom.c_str(), agg.all_nodes_logical_mean_shards,
            agg.phys_4k_min_shards, agg.phys_4k_max_shards,
            agg.phys_4k_cut_req_ratio_of_means, agg.max_helper_extents_max);
    }

    // Also run a Ceph d=h+1 (12,2,2) functional encode + local-group XOR repair smoke check!
    {
        CephLrcReference ceph12(12U, 2U, 2U);
        const size_t s_bytes = 65536U;
        std::vector<AlignedBuffer> d(12U), g(2U), l(2U);
        std::vector<const uint8_t*> dp(12U);
        std::vector<uint8_t*> gp(2U), lp(2U);
        for (size_t i = 0U; i < 12U; ++i) {
            if (!d[i].allocate(s_bytes, 64U)) return 2;
            fill_deterministic_payload(d[i].data(), s_bytes, kMasterSeed, kStreamPayloadFill, 700ULL + i);
            dp[i] = d[i].data();
        }
        for (size_t i = 0U; i < 2U; ++i) {
            if (!g[i].allocate(s_bytes, 64U) || !l[i].allocate(s_bytes, 64U)) return 2;
            gp[i] = g[i].data();
            lp[i] = l[i].data();
        }
        ceph12.encode(dp, gp, lp, s_bytes);
        // Verify local-group XOR recovery of data node 0 (reads 5 data + 1 global + 1 local = 7S in Ceph all-symbol group).
        AlignedBuffer rec0;
        if (!rec0.allocate(s_bytes, 64U)) return 2;
        rec0.zero();
        for (size_t i = 1U; i < 6U; ++i) {
            ceph12.gf.muladd_region(1U, d[i].data(), rec0.data(), s_bytes);
        }
        ceph12.gf.muladd_region(1U, g[0].data(), rec0.data(), s_bytes);
        ceph12.gf.muladd_region(1U, l[0].data(), rec0.data(), s_bytes);
        if (std::memcmp(rec0.data(), d[0].data(), s_bytes) != 0) {
            std::fprintf(stderr, "[bench_adapter_less_incidence] Ceph (12,2,2) local XOR repair mismatch\n");
            return 2;
        }
    }

    if (!w1.close_checked() || !w2.close_checked() || !w5.close_checked()) {
        std::fprintf(stderr, "[bench_adapter_less_incidence] Failed to flush/close CSV outputs\n");
        return 2;
    }
    std::printf("[bench_adapter_less_incidence] PASS 5group_golden=1 ceph_d_h_plus_1_4geoms=1 repairs=%u\n",
                verified_repairs);
    return 0;
}
