#ifndef LYNX_BENCH_CEPH_LRC_HPP
#define LYNX_BENCH_CEPH_LRC_HPP

#include "lynx_bench_gf256.hpp"
#include "lynx_bench_io_metrics.hpp"
#include "lynx_bench_isal.hpp"
#include "lynx_bench_prng.hpp"
#include "lynx_bench_schema.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace lynx_bench {

// ============================================================================
// Ceph ErasureCodeLrc (plugin=isa, GF(2^8) 0x11D, d = h + 1) backed by
// 512-bit Intel ISA-L ec_init_tables + ec_encode_data + xor_gen.
// Node order:
//   [0 .. k-1]                 : data shards
//   [k .. k + h_global - 1]    : global Vandermonde parities
//   [k + h_global .. n - 1]    : local all-symbol group XOR parities
// ============================================================================
struct CephLrcIsalCode {
    uint32_t k = 0U;
    uint32_t l_local = 0U;
    uint32_t h_global = 0U;
    uint32_t n = 0U;
    uint32_t dg = 0U;
    uint32_t gg = 0U;
    const IsalEcEngine* isal = nullptr;
    Gf256Field gf;
    std::vector<uint8_t> j_mat; // h_global x k normalized extended Vandermonde (0x11D)
    std::vector<uint8_t> global_gftbls;
    // Check matrix H_ceph ((l_local + h_global) x n) in external node order [data | global | local].
    std::vector<uint8_t> h_check;

    CephLrcIsalCode(uint32_t k_in, uint32_t l_in, uint32_t h_in)
        : k(k_in),
          l_local(l_in),
          h_global(h_in),
          n(k_in + l_in + h_in),
          dg(k_in / l_in),
          gg(h_in / l_in),
          isal(&global_isal_engine()),
          gf(0x11DU) {
        // Extended Vandermonde (k + h_global) x k over GF(2^8) 0x11D (Jerasure/Ceph reed_sol_r6_coding_matrix / extended).
        if (k == 0U || h_global == 0U || h_global > UINT32_MAX - k ||
            k + h_global > SIZE_MAX / k) std::abort();
        const size_t total_ext_rows = static_cast<size_t>(k + h_global);
        std::vector<uint8_t> m_ext(total_ext_rows * k, 0U);
        for (uint32_t x = 0U; x < k + h_global - 1U; ++x) {
            uint8_t val = 1U;
            for (uint32_t c = 0U; c < k; ++c) {
                m_ext[static_cast<size_t>(x) * k + c] = val;
                val = gf.mul(val, static_cast<uint8_t>(x));
            }
        }
        m_ext.back() = 1U;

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
                    acc = static_cast<uint8_t>(
                        acc ^ gf.mul(m_ext[static_cast<size_t>(k + r) * k + u],
                                     top_inv[static_cast<size_t>(u) * k + c]));
                }
                j_mat[static_cast<size_t>(r) * k + c] = acc;
            }
        }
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
        isal->init_tables(k, h_global, j_mat.data(), global_gftbls);

        const uint32_t rows = l_local + h_global;
        h_check.assign(static_cast<size_t>(rows) * n, 0U);
        for (uint32_t g = 0U; g < l_local; ++g) {
            for (uint32_t di = 0U; di < dg; ++di) {
                const uint32_t d_node = g * dg + di;
                h_check[static_cast<size_t>(g) * n + d_node] = 1U;
                for (uint32_t r = 0U; r < h_global; ++r) {
                    h_check[static_cast<size_t>(l_local + r) * n + d_node] =
                        j_mat[static_cast<size_t>(r) * k + d_node];
                }
            }
            for (uint32_t gi = 0U; gi < gg; ++gi) {
                const uint32_t g_idx = g * gg + gi;
                const uint32_t g_node = k + g_idx;
                h_check[static_cast<size_t>(g) * n + g_node] = 1U;
                h_check[static_cast<size_t>(l_local + g_idx) * n + g_node] = 1U;
            }
            const uint32_t l_node = k + h_global + g;
            h_check[static_cast<size_t>(g) * n + l_node] = 1U;
        }
    }

    uint32_t node_group(uint32_t ext_node) const noexcept {
        if (ext_node < k) {
            return ext_node / dg;
        }
        if (ext_node < k + h_global) {
            return (ext_node - k) / gg;
        }
        return ext_node - (k + h_global);
    }

    void group_members(uint32_t g, std::vector<uint32_t>& members) const {
        members.clear();
        members.reserve(dg + gg + 1U);
        for (uint32_t di = 0U; di < dg; ++di) {
            members.push_back(g * dg + di);
        }
        for (uint32_t gi = 0U; gi < gg; ++gi) {
            members.push_back(k + g * gg + gi);
        }
        members.push_back(k + h_global + g);
    }

    void encode(
        const std::vector<const uint8_t*>& data_in,
        const std::vector<uint8_t*>& global_out,
        const std::vector<uint8_t*>& local_out,
        size_t shard_bytes) const noexcept {
        isal->encode_matrix(
            shard_bytes,
            k,
            h_global,
            j_mat.data(),
            global_gftbls.data(),
            data_in.data(),
            global_out.data());

        const uint8_t* grp_srcs[IsalEcEngine::kMaxStackInputs];
        for (uint32_t g = 0U; g < l_local; ++g) {
            uint32_t cnt = 0U;
            for (uint32_t di = 0U; di < dg; ++di) {
                grp_srcs[cnt++] = data_in[g * dg + di];
            }
            for (uint32_t gi = 0U; gi < gg; ++gi) {
                grp_srcs[cnt++] = global_out[g * gg + gi];
            }
            isal->xor_regions(shard_bytes, cnt, grp_srcs, local_out[g]);
        }
    }

    TargetRepairIoSummary plan_single_repair_io(
        uint32_t ext_target,
        uint64_t shard_bytes,
        uint32_t sector_bytes = 4096U,
        uint64_t base_offset_bytes = 0ULL,
        uint64_t max_gap_bytes = 0ULL,
        uint64_t max_transfer_bytes = 131072ULL) const {
        TargetRepairIoSummary summary{};
        summary.target_node = ext_target;
        summary.is_parity = (ext_target >= k);
        const uint32_t g_star = node_group(ext_target);
        std::vector<uint32_t> members;
        group_members(g_star, members);
        const std::vector<ByteInterval> full_iv = {ByteInterval{0ULL, shard_bytes}};
        for (uint32_t h : members) {
            if (h == ext_target) {
                continue;
            }
            const HelperIoStats hst = compute_helper_io_stats(
                h, full_iv, sector_bytes, base_offset_bytes, max_gap_bytes, max_transfer_bytes);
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

    bool repair_single_local(
        uint32_t ext_target,
        const std::vector<const uint8_t*>& helper_shards,
        uint8_t* out_shard,
        size_t shard_bytes) const noexcept {
        if (ext_target >= n || helper_shards.size() != n || helper_shards[ext_target] != nullptr) {
            return false;
        }
        const uint32_t g_star = node_group(ext_target);
        const uint8_t* grp_srcs[IsalEcEngine::kMaxStackInputs];
        uint32_t cnt = 0U;
        for (uint32_t di = 0U; di < dg; ++di) {
            const uint32_t node = g_star * dg + di;
            if (node != ext_target) {
                if (helper_shards[node] == nullptr) {
                    return false;
                }
                grp_srcs[cnt++] = helper_shards[node];
            }
        }
        for (uint32_t gi = 0U; gi < gg; ++gi) {
            const uint32_t node = k + g_star * gg + gi;
            if (node != ext_target) {
                if (helper_shards[node] == nullptr) {
                    return false;
                }
                grp_srcs[cnt++] = helper_shards[node];
            }
        }
        const uint32_t l_node = k + h_global + g_star;
        if (l_node != ext_target) {
            if (helper_shards[l_node] == nullptr) {
                return false;
            }
            grp_srcs[cnt++] = helper_shards[l_node];
        }
        isal->xor_regions(shard_bytes, cnt, grp_srcs, out_shard);
        return true;
    }

    // Arbitrary recoverable multi-erasure decode using H_ceph over GF(2^8)(0x11D) + 512-bit ISA-L.
    bool decode_erasures(
        const std::vector<const uint8_t*>& in_shards,
        const std::vector<uint32_t>& erased_ext,
        const std::vector<uint8_t*>& out_shards,
        size_t shard_bytes) const {
        const size_t e_cnt = erased_ext.size();
        const uint32_t total_rows = l_local + h_global;
        if (e_cnt == 0U || e_cnt > total_rows || in_shards.size() != n || out_shards.size() != e_cnt) {
            return false;
        }
        std::vector<uint8_t> is_erased(n, 0U);
        for (uint32_t en : erased_ext) {
            if (en >= n || is_erased[en] != 0U) {
                return false;
            }
            is_erased[en] = 1U;
        }
        std::vector<uint32_t> surv_nodes;
        surv_nodes.reserve(n - e_cnt);
        for (uint32_t i = 0U; i < n; ++i) {
            if (is_erased[i] == 0U) {
                if (in_shards[i] == nullptr) {
                    return false;
                }
                surv_nodes.push_back(i);
            }
        }

        // Find e_cnt linearly independent rows of H_ceph[:, erased_ext].
        std::vector<uint32_t> sel_rows;
        sel_rows.reserve(e_cnt);
        std::vector<uint8_t> sub_e;
        for (uint32_t r = 0U; r < total_rows && sel_rows.size() < e_cnt; ++r) {
            std::vector<uint8_t> trial = sub_e;
            for (size_t c = 0U; c < e_cnt; ++c) {
                trial.push_back(h_check[static_cast<size_t>(r) * n + erased_ext[c]]);
            }
            const size_t cand_rows = sel_rows.size() + 1U;
            if (gf.matrix_rank(trial, cand_rows, e_cnt) == cand_rows) {
                sub_e = std::move(trial);
                sel_rows.push_back(r);
            }
        }
        if (sel_rows.size() != e_cnt) {
            return false;
        }
        std::vector<uint8_t> he_inv;
        if (!gf.invert_matrix(sub_e, e_cnt, he_inv)) {
            return false;
        }

        const uint32_t s_cnt = static_cast<uint32_t>(surv_nodes.size());
        std::vector<uint8_t> dec_mat(e_cnt * s_cnt, 0U);
        for (size_t ri = 0U; ri < e_cnt; ++ri) {
            for (uint32_t si = 0U; si < s_cnt; ++si) {
                uint8_t acc = 0U;
                for (size_t u = 0U; u < e_cnt; ++u) {
                    const uint8_t h_us = h_check[static_cast<size_t>(sel_rows[u]) * n + surv_nodes[si]];
                    acc = static_cast<uint8_t>(acc ^ gf.mul(he_inv[ri * e_cnt + u], h_us));
                }
                dec_mat[ri * s_cnt + si] = acc;
            }
        }
        std::vector<uint8_t> dec_tbls;
        isal->init_tables(s_cnt, static_cast<uint32_t>(e_cnt), dec_mat.data(), dec_tbls);

        std::vector<const uint8_t*> s_ptrs(s_cnt);
        for (uint32_t si = 0U; si < s_cnt; ++si) {
            s_ptrs[si] = in_shards[surv_nodes[si]];
        }
        isal->encode_matrix(
            shard_bytes,
            s_cnt,
            static_cast<uint32_t>(e_cnt),
            dec_mat.data(),
            dec_tbls.data(),
            s_ptrs.data(),
            out_shards.data());
        return true;
    }

    // Verify exact d = h + 1 failure count by enumerating all C(n, h+1) erasure patterns.
    uint32_t count_unrecoverable_h_plus_1() const {
        const size_t rows = static_cast<size_t>(l_local + h_global);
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
            cols[idx][g] = 1U;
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
                            sub[r * w + c] = static_cast<uint8_t>(sub[r * w + c] ^ gf.mul(factor, sub[rank * w + c]));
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

inline bool verify_ceph_d_h_plus_1_reference() {
    struct RefSpec {
        const char* geom;
        uint32_t k;
        uint32_t l;
        uint32_t h;
        std::vector<uint8_t> exp_last_col;
        uint32_t exp_lost;
    };
    const std::vector<RefSpec> specs = {
        {"(12,2,2)", 12U, 2U, 2U, {1U, 179U}, 55U},
        {"(16,2,4)", 16U, 2U, 4U, {1U, 109U, 94U, 189U}, 213U},
        {"(32,4,4)", 32U, 4U, 4U, {1U, 55U, 78U, 209U}, 375U},
        {"(64,8,8)", 64U, 8U, 8U, {1U, 26U, 247U, 95U, 232U, 202U, 123U, 231U}, 3390U}
    };
    for (const auto& sp : specs) {
        CephLrcIsalCode ref(sp.k, sp.l, sp.h);
        for (uint32_t r = 0U; r < sp.h; ++r) {
            const uint8_t got = ref.j_mat[static_cast<size_t>(r) * sp.k + (sp.k - 1U)];
            if (got != sp.exp_last_col[r]) {
                std::fprintf(stderr, "[ceph_lrc] Ceph %s last_col[%u] got %u exp %u\n",
                             sp.geom, r, got, sp.exp_last_col[r]);
                return false;
            }
        }
        if (ref.n <= 40U) {
            const uint32_t lost = ref.count_unrecoverable_h_plus_1();
            if (lost != sp.exp_lost) {
                std::fprintf(stderr, "[ceph_lrc] Ceph %s d=h+1 lost got %u exp %u\n",
                             sp.geom, lost, sp.exp_lost);
                return false;
            }
        }
    }
    return true;
}

inline bool run_ceph_lrc_isal_suite(
    bool smoke,
    const std::string& run_id,
    CsvFileWriter& w1,
    CsvFileWriter& w2,
    CsvFileWriter& w5,
    uint64_t& obs1,
    uint64_t& obs2,
    uint64_t& obs5,
    uint32_t& verified_repairs,
    const char* log_tag) {
    struct GeomSpec {
        const char* name;
        uint32_t k;
        uint32_t l;
        uint32_t h;
    };
    const std::array<GeomSpec, 3U> geoms = {{
        {"(12,2,2)", 12U, 2U, 2U},
        {"(16,2,4)", 16U, 2U, 4U},
        {"(32,4,4)", 32U, 4U, 4U}
    }};
    const std::vector<uint64_t> s_tiers = smoke
        ? std::vector<uint64_t>{262144ULL}
        : std::vector<uint64_t>{65536ULL, 262144ULL, 1048576ULL, 4194304ULL};

    const IsalEcEngine& isal = global_isal_engine();

    for (const auto& gs : geoms) {
        CephLrcIsalCode code(gs.k, gs.l, gs.h);
        for (uint64_t s_req : s_tiers) {
            const uint64_t s_eff = align_shard_up(s_req, 64ULL);
            const size_t s_bytes = static_cast<size_t>(s_eff);

            std::vector<AlignedBuffer> shards(code.n);
            for (uint32_t i = 0U; i < code.n; ++i) {
                if (!shards[i].allocate(s_bytes, 64U)) {
                    return false;
                }
                if (i < code.k) {
                    fill_deterministic_payload(
                        shards[i].data(), s_bytes, kMasterSeed, kStreamPayloadFill,
                        (static_cast<uint64_t>(gs.k) << 14U) ^ (static_cast<uint64_t>(gs.h) << 8U) ^ i);
                } else {
                    shards[i].poison(0xC7);
                }
            }

            std::vector<const uint8_t*> d_ptrs(code.k);
            std::vector<uint8_t*> g_ptrs(code.h_global);
            std::vector<uint8_t*> l_ptrs(code.l_local);
            for (uint32_t i = 0U; i < code.k; ++i) {
                d_ptrs[i] = shards[i].data();
            }
            for (uint32_t i = 0U; i < code.h_global; ++i) {
                g_ptrs[i] = shards[code.k + i].data();
            }
            for (uint32_t i = 0U; i < code.l_local; ++i) {
                l_ptrs[i] = shards[code.k + code.h_global + i].data();
            }

            const size_t enc_reps = smoke ? 1U : 7U;
            if (!smoke) {
                code.encode(d_ptrs, g_ptrs, l_ptrs, s_bytes);
            }
            std::vector<uint64_t> enc_samples;
            enc_samples.reserve(enc_reps);
            for (size_t rep = 0U; rep < enc_reps; ++rep) {
                const uint64_t t0 = steady_now_ns();
                code.encode(d_ptrs, g_ptrs, l_ptrs, s_bytes);
                enc_samples.push_back(steady_now_ns() - t0);
            }
            std::sort(enc_samples.begin(), enc_samples.end());
            const uint64_t enc_ns = enc_samples[enc_samples.size() / 2U];

            if (w5.is_open()) {
                const std::string kat_hex = sha256_hex_prefix_16(shards[code.k].data(), s_bytes);
                CommonKey ck;
                ck.run_id = run_id;
                ck.cell_id = canonical_cell_id(gs.name, s_req);
                ck.observation_id = "ax5_cephlrc_" + std::to_string(++obs5);
                ck.axis = 5U;
                ck.geometry = gs.name;
                ck.k = code.k;
                ck.n = code.n;
                ck.r_total = code.l_local + code.h_global;
                ck.r_global = code.h_global;
                ck.l_local = static_cast<int32_t>(code.l_local);
                ck.s_requested_bytes = s_req;
                ck.s_effective_bytes = s_eff;
                ck.s_allocated_bytes = s_eff;
                ck.codec_id = "ceph_lrc";
                ck.adapter_variant = "ceph_lrc_d_h_plus_1_0x11d";
                ck.profile_id = "ceph_lrc_isa";
                ck.layout_id = "linear";
                ck.field_id = "GF256_0x11D";
                ck.field_bits = 8U;
                ck.alpha = 1U;
                ck.isa_requested = "AUTO";
                ck.isa_actual = isal.schema_isa_actual();
                ck.threads = 1U;
                ck.cache_regime = smoke ? "smoke_unwarmed" : "warm_cache";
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

            std::vector<TargetRepairIoSummary> targets;
            targets.reserve(code.n);
            AlignedBuffer rec;
            if (!rec.allocate(s_bytes, 64U)) {
                return false;
            }

            uint64_t target0_ns = 0ULL;
            for (uint32_t target = 0U; target < code.n; ++target) {
                const TargetRepairIoSummary io = code.plan_single_repair_io(target, s_eff, 4096U, 0ULL, 0ULL, 131072ULL);
                targets.push_back(io);

                // Strictly bind ONLY local group helpers (all other nodes nullptr).
                std::vector<const uint8_t*> helper_ptrs(code.n, nullptr);
                std::vector<uint32_t> members;
                code.group_members(code.node_group(target), members);
                for (uint32_t m : members) {
                    if (m != target) {
                        helper_ptrs[m] = shards[m].data();
                    }
                }

                rec.poison(0xD5);
                const size_t rep_cnt = (!smoke && target == 0U) ? 7U : 1U;
                if (!smoke && target == 0U) {
                    if (!code.repair_single_local(target, helper_ptrs, rec.data(), s_bytes)) {
                        return false;
                    }
                }
                std::vector<uint64_t> rep_samples;
                rep_samples.reserve(rep_cnt);
                for (size_t rep = 0U; rep < rep_cnt; ++rep) {
                    const uint64_t r0 = steady_now_ns();
                    if (!code.repair_single_local(target, helper_ptrs, rec.data(), s_bytes)) {
                        return false;
                    }
                    rep_samples.push_back(steady_now_ns() - r0);
                }
                std::sort(rep_samples.begin(), rep_samples.end());
                const uint64_t r_ns = rep_samples[rep_samples.size() / 2U];
                if (target == 0U) {
                    target0_ns = r_ns;
                }
                if (std::memcmp(rec.data(), shards[target].data(), s_bytes) != 0) {
                    std::fprintf(stderr, "[%s] Ceph LRC local repair mismatch geom=%s target=%u\n",
                                 log_tag, gs.name, target);
                    return false;
                }
                ++verified_repairs;

                if (w1.is_open()) {
                    const int32_t g_star = static_cast<int32_t>(code.node_group(target));
                    const std::string fmask = single_node_failure_mask(target);
                    for (const auto& hst : io.helpers) {
                        CommonKey ck;
                        ck.run_id = run_id;
                        ck.cell_id = canonical_cell_id(gs.name, s_req);
                        ck.observation_id = "ax1_cephlrc_" + std::to_string(++obs1);
                        ck.axis = 1U;
                        ck.geometry = gs.name;
                        ck.k = code.k;
                        ck.n = code.n;
                        ck.r_total = code.l_local + code.h_global;
                        ck.r_global = code.h_global;
                        ck.l_local = static_cast<int32_t>(code.l_local);
                        ck.s_requested_bytes = s_req;
                        ck.s_effective_bytes = s_eff;
                        ck.s_allocated_bytes = s_eff;
                        ck.codec_id = "ceph_lrc";
                        ck.adapter_variant = "ceph_lrc_d_h_plus_1_0x11d";
                        ck.profile_id = "ceph_lrc_isa";
                        ck.layout_id = "linear";
                        ck.field_id = "GF256_0x11D";
                        ck.field_bits = 8U;
                        ck.alpha = 1U;
                        ck.isa_requested = "AUTO";
                        ck.isa_actual = isal.schema_isa_actual();
                        ck.threads = 1U;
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
                    const std::string meas_id = "ax2_cephlrc_" + std::to_string(++obs2);
                    CommonKey ck;
                    ck.run_id = run_id;
                    ck.cell_id = canonical_cell_id(gs.name, s_req);
                    ck.observation_id = meas_id;
                    ck.axis = 2U;
                    ck.geometry = gs.name;
                    ck.k = code.k;
                    ck.n = code.n;
                    ck.r_total = code.l_local + code.h_global;
                    ck.r_global = code.h_global;
                    ck.l_local = static_cast<int32_t>(code.l_local);
                    ck.s_requested_bytes = s_req;
                    ck.s_effective_bytes = s_eff;
                    ck.s_allocated_bytes = s_eff;
                    ck.codec_id = "ceph_lrc";
                    ck.adapter_variant = "ceph_lrc_d_h_plus_1_0x11d";
                    ck.profile_id = "ceph_lrc_isa";
                    ck.layout_id = "linear";
                    ck.field_id = "GF256_0x11D";
                    ck.field_bits = 8U;
                    ck.alpha = 1U;
                    ck.isa_requested = "AUTO";
                    ck.isa_actual = isal.schema_isa_actual();
                    ck.threads = 1U;
                    ck.cache_regime = smoke ? "smoke_unwarmed" : "warm_cache";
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

                    DeviceNetModelParams mp{};
                    mp.model_id = "nvme_gen4_25g_star";
                    const ModeledWalltimeUs mw = evaluate_rebuild_model(
                        io, mp, s_eff, 1U, 0.0, static_cast<double>(r_ns) * 1e-3, 0.0, 8U);
                    CommonKey ck_d = ck;
                    ck_d.observation_id = "ax2_cephlrc_" + std::to_string(++obs2);
                    ck_d.evidence_kind = "DERIVED";
                    ck_d.cpu_obs_table = "axis2_rebuild_walltime_obs.csv";
                    ck_d.cpu_obs_id = meas_id;
                    ck_d.model_id = mp.model_id;
                    char tail_d[320];
                    std::snprintf(
                        tail_d, sizeof(tail_d),
                        ",repair_single,warm_plan,1,%llu,0,0,0,%llu,0,%llu,%llu,1,4096,8,131072,%.3f,%.3f,%.3f,%.3f,%llu,%.3f,",
                        static_cast<unsigned long long>(io.logical_bytes + s_eff),
                        static_cast<unsigned long long>(r_ns),
                        static_cast<unsigned long long>(r_ns),
                        static_cast<unsigned long long>(s_eff),
                        mw.disk_us, mw.net_star_us, mw.wall_serial_us, mw.wall_pipe_us,
                        static_cast<unsigned long long>(mw.ppr_state_bytes), mw.wall_ppr_us);
                    w2.write_line(format_common_key(ck_d) + tail_d);
                }
            }

            // Also verify multi-failure global decode via 512-bit ISA-L (h_global erasures in group 0).
            std::vector<uint32_t> erased;
            for (uint32_t ei = 0U; ei < code.h_global; ++ei) {
                erased.push_back(ei);
            }
            std::vector<const uint8_t*> in_s(code.n, nullptr);
            for (uint32_t i = 0U; i < code.n; ++i) {
                in_s[i] = shards[i].data();
            }
            std::vector<AlignedBuffer> rec_multi(erased.size());
            std::vector<uint8_t*> out_multi(erased.size(), nullptr);
            for (size_t idx = 0U; idx < erased.size(); ++idx) {
                in_s[erased[idx]] = nullptr;
                if (!rec_multi[idx].allocate(s_bytes, 64U)) {
                    return false;
                }
                rec_multi[idx].poison(0x6E);
                out_multi[idx] = rec_multi[idx].data();
            }
            if (!code.decode_erasures(in_s, erased, out_multi, s_bytes)) {
                std::fprintf(stderr, "[%s] Ceph LRC multi-erasure decode failed geom=%s\n", log_tag, gs.name);
                return false;
            }
            for (size_t idx = 0U; idx < erased.size(); ++idx) {
                if (std::memcmp(rec_multi[idx].data(), shards[erased[idx]].data(), s_bytes) != 0) {
                    std::fprintf(stderr, "[%s] Ceph LRC multi-erasure mismatch geom=%s idx=%zu\n",
                                 log_tag, gs.name, idx);
                    return false;
                }
            }

            const AllNodeIoAggregate agg = aggregate_all_node_io(targets, code.k, s_req, s_eff);
            /* Console denominators: encode uses user payload (k * s_req); 1-node repair uses s_eff (== s_req when aligned). */
            const double enc_gbs = (static_cast<double>(code.k) * static_cast<double>(s_req)) /
                                   static_cast<double>(std::max<uint64_t>(enc_ns, 1ULL));
            const double rep_gbs = static_cast<double>(s_eff) /
                                   static_cast<double>(std::max<uint64_t>(target0_ns, 1ULL));
            if (s_eff == 262144ULL) {
                std::printf(
                    "[%s] Ceph-LRC geom=%-8s isa=%-16s log_mean=%.3fS enc=%.2f GB/s rep_local=%.2f GB/s\n",
                    log_tag, gs.name, isal.active_tier_label(),
                    agg.all_nodes_logical_mean_shards, enc_gbs, rep_gbs);
            }
        }
    }
    return true;
}

} // namespace lynx_bench

#endif // LYNX_BENCH_CEPH_LRC_HPP
