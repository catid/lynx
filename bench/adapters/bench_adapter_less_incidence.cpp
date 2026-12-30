#include "lynx_bench_ceph_lrc.hpp"
#include "lynx_bench_gf256.hpp"
#include "lynx_bench_io_metrics.hpp"
#include "lynx_bench_isal.hpp"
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
// Part 1: 5-Group GF(2^8) LESS-Incidence Baseline (0x11D via exact isomorphism
// phi: GF(2^8)(0x11B) -> GF(2^8)(0x11D), alpha = 4, n <= 25) backed by 512-bit
// Intel ISA-L ec_init_tables + ec_encode_data.
// Certified 12,650 / 12,650 MDS minors on 21+4 mother code; 1 extent/helper;
// 7.000S on 16+4 (all 20 nodes) and 8.000S-8.750S on 20+4 (all 24 nodes).
// ============================================================================
struct Less5GroupIncidenceCode {
    static constexpr uint32_t kAlpha = 4U;
    static constexpr uint32_t kR = 4U;
    static constexpr uint32_t kMotherN = 25U;

    struct RepairPlan {
        std::vector<std::pair<uint32_t, uint32_t>> helper_coords; // (ext_h, sub_s)
        std::vector<uint8_t> mat;                                 // 4 x M_h over 0x11D
        std::vector<uint8_t> gftbls;                              // 32 * M_h * 4
    };

    uint32_t k = 16U;
    uint32_t n = 20U;
    const IsalEcEngine* isal = nullptr;
    Gf256Isomorphism11BTo11D iso;
    Gf256Field gf;

    // 25 mother nodes x alpha subpackets -> (alpha * r) parity check rows over 0x11D.
    std::array<std::array<std::array<uint8_t, kAlpha * kR>, kAlpha>, kMotherN> cols_5g{};
    std::vector<uint32_t> active_nodes; // length n (first k are data, last 4 are parity)
    std::vector<uint8_t> g_sys;         // (alpha*r) x (alpha*k) systematic parity generator matrix
    std::vector<uint8_t> encode_gftbls; // 32 * (4*k) * 16 precomputed ISA-L tables
    std::vector<RepairPlan> repair_plans;

    explicit Less5GroupIncidenceCode(uint32_t k_in)
        : k(k_in), n(k_in + kR), isal(&global_isal_engine()), iso(), gf(0x11DU) {
        static constexpr uint8_t kCTbl11B[5][5] = {
            {223U, 5U, 176U, 240U, 154U},
            {13U, 30U, 22U, 23U, 18U},
            {179U, 188U, 218U, 166U, 115U},
            {144U, 53U, 195U, 131U, 229U},
            {220U, 90U, 119U, 12U, 253U}
        };
        static constexpr uint32_t kInv5[5] = {0U, 1U, 3U, 2U, 4U};

        // Map kCTbl from GF(2^8)(0x11B) to isomorphic GF(2^8)(0x11D) once at plan init.
        uint8_t c_tbl_11d[5][5]{};
        for (uint32_t r_i = 0U; r_i < 5U; ++r_i) {
            for (uint32_t c_i = 0U; c_i < 5U; ++c_i) {
                c_tbl_11d[r_i][c_i] = iso.to_11d[kCTbl11B[r_i][c_i]];
            }
        }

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
                    h_vec[j] = c_tbl_11d[r_idx][col_idx];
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

        // Build systematic generator G_sys = H_P^{-1} * H_D (16 x 4*k) over 0x11D.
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
        if (!gf.invert_matrix(hp, 16U, hp_inv)) {
            std::fprintf(stderr, "[bench_adapter_less_incidence] FATAL: parity block singular!\n");
            std::abort();
        }
        const uint32_t k_sub = 4U * k;
        g_sys.assign(16U * k_sub, 0U);
        for (uint32_t r = 0U; r < 16U; ++r) {
            for (uint32_t di = 0U; di < k; ++di) {
                const uint32_t dm = active_nodes[di];
                for (uint32_t s = 0U; s < 4U; ++s) {
                    uint8_t acc = 0U;
                    for (uint32_t u = 0U; u < 16U; ++u) {
                        acc = static_cast<uint8_t>(acc ^ gf.mul(hp_inv[r * 16U + u], cols_5g[dm][s][u]));
                    }
                    g_sys[r * k_sub + (di * 4U + s)] = acc;
                }
            }
        }
        isal->init_tables(k_sub, 16U, g_sys.data(), encode_gftbls);

        // Precompute per-target single-node partial repair 4 x M_h tables over 0x11D.
        repair_plans.resize(n);
        std::vector<uint32_t> subs;
        for (uint32_t target = 0U; target < n; ++target) {
            RepairPlan& rp = repair_plans[target];
            const uint32_t m_target = active_nodes[target];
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
                std::fprintf(stderr, "[bench_adapter_less_incidence] FATAL: target %u vertex block singular!\n", target);
                std::abort();
            }

            std::vector<std::array<uint8_t, 4U>> h_vecs;
            for (uint32_t h = 0U; h < n; ++h) {
                if (h == target) {
                    continue;
                }
                helper_needed_subpackets(target, h, subs);
                for (uint32_t s : subs) {
                    rp.helper_coords.emplace_back(h, s);
                    h_vecs.push_back(vertex_check_vec(active_nodes[h], s, g_star));
                }
            }
            const uint32_t m_cnt = static_cast<uint32_t>(rp.helper_coords.size());
            rp.mat.assign(4U * m_cnt, 0U);
            for (uint32_t out_s = 0U; out_s < 4U; ++out_s) {
                for (uint32_t col = 0U; col < m_cnt; ++col) {
                    uint8_t acc = 0U;
                    for (uint32_t r = 0U; r < 4U; ++r) {
                        acc = static_cast<uint8_t>(acc ^ gf.mul(t_inv[out_s * 4U + r], h_vecs[col][r]));
                    }
                    rp.mat[out_s * m_cnt + col] = acc;
                }
            }
            isal->init_tables(m_cnt, 4U, rp.mat.data(), rp.gftbls);
        }
    }

    // Systematic encode via single 512-bit Intel ISA-L ec_encode_data call (16 output subpackets).
    void encode(
        const std::vector<const uint8_t*>& data_in,
        const std::vector<uint8_t*>& parity_out,
        size_t sub_len) const noexcept {
        const uint32_t k_sub = 4U * k;
        const uint8_t* srcs[IsalEcEngine::kMaxStackInputs];
        uint8_t* dsts[16];
        for (uint32_t di = 0U; di < k; ++di) {
            for (uint32_t ds = 0U; ds < 4U; ++ds) {
                srcs[di * 4U + ds] = data_in[di] + static_cast<size_t>(ds) * sub_len;
            }
        }
        for (uint32_t pi = 0U; pi < 4U; ++pi) {
            for (uint32_t ps = 0U; ps < 4U; ++ps) {
                dsts[pi * 4U + ps] = parity_out[pi] + static_cast<size_t>(ps) * sub_len;
            }
        }
        isal->encode_matrix(sub_len, k_sub, 16U, g_sys.data(), encode_gftbls.data(), srcs, dsts);
    }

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

    // Strict nullptr-enforced single-node partial repair via single 512-bit ISA-L ec_encode_data pass!
    bool repair_single_from_slices(
        uint32_t ext_target,
        const std::vector<std::array<const uint8_t*, 4U>>& helper_slices,
        uint8_t* out_shard,
        size_t sub_len) const noexcept {
        if (ext_target >= n || helper_slices.size() != n) {
            return false;
        }
        for (uint32_t s = 0U; s < 4U; ++s) {
            if (helper_slices[ext_target][s] != nullptr) {
                return false;
            }
        }
        const RepairPlan& rp = repair_plans[ext_target];
        const uint32_t m_cnt = static_cast<uint32_t>(rp.helper_coords.size());
        const uint8_t* srcs[IsalEcEngine::kMaxStackInputs];
        for (uint32_t col = 0U; col < m_cnt; ++col) {
            const auto [h, s] = rp.helper_coords[col];
            const uint8_t* ptr = helper_slices[h][s];
            if (ptr == nullptr) {
                return false;
            }
            srcs[col] = ptr;
        }
        // Verify unrequested subpackets on off-group helpers are strictly nullptr.
        const uint32_t g_star = active_nodes[ext_target] % 5U;
        for (uint32_t h = 0U; h < n; ++h) {
            if (h == ext_target) {
                continue;
            }
            const uint32_t g_h = active_nodes[h] % 5U;
            if (g_h != g_star) {
                const uint32_t s_need = (g_star < 4U) ? g_star : g_h;
                for (uint32_t s = 0U; s < 4U; ++s) {
                    if (s != s_need && helper_slices[h][s] != nullptr) {
                        return false;
                    }
                }
            }
        }
        uint8_t* dsts[4] = {
            out_shard,
            out_shard + sub_len,
            out_shard + 2U * sub_len,
            out_shard + 3U * sub_len
        };
        isal->encode_matrix(sub_len, m_cnt, 4U, rp.mat.data(), rp.gftbls.data(), srcs, dsts);
        return true;
    }

    // Full MDS 4-node erasure decode over the 16 x 16 submatrix H_E via 512-bit ISA-L.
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

        const uint8_t* srcs[IsalEcEngine::kMaxStackInputs];
        uint32_t s_cnt = 0U;
        std::vector<uint32_t> surv_m;
        surv_m.reserve(n - 4U);
        for (uint32_t h = 0U; h < n; ++h) {
            if (in_shards[h] == nullptr) {
                continue;
            }
            surv_m.push_back(active_nodes[h]);
            for (uint32_t s = 0U; s < 4U; ++s) {
                srcs[s_cnt++] = in_shards[h] + static_cast<size_t>(s) * sub_len;
            }
        }

        std::vector<uint8_t> dec_mat(16U * s_cnt, 0U);
        for (uint32_t row = 0U; row < 16U; ++row) {
            uint32_t col = 0U;
            for (uint32_t mh : surv_m) {
                for (uint32_t s = 0U; s < 4U; ++s) {
                    uint8_t acc = 0U;
                    for (uint32_t u = 0U; u < 16U; ++u) {
                        acc = static_cast<uint8_t>(acc ^ gf.mul(he_inv[row * 16U + u], cols_5g[mh][s][u]));
                    }
                    dec_mat[row * s_cnt + col] = acc;
                    ++col;
                }
            }
        }
        std::vector<uint8_t> dec_tbls;
        isal->init_tables(s_cnt, 16U, dec_mat.data(), dec_tbls);

        uint8_t* dsts[16];
        for (uint32_t ei = 0U; ei < 4U; ++ei) {
            for (uint32_t s = 0U; s < 4U; ++s) {
                dsts[ei * 4U + s] = out_shards[ei] + static_cast<size_t>(s) * sub_len;
            }
        }
        isal->encode_matrix(sub_len, s_cnt, 16U, dec_mat.data(), dec_tbls.data(), srcs, dsts);
        return true;
    }
};

bool verify_less_5group_golden() {
    Less5GroupIncidenceCode c20(20U);
    if (!c20.iso.verify_homomorphism()) {
        std::fprintf(stderr, "[bench_adapter_less_incidence] GF(2^8) 0x11B->0x11D isomorphism check failed!\n");
        return false;
    }

    // Impulse X[0, 0] = 1 -> under phi(1) == 1, parity nodes [4, 9, 14, 19] equal
    // phi([0x90, 0xAC, 0xD0, 0xD6]) == [0xEE, 0xC6, 0xBB, 0xBD] in GF(2^8)(0x11D).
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

    const std::array<std::array<uint8_t, 4U>, 4U> gold_11d = {{
        {0xEEU, 0x00U, 0x00U, 0x00U},
        {0xC6U, 0x00U, 0x00U, 0x00U},
        {0xBBU, 0x00U, 0x00U, 0x00U},
        {0xBDU, 0x00U, 0x00U, 0x00U}
    }};
    const std::array<uint8_t, 4U> gold_11b = {0x90U, 0xACU, 0xD0U, 0xD6U};
    for (size_t i = 0U; i < 4U; ++i) {
        if (p[i] != gold_11d[i] || c20.iso.to_11b[p[i][0]] != gold_11b[i]) {
            std::fprintf(stderr, "[bench_adapter_less_incidence] 5-group golden mismatch at p[%zu]: got 0x%02x\n",
                         i, p[i][0]);
            return false;
        }
    }
    return true;
}

struct CliArgs {
    bool smoke = false;
    bool allow_scalar = false;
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
        } else if (a == "--allow-scalar") {
            cli.allow_scalar = true;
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
            std::printf("Usage: %s [--smoke] [--allow-scalar] [--run-id ID] [--out-axis1 CSV] [--out-axis2 CSV] [--out-axis5 CSV] [--pin-cpu N]\n",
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

    const IsalEcEngine& isal = global_isal_engine();
    if (!isal.verify_self_test(cli.allow_scalar)) {
        std::fprintf(stderr, "[bench_adapter_less_incidence] ISA-L self-test failed!\n");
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

        const size_t enc_reps = cli.smoke ? 1U : 7U;
        if (!cli.smoke) {
            code.encode(d_ptrs, p_ptrs, sub_len);
        }
        std::vector<uint64_t> enc_samples;
        enc_samples.reserve(enc_reps);
        for (size_t rep = 0U; rep < enc_reps; ++rep) {
            const uint64_t e0 = steady_now_ns();
            code.encode(d_ptrs, p_ptrs, sub_len);
            enc_samples.push_back(steady_now_ns() - e0);
        }
        std::sort(enc_samples.begin(), enc_samples.end());
        const uint64_t enc_ns = enc_samples[enc_samples.size() / 2U];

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
            ck.field_id = "GF256_0x11D";
            ck.field_bits = 8U;
            ck.alpha = 4U;
            ck.isa_actual = isal.schema_isa_actual();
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
            const size_t rep_cnt = (!cli.smoke && target == 0U) ? 7U : 1U;
            if (!cli.smoke && target == 0U) {
                if (!code.repair_single_from_slices(target, slices, rec.data(), sub_len)) {
                    return 2;
                }
            }
            std::vector<uint64_t> rep_samples;
            rep_samples.reserve(rep_cnt);
            for (size_t rep = 0U; rep < rep_cnt; ++rep) {
                const uint64_t r0 = steady_now_ns();
                const bool ok = code.repair_single_from_slices(target, slices, rec.data(), sub_len);
                rep_samples.push_back(steady_now_ns() - r0);
                if (!ok) {
                    std::fprintf(stderr, "[bench_adapter_less_incidence] repair FAILED geom=%s target=%u\n",
                                 geom.c_str(), target);
                    return 2;
                }
            }
            std::sort(rep_samples.begin(), rep_samples.end());
            const uint64_t r_ns = rep_samples[rep_samples.size() / 2U];
            if (std::memcmp(rec.data(), shards[target].data(), static_cast<size_t>(s_eff)) != 0) {
                std::fprintf(stderr, "[bench_adapter_less_incidence] repair mismatch geom=%s target=%u\n",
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
                    ck.field_id = "GF256_0x11D";
                    ck.field_bits = 8U;
                    ck.alpha = 4U;
                    ck.isa_actual = isal.schema_isa_actual();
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
                const std::string meas_id = "ax2_less5g_" + std::to_string(++obs2);
                CommonKey ck;
                ck.run_id = cli.run_id;
                ck.cell_id = canonical_cell_id(geom, s_req);
                ck.observation_id = meas_id;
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
                ck.field_id = "GF256_0x11D";
                ck.field_bits = 8U;
                ck.alpha = 4U;
                ck.isa_actual = isal.schema_isa_actual();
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

                DeviceNetModelParams mp{};
                mp.model_id = "nvme_gen4_25g_star";
                const ModeledWalltimeUs mw = evaluate_rebuild_model(
                    io, mp, s_eff, 1U, 0.0, static_cast<double>(r_ns) * 1e-3, 0.0, 8U);
                CommonKey ck_d = ck;
                ck_d.observation_id = "ax2_less5g_" + std::to_string(++obs2);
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
            "[bench_adapter_less_incidence] 5-Group geom=%-4s isa=%-16s log_mean=%.3fS phys4k=[%.3fS..%.3fS] "
            "cut_req=%.3fx max_ext=%u\n",
            geom.c_str(), isal.active_tier_label(), agg.all_nodes_logical_mean_shards,
            agg.phys_4k_min_shards, agg.phys_4k_max_shards,
            agg.phys_4k_cut_req_ratio_of_means, agg.max_helper_extents_max);
    }

    // Part 2: Ceph ErasureCodeLrc (plugin=isa, 0x11D, d = h + 1) across (12,2,2), (16,2,4), (32,4,4).
    if (!run_ceph_lrc_isal_suite(
            cli.smoke, cli.run_id, w1, w2, w5, obs1, obs2, obs5, verified_repairs, "bench_adapter_less_incidence")) {
        return 2;
    }

    if (!w1.close_checked() || !w2.close_checked() || !w5.close_checked()) {
        std::fprintf(stderr, "[bench_adapter_less_incidence] Failed to flush/close CSV outputs\n");
        return 2;
    }
    std::printf("[bench_adapter_less_incidence] PASS isa=%s (%s) 5group_golden=1 ceph_d_h_plus_1_4geoms=1 repairs=%u\n",
                isal.active_tier_label(), isal.linkage_mode(), verified_repairs);
    return 0;
}
