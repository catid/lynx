#ifndef LYNX_BENCH_IO_METRICS_HPP
#define LYNX_BENCH_IO_METRICS_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace lynx_bench {

struct ByteInterval {
    uint64_t off = 0ULL;
    uint64_t len = 0ULL;
};

struct HelperIoStats {
    uint32_t helper_node = 0U;
    uint32_t sector_bytes = 4096U;
    uint64_t base_offset_bytes = 0ULL;
    uint64_t max_gap_bytes = 0ULL;
    uint64_t max_transfer_bytes = std::numeric_limits<uint64_t>::max();
    uint64_t logical_bytes = 0ULL;
    uint64_t sector_4k_bytes = 0ULL;
    uint64_t coalesced_bytes = 0ULL;
    uint64_t overread_bytes = 0ULL;
    uint64_t net_trimmed_bytes = 0ULL;
    uint64_t net_raw_bytes = 0ULL;
    uint32_t logical_runs = 0U;
    uint32_t extents_exact = 0U;
    uint32_t extents_coalesced = 0U;
    uint32_t nvme_split_cmds = 0U;
};

struct TargetRepairIoSummary {
    uint32_t target_node = 0U;
    bool is_parity = false;
    uint32_t helper_count = 0U;
    uint64_t logical_bytes = 0ULL;
    uint64_t sector_4k_bytes = 0ULL;
    uint64_t coalesced_bytes = 0ULL;
    uint64_t overread_bytes = 0ULL;
    uint32_t max_logical_runs = 0U;
    uint32_t max_extents_exact = 0U;
    uint32_t max_extents_coalesced = 0U;
    uint32_t total_extents_coalesced = 0U;
    uint32_t total_nvme_split_cmds = 0U;
    std::vector<HelperIoStats> helpers;
};

struct AllNodeIoAggregate {
    double all_nodes_logical_mean_shards = 0.0;
    double data_nodes_logical_mean_shards = 0.0;
    double parity_nodes_logical_mean_shards = 0.0;
    double all_nodes_phys_4k_mean_shards = 0.0;
    double data_nodes_phys_4k_mean_shards = 0.0;
    double parity_nodes_phys_4k_mean_shards = 0.0;
    double phys_4k_min_shards = 0.0;
    double phys_4k_p50_shards = 0.0;
    double phys_4k_p95_shards = 0.0;
    double phys_4k_max_shards = 0.0;
    double phys_4k_cut_req_ratio_of_means = 0.0;
    double phys_4k_cut_eff_ratio_of_means = 0.0;
    double phys_4k_cut_worst_target = 0.0;
    double phys_4k_cut_mean_of_ratios = 0.0;
    double logical_cut_ratio_of_means = 0.0;
    uint32_t max_helper_extents_p50 = 0U;
    uint32_t max_helper_extents_max = 0U;
};

inline uint64_t gcd_u64(uint64_t a, uint64_t b) noexcept {
    while (b != 0ULL) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

inline uint64_t lcm_u64(uint64_t a, uint64_t b) noexcept {
    if (a == 0ULL || b == 0ULL) {
        return 0ULL;
    }
    return (a / gcd_u64(a, b)) * b;
}

// Overflow-checked uint64_t multiplication.
inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a == 0ULL || b == 0ULL) {
        out = 0ULL;
        return true;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

// Strict upward alignment: S_eff = A_align * ceil(S_tier / A_align).
inline bool align_shard_up_checked(
    uint64_t s_requested, uint64_t a_codec, uint64_t& out, uint64_t a_adapter = 1ULL) noexcept {
    const uint64_t c = (a_codec == 0ULL) ? 1ULL : a_codec;
    const uint64_t d = (a_adapter == 0ULL) ? 1ULL : a_adapter;
    uint64_t a_align = 0ULL;
    if (!checked_mul_u64(c / gcd_u64(c, d), d, a_align) || a_align == 0ULL) {
        return false;
    }
    if (s_requested == 0ULL) {
        out = a_align;
        return true;
    }
    const uint64_t rem = s_requested % a_align;
    if (rem == 0ULL) {
        out = s_requested;
        return true;
    }
    const uint64_t pad = a_align - rem;
    if (s_requested > std::numeric_limits<uint64_t>::max() - pad) {
        return false;
    }
    out = s_requested + pad;
    return true;
}

inline uint64_t align_shard_up(uint64_t s_requested, uint64_t a_codec, uint64_t a_adapter = 1ULL) noexcept {
    uint64_t out = 0ULL;
    if (!align_shard_up_checked(s_requested, a_codec, out, a_adapter)) {
        return std::numeric_limits<uint64_t>::max();
    }
    return out;
}

// Cold-DRAM ring buffer sizing: N_pool = max(16, floor(4.0 * LLC_active / A_distinct) + 1).
inline uint32_t compute_cold_dram_pool_stripes(uint64_t llc_active_bytes, uint64_t distinct_accessed_bytes) noexcept {
    if (distinct_accessed_bytes == 0ULL) {
        return 16U;
    }
    const uint64_t needed = (4ULL * llc_active_bytes) / distinct_accessed_bytes + 1ULL;
    return (needed < 16ULL) ? 16U : static_cast<uint32_t>(needed);
}

// Canonicalize arbitrary nonempty logical byte intervals into pairwise-disjoint sorted runs.
inline std::vector<ByteInterval> canonicalize_intervals(const std::vector<ByteInterval>& raw) {
    std::vector<ByteInterval> sorted;
    sorted.reserve(raw.size());
    for (const auto& iv : raw) {
        if (iv.len > 0ULL) {
            sorted.push_back(iv);
        }
    }
    if (sorted.empty()) {
        return sorted;
    }
    std::sort(sorted.begin(), sorted.end(), [](const ByteInterval& a, const ByteInterval& b) {
        if (a.off != b.off) {
            return a.off < b.off;
        }
        return a.len < b.len;
    });
    std::vector<ByteInterval> merged;
    merged.reserve(sorted.size());
    merged.push_back(sorted[0]);
    for (size_t i = 1U; i < sorted.size(); ++i) {
        auto& back = merged.back();
        const uint64_t back_end = back.off + back.len;
        const uint64_t cur_end = sorted[i].off + sorted[i].len;
        if (sorted[i].off <= back_end) {
            if (cur_end > back_end) {
                back.len = cur_end - back.off;
            }
        } else {
            merged.push_back(sorted[i]);
        }
    }
    return merged;
}

// Compute exact dual logical & D-byte physical sector / coalesced extent metrics for one helper.
inline HelperIoStats compute_helper_io_stats(
    uint32_t helper_node,
    const std::vector<ByteInterval>& raw_logical,
    uint32_t sector_bytes = 4096U,
    uint64_t base_offset_bytes = 0ULL,
    uint64_t max_gap_bytes = 0ULL,
    uint64_t max_transfer_bytes = std::numeric_limits<uint64_t>::max()) {
    HelperIoStats st{};
    st.helper_node = helper_node;
    st.sector_bytes = (sector_bytes == 0U) ? 4096U : sector_bytes;
    st.base_offset_bytes = base_offset_bytes;
    st.max_gap_bytes = max_gap_bytes;
    st.max_transfer_bytes = max_transfer_bytes;

    const std::vector<ByteInterval> logical = canonicalize_intervals(raw_logical);
    if (logical.empty()) {
        return st;
    }

    st.logical_runs = static_cast<uint32_t>(logical.size());
    for (const auto& iv : logical) {
        st.logical_bytes += iv.len;
    }

    // Outward sector rounding onto D-byte device blocks: floor((o + a) / D) .. floor((o + b - 1) / D).
    const uint64_t D = static_cast<uint64_t>(st.sector_bytes);
    std::vector<ByteInterval> sec_runs;
    sec_runs.reserve(logical.size());
    for (const auto& iv : logical) {
        const uint64_t abs_lo = base_offset_bytes + iv.off;
        const uint64_t abs_hi = abs_lo + iv.len - 1ULL;
        const uint64_t blk_lo = abs_lo / D;
        const uint64_t blk_hi = abs_hi / D;
        const uint64_t s_off = blk_lo * D;
        const uint64_t s_len = (blk_hi - blk_lo + 1ULL) * D;
        if (!sec_runs.empty()) {
            auto& back = sec_runs.back();
            const uint64_t back_end = back.off + back.len;
            if (s_off <= back_end) {
                const uint64_t new_end = s_off + s_len;
                if (new_end > back_end) {
                    back.len = new_end - back.off;
                }
                continue;
            }
        }
        sec_runs.push_back(ByteInterval{s_off, s_len});
    }

    st.extents_exact = static_cast<uint32_t>(sec_runs.size());
    for (const auto& sr : sec_runs) {
        st.sector_4k_bytes += sr.len;
    }

    // Gap coalescing (max_gap_bytes).
    std::vector<ByteInterval> coal_runs;
    coal_runs.reserve(sec_runs.size());
    for (const auto& sr : sec_runs) {
        if (!coal_runs.empty()) {
            auto& back = coal_runs.back();
            const uint64_t back_end = back.off + back.len;
            if (sr.off >= back_end && (sr.off - back_end) <= max_gap_bytes) {
                back.len = (sr.off + sr.len) - back.off;
                continue;
            }
        }
        coal_runs.push_back(sr);
    }

    st.extents_coalesced = static_cast<uint32_t>(coal_runs.size());
    for (const auto& cr : coal_runs) {
        st.coalesced_bytes += cr.len;
        if (max_transfer_bytes == std::numeric_limits<uint64_t>::max() || max_transfer_bytes == 0ULL) {
            st.nvme_split_cmds += 1U;
        } else {
            st.nvme_split_cmds += static_cast<uint32_t>((cr.len + max_transfer_bytes - 1ULL) / max_transfer_bytes);
        }
    }

    st.overread_bytes = (st.coalesced_bytes >= st.logical_bytes) ? (st.coalesced_bytes - st.logical_bytes) : 0ULL;
    st.net_trimmed_bytes = st.logical_bytes;
    st.net_raw_bytes = st.coalesced_bytes;
    return st;
}

inline double quantile_sorted(const std::vector<double>& v, double p) noexcept {
    if (v.empty()) {
        return 0.0;
    }
    if (v.size() == 1U) {
        return v[0];
    }
    const double idx = p * static_cast<double>(v.size() - 1U);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = static_cast<size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

inline AllNodeIoAggregate aggregate_all_node_io(
    const std::vector<TargetRepairIoSummary>& targets,
    uint32_t k,
    uint64_t s_requested_bytes,
    uint64_t s_effective_bytes) {
    AllNodeIoAggregate agg{};
    if (targets.empty() || s_requested_bytes == 0ULL) {
        return agg;
    }
    const double s_req = static_cast<double>(s_requested_bytes);
    const double s_eff = static_cast<double>(s_effective_bytes);

    double sum_log_all = 0.0;
    double sum_log_data = 0.0;
    double sum_log_par = 0.0;
    double sum_phys_all = 0.0;
    double sum_phys_data = 0.0;
    double sum_phys_par = 0.0;
    double sum_ratio = 0.0;
    size_t n_data = 0U;
    size_t n_par = 0U;

    std::vector<double> phys_shards;
    std::vector<double> max_exts;
    phys_shards.reserve(targets.size());
    max_exts.reserve(targets.size());

    for (const auto& t : targets) {
        const double lb = static_cast<double>(t.logical_bytes);
        const double pb = static_cast<double>(t.sector_4k_bytes);
        sum_log_all += lb;
        sum_phys_all += pb;
        if (t.is_parity) {
            sum_log_par += lb;
            sum_phys_par += pb;
            ++n_par;
        } else {
            sum_log_data += lb;
            sum_phys_data += pb;
            ++n_data;
        }
        phys_shards.push_back(pb / s_req);
        max_exts.push_back(static_cast<double>(t.max_extents_coalesced));
        if (pb > 0.0) {
            sum_ratio += (static_cast<double>(k) * s_req) / pb;
        }
    }

    std::sort(phys_shards.begin(), phys_shards.end());
    std::sort(max_exts.begin(), max_exts.end());

    const double n_all = static_cast<double>(targets.size());
    const double mean_log_bytes = sum_log_all / n_all;
    const double mean_phys_bytes = sum_phys_all / n_all;

    agg.all_nodes_logical_mean_shards = mean_log_bytes / s_req;
    agg.data_nodes_logical_mean_shards = (n_data > 0U) ? (sum_log_data / static_cast<double>(n_data)) / s_req : 0.0;
    agg.parity_nodes_logical_mean_shards = (n_par > 0U) ? (sum_log_par / static_cast<double>(n_par)) / s_req : 0.0;

    agg.all_nodes_phys_4k_mean_shards = mean_phys_bytes / s_req;
    agg.data_nodes_phys_4k_mean_shards = (n_data > 0U) ? (sum_phys_data / static_cast<double>(n_data)) / s_req : 0.0;
    agg.parity_nodes_phys_4k_mean_shards = (n_par > 0U) ? (sum_phys_par / static_cast<double>(n_par)) / s_req : 0.0;

    agg.phys_4k_min_shards = phys_shards.front();
    agg.phys_4k_p50_shards = quantile_sorted(phys_shards, 0.50);
    agg.phys_4k_p95_shards = quantile_sorted(phys_shards, 0.95);
    agg.phys_4k_max_shards = phys_shards.back();

    const double max_phys_bytes = phys_shards.back() * s_req;
    agg.phys_4k_cut_req_ratio_of_means = (mean_phys_bytes > 0.0) ? ((static_cast<double>(k) * s_req) / mean_phys_bytes) : 0.0;
    agg.phys_4k_cut_eff_ratio_of_means = (mean_phys_bytes > 0.0) ? ((static_cast<double>(k) * s_eff) / mean_phys_bytes) : 0.0;
    agg.phys_4k_cut_worst_target = (max_phys_bytes > 0.0) ? ((static_cast<double>(k) * s_req) / max_phys_bytes) : 0.0;
    agg.phys_4k_cut_mean_of_ratios = sum_ratio / n_all;
    agg.logical_cut_ratio_of_means = (mean_log_bytes > 0.0) ? ((static_cast<double>(k) * s_req) / mean_log_bytes) : 0.0;

    agg.max_helper_extents_p50 = static_cast<uint32_t>(std::llround(quantile_sorted(max_exts, 0.50)));
    agg.max_helper_extents_max = static_cast<uint32_t>(std::llround(max_exts.back()));
    return agg;
}

// Analytical storage/network service models (BENCHMARK_SPEC.md section 4.2.2-4.2.3).
// Always tagged evidence_kind=MODEL or DERIVED (never unlabeled MEASURED).
struct DeviceNetModelParams {
    const char* model_id = "nvme_gen4_25g_star";
    bool is_hdd = false;
    double v_seq_bytes_per_sec = 3.5e9;
    double i_rand_iops = 500000.0;
    double l_req_sec = 75e-6;
    double l_seek_sec = 0.0;
    uint32_t queue_depth = 8U;
    double c_line_gbps = 25.0;
    double t_rpc_sec = 25e-6;
};

struct ModeledWalltimeUs {
    double disk_us = 0.0;
    double net_star_us = 0.0;
    double wall_serial_us = 0.0;
    double wall_pipe_us = 0.0;
    uint64_t ppr_state_bytes = 0ULL;
    double wall_ppr_us = 0.0;
};

inline ModeledWalltimeUs evaluate_rebuild_model(
    const TargetRepairIoSummary& io,
    const DeviceNetModelParams& mp,
    uint64_t s_effective_bytes,
    uint32_t num_erased,
    double plan_us,
    double cpu_us,
    double commit_us,
    uint32_t pipe_tiles = 8U) noexcept {
    ModeledWalltimeUs out{};
    double max_disk_sec = 0.0;
    double sum_net_bytes = 0.0;
    double max_helper_net_bytes = 0.0;
    uint32_t active_helpers = 0U;

    const double q_f = static_cast<double>(mp.queue_depth == 0U ? 1U : mp.queue_depth);
    for (const auto& h : io.helpers) {
        if (h.coalesced_bytes == 0ULL) {
            continue;
        }
        ++active_helpers;
        const double b_coal = static_cast<double>(h.coalesced_bytes);
        double t_dev = 0.0;
        if (mp.is_hdd) {
            t_dev = (b_coal / mp.v_seq_bytes_per_sec) + static_cast<double>(h.extents_coalesced) * mp.l_seek_sec;
        } else {
            const double m_split = static_cast<double>(h.nvme_split_cmds);
            const double t_seq = b_coal / mp.v_seq_bytes_per_sec;
            const double t_iops = m_split / mp.i_rand_iops;
            const double t_lat = std::ceil(m_split / q_f) * mp.l_req_sec;
            t_dev = std::max(t_seq, std::max(t_iops, t_lat));
        }
        if (t_dev > max_disk_sec) {
            max_disk_sec = t_dev;
        }
        const double b_net = static_cast<double>(h.net_trimmed_bytes);
        sum_net_bytes += b_net;
        if (b_net > max_helper_net_bytes) {
            max_helper_net_bytes = b_net;
        }
    }

    const double c_eff_bps = 0.92 * mp.c_line_gbps * 1e9 / 8.0;
    const double t_net_star_sec = mp.t_rpc_sec + std::max(sum_net_bytes / c_eff_bps, max_helper_net_bytes / c_eff_bps);

    out.disk_us = max_disk_sec * 1e6;
    out.net_star_us = t_net_star_sec * 1e6;
    out.wall_serial_us = plan_us + out.disk_us + out.net_star_us + cpu_us + commit_us;

    const uint32_t m = (pipe_tiles == 0U) ? 1U : pipe_tiles;
    const double t_d = out.disk_us / static_cast<double>(m);
    const double t_n = (out.net_star_us - mp.t_rpc_sec * 1e6) / static_cast<double>(m);
    const double t_c = cpu_us / static_cast<double>(m);
    const double max_stage = std::max(t_d, std::max(t_n, t_c));
    out.wall_pipe_us = plan_us + mp.t_rpc_sec * 1e6 + (t_d + t_n + t_c) + static_cast<double>(m - 1U) * max_stage + commit_us;

    // Full-state PPR scoped strictly to |E| == 1 single-node failures (B_state = S).
    // Per BENCHMARK_SPEC.md section 4.2, each binary-tree round performs a 2-input combine (~cpu_us / active_helpers).
    if (num_erased == 1U && active_helpers > 0U) {
        out.ppr_state_bytes = s_effective_bytes;
        const double rounds = std::ceil(std::log2(static_cast<double>(active_helpers + 1U)));
        const double combine_sec_per_round = (cpu_us * 1e-6) / static_cast<double>(active_helpers);
        const double step_sec = mp.t_rpc_sec + (static_cast<double>(s_effective_bytes) / c_eff_bps) + combine_sec_per_round;
        out.wall_ppr_us = plan_us + out.disk_us + rounds * step_sec * 1e6 + commit_us;
    }
    return out;
}

} // namespace lynx_bench

#endif // LYNX_BENCH_IO_METRICS_HPP
