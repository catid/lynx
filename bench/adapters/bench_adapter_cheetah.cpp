#include "lynx_bench_io_metrics.hpp"
#include "lynx_bench_prng.hpp"
#include "lynx_bench_schema.hpp"

#ifndef LYNX_BENCH_HAS_CHEETAH
#define LYNX_BENCH_HAS_CHEETAH 0
#endif

#if LYNX_BENCH_HAS_CHEETAH
#include "cheetah.h"
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace lynx_bench;

struct CliArgs {
    bool smoke = false;
    uint32_t threads = 1U;
    std::string run_id = "smoke_cheetah";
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
        } else if (a == "--threads" && i + 1 < argc) {
            if (!parse_strict_int<uint32_t>(argv[++i], cli.threads) || cli.threads == 0U || cli.threads > 256U) {
                std::fprintf(stderr, "[bench_adapter_cheetah] Invalid --threads value\n");
                return false;
            }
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
                std::fprintf(stderr, "[bench_adapter_cheetah] Invalid --pin-cpu value\n");
                return false;
            }
        } else if (a == "--help" || a == "-h") {
            std::printf("Usage: %s [--smoke] [--threads N] [--run-id ID] [--out-axis1 CSV] [--out-axis2 CSV] [--out-axis5 CSV] [--pin-cpu N]\n",
                        argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "[bench_adapter_cheetah] Unknown arg: %s\n", a.c_str());
            return false;
        }
    }
    if (cli.threads == 0U) {
        cli.threads = 1U;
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
    const int pin_cpu = (cli.pin_cpu >= 0) ? cli.pin_cpu : allowed[0];
    if ((cli.pin_cpu >= 0 || cli.threads == 1U) && !pin_thread_to_cpu(pin_cpu)) {
        std::fprintf(stderr, "[bench_adapter_cheetah] Failed to pin thread to CPU %d\n", pin_cpu);
        return 2;
    }

    CsvFileWriter w1;
    CsvFileWriter w2;
    CsvFileWriter w5;
    if (!w1.open(cli.out_axis1, axis1_header(), false) ||
        !w2.open(cli.out_axis2, axis2_header(), false) ||
        !w5.open(cli.out_axis5, axis5_header(), false)) {
        std::fprintf(stderr, "[bench_adapter_cheetah] Failed to open CSV outputs\n");
        return 2;
    }

#if !LYNX_BENCH_HAS_CHEETAH
    std::printf("[bench_adapter_cheetah] status=UNSUPPORTED reason=not_installed (configure with -DLYNX_CHEETAH_SOURCE_DIR=...)\n");
    if (w5.is_open()) {
        CommonKey ck;
        ck.run_id = cli.run_id;
        ck.cell_id = canonical_cell_id("16+4", 262144ULL);
        ck.observation_id = "ax5_cheetah_1";
        ck.axis = 5U;
        ck.geometry = "16+4";
        ck.k = 16U;
        ck.n = 20U;
        ck.r_total = 4U;
        ck.r_global = 4U;
        ck.s_requested_bytes = 262144ULL;
        ck.s_effective_bytes = 262144ULL;
        ck.s_allocated_bytes = 262144ULL;
        ck.codec_id = "cheetah_rs_ec";
        ck.adapter_variant = "cheetah_auto";
        ck.profile_id = "rs_alpha1";
        ck.layout_id = "linear";
        ck.isa_actual = "NONE";
        ck.threads = cli.threads;
        ck.cache_regime = cli.smoke ? "smoke_unwarmed" : "warm_cache";
        ck.failure_mask = "0";
        ck.failure_class = "encode";
        ck.evidence_kind = "MEASURED";
        ck.status = "UNSUPPORTED";
        ck.unsupported_reason = "not_installed";
        w5.write_line(format_common_key(ck) + ",encode,warm_plan,0,0,0,0,0,0,0,0,0,,,,,,");
    }
    if (!w1.close_checked() || !w2.close_checked() || !w5.close_checked()) {
        std::fprintf(stderr, "[bench_adapter_cheetah] Failed to flush/close CSV outputs\n");
        return 2;
    }
    return 0;
#else
    if (cheetah_init() != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "[bench_adapter_cheetah] cheetah_init() failed\n");
        return 2;
    }

    struct GeomSpec {
        const char* name;
        uint32_t k;
        uint32_t r;
        uint64_t s_req;
    };
    const std::vector<GeomSpec> geoms = cli.smoke
        ? std::vector<GeomSpec>{
              {"8+2", 8U, 2U, 65536ULL},
              {"10+4", 10U, 4U, 262144ULL},
              {"16+4", 16U, 4U, 262144ULL},
              {"64+16", 64U, 16U, 65536ULL}
          }
        : std::vector<GeomSpec>{
              {"8+2", 8U, 2U, 262144ULL},
              {"6+3", 6U, 3U, 262144ULL},
              {"10+4", 10U, 4U, 262144ULL},
              {"12+4", 12U, 4U, 262144ULL},
              {"16+4", 16U, 4U, 1048576ULL},
              {"20+4", 20U, 4U, 1048576ULL},
              {"64+16", 64U, 16U, 262144ULL}
          };

    uint64_t obs1 = 0ULL;
    uint64_t obs2 = 0ULL;
    uint64_t obs5 = 0ULL;
    uint32_t verified_cases = 0U;

    const std::vector<uint32_t> thread_list = (cli.threads > 1U)
        ? std::vector<uint32_t>{1U, cli.threads}
        : std::vector<uint32_t>{1U};
    const uint64_t llc_bytes = discover_llc_bytes();

    for (uint32_t nthreads : thread_list) {
        if (nthreads == 1U) {
            if (!pin_thread_to_cpu(pin_cpu)) {
                std::fprintf(stderr, "[bench_adapter_cheetah] Failed to pin 1T thread to CPU %d\n", pin_cpu);
                return 2;
            }
        } else {
            if (!set_thread_cpu_mask(allowed)) {
                std::fprintf(stderr, "[bench_adapter_cheetah] Failed to set MT CPU affinity mask\n");
                return 2;
            }
        }
        for (const auto& gs : geoms) {
            const uint32_t n = gs.k + gs.r;
            const uint64_t s_eff = align_shard_up(gs.s_req, 64ULL);

            CheetahOptions opts = cheetah_options_default();
            opts.engine = CHEETAH_ENGINE_AUTO;
            opts.cpu_isa = CHEETAH_ISA_AUTO;
            opts.num_threads = nthreads;

            CheetahPlan* plan = nullptr;
            const uint64_t p0 = steady_now_ns();
            const CheetahResult cr = cheetah_plan_create(gs.k, gs.r, static_cast<size_t>(s_eff), &opts, &plan);
            const uint64_t plan_ns = steady_now_ns() - p0;
            if (cr != CHEETAH_SUCCESS || !plan) {
                std::fprintf(stderr, "[bench_adapter_cheetah] plan_create failed geom=%s T=%u: %s\n",
                             gs.name, nthreads, cheetah_result_string(cr));
                return 2;
            }

            const size_t ws_bytes = cheetah_plan_workspace_bytes(plan, static_cast<size_t>(s_eff));
            AlignedBuffer ws;
            if (ws_bytes > 0U && !ws.allocate(ws_bytes, 64U)) {
                cheetah_plan_destroy(plan);
                return 2;
            }

            const uint64_t repair_dist = static_cast<uint64_t>(gs.k + 1U) * s_eff;
            const uint32_t pool_stripes = cli.smoke
                ? 1U
                : compute_cold_dram_pool_stripes(llc_bytes, repair_dist);
            const bool is_cold = (!cli.smoke) && (static_cast<uint64_t>(pool_stripes) * repair_dist > 4ULL * llc_bytes);
            const std::string cache_reg = cli.smoke
                ? "smoke_unwarmed"
                : (is_cold ? "cold_dram" : "warm_cache");

            std::vector<AlignedBuffer> data_bufs(static_cast<size_t>(pool_stripes) * gs.k);
            std::vector<AlignedBuffer> par_bufs(static_cast<size_t>(pool_stripes) * gs.r);
            for (uint32_t ps = 0U; ps < pool_stripes; ++ps) {
                for (uint32_t i = 0U; i < gs.k; ++i) {
                    const size_t idx = static_cast<size_t>(ps) * gs.k + i;
                    if (!data_bufs[idx].allocate(static_cast<size_t>(s_eff), 64U)) {
                        cheetah_plan_destroy(plan);
                        return 2;
                    }
                    fill_deterministic_payload(
                        data_bufs[idx].data(), static_cast<size_t>(s_eff), kMasterSeed, kStreamPayloadFill,
                        (static_cast<uint64_t>(gs.k) << 20U) ^ (static_cast<uint64_t>(ps) << 8U) ^ i);
                }
                for (uint32_t j = 0U; j < gs.r; ++j) {
                    const size_t idx = static_cast<size_t>(ps) * gs.r + j;
                    if (!par_bufs[idx].allocate(static_cast<size_t>(s_eff), 64U)) {
                        cheetah_plan_destroy(plan);
                        return 2;
                    }
                    par_bufs[idx].poison(0xAA);
                }
            }

            std::vector<const void*> orig_ptrs(gs.k, nullptr);
            std::vector<void*> rec_ptrs(gs.r, nullptr);
            uint64_t enc_ns = 0ULL;
            for (uint32_t ps = 0U; ps < pool_stripes; ++ps) {
                for (uint32_t i = 0U; i < gs.k; ++i) {
                    orig_ptrs[i] = data_bufs[static_cast<size_t>(ps) * gs.k + i].data();
                }
                for (uint32_t j = 0U; j < gs.r; ++j) {
                    rec_ptrs[j] = par_bufs[static_cast<size_t>(ps) * gs.r + j].data();
                }
                const uint64_t e0 = steady_now_ns();
                const CheetahResult er = cheetah_plan_encode(
                    plan, static_cast<size_t>(s_eff), orig_ptrs.data(), rec_ptrs.data(), ws.data(), ws_bytes);
                const uint64_t dt = steady_now_ns() - e0;
                if (er != CHEETAH_SUCCESS) {
                    std::fprintf(stderr, "[bench_adapter_cheetah] encode failed geom=%s: %s\n",
                                 gs.name, cheetah_result_string(er));
                    cheetah_plan_destroy(plan);
                    return 2;
                }
                if (ps + 1U == pool_stripes) {
                    enc_ns = dt;
                }
            }

            const std::string isa_actual = cheetah_isa_name(cheetah_plan_isa(plan));
            const std::string eng_detail = cheetah_plan_engine_detail(plan);

            // Verify single-node data repair (target = 0) AND single-node parity repair (target = k) via CHEETAH_DECODE_ALL.
            AlignedBuffer recovered;
            if (!recovered.allocate(static_cast<size_t>(s_eff), 64U)) {
                cheetah_plan_destroy(plan);
                return 2;
            }
            // Time repair on slot 0 (furthest from last-encoded slot pool_stripes-1) for cold-DRAM fidelity!
            uint64_t dec_data_ns = 0ULL;
            const uint32_t active_ps = 0U;
            for (uint32_t target : {0U, gs.k}) {
                std::vector<const void*> dec_orig(gs.k, nullptr);
                std::vector<const void*> dec_par(gs.r, nullptr);
                std::vector<void*> out_orig(gs.k, nullptr);
                std::vector<void*> out_par(gs.r, nullptr);
                for (uint32_t i = 0U; i < gs.k; ++i) {
                    dec_orig[i] = data_bufs[static_cast<size_t>(active_ps) * gs.k + i].data();
                }
                for (uint32_t j = 0U; j < gs.r; ++j) {
                    dec_par[j] = par_bufs[static_cast<size_t>(active_ps) * gs.r + j].data();
                }
                recovered.poison(0x55);
                if (target < gs.k) {
                    dec_orig[target] = nullptr;
                    out_orig[target] = recovered.data();
                } else {
                    dec_par[target - gs.k] = nullptr;
                    out_par[target - gs.k] = recovered.data();
                }
                const uint64_t d0 = steady_now_ns();
                const CheetahResult dr = cheetah_plan_decode_ex(
                    plan,
                    static_cast<size_t>(s_eff),
                    dec_orig.data(),
                    dec_par.data(),
                    out_orig.data(),
                    out_par.data(),
                    CHEETAH_DECODE_ALL,
                    ws.data(),
                    ws_bytes);
                const uint64_t d_ns = steady_now_ns() - d0;
                if (target == 0U) {
                    dec_data_ns = d_ns;
                }
                const uint8_t* ref_ptr = (target < gs.k)
                                             ? data_bufs[static_cast<size_t>(active_ps) * gs.k + target].data()
                                             : par_bufs[static_cast<size_t>(active_ps) * gs.r + (target - gs.k)].data();
                if (dr != CHEETAH_SUCCESS || std::memcmp(recovered.data(), ref_ptr, static_cast<size_t>(s_eff)) != 0) {
                    std::fprintf(stderr, "[bench_adapter_cheetah] decode failed geom=%s target=%u: %s\n",
                                 gs.name, target, cheetah_result_string(dr));
                    cheetah_plan_destroy(plan);
                    return 2;
                }
            }
            ++verified_cases;

            // Dual logical/physical I/O accounting for alpha=1 RS: reads K full shards across all n nodes (0..n-1).
            TargetRepairIoSummary io{};
            io.target_node = 0U;
            io.helper_count = gs.k;
            const std::vector<ByteInterval> full_iv = {ByteInterval{0ULL, s_eff}};
            for (uint32_t h = 1U; h <= gs.k; ++h) {
                const HelperIoStats hst = compute_helper_io_stats(h, full_iv, 4096U, 0ULL, 0ULL, 131072ULL);
                io.helpers.push_back(hst);
                io.logical_bytes += hst.logical_bytes;
                io.sector_4k_bytes += hst.sector_4k_bytes;
                io.coalesced_bytes += hst.coalesced_bytes;
                io.overread_bytes += hst.overread_bytes;
                io.max_extents_coalesced = std::max(io.max_extents_coalesced, hst.extents_coalesced);
            }

            const std::string cid = canonical_cell_id(gs.name, gs.s_req);

            if (w1.is_open() && nthreads == 1U) {
                for (uint32_t target = 0U; target < n; ++target) {
                    const std::string fmask = single_node_failure_mask(target);
                    uint32_t picked = 0U;
                    for (uint32_t h = 0U; h < n && picked < gs.k; ++h) {
                        if (h == target) {
                            continue;
                        }
                        ++picked;
                        const HelperIoStats hst = compute_helper_io_stats(h, full_iv, 4096U, 0ULL, 0ULL, 131072ULL);
                        CommonKey ck;
                        ck.run_id = cli.run_id;
                        ck.cell_id = cid;
                        ck.observation_id = "ax1_cheetah_" + std::to_string(++obs1);
                        ck.axis = 1U;
                        ck.geometry = gs.name;
                        ck.k = gs.k;
                        ck.n = n;
                        ck.r_total = gs.r;
                        ck.r_global = gs.r;
                        ck.s_requested_bytes = gs.s_req;
                        ck.s_effective_bytes = s_eff;
                        ck.s_allocated_bytes = s_eff;
                        ck.codec_id = "cheetah_rs_ec";
                        ck.adapter_variant = "cheetah_auto_" + eng_detail;
                        ck.profile_id = "rs_alpha1";
                        ck.layout_id = "linear";
                        ck.alpha = 1U;
                        ck.isa_actual = isa_actual;
                        ck.threads = nthreads;
                        ck.cache_regime = "io_geometry";
                        ck.failure_mask = fmask;
                        ck.failure_class = "single";
                        ck.target_node = static_cast<int32_t>(target);
                        ck.target_group = 0;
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
            }

            if (w2.is_open()) {
                const std::string meas_obs_id = "ax2_cheetah_" + std::to_string(++obs2);
                CommonKey ck;
                ck.run_id = cli.run_id;
                ck.cell_id = cid;
                ck.observation_id = meas_obs_id;
                ck.axis = 2U;
                ck.geometry = gs.name;
                ck.k = gs.k;
                ck.n = n;
                ck.r_total = gs.r;
                ck.r_global = gs.r;
                ck.s_requested_bytes = gs.s_req;
                ck.s_effective_bytes = s_eff;
                ck.s_allocated_bytes = s_eff;
                ck.codec_id = "cheetah_rs_ec";
                ck.adapter_variant = "cheetah_auto_" + eng_detail;
                ck.profile_id = "rs_alpha1";
                ck.layout_id = "linear";
                ck.alpha = 1U;
                ck.isa_actual = isa_actual;
                ck.threads = cheetah_plan_num_threads(plan);
                ck.cache_regime = cache_reg;
                ck.failure_mask = "0x1";
                ck.failure_class = "single";
                ck.target_node = 0;
                ck.target_group = 0;
                ck.evidence_kind = "MEASURED";
                char tail[256];
                std::snprintf(
                    tail, sizeof(tail),
                    ",repair_single,warm_plan,%u,%llu,%llu,0,0,%llu,0,%llu,%llu,1,4096,8,131072,,,,,,,",
                    pool_stripes,
                    static_cast<unsigned long long>(io.logical_bytes + s_eff),
                    static_cast<unsigned long long>(plan_ns),
                    static_cast<unsigned long long>(dec_data_ns),
                    static_cast<unsigned long long>(dec_data_ns),
                    static_cast<unsigned long long>(s_eff));
                w2.write_line(format_common_key(ck) + tail);

                if (nthreads == 1U) {
                    DeviceNetModelParams mp{};
                    mp.model_id = "nvme_gen4_25g_star";
                    const ModeledWalltimeUs mw = evaluate_rebuild_model(
                        io, mp, s_eff, 1U, 0.0, static_cast<double>(dec_data_ns) * 1e-3, 0.0, 8U);
                    CommonKey ck_d = ck;
                    ck_d.observation_id = "ax2_cheetah_" + std::to_string(++obs2);
                    ck_d.evidence_kind = "DERIVED";
                    ck_d.cpu_obs_table = "axis2_rebuild_walltime_obs.csv";
                    ck_d.cpu_obs_id = meas_obs_id;
                    ck_d.model_id = mp.model_id;
                    char tail_d[320];
                    std::snprintf(
                        tail_d, sizeof(tail_d),
                        ",repair_single,warm_plan,%u,%llu,%llu,0,0,%llu,0,%llu,%llu,1,4096,8,131072,%.3f,%.3f,%.3f,%.3f,%llu,%.3f,",
                        pool_stripes,
                        static_cast<unsigned long long>(io.logical_bytes + s_eff),
                        static_cast<unsigned long long>(plan_ns),
                        static_cast<unsigned long long>(dec_data_ns),
                        static_cast<unsigned long long>(dec_data_ns),
                        static_cast<unsigned long long>(s_eff),
                        mw.disk_us, mw.net_star_us, mw.wall_serial_us, mw.wall_pipe_us,
                        static_cast<unsigned long long>(mw.ppr_state_bytes), mw.wall_ppr_us);
                    w2.write_line(format_common_key(ck_d) + tail_d);
                }
            }

            if (w5.is_open()) {
                const std::string kat_hex = sha256_hex_prefix_16(par_bufs[0].data(), static_cast<size_t>(s_eff));
                CommonKey ck;
                ck.run_id = cli.run_id;
                ck.cell_id = cid;
                ck.observation_id = "ax5_cheetah_" + std::to_string(++obs5);
                ck.axis = 5U;
                ck.geometry = gs.name;
                ck.k = gs.k;
                ck.n = n;
                ck.r_total = gs.r;
                ck.r_global = gs.r;
                ck.s_requested_bytes = gs.s_req;
                ck.s_effective_bytes = s_eff;
                ck.s_allocated_bytes = s_eff;
                ck.codec_id = "cheetah_rs_ec";
                ck.adapter_variant = "cheetah_auto_" + eng_detail;
                ck.profile_id = "rs_alpha1";
                ck.layout_id = "linear";
                ck.alpha = 1U;
                ck.isa_actual = isa_actual;
                ck.threads = cheetah_plan_num_threads(plan);
                ck.cache_regime = cache_reg;
                ck.failure_mask = "0";
                ck.failure_class = "encode";
                ck.evidence_kind = "MEASURED";
                char tail[256];
                std::snprintf(
                    tail, sizeof(tail),
                    ",encode,warm_plan,%u,%llu,%llu,%llu,0,0,0,%llu,%llu,,,,,,%s",
                    pool_stripes,
                    static_cast<unsigned long long>(static_cast<uint64_t>(n) * s_eff),
                    static_cast<unsigned long long>(plan_ns),
                    static_cast<unsigned long long>(enc_ns),
                    static_cast<unsigned long long>(ws_bytes),
                    static_cast<unsigned long long>(ws_bytes),
                    kat_hex.c_str());
                w5.write_line(format_common_key(ck) + tail);
            }

            std::printf("[bench_adapter_cheetah] geom=%-5s T=%2u isa=%-11s engine=%-22s log=%.2fS phys4k=%.2fS verified=1\n",
                        gs.name, cheetah_plan_num_threads(plan), isa_actual.c_str(), eng_detail.c_str(),
                        static_cast<double>(io.logical_bytes) / static_cast<double>(gs.s_req),
                        static_cast<double>(io.sector_4k_bytes) / static_cast<double>(gs.s_req));
            cheetah_plan_destroy(plan);
        }
    }

    if (!w1.close_checked() || !w2.close_checked() || !w5.close_checked()) {
        std::fprintf(stderr, "[bench_adapter_cheetah] Failed to flush/close CSV outputs\n");
        return 2;
    }
    std::printf("[bench_adapter_cheetah] PASS verified_cases=%u\n", verified_cases);
    return 0;
#endif
}
