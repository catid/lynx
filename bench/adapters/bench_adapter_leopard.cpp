#include "lynx_bench_io_metrics.hpp"
#include "lynx_bench_prng.hpp"
#include "lynx_bench_schema.hpp"

#ifndef LYNX_BENCH_HAS_LEOPARD
#define LYNX_BENCH_HAS_LEOPARD 0
#endif

#if LYNX_BENCH_HAS_LEOPARD
#include "leopard2.h"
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
    std::string run_id = "smoke_leopard";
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
                std::fprintf(stderr, "[bench_adapter_leopard] Invalid --threads value\n");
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
                std::fprintf(stderr, "[bench_adapter_leopard] Invalid --pin-cpu value\n");
                return false;
            }
        } else if (a == "--help" || a == "-h") {
            std::printf("Usage: %s [--smoke] [--threads N] [--run-id ID] [--out-axis1 CSV] [--out-axis2 CSV] [--out-axis5 CSV] [--pin-cpu N]\n",
                        argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "[bench_adapter_leopard] Unknown arg: %s\n", a.c_str());
            return false;
        }
    }
    if (cli.threads == 0U) {
        cli.threads = 1U;
    }
    return true;
}

#if LYNX_BENCH_HAS_LEOPARD
const char* leo2_backend_str(leo2_backend b) noexcept {
    switch (b) {
        case LEO2_BACKEND_SCALAR: return "SCALAR";
        case LEO2_BACKEND_SSSE3:  return "SSSE3";
        case LEO2_BACKEND_AVX2:   return "AVX2";
        case LEO2_BACKEND_NEON:   return "NEON";
        case LEO2_BACKEND_AVX512: return "AVX512";
        case LEO2_BACKEND_GFNI:   return "AVX2_GFNI";
        default:                  return "AUTO";
    }
}
#endif

} // namespace

int main(int argc, char** argv) {
    CliArgs cli;
    if (!parse_cli(argc, argv, cli)) {
        return 2;
    }
    const std::vector<int> allowed = discover_allowed_cpus();
    const int init_pin_cpu = (cli.pin_cpu >= 0) ? cli.pin_cpu : allowed[0];
    if (!pin_thread_to_cpu(init_pin_cpu)) {
        std::fprintf(stderr, "[bench_adapter_leopard] Failed to pin thread to CPU %d\n", init_pin_cpu);
        return 2;
    }

    CsvFileWriter w1;
    CsvFileWriter w2;
    CsvFileWriter w5;
    if (!w1.open(cli.out_axis1, axis1_header(), false) ||
        !w2.open(cli.out_axis2, axis2_header(), false) ||
        !w5.open(cli.out_axis5, axis5_header(), false)) {
        std::fprintf(stderr, "[bench_adapter_leopard] Failed to open CSV outputs\n");
        return 2;
    }

#if !LYNX_BENCH_HAS_LEOPARD
    std::printf("[bench_adapter_leopard] status=UNSUPPORTED reason=not_installed (configure with -DLYNX_LEOPARD_SOURCE_DIR=...)\n");
    if (w5.is_open()) {
        CommonKey ck;
        ck.run_id = cli.run_id;
        ck.cell_id = canonical_cell_id("16+4", 262144ULL);
        ck.observation_id = "ax5_leopard_1";
        ck.axis = 5U;
        ck.geometry = "16+4";
        ck.k = 16U;
        ck.n = 20U;
        ck.r_total = 4U;
        ck.r_global = 4U;
        ck.s_requested_bytes = 262144ULL;
        ck.s_effective_bytes = 262144ULL;
        ck.s_allocated_bytes = 262144ULL;
        ck.codec_id = "leopard2";
        ck.adapter_variant = "leopard2_auto";
        ck.profile_id = "rs_alpha1";
        ck.layout_id = "linear";
        ck.field_id = "GF256_0x11D";
        ck.isa_actual = "NONE";
        ck.threads = 1U;
        ck.cache_regime = cli.smoke ? "smoke_unwarmed" : "warm_cache";
        ck.failure_mask = "0";
        ck.failure_class = "encode";
        ck.evidence_kind = "MEASURED";
        ck.status = "UNSUPPORTED";
        ck.unsupported_reason = "not_installed";
        w5.write_line(format_common_key(ck) + ",encode,warm_plan,0,0,0,0,0,0,0,0,0,,,,,,");
    }
    if (!w1.close_checked() || !w2.close_checked() || !w5.close_checked()) {
        std::fprintf(stderr, "[bench_adapter_leopard] Failed to flush/close CSV outputs\n");
        return 2;
    }
    return 0;
#else
    const int pin_cpu = init_pin_cpu;
    // Leopard2 single-item encode/decode executes strictly on 1 OS thread (worker threads only activate
    // on multi-item batches per leopard2.h), so execute and report threads=1 honestly.
    const std::vector<uint32_t> thread_list = {1U};
    const uint64_t llc_bytes = discover_llc_bytes();

    struct GeomSpec {
        const char* name;
        uint32_t k;
        uint32_t r;
        uint64_t s_req;
    };
    const std::vector<GeomSpec> geoms = cli.smoke
        ? std::vector<GeomSpec>{
              {"10+4", 10U, 4U, 262144ULL},
              {"16+4", 16U, 4U, 262144ULL},
              {"64+16", 64U, 16U, 65536ULL}
          }
        : std::vector<GeomSpec>{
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

    for (uint32_t nthreads : thread_list) {
        (void)nthreads;
        if (!pin_thread_to_cpu(pin_cpu)) {
            std::fprintf(stderr, "[bench_adapter_leopard] Failed to pin 1T thread to CPU %d\n", pin_cpu);
            return 2;
        }
        leo2_context_options copts{};
        copts.struct_size = sizeof(copts);
        copts.backend = static_cast<uint32_t>(LEO2_BACKEND_AUTO);
        copts.thread_count = 1U;
        copts.reserved = 0U;

        leo2_context* ctx = nullptr;
        if (leo2_context_create(&copts, &ctx) != LEO2_SUCCESS || !ctx) {
            std::fprintf(stderr, "[bench_adapter_leopard] leo2_context_create failed T=1\n");
            return 2;
        }

        const std::string isa_actual = leo2_backend_str(leo2_context_backend(ctx));
        const size_t scratch_align = leo2_scratch_alignment();

        for (const auto& gs : geoms) {
            const uint32_t n = gs.k + gs.r;
            const uint64_t s_eff = align_shard_up(gs.s_req, 64ULL);

            leo2_codec* codec = nullptr;
            const uint64_t p0 = steady_now_ns();
            const leo2_result cr = leo2_codec_create(
                ctx, gs.k, gs.r, LEO2_PROFILE_AUTO, LEO2_FIELD_AUTO, nullptr, &codec);
            const uint64_t plan_ns = steady_now_ns() - p0;
            if (cr != LEO2_SUCCESS || !codec) {
                std::fprintf(stderr, "[bench_adapter_leopard] codec_create failed geom=%s: %s\n",
                             gs.name, leo2_result_string(cr));
                leo2_context_destroy(ctx);
                return 2;
            }

            size_t enc_ws_bytes = 0U;
            if (leo2_encode_scratch_size(codec, s_eff, &enc_ws_bytes) != LEO2_SUCCESS) {
                leo2_codec_destroy(codec);
                leo2_context_destroy(ctx);
                return 2;
            }
            AlignedBuffer enc_ws;
            if (enc_ws_bytes > 0U && !enc_ws.allocate(enc_ws_bytes, scratch_align)) {
                leo2_codec_destroy(codec);
                leo2_context_destroy(ctx);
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
                        leo2_codec_destroy(codec);
                        leo2_context_destroy(ctx);
                        return 2;
                    }
                    fill_deterministic_payload(
                        data_bufs[idx].data(), static_cast<size_t>(s_eff), kMasterSeed, kStreamPayloadFill,
                        (static_cast<uint64_t>(gs.k) << 20U) ^ (static_cast<uint64_t>(ps) << 8U) ^ i);
                }
                for (uint32_t j = 0U; j < gs.r; ++j) {
                    const size_t idx = static_cast<size_t>(ps) * gs.r + j;
                    if (!par_bufs[idx].allocate(static_cast<size_t>(s_eff), 64U)) {
                        leo2_codec_destroy(codec);
                        leo2_context_destroy(ctx);
                        return 2;
                    }
                    par_bufs[idx].poison(0xBB);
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
                const leo2_result er = leo2_encode(codec, s_eff, orig_ptrs.data(), rec_ptrs.data(), enc_ws.data(), enc_ws_bytes);
                const uint64_t dt = steady_now_ns() - e0;
                if (er != LEO2_SUCCESS) {
                    std::fprintf(stderr, "[bench_adapter_leopard] encode failed geom=%s: %s\n",
                                 gs.name, leo2_result_string(er));
                    leo2_codec_destroy(codec);
                    leo2_context_destroy(ctx);
                    return 2;
                }
                if (ps + 1U == pool_stripes) {
                    enc_ns = dt;
                }
            }

            // Reusable decode plan recovering data shard 0 (note Leopard2 restores missing originals;
            // parity rebuild is reported separately via explicit encode per BENCHMARK_SPEC.md section 3.1).
            std::vector<uint8_t> orig_present(gs.k, 1U);
            std::vector<uint8_t> par_present(gs.r, 1U);
            orig_present[0] = 0U;

            leo2_decode_plan* dplan = nullptr;
            const uint64_t sp0 = steady_now_ns();
            const leo2_result dpr = leo2_decode_plan_create(codec, orig_present.data(), par_present.data(), &dplan);
            const uint64_t sched_ns = steady_now_ns() - sp0;
            if (dpr != LEO2_SUCCESS || !dplan) {
                std::fprintf(stderr, "[bench_adapter_leopard] decode_plan_create failed geom=%s: %s\n",
                             gs.name, leo2_result_string(dpr));
                leo2_codec_destroy(codec);
                leo2_context_destroy(ctx);
                return 2;
            }

            size_t dec_ws_bytes = 0U;
            if (leo2_decode_plan_scratch_size(dplan, s_eff, &dec_ws_bytes) != LEO2_SUCCESS) {
                leo2_decode_plan_destroy(dplan);
                leo2_codec_destroy(codec);
                leo2_context_destroy(ctx);
                return 2;
            }
            AlignedBuffer dec_ws;
            if (dec_ws_bytes > 0U && !dec_ws.allocate(dec_ws_bytes, scratch_align)) {
                leo2_decode_plan_destroy(dplan);
                leo2_codec_destroy(codec);
                leo2_context_destroy(ctx);
                return 2;
            }

            AlignedBuffer recovered;
            if (!recovered.allocate(static_cast<size_t>(s_eff), 64U)) {
                leo2_decode_plan_destroy(dplan);
                leo2_codec_destroy(codec);
                leo2_context_destroy(ctx);
                return 2;
            }
            recovered.poison(0x66);

            // Time repair on slot 0 (furthest from last-encoded slot pool_stripes-1) for cold-DRAM fidelity!
            const uint32_t active_ps = 0U;
            std::vector<const void*> dec_orig(gs.k, nullptr);
            std::vector<const void*> dec_par(gs.r, nullptr);
            std::vector<void*> out_orig(gs.k, nullptr);
            for (uint32_t i = 1U; i < gs.k; ++i) {
                dec_orig[i] = data_bufs[static_cast<size_t>(active_ps) * gs.k + i].data();
            }
            for (uint32_t j = 0U; j < gs.r; ++j) {
                dec_par[j] = par_bufs[static_cast<size_t>(active_ps) * gs.r + j].data();
            }
            out_orig[0] = recovered.data();

            const uint64_t d0 = steady_now_ns();
            const leo2_result dr = leo2_decode_plan_execute(
                dplan, s_eff, dec_orig.data(), dec_par.data(), out_orig.data(), dec_ws.data(), dec_ws_bytes);
            const uint64_t dec_ns = steady_now_ns() - d0;
            if (dr != LEO2_SUCCESS ||
                std::memcmp(recovered.data(), data_bufs[static_cast<size_t>(active_ps) * gs.k].data(), static_cast<size_t>(s_eff)) != 0) {
                std::fprintf(stderr, "[bench_adapter_leopard] decode failed geom=%s: %s\n",
                             gs.name, leo2_result_string(dr));
                leo2_decode_plan_destroy(dplan);
                leo2_codec_destroy(codec);
                leo2_context_destroy(ctx);
                return 2;
            }
            ++verified_cases;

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
                // Leopard2 is data-only single-shard recovery: emit all K data targets (0..k-1) so parity_nodes_mean is null.
                for (uint32_t target = 0U; target < gs.k; ++target) {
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
                        ck.observation_id = "ax1_leopard_" + std::to_string(++obs1);
                        ck.axis = 1U;
                        ck.geometry = gs.name;
                        ck.k = gs.k;
                        ck.n = n;
                        ck.r_total = gs.r;
                        ck.r_global = gs.r;
                        ck.s_requested_bytes = gs.s_req;
                        ck.s_effective_bytes = s_eff;
                        ck.s_allocated_bytes = s_eff;
                        ck.codec_id = "leopard2";
                        ck.adapter_variant = "leopard2_auto_data_only";
                        ck.profile_id = "rs_alpha1";
                        ck.layout_id = "linear";
                        ck.field_id = "GF256_0x11D";
                        ck.alpha = 1U;
                        ck.isa_actual = isa_actual;
                        ck.threads = 1U;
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
                CommonKey ck;
                ck.run_id = cli.run_id;
                ck.cell_id = cid;
                ck.observation_id = "ax2_leopard_" + std::to_string(++obs2);
                ck.axis = 2U;
                ck.geometry = gs.name;
                ck.k = gs.k;
                ck.n = n;
                ck.r_total = gs.r;
                ck.r_global = gs.r;
                ck.s_requested_bytes = gs.s_req;
                ck.s_effective_bytes = s_eff;
                ck.s_allocated_bytes = s_eff;
                ck.codec_id = "leopard2";
                ck.adapter_variant = "leopard2_auto_data_only";
                ck.profile_id = "rs_alpha1";
                ck.layout_id = "linear";
                ck.field_id = "GF256_0x11D";
                ck.alpha = 1U;
                ck.isa_actual = isa_actual;
                ck.threads = 1U;
                ck.cache_regime = cache_reg;
                ck.failure_mask = "0x1";
                ck.failure_class = "single";
                ck.target_node = 0;
                ck.target_group = 0;
                ck.evidence_kind = "MEASURED";
                char tail[256];
                std::snprintf(
                    tail, sizeof(tail),
                    ",repair_single_data_only,warm_plan,%u,%llu,%llu,%llu,0,%llu,0,%llu,%llu,1,4096,8,131072,,,,,,,",
                    pool_stripes,
                    static_cast<unsigned long long>(io.logical_bytes + s_eff),
                    static_cast<unsigned long long>(plan_ns),
                    static_cast<unsigned long long>(sched_ns),
                    static_cast<unsigned long long>(dec_ns),
                    static_cast<unsigned long long>(sched_ns + dec_ns),
                    static_cast<unsigned long long>(s_eff));
                w2.write_line(format_common_key(ck) + tail);
            }
            if (w5.is_open()) {
                const std::string kat_hex = sha256_hex_prefix_16(par_bufs[0].data(), static_cast<size_t>(s_eff));
                CommonKey ck;
                ck.run_id = cli.run_id;
                ck.cell_id = cid;
                ck.observation_id = "ax5_leopard_" + std::to_string(++obs5);
                ck.axis = 5U;
                ck.geometry = gs.name;
                ck.k = gs.k;
                ck.n = n;
                ck.r_total = gs.r;
                ck.r_global = gs.r;
                ck.s_requested_bytes = gs.s_req;
                ck.s_effective_bytes = s_eff;
                ck.s_allocated_bytes = s_eff;
                ck.codec_id = "leopard2";
                ck.adapter_variant = "leopard2_auto_data_only";
                ck.profile_id = "rs_alpha1";
                ck.layout_id = "linear";
                ck.field_id = "GF256_0x11D";
                ck.alpha = 1U;
                ck.isa_actual = isa_actual;
                ck.threads = 1U;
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
                    static_cast<unsigned long long>(enc_ws_bytes),
                    static_cast<unsigned long long>(enc_ws_bytes),
                    kat_hex.c_str());
                w5.write_line(format_common_key(ck) + tail);
            }

            std::printf("[bench_adapter_leopard] geom=%-5s T=%2u (req=%u single_item) isa=%-10s log=%.2fS phys4k=%.2fS verified=1\n",
                        gs.name, 1U, cli.threads, isa_actual.c_str(),
                        static_cast<double>(io.logical_bytes) / static_cast<double>(gs.s_req),
                        static_cast<double>(io.sector_4k_bytes) / static_cast<double>(gs.s_req));

            leo2_decode_plan_destroy(dplan);
            leo2_codec_destroy(codec);
        }

        leo2_context_destroy(ctx);
    }

    if (!w1.close_checked() || !w2.close_checked() || !w5.close_checked()) {
        std::fprintf(stderr, "[bench_adapter_leopard] Failed to flush/close CSV outputs\n");
        return 2;
    }
    std::printf("[bench_adapter_leopard] PASS verified_cases=%u\n", verified_cases);
    return 0;
#endif
}
