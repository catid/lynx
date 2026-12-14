#include "lynx/lynx.h"

#define LYNX_BENCH_DEFINE_ALLOC_WRAP_IMPL 1
#include "lynx_bench_alloc_audit.hpp"
#include "lynx_bench_io_metrics.hpp"
#include "lynx_bench_prng.hpp"
#include "lynx_bench_schema.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

using namespace lynx_bench;

// Compute canonical 3-bit BRGC Gray-bucket slot_of_w[a_help][wid] for 64+16 GROUPED_DFT G4.
void build_dft_g4_gray_tables(std::vector<uint32_t> slot_of_w[4]) {
    static constexpr uint32_t kGray3[8] = {0U, 1U, 3U, 2U, 6U, 7U, 5U, 4U};
    auto psi = [](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t b) noexcept -> uint32_t {
        if (b == 0U) return (w0 == 0U) ? 1U : 0U;
        if (b == 1U) return (w1 == 0U) ? 1U : 0U;
        if (b == 2U) return (w2 == 0U) ? 1U : 0U;
        return ((w0 + w1 + w2) % 15U == 0U) ? 1U : 0U;
    };
    for (uint32_t a_help = 0U; a_help < 4U; ++a_help) {
        uint32_t others[3];
        uint32_t oi = 0U;
        for (uint32_t b = 0U; b < 4U; ++b) {
            if (b != a_help) others[oi++] = b;
        }
        std::vector<uint32_t> buckets[8];
        for (uint32_t w0 = 0U; w0 < 15U; ++w0) {
            for (uint32_t w1 = 0U; w1 < 15U; ++w1) {
                for (uint32_t w2 = 0U; w2 < 15U; ++w2) {
                    const uint32_t sig = (psi(w0, w1, w2, others[0]) << 2U) |
                                         (psi(w0, w1, w2, others[1]) << 1U) |
                                         psi(w0, w1, w2, others[2]);
                    buckets[sig].push_back((w0 * 15U + w1) * 15U + w2);
                }
            }
        }
        slot_of_w[a_help].assign(3375U, 0U);
        uint32_t slot = 0U;
        for (uint32_t gi = 0U; gi < 8U; ++gi) {
            for (uint32_t wid : buckets[kGray3[gi]]) {
                slot_of_w[a_help][wid] = slot++;
            }
        }
    }
}

std::vector<ByteInterval> build_dft_g4_partial_intervals(
    const std::vector<uint32_t> slot_of_w[4],
    uint32_t a_star,
    uint32_t a_help,
    uint64_t sub_len) {
    auto psi = [](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t b) noexcept -> uint32_t {
        if (b == 0U) return (w0 == 0U) ? 1U : 0U;
        if (b == 1U) return (w1 == 0U) ? 1U : 0U;
        if (b == 2U) return (w2 == 0U) ? 1U : 0U;
        return ((w0 + w1 + w2) % 15U == 0U) ? 1U : 0U;
    };
    std::vector<ByteInterval> ivs;
    ivs.reserve(225U);
    for (uint32_t w0 = 0U; w0 < 15U; ++w0) {
        for (uint32_t w1 = 0U; w1 < 15U; ++w1) {
            for (uint32_t w2 = 0U; w2 < 15U; ++w2) {
                if (psi(w0, w1, w2, a_star) != 0U) {
                    const uint32_t wid = (w0 * 15U + w1) * 15U + w2;
                    const uint32_t sl = slot_of_w[a_help][wid];
                    ivs.push_back(ByteInterval{static_cast<uint64_t>(sl) * sub_len, sub_len});
                }
            }
        }
    }
    return ivs;
}

struct AllocAuditResult {
    bool hooks_compiled = false;
    uint64_t alloc_control_count = 0ULL;
    uint64_t alloc_control_malloc = 0ULL;
    uint64_t alloc_control_aligned_alloc = 0ULL;
    uint64_t alloc_control_aligned_new = 0ULL;
    uint64_t hot_path_alloc_count = 0ULL;
    uint64_t hot_path_mmap_sbrk_count = 0ULL;
    uint64_t hot_path_alloc_peak_bytes = 0ULL;
};

AllocAuditResult run_positive_control_zero_malloc_audit(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t* out,
    size_t bytes) noexcept {
    AllocAuditResult res{};
    const AllocPositiveControl pc = run_alloc_positive_control();
    res.hooks_compiled = pc.hooks_compiled;
    res.alloc_control_count = pc.total_count;
    res.alloc_control_malloc = pc.malloc_count;
    res.alloc_control_aligned_alloc = pc.aligned_alloc_count;
    res.alloc_control_aligned_new = pc.aligned_new_count;
    if (!pc.hooks_compiled) {
        (void)a;
        (void)b;
        (void)out;
        (void)bytes;
        return res;
    }

    // Step 2: Execute lynx hot-path calls under active 23-symbol allocation + VM syscall tracking.
    lynx_config_t cfg{};
    cfg.struct_size = sizeof(cfg);
    cfg.family = LYNX_CODE_CLAY;
    cfg.profile = LYNX_PROFILE_CLAY_STANDARD;
    cfg.layout = LYNX_LAYOUT_LINEAR;
    cfg.k = 10U;
    cfg.r = 4U;
    cfg.shard_bytes = 262144ULL;
    lynx_info_t info{};
    info.struct_size = sizeof(info);

    alloc_audit_begin();
    const LynxResult dr = lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info);
    lynx_wire_header_t hdr{};
    const LynxResult ur = lynx_wire_unpack(&info.wire, &hdr);
    lynx_wire_descriptor_t wd{};
    const LynxResult pr = lynx_wire_pack(&hdr, &wd);
    const LynxResult xr = lynx_xor_diff(a, b, out, bytes);
    const AllocWindowCounts wc = alloc_audit_end();

    res.hot_path_alloc_count = wc.heap_allocs;
    res.hot_path_mmap_sbrk_count = wc.vm_syscalls;
    res.hot_path_alloc_peak_bytes = wc.cumulative_requested_bytes;
    if (dr != LYNX_SUCCESS || ur != LYNX_SUCCESS || pr != LYNX_SUCCESS || xr != LYNX_SUCCESS) {
        res.hot_path_alloc_count = UINT64_MAX;
    }
    return res;
}

// Verify BENCHMARK_SPEC.md section 2.2 & 4.1 exact shard alignment and 64+16 GROUPED_DFT G4 4 KiB sector math:
//   - At S_tier = 16 MiB (16,777,216 B): S_eff = 16,848,000 B (L = 4,992 B), GRAY_BUCKET reads
//     19 full helpers (4,114 sectors each) + 60 partial helpers (275-276 sectors each) = 94,686 sectors mean
//     -> 387,833,856 B -> 2.7802x algorithmic effective cut / 2.7686x user-visible requested cut!
//   - At S_tier = 13,824,000 B (3375 * 4096 B, L = 4,096 B): exact 23.00S -> 2.7826x (64 / 23) physical cut!
bool verify_dual_io_spec_anchors() {
    auto check_eq_u64 = [](const char* label, uint64_t got, uint64_t exp) -> bool {
        if (got != exp) {
            std::fprintf(stderr, "[lynx_bench_harness] %s got %llu exp %llu\n",
                         label, static_cast<unsigned long long>(got), static_cast<unsigned long long>(exp));
            return false;
        }
        return true;
    };
    auto check_close = [](const char* label, double got, double exp, double tol) -> bool {
        if (std::fabs(got - exp) > tol) {
            std::fprintf(stderr, "[lynx_bench_harness] %s got %.6f exp %.6f\n", label, got, exp);
            return false;
        }
        return true;
    };

    // Section 2.2 upward alignment table checks (A_align = 64 * alpha).
    if (!check_eq_u64("256K alpha=3", align_shard_up(262144ULL, 64ULL * 3ULL), 262272ULL) ||
        !check_eq_u64("256K alpha=27", align_shard_up(262144ULL, 64ULL * 27ULL), 262656ULL) ||
        !check_eq_u64("256K alpha=225", align_shard_up(262144ULL, 64ULL * 225ULL), 273600ULL) ||
        !check_eq_u64("256K alpha=3375", align_shard_up(262144ULL, 64ULL * 3375ULL), 432000ULL) ||
        !check_eq_u64("1M alpha=3375", align_shard_up(1048576ULL, 64ULL * 3375ULL), 1080000ULL) ||
        !check_eq_u64("16M alpha=3375", align_shard_up(16777216ULL, 64ULL * 3375ULL), 16848000ULL)) {
        return false;
    }

    // Section 4.2.1 cold-DRAM pool formula check: N_pool * A_distinct > 4.0 * LLC_active.
    {
        const uint64_t llc = 32ULL * 1024ULL * 1024ULL;
        const uint64_t a_dist = 16ULL * 1024ULL * 1024ULL;
        const uint32_t np = compute_cold_dram_pool_stripes(llc, a_dist);
        if (np < 16U || static_cast<uint64_t>(np) * a_dist <= 4ULL * llc) {
            std::fprintf(stderr, "[lynx_bench_harness] Cold-DRAM N_pool invariant failed: np=%u\n", np);
            return false;
        }
        const uint64_t a_small = 1024ULL * 1024ULL;
        const uint32_t np_small = compute_cold_dram_pool_stripes(llc, a_small);
        if (np_small != 129U || static_cast<uint64_t>(np_small) * a_small <= 4ULL * llc) {
            std::fprintf(stderr, "[lynx_bench_harness] Cold-DRAM N_pool 1M expected 129 got %u\n", np_small);
            return false;
        }
    }

    // Section 2.2 GROUPED_DFT G4 (64+16, alpha=3375, 4 groups of 20) frozen GRAY_BUCKET 4 KiB sector check
    // (ARCHITECTURE.md section 2.2.1): 3-bit BRGC membership signature across all 4 groups gives exact
    // 94,686 mean 4 KiB sectors (387,833,856 B, 2.7802x eff / 2.7686x req) at 16 MiB and 64/23 = 2.7826x at 13,824,000 B!
    auto eval_dft_g4_cut = [](uint64_t s_req, double& out_eff_cut, double& out_req_cut, uint64_t& out_mean_sectors) {
        const uint64_t alpha = 3375ULL;
        const uint64_t s_eff = align_shard_up(s_req, 64ULL * alpha);
        const uint64_t sub_len = s_eff / alpha;
        const HelperIoStats full_h = compute_helper_io_stats(0U, {ByteInterval{0ULL, s_eff}}, 4096U, 0ULL, 0ULL, 131072ULL);

        std::vector<uint32_t> slot_of_w[4];
        build_dft_g4_gray_tables(slot_of_w);

        double sum_phys = 0.0;
        for (uint32_t a_star = 0U; a_star < 4U; ++a_star) {
            uint64_t total_phys = 19ULL * full_h.sector_4k_bytes;
            for (uint32_t a_help = 0U; a_help < 4U; ++a_help) {
                if (a_help == a_star) {
                    continue;
                }
                const std::vector<ByteInterval> ivs = build_dft_g4_partial_intervals(slot_of_w, a_star, a_help, sub_len);
                const HelperIoStats hst = compute_helper_io_stats(a_help, ivs, 4096U, 0ULL, 0ULL, 131072ULL);
                total_phys += 20ULL * hst.sector_4k_bytes;
            }
            sum_phys += static_cast<double>(total_phys);
        }
        const double mean_phys = sum_phys / 4.0;
        out_mean_sectors = static_cast<uint64_t>(std::llround(mean_phys / 4096.0));
        out_eff_cut = (64.0 * static_cast<double>(s_eff)) / mean_phys;
        out_req_cut = (64.0 * static_cast<double>(s_req)) / mean_phys;
    };

    double eff_16m = 0.0;
    double req_16m = 0.0;
    uint64_t sec_16m = 0ULL;
    eval_dft_g4_cut(16777216ULL, eff_16m, req_16m, sec_16m);
    if (!check_eq_u64("DFT_G4 16M mean 4K sectors", sec_16m, 94686ULL) ||
        !check_close("DFT_G4 16M eff cut", eff_16m, 2.7802, 0.0005) ||
        !check_close("DFT_G4 16M req cut", req_16m, 2.7686, 0.0005)) {
        return false;
    }

    double eff_13m = 0.0;
    double req_13m = 0.0;
    uint64_t sec_13m = 0ULL;
    eval_dft_g4_cut(13824000ULL, eff_13m, req_13m, sec_13m);
    if (!check_close("DFT_G4 13.824M exact 64/23 cut", req_13m, 64.0 / 23.0, 1e-6) ||
        !check_close("DFT_G4 13.824M eff cut", eff_13m, 64.0 / 23.0, 1e-6)) {
        return false;
    }

    // Verify unaligned base_offset_bytes > 0 and max_gap_bytes coalescing behavior.
    {
        const std::vector<ByteInterval> ivs = {
            ByteInterval{0ULL, 1024ULL},
            ByteInterval{8192ULL, 1024ULL}
        };
        const HelperIoStats no_gap = compute_helper_io_stats(0U, ivs, 4096U, 0ULL, 0ULL, 131072ULL);
        const HelperIoStats gap_4k = compute_helper_io_stats(0U, ivs, 4096U, 0ULL, 4096ULL, 131072ULL);
        if (no_gap.logical_bytes != 2048ULL || no_gap.sector_4k_bytes != 8192ULL || no_gap.extents_exact != 2U ||
            no_gap.extents_coalesced != 2U || gap_4k.extents_coalesced != 1U || gap_4k.coalesced_bytes != 12288ULL ||
            gap_4k.overread_bytes != 10240ULL) {
            std::fprintf(stderr, "[lynx_bench_harness] gap coalescing verification failed\n");
            return false;
        }
    }
    return true;
}

struct CliArgs {
    bool smoke = false;
    uint32_t threads = 1U;
    uint32_t reps = 3U;
    uint64_t shard_bytes = 262144ULL;
    std::string run_id = "smoke_harness";
    std::string out_dir;
    int pin_cpu = -1;
};

bool parse_cli(int argc, char** argv, CliArgs& cli) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--smoke") {
            cli.smoke = true;
        } else if (a == "--threads" && i + 1 < argc) {
            if (!parse_strict_int<uint32_t>(argv[++i], cli.threads) || cli.threads == 0U || cli.threads > 1024U) {
                std::fprintf(stderr, "[lynx_bench_harness] Invalid --threads value\n");
                return false;
            }
        } else if (a == "--reps" && i + 1 < argc) {
            if (!parse_strict_int<uint32_t>(argv[++i], cli.reps) || cli.reps == 0U || cli.reps > 100000U) {
                std::fprintf(stderr, "[lynx_bench_harness] Invalid --reps value\n");
                return false;
            }
        } else if (a == "--shard-bytes" && i + 1 < argc) {
            if (!parse_strict_int<uint64_t>(argv[++i], cli.shard_bytes) || cli.shard_bytes == 0ULL) {
                std::fprintf(stderr, "[lynx_bench_harness] Invalid --shard-bytes value\n");
                return false;
            }
        } else if (a == "--run-id" && i + 1 < argc) {
            cli.run_id = argv[++i];
        } else if (a == "--out-dir" && i + 1 < argc) {
            cli.out_dir = argv[++i];
        } else if (a == "--pin-cpu" && i + 1 < argc) {
            if (!parse_strict_int<int>(argv[++i], cli.pin_cpu) || cli.pin_cpu < 0) {
                std::fprintf(stderr, "[lynx_bench_harness] Invalid --pin-cpu value\n");
                return false;
            }
        } else if (a == "--help" || a == "-h") {
            std::printf(
                "Usage: %s [--smoke] [--threads N] [--reps N] [--shard-bytes B] [--run-id ID] [--out-dir DIR] [--pin-cpu N]\n",
                argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "[lynx_bench_harness] Unknown arg: %s\n", a.c_str());
            return false;
        }
    }
    return true;
}

const char* lynx_isa_label(LynxCpuIsa isa) noexcept {
    switch (isa) {
        case LYNX_ISA_SCALAR:      return "SCALAR";
        case LYNX_ISA_SSSE3:       return "SSSE3";
        case LYNX_ISA_AVX2:        return "AVX2";
        case LYNX_ISA_AVX2_GFNI:   return "AVX2_GFNI";
        case LYNX_ISA_AVX512:      return "AVX512";
        case LYNX_ISA_AVX512_GFNI: return "AVX512_GFNI";
        case LYNX_ISA_NEON:        return "NEON";
        default:                   return "AUTO";
    }
}

} // namespace

int main(int argc, char** argv) {
    CliArgs cli;
    if (!parse_cli(argc, argv, cli)) {
        return 2;
    }

    const std::vector<int> allowed_cpus = discover_allowed_cpus();
    const uint32_t max_threads = std::min<uint32_t>(cli.threads, static_cast<uint32_t>(allowed_cpus.size()));
    const int main_cpu = (cli.pin_cpu >= 0) ? cli.pin_cpu : allowed_cpus[0];
    if (!pin_thread_to_cpu(main_cpu)) {
        std::fprintf(stderr, "[lynx_bench_harness] Failed to pin main thread to CPU %d\n", main_cpu);
        return 2;
    }

    if (lynx_abi_version() != LYNX_ABI_VERSION) {
        std::fprintf(stderr, "[lynx_bench_harness] ABI version mismatch\n");
        return 2;
    }
    if (!verify_dual_io_spec_anchors()) {
        return 2;
    }

    // Run positive-control 0-malloc hot-path audit on live lynx C11 entry points.
    const size_t xor_bytes = static_cast<size_t>(align_shard_up(cli.shard_bytes, 64ULL));
    if (xor_bytes == 0U) {
        std::fprintf(stderr, "[lynx_bench_harness] xor_bytes must be > 0\n");
        return 2;
    }
    AlignedBuffer buf_a;
    AlignedBuffer buf_b;
    AlignedBuffer buf_out;
    if (!buf_a.allocate(xor_bytes, 64U) || !buf_b.allocate(xor_bytes, 64U) || !buf_out.allocate(xor_bytes, 64U)) {
        return 2;
    }
    fill_deterministic_payload(buf_a.data(), xor_bytes, kMasterSeed, kStreamPayloadFill, 1ULL);
    fill_deterministic_payload(buf_b.data(), xor_bytes, kMasterSeed, kStreamPayloadFill, 2ULL);
    buf_out.poison(0xEE);

    const AllocAuditResult audit = run_positive_control_zero_malloc_audit(
        buf_a.data(), buf_b.data(), buf_out.data(), xor_bytes);
    if (audit.hooks_compiled) {
        if (audit.alloc_control_count != 3ULL ||
            audit.alloc_control_malloc != 1ULL ||
            audit.alloc_control_aligned_alloc != 1ULL ||
            audit.alloc_control_aligned_new != 1ULL ||
            audit.hot_path_alloc_count != 0ULL ||
            audit.hot_path_mmap_sbrk_count != 0ULL) {
            std::fprintf(
                stderr,
                "[lynx_bench_harness] Zero-malloc gate FAILED: control=%llu (malloc=%llu aligned_alloc=%llu aligned_new=%llu) "
                "hot_alloc=%llu hot_vm=%llu\n",
                static_cast<unsigned long long>(audit.alloc_control_count),
                static_cast<unsigned long long>(audit.alloc_control_malloc),
                static_cast<unsigned long long>(audit.alloc_control_aligned_alloc),
                static_cast<unsigned long long>(audit.alloc_control_aligned_new),
                static_cast<unsigned long long>(audit.hot_path_alloc_count),
                static_cast<unsigned long long>(audit.hot_path_mmap_sbrk_count));
            return 2;
        }
    } else {
        if (lynx_xor_diff(buf_a.data(), buf_b.data(), buf_out.data(), xor_bytes) != LYNX_SUCCESS) {
            return 2;
        }
    }
    for (size_t i = 0U; i < xor_bytes; ++i) {
        if (buf_out.data()[i] != static_cast<uint8_t>(buf_a.data()[i] ^ buf_b.data()[i])) {
            std::fprintf(stderr, "[lynx_bench_harness] xor_diff verification mismatch at %zu\n", i);
            return 2;
        }
    }

    CsvFileWriter w1;
    CsvFileWriter w2;
    CsvFileWriter w5;
    if (!cli.out_dir.empty()) {
        if (!w1.open(cli.out_dir + "/axis1_io_extents_obs.csv", axis1_header(), false) ||
            !w2.open(cli.out_dir + "/axis2_rebuild_walltime_obs.csv", axis2_header(), false) ||
            !w5.open(cli.out_dir + "/axis5_encode_memory_obs.csv", axis5_header(), false)) {
            std::fprintf(stderr, "[lynx_bench_harness] Failed to open CSV files in %s\n", cli.out_dir.c_str());
            return 2;
        }
    }

    // Measure 1T and MT (up to max_threads within allowed CPU affinity) lynx_xor_diff goodput
    // and emit paired MEASURED + DERIVED model observations satisfying BENCHMARK_SPEC.md section 6!
    const std::string isa_str = lynx_isa_label(lynx_detected_isa());
    const std::vector<uint32_t> thread_sweep = (max_threads > 1U)
        ? std::vector<uint32_t>{1U, max_threads}
        : std::vector<uint32_t>{1U};

    uint64_t obs1_seq = 0ULL;
    uint64_t obs2_seq = 0ULL;
    uint64_t obs5_seq = 0ULL;

    // Reference Axis 1 dual-metric row emission across ALL 80 nodes (0..63 data, 64..79 parity)
    // for 64+16 GROUPED_DFT G4 at 13,824,000 B using actual multi-run Gray-bucket intervals!
    if (w1.is_open()) {
        const uint64_t s_exact = 13824000ULL;
        const uint64_t sub_len = s_exact / 3375ULL; // 4096 B exact
        std::vector<uint32_t> slot_of_w[4];
        build_dft_g4_gray_tables(slot_of_w);
        HelperIoStats g4_pair_stats[4][4]{};
        for (uint32_t a_star = 0U; a_star < 4U; ++a_star) {
            for (uint32_t a_help = 0U; a_help < 4U; ++a_help) {
                if (a_help == a_star) {
                    g4_pair_stats[a_star][a_help] =
                        compute_helper_io_stats(0U, {ByteInterval{0ULL, s_exact}}, 4096U, 0ULL, 0ULL, 131072ULL);
                } else {
                    const std::vector<ByteInterval> ivs =
                        build_dft_g4_partial_intervals(slot_of_w, a_star, a_help, sub_len);
                    g4_pair_stats[a_star][a_help] =
                        compute_helper_io_stats(0U, ivs, 4096U, 0ULL, 0ULL, 131072ULL);
                }
            }
        }
        for (uint32_t target = 0U; target < 80U; ++target) {
            const uint32_t g_target = target / 20U;
            const std::string fmask = single_node_failure_mask(target);
            for (uint32_t h = 0U; h < 80U; ++h) {
                if (h == target) {
                    continue;
                }
                const uint32_t g_h = h / 20U;
                HelperIoStats hst = g4_pair_stats[g_target][g_h];
                hst.helper_node = h;
                CommonKey ck;
                ck.run_id = cli.run_id;
                ck.cell_id = canonical_cell_id("64+16", s_exact);
                ck.observation_id = "ax1_harness_" + std::to_string(++obs1_seq);
                ck.axis = 1U;
                ck.geometry = "64+16";
                ck.k = 64U;
                ck.n = 80U;
                ck.r_total = 16U;
                ck.r_global = 16U;
                ck.s_requested_bytes = s_exact;
                ck.s_effective_bytes = s_exact;
                ck.s_allocated_bytes = s_exact;
                ck.codec_id = "lynx";
                ck.adapter_variant = "lynx_io_planner_model";
                ck.profile_id = "202";
                ck.layout_id = "5";
                ck.field_id = "GF256_0x11B";
                ck.alpha = 3375U;
                ck.isa_actual = isa_str;
                ck.cache_regime = "io_geometry";
                ck.failure_mask = fmask;
                ck.failure_class = "single";
                ck.target_node = static_cast<int32_t>(target);
                ck.target_group = static_cast<int32_t>(g_target);
                ck.evidence_kind = "MODEL";
                ck.model_id = "dft_g4_gray_bucket_4k";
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

    // Build matched-size 2+1 XOR microprobe I/O summary (exact same xor_bytes as the timed kernel!).
    TargetRepairIoSummary xor_io{};
    xor_io.target_node = 0U;
    for (uint32_t h = 1U; h <= 2U; ++h) {
        const HelperIoStats hst = compute_helper_io_stats(h, {ByteInterval{0ULL, xor_bytes}}, 4096U, 0ULL, 0ULL, 131072ULL);
        xor_io.helpers.push_back(hst);
        xor_io.logical_bytes += hst.logical_bytes;
        xor_io.sector_4k_bytes += hst.sector_4k_bytes;
        xor_io.coalesced_bytes += hst.coalesced_bytes;
        xor_io.overread_bytes += hst.overread_bytes;
        xor_io.max_extents_coalesced = std::max(xor_io.max_extents_coalesced, hst.extents_coalesced);
        ++xor_io.helper_count;
    }

    const uint64_t llc_bytes = discover_llc_bytes();

    for (uint32_t nt : thread_sweep) {
        std::vector<int> worker_cpus;
        worker_cpus.reserve(nt);
        if (nt == 1U) {
            worker_cpus.push_back(main_cpu);
        } else {
            for (uint32_t w = 0U; w < nt; ++w) {
                worker_cpus.push_back(allowed_cpus[w % allowed_cpus.size()]);
            }
        }
        const uint32_t min_w_ccd = min_workers_per_l3_domain(worker_cpus);
        const uint64_t distinct_per_rep = static_cast<uint64_t>(nt) * 3ULL * xor_bytes;
        const uint64_t min_ccd_distinct = static_cast<uint64_t>(min_w_ccd) * 3ULL * xor_bytes;
        const uint32_t min_cold = compute_cold_dram_pool_stripes(llc_bytes, min_ccd_distinct);
        const uint32_t pool_stripes = cli.smoke ? 1U : min_cold;
        const bool is_cold_ok = (!cli.smoke) && (pool_stripes >= 16U) &&
                                (static_cast<uint64_t>(pool_stripes) * min_ccd_distinct > 4ULL * llc_bytes);
        const std::string cache_reg = cli.smoke ? "smoke_unwarmed" : (is_cold_ok ? "cold_dram" : "warm_cache");

        std::vector<AlignedBuffer> wa(static_cast<size_t>(nt) * pool_stripes);
        std::vector<AlignedBuffer> wb(static_cast<size_t>(nt) * pool_stripes);
        std::vector<AlignedBuffer> wo(static_cast<size_t>(nt) * pool_stripes);
        std::vector<AlignedBuffer> wref(static_cast<size_t>(nt) * pool_stripes);
        for (uint32_t p = 0U; p < pool_stripes; ++p) {
            for (uint32_t w = 0U; w < nt; ++w) {
                const size_t idx = static_cast<size_t>(p) * nt + w;
                if (!wa[idx].allocate(xor_bytes, 64U) || !wb[idx].allocate(xor_bytes, 64U) ||
                    !wo[idx].allocate(xor_bytes, 64U) || !wref[idx].allocate(xor_bytes, 64U)) {
                    return 2;
                }
                fill_deterministic_payload(wa[idx].data(), xor_bytes, kMasterSeed, kStreamPayloadFill, 1000ULL + idx);
                fill_deterministic_payload(wb[idx].data(), xor_bytes, kMasterSeed, kStreamPayloadFill, 2000ULL + idx);
                for (size_t b = 0U; b < xor_bytes; ++b) {
                    wref[idx].data()[b] = static_cast<uint8_t>(wa[idx].data()[b] ^ wb[idx].data()[b]);
                }
                wo[idx].poison(0x33);
            }
        }

        const uint32_t warmups = cli.smoke ? 1U : 5U;
        const uint32_t reps = cli.smoke ? std::min<uint32_t>(cli.reps, 3U) : cli.reps;

        // Persistent worker barrier pool created ONCE outside all timed repetitions (0 pthread_join inside timing!).
        // Main thread owns slice w=0 on allowed_cpus[0]; helpers w=1..nt-1 own allowed_cpus[1..nt-1] (0 core oversubscription!).
        std::atomic<uint64_t> epoch{0ULL};
        std::atomic<uint32_t> cur_stripe{0U};
        std::atomic<uint32_t> ready_count{0U};
        std::atomic<uint32_t> done_count{0U};
        std::atomic<bool> stop_flag{false};
        std::atomic<bool> ok_all{true};
        std::atomic<bool> pin_ok{true};
        std::vector<std::thread> workers;
        if (!pin_thread_to_cpu((nt == 1U) ? main_cpu : allowed_cpus[0])) {
            std::fprintf(stderr, "[lynx_bench_harness] Failed to pin main thread for nt=%u\n", nt);
            return 2;
        }
        if (nt > 1U) {
            workers.reserve(nt - 1U);
            for (uint32_t w = 1U; w < nt; ++w) {
                workers.emplace_back([&, w]() {
                    if (!pin_thread_to_cpu(allowed_cpus[w % allowed_cpus.size()])) {
                        pin_ok.store(false, std::memory_order_relaxed);
                    }
                    ready_count.fetch_add(1U, std::memory_order_release);
                    uint64_t seen_epoch = 0ULL;
                    for (;;) {
                        uint64_t e = epoch.load(std::memory_order_acquire);
                        while (e == seen_epoch) {
                            if (stop_flag.load(std::memory_order_acquire)) {
                                return;
                            }
                            e = epoch.load(std::memory_order_acquire);
                        }
                        seen_epoch = e;
                        const size_t idx = static_cast<size_t>(cur_stripe.load(std::memory_order_relaxed)) * nt + w;
                        const LynxResult r = lynx_xor_diff(wa[idx].data(), wb[idx].data(), wo[idx].data(), xor_bytes);
                        if (r != LYNX_SUCCESS) {
                            ok_all.store(false, std::memory_order_relaxed);
                        }
                        done_count.fetch_add(1U, std::memory_order_release);
                    }
                });
            }
            while (ready_count.load(std::memory_order_acquire) < (nt - 1U)) {
            }
            if (!pin_ok.load(std::memory_order_relaxed)) {
                std::fprintf(stderr, "[lynx_bench_harness] Worker CPU pinning failed for nt=%u\n", nt);
                stop_flag.store(true, std::memory_order_release);
                for (auto& th : workers) th.join();
                return 2;
            }
        }

        auto run_once = [&](uint32_t stripe_idx) -> uint64_t {
            if (nt == 1U) {
                const uint64_t t0 = steady_now_ns();
                const LynxResult r = lynx_xor_diff(wa[stripe_idx].data(), wb[stripe_idx].data(), wo[stripe_idx].data(), xor_bytes);
                const uint64_t dt = steady_now_ns() - t0;
                if (r != LYNX_SUCCESS) {
                    std::abort();
                }
                return dt;
            }
            cur_stripe.store(stripe_idx, std::memory_order_relaxed);
            done_count.store(0U, std::memory_order_relaxed);
            const uint64_t t0 = steady_now_ns();
            epoch.fetch_add(1ULL, std::memory_order_release);
            const size_t idx0 = static_cast<size_t>(stripe_idx) * nt;
            const LynxResult r0 = lynx_xor_diff(wa[idx0].data(), wb[idx0].data(), wo[idx0].data(), xor_bytes);
            if (r0 != LYNX_SUCCESS) {
                ok_all.store(false, std::memory_order_relaxed);
            }
            while (done_count.load(std::memory_order_acquire) < (nt - 1U)) {
            }
            const uint64_t dt = steady_now_ns() - t0;
            if (!ok_all.load(std::memory_order_relaxed)) {
                std::abort();
            }
            return dt;
        };

        // Dedicated pre-timing allocation/VM audit of the live nt-thread dispatch path!
        uint32_t ring_cursor = 0U;
        AllocWindowCounts wc_dispatch{};
        {
            const uint32_t audit_slot = ring_cursor++ % pool_stripes;
            alloc_audit_begin();
            (void)run_once(audit_slot);
            wc_dispatch = alloc_audit_end();
            if (audit.hooks_compiled && (wc_dispatch.heap_allocs != 0ULL || wc_dispatch.vm_syscalls != 0ULL)) {
                std::fprintf(stderr, "[lynx_bench_harness] Hot-path dispatch audit FAILED nt=%u alloc=%llu vm=%llu\n",
                             nt, static_cast<unsigned long long>(wc_dispatch.heap_allocs),
                             static_cast<unsigned long long>(wc_dispatch.vm_syscalls));
                stop_flag.store(true, std::memory_order_release);
                for (auto& th : workers) th.join();
                return 2;
            }
            for (uint32_t w = 0U; w < nt; ++w) {
                wo[static_cast<size_t>(audit_slot) * nt + w].poison(0x33);
            }
        }

        for (uint32_t u = 0U; u < warmups; ++u) {
            const uint32_t slot = ring_cursor++ % pool_stripes;
            (void)run_once(slot);
            for (uint32_t w = 0U; w < nt; ++w) {
                wo[static_cast<size_t>(slot) * nt + w].poison(0x33);
            }
        }

        std::vector<double> ns_samples;
        ns_samples.reserve(reps);
        for (uint32_t rep = 0U; rep < reps; ++rep) {
            const uint32_t stripe_idx = ring_cursor++ % pool_stripes;
            const uint64_t dt_ns = run_once(stripe_idx);
            ns_samples.push_back(static_cast<double>(dt_ns));

            // Full byte-for-byte memcmp verification on every timed worker, then re-poison for future wrap-around!
            for (uint32_t w = 0U; w < nt; ++w) {
                const size_t idx = static_cast<size_t>(stripe_idx) * nt + w;
                if (std::memcmp(wo[idx].data(), wref[idx].data(), xor_bytes) != 0) {
                    std::fprintf(stderr, "[lynx_bench_harness] MT xor full-buffer memcmp failed on worker %u\n", w);
                    stop_flag.store(true, std::memory_order_release);
                    for (auto& th : workers) th.join();
                    return 2;
                }
            }
            const std::string kat_hex = sha256_hex_prefix_16(wo[static_cast<size_t>(stripe_idx) * nt].data(), xor_bytes);
            for (uint32_t w = 0U; w < nt; ++w) {
                wo[static_cast<size_t>(stripe_idx) * nt + w].poison(0x33);
            }

            if (w5.is_open()) {
                CommonKey ck;
                ck.run_id = cli.run_id;
                ck.cell_id = canonical_cell_id("2+1", cli.shard_bytes);
                ck.workload_block_id = "blk_" + std::to_string(rep);
                ck.observation_id = "ax5_harness_" + std::to_string(++obs5_seq);
                ck.axis = 5U;
                ck.geometry = "2+1";
                ck.k = 2U;
                ck.n = 3U;
                ck.r_total = 1U;
                ck.r_global = 1U;
                ck.s_requested_bytes = cli.shard_bytes;
                ck.s_effective_bytes = xor_bytes;
                ck.s_allocated_bytes = xor_bytes;
                ck.codec_id = "lynx";
                ck.adapter_variant = "lynx_c11_xor_diff";
                ck.profile_id = "xor_diff_micro";
                ck.layout_id = "linear";
                ck.alpha = 1U;
                ck.isa_actual = isa_str;
                ck.threads = nt;
                ck.cache_regime = cache_reg;
                ck.rep_id = rep;
                ck.failure_mask = "0";
                ck.failure_class = "encode";
                ck.evidence_kind = "MEASURED";
                char tail[320];
                if (audit.hooks_compiled) {
                    std::snprintf(
                        tail, sizeof(tail),
                        ",xor_diff_micro,warm_plan,%u,%llu,0,%llu,0,0,0,0,%llu,%llu,%llu,%llu,%llu,0,%s",
                        pool_stripes,
                        static_cast<unsigned long long>(distinct_per_rep),
                        static_cast<unsigned long long>(dt_ns),
                        static_cast<unsigned long long>(distinct_per_rep * pool_stripes),
                        static_cast<unsigned long long>(audit.alloc_control_count),
                        static_cast<unsigned long long>(wc_dispatch.heap_allocs),
                        static_cast<unsigned long long>(wc_dispatch.vm_syscalls),
                        static_cast<unsigned long long>(wc_dispatch.cumulative_requested_bytes),
                        kat_hex.c_str());
                } else {
                    std::snprintf(
                        tail, sizeof(tail),
                        ",xor_diff_micro,warm_plan,%u,%llu,0,%llu,0,0,0,0,%llu,,,,,,%s",
                        pool_stripes,
                        static_cast<unsigned long long>(distinct_per_rep),
                        static_cast<unsigned long long>(dt_ns),
                        static_cast<unsigned long long>(distinct_per_rep * pool_stripes),
                        kat_hex.c_str());
                }
                w5.write_line(format_common_key(ck) + tail);
            }

            if (w2.is_open() && nt == 1U) {
                const std::string meas_obs_id = "ax2_harness_" + std::to_string(++obs2_seq);
                CommonKey ck_m;
                ck_m.run_id = cli.run_id;
                ck_m.cell_id = canonical_cell_id("2+1", cli.shard_bytes);
                ck_m.workload_block_id = "blk_" + std::to_string(rep);
                ck_m.observation_id = meas_obs_id;
                ck_m.axis = 2U;
                ck_m.geometry = "2+1";
                ck_m.k = 2U;
                ck_m.n = 3U;
                ck_m.r_total = 1U;
                ck_m.r_global = 1U;
                ck_m.s_requested_bytes = cli.shard_bytes;
                ck_m.s_effective_bytes = xor_bytes;
                ck_m.s_allocated_bytes = xor_bytes;
                ck_m.codec_id = "lynx";
                ck_m.adapter_variant = "lynx_c11_xor_diff";
                ck_m.profile_id = "xor_diff_micro";
                ck_m.layout_id = "linear";
                ck_m.alpha = 1U;
                ck_m.isa_actual = isa_str;
                ck_m.threads = 1U;
                ck_m.cache_regime = cache_reg;
                ck_m.rep_id = rep;
                ck_m.failure_mask = "0x1";
                ck_m.failure_class = "single";
                ck_m.target_node = 0;
                ck_m.target_group = 0;
                ck_m.evidence_kind = "MEASURED";
                char tail_m[256];
                std::snprintf(
                    tail_m, sizeof(tail_m),
                    ",repair_xor_micro,warm_plan,%u,%llu,0,0,0,%llu,0,%llu,%llu,1,4096,8,131072,,,,,,,",
                    pool_stripes,
                    static_cast<unsigned long long>(3ULL * xor_bytes),
                    static_cast<unsigned long long>(dt_ns),
                    static_cast<unsigned long long>(dt_ns),
                    static_cast<unsigned long long>(xor_bytes));
                w2.write_line(format_common_key(ck_m) + tail_m);

                // Emit matched-size DERIVED rows (Gen4+25G Star and Gen5+100G Star) with strict FK linkage.
                auto emit_derived_model = [&](const DeviceNetModelParams& mp) {
                    const ModeledWalltimeUs mw = evaluate_rebuild_model(
                        xor_io, mp, xor_bytes, 1U, 0.0, static_cast<double>(dt_ns) * 1e-3, 0.0, 8U);
                    CommonKey ck_d = ck_m;
                    ck_d.observation_id = "ax2_harness_" + std::to_string(++obs2_seq);
                    ck_d.evidence_kind = "DERIVED";
                    ck_d.cpu_obs_table = "axis2_rebuild_walltime_obs.csv";
                    ck_d.cpu_obs_id = meas_obs_id;
                    ck_d.model_id = mp.model_id;
                    char tail_d[320];
                    std::snprintf(
                        tail_d, sizeof(tail_d),
                        ",repair_xor_micro,warm_plan,%u,%llu,0,0,0,%llu,0,%llu,%llu,1,4096,%u,131072,%.3f,%.3f,%.3f,%.3f,%llu,%.3f,",
                        pool_stripes,
                        static_cast<unsigned long long>(3ULL * xor_bytes),
                        static_cast<unsigned long long>(dt_ns),
                        static_cast<unsigned long long>(dt_ns),
                        static_cast<unsigned long long>(xor_bytes),
                        mp.queue_depth,
                        mw.disk_us, mw.net_star_us, mw.wall_serial_us, mw.wall_pipe_us,
                        static_cast<unsigned long long>(mw.ppr_state_bytes), mw.wall_ppr_us);
                    w2.write_line(format_common_key(ck_d) + tail_d);
                };

                DeviceNetModelParams mp25{};
                mp25.model_id = "nvme_gen4_25g_star";
                emit_derived_model(mp25);

                DeviceNetModelParams mp100{};
                mp100.model_id = "nvme_gen5_100g_star";
                mp100.v_seq_bytes_per_sec = 7.0e9;
                mp100.i_rand_iops = 600000.0;
                mp100.l_req_sec = 60e-6;
                mp100.queue_depth = 32U;
                mp100.c_line_gbps = 100.0;
                mp100.t_rpc_sec = 20e-6;
                emit_derived_model(mp100);
            }
        }

        if (nt > 1U) {
            stop_flag.store(true, std::memory_order_release);
            for (auto& th : workers) {
                th.join();
            }
        }

        std::sort(ns_samples.begin(), ns_samples.end());
        const double p50_ns = quantile_sorted(ns_samples, 0.50);
        const double out_gbs = (p50_ns > 0.0)
                                   ? (static_cast<double>(nt) * static_cast<double>(cli.shard_bytes) / p50_ns)
                                   : 0.0;
        // Effective memory traffic for out = a ^ b is 3 * nt * xor_bytes (2 reads + 1 write).
        const double eff_mem_bw_gbs =
            (p50_ns > 0.0) ? (3.0 * static_cast<double>(nt) * static_cast<double>(xor_bytes) / p50_ns) : 0.0;
        const double ref_roofline_gbs = (nt == 1U) ? 65.0 : 320.0;
        const double roofline_pct = (ref_roofline_gbs > 0.0) ? (100.0 * eff_mem_bw_gbs / ref_roofline_gbs) : 0.0;
        std::printf(
            "[lynx_bench_harness] lynx_xor_diff T=%u S=%llu isa=%s p50=%.2f us output_goodput=%.3f GB/s "
            "mem_bw=%.2f GB/s (%.1f%% of %.0f GB/s ref roofline)\n",
            nt, static_cast<unsigned long long>(cli.shard_bytes), isa_str.c_str(),
            p50_ns * 1e-3, out_gbs, eff_mem_bw_gbs, roofline_pct, ref_roofline_gbs);
    }

    if (!w1.close_checked() || !w2.close_checked() || !w5.close_checked()) {
        std::fprintf(stderr, "[lynx_bench_harness] CSV write/flush/close error\n");
        return 2;
    }

    if (audit.hooks_compiled) {
        std::printf(
            "[lynx_bench_harness] PASS dual_io_anchors=1 alloc_wrap=1 alloc_control=%llu hot_alloc=%llu hot_vm=%llu\n",
            static_cast<unsigned long long>(audit.alloc_control_count),
            static_cast<unsigned long long>(audit.hot_path_alloc_count),
            static_cast<unsigned long long>(audit.hot_path_mmap_sbrk_count));
    } else {
        std::printf("[lynx_bench_harness] PASS dual_io_anchors=1 alloc_wrap=0 alloc_control=NA hot_alloc=NA hot_vm=NA\n");
    }
    return 0;
}
