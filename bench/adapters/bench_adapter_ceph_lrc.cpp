#include "lynx_bench_ceph_lrc.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using namespace lynx_bench;

struct CliArgs {
    bool smoke = false;
    bool allow_scalar = false;
    std::string run_id = "smoke_ceph_lrc";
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
                std::fprintf(stderr, "[bench_adapter_ceph_lrc] Invalid --pin-cpu value\n");
                return false;
            }
        } else if (a == "--help" || a == "-h") {
            std::printf("Usage: %s [--smoke] [--allow-scalar] [--run-id ID] [--out-axis1 CSV] [--out-axis2 CSV] [--out-axis5 CSV] [--pin-cpu N]\n",
                        argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "[bench_adapter_ceph_lrc] Unknown arg: %s\n", a.c_str());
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
        std::fprintf(stderr, "[bench_adapter_ceph_lrc] Failed to pin thread to CPU %d\n", cpu);
        return 2;
    }
    const IsalEcEngine& isal = global_isal_engine();
    if (!isal.verify_self_test(cli.allow_scalar) || !verify_ceph_d_h_plus_1_reference()) {
        return 2;
    }

    CsvFileWriter w1;
    CsvFileWriter w2;
    CsvFileWriter w5;
    if (!w1.open(cli.out_axis1, axis1_header(), false) ||
        !w2.open(cli.out_axis2, axis2_header(), false) ||
        !w5.open(cli.out_axis5, axis5_header(), false)) {
        std::fprintf(stderr, "[bench_adapter_ceph_lrc] Failed to open CSV outputs\n");
        return 2;
    }

    uint64_t obs1 = 0ULL;
    uint64_t obs2 = 0ULL;
    uint64_t obs5 = 0ULL;
    uint32_t verified_repairs = 0U;
    if (!run_ceph_lrc_isal_suite(
            cli.smoke, cli.run_id, w1, w2, w5, obs1, obs2, obs5, verified_repairs, "bench_adapter_ceph_lrc")) {
        return 2;
    }

    if (!w1.close_checked() || !w2.close_checked() || !w5.close_checked()) {
        std::fprintf(stderr, "[bench_adapter_ceph_lrc] Failed to flush/close CSV outputs\n");
        return 2;
    }
    std::printf("[bench_adapter_ceph_lrc] PASS isa=%s (%s) ceph_d_h_plus_1_4geoms=1 repairs=%u\n",
                isal.active_tier_label(), isal.linkage_mode(), verified_repairs);
    return 0;
}
