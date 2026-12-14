#include "lynx/lynx.h"

#include "lynx_bench_io_metrics.hpp"
#include "lynx_bench_prng.hpp"
#include "lynx_bench_schema.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace lynx_bench;

const char* isa_to_str(LynxCpuIsa isa) noexcept {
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

std::string hash_to_hex(const lynx_hash_t& h, size_t nbytes = 8U) {
    static const char kHex[] = "0123456789abcdef";
    std::string s;
    const size_t limit = (nbytes > LYNX_HASH_BYTES) ? LYNX_HASH_BYTES : nbytes;
    s.reserve(limit * 2U);
    for (size_t i = 0U; i < limit; ++i) {
        s.push_back(kHex[(h.bytes[i] >> 4U) & 0xFU]);
        s.push_back(kHex[h.bytes[i] & 0xFU]);
    }
    return s;
}

struct ProfileProbe {
    const char* geometry;
    LynxCode family;
    LynxProfile profile;
    LynxLayout layout;
    uint32_t k;
    uint32_t r;
    uint32_t l;
    uint64_t shard_bytes;
};

struct CliArgs {
    bool smoke = false;
    std::string run_id = "smoke_lynx";
    std::string out_axis1;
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
        } else if (a == "--out-axis5" && i + 1 < argc) {
            cli.out_axis5 = argv[++i];
        } else if (a == "--pin-cpu" && i + 1 < argc) {
            cli.pin_cpu = static_cast<int>(std::strtol(argv[++i], nullptr, 10));
        } else if (a == "--help" || a == "-h") {
            std::printf("Usage: %s [--smoke] [--run-id ID] [--out-axis1 CSV] [--out-axis5 CSV] [--pin-cpu N]\n",
                        argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "[bench_adapter_lynx] Unknown arg: %s\n", a.c_str());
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
    (void)pin_thread_to_cpu(cpu);

    if (lynx_abi_version() != LYNX_ABI_VERSION) {
        std::fprintf(stderr, "[bench_adapter_lynx] ABI mismatch: got 0x%08x\n", lynx_abi_version());
        return 2;
    }

    const LynxCpuIsa detected = lynx_detected_isa();
    std::printf("[bench_adapter_lynx] abi=0x%08x detected_isa=%s cpu=%d\n",
                lynx_abi_version(), isa_to_str(detected), cpu);

    CsvFileWriter w1;
    CsvFileWriter w5;
    if (!w1.open(cli.out_axis1, axis1_header(), false) ||
        !w5.open(cli.out_axis5, axis5_header(), false)) {
        std::fprintf(stderr, "[bench_adapter_lynx] Failed to open output CSVs\n");
        return 2;
    }

    // Exercise lynx_xor_diff bit-exactness across aligned buffers.
    {
        const size_t nbytes = 65536U;
        AlignedBuffer a;
        AlignedBuffer b;
        AlignedBuffer out;
        if (!a.allocate(nbytes) || !b.allocate(nbytes) || !out.allocate(nbytes)) {
            return 2;
        }
        fill_deterministic_payload(a.data(), nbytes, kMasterSeed, kStreamPayloadFill, 101ULL);
        fill_deterministic_payload(b.data(), nbytes, kMasterSeed, kStreamPayloadFill, 102ULL);
        out.poison(0x5AU);
        const LynxResult xr = lynx_xor_diff(a.data(), b.data(), out.data(), nbytes);
        if (xr != LYNX_SUCCESS) {
            std::fprintf(stderr, "[bench_adapter_lynx] lynx_xor_diff failed: %s\n", lynx_result_string(xr));
            return 2;
        }
        for (size_t i = 0U; i < nbytes; ++i) {
            if (out.data()[i] != static_cast<uint8_t>(a.data()[i] ^ b.data()[i])) {
                std::fprintf(stderr, "[bench_adapter_lynx] lynx_xor_diff mismatch at byte %zu\n", i);
                return 2;
            }
        }
    }

    const std::vector<ProfileProbe> probes = {
        {"10+4", LYNX_CODE_CLAY, LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR, 10U, 4U, 0U, 262144ULL},
        {"16+4", LYNX_CODE_CLAY, LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_BALANCED, 16U, 4U, 0U, 1048576ULL},
        {"10+4", LYNX_CODE_CLAY, LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 10U, 4U, 0U, 262144ULL},
        {"64+16", LYNX_CODE_WIDE, LYNX_PROFILE_CYCLIC_DFT_G4, LYNX_LAYOUT_GRAY_BUCKET, 64U, 16U, 0U, 13824000ULL},
        {"64+16", LYNX_CODE_WIDE, LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR, 64U, 16U, 0U, 262144ULL},
        {"(12,2,2)", LYNX_CODE_LRC, LYNX_LRC_MR_SUMRANK, LYNX_LAYOUT_LINEAR, 12U, 2U, 2U, 262144ULL},
        {"(16,2,4)", LYNX_CODE_LRC, LYNX_PROFILE_LRC_1BYTE_H4_ORBIT, LYNX_LAYOUT_LINEAR, 16U, 4U, 2U, 262144ULL},
        {"(16,2,4)", LYNX_CODE_LRC, LYNX_PROFILE_LRC_1BYTE_H4_SHIFT4, LYNX_LAYOUT_LINEAR, 16U, 4U, 2U, 262144ULL}
    };

    uint64_t obs_seq = 0ULL;
    uint32_t ok_described = 0U;
    uint32_t phase0_stubs = 0U;

    for (const auto& p : probes) {
        lynx_config_t cfg{};
        cfg.struct_size = sizeof(cfg);
        cfg.family = p.family;
        cfg.profile = p.profile;
        cfg.layout = p.layout;
        cfg.layout_parameter = 0U;
        cfg.k = p.k;
        cfg.r = p.r;
        cfg.l = p.l;
        cfg.shard_bytes = p.shard_bytes;

        lynx_info_t info{};
        info.struct_size = sizeof(info);
        const LynxResult dr = lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info);
        if (dr != LYNX_SUCCESS) {
            std::fprintf(stderr, "[bench_adapter_lynx] lynx_describe failed for %s profile=%u: %s\n",
                         p.geometry, p.profile, lynx_result_string(dr));
            return 2;
        }
        ++ok_described;

        // Verify canonical wire descriptor round-trip.
        lynx_wire_header_t hdr{};
        const LynxResult ur = lynx_wire_unpack(&info.wire, &hdr);
        lynx_wire_descriptor_t repacked{};
        const LynxResult pr = (ur == LYNX_SUCCESS) ? lynx_wire_pack(&hdr, &repacked) : ur;
        if (ur != LYNX_SUCCESS || pr != LYNX_SUCCESS ||
            std::memcmp(info.wire.bytes, repacked.bytes, LYNX_WIRE_DESCRIPTOR_BYTES) != 0) {
            std::fprintf(stderr, "[bench_adapter_lynx] wire pack/unpack mismatch for profile=%u\n", p.profile);
            return 2;
        }

        // Attempt placement-constructed plan creation (succeeds once Tracks B/C/D wire kernels;
        // cleanly reports UNSUPPORTED phase0_stub on A0).
        AlignedBuffer plan_arena;
        if (info.plan_bytes > 0ULL && !plan_arena.allocate(static_cast<size_t>(info.plan_bytes), LYNX_ALIGNMENT)) {
            return 2;
        }
        LynxPlan* plan = nullptr;
        const uint64_t t0 = steady_now_ns();
        const LynxResult cr = lynx_plan_create(
            &cfg,
            nullptr,
            LYNX_ISA_AUTO,
            plan_arena.data(),
            static_cast<size_t>(info.plan_bytes),
            &plan);
        const uint64_t plan_ns = steady_now_ns() - t0;

        std::string status = "OK";
        std::string reason;
        if (cr == LYNX_UNSUPPORTED) {
            status = "UNSUPPORTED";
            reason = "phase0_stub_profile_kernel_pending";
            ++phase0_stubs;
        } else if (cr != LYNX_SUCCESS) {
            std::fprintf(stderr, "[bench_adapter_lynx] unexpected lynx_plan_create error for profile=%u: %s\n",
                         p.profile, lynx_result_string(cr));
            return 2;
        }

        if (plan) {
            lynx_plan_destroy(plan);
            plan = nullptr;
        }

        const std::string wh = hash_to_hex(info.wire_hash, 8U);
        std::printf("[bench_adapter_lynx] geom=%-8s profile=%3u layout=%u alpha=%4u n=%2u S=%8llu wire=%s status=%s%s%s\n",
                    p.geometry, p.profile, p.layout, info.alpha, info.n,
                    static_cast<unsigned long long>(p.shard_bytes), wh.c_str(),
                    status.c_str(), reason.empty() ? "" : " reason=", reason.c_str());

        if (w5.is_open()) {
            CommonKey ck;
            ck.run_id = cli.run_id;
            ck.cell_id = canonical_cell_id(p.geometry, p.shard_bytes);
            ck.observation_id = "ax5_lynx_" + std::to_string(++obs_seq);
            ck.axis = 5U;
            ck.geometry = p.geometry;
            ck.k = p.k;
            ck.n = info.n;
            ck.r_total = p.r + p.l;
            ck.r_global = p.r;
            ck.l_local = (p.l > 0U) ? static_cast<int32_t>(p.l) : -1;
            ck.s_requested_bytes = p.shard_bytes;
            ck.s_effective_bytes = align_shard_up(p.shard_bytes, info.shard_multiple);
            ck.s_allocated_bytes = ck.s_effective_bytes;
            ck.codec_id = "lynx";
            ck.adapter_variant = "lynx_c11_abi";
            ck.profile_id = std::to_string(p.profile);
            ck.layout_id = std::to_string(p.layout);
            ck.wire_hash = wh;
            ck.field_id = (info.symbol_bytes == 2U) ? "GF65536_TOWER" : "GF256_0x11B";
            ck.field_bits = info.symbol_bytes * 8U;
            ck.alpha = info.alpha;
            ck.isa_requested = "AUTO";
            ck.isa_actual = isa_to_str(info.isa);
            ck.threads = 1U;
            ck.cache_regime = cli.smoke ? "smoke_unwarmed" : "warm_cache";
            ck.failure_mask = "0";
            ck.failure_class = "encode";
            ck.evidence_kind = "MEASURED";
            ck.status = status;
            ck.unsupported_reason = reason;

            char tail[256];
            std::snprintf(
                tail,
                sizeof(tail),
                ",encode_probe,warm_plan,1,0,%llu,0,0,%llu,0,0,%llu,1,0,0,0,0,%s",
                static_cast<unsigned long long>(plan_ns),
                static_cast<unsigned long long>(info.plan_bytes),
                static_cast<unsigned long long>(info.plan_bytes),
                wh.c_str());
            w5.write_line(format_common_key(ck) + tail);
        }
    }

    std::printf("[bench_adapter_lynx] PASS described=%u phase0_stubs=%u\n", ok_described, phase0_stubs);
    return 0;
}
