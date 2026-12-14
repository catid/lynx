#include "lynx_bench_gf256.hpp"
#include "lynx_bench_io_metrics.hpp"
#include "lynx_bench_prng.hpp"
#include "lynx_bench_schema.hpp"

#ifndef LYNX_BENCH_HAS_ISAL
#define LYNX_BENCH_HAS_ISAL 0
#endif

#if LYNX_BENCH_HAS_ISAL
#if defined(LYNX_ISAL_HEADER_SUBDIR) && LYNX_ISAL_HEADER_SUBDIR
#include <isa-l/erasure_code.h>
#else
#include <erasure_code.h>
#endif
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

// Algebraic self-test independent of libisal installation:
// 1. Verifies why gf_gen_rs_matrix (ISA-L Vandermonde over 0x11D) is SINGULAR on 64+16 when
//    data shards {0, 51} are erased and surviving parity rows {0, 5} are selected (51 * 5 = 255 -> 2^255 == 1).
// 2. Verifies that gf_gen_cauchy1_matrix (Cauchy 1 / (i ^ j)) is strictly nonsingular on the exact same pattern.
// 3. Verifies isal_azure_lrc Parity-Split Normalized Cauchy (rows 1..h of [K+h+1, K] Cauchy) avoids unit-row-0
//    collapse and achieves d_min = h + 2 on (12, 2, 2).
bool verify_isal_matrix_contracts() {
    Gf256Field gf11d(0x11DU);

    // Build generator powers 2^e in GF(2^8) 0x11D (matching ISA-L gf_gen_rs_matrix).
    uint8_t exp2[512];
    uint8_t cur = 1U;
    for (size_t e = 0U; e < 512U; ++e) {
        exp2[e] = cur;
        cur = gf11d.mul(cur, 2U);
    }

    // Check ISA-L Vandermonde submatrix for erased data {0, 51} and parity rows {0, 5}:
    // Row 0 of parity: all 1s -> [1, 1]; Row 5 of parity: (2^5)^c -> [exp2[0], exp2[5*51 = 255] = 1] -> [1, 1] -> det == 0!
    const uint8_t v00 = 1U;
    const uint8_t v01 = 1U;
    const uint8_t v50 = exp2[(5U * 0U) % 255U];
    const uint8_t v51 = exp2[(5U * 51U) % 255U];
    const uint8_t vand_det = static_cast<uint8_t>(gf11d.mul(v00, v51) ^ gf11d.mul(v01, v50));
    if (vand_det != 0U) {
        std::fprintf(stderr, "[bench_adapter_isal] Expected 64+16 Vandermonde singularity (det=0), got %u\n", vand_det);
        return false;
    }

    // Check Cauchy matrix (1 / (row ^ col), row in [64..79], col in [0..63]) on exact same {0, 51} x {0, 5}:
    const uint8_t c00 = gf11d.inv(static_cast<uint8_t>(64U ^ 0U));
    const uint8_t c01 = gf11d.inv(static_cast<uint8_t>(64U ^ 51U));
    const uint8_t c50 = gf11d.inv(static_cast<uint8_t>(69U ^ 0U));
    const uint8_t c51 = gf11d.inv(static_cast<uint8_t>(69U ^ 51U));
    const uint8_t cauchy_det = static_cast<uint8_t>(gf11d.mul(c00, c51) ^ gf11d.mul(c01, c50));
    if (cauchy_det == 0U) {
        std::fprintf(stderr, "[bench_adapter_isal] Cauchy 64+16 minor unexpectedly singular!\n");
        return false;
    }

    // Verify Parity-Split Normalized Cauchy Azure-LRC on (12, 2, 2) using rows 1..h (h=2) of [K+h+1, K] Cauchy:
    // Every 3-node erasure across 16 nodes must have full column rank 3 (d_min = h + 2 = 4!).
    const uint32_t k = 12U;
    const uint32_t l = 2U;
    const uint32_t h = 2U;
    const uint32_t n = 16U;
    std::vector<std::vector<uint8_t>> cols(n, std::vector<uint8_t>(l + h, 0U));
    // Data nodes 0..11: local group g = i / 6, global rows r in {1, 2} of [15, 12] Cauchy (normalized by row 0 = 1/(12^i)).
    for (uint32_t i = 0U; i < k; ++i) {
        cols[i][i / 6U] = 1U;
        const uint8_t norm0 = gf11d.inv(static_cast<uint8_t>(k ^ i));
        for (uint32_t r = 0U; r < h; ++r) {
            const uint8_t raw = gf11d.inv(static_cast<uint8_t>((k + 1U + r) ^ i));
            cols[i][l + r] = gf11d.div(raw, norm0);
        }
    }
    // Local parities 12, 13 (data-only Azure groups) and global parities 14, 15.
    cols[12][0] = 1U;
    cols[13][1] = 1U;
    cols[14][2] = 1U;
    cols[15][3] = 1U;

    std::vector<uint8_t> sub((l + h) * 3U, 0U);
    for (uint32_t a = 0U; a < n; ++a) {
        for (uint32_t b = a + 1U; b < n; ++b) {
            for (uint32_t c = b + 1U; c < n; ++c) {
                for (uint32_t row = 0U; row < l + h; ++row) {
                    sub[row * 3U + 0U] = cols[a][row];
                    sub[row * 3U + 1U] = cols[b][row];
                    sub[row * 3U + 2U] = cols[c][row];
                }
                if (gf11d.matrix_rank(sub, l + h, 3U) < 3U) {
                    std::fprintf(stderr, "[bench_adapter_isal] Parity-Split Cauchy (12,2,2) failed d_min=4 at (%u,%u,%u)\n",
                                 a, b, c);
                    return false;
                }
            }
        }
    }
    return true;
}

struct CliArgs {
    bool smoke = false;
    std::string run_id = "smoke_isal";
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
                std::fprintf(stderr, "[bench_adapter_isal] Invalid --pin-cpu value\n");
                return false;
            }
        } else if (a == "--help" || a == "-h") {
            std::printf("Usage: %s [--smoke] [--run-id ID] [--out-axis1 CSV] [--out-axis2 CSV] [--out-axis5 CSV] [--pin-cpu N]\n",
                        argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "[bench_adapter_isal] Unknown arg: %s\n", a.c_str());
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
        std::fprintf(stderr, "[bench_adapter_isal] Failed to pin thread to CPU %d\n", cpu);
        return 2;
    }

    if (!verify_isal_matrix_contracts()) {
        return 2;
    }

    CsvFileWriter w1;
    CsvFileWriter w2;
    CsvFileWriter w5;
    if (!w1.open(cli.out_axis1, axis1_header(), false) ||
        !w2.open(cli.out_axis2, axis2_header(), false) ||
        !w5.open(cli.out_axis5, axis5_header(), false)) {
        std::fprintf(stderr, "[bench_adapter_isal] Failed to open CSV outputs\n");
        return 2;
    }

#if !LYNX_BENCH_HAS_ISAL
    std::printf(
        "[bench_adapter_isal] matrix_contracts=PASS (64+16 Vandermonde singularity confirmed; Cauchy nonsingular; "
        "Parity-Split Cauchy (12,2,2) d_min=4 560/560 triples PASS) | libisal=not_installed\n");
    if (w5.is_open()) {
        CommonKey ck;
        ck.run_id = cli.run_id;
        ck.cell_id = canonical_cell_id("16+4", 262144ULL);
        ck.observation_id = "ax5_isal_1";
        ck.axis = 5U;
        ck.geometry = "16+4";
        ck.k = 16U;
        ck.n = 20U;
        ck.r_total = 4U;
        ck.r_global = 4U;
        ck.s_requested_bytes = 262144ULL;
        ck.s_effective_bytes = 262144ULL;
        ck.s_allocated_bytes = 262144ULL;
        ck.codec_id = "isal_rs";
        ck.adapter_variant = "isal_cauchy_gf256";
        ck.profile_id = "rs_alpha1";
        ck.layout_id = "linear";
        ck.field_id = "GF256_0x11D";
        ck.isa_actual = "NONE";
        ck.cache_regime = cli.smoke ? "smoke_unwarmed" : "warm_cache";
        ck.failure_mask = "0";
        ck.failure_class = "encode";
        ck.evidence_kind = "MEASURED";
        ck.status = "UNSUPPORTED";
        ck.unsupported_reason = "not_installed";
        w5.write_line(format_common_key(ck) + ",encode,warm_plan,0,0,0,0,0,0,0,0,0,,,,,,");
    }
    if (!w1.close_checked() || !w2.close_checked() || !w5.close_checked()) {
        std::fprintf(stderr, "[bench_adapter_isal] Failed to flush/close CSV outputs\n");
        return 2;
    }
    return 0;
#else
    struct GeomSpec {
        const char* name;
        uint32_t k;
        uint32_t r;
        uint64_t s_req;
    };
    const std::vector<GeomSpec> geoms = {
        {"8+2", 8U, 2U, 65536ULL},
        {"10+4", 10U, 4U, 262144ULL},
        {"16+4", 16U, 4U, 262144ULL},
        {"64+16", 64U, 16U, 65536ULL}
    };

    uint64_t obs2 = 0ULL;
    uint64_t obs5 = 0ULL;
    uint32_t verified = 0U;

    for (const auto& gs : geoms) {
        const uint32_t m = gs.k + gs.r;
        const uint64_t s_eff = align_shard_up(gs.s_req, 64ULL);

        std::vector<uint8_t> encode_mat(static_cast<size_t>(m) * gs.k, 0U);
        // Strictly use gf_gen_cauchy1_matrix (never singular gf_gen_rs_matrix on 64+16!).
        gf_gen_cauchy1_matrix(encode_mat.data(), static_cast<int>(m), static_cast<int>(gs.k));

        std::vector<uint8_t> g_tbls(static_cast<size_t>(gs.k) * gs.r * 32U, 0U);
        const uint64_t p0 = steady_now_ns();
        ec_init_tables(static_cast<int>(gs.k), static_cast<int>(gs.r), &encode_mat[static_cast<size_t>(gs.k) * gs.k], g_tbls.data());
        const uint64_t plan_ns = steady_now_ns() - p0;

        std::vector<AlignedBuffer> data_bufs(gs.k);
        std::vector<AlignedBuffer> par_bufs(gs.r);
        std::vector<uint8_t*> data_ptrs(gs.k, nullptr);
        std::vector<uint8_t*> par_ptrs(gs.r, nullptr);
        for (uint32_t i = 0U; i < gs.k; ++i) {
            if (!data_bufs[i].allocate(static_cast<size_t>(s_eff), 64U)) return 2;
            fill_deterministic_payload(data_bufs[i].data(), static_cast<size_t>(s_eff), kMasterSeed, kStreamPayloadFill, i);
            data_ptrs[i] = data_bufs[i].data();
        }
        for (uint32_t j = 0U; j < gs.r; ++j) {
            if (!par_bufs[j].allocate(static_cast<size_t>(s_eff), 64U)) return 2;
            par_bufs[j].poison(0x99);
            par_ptrs[j] = par_bufs[j].data();
        }

        const uint64_t e0 = steady_now_ns();
        ec_encode_data(static_cast<int>(s_eff), static_cast<int>(gs.k), static_cast<int>(gs.r),
                       g_tbls.data(), data_ptrs.data(), par_ptrs.data());
        const uint64_t enc_ns = steady_now_ns() - e0;

        // Decode data shard 0 using surviving data[1..k-1] + parity[0].
        std::vector<uint8_t> dec_sub(static_cast<size_t>(gs.k) * gs.k, 0U);
        std::vector<uint8_t> dec_inv(static_cast<size_t>(gs.k) * gs.k, 0U);
        for (uint32_t i = 0U; i < gs.k - 1U; ++i) {
            std::memcpy(&dec_sub[static_cast<size_t>(i) * gs.k], &encode_mat[static_cast<size_t>(i + 1U) * gs.k], gs.k);
        }
        std::memcpy(&dec_sub[static_cast<size_t>(gs.k - 1U) * gs.k], &encode_mat[static_cast<size_t>(gs.k) * gs.k], gs.k);
        if (gf_invert_matrix(dec_sub.data(), dec_inv.data(), static_cast<int>(gs.k)) != 0) {
            std::fprintf(stderr, "[bench_adapter_isal] gf_invert_matrix failed geom=%s\n", gs.name);
            return 2;
        }
        std::vector<uint8_t> dec_tbls(static_cast<size_t>(gs.k) * 32U, 0U);
        ec_init_tables(static_cast<int>(gs.k), 1, dec_inv.data(), dec_tbls.data());

        std::vector<uint8_t*> surv_ptrs(gs.k, nullptr);
        for (uint32_t i = 0U; i < gs.k - 1U; ++i) {
            surv_ptrs[i] = data_bufs[i + 1U].data();
        }
        surv_ptrs[gs.k - 1U] = par_bufs[0].data();
        AlignedBuffer rec0;
        if (!rec0.allocate(static_cast<size_t>(s_eff), 64U)) return 2;
        rec0.poison(0x44);
        uint8_t* rec_arr[1] = {rec0.data()};

        const uint64_t d0 = steady_now_ns();
        ec_encode_data(static_cast<int>(s_eff), static_cast<int>(gs.k), 1, dec_tbls.data(), surv_ptrs.data(), rec_arr);
        const uint64_t dec_ns = steady_now_ns() - d0;

        if (std::memcmp(rec0.data(), data_bufs[0].data(), static_cast<size_t>(s_eff)) != 0) {
            std::fprintf(stderr, "[bench_adapter_isal] decode mismatch geom=%s\n", gs.name);
            return 2;
        }
        ++verified;

        if (w5.is_open()) {
            const std::string kat_hex = sha256_hex_prefix_16(par_bufs[0].data(), static_cast<size_t>(s_eff));
            CommonKey ck;
            ck.run_id = cli.run_id;
            ck.cell_id = canonical_cell_id(gs.name, gs.s_req);
            ck.observation_id = "ax5_isal_" + std::to_string(++obs5);
            ck.axis = 5U;
            ck.geometry = gs.name;
            ck.k = gs.k;
            ck.n = m;
            ck.r_total = gs.r;
            ck.r_global = gs.r;
            ck.s_requested_bytes = gs.s_req;
            ck.s_effective_bytes = s_eff;
            ck.s_allocated_bytes = s_eff;
            ck.codec_id = "isal_rs";
            ck.adapter_variant = "isal_cauchy_gf256";
            ck.profile_id = "rs_alpha1";
            ck.layout_id = "linear";
            ck.field_id = "GF256_0x11D";
            ck.isa_actual = "ISAL_AUTO";
            ck.cache_regime = cli.smoke ? "smoke_unwarmed" : "warm_cache";
            ck.failure_mask = "0";
            ck.failure_class = "encode";
            ck.evidence_kind = "MEASURED";
            char tail[256];
            std::snprintf(
                tail, sizeof(tail),
                ",encode,warm_plan,1,%llu,%llu,%llu,0,0,0,%llu,%llu,,,,,,%s",
                static_cast<unsigned long long>(static_cast<uint64_t>(m) * s_eff),
                static_cast<unsigned long long>(plan_ns),
                static_cast<unsigned long long>(enc_ns),
                static_cast<unsigned long long>(g_tbls.size()),
                static_cast<unsigned long long>(g_tbls.size()),
                kat_hex.c_str());
            w5.write_line(format_common_key(ck) + tail);
        }
        if (w2.is_open()) {
            CommonKey ck;
            ck.run_id = cli.run_id;
            ck.cell_id = canonical_cell_id(gs.name, gs.s_req);
            ck.observation_id = "ax2_isal_" + std::to_string(++obs2);
            ck.axis = 2U;
            ck.geometry = gs.name;
            ck.k = gs.k;
            ck.n = m;
            ck.r_total = gs.r;
            ck.r_global = gs.r;
            ck.s_requested_bytes = gs.s_req;
            ck.s_effective_bytes = s_eff;
            ck.s_allocated_bytes = s_eff;
            ck.codec_id = "isal_rs";
            ck.adapter_variant = "isal_cauchy_gf256";
            ck.profile_id = "rs_alpha1";
            ck.layout_id = "linear";
            ck.field_id = "GF256_0x11D";
            ck.isa_actual = "ISAL_AUTO";
            ck.cache_regime = cli.smoke ? "smoke_unwarmed" : "warm_cache";
            ck.failure_mask = "0x1";
            ck.failure_class = "single";
            ck.target_node = 0;
            ck.target_group = 0;
            ck.evidence_kind = "MEASURED";
            char tail[256];
            std::snprintf(
                tail, sizeof(tail),
                ",repair_single,warm_plan,1,%llu,%llu,0,0,%llu,0,%llu,%llu,1,4096,8,131072,,,,,,,",
                static_cast<unsigned long long>(static_cast<uint64_t>(gs.k + 1U) * s_eff),
                static_cast<unsigned long long>(plan_ns),
                static_cast<unsigned long long>(dec_ns),
                static_cast<unsigned long long>(dec_ns),
                static_cast<unsigned long long>(s_eff));
            w2.write_line(format_common_key(ck) + tail);
        }
        std::printf("[bench_adapter_isal] geom=%-5s isa=ISAL_AUTO verified=1\n", gs.name);
    }

    if (!w1.close_checked() || !w2.close_checked() || !w5.close_checked()) {
        std::fprintf(stderr, "[bench_adapter_isal] Failed to flush/close CSV outputs\n");
        return 2;
    }
    std::printf("[bench_adapter_isal] PASS matrix_contracts=1 verified=%u\n", verified);
    return 0;
#endif
}
