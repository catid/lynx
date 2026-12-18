#include "lynx_bench_io_metrics.hpp"
#include "lynx_bench_isal.hpp"
#include "lynx_bench_prng.hpp"
#include "lynx_bench_schema.hpp"

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wpedantic"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif
#include "LESS.hh"

#if defined(LYNX_LESS_PATCH4_PUBLIC) && (LYNX_LESS_PATCH4_PUBLIC != 0)
#define LYNX_HAS_LESS_PATCH4 1
#else
#define LYNX_HAS_LESS_PATCH4 0
#endif
extern "C" {
void jerasure_matrix_encode(int k, int m, int w, int* matrix, char** data_ptrs, char** coding_ptrs, int size);
}
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace lynx_bench;

struct CachedSubStripeEncode {
    uint32_t as_k = 0U;
    uint32_t r = 0U;
    std::vector<uint32_t> data_syms;
    std::vector<uint32_t> code_syms;
    std::vector<int> mat_int;
    std::vector<uint8_t> mat_u8;
    std::vector<uint8_t> gftbls;
};

struct CachedSingleRepair {
    bool valid = false;
    uint32_t group_id = 0U;
    uint32_t as_k = 0U;
    uint32_t num_failed_syms = 0U;
    std::vector<uint32_t> helper_syms;
    std::vector<uint32_t> failed_syms;
    std::vector<int> mat_int;
    std::vector<uint8_t> mat_u8;
    std::vector<uint8_t> gftbls;
};

struct OfficialLessRunner {
    uint32_t n = 0U;
    uint32_t k = 0U;
    uint32_t r = 0U;
    uint32_t alpha = 0U;
    uint32_t w_bits = 0U;
    LESS code;
    const IsalEcEngine* isal = nullptr;
    std::string ec_lib;
    std::vector<CachedSubStripeEncode> cached_enc;
    std::vector<CachedSingleRepair> cached_rep;

    OfficialLessRunner(uint32_t n_in, uint32_t k_in, uint32_t alpha_in)
        : n(n_in),
          k(k_in),
          r(n_in - k_in),
          alpha(alpha_in),
          code(static_cast<int>(n_in), static_cast<int>(k_in), static_cast<int>(alpha_in)),
          isal(&global_isal_engine()) {
        w_bits = static_cast<uint32_t>(code.w);
        ec_lib = (w_bits == 8U) ? "ISA-L" : "Jerasure";

#if LYNX_HAS_LESS_PATCH4
        // Build Patch-4 precomputed encode schedules per extended sub-stripe (0 .. alpha-1),
        // matching LESS::encodeData() exact _layout / _symbolGroups ordering.
        cached_enc.resize(alpha);
        for (uint32_t es = 0U; es < alpha; ++es) {
            CachedSubStripeEncode& ce = cached_enc[es];
            const std::vector<int>& sym_grp = code._symbolGroups[es];
            const uint32_t as_n = static_cast<uint32_t>(sym_grp.size());
            ce.r = r;
            ce.as_k = as_n - r;
            for (uint32_t node_id = k; node_id < n; ++node_id) {
                ce.code_syms.push_back(static_cast<uint32_t>(code._layout[es][node_id]));
            }
            for (int sym_id : sym_grp) {
                const uint32_t usym = static_cast<uint32_t>(sym_id);
                if (std::find(ce.code_syms.begin(), ce.code_syms.end(), usym) == ce.code_syms.end()) {
                    ce.data_syms.push_back(usym);
                }
            }
            int* emat = code._ES2encodeMatrixMap[static_cast<int>(es)];
            ce.mat_int.assign(emat, emat + static_cast<size_t>(ce.as_k) * r);
            if (w_bits == 8U) {
                ce.mat_u8.resize(static_cast<size_t>(ce.as_k) * r);
                for (size_t i = 0U; i < ce.mat_u8.size(); ++i) {
                    ce.mat_u8[i] = static_cast<uint8_t>(ce.mat_int[i] & 0xFF);
                }
                isal->init_tables(ce.as_k, r, ce.mat_u8.data(), ce.gftbls);
            }
        }

        // Build Patch-4 precomputed single-node repair schedules + exact sub-packet helper sets,
        // matching LESS::decodeMultipleWithSubStripes() exact from/to indicator bitmaps & sorting.
        cached_rep.resize(n);
        for (uint32_t target = 0U; target < n; ++target) {
            CachedSingleRepair& cr = cached_rep[target];
            int grp_found = -1;
            for (int g = 0; g < code.numGroups; ++g) {
                const auto& ng = code._nodeGroups[static_cast<size_t>(g)];
                if (std::find(ng.begin(), ng.end(), static_cast<int>(target)) != ng.end()) {
                    grp_found = g;
                    break;
                }
            }
            if (grp_found < 0) {
                continue;
            }
            cr.group_id = static_cast<uint32_t>(grp_found);
            const std::vector<int>& sym_grp = code._symbolGroups[cr.group_id];
            const uint32_t as_n = static_cast<uint32_t>(sym_grp.size());
            cr.as_k = as_n - r;

            std::vector<int> from_bm(as_n, 0);
            std::vector<int> to_bm(as_n, 0);
            std::vector<std::vector<int>> helper_node_subpkts(n);
            for (uint32_t pos = 0U; pos < as_n; ++pos) {
                const int sym = sym_grp[pos];
                const uint32_t blk = static_cast<uint32_t>(sym) / alpha;
                if (blk == target) {
                    to_bm[pos] = 1;
                    cr.failed_syms.push_back(static_cast<uint32_t>(sym));
                } else {
                    helper_node_subpkts[blk].push_back(sym);
                }
            }
            std::stable_sort(
                helper_node_subpkts.begin(),
                helper_node_subpkts.end(),
                [](const std::vector<int>& a, const std::vector<int>& b) { return a.size() > b.size(); });

            std::vector<int> chosen_data;
            chosen_data.reserve(cr.as_k);
            for (const auto& sp_list : helper_node_subpkts) {
                for (int sym : sp_list) {
                    if (chosen_data.size() < cr.as_k) {
                        const auto it = std::find(sym_grp.begin(), sym_grp.end(), sym);
                        const size_t idx = static_cast<size_t>(std::distance(sym_grp.begin(), it));
                        from_bm[idx] = 1;
                        chosen_data.push_back(sym);
                    }
                }
            }
            std::sort(chosen_data.begin(), chosen_data.end());
            for (int sym : chosen_data) {
                cr.helper_syms.push_back(static_cast<uint32_t>(sym));
            }
            cr.num_failed_syms = static_cast<uint32_t>(cr.failed_syms.size());

            int* pc_mat = code._ES2pcMatrixMap[grp_found];
            std::vector<int> full_dec(static_cast<size_t>(cr.as_k) * r, 0);
            int* dec_ptr = full_dec.data();
            if (!code.convertPCMatrixToGenMatrix(
                    static_cast<int>(as_n),
                    static_cast<int>(cr.as_k),
                    static_cast<int>(w_bits),
                    from_bm,
                    to_bm,
                    pc_mat,
                    dec_ptr)) {
                continue;
            }
            cr.mat_int.assign(
                full_dec.begin(),
                full_dec.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(cr.as_k) * cr.num_failed_syms));
            if (w_bits == 8U) {
                cr.mat_u8.resize(cr.mat_int.size());
                for (size_t i = 0U; i < cr.mat_u8.size(); ++i) {
                    cr.mat_u8[i] = static_cast<uint8_t>(cr.mat_int[i] & 0xFF);
                }
                isal->init_tables(cr.as_k, cr.num_failed_syms, cr.mat_u8.data(), cr.gftbls);
            }
            cr.valid = true;
        }
#endif
    }

    int32_t target_group_for(uint32_t target) const noexcept {
        if (target < cached_rep.size()) {
            return static_cast<int32_t>(cached_rep[target].group_id);
        }
        return static_cast<int32_t>(target / std::max<uint32_t>(1U, r));
    }

    const char* schema_field_id() const noexcept {
        return (w_bits == 8U) ? "GF256_0x11D" : "GF65536_JERASURE";
    }

    const char* schema_isa_actual() const noexcept {
        if (w_bits == 8U) {
            return isal->schema_isa_actual();
        }
        return "AVX2"; // gf-complete w=16 split-table SSE4.2/AVX2 SIMD
    }

    bool encode_upstream(char** data_pkts, char** code_pkts, size_t sub_len) {
        return code.encodeData(data_pkts, code_pkts, static_cast<int>(sub_len), ec_lib);
    }

    bool encode_cached(char* const* all_pkts, size_t sub_len) const {
#if LYNX_HAS_LESS_PATCH4
        for (uint32_t es = 0U; es < alpha; ++es) {
            const CachedSubStripeEncode& ce = cached_enc[es];
            if (w_bits == 8U) {
                const uint8_t* srcs[IsalEcEngine::kMaxStackInputs];
                uint8_t* dsts[IsalEcEngine::kMaxStackOutputs];
                for (uint32_t i = 0U; i < ce.as_k; ++i) {
                    srcs[i] = reinterpret_cast<const uint8_t*>(all_pkts[ce.data_syms[i]]);
                }
                for (uint32_t j = 0U; j < ce.r; ++j) {
                    dsts[j] = reinterpret_cast<uint8_t*>(all_pkts[ce.code_syms[j]]);
                }
                isal->encode_matrix(sub_len, ce.as_k, ce.r, ce.mat_u8.data(), ce.gftbls.data(), srcs, dsts);
            } else {
                std::vector<char*> d_ptrs(ce.as_k);
                std::vector<char*> c_ptrs(ce.r);
                for (uint32_t i = 0U; i < ce.as_k; ++i) {
                    d_ptrs[i] = all_pkts[ce.data_syms[i]];
                }
                for (uint32_t j = 0U; j < ce.r; ++j) {
                    c_ptrs[j] = all_pkts[ce.code_syms[j]];
                }
                jerasure_matrix_encode(
                    static_cast<int>(ce.as_k),
                    static_cast<int>(ce.r),
                    static_cast<int>(w_bits),
                    const_cast<int*>(ce.mat_int.data()),
                    d_ptrs.data(),
                    c_ptrs.data(),
                    static_cast<int>(sub_len));
            }
        }
        return true;
#else
        (void)all_pkts;
        (void)sub_len;
        return false;
#endif
    }

    TargetRepairIoSummary plan_single_repair_io(uint32_t target, uint64_t sub_len) const {
        TargetRepairIoSummary summary{};
        summary.target_node = target;
        summary.is_parity = (target >= k);
#if LYNX_HAS_LESS_PATCH4
        const CachedSingleRepair& cr = cached_rep[target];
        if (cr.valid) {
            for (uint32_t h = 0U; h < n; ++h) {
                if (h == target) {
                    continue;
                }
                std::vector<ByteInterval> ivs;
                for (uint32_t sym : cr.helper_syms) {
                    if ((sym / alpha) == h) {
                        const uint32_t sp = sym % alpha;
                        ivs.push_back(ByteInterval{static_cast<uint64_t>(sp) * sub_len, sub_len});
                    }
                }
                if (ivs.empty()) {
                    continue;
                }
                const HelperIoStats hst = compute_helper_io_stats(h, ivs, 4096U, 0ULL, 0ULL, 131072ULL);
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
        }
#else
        (void)sub_len;
#endif
        return summary;
    }

    bool repair_single_cached(uint32_t target, char* const* all_pkts, uint8_t* out_shard, size_t sub_len) const {
#if LYNX_HAS_LESS_PATCH4
        const CachedSingleRepair& cr = cached_rep[target];
        if (!cr.valid || cr.num_failed_syms != alpha) {
            return false;
        }
        if (w_bits == 8U) {
            const uint8_t* srcs[IsalEcEngine::kMaxStackInputs];
            uint8_t* dsts[IsalEcEngine::kMaxStackOutputs];
            for (uint32_t i = 0U; i < cr.as_k; ++i) {
                srcs[i] = reinterpret_cast<const uint8_t*>(all_pkts[cr.helper_syms[i]]);
            }
            for (uint32_t j = 0U; j < alpha; ++j) {
                const uint32_t sp = cr.failed_syms[j] % alpha;
                dsts[j] = out_shard + static_cast<size_t>(sp) * sub_len;
            }
            isal->encode_matrix(sub_len, cr.as_k, alpha, cr.mat_u8.data(), cr.gftbls.data(), srcs, dsts);
        } else {
            std::vector<char*> s_ptrs(cr.as_k);
            std::vector<char*> d_ptrs(alpha);
            for (uint32_t i = 0U; i < cr.as_k; ++i) {
                s_ptrs[i] = all_pkts[cr.helper_syms[i]];
            }
            for (uint32_t j = 0U; j < alpha; ++j) {
                const uint32_t sp = cr.failed_syms[j] % alpha;
                d_ptrs[j] = reinterpret_cast<char*>(out_shard + static_cast<size_t>(sp) * sub_len);
            }
            jerasure_matrix_encode(
                static_cast<int>(cr.as_k),
                static_cast<int>(alpha),
                static_cast<int>(w_bits),
                const_cast<int*>(cr.mat_int.data()),
                s_ptrs.data(),
                d_ptrs.data(),
                static_cast<int>(sub_len));
        }
        return true;
#else
        (void)target;
        (void)all_pkts;
        (void)out_shard;
        (void)sub_len;
        return false;
#endif
    }
};

struct CliArgs {
    bool smoke = false;
    bool allow_scalar = false;
    std::string run_id = "smoke_less_official";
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
                std::fprintf(stderr, "[bench_adapter_less_official] Invalid --pin-cpu\n");
                return false;
            }
        } else if (a == "--help" || a == "-h") {
            std::printf("Usage: %s [--smoke] [--allow-scalar] [--run-id ID] [--out-axis1 CSV] [--out-axis2 CSV] [--out-axis5 CSV] [--pin-cpu N]\n",
                        argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "[bench_adapter_less_official] Unknown arg: %s\n", a.c_str());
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
        std::fprintf(stderr, "[bench_adapter_less_official] Failed to pin thread to CPU %d\n", cpu);
        return 2;
    }
    if (!global_isal_engine().verify_self_test(cli.allow_scalar)) {
        return 2;
    }

    CsvFileWriter w1;
    CsvFileWriter w2;
    CsvFileWriter w5;
    if (!w1.open(cli.out_axis1, axis1_header(), false) ||
        !w2.open(cli.out_axis2, axis2_header(), false) ||
        !w5.open(cli.out_axis5, axis5_header(), false)) {
        return 2;
    }

    struct LessSpec {
        const char* geom;
        uint32_t k;
        uint32_t r;
        uint32_t alpha;
    };
    const std::array<LessSpec, 5U> specs = {{
        {"10+4", 10U, 4U, 4U},
        {"12+4", 12U, 4U, 4U},
        {"16+4", 16U, 4U, 2U},
        {"16+4", 16U, 4U, 4U},
        {"20+4", 20U, 4U, 4U}
    }};
    const std::vector<uint64_t> s_tiers = cli.smoke
        ? std::vector<uint64_t>{262144ULL}
        : std::vector<uint64_t>{65536ULL, 262144ULL, 1048576ULL};

    uint64_t obs1 = 0ULL;
    uint64_t obs2 = 0ULL;
    uint64_t obs5 = 0ULL;
    uint32_t verified_repairs = 0U;

    for (const auto& sp : specs) {
        OfficialLessRunner runner(sp.k + sp.r, sp.k, sp.alpha);
        const std::string prof_base = "alpha" + std::to_string(sp.alpha) + "_w" + std::to_string(runner.w_bits);

        for (uint64_t s_req : s_tiers) {
            const uint64_t s_eff = align_shard_up(s_req, static_cast<uint64_t>(sp.alpha) * 64ULL);
            const size_t sub_len = static_cast<size_t>(s_eff / sp.alpha);

            std::vector<AlignedBuffer> shards(runner.n);
            for (uint32_t i = 0U; i < runner.n; ++i) {
                if (!shards[i].allocate(static_cast<size_t>(s_eff), 64U)) {
                    return 2;
                }
                if (i < runner.k) {
                    fill_deterministic_payload(
                        shards[i].data(), static_cast<size_t>(s_eff), kMasterSeed, kStreamPayloadFill,
                        (static_cast<uint64_t>(sp.k) << 12U) ^ (static_cast<uint64_t>(sp.alpha) << 8U) ^ i);
                } else {
                    shards[i].poison(0xA7);
                }
            }

            std::vector<char*> all_pkts(runner.n * sp.alpha, nullptr);
            std::vector<char*> data_pkts(runner.k * sp.alpha, nullptr);
            std::vector<char*> code_pkts(runner.r * sp.alpha, nullptr);
            for (uint32_t i = 0U; i < runner.n; ++i) {
                for (uint32_t s = 0U; s < sp.alpha; ++s) {
                    char* p = reinterpret_cast<char*>(shards[i].data() + static_cast<size_t>(s) * sub_len);
                    all_pkts[i * sp.alpha + s] = p;
                    if (i < runner.k) {
                        data_pkts[i * sp.alpha + s] = p;
                    } else {
                        code_pkts[(i - runner.k) * sp.alpha + s] = p;
                    }
                }
            }

            const size_t reps = cli.smoke ? 1U : 7U;
            // 1. Measure less_upstream (Patches 1-3)
            if (!cli.smoke) {
                if (!runner.encode_upstream(data_pkts.data(), code_pkts.data(), sub_len)) {
                    return 2;
                }
            }
            std::vector<uint64_t> up_enc_ns_v;
            for (size_t rep = 0U; rep < reps; ++rep) {
                const uint64_t t0 = steady_now_ns();
                if (!runner.encode_upstream(data_pkts.data(), code_pkts.data(), sub_len)) {
                    return 2;
                }
                up_enc_ns_v.push_back(steady_now_ns() - t0);
            }
            std::sort(up_enc_ns_v.begin(), up_enc_ns_v.end());
            const uint64_t up_enc_ns = up_enc_ns_v[up_enc_ns_v.size() / 2U];
            const std::string kat_hex = sha256_hex_prefix_16(shards[runner.k].data(), static_cast<size_t>(s_eff));

            // Save upstream parity snapshot to verify bit-exact match with less_plan_cached!
            std::vector<std::vector<uint8_t>> ref_par(runner.r, std::vector<uint8_t>(static_cast<size_t>(s_eff)));
            for (uint32_t j = 0U; j < runner.r; ++j) {
                std::memcpy(ref_par[j].data(), shards[runner.k + j].data(), static_cast<size_t>(s_eff));
            }

            // 2. Measure less_plan_cached (Patches 1-4)
            uint64_t cached_enc_ns = up_enc_ns;
#if LYNX_HAS_LESS_PATCH4
            for (uint32_t j = 0U; j < runner.r; ++j) {
                shards[runner.k + j].poison(0x55);
            }
            if (!cli.smoke) {
                (void)runner.encode_cached(all_pkts.data(), sub_len);
            }
            std::vector<uint64_t> ca_enc_ns_v;
            for (size_t rep = 0U; rep < reps; ++rep) {
                const uint64_t t0 = steady_now_ns();
                (void)runner.encode_cached(all_pkts.data(), sub_len);
                ca_enc_ns_v.push_back(steady_now_ns() - t0);
            }
            std::sort(ca_enc_ns_v.begin(), ca_enc_ns_v.end());
            cached_enc_ns = ca_enc_ns_v[ca_enc_ns_v.size() / 2U];
            for (uint32_t j = 0U; j < runner.r; ++j) {
                if (std::memcmp(shards[runner.k + j].data(), ref_par[j].data(), static_cast<size_t>(s_eff)) != 0) {
                    std::fprintf(stderr, "[bench_adapter_less_official] cached encode parity mismatch geom=%s!\n",
                                 sp.geom);
                    return 2;
                }
            }
#endif

            std::vector<std::pair<const char*, uint64_t>> enc_variants = {
                {"less_upstream", up_enc_ns},
            };
#if LYNX_HAS_LESS_PATCH4
            enc_variants.emplace_back("less_plan_cached", cached_enc_ns);
#endif
            for (const auto& [variant_name, e_ns] : enc_variants) {
                if (w5.is_open()) {
                    CommonKey ck;
                    ck.run_id = cli.run_id;
                    ck.cell_id = canonical_cell_id(sp.geom, s_req);
                    ck.observation_id = "ax5_lessoff_" + std::to_string(++obs5);
                    ck.axis = 5U;
                    ck.geometry = sp.geom;
                    ck.k = runner.k;
                    ck.n = runner.n;
                    ck.r_total = runner.r;
                    ck.r_global = runner.r;
                    ck.s_requested_bytes = s_req;
                    ck.s_effective_bytes = s_eff;
                    ck.s_allocated_bytes = s_eff;
                    ck.codec_id = "less_fast26";
                    ck.adapter_variant = std::string(variant_name) + "_a" + std::to_string(sp.alpha);
                    ck.profile_id = prof_base;
                    ck.layout_id = "linear";
                    ck.field_id = runner.schema_field_id();
                    ck.field_bits = runner.w_bits;
                    ck.alpha = sp.alpha;
                    ck.isa_actual = runner.schema_isa_actual();
                    ck.cache_regime = cli.smoke ? "smoke_unwarmed" : "warm_cache";
                    ck.failure_mask = "0";
                    ck.failure_class = "encode";
                    ck.evidence_kind = "MEASURED";
                    char tail[256];
                    std::snprintf(
                        tail, sizeof(tail),
                        ",encode,warm_plan,1,%llu,0,%llu,0,0,0,0,%llu,,,,,,%s",
                        static_cast<unsigned long long>(static_cast<uint64_t>(runner.n) * s_eff),
                        static_cast<unsigned long long>(e_ns),
                        static_cast<unsigned long long>(static_cast<uint64_t>(runner.n) * s_eff),
                        kat_hex.c_str());
                    w5.write_line(format_common_key(ck) + tail);
                }
            }

            // Single-node repair verification across ALL n nodes (both upstream and cached).
            AlignedBuffer rec;
            if (!rec.allocate(static_cast<size_t>(s_eff), 64U)) {
                return 2;
            }
            std::vector<TargetRepairIoSummary> targets;
            uint64_t up_rep0_ns = 0ULL;
            uint64_t ca_rep0_ns = 0ULL;

            for (uint32_t target = 0U; target < runner.n; ++target) {
                const TargetRepairIoSummary io = runner.plan_single_repair_io(target, static_cast<uint64_t>(sub_len));
                if (!io.helpers.empty()) {
                    targets.push_back(io);
                }

                // Upstream decodeData({target})
                std::vector<int> failed_ids = {static_cast<int>(target)};
                std::vector<char*> failed_ptrs(sp.alpha);
                for (uint32_t s = 0U; s < sp.alpha; ++s) {
                    failed_ptrs[s] = reinterpret_cast<char*>(rec.data() + static_cast<size_t>(s) * sub_len);
                }
                std::vector<char*> avail_ptrs;
                avail_ptrs.reserve((runner.n - 1U) * sp.alpha);
                for (uint32_t h = 0U; h < runner.n; ++h) {
                    if (h == target) {
                        continue;
                    }
                    for (uint32_t s = 0U; s < sp.alpha; ++s) {
                        avail_ptrs.push_back(all_pkts[h * sp.alpha + s]);
                    }
                }
                rec.poison(0xE1);
                const size_t r_reps = (!cli.smoke && target == 0U) ? 7U : 1U;
                std::vector<uint64_t> up_r_v;
                for (size_t rep = 0U; rep < r_reps; ++rep) {
                    const uint64_t t0 = steady_now_ns();
                    if (!runner.code.decodeData(
                            failed_ids, failed_ptrs.data(), avail_ptrs.data(), static_cast<int>(sub_len), runner.ec_lib)) {
                        return 2;
                    }
                    up_r_v.push_back(steady_now_ns() - t0);
                }
                std::sort(up_r_v.begin(), up_r_v.end());
                if (std::memcmp(rec.data(), shards[target].data(), static_cast<size_t>(s_eff)) != 0) {
                    std::fprintf(stderr, "[bench_adapter_less_official] upstream repair mismatch geom=%s target=%u\n",
                                 sp.geom, target);
                    return 2;
                }

                uint64_t ca_r_ns = up_r_v[up_r_v.size() / 2U];
#if LYNX_HAS_LESS_PATCH4
                rec.poison(0xE2);
                if (!cli.smoke && target == 0U) {
                    if (!runner.repair_single_cached(target, all_pkts.data(), rec.data(), sub_len)) {
                        return 2;
                    }
                }
                std::vector<uint64_t> ca_r_v;
                for (size_t rep = 0U; rep < r_reps; ++rep) {
                    const uint64_t t0 = steady_now_ns();
                    if (!runner.repair_single_cached(target, all_pkts.data(), rec.data(), sub_len)) {
                        return 2;
                    }
                    ca_r_v.push_back(steady_now_ns() - t0);
                }
                std::sort(ca_r_v.begin(), ca_r_v.end());
                ca_r_ns = ca_r_v[ca_r_v.size() / 2U];
                if (std::memcmp(rec.data(), shards[target].data(), static_cast<size_t>(s_eff)) != 0) {
                    std::fprintf(stderr, "[bench_adapter_less_official] cached repair mismatch geom=%s target=%u\n",
                                 sp.geom, target);
                    return 2;
                }
#endif
                if (target == 0U) {
                    up_rep0_ns = up_r_v[up_r_v.size() / 2U];
                    ca_rep0_ns = ca_r_ns;
                }
                ++verified_repairs;

                if (w1.is_open() && !io.helpers.empty()) {
                    const std::string fmask = single_node_failure_mask(target);
                    for (const auto& hst : io.helpers) {
                        CommonKey ck;
                        ck.run_id = cli.run_id;
                        ck.cell_id = canonical_cell_id(sp.geom, s_req);
                        ck.observation_id = "ax1_lessoff_" + std::to_string(++obs1);
                        ck.axis = 1U;
                        ck.geometry = sp.geom;
                        ck.k = runner.k;
                        ck.n = runner.n;
                        ck.r_total = runner.r;
                        ck.r_global = runner.r;
                        ck.s_requested_bytes = s_req;
                        ck.s_effective_bytes = s_eff;
                        ck.s_allocated_bytes = s_eff;
                        ck.codec_id = "less_fast26";
#if LYNX_HAS_LESS_PATCH4
                        ck.adapter_variant = "less_plan_cached_a" + std::to_string(sp.alpha);
#else
                        ck.adapter_variant = "less_upstream_a" + std::to_string(sp.alpha);
#endif
                        ck.profile_id = prof_base;
                        ck.layout_id = "linear";
                        ck.field_id = runner.schema_field_id();
                        ck.field_bits = runner.w_bits;
                        ck.alpha = sp.alpha;
                        ck.isa_actual = runner.schema_isa_actual();
                        ck.cache_regime = "io_geometry";
                        ck.failure_mask = fmask;
                        ck.failure_class = "single";
                        ck.target_node = static_cast<int32_t>(target);
                        ck.target_group = runner.target_group_for(target);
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
                    const uint64_t logical_b = io.helpers.empty()
                        ? (static_cast<uint64_t>(runner.k) * s_eff)
                        : io.logical_bytes;
                    std::vector<std::pair<const char*, uint64_t>> rep_variants = {
                        {"less_upstream", up_rep0_ns},
                    };
#if LYNX_HAS_LESS_PATCH4
                    rep_variants.emplace_back("less_plan_cached", ca_rep0_ns);
#endif
                    for (const auto& [vname, rns] : rep_variants) {
                        CommonKey ck;
                        ck.run_id = cli.run_id;
                        ck.cell_id = canonical_cell_id(sp.geom, s_req);
                        ck.observation_id = "ax2_lessoff_" + std::to_string(++obs2);
                        ck.axis = 2U;
                        ck.geometry = sp.geom;
                        ck.k = runner.k;
                        ck.n = runner.n;
                        ck.r_total = runner.r;
                        ck.r_global = runner.r;
                        ck.s_requested_bytes = s_req;
                        ck.s_effective_bytes = s_eff;
                        ck.s_allocated_bytes = s_eff;
                        ck.codec_id = "less_fast26";
                        ck.adapter_variant = std::string(vname) + "_a" + std::to_string(sp.alpha);
                        ck.profile_id = prof_base;
                        ck.layout_id = "linear";
                        ck.field_id = runner.schema_field_id();
                        ck.field_bits = runner.w_bits;
                        ck.alpha = sp.alpha;
                        ck.isa_actual = runner.schema_isa_actual();
                        ck.cache_regime = cli.smoke ? "smoke_unwarmed" : "warm_cache";
                        ck.failure_mask = "0x1";
                        ck.failure_class = "single";
                        ck.target_node = 0;
                        ck.target_group = runner.target_group_for(0U);
                        ck.evidence_kind = "MEASURED";
                        char tail[256];
                        std::snprintf(
                            tail, sizeof(tail),
                            ",repair_single,warm_plan,1,%llu,0,0,0,%llu,0,%llu,%llu,1,4096,8,131072,,,,,,,",
                            static_cast<unsigned long long>(logical_b + s_eff),
                            static_cast<unsigned long long>(rns),
                            static_cast<unsigned long long>(rns),
                            static_cast<unsigned long long>(s_eff));
                        w2.write_line(format_common_key(ck) + tail);
                    }
                }
            }

            const double log_shards = targets.empty()
                ? static_cast<double>(runner.k)
                : aggregate_all_node_io(targets, runner.k, s_req, s_eff).all_nodes_logical_mean_shards;
            /* Console denominators: encode uses user payload (k * s_req); 1-node repair uses s_eff (== s_req when aligned). */
            const double enc_up_gbs = (static_cast<double>(runner.k) * static_cast<double>(s_req)) /
                                      static_cast<double>(std::max<uint64_t>(up_enc_ns, 1ULL));
            const double rep_up_gbs = static_cast<double>(s_eff) /
                                      static_cast<double>(std::max<uint64_t>(up_rep0_ns, 1ULL));
#if LYNX_HAS_LESS_PATCH4
            const double enc_ca_gbs = (static_cast<double>(runner.k) * static_cast<double>(s_req)) /
                                      static_cast<double>(std::max<uint64_t>(cached_enc_ns, 1ULL));
            const double rep_ca_gbs = static_cast<double>(s_eff) /
                                      static_cast<double>(std::max<uint64_t>(ca_rep0_ns, 1ULL));
            if (s_eff == 262144ULL) {
                std::printf(
                    "[bench_adapter_less_official] geom=%-4s alpha=%u w=%2u (%-8s) log=%.3fS "
                    "enc[up=%.2f, cached=%.2f GB/s] rep[up=%.2f, cached=%.2f GB/s]\n",
                    sp.geom, sp.alpha, runner.w_bits, runner.ec_lib.c_str(), log_shards,
                    enc_up_gbs, enc_ca_gbs, rep_up_gbs, rep_ca_gbs);
            }
#else
            (void)cached_enc_ns;
            (void)ca_rep0_ns;
            if (s_eff == 262144ULL) {
                std::printf(
                    "[bench_adapter_less_official] geom=%-4s alpha=%u w=%2u (%-8s) log=%.3fS "
                    "enc[up=%.2f GB/s, cached=disabled] rep[up=%.2f GB/s, cached=disabled]\n",
                    sp.geom, sp.alpha, runner.w_bits, runner.ec_lib.c_str(), log_shards,
                    enc_up_gbs, rep_up_gbs);
            }
#endif
        }
    }

    if (!w1.close_checked() || !w2.close_checked() || !w5.close_checked()) {
        return 2;
    }
    std::printf("[bench_adapter_less_official] PASS repairs=%u\n", verified_repairs);
    return 0;
}
