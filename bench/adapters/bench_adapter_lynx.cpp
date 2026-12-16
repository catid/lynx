// bench_adapter_lynx.cpp — Lynx Anti-Greedy Optimization Arena Benchmark Adapter.
//
// Wires ALL 3 Lynx code families side-by-side (ZERO premature candidate pruning):
//   - Family 1 (Clay):   Clay 100 (10+4, 16+4; HELPER_MINIMAX & SECTOR_AWARE)
//                        + SHARED16 101 (10+4, 16+4; SHARED_ROTATE)
//   - Family 2 (Cyclic): 201 (DFT_G3), 202 (DFT_G4), 211 (F2_255), 212 (F2_257),
//                        213 (F2_4369), 230 (Flat T16: 8.6875S / 16.75S / 60.625S)
//   - Family 3 (LRC):    Active persistent 300, 301, 305, 308, 309
//                        + ALL ARENA-PROMOTE challengers 1001..1009 (AS_PACK4_LW/RF,
//                          FROB16_ONDEMAND, FROB16_ORBIT_SORTED 5B & 8B sorted-key
//                          modes, D32, A32, D64, A64, SCALAR_64_8_8).
//
// Enforces:
//   - Shared 23-symbol link-time malloc/new/mmap/brk/sbrk zero-alloc audit
//     (exact 1-hit-per-probe positive control: total_count == 3, hot_alloc == 0, hot_vm == 0).
//   - Bit-exact verification against independent reference buffers on every timed op.
//   - Complete n-shard + report/error-buffer zero-mutation VTC rejection across all 3 families.
//   - Apples-to-apples unauthenticated zero-copy repair_single / repair_single_parity
//     (separate repair_single_leaf_vtc op for A3 leaf-VTC cost), genuine indivisible timing
//     (zero fabricated subtraction), per-op cold-DRAM rotating ring sizing (> 4x LLC),
//     single best_isa reference pre-encode across ISA sweeps, and adaptive --max-op-ms guard.

#include "lynx/lynx.h"

#include "core/lynx_internal.hpp"
#include "integrity/lynx_sha256.hpp"
#include "io/lynx_io_coalescer.hpp"

#if defined(LYNX_BENCH_HAS_CLAY_ENGINE) && LYNX_BENCH_HAS_CLAY_ENGINE
#include "profiles/clay/clay_engine.hpp"
#endif

#if defined(LYNX_BENCH_HAS_CYCLIC_ENGINE) && LYNX_BENCH_HAS_CYCLIC_ENGINE
#include "profiles/cyclic/cyclic_engine.hpp"
#endif

#if defined(LYNX_BENCH_HAS_LRC_ARENA) && LYNX_BENCH_HAS_LRC_ARENA
#include "profiles/lrc/lrc_arena.hpp"
#endif

#define LYNX_BENCH_DEFINE_ALLOC_WRAP_IMPL 1
#include "lynx_bench_alloc_audit.hpp"
#include "lynx_bench_io_metrics.hpp"
#include "lynx_bench_prng.hpp"
#include "lynx_bench_schema.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using namespace lynx_bench;

struct CliArgs {
    bool smoke = false;
    bool microscope = false;
    bool isa_sweep = false;
    bool fam_clay = true;
    bool fam_cyclic = true;
    bool fam_lrc = true;
    std::string cache_mode = "auto"; // auto | cold_dram | warm_cache | both
    std::vector<uint64_t> shard_sizes;
    uint32_t reps = 0U;
    uint64_t max_ring_mib = 8192ULL; // 8 GiB default cap -> fits 16 * 345.6 MiB @ 4 MiB wide
    uint64_t max_op_ms = 0ULL;       // 0 = unlimited; microscope defaults to 1500 ms
    bool max_op_ms_explicit = false;
    std::string run_id = "smoke_lynx";
    std::string out_axis1;
    std::string out_axis2;
    std::string out_axis4;
    std::string out_axis5;
    std::string out_axis7;
    int pin_cpu = -1;
};

bool parse_families(const std::string& spec, CliArgs& cli) {
    if (spec.empty() || spec.back() == ',') return false;
    if (spec == "all") {
        cli.fam_clay = true;
        cli.fam_cyclic = true;
        cli.fam_lrc = true;
        return true;
    }
    cli.fam_clay = false;
    cli.fam_cyclic = false;
    cli.fam_lrc = false;
    std::set<std::string> seen;
    std::stringstream ss(spec);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty() || !seen.insert(tok).second) return false;
        if (tok == "clay") {
            cli.fam_clay = true;
        } else if (tok == "cyclic") {
            cli.fam_cyclic = true;
        } else if (tok == "lrc") {
            cli.fam_lrc = true;
        } else {
            return false;
        }
    }
    return cli.fam_clay || cli.fam_cyclic || cli.fam_lrc;
}

bool parse_shard_sizes(const std::string& spec, std::vector<uint64_t>& out) {
    out.clear();
    if (spec.empty() || spec.back() == ',') return false;
    std::set<uint64_t> seen;
    std::stringstream ss(spec);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) return false;
        uint64_t v = 0ULL;
        if (!parse_strict_int<uint64_t>(tok.c_str(), v) || v == 0ULL) return false;
        if (!seen.insert(v).second) return false; // reject duplicates
        out.push_back(v);
    }
    return !out.empty();
}

uint64_t max_op_budget_ns(const CliArgs& cli) noexcept {
    if (cli.max_op_ms == 0ULL) return 0ULL;
    if (cli.max_op_ms > (UINT64_MAX / 1000000ULL)) return UINT64_MAX;
    return cli.max_op_ms * 1000000ULL;
}

bool exceeds_4x_tier(uint64_t s_eff, uint64_t s_req) noexcept {
    if (s_req > (UINT64_MAX / 4ULL)) return false;
    return s_eff > 4ULL * s_req;
}

bool parse_cli(int argc, char** argv, CliArgs& cli) {
    bool shard_sizes_set = false;
    bool families_set = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--smoke") {
            cli.smoke = true;
        } else if (a == "--microscope") {
            cli.microscope = true;
            cli.isa_sweep = true;
        } else if (a == "--isa-sweep") {
            cli.isa_sweep = true;
        } else if (a == "--families" && i + 1 < argc) {
            if (families_set || !parse_families(argv[++i], cli)) {
                std::fprintf(stderr, "[bench_adapter_lynx] Invalid or repeated --families list\n");
                return false;
            }
            families_set = true;
        } else if (a == "--cache-regime" && i + 1 < argc) {
            cli.cache_mode = argv[++i];
            if (cli.cache_mode != "auto" && cli.cache_mode != "cold_dram" &&
                cli.cache_mode != "warm_cache" && cli.cache_mode != "both") {
                std::fprintf(stderr, "[bench_adapter_lynx] Invalid --cache-regime: %s\n", cli.cache_mode.c_str());
                return false;
            }
        } else if (a == "--shard-sizes" && i + 1 < argc) {
            if (shard_sizes_set || !parse_shard_sizes(argv[++i], cli.shard_sizes)) {
                std::fprintf(stderr, "[bench_adapter_lynx] Invalid, repeated, or duplicate --shard-sizes list\n");
                return false;
            }
            shard_sizes_set = true;
        } else if (a == "--reps" && i + 1 < argc) {
            if (!parse_strict_int<uint32_t>(argv[++i], cli.reps) || cli.reps == 0U || cli.reps > 100000U) {
                std::fprintf(stderr, "[bench_adapter_lynx] Invalid --reps value\n");
                return false;
            }
        } else if (a == "--max-ring-mib" && i + 1 < argc) {
            if (!parse_strict_int<uint64_t>(argv[++i], cli.max_ring_mib) || cli.max_ring_mib == 0ULL) {
                std::fprintf(stderr, "[bench_adapter_lynx] Invalid --max-ring-mib value\n");
                return false;
            }
        } else if (a == "--max-op-ms" && i + 1 < argc) {
            if (!parse_strict_int<uint64_t>(argv[++i], cli.max_op_ms)) {
                std::fprintf(stderr, "[bench_adapter_lynx] Invalid --max-op-ms value\n");
                return false;
            }
            cli.max_op_ms_explicit = true;
        } else if (a == "--run-id" && i + 1 < argc) {
            cli.run_id = argv[++i];
        } else if (a == "--out-axis1" && i + 1 < argc) {
            cli.out_axis1 = argv[++i];
        } else if (a == "--out-axis2" && i + 1 < argc) {
            cli.out_axis2 = argv[++i];
        } else if (a == "--out-axis4" && i + 1 < argc) {
            cli.out_axis4 = argv[++i];
        } else if (a == "--out-axis5" && i + 1 < argc) {
            cli.out_axis5 = argv[++i];
        } else if (a == "--out-axis7" && i + 1 < argc) {
            cli.out_axis7 = argv[++i];
        } else if (a == "--pin-cpu" && i + 1 < argc) {
            if (!parse_strict_int<int>(argv[++i], cli.pin_cpu) || cli.pin_cpu < 0) {
                std::fprintf(stderr, "[bench_adapter_lynx] Invalid --pin-cpu value\n");
                return false;
            }
        } else if (a == "--help" || a == "-h") {
            std::printf(
                "Usage: %s [--smoke] [--microscope] [--isa-sweep] [--families clay,cyclic,lrc] "
                "[--cache-regime auto|cold_dram|warm_cache|both] [--shard-sizes CSV] [--reps N] "
                "[--max-ring-mib MiB] [--max-op-ms MS] [--run-id ID] [--pin-cpu N] "
                "[--out-axis1 CSV] [--out-axis2 CSV] [--out-axis4 CSV] [--out-axis5 CSV] [--out-axis7 CSV]\n",
                argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "[bench_adapter_lynx] Unknown arg: %s\n", a.c_str());
            return false;
        }
    }
    if (cli.microscope && cli.smoke) {
        std::fprintf(stderr, "[bench_adapter_lynx] --microscope and --smoke are mutually exclusive\n");
        return false;
    }
    if (cli.microscope && cli.cache_mode == "auto") {
        cli.cache_mode = "both";
    }
    if (cli.microscope && !cli.max_op_ms_explicit) {
        cli.max_op_ms = 1500ULL;
    }
    if (cli.reps == 0U) {
        cli.reps = cli.smoke ? 1U : (cli.microscope ? 7U : 3U);
    }
    if (cli.shard_sizes.empty() && cli.microscope) {
        cli.shard_sizes = {4096ULL, 16384ULL, 65536ULL, 262144ULL, 1048576ULL, 4194304ULL};
    }
    return true;
}

std::string isa_to_str(LynxCpuIsa isa) {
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

std::vector<LynxCpuIsa> discover_supported_host_isas() {
    static constexpr LynxCpuIsa kOrder[] = {
        LYNX_ISA_SCALAR,
        LYNX_ISA_SSSE3,
        LYNX_ISA_AVX2,
        LYNX_ISA_AVX2_GFNI,
        LYNX_ISA_AVX512,
        LYNX_ISA_AVX512_GFNI,
        LYNX_ISA_NEON
    };
    std::vector<LynxCpuIsa> out;
    for (LynxCpuIsa isa : kOrder) {
        if (lynx_internal::isa_is_supported(isa)) {
            out.push_back(isa);
        }
    }
    if (out.empty()) {
        out.push_back(lynx_internal::detect_host_isa());
    }
    return out;
}

std::string hash_to_hex(const lynx_hash_t& h, size_t nbytes = 8U) {
    static constexpr char kHex[] = "0123456789abcdef";
    const size_t cnt = std::min<size_t>(nbytes, LYNX_HASH_BYTES);
    std::string out;
    out.reserve(cnt * 2U);
    for (size_t i = 0U; i < cnt; ++i) {
        out.push_back(kHex[(h.bytes[i] >> 4U) & 0xFU]);
        out.push_back(kHex[h.bytes[i] & 0xFU]);
    }
    return out;
}

std::string payload_sha256_prefix(const void* data, size_t len) {
    lynx_hash_t h{};
    if (!lynx_internal::integrity::sha256_oneshot(data, len, h.bytes)) {
        return "0000000000000000";
    }
    return hash_to_hex(h, 8U);
}

std::string multi_node_failure_mask(const uint32_t* nodes, uint32_t count) {
    uint64_t lo = 0ULL;
    uint64_t hi = 0ULL;
    for (uint32_t i = 0U; i < count; ++i) {
        if (nodes[i] < 64U) {
            lo |= (1ULL << nodes[i]);
        } else if (nodes[i] < 128U) {
            hi |= (1ULL << (nodes[i] - 64U));
        }
    }
    char buf[48];
    if (hi == 0ULL) {
        std::snprintf(buf, sizeof(buf), "0x%llx", static_cast<unsigned long long>(lo));
    } else {
        std::snprintf(buf, sizeof(buf), "0x%llx%016llx",
                      static_cast<unsigned long long>(hi),
                      static_cast<unsigned long long>(lo));
    }
    return std::string(buf);
}

uint64_t count_mutated_bytes_all(
    const std::vector<AlignedBuffer>& cur,
    const std::vector<AlignedBuffer>& orig,
    uint32_t n,
    size_t shard_bytes) noexcept {
    uint64_t mutated = 0ULL;
    for (uint32_t i = 0U; i < n; ++i) {
        const uint8_t* a = cur[i].data();
        const uint8_t* b = orig[i].data();
        if (std::memcmp(a, b, shard_bytes) == 0) continue;
        for (size_t pos = 0U; pos < shard_bytes; ++pos) {
            if (a[pos] != b[pos]) ++mutated;
        }
    }
    return mutated;
}

uint64_t count_mutated_raw(const void* cur, const void* orig, size_t bytes) noexcept {
    const uint8_t* a = static_cast<const uint8_t*>(cur);
    const uint8_t* b = static_cast<const uint8_t*>(orig);
    uint64_t mutated = 0ULL;
    for (size_t i = 0U; i < bytes; ++i) {
        if (a[i] != b[i]) ++mutated;
    }
    return mutated;
}

struct CachePlan {
    std::string cache_regime;
    uint32_t pool_stripes = 1U;
    bool strict_cold_required = false;
    bool has_dedicated_warm_pass = false;
    bool unsupported_regime = false;
    const char* unsupported_reason = "";
};

// Size rotating cold rings strictly from rotating per-stripe bytes (excluding fixed scratch outputs)
// so N_pool * A_rotating > 4 * LLC, N_pool >= 16, budgeting ALL ring allocations per stripe
// (ref_shards + enc_par_ring + corrupt0_ring + stripe_digests) under cli.max_ring_mib up to 65,536 stripes.
// Enforces warm_cache eligibility (full_stripe_bytes <= llc_bytes / 2) and never emits warm_cache with pool_stripes > 1.
bool build_cache_plans(
    const CliArgs& cli,
    uint64_t llc_bytes,
    uint64_t ring_bytes_per_stripe,
    uint64_t full_stripe_bytes,
    uint64_t min_op_rotating_bytes,
    std::vector<CachePlan>& out_plans) {
    out_plans.clear();
    if (cli.smoke) {
        out_plans.push_back(CachePlan{"smoke_unwarmed", 1U, false, false, false, ""});
        return true;
    }
    const uint64_t max_ring_bytes = (cli.max_ring_mib > (UINT64_MAX / (1024ULL * 1024ULL)))
        ? UINT64_MAX : (cli.max_ring_mib * 1024ULL * 1024ULL);
    const uint64_t safe_ring = std::max<uint64_t>(1ULL, ring_bytes_per_stripe);
    const uint64_t safe_full = std::max<uint64_t>(1ULL, full_stripe_bytes);
    const uint64_t safe_min_rot = std::max<uint64_t>(1ULL, min_op_rotating_bytes);
    const uint32_t max_np_mem = static_cast<uint32_t>(std::min<uint64_t>(max_ring_bytes / safe_ring, 65536ULL));
    const uint32_t need_np_min = compute_cold_dram_pool_stripes(llc_bytes, safe_min_rot);
    const uint32_t need_np_full = compute_cold_dram_pool_stripes(llc_bytes, safe_full);
    const bool warm_eligible = (safe_full <= llc_bytes / 2ULL);

    auto try_make_cold = [&](bool strict_cold, bool has_warm_pass, CachePlan& cp_out) -> bool {
        if (max_np_mem < 16U) {
            return false;
        }
        uint32_t chosen = std::min<uint32_t>(need_np_min, max_np_mem);
        uint64_t prod_full = 0ULL;
        uint64_t prod_min = 0ULL;
        if (chosen < 16U ||
            !checked_mul_u64(static_cast<uint64_t>(chosen), safe_full, prod_full) || prod_full <= 4ULL * llc_bytes) {
            return false;
        }
        if (strict_cold &&
            (!checked_mul_u64(static_cast<uint64_t>(chosen), safe_min_rot, prod_min) || prod_min <= 4ULL * llc_bytes)) {
            return false;
        }
        if (chosen < need_np_full) {
            return false;
        }
        cp_out = CachePlan{"cold_dram", chosen, strict_cold, has_warm_pass, false, ""};
        return true;
    };

    if (cli.cache_mode == "warm_cache") {
        if (!warm_eligible) {
            out_plans.push_back(CachePlan{"unsupported", 0U, false, false, true, "stripe_exceeds_half_llc"});
            return true;
        }
        out_plans.push_back(CachePlan{"warm_cache", 1U, false, false, false, ""});
        return true;
    }
    if (cli.cache_mode == "cold_dram") {
        CachePlan cp{};
        if (!try_make_cold(true, false, cp)) {
            std::fprintf(stderr,
                         "[bench_adapter_lynx] Explicit --cache-regime cold_dram infeasible: "
                         "ring_per_stripe=%llu B min_op_rotating=%llu B need_np=%u max_np_mem=%u (--max-ring-mib=%llu)\n",
                         static_cast<unsigned long long>(safe_ring),
                         static_cast<unsigned long long>(safe_min_rot),
                         need_np_min, max_np_mem,
                         static_cast<unsigned long long>(cli.max_ring_mib));
            return false;
        }
        out_plans.push_back(cp);
        return true;
    }
    if (cli.cache_mode == "both") {
        CachePlan cp{};
        if (try_make_cold(false, warm_eligible, cp)) {
            out_plans.push_back(cp);
        } else {
            std::fprintf(stderr,
                         "[bench_adapter_lynx] --cache-regime both cannot fit >=16 cold_dram stripes "
                         "(ring_per_stripe=%llu B, max_ring_mib=%llu); fail closed\n",
                         static_cast<unsigned long long>(safe_ring),
                         static_cast<unsigned long long>(cli.max_ring_mib));
            return false;
        }
        if (warm_eligible) {
            out_plans.push_back(CachePlan{"warm_cache", 1U, false, false, false, ""});
        }
        return true;
    }
    // "auto": prefer strict cold_dram (all ops > 4*LLC), else dedicated pool=1 warm_cache if eligible,
    // else partial cold_dram (skipping individual ops <= 4*LLC rather than relabeling pool>1 as warm_cache).
    CachePlan cp{};
    if (try_make_cold(true, false, cp)) {
        out_plans.push_back(cp);
    } else if (warm_eligible) {
        out_plans.push_back(CachePlan{"warm_cache", 1U, false, false, false, ""});
    } else if (try_make_cold(false, false, cp)) {
        out_plans.push_back(cp);
    } else {
        out_plans.push_back(CachePlan{"unsupported", 0U, false, false, true, "cache_regime_infeasible"});
    }
    return true;
}

std::string effective_op_cache_regime(
    const CachePlan& cp,
    uint64_t llc_bytes,
    uint64_t op_rotating_bytes) {
    if (cp.cache_regime != "cold_dram") {
        return cp.cache_regime;
    }
    uint64_t rot_total = 0ULL;
    if (cp.pool_stripes >= 16U &&
        checked_mul_u64(static_cast<uint64_t>(cp.pool_stripes), op_rotating_bytes, rot_total) &&
        rot_total > 4ULL * llc_bytes) {
        return "cold_dram";
    }
    return "";
}

struct ArenaOutputs {
    CsvFileWriter w1;
    CsvFileWriter w2;
    CsvFileWriter w4;
    CsvFileWriter w5;
    CsvFileWriter w7;
    uint64_t obs1 = 0ULL;
    uint64_t obs2 = 0ULL;
    uint64_t obs4 = 0ULL;
    uint64_t obs5 = 0ULL;
    uint64_t obs7 = 0ULL;
    uint64_t llc_bytes = 32ULL * 1024ULL * 1024ULL;
    AllocPositiveControl alloc_ctrl{};
    uint64_t total_hot_allocs = 0ULL;
    uint64_t total_hot_vms = 0ULL;
    uint32_t contenders_passed = 0U;
    uint32_t isa_runs_passed = 0U;
};

bool check_zero_alloc(ArenaOutputs& out, const char* label, const AllocWindowCounts& wc) {
    if (!wc.audit_enabled) {
        return true;
    }
    out.total_hot_allocs += wc.heap_allocs;
    out.total_hot_vms += wc.vm_syscalls;
    if (wc.heap_allocs != 0ULL || wc.vm_syscalls != 0ULL) {
        std::fprintf(stderr,
                     "[bench_adapter_lynx] ZERO-ALLOC VIOLATION in %s: heap_allocs=%llu vm_syscalls=%llu cum_bytes=%llu\n",
                     label,
                     static_cast<unsigned long long>(wc.heap_allocs),
                     static_cast<unsigned long long>(wc.vm_syscalls),
                     static_cast<unsigned long long>(wc.cumulative_requested_bytes));
        return false;
    }
    return true;
}

void emit_axis1_target(
    ArenaOutputs& out,
    const CommonKey& base_ck,
    uint32_t target,
    int32_t target_group,
    const TargetRepairIoSummary& io) {
    if (!out.w1.is_open()) return;
    CommonKey ck = base_ck;
    ck.axis = 1U;
    ck.cache_regime = "io_geometry";
    ck.failure_mask = single_node_failure_mask(target);
    ck.failure_class = "single";
    ck.target_node = static_cast<int32_t>(target);
    ck.target_group = target_group;
    ck.evidence_kind = "MEASURED";
    for (const auto& hst : io.helpers) {
        ck.observation_id = "ax1_lynx_" + std::to_string(++out.obs1);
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
        out.w1.write_line(format_common_key(ck) + tail);
    }
}

bool emit_axis2_op(
    ArenaOutputs& out,
    const CommonKey& base_ck,
    const CachePlan& cp,
    const char* operation,
    const char* failure_class,
    const std::string& failure_mask,
    int32_t target_node,
    int32_t target_group,
    uint32_t rep_id,
    uint64_t distinct_bytes,
    uint64_t rotating_bytes,
    uint64_t plan_ns,
    uint64_t sched_ns,
    uint64_t gather_ns,
    uint64_t exec_ns,
    uint64_t commit_ns,
    uint64_t output_bytes,
    const TargetRepairIoSummary* derived_io,
    uint32_t recovered_shards) {
    const std::string eff_cache = effective_op_cache_regime(cp, out.llc_bytes, rotating_bytes);
    if (cp.cache_regime == "cold_dram" && eff_cache != "cold_dram") {
        if (cp.strict_cold_required) {
            std::fprintf(stderr,
                         "[bench_adapter_lynx] Explicit --cache-regime cold_dram violated by op=%s "
                         "(pool=%u rotating=%llu B <= 4*LLC=%llu B)\n",
                         operation, cp.pool_stripes,
                         static_cast<unsigned long long>(rotating_bytes),
                         static_cast<unsigned long long>(4ULL * out.llc_bytes));
            return false;
        }
        // Never relabel a pool_stripes>1 cold pass op as warm_cache; skip cleanly!
        return true;
    }
    if (!out.w2.is_open()) return true;
    const std::string meas_id = "ax2_lynx_" + std::to_string(++out.obs2);
    const uint64_t total_ns = sched_ns + gather_ns + exec_ns + commit_ns;
    const uint32_t eff_pool = (eff_cache == "cold_dram") ? cp.pool_stripes : 1U;

    CommonKey ck = base_ck;
    ck.axis = 2U;
    ck.cache_regime = eff_cache;
    ck.workload_block_id = "blk_" + std::to_string(rep_id);
    ck.observation_id = meas_id;
    ck.rep_id = rep_id;
    ck.failure_mask = failure_mask;
    ck.failure_class = failure_class;
    ck.target_node = target_node;
    ck.target_group = target_group;
    ck.evidence_kind = "MEASURED";
    char tail[320];
    // 7 trailing commas after 131072 -> 63 exact columns matching axis2_header().
    std::snprintf(
        tail, sizeof(tail),
        ",%s,warm_plan,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,1,4096,8,131072,,,,,,,",
        operation, eff_pool,
        static_cast<unsigned long long>(distinct_bytes),
        static_cast<unsigned long long>(plan_ns),
        static_cast<unsigned long long>(sched_ns),
        static_cast<unsigned long long>(gather_ns),
        static_cast<unsigned long long>(exec_ns),
        static_cast<unsigned long long>(commit_ns),
        static_cast<unsigned long long>(total_ns),
        static_cast<unsigned long long>(output_bytes));
    out.w2.write_line(format_common_key(ck) + tail);

    if (derived_io != nullptr && !derived_io->helpers.empty()) {
        auto emit_model = [&](const DeviceNetModelParams& mp) {
            const ModeledWalltimeUs mw = evaluate_rebuild_model(
                *derived_io, mp, output_bytes, recovered_shards,
                static_cast<double>(sched_ns) * 1e-3,
                static_cast<double>(gather_ns + exec_ns) * 1e-3,
                static_cast<double>(commit_ns) * 1e-3,
                8U);
            CommonKey ckd = ck;
            ckd.observation_id = "ax2_lynx_" + std::to_string(++out.obs2);
            ckd.evidence_kind = "DERIVED";
            ckd.cpu_obs_table = "axis2_rebuild_walltime_obs.csv";
            ckd.cpu_obs_id = meas_id;
            ckd.model_id = mp.model_id;
            char tail_d[384];
            std::snprintf(
                tail_d, sizeof(tail_d),
                ",%s,warm_plan,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,1,4096,%u,131072,%.3f,%.3f,%.3f,%.3f,%llu,%.3f,",
                operation, eff_pool,
                static_cast<unsigned long long>(distinct_bytes),
                static_cast<unsigned long long>(plan_ns),
                static_cast<unsigned long long>(sched_ns),
                static_cast<unsigned long long>(gather_ns),
                static_cast<unsigned long long>(exec_ns),
                static_cast<unsigned long long>(commit_ns),
                static_cast<unsigned long long>(total_ns),
                static_cast<unsigned long long>(output_bytes),
                mp.queue_depth,
                mw.disk_us, mw.net_star_us, mw.wall_serial_us, mw.wall_pipe_us,
                static_cast<unsigned long long>(mw.ppr_state_bytes), mw.wall_ppr_us);
            out.w2.write_line(format_common_key(ckd) + tail_d);
        };
        DeviceNetModelParams mp25{};
        mp25.model_id = "nvme_gen4_25g_star";
        emit_model(mp25);

        DeviceNetModelParams mp100{};
        mp100.model_id = "nvme_gen5_100g_star";
        mp100.v_seq_bytes_per_sec = 7.0e9;
        mp100.i_rand_iops = 600000.0;
        mp100.l_req_sec = 60e-6;
        mp100.queue_depth = 32U;
        mp100.c_line_gbps = 100.0;
        mp100.t_rpc_sec = 20e-6;
        emit_model(mp100);
    }
    return true;
}

void emit_axis4_write(
    ArenaOutputs& out,
    const CommonKey& base_ck,
    uint32_t data_node,
    uint64_t write_offset,
    uint64_t write_len,
    uint32_t r_touched,
    uint32_t elem_pkts_touched,
    uint32_t parity_sectors_bp,
    uint32_t parity_extents_mp) {
    if (!out.w4.is_open()) return;
    CommonKey ck = base_ck;
    ck.axis = 4U;
    ck.observation_id = "ax4_lynx_" + std::to_string(++out.obs4);
    ck.cache_regime = "io_geometry";
    ck.failure_mask = "0";
    ck.failure_class = "overwrite";
    ck.target_node = -1;
    ck.target_group = -1;
    ck.evidence_kind = "MEASURED";
    const double amp_total = (ck.r_total > 0U)
        ? (static_cast<double>(parity_sectors_bp) / static_cast<double>(ck.r_total))
        : 0.0;
    const double amp_touched = (r_touched > 0U)
        ? (static_cast<double>(parity_sectors_bp) / static_cast<double>(r_touched))
        : 0.0;
    const uint64_t rmw_bytes = static_cast<uint64_t>(parity_sectors_bp) * 4096ULL * 2ULL;
    char tail[256];
    std::snprintf(
        tail, sizeof(tail),
        ",4k_aligned,%u,%llu,%llu,%u,%u,%u,%u,%.4f,%.4f,%llu,%llu,%llu,0,0",
        data_node,
        static_cast<unsigned long long>(write_offset),
        static_cast<unsigned long long>(write_len),
        r_touched, elem_pkts_touched, parity_sectors_bp, parity_extents_mp,
        amp_total, amp_touched,
        static_cast<unsigned long long>(rmw_bytes),
        static_cast<unsigned long long>(write_len),
        static_cast<unsigned long long>(static_cast<uint64_t>(parity_sectors_bp) * 4096ULL));
    out.w4.write_line(format_common_key(ck) + tail);
}

bool emit_axis5_encode(
    ArenaOutputs& out,
    const CommonKey& base_ck,
    const CachePlan& cp,
    uint32_t rep_id,
    uint64_t distinct_bytes,
    uint64_t plan_ns,
    uint64_t encode_ns,
    uint64_t verify_ns,
    uint64_t plan_bytes,
    uint64_t sched_bytes,
    uint64_t ws_bytes,
    uint64_t total_live_bytes,
    const AllocWindowCounts& wc,
    const std::string& kat_prefix) {
    const std::string eff_cache = effective_op_cache_regime(cp, out.llc_bytes, distinct_bytes);
    if (cp.cache_regime == "cold_dram" && eff_cache != "cold_dram") {
        if (cp.strict_cold_required) {
            std::fprintf(stderr,
                         "[bench_adapter_lynx] Explicit --cache-regime cold_dram violated by op=encode "
                         "(pool=%u rotating=%llu B <= 4*LLC=%llu B)\n",
                         cp.pool_stripes,
                         static_cast<unsigned long long>(distinct_bytes),
                         static_cast<unsigned long long>(4ULL * out.llc_bytes));
            return false;
        }
        return true;
    }
    if (!out.w5.is_open()) return true;
    CommonKey ck = base_ck;
    ck.axis = 5U;
    ck.cache_regime = eff_cache;
    ck.workload_block_id = "blk_" + std::to_string(rep_id);
    ck.observation_id = "ax5_lynx_" + std::to_string(++out.obs5);
    ck.rep_id = rep_id;
    ck.failure_mask = "0";
    ck.failure_class = "encode";
    ck.target_node = -1;
    ck.target_group = -1;
    ck.evidence_kind = "MEASURED";
    char tail[384];
    if (out.alloc_ctrl.hooks_compiled && wc.audit_enabled) {
        std::snprintf(
            tail, sizeof(tail),
            ",encode,warm_plan,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,0,%s",
            cp.pool_stripes,
            static_cast<unsigned long long>(distinct_bytes),
            static_cast<unsigned long long>(plan_ns),
            static_cast<unsigned long long>(encode_ns),
            static_cast<unsigned long long>(verify_ns),
            static_cast<unsigned long long>(plan_bytes),
            static_cast<unsigned long long>(sched_bytes),
            static_cast<unsigned long long>(ws_bytes),
            static_cast<unsigned long long>(total_live_bytes),
            static_cast<unsigned long long>(out.alloc_ctrl.total_count),
            static_cast<unsigned long long>(wc.heap_allocs),
            static_cast<unsigned long long>(wc.vm_syscalls),
            static_cast<unsigned long long>(wc.cumulative_requested_bytes),
            kat_prefix.c_str());
    } else {
        std::snprintf(
            tail, sizeof(tail),
            ",encode,warm_plan,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,,,,,,%s",
            cp.pool_stripes,
            static_cast<unsigned long long>(distinct_bytes),
            static_cast<unsigned long long>(plan_ns),
            static_cast<unsigned long long>(encode_ns),
            static_cast<unsigned long long>(verify_ns),
            static_cast<unsigned long long>(plan_bytes),
            static_cast<unsigned long long>(sched_bytes),
            static_cast<unsigned long long>(ws_bytes),
            static_cast<unsigned long long>(total_live_bytes),
            kat_prefix.c_str());
    }
    out.w5.write_line(format_common_key(ck) + tail);
    return true;
}

void emit_axis5_unsupported(
    ArenaOutputs& out,
    const CommonKey& base_ck,
    const char* reason) {
    if (!out.w5.is_open()) return;
    CommonKey ck = base_ck;
    ck.axis = 5U;
    ck.observation_id = "ax5_lynx_" + std::to_string(++out.obs5);
    ck.failure_mask = "0";
    ck.failure_class = "encode";
    ck.target_node = -1;
    ck.target_group = -1;
    ck.evidence_kind = "MEASURED";
    ck.status = "UNSUPPORTED";
    ck.unsupported_reason = reason;
    out.w5.write_line(format_common_key(ck) + ",encode,warm_plan,0,0,0,0,0,0,0,0,0,,,,,,");
}

void emit_axis7_integrity(
    ArenaOutputs& out,
    const CommonKey& base_ck,
    const std::string& fault_pattern,
    const char* failure_mask,
    const char* fault_coords_json,
    uint32_t e_injected,
    uint32_t s_injected,
    uint32_t syndrome_rank,
    bool auth_enabled,
    const char* expected_status,
    const char* actual_status,
    uint64_t logical_bytes,
    uint64_t phys_bytes,
    uint32_t detected_count,
    uint64_t locate_ns,
    uint64_t correct_ns,
    uint64_t sha256_ns,
    uint64_t commit_ns,
    uint64_t changed_payload_bytes,
    uint64_t changed_report_bytes,
    uint32_t false_accept,
    uint32_t false_reject,
    uint32_t eligible_positions_override = 0U) {
    if (!out.w7.is_open()) return;
    CommonKey ck = base_ck;
    ck.axis = 7U;
    ck.observation_id = "ax7_lynx_" + std::to_string(++out.obs7);
    ck.failure_mask = failure_mask;
    ck.failure_class = "silent_ec";
    ck.target_node = -1;
    ck.target_group = -1;
    ck.evidence_kind = "MEASURED";
    const uint32_t elig = (eligible_positions_override > 0U) ? eligible_positions_override : ck.n;
    char tail[448];
    std::snprintf(
        tail, sizeof(tail),
        ",7B,,,,,,%s,%s,%u,%u,%u,%u,%s,%s,%u,%llu,%llu,0,%u,0,0,0,%llu,%llu,0,%llu,%llu,%llu,%llu,%u,%u",
        fault_pattern.c_str(),
        fault_coords_json,
        e_injected, s_injected, syndrome_rank, auth_enabled ? 1U : 0U,
        expected_status, actual_status, elig,
        static_cast<unsigned long long>(logical_bytes),
        static_cast<unsigned long long>(phys_bytes),
        detected_count,
        static_cast<unsigned long long>(locate_ns),
        static_cast<unsigned long long>(correct_ns),
        static_cast<unsigned long long>(sha256_ns),
        static_cast<unsigned long long>(commit_ns),
        static_cast<unsigned long long>(changed_payload_bytes),
        static_cast<unsigned long long>(changed_report_bytes),
        false_accept, false_reject);
    out.w7.write_line(format_common_key(ck) + tail);
}

// Compute concrete 4 KiB write-amplification metrics across r_count parity shards:
// returns exact r_touched, elementary_packets_touched (out of r_count * alpha),
// parity_sectors_bP (4 KiB sectors), and parity_extents_mP (contiguous 4 KiB runs).
struct ConcreteOverwriteStats {
    uint32_t r_touched = 0U;
    uint32_t elem_pkts_touched = 0U;
    uint32_t parity_sectors_bp = 0U;
    uint32_t parity_extents_mp = 0U;
};

ConcreteOverwriteStats measure_concrete_parity_diff(
    const uint8_t* const* orig_par,
    const uint8_t* const* mod_par,
    uint32_t r_count,
    uint64_t s_eff,
    uint32_t alpha) noexcept {
    ConcreteOverwriteStats st{};
    const size_t nsec = static_cast<size_t>((s_eff + 4095ULL) / 4096ULL);
    const size_t pkt_b = (alpha > 0U) ? static_cast<size_t>(s_eff / alpha) : static_cast<size_t>(s_eff);
    for (uint32_t j = 0U; j < r_count; ++j) {
        bool prev_diff = false;
        bool any_diff = false;
        for (size_t s = 0U; s < nsec; ++s) {
            const size_t off = s * 4096U;
            const size_t clen = std::min<size_t>(4096U, static_cast<size_t>(s_eff) - off);
            const bool diff = std::memcmp(mod_par[j] + off, orig_par[j] + off, clen) != 0;
            if (diff) {
                ++st.parity_sectors_bp;
                any_diff = true;
                if (!prev_diff) ++st.parity_extents_mp;
            }
            prev_diff = diff;
        }
        if (any_diff) {
            ++st.r_touched;
            for (uint32_t p = 0U; p < alpha; ++p) {
                if (std::memcmp(mod_par[j] + static_cast<size_t>(p) * pkt_b,
                                orig_par[j] + static_cast<size_t>(p) * pkt_b, pkt_b) != 0) {
                    ++st.elem_pkts_touched;
                }
            }
        }
    }
    return st;
}

uint64_t aligned_4k_stripe_phys_bytes(uint32_t n_nodes, uint64_t s_eff) noexcept {
    const uint64_t per_node = align_shard_up(s_eff, 4096ULL);
    return static_cast<uint64_t>(n_nodes) * per_node;
}

// Convert frozen A2 CoalesceOutputs into per-helper TargetRepairIoSummary for Axis 1 & DERIVED models.
TargetRepairIoSummary summarize_a2_coalesce(
    uint32_t target,
    uint32_t n_nodes,
    const lynx_internal::io::CoalesceOutputs& co,
    uint64_t max_transfer_bytes) {
    TargetRepairIoSummary io{};
    io.target_node = target;

    std::vector<std::vector<ByteInterval>> exact_by_node(n_nodes);
    std::vector<std::vector<ByteInterval>> phys_by_node(n_nodes);
    for (size_t i = 0U; i < co.exact_count; ++i) {
        const uint32_t node = co.exact[i].node;
        if (node < n_nodes && co.exact[i].len > 0ULL) {
            exact_by_node[node].push_back(ByteInterval{co.exact[i].off, co.exact[i].len});
        }
    }
    for (size_t i = 0U; i < co.source_count; ++i) {
        const uint32_t node = co.sources[i].node;
        if (node < n_nodes && co.sources[i].len > 0ULL) {
            phys_by_node[node].push_back(ByteInterval{co.sources[i].off, co.sources[i].len});
        }
    }
    for (uint32_t h = 0U; h < n_nodes; ++h) {
        if (exact_by_node[h].empty() && phys_by_node[h].empty()) continue;
        HelperIoStats hst = compute_helper_io_stats(h, exact_by_node[h], 4096U, 0ULL, 0ULL, max_transfer_bytes);
        if (!phys_by_node[h].empty()) {
            uint64_t psum = 0ULL;
            uint32_t cmds = 0U;
            for (const auto& iv : phys_by_node[h]) {
                const uint64_t len = iv.len;
                psum += len;
                cmds += static_cast<uint32_t>((len + max_transfer_bytes - 1ULL) / max_transfer_bytes);
            }
            hst.coalesced_bytes = psum;
            hst.sector_4k_bytes = psum;
            hst.overread_bytes = (psum > hst.logical_bytes) ? (psum - hst.logical_bytes) : 0ULL;
            hst.extents_coalesced = static_cast<uint32_t>(phys_by_node[h].size());
            hst.nvme_split_cmds = cmds;
            hst.net_raw_bytes = psum;
        }
        io.helpers.push_back(hst);
        io.logical_bytes += hst.logical_bytes;
        io.sector_4k_bytes += hst.sector_4k_bytes;
        io.coalesced_bytes += hst.coalesced_bytes;
        io.overread_bytes += hst.overread_bytes;
        io.max_extents_coalesced = std::max(io.max_extents_coalesced, hst.extents_coalesced);
        ++io.helper_count;
    }
    return io;
}

// ============================================================================
// FAMILY 1: Clay 100 (HELPER_MINIMAX & SECTOR_AWARE) + SHARED16 101
// ============================================================================
#if defined(LYNX_BENCH_HAS_CLAY_ENGINE) && LYNX_BENCH_HAS_CLAY_ENGINE
struct ClaySpec {
    const char* geom;
    const char* variant;
    LynxProfile profile;
    LynxLayout layout;
    const char* layout_str;
    uint32_t k;
    uint32_t r;
    uint64_t smoke_s;
    bool isa_smoke_rep;
};

bool run_family_clay(const CliArgs& cli, const std::vector<LynxCpuIsa>& host_isas, ArenaOutputs& out) {
    static const ClaySpec specs[] = {
        {"10+4", "lynx_clay100_minimax",      LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_HELPER_MINIMAX, "6", 10U, 4U, 65536ULL, false},
        {"16+4", "lynx_clay100_minimax",      LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_HELPER_MINIMAX, "6", 16U, 4U, 65536ULL, false},
        {"16+4", "lynx_clay100_sector_aware", LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_SECTOR_AWARE,   "4", 16U, 4U, 65536ULL, false},
        {"10+4", "lynx_clay101_shared16",     LYNX_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE,  "7", 10U, 4U, 16384ULL, true},
        {"16+4", "lynx_clay101_shared16",     LYNX_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE,  "7", 16U, 4U, 16384ULL, false}
    };

    const LynxCpuIsa best_isa = lynx_detected_isa();
    for (const auto& sp : specs) {
        const uint32_t n = sp.k + sp.r;
        const std::vector<LynxCpuIsa> isas =
            (cli.isa_sweep || (cli.smoke && sp.isa_smoke_rep))
                ? host_isas
                : std::vector<LynxCpuIsa>{best_isa};

        std::vector<uint64_t> tiers = !cli.shard_sizes.empty() ? cli.shard_sizes : std::vector<uint64_t>{sp.smoke_s};

        uint64_t last_s_eff = 0ULL;
        uint32_t last_alpha = 0U;
        bool any_supported_tier_passed = false;

        for (uint64_t s_req : tiers) {
            lynx_config_t probe_cfg{};
            probe_cfg.struct_size = sizeof(probe_cfg);
            probe_cfg.family = LYNX_CODE_CLAY;
            probe_cfg.profile = sp.profile;
            probe_cfg.layout = sp.layout;
            probe_cfg.k = sp.k;
            probe_cfg.r = sp.r;
            probe_cfg.shard_bytes = 0ULL;
            lynx_info_t info{};
            info.struct_size = sizeof(info);
            if (lynx_describe(&probe_cfg, nullptr, LYNX_ISA_AUTO, &info) != LYNX_SUCCESS) {
                std::fprintf(stderr, "[bench_adapter_lynx] clay describe failed %s\n", sp.variant);
                return false;
            }
            uint64_t s_eff = 0ULL;
            uint64_t ring_shards_b = 0ULL;
            const bool overflow_s = !align_shard_up_checked(s_req, info.shard_multiple, s_eff) ||
                                    !checked_mul_u64(static_cast<uint64_t>(n + sp.r + 1U), s_eff, ring_shards_b) ||
                                    ring_shards_b > (std::numeric_limits<uint64_t>::max() - sizeof(lynx_hash_t)) ||
                                    s_eff > (1ULL << 40U);
            last_s_eff = overflow_s ? s_req : s_eff;
            last_alpha = info.alpha;
            if (overflow_s || exceeds_4x_tier(s_eff, s_req)) {
                CommonKey uck;
                uck.run_id = cli.run_id;
                uck.cell_id = canonical_cell_id(sp.geom, s_req);
                uck.geometry = sp.geom;
                uck.k = sp.k; uck.n = n; uck.r_total = sp.r; uck.r_global = sp.r; uck.l_local = -1;
                uck.s_requested_bytes = s_req;
                uck.s_effective_bytes = overflow_s ? s_req : s_eff;
                uck.s_allocated_bytes = overflow_s ? s_req : s_eff;
                uck.codec_id = "lynx"; uck.adapter_variant = sp.variant;
                uck.profile_id = std::to_string(static_cast<uint32_t>(sp.profile));
                uck.layout_id = sp.layout_str;
                uck.wire_hash = hash_to_hex(info.wire_hash, 8U);
                uck.field_id = "GF256_0x11D"; uck.field_bits = 8U; uck.alpha = info.alpha;
                uck.isa_requested = (isas.size() > 1U) ? isa_to_str(best_isa) : "AUTO";
                uck.isa_actual = isa_to_str(best_isa);
                uck.threads = 1U; uck.cache_regime = "unsupported";
                emit_axis5_unsupported(out, uck, overflow_s ? "shard_size_overflow" : "min_shard_exceeds_4x_tier");
                continue;
            }
            const size_t sub_b = static_cast<size_t>(s_eff / info.alpha);

            // Initialize best_isa reference plan ONCE per (contender, s_eff) for A2 I/O sizing & ring pre-encoding.
            lynx_config_t cfg = probe_cfg;
            cfg.shard_bytes = s_eff;
            lynx_clay::ClayEnginePlan best_plan{};
            if (lynx_clay::clay_engine_init(&cfg, best_isa, &best_plan) != LYNX_SUCCESS || best_plan.isa != best_isa) {
                std::fprintf(stderr, "[bench_adapter_lynx] clay best_isa init failed %s\n", sp.variant);
                return false;
            }
            const size_t best_enc_ws_b = lynx_clay::clay_engine_workspace_bytes(&best_plan, lynx_clay::CLAY_ENGINE_OP_ENCODE, 0U);
            const size_t best_plan_rep_ws_b = lynx_clay::clay_engine_plan_repair_workspace_bytes(&best_plan, nullptr, 0U);
            AlignedBuffer best_ws;
            if (!best_ws.allocate(std::max({best_enc_ws_b, best_plan_rep_ws_b, size_t{64U}}), 64U)) return false;

            const size_t max_ranges = static_cast<size_t>(n) * info.alpha + 64U;
            std::vector<lynx_range_t> exact_buf(max_ranges);
            std::vector<lynx_source_t> src_buf(max_ranges);
            std::vector<lynx_piece_t> map_buf(max_ranges * 2U);

            auto plan_clay_node_with = [&](const lynx_clay::ClayEnginePlan& pl, void* pws, size_t pws_b,
                                           uint32_t target, lynx_internal::io::CoalesceOutputs& co_out,
                                           uint64_t& sched_ns_out) -> bool {
                lynx_clay::ClayRepairPlanRequest rreq{};
                rreq.erased_nodes = &target;
                rreq.num_erased = 1U;
                rreq.request_flags = 0U;
                rreq.subpacket_bytes = sub_b;
                rreq.limits = nullptr;
                co_out = {};
                co_out.exact = exact_buf.data();
                co_out.exact_cap = exact_buf.size();
                co_out.sources = src_buf.data();
                co_out.sources_cap = src_buf.size();
                co_out.map = map_buf.data();
                co_out.map_cap = map_buf.size();
                alloc_audit_begin();
                const uint64_t s0 = steady_now_ns();
                const LynxResult rc = lynx_clay::clay_engine_plan_repair(&pl, &rreq, pws, pws_b, &co_out);
                sched_ns_out = steady_now_ns() - s0;
                const AllocWindowCounts wc_p = alloc_audit_end();
                if (rc != LYNX_SUCCESS) {
                    std::fprintf(stderr, "[bench_adapter_lynx] clay_engine_plan_repair FAILED %s target=%u rc=%d\n",
                                 sp.variant, target, static_cast<int>(rc));
                    return false;
                }
                return check_zero_alloc(out, "clay_plan_repair", wc_p);
            };

            // Determine exact Axis 1 I/O & single-repair minimum distinct footprint BEFORE sizing cold rings!
            TargetRepairIoSummary target0_io{};
            TargetRepairIoSummary parity0_io{};
            std::vector<TargetRepairIoSummary> all_node_io(n);
            for (uint32_t t = 0U; t < n; ++t) {
                lynx_internal::io::CoalesceOutputs co{};
                uint64_t s_ns = 0ULL;
                if (!plan_clay_node_with(best_plan, best_ws.data(), best_plan_rep_ws_b, t, co, s_ns)) return false;
                all_node_io[t] = summarize_a2_coalesce(t, n, co, 131072ULL);
            }
            target0_io = all_node_io[0];
            parity0_io = all_node_io[sp.k];

            // Size cold rings strictly from rotating per-stripe bytes (excluding fixed scratch outputs!)
            // and budget ALL ring allocations (ref_shards + enc_par_ring + corrupt0_ring + stripe_digests)!
            const uint64_t min_op_rotating = std::min({
                target0_io.logical_bytes,
                parity0_io.logical_bytes,
                static_cast<uint64_t>(n - sp.r) * s_eff
            });
            const uint64_t ring_per_stripe = ring_shards_b + sizeof(lynx_hash_t);
            std::vector<CachePlan> cplans;
            if (!build_cache_plans(cli, out.llc_bytes, ring_per_stripe, static_cast<uint64_t>(n) * s_eff, min_op_rotating, cplans)) {
                return false;
            }

            const std::string wh = hash_to_hex(best_plan.wire_hash, 8U);
            bool io_emitted_for_tier = false;

            // Allocate & pre-encode reference ring ONCE per (contender, s_eff, cache_plan) with best_isa!
            for (const auto& cp : cplans) {
                if (cp.unsupported_regime) {
                    CommonKey uck;
                    uck.run_id = cli.run_id;
                    uck.cell_id = canonical_cell_id(sp.geom, s_req);
                    uck.geometry = sp.geom;
                    uck.k = sp.k; uck.n = n; uck.r_total = sp.r; uck.r_global = sp.r; uck.l_local = -1;
                    uck.s_requested_bytes = s_req; uck.s_effective_bytes = s_eff; uck.s_allocated_bytes = s_eff;
                    uck.codec_id = "lynx"; uck.adapter_variant = sp.variant;
                    uck.profile_id = std::to_string(static_cast<uint32_t>(sp.profile));
                    uck.layout_id = sp.layout_str;
                    uck.wire_hash = wh;
                    uck.field_id = "GF256_0x11D"; uck.field_bits = 8U; uck.alpha = info.alpha;
                    uck.isa_requested = (isas.size() > 1U) ? isa_to_str(best_isa) : "AUTO";
                    uck.isa_actual = isa_to_str(best_isa);
                    uck.threads = 1U; uck.cache_regime = "unsupported";
                    emit_axis5_unsupported(out, uck, cp.unsupported_reason);
                    continue;
                }
                const uint32_t np = cp.pool_stripes;
                std::vector<AlignedBuffer> ref_shards(static_cast<size_t>(np) * n);
                std::vector<AlignedBuffer> enc_par_ring(static_cast<size_t>(np) * sp.r);
                std::vector<AlignedBuffer> corrupt0_ring(np);
                std::vector<lynx_hash_t> stripe_digests(np);
                for (uint32_t ps = 0U; ps < np; ++ps) {
                    for (uint32_t i = 0U; i < n; ++i) {
                        const size_t idx = static_cast<size_t>(ps) * n + i;
                        if (!ref_shards[idx].allocate(static_cast<size_t>(s_eff), 64U)) return false;
                        if (i < sp.k) {
                            fill_deterministic_payload(
                                ref_shards[idx].data(), static_cast<size_t>(s_eff), kMasterSeed, kStreamPayloadFill,
                                (static_cast<uint64_t>(sp.profile) << 24U) ^ (static_cast<uint64_t>(ps) << 10U) ^ i);
                        } else {
                            ref_shards[idx].poison(0xAA);
                        }
                    }
                    for (uint32_t j = 0U; j < sp.r; ++j) {
                        const size_t pidx = static_cast<size_t>(ps) * sp.r + j;
                        if (!enc_par_ring[pidx].allocate(static_cast<size_t>(s_eff), 64U)) return false;
                        enc_par_ring[pidx].poison(0xAA);
                    }
                    if (!corrupt0_ring[ps].allocate(static_cast<size_t>(s_eff), 64U)) return false;
                    corrupt0_ring[ps].poison(0x99);
                }
                std::vector<const uint8_t*> d_ptrs(sp.k, nullptr);
                std::vector<uint8_t*> p_ptrs(sp.r, nullptr);
                std::vector<const uint8_t*> all_ptrs(n, nullptr);
                std::vector<lynx_ro_t> pre_ro(sp.k);
                for (uint32_t ps = 0U; ps < np; ++ps) {
                    for (uint32_t i = 0U; i < sp.k; ++i) {
                        d_ptrs[i] = ref_shards[static_cast<size_t>(ps) * n + i].data();
                        pre_ro[i] = lynx_ro_t{d_ptrs[i], static_cast<size_t>(s_eff)};
                    }
                    for (uint32_t j = 0U; j < sp.r; ++j) p_ptrs[j] = ref_shards[static_cast<size_t>(ps) * n + sp.k + j].data();
                    if (lynx_clay::clay_engine_encode(&best_plan, d_ptrs.data(), p_ptrs.data(), sub_b, best_ws.data(), best_enc_ws_b) != LYNX_SUCCESS) {
                        std::fprintf(stderr, "[bench_adapter_lynx] clay reference pre-encode failed %s\n", sp.variant);
                        return false;
                    }
                    if (lynx_internal::integrity::compute_stripe_digest(
                            best_plan.wire_hash, 1ULL, 1ULL, pre_ro.data(), sp.k, static_cast<size_t>(s_eff),
                            &stripe_digests[ps]) != LYNX_SUCCESS) {
                        return false;
                    }
                }

                // Emit Axis 1 (all n nodes with exact clay_external_to_mother / r group!) + Axis 4 concrete probe ONCE per tier.
                if (!io_emitted_for_tier) {
                    CommonKey iock;
                    iock.run_id = cli.run_id;
                    iock.cell_id = canonical_cell_id(sp.geom, s_req);
                    iock.geometry = sp.geom;
                    iock.k = sp.k; iock.n = n; iock.r_total = sp.r; iock.r_global = sp.r; iock.l_local = -1;
                    iock.s_requested_bytes = s_req; iock.s_effective_bytes = s_eff; iock.s_allocated_bytes = s_eff;
                    iock.codec_id = "lynx"; iock.adapter_variant = sp.variant;
                    iock.profile_id = std::to_string(static_cast<uint32_t>(sp.profile));
                    iock.layout_id = sp.layout_str;
                    iock.wire_hash = wh;
                    iock.field_id = "GF256_0x11D"; iock.field_bits = 8U; iock.alpha = info.alpha;
                    iock.isa_requested = (isas.size() > 1U) ? isa_to_str(best_isa) : "AUTO";
                    iock.isa_actual = isa_to_str(best_isa);
                    iock.threads = 1U;
                    for (uint32_t t = 0U; t < n; ++t) {
                        const int32_t tgrp = static_cast<int32_t>(lynx_clay::clay_external_to_mother(best_plan.base.geom, t) / sp.r);
                        emit_axis1_target(out, iock, t, tgrp, all_node_io[t]);
                    }
                    // Concrete 4 KiB write amplification probe on data node 0 offset 0.
                    AlignedBuffer mod_d0;
                    if (!mod_d0.allocate(static_cast<size_t>(s_eff), 64U)) return false;
                    std::memcpy(mod_d0.data(), ref_shards[0].data(), static_cast<size_t>(s_eff));
                    const size_t wlen = std::min<size_t>(4096U, static_cast<size_t>(s_eff));
                    for (size_t b = 0U; b < wlen; ++b) mod_d0.data()[b] ^= 0x5AU;
                    for (uint32_t i = 0U; i < sp.k; ++i) d_ptrs[i] = (i == 0U) ? mod_d0.data() : ref_shards[i].data();
                    std::vector<AlignedBuffer> mod_par(sp.r);
                    std::vector<uint8_t*> mod_p(sp.r);
                    std::vector<const uint8_t*> orig_p(sp.r);
                    std::vector<const uint8_t*> mod_p_ro(sp.r);
                    for (uint32_t j = 0U; j < sp.r; ++j) {
                        if (!mod_par[j].allocate(static_cast<size_t>(s_eff), 64U)) return false;
                        mod_p[j] = mod_par[j].data();
                        mod_p_ro[j] = mod_par[j].data();
                        orig_p[j] = ref_shards[sp.k + j].data();
                    }
                    if (lynx_clay::clay_engine_encode(&best_plan, d_ptrs.data(), mod_p.data(), sub_b, best_ws.data(), best_enc_ws_b) != LYNX_SUCCESS) {
                        return false;
                    }
                    const ConcreteOverwriteStats ow = measure_concrete_parity_diff(orig_p.data(), mod_p_ro.data(), sp.r, s_eff, info.alpha);
                    emit_axis4_write(out, iock, 0U, 0ULL, wlen, ow.r_touched, ow.elem_pkts_touched, ow.parity_sectors_bp, ow.parity_extents_mp);
                    io_emitted_for_tier = true;
                }

                // Single shared ring cursor advancing continuously across ALL ops & ISAs (skipping slot 0 touched by Axis 4).
                uint32_t ring_cursor = (np > 1U) ? 1U : 0U;

                for (size_t isa_idx = 0U; isa_idx < isas.size(); ++isa_idx) {
                    const LynxCpuIsa isa = isas[isa_idx];
                    lynx_clay::ClayEnginePlan plan{};
                    const uint64_t p0 = steady_now_ns();
                    alloc_audit_begin();
                    const LynxResult ir = lynx_clay::clay_engine_init(&cfg, isa, &plan);
                    const AllocWindowCounts wc_init = alloc_audit_end();
                    const uint64_t plan_ns = steady_now_ns() - p0;
                    if (ir != LYNX_SUCCESS || plan.isa != isa || !check_zero_alloc(out, sp.variant, wc_init)) {
                        std::fprintf(stderr, "[bench_adapter_lynx] clay_engine_init failed %s isa=%s actual=%s rc=%d\n",
                                     sp.variant, isa_to_str(isa).c_str(), isa_to_str(plan.isa).c_str(), static_cast<int>(ir));
                        return false;
                    }

                    const size_t enc_ws_b = lynx_clay::clay_engine_workspace_bytes(&plan, lynx_clay::CLAY_ENGINE_OP_ENCODE, 0U);
                    const size_t ver_ws_b = lynx_clay::clay_engine_workspace_bytes(&plan, lynx_clay::CLAY_ENGINE_OP_VERIFY, 0U);
                    const size_t dec_ws_b = lynx_clay::clay_engine_workspace_bytes(&plan, lynx_clay::CLAY_ENGINE_OP_DECODE, 0U);
                    const size_t vtc_ws_b = lynx_clay::clay_engine_decode_vtc_workspace_bytes(&plan, sub_b, 1U);
                    const size_t plan_rep_ws_b = lynx_clay::clay_engine_plan_repair_workspace_bytes(&plan, nullptr, 0U);
                    const size_t ws_max = std::max({enc_ws_b, ver_ws_b, dec_ws_b, vtc_ws_b, plan_rep_ws_b, size_t{64U}});
                    AlignedBuffer ws;
                    if (!ws.allocate(ws_max, 64U)) return false;

                    CommonKey ck;
                    ck.run_id = cli.run_id;
                    ck.cell_id = canonical_cell_id(sp.geom, s_req);
                    ck.geometry = sp.geom;
                    ck.k = sp.k; ck.n = n; ck.r_total = sp.r; ck.r_global = sp.r; ck.l_local = -1;
                    ck.s_requested_bytes = s_req; ck.s_effective_bytes = s_eff; ck.s_allocated_bytes = s_eff;
                    ck.codec_id = "lynx"; ck.adapter_variant = sp.variant;
                    ck.profile_id = std::to_string(static_cast<uint32_t>(sp.profile));
                    ck.layout_id = sp.layout_str;
                    ck.wire_hash = wh;
                    ck.field_id = "GF256_0x11D"; ck.field_bits = 8U; ck.alpha = info.alpha;
                    ck.isa_requested = (isas.size() > 1U) ? isa_to_str(isa) : "AUTO";
                    ck.isa_actual = isa_to_str(plan.isa);
                    ck.threads = 1U;
                    ck.cache_regime = cp.cache_regime;

                    // Continuous ring cursor across warmup + timed reps (verify runs on offset stripe != enc_slot!).
                    const uint32_t warmups = cli.smoke ? 0U : 1U;
                    for (uint32_t u = 0U; u < warmups; ++u) {
                        const uint32_t ps = ring_cursor++ % np;
                        for (uint32_t i = 0U; i < sp.k; ++i) d_ptrs[i] = ref_shards[static_cast<size_t>(ps) * n + i].data();
                        for (uint32_t j = 0U; j < sp.r; ++j) p_ptrs[j] = enc_par_ring[static_cast<size_t>(ps) * sp.r + j].data();
                        if (lynx_clay::clay_engine_encode(&plan, d_ptrs.data(), p_ptrs.data(), sub_b, ws.data(), enc_ws_b) != LYNX_SUCCESS) return false;
                        for (uint32_t j = 0U; j < sp.r; ++j) enc_par_ring[static_cast<size_t>(ps) * sp.r + j].poison(0xAA);
                    }
                    const uint64_t budget_ns = max_op_budget_ns(cli);
                    uint64_t enc_elapsed_ns = 0ULL;
                    for (uint32_t rep = 0U; rep < cli.reps; ++rep) {
                        const uint32_t ps = ring_cursor++ % np;
                        const uint32_t vps = (np >= 2U) ? ((ps + np / 2U) % np) : ps;
                        for (uint32_t i = 0U; i < sp.k; ++i) d_ptrs[i] = ref_shards[static_cast<size_t>(ps) * n + i].data();
                        for (uint32_t j = 0U; j < sp.r; ++j) p_ptrs[j] = enc_par_ring[static_cast<size_t>(ps) * sp.r + j].data();
                        for (uint32_t i = 0U; i < n; ++i) all_ptrs[i] = ref_shards[static_cast<size_t>(vps) * n + i].data();

                        alloc_audit_begin();
                        const uint64_t e0 = steady_now_ns();
                        const LynxResult er = lynx_clay::clay_engine_encode(&plan, d_ptrs.data(), p_ptrs.data(), sub_b, ws.data(), enc_ws_b);
                        const uint64_t enc_ns = steady_now_ns() - e0;
                        const uint64_t v0 = steady_now_ns();
                        const LynxResult vr = lynx_clay::clay_engine_verify_stripe(&plan, all_ptrs.data(), sub_b, nullptr, ws.data(), ver_ws_b);
                        const uint64_t ver_ns = steady_now_ns() - v0;
                        const AllocWindowCounts wc_enc = alloc_audit_end();
                        if (er != LYNX_SUCCESS || vr != LYNX_SUCCESS || !check_zero_alloc(out, sp.variant, wc_enc)) {
                            std::fprintf(stderr, "[bench_adapter_lynx] clay encode/verify failed %s\n", sp.variant);
                            return false;
                        }
                        for (uint32_t j = 0U; j < sp.r; ++j) {
                            if (std::memcmp(enc_par_ring[static_cast<size_t>(ps) * sp.r + j].data(),
                                            ref_shards[static_cast<size_t>(ps) * n + sp.k + j].data(),
                                            static_cast<size_t>(s_eff)) != 0) {
                                std::fprintf(stderr, "[bench_adapter_lynx] clay encode memcmp mismatch %s p=%u\n", sp.variant, j);
                                return false;
                            }
                        }
                        const std::string kat_hex = payload_sha256_prefix(enc_par_ring[static_cast<size_t>(ps) * sp.r].data(), static_cast<size_t>(s_eff));
                        for (uint32_t j = 0U; j < sp.r; ++j) enc_par_ring[static_cast<size_t>(ps) * sp.r + j].poison(0xAA);

                        if (!emit_axis5_encode(
                                out, ck, cp, rep,
                                static_cast<uint64_t>(n) * s_eff,
                                plan_ns, enc_ns, ver_ns,
                                sizeof(lynx_clay::ClayEnginePlan), 0ULL, enc_ws_b,
                                sizeof(lynx_clay::ClayEnginePlan) + enc_ws_b,
                                wc_enc, kat_hex)) {
                            return false;
                        }
                        enc_elapsed_ns += enc_ns;
                        if (budget_ns > 0ULL && enc_elapsed_ns >= budget_ns) break;
                    }

                    // Axis 2: apples-to-apples unauthenticated zero-copy single-data & single-parity repair
                    // PLUS separate repair_single_leaf_vtc op timing ONE fused A3 leaf-VTC call directly!
                    AlignedBuffer rec0;
                    if (!rec0.allocate(static_cast<size_t>(s_eff), 64U)) return false;

                    auto run_clay_single = [&](uint32_t target, const char* op_name, const TargetRepairIoSummary& tio, bool with_leaf_vtc) -> bool {
                        lynx_internal::io::CoalesceOutputs co{};
                        uint64_t sched_ns = 0ULL;
                        if (!plan_clay_node_with(plan, ws.data(), plan_rep_ws_b, target, co, sched_ns)) return false;

                        std::vector<AlignedBuffer> tail_pads(co.source_count);
                        std::vector<lynx_ro_t> src_views(co.source_count);
                        size_t max_stitch = 0U;
                        for (size_t si = 0U; si < co.source_count; ++si) {
                            const uint64_t off = co.sources[si].off;
                            const uint64_t len = co.sources[si].len;
                            max_stitch = std::max(max_stitch, static_cast<size_t>(len));
                            if (off + len > s_eff) {
                                if (!tail_pads[si].allocate(std::max<size_t>(static_cast<size_t>(len), 64U), 64U)) return false;
                            }
                        }
                        const size_t cws_b = lynx_clay::clay_engine_coalesced_repair_workspace_bytes(
                            &plan, sub_b, 1U, co.exact_count, max_stitch, with_leaf_vtc);
                        AlignedBuffer cws;
                        if (!cws.allocate(cws_b + 64U, 64U)) return false;

                        const int32_t tgrp = static_cast<int32_t>(lynx_clay::clay_external_to_mother(plan.base.geom, target) / sp.r);
                        uint64_t op_elapsed_ns = 0ULL;
                        const uint32_t total_iters = warmups + cli.reps;
                        for (uint32_t it = 0U; it < total_iters; ++it) {
                            const bool timed = (it >= warmups);
                            const uint32_t rep = timed ? (it - warmups) : 0U;
                            const uint32_t ps = ring_cursor++ % np;
                            if (!plan_clay_node_with(plan, ws.data(), plan_rep_ws_b, target, co, sched_ns)) return false;

                            // Zero-copy slice pointers directly into ref_shards whenever off+len <= s_eff (no L2/L3 pre-warm!).
                            const uint64_t g0 = steady_now_ns();
                            for (size_t si = 0U; si < co.source_count; ++si) {
                                const uint32_t node = co.sources[si].node;
                                const uint64_t off = co.sources[si].off;
                                const uint64_t len = co.sources[si].len;
                                if (off + len <= s_eff) {
                                    src_views[si] = lynx_ro_t{ref_shards[static_cast<size_t>(ps) * n + node].data() + off, static_cast<size_t>(len)};
                                } else {
                                    const uint64_t copy_len = (off < s_eff) ? (s_eff - off) : 0ULL;
                                    if (copy_len > 0ULL) {
                                        std::memcpy(tail_pads[si].data(), ref_shards[static_cast<size_t>(ps) * n + node].data() + off,
                                                    static_cast<size_t>(copy_len));
                                    }
                                    if (copy_len < len) {
                                        std::memset(tail_pads[si].data() + copy_len, 0xDE, static_cast<size_t>(len - copy_len));
                                    }
                                    src_views[si] = lynx_ro_t{tail_pads[si].data(), static_cast<size_t>(len)};
                                }
                            }
                            const uint64_t gather_ns = steady_now_ns() - g0;

                            lynx_leaf_t leaf{};
                            lynx_integrity_t tauth{};
                            if (with_leaf_vtc) {
                                lynx_range_t leaf_range{};
                                leaf_range.node = target;
                                leaf_range.role = LYNX_STORED;
                                leaf_range.off = 0ULL;
                                leaf_range.len = s_eff;
                                leaf.generation = 1ULL;
                                if (lynx_internal::integrity::compute_leaf_digest(
                                        plan.wire_hash, 1ULL, 1ULL, leaf_range,
                                        ref_shards[static_cast<size_t>(ps) * n + target].data(), static_cast<size_t>(s_eff),
                                        &leaf.digest) != LYNX_SUCCESS) {
                                    std::fprintf(stderr, "[bench_adapter_lynx] clay compute_leaf_digest FAILED %s\n", sp.variant);
                                    return false;
                                }
                                tauth.struct_size = sizeof(tauth);
                                tauth.scheme = LYNX_LEAF_SHA256;
                                tauth.stripe_id = 1ULL;
                                tauth.generation = 1ULL;
                                tauth.leaves = &leaf;
                                tauth.leaf_count = 1U;
                            }

                            uint8_t* out_arr[1] = {rec0.data()};
                            rec0.poison(0xEE);
                            alloc_audit_begin();
                            const uint64_t x0 = steady_now_ns();
                            const LynxResult rr = lynx_clay::clay_engine_repair_from_coalesced(
                                &plan, &target, 1U, &co, src_views.data(), src_views.size(),
                                out_arr, sub_b, nullptr, with_leaf_vtc ? &tauth : nullptr, cws.data(), cws.size());
                            const uint64_t exec_ns = steady_now_ns() - x0;
                            const AllocWindowCounts wc_r = alloc_audit_end();

                            if (rr != LYNX_SUCCESS || !check_zero_alloc(out, "clay_repair_from_coalesced", wc_r) ||
                                std::memcmp(rec0.data(), ref_shards[static_cast<size_t>(ps) * n + target].data(), static_cast<size_t>(s_eff)) != 0) {
                                std::fprintf(stderr, "[bench_adapter_lynx] clay repair FAILED %s op=%s target=%u rc=%d\n",
                                             sp.variant, op_name, target, static_cast<int>(rr));
                                return false;
                            }
                            if (timed) {
                                if (!emit_axis2_op(
                                        out, ck, cp, op_name, "single", single_node_failure_mask(target),
                                        static_cast<int32_t>(target), tgrp, rep,
                                        tio.logical_bytes + s_eff, tio.logical_bytes,
                                        plan_ns, sched_ns, gather_ns, exec_ns, 0ULL, s_eff,
                                        with_leaf_vtc ? nullptr : &tio, 1U)) {
                                    return false;
                                }
                                op_elapsed_ns += exec_ns;
                                if (budget_ns > 0ULL && op_elapsed_ns >= budget_ns) break;
                            }
                        }
                        return true;
                    };

                    if (!run_clay_single(0U, "repair_single", target0_io, false)) return false;
                    if (!run_clay_single(sp.k, "repair_single_parity", parity0_io, false)) return false;
                    if (!run_clay_single(0U, "repair_single_leaf_vtc", target0_io, true)) return false;

                    // Axis 2: same-group pair, cross-group pair, and full R-erasure multi-node decode.
                    auto run_clay_decode = [&](const std::vector<uint32_t>& erased, const char* op_name, const char* fclass) -> bool {
                        const uint32_t ne = static_cast<uint32_t>(erased.size());
                        std::vector<AlignedBuffer> outs(ne);
                        std::vector<uint8_t*> out_ptrs(ne);
                        for (uint32_t i = 0U; i < ne; ++i) {
                            if (!outs[i].allocate(static_cast<size_t>(s_eff), 64U)) return false;
                            out_ptrs[i] = outs[i].data();
                        }
                        std::vector<const uint8_t*> in_s(n, nullptr);
                        uint64_t op_elapsed_ns = 0ULL;
                        const uint32_t total_iters = warmups + cli.reps;
                        for (uint32_t it = 0U; it < total_iters; ++it) {
                            const bool timed = (it >= warmups);
                            const uint32_t rep = timed ? (it - warmups) : 0U;
                            const uint32_t ps = ring_cursor++ % np;
                            for (uint32_t i = 0U; i < n; ++i) in_s[i] = ref_shards[static_cast<size_t>(ps) * n + i].data();
                            for (uint32_t e : erased) in_s[e] = nullptr;
                            for (auto& ob : outs) ob.poison(0x77);
                            alloc_audit_begin();
                            const uint64_t x0 = steady_now_ns();
                            const LynxResult dr = lynx_clay::clay_engine_decode(
                                &plan, erased.data(), ne, in_s.data(), out_ptrs.data(), sub_b, ws.data(), dec_ws_b);
                            const uint64_t exec_ns = steady_now_ns() - x0;
                            const AllocWindowCounts wc_d = alloc_audit_end();
                            if (dr != LYNX_SUCCESS || !check_zero_alloc(out, "clay_decode", wc_d)) {
                                std::fprintf(stderr, "[bench_adapter_lynx] clay decode FAILED %s op=%s rc=%d\n", sp.variant, op_name, static_cast<int>(dr));
                                return false;
                            }
                            for (uint32_t i = 0U; i < ne; ++i) {
                                if (std::memcmp(outs[i].data(), ref_shards[static_cast<size_t>(ps) * n + erased[i]].data(), static_cast<size_t>(s_eff)) != 0) {
                                    std::fprintf(stderr, "[bench_adapter_lynx] clay decode memcmp mismatch %s\n", sp.variant);
                                    return false;
                                }
                            }
                            if (timed) {
                                if (!emit_axis2_op(
                                        out, ck, cp, op_name, fclass, multi_node_failure_mask(erased.data(), ne),
                                        -1, -1, rep, static_cast<uint64_t>(n) * s_eff,
                                        static_cast<uint64_t>(n - ne) * s_eff,
                                        plan_ns, 0ULL, 0ULL, exec_ns, 0ULL, static_cast<uint64_t>(ne) * s_eff, nullptr, ne)) {
                                    return false;
                                }
                                op_elapsed_ns += exec_ns;
                                if (budget_ns > 0ULL && op_elapsed_ns >= budget_ns) break;
                            }
                        }
                        return true;
                    };
                    // Pick genuine same-group & cross-group pairs from clay_external_to_mother / r.
                    uint32_t same_b = 1U;
                    uint32_t cross_b = sp.r;
                    const uint32_t g0 = lynx_clay::clay_external_to_mother(plan.base.geom, 0U) / sp.r;
                    for (uint32_t j = 1U; j < sp.k; ++j) {
                        const uint32_t gj = lynx_clay::clay_external_to_mother(plan.base.geom, j) / sp.r;
                        if (gj == g0) { same_b = j; break; }
                    }
                    for (uint32_t j = 1U; j < sp.k; ++j) {
                        const uint32_t gj = lynx_clay::clay_external_to_mother(plan.base.geom, j) / sp.r;
                        if (gj != g0) { cross_b = j; break; }
                    }
                    if (!run_clay_decode({0U, same_b}, "repair_pair_same_group", "pair")) return false;
                    if (!run_clay_decode({0U, cross_b}, "repair_pair_cross_group", "pair")) return false;
                    std::vector<uint32_t> multi_er;
                    for (uint32_t j = 0U; j < sp.r; ++j) multi_er.push_back(j);
                    if (!run_clay_decode(multi_er, "decode_multi", "multi")) return false;
                    if (sp.r >= 3U && sp.k >= 10U) {
                        if (!run_clay_decode({0U, 4U, 8U}, "decode_triple_3grp", "multi")) return false;
                        const char* p029_label = (sp.profile == LYNX_CLAY_SHARED16)
                            ? "decode_triple_singular_prefix"
                            : "decode_triple_2grp_skew";
                        if (!run_clay_decode({0U, 2U, 9U}, p029_label, "multi")) return false;
                    }
                    if (sp.r >= 4U && sp.k >= 10U) {
                        const uint32_t g3_node = (sp.k >= 13U) ? 12U : sp.k;
                        if (!run_clay_decode({0U, 4U, 8U, g3_node}, "decode_quad_4grp", "multi")) return false;
                        if (!run_clay_decode({0U, 1U, 4U, 5U}, "decode_quad_2grp", "multi")) return false;
                    }

                    // Axis 7 + Axis 2 heal_auth_ec: zero-memcpy rotating cold-ring A3 VTC heal + FULL n-shard forged-digest proof!
                    {
                        std::vector<lynx_rw_t> rw_views(n);
                        lynx_integrity_t sauth{};
                        sauth.struct_size = sizeof(sauth);
                        sauth.scheme = LYNX_STRIPE_SHA256;
                        sauth.stripe_id = 1ULL;
                        sauth.generation = 1ULL;
                        const uint32_t er0 = 0U;
                        const uint64_t log_b = static_cast<uint64_t>(n) * s_eff;
                        const uint64_t phys_b = aligned_4k_stripe_phys_bytes(n, s_eff);

                        uint64_t h_elapsed_ns = 0ULL;
                        const uint32_t total_iters = warmups + cli.reps;
                        for (uint32_t it = 0U; it < total_iters; ++it) {
                            const bool timed = (it >= warmups);
                            const uint32_t rep = timed ? (it - warmups) : 0U;
                            const uint32_t ps = ring_cursor++ % np;
                            rw_views[0] = lynx_rw_t{corrupt0_ring[ps].data(), static_cast<size_t>(s_eff)};
                            for (uint32_t i = 1U; i < n; ++i) {
                                rw_views[i] = lynx_rw_t{ref_shards[static_cast<size_t>(ps) * n + i].data(), static_cast<size_t>(s_eff)};
                            }
                            sauth.expected_digest = stripe_digests[ps];

                            alloc_audit_begin();
                            const uint64_t h0 = steady_now_ns();
                            const LynxResult hr = lynx_clay::clay_engine_decode_vtc(
                                &plan, LYNX_EC_BOUNDED_DISTANCE, &sauth, &er0, 1U, rw_views.data(), sub_b, ws.data(), vtc_ws_b);
                            const uint64_t heal_ns = steady_now_ns() - h0;
                            const AllocWindowCounts wc_h = alloc_audit_end();
                            if (hr != LYNX_SUCCESS || !check_zero_alloc(out, "clay_decode_vtc", wc_h) ||
                                std::memcmp(corrupt0_ring[ps].data(), ref_shards[static_cast<size_t>(ps) * n + 0U].data(), static_cast<size_t>(s_eff)) != 0) {
                                std::fprintf(stderr, "[bench_adapter_lynx] clay decode_vtc positive FAILED %s rc=%d\n", sp.variant, static_cast<int>(hr));
                                return false;
                            }
                            corrupt0_ring[ps].poison(0x99); // Restore pre-corrupted slot outside timing for future wraps/ISAs
                            if (timed) {
                                if (!emit_axis2_op(
                                        out, ck, cp, "heal_auth_ec", "single", "0x1", 0, static_cast<int32_t>(g0),
                                        rep, log_b, log_b, plan_ns, 0ULL, 0ULL, heal_ns, 0ULL, s_eff, nullptr, 1U)) {
                                    return false;
                                }
                                if (rep == 0U) {
                                    emit_axis7_integrity(
                                        out, ck, "vtc_erasure_s1_auth", "0x1", "[0]", 0U, 1U, 1U, true,
                                        "LYNX_SUCCESS", "LYNX_SUCCESS", log_b, phys_b, 1U,
                                        0ULL, heal_ns, 0ULL, 0ULL, 0ULL, 0ULL, 0U, 0U);
                                }
                                h_elapsed_ns += heal_ns;
                                if (budget_ns > 0ULL && h_elapsed_ns >= budget_ns) break;
                            }
                        }

                        // Negative forged-digest VTC rejection: dedicated scratch snapshot of ALL n shards -> 0 allocs & 0 mutations!
                        std::vector<AlignedBuffer> rw_copy(n);
                        std::vector<AlignedBuffer> orig_snap(n);
                        for (uint32_t i = 0U; i < n; ++i) {
                            if (!rw_copy[i].allocate(static_cast<size_t>(s_eff), 64U) ||
                                !orig_snap[i].allocate(static_cast<size_t>(s_eff), 64U)) return false;
                            std::memcpy(rw_copy[i].data(), ref_shards[i].data(), static_cast<size_t>(s_eff));
                            rw_views[i] = lynx_rw_t{rw_copy[i].data(), static_cast<size_t>(s_eff)};
                        }
                        sauth.expected_digest = stripe_digests[0];
                        lynx_integrity_t bad_auth = sauth;
                        bad_auth.expected_digest.bytes[0] ^= 0x01U;
                        rw_copy[0].poison(0xA5);
                        for (uint32_t i = 0U; i < n; ++i) {
                            std::memcpy(orig_snap[i].data(), rw_copy[i].data(), static_cast<size_t>(s_eff));
                        }
                        alloc_audit_begin();
                        const uint64_t f0 = steady_now_ns();
                        const LynxResult br = lynx_clay::clay_engine_decode_vtc(
                            &plan, LYNX_EC_BOUNDED_DISTANCE, &bad_auth, &er0, 1U, rw_views.data(), sub_b, ws.data(), vtc_ws_b);
                        const uint64_t rej_ns = steady_now_ns() - f0;
                        const AllocWindowCounts wc_f = alloc_audit_end();
                        const uint64_t mutated = count_mutated_bytes_all(rw_copy, orig_snap, n, static_cast<size_t>(s_eff));
                        if (br != LYNX_INTEGRITY_FAILURE || mutated != 0ULL || !check_zero_alloc(out, "clay_decode_vtc_forged", wc_f)) {
                            std::fprintf(stderr, "[bench_adapter_lynx] clay decode_vtc forged FAILED %s rc=%d mut=%llu\n",
                                         sp.variant, static_cast<int>(br), static_cast<unsigned long long>(mutated));
                            return false;
                        }
                        if (!cp.has_dedicated_warm_pass) {
                            CommonKey ck_forged = ck;
                            ck_forged.cache_regime = cli.smoke ? "smoke_unwarmed" : "warm_cache";
                            emit_axis7_integrity(
                                out, ck_forged, "vtc_forged_digest_reject", "0x1", "[0]", 0U, 1U, 1U, true,
                                "LYNX_INTEGRITY_FAILURE", "LYNX_INTEGRITY_FAILURE", log_b, phys_b, 1U,
                                0ULL, rej_ns, 0ULL, 0ULL, mutated, 0ULL, 0U, 0U);
                        }
                    }
                    any_supported_tier_passed = true;
                    ++out.isa_runs_passed;
                }
            }
        }
        if (any_supported_tier_passed) {
            ++out.contenders_passed;
        }
        std::printf("[bench_adapter_lynx] [CLAY]   %-26s geom=%-5s S=%7llu alpha=%4u isas=%zu %s\n",
                    sp.variant, sp.geom, static_cast<unsigned long long>(last_s_eff), last_alpha, isas.size(),
                    any_supported_tier_passed ? "PASS" : "UNSUPPORTED_ONLY");
    }
    return true;
}
#endif // LYNX_BENCH_HAS_CLAY_ENGINE

// ============================================================================
// FAMILY 2: Cyclic & Transpose (201, 202, 211, 212, 213, 230 Flat T16)
// ============================================================================
#if defined(LYNX_BENCH_HAS_CYCLIC_ENGINE) && LYNX_BENCH_HAS_CYCLIC_ENGINE
struct CyclicSpec {
    const char* variant;
    LynxProfile profile;
    LynxLayout layout;
    const char* layout_str;
    uint32_t k;
    uint32_t r;
    uint32_t alpha;
    uint64_t smoke_sub_b;
    bool has_bdd;
    bool has_witness;
    bool isa_smoke_rep;
};

int32_t cyclic_target_group_exact(const lynx::cyclic::CyclicEnginePlan& plan, uint32_t t) noexcept {
    if (plan.profile == LYNX_PROFILE_CYCLIC_DFT_G3 || plan.profile == LYNX_PROFILE_CYCLIC_DFT_G4) {
        return static_cast<int32_t>(plan.impl.dft.node_group[t]);
    }
    if (plan.profile == LYNX_PROFILE_TRANSPOSE_FLAT_T16) {
        return static_cast<int32_t>(lynx::cyclic::t16_ext_group(t));
    }
    return -1; // 211/212/213 F2 profiles are ungrouped MDS
}

bool run_family_cyclic(const CliArgs& cli, const std::vector<LynxCpuIsa>& host_isas, ArenaOutputs& out) {
    static const CyclicSpec specs[] = {
        {"lynx_cyc201_dft_g3",   LYNX_PROFILE_CYCLIC_DFT_G3,      LYNX_LAYOUT_GRAY_BUCKET, "5", 64U, 16U,  225U,   64U, true,  true,  false},
        {"lynx_cyc202_dft_g4",   LYNX_PROFILE_CYCLIC_DFT_G4,      LYNX_LAYOUT_GRAY_BUCKET, "5", 64U, 16U, 3375U,   16U, true,  true,  false},
        {"lynx_cyc211_f2_255",   LYNX_PROFILE_CYCLIC_F2_255,      LYNX_LAYOUT_LINEAR,      "1", 64U, 16U,  128U,   64U, true,  false, false},
        {"lynx_cyc212_f2_257",   LYNX_PROFILE_CYCLIC_F2_257,      LYNX_LAYOUT_LINEAR,      "1", 64U, 16U,  256U,   64U, true,  false, false},
        {"lynx_cyc213_f2_4369",  LYNX_PROFILE_CYCLIC_F2_4369,     LYNX_LAYOUT_LINEAR,      "1", 64U, 16U, 4096U,   16U, true,  false, false},
        {"lynx_cyc230_flat_t16", LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR,      "1", 64U, 16U,   16U, 1024U, false, false, true}
    };

    const LynxCpuIsa best_isa = lynx_detected_isa();
    for (const auto& sp : specs) {
        const uint32_t n = sp.k + sp.r;
        const std::vector<LynxCpuIsa> isas =
            (cli.isa_sweep || (cli.smoke && sp.isa_smoke_rep))
                ? host_isas
                : std::vector<LynxCpuIsa>{best_isa};

        const uint64_t smoke_s = static_cast<uint64_t>(sp.alpha) * sp.smoke_sub_b;
        std::vector<uint64_t> tiers = !cli.shard_sizes.empty() ? cli.shard_sizes : std::vector<uint64_t>{smoke_s};

        uint64_t last_s_eff = 0ULL;
        bool any_supported_tier_passed = false;

        for (uint64_t s_req : tiers) {
            const uint64_t mult = cli.smoke
                ? (static_cast<uint64_t>(sp.alpha) * (sp.profile == LYNX_PROFILE_TRANSPOSE_FLAT_T16 ? 16ULL : 1ULL))
                : (static_cast<uint64_t>(sp.alpha) * 64ULL);
            uint64_t s_eff = 0ULL;
            uint64_t ring_shards_b = 0ULL;
            const bool overflow_s = !align_shard_up_checked(s_req, mult, s_eff) ||
                                    !checked_mul_u64(static_cast<uint64_t>(n + sp.r + 1U), s_eff, ring_shards_b) ||
                                    ring_shards_b > (std::numeric_limits<uint64_t>::max() - sizeof(lynx_hash_t)) ||
                                    s_eff > (1ULL << 40U);
            last_s_eff = overflow_s ? s_req : s_eff;

            lynx_config_t cfg{};
            cfg.struct_size = sizeof(cfg);
            cfg.family = LYNX_CODE_WIDE;
            cfg.profile = sp.profile;
            cfg.layout = sp.layout;
            cfg.k = sp.k;
            cfg.r = sp.r;
            cfg.shard_bytes = (!overflow_s && (s_eff % (static_cast<uint64_t>(sp.alpha) * 64ULL)) == 0ULL) ? s_eff : 0ULL;

            lynx::cyclic::CyclicEnginePlan best_plan{};
            if (lynx::cyclic::cyclic_engine_init(&best_plan, &cfg, best_isa) != LYNX_SUCCESS || best_plan.isa != best_isa) {
                std::fprintf(stderr, "[bench_adapter_lynx] cyclic best_isa init failed %s\n", sp.variant);
                return false;
            }
            const std::string wh = hash_to_hex(best_plan.wire_hash, 8U);

            if (overflow_s || exceeds_4x_tier(s_eff, s_req)) {
                CommonKey uck;
                uck.run_id = cli.run_id;
                uck.cell_id = canonical_cell_id("64+16", s_req);
                uck.geometry = "64+16";
                uck.k = sp.k; uck.n = n; uck.r_total = sp.r; uck.r_global = sp.r; uck.l_local = -1;
                uck.s_requested_bytes = s_req;
                uck.s_effective_bytes = overflow_s ? s_req : s_eff;
                uck.s_allocated_bytes = overflow_s ? s_req : s_eff;
                uck.codec_id = "lynx"; uck.adapter_variant = sp.variant;
                uck.profile_id = std::to_string(static_cast<uint32_t>(sp.profile));
                uck.layout_id = sp.layout_str;
                uck.wire_hash = wh;
                uck.field_id = "GF256_0x11D";
                uck.field_bits = 8U;
                uck.alpha = sp.alpha;
                uck.isa_requested = (isas.size() > 1U) ? isa_to_str(best_isa) : "AUTO";
                uck.isa_actual = isa_to_str(best_isa);
                uck.threads = 1U; uck.cache_regime = "unsupported";
                emit_axis5_unsupported(out, uck, overflow_s ? "shard_size_overflow" : "min_shard_exceeds_4x_tier");
                continue;
            }

            size_t best_enc_ws_b = 0U, best_plan_rep_ws_b = 0U, max_exact = 0U, max_src = 0U, max_map = 0U;
            uint32_t dummy_t = 0U;
            lynx::cyclic::CyclicRepairPlanRequest preq{};
            preq.targets = &dummy_t;
            preq.target_count = 1U;
            preq.method = LYNX_REPAIR_AUTO;
            if (lynx::cyclic::cyclic_engine_workspace_bytes(best_plan, lynx::cyclic::CYCLIC_OP_ENCODE, static_cast<size_t>(s_eff), &best_enc_ws_b) != LYNX_SUCCESS ||
                lynx::cyclic::cyclic_engine_plan_repair_bounds(best_plan, 1U, &max_exact, &max_src, &max_map) != LYNX_SUCCESS ||
                lynx::cyclic::cyclic_engine_plan_repair_workspace_bytes(best_plan, static_cast<size_t>(s_eff), &preq, &best_plan_rep_ws_b) != LYNX_SUCCESS) {
                std::fprintf(stderr, "[bench_adapter_lynx] cyclic best_isa ws sizing failed %s\n", sp.variant);
                return false;
            }
            AlignedBuffer best_ws;
            if (!best_ws.allocate(std::max({best_enc_ws_b, best_plan_rep_ws_b, size_t{64U}}), 64U)) return false;

            std::vector<lynx_range_t> exact_buf(max_exact + 64U);
            std::vector<lynx_source_t> src_buf(max_src + 64U);
            std::vector<lynx_piece_t> map_buf(max_map + 64U);

            auto plan_cyc_node_with = [&](const lynx::cyclic::CyclicEnginePlan& pl, void* pws, size_t pws_b,
                                          uint32_t target, lynx_internal::io::CoalesceOutputs& co_out,
                                          uint64_t& sched_ns_out) -> bool {
                lynx::cyclic::CyclicRepairPlanRequest rreq{};
                rreq.targets = &target;
                rreq.target_count = 1U;
                rreq.method = LYNX_REPAIR_AUTO;
                co_out = {};
                co_out.exact = exact_buf.data();
                co_out.exact_cap = exact_buf.size();
                co_out.sources = src_buf.data();
                co_out.sources_cap = src_buf.size();
                co_out.map = map_buf.data();
                co_out.map_cap = map_buf.size();
                alloc_audit_begin();
                const uint64_t s0 = steady_now_ns();
                const LynxResult rc = lynx::cyclic::cyclic_engine_plan_repair(
                    pl, static_cast<size_t>(s_eff), &rreq, pws, pws_b, &co_out);
                sched_ns_out = steady_now_ns() - s0;
                const AllocWindowCounts wc_p = alloc_audit_end();
                if (rc != LYNX_SUCCESS) {
                    std::fprintf(stderr, "[bench_adapter_lynx] cyclic_engine_plan_repair FAILED %s target=%u rc=%d\n",
                                 sp.variant, target, static_cast<int>(rc));
                    return false;
                }
                return check_zero_alloc(out, "cyclic_plan_repair", wc_p);
            };

            // Summarize co0 IMMEDIATELY before planning cop (zero shared-buffer aliasing! [F2-R1-P1-2]).
            TargetRepairIoSummary target0_io{};
            TargetRepairIoSummary parity0_io{};
            {
                lynx_internal::io::CoalesceOutputs co0{};
                uint64_t s0 = 0ULL;
                if (!plan_cyc_node_with(best_plan, best_ws.data(), best_plan_rep_ws_b, 0U, co0, s0)) return false;
                target0_io = summarize_a2_coalesce(0U, n, co0, 131072ULL);

                lynx_internal::io::CoalesceOutputs cop{};
                uint64_t sp0 = 0ULL;
                if (!plan_cyc_node_with(best_plan, best_ws.data(), best_plan_rep_ws_b, sp.k, cop, sp0)) return false;
                parity0_io = summarize_a2_coalesce(sp.k, n, cop, 131072ULL);
            }

            // Size cold rings strictly from rotating per-stripe bytes (excluding fixed scratch outputs!)
            // and budget ALL ring allocations (ref_shards + enc_par_ring + corrupt0_ring + stripe_digests)!
            const uint64_t min_op_rotating = std::min({
                target0_io.logical_bytes,
                parity0_io.logical_bytes,
                static_cast<uint64_t>(n - 4U) * s_eff
            });
            const uint64_t ring_per_stripe = ring_shards_b + sizeof(lynx_hash_t);
            std::vector<CachePlan> cplans;
            if (!build_cache_plans(cli, out.llc_bytes, ring_per_stripe, static_cast<uint64_t>(n) * s_eff, min_op_rotating, cplans)) {
                return false;
            }

            bool io_emitted_for_tier = false;

            // Pre-encode reference ring ONCE per (contender, s_eff, cache_plan) using best_isa!
            for (const auto& cp : cplans) {
                if (cp.unsupported_regime) {
                    CommonKey uck;
                    uck.run_id = cli.run_id;
                    uck.cell_id = canonical_cell_id("64+16", s_req);
                    uck.geometry = "64+16";
                    uck.k = sp.k; uck.n = n; uck.r_total = sp.r; uck.r_global = sp.r; uck.l_local = -1;
                    uck.s_requested_bytes = s_req; uck.s_effective_bytes = s_eff; uck.s_allocated_bytes = s_eff;
                    uck.codec_id = "lynx"; uck.adapter_variant = sp.variant;
                    uck.profile_id = std::to_string(static_cast<uint32_t>(sp.profile));
                    uck.layout_id = sp.layout_str;
                    uck.wire_hash = wh;
                    uck.field_id = "GF256_0x11D";
                    uck.field_bits = 8U;
                    uck.alpha = sp.alpha;
                    uck.isa_requested = (isas.size() > 1U) ? isa_to_str(best_isa) : "AUTO";
                    uck.isa_actual = isa_to_str(best_isa);
                    uck.threads = 1U; uck.cache_regime = "unsupported";
                    emit_axis5_unsupported(out, uck, cp.unsupported_reason);
                    continue;
                }
                const uint32_t np = cp.pool_stripes;
                std::vector<AlignedBuffer> ref_shards(static_cast<size_t>(np) * n);
                std::vector<AlignedBuffer> enc_par_ring(static_cast<size_t>(np) * sp.r);
                std::vector<AlignedBuffer> corrupt0_ring(np);
                std::vector<lynx_hash_t> stripe_digests(np);
                for (uint32_t ps = 0U; ps < np; ++ps) {
                    for (uint32_t i = 0U; i < n; ++i) {
                        const size_t idx = static_cast<size_t>(ps) * n + i;
                        if (!ref_shards[idx].allocate(static_cast<size_t>(s_eff), 64U)) return false;
                        if (i < sp.k) {
                            fill_deterministic_payload(
                                ref_shards[idx].data(), static_cast<size_t>(s_eff), kMasterSeed, kStreamPayloadFill,
                                (static_cast<uint64_t>(sp.profile) << 24U) ^ (static_cast<uint64_t>(ps) << 10U) ^ i);
                        } else {
                            ref_shards[idx].poison(0xBB);
                        }
                    }
                    for (uint32_t j = 0U; j < sp.r; ++j) {
                        const size_t pidx = static_cast<size_t>(ps) * sp.r + j;
                        if (!enc_par_ring[pidx].allocate(static_cast<size_t>(s_eff), 64U)) return false;
                        enc_par_ring[pidx].poison(0xBB);
                    }
                    if (!corrupt0_ring[ps].allocate(static_cast<size_t>(s_eff), 64U)) return false;
                    if (sp.has_bdd) {
                        std::memcpy(corrupt0_ring[ps].data(), ref_shards[static_cast<size_t>(ps) * n + 0U].data(), static_cast<size_t>(s_eff));
                        corrupt0_ring[ps].data()[0] ^= 0xFFU;
                    } else {
                        corrupt0_ring[ps].poison(0x99);
                    }
                }
                std::vector<const uint8_t*> d_ptrs(sp.k, nullptr);
                std::vector<uint8_t*> p_ptrs(sp.r, nullptr);
                std::vector<const uint8_t*> all_ptrs(n, nullptr);
                std::vector<lynx_ro_t> pre_ro(sp.k);
                for (uint32_t ps = 0U; ps < np; ++ps) {
                    for (uint32_t i = 0U; i < sp.k; ++i) {
                        d_ptrs[i] = ref_shards[static_cast<size_t>(ps) * n + i].data();
                        pre_ro[i] = lynx_ro_t{d_ptrs[i], static_cast<size_t>(s_eff)};
                    }
                    for (uint32_t j = 0U; j < sp.r; ++j) p_ptrs[j] = ref_shards[static_cast<size_t>(ps) * n + sp.k + j].data();
                    if (lynx::cyclic::cyclic_engine_encode(best_plan, d_ptrs.data(), p_ptrs.data(),
                                                           static_cast<size_t>(s_eff), best_ws.data(), best_enc_ws_b) != LYNX_SUCCESS) {
                        std::fprintf(stderr, "[bench_adapter_lynx] cyclic reference pre-encode failed %s\n", sp.variant);
                        return false;
                    }
                    if (lynx_internal::integrity::compute_stripe_digest(
                            best_plan.wire_hash, 1ULL, 1ULL, pre_ro.data(), sp.k, static_cast<size_t>(s_eff),
                            &stripe_digests[ps]) != LYNX_SUCCESS) {
                        return false;
                    }
                }

                // Emit Axis 1 + Axis 4 ONCE per tier with exact cyclic_target_group_exact().
                if (!io_emitted_for_tier) {
                    CommonKey iock;
                    iock.run_id = cli.run_id;
                    iock.cell_id = canonical_cell_id("64+16", s_req);
                    iock.geometry = "64+16";
                    iock.k = sp.k; iock.n = n; iock.r_total = sp.r; iock.r_global = sp.r; iock.l_local = -1;
                    iock.s_requested_bytes = s_req; iock.s_effective_bytes = s_eff; iock.s_allocated_bytes = s_eff;
                    iock.codec_id = "lynx"; iock.adapter_variant = sp.variant;
                    iock.profile_id = std::to_string(static_cast<uint32_t>(sp.profile));
                    iock.layout_id = sp.layout_str;
                    iock.wire_hash = wh;
                    iock.field_id = "GF256_0x11D";
                    iock.field_bits = 8U;
                    iock.alpha = sp.alpha;
                    iock.isa_requested = (isas.size() > 1U) ? isa_to_str(best_isa) : "AUTO";
                    iock.isa_actual = isa_to_str(best_isa);
                    iock.threads = 1U;
                    const bool full_80 = (!cli.smoke) || (sp.alpha <= 256U);
                    for (uint32_t t = 0U; t < n; ++t) {
                        if (!full_80 && t != 0U && t != 20U && t != 40U && t != 60U && t != sp.k && t != (n - 1U)) {
                            continue;
                        }
                        lynx_internal::io::CoalesceOutputs co{};
                        uint64_t s_ns = 0ULL;
                        if (!plan_cyc_node_with(best_plan, best_ws.data(), best_plan_rep_ws_b, t, co, s_ns)) return false;
                        const TargetRepairIoSummary io_t = summarize_a2_coalesce(t, n, co, 131072ULL);
                        emit_axis1_target(out, iock, t, cyclic_target_group_exact(best_plan, t), io_t);
                    }
                    // Concrete 4 KiB write amplification probe on data node 0 offset 0.
                    AlignedBuffer mod_d0;
                    if (!mod_d0.allocate(static_cast<size_t>(s_eff), 64U)) return false;
                    std::memcpy(mod_d0.data(), ref_shards[0].data(), static_cast<size_t>(s_eff));
                    const size_t wlen = std::min<size_t>(4096U, static_cast<size_t>(s_eff));
                    for (size_t b = 0U; b < wlen; ++b) mod_d0.data()[b] ^= 0x5AU;
                    for (uint32_t i = 0U; i < sp.k; ++i) d_ptrs[i] = (i == 0U) ? mod_d0.data() : ref_shards[i].data();
                    std::vector<AlignedBuffer> mod_par(sp.r);
                    std::vector<uint8_t*> mod_p(sp.r);
                    std::vector<const uint8_t*> orig_p(sp.r);
                    std::vector<const uint8_t*> mod_p_ro(sp.r);
                    for (uint32_t j = 0U; j < sp.r; ++j) {
                        if (!mod_par[j].allocate(static_cast<size_t>(s_eff), 64U)) return false;
                        mod_p[j] = mod_par[j].data();
                        mod_p_ro[j] = mod_par[j].data();
                        orig_p[j] = ref_shards[sp.k + j].data();
                    }
                    if (lynx::cyclic::cyclic_engine_encode(best_plan, d_ptrs.data(), mod_p.data(),
                                                           static_cast<size_t>(s_eff), best_ws.data(), best_enc_ws_b) != LYNX_SUCCESS) {
                        return false;
                    }
                    const ConcreteOverwriteStats ow = measure_concrete_parity_diff(orig_p.data(), mod_p_ro.data(), sp.r, s_eff, sp.alpha);
                    emit_axis4_write(out, iock, 0U, 0ULL, wlen, ow.r_touched, ow.elem_pkts_touched, ow.parity_sectors_bp, ow.parity_extents_mp);
                    io_emitted_for_tier = true;
                }

                const uint64_t budget_ns = max_op_budget_ns(cli);

                // Single shared ring cursor advancing continuously across ALL ops & ISAs (skipping slot 0 touched by Axis 4).
                uint32_t ring_cursor = (np > 1U) ? 1U : 0U;

                for (size_t isa_idx = 0U; isa_idx < isas.size(); ++isa_idx) {
                    const LynxCpuIsa isa = isas[isa_idx];
                    lynx::cyclic::CyclicEnginePlan plan{};
                    const uint64_t p0 = steady_now_ns();
                    alloc_audit_begin();
                    const LynxResult ir = lynx::cyclic::cyclic_engine_init(&plan, &cfg, isa);
                    const AllocWindowCounts wc_init = alloc_audit_end();
                    const uint64_t plan_ns = steady_now_ns() - p0;
                    if (ir != LYNX_SUCCESS || plan.isa != isa || !check_zero_alloc(out, sp.variant, wc_init)) {
                        std::fprintf(stderr, "[bench_adapter_lynx] cyclic_engine_init failed %s isa=%s rc=%d\n",
                                     sp.variant, isa_to_str(isa).c_str(), static_cast<int>(ir));
                        return false;
                    }

                    size_t enc_ws_b = 0U, ver_ws_b = 0U, rep_ws_b = 0U, dec_ws_b = 0U, bdd_ws_b = 0U, plan_rep_ws_b = 0U;
                    if (lynx::cyclic::cyclic_engine_workspace_bytes(plan, lynx::cyclic::CYCLIC_OP_ENCODE, static_cast<size_t>(s_eff), &enc_ws_b) != LYNX_SUCCESS ||
                        lynx::cyclic::cyclic_engine_workspace_bytes(plan, lynx::cyclic::CYCLIC_OP_VERIFY, static_cast<size_t>(s_eff), &ver_ws_b) != LYNX_SUCCESS ||
                        lynx::cyclic::cyclic_engine_workspace_bytes(plan, lynx::cyclic::CYCLIC_OP_REPAIR, static_cast<size_t>(s_eff), &rep_ws_b) != LYNX_SUCCESS ||
                        lynx::cyclic::cyclic_engine_workspace_bytes(plan, lynx::cyclic::CYCLIC_OP_DECODE_ERASURES, static_cast<size_t>(s_eff), &dec_ws_b) != LYNX_SUCCESS ||
                        lynx::cyclic::cyclic_engine_plan_repair_workspace_bytes(plan, static_cast<size_t>(s_eff), &preq, &plan_rep_ws_b) != LYNX_SUCCESS) {
                        std::fprintf(stderr, "[bench_adapter_lynx] cyclic ws sizing failed %s\n", sp.variant);
                        return false;
                    }
                    if (sp.has_bdd) {
                        if (lynx::cyclic::cyclic_engine_workspace_bytes(plan, lynx::cyclic::CYCLIC_OP_DECODE_BDD, static_cast<size_t>(s_eff), &bdd_ws_b) != LYNX_SUCCESS) {
                            return false;
                        }
                    }
                    const size_t ws_max = std::max({enc_ws_b, ver_ws_b, rep_ws_b, dec_ws_b, bdd_ws_b, plan_rep_ws_b, size_t{64U}});
                    AlignedBuffer ws;
                    if (!ws.allocate(ws_max, 64U)) return false;

                    CommonKey ck;
                    ck.run_id = cli.run_id;
                    ck.cell_id = canonical_cell_id("64+16", s_req);
                    ck.geometry = "64+16";
                    ck.k = sp.k; ck.n = n; ck.r_total = sp.r; ck.r_global = sp.r; ck.l_local = -1;
                    ck.s_requested_bytes = s_req; ck.s_effective_bytes = s_eff; ck.s_allocated_bytes = s_eff;
                    ck.codec_id = "lynx"; ck.adapter_variant = sp.variant;
                    ck.profile_id = std::to_string(static_cast<uint32_t>(sp.profile));
                    ck.layout_id = sp.layout_str;
                    ck.wire_hash = wh;
                    ck.field_id = "GF256_0x11D";
                    ck.field_bits = 8U;
                    ck.alpha = sp.alpha;
                    ck.isa_requested = (isas.size() > 1U) ? isa_to_str(isa) : "AUTO";
                    ck.isa_actual = isa_to_str(plan.isa);
                    ck.threads = 1U;
                    ck.cache_regime = cp.cache_regime;

                    // Axis 5: Encode into poisoned enc_par_ring + Verify on offset stripe!
                    const uint32_t warmups = cli.smoke ? 0U : 1U;
                    for (uint32_t u = 0U; u < warmups; ++u) {
                        const uint32_t ps = ring_cursor++ % np;
                        for (uint32_t i = 0U; i < sp.k; ++i) d_ptrs[i] = ref_shards[static_cast<size_t>(ps) * n + i].data();
                        for (uint32_t j = 0U; j < sp.r; ++j) p_ptrs[j] = enc_par_ring[static_cast<size_t>(ps) * sp.r + j].data();
                        if (lynx::cyclic::cyclic_engine_encode(plan, d_ptrs.data(), p_ptrs.data(), static_cast<size_t>(s_eff), ws.data(), enc_ws_b) != LYNX_SUCCESS) return false;
                        for (uint32_t j = 0U; j < sp.r; ++j) enc_par_ring[static_cast<size_t>(ps) * sp.r + j].poison(0xBB);
                    }
                    uint64_t enc_elapsed_ns = 0ULL;
                    for (uint32_t rep = 0U; rep < cli.reps; ++rep) {
                        const uint32_t ps = ring_cursor++ % np;
                        const uint32_t vps = (np >= 2U) ? ((ps + np / 2U) % np) : ps;
                        for (uint32_t i = 0U; i < sp.k; ++i) d_ptrs[i] = ref_shards[static_cast<size_t>(ps) * n + i].data();
                        for (uint32_t j = 0U; j < sp.r; ++j) p_ptrs[j] = enc_par_ring[static_cast<size_t>(ps) * sp.r + j].data();
                        for (uint32_t i = 0U; i < n; ++i) all_ptrs[i] = ref_shards[static_cast<size_t>(vps) * n + i].data();

                        alloc_audit_begin();
                        const uint64_t e0 = steady_now_ns();
                        const LynxResult er = lynx::cyclic::cyclic_engine_encode(
                            plan, d_ptrs.data(), p_ptrs.data(), static_cast<size_t>(s_eff), ws.data(), enc_ws_b);
                        const uint64_t enc_ns = steady_now_ns() - e0;
                        const uint64_t v0 = steady_now_ns();
                        const LynxResult vr = lynx::cyclic::cyclic_engine_verify_stripe(
                            plan, all_ptrs.data(), static_cast<size_t>(s_eff), nullptr, ws.data(), ver_ws_b);
                        const uint64_t ver_ns = steady_now_ns() - v0;
                        const AllocWindowCounts wc_enc = alloc_audit_end();
                        if (er != LYNX_SUCCESS || vr != LYNX_SUCCESS || !check_zero_alloc(out, sp.variant, wc_enc)) {
                            std::fprintf(stderr, "[bench_adapter_lynx] cyclic encode/verify failed %s\n", sp.variant);
                            return false;
                        }
                        for (uint32_t j = 0U; j < sp.r; ++j) {
                            if (std::memcmp(enc_par_ring[static_cast<size_t>(ps) * sp.r + j].data(),
                                            ref_shards[static_cast<size_t>(ps) * n + sp.k + j].data(),
                                            static_cast<size_t>(s_eff)) != 0) {
                                std::fprintf(stderr, "[bench_adapter_lynx] cyclic encode memcmp mismatch %s p=%u\n", sp.variant, j);
                                return false;
                            }
                        }
                        const std::string kat_hex = payload_sha256_prefix(enc_par_ring[static_cast<size_t>(ps) * sp.r].data(), static_cast<size_t>(s_eff));
                        for (uint32_t j = 0U; j < sp.r; ++j) enc_par_ring[static_cast<size_t>(ps) * sp.r + j].poison(0xBB);

                        if (!emit_axis5_encode(
                                out, ck, cp, rep,
                                static_cast<uint64_t>(n) * s_eff,
                                plan_ns, enc_ns, ver_ns,
                                sizeof(lynx::cyclic::CyclicEnginePlan), 0ULL, enc_ws_b,
                                sizeof(lynx::cyclic::CyclicEnginePlan) + enc_ws_b,
                                wc_enc, kat_hex)) {
                            return false;
                        }
                        enc_elapsed_ns += enc_ns;
                        if (budget_ns > 0ULL && enc_elapsed_ns >= budget_ns) break;
                    }

                    // Axis 2: unauthenticated zero-copy single-data & single-parity + separate repair_single_leaf_vtc!
                    AlignedBuffer rec0;
                    if (!rec0.allocate(static_cast<size_t>(s_eff), 64U)) return false;

                    auto run_cyc_single = [&](uint32_t target, const char* op_name, const TargetRepairIoSummary& tio, bool with_leaf_vtc) -> bool {
                        lynx_internal::io::CoalesceOutputs co{};
                        uint64_t sched_ns = 0ULL;
                        if (!plan_cyc_node_with(plan, ws.data(), plan_rep_ws_b, target, co, sched_ns)) return false;

                        std::vector<AlignedBuffer> tail_pads(co.source_count);
                        std::vector<lynx_ro_t> src_views(co.source_count);
                        for (size_t si = 0U; si < co.source_count; ++si) {
                            if (co.sources[si].off + co.sources[si].len > s_eff) {
                                if (!tail_pads[si].allocate(std::max<size_t>(static_cast<size_t>(co.sources[si].len), 64U), 64U)) return false;
                            }
                        }
                        size_t rfs_ws_b = 0U;
                        if (lynx::cyclic::cyclic_engine_repair_from_sources_workspace_bytes(
                                plan, 1U, &co, static_cast<size_t>(s_eff), &rfs_ws_b) != LYNX_SUCCESS) {
                            return false;
                        }
                        AlignedBuffer rfs_ws;
                        if (!rfs_ws.allocate(std::max<size_t>(rfs_ws_b, 64U), 64U)) return false;

                        const int32_t tgrp = cyclic_target_group_exact(plan, target);
                        uint64_t op_elapsed_ns = 0ULL;
                        const uint32_t total_iters = warmups + cli.reps;
                        for (uint32_t it = 0U; it < total_iters; ++it) {
                            const bool timed = (it >= warmups);
                            const uint32_t rep = timed ? (it - warmups) : 0U;
                            const uint32_t ps = ring_cursor++ % np;
                            if (!plan_cyc_node_with(plan, ws.data(), plan_rep_ws_b, target, co, sched_ns)) return false;

                            const uint64_t g0 = steady_now_ns();
                            for (size_t si = 0U; si < co.source_count; ++si) {
                                const uint32_t node = co.sources[si].node;
                                const uint64_t off = co.sources[si].off;
                                const uint64_t len = co.sources[si].len;
                                if (off + len <= s_eff) {
                                    src_views[si] = lynx_ro_t{ref_shards[static_cast<size_t>(ps) * n + node].data() + off, static_cast<size_t>(len)};
                                } else {
                                    const uint64_t copy_len = (off < s_eff) ? (s_eff - off) : 0ULL;
                                    if (copy_len > 0ULL) {
                                        std::memcpy(tail_pads[si].data(), ref_shards[static_cast<size_t>(ps) * n + node].data() + off,
                                                    static_cast<size_t>(copy_len));
                                    }
                                    if (copy_len < len) {
                                        std::memset(tail_pads[si].data() + copy_len, 0xDE, static_cast<size_t>(len - copy_len));
                                    }
                                    src_views[si] = lynx_ro_t{tail_pads[si].data(), static_cast<size_t>(len)};
                                }
                            }
                            const uint64_t gather_ns = steady_now_ns() - g0;

                            lynx_leaf_t leaf{};
                            lynx_integrity_t tauth{};
                            if (with_leaf_vtc) {
                                lynx_range_t leaf_range{};
                                leaf_range.node = target;
                                leaf_range.role = LYNX_STORED;
                                leaf_range.off = 0ULL;
                                leaf_range.len = s_eff;
                                leaf.generation = 1ULL;
                                if (lynx_internal::integrity::compute_leaf_digest(
                                        plan.wire_hash, 1ULL, 1ULL, leaf_range,
                                        ref_shards[static_cast<size_t>(ps) * n + target].data(), static_cast<size_t>(s_eff),
                                        &leaf.digest) != LYNX_SUCCESS) {
                                    std::fprintf(stderr, "[bench_adapter_lynx] cyclic compute_leaf_digest FAILED %s\n", sp.variant);
                                    return false;
                                }
                                tauth.struct_size = sizeof(tauth);
                                tauth.scheme = LYNX_LEAF_SHA256;
                                tauth.stripe_id = 1ULL;
                                tauth.generation = 1ULL;
                                tauth.leaves = &leaf;
                                tauth.leaf_count = 1U;
                            }

                            uint8_t* out_arr[1] = {rec0.data()};
                            rec0.poison(0xEE);
                            alloc_audit_begin();
                            const uint64_t x0 = steady_now_ns();
                            const LynxResult rr = lynx::cyclic::cyclic_engine_repair_from_sources(
                                plan, &target, 1U, &co, src_views.data(), src_views.size(),
                                out_arr, static_cast<size_t>(s_eff), sp.has_witness,
                                with_leaf_vtc ? &tauth : nullptr, rfs_ws.data(), rfs_ws_b);
                            const uint64_t exec_ns = steady_now_ns() - x0;
                            const AllocWindowCounts wc_r = alloc_audit_end();

                            if (rr != LYNX_SUCCESS || !check_zero_alloc(out, "cyclic_repair_from_sources", wc_r) ||
                                std::memcmp(rec0.data(), ref_shards[static_cast<size_t>(ps) * n + target].data(), static_cast<size_t>(s_eff)) != 0) {
                                std::fprintf(stderr, "[bench_adapter_lynx] cyclic repair FAILED %s op=%s target=%u rc=%d\n",
                                             sp.variant, op_name, target, static_cast<int>(rr));
                                return false;
                            }
                            if (timed) {
                                if (!emit_axis2_op(
                                        out, ck, cp, op_name, "single", single_node_failure_mask(target),
                                        static_cast<int32_t>(target), tgrp, rep,
                                        tio.logical_bytes + s_eff, tio.logical_bytes,
                                        plan_ns, sched_ns, gather_ns, exec_ns, 0ULL, s_eff,
                                        with_leaf_vtc ? nullptr : &tio, 1U)) {
                                    return false;
                                }
                                op_elapsed_ns += exec_ns;
                                if (budget_ns > 0ULL && op_elapsed_ns >= budget_ns) break;
                            }
                        }
                        return true;
                    };

                    if (!run_cyc_single(0U, "repair_single", target0_io, false)) return false;
                    if (!run_cyc_single(sp.k, "repair_single_parity", parity0_io, false)) return false;
                    if (!run_cyc_single(0U, "repair_single_leaf_vtc", target0_io, true)) return false;

                    // Axis 2: pair repairs (same-group & cross-group from actual engine groups!) + 4-erasure decode.
                    // Independent per-(op, ISA) budget & zero-memcpy rotating cold-ring pointers!
                    auto run_cyc_multi = [&](const std::vector<uint32_t>& erased, const char* op_name, const char* fclass, bool use_t16_pair) -> bool {
                        const uint32_t ne = static_cast<uint32_t>(erased.size());
                        if (use_t16_pair && sp.profile == LYNX_PROFILE_TRANSPOSE_FLAT_T16 && ne == 2U) {
                            AlignedBuffer o0, o1;
                            if (!o0.allocate(static_cast<size_t>(s_eff), 64U) || !o1.allocate(static_cast<size_t>(s_eff), 64U)) return false;
                            uint8_t* outs[2] = {o0.data(), o1.data()};
                            uint64_t op_elapsed_ns = 0ULL;
                            const uint32_t total_iters = warmups + cli.reps;
                            for (uint32_t it = 0U; it < total_iters; ++it) {
                                const bool timed = (it >= warmups);
                                const uint32_t rep = timed ? (it - warmups) : 0U;
                                const uint32_t ps = ring_cursor++ % np;
                                for (uint32_t i = 0U; i < n; ++i) all_ptrs[i] = ref_shards[static_cast<size_t>(ps) * n + i].data();
                                all_ptrs[erased[0]] = nullptr;
                                all_ptrs[erased[1]] = nullptr;
                                o0.poison(0x44);
                                o1.poison(0x44);
                                uint64_t lbytes = 0ULL;
                                alloc_audit_begin();
                                const uint64_t x0 = steady_now_ns();
                                const LynxResult rr = lynx::cyclic::cyclic_engine_repair(
                                    plan, erased.data(), 2U, all_ptrs.data(), outs,
                                    static_cast<size_t>(s_eff), false, nullptr, ws.data(), rep_ws_b, &lbytes);
                                const uint64_t exec_ns = steady_now_ns() - x0;
                                const AllocWindowCounts wc_p = alloc_audit_end();
                                if (rr != LYNX_SUCCESS || !check_zero_alloc(out, "cyclic_t16_pair", wc_p) ||
                                    std::memcmp(o0.data(), ref_shards[static_cast<size_t>(ps) * n + erased[0]].data(), static_cast<size_t>(s_eff)) != 0 ||
                                    std::memcmp(o1.data(), ref_shards[static_cast<size_t>(ps) * n + erased[1]].data(), static_cast<size_t>(s_eff)) != 0) {
                                    std::fprintf(stderr, "[bench_adapter_lynx] cyclic t16 pair FAILED rc=%d\n", static_cast<int>(rr));
                                    return false;
                                }
                                if (timed) {
                                    if (!emit_axis2_op(
                                            out, ck, cp, op_name, fclass, multi_node_failure_mask(erased.data(), 2U),
                                            -1, -1, rep, lbytes + 2ULL * s_eff, lbytes,
                                            plan_ns, 0ULL, 0ULL, exec_ns, 0ULL, 2ULL * s_eff, nullptr, 2U)) {
                                        return false;
                                    }
                                    op_elapsed_ns += exec_ns;
                                    if (budget_ns > 0ULL && op_elapsed_ns >= budget_ns) break;
                                }
                            }
                            return true;
                        }
                        // Zero-memcpy rotating cold-DRAM decode: surviving shards point directly into ref_shards[ps];
                        // only the ne erased positions point to scratch output buffers outs[0..ne-1]!
                        std::vector<AlignedBuffer> outs(ne);
                        for (uint32_t i = 0U; i < ne; ++i) {
                            if (!outs[i].allocate(static_cast<size_t>(s_eff), 64U)) return false;
                        }
                        std::vector<uint8_t*> rw_ptrs(n, nullptr);
                        uint64_t op_elapsed_ns = 0ULL;
                        const uint32_t total_iters = (budget_ns > 0ULL && (sp.profile == LYNX_PROFILE_CYCLIC_F2_4369 || sp.profile == LYNX_PROFILE_CYCLIC_DFT_G4))
                            ? cli.reps : (warmups + cli.reps);
                        const uint32_t w_eff = total_iters - cli.reps;
                        for (uint32_t it = 0U; it < total_iters; ++it) {
                            const bool timed = (it >= w_eff);
                            const uint32_t rep = timed ? (it - w_eff) : 0U;
                            const uint32_t ps = ring_cursor++ % np;
                            for (uint32_t i = 0U; i < n; ++i) {
                                rw_ptrs[i] = ref_shards[static_cast<size_t>(ps) * n + i].data();
                            }
                            for (uint32_t idx = 0U; idx < ne; ++idx) {
                                outs[idx].poison(0x66);
                                rw_ptrs[erased[idx]] = outs[idx].data();
                            }
                            alloc_audit_begin();
                            const uint64_t x0 = steady_now_ns();
                            const LynxResult dr = lynx::cyclic::cyclic_engine_decode(
                                plan, rw_ptrs.data(), erased.data(), ne, static_cast<size_t>(s_eff),
                                LYNX_EC_BOUNDED_DISTANCE, false, nullptr, ws.data(), dec_ws_b, nullptr, nullptr);
                            const uint64_t exec_ns = steady_now_ns() - x0;
                            const AllocWindowCounts wc_d = alloc_audit_end();
                            if (dr != LYNX_SUCCESS || !check_zero_alloc(out, "cyclic_decode", wc_d)) {
                                std::fprintf(stderr, "[bench_adapter_lynx] cyclic decode FAILED %s op=%s rc=%d\n", sp.variant, op_name, static_cast<int>(dr));
                                return false;
                            }
                            for (uint32_t idx = 0U; idx < ne; ++idx) {
                                if (std::memcmp(outs[idx].data(), ref_shards[static_cast<size_t>(ps) * n + erased[idx]].data(), static_cast<size_t>(s_eff)) != 0) {
                                    std::fprintf(stderr, "[bench_adapter_lynx] cyclic decode memcmp mismatch %s\n", sp.variant);
                                    return false;
                                }
                            }
                            if (timed) {
                                if (!emit_axis2_op(
                                        out, ck, cp, op_name, fclass, multi_node_failure_mask(erased.data(), ne),
                                        -1, -1, rep, static_cast<uint64_t>(n) * s_eff,
                                        static_cast<uint64_t>(n - ne) * s_eff,
                                        plan_ns, 0ULL, 0ULL, exec_ns, 0ULL, static_cast<uint64_t>(ne) * s_eff, nullptr, ne)) {
                                    return false;
                                }
                                op_elapsed_ns += exec_ns;
                                if (budget_ns > 0ULL && op_elapsed_ns >= budget_ns) break;
                            }
                        }
                        return true;
                    };

                    if (sp.profile == LYNX_PROFILE_TRANSPOSE_FLAT_T16) {
                        // Flat T16: same group = {0, 16} (60.625S), cross group = {0, 1} (16.75S).
                        if (!run_cyc_multi({0U, 16U}, "repair_pair_same_group", "pair", true)) return false;
                        if (!run_cyc_multi({0U, 1U}, "repair_pair_cross_group", "pair", true)) return false;
                    } else if (sp.profile == LYNX_PROFILE_CYCLIC_DFT_G3 || sp.profile == LYNX_PROFILE_CYCLIC_DFT_G4) {
                        // Select pairs strictly from real plan.impl.dft.node_group[] boundaries!
                        const uint8_t g0 = plan.impl.dft.node_group[0];
                        uint32_t same_b = 1U;
                        uint32_t cross_b = 1U;
                        for (uint32_t j = 1U; j < sp.k; ++j) {
                            if (plan.impl.dft.node_group[j] == g0) { same_b = j; break; }
                        }
                        for (uint32_t j = 1U; j < sp.k; ++j) {
                            if (plan.impl.dft.node_group[j] != g0) { cross_b = j; break; }
                        }
                        if (!run_cyc_multi({0U, same_b}, "repair_pair_same_group", "pair", false)) return false;
                        if (!run_cyc_multi({0U, cross_b}, "repair_pair_cross_group", "pair", false)) return false;
                    } else {
                        // 211/212/213 F2 profiles are ungrouped MDS -> use group-neutral pair op names!
                        if (!run_cyc_multi({0U, 1U}, "repair_pair", "pair", false)) return false;
                        if (!run_cyc_multi({0U, 20U}, "repair_pair_strided", "pair", false)) return false;
                    }
                    if (!run_cyc_multi({0U, 31U, sp.k, n - 1U}, "decode_multi", "multi", false)) return false;

                    // Axis 7 + Axis 2 heal_auth_ec: zero-memcpy rotating cold-ring positive heal + FULL n-shard forged-digest proof on EVERY ISA!
                    {
                        std::vector<uint8_t*> rw_ptrs(n, nullptr);
                        lynx_integrity_t sauth{};
                        sauth.struct_size = sizeof(sauth);
                        sauth.scheme = LYNX_STRIPE_SHA256;
                        sauth.stripe_id = 1ULL;
                        sauth.generation = 1ULL;
                        const uint64_t log_b = static_cast<uint64_t>(n) * s_eff;
                        const uint64_t phys_b = aligned_4k_stripe_phys_bytes(n, s_eff);
                        const int32_t g0 = cyclic_target_group_exact(plan, 0U);
                        const uint32_t er0 = 0U;

                        uint64_t h_elapsed_ns = 0ULL;
                        const uint32_t h_iters = (budget_ns > 0ULL && (sp.profile == LYNX_PROFILE_CYCLIC_F2_4369 || sp.profile == LYNX_PROFILE_CYCLIC_DFT_G4))
                            ? cli.reps : (warmups + cli.reps);
                        const uint32_t h_weff = h_iters - cli.reps;
                        for (uint32_t it = 0U; it < h_iters; ++it) {
                            const bool timed = (it >= h_weff);
                            const uint32_t rep = timed ? (it - h_weff) : 0U;
                            const uint32_t ps = ring_cursor++ % np;
                            rw_ptrs[0] = corrupt0_ring[ps].data();
                            for (uint32_t i = 1U; i < n; ++i) {
                                rw_ptrs[i] = ref_shards[static_cast<size_t>(ps) * n + i].data();
                            }
                            sauth.expected_digest = stripe_digests[ps];

                            if (sp.has_bdd) {
                                uint32_t err_pos[16]{};
                                uint32_t err_cnt = 0U;
                                alloc_audit_begin();
                                const uint64_t h0 = steady_now_ns();
                                const LynxResult hr = lynx::cyclic::cyclic_engine_decode(
                                    plan, rw_ptrs.data(), nullptr, 0U, static_cast<size_t>(s_eff),
                                    LYNX_EC_BOUNDED_DISTANCE, true, &sauth, ws.data(), bdd_ws_b, err_pos, &err_cnt);
                                const uint64_t heal_ns = steady_now_ns() - h0;
                                const AllocWindowCounts wc_h = alloc_audit_end();
                                if (hr != LYNX_SUCCESS || err_cnt != 1U || err_pos[0] != 0U ||
                                    !check_zero_alloc(out, "cyclic_bdd_heal", wc_h) ||
                                    std::memcmp(corrupt0_ring[ps].data(), ref_shards[static_cast<size_t>(ps) * n + 0U].data(), static_cast<size_t>(s_eff)) != 0) {
                                    std::fprintf(stderr, "[bench_adapter_lynx] cyclic BDD heal FAILED %s rc=%d\n", sp.variant, static_cast<int>(hr));
                                    return false;
                                }
                                corrupt0_ring[ps].data()[0] ^= 0xFFU; // Re-corrupt outside timing
                                if (timed) {
                                    if (!emit_axis2_op(
                                            out, ck, cp, "heal_auth_ec", "single", "0x1", 0, g0,
                                            rep, log_b, log_b, plan_ns, 0ULL, 0ULL, heal_ns, 0ULL, s_eff, nullptr, 1U)) {
                                        return false;
                                    }
                                    if (rep == 0U) {
                                        emit_axis7_integrity(
                                            out, ck, "bdd_e1_auth_vtc", "0x1", "[0]", 1U, 0U, 1U, true,
                                            "LYNX_SUCCESS", "LYNX_SUCCESS", log_b, phys_b, 1U,
                                            0ULL, heal_ns, 0ULL, 0ULL, 0ULL, 0ULL, 0U, 0U);
                                    }
                                    h_elapsed_ns += heal_ns;
                                    if (budget_ns > 0ULL && h_elapsed_ns >= budget_ns) break;
                                }
                            } else {
                                alloc_audit_begin();
                                const uint64_t h0 = steady_now_ns();
                                const LynxResult hr = lynx::cyclic::cyclic_engine_decode(
                                    plan, rw_ptrs.data(), &er0, 1U, static_cast<size_t>(s_eff),
                                    LYNX_EC_BOUNDED_DISTANCE, false, &sauth, ws.data(), dec_ws_b, nullptr, nullptr);
                                const uint64_t heal_ns = steady_now_ns() - h0;
                                const AllocWindowCounts wc_h = alloc_audit_end();
                                if (hr != LYNX_SUCCESS || !check_zero_alloc(out, "cyclic_t16_vtc", wc_h) ||
                                    std::memcmp(corrupt0_ring[ps].data(), ref_shards[static_cast<size_t>(ps) * n + 0U].data(), static_cast<size_t>(s_eff)) != 0) {
                                    std::fprintf(stderr, "[bench_adapter_lynx] cyclic T16 VTC FAILED rc=%d\n", static_cast<int>(hr));
                                    return false;
                                }
                                corrupt0_ring[ps].poison(0x99);
                                if (timed) {
                                    if (!emit_axis2_op(
                                            out, ck, cp, "heal_auth_ec", "single", "0x1", 0, g0,
                                            rep, log_b, log_b, plan_ns, 0ULL, 0ULL, heal_ns, 0ULL, s_eff, nullptr, 1U)) {
                                        return false;
                                    }
                                    if (rep == 0U) {
                                        emit_axis7_integrity(
                                            out, ck, "vtc_erasure_s1_auth", "0x1", "[0]", 0U, 1U, 1U, true,
                                            "LYNX_SUCCESS", "LYNX_SUCCESS", log_b, phys_b, 1U,
                                            0ULL, heal_ns, 0ULL, 0ULL, 0ULL, 0ULL, 0U, 0U);
                                    }
                                    h_elapsed_ns += heal_ns;
                                    if (budget_ns > 0ULL && h_elapsed_ns >= budget_ns) break;
                                }
                            }
                        }

                        // Negative forged-digest VTC rejection ALWAYS runs on EVERY ISA (dedicated scratch ALL-n-shard 0-mutation check!).
                        std::vector<AlignedBuffer> rw_copy(n);
                        std::vector<AlignedBuffer> orig_snap(n);
                        for (uint32_t i = 0U; i < n; ++i) {
                            if (!rw_copy[i].allocate(static_cast<size_t>(s_eff), 64U) ||
                                !orig_snap[i].allocate(static_cast<size_t>(s_eff), 64U)) return false;
                            std::memcpy(rw_copy[i].data(), ref_shards[i].data(), static_cast<size_t>(s_eff));
                            rw_ptrs[i] = rw_copy[i].data();
                        }
                        sauth.expected_digest = stripe_digests[0];
                        lynx_integrity_t bad_auth = sauth;
                        bad_auth.expected_digest.bytes[0] ^= 0x01U;

                        if (sp.has_bdd) {
                            rw_copy[0].data()[0] ^= 0x5AU;
                            for (uint32_t i = 0U; i < n; ++i) {
                                std::memcpy(orig_snap[i].data(), rw_copy[i].data(), static_cast<size_t>(s_eff));
                            }
                            uint32_t bad_err_pos[16];
                            std::memset(bad_err_pos, 0x5A, sizeof(bad_err_pos));
                            uint32_t orig_err_pos[16];
                            std::memcpy(orig_err_pos, bad_err_pos, sizeof(bad_err_pos));
                            uint32_t bad_err_cnt = 0xDEADBEEFU;
                            const uint32_t orig_err_cnt = bad_err_cnt;

                            alloc_audit_begin();
                            const uint64_t f0 = steady_now_ns();
                            const LynxResult br = lynx::cyclic::cyclic_engine_decode(
                                plan, rw_ptrs.data(), nullptr, 0U, static_cast<size_t>(s_eff),
                                LYNX_EC_BOUNDED_DISTANCE, true, &bad_auth, ws.data(), bdd_ws_b, bad_err_pos, &bad_err_cnt);
                            const uint64_t rej_ns = steady_now_ns() - f0;
                            const AllocWindowCounts wc_f = alloc_audit_end();
                            const uint64_t mut_pay = count_mutated_bytes_all(rw_copy, orig_snap, n, static_cast<size_t>(s_eff));
                            const uint64_t mut_rep = count_mutated_raw(bad_err_pos, orig_err_pos, sizeof(bad_err_pos)) +
                                                     count_mutated_raw(&bad_err_cnt, &orig_err_cnt, sizeof(bad_err_cnt));
                            if (br != LYNX_INTEGRITY_FAILURE || mut_pay != 0ULL || mut_rep != 0ULL ||
                                !check_zero_alloc(out, "cyclic_bdd_forged", wc_f)) {
                                std::fprintf(stderr, "[bench_adapter_lynx] cyclic BDD forged FAILED %s rc=%d mut_pay=%llu mut_rep=%llu\n",
                                             sp.variant, static_cast<int>(br),
                                             static_cast<unsigned long long>(mut_pay), static_cast<unsigned long long>(mut_rep));
                                return false;
                            }
                            if (!cp.has_dedicated_warm_pass) {
                                CommonKey ck_forged = ck;
                                ck_forged.cache_regime = cli.smoke ? "smoke_unwarmed" : "warm_cache";
                                emit_axis7_integrity(
                                    out, ck_forged, "vtc_forged_digest_reject", "0x1", "[0]", 1U, 0U, 1U, true,
                                    "LYNX_INTEGRITY_FAILURE", "LYNX_INTEGRITY_FAILURE", log_b, phys_b, 1U,
                                    0ULL, rej_ns, 0ULL, 0ULL, mut_pay, mut_rep, 0U, 0U);
                            }
                        } else {
                            rw_copy[0].poison(0xA5);
                            for (uint32_t i = 0U; i < n; ++i) {
                                std::memcpy(orig_snap[i].data(), rw_copy[i].data(), static_cast<size_t>(s_eff));
                            }
                            alloc_audit_begin();
                            const uint64_t f0 = steady_now_ns();
                            const LynxResult br = lynx::cyclic::cyclic_engine_decode(
                                plan, rw_ptrs.data(), &er0, 1U, static_cast<size_t>(s_eff),
                                LYNX_EC_BOUNDED_DISTANCE, false, &bad_auth, ws.data(), dec_ws_b, nullptr, nullptr);
                            const uint64_t rej_ns = steady_now_ns() - f0;
                            const AllocWindowCounts wc_f = alloc_audit_end();
                            const uint64_t mut_pay = count_mutated_bytes_all(rw_copy, orig_snap, n, static_cast<size_t>(s_eff));
                            if (br != LYNX_INTEGRITY_FAILURE || mut_pay != 0ULL ||
                                !check_zero_alloc(out, "cyclic_t16_forged", wc_f)) {
                                std::fprintf(stderr, "[bench_adapter_lynx] cyclic T16 forged FAILED rc=%d mut=%llu\n",
                                             static_cast<int>(br), static_cast<unsigned long long>(mut_pay));
                                return false;
                            }
                            if (!cp.has_dedicated_warm_pass) {
                                CommonKey ck_forged = ck;
                                ck_forged.cache_regime = cli.smoke ? "smoke_unwarmed" : "warm_cache";
                                emit_axis7_integrity(
                                    out, ck_forged, "vtc_forged_digest_reject", "0x1", "[0]", 0U, 1U, 1U, true,
                                    "LYNX_INTEGRITY_FAILURE", "LYNX_INTEGRITY_FAILURE", log_b, phys_b, 1U,
                                    0ULL, rej_ns, 0ULL, 0ULL, mut_pay, 0ULL, 0U, 0U);
                            }
                        }
                    }
                    any_supported_tier_passed = true;
                    ++out.isa_runs_passed;
                }
            }
        }
        if (any_supported_tier_passed) {
            ++out.contenders_passed;
        }
        std::printf("[bench_adapter_lynx] [CYCLIC] %-26s geom=64+16 S=%7llu alpha=%4u isas=%zu %s\n",
                    sp.variant, static_cast<unsigned long long>(last_s_eff), sp.alpha, isas.size(),
                    any_supported_tier_passed ? "PASS" : "UNSUPPORTED_ONLY");
    }
    return true;
}
#endif // LYNX_BENCH_HAS_CYCLIC_ENGINE

// ============================================================================
// FAMILY 3: Unified LRC Arena (ALL 14 Track D Variants — 18 Contender Configs)
// ============================================================================
#if defined(LYNX_BENCH_HAS_LRC_ARENA) && LYNX_BENCH_HAS_LRC_ARENA
struct LrcSpec {
    const char* variant_name;
    const char* geom;
    lynx_internal::lrc::LrcArenaVariant var;
    uint32_t k;
    uint32_t l;
    uint32_t r;
    lynx_internal::lrc::Frob16KeyMode frob_key_mode;
    bool isa_smoke_rep;
};

int32_t lrc_target_group_exact(const lynx_internal::lrc::LrcPlan& plan, uint32_t t) noexcept {
    if (t < plan.k) {
        for (uint32_t g = 0U; g < plan.l; ++g) {
            if (t >= plan.group_starts[g] && t < plan.group_starts[g] + plan.group_sizes[g]) {
                return static_cast<int32_t>(g);
            }
        }
        return -1;
    }
    if (t < plan.k + plan.l) {
        return static_cast<int32_t>(t - plan.k);
    }
    // All-symbol Transpose LRCs (A32, A64) fold global parities into local group 0;
    // separated LRCs have standalone ungrouped global parities (-1 -> empty target_group).
    return (plan.is_all_symbol != 0U) ? 0 : -1;
}

TargetRepairIoSummary lrc_repair_plan_to_io(
    const lynx_internal::lrc::LrcPlan& plan,
    uint32_t target,
    const lynx_internal::lrc::LrcRepairPlan& rp,
    uint64_t pkt_bytes) {
    TargetRepairIoSummary io{};
    io.target_node = target;
    for (uint32_t h = 0U; h < plan.n; ++h) {
        std::vector<ByteInterval> ivs;
        for (uint32_t s = 0U; s < plan.alpha; ++s) {
            if (rp.helper_mask[h * plan.alpha + s] != 0U) {
                ivs.push_back(ByteInterval{static_cast<uint64_t>(s) * pkt_bytes, pkt_bytes});
            }
        }
        if (ivs.empty()) continue;
        const HelperIoStats hst = compute_helper_io_stats(h, ivs, 4096U, 0ULL, 0ULL, 131072ULL);
        io.helpers.push_back(hst);
        io.logical_bytes += hst.logical_bytes;
        io.sector_4k_bytes += hst.sector_4k_bytes;
        io.coalesced_bytes += hst.coalesced_bytes;
        io.overread_bytes += hst.overread_bytes;
        io.max_extents_coalesced = std::max(io.max_extents_coalesced, hst.extents_coalesced);
        ++io.helper_count;
    }
    return io;
}

bool run_family_lrc(const CliArgs& cli, const std::vector<LynxCpuIsa>& host_isas, ArenaOutputs& out) {
    using namespace lynx_internal::lrc;
    static const LrcSpec specs[] = {
        {"lrc300_mr_sumrank",       "(12,2,2)", LRC_VAR_P300_SUMRANK,             12U, 2U, 2U, FROB16_KEY_5B_PACKED, false},
        {"lrc300_mr_sumrank",       "(16,2,4)", LRC_VAR_P300_SUMRANK,             16U, 2U, 4U, FROB16_KEY_5B_PACKED, true},
        {"lrc300_mr_sumrank",       "(32,4,4)", LRC_VAR_P300_SUMRANK,             32U, 4U, 4U, FROB16_KEY_5B_PACKED, false},
        {"lrc301_cauchy_opt_dist",  "(12,2,2)", LRC_VAR_P301_CAUCHY,              12U, 2U, 2U, FROB16_KEY_5B_PACKED, false},
        {"lrc301_cauchy_opt_dist",  "(16,2,4)", LRC_VAR_P301_CAUCHY,              16U, 2U, 4U, FROB16_KEY_5B_PACKED, false},
        {"lrc305_h3_certified",     "(16,2,3)", LRC_VAR_P305_H3_CERTIFIED,        16U, 2U, 3U, FROB16_KEY_5B_PACKED, false},
        {"lrc308_h4_orbit_1b",      "(16,2,4)", LRC_VAR_P308_H4_ORBIT,            16U, 2U, 4U, FROB16_KEY_5B_PACKED, false},
        {"lrc309_h4_shift4_a4",     "(16,2,4)", LRC_VAR_P309_H4_SHIFT4,           16U, 2U, 4U, FROB16_KEY_5B_PACKED, false},
        {"lrc1001_as_pack4_lw",     "(16,2,4)", LRC_VAR_ARENA_AS_PACK4_LW,        16U, 2U, 4U, FROB16_KEY_5B_PACKED, false},
        {"lrc1002_as_pack4_rf",     "(16,2,4)", LRC_VAR_ARENA_AS_PACK4_RF,        16U, 2U, 4U, FROB16_KEY_5B_PACKED, false},
        {"lrc1003_frob16_ondemand", "(32,4,4)", LRC_VAR_ARENA_FROB16_ONDEMAND,    32U, 4U, 4U, FROB16_KEY_5B_PACKED, false},
        {"lrc1004_frob16_orbit_5b", "(32,4,4)", LRC_VAR_ARENA_FROB16_ORBIT_SORTED,32U, 4U, 4U, FROB16_KEY_5B_PACKED, false},
        {"lrc1004_frob16_orbit_8b", "(32,4,4)", LRC_VAR_ARENA_FROB16_ORBIT_SORTED,32U, 4U, 4U, FROB16_KEY_8B_U64,    false},
        {"lrc1005_d32_transpose",   "(32,4,4)", LRC_VAR_ARENA_D32_TRANSPOSE,      32U, 4U, 4U, FROB16_KEY_5B_PACKED, false},
        {"lrc1006_a32_transpose",   "(32,4,4)", LRC_VAR_ARENA_A32_TRANSPOSE,      32U, 4U, 4U, FROB16_KEY_5B_PACKED, false},
        {"lrc1007_d64_transpose",   "(64,8,8)", LRC_VAR_ARENA_D64_TRANSPOSE,      64U, 8U, 8U, FROB16_KEY_5B_PACKED, false},
        {"lrc1008_a64_transpose",   "(64,8,8)", LRC_VAR_ARENA_A64_TRANSPOSE,      64U, 8U, 8U, FROB16_KEY_5B_PACKED, false},
        {"lrc1009_scalar_64_8_8",   "(64,8,8)", LRC_VAR_ARENA_SCALAR_64_8_8,      64U, 8U, 8U, FROB16_KEY_5B_PACKED, false}
    };

    const LynxCpuIsa best_isa = lynx_detected_isa();
    const lynx_internal::KernelTable* best_kt = lynx_internal::kernel_table_for_isa(best_isa);
    if (!best_kt || best_kt->isa != best_isa) {
        std::fprintf(stderr, "[bench_adapter_lynx] Missing best_isa kernel table\n");
        return false;
    }

    // Build BOTH 5B (8.89 MiB) and 8B (9.61 MiB) FROB16_ORBIT_SORTED tables once under zero-alloc audit!
    AlignedBuffer frob5_storage, frob8_storage, frob_scratch;
    Frob16OrbitTable frob5_tbl{}, frob8_tbl{};
    uint64_t frob5_build_ns = 0ULL, frob8_build_ns = 0ULL;
    {
        const size_t s5 = frob16_orbit_storage_bytes(FROB16_KEY_5B_PACKED);
        const size_t s8 = frob16_orbit_storage_bytes(FROB16_KEY_8B_U64);
        const size_t sc = frob16_orbit_build_scratch_bytes();
        if (!frob5_storage.allocate(s5, 64U) || !frob8_storage.allocate(s8, 64U) || !frob_scratch.allocate(sc, 64U)) {
            return false;
        }
        lynx_hash_t sha5{}, sha8{};
        alloc_audit_begin();
        const uint64_t t5 = steady_now_ns();
        const LynxResult r5 = frob16_orbit_table_build(
            FROB16_SEED_KUMMER_VK, FROB16_KEY_5B_PACKED,
            frob5_storage.data(), s5, frob_scratch.data(), sc, &frob5_tbl, &sha5);
        frob5_build_ns = steady_now_ns() - t5;
        const uint64_t t8 = steady_now_ns();
        const LynxResult r8 = frob16_orbit_table_build(
            FROB16_SEED_KUMMER_VK, FROB16_KEY_8B_U64,
            frob8_storage.data(), s8, frob_scratch.data(), sc, &frob8_tbl, &sha8);
        frob8_build_ns = steady_now_ns() - t8;
        const AllocWindowCounts wc_f = alloc_audit_end();
        if (r5 != LYNX_SUCCESS || r8 != LYNX_SUCCESS || !check_zero_alloc(out, "frob16_orbit_table_build", wc_f) ||
            std::memcmp(sha5.bytes, sha8.bytes, LYNX_HASH_BYTES) != 0) {
            std::fprintf(stderr, "[bench_adapter_lynx] frob16_orbit_table_build failed r5=%d r8=%d\n",
                         static_cast<int>(r5), static_cast<int>(r8));
            return false;
        }
        std::printf("[bench_adapter_lynx] [FROB16] Built 251,895-orbit tables: 5B=%zu B (alloc=%zu B, %.1f ms) | 8B=%zu B (alloc=%zu B, %.1f ms) sha=%s\n",
                    frob5_tbl.logical_bytes, frob5_storage.size(), static_cast<double>(frob5_build_ns) * 1e-6,
                    frob8_tbl.logical_bytes, frob8_storage.size(), static_cast<double>(frob8_build_ns) * 1e-6,
                    hash_to_hex(sha5, 8U).c_str());
    }

    for (const auto& sp : specs) {
        const std::vector<LynxCpuIsa> isas =
            (cli.isa_sweep || (cli.smoke && sp.isa_smoke_rep))
                ? host_isas
                : std::vector<LynxCpuIsa>{best_isa};

        // Use canonical frozen C11 wire_hash for active persistent LRC profiles (300/301/305/308/309),
        // and deterministic domain-tagged SHA-256 for non-wire ARENA-PROMOTE challengers 1001..1009.
        lynx_hash_t wire_hash{};
        const bool is_active_lrc = (sp.var == LRC_VAR_P300_SUMRANK || sp.var == LRC_VAR_P301_CAUCHY ||
                                    sp.var == LRC_VAR_P305_H3_CERTIFIED || sp.var == LRC_VAR_P308_H4_ORBIT ||
                                    sp.var == LRC_VAR_P309_H4_SHIFT4);
        if (is_active_lrc) {
            lynx_config_t wcfg{};
            wcfg.struct_size = sizeof(wcfg);
            wcfg.family = LYNX_CODE_LRC;
            wcfg.profile = static_cast<LynxProfile>(static_cast<uint32_t>(sp.var));
            wcfg.layout = LYNX_LAYOUT_AUTO;
            wcfg.k = sp.k;
            wcfg.l = sp.l;
            wcfg.r = sp.r;
            wcfg.shard_bytes = 0ULL;
            lynx_info_t winfo{};
            winfo.struct_size = sizeof(winfo);
            if (lynx_describe(&wcfg, nullptr, LYNX_ISA_AUTO, &winfo) != LYNX_SUCCESS) {
                std::fprintf(stderr, "[bench_adapter_lynx] lynx_describe failed for active LRC %s %s\n", sp.variant_name, sp.geom);
                return false;
            }
            wire_hash = winfo.wire_hash;
        } else {
            const std::string tag = std::string("LYNX-ARENA-") + sp.variant_name + "-" + sp.geom;
            lynx_internal::sha256_bytes(tag.data(), tag.size(), wire_hash.bytes);
        }

        std::unique_ptr<LrcPlan> plan(new (std::nothrow) LrcPlan{});
        if (!plan) return false;
        const uint64_t p0 = steady_now_ns();
        alloc_audit_begin();
        const LynxResult ir = (sp.var == LRC_VAR_ARENA_FROB16_ONDEMAND || sp.var == LRC_VAR_ARENA_FROB16_ORBIT_SORTED)
            ? lrc_plan_init_frob16(sp.var, FROB16_SEED_KUMMER_VK, &wire_hash, plan.get())
            : lrc_plan_init(sp.var, sp.k, sp.l, sp.r, &wire_hash, plan.get());
        const AllocWindowCounts wc_init = alloc_audit_end();
        uint64_t plan_ns = steady_now_ns() - p0;
        if (ir != LYNX_SUCCESS || !check_zero_alloc(out, sp.variant_name, wc_init)) {
            std::fprintf(stderr, "[bench_adapter_lynx] lrc_plan_init failed %s %s rc=%d\n",
                         sp.variant_name, sp.geom, static_cast<int>(ir));
            return false;
        }

        const Frob16OrbitTable* active_frob_tbl = nullptr;
        uint64_t extra_table_logical = 0ULL;
        uint64_t extra_table_alloc = 0ULL;
        if (sp.var == LRC_VAR_ARENA_FROB16_ORBIT_SORTED) {
            active_frob_tbl = (sp.frob_key_mode == FROB16_KEY_5B_PACKED) ? &frob5_tbl : &frob8_tbl;
            extra_table_logical = active_frob_tbl->logical_bytes;
            extra_table_alloc = (sp.frob_key_mode == FROB16_KEY_5B_PACKED) ? frob5_storage.size() : frob8_storage.size();
            plan_ns += (sp.frob_key_mode == FROB16_KEY_5B_PACKED) ? frob5_build_ns : frob8_build_ns;
#if defined(LYNX_BENCH_HAS_FROB16_ATTACH) && LYNX_BENCH_HAS_FROB16_ATTACH
            if (lrc_plan_attach_frob16_orbit_table(plan.get(), active_frob_tbl) != LYNX_SUCCESS) {
                std::fprintf(stderr, "[bench_adapter_lynx] lrc_plan_attach_frob16_orbit_table failed\n");
                return false;
            }
#endif
        }

        const std::string wh = hash_to_hex(plan->wire_hash, 8U);
        const uint32_t n = plan->n;
        const uint32_t gpar0 = plan->k + plan->l;
        std::vector<uint64_t> tiers = !cli.shard_sizes.empty() ? cli.shard_sizes : std::vector<uint64_t>{16384ULL};

        uint64_t last_s_eff = 0ULL;
        bool any_supported_tier_passed = false;

        // Precompute pair/multi erasure patterns once per LRC plan so we size cold rings from ALL timed ops!
        uint32_t pair_g = 0U;
        for (uint32_t g = 0U; g < plan->l; ++g) {
            if (plan->group_sizes[g] >= 2U) { pair_g = g; break; }
        }
        const uint32_t pg_s0 = plan->group_starts[pair_g];
        const uint32_t pg_s1 = pg_s0 + 1U;
        const uint32_t g0_start = plan->group_starts[0];
        const uint32_t g1_start = (plan->l > 1U) ? plan->group_starts[1] : (pg_s0 + 2U);
        const std::vector<uint32_t> pair_same_er = {pg_s0, pg_s1};
        const std::vector<uint32_t> pair_cross_er = {g0_start, g1_start};
        std::vector<uint32_t> multi_er;
        if (plan->r >= 4U && plan->l >= 4U) {
            uint32_t g_a = 0U, g_b = 0U;
            bool found_a = false, found_b = false;
            for (uint32_t g = 0U; g < plan->l; ++g) {
                if (plan->group_sizes[g] >= 3U) {
                    if (!found_a) { g_a = g; found_a = true; }
                    else { g_b = g; found_b = true; break; }
                }
            }
            if (found_a && found_b) {
                multi_er = {
                    plan->group_starts[g_a], plan->group_starts[g_a] + 1U, plan->group_starts[g_a] + 2U,
                    plan->group_starts[g_b], plan->group_starts[g_b] + 1U, plan->group_starts[g_b] + 2U
                };
            } else {
                multi_er = {pg_s0, pg_s1, g1_start, g1_start + 1U, gpar0};
            }
        } else if (plan->r >= 4U) {
            multi_er = {pg_s0, pg_s1, g1_start, g1_start + 1U, gpar0};
        } else if (plan->r == 3U) {
            multi_er = {pg_s0, pg_s1, g1_start, gpar0};
        } else {
            multi_er = {pg_s0, pg_s1, g1_start};
        }

        for (uint64_t s_req : tiers) {
            const uint64_t mult = std::max<uint64_t>(64ULL, static_cast<uint64_t>(plan->alpha) * std::max<uint32_t>(plan->symbol_bytes, 64U));
            const uint32_t r_tot = plan->l + plan->r;
            uint64_t s_eff = 0ULL;
            uint64_t ring_shards_b = 0ULL;
            const bool overflow_s = !align_shard_up_checked(s_req, mult, s_eff) ||
                                    !checked_mul_u64(static_cast<uint64_t>(n + r_tot + 1U), s_eff, ring_shards_b) ||
                                    ring_shards_b > (std::numeric_limits<uint64_t>::max() - sizeof(lynx_hash_t)) ||
                                    s_eff > (1ULL << 40U);
            last_s_eff = overflow_s ? s_req : s_eff;
            if (overflow_s || exceeds_4x_tier(s_eff, s_req)) {
                CommonKey uck;
                uck.run_id = cli.run_id;
                uck.cell_id = canonical_cell_id(sp.geom, s_req);
                uck.geometry = sp.geom;
                uck.k = plan->k; uck.n = n; uck.r_total = r_tot; uck.r_global = plan->r;
                uck.l_local = static_cast<int32_t>(plan->l);
                uck.s_requested_bytes = s_req;
                uck.s_effective_bytes = overflow_s ? s_req : s_eff;
                uck.s_allocated_bytes = overflow_s ? s_req : s_eff;
                uck.codec_id = "lynx"; uck.adapter_variant = sp.variant_name;
                uck.profile_id = std::to_string(static_cast<uint32_t>(sp.var));
                uck.layout_id = (plan->alpha > 1U) ? "packed" : "linear";
                uck.wire_hash = wh;
                uck.field_id = (plan->base_field_bits == 32U) ? "GF32"
                             : ((plan->base_field_bits == 16U) ? "GF65536_TOWER" : "GF256_0x11D");
                uck.field_bits = plan->base_field_bits;
                uck.alpha = plan->alpha;
                uck.isa_requested = (isas.size() > 1U) ? isa_to_str(best_isa) : "AUTO";
                uck.isa_actual = isa_to_str(best_isa);
                uck.threads = 1U; uck.cache_regime = "unsupported";
                emit_axis5_unsupported(out, uck, overflow_s ? "shard_size_overflow" : "min_shard_exceeds_4x_tier");
                continue;
            }
            const uint64_t pkt_b = s_eff / plan->alpha;

            const size_t enc_ws_b = lrc_workspace_bytes(plan.get(), LRC_OP_ENCODE, static_cast<size_t>(s_eff));
            const size_t ver_ws_b = lrc_workspace_bytes(plan.get(), LRC_OP_VERIFY, static_cast<size_t>(s_eff));
            const size_t rep_ws_b = lrc_workspace_bytes(plan.get(), LRC_OP_REPAIR_SUBPKT, static_cast<size_t>(s_eff));
            const size_t dec_ws_b = lrc_workspace_bytes(plan.get(), LRC_OP_DECODE, static_cast<size_t>(s_eff));
            const size_t ec_ws_b  = lrc_workspace_bytes(plan.get(), LRC_OP_LOCATE_EC, static_cast<size_t>(s_eff));
            const size_t ws_max = std::max({enc_ws_b, ver_ws_b, rep_ws_b, dec_ws_b, ec_ws_b, size_t{64U}});
            AlignedBuffer ws;
            if (!ws.allocate(ws_max, 64U)) return false;

            // Compute exact Axis 1 I/O & minimum in-memory distinct footprint across ALL timed LRC ops BEFORE sizing rings!
            std::vector<TargetRepairIoSummary> all_node_io(n);
            for (uint32_t t = 0U; t < n; ++t) {
                LrcRepairPlan rp{};
                if (lrc_plan_repair(plan.get(), &t, 1U, &rp) != LYNX_SUCCESS) {
                    std::fprintf(stderr, "[bench_adapter_lynx] lrc_plan_repair failed %s target=%u\n", sp.variant_name, t);
                    return false;
                }
                all_node_io[t] = lrc_repair_plan_to_io(*plan, t, rp, pkt_b);
            }
            const TargetRepairIoSummary& target0_io = all_node_io[0];
            const TargetRepairIoSummary& gpar0_io = all_node_io[gpar0];
            // Size cold rings strictly from rotating per-stripe bytes (excluding fixed scratch outputs!)
            uint64_t min_op_rotating = std::min(target0_io.logical_bytes, gpar0_io.logical_bytes);
            const std::vector<uint32_t>* const lrc_pats[] = {&pair_same_er, &pair_cross_er, &multi_er};
            for (const std::vector<uint32_t>* pat : lrc_pats) {
                LrcRepairPlan prp{};
                if (lrc_plan_repair(plan.get(), pat->data(), static_cast<uint32_t>(pat->size()), &prp) != LYNX_SUCCESS) {
                    std::fprintf(stderr, "[bench_adapter_lynx] lrc_plan_repair multi failed %s\n", sp.variant_name);
                    return false;
                }
                const uint64_t op_rot = static_cast<uint64_t>(prp.packets_read) * pkt_b;
                min_op_rotating = std::min(min_op_rotating, op_rot);
            }

            const uint64_t ring_per_stripe = ring_shards_b + sizeof(lynx_hash_t);
            std::vector<CachePlan> cplans;
            if (!build_cache_plans(cli, out.llc_bytes, ring_per_stripe, static_cast<uint64_t>(n) * s_eff, min_op_rotating, cplans)) {
                return false;
            }

            bool io_emitted_for_tier = false;

            // Pre-encode reference ring ONCE per (contender, s_eff, cache_plan) using best_kt!
            for (const auto& cp : cplans) {
                if (cp.unsupported_regime) {
                    CommonKey uck;
                    uck.run_id = cli.run_id;
                    uck.cell_id = canonical_cell_id(sp.geom, s_req);
                    uck.geometry = sp.geom;
                    uck.k = plan->k; uck.n = n; uck.r_total = r_tot; uck.r_global = plan->r;
                    uck.l_local = static_cast<int32_t>(plan->l);
                    uck.s_requested_bytes = s_req; uck.s_effective_bytes = s_eff; uck.s_allocated_bytes = s_eff;
                    uck.codec_id = "lynx"; uck.adapter_variant = sp.variant_name;
                    uck.profile_id = std::to_string(static_cast<uint32_t>(sp.var));
                    uck.layout_id = (plan->alpha > 1U) ? "packed" : "linear";
                    uck.wire_hash = wh;
                    uck.field_id = (plan->base_field_bits == 32U) ? "GF32"
                                 : ((plan->base_field_bits == 16U) ? "GF65536_TOWER" : "GF256_0x11D");
                    uck.field_bits = plan->base_field_bits;
                    uck.alpha = plan->alpha;
                    uck.isa_requested = (isas.size() > 1U) ? isa_to_str(best_isa) : "AUTO";
                    uck.isa_actual = isa_to_str(best_isa);
                    uck.threads = 1U; uck.cache_regime = "unsupported";
                    emit_axis5_unsupported(out, uck, cp.unsupported_reason);
                    continue;
                }
                const uint32_t np = cp.pool_stripes;
                std::vector<AlignedBuffer> ref_shards(static_cast<size_t>(np) * n);
                std::vector<AlignedBuffer> enc_par_ring(static_cast<size_t>(np) * r_tot);
                std::vector<AlignedBuffer> corrupt0_ring(np);
                std::vector<lynx_hash_t> stripe_digests(np);
                for (uint32_t ps = 0U; ps < np; ++ps) {
                    for (uint32_t i = 0U; i < n; ++i) {
                        const size_t idx = static_cast<size_t>(ps) * n + i;
                        if (!ref_shards[idx].allocate(static_cast<size_t>(s_eff), 64U)) return false;
                        if (i < plan->k) {
                            fill_deterministic_payload(
                                ref_shards[idx].data(), static_cast<size_t>(s_eff), kMasterSeed, kStreamPayloadFill,
                                (static_cast<uint64_t>(sp.var) << 24U) ^ (static_cast<uint64_t>(ps) << 10U) ^ i);
                        } else {
                            ref_shards[idx].poison(0xCC);
                        }
                    }
                    for (uint32_t j = 0U; j < r_tot; ++j) {
                        const size_t pidx = static_cast<size_t>(ps) * r_tot + j;
                        if (!enc_par_ring[pidx].allocate(static_cast<size_t>(s_eff), 64U)) return false;
                        enc_par_ring[pidx].poison(0xCC);
                    }
                    if (!corrupt0_ring[ps].allocate(static_cast<size_t>(s_eff), 64U)) return false;
                    std::memcpy(corrupt0_ring[ps].data(), ref_shards[static_cast<size_t>(ps) * n + 0U].data(), static_cast<size_t>(s_eff));
                    corrupt0_ring[ps].data()[0] ^= 0xA5U;
                }
                std::vector<const uint8_t*> d_ptrs(plan->k, nullptr);
                std::vector<uint8_t*> l_ptrs(plan->l, nullptr);
                std::vector<uint8_t*> g_ptrs(plan->r, nullptr);
                std::vector<const uint8_t*> all_ptrs(n, nullptr);
                std::vector<lynx_ro_t> pre_ro(plan->k);
                for (uint32_t ps = 0U; ps < np; ++ps) {
                    for (uint32_t i = 0U; i < plan->k; ++i) {
                        d_ptrs[i] = ref_shards[static_cast<size_t>(ps) * n + i].data();
                        pre_ro[i] = lynx_ro_t{d_ptrs[i], static_cast<size_t>(s_eff)};
                    }
                    for (uint32_t i = 0U; i < plan->l; ++i) l_ptrs[i] = ref_shards[static_cast<size_t>(ps) * n + plan->k + i].data();
                    for (uint32_t i = 0U; i < plan->r; ++i) g_ptrs[i] = ref_shards[static_cast<size_t>(ps) * n + plan->k + plan->l + i].data();
                    if (lrc_encode(plan.get(), best_kt, d_ptrs.data(), l_ptrs.data(), g_ptrs.data(),
                                   static_cast<size_t>(s_eff), ws.data(), enc_ws_b) != LYNX_SUCCESS) {
                        std::fprintf(stderr, "[bench_adapter_lynx] lrc reference pre-encode failed %s\n", sp.variant_name);
                        return false;
                    }
                    if (lynx_internal::integrity::compute_stripe_digest(
                            plan->wire_hash, 1ULL, 1ULL, pre_ro.data(), plan->k, static_cast<size_t>(s_eff),
                            &stripe_digests[ps]) != LYNX_SUCCESS) {
                        return false;
                    }
                }

                // Emit Axis 1 (exact lrc_target_group_exact!) + Axis 4 concrete 4 KiB overwrite probe ONCE per tier!
                if (!io_emitted_for_tier) {
                    CommonKey iock;
                    iock.run_id = cli.run_id;
                    iock.cell_id = canonical_cell_id(sp.geom, s_req);
                    iock.geometry = sp.geom;
                    iock.k = plan->k; iock.n = n; iock.r_total = r_tot; iock.r_global = plan->r;
                    iock.l_local = static_cast<int32_t>(plan->l);
                    iock.s_requested_bytes = s_req; iock.s_effective_bytes = s_eff; iock.s_allocated_bytes = s_eff;
                    iock.codec_id = "lynx"; iock.adapter_variant = sp.variant_name;
                    iock.profile_id = std::to_string(static_cast<uint32_t>(sp.var));
                    iock.layout_id = (plan->alpha > 1U) ? "packed" : "linear";
                    iock.wire_hash = wh;
                    iock.field_id = (plan->base_field_bits == 32U) ? "GF32"
                                  : ((plan->base_field_bits == 16U) ? "GF65536_TOWER" : "GF256_0x11D");
                    iock.field_bits = plan->base_field_bits;
                    iock.alpha = plan->alpha;
                    iock.isa_requested = (isas.size() > 1U) ? isa_to_str(best_isa) : "AUTO";
                    iock.isa_actual = isa_to_str(best_isa);
                    iock.threads = 1U;
                    for (uint32_t t = 0U; t < n; ++t) {
                        emit_axis1_target(out, iock, t, lrc_target_group_exact(*plan, t), all_node_io[t]);
                    }
                    // Verify histogram API succeeds (no silent drop!) AND run concrete 4 KiB overwrite matching Clay/Cyclic!
                    uint32_t whist[32]{};
                    uint32_t max_w = 0U;
                    if (lrc_measure_write_histogram(plan.get(), true, whist, &max_w) != LYNX_SUCCESS || max_w <= 1U) {
                        std::fprintf(stderr, "[bench_adapter_lynx] lrc_measure_write_histogram FAILED %s max_w=%u\n",
                                     sp.variant_name, max_w);
                        return false;
                    }
                    AlignedBuffer mod_d0;
                    if (!mod_d0.allocate(static_cast<size_t>(s_eff), 64U)) return false;
                    std::memcpy(mod_d0.data(), ref_shards[0].data(), static_cast<size_t>(s_eff));
                    const size_t wlen = std::min<size_t>(4096U, static_cast<size_t>(s_eff));
                    for (size_t b = 0U; b < wlen; ++b) mod_d0.data()[b] ^= 0x5AU;
                    for (uint32_t i = 0U; i < plan->k; ++i) d_ptrs[i] = (i == 0U) ? mod_d0.data() : ref_shards[i].data();
                    std::vector<AlignedBuffer> mod_par(r_tot);
                    std::vector<const uint8_t*> orig_p(r_tot);
                    std::vector<const uint8_t*> mod_p_ro(r_tot);
                    for (uint32_t j = 0U; j < r_tot; ++j) {
                        if (!mod_par[j].allocate(static_cast<size_t>(s_eff), 64U)) return false;
                        orig_p[j] = ref_shards[plan->k + j].data();
                        mod_p_ro[j] = mod_par[j].data();
                    }
                    for (uint32_t i = 0U; i < plan->l; ++i) l_ptrs[i] = mod_par[i].data();
                    for (uint32_t i = 0U; i < plan->r; ++i) g_ptrs[i] = mod_par[plan->l + i].data();
                    if (lrc_encode(plan.get(), best_kt, d_ptrs.data(), l_ptrs.data(), g_ptrs.data(),
                                   static_cast<size_t>(s_eff), ws.data(), enc_ws_b) != LYNX_SUCCESS) {
                        return false;
                    }
                    const ConcreteOverwriteStats ow = measure_concrete_parity_diff(orig_p.data(), mod_p_ro.data(), r_tot, s_eff, plan->alpha);
                    emit_axis4_write(out, iock, 0U, 0ULL, wlen, ow.r_touched, ow.elem_pkts_touched, ow.parity_sectors_bp, ow.parity_extents_mp);
                    io_emitted_for_tier = true;
                }

                // Single shared ring cursor advancing continuously across ALL ops & ISAs (skipping slot 0 touched by Axis 4).
                uint32_t ring_cursor = (np > 1U) ? 1U : 0U;

                for (size_t isa_idx = 0U; isa_idx < isas.size(); ++isa_idx) {
                    const LynxCpuIsa isa = isas[isa_idx];
                    const lynx_internal::KernelTable* kt = lynx_internal::kernel_table_for_isa(isa);
                    if (!kt || kt->isa != isa) {
                        std::fprintf(stderr, "[bench_adapter_lynx] LRC kernel_table_for_isa FAILED for %s isa=%s\n",
                                     sp.variant_name, isa_to_str(isa).c_str());
                        return false;
                    }

                    CommonKey ck;
                    ck.run_id = cli.run_id;
                    ck.cell_id = canonical_cell_id(sp.geom, s_req);
                    ck.geometry = sp.geom;
                    ck.k = plan->k; ck.n = n; ck.r_total = r_tot; ck.r_global = plan->r;
                    ck.l_local = static_cast<int32_t>(plan->l);
                    ck.s_requested_bytes = s_req; ck.s_effective_bytes = s_eff; ck.s_allocated_bytes = s_eff;
                    ck.codec_id = "lynx"; ck.adapter_variant = sp.variant_name;
                    ck.profile_id = std::to_string(static_cast<uint32_t>(sp.var));
                    ck.layout_id = (plan->alpha > 1U) ? "packed" : "linear";
                    ck.wire_hash = wh;
                    ck.field_id = (plan->base_field_bits == 32U) ? "GF32"
                                : ((plan->base_field_bits == 16U) ? "GF65536_TOWER" : "GF256_0x11D");
                    ck.field_bits = plan->base_field_bits;
                    ck.alpha = plan->alpha;
                    ck.isa_requested = (isas.size() > 1U) ? isa_to_str(isa) : "AUTO";
                    ck.isa_actual = isa_to_str(kt->isa);
                    ck.threads = 1U;
                    ck.cache_regime = cp.cache_regime;

                    // Axis 5: Encode into poisoned enc_par_ring + Verify on offset stripe!
                    const uint32_t warmups = cli.smoke ? 0U : 1U;
                    for (uint32_t u = 0U; u < warmups; ++u) {
                        const uint32_t ps = ring_cursor++ % np;
                        for (uint32_t i = 0U; i < plan->k; ++i) d_ptrs[i] = ref_shards[static_cast<size_t>(ps) * n + i].data();
                        for (uint32_t i = 0U; i < plan->l; ++i) l_ptrs[i] = enc_par_ring[static_cast<size_t>(ps) * r_tot + i].data();
                        for (uint32_t i = 0U; i < plan->r; ++i) g_ptrs[i] = enc_par_ring[static_cast<size_t>(ps) * r_tot + plan->l + i].data();
                        if (lrc_encode(plan.get(), kt, d_ptrs.data(), l_ptrs.data(), g_ptrs.data(), static_cast<size_t>(s_eff), ws.data(), enc_ws_b) != LYNX_SUCCESS) return false;
                        for (uint32_t j = 0U; j < r_tot; ++j) enc_par_ring[static_cast<size_t>(ps) * r_tot + j].poison(0xCC);
                    }
                    const uint64_t budget_ns = max_op_budget_ns(cli);
                    uint64_t enc_elapsed_ns = 0ULL;
                    for (uint32_t rep = 0U; rep < cli.reps; ++rep) {
                        const uint32_t ps = ring_cursor++ % np;
                        const uint32_t vps = (np >= 2U) ? ((ps + np / 2U) % np) : ps;
                        for (uint32_t i = 0U; i < plan->k; ++i) d_ptrs[i] = ref_shards[static_cast<size_t>(ps) * n + i].data();
                        for (uint32_t i = 0U; i < plan->l; ++i) l_ptrs[i] = enc_par_ring[static_cast<size_t>(ps) * r_tot + i].data();
                        for (uint32_t i = 0U; i < plan->r; ++i) g_ptrs[i] = enc_par_ring[static_cast<size_t>(ps) * r_tot + plan->l + i].data();
                        for (uint32_t i = 0U; i < n; ++i) all_ptrs[i] = ref_shards[static_cast<size_t>(vps) * n + i].data();

                        alloc_audit_begin();
                        const uint64_t e0 = steady_now_ns();
                        const LynxResult er = lrc_encode(plan.get(), kt, d_ptrs.data(), l_ptrs.data(), g_ptrs.data(),
                                                         static_cast<size_t>(s_eff), ws.data(), enc_ws_b);
                        const uint64_t enc_ns = steady_now_ns() - e0;
                        const uint64_t v0 = steady_now_ns();
                        const LynxResult vr = lrc_verify(plan.get(), kt, all_ptrs.data(),
                                                         static_cast<size_t>(s_eff), ws.data(), ver_ws_b);
                        const uint64_t ver_ns = steady_now_ns() - v0;
                        const AllocWindowCounts wc_e = alloc_audit_end();
                        if (er != LYNX_SUCCESS || vr != LYNX_SUCCESS || !check_zero_alloc(out, sp.variant_name, wc_e)) {
                            std::fprintf(stderr, "[bench_adapter_lynx] lrc encode/verify failed %s\n", sp.variant_name);
                            return false;
                        }
                        for (uint32_t j = 0U; j < r_tot; ++j) {
                            if (std::memcmp(enc_par_ring[static_cast<size_t>(ps) * r_tot + j].data(),
                                            ref_shards[static_cast<size_t>(ps) * n + plan->k + j].data(),
                                            static_cast<size_t>(s_eff)) != 0) {
                                std::fprintf(stderr, "[bench_adapter_lynx] lrc encode memcmp mismatch %s p=%u\n", sp.variant_name, j);
                                return false;
                            }
                        }
                        const std::string kat_hex = payload_sha256_prefix(enc_par_ring[static_cast<size_t>(ps) * r_tot].data(), static_cast<size_t>(s_eff));
                        for (uint32_t j = 0U; j < r_tot; ++j) enc_par_ring[static_cast<size_t>(ps) * r_tot + j].poison(0xCC);

                        const uint64_t plan_ram_logical = sizeof(LrcPlan) + extra_table_logical;
                        const uint64_t total_live_alloc = sizeof(LrcPlan) + extra_table_alloc + sizeof(LrcRepairPlan) + enc_ws_b;
                        if (!emit_axis5_encode(
                                out, ck, cp, rep,
                                static_cast<uint64_t>(n) * s_eff,
                                plan_ns, enc_ns, ver_ns,
                                plan_ram_logical, sizeof(LrcRepairPlan), enc_ws_b,
                                total_live_alloc, wc_e, kat_hex)) {
                            return false;
                        }
                        enc_elapsed_ns += enc_ns;
                        if (budget_ns > 0ULL && enc_elapsed_ns >= budget_ns) break;
                    }

                    // Helper to run None-poisoned subpacket repair or FROB16 orbit decode with genuine 5-part timing.
                    auto run_lrc_repair = [&](const std::vector<uint32_t>& erased,
                                              const char* op_name,
                                              const char* fclass,
                                              const TargetRepairIoSummary* derived_io,
                                              bool use_frob_orbit) -> bool {
                        const uint32_t ne = static_cast<uint32_t>(erased.size());
                        std::vector<AlignedBuffer> outs(ne);
                        std::vector<uint8_t*> out_ptrs(ne);
                        for (uint32_t i = 0U; i < ne; ++i) {
                            if (!outs[i].allocate(static_cast<size_t>(s_eff), 64U)) return false;
                            out_ptrs[i] = outs[i].data();
                        }
                        std::vector<const uint8_t*> hp(static_cast<size_t>(n) * plan->alpha, nullptr);
                        std::vector<const uint8_t*> in_s(n, nullptr);
                        uint64_t op_elapsed_ns = 0ULL;
                        const uint32_t total_iters = warmups + cli.reps;
                        for (uint32_t it = 0U; it < total_iters; ++it) {
                            const bool timed = (it >= warmups);
                            const uint32_t rep = timed ? (it - warmups) : 0U;
                            const uint32_t ps = ring_cursor++ % np;
                            LrcRepairPlan rp{};
                            alloc_audit_begin();
                            const uint64_t s0 = steady_now_ns();
                            const LynxResult pr = lrc_plan_repair(plan.get(), erased.data(), ne, &rp);
                            const uint64_t sched_ns = steady_now_ns() - s0;
                            const AllocWindowCounts wc_p = alloc_audit_end();
                            if (pr != LYNX_SUCCESS || !check_zero_alloc(out, "lrc_plan_repair", wc_p)) {
                                std::fprintf(stderr, "[bench_adapter_lynx] lrc_plan_repair failed %s op=%s rc=%d\n",
                                             sp.variant_name, op_name, static_cast<int>(pr));
                                return false;
                            }

                            const uint64_t g0 = steady_now_ns();
                            if (use_frob_orbit && active_frob_tbl != nullptr) {
                                for (uint32_t i = 0U; i < n; ++i) in_s[i] = ref_shards[static_cast<size_t>(ps) * n + i].data();
                                for (uint32_t e : erased) in_s[e] = nullptr;
                            } else {
                                std::fill(hp.begin(), hp.end(), nullptr);
                                for (uint32_t h = 0U; h < n; ++h) {
                                    for (uint32_t s = 0U; s < plan->alpha; ++s) {
                                        if (rp.helper_mask[h * plan->alpha + s] != 0U) {
                                            hp[h * plan->alpha + s] =
                                                ref_shards[static_cast<size_t>(ps) * n + h].data() + static_cast<size_t>(s) * pkt_b;
                                        }
                                    }
                                }
                            }
                            const uint64_t gather_ns = steady_now_ns() - g0;

                            for (auto& ob : outs) ob.poison(0x55);
                            alloc_audit_begin();
                            const uint64_t x0 = steady_now_ns();
                            const LynxResult rr = (use_frob_orbit && active_frob_tbl != nullptr)
                                ? lrc_decode_erased_frob16_orbit(plan.get(), active_frob_tbl, kt, erased.data(), ne,
                                                                 in_s.data(), out_ptrs.data(), static_cast<size_t>(s_eff), ws.data(), dec_ws_b)
                                : lrc_repair_subpackets(plan.get(), kt, erased.data(), ne,
                                                        hp.data(), out_ptrs.data(), static_cast<size_t>(s_eff), ws.data(), rep_ws_b);
                            const uint64_t exec_ns = steady_now_ns() - x0;
                            const AllocWindowCounts wc_r = alloc_audit_end();
                            if (rr != LYNX_SUCCESS || !check_zero_alloc(out, "lrc_repair", wc_r)) {
                                std::fprintf(stderr, "[bench_adapter_lynx] lrc repair failed %s op=%s rc=%d\n",
                                             sp.variant_name, op_name, static_cast<int>(rr));
                                return false;
                            }
                            for (uint32_t i = 0U; i < ne; ++i) {
                                if (std::memcmp(outs[i].data(), ref_shards[static_cast<size_t>(ps) * n + erased[i]].data(), static_cast<size_t>(s_eff)) != 0) {
                                    std::fprintf(stderr, "[bench_adapter_lynx] lrc repair memcmp mismatch %s op=%s\n",
                                                 sp.variant_name, op_name);
                                    return false;
                                }
                            }
                            if (timed) {
                                const uint64_t read_b = static_cast<uint64_t>(rp.packets_read) * pkt_b;
                                const uint64_t rot_b = (derived_io != nullptr) ? derived_io->logical_bytes : read_b;
                                const uint64_t dist_b = (derived_io != nullptr) ? (derived_io->logical_bytes + s_eff)
                                                                                : (read_b + static_cast<uint64_t>(ne) * s_eff);
                                const int32_t tn = (ne == 1U) ? static_cast<int32_t>(erased[0]) : -1;
                                const int32_t tg = (ne == 1U) ? lrc_target_group_exact(*plan, erased[0]) : -1;
                                if (!emit_axis2_op(
                                        out, ck, cp, op_name, fclass, multi_node_failure_mask(erased.data(), ne),
                                        tn, tg, rep, dist_b, rot_b,
                                        plan_ns, sched_ns, gather_ns, exec_ns, 0ULL, static_cast<uint64_t>(ne) * s_eff,
                                        derived_io, ne)) {
                                    return false;
                                }
                                op_elapsed_ns += exec_ns;
                                if (budget_ns > 0ULL && op_elapsed_ns >= budget_ns) break;
                            }
                        }
                        return true;
                    };

                    // 1. Single data repair (target 0)
                    if (!run_lrc_repair({0U}, "repair_single", "single", &target0_io, false)) return false;
                    // 2. Single global parity repair (target k + l)
                    if (!run_lrc_repair({gpar0}, "repair_single_parity", "single", &gpar0_io,
                                        sp.var == LRC_VAR_ARENA_FROB16_ORBIT_SORTED)) return false;
                    // 3. Same-group pair
                    if (!run_lrc_repair(pair_same_er, "repair_pair_same_group", "pair", nullptr,
                                        sp.var == LRC_VAR_ARENA_FROB16_ORBIT_SORTED)) return false;
                    // 4. Cross-group pair
                    if (!run_lrc_repair(pair_cross_er, "repair_pair_cross_group", "pair", nullptr, false)) return false;
                    // 5. Multi-node decode (genuine reduced-cost-4 6-erasure witness on FROB16 5B & 8B!)
                    if (!run_lrc_repair(multi_er, "decode_multi", "multi", nullptr,
                                        sp.var == LRC_VAR_ARENA_FROB16_ORBIT_SORTED)) return false;

                    // 6. Axis 7 + Axis 2 heal_auth_ec: zero-memcpy rotating cold-ring heal + FULL forged-digest proofs!
                    {
                        std::vector<lynx_rw_t> rw_views(n);
                        lynx_integrity_t sauth{};
                        sauth.struct_size = sizeof(sauth);
                        sauth.scheme = LYNX_STRIPE_SHA256;
                        sauth.stripe_id = 1ULL;
                        sauth.generation = 1ULL;
                        const uint64_t log_b = static_cast<uint64_t>(n) * s_eff;
                        const uint64_t phys_b = aligned_4k_stripe_phys_bytes(n, s_eff);

                        const bool use_p308_e3 = (sp.var == LRC_VAR_P308_H4_ORBIT);
                        const bool use_auth_pmds = ((plan->caps & LYNX_CAP_AUTH_PMDS) != 0ULL) &&
                                                   (sp.var == LRC_VAR_P300_SUMRANK || sp.var == LRC_VAR_P305_H3_CERTIFIED);
                        const bool use_bdd = (!use_p308_e3) && (!use_auth_pmds) &&
                                             ((plan->caps & LYNX_CAP_BDD) != 0ULL) &&
                                             (sp.var == LRC_VAR_P301_CAUCHY || sp.var == LRC_VAR_P309_H4_SHIFT4);

                        if (use_p308_e3 || use_auth_pmds || use_bdd) {
                            // Positive e=1 silent corruption heal rotating across pre-corrupted cold-ring slots!
                            lynx_ec_t ec{};
                            ec.struct_size = sizeof(ec);
                            ec.mode = use_auth_pmds ? LYNX_EC_AUTH_PMDS : LYNX_EC_BOUNDED_DISTANCE;
                            ec.max_errors = 1U;
                            ec.flags = 0U;

                            uint64_t h_elapsed_ns = 0ULL;
                            const uint32_t total_iters = warmups + cli.reps;
                            for (uint32_t it = 0U; it < total_iters; ++it) {
                                const bool timed = (it >= warmups);
                                const uint32_t rep = timed ? (it - warmups) : 0U;
                                const uint32_t ps = ring_cursor++ % np;
                                rw_views[0] = lynx_rw_t{corrupt0_ring[ps].data(), static_cast<size_t>(s_eff)};
                                for (uint32_t i = 1U; i < n; ++i) {
                                    rw_views[i] = lynx_rw_t{ref_shards[static_cast<size_t>(ps) * n + i].data(), static_cast<size_t>(s_eff)};
                                }
                                sauth.expected_digest = stripe_digests[ps];
                                lynx_error_report_t report{};
                                report.struct_size = sizeof(report);

                                alloc_audit_begin();
                                const uint64_t h0 = steady_now_ns();
                                const LynxResult hr = use_p308_e3
                                    ? lrc_p308_auth_locate_e3(plan.get(), kt, &sauth, rw_views.data(),
                                                              static_cast<size_t>(s_eff), &report, true, ws.data(), ec_ws_b)
                                    : lrc_locate_and_correct(plan.get(), kt, &ec, &sauth, nullptr, 0U, rw_views.data(),
                                                             static_cast<size_t>(s_eff), &report, true, ws.data(), ec_ws_b);
                                const uint64_t heal_ns = steady_now_ns() - h0;
                                const AllocWindowCounts wc_h = alloc_audit_end();

                                if (hr != LYNX_SUCCESS || !check_zero_alloc(out, "lrc_heal_auth_ec", wc_h) ||
                                    std::memcmp(corrupt0_ring[ps].data(), ref_shards[static_cast<size_t>(ps) * n + 0U].data(), static_cast<size_t>(s_eff)) != 0) {
                                    std::fprintf(stderr, "[bench_adapter_lynx] lrc required heal FAILED %s rc=%d\n",
                                                 sp.variant_name, static_cast<int>(hr));
                                    return false;
                                }
                                corrupt0_ring[ps].data()[0] ^= 0xA5U; // Re-corrupt outside timing
                                if (timed) {
                                    if (!emit_axis2_op(
                                            out, ck, cp, "heal_auth_ec", "single", "0x1", 0, lrc_target_group_exact(*plan, 0U),
                                            rep, log_b, log_b, plan_ns, 0ULL, 0ULL, heal_ns, 0ULL, s_eff, nullptr, 1U)) {
                                        return false;
                                    }
                                    if (rep == 0U) {
                                        emit_axis7_integrity(
                                            out, ck, use_auth_pmds ? "auth_pmds_e1_vtc" : (use_p308_e3 ? "p308_e1_auth_vtc" : "bdd_e1_auth_vtc"),
                                            "0x1", "[0]", 1U, 0U, 1U, true, "LYNX_SUCCESS", "LYNX_SUCCESS",
                                            log_b, phys_b, 1U, 0ULL, heal_ns, 0ULL, 0ULL, 0ULL, 0ULL, 0U, 0U);
                                    }
                                    h_elapsed_ns += heal_ns;
                                    if (budget_ns > 0ULL && h_elapsed_ns >= budget_ns) break;
                                }
                            }

                            // Negative forged-digest VTC rejection: dedicated scratch snapshot ALL n shards + report sentinel -> 0 mutations!
                            std::vector<AlignedBuffer> rw_copy(n);
                            std::vector<AlignedBuffer> orig_snap(n);
                            for (uint32_t i = 0U; i < n; ++i) {
                                if (!rw_copy[i].allocate(static_cast<size_t>(s_eff), 64U) ||
                                    !orig_snap[i].allocate(static_cast<size_t>(s_eff), 64U)) return false;
                                std::memcpy(rw_copy[i].data(), ref_shards[i].data(), static_cast<size_t>(s_eff));
                                rw_views[i] = lynx_rw_t{rw_copy[i].data(), static_cast<size_t>(s_eff)};
                            }
                            sauth.expected_digest = stripe_digests[0];
                            lynx_integrity_t bad_auth = sauth;
                            bad_auth.expected_digest.bytes[0] ^= 0x01U;
                            rw_copy[0].data()[0] ^= 0x5AU;
                            for (uint32_t i = 0U; i < n; ++i) {
                                std::memcpy(orig_snap[i].data(), rw_copy[i].data(), static_cast<size_t>(s_eff));
                            }
                            lynx_error_report_t bad_rep{};
                            std::memset(&bad_rep, 0x5A, sizeof(bad_rep));
                            bad_rep.struct_size = sizeof(bad_rep);
                            const lynx_error_report_t orig_rep = bad_rep;

                            alloc_audit_begin();
                            const uint64_t f0 = steady_now_ns();
                            const LynxResult br = use_p308_e3
                                ? lrc_p308_auth_locate_e3(plan.get(), kt, &bad_auth, rw_views.data(),
                                                          static_cast<size_t>(s_eff), &bad_rep, true, ws.data(), ec_ws_b)
                                : lrc_locate_and_correct(plan.get(), kt, &ec, &bad_auth, nullptr, 0U, rw_views.data(),
                                                         static_cast<size_t>(s_eff), &bad_rep, true, ws.data(), ec_ws_b);
                            const uint64_t rej_ns = steady_now_ns() - f0;
                            const AllocWindowCounts wc_f = alloc_audit_end();
                            const uint64_t mut_pay = count_mutated_bytes_all(rw_copy, orig_snap, n, static_cast<size_t>(s_eff));
                            const uint64_t mut_rep = count_mutated_raw(&bad_rep, &orig_rep, sizeof(bad_rep));
                            if (br != LYNX_INTEGRITY_FAILURE || mut_pay != 0ULL || mut_rep != 0ULL ||
                                !check_zero_alloc(out, "lrc_vtc_forged", wc_f)) {
                                std::fprintf(stderr, "[bench_adapter_lynx] lrc VTC forged reject FAILED %s rc=%d mut_pay=%llu mut_rep=%llu\n",
                                             sp.variant_name, static_cast<int>(br),
                                             static_cast<unsigned long long>(mut_pay), static_cast<unsigned long long>(mut_rep));
                                return false;
                            }
                            if (!cp.has_dedicated_warm_pass) {
                                CommonKey ck_forged = ck;
                                ck_forged.cache_regime = cli.smoke ? "smoke_unwarmed" : "warm_cache";
                                emit_axis7_integrity(
                                    out, ck_forged, "vtc_forged_digest_reject", "0x1", "[0]", 1U, 0U, 1U, true,
                                    "LYNX_INTEGRITY_FAILURE", "LYNX_INTEGRITY_FAILURE", log_b, phys_b, 1U,
                                    0ULL, rej_ns, 0ULL, 0ULL, mut_pay, mut_rep, 0U, 0U);
                            }
                        } else {
                            // ARENA-PROMOTE challengers: clean verify_stripe + digest on advancing cold slot,
                            // and honest k-data-shard auth_digest_forged_reject labeled warm_cache on single scratch!
                            const uint32_t vps = ring_cursor++ % np;
                            std::vector<lynx_ro_t> ro_data(plan->k);
                            for (uint32_t i = 0U; i < n; ++i) all_ptrs[i] = ref_shards[static_cast<size_t>(vps) * n + i].data();
                            for (uint32_t i = 0U; i < plan->k; ++i) ro_data[i] = lynx_ro_t{ref_shards[static_cast<size_t>(vps) * n + i].data(), static_cast<size_t>(s_eff)};
                            sauth.expected_digest = stripe_digests[vps];
                            alloc_audit_begin();
                            const uint64_t h0 = steady_now_ns();
                            const LynxResult vr = lrc_verify(plan.get(), kt, all_ptrs.data(),
                                                             static_cast<size_t>(s_eff), ws.data(), ver_ws_b);
                            const LynxResult sr = lynx_internal::integrity::verify_stripe_digest(
                                plan->wire_hash, &sauth, ro_data.data(), plan->k, static_cast<size_t>(s_eff));
                            const uint64_t v_ns = steady_now_ns() - h0;
                            const AllocWindowCounts wc_v = alloc_audit_end();
                            if (vr != LYNX_SUCCESS || sr != LYNX_SUCCESS || !check_zero_alloc(out, "lrc_auth_verify", wc_v)) {
                                std::fprintf(stderr, "[bench_adapter_lynx] lrc challenger clean auth verify FAILED %s\n", sp.variant_name);
                                return false;
                            }
                            emit_axis7_integrity(
                                out, ck, "auth_stripe_verify", "0x0", "[]", 0U, 0U, 0U, true,
                                "LYNX_SUCCESS", "LYNX_SUCCESS", log_b, phys_b, 0U,
                                0ULL, 0ULL, v_ns, 0ULL, 0ULL, 0ULL, 0U, 0U);

                            // Negative forged-digest verify_stripe_digest rejection (honest k-shard footprint & warm_cache label!).
                            std::vector<AlignedBuffer> rw_copy(plan->k);
                            std::vector<AlignedBuffer> orig_snap(plan->k);
                            std::vector<lynx_ro_t> rw_ro(plan->k);
                            for (uint32_t i = 0U; i < plan->k; ++i) {
                                if (!rw_copy[i].allocate(static_cast<size_t>(s_eff), 64U) ||
                                    !orig_snap[i].allocate(static_cast<size_t>(s_eff), 64U)) return false;
                                std::memcpy(rw_copy[i].data(), ref_shards[i].data(), static_cast<size_t>(s_eff));
                                std::memcpy(orig_snap[i].data(), ref_shards[i].data(), static_cast<size_t>(s_eff));
                                rw_ro[i] = lynx_ro_t{rw_copy[i].data(), static_cast<size_t>(s_eff)};
                            }
                            sauth.expected_digest = stripe_digests[0];
                            lynx_integrity_t bad_auth = sauth;
                            bad_auth.expected_digest.bytes[0] ^= 0x01U;
                            alloc_audit_begin();
                            const uint64_t f0 = steady_now_ns();
                            const LynxResult br = lynx_internal::integrity::verify_stripe_digest(
                                plan->wire_hash, &bad_auth, rw_ro.data(), plan->k, static_cast<size_t>(s_eff));
                            const uint64_t rej_ns = steady_now_ns() - f0;
                            const AllocWindowCounts wc_f = alloc_audit_end();
                            const uint64_t mut_pay = count_mutated_bytes_all(rw_copy, orig_snap, plan->k, static_cast<size_t>(s_eff));
                            if (br != LYNX_INTEGRITY_FAILURE || mut_pay != 0ULL ||
                                !check_zero_alloc(out, "lrc_auth_verify_forged", wc_f)) {
                                std::fprintf(stderr, "[bench_adapter_lynx] lrc challenger forged verify FAILED %s rc=%d\n",
                                             sp.variant_name, static_cast<int>(br));
                                return false;
                            }
                            const uint64_t k_log_b = static_cast<uint64_t>(plan->k) * s_eff;
                            const uint64_t k_phys_b = aligned_4k_stripe_phys_bytes(plan->k, s_eff);
                            if (!cp.has_dedicated_warm_pass) {
                                CommonKey ck_forged = ck;
                                ck_forged.cache_regime = cli.smoke ? "smoke_unwarmed" : "warm_cache";
                                emit_axis7_integrity(
                                    out, ck_forged, "auth_digest_forged_reject", "0x0", "[]", 0U, 0U, 0U, true,
                                    "LYNX_INTEGRITY_FAILURE", "LYNX_INTEGRITY_FAILURE", k_log_b, k_phys_b, 1U,
                                    0ULL, 0ULL, rej_ns, 0ULL, mut_pay, 0ULL, 0U, 0U, plan->k);
                            }
                        }
                    }
                    any_supported_tier_passed = true;
                    ++out.isa_runs_passed;
                }
            }
        }
        if (any_supported_tier_passed) {
            ++out.contenders_passed;
        }
        std::printf("[bench_adapter_lynx] [LRC]    %-26s geom=%-8s S=%7llu alpha=%u lut=%zu B isas=%zu %s\n",
                    sp.variant_name, sp.geom, static_cast<unsigned long long>(last_s_eff),
                    plan->alpha, static_cast<size_t>(extra_table_logical), isas.size(),
                    any_supported_tier_passed ? "PASS" : "UNSUPPORTED_ONLY");
    }
    return true;
}
#endif // LYNX_BENCH_HAS_LRC_ARENA

} // namespace

int main(int argc, char** argv) {
    CliArgs cli;
    if (!parse_cli(argc, argv, cli)) {
        return 2;
    }

    const std::vector<int> allowed = discover_allowed_cpus();
    const int cpu = (cli.pin_cpu >= 0) ? cli.pin_cpu : allowed[0];
    if (!pin_thread_to_cpu(cpu)) {
        std::fprintf(stderr, "[bench_adapter_lynx] Failed to pin thread to CPU %d\n", cpu);
        return 2;
    }

    if (lynx_abi_version() != LYNX_ABI_VERSION) {
        std::fprintf(stderr, "[bench_adapter_lynx] ABI mismatch: got %u expected %u\n",
                     lynx_abi_version(), LYNX_ABI_VERSION);
        return 2;
    }

    ArenaOutputs out;
    out.llc_bytes = discover_llc_bytes();
    out.alloc_ctrl = run_alloc_positive_control();
#if defined(LYNX_BENCH_WRAP_ALLOC) && (LYNX_BENCH_WRAP_ALLOC == 1) && defined(__linux__)
    if (!out.alloc_ctrl.hooks_compiled) {
        std::fprintf(stderr,
                     "[bench_adapter_lynx] LYNX_BENCH_WRAP_ALLOC=1 required 23-symbol hooks_compiled=true, got false\n");
        return 2;
    }
#endif
    if (out.alloc_ctrl.hooks_compiled &&
        (out.alloc_ctrl.total_count != 3ULL ||
         out.alloc_ctrl.malloc_count != 1ULL ||
         out.alloc_ctrl.aligned_alloc_count != 1ULL ||
         out.alloc_ctrl.aligned_new_count != 1ULL)) {
        std::fprintf(stderr,
                     "[bench_adapter_lynx] 23-symbol alloc positive-control FAILED: total=%llu "
                     "(malloc=%llu aligned_alloc=%llu aligned_new=%llu; expected exact 1/1/1 = 3)\n",
                     static_cast<unsigned long long>(out.alloc_ctrl.total_count),
                     static_cast<unsigned long long>(out.alloc_ctrl.malloc_count),
                     static_cast<unsigned long long>(out.alloc_ctrl.aligned_alloc_count),
                     static_cast<unsigned long long>(out.alloc_ctrl.aligned_new_count));
        return 2;
    }

    if (!out.w1.open(cli.out_axis1, axis1_header(), false) ||
        !out.w2.open(cli.out_axis2, axis2_header(), false) ||
        !out.w4.open(cli.out_axis4, axis4_header(), false) ||
        !out.w5.open(cli.out_axis5, axis5_header(), false) ||
        !out.w7.open(cli.out_axis7, axis7_header(), false)) {
        std::fprintf(stderr, "[bench_adapter_lynx] Failed to open CSV outputs\n");
        return 2;
    }

    const std::vector<LynxCpuIsa> host_isas = discover_supported_host_isas();

    if (cli.fam_clay) {
#if defined(LYNX_BENCH_HAS_CLAY_ENGINE) && LYNX_BENCH_HAS_CLAY_ENGINE
        if (!run_family_clay(cli, host_isas, out)) {
            return 2;
        }
#else
        std::fprintf(stderr, "[bench_adapter_lynx] Requested family 'clay' not compiled in\n");
        return 2;
#endif
    }

    if (cli.fam_cyclic) {
#if defined(LYNX_BENCH_HAS_CYCLIC_ENGINE) && LYNX_BENCH_HAS_CYCLIC_ENGINE
        if (!run_family_cyclic(cli, host_isas, out)) {
            return 2;
        }
#else
        std::fprintf(stderr, "[bench_adapter_lynx] Requested family 'cyclic' not compiled in\n");
        return 2;
#endif
    }

    if (cli.fam_lrc) {
#if defined(LYNX_BENCH_HAS_LRC_ARENA) && LYNX_BENCH_HAS_LRC_ARENA
        if (!run_family_lrc(cli, host_isas, out)) {
            return 2;
        }
#else
        std::fprintf(stderr, "[bench_adapter_lynx] Requested family 'lrc' not compiled in\n");
        return 2;
#endif
    }

    // Verify public C11 ABI describe + wire roundtrip under zero-alloc audit.
    {
        lynx_config_t cfg{};
        cfg.struct_size = sizeof(cfg);
        cfg.family = LYNX_CODE_CLAY;
        cfg.profile = LYNX_PROFILE_CLAY_STANDARD;
        cfg.layout = LYNX_LAYOUT_HELPER_MINIMAX;
        cfg.k = 10U;
        cfg.r = 4U;
        cfg.shard_bytes = 262144ULL;
        lynx_info_t info{};
        info.struct_size = sizeof(info);
        lynx_wire_header_t hdr{};
        lynx_wire_descriptor_t repacked{};
        alloc_audit_begin();
        const LynxResult dr = lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info);
        const LynxResult ur = (dr == LYNX_SUCCESS) ? lynx_wire_unpack(&info.wire, &hdr) : dr;
        const LynxResult pr = (ur == LYNX_SUCCESS) ? lynx_wire_pack(&hdr, &repacked) : ur;
        const AllocWindowCounts wc_abi = alloc_audit_end();
        if (dr != LYNX_SUCCESS || ur != LYNX_SUCCESS || pr != LYNX_SUCCESS ||
            std::memcmp(info.wire.bytes, repacked.bytes, LYNX_WIRE_DESCRIPTOR_BYTES) != 0 ||
            !check_zero_alloc(out, "c11_abi_wire", wc_abi)) {
            std::fprintf(stderr, "[bench_adapter_lynx] C11 ABI describe/wire verification FAILED\n");
            return 2;
        }
    }

    if (!out.w1.close_checked() || !out.w2.close_checked() || !out.w4.close_checked() ||
        !out.w5.close_checked() || !out.w7.close_checked()) {
        std::fprintf(stderr, "[bench_adapter_lynx] CSV write/flush/close FAILED\n");
        return 2;
    }

    if (out.alloc_ctrl.hooks_compiled) {
        std::printf(
            "[bench_adapter_lynx] PASS contenders=%u isa_runs=%u alloc_wrap=1 alloc_control=%llu hot_alloc=%llu hot_vm=%llu\n",
            out.contenders_passed,
            out.isa_runs_passed,
            static_cast<unsigned long long>(out.alloc_ctrl.total_count),
            static_cast<unsigned long long>(out.total_hot_allocs),
            static_cast<unsigned long long>(out.total_hot_vms));
    } else {
        std::printf(
            "[bench_adapter_lynx] PASS contenders=%u isa_runs=%u alloc_wrap=0 alloc_control=NA hot_alloc=NA hot_vm=NA\n",
            out.contenders_passed,
            out.isa_runs_passed);
    }
    return 0;
}
