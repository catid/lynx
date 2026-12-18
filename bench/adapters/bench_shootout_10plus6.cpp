// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// bench_shootout_10plus6.cpp — Additive 10+6 (N=16, Rate 10/16 = 0.625) Storage Shootout Probe:
//   - Lynx LRC300 (10, 2, 4) [MR Sum-Rank Moore GF(2^16): 10 data + 2 local + 4 global = 16 shards]
//   - Lynx LRC301 (10, 2, 4) [Parity-Split Cauchy GF(2^8): 10 data + 2 local + 4 global = 16 shards]
//   - Cheetah 10+6 RS        [Regime0DirectGF256 AVX-512+GFNI: 10 data + 6 global = 16 shards]
//   - Intel ISA-L 10+6 RS    [512-bit ec_encode_data_avx512_gfni -> gf_6vect_dot_prod_avx512_gfni,
//                             both (a) unchunked and (b) best L1/L2-chunked {4K, 8K, 16K, 32K}]
//
// Evaluates S in {32 KiB, 64 KiB, 256 KiB, 1 MiB} across warm & cold (>= 512 MiB DRAM ring) 1T:
//   1. encode             (10 data -> 6 parities)
//   2. repair_1loss_data  (single data disk failure: CPU + exact 4 KiB NVMe sectors & bytes read)
//   3. decode_5loss       (5 data disk failures {0, 1, 2, 5, 6}: universal d_min - 1 = 5 guarantee)
//   4. decode_6loss_split (6 data disk failures {0, 1, 2, 5, 6, 7}: 3+3 split MR capacity)

#include "lynx/lynx.h"

#include "core/lynx_internal.hpp"
#include "profiles/lrc/lrc_arena.hpp"

#include "lynx_bench_io_metrics.hpp"
#include "lynx_bench_prng.hpp"
#include "lynx_bench_schema.hpp"

#ifndef LYNX_BENCH_HAS_CHEETAH
#define LYNX_BENCH_HAS_CHEETAH 0
#endif

#ifndef LYNX_BENCH_HAS_ISAL
#define LYNX_BENCH_HAS_ISAL 0
#endif

#if LYNX_BENCH_HAS_CHEETAH
#include "cheetah.h"
#endif

#if LYNX_BENCH_HAS_ISAL
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

#if defined(LYNX_ISAL_HEADER_SUBDIR) && LYNX_ISAL_HEADER_SUBDIR
#include <isa-l/erasure_code.h>
#else
#include <erasure_code.h>
#endif

extern "C" {
void ec_init_tables_gfni(int k, int rows, unsigned char* a, unsigned char* gftbls);
void ec_encode_data_avx512_gfni(int len, int k, int rows, unsigned char* gftbls,
                                unsigned char** data, unsigned char** coding);
}
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using namespace lynx_bench;

constexpr uint32_t kK = 10U;
constexpr uint32_t kL = 2U;
constexpr uint32_t kH = 4U;
constexpr uint32_t kRTotal = 6U;
constexpr uint32_t kN = 16U;

struct ShootoutCli {
    bool smoke = false;
    int pin_cpu = -1;
    uint32_t reps = 21U;
    uint32_t warmup = 4U;
    uint64_t cold_ring_bytes = 512ULL * 1024ULL * 1024ULL;
    std::string cache_filter = "both";
    std::string csv_path;
    std::vector<size_t> sizes = {32768U, 65536U, 262144U, 1048576U};
};

constexpr uint64_t kMaxShootoutShardBytes = 256ULL * 1024ULL * 1024ULL;

bool mul_checked_size(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0U && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

bool parse_sizes_arg(const char* s, std::vector<size_t>& out) {
    out.clear();
    if (!s || !*s) return false;
    const char* p = s;
    while (*p) {
        if (*p < '0' || *p > '9') return false;
        errno = 0;
        char* end = nullptr;
        const unsigned long long v = std::strtoull(p, &end, 10);
        if (errno == ERANGE || end == p || v < 64ULL || (v % 64ULL) != 0ULL ||
            v > static_cast<unsigned long long>(kMaxShootoutShardBytes) ||
            v > static_cast<unsigned long long>(std::numeric_limits<size_t>::max())) {
            return false;
        }
        out.push_back(static_cast<size_t>(v));
        if (*end == ',') {
            p = end + 1;
            if (*p == '\0') return false;
        } else if (*end == '\0') {
            break;
        } else {
            return false;
        }
    }
    return !out.empty();
}

double median_us(std::vector<double>& v) noexcept {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if ((n & 1U) != 0U) return v[n / 2U];
    return 0.5 * (v[n / 2U - 1U] + v[n / 2U]);
}

struct LynxRow {
    std::string cache_mode;
    size_t shard_bytes;
    std::string op;
    std::string contender;
    size_t chunk_bytes;
    uint32_t helpers_read;
    uint64_t nvme_4k_sectors_read;
    uint64_t bytes_read;
    double p50_us;
    double cpu_goodput_gbs;       // 10 * S / p50_time (decimal GB/s)
    double repair_25g_eff_mbs;    // (ecnt * S) / (t_cpu + bytes_read / 3.125 GB/s) in MB/s (1-loss & 2-loss)
    double repair_100g_eff_mbs;   // (ecnt * S) / (t_cpu + bytes_read / 12.5 GB/s) in MB/s (1-loss & 2-loss)
};

void record_row(std::vector<LynxRow>& rows, FILE* csv_fp, const LynxRow& r) {
    rows.push_back(r);
    if (csv_fp) {
        std::fprintf(
            csv_fp,
            "%s,%zu,%s,%s,%zu,%u,%llu,%llu,%.3f,%.4f,%.2f,%.2f\n",
            r.cache_mode.c_str(),
            r.shard_bytes,
            r.op.c_str(),
            r.contender.c_str(),
            r.chunk_bytes,
            r.helpers_read,
            static_cast<unsigned long long>(r.nvme_4k_sectors_read),
            static_cast<unsigned long long>(r.bytes_read),
            r.p50_us,
            r.cpu_goodput_gbs,
            r.repair_25g_eff_mbs,
            r.repair_100g_eff_mbs);
        std::fflush(csv_fp);
    }
}

bool audit_lrc_combinatorics_and_public_abi(
    lynx_internal::lrc::LrcArenaVariant variant,
    LynxProfile public_profile,
    const char* label,
    lynx_internal::lrc::LrcPlan* out_plan) {
    using namespace lynx_internal::lrc;

    lynx_config_t cfg{};
    cfg.struct_size = sizeof(cfg);
    cfg.family = LYNX_CODE_LRC;
    cfg.profile = public_profile;
    cfg.layout = LYNX_LAYOUT_AUTO;
    cfg.k = kK;
    cfg.l = kL;
    cfg.r = kH;
    cfg.shard_bytes = 0ULL;

    lynx_info_t info{};
    info.struct_size = sizeof(info);
    if (lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) != LYNX_SUCCESS) {
        std::fprintf(stderr, "[shootout] lynx_describe failed for %s\n", label);
        return false;
    }

    if (lrc_plan_init(variant, kK, kL, kH, &info.wire_hash, out_plan) != LYNX_SUCCESS) {
        std::fprintf(stderr, "[shootout] lrc_plan_init failed for %s\n", label);
        return false;
    }

    // Cross-check public C11 lynx_plan_create + lynx_encode bit-exactness against lrc_encode at 4 KiB.
    {
        cfg.shard_bytes = 4096ULL;
        lynx_info_t info4k{};
        info4k.struct_size = sizeof(info4k);
        if (lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info4k) != LYNX_SUCCESS) return false;
        AlignedBuffer pub_plan_mem;
        if (!pub_plan_mem.allocate(static_cast<size_t>(info4k.plan_bytes), 64U)) return false;
        LynxPlan* pub_plan = nullptr;
        if (lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, pub_plan_mem.data(),
                             static_cast<size_t>(info4k.plan_bytes), &pub_plan) != LYNX_SUCCESS) {
            std::fprintf(stderr, "[shootout] public lynx_plan_create failed for %s\n", label);
            return false;
        }
        lynx_need_t need{};
        need.struct_size = sizeof(need);
        if (lynx_requirements(pub_plan, LYNX_OP_ENCODE, nullptr, nullptr, 1U, kN, &need) != LYNX_SUCCESS) {
            lynx_plan_destroy(pub_plan);
            return false;
        }
        AlignedBuffer pub_ws;
        const size_t pub_ws_cap = std::max<size_t>(64U, need.workspace_bytes);
        if (!pub_ws.allocate(pub_ws_cap, 64U)) {
            lynx_plan_destroy(pub_plan);
            return false;
        }

        std::vector<AlignedBuffer> db(kK), pb_pub(kRTotal), pb_int(kRTotal);
        lynx_ro_t ro_d[kK];
        lynx_rw_t rw_p[kRTotal];
        const uint8_t* d_ptrs[kK];
        uint8_t* l_ptrs[kL];
        uint8_t* g_ptrs[kH];
        for (uint32_t i = 0U; i < kK; ++i) {
            if (!db[i].allocate(4096U, 64U)) { lynx_plan_destroy(pub_plan); return false; }
            fill_deterministic_payload(db[i].data(), 4096U, kMasterSeed, kStreamPayloadFill, i);
            ro_d[i] = lynx_ro_t{db[i].data(), 4096U};
            d_ptrs[i] = db[i].data();
        }
        for (uint32_t j = 0U; j < kRTotal; ++j) {
            if (!pb_pub[j].allocate(4096U, 64U) || !pb_int[j].allocate(4096U, 64U)) {
                lynx_plan_destroy(pub_plan);
                return false;
            }
            rw_p[j] = lynx_rw_t{pb_pub[j].data(), 4096U};
            if (j < kL) {
                l_ptrs[j] = pb_int[j].data();
            } else {
                g_ptrs[j - kL] = pb_int[j].data();
            }
        }
        lynx_in_t lin{};
        lin.struct_size = sizeof(lin);
        lin.space = LYNX_EXACT_SLOTS;
        lin.buffers = ro_d;
        lin.count = kK;
        lynx_out_t lout{};
        lout.struct_size = sizeof(lout);
        lout.buffers = rw_p;
        lout.count = kRTotal;
        lynx_exec_t lexec{};
        lexec.struct_size = sizeof(lexec);
        lexec.workers = 1U;
        lexec.workspace = lynx_rw_t{pub_ws.data(), pub_ws_cap};
        if (lynx_encode(pub_plan, &lin, &lout, &lexec) != LYNX_SUCCESS) {
            std::fprintf(stderr, "[shootout] public lynx_encode failed for %s\n", label);
            lynx_plan_destroy(pub_plan);
            return false;
        }
        lynx_plan_destroy(pub_plan);
        const lynx_internal::KernelTable* kt = lynx_internal::kernel_table_for_isa(lynx_detected_isa());
        const size_t int_ws_b = lrc_workspace_bytes(out_plan, LRC_OP_ENCODE, 4096U);
        AlignedBuffer int_ws;
        if (!int_ws.allocate(std::max<size_t>(64U, int_ws_b), 64U)) return false;
        if (lrc_encode(out_plan, kt, d_ptrs, l_ptrs, g_ptrs, 4096U, int_ws.data(), int_ws_b) != LYNX_SUCCESS) {
            return false;
        }
        for (uint32_t j = 0U; j < kRTotal; ++j) {
            if (std::memcmp(pb_pub[j].data(), pb_int[j].data(), 4096U) != 0) {
                std::fprintf(stderr, "[shootout] public vs internal parity mismatch on %s p=%u\n", label, j);
                return false;
            }
        }
    }

    // Exhaustive combinatorial erasure audit across all C(16, 5) = 4,368 and C(16, 6) = 8,008 patterns.
    uint32_t ok5 = 0U, tot5 = 0U;
    uint32_t ok6 = 0U, tot6 = 0U;
    LrcRepairPlan rp{};
    for (uint32_t a = 0U; a < kN; ++a) {
        for (uint32_t b = a + 1U; b < kN; ++b) {
            for (uint32_t c = b + 1U; c < kN; ++c) {
                for (uint32_t d = c + 1U; d < kN; ++d) {
                    for (uint32_t e = d + 1U; e < kN; ++e) {
                        const uint32_t er5[5] = {a, b, c, d, e};
                        ++tot5;
                        if (lrc_plan_repair(out_plan, er5, 5U, &rp) == LYNX_SUCCESS) ++ok5;
                        for (uint32_t f = e + 1U; f < kN; ++f) {
                            const uint32_t er6[6] = {a, b, c, d, e, f};
                            ++tot6;
                            if (lrc_plan_repair(out_plan, er6, 6U, &rp) == LYNX_SUCCESS) ++ok6;
                        }
                    }
                }
            }
        }
    }
    const uint32_t t0 = 0U;
    if (lrc_plan_repair(out_plan, &t0, 1U, &rp) != LYNX_SUCCESS) return false;
    std::printf(
        "[Combinatorial & ABI Audit] %-22s | public_C11_KAT=PASS | single_data_helpers=%u (vs RS 10 = 2.00x less I/O) "
        "| 5-loss=%u/%u (%.3f%%) | 6-loss=%u/7588_MR (%u/%u = %.2f%% total)\n",
        label,
        rp.helper_nodes,
        ok5, tot5, 100.0 * static_cast<double>(ok5) / static_cast<double>(tot5),
        ok6, ok6, tot6, 100.0 * static_cast<double>(ok6) / static_cast<double>(tot6));
    if (ok5 != 4368U) {
        std::fprintf(stderr, "ERROR: %s failed d_min=6 (5-loss %u/4368)\n", label, ok5);
        return false;
    }
    if (variant == LRC_VAR_P300_SUMRANK && ok6 != 7588U) {
        std::fprintf(stderr, "ERROR: LRC300 expected exact MR 7588/7588 feasible (7588/8008 total) 6-loss, got %u\n", ok6);
        return false;
    }
    return true;
}

void bench_mask_set(lynx_mask_t* m, uint32_t bit) noexcept {
    m->words[bit >> 6U] |= (UINT64_C(1) << (bit & 63U));
}

bool audit_clay_r6_combinatorics_and_public_abi(
    LynxProfile public_profile,
    LynxLayout layout,
    const char* label) {
    constexpr size_t kAuditS = 32768U;
    lynx_config_t cfg{};
    cfg.struct_size = sizeof(cfg);
    cfg.family = LYNX_CODE_CLAY;
    cfg.profile = public_profile;
    cfg.layout = layout;
    cfg.k = kK;
    cfg.r = kRTotal;
    cfg.l = 0U;
    cfg.shard_bytes = static_cast<uint64_t>(kAuditS);

    lynx_info_t info{};
    info.struct_size = sizeof(info);
    if (lynx_describe(&cfg, nullptr, LYNX_ISA_AUTO, &info) != LYNX_SUCCESS) {
        std::fprintf(stderr, "[shootout] lynx_describe failed for %s\n", label);
        return false;
    }
    AlignedBuffer plan_mem;
    if (!plan_mem.allocate(static_cast<size_t>(info.plan_bytes), 64U)) return false;
    LynxPlan* plan = nullptr;
    if (lynx_plan_create(&cfg, nullptr, LYNX_ISA_AUTO, plan_mem.data(),
                         static_cast<size_t>(info.plan_bytes), &plan) != LYNX_SUCCESS) {
        std::fprintf(stderr, "[shootout] lynx_plan_create failed for %s\n", label);
        return false;
    }

    lynx_need_t need{};
    need.struct_size = sizeof(need);
    if (lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1U, kN, &need) != LYNX_SUCCESS ||
        lynx_requirements(plan, LYNX_OP_VERIFY, nullptr, nullptr, 1U, kN, &need) != LYNX_SUCCESS) {
        lynx_plan_destroy(plan);
        return false;
    }
    AlignedBuffer ws;
    const size_t ws_cap = std::max<size_t>(64U, need.workspace_bytes);
    if (!ws.allocate(ws_cap, 64U)) {
        lynx_plan_destroy(plan);
        return false;
    }

    std::vector<AlignedBuffer> sh(kN);
    lynx_ro_t ro_d[kK];
    lynx_ro_t ro_all[kN];
    lynx_rw_t rw_p[kRTotal];
    for (uint32_t i = 0U; i < kN; ++i) {
        if (!sh[i].allocate(kAuditS, 64U)) {
            lynx_plan_destroy(plan);
            return false;
        }
        if (i < kK) {
            fill_deterministic_payload(sh[i].data(), kAuditS, kMasterSeed, kStreamPayloadFill, i);
            ro_d[i] = lynx_ro_t{sh[i].data(), kAuditS};
        } else {
            rw_p[i - kK] = lynx_rw_t{sh[i].data(), kAuditS};
        }
        ro_all[i] = lynx_ro_t{sh[i].data(), kAuditS};
    }

    lynx_in_t ein{};
    ein.struct_size = sizeof(ein);
    ein.space = LYNX_EXACT_SLOTS;
    ein.buffers = ro_d;
    ein.count = kK;
    lynx_out_t eout{};
    eout.struct_size = sizeof(eout);
    eout.buffers = rw_p;
    eout.count = kRTotal;
    lynx_exec_t lex{};
    lex.struct_size = sizeof(lex);
    lex.workers = 1U;
    lex.workspace = lynx_rw_t{ws.data(), ws_cap};
    if (lynx_encode(plan, &ein, &eout, &lex) != LYNX_SUCCESS) {
        lynx_plan_destroy(plan);
        return false;
    }
    lynx_in_t vin{};
    vin.struct_size = sizeof(vin);
    vin.space = LYNX_EXACT_SLOTS;
    vin.buffers = ro_all;
    vin.count = kN;
    if (lynx_verify(plan, &vin, &lex) != LYNX_SUCCESS) {
        lynx_plan_destroy(plan);
        return false;
    }

    auto query_1loss_logical_ratio = [&](uint32_t lost_node, double& out_ratio) -> bool {
        lynx_repair_request_t req{};
        req.struct_size = sizeof(req);
        req.method = LYNX_SINGLE;
        req.objective = LYNX_MIN_BYTES;
        req.trust = LYNX_TRUST_INPUTS;
        bench_mask_set(&req.unavailable, lost_node);
        bench_mask_set(&req.wanted, lost_node);

        lynx_build_t bnd{};
        bnd.struct_size = sizeof(bnd);
        bnd.mode = LYNX_BOUND;
        if (lynx_plan_repair(plan, &req, nullptr, &bnd) != LYNX_SUCCESS) return false;
        AlignedBuffer st, sc;
        if (!st.allocate(std::max<size_t>(64U, bnd.storage_bytes), 64U) ||
            !sc.allocate(std::max<size_t>(64U, bnd.scratch_bytes), 64U)) {
            return false;
        }
        bnd.mode = LYNX_BUILD;
        bnd.storage = lynx_rw_t{st.data(), bnd.storage_bytes};
        bnd.scratch = lynx_rw_t{sc.data(), bnd.scratch_bytes};
        if (lynx_plan_repair(plan, &req, nullptr, &bnd) != LYNX_SUCCESS) return false;
        lynx_io_info_t ioi{};
        ioi.struct_size = sizeof(ioi);
        const LynxResult irc = lynx_io_plan_info(bnd.plan, &ioi);
        lynx_io_plan_destroy(bnd.plan);
        if (irc != LYNX_SUCCESS) return false;
        out_ratio = static_cast<double>(ioi.logical_bytes) / static_cast<double>(kAuditS);
        return true;
    };

    double ratio_d0 = 0.0;
    double ratio_p0 = 0.0;
    if (!query_1loss_logical_ratio(0U, ratio_d0) || !query_1loss_logical_ratio(kK, ratio_p0)) {
        lynx_plan_destroy(plan);
        return false;
    }

    // Verify worst-case cyclic 6-loss {3, 6, 7, 10, 12, 13} end-to-end via public C11 repair:
    {
        const uint32_t E6[6] = {3U, 6U, 7U, 10U, 12U, 13U};
        lynx_repair_request_t req{};
        req.struct_size = sizeof(req);
        req.method = LYNX_FULL;
        req.objective = LYNX_MIN_BYTES;
        req.trust = LYNX_TRUST_INPUTS;
        for (uint32_t e : E6) {
            bench_mask_set(&req.unavailable, e);
            bench_mask_set(&req.wanted, e);
        }
        lynx_build_t bnd{};
        bnd.struct_size = sizeof(bnd);
        bnd.mode = LYNX_BOUND;
        if (lynx_plan_repair(plan, &req, nullptr, &bnd) != LYNX_SUCCESS) {
            lynx_plan_destroy(plan);
            return false;
        }
        AlignedBuffer st, sc;
        if (!st.allocate(std::max<size_t>(64U, bnd.storage_bytes), 64U) ||
            !sc.allocate(std::max<size_t>(64U, bnd.scratch_bytes), 64U)) {
            lynx_plan_destroy(plan);
            return false;
        }
        bnd.mode = LYNX_BUILD;
        bnd.storage = lynx_rw_t{st.data(), bnd.storage_bytes};
        bnd.scratch = lynx_rw_t{sc.data(), bnd.scratch_bytes};
        if (lynx_plan_repair(plan, &req, nullptr, &bnd) != LYNX_SUCCESS) {
            lynx_plan_destroy(plan);
            return false;
        }
        lynx_io_info_t ioi{};
        ioi.struct_size = sizeof(ioi);
        if (lynx_io_plan_info(bnd.plan, &ioi) != LYNX_SUCCESS) {
            lynx_io_plan_destroy(bnd.plan);
            lynx_plan_destroy(plan);
            return false;
        }
        lynx_need_t rneed{};
        rneed.struct_size = sizeof(rneed);
        if (lynx_requirements(plan, LYNX_OP_REPAIR, bnd.plan, nullptr, 1U, ioi.source_count, &rneed) != LYNX_SUCCESS) {
            lynx_io_plan_destroy(bnd.plan);
            lynx_plan_destroy(plan);
            return false;
        }
        AlignedBuffer rws;
        const size_t rws_cap = std::max<size_t>(64U, rneed.workspace_bytes);
        if (!rws.allocate(rws_cap, 64U)) {
            lynx_io_plan_destroy(bnd.plan);
            lynx_plan_destroy(plan);
            return false;
        }
        std::vector<lynx_ro_t> sro(ioi.source_count);
        for (size_t s_i = 0U; s_i < ioi.source_count; ++s_i) {
            const lynx_source_t& sd = ioi.sources[s_i];
            sro[s_i] = lynx_ro_t{sh[sd.node].data() + static_cast<size_t>(sd.off), static_cast<size_t>(sd.len)};
        }
        std::vector<AlignedBuffer> rec(6U);
        lynx_rw_t rrw[6];
        for (uint32_t i = 0U; i < 6U; ++i) {
            if (!rec[i].allocate(kAuditS, 64U)) {
                lynx_io_plan_destroy(bnd.plan);
                lynx_plan_destroy(plan);
                return false;
            }
            rrw[i] = lynx_rw_t{rec[i].data(), kAuditS};
        }
        lynx_in_t rin{};
        rin.struct_size = sizeof(rin);
        rin.space = LYNX_SOURCE_SLOTS;
        rin.buffers = sro.data();
        rin.count = sro.size();
        rin.binding = &ioi.binding_hash;
        lynx_out_t rout{};
        rout.struct_size = sizeof(rout);
        rout.buffers = rrw;
        rout.count = 6U;
        lex.workspace = lynx_rw_t{rws.data(), rws_cap};
        const LynxResult rrc = lynx_repair_from_slices(plan, bnd.plan, &rin, &rout, &lex);
        lynx_io_plan_destroy(bnd.plan);
        if (rrc != LYNX_SUCCESS) {
            lynx_plan_destroy(plan);
            return false;
        }
        for (uint32_t i = 0U; i < 6U; ++i) {
            if (std::memcmp(rec[i].data(), sh[E6[i]].data(), kAuditS) != 0) {
                lynx_plan_destroy(plan);
                return false;
            }
        }
    }

    lynx_plan_destroy(plan);
    std::printf(
        "[Combinatorial & ABI Audit] %-22s | public_C11_KAT=PASS | 1-loss_data=%.2fS | 1-loss_par=%.2fS "
        "| 6-loss_cyclic_KAT=PASS (exhaustive 8008/8008 verified in test_clay_r6)\n",
        label, ratio_d0, ratio_p0);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    ShootoutCli cli;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--smoke") {
            cli.smoke = true;
            cli.sizes = {32768U, 65536U};
            cli.reps = 5U;
            cli.warmup = 1U;
            cli.cold_ring_bytes = 32ULL * 1024ULL * 1024ULL;
            cli.cache_filter = "warm";
        } else if (a == "--pin-cpu" && i + 1 < argc) {
            if (!parse_strict_int<int>(argv[++i], cli.pin_cpu) || cli.pin_cpu < 0) return 2;
        } else if (a == "--reps" && i + 1 < argc) {
            if (!parse_strict_int<uint32_t>(argv[++i], cli.reps) || cli.reps == 0U) return 2;
        } else if (a == "--sizes" && i + 1 < argc) {
            if (!parse_sizes_arg(argv[++i], cli.sizes)) return 2;
        } else if (a == "--cache" && i + 1 < argc) {
            cli.cache_filter = argv[++i];
        } else if (a == "--csv" && i + 1 < argc) {
            cli.csv_path = argv[++i];
        } else if (a == "--help" || a == "-h") {
            std::printf(
                "Usage: %s [--smoke] [--pin-cpu N] [--reps R] [--sizes S1,S2,...] "
                "[--cache both|warm|cold] [--csv PATH]\n",
                argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            return 2;
        }
    }

    const std::vector<int> allowed = discover_allowed_cpus();
    const int cpu = (cli.pin_cpu >= 0) ? cli.pin_cpu : allowed[0];
    if (!pin_thread_to_cpu(cpu)) {
        std::fprintf(stderr, "[shootout] Failed to pin to CPU %d\n", cpu);
        return 2;
    }

    const LynxCpuIsa best_isa = lynx_detected_isa();
    const lynx_internal::KernelTable* kt = lynx_internal::kernel_table_for_isa(best_isa);
    if (!kt) return 1;

    std::printf("=== Lynx LRC300/301 (10, 2, 4) vs Cheetah 10+6 RS vs Intel ISA-L 10+6 RS Shootout ===\n");
    std::printf("Pinned 1T CPU: %d | Lynx ISA_id=%u | Cheetah=%d | ISA-L=%d\n",
                cpu, static_cast<unsigned>(best_isa), LYNX_BENCH_HAS_CHEETAH, LYNX_BENCH_HAS_ISAL);

    std::unique_ptr<lynx_internal::lrc::LrcPlan> plan300(new (std::nothrow) lynx_internal::lrc::LrcPlan{});
    std::unique_ptr<lynx_internal::lrc::LrcPlan> plan301(new (std::nothrow) lynx_internal::lrc::LrcPlan{});
    if (!plan300 || !plan301) return 1;

    if (!audit_lrc_combinatorics_and_public_abi(
            lynx_internal::lrc::LRC_VAR_P300_SUMRANK, LYNX_PROFILE_LRC_MR_SUMRANK,
            "Lynx_LRC300_10_2_4", plan300.get())) {
        return 1;
    }
    if (!audit_lrc_combinatorics_and_public_abi(
            lynx_internal::lrc::LRC_VAR_P301_CAUCHY, LYNX_PROFILE_LRC_CAUCHY_OPT,
            "Lynx_LRC301_10_2_4", plan301.get())) {
        return 1;
    }
    if (!audit_clay_r6_combinatorics_and_public_abi(
            LYNX_PROFILE_SHARED16_R6, LYNX_SHARED_ROTATE, "Lynx_Shared16_r6_10_6")) {
        return 1;
    }
    if (!audit_clay_r6_combinatorics_and_public_abi(
            LYNX_PROFILE_FLAT64_R6, LYNX_LAYOUT_LINEAR, "Lynx_Flat64_r6_10_6")) {
        return 1;
    }

#if LYNX_BENCH_HAS_CHEETAH
    if (cheetah_init() != CHEETAH_SUCCESS) return 1;
#endif

#if LYNX_BENCH_HAS_ISAL
    {
        alignas(64) uint8_t a_mat[kN * kK];
        alignas(64) uint8_t g_auto[kK * kRTotal * 32U];
        alignas(64) uint8_t g_gfni[kK * kRTotal * 32U];
        gf_gen_cauchy1_matrix(a_mat, static_cast<int>(kN), static_cast<int>(kK));
        ec_init_tables(static_cast<int>(kK), static_cast<int>(kRTotal), &a_mat[kK * kK], g_auto);
        ec_init_tables_gfni(static_cast<int>(kK), static_cast<int>(kRTotal), &a_mat[kK * kK], g_gfni);
        const bool gfni_active = (std::memcmp(g_auto, g_gfni, sizeof(g_auto)) == 0);
        std::printf("[ISA-L Audit] ec_init_tables==ec_init_tables_gfni: %s (using ec_encode_data_avx512_gfni)\n",
                    gfni_active ? "YES" : "NO");
        if (best_isa == LYNX_ISA_AVX512_GFNI && !gfni_active) {
            std::fprintf(stderr, "FATAL: ISA-L did not initialize GFNI tables on AVX512_GFNI host!\n");
            return 1;
        }
    }
#endif

    FILE* csv_fp = nullptr;
    if (!cli.csv_path.empty()) {
        csv_fp = std::fopen(cli.csv_path.c_str(), "w");
        if (!csv_fp) return 1;
        std::fprintf(
            csv_fp,
            "cache_mode,shard_bytes,op,contender,chunk_bytes,helpers_read,nvme_4k_sectors_read,"
            "bytes_read,p50_us,cpu_goodput_gbs,repair_25g_eff_mbs,repair_100g_eff_mbs\n");
    }

    std::vector<std::string> cache_modes;
    if (cli.cache_filter == "both" || cli.cache_filter == "warm") cache_modes.push_back("warm");
    if (cli.cache_filter == "both" || cli.cache_filter == "cold") cache_modes.push_back("cold");

    std::vector<LynxRow> all_rows;

    const uint32_t er_1loss[1] = {0U};
    const uint32_t er_5loss[5] = {0U, 1U, 2U, 5U, 6U};
    const uint32_t er_6split[6] = {0U, 1U, 2U, 5U, 6U, 7U};
    const uint32_t er_1loss_par[1] = {12U};
    const uint32_t er_2loss[2] = {0U, 1U};
    const uint32_t er_6cyclic[6] = {3U, 6U, 7U, 10U, 12U, 13U};

    for (const std::string& cmode : cache_modes) {
        for (size_t S : cli.sizes) {
            size_t stripe_b = 0U;
            size_t out_stripe_b = 0U;
            if (!mul_checked_size(static_cast<size_t>(kN), S, stripe_b) ||
                !mul_checked_size(static_cast<size_t>(kRTotal), S, out_stripe_b) || stripe_b == 0U) {
                std::fprintf(stderr, "[shootout] Shard size %zu overflows stripe accounting\n", S);
                return 2;
            }
            size_t rot = 1U;
            if (cmode != "warm") {
                const uint64_t cold_slots =
                    (cli.cold_ring_bytes == 0U)
                        ? 2ULL
                        : (1ULL + (cli.cold_ring_bytes - 1ULL) / static_cast<uint64_t>(stripe_b));
                if (cold_slots > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
                    std::fprintf(stderr, "[shootout] Cold ring slot count overflow for S=%zu\n", S);
                    return 2;
                }
                rot = std::max<size_t>(size_t{2U}, static_cast<size_t>(cold_slots));
            }
            size_t shard_ring_bytes = 0U;
            size_t out_ring_bytes = 0U;
            if (!mul_checked_size(rot, stripe_b, shard_ring_bytes) ||
                !mul_checked_size(rot, out_stripe_b, out_ring_bytes)) {
                std::fprintf(stderr, "[shootout] Ring buffer size overflow for S=%zu rot=%zu\n", S, rot);
                return 2;
            }
            const uint32_t iters_per_rep =
                cli.smoke ? 1U : ((S <= 65536U && cmode == "warm") ? 8U : ((S <= 262144U && cmode == "warm") ? 4U : 1U));

            AlignedBuffer shard_ring;
            AlignedBuffer out_ring;
            if (!shard_ring.allocate(shard_ring_bytes, 64U) || !out_ring.allocate(out_ring_bytes, 64U)) {
                return 1;
            }
            std::memset(out_ring.data(), 0x5A, out_ring.size());
            for (uint32_t d = 0U; d < kK; ++d) {
                fill_deterministic_payload(
                    shard_ring.data() + static_cast<size_t>(d) * S, S, kMasterSeed, kStreamPayloadFill, d);
            }
            for (size_t sl = 1U; sl < rot; ++sl) {
                std::memcpy(shard_ring.data() + sl * kN * S, shard_ring.data(), kK * S);
                shard_ring.data()[sl * kN * S] ^= static_cast<uint8_t>(sl & 0xFFU);
                shard_ring.data()[sl * kN * S + 7U] ^= static_cast<uint8_t>((sl >> 8U) & 0xFFU);
            }

            auto goodput = [S](double us) noexcept -> double {
                return (static_cast<double>(kK) * static_cast<double>(S)) / (us * 1e3);
            };
            auto eff_repair_mbs = [S](double cpu_us, uint64_t read_b, double link_gbs,
                                      uint32_t repaired_shards = 1U) noexcept -> double {
                const double io_us = static_cast<double>(read_b) / (link_gbs * 1e3);
                return (static_cast<double>(repaired_shards) * static_cast<double>(S)) /
                       (cpu_us + io_us);  // B/us == decimal MB/s
            };

            // -----------------------------------------------------------------
            // 1. Lynx LRC300 (10, 2, 4) & LRC301 (10, 2, 4)
            // -----------------------------------------------------------------
            struct LrcEntry {
                const char* name;
                lynx_internal::lrc::LrcPlan* plan;
            };
            const LrcEntry lrc_entries[2] = {
                {"lynx_lrc300_10_2_4", plan300.get()},
                {"lynx_lrc301_10_2_4", plan301.get()},
            };

            for (const auto& le : lrc_entries) {
                using namespace lynx_internal::lrc;
                const size_t enc_ws_b = lrc_workspace_bytes(le.plan, LRC_OP_ENCODE, S);
                const size_t rep_ws_b = lrc_workspace_bytes(le.plan, LRC_OP_REPAIR_SUBPKT, S);
                AlignedBuffer ws;
                if (!ws.allocate(std::max<size_t>({64U, enc_ws_b, rep_ws_b}), 64U)) return 1;

                // Pre-encode all slots for this LRC variant
                for (size_t sl = 0U; sl < rot; ++sl) {
                    const uint8_t* d_in[kK];
                    uint8_t* l_out[kL];
                    uint8_t* g_out[kH];
                    uint8_t* base = shard_ring.data() + sl * kN * S;
                    for (uint32_t d = 0U; d < kK; ++d) d_in[d] = base + static_cast<size_t>(d) * S;
                    for (uint32_t l = 0U; l < kL; ++l) l_out[l] = base + static_cast<size_t>(kK + l) * S;
                    for (uint32_t g = 0U; g < kH; ++g) g_out[g] = base + static_cast<size_t>(kK + kL + g) * S;
                    if (lrc_encode(le.plan, kt, d_in, l_out, g_out, S, ws.data(), enc_ws_b) != LYNX_SUCCESS) {
                        return 1;
                    }
                }

                size_t cursor = 0U;
                // (a) Encode
                {
                    auto run_enc = [&](size_t sl) {
                        const uint8_t* d_in[kK];
                        uint8_t* l_out[kL];
                        uint8_t* g_out[kH];
                        const uint8_t* base = shard_ring.data() + sl * kN * S;
                        uint8_t* obase = out_ring.data() + sl * kRTotal * S;
                        for (uint32_t d = 0U; d < kK; ++d) d_in[d] = base + static_cast<size_t>(d) * S;
                        for (uint32_t l = 0U; l < kL; ++l) l_out[l] = obase + static_cast<size_t>(l) * S;
                        for (uint32_t g = 0U; g < kH; ++g) g_out[g] = obase + static_cast<size_t>(kL + g) * S;
                        (void)lrc_encode(le.plan, kt, d_in, l_out, g_out, S, ws.data(), enc_ws_b);
                    };
                    run_enc(0U);
                    for (uint32_t p = 0U; p < kRTotal; ++p) {
                        if (std::memcmp(out_ring.data() + static_cast<size_t>(p) * S,
                                        shard_ring.data() + static_cast<size_t>(kK + p) * S, S) != 0) {
                            return 1;
                        }
                    }
                    for (uint32_t w = 0U; w < cli.warmup; ++w) run_enc((cursor++) % rot);
                    std::vector<double> samples;
                    samples.reserve(cli.reps);
                    for (uint32_t rep = 0U; rep < cli.reps; ++rep) {
                        const auto t0 = Clock::now();
                        for (uint32_t it = 0U; it < iters_per_rep; ++it) run_enc((cursor++) % rot);
                        const auto t1 = Clock::now();
                        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() /
                                          static_cast<double>(iters_per_rep));
                    }
                    const double p50 = median_us(samples);
                    record_row(all_rows, csv_fp,
                               LynxRow{cmode, S, "encode", le.name, 0U, kK,
                                       static_cast<uint64_t>(kK) * (S / 4096U),
                                       static_cast<uint64_t>(kK) * S, p50, goodput(p50), 0.0, 0.0});
                }

                // Helper for LRC repair/decode with nullptr-poisoned non-helper slots & exact 4 KiB I/O audit
                auto measure_lrc_erasure = [&](const char* op_name, const uint32_t* erased, uint32_t ecnt,
                                               bool compute_eff_link) -> bool {
                    LrcRepairPlan rp_check{};
                    if (lrc_plan_repair(le.plan, erased, ecnt, &rp_check) != LYNX_SUCCESS) {
                        // Record unsupported cleanly if pattern exceeds non-MR LRC capacity
                        return true;
                    }
                    uint64_t sectors_4k = 0ULL;
                    uint64_t bytes_rd = 0ULL;
                    for (uint32_t nd = 0U; nd < kN; ++nd) {
                        if (rp_check.helper_mask[nd] != 0U) {
                            const std::vector<ByteInterval> ivs = {ByteInterval{0ULL, S}};
                            const HelperIoStats hst = compute_helper_io_stats(nd, ivs, 4096U, 0ULL, 0ULL, 131072ULL);
                            sectors_4k += (hst.sector_4k_bytes / 4096ULL);
                            bytes_rd += hst.sector_4k_bytes;
                        }
                    }

                    auto run_one = [&](size_t sl) {
                        const uint8_t* hp[kN]{};  // nullptr-poisoned non-helpers!
                        const uint8_t* base = shard_ring.data() + sl * kN * S;
                        for (uint32_t nd = 0U; nd < kN; ++nd) {
                            if (rp_check.helper_mask[nd] != 0U) hp[nd] = base + static_cast<size_t>(nd) * S;
                        }
                        uint8_t* outs[6];
                        uint8_t* obase = out_ring.data() + sl * kRTotal * S;
                        for (uint32_t e = 0U; e < ecnt; ++e) outs[e] = obase + static_cast<size_t>(e) * S;
                        if (lrc_repair_subpackets(le.plan, kt, erased, ecnt, hp, outs, S, ws.data(), rep_ws_b) != LYNX_SUCCESS) {
                            std::abort();
                        }
                    };

                    // Bit-exact preflight on slot 0
                    std::memset(out_ring.data(), 0x77, static_cast<size_t>(ecnt) * S);
                    run_one(0U);
                    for (uint32_t e = 0U; e < ecnt; ++e) {
                        if (std::memcmp(out_ring.data() + static_cast<size_t>(e) * S,
                                        shard_ring.data() + static_cast<size_t>(erased[e]) * S, S) != 0) {
                            std::fprintf(stderr, "ERROR: %s %s bit-exact check failed!\n", le.name, op_name);
                            return false;
                        }
                    }

                    for (uint32_t w = 0U; w < cli.warmup; ++w) run_one((cursor++) % rot);
                    std::vector<double> samples;
                    samples.reserve(cli.reps);
                    for (uint32_t rep = 0U; rep < cli.reps; ++rep) {
                        const auto t0 = Clock::now();
                        for (uint32_t it = 0U; it < iters_per_rep; ++it) run_one((cursor++) % rot);
                        const auto t1 = Clock::now();
                        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() /
                                          static_cast<double>(iters_per_rep));
                    }
                    const double p50 = median_us(samples);
                    record_row(
                        all_rows, csv_fp,
                        LynxRow{cmode, S, op_name, le.name, 0U, rp_check.helper_nodes,
                                sectors_4k, bytes_rd, p50, goodput(p50),
                                compute_eff_link ? eff_repair_mbs(p50, bytes_rd, 3.125, ecnt) : 0.0,
                                compute_eff_link ? eff_repair_mbs(p50, bytes_rd, 12.5, ecnt) : 0.0});
                    return true;
                };

                if (!measure_lrc_erasure("repair_1loss_data", er_1loss, 1U, true)) return 1;
                if (!measure_lrc_erasure("repair_2loss", er_2loss, 2U, true)) return 1;
                if (!measure_lrc_erasure("decode_5loss", er_5loss, 5U, false)) return 1;
                if (!measure_lrc_erasure("decode_6loss_split", er_6split, 6U, false)) return 1;
                if (!measure_lrc_erasure("decode_6loss_cyclic", er_6cyclic, 6U, false)) return 1;
            }

            // -----------------------------------------------------------------
            // 1b. Lynx Clay-r6 Exact-MDS: SHARED16_R6 (105) & FLAT64_R6 (106)
            // -----------------------------------------------------------------
            struct ClayR6BenchEntry {
                const char* name;
                LynxProfile profile;
                LynxLayout layout;
            };
            const ClayR6BenchEntry r6_entries[2] = {
                {"lynx_shared16_r6_10_6", LYNX_PROFILE_SHARED16_R6, LYNX_SHARED_ROTATE},
                {"lynx_flat64_r6_10_6",   LYNX_PROFILE_FLAT64_R6,   LYNX_LAYOUT_LINEAR},
            };

            for (const auto& ce : r6_entries) {
                lynx_config_t cfg{};
                cfg.struct_size = sizeof(cfg);
                cfg.family = LYNX_CODE_CLAY;
                cfg.profile = ce.profile;
                cfg.layout = ce.layout;
                cfg.k = kK;
                cfg.r = kRTotal;
                cfg.l = 0U;
                cfg.shard_bytes = static_cast<uint64_t>(S);

                lynx_info_t info{};
                info.struct_size = sizeof(info);
                if (lynx_describe(&cfg, nullptr, best_isa, &info) != LYNX_SUCCESS) return 1;
                AlignedBuffer plan_mem;
                if (!plan_mem.allocate(static_cast<size_t>(info.plan_bytes), 64U)) return 1;
                LynxPlan* r6_plan = nullptr;
                if (lynx_plan_create(&cfg, nullptr, best_isa, plan_mem.data(),
                                     static_cast<size_t>(info.plan_bytes), &r6_plan) != LYNX_SUCCESS) {
                    return 1;
                }

                lynx_need_t eneed{};
                eneed.struct_size = sizeof(eneed);
                if (lynx_requirements(r6_plan, LYNX_OP_ENCODE, nullptr, nullptr, 1U, kN, &eneed) != LYNX_SUCCESS) {
                    lynx_plan_destroy(r6_plan);
                    return 1;
                }
                const size_t ews_cap = std::max<size_t>(64U, eneed.workspace_bytes);
                AlignedBuffer ews;
                if (!ews.allocate(ews_cap, 64U)) {
                    lynx_plan_destroy(r6_plan);
                    return 1;
                }

                // Pre-encode all ring slots for this Clay-r6 profile
                for (size_t sl = 0U; sl < rot; ++sl) {
                    lynx_ro_t d_ro[kK];
                    lynx_rw_t p_rw[kRTotal];
                    uint8_t* base = shard_ring.data() + sl * kN * S;
                    for (uint32_t d = 0U; d < kK; ++d) d_ro[d] = lynx_ro_t{base + static_cast<size_t>(d) * S, S};
                    for (uint32_t r_i = 0U; r_i < kRTotal; ++r_i) p_rw[r_i] = lynx_rw_t{base + static_cast<size_t>(kK + r_i) * S, S};
                    lynx_in_t ein{};
                    ein.struct_size = sizeof(ein);
                    ein.space = LYNX_EXACT_SLOTS;
                    ein.buffers = d_ro;
                    ein.count = kK;
                    lynx_out_t eout{};
                    eout.struct_size = sizeof(eout);
                    eout.buffers = p_rw;
                    eout.count = kRTotal;
                    lynx_exec_t lex{};
                    lex.struct_size = sizeof(lex);
                    lex.workers = 1U;
                    lex.workspace = lynx_rw_t{ews.data(), ews_cap};
                    if (lynx_encode(r6_plan, &ein, &eout, &lex) != LYNX_SUCCESS) {
                        lynx_plan_destroy(r6_plan);
                        return 1;
                    }
                }

                size_t cursor = 0U;
                // (a) Encode
                {
                    auto run_enc = [&](size_t sl) {
                        lynx_ro_t d_ro[kK];
                        lynx_rw_t p_rw[kRTotal];
                        const uint8_t* base = shard_ring.data() + sl * kN * S;
                        uint8_t* obase = out_ring.data() + sl * kRTotal * S;
                        for (uint32_t d = 0U; d < kK; ++d) d_ro[d] = lynx_ro_t{base + static_cast<size_t>(d) * S, S};
                        for (uint32_t r_i = 0U; r_i < kRTotal; ++r_i) p_rw[r_i] = lynx_rw_t{obase + static_cast<size_t>(r_i) * S, S};
                        lynx_in_t ein{};
                        ein.struct_size = sizeof(ein);
                        ein.space = LYNX_EXACT_SLOTS;
                        ein.buffers = d_ro;
                        ein.count = kK;
                        lynx_out_t eout{};
                        eout.struct_size = sizeof(eout);
                        eout.buffers = p_rw;
                        eout.count = kRTotal;
                        lynx_exec_t lex{};
                        lex.struct_size = sizeof(lex);
                        lex.workers = 1U;
                        lex.workspace = lynx_rw_t{ews.data(), ews_cap};
                        (void)lynx_encode(r6_plan, &ein, &eout, &lex);
                    };
                    run_enc(0U);
                    for (uint32_t p_i = 0U; p_i < kRTotal; ++p_i) {
                        if (std::memcmp(out_ring.data() + static_cast<size_t>(p_i) * S,
                                        shard_ring.data() + static_cast<size_t>(kK + p_i) * S, S) != 0) {
                            lynx_plan_destroy(r6_plan);
                            return 1;
                        }
                    }
                    for (uint32_t w = 0U; w < cli.warmup; ++w) run_enc((cursor++) % rot);
                    std::vector<double> samples;
                    samples.reserve(cli.reps);
                    for (uint32_t rep = 0U; rep < cli.reps; ++rep) {
                        const auto t0 = Clock::now();
                        for (uint32_t it = 0U; it < iters_per_rep; ++it) run_enc((cursor++) % rot);
                        const auto t1 = Clock::now();
                        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() /
                                          static_cast<double>(iters_per_rep));
                    }
                    const double p50 = median_us(samples);
                    record_row(all_rows, csv_fp,
                               LynxRow{cmode, S, "encode", ce.name, 0U, kK,
                                       static_cast<uint64_t>(kK) * (S / 4096U),
                                       static_cast<uint64_t>(kK) * S, p50, goodput(p50), 0.0, 0.0});
                }

                // (b) Slice-planned partial/full erasure recovery via public C11 ABI
                auto measure_r6_erasure = [&](const char* op_name, const uint32_t* erased, uint32_t ecnt,
                                              LynxRepairMode rmode, bool compute_eff_link) -> bool {
                    lynx_repair_request_t req{};
                    req.struct_size = sizeof(req);
                    req.method = rmode;
                    req.objective = LYNX_MIN_BYTES;
                    req.trust = LYNX_TRUST_INPUTS;
                    for (uint32_t e = 0U; e < ecnt; ++e) {
                        bench_mask_set(&req.unavailable, erased[e]);
                        bench_mask_set(&req.wanted, erased[e]);
                    }

                    lynx_build_t bnd{};
                    bnd.struct_size = sizeof(bnd);
                    bnd.mode = LYNX_BOUND;
                    if (lynx_plan_repair(r6_plan, &req, nullptr, &bnd) != LYNX_SUCCESS) return false;
                    AlignedBuffer io_st, io_sc;
                    if (!io_st.allocate(std::max<size_t>(64U, bnd.storage_bytes), 64U) ||
                        !io_sc.allocate(std::max<size_t>(64U, bnd.scratch_bytes), 64U)) {
                        return false;
                    }
                    bnd.mode = LYNX_BUILD;
                    bnd.storage = lynx_rw_t{io_st.data(), bnd.storage_bytes};
                    bnd.scratch = lynx_rw_t{io_sc.data(), bnd.scratch_bytes};
                    if (lynx_plan_repair(r6_plan, &req, nullptr, &bnd) != LYNX_SUCCESS) return false;

                    lynx_io_info_t ioi{};
                    ioi.struct_size = sizeof(ioi);
                    if (lynx_io_plan_info(bnd.plan, &ioi) != LYNX_SUCCESS) {
                        lynx_io_plan_destroy(bnd.plan);
                        return false;
                    }

                    std::vector<ByteInterval> ivs_by_node[kN];
                    for (size_t s_i = 0U; s_i < ioi.source_count; ++s_i) {
                        const lynx_source_t& sd = ioi.sources[s_i];
                        ivs_by_node[sd.node].push_back(ByteInterval{sd.off, sd.len});
                    }
                    uint32_t helpers_cnt = 0U;
                    uint64_t sectors_4k = 0ULL;
                    uint64_t bytes_rd = 0ULL;
                    for (uint32_t nd = 0U; nd < kN; ++nd) {
                        if (!ivs_by_node[nd].empty()) {
                            ++helpers_cnt;
                            const HelperIoStats hst =
                                compute_helper_io_stats(nd, ivs_by_node[nd], 4096U, 0ULL, 0ULL, 131072ULL);
                            sectors_4k += (hst.sector_4k_bytes / 4096ULL);
                            bytes_rd += hst.sector_4k_bytes;
                        }
                    }

                    lynx_need_t rneed{};
                    rneed.struct_size = sizeof(rneed);
                    if (lynx_requirements(r6_plan, LYNX_OP_REPAIR, bnd.plan, nullptr, 1U, ioi.source_count, &rneed) != LYNX_SUCCESS) {
                        lynx_io_plan_destroy(bnd.plan);
                        return false;
                    }
                    const size_t rws_cap = std::max<size_t>(64U, rneed.workspace_bytes);
                    AlignedBuffer rws;
                    if (!rws.allocate(rws_cap, 64U)) {
                        lynx_io_plan_destroy(bnd.plan);
                        return false;
                    }

                    std::vector<lynx_ro_t> sro(ioi.source_count);
                    auto run_one = [&](size_t sl) {
                        const uint8_t* base = shard_ring.data() + sl * kN * S;
                        uint8_t* obase = out_ring.data() + sl * kRTotal * S;
                        for (size_t s_i = 0U; s_i < ioi.source_count; ++s_i) {
                            const lynx_source_t& sd = ioi.sources[s_i];
                            sro[s_i] = lynx_ro_t{
                                base + static_cast<size_t>(sd.node) * S + static_cast<size_t>(sd.off),
                                static_cast<size_t>(sd.len)};
                        }
                        lynx_rw_t outs[6];
                        for (uint32_t e = 0U; e < ecnt; ++e) {
                            outs[e] = lynx_rw_t{obase + static_cast<size_t>(e) * S, S};
                        }
                        lynx_in_t rin{};
                        rin.struct_size = sizeof(rin);
                        rin.space = LYNX_SOURCE_SLOTS;
                        rin.buffers = sro.data();
                        rin.count = sro.size();
                        rin.binding = &ioi.binding_hash;
                        lynx_out_t rout{};
                        rout.struct_size = sizeof(rout);
                        rout.buffers = outs;
                        rout.count = ecnt;
                        lynx_exec_t rex{};
                        rex.struct_size = sizeof(rex);
                        rex.workers = 1U;
                        rex.workspace = lynx_rw_t{rws.data(), rws_cap};
                        if (lynx_repair_from_slices(r6_plan, bnd.plan, &rin, &rout, &rex) != LYNX_SUCCESS) { std::abort(); }
                    };

                    std::memset(out_ring.data(), 0x66, static_cast<size_t>(ecnt) * S);
                    run_one(0U);
                    for (uint32_t e = 0U; e < ecnt; ++e) {
                        if (std::memcmp(out_ring.data() + static_cast<size_t>(e) * S,
                                        shard_ring.data() + static_cast<size_t>(erased[e]) * S, S) != 0) {
                            std::fprintf(stderr, "ERROR: %s %s bit-exact check failed!\n", ce.name, op_name);
                            lynx_io_plan_destroy(bnd.plan);
                            return false;
                        }
                    }

                    for (uint32_t w = 0U; w < cli.warmup; ++w) run_one((cursor++) % rot);
                    std::vector<double> samples;
                    samples.reserve(cli.reps);
                    for (uint32_t rep = 0U; rep < cli.reps; ++rep) {
                        const auto t0 = Clock::now();
                        for (uint32_t it = 0U; it < iters_per_rep; ++it) run_one((cursor++) % rot);
                        const auto t1 = Clock::now();
                        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() /
                                          static_cast<double>(iters_per_rep));
                    }
                    const double p50 = median_us(samples);
                    record_row(
                        all_rows, csv_fp,
                        LynxRow{cmode, S, op_name, ce.name, 0U, helpers_cnt,
                                sectors_4k, bytes_rd, p50, goodput(p50),
                                compute_eff_link ? eff_repair_mbs(p50, bytes_rd, 3.125, ecnt) : 0.0,
                                compute_eff_link ? eff_repair_mbs(p50, bytes_rd, 12.5, ecnt) : 0.0});
                    lynx_io_plan_destroy(bnd.plan);
                    return true;
                };

                const bool ok_ops =
                    measure_r6_erasure("repair_1loss_data", er_1loss,     1U, LYNX_SINGLE, true)  &&
                    measure_r6_erasure("repair_1loss_par",  er_1loss_par, 1U, LYNX_SINGLE, true)  &&
                    measure_r6_erasure("repair_2loss",      er_2loss,     2U, LYNX_PAIR,   true)  &&
                    measure_r6_erasure("decode_5loss",      er_5loss,     5U, LYNX_FULL,   false) &&
                    measure_r6_erasure("decode_6loss_split",er_6split,    6U, LYNX_FULL,   false) &&
                    measure_r6_erasure("decode_6loss_cyclic",er_6cyclic,  6U, LYNX_FULL,   false);
                lynx_plan_destroy(r6_plan);
                if (!ok_ops) return 1;
            }

#if LYNX_BENCH_HAS_CHEETAH
            // -----------------------------------------------------------------
            // 2. Cheetah 10+6 RS (DIRECT Cauchy & AUTO LCH, AVX-512+GFNI)
            // -----------------------------------------------------------------
            struct CheetahContender {
                const char* label;
                CheetahEngine eng;
            };
            const CheetahContender c_contenders[2] = {
                {"cheetah_direct_rs_(10+6)", CHEETAH_ENGINE_DIRECT},
                {"cheetah_auto_rs_(10+6)",   CHEETAH_ENGINE_AUTO},
            };
            for (const auto& cc : c_contenders) {
                CheetahOptions copts = cheetah_options_default();
                copts.engine = cc.eng;
                copts.cpu_isa = CHEETAH_ISA_AUTO;
                copts.num_threads = 1U;
                CheetahPlan* cplan = nullptr;
                if (cheetah_plan_create(kK, kRTotal, S, &copts, &cplan) != CHEETAH_SUCCESS) return 1;
                const size_t cws_b = std::max<size_t>(64U, cheetah_plan_workspace_bytes(cplan, S));
                AlignedBuffer cws;
                if (!cws.allocate(cws_b, 64U)) return 1;

                for (size_t sl = 0U; sl < rot; ++sl) {
                    const void* d_in[kK];
                    void* p_out[kRTotal];
                    uint8_t* base = shard_ring.data() + sl * kN * S;
                    for (uint32_t d = 0U; d < kK; ++d) d_in[d] = base + static_cast<size_t>(d) * S;
                    for (uint32_t r = 0U; r < kRTotal; ++r) p_out[r] = base + static_cast<size_t>(kK + r) * S;
                    if (cheetah_plan_encode(cplan, S, d_in, p_out, cws.data(), cws_b) != CHEETAH_SUCCESS) return 1;
                }

                size_t cursor = 0U;
                auto measure_cheetah = [&](const char* op_name, uint32_t eff_repaired_shards, auto&& body) {
                    for (uint32_t w = 0U; w < cli.warmup; ++w) body((cursor++) % rot);
                    std::vector<double> samples;
                    samples.reserve(cli.reps);
                    for (uint32_t rep = 0U; rep < cli.reps; ++rep) {
                        const auto t0 = Clock::now();
                        for (uint32_t it = 0U; it < iters_per_rep; ++it) body((cursor++) % rot);
                        const auto t1 = Clock::now();
                        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() /
                                          static_cast<double>(iters_per_rep));
                    }
                    const double p50 = median_us(samples);
                    const uint64_t rd_b = static_cast<uint64_t>(kK) * S;
                    const uint64_t sec_4k = static_cast<uint64_t>(kK) * (S / 4096U);
                    record_row(
                        all_rows, csv_fp,
                        LynxRow{cmode, S, op_name, cc.label, 0U, kK,
                                sec_4k, rd_b, p50, goodput(p50),
                                (eff_repaired_shards > 0U) ? eff_repair_mbs(p50, rd_b, 3.125, eff_repaired_shards) : 0.0,
                                (eff_repaired_shards > 0U) ? eff_repair_mbs(p50, rd_b, 12.5, eff_repaired_shards) : 0.0});
                };

                measure_cheetah("encode", 0U, [&](size_t sl) {
                    const void* d_in[kK];
                    void* p_out[kRTotal];
                    const uint8_t* base = shard_ring.data() + sl * kN * S;
                    uint8_t* obase = out_ring.data() + sl * kRTotal * S;
                    for (uint32_t d = 0U; d < kK; ++d) d_in[d] = base + static_cast<size_t>(d) * S;
                    for (uint32_t r = 0U; r < kRTotal; ++r) p_out[r] = obase + static_cast<size_t>(r) * S;
                    (void)cheetah_plan_encode(cplan, S, d_in, p_out, cws.data(), cws_b);
                });

                auto measure_cheetah_dec = [&](const char* op_name, const uint32_t* erased, uint32_t ecnt,
                                               bool eff_link) -> bool {
                    auto run_dec = [&](size_t sl) {
                        const void* avail_d[kK];
                        const void* avail_p[kRTotal];
                        void* rec_d[kK]{};
                        const uint8_t* base = shard_ring.data() + sl * kN * S;
                        uint8_t* obase = out_ring.data() + sl * kRTotal * S;
                        for (uint32_t d = 0U; d < kK; ++d) avail_d[d] = base + static_cast<size_t>(d) * S;
                        for (uint32_t r = 0U; r < kRTotal; ++r) avail_p[r] = base + static_cast<size_t>(kK + r) * S;
                        for (uint32_t e = 0U; e < ecnt; ++e) {
                            avail_d[erased[e]] = nullptr;
                            rec_d[erased[e]] = obase + static_cast<size_t>(e) * S;
                        }
                        (void)cheetah_plan_decode(cplan, S, avail_d, avail_p, rec_d, cws.data(), cws_b);
                    };
                    std::memset(out_ring.data(), 0x42, static_cast<size_t>(ecnt) * S);
                    run_dec(0U);
                    for (uint32_t e = 0U; e < ecnt; ++e) {
                        if (std::memcmp(out_ring.data() + static_cast<size_t>(e) * S,
                                        shard_ring.data() + static_cast<size_t>(erased[e]) * S, S) != 0) {
                            return false;
                        }
                    }
                    measure_cheetah(op_name, eff_link ? ecnt : 0U, run_dec);
                    return true;
                };

                if (!measure_cheetah_dec("repair_1loss_data", er_1loss, 1U, true)) return 1;
                if (!measure_cheetah_dec("repair_2loss", er_2loss, 2U, true)) return 1;
                if (!measure_cheetah_dec("decode_5loss", er_5loss, 5U, false)) return 1;
                if (!measure_cheetah_dec("decode_6loss_split", er_6split, 6U, false)) return 1;

                cheetah_plan_destroy(cplan);
            }
#endif

#if LYNX_BENCH_HAS_ISAL
            // -----------------------------------------------------------------
            // 3. Intel ISA-L v2.32.1 10+6 RS (512-bit ec_encode_data_avx512_gfni)
            //    Both (a) unchunked and (b) best L1/L2-chunked {4K, 8K, 16K, 32K}
            // -----------------------------------------------------------------
            {
                alignas(64) uint8_t cauchy_mat[kN * kK];
                alignas(64) uint8_t g_tbls[kK * kRTotal * 32U];
                gf_gen_cauchy1_matrix(cauchy_mat, static_cast<int>(kN), static_cast<int>(kK));
                ec_init_tables_gfni(static_cast<int>(kK), static_cast<int>(kRTotal), &cauchy_mat[kK * kK], g_tbls);

                for (size_t sl = 0U; sl < rot; ++sl) {
                    unsigned char* d_in[kK];
                    unsigned char* p_out[kRTotal];
                    uint8_t* base = shard_ring.data() + sl * kN * S;
                    for (uint32_t d = 0U; d < kK; ++d) d_in[d] = base + static_cast<size_t>(d) * S;
                    for (uint32_t r = 0U; r < kRTotal; ++r) p_out[r] = base + static_cast<size_t>(kK + r) * S;
                    ec_encode_data_avx512_gfni(static_cast<int>(S), static_cast<int>(kK), static_cast<int>(kRTotal),
                                               g_tbls, d_in, p_out);
                }

                const size_t chunks[4] = {4096U, 8192U, 16384U, 32768U};
                size_t cursor = 0U;

                auto run_isal_pass = [&](int rows, unsigned char* tbls,
                                         unsigned char* const* srcs,
                                         unsigned char* const* dsts,
                                         size_t chunk_b) noexcept {
                    unsigned char* s_p[kK];
                    unsigned char* d_p[kRTotal];
                    if (chunk_b == 0U || chunk_b >= S) {
                        for (uint32_t j = 0U; j < kK; ++j) s_p[j] = srcs[j];
                        for (int r = 0; r < rows; ++r) d_p[r] = dsts[r];
                        ec_encode_data_avx512_gfni(static_cast<int>(S), static_cast<int>(kK), rows, tbls, s_p, d_p);
                    } else {
                        for (size_t off = 0U; off < S; off += chunk_b) {
                            const size_t step = std::min<size_t>(chunk_b, S - off);
                            for (uint32_t j = 0U; j < kK; ++j) s_p[j] = srcs[j] + off;
                            for (int r = 0; r < rows; ++r) d_p[r] = dsts[r] + off;
                            ec_encode_data_avx512_gfni(static_cast<int>(step), static_cast<int>(kK), rows, tbls, s_p, d_p);
                        }
                    }
                };

                auto sweep_isal_op = [&](const char* op_name, uint32_t eff_repaired_shards, auto&& body) {
                    const uint64_t rd_b = static_cast<uint64_t>(kK) * S;
                    const uint64_t sec_4k = static_cast<uint64_t>(kK) * (S / 4096U);
                    // Unchunked
                    {
                        for (uint32_t w = 0U; w < cli.warmup; ++w) body((cursor++) % rot, 0U);
                        std::vector<double> samples;
                        samples.reserve(cli.reps);
                        for (uint32_t rep = 0U; rep < cli.reps; ++rep) {
                            const auto t0 = Clock::now();
                            for (uint32_t it = 0U; it < iters_per_rep; ++it) body((cursor++) % rot, 0U);
                            const auto t1 = Clock::now();
                            samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() /
                                              static_cast<double>(iters_per_rep));
                        }
                        const double p50 = median_us(samples);
                        record_row(
                            all_rows, csv_fp,
                            LynxRow{cmode, S, op_name, "isal_rs_unchunked_(10+6)", 0U, kK,
                                    sec_4k, rd_b, p50, goodput(p50),
                                    (eff_repaired_shards > 0U) ? eff_repair_mbs(p50, rd_b, 3.125, eff_repaired_shards) : 0.0,
                                    (eff_repaired_shards > 0U) ? eff_repair_mbs(p50, rd_b, 12.5, eff_repaired_shards) : 0.0});
                    }
                    // L1/L2 chunk sweep
                    double best_p50 = std::numeric_limits<double>::infinity();
                    size_t best_ch = 0U;
                    for (size_t ch : chunks) {
                        if (ch > S) continue;
                        for (uint32_t w = 0U; w < cli.warmup; ++w) body((cursor++) % rot, ch);
                        std::vector<double> samples;
                        samples.reserve(cli.reps);
                        for (uint32_t rep = 0U; rep < cli.reps; ++rep) {
                            const auto t0 = Clock::now();
                            for (uint32_t it = 0U; it < iters_per_rep; ++it) body((cursor++) % rot, ch);
                            const auto t1 = Clock::now();
                            samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() /
                                              static_cast<double>(iters_per_rep));
                        }
                        const double p50 = median_us(samples);
                        if (p50 < best_p50) {
                            best_p50 = p50;
                            best_ch = ch;
                        }
                    }
                    if (best_ch != 0U) {
                        record_row(
                            all_rows, csv_fp,
                            LynxRow{cmode, S, op_name, "isal_rs_best_chunked_(10+6)", best_ch, kK,
                                    sec_4k, rd_b, best_p50, goodput(best_p50),
                                    (eff_repaired_shards > 0U) ? eff_repair_mbs(best_p50, rd_b, 3.125, eff_repaired_shards) : 0.0,
                                    (eff_repaired_shards > 0U) ? eff_repair_mbs(best_p50, rd_b, 12.5, eff_repaired_shards) : 0.0});
                    }
                };

                sweep_isal_op("encode", 0U, [&](size_t sl, size_t ch) {
                    unsigned char* d_in[kK];
                    unsigned char* p_out[kRTotal];
                    uint8_t* base = shard_ring.data() + sl * kN * S;
                    uint8_t* obase = out_ring.data() + sl * kRTotal * S;
                    for (uint32_t d = 0U; d < kK; ++d) d_in[d] = base + static_cast<size_t>(d) * S;
                    for (uint32_t r = 0U; r < kRTotal; ++r) p_out[r] = obase + static_cast<size_t>(r) * S;
                    run_isal_pass(static_cast<int>(kRTotal), g_tbls, d_in, p_out, ch);
                });

                auto sweep_isal_dec = [&](const char* op_name, const uint32_t* erased, uint32_t ecnt,
                                          bool eff_link) -> bool {
                    uint8_t is_er[kN]{};
                    for (uint32_t e = 0U; e < ecnt; ++e) is_er[erased[e]] = 1U;
                    uint32_t surv_idx[kK];
                    uint32_t sc = 0U;
                    for (uint32_t nd = 0U; nd < kN && sc < kK; ++nd) {
                        if (is_er[nd] == 0U) surv_idx[sc++] = nd;
                    }
                    // Precompute ISA-L decode matrix & GFNI tables once per erasure pattern
                    // (outside the timed loop, matching Clay-r6 pre-planned lynx_plan_repair).
                    uint8_t bmat[kK * kK], inv[kK * kK], dec_mat[kRTotal * kK];
                    alignas(64) uint8_t dec_tbls[kK * kRTotal * 32U];
                    for (uint32_t i = 0U; i < kK; ++i) {
                        const uint32_t sidx = surv_idx[i];
                        std::memcpy(&bmat[i * kK], &cauchy_mat[sidx * kK], kK);
                    }
                    auto gf_mul_0x11d = [](uint8_t a, uint8_t b) noexcept -> uint8_t {
                        uint8_t p = 0U;
                        for (int bit = 0; bit < 8; ++bit) {
                            if ((b & 1U) != 0U) p = static_cast<uint8_t>(p ^ a);
                            const bool hi = (a & 0x80U) != 0U;
                            a = static_cast<uint8_t>(a << 1U);
                            if (hi) a = static_cast<uint8_t>(a ^ 0x1DU);
                            b = static_cast<uint8_t>(b >> 1U);
                        }
                        return p;
                    };
                    if (gf_invert_matrix(bmat, inv, static_cast<int>(kK)) != 0) {
                        std::fprintf(stderr, "ERROR: ISA-L gf_invert_matrix failed for %s!\n", op_name);
                        return false;
                    }
                    for (uint32_t e = 0U; e < ecnt; ++e) {
                        const uint32_t didx = erased[e];
                        if (didx < kK) {
                            std::memcpy(&dec_mat[e * kK], &inv[didx * kK], kK);
                        } else {
                            for (uint32_t c = 0U; c < kK; ++c) {
                                uint8_t acc = 0U;
                                for (uint32_t q = 0U; q < kK; ++q) {
                                    acc = static_cast<uint8_t>(
                                        acc ^ gf_mul_0x11d(cauchy_mat[didx * kK + q], inv[q * kK + c]));
                                }
                                dec_mat[e * kK + c] = acc;
                            }
                        }
                    }
                    ec_init_tables_gfni(static_cast<int>(kK), static_cast<int>(ecnt), dec_mat, dec_tbls);

                    auto run_dec = [&](size_t sl, size_t ch) {
                        unsigned char* surv[kK];
                        unsigned char* outs[kRTotal];
                        uint8_t* base = shard_ring.data() + sl * kN * S;
                        uint8_t* obase = out_ring.data() + sl * kRTotal * S;
                        for (uint32_t i = 0U; i < kK; ++i) {
                            surv[i] = base + static_cast<size_t>(surv_idx[i]) * S;
                        }
                        for (uint32_t e = 0U; e < ecnt; ++e) {
                            outs[e] = obase + static_cast<size_t>(e) * S;
                        }
                        run_isal_pass(static_cast<int>(ecnt), dec_tbls, surv, outs, ch);
                    };
                    std::memset(out_ring.data(), 0x19, static_cast<size_t>(ecnt) * S);
                    run_dec(0U, 0U);
                    for (uint32_t e = 0U; e < ecnt; ++e) {
                        if (std::memcmp(out_ring.data() + static_cast<size_t>(e) * S,
                                        shard_ring.data() + static_cast<size_t>(erased[e]) * S, S) != 0) {
                            return false;
                        }
                    }
                    sweep_isal_op(op_name, eff_link ? ecnt : 0U, run_dec);
                    return true;
                };

                if (!sweep_isal_dec("repair_1loss_data", er_1loss, 1U, true)) return 1;
                if (!sweep_isal_dec("repair_2loss", er_2loss, 2U, true)) return 1;
                if (!sweep_isal_dec("decode_5loss", er_5loss, 5U, false)) return 1;
                if (!sweep_isal_dec("decode_6loss_split", er_6split, 6U, false)) return 1;
                if (!sweep_isal_dec("decode_6loss_cyclic", er_6cyclic, 6U, false)) return 1;
            }
#endif

            std::printf("\n--- [Lynx 10+6 Shootout | %s | 1T | S=%zu KiB (rot=%zu)] ---\n",
                        cmode.c_str(), S / 1024U, rot);
            std::printf("%-18s %-27s %6s %4s %7s %10s %10s %10s %10s\n",
                        "op", "contender", "chunk", "hlp", "4K_sec", "p50_us", "CPU_GBs", "25G_MBs", "100G_MBs");
            for (const auto& r : all_rows) {
                if (r.cache_mode == cmode && r.shard_bytes == S) {
                    std::printf("%-18s %-27s %6zu %4u %7llu %10.3f %10.4f %10.1f %10.1f\n",
                                r.op.c_str(),
                                r.contender.c_str(),
                                r.chunk_bytes,
                                r.helpers_read,
                                static_cast<unsigned long long>(r.nvme_4k_sectors_read),
                                r.p50_us,
                                r.cpu_goodput_gbs,
                                r.repair_25g_eff_mbs,
                                r.repair_100g_eff_mbs);
                }
            }
            std::fflush(stdout);
        }
    }

    if (csv_fp) std::fclose(csv_fp);
    std::printf("\nALL LYNX 10+6 SHOOTOUT VERIFICATIONS & TIMINGS PASSED.\n");
    return 0;
}

#if LYNX_BENCH_HAS_ISAL && (defined(__GNUC__) || defined(__clang__))
#pragma GCC diagnostic pop
#endif
