// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// test_lrc_wave6_mr.cpp — Comprehensive Regression Suite for:
//   1. Retired non-MR Profile 301 (and 302..310) fail-closed LYNX_UNSUPPORTED tombstones
//      + LYNX_LAYOUT_CIRCULAR_INTERLEAVED fail-closed LYNX_WIRE_MISMATCH / LYNX_INVALID_GEOMETRY.
//   2. Exhaustive combinatorial MR verification across Profiles 311 (20+2+3, 18+2+3, 16+2+3, 12+2+2)
//      and 312 (21+3+3), PLUS 100% live payload public-C11 encode + nullptr-poisoned repair across
//      ALL 1,194 MR-admissible erasure masks (150 + 98 + 85 + 5 + 856) where retired LRC301 Cauchy failed!
//   3. Multi-ISA silent corruption location & healing (LYNX_EC_BOUNDED_DISTANCE & LYNX_EC_AUTH_PMDS)
//      at K > 16 (K in {18, 20, 21}) + forged-digest 0-mutation VTC rejection.
//   4. LYNX_LAYOUT_CIRCULAR_INTERLEAVED physical ring bijection, lynx_node_info() positions,
//      and 100% native payload recovery across all 21/21, 23/23, 25/25 (length-5) and 27/27 (length-6)
//      contiguous circular bursts.
//   5. Flat-T16 (Profile 230, 64+16) GF(16) stripe slot-rotation bijection and exact 3,160-pair
//      16-stripe worst-pair read horizon proof (60.625S -> 19.4921875S == 2495/128 S).

#include "lynx/lynx.hpp"
#include "core/lynx_internal.hpp"
#include "profiles/lrc/lrc_internal.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace lynx_internal::lrc;

uint32_t g_checks = 0u;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        ++g_checks;                                                                                \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

std::vector<lynx_isa_t> supported_host_isas() {
    std::vector<lynx_isa_t> out;
    for (uint32_t id = 1u; id <= 16u; ++id) {
        const auto isa = static_cast<lynx_isa_t>(id);
        if (lynx_internal::isa_is_supported(isa) && lynx_internal::kernel_table_for_isa(isa) != nullptr) {
            out.push_back(isa);
        }
    }
    CHECK(!out.empty());
    return out;
}

void fill_payload(uint8_t* dst, std::size_t bytes, uint64_t seed) noexcept {
    uint64_t st = seed ^ 0x9E3779B97F4A7C15ULL;
    for (std::size_t i = 0u; i < bytes; ++i) {
        st ^= st >> 12u;
        st ^= st << 25u;
        st ^= st >> 27u;
        dst[i] = static_cast<uint8_t>((st * 0x2545F4914F6CDD1DULL) >> 56u);
    }
}

// Reconstructs retired LRC301 normalized Cauchy coefficients c_{i,j} = (1/(x_i^y_j)) / (1/(x_0^y_j))
// over GF(2^8) 0x11D solely inside this test to verify that ALL 1,194 masks where LRC301 had
// singular reduced minor are now repaired bit-identically by Profiles 311 and 312!
bool legacy_lrc301_cauchy_declined(uint32_t k, uint32_t l, uint32_t r,
                                   const uint32_t* erased, uint32_t er_cnt) noexcept {
    uint8_t c8[3][24]{};
    const uint8_t k8 = static_cast<uint8_t>(k);
    for (uint32_t row = 0u; row < r; ++row) {
        const uint8_t kr = static_cast<uint8_t>(k + row + 1u);
        for (uint32_t j = 0u; j < k; ++j) {
            const uint8_t j8  = static_cast<uint8_t>(j);
            const uint8_t num = gf8_mul_s(kr, static_cast<uint8_t>(k8 ^ j8));
            const uint8_t den = gf8_mul_s(k8, static_cast<uint8_t>(kr ^ j8));
            c8[row][j]        = gf8_mul_s(num, gf8_inv_s(den));
        }
    }

    uint32_t grp_starts[4]{};
    uint32_t grp_sizes[4]{};
    const uint32_t base_sz = k / l;
    const uint32_t rem = k % l;
    uint32_t cur = 0u;
    for (uint32_t g = 0u; g < l; ++g) {
        grp_starts[g] = cur;
        grp_sizes[g] = base_sz + ((g < rem) ? 1u : 0u);
        cur += grp_sizes[g];
    }

    bool is_er[32]{};
    for (uint32_t e = 0u; e < er_cnt; ++e) is_er[erased[e]] = true;

    std::vector<uint32_t> g_cols[3];
    uint32_t avail_rows[3]{};
    uint32_t n_avail_rows = 0u;
    for (uint32_t i = 0u; i < r; ++i) {
        if (!is_er[k + l + i]) avail_rows[n_avail_rows++] = i;
    }

    uint32_t total_excess = 0u;
    bool anchor_has_lp[3]{};
    uint32_t anchor_col[3]{};
    for (uint32_t g = 0u; g < l; ++g) {
        std::vector<uint32_t> er_data;
        for (uint32_t d = grp_starts[g]; d < grp_starts[g] + grp_sizes[g]; ++d) {
            if (is_er[d]) er_data.push_back(d);
        }
        const bool lp_er = is_er[k + g];
        const uint32_t m_g = static_cast<uint32_t>(er_data.size()) + (lp_er ? 1u : 0u);
        if (m_g <= 1u) continue;
        total_excess += (m_g - 1u);
        if (lp_er) {
            for (uint32_t d : er_data) g_cols[g].push_back(d);
            anchor_has_lp[g] = false;
        } else {
            anchor_has_lp[g] = true;
            anchor_col[g] = er_data[0];
            for (std::size_t idx = 1u; idx < er_data.size(); ++idx) {
                g_cols[g].push_back(er_data[idx]);
            }
        }
    }
    if (total_excess == 0u) return false;
    if (total_excess > n_avail_rows) return true;

    // Build n_avail_rows x total_excess reduced matrix and test full column rank over GF(2^8).
    uint8_t mat[3][6]{};
    uint32_t col_idx = 0u;
    for (uint32_t g = 0u; g < l; ++g) {
        for (uint32_t d : g_cols[g]) {
            for (uint32_t ri = 0u; ri < n_avail_rows; ++ri) {
                const uint32_t row = avail_rows[ri];
                uint8_t v = c8[row][d];
                if (anchor_has_lp[g]) {
                    v = static_cast<uint8_t>(v ^ c8[row][anchor_col[g]]);
                }
                mat[ri][col_idx] = v;
            }
            ++col_idx;
        }
    }
    CHECK(col_idx == total_excess);

    uint32_t rank = 0u;
    for (uint32_t c = 0u; c < total_excess && rank < n_avail_rows; ++c) {
        uint32_t piv = n_avail_rows;
        for (uint32_t ri = rank; ri < n_avail_rows; ++ri) {
            if (mat[ri][c] != 0u) {
                piv = ri;
                break;
            }
        }
        if (piv == n_avail_rows) return true; // Rank deficient -> LRC301 declined!
        if (piv != rank) {
            for (uint32_t cc = c; cc < total_excess; ++cc) {
                std::swap(mat[piv][cc], mat[rank][cc]);
            }
        }
        const uint8_t inv_p = gf8_inv_s(mat[rank][c]);
        for (uint32_t cc = c; cc < total_excess; ++cc) {
            mat[rank][cc] = gf8_mul_s(mat[rank][cc], inv_p);
        }
        for (uint32_t ri = 0u; ri < n_avail_rows; ++ri) {
            if (ri != rank && mat[ri][c] != 0u) {
                const uint8_t f = mat[ri][c];
                for (uint32_t cc = c; cc < total_excess; ++cc) {
                    mat[ri][cc] = static_cast<uint8_t>(mat[ri][cc] ^ gf8_mul_s(f, mat[rank][cc]));
                }
            }
        }
        ++rank;
    }
    return rank < total_excess;
}

bool is_mr_admissible(uint32_t k, uint32_t l, uint32_t r,
                      const uint32_t* erased, uint32_t er_cnt) noexcept {
    const uint32_t base_sz = k / l;
    const uint32_t rem = k % l;
    bool is_er[32]{};
    for (uint32_t e = 0u; e < er_cnt; ++e) is_er[erased[e]] = true;

    uint32_t excess = 0u;
    uint32_t cur = 0u;
    for (uint32_t g = 0u; g < l; ++g) {
        const uint32_t sz = base_sz + ((g < rem) ? 1u : 0u);
        uint32_t m_g = is_er[k + g] ? 1u : 0u;
        for (uint32_t d = cur; d < cur + sz; ++d) {
            if (is_er[d]) ++m_g;
        }
        cur += sz;
        if (m_g > 1u) excess += (m_g - 1u);
    }
    uint32_t er_glob = 0u;
    for (uint32_t i = 0u; i < r; ++i) {
        if (is_er[k + l + i]) ++er_glob;
    }
    return (excess + er_glob) <= r;
}

/* ========================================================================== */
/* Suite 1: Retired 301..310 Tombstones & LynxLayout Fail-Closed Contracts    */
/* ========================================================================== */
void test_w6_1_retired_and_wire_contracts() {
    std::printf("[W6-1/5] Verifying retired 301..310 tombstones & CIRCULAR_INTERLEAVED wire contracts...\n");

    lynx_config_t base_lrc = lynx_lrc(LYNX_PROFILE_LRC_MR2_GF8, 20u, 2u, 3u, 4096u);
    lynx_info_t base_info{};
    CHECK(lynx_describe(&base_lrc, LYNX_ISA_AUTO, &base_info) == LYNX_SUCCESS);

    for (uint32_t pid = 301u; pid <= 310u; ++pid) {
        lynx_config_t rcfg = base_lrc;
        rcfg.profile = pid;
        lynx_info_t rinfo{};
        CHECK(lynx_describe(&rcfg, LYNX_ISA_AUTO, &rinfo) == LYNX_UNSUPPORTED);

        lynx_plan_t* rplan = nullptr;
        CHECK(lynx_plan_create(&rcfg, LYNX_ISA_AUTO, &rplan) == LYNX_UNSUPPORTED && rplan == nullptr);

        lynx_wire_t forged = base_info.wire;
        forged.bytes[LYNX_WIRE_OFF_PROFILE]     = static_cast<uint8_t>(pid & 0xFFu);
        forged.bytes[LYNX_WIRE_OFF_PROFILE + 1] = static_cast<uint8_t>((pid >> 8u) & 0xFFu);
        lynx_wire_header_t hdr{};
        CHECK(lynx_wire_unpack(&forged, &hdr) == LYNX_UNSUPPORTED);
        CHECK(lynx_inspect_wire(&forged, LYNX_ISA_AUTO, &rinfo) == LYNX_UNSUPPORTED);
        CHECK(lynx_plan_from_wire(&forged, LYNX_ISA_AUTO, &rplan) == LYNX_UNSUPPORTED && rplan == nullptr);

        LrcPlan iplan{};
        CHECK(lrc_plan_init(static_cast<LrcArenaVariant>(pid), 16u, 2u, 3u, nullptr, &iplan) == LYNX_UNSUPPORTED);
    }

    // CIRCULAR_INTERLEAVED vs LINEAR distinct wire_hash & fail-closed geometry/wire checks.
    lynx_config_t c_circ = lynx_lrc_interleaved(LYNX_PROFILE_LRC_MR2_GF8, 20u, 2u, 3u, 4096u);
    lynx_info_t info_circ{};
    CHECK(lynx_describe(&c_circ, LYNX_ISA_AUTO, &info_circ) == LYNX_SUCCESS);
    lynx_wire_header_t circ_hdr{};
    CHECK(lynx_wire_unpack(&info_circ.wire, &circ_hdr) == LYNX_SUCCESS);
    CHECK(circ_hdr.layout == LYNX_LAYOUT_CIRCULAR_INTERLEAVED);
    CHECK(std::memcmp(info_circ.wire_hash.bytes, base_info.wire_hash.bytes, LYNX_HASH_BYTES) != 0);

    // Unequal k % l != 0 rejected on CIRCULAR_INTERLEAVED (INVALID_GEOMETRY on config, WIRE_MISMATCH on wire).
    lynx_config_t odd_lin = lynx_lrc(LYNX_PROFILE_LRC_MR2_GF8, 19u, 2u, 3u, 4096u);
    lynx_info_t odd_info{};
    CHECK(lynx_describe(&odd_lin, LYNX_ISA_AUTO, &odd_info) == LYNX_SUCCESS);

    lynx_config_t odd_circ = odd_lin;
    odd_circ.layout = LYNX_LAYOUT_CIRCULAR_INTERLEAVED;
    CHECK(lynx_describe(&odd_circ, LYNX_ISA_AUTO, &odd_info) == LYNX_INVALID_GEOMETRY);

    lynx_wire_t forged_odd = odd_info.wire;
    CHECK(lynx_describe(&odd_lin, LYNX_ISA_AUTO, &odd_info) == LYNX_SUCCESS);
    forged_odd = odd_info.wire;
    forged_odd.bytes[LYNX_WIRE_OFF_LAYOUT] = static_cast<uint8_t>(LYNX_LAYOUT_CIRCULAR_INTERLEAVED);
    forged_odd.bytes[LYNX_WIRE_OFF_LAYOUT + 1] = 0u;
    lynx_wire_header_t fhdr{};
    CHECK(lynx_wire_unpack(&forged_odd, &fhdr) == LYNX_WIRE_MISMATCH);
    CHECK(lynx_inspect_wire(&forged_odd, LYNX_ISA_AUTO, &odd_info) == LYNX_WIRE_MISMATCH);

    // Non-LRC profiles (101, 105, 106, 230) reject CIRCULAR_INTERLEAVED fail-closed.
    for (lynx_config_t non_lrc : {lynx_clay4(10u, 4096u), lynx_shared6(10u, 4096u),
                                  lynx_flat6(10u, 4096u), lynx_wide16(4096u)}) {
        lynx_info_t ninfo{};
        CHECK(lynx_describe(&non_lrc, LYNX_ISA_AUTO, &ninfo) == LYNX_SUCCESS);
        lynx_config_t bad_lay = non_lrc;
        bad_lay.layout = LYNX_LAYOUT_CIRCULAR_INTERLEAVED;
        CHECK(lynx_describe(&bad_lay, LYNX_ISA_AUTO, &ninfo) == LYNX_UNSUPPORTED);
        CHECK(lynx_describe(&non_lrc, LYNX_ISA_AUTO, &ninfo) == LYNX_SUCCESS);
        lynx_wire_t bad_w = ninfo.wire;
        bad_w.bytes[LYNX_WIRE_OFF_LAYOUT] = static_cast<uint8_t>(LYNX_LAYOUT_CIRCULAR_INTERLEAVED);
        bad_w.bytes[LYNX_WIRE_OFF_LAYOUT + 1] = 0u;
        CHECK(lynx_wire_unpack(&bad_w, &fhdr) == LYNX_WIRE_MISMATCH);
    }
}

/* ========================================================================== */
/* Suite 2: Exhaustive MR Verification & All 1,194 LRC301-Declined Masks      */
/* ========================================================================== */
void verify_exhaustive_mr_and_old_301_failures(
    lynx_profile_t prof, LrcArenaVariant var, uint32_t k, uint32_t l, uint32_t r,
    uint32_t expected_admissible, uint32_t expected_old301_failures) {
    const uint32_t n = k + l + r;
    const uint32_t max_er = l + r;

    LrcPlan iplan{};
    CHECK(lrc_plan_init(var, k, l, r, nullptr, &iplan) == LYNX_SUCCESS);

    constexpr std::size_t kSb = 256u;
    lynx::Plan pub_plan;
    CHECK(pub_plan.create(lynx::lrc(prof, k, l, r, kSb)) == LYNX_SUCCESS);

    std::vector<std::vector<uint8_t>> clean(n, std::vector<uint8_t>(kSb, 0u));
    std::vector<const void*> data_ptrs(k);
    std::vector<void*> par_ptrs(l + r);
    for (uint32_t i = 0u; i < k; ++i) {
        fill_payload(clean[i].data(), kSb, 0x311312ULL + k * 97ULL + i);
        data_ptrs[i] = clean[i].data();
    }
    for (uint32_t i = 0u; i < l + r; ++i) {
        par_ptrs[i] = clean[k + i].data();
    }
    lynx_need_t need_enc{}, need_rep{};
    CHECK(lynx::requirements(pub_plan, LYNX_OP_ENCODE, nullptr, nullptr, 1u, n, need_enc) == LYNX_SUCCESS);
    CHECK(lynx::requirements(pub_plan, LYNX_OP_REPAIR, nullptr, nullptr, 1u, n + max_er, need_rep) == LYNX_SUCCESS);
    lynx::Workspace ws;
    CHECK(ws.allocate(std::max(need_enc.workspace_bytes, need_rep.workspace_bytes) + 65536u) == LYNX_SUCCESS);
    lynx_exec_t ex = lynx::exec(ws.borrow());
    CHECK(lynx_encode_shards(pub_plan.get(), data_ptrs.data(), par_ptrs.data(),
                             ws.data(), ws.size(), &ex) == LYNX_SUCCESS);

    uint32_t admissible_cnt = 0u;
    uint32_t old301_fail_cnt = 0u;
    uint32_t comb[6]{};

    std::vector<std::vector<uint8_t>> out_bufs(max_er, std::vector<uint8_t>(kSb, 0u));

    for (uint32_t w = 1u; w <= max_er; ++w) {
        for (uint32_t i = 0u; i < w; ++i) comb[i] = i;
        for (;;) {
            const bool adm = is_mr_admissible(k, l, r, comb, w);
            LrcRepairPlan rp{};
            const LynxResult rc = lrc_plan_repair(&iplan, comb, w, &rp);
            if (adm) {
                CHECK(rc == LYNX_SUCCESS);
                ++admissible_cnt;
                if (legacy_lrc301_cauchy_declined(k, l, r, comb, w)) {
                    ++old301_fail_cnt;
                    // 1) Internal nullptr-poisoned helper-only repair check + 2) public C11 lynx_recover_erasures!
                    const uint8_t* strict_hp[32]{};
                    uint8_t* strict_out[6]{};
                    for (uint32_t nd = 0u; nd < n; ++nd) {
                        if (rp.helper_mask[nd] != 0u) strict_hp[nd] = clean[nd].data();
                    }
                    for (uint32_t e = 0u; e < w; ++e) {
                        std::memset(out_bufs[e].data(), 0xEE, kSb);
                        strict_out[e] = out_bufs[e].data();
                    }
                    CHECK(lrc_repair_subpackets(&iplan, nullptr, comb, w, strict_hp, strict_out,
                                                kSb, ws.data(), ws.size()) == LYNX_SUCCESS);
                    for (uint32_t e = 0u; e < w; ++e) {
                        CHECK(out_bufs[e] == clean[comb[e]]);
                        std::memset(out_bufs[e].data(), 0xDD, kSb);
                    }
                    lynx_mask_t er_mask{};
                    void* inplace_shards[32]{};
                    for (uint32_t nd = 0u; nd < n; ++nd) inplace_shards[nd] = clean[nd].data();
                    for (uint32_t e = 0u; e < w; ++e) {
                        const uint32_t nd = comb[e];
                        er_mask.words[nd >> 6u] |= (uint64_t{1} << (nd & 63u));
                        inplace_shards[nd] = out_bufs[e].data();
                    }
                    CHECK(lynx_recover_erasures(pub_plan.get(), er_mask, inplace_shards,
                                                ws.data(), ws.size(), &ex) == LYNX_SUCCESS);
                    for (uint32_t e = 0u; e < w; ++e) {
                        CHECK(out_bufs[e] == clean[comb[e]]);
                    }
                }
            } else {
                CHECK(rc == LYNX_UNCORRECTABLE);
            }

            // Next combination
            int pos = static_cast<int>(w) - 1;
            while (pos >= 0 && comb[pos] == n - w + static_cast<uint32_t>(pos)) {
                --pos;
            }
            if (pos < 0) break;
            ++comb[pos];
            for (uint32_t j = static_cast<uint32_t>(pos) + 1u; j < w; ++j) {
                comb[j] = comb[j - 1u] + 1u;
            }
        }
    }

    CHECK(admissible_cnt == expected_admissible);
    if (old301_fail_cnt != expected_old301_failures) { std::fprintf(stderr, "old301_fail_cnt=%u expected=%u on %u+%u+%u\n", old301_fail_cnt, expected_old301_failures, k, l, r); }
    CHECK(old301_fail_cnt == expected_old301_failures);
    std::printf("  - Profile %u (%u+%u+%u): %u/%u MR-admissible masks PASS, %u/%u old-LRC301 failures healed bit-exact!\n",
                prof, k, l, r, admissible_cnt, expected_admissible, old301_fail_cnt, expected_old301_failures);
}

void test_w6_2_exhaustive_mr() {
    std::printf("[W6-2/5] Exhaustive combinatorial MR + live payload repair on all 1,194 old-LRC301 failures...\n");
    verify_exhaustive_mr_and_old_301_failures(LYNX_PROFILE_LRC_MR2_GF8, LRC_VAR_P311_MR2_GF8, 12u, 2u, 2u,   2264u,   5u);
    verify_exhaustive_mr_and_old_301_failures(LYNX_PROFILE_LRC_MR2_GF8, LRC_VAR_P311_MR2_GF8, 16u, 2u, 3u,  26311u,  85u);
    verify_exhaustive_mr_and_old_301_failures(LYNX_PROFILE_LRC_MR2_GF8, LRC_VAR_P311_MR2_GF8, 18u, 2u, 3u,  41977u,  98u);
    verify_exhaustive_mr_and_old_301_failures(LYNX_PROFILE_LRC_MR2_GF8, LRC_VAR_P311_MR2_GF8, 20u, 2u, 3u,  64401u, 150u);
    verify_exhaustive_mr_and_old_301_failures(LYNX_PROFILE_LRC_MR3_GF8, LRC_VAR_P312_MR3_GF8, 21u, 3u, 3u, 316197u, 856u);
}

/* ========================================================================== */
/* Suite 3: Multi-ISA Silent Corruption Location & Healing at K > 16          */
/* ========================================================================== */
void test_w6_3_ec_wide_k_multi_isa() {
    std::printf("[W6-3/5] Verifying multi-ISA BDD & AUTH_PMDS silent corruption healing at K in {18, 20, 21}...\n");
    struct EcGeom {
        lynx_profile_t prof;
        uint32_t k, l, r;
        uint32_t e3_nodes[3]; // 3 unknown corrupted shards with Delta(E) <= r - 1 = 2
        uint32_t mix_er;      // 1 known erasure + 2 unknown corruptions with Delta(E u S) <= 2
        uint32_t mix_err[2];
    };
    const EcGeom geoms[3] = {
        {LYNX_PROFILE_LRC_MR2_GF8, 18u, 2u, 3u, {1u, 4u, 11u},  0u, {5u, 13u}},
        {LYNX_PROFILE_LRC_MR2_GF8, 20u, 2u, 3u, {2u, 7u, 14u}, 10u, {1u,  8u}},
        {LYNX_PROFILE_LRC_MR3_GF8, 21u, 3u, 3u, {1u, 8u, 16u}, 14u, {2u,  9u}},
    };

    const std::vector<lynx_isa_t> isas = supported_host_isas();
    constexpr std::size_t kSb = 512u;

    for (const auto& gm : geoms) {
        for (lynx_isa_t isa : isas) {
            const uint32_t n = gm.k + gm.l + gm.r;
            lynx::Plan plan;
            CHECK(plan.create(lynx::lrc(gm.prof, gm.k, gm.l, gm.r, kSb), isa) == LYNX_SUCCESS);

            std::vector<std::vector<uint8_t>> clean(n, std::vector<uint8_t>(kSb, 0u));
            std::vector<lynx_ro_t> dro(gm.k);
            std::vector<lynx_rw_t> prw(gm.l + gm.r);
            for (uint32_t i = 0u; i < gm.k; ++i) {
                fill_payload(clean[i].data(), kSb, 0xEC00ULL + gm.k * 31ULL + i);
                dro[i] = {clean[i].data(), kSb};
            }
            for (uint32_t i = 0u; i < gm.l + gm.r; ++i) {
                prw[i] = {clean[gm.k + i].data(), kSb};
            }

            lynx_ec_request_t pmds_req{};
            pmds_req.mode = LYNX_EC_AUTH_PMDS;
            pmds_req.error_budget = LYNX_EC_MAX_RADIUS;
            lynx_need_t need{};
            CHECK(lynx::requirements(plan, LYNX_OP_CORRECT, nullptr, &pmds_req, 1u, n, need) == LYNX_SUCCESS);
            lynx::Workspace ws;
            CHECK(ws.allocate(need.workspace_bytes + 65536u) == LYNX_SUCCESS);

            CHECK(lynx::encode(plan, lynx::inputs(dro), lynx::outputs(prw), lynx::exec(ws.borrow())) == LYNX_SUCCESS);

            lynx_hash_t dig{};
            CHECK(lynx::digest(plan, lynx::inputs(dro), 777u, 11u, nullptr, dig, lynx::exec(ws.borrow())) == LYNX_SUCCESS);
            lynx_integrity_t auth{};
            auth.scheme = LYNX_STRIPE_SHA256;
            auth.stripe_id = 777u;
            auth.generation = 11u;
            auth.expected_digest = dig;

            // (a) Unauthenticated BDD e = 2 (2e = 4 <= d - 1 = 4)
            {
                auto work = clean;
                for (std::size_t b = 0u; b < kSb; ++b) {
                    work[gm.e3_nodes[0]][b] ^= static_cast<uint8_t>(0x37u + (b & 15u));
                    work[gm.e3_nodes[2]][b] ^= static_cast<uint8_t>(0x91u ^ static_cast<uint8_t>(b));
                }
                std::vector<lynx_rw_t> arw(n);
                for (uint32_t i = 0u; i < n; ++i) arw[i] = {work[i].data(), kSb};
                lynx_ec_request_t bdd{};
                bdd.mode = LYNX_EC_BOUNDED_DISTANCE;
                bdd.error_budget = 2u;
                lynx_ec_result_t res{};
                CHECK(lynx::correct(plan, bdd, lynx::outputs(arw), res, lynx::exec(ws.borrow())) == LYNX_SUCCESS);
                CHECK(res.errors == 2u && work == clean);
            }

            // (b) Beyond-d/2 AUTH_PMDS e = 3 unknown corrupted shards (locate-only 0-mutation + full heal + forged VTC reject!)
            {
                auto work = clean;
                for (std::size_t b = 0u; b < kSb; ++b) {
                    work[gm.e3_nodes[0]][b] ^= static_cast<uint8_t>(1u + (b * 13u) % 251u);
                    work[gm.e3_nodes[1]][b] ^= static_cast<uint8_t>(1u + (b * 47u + 7u) % 251u);
                    work[gm.e3_nodes[2]][b] ^= static_cast<uint8_t>(1u + (b * 89u + 3u) % 251u);
                }
                const auto snap = work;
                std::vector<lynx_ro_t> aro(n);
                std::vector<lynx_rw_t> arw(n);
                for (uint32_t i = 0u; i < n; ++i) {
                    aro[i] = {work[i].data(), kSb};
                    arw[i] = {work[i].data(), kSb};
                }
                lynx_ec_result_t res{};
                lynx_exec_t aex = lynx::exec(ws.borrow());
                aex.auth = &auth;
                CHECK(lynx::locate(plan, pmds_req, lynx::inputs(aro), res, aex) == LYNX_SUCCESS);
                CHECK(res.errors == 3u && res.authenticated == 1u && work == snap);

                // Forged digest MUST fail closed with 0 bytes mutated!
                lynx_integrity_t bad_auth = auth;
                bad_auth.expected_digest.bytes[15] ^= 0x01u;
                lynx_exec_t bad_ex = lynx::exec(ws.borrow());
                bad_ex.auth = &bad_auth;
                const LynxResult brc = lynx::correct(plan, pmds_req, lynx::outputs(arw), res, bad_ex);
                CHECK(brc != LYNX_SUCCESS && work == snap);

                // Valid digest heals all 3 corrupted shards bit-identically!
                CHECK(lynx::correct(plan, pmds_req, lynx::outputs(arw), res, aex) == LYNX_SUCCESS);
                CHECK(res.errors == 3u && res.authenticated == 1u && work == clean);
            }

            // (c) Mixed (e = 2, s = 1) AUTH_PMDS at K > 16
            {
                auto work = clean;
                std::memset(work[gm.mix_er].data(), 0xAA, kSb);
                for (std::size_t b = 0u; b < kSb; ++b) {
                    work[gm.mix_err[0]][b] ^= static_cast<uint8_t>(0x55u + static_cast<uint8_t>(b & 63u));
                    work[gm.mix_err[1]][b] ^= static_cast<uint8_t>(0xC3u ^ static_cast<uint8_t>(b * 5u));
                }
                std::vector<lynx_rw_t> arw(n);
                for (uint32_t i = 0u; i < n; ++i) arw[i] = {work[i].data(), kSb};
                lynx_ec_request_t mreq = pmds_req;
                mreq.erased.words[gm.mix_er >> 6u] |= (uint64_t{1} << (gm.mix_er & 63u));
                lynx_ec_result_t res{};
                lynx_exec_t aex = lynx::exec(ws.borrow());
                aex.auth = &auth;
                CHECK(lynx::correct(plan, mreq, lynx::outputs(arw), res, aex) == LYNX_SUCCESS);
                CHECK(res.errors == 2u && res.erasures == 1u && res.authenticated == 1u && work == clean);
            }
        }
    }
}

/* ========================================================================== */
/* Suite 4: Circular Interleaved Burst Tolerance (21/21, 23/23, 25/25, 27/27) */
/* ========================================================================== */
void test_w6_4_circular_interleaved_bursts() {
    std::printf("[W6-4/5] Verifying LYNX_LAYOUT_CIRCULAR_INTERLEAVED ring bijection & 100%% circular burst tolerance...\n");
    struct RingCase {
        lynx_profile_t prof;
        uint32_t k, l, r;
    };
    const RingCase cases[4] = {
        {LYNX_PROFILE_LRC_MR2_GF8, 16u, 2u, 3u}, // N = 21, burst = 5 -> 21/21
        {LYNX_PROFILE_LRC_MR2_GF8, 18u, 2u, 3u}, // N = 23, burst = 5 -> 23/23
        {LYNX_PROFILE_LRC_MR2_GF8, 20u, 2u, 3u}, // N = 25, burst = 5 -> 25/25
        {LYNX_PROFILE_LRC_MR3_GF8, 21u, 3u, 3u}, // N = 27, burst = 6 -> 27/27
    };

    constexpr std::size_t kSb = 256u;
    for (const auto& rc : cases) {
        const uint32_t n = rc.k + rc.l + rc.r;
        const uint32_t burst = rc.l + rc.r;

        lynx::Plan plan;
        CHECK(plan.create(lynx::lrc_interleaved(rc.prof, rc.k, rc.l, rc.r, kSb)) == LYNX_SUCCESS);

        // Verify bijection & lynx_node_info physical ring slot positions!
        std::vector<bool> seen_slot(n, false);
        for (uint32_t ln = 0u; ln < n; ++ln) {
            const uint32_t slot = lynx::lrc_logical_to_ring_slot(rc.k, rc.l, rc.r, ln);
            CHECK(slot < n && !seen_slot[slot]);
            seen_slot[slot] = true;
            CHECK(lynx::lrc_ring_slot_to_logical(rc.k, rc.l, rc.r, slot) == ln);

            lynx_node_info_t ni{};
            CHECK(lynx_node_info(plan.get(), ln, &ni) == LYNX_SUCCESS);
            CHECK(ni.position == slot);
        }
        CHECK(lynx::lrc_logical_to_ring_slot(rc.k, rc.l, rc.r, n) == UINT32_MAX);
        CHECK(lynx::lrc_ring_slot_to_logical(rc.k, rc.l, rc.r, n) == UINT32_MAX);

        // Encode payload stripe and verify EVERY contiguous length-(l+r) circular burst on the physical ring!
        std::vector<std::vector<uint8_t>> clean(n, std::vector<uint8_t>(kSb, 0u));
        std::vector<const void*> data_ptrs(rc.k);
        std::vector<void*> par_ptrs(burst);
        for (uint32_t i = 0u; i < rc.k; ++i) {
            fill_payload(clean[i].data(), kSb, 0xC18C00ULL + n * 17ULL + i);
            data_ptrs[i] = clean[i].data();
        }
        for (uint32_t i = 0u; i < burst; ++i) par_ptrs[i] = clean[rc.k + i].data();

        lynx::Workspace ws;
        CHECK(ws.allocate(262144u) == LYNX_SUCCESS);
        lynx_exec_t ex = lynx::exec(ws.borrow());
        CHECK(lynx_encode_shards(plan.get(), data_ptrs.data(), par_ptrs.data(), ws.data(), ws.size(), &ex) == LYNX_SUCCESS);

        for (uint32_t start = 0u; start < n; ++start) {
            std::vector<uint32_t> erased_logical(burst);
            for (uint32_t off = 0u; off < burst; ++off) {
                const uint32_t ring_slot = (start + off) % n;
                erased_logical[off] = lynx::lrc_ring_slot_to_logical(rc.k, rc.l, rc.r, ring_slot);
            }
            std::sort(erased_logical.begin(), erased_logical.end());

            lynx_mask_t er_mask{};
            void* inplace_shards[32]{};
            for (uint32_t i = 0u; i < n; ++i) inplace_shards[i] = clean[i].data();
            std::vector<std::vector<uint8_t>> rec_bufs(burst, std::vector<uint8_t>(kSb, 0xEEu));
            for (uint32_t e = 0u; e < burst; ++e) {
                const uint32_t nd = erased_logical[e];
                er_mask.words[nd >> 6u] |= (uint64_t{1} << (nd & 63u));
                inplace_shards[nd] = rec_bufs[e].data();
            }
            CHECK(lynx_recover_erasures(plan.get(), er_mask, inplace_shards, ws.data(), ws.size(), &ex) == LYNX_SUCCESS);
            for (uint32_t e = 0u; e < burst; ++e) {
                CHECK(rec_bufs[e] == clean[erased_logical[e]]);
            }
        }
        std::printf("  - Circular ring %u+%u+%u: %u/%u contiguous length-%u physical bursts healed 100%%!\n",
                    rc.k, rc.l, rc.r, n, n, burst);
    }
}

/* ========================================================================== */
/* Suite 5: Flat-T16 GF(16) Slot Rotation & Exact 19.4921875S Horizon Proof   */
/* ========================================================================== */
void test_w6_5_flat_t16_slot_rotation() {
    std::printf("[W6-5/5] Verifying Flat-T16 (64+16) GF(16) slot rotation & exact 19.4921875S 3,160-pair cycle mean...\n");

    // 1. Self-inverse bijection & data/parity role preservation across s = 0..255.
    for (uint64_t s = 0ULL; s < 256ULL; ++s) {
        std::array<bool, 80> seen{};
        for (uint32_t ln = 0u; ln < 80u; ++ln) {
            const uint32_t ps = lynx::flat_t16_logical_to_physical_slot(ln, s);
            CHECK(ps < 80u && !seen[ps]);
            seen[ps] = true;
            if (ln < 64u) {
                CHECK(ps < 64u && (ps >> 4u) == (ln >> 4u));
                if ((s & 15ULL) == 0ULL) CHECK(ps == ln);
            } else {
                CHECK(ps == ln);
            }
            CHECK(lynx::flat_t16_physical_to_logical_slot(ps, s) == ln);
        }
    }
    CHECK(lynx::flat_t16_logical_to_physical_slot(80u, 1ULL) == UINT32_MAX);
    CHECK(lynx::flat_t16_physical_to_logical_slot(80u, 1ULL) == UINT32_MAX);

    // 2. Query the LIVE Flat-T16 repair scheduler across all C(80, 2) = 3,160 logical pairs!
    constexpr uint64_t kSb = 65536ULL; // 16 x 4 KiB subpackets
    lynx::Plan plan;
    CHECK(plan.create(lynx::wide16(kSb)) == LYNX_SUCCESS);

    // Single-node sanity across all 80 nodes: every node (data 0..63 & parity 64..79) reads exact 8.6875S (139 / 16 S)!
    {
        for (uint32_t nd = 0u; nd < 80u; ++nd) {
            lynx_repair_request_t req1{};
            req1.method = LYNX_SINGLE;
            req1.objective = LYNX_MIN_BYTES;
            req1.unavailable.words[nd >> 6u] = (uint64_t{1} << (nd & 63u));
            req1.wanted = req1.unavailable;
            lynx::Schedule sched1;
            CHECK(sched1.create(plan, req1) == LYNX_SUCCESS);
            lynx_schedule_info_t info1{};
            CHECK(sched1.info(info1) == LYNX_SUCCESS);
            CHECK(info1.physical_bytes == (139ULL * kSb) / 16ULL); // exact 8.6875S on every node!
        }
    }

    uint64_t logical_pair_bytes[80][80]{};
    uint64_t max_static_bytes = 0ULL;
    uint32_t cnt_16_75 = 0u;
    uint32_t cnt_60_625 = 0u;
    for (uint32_t i = 0u; i < 80u; ++i) {
        for (uint32_t j = i + 1u; j < 80u; ++j) {
            lynx_repair_request_t req{};
            req.method = LYNX_PAIR;
            req.objective = LYNX_MIN_BYTES;
            req.unavailable.words[i >> 6u] |= (uint64_t{1} << (i & 63u));
            req.unavailable.words[j >> 6u] |= (uint64_t{1} << (j & 63u));
            req.wanted = req.unavailable;

            lynx::Schedule sched;
            CHECK(sched.create(plan, req) == LYNX_SUCCESS);
            lynx_schedule_info_t info{};
            CHECK(sched.info(info) == LYNX_SUCCESS);
            logical_pair_bytes[i][j] = info.physical_bytes;
            logical_pair_bytes[j][i] = info.physical_bytes;
            if (info.physical_bytes == (268ULL * kSb) / 16ULL) ++cnt_16_75;
            else if (info.physical_bytes == (970ULL * kSb) / 16ULL) ++cnt_60_625;
            if (info.physical_bytes > max_static_bytes) max_static_bytes = info.physical_bytes;
        }
    }
    // 3,000 non-colliding pairs read 16.75S (268/16 S); 160 colliding same-b pairs read 60.625S (970/16 S)!
    CHECK(cnt_16_75 == 3000u && cnt_60_625 == 160u);
    CHECK(max_static_bytes == (970ULL * kSb) / 16ULL);

    // 3. Evaluate 16-stripe horizon sum across ALL 3,160 physical disk pairs!
    uint64_t max_16stripe_sum_bytes = 0ULL;
    for (uint32_t p = 0u; p < 80u; ++p) {
        for (uint32_t q = p + 1u; q < 80u; ++q) {
            uint64_t sum16 = 0ULL;
            for (uint64_t s = 0ULL; s < 16ULL; ++s) {
                const uint32_t lp = lynx::flat_t16_physical_to_logical_slot(p, s);
                const uint32_t lq = lynx::flat_t16_physical_to_logical_slot(q, s);
                sum16 += logical_pair_bytes[lp][lq];
            }
            if (sum16 > max_16stripe_sum_bytes) max_16stripe_sum_bytes = sum16;
        }
    }
    // Exact rotated 16-stripe worst-pair mean = 19.4921875S = (2495 / 128) * S -> 16-stripe sum = (2495 * 16 / 128) * S = (2495 / 8) * S!
    CHECK(max_16stripe_sum_bytes == (2495ULL * kSb) / 8ULL);
    const double mean_s = static_cast<double>(max_16stripe_sum_bytes) / (16.0 * static_cast<double>(kSb));
    std::printf("  - Flat-T16 3,160-pair worst-pair read: static %.7fS -> 16-stripe rotated %.7fS (exact 2495/128)!\n",
                static_cast<double>(max_static_bytes) / static_cast<double>(kSb), mean_s);
}

} // namespace

int main() {
    test_w6_1_retired_and_wire_contracts();
    test_w6_2_exhaustive_mr();
    test_w6_3_ec_wide_k_multi_isa();
    test_w6_4_circular_interleaved_bursts();
    test_w6_5_flat_t16_slot_rotation();
    std::printf("ALL WAVE-6 MR-LRC & FLAT-T16 TESTS PASSED (%u assertions verified)!\n", g_checks);
    return 0;
}
