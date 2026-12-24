/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * test_lrc_d0.cpp — Exhaustive Verification Suite for Track D (D0 + D1 + D2)
 * Unified Anti-Greedy LRC Engine & Optimization Arena.
 *
 * Covers ALL 14 Track D variants (5 active v1.0 profiles + 9 side-by-side
 * ARENA-PROMOTE challengers), exact Part 1 & Part 2 golden KATs & SHA-256
 * digests, None-poisoned sub-packet repair contracts, 251,895-orbit FROB16
 * canonical C_j transport, 6-ISA live differential parity, and the Mandatory
 * E-15 Security Gate (including pre-read auth rejection, syndrome==0 forgery,
 * and Part 1 + Part 2 silent-miscorrection witness rejection).
 */

#include "core/lynx_internal.hpp"
#include "integrity/lynx_sha256.hpp"
#include "profiles/lrc/lrc_arena.hpp"
#include "profiles/lrc/lrc_internal.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace lynx_internal;
using namespace lynx_internal::lrc;

static uint32_t g_checks = 0u;

void check_impl(bool cond, const char* expr, int line) noexcept {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_lrc_d0.cpp:%d]: %s\n", line, expr);
        std::abort();
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

/* Deterministic xorshift64* PRNG for reproducible stripe generation */
struct Prng {
    uint64_t state;
    explicit Prng(uint64_t seed) noexcept : state(seed) {}
    uint64_t next_u64() noexcept {
        uint64_t x = state;
        x ^= x >> 12u;
        x ^= x << 25u;
        x ^= x >> 27u;
        state = x;
        return x * UINT64_C(2685821657736338717);
    }
    uint8_t next_u8() noexcept {
        return static_cast<uint8_t>(next_u64() & 0xFFu);
    }
    uint16_t next_u16() noexcept {
        return static_cast<uint16_t>(next_u64() & 0xFFFFu);
    }
    void fill(uint8_t* dst, std::size_t n) noexcept {
        for (std::size_t i = 0u; i < n; ++i) {
            dst[i] = next_u8();
        }
    }
};

/* Collect all host-supported ISAs for live multi-ISA differential testing */
std::vector<lynx_isa_t> supported_host_isas() {
    std::vector<lynx_isa_t> out;
    static const lynx_isa_t kAll[] = {
        LYNX_ISA_SCALAR,
        LYNX_ISA_SSSE3,
        LYNX_ISA_AVX2,
        LYNX_ISA_AVX2_GFNI,
        LYNX_ISA_AVX512,
        LYNX_ISA_AVX512_GFNI
    };
    for (std::size_t i = 0u; i < sizeof(kAll) / sizeof(kAll[0]); ++i) {
        if (isa_is_supported(kAll[i]) && kernel_table_for_isa(kAll[i]) != nullptr) {
            out.push_back(kAll[i]);
        }
    }
    return out;
}

/* Build full stripe (data + local + global) under SCALAR, then verify 6-ISA differential parity */
struct StripeBuf {
    std::vector<std::vector<uint8_t>> shards;
    std::size_t shard_bytes = 0u;

    void init(const LrcPlan& plan, std::size_t sb, uint64_t seed) {
        shard_bytes = sb;
        shards.assign(plan.n, std::vector<uint8_t>(sb, 0u));
        Prng rng(seed);
        for (uint32_t d = 0u; d < plan.k; ++d) {
            rng.fill(shards[d].data(), sb);
        }
        std::vector<const uint8_t*> d_ptrs(plan.k);
        std::vector<uint8_t*> l_ptrs(plan.l);
        std::vector<uint8_t*> g_ptrs(plan.r);
        for (uint32_t d = 0u; d < plan.k; ++d) { d_ptrs[d] = shards[d].data(); }
        for (uint32_t g = 0u; g < plan.l; ++g) { l_ptrs[g] = shards[plan.k + g].data(); }
        for (uint32_t j = 0u; j < plan.r; ++j) { g_ptrs[j] = shards[plan.k + plan.l + j].data(); }

        const std::size_t ws_enc = lrc_workspace_bytes(&plan, LRC_OP_ENCODE, sb);
        const std::size_t ws_ver = lrc_workspace_bytes(&plan, LRC_OP_VERIFY, sb);
        std::vector<uint8_t> ws(ws_enc > ws_ver ? ws_enc : ws_ver, 0xCCu);
        const KernelTable* kt_sc = kernel_table_for_isa(LYNX_ISA_SCALAR);
        CHECK(kt_sc != nullptr);
        CHECK(lrc_encode(&plan, kt_sc, d_ptrs.data(), l_ptrs.data(), g_ptrs.data(), sb, ws.data(), ws.size()) == LYNX_SUCCESS);

        std::vector<const uint8_t*> all_ptrs(plan.n);
        for (uint32_t i = 0u; i < plan.n; ++i) { all_ptrs[i] = shards[i].data(); }
        CHECK(lrc_verify(&plan, kt_sc, all_ptrs.data(), sb, ws.data(), ws.size()) == LYNX_SUCCESS);
    }
};

void verify_multi_isa_encode_and_decode(
    const LrcPlan&                plan,
    std::size_t                   shard_bytes,
    const std::vector<uint32_t>&  erased_nodes,
    uint64_t                      seed) {
    StripeBuf ref;
    ref.init(plan, shard_bytes, seed);

    const std::vector<lynx_isa_t> isas = supported_host_isas();
    const std::size_t ws_enc = lrc_workspace_bytes(&plan, LRC_OP_ENCODE, shard_bytes);
    const std::size_t ws_ver = lrc_workspace_bytes(&plan, LRC_OP_VERIFY, shard_bytes);
    const std::size_t ws_dec = lrc_workspace_bytes(&plan, LRC_OP_DECODE, shard_bytes);
    std::size_t ws_max = ws_enc;
    if (ws_ver > ws_max) { ws_max = ws_ver; }
    if (ws_dec > ws_max) { ws_max = ws_dec; }
    std::vector<uint8_t> ws(ws_max, 0x5Au);

    std::vector<const uint8_t*> d_ptrs(plan.k);
    for (uint32_t d = 0u; d < plan.k; ++d) { d_ptrs[d] = ref.shards[d].data(); }

    for (std::size_t ii = 0u; ii < isas.size(); ++ii) {
        const KernelTable* kt = kernel_table_for_isa(isas[ii]);
        CHECK(kt != nullptr);
        /* 1. Encode differential against SCALAR */
        std::vector<std::vector<uint8_t>> loc_out(plan.l, std::vector<uint8_t>(shard_bytes, 0xEEu));
        std::vector<std::vector<uint8_t>> glob_out(plan.r, std::vector<uint8_t>(shard_bytes, 0xDDu));
        std::vector<uint8_t*> lp(plan.l);
        std::vector<uint8_t*> gp(plan.r);
        for (uint32_t g = 0u; g < plan.l; ++g) { lp[g] = loc_out[g].data(); }
        for (uint32_t j = 0u; j < plan.r; ++j) { gp[j] = glob_out[j].data(); }

        CHECK(lrc_encode(&plan, kt, d_ptrs.data(), lp.data(), gp.data(), shard_bytes, ws.data(), ws.size()) == LYNX_SUCCESS);
        for (uint32_t g = 0u; g < plan.l; ++g) {
            CHECK(loc_out[g] == ref.shards[plan.k + g]);
        }
        for (uint32_t j = 0u; j < plan.r; ++j) {
            CHECK(glob_out[j] == ref.shards[plan.k + plan.l + j]);
        }

        /* 2. Verify passes on clean stripe, fails on 1-bit corruption */
        std::vector<const uint8_t*> all_ptrs(plan.n);
        for (uint32_t i = 0u; i < plan.n; ++i) { all_ptrs[i] = ref.shards[i].data(); }
        CHECK(lrc_verify(&plan, kt, all_ptrs.data(), shard_bytes, ws.data(), ws.size()) == LYNX_SUCCESS);

        std::vector<uint8_t> flipped = ref.shards[0];
        flipped[shard_bytes - 1u] ^= 0x01u;
        all_ptrs[0] = flipped.data();
        CHECK(lrc_verify(&plan, kt, all_ptrs.data(), shard_bytes, ws.data(), ws.size()) == LYNX_INTEGRITY_FAILURE);
        all_ptrs[0] = ref.shards[0].data();

        /* 3. None-poisoned sub-packet repair & full decode differential */
        LrcRepairPlan rp;
        CHECK(lrc_plan_repair(&plan, erased_nodes.data(), static_cast<uint32_t>(erased_nodes.size()), &rp) == LYNX_SUCCESS);
        const std::size_t pkt_b = shard_bytes / plan.alpha;
        std::vector<const uint8_t*> helper_pkts(static_cast<std::size_t>(plan.n) * plan.alpha, nullptr);
        for (uint32_t nd = 0u; nd < plan.n; ++nd) {
            for (uint32_t ps = 0u; ps < plan.alpha; ++ps) {
                if (rp.helper_mask[nd * plan.alpha + ps] != 0u) {
                    helper_pkts[nd * plan.alpha + ps] = ref.shards[nd].data() + static_cast<std::size_t>(ps) * pkt_b;
                }
            }
        }
        std::vector<std::vector<uint8_t>> rec(erased_nodes.size(), std::vector<uint8_t>(shard_bytes, 0xA5u));
        std::vector<uint8_t*> rec_ptrs(erased_nodes.size());
        for (std::size_t e = 0u; e < erased_nodes.size(); ++e) {
            rec_ptrs[e] = rec[e].data();
        }
        CHECK(lrc_repair_subpackets(
            &plan, kt, erased_nodes.data(), static_cast<uint32_t>(erased_nodes.size()),
            helper_pkts.data(), rec_ptrs.data(), shard_bytes, ws.data(), ws.size()) == LYNX_SUCCESS);
        for (std::size_t e = 0u; e < erased_nodes.size(); ++e) {
            CHECK(rec[e] == ref.shards[erased_nodes[e]]);
        }
    }
}

/* ========================================================================== */
/* Suite 1: Profile 300 (LYNX_PROFILE_LRC_MR_SUMRANK) Golden KATs & 6-ISA Diff        */
/* ========================================================================== */

void test_suite1_profile300() {
    std::printf("[1/8] Testing Profile 300 (Sum-Rank MR-LRC) golden KATs & 6-ISA differential...\n");
    struct UnitKat {
        uint32_t k, l, r;
        uint16_t exp[4];
    };
    static const UnitKat kKats[] = {
        {12u, 2u, 2u, {0x00E7u, 0x0072u, 0u, 0u}},
        {12u, 3u, 2u, {0x003Du, 0x001Fu, 0u, 0u}},
        {16u, 4u, 2u, {0x0050u, 0x00A7u, 0u, 0u}},
        {16u, 2u, 3u, {0xDCF8u, 0x8C42u, 0x8B7Bu, 0u}},
        {16u, 2u, 4u, {0x51EDu, 0xB141u, 0x9CC6u, 0x6D32u}}
    };
    for (std::size_t t = 0u; t < sizeof(kKats) / sizeof(kKats[0]); ++t) {
        LrcPlan plan;
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, kKats[t].k, kKats[t].l, kKats[t].r, nullptr, &plan) == LYNX_SUCCESS);
        const std::size_t sb = plan.symbol_bytes;
        std::vector<std::vector<uint8_t>> d_bufs(plan.k, std::vector<uint8_t>(sb, 0u));
        d_bufs[0][0] = 1u; /* Unit impulse on D_0 */
        std::vector<const uint8_t*> d_ptrs(plan.k);
        for (uint32_t i = 0u; i < plan.k; ++i) { d_ptrs[i] = d_bufs[i].data(); }
        std::vector<std::vector<uint8_t>> l_bufs(plan.l, std::vector<uint8_t>(sb, 0u));
        std::vector<std::vector<uint8_t>> g_bufs(plan.r, std::vector<uint8_t>(sb, 0u));
        std::vector<uint8_t*> l_ptrs(plan.l);
        std::vector<uint8_t*> g_ptrs(plan.r);
        for (uint32_t g = 0u; g < plan.l; ++g) { l_ptrs[g] = l_bufs[g].data(); }
        for (uint32_t j = 0u; j < plan.r; ++j) { g_ptrs[j] = g_bufs[j].data(); }
        std::vector<uint8_t> ws(lrc_workspace_bytes(&plan, LRC_OP_ENCODE, sb), 0u);
        CHECK(lrc_encode(&plan, nullptr, d_ptrs.data(), l_ptrs.data(), g_ptrs.data(), sb, ws.data(), ws.size()) == LYNX_SUCCESS);
        CHECK(l_bufs[0][0] == 1u);
        for (uint32_t j = 0u; j < plan.r; ++j) {
            const uint16_t got = (sb == 1u)
                ? static_cast<uint16_t>(g_bufs[j][0])
                : static_cast<uint16_t>(g_bufs[j][0] | (static_cast<uint16_t>(g_bufs[j][1]) << 8u));
            CHECK(got == kKats[t].exp[j]);
        }
    }

    // Exercise both fused field widths, including the last vector of an
    // uneven group partition, using exactly the advertised workspace.
    for (uint32_t r : {3u, 4u}) {
        LrcPlan fused;
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 11u, 2u, r, nullptr, &fused) == LYNX_SUCCESS);
        verify_multi_isa_encode_and_decode(fused, 16384u, {13u}, 1220u + r);
    }
    for (uint32_t r : {2u, 3u}) {
        LrcPlan fused;
        CHECK(lrc_plan_init(LRC_VAR_P311_MR2_GF8, 16u, 2u, r, nullptr, &fused) == LYNX_SUCCESS);
        verify_multi_isa_encode_and_decode(fused, 8192u, {0u}, 1320u + r);
        verify_multi_isa_encode_and_decode(fused, 64u, {0u}, 1340u + r);
    }

    /* Multi-ISA differential on (12,2,2), (16,2,4), and (32,4,4) */
    {
        LrcPlan p12;
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 12u, 2u, 2u, nullptr, &p12) == LYNX_SUCCESS);
        verify_multi_isa_encode_and_decode(p12, 320u, {0u, 1u, 6u, 13u}, 1001u);
    }
    {
        LrcPlan p32;
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 32u, 4u, 4u, nullptr, &p32) == LYNX_SUCCESS);
        /* Maximal 8-loss MR pattern: 2 in each of 4 groups */
        verify_multi_isa_encode_and_decode(p32, 320u, {0u, 3u, 8u, 11u, 16u, 34u, 24u, 35u}, 1002u);
        /* Maximal 6-loss pattern: 5 in group 0 + 1 in group 2 */
        verify_multi_isa_encode_and_decode(p32, 320u, {0u, 1u, 2u, 3u, 32u, 19u}, 1003u);
    }
}

/* ========================================================================== */
/* Suite 2: Profile 301 (Cauchy Opt-Dist) & Retired LRC Variant Rejection     */
/* ========================================================================== */

void test_suite2_profile301_and_retired() {
    std::printf("[2/6] Testing Profiles 311/312 (Exact-MR GF(2^8)) & retired LRC variant rejection (incl. 301)...\n");
    {
        LrcPlan p311_20, p311_12, p312_21;
        CHECK(lrc_plan_init(LRC_VAR_P311_MR2_GF8, 20u, 2u, 3u, nullptr, &p311_20) == LYNX_SUCCESS);
        CHECK(p311_20.distance == 5u);
        verify_multi_isa_encode_and_decode(p311_20, 256u, {0u, 1u, 2u, 10u, 11u}, 2001u);

        CHECK(lrc_plan_init(LRC_VAR_P311_MR2_GF8, 12u, 2u, 2u, nullptr, &p311_12) == LYNX_SUCCESS);
        CHECK(p311_12.distance == 4u);
        verify_multi_isa_encode_and_decode(p311_12, 256u, {0u, 1u, 6u, 13u}, 2002u);

        CHECK(lrc_plan_init(LRC_VAR_P312_MR3_GF8, 21u, 3u, 3u, nullptr, &p312_21) == LYNX_SUCCESS);
        CHECK(p312_21.distance == 5u);
        verify_multi_isa_encode_and_decode(p312_21, 256u, {0u, 1u, 7u, 8u, 14u, 15u}, 2003u);

        /* Exceeding global excess > r=3 must fail with LYNX_UNCORRECTABLE */
        const uint32_t over_er[6] = {0u, 1u, 2u, 3u, 10u, 11u}; /* excess 3 + 1 = 4 > r = 3 */
        LrcRepairPlan rp;
        CHECK(lrc_plan_repair(&p311_20, over_er, 6u, &rp) == LYNX_UNCORRECTABLE);
    }

    /* All retired variants (incl. 301..310) and arena challengers (1001..1009) return LYNX_UNSUPPORTED */
    static const uint32_t kRetiredVariants[] = {
        301u, 302u, 303u, 304u, 305u, 306u, 307u, 308u, 309u, 310u,
        1001u, 1002u, 1003u, 1004u, 1005u, 1006u, 1007u, 1008u, 1009u
    };
    for (std::size_t i = 0u; i < sizeof(kRetiredVariants) / sizeof(kRetiredVariants[0]); ++i) {
        LrcPlan retired{};
        CHECK(lrc_plan_init(static_cast<LrcArenaVariant>(kRetiredVariants[i]), 16u, 2u, 4u, nullptr, &retired) == LYNX_UNSUPPORTED);
    }
}

/* ========================================================================== */
/* Suite 7: Mandatory E-15 Security Gate & Authenticated Silent-EC Suite      */
/* ========================================================================== */

lynx_integrity_t make_stripe_auth(
    const LrcPlan&    plan,
    const StripeBuf&  st,
    uint64_t          stripe_id,
    uint64_t          gen) {
    std::vector<lynx_ro_t> dro(plan.k);
    for (uint32_t i = 0u; i < plan.k; ++i) {
        dro[i] = {st.shards[i].data(), st.shard_bytes};
    }
    lynx_integrity_t auth;
    std::memset(&auth, 0, sizeof(auth));
    auth.scheme      = LYNX_STRIPE_SHA256;
    auth.stripe_id   = stripe_id;
    auth.generation  = gen;
    CHECK(integrity::compute_stripe_digest(plan.wire_hash, stripe_id, gen, dro.data(), plan.k, st.shard_bytes, &auth.expected_digest) == LYNX_SUCCESS);
    return auth;
}

void test_suite7_e15_security_gate() {
    std::printf("[7/8] Testing Mandatory E-15 Security Gate (pre-read auth, syn==0 forgery, wt-3/4/5 witnesses, VTC)...\n");

    lynx_hash_t wh;
    for (uint32_t i = 0u; i < 32u; ++i) { wh.bytes[i] = static_cast<uint8_t>(0x30u + i); }

    /* 7.1 Pre-read authentication rejection (ZERO payload dereference: caller_shards == nullptr!) */
    {
        LrcPlan p300;
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 32u, 4u, 4u, &wh, &p300) == LYNX_SUCCESS);

        lynx_ec_request_t ec;
        std::memset(&ec, 0, sizeof(ec));
        ec.mode        = LYNX_EC_AUTH_PMDS;
        ec.error_budget = LYNX_EC_MAX_RADIUS;

        lynx_leaf_t leaf;
        std::memset(&leaf, 0, sizeof(leaf));
        lynx_integrity_t leaf_auth;
        std::memset(&leaf_auth, 0, sizeof(leaf_auth));
        leaf_auth.scheme      = LYNX_LEAF_SHA256;
        leaf_auth.leaves      = &leaf;
        leaf_auth.leaf_count  = 1u;

        lynx_ec_result_t rep;
        std::memset(&rep, 0xAB, sizeof(rep));
        const lynx_ec_result_t rep_snap = rep;

        CHECK(lrc_locate_and_correct(&p300, nullptr, &ec, nullptr, nullptr, 0u, nullptr, 64u, &rep, true, nullptr, 0u) == LYNX_AUTH_REQUIRED);
        CHECK(lrc_locate_and_correct(&p300, nullptr, &ec, &leaf_auth, nullptr, 0u, nullptr, 64u, &rep, true, nullptr, 0u) == LYNX_AUTH_REQUIRED);
        CHECK(std::memcmp(&rep, &rep_snap, sizeof(rep)) == 0); /* Zero mutation on error */
    }

    /* 7.2 Profile 300 (32+4+4, d=6): Zero-Search Inverse-Frobenius e=3, e=4 positive healing +
     *     syndrome==0 forgery + Part 1 pure-data weight-5 witness + [1..4]->[5,6] & [1..5]->[6] witnesses! */
    {
        LrcPlan p300;
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 32u, 4u, 4u, &wh, &p300) == LYNX_SUCCESS);
        const std::size_t sb = 64u;
        StripeBuf clean;
        clean.init(p300, sb, 7001u);
        const lynx_integrity_t auth = make_stripe_auth(p300, clean, 42u, 7u);
        std::vector<uint8_t> ws(lrc_workspace_bytes(&p300, LRC_OP_LOCATE_EC, sb), 0u);

        /* (a) Positive Zero-Search Inverse-Frobenius e=4 and e=3 authenticated heal */
        for (uint32_t e_cnt = 3u; e_cnt <= 4u; ++e_cnt) {
            std::vector<std::vector<uint8_t>> work = clean.shards;
            const uint32_t errs[4] = {2u, 11u, 20u, 35u}; /* 1 per group (incl. local XOR 35 in group 3!) */
            for (uint32_t i = 0u; i < e_cnt; ++i) {
                work[errs[i]][0] ^= static_cast<uint8_t>(0x31u + 17u * i);
                work[errs[i]][1] ^= static_cast<uint8_t>(0x85u + 23u * i);
                work[errs[i]][14] ^= static_cast<uint8_t>(0x19u + 7u * i);
            }
            std::vector<lynx_rw_t> rw(p300.n);
            for (uint32_t i = 0u; i < p300.n; ++i) { rw[i] = {work[i].data(), sb}; }
            lynx_ec_request_t ec;
            std::memset(&ec, 0, sizeof(ec));
            ec.mode        = LYNX_EC_AUTH_PMDS;
            ec.error_budget = LYNX_EC_MAX_RADIUS;
            lynx_ec_result_t rep;
            std::memset(&rep, 0, sizeof(rep));
            CHECK(lrc_locate_and_correct(&p300, nullptr, &ec, &auth, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep.errors == e_cnt && rep.authenticated == 1u);
            for (uint32_t i = 0u; i < p300.n; ++i) {
                CHECK(work[i] == clean.shards[i]);
            }
        }

        /* (b) Part 1 Pure-Data Weight-5 < d=6 Silent Miscorrection Witness on 300 32+4+4!
         *     Build exact weight-9 pure-data codeword supported on {(0,1..3), (1,1..2), (2,1..2), (3,1..2)}. */
        uint16_t m4[16], inv4[16];
        uint16_t rhs4[4];
        const uint32_t d_cols[5][2] = {
            {0u, 1u}, {0u, 2u}, {8u, 9u}, {16u, 17u}, {24u, 25u}
        };
        for (uint32_t r = 0u; r < 4u; ++r) {
            for (uint32_t c = 0u; c < 4u; ++c) {
                m4[r * 4u + c] = static_cast<uint16_t>(p300.c16[r][d_cols[c][0]] ^ p300.c16[r][d_cols[c][1]]);
            }
            rhs4[r] = static_cast<uint16_t>(p300.c16[r][d_cols[4][0]] ^ p300.c16[r][d_cols[4][1]]);
        }
        CHECK(mat_inv_gf16(m4, inv4, 4u));
        uint16_t sol[4];
        for (uint32_t i = 0u; i < 4u; ++i) {
            uint16_t acc = 0u;
            for (uint32_t j = 0u; j < 4u; ++j) {
                acc = static_cast<uint16_t>(acc ^ gf16_mul_s(inv4[i * 4u + j], rhs4[j]));
            }
            sol[i] = acc;
        }
        const uint16_t u1 = sol[0], u2 = sol[1], v1 = sol[2], v2 = sol[3], v3 = 1u;
        /* Pure-data weight-5 fault F: D1(u1), D2(u2), D9(v1), D17(v2), D25(v3) */
        std::vector<std::vector<uint8_t>> trap5 = clean.shards;
        auto xor16 = [](std::vector<uint8_t>& buf, uint16_t v) {
            buf[0] ^= static_cast<uint8_t>(v & 0xFFu);
            buf[1] ^= static_cast<uint8_t>((v >> 8u) & 0xFFu);
        };
        xor16(trap5[1], u1);
        xor16(trap5[2], u2);
        xor16(trap5[9], v1);
        xor16(trap5[17], v2);
        xor16(trap5[25], v3);
        const std::vector<std::vector<uint8_t>> trap5_snap = trap5;

        std::vector<lynx_rw_t> rw5(p300.n);
        for (uint32_t i = 0u; i < p300.n; ++i) { rw5[i] = {trap5[i].data(), sb}; }
        lynx_ec_request_t ec_pmds;
        std::memset(&ec_pmds, 0, sizeof(ec_pmds));
        ec_pmds.mode        = LYNX_EC_AUTH_PMDS;
        ec_pmds.error_budget = LYNX_EC_MAX_RADIUS;
        lynx_ec_result_t rep5;
        std::memset(&rep5, 0x55, sizeof(rep5));
        const lynx_ec_result_t rep5_snap = rep5;

        /* MUST reject with LYNX_INTEGRITY_FAILURE and 0 bytes mutated (even though parity re-encode would pass!) */
        CHECK(lrc_locate_and_correct(&p300, nullptr, &ec_pmds, &auth, nullptr, 0u, rw5.data(), sb, &rep5, true, ws.data(), ws.size()) == LYNX_INTEGRITY_FAILURE);
        CHECK(trap5 == trap5_snap);
        CHECK(std::memcmp(&rep5, &rep5_snap, sizeof(rep5)) == 0);

        /* (c) syndrome == 0 forged codeword (F ^ C = full weight-9 codeword -> syndrome == 0!) */
        std::vector<std::vector<uint8_t>> forged = trap5;
        xor16(forged[0], static_cast<uint16_t>(u1 ^ u2));
        xor16(forged[8], v1);
        xor16(forged[16], v2);
        xor16(forged[24], v3);
        const std::vector<std::vector<uint8_t>> forged_snap = forged;
        std::vector<const uint8_t*> forged_const(p300.n);
        std::vector<lynx_rw_t> forged_rw(p300.n);
        for (uint32_t i = 0u; i < p300.n; ++i) {
            forged_const[i] = forged[i].data();
            forged_rw[i]    = {forged[i].data(), sb};
        }
        /* Confirm parity verify sees syndrome == 0 */
        CHECK(lrc_verify(&p300, nullptr, forged_const.data(), sb, ws.data(), ws.size()) == LYNX_SUCCESS);
        /* MUST STILL be rejected under BOTH LYNX_EC_AUTH_PMDS AND LYNX_EC_BOUNDED_DISTANCE+auth! */
        CHECK(lrc_locate_and_correct(&p300, nullptr, &ec_pmds, &auth, nullptr, 0u, forged_rw.data(), sb, &rep5, true, ws.data(), ws.size()) == LYNX_INTEGRITY_FAILURE);
        lynx_ec_request_t ec_bdd = ec_pmds;
        ec_bdd.mode = LYNX_EC_BOUNDED_DISTANCE;
        ec_bdd.error_budget = LYNX_EC_MAX_RADIUS;
        CHECK(lrc_locate_and_correct(&p300, nullptr, &ec_bdd, &auth, nullptr, 0u, forged_rw.data(), sb, &rep5, true, ws.data(), ws.size()) == LYNX_INTEGRITY_FAILURE);
        CHECK(forged == forged_snap);

        /* (d) E-15 weight-6 codeword on indices [1, 2, 3, 4, 5, 6] (in Group 0 of d=6 code):
         *     [1..4]->[5,6] (weight-4 fault aliasing weight-2!) AND [1..5]->[6] (weight-5 aliasing weight-1!) */
        uint16_t g4[16], gi4[16], grhs[4];
        for (uint32_t r = 0u; r < 4u; ++r) {
            for (uint32_t c = 0u; c < 4u; ++c) {
                g4[r * 4u + c] = static_cast<uint16_t>(p300.c16[r][1u + c] ^ p300.c16[r][6u]);
            }
            grhs[r] = static_cast<uint16_t>(p300.c16[r][5u] ^ p300.c16[r][6u]);
        }
        CHECK(mat_inv_gf16(g4, gi4, 4u));
        uint16_t cw6[6];
        uint16_t sum5 = 1u;
        cw6[4] = 1u; /* slot 5 */
        for (uint32_t i = 0u; i < 4u; ++i) {
            uint16_t acc = 0u;
            for (uint32_t j = 0u; j < 4u; ++j) {
                acc = static_cast<uint16_t>(acc ^ gf16_mul_s(gi4[i * 4u + j], grhs[j]));
            }
            cw6[i] = acc;
            sum5 = static_cast<uint16_t>(sum5 ^ acc);
        }
        cw6[5] = sum5; /* slot 6 */
        /* Test [1..4] -> [5, 6] AND [1..5] -> [6] under BDD+auth AND AUTH_PMDS */
        for (uint32_t fault_w = 4u; fault_w <= 5u; ++fault_w) {
            std::vector<std::vector<uint8_t>> w6 = clean.shards;
            for (uint32_t i = 0u; i < fault_w; ++i) {
                xor16(w6[1u + i], cw6[i]);
            }
            const auto w6_snap = w6;
            std::vector<lynx_rw_t> rw6(p300.n);
            for (uint32_t i = 0u; i < p300.n; ++i) { rw6[i] = {w6[i].data(), sb}; }
            CHECK(lrc_locate_and_correct(&p300, nullptr, &ec_bdd, &auth, nullptr, 0u, rw6.data(), sb, &rep5, true, ws.data(), ws.size()) == LYNX_INTEGRITY_FAILURE);
            CHECK(lrc_locate_and_correct(&p300, nullptr, &ec_pmds, &auth, nullptr, 0u, rw6.data(), sb, &rep5, true, ws.data(), ws.size()) == LYNX_INTEGRITY_FAILURE);
            CHECK(w6 == w6_snap);
        }
    }

    /* 7.4 Profile 300 (12+2+2, d=4): ALL 49/49 cross-group e=2 authenticated heals! */
    {
        LrcPlan p12;
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 12u, 2u, 2u, &wh, &p12) == LYNX_SUCCESS);
        const std::size_t sb = 32u;
        StripeBuf clean;
        clean.init(p12, sb, 7012u);
        const lynx_integrity_t auth = make_stripe_auth(p12, clean, 12u, 1u);
        std::vector<uint8_t> ws(lrc_workspace_bytes(&p12, LRC_OP_LOCATE_EC, sb), 0u);

        uint32_t ok_49 = 0u;
        for (uint32_t s0 = 0u; s0 < 7u; ++s0) {
            for (uint32_t s1 = 0u; s1 < 7u; ++s1) {
                const uint32_t u0 = group_slot_to_ext(&p12, 0u, s0);
                const uint32_t u1 = group_slot_to_ext(&p12, 1u, s1);
                std::vector<std::vector<uint8_t>> work = clean.shards;
                work[u0][5] ^= static_cast<uint8_t>(1u + s0 * 19u);
                work[u1][5] ^= static_cast<uint8_t>(2u + s1 * 23u);
                std::vector<lynx_rw_t> rw(p12.n);
                for (uint32_t i = 0u; i < p12.n; ++i) { rw[i] = {work[i].data(), sb}; }
                lynx_ec_request_t ec;
                std::memset(&ec, 0, sizeof(ec));
                ec.mode        = LYNX_EC_AUTH_PMDS;
                ec.error_budget = LYNX_EC_MAX_RADIUS;
                lynx_ec_result_t rep;
                std::memset(&rep, 0, sizeof(rep));
                CHECK(lrc_locate_and_correct(&p12, nullptr, &ec, &auth, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 2u && rep.authenticated == 1u);
                CHECK(work == clean.shards);
                ++ok_49;
            }
        }
        CHECK(ok_49 == 49u);
    }

    /* 7.6 Profile 311 (20+2+3, d=5): Clean stripe + mixed (e=2, s=1) AUTH_PMDS locate-only & heal */
    {
        LrcPlan p311;
        CHECK(lrc_plan_init(LRC_VAR_P311_MR2_GF8, 20u, 2u, 3u, &wh, &p311) == LYNX_SUCCESS);
        const std::size_t sb = 64u;
        StripeBuf clean;
        clean.init(p311, sb, 7311u);
        const lynx_integrity_t auth = make_stripe_auth(p311, clean, 311u, 9u);
        std::vector<uint8_t> ws(lrc_workspace_bytes(&p311, LRC_OP_LOCATE_EC, sb), 0u);

        std::vector<std::vector<uint8_t>> clean_copy = clean.shards;
        std::vector<lynx_rw_t> rw_clean(25u);
        for (uint32_t i = 0u; i < 25u; ++i) { rw_clean[i] = {clean_copy[i].data(), sb}; }
        lynx_ec_request_t ec_b, ec_p;
        std::memset(&ec_b, 0, sizeof(ec_b));
        ec_b.mode        = LYNX_EC_BOUNDED_DISTANCE;
        ec_b.error_budget = LYNX_EC_MAX_RADIUS;
        ec_p             = ec_b;
        ec_p.mode        = LYNX_EC_AUTH_PMDS;
        ec_p.error_budget = LYNX_EC_MAX_RADIUS;
        lynx_ec_result_t rep_c;
        std::memset(&rep_c, 0, sizeof(rep_c));
        CHECK(lrc_locate_and_correct(&p311, nullptr, &ec_b, &auth, nullptr, 0u, rw_clean.data(), sb, &rep_c, true, ws.data(), ws.size()) == LYNX_SUCCESS);
        CHECK(rep_c.errors == 0u && rep_c.erasures == 0u && rep_c.authenticated == 1u);
        CHECK(lrc_locate_and_correct(&p311, nullptr, &ec_p, &auth, nullptr, 0u, rw_clean.data(), sb, &rep_c, true, ws.data(), ws.size()) == LYNX_SUCCESS);
        CHECK(rep_c.errors == 0u && rep_c.erasures == 0u && rep_c.authenticated == 1u);

        /* Mixed (e = 2, s = 1) AUTH_PMDS on 20+2+3 (excess 1 <= r - 1 = 2): locate-only first, then heal! */
        std::vector<std::vector<uint8_t>> mix = clean.shards;
        const uint32_t er_s1 = 0u;
        std::memset(mix[er_s1].data(), 0xEE, sb); /* erased garbage in group 0 */
        mix[3][4]  ^= 0x29u;
        mix[12][4] ^= 0xA4u;
        const auto mix_snap = mix;
        std::vector<lynx_rw_t> rw_mix(25u);
        for (uint32_t i = 0u; i < 25u; ++i) { rw_mix[i] = {mix[i].data(), sb}; }
        CHECK(lrc_locate_and_correct(&p311, nullptr, &ec_p, &auth, &er_s1, 1u, rw_mix.data(), sb, &rep_c, false, ws.data(), ws.size()) == LYNX_SUCCESS);
        CHECK(rep_c.errors == 2u && rep_c.erasures == 1u && rep_c.authenticated == 1u);
        CHECK(mix == mix_snap);
        CHECK(lrc_locate_and_correct(&p311, nullptr, &ec_p, &auth, &er_s1, 1u, rw_mix.data(), sb, &rep_c, true, ws.data(), ws.size()) == LYNX_SUCCESS);
        CHECK(rep_c.errors == 2u && rep_c.erasures == 1u && rep_c.authenticated == 1u);
        CHECK(mix == clean.shards);
    }

    /* 7.7 R2 EC Completeness & Security Gate Regressions ([D-R1-A63-P0-3, P1-1, P1-2, P1-3]) */
    {
        /* (a) Unseeded wire_hash rejected on 300 & 311 */
        LrcPlan p301_s, p300_unseeded, p301_unseeded;
        CHECK(lrc_plan_init(LRC_VAR_P311_MR2_GF8, 16u, 2u, 3u, &wh, &p301_s) == LYNX_SUCCESS);
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 12u, 2u, 2u, nullptr, &p300_unseeded) == LYNX_SUCCESS);
        CHECK(lrc_plan_init(LRC_VAR_P311_MR2_GF8, 16u, 2u, 3u, nullptr, &p301_unseeded) == LYNX_SUCCESS);

        lynx_integrity_t dummy_auth;
        std::memset(&dummy_auth, 0, sizeof(dummy_auth));
        dummy_auth.scheme      = LYNX_STRIPE_SHA256;

        lynx_ec_request_t ec_pmds;
        std::memset(&ec_pmds, 0, sizeof(ec_pmds));
        ec_pmds.mode        = LYNX_EC_AUTH_PMDS;
        ec_pmds.error_budget = LYNX_EC_MAX_RADIUS;

        lynx_ec_request_t ec_bdd = ec_pmds;
        ec_bdd.mode = LYNX_EC_BOUNDED_DISTANCE;
        ec_bdd.error_budget = LYNX_EC_MAX_RADIUS;

        CHECK(lrc_locate_and_correct(&p301_s, nullptr, &ec_pmds, &dummy_auth, nullptr, 0u, nullptr, 64u, nullptr, true, nullptr, 0u) == LYNX_INVALID_ARGUMENT);

        /* [D-R2-P1-5]: Genuine valid shards/workspace/report + auth over zero wire_hash:
         * unseeded plan MUST reject with LYNX_INVALID_ARGUMENT vs seeded plan returning LYNX_SUCCESS! */
        {
            const std::size_t usb = 64u;
            LrcPlan p300_seeded;
            CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 12u, 2u, 2u, &wh, &p300_seeded) == LYNX_SUCCESS);
            for (uint32_t bi = 0u; bi < 32u; ++bi) {
                CHECK(p300_unseeded.wire_hash.bytes[bi] == 0u);
                CHECK(p301_unseeded.wire_hash.bytes[bi] == 0u);
            }

            StripeBuf st300_u, st301_u;
            st300_u.init(p300_unseeded, usb, 7690u);
            st301_u.init(p301_unseeded, usb, 7691u);
            const lynx_integrity_t auth300_zero = make_stripe_auth(p300_unseeded, st300_u, 7690u, 1u);
            const lynx_integrity_t auth300_seed = make_stripe_auth(p300_seeded, st300_u, 7690u, 1u);
            const lynx_integrity_t auth301_zero = make_stripe_auth(p301_unseeded, st301_u, 7691u, 1u);
            const lynx_integrity_t auth301_seed = make_stripe_auth(p301_s, st301_u, 7691u, 1u);

            std::vector<lynx_rw_t> rw300_u(p300_unseeded.n), rw301_u(p301_unseeded.n);
            for (uint32_t i = 0u; i < p300_unseeded.n; ++i) { rw300_u[i] = {st300_u.shards[i].data(), usb}; }
            for (uint32_t i = 0u; i < p301_unseeded.n; ++i) { rw301_u[i] = {st301_u.shards[i].data(), usb}; }
            std::vector<uint8_t> ws300_u(lrc_workspace_bytes(&p300_unseeded, LRC_OP_LOCATE_EC, usb), 0u);
            std::vector<uint8_t> ws301_u(lrc_workspace_bytes(&p301_unseeded, LRC_OP_LOCATE_EC, usb), 0u);
            lynx_ec_result_t rep_u{};

            CHECK(lrc_locate_and_correct(&p300_unseeded, nullptr, &ec_pmds, &auth300_zero, nullptr, 0u, rw300_u.data(), usb, &rep_u, true, ws300_u.data(), ws300_u.size()) == LYNX_INVALID_ARGUMENT);
            CHECK(lrc_locate_and_correct(&p300_unseeded, nullptr, &ec_bdd, &auth300_zero, nullptr, 0u, rw300_u.data(), usb, &rep_u, true, ws300_u.data(), ws300_u.size()) == LYNX_INVALID_ARGUMENT);
            CHECK(lrc_locate_and_correct(&p301_unseeded, nullptr, &ec_bdd, &auth301_zero, nullptr, 0u, rw301_u.data(), usb, &rep_u, true, ws301_u.data(), ws301_u.size()) == LYNX_INVALID_ARGUMENT);

            /* Positive contrast on seeded plans with matching non-zero wire_hash digests */
            CHECK(lrc_locate_and_correct(&p300_seeded, nullptr, &ec_pmds, &auth300_seed, nullptr, 0u, rw300_u.data(), usb, &rep_u, true, ws300_u.data(), ws300_u.size()) == LYNX_SUCCESS);
            CHECK(lrc_locate_and_correct(&p300_seeded, nullptr, &ec_bdd, &auth300_seed, nullptr, 0u, rw300_u.data(), usb, &rep_u, true, ws300_u.data(), ws300_u.size()) == LYNX_SUCCESS);
            CHECK(lrc_locate_and_correct(&p301_s, nullptr, &ec_bdd, &auth301_seed, nullptr, 0u, rw301_u.data(), usb, &rep_u, true, ws301_u.data(), ws301_u.size()) == LYNX_SUCCESS);
        }

        /* (b) Pre-read auth ordering: invalid arguments MUST NOT mask LYNX_AUTH_REQUIRED! */
        lynx_ec_result_t bad_rep;
        std::memset(&bad_rep, 0, sizeof(bad_rep));
        LrcPlan p300_s;
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 32u, 4u, 4u, &wh, &p300_s) == LYNX_SUCCESS);
        CHECK(lrc_locate_and_correct(&p300_s, nullptr, &ec_pmds, nullptr, nullptr, 0u, nullptr, 64u, &bad_rep, true, nullptr, 0u) == LYNX_AUTH_REQUIRED);

        /* (c) Disjoint-offset multi-disk errors (300 e=4, 305 e=3, 308 e=3) via Vandermonde basis probes */
        {
            const std::size_t sb = 64u;
            StripeBuf clean;
            clean.init(p300_s, sb, 7701u);
            const lynx_integrity_t auth = make_stripe_auth(p300_s, clean, 7701u, 1u);
            std::vector<uint8_t> ws(lrc_workspace_bytes(&p300_s, LRC_OP_LOCATE_EC, sb), 0u);

            std::vector<std::vector<uint8_t>> work = clean.shards;
            work[2][0]  ^= 0x53u; /* D2 @ sym 0 */
            work[11][2] ^= 0x9Au; /* D11 @ sym 1 */
            work[20][4] ^= 0xC1u; /* D20 @ sym 2 */
            work[35][6] ^= 0x47u; /* L3 @ sym 3 */
            std::vector<lynx_rw_t> rw(p300_s.n);
            for (uint32_t i = 0u; i < p300_s.n; ++i) { rw[i] = {work[i].data(), sb}; }
            lynx_ec_result_t rep{};
            CHECK(lrc_locate_and_correct(&p300_s, nullptr, &ec_pmds, &auth, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep.errors == 4u && rep.authenticated == 1u);
            CHECK(work == clean.shards);

            /* Mixed (e = 2, s = 2) authenticated PMDS on 300 32+4+4 (disjoint offsets + same-group pair!) */
            const uint32_t er2_a[2] = {0u, 8u};
            work = clean.shards;
            std::memset(work[0].data(), 0xCC, sb);
            std::memset(work[8].data(), 0xDD, sb);
            work[16][0] ^= 0x3Eu;
            work[24][4] ^= 0x71u;
            for (uint32_t i = 0u; i < p300_s.n; ++i) { rw[i] = {work[i].data(), sb}; }
            CHECK(lrc_locate_and_correct(&p300_s, nullptr, &ec_pmds, &auth, er2_a, 2u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep.errors == 2u && rep.erasures == 2u && rep.authenticated == 1u);
            CHECK(work == clean.shards);

            const uint32_t er2_b[2] = {0u, 1u};
            work = clean.shards;
            std::memset(work[0].data(), 0xAA, sb);
            std::memset(work[1].data(), 0xBB, sb);
            work[8][0] ^= 0x22u;
            work[9][2] ^= 0x44u;
            for (uint32_t i = 0u; i < p300_s.n; ++i) { rw[i] = {work[i].data(), sb}; }
            CHECK(lrc_locate_and_correct(&p300_s, nullptr, &ec_pmds, &auth, er2_b, 2u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep.errors == 2u && rep.erasures == 2u && rep.authenticated == 1u);
            CHECK(work == clean.shards);

            /* Mixed (e = 3, s = 1) authenticated PMDS on 300 32+4+4 */
            const uint32_t er1_c = 0u;
            work = clean.shards;
            std::memset(work[0].data(), 0xFF, sb);
            work[8][0]  ^= 0x15u;
            work[16][2] ^= 0x29u;
            work[24][4] ^= 0x63u;
            for (uint32_t i = 0u; i < p300_s.n; ++i) { rw[i] = {work[i].data(), sb}; }
            CHECK(lrc_locate_and_correct(&p300_s, nullptr, &ec_pmds, &auth, &er1_c, 1u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep.errors == 3u && rep.erasures == 1u && rep.authenticated == 1u);
            CHECK(work == clean.shards);
        }

        /* (d) 300 (12,2,2) {P0, P1} colliding with {D0, D1}: test BOTH competing digests on exact same corrupted stripe! */
        {
            LrcPlan p12;
            CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 12u, 2u, 2u, &wh, &p12) == LYNX_SUCCESS);
            const std::size_t sb = 32u;
            StripeBuf clean;
            clean.init(p12, sb, 7702u);
            const lynx_integrity_t auth = make_stripe_auth(p12, clean, 7702u, 2u);
            std::vector<uint8_t> ws(lrc_workspace_bytes(&p12, LRC_OP_LOCATE_EC, sb), 0u);

            /* Construct competing valid codeword clean_b differing on {D0=1, D1=1, P0=c0^c1, P1=c0^c1} */
            StripeBuf clean_b = clean;
            clean_b.shards[0][0]  ^= 1u;
            clean_b.shards[1][0]  ^= 1u;
            clean_b.shards[14][0] ^= static_cast<uint8_t>(p12.c8[0][0] ^ p12.c8[0][1]);
            clean_b.shards[15][0] ^= static_cast<uint8_t>(p12.c8[1][0] ^ p12.c8[1][1]);
            std::vector<const uint8_t*> cb_ptrs(p12.n);
            for (uint32_t i = 0u; i < p12.n; ++i) { cb_ptrs[i] = clean_b.shards[i].data(); }
            CHECK(lrc_verify(&p12, nullptr, cb_ptrs.data(), sb, ws.data(), ws.size()) == LYNX_SUCCESS);
            const lynx_integrity_t auth_b = make_stripe_auth(p12, clean_b, 7702u, 2u);

            /* Single ambiguous stripe: equals clean+{P0,P1} AND equals clean_b+{D0,D1}! */
            std::vector<std::vector<uint8_t>> ambig = clean.shards;
            ambig[14][0] ^= static_cast<uint8_t>(p12.c8[0][0] ^ p12.c8[0][1]);
            ambig[15][0] ^= static_cast<uint8_t>(p12.c8[1][0] ^ p12.c8[1][1]);

            std::vector<std::vector<uint8_t>> work = ambig;
            std::vector<lynx_rw_t> rw(p12.n);
            for (uint32_t i = 0u; i < p12.n; ++i) { rw[i] = {work[i].data(), sb}; }
            lynx_ec_result_t rep{};
            CHECK(lrc_locate_and_correct(&p12, nullptr, &ec_pmds, &auth, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep.errors == 2u && rep.authenticated == 1u && work == clean.shards);

            work = ambig;
            for (uint32_t i = 0u; i < p12.n; ++i) { rw[i] = {work[i].data(), sb}; }
            CHECK(lrc_locate_and_correct(&p12, nullptr, &ec_pmds, &auth_b, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep.errors == 2u && rep.authenticated == 1u && work == clean_b.shards);
        }

        /* (h) R3 [D-R2-P1-4] & [P2 #2]: Project-first basis saturation, Generalized MK & Complete Mixed e = 3 */
        {
            lynx_ec_result_t rep{};

            /* 1. (#2699) 300 (k=80, l=10, r=4): s=8 erased local parities L0..L7 in lanes 0..7 (verified rank 8!) + e=1 on L8 in lane 8 */
            {
                LrcPlan p10;
                CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 80u, 10u, 4u, &wh, &p10) == LYNX_SUCCESS);
                const std::size_t sb = 32u; /* 16 GF16 symbol lanes */
                StripeBuf clean;
                clean.init(p10, sb, 7801u);
                const uint32_t er8[8] = {80u, 81u, 82u, 83u, 84u, 85u, 86u, 87u};
                /* Verify deterministically that lanes 0..7 of erased L0..L7 have exact full rank 8 (saturating raw basis!) */
                uint16_t er8_mat[64], er8_inv[64];
                for (uint32_t i = 0u; i < 8u; ++i) {
                    for (uint32_t lane = 0u; lane < 8u; ++lane) {
                        er8_mat[i * 8u + lane] = static_cast<uint16_t>(
                            static_cast<uint16_t>(clean.shards[er8[i]][2u * lane]) |
                            (static_cast<uint16_t>(clean.shards[er8[i]][2u * lane + 1u]) << 8u));
                    }
                }
                CHECK(mat_inv_gf16(er8_mat, er8_inv, 8u));
                const lynx_integrity_t auth = make_stripe_auth(p10, clean, 7801u, 1u);
                std::vector<uint8_t> ws(lrc_workspace_bytes(&p10, LRC_OP_LOCATE_EC, sb), 0u);
                std::vector<std::vector<uint8_t>> work = clean.shards;
                for (uint32_t i = 0u; i < 8u; ++i) { std::memset(work[er8[i]].data(), 0xEE, sb); }
                work[88][16] ^= 0x5Au; /* L8 at GF16 lane 8 */
                std::vector<lynx_rw_t> rw(p10.n);
                for (uint32_t i = 0u; i < p10.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&p10, nullptr, &ec_pmds, &auth, er8, 8u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 1u && rep.erasures == 8u && work == clean.shards);
            }

            /* 2. (#2703 PROBE_A) wide300 (34, 17, 2): s=8 singleton erasures + e=1 on D16@byte25 */
            {
                LrcPlan pw;
                CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 34u, 17u, 2u, &wh, &pw) == LYNX_SUCCESS);
                const std::size_t sb = 64u;
                StripeBuf clean;
                clean.init(pw, sb, 7802u);
                const lynx_integrity_t auth = make_stripe_auth(pw, clean, 7802u, 1u);
                std::vector<uint8_t> ws(lrc_workspace_bytes(&pw, LRC_OP_LOCATE_EC, sb), 0u);
                const uint32_t er8[8] = {0u, 2u, 4u, 6u, 8u, 10u, 12u, 14u};
                std::vector<std::vector<uint8_t>> work = clean.shards;
                for (uint32_t i = 0u; i < 8u; ++i) { std::memset(work[er8[i]].data(), 0xCC, sb); }
                work[16][25] ^= 0x73u;
                std::vector<lynx_rw_t> rw(pw.n);
                for (uint32_t i = 0u; i < pw.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&pw, nullptr, &ec_pmds, &auth, er8, 8u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 1u && rep.erasures == 8u && work == clean.shards);
            }

            /* 3. 300 (32, 4, 4): PROBE_B1/B2 (2+1 intact), #2699 {L0}+{L1,P0,P1} (M1a), M0c {L0}+{D0,P0,P1},
             *    PROBE_D Generalized MK (s=1, e=4), and 4-global pure-global healing (1-lane & 4-lane)! */
            {
                const std::size_t sb = 64u;
                StripeBuf clean;
                clean.init(p300_s, sb, 7803u);
                const lynx_integrity_t auth = make_stripe_auth(p300_s, clean, 7803u, 1u);
                std::vector<uint8_t> ws(lrc_workspace_bytes(&p300_s, LRC_OP_LOCATE_EC, sb), 0u);
                std::vector<lynx_rw_t> rw(p300_s.n);

                /* PROBE_B1 (1-lane) & PROBE_B2 (3-lane): s=1 {D0}, e=3 {D8, D9, D16} */
                const uint32_t er_d0 = 0u;
                std::vector<std::vector<uint8_t>> work = clean.shards;
                std::memset(work[0].data(), 0xAA, sb);
                work[8][0] ^= 0x11u; work[9][0] ^= 0x22u; work[16][0] ^= 0x44u;
                for (uint32_t i = 0u; i < p300_s.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&p300_s, nullptr, &ec_pmds, &auth, &er_d0, 1u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 3u && rep.erasures == 1u && work == clean.shards);

                work = clean.shards;
                std::memset(work[0].data(), 0xAA, sb);
                work[8][0] ^= 0x11u; work[9][2] ^= 0x22u; work[16][4] ^= 0x44u;
                for (uint32_t i = 0u; i < p300_s.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&p300_s, nullptr, &ec_pmds, &auth, &er_d0, 1u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 3u && rep.erasures == 1u && work == clean.shards);

                /* #2699 M1a: s=1 {L0=32}, e=3 {L1=33, P0=36, P1=37} (intact_cnt == 1, 1-lane) */
                const uint32_t er_l0 = 32u;
                work = clean.shards;
                std::memset(work[32].data(), 0xBB, sb);
                work[33][0] ^= 0x35u; work[36][0] ^= 0x7Au; work[37][0] ^= 0x91u;
                for (uint32_t i = 0u; i < p300_s.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&p300_s, nullptr, &ec_pmds, &auth, &er_l0, 1u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 3u && rep.erasures == 1u && work == clean.shards);

                /* M0c: s=1 {L0=32}, e=3 {D0, P0=36, P1=37} (intact_cnt == 0, 3 in pool, 1-lane) */
                work = clean.shards;
                std::memset(work[32].data(), 0xBB, sb);
                work[0][0] ^= 0x29u; work[36][0] ^= 0x61u; work[37][0] ^= 0xC4u;
                for (uint32_t i = 0u; i < p300_s.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&p300_s, nullptr, &ec_pmds, &auth, &er_l0, 1u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 3u && rep.erasures == 1u && work == clean.shards);

                /* PROBE_D (Generalized MK): s=1 {D0}, e=4 {D1@0, D8@4, D16@8, D24@12} (rank 4, Delta=1 <= 3) */
                work = clean.shards;
                std::memset(work[0].data(), 0xDD, sb);
                work[1][0] ^= 0x51u; work[8][4] ^= 0x62u; work[16][8] ^= 0x73u; work[24][12] ^= 0x84u;
                for (uint32_t i = 0u; i < p300_s.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&p300_s, nullptr, &ec_pmds, &auth, &er_d0, 1u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 4u && rep.erasures == 1u && work == clean.shards);

                /* P2 #2: 4-global pure-global healing (1-lane Case D1 AND 4-lane Generalized MK) */
                work = clean.shards;
                work[36][0] ^= 0x1Au; work[37][0] ^= 0x2Bu; work[38][0] ^= 0x3Cu; work[39][0] ^= 0x4Du;
                for (uint32_t i = 0u; i < p300_s.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&p300_s, nullptr, &ec_pmds, &auth, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 4u && rep.erasures == 0u && work == clean.shards);

                work = clean.shards;
                work[36][0] ^= 0x1Au; work[37][2] ^= 0x2Bu; work[38][4] ^= 0x3Cu; work[39][6] ^= 0x4Du;
                for (uint32_t i = 0u; i < p300_s.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&p300_s, nullptr, &ec_pmds, &auth, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 4u && rep.erasures == 0u && work == clean.shards);
            }

            /* 4. (#2703 PROBE_C) 300 (16, 2, 4): s=1 {D0}, e=3 {D1, D8, D9} (1-lane M1b AND zero-agg M0b) */
            {
                LrcPlan p16;
                CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 16u, 2u, 4u, &wh, &p16) == LYNX_SUCCESS);
                const std::size_t sb = 64u;
                StripeBuf clean;
                clean.init(p16, sb, 7804u);
                const lynx_integrity_t auth = make_stripe_auth(p16, clean, 7804u, 1u);
                std::vector<uint8_t> ws(lrc_workspace_bytes(&p16, LRC_OP_LOCATE_EC, sb), 0u);
                std::vector<lynx_rw_t> rw(p16.n);
                const uint32_t er_d0 = 0u;

                /* Nonzero-agg in intact G1 -> M1b */
                std::vector<std::vector<uint8_t>> work = clean.shards;
                std::memset(work[0].data(), 0xCC, sb);
                work[1][0] ^= 0x33u; work[8][0] ^= 0x55u; work[9][0] ^= 0xAAu;
                for (uint32_t i = 0u; i < p16.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&p16, nullptr, &ec_pmds, &auth, &er_d0, 1u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 3u && rep.erasures == 1u && work == clean.shards);

                /* Zero-agg in intact G1 -> M0b */
                work = clean.shards;
                std::memset(work[0].data(), 0xCC, sb);
                work[1][0] ^= 0x33u; work[8][0] ^= 0x77u; work[9][0] ^= 0x77u;
                for (uint32_t i = 0u; i < p16.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&p16, nullptr, &ec_pmds, &auth, &er_d0, 1u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 3u && rep.erasures == 1u && work == clean.shards);
            }

            /* 6. R4 [D-R3-P1-1]: Profile 300 (34, 17, 2) (r == 2) rank-1 e=3 (mixed s=1 AND unprojected s=0!) */
            {
                LrcPlan pr2;
                CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 34u, 17u, 2u, &wh, &pr2) == LYNX_SUCCESS);
                const std::size_t sb = 32u;
                StripeBuf clean;
                clean.init(pr2, sb, 7806u);
                const lynx_integrity_t auth = make_stripe_auth(pr2, clean, 7806u, 1u);
                std::vector<uint8_t> ws(lrc_workspace_bytes(&pr2, LRC_OP_LOCATE_EC, sb), 0u);
                std::vector<lynx_rw_t> rw(pr2.n);

                /* Mixed (s=1, e=3) rank-1: S={L0=34}, E={L1=35, L2=36, L3=37} all at lane 0 (Delta=0 <= 1) */
                const uint32_t er_l0 = 34u;
                std::vector<std::vector<uint8_t>> work = clean.shards;
                std::memset(work[34].data(), 0xAA, sb);
                work[35][0] ^= 0x31u; work[36][0] ^= 0x52u; work[37][0] ^= 0x73u;
                for (uint32_t i = 0u; i < pr2.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&pr2, nullptr, &ec_pmds, &auth, &er_l0, 1u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 3u && rep.erasures == 1u && work == clean.shards);

                /* Unprojected (s=0, e=3) rank-1 Case A: {L1=35, L2=36, L3=37} (Delta=0 <= 1) */
                work = clean.shards;
                work[35][0] ^= 0x31u; work[36][0] ^= 0x52u; work[37][0] ^= 0x73u;
                for (uint32_t i = 0u; i < pr2.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&pr2, nullptr, &ec_pmds, &auth, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 3u && rep.erasures == 0u && work == clean.shards);

                /* Unprojected (s=0, e=3) rank-1 Case B1: {L0=34, L1=35, P0=51} (Delta=1 <= 1) */
                work = clean.shards;
                work[34][0] ^= 0x25u; work[35][0] ^= 0x49u; work[51][0] ^= 0x8Du;
                for (uint32_t i = 0u; i < pr2.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&pr2, nullptr, &ec_pmds, &auth, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 3u && rep.erasures == 0u && work == clean.shards);

                /* Unprojected (s=0, e=3) rank-1 Case B2 (nonzero-agg 1+2): {D0, D1, L1=35} (Delta=1 <= 1) */
                work = clean.shards;
                work[0][0] ^= 0x19u; work[1][0] ^= 0x4Au; work[35][0] ^= 0x7Bu;
                for (uint32_t i = 0u; i < pr2.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&pr2, nullptr, &ec_pmds, &auth, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 3u && rep.erasures == 0u && work == clean.shards);

                /* Unprojected (s=0, e=3) rank-1 Case C2 (zero-agg 2+1): {D0=0x66, D1=0x66, L1=35} (Delta=1 <= 1) */
                work = clean.shards;
                work[0][0] ^= 0x66u; work[1][0] ^= 0x66u; work[35][0] ^= 0x9Au;
                for (uint32_t i = 0u; i < pr2.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&pr2, nullptr, &ec_pmds, &auth, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 3u && rep.erasures == 0u && work == clean.shards);
            }

            /* 7. R4 [D-R3-P1-2]: Wide Profile 300 (50, 25, 2) (m_rows = 27 > 24):
             *    pure erasure s=25, mixed s=25 + e=1, and Generalized MK s=17 + e=8 (m=25 > 24)! */
            {
                LrcPlan p50;
                CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 50u, 25u, 2u, &wh, &p50) == LYNX_SUCCESS);
                const std::size_t sb = 32u; /* 16 GF16 symbol lanes */
                StripeBuf clean;
                clean.init(p50, sb, 7807u);
                const lynx_integrity_t auth = make_stripe_auth(p50, clean, 7807u, 1u);
                std::vector<uint8_t> ws(lrc_workspace_bytes(&p50, LRC_OP_LOCATE_EC, sb), 0u);
                std::vector<lynx_rw_t> rw(p50.n);

                /* (a) Pure erasure s = 25, e = 0: S = {L0..L24} = {50..74} */
                uint32_t er25[25];
                std::vector<std::vector<uint8_t>> work = clean.shards;
                for (uint32_t i = 0u; i < 25u; ++i) {
                    er25[i] = 50u + i;
                    std::memset(work[er25[i]].data(), 0xBB, sb);
                }
                for (uint32_t i = 0u; i < p50.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&p50, nullptr, &ec_pmds, &auth, er25, 25u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 0u && rep.erasures == 25u && rep.rank == 25u && work == clean.shards);

                /* (b) Mixed s = 25, e = 1: S = {L0..L24}, E = {D0} (Delta = 1 <= 1, m = 26 > 24!) */
                work = clean.shards;
                for (uint32_t i = 0u; i < 25u; ++i) { std::memset(work[er25[i]].data(), 0xCC, sb); }
                work[0][6] ^= 0xA3u;
                for (uint32_t i = 0u; i < p50.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&p50, nullptr, &ec_pmds, &auth, er25, 25u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 1u && rep.erasures == 25u && rep.rank == 26u && work == clean.shards);

                /* (c) Generalized MK s = 17, e = 8: S = {L0..L16}, E = {L17..L24} at 8 distinct lanes (m = 25 > 24!) */
                uint32_t er17[17];
                work = clean.shards;
                for (uint32_t i = 0u; i < 17u; ++i) {
                    er17[i] = 50u + i;
                    std::memset(work[er17[i]].data(), 0xDD, sb);
                }
                for (uint32_t i = 0u; i < 8u; ++i) {
                    work[67u + i][2u * i] ^= static_cast<uint8_t>(0x31u + 7u * i);
                }
                for (uint32_t i = 0u; i < p50.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&p50, nullptr, &ec_pmds, &auth, er17, 17u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 8u && rep.erasures == 17u && rep.rank == 25u && work == clean.shards);
            }
        }
    }
}

/* ========================================================================== */
/* Suite 8: Strict API Boundary, Overlap, Missing-Helper & Zero-Mutation      */
/* ========================================================================== */

void test_suite8_api_negative() {
    std::printf("[4/6] Testing API boundaries, overlap detection, workspace checks & zero-mutation...\n");
    LrcPlan plan;
    CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 16u, 2u, 4u, nullptr, &plan) == LYNX_SUCCESS);
    const std::size_t sb = 64u;
    StripeBuf st;
    st.init(plan, sb, 8001u);

    std::vector<const uint8_t*> d_ptrs(16u);
    for (uint32_t i = 0u; i < 16u; ++i) { d_ptrs[i] = st.shards[i].data(); }
    std::vector<std::vector<uint8_t>> l_out(2u, std::vector<uint8_t>(sb, 0x77u));
    std::vector<std::vector<uint8_t>> g_out(4u, std::vector<uint8_t>(sb, 0x88u));
    uint8_t* lp[2] = {l_out[0].data(), l_out[1].data()};
    uint8_t* gp[4] = {g_out[0].data(), g_out[1].data(), g_out[2].data(), g_out[3].data()};
    std::vector<uint8_t> ws(lrc_workspace_bytes(&plan, LRC_OP_ENCODE, sb), 0u);

    /* 1. Undersized workspace -> LYNX_WORKSPACE_TOO_SMALL & 0 bytes mutated */
    CHECK(lrc_encode(&plan, nullptr, d_ptrs.data(), lp, gp, sb, ws.data(), ws.size() - 1u) == LYNX_WORKSPACE_TOO_SMALL);
    CHECK(l_out[0][0] == 0x77u && g_out[0][0] == 0x88u);

    /* 2. Overlapping output alias -> LYNX_OVERLAP & 0 bytes mutated */
    uint8_t* lp_dup[2] = {l_out[0].data(), l_out[0].data()};
    CHECK(lrc_encode(&plan, nullptr, d_ptrs.data(), lp_dup, gp, sb, ws.data(), ws.size()) == LYNX_OVERLAP);
    CHECK(l_out[0][0] == 0x77u && g_out[0][0] == 0x88u);

    /* 3. Missing required helper packet -> LYNX_NEED_MORE_DATA & 0 bytes mutated */
    const uint32_t er1 = 3u;
    const uint8_t* hp_miss[22];
    std::memset(hp_miss, 0, sizeof(hp_miss));
    for (uint32_t i = 0u; i < 8u; ++i) {
        if (i != 3u) { hp_miss[i] = st.shards[i].data(); }
    }
    /* Deliberately leave local parity hp_miss[16] == nullptr! */
    std::vector<uint8_t> rec(sb, 0x99u);
    uint8_t* recp = rec.data();
    std::vector<uint8_t> ws_r(lrc_workspace_bytes(&plan, LRC_OP_REPAIR_SUBPKT, sb), 0u);
    CHECK(lrc_repair_subpackets(&plan, nullptr, &er1, 1u, hp_miss, &recp, sb, ws_r.data(), ws_r.size()) == LYNX_NEED_MORE_DATA);
    CHECK(rec[0] == 0x99u);

    /* 4. Duplicate erased nodes -> LYNX_INVALID_ARGUMENT */
    LrcRepairPlan rp;
    const uint32_t dup_er[2] = {4u, 4u};
    CHECK(lrc_plan_repair(&plan, dup_er, 2u, &rp) == LYNX_INVALID_ARGUMENT);


    /* 6. Overflow shard_bytes (SIZE_MAX - 63u) rejected cleanly across ALL entry points */
    const std::size_t huge_sb = SIZE_MAX - 63u;
    CHECK(lrc_workspace_bytes(&plan, LRC_OP_ENCODE, huge_sb) == 0u);
    CHECK(lrc_encode(&plan, nullptr, d_ptrs.data(), lp, gp, huge_sb, ws.data(), ws.size()) == LYNX_INVALID_SIZE);
    std::vector<const uint8_t*> all22(22u);
    for (uint32_t i = 0u; i < 22u; ++i) { all22[i] = st.shards[i].data(); }
    CHECK(lrc_verify(&plan, nullptr, all22.data(), huge_sb, ws.data(), ws.size()) == LYNX_INVALID_SIZE);
    lynx_ec_request_t ok_ec;
    std::memset(&ok_ec, 0, sizeof(ok_ec));
    ok_ec.mode        = LYNX_EC_BOUNDED_DISTANCE;
    ok_ec.error_budget = LYNX_EC_MAX_RADIUS;
    std::vector<lynx_rw_t> rw22(22u);
    for (uint32_t i = 0u; i < 22u; ++i) { rw22[i] = {st.shards[i].data(), sb}; }
    CHECK(lrc_locate_and_correct(&plan, nullptr, &ok_ec, nullptr, nullptr, 0u, rw22.data(), huge_sb, nullptr, true, ws.data(), ws.size()) == LYNX_INVALID_SIZE);
    const lynx_integrity_t auth = make_stripe_auth(plan, st, 1u, 1u);
    /* Unseeded plan (wire_hash == nullptr) rejected with LYNX_INVALID_ARGUMENT when auth is passed */
    CHECK(lrc_locate_and_correct(&plan, nullptr, &ok_ec, &auth, nullptr, 0u, rw22.data(), sb, nullptr, true, ws.data(), ws.size()) == LYNX_INVALID_ARGUMENT);

    lynx_hash_t wh8;
    for (uint32_t i = 0u; i < 32u; ++i) { wh8.bytes[i] = static_cast<uint8_t>(0x80u + i); }
    LrcPlan plan_seeded;
    CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 16u, 2u, 4u, &wh8, &plan_seeded) == LYNX_SUCCESS);
    const lynx_integrity_t auth_s = make_stripe_auth(plan_seeded, st, 1u, 1u);
    CHECK(lrc_locate_and_correct(&plan_seeded, nullptr, &ok_ec, &auth_s, nullptr, 0u, rw22.data(), huge_sb, nullptr, true, ws.data(), ws.size()) == LYNX_INVALID_SIZE);

    /* 7. R2 [D-R1-A63-P0-1]: uint32_t geometry wrap rejection + wide l > 16 (34, 17, 2) roundtrip */
    {
        LrcPlan bad_p;
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 0xFFFFFFFFu, 2u, 1u, nullptr, &bad_p) == LYNX_INVALID_GEOMETRY);
        CHECK(lrc_plan_init(LRC_VAR_P311_MR2_GF8, 0xFFFFFFFEu, 2u, 1u, nullptr, &bad_p) == LYNX_INVALID_GEOMETRY);
        CHECK(lrc_plan_init(LRC_VAR_P312_MR3_GF8, 0xFFFFFFFEu, 3u, 1u, nullptr, &bad_p) == LYNX_INVALID_GEOMETRY);

        // Profile 300 maximum group count is reached at 127 data + 127 local + 2 global; 311/312 enforce l==2/3 & k<=20/21.
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 127u, 127u, 2u, &wh8, &bad_p) == LYNX_SUCCESS);
        CHECK(bad_p.group_sizes[126u] == 1u && bad_p.group_starts[126u] == 126u);
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 128u, 128u, 1u, &wh8, &bad_p) == LYNX_INVALID_GEOMETRY);
        CHECK(lrc_plan_init(LRC_VAR_P311_MR2_GF8, 21u, 2u, 3u, &wh8, &bad_p) == LYNX_INVALID_GEOMETRY);
        CHECK(lrc_plan_init(LRC_VAR_P312_MR3_GF8, 22u, 3u, 3u, &wh8, &bad_p) == LYNX_INVALID_GEOMETRY);

        LrcPlan wide300;
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 34u, 17u, 2u, &wh8, &wide300) == LYNX_SUCCESS);
        verify_multi_isa_encode_and_decode(wide300, 64u, {0u, 1u, 20u, 51u}, 8100u);

        /* Wide 300 (34,17,2) e=2 AUTH_PMDS */
        StripeBuf w300_st;
        w300_st.init(wide300, 64u, 8102u);
        const lynx_integrity_t w_auth = make_stripe_auth(wide300, w300_st, 8102u, 1u);
        std::vector<uint8_t> w_ws(lrc_workspace_bytes(&wide300, LRC_OP_LOCATE_EC, 64u), 0u);
        std::vector<std::vector<uint8_t>> w_work = w300_st.shards;
        w_work[3][0]  ^= 0x41u;
        w_work[31][2] ^= 0x82u;
        std::vector<lynx_rw_t> w_rw(wide300.n);
        for (uint32_t i = 0u; i < wide300.n; ++i) { w_rw[i] = {w_work[i].data(), 64u}; }
        lynx_ec_request_t w_ec{};
        w_ec.mode        = LYNX_EC_AUTH_PMDS;
        w_ec.error_budget = LYNX_EC_MAX_RADIUS;
        lynx_ec_result_t w_rep{};
        CHECK(lrc_locate_and_correct(&wide300, nullptr, &w_ec, &w_auth, nullptr, 0u, w_rw.data(), 64u, &w_rep, true, w_ws.data(), w_ws.size()) == LYNX_SUCCESS);
        CHECK(w_rep.errors == 2u && w_work == w300_st.shards);
    }

    /* 8. R2 [D-R1-A63-P0-2]: Complete live-metadata & locate-only pairwise overlap checks */
    {
        const std::size_t ec_ws_need = lrc_workspace_bytes(&plan_seeded, LRC_OP_LOCATE_EC, sb);
        /* Place auth_s INSIDE workspace buffer -> MUST return LYNX_OVERLAP with 0 bytes clobbered! */
        std::vector<uint8_t> big_ws(ec_ws_need + 256u, 0x33u);
        lynx_integrity_t* aliased_auth = static_cast<lynx_integrity_t*>(
            std::memcpy(big_ws.data() + 64u, &auth_s, sizeof(auth_s)));
        const lynx_integrity_t auth_snap = *aliased_auth;

        CHECK(lrc_locate_and_correct(&plan_seeded, nullptr, &ok_ec, aliased_auth, nullptr, 0u, rw22.data(), sb, nullptr, true, big_ws.data(), big_ws.size()) == LYNX_OVERLAP);
        CHECK(std::memcmp(aliased_auth, &auth_snap, sizeof(auth_snap)) == 0);

        /* Locate-only duplicate caller_shards[0].data == caller_shards[1].data -> LYNX_OVERLAP! */
        std::vector<lynx_rw_t> dup_rw = rw22;
        dup_rw[1].data = dup_rw[0].data;
        std::vector<uint8_t> ec_ws(ec_ws_need, 0u);
        CHECK(lrc_locate_and_correct(&plan_seeded, nullptr, &ok_ec, &auth_s, nullptr, 0u, dup_rw.data(), sb, nullptr, false, ec_ws.data(), ec_ws.size()) == LYNX_OVERLAP);

        /* Workspace overlapping pointer array in lrc_encode / lrc_verify -> LYNX_OVERLAP! */
        std::vector<uint8_t> enc_ws(lrc_workspace_bytes(&plan, LRC_OP_ENCODE, sb) + 256u, 0u);
        const uint8_t** aliased_d = static_cast<const uint8_t**>(
            std::memcpy(enc_ws.data() + 64u, d_ptrs.data(), 16u * sizeof(const uint8_t*)));
        CHECK(lrc_encode(&plan, nullptr, aliased_d, lp, gp, sb, enc_ws.data(), enc_ws.size()) == LYNX_OVERLAP);

        std::vector<uint8_t> ver_ws(lrc_workspace_bytes(&plan, LRC_OP_VERIFY, sb) + 256u, 0u);
        const uint8_t** aliased_all = static_cast<const uint8_t**>(
            std::memcpy(ver_ws.data() + 64u, all22.data(), 22u * sizeof(const uint8_t*)));
        CHECK(lrc_verify(&plan, nullptr, aliased_all, sb, ver_ws.data(), ver_ws.size()) == LYNX_OVERLAP);

        /* lrc_measure_write_histogram out_hist overlapping out_max_writes -> LYNX_OVERLAP! */
        uint32_t hist_buf[32]{};
        CHECK(lrc_measure_write_histogram(&plan, true, hist_buf, &hist_buf[0]) == LYNX_OVERLAP);
    }

    /* 9. R2 [D-R1-A63-P1-4] + [P2 #1/#2]: Over-capacity status, P301 16S pair read, order-invariant remote reads */
    {
        /* Distinct in-range 7-node erasure on (16,2,4) (l + r = 6) -> LYNX_UNCORRECTABLE */
        const uint32_t over7[7] = {0u, 1u, 2u, 8u, 9u, 18u, 19u};
        LrcRepairPlan rp_over;
        CHECK(lrc_plan_repair(&plan, over7, 7u, &rp_over) == LYNX_UNCORRECTABLE);

        /* P311 (16, 2, 3) pair {0, 1}: reads minimal 16S (1 global helper, not 3!) & nullptr-poisoned repair succeeds */
        LrcPlan p311_16;
        CHECK(lrc_plan_init(LRC_VAR_P311_MR2_GF8, 16u, 2u, 3u, nullptr, &p311_16) == LYNX_SUCCESS);
        const uint32_t er311[2] = {0u, 1u};
        LrcRepairPlan rp311;
        CHECK(lrc_plan_repair(&p311_16, er311, 2u, &rp311) == LYNX_SUCCESS);
        CHECK(rp311.packets_read == 16u);
        uint32_t p311_glob_helpers = 0u;
        for (uint32_t j = 0u; j < 3u; ++j) {
            p311_glob_helpers += (rp311.helper_mask[18u + j] != 0u) ? 1u : 0u;
        }
        CHECK(p311_glob_helpers == 1u);
        StripeBuf s311;
        s311.init(p311_16, 64u, 8110u);
        const uint8_t* hp311[21]{};
        for (uint32_t nd = 0u; nd < 21u; ++nd) {
            if (rp311.helper_mask[nd] != 0u) { hp311[nd] = s311.shards[nd].data(); }
        }
        std::vector<uint8_t> rec0(64u, 0u), rec1(64u, 0u);
        uint8_t* outs311[2] = {rec0.data(), rec1.data()};
        std::vector<uint8_t> ws311(lrc_workspace_bytes(&p311_16, LRC_OP_REPAIR_SUBPKT, 64u), 0u);
        CHECK(lrc_repair_subpackets(&p311_16, nullptr, er311, 2u, hp311, outs311, 64u, ws311.data(), ws311.size()) == LYNX_SUCCESS);
        CHECK(rec0 == s311.shards[0] && rec1 == s311.shards[1]);

        /* Order-invariant remote_packets_read across 301 & 300 */
        LrcRepairPlan rp_a, rp_b;
        const uint32_t er_mix1[2] = {0u, 18u};
        const uint32_t er_mix2[2] = {18u, 0u};
        CHECK(lrc_plan_repair(&plan, er_mix1, 2u, &rp_a) == LYNX_SUCCESS);
        CHECK(lrc_plan_repair(&plan, er_mix2, 2u, &rp_b) == LYNX_SUCCESS);
        CHECK(rp_a.remote_packets_read == rp_b.remote_packets_read);

        LrcPlan p300_32;
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 32u, 4u, 4u, nullptr, &p300_32) == LYNX_SUCCESS);
        const uint32_t er_d1[2] = {0u, 36u};
        const uint32_t er_d2[2] = {36u, 0u};
        CHECK(lrc_plan_repair(&p300_32, er_d1, 2u, &rp_a) == LYNX_SUCCESS);
        CHECK(lrc_plan_repair(&p300_32, er_d2, 2u, &rp_b) == LYNX_SUCCESS);
        CHECK(rp_a.remote_packets_read == rp_b.remote_packets_read);
    }

    /* 10. R3 [D-R2-P1-1, P1-3]: Whole-shard unrequested-survivor overlap & hardened lrc_plan_valid */
    {
        const uint32_t er0 = 0u;
        std::vector<std::vector<uint8_t>> s301_work = st.shards;
        const std::vector<uint8_t> surv8_snap = s301_work[8];
        std::vector<const uint8_t*> in_s301(22u, nullptr);
        for (uint32_t i = 1u; i < 22u; ++i) { in_s301[i] = s301_work[i].data(); }
        uint8_t* bad_out_8 = s301_work[8].data(); /* unrequested survivor in group 1! */
        CHECK(lrc_decode_erased(&plan, nullptr, &er0, 1u, in_s301.data(), &bad_out_8, sb, ws_r.data(), ws_r.size()) == LYNX_OVERLAP);
        CHECK(s301_work[8] == surv8_snap);

        /* Workspace overlapping unrequested survivor in_shards[8] -> LYNX_OVERLAP! */
        const std::size_t ws_d301_need = lrc_workspace_bytes(&plan, LRC_OP_DECODE, sb);
        std::vector<uint8_t> big_s301_ws(ws_d301_need + sb, 0x42u);
        std::memcpy(big_s301_ws.data(), surv8_snap.data(), sb);
        in_s301[8] = big_s301_ws.data();
        std::vector<uint8_t> clean_rec(sb, 0xCCu);
        uint8_t* clean_rec_p = clean_rec.data();
        CHECK(lrc_decode_erased(&plan, nullptr, &er0, 1u, in_s301.data(), &clean_rec_p, sb, big_s301_ws.data(), big_s301_ws.size()) == LYNX_OVERLAP);
        CHECK(std::memcmp(big_s301_ws.data(), surv8_snap.data(), sb) == 0);
        CHECK(clean_rec[0] == 0xCCu);

        /* Hardened lrc_plan_valid rejects mutated 300 GF8 on 32+4+4 and out-of-range 300 */
        LrcPlan bad_300_gf8;
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 32u, 4u, 4u, nullptr, &bad_300_gf8) == LYNX_SUCCESS);
        bad_300_gf8.base_field_bits = 8u;
        bad_300_gf8.symbol_bytes    = 1u;
        CHECK(lrc_workspace_bytes(&bad_300_gf8, LRC_OP_ENCODE, 64u) == 0u);

        LrcPlan bad_300_geom = bad_300_gf8;
        bad_300_geom.base_field_bits = 16u;
        bad_300_geom.symbol_bytes    = 2u;
        bad_300_geom.l               = 16u; /* r=4 requires l<=14 (fits_q16) */
        bad_300_geom.n               = 52u;
        for (uint32_t g = 0u; g < 16u; ++g) {
            bad_300_geom.group_sizes[g]  = 2u;
            bad_300_geom.group_starts[g] = 2u * g;
        }
        CHECK(lrc_workspace_bytes(&bad_300_geom, LRC_OP_ENCODE, 64u) == 0u);
    }
}

/* ========================================================================== */
/* Suite 9: Cycle-1 Large-Strip, Odd-Tail, Separate-Alloc & 6-ISA Diff        */
/* ========================================================================== */

void test_suite9_cycle1_edge_coverage() {
    std::printf("[5/6] Testing Cycle-1 multi-strip odd-tails, separate-allocation redzones & 6-ISA parity...\n");

    {
        struct ActiveCfg {
            LrcArenaVariant var;
            uint32_t k, l, r;
            std::size_t sb;
            std::vector<uint32_t> er_single;
            std::vector<uint32_t> er_pair;
            std::vector<uint32_t> er_multi;
        };
        const ActiveCfg cfgs[] = {
            {LRC_VAR_P300_SUMRANK, 12u, 2u, 2u, 33024u, {0u}, {0u, 1u}, {0u, 1u, 6u, 13u}},
            {LRC_VAR_P300_SUMRANK, 16u, 2u, 4u, 33024u, {2u}, {0u, 1u}, {0u, 1u, 8u, 9u, 18u}},
            {LRC_VAR_P300_SUMRANK, 32u, 4u, 4u, 16512u, {5u}, {0u, 1u}, {0u, 1u, 2u, 8u, 9u, 10u}},
            {LRC_VAR_P311_MR2_GF8, 12u, 2u, 2u, 33024u, {0u}, {0u, 1u}, {0u, 1u, 6u, 13u}},
            {LRC_VAR_P311_MR2_GF8, 20u, 2u, 3u, 33024u, {3u}, {0u, 1u}, {0u, 1u, 2u, 10u, 11u}},
            {LRC_VAR_P312_MR3_GF8, 21u, 3u, 3u, 33024u, {4u}, {0u, 1u}, {0u, 1u, 7u, 8u, 14u, 15u}}
        };
        for (std::size_t i = 0u; i < sizeof(cfgs) / sizeof(cfgs[0]); ++i) {
            LrcPlan plan;
            CHECK(lrc_plan_init(cfgs[i].var, cfgs[i].k, cfgs[i].l, cfgs[i].r, nullptr, &plan) == LYNX_SUCCESS);
            verify_multi_isa_encode_and_decode(plan, cfgs[i].sb, cfgs[i].er_single, 9000u + 10u * i);
            verify_multi_isa_encode_and_decode(plan, cfgs[i].sb, cfgs[i].er_pair,   9001u + 10u * i);
            verify_multi_isa_encode_and_decode(plan, cfgs[i].sb, cfgs[i].er_multi,  9002u + 10u * i);
        }
    }

    /* Separate-allocation per-subpacket standalone global repair (strict C++20 provenance / ASan redzone guard!) */
    {
        LrcPlan p300, p311;
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 32u, 4u, 4u, nullptr, &p300) == LYNX_SUCCESS);
        CHECK(lrc_plan_init(LRC_VAR_P311_MR2_GF8, 20u, 2u, 3u, nullptr, &p311) == LYNX_SUCCESS);
        const std::vector<lynx_isa_t> isas = supported_host_isas();
        const LrcPlan* sep_plans[2] = {&p300, &p311};
        const std::size_t sep_sbs[2] = {16512u, 16512u};
        const uint32_t sep_globs[2][2] = {{36u, 39u}, {22u, 24u}};
        for (std::size_t pi = 0u; pi < 2u; ++pi) {
            const LrcPlan& sp = *sep_plans[pi];
            const std::size_t sb = sep_sbs[pi];
            const std::size_t pkt_b = sb / sp.alpha;
            StripeBuf ref;
            ref.init(sp, sb, 9400u + pi);
            std::vector<uint8_t> ws(lrc_workspace_bytes(&sp, LRC_OP_DECODE, sb), 0x5Au);

            for (std::size_t gi = 0u; gi < 2u; ++gi) {
                const uint32_t er_g = sep_globs[pi][gi];
                LrcRepairPlan rp;
                CHECK(lrc_plan_repair(&sp, &er_g, 1u, &rp) == LYNX_SUCCESS);

                std::vector<std::vector<uint8_t>> sep_pkts(static_cast<std::size_t>(sp.n) * sp.alpha);
                std::vector<const uint8_t*> helper_pkts(static_cast<std::size_t>(sp.n) * sp.alpha, nullptr);
                for (uint32_t nd = 0u; nd < sp.n; ++nd) {
                    for (uint32_t ps = 0u; ps < sp.alpha; ++ps) {
                        const std::size_t idx = static_cast<std::size_t>(nd) * sp.alpha + ps;
                        if (rp.helper_mask[idx] != 0u) {
                            const uint8_t* src_p = ref.shards[nd].data() + static_cast<std::size_t>(ps) * pkt_b;
                            sep_pkts[idx].assign(src_p, src_p + pkt_b);
                            helper_pkts[idx] = sep_pkts[idx].data();
                        }
                    }
                }
                for (std::size_t ii = 0u; ii < isas.size(); ++ii) {
                    const KernelTable* kt = kernel_table_for_isa(isas[ii]);
                    CHECK(kt != nullptr);
                    std::vector<uint8_t> rec(sb, 0xA5u);
                    uint8_t* rec_p = rec.data();
                    CHECK(lrc_repair_subpackets(&sp, kt, &er_g, 1u, helper_pkts.data(), &rec_p, sb, ws.data(), ws.size()) == LYNX_SUCCESS);
                    CHECK(rec == ref.shards[er_g]);
                }
            }
        }
    }
}

/* ========================================================================== */
/* Suite 11: Wide Mixed e=3 & Generalized MK on Profile 300                   */
/* ========================================================================== */

void test_suite11_wide_mixed_e3_pmds() {
    std::printf("[11] Testing Wide Mixed (s >= 1, e = 3) Low-Rank AUTH_PMDS Recovery (n > 64 & l + r > 24, Q = 16 & Q = 256)...\n");
    lynx_hash_t wh;
    for (uint32_t i = 0u; i < 32u; ++i) {
        wh.bytes[i] = static_cast<uint8_t>(0x55u + 3u * i);
    }

    auto run_wide_mixed_e3_case = [&](uint32_t k, uint32_t l, uint32_t r,
                                      std::size_t sb, bool zero_data,
                                      uint32_t erased_nd,
                                      const uint32_t errs[3],
                                      uint32_t seed) {
        LrcPlan plan;
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, k, l, r, &wh, &plan) == LYNX_SUCCESS);
        StripeBuf clean;
        clean.init(plan, sb, seed);
        if (zero_data) {
            for (uint32_t i = 0u; i < plan.n; ++i) {
                std::fill(clean.shards[i].begin(), clean.shards[i].end(), 0u);
            }
        }
        const lynx_integrity_t auth = make_stripe_auth(plan, clean, 100u + seed, 1u);
        std::vector<uint8_t> ws(lrc_workspace_bytes(&plan, LRC_OP_LOCATE_EC, sb), 0u);

        std::vector<std::vector<uint8_t>> work = clean.shards;
        /* Poison erased shard and inject rank-1 (1-byte identical-offset) errors on errs[0..2] */
        std::fill(work[erased_nd].begin(), work[erased_nd].end(), 0xEEu);
        for (uint32_t e = 0u; e < 3u; ++e) {
            work[errs[e]][0] ^= 0x01u;
        }
        std::vector<lynx_rw_t> rw(plan.n);
        for (uint32_t i = 0u; i < plan.n; ++i) {
            rw[i] = { (i == erased_nd) ? work[i].data() : work[i].data(), sb };
        }

        lynx_ec_request_t ec{};
        ec.mode        = LYNX_EC_AUTH_PMDS;
        ec.error_budget  = 3u;

        lynx_ec_result_t rep{};
        const LynxResult rc = lrc_locate_and_correct(
            &plan, nullptr, &ec, &auth, &erased_nd, 1u,
            rw.data(), sb, &rep, true, ws.data(), ws.size());
        CHECK(rc == LYNX_SUCCESS);
        CHECK(rep.errors == 3u && rep.erasures == 1u && rep.authenticated == 1u);
        const auto has_node = [](const lynx_mask_t& m, uint32_t nd) noexcept -> bool {
            return (m.words[nd >> 6u] & (UINT64_C(1) << (nd & 63u))) != 0u;
        };
        for (uint32_t e = 0u; e < 3u; ++e) {
            CHECK(has_node(rep.error_nodes, errs[e]));
        }
        CHECK(has_node(rep.erased_nodes, erased_nd));
        for (uint32_t i = 0u; i < plan.n; ++i) {
            CHECK(work[i] == clean.shards[i]);
        }
    };

    /* 1. Astra D2L-P1-01 exact repro: 60+2+5 (n = 67 > 64, GF8), S = 64 B, s={64}, e={60,61,62} (zero & random) */
    {
        const uint32_t errs[3] = {60u, 61u, 62u};
        run_wide_mixed_e3_case(60u, 5u, 2u, 64u, true,  64u, errs, 11001u);
        run_wide_mixed_e3_case(60u, 5u, 2u, 64u, false, 64u, errs, 11002u);
    }

    /* 2. Carbon [P1-LX4-D2-EC01] Q = 16 (GF16, r = 4) wide n > 64, l + r <= 24: 56+4+7, 64+4+8, 120+4+10 + M0c */
    {
        const uint32_t e_56_data[3] = {1u, 9u, 17u};
        const uint32_t e_56_loc[3]  = {56u, 57u, 58u};
        const uint32_t e_56_m0c[3]  = {1u, 63u, 64u}; /* 3 in erased-grp/global pool, er_delta == 0 */
        run_wide_mixed_e3_case(56u,  7u,  4u, 128u,  false, 0u, e_56_data, 11003u);
        run_wide_mixed_e3_case(56u,  7u,  4u, 4096u, false, 0u, e_56_loc,  11004u);
        run_wide_mixed_e3_case(56u,  7u,  4u, 128u,  false, 0u, e_56_m0c,  11005u);

        const uint32_t e_64[3]  = {1u, 9u, 17u};
        const uint32_t e_120[3] = {1u, 13u, 25u};
        run_wide_mixed_e3_case(64u,  8u,  4u, 128u, false, 0u, e_64,  11006u);
        run_wide_mixed_e3_case(120u, 10u, 4u, 128u, false, 0u, e_120, 11007u);
    }

    /* 3. Carbon [P1-LX4-D2-EC01] q = 256 over GF(2^16) (r = 2) wide n > 64 (64+2+16) & wide l + r > 24 (96+2+24, m_rows = 26) */
    {
        const uint32_t e_64_2_16[3] = {1u, 5u, 9u};
        run_wide_mixed_e3_case(64u, 16u, 2u, 64u, false, 0u, e_64_2_16, 11008u);

        const uint32_t e_96_data[3] = {1u, 5u, 9u};
        const uint32_t e_96_loc[3]  = {96u, 97u, 98u};
        run_wide_mixed_e3_case(96u, 24u, 2u, 64u,   false, 0u,   e_96_data, 11009u);
        run_wide_mixed_e3_case(96u, 24u, 2u, 4096u, false, 119u, e_96_loc,  11010u);
    }

    /* 4. Max-group q = 16 over GF(2^16) (112+4+14, n = 130, r = 4 M2a, M3 & M0c) & wider q = 256 over GF(2^16) (50+2+25 & 120+2+30, l + r = 27..32 > 24) */
    {
        const uint32_t e_112_14_m2a[3] = {1u, 9u, 17u};   /* node 1 in erased group 0, nodes 9 & 17 in intact groups 1 & 2 */
        const uint32_t e_112_14_m3[3]  = {8u, 16u, 24u};  /* all 3 errors in distinct intact groups 1, 2, 3 */
        const uint32_t e_112_14_m0c[3] = {1u, 126u, 127u};
        run_wide_mixed_e3_case(112u, 14u, 4u, 128u, false, 0u, e_112_14_m2a, 11011u);
        run_wide_mixed_e3_case(112u, 14u, 4u, 128u, false, 0u, e_112_14_m3,  11015u);
        run_wide_mixed_e3_case(112u, 14u, 4u, 128u, false, 0u, e_112_14_m0c, 11012u);

        const uint32_t e_50_25[3]  = {50u, 51u, 52u};
        const uint32_t e_120_30[3] = {1u, 5u, 9u};
        run_wide_mixed_e3_case(50u,  25u, 2u, 64u, false, 75u, e_50_25,  11013u);
        run_wide_mixed_e3_case(120u, 30u, 2u, 64u, false, 0u,  e_120_30, 11014u);
    }

    /* 5. D3-P2-01 witness: 56+4+7 erasure {0}, errors {8, 9} with amplitudes {1, 2} (canonical sorted rejected-support cache + valid recovery) */
    {
        LrcPlan plan;
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 56u, 7u, 4u, &wh, &plan) == LYNX_SUCCESS);
        StripeBuf clean;
        clean.init(plan, 128u, 11016u);
        lynx_integrity_t auth = make_stripe_auth(plan, clean, 11116u, 1u);
        std::vector<uint8_t> ws(lrc_workspace_bytes(&plan, LRC_OP_LOCATE_EC, 128u), 0u);

        std::vector<std::vector<uint8_t>> work = clean.shards;
        const uint32_t erased_nd = 0u;
        std::fill(work[erased_nd].begin(), work[erased_nd].end(), 0xEEu);
        work[8u][0] ^= 0x01u;
        work[9u][0] ^= 0x02u;
        const std::vector<std::vector<uint8_t>> snap = work;

        std::vector<lynx_rw_t> rw(plan.n);
        for (uint32_t i = 0u; i < plan.n; ++i) {
            rw[i] = { work[i].data(), 128u };
        }
        lynx_ec_request_t ec{};
        ec.mode        = LYNX_EC_AUTH_PMDS;
        ec.error_budget  = 3u;

        /* Wrong digest exercises canonical sorted rejected-support cache ({0,8,9} -> [9,8] -> [8,9], {0,57,8,9} -> [8,9]) */
        lynx_integrity_t bad_auth = auth;
        bad_auth.expected_digest.bytes[0] ^= 0xFFu;
        lynx_ec_result_t bad_rep{};
        LrcLocateStats bad_stats{};
        CHECK(lrc_locate_and_correct(&plan, nullptr, &ec, &bad_auth, &erased_nd, 1u,
                                     rw.data(), 128u, &bad_rep, true, ws.data(), ws.size(), &bad_stats) == LYNX_INTEGRITY_FAILURE);
        CHECK(work == snap);
        CHECK(bad_stats.sha_calls == 1u);
        CHECK(bad_stats.rejected_cache_hits >= 1u);
        CHECK(bad_stats.full_solves == bad_stats.sha_calls + bad_stats.rejected_cache_hits);

        /* Valid digest recovers exact clean stripe */
        lynx_ec_result_t rep{};
        LrcLocateStats ok_stats{};
        CHECK(lrc_locate_and_correct(&plan, nullptr, &ec, &auth, &erased_nd, 1u,
                                     rw.data(), 128u, &rep, true, ws.data(), ws.size(), &ok_stats) == LYNX_SUCCESS);
        CHECK(rep.errors == 2u && rep.erasures == 1u && rep.authenticated == 1u);
        CHECK(ok_stats.sha_calls == 1u && ok_stats.rejected_cache_hits == 0u);
        for (uint32_t i = 0u; i < plan.n; ++i) {
            CHECK(work[i] == clean.shards[i]);
        }
    }

}

void test_suite12_palomar_splat_block3a() {
    lynx_hash_t wh{};
    wh.bytes[0] = 0x32u; wh.bytes[1] = 0x44u;
    LrcPlan plan;
    CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 32u, 4u, 4u, &wh, &plan) == LYNX_SUCCESS);
    constexpr std::size_t sb = 128u;
    StripeBuf clean;
    clean.init(plan, sb, 12001u);
    const lynx_integrity_t auth = make_stripe_auth(plan, clean, 12101u, 1u);
    std::vector<uint8_t> ws(lrc_workspace_bytes(&plan, LRC_OP_LOCATE_EC, sb), 0u);

    /* Exercise 4-singleton errors across groups 0..3 with basis_dim b = 1, 2, 3, 4
     * including adversarial probe-1..3 cancellation combinations across the 4 groups,
     * plus e = 4 uncorrectable / corrupt-digest clean rejection. */
    const uint32_t g_nodes[4] = {1u, 9u, 19u, 29u};
    for (uint32_t b = 1u; b <= 4u; ++b) {
        for (uint32_t trial = 0u; trial < 8u; ++trial) {
            std::vector<std::vector<uint8_t>> work = clean.shards;
            for (uint32_t g = 0u; g < 4u; ++g) {
                /* Inject independent GF(2^16) offsets 0..2*(b-1) to force basis_dim == b */
                const uint32_t lane = (g % b) * 2u;
                work[g_nodes[g]][lane]     ^= static_cast<uint8_t>(1u + ((trial * 7u + g * 3u) & 0x7Fu));
                work[g_nodes[g]][lane + 1] ^= static_cast<uint8_t>((trial + g) & 0x3Fu);
                if (b >= 2u) {
                    /* Linear combination across lanes so early Vandermonde probes cancel in group g */
                    const uint32_t lane2 = ((g + 1u) % b) * 2u;
                    work[g_nodes[g]][lane2] ^= static_cast<uint8_t>(1u + g + trial);
                }
            }
            std::vector<lynx_rw_t> rw(plan.n);
            for (uint32_t i = 0u; i < plan.n; ++i) {
                rw[i] = { work[i].data(), sb };
            }
            lynx_ec_request_t ec{};
            ec.mode        = LYNX_EC_AUTH_PMDS;
            ec.error_budget  = 4u;
            lynx_ec_result_t rep{};
            CHECK(lrc_locate_and_correct(&plan, nullptr, &ec, &auth, nullptr, 0u,
                                         rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep.errors == 4u && rep.erasures == 0u && rep.authenticated == 1u);
            for (uint32_t i = 0u; i < plan.n; ++i) {
                CHECK(work[i] == clean.shards[i]);
            }
        }
    }

    /* Uncorrectable 5-shard corruption rejects cleanly with zero caller mutation. */
    {
        std::vector<std::vector<uint8_t>> work = clean.shards;
        const uint32_t bad5[5] = {0u, 8u, 16u, 24u, 25u};
        for (uint32_t j = 0u; j < 5u; ++j) {
            work[bad5[j]][(j % 2u) * 2u] ^= static_cast<uint8_t>(0x11u + j * 13u);
        }
        const auto snap = work;
        std::vector<lynx_rw_t> rw(plan.n);
        for (uint32_t i = 0u; i < plan.n; ++i) {
            rw[i] = { work[i].data(), sb };
        }
        lynx_ec_request_t ec{};
        ec.mode        = LYNX_EC_AUTH_PMDS;
        ec.error_budget  = 4u;
        lynx_ec_result_t rep{};
        const LynxResult rc = lrc_locate_and_correct(
            &plan, nullptr, &ec, &auth, nullptr, 0u,
            rw.data(), sb, &rep, true, ws.data(), ws.size());
        CHECK(rc == LYNX_UNCORRECTABLE || rc == LYNX_INTEGRITY_FAILURE);
        CHECK(work == snap);
    }
}

void test_suite13_large_shard_and_geom_bounds() {
    lynx_hash_t wh{};
    for (uint32_t i = 0u; i < 32u; ++i) wh.bytes[i] = static_cast<uint8_t>(0xA0u + i);

    struct Spec { LrcArenaVariant var; uint32_t k; uint32_t l; uint32_t r; };
    const Spec specs[3] = {
        {LRC_VAR_P300_SUMRANK, 16u, 2u, 4u},
        {LRC_VAR_P311_MR2_GF8, 20u, 2u, 3u},
        {LRC_VAR_P312_MR3_GF8, 21u, 3u, 3u},
    };

    for (const auto& sp : specs) {
        LrcPlan plan{};
        CHECK(lrc_plan_init(sp.var, sp.k, sp.l, sp.r, &wh, &plan) == LYNX_SUCCESS);

        // Shards >= 16 MiB and 64 MiB (exceeding old UINT32_MAX / 256 cap) must compute valid >0 workspaces.
        for (std::size_t big_sb : {static_cast<std::size_t>(16u * 1024u * 1024u),
                                   static_cast<std::size_t>(16u * 1024u * 1024u + 64u),
                                   static_cast<std::size_t>(64u * 1024u * 1024u)}) {
            for (LrcOp op : {LRC_OP_ENCODE, LRC_OP_VERIFY, LRC_OP_REPAIR_SUBPKT, LRC_OP_DECODE, LRC_OP_LOCATE_EC}) {
                CHECK(lrc_workspace_bytes(&plan, op, big_sb) > 0u);
            }
        }

        // Exact geometry overflow threshold: stride > SIZE_MAX / n must fail closed with 0u,
        // while at max_n_stride (where n * stride <= SIZE_MAX < (n + l + r + 2) * stride),
        // ENCODE remains > 0u even though LOCATE_EC overflows to 0u (LX-BUG-05)!
        const std::size_t max_n_stride = (SIZE_MAX / static_cast<std::size_t>(plan.n)) & ~static_cast<std::size_t>(63u);
        CHECK(lrc_workspace_bytes(&plan, LRC_OP_ENCODE, max_n_stride) > 0u);
        CHECK(lrc_workspace_bytes(&plan, LRC_OP_LOCATE_EC, max_n_stride) == 0u);
        const std::size_t over_n_stride = max_n_stride + 64u;
        if (over_n_stride > max_n_stride) {
            CHECK(lrc_workspace_bytes(&plan, LRC_OP_ENCODE, over_n_stride) == 0u);
            CHECK(lrc_workspace_bytes(&plan, LRC_OP_LOCATE_EC, over_n_stride) == 0u);
        }
    }

    // LX-BUG-05 public C API check: plan creation succeeds when ENCODE fits SIZE_MAX even if
    // full-stripe CORRECT staging + LOCATE_EC overflows SIZE_MAX (e.g. wasm32 k=200, l=14, r=4 at 16-18 MiB,
    // or 64-bit k=200, l=14, r=4 at max_n_stride if <= kMaxShardBytes).
    {
        const uint64_t huge_sb = (sizeof(std::size_t) == 4u)
            ? uint64_t{18u * 1024u * 1024u}
            : ((static_cast<uint64_t>((SIZE_MAX - 1048576u) / (218u + 20u)) & ~uint64_t{63u}));
        lynx_config_t c300{};
        c300.profile     = LYNX_PROFILE_LRC_MR_SUMRANK;
        c300.k           = 200u;
        c300.l           = 14u;
        c300.r           = 4u;
        c300.shard_bytes = huge_sb;
        lynx_plan_t* p300 = nullptr;
        CHECK(lynx_plan_create(&c300, LYNX_ISA_SCALAR, &p300) == LYNX_SUCCESS);
        if (p300 != nullptr) {
            lynx_repair_request_t rreq{};
            rreq.unavailable.words[0] = 1ULL;
            rreq.wanted.words[0]      = 1ULL;
            lynx_schedule_t* sched = nullptr;
            CHECK(lynx_schedule_create(p300, &rreq, nullptr, &sched) == LYNX_SUCCESS);
            lynx_need_t rep_need{};
            CHECK(lynx_requirements(p300, LYNX_OP_REPAIR, sched, nullptr, 1u, 0u, &rep_need) == LYNX_SUCCESS);
            CHECK(rep_need.workspace_bytes > 0u);
            lynx_need_t cor_need{};
            CHECK(lynx_requirements(p300, LYNX_OP_CORRECT, nullptr, nullptr, 1u, 0u, &cor_need) == LYNX_OVERFLOW);
            lynx_need_t loc_need{};
            CHECK(lynx_requirements(p300, LYNX_OP_LOCATE, nullptr, nullptr, 1u, 0u, &loc_need) == LYNX_OVERFLOW);
            lynx_schedule_destroy(sched);
            lynx_plan_destroy(p300);
        }
    }
}

} // namespace

int main() {
    test_suite1_profile300();
    test_suite2_profile301_and_retired();
    test_suite7_e15_security_gate();
    test_suite8_api_negative();
    test_suite9_cycle1_edge_coverage();
    test_suite11_wide_mixed_e3_pmds();
    test_suite12_palomar_splat_block3a();
    test_suite13_large_shard_and_geom_bounds();
    std::printf("ALL TRACK D (Profiles 300, 311 & 312 + E-15 Security Gate + Wide-E3) TESTS PASSED (%u assertions verified)!\n", g_checks);
    return 0;
}
