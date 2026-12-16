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

uint8_t appendix_a_val(uint32_t g, uint32_t i, uint32_t x) noexcept {
    return static_cast<uint8_t>(1u + ((29u * i + 83u * g + 23u * x) % 251u));
}

void sha256_hex(const void* data, std::size_t len, char out_hex[65]) noexcept {
    uint8_t dig[32];
    CHECK(integrity::sha256_oneshot(data, len, dig));
    static const char kHex[17] = "0123456789abcdef";
    for (std::size_t i = 0u; i < 32u; ++i) {
        out_hex[2u * i]      = kHex[(dig[i] >> 4u) & 0xFu];
        out_hex[2u * i + 1u] = kHex[dig[i] & 0xFu];
    }
    out_hex[64] = '\0';
}

void hash_to_hex(const lynx_hash_t& h, char out_hex[65]) noexcept {
    static const char kHex[17] = "0123456789abcdef";
    for (std::size_t i = 0u; i < 32u; ++i) {
        out_hex[2u * i]      = kHex[(h.bytes[i] >> 4u) & 0xFu];
        out_hex[2u * i + 1u] = kHex[h.bytes[i] & 0xFu];
    }
    out_hex[64] = '\0';
}

/* Collect all host-supported ISAs for live multi-ISA differential testing */
std::vector<LynxCpuIsa> supported_host_isas() {
    std::vector<LynxCpuIsa> out;
    static const LynxCpuIsa kAll[] = {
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

    const std::vector<LynxCpuIsa> isas = supported_host_isas();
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
/* Suite 1: Profile 300 (LYNX_LRC_MR_SUMRANK) Golden KATs & 6-ISA Diff        */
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
/* Suite 2: Profile 301 (Cauchy Opt-Dist) & Profile 305 (4 Locked h=3)        */
/* ========================================================================== */

void test_suite2_profile301_305() {
    std::printf("[2/8] Testing Profile 301 (Cauchy) & Profile 305 (4 locked h=3 certified)...\n");
    {
        LrcPlan p301;
        CHECK(lrc_plan_init(LRC_VAR_P301_CAUCHY, 16u, 2u, 4u, nullptr, &p301) == LYNX_SUCCESS);
        verify_multi_isa_encode_and_decode(p301, 256u, {1u, 4u, 9u, 12u, 18u}, 2001u);
        /* Exceeding global excess > r must fail with LYNX_UNCORRECTABLE */
        LrcRepairPlan rp;
        const uint32_t bad_er[6] = {0u, 1u, 2u, 3u, 4u, 5u};
        CHECK(lrc_plan_repair(&p301, bad_er, 6u, &rp) == LYNX_UNCORRECTABLE);
    }
    static const uint32_t k305Geom[4][2] = {{16u, 2u}, {13u, 3u}, {12u, 3u}, {16u, 4u}};
    for (std::size_t i = 0u; i < 4u; ++i) {
        const uint32_t kk = k305Geom[i][0];
        const uint32_t ll = k305Geom[i][1];
        LrcPlan p305;
        CHECK(lrc_plan_init(LRC_VAR_P305_H3_CERTIFIED, kk, ll, 3u, nullptr, &p305) == LYNX_SUCCESS);
        CHECK(p305.distance == 5u);
        const uint32_t g1s = p305.group_starts[1];
        /* Maximal PMDS patterns: (3 in g0 + 2 in g1), (4 in g0 incl. L0 + 1 in g1), (2 in g0 + 1 in g1 + 2 globals) */
        verify_multi_isa_encode_and_decode(p305, 256u, {0u, 1u, 2u, g1s, g1s + 1u}, 2100u + i);
        verify_multi_isa_encode_and_decode(p305, 256u, {0u, 1u, 2u, kk, g1s + 2u}, 2200u + i);
        verify_multi_isa_encode_and_decode(p305, 256u, {0u, 3u, g1s + 1u, kk + ll, kk + ll + 2u}, 2300u + i);
    }
    /* Reject unlocked 305 geometry */
    LrcPlan bad305;
    CHECK(lrc_plan_init(LRC_VAR_P305_H3_CERTIFIED, 14u, 2u, 3u, nullptr, &bad305) != LYNX_SUCCESS);
}

/* ========================================================================== */
/* Suite 3: Profile 308 (13G/80X) & Profile 309 (28G/82X + 72/72 10S Pairs)   */
/* ========================================================================== */

void test_suite3_profile308_309() {
    std::printf("[3/8] Testing Profile 308 (13G/80X) & Profile 309 (28G/82X + 72/72 10S None-poisoned)...\n");

    /* Profile 308 exact coefficient SHA-256 + Appendix A golden A18CB33DF80E */
    {
        LrcPlan p308;
        CHECK(lrc_plan_init(LRC_VAR_P308_H4_ORBIT, 16u, 2u, 4u, nullptr, &p308) == LYNX_SUCCESS);
        uint8_t cbytes[64];
        std::size_t off = 0u;
        for (uint32_t d = 0u; d < 16u; ++d) {
            for (uint32_t r = 0u; r < 4u; ++r) {
                cbytes[off++] = p308.c8[r][d];
            }
        }
        char hex[65];
        sha256_hex(cbytes, sizeof(cbytes), hex);
        CHECK(std::strcmp(hex, "f7ed674ed3fef9f88e5001a8ffb4709f057b2fdcbd0314abd6986aaddc6fe9d1") == 0);

        uint8_t d_in[16];
        const uint8_t* d_ptrs[16];
        for (uint32_t g = 0u; g < 2u; ++g) {
            for (uint32_t i = 0u; i < 8u; ++i) {
                d_in[8u * g + i] = appendix_a_val(g, i, 0u);
                d_ptrs[8u * g + i] = &d_in[8u * g + i];
            }
        }
        uint8_t l_out[2], g_out[4];
        uint8_t* l_ptrs[2] = {&l_out[0], &l_out[1]};
        uint8_t* g_ptrs[4] = {&g_out[0], &g_out[1], &g_out[2], &g_out[3]};
        std::vector<uint8_t> ws(lrc_workspace_bytes(&p308, LRC_OP_ENCODE, 1u), 0u);
        CHECK(lrc_encode(&p308, nullptr, d_ptrs, l_ptrs, g_ptrs, 1u, ws.data(), ws.size()) == LYNX_SUCCESS);
        static const uint8_t kExp308[6] = {0x80u, 0x3Eu, 0xFDu, 0x4Du, 0xF8u, 0x0Eu};
        CHECK(g_out[0] == kExp308[0] && g_out[1] == kExp308[1] && g_out[2] == kExp308[2] && g_out[3] == kExp308[3]);
        CHECK(l_out[0] == kExp308[4] && l_out[1] == kExp308[5]);

        /* 6-ISA differential + 6-loss MR decode */
        verify_multi_isa_encode_and_decode(p308, 320u, {0u, 2u, 5u, 8u, 11u, 17u}, 3001u);
    }

    /* Profile 309 exact coefficient SHA-256 + Appendix A golden + ALL 72/72 10.00S None-poisoned pairs! */
    {
        LrcPlan p309;
        CHECK(lrc_plan_init(LRC_VAR_P309_H4_SHIFT4, 16u, 2u, 4u, nullptr, &p309) == LYNX_SUCCESS);
        uint8_t cbytes[64];
        std::size_t off = 0u;
        for (uint32_t d = 0u; d < 16u; ++d) {
            for (uint32_t r = 0u; r < 4u; ++r) {
                cbytes[off++] = p309.c8[r][d];
            }
        }
        char hex[65];
        sha256_hex(cbytes, sizeof(cbytes), hex);
        CHECK(std::strcmp(hex, "8c9d91271228ceda7e86c5a40a28bc56ecf9d5d20f43f715ca1c2989555b31cf") == 0);

        uint8_t d_in[16][4];
        const uint8_t* d_ptrs[16];
        for (uint32_t g = 0u; g < 2u; ++g) {
            for (uint32_t i = 0u; i < 8u; ++i) {
                for (uint32_t p = 0u; p < 4u; ++p) {
                    d_in[8u * g + i][p] = appendix_a_val(g, i, p);
                }
                d_ptrs[8u * g + i] = d_in[8u * g + i];
            }
        }
        uint8_t l_out[2][4], g_out[4][4];
        uint8_t* l_ptrs[2] = {l_out[0], l_out[1]};
        uint8_t* g_ptrs[4] = {g_out[0], g_out[1], g_out[2], g_out[3]};
        std::vector<uint8_t> ws(lrc_workspace_bytes(&p309, LRC_OP_ENCODE, 4u), 0u);
        CHECK(lrc_encode(&p309, nullptr, d_ptrs, l_ptrs, g_ptrs, 4u, ws.data(), ws.size()) == LYNX_SUCCESS);
        /* Golden: P[0..3][y] for y=0..3, then L0[0..3], L1[0..3] */
        static const uint8_t kExp309[24] = {
            0x56u, 0x59u, 0xE9u, 0x8Cu, 0x0Cu, 0x68u, 0xBEu, 0xF2u,
            0x70u, 0xAAu, 0x7Au, 0x1Au, 0x80u, 0xEFu, 0x9Au, 0x01u,
            0xF8u, 0x10u, 0xC8u, 0xB7u, 0x0Eu, 0x7Fu, 0xF1u, 0x14u
        };
        uint8_t got309[24];
        std::size_t idx = 0u;
        for (uint32_t y = 0u; y < 4u; ++y) {
            for (uint32_t j = 0u; j < 4u; ++j) {
                got309[idx++] = g_out[j][y];
            }
        }
        for (uint32_t g = 0u; g < 2u; ++g) {
            for (uint32_t y = 0u; y < 4u; ++y) {
                got309[idx++] = l_out[g][y];
            }
        }
        CHECK(std::memcmp(got309, kExp309, 24u) == 0);

        /* Exhaustive ALL 72/72 same-group None-poisoned 10.00S pair repairs! */
        StripeBuf st;
        const std::size_t sb = 256u; /* 64 B per packet */
        st.init(p309, sb, 3090u);
        std::vector<uint8_t> ws_rep(lrc_workspace_bytes(&p309, LRC_OP_REPAIR_SUBPKT, sb), 0u);
        uint32_t pairs_ok = 0u;
        for (uint32_t tg = 0u; tg < 2u; ++tg) {
            uint32_t grp_nodes[9];
            for (uint32_t s = 0u; s < 8u; ++s) { grp_nodes[s] = 8u * tg + s; }
            grp_nodes[8] = 16u + tg; /* local XOR */
            for (uint32_t a = 0u; a < 9u; ++a) {
                for (uint32_t b = a + 1u; b < 9u; ++b) {
                    const uint32_t er[2] = {grp_nodes[a], grp_nodes[b]};
                    LrcRepairPlan rp;
                    CHECK(lrc_plan_repair(&p309, er, 2u, &rp) == LYNX_SUCCESS);
                    CHECK(rp.packets_read == 40u);
                    CHECK(rp.remote_packets_read == 12u);
                    CHECK(rp.helper_nodes == 19u);
                    CHECK(rp.max_helper_extents == 1u);
                    CHECK(rp.is_fast_schedule == 1u);

                    const uint8_t* hp[22 * 4];
                    std::memset(hp, 0, sizeof(hp));
                    for (uint32_t nd = 0u; nd < 22u; ++nd) {
                        for (uint32_t ps = 0u; ps < 4u; ++ps) {
                            if (rp.helper_mask[nd * 4u + ps] != 0u) {
                                hp[nd * 4u + ps] = st.shards[nd].data() + static_cast<std::size_t>(ps) * 64u;
                            }
                        }
                    }
                    std::vector<uint8_t> r0(sb, 0xAAu), r1(sb, 0xBBu);
                    uint8_t* outs[2] = {r0.data(), r1.data()};
                    CHECK(lrc_repair_subpackets(&p309, nullptr, er, 2u, hp, outs, sb, ws_rep.data(), ws_rep.size()) == LYNX_SUCCESS);
                    CHECK(r0 == st.shards[er[0]] && r1 == st.shards[er[1]]);
                    ++pairs_ok;
                }
            }
        }
        CHECK(pairs_ok == 72u);

        /* 6-ISA differential + general 6-loss coupled MR decode */
        verify_multi_isa_encode_and_decode(p309, 256u, {0u, 1u, 3u, 8u, 10u, 18u}, 3091u);
    }
}

/* ========================================================================== */
/* Suite 4: AS_PACK4_LW (G16, 16G/98X, [0,2,1,3]) & AS_PACK4_RF (Simplex)     */
/* ========================================================================== */

void test_suite4_as_pack4() {
    std::printf("[4/8] Testing AS_PACK4_LW (G16 16G/98X) & AS_PACK4_RF (5-class Simplex lambda=512)...\n");

    /* 4A: AS_PACK4_LW exact 16G/98X golden + write hist + [0,2,1,3] extents + ALL 22 singles & 231 pairs */
    {
        LrcPlan lw;
        CHECK(lrc_plan_init(LRC_VAR_ARENA_AS_PACK4_LW, 16u, 2u, 4u, nullptr, &lw) == LYNX_SUCCESS);
        /* Golden on data[i][u] = 4*i + u + 1 (packed in physical order [0, 2, 1, 3]!) */
        uint8_t d_buf[16][8];
        const uint8_t* d_ptrs[16];
        for (uint32_t i = 0u; i < 16u; ++i) {
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint16_t val = static_cast<uint16_t>(4u * i + u + 1u);
                const uint32_t ps  = lw.pkt_to_phys[u];
                d_buf[i][2u * ps]      = static_cast<uint8_t>(val & 0xFFu);
                d_buf[i][2u * ps + 1u] = static_cast<uint8_t>((val >> 8u) & 0xFFu);
            }
            d_ptrs[i] = d_buf[i];
        }
        uint8_t l_buf[2][8], g_buf[4][8];
        uint8_t* l_ptrs[2] = {l_buf[0], l_buf[1]};
        uint8_t* g_ptrs[4] = {g_buf[0], g_buf[1], g_buf[2], g_buf[3]};
        std::vector<uint8_t> ws(lrc_workspace_bytes(&lw, LRC_OP_ENCODE, 8u), 0u);
        CHECK(lrc_encode(&lw, nullptr, d_ptrs, l_ptrs, g_ptrs, 8u, ws.data(), ws.size()) == LYNX_SUCCESS);

        static const uint16_t kExpG[4][4] = {
            {  185u,  4785u, 26512u, 19155u},
            {12975u,   133u, 25263u, 19673u},
            {12778u,  5833u,   193u, 20212u},
            {12509u, 22729u, 24813u,   141u}
        };
        static const uint16_t kExpL[2][4] = {
            {0u, 0u, 0u, 32u},
            {0u, 0u, 0u, 96u}
        };
        for (uint32_t j = 0u; j < 4u; ++j) {
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t ps = lw.pkt_to_phys[u];
                const uint16_t got = static_cast<uint16_t>(g_buf[j][2u * ps] | (static_cast<uint16_t>(g_buf[j][2u * ps + 1u]) << 8u));
                CHECK(got == kExpG[j][u]);
            }
        }
        for (uint32_t g = 0u; g < 2u; ++g) {
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t ps = lw.pkt_to_phys[u];
                const uint16_t got = static_cast<uint16_t>(l_buf[g][2u * ps] | (static_cast<uint16_t>(l_buf[g][2u * ps + 1u]) << 8u));
                CHECK(got == kExpL[g][u]);
            }
        }

        /* Write histograms: paired-2B {6:16, 7:48} vs split-plane {6:32, 7:51, 8:45} */
        uint32_t hist_p[32], hist_s[32];
        uint32_t max_p = 0u, max_s = 0u;
        CHECK(lrc_measure_write_histogram(&lw, true, hist_p, &max_p) == LYNX_SUCCESS);
        CHECK(max_p == 7u && hist_p[6] == 16u && hist_p[7] == 48u);
        CHECK(lrc_measure_write_histogram(&lw, false, hist_s, &max_s) == LYNX_SUCCESS);
        CHECK(max_s == 8u && hist_s[6] == 32u && hist_s[7] == 51u && hist_s[8] == 45u);

        /* Exhaustive ALL 22 singles + ALL 231 pairs None-poisoned! */
        StripeBuf st;
        const std::size_t sb = 128u; /* 32 B per packet */
        st.init(lw, sb, 4001u);
        std::vector<uint8_t> ws_rep(lrc_workspace_bytes(&lw, LRC_OP_REPAIR_SUBPKT, sb), 0u);
        uint32_t s_cnt[65];
        std::memset(s_cnt, 0, sizeof(s_cnt));
        for (uint32_t a = 0u; a < 22u; ++a) {
            LrcRepairPlan rp;
            CHECK(lrc_plan_repair(&lw, &a, 1u, &rp) == LYNX_SUCCESS);
            CHECK(rp.packets_read <= 64u);
            ++s_cnt[rp.packets_read];
            const uint8_t* hp[22 * 4];
            std::memset(hp, 0, sizeof(hp));
            for (uint32_t nd = 0u; nd < 22u; ++nd) {
                for (uint32_t ps = 0u; ps < 4u; ++ps) {
                    if (rp.helper_mask[nd * 4u + ps] != 0u) {
                        hp[nd * 4u + ps] = st.shards[nd].data() + static_cast<std::size_t>(ps) * 32u;
                    }
                }
            }
            std::vector<uint8_t> rec(sb, 0xCCu);
            uint8_t* outp = rec.data();
            CHECK(lrc_repair_subpackets(&lw, nullptr, &a, 1u, hp, &outp, sb, ws_rep.data(), ws_rep.size()) == LYNX_SUCCESS);
            CHECK(rec == st.shards[a]);
        }
        CHECK(s_cnt[28] == 16u && s_cnt[32] == 2u && s_cnt[64] == 4u);

        uint32_t p_cnt[65];
        std::memset(p_cnt, 0, sizeof(p_cnt));
        uint32_t cross_dd_1ext = 0u;
        uint32_t cross_dd_2ext = 0u;
        for (uint32_t a = 0u; a < 22u; ++a) {
            for (uint32_t b = a + 1u; b < 22u; ++b) {
                const uint32_t er[2] = {a, b};
                LrcRepairPlan rp;
                CHECK(lrc_plan_repair(&lw, er, 2u, &rp) == LYNX_SUCCESS);
                CHECK(rp.packets_read <= 64u);
                ++p_cnt[rp.packets_read];
                if (a < 8u && b >= 8u && b < 16u) {
                    if (rp.max_helper_extents == 1u) {
                        CHECK(rp.total_extents == 18u);
                        ++cross_dd_1ext;
                    } else {
                        CHECK(rp.max_helper_extents == 2u && rp.total_extents == 30u);
                        ++cross_dd_2ext;
                    }
                }
                const uint8_t* hp[22 * 4];
                std::memset(hp, 0, sizeof(hp));
                for (uint32_t nd = 0u; nd < 22u; ++nd) {
                    for (uint32_t ps = 0u; ps < 4u; ++ps) {
                        if (rp.helper_mask[nd * 4u + ps] != 0u) {
                            hp[nd * 4u + ps] = st.shards[nd].data() + static_cast<std::size_t>(ps) * 32u;
                        }
                    }
                }
                std::vector<uint8_t> r0(sb, 0u), r1(sb, 0u);
                uint8_t* outs[2] = {r0.data(), r1.data()};
                CHECK(lrc_repair_subpackets(&lw, nullptr, er, 2u, hp, outs, sb, ws_rep.data(), ws_rep.size()) == LYNX_SUCCESS);
                CHECK(r0 == st.shards[a] && r1 == st.shards[b]);
            }
        }
        CHECK(p_cnt[40] == 72u && p_cnt[48] == 64u && p_cnt[52] == 16u && p_cnt[64] == 79u);
        CHECK(cross_dd_1ext == 48u && cross_dd_2ext == 16u);

        /* 6-ISA differential + general 6-loss MR decode */
        verify_multi_isa_encode_and_decode(lw, 256u, {0u, 1u, 5u, 9u, 15u, 19u}, 4002u);
    }

    /* 4B: AS_PACK4_RF (5-class Simplex lambda=512) ALL 22 singles (20x7S) + ALL 231 pairs (128x12S) None-poisoned */
    {
        LrcPlan rf;
        CHECK(lrc_plan_init(LRC_VAR_ARENA_AS_PACK4_RF, 16u, 2u, 4u, nullptr, &rf) == LYNX_SUCCESS);
        StripeBuf st;
        const std::size_t sb = 128u;
        st.init(rf, sb, 4101u);
        std::vector<uint8_t> ws_rep(lrc_workspace_bytes(&rf, LRC_OP_REPAIR_SUBPKT, sb), 0u);

        uint32_t s_cnt[65];
        std::memset(s_cnt, 0, sizeof(s_cnt));
        for (uint32_t a = 0u; a < 22u; ++a) {
            LrcRepairPlan rp;
            CHECK(lrc_plan_repair(&rf, &a, 1u, &rp) == LYNX_SUCCESS);
            ++s_cnt[rp.packets_read];
            const uint8_t* hp[22 * 4];
            std::memset(hp, 0, sizeof(hp));
            for (uint32_t nd = 0u; nd < 22u; ++nd) {
                for (uint32_t ps = 0u; ps < 4u; ++ps) {
                    if (rp.helper_mask[nd * 4u + ps] != 0u) {
                        hp[nd * 4u + ps] = st.shards[nd].data() + static_cast<std::size_t>(ps) * 32u;
                    }
                }
            }
            std::vector<uint8_t> rec(sb, 0u);
            uint8_t* outp = rec.data();
            CHECK(lrc_repair_subpackets(&rf, nullptr, &a, 1u, hp, &outp, sb, ws_rep.data(), ws_rep.size()) == LYNX_SUCCESS);
            CHECK(rec == st.shards[a]);
        }
        CHECK(s_cnt[28] == 20u && s_cnt[32] == 2u); /* ALL 16 data + ALL 4 globals are 7S! */

        uint32_t p_cnt[65];
        std::memset(p_cnt, 0, sizeof(p_cnt));
        for (uint32_t a = 0u; a < 22u; ++a) {
            for (uint32_t b = a + 1u; b < 22u; ++b) {
                const uint32_t er[2] = {a, b};
                LrcRepairPlan rp;
                CHECK(lrc_plan_repair(&rf, er, 2u, &rp) == LYNX_SUCCESS);
                ++p_cnt[rp.packets_read];
                const uint8_t* hp[22 * 4];
                std::memset(hp, 0, sizeof(hp));
                for (uint32_t nd = 0u; nd < 22u; ++nd) {
                    for (uint32_t ps = 0u; ps < 4u; ++ps) {
                        if (rp.helper_mask[nd * 4u + ps] != 0u) {
                            hp[nd * 4u + ps] = st.shards[nd].data() + static_cast<std::size_t>(ps) * 32u;
                        }
                    }
                }
                std::vector<uint8_t> r0(sb, 0u), r1(sb, 0u);
                uint8_t* outs[2] = {r0.data(), r1.data()};
                CHECK(lrc_repair_subpackets(&rf, nullptr, er, 2u, hp, outs, sb, ws_rep.data(), ws_rep.size()) == LYNX_SUCCESS);
                CHECK(r0 == st.shards[a] && r1 == st.shards[b]);
            }
        }
        CHECK(p_cnt[40] == 72u && p_cnt[48] == 128u && p_cnt[52] == 24u && p_cnt[64] == 7u);

        /* 6-ISA differential + general 6-loss MR decode */
        verify_multi_isa_encode_and_decode(rf, 256u, {0u, 2u, 4u, 8u, 14u, 21u}, 4102u);
    }
}

/* ========================================================================== */
/* Suite 5: FROB16_ONDEMAND & FROB16_ORBIT_SORTED (251,895 Orbits + C_j)      */
/* ========================================================================== */

#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer)
#define LYNX_TEST_SANITIZER 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_UNDEFINED__)
#define LYNX_TEST_SANITIZER 1
#endif

void verify_frob16_transport_for_table(const Frob16OrbitTable& tbl, bool exhaustive) {
    /* Exhaustive (4,026,169 masks) in Release, strided (202*16) in Debug/ASan! */
    static const uint8_t kS4[9] = {0u, 2u, 3u, 4u, 1u, 6u, 7u, 8u, 5u};
    uint32_t total_masks        = 0u;
    uint32_t pivot_changed_hits = 0u;
    uint32_t multi_col_hits     = 0u;
    const uint32_t step_idx     = exhaustive ? 1u : 1250u;

    for (uint32_t idx = 0u; idx < kFrob16OrbitCount; idx += step_idx) {
        uint64_t mask = 0u;
        if (tbl.key_mode == FROB16_KEY_5B_PACKED) {
            const uint8_t* p = tbl.keys_5b + static_cast<std::size_t>(idx) * 5u;
            mask = static_cast<uint64_t>(p[0]) |
                   (static_cast<uint64_t>(p[1]) << 8u) |
                   (static_cast<uint64_t>(p[2]) << 16u) |
                   (static_cast<uint64_t>(p[3]) << 24u) |
                   (static_cast<uint64_t>(p[4]) << 32u);
        } else {
            mask = tbl.keys_8b[idx];
        }
        uint64_t cur = mask;
        for (uint32_t step = 0u; step < 16u; ++step) {
            if (step > 0u && cur == mask) {
                break; /* Exact orbit length w in {1, 4, 8, 16} */
            }
            ++total_masks;
            uint16_t row_inv[4][4];
            uint32_t shift_out = 99u;
            bool p_chg = false;
            CHECK(frob16_orbit_lookup_inverse(&tbl, cur, row_inv, &shift_out, &p_chg) == LYNX_SUCCESS);
            CHECK(shift_out == step);
            if (p_chg) {
                ++pivot_changed_hits;
                /* Detect multi-column chord-addition (group with >= 3 erasures whose minimum slot changed) */
                bool has_multi = false;
                for (uint32_t g = 0u; g < 4u; ++g) {
                    const uint16_t gm_rep = static_cast<uint16_t>((mask >> (9u * g)) & 0x1FFu);
                    uint32_t pc = 0u;
                    uint16_t tmp_m = gm_rep;
                    while (tmp_m != 0u) { tmp_m = static_cast<uint16_t>(tmp_m & (tmp_m - 1u)); ++pc; }
                    if (pc >= 3u) {
                        /* Check if minimum slot in this group changed after shift_out wraps */
                        const uint32_t wraps = (g + shift_out) / 4u;
                        const uint32_t ng    = (g + shift_out) % 4u;
                        uint32_t rep_min = 9u;
                        for (uint32_t s = 0u; s < 9u; ++s) {
                            if (((gm_rep >> s) & 1u) != 0u) { rep_min = s; break; }
                        }
                        uint32_t mapped_piv = rep_min;
                        for (uint32_t w = 0u; w < wraps; ++w) { mapped_piv = kS4[mapped_piv]; }
                        const uint16_t gm_cur = static_cast<uint16_t>((cur >> (9u * ng)) & 0x1FFu);
                        uint32_t cur_min = 9u;
                        for (uint32_t s = 0u; s < 9u; ++s) {
                            if (((gm_cur >> s) & 1u) != 0u) { cur_min = s; break; }
                        }
                        if (mapped_piv != cur_min) {
                            has_multi = true;
                            break;
                        }
                    }
                }
                if (has_multi) {
                    ++multi_col_hits;
                }
            }
            /* Reconstruct A_prime directly from tbl.chart and verify A_prime * row_inv == I_4 */
            uint16_t a_prime[4][4];
            std::memset(a_prime, 0, sizeof(a_prime));
            uint32_t row = 0u;
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint16_t gm = static_cast<uint16_t>((cur >> (9u * g)) & 0x1FFu);
                uint32_t piv = 9u;
                for (uint32_t s = 0u; s < 9u; ++s) {
                    if (((gm >> s) & 1u) != 0u) {
                        if (piv == 9u) {
                            piv = s;
                        } else {
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                a_prime[row][j] = static_cast<uint16_t>(tbl.chart[g][s][j] ^ tbl.chart[g][piv][j]);
                            }
                            ++row;
                        }
                    }
                }
            }
            const uint16_t gg = static_cast<uint16_t>((cur >> 36u) & 0xFu);
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (((gg >> j) & 1u) != 0u) {
                    a_prime[row][j] = 1u;
                    ++row;
                }
            }
            CHECK(row == 4u);
            for (uint32_t r = 0u; r < 4u; ++r) {
                for (uint32_t c = 0u; c < 4u; ++c) {
                    uint16_t acc = 0u;
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        acc = static_cast<uint16_t>(acc ^ gf16_mul_s(a_prime[r][k], row_inv[k][c]));
                    }
                    CHECK(acc == ((r == c) ? 1u : 0u));
                }
            }

            /* Step mask forward by Frobenius */
            const uint16_t m0 = static_cast<uint16_t>(cur & 0x1FFu);
            const uint16_t m1 = static_cast<uint16_t>((cur >> 9u) & 0x1FFu);
            const uint16_t m2 = static_cast<uint16_t>((cur >> 18u) & 0x1FFu);
            const uint16_t m3 = static_cast<uint16_t>((cur >> 27u) & 0x1FFu);
            const uint16_t mg = static_cast<uint16_t>((cur >> 36u) & 0xFu);
            uint16_t r3 = 0u;
            for (uint32_t b = 0u; b < 9u; ++b) {
                if (((m3 >> b) & 1u) != 0u) {
                    r3 = static_cast<uint16_t>(r3 | (1u << kS4[b]));
                }
            }
            const uint32_t mg32 = static_cast<uint32_t>(mg);
            const uint16_t rg = static_cast<uint16_t>(((mg32 << 1u) & 0xFu) | (mg32 >> 3u));
            cur = static_cast<uint64_t>(r3) |
                  (static_cast<uint64_t>(m0) << 9u) |
                  (static_cast<uint64_t>(m1) << 18u) |
                  (static_cast<uint64_t>(m2) << 27u) |
                  (static_cast<uint64_t>(rg) << 36u);
        }
    }
    if (exhaustive) {
        CHECK(total_masks == 4026169u);
        CHECK(pivot_changed_hits == 1466132u);
        CHECK(multi_col_hits == 277852u);
    } else {
        CHECK(pivot_changed_hits > 300u);
    }
}

void test_suite5_frob16() {
    std::printf("[5/8] Testing FROB16_ONDEMAND & FROB16_ORBIT_SORTED (VK/V0/ES + 251,895-orbit C_j transport)...\n");

    /* 1. Verify Kummer VK & Genus-1 ES chart SHA-256s */
    {
        uint16_t chart_vk[4][9][4];
        build_frob16_chart(FROB16_SEED_KUMMER_VK, chart_vk);
        uint8_t le_vk[4 * 8 * 4 * 2];
        std::size_t off = 0u;
        for (uint32_t g = 0u; g < 4u; ++g) {
            for (uint32_t s = 1u; s < 9u; ++s) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    le_vk[off++] = static_cast<uint8_t>(chart_vk[g][s][j] & 0xFFu);
                    le_vk[off++] = static_cast<uint8_t>((chart_vk[g][s][j] >> 8u) & 0xFFu);
                }
            }
        }
        char hex[65];
        sha256_hex(le_vk, sizeof(le_vk), hex);
        CHECK(std::strcmp(hex, "acc8aa5f9a92ac485232f9124dae7f2029160cc3dc28ff27fe859b97fc022130") == 0);
    }
    {
        uint16_t chart_es[4][9][4];
        build_frob16_chart(FROB16_SEED_GENUS1_ES, chart_es);
        uint8_t le_es[4 * 8 * 4 * 2];
        std::size_t off = 0u;
        for (uint32_t g = 0u; g < 4u; ++g) {
            for (uint32_t s = 1u; s < 9u; ++s) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    le_es[off++] = static_cast<uint8_t>(chart_es[g][s][j] & 0xFFu);
                    le_es[off++] = static_cast<uint8_t>((chart_es[g][s][j] >> 8u) & 0xFFu);
                }
            }
        }
        char hex[65];
        sha256_hex(le_es, sizeof(le_es), hex);
        CHECK(std::strcmp(hex, "f8846cd62f286dffddde7c2aa9641e99d514ebd65f142bbc00e96c5b176169d9") == 0);
    }

    /* 2. Build 251,895-orbit tables (5B packed for VK + 8B u64 for VK + V0 + ES) and verify exact Burnside SHAs */
    std::vector<uint8_t> scratch(frob16_orbit_build_scratch_bytes(), 0u);
    std::vector<uint8_t> stor5(frob16_orbit_storage_bytes(FROB16_KEY_5B_PACKED), 0u);
    std::vector<uint8_t> stor8(frob16_orbit_storage_bytes(FROB16_KEY_8B_U64), 0u);

    Frob16OrbitTable tbl_vk5, tbl_vk8;
    lynx_hash_t h_vk5, h_vk8, h_v0, h_es;
    char hex[65];

    CHECK(frob16_orbit_table_build(
        FROB16_SEED_KUMMER_VK, FROB16_KEY_5B_PACKED,
        stor5.data(), stor5.size(), scratch.data(), scratch.size(),
        &tbl_vk5, &h_vk5) == LYNX_SUCCESS);
    CHECK(tbl_vk5.logical_bytes == 9320115u);
    hash_to_hex(h_vk5, hex);
    CHECK(std::strcmp(hex, "d0864a89635ff9407221a28aa944a48276c06ea6a85d9a2309b883e2458ababe") == 0);
#if defined(NDEBUG) && !defined(LYNX_TEST_SANITIZER)
    verify_frob16_transport_for_table(tbl_vk5, true);  /* Exact 4,026,169 masks in Release! */
#else
    verify_frob16_transport_for_table(tbl_vk5, false); /* Strided in Debug/ASan */
#endif

    CHECK(frob16_orbit_table_build(
        FROB16_SEED_KUMMER_VK, FROB16_KEY_8B_U64,
        stor8.data(), stor8.size(), scratch.data(), scratch.size(),
        &tbl_vk8, &h_vk8) == LYNX_SUCCESS);
    CHECK(tbl_vk8.logical_bytes == 10075800u);
    hash_to_hex(h_vk8, hex);
    CHECK(std::strcmp(hex, "d0864a89635ff9407221a28aa944a48276c06ea6a85d9a2309b883e2458ababe") == 0);
    verify_frob16_transport_for_table(tbl_vk8, false);

    /* Rational V0 & Genus-1 ES rep-inv SHAs (reusing stor8) */
    Frob16OrbitTable tbl_cmp;
    CHECK(frob16_orbit_table_build(
        FROB16_SEED_RATIONAL_V0, FROB16_KEY_8B_U64,
        stor8.data(), stor8.size(), scratch.data(), scratch.size(),
        &tbl_cmp, &h_v0) == LYNX_SUCCESS);
    hash_to_hex(h_v0, hex);
    CHECK(std::strcmp(hex, "1a1d563a40225397384d1770655ed221a6e74ec976558c96a2198af3ef2ae55e") == 0);

    CHECK(frob16_orbit_table_build(
        FROB16_SEED_GENUS1_ES, FROB16_KEY_8B_U64,
        stor8.data(), stor8.size(), scratch.data(), scratch.size(),
        &tbl_cmp, &h_es) == LYNX_SUCCESS);
    hash_to_hex(h_es, hex);
    CHECK(std::strcmp(hex, "130e3358571bbc5bc8bd85c76811c494ed3283d32cfea0ed0fba081f4b05b17d") == 0);

    /* 3. Differential stripe decode: FROB16_ONDEMAND vs FROB16_ORBIT_SORTED (attached & explicit 5B table) */
    LrcPlan p_on, p_orb;
    CHECK(lrc_plan_init(LRC_VAR_ARENA_FROB16_ONDEMAND, 32u, 4u, 4u, nullptr, &p_on) == LYNX_SUCCESS);
    CHECK(lrc_plan_init(LRC_VAR_ARENA_FROB16_ORBIT_SORTED, 32u, 4u, 4u, nullptr, &p_orb) == LYNX_SUCCESS);

    verify_multi_isa_encode_and_decode(p_on, 320u, {1u, 5u, 10u, 14u, 18u, 22u, 27u, 35u}, 5001u);

    StripeBuf st;
    const std::size_t sb = 320u;
    st.init(p_orb, sb, 5002u);
    std::vector<uint8_t> ws_dec(lrc_workspace_bytes(&p_orb, LRC_OP_DECODE, sb), 0u);

    /* Unattached FROB16_ORBIT_SORTED MUST return LYNX_NOT_INITIALIZED in lrc_decode_erased (never silent fallback!) */
    {
        const uint32_t er2[2] = {0u, 1u};
        std::vector<const uint8_t*> in_u(40u, nullptr);
        for (uint32_t nd = 2u; nd < 40u; ++nd) { in_u[nd] = st.shards[nd].data(); }
        std::vector<uint8_t> r0(sb, 0xA5u), r1(sb, 0x5Au);
        uint8_t* outs[2] = {r0.data(), r1.data()};
        CHECK(lrc_decode_erased(&p_orb, nullptr, er2, 2u, in_u.data(), outs, sb, ws_dec.data(), ws_dec.size()) == LYNX_NOT_INITIALIZED);
        CHECK(r0[0] == 0xA5u && r1[0] == 0x5Au);
        /* Mismatched seed attach (ES table on VK plan) rejected with LYNX_INVALID_ARGUMENT */
        CHECK(lrc_plan_attach_frob16_orbit_table(&p_orb, &tbl_cmp) == LYNX_INVALID_ARGUMENT);
        /* Attach matching VK 5B table -> unified lrc_decode_erased now succeeds via orbit table! */
        CHECK(lrc_plan_attach_frob16_orbit_table(&p_orb, &tbl_vk5) == LYNX_SUCCESS);
        CHECK(lrc_decode_erased(&p_orb, nullptr, er2, 2u, in_u.data(), outs, sb, ws_dec.data(), ws_dec.size()) == LYNX_SUCCESS);
        CHECK(r0 == st.shards[0] && r1 == st.shards[1]);
    }

    const std::vector<std::vector<uint32_t>> patterns = {
        {2u},                                              /* 1 loss: pure local peel */
        {0u, 3u, 8u, 11u, 16u, 34u, 24u, 35u},            /* 8 losses: 2 per group (cost 4) */
        {3u, 5u, 6u, 7u, 32u, 12u, 20u, 28u},             /* 8 losses: 5 in group 0 + 3 singletons (cost 4) */
        {1u, 4u, 9u, 37u, 39u},                            /* 5 losses: cost 3 (padded to cost 4) */
        {36u, 37u, 38u, 39u},                              /* 4 globals erased (cost 4) */
        {16u, 19u, 21u, 34u, 38u}                          /* 5 losses: 4 in group 2 + 1 global (cost 4) */
    };
    const std::vector<LynxCpuIsa> isas = supported_host_isas();
    for (std::size_t pi = 0u; pi < patterns.size(); ++pi) {
        const auto& er = patterns[pi];
        std::vector<const uint8_t*> in_s(40u, nullptr);
        std::vector<bool> is_er(40u, false);
        for (uint32_t nd : er) { is_er[nd] = true; }
        for (uint32_t nd = 0u; nd < 40u; ++nd) {
            if (!is_er[nd]) { in_s[nd] = st.shards[nd].data(); }
        }
        for (LynxCpuIsa isa : isas) {
            const KernelTable* kt = kernel_table_for_isa(isa);
            CHECK(kt != nullptr);
            std::vector<std::vector<uint8_t>> r_on(er.size(), std::vector<uint8_t>(sb, 0u));
            std::vector<std::vector<uint8_t>> r_orb(er.size(), std::vector<uint8_t>(sb, 0u));
            std::vector<uint8_t*> p1(er.size()), p2(er.size());
            for (std::size_t e = 0u; e < er.size(); ++e) {
                p1[e] = r_on[e].data();
                p2[e] = r_orb[e].data();
            }
            CHECK(lrc_decode_erased(&p_on, kt, er.data(), static_cast<uint32_t>(er.size()),
                                    in_s.data(), p1.data(), sb, ws_dec.data(), ws_dec.size()) == LYNX_SUCCESS);
            CHECK(lrc_decode_erased_frob16_orbit(&p_orb, &tbl_vk5, kt, er.data(), static_cast<uint32_t>(er.size()),
                                                 in_s.data(), p2.data(), sb, ws_dec.data(), ws_dec.size()) == LYNX_SUCCESS);
            for (std::size_t e = 0u; e < er.size(); ++e) {
                CHECK(r_on[e] == st.shards[er[e]]);
                CHECK(r_orb[e] == st.shards[er[e]]);
            }
        }
    }
}

/* ========================================================================== */
/* Suite 6: D32, A32, D64, A64 Transpose & SCALAR_64_8_8 Comparator           */
/* ========================================================================== */

void test_transpose_variant(
    LrcArenaVariant var,
    const char*     exp_app_sha,
    uint32_t        exp_pairs,
    uint32_t        exp_pair_pkts,
    const uint32_t  exp_hist_vals[4][2],
    uint32_t        exp_hist_cnt) {
    LrcPlan plan;
    CHECK(lrc_plan_init(var, 0u, 0u, 0u, nullptr, &plan) == LYNX_SUCCESS);
    const uint32_t h     = plan.r;
    const uint32_t n_g   = (plan.is_all_symbol != 0u) ? 10u : 9u;
    const std::size_t pb = plan.symbol_bytes;
    const std::size_t sb = static_cast<std::size_t>(h) * pb;

    /* 1. Appendix A packet SHA-256 verification */
    std::vector<std::vector<uint8_t>> d_bufs(plan.k, std::vector<uint8_t>(sb, 0u));
    std::vector<const uint8_t*> d_ptrs(plan.k);
    for (uint32_t g = 0u; g < h; ++g) {
        for (uint32_t s = 1u; s < n_g; ++s) {
            if (plan.is_all_symbol != 0u && g == 0u && s <= h) {
                continue;
            }
            const uint32_t ext_nd = group_slot_to_ext(&plan, g, s);
            for (uint32_t t = 0u; t < h; ++t) {
                d_bufs[ext_nd][t * pb] = appendix_a_val(g, s - 1u, t);
            }
        }
    }
    for (uint32_t d = 0u; d < plan.k; ++d) { d_ptrs[d] = d_bufs[d].data(); }
    std::vector<std::vector<uint8_t>> l_bufs(h, std::vector<uint8_t>(sb, 0u));
    std::vector<std::vector<uint8_t>> g_bufs(h, std::vector<uint8_t>(sb, 0u));
    std::vector<uint8_t*> l_ptrs(h), g_ptrs(h);
    for (uint32_t i = 0u; i < h; ++i) { l_ptrs[i] = l_bufs[i].data(); g_ptrs[i] = g_bufs[i].data(); }
    std::vector<uint8_t> ws_enc(lrc_workspace_bytes(&plan, LRC_OP_ENCODE, sb), 0u);
    CHECK(lrc_encode(&plan, nullptr, d_ptrs.data(), l_ptrs.data(), g_ptrs.data(), sb, ws_enc.data(), ws_enc.size()) == LYNX_SUCCESS);

    /* Blob order: locals[g=0..h-1][t=0..h-1], then globals[t=0..h-1][j=0..h-1] */
    std::vector<uint8_t> blob;
    for (uint32_t g = 0u; g < h; ++g) {
        for (uint32_t t = 0u; t < h; ++t) {
            blob.insert(blob.end(), l_bufs[g].begin() + static_cast<std::ptrdiff_t>(t * pb),
                        l_bufs[g].begin() + static_cast<std::ptrdiff_t>((t + 1u) * pb));
        }
    }
    for (uint32_t t = 0u; t < h; ++t) {
        for (uint32_t j = 0u; j < h; ++j) {
            blob.insert(blob.end(), g_bufs[j].begin() + static_cast<std::ptrdiff_t>(t * pb),
                        g_bufs[j].begin() + static_cast<std::ptrdiff_t>((t + 1u) * pb));
        }
    }
    char hex[65];
    sha256_hex(blob.data(), blob.size(), hex);
    CHECK(std::strcmp(hex, exp_app_sha) == 0);

    /* 2. Write histogram verification */
    uint32_t hist[32];
    uint32_t max_w = 0u;
    CHECK(lrc_measure_write_histogram(&plan, true, hist, &max_w) == LYNX_SUCCESS);
    for (uint32_t i = 0u; i < exp_hist_cnt; ++i) {
        CHECK(hist[exp_hist_vals[i][0]] == exp_hist_vals[i][1]);
    }

    /* 3. Exhaustive None-poisoned same-group pair repairs across ALL exp_pairs pairs! */
    StripeBuf st;
    const std::size_t test_sb = sb * 2u; /* 2 symbols per packet (64 B for D32/A32, 512 B for D64/A64) */
    const std::size_t test_pb = test_sb / h;
    st.init(plan, test_sb, 6000u + static_cast<uint64_t>(var));
    std::vector<uint8_t> ws_rep(lrc_workspace_bytes(&plan, LRC_OP_REPAIR_SUBPKT, test_sb), 0u);

    uint32_t checked_pairs = 0u;
    for (uint32_t tg = 0u; tg < h; ++tg) {
        for (uint32_t sa = 0u; sa < n_g; ++sa) {
            for (uint32_t sb_slot = sa + 1u; sb_slot < n_g; ++sb_slot) {
                const uint32_t er[2] = {
                    group_slot_to_ext(&plan, tg, sa),
                    group_slot_to_ext(&plan, tg, sb_slot)
                };
                LrcRepairPlan rp;
                CHECK(lrc_plan_repair(&plan, er, 2u, &rp) == LYNX_SUCCESS);
                CHECK(rp.packets_read == exp_pair_pkts);
                CHECK(rp.is_fast_schedule == 1u);

                std::vector<const uint8_t*> hp(static_cast<std::size_t>(plan.n) * h, nullptr);
                for (uint32_t nd = 0u; nd < plan.n; ++nd) {
                    for (uint32_t ps = 0u; ps < h; ++ps) {
                        if (rp.helper_mask[nd * h + ps] != 0u) {
                            hp[nd * h + ps] = st.shards[nd].data() + static_cast<std::size_t>(ps) * test_pb;
                        }
                    }
                }
                std::vector<uint8_t> r0(test_sb, 0xCCu), r1(test_sb, 0xDDu);
                uint8_t* outs[2] = {r0.data(), r1.data()};
                CHECK(lrc_repair_subpackets(&plan, nullptr, er, 2u, hp.data(), outs, test_sb, ws_rep.data(), ws_rep.size()) == LYNX_SUCCESS);
                CHECK(r0 == st.shards[er[0]] && r1 == st.shards[er[1]]);
                ++checked_pairs;
            }
        }
    }
    CHECK(checked_pairs == exp_pairs);

    /* 4. Single-disk repair (incl. global parity!) + general multi-loss + 6-ISA differential */
    const uint32_t glob0 = plan.k + plan.l;
    verify_multi_isa_encode_and_decode(plan, test_sb, {glob0}, 6100u + static_cast<uint64_t>(var));
    verify_multi_isa_encode_and_decode(plan, test_sb, {0u, plan.k, plan.group_starts[1], plan.group_starts[1] + 2u}, 6200u + static_cast<uint64_t>(var));
}

void test_suite6_transpose_and_scalar64() {
    std::printf("[6/8] Testing D32/A32/D64/A64 Transpose (ALL 144/180/288/360 None-poisoned pairs) & SCALAR_64_8_8...\n");
    static const uint32_t kHistD32[4][2] = {{6u, 32u}, {7u, 96u}, {0u, 0u}, {0u, 0u}};
    static const uint32_t kHistA32[4][2] = {{6u, 20u}, {9u, 27u}, {10u, 27u}, {13u, 54u}};
    static const uint32_t kHistD64[4][2] = {{10u, 64u}, {11u, 448u}, {0u, 0u}, {0u, 0u}};
    static const uint32_t kHistA64[4][2] = {{10u, 8u}, {13u, 63u}, {14u, 63u}, {17u, 378u}};

    test_transpose_variant(
        LRC_VAR_ARENA_D32_TRANSPOSE,
        "6b3173631c1970be3d83ef9938dd3865870bbb5d0b41d35197348ded54490c6b",
        144u, 56u, kHistD32, 2u);
    test_transpose_variant(
        LRC_VAR_ARENA_A32_TRANSPOSE,
        "22c198a47fc67e1d9ff16030002e10c5e49a6272a2ee8734c1a9333a94703bbf",
        180u, 59u, kHistA32, 4u);
    test_transpose_variant(
        LRC_VAR_ARENA_D64_TRANSPOSE,
        "43324c1c758619f724e68b0490bbfd5dfe7b687e8aaeadea73f466053e14eef8",
        288u, 120u, kHistD64, 2u);
    test_transpose_variant(
        LRC_VAR_ARENA_A64_TRANSPOSE,
        "142679339ebbf1672d1b36b4dded9c754843249c728d510c1242684a1266973c",
        360u, 127u, kHistA64, 4u);

    /* SCALAR_64_8_8 comparator exact coefficient SHA-256 + Appendix A golden + multi-loss + 6-ISA */
    {
        LrcPlan s64;
        CHECK(lrc_plan_init(LRC_VAR_ARENA_SCALAR_64_8_8, 64u, 8u, 8u, nullptr, &s64) == LYNX_SUCCESS);
        std::vector<uint8_t> cbuf;
        for (uint32_t d = 0u; d < 64u; ++d) {
            for (uint32_t r = 0u; r < 8u; ++r) {
                const uint32_t v = s64.c32[r][d];
                cbuf.push_back(static_cast<uint8_t>(v & 0xFFu));
                cbuf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
                cbuf.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
                cbuf.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
            }
        }
        char hex[65];
        sha256_hex(cbuf.data(), cbuf.size(), hex);
        CHECK(std::strcmp(hex, "9e5e156fabd00780b546f95f73df5471d37b9a1880e8763bb7304fb1b2ae8eb7") == 0);

        /* Appendix A golden on 4B symbols: value in byte 0, 0 in bytes 1..3 */
        std::vector<std::vector<uint8_t>> d_bufs(64u, std::vector<uint8_t>(4u, 0u));
        std::vector<const uint8_t*> d_ptrs(64u);
        for (uint32_t g = 0u; g < 8u; ++g) {
            for (uint32_t i = 0u; i < 8u; ++i) {
                d_bufs[8u * g + i][0] = appendix_a_val(g, i, 0u);
                d_ptrs[8u * g + i] = d_bufs[8u * g + i].data();
            }
        }
        std::vector<std::vector<uint8_t>> l_bufs(8u, std::vector<uint8_t>(4u, 0u));
        std::vector<std::vector<uint8_t>> g_bufs(8u, std::vector<uint8_t>(4u, 0u));
        std::vector<uint8_t*> l_ptrs(8u), g_ptrs(8u);
        for (uint32_t i = 0u; i < 8u; ++i) { l_ptrs[i] = l_bufs[i].data(); g_ptrs[i] = g_bufs[i].data(); }
        std::vector<uint8_t> ws(lrc_workspace_bytes(&s64, LRC_OP_ENCODE, 4u), 0u);
        CHECK(lrc_encode(&s64, nullptr, d_ptrs.data(), l_ptrs.data(), g_ptrs.data(), 4u, ws.data(), ws.size()) == LYNX_SUCCESS);

        static const uint32_t kExp64[8] = {
            0xAD3CDD07u, 0xFDDEC3D1u, 0x29401517u, 0x04905955u,
            0x8A205C88u, 0x897705C0u, 0x7CA5D087u, 0xB2091AADu
        };
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t got = static_cast<uint32_t>(g_bufs[r][0]) |
                                 (static_cast<uint32_t>(g_bufs[r][1]) << 8u) |
                                 (static_cast<uint32_t>(g_bufs[r][2]) << 16u) |
                                 (static_cast<uint32_t>(g_bufs[r][3]) << 24u);
            CHECK(got == kExp64[r]);
        }
        verify_multi_isa_encode_and_decode(s64, 256u, {0u, 1u, 8u, 9u, 16u, 17u, 24u, 72u}, 6900u);
    }

    /* R2 [D-R1-P1-3]: 4 KiB physical sector-tiled impulse checks on D32 & D64 at S = 64 KiB! */
    {
        auto check_4k_sector_writes = [](LrcArenaVariant var, uint32_t data_idx, std::size_t byte_off, uint32_t max_allowed) {
            LrcPlan plan;
            CHECK(lrc_plan_init(var, 0u, 0u, 0u, nullptr, &plan) == LYNX_SUCCESS);
            const std::size_t sb = 65536u; /* 64 KiB -> pkt_b = 16 KiB (D32) / 8 KiB (D64) */
            StripeBuf base;
            base.init(plan, sb, 6950u + static_cast<uint64_t>(var));

            std::vector<std::vector<uint8_t>> d_mod(plan.k);
            std::vector<const uint8_t*> d_ptrs(plan.k);
            for (uint32_t i = 0u; i < plan.k; ++i) {
                d_mod[i] = base.shards[i];
                d_ptrs[i] = d_mod[i].data();
            }
            d_mod[data_idx][byte_off] ^= 0x5Au;

            std::vector<std::vector<uint8_t>> l_mod(plan.l, std::vector<uint8_t>(sb, 0u));
            std::vector<std::vector<uint8_t>> g_mod(plan.r, std::vector<uint8_t>(sb, 0u));
            std::vector<uint8_t*> l_ptrs(plan.l), g_ptrs(plan.r);
            for (uint32_t g = 0u; g < plan.l; ++g) { l_ptrs[g] = l_mod[g].data(); }
            for (uint32_t j = 0u; j < plan.r; ++j) { g_ptrs[j] = g_mod[j].data(); }
            std::vector<uint8_t> ws(lrc_workspace_bytes(&plan, LRC_OP_ENCODE, sb), 0u);
            CHECK(lrc_encode(&plan, nullptr, d_ptrs.data(), l_ptrs.data(), g_ptrs.data(), sb, ws.data(), ws.size()) == LYNX_SUCCESS);

            uint32_t touched_4k = 1u; /* modified 4 KiB sector on data_idx */
            const std::size_t n_sec = sb / 4096u;
            for (uint32_t g = 0u; g < plan.l; ++g) {
                for (std::size_t sc = 0u; sc < n_sec; ++sc) {
                    if (std::memcmp(l_mod[g].data() + sc * 4096u, base.shards[plan.k + g].data() + sc * 4096u, 4096u) != 0) {
                        ++touched_4k;
                    }
                }
            }
            for (uint32_t j = 0u; j < plan.r; ++j) {
                for (std::size_t sc = 0u; sc < n_sec; ++sc) {
                    if (std::memcmp(g_mod[j].data() + sc * 4096u, base.shards[plan.k + plan.l + j].data() + sc * 4096u, 4096u) != 0) {
                        ++touched_4k;
                    }
                }
            }
            CHECK(touched_4k == max_allowed);
        };
        /* D32 (S=64 KiB, pkt_b=16 KiB): diagonal t==g -> 6 sectors, off-diagonal t!=g -> 7 sectors! */
        check_4k_sector_writes(LRC_VAR_ARENA_D32_TRANSPOSE, 4u, 12288u, 6u);
        check_4k_sector_writes(LRC_VAR_ARENA_D32_TRANSPOSE, 4u, 28672u, 7u);
        /* D64 (S=64 KiB, pkt_b=8 KiB): diagonal t==g -> 10 sectors, off-diagonal t!=g -> 11 sectors! */
        check_4k_sector_writes(LRC_VAR_ARENA_D64_TRANSPOSE, 0u, 4096u, 10u);
        check_4k_sector_writes(LRC_VAR_ARENA_D64_TRANSPOSE, 7u, 12288u, 11u);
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
    auth.struct_size = sizeof(lynx_integrity_t);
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
        LrcPlan p300, p308;
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 32u, 4u, 4u, &wh, &p300) == LYNX_SUCCESS);
        CHECK(lrc_plan_init(LRC_VAR_P308_H4_ORBIT, 16u, 2u, 4u, &wh, &p308) == LYNX_SUCCESS);

        lynx_ec_t ec;
        std::memset(&ec, 0, sizeof(ec));
        ec.struct_size = sizeof(ec);
        ec.mode        = LYNX_EC_AUTH_PMDS;

        lynx_leaf_t leaf;
        std::memset(&leaf, 0, sizeof(leaf));
        lynx_integrity_t leaf_auth;
        std::memset(&leaf_auth, 0, sizeof(leaf_auth));
        leaf_auth.struct_size = sizeof(leaf_auth);
        leaf_auth.scheme      = LYNX_LEAF_SHA256;
        leaf_auth.leaves      = &leaf;
        leaf_auth.leaf_count  = 1u;

        lynx_error_report_t rep;
        std::memset(&rep, 0xAB, sizeof(rep));
        rep.struct_size = sizeof(rep);
        const lynx_error_report_t rep_snap = rep;

        CHECK(lrc_locate_and_correct(&p300, nullptr, &ec, nullptr, nullptr, 0u, nullptr, 64u, &rep, true, nullptr, 0u) == LYNX_AUTH_REQUIRED);
        CHECK(lrc_locate_and_correct(&p300, nullptr, &ec, &leaf_auth, nullptr, 0u, nullptr, 64u, &rep, true, nullptr, 0u) == LYNX_AUTH_REQUIRED);
        CHECK(lrc_p308_auth_locate_e3(&p308, nullptr, nullptr, nullptr, 64u, &rep, true, nullptr, 0u) == LYNX_AUTH_REQUIRED);
        CHECK(lrc_p308_auth_locate_e3(&p308, nullptr, &leaf_auth, nullptr, 64u, &rep, true, nullptr, 0u) == LYNX_AUTH_REQUIRED);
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
            lynx_ec_t ec;
            std::memset(&ec, 0, sizeof(ec));
            ec.struct_size = sizeof(ec);
            ec.mode        = LYNX_EC_AUTH_PMDS;
            lynx_error_report_t rep;
            std::memset(&rep, 0, sizeof(rep));
            rep.struct_size = sizeof(rep);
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
        lynx_ec_t ec_pmds;
        std::memset(&ec_pmds, 0, sizeof(ec_pmds));
        ec_pmds.struct_size = sizeof(ec_pmds);
        ec_pmds.mode        = LYNX_EC_AUTH_PMDS;
        lynx_error_report_t rep5;
        std::memset(&rep5, 0x55, sizeof(rep5));
        rep5.struct_size = sizeof(rep5);
        const lynx_error_report_t rep5_snap = rep5;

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
        lynx_ec_t ec_bdd = ec_pmds;
        ec_bdd.mode = LYNX_EC_BOUNDED_DISTANCE;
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

    /* 7.3 Profile 305 (d=5, 16+2+3): E-15 weight-3 silent-miscorrection witness [10..12]->[14,20]
     *     PLUS positive e=1, e=2, e=3 authenticated heal! */
    {
        LrcPlan p305;
        CHECK(lrc_plan_init(LRC_VAR_P305_H3_CERTIFIED, 16u, 2u, 3u, &wh, &p305) == LYNX_SUCCESS);
        const std::size_t sb = 64u;
        StripeBuf clean;
        clean.init(p305, sb, 7305u);
        const lynx_integrity_t auth = make_stripe_auth(p305, clean, 105u, 3u);
        std::vector<uint8_t> ws(lrc_workspace_bytes(&p305, LRC_OP_LOCATE_EC, sb), 0u);

        /* Positive e=3 authenticated heal (2+1 across groups) */
        {
            std::vector<std::vector<uint8_t>> work = clean.shards;
            work[2][3]  ^= 0x41u;
            work[9][3]  ^= 0x72u;
            work[13][3] ^= 0xC5u;
            std::vector<lynx_rw_t> rw(p305.n);
            for (uint32_t i = 0u; i < p305.n; ++i) { rw[i] = {work[i].data(), sb}; }
            lynx_ec_t ec;
            std::memset(&ec, 0, sizeof(ec));
            ec.struct_size = sizeof(ec);
            ec.mode        = LYNX_EC_AUTH_PMDS;
            lynx_error_report_t rep;
            std::memset(&rep, 0, sizeof(rep));
            rep.struct_size = sizeof(rep);
            CHECK(lrc_locate_and_correct(&p305, nullptr, &ec, &auth, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep.errors == 3u && rep.authenticated == 1u);
            CHECK(work == clean.shards);
        }

        /* Distance-5 weight-5 codeword on [10, 11, 12, 14, 20] (4 in Group 1 + global P2 = node 20):
         * fault [10, 11, 12] (wt 3) aliases candidate [14, 20] (wt 2)! */
        uint8_t m3[9], iv3[9], r3[3];
        const uint32_t grp1_4[4] = {10u, 11u, 12u, 14u};
        /* Enforce local XOR in group 1: e10^e11^e12^e14 = 0 => e14 = e10^e11^e12;
         * Enforce P0, P1 = 0, P2 = e20 (= 1): 3x3 for (e10, e11, e12) -> wait:
         * P0, P1, P2: sum_{i=0..2} e_i*(C[j][grp1_4[i]] ^ C[j][14]) = delta_{j,2}*1! */
        for (uint32_t j = 0u; j < 3u; ++j) {
            for (uint32_t c = 0u; c < 3u; ++c) {
                m3[j * 3u + c] = static_cast<uint8_t>(p305.c8[j][grp1_4[c]] ^ p305.c8[j][14u]);
            }
            r3[j] = (j == 2u) ? 1u : 0u;
        }
        CHECK(mat_inv_gf8(m3, iv3, 3u));
        uint8_t e10 = 0u, e11 = 0u, e12 = 0u;
        for (uint32_t j = 0u; j < 3u; ++j) {
            e10 = static_cast<uint8_t>(e10 ^ gf8_mul_s(iv3[0u * 3u + j], r3[j]));
            e11 = static_cast<uint8_t>(e11 ^ gf8_mul_s(iv3[1u * 3u + j], r3[j]));
            e12 = static_cast<uint8_t>(e12 ^ gf8_mul_s(iv3[2u * 3u + j], r3[j]));
        }
        CHECK(e10 != 0u && e11 != 0u && e12 != 0u);
        std::vector<std::vector<uint8_t>> w3 = clean.shards;
        w3[10][0] ^= e10;
        w3[11][0] ^= e11;
        w3[12][0] ^= e12;
        const auto w3_snap = w3;
        std::vector<lynx_rw_t> rw3(p305.n);
        for (uint32_t i = 0u; i < p305.n; ++i) { rw3[i] = {w3[i].data(), sb}; }
        lynx_ec_t ec_bdd, ec_pmds;
        std::memset(&ec_bdd, 0, sizeof(ec_bdd));
        ec_bdd.struct_size = sizeof(ec_bdd);
        ec_bdd.mode        = LYNX_EC_BOUNDED_DISTANCE;
        ec_pmds            = ec_bdd;
        ec_pmds.mode       = LYNX_EC_AUTH_PMDS;
        lynx_error_report_t rep3;
        std::memset(&rep3, 0, sizeof(rep3));
        rep3.struct_size = sizeof(rep3);
        /* BDD (e <= 2) & AUTH_PMDS capped at max_errors = 2 MUST reject colliding [14, 20] with 0 mutations! */
        CHECK(lrc_locate_and_correct(&p305, nullptr, &ec_bdd, &auth, nullptr, 0u, rw3.data(), sb, &rep3, true, ws.data(), ws.size()) == LYNX_INTEGRITY_FAILURE);
        CHECK(w3 == w3_snap);
        lynx_ec_t ec_pmds_cap2 = ec_pmds;
        ec_pmds_cap2.max_errors = 2u;
        CHECK(lrc_locate_and_correct(&p305, nullptr, &ec_pmds_cap2, &auth, nullptr, 0u, rw3.data(), sb, &rep3, true, ws.data(), ws.size()) == LYNX_INTEGRITY_FAILURE);
        CHECK(w3 == w3_snap);
        /* Uncapped AUTH_PMDS rejects colliding [14, 20] via SHA-256 AND heals the true admissible Delta=2 triple [10, 11, 12]! */
        CHECK(lrc_locate_and_correct(&p305, nullptr, &ec_pmds, &auth, nullptr, 0u, rw3.data(), sb, &rep3, true, ws.data(), ws.size()) == LYNX_SUCCESS);
        CHECK(rep3.errors == 3u && rep3.authenticated == 1u && w3 == clean.shards);

        /* Beyond-PMDS weight-4 trap [10, 11, 12, 14] (Delta = 3 > r - 1 = 2) aliasing weight-1 [20]:
         * MUST be rejected by BOTH BDD and uncapped AUTH_PMDS with LYNX_INTEGRITY_FAILURE & 0 mutations! */
        const uint8_t e14 = static_cast<uint8_t>(e10 ^ e11 ^ e12);
        std::vector<std::vector<uint8_t>> w4 = clean.shards;
        w4[10][0] ^= e10;
        w4[11][0] ^= e11;
        w4[12][0] ^= e12;
        w4[14][0] ^= e14;
        const auto w4_snap = w4;
        std::vector<lynx_rw_t> rw4(p305.n);
        for (uint32_t i = 0u; i < p305.n; ++i) { rw4[i] = {w4[i].data(), sb}; }
        CHECK(lrc_locate_and_correct(&p305, nullptr, &ec_bdd, &auth, nullptr, 0u, rw4.data(), sb, &rep3, true, ws.data(), ws.size()) == LYNX_INTEGRITY_FAILURE);
        CHECK(lrc_locate_and_correct(&p305, nullptr, &ec_pmds, &auth, nullptr, 0u, rw4.data(), sb, &rep3, true, ws.data(), ws.size()) == LYNX_INTEGRITY_FAILURE);
        CHECK(w4 == w4_snap);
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
                lynx_ec_t ec;
                std::memset(&ec, 0, sizeof(ec));
                ec.struct_size = sizeof(ec);
                ec.mode        = LYNX_EC_AUTH_PMDS;
                lynx_error_report_t rep;
                std::memset(&rep, 0, sizeof(rep));
                rep.struct_size = sizeof(rep);
                CHECK(lrc_locate_and_correct(&p12, nullptr, &ec, &auth, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 2u && rep.authenticated == 1u);
                CHECK(work == clean.shards);
                ++ok_49;
            }
        }
        CHECK(ok_49 == 49u);
    }

    /* 7.5 Profile 308 (16+2+4): 18-probe e=3 authenticated heal (2+1 & 1+1+global) +
     *     Part 1 Pure-Data Weight-4 Parity-Reencode-Bypassing Trap Rejection! */
    {
        LrcPlan p308;
        CHECK(lrc_plan_init(LRC_VAR_P308_H4_ORBIT, 16u, 2u, 4u, &wh, &p308) == LYNX_SUCCESS);
        const std::size_t sb = 64u;
        StripeBuf clean;
        clean.init(p308, sb, 7308u);
        const lynx_integrity_t auth = make_stripe_auth(p308, clean, 308u, 9u);
        std::vector<uint8_t> ws(lrc_workspace_bytes(&p308, LRC_OP_LOCATE_EC, sb), 0u);

        /* Positive 2+1 and 1+1+global heals */
        const uint32_t pos_cases[3][3] = {
            {0u, 5u, 11u},   /* 2 in A + 1 in B */
            {3u, 10u, 17u},  /* 1 in A + 2 in B (incl. local XOR L1=17) */
            {2u, 12u, 20u}   /* 1 in A + 1 in B + global P2=20 */
        };
        for (uint32_t ci = 0u; ci < 3u; ++ci) {
            std::vector<std::vector<uint8_t>> work = clean.shards;
            work[pos_cases[ci][0]][7] ^= 0x3Au;
            work[pos_cases[ci][1]][7] ^= 0x91u;
            work[pos_cases[ci][2]][7] ^= 0x57u;
            std::vector<lynx_rw_t> rw(22u);
            for (uint32_t i = 0u; i < 22u; ++i) { rw[i] = {work[i].data(), sb}; }
            lynx_error_report_t rep;
            std::memset(&rep, 0, sizeof(rep));
            rep.struct_size = sizeof(rep);
            CHECK(lrc_p308_auth_locate_e3(&p308, nullptr, &auth, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep.errors == 3u && rep.authenticated == 1u);
            CHECK(work == clean.shards);
        }

        /* Part 1 pure-data weight-4 trap on 308: 4 in A (D0..D3) + 3 in B (D8..D10) -> weight-7 codeword */
        uint8_t m4[16], iv4[16], rhs4[4];
        const uint32_t pairs[5][2] = {{0u, 1u}, {0u, 2u}, {0u, 3u}, {8u, 9u}, {8u, 10u}};
        for (uint32_t r = 0u; r < 4u; ++r) {
            for (uint32_t c = 0u; c < 4u; ++c) {
                m4[r * 4u + c] = static_cast<uint8_t>(p308.c8[r][pairs[c][0]] ^ p308.c8[r][pairs[c][1]]);
            }
            rhs4[r] = static_cast<uint8_t>(p308.c8[r][pairs[4][0]] ^ p308.c8[r][pairs[4][1]]);
        }
        CHECK(mat_inv_gf8(m4, iv4, 4u));
        uint8_t s4[4];
        for (uint32_t i = 0u; i < 4u; ++i) {
            uint8_t acc = 0u;
            for (uint32_t j = 0u; j < 4u; ++j) {
                acc = static_cast<uint8_t>(acc ^ gf8_mul_s(iv4[i * 4u + j], rhs4[j]));
            }
            s4[i] = acc;
        }
        /* Fault4 = {D1(s4[0]), D2(s4[1]), D3(s4[2]), D10(1)} -> aliases Cand3 = {D0, D8, D9}! */
        std::vector<std::vector<uint8_t>> trap4 = clean.shards;
        trap4[1][0]  ^= s4[0];
        trap4[2][0]  ^= s4[1];
        trap4[3][0]  ^= s4[2];
        trap4[10][0] ^= 1u;
        const auto trap4_snap = trap4;
        std::vector<lynx_rw_t> rw4(22u);
        for (uint32_t i = 0u; i < 22u; ++i) { rw4[i] = {trap4[i].data(), sb}; }
        lynx_error_report_t rep4;
        std::memset(&rep4, 0, sizeof(rep4));
        rep4.struct_size = sizeof(rep4);
        CHECK(lrc_p308_auth_locate_e3(&p308, nullptr, &auth, rw4.data(), sb, &rep4, true, ws.data(), ws.size()) == LYNX_INTEGRITY_FAILURE);
        CHECK(trap4 == trap4_snap);

        /* 7.6 Clean stripe (syndrome == 0) with valid auth under BOTH BDD & AUTH_PMDS + locate-only mode */
        {
            std::vector<std::vector<uint8_t>> clean_copy = clean.shards;
            std::vector<lynx_rw_t> rw_clean(22u);
            for (uint32_t i = 0u; i < 22u; ++i) { rw_clean[i] = {clean_copy[i].data(), sb}; }
            lynx_ec_t ec_b, ec_p;
            std::memset(&ec_b, 0, sizeof(ec_b));
            ec_b.struct_size = sizeof(ec_b);
            ec_b.mode        = LYNX_EC_BOUNDED_DISTANCE;
            ec_p             = ec_b;
            ec_p.mode        = LYNX_EC_AUTH_PMDS;
            lynx_error_report_t rep_c;
            std::memset(&rep_c, 0, sizeof(rep_c));
            rep_c.struct_size = sizeof(rep_c);
            CHECK(lrc_locate_and_correct(&p308, nullptr, &ec_b, &auth, nullptr, 0u, rw_clean.data(), sb, &rep_c, true, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep_c.errors == 0u && rep_c.erasures == 0u && rep_c.authenticated == 1u);
            /* R2 [D-R1-A63-P0-3]: LYNX_EC_AUTH_PMDS withheld on 308 -> MUST return LYNX_UNSUPPORTED! */
            CHECK(lrc_locate_and_correct(&p308, nullptr, &ec_p, &auth, nullptr, 0u, rw_clean.data(), sb, &rep_c, true, ws.data(), ws.size()) == LYNX_UNSUPPORTED);

            /* Mixed (e = 2, s = 1) BDD on d = 6 (2*2 + 1 = 5 <= d - 1): locate-only first, then heal! */
            std::vector<std::vector<uint8_t>> mix = clean.shards;
            const uint32_t er_s1 = 0u;
            std::memset(mix[er_s1].data(), 0xEE, sb); /* erased garbage */
            mix[3][4]  ^= 0x29u;
            mix[11][4] ^= 0xA4u;
            const auto mix_snap = mix;
            std::vector<lynx_rw_t> rw_mix(22u);
            for (uint32_t i = 0u; i < 22u; ++i) { rw_mix[i] = {mix[i].data(), sb}; }
            /* Locate-only (apply_correction == false): MUST succeed with auth AND leave caller untouched! */
            CHECK(lrc_locate_and_correct(&p308, nullptr, &ec_b, &auth, &er_s1, 1u, rw_mix.data(), sb, &rep_c, false, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep_c.errors == 2u && rep_c.erasures == 1u && rep_c.authenticated == 1u);
            CHECK(mix == mix_snap);
            /* Now apply_correction == true: MUST restore all 22 shards bit-identically! */
            CHECK(lrc_locate_and_correct(&p308, nullptr, &ec_b, &auth, &er_s1, 1u, rw_mix.data(), sb, &rep_c, true, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep_c.errors == 2u && rep_c.erasures == 1u && rep_c.authenticated == 1u);
            CHECK(mix == clean.shards);
        }
    }

    /* 7.7 R2 EC Completeness & Security Gate Regressions ([D-R1-A63-P0-3, P1-1, P1-2, P1-3]) */
    {
        /* (a) AUTH_PMDS strictly rejected on non-PMDS 301 & unratified FROB16; unseeded wire_hash rejected */
        LrcPlan p301_s, p300_unseeded, p308_unseeded, pf16_s;
        CHECK(lrc_plan_init(LRC_VAR_P301_CAUCHY, 16u, 2u, 4u, &wh, &p301_s) == LYNX_SUCCESS);
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 12u, 2u, 2u, nullptr, &p300_unseeded) == LYNX_SUCCESS);
        CHECK(lrc_plan_init(LRC_VAR_P308_H4_ORBIT, 16u, 2u, 4u, nullptr, &p308_unseeded) == LYNX_SUCCESS);
        CHECK(lrc_plan_init(LRC_VAR_ARENA_FROB16_ONDEMAND, 32u, 4u, 4u, &wh, &pf16_s) == LYNX_SUCCESS);

        lynx_integrity_t dummy_auth;
        std::memset(&dummy_auth, 0, sizeof(dummy_auth));
        dummy_auth.struct_size = sizeof(dummy_auth);
        dummy_auth.scheme      = LYNX_STRIPE_SHA256;

        lynx_ec_t ec_pmds;
        std::memset(&ec_pmds, 0, sizeof(ec_pmds));
        ec_pmds.struct_size = sizeof(ec_pmds);
        ec_pmds.mode        = LYNX_EC_AUTH_PMDS;

        lynx_ec_t ec_bdd = ec_pmds;
        ec_bdd.mode = LYNX_EC_BOUNDED_DISTANCE;

        CHECK(lrc_locate_and_correct(&p301_s, nullptr, &ec_pmds, &dummy_auth, nullptr, 0u, nullptr, 64u, nullptr, true, nullptr, 0u) == LYNX_UNSUPPORTED);
        CHECK(lrc_locate_and_correct(&pf16_s, nullptr, &ec_pmds, &dummy_auth, nullptr, 0u, nullptr, 64u, nullptr, true, nullptr, 0u) == LYNX_UNSUPPORTED);

        /* [D-R2-P1-5]: Genuine valid shards/workspace/report + auth over zero wire_hash:
         * unseeded plan MUST reject with LYNX_INVALID_ARGUMENT vs seeded plan returning LYNX_SUCCESS! */
        {
            const std::size_t usb = 64u;
            LrcPlan p300_seeded, p308_seeded;
            CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 12u, 2u, 2u, &wh, &p300_seeded) == LYNX_SUCCESS);
            CHECK(lrc_plan_init(LRC_VAR_P308_H4_ORBIT, 16u, 2u, 4u, &wh, &p308_seeded) == LYNX_SUCCESS);
            for (uint32_t bi = 0u; bi < 32u; ++bi) {
                CHECK(p300_unseeded.wire_hash.bytes[bi] == 0u);
                CHECK(p308_unseeded.wire_hash.bytes[bi] == 0u);
            }

            StripeBuf st300_u, st308_u;
            st300_u.init(p300_unseeded, usb, 7690u);
            st308_u.init(p308_unseeded, usb, 7691u);
            const lynx_integrity_t auth300_zero = make_stripe_auth(p300_unseeded, st300_u, 7690u, 1u);
            const lynx_integrity_t auth300_seed = make_stripe_auth(p300_seeded, st300_u, 7690u, 1u);
            const lynx_integrity_t auth308_zero = make_stripe_auth(p308_unseeded, st308_u, 7691u, 1u);
            const lynx_integrity_t auth308_seed = make_stripe_auth(p308_seeded, st308_u, 7691u, 1u);

            std::vector<lynx_rw_t> rw300_u(p300_unseeded.n), rw308_u(p308_unseeded.n);
            for (uint32_t i = 0u; i < p300_unseeded.n; ++i) { rw300_u[i] = {st300_u.shards[i].data(), usb}; }
            for (uint32_t i = 0u; i < p308_unseeded.n; ++i) { rw308_u[i] = {st308_u.shards[i].data(), usb}; }
            std::vector<uint8_t> ws300_u(lrc_workspace_bytes(&p300_unseeded, LRC_OP_LOCATE_EC, usb), 0u);
            std::vector<uint8_t> ws308_u(lrc_workspace_bytes(&p308_unseeded, LRC_OP_LOCATE_EC, usb), 0u);
            lynx_error_report_t rep_u{};
            rep_u.struct_size = sizeof(rep_u);

            CHECK(lrc_locate_and_correct(&p300_unseeded, nullptr, &ec_pmds, &auth300_zero, nullptr, 0u, rw300_u.data(), usb, &rep_u, true, ws300_u.data(), ws300_u.size()) == LYNX_INVALID_ARGUMENT);
            CHECK(lrc_locate_and_correct(&p300_unseeded, nullptr, &ec_bdd, &auth300_zero, nullptr, 0u, rw300_u.data(), usb, &rep_u, true, ws300_u.data(), ws300_u.size()) == LYNX_INVALID_ARGUMENT);
            CHECK(lrc_p308_auth_locate_e3(&p308_unseeded, nullptr, &auth308_zero, rw308_u.data(), usb, &rep_u, true, ws308_u.data(), ws308_u.size()) == LYNX_INVALID_ARGUMENT);

            /* Positive contrast on seeded plans with matching non-zero wire_hash digests */
            CHECK(lrc_locate_and_correct(&p300_seeded, nullptr, &ec_pmds, &auth300_seed, nullptr, 0u, rw300_u.data(), usb, &rep_u, true, ws300_u.data(), ws300_u.size()) == LYNX_SUCCESS);
            CHECK(lrc_locate_and_correct(&p300_seeded, nullptr, &ec_bdd, &auth300_seed, nullptr, 0u, rw300_u.data(), usb, &rep_u, true, ws300_u.data(), ws300_u.size()) == LYNX_SUCCESS);
            CHECK(lrc_p308_auth_locate_e3(&p308_seeded, nullptr, &auth308_seed, rw308_u.data(), usb, &rep_u, true, ws308_u.data(), ws308_u.size()) == LYNX_SUCCESS);
        }

        /* (b) Pre-read auth ordering: bad out_report->struct_size MUST NOT mask LYNX_AUTH_REQUIRED! */
        lynx_error_report_t bad_rep;
        std::memset(&bad_rep, 0, sizeof(bad_rep));
        bad_rep.struct_size = 4u;
        LrcPlan p300_s, p308_s;
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 32u, 4u, 4u, &wh, &p300_s) == LYNX_SUCCESS);
        CHECK(lrc_plan_init(LRC_VAR_P308_H4_ORBIT, 16u, 2u, 4u, &wh, &p308_s) == LYNX_SUCCESS);
        CHECK(lrc_locate_and_correct(&p300_s, nullptr, &ec_pmds, nullptr, nullptr, 0u, nullptr, 64u, &bad_rep, true, nullptr, 0u) == LYNX_AUTH_REQUIRED);
        CHECK(lrc_p308_auth_locate_e3(&p308_s, nullptr, nullptr, nullptr, 64u, &bad_rep, true, nullptr, 0u) == LYNX_AUTH_REQUIRED);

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
            lynx_error_report_t rep{};
            rep.struct_size = sizeof(rep);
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
            lynx_error_report_t rep{};
            rep.struct_size = sizeof(rep);
            CHECK(lrc_locate_and_correct(&p12, nullptr, &ec_pmds, &auth, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep.errors == 2u && rep.authenticated == 1u && work == clean.shards);

            work = ambig;
            for (uint32_t i = 0u; i < p12.n; ++i) { rw[i] = {work[i].data(), sb}; }
            CHECK(lrc_locate_and_correct(&p12, nullptr, &ec_pmds, &auth_b, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep.errors == 2u && rep.authenticated == 1u && work == clean_b.shards);
        }

        /* (e) 305 (16,2,3): disjoint-offset e=3, zero-aggregate {D0=1,D1=1,D8=1}, AND BOTH digests on {D0,D8,G0} vs {D1,D2,D9}! */
        {
            LrcPlan p305;
            CHECK(lrc_plan_init(LRC_VAR_P305_H3_CERTIFIED, 16u, 2u, 3u, &wh, &p305) == LYNX_SUCCESS);
            const std::size_t sb = 64u;
            StripeBuf clean;
            clean.init(p305, sb, 7703u);
            const lynx_integrity_t auth = make_stripe_auth(p305, clean, 7703u, 3u);
            std::vector<uint8_t> ws(lrc_workspace_bytes(&p305, LRC_OP_LOCATE_EC, sb), 0u);
            lynx_error_report_t rep{};
            rep.struct_size = sizeof(rep);

            /* Disjoint-offset e = 3 */
            std::vector<std::vector<uint8_t>> work = clean.shards;
            work[2][0]  ^= 0x41u;
            work[9][3]  ^= 0x72u;
            work[13][7] ^= 0xC5u;
            std::vector<lynx_rw_t> rw(p305.n);
            for (uint32_t i = 0u; i < p305.n; ++i) { rw[i] = {work[i].data(), sb}; }
            CHECK(lrc_locate_and_correct(&p305, nullptr, &ec_pmds, &auth, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep.errors == 3u && work == clean.shards);

            /* Zero-aggregate cancellation {D0=1, D1=1, D8=1} (active_cnt == 1) */
            work = clean.shards;
            work[0][0] ^= 0x01u;
            work[1][0] ^= 0x01u;
            work[8][0] ^= 0x01u;
            for (uint32_t i = 0u; i < p305.n; ++i) { rw[i] = {work[i].data(), sb}; }
            CHECK(lrc_locate_and_correct(&p305, nullptr, &ec_pmds, &auth, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep.errors == 3u && work == clean.shards);

            /* Digest disambiguation witness {D0=0x91, D8=0x01, G0(18)=0x39} colliding with {D1, D2, D9}: test BOTH digests! */
            std::vector<std::vector<uint8_t>> ambig = clean.shards;
            ambig[0][0]  ^= 0xEFu;
            ambig[8][0]  ^= 0x01u;
            ambig[18][0] ^= 0x2Cu;

            /* Reconstruct competing codeword clean_b differing on {D1, D2, D9} from ambig */
            StripeBuf clean_b = clean;
            clean_b.shards = ambig;
            const uint32_t alt3[3] = {1u, 2u, 9u};
            std::vector<const uint8_t*> in_alt(p305.n);
            for (uint32_t i = 0u; i < p305.n; ++i) { in_alt[i] = ambig[i].data(); }
            in_alt[1] = nullptr; in_alt[2] = nullptr; in_alt[9] = nullptr;
            std::vector<uint8_t> r1(sb, 0u), r2(sb, 0u), r9(sb, 0u);
            uint8_t* out_alt[3] = {r1.data(), r2.data(), r9.data()};
            CHECK(lrc_decode_erased(&p305, nullptr, alt3, 3u, in_alt.data(), out_alt, sb, ws.data(), ws.size()) == LYNX_SUCCESS);
            clean_b.shards[1] = r1; clean_b.shards[2] = r2; clean_b.shards[9] = r9;
            std::vector<const uint8_t*> cb305(p305.n);
            for (uint32_t i = 0u; i < p305.n; ++i) { cb305[i] = clean_b.shards[i].data(); }
            CHECK(lrc_verify(&p305, nullptr, cb305.data(), sb, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(clean_b.shards != clean.shards);
            const lynx_integrity_t auth_b = make_stripe_auth(p305, clean_b, 7703u, 3u);

            work = ambig;
            for (uint32_t i = 0u; i < p305.n; ++i) { rw[i] = {work[i].data(), sb}; }
            CHECK(lrc_locate_and_correct(&p305, nullptr, &ec_pmds, &auth, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep.errors == 3u && work == clean.shards);

            work = ambig;
            for (uint32_t i = 0u; i < p305.n; ++i) { rw[i] = {work[i].data(), sb}; }
            CHECK(lrc_locate_and_correct(&p305, nullptr, &ec_pmds, &auth_b, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep.errors == 3u && work == clean_b.shards);
        }

        /* (f) 308 disjoint-offset e = 3 via lrc_p308_auth_locate_e3 */
        {
            const std::size_t sb = 64u;
            StripeBuf clean;
            clean.init(p308_s, sb, 7704u);
            const lynx_integrity_t auth = make_stripe_auth(p308_s, clean, 7704u, 4u);
            std::vector<uint8_t> ws(lrc_workspace_bytes(&p308_s, LRC_OP_LOCATE_EC, sb), 0u);
            std::vector<std::vector<uint8_t>> work = clean.shards;
            work[0][0]  ^= 0x3Au;
            work[5][2]  ^= 0x91u;
            work[11][5] ^= 0x57u;
            std::vector<lynx_rw_t> rw(22u);
            for (uint32_t i = 0u; i < 22u; ++i) { rw[i] = {work[i].data(), sb}; }
            lynx_error_report_t rep{};
            rep.struct_size = sizeof(rep);
            CHECK(lrc_p308_auth_locate_e3(&p308_s, nullptr, &auth, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep.errors == 3u && rep.authenticated == 1u && work == clean.shards);
        }

        /* (g) [D-R1-A63-P1-3]: Profile 309 physical alpha = 4 GF(2^8) BDD (2e + s <= 5) + cap-bit audit */
        {
            LrcPlan p309;
            CHECK(lrc_plan_init(LRC_VAR_P309_H4_SHIFT4, 16u, 2u, 4u, &wh, &p309) == LYNX_SUCCESS);
            CHECK((p309.caps & LYNX_CAP_BDD) != 0u);
            CHECK((p309.caps & LYNX_CAP_AUTH_PMDS) == 0u);

            const std::size_t sb = 64u; /* 16 B per packet */
            StripeBuf clean;
            clean.init(p309, sb, 7705u);
            const lynx_integrity_t auth = make_stripe_auth(p309, clean, 7705u, 5u);
            std::vector<uint8_t> ws(lrc_workspace_bytes(&p309, LRC_OP_LOCATE_EC, sb), 0u);
            lynx_error_report_t rep{};
            rep.struct_size = sizeof(rep);

            /* e = 1 on pkt 2 of D5 */
            std::vector<std::vector<uint8_t>> work = clean.shards;
            work[5][2u * 16u + 3u] ^= 0xABu;
            std::vector<lynx_rw_t> rw(22u);
            for (uint32_t i = 0u; i < 22u; ++i) { rw[i] = {work[i].data(), sb}; }
            CHECK(lrc_locate_and_correct(&p309, nullptr, &ec_bdd, &auth, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep.errors == 1u && rep.erasures == 0u && work == clean.shards);

            /* e = 2 at disjoint packet & byte offsets (D3@pkt0, D12@pkt3) */
            work = clean.shards;
            work[3][0u * 16u + 1u]  ^= 0x4Du;
            work[12][3u * 16u + 9u] ^= 0xE2u;
            for (uint32_t i = 0u; i < 22u; ++i) { rw[i] = {work[i].data(), sb}; }
            CHECK(lrc_locate_and_correct(&p309, nullptr, &ec_bdd, &auth, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep.errors == 2u && rep.erasures == 0u && work == clean.shards);

            /* Mixed (e = 2, s = 1): erased D0, errors D4@pkt1 + P1(19)@pkt2 (2*2+1 = 5 <= d-1) */
            const uint32_t er1 = 0u;
            work = clean.shards;
            std::memset(work[0].data(), 0xCC, sb);
            work[4][1u * 16u + 4u]  ^= 0x77u;
            work[19][2u * 16u + 7u] ^= 0x19u;
            for (uint32_t i = 0u; i < 22u; ++i) { rw[i] = {work[i].data(), sb}; }
            CHECK(lrc_locate_and_correct(&p309, nullptr, &ec_bdd, &auth, &er1, 1u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rep.errors == 2u && rep.erasures == 1u && work == clean.shards);

            /* syndrome == 0 forgery (different clean stripe with wrong auth) rejected with LYNX_INTEGRITY_FAILURE */
            StripeBuf clean2;
            clean2.init(p309, sb, 7706u);
            work = clean2.shards;
            const auto work_snap = work;
            for (uint32_t i = 0u; i < 22u; ++i) { rw[i] = {work[i].data(), sb}; }
            CHECK(lrc_locate_and_correct(&p309, nullptr, &ec_bdd, &auth, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_INTEGRITY_FAILURE);
            CHECK(work == work_snap);

            /* AUTH_PMDS rejected on 309 */
            CHECK(lrc_locate_and_correct(&p309, nullptr, &ec_pmds, &auth, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_UNSUPPORTED);

            /* Verify LYNX_CAP_BDD withdrawn from challengers without BDD */
            const LrcArenaVariant no_bdd_vars[7] = {
                LRC_VAR_ARENA_AS_PACK4_LW, LRC_VAR_ARENA_AS_PACK4_RF,
                LRC_VAR_ARENA_D32_TRANSPOSE, LRC_VAR_ARENA_A32_TRANSPOSE,
                LRC_VAR_ARENA_D64_TRANSPOSE, LRC_VAR_ARENA_A64_TRANSPOSE,
                LRC_VAR_ARENA_SCALAR_64_8_8
            };
            for (uint32_t vi = 0u; vi < 7u; ++vi) {
                LrcPlan vp;
                const uint32_t vk = (no_bdd_vars[vi] == LRC_VAR_ARENA_SCALAR_64_8_8) ? 64u : 0u;
                const uint32_t vl = (no_bdd_vars[vi] == LRC_VAR_ARENA_SCALAR_64_8_8) ? 8u : 0u;
                const uint32_t vr = (no_bdd_vars[vi] == LRC_VAR_ARENA_SCALAR_64_8_8) ? 8u : 0u;
                CHECK(lrc_plan_init(no_bdd_vars[vi], vk, vl, vr, nullptr, &vp) == LYNX_SUCCESS);
                CHECK((vp.caps & LYNX_CAP_BDD) == 0u);
                CHECK(lrc_locate_and_correct(&vp, nullptr, &ec_bdd, nullptr, nullptr, 0u, nullptr, 64u, nullptr, true, nullptr, 0u) == LYNX_UNSUPPORTED);
            }
        }

        /* (h) R3 [D-R2-P1-4] & [P2 #2]: Project-first basis saturation, Generalized MK & Complete Mixed e = 3 */
        {
            lynx_error_report_t rep{};
            rep.struct_size = sizeof(rep);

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

            /* 5. (#2703 PROBE_E + P2 #2) 305 (16, 4, 3): s=1 {D0}, e=3 {D4, D8, D9} (3-lane & 1-lane) +
             *    nonzero-agg same-group triple {D0,D1,D2} & 2-in-g0+global {D0,D1,P0}! */
            {
                LrcPlan p305_4;
                CHECK(lrc_plan_init(LRC_VAR_P305_H3_CERTIFIED, 16u, 4u, 3u, &wh, &p305_4) == LYNX_SUCCESS);
                const std::size_t sb = 64u;
                StripeBuf clean;
                clean.init(p305_4, sb, 7805u);
                const lynx_integrity_t auth = make_stripe_auth(p305_4, clean, 7805u, 1u);
                std::vector<uint8_t> ws(lrc_workspace_bytes(&p305_4, LRC_OP_LOCATE_EC, sb), 0u);
                std::vector<lynx_rw_t> rw(p305_4.n);
                const uint32_t er_d0 = 0u;

                /* PROBE_E (3-lane) */
                std::vector<std::vector<uint8_t>> work = clean.shards;
                std::memset(work[0].data(), 0xEE, sb);
                work[4][0] ^= 0x21u; work[8][1] ^= 0x42u; work[9][2] ^= 0x83u;
                for (uint32_t i = 0u; i < p305_4.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&p305_4, nullptr, &ec_pmds, &auth, &er_d0, 1u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 3u && rep.erasures == 1u && work == clean.shards);

                /* PROBE_E (1-lane M2b) */
                work = clean.shards;
                std::memset(work[0].data(), 0xEE, sb);
                work[4][0] ^= 0x21u; work[8][0] ^= 0x42u; work[9][0] ^= 0x83u;
                for (uint32_t i = 0u; i < p305_4.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&p305_4, nullptr, &ec_pmds, &auth, &er_d0, 1u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 3u && rep.erasures == 1u && work == clean.shards);

                /* Nonzero-agg same-group triple (Case C4) & 2-in-g0 + 1 global (Case C3) */
                work = clean.shards;
                work[0][0] ^= 0x11u; work[1][0] ^= 0x22u; work[2][0] ^= 0x44u;
                for (uint32_t i = 0u; i < p305_4.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&p305_4, nullptr, &ec_pmds, &auth, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 3u && work == clean.shards);

                work = clean.shards;
                work[0][0] ^= 0x11u; work[1][0] ^= 0x22u; work[20][0] ^= 0x55u;
                for (uint32_t i = 0u; i < p305_4.n; ++i) { rw[i] = {work[i].data(), sb}; }
                CHECK(lrc_locate_and_correct(&p305_4, nullptr, &ec_pmds, &auth, nullptr, 0u, rw.data(), sb, &rep, true, ws.data(), ws.size()) == LYNX_SUCCESS);
                CHECK(rep.errors == 3u && work == clean.shards);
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
    std::printf("[8/8] Testing API boundaries, overlap detection, workspace checks & zero-mutation...\n");
    LrcPlan plan;
    CHECK(lrc_plan_init(LRC_VAR_P308_H4_ORBIT, 16u, 2u, 4u, nullptr, &plan) == LYNX_SUCCESS);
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

    /* 5. Bad ec->struct_size -> LYNX_ABI_MISMATCH */
    lynx_ec_t bad_ec;
    std::memset(&bad_ec, 0, sizeof(bad_ec));
    bad_ec.struct_size = 4u;
    CHECK(lrc_locate_and_correct(&plan, nullptr, &bad_ec, nullptr, nullptr, 0u, nullptr, sb, nullptr, true, ws.data(), ws.size()) == LYNX_ABI_MISMATCH);

    /* 6. Overflow shard_bytes (SIZE_MAX - 63u) rejected cleanly across ALL entry points */
    const std::size_t huge_sb = SIZE_MAX - 63u;
    CHECK(lrc_workspace_bytes(&plan, LRC_OP_ENCODE, huge_sb) == 0u);
    CHECK(lrc_encode(&plan, nullptr, d_ptrs.data(), lp, gp, huge_sb, ws.data(), ws.size()) == LYNX_INVALID_SIZE);
    std::vector<const uint8_t*> all22(22u);
    for (uint32_t i = 0u; i < 22u; ++i) { all22[i] = st.shards[i].data(); }
    CHECK(lrc_verify(&plan, nullptr, all22.data(), huge_sb, ws.data(), ws.size()) == LYNX_INVALID_SIZE);
    lynx_ec_t ok_ec;
    std::memset(&ok_ec, 0, sizeof(ok_ec));
    ok_ec.struct_size = sizeof(ok_ec);
    ok_ec.mode        = LYNX_EC_BOUNDED_DISTANCE;
    std::vector<lynx_rw_t> rw22(22u);
    for (uint32_t i = 0u; i < 22u; ++i) { rw22[i] = {st.shards[i].data(), sb}; }
    CHECK(lrc_locate_and_correct(&plan, nullptr, &ok_ec, nullptr, nullptr, 0u, rw22.data(), huge_sb, nullptr, true, ws.data(), ws.size()) == LYNX_INVALID_SIZE);
    const lynx_integrity_t auth = make_stripe_auth(plan, st, 1u, 1u);
    /* Unseeded plan (wire_hash == nullptr) rejected with LYNX_INVALID_ARGUMENT pre-read */
    CHECK(lrc_p308_auth_locate_e3(&plan, nullptr, &auth, rw22.data(), huge_sb, nullptr, true, ws.data(), ws.size()) == LYNX_INVALID_ARGUMENT);

    lynx_hash_t wh8;
    for (uint32_t i = 0u; i < 32u; ++i) { wh8.bytes[i] = static_cast<uint8_t>(0x80u + i); }
    LrcPlan plan_seeded;
    CHECK(lrc_plan_init(LRC_VAR_P308_H4_ORBIT, 16u, 2u, 4u, &wh8, &plan_seeded) == LYNX_SUCCESS);
    const lynx_integrity_t auth_s = make_stripe_auth(plan_seeded, st, 1u, 1u);
    CHECK(lrc_p308_auth_locate_e3(&plan_seeded, nullptr, &auth_s, rw22.data(), huge_sb, nullptr, true, ws.data(), ws.size()) == LYNX_INVALID_SIZE);

    /* 7. R2 [D-R1-A63-P0-1]: uint32_t geometry wrap rejection + wide l > 16 (34, 17, 2) roundtrip */
    {
        LrcPlan bad_p;
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 0xFFFFFFFFu, 2u, 1u, nullptr, &bad_p) == LYNX_INVALID_GEOMETRY);
        CHECK(lrc_plan_init(LRC_VAR_P301_CAUCHY, 0xFFFFFFFEu, 1u, 1u, nullptr, &bad_p) == LYNX_INVALID_GEOMETRY);

        LrcPlan wide300, wide301;
        CHECK(lrc_plan_init(LRC_VAR_P300_SUMRANK, 34u, 17u, 2u, &wh8, &wide300) == LYNX_SUCCESS);
        CHECK(lrc_plan_init(LRC_VAR_P301_CAUCHY, 34u, 17u, 2u, &wh8, &wide301) == LYNX_SUCCESS);
        verify_multi_isa_encode_and_decode(wide300, 64u, {0u, 1u, 20u, 51u}, 8100u);
        verify_multi_isa_encode_and_decode(wide301, 64u, {0u, 1u, 20u}, 8101u);

        /* Wide 300 (34,17,2) e=1 BDD + e=2 AUTH_PMDS */
        StripeBuf w300_st;
        w300_st.init(wide300, 64u, 8102u);
        const lynx_integrity_t w_auth = make_stripe_auth(wide300, w300_st, 8102u, 1u);
        std::vector<uint8_t> w_ws(lrc_workspace_bytes(&wide300, LRC_OP_LOCATE_EC, 64u), 0u);
        std::vector<std::vector<uint8_t>> w_work = w300_st.shards;
        w_work[3][0]  ^= 0x41u;
        w_work[31][2] ^= 0x82u;
        std::vector<lynx_rw_t> w_rw(wide300.n);
        for (uint32_t i = 0u; i < wide300.n; ++i) { w_rw[i] = {w_work[i].data(), 64u}; }
        lynx_ec_t w_ec{};
        w_ec.struct_size = sizeof(w_ec);
        w_ec.mode        = LYNX_EC_AUTH_PMDS;
        lynx_error_report_t w_rep{};
        w_rep.struct_size = sizeof(w_rep);
        CHECK(lrc_locate_and_correct(&wide300, nullptr, &w_ec, &w_auth, nullptr, 0u, w_rw.data(), 64u, &w_rep, true, w_ws.data(), w_ws.size()) == LYNX_SUCCESS);
        CHECK(w_rep.errors == 2u && w_work == w300_st.shards);
    }

    /* 8. R2 [D-R1-A63-P0-2]: Complete live-metadata, locate-only pairwise & orbit-storage overlap checks */
    {
        const std::size_t ec_ws_need = lrc_workspace_bytes(&plan_seeded, LRC_OP_LOCATE_EC, sb);
        /* Place auth_s INSIDE workspace buffer -> MUST return LYNX_OVERLAP with 0 bytes clobbered! */
        std::vector<uint8_t> big_ws(ec_ws_need + 256u, 0x33u);
        lynx_integrity_t* aliased_auth = static_cast<lynx_integrity_t*>(
            std::memcpy(big_ws.data() + 64u, &auth_s, sizeof(auth_s)));
        const lynx_integrity_t auth_snap = *aliased_auth;

        CHECK(lrc_locate_and_correct(&plan_seeded, nullptr, &ok_ec, aliased_auth, nullptr, 0u, rw22.data(), sb, nullptr, true, big_ws.data(), big_ws.size()) == LYNX_OVERLAP);
        CHECK(lrc_p308_auth_locate_e3(&plan_seeded, nullptr, aliased_auth, rw22.data(), sb, nullptr, true, big_ws.data(), big_ws.size()) == LYNX_OVERLAP);
        CHECK(std::memcmp(aliased_auth, &auth_snap, sizeof(auth_snap)) == 0);

        /* Locate-only duplicate caller_shards[0].data == caller_shards[1].data -> LYNX_OVERLAP! */
        std::vector<lynx_rw_t> dup_rw = rw22;
        dup_rw[1].data = dup_rw[0].data;
        std::vector<uint8_t> ec_ws(ec_ws_need, 0u);
        CHECK(lrc_locate_and_correct(&plan_seeded, nullptr, &ok_ec, &auth_s, nullptr, 0u, dup_rw.data(), sb, nullptr, false, ec_ws.data(), ec_ws.size()) == LYNX_OVERLAP);
        CHECK(lrc_p308_auth_locate_e3(&plan_seeded, nullptr, &auth_s, dup_rw.data(), sb, nullptr, false, ec_ws.data(), ec_ws.size()) == LYNX_OVERLAP);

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

        /* FROB16 orbit-table backing-storage overlap + malformed key_mode zero-mutation ([D-R1-A63-P0-2, P1-4]) */
        LrcPlan pf16;
        CHECK(lrc_plan_init(LRC_VAR_ARENA_FROB16_ORBIT_SORTED, 32u, 4u, 4u, nullptr, &pf16) == LYNX_SUCCESS);
        std::vector<uint8_t> sc16(frob16_orbit_build_scratch_bytes(), 0u);
        std::vector<uint8_t> st5(frob16_orbit_storage_bytes(FROB16_KEY_5B_PACKED), 0u);
        Frob16OrbitTable tbl5;
        CHECK(frob16_orbit_table_build(FROB16_SEED_KUMMER_VK, FROB16_KEY_5B_PACKED,
                                       st5.data(), st5.size(), sc16.data(), sc16.size(), &tbl5, nullptr) == LYNX_SUCCESS);
        StripeBuf f16_st;
        f16_st.init(pf16, 64u, 8105u);
        std::vector<const uint8_t*> in40(40u, nullptr);
        for (uint32_t i = 0u; i < 40u; ++i) { in40[i] = f16_st.shards[i].data(); }
        const uint32_t er_p0 = 36u;
        in40[36] = nullptr;
        std::vector<uint8_t> out_p0(64u, 0x7Eu);
        uint8_t* out_p0_ptr = out_p0.data();
        const std::size_t f16_ws_need = lrc_workspace_bytes(&pf16, LRC_OP_DECODE, 64u);
        /* Point workspace directly inside st5 backing storage -> MUST return LYNX_OVERLAP & leave st5 untouched! */
        std::vector<uint8_t> st5_slice_snap(st5.begin(), st5.begin() + static_cast<std::ptrdiff_t>(f16_ws_need));
        CHECK(lrc_decode_erased_frob16_orbit(&pf16, &tbl5, nullptr, &er_p0, 1u, in40.data(), &out_p0_ptr, 64u,
                                             st5.data(), f16_ws_need) == LYNX_OVERLAP);
        CHECK(std::memcmp(st5.data(), st5_slice_snap.data(), f16_ws_need) == 0);
        CHECK(out_p0[0] == 0x7Eu);

        /* Malformed Frob16OrbitTable::key_mode rejected BEFORE singleton peeling mutates out_recovered! */
        Frob16OrbitTable bad_tbl = tbl5;
        bad_tbl.key_mode = static_cast<Frob16KeyMode>(99);
        uint16_t dummy_inv[4][4]{};
        CHECK(frob16_orbit_lookup_inverse(&bad_tbl, UINT64_C(0xF) << 36u, dummy_inv, nullptr, nullptr) == LYNX_INVALID_ARGUMENT);
        const uint32_t er_sing = 2u;
        std::vector<uint8_t> f16_ws(f16_ws_need, 0u);
        CHECK(lrc_decode_erased_frob16_orbit(&pf16, &bad_tbl, nullptr, &er_sing, 1u, in40.data(), &out_p0_ptr, 64u,
                                             f16_ws.data(), f16_ws.size()) == LYNX_INVALID_ARGUMENT);
        CHECK(out_p0[0] == 0x7Eu);
    }

    /* 9. R2 [D-R1-A63-P1-4] + [P2 #1/#2]: Over-capacity status, P301 16S pair read, order-invariant remote reads */
    {
        /* Distinct in-range 7-node erasure on 308 (l + r = 6) -> LYNX_UNCORRECTABLE (NOT LYNX_INVALID_ARGUMENT!) */
        const uint32_t over7[7] = {0u, 1u, 2u, 8u, 9u, 18u, 19u};
        LrcRepairPlan rp_over;
        CHECK(lrc_plan_repair(&plan, over7, 7u, &rp_over) == LYNX_UNCORRECTABLE);

        /* P301 (16, 2, 4) pair {0, 1}: reads minimal 16S (1 global helper, not 4!) & None-poisoned repair succeeds */
        LrcPlan p301_16;
        CHECK(lrc_plan_init(LRC_VAR_P301_CAUCHY, 16u, 2u, 4u, nullptr, &p301_16) == LYNX_SUCCESS);
        const uint32_t er301[2] = {0u, 1u};
        LrcRepairPlan rp301;
        CHECK(lrc_plan_repair(&p301_16, er301, 2u, &rp301) == LYNX_SUCCESS);
        CHECK(rp301.packets_read == 16u);
        uint32_t p301_glob_helpers = 0u;
        for (uint32_t j = 0u; j < 4u; ++j) {
            p301_glob_helpers += (rp301.helper_mask[18u + j] != 0u) ? 1u : 0u;
        }
        CHECK(p301_glob_helpers == 1u);
        StripeBuf s301;
        s301.init(p301_16, 64u, 8110u);
        const uint8_t* hp301[22]{};
        for (uint32_t nd = 0u; nd < 22u; ++nd) {
            if (rp301.helper_mask[nd] != 0u) { hp301[nd] = s301.shards[nd].data(); }
        }
        std::vector<uint8_t> rec0(64u, 0u), rec1(64u, 0u);
        uint8_t* outs301[2] = {rec0.data(), rec1.data()};
        std::vector<uint8_t> ws301(lrc_workspace_bytes(&p301_16, LRC_OP_REPAIR_SUBPKT, 64u), 0u);
        CHECK(lrc_repair_subpackets(&p301_16, nullptr, er301, 2u, hp301, outs301, 64u, ws301.data(), ws301.size()) == LYNX_SUCCESS);
        CHECK(rec0 == s301.shards[0] && rec1 == s301.shards[1]);

        /* Order-invariant remote_packets_read across active + challengers */
        LrcRepairPlan rp_a, rp_b;
        const uint32_t er_308_pair[2] = {0u, 1u};
        CHECK(lrc_plan_repair(&plan, er_308_pair, 2u, &rp_a) == LYNX_SUCCESS);
        CHECK(rp_a.remote_packets_read == 9u); /* 8 outside data + 1 global; 7 home survivors are local! */
        const uint32_t er_mix1[2] = {0u, 18u};
        const uint32_t er_mix2[2] = {18u, 0u};
        CHECK(lrc_plan_repair(&plan, er_mix1, 2u, &rp_a) == LYNX_SUCCESS);
        CHECK(lrc_plan_repair(&plan, er_mix2, 2u, &rp_b) == LYNX_SUCCESS);
        CHECK(rp_a.remote_packets_read == rp_b.remote_packets_read);

        LrcPlan lw;
        CHECK(lrc_plan_init(LRC_VAR_ARENA_AS_PACK4_LW, 0u, 0u, 0u, nullptr, &lw) == LYNX_SUCCESS);
        CHECK(lrc_plan_repair(&lw, er_mix1, 2u, &rp_a) == LYNX_SUCCESS);
        CHECK(lrc_plan_repair(&lw, er_mix2, 2u, &rp_b) == LYNX_SUCCESS);
        CHECK(rp_a.remote_packets_read == rp_b.remote_packets_read);

        LrcPlan d32;
        CHECK(lrc_plan_init(LRC_VAR_ARENA_D32_TRANSPOSE, 0u, 0u, 0u, nullptr, &d32) == LYNX_SUCCESS);
        const uint32_t er_d1[2] = {0u, 36u};
        const uint32_t er_d2[2] = {36u, 0u};
        CHECK(lrc_plan_repair(&d32, er_d1, 2u, &rp_a) == LYNX_SUCCESS);
        CHECK(lrc_plan_repair(&d32, er_d2, 2u, &rp_b) == LYNX_SUCCESS);
        CHECK(rp_a.remote_packets_read == rp_b.remote_packets_read);
    }

    /* 10. R3 [D-R2-P1-1, P1-2, P1-3]: Whole-shard unrequested-survivor overlap, attached table guards, hardened lrc_plan_valid */
    {
        /* (a) [D-R2-P1-1]: lrc_decode_erased (alpha=1 & alpha=4) rejects aliasing an UNREQUESTED surviving in_shards[8]! */
        const uint32_t er0 = 0u;
        std::vector<std::vector<uint8_t>> s308_work = st.shards;
        const std::vector<uint8_t> surv8_snap = s308_work[8];
        std::vector<const uint8_t*> in_s308(22u, nullptr);
        for (uint32_t i = 1u; i < 22u; ++i) { in_s308[i] = s308_work[i].data(); }
        uint8_t* bad_out_8 = s308_work[8].data(); /* unrequested survivor in group 1! */
        CHECK(lrc_decode_erased(&plan, nullptr, &er0, 1u, in_s308.data(), &bad_out_8, sb, ws_r.data(), ws_r.size()) == LYNX_OVERLAP);
        CHECK(s308_work[8] == surv8_snap);

        /* Workspace overlapping unrequested survivor in_shards[8] (alpha = 1) -> LYNX_OVERLAP! */
        const std::size_t ws_d308_need = lrc_workspace_bytes(&plan, LRC_OP_DECODE, sb);
        std::vector<uint8_t> big_s308_ws(ws_d308_need + sb, 0x42u);
        std::memcpy(big_s308_ws.data(), surv8_snap.data(), sb);
        in_s308[8] = big_s308_ws.data();
        std::vector<uint8_t> clean_rec(sb, 0xCCu);
        uint8_t* clean_rec_p = clean_rec.data();
        CHECK(lrc_decode_erased(&plan, nullptr, &er0, 1u, in_s308.data(), &clean_rec_p, sb, big_s308_ws.data(), big_s308_ws.size()) == LYNX_OVERLAP);
        CHECK(std::memcmp(big_s308_ws.data(), surv8_snap.data(), sb) == 0);
        CHECK(clean_rec[0] == 0xCCu);

        /* Same unrequested-survivor overlap on alpha = 4 (P309) -> LYNX_OVERLAP & 0 mutations! */
        LrcPlan p309_ov;
        CHECK(lrc_plan_init(LRC_VAR_P309_H4_SHIFT4, 16u, 2u, 4u, nullptr, &p309_ov) == LYNX_SUCCESS);
        StripeBuf st309;
        st309.init(p309_ov, sb, 8201u);
        std::vector<std::vector<uint8_t>> s309_work = st309.shards;
        const std::vector<uint8_t> s309_8_snap = s309_work[8];
        std::vector<const uint8_t*> in_s309(22u, nullptr);
        for (uint32_t i = 1u; i < 22u; ++i) { in_s309[i] = s309_work[i].data(); }
        uint8_t* bad_out_309 = s309_work[8].data();
        std::vector<uint8_t> ws309(lrc_workspace_bytes(&p309_ov, LRC_OP_DECODE, sb), 0u);
        CHECK(lrc_decode_erased(&p309_ov, nullptr, &er0, 1u, in_s309.data(), &bad_out_309, sb, ws309.data(), ws309.size()) == LYNX_OVERLAP);
        CHECK(s309_work[8] == s309_8_snap);

        /* (b) [D-R2-P1-1 & P1-2]: FROB16 unrequested-survivor overlap + table alignment/overlap + cross-op attached table protection */
        LrcPlan pf16_r3;
        CHECK(lrc_plan_init(LRC_VAR_ARENA_FROB16_ORBIT_SORTED, 32u, 4u, 4u, &wh8, &pf16_r3) == LYNX_SUCCESS);
        std::vector<uint8_t> sc_r3(frob16_orbit_build_scratch_bytes(), 0u);
        std::vector<uint8_t> st5_r3(frob16_orbit_storage_bytes(FROB16_KEY_5B_PACKED), 0u);
        std::vector<uint8_t> st8_r3(frob16_orbit_storage_bytes(FROB16_KEY_8B_U64), 0u);
        Frob16OrbitTable tbl5_r3, tbl8_r3;
        CHECK(frob16_orbit_table_build(FROB16_SEED_KUMMER_VK, FROB16_KEY_5B_PACKED,
                                       st5_r3.data(), st5_r3.size(), sc_r3.data(), sc_r3.size(), &tbl5_r3, nullptr) == LYNX_SUCCESS);
        CHECK(frob16_orbit_table_build(FROB16_SEED_KUMMER_VK, FROB16_KEY_8B_U64,
                                       st8_r3.data(), st8_r3.size(), sc_r3.data(), sc_r3.size(), &tbl8_r3, nullptr) == LYNX_SUCCESS);

        /* Validate frob16_orbit_table_valid catches overlapping keys/invs & misaligned pointers */
        uint16_t dummy_inv[4][4]{};
        Frob16OrbitTable bad_ov_tbl = tbl5_r3;
        bad_ov_tbl.keys_5b = reinterpret_cast<const uint8_t*>(tbl5_r3.invs);
        CHECK(frob16_orbit_lookup_inverse(&bad_ov_tbl, UINT64_C(0xF) << 36u, dummy_inv, nullptr, nullptr) == LYNX_INVALID_ARGUMENT);
        const std::size_t inv5_off = static_cast<std::size_t>(
            reinterpret_cast<std::uintptr_t>(tbl5_r3.invs) - reinterpret_cast<std::uintptr_t>(st5_r3.data()));
        Frob16OrbitTable bad_align_inv = tbl5_r3;
        bad_align_inv.invs = reinterpret_cast<const uint16_t*>(st5_r3.data() + (inv5_off - 1u));
        CHECK(frob16_orbit_lookup_inverse(&bad_align_inv, UINT64_C(0xF) << 36u, dummy_inv, nullptr, nullptr) == LYNX_INVALID_ARGUMENT);
        const std::size_t k8_off = static_cast<std::size_t>(
            reinterpret_cast<std::uintptr_t>(tbl8_r3.keys_8b) - reinterpret_cast<std::uintptr_t>(st8_r3.data()));
        Frob16OrbitTable bad_align_k8 = tbl8_r3;
        bad_align_k8.keys_8b = reinterpret_cast<const uint64_t*>(st8_r3.data() + (k8_off + 2u));
        CHECK(frob16_orbit_lookup_inverse(&bad_align_k8, UINT64_C(0xF) << 36u, dummy_inv, nullptr, nullptr) == LYNX_INVALID_ARGUMENT);

        /* Attach tbl5_r3 to pf16_r3 */
        CHECK(lrc_plan_attach_frob16_orbit_table(&pf16_r3, &tbl5_r3) == LYNX_SUCCESS);

        /* Unrequested survivor overlap in lrc_decode_erased_frob16_orbit (erasing node 0; aliasing in_shards[8]) */
        StripeBuf f16_r3_st;
        f16_r3_st.init(pf16_r3, sb, 8202u);
        std::vector<std::vector<uint8_t>> f16_work = f16_r3_st.shards;
        const std::vector<uint8_t> f16_8_snap = f16_work[8];
        std::vector<const uint8_t*> f16_in(40u, nullptr);
        for (uint32_t i = 1u; i < 40u; ++i) { f16_in[i] = f16_work[i].data(); }
        uint8_t* f16_bad_out = f16_work[8].data();
        std::vector<uint8_t> f16_ws(lrc_workspace_bytes(&pf16_r3, LRC_OP_DECODE, sb), 0u);
        CHECK(lrc_decode_erased_frob16_orbit(&pf16_r3, &tbl5_r3, nullptr, &er0, 1u, f16_in.data(), &f16_bad_out, sb,
                                             f16_ws.data(), f16_ws.size()) == LYNX_OVERLAP);
        CHECK(f16_work[8] == f16_8_snap);

        /* Cross-op protection of attached tbl5_r3 backing storage (st5_r3) across encode, verify, plan_repair, histogram, EC, and explicit-tbl8 decode! */
        const std::size_t snap_len = 8192u;
        std::vector<uint8_t> st5_r3_snap(st5_r3.begin(), st5_r3.begin() + static_cast<std::ptrdiff_t>(snap_len));
        std::vector<const uint8_t*> f16_d(32u);
        for (uint32_t i = 0u; i < 32u; ++i) { f16_d[i] = f16_r3_st.shards[i].data(); }
        std::vector<std::vector<uint8_t>> f16_l(4u, std::vector<uint8_t>(sb, 0u)), f16_g(4u, std::vector<uint8_t>(sb, 0u));
        uint8_t* f16_lp[4] = {f16_l[0].data(), f16_l[1].data(), f16_l[2].data(), f16_l[3].data()};
        uint8_t* f16_gp[4] = {f16_g[0].data(), f16_g[1].data(), f16_g[2].data(), f16_g[3].data()};
        std::vector<const uint8_t*> f16_all(40u);
        for (uint32_t i = 0u; i < 40u; ++i) { f16_all[i] = f16_r3_st.shards[i].data(); }

        CHECK(lrc_encode(&pf16_r3, nullptr, f16_d.data(), f16_lp, f16_gp, sb, st5_r3.data(), lrc_workspace_bytes(&pf16_r3, LRC_OP_ENCODE, sb)) == LYNX_OVERLAP);
        CHECK(lrc_verify(&pf16_r3, nullptr, f16_all.data(), sb, st5_r3.data(), lrc_workspace_bytes(&pf16_r3, LRC_OP_VERIFY, sb)) == LYNX_OVERLAP);
        LrcRepairPlan* aliased_rp = reinterpret_cast<LrcRepairPlan*>(st5_r3.data());
        CHECK(lrc_plan_repair(&pf16_r3, &er0, 1u, aliased_rp) == LYNX_OVERLAP);
        uint32_t* aliased_hist = reinterpret_cast<uint32_t*>(st5_r3.data());
        CHECK(lrc_measure_write_histogram(&pf16_r3, true, aliased_hist, nullptr) == LYNX_OVERLAP);
        std::vector<lynx_rw_t> f16_rw(40u);
        for (uint32_t i = 0u; i < 40u; ++i) { f16_rw[i] = {f16_work[i].data(), sb}; }
        CHECK(lrc_locate_and_correct(&pf16_r3, nullptr, &ok_ec, nullptr, nullptr, 0u, f16_rw.data(), sb, nullptr, true,
                                     st5_r3.data(), lrc_workspace_bytes(&pf16_r3, LRC_OP_LOCATE_EC, sb)) == LYNX_OVERLAP);
        /* Explicit tbl8 != attached tbl5_r3 MUST still protect attached tbl5_r3 storage! */
        std::vector<uint8_t> f16_ok_out(sb, 0x55u);
        uint8_t* f16_ok_out_p = f16_ok_out.data();
        CHECK(lrc_decode_erased_frob16_orbit(&pf16_r3, &tbl8_r3, nullptr, &er0, 1u, f16_in.data(), &f16_ok_out_p, sb,
                                             st5_r3.data(), f16_ws.size()) == LYNX_OVERLAP);
        CHECK(std::memcmp(st5_r3.data(), st5_r3_snap.data(), snap_len) == 0);
        CHECK(f16_ok_out[0] == 0x55u);

        /* Non-FROB16 plan with rogue non-null frob16_orbit_table rejected by lrc_plan_valid */
        LrcPlan rogue_plan = plan;
        rogue_plan.frob16_orbit_table = &tbl5_r3;
        CHECK(lrc_workspace_bytes(&rogue_plan, LRC_OP_ENCODE, sb) == 0u);

        /* (c) [D-R2-P1-3]: Hardened lrc_plan_valid rejects mutated 300 GF8 on 32+4+4, out-of-range 300, unbalanced FROB16, and balanced A64 */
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

        LrcPlan bad_frob_part = pf16_r3;
        bad_frob_part.group_sizes[0]  = 9u;
        bad_frob_part.group_sizes[1]  = 7u;
        bad_frob_part.group_starts[1] = 9u;
        CHECK(lrc_workspace_bytes(&bad_frob_part, LRC_OP_ENCODE, 64u) == 0u);

        LrcPlan bad_a64_part;
        CHECK(lrc_plan_init(LRC_VAR_ARENA_A64_TRANSPOSE, 0u, 0u, 0u, nullptr, &bad_a64_part) == LYNX_SUCCESS);
        for (uint32_t g = 0u; g < 8u; ++g) {
            bad_a64_part.group_sizes[g]  = 8u;
            bad_a64_part.group_starts[g] = 8u * g;
        }
        CHECK(lrc_workspace_bytes(&bad_a64_part, LRC_OP_ENCODE, 256u) == 0u);
    }
}

/* ========================================================================== */
/* Suite 9: Cycle-1 Large-Strip, Odd-Tail, Schur, Subfield-Rank & 6-ISA Diff  */
/* ========================================================================== */

void test_suite9_cycle1_edge_coverage() {
    std::printf("[9/9] Testing Cycle-1 multi-strip odd-tails, Schur mg=1..4/fallback, AS4 subfield-rank & 6-ISA parity...\n");

    /* 1. Active scalar & 309 profiles with multi-strip + odd-tail lengths (> 8K / 16K / 32K strips!) */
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
            {LRC_VAR_P300_SUMRANK,      12u, 2u, 2u, 33024u, {0u}, {0u, 1u}, {0u, 1u, 6u, 13u}},
            {LRC_VAR_P300_SUMRANK,      16u, 2u, 4u, 33024u, {2u}, {0u, 1u}, {0u, 1u, 8u, 9u, 18u}},
            {LRC_VAR_P300_SUMRANK,      32u, 4u, 4u, 16512u, {5u}, {0u, 1u}, {0u, 1u, 2u, 8u, 9u, 10u}},
            {LRC_VAR_P301_CAUCHY,       16u, 2u, 4u, 33024u, {3u}, {0u, 1u}, {0u, 1u, 8u, 9u, 18u}},
            {LRC_VAR_P305_H3_CERTIFIED, 16u, 2u, 3u, 33024u, {1u}, {0u, 1u}, {0u, 1u, 8u, 18u}},
            {LRC_VAR_P308_H4_ORBIT,     16u, 2u, 4u, 33024u, {0u}, {0u, 1u}, {0u, 1u, 8u, 9u, 18u}},
            {LRC_VAR_P309_H4_SHIFT4,    16u, 2u, 4u, 36864u, {0u}, {0u, 1u}, {0u, 1u, 8u, 9u, 18u}},
            {LRC_VAR_ARENA_SCALAR_64_8_8, 64u, 8u, 8u, 12352u, {0u}, {0u, 1u}, {0u, 1u, 2u, 8u, 9u, 10u}}
        };
        for (std::size_t i = 0u; i < sizeof(cfgs) / sizeof(cfgs[0]); ++i) {
            LrcPlan plan;
            CHECK(lrc_plan_init(cfgs[i].var, cfgs[i].k, cfgs[i].l, cfgs[i].r, nullptr, &plan) == LYNX_SUCCESS);
            verify_multi_isa_encode_and_decode(plan, cfgs[i].sb, cfgs[i].er_single, 9000u + 10u * i);
            verify_multi_isa_encode_and_decode(plan, cfgs[i].sb, cfgs[i].er_pair,   9001u + 10u * i);
            verify_multi_isa_encode_and_decode(plan, cfgs[i].sb, cfgs[i].er_multi,  9002u + 10u * i);
        }
    }

    /* 2. AS_PACK4_LW & AS_PACK4_RF: multi-strip pkt_b = 18464 (16384 + 2080) exercising k_rank=0, 3, 9, 12 + row pad! */
    {
        const LrcArenaVariant as_vars[2] = {LRC_VAR_ARENA_AS_PACK4_LW, LRC_VAR_ARENA_AS_PACK4_RF};
        const std::size_t sb_as = 73856u; /* pkt_b = 18464 B (16 KiB strip + 2080 B odd tail!) */
        for (std::size_t vi = 0u; vi < 2u; ++vi) {
            LrcPlan plan;
            CHECK(lrc_plan_init(as_vars[vi], 16u, 2u, 4u, nullptr, &plan) == LYNX_SUCCESS);
            verify_multi_isa_encode_and_decode(plan, sb_as, {0u}, 9100u + 20u * vi);
            verify_multi_isa_encode_and_decode(plan, sb_as, {15u}, 9101u + 20u * vi);
            verify_multi_isa_encode_and_decode(plan, sb_as, {16u}, 9102u + 20u * vi); /* LW XOR fast path / RF k_rank=0 */
            verify_multi_isa_encode_and_decode(plan, sb_as, {18u}, 9103u + 20u * vi);
            verify_multi_isa_encode_and_decode(plan, sb_as, {0u, 1u}, 9104u + 20u * vi);
            verify_multi_isa_encode_and_decode(plan, sb_as, {0u, 1u, 8u, 9u, 18u}, 9105u + 20u * vi);
        }
    }

    /* 3. FROB16_ONDEMAND & FROB16_ORBIT_SORTED (5B & 8B): multi-strip S = 20544 B (16384 + 4160), num_unk = 1..4! */
    {
        LrcPlan p_ond, p_orb5, p_orb8;
        CHECK(lrc_plan_init_frob16(LRC_VAR_ARENA_FROB16_ONDEMAND, FROB16_SEED_KUMMER_VK, nullptr, &p_ond) == LYNX_SUCCESS);
        CHECK(lrc_plan_init_frob16(LRC_VAR_ARENA_FROB16_ORBIT_SORTED, FROB16_SEED_KUMMER_VK, nullptr, &p_orb5) == LYNX_SUCCESS);
        CHECK(lrc_plan_init_frob16(LRC_VAR_ARENA_FROB16_ORBIT_SORTED, FROB16_SEED_KUMMER_VK, nullptr, &p_orb8) == LYNX_SUCCESS);

        std::vector<uint8_t> sc(frob16_orbit_build_scratch_bytes(), 0u);
        std::vector<uint8_t> st5(frob16_orbit_storage_bytes(FROB16_KEY_5B_PACKED), 0u);
        std::vector<uint8_t> st8(frob16_orbit_storage_bytes(FROB16_KEY_8B_U64), 0u);
        Frob16OrbitTable tbl5{}, tbl8{};
        CHECK(frob16_orbit_table_build(FROB16_SEED_KUMMER_VK, FROB16_KEY_5B_PACKED,
                                       st5.data(), st5.size(), sc.data(), sc.size(), &tbl5, nullptr) == LYNX_SUCCESS);
        CHECK(frob16_orbit_table_build(FROB16_SEED_KUMMER_VK, FROB16_KEY_8B_U64,
                                       st8.data(), st8.size(), sc.data(), sc.size(), &tbl8, nullptr) == LYNX_SUCCESS);
        CHECK(lrc_plan_attach_frob16_orbit_table(&p_orb5, &tbl5) == LYNX_SUCCESS);
        CHECK(lrc_plan_attach_frob16_orbit_table(&p_orb8, &tbl8) == LYNX_SUCCESS);

        const std::size_t sb_f = 20544u; /* 16384 + 4160 B */
        const std::vector<std::vector<uint32_t>> f_pats = {
            {0u, 1u},                        /* num_unk = 1 (pairS pre-fold!) */
            {0u, 1u, 2u},                    /* num_unk = 2 */
            {0u, 1u, 8u, 9u, 16u, 17u},      /* num_unk = 3 across 3 groups */
            {0u, 1u, 2u, 8u, 9u, 10u},       /* num_unk = 4 (multi_er) */
            {0u, 1u, 36u, 37u}               /* num_unk = 3 with erased globals */
        };
        for (std::size_t pi = 0u; pi < f_pats.size(); ++pi) {
            verify_multi_isa_encode_and_decode(p_ond,  sb_f, f_pats[pi], 9200u + pi);
            verify_multi_isa_encode_and_decode(p_orb5, sb_f, f_pats[pi], 9200u + pi);
            verify_multi_isa_encode_and_decode(p_orb8, sb_f, f_pats[pi], 9200u + pi);
        }
    }

    /* 4. D32/A32/D64/A64 Transpose: pkt_b = 9248 B (2*4096 + 1056) exercising batched verify, Mode 1/2,
     *    Mode 3A Schur (mg = 1, 2, 3, 4), and Mode 3B Fallback (erased standalone global + mg = 5)! */
    {
        LrcPlan d32, a32, d64, a64;
        CHECK(lrc_plan_init(LRC_VAR_ARENA_D32_TRANSPOSE, 32u, 4u, 4u, nullptr, &d32) == LYNX_SUCCESS);
        CHECK(lrc_plan_init(LRC_VAR_ARENA_A32_TRANSPOSE, 32u, 4u, 4u, nullptr, &a32) == LYNX_SUCCESS);
        CHECK(lrc_plan_init(LRC_VAR_ARENA_D64_TRANSPOSE, 64u, 8u, 8u, nullptr, &d64) == LYNX_SUCCESS);
        CHECK(lrc_plan_init(LRC_VAR_ARENA_A64_TRANSPOSE, 64u, 8u, 8u, nullptr, &a64) == LYNX_SUCCESS);

        const std::size_t sb32 = 36992u; /* alpha=4 => pkt_b = 9248 B (2*4096 + 1056) */
        const std::size_t sb64 = 73984u; /* alpha=8 => pkt_b = 9248 B (2*4096 + 1056) */

        /* D32: Mode 1 (data + standalone global), Mode 2 (pair), Mode 3A Schur (mg=1,2,3,4), Mode 3B Fallback (erased global) */
        verify_multi_isa_encode_and_decode(d32, sb32, {0u}, 9300u);
        verify_multi_isa_encode_and_decode(d32, sb32, {36u}, 9301u);                         /* standalone global */
        verify_multi_isa_encode_and_decode(d32, sb32, {0u, 1u}, 9302u);                      /* Mode 2 */
        verify_multi_isa_encode_and_decode(d32, sb32, {0u, 1u, 2u}, 9303u);                  /* Schur mg=1 */
        verify_multi_isa_encode_and_decode(d32, sb32, {0u, 1u, 2u, 8u, 9u, 10u}, 9304u);     /* Schur mg=2 (hoisted sinv) */
        verify_multi_isa_encode_and_decode(d32, sb32, {0u, 1u, 8u, 9u, 16u, 17u}, 9305u);    /* Schur mg=3 (sdim=9) */
        verify_multi_isa_encode_and_decode(d32, sb32, {0u, 1u, 8u, 9u, 16u, 17u, 24u, 25u}, 9306u); /* Schur mg=4 (sdim=16) */
        verify_multi_isa_encode_and_decode(d32, sb32, {0u, 1u, 36u}, 9307u);                 /* Fallback (erased global) */

        /* A32: Mode 1, Mode 2, Schur mg=1,2,3,4 using exact plan group_starts! */
        const uint32_t a32_g0 = a32.group_starts[0], a32_g1 = a32.group_starts[1];
        const uint32_t a32_g2 = a32.group_starts[2], a32_g3 = a32.group_starts[3];
        verify_multi_isa_encode_and_decode(a32, sb32, {a32_g1}, 9320u);
        verify_multi_isa_encode_and_decode(a32, sb32, {a32_g1, a32_g1 + 1u}, 9321u);
        verify_multi_isa_encode_and_decode(a32, sb32, {a32_g1, a32_g1 + 1u, a32_g1 + 2u}, 9322u);
        verify_multi_isa_encode_and_decode(a32, sb32, {a32_g1, a32_g1 + 1u, a32_g1 + 2u, a32_g2, a32_g2 + 1u, a32_g2 + 2u}, 9323u);
        verify_multi_isa_encode_and_decode(a32, sb32, {a32_g1, a32_g1 + 1u, a32_g2, a32_g2 + 1u, a32_g3, a32_g3 + 1u}, 9324u);
        verify_multi_isa_encode_and_decode(a32, sb32, {a32_g0, 32u, a32_g1, a32_g1 + 1u, a32_g2, a32_g2 + 1u, a32_g3, a32_g3 + 1u}, 9325u);

        /* D64: Mode 1 (data + standalone global), Mode 2, Schur mg=1,2,3,4, Fallback (erased global + mg=5!) */
        verify_multi_isa_encode_and_decode(d64, sb64, {0u}, 9340u);
        verify_multi_isa_encode_and_decode(d64, sb64, {72u}, 9341u);
        verify_multi_isa_encode_and_decode(d64, sb64, {0u, 1u}, 9342u);
        verify_multi_isa_encode_and_decode(d64, sb64, {0u, 1u, 2u}, 9343u);
        verify_multi_isa_encode_and_decode(d64, sb64, {0u, 1u, 2u, 8u, 9u, 10u}, 9344u);
        verify_multi_isa_encode_and_decode(d64, sb64, {0u, 1u, 8u, 9u, 16u, 17u}, 9345u);
        verify_multi_isa_encode_and_decode(d64, sb64, {0u, 1u, 8u, 9u, 16u, 17u, 24u, 25u}, 9346u);
        verify_multi_isa_encode_and_decode(d64, sb64, {0u, 1u, 72u}, 9347u);                 /* Fallback (erased global) */
        verify_multi_isa_encode_and_decode(d64, sb64, {0u, 1u, 8u, 9u, 16u, 17u, 24u, 25u, 32u, 33u}, 9348u); /* Fallback mg=5! */

        /* A64: Mode 1, Mode 2, Schur mg=2, Fallback mg=5 using exact plan group_starts! */
        const uint32_t a64_g1 = a64.group_starts[1], a64_g2 = a64.group_starts[2];
        const uint32_t a64_g3 = a64.group_starts[3], a64_g4 = a64.group_starts[4], a64_g5 = a64.group_starts[5];
        verify_multi_isa_encode_and_decode(a64, sb64, {a64_g1}, 9360u);
        verify_multi_isa_encode_and_decode(a64, sb64, {a64_g1, a64_g1 + 1u}, 9361u);
        verify_multi_isa_encode_and_decode(a64, sb64, {a64_g1, a64_g1 + 1u, a64_g1 + 2u, a64_g2, a64_g2 + 1u, a64_g2 + 2u}, 9362u);
        verify_multi_isa_encode_and_decode(a64, sb64, {a64_g1, a64_g1 + 1u, a64_g2, a64_g2 + 1u, a64_g3, a64_g3 + 1u, a64_g4, a64_g4 + 1u, a64_g5, a64_g5 + 1u}, 9363u);

        /* 5. [TD-C1-R1-P1-1] Separate-allocation per-subpacket standalone global repair (strict C++20 provenance / ASan redzone guard!) */
        const std::vector<LynxCpuIsa> isas = supported_host_isas();
        const LrcPlan* sep_plans[2] = {&d32, &d64};
        const std::size_t sep_sbs[2] = {sb32, sb64};
        const uint32_t sep_globs[2][2] = {{36u, 39u}, {72u, 79u}};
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

                /* Independently heap-allocate EVERY active sub-packet with exact pkt_b length! */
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
/* Suite 10: Cycle-2 Moore-Butterfly, Decoupled Schur, Local-Peeled AS4 & 6-ISA */
/* ========================================================================== */

void test_suite10_cycle2_edge_coverage() {
    std::printf("[10/10] Testing Cycle-2 Moore-Butterfly, Decoupled Schur, Local-Peeled AS4 & 6-ISA parity...\n");

    /* 1. 1009 SCALAR_64_8_8: field-split m==1, singleton+multi, hi4 extra8 & compact fallback, non-hi4 & glob_ecnt>=2 */
    {
        LrcPlan s64;
        CHECK(lrc_plan_init(LRC_VAR_ARENA_SCALAR_64_8_8, 64u, 8u, 8u, nullptr, &s64) == LYNX_SUCCESS);
        const std::size_t sbs[4] = {4096u, 4100u, 8224u, 16384u};
        for (std::size_t si = 0u; si < 4u; ++si) {
            const std::size_t sb = sbs[si];
            verify_multi_isa_encode_and_decode(s64, sb, {0u, 1u}, 10000u + 20u * si);                         /* m==1 field-split */
            verify_multi_isa_encode_and_decode(s64, sb, {0u, 64u}, 10001u + 20u * si);                        /* m==1 local erased */
            verify_multi_isa_encode_and_decode(s64, sb, {0u, 1u, 8u}, 10002u + 20u * si);                     /* singleton + m==1 */
            verify_multi_isa_encode_and_decode(s64, sb, {0u, 1u, 2u, 8u, 9u, 10u}, 10003u + 20u * si);        /* hi4 extra8 (mg=2) */
            verify_multi_isa_encode_and_decode(s64, sb, {0u, 1u, 8u, 9u, 16u, 17u, 24u, 25u}, 10004u + 20u * si); /* hi4 mg=4 (compact on 4K!) */
            verify_multi_isa_encode_and_decode(s64, sb, {0u, 1u, 76u, 77u, 78u, 79u}, 10005u + 20u * si);     /* globals 4..7 erased -> non-hi4 + glob_ecnt=4 */
            verify_multi_isa_encode_and_decode(s64, sb, {0u, 1u, 8u, 9u, 76u, 77u, 78u, 79u}, 10006u + 20u * si); /* non-hi4 m=2 + glob_ecnt=4 */
            verify_multi_isa_encode_and_decode(s64, sb, {72u}, 10007u + 20u * si);                            /* single global row 0 */
            verify_multi_isa_encode_and_decode(s64, sb, {79u}, 10008u + 20u * si);                            /* single global row 7 */
        }
    }

    /* 2. D64 / A64 Transpose: S=4096 (plane_b=32 < 128 cliff), S=20480 (plane_b=160 tail), S=65536 (multi-strip),
     *    all_hi4 + decoupled Schur, all_hi4 + coupled Schur (groups 4,5), !all_hi4 (U=6), local pivot erased! */
    {
        LrcPlan d64, a64;
        CHECK(lrc_plan_init(LRC_VAR_ARENA_D64_TRANSPOSE, 64u, 8u, 8u, nullptr, &d64) == LYNX_SUCCESS);
        CHECK(lrc_plan_init(LRC_VAR_ARENA_A64_TRANSPOSE, 64u, 8u, 8u, nullptr, &a64) == LYNX_SUCCESS);
        const std::size_t sbs[3] = {4096u, 20480u, 65536u};
        for (std::size_t si = 0u; si < 3u; ++si) {
            const std::size_t sb = sbs[si];
            verify_multi_isa_encode_and_decode(d64, sb, {64u, 0u}, 10100u + 20u * si);                        /* Mode 2 sa==0 (L0 erased) */
            verify_multi_isa_encode_and_decode(d64, sb, {0u, 1u, 2u, 8u, 9u, 10u}, 10101u + 20u * si);        /* hi4 + decoupled Schur */
            verify_multi_isa_encode_and_decode(d64, sb, {32u, 33u, 34u, 40u, 41u, 42u}, 10102u + 20u * si);   /* hi4 + COUPLED Schur (groups 4,5!) */
            verify_multi_isa_encode_and_decode(d64, sb, {0u, 1u, 2u, 3u, 8u, 9u, 10u, 11u}, 10103u + 20u * si); /* !all_hi4 (U=6 -> all8!) */
            verify_multi_isa_encode_and_decode(d64, sb, {64u, 0u, 1u, 65u, 8u, 9u}, 10104u + 20u * si);       /* piv_slot==0 (local erased in Mode 3A) */

            const uint32_t g1 = a64.group_starts[1], g2 = a64.group_starts[2];
            const uint32_t g4 = a64.group_starts[4], g5 = a64.group_starts[5];
            verify_multi_isa_encode_and_decode(a64, sb, {65u, g1 + 8u}, 10110u + 20u * si);                   /* A64 Mode 2 L1 + s==8 erased */
            verify_multi_isa_encode_and_decode(a64, sb, {g1, g1 + 1u, g1 + 2u, g2, g2 + 1u, g2 + 2u}, 10111u + 20u * si); /* hi4 + decoupled */
            verify_multi_isa_encode_and_decode(a64, sb, {g4, g4 + 1u, g4 + 2u, g5, g5 + 1u, g5 + 2u}, 10112u + 20u * si); /* hi4 + COUPLED (groups 4,5!) */
            verify_multi_isa_encode_and_decode(a64, sb, {g1, g1 + 1u, g1 + 2u, g1 + 3u, g2, g2 + 1u, g2 + 2u, g2 + 3u}, 10113u + 20u * si); /* !all_hi4 U=6 */
            verify_multi_isa_encode_and_decode(a64, sb, {0u, 72u, g1, g1 + 1u}, 10114u + 20u * si);           /* A64 group 0 (data+global) + group 1 */
        }
    }

    /* 3. D32 / A32 Transpose: S=4096 (eo4 enc / eo16 dec), S=32768 (4K eo16), S=65536 (8K eo16),
     *    decoupled (U=2, mg=1) vs coupled (U=4, mg=2), Mode 2 sa==0, piv_slot==0! */
    {
        LrcPlan d32, a32;
        CHECK(lrc_plan_init(LRC_VAR_ARENA_D32_TRANSPOSE, 32u, 4u, 4u, nullptr, &d32) == LYNX_SUCCESS);
        CHECK(lrc_plan_init(LRC_VAR_ARENA_A32_TRANSPOSE, 32u, 4u, 4u, nullptr, &a32) == LYNX_SUCCESS);
        const std::size_t sbs[3] = {4096u, 32768u, 65536u};
        for (std::size_t si = 0u; si < 3u; ++si) {
            const std::size_t sb = sbs[si];
            verify_multi_isa_encode_and_decode(d32, sb, {32u, 0u}, 10200u + 20u * si);                        /* Mode 2 sa==0 */
            verify_multi_isa_encode_and_decode(d32, sb, {0u, 1u, 2u}, 10201u + 20u * si);                     /* Mode 3A decoupled (U=2, mg=1) */
            verify_multi_isa_encode_and_decode(d32, sb, {0u, 1u, 2u, 8u, 9u, 10u}, 10202u + 20u * si);        /* Mode 3A coupled (U=4, mg=2) */
            verify_multi_isa_encode_and_decode(d32, sb, {32u, 0u, 1u, 33u, 8u, 9u}, 10203u + 20u * si);       /* Mode 3A piv_slot==0 */

            const uint32_t g0 = a32.group_starts[0], g1 = a32.group_starts[1];
            verify_multi_isa_encode_and_decode(a32, sb, {32u, g0}, 10210u + 20u * si);                        /* A32 Mode 2 g0 L0+data */
            verify_multi_isa_encode_and_decode(a32, sb, {36u, g0}, 10211u + 20u * si);                        /* A32 Mode 2 g0 global+data */
            verify_multi_isa_encode_and_decode(a32, sb, {g1, g1 + 1u, g1 + 2u}, 10212u + 20u * si);           /* A32 decoupled (U=2, mg=1) */
            verify_multi_isa_encode_and_decode(a32, sb, {g0, g0 + 1u, g0 + 2u, g1, g1 + 1u, g1 + 2u}, 10213u + 20u * si); /* A32 coupled */
        }
    }

    /* 4. AS_PACK4_LW & AS_PACK4_RF: local-peeled multi-loss (n_np=0, RF flip=true & false, local erased, 6-loss, sparse B_hi) */
    {
        const LrcArenaVariant as_vars[2] = {LRC_VAR_ARENA_AS_PACK4_LW, LRC_VAR_ARENA_AS_PACK4_RF};
        const std::size_t sbs[2] = {4096u, 65536u};
        for (std::size_t vi = 0u; vi < 2u; ++vi) {
            LrcPlan plan;
            CHECK(lrc_plan_init(as_vars[vi], 16u, 2u, 4u, nullptr, &plan) == LYNX_SUCCESS);
            for (std::size_t si = 0u; si < 2u; ++si) {
                const std::size_t sb = sbs[si];
                const std::size_t seed = 10300u + 40u * vi + 20u * si;
                verify_multi_isa_encode_and_decode(plan, sb, {0u, 8u, 18u}, seed + 0u);                       /* n_np == 0 (piv < 4) */
                verify_multi_isa_encode_and_decode(plan, sb, {5u, 13u, 18u, 19u}, seed + 1u);                 /* n_np == 0 (RF piv >= 4 B_g flip!) */
                verify_multi_isa_encode_and_decode(plan, sb, {0u, 5u, 8u, 13u, 18u}, seed + 2u);              /* RF flip==true (piv<4, np>=4) */
                verify_multi_isa_encode_and_decode(plan, sb, {4u, 5u, 12u, 13u, 18u}, seed + 3u);             /* RF piv>=4, np>=4 (flip==false) */
                verify_multi_isa_encode_and_decode(plan, sb, {4u, 0u, 12u, 8u, 18u}, seed + 4u);              /* RF piv>=4, np<4 (reversed order) */
                verify_multi_isa_encode_and_decode(plan, sb, {0u, 1u, 16u, 8u, 9u, 17u}, seed + 5u);          /* BOTH locals erased (has_hl={F,F}) */
                verify_multi_isa_encode_and_decode(plan, sb, {0u, 1u, 16u, 8u, 9u}, seed + 6u);               /* L0 erased, L1 peeled */
                verify_multi_isa_encode_and_decode(plan, sb, {0u, 1u, 2u, 8u, 9u, 10u}, seed + 7u);           /* 6-loss max MR (data only) */
                verify_multi_isa_encode_and_decode(plan, sb, {0u, 1u, 2u, 3u, 4u, 8u}, seed + 8u);            /* 5 in g0 + 1 in g1 */
                verify_multi_isa_encode_and_decode(plan, sb, {0u, 1u, 16u, 18u, 19u}, seed + 9u);             /* 2 data + L0 + 2 globals (excess=4) */
                verify_multi_isa_encode_and_decode(plan, sb, {0u, 1u, 8u, 18u, 19u, 20u}, seed + 12u);        /* 2 in g0 + 1 in g1 + 3 globals (6-loss!) */
                verify_multi_isa_encode_and_decode(plan, sb, {0u, 16u}, seed + 10u);                          /* pairS data+L0 */
                verify_multi_isa_encode_and_decode(plan, sb, {18u, 19u}, seed + 11u);                         /* pair globals (K=6) */
            }
        }
    }

    /* 5. Profile 308 (SCALAR 13G/80X L1D-tiled parity) & Profile 309 (2-stage factored decode_multi nu=1..4) */
    {
        LrcPlan p308, p309;
        CHECK(lrc_plan_init(LRC_VAR_P308_H4_ORBIT, 16u, 2u, 4u, nullptr, &p308) == LYNX_SUCCESS);
        CHECK(lrc_plan_init(LRC_VAR_P309_H4_SHIFT4, 16u, 2u, 4u, nullptr, &p309) == LYNX_SUCCESS);
        verify_multi_isa_encode_and_decode(p308, 2048u,  {0u, 1u, 8u, 9u, 18u}, 10400u);
        verify_multi_isa_encode_and_decode(p308, 2080u,  {0u, 1u, 8u, 9u, 18u}, 10401u); /* odd tail > 2K L1D tile */
        verify_multi_isa_encode_and_decode(p308, 65536u, {0u, 1u, 8u, 9u, 18u}, 10402u);

        const std::size_t sbs9[3] = {64u, 4096u, 65536u};
        for (std::size_t si = 0u; si < 3u; ++si) {
            const std::size_t sb = sbs9[si];
            verify_multi_isa_encode_and_decode(p309, sb, {0u, 1u, 8u}, 10410u + 10u * si);                    /* singleton + nu=1 */
            verify_multi_isa_encode_and_decode(p309, sb, {0u, 1u, 18u}, 10411u + 10u * si);                   /* nu=1 + global */
            verify_multi_isa_encode_and_decode(p309, sb, {0u, 1u, 8u, 9u, 18u}, 10412u + 10u * si);           /* nu=2 + global */
            verify_multi_isa_encode_and_decode(p309, sb, {0u, 1u, 2u, 8u, 9u, 18u}, 10413u + 10u * si);       /* nu=3 + global */
            verify_multi_isa_encode_and_decode(p309, sb, {0u, 1u, 2u, 8u, 9u, 10u}, 10414u + 10u * si);       /* nu=4 max MR */
            verify_multi_isa_encode_and_decode(p309, sb, {0u, 1u, 16u, 18u}, 10415u + 10u * si);              /* local + global */
        }
    }
}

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

        lynx_ec_t ec{};
        ec.struct_size = sizeof(ec);
        ec.mode        = LYNX_EC_AUTH_PMDS;
        ec.max_errors  = 3u;

        lynx_error_report_t rep{};
        rep.struct_size = sizeof(rep);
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
        lynx_ec_t ec{};
        ec.struct_size = sizeof(ec);
        ec.mode        = LYNX_EC_AUTH_PMDS;
        ec.max_errors  = 3u;

        /* Wrong digest exercises canonical sorted rejected-support cache ({0,8,9} -> [9,8] -> [8,9], {0,57,8,9} -> [8,9]) */
        lynx_integrity_t bad_auth = auth;
        bad_auth.expected_digest.bytes[0] ^= 0xFFu;
        lynx_error_report_t bad_rep{};
        bad_rep.struct_size = sizeof(bad_rep);
        LrcLocateStats bad_stats{};
        CHECK(lrc_locate_and_correct(&plan, nullptr, &ec, &bad_auth, &erased_nd, 1u,
                                     rw.data(), 128u, &bad_rep, true, ws.data(), ws.size(), &bad_stats) == LYNX_INTEGRITY_FAILURE);
        CHECK(work == snap);
        CHECK(bad_stats.sha_calls == 1u);
        CHECK(bad_stats.rejected_cache_hits >= 1u);
        CHECK(bad_stats.full_solves == bad_stats.sha_calls + bad_stats.rejected_cache_hits);

        /* Valid digest recovers exact clean stripe */
        lynx_error_report_t rep{};
        rep.struct_size = sizeof(rep);
        LrcLocateStats ok_stats{};
        CHECK(lrc_locate_and_correct(&plan, nullptr, &ec, &auth, &erased_nd, 1u,
                                     rw.data(), 128u, &rep, true, ws.data(), ws.size(), &ok_stats) == LYNX_SUCCESS);
        CHECK(rep.errors == 2u && rep.erasures == 1u && rep.authenticated == 1u);
        CHECK(ok_stats.sha_calls == 1u && ok_stats.rejected_cache_hits == 0u);
        for (uint32_t i = 0u; i < plan.n; ++i) {
            CHECK(work[i] == clean.shards[i]);
        }
    }

    /* 6. D4L-P2-01 witness: bulk_gf32_matvec zero-column handling for rows > 16 (overwrite zeroes, accumulate preserves) */
    {
        const KernelTable& kt = active_kernel_table();
        const std::size_t test_sizes[2] = {4u, 4100u};
        for (std::size_t sz : test_sizes) {
            std::vector<std::vector<uint8_t>> bufs(17u, std::vector<uint8_t>(sz, 0xA5u));
            uint8_t* outs[17];
            for (std::size_t r = 0u; r < 17u; ++r) {
                outs[r] = bufs[r].data();
            }
            /* accumulate == true with cols == 0 must preserve existing 0xA5 contents */
            bulk_gf32_matvec(kt, nullptr, 17u, 0u, nullptr, outs, sz, true);
            for (std::size_t r = 0u; r < 17u; ++r) {
                for (std::size_t b = 0u; b < sz; ++b) {
                    CHECK(bufs[r][b] == 0xA5u);
                }
            }
            /* accumulate == false with cols == 0 and rows == 17 > 16 must zero all 17 output rows */
            bulk_gf32_matvec(kt, nullptr, 17u, 0u, nullptr, outs, sz, false);
            for (std::size_t r = 0u; r < 17u; ++r) {
                for (std::size_t b = 0u; b < sz; ++b) {
                    CHECK(bufs[r][b] == 0x00u);
                }
            }
        }
    }
}

} // namespace

int main() {
    test_suite1_profile300();
    test_suite2_profile301_305();
    test_suite3_profile308_309();
    test_suite4_as_pack4();
    test_suite5_frob16();
    test_suite6_transpose_and_scalar64();
    test_suite7_e15_security_gate();
    test_suite8_api_negative();
    test_suite9_cycle1_edge_coverage();
    test_suite10_cycle2_edge_coverage();
    test_suite11_wide_mixed_e3_pmds();
    std::printf("ALL TRACK D (D0 + D1 + D2 + Cycle-1 + Cycle-2 + Wide-E3) TESTS PASSED (%u assertions verified across all 14 variants)!\n", g_checks);
    return 0;
}
