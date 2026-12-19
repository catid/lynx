/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * test_clay_b1.cpp — Comprehensive Track B1..B2 verification suite for:
 *   1. 7-ISA coupled-pair & 2-way linear-combination kernels (bit-exact across all live ISAs)
 *   2. 7-ISA cache-blocked zero-B_D fiber-fused encode vs B0 reference & frozen KATs
 *   3. 7-ISA minimum-bandwidth single-node repair (nullptr-poisoned subpackets & whole shards)
 *   4. 7-ISA multi-node MDS erasure decode (1..R erasures incl. P0-FIX-2 & SHARED16)
 *   5. Frozen A2 4 KiB-aligned I/O coalescing & max_transfer split-stitching roundtrips
 *   6. Frozen A3 "LYNX-LEAF-V1\0" & "LYNX-STRIPE-V1\0" Verify-Then-Commit (0 mutation on 1-bit flip)
 *   7. Odd-aligned workspaces, overlap/ABI/slice/workspace-too-small error hygiene
 *   8. Cycle-1 7-ISA fused kernels (encode_group_q4, uncouple_parity_q4, couple_matvec_r4_batch
 *      modes 0..3 + NT, sparse_matvec_4row_batch) & bit-exact plan_repair fast-path equivalence
 */

#include "core/lynx_internal.hpp"
#include "integrity/lynx_sha256.hpp"
#include "io/lynx_io_coalescer.hpp"
#include "profiles/clay/clay_engine.hpp"
#include "profiles/clay/clay_kernels.hpp"
#include "profiles/clay/clay_reference.hpp"

#include <algorithm>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace lynx_clay;

uint64_t g_checks = 0u;
uint64_t g_fails  = 0u;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "[FAIL] test_clay_b1.cpp:%d: %s\n", line, expr);
    }
}

void require_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "[FATAL] test_clay_b1.cpp:%d: %s\n", line, expr);
        std::exit(1);
    }
}

#define CHECK(expr)   check_impl(static_cast<bool>(expr), #expr, __LINE__)
#define REQUIRE(expr) require_impl(static_cast<bool>(expr), #expr, __LINE__)

/* Independent bit-by-bit GF(2^8) (poly 0x11D) oracle with zero shared tables. */
uint8_t oracle_gf256_mul(uint8_t a, uint8_t b) {
    uint8_t res = 0u;
    for (int bit = 0; bit < 8; ++bit) {
        if ((b & 1u) != 0u) {
            res = static_cast<uint8_t>(res ^ a);
        }
        const uint8_t hi = static_cast<uint8_t>(a & 0x80u);
        a = static_cast<uint8_t>(a << 1u);
        if (hi != 0u) {
            a = static_cast<uint8_t>(a ^ 0x1Du);
        }
        b = static_cast<uint8_t>(b >> 1u);
    }
    return res;
}

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed) : s(seed ? seed : UINT64_C(0x9E3779B97F4A7C15)) {}
    uint64_t next() {
        uint64_t x = s;
        x ^= x << 13u;
        x ^= x >> 7u;
        x ^= x << 17u;
        s = x;
        return x;
    }
    uint8_t next_u8() { return static_cast<uint8_t>(next() & 0xFFu); }
    void fill(uint8_t* p, std::size_t n) {
        for (std::size_t i = 0u; i < n; ++i) {
            p[i] = next_u8();
        }
    }
};

lynx_config_t make_cfg(
    LynxProfile profile,
    LynxLayout  layout,
    uint32_t    k,
    uint32_t    r,
    uint64_t    shard_bytes = 0u,
    uint32_t    layout_param = 0u) {
    lynx_config_t cfg{};
    cfg.struct_size      = static_cast<uint32_t>(sizeof(cfg));
    cfg.family           = LYNX_CODE_CLAY;
    cfg.profile          = profile;
    cfg.layout           = layout;
    cfg.layout_parameter = layout_param;
    cfg.k                = k;
    cfg.r                = r;
    cfg.l                = 0u;
    cfg.shard_bytes      = shard_bytes;
    return cfg;
}

std::vector<LynxCpuIsa> collect_live_isas() {
    const LynxCpuIsa all[] = {
        LYNX_ISA_SCALAR,
        LYNX_ISA_SSSE3,
        LYNX_ISA_AVX2,
        LYNX_ISA_AVX2_GFNI,
        LYNX_ISA_AVX512,
        LYNX_ISA_AVX512_GFNI,
        LYNX_ISA_NEON,
    };
    std::vector<LynxCpuIsa> live;
    for (LynxCpuIsa isa : all) {
        if (lynx_internal::isa_is_supported(isa) &&
            lynx_internal::kernel_table_for_isa(isa) != nullptr &&
            clay_kernel_table_for_isa(isa) != nullptr) {
            live.push_back(isa);
        }
    }
    return live;
}

const char* isa_name(LynxCpuIsa isa) {
    switch (isa) {
        case LYNX_ISA_AUTO:        return "AUTO";
        case LYNX_ISA_SCALAR:      return "SCALAR";
        case LYNX_ISA_SSSE3:       return "SSSE3";
        case LYNX_ISA_AVX2:        return "AVX2";
        case LYNX_ISA_AVX2_GFNI:   return "AVX2_GFNI";
        case LYNX_ISA_AVX512:      return "AVX512";
        case LYNX_ISA_AVX512_GFNI: return "AVX512_GFNI";
        case LYNX_ISA_NEON:        return "NEON";
        default:                   return "UNKNOWN";
    }
}

void hex_of_hash(const uint8_t h[32], char out[65]) {
    static const char kHex[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        out[2 * i]     = kHex[(h[i] >> 4u) & 0x0Fu];
        out[2 * i + 1] = kHex[h[i] & 0x0Fu];
    }
    out[64] = '\0';
}

/* ========================================================================== */
/* Suite 1: 7-ISA Coupled-Pair & Lincomb2 Kernel Differential & Aliasing      */
/* ========================================================================== */

void suite_1_kernels(const std::vector<LynxCpuIsa>& live_isas) {
    std::printf("[Suite 1] 7-ISA clay_couple_pair / clay_couple_one / clay_lincomb2 (%zu live ISAs)...\n",
                live_isas.size());
    REQUIRE(!live_isas.empty());
#if defined(__x86_64__) || defined(_M_X64)
    CHECK(clay_kernel_table_for_isa(LYNX_ISA_NEON) == nullptr);
#endif
    CHECK(clay_kernel_table_for_isa(99u) == nullptr);
    CHECK(active_clay_kernel_table().couple_pair != nullptr);
    CHECK(active_clay_kernel_table().couple_one != nullptr);
    CHECK(active_clay_kernel_table().lincomb2 != nullptr);

    const ClayKernelTable* ref = clay_kernel_table_for_isa(LYNX_ISA_SCALAR);
    REQUIRE(ref != nullptr);

    const uint8_t coeffs[] = { 0x00u, 0x01u, 0x02u, 0x07u, 0x53u, 0x8Du, 0xFFu };
    const std::size_t lengths[] = {
        0u, 1u, 2u, 3u, 7u, 8u, 9u, 15u, 16u, 17u,
        31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u, 255u, 1023u, 4163u
    };
    const std::size_t offsets[] = { 0u, 1u, 3u, 7u, 15u };

    XorShift64 rng(UINT64_C(0xB1000001));
    std::vector<uint8_t> raw_a(4300u), raw_b(4300u);
    rng.fill(raw_a.data(), raw_a.size());
    rng.fill(raw_b.data(), raw_b.size());

    std::vector<uint8_t> ref_oa(4300u), ref_ob(4300u), ref_one(4300u), ref_lc(4300u);
    std::vector<uint8_t> got_oa(4300u), got_ob(4300u), got_one(4300u), got_lc(4300u);
    std::vector<uint8_t> inv_a(4300u), inv_b(4300u);

    /* Verify LYNX_ISA_SCALAR independently against bit-by-bit 0x11D polynomial oracle. */
    {
        std::vector<uint8_t> exp_oa(4300u), exp_ob(4300u), exp_lc(4300u);
        for (uint8_t c : coeffs) {
            for (std::size_t len : lengths) {
                for (std::size_t i = 0u; i < len; ++i) {
                    const uint8_t a = raw_a[i];
                    const uint8_t b = raw_b[i];
                    const uint8_t u = oracle_gf256_mul(c, static_cast<uint8_t>(a ^ b));
                    exp_oa[i] = static_cast<uint8_t>(a ^ u);
                    exp_ob[i] = static_cast<uint8_t>(b ^ u);
                }
                ref->couple_pair(ref_oa.data(), ref_ob.data(), raw_a.data(), raw_b.data(), c, len);
                ref->couple_one(ref_one.data(), raw_a.data(), raw_b.data(), c, len);
                if (len > 0u) {
                    CHECK(std::memcmp(ref_oa.data(), exp_oa.data(), len) == 0);
                    CHECK(std::memcmp(ref_ob.data(), exp_ob.data(), len) == 0);
                    CHECK(std::memcmp(ref_one.data(), exp_oa.data(), len) == 0);
                }
            }
        }
        const uint8_t oracle_pairs[][2] = {
            {0x00u, 0x00u}, {0x00u, 0x07u}, {0x8Du, 0x00u}, {0x01u, 0x01u}, {0x8Du, 0x8Cu}, {0xF6u, 0xA1u}
        };
        for (const auto& cp : oracle_pairs) {
            for (std::size_t len : lengths) {
                for (std::size_t i = 0u; i < len; ++i) {
                    exp_lc[i] = static_cast<uint8_t>(
                        oracle_gf256_mul(cp[0], raw_a[i]) ^ oracle_gf256_mul(cp[1], raw_b[i]));
                }
                const uint8_t* s0 = (cp[0] == 0u) ? nullptr : raw_a.data();
                const uint8_t* s1 = (cp[1] == 0u) ? nullptr : raw_b.data();
                ref->lincomb2(ref_lc.data(), s0, cp[0], s1, cp[1], len);
                if (len > 0u) {
                    CHECK(std::memcmp(ref_lc.data(), exp_lc.data(), len) == 0);
                }
            }
        }
    }

    for (LynxCpuIsa isa : live_isas) {
        const ClayKernelTable* kt = clay_kernel_table_for_isa(isa);
        REQUIRE(kt != nullptr && kt->isa == isa);

        for (uint8_t c : coeffs) {
            for (std::size_t len : lengths) {
                for (std::size_t off : offsets) {
                    const uint8_t* pa = raw_a.data() + off;
                    const uint8_t* pb = raw_b.data() + off;
                    uint8_t* roa = ref_oa.data() + off;
                    uint8_t* rob = ref_ob.data() + off;
                    uint8_t* goa = got_oa.data() + off;
                    uint8_t* gob = got_ob.data() + off;

                    ref->couple_pair(roa, rob, pa, pb, c, len);
                    kt->couple_pair(goa, gob, pa, pb, c, len);
                    if (len > 0u) {
                        CHECK(std::memcmp(roa, goa, len) == 0);
                        CHECK(std::memcmp(rob, gob, len) == 0);
                    }

                    /* Involution property: T_c(T_c(a, b)) == (a, b). */
                    kt->couple_pair(inv_a.data(), inv_b.data(), goa, gob, c, len);
                    if (len > 0u) {
                        CHECK(std::memcmp(inv_a.data(), pa, len) == 0);
                        CHECK(std::memcmp(inv_b.data(), pb, len) == 0);
                    }

                    /* Exact in-place aliasing: out_a == a && out_b == b. */
                    if (len > 0u) {
                        std::memcpy(goa, pa, len);
                        std::memcpy(gob, pb, len);
                    }
                    kt->couple_pair(goa, gob, goa, gob, c, len);
                    if (len > 0u) {
                        CHECK(std::memcmp(roa, goa, len) == 0);
                        CHECK(std::memcmp(rob, gob, len) == 0);
                    }

                    /* Exact swap aliasing: out_a == b && out_b == a. */
                    if (len > 0u) {
                        std::memcpy(goa, pb, len);
                        std::memcpy(gob, pa, len);
                    }
                    kt->couple_pair(goa, gob, gob, goa, c, len);
                    if (len > 0u) {
                        CHECK(std::memcmp(roa, goa, len) == 0);
                        CHECK(std::memcmp(rob, gob, len) == 0);
                    }

                    /* couple_one disjoint + in-place out == a & out == b. */
                    ref->couple_one(ref_one.data() + off, pa, pb, c, len);
                    kt->couple_one(got_one.data() + off, pa, pb, c, len);
                    if (len > 0u) {
                        CHECK(std::memcmp(ref_one.data() + off, got_one.data() + off, len) == 0);
                        CHECK(std::memcmp(roa, got_one.data() + off, len) == 0);
                        std::memcpy(got_one.data() + off, pa, len);
                        kt->couple_one(got_one.data() + off, got_one.data() + off, pb, c, len);
                        CHECK(std::memcmp(ref_one.data() + off, got_one.data() + off, len) == 0);
                        std::memcpy(got_one.data() + off, pb, len);
                        kt->couple_one(got_one.data() + off, pa, got_one.data() + off, c, len);
                        CHECK(std::memcmp(ref_one.data() + off, got_one.data() + off, len) == 0);
                    }
                }
            }
        }

        /* lincomb2 differential + sparse-zero nullptr safety + aliasing. */
        const uint8_t c_pairs[][2] = {
            {0x00u, 0x00u}, {0x00u, 0x01u}, {0x00u, 0x02u}, {0x00u, 0x07u},
            {0x01u, 0x00u}, {0x02u, 0x00u}, {0x8Du, 0x00u}, {0x01u, 0x01u},
            {0x8Du, 0x8Cu}, {0xF6u, 0xA1u}, {0x02u, 0x07u}, {0xFFu, 0x7Eu}
        };
        for (const auto& cp : c_pairs) {
            for (std::size_t len : lengths) {
                const uint8_t* s0 = (cp[0] == 0u) ? nullptr : (raw_a.data() + 3u);
                const uint8_t* s1 = (cp[1] == 0u) ? nullptr : (raw_b.data() + 5u);
                ref->lincomb2(ref_lc.data() + 1u, s0, cp[0], s1, cp[1], len);
                kt->lincomb2(got_lc.data() + 1u, s0, cp[0], s1, cp[1], len);
                if (len > 0u) {
                    CHECK(std::memcmp(ref_lc.data() + 1u, got_lc.data() + 1u, len) == 0);
                    if (cp[0] != 0u) {
                        std::memcpy(got_lc.data() + 1u, s0, len);
                        kt->lincomb2(got_lc.data() + 1u, got_lc.data() + 1u, cp[0], s1, cp[1], len);
                        CHECK(std::memcmp(ref_lc.data() + 1u, got_lc.data() + 1u, len) == 0);
                    }
                    if (cp[1] != 0u) {
                        std::memcpy(got_lc.data() + 1u, s1, len);
                        kt->lincomb2(got_lc.data() + 1u, s0, cp[0], got_lc.data() + 1u, cp[1], len);
                        CHECK(std::memcmp(ref_lc.data() + 1u, got_lc.data() + 1u, len) == 0);
                    }
                }
            }
        }
    }

}

/* ========================================================================== */
/* Suite 2: 7-ISA Encode Differential vs B0 Reference & Frozen KAT Digests    */
/* ========================================================================== */

void test_encode_case(
    LynxProfile profile,
    LynxLayout  layout,
    uint32_t    k,
    uint32_t    r,
    std::size_t subpacket_bytes,
    const std::vector<LynxCpuIsa>& live_isas,
    uint64_t    seed,
    uint32_t    layout_param = 0u) {
    lynx_config_t cfg = make_cfg(profile, layout, k, r, 0u, layout_param);
    ClayPlan ref_plan{};
    REQUIRE(clay_plan_init(&cfg, &ref_plan) == LYNX_SUCCESS);

    const std::size_t alpha = ref_plan.geom.alpha;
    const std::size_t shard_bytes = alpha * subpacket_bytes;

    XorShift64 rng(seed);
    std::vector<std::vector<uint8_t>> data(k, std::vector<uint8_t>(shard_bytes));
    std::vector<const uint8_t*> d_ptrs(k);
    for (uint32_t i = 0u; i < k; ++i) {
        rng.fill(data[i].data(), shard_bytes);
        d_ptrs[i] = data[i].data();
    }

    std::vector<std::vector<uint8_t>> ref_par(r, std::vector<uint8_t>(shard_bytes));
    std::vector<uint8_t*> rp_ptrs(r);
    for (uint32_t p = 0u; p < r; ++p) {
        rp_ptrs[p] = ref_par[p].data();
    }
    std::vector<uint8_t> ref_ws(clay_workspace_bytes(&ref_plan, CLAY_OP_ENCODE));
    REQUIRE(clay_encode_fused_zero_bd(
                &ref_plan, d_ptrs.data(), rp_ptrs.data(),
                subpacket_bytes, ref_ws.data(), ref_ws.size()) == LYNX_SUCCESS);

    for (LynxCpuIsa isa : live_isas) {
        ClayEnginePlan eng{};
        REQUIRE(clay_engine_init(&cfg, isa, &eng) == LYNX_SUCCESS);
        CHECK(eng.isa == isa);

        std::vector<std::vector<uint8_t>> got_par(r, std::vector<uint8_t>(shard_bytes, 0xCCu));
        std::vector<uint8_t*> gp_ptrs(r);
        for (uint32_t p = 0u; p < r; ++p) {
            gp_ptrs[p] = got_par[p].data();
        }
        std::vector<uint8_t> ws(clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_ENCODE, 0u));
        CHECK(clay_engine_encode(
                  &eng, d_ptrs.data(), gp_ptrs.data(),
                  subpacket_bytes, ws.data(), ws.size()) == LYNX_SUCCESS);

        for (uint32_t p = 0u; p < r; ++p) {
            CHECK(got_par[p] == ref_par[p]);
        }
    }
}

void suite_2_encode_and_kats(const std::vector<LynxCpuIsa>& live_isas) {
    std::printf("[Suite 2] 7-ISA encode differential vs B0 reference & frozen KAT SHA-256 digests...\n");

    const std::size_t odd_sbs[] = { 1u, 15u, 16u, 17u, 31u, 32u, 63u, 64u, 65u, 129u, 513u, 2049u };
    for (std::size_t sb : odd_sbs) {
        test_encode_case(LYNX_CLAY_SHARED16, LYNX_LAYOUT_LINEAR,        10u, 4u, sb, live_isas, 0x201u + sb);
        test_encode_case(LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 10u, 4u, sb, live_isas, 0x202u + sb);
        test_encode_case(LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 16u, 4u, sb, live_isas, 0x203u + sb);
    }

    /* All 5 SHARED16 geometries across LINEAR & SHARED_ROTATE, plus retired Clay 100 rejection. */
    {
        const lynx_config_t retired100 = make_cfg(LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR, 10u, 4u, 0u);
        ClayEnginePlan retired_eng{};
        CHECK(clay_engine_init(&retired100, LYNX_ISA_AUTO, &retired_eng) == LYNX_UNSUPPORTED);
    }
    const uint32_t s16_ks[5] = { 6u, 10u, 12u, 16u, 20u };
    for (uint32_t k : s16_ks) {
        test_encode_case(LYNX_CLAY_SHARED16, LYNX_LAYOUT_LINEAR,        k, 4u, 193u, live_isas, 0x210u + k);
        test_encode_case(LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, k, 4u, 193u, live_isas, 0x220u + k);
    }
    test_encode_case(LYNX_CLAY_SHARED16, LYNX_LAYOUT_LINEAR,        10u, 4u, 2500u, live_isas, 0x234u);
    test_encode_case(LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 20u, 4u, 2500u, live_isas, 0x235u);
    test_encode_case(LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 16u, 4u, 4096u, live_isas, 0x242u);

    /* Frozen 1 B/subpacket KATs matching B0 wire-order SHA-256 digests across all 5 SHARED16 geometries. */
    struct KatSpec {
        LynxProfile profile;
        LynxLayout  layout;
        uint32_t    k;
        const char* expected_sha64;
    };
    const KatSpec kats[] = {
        { LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,   6u, "323dab7aa1eb82234def9cf9e04b952fa14ae77cb163fb0cff8a035a2782f2c5" },
        { LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,  10u, "c6da5dac165814e33ad4ac3ebeae037ad93d3289b113e50acb1cad0e7f50f1c0" },
        { LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,  12u, "bdac6cd77c095673b296660b77d293514fe4620cc42dcf87736d73b59ed1fd8f" },
        { LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,  16u, "8a6880f89a3bf5591036bb1ad4907c73cc1f108276bcc7ed270026e18df190a3" },
        { LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,  20u, "807a94c7b87559ce1e6fc221ee9aaf113072833a563325bb1b362964b37664c1" },
    };

    for (const KatSpec& kat : kats) {
        REQUIRE(std::strlen(kat.expected_sha64) == 64u);
        lynx_config_t cfg = make_cfg(kat.profile, kat.layout, kat.k, 4u, 0u);
        ClayPlan bp{};
        REQUIRE(clay_plan_init(&cfg, &bp) == LYNX_SUCCESS);
        const std::size_t alpha = bp.geom.alpha;

        std::vector<std::vector<uint8_t>> data(kat.k, std::vector<uint8_t>(alpha));
        std::vector<const uint8_t*> d_ptrs(kat.k);
        for (uint32_t i = 0u; i < kat.k; ++i) {
            for (std::size_t x = 0u; x < alpha; ++x) {
                data[i][x] = static_cast<uint8_t>(((i + 1u) * 29u + 17u * x + ((x >> 3u) * 7u)) & 0xFFu);
            }
            d_ptrs[i] = data[i].data();
        }

        /* Cross-check directly against B0 reference clay_encode too! */
        std::vector<std::vector<uint8_t>> ref_p(4u, std::vector<uint8_t>(alpha, 0u));
        std::vector<uint8_t*> rp(4u);
        for (uint32_t p = 0u; p < 4u; ++p) rp[p] = ref_p[p].data();
        std::vector<uint8_t> b0_ws(clay_workspace_bytes(&bp, CLAY_OP_ENCODE));
        REQUIRE(clay_encode(&bp, d_ptrs.data(), rp.data(), 1u, b0_ws.data(), b0_ws.size()) == LYNX_SUCCESS);

        for (LynxCpuIsa isa : live_isas) {
            ClayEnginePlan eng{};
            REQUIRE(clay_engine_init(&cfg, isa, &eng) == LYNX_SUCCESS);
            std::vector<std::vector<uint8_t>> got_p(4u, std::vector<uint8_t>(alpha, 0xCCu));
            std::vector<uint8_t*> gp(4u);
            for (uint32_t p = 0u; p < 4u; ++p) gp[p] = got_p[p].data();
            std::vector<uint8_t> ws(clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_ENCODE, 0u));
            CHECK(clay_engine_encode(&eng, d_ptrs.data(), gp.data(), 1u, ws.data(), ws.size()) == LYNX_SUCCESS);

            std::vector<uint8_t> got_concat(4u * alpha);
            for (uint32_t p = 0u; p < 4u; ++p) {
                CHECK(got_p[p] == ref_p[p]);
                std::memcpy(got_concat.data() + p * alpha, got_p[p].data(), alpha);
            }
            uint8_t got_hash[32];
            char hex64[65];
            lynx_internal::sha256_bytes(got_concat.data(), got_concat.size(), got_hash);
            hex_of_hash(got_hash, hex64);
            CHECK(std::strcmp(hex64, kat.expected_sha64) == 0);
        }
    }
}

/* ========================================================================== */
/* Suite 3: 7-ISA Single-Node Repair (nullptr-Poisoned & Whole Shards)        */
/* ========================================================================== */

void test_single_repair_case(
    LynxProfile profile,
    LynxLayout  layout,
    uint32_t    k,
    uint32_t    r,
    std::size_t subpacket_bytes,
    const std::vector<uint32_t>& nodes_to_test,
    const std::vector<LynxCpuIsa>& live_isas,
    uint64_t    seed,
    uint32_t    layout_param = 0u) {
    lynx_config_t cfg = make_cfg(profile, layout, k, r, 0u, layout_param);
    ClayPlan bp{};
    REQUIRE(clay_plan_init(&cfg, &bp) == LYNX_SUCCESS);
    const uint32_t n = bp.geom.n_real;
    const uint32_t alpha = bp.geom.alpha;
    const std::size_t shard_bytes = static_cast<std::size_t>(alpha) * subpacket_bytes;

    XorShift64 rng(seed);
    std::vector<std::vector<uint8_t>> shards(n, std::vector<uint8_t>(shard_bytes));
    std::vector<const uint8_t*> d_ptrs(k);
    std::vector<uint8_t*> p_ptrs(r);
    for (uint32_t i = 0u; i < k; ++i) {
        rng.fill(shards[i].data(), shard_bytes);
        d_ptrs[i] = shards[i].data();
    }
    for (uint32_t p = 0u; p < r; ++p) {
        p_ptrs[p] = shards[k + p].data();
    }
    {
        ClayEnginePlan eng_auto{};
        REQUIRE(clay_engine_init(&cfg, LYNX_ISA_AUTO, &eng_auto) == LYNX_SUCCESS);
        std::vector<uint8_t> ws(clay_engine_workspace_bytes(&eng_auto, CLAY_ENGINE_OP_ENCODE, 0u));
        REQUIRE(clay_engine_encode(&eng_auto, d_ptrs.data(), p_ptrs.data(), subpacket_bytes, ws.data(), ws.size()) == LYNX_SUCCESS);
    }

    std::vector<uint8_t> mask_ws(clay_workspace_bytes(&bp, CLAY_OP_REPAIR_SINGLE));

    for (uint32_t failed : nodes_to_test) {
        /* Build strictly nullptr-poisoned helper_subpackets table. */
        std::vector<const uint8_t*> subpkts(static_cast<std::size_t>(n) * alpha, nullptr);
        std::size_t first_req_idx = SIZE_MAX;
        for (uint32_t h = 0u; h < n; ++h) {
            if (h == failed) {
                continue;
            }
            std::vector<uint8_t> pmask(alpha, 0u);
            REQUIRE(clay_single_repair_helper_mask(
                        &bp, failed, h, pmask.data(), pmask.size(),
                        mask_ws.data(), mask_ws.size()) == LYNX_SUCCESS);
            for (uint32_t slot = 0u; slot < alpha; ++slot) {
                if (pmask[slot] != 0u) {
                    const std::size_t idx = static_cast<std::size_t>(h) * alpha + slot;
                    subpkts[idx] = shards[h].data() + static_cast<std::size_t>(slot) * subpacket_bytes;
                    if (first_req_idx == SIZE_MAX) {
                        first_req_idx = idx;
                    }
                }
            }
        }
        REQUIRE(first_req_idx != SIZE_MAX);

        std::vector<const uint8_t*> whole_ptrs(n, nullptr);
        for (uint32_t h = 0u; h < n; ++h) {
            if (h != failed) {
                whole_ptrs[h] = shards[h].data();
            }
        }

        for (LynxCpuIsa isa : live_isas) {
            ClayEnginePlan eng{};
            REQUIRE(clay_engine_init(&cfg, isa, &eng) == LYNX_SUCCESS);
            std::vector<uint8_t> ws(clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_REPAIR_SINGLE, 0u));

            std::vector<uint8_t> rec_sub(shard_bytes, 0xEEu);
            CHECK(clay_engine_repair_single(
                      &eng, failed, subpkts.data(), rec_sub.data(),
                      subpacket_bytes, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rec_sub == shards[failed]);

            std::vector<uint8_t> rec_whole(shard_bytes, 0xDDu);
            CHECK(clay_engine_repair_single_shards(
                      &eng, failed, whole_ptrs.data(), rec_whole.data(),
                      subpacket_bytes, ws.data(), ws.size()) == LYNX_SUCCESS);
            CHECK(rec_whole == shards[failed]);
        }

        /* Missing a single required subpacket -> LYNX_NEED_MORE_DATA with 0 mutation! */
        ClayEnginePlan eng{};
        REQUIRE(clay_engine_init(&cfg, LYNX_ISA_AUTO, &eng) == LYNX_SUCCESS);
        std::vector<uint8_t> ws(clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_REPAIR_SINGLE, 0u));
        const uint8_t* saved = subpkts[first_req_idx];
        subpkts[first_req_idx] = nullptr;
        std::vector<uint8_t> canary(shard_bytes, 0x5Au);
        std::vector<uint8_t> expected_canary = canary;
        CHECK(clay_engine_repair_single(
                  &eng, failed, subpkts.data(), canary.data(),
                  subpacket_bytes, ws.data(), ws.size()) == LYNX_NEED_MORE_DATA);
        CHECK(canary == expected_canary);
        subpkts[first_req_idx] = saved;
    }
}

void suite_3_single_repair(const std::vector<LynxCpuIsa>& live_isas) {
    std::printf("[Suite 3] 7-ISA nullptr-poisoned & whole-shard single-node repair...\n");

    test_single_repair_case(LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE,  6u, 4u,   19u, {0u, 3u, 6u, 9u}, live_isas, 0x301u);
    test_single_repair_case(LYNX_CLAY_SHARED16, LYNX_LAYOUT_LINEAR,         6u, 4u,  131u, {0u, 5u, 6u, 9u}, live_isas, 0x302u);
    test_single_repair_case(LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 10u, 4u, 4163u, {0u, 4u, 9u, 10u, 13u}, live_isas, 0x305u);
    test_single_repair_case(LYNX_CLAY_SHARED16, LYNX_LAYOUT_LINEAR,        10u, 4u,  257u, {0u, 5u, 10u, 13u}, live_isas, 0x30Bu);
    test_single_repair_case(LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 12u, 4u,   83u, {0u, 7u, 12u, 15u}, live_isas, 0x303u);
    test_single_repair_case(LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 16u, 4u, 5000u, {0u, 5u, 12u, 16u, 19u}, live_isas, 0x306u);
    test_single_repair_case(LYNX_CLAY_SHARED16, LYNX_LAYOUT_LINEAR,        16u, 4u,  513u, {1u, 9u, 16u, 19u}, live_isas, 0x30Cu);
    test_single_repair_case(LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 20u, 4u,  129u, {0u, 8u, 19u, 20u, 23u}, live_isas, 0x308u);
}

/* ========================================================================== */
/* Suite 4: 7-ISA Multi-Node MDS Decode (1..R Erasures incl. P0-FIX-2)        */
/* ========================================================================== */

void test_multi_decode_case(
    LynxProfile profile,
    LynxLayout  layout,
    uint32_t    k,
    uint32_t    r,
    std::size_t subpacket_bytes,
    const std::vector<std::vector<uint32_t>>& erasure_sets,
    const std::vector<LynxCpuIsa>& live_isas,
    uint64_t    seed,
    uint32_t    layout_param = 0u) {
    lynx_config_t cfg = make_cfg(profile, layout, k, r, 0u, layout_param);
    ClayPlan bp{};
    REQUIRE(clay_plan_init(&cfg, &bp) == LYNX_SUCCESS);
    const uint32_t n = bp.geom.n_real;
    const std::size_t shard_bytes = static_cast<std::size_t>(bp.geom.alpha) * subpacket_bytes;

    XorShift64 rng(seed);
    std::vector<std::vector<uint8_t>> shards(n, std::vector<uint8_t>(shard_bytes));
    std::vector<const uint8_t*> d_ptrs(k);
    std::vector<uint8_t*> p_ptrs(r);
    for (uint32_t i = 0u; i < k; ++i) {
        rng.fill(shards[i].data(), shard_bytes);
        d_ptrs[i] = shards[i].data();
    }
    for (uint32_t p = 0u; p < r; ++p) {
        p_ptrs[p] = shards[k + p].data();
    }
    {
        ClayEnginePlan eng_auto{};
        REQUIRE(clay_engine_init(&cfg, LYNX_ISA_AUTO, &eng_auto) == LYNX_SUCCESS);
        std::vector<uint8_t> ws(clay_engine_workspace_bytes(&eng_auto, CLAY_ENGINE_OP_ENCODE, 0u));
        REQUIRE(clay_engine_encode(&eng_auto, d_ptrs.data(), p_ptrs.data(), subpacket_bytes, ws.data(), ws.size()) == LYNX_SUCCESS);
    }

    for (const auto& erased : erasure_sets) {
        const uint32_t ne = static_cast<uint32_t>(erased.size());
        std::vector<const uint8_t*> in_ptrs(n);
        for (uint32_t i = 0u; i < n; ++i) {
            in_ptrs[i] = shards[i].data();
        }
        for (uint32_t e : erased) {
            in_ptrs[e] = nullptr;
        }

        for (LynxCpuIsa isa : live_isas) {
            ClayEnginePlan eng{};
            REQUIRE(clay_engine_init(&cfg, isa, &eng) == LYNX_SUCCESS);
            std::vector<std::vector<uint8_t>> rec(ne, std::vector<uint8_t>(shard_bytes, 0xCCu));
            std::vector<uint8_t*> out_ptrs(ne);
            for (uint32_t i = 0u; i < ne; ++i) {
                out_ptrs[i] = rec[i].data();
            }
            std::vector<uint8_t> ws(clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_DECODE, 0u));
            CHECK(clay_engine_decode(
                      &eng, erased.data(), ne, in_ptrs.data(), out_ptrs.data(),
                      subpacket_bytes, ws.data(), ws.size()) == LYNX_SUCCESS);
            for (uint32_t i = 0u; i < ne; ++i) {
                CHECK(rec[i] == shards[erased[i]]);
            }
        }
    }

}

void suite_4_multi_decode(const std::vector<LynxCpuIsa>& live_isas) {
    std::printf("[Suite 4] 7-ISA multi-node MDS decode (1..R erasures, P0-FIX-2, SHARED16)...\n");

    const std::vector<std::vector<uint32_t>> er_10_4 = {
        {0u}, {11u},
        {0u, 1u}, {0u, 10u}, {10u, 13u},
        {0u, 4u, 8u}, {1u, 5u, 11u}, {2u, 10u, 12u},
        {0u, 1u, 2u, 3u},       /* Full data group erased */
        {10u, 11u, 12u, 13u},   /* All 4 parities erased */
        {0u, 5u, 10u, 12u},     /* Mixed 2D+2P P0-FIX-2 */
        {1u, 6u, 9u, 13u},      /* Mixed 3D+1P P0-FIX-2 */
        {3u, 10u, 11u, 13u},    /* Mixed 1D+3P P0-FIX-2 */
    };
    test_multi_decode_case(LYNX_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE,  6u, 4u,   17u, {{0u, 6u}, {0u, 3u, 7u, 9u}, {6u, 7u, 8u, 9u}}, live_isas, 0x401u);
    test_multi_decode_case(LYNX_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE, 12u, 4u,  389u, {{0u, 12u}, {1u, 5u, 11u, 15u}, {12u, 13u, 14u, 15u}}, live_isas, 0x402u);
    test_multi_decode_case(LYNX_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE,  10u, 4u,   65u, er_10_4, live_isas, 0x403u);
    test_multi_decode_case(LYNX_CLAY_SHARED16,         LYNX_LAYOUT_LINEAR,         10u, 4u,  257u, er_10_4, live_isas, 0x40Bu);
    test_multi_decode_case(LYNX_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE,  10u, 4u, 2500u, er_10_4, live_isas, 0x404u);

    const std::vector<std::vector<uint32_t>> er_16_4 = {
        {0u}, {19u}, {0u, 16u}, {3u, 7u, 11u}, {0u, 5u, 12u, 18u}, {16u, 17u, 18u, 19u}
    };
    test_multi_decode_case(LYNX_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE, 16u, 4u, 2501u, er_16_4, live_isas, 0x407u);
    test_multi_decode_case(LYNX_CLAY_SHARED16,         LYNX_LAYOUT_LINEAR,        16u, 4u,  513u, er_16_4, live_isas, 0x40Cu);

    /* Shortened virtual groups + q=2 + q=3 (R=3). */
    test_multi_decode_case(LYNX_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE, 20u, 4u,   73u, {{0u, 8u, 20u, 23u}, {4u, 12u, 21u}}, live_isas, 0x408u);
}

/* ========================================================================== */
/* Suite 5: Frozen A2 Coalescer Roundtrips (4 KiB Aligned + max_transfer)     */
/* ========================================================================== */

struct SimulatedReads {
    std::vector<std::vector<uint8_t>> storage;
    std::vector<lynx_ro_t>            views;
};

SimulatedReads simulate_physical_reads(
    const lynx_internal::io::CoalesceOutputs& io,
    const std::vector<std::vector<uint8_t>>&  shards,
    std::size_t                               shard_bytes) {
    SimulatedReads out;
    out.storage.resize(io.source_count);
    out.views.resize(io.source_count);
    for (std::size_t b = 0u; b < io.source_count; ++b) {
        const lynx_source_t& src = io.sources[b];
        const std::size_t len = static_cast<std::size_t>(src.len);
        out.storage[b].assign(len, 0xA5u); /* Poison padding outside logical shard */
        for (std::size_t i = 0u; i < len; ++i) {
            const uint64_t pos = src.off + i;
            if (pos < static_cast<uint64_t>(shard_bytes)) {
                out.storage[b][i] = shards[src.node][static_cast<std::size_t>(pos)];
            }
        }
        out.views[b].data  = out.storage[b].data();
        out.views[b].bytes = len;
    }
    return out;
}

void test_a2_roundtrip(
    LynxProfile profile,
    LynxLayout  layout,
    uint32_t    k,
    uint32_t    r,
    uint64_t    bound_shard_bytes,
    const std::vector<uint32_t>& erased,
    uint32_t    req_flags,
    const lynx_io_limits_t* limits,
    const std::vector<LynxCpuIsa>& live_isas,
    uint64_t    seed,
    bool        expect_split,
    uint64_t    min_blocks_per_helper,
    uint64_t    max_blocks_per_helper) {
    lynx_config_t cfg = make_cfg(profile, layout, k, r, bound_shard_bytes);
    ClayEnginePlan eng_auto{};
    REQUIRE(clay_engine_init(&cfg, LYNX_ISA_AUTO, &eng_auto) == LYNX_SUCCESS);

    const uint32_t n = eng_auto.base.geom.n_real;
    const std::size_t subpacket_bytes = static_cast<std::size_t>(eng_auto.base.geom.subpacket_bytes);
    const std::size_t shard_bytes = static_cast<std::size_t>(bound_shard_bytes);

    XorShift64 rng(seed);
    std::vector<std::vector<uint8_t>> shards(n, std::vector<uint8_t>(shard_bytes));
    std::vector<const uint8_t*> d_ptrs(k);
    std::vector<uint8_t*> p_ptrs(r);
    for (uint32_t i = 0u; i < k; ++i) {
        rng.fill(shards[i].data(), shard_bytes);
        d_ptrs[i] = shards[i].data();
    }
    for (uint32_t p = 0u; p < r; ++p) {
        p_ptrs[p] = shards[k + p].data();
    }
    {
        std::vector<uint8_t> ews(clay_engine_workspace_bytes(&eng_auto, CLAY_ENGINE_OP_ENCODE, 0u));
        REQUIRE(clay_engine_encode(&eng_auto, d_ptrs.data(), p_ptrs.data(), subpacket_bytes, ews.data(), ews.size()) == LYNX_SUCCESS);
    }

    ClayRepairPlanRequest rreq{};
    rreq.erased_nodes    = erased.data();
    rreq.num_erased      = static_cast<uint32_t>(erased.size());
    rreq.request_flags   = req_flags;
    rreq.subpacket_bytes = subpacket_bytes;
    rreq.limits          = limits;

    const std::size_t max_splits = (limits && limits->max_transfer > 0u) ? 4096u : 0u;
    std::vector<uint8_t> plan_ws(clay_engine_plan_repair_workspace_bytes(&eng_auto, limits, max_splits));
    REQUIRE(!plan_ws.empty());

    /* First probe exact required capacities via LYNX_STORAGE_TOO_SMALL (transactional). */
    lynx_internal::io::CoalesceOutputs io{};
    const LynxResult probe_rc = clay_engine_plan_repair(&eng_auto, &rreq, plan_ws.data(), plan_ws.size(), &io);
    REQUIRE(probe_rc == LYNX_STORAGE_TOO_SMALL);
    REQUIRE(io.exact_count > 0u && io.source_count > 0u && io.map_count > 0u);

    std::vector<lynx_range_t>  ex_buf(io.exact_count);
    std::vector<lynx_source_t> src_buf(io.source_count);
    std::vector<lynx_piece_t>  map_buf(io.map_count);
    io.exact       = ex_buf.data();
    io.exact_cap   = ex_buf.size();
    io.sources     = src_buf.data();
    io.sources_cap = src_buf.size();
    io.map         = map_buf.data();
    io.map_cap     = map_buf.size();

    REQUIRE(clay_engine_plan_repair(&eng_auto, &rreq, plan_ws.data(), plan_ws.size(), &io) == LYNX_SUCCESS);

    /* Verify every physical LYNX_READ source is 4 KiB-aligned! */
    const uint32_t sector = (limits && limits->sector_bytes > 0u) ? limits->sector_bytes : 4096u;
    for (std::size_t b = 0u; b < io.source_count; ++b) {
        if (io.sources[b].kind == LYNX_READ) {
            CHECK((io.sources[b].off % sector) == 0u);
            CHECK((io.sources[b].len % sector) == 0u);
            if (limits && limits->max_transfer > 0u) {
                CHECK(io.sources[b].len <= limits->max_transfer);
            }
        }
    }
    if (expect_split) {
        CHECK(io.map_count > io.exact_count);
    }

    /* Cross-check logical bytes vs B0 single-repair planner when num_erased == 1. */
    if (erased.size() == 1u) {
        ClaySingleRepairPlan b0_rp{};
        std::vector<uint8_t> b0_ws(clay_workspace_bytes(&eng_auto.base, CLAY_OP_REPAIR_SINGLE));
        CHECK(clay_plan_single_repair(
                  &eng_auto.base, erased[0], subpacket_bytes, sector,
                  &b0_rp, b0_ws.data(), b0_ws.size()) == LYNX_SUCCESS);
        CHECK(io.stats.logical_bytes ==
              static_cast<uint64_t>(b0_rp.total_logical_subpackets) * static_cast<uint64_t>(subpacket_bytes));
        if (min_blocks_per_helper > 0u && max_blocks_per_helper > 0u) {
            for (uint32_t h = 0u; h < n; ++h) {
                if (h == erased[0]) continue;
                uint64_t helper_phys = 0u;
                for (std::size_t b = 0u; b < io.source_count; ++b) {
                    if (io.sources[b].node == h) {
                        helper_phys += io.sources[b].len;
                    }
                }
                const uint64_t blks = helper_phys / 4096u;
                CHECK(blks >= min_blocks_per_helper && blks <= max_blocks_per_helper);
            }
        }
    }

    SimulatedReads reads = simulate_physical_reads(io, shards, shard_bytes);

    /* Compute exact stitched bytes needed when ranges are split. */
    std::size_t stitched_bytes = 0u;
    for (std::size_t s = 0u; s < io.exact_count; ++s) {
        std::size_t cnt = 0u;
        for (std::size_t m = 0u; m < io.map_count; ++m) {
            if (io.map[m].slot == s) ++cnt;
        }
        if (cnt > 1u) {
            stitched_bytes += static_cast<std::size_t>(io.exact[s].len);
        }
    }

    for (LynxCpuIsa isa : live_isas) {
        ClayEnginePlan eng{};
        CHECK(clay_engine_init(&cfg, isa, &eng) == LYNX_SUCCESS);
        const uint32_t ne = static_cast<uint32_t>(erased.size());
        std::vector<std::vector<uint8_t>> rec(ne, std::vector<uint8_t>(shard_bytes, 0xCCu));
        std::vector<uint8_t*> out_ptrs(ne);
        for (uint32_t i = 0u; i < ne; ++i) out_ptrs[i] = rec[i].data();

        const std::size_t cws_b = clay_engine_coalesced_repair_workspace_bytes(
            &eng, subpacket_bytes, ne, io.exact_count, stitched_bytes, false);
        std::vector<uint8_t> cws(cws_b);
        CHECK(clay_engine_repair_from_coalesced(
                  &eng, erased.data(), ne, &io,
                  reads.views.data(), reads.views.size(),
                  out_ptrs.data(), subpacket_bytes,
                  nullptr, nullptr, cws.data(), cws.size()) == LYNX_SUCCESS);
        for (uint32_t i = 0u; i < ne; ++i) {
            CHECK(rec[i] == shards[erased[i]]);
        }
    }
}

void suite_5_a2_coalescer(const std::vector<LynxCpuIsa>& live_isas) {
    std::printf("[Suite 5] Frozen A2 4 KiB-aligned coalescing & max_transfer split-stitching...\n");

    /* 10+4 & 16+4 SHARED16 SHARED_ROTATE at 64 KiB (exact 4 KiB subpackets) & 16 KiB (1 KiB subpackets -> real 4 KiB over-read coalescing!). */
    test_a2_roundtrip(LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 10u, 4u, 65536u,
                      {0u}, 0u, nullptr, live_isas, 0x501u, false, 4u, 16u);
    test_a2_roundtrip(LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 10u, 4u, 65536u,
                      {12u}, 0u, nullptr, live_isas, 0x502u, false, 4u, 16u);
    test_a2_roundtrip(LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 16u, 4u, 16384u,
                      {3u}, 0u, nullptr, live_isas, 0x503u, false, 1u, 4u);
    test_a2_roundtrip(LYNX_CLAY_SHARED16, LYNX_LAYOUT_LINEAR,        16u, 4u, 16384u,
                      {18u}, 0u, nullptr, live_isas, 0x504u, false, 4u, 4u);
    test_a2_roundtrip(LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 16u, 4u, 65536u,
                      {2u}, 0u, nullptr, live_isas, 0x505u, false, 4u, 16u);
    test_a2_roundtrip(LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 16u, 4u, 65536u,
                      {17u}, 0u, nullptr, live_isas, 0x506u, false, 4u, 16u);

    /* max_transfer splitting: force multi-piece split on single-node AND multi-node repairs! */
    lynx_io_limits_t split_lim{};
    split_lim.struct_size  = static_cast<uint32_t>(sizeof(split_lim));
    split_lim.policy       = LYNX_IO_MIN_BYTES;
    split_lim.sector_bytes = 4096u;
    split_lim.max_transfer = 8192u; /* Splits contiguous 16 KiB..64 KiB runs! */
    test_a2_roundtrip(LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 10u, 4u, 262144u,
                      {4u}, 0u, &split_lim, live_isas, 0x507u, true, 16u, 64u);
    test_a2_roundtrip(LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 16u, 4u, 65536u,
                      {1u, 7u, 18u}, 0u, &split_lim, live_isas, 0x508u, true, 0u, 0u);
    test_a2_roundtrip(LYNX_CLAY_SHARED16, LYNX_LAYOUT_LINEAR,        10u, 4u, 65536u,
                      {0u, 5u, 10u, 13u}, 0u, &split_lim, live_isas, 0x509u, true, 0u, 0u);

    /* LYNX_WHOLE_HELPERS | LYNX_EQUAL_PACKED flag roundtrip. */
    test_a2_roundtrip(LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 16u, 4u, 65536u,
                      {5u}, LYNX_WHOLE_HELPERS | LYNX_EQUAL_PACKED, nullptr, live_isas, 0x50Au, false, 16u, 16u);

    /* Unsorted reversed map[] + LYNX_ZERO known-zero piece stitching on a NONZERO patterned stripe! */
    {
        lynx_config_t cfg = make_cfg(LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 16u, 4u, 65536u);
        ClayEnginePlan eng{};
        REQUIRE(clay_engine_init(&cfg, LYNX_ISA_AUTO, &eng) == LYNX_SUCCESS);
        const std::size_t sb = 65536u;
        const std::size_t sub = 4096u;
        const uint32_t erased[1] = {3u};

        ClayRepairPlanRequest rreq{};
        rreq.erased_nodes    = erased;
        rreq.num_erased      = 1u;
        rreq.subpacket_bytes = sub;
        rreq.limits          = &split_lim;

        std::vector<uint8_t> pws(clay_engine_plan_repair_workspace_bytes(&eng, &split_lim, 1024u));
        lynx_internal::io::CoalesceOutputs io{};
        REQUIRE(clay_engine_plan_repair(&eng, &rreq, pws.data(), pws.size(), &io) == LYNX_STORAGE_TOO_SMALL);
        std::vector<lynx_range_t>  ex_buf(io.exact_count);
        std::vector<lynx_source_t> src_buf(io.source_count);
        std::vector<lynx_piece_t>  map_buf(io.map_count);
        io.exact = ex_buf.data(); io.exact_cap = ex_buf.size();
        io.sources = src_buf.data(); io.sources_cap = src_buf.size();
        io.map = map_buf.data(); io.map_cap = map_buf.size();
        REQUIRE(clay_engine_plan_repair(&eng, &rreq, pws.data(), pws.size(), &io) == LYNX_SUCCESS);

        /* Pick a required data-node exact range `s0`, zero ONLY that range in a random nonzero stripe. */
        std::size_t s0 = SIZE_MAX;
        for (std::size_t s = 0u; s < io.exact_count; ++s) {
            if (io.exact[s].node < 16u) {
                s0 = s;
                break;
            }
        }
        REQUIRE(s0 != SIZE_MAX);

        XorShift64 rng(UINT64_C(0x50B0BEEF));
        std::vector<std::vector<uint8_t>> shards(20u, std::vector<uint8_t>(sb));
        std::vector<const uint8_t*> d_ptrs(16u);
        std::vector<uint8_t*> p_ptrs(4u);
        for (uint32_t i = 0u; i < 16u; ++i) {
            rng.fill(shards[i].data(), sb);
            d_ptrs[i] = shards[i].data();
        }
        std::memset(
            shards[io.exact[s0].node].data() + static_cast<std::size_t>(io.exact[s0].off),
            0,
            static_cast<std::size_t>(io.exact[s0].len));
        for (uint32_t p = 0u; p < 4u; ++p) p_ptrs[p] = shards[16u + p].data();
        {
            std::vector<uint8_t> ews(clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_ENCODE, 0u));
            REQUIRE(clay_engine_encode(&eng, d_ptrs.data(), p_ptrs.data(), sub, ews.data(), ews.size()) == LYNX_SUCCESS);
        }
        bool target_nonzero = false;
        for (uint8_t b : shards[3]) {
            if (b != 0u) { target_nonzero = true; break; }
        }
        REQUIRE(target_nonzero);

        SimulatedReads reads = simulate_physical_reads(io, shards, sb);

        /* Poison any source buffer referenced ONLY by s0, switch s0 pieces to LYNX_ZERO, and reverse map[]! */
        std::vector<uint32_t> other_refs(io.source_count, 0u);
        for (const auto& mp : map_buf) {
            if (mp.slot != s0 && mp.buffer < io.source_count) {
                ++other_refs[mp.buffer];
            }
        }
        for (auto& mp : map_buf) {
            if (mp.slot == s0) {
                if (mp.buffer < io.source_count && other_refs[mp.buffer] == 0u) {
                    std::fill(reads.storage[mp.buffer].begin(), reads.storage[mp.buffer].end(), 0xEEu);
                }
                mp.buffer = LYNX_ZERO;
            }
        }
        std::reverse(map_buf.begin(), map_buf.end());

        std::vector<uint8_t> rec(sb, 0xFFu);
        uint8_t* out_p[1] = { rec.data() };
        std::vector<uint8_t> cws(clay_engine_coalesced_repair_workspace_bytes(
            &eng, sub, 1u, io.exact_count, static_cast<std::size_t>(io.stats.logical_bytes), false));
        CHECK(clay_engine_repair_from_coalesced(
                  &eng, erased, 1u, &io,
                  reads.views.data(), reads.views.size(),
                  out_p, sub, nullptr, nullptr, cws.data(), cws.size()) == LYNX_SUCCESS);
        CHECK(rec == shards[3]);
    }
}

/* ========================================================================== */
/* Suite 6: Frozen A3 Integrity ("LYNX-LEAF-V1\0" & "LYNX-STRIPE-V1\0" VTC)   */
/* ========================================================================== */

void test_a3_leaf_vtc(
    LynxProfile profile,
    LynxLayout  layout,
    uint32_t    k,
    uint32_t    r,
    uint64_t    bound_shard_bytes,
    const std::vector<uint32_t>& erased_unsorted,
    uint64_t    seed) {
    lynx_config_t cfg = make_cfg(profile, layout, k, r, bound_shard_bytes);
    ClayEnginePlan eng{};
    REQUIRE(clay_engine_init(&cfg, LYNX_ISA_AUTO, &eng) == LYNX_SUCCESS);
    const uint32_t n = eng.base.geom.n_real;
    const std::size_t sub = static_cast<std::size_t>(eng.base.geom.subpacket_bytes);
    const std::size_t sb  = static_cast<std::size_t>(bound_shard_bytes);
    const uint32_t ne = static_cast<uint32_t>(erased_unsorted.size());

    XorShift64 rng(seed);
    std::vector<std::vector<uint8_t>> shards(n, std::vector<uint8_t>(sb));
    std::vector<const uint8_t*> d_ptrs(k);
    std::vector<uint8_t*> p_ptrs(r);
    for (uint32_t i = 0u; i < k; ++i) { rng.fill(shards[i].data(), sb); d_ptrs[i] = shards[i].data(); }
    for (uint32_t p = 0u; p < r; ++p) p_ptrs[p] = shards[k + p].data();
    {
        std::vector<uint8_t> ews(clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_ENCODE, 0u));
        REQUIRE(clay_engine_encode(&eng, d_ptrs.data(), p_ptrs.data(), sub, ews.data(), ews.size()) == LYNX_SUCCESS);
    }

    lynx_io_limits_t lim{};
    lim.struct_size  = static_cast<uint32_t>(sizeof(lim));
    lim.policy       = LYNX_IO_MIN_BYTES;
    lim.sector_bytes = 4096u;
    lim.max_transfer = 8192u;

    ClayRepairPlanRequest rreq{};
    rreq.erased_nodes    = erased_unsorted.data();
    rreq.num_erased      = ne;
    rreq.subpacket_bytes = sub;
    rreq.limits          = &lim;

    std::vector<uint8_t> pws(clay_engine_plan_repair_workspace_bytes(&eng, &lim, 2048u));
    lynx_internal::io::CoalesceOutputs io{};
    REQUIRE(clay_engine_plan_repair(&eng, &rreq, pws.data(), pws.size(), &io) == LYNX_STORAGE_TOO_SMALL);
    std::vector<lynx_range_t>  ex_buf(io.exact_count);
    std::vector<lynx_source_t> src_buf(io.source_count);
    std::vector<lynx_piece_t>  map_buf(io.map_count);
    io.exact = ex_buf.data(); io.exact_cap = ex_buf.size();
    io.sources = src_buf.data(); io.sources_cap = src_buf.size();
    io.map = map_buf.data(); io.map_cap = map_buf.size();
    REQUIRE(clay_engine_plan_repair(&eng, &rreq, pws.data(), pws.size(), &io) == LYNX_SUCCESS);

    SimulatedReads reads = simulate_physical_reads(io, shards, sb);

    /* Compute valid LYNX-LEAF-V1 helper leaf digests for io.exact[]. */
    const uint64_t stripe_id = UINT64_C(0xCAFEBABE12345678);
    const uint64_t gen       = 42u;
    std::vector<lynx_leaf_t> h_leaves(io.exact_count);
    for (std::size_t s = 0u; s < io.exact_count; ++s) {
        h_leaves[s].generation = gen;
        const uint8_t* ptr = shards[io.exact[s].node].data() + static_cast<std::size_t>(io.exact[s].off);
        REQUIRE(lynx_internal::integrity::compute_leaf_digest(
                    eng.wire_hash, stripe_id, gen, io.exact[s],
                    ptr, static_cast<std::size_t>(io.exact[s].len),
                    &h_leaves[s].digest) == LYNX_SUCCESS);
    }
    lynx_integrity_t helper_auth{};
    helper_auth.struct_size = static_cast<uint32_t>(sizeof(helper_auth));
    helper_auth.scheme      = LYNX_LEAF_SHA256;
    helper_auth.stripe_id   = stripe_id;
    helper_auth.generation  = gen;
    helper_auth.leaves      = h_leaves.data();
    helper_auth.leaf_count  = h_leaves.size();

    /* Compute valid LYNX-LEAF-V1 target leaf digests in canonical ascending node order! */
    std::vector<uint32_t> sorted_er = erased_unsorted;
    std::sort(sorted_er.begin(), sorted_er.end());
    std::vector<lynx_leaf_t> t_leaves(ne);
    for (uint32_t i = 0u; i < ne; ++i) {
        t_leaves[i].generation = gen;
        lynx_range_t tr{ sorted_er[i], LYNX_STORED, 0u, sb };
        REQUIRE(lynx_internal::integrity::compute_leaf_digest(
                    eng.wire_hash, stripe_id, gen, tr,
                    shards[sorted_er[i]].data(), sb,
                    &t_leaves[i].digest) == LYNX_SUCCESS);
    }
    lynx_integrity_t target_auth{};
    target_auth.struct_size = static_cast<uint32_t>(sizeof(target_auth));
    target_auth.scheme      = LYNX_LEAF_SHA256;
    target_auth.stripe_id   = stripe_id;
    target_auth.generation  = gen;
    target_auth.leaves      = t_leaves.data();
    target_auth.leaf_count  = t_leaves.size();

    std::size_t stitch_bytes = static_cast<std::size_t>(io.stats.logical_bytes);
    std::vector<uint8_t> cws(clay_engine_coalesced_repair_workspace_bytes(
        &eng, sub, ne, io.exact_count, stitch_bytes, true));

    /* 1. Clean helper_auth + target_auth -> LYNX_SUCCESS and exact output. */
    {
        std::vector<std::vector<uint8_t>> rec(ne, std::vector<uint8_t>(sb, 0xCCu));
        std::vector<uint8_t*> out_p(ne);
        for (uint32_t i = 0u; i < ne; ++i) out_p[i] = rec[i].data();
        CHECK(clay_engine_repair_from_coalesced(
                  &eng, erased_unsorted.data(), ne, &io,
                  reads.views.data(), reads.views.size(),
                  out_p.data(), sub,
                  &helper_auth, &target_auth, cws.data(), cws.size()) == LYNX_SUCCESS);
        for (uint32_t i = 0u; i < ne; ++i) CHECK(rec[i] == shards[erased_unsorted[i]]);
    }

    /* 2. 1-bit flip in a surviving data helper -> isolated helper_auth AND isolated target_auth both catch it (0 mutation!). */
    std::size_t flip_piece = SIZE_MAX;
    for (std::size_t m = 0u; m < io.map_count; ++m) {
        if (io.map[m].buffer != LYNX_ZERO && io.exact[io.map[m].slot].node < k) {
            flip_piece = m;
            break;
        }
    }
    REQUIRE(flip_piece != SIZE_MAX);
    const std::size_t flip_buf = io.map[flip_piece].buffer;
    const std::size_t flip_off = static_cast<std::size_t>(io.map[flip_piece].buffer_off);
    REQUIRE(flip_buf < reads.storage.size() && flip_off < reads.storage[flip_buf].size());
    reads.storage[flip_buf][flip_off] ^= 0x01u;
    {
        std::vector<std::vector<uint8_t>> canary(ne, std::vector<uint8_t>(sb, 0x77u));
        std::vector<std::vector<uint8_t>> snap = canary;
        std::vector<uint8_t*> out_p(ne);
        for (uint32_t i = 0u; i < ne; ++i) out_p[i] = canary[i].data();

        /* 2a. Isolated helper_auth ONLY (target_auth == nullptr) -> LYNX_INTEGRITY_FAILURE, 0 bytes mutated! */
        CHECK(clay_engine_repair_from_coalesced(
                  &eng, erased_unsorted.data(), ne, &io,
                  reads.views.data(), reads.views.size(),
                  out_p.data(), sub,
                  &helper_auth, nullptr, cws.data(), cws.size()) == LYNX_INTEGRITY_FAILURE);
        CHECK(canary == snap);

        /* 2b. Isolated target_auth ONLY (helper_auth == nullptr) -> LYNX_INTEGRITY_FAILURE, 0 bytes mutated! */
        CHECK(clay_engine_repair_from_coalesced(
                  &eng, erased_unsorted.data(), ne, &io,
                  reads.views.data(), reads.views.size(),
                  out_p.data(), sub,
                  nullptr, &target_auth, cws.data(), cws.size()) == LYNX_INTEGRITY_FAILURE);
        CHECK(canary == snap);

        /* 2c. Combined helper_auth + target_auth -> LYNX_INTEGRITY_FAILURE, 0 bytes mutated! */
        CHECK(clay_engine_repair_from_coalesced(
                  &eng, erased_unsorted.data(), ne, &io,
                  reads.views.data(), reads.views.size(),
                  out_p.data(), sub,
                  &helper_auth, &target_auth, cws.data(), cws.size()) == LYNX_INTEGRITY_FAILURE);
        CHECK(canary == snap);
    }
    reads.storage[flip_buf][flip_off] ^= 0x01u;

    /* 3. Future leaf generation (> auth.generation) WITH valid digest for gen+1 -> proves generation enforcement! */
    {
        const lynx_leaf_t saved_leaf0 = h_leaves[0];
        h_leaves[0].generation = gen + 1u;
        const uint8_t* ptr0 = shards[io.exact[0].node].data() + static_cast<std::size_t>(io.exact[0].off);
        REQUIRE(lynx_internal::integrity::compute_leaf_digest(
                    eng.wire_hash, stripe_id, gen + 1u, io.exact[0],
                    ptr0, static_cast<std::size_t>(io.exact[0].len),
                    &h_leaves[0].digest) == LYNX_SUCCESS);

        std::vector<std::vector<uint8_t>> canary(ne, std::vector<uint8_t>(sb, 0x88u));
        std::vector<std::vector<uint8_t>> snap = canary;
        std::vector<uint8_t*> out_p(ne);
        for (uint32_t i = 0u; i < ne; ++i) out_p[i] = canary[i].data();
        CHECK(clay_engine_repair_from_coalesced(
                  &eng, erased_unsorted.data(), ne, &io,
                  reads.views.data(), reads.views.size(),
                  out_p.data(), sub,
                  &helper_auth, nullptr, cws.data(), cws.size()) == LYNX_INTEGRITY_FAILURE);
        CHECK(canary == snap);
        h_leaves[0] = saved_leaf0;
    }

    /* 4. Multi-target all-or-nothing VTC atomicity: corrupt ONLY the final target leaf -> 0 bytes mutated in earlier targets! */
    if (ne >= 2u) {
        t_leaves[ne - 1u].digest.bytes[0] ^= 0x01u;
        std::vector<std::vector<uint8_t>> canary(ne, std::vector<uint8_t>(sb, 0x6Du));
        std::vector<std::vector<uint8_t>> snap = canary;
        std::vector<uint8_t*> out_p(ne);
        for (uint32_t i = 0u; i < ne; ++i) out_p[i] = canary[i].data();
        CHECK(clay_engine_repair_from_coalesced(
                  &eng, erased_unsorted.data(), ne, &io,
                  reads.views.data(), reads.views.size(),
                  out_p.data(), sub,
                  nullptr, &target_auth, cws.data(), cws.size()) == LYNX_INTEGRITY_FAILURE);
        CHECK(canary == snap);
        t_leaves[ne - 1u].digest.bytes[0] ^= 0x01u;
    }

    /* 5. Wrong scheme on helper_auth -> LYNX_AUTH_REQUIRED, 0 bytes mutated! */
    helper_auth.scheme = LYNX_STRIPE_SHA256;
    {
        std::vector<std::vector<uint8_t>> canary(ne, std::vector<uint8_t>(sb, 0x99u));
        std::vector<std::vector<uint8_t>> snap = canary;
        std::vector<uint8_t*> out_p(ne);
        for (uint32_t i = 0u; i < ne; ++i) out_p[i] = canary[i].data();
        CHECK(clay_engine_repair_from_coalesced(
                  &eng, erased_unsorted.data(), ne, &io,
                  reads.views.data(), reads.views.size(),
                  out_p.data(), sub,
                  &helper_auth, nullptr, cws.data(), cws.size()) == LYNX_AUTH_REQUIRED);
        CHECK(canary == snap);
    }
}

void test_a3_stripe_vtc(
    LynxProfile profile,
    LynxLayout  layout,
    uint32_t    k,
    uint32_t    r,
    uint64_t    bound_shard_bytes,
    const std::vector<LynxCpuIsa>& live_isas,
    uint64_t    seed) {
    lynx_config_t cfg = make_cfg(profile, layout, k, r, bound_shard_bytes);
    ClayEnginePlan eng_auto{};
    REQUIRE(clay_engine_init(&cfg, LYNX_ISA_AUTO, &eng_auto) == LYNX_SUCCESS);

    const uint32_t n = eng_auto.base.geom.n_real;
    const std::size_t sub = static_cast<std::size_t>(eng_auto.base.geom.subpacket_bytes);
    const std::size_t sb  = static_cast<std::size_t>(bound_shard_bytes);

    XorShift64 rng(seed);
    std::vector<std::vector<uint8_t>> clean_shards(n, std::vector<uint8_t>(sb));
    std::vector<const uint8_t*> d_ptrs(k);
    std::vector<uint8_t*> p_ptrs(r);
    for (uint32_t i = 0u; i < k; ++i) { rng.fill(clean_shards[i].data(), sb); d_ptrs[i] = clean_shards[i].data(); }
    for (uint32_t p = 0u; p < r; ++p) p_ptrs[p] = clean_shards[k + p].data();
    {
        std::vector<uint8_t> ews(clay_engine_workspace_bytes(&eng_auto, CLAY_ENGINE_OP_ENCODE, 0u));
        REQUIRE(clay_engine_encode(&eng_auto, d_ptrs.data(), p_ptrs.data(), sub, ews.data(), ews.size()) == LYNX_SUCCESS);
    }

    /* Compute valid "LYNX-STRIPE-V1\0" SHA-256 auth record. */
    std::vector<lynx_ro_t> data_ro(k);
    for (uint32_t i = 0u; i < k; ++i) {
        data_ro[i].data  = clean_shards[i].data();
        data_ro[i].bytes = sb;
    }
    lynx_integrity_t stripe_auth{};
    stripe_auth.struct_size = static_cast<uint32_t>(sizeof(stripe_auth));
    stripe_auth.scheme      = LYNX_STRIPE_SHA256;
    stripe_auth.stripe_id   = UINT64_C(0x1122334455667788);
    stripe_auth.generation  = 7u;
    REQUIRE(lynx_internal::integrity::compute_stripe_digest(
                eng_auto.wire_hash, stripe_auth.stripe_id, stripe_auth.generation,
                data_ro.data(), k, sb, &stripe_auth.expected_digest) == LYNX_SUCCESS);

    /* Verify clean stripe across ALL live ISAs (with and without auth). */
    std::vector<const uint8_t*> all_ro(n);
    for (uint32_t i = 0u; i < n; ++i) all_ro[i] = clean_shards[i].data();
    for (LynxCpuIsa isa : live_isas) {
        ClayEnginePlan eng{};
        REQUIRE(clay_engine_init(&cfg, isa, &eng) == LYNX_SUCCESS);
        std::vector<uint8_t> vws(clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_VERIFY, 0u));
        CHECK(clay_engine_verify_stripe(&eng, all_ro.data(), sub, nullptr, vws.data(), vws.size()) == LYNX_SUCCESS);
        CHECK(clay_engine_verify_stripe(&eng, all_ro.data(), sub, &stripe_auth, vws.data(), vws.size()) == LYNX_SUCCESS);
    }

    /* Mandatory digest check even when syndrome == 0! */
    {
        lynx_integrity_t bad_auth = stripe_auth;
        bad_auth.expected_digest.bytes[31] ^= 0x01u;
        std::vector<uint8_t> vws(clay_engine_workspace_bytes(&eng_auto, CLAY_ENGINE_OP_VERIFY, 0u));
        CHECK(clay_engine_verify_stripe(&eng_auto, all_ro.data(), sub, &bad_auth, vws.data(), vws.size()) == LYNX_INTEGRITY_FAILURE);
    }

    /* 1-bit flip in clean shard -> verify_stripe detects LYNX_DATA_CORRUPTED. */
    {
        std::vector<std::vector<uint8_t>> bad = clean_shards;
        bad[0][sb / 2u] ^= 0x80u;
        std::vector<const uint8_t*> bad_ro(n);
        for (uint32_t i = 0u; i < n; ++i) bad_ro[i] = bad[i].data();
        std::vector<uint8_t> vws(clay_engine_workspace_bytes(&eng_auto, CLAY_ENGINE_OP_VERIFY, 0u));
        CHECK(clay_engine_verify_stripe(&eng_auto, bad_ro.data(), sub, &stripe_auth, vws.data(), vws.size()) == LYNX_DATA_CORRUPTED);
    }

    /* Pre-read auth gate BEFORE reading caller_shards! */
    {
        lynx_integrity_t leaf_wrong{};
        leaf_wrong.struct_size = static_cast<uint32_t>(sizeof(leaf_wrong));
        leaf_wrong.scheme      = LYNX_LEAF_SHA256;
        lynx_integrity_t bad_abi{};
        bad_abi.struct_size    = 8u;
        bad_abi.scheme         = LYNX_STRIPE_SHA256;
        CHECK(clay_engine_decode_vtc(&eng_auto, LYNX_EC_AUTH_MK,   nullptr,     nullptr, 0u, nullptr, sub, nullptr, 0u) == LYNX_AUTH_REQUIRED);
        CHECK(clay_engine_decode_vtc(&eng_auto, LYNX_EC_AUTH_PMDS, nullptr,     nullptr, 0u, nullptr, sub, nullptr, 0u) == LYNX_AUTH_REQUIRED);
        CHECK(clay_engine_decode_vtc(&eng_auto, LYNX_EC_AUTH_MK,   &leaf_wrong, nullptr, 0u, nullptr, sub, nullptr, 0u) == LYNX_AUTH_REQUIRED);
        CHECK(clay_engine_decode_vtc(&eng_auto, LYNX_EC_AUTH_PMDS, &leaf_wrong, nullptr, 0u, nullptr, sub, nullptr, 0u) == LYNX_AUTH_REQUIRED);
        CHECK(clay_engine_decode_vtc(&eng_auto, LYNX_EC_AUTH_PMDS, &bad_abi,    nullptr, 0u, nullptr, sub, nullptr, 0u) == LYNX_ABI_MISMATCH);
    }

    /* Clay 100 / SHARED16 101 do not advertise CAP_AUTH_MK/PMDS: valid stripe auth under AUTH_MK/AUTH_PMDS -> LYNX_UNSUPPORTED (0 mutation!). */
    {
        const uint32_t er1[1] = {2u};
        std::vector<uint8_t> dws(clay_engine_decode_vtc_workspace_bytes(&eng_auto, sub, 1u));
        const LynxEcMode unsup_modes[2] = { LYNX_EC_AUTH_MK, LYNX_EC_AUTH_PMDS };
        for (LynxEcMode mode : unsup_modes) {
            std::vector<std::vector<uint8_t>> work = clean_shards;
            std::fill(work[2].begin(), work[2].end(), 0xEEu);
            std::vector<std::vector<uint8_t>> snap = work;
            std::vector<lynx_rw_t> rw(n);
            for (uint32_t i = 0u; i < n; ++i) { rw[i].data = work[i].data(); rw[i].bytes = sb; }
            CHECK(clay_engine_decode_vtc(
                      &eng_auto, mode, &stripe_auth,
                      er1, 1u, rw.data(), sub, dws.data(), dws.size()) == LYNX_UNSUPPORTED);
            CHECK(work == snap);
        }
    }

    /* Clean decode_vtc for 0, 1, and R erasures under LYNX_EC_BOUNDED_DISTANCE with stripe_auth. */
    const std::vector<std::vector<uint32_t>> er_cases = {
        {}, {2u}, {0u, 5u, k, k + r - 1u}
    };
    for (const auto& er : er_cases) {
        const uint32_t ne = static_cast<uint32_t>(er.size());
        std::vector<uint8_t> dws(clay_engine_decode_vtc_workspace_bytes(&eng_auto, sub, ne));
        std::vector<std::vector<uint8_t>> work = clean_shards;
        for (uint32_t e : er) std::fill(work[e].begin(), work[e].end(), 0xEEu);
        std::vector<lynx_rw_t> rw(n);
        for (uint32_t i = 0u; i < n; ++i) { rw[i].data = work[i].data(); rw[i].bytes = sb; }
        CHECK(clay_engine_decode_vtc(
                  &eng_auto, LYNX_EC_BOUNDED_DISTANCE, &stripe_auth,
                  er.empty() ? nullptr : er.data(), ne,
                  rw.data(), sub, dws.data(), dws.size()) == LYNX_SUCCESS);
        for (uint32_t i = 0u; i < n; ++i) CHECK(work[i] == clean_shards[i]);
    }

    /* 1-bit flip in surviving shard during 1-node decode (< R): parity replay fails -> 0 bytes mutated! */
    {
        const uint32_t er[1] = {1u};
        std::vector<std::vector<uint8_t>> work = clean_shards;
        std::fill(work[1].begin(), work[1].end(), 0x42u);
        work[3][13u] ^= 0x04u; /* Silent 1-bit corruption in surviving shard 3 */
        std::vector<std::vector<uint8_t>> snap = work;
        std::vector<lynx_rw_t> rw(n);
        for (uint32_t i = 0u; i < n; ++i) { rw[i].data = work[i].data(); rw[i].bytes = sb; }
        std::vector<uint8_t> dws(clay_engine_decode_vtc_workspace_bytes(&eng_auto, sub, 1u));
        CHECK(clay_engine_decode_vtc(
                  &eng_auto, LYNX_EC_BOUNDED_DISTANCE, &stripe_auth,
                  er, 1u, rw.data(), sub, dws.data(), dws.size()) == LYNX_DATA_CORRUPTED);
        CHECK(work == snap); /* Literal 0 caller bytes mutated! */
    }

    /* 1-bit flip in surviving shard during R-node decode (== R, parity holds on mis-decode!):
     * "LYNX-STRIPE-V1\0" VTC MUST catch it -> LYNX_INTEGRITY_FAILURE, 0 bytes mutated! */
    {
        const uint32_t er[4] = {0u, 4u, k, k + 2u};
        std::vector<std::vector<uint8_t>> work = clean_shards;
        for (uint32_t i = 0u; i < r; ++i) std::fill(work[er[i]].begin(), work[er[i]].end(), 0x55u);
        work[2][7u] ^= 0x02u; /* Silent 1-bit flip in surviving data shard 2 */
        std::vector<std::vector<uint8_t>> snap = work;
        std::vector<lynx_rw_t> rw(n);
        for (uint32_t i = 0u; i < n; ++i) { rw[i].data = work[i].data(); rw[i].bytes = sb; }
        std::vector<uint8_t> dws(clay_engine_decode_vtc_workspace_bytes(&eng_auto, sub, r));
        CHECK(clay_engine_decode_vtc(
                  &eng_auto, LYNX_EC_BOUNDED_DISTANCE, &stripe_auth,
                  er, r, rw.data(), sub, dws.data(), dws.size()) == LYNX_INTEGRITY_FAILURE);
        CHECK(work == snap); /* Literal 0 caller bytes mutated! */
    }

    /* Zero erasures + clean parity (syndrome == 0) + wrong digest -> LYNX_INTEGRITY_FAILURE, 0 mutation! */
    {
        lynx_integrity_t bad_auth = stripe_auth;
        bad_auth.expected_digest.bytes[0] ^= 0x01u;
        std::vector<std::vector<uint8_t>> work = clean_shards;
        std::vector<std::vector<uint8_t>> snap = work;
        std::vector<lynx_rw_t> rw(n);
        for (uint32_t i = 0u; i < n; ++i) { rw[i].data = work[i].data(); rw[i].bytes = sb; }
        std::vector<uint8_t> dws(clay_engine_decode_vtc_workspace_bytes(&eng_auto, sub, 0u));
        CHECK(clay_engine_decode_vtc(
                  &eng_auto, LYNX_EC_BOUNDED_DISTANCE, &bad_auth,
                  nullptr, 0u, rw.data(), sub, dws.data(), dws.size()) == LYNX_INTEGRITY_FAILURE);
        CHECK(work == snap);
    }
}

void suite_6_a3_vtc(const std::vector<LynxCpuIsa>& live_isas) {
    std::printf("[Suite 6] Frozen A3 LYNX-LEAF-V1 & LYNX-STRIPE-V1 VTC (0 mutation on 1-bit flip)...\n");

    /* Leaf VTC on Clay 100 (1-node + 2-node unsorted) and SHARED16 (1-node + 3-node unsorted). */
    test_a3_leaf_vtc(LYNX_CLAY_SHARED16,         LYNX_LAYOUT_LINEAR,         10u, 4u,  65536u, {2u}, 0x601u);
    test_a3_leaf_vtc(LYNX_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE,  10u, 4u,  65536u, {11u, 1u}, 0x602u);
    test_a3_leaf_vtc(LYNX_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE,  16u, 4u,  65536u, {4u}, 0x603u);
    test_a3_leaf_vtc(LYNX_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE,  16u, 4u,  65536u, {18u, 7u, 0u}, 0x604u);

    /* Full-stripe VTC on Clay 100 and SHARED16. */
    test_a3_stripe_vtc(LYNX_CLAY_SHARED16,         LYNX_LAYOUT_LINEAR,         10u, 4u,  65536u, live_isas, 0x605u);
    test_a3_stripe_vtc(LYNX_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE,  16u, 4u,  65536u, live_isas, 0x606u);
}

/* ========================================================================== */
/* Suite 7: Odd-Aligned Workspaces, Overlap/ABI/Slice/Capacity Error Hygiene  */
/* ========================================================================== */

void suite_7_adversarial_and_alignment(const std::vector<LynxCpuIsa>& live_isas) {
    std::printf("[Suite 7] Odd-aligned workspaces (ws+1), ABI/ISA/overlap/slice/capacity & R2 P0/P1 guards...\n");

    lynx_config_t cfg = make_cfg(LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 10u, 4u, 65536u);
    ClayEnginePlan eng{};
    REQUIRE(clay_engine_init(&cfg, LYNX_ISA_AUTO, &eng) == LYNX_SUCCESS);

    /* Bad struct_size -> LYNX_ABI_MISMATCH; unsupported ISA -> LYNX_PLATFORM_UNSUPPORTED; bad ISA -> LYNX_INVALID_ARGUMENT. */
    {
        lynx_config_t bad_cfg = cfg;
        bad_cfg.struct_size = 4u;
        ClayEnginePlan tmp{};
        CHECK(clay_engine_init(&bad_cfg, LYNX_ISA_AUTO, &tmp) == LYNX_ABI_MISMATCH);
        CHECK(clay_engine_init(&cfg, 99u, &tmp) == LYNX_INVALID_ARGUMENT);
#if defined(__x86_64__) || defined(_M_X64)
        CHECK(clay_engine_init(&cfg, LYNX_ISA_NEON, &tmp) == LYNX_PLATFORM_UNSUPPORTED);
#endif
    }

    const uint32_t n = eng.base.geom.n_real;
    const uint32_t k = eng.base.geom.k;
    const uint32_t r = eng.base.geom.r;
    const std::size_t sb  = 65536u;
    const std::size_t sub = 4096u;

    XorShift64 rng(UINT64_C(0x7777));
    std::vector<std::vector<uint8_t>> shards(n, std::vector<uint8_t>(sb));
    std::vector<const uint8_t*> d_ptrs(k);
    std::vector<uint8_t*> p_ptrs(r);
    for (uint32_t i = 0u; i < k; ++i) { rng.fill(shards[i].data(), sb); d_ptrs[i] = shards[i].data(); }
    for (uint32_t p = 0u; p < r; ++p) p_ptrs[p] = shards[k + p].data();

    /* Odd-aligned workspace (+1 byte offset!) across EVERY engine entry point under ASan+UBSan! */
    {
        const std::size_t enc_b = clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_ENCODE, 0u);
        std::vector<uint8_t> odd_ws(enc_b + 17u);
        CHECK(clay_engine_encode(&eng, d_ptrs.data(), p_ptrs.data(), sub, odd_ws.data() + 1u, enc_b) == LYNX_SUCCESS);

        /* Workspace too small -> LYNX_WORKSPACE_TOO_SMALL with 0 parity mutation. */
        std::vector<uint8_t> p0_snap = shards[k];
        CHECK(clay_engine_encode(&eng, d_ptrs.data(), p_ptrs.data(), sub, odd_ws.data() + 1u, enc_b - 1u) == LYNX_WORKSPACE_TOO_SMALL);
        CHECK(shards[k] == p0_snap);

        /* Overlap: parity[0]==data[0], parity[1]==parity[0], and genuine in-bounds parity[0]/workspace overlap -> LYNX_OVERLAP. */
        uint8_t* alias_dp[4] = { shards[0].data(), shards[k + 1].data(), shards[k + 2].data(), shards[k + 3].data() };
        CHECK(clay_engine_encode(&eng, d_ptrs.data(), alias_dp, sub, odd_ws.data() + 1u, enc_b) == LYNX_OVERLAP);
        uint8_t* bad_p[4] = { shards[k].data(), shards[k].data(), shards[k + 2].data(), shards[k + 3].data() };
        CHECK(clay_engine_encode(&eng, d_ptrs.data(), bad_p, sub, odd_ws.data() + 1u, enc_b) == LYNX_OVERLAP);

        std::vector<uint8_t> ov_buf(enc_b + sb, 0x33u);
        std::vector<uint8_t> ov_snap = ov_buf;
        uint8_t* ov_p[4] = { ov_buf.data(), shards[k + 1].data(), shards[k + 2].data(), shards[k + 3].data() };
        CHECK(clay_engine_encode(&eng, d_ptrs.data(), ov_p, sub, ov_buf.data() + 128u, enc_b) == LYNX_OVERLAP);
        CHECK(ov_buf == ov_snap);
    }

    /* [P0-7] Malformed ClayEnginePlan guards -> LYNX_NOT_INITIALIZED & workspace_bytes == 0u! */
    {
        const std::size_t enc_b = clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_ENCODE, 0u);
        std::vector<uint8_t> ws(enc_b);

        ClayEnginePlan bad = eng;
        bad.base.dim_stride[0] = 0u;
        CHECK(clay_engine_workspace_bytes(&bad, CLAY_ENGINE_OP_ENCODE, 0u) == 0u);
        CHECK(clay_engine_encode(&bad, d_ptrs.data(), p_ptrs.data(), sub, ws.data(), ws.size()) == LYNX_NOT_INITIALIZED);

        bad = eng;
        bad.base.geom.n_real = kClayMaxMotherN + 1u;
        CHECK(clay_engine_workspace_bytes(&bad, CLAY_ENGINE_OP_ENCODE, 0u) == 0u);
        CHECK(clay_engine_encode(&bad, d_ptrs.data(), p_ptrs.data(), sub, ws.data(), ws.size()) == LYNX_NOT_INITIALIZED);

        bad = eng;
        bad.strip_bytes = 0u;
        CHECK(clay_engine_workspace_bytes(&bad, CLAY_ENGINE_OP_ENCODE, 0u) == 0u);
        CHECK(clay_engine_encode(&bad, d_ptrs.data(), p_ptrs.data(), sub, ws.data(), ws.size()) == LYNX_NOT_INITIALIZED);

        bad = eng;
        bad.kt = nullptr;
        CHECK(clay_engine_workspace_bytes(&bad, CLAY_ENGINE_OP_ENCODE, 0u) == 0u);
        CHECK(clay_engine_encode(&bad, d_ptrs.data(), p_ptrs.data(), sub, ws.data(), ws.size()) == LYNX_NOT_INITIALIZED);

        if (live_isas.size() > 1u) {
            LynxCpuIsa other = (live_isas[0] == eng.isa) ? live_isas[1] : live_isas[0];
            bad = eng;
            bad.kt = lynx_internal::kernel_table_for_isa(other);
            CHECK(clay_engine_encode(&bad, d_ptrs.data(), p_ptrs.data(), sub, ws.data(), ws.size()) == LYNX_NOT_INITIALIZED);
        }

        /* [B1-R2-P1-1] Non-canonical dim_stride / alpha / coupling_c / t must fail LYNX_NOT_INITIALIZED (zero OOB!). */
        bad = eng;
        bad.base.dim_stride[eng.base.geom.t - 1u] = 3u;
        CHECK(clay_engine_workspace_bytes(&bad, CLAY_ENGINE_OP_ENCODE, 0u) == 0u);
        CHECK(clay_engine_encode(&bad, d_ptrs.data(), p_ptrs.data(), sub, ws.data(), ws.size()) == LYNX_NOT_INITIALIZED);

        bad = eng;
        bad.base.geom.coupling_c = kClayStandardC; /* Wrong c for SHARED16 */
        CHECK(clay_engine_workspace_bytes(&bad, CLAY_ENGINE_OP_ENCODE, 0u) == 0u);
        CHECK(clay_engine_encode(&bad, d_ptrs.data(), p_ptrs.data(), sub, ws.data(), ws.size()) == LYNX_NOT_INITIALIZED);

        ClayEnginePlan forged100 = eng;
        forged100.base.geom.profile = LYNX_PROFILE_CLAY_STANDARD;
        CHECK(clay_engine_workspace_bytes(&forged100, CLAY_ENGINE_OP_ENCODE, 0u) == 0u);
    }

    /* Odd-aligned plan_repair + repair_single + repair_from_coalesced + decode + verify + decode_vtc + R2 regressions. */
    {
        const uint32_t er1[1] = {2u};
        ClayRepairPlanRequest rreq{};
        rreq.erased_nodes    = er1;
        rreq.num_erased      = 1u;
        rreq.subpacket_bytes = sub;

        const std::size_t plan_b = clay_engine_plan_repair_workspace_bytes(&eng, nullptr, 0u);
        std::vector<uint8_t> pws(plan_b + 17u);
        lynx_internal::io::CoalesceOutputs io{};
        REQUIRE(clay_engine_plan_repair(&eng, &rreq, pws.data() + 1u, plan_b, &io) == LYNX_STORAGE_TOO_SMALL);
        std::vector<lynx_range_t>  ex(io.exact_count);
        std::vector<lynx_source_t> sr(io.source_count);
        std::vector<lynx_piece_t>  mp(io.map_count);
        io.exact = ex.data(); io.exact_cap = ex.size();
        io.sources = sr.data(); io.sources_cap = sr.size();
        io.map = mp.data(); io.map_cap = mp.size();
        REQUIRE(clay_engine_plan_repair(&eng, &rreq, pws.data() + 1u, plan_b, &io) == LYNX_SUCCESS);

        /* [P0-4] plan_repair full overlap matrix (limits, regions, resident, costs, node_racks, out_io) -> LYNX_OVERLAP, 0 mutation! */
        {
            const std::size_t big_ws_sz = clay_engine_plan_repair_workspace_bytes(&eng, nullptr, 64u) + 4096u;
            std::vector<uint8_t> slab(big_ws_sz, 0x4Du);

            lynx_region_t reg{};
            reg.node = 0u; reg.offset_align = 4096u; reg.mem_align = 4096u;
            reg.node_off = 0u; reg.len = sb; reg.base = 0u; reg.lo = 0u; reg.hi = sb;
            lynx_range_t res{0u, LYNX_STORED, 0u, sub};
            lynx_cost_t cost{0u, 0u, 1u, 1000u, 1000u, 1000000u};
            uint32_t racks[4] = {0u, 0u, 1u, 1u};

            /* Place limits/regions/resident/costs/racks inside slab so workspace overlaps each in turn. */
            std::memcpy(slab.data() + 64u,  &reg,   sizeof(reg));
            std::memcpy(slab.data() + 256u, &res,   sizeof(res));
            std::memcpy(slab.data() + 384u, &cost,  sizeof(cost));
            std::memcpy(slab.data() + 512u, racks,  sizeof(racks));
            lynx_io_limits_t lim_in{};
            lim_in.struct_size    = static_cast<uint32_t>(sizeof(lim_in));
            lim_in.policy         = LYNX_IO_MIN_BYTES;
            lim_in.sector_bytes   = 4096u;
            std::memcpy(slab.data() + 640u, &lim_in, sizeof(lim_in));
            std::vector<uint8_t> slab_snap = slab;

            lynx_internal::io::CoalesceOutputs io_ov{};
            /* 1) workspace overlaps limits */
            ClayRepairPlanRequest req_ov = rreq;
            req_ov.limits = reinterpret_cast<const lynx_io_limits_t*>(slab.data() + 640u);
            CHECK(clay_engine_plan_repair(&eng, &req_ov, slab.data(), big_ws_sz, &io_ov) == LYNX_OVERLAP);
            CHECK(slab == slab_snap);
            /* 2) workspace overlaps limits->regions */
            lynx_io_limits_t lim_reg = lim_in;
            lim_reg.regions = reinterpret_cast<const lynx_region_t*>(slab.data() + 64u);
            lim_reg.region_count = 1u;
            req_ov.limits = &lim_reg;
            CHECK(clay_engine_plan_repair(&eng, &req_ov, slab.data(), big_ws_sz, &io_ov) == LYNX_OVERLAP);
            CHECK(slab == slab_snap);
            /* 3) workspace overlaps limits->resident */
            lynx_io_limits_t lim_res = lim_in;
            lim_res.resident = reinterpret_cast<const lynx_range_t*>(slab.data() + 256u);
            lim_res.resident_count = 1u;
            req_ov.limits = &lim_res;
            CHECK(clay_engine_plan_repair(&eng, &req_ov, slab.data(), big_ws_sz, &io_ov) == LYNX_OVERLAP);
            CHECK(slab == slab_snap);
            /* 4) workspace overlaps limits->costs */
            lynx_io_limits_t lim_cost = lim_in;
            lim_cost.costs = reinterpret_cast<const lynx_cost_t*>(slab.data() + 384u);
            lim_cost.cost_count = 1u;
            req_ov.limits = &lim_cost;
            CHECK(clay_engine_plan_repair(&eng, &req_ov, slab.data(), big_ws_sz, &io_ov) == LYNX_OVERLAP);
            CHECK(slab == slab_snap);
            /* 5) workspace overlaps node_racks */
            req_ov.limits = nullptr;
            req_ov.node_racks = reinterpret_cast<const uint32_t*>(slab.data() + 512u);
            req_ov.node_rack_count = 4u;
            CHECK(clay_engine_plan_repair(&eng, &req_ov, slab.data(), big_ws_sz, &io_ov) == LYNX_OVERLAP);
            CHECK(slab == slab_snap);
            /* 6) out_io overlaps limits (both strictly in-bounds inside 512B aligned buffer!) */
            alignas(64) uint8_t alias_buf[512];
            std::memset(alias_buf, 0, sizeof(alias_buf));
            std::memcpy(alias_buf, &lim_in, sizeof(lim_in));
            uint8_t alias_snap[512];
            std::memcpy(alias_snap, alias_buf, sizeof(alias_buf));
            req_ov = rreq;
            req_ov.limits = reinterpret_cast<const lynx_io_limits_t*>(alias_buf);
            std::vector<uint8_t> clean_ws(big_ws_sz);
            CHECK(clay_engine_plan_repair(&eng, &req_ov, clean_ws.data(), clean_ws.size(),
                  reinterpret_cast<lynx_internal::io::CoalesceOutputs*>(alias_buf + 64u)) == LYNX_OVERLAP);
            CHECK(std::memcmp(alias_buf, alias_snap, sizeof(alias_buf)) == 0);
            /* 7) out_io->exact overlaps out_io->sources */
            lynx_internal::io::CoalesceOutputs io_self{};
            io_self.exact = ex.data(); io_self.exact_cap = ex.size();
            io_self.sources = reinterpret_cast<lynx_source_t*>(ex.data()); io_self.sources_cap = 1u;
            io_self.map = mp.data(); io_self.map_cap = mp.size();
            CHECK(clay_engine_plan_repair(&eng, &rreq, clean_ws.data(), clean_ws.size(), &io_self) == LYNX_OVERLAP);
            /* 8) Mismatched regions == nullptr && region_count == 1 -> LYNX_INVALID_ARGUMENT */
            lynx_io_limits_t lim_bad = lim_in;
            lim_bad.region_count = 1u;
            req_ov.limits = &lim_bad;
            CHECK(clay_engine_plan_repair(&eng, &req_ov, clean_ws.data(), clean_ws.size(), &io_ov) == LYNX_INVALID_ARGUMENT);
        }

        SimulatedReads reads = simulate_physical_reads(io, shards, sb);
        std::vector<uint8_t> rec(sb, 0xCCu);
        uint8_t* out_p[1] = { rec.data() };
        const std::size_t cws_b = clay_engine_coalesced_repair_workspace_bytes(&eng, sub, 1u, io.exact_count, 0u, false);
        std::vector<uint8_t> cws(cws_b + 17u);
        CHECK(clay_engine_repair_from_coalesced(
                  &eng, er1, 1u, &io, reads.views.data(), reads.views.size(),
                  out_p, sub, nullptr, nullptr, cws.data() + 1u, cws_b) == LYNX_SUCCESS);
        CHECK(rec == shards[2]);

        /* Bad slice: introduce a hole in map[] -> LYNX_BAD_SLICE with 0 mutation! */
        std::vector<uint8_t> canary(sb, 0x66u);
        std::vector<uint8_t> snap = canary;
        out_p[0] = canary.data();
        io.map[0].len -= 1u;
        CHECK(clay_engine_repair_from_coalesced(
                  &eng, er1, 1u, &io, reads.views.data(), reads.views.size(),
                  out_p, sub, nullptr, nullptr, cws.data() + 1u, cws_b) == LYNX_BAD_SLICE);
        CHECK(canary == snap);
        io.map[0].len += 1u;

        /* [P0-1] Forged io_plan counts exceeding cap -> LYNX_INVALID_ARGUMENT (0 mutation, 0 OOB!). */
        {
            lynx_internal::io::CoalesceOutputs bad_io = io;
            bad_io.exact_count = bad_io.exact_cap + 1u;
            CHECK(clay_engine_repair_from_coalesced(
                      &eng, er1, 1u, &bad_io, reads.views.data(), reads.views.size(),
                      out_p, sub, nullptr, nullptr, cws.data() + 1u, cws_b) == LYNX_INVALID_ARGUMENT);
            CHECK(canary == snap);

            bad_io = io;
            bad_io.source_count = bad_io.sources_cap + 1u;
            CHECK(clay_engine_repair_from_coalesced(
                      &eng, er1, 1u, &bad_io, reads.views.data(), reads.views.size(),
                      out_p, sub, nullptr, nullptr, cws.data() + 1u, cws_b) == LYNX_INVALID_ARGUMENT);
            CHECK(canary == snap);

            bad_io = io;
            bad_io.map_count = bad_io.map_cap + 1u;
            CHECK(clay_engine_repair_from_coalesced(
                      &eng, er1, 1u, &bad_io, reads.views.data(), reads.views.size(),
                      out_p, sub, nullptr, nullptr, cws.data() + 1u, cws_b) == LYNX_INVALID_ARGUMENT);
            CHECK(canary == snap);
        }

        /* [P0-2] Swapped source node, shifted source offset, and LYNX_SUPPLIED kind -> LYNX_BAD_SLICE (0 mutation!). */
        {
            const uint32_t orig_buf = io.map[0].buffer;
            REQUIRE(orig_buf < io.source_count);
            uint32_t other_buf = UINT32_MAX;
            for (uint32_t b = 0u; b < io.source_count; ++b) {
                if (io.sources[b].node != io.exact[io.map[0].slot].node &&
                    io.sources[b].len >= io.map[0].buffer_off + io.map[0].len) {
                    other_buf = b;
                    break;
                }
            }
            REQUIRE(other_buf != UINT32_MAX);
            io.map[0].buffer = other_buf;
            CHECK(clay_engine_repair_from_coalesced(
                      &eng, er1, 1u, &io, reads.views.data(), reads.views.size(),
                      out_p, sub, nullptr, nullptr, cws.data() + 1u, cws_b) == LYNX_BAD_SLICE);
            CHECK(canary == snap);
            io.map[0].buffer = orig_buf;

            /* Wrong source offset (with region == LYNX_NONE) -> LYNX_BAD_SLICE! */
            const uint64_t orig_off = io.sources[orig_buf].off;
            io.sources[orig_buf].off = orig_off + 4096u;
            CHECK(clay_engine_repair_from_coalesced(
                      &eng, er1, 1u, &io, reads.views.data(), reads.views.size(),
                      out_p, sub, nullptr, nullptr, cws.data() + 1u, cws_b) == LYNX_BAD_SLICE);
            CHECK(canary == snap);
            io.sources[orig_buf].off = orig_off;

            /* Invalid source kind (LYNX_SUPPLIED) -> LYNX_BAD_SLICE! */
            const uint32_t orig_kind = io.sources[orig_buf].kind;
            io.sources[orig_buf].kind = LYNX_SUPPLIED;
            CHECK(clay_engine_repair_from_coalesced(
                      &eng, er1, 1u, &io, reads.views.data(), reads.views.size(),
                      out_p, sub, nullptr, nullptr, cws.data() + 1u, cws_b) == LYNX_BAD_SLICE);
            CHECK(canary == snap);
            io.sources[orig_buf].kind = orig_kind;

            /* [B1-R2-P1-2a] LYNX_RESIDENT with region != LYNX_NONE -> LYNX_BAD_SLICE (0 mutation)! */
            const uint32_t orig_reg = io.sources[orig_buf].region;
            io.sources[orig_buf].kind   = LYNX_RESIDENT;
            io.sources[orig_buf].region = 0u;
            CHECK(clay_engine_repair_from_coalesced(
                      &eng, er1, 1u, &io, reads.views.data(), reads.views.size(),
                      out_p, sub, nullptr, nullptr, cws.data() + 1u, cws_b) == LYNX_BAD_SLICE);
            CHECK(canary == snap);
            io.sources[orig_buf].kind   = orig_kind;
            io.sources[orig_buf].region = orig_reg;

            /* [B1-R2-P1-2b] Region-backed LYNX_READ (region != LYNX_NONE):
             * - Duplicate buffer_off=0 on split pieces [0,4096) & [4096,8192) -> LYNX_BAD_SLICE (0 mutation)!
             * - Consistent affine translation (dev_pos - log_pos = +1 MiB) -> LYNX_SUCCESS & exact recovery! */
            std::size_t multi_slot = SIZE_MAX;
            std::size_t multi_map_idx = SIZE_MAX;
            for (std::size_t mi = 0u; mi < io.map_count; ++mi) {
                if (io.map[mi].buffer != LYNX_ZERO && io.exact[io.map[mi].slot].len >= 2u * sub &&
                    io.map[mi].slot_off == 0u && io.map[mi].len == io.exact[io.map[mi].slot].len) {
                    multi_slot    = io.map[mi].slot;
                    multi_map_idx = mi;
                    break;
                }
            }
            REQUIRE(multi_slot != SIZE_MAX);
            const uint32_t reg_buf = io.map[multi_map_idx].buffer;
            const uint64_t reg_len = io.exact[multi_slot].len;
            std::vector<lynx_source_t> sr_reg = sr;
            std::vector<lynx_piece_t>  mp_reg;
            sr_reg[reg_buf].region = 0u;
            sr_reg[reg_buf].off   += UINT64_C(1048576); /* Device base offset = +1 MiB */
            for (std::size_t mi = 0u; mi < io.map_count; ++mi) {
                if (mi != multi_map_idx) {
                    mp_reg.push_back(mp[mi]);
                } else {
                    const uint64_t boff0 = mp[mi].buffer_off;
                    /* Split into [0, sub), [sub, 2*sub), and optional remainder [2*sub, reg_len). */
                    mp_reg.push_back({static_cast<uint32_t>(multi_slot), reg_buf, 0u,   boff0, sub});
                    mp_reg.push_back({static_cast<uint32_t>(multi_slot), reg_buf, sub,  boff0, sub}); /* BUG: duplicate buffer_off! */
                    if (reg_len > 2u * sub) {
                        mp_reg.push_back({static_cast<uint32_t>(multi_slot), reg_buf, 2u * sub, boff0 + 2u * sub, reg_len - 2u * sub});
                    }
                }
            }
            lynx_internal::io::CoalesceOutputs io_reg = io;
            io_reg.sources = sr_reg.data(); io_reg.sources_cap = sr_reg.size(); io_reg.source_count = sr_reg.size();
            io_reg.map     = mp_reg.data(); io_reg.map_cap     = mp_reg.size(); io_reg.map_count    = mp_reg.size();
            const std::size_t cws_reg_b = clay_engine_coalesced_repair_workspace_bytes(
                &eng, sub, 1u, io_reg.exact_count, static_cast<std::size_t>(reg_len), false);
            std::vector<uint8_t> cws_reg(cws_reg_b);

            CHECK(clay_engine_repair_from_coalesced(
                      &eng, er1, 1u, &io_reg, reads.views.data(), reads.views.size(),
                      out_p, sub, nullptr, nullptr, cws_reg.data(), cws_reg.size()) == LYNX_BAD_SLICE);
            CHECK(canary == snap);

            /* Fix second piece's buffer_off -> consistent +1 MiB affine translation -> LYNX_SUCCESS! */
            for (auto& p : mp_reg) {
                if (p.slot == multi_slot && p.slot_off == sub) {
                    p.buffer_off += sub;
                    break;
                }
            }
            std::vector<uint8_t> rec_reg(sb, 0xCCu);
            uint8_t* out_reg[1] = { rec_reg.data() };
            CHECK(clay_engine_repair_from_coalesced(
                      &eng, er1, 1u, &io_reg, reads.views.data(), reads.views.size(),
                      out_reg, sub, nullptr, nullptr, cws_reg.data(), cws_reg.size()) == LYNX_SUCCESS);
            CHECK(rec_reg == shards[2]);
        }

        /* [P1-2] Erased node in exact[], surplus unrequested slot in single-node, partial exact[] in multi-node -> LYNX_BAD_SLICE! */
        {
            /* 1) Erased node in exact[] */
            const uint32_t orig_node = io.exact[0].node;
            io.exact[0].node = er1[0];
            CHECK(clay_engine_repair_from_coalesced(
                      &eng, er1, 1u, &io, reads.views.data(), reads.views.size(),
                      out_p, sub, nullptr, nullptr, cws.data() + 1u, cws_b) == LYNX_BAD_SLICE);
            CHECK(canary == snap);
            io.exact[0].node = orig_node;

            /* 2) Surplus unrequested slot appended to single-node exact[] */
            std::vector<lynx_range_t>  ex_plus = ex;
            std::vector<lynx_source_t> sr_plus = sr;
            std::vector<lynx_piece_t>  mp_plus = mp;
            std::vector<lynx_ro_t>     rv_plus = reads.views;
            std::vector<uint8_t>       extra_buf(sub, 0x11u);
            /* Find an unrequested slot on surviving helper 0 */
            std::vector<uint8_t> pmask0(eng.base.geom.alpha, 0u);
            std::vector<uint8_t> mws0(clay_workspace_bytes(&eng.base, CLAY_OP_REPAIR_SINGLE));
            REQUIRE(clay_single_repair_helper_mask(&eng.base, er1[0], 0u, pmask0.data(), pmask0.size(), mws0.data(), mws0.size()) == LYNX_SUCCESS);
            uint32_t unreq_slot = UINT32_MAX;
            for (uint32_t sl = 0u; sl < eng.base.geom.alpha; ++sl) {
                if (pmask0[sl] == 0u) { unreq_slot = sl; break; }
            }
            REQUIRE(unreq_slot != UINT32_MAX);
            ex_plus.push_back({0u, LYNX_STORED, static_cast<uint64_t>(unreq_slot) * sub, sub});
            sr_plus.push_back({LYNX_READ, 0u, LYNX_NONE, 4096u, static_cast<uint64_t>(unreq_slot) * sub, sub});
            mp_plus.push_back({static_cast<uint32_t>(ex_plus.size() - 1u), static_cast<uint32_t>(sr_plus.size() - 1u), 0u, 0u, sub});
            rv_plus.push_back({extra_buf.data(), sub});
            lynx_internal::io::CoalesceOutputs io_plus = io;
            io_plus.exact = ex_plus.data(); io_plus.exact_cap = ex_plus.size(); io_plus.exact_count = ex_plus.size();
            io_plus.sources = sr_plus.data(); io_plus.sources_cap = sr_plus.size(); io_plus.source_count = sr_plus.size();
            io_plus.map = mp_plus.data(); io_plus.map_cap = mp_plus.size(); io_plus.map_count = mp_plus.size();
            const std::size_t cws_p = clay_engine_coalesced_repair_workspace_bytes(&eng, sub, 1u, io_plus.exact_count, 0u, false);
            std::vector<uint8_t> cws_plus(cws_p);
            CHECK(clay_engine_repair_from_coalesced(
                      &eng, er1, 1u, &io_plus, rv_plus.data(), rv_plus.size(),
                      out_p, sub, nullptr, nullptr, cws_plus.data(), cws_plus.size()) == LYNX_BAD_SLICE);
            CHECK(canary == snap);

            /* 3) Partial exact[] in multi-node repair (num_erased == 2) -> LYNX_BAD_SLICE! */
            const uint32_t er2_bad[2] = {0u, 11u};
            std::vector<lynx_range_t>  ex_m;
            std::vector<lynx_source_t> sr_m;
            std::vector<lynx_piece_t>  mp_m;
            std::vector<lynx_ro_t>     rv_m;
            for (uint32_t h = 0u; h < n; ++h) {
                if (h == 0u || h == 11u) continue;
                const uint64_t elen = (h == 1u) ? sub : sb; /* Partial on helper 1! */
                const uint32_t idx = static_cast<uint32_t>(ex_m.size());
                ex_m.push_back({h, LYNX_STORED, 0u, elen});
                sr_m.push_back({LYNX_READ, h, LYNX_NONE, 4096u, 0u, elen});
                mp_m.push_back({idx, idx, 0u, 0u, elen});
                rv_m.push_back({shards[h].data(), static_cast<std::size_t>(elen)});
            }
            lynx_internal::io::CoalesceOutputs io_m{};
            io_m.exact = ex_m.data(); io_m.exact_cap = ex_m.size(); io_m.exact_count = ex_m.size();
            io_m.sources = sr_m.data(); io_m.sources_cap = sr_m.size(); io_m.source_count = sr_m.size();
            io_m.map = mp_m.data(); io_m.map_cap = mp_m.size(); io_m.map_count = mp_m.size();
            std::vector<uint8_t> c2_a(sb, 0x71u), c2_b(sb, 0x72u);
            std::vector<uint8_t> c2_as = c2_a, c2_bs = c2_b;
            uint8_t* out2_bad[2] = { c2_a.data(), c2_b.data() };
            const std::size_t cws2_b = clay_engine_coalesced_repair_workspace_bytes(&eng, sub, 2u, io_m.exact_count, 0u, false);
            std::vector<uint8_t> cws2(cws2_b);
            CHECK(clay_engine_repair_from_coalesced(
                      &eng, er2_bad, 2u, &io_m, rv_m.data(), rv_m.size(),
                      out2_bad, sub, nullptr, nullptr, cws2.data(), cws2.size()) == LYNX_BAD_SLICE);
            CHECK(c2_a == c2_as && c2_b == c2_bs);
        }

        /* Duplicate erased nodes -> LYNX_DUPLICATE! */
        const uint32_t dup_er[2] = {2u, 2u};
        const uint8_t* in_all[14]{};
        for (uint32_t i = 0u; i < n; ++i) in_all[i] = shards[i].data();
        uint8_t* dup_out[2] = { rec.data(), canary.data() };
        const std::size_t dec_b = clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_DECODE, 0u);
        std::vector<uint8_t> dws(dec_b + 17u);
        CHECK(clay_engine_decode(&eng, dup_er, 2u, in_all, dup_out, sub, dws.data() + 1u, dec_b) == LYNX_DUPLICATE);

        /* [P0-5] repair_single & repair_single_shards workspace overlapping helper payload -> LYNX_OVERLAP with 0 bytes mutated! */
        {
            const std::size_t rs_b = clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_REPAIR_SINGLE, 0u);
            std::vector<uint8_t> ov_helper_ws(rs_b + sb, 0x5Cu);
            std::vector<uint8_t> ov_helper_snap = ov_helper_ws;
            std::vector<uint8_t> out_can(sb, 0x3Bu);
            std::vector<uint8_t> out_can_snap = out_can;

            /* Whole-shard mode overlap with helper 0 */
            const uint8_t* in_ov[14]{};
            for (uint32_t i = 0u; i < n; ++i) in_ov[i] = shards[i].data();
            in_ov[0] = ov_helper_ws.data();
            CHECK(clay_engine_repair_single_shards(
                      &eng, 2u, in_ov, out_can.data(), sub,
                      ov_helper_ws.data() + 64u, rs_b) == LYNX_OVERLAP);
            CHECK(ov_helper_ws == ov_helper_snap);
            CHECK(out_can == out_can_snap);

            /* Subpacket mode overlap with a required subpacket */
            std::vector<const uint8_t*> sub_ov(static_cast<std::size_t>(n) * eng.base.geom.alpha, nullptr);
            std::vector<uint8_t> mws_ov(clay_workspace_bytes(&eng.base, CLAY_OP_REPAIR_SINGLE));
            bool placed = false;
            for (uint32_t h = 0u; h < n; ++h) {
                if (h == 2u) continue;
                std::vector<uint8_t> pm(eng.base.geom.alpha, 0u);
                REQUIRE(clay_single_repair_helper_mask(&eng.base, 2u, h, pm.data(), pm.size(), mws_ov.data(), mws_ov.size()) == LYNX_SUCCESS);
                for (uint32_t sl = 0u; sl < eng.base.geom.alpha; ++sl) {
                    if (pm[sl] != 0u) {
                        const std::size_t idx = static_cast<std::size_t>(h) * eng.base.geom.alpha + sl;
                        if (!placed) {
                            sub_ov[idx] = ov_helper_ws.data() + 128u;
                            placed = true;
                        } else {
                            sub_ov[idx] = shards[h].data() + static_cast<std::size_t>(sl) * sub;
                        }
                    }
                }
            }
            REQUIRE(placed);
            CHECK(clay_engine_repair_single(
                      &eng, 2u, sub_ov.data(), out_can.data(), sub,
                      ov_helper_ws.data(), rs_b) == LYNX_OVERLAP);
            CHECK(ov_helper_ws == ov_helper_snap);
            CHECK(out_can == out_can_snap);
        }

        /* Odd-aligned repair_single_shards, decode, verify_stripe, decode_vtc. */
        const std::size_t rs_b = clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_REPAIR_SINGLE, 0u);
        std::vector<uint8_t> rws(rs_b + 17u);
        std::fill(rec.begin(), rec.end(), 0x11u);
        CHECK(clay_engine_repair_single_shards(&eng, 2u, in_all, rec.data(), sub, rws.data() + 1u, rs_b) == LYNX_SUCCESS);
        CHECK(rec == shards[2]);

        const uint32_t er2[2] = {0u, 11u};
        std::vector<uint8_t> rec0(sb, 0x22u), rec1(sb, 0x33u);
        uint8_t* out2[2] = { rec0.data(), rec1.data() };
        CHECK(clay_engine_decode(&eng, er2, 2u, in_all, out2, sub, dws.data() + 1u, dec_b) == LYNX_SUCCESS);
        CHECK(rec0 == shards[0] && rec1 == shards[11]);

        const std::size_t ver_b = clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_VERIFY, 0u);
        std::vector<uint8_t> vws(ver_b + 17u);
        CHECK(clay_engine_verify_stripe(&eng, in_all, sub, nullptr, vws.data() + 1u, ver_b) == LYNX_SUCCESS);

        /* [P0-3] verify_stripe workspace overlapping plan or all_shards pointer array -> LYNX_OVERLAP, 0 clobber! */
        {
            std::vector<uint8_t> plan_ws(ver_b + sizeof(ClayEnginePlan) + 128u, 0x2Au);
            std::memcpy(plan_ws.data() + 64u, &eng, sizeof(ClayEnginePlan));
            std::vector<uint8_t> plan_ws_snap = plan_ws;
            const ClayEnginePlan* alias_plan = reinterpret_cast<const ClayEnginePlan*>(plan_ws.data() + 64u);
            CHECK(clay_engine_verify_stripe(alias_plan, in_all, sub, nullptr, plan_ws.data(), ver_b) == LYNX_OVERLAP);
            CHECK(plan_ws == plan_ws_snap);

            std::vector<uint8_t> arr_ws(ver_b + sizeof(in_all) + 128u, 0x2Bu);
            std::memcpy(arr_ws.data() + 64u, in_all, sizeof(in_all));
            std::vector<uint8_t> arr_ws_snap = arr_ws;
            const uint8_t* const* alias_arr = reinterpret_cast<const uint8_t* const*>(arr_ws.data() + 64u);
            CHECK(clay_engine_verify_stripe(&eng, alias_arr, sub, nullptr, arr_ws.data(), ver_b) == LYNX_OVERLAP);
            CHECK(arr_ws == arr_ws_snap);
        }

        const std::size_t vtc_b = clay_engine_decode_vtc_workspace_bytes(&eng, sub, 2u);
        std::vector<uint8_t> vtcws(vtc_b + 17u);
        std::vector<std::vector<uint8_t>> work = shards;
        std::fill(work[0].begin(), work[0].end(), 0xAAu);
        std::fill(work[11].begin(), work[11].end(), 0xBBu);
        std::vector<lynx_rw_t> rw(n);
        for (uint32_t i = 0u; i < n; ++i) { rw[i].data = work[i].data(); rw[i].bytes = sb; }
        CHECK(clay_engine_decode_vtc(
                  &eng, LYNX_EC_BOUNDED_DISTANCE, nullptr,
                  er2, 2u, rw.data(), sub, vtcws.data() + 1u, vtc_b) == LYNX_SUCCESS);
        CHECK(work[0] == shards[0] && work[11] == shards[11]);

        /* [P1-3] decode_vtc rejecting erased_nodes / caller_shards / auth overlapping caller_shards[e].data -> LYNX_OVERLAP (0 mutation!). */
        {
            std::vector<std::vector<uint8_t>> ov_work = shards;
            std::fill(ov_work[0].begin(), ov_work[0].end(), 0x91u);
            std::memcpy(ov_work[0].data() + 16u, er2, sizeof(er2));
            std::vector<std::vector<uint8_t>> ov_snap = ov_work;
            std::vector<lynx_rw_t> ov_rw(n);
            for (uint32_t i = 0u; i < n; ++i) { ov_rw[i].data = ov_work[i].data(); ov_rw[i].bytes = sb; }
            const uint32_t* alias_er = reinterpret_cast<const uint32_t*>(ov_work[0].data() + 16u);
            CHECK(clay_engine_decode_vtc(
                      &eng, LYNX_EC_BOUNDED_DISTANCE, nullptr,
                      alias_er, 2u, ov_rw.data(), sub, vtcws.data(), vtc_b) == LYNX_OVERLAP);
            CHECK(ov_work == ov_snap);

            /* caller_shards array placed inside caller_shards[0].data -> LYNX_OVERLAP! */
            std::memcpy(ov_work[0].data() + 64u, ov_rw.data(), n * sizeof(lynx_rw_t));
            ov_snap = ov_work;
            const lynx_rw_t* alias_rw = reinterpret_cast<const lynx_rw_t*>(ov_work[0].data() + 64u);
            CHECK(clay_engine_decode_vtc(
                      &eng, LYNX_EC_BOUNDED_DISTANCE, nullptr,
                      er2, 2u, alias_rw, sub, vtcws.data(), vtc_b) == LYNX_OVERLAP);
            CHECK(ov_work == ov_snap);

            /* auth placed inside caller_shards[0].data -> LYNX_OVERLAP! */
            lynx_integrity_t auth_in{};
            auth_in.struct_size = static_cast<uint32_t>(sizeof(auth_in));
            auth_in.scheme      = LYNX_STRIPE_SHA256;
            std::memcpy(ov_work[0].data() + 1024u, &auth_in, sizeof(auth_in));
            ov_snap = ov_work;
            const lynx_integrity_t* alias_auth = reinterpret_cast<const lynx_integrity_t*>(ov_work[0].data() + 1024u);
            CHECK(clay_engine_decode_vtc(
                      &eng, LYNX_EC_BOUNDED_DISTANCE, alias_auth,
                      er2, 2u, ov_rw.data(), sub, vtcws.data(), vtc_b) == LYNX_OVERLAP);
            CHECK(ov_work == ov_snap);
        }

        /* [P1-1] + [B1-R2-P2-1] Exact sizer parity (bound invalid aux_param == 0u; odd sub = 1, 17 live VTC)! */
        {
            CHECK(clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_DECODE_VTC, sb * (r + 1u)) == 0u);
            CHECK(clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_DECODE_VTC, sb + 1u) == 0u);
            CHECK(clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_DECODE_VTC, sb * r) ==
                  clay_engine_decode_vtc_workspace_bytes(&eng, sub, r));

            lynx_config_t odd_cfg = make_cfg(LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 10u, 4u, 0u);
            ClayEnginePlan eng_odd{};
            REQUIRE(clay_engine_init(&odd_cfg, LYNX_ISA_AUTO, &eng_odd) == LYNX_SUCCESS);
            const std::size_t odd_subs[2] = { 1u, 17u };
            for (std::size_t osub : odd_subs) {
                const std::size_t osb = static_cast<std::size_t>(eng_odd.base.geom.alpha) * osub;
                for (uint32_t ne = 0u; ne <= 4u; ++ne) {
                    const std::size_t gen_b  = clay_engine_workspace_bytes(&eng_odd, CLAY_ENGINE_OP_DECODE_VTC, osb * ne);
                    const std::size_t spec_b = clay_engine_decode_vtc_workspace_bytes(&eng_odd, osub, ne);
                    CHECK(gen_b > 0u);
                    CHECK(gen_b == spec_b);
                }
                std::vector<std::vector<uint8_t>> osh(n, std::vector<uint8_t>(osb));
                std::vector<const uint8_t*> od(k);
                std::vector<uint8_t*> op(r);
                for (uint32_t i = 0u; i < k; ++i) { rng.fill(osh[i].data(), osb); od[i] = osh[i].data(); }
                for (uint32_t p = 0u; p < r; ++p) op[p] = osh[k + p].data();
                std::vector<uint8_t> oews(clay_engine_workspace_bytes(&eng_odd, CLAY_ENGINE_OP_ENCODE, 0u));
                REQUIRE(clay_engine_encode(&eng_odd, od.data(), op.data(), osub, oews.data(), oews.size()) == LYNX_SUCCESS);

                const uint32_t er3[3] = {0u, 5u, 12u};
                std::vector<std::vector<uint8_t>> owork = osh;
                for (uint32_t e : er3) std::fill(owork[e].begin(), owork[e].end(), 0xCCu);
                std::vector<lynx_rw_t> orw(n);
                for (uint32_t i = 0u; i < n; ++i) { orw[i].data = owork[i].data(); orw[i].bytes = osb; }
                const std::size_t gen_vtc_b = clay_engine_workspace_bytes(&eng_odd, CLAY_ENGINE_OP_DECODE_VTC, osb * 3u);
                std::vector<uint8_t> ovtcws(gen_vtc_b + 17u);
                CHECK(clay_engine_decode_vtc(
                          &eng_odd, LYNX_EC_BOUNDED_DISTANCE, nullptr,
                          er3, 3u, orw.data(), osub, ovtcws.data() + 1u, gen_vtc_b) == LYNX_SUCCESS);
                for (uint32_t i = 0u; i < n; ++i) CHECK(owork[i] == osh[i]);
            }
        }
    }

}

/* ========================================================================== */
/* Suite 8: Cycle-1 Fused 7-ISA Kernels & Bit-Exact plan_repair Fast Path     */
/* ========================================================================== */

void suite_8_cycle1_fused_kernels_and_planner(const std::vector<LynxCpuIsa>& live_isas) {
    std::printf("[Suite 8] Cycle-1 fused 7-ISA kernels (all modes/tails/NT) & bit-exact plan_repair...\n");
    const ClayKernelTable* ref_kt = clay_kernel_table_for_isa(LYNX_ISA_SCALAR);
    REQUIRE(ref_kt != nullptr);

    XorShift64 rng(UINT64_C(0xC1B05F05EDCAFE11));

    /* 8.1 encode_group_q4 across real_cnt=1..4, accum=0..1, slot_perm, plane_map, subpkt_ptrs, odd tails */
    {
        const std::size_t lens[] = {
            0u, 1u, 7u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u, 257u, 513u, 640u
        };
        const uint8_t perms[2][4] = { {0u, 1u, 2u, 3u}, {2u, 0u, 3u, 1u} };
        const uint32_t strides[2] = { 1u, 4u };
        const uint16_t pmap_arr[16] = {
            15u, 12u, 9u, 6u, 3u, 0u, 14u, 11u, 8u, 5u, 2u, 13u, 10u, 7u, 4u, 1u
        };
        uint16_t l2p[4][16];
        for (uint32_t j = 0u; j < 4u; ++j) {
            for (uint32_t z = 0u; z < 16u; ++z) {
                l2p[j][z] = static_cast<uint16_t>((z * 5u + j * 3u) & 15u);
            }
        }

        for (std::size_t len : lens) {
            const std::size_t sub_b = len + 19u;
            const std::size_t off_s = 7u;
            std::vector<std::vector<uint8_t>> shards(4u, std::vector<uint8_t>(16u * sub_b + 3u));
            std::vector<const uint8_t*> subpkt_tbl[4];
            for (uint32_t j = 0u; j < 4u; ++j) {
                rng.fill(shards[j].data(), shards[j].size());
                subpkt_tbl[j].resize(16u);
                for (uint32_t s = 0u; s < 16u; ++s) {
                    subpkt_tbl[j][s] = shards[j].data() + 1u + static_cast<std::size_t>(s) * sub_b;
                }
            }

            const std::size_t bpar_sz = 16u * 4u * len;
            std::vector<uint8_t> init_bpar(bpar_sz + 3u);
            rng.fill(init_bpar.data(), init_bpar.size());

            for (uint32_t rc = 1u; rc <= 4u; ++rc) {
                for (uint32_t cfg_i = 0u; cfg_i < 2u; ++cfg_i) {
                    const uint8_t c_val = (cfg_i == 0u) ? 0x02u : 0x07u;
                    const uint8_t c1    = static_cast<uint8_t>(1u ^ c_val);
                    const bool    use_subpkt = (cfg_i == 1u);
                    const bool    use_pmap   = (cfg_i == 1u);

                    ClayEncodeGroupQ4Args base_args{};
                    base_args.subpacket_bytes = sub_b;
                    base_args.len             = len;
                    base_args.alpha           = 16u;
                    base_args.dim_stride      = strides[cfg_i];
                    base_args.real_cnt        = static_cast<uint8_t>(rc);
                    base_args.coupling_c      = c_val;
                    base_args.accumulate      = static_cast<uint8_t>((rc + cfg_i) & 1u);
                    base_args.plane_map       = use_pmap ? pmap_arr : nullptr;
                    base_args.subpkt_off      = use_subpkt ? off_s : 0u;
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        base_args.slot_perm[j] = perms[cfg_i][j];
                        if (j < rc) {
                            base_args.l2p_ptrs[j] = l2p[j];
                            if (use_subpkt) {
                                base_args.data_ptrs[j]   = nullptr;
                                base_args.subpkt_ptrs[j] = subpkt_tbl[j].data();
                            } else {
                                base_args.data_ptrs[j]   = shards[j].data() + 1u + off_s;
                                base_args.subpkt_ptrs[j] = nullptr;
                            }
                        }
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            const uint8_t h = static_cast<uint8_t>(rng.next_u8() | 1u);
                            base_args.h_grp[r][j]    = h;
                            base_args.h_grp_c[r][j]  = oracle_gf256_mul(h, c_val);
                            base_args.h_grp_c1[r][j] = oracle_gf256_mul(h, c1);
                        }
                    }

                    std::vector<uint8_t> ref_bpar = init_bpar;
                    ClayEncodeGroupQ4Args rargs = base_args;
                    rargs.b_par = ref_bpar.data() + 1u;
                    ref_kt->encode_group_q4(&rargs);

                    for (LynxCpuIsa isa : live_isas) {
                        const ClayKernelTable* kt = clay_kernel_table_for_isa(isa);
                        REQUIRE(kt != nullptr);
                        std::vector<uint8_t> got_bpar = init_bpar;
                        ClayEncodeGroupQ4Args gargs = base_args;
                        gargs.b_par = got_bpar.data() + 1u;
                        kt->encode_group_q4(&gargs);
                        CHECK(got_bpar == ref_bpar);
                    }
                }
            }
        }
    }

    /* 8.2 uncouple_parity_q4 across use_nt_stores={0,1}, aligned & unaligned outputs, odd tails & >=2048 NT */
    {
        const std::size_t lens[] = {
            0u, 1u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u, 257u, 2048u, 2112u
        };
        uint16_t l2p[4][16];
        for (uint32_t p = 0u; p < 4u; ++p) {
            for (uint32_t z = 0u; z < 16u; ++z) {
                l2p[p][z] = static_cast<uint16_t>((z + p * 3u) & 15u);
            }
        }
        for (std::size_t len : lens) {
            const std::size_t sub_b = (len == 0u) ? 64u : ((len + 63u) & ~static_cast<std::size_t>(63u));
            std::vector<uint8_t> b_par(16u * 4u * len + 64u);
            rng.fill(b_par.data(), b_par.size());

            for (uint32_t mode_i = 0u; mode_i < 3u; ++mode_i) {
                const uint8_t nt_flag = (mode_i == 0u) ? 0u : 1u;
                const uint8_t c_val   = (mode_i == 0u) ? 0x02u : 0x07u;
                const std::size_t misalign = (mode_i == 1u) ? 0u : 1u;

                auto run_unc = [&](const ClayKernelTable* kt, std::vector<std::vector<uint8_t>>& outs, std::size_t& base_off) {
                    outs.assign(4u, std::vector<uint8_t>(16u * sub_b + 128u, 0xA5u));
                    ClayUncoupleParityQ4Args args{};
                    args.b_par           = b_par.data() + misalign;
                    args.subpacket_bytes = sub_b;
                    args.len             = len;
                    args.alpha           = 16u;
                    args.dim_stride      = (mode_i == 0u) ? 1u : 4u;
                    args.coupling_c      = c_val;
                    args.use_nt_stores   = nt_flag;
                    base_off = 0u;
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(outs[p].data());
                        const std::size_t al_off = ((64u - (addr & 63u)) & 63u) + misalign;
                        if (p == 0u) base_off = al_off;
                        args.parity_ptrs[p] = outs[p].data() + al_off;
                        args.l2p_ptrs[p] = l2p[p];
                    }
                    kt->uncouple_parity_q4(&args);
                };

                std::vector<std::vector<uint8_t>> ref_outs;
                std::size_t ref_off = 0u;
                run_unc(ref_kt, ref_outs, ref_off);

                for (LynxCpuIsa isa : live_isas) {
                    const ClayKernelTable* kt = clay_kernel_table_for_isa(isa);
                    REQUIRE(kt != nullptr);
                    std::vector<std::vector<uint8_t>> got_outs;
                    std::size_t got_off = 0u;
                    run_unc(kt, got_outs, got_off);
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        const std::uintptr_t ra = reinterpret_cast<std::uintptr_t>(ref_outs[p].data());
                        const std::size_t ro = ((64u - (ra & 63u)) & 63u) + misalign;
                        const std::uintptr_t ga = reinterpret_cast<std::uintptr_t>(got_outs[p].data());
                        const std::size_t go = ((64u - (ga & 63u)) & 63u) + misalign;
                        CHECK(std::memcmp(ref_outs[p].data() + ro, got_outs[p].data() + go, 16u * sub_b) == 0);
                    }
                }
            }
        }
    }

    /* 8.3 couple_matvec_r4_batch across modes 0, 1 (NT=0/1), 2 (zero & 1-byte flip), 3 (NT=0/1), n_rows=1..4 */
    {
        const std::size_t lens[] = {
            0u, 1u, 7u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u, 257u, 640u, 1024u, 2048u
        };
        for (std::size_t len : lens) {
            const std::size_t n_s = 4u;
            const std::size_t n_p = 3u;
            std::vector<std::vector<uint8_t>> s_buf(n_s, std::vector<uint8_t>(len + 64u));
            std::vector<std::vector<uint8_t>> pa_buf(n_p, std::vector<uint8_t>(len + 64u));
            std::vector<std::vector<uint8_t>> pb_buf(n_p, std::vector<uint8_t>(len + 64u));
            std::vector<std::vector<uint8_t>> peer_buf(4u, std::vector<uint8_t>(len + 64u));
            const uint8_t* s_ptrs[4];
            const uint8_t* pa_ptrs[3];
            const uint8_t* pb_ptrs[3];
            uint8_t s_w[4 * 4u];
            uint8_t p_w[3 * 4u];
            for (std::size_t k = 0u; k < n_s; ++k) { rng.fill(s_buf[k].data(), s_buf[k].size()); s_ptrs[k] = s_buf[k].data() + 1u; }
            for (std::size_t k = 0u; k < n_p; ++k) {
                rng.fill(pa_buf[k].data(), pa_buf[k].size()); pa_ptrs[k] = pa_buf[k].data() + 1u;
                rng.fill(pb_buf[k].data(), pb_buf[k].size()); pb_ptrs[k] = pb_buf[k].data() + 1u;
            }
            for (uint32_t j = 0u; j < 4u; ++j) rng.fill(peer_buf[j].data(), peer_buf[j].size());
            rng.fill(s_w, sizeof(s_w));
            rng.fill(p_w, sizeof(p_w));

            /* Modes 0, 1, 3 (NT=0 unaligned, NT=1 aligned, and NT=1 unaligned fallback) */
            for (uint8_t mode = 0u; mode <= 3u; ++mode) {
                if (mode == 2u) continue;
                const uint32_t min_r = (mode == 0u) ? 1u : 4u;
                for (uint32_t nr = min_r; nr <= 4u; ++nr) {
                    for (uint32_t nt_case = 0u; nt_case <= ((mode == 1u || mode == 3u) ? 2u : 0u); ++nt_case) {
                        const uint8_t nt      = (nt_case == 0u) ? 0u : 1u;
                        const std::size_t mis = (nt_case == 1u) ? 0u : 1u;
                        auto run_cm = [&](const ClayKernelTable* kt, std::vector<std::vector<uint8_t>>& outs) {
                            outs.assign(4u, std::vector<uint8_t>(len + 128u, 0x5Au));
                            ClayCoupleMatvecR4Args job{};
                            job.single_ptrs   = s_ptrs;
                            job.single_w      = s_w;
                            job.n_single      = (mode == 3u) ? 4u : 3u;
                            job.pair_a        = pa_ptrs;
                            job.pair_b        = pb_ptrs;
                            job.pair_w        = p_w;
                            job.n_pair        = (mode == 3u) ? 0u : n_p;
                            job.n_rows        = nr;
                            job.coupling_c    = (nt == 0u) ? 0x02u : 0x07u;
                            job.uncouple_mode = mode;
                            job.uf_slot       = static_cast<uint8_t>(len & 3u);
                            job.inv_c         = (nt == 0u) ? 0x8Du : 0x0Au;
                            job.inv_c_c1      = (nt == 0u) ? 0x8Cu : 0x0Bu;
                            job.reserved[0]   = nt;
                            job.len           = len;
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(outs[j].data());
                                const std::size_t off = ((64u - (a & 63u)) & 63u) + mis;
                                job.out_ptrs[j]  = outs[j].data() + off;
                                job.peer_ptrs[j] = (j == 2u) ? nullptr : (peer_buf[j].data() + 1u);
                            }
                            kt->couple_matvec_r4_batch(&job, 1u);
                        };

                        std::vector<std::vector<uint8_t>> ref_o;
                        run_cm(ref_kt, ref_o);
                        for (LynxCpuIsa isa : live_isas) {
                            const ClayKernelTable* kt = clay_kernel_table_for_isa(isa);
                            REQUIRE(kt != nullptr);
                            std::vector<std::vector<uint8_t>> got_o;
                            run_cm(kt, got_o);
                            for (uint32_t j = 0u; j < nr; ++j) {
                                const std::uintptr_t ra = reinterpret_cast<std::uintptr_t>(ref_o[j].data());
                                const std::size_t ro = ((64u - (ra & 63u)) & 63u) + mis;
                                const std::uintptr_t ga = reinterpret_cast<std::uintptr_t>(got_o[j].data());
                                const std::size_t go = ((64u - (ga & 63u)) & 63u) + mis;
                                CHECK(std::memcmp(ref_o[j].data() + ro, got_o[j].data() + go, len) == 0);
                            }
                        }
                    }
                }
            }

            /* Mode 2 (zero-write verify OR-reduce): exact zero + 1-byte flip at tail */
            if (len > 0u) {
                std::vector<uint8_t> zbuf(len + 16u, 0u);
                const uint8_t* zp[2] = { zbuf.data() + 1u, zbuf.data() + 1u };
                const uint8_t zw[8]  = { 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u };
                for (uint32_t nr : {1u, 2u, 3u, 4u}) {
                    for (uint32_t flip = 0u; flip < 2u; ++flip) {
                        zbuf[1u + len - 1u] = (flip == 0u) ? 0u : 0x01u;
                        for (LynxCpuIsa isa : live_isas) {
                            const ClayKernelTable* kt = clay_kernel_table_for_isa(isa);
                            uint32_t nz = 0u;
                            ClayCoupleMatvecR4Args job{};
                            job.single_ptrs   = zp;
                            job.single_w      = zw;
                            job.n_single      = 1u;
                            job.n_rows        = nr;
                            job.coupling_c    = 0x02u;
                            job.uncouple_mode = 2u;
                            job.out_nonzero   = &nz;
                            job.len           = len;
                            kt->couple_matvec_r4_batch(&job, 1u);
                            CHECK(nz == flip);
                        }
                    }
                }
            }
        }
    }

    /* 8.4 sparse_matvec_4row_batch across n_rows=1..4, n_cols={0,1,2,3,7,16,33}, odd tails */
    {
        const std::size_t lens[] = { 0u, 1u, 7u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u, 257u, 513u };
        const std::size_t cols[] = { 0u, 1u, 2u, 3u, 7u, 16u, 33u };
        for (std::size_t len : lens) {
            std::vector<std::vector<uint8_t>> cbuf(33u, std::vector<uint8_t>(len + 4u));
            const uint8_t* cptrs[33];
            uint8_t cw[33 * 4u];
            for (std::size_t c = 0u; c < 33u; ++c) {
                rng.fill(cbuf[c].data(), cbuf[c].size());
                cptrs[c] = cbuf[c].data() + 1u;
            }
            rng.fill(cw, sizeof(cw));

            for (std::size_t nc : cols) {
                for (uint32_t nr = 1u; nr <= 4u; ++nr) {
                    std::vector<std::vector<uint8_t>> ref_o(4u, std::vector<uint8_t>(len + 4u, 0xEEu));
                    ClaySparse4RowTile rt{};
                    rt.col_ptrs = cptrs;
                    rt.col_w    = cw;
                    rt.n_cols   = nc;
                    rt.n_rows   = nr;
                    for (uint32_t r = 0u; r < 4u; ++r) rt.out_ptrs[r] = ref_o[r].data() + 1u;
                    ref_kt->sparse_matvec_4row_batch(&rt, 1u, len);

                    for (LynxCpuIsa isa : live_isas) {
                        const ClayKernelTable* kt = clay_kernel_table_for_isa(isa);
                        std::vector<std::vector<uint8_t>> got_o(4u, std::vector<uint8_t>(len + 4u, 0xEEu));
                        ClaySparse4RowTile gt = rt;
                        for (uint32_t r = 0u; r < 4u; ++r) gt.out_ptrs[r] = got_o[r].data() + 1u;
                        kt->sparse_matvec_4row_batch(&gt, 1u, len);
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            CHECK(got_o[r] == ref_o[r]);
                        }
                    }
                }
            }
        }
    }

    /* 8.5 Bit-exact clay_engine_plan_repair default 4 KiB fast path vs direct A2 coalesce_io_ranges
     *     + atomic LYNX_STORAGE_TOO_SMALL zero-mutation check across all layouts & geometries! */
    {
        struct PlanCase {
            LynxProfile prof;
            LynxLayout  lay;
            uint32_t    k;
            uint32_t    r;
            uint32_t    lparam;
            std::size_t shard_bytes;
            uint32_t    failed;
        };
        const PlanCase cases[] = {
            { LYNX_CLAY_SHARED16,         LYNX_LAYOUT_LINEAR,          6u, 4u, 0u,  16384u,  0u },
            { LYNX_CLAY_SHARED16,         LYNX_LAYOUT_LINEAR,         10u, 4u, 0u,  65536u, 11u },
            { LYNX_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE,  12u, 4u, 0u,  65536u, 14u },
            { LYNX_CLAY_SHARED16,         LYNX_LAYOUT_LINEAR,         16u, 4u, 0u,  16384u,  7u },
            { LYNX_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE,   6u, 4u, 0u,  65536u,  2u },
            { LYNX_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE,  10u, 4u, 0u,  16384u,  9u },
            { LYNX_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE,  16u, 4u, 0u,  65536u, 17u },
            { LYNX_CLAY_SHARED16,         LYNX_LAYOUT_SHARED_ROTATE,  20u, 4u, 0u, 262144u,  4u },
        };
        for (const PlanCase& tc : cases) {
            const lynx_config_t cfg = make_cfg(tc.prof, tc.lay, tc.k, tc.r, tc.shard_bytes, tc.lparam);
            ClayEnginePlan eng{};
            REQUIRE(clay_engine_init(&cfg, LYNX_ISA_AUTO, &eng) == LYNX_SUCCESS);
            const ClayGeometry& g = eng.base.geom;
            const std::size_t sub = tc.shard_bytes / static_cast<std::size_t>(g.alpha);

            ClayRepairPlanRequest req{};
            req.erased_nodes    = &tc.failed;
            req.num_erased      = 1u;
            req.request_flags   = 0u;
            req.subpacket_bytes = sub;
            req.limits          = nullptr; /* Exercises O(raw) 4 KiB default fast path! */
            req.node_racks      = nullptr;
            req.node_rack_count = 0u;

            std::vector<uint8_t> pws(clay_engine_plan_repair_workspace_bytes(&eng, nullptr, 0u));
            lynx_internal::io::CoalesceOutputs fast_io{};
            REQUIRE(clay_engine_plan_repair(&eng, &req, pws.data(), pws.size(), &fast_io) == LYNX_STORAGE_TOO_SMALL);
            std::vector<lynx_range_t>  f_ex(fast_io.exact_count);
            std::vector<lynx_source_t> f_src(fast_io.source_count);
            std::vector<lynx_piece_t>  f_map(fast_io.map_count);
            fast_io.exact = f_ex.data();     fast_io.exact_cap   = f_ex.size();
            fast_io.sources = f_src.data();  fast_io.sources_cap = f_src.size();
            fast_io.map = f_map.data();      fast_io.map_cap     = f_map.size();
            REQUIRE(clay_engine_plan_repair(&eng, &req, pws.data(), pws.size(), &fast_io) == LYNX_SUCCESS);

            /* Independently construct raw ranges and run generic A2 coalesce_io_ranges directly! */
            std::vector<lynx_range_t> raw;
            const uint32_t mf = clay_external_to_mother(g, tc.failed);
            const uint32_t gf = mf / g.r;
            const uint32_t uf = mf % g.r;
            std::vector<uint16_t> l2p(g.alpha);
            for (uint32_t h = 0u; h < g.n_real; ++h) {
                if (h == tc.failed) continue;
                REQUIRE(clay_layout_logical_to_phys(g, h, l2p.data(), g.alpha) == LYNX_SUCCESS);
                bool full_h = false;
                if (g.profile == LYNX_CLAY_SHARED16) {
                    const uint32_t mh = clay_external_to_mother(g, h);
                    if (((mh >> 2u) & 1u) == (gf & 1u) && (mh & 3u) == uf) full_h = true;
                }
                for (uint32_t z = 0u; z < g.alpha; ++z) {
                    const uint32_t d = (g.profile == LYNX_CLAY_SHARED16)
                        ? ((z >> (2u * (gf & 1u))) & 3u)
                        : ((z / eng.base.dim_stride[gf]) % g.r);
                    if (full_h || d == uf) {
                        lynx_range_t rr{};
                        rr.node = h;
                        rr.role = LYNX_STORED;
                        rr.off  = static_cast<uint64_t>(l2p[z]) * static_cast<uint64_t>(sub);
                        rr.len  = static_cast<uint64_t>(sub);
                        raw.push_back(rr);
                    }
                }
            }
            lynx_internal::io::CoalesceRequest cin{};
            cin.ranges       = raw.data();
            cin.range_count  = raw.size();
            cin.shard_bytes  = static_cast<uint64_t>(tc.shard_bytes);
            cin.limits       = nullptr;
            const std::size_t cws_need = lynx_internal::io::coalesce_scratch_bytes(raw.size(), 0u, 0u, 0u);
            std::vector<uint8_t> cws(cws_need + 64u);
            const std::uintptr_t cws_a = reinterpret_cast<std::uintptr_t>(cws.data());
            uint8_t* cws_p = cws.data() + ((64u - (cws_a & 63u)) & 63u);
            lynx_internal::io::CoalesceOutputs ref_io{};
            REQUIRE(lynx_internal::io::coalesce_io_ranges(&cin, cws_p, cws_need, &ref_io) == LYNX_STORAGE_TOO_SMALL);
            std::vector<lynx_range_t>  r_ex(ref_io.exact_count);
            std::vector<lynx_source_t> r_src(ref_io.source_count);
            std::vector<lynx_piece_t>  r_map(ref_io.map_count);
            ref_io.exact = r_ex.data();     ref_io.exact_cap   = r_ex.size();
            ref_io.sources = r_src.data();  ref_io.sources_cap = r_src.size();
            ref_io.map = r_map.data();      ref_io.map_cap     = r_map.size();
            REQUIRE(lynx_internal::io::coalesce_io_ranges(&cin, cws_p, cws_need, &ref_io) == LYNX_SUCCESS);

            CHECK(fast_io.exact_count  == ref_io.exact_count);
            CHECK(fast_io.source_count == ref_io.source_count);
            CHECK(fast_io.map_count    == ref_io.map_count);
            CHECK(std::memcmp(&fast_io.stats, &ref_io.stats, sizeof(lynx_internal::io::CoalesceStats)) == 0);
            if (fast_io.exact_count == ref_io.exact_count) {
                CHECK(std::memcmp(f_ex.data(), r_ex.data(), f_ex.size() * sizeof(lynx_range_t)) == 0);
            }
            if (fast_io.source_count == ref_io.source_count) {
                CHECK(std::memcmp(f_src.data(), r_src.data(), f_src.size() * sizeof(lynx_source_t)) == 0);
            }
            if (fast_io.map_count == ref_io.map_count) {
                CHECK(std::memcmp(f_map.data(), r_map.data(), f_map.size() * sizeof(lynx_piece_t)) == 0);
            }

            /* Atomic LYNX_STORAGE_TOO_SMALL zero-mutation check for each output array! */
            for (int which = 0; which < 3; ++which) {
                std::vector<lynx_range_t>  c_ex(fast_io.exact_count);
                std::vector<lynx_source_t> c_src(fast_io.source_count);
                std::vector<lynx_piece_t>  c_map(fast_io.map_count);
                std::memset(c_ex.data(),  0xA1, c_ex.size()  * sizeof(lynx_range_t));
                std::memset(c_src.data(), 0xB2, c_src.size() * sizeof(lynx_source_t));
                std::memset(c_map.data(), 0xC3, c_map.size() * sizeof(lynx_piece_t));
                const std::vector<lynx_range_t>  s_ex  = c_ex;
                const std::vector<lynx_source_t> s_src = c_src;
                const std::vector<lynx_piece_t>  s_map = c_map;

                lynx_internal::io::CoalesceOutputs small_io{};
                small_io.exact       = c_ex.data();
                small_io.exact_cap   = (which == 0) ? (c_ex.size() - 1u) : c_ex.size();
                small_io.sources     = c_src.data();
                small_io.sources_cap = (which == 1) ? (c_src.size() - 1u) : c_src.size();
                small_io.map         = c_map.data();
                small_io.map_cap     = (which == 2) ? (c_map.size() - 1u) : c_map.size();
                CHECK(clay_engine_plan_repair(&eng, &req, pws.data(), pws.size(), &small_io) == LYNX_STORAGE_TOO_SMALL);
                CHECK(small_io.exact_count  == fast_io.exact_count);
                CHECK(small_io.source_count == fast_io.source_count);
                CHECK(small_io.map_count    == fast_io.map_count);
                CHECK(std::memcmp(c_ex.data(),  s_ex.data(),  c_ex.size()  * sizeof(lynx_range_t))  == 0);
                CHECK(std::memcmp(c_src.data(), s_src.data(), c_src.size() * sizeof(lynx_source_t)) == 0);
                CHECK(std::memcmp(c_map.data(), s_map.data(), c_map.size() * sizeof(lynx_piece_t))  == 0);
            }
        }
    }

    /* 8.6 R2 regression suite (P1-1..P1-5 + SIZE_MAX workspace overflow check) */
    {
        /* P1-1 + P1-2: mixed NT + mode-2 batch sfence & null out_nonzero parity across all live ISAs */
        const std::size_t b_lens[] = { 1u, 17u, 64u, 129u, 2048u };
        for (std::size_t blen : b_lens) {
            std::vector<uint8_t> nz_in(blen + 16u, 0u);
            nz_in[1u + blen - 1u] = 0x5Au;
            const uint8_t* zp[1] = { nz_in.data() + 1u };
            const uint8_t  zw[4] = { 1u, 1u, 1u, 1u };

            /* P1-2a: {mode=2 nonzero out_nonzero=nullptr, mode=2 nonzero out_nonzero=&flag} -> flag == 1 on ALL ISAs */
            for (uint32_t nr = 1u; nr <= 4u; ++nr) {
                for (LynxCpuIsa isa : live_isas) {
                    const ClayKernelTable* kt = clay_kernel_table_for_isa(isa);
                    REQUIRE(kt != nullptr);
                    uint32_t flag = 0u;
                    ClayCoupleMatvecR4Args jobs[2]{};
                    for (int ji = 0; ji < 2; ++ji) {
                        jobs[ji].single_ptrs   = zp;
                        jobs[ji].single_w      = zw;
                        jobs[ji].n_single      = 1u;
                        jobs[ji].n_rows        = nr;
                        jobs[ji].coupling_c    = 0x02u;
                        jobs[ji].uncouple_mode = 2u;
                        jobs[ji].out_nonzero   = (ji == 0) ? nullptr : &flag;
                        jobs[ji].len           = blen;
                    }
                    kt->couple_matvec_r4_batch(jobs, 2u);
                    CHECK(flag == 1u);

                    /* P1-2b: non-null first job MUST still early-exit before second job */
                    uint32_t flag0 = 0u;
                    uint32_t flag1 = 0u;
                    jobs[0].out_nonzero = &flag0;
                    jobs[1].out_nonzero = &flag1;
                    kt->couple_matvec_r4_batch(jobs, 2u);
                    CHECK(flag0 == 1u);
                    CHECK(flag1 == 0u);
                }
            }
        }

        /* P1-1: 3-job batch {mode=1/3 aligned NT (2048B), mode=2 nonzero 4-row, mode=0 sentinel} */
        {
            constexpr std::size_t kNtLen = 2048u;
            std::vector<std::vector<uint8_t>> s_in(4u, std::vector<uint8_t>(kNtLen + 64u));
            std::vector<std::vector<uint8_t>> p_in(4u, std::vector<uint8_t>(kNtLen + 64u));
            const uint8_t* sp[4];
            uint8_t sw[16];
            for (uint32_t k = 0u; k < 4u; ++k) {
                rng.fill(s_in[k].data(), s_in[k].size());
                rng.fill(p_in[k].data(), p_in[k].size());
                sp[k] = s_in[k].data() + 1u;
            }
            rng.fill(sw, sizeof(sw));
            std::vector<uint8_t> nz_in(kNtLen + 16u, 0u);
            nz_in[kNtLen - 1u] = 0x33u;
            const uint8_t* nzp[1] = { nz_in.data() };
            const uint8_t  nzw[4] = { 1u, 1u, 1u, 1u };

            for (uint8_t nt_mode : { uint8_t{1u}, uint8_t{3u} }) {
                auto run_mixed = [&](const ClayKernelTable* kt,
                                     std::vector<std::vector<uint8_t>>& nt_outs,
                                     std::vector<uint8_t>& sent_out,
                                     uint32_t& out_nz) {
                    nt_outs.assign(4u, std::vector<uint8_t>(kNtLen + 128u, 0xA5u));
                    sent_out.assign(kNtLen, 0x7Eu);
                    out_nz = 0u;
                    ClayCoupleMatvecR4Args jobs[3]{};
                    jobs[0].single_ptrs   = sp;
                    jobs[0].single_w      = sw;
                    jobs[0].n_single      = 4u;
                    jobs[0].n_rows        = 4u;
                    jobs[0].coupling_c    = 0x07u;
                    jobs[0].uncouple_mode = nt_mode;
                    jobs[0].uf_slot       = 1u;
                    jobs[0].inv_c         = 0x0Au;
                    jobs[0].inv_c_c1      = 0x0Bu;
                    jobs[0].reserved[0]   = 1u; /* Enable aligned NT stores */
                    jobs[0].len           = kNtLen;
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(nt_outs[j].data());
                        const std::size_t off  = (64u - (a & 63u)) & 63u;
                        jobs[0].out_ptrs[j]    = nt_outs[j].data() + off;
                        jobs[0].peer_ptrs[j]   = p_in[j].data() + 1u;
                    }
                    jobs[1].single_ptrs   = nzp;
                    jobs[1].single_w      = nzw;
                    jobs[1].n_single      = 1u;
                    jobs[1].n_rows        = 4u;
                    jobs[1].coupling_c    = 0x02u;
                    jobs[1].uncouple_mode = 2u;
                    jobs[1].out_nonzero   = &out_nz;
                    jobs[1].len           = kNtLen;

                    jobs[2].single_ptrs   = nzp;
                    jobs[2].single_w      = nzw;
                    jobs[2].n_single      = 1u;
                    jobs[2].n_rows        = 1u;
                    jobs[2].coupling_c    = 0x02u;
                    jobs[2].uncouple_mode = 0u;
                    jobs[2].out_ptrs[0]   = sent_out.data();
                    jobs[2].len           = kNtLen;
                    kt->couple_matvec_r4_batch(jobs, 3u);
                };

                std::vector<std::vector<uint8_t>> ref_o;
                std::vector<uint8_t> ref_sent;
                uint32_t ref_nz = 0u;
                run_mixed(ref_kt, ref_o, ref_sent, ref_nz);
                CHECK(ref_nz == 1u);
                for (LynxCpuIsa isa : live_isas) {
                    const ClayKernelTable* kt = clay_kernel_table_for_isa(isa);
                    REQUIRE(kt != nullptr);
                    std::vector<std::vector<uint8_t>> got_o;
                    std::vector<uint8_t> got_sent;
                    uint32_t got_nz = 0u;
                    run_mixed(kt, got_o, got_sent, got_nz);
                    CHECK(got_nz == 1u);
                    CHECK(std::memcmp(got_sent.data(), ref_sent.data(), kNtLen) == 0);
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const std::uintptr_t ra = reinterpret_cast<std::uintptr_t>(ref_o[j].data());
                        const std::size_t ro    = (64u - (ra & 63u)) & 63u;
                        const std::uintptr_t ga = reinterpret_cast<std::uintptr_t>(got_o[j].data());
                        const std::size_t go    = (64u - (ga & 63u)) & 63u;
                        CHECK(std::memcmp(ref_o[j].data() + ro, got_o[j].data() + go, kNtLen) == 0);
                    }
                }
            }
        }

        /* P1-3: aggregate uint64_t logical/physical overflow in 4 KiB default planner fast path */
        if (sizeof(std::size_t) >= 8u) {
            const lynx_config_t cfg = make_cfg(
                LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 16u, 4u, 0u, 0u);
            ClayEnginePlan eng{};
            REQUIRE(clay_engine_init(&cfg, LYNX_ISA_AUTO, &eng) == LYNX_SUCCESS);
            const uint32_t erased4[4] = { 0u, 1u, 2u, 3u };
            std::vector<uint8_t> pws(clay_engine_plan_repair_workspace_bytes(&eng, nullptr, 0u));

            /* Case A: total_logical == 16 * 16 * 2^56 == 2^64 (logical & physical overflow)
             * Case B: total_logical == 2^64 - 256 (fits), total_physical == 16 * align4k(2^60 - 16) == 2^64 */
            const std::size_t ov_subs[2] = {
                static_cast<std::size_t>(UINT64_C(1) << 56),
                static_cast<std::size_t>((UINT64_C(1) << 56) - UINT64_C(1))
            };
            for (std::size_t ov_sub : ov_subs) {
                ClayRepairPlanRequest req{};
                req.erased_nodes    = erased4;
                req.num_erased      = 4u;
                req.request_flags   = 0u;
                req.subpacket_bytes = ov_sub;
                req.limits          = nullptr;

                std::vector<lynx_range_t>  ex(32u);
                std::vector<lynx_source_t> sc(32u);
                std::vector<lynx_piece_t>  mp(32u);
                std::memset(ex.data(), 0x51, ex.size() * sizeof(lynx_range_t));
                std::memset(sc.data(), 0x62, sc.size() * sizeof(lynx_source_t));
                std::memset(mp.data(), 0x73, mp.size() * sizeof(lynx_piece_t));
                const auto ex_snap = ex;
                const auto sc_snap = sc;
                const auto mp_snap = mp;

                lynx_internal::io::CoalesceOutputs io{};
                io.exact        = ex.data();
                io.exact_cap    = ex.size();
                io.sources      = sc.data();
                io.sources_cap  = sc.size();
                io.map          = mp.data();
                io.map_cap      = mp.size();
                io.exact_count  = 77u;
                io.source_count = 88u;
                io.map_count    = 99u;
                CHECK(clay_engine_plan_repair(&eng, &req, pws.data(), pws.size(), &io) == LYNX_OVERFLOW);
                CHECK(io.exact_count  == 77u);
                CHECK(io.source_count == 88u);
                CHECK(io.map_count    == 99u);
                CHECK(std::memcmp(ex.data(), ex_snap.data(), ex.size() * sizeof(lynx_range_t))  == 0);
                CHECK(std::memcmp(sc.data(), sc_snap.data(), sc.size() * sizeof(lynx_source_t)) == 0);
                CHECK(std::memcmp(mp.data(), mp_snap.data(), mp.size() * sizeof(lynx_piece_t))  == 0);
            }
        }

        /* P1-4: validate_single_repair_exact_ranges LYNX_BAD_SLICE precedes LYNX_NEED_MORE_DATA */
        {
            const lynx_config_t cfg = make_cfg(
                LYNX_CLAY_SHARED16, LYNX_LAYOUT_LINEAR, 10u, 4u, 65536u, 0u);
            ClayEnginePlan eng{};
            REQUIRE(clay_engine_init(&cfg, LYNX_ISA_AUTO, &eng) == LYNX_SUCCESS);
            const std::size_t sub = 65536u / static_cast<std::size_t>(eng.base.geom.alpha);
            const uint32_t failed = 0u;

            ClayRepairPlanRequest req{};
            req.erased_nodes    = &failed;
            req.num_erased      = 1u;
            req.subpacket_bytes = sub;
            std::vector<uint8_t> pws(clay_engine_plan_repair_workspace_bytes(&eng, nullptr, 0u));
            lynx_internal::io::CoalesceOutputs io{};
            REQUIRE(clay_engine_plan_repair(&eng, &req, pws.data(), pws.size(), &io) == LYNX_STORAGE_TOO_SMALL);
            std::vector<lynx_range_t>  ex(io.exact_count);
            std::vector<lynx_source_t> sc(io.source_count);
            std::vector<lynx_piece_t>  mp(io.map_count);
            io.exact = ex.data();    io.exact_cap   = ex.size();
            io.sources = sc.data();  io.sources_cap = sc.size();
            io.map = mp.data();      io.map_cap     = mp.size();
            REQUIRE(clay_engine_plan_repair(&eng, &req, pws.data(), pws.size(), &io) == LYNX_SUCCESS);

            std::vector<std::vector<uint8_t>> sbufs(io.source_count);
            std::vector<lynx_ro_t> sviews(io.source_count);
            for (std::size_t i = 0u; i < io.source_count; ++i) {
                sbufs[i].assign(static_cast<std::size_t>(sc[i].len), 0u);
                sviews[i] = { sbufs[i].data(), sbufs[i].size() };
            }
            std::vector<uint8_t> out_rec(65536u, 0u);
            uint8_t* out_ptrs[1] = { out_rec.data() };
            std::vector<uint8_t> rws(
                clay_engine_coalesced_repair_workspace_bytes(&eng, sub, 1u, io.exact_count, 0u, false),
                0xA5u);

            /* Helper 1 requires slots {0, 4, 8, ..., 252}.
             * Replace slot 0 (word 0) with surplus slot 65 (word 1, 65 % 4 == 1):
             * word 0 now has a missing slot while word 1 has a surplus slot -> MUST return LYNX_BAD_SLICE! */
            std::vector<lynx_range_t> ex_bad = ex;
            REQUIRE(ex_bad[0].node == 1u);
            REQUIRE(ex_bad[0].off == 0u);
            REQUIRE(ex_bad[0].len == sub);
            ex_bad[0].off = static_cast<uint64_t>(1u) * static_cast<uint64_t>(sub);
            lynx_internal::io::CoalesceOutputs io_bad = io;
            io_bad.exact = ex_bad.data();
            CHECK(clay_engine_repair_from_coalesced(
                      &eng, &failed, 1u, &io_bad, sviews.data(), sviews.size(),
                      out_ptrs, sub, nullptr, nullptr, rws.data(), rws.size()) == LYNX_BAD_SLICE);

            /* Missing slot 0 with NO surplus slot anywhere -> MUST return LYNX_NEED_MORE_DATA! */
            lynx_internal::io::CoalesceOutputs io_miss = io;
            io_miss.exact       = ex.data() + 1u;
            io_miss.exact_count = ex.size() - 1u;
            CHECK(clay_engine_repair_from_coalesced(
                      &eng, &failed, 1u, &io_miss, sviews.data(), sviews.size(),
                      out_ptrs, sub, nullptr, nullptr, rws.data(), rws.size()) == LYNX_NEED_MORE_DATA);
        }

        /* P1-5: static + dynamic layouts (HELPER_MINIMAX 10+4/11+4 & HOT_GROUP) MUST NOT mutate workspace on validation failure */
        {
            struct DynCase {
                LynxLayout layout;
                uint32_t   k;
                uint32_t   param;
            };
            const DynCase dyn_cases[2] = {
                { LYNX_LAYOUT_LINEAR,        10u, 0u },
                { LYNX_LAYOUT_SHARED_ROTATE, 16u, 0u }
            };
            for (int li = 0; li < 2; ++li) {
                const lynx_config_t cfg = make_cfg(
                    LYNX_CLAY_SHARED16, dyn_cases[li].layout, dyn_cases[li].k, 4u, 65536u, dyn_cases[li].param);
                ClayEnginePlan eng{};
                REQUIRE(clay_engine_init(&cfg, LYNX_ISA_AUTO, &eng) == LYNX_SUCCESS);
                CHECK(clay_layout_static_l2p(eng.base.geom, 0u) != nullptr);
                const std::size_t sub = 65536u / static_cast<std::size_t>(eng.base.geom.alpha);
                const uint32_t failed = 0u;

                ClayRepairPlanRequest req{};
                req.erased_nodes    = &failed;
                req.num_erased      = 1u;
                req.subpacket_bytes = sub;
                std::vector<uint8_t> pws(clay_engine_plan_repair_workspace_bytes(&eng, nullptr, 0u));
                lynx_internal::io::CoalesceOutputs io{};
                REQUIRE(clay_engine_plan_repair(&eng, &req, pws.data(), pws.size(), &io) == LYNX_STORAGE_TOO_SMALL);
                std::vector<lynx_range_t>  ex(io.exact_count);
                std::vector<lynx_source_t> sc(io.source_count);
                std::vector<lynx_piece_t>  mp(io.map_count);
                io.exact = ex.data();    io.exact_cap   = ex.size();
                io.sources = sc.data();  io.sources_cap = sc.size();
                io.map = mp.data();      io.map_cap     = mp.size();
                REQUIRE(clay_engine_plan_repair(&eng, &req, pws.data(), pws.size(), &io) == LYNX_SUCCESS);

                std::vector<std::vector<uint8_t>> sbufs(io.source_count);
                std::vector<lynx_ro_t> sviews(io.source_count);
                for (std::size_t i = 0u; i < io.source_count; ++i) {
                    sbufs[i].assign(static_cast<std::size_t>(sc[i].len), 0u);
                    sviews[i] = { sbufs[i].data(), sbufs[i].size() };
                }
                std::vector<uint8_t> out_rec(65536u, 0u);
                uint8_t* out_ptrs[1] = { out_rec.data() };
                const std::size_t ws_sz = clay_engine_coalesced_repair_workspace_bytes(
                    &eng, sub, 1u, io.exact_count, 0u, false);
                std::vector<uint8_t> rws(ws_sz, 0xC7u);
                const std::vector<uint8_t> rws_snap = rws;

                /* Missing exact range -> LYNX_NEED_MORE_DATA with 0 bytes written to workspace */
                lynx_internal::io::CoalesceOutputs io_miss = io;
                io_miss.exact_count = ex.size() - 1u;
                CHECK(clay_engine_repair_from_coalesced(
                          &eng, &failed, 1u, &io_miss, sviews.data(), sviews.size(),
                          out_ptrs, sub, nullptr, nullptr, rws.data(), rws.size()) == LYNX_NEED_MORE_DATA);
                CHECK(std::memcmp(rws.data(), rws_snap.data(), rws.size()) == 0);

                /* Duplicate exact range -> LYNX_BAD_SLICE with 0 bytes written to workspace */
                std::vector<lynx_range_t> ex_dup = ex;
                ex_dup.push_back(ex[0]);
                lynx_internal::io::CoalesceOutputs io_dup = io;
                io_dup.exact       = ex_dup.data();
                io_dup.exact_count = ex_dup.size();
                io_dup.exact_cap   = ex_dup.size();
                CHECK(clay_engine_repair_from_coalesced(
                          &eng, &failed, 1u, &io_dup, sviews.data(), sviews.size(),
                          out_ptrs, sub, nullptr, nullptr, rws.data(), rws.size()) == LYNX_BAD_SLICE);
                CHECK(std::memcmp(rws.data(), rws_snap.data(), rws.size()) == 0);

                /* Bad map[] piece -> LYNX_BAD_SLICE with 0 bytes written to workspace */
                std::vector<lynx_piece_t> mp_bad = mp;
                mp_bad[0].len = 0u;
                lynx_internal::io::CoalesceOutputs io_mbad = io;
                io_mbad.map = mp_bad.data();
                CHECK(clay_engine_repair_from_coalesced(
                          &eng, &failed, 1u, &io_mbad, sviews.data(), sviews.size(),
                          out_ptrs, sub, nullptr, nullptr, rws.data(), rws.size()) == LYNX_BAD_SLICE);
                CHECK(std::memcmp(rws.data(), rws_snap.data(), rws.size()) == 0);
            }
        }

        /* Optional P2 (#2833): SIZE_MAX workspace_bytes in repair_single returns LYNX_OVERFLOW cleanly */
        {
            const lynx_config_t cfg = make_cfg(
                LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, 10u, 4u, 65536u, 0u);
            ClayEnginePlan eng{};
            REQUIRE(clay_engine_init(&cfg, LYNX_ISA_AUTO, &eng) == LYNX_SUCCESS);
            const std::size_t sub = 65536u / static_cast<std::size_t>(eng.base.geom.alpha);
            std::vector<uint8_t> out_rec(65536u, 0u);
            uint8_t dummy_ws[64]{};
            const uint8_t* hshards[14]{};
            CHECK(clay_engine_repair_single_shards(
                      &eng, 0u, hshards, out_rec.data(), sub,
                      dummy_ws, SIZE_MAX) == LYNX_OVERFLOW);
        }
    }
}

/* ========================================================================== */
/*  Suite 9: Cycle-2 fast paths, consteval tables, 1-pass planner & guards    */
/* ========================================================================== */

void suite_10_shared16_fused_pair_q4_dispatch(const std::vector<LynxCpuIsa>& live_isas) {
    /*
     * Differential multi-ISA coverage for Clay101 (LYNX_CLAY_SHARED16, alpha == 16)
     * grouped stage-1 fused tail dispatch (encode_fused_pair_q4: subpacket strip len <= 256 B),
     * including small full shards (subpacket_bytes in {1, 17, 64, 128, 192, 256}) and
     * multi-strip tail subpackets (subpacket_bytes == 2304 = 2048 + 256) across encode,
     * verify (clean + corrupted), and multi-erasure decode.
     */
    const uint32_t k_list[] = {10u, 16u};
    const std::size_t sub_list[] = {1u, 17u, 64u, 128u, 192u, 256u, 384u, 2304u};
    XorShift64 rng(0x516A2E16F05ED101ULL);

    for (uint32_t k : k_list) {
        const lynx_config_t cfg = make_cfg(LYNX_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE, k, 4u);
        ClayEnginePlan eng_ref{};
        REQUIRE(clay_engine_init(&cfg, LYNX_ISA_SCALAR, &eng_ref) == LYNX_SUCCESS);
        const uint32_t alpha = eng_ref.base.geom.alpha;
        REQUIRE(alpha == 16u);
        const uint32_t n = k + 4u;

        for (std::size_t sub_b : sub_list) {
            const std::size_t shard_bytes = static_cast<std::size_t>(alpha) * sub_b;
            std::vector<std::vector<uint8_t>> shards_ref(n, std::vector<uint8_t>(shard_bytes));
            std::vector<const uint8_t*> d_ptrs(k);
            std::vector<uint8_t*> p_ref_ptrs(4u);
            for (uint32_t i = 0u; i < k; ++i) {
                rng.fill(shards_ref[i].data(), shard_bytes);
                d_ptrs[i] = shards_ref[i].data();
            }
            for (uint32_t p = 0u; p < 4u; ++p) {
                p_ref_ptrs[p] = shards_ref[k + p].data();
            }

            std::vector<uint8_t> ws_enc_ref(clay_engine_workspace_bytes(&eng_ref, CLAY_ENGINE_OP_ENCODE, 0u));
            REQUIRE(clay_engine_encode(
                        &eng_ref, d_ptrs.data(), p_ref_ptrs.data(),
                        sub_b, ws_enc_ref.data(), ws_enc_ref.size()) == LYNX_SUCCESS);

            std::vector<const uint8_t*> all_const_ref(n);
            for (uint32_t idx = 0u; idx < n; ++idx) {
                all_const_ref[idx] = shards_ref[idx].data();
            }

            for (LynxCpuIsa isa : live_isas) {
                ClayEnginePlan eng{};
                REQUIRE(clay_engine_init(&cfg, isa, &eng) == LYNX_SUCCESS);

                /* 1. Encode via fused_pair_q4 tail uncouple (fuse_unc). */
                std::vector<std::vector<uint8_t>> got_p(4u, std::vector<uint8_t>(shard_bytes, 0xA5u));
                std::vector<uint8_t*> gp(4u);
                for (uint32_t p = 0u; p < 4u; ++p) {
                    gp[p] = got_p[p].data();
                }
                std::vector<uint8_t> ws_enc(clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_ENCODE, 0u));
                CHECK(clay_engine_encode(
                          &eng, d_ptrs.data(), gp.data(),
                          sub_b, ws_enc.data(), ws_enc.size()) == LYNX_SUCCESS);
                for (uint32_t p = 0u; p < 4u; ++p) {
                    CHECK(got_p[p] == shards_ref[k + p]);
                }

                /* 2. Verify stripe via fused_pair_q4 tail verify (fuse_ver): clean + tampered. */
                std::vector<uint8_t> ws_ver(clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_VERIFY, 0u));
                CHECK(clay_engine_verify_stripe(
                          &eng, all_const_ref.data(),
                          sub_b, nullptr, ws_ver.data(), ws_ver.size()) == LYNX_SUCCESS);

                for (uint32_t tp = 0u; tp < 4u; ++tp) {
                    std::vector<uint8_t> bad_par = shards_ref[k + tp];
                    bad_par[shard_bytes - 1u] ^= 0x01u;
                    std::vector<const uint8_t*> all_bad = all_const_ref;
                    all_bad[k + tp] = bad_par.data();
                    CHECK(clay_engine_verify_stripe(
                              &eng, all_bad.data(),
                              sub_b, nullptr, ws_ver.data(), ws_ver.size()) == LYNX_DATA_CORRUPTED);
                }

                /* 3. Multi-erasure decode (data + parity & parity-only). */
                const uint32_t erasures_cases[2][4] = {
                    {0u, k - 1u, k, k + 3u},
                    {k, k + 1u, k + 2u, k + 3u},
                };
                for (const auto& er : erasures_cases) {
                    std::vector<const uint8_t*> avail(n);
                    for (uint32_t idx = 0u; idx < n; ++idx) {
                        avail[idx] = shards_ref[idx].data();
                    }
                    std::vector<std::vector<uint8_t>> rec(4u, std::vector<uint8_t>(shard_bytes, 0x5Au));
                    uint8_t* out_ptrs[4]{};
                    for (uint32_t e = 0u; e < 4u; ++e) {
                        avail[er[e]] = nullptr;
                        out_ptrs[e]  = rec[e].data();
                    }
                    std::vector<uint8_t> ws_dec(clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_DECODE, 0u));
                    CHECK(clay_engine_decode(
                              &eng, er, 4u, avail.data(), out_ptrs,
                              sub_b, ws_dec.data(), ws_dec.size()) == LYNX_SUCCESS);
                    for (uint32_t e = 0u; e < 4u; ++e) {
                        CHECK(rec[e] == shards_ref[er[e]]);
                    }
                }
            }
        }
    }
}

void suite_9_cycle2_regression_and_fastpaths(const std::vector<LynxCpuIsa>& live_isas) {
    std::printf("[Suite 9] Cycle-2 SHARED16 single-group decode, small-len kernels, 1-pass ctz64 planner & fused guards...\n");
    XorShift64 rng(UINT64_C(0xC2C1A7F00D512009));

    /* [C2-1] SHARED16 decode_single_group_q4_fast: 1..4 erasures inside every group 0..t-1 across all live ISAs. */
    {
        struct S16Case {
            uint32_t   k;
            LynxLayout layout;
            std::size_t sub;
        };
        const S16Case cases[] = {
            {  6u, LYNX_LAYOUT_SHARED_ROTATE,   64u },
            { 10u, LYNX_LAYOUT_SHARED_ROTATE,   32u },
            { 10u, LYNX_LAYOUT_SHARED_ROTATE, 4096u },
            { 16u, LYNX_LAYOUT_SHARED_ROTATE,  256u },
            { 16u, LYNX_LAYOUT_LINEAR,          64u },
            { 20u, LYNX_LAYOUT_SHARED_ROTATE,   64u },
        };
        for (const S16Case& sc : cases) {
            const uint32_t n = sc.k + 4u;
            const std::size_t sb = sc.sub * 16u;
            const lynx_config_t cfg = make_cfg(
                LYNX_PROFILE_CLAY_SHARED16, sc.layout, sc.k, 4u, 0u, 0u);
            ClayEnginePlan ref_eng{};
            REQUIRE(clay_engine_init(&cfg, LYNX_ISA_SCALAR, &ref_eng) == LYNX_SUCCESS);

            std::vector<std::vector<uint8_t>> shards(n, std::vector<uint8_t>(sb, 0u));
            std::vector<const uint8_t*> dptrs(sc.k);
            std::vector<uint8_t*> pptrs(4u);
            for (uint32_t i = 0u; i < sc.k; ++i) {
                rng.fill(shards[i].data(), sb);
                dptrs[i] = shards[i].data();
            }
            for (uint32_t p = 0u; p < 4u; ++p) {
                pptrs[p] = shards[sc.k + p].data();
            }
            std::vector<uint8_t> ews(clay_engine_workspace_bytes(&ref_eng, CLAY_ENGINE_OP_ENCODE, 0u));
            REQUIRE(clay_engine_encode(&ref_eng, dptrs.data(), pptrs.data(), sc.sub, ews.data(), ews.size()) == LYNX_SUCCESS);

            const ClayGeometry& g = ref_eng.base.geom;
            std::vector<std::vector<uint32_t>> grp_nodes(g.t);
            for (uint32_t ext = 0u; ext < n; ++ext) {
                const uint32_t m = clay_external_to_mother(g, ext);
                grp_nodes[m >> 2u].push_back(ext);
            }
            std::vector<const uint8_t*> all_ptrs(n);
            for (uint32_t i = 0u; i < n; ++i) {
                all_ptrs[i] = shards[i].data();
            }

            for (LynxCpuIsa isa : live_isas) {
                ClayEnginePlan eng{};
                REQUIRE(clay_engine_init(&cfg, isa, &eng) == LYNX_SUCCESS);
                const std::size_t dws_b = clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_DECODE, 0u);
                std::vector<uint8_t> dws(dws_b);

                /* Also verify cross-ISA encode parity for small & 64K subpackets. */
                std::vector<std::vector<uint8_t>> par_cmp(4u, std::vector<uint8_t>(sb, 0x5Au));
                std::vector<uint8_t*> par_cmp_p(4u);
                for (uint32_t p = 0u; p < 4u; ++p) par_cmp_p[p] = par_cmp[p].data();
                std::vector<uint8_t> ews_i(clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_ENCODE, 0u));
                REQUIRE(clay_engine_encode(&eng, dptrs.data(), par_cmp_p.data(), sc.sub, ews_i.data(), ews_i.size()) == LYNX_SUCCESS);
                for (uint32_t p = 0u; p < 4u; ++p) {
                    CHECK(par_cmp[p] == shards[sc.k + p]);
                }

                for (uint32_t grp = 0u; grp < g.t; ++grp) {
                    const std::vector<uint32_t>& gn = grp_nodes[grp];
                    const uint32_t max_mask = (UINT32_C(1) << static_cast<uint32_t>(gn.size())) - 1u;
                    for (uint32_t mask = 1u; mask <= max_mask; ++mask) {
                        uint32_t er[4]{};
                        uint32_t cnt = 0u;
                        std::vector<const uint8_t*> in_p = all_ptrs;
                        for (uint32_t bit = 0u; bit < static_cast<uint32_t>(gn.size()); ++bit) {
                            if (((mask >> bit) & 1u) != 0u) {
                                er[cnt] = gn[bit];
                                in_p[er[cnt]] = nullptr;
                                ++cnt;
                            }
                        }
                        std::vector<std::vector<uint8_t>> rec(cnt, std::vector<uint8_t>(sb, 0xEEu));
                        uint8_t* out_p[4]{};
                        for (uint32_t e = 0u; e < cnt; ++e) {
                            out_p[e] = rec[e].data();
                        }
                        CHECK(clay_engine_decode(&eng, er, cnt, in_p.data(), out_p, sc.sub, dws.data(), dws.size()) == LYNX_SUCCESS);
                        for (uint32_t e = 0u; e < cnt; ++e) {
                            CHECK(rec[e] == shards[er[e]]);
                        }
                    }
                }
            }
        }
    }

    /* [C2-2] Direct SCALAR oracle verification + small-len (16/32/64B) & mixed-NT batch cross-ISA parity. */
    {
        const ClayKernelTable* skt = clay_kernel_table_for_isa(LYNX_ISA_SCALAR);
        REQUIRE(skt != nullptr);
        const std::size_t lens[] = { 1u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 128u, 256u, 2048u };
        for (std::size_t len : lens) {
            /* 1) Verify consteval kClayScalarMul + scalar_apply_u64 against bit-by-bit oracle_gf256_mul. */
            std::vector<uint8_t> a(len), b(len), oa(len), ob(len), ra(len), rb(len);
            rng.fill(a.data(), len);
            rng.fill(b.data(), len);
            const uint8_t c_vals[] = { 0x00u, 0x01u, 0x02u, 0x03u, 0x5Du, 0xFFu };
            for (uint8_t cv : c_vals) {
                for (std::size_t i = 0u; i < len; ++i) {
                    const uint8_t t = oracle_gf256_mul(cv, static_cast<uint8_t>(a[i] ^ b[i]));
                    ra[i] = static_cast<uint8_t>(a[i] ^ t);
                    rb[i] = static_cast<uint8_t>(b[i] ^ t);
                }
                skt->couple_pair(oa.data(), ob.data(), a.data(), b.data(), cv, len);
                CHECK(oa == ra && ob == rb);
                for (LynxCpuIsa isa : live_isas) {
                    const ClayKernelTable* kt = clay_kernel_table_for_isa(isa);
                    std::fill(oa.begin(), oa.end(), 0xAAu);
                    std::fill(ob.begin(), ob.end(), 0x55u);
                    kt->couple_pair(oa.data(), ob.data(), a.data(), b.data(), cv, len);
                    CHECK(oa == ra && ob == rb);
                }
            }

            /* 2) Mixed NT (reserved[0]=1 aligned) + non-NT jobs in clay_couple_matvec_r4_batch modes 1 & 3. */
            constexpr std::size_t kBufAlign = 64u;
            const std::size_t stride = ((len + kBufAlign - 1u) / kBufAlign) * kBufAlign + kBufAlign;
            std::vector<uint8_t> pool(stride * 24u + kBufAlign, 0u);
            rng.fill(pool.data(), pool.size());
            const std::uintptr_t base_addr = (reinterpret_cast<std::uintptr_t>(pool.data()) + (kBufAlign - 1u)) & ~std::uintptr_t{kBufAlign - 1u};
            uint8_t* const aligned_base = reinterpret_cast<uint8_t*>(base_addr);

            const uint8_t* singles[3] = { aligned_base + 0u * stride, aligned_base + 1u * stride, aligned_base + 2u * stride };
            const uint8_t* pa_arr[2]  = { aligned_base + 3u * stride, aligned_base + 4u * stride };
            const uint8_t* pb_arr[2]  = { aligned_base + 5u * stride, aligned_base + 6u * stride };
            const uint8_t* peers[4]   = { aligned_base + 7u * stride, nullptr, aligned_base + 8u * stride, aligned_base + 9u * stride };
            const uint8_t  sw[12]     = { 0x01u, 0x02u, 0x00u, 0x7Bu, 0x13u, 0x01u, 0x8Eu, 0x42u, 0x00u, 0x55u, 0x99u, 0x01u };
            const uint8_t  pw[8]      = { 0x3Au, 0x00u, 0x01u, 0xC4u, 0x77u, 0xE1u, 0x02u, 0x19u };

            std::vector<uint8_t> ref_out(stride * 8u + kBufAlign, 0x33u);
            const std::uintptr_t ro_addr = (reinterpret_cast<std::uintptr_t>(ref_out.data()) + (kBufAlign - 1u)) & ~std::uintptr_t{kBufAlign - 1u};
            uint8_t* const ro_base = reinterpret_cast<uint8_t*>(ro_addr);

            auto build_jobs = [&](uint8_t* out_base, ClayCoupleMatvecR4Args jobs[2]) {
                std::memset(jobs, 0, sizeof(ClayCoupleMatvecR4Args) * 2u);
                /* Job 0: mode 1, reserved[0]=1 (NT eligible when len>=2048 and 64B aligned) */
                jobs[0].single_ptrs   = singles;
                jobs[0].single_w      = sw;
                jobs[0].n_single      = 3u;
                jobs[0].pair_a        = pa_arr;
                jobs[0].pair_b        = pb_arr;
                jobs[0].pair_w        = pw;
                jobs[0].n_pair        = 2u;
                jobs[0].len           = len;
                jobs[0].n_rows        = 4u;
                jobs[0].coupling_c    = 0x02u;
                jobs[0].uncouple_mode = 1u;
                jobs[0].uf_slot       = 1u;
                jobs[0].inv_c         = 0x8Du;
                jobs[0].inv_c_c1      = 0x8Cu;
                jobs[0].reserved[0]   = 1u;
                for (uint32_t r = 0u; r < 4u; ++r) {
                    jobs[0].peer_ptrs[r] = peers[r];
                    jobs[0].out_ptrs[r]  = out_base + static_cast<std::size_t>(r) * stride;
                }
                /* Job 1: mode 3, reserved[0]=0 (non-NT in same batch!) */
                static const uint8_t* m3_in[4];
                m3_in[0] = aligned_base + 10u * stride;
                m3_in[1] = aligned_base + 11u * stride;
                m3_in[2] = aligned_base + 12u * stride;
                m3_in[3] = aligned_base + 13u * stride;
                jobs[1].single_ptrs   = m3_in;
                jobs[1].len           = len;
                jobs[1].n_rows        = 4u;
                jobs[1].uncouple_mode = 3u;
                jobs[1].uf_slot       = 1u;
                jobs[1].inv_c         = 0x8Du;
                jobs[1].inv_c_c1      = 0x8Cu;
                jobs[1].reserved[0]   = 0u;
                for (uint32_t r = 0u; r < 4u; ++r) {
                    jobs[1].peer_ptrs[r] = peers[r];
                    jobs[1].out_ptrs[r]  = out_base + static_cast<std::size_t>(4u + r) * stride;
                }
            };

            ClayCoupleMatvecR4Args ref_jobs[2];
            build_jobs(ro_base, ref_jobs);
            skt->couple_matvec_r4_batch(ref_jobs, 2u);

            std::vector<uint8_t> cmp_out(stride * 8u + kBufAlign, 0xCCu);
            const std::uintptr_t co_addr = (reinterpret_cast<std::uintptr_t>(cmp_out.data()) + (kBufAlign - 1u)) & ~std::uintptr_t{kBufAlign - 1u};
            uint8_t* const co_base = reinterpret_cast<uint8_t*>(co_addr);

            for (LynxCpuIsa isa : live_isas) {
                const ClayKernelTable* kt = clay_kernel_table_for_isa(isa);
                std::fill(cmp_out.begin(), cmp_out.end(), 0xCCu);
                ClayCoupleMatvecR4Args cmp_jobs[2];
                build_jobs(co_base, cmp_jobs);
                kt->couple_matvec_r4_batch(cmp_jobs, 2u);
                for (uint32_t r = 0u; r < 8u; ++r) {
                    CHECK(std::memcmp(ro_base + r * stride, co_base + r * stride, len) == 0);
                    /* Tail canary guard: bytes [len, stride) must remain untouched 0xCC. */
                    bool tail_ok = true;
                    for (std::size_t ti = len; ti < stride; ++ti) {
                        if (co_base[r * stride + ti] != 0xCCu) {
                            tail_ok = false;
                            break;
                        }
                    }
                    CHECK(tail_ok);
                }
            }
        }

        /* 3) Mixed-mode 8-job batch verifying P1-2 (ji+6 lookahead guard) & P1-3 (uf_slot / inactive out_ptrs). */
        {
            constexpr std::size_t mlen = 64u;
            std::vector<uint8_t> inbuf(mlen * 8u);
            rng.fill(inbuf.data(), inbuf.size());
            const uint8_t* m3_s[4] = { inbuf.data(), inbuf.data() + mlen, inbuf.data() + 2u * mlen, inbuf.data() + 3u * mlen };
            const uint8_t* m0_s[1] = { inbuf.data() + 4u * mlen };
            const uint8_t  m0_w[4] = { 0x3Bu, 0x71u, 0x00u, 0x00u };
            const uint8_t* peer_good = inbuf.data() + 5u * mlen;
            const uint8_t* const poison_ptr = reinterpret_cast<const uint8_t*>(static_cast<std::uintptr_t>(0xDEAD0000ULL));

            std::vector<uint8_t> ref_b(8u * 4u * mlen, 0x44u);
            std::vector<uint8_t> cmp_b(8u * 4u * mlen, 0x44u);
            auto make_mixed = [&](uint8_t* base, ClayCoupleMatvecR4Args jb[8]) {
                std::memset(jb, 0, sizeof(ClayCoupleMatvecR4Args) * 8u);
                for (std::size_t i = 0u; i < 6u; ++i) {
                    jb[i].single_ptrs   = m3_s;
                    jb[i].len           = mlen;
                    jb[i].n_rows        = 4u;
                    jb[i].uncouple_mode = 3u;
                    jb[i].uf_slot       = static_cast<uint8_t>(i & 3u);
                    jb[i].inv_c         = 0x8Du;
                    jb[i].inv_c_c1      = 0x8Cu;
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        jb[i].peer_ptrs[r] = (r == jb[i].uf_slot) ? poison_ptr : peer_good;
                        jb[i].out_ptrs[r]  = base + (i * 4u + r) * mlen;
                    }
                }
                /* Job 6 (reached by ji=0 + 6 lookahead): mode 0, n_rows=2, poisoned peer_ptrs & inactive out_ptrs[2..3]. */
                jb[6].single_ptrs   = m0_s;
                jb[6].single_w      = m0_w;
                jb[6].n_single      = 1u;
                jb[6].len           = mlen;
                jb[6].n_rows        = 2u;
                jb[6].uncouple_mode = 0u;
                jb[6].out_ptrs[0]   = base + (6u * 4u + 0u) * mlen;
                jb[6].out_ptrs[1]   = base + (6u * 4u + 1u) * mlen;
                jb[6].out_ptrs[2]   = reinterpret_cast<uint8_t*>(static_cast<std::uintptr_t>(0xBEEF0000ULL));
                jb[6].out_ptrs[3]   = reinterpret_cast<uint8_t*>(static_cast<std::uintptr_t>(0xBEEF0000ULL));
                for (uint32_t r = 0u; r < 4u; ++r) jb[6].peer_ptrs[r] = poison_ptr;
                /* Job 7 (reached by ji=1 + 6 lookahead): mode 1, poisoned peer_ptrs[uf_slot] (tests P1-3 scalar + P1-2). */
                jb[7].single_ptrs   = m0_s;
                jb[7].single_w      = m0_w;
                jb[7].n_single      = 1u;
                jb[7].len           = mlen;
                jb[7].n_rows        = 4u;
                jb[7].uncouple_mode = 1u;
                jb[7].uf_slot       = 2u;
                jb[7].inv_c         = 0x8Du;
                jb[7].inv_c_c1      = 0x8Cu;
                for (uint32_t r = 0u; r < 4u; ++r) {
                    jb[7].peer_ptrs[r] = (r == 2u) ? poison_ptr : peer_good;
                    jb[7].out_ptrs[r]  = base + (7u * 4u + r) * mlen;
                }
            };
            ClayCoupleMatvecR4Args rj[8];
            make_mixed(ref_b.data(), rj);
            skt->couple_matvec_r4_batch(rj, 8u);
            for (LynxCpuIsa isa : live_isas) {
                const ClayKernelTable* kt = clay_kernel_table_for_isa(isa);
                std::fill(cmp_b.begin(), cmp_b.end(), 0x44u);
                ClayCoupleMatvecR4Args cj[8];
                make_mixed(cmp_b.data(), cj);
                kt->couple_matvec_r4_batch(cj, 8u);
                CHECK(cmp_b == ref_b);
            }
        }
    }

    /* [C2-3] 1-pass ctz64 zero-copy plan_repair vs tight-cap 2-pass vs general A2 coalescer (bit-exact across all layouts!). */
    {
        struct PlanCase {
            LynxProfile profile;
            LynxLayout  layout;
            uint32_t    k;
            uint32_t    param;
            uint64_t    shard_b;
        };
        const PlanCase pcases[] = {
            { LYNX_PROFILE_CLAY_SHARED16, LYNX_LAYOUT_LINEAR,          6u, 0u,  16384u },
            { LYNX_PROFILE_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE,   6u, 0u,  65536u },
            { LYNX_PROFILE_CLAY_SHARED16, LYNX_LAYOUT_LINEAR,         10u, 0u,  16384u },
            { LYNX_PROFILE_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE,  12u, 0u,  65536u },
            { LYNX_PROFILE_CLAY_SHARED16, LYNX_LAYOUT_LINEAR,         16u, 0u,  16384u },
            { LYNX_PROFILE_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE,  20u, 0u,  65536u },
            { LYNX_PROFILE_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE,  10u, 0u,  65536u },
            { LYNX_PROFILE_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE,  16u, 0u, 262144u },
        };
        for (const PlanCase& pc : pcases) {
            const lynx_config_t cfg = make_cfg(pc.profile, pc.layout, pc.k, 4u, pc.shard_b, pc.param);
            ClayEnginePlan eng{};
            REQUIRE(clay_engine_init(&cfg, LYNX_ISA_AUTO, &eng) == LYNX_SUCCESS);
            const uint32_t n = eng.base.geom.n_real;
            const std::size_t sub = static_cast<std::size_t>(pc.shard_b) / static_cast<std::size_t>(eng.base.geom.alpha);
            const std::size_t max_raw = static_cast<std::size_t>(n) * static_cast<std::size_t>(eng.base.geom.alpha);
            std::vector<uint8_t> pws(clay_engine_plan_repair_workspace_bytes(&eng, nullptr, 0u));

            /* Verify targets spanning every group & parity position. */
            const uint32_t targets[] = { 0u, 1u, 3u, n / 2u, pc.k, n - 1u };
            for (uint32_t t : targets) {
                ClayRepairPlanRequest req{};
                req.erased_nodes    = &t;
                req.num_erased      = 1u;
                req.subpacket_bytes = sub;

                /* (A) Full worst-case capacity -> exercises 1-pass ctz64 zero-copy direct fast path! */
                std::vector<lynx_range_t>  exA(max_raw);
                std::vector<lynx_source_t> scA(max_raw);
                std::vector<lynx_piece_t>  mpA(max_raw);
                lynx_internal::io::CoalesceOutputs ioA{};
                ioA.exact = exA.data();    ioA.exact_cap   = exA.size();
                ioA.sources = scA.data();  ioA.sources_cap = scA.size();
                ioA.map = mpA.data();      ioA.map_cap     = mpA.size();
                REQUIRE(clay_engine_plan_repair(&eng, &req, pws.data(), pws.size(), &ioA) == LYNX_SUCCESS);

                /* (B) Exact tight capacity -> bypasses 1-pass direct gate, hits original 2-pass coalescer! */
                std::vector<lynx_range_t>  exB(ioA.exact_count);
                std::vector<lynx_source_t> scB(ioA.source_count);
                std::vector<lynx_piece_t>  mpB(ioA.map_count);
                lynx_internal::io::CoalesceOutputs ioB{};
                ioB.exact = exB.data();    ioB.exact_cap   = exB.size();
                ioB.sources = scB.data();  ioB.sources_cap = scB.size();
                ioB.map = mpB.data();      ioB.map_cap     = mpB.size();
                REQUIRE(clay_engine_plan_repair(&eng, &req, pws.data(), pws.size(), &ioB) == LYNX_SUCCESS);

                /* (C) Explicit default 4 KiB limits -> forces generic A2 coalesce_io_ranges! */
                lynx_io_limits_t lim{};
                lim.struct_size  = static_cast<uint32_t>(sizeof(lim));
                lim.policy       = LYNX_IO_MIN_BYTES;
                lim.sector_bytes = 4096u;
                ClayRepairPlanRequest reqC = req;
                reqC.limits = &lim;
                std::vector<uint8_t> pwsC(clay_engine_plan_repair_workspace_bytes(&eng, &lim, 0u));
                std::vector<lynx_range_t>  exC(max_raw);
                std::vector<lynx_source_t> scC(max_raw);
                std::vector<lynx_piece_t>  mpC(max_raw);
                lynx_internal::io::CoalesceOutputs ioC{};
                ioC.exact = exC.data();    ioC.exact_cap   = exC.size();
                ioC.sources = scC.data();  ioC.sources_cap = scC.size();
                ioC.map = mpC.data();      ioC.map_cap     = mpC.size();
                REQUIRE(clay_engine_plan_repair(&eng, &reqC, pwsC.data(), pwsC.size(), &ioC) == LYNX_SUCCESS);

                /* Assert 100% bit-exact equality across (A), (B), and (C)! */
                CHECK(ioA.exact_count == ioB.exact_count && ioA.exact_count == ioC.exact_count);
                CHECK(ioA.source_count == ioB.source_count && ioA.source_count == ioC.source_count);
                CHECK(ioA.map_count == ioB.map_count && ioA.map_count == ioC.map_count);
                CHECK(std::memcmp(exA.data(), exB.data(), ioA.exact_count * sizeof(lynx_range_t)) == 0);
                CHECK(std::memcmp(exA.data(), exC.data(), ioA.exact_count * sizeof(lynx_range_t)) == 0);
                CHECK(std::memcmp(scA.data(), scB.data(), ioA.source_count * sizeof(lynx_source_t)) == 0);
                CHECK(std::memcmp(scA.data(), scC.data(), ioA.source_count * sizeof(lynx_source_t)) == 0);
                CHECK(std::memcmp(mpA.data(), mpB.data(), ioA.map_count * sizeof(lynx_piece_t)) == 0);
                CHECK(std::memcmp(mpA.data(), mpC.data(), ioA.map_count * sizeof(lynx_piece_t)) == 0);
                CHECK(std::memcmp(&ioA.stats, &ioB.stats, sizeof(ioA.stats)) == 0);
                CHECK(std::memcmp(&ioA.stats, &ioC.stats, sizeof(ioA.stats)) == 0);
            }
        }
    }

    /* [C2-4] Fused 1-pass validate_single_repair_exact_ranges + all_whole_shard & adversarial non-bypass tests. */
    {
        const LynxLayout test_lays[2] = { LYNX_LAYOUT_LINEAR, LYNX_LAYOUT_SHARED_ROTATE };
        for (LynxLayout lay : test_lays) {
            constexpr uint32_t k = 16u;
            constexpr uint32_t n = 20u;
            constexpr std::size_t sb = 4096u;
            const lynx_config_t cfg = make_cfg(LYNX_PROFILE_CLAY_SHARED16, lay, k, 4u, sb, 0u);
            ClayEnginePlan eng{};
            REQUIRE(clay_engine_init(&cfg, LYNX_ISA_AUTO, &eng) == LYNX_SUCCESS);
            const std::size_t sub = sb / static_cast<std::size_t>(eng.base.geom.alpha);

            std::vector<std::vector<uint8_t>> shards(n, std::vector<uint8_t>(sb, 0u));
            std::vector<const uint8_t*> dptrs(k);
            std::vector<uint8_t*> pptrs(4u);
            for (uint32_t i = 0u; i < k; ++i) {
                rng.fill(shards[i].data(), sb);
                dptrs[i] = shards[i].data();
            }
            for (uint32_t p = 0u; p < 4u; ++p) pptrs[p] = shards[k + p].data();
            std::vector<uint8_t> ews(clay_engine_workspace_bytes(&eng, CLAY_ENGINE_OP_ENCODE, 0u));
            REQUIRE(clay_engine_encode(&eng, dptrs.data(), pptrs.data(), sub, ews.data(), ews.size()) == LYNX_SUCCESS);

            const uint32_t target = 0u;
            ClayRepairPlanRequest req{};
            req.erased_nodes = &target; req.num_erased = 1u; req.subpacket_bytes = sub;
            std::vector<uint8_t> pws(clay_engine_plan_repair_workspace_bytes(&eng, nullptr, 0u));
            const std::size_t max_raw = static_cast<std::size_t>(n) * static_cast<std::size_t>(eng.base.geom.alpha);
            std::vector<lynx_range_t>  ex(max_raw);
            std::vector<lynx_source_t> sc(max_raw);
            std::vector<lynx_piece_t>  mp(max_raw);
            lynx_internal::io::CoalesceOutputs io{};
            io.exact = ex.data();    io.exact_cap   = ex.size();
            io.sources = sc.data();  io.sources_cap = sc.size();
            io.map = mp.data();      io.map_cap     = mp.size();
            REQUIRE(clay_engine_plan_repair(&eng, &req, pws.data(), pws.size(), &io) == LYNX_SUCCESS);

            /* At S=64K, all 19 helpers coalesce into 19 whole-shard sources -> exercises all_whole_shard == true! */
            REQUIRE(io.source_count == 19u);
            std::vector<lynx_ro_t> sviews(io.source_count);
            for (std::size_t i = 0u; i < io.source_count; ++i) {
                REQUIRE(sc[i].off == 0u && sc[i].len == sb);
                sviews[i] = { shards[sc[i].node].data(), sb };
            }

            const std::size_t cws_b = clay_engine_coalesced_repair_workspace_bytes(&eng, sub, 1u, io.exact_count, 0u, false);
            std::vector<uint8_t> cws(cws_b, 0xD3u);
            std::vector<uint8_t> rec(sb, 0x7Au);
            uint8_t* out_p[1] = { rec.data() };

            /* 1) Happy canonical all_whole_shard fast path across all live ISAs. */
            for (LynxCpuIsa isa : live_isas) {
                ClayEnginePlan eng_i{};
                REQUIRE(clay_engine_init(&cfg, isa, &eng_i) == LYNX_SUCCESS);
                std::fill(rec.begin(), rec.end(), 0x7Au);
                CHECK(clay_engine_repair_from_coalesced(
                          &eng_i, &target, 1u, &io, sviews.data(), sviews.size(),
                          out_p, sub, nullptr, nullptr, cws.data(), cws.size()) == LYNX_SUCCESS);
                CHECK(rec == shards[target]);
            }

            /* 2) Precedence check: missing exact slot + bad map[0].len == 0 -> LYNX_NEED_MORE_DATA MUST beat map LYNX_BAD_SLICE, 0 mutation! */
            std::fill(cws.begin(), cws.end(), 0xD3u);
            const std::vector<uint8_t> cws_snap = cws;
            std::fill(rec.begin(), rec.end(), 0x99u);
            const std::vector<uint8_t> rec_snap = rec;
            {
                std::vector<lynx_piece_t> mp_bad(mp.begin(), mp.begin() + static_cast<std::ptrdiff_t>(io.map_count));
                mp_bad[0].len = 0u;
                lynx_internal::io::CoalesceOutputs io_prec = io;
                io_prec.exact_count = io.exact_count - 1u; /* missing last required range */
                io_prec.map         = mp_bad.data();
                io_prec.map_count   = mp_bad.size();
                CHECK(clay_engine_repair_from_coalesced(
                          &eng, &target, 1u, &io_prec, sviews.data(), sviews.size(),
                          out_p, sub, nullptr, nullptr, cws.data(), cws.size()) == LYNX_NEED_MORE_DATA);
                CHECK(cws == cws_snap && rec == rec_snap);
            }

            /* 3) Bad map dev_pos != log_pos on canonical all_whole_shard plan -> MUST fall back and return LYNX_BAD_SLICE, 0 mutation! */
            {
                std::vector<lynx_piece_t> mp_bad(mp.begin(), mp.begin() + static_cast<std::ptrdiff_t>(io.map_count));
                mp_bad[0].buffer_off = (ex[0].off == 0u) ? sub : 0u; /* mismatches ex[0].off */
                lynx_internal::io::CoalesceOutputs io_bad = io;
                io_bad.map = mp_bad.data();
                CHECK(clay_engine_repair_from_coalesced(
                          &eng, &target, 1u, &io_bad, sviews.data(), sviews.size(),
                          out_p, sub, nullptr, nullptr, cws.data(), cws.size()) == LYNX_BAD_SLICE);
                CHECK(cws == cws_snap && rec == rec_snap);
            }

            /* 4) Out-of-order map[] on valid plan -> cleanly falls back to generic stitch and recovers bit-exact! */
            {
                std::vector<lynx_piece_t> mp_rev(mp.begin(), mp.begin() + static_cast<std::ptrdiff_t>(io.map_count));
                std::reverse(mp_rev.begin(), mp_rev.end());
                lynx_internal::io::CoalesceOutputs io_rev = io;
                io_rev.map = mp_rev.data();
                std::fill(rec.begin(), rec.end(), 0x55u);
                CHECK(clay_engine_repair_from_coalesced(
                          &eng, &target, 1u, &io_rev, sviews.data(), sviews.size(),
                          out_p, sub, nullptr, nullptr, cws.data(), cws.size()) == LYNX_SUCCESS);
                CHECK(rec == shards[target]);
            }

            /* 5) Non-zero LYNX_ZERO piece with POISONED nonzero source buffer -> must NOT bypass LYNX_ZERO! */
            {
                std::vector<uint8_t> zbuf(sb, 0u);
                std::vector<uint8_t> poison_buf(sb, 0x77u);
                std::vector<lynx_ro_t> zviews(io.source_count, { zbuf.data(), sb });
                /* Poison source buffer `pbuf` AND redirect every piece referencing `pbuf` to LYNX_ZERO:
                 * if LYNX_ZERO were bypassed and zviews[pbuf] (0x77) were read instead, rec != zbuf! */
                const uint32_t pbuf = mp[0].buffer;
                zviews[pbuf] = { poison_buf.data(), sb };
                std::vector<lynx_piece_t> mp_z(mp.begin(), mp.begin() + static_cast<std::ptrdiff_t>(io.map_count));
                std::size_t max_stitch_b = 0u;
                for (std::size_t mi = 0u; mi < mp_z.size(); ++mi) {
                    if (mp_z[mi].buffer == pbuf) {
                        mp_z[mi].buffer     = LYNX_ZERO;
                        mp_z[mi].buffer_off = 0u;
                        max_stitch_b += static_cast<std::size_t>(ex[mp_z[mi].slot].len) + 64u;
                    }
                }
                lynx_internal::io::CoalesceOutputs io_z = io;
                io_z.map = mp_z.data();
                const std::size_t zws_b = clay_engine_coalesced_repair_workspace_bytes(
                    &eng, sub, 1u, io.exact_count, max_stitch_b, false);
                std::vector<uint8_t> zws(zws_b);
                std::fill(rec.begin(), rec.end(), 0xABu);
                CHECK(clay_engine_repair_from_coalesced(
                          &eng, &target, 1u, &io_z, zviews.data(), zviews.size(),
                          out_p, sub, nullptr, nullptr, zws.data(), zws.size()) == LYNX_SUCCESS);
                CHECK(rec == zbuf);
            }

            /* 6) P1-1 precedence check: malformed map_sorted with tiny workspace (< subpkts) MUST
             * return LYNX_BAD_SLICE (not LYNX_WORKSPACE_TOO_SMALL) with 0 workspace/output mutation! */
            {
                std::vector<lynx_piece_t> mp_trunc(mp.begin(), mp.begin() + static_cast<std::ptrdiff_t>(io.map_count));
                mp_trunc[0].len = ex[0].len - 1u; /* fails partition cursor != ex.len */
                lynx_internal::io::CoalesceOutputs io_trunc = io;
                io_trunc.map = mp_trunc.data();
                std::vector<uint8_t> tiny_ws(256u, 0xE5u);
                const std::vector<uint8_t> tiny_snap = tiny_ws;
                std::fill(rec.begin(), rec.end(), 0x6Du);
                const std::vector<uint8_t> rec_snap2 = rec;
                CHECK(clay_engine_repair_from_coalesced(
                          &eng, &target, 1u, &io_trunc, sviews.data(), sviews.size(),
                          out_p, sub, nullptr, nullptr, tiny_ws.data(), tiny_ws.size()) == LYNX_BAD_SLICE);
                CHECK(tiny_ws == tiny_snap && rec == rec_snap2);
            }
        }
    }

    /* [C2-5] Direct clay_encode_group_q4 differential suite: P0-1 mixed data_ptrs/subpkt_ptrs
     * (len=64 & 128), dead-row masks (row_mask != 0x0F, accum=0/1), c in {0x02, 0x07}, real_cnt in {1..4}. */
    {
        const ClayKernelTable* skt = clay_kernel_table_for_isa(LYNX_ISA_SCALAR);
        REQUIRE(skt != nullptr);
        constexpr uint32_t alpha = 16u;
        uint16_t l2p_id[alpha];
        for (uint32_t z = 0u; z < alpha; ++z) l2p_id[z] = static_cast<uint16_t>(z);

        const std::size_t q4_lens[] = { 17u, 64u, 128u };
        const uint8_t q4_cs[]       = { 0x02u, 0x07u };
        const uint32_t row_masks[]  = { 0x0Fu, 0x01u, 0x0Au, 0x04u, 0x0Du };

        for (std::size_t len : q4_lens) {
            const std::size_t sub_b = len;
            std::vector<std::vector<uint8_t>> col_data(4u, std::vector<uint8_t>(alpha * sub_b));
            std::vector<std::vector<const uint8_t*>> col_sp(4u, std::vector<const uint8_t*>(alpha));
            for (uint32_t j = 0u; j < 4u; ++j) {
                rng.fill(col_data[j].data(), col_data[j].size());
                for (uint32_t z = 0u; z < alpha; ++z) {
                    col_sp[j][z] = col_data[j].data() + static_cast<std::size_t>(z) * sub_b;
                }
            }
            std::vector<uint8_t> init_bp(alpha * 4u * len);
            rng.fill(init_bp.data(), init_bp.size());

            for (uint8_t c_val : q4_cs) {
                for (uint32_t rc = 1u; rc <= 4u; ++rc) {
                    for (uint32_t rm : row_masks) {
                        for (uint8_t acc : { uint8_t{0u}, uint8_t{1u} }) {
                            /* Test homogeneous data_ptrs, homogeneous subpkt_ptrs, and BOTH mixed modes (P0-1)! */
                            const uint32_t rep_max = (rc == 4u) ? 4u : 2u;
                            for (uint32_t rep_mode = 0u; rep_mode < rep_max; ++rep_mode) {
                                ClayEncodeGroupQ4Args a{};
                                a.subpacket_bytes = sub_b;
                                a.subpkt_off      = 0u;
                                a.len             = len;
                                a.alpha           = alpha;
                                a.dim_stride      = 4u;
                                a.real_cnt        = static_cast<uint8_t>(rc);
                                a.accumulate      = acc;
                                a.coupling_c      = c_val;
                                for (uint32_t j = 0u; j < rc; ++j) {
                                    a.l2p_ptrs[j] = l2p_id;
                                    const bool use_sp = (rep_mode == 1u) ||
                                                        (rep_mode == 2u && j == 1u) ||
                                                        (rep_mode == 3u && j != 1u);
                                    if (use_sp) {
                                        a.data_ptrs[j]   = nullptr;
                                        a.subpkt_ptrs[j] = col_sp[j].data();
                                    } else {
                                        a.data_ptrs[j]   = col_data[j].data();
                                        a.subpkt_ptrs[j] = nullptr;
                                    }
                                }
                                const uint8_t c1 = static_cast<uint8_t>(1u ^ c_val);
                                for (uint32_t r = 0u; r < 4u; ++r) {
                                    const bool active_r = (((rm >> r) & 1u) != 0u);
                                    for (uint32_t j = 0u; j < 4u; ++j) {
                                        const uint8_t h = active_r ? static_cast<uint8_t>(0x11u + r * 7u + j * 13u) : 0u;
                                        a.h_grp[r][j]    = (j < rc) ? h : static_cast<uint8_t>(0xEEu); /* poison inactive for P1-4/P2-4 */
                                        a.h_grp_c[r][j]  = (j >= rc) ? oracle_gf256_mul(h, c_val) : static_cast<uint8_t>(0xDDu);
                                        a.h_grp_c1[r][j] = (j < rc) ? oracle_gf256_mul(h, c1) : static_cast<uint8_t>(0xCCu);
                                    }
                                }
                                std::vector<uint8_t> bp_ref = init_bp;
                                a.b_par = bp_ref.data();
                                skt->encode_group_q4(&a);

                                for (LynxCpuIsa isa : live_isas) {
                                    const ClayKernelTable* kt = clay_kernel_table_for_isa(isa);
                                    std::vector<uint8_t> bp_cmp = init_bp;
                                    a.b_par = bp_cmp.data();
                                    kt->encode_group_q4(&a);
                                    CHECK(bp_cmp == bp_ref);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

} // namespace

int main() {
    const std::vector<LynxCpuIsa> live_isas = collect_live_isas();
    std::printf("test_clay_b1: active host ISA = %s, live ISAs (%zu):",
                isa_name(active_clay_kernel_table().isa), live_isas.size());
    for (LynxCpuIsa isa : live_isas) {
        std::printf(" %s", isa_name(isa));
    }
    std::printf("\n");

    suite_1_kernels(live_isas);
    suite_2_encode_and_kats(live_isas);
    suite_3_single_repair(live_isas);
    suite_4_multi_decode(live_isas);
    suite_5_a2_coalescer(live_isas);
    suite_6_a3_vtc(live_isas);
    suite_7_adversarial_and_alignment(live_isas);
    suite_8_cycle1_fused_kernels_and_planner(live_isas);
    suite_9_cycle2_regression_and_fastpaths(live_isas);
    suite_10_shared16_fused_pair_q4_dispatch(live_isas);

    std::printf("test_clay_b1 summary: %" PRIu64 " checks, %" PRIu64 " failures\n", g_checks, g_fails);
    return (g_fails == 0u) ? 0 : 1;
}
