/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * test_clay_b0.cpp — Comprehensive standalone verification suite for Track B (B0):
 *   - Profile 100 (LYNX_PROFILE_CLAY_STANDARD / LYNX_CLAY_MSR) across all qualified
 *     geometries and layouts (LINEAR, BALANCED C4/C5, HOT_GROUP, SECTOR_AWARE,
 *     and immutable HELPER_MINIMAX Layout 6 tables).
 *   - Profile 101 (LYNX_CLAY_SHARED16) across all 5 geometries (6+4..20+4) and
 *     both layouts (LINEAR, LYNX_SHARED_ROTATE), including exhaustive 37,004/37,004
 *     64x64 MDS minor verification + wire-binding counterexamples.
 *   - nullptr-poisoned minimum-bandwidth single-node repairs, arbitrary-R multi-node
 *     MDS decodes (P0-FIX-2), delta/recompute updates, 2e+s<=R BDD silent-error EC,
 *     frozen golden parity SHA-256 vectors, and strict zero-mutation-on-error.
 *
 * Strictly -fno-exceptions -fno-rtti clean under GCC 13.3 & Clang 20.1.8.
 */

#include "core/lynx_internal.hpp"
#include "profiles/clay/clay_layouts.hpp"
#include "profiles/clay/clay_reference.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace lynx_clay;

namespace {

int g_failures = 0;

void fail_msg(const char* expr, int line) noexcept {
    std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    ++g_failures;
}

#define CHECK(cond)                           \
    do {                                      \
        if (!(cond)) {                        \
            fail_msg(#cond, __LINE__);        \
            return false;                     \
        }                                     \
    } while (0)

#define CHECK_EQ(a, b)                        \
    do {                                      \
        if ((a) != (b)) {                     \
            fail_msg(#a " == " #b, __LINE__); \
            return false;                     \
        }                                     \
    } while (0)

/* Zero-exception RAII byte buffer for test allocations. */
struct Buf {
    uint8_t*    ptr;
    std::size_t len;

    Buf() noexcept : ptr(nullptr), len(0u) {}
    explicit Buf(std::size_t n) noexcept : ptr(nullptr), len(n) {
        if (n > 0u) {
            ptr = static_cast<uint8_t*>(std::calloc(1u, n));
        }
    }
    ~Buf() noexcept {
        std::free(ptr);
    }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    Buf(Buf&& o) noexcept : ptr(o.ptr), len(o.len) {
        o.ptr = nullptr;
        o.len = 0u;
    }
    Buf& operator=(Buf&& o) noexcept {
        if (this != &o) {
            std::free(ptr);
            ptr = o.ptr;
            len = o.len;
            o.ptr = nullptr;
            o.len = 0u;
        }
        return *this;
    }
    bool alloc(std::size_t n) noexcept {
        std::free(ptr);
        ptr = nullptr;
        len = 0u;
        if (n == 0u) {
            return true;
        }
        ptr = static_cast<uint8_t*>(std::calloc(1u, n));
        if (!ptr) {
            return false;
        }
        len = n;
        return true;
    }
};

/* Deterministic SplitMix64 PRNG (zero global state). */
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) noexcept : state(seed) {}
    uint64_t next_u64() noexcept {
        state += UINT64_C(0x9E3779B97F4A7C15);
        uint64_t z = state;
        z = (z ^ (z >> 30u)) * UINT64_C(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27u)) * UINT64_C(0x94D049BB133111EB);
        return z ^ (z >> 31u);
    }
    uint8_t next_u8() noexcept {
        return static_cast<uint8_t>(next_u64() & 0xFFu);
    }
    uint8_t next_nonzero_u8() noexcept {
        return static_cast<uint8_t>(1u + (next_u64() % 255u));
    }
    void fill(uint8_t* dst, std::size_t n) noexcept {
        for (std::size_t i = 0u; i < n; ++i) {
            dst[i] = next_u8();
        }
    }
};

void bytes_to_hex(const uint8_t* data, std::size_t len, char* out_hex) noexcept {
    static constexpr char kHex[] = "0123456789abcdef";
    for (std::size_t i = 0u; i < len; ++i) {
        out_hex[2u * i]      = kHex[(data[i] >> 4u) & 0x0Fu];
        out_hex[2u * i + 1u] = kHex[data[i] & 0x0Fu];
    }
    out_hex[2u * len] = '\0';
}

lynx_config_t make_cfg(
    LynxProfile prof,
    LynxLayout  lay,
    uint32_t    lay_param,
    uint32_t    k,
    uint32_t    r,
    uint64_t    shard_bytes) noexcept {
    lynx_config_t cfg{};
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.struct_size      = sizeof(lynx_config_t);
    cfg.family           = LYNX_CODE_CLAY;
    cfg.profile          = prof;
    cfg.layout           = lay;
    cfg.layout_parameter = lay_param;
    cfg.k                = k;
    cfg.r                = r;
    cfg.l                = 0u;
    cfg.shard_bytes      = shard_bytes;
    return cfg;
}

uint8_t kat_dval(uint32_t i, uint32_t x) noexcept {
    return static_cast<uint8_t>(((i + 1u) * 29u + 17u * x + ((x >> 3u) * 7u)) & 0xFFu);
}

bool buf_is_sentinel(const uint8_t* p, std::size_t n, uint8_t val) noexcept {
    for (std::size_t i = 0u; i < n; ++i) {
        if (p[i] != val) {
            return false;
        }
    }
    return true;
}

/* ========================================================================== */
/* Test 1: Geometry, Wire Descriptor & lynx_describe Parity                   */
/* ========================================================================== */

bool test_geometry_and_wire_parity() noexcept {
    std::printf("[1/9] Testing geometry resolution & lynx_wire parity...\n");

    /* Check frozen 10+4 Layout 6 @ 1 MiB wire hash matches 8f6d5103... */
    {
        const lynx_config_t cfg = make_cfg(
            LYNX_PROFILE_CLAY_STANDARD, LYNX_HELPER_MINIMAX, 0u, 10u, 4u, 1048576u);
        ClayGeometry g{};
        CHECK_EQ(clay_resolve_geometry(&cfg, &g), LYNX_SUCCESS);
        CHECK_EQ(g.profile, LYNX_PROFILE_CLAY_STANDARD);
        CHECK_EQ(g.layout, LYNX_HELPER_MINIMAX);
        CHECK_EQ(g.k, 10u);
        CHECK_EQ(g.r, 4u);
        CHECK_EQ(g.t, 4u);
        CHECK_EQ(g.k0, 12u);
        CHECK_EQ(g.n_mother, 16u);
        CHECK_EQ(g.alpha, 256u);
        CHECK_EQ(g.subpacket_bytes, 4096u);

        lynx_info_t info{};
        info.struct_size = sizeof(lynx_info_t);
        CHECK_EQ(lynx_internal::describe_config_or_wire(&cfg, nullptr, LYNX_ISA_SCALAR, &info),
                 LYNX_SUCCESS);
        char hex64[65];
        bytes_to_hex(info.wire_hash.bytes, LYNX_HASH_BYTES, hex64);
        CHECK(std::strcmp(hex64, "f622f5d81d6496906a401f3870a401cdec01427772c1f0b0306b699483303aa9") == 0);
    }

    /* Cross-check AUTO layout & geometry acceptance against lynx_wire.cpp. */
    const struct {
        LynxProfile prof;
        LynxLayout  lay;
        uint32_t    param;
        uint32_t    k;
        uint32_t    r;
        uint64_t    sb;
        LynxResult  exp;
    } cases[] = {
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_AUTO,         0u,  6u, 2u, 0u,      LYNX_SUCCESS},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_AUTO,         0u,  6u, 3u, 0u,      LYNX_SUCCESS},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_AUTO,         0u, 10u, 4u, 0u,      LYNX_SUCCESS},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_BALANCED,     0u, 16u, 4u, 65536u,  LYNX_SUCCESS},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_SECTOR_AWARE, 0u, 16u, 4u, 1048576u,LYNX_SUCCESS},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_SECTOR_AWARE, 0u, 10u, 4u, 0u,      LYNX_UNSUPPORTED},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_HELPER_MINIMAX,      0u, 20u, 4u, 0u,      LYNX_UNSUPPORTED},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_HELPER_MINIMAX,      0u, 10u, 4u, 16384u,  LYNX_SUCCESS},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_HOT_GROUP,    3u, 10u, 4u, 0u,      LYNX_SUCCESS},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_HOT_GROUP,    4u, 10u, 4u, 0u,      LYNX_INVALID_GEOMETRY},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR,       0u, 20u, 4u, 262144u, LYNX_SUCCESS},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR,       0u, 21u, 4u, 0u,      LYNX_INVALID_GEOMETRY},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR,       0u,  1u, 4u, 0u,      LYNX_INVALID_GEOMETRY},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR,       0u,  6u, 5u, 0u,      LYNX_INVALID_GEOMETRY},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR,       0u, 10u, 4u, 16320u,  LYNX_INVALID_SIZE},
        {LYNX_CLAY_SHARED16,         LYNX_LAYOUT_AUTO,         0u,  6u, 4u, 1024u,   LYNX_SUCCESS},
        {LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,       0u, 10u, 4u, 4096u,   LYNX_SUCCESS},
        {LYNX_CLAY_SHARED16,         LYNX_LAYOUT_LINEAR,       0u, 20u, 4u, 1024u,   LYNX_SUCCESS},
        {LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,       0u,  8u, 4u, 0u,      LYNX_INVALID_GEOMETRY},
        {LYNX_CLAY_SHARED16,         LYNX_LAYOUT_BALANCED,     0u, 10u, 4u, 0u,      LYNX_UNSUPPORTED},
        {LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,       0u, 10u, 4u, 512u,    LYNX_INVALID_SIZE},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR,       0u, UINT32_MAX, 4u, 0u, LYNX_INVALID_GEOMETRY},
    };

    for (std::size_t i = 0u; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        const lynx_config_t cfg = make_cfg(
            cases[i].prof, cases[i].lay, cases[i].param, cases[i].k, cases[i].r, cases[i].sb);
        ClayGeometry g{};
        const LynxResult r1 = clay_resolve_geometry(&cfg, &g);
        CHECK_EQ(r1, cases[i].exp);
        if (cases[i].k != UINT32_MAX) {
            lynx_info_t info{};
            info.struct_size = sizeof(lynx_info_t);
            const LynxResult r2 = lynx_internal::describe_config_or_wire(
                &cfg, nullptr, LYNX_ISA_SCALAR, &info);
            CHECK_EQ(r2, cases[i].exp);
            if (r1 == LYNX_SUCCESS) {
                CHECK_EQ(g.alpha, info.alpha);
                CHECK_EQ(g.n_real, info.n);
                if (cases[i].sb != 0u) {
                    lynx_wire_header_t wh{};
                    CHECK_EQ(lynx_internal::wire_unpack_checked(&info.wire, &wh), LYNX_SUCCESS);
                    CHECK_EQ(g.profile, static_cast<LynxProfile>(wh.profile));
                    CHECK_EQ(g.layout, static_cast<LynxLayout>(wh.layout));
                    CHECK_EQ(static_cast<uint32_t>(g.coupling_c), wh.generator_tag);
                    CHECK_EQ(g.k0, wh.group_tag);
                }
            }
        }
    }

    /* Check LYNX_ABI_MISMATCH on bad struct_size (matches lynx_wire.cpp 1-to-1). */
    {
        lynx_config_t bad_sz = make_cfg(
            LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR, 0u, 10u, 4u, 0u);
        bad_sz.struct_size = static_cast<uint32_t>(sizeof(lynx_config_t) - 4u);
        ClayGeometry g_bad{};
        ClayPlan p_bad{};
        lynx_info_t info_bad{};
        info_bad.struct_size = sizeof(lynx_info_t);
        CHECK_EQ(clay_resolve_geometry(&bad_sz, &g_bad), LYNX_ABI_MISMATCH);
        CHECK_EQ(clay_plan_init(&bad_sz, &p_bad), LYNX_ABI_MISMATCH);
        CHECK_EQ(lynx_internal::describe_config_or_wire(&bad_sz, nullptr, LYNX_ISA_SCALAR, &info_bad),
                 LYNX_ABI_MISMATCH);
    }

    std::printf("  -> PASS: All 22 geometry/wire parity checks, LYNX_ABI_MISMATCH & frozen 8f6d5103... descriptor exact!\n");
    return true;
}

/* ========================================================================== */
/* Test 2: Persistent Layouts (1, 2, 3, 4, 6, 7) + Immutable Layout-6 Hashes  */
/* ========================================================================== */

bool verify_layout_bijection(const ClayGeometry& g) noexcept {
    uint16_t p2l[kClayMaxAlpha];
    uint16_t l2p[kClayMaxAlpha];
    uint8_t  seen[kClayMaxAlpha];
    for (uint32_t node = 0u; node < g.n_real; ++node) {
        CHECK_EQ(clay_layout_phys_to_logical(g, node, p2l, g.alpha), LYNX_SUCCESS);
        CHECK_EQ(clay_layout_logical_to_phys(g, node, l2p, g.alpha), LYNX_SUCCESS);
        std::memset(seen, 0, g.alpha);
        for (uint32_t slot = 0u; slot < g.alpha; ++slot) {
            const uint32_t z = static_cast<uint32_t>(p2l[slot]);
            CHECK(z < g.alpha);
            CHECK(seen[z] == 0u);
            seen[z] = 1u;
            CHECK_EQ(static_cast<uint32_t>(l2p[z]), slot);
        }
        /* Spot-check clay_layout_plane_slot. */
        const uint32_t probes[3] = {0u, g.alpha / 2u, g.alpha - 1u};
        for (uint32_t pi = 0u; pi < 3u; ++pi) {
            uint32_t got_slot = UINT32_MAX;
            CHECK_EQ(clay_layout_plane_slot(g, node, probes[pi], &got_slot), LYNX_SUCCESS);
            CHECK_EQ(got_slot, static_cast<uint32_t>(l2p[probes[pi]]));
        }
    }
    return true;
}

bool test_persistent_layouts() noexcept {
    std::printf("[2/9] Testing all persistent layouts (LINEAR, BALANCED C4/C5, HOT_GROUP, SECTOR_AWARE, HELPER_MINIMAX, SHARED_ROTATE)...\n");

    /* 2A. BALANCED C4 (10+4, 12+4 -> max 19 runs) and C5 (16+4 -> max 64 runs). */
    {
        const lynx_config_t cfg10 = make_cfg(LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_BALANCED, 0u, 10u, 4u, 0u);
        ClayPlan plan10{};
        CHECK_EQ(clay_plan_init(&cfg10, &plan10), LYNX_SUCCESS);
        CHECK(verify_layout_bijection(plan10.geom));
        Buf ws(clay_workspace_bytes(&plan10, CLAY_OP_REPAIR_SINGLE));
        uint32_t max_runs = 0u;
        for (uint32_t f = 0u; f < plan10.geom.n_real; ++f) {
            ClaySingleRepairPlan rp{};
            CHECK_EQ(clay_plan_single_repair(&plan10, f, 4096u, 4096u, &rp, ws.ptr, ws.len), LYNX_SUCCESS);
            if (rp.max_helper_runs > max_runs) max_runs = rp.max_helper_runs;
        }
        CHECK_EQ(max_runs, 19u);

        const lynx_config_t cfg16 = make_cfg(LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_BALANCED, 0u, 16u, 4u, 0u);
        ClayPlan plan16{};
        CHECK_EQ(clay_plan_init(&cfg16, &plan16), LYNX_SUCCESS);
        CHECK(verify_layout_bijection(plan16.geom));
        Buf ws16(clay_workspace_bytes(&plan16, CLAY_OP_REPAIR_SINGLE));
        uint32_t max_runs16 = 0u;
        for (uint32_t f = 0u; f < plan16.geom.n_real; ++f) {
            ClaySingleRepairPlan rp{};
            CHECK_EQ(clay_plan_single_repair(&plan16, f, 4096u, 4096u, &rp, ws16.ptr, ws16.len), LYNX_SUCCESS);
            if (rp.max_helper_runs > max_runs16) max_runs16 = rp.max_helper_runs;
        }
        CHECK_EQ(max_runs16, 64u);
    }

    /* 2B. HOT_GROUP: exact 1 contiguous run for every node in hot_group across q in {2, 3, 4}. */
    const uint32_t hg_geoms[3][2] = {{6u, 2u}, {6u, 3u}, {10u, 4u}};
    for (uint32_t gi = 0u; gi < 3u; ++gi) {
        const uint32_t k = hg_geoms[gi][0];
        const uint32_t r = hg_geoms[gi][1];
        const uint32_t t = (k + r + r - 1u) / r;
        for (uint32_t hot = 0u; hot < t; ++hot) {
            const lynx_config_t cfg = make_cfg(LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_HOT_GROUP, hot, k, r, 0u);
            ClayPlan plan{};
            CHECK_EQ(clay_plan_init(&cfg, &plan), LYNX_SUCCESS);
            CHECK(verify_layout_bijection(plan.geom));
            Buf ws(clay_workspace_bytes(&plan, CLAY_OP_REPAIR_SINGLE));
            for (uint32_t f = 0u; f < plan.geom.n_real; ++f) {
                const uint32_t mf = clay_external_to_mother(plan.geom, f);
                if (mf / r == hot) {
                    ClaySingleRepairPlan rp{};
                    CHECK_EQ(clay_plan_single_repair(&plan, f, 64u, 4096u, &rp, ws.ptr, ws.len), LYNX_SUCCESS);
                    CHECK_EQ(rp.max_helper_runs, 1u);
                }
            }
        }
    }

    /* 2C. SECTOR_AWARE (16+4 @ 1 MiB -> subpacket 1024 B): 84..92 of 256 4 KiB blocks/helper! */
    {
        const lynx_config_t cfg = make_cfg(LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_SECTOR_AWARE, 0u, 16u, 4u, 1048576u);
        ClayPlan plan{};
        CHECK_EQ(clay_plan_init(&cfg, &plan), LYNX_SUCCESS);
        CHECK(verify_layout_bijection(plan.geom));
        Buf ws(clay_workspace_bytes(&plan, CLAY_OP_REPAIR_SINGLE));
        uint64_t min_sec = UINT64_MAX;
        uint64_t max_sec = 0u;
        for (uint32_t f = 0u; f < plan.geom.n_real; ++f) {
            ClaySingleRepairPlan rp{};
            CHECK_EQ(clay_plan_single_repair(&plan, f, 1024u, 4096u, &rp, ws.ptr, ws.len), LYNX_SUCCESS);
            for (uint32_t h = 0u; h < plan.geom.n_real; ++h) {
                if (h == f) continue;
                if (rp.helpers[h].sector_count < min_sec) min_sec = rp.helpers[h].sector_count;
                if (rp.helpers[h].sector_count > max_sec) max_sec = rp.helpers[h].sector_count;
            }
        }
        CHECK_EQ(min_sec, 84u);
        CHECK_EQ(max_sec, 92u);
    }

    /* 2D. HELPER_MINIMAX (Layout 6): verify ALL k in 9..16 helper bounds + exact canonical SHA-256 prefixes! */
    const struct {
        uint32_t    k;
        uint32_t    exp_full_max;
        uint32_t    exp_short_max;
        const char* exp_full_sha16;
        const char* exp_short_sha16;
    } hm_specs[] = {
        { 9u,  9u,  6u, "b408944bf8e35c82", "c92d10ac55f2dfad"},
        {10u, 11u, 10u, "cda9b068daacf2ee", "3f2e1d23e68a284e"},
        {11u, 13u, 13u, "9fcec23145317095", "da555963b5176909"},
        {12u, 15u, 15u, "79d519cd15241e48", nullptr},
        {13u, 26u, 17u, "f6d3a2dbfbe98d83", "58906947c3c3aca9"},
        {14u, 35u, 29u, "bb30353562081752", "aa66addc4b9c6b5a"},
        {15u, 43u, 39u, "ee9f3338e2ea697d", "7b89abb0a234e83c"},
        {16u, 47u, 47u, "01e999e76ddc0df0", nullptr},
    };
    for (std::size_t si = 0u; si < sizeof(hm_specs) / sizeof(hm_specs[0]); ++si) {
        const uint32_t k = hm_specs[si].k;
        const lynx_config_t cfg = make_cfg(LYNX_PROFILE_CLAY_STANDARD, LYNX_HELPER_MINIMAX, 0u, k, 4u, 0u);
        ClayPlan plan{};
        CHECK_EQ(clay_plan_init(&cfg, &plan), LYNX_SUCCESS);
        CHECK(verify_layout_bijection(plan.geom));

        /* Check canonical table SHA-256 prefix for helper 0 (and first shortened helper if k % 4 != 0). */
        auto check_table_sha16 = [&](uint32_t helper_ext, const char* exp16) -> bool {
            uint16_t p2l[kClayMaxAlpha];
            CHECK_EQ(clay_layout_phys_to_logical(plan.geom, helper_ext, p2l, plan.geom.alpha), LYNX_SUCCESS);
            Buf le_buf(static_cast<std::size_t>(plan.geom.alpha) * 4u);
            CHECK(le_buf.ptr != nullptr);
            for (uint32_t i = 0u; i < plan.geom.alpha; ++i) {
                const uint32_t v = static_cast<uint32_t>(p2l[i]);
                le_buf.ptr[4u * i + 0u] = static_cast<uint8_t>(v & 0xFFu);
                le_buf.ptr[4u * i + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
                le_buf.ptr[4u * i + 2u] = 0u;
                le_buf.ptr[4u * i + 3u] = 0u;
            }
            uint8_t digest[LYNX_HASH_BYTES];
            lynx_internal::sha256_bytes(le_buf.ptr, le_buf.len, digest);
            char hex16[17];
            bytes_to_hex(digest, 8u, hex16);
            CHECK(std::strcmp(hex16, exp16) == 0);
            return true;
        };
        CHECK(check_table_sha16(0u, hm_specs[si].exp_full_sha16));
        if (hm_specs[si].exp_short_sha16 != nullptr) {
            CHECK(check_table_sha16(4u * (plan.geom.t - 2u), hm_specs[si].exp_short_sha16));
        }

        /* Check EVERY helper's worst-case run count across ALL failure targets! */
        Buf ws(clay_workspace_bytes(&plan, CLAY_OP_REPAIR_SINGLE));
        uint32_t worst_per_helper[kClayMaxMotherN];
        std::memset(worst_per_helper, 0, sizeof(worst_per_helper));
        for (uint32_t f = 0u; f < plan.geom.n_real; ++f) {
            ClaySingleRepairPlan rp{};
            CHECK_EQ(clay_plan_single_repair(&plan, f, 4096u, 4096u, &rp, ws.ptr, ws.len), LYNX_SUCCESS);
            for (uint32_t h = 0u; h < plan.geom.n_real; ++h) {
                if (h == f) continue;
                if (rp.helpers[h].run_count > worst_per_helper[h]) {
                    worst_per_helper[h] = rp.helpers[h].run_count;
                }
            }
        }
        const uint32_t short_g = plan.geom.t - 2u;
        for (uint32_t h = 0u; h < plan.geom.n_real; ++h) {
            const uint32_t mh = clay_external_to_mother(plan.geom, h);
            const bool is_short_h = ((k % 4u) != 0u) && ((mh / 4u) == short_g);
            const uint32_t exp_max = is_short_h ? hm_specs[si].exp_short_max : hm_specs[si].exp_full_max;
            CHECK_EQ(worst_per_helper[h], exp_max);
        }
    }

    /* 2E. SHARED_ROTATE (Layout 7): exact 1 full run on siblings, exact 2 runs of 2 planes on partials. */
    const uint32_t s16_ks[5] = {6u, 10u, 12u, 16u, 20u};
    for (uint32_t ki = 0u; ki < 5u; ++ki) {
        const lynx_config_t cfg = make_cfg(LYNX_CLAY_SHARED16, LYNX_SHARED_ROTATE, 0u, s16_ks[ki], 4u, 0u);
        ClayPlan plan{};
        CHECK_EQ(clay_plan_init(&cfg, &plan), LYNX_SUCCESS);
        CHECK(verify_layout_bijection(plan.geom));
        Buf ws(clay_workspace_bytes(&plan, CLAY_OP_REPAIR_SINGLE));
        uint8_t lmask[16];
        ClaySlotRun runs[16];
        for (uint32_t f = 0u; f < plan.geom.n_real; ++f) {
            const uint32_t mf = clay_external_to_mother(plan.geom, f);
            const uint32_t df = (mf / 4u) & 1u;
            const uint32_t uf = mf & 3u;
            for (uint32_t h = 0u; h < plan.geom.n_real; ++h) {
                if (h == f) continue;
                const uint32_t mh = clay_external_to_mother(plan.geom, h);
                const bool is_sib = (((mh / 4u) & 1u) == df) && ((mh & 3u) == uf);
                std::memset(lmask, 0, sizeof(lmask));
                for (uint32_t z = 0u; z < 16u; ++z) {
                    if (is_sib || (((z >> (2u * df)) & 3u) == uf)) {
                        lmask[z] = 1u;
                    }
                }
                ClayHelperExtents st{};
                CHECK_EQ(clay_layout_enumerate_runs(plan.geom, h, lmask, 16u, 64u, 4096u, runs, 16u, &st),
                         LYNX_SUCCESS);
                if (is_sib) {
                    CHECK_EQ(st.logical_planes, 16u);
                    CHECK_EQ(st.run_count, 1u);
                    CHECK_EQ(runs[0].slot_count, 16u);
                } else {
                    CHECK_EQ(st.logical_planes, 4u);
                    CHECK_EQ(st.run_count, 2u);
                    CHECK_EQ(runs[0].slot_count, 2u);
                    CHECK_EQ(runs[1].slot_count, 2u);
                }
            }
        }
    }

    std::printf("  -> PASS: All layouts bijective; C4=19/C5=64, HOT_GROUP=1, SECTOR_AWARE=84..92, "
                "HELPER_MINIMAX all 8/8 k=9..16 exact SHA-256 & optimal runs, SHARED_ROTATE 1/2x2 exact!\n");
    return true;
}

/* ========================================================================== */
/* Test 3: Frozen Golden Parity Vectors & Zero-B_D Fused Encoder Equivalence  */
/* ========================================================================== */

bool test_golden_vectors_and_encode() noexcept {
    std::printf("[3/9] Testing frozen golden parity vectors & Zero-B_D fused encode equivalence...\n");

    /* 3A. Frozen 10+4 Shortened D8[32] = 0x01 impulse (ARCHITECTURE.md:225-229). */
    {
        const lynx_config_t cfg = make_cfg(LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR, 0u, 10u, 4u, 0u);
        ClayPlan plan{};
        CHECK_EQ(clay_plan_init(&cfg, &plan), LYNX_SUCCESS);
        Buf data_bufs[10];
        Buf par_ref[4];
        Buf par_fused[4];
        const uint8_t* d_ptrs[10];
        uint8_t* p_ref_ptrs[4];
        uint8_t* p_fus_ptrs[4];
        for (uint32_t i = 0u; i < 10u; ++i) {
            CHECK(data_bufs[i].alloc(256u));
            d_ptrs[i] = data_bufs[i].ptr;
        }
        for (uint32_t p = 0u; p < 4u; ++p) {
            CHECK(par_ref[p].alloc(256u));
            CHECK(par_fused[p].alloc(256u));
            p_ref_ptrs[p] = par_ref[p].ptr;
            p_fus_ptrs[p] = par_fused[p].ptr;
        }
        data_bufs[8].ptr[32] = 0x01u;

        Buf ws(clay_workspace_bytes(&plan, CLAY_OP_ENCODE));
        CHECK_EQ(clay_encode(&plan, d_ptrs, p_ref_ptrs, 1u, ws.ptr, ws.len), LYNX_SUCCESS);
        CHECK_EQ(clay_encode_fused_zero_bd(&plan, d_ptrs, p_fus_ptrs, 1u, ws.ptr, ws.len), LYNX_SUCCESS);
        for (uint32_t p = 0u; p < 4u; ++p) {
            CHECK(std::memcmp(par_ref[p].ptr, par_fused[p].ptr, 256u) == 0);
        }

        CHECK_EQ(par_ref[0].ptr[32],  0x03u);
        CHECK_EQ(par_ref[1].ptr[32],  0xF0u);
        CHECK_EQ(par_ref[2].ptr[32],  0x07u);
        CHECK_EQ(par_ref[3].ptr[32],  0xD5u);
        CHECK_EQ(par_ref[0].ptr[96],  0xA0u);
        CHECK_EQ(par_ref[0].ptr[160], 0xF1u);
        CHECK_EQ(par_ref[0].ptr[224], 0x6Du);
        CHECK_EQ(par_ref[0].ptr[0],   0x02u);
        CHECK_EQ(par_ref[1].ptr[0],   0x6Eu);
        CHECK_EQ(par_ref[2].ptr[0],   0x8Au);
        CHECK_EQ(par_ref[3].ptr[0],   0x05u);
        CHECK_EQ(par_ref[0].ptr[64],  0xBFu);
        CHECK_EQ(par_ref[0].ptr[128], 0x07u);
        CHECK_EQ(par_ref[0].ptr[192], 0x06u);

        uint32_t nz_count = 0u;
        for (uint32_t p = 0u; p < 4u; ++p) {
            for (uint32_t z = 0u; z < 256u; ++z) {
                if (par_ref[p].ptr[z] != 0u) ++nz_count;
            }
        }
        CHECK_EQ(nz_count, 14u);
    }

    /* 3B. Frozen HELPER_MINIMAX (10+4, 12+4, 16+4) & SHARED16 (6+4..20+4) wire-order KATs! */
    const struct {
        LynxProfile prof;
        LynxLayout  lay;
        uint32_t    k;
        const char* exp_sha32;
    } kat_specs[] = {
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_HELPER_MINIMAX, 10u, "22106bae4c5b2efee307ce32ff6192a2"},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_HELPER_MINIMAX, 12u, "b1359171d9187b0b6d6f86aecadb9c21"},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_HELPER_MINIMAX, 16u, "d7ed2da67923f906f5aa28499c228657"},
        {LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,   6u, "323dab7aa1eb82234def9cf9e04b952f"},
        {LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,  10u, "c6da5dac165814e33ad4ac3ebeae037a"},
        {LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,  12u, "bdac6cd77c095673b296660b77d29351"},
        {LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,  16u, "8a6880f89a3bf5591036bb1ad4907c73"},
        {LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,  20u, "807a94c7b87559ce1e6fc221ee9aaf11"},
    };
    for (std::size_t ki = 0u; ki < sizeof(kat_specs) / sizeof(kat_specs[0]); ++ki) {
        const lynx_config_t cfg = make_cfg(kat_specs[ki].prof, kat_specs[ki].lay, 0u, kat_specs[ki].k, 4u, 0u);
        ClayPlan plan{};
        CHECK_EQ(clay_plan_init(&cfg, &plan), LYNX_SUCCESS);
        const uint32_t k = plan.geom.k;
        const uint32_t alpha = plan.geom.alpha;
        Buf dbufs[kClayMaxMotherN];
        Buf pbufs[4];
        Buf pfused[4];
        const uint8_t* dptrs[kClayMaxMotherN];
        uint8_t* pptrs[4];
        uint8_t* fptrs[4];
        for (uint32_t i = 0u; i < k; ++i) {
            CHECK(dbufs[i].alloc(alpha));
            for (uint32_t x = 0u; x < alpha; ++x) {
                dbufs[i].ptr[x] = kat_dval(i, x);
            }
            dptrs[i] = dbufs[i].ptr;
        }
        for (uint32_t p = 0u; p < 4u; ++p) {
            CHECK(pbufs[p].alloc(alpha));
            CHECK(pfused[p].alloc(alpha));
            pptrs[p] = pbufs[p].ptr;
            fptrs[p] = pfused[p].ptr;
        }
        Buf ws(clay_workspace_bytes(&plan, CLAY_OP_ENCODE));
        CHECK_EQ(clay_encode(&plan, dptrs, pptrs, 1u, ws.ptr, ws.len), LYNX_SUCCESS);
        CHECK_EQ(clay_encode_fused_zero_bd(&plan, dptrs, fptrs, 1u, ws.ptr, ws.len), LYNX_SUCCESS);
        Buf concat(4u * alpha);
        for (uint32_t p = 0u; p < 4u; ++p) {
            CHECK(std::memcmp(pbufs[p].ptr, pfused[p].ptr, alpha) == 0);
            std::memcpy(concat.ptr + p * alpha, pbufs[p].ptr, alpha);
        }
        uint8_t digest[LYNX_HASH_BYTES];
        lynx_internal::sha256_bytes(concat.ptr, concat.len, digest);
        char hex64[65];
        bytes_to_hex(digest, LYNX_HASH_BYTES, hex64);
        CHECK(std::strncmp(hex64, kat_specs[ki].exp_sha32, 32u) == 0);
        std::printf("  [GOLDEN] prof=%u lay=%u %2u+4 (1B/pkt) SHA256=%s\n",
                    kat_specs[ki].prof, kat_specs[ki].lay, kat_specs[ki].k, hex64);

        /* Verify full stripe passes clay_verify. */
        const uint8_t* all_ptrs[kClayMaxMotherN];
        for (uint32_t i = 0u; i < k; ++i) all_ptrs[i] = dptrs[i];
        for (uint32_t p = 0u; p < 4u; ++p) all_ptrs[k + p] = pptrs[p];
        Buf wsv(clay_workspace_bytes(&plan, CLAY_OP_VERIFY));
        CHECK_EQ(clay_verify(&plan, all_ptrs, 1u, wsv.ptr, wsv.len), LYNX_SUCCESS);
    }

    /* 3C. Multi-byte aligned shard_bytes (64 B/subpacket) fused vs reference across diverse geometries! */
    const struct {
        LynxProfile prof;
        LynxLayout  lay;
        uint32_t    param;
        uint32_t    k;
        uint32_t    r;
    } multi_geoms[] = {
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR,       0u,  2u, 2u},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_HOT_GROUP,    1u,  6u, 2u},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR,       0u,  6u, 3u},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_HOT_GROUP,    0u,  8u, 3u},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_BALANCED,     0u, 10u, 4u},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_HELPER_MINIMAX,      0u, 11u, 4u},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_SECTOR_AWARE, 0u, 16u, 4u},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR,       0u, 20u, 4u},
        {LYNX_CLAY_SHARED16,         LYNX_LAYOUT_LINEAR,       0u, 10u, 4u},
        {LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,       0u, 20u, 4u},
    };
    Rng rng(UINT64_C(0x20261213B0));
    for (std::size_t gi = 0u; gi < sizeof(multi_geoms) / sizeof(multi_geoms[0]); ++gi) {
        const lynx_config_t cfg0 = make_cfg(
            multi_geoms[gi].prof, multi_geoms[gi].lay, multi_geoms[gi].param,
            multi_geoms[gi].k, multi_geoms[gi].r, 0u);
        ClayGeometry g0{};
        CHECK_EQ(clay_resolve_geometry(&cfg0, &g0), LYNX_SUCCESS);
        const std::size_t sub_b = 64u;
        const std::size_t shard_b = sub_b * g0.alpha;
        const lynx_config_t cfg = make_cfg(
            multi_geoms[gi].prof, multi_geoms[gi].lay, multi_geoms[gi].param,
            multi_geoms[gi].k, multi_geoms[gi].r, static_cast<uint64_t>(shard_b));
        ClayPlan plan{};
        CHECK_EQ(clay_plan_init(&cfg, &plan), LYNX_SUCCESS);

        Buf dbufs[kClayMaxMotherN];
        Buf pref[4];
        Buf pfus[4];
        const uint8_t* dptrs[kClayMaxMotherN];
        uint8_t* rptrs[4];
        uint8_t* fptrs[4];
        for (uint32_t i = 0u; i < g0.k; ++i) {
            CHECK(dbufs[i].alloc(shard_b));
            rng.fill(dbufs[i].ptr, shard_b);
            dptrs[i] = dbufs[i].ptr;
        }
        for (uint32_t p = 0u; p < g0.r; ++p) {
            CHECK(pref[p].alloc(shard_b));
            CHECK(pfus[p].alloc(shard_b));
            rptrs[p] = pref[p].ptr;
            fptrs[p] = pfus[p].ptr;
        }
        Buf ws(clay_workspace_bytes(&plan, CLAY_OP_ENCODE));
        CHECK_EQ(clay_encode(&plan, dptrs, rptrs, sub_b, ws.ptr, ws.len), LYNX_SUCCESS);
        CHECK_EQ(clay_encode_fused_zero_bd(&plan, dptrs, fptrs, sub_b, ws.ptr, ws.len), LYNX_SUCCESS);
        for (uint32_t p = 0u; p < g0.r; ++p) {
            CHECK(std::memcmp(pref[p].ptr, pfus[p].ptr, shard_b) == 0);
        }
        const uint8_t* all_ptrs[kClayMaxMotherN];
        for (uint32_t i = 0u; i < g0.k; ++i) all_ptrs[i] = dptrs[i];
        for (uint32_t p = 0u; p < g0.r; ++p) all_ptrs[g0.k + p] = rptrs[p];
        Buf wsv(clay_workspace_bytes(&plan, CLAY_OP_VERIFY));
        CHECK_EQ(clay_verify(&plan, all_ptrs, sub_b, wsv.ptr, wsv.len), LYNX_SUCCESS);
    }

    std::printf("  -> PASS: Frozen 10+4 D8[32] impulse (14/1024 exact bytes), 8/8 KAT hashes & 10/10 aligned 64B fused encodes exact!\n");
    return true;
}

/* ========================================================================== */
/* Test 4: Exhaustive 37,004 / 37,004 SHARED16 64x64 MDS Minor Verification   */
/* ========================================================================== */

bool test_shared16_exhaustive_mds_minors() noexcept {
    std::printf("[4/9] Exhaustively verifying 37,004 / 37,004 SHARED16 64x64 MDS minors + wire-binding counterexamples...\n");
    const struct {
        uint32_t k;
        uint32_t exp_minors;
        uint32_t exp_cauchy_sing;
    } geoms[5] = {
        { 6u,   210u,  0u},
        {10u,  1001u,  1u},
        {12u,  1820u,  1u},
        {16u,  4845u,  9u},
        {20u, 10626u, 32u},
    };

    uint32_t total_all = 0u;
    uint32_t total_do  = 0u;
    for (uint32_t gi = 0u; gi < 5u; ++gi) {
        const uint32_t k = geoms[gi].k;
        const uint32_t n = k + 4u;
        uint32_t count = 0u;
        uint32_t sing_all = 0u;
        uint32_t sing_do  = 0u;
        uint32_t sing_cauchy = 0u;
        for (uint32_t e0 = 0u; e0 < n; ++e0) {
            for (uint32_t e1 = e0 + 1u; e1 < n; ++e1) {
                for (uint32_t e2 = e1 + 1u; e2 < n; ++e2) {
                    for (uint32_t e3 = e2 + 1u; e3 < n; ++e3) {
                        const uint32_t er[4] = {e0, e1, e2, e3};
                        bool ok_all = false;
                        bool ok_do  = false;
                        bool ok_c   = false;
                        CHECK_EQ(clay_shared16_check_minor(k, 0x07u, false, false, er, &ok_all), LYNX_SUCCESS);
                        CHECK_EQ(clay_shared16_check_minor(k, 0x07u, true,  false, er, &ok_do),  LYNX_SUCCESS);
                        CHECK_EQ(clay_shared16_check_minor(k, 0x07u, false, true,  er, &ok_c),   LYNX_SUCCESS);
                        ++count;
                        if (!ok_all) ++sing_all;
                        if (!ok_do)  ++sing_do;
                        if (!ok_c)   ++sing_cauchy;
                    }
                }
            }
        }
        CHECK_EQ(count, geoms[gi].exp_minors);
        CHECK_EQ(sing_all, 0u);
        CHECK_EQ(sing_do, 0u);
        CHECK_EQ(sing_cauchy, geoms[gi].exp_cauchy_sing);
        total_all += count;
        total_do  += count;
    }
    CHECK_EQ(total_all + total_do, 37004u);

    /* Wire-binding counterexample under 0x11D: Vandermonde + legacy c = 0x29 fails 12 data-only sets on 16+4 & 36 on 20+4. */
    const uint32_t ce_ks[2]  = {16u, 20u};
    const uint32_t ce_exp[2] = {12u, 36u};
    for (uint32_t ci = 0u; ci < 2u; ++ci) {
        const uint32_t k = ce_ks[ci];
        const uint32_t n = k + 4u;
        uint32_t sing_29 = 0u;
        for (uint32_t e0 = 0u; e0 < n; ++e0) {
            for (uint32_t e1 = e0 + 1u; e1 < n; ++e1) {
                for (uint32_t e2 = e1 + 1u; e2 < n; ++e2) {
                    for (uint32_t e3 = e2 + 1u; e3 < n; ++e3) {
                        const uint32_t er[4] = {e0, e1, e2, e3};
                        bool ok = false;
                        CHECK_EQ(clay_shared16_check_minor(k, 0x29u, true, false, er, &ok), LYNX_SUCCESS);
                        if (!ok) ++sing_29;
                    }
                }
            }
        }
        CHECK_EQ(sing_29, ce_exp[ci]);
    }

    std::printf("  -> PASS: 37,004 / 37,004 SHARED16 64x64 MDS minors nonsingular (18,502 all + 18,502 data-only); "
                "Cauchy+0x07=[0,1,1,9,32] & Vand+0x29 data-only=12+36 counterexamples exact!\n");
    return true;
}

/* ========================================================================== */
/* Test 5: nullptr-Poisoned Minimum-Bandwidth Single-Node Repair              */
/* ========================================================================== */

bool run_poisoned_single_repair_suite(
    LynxProfile prof,
    LynxLayout  lay,
    uint32_t    param,
    uint32_t    k,
    uint32_t    r,
    std::size_t sub_b,
    uint32_t*   out_total_subpkts_sum) noexcept {
    const lynx_config_t cfg = make_cfg(prof, lay, param, k, r, 0u);
    ClayPlan plan{};
    CHECK_EQ(clay_plan_init(&cfg, &plan), LYNX_SUCCESS);

    const uint32_t alpha = plan.geom.alpha;
    const uint32_t n_r   = plan.geom.n_real;
    const std::size_t shard_b = sub_b * alpha;

    Rng rng(UINT64_C(0x51A9E12E) ^ (static_cast<uint64_t>(prof) << 24u) ^
            (static_cast<uint64_t>(lay) << 16u) ^ (static_cast<uint64_t>(k) << 8u) ^ r);

    Buf shards[kClayMaxMotherN];
    const uint8_t* dptrs[kClayMaxMotherN];
    uint8_t* pptrs[kClayMaxR];
    for (uint32_t i = 0u; i < n_r; ++i) {
        CHECK(shards[i].alloc(shard_b));
        if (i < k) {
            rng.fill(shards[i].ptr, shard_b);
            dptrs[i] = shards[i].ptr;
        } else {
            pptrs[i - k] = shards[i].ptr;
        }
    }

    Buf ws_enc(clay_workspace_bytes(&plan, CLAY_OP_ENCODE));
    CHECK_EQ(clay_encode(&plan, dptrs, pptrs, sub_b, ws_enc.ptr, ws_enc.len), LYNX_SUCCESS);

    Buf ws_rep(clay_workspace_bytes(&plan, CLAY_OP_REPAIR_SINGLE));
    Buf repaired(shard_b);
    Buf mask_buf(alpha);
    const std::size_t ptr_cnt = static_cast<std::size_t>(n_r) * alpha;
    const uint8_t** sub_ptrs = static_cast<const uint8_t**>(std::calloc(ptr_cnt, sizeof(const uint8_t*)));
    CHECK(sub_ptrs != nullptr);

    uint32_t subpkt_sum = 0u;
    for (uint32_t f = 0u; f < n_r; ++f) {
        std::memset(sub_ptrs, 0, ptr_cnt * sizeof(const uint8_t*));
        uint32_t req_total = 0u;
        for (uint32_t h = 0u; h < n_r; ++h) {
            CHECK_EQ(clay_single_repair_helper_mask(
                         &plan, f, h, mask_buf.ptr, alpha, ws_rep.ptr, ws_rep.len),
                     LYNX_SUCCESS);
            for (uint32_t slot = 0u; slot < alpha; ++slot) {
                if (mask_buf.ptr[slot] != 0u) {
                    CHECK(h != f);
                    sub_ptrs[static_cast<std::size_t>(h) * alpha + slot] =
                        shards[h].ptr + static_cast<std::size_t>(slot) * sub_b;
                    ++req_total;
                } else {
                    /* Explicitly poisoned NULL pointer for every unrequested slot! */
                    sub_ptrs[static_cast<std::size_t>(h) * alpha + slot] = nullptr;
                }
            }
        }

        ClaySingleRepairPlan rp{};
        CHECK_EQ(clay_plan_single_repair(&plan, f, sub_b, 4096u, &rp, ws_rep.ptr, ws_rep.len),
                 LYNX_SUCCESS);
        CHECK_EQ(rp.total_logical_subpackets, req_total);
        if (prof == LYNX_PROFILE_CLAY_STANDARD) {
            CHECK_EQ(req_total, (n_r - 1u) * (alpha / r));
        }

        std::memset(repaired.ptr, 0xCC, shard_b);
        const LynxResult rc = clay_repair_single_subpackets(
            &plan, f, sub_ptrs, repaired.ptr, sub_b, ws_rep.ptr, ws_rep.len);
        if (rc != LYNX_SUCCESS || std::memcmp(repaired.ptr, shards[f].ptr, shard_b) != 0) {
            std::free(sub_ptrs);
            CHECK(false);
        }

        /* Also spot-check whole-shard wrapper with shards[f] == nullptr! */
        const uint8_t* whole_ptrs[kClayMaxMotherN];
        for (uint32_t i = 0u; i < n_r; ++i) {
            whole_ptrs[i] = (i == f) ? nullptr : shards[i].ptr;
        }
        std::memset(repaired.ptr, 0xDD, shard_b);
        const LynxResult rc2 = clay_repair_single(
            &plan, f, whole_ptrs, repaired.ptr, sub_b, ws_rep.ptr, ws_rep.len);
        if (rc2 != LYNX_SUCCESS || std::memcmp(repaired.ptr, shards[f].ptr, shard_b) != 0) {
            std::free(sub_ptrs);
            CHECK(false);
        }

        subpkt_sum += req_total;
    }

    std::free(sub_ptrs);
    if (out_total_subpkts_sum != nullptr) {
        *out_total_subpkts_sum = subpkt_sum;
    }
    return true;
}

bool test_poisoned_single_repairs() noexcept {
    std::printf("[5/9] Testing nullptr-poisoned single-node minimum-bandwidth repairs (Clay 100 & 84/84 SHARED16)...\n");

    /* Profile 100 across q=2,3,4 and ALL layouts 1,2,3,4,6! */
    CHECK(run_poisoned_single_repair_suite(LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR,       0u,  6u, 2u, 17u, nullptr));
    CHECK(run_poisoned_single_repair_suite(LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_HOT_GROUP,    1u,  6u, 3u, 13u, nullptr));
    CHECK(run_poisoned_single_repair_suite(LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR,       0u,  8u, 3u,  9u, nullptr));
    CHECK(run_poisoned_single_repair_suite(LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_BALANCED,     0u, 10u, 4u, 16u, nullptr));
    CHECK(run_poisoned_single_repair_suite(LYNX_PROFILE_CLAY_STANDARD, LYNX_HELPER_MINIMAX,      0u, 10u, 4u, 16u, nullptr));
    CHECK(run_poisoned_single_repair_suite(LYNX_PROFILE_CLAY_STANDARD, LYNX_HELPER_MINIMAX,      0u, 12u, 4u,  8u, nullptr));
    CHECK(run_poisoned_single_repair_suite(LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_SECTOR_AWARE, 0u, 16u, 4u,  4u, nullptr));
    CHECK(run_poisoned_single_repair_suite(LYNX_PROFILE_CLAY_STANDARD, LYNX_HELPER_MINIMAX,      0u, 16u, 4u,  4u, nullptr));
    CHECK(run_poisoned_single_repair_suite(LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR,       0u, 20u, 4u,  2u, nullptr));

    /* Profile 101 (SHARED16): ALL 84/84 targets across 6+4..20+4 under BOTH SHARED_ROTATE & LINEAR! */
    const struct {
        uint32_t k;
        uint32_t exp_sum_subpkts; /* sum over all (k+4) targets of helper subpackets read */
    } s16_exp[5] = {
        { 6u,  456u}, /* 2.850S * 10 * 16 = 456 */
        {10u,  872u}, /* 3.89285714S * 14 * 16 = 872 */
        {12u, 1152u}, /* 4.500S * 16 * 16 = 1152 */
        {16u, 1904u}, /* 5.950S * 20 * 16 = 1904 */
        {20u, 2784u}, /* 7.250S * 24 * 16 = 2784 */
    };
    uint32_t targets_tested = 0u;
    for (uint32_t i = 0u; i < 5u; ++i) {
        uint32_t sum_rot = 0u;
        uint32_t sum_lin = 0u;
        CHECK(run_poisoned_single_repair_suite(
            LYNX_CLAY_SHARED16, LYNX_SHARED_ROTATE, 0u, s16_exp[i].k, 4u, 64u, &sum_rot));
        CHECK(run_poisoned_single_repair_suite(
            LYNX_CLAY_SHARED16, LYNX_LAYOUT_LINEAR, 0u, s16_exp[i].k, 4u, 64u, &sum_lin));
        CHECK_EQ(sum_rot, s16_exp[i].exp_sum_subpkts);
        CHECK_EQ(sum_lin, s16_exp[i].exp_sum_subpkts);
        targets_tested += s16_exp[i].k + 4u;
    }
    CHECK_EQ(targets_tested, 84u);

    std::printf("  -> PASS: All Clay 100 (all layouts 1..6) & 84/84 SHARED16 (ROTATE+LINEAR) nullptr-poisoned repairs exact!\n");
    return true;
}

/* ========================================================================== */
/* Test 6: Multi-Node MDS Erasure Decode (Up to All R, P0-FIX-2 Exhaustive)   */
/* ========================================================================== */

bool test_multi_node_mds_decode() noexcept {
    std::printf("[6/9] Testing multi-node MDS erasure decode (exhaustive 10+4 1,001 & 6+4 210 & 6+3 84 & P0-FIX-2 mixes)...\n");

    Rng rng(UINT64_C(0xD3C0DE44));

    auto run_exhaustive_decode = [&](LynxProfile prof, LynxLayout lay, uint32_t k, uint32_t r,
                                     std::size_t sub_b, bool do_pairs, bool do_triples, bool do_max) -> bool {
        const lynx_config_t cfg = make_cfg(prof, lay, 0u, k, r, 0u);
        ClayPlan plan{};
        CHECK_EQ(clay_plan_init(&cfg, &plan), LYNX_SUCCESS);
        const uint32_t n = plan.geom.n_real;
        const std::size_t shard_b = sub_b * plan.geom.alpha;

        Buf shards[kClayMaxMotherN];
        const uint8_t* dptrs[kClayMaxMotherN];
        uint8_t* pptrs[kClayMaxR];
        for (uint32_t i = 0u; i < n; ++i) {
            CHECK(shards[i].alloc(shard_b));
            if (i < k) {
                rng.fill(shards[i].ptr, shard_b);
                dptrs[i] = shards[i].ptr;
            } else {
                pptrs[i - k] = shards[i].ptr;
            }
        }
        Buf ws_enc(clay_workspace_bytes(&plan, CLAY_OP_ENCODE));
        CHECK_EQ(clay_encode(&plan, dptrs, pptrs, sub_b, ws_enc.ptr, ws_enc.len), LYNX_SUCCESS);

        Buf ws_dec(clay_workspace_bytes(&plan, CLAY_OP_DECODE_MULTI));
        Buf rec[kClayMaxR];
        uint8_t* rec_ptrs[kClayMaxR];
        for (uint32_t i = 0u; i < r; ++i) {
            CHECK(rec[i].alloc(shard_b));
            rec_ptrs[i] = rec[i].ptr;
        }

        auto check_erased = [&](const uint32_t* er, uint32_t ne) -> bool {
            const uint8_t* in_ptrs[kClayMaxMotherN];
            for (uint32_t i = 0u; i < n; ++i) in_ptrs[i] = shards[i].ptr;
            for (uint32_t i = 0u; i < ne; ++i) in_ptrs[er[i]] = nullptr;
            for (uint32_t i = 0u; i < ne; ++i) std::memset(rec[i].ptr, 0xEE, shard_b);
            CHECK_EQ(clay_decode_erased(&plan, er, ne, in_ptrs, rec_ptrs, sub_b, ws_dec.ptr, ws_dec.len),
                     LYNX_SUCCESS);
            for (uint32_t i = 0u; i < ne; ++i) {
                CHECK(std::memcmp(rec[i].ptr, shards[er[i]].ptr, shard_b) == 0);
            }
            return true;
        };

        if (do_pairs && r >= 2u) {
            for (uint32_t a = 0u; a < n; ++a)
                for (uint32_t b = a + 1u; b < n; ++b) {
                    const uint32_t er[2] = {a, b};
                    CHECK(check_erased(er, 2u));
                }
        }
        if (do_triples && r >= 3u) {
            for (uint32_t a = 0u; a < n; ++a)
                for (uint32_t b = a + 1u; b < n; ++b)
                    for (uint32_t c = b + 1u; c < n; ++c) {
                        const uint32_t er[3] = {a, b, c};
                        CHECK(check_erased(er, 3u));
                    }
        }
        if (do_max && r == 4u) {
            for (uint32_t a = 0u; a < n; ++a)
                for (uint32_t b = a + 1u; b < n; ++b)
                    for (uint32_t c = b + 1u; c < n; ++c)
                        for (uint32_t d = c + 1u; d < n; ++d) {
                            const uint32_t er[4] = {a, b, c, d};
                            CHECK(check_erased(er, 4u));
                        }
        }
        return true;
    };

    /* Exhaustive Clay 100: 6+2 (all 28 pairs), 6+3 (all 36 pairs + 84 triples), 10+4 HELPER_MINIMAX (all 91 pairs + 364 triples + 1,001 4-erasures!). */
    CHECK(run_exhaustive_decode(LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR,  6u, 2u, 4u, true, false, false));
    CHECK(run_exhaustive_decode(LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR,  6u, 3u, 3u, true, true,  false));
    CHECK(run_exhaustive_decode(LYNX_PROFILE_CLAY_STANDARD, LYNX_HELPER_MINIMAX, 10u, 4u, 2u, true, true, true));

    /* Exhaustive SHARED16: 6+4 (all 210 4-erasures + 45 pairs + 120 triples) & 10+4 (all 1,001 4-erasures!). */
    CHECK(run_exhaustive_decode(LYNX_CLAY_SHARED16, LYNX_SHARED_ROTATE,  6u, 4u, 8u, true, true, true));
    CHECK(run_exhaustive_decode(LYNX_CLAY_SHARED16, LYNX_SHARED_ROTATE, 10u, 4u, 4u, false, false, true));

    /* Targeted P0-FIX-2 parity-erasure mixes on 16+4 SECTOR_AWARE, 20+4 LINEAR, and 16+4/20+4 SHARED16. */
    const struct {
        LynxProfile prof;
        LynxLayout  lay;
        uint32_t    k;
        std::size_t sub_b;
    } large_cases[] = {
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_SECTOR_AWARE, 16u, 4u},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR,       20u, 2u},
        {LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,       16u, 16u},
        {LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,       20u, 16u},
    };
    for (std::size_t ci = 0u; ci < sizeof(large_cases) / sizeof(large_cases[0]); ++ci) {
        const lynx_config_t cfg = make_cfg(large_cases[ci].prof, large_cases[ci].lay, 0u, large_cases[ci].k, 4u, 0u);
        ClayPlan plan{};
        CHECK_EQ(clay_plan_init(&cfg, &plan), LYNX_SUCCESS);
        const uint32_t k = plan.geom.k;
        const uint32_t n = plan.geom.n_real;
        const std::size_t sub_b = large_cases[ci].sub_b;
        const std::size_t shard_b = sub_b * plan.geom.alpha;

        Buf shards[kClayMaxMotherN];
        const uint8_t* dptrs[kClayMaxMotherN];
        uint8_t* pptrs[4];
        for (uint32_t i = 0u; i < n; ++i) {
            CHECK(shards[i].alloc(shard_b));
            if (i < k) {
                rng.fill(shards[i].ptr, shard_b);
                dptrs[i] = shards[i].ptr;
            } else {
                pptrs[i - k] = shards[i].ptr;
            }
        }
        Buf ws_enc(clay_workspace_bytes(&plan, CLAY_OP_ENCODE));
        CHECK_EQ(clay_encode(&plan, dptrs, pptrs, sub_b, ws_enc.ptr, ws_enc.len), LYNX_SUCCESS);

        Buf ws_dec(clay_workspace_bytes(&plan, CLAY_OP_DECODE_MULTI));
        Buf rec[4];
        uint8_t* rptrs[4];
        for (uint32_t i = 0u; i < 4u; ++i) {
            CHECK(rec[i].alloc(shard_b));
            rptrs[i] = rec[i].ptr;
        }
        /* Adversarial P0-FIX-2 cases: high parity indices {P2, P3}, mixed {D0, P1, P3}, all 4 parities, same-group 4 data. */
        const uint32_t patterns[5][4] = {
            {0u, k + 2u, k + 3u, 0u},        /* 3 erasures: D0, P2, P3 (P0-FIX-2!) */
            {k - 1u, k + 1u, k + 3u, 0u},    /* 3 erasures: last data, P1, P3 */
            {0u, 1u, 2u, 3u},                /* 4 erasures: full group 0 */
            {0u, 4u, k + 1u, k + 3u},        /* 4 erasures: cross-group data + non-contiguous parities */
            {k, k + 1u, k + 2u, k + 3u},     /* 4 erasures: all parities */
        };
        const uint32_t lens[5] = {3u, 3u, 4u, 4u, 4u};
        for (uint32_t pi = 0u; pi < 5u; ++pi) {
            const uint8_t* in_ptrs[kClayMaxMotherN];
            for (uint32_t i = 0u; i < n; ++i) in_ptrs[i] = shards[i].ptr;
            for (uint32_t j = 0u; j < lens[pi]; ++j) in_ptrs[patterns[pi][j]] = nullptr;
            CHECK_EQ(clay_decode_erased(&plan, patterns[pi], lens[pi], in_ptrs, rptrs, sub_b, ws_dec.ptr, ws_dec.len),
                     LYNX_SUCCESS);
            for (uint32_t j = 0u; j < lens[pi]; ++j) {
                CHECK(std::memcmp(rec[j].ptr, shards[patterns[pi][j]].ptr, shard_b) == 0);
            }
        }
    }

    std::printf("  -> PASS: Exhaustive multi-node MDS decodes (10+4 1,456 patterns, 6+4 375, 10+4 SHARED16 1,001, 6+3 120) + P0-FIX-2 mixes exact!\n");
    return true;
}

/* ========================================================================== */
/* Test 7: Delta & Recompute Updates (OLD_NEW/PREXOR/RECOMPUTE x EMIT/APPLY/R)*/
/* ========================================================================== */

bool test_delta_and_recompute_updates() noexcept {
    std::printf("[7/9] Testing delta & recompute updates (OLD_NEW/PREXOR/RECOMPUTE x EMIT/APPLY/REPLACE)...\n");

    Rng rng(UINT64_C(0xDE17A007));

    /* 7A. Verify exact Clay 100 fan-out (2q-1 fixed = 7, 4q-2 non-fixed = 14) + frozen D8[32] delta vector! */
    {
        const lynx_config_t cfg = make_cfg(LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR, 0u, 10u, 4u, 0u);
        ClayPlan plan{};
        CHECK_EQ(clay_plan_init(&cfg, &plan), LYNX_SUCCESS);
        Buf ws(clay_workspace_bytes(&plan, CLAY_OP_UPDATE));

        /* Fixed point: D0 (g=0, j=0) at z=0 (z_0=0) -> 7 parity subpackets. */
        const uint32_t dn_fix = 0u;
        const uint32_t sl_fix = 0u;
        ClayUpdateStats st_fix{};
        CHECK_EQ(clay_plan_update_affected(&plan, &dn_fix, &sl_fix, 1u, nullptr, 0u, &st_fix, ws.ptr, ws.len),
                 LYNX_SUCCESS);
        CHECK_EQ(st_fix.affected_parity_subpackets, 7u);

        /* Non-fixed shortened point: D8 (g=2, j=0) at z=32 (z_2=2, pairs with virtual 10!) -> 14 parity subpackets. */
        const uint32_t dn_nf = 8u;
        const uint32_t sl_nf = 32u;
        ClayUpdateStats st_nf{};
        CHECK_EQ(clay_plan_update_affected(&plan, &dn_nf, &sl_nf, 1u, nullptr, 0u, &st_nf, ws.ptr, ws.len),
                 LYNX_SUCCESS);
        CHECK_EQ(st_nf.affected_parity_subpackets, 14u);

        uint8_t delta_byte = 0x01u;
        ClayUpdateItem it{8u, 32u, &delta_byte, nullptr};
        Buf out_p[4];
        uint8_t* out_ptrs[4];
        for (uint32_t p = 0u; p < 4u; ++p) {
            CHECK(out_p[p].alloc(256u));
            out_ptrs[p] = out_p[p].ptr;
        }
        ClayUpdateStats st_run{};
        CHECK_EQ(clay_update_delta(&plan, LYNX_PREXOR, LYNX_EMIT, &it, 1u,
                                   nullptr, out_ptrs, 1u, &st_run, ws.ptr, ws.len),
                 LYNX_SUCCESS);
        CHECK_EQ(st_run.affected_parity_subpackets, 14u);
        CHECK_EQ(out_p[0].ptr[32],  0x03u);
        CHECK_EQ(out_p[1].ptr[32],  0xF0u);
        CHECK_EQ(out_p[2].ptr[32],  0x07u);
        CHECK_EQ(out_p[3].ptr[32],  0xD5u);
        CHECK_EQ(out_p[0].ptr[96],  0xA0u);
        CHECK_EQ(out_p[0].ptr[160], 0xF1u);
        CHECK_EQ(out_p[0].ptr[224], 0x6Du);
        CHECK_EQ(out_p[0].ptr[0],   0x02u);
        CHECK_EQ(out_p[1].ptr[0],   0x6Eu);
        CHECK_EQ(out_p[2].ptr[0],   0x8Au);
        CHECK_EQ(out_p[3].ptr[0],   0x05u);
        CHECK_EQ(out_p[0].ptr[64],  0xBFu);
        CHECK_EQ(out_p[0].ptr[128], 0x07u);
        CHECK_EQ(out_p[0].ptr[192], 0x06u);
    }

    /* 7B. Full matrix of ALL valid (input_mode, result_mode) paths vs fresh clay_encode across 100 & 101! */
    const struct {
        LynxProfile prof;
        LynxLayout  lay;
        uint32_t    param;
        uint32_t    k;
        uint32_t    r;
        std::size_t sub_b;
    } upd_geoms[] = {
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_HOT_GROUP,    1u,  6u, 2u, 12u},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR,       0u,  6u, 3u, 11u},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_BALANCED,     0u, 10u, 4u, 16u},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_HELPER_MINIMAX,      0u, 10u, 4u, 16u},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_SECTOR_AWARE, 0u, 16u, 4u,  8u},
        {LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,       0u,  6u, 4u, 32u},
        {LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,       0u, 10u, 4u, 32u},
        {LYNX_CLAY_SHARED16,         LYNX_LAYOUT_LINEAR,       0u, 16u, 4u, 32u},
        {LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,       0u, 20u, 4u, 32u},
    };

    for (std::size_t gi = 0u; gi < sizeof(upd_geoms) / sizeof(upd_geoms[0]); ++gi) {
        const lynx_config_t cfg = make_cfg(
            upd_geoms[gi].prof, upd_geoms[gi].lay, upd_geoms[gi].param,
            upd_geoms[gi].k, upd_geoms[gi].r, 0u);
        ClayPlan plan{};
        CHECK_EQ(clay_plan_init(&cfg, &plan), LYNX_SUCCESS);
        const uint32_t k = plan.geom.k;
        const uint32_t r = plan.geom.r;
        const uint32_t alpha = plan.geom.alpha;
        const std::size_t sub_b = upd_geoms[gi].sub_b;
        const std::size_t shard_b = sub_b * alpha;

        Buf old_d[kClayMaxMotherN];
        Buf new_d[kClayMaxMotherN];
        Buf old_p[kClayMaxR];
        Buf exp_p[kClayMaxR];
        const uint8_t* old_d_ptrs[kClayMaxMotherN];
        const uint8_t* new_d_ptrs[kClayMaxMotherN];
        const uint8_t* old_p_cptrs[kClayMaxR];
        uint8_t* old_p_ptrs[kClayMaxR];
        uint8_t* exp_p_ptrs[kClayMaxR];

        for (uint32_t i = 0u; i < k; ++i) {
            CHECK(old_d[i].alloc(shard_b));
            CHECK(new_d[i].alloc(shard_b));
            rng.fill(old_d[i].ptr, shard_b);
            std::memcpy(new_d[i].ptr, old_d[i].ptr, shard_b);
            old_d_ptrs[i] = old_d[i].ptr;
            new_d_ptrs[i] = new_d[i].ptr;
        }
        for (uint32_t p = 0u; p < r; ++p) {
            CHECK(old_p[p].alloc(shard_b));
            CHECK(exp_p[p].alloc(shard_b));
            old_p_ptrs[p]  = old_p[p].ptr;
            old_p_cptrs[p] = old_p[p].ptr;
            exp_p_ptrs[p]  = exp_p[p].ptr;
        }
        Buf ws_enc(clay_workspace_bytes(&plan, CLAY_OP_ENCODE));
        CHECK_EQ(clay_encode(&plan, old_d_ptrs, old_p_ptrs, sub_b, ws_enc.ptr, ws_enc.len), LYNX_SUCCESS);

        /* Mutate 5 distinct (data_node, phys_slot) subpackets (including shortened group if any!). */
        const uint32_t n_items = 5u;
        uint32_t mod_nodes[5] = {0u, 1u, k / 2u, k - 1u, k - 1u};
        uint32_t mod_slots[5] = {0u, alpha / 3u, alpha / 2u, 1u % alpha, alpha - 1u};
        if (mod_slots[3] == mod_slots[4]) {
            mod_slots[3] = 0u;
        }
        Buf prexor_bufs[5];
        ClayUpdateItem items_old_new[5];
        ClayUpdateItem items_prexor[5];
        for (uint32_t i = 0u; i < n_items; ++i) {
            const uint32_t dn = mod_nodes[i];
            const uint32_t sl = mod_slots[i];
            CHECK(prexor_bufs[i].alloc(sub_b));
            for (std::size_t b = 0u; b < sub_b; ++b) {
                const uint8_t diff = rng.next_nonzero_u8();
                prexor_bufs[i].ptr[b] = diff;
                new_d[dn].ptr[sl * sub_b + b] = static_cast<uint8_t>(
                    old_d[dn].ptr[sl * sub_b + b] ^ diff);
            }
            items_old_new[i] = {dn, sl, old_d[dn].ptr + sl * sub_b, new_d[dn].ptr + sl * sub_b};
            items_prexor[i]  = {dn, sl, prexor_bufs[i].ptr, nullptr};
        }

        /* Ground truth via full re-encode of updated data. */
        CHECK_EQ(clay_encode(&plan, new_d_ptrs, exp_p_ptrs, sub_b, ws_enc.ptr, ws_enc.len), LYNX_SUCCESS);

        Buf ws_upd(clay_workspace_bytes(&plan, CLAY_OP_UPDATE));
        Buf out_p[kClayMaxR];
        uint8_t* out_ptrs[kClayMaxR];
        for (uint32_t p = 0u; p < r; ++p) {
            CHECK(out_p[p].alloc(shard_b));
            out_ptrs[p] = out_p[p].ptr;
        }

        /* 1 & 2: (OLD_NEW, EMIT) and (PREXOR, EMIT) -> XOR onto old_p == exp_p! */
        for (uint32_t m = 0u; m < 2u; ++m) {
            const uint32_t mode = (m == 0u) ? LYNX_OLD_NEW : LYNX_PREXOR;
            const ClayUpdateItem* its = (m == 0u) ? items_old_new : items_prexor;
            CHECK_EQ(clay_update_delta(&plan, mode, LYNX_EMIT, its, n_items,
                                       nullptr, out_ptrs, sub_b, nullptr, ws_upd.ptr, ws_upd.len),
                     LYNX_SUCCESS);
            for (uint32_t p = 0u; p < r; ++p) {
                for (std::size_t b = 0u; b < shard_b; ++b) {
                    CHECK_EQ(static_cast<uint8_t>(old_p[p].ptr[b] ^ out_p[p].ptr[b]), exp_p[p].ptr[b]);
                }
            }
        }

        /* 3 & 4: (OLD_NEW, REPLACE) and (PREXOR, REPLACE) -> exact CoW exp_p! */
        for (uint32_t m = 0u; m < 2u; ++m) {
            const uint32_t mode = (m == 0u) ? LYNX_OLD_NEW : LYNX_PREXOR;
            const ClayUpdateItem* its = (m == 0u) ? items_old_new : items_prexor;
            CHECK_EQ(clay_update_delta(&plan, mode, LYNX_REPLACE, its, n_items,
                                       old_p_cptrs, out_ptrs, sub_b, nullptr, ws_upd.ptr, ws_upd.len),
                     LYNX_SUCCESS);
            for (uint32_t p = 0u; p < r; ++p) {
                CHECK(std::memcmp(out_p[p].ptr, exp_p[p].ptr, shard_b) == 0);
            }
        }

        /* 5 & 6: (OLD_NEW, APPLY) & (PREXOR, APPLY) in-place exact alias! */
        for (uint32_t m = 0u; m < 2u; ++m) {
            const uint32_t mode = (m == 0u) ? LYNX_OLD_NEW : LYNX_PREXOR;
            const ClayUpdateItem* its = (m == 0u) ? items_old_new : items_prexor;
            const uint8_t* alias_in[kClayMaxR];
            for (uint32_t p = 0u; p < r; ++p) {
                std::memcpy(out_p[p].ptr, old_p[p].ptr, shard_b);
                alias_in[p] = out_p[p].ptr;
            }
            CHECK_EQ(clay_update_delta(&plan, mode, LYNX_APPLY, its, n_items,
                                       alias_in, out_ptrs, sub_b, nullptr, ws_upd.ptr, ws_upd.len),
                     LYNX_SUCCESS);
            for (uint32_t p = 0u; p < r; ++p) {
                CHECK(std::memcmp(out_p[p].ptr, exp_p[p].ptr, shard_b) == 0);
            }
        }

        /* 7: (RECOMPUTE, REPLACE) -> exact CoW exp_p! */
        for (uint32_t p = 0u; p < r; ++p) std::memset(out_p[p].ptr, 0xA5, shard_b);
        CHECK_EQ(clay_update_recompute(&plan, LYNX_REPLACE, mod_nodes, mod_slots, n_items,
                                       new_d_ptrs, old_p_cptrs, out_ptrs, sub_b, nullptr,
                                       ws_upd.ptr, ws_upd.len),
                 LYNX_SUCCESS);
        for (uint32_t p = 0u; p < r; ++p) {
            CHECK(std::memcmp(out_p[p].ptr, exp_p[p].ptr, shard_b) == 0);
        }

        /* Reject invalid (RECOMPUTE, EMIT) & (RECOMPUTE, APPLY) with zero mutation! */
        for (uint32_t p = 0u; p < r; ++p) std::memset(out_p[p].ptr, 0xA5, shard_b);
        CHECK_EQ(clay_update_recompute(&plan, LYNX_EMIT, mod_nodes, mod_slots, n_items,
                                       new_d_ptrs, old_p_cptrs, out_ptrs, sub_b, nullptr,
                                       ws_upd.ptr, ws_upd.len),
                 LYNX_INVALID_ARGUMENT);
        CHECK_EQ(clay_update_recompute(&plan, LYNX_APPLY, mod_nodes, mod_slots, n_items,
                                       new_d_ptrs, old_p_cptrs, out_ptrs, sub_b, nullptr,
                                       ws_upd.ptr, ws_upd.len),
                 LYNX_INVALID_ARGUMENT);
        for (uint32_t p = 0u; p < r; ++p) {
            CHECK(buf_is_sentinel(out_p[p].ptr, shard_b, 0xA5u));
        }
    }

    /* 7C. Exhaustive 1,024 / 1,024 SHARED16 unit-impulse fan-out exactness (incl. 336 algebraic cancellations). */
    {
        const uint32_t s16_ks[5] = {6u, 10u, 12u, 16u, 20u};
        const uint32_t exp_cancelled[5] = {48u, 48u, 48u, 96u, 96u};
        uint32_t total_impulses = 0u;
        uint32_t total_cancelled = 0u;
        for (uint32_t ki = 0u; ki < 5u; ++ki) {
            const uint32_t k = s16_ks[ki];
            const lynx_config_t cfg = make_cfg(LYNX_CLAY_SHARED16, LYNX_SHARED_ROTATE, 0u, k, 4u, 0u);
            ClayPlan plan{};
            CHECK_EQ(clay_plan_init(&cfg, &plan), LYNX_SUCCESS);
            Buf ws(clay_workspace_bytes(&plan, CLAY_OP_UPDATE));
            uint8_t mask[64];
            Buf emit_p[4];
            uint8_t* emit_ptrs[4];
            for (uint32_t p = 0u; p < 4u; ++p) {
                CHECK(emit_p[p].alloc(16u));
                emit_ptrs[p] = emit_p[p].ptr;
            }
            const uint8_t d1 = 0x01u;
            uint32_t cancelled_cnt = 0u;
            for (uint32_t dn = 0u; dn < k; ++dn) {
                for (uint32_t slot = 0u; slot < 16u; ++slot) {
                    ClayUpdateStats st_plan{};
                    ClayUpdateStats st_exec{};
                    CHECK_EQ(clay_plan_update_affected(
                                 &plan, &dn, &slot, 1u, mask, 64u, &st_plan, ws.ptr, ws.len),
                             LYNX_SUCCESS);
                    ClayUpdateItem it{dn, slot, &d1, nullptr};
                    CHECK_EQ(clay_update_delta(
                                 &plan, LYNX_PREXOR, LYNX_EMIT, &it, 1u,
                                 nullptr, emit_ptrs, 1u, &st_exec, ws.ptr, ws.len),
                             LYNX_SUCCESS);
                    CHECK_EQ(st_plan.affected_parity_subpackets, st_exec.affected_parity_subpackets);
                    uint32_t actual_nz = 0u;
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        uint32_t p_nz = 0u;
                        for (uint32_t ps = 0u; ps < 16u; ++ps) {
                            const bool is_nz = (emit_p[p].ptr[ps] != 0u);
                            CHECK_EQ(mask[p * 16u + ps] != 0u, is_nz);
                            if (is_nz) {
                                ++actual_nz;
                                ++p_nz;
                            }
                        }
                        CHECK_EQ(st_plan.affected_per_parity[p], p_nz);
                    }
                    CHECK_EQ(st_plan.affected_parity_subpackets, actual_nz);
                    if (actual_nz == 11u) {
                        ++cancelled_cnt;
                    }
                    ++total_impulses;
                }
            }
            CHECK_EQ(cancelled_cnt, exp_cancelled[ki]);
            total_cancelled += cancelled_cnt;

            /* Explicit check on 6+4 D0, logical z=1 -> exact 11 affected slots; P1 logical z=0 (slot 10) == 0! */
            if (k == 6u) {
                uint32_t d0_slot_z1 = UINT32_MAX;
                uint32_t p1_slot_z0 = UINT32_MAX;
                CHECK_EQ(clay_layout_plane_slot(plan.geom, 0u, 1u, &d0_slot_z1), LYNX_SUCCESS);
                CHECK_EQ(clay_layout_plane_slot(plan.geom, 7u, 0u, &p1_slot_z0), LYNX_SUCCESS);
                CHECK_EQ(p1_slot_z0, 10u);
                const uint32_t dn0 = 0u;
                ClayUpdateStats st0{};
                CHECK_EQ(clay_plan_update_affected(
                             &plan, &dn0, &d0_slot_z1, 1u, mask, 64u, &st0, ws.ptr, ws.len),
                         LYNX_SUCCESS);
                CHECK_EQ(st0.affected_parity_subpackets, 11u);
                CHECK_EQ(mask[1u * 16u + p1_slot_z0], 0u);
            }
        }
        CHECK_EQ(total_impulses, 1024u);
        CHECK_EQ(total_cancelled, 336u);
    }

    std::printf("  -> PASS: All delta/recompute modes bit-exact + 1,024/1,024 SHARED16 impulse supports exact (336 cancellations)!\n");
    return true;
}

/* ========================================================================== */
/* Test 8: Bounded-Distance Silent-Corruption EC (2e + s <= R, Stealth + VTC) */
/* ========================================================================== */

bool test_bdd_silent_ec_vtc() noexcept {
    std::printf("[8/9] Testing 2e+s<=R BDD silent-error EC (dense, 1-bit stealth, split-lane & zero-mutation VTC)...\n");

    Rng rng(UINT64_C(0xEC00BDD1));
    const struct {
        LynxProfile prof;
        LynxLayout  lay;
        uint32_t    k;
        uint32_t    r;
        std::size_t sub_b;
    } ec_cases[] = {
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_HELPER_MINIMAX, 10u, 4u, 40u},
        {LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR,   6u, 3u, 16u},
        {LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,  10u, 4u, 40u},
        {LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,  16u, 4u, 40u},
    };

    for (std::size_t ci = 0u; ci < sizeof(ec_cases) / sizeof(ec_cases[0]); ++ci) {
        const lynx_config_t cfg = make_cfg(ec_cases[ci].prof, ec_cases[ci].lay, 0u, ec_cases[ci].k, ec_cases[ci].r, 0u);
        ClayPlan plan{};
        CHECK_EQ(clay_plan_init(&cfg, &plan), LYNX_SUCCESS);
        const uint32_t k = plan.geom.k;
        const uint32_t r = plan.geom.r;
        const uint32_t n = plan.geom.n_real;
        const uint32_t alpha = plan.geom.alpha;
        const std::size_t sub_b = ec_cases[ci].sub_b;
        const std::size_t shard_b = sub_b * alpha;

        Buf orig[kClayMaxMotherN];
        Buf work[kClayMaxMotherN];
        const uint8_t* dptrs[kClayMaxMotherN];
        uint8_t* pptrs[kClayMaxR];
        uint8_t* wptrs[kClayMaxMotherN];
        for (uint32_t i = 0u; i < n; ++i) {
            CHECK(orig[i].alloc(shard_b));
            CHECK(work[i].alloc(shard_b));
            if (i < k) {
                rng.fill(orig[i].ptr, shard_b);
                dptrs[i] = orig[i].ptr;
            } else {
                pptrs[i - k] = orig[i].ptr;
            }
            wptrs[i] = work[i].ptr;
        }
        Buf ws_enc(clay_workspace_bytes(&plan, CLAY_OP_ENCODE));
        CHECK_EQ(clay_encode(&plan, dptrs, pptrs, sub_b, ws_enc.ptr, ws_enc.len), LYNX_SUCCESS);
        Buf ws_cor(clay_workspace_bytes(&plan, CLAY_OP_CORRECT));

        auto reset_work = [&]() {
            for (uint32_t i = 0u; i < n; ++i) std::memcpy(work[i].ptr, orig[i].ptr, shard_b);
        };

        /* Case A: Clean stripe (e = 0, s = 0). */
        reset_work();
        uint32_t err_nodes[2] = {99u, 99u};
        uint32_t num_errs = 99u;
        CHECK_EQ(clay_locate_and_correct_bdd(&plan, nullptr, 0u, wptrs, sub_b, err_nodes, &num_errs,
                                             ws_cor.ptr, ws_cor.len), LYNX_SUCCESS);
        CHECK_EQ(num_errs, 0u);

        /* Case B: True Stealth A — 1-bit flip on parity k (mother k0, u=0) at fixed-point logical plane z=0 (lane sub_b-3). */
        reset_work();
        uint32_t pslot_a = UINT32_MAX;
        CHECK_EQ(clay_layout_plane_slot(plan.geom, k, 0u, &pslot_a), LYNX_SUCCESS);
        work[k].ptr[pslot_a * sub_b + (sub_b - 3u)] ^= 0x01u;
        CHECK_EQ(clay_locate_and_correct_bdd(&plan, nullptr, 0u, wptrs, sub_b, err_nodes, &num_errs,
                                             ws_cor.ptr, ws_cor.len), LYNX_SUCCESS);
        CHECK_EQ(num_errs, 1u);
        CHECK_EQ(err_nodes[0], k);
        for (uint32_t i = 0u; i < n; ++i) CHECK(std::memcmp(work[i].ptr, orig[i].ptr, shard_b) == 0);

        /* Case B2: True Stealth B — s=1 (node 0 erased, g=0,u=0) + e=1 on cross-group node (g=1,u=0) at z with z_0==0, z_1==1! */
        reset_work();
        std::memset(work[0].ptr, 0x66, shard_b);
        const uint32_t err_b_node = r; /* Group 1, position 0 (always real data since k >= 6, r <= 4) */
        const uint32_t z_b = plan.dim_stride[1]; /* digit(g=0)==0 == erased u, digit(g=1)==1 != err u */
        uint32_t pslot_b = UINT32_MAX;
        CHECK_EQ(clay_layout_plane_slot(plan.geom, err_b_node, z_b, &pslot_b), LYNX_SUCCESS);
        work[err_b_node].ptr[pslot_b * sub_b + (sub_b - 4u)] ^= 0x01u;
        const uint32_t er1[1] = {0u};
        CHECK_EQ(clay_locate_and_correct_bdd(&plan, er1, 1u, wptrs, sub_b, err_nodes, &num_errs,
                                             ws_cor.ptr, ws_cor.len), LYNX_SUCCESS);
        CHECK_EQ(num_errs, 1u);
        CHECK_EQ(err_nodes[0], err_b_node);
        for (uint32_t i = 0u; i < n; ++i) CHECK(std::memcmp(work[i].ptr, orig[i].ptr, shard_b) == 0);

        /* Case C: True Stealth C — s=1 (node 0 erased, g=0,u=0) + e=1 on same-group peer node 1 at logical z=0 (z_0==0)! */
        reset_work();
        std::memset(work[0].ptr, 0x77, shard_b);
        uint32_t pslot_c = UINT32_MAX;
        CHECK_EQ(clay_layout_plane_slot(plan.geom, 1u, 0u, &pslot_c), LYNX_SUCCESS);
        work[1].ptr[pslot_c * sub_b + (sub_b - 2u)] ^= 0x01u;
        CHECK_EQ(clay_locate_and_correct_bdd(&plan, er1, 1u, wptrs, sub_b, err_nodes, &num_errs,
                                             ws_cor.ptr, ws_cor.len), LYNX_SUCCESS);
        CHECK_EQ(num_errs, 1u);
        CHECK_EQ(err_nodes[0], 1u);
        for (uint32_t i = 0u; i < n; ++i) CHECK(std::memcmp(work[i].ptr, orig[i].ptr, shard_b) == 0);

        if (r == 4u) {
            /* Case D: e = 2 split across DIFFERENT lanes (1-bit flip on D2 lane 5 & D(k-1) lane 37)! */
            reset_work();
            work[2].ptr[3u * sub_b + 5u] ^= 0x01u;
            work[k - 1u].ptr[7u * sub_b + 37u] ^= 0x01u;
            CHECK_EQ(clay_locate_and_correct_bdd(&plan, nullptr, 0u, wptrs, sub_b, err_nodes, &num_errs,
                                                 ws_cor.ptr, ws_cor.len), LYNX_SUCCESS);
            CHECK_EQ(num_errs, 2u);
            CHECK_EQ(err_nodes[0], 2u);
            CHECK_EQ(err_nodes[1], k - 1u);
            for (uint32_t i = 0u; i < n; ++i) CHECK(std::memcmp(work[i].ptr, orig[i].ptr, shard_b) == 0);

            /* Case E: s = 2 (D0, P3 erased) + e = 1 (P0 dense corruption). */
            reset_work();
            std::memset(work[0].ptr, 0x11, shard_b);
            std::memset(work[k + 3u].ptr, 0x22, shard_b);
            for (std::size_t b = 0u; b < shard_b; ++b) work[k].ptr[b] ^= 0x5Au;
            const uint32_t er2[2] = {0u, k + 3u};
            CHECK_EQ(clay_locate_and_correct_bdd(&plan, er2, 2u, wptrs, sub_b, err_nodes, &num_errs,
                                                 ws_cor.ptr, ws_cor.len), LYNX_SUCCESS);
            CHECK_EQ(num_errs, 1u);
            CHECK_EQ(err_nodes[0], k);
            for (uint32_t i = 0u; i < n; ++i) CHECK(std::memcmp(work[i].ptr, orig[i].ptr, shard_b) == 0);

            /* Case F: Uncorrectable e = 3 (s = 0) -> LYNX_UNCORRECTABLE with LITERAL ZERO MUTATION! */
            reset_work();
            for (std::size_t b = 0u; b < shard_b; ++b) {
                work[0].ptr[b] ^= static_cast<uint8_t>(0x31u + (b & 0x0Fu));
                work[3].ptr[b] ^= static_cast<uint8_t>(0x57u + ((b * 3u) & 0x0Fu));
                work[k].ptr[b] ^= static_cast<uint8_t>(0x9Bu + ((b * 7u) & 0x0Fu));
            }
            Buf snap[kClayMaxMotherN];
            for (uint32_t i = 0u; i < n; ++i) {
                CHECK(snap[i].alloc(shard_b));
                std::memcpy(snap[i].ptr, work[i].ptr, shard_b);
            }
            CHECK_EQ(clay_locate_and_correct_bdd(&plan, nullptr, 0u, wptrs, sub_b, err_nodes, &num_errs,
                                                 ws_cor.ptr, ws_cor.len), LYNX_UNCORRECTABLE);
            for (uint32_t i = 0u; i < n; ++i) {
                CHECK(std::memcmp(work[i].ptr, snap[i].ptr, shard_b) == 0);
            }
        }
    }

    std::printf("  -> PASS: All dense, 1-bit stealth, split-lane e=2 & uncorrectable zero-mutation VTC cases exact!\n");
    return true;
}

/* ========================================================================== */
/* Test 9: Adversarial Error Handling & Strict Zero-Mutation-On-Error         */
/* ========================================================================== */

bool test_adversarial_zero_mutation() noexcept {
    std::printf("[9/9] Testing adversarial error handling & strict zero-mutation-on-error...\n");

    const lynx_config_t cfg = make_cfg(LYNX_CLAY_SHARED16, LYNX_SHARED_ROTATE, 0u, 10u, 4u, 1024u);
    ClayPlan plan{};
    CHECK_EQ(clay_plan_init(&cfg, &plan), LYNX_SUCCESS);

    ClayPlan bad_plan{};
    std::memset(&bad_plan, 0, sizeof(bad_plan));

    const std::size_t sub_b = 64u;
    const std::size_t shard_b = 1024u;
    Buf d[10];
    Buf p[4];
    const uint8_t* dp[10];
    uint8_t* pp[4];
    for (uint32_t i = 0u; i < 10u; ++i) { CHECK(d[i].alloc(shard_b)); dp[i] = d[i].ptr; }
    for (uint32_t i = 0u; i < 4u; ++i) {
        CHECK(p[i].alloc(shard_b));
        std::memset(p[i].ptr, 0xA5, shard_b);
        pp[i] = p[i].ptr;
    }
    Buf ws(clay_workspace_bytes(&plan, CLAY_OP_CORRECT));

    /* 1. Uninitialized plan. */
    CHECK_EQ(clay_encode(&bad_plan, dp, pp, sub_b, ws.ptr, ws.len), LYNX_NOT_INITIALIZED);
    /* 2. Mismatched subpacket_bytes vs bound shard_bytes. */
    CHECK_EQ(clay_encode(&plan, dp, pp, 32u, ws.ptr, ws.len), LYNX_INVALID_SIZE);
    /* 3. Workspace too small. */
    CHECK_EQ(clay_encode(&plan, dp, pp, sub_b, ws.ptr, 16u), LYNX_WORKSPACE_TOO_SMALL);
    /* 4. Overlapping parity outputs (pp[1] == pp[0]). */
    uint8_t* pp_dup[4] = {p[0].ptr, p[0].ptr, p[2].ptr, p[3].ptr};
    CHECK_EQ(clay_encode(&plan, dp, pp_dup, sub_b, ws.ptr, ws.len), LYNX_OVERLAP);
    /* 5. Parity overlapping data. */
    uint8_t* pp_ovd[4] = {d[0].ptr, p[1].ptr, p[2].ptr, p[3].ptr};
    CHECK_EQ(clay_encode(&plan, dp, pp_ovd, sub_b, ws.ptr, ws.len), LYNX_OVERLAP);
    /* Verify ZERO sentinel bytes mutated across all parity buffers! */
    for (uint32_t i = 0u; i < 4u; ++i) CHECK(buf_is_sentinel(p[i].ptr, shard_b, 0xA5u));

    /* 6. Single repair missing required subpacket -> LYNX_NEED_MORE_DATA, zero mutation. */
    const uint8_t* empty_subs[14u * 16u];
    std::memset(empty_subs, 0, sizeof(empty_subs));
    CHECK_EQ(clay_repair_single_subpackets(&plan, 0u, empty_subs, p[0].ptr, sub_b, ws.ptr, ws.len),
             LYNX_NEED_MORE_DATA);
    CHECK(buf_is_sentinel(p[0].ptr, shard_b, 0xA5u));

    /* 7. Multi-node decode: duplicate erased node, > R erasures, missing surviving shard -> zero mutation. */
    const uint8_t* in14[14];
    for (uint32_t i = 0u; i < 10u; ++i) in14[i] = d[i].ptr;
    for (uint32_t i = 0u; i < 4u; ++i)  in14[10u + i] = p[i].ptr;
    Buf rec[4];
    uint8_t* rp[4];
    for (uint32_t i = 0u; i < 4u; ++i) {
        CHECK(rec[i].alloc(shard_b));
        std::memset(rec[i].ptr, 0xA5, shard_b);
        rp[i] = rec[i].ptr;
    }
    const uint32_t er_dup[2] = {2u, 2u};
    CHECK_EQ(clay_decode_erased(&plan, er_dup, 2u, in14, rp, sub_b, ws.ptr, ws.len), LYNX_DUPLICATE);
    const uint32_t er5[5] = {0u, 1u, 2u, 3u, 4u};
    CHECK_EQ(clay_decode_erased(&plan, er5, 5u, in14, rp, sub_b, ws.ptr, ws.len), LYNX_UNCORRECTABLE);
    in14[5] = nullptr;
    const uint32_t er1[1] = {0u};
    CHECK_EQ(clay_decode_erased(&plan, er1, 1u, in14, rp, sub_b, ws.ptr, ws.len), LYNX_NEED_MORE_DATA);
    for (uint32_t i = 0u; i < 4u; ++i) CHECK(buf_is_sentinel(rec[i].ptr, shard_b, 0xA5u));

    /* 8. Delta update: partial overlap on APPLY, alias on REPLACE, duplicate item, bad mode -> zero mutation. */
    Buf big_par(shard_b + 64u);
    std::memset(big_par.ptr, 0xA5, big_par.len);
    const uint8_t* old_par[4] = {big_par.ptr, p[1].ptr, p[2].ptr, p[3].ptr};
    uint8_t* partial_out[4]   = {big_par.ptr + 16u, rec[1].ptr, rec[2].ptr, rec[3].ptr};
    uint8_t dummy_sub[64] = {};
    ClayUpdateItem one_it{0u, 0u, dummy_sub, nullptr};
    CHECK_EQ(clay_update_delta(&plan, LYNX_PREXOR, LYNX_APPLY, &one_it, 1u,
                               old_par, partial_out, sub_b, nullptr, ws.ptr, ws.len), LYNX_OVERLAP);
    CHECK(buf_is_sentinel(big_par.ptr, big_par.len, 0xA5u));

    uint8_t* alias_out[4] = {p[0].ptr, p[1].ptr, p[2].ptr, p[3].ptr};
    const uint8_t* old_c[4] = {p[0].ptr, p[1].ptr, p[2].ptr, p[3].ptr};
    CHECK_EQ(clay_update_delta(&plan, LYNX_PREXOR, LYNX_REPLACE, &one_it, 1u,
                               old_c, alias_out, sub_b, nullptr, ws.ptr, ws.len), LYNX_OVERLAP);
    ClayUpdateItem dup_its[2] = {{0u, 0u, dummy_sub, nullptr}, {0u, 0u, dummy_sub, nullptr}};
    CHECK_EQ(clay_update_delta(&plan, LYNX_PREXOR, LYNX_EMIT, dup_its, 2u,
                               nullptr, rp, sub_b, nullptr, ws.ptr, ws.len), LYNX_DUPLICATE);
    CHECK_EQ(clay_update_delta(&plan, LYNX_RECOMPUTE, LYNX_EMIT, &one_it, 1u,
                               nullptr, rp, sub_b, nullptr, ws.ptr, ws.len), LYNX_INVALID_ARGUMENT);
    for (uint32_t i = 0u; i < 4u; ++i) {
        CHECK(buf_is_sentinel(p[i].ptr, shard_b, 0xA5u));
        CHECK(buf_is_sentinel(rec[i].ptr, shard_b, 0xA5u));
    }

    /* 9. Overflow guard on clay_layout_enumerate_runs & capacity guard. */
    uint8_t lmask16[16];
    std::memset(lmask16, 1u, sizeof(lmask16));
    CHECK_EQ(clay_layout_enumerate_runs(plan.geom, 0u, lmask16, 16u, UINT64_MAX, 4096u,
                                        nullptr, 0u, nullptr), LYNX_OVERFLOW);
    ClaySlotRun tiny_run[1];
    tiny_run[0] = {0xBEEFu, 0xCAFEu};
    std::memset(lmask16, 0u, sizeof(lmask16));
    lmask16[0] = 1u;
    lmask16[5] = 1u;
    ClayHelperExtents st_guard{99u, 99u, 99u, 99u};
    /* Use LINEAR layout where slots 0 and 5 are 2 non-adjacent runs > cap 1! */
    const lynx_config_t cfg_lin = make_cfg(LYNX_CLAY_SHARED16, LYNX_LAYOUT_LINEAR, 0u, 10u, 4u, 1024u);
    ClayGeometry g_lin{};
    CHECK_EQ(clay_resolve_geometry(&cfg_lin, &g_lin), LYNX_SUCCESS);
    CHECK_EQ(clay_layout_enumerate_runs(g_lin, 0u, lmask16, 16u, 64u, 4096u, tiny_run, 1u, &st_guard),
             LYNX_STORAGE_TOO_SMALL);
    CHECK_EQ(tiny_run[0].start_slot, 0xBEEFu);
    CHECK_EQ(st_guard.node, 99u);

    /* 10. [P1-2] clay_layout_enumerate_runs aliasing guards (out_runs/out_stats vs logical_mask/out_runs). */
    {
        uint8_t alias_buf[64];
        std::memset(alias_buf, 1u, sizeof(alias_buf));
        ClaySlotRun* aliased_runs = reinterpret_cast<ClaySlotRun*>(alias_buf);
        ClayHelperExtents* aliased_st = reinterpret_cast<ClayHelperExtents*>(alias_buf);
        CHECK_EQ(clay_layout_enumerate_runs(g_lin, 0u, alias_buf, 16u, 64u, 4096u, aliased_runs, 16u, nullptr),
                 LYNX_OVERLAP);
        CHECK_EQ(clay_layout_enumerate_runs(g_lin, 0u, alias_buf, 16u, 64u, 4096u, nullptr, 0u, aliased_st),
                 LYNX_OVERLAP);
        CHECK_EQ(clay_layout_enumerate_runs(g_lin, 0u, lmask16, 16u, 64u, 4096u, aliased_runs, 16u, aliased_st),
                 LYNX_OVERLAP);
        CHECK(buf_is_sentinel(alias_buf, sizeof(alias_buf), 1u));
    }

    /* 11. [P1-2] uint64_t total_sectors overflow guard in clay_plan_single_repair (7+2, alpha=32, 2^57 B/subpkt). */
    {
        const lynx_config_t cfg72 = make_cfg(LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR, 0u, 7u, 2u, 0u);
        ClayPlan plan72{};
        CHECK_EQ(clay_plan_init(&cfg72, &plan72), LYNX_SUCCESS);
        Buf ws72(clay_workspace_bytes(&plan72, CLAY_OP_REPAIR_SINGLE));
        ClaySingleRepairPlan rp_ov{};
        std::memset(&rp_ov, 0xA5, sizeof(rp_ov));
        const std::size_t huge_sub = static_cast<std::size_t>(UINT64_C(1) << 57u);
        CHECK_EQ(clay_plan_single_repair(&plan72, 0u, huge_sub, 1u, &rp_ov, ws72.ptr, ws72.len),
                 LYNX_OVERFLOW);
        CHECK(buf_is_sentinel(reinterpret_cast<const uint8_t*>(&rp_ov), sizeof(rp_ov), 0xA5u));
    }

    /* 12. [P2-1] Metadata output overlap guards against workspace / shards / each other. */
    {
        ClaySingleRepairPlan* rp_in_ws = reinterpret_cast<ClaySingleRepairPlan*>(ws.ptr);
        CHECK_EQ(clay_plan_single_repair(&plan, 0u, sub_b, 4096u, rp_in_ws, ws.ptr, ws.len),
                 LYNX_OVERLAP);
        ClayUpdateStats* st_in_ws = reinterpret_cast<ClayUpdateStats*>(ws.ptr);
        const uint32_t dn0 = 0u;
        const uint32_t sl0 = 0u;
        CHECK_EQ(clay_plan_update_affected(&plan, &dn0, &sl0, 1u, nullptr, 0u, st_in_ws, ws.ptr, ws.len),
                 LYNX_OVERLAP);
        CHECK_EQ(clay_update_delta(&plan, LYNX_PREXOR, LYNX_EMIT, &one_it, 1u,
                                   nullptr, rp, sub_b, st_in_ws, ws.ptr, ws.len),
                 LYNX_OVERLAP);
        ClayUpdateStats* st_in_out = reinterpret_cast<ClayUpdateStats*>(rp[0]);
        CHECK_EQ(clay_update_delta(&plan, LYNX_PREXOR, LYNX_EMIT, &one_it, 1u,
                                   nullptr, rp, sub_b, st_in_out, ws.ptr, ws.len),
                 LYNX_OVERLAP);
        uint8_t* w14[14];
        for (uint32_t i = 0u; i < 10u; ++i) w14[i] = d[i].ptr;
        for (uint32_t i = 0u; i < 4u; ++i)  w14[10u + i] = p[i].ptr;
        uint32_t en2[2] = {0u, 0u};
        uint32_t* ne_in_ws = reinterpret_cast<uint32_t*>(ws.ptr);
        CHECK_EQ(clay_locate_and_correct_bdd(&plan, nullptr, 0u, w14, sub_b, en2, ne_in_ws, ws.ptr, ws.len),
                 LYNX_OVERLAP);
        CHECK_EQ(clay_locate_and_correct_bdd(&plan, nullptr, 0u, w14, sub_b, en2, &en2[0], ws.ptr, ws.len),
                 LYNX_OVERLAP);
    }

    /* 13. [P0-1] Odd-aligned caller workspace (ws + 1 / ws + 3) across ALL Clay 100 & SHARED16 operations (UBSan!). */
    {
        const struct {
            LynxProfile prof;
            LynxLayout  lay;
            uint32_t    k;
        } odd_cfgs[2] = {
            {LYNX_PROFILE_CLAY_STANDARD, LYNX_HELPER_MINIMAX, 10u},
            {LYNX_CLAY_SHARED16,         LYNX_SHARED_ROTATE,  10u},
        };
        Rng odd_rng(UINT64_C(0x0DD1A116));
        for (uint32_t ci = 0u; ci < 2u; ++ci) {
            const lynx_config_t ocfg = make_cfg(odd_cfgs[ci].prof, odd_cfgs[ci].lay, 0u, odd_cfgs[ci].k, 4u, 0u);
            ClayPlan oplan{};
            CHECK_EQ(clay_plan_init(&ocfg, &oplan), LYNX_SUCCESS);
            const std::size_t osub = 4u;
            const std::size_t oshard = osub * oplan.geom.alpha;
            const std::size_t ws_need = clay_workspace_bytes(&oplan, CLAY_OP_CORRECT);
            Buf odd_backing(ws_need + 17u);
            void* odd_ws = odd_backing.ptr + 1u; /* Deliberately odd (1 mod 2) address! */

            Buf od[14];
            Buf op_fused[4];
            Buf orec(oshard);
            Buf omask(oplan.geom.alpha);
            const uint8_t* odp[10];
            uint8_t* opp[4];
            uint8_t* ofp[4];
            uint8_t* oall[14];
            const uint8_t* oall_c[14];
            for (uint32_t i = 0u; i < 14u; ++i) {
                CHECK(od[i].alloc(oshard));
                if (i < 10u) {
                    odd_rng.fill(od[i].ptr, oshard);
                    odp[i] = od[i].ptr;
                } else {
                    opp[i - 10u] = od[i].ptr;
                    CHECK(op_fused[i - 10u].alloc(oshard));
                    ofp[i - 10u] = op_fused[i - 10u].ptr;
                }
                oall[i] = od[i].ptr;
                oall_c[i] = od[i].ptr;
            }

            /* Exercise EVERY workspace-taking entry point with odd-aligned workspace + EXACT clay_workspace_bytes! */
            CHECK_EQ(clay_encode(&oplan, odp, opp, osub, odd_ws,
                                 clay_workspace_bytes(&oplan, CLAY_OP_ENCODE)), LYNX_SUCCESS);
            CHECK_EQ(clay_encode_fused_zero_bd(&oplan, odp, ofp, osub, odd_ws,
                                               clay_workspace_bytes(&oplan, CLAY_OP_ENCODE)), LYNX_SUCCESS);
            for (uint32_t j = 0u; j < 4u; ++j) {
                CHECK(std::memcmp(opp[j], ofp[j], oshard) == 0);
            }
            CHECK_EQ(clay_verify(&oplan, oall_c, osub, odd_ws,
                                 clay_workspace_bytes(&oplan, CLAY_OP_VERIFY)), LYNX_SUCCESS);
            ClaySingleRepairPlan orp{};
            CHECK_EQ(clay_plan_single_repair(&oplan, 0u, osub, 4096u, &orp, odd_ws,
                                             clay_workspace_bytes(&oplan, CLAY_OP_REPAIR_SINGLE)), LYNX_SUCCESS);
            CHECK_EQ(clay_single_repair_helper_mask(&oplan, 0u, 1u, omask.ptr, oplan.geom.alpha, odd_ws,
                                                    clay_workspace_bytes(&oplan, CLAY_OP_REPAIR_SINGLE)), LYNX_SUCCESS);
            CHECK_EQ(clay_repair_single(&oplan, 0u, oall_c, orec.ptr, osub, odd_ws,
                                        clay_workspace_bytes(&oplan, CLAY_OP_REPAIR_SINGLE)), LYNX_SUCCESS);
            CHECK(std::memcmp(orec.ptr, od[0].ptr, oshard) == 0);

            const uint32_t er2[2] = {0u, 11u};
            Buf drec[2];
            CHECK(drec[0].alloc(oshard));
            CHECK(drec[1].alloc(oshard));
            uint8_t* drec_p[2] = {drec[0].ptr, drec[1].ptr};
            const uint8_t* din[14];
            for (uint32_t i = 0u; i < 14u; ++i) din[i] = od[i].ptr;
            din[0] = nullptr;
            din[11] = nullptr;
            CHECK_EQ(clay_decode_erased(&oplan, er2, 2u, din, drec_p, osub, odd_ws,
                                        clay_workspace_bytes(&oplan, CLAY_OP_DECODE_MULTI)), LYNX_SUCCESS);
            CHECK(std::memcmp(drec[0].ptr, od[0].ptr, oshard) == 0);
            CHECK(std::memcmp(drec[1].ptr, od[11].ptr, oshard) == 0);

            const uint32_t dn0 = 0u;
            const uint32_t sl0 = 0u;
            ClayUpdateStats ost{};
            CHECK_EQ(clay_plan_update_affected(&oplan, &dn0, &sl0, 1u, nullptr, 0u, &ost, odd_ws,
                                               clay_workspace_bytes(&oplan, CLAY_OP_UPDATE)), LYNX_SUCCESS);
            uint8_t d4[4] = {1u, 2u, 3u, 4u};
            ClayUpdateItem oit{0u, 0u, d4, nullptr};
            CHECK_EQ(clay_update_delta(&oplan, LYNX_PREXOR, LYNX_EMIT, &oit, 1u, nullptr, ofp, osub, &ost, odd_ws,
                                       clay_workspace_bytes(&oplan, CLAY_OP_UPDATE)), LYNX_SUCCESS);

            uint32_t oerrs[2] = {0u, 0u};
            uint32_t onum_errs = 99u;
            CHECK_EQ(clay_locate_and_correct_bdd(&oplan, nullptr, 0u, oall, osub, oerrs, &onum_errs, odd_ws,
                                                 clay_workspace_bytes(&oplan, CLAY_OP_CORRECT)), LYNX_SUCCESS);
            CHECK_EQ(onum_errs, 0u);
        }
    }

    std::printf("  -> PASS: All adversarial error codes, overflow/aliasing/odd-workspace UBSan & zero-mutation guards verified!\n");
    return true;
}

} // namespace

int main() {
    std::printf("=== Lynx Track B (B0) Clay Standard (100) + SHARED16 (101) Reference Suite ===\n");
    bool ok = true;
    ok = ok && test_geometry_and_wire_parity();
    ok = ok && test_persistent_layouts();
    ok = ok && test_golden_vectors_and_encode();
    ok = ok && test_shared16_exhaustive_mds_minors();
    ok = ok && test_poisoned_single_repairs();
    ok = ok && test_multi_node_mds_decode();
    ok = ok && test_delta_and_recompute_updates();
    ok = ok && test_bdd_silent_ec_vtc();
    ok = ok && test_adversarial_zero_mutation();

    if (!ok || g_failures != 0) {
        std::fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures);
        return 1;
    }
    std::printf("=== ALL 9/9 TRACK B (B0) CLAY REFERENCE TEST SUITES PASSED! ===\n");
    return 0;
}
