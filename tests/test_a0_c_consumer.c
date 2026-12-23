/* Linked C11 v2 consumer for the static and shared libraries. */

#include "lynx/lynx.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int check_rc(LynxResult actual, LynxResult expected, const char *label) {
    if (actual != expected) {
        fprintf(stderr, "FAIL [%s]: got %d (%s), expected %d (%s)\n",
                label, actual, lynx_result_string(actual),
                expected, lynx_result_string(expected));
        return 1;
    }
    return 0;
}

static int test_describe_and_frozen_wire_vectors(void) {
    static const uint8_t exp_hash_101_10_4[32] = {
        0xb6u,0xd9u,0x9fu,0xc2u,0x92u,0x04u,0x6eu,0xaeu,
        0xa7u,0xcau,0x74u,0x30u,0xc5u,0x37u,0x9eu,0x57u,
        0xd4u,0xd9u,0x6cu,0x42u,0x9eu,0xa8u,0x25u,0x63u,
        0x5cu,0xa8u,0xbcu,0xf4u,0x0au,0x63u,0x48u,0xfeu
    };

    /* 1. Clay101 SHARED16 10+4 SHARED_ROTATE 4 KiB -> exact golden SHA-256 b6d99fc2... */
    lynx_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.profile     = LYNX_PROFILE_CLAY_SHARED16;
    cfg.layout      = LYNX_LAYOUT_SHARED_ROTATE;
    cfg.k           = 10u;
    cfg.r           = 4u;
    cfg.l           = 0u;
    cfg.shard_bytes = 4096u;

    lynx_info_t info;
    memset(&info, 0, sizeof(info));
    if (check_rc(lynx_describe(&cfg, LYNX_ISA_AUTO, &info), LYNX_SUCCESS, "describe clay101 10+4")) {
        return 1;
    }
    if (info.n != 14u || info.alpha != 16u || info.symbol_bytes != 1u ||
        info.distance != 5u || info.shard_multiple != 1024u ||
        memcmp(info.wire_hash.bytes, exp_hash_101_10_4, 32u) != 0) {
        fprintf(stderr, "FAIL: Clay101 10+4 info/wire_hash mismatch\n");
        return 1;
    }

    lynx_wire_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    if (check_rc(lynx_wire_unpack(&info.wire, &hdr), LYNX_SUCCESS, "wire_unpack 101")) return 1;
    lynx_wire_t repacked;
    memset(&repacked, 0, sizeof(repacked));
    if (check_rc(lynx_wire_pack(&hdr, &repacked), LYNX_SUCCESS, "wire_pack 101")) return 1;
    if (memcmp(repacked.bytes, info.wire.bytes, 64u) != 0) return 1;

    lynx_wire_header_t bad_hdr = hdr;
    bad_hdr.alpha = 0u;
    if (check_rc(lynx_wire_pack(&bad_hdr, &repacked), LYNX_WIRE_MISMATCH, "wire_pack alpha=0")) return 1;

    /* Reject creation selectors and distinguish retired wire IDs. */
    bad_hdr = hdr; bad_hdr.profile = (uint16_t)LYNX_PROFILE_AUTO;
    if (check_rc(lynx_wire_pack(&bad_hdr, &repacked), LYNX_WIRE_MISMATCH, "wire_pack prof=0")) return 1;
    bad_hdr = hdr; bad_hdr.family = (uint8_t)LYNX_CODE_WIDE; bad_hdr.profile = (uint16_t)200u;
    if (check_rc(lynx_wire_pack(&bad_hdr, &repacked), LYNX_UNSUPPORTED, "wire_pack prof=200")) return 1;
    bad_hdr = hdr; bad_hdr.family = (uint8_t)LYNX_CODE_WIDE; bad_hdr.profile = (uint16_t)210u;
    if (check_rc(lynx_wire_pack(&bad_hdr, &repacked), LYNX_UNSUPPORTED, "wire_pack prof=210")) return 1;
    bad_hdr = hdr; bad_hdr.layout = (uint16_t)LYNX_LAYOUT_AUTO;
    if (check_rc(lynx_wire_pack(&bad_hdr, &repacked), LYNX_WIRE_MISMATCH, "wire_pack layout=0")) return 1;

    lynx_info_t inspected;
    memset(&inspected, 0, sizeof(inspected));
    if (check_rc(lynx_inspect_wire(&info.wire, LYNX_ISA_AUTO, &inspected), LYNX_SUCCESS, "inspect_wire 101")) return 1;
    if (inspected.profile != LYNX_PROFILE_CLAY_SHARED16 || inspected.n != 14u) {
        return 1;
    }

    lynx_info_t info_from_wire;
    memset(&info_from_wire, 0, sizeof(info_from_wire));
    if (check_rc(lynx_inspect_wire(&info.wire, LYNX_ISA_SCALAR, &info_from_wire),
                 LYNX_SUCCESS, "describe from wire")) {
        return 1;
    }
    if (info_from_wire.isa != LYNX_ISA_SCALAR ||
        memcmp(info_from_wire.wire_hash.bytes, exp_hash_101_10_4, 32u) != 0) {
        return 1;
    }

    /* 2. Independently computed frozen 64-byte wire vectors across all 4 production winners! */
    static const struct {
        const char *name;
        LynxCode    fam;
        lynx_profile_t prof;
        LynxLayout  lay;
        uint32_t    k, r, l;
        uint64_t    shard_bytes;
        uint32_t    exp_alpha;
        uint32_t    exp_sym;
        uint32_t    exp_field_tag;
        uint32_t    exp_ring_param;
        uint32_t    exp_gen_tag;
        uint32_t    exp_group_tag;
        uint64_t    req_caps;
        uint64_t    forbid_caps;
        uint8_t     exp_sha[32];
    } wire_vectors[] = {
        {
            "101_shared16_6_4", LYNX_CODE_CLAY, LYNX_PROFILE_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE,
            6u, 4u, 0u, 4096u, 16u, 1u, 0x11Du, 0u, 0x07u, 8u,
            LYNX_CAP_MDS | LYNX_CAP_BDD, (UINT64_C(1) << 5),
            {0xf4u,0x08u,0xf8u,0x48u,0x64u,0x53u,0xedu,0x8bu,0x19u,0xafu,0xdau,0x09u,0x21u,0x5eu,0x43u,0x78u,
             0x3fu,0xdeu,0x5bu,0x6bu,0xd6u,0x12u,0x4fu,0x46u,0x7au,0xc3u,0xfdu,0x6eu,0x62u,0xc6u,0x66u,0xedu}
        },
        {
            "101_shared16_10_4", LYNX_CODE_CLAY, LYNX_PROFILE_CLAY_SHARED16, LYNX_LAYOUT_SHARED_ROTATE,
            10u, 4u, 0u, 4096u, 16u, 1u, 0x11Du, 0u, 0x07u, 12u,
            LYNX_CAP_MDS | LYNX_CAP_BDD, (UINT64_C(1) << 5),
            {0xb6u,0xd9u,0x9fu,0xc2u,0x92u,0x04u,0x6eu,0xaeu,0xa7u,0xcau,0x74u,0x30u,0xc5u,0x37u,0x9eu,0x57u,
             0xd4u,0xd9u,0x6cu,0x42u,0x9eu,0xa8u,0x25u,0x63u,0x5cu,0xa8u,0xbcu,0xf4u,0x0au,0x63u,0x48u,0xfeu}
        },
        {
            "230_flat_t16_64_16", LYNX_CODE_WIDE, LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR,
            64u, 16u, 0u, 1024u, 16u, 16u, 0x11Du, 16u, 0x00060002u, 0x50d8b1a6u,
            LYNX_CAP_MDS | LYNX_CAP_BDD, (UINT64_C(1) << 5),
            {0x31u,0x8eu,0x3fu,0xb7u,0xfcu,0x27u,0x69u,0xe4u,0x0eu,0x2fu,0x60u,0xddu,0x09u,0x47u,0x46u,0x61u,
             0xd5u,0x85u,0xa4u,0x7bu,0xa2u,0x6cu,0xcau,0x56u,0xd2u,0xb6u,0x17u,0x18u,0xc7u,0xf5u,0x86u,0x74u}
        },
        {
            "300_mr_f8_30_2_2", LYNX_CODE_LRC, LYNX_PROFILE_LRC_MR_SUMRANK, LYNX_LAYOUT_LINEAR,
            30u, 2u, 2u, 4096u, 1u, 1u, 0x11Du, 0u, 0x00980002u, 0xdb0e6878u,
            LYNX_CAP_MR | LYNX_CAP_AUTH_PMDS, LYNX_CAP_MDS,
            {0xf5u,0xddu,0xe7u,0x9du,0x01u,0xd6u,0x82u,0x40u,0x54u,0x0fu,0x2bu,0x1fu,0x5cu,0x2eu,0x98u,0x80u,
             0xc8u,0x2au,0xf2u,0xc9u,0x82u,0x3cu,0xb8u,0xe5u,0x0eu,0xc5u,0xa6u,0x1eu,0xadu,0xcfu,0x77u,0x53u}
        },
        {
            "300_mr_f16_q16_16_2_4", LYNX_CODE_LRC, LYNX_PROFILE_LRC_MR_SUMRANK, LYNX_LAYOUT_LINEAR,
            16u, 4u, 2u, 4096u, 1u, 2u, 0x11Du, 0x20u, 0x00980104u, 0x3857d5b6u,
            LYNX_CAP_MR | LYNX_CAP_AUTH_PMDS, LYNX_CAP_MDS,
            {0x84u,0x26u,0xeeu,0xbfu,0xb7u,0x06u,0x6bu,0x26u,0x50u,0x36u,0xbau,0xbdu,0xc4u,0x70u,0x98u,0xedu,
             0xa4u,0xbeu,0xb8u,0xbdu,0x57u,0x22u,0xf7u,0x08u,0xfeu,0x6du,0xe7u,0x3du,0x43u,0xb0u,0xaau,0xb2u}
        },
        {
            "300_mr_f16_q256_211_15_2", LYNX_CODE_LRC, LYNX_PROFILE_LRC_MR_SUMRANK, LYNX_LAYOUT_LINEAR,
            211u, 2u, 15u, 4096u, 1u, 2u, 0x11Du, 0x20u, 0x00020104u, 0xa5572cedu,
            LYNX_CAP_MR | LYNX_CAP_AUTH_PMDS, LYNX_CAP_MDS,
            {0xa4u,0xcau,0x62u,0xbbu,0x29u,0x0du,0x08u,0x23u,0xb0u,0x20u,0xe1u,0x3au,0xdeu,0xccu,0x62u,0xa7u,
             0x78u,0xa7u,0xdeu,0x4bu,0x5au,0x3eu,0xfbu,0xc3u,0x0eu,0x57u,0x81u,0x28u,0x7du,0xc9u,0xebu,0xb6u}
        },
        {
            "311_mr2_gf8_20_2_3", LYNX_CODE_LRC, LYNX_PROFILE_LRC_MR2_GF8, LYNX_LAYOUT_LINEAR,
            20u, 3u, 2u, 4096u, 1u, 1u, 0x11Du, 0u, 0x03112023u, 0x15480c79u,
            LYNX_CAP_MR | LYNX_CAP_BDD | LYNX_CAP_AUTH_PMDS | LYNX_CAP_LEAVES, LYNX_CAP_MDS,
            {0xc2u,0x62u,0xb0u,0xdau,0x78u,0x29u,0xedu,0xf0u,0x65u,0x22u,0xc3u,0x25u,0xa6u,0x18u,0x34u,0xa7u,
             0x50u,0xbeu,0x78u,0xebu,0xcau,0x2au,0x1bu,0x4cu,0x15u,0xceu,0x0au,0xd0u,0xfau,0x76u,0xafu,0x8bu}
        },
        {
            "311_mr2_gf8_20_2_3_circ", LYNX_CODE_LRC, LYNX_PROFILE_LRC_MR2_GF8, LYNX_LAYOUT_CIRCULAR_INTERLEAVED,
            20u, 3u, 2u, 4096u, 1u, 1u, 0x11Du, 0u, 0x03112023u, 0x15480c79u,
            LYNX_CAP_MR | LYNX_CAP_BDD | LYNX_CAP_AUTH_PMDS | LYNX_CAP_LEAVES, LYNX_CAP_MDS,
            {0x67u,0x21u,0xcdu,0x47u,0x02u,0xcfu,0x7bu,0x53u,0x46u,0x07u,0xe4u,0xa3u,0x59u,0x2au,0xb4u,0xc1u,
             0xcau,0x4au,0xacu,0x0cu,0xf1u,0x42u,0xafu,0xd0u,0xe4u,0xc8u,0xf8u,0x9bu,0xe1u,0xa2u,0xbau,0x56u}
        },
        {
            "312_mr3_gf8_21_3_3", LYNX_CODE_LRC, LYNX_PROFILE_LRC_MR3_GF8, LYNX_LAYOUT_LINEAR,
            21u, 3u, 3u, 4096u, 1u, 1u, 0x11Du, 0u, 0x03122133u, 0x5e6c2403u,
            LYNX_CAP_MR | LYNX_CAP_BDD | LYNX_CAP_AUTH_PMDS | LYNX_CAP_LEAVES, LYNX_CAP_MDS,
            {0x62u,0x47u,0xfeu,0x1au,0x94u,0x0au,0x83u,0x23u,0x50u,0x64u,0xe1u,0xebu,0x49u,0xb0u,0xebu,0xb3u,
             0xbdu,0xcfu,0x0eu,0xa5u,0x80u,0xb9u,0x59u,0x06u,0xcdu,0x23u,0xc3u,0xd9u,0xd4u,0xa0u,0x30u,0xc4u}
        }
    };

    for (size_t i = 0; i < sizeof(wire_vectors) / sizeof(wire_vectors[0]); ++i) {
        memset(&cfg, 0, sizeof(cfg));
        cfg.profile     = wire_vectors[i].prof;
        cfg.layout      = wire_vectors[i].lay;
        cfg.k           = wire_vectors[i].k;
        cfg.r           = wire_vectors[i].r;
        cfg.l           = wire_vectors[i].l;
        cfg.shard_bytes = wire_vectors[i].shard_bytes;
        memset(&info, 0, sizeof(info));
        if (check_rc(lynx_describe(&cfg, LYNX_ISA_AUTO, &info), LYNX_SUCCESS, wire_vectors[i].name)) {
            return 1;
        }
        if (info.alpha != wire_vectors[i].exp_alpha ||
            info.symbol_bytes != wire_vectors[i].exp_sym ||
            (info.caps & wire_vectors[i].req_caps) != wire_vectors[i].req_caps ||
            (info.caps & wire_vectors[i].forbid_caps) != 0u ||
            memcmp(info.wire_hash.bytes, wire_vectors[i].exp_sha, 32u) != 0) {
            fprintf(stderr, "FAIL: wire vector [%s] metadata or SHA-256 mismatch\n", wire_vectors[i].name);
            return 1;
        }
        memset(&hdr, 0, sizeof(hdr));
        if (check_rc(lynx_wire_unpack(&info.wire, &hdr), LYNX_SUCCESS, wire_vectors[i].name)) return 1;
        if (hdr.field_tag != wire_vectors[i].exp_field_tag ||
            hdr.ring_param != wire_vectors[i].exp_ring_param ||
            hdr.generator_tag != wire_vectors[i].exp_gen_tag ||
            hdr.group_tag != wire_vectors[i].exp_group_tag) {
            fprintf(stderr, "FAIL: wire vector [%s] tag mismatch\n", wire_vectors[i].name);
            return 1;
        }
        memset(&repacked, 0, sizeof(repacked));
        if (check_rc(lynx_wire_pack(&hdr, &repacked), LYNX_SUCCESS, wire_vectors[i].name)) return 1;
        if (memcmp(repacked.bytes, info.wire.bytes, 64u) != 0) return 1;
    }

    /* 3. Profile 300 boundary matrix (narrow Q=16 k_g=15 + wide Q=256 + rejects). */
    static const struct {
        uint32_t   k, l, h;
        LynxResult exp_rc;
        uint32_t   exp_sym;
    } p300_cases[] = {
        {12u,  2u, 2u, LYNX_SUCCESS,          1u},
        {30u,  2u, 1u, LYNX_SUCCESS,          1u},
        {30u,  2u, 2u, LYNX_SUCCESS,          1u},
        {210u, 14u, 2u, LYNX_SUCCESS,         1u},
        {16u,  2u, 4u, LYNX_SUCCESS,          2u},
        {211u, 15u, 2u, LYNX_SUCCESS,         2u},
        {32u,  2u, 2u, LYNX_SUCCESS,          2u},
        {32u,  2u, 3u, LYNX_INVALID_GEOMETRY, 0u},
        {211u, 15u, 4u, LYNX_INVALID_GEOMETRY, 0u}
    };
    for (size_t i = 0; i < sizeof(p300_cases) / sizeof(p300_cases[0]); ++i) {
        memset(&cfg, 0, sizeof(cfg));
        cfg.profile     = LYNX_PROFILE_LRC_MR_SUMRANK;
        cfg.layout      = LYNX_LAYOUT_LINEAR;
        cfg.k           = p300_cases[i].k;
        cfg.l           = p300_cases[i].l;
        cfg.r           = p300_cases[i].h;
        memset(&info, 0, sizeof(info));
        if (check_rc(lynx_describe(&cfg, LYNX_ISA_SCALAR, &info), p300_cases[i].exp_rc, "p300 boundary")) {
            return 1;
        }
        if (p300_cases[i].exp_rc == LYNX_SUCCESS && info.symbol_bytes != p300_cases[i].exp_sym) {
            return 1;
        }
    }

    /* 4. Profile 230 algebraic floor (256 B) vs mandatory divisibility grid (1024 B) + Clay101 & 311/312 boundaries. */
    memset(&cfg, 0, sizeof(cfg));
    cfg.profile = LYNX_PROFILE_TRANSPOSE_FLAT_T16;
    cfg.layout = LYNX_LAYOUT_LINEAR; cfg.k = 64u; cfg.r = 16u;
    cfg.shard_bytes = 256u;
    if (check_rc(lynx_describe(&cfg, LYNX_ISA_SCALAR, &info), LYNX_INVALID_SIZE, "p230 256B")) return 1;
    cfg.shard_bytes = 512u;
    if (check_rc(lynx_describe(&cfg, LYNX_ISA_SCALAR, &info), LYNX_INVALID_SIZE, "p230 512B")) return 1;
    cfg.shard_bytes = 768u;
    if (check_rc(lynx_describe(&cfg, LYNX_ISA_SCALAR, &info), LYNX_INVALID_SIZE, "p230 768B")) return 1;
    cfg.shard_bytes = 1024u;
    if (check_rc(lynx_describe(&cfg, LYNX_ISA_SCALAR, &info), LYNX_SUCCESS, "p230 1024B")) return 1;
    if (info.min_shard_bytes != 1024u || info.shard_multiple != 1024u) return 1;

    memset(&cfg, 0, sizeof(cfg));
    cfg.profile = LYNX_PROFILE_CLAY_SHARED16;
    cfg.k = 8u; cfg.r = 2u;
    if (check_rc(lynx_describe(&cfg, LYNX_ISA_SCALAR, &info), LYNX_INVALID_GEOMETRY, "clay101 8+2 invalid")) return 1;
    cfg.k = 10u; cfg.r = 4u; cfg.layout = LYNX_LAYOUT_LINEAR; cfg.layout_parameter = 1u;
    if (check_rc(lynx_describe(&cfg, LYNX_ISA_SCALAR, &info), LYNX_INVALID_ARGUMENT, "clay101 linear param=1")) return 1;
    cfg.layout = LYNX_LAYOUT_AUTO; cfg.layout_parameter = 0u;
    if (check_rc(lynx_describe(&cfg, LYNX_ISA_SCALAR, &info), LYNX_SUCCESS, "clay101 10+4 AUTO")) return 1;
    if (check_rc(lynx_wire_unpack(&info.wire, &hdr), LYNX_WIRE_MISMATCH, "wire_unpack S=0 rejected")) return 1;

    memset(&cfg, 0, sizeof(cfg));
    cfg.profile = LYNX_PROFILE_LRC_MR2_GF8;
    cfg.k = 20u; cfg.l = 2u; cfg.r = 4u;
    if (check_rc(lynx_describe(&cfg, LYNX_ISA_SCALAR, &info), LYNX_INVALID_GEOMETRY, "p311 r=4")) return 1;
    cfg.r = 3u; cfg.k = 21u;
    if (check_rc(lynx_describe(&cfg, LYNX_ISA_SCALAR, &info), LYNX_INVALID_GEOMETRY, "p311 k=21")) return 1;
    cfg.k = 19u; cfg.layout = LYNX_LAYOUT_CIRCULAR_INTERLEAVED;
    if (check_rc(lynx_describe(&cfg, LYNX_ISA_SCALAR, &info), LYNX_INVALID_GEOMETRY, "p311 odd k circular")) return 1;

    /* 5. All retired v1.0/v2.0 profiles (incl. non-MR 301) + reserved TIER-B profiles + retired layouts MUST return LYNX_UNSUPPORTED! */
    static const uint16_t retired[] = {
        100, 102, 103, 104, 200, 201, 202, 203, 204, 205, 210, 211, 212, 213,
        220, 221, 222, 223, 224, 225, 231, 232, 301, 302, 303, 304, 305, 306, 307,
        308, 309, 310, 400, 401
    };
    cfg = lynx_clay4(10, 4096);
    if (lynx_describe(&cfg, LYNX_ISA_AUTO, &info) != LYNX_SUCCESS) return 1;
    for (size_t i = 0; i < sizeof(retired) / sizeof(retired[0]); ++i) {
        lynx_wire_t stale = info.wire;
        stale.bytes[LYNX_WIRE_OFF_PROFILE] = (uint8_t)retired[i];
        stale.bytes[LYNX_WIRE_OFF_PROFILE + 1] = (uint8_t)(retired[i] >> 8);
        if (check_rc(lynx_wire_unpack(&stale, &hdr), LYNX_UNSUPPORTED, "retired wire")) return 1;
        cfg.profile = retired[i];
        if (check_rc(lynx_describe(&cfg, LYNX_ISA_AUTO, &inspected), LYNX_UNSUPPORTED, "retired config")) return 1;
    }
    for (uint32_t id = 2; id <= 10; ++id) {
        if (id == LYNX_LAYOUT_SHARED_ROTATE) continue;
        cfg = lynx_clay4(10, 4096);
        cfg.layout = id;
        if (lynx_describe(&cfg, LYNX_ISA_AUTO, &info) == LYNX_SUCCESS) return 1;
    }
    return 0;
}

static int test_recommender_matrix(void) {
    lynx_config_t req, rec;
    lynx_workload_t wl;


    /* 2. WIDE AUTO 64+16 selects Transpose-Flat-T16 (230)! */
    memset(&req, 0, sizeof(req));
    req.k = 64u; req.r = 16u; req.shard_bytes = 16384u;
    if (check_rc(lynx_recommend_profile(&req, NULL, &rec), LYNX_SUCCESS, "rec WIDE 64+16")) return 1;
    if (rec.profile != LYNX_PROFILE_TRANSPOSE_FLAT_T16 ||
        rec.layout != LYNX_LAYOUT_LINEAR) return 1;

    /* 3. Explicit WIDE 10+4 fails cleanly (never silently rewrites family to CLAY!). */
    memset(&req, 0, sizeof(req));
    req = lynx_wide16(4096); req.k = 10u; req.r = 4u;
    if (check_rc(lynx_recommend_profile(&req, NULL, &rec), LYNX_INVALID_GEOMETRY, "rec WIDE 10+4")) return 1;

    /* 4. CLAY AUTO 10+4 and 16+4 select SHARED16 (101) + SHARED_ROTATE! */
    memset(&req, 0, sizeof(req));
    req.k = 10u; req.r = 4u; req.shard_bytes = 4096u;
    if (check_rc(lynx_recommend_profile(&req, NULL, &rec), LYNX_SUCCESS, "rec CLAY 10+4")) return 1;
    if (rec.profile != LYNX_PROFILE_CLAY_SHARED16 || rec.layout != LYNX_LAYOUT_SHARED_ROTATE) return 1;

    /* 5. LRC AUTO: r=4 selects MR Sum-Rank 300; r=3 selects Exact-MR GF(2^8) 311 (l=2) / 312 (l=3); r=2 MUTABLE selects 311! */
    memset(&req, 0, sizeof(req));
    req.k = 16u; req.l = 2u; req.r = 4u; req.shard_bytes = 4096u;
    if (check_rc(lynx_recommend_profile(&req, NULL, &rec), LYNX_SUCCESS, "rec 16+2+4 default")) return 1;
    if (rec.profile != LYNX_PROFILE_LRC_MR_SUMRANK) return 1;
    memset(&wl, 0, sizeof(wl));
    wl.workload = LYNX_MUTABLE;
    if (check_rc(lynx_recommend_profile(&req, &wl, &rec), LYNX_SUCCESS, "rec 16+2+4 MUTABLE -> 300 (r=4)")) return 1;
    if (rec.profile != LYNX_PROFILE_LRC_MR_SUMRANK) return 1;
    req.k = 20u; req.l = 2u; req.r = 3u;
    if (check_rc(lynx_recommend_profile(&req, NULL, &rec), LYNX_SUCCESS, "rec 20+2+3 -> 311")) return 1;
    if (rec.profile != LYNX_PROFILE_LRC_MR2_GF8) return 1;
    req.k = 21u; req.l = 3u; req.r = 3u;
    if (check_rc(lynx_recommend_profile(&req, NULL, &rec), LYNX_SUCCESS, "rec 21+3+3 -> 312")) return 1;
    if (rec.profile != LYNX_PROFILE_LRC_MR3_GF8) return 1;
    req.k = 12u; req.l = 2u; req.r = 2u;
    if (check_rc(lynx_recommend_profile(&req, &wl, &rec), LYNX_SUCCESS, "rec 12+2+2 MUTABLE -> 311")) return 1;
    if (rec.profile != LYNX_PROFILE_LRC_MR2_GF8) return 1;

    /* 6. LRC AUTO 32+4+4 selects Sum-Rank 300! */
    memset(&req, 0, sizeof(req));
    req.k = 32u; req.l = 4u; req.r = 4u; req.shard_bytes = 4096u;
    if (check_rc(lynx_recommend_profile(&req, NULL, &rec), LYNX_SUCCESS, "rec 32+4+4")) return 1;
    if (rec.profile != LYNX_PROFILE_LRC_MR_SUMRANK) return 1;

    /* 7. Order-independent recommender error precedence & impossible caps rejected. */
    memset(&req, 0, sizeof(req));
    req.profile = LYNX_PROFILE_AUTO; req.layout = LYNX_LAYOUT_AUTO;
    req.layout_parameter = 1u; req.k = 64u; req.r = 16u;
    if (check_rc(lynx_recommend_profile(&req, NULL, &rec), LYNX_INVALID_ARGUMENT, "rec WIDE AUTO param=1")) return 1;

    memset(&req, 0, sizeof(req));
    memset(&wl, 0, sizeof(wl));
    req.k = 10u; req.r = 4u; req.l = 0u; wl.require_caps = LYNX_CAP_MR;
    if (check_rc(lynx_recommend_profile(&req, &wl, &rec), LYNX_UNSUPPORTED, "rec AUTO 10+4 MR")) return 1;

    return 0;
}

static int test_xor_diff_and_auth_gates(void) {
    /* 1. Multi-ISA dispatched lynx_xor_diff across varied sizes + aliasing rules. */
    uint8_t a[4100];
    uint8_t b[4100];
    uint8_t d[4100];
    for (size_t i = 0; i < sizeof(a); ++i) {
        a[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);
        b[i] = (uint8_t)((i * 91u + 5u) & 0xFFu);
    }
    static const size_t lengths[] = {0u, 1u, 7u, 15u, 16u, 31u, 32u, 63u, 64u, 65u, 129u, 1024u, 4097u};
    for (size_t li = 0; li < sizeof(lengths) / sizeof(lengths[0]); ++li) {
        const size_t n = lengths[li];
        if (check_rc(lynx_xor_diff(a + 1u, b + 2u, d + 3u, n), LYNX_SUCCESS, "xor_diff disjoint")) {
            return 1;
        }
        for (size_t i = 0; i < n; ++i) {
            if (d[3u + i] != (uint8_t)(a[1u + i] ^ b[2u + i])) {
                fprintf(stderr, "FAIL: xor_diff mismatch at len=%zu idx=%zu\n", n, i);
                return 1;
            }
        }
    }
    /* Exact diff == old_data alias permitted; partial / diff == new_data / 3-way rejected. */
    uint8_t inplace[137];
    memcpy(inplace, a, sizeof(inplace));
    if (check_rc(lynx_xor_diff(inplace, b, inplace, sizeof(inplace)), LYNX_SUCCESS, "xor_diff inplace")) {
        return 1;
    }
    for (size_t i = 0; i < sizeof(inplace); ++i) {
        if (inplace[i] != (uint8_t)(a[i] ^ b[i])) return 1;
    }
    if (check_rc(lynx_xor_diff(inplace, b, inplace + 1u, 32u), LYNX_OVERLAP, "xor_diff partial")) return 1;
    if (check_rc(lynx_xor_diff(a, inplace, inplace, 32u), LYNX_OVERLAP, "xor_diff dst==new")) return 1;
    if (check_rc(lynx_xor_diff(inplace, inplace, inplace, 32u), LYNX_OVERLAP, "xor_diff 3-way")) return 1;

    /* 2. Mandatory pre-read LYNX_AUTH_REQUIRED on LYNX_EC_AUTH_PMDS! */
    lynx_ec_request_t ec;
    memset(&ec, 0, sizeof(ec));
    ec.mode        = LYNX_EC_AUTH_PMDS;

    lynx_exec_t exec;
    memset(&exec, 0, sizeof(exec));
    exec.workers     = 1u;

    lynx_in_t in;
    memset(&in, 0, sizeof(in));

    lynx_out_t out;
    memset(&out, 0, sizeof(out));

    lynx_ec_result_t rep;
    memset(&rep, 0, sizeof(rep));

    if (check_rc(lynx_locate(NULL, &ec, &in, &rep, &exec), LYNX_AUTH_REQUIRED, "locate PMDS no-auth")) return 1;
    if (check_rc(lynx_correct_views(NULL, &ec, &out, &rep, &exec), LYNX_AUTH_REQUIRED, "correct PMDS no-auth")) return 1;

    lynx_leaf_t leaf;
    memset(&leaf, 0, sizeof(leaf));
    lynx_integrity_t leaf_auth;
    memset(&leaf_auth, 0, sizeof(leaf_auth));
    leaf_auth.scheme      = LYNX_LEAF_SHA256;
    leaf_auth.leaves      = &leaf;
    leaf_auth.leaf_count  = 1u;
    exec.auth = &leaf_auth;
    if (check_rc(lynx_locate(NULL, &ec, &in, &rep, &exec), LYNX_AUTH_REQUIRED, "locate PMDS leaf-only")) return 1;
    if (check_rc(lynx_correct_views(NULL, &ec, &out, &rep, &exec), LYNX_AUTH_REQUIRED, "correct PMDS leaf-only")) return 1;


    lynx_integrity_t stripe_auth;
    memset(&stripe_auth, 0, sizeof(stripe_auth));
    stripe_auth.scheme      = LYNX_STRIPE_SHA256;
    exec.auth = &stripe_auth;
    if (check_rc(lynx_locate(NULL, &ec, &in, &rep, &exec), LYNX_INVALID_ARGUMENT, "locate PMDS full-stripe")) return 1;
    if (check_rc(lynx_correct_views(NULL, &ec, &out, &rep, &exec), LYNX_INVALID_ARGUMENT, "correct PMDS full-stripe")) return 1;

    return 0;
}

static int test_v2(void) {
    if (lynx_abi_version() != LYNX_ABI_VERSION) return 1;
    if (strcmp(lynx_result_string(LYNX_SUCCESS), "LYNX_SUCCESS") != 0) return 1;
    if (strcmp(lynx_result_string(LYNX_AUTH_REQUIRED), "LYNX_AUTH_REQUIRED") != 0) return 1;
    if (strcmp(lynx_result_string(-999), "LYNX_UNKNOWN_ERROR") != 0) return 1;

    const lynx_isa_t host_isa = lynx_detected_isa();
#if defined(__wasm__)
    if (host_isa < LYNX_ISA_SCALAR || host_isa > LYNX_ISA_WASM_SIMD128) return 1;
#else
    if (host_isa < LYNX_ISA_SCALAR || host_isa > LYNX_ISA_NEON) return 1;
#endif

    if (lynx_alloc_aligned(0u) != NULL) return 1;
    if (lynx_alloc_aligned(SIZE_MAX) != NULL) return 1;
    const lynx_config_t profiles[] = {
        lynx_clay4(10, 4096), lynx_shared6(10, 4096), lynx_flat6(10, 4096),
        lynx_wide16(4096), lynx_lrc(LYNX_PROFILE_LRC_MR_SUMRANK, 12, 2, 4, 4096),
        lynx_lrc(LYNX_PROFILE_LRC_MR2_GF8, 20, 2, 3, 4096),
        lynx_lrc_interleaved(LYNX_PROFILE_LRC_MR3_GF8, 21, 3, 3, 4096)
    };
    const uint64_t removed = (UINT64_C(7) << 2) | (UINT64_C(1) << 12);
    const lynx_wire_t empty_wire = {{0}};
    const lynx_hash_t empty_hash = {{0}};
    uint8_t stripe[80][4096];
    void *rw[80];
    const void *ro[80];
    for (size_t i = 0; i < 80; ++i) {
        ro[i] = rw[i] = stripe[i];
    }
#define OK(call) do { if (check_rc((call), LYNX_SUCCESS, #call)) return 1; } while (0)
#define EXPECT(pred) do { if (!(pred)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #pred); return 1; } } while (0)
    for (size_t i = 0; i < sizeof(profiles) / sizeof(*profiles); ++i) {
        lynx_config_t cfg = profiles[i];
        lynx_info_t info;
        memset(&info, 0xff, sizeof(info));
        cfg.shard_bytes = 0;
        OK(lynx_describe(&cfg, LYNX_ISA_AUTO, &info));
        EXPECT(memcmp(&info.wire, &empty_wire, sizeof(empty_wire)) == 0);
        EXPECT(memcmp(&info.wire_hash, &empty_hash, sizeof(empty_hash)) == 0);
        EXPECT(info.plan_bytes <= LYNX_MAX_PLAN_BYTES && !(info.caps & removed));
        for (unsigned bit = 0; bit <= 12; ++bit) {
            lynx_workload_t workload = {0};
            lynx_config_t rec;
            workload.require_caps = UINT64_C(1) << bit;
            if (removed & workload.require_caps) {
                EXPECT(lynx_recommend_profile(&cfg, &workload, &rec) == LYNX_UNSUPPORTED);
            }
        }
        uint64_t rounded = 0;
        OK(lynx_round_shard_bytes(&cfg, 1, &rounded));
        EXPECT(rounded == info.min_shard_bytes);
        cfg.shard_bytes = rounded;
        OK(lynx_describe(&cfg, LYNX_ISA_AUTO, &info));
        cfg = profiles[i];
        OK(lynx_describe(&cfg, LYNX_ISA_AUTO, &info));
        lynx_plan_t *plan = NULL;
        _Alignas(LYNX_ALIGNMENT) unsigned char arena[LYNX_MAX_PLAN_BYTES];
        OK(lynx_plan_init_from_wire(&info.wire, LYNX_ISA_AUTO, arena, sizeof(arena), &plan));
        lynx_plan_destroy(plan);
        EXPECT(lynx_plan_info(plan, &info) == LYNX_NOT_INITIALIZED);
        OK(lynx_describe(&cfg, LYNX_ISA_AUTO, &info));
        OK(lynx_plan_from_wire(&info.wire, LYNX_ISA_AUTO, &plan));
        for (uint32_t j = 0; j < cfg.k; ++j) {
            for (size_t b = 0; b < sizeof(stripe[j]); ++b) stripe[j][b] = (uint8_t)(j * 13u + b * 7u + (b >> 7));
        }
        lynx_need_t need;
        OK(lynx_requirements(plan, LYNX_OP_ENCODE, NULL, NULL, 1, info.n, &need));
        void *ws = lynx_alloc_aligned(need.workspace_bytes);
        OK(lynx_encode_shards(plan, ro, rw + cfg.k, ws, need.workspace_bytes, NULL));
        lynx_free_aligned(ws);
        OK(lynx_requirements(plan, LYNX_OP_VERIFY, NULL, NULL, 1, info.n, &need));
        ws = lynx_alloc_aligned(need.workspace_bytes);
        OK(lynx_verify_shards(plan, ro, ws, need.workspace_bytes, NULL));
        lynx_free_aligned(ws);
        lynx_ec_request_t ec = {0};
        lynx_ec_result_t result = {0};
        ec.erased.words[0] = 1;
        OK(lynx_requirements(plan, LYNX_OP_CORRECT, NULL, &ec, 1, info.n, &need));
        ws = lynx_alloc_aligned(need.workspace_bytes);
        uint8_t saved[4096];
        memcpy(saved, stripe[0], sizeof(saved));
        memset(stripe[0], 0xa5, sizeof(saved));
        OK(lynx_recover_erasures(plan, ec.erased, rw, ws, need.workspace_bytes, NULL));
        EXPECT(memcmp(saved, stripe[0], sizeof(saved)) == 0);
        lynx_free_aligned(ws);
        if (info.caps & LYNX_CAP_BDD) {
            ec.erased.words[0] = 0;
            stripe[0][7] ^= 1;
            OK(lynx_requirements(plan, LYNX_OP_CORRECT, NULL, &ec, 1, info.n, &need));
            ws = lynx_alloc_aligned(need.workspace_bytes);
            EXPECT(lynx_correct_errors(plan, &ec, rw, ws, need.workspace_bytes, &result, NULL) == LYNX_UNCORRECTABLE);
            EXPECT(stripe[0][7] == (saved[7] ^ 1));
            lynx_free_aligned(ws);
            ec.error_budget = LYNX_EC_MAX_RADIUS;
            OK(lynx_requirements(plan, LYNX_OP_CORRECT, NULL, &ec, 1, info.n, &need));
            ws = lynx_alloc_aligned(need.workspace_bytes);
            OK(lynx_correct_errors(plan, &ec, rw, ws, need.workspace_bytes, &result, NULL));
            EXPECT(result.errors == 1 && memcmp(saved, stripe[0], sizeof(saved)) == 0);
            lynx_free_aligned(ws);
        }
        lynx_plan_destroy(plan);
    }
    lynx_free_aligned(NULL);
    return 0;
}

int main(void) {
    if (test_describe_and_frozen_wire_vectors()) return 1;
    if (test_recommender_matrix()) return 2;
    if (test_xor_diff_and_auth_gates()) return 3;
    if (test_v2()) return 4;
    puts("C11 consumer passed wire, profile, authentication and shard API tests");
    return 0;
}
