/*
 * test_a0_c_consumer.c — Pure C11 Linked Consumer Verifying All 47/47 Exported
 * Lynx Public ABI Entry Points (Static liblynx.a and Shared liblynx.so),
 * Independent 64-Byte Persistent Wire Vectors Across All 13 Active Profiles,
 * Profile Boundary & Layout Domains, Recommender, XOR, and Auth Pre-Read Gates.
 */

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
    static const uint8_t exp_hash_lin[32] = {
        0x8bu,0xd8u,0x89u,0xa3u,0xd5u,0x67u,0x27u,0xfbu,
        0xdfu,0xd2u,0xd0u,0xb6u,0x33u,0xbbu,0x53u,0x15u,
        0xcau,0x0bu,0x38u,0x39u,0xfeu,0x58u,0xb9u,0x25u,
        0x0fu,0xd8u,0x6au,0x1au,0xa0u,0x24u,0xb9u,0xc9u
    };
    static const uint8_t exp_hash_l6[32] = {
        0xf6u,0x22u,0xf5u,0xd8u,0x1du,0x64u,0x96u,0x90u,
        0x6au,0x40u,0x1fu,0x38u,0x70u,0xa4u,0x01u,0xcdu,
        0xecu,0x01u,0x42u,0x77u,0x72u,0xc1u,0xf0u,0xb0u,
        0x30u,0x6bu,0x69u,0x94u,0x83u,0x30u,0x3au,0xa9u
    };

    /* 1. Clay 10+4 Linear 1 MiB -> exact golden SHA-256 fd9750b3... */
    lynx_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.struct_size = (uint32_t)sizeof(cfg);
    cfg.family      = LYNX_CODE_CLAY;
    cfg.profile     = LYNX_PROFILE_CLAY_STANDARD;
    cfg.layout      = LYNX_LAYOUT_LINEAR;
    cfg.k           = 10u;
    cfg.r           = 4u;
    cfg.l           = 0u;
    cfg.shard_bytes = 1048576u;

    lynx_info_t info;
    memset(&info, 0, sizeof(info));
    info.struct_size = (uint32_t)sizeof(info);
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_AUTO, &info), LYNX_SUCCESS, "describe clay lin")) {
        return 1;
    }
    if (info.n != 14u || info.alpha != 256u || info.symbol_bytes != 1u ||
        info.distance != 5u || info.shard_multiple != 16384u ||
        memcmp(info.wire_hash.bytes, exp_hash_lin, 32u) != 0) {
        fprintf(stderr, "FAIL: Clay 10+4 Linear info/wire_hash mismatch\n");
        return 1;
    }

    /* Wire pack/unpack/inspect round-trip + alpha=0 mismatch check. */
    lynx_wire_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    if (check_rc(lynx_wire_unpack(&info.wire, &hdr), LYNX_SUCCESS, "wire_unpack lin")) return 1;
    lynx_wire_descriptor_t repacked;
    memset(&repacked, 0, sizeof(repacked));
    if (check_rc(lynx_wire_pack(&hdr, &repacked), LYNX_SUCCESS, "wire_pack lin")) return 1;
    if (memcmp(repacked.bytes, info.wire.bytes, 64u) != 0) return 1;

    lynx_wire_header_t bad_hdr = hdr;
    bad_hdr.alpha = 0u;
    if (check_rc(lynx_wire_pack(&bad_hdr, &repacked), LYNX_WIRE_MISMATCH, "wire_pack alpha=0")) return 1;

    lynx_config_t inspected;
    memset(&inspected, 0, sizeof(inspected));
    inspected.struct_size = (uint32_t)sizeof(inspected);
    if (check_rc(lynx_inspect_wire(&info.wire, &inspected), LYNX_SUCCESS, "inspect_wire lin")) return 1;
    if (inspected.profile != LYNX_PROFILE_CLAY_STANDARD || inspected.k != 10u ||
        inspected.r != 4u || inspected.shard_bytes != 1048576u) {
        return 1;
    }

    /* Describe directly from stored 64-byte wire descriptor. */
    lynx_info_t info_from_wire;
    memset(&info_from_wire, 0, sizeof(info_from_wire));
    info_from_wire.struct_size = (uint32_t)sizeof(info_from_wire);
    if (check_rc(lynx_describe(NULL, &info.wire, LYNX_ISA_SCALAR, &info_from_wire),
                 LYNX_SUCCESS, "describe from wire")) {
        return 1;
    }
    if (info_from_wire.isa != LYNX_ISA_SCALAR ||
        memcmp(info_from_wire.wire_hash.bytes, exp_hash_lin, 32u) != 0) {
        return 1;
    }

    /* 2. Clay 10+4 Layout 6 -> exact golden SHA-256 8f6d5103... */
    cfg.layout = LYNX_HELPER_MINIMAX;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_AUTO, &info), LYNX_SUCCESS, "describe clay L6")) {
        return 1;
    }
    if (memcmp(info.wire_hash.bytes, exp_hash_l6, 32u) != 0) {
        fprintf(stderr, "FAIL: Clay 10+4 Layout-6 wire_hash mismatch\n");
        return 1;
    }

    /* 3. Independently computed frozen 64-byte wire vectors across ALL 13 active profiles! */
    static const struct {
        const char *name;
        LynxCode    fam;
        LynxProfile prof;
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
            "100_clay_10_4_lin", LYNX_CODE_CLAY, LYNX_PROFILE_CLAY_STANDARD, LYNX_LAYOUT_LINEAR,
            10u, 4u, 0u, 1048576u, 256u, 1u, 0x11Du, 0u, 0x02u, 12u,
            LYNX_CAP_MDS | LYNX_CAP_BDD, LYNX_CAP_SAME_OFFSET,
            {0x8bu,0xd8u,0x89u,0xa3u,0xd5u,0x67u,0x27u,0xfbu,0xdfu,0xd2u,0xd0u,0xb6u,0x33u,0xbbu,0x53u,0x15u,
             0xcau,0x0bu,0x38u,0x39u,0xfeu,0x58u,0xb9u,0x25u,0x0fu,0xd8u,0x6au,0x1au,0xa0u,0x24u,0xb9u,0xc9u}
        },
        {
            "101_shared16_6_4", LYNX_CODE_CLAY, LYNX_CLAY_SHARED16, LYNX_SHARED_ROTATE,
            6u, 4u, 0u, 4096u, 16u, 1u, 0x11Du, 0u, 0x07u, 8u,
            LYNX_CAP_MDS | LYNX_CAP_BDD, LYNX_CAP_SAME_OFFSET,
            {0xf4u,0x08u,0xf8u,0x48u,0x64u,0x53u,0xedu,0x8bu,0x19u,0xafu,0xdau,0x09u,0x21u,0x5eu,0x43u,0x78u,
             0x3fu,0xdeu,0x5bu,0x6bu,0xd6u,0x12u,0x4fu,0x46u,0x7au,0xc3u,0xfdu,0x6eu,0x62u,0xc6u,0x66u,0xedu}
        },
        {
            "101_shared16_10_4", LYNX_CODE_CLAY, LYNX_CLAY_SHARED16, LYNX_SHARED_ROTATE,
            10u, 4u, 0u, 4096u, 16u, 1u, 0x11Du, 0u, 0x07u, 12u,
            LYNX_CAP_MDS | LYNX_CAP_BDD, LYNX_CAP_SAME_OFFSET,
            {0xb6u,0xd9u,0x9fu,0xc2u,0x92u,0x04u,0x6eu,0xaeu,0xa7u,0xcau,0x74u,0x30u,0xc5u,0x37u,0x9eu,0x57u,
             0xd4u,0xd9u,0x6cu,0x42u,0x9eu,0xa8u,0x25u,0x63u,0x5cu,0xa8u,0xbcu,0xf4u,0x0au,0x63u,0x48u,0xfeu}
        },
        {
            "201_dft_g3_64_16", LYNX_CODE_WIDE, LYNX_PROFILE_CYCLIC_DFT_G3, LYNX_LAYOUT_GRAY_BUCKET,
            64u, 16u, 0u, 14400u, 225u, 1u, 0x11Du, 15u, 0x00980002u, 0x52f7bd32u,
            LYNX_CAP_MDS | LYNX_CAP_BDD, LYNX_CAP_SAME_OFFSET,
            {0x9du,0x5au,0xe8u,0x94u,0x21u,0x3bu,0x0au,0xe8u,0xb4u,0x7fu,0xbfu,0x45u,0x66u,0xd2u,0x89u,0x08u,
             0x55u,0x07u,0x5bu,0x2bu,0x14u,0x7fu,0x57u,0x72u,0xecu,0x40u,0x7fu,0x62u,0x75u,0x2eu,0x2fu,0xd4u}
        },
        {
            "202_dft_g4_64_16", LYNX_CODE_WIDE, LYNX_PROFILE_CYCLIC_DFT_G4, LYNX_LAYOUT_GRAY_BUCKET,
            64u, 16u, 0u, 216000u, 3375u, 1u, 0x11Du, 15u, 0x00980002u, 0x79919d7au,
            LYNX_CAP_MDS | LYNX_CAP_BDD, LYNX_CAP_SAME_OFFSET,
            {0xecu,0x1du,0xfeu,0x10u,0x35u,0x2bu,0x7eu,0x73u,0xa0u,0x43u,0x7eu,0x0eu,0x3cu,0xa0u,0xc4u,0x93u,
             0x42u,0x7du,0x3bu,0x85u,0x86u,0xc7u,0xdau,0x60u,0x21u,0x14u,0x06u,0xe2u,0x73u,0xc7u,0x9eu,0x15u}
        },
        {
            "211_f2_255_64_16", LYNX_CODE_WIDE, LYNX_PROFILE_CYCLIC_F2_255, LYNX_LAYOUT_LINEAR,
            64u, 16u, 0u, 8192u, 128u, 1u, 0x11Du, 255u, 0x0002u, 0x0aa5a51du,
            LYNX_CAP_MDS | LYNX_CAP_BDD, LYNX_CAP_SAME_OFFSET,
            {0x13u,0x22u,0x11u,0x76u,0xd4u,0x96u,0x19u,0x60u,0x2bu,0x81u,0xc2u,0x85u,0x83u,0xdbu,0xf8u,0xdbu,
             0x4cu,0x35u,0x9au,0x78u,0x7au,0x4du,0x97u,0x4eu,0x77u,0xf0u,0xbfu,0xa8u,0xf5u,0xa3u,0xedu,0xc9u}
        },
        {
            "212_f2_257_64_16", LYNX_CODE_WIDE, LYNX_PROFILE_CYCLIC_F2_257, LYNX_LAYOUT_LINEAR,
            64u, 16u, 0u, 16384u, 256u, 1u, 0x11Du, 257u, 0xA40Fu, 0x0aa5a51du,
            LYNX_CAP_MDS | LYNX_CAP_BDD | LYNX_CAP_RANGE, LYNX_CAP_SAME_OFFSET,
            {0xa6u,0xe8u,0x4bu,0x2cu,0xfcu,0xb6u,0x7eu,0x83u,0x67u,0x92u,0x08u,0xb2u,0xccu,0x98u,0xb9u,0xf2u,
             0x95u,0x88u,0xf8u,0x5fu,0xd7u,0xf7u,0x68u,0xbfu,0x30u,0x36u,0x6au,0x91u,0xa2u,0xcdu,0x8fu,0xf8u}
        },
        {
            "213_f2_4369_64_16", LYNX_CODE_WIDE, LYNX_PROFILE_CYCLIC_F2_4369, LYNX_LAYOUT_LINEAR,
            64u, 16u, 0u, 262144u, 4096u, 1u, 0x11Du, 4369u, 0x63F3u, 0x0aa5a51du,
            LYNX_CAP_MDS | LYNX_CAP_BDD, LYNX_CAP_SAME_OFFSET,
            {0x0bu,0x9du,0x05u,0xaau,0x3du,0x70u,0xf8u,0xe1u,0x42u,0x92u,0x07u,0x33u,0x3au,0x05u,0x0cu,0x58u,
             0x0du,0xc9u,0x57u,0x13u,0xacu,0x95u,0x4fu,0x22u,0x00u,0xefu,0xd4u,0x06u,0xceu,0x73u,0x8fu,0x69u}
        },
        {
            "230_flat_t16_64_16", LYNX_CODE_WIDE, LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR,
            64u, 16u, 0u, 1024u, 16u, 16u, 0x11Du, 16u, 0x00060002u, 0x50d8b1a6u,
            LYNX_CAP_MDS, LYNX_CAP_BDD | LYNX_CAP_SAME_OFFSET,
            {0x31u,0x8eu,0x3fu,0xb7u,0xfcu,0x27u,0x69u,0xe4u,0x0eu,0x2fu,0x60u,0xddu,0x09u,0x47u,0x46u,0x61u,
             0xd5u,0x85u,0xa4u,0x7bu,0xa2u,0x6cu,0xcau,0x56u,0xd2u,0xb6u,0x17u,0x18u,0xc7u,0xf5u,0x86u,0x74u}
        },
        {
            "300_mr_f8_30_2_2", LYNX_CODE_LRC, LYNX_LRC_MR_SUMRANK, LYNX_LAYOUT_LINEAR,
            30u, 2u, 2u, 4096u, 1u, 1u, 0x11Du, 0u, 0x00980002u, 0xdb0e6878u,
            LYNX_CAP_MR | LYNX_CAP_SAME_OFFSET | LYNX_CAP_AUTH_PMDS, LYNX_CAP_MDS,
            {0xf5u,0xddu,0xe7u,0x9du,0x01u,0xd6u,0x82u,0x40u,0x54u,0x0fu,0x2bu,0x1fu,0x5cu,0x2eu,0x98u,0x80u,
             0xc8u,0x2au,0xf2u,0xc9u,0x82u,0x3cu,0xb8u,0xe5u,0x0eu,0xc5u,0xa6u,0x1eu,0xadu,0xcfu,0x77u,0x53u}
        },
        {
            "300_mr_f16_q16_16_2_4", LYNX_CODE_LRC, LYNX_LRC_MR_SUMRANK, LYNX_LAYOUT_LINEAR,
            16u, 4u, 2u, 4096u, 1u, 2u, 0x11Du, 0x20u, 0x00980104u, 0x3857d5b6u,
            LYNX_CAP_MR | LYNX_CAP_SAME_OFFSET | LYNX_CAP_AUTH_PMDS, LYNX_CAP_MDS,
            {0x84u,0x26u,0xeeu,0xbfu,0xb7u,0x06u,0x6bu,0x26u,0x50u,0x36u,0xbau,0xbdu,0xc4u,0x70u,0x98u,0xedu,
             0xa4u,0xbeu,0xb8u,0xbdu,0x57u,0x22u,0xf7u,0x08u,0xfeu,0x6du,0xe7u,0x3du,0x43u,0xb0u,0xaau,0xb2u}
        },
        {
            "300_mr_f16_q256_211_15_2", LYNX_CODE_LRC, LYNX_LRC_MR_SUMRANK, LYNX_LAYOUT_LINEAR,
            211u, 2u, 15u, 4096u, 1u, 2u, 0x11Du, 0x20u, 0x00020104u, 0xa5572cedu,
            LYNX_CAP_MR | LYNX_CAP_SAME_OFFSET | LYNX_CAP_AUTH_PMDS, LYNX_CAP_MDS,
            {0xa4u,0xcau,0x62u,0xbbu,0x29u,0x0du,0x08u,0x23u,0xb0u,0x20u,0xe1u,0x3au,0xdeu,0xccu,0x62u,0xa7u,
             0x78u,0xa7u,0xdeu,0x4bu,0x5au,0x3eu,0xfbu,0xc3u,0x0eu,0x57u,0x81u,0x28u,0x7du,0xc9u,0xebu,0xb6u}
        },
        {
            "301_cauchy_12_2_4", LYNX_CODE_LRC, LYNX_LRC_CAUCHY_OPT_DIST, LYNX_LAYOUT_LINEAR,
            12u, 4u, 2u, 4096u, 1u, 1u, 0x11Du, 0u, 1u, 0xfb08d8dbu,
            LYNX_CAP_SAME_OFFSET | LYNX_CAP_BDD, LYNX_CAP_MR | LYNX_CAP_AUTH_PMDS,
            {0x43u,0x43u,0x1fu,0xc8u,0xd9u,0xe1u,0xbau,0xe2u,0x5fu,0xa5u,0x2fu,0x2du,0x3bu,0x7fu,0x4bu,0xd3u,
             0x64u,0xb0u,0xa6u,0x71u,0xa7u,0x92u,0x0cu,0xbfu,0x17u,0x44u,0x6au,0x1du,0x70u,0x5cu,0xd1u,0xcau}
        },
        {
            "305_h3_cert_16_2_3", LYNX_CODE_LRC, LYNX_PROFILE_LRC_1BYTE_H3_CERTIFIED, LYNX_LAYOUT_LINEAR,
            16u, 3u, 2u, 4096u, 1u, 1u, 0x11Du, 0u, 305u, 0x3857d5b6u,
            LYNX_CAP_MR | LYNX_CAP_SAME_OFFSET | LYNX_CAP_AUTH_PMDS, LYNX_CAP_MDS,
            {0x1bu,0xa0u,0xadu,0x66u,0xbbu,0x24u,0x0fu,0xbcu,0x80u,0x9fu,0x36u,0x52u,0x1bu,0xd2u,0xa0u,0x9du,
             0xceu,0x2au,0xc1u,0xb0u,0xeau,0x07u,0x5du,0xb0u,0x37u,0xf7u,0x51u,0x28u,0x0au,0x20u,0xd4u,0x94u}
        },
        {
            "308_h4_orbit_16_2_4", LYNX_CODE_LRC, LYNX_PROFILE_LRC_1BYTE_H4_ORBIT, LYNX_LAYOUT_LINEAR,
            16u, 4u, 2u, 4096u, 1u, 1u, 0x11Du, 0u, 308u, 0x3857d5b6u,
            LYNX_CAP_MR | LYNX_CAP_SAME_OFFSET | LYNX_CAP_BDD, LYNX_CAP_MDS | LYNX_CAP_AUTH_PMDS,
            {0x9bu,0x09u,0xcau,0xa4u,0x76u,0xd9u,0x59u,0xc9u,0xe2u,0xacu,0xc1u,0x83u,0x6bu,0x91u,0xa6u,0x5bu,
             0x45u,0x18u,0x9bu,0xcbu,0x74u,0x5bu,0xc4u,0x6fu,0xb3u,0xaau,0xf4u,0x00u,0xd0u,0x8bu,0xdcu,0x8bu}
        },
        {
            "309_h4_shift4_16_2_4", LYNX_CODE_LRC, LYNX_PROFILE_LRC_1BYTE_H4_SHIFT4, LYNX_LAYOUT_LINEAR,
            16u, 4u, 2u, 4096u, 4u, 1u, 0x11Du, 4u, 309u, 0x3857d5b6u,
            LYNX_CAP_MR | LYNX_CAP_BDD, LYNX_CAP_SAME_OFFSET | LYNX_CAP_AUTH_PMDS,
            {0x5cu,0x3cu,0x57u,0x2bu,0x13u,0x7cu,0xc4u,0x4au,0xb4u,0x0au,0xedu,0xbau,0xbfu,0x5fu,0x5bu,0x1du,
             0x4cu,0x3au,0xcbu,0xaau,0x0bu,0x13u,0x26u,0x78u,0x1du,0x24u,0x94u,0x52u,0x1eu,0x2cu,0x15u,0xfcu}
        }
    };

    for (size_t i = 0; i < sizeof(wire_vectors) / sizeof(wire_vectors[0]); ++i) {
        memset(&cfg, 0, sizeof(cfg));
        cfg.struct_size = (uint32_t)sizeof(cfg);
        cfg.family      = wire_vectors[i].fam;
        cfg.profile     = wire_vectors[i].prof;
        cfg.layout      = wire_vectors[i].lay;
        cfg.k           = wire_vectors[i].k;
        cfg.r           = wire_vectors[i].r;
        cfg.l           = wire_vectors[i].l;
        cfg.shard_bytes = wire_vectors[i].shard_bytes;
        memset(&info, 0, sizeof(info));
        info.struct_size = (uint32_t)sizeof(info);
        if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_AUTO, &info), LYNX_SUCCESS, wire_vectors[i].name)) {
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
            fprintf(stderr, "FAIL: wire vector [%s] tag mismatch (f=0x%x r=0x%x g=0x%x grp=0x%x)\n",
                    wire_vectors[i].name, hdr.field_tag, hdr.ring_param, hdr.generator_tag, hdr.group_tag);
            return 1;
        }
        memset(&repacked, 0, sizeof(repacked));
        if (check_rc(lynx_wire_pack(&hdr, &repacked), LYNX_SUCCESS, wire_vectors[i].name)) return 1;
        if (memcmp(repacked.bytes, info.wire.bytes, 64u) != 0) return 1;
    }

    /* 4. Profile 300 boundary matrix (narrow Q=16 k_g=15 + wide Q=256 + rejects). */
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
        cfg.struct_size = (uint32_t)sizeof(cfg);
        cfg.family      = LYNX_CODE_LRC;
        cfg.profile     = LYNX_LRC_MR_SUMRANK;
        cfg.layout      = LYNX_LAYOUT_LINEAR;
        cfg.k           = p300_cases[i].k;
        cfg.l           = p300_cases[i].l;
        cfg.r           = p300_cases[i].h;
        memset(&info, 0, sizeof(info));
        info.struct_size = (uint32_t)sizeof(info);
        if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), p300_cases[i].exp_rc, "p300 boundary")) {
            return 1;
        }
        if (p300_cases[i].exp_rc == LYNX_SUCCESS && info.symbol_bytes != p300_cases[i].exp_sym) {
            fprintf(stderr, "FAIL: p300 (%u,%u,%u) got symbol_bytes=%u expected %u\n",
                    p300_cases[i].k, p300_cases[i].l, p300_cases[i].h, info.symbol_bytes, p300_cases[i].exp_sym);
            return 1;
        }
    }

    /* 5. DFT 201/202 & selector 200 domain + R=15 vs R=16 witness gate + Profile 230 grid. */
    memset(&cfg, 0, sizeof(cfg));
    cfg.struct_size = (uint32_t)sizeof(cfg);
    cfg.family = LYNX_CODE_WIDE; cfg.profile = LYNX_PROFILE_CYCLIC_DFT_G3; cfg.k = 32u; cfg.r = 8u;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_INVALID_GEOMETRY, "dft_g3 32+8")) return 1;
    cfg.k = 240u; cfg.r = 16u;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_INVALID_GEOMETRY, "dft_g3 240+16")) return 1;
    cfg.k = 76u; cfg.r = 16u;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_INVALID_GEOMETRY, "dft_g3 76+16 n=92")) return 1;
    /* R = 15: valid MDS/repair, NO row-15 LYNX_CAP_WITNESS! */
    cfg.profile = LYNX_PROFILE_CYCLIC_DFT_G3; cfg.k = 30u; cfg.r = 15u;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_SUCCESS, "dft_g3 30+15")) return 1;
    if ((info.caps & LYNX_CAP_WITNESS) != 0u) return 1;
    cfg.profile = LYNX_PROFILE_CYCLIC_DFT_G4; cfg.k = 45u; cfg.r = 15u;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_SUCCESS, "dft_g4 45+15")) return 1;
    if ((info.caps & LYNX_CAP_WITNESS) != 0u) return 1;
    /* R = 16: positive control with LYNX_CAP_WITNESS enabled! */
    cfg.profile = LYNX_PROFILE_CYCLIC_DFT_G3; cfg.k = 64u; cfg.r = 16u;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_SUCCESS, "dft_g3 64+16 witness")) return 1;
    if ((info.caps & LYNX_CAP_WITNESS) == 0u) return 1;
    cfg.profile = LYNX_PROFILE_CYCLIC_DFT_G4; cfg.k = 240u; cfg.r = 16u;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_INVALID_GEOMETRY, "dft_g4 240+16")) return 1;
    cfg.k = 44u; cfg.r = 16u;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_INVALID_GEOMETRY, "dft_g4 44+16")) return 1;
    cfg.profile = LYNX_CYCLIC_GROUPED_DFT; cfg.k = 32u; cfg.r = 8u;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_INVALID_GEOMETRY, "sel200 32+8")) return 1;
    cfg.k = 80u; cfg.r = 16u; /* n=96 -> G4 qualifies, G3 does not */
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_SUCCESS, "sel200 80+16 -> G4")) return 1;
    if (info.alpha != 3375u || (info.caps & LYNX_CAP_WITNESS) == 0u) return 1;

    /* Profile 230 algebraic floor (256 B) vs mandatory divisibility grid (1024 B). */
    memset(&cfg, 0, sizeof(cfg));
    cfg.struct_size = (uint32_t)sizeof(cfg);
    cfg.family = LYNX_CODE_WIDE; cfg.profile = LYNX_PROFILE_TRANSPOSE_FLAT_T16;
    cfg.layout = LYNX_LAYOUT_LINEAR; cfg.k = 64u; cfg.r = 16u;
    cfg.shard_bytes = 256u;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_INVALID_SIZE, "p230 256B")) return 1;
    cfg.shard_bytes = 512u;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_INVALID_SIZE, "p230 512B")) return 1;
    cfg.shard_bytes = 768u;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_INVALID_SIZE, "p230 768B")) return 1;
    cfg.shard_bytes = 1024u;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_SUCCESS, "p230 1024B")) return 1;
    if (info.min_shard_bytes != 256u || info.shard_multiple != 1024u) return 1;

    /* Clay K>=2, HOT_GROUP layout_parameter < t, 8+2 AUTO -> LINEAR, 301 h<=4. */
    memset(&cfg, 0, sizeof(cfg));
    cfg.struct_size = (uint32_t)sizeof(cfg);
    cfg.family = LYNX_CODE_CLAY; cfg.profile = LYNX_PROFILE_CLAY_STANDARD;
    cfg.k = 1u; cfg.r = 4u;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_INVALID_GEOMETRY, "clay 1+4")) return 1;
    cfg.k = 10u; cfg.r = 4u; cfg.layout = LYNX_LAYOUT_HOT_GROUP; cfg.layout_parameter = 4u;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_INVALID_GEOMETRY, "clay hot_group=4")) return 1;
    cfg.layout_parameter = 3u;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_SUCCESS, "clay hot_group=3")) return 1;
    cfg.layout = LYNX_LAYOUT_LINEAR; cfg.layout_parameter = 1u;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_INVALID_ARGUMENT, "clay linear param=1")) return 1;
    cfg.layout = LYNX_LAYOUT_SECTOR_AWARE; cfg.layout_parameter = 0u;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_UNSUPPORTED, "clay 10+4 sector_aware")) return 1;
    cfg.k = 16u; cfg.r = 4u;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_SUCCESS, "clay 16+4 sector_aware")) return 1;
    cfg.k = 8u; cfg.r = 2u; cfg.layout = LYNX_LAYOUT_AUTO; cfg.layout_parameter = 0u;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_SUCCESS, "clay 8+2 AUTO")) return 1;
    memset(&hdr, 0, sizeof(hdr));
    if (check_rc(lynx_wire_unpack(&info.wire, &hdr), LYNX_INVALID_GEOMETRY, "wire_unpack S=0 rejected")) return 1;
    cfg.shard_bytes = info.min_shard_bytes;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_SUCCESS, "clay 8+2 AUTO bound")) return 1;
    if (check_rc(lynx_wire_unpack(&info.wire, &hdr), LYNX_SUCCESS, "wire_unpack clay 8+2")) return 1;
    if (hdr.layout != LYNX_LAYOUT_LINEAR) {
        fprintf(stderr, "FAIL: Clay 8+2 AUTO picked layout %u instead of LINEAR\n", hdr.layout);
        return 1;
    }
    cfg.layout = LYNX_LAYOUT_BALANCED;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_UNSUPPORTED, "clay 8+2 balanced")) return 1;

    memset(&cfg, 0, sizeof(cfg));
    cfg.struct_size = (uint32_t)sizeof(cfg);
    cfg.family = LYNX_CODE_LRC; cfg.profile = LYNX_LRC_CAUCHY_OPT_DIST;
    cfg.k = 12u; cfg.l = 2u; cfg.r = 5u;
    if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_SCALAR, &info), LYNX_INVALID_GEOMETRY, "p301 h=5")) return 1;

    /* 6. All 22 reserved TIER-B persistent profile IDs MUST return LYNX_UNSUPPORTED. */
    static const LynxProfile tier_b_profiles[] = {
        LYNX_PROFILE_CLAY_DATA_ONLY, LYNX_PROFILE_CLAY_SHARED9, LYNX_PROFILE_CLAY_FOLDED16,
        LYNX_PROFILE_XOR8_G4, LYNX_PROFILE_XOR8_G5, LYNX_PROFILE_PIGGYBACK4,
        LYNX_PROFILE_BINARY4096, LYNX_PROFILE_BINARY5000, LYNX_PROFILE_O17,
        LYNX_PROFILE_MUTABLE19, LYNX_PROFILE_BINARY_O17, LYNX_PROFILE_MONO_SHIFT,
        LYNX_PROFILE_TRANSPOSE_RACK_T8, LYNX_PROFILE_PERM_ARRAY_A16,
        LYNX_PROFILE_MR_TOWER32, LYNX_PROFILE_MR_NORMALIZED, LYNX_PROFILE_MR_MIXED,
        LYNX_PROFILE_LRC_VECTOR_HITCHHIKER, LYNX_PROFILE_LRC_CAUCHY_GF16_TWISTED,
        LYNX_PROFILE_LRC_1BYTE_H2_HALF_SHIFT,
        LYNX_PROFILE_HYBRID_RACK, LYNX_PROFILE_RACK_8X10
    };
    for (size_t i = 0; i < sizeof(tier_b_profiles) / sizeof(tier_b_profiles[0]); ++i) {
        memset(&cfg, 0, sizeof(cfg));
        cfg.struct_size = (uint32_t)sizeof(cfg);
        cfg.family      = (tier_b_profiles[i] >= 400u) ? LYNX_CODE_RACK :
                          (tier_b_profiles[i] >= 300u) ? LYNX_CODE_LRC :
                          (tier_b_profiles[i] >= 200u) ? LYNX_CODE_WIDE : LYNX_CODE_CLAY;
        cfg.profile     = tier_b_profiles[i];
        cfg.layout      = LYNX_LAYOUT_LINEAR;
        cfg.k           = 16u;
        cfg.r           = 4u;
        cfg.l           = (cfg.family == LYNX_CODE_LRC) ? 2u : 0u;
        memset(&info, 0, sizeof(info));
        info.struct_size = (uint32_t)sizeof(info);
        if (check_rc(lynx_describe(&cfg, NULL, LYNX_ISA_AUTO, &info),
                     LYNX_UNSUPPORTED, "reserved tier-b profile")) {
            return 1;
        }
    }

    return 0;
}

static int test_recommender_matrix(void) {
    lynx_config_t req, rec;
    lynx_workload_t wl;

    /* 1. RACK family explicitly rejected. */
    memset(&req, 0, sizeof(req)); req.struct_size = (uint32_t)sizeof(req);
    memset(&rec, 0, sizeof(rec)); rec.struct_size = (uint32_t)sizeof(rec);
    req.family = LYNX_CODE_RACK; req.k = 16u; req.l = 2u; req.r = 4u; req.shard_bytes = 4096u;
    if (check_rc(lynx_recommend_profile(&req, NULL, &rec), LYNX_UNSUPPORTED, "rec RACK")) return 1;

    /* 2. Explicit WIDE 10+4 @ 1 MiB stays WIDE (never rewritten to Clay 100!). */
    memset(&req, 0, sizeof(req)); req.struct_size = (uint32_t)sizeof(req);
    req.family = LYNX_CODE_WIDE; req.k = 10u; req.r = 4u; req.shard_bytes = 1048576u;
    if (check_rc(lynx_recommend_profile(&req, NULL, &rec), LYNX_SUCCESS, "rec WIDE 10+4")) return 1;
    if (rec.family != LYNX_CODE_WIDE) return 1;

    /* 3. WIDE AUTO 64+16 @ 16384 B requiring MDS|BDD|RANGE selects 212! */
    memset(&req, 0, sizeof(req)); req.struct_size = (uint32_t)sizeof(req);
    memset(&wl, 0, sizeof(wl)); wl.struct_size = (uint32_t)sizeof(wl);
    req.family = LYNX_CODE_WIDE; req.k = 64u; req.r = 16u; req.shard_bytes = 16384u;
    wl.require_caps = LYNX_CAP_MDS | LYNX_CAP_BDD | LYNX_CAP_RANGE;
    if (check_rc(lynx_recommend_profile(&req, &wl, &rec), LYNX_SUCCESS, "rec WIDE 64+16 16K")) return 1;
    if (rec.profile != LYNX_PROFILE_CYCLIC_F2_257) return 1;

    /* 4. CLAY AUTO 10+4 @ 4096 B selects SHARED16 (101)! */
    memset(&req, 0, sizeof(req)); req.struct_size = (uint32_t)sizeof(req);
    req.family = LYNX_CODE_CLAY; req.k = 10u; req.r = 4u; req.shard_bytes = 4096u;
    if (check_rc(lynx_recommend_profile(&req, NULL, &rec), LYNX_SUCCESS, "rec CLAY 10+4 4K")) return 1;
    if (rec.profile != LYNX_CLAY_SHARED16) return 1;

    /* 5. LRC AUTO 16+2+4 default selects 308; requiring AUTH_PMDS selects 300! */
    memset(&req, 0, sizeof(req)); req.struct_size = (uint32_t)sizeof(req);
    req.k = 16u; req.l = 2u; req.r = 4u; req.shard_bytes = 4096u;
    if (check_rc(lynx_recommend_profile(&req, NULL, &rec), LYNX_SUCCESS, "rec 16+2+4 default")) return 1;
    if (rec.profile != LYNX_PROFILE_LRC_1BYTE_H4_ORBIT) return 1;
    memset(&wl, 0, sizeof(wl)); wl.struct_size = (uint32_t)sizeof(wl);
    wl.require_caps = LYNX_CAP_AUTH_PMDS;
    if (check_rc(lynx_recommend_profile(&req, &wl, &rec), LYNX_SUCCESS, "rec 16+2+4 AUTH_PMDS")) return 1;
    if (rec.profile != LYNX_LRC_MR_SUMRANK) return 1;

    /* 6. R=15 DFT witness negative vs R=16 positive recommendations. */
    memset(&req, 0, sizeof(req)); req.struct_size = (uint32_t)sizeof(req);
    memset(&wl, 0, sizeof(wl)); wl.struct_size = (uint32_t)sizeof(wl);
    wl.require_caps = LYNX_CAP_WITNESS;
    req.family = LYNX_CODE_WIDE; req.profile = LYNX_PROFILE_CYCLIC_DFT_G3; req.k = 30u; req.r = 15u;
    if (check_rc(lynx_recommend_profile(&req, &wl, &rec), LYNX_UNSUPPORTED, "rec dft201 30+15 witness")) return 1;
    req.profile = LYNX_PROFILE_CYCLIC_DFT_G4; req.k = 45u; req.r = 15u;
    if (check_rc(lynx_recommend_profile(&req, &wl, &rec), LYNX_UNSUPPORTED, "rec dft202 45+15 witness")) return 1;
    req.profile = LYNX_CYCLIC_GROUPED_DFT; req.k = 30u; req.r = 15u;
    if (check_rc(lynx_recommend_profile(&req, &wl, &rec), LYNX_UNSUPPORTED, "rec sel200 30+15 witness")) return 1;
    req.profile = LYNX_CYCLIC_GROUPED_DFT; req.k = 64u; req.r = 16u;
    if (check_rc(lynx_recommend_profile(&req, &wl, &rec), LYNX_SUCCESS, "rec sel200 64+16 witness")) return 1;
    if (rec.profile != LYNX_PROFILE_CYCLIC_DFT_G3) return 1;

    /* 7. Order-independent recommender error precedence & workload hints. */
    memset(&req, 0, sizeof(req)); req.struct_size = (uint32_t)sizeof(req);
    req.family = LYNX_CODE_WIDE; req.profile = LYNX_PROFILE_AUTO; req.layout = LYNX_LAYOUT_AUTO;
    req.layout_parameter = 1u; req.k = 10u; req.r = 4u;
    if (check_rc(lynx_recommend_profile(&req, NULL, &rec), LYNX_INVALID_ARGUMENT, "rec WIDE AUTO param=1")) return 1;

    memset(&req, 0, sizeof(req)); req.struct_size = (uint32_t)sizeof(req);
    memset(&wl, 0, sizeof(wl)); wl.struct_size = (uint32_t)sizeof(wl);
    req.k = 10u; req.r = 4u; req.l = 0u; wl.require_caps = LYNX_CAP_MR;
    if (check_rc(lynx_recommend_profile(&req, &wl, &rec), LYNX_UNSUPPORTED, "rec AUTO 10+4 MR")) return 1;

    memset(&req, 0, sizeof(req)); req.struct_size = (uint32_t)sizeof(req);
    memset(&wl, 0, sizeof(wl)); wl.struct_size = (uint32_t)sizeof(wl);
    req.family = LYNX_CODE_WIDE; req.k = 64u; req.r = 16u; wl.workload = LYNX_MUTABLE;
    if (check_rc(lynx_recommend_profile(&req, &wl, &rec), LYNX_SUCCESS, "rec WIDE 64+16 MUTABLE")) return 1;
    if (rec.profile != LYNX_PROFILE_CYCLIC_DFT_G3) return 1;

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

    /* 2. Mandatory pre-read LYNX_AUTH_REQUIRED on LYNX_EC_AUTH_PMDS & LYNX_EC_AUTH_MK! */
    lynx_ec_t ec;
    memset(&ec, 0, sizeof(ec));
    ec.struct_size = (uint32_t)sizeof(ec);
    ec.mode        = LYNX_EC_AUTH_PMDS;

    lynx_exec_t exec;
    memset(&exec, 0, sizeof(exec));
    exec.struct_size = (uint32_t)sizeof(exec);
    exec.workers     = 1u;

    lynx_in_t in;
    memset(&in, 0, sizeof(in));
    in.struct_size = (uint32_t)sizeof(in);

    lynx_out_t out;
    memset(&out, 0, sizeof(out));
    out.struct_size = (uint32_t)sizeof(out);

    lynx_error_report_t rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = (uint32_t)sizeof(rep);

    if (check_rc(lynx_locate(NULL, &ec, &in, &rep, &exec), LYNX_AUTH_REQUIRED, "locate PMDS no-auth")) return 1;
    if (check_rc(lynx_correct(NULL, &ec, &out, &rep, &exec), LYNX_AUTH_REQUIRED, "correct PMDS no-auth")) return 1;

    lynx_leaf_t leaf;
    memset(&leaf, 0, sizeof(leaf));
    lynx_integrity_t leaf_auth;
    memset(&leaf_auth, 0, sizeof(leaf_auth));
    leaf_auth.struct_size = (uint32_t)sizeof(leaf_auth);
    leaf_auth.scheme      = LYNX_LEAF_SHA256;
    leaf_auth.leaves      = &leaf;
    leaf_auth.leaf_count  = 1u;
    exec.auth = &leaf_auth;
    if (check_rc(lynx_locate(NULL, &ec, &in, &rep, &exec), LYNX_AUTH_REQUIRED, "locate PMDS leaf-only")) return 1;
    if (check_rc(lynx_correct(NULL, &ec, &out, &rep, &exec), LYNX_AUTH_REQUIRED, "correct PMDS leaf-only")) return 1;

    ec.mode = LYNX_EC_AUTH_MK;
    if (check_rc(lynx_correct(NULL, &ec, &out, &rep, &exec), LYNX_AUTH_REQUIRED, "correct MK leaf-only")) return 1;

    lynx_integrity_t stripe_auth;
    memset(&stripe_auth, 0, sizeof(stripe_auth));
    stripe_auth.struct_size = (uint32_t)sizeof(stripe_auth);
    stripe_auth.scheme      = LYNX_STRIPE_SHA256;
    exec.auth = &stripe_auth;
    if (check_rc(lynx_locate(NULL, &ec, &in, &rep, &exec), LYNX_INVALID_ARGUMENT, "locate MK full-stripe")) return 1;
    if (check_rc(lynx_correct(NULL, &ec, &out, &rep, &exec), LYNX_INVALID_ARGUMENT, "correct MK full-stripe")) return 1;

    return 0;
}

static int test_all_47_exported_symbols_callable(void) {
    if (lynx_abi_version() != LYNX_ABI_VERSION) return 1;
    if (strcmp(lynx_result_string(LYNX_SUCCESS), "LYNX_SUCCESS") != 0) return 1;
    if (strcmp(lynx_result_string(LYNX_AUTH_REQUIRED), "LYNX_AUTH_REQUIRED") != 0) return 1;
    if (strcmp(lynx_result_string(-999), "LYNX_UNKNOWN_ERROR") != 0) return 1;

    const LynxCpuIsa host_isa = lynx_detected_isa();
    if (host_isa < LYNX_ISA_SCALAR || host_isa > LYNX_ISA_NEON) return 1;

    if (lynx_alloc_aligned(0u) != NULL) return 1;
    if (lynx_alloc_aligned(SIZE_MAX) != NULL) return 1;
    void *arena = lynx_alloc_aligned(4096u);
    if (arena == NULL || (((uintptr_t)arena) % LYNX_ALIGNMENT) != 0u) return 1;

    lynx_config_t req_cfg;
    memset(&req_cfg, 0, sizeof(req_cfg));
    req_cfg.struct_size = (uint32_t)sizeof(req_cfg);
    req_cfg.k = 16u; req_cfg.r = 4u; req_cfg.l = 2u;
    lynx_config_t rec_cfg;
    memset(&rec_cfg, 0, sizeof(rec_cfg));
    rec_cfg.struct_size = (uint32_t)sizeof(rec_cfg);
    if (check_rc(lynx_recommend_profile(&req_cfg, NULL, &rec_cfg), LYNX_SUCCESS, "recommend 16+2+4")) return 1;
    if (rec_cfg.profile != LYNX_PROFILE_LRC_1BYTE_H4_ORBIT) return 1;

    LynxPlan *plan_out = NULL;
    /* Unbound shard_bytes == 0 MUST be rejected at plan_create with LYNX_INVALID_SIZE. */
    if (check_rc(lynx_plan_create(&rec_cfg, NULL, LYNX_ISA_AUTO, arena, 4096u, &plan_out),
                 LYNX_INVALID_SIZE, "plan_create unbound S=0")) return 1;
    if (plan_out != NULL) return 1;

    /* Bind to 4096 B shard and create a real Active LRC 308 (16+2+4) plan in pure C11! */
    rec_cfg.shard_bytes = 4096u;
    if (check_rc(lynx_plan_create(&rec_cfg, NULL, LYNX_ISA_AUTO, arena, 4096u, &plan_out),
                 LYNX_SUCCESS, "plan_create LRC 308 4KiB")) return 1;
    if (plan_out == NULL) return 1;

    void *zero_arena = lynx_alloc_aligned(4096u);
    if (zero_arena == NULL) return 1;
    memset(zero_arena, 0, 4096u);

    lynx_info_t info; memset(&info, 0, sizeof(info)); info.struct_size = (uint32_t)sizeof(info);
    lynx_node_info_t ninfo; memset(&ninfo, 0, sizeof(ninfo)); ninfo.struct_size = (uint32_t)sizeof(ninfo);
    lynx_io_info_t ioinfo; memset(&ioinfo, 0, sizeof(ioinfo)); ioinfo.struct_size = (uint32_t)sizeof(ioinfo);
    lynx_need_t need; memset(&need, 0, sizeof(need)); need.struct_size = (uint32_t)sizeof(need);
    lynx_build_t build; memset(&build, 0, sizeof(build)); build.struct_size = (uint32_t)sizeof(build);
    lynx_repair_request_t rreq; memset(&rreq, 0, sizeof(rreq)); rreq.struct_size = (uint32_t)sizeof(rreq);
    rreq.objective = LYNX_MIN_BYTES; rreq.trust = LYNX_TRUST_INPUTS;
    rreq.unavailable.words[0] = 1u; rreq.wanted.words[0] = 1u;
    lynx_update_request_t ureq; memset(&ureq, 0, sizeof(ureq)); ureq.struct_size = (uint32_t)sizeof(ureq);
    ureq.input = LYNX_OLD_NEW; ureq.result = LYNX_EMIT;
    lynx_scrub_request_t sreq; memset(&sreq, 0, sizeof(sreq)); sreq.struct_size = (uint32_t)sizeof(sreq);
    sreq.mode = LYNX_SCRUB_FULL;
    lynx_tile_t treq; memset(&treq, 0, sizeof(treq)); treq.struct_size = (uint32_t)sizeof(treq);
    lynx_scrub_result_t sres; memset(&sres, 0, sizeof(sres)); sres.struct_size = (uint32_t)sizeof(sres);
    lynx_graph_t gview; memset(&gview, 0, sizeof(gview)); gview.struct_size = (uint32_t)sizeof(gview);
    lynx_in_t in; memset(&in, 0, sizeof(in)); in.struct_size = (uint32_t)sizeof(in);
    lynx_out_t out; memset(&out, 0, sizeof(out)); out.struct_size = (uint32_t)sizeof(out);
    lynx_exec_t ex; memset(&ex, 0, sizeof(ex)); ex.struct_size = (uint32_t)sizeof(ex); ex.workers = 1u;
    lynx_hash_t h; memset(&h, 0, sizeof(h));
    lynx_epoch_t ep; memset(&ep, 0, sizeof(ep));
    lynx_packet_id_t pid; memset(&pid, 0, sizeof(pid));
    uint32_t pslot = 0u;
    size_t written = 0u;
    lynx_accum_t *acc_out = NULL;
    const LynxPlan *dummy_p = (const LynxPlan *)zero_arena;
    const lynx_io_plan_t *dummy_q = (const lynx_io_plan_t *)zero_arena;
    lynx_accum_t *dummy_a = (lynx_accum_t *)zero_arena;

    /* Uniform (ptr, count/bytes) ABI checks: both mismatch directions, overflow, alignment, ec mode! */
    lynx_piece_t dummy_piece; memset(&dummy_piece, 0, sizeof(dummy_piece));
    lynx_range_t dummy_range; memset(&dummy_range, 0, sizeof(dummy_range));
    lynx_region_t dummy_region; memset(&dummy_region, 0, sizeof(dummy_region));
    lynx_cost_t dummy_cost; memset(&dummy_cost, 0, sizeof(dummy_cost));
    lynx_ro_t dummy_ro; dummy_ro.data = NULL; dummy_ro.bytes = 1u; /* invalid raw span inside element 0 */

    lynx_in_t bad_in = in;
    bad_in.pieces = NULL; bad_in.piece_count = 1u;
    if (check_rc(lynx_encode(dummy_p, &bad_in, &out, &ex), LYNX_INVALID_ARGUMENT, "encode null pieces")) return 1;
    bad_in = in; bad_in.pieces = &dummy_piece; bad_in.piece_count = 0u;
    if (check_rc(lynx_encode(dummy_p, &bad_in, &out, &ex), LYNX_INVALID_ARGUMENT, "encode non-null 0 pieces")) return 1;
    bad_in = in; bad_in.pieces = &dummy_piece; bad_in.piece_count = SIZE_MAX;
    if (check_rc(lynx_encode(dummy_p, &bad_in, &out, &ex), LYNX_OVERFLOW, "encode pieces SIZE_MAX")) return 1;
    bad_in = in; bad_in.buffers = &dummy_ro; bad_in.count = SIZE_MAX;
    if (check_rc(lynx_verify(dummy_p, &bad_in, &ex), LYNX_OVERFLOW, "verify buffers SIZE_MAX before indexing")) return 1;

    lynx_repair_request_t bad_rreq = rreq;
    bad_rreq.targets = NULL; bad_rreq.target_count = 1u;
    if (check_rc(lynx_plan_repair(dummy_p, &bad_rreq, NULL, &build), LYNX_INVALID_ARGUMENT, "plan_repair null targets")) return 1;
    bad_rreq = rreq; bad_rreq.targets = &dummy_range; bad_rreq.target_count = 0u;
    if (check_rc(lynx_plan_repair(dummy_p, &bad_rreq, NULL, &build), LYNX_INVALID_ARGUMENT, "plan_repair non-null 0 targets")) return 1;

    lynx_tile_t bad_treq = treq;
    bad_treq.targets = &dummy_range; bad_treq.target_count = 0u;
    if (check_rc(lynx_plan_encode_range(dummy_p, &bad_treq, NULL, &build), LYNX_INVALID_ARGUMENT, "plan_encode_range non-null 0 targets")) return 1;

    lynx_update_request_t bad_ureq = ureq;
    bad_ureq.changes = &dummy_range; bad_ureq.change_count = 0u;
    if (check_rc(lynx_plan_update(dummy_p, &bad_ureq, NULL, &build), LYNX_INVALID_ARGUMENT, "plan_update non-null 0 changes")) return 1;

    lynx_io_limits_t bad_lim; memset(&bad_lim, 0, sizeof(bad_lim)); bad_lim.struct_size = (uint32_t)sizeof(bad_lim);
    bad_lim.regions = &dummy_region; bad_lim.region_count = 0u;
    if (check_rc(lynx_plan_repair(dummy_p, &rreq, &bad_lim, &build), LYNX_INVALID_ARGUMENT, "limits non-null 0 regions")) return 1;
    memset(&bad_lim, 0, sizeof(bad_lim)); bad_lim.struct_size = (uint32_t)sizeof(bad_lim);
    bad_lim.resident = &dummy_range; bad_lim.resident_count = 0u;
    if (check_rc(lynx_plan_repair(dummy_p, &rreq, &bad_lim, &build), LYNX_INVALID_ARGUMENT, "limits non-null 0 resident")) return 1;
    memset(&bad_lim, 0, sizeof(bad_lim)); bad_lim.struct_size = (uint32_t)sizeof(bad_lim);
    bad_lim.costs = &dummy_cost; bad_lim.cost_count = 0u;
    if (check_rc(lynx_plan_repair(dummy_p, &rreq, &bad_lim, &build), LYNX_INVALID_ARGUMENT, "limits non-null 0 costs")) return 1;

    if (check_rc(lynx_repair_flat(dummy_p, dummy_q, LYNX_EXACT_SLOTS, NULL, NULL, 0u, NULL, 0u,
                                  NULL, 0u, NULL, 0u, NULL, 1u, 0u, 0u, NULL, 0u, NULL),
                 LYNX_INVALID_ARGUMENT, "repair_flat null workspace")) return 1;

    /* 64-byte arena alignment checks on nonempty workspace, build storage, and state_storage. */
    uint8_t *unaligned_ptr = ((uint8_t *)arena) + 1u;
    lynx_exec_t bad_ex = ex;
    bad_ex.workers = 0u;
    if (check_rc(lynx_verify(dummy_p, &in, &bad_ex), LYNX_INVALID_ARGUMENT, "verify workers=0")) return 1;
    bad_ex = ex; bad_ex.workspace.data = unaligned_ptr; bad_ex.workspace.bytes = 64u;
    if (check_rc(lynx_verify(dummy_p, &in, &bad_ex), LYNX_BAD_ALIGNMENT, "verify misaligned workspace")) return 1;
    lynx_build_t bad_build = build;
    bad_build.mode = LYNX_BUILD; bad_build.storage.data = unaligned_ptr; bad_build.storage.bytes = 64u;
    if (check_rc(lynx_plan_repair(dummy_p, &rreq, NULL, &bad_build), LYNX_BAD_ALIGNMENT, "plan_repair misaligned storage")) return 1;
    if (check_rc(lynx_repair_begin(dummy_p, dummy_q, &ep, unaligned_ptr, 64u, &acc_out),
                 LYNX_BAD_ALIGNMENT, "repair_begin misaligned state")) return 1;

    /* Invalid ec.mode rejected consistently by lynx_requirements. */
    lynx_ec_t bad_ec; memset(&bad_ec, 0, sizeof(bad_ec));
    bad_ec.struct_size = (uint32_t)sizeof(bad_ec); bad_ec.mode = 99u;
    if (check_rc(lynx_requirements(dummy_p, LYNX_OP_CORRECT, dummy_q, &bad_ec, 1u, 0u, &need),
                 LYNX_INVALID_ARGUMENT, "requirements bad ec mode")) return 1;

    /* Independently determinable update / scrub / repair / batch / recommender diagnostics. */
    lynx_scrub_request_t bad_sreq = sreq;
    bad_sreq.mode = 99u;
    if (check_rc(lynx_plan_scrub(dummy_p, &bad_sreq, NULL, &build), LYNX_INVALID_ARGUMENT, "plan_scrub mode=99")) return 1;
    bad_sreq.mode = 0u;
    if (check_rc(lynx_plan_scrub(dummy_p, &bad_sreq, NULL, &build), LYNX_INVALID_ARGUMENT, "plan_scrub mode=0")) return 1;

    bad_ureq = ureq; bad_ureq.input = LYNX_RECOMPUTE; bad_ureq.result = LYNX_EMIT;
    if (check_rc(lynx_plan_update(dummy_p, &bad_ureq, NULL, &build), LYNX_INVALID_ARGUMENT, "plan_update RECOMPUTE+EMIT")) return 1;
    bad_ureq = ureq; bad_ureq.input = LYNX_RECOMPUTE; bad_ureq.result = LYNX_APPLY;
    if (check_rc(lynx_plan_update(dummy_p, &bad_ureq, NULL, &build), LYNX_INVALID_ARGUMENT, "plan_update RECOMPUTE+APPLY")) return 1;
    bad_ureq = ureq; bad_ureq.input = LYNX_RECOMPUTE; bad_ureq.result = LYNX_REPLACE;
    if (check_rc(lynx_plan_update(dummy_p, &bad_ureq, NULL, &build), LYNX_UNSUPPORTED, "plan_update RECOMPUTE+REPLACE valid")) return 1;
    bad_ureq = ureq; bad_ureq.input = 99u;
    if (check_rc(lynx_plan_update(dummy_p, &bad_ureq, NULL, &build), LYNX_INVALID_ARGUMENT, "plan_update input=99")) return 1;
    bad_ureq = ureq; bad_ureq.result = 99u;
    if (check_rc(lynx_plan_update(dummy_p, &bad_ureq, NULL, &build), LYNX_INVALID_ARGUMENT, "plan_update result=99")) return 1;

    bad_rreq = rreq; bad_rreq.method = 3u;
    if (check_rc(lynx_plan_repair(dummy_p, &bad_rreq, NULL, &build), LYNX_INVALID_ARGUMENT, "plan_repair unused method=3")) return 1;
    bad_rreq = rreq; bad_rreq.objective = 0u;
    if (check_rc(lynx_plan_repair(dummy_p, &bad_rreq, NULL, &build), LYNX_INVALID_ARGUMENT, "plan_repair objective=0")) return 1;
    bad_rreq = rreq; bad_rreq.trust = 0u;
    if (check_rc(lynx_plan_repair(dummy_p, &bad_rreq, NULL, &build), LYNX_INVALID_ARGUMENT, "plan_repair trust=0")) return 1;
    bad_rreq = rreq; bad_rreq.wanted.words[0] = 0u;
    if (check_rc(lynx_plan_repair(dummy_p, &bad_rreq, NULL, &build), LYNX_INVALID_ARGUMENT, "plan_repair empty wanted")) return 1;
    bad_rreq = rreq; bad_rreq.wanted.words[0] = 2u;
    if (check_rc(lynx_plan_repair(dummy_p, &bad_rreq, NULL, &build), LYNX_INVALID_ARGUMENT, "plan_repair wanted not subset of unavailable")) return 1;

    /* Batch job nested-null and nested-buffer-span checks matching C++ mock parity. */
    lynx_job_t null_in_job; memset(&null_in_job, 0, sizeof(null_in_job));
    null_in_job.struct_size = (uint32_t)sizeof(null_in_job);
    const lynx_job_t *null_in_jobs[1] = {&null_in_job};
    LynxResult batch_st[1] = {LYNX_INTERNAL_ERROR};
    if (check_rc(lynx_repair_batch(dummy_p, dummy_q, null_in_jobs, 1u, batch_st),
                 LYNX_INVALID_ARGUMENT, "repair_batch null in")) return 1;
    lynx_in_t bad_bin = in; bad_bin.count = 1u; bad_bin.buffers = NULL;
    lynx_job_t bad_bin_job; memset(&bad_bin_job, 0, sizeof(bad_bin_job));
    bad_bin_job.struct_size = (uint32_t)sizeof(bad_bin_job);
    bad_bin_job.in = &bad_bin; bad_bin_job.out = &out; bad_bin_job.exec = &ex;
    const lynx_job_t *bad_bin_jobs[1] = {&bad_bin_job};
    if (check_rc(lynx_repair_batch(dummy_p, dummy_q, bad_bin_jobs, 1u, batch_st),
                 LYNX_INVALID_ARGUMENT, "repair_batch nested in.count=1 buffers=NULL")) return 1;

    /* Clay 10+4 AUTO profile layout-compatible diagnostics match explicit profile 100. */
    lynx_config_t clay_diag; memset(&clay_diag, 0, sizeof(clay_diag));
    clay_diag.struct_size = (uint32_t)sizeof(clay_diag);
    clay_diag.family = LYNX_CODE_CLAY; clay_diag.profile = LYNX_PROFILE_AUTO;
    clay_diag.layout = LYNX_LAYOUT_BALANCED; clay_diag.layout_parameter = 1u;
    clay_diag.k = 10u; clay_diag.r = 4u;
    if (check_rc(lynx_recommend_profile(&clay_diag, NULL, &rec_cfg),
                 LYNX_INVALID_ARGUMENT, "recommend Clay 10+4 AUTO BALANCED param=1")) return 1;
    clay_diag.layout = LYNX_LAYOUT_HOT_GROUP; clay_diag.layout_parameter = 4u;
    if (check_rc(lynx_recommend_profile(&clay_diag, NULL, &rec_cfg),
                 LYNX_INVALID_GEOMETRY, "recommend Clay 10+4 AUTO HOT_GROUP param=4")) return 1;
    /* Canonical Clay 10+4 LINEAR wire with layout_parameter=1 rejected as WIRE_MISMATCH. */
    lynx_config_t clay_lin; memset(&clay_lin, 0, sizeof(clay_lin));
    clay_lin.struct_size = (uint32_t)sizeof(clay_lin);
    clay_lin.family = LYNX_CODE_CLAY; clay_lin.profile = LYNX_PROFILE_CLAY_STANDARD;
    clay_lin.layout = LYNX_LAYOUT_LINEAR; clay_lin.k = 10u; clay_lin.r = 4u; clay_lin.shard_bytes = 1048576u;
    if (check_rc(lynx_describe(&clay_lin, NULL, LYNX_ISA_AUTO, &info), LYNX_SUCCESS, "describe clay_lin")) return 1;
    lynx_wire_header_t wh_bad;
    if (check_rc(lynx_wire_unpack(&info.wire, &wh_bad), LYNX_SUCCESS, "unpack clay_lin")) return 1;
    wh_bad.layout_parameter = 1u;
    lynx_wire_descriptor_t wd_bad;
    if (check_rc(lynx_wire_pack(&wh_bad, &wd_bad), LYNX_WIRE_MISMATCH, "pack clay_lin param=1")) return 1;

    /* Uninitialized handles MUST return LYNX_NOT_INITIALIZED on wired entry points. */
    if (check_rc(lynx_plan_info(dummy_p, &info), LYNX_NOT_INITIALIZED, "plan_info uninit")) return 1;
    if (check_rc(lynx_node_info(dummy_p, 0u, &ninfo), LYNX_NOT_INITIALIZED, "node_info uninit")) return 1;
    if (check_rc(lynx_plane_slot(dummy_p, 0u, 0u, &pslot), LYNX_NOT_INITIALIZED, "plane_slot uninit")) return 1;
    if (check_rc(lynx_io_plan_info(dummy_q, &ioinfo), LYNX_NOT_INITIALIZED, "io_plan_info uninit")) return 1;

    /* Real C11 end-to-end encode -> verify -> digest -> plan_repair -> rebind -> repair -> locate/correct! */
    if (check_rc(lynx_plan_info(plan_out, &info), LYNX_SUCCESS, "plan_info real")) return 1;
    if (info.n != 22u || info.alpha != 1u) return 1;
    if (check_rc(lynx_node_info(plan_out, 0u, &ninfo), LYNX_SUCCESS, "node_info data0")) return 1;
    if (ninfo.kind != LYNX_DATA || ninfo.local_group != 0u) return 1;
    if (check_rc(lynx_node_info(plan_out, 16u, &ninfo), LYNX_SUCCESS, "node_info local0")) return 1;
    if (ninfo.kind != LYNX_LOCAL || ninfo.local_group != 0u) return 1;
    if (check_rc(lynx_node_info(plan_out, 18u, &ninfo), LYNX_SUCCESS, "node_info global0")) return 1;
    if (ninfo.kind != LYNX_GLOBAL || ninfo.local_group != LYNX_NONE) return 1;
    if (check_rc(lynx_plane_slot(plan_out, 0u, 0u, &pslot), LYNX_SUCCESS, "plane_slot real")) return 1;
    if (pslot != 0u) return 1;

    /* Three-mode lynx_plan_repair (BOUND -> MEASURE -> BUILD) + lynx_rebind_io + lynx_io_plan_info. */
    build.mode = LYNX_BOUND;
    if (check_rc(lynx_plan_repair(plan_out, &rreq, NULL, &build), LYNX_SUCCESS, "plan_repair BOUND")) return 1;
    void *sched_scratch = lynx_alloc_aligned(build.scratch_bytes);
    if (sched_scratch == NULL) return 1;
    build.mode = LYNX_MEASURE;
    build.scratch.data = sched_scratch;
    build.scratch.bytes = build.scratch_bytes;
    if (check_rc(lynx_plan_repair(plan_out, &rreq, NULL, &build), LYNX_SUCCESS, "plan_repair MEASURE")) return 1;
    void *sched_storage = lynx_alloc_aligned(build.storage_bytes);
    if (sched_storage == NULL) return 1;
    build.mode = LYNX_BUILD;
    build.storage.data = sched_storage;
    build.storage.bytes = build.storage_bytes;
    if (check_rc(lynx_plan_repair(plan_out, &rreq, NULL, &build), LYNX_SUCCESS, "plan_repair BUILD")) return 1;
    lynx_io_plan_t *sched = build.plan;
    if (sched == NULL) return 1;
    if (check_rc(lynx_io_plan_info(sched, &ioinfo), LYNX_SUCCESS, "io_plan_info real")) return 1;
    if (ioinfo.helper_count != 8u || ioinfo.source_count != 8u || ioinfo.output_count != 1u) return 1;

    /* Rebind schedule under new limits: recipe_hash invariant! */
    lynx_build_t rb; memset(&rb, 0, sizeof(rb)); rb.struct_size = (uint32_t)sizeof(rb);
    rb.mode = LYNX_BOUND;
    if (check_rc(lynx_rebind_io(plan_out, sched, NULL, &rb), LYNX_SUCCESS, "rebind BOUND")) return 1;
    void *rb_scratch = lynx_alloc_aligned(rb.scratch_bytes);
    void *rb_storage = lynx_alloc_aligned(rb.storage_bytes);
    if (rb_scratch == NULL || rb_storage == NULL) return 1;
    rb.mode = LYNX_BUILD;
    rb.scratch.data = rb_scratch; rb.scratch.bytes = rb.scratch_bytes;
    rb.storage.data = rb_storage; rb.storage.bytes = rb.storage_bytes;
    if (check_rc(lynx_rebind_io(plan_out, sched, NULL, &rb), LYNX_SUCCESS, "rebind BUILD")) return 1;
    lynx_io_info_t rb_info; memset(&rb_info, 0, sizeof(rb_info)); rb_info.struct_size = (uint32_t)sizeof(rb_info);
    if (check_rc(lynx_io_plan_info(rb.plan, &rb_info), LYNX_SUCCESS, "rebind info")) return 1;
    if (memcmp(rb_info.recipe_hash.bytes, ioinfo.recipe_hash.bytes, LYNX_HASH_BYTES) != 0) return 1;
    lynx_io_plan_destroy(rb.plan);
    lynx_free_aligned(rb_storage);
    lynx_free_aligned(rb_scratch);

    /* Allocate 22 x 4096 B stripe + workspace and run encode, digest, verify, repair, flat, batch, locate, correct! */
    uint8_t *stripe_mem = (uint8_t *)lynx_alloc_aligned(22u * 4096u);
    uint8_t *rec_buf    = (uint8_t *)lynx_alloc_aligned(4096u);
    uint8_t *rec_buf2   = (uint8_t *)lynx_alloc_aligned(4096u);
    if (stripe_mem == NULL || rec_buf == NULL || rec_buf2 == NULL) return 1;
    for (size_t i = 0u; i < 16u * 4096u; ++i) {
        const size_t shard_idx = i >> 12u;
        const size_t off_idx   = i & 4095u;
        stripe_mem[i] = (uint8_t)((((off_idx * 73u) ^ (shard_idx * 131u) ^ ((off_idx >> 8u) * 37u)) + 19u) & 0xFFu);
    }
    memset(stripe_mem + 16u * 4096u, 0, 6u * 4096u);

    size_t max_ws = 0u;
    static const LynxOperation ops_to_size[5] = {
        LYNX_OP_ENCODE, LYNX_OP_VERIFY, LYNX_OP_REPAIR, LYNX_OP_LOCATE, LYNX_OP_CORRECT
    };
    for (size_t oi = 0u; oi < 5u; ++oi) {
        if (check_rc(lynx_requirements(plan_out, ops_to_size[oi],
                                       (ops_to_size[oi] == LYNX_OP_REPAIR) ? sched : NULL,
                                       NULL, 1u, 32u, &need),
                     LYNX_SUCCESS, "requirements real")) return 1;
        if (need.workspace_bytes > max_ws) max_ws = need.workspace_bytes;
    }
    void *ws_mem = lynx_alloc_aligned(max_ws);
    if (ws_mem == NULL) return 1;
    ex.workspace.data  = ws_mem;
    ex.workspace.bytes = max_ws;

    lynx_ro_t data_ro[16];
    lynx_rw_t par_rw[6];
    lynx_ro_t all_ro[22];
    lynx_rw_t all_rw[22];
    for (size_t i = 0u; i < 16u; ++i) {
        data_ro[i].data = stripe_mem + i * 4096u; data_ro[i].bytes = 4096u;
    }
    for (size_t i = 0u; i < 6u; ++i) {
        par_rw[i].data = stripe_mem + (16u + i) * 4096u; par_rw[i].bytes = 4096u;
    }
    for (size_t i = 0u; i < 22u; ++i) {
        all_ro[i].data = stripe_mem + i * 4096u; all_ro[i].bytes = 4096u;
        all_rw[i].data = stripe_mem + i * 4096u; all_rw[i].bytes = 4096u;
    }

    lynx_in_t enc_in = in; enc_in.buffers = data_ro; enc_in.count = 16u;
    lynx_out_t enc_out = out; enc_out.buffers = par_rw; enc_out.count = 6u;
    if (check_rc(lynx_encode(plan_out, &enc_in, &enc_out, &ex), LYNX_SUCCESS, "encode C11")) return 1;
    if (check_rc(lynx_digest(plan_out, &enc_in, 1u, 2u, NULL, &h, &ex), LYNX_SUCCESS, "digest C11")) return 1;

    lynx_integrity_t sauth; memset(&sauth, 0, sizeof(sauth));
    sauth.struct_size = (uint32_t)sizeof(sauth);
    sauth.scheme = LYNX_STRIPE_SHA256;
    sauth.stripe_id = 1u; sauth.generation = 2u; sauth.expected_digest = h;
    ex.auth = &sauth;
    lynx_in_t ver_in = in; ver_in.buffers = all_ro; ver_in.count = 22u;
    if (check_rc(lynx_verify(plan_out, &ver_in, &ex), LYNX_SUCCESS, "verify C11 auth")) return 1;
    ex.auth = NULL;

    /* Repair node 0 via SOURCE_SLOTS, repair_private, repair_batch, and repair_flat! */
    lynx_ro_t src_ro[8];
    for (size_t s = 0u; s < ioinfo.source_count; ++s) {
        src_ro[s].data  = stripe_mem + (size_t)ioinfo.sources[s].node * 4096u + (size_t)ioinfo.sources[s].off;
        src_ro[s].bytes = (size_t)ioinfo.sources[s].len;
    }
    lynx_in_t rep_in = in;
    rep_in.space   = LYNX_SOURCE_SLOTS;
    rep_in.buffers = src_ro;
    rep_in.count   = ioinfo.source_count;
    rep_in.binding = &ioinfo.binding_hash;
    lynx_rw_t rec_rw[1] = {{rec_buf, 4096u}};
    lynx_out_t rep_out = out; rep_out.buffers = rec_rw; rep_out.count = 1u;
    memset(rec_buf, 0xCC, 4096u);
    if (check_rc(lynx_repair_from_slices(plan_out, sched, &rep_in, &rep_out, &ex),
                 LYNX_SUCCESS, "repair_from_slices C11")) return 1;
    if (memcmp(rec_buf, stripe_mem, 4096u) != 0) return 1;

    memset(rec_buf, 0xAA, 4096u);
    if (check_rc(lynx_repair_private(plan_out, sched, &rep_in, &rep_out, &ex),
                 LYNX_SUCCESS, "repair_private C11")) return 1;
    if (memcmp(rec_buf, stripe_mem, 4096u) != 0) return 1;

    if (check_rc(lynx_repair_batch(plan_out, sched, NULL, 0u, NULL),
                 LYNX_SUCCESS, "repair_batch empty C11")) return 1;

    /* Nonempty 2-job C11 lynx_repair_batch into two distinct poisoned output buffers. */
    memset(rec_buf, 0x33, 4096u);
    memset(rec_buf2, 0x44, 4096u);
    lynx_rw_t rec2_rw[1] = {{rec_buf2, 4096u}};
    lynx_out_t rep_out2 = out; rep_out2.buffers = rec2_rw; rep_out2.count = 1u;
    lynx_job_t c11_j0; memset(&c11_j0, 0, sizeof(c11_j0));
    c11_j0.struct_size = (uint32_t)sizeof(c11_j0);
    c11_j0.in = &rep_in; c11_j0.out = &rep_out; c11_j0.exec = &ex;
    lynx_job_t c11_j1; memset(&c11_j1, 0, sizeof(c11_j1));
    c11_j1.struct_size = (uint32_t)sizeof(c11_j1);
    c11_j1.in = &rep_in; c11_j1.out = &rep_out2; c11_j1.exec = &ex;
    const lynx_job_t *c11_jobs[2] = {&c11_j0, &c11_j1};
    LynxResult c11_st[2] = {LYNX_INTERNAL_ERROR, LYNX_INTERNAL_ERROR};
    if (check_rc(lynx_repair_batch(plan_out, sched, c11_jobs, 2u, c11_st),
                 LYNX_SUCCESS, "repair_batch 2-job C11")) return 1;
    if (c11_st[0] != LYNX_SUCCESS || c11_st[1] != LYNX_SUCCESS) return 1;
    if (memcmp(rec_buf, stripe_mem, 4096u) != 0 || memcmp(rec_buf2, stripe_mem, 4096u) != 0) return 1;

    /* Flat repair via single contiguous packed buffer + piece tables. */
    uint8_t *flat_src = (uint8_t *)lynx_alloc_aligned(8u * 4096u);
    if (flat_src == NULL) return 1;
    lynx_piece_t flat_in_pcs[8];
    for (size_t s = 0u; s < 8u; ++s) {
        memcpy(flat_src + s * 4096u, src_ro[s].data, 4096u);
        flat_in_pcs[s].slot = (uint32_t)s; flat_in_pcs[s].buffer = 0u;
        flat_in_pcs[s].slot_off = 0u; flat_in_pcs[s].buffer_off = (uint64_t)(s * 4096u);
        flat_in_pcs[s].len = 4096u;
    }
    lynx_piece_t flat_out_pcs[1] = {{0u, 0u, 0u, 0u, 4096u}};
    memset(rec_buf, 0x55, 4096u);
    if (check_rc(lynx_repair_flat(plan_out, sched, LYNX_SOURCE_SLOTS, &ioinfo.binding_hash,
                                  flat_src, 8u * 4096u, flat_in_pcs, 8u,
                                  rec_buf, 4096u, flat_out_pcs, 1u,
                                  ws_mem, max_ws, 1u, 2u, NULL, 0u, NULL),
                 LYNX_SUCCESS, "repair_flat C11")) return 1;
    if (memcmp(rec_buf, stripe_mem, 4096u) != 0) return 1;
    lynx_free_aligned(flat_src);

    /* Locate & correct a 1-bit silent corruption on shard 3 under BDD + STRIPE_SHA256! */
    stripe_mem[3u * 4096u + 77u] ^= 0x80u;
    lynx_ec_t bdd_ec; memset(&bdd_ec, 0, sizeof(bdd_ec));
    bdd_ec.struct_size = (uint32_t)sizeof(bdd_ec);
    bdd_ec.mode = LYNX_EC_BOUNDED_DISTANCE;
    lynx_error_report_t erep; memset(&erep, 0, sizeof(erep));
    erep.struct_size = (uint32_t)sizeof(erep);
    ex.auth = &sauth;
    if (check_rc(lynx_locate(plan_out, &bdd_ec, &ver_in, &erep, &ex), LYNX_SUCCESS, "locate C11 BDD")) return 1;
    if (erep.errors != 1u || (erep.error_nodes.words[0] & (UINT64_C(1) << 3u)) == 0u || erep.authenticated != 1u) return 1;
    lynx_out_t cor_out = out; cor_out.buffers = all_rw; cor_out.count = 22u;
    memset(&erep, 0, sizeof(erep)); erep.struct_size = (uint32_t)sizeof(erep);
    if (check_rc(lynx_correct(plan_out, &bdd_ec, &cor_out, &erep, &ex), LYNX_SUCCESS, "correct C11 BDD")) return 1;
    if (erep.errors != 1u || (erep.error_nodes.words[0] & (UINT64_C(1) << 3u)) == 0u) return 1;
    if (check_rc(lynx_verify(plan_out, &ver_in, &ex), LYNX_SUCCESS, "verify post-correct C11")) return 1;
    ex.auth = NULL;

    /* Call all remaining deferred Layer-2 entry points with output snapshots verifying 0 mutation! */
    build.storage_bytes = 0x1234u;
    build.scratch_bytes = 0x5678u;
    sres.tested_bytes   = 0xCAFEu;
    written             = 0xBEEFu;
    gview.frame_count   = 0xDEADu;
    acc_out             = dummy_a;
    const lynx_build_t        build_snap   = build;
    const lynx_scrub_result_t sres_snap    = sres;
    const size_t              written_snap = written;
    const lynx_graph_t        gview_snap   = gview;
    lynx_accum_t *const       acc_snap     = acc_out;
    if (check_rc(lynx_plan_update(dummy_p, &ureq, NULL, &build), LYNX_UNSUPPORTED, "plan_update")) return 1;
    if (check_rc(lynx_update_delta(dummy_p, dummy_q, &in, &out, &ex), LYNX_UNSUPPORTED, "update_delta")) return 1;
    if (check_rc(lynx_plan_scrub(dummy_p, &sreq, NULL, &build), LYNX_UNSUPPORTED, "plan_scrub")) return 1;
    if (check_rc(lynx_scrub(dummy_p, dummy_q, &in, &sres, &ex), LYNX_UNSUPPORTED, "scrub")) return 1;
    if (check_rc(lynx_plan_encode_range(dummy_p, &treq, NULL, &build), LYNX_UNSUPPORTED, "plan_encode_range")) return 1;
    if (check_rc(lynx_encode_range(dummy_p, dummy_q, &in, &out, &ex), LYNX_UNSUPPORTED, "encode_range")) return 1;
    if (check_rc(lynx_degraded_read_range(dummy_p, dummy_q, &in, &out, &ex), LYNX_UNSUPPORTED, "degraded_read_range")) return 1;
    if (check_rc(lynx_recipe_export(dummy_q, NULL, 0u, &written), LYNX_UNSUPPORTED, "recipe_export")) return 1;
    if (check_rc(lynx_recipe_import(dummy_p, NULL, 0u, &build), LYNX_UNSUPPORTED, "recipe_import")) return 1;
    if (check_rc(lynx_graph(dummy_q, &gview), LYNX_UNSUPPORTED, "graph")) return 1;
    if (check_rc(lynx_helper_plan(dummy_p, dummy_q, 0u, NULL, &build), LYNX_UNSUPPORTED, "helper_plan")) return 1;
    if (check_rc(lynx_helper_project(dummy_p, dummy_q, &in, &out, &ex), LYNX_UNSUPPORTED, "helper_project")) return 1;
    if (check_rc(lynx_rack_aggregate(dummy_p, dummy_q, &pid, NULL, 0u, &in, &out, &ex), LYNX_UNSUPPORTED, "rack_aggregate")) return 1;
    if (check_rc(lynx_repair_begin(dummy_p, dummy_q, &ep, NULL, 0u, &acc_out), LYNX_UNSUPPORTED, "repair_begin")) return 1;
    if (check_rc(lynx_repair_accumulate(dummy_a, &pid, &in, &ex), LYNX_UNSUPPORTED, "repair_accumulate")) return 1;
    if (check_rc(lynx_repair_finalize(dummy_a, &out, &ex), LYNX_UNSUPPORTED, "repair_finalize")) return 1;
    if (memcmp(&build, &build_snap, sizeof(build)) != 0 ||
        memcmp(&sres, &sres_snap, sizeof(sres)) != 0 ||
        written != written_snap ||
        memcmp(&gview, &gview_snap, sizeof(gview)) != 0 ||
        acc_out != acc_snap) {
        return 1;
    }

    lynx_io_plan_destroy(sched);
    if (check_rc(lynx_io_plan_info(sched, &ioinfo), LYNX_NOT_INITIALIZED, "io_plan_info destroyed")) return 1;
    lynx_plan_destroy(plan_out);
    if (check_rc(lynx_plan_info(plan_out, &info), LYNX_NOT_INITIALIZED, "plan_info destroyed")) return 1;
    lynx_plan_destroy(NULL);
    lynx_io_plan_destroy(NULL);
    lynx_repair_destroy(NULL);
    lynx_free_aligned(ws_mem);
    lynx_free_aligned(rec_buf2);
    lynx_free_aligned(rec_buf);
    lynx_free_aligned(stripe_mem);
    lynx_free_aligned(sched_storage);
    lynx_free_aligned(sched_scratch);
    lynx_free_aligned(zero_arena);
    lynx_free_aligned(arena);
    lynx_free_aligned(NULL);
    return 0;
}

int main(void) {
    if (test_describe_and_frozen_wire_vectors() != 0) return 1;
    if (test_recommender_matrix() != 0) return 2;
    if (test_xor_diff_and_auth_gates() != 0) return 3;
    if (test_all_47_exported_symbols_callable() != 0) return 4;
    printf("test_a0_c_consumer (C11): PASS (47/47 exports, 16 frozen wire vectors, 13 TIER-A + 22 TIER-B, boundaries, recommender, AUTH_PMDS + XOR verified)\n");
    return 0;
}
