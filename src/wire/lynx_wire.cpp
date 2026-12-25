/* Persistent 64-byte wire descriptors for seven profiles: Clay (101, 105, 106),
 * Wide (230) and MR-LRC (300, 311, 312; legacy non-MR 301 retired). resolve_profile defines each byte grid
 * (m, b). Round to b * ceil(max(requested, m) / b) before binding.
 * Flat64's gcd(L6, L4) describes its planes, independently of this grid. */
#define LYNX_ENFORCE_BASELINE_TU 1
#include "core/lynx_internal.hpp"
#include "integrity/lynx_sha256.hpp"
#include "profiles/clay_r6/clay_r6_engine.hpp"

#include <cstdint>
#include <cstring>

namespace lynx_internal {
namespace {

void put_le16(uint8_t* dst, uint16_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

void put_le32(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

void put_le64(uint8_t* dst, uint64_t v) noexcept {
    put_le32(dst, static_cast<uint32_t>(v & 0xFFFFFFFFu));
    put_le32(dst + 4, static_cast<uint32_t>(v >> 32u));
}

uint16_t get_le16(const uint8_t* src) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(src[0]) |
        static_cast<uint16_t>(static_cast<uint16_t>(src[1]) << 8u));
}

uint32_t get_le32(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8u) |
           (static_cast<uint32_t>(src[2]) << 16u) |
           (static_cast<uint32_t>(src[3]) << 24u);
}

uint64_t get_le64(const uint8_t* src) noexcept {
    return static_cast<uint64_t>(get_le32(src)) |
           (static_cast<uint64_t>(get_le32(src + 4)) << 32u);
}

uint32_t crc32c_bytes(const uint8_t* data, std::size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (std::size_t i = 0u; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = 0u - (crc & 1u);
            crc = (crc >> 1u) ^ (0x82F63B78u & mask);
        }
    }
    return ~crc;
}

uint32_t balanced_partition_crc32c(uint32_t total_items, uint32_t groups) noexcept {
    if (groups == 0u || groups > LYNX_MAX_NODES) {
        return 0u;
    }
    uint8_t buf[LYNX_MAX_NODES * 4u];
    const uint32_t base = total_items / groups;
    const uint32_t rem  = total_items % groups;
    for (uint32_t g = 0u; g < groups; ++g) {
        const uint32_t sz = base + ((g < rem) ? 1u : 0u);
        put_le32(buf + static_cast<std::size_t>(g) * 4u, sz);
    }
    return crc32c_bytes(buf, static_cast<std::size_t>(groups) * 4u);
}

bool retired_profile(lynx_profile_t p) noexcept {
    switch (p) {
        case 100: case 102: case 103: case 104:
        case 200: case 201: case 202: case 203: case 204: case 205:
        case 210: case 211: case 212: case 213:
        case 220: case 221: case 222: case 223: case 224: case 225:
        case 231: case 232:
        case 301: case 302: case 303: case 304: case 305: case 306:
        case 307: case 308: case 309: case 310:
        case 400: case 401:
            return true;
        default:
            return false;
    }
}

struct ResolvedProfileSpec {
    LynxCode    family;
    lynx_profile_t profile;
    LynxLayout  layout;
    uint32_t    layout_parameter;
    uint32_t    k;
    uint32_t    r;
    uint32_t    l;
    uint32_t    alpha;
    uint32_t    symbol_bytes;
    uint32_t    distance;
    uint64_t    caps;
    uint64_t    min_shard_bytes;
    uint64_t    shard_multiple;
    uint64_t    plan_bytes;
    uint32_t    field_tag;
    uint32_t    ring_param;
    uint32_t    generator_tag;
    uint32_t    group_tag;
};

LynxResult resolve_profile(
    const lynx_config_t& cfg,
    bool                 from_wire,
    ResolvedProfileSpec& out) noexcept {
    if (retired_profile(cfg.profile)) return LYNX_UNSUPPORTED;
    if (from_wire && (cfg.profile == LYNX_PROFILE_AUTO || cfg.layout == LYNX_LAYOUT_AUTO))
        return LYNX_WIRE_MISMATCH;
    if (cfg.k == 0u || static_cast<uint64_t>(cfg.k) + cfg.l + cfg.r > LYNX_MAX_NODES ||
        (from_wire && cfg.shard_bytes == 0u)) return LYNX_INVALID_GEOMETRY;
    const lynx_profile_t prof = cfg.profile;
    LynxLayout lay = cfg.layout;
    std::memset(&out, 0, sizeof(out));
    out.k                = cfg.k;
    out.r                = cfg.r;
    out.l                = cfg.l;
    out.layout_parameter = cfg.layout_parameter;

    switch (prof) {
        case LYNX_PROFILE_CLAY_SHARED16: {
            if (cfg.l != 0u || cfg.r != 4u ||
                (cfg.k != 6u && cfg.k != 10u && cfg.k != 12u && cfg.k != 16u && cfg.k != 20u)) {
                return LYNX_INVALID_GEOMETRY;
            }
            if (lay == LYNX_LAYOUT_AUTO) lay = LYNX_LAYOUT_SHARED_ROTATE;
            if (lay != LYNX_LAYOUT_LINEAR && lay != LYNX_LAYOUT_SHARED_ROTATE) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_UNSUPPORTED;
            }
            if (cfg.layout_parameter != 0u) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            }
            const uint32_t t = (cfg.k + cfg.r + cfg.r - 1u) / cfg.r;
            out.family          = LYNX_CODE_CLAY;
            out.profile         = LYNX_PROFILE_CLAY_SHARED16;
            out.layout          = lay;
            out.alpha           = 16u;
            out.symbol_bytes    = 1u;
            out.distance        = 5u;
            out.caps            = LYNX_CAP_MDS | LYNX_CAP_BDD | LYNX_CAP_LEAVES;
            out.shard_multiple  = 1024u;
            out.min_shard_bytes = 1024u;
            out.plan_bytes      = 4096u;
            out.field_tag       = 0x0000011Du;
            out.ring_param      = 0u;
            out.generator_tag   = 0x00000007u; /* c = 0x07 Vandermonde recipe */
            out.group_tag       = cfg.r * (t - 1u); /* Mother K_0: 8, 12, 12, 16, 20 */
            break;
        }
        case LYNX_PROFILE_SHARED16_R6: {
            if (cfg.l != 0u || cfg.r != 6u || cfg.k < 6u || cfg.k > 18u) {
                return LYNX_INVALID_GEOMETRY;
            }
            if (lay == LYNX_LAYOUT_AUTO) lay = LYNX_LAYOUT_SHARED_ROTATE;
            if (lay != LYNX_LAYOUT_LINEAR && lay != LYNX_LAYOUT_SHARED_ROTATE) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_UNSUPPORTED;
            }
            if (cfg.layout_parameter != 0u) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            }
            const uint32_t raw_t = (cfg.k + 6u + 3u) / 4u;
            const uint32_t t     = (raw_t < 4u) ? 4u : raw_t;
            out.family          = LYNX_CODE_CLAY;
            out.profile         = LYNX_PROFILE_SHARED16_R6;
            out.layout          = lay;
            out.alpha           = 16u;
            out.symbol_bytes    = 2u;
            out.distance        = 7u;
            out.caps            = LYNX_CAP_MDS | LYNX_CAP_BDD | LYNX_CAP_LEAVES;
            out.shard_multiple  = 2048u;
            out.min_shard_bytes = 2048u;
            out.plan_bytes      = 8192u;
            out.field_tag       = 0x0000011Du;
            out.ring_param      = (t <= 4u) ? 0x00000020u : 0x0000002Bu;
            out.generator_tag   = (t <= 4u) ? 0x00060001u : 0x00060002u;
            out.group_tag       = 4u * t;
            break;
        }
        case LYNX_PROFILE_FLAT64_R6: {
            if (cfg.l != 0u || cfg.r != 6u || cfg.k < 6u || cfg.k > 24u) {
                return LYNX_INVALID_GEOMETRY;
            }
            if (lay == LYNX_LAYOUT_AUTO) lay = LYNX_LAYOUT_LINEAR;
            if (lay != LYNX_LAYOUT_LINEAR) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_UNSUPPORTED;
            }
            if (cfg.layout_parameter != 0u) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            }
            if (cfg.shard_bytes != 0u) {
                uint64_t L6 = 0u, L4 = 0u;
                lynx_clay_r6::clay_r6_split_flat64_sizes(cfg.shard_bytes, &L6, &L4);
                if (L6 < 256u || L4 < 256u || (6u * L6 + 4u * L4) != cfg.shard_bytes) {
                    return LYNX_INVALID_SIZE;
                }
            }
            const uint32_t p_start = (cfg.k <= 10u) ? 10u : ((cfg.k <= 16u) ? 16u : 24u);
            out.family          = LYNX_CODE_CLAY;
            out.profile         = LYNX_PROFILE_FLAT64_R6;
            out.layout          = lay;
            out.alpha           = 10u;
            out.symbol_bytes    = (cfg.k <= 16u) ? 2u : 4u;
            out.distance        = 7u;
            out.caps            = LYNX_CAP_MDS | LYNX_CAP_BDD | LYNX_CAP_LEAVES;
            out.shard_multiple  = 512u;
            out.min_shard_bytes = 4096u;
            out.plan_bytes      = 8192u;
            out.field_tag       = 0x0000011Du;
            out.ring_param      = (cfg.k <= 10u) ? 0x00200020u : ((cfg.k <= 16u) ? 0x0060002Bu : 0x00040006u);
            out.generator_tag   = (cfg.k <= 10u) ? ((p_start << 8u) | 1u) : ((p_start << 8u) | 2u);
            out.group_tag       = 0x00060004u;
            break;
        }
        case LYNX_PROFILE_TRANSPOSE_FLAT_T16: {
            if (cfg.l != 0u || cfg.k != 64u || cfg.r != 16u) return LYNX_INVALID_GEOMETRY;
            if (lay == LYNX_LAYOUT_AUTO) lay = LYNX_LAYOUT_LINEAR;
            if (lay != LYNX_LAYOUT_LINEAR && lay != LYNX_LAYOUT_DIAGONAL_MDS) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_UNSUPPORTED;
            }
            if (cfg.layout_parameter != 0u) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            }
            const uint64_t grid = (lay == LYNX_LAYOUT_DIAGONAL_MDS) ? 65536u : 1024u;
            out.family          = LYNX_CODE_WIDE;
            out.profile         = LYNX_PROFILE_TRANSPOSE_FLAT_T16;
            out.layout          = lay;
            out.alpha           = 16u;
            out.symbol_bytes    = 16u;
            out.distance        = 17u;
            /* Flat T16 qualifies e <= 1 with no simultaneous erasures. */
            out.caps            = LYNX_CAP_MDS | LYNX_CAP_BDD | LYNX_CAP_LEAVES;
            out.min_shard_bytes = grid;
            out.shard_multiple  = grid;
            out.plan_bytes      = 8192u;
            out.field_tag       = 0x0000011Du;
            out.ring_param      = 16u; /* Extension degree a = 16 over GF(2^8) */
            out.generator_tag   = 0x00060002u; /* (f16_const=0x06 << 16) | gamma_8=0x02 */
            out.group_tag       = balanced_partition_crc32c(80u, 16u);
            break;
        }
        case LYNX_PROFILE_LRC_MR_SUMRANK: {
            if (cfg.l == 0u || cfg.r == 0u || cfg.r > 4u || cfg.k < cfg.l) {
                return LYNX_INVALID_GEOMETRY;
            }
            const uint32_t max_kg = (cfg.k + cfg.l - 1u) / cfg.l;
            /*
             * Narrow Q = 16 domain: max_kg <= 15 and l + 1 <= 15 (l <= 14, K <= 210):
             *   - h in {1, 2}: F = F_8 (symbol_bytes = 1, ring_param = 0)
             *   - h in {3, 4}: F = F_16 (symbol_bytes = 2, ring_param = 0x20)
             * Wide Q = 256 domain (h in {1, 2}, m = 2 >= h, within K + l + h <= 256):
             *   - F = F_16 (symbol_bytes = 2, ring_param = 0x20)
             */
            const bool fits_q16       = (max_kg <= 15u && cfg.l <= 14u);
            const bool fits_q256_wide = (cfg.r <= 2u && max_kg <= 255u && cfg.l <= 254u);
            if (!fits_q16 && !fits_q256_wide) {
                return LYNX_INVALID_GEOMETRY;
            }
            if (lay == LYNX_LAYOUT_AUTO) lay = LYNX_LAYOUT_LINEAR;
            if (lay != LYNX_LAYOUT_LINEAR && lay != LYNX_LAYOUT_CIRCULAR_INTERLEAVED) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_UNSUPPORTED;
            }
            if (lay == LYNX_LAYOUT_CIRCULAR_INTERLEAVED && (cfg.k % cfg.l) != 0u) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_GEOMETRY;
            }
            if (cfg.layout_parameter != 0u) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            }
            const bool gf8 = (cfg.r <= 2u && fits_q16);
            out.family          = LYNX_CODE_LRC;
            out.profile         = LYNX_PROFILE_LRC_MR_SUMRANK;
            out.layout          = lay;
            out.alpha           = 1u;
            out.symbol_bytes    = gf8 ? 1u : 2u;
            out.distance        = cfg.r + 2u;
            out.caps            = LYNX_CAP_MR | LYNX_CAP_BDD | LYNX_CAP_AUTH_PMDS | LYNX_CAP_LEAVES;
            out.min_shard_bytes = 64u;
            out.shard_multiple  = 64u;
            out.plan_bytes      = 4096u;
            out.field_tag       = 0x0000011Du;
            out.ring_param      = gf8 ? 0u : 0x00000020u;
            out.generator_tag   = gf8 ? 0x00980002u
                                      : (fits_q16 ? 0x00980104u : 0x00020104u);
            out.group_tag       = balanced_partition_crc32c(cfg.k, cfg.l);
            break;
        }
        case LYNX_PROFILE_LRC_MR2_GF8: {
            if (cfg.l != 2u || cfg.r == 0u || cfg.r > 3u || cfg.k < 2u || cfg.k > 20u) {
                return LYNX_INVALID_GEOMETRY;
            }
            if (lay == LYNX_LAYOUT_AUTO) lay = LYNX_LAYOUT_LINEAR;
            if (lay != LYNX_LAYOUT_LINEAR && lay != LYNX_LAYOUT_CIRCULAR_INTERLEAVED) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_UNSUPPORTED;
            }
            if (lay == LYNX_LAYOUT_CIRCULAR_INTERLEAVED && (cfg.k % 2u) != 0u) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_GEOMETRY;
            }
            if (cfg.layout_parameter != 0u) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            }
            out.family          = LYNX_CODE_LRC;
            out.profile         = LYNX_PROFILE_LRC_MR2_GF8;
            out.layout          = lay;
            out.alpha           = 1u;
            out.symbol_bytes    = 1u;
            out.distance        = cfg.r + 2u;
            out.caps            = LYNX_CAP_MR | LYNX_CAP_BDD | LYNX_CAP_AUTH_PMDS | LYNX_CAP_LEAVES;
            out.min_shard_bytes = 64u;
            out.shard_multiple  = 64u;
            out.plan_bytes      = 4096u;
            out.field_tag       = 0x0000011Du;
            out.ring_param      = 0u;
            out.generator_tag   = 0x03112023u;
            out.group_tag       = balanced_partition_crc32c(cfg.k, cfg.l);
            break;
        }
        case LYNX_PROFILE_LRC_MR3_GF8: {
            if (cfg.l != 3u || cfg.r == 0u || cfg.r > 3u || cfg.k < 3u || cfg.k > 21u) {
                return LYNX_INVALID_GEOMETRY;
            }
            if (lay == LYNX_LAYOUT_AUTO) lay = LYNX_LAYOUT_LINEAR;
            if (lay != LYNX_LAYOUT_LINEAR && lay != LYNX_LAYOUT_CIRCULAR_INTERLEAVED) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_UNSUPPORTED;
            }
            if (lay == LYNX_LAYOUT_CIRCULAR_INTERLEAVED && (cfg.k % 3u) != 0u) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_GEOMETRY;
            }
            if (cfg.layout_parameter != 0u) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            }
            out.family          = LYNX_CODE_LRC;
            out.profile         = LYNX_PROFILE_LRC_MR3_GF8;
            out.layout          = lay;
            out.alpha           = 1u;
            out.symbol_bytes    = 1u;
            out.distance        = cfg.r + 2u;
            out.caps            = LYNX_CAP_MR | LYNX_CAP_BDD | LYNX_CAP_AUTH_PMDS | LYNX_CAP_LEAVES;
            out.min_shard_bytes = 64u;
            out.shard_multiple  = 64u;
            out.plan_bytes      = 4096u;
            out.field_tag       = 0x0000011Du;
            out.ring_param      = 0u;
            out.generator_tag   = 0x03122133u;
            out.group_tag       = balanced_partition_crc32c(cfg.k, cfg.l);
            break;
        }
        default:
            return LYNX_UNSUPPORTED;
    }

    if (cfg.shard_bytes != 0u) {
        if (cfg.shard_bytes < out.min_shard_bytes ||
            (cfg.shard_bytes % out.shard_multiple) != 0u) {
            return LYNX_INVALID_SIZE;
        }
    }
    return LYNX_SUCCESS;
}

void pack_wire_raw(const lynx_wire_header_t& h, lynx_wire_t& out) noexcept {
    std::memcpy(out.bytes + LYNX_WIRE_OFF_MAGIC, h.magic, LYNX_WIRE_MAGIC_BYTES);
    put_le16(out.bytes + LYNX_WIRE_OFF_WIRE_VERSION,     h.wire_version);
    put_le16(out.bytes + LYNX_WIRE_OFF_FAMILY,           h.family);
    put_le16(out.bytes + LYNX_WIRE_OFF_PROFILE,          h.profile);
    put_le16(out.bytes + LYNX_WIRE_OFF_LAYOUT,           h.layout);
    put_le32(out.bytes + LYNX_WIRE_OFF_LAYOUT_PARAMETER, h.layout_parameter);
    put_le32(out.bytes + LYNX_WIRE_OFF_K,                h.k);
    put_le32(out.bytes + LYNX_WIRE_OFF_R,                h.r);
    put_le32(out.bytes + LYNX_WIRE_OFF_L,                h.l);
    put_le32(out.bytes + LYNX_WIRE_OFF_ALPHA,            h.alpha);
    put_le64(out.bytes + LYNX_WIRE_OFF_SHARD_BYTES,      h.shard_bytes);
    put_le32(out.bytes + LYNX_WIRE_OFF_FIELD_TAG,        h.field_tag);
    put_le32(out.bytes + LYNX_WIRE_OFF_RING_PARAM,       h.ring_param);
    put_le32(out.bytes + LYNX_WIRE_OFF_GENERATOR_TAG,    h.generator_tag);
    put_le32(out.bytes + LYNX_WIRE_OFF_GROUP_TAG,        h.group_tag);
    put_le32(out.bytes + LYNX_WIRE_OFF_RESERVED0,        h.reserved0);
    put_le32(out.bytes + LYNX_WIRE_OFF_RESERVED1,        h.reserved1);
}

void unpack_wire_raw(const lynx_wire_t& w, lynx_wire_header_t& out) noexcept {
    std::memcpy(out.magic, w.bytes + LYNX_WIRE_OFF_MAGIC, LYNX_WIRE_MAGIC_BYTES);
    out.wire_version     = get_le16(w.bytes + LYNX_WIRE_OFF_WIRE_VERSION);
    out.family           = get_le16(w.bytes + LYNX_WIRE_OFF_FAMILY);
    out.profile          = get_le16(w.bytes + LYNX_WIRE_OFF_PROFILE);
    out.layout           = get_le16(w.bytes + LYNX_WIRE_OFF_LAYOUT);
    out.layout_parameter = get_le32(w.bytes + LYNX_WIRE_OFF_LAYOUT_PARAMETER);
    out.k                = get_le32(w.bytes + LYNX_WIRE_OFF_K);
    out.r                = get_le32(w.bytes + LYNX_WIRE_OFF_R);
    out.l                = get_le32(w.bytes + LYNX_WIRE_OFF_L);
    out.alpha            = get_le32(w.bytes + LYNX_WIRE_OFF_ALPHA);
    out.shard_bytes      = get_le64(w.bytes + LYNX_WIRE_OFF_SHARD_BYTES);
    out.field_tag        = get_le32(w.bytes + LYNX_WIRE_OFF_FIELD_TAG);
    out.ring_param       = get_le32(w.bytes + LYNX_WIRE_OFF_RING_PARAM);
    out.generator_tag    = get_le32(w.bytes + LYNX_WIRE_OFF_GENERATOR_TAG);
    out.group_tag        = get_le32(w.bytes + LYNX_WIRE_OFF_GROUP_TAG);
    out.reserved0        = get_le32(w.bytes + LYNX_WIRE_OFF_RESERVED0);
    out.reserved1        = get_le32(w.bytes + LYNX_WIRE_OFF_RESERVED1);
}

LynxResult validate_wire_header(const lynx_wire_header_t& h, ResolvedProfileSpec& out_spec) noexcept {
    if (std::memcmp(h.magic, LYNX_WIRE_MAGIC, LYNX_WIRE_MAGIC_BYTES) != 0 ||
        h.wire_version != LYNX_WIRE_VERSION ||
        h.reserved0 != 0u || h.reserved1 != 0u) {
        return LYNX_WIRE_MISMATCH;
    }
    lynx_config_t cfg{};
    cfg.profile          = h.profile;
    cfg.layout           = h.layout;
    cfg.layout_parameter = h.layout_parameter;
    cfg.k                = h.k;
    cfg.r                = h.r;
    cfg.l                = h.l;
    cfg.shard_bytes      = h.shard_bytes;

    const LynxResult rc = resolve_profile(cfg, true, out_spec);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    if (h.family != out_spec.family || h.alpha != out_spec.alpha ||
        h.field_tag != out_spec.field_tag ||
        h.ring_param != out_spec.ring_param ||
        h.generator_tag != out_spec.generator_tag ||
        h.group_tag != out_spec.group_tag) {
        return LYNX_WIRE_MISMATCH;
    }
    return LYNX_SUCCESS;
}

struct ProfileCandidates {
    lynx_profile_t ids[2];
    size_t count;
};

ProfileCandidates profile_candidates(const lynx_config_t& cfg, uint32_t workload) noexcept {
    if (cfg.profile != LYNX_PROFILE_AUTO) return {{cfg.profile}, 1};
    const bool prefer_mutable = workload == LYNX_MUTABLE;
    if (cfg.l) {
        if (cfg.l == 2u) {
            return (cfg.r == 3u || prefer_mutable)
                ? ProfileCandidates{{LYNX_PROFILE_LRC_MR2_GF8, LYNX_PROFILE_LRC_MR_SUMRANK}, 2}
                : ProfileCandidates{{LYNX_PROFILE_LRC_MR_SUMRANK, LYNX_PROFILE_LRC_MR2_GF8}, 2};
        }
        if (cfg.l == 3u) {
            return (cfg.r == 3u || prefer_mutable)
                ? ProfileCandidates{{LYNX_PROFILE_LRC_MR3_GF8, LYNX_PROFILE_LRC_MR_SUMRANK}, 2}
                : ProfileCandidates{{LYNX_PROFILE_LRC_MR_SUMRANK, LYNX_PROFILE_LRC_MR3_GF8}, 2};
        }
        return ProfileCandidates{{LYNX_PROFILE_LRC_MR_SUMRANK}, 1};
    }
    if (cfg.k == 64 && cfg.r == 16) return {{LYNX_PROFILE_TRANSPOSE_FLAT_T16}, 1};
    if (cfg.r == 4) return {{LYNX_PROFILE_CLAY_SHARED16}, 1};
    if (cfg.r == 6) {
        return prefer_mutable
            ? ProfileCandidates{{LYNX_PROFILE_FLAT64_R6, LYNX_PROFILE_SHARED16_R6}, 2}
            : ProfileCandidates{{LYNX_PROFILE_SHARED16_R6, LYNX_PROFILE_FLAT64_R6}, 2};
    }
    return {};
}

} // namespace

void sha256_bytes(const void* data, std::size_t len, uint8_t out[LYNX_HASH_BYTES]) noexcept {
    (void)integrity::sha256_oneshot(data, len, out);
}

LynxResult wire_pack_checked(
    const lynx_wire_header_t* hdr,
    lynx_wire_t*   out_wire) noexcept {
    if (hdr == nullptr || out_wire == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    ResolvedProfileSpec spec{};
    const LynxResult rc = validate_wire_header(*hdr, spec);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    lynx_wire_t tmp{};
    pack_wire_raw(*hdr, tmp);
    *out_wire = tmp;
    return LYNX_SUCCESS;
}

LynxResult wire_unpack_checked(
    const lynx_wire_t* wire,
    lynx_wire_header_t*           out_hdr) noexcept {
    if (wire == nullptr || out_hdr == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    lynx_wire_header_t tmp{};
    unpack_wire_raw(*wire, tmp);
    ResolvedProfileSpec spec{};
    const LynxResult rc = validate_wire_header(tmp, spec);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    *out_hdr = tmp;
    return LYNX_SUCCESS;
}

LynxResult describe_config_or_wire(
    const lynx_config_t*          cfg,
    const lynx_wire_t* wire,
    lynx_isa_t                    isa,
    lynx_info_t*                  out_info) noexcept {
    if (((cfg == nullptr) == (wire == nullptr)) || out_info == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }

    lynx_isa_t resolved_isa = LYNX_ISA_SCALAR;
    if (isa == LYNX_ISA_AUTO) {
        resolved_isa = detect_host_isa();
    } else if (isa <= kLynxIsaLast) {
        if (!isa_is_supported(isa)) {
            return LYNX_PLATFORM_UNSUPPORTED;
        }
        resolved_isa = isa;
    } else {
        return LYNX_INVALID_ARGUMENT;
    }

    ResolvedProfileSpec spec{};
    uint64_t shard_bytes = 0u;

    if (wire != nullptr) {
        lynx_wire_header_t hdr{};
        unpack_wire_raw(*wire, hdr);
        const LynxResult vrc = validate_wire_header(hdr, spec);
        if (vrc != LYNX_SUCCESS) {
            return vrc;
        }
        shard_bytes = hdr.shard_bytes;
    } else {
        lynx_config_t selected{};
        if (cfg->profile == LYNX_PROFILE_AUTO) {
            const LynxResult pick = recommend_profile_impl(cfg, nullptr, &selected);
            if (pick != LYNX_SUCCESS) return pick;
            cfg = &selected;
        }
        const LynxResult rc = resolve_profile(*cfg, false, spec);
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
        shard_bytes = cfg->shard_bytes;
    }

    if (spec.plan_bytes > static_cast<uint64_t>(SIZE_MAX)) {
        return LYNX_OVERFLOW;
    }

    lynx_wire_header_t wire_hdr{};
    std::memcpy(wire_hdr.magic, LYNX_WIRE_MAGIC, LYNX_WIRE_MAGIC_BYTES);
    wire_hdr.wire_version     = static_cast<uint16_t>(LYNX_WIRE_VERSION);
    wire_hdr.family           = static_cast<uint16_t>(spec.family);
    wire_hdr.profile          = static_cast<uint16_t>(spec.profile);
    wire_hdr.layout           = static_cast<uint16_t>(spec.layout);
    wire_hdr.layout_parameter = spec.layout_parameter;
    wire_hdr.k                = spec.k;
    wire_hdr.r                = spec.r;
    wire_hdr.l                = spec.l;
    wire_hdr.alpha            = spec.alpha;
    wire_hdr.shard_bytes      = shard_bytes;
    wire_hdr.field_tag        = spec.field_tag;
    wire_hdr.ring_param       = spec.ring_param;
    wire_hdr.generator_tag    = spec.generator_tag;
    wire_hdr.group_tag        = spec.group_tag;
    wire_hdr.reserved0        = 0u;
    wire_hdr.reserved1        = 0u;

    lynx_info_t tmp{};
    tmp.n               = spec.k + spec.r + spec.l;
    tmp.alpha           = spec.alpha;
    tmp.symbol_bytes    = spec.symbol_bytes;
    tmp.distance        = spec.distance;
    tmp.isa             = resolved_isa;
    tmp.caps            = spec.caps;
    if (shard_bytes == 0u) {
        tmp.subpacket_bytes = 0u;
    } else if (spec.profile == LYNX_PROFILE_FLAT64_R6) {
        uint64_t l6 = 0u, l4 = 0u;
        lynx_clay_r6::clay_r6_split_flat64_sizes(shard_bytes, &l6, &l4);
        uint64_t ga = l6, gb = l4;
        while (gb != 0u) {
            const uint64_t t = ga % gb;
            ga = gb;
            gb = t;
        }
        tmp.subpacket_bytes = ga;
    } else {
        tmp.subpacket_bytes = shard_bytes / spec.alpha;
    }
    tmp.min_shard_bytes = spec.min_shard_bytes;
    tmp.shard_multiple  = spec.shard_multiple;
    tmp.plan_bytes      = spec.plan_bytes;
    tmp.profile = spec.profile;
    if (shard_bytes != 0u) {
        pack_wire_raw(wire_hdr, tmp.wire);
        sha256_bytes(tmp.wire.bytes, LYNX_WIRE_DESCRIPTOR_BYTES, tmp.wire_hash.bytes);
    }

    *out_info = tmp;
    return LYNX_SUCCESS;
}

LynxResult recommend_profile_impl(
    const lynx_config_t*   requested,
    const lynx_workload_t* workload,
    lynx_config_t*         out_cfg) noexcept {
    if (requested == nullptr || out_cfg == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (workload != nullptr && workload->workload > LYNX_ARCHIVE) return LYNX_INVALID_ARGUMENT;
    if (requested->k == 0u ||
        static_cast<uint64_t>(requested->k) + requested->r + requested->l > LYNX_MAX_NODES) {
        return LYNX_INVALID_GEOMETRY;
    }
    /* Reject globally invalid AUTO-layout parameter up front for order-independent errors. */
    if (requested->layout == LYNX_LAYOUT_AUTO && requested->layout_parameter != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }

    const uint64_t req_caps      = (workload != nullptr) ? workload->require_caps : 0u;
    const uint32_t min_dist      = (workload != nullptr) ? workload->min_distance : 0u;
    const uint32_t workload_kind = (workload != nullptr) ? workload->workload : 0u;
    const auto candidates = profile_candidates(*requested, workload_kind);
    if (!candidates.count) return LYNX_INVALID_GEOMETRY;

    bool       saw_size_mismatch       = false;
    bool       saw_cap_unsupported     = false;
    bool       saw_layout_compat_arg   = false;
    bool       saw_layout_compat_geom  = false;
    bool       saw_unsupported         = false;
    LynxResult first_err               = LYNX_UNSUPPORTED;
    bool       has_first_err           = false;

    for (std::size_t i = 0u; i < candidates.count; ++i) {
        lynx_config_t cand = *requested;
        cand.profile       = candidates.ids[i];
        ResolvedProfileSpec spec{};
        const LynxResult rc = resolve_profile(cand, false, spec);
        if (rc == LYNX_SUCCESS) {
            if ((spec.caps & req_caps) == req_caps && spec.distance >= min_dist) {
                lynx_config_t tmp{};
                tmp.profile          = spec.profile;
                tmp.layout           = spec.layout;
                tmp.layout_parameter = spec.layout_parameter;
                tmp.k                = spec.k;
                tmp.r                = spec.r;
                tmp.l                = spec.l;
                tmp.shard_bytes      = cand.shard_bytes;
                *out_cfg = tmp;
                return LYNX_SUCCESS;
            }
            saw_cap_unsupported = true;
            continue;
        }

        if (rc == LYNX_INVALID_SIZE) {
            lynx_config_t probe = cand;
            probe.shard_bytes   = 0u;
            ResolvedProfileSpec probe_spec{};
            if (resolve_profile(probe, false, probe_spec) == LYNX_SUCCESS &&
                (probe_spec.caps & req_caps) == req_caps &&
                probe_spec.distance >= min_dist) {
                saw_size_mismatch = true;
            } else {
                saw_cap_unsupported = true;
            }
        } else if (rc == LYNX_UNSUPPORTED) {
            saw_unsupported = true;
        } else if (rc == LYNX_INVALID_ARGUMENT) {
            saw_layout_compat_arg = true;
            if (!has_first_err) {
                first_err     = rc;
                has_first_err = true;
            }
        } else if (rc == LYNX_INVALID_GEOMETRY) {
            if (cand.layout_parameter != 0u) {
                lynx_config_t probe    = cand;
                probe.layout_parameter = 0u;
                probe.shard_bytes      = 0u;
                ResolvedProfileSpec probe_spec{};
                if (resolve_profile(probe, false, probe_spec) == LYNX_SUCCESS) {
                    saw_layout_compat_geom = true;
                }
            }
            if (!has_first_err) {
                first_err     = rc;
                has_first_err = true;
            }
        } else if (!has_first_err) {
            first_err     = rc;
            has_first_err = true;
        }
    }

    if (candidates.count == 1u && has_first_err) {
        return first_err;
    }
    if (saw_size_mismatch) {
        return LYNX_INVALID_SIZE;
    }
    if (saw_cap_unsupported) {
        return LYNX_UNSUPPORTED;
    }
    if (saw_layout_compat_arg) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (saw_layout_compat_geom) {
        return LYNX_INVALID_GEOMETRY;
    }
    if (saw_unsupported) {
        return LYNX_UNSUPPORTED;
    }
    return has_first_err ? first_err : LYNX_UNSUPPORTED;
}

} // namespace lynx_internal

extern "C" {

LYNX_API LynxResult LYNX_CALL lynx_wire_pack(
    const lynx_wire_header_t* hdr,
    lynx_wire_t*   out_wire) {
    return lynx_internal::wire_pack_checked(hdr, out_wire);
}

LYNX_API LynxResult LYNX_CALL lynx_wire_unpack(
    const lynx_wire_t* wire,
    lynx_wire_header_t*           out_hdr) {
    return lynx_internal::wire_unpack_checked(wire, out_hdr);
}

LYNX_API LynxResult LYNX_CALL lynx_inspect_wire(
    const lynx_wire_t* wire, lynx_isa_t isa, lynx_info_t* out) {
    return lynx_internal::describe_config_or_wire(nullptr, wire, isa, out);
}

LYNX_API LynxResult LYNX_CALL lynx_recommend_profile(
    const lynx_config_t*   requested,
    const lynx_workload_t* workload,
    lynx_config_t*         out_cfg) {
    return lynx_internal::recommend_profile_impl(requested, workload, out_cfg);
}

LYNX_API LynxResult LYNX_CALL lynx_describe(
    const lynx_config_t* cfg, lynx_isa_t isa, lynx_info_t* out) {
    return lynx_internal::describe_config_or_wire(cfg, nullptr, isa, out);
}

LYNX_API LynxResult LYNX_CALL lynx_round_shard_bytes(
    const lynx_config_t* cfg, uint64_t requested, uint64_t* out) {
    if (cfg == nullptr || out == nullptr) return LYNX_INVALID_ARGUMENT;
    // AUTO can bind a smaller shard on its second candidate (e.g. 4608
    // bytes on Flat64). Never round an already bindable size upward.
    lynx_config_t probe = *cfg;
    probe.shard_bytes = 0;
    lynx_info_t info{};
    const auto rc = lynx_describe(&probe, LYNX_ISA_SCALAR, &info);
    if (rc != LYNX_SUCCESS) return rc;
    const auto candidates = lynx_internal::profile_candidates(probe, 0);
    uint64_t best = UINT64_MAX;
    for (size_t i = 0; i < candidates.count; ++i) {
        probe.profile = candidates.ids[i];
        if (lynx_describe(&probe, LYNX_ISA_SCALAR, &info) != LYNX_SUCCESS) continue;
        uint64_t value = requested < info.min_shard_bytes ? info.min_shard_bytes : requested;
        const uint64_t remainder = value % info.shard_multiple;
        if (remainder) {
            const uint64_t delta = info.shard_multiple - remainder;
            if (value > UINT64_MAX - delta) continue;
            value += delta;
        }
        if (value > static_cast<uint64_t>(SIZE_MAX)) continue;
        if (value < best) best = value;
    }
    if (best == UINT64_MAX) return LYNX_OVERFLOW;
    *out = best;
    return LYNX_SUCCESS;
}

} // extern "C"
