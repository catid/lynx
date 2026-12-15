/*
 * lynx_wire.cpp — Canonical Little-Endian 64-Byte Wire Descriptor Packing,
 * Self-Contained FIPS 180-4 SHA-256, Castagnoli CRC32C Partition Tagging,
 * and Frozen 13-Profile Registry Discovery.
 *
 * Canonical 64-Byte Persistent Wire Construction Tags (offsets 0x28..0x37):
 *   0x28 field_tag     : Base finite-field polynomial (0x0000011D for all v1.0 profiles)
 *   0x2C ring_param    : 0 for F_8 non-ring profiles; 0x00000020 for F_16 tower (300);
 *                        m = 15 for GROUPED_DFT (201/202); p in {255, 257, 4369} for
 *                        F2_EXP5 (211..213); a = 16 for Flat T16 (230); 4 for SHIFT4 (309)
 *   0x30 generator_tag : c = 0x02 (Clay 100); c = 0x07 (SHARED16 101);
 *                        (eta_8 << 16) | gamma_8 = 0x00980002 (201/202 & 300 F_8 Q=16);
 *                        (eta_16 << 16) | gamma_16 = 0x00980104 (300 F_16 Q=16);
 *                        (gamma_8 << 16) | gamma_16 = 0x00020104 (300 F_16 Q=256 wide);
 *                        0x0002 / 0xA40F / 0x63F3 (211/212/213); 0x00060002 (230);
 *                        1 (301 Cauchy); 305 / 308 / 309 (certified recipes)
 *   0x34 group_tag     : Mother K_0 = R * (t - 1) for Clay (100 & 101);
 *                        Castagnoli CRC32C (poly 0x82F63B78, init/xorout 0xFFFFFFFF)
 *                        over the little-endian uint32_t balanced partition sizes:
 *                          - LRC (300/301/305/308/309): l sizes partitioning K data nodes
 *                          - GROUPED_DFT (201/202):     g sizes partitioning K + R nodes
 *                          - Flat T16 (230):            16 sizes partitioning 80 nodes
 *                          - F2_EXP5 (211..213):        1 size [K + R]
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "core/lynx_internal.hpp"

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

void put_be32(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    dst[3] = static_cast<uint8_t>(v & 0xFFu);
}

uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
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

struct Sha256State {
    uint32_t h[8];
    uint8_t  buf[64];
    uint64_t total_bytes;
};

void sha256_init(Sha256State& s) noexcept {
    s.h[0] = 0x6a09e667u; s.h[1] = 0xbb67ae85u;
    s.h[2] = 0x3c6ef372u; s.h[3] = 0xa54ff53au;
    s.h[4] = 0x510e527fu; s.h[5] = 0x9b05688cu;
    s.h[6] = 0x1f83d9abu; s.h[7] = 0x5be0cd19u;
    s.total_bytes = 0u;
}

void sha256_block(Sha256State& s, const uint8_t blk[64]) noexcept {
    static constexpr uint32_t k[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t w[64];
    for (std::size_t i = 0u; i < 16u; ++i) {
        w[i] = (static_cast<uint32_t>(blk[i * 4u]) << 24u) |
               (static_cast<uint32_t>(blk[i * 4u + 1u]) << 16u) |
               (static_cast<uint32_t>(blk[i * 4u + 2u]) << 8u) |
               static_cast<uint32_t>(blk[i * 4u + 3u]);
    }
    for (std::size_t i = 16u; i < 64u; ++i) {
        const uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        const uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = s.h[0], b = s.h[1], c = s.h[2], d = s.h[3];
    uint32_t e = s.h[4], f = s.h[5], g = s.h[6], h = s.h[7];
    for (std::size_t i = 0u; i < 64u; ++i) {
        const uint32_t S1  = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        const uint32_t ch  = (e & f) ^ ((~e) & g);
        const uint32_t t1  = h + S1 + ch + k[i] + w[i];
        const uint32_t S0  = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2  = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    s.h[0] += a; s.h[1] += b; s.h[2] += c; s.h[3] += d;
    s.h[4] += e; s.h[5] += f; s.h[6] += g; s.h[7] += h;
}

void sha256_update(Sha256State& s, const void* data, std::size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    std::size_t buf_len = static_cast<std::size_t>(s.total_bytes & 63u);
    s.total_bytes += static_cast<uint64_t>(len);
    while (len > 0u) {
        std::size_t take = 64u - buf_len;
        if (take > len) {
            take = len;
        }
        std::memcpy(s.buf + buf_len, p, take);
        buf_len += take;
        p += take;
        len -= take;
        if (buf_len == 64u) {
            sha256_block(s, s.buf);
            buf_len = 0u;
        }
    }
}

void sha256_final(Sha256State& s, uint8_t out[LYNX_HASH_BYTES]) noexcept {
    const uint64_t bits = s.total_bytes * 8u;
    const uint8_t pad = 0x80u;
    sha256_update(s, &pad, 1u);
    const uint8_t zero = 0u;
    while ((s.total_bytes & 63u) != 56u) {
        sha256_update(s, &zero, 1u);
    }
    uint8_t len_be[8];
    put_be32(len_be, static_cast<uint32_t>(bits >> 32u));
    put_be32(len_be + 4, static_cast<uint32_t>(bits & 0xFFFFFFFFu));
    sha256_update(s, len_be, 8u);
    for (std::size_t i = 0u; i < 8u; ++i) {
        put_be32(out + i * 4u, s.h[i]);
    }
}

bool is_creation_selector(LynxProfile p) noexcept {
    return p == LYNX_PROFILE_AUTO ||
           p == LYNX_CYCLIC_GROUPED_DFT ||
           p == LYNX_CYCLIC_F2_EXP5;
}

bool is_reserved_tier_b_profile(LynxProfile p) noexcept {
    switch (p) {
        case LYNX_PROFILE_CLAY_DATA_ONLY:
        case LYNX_PROFILE_CLAY_SHARED9:
        case LYNX_PROFILE_CLAY_FOLDED16:
        case LYNX_PROFILE_XOR8_G4:
        case LYNX_PROFILE_XOR8_G5:
        case LYNX_PROFILE_PIGGYBACK4:
        case LYNX_PROFILE_BINARY4096:
        case LYNX_PROFILE_BINARY5000:
        case LYNX_PROFILE_O17:
        case LYNX_PROFILE_MUTABLE19:
        case LYNX_PROFILE_BINARY_O17:
        case LYNX_PROFILE_MONO_SHIFT:
        case LYNX_PROFILE_TRANSPOSE_RACK_T8:
        case LYNX_PROFILE_PERM_ARRAY_A16:
        case LYNX_PROFILE_MR_TOWER32:
        case LYNX_PROFILE_MR_NORMALIZED:
        case LYNX_PROFILE_MR_MIXED:
        case LYNX_PROFILE_LRC_VECTOR_HITCHHIKER:
        case LYNX_PROFILE_LRC_CAUCHY_GF16_TWISTED:
        case LYNX_PROFILE_LRC_1BYTE_H2_HALF_SHIFT:
        case LYNX_PROFILE_HYBRID_RACK:
        case LYNX_PROFILE_RACK_8X10:
            return true;
        default:
            return false;
    }
}

bool is_reserved_tier_b_layout(LynxLayout l) noexcept {
    return l == LYNX_LAYOUT_TILED_CUBE ||
           l == LYNX_LAYOUT_WIDE_EQUALITY ||
           l == LYNX_LAYOUT_G2_XOR;
}

uint32_t ipow_u32_checked(uint32_t base, uint32_t exp, uint32_t cap) noexcept {
    uint64_t acc = 1u;
    for (uint32_t i = 0u; i < exp; ++i) {
        acc *= base;
        if (acc > cap) {
            return 0u;
        }
    }
    return static_cast<uint32_t>(acc);
}

/*
 * Qualified domain for odd-Abelian grouped cyclic-shift DFT over GF(2^8):
 *   - l == 0, m = 15 <= R (repair schedule evaluates check rows 0..14)
 *   - All R parities reside in group g - 1 (last balanced group size floor(n/g) >= R)
 *   - Coset assignment assigns 2 disjoint 15-element cosets per group (<= 30 nodes/group)
 *   - Evaluation points lie in GF(2^8)^x (n <= 30*g <= 120 < 255)
 */
bool cyclic_dft_geometry_valid(uint32_t k, uint32_t r, uint32_t l, uint32_t g) noexcept {
    if (l != 0u || r < 15u || g < 2u) {
        return false;
    }
    const uint64_t n64 = static_cast<uint64_t>(k) + static_cast<uint64_t>(r);
    if (n64 > 255u || n64 > LYNX_MAX_NODES) {
        return false;
    }
    const uint32_t n = static_cast<uint32_t>(n64);
    const uint32_t min_group = n / g;
    const uint32_t max_group = (n + g - 1u) / g;
    return min_group >= r && max_group <= 30u;
}

LynxCode family_for_active_profile(LynxProfile p) noexcept {
    switch (p) {
        case LYNX_PROFILE_CLAY_STANDARD:
        case LYNX_CLAY_SHARED16:
            return LYNX_CODE_CLAY;
        case LYNX_CYCLIC_GROUPED_DFT:
        case LYNX_PROFILE_CYCLIC_DFT_G3:
        case LYNX_PROFILE_CYCLIC_DFT_G4:
        case LYNX_CYCLIC_F2_EXP5:
        case LYNX_PROFILE_CYCLIC_F2_255:
        case LYNX_PROFILE_CYCLIC_F2_257:
        case LYNX_PROFILE_CYCLIC_F2_4369:
        case LYNX_PROFILE_TRANSPOSE_FLAT_T16:
            return LYNX_CODE_WIDE;
        case LYNX_LRC_MR_SUMRANK:
        case LYNX_LRC_CAUCHY_OPT_DIST:
        case LYNX_PROFILE_LRC_1BYTE_H3_CERTIFIED:
        case LYNX_PROFILE_LRC_1BYTE_H4_ORBIT:
        case LYNX_PROFILE_LRC_1BYTE_H4_SHIFT4:
            return LYNX_CODE_LRC;
        default:
            return 0u;
    }
}

struct ResolvedProfileSpec {
    LynxCode    family;
    LynxProfile profile;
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
    if (cfg.family == LYNX_CODE_RACK) {
        return LYNX_UNSUPPORTED;
    }
    if (cfg.family != 0u &&
        cfg.family != LYNX_CODE_CLAY &&
        cfg.family != LYNX_CODE_WIDE &&
        cfg.family != LYNX_CODE_LRC) {
        return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
    }
    if (is_reserved_tier_b_profile(cfg.profile) || is_reserved_tier_b_layout(cfg.layout)) {
        return LYNX_UNSUPPORTED;
    }
    if (from_wire && (is_creation_selector(cfg.profile) || cfg.layout == LYNX_LAYOUT_AUTO)) {
        return LYNX_WIRE_MISMATCH;
    }
    if (cfg.k == 0u || static_cast<uint64_t>(cfg.k) + cfg.r + cfg.l > LYNX_MAX_NODES) {
        return LYNX_INVALID_GEOMETRY;
    }
    if (from_wire && cfg.shard_bytes == 0u) {
        return LYNX_INVALID_GEOMETRY;
    }

    LynxCode    fam  = cfg.family;
    LynxProfile prof = cfg.profile;
    LynxLayout  lay  = cfg.layout;

    /* Resolve creation-only selectors when cfg is not from a stored wire descriptor. */
    if (!from_wire) {
        if (fam == 0u) {
            const LynxCode inferred = family_for_active_profile(prof);
            if (inferred != 0u) {
                fam = inferred;
            } else if (cfg.l > 0u) {
                fam = LYNX_CODE_LRC;
            } else if (cfg.r >= 2u && cfg.r <= 4u && cfg.k >= 2u && cfg.k <= 20u) {
                fam = LYNX_CODE_CLAY;
            } else {
                fam = LYNX_CODE_WIDE;
            }
        }
        if (prof == LYNX_PROFILE_AUTO) {
            if (fam == LYNX_CODE_CLAY) {
                prof = LYNX_PROFILE_CLAY_STANDARD;
            } else if (fam == LYNX_CODE_WIDE) {
                prof = (cfg.k == 64u && cfg.r == 16u && cfg.l == 0u)
                           ? LYNX_PROFILE_TRANSPOSE_FLAT_T16
                           : LYNX_CYCLIC_F2_EXP5;
            } else if (fam == LYNX_CODE_LRC) {
                prof = LYNX_LRC_MR_SUMRANK;
            }
        }
        if (prof == LYNX_CYCLIC_GROUPED_DFT) {
            if (fam != LYNX_CODE_WIDE) {
                return LYNX_INVALID_ARGUMENT;
            }
            if (cyclic_dft_geometry_valid(cfg.k, cfg.r, cfg.l, 3u)) {
                prof = LYNX_PROFILE_CYCLIC_DFT_G3;
            } else if (cyclic_dft_geometry_valid(cfg.k, cfg.r, cfg.l, 4u)) {
                prof = LYNX_PROFILE_CYCLIC_DFT_G4;
            } else {
                return LYNX_INVALID_GEOMETRY;
            }
        } else if (prof == LYNX_CYCLIC_F2_EXP5) {
            if (fam != LYNX_CODE_WIDE) {
                return LYNX_INVALID_ARGUMENT;
            }
            const uint32_t n = cfg.k + cfg.r;
            if (n <= 255u) {
                prof = LYNX_PROFILE_CYCLIC_F2_255;
            } else {
                prof = LYNX_PROFILE_CYCLIC_F2_257;
            }
        }
    }

    std::memset(&out, 0, sizeof(out));
    out.k                = cfg.k;
    out.r                = cfg.r;
    out.l                = cfg.l;
    out.layout_parameter = cfg.layout_parameter;

    switch (prof) {
        case LYNX_PROFILE_CLAY_STANDARD: {
            if (fam != LYNX_CODE_CLAY) return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            if (cfg.l != 0u || cfg.k < 2u || cfg.r < 2u || cfg.r > 4u) return LYNX_INVALID_GEOMETRY;
            const uint32_t t = (cfg.k + cfg.r + cfg.r - 1u) / cfg.r;
            const uint32_t alpha = ipow_u32_checked(cfg.r, t, 4096u);
            if (alpha == 0u) return LYNX_INVALID_GEOMETRY;

            /*
             * Qualified layout domains:
             *   - BALANCED (C4/C5) & HELPER_MINIMAX: quaternary q = 4 with t in {4, 5}
             *   - SECTOR_AWARE: quaternary q = 4 with t = 5 (16+4, alpha = 1024)
             *   - HOT_GROUP: layout_parameter < t (digit index swapped with MSB)
             *   - LINEAR: all valid geometries, layout_parameter == 0
             */
            const bool supports_c4_c5  = (cfg.r == 4u && (t == 4u || t == 5u));
            const bool supports_sector = (cfg.r == 4u && t == 5u);
            if (lay == LYNX_LAYOUT_AUTO) {
                if (cfg.layout_parameter != 0u) {
                    return LYNX_INVALID_ARGUMENT;
                }
                lay = supports_c4_c5 ? LYNX_LAYOUT_BALANCED : LYNX_LAYOUT_LINEAR;
            }
            if (lay == LYNX_LAYOUT_LINEAR) {
                if (cfg.layout_parameter != 0u) {
                    return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
                }
            } else if (lay == LYNX_LAYOUT_BALANCED || lay == LYNX_HELPER_MINIMAX) {
                if (!supports_c4_c5) {
                    return from_wire ? LYNX_WIRE_MISMATCH : LYNX_UNSUPPORTED;
                }
                if (cfg.layout_parameter != 0u) {
                    return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
                }
            } else if (lay == LYNX_LAYOUT_SECTOR_AWARE) {
                if (!supports_sector) {
                    return from_wire ? LYNX_WIRE_MISMATCH : LYNX_UNSUPPORTED;
                }
                if (cfg.layout_parameter != 0u) {
                    return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
                }
            } else if (lay == LYNX_LAYOUT_HOT_GROUP) {
                if (cfg.layout_parameter >= t) {
                    return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_GEOMETRY;
                }
            } else {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_UNSUPPORTED;
            }

            out.family          = LYNX_CODE_CLAY;
            out.profile         = LYNX_PROFILE_CLAY_STANDARD;
            out.layout          = lay;
            out.alpha           = alpha;
            out.symbol_bytes    = 1u;
            out.distance        = cfg.r + 1u;
            out.caps            = LYNX_CAP_MDS | LYNX_CAP_RANGE | LYNX_CAP_TILE | LYNX_CAP_DELTA |
                                  LYNX_CAP_WITNESS | LYNX_CAP_BDD | LYNX_CAP_SCRUB |
                                  LYNX_CAP_LEAVES | LYNX_CAP_FLEX;
            out.shard_multiple  = 64u * static_cast<uint64_t>(alpha);
            out.min_shard_bytes = out.shard_multiple;
            out.plan_bytes      = 4096u;
            out.field_tag       = 0x0000011Du;
            out.ring_param      = 0u;
            out.generator_tag   = 0x00000002u;
            out.group_tag       = cfg.r * (t - 1u);
            break;
        }
        case LYNX_CLAY_SHARED16: {
            if (fam != LYNX_CODE_CLAY) return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            if (cfg.l != 0u || cfg.r != 4u ||
                (cfg.k != 6u && cfg.k != 10u && cfg.k != 12u && cfg.k != 16u && cfg.k != 20u)) {
                return LYNX_INVALID_GEOMETRY;
            }
            if (lay == LYNX_LAYOUT_AUTO) lay = LYNX_SHARED_ROTATE;
            if (lay != LYNX_LAYOUT_LINEAR && lay != LYNX_SHARED_ROTATE) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_UNSUPPORTED;
            }
            if (cfg.layout_parameter != 0u) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            }
            const uint32_t t = (cfg.k + cfg.r + cfg.r - 1u) / cfg.r;
            out.family          = LYNX_CODE_CLAY;
            out.profile         = LYNX_CLAY_SHARED16;
            out.layout          = lay;
            out.alpha           = 16u;
            out.symbol_bytes    = 1u;
            out.distance        = 5u;
            out.caps            = LYNX_CAP_MDS | LYNX_CAP_RANGE | LYNX_CAP_TILE | LYNX_CAP_DELTA |
                                  LYNX_CAP_BDD | LYNX_CAP_SCRUB | LYNX_CAP_LEAVES;
            out.shard_multiple  = 1024u;
            out.min_shard_bytes = 1024u;
            out.plan_bytes      = 4096u;
            out.field_tag       = 0x0000011Du;
            out.ring_param      = 0u;
            out.generator_tag   = 0x00000007u; /* c = 0x07 Vandermonde recipe */
            out.group_tag       = cfg.r * (t - 1u); /* Mother K_0: 8, 12, 12, 16, 20 */
            break;
        }
        case LYNX_PROFILE_CYCLIC_DFT_G3:
        case LYNX_PROFILE_CYCLIC_DFT_G4: {
            if (fam != LYNX_CODE_WIDE) return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            const uint32_t g = (prof == LYNX_PROFILE_CYCLIC_DFT_G3) ? 3u : 4u;
            if (!cyclic_dft_geometry_valid(cfg.k, cfg.r, cfg.l, g)) {
                return LYNX_INVALID_GEOMETRY;
            }
            if (lay == LYNX_LAYOUT_AUTO) lay = LYNX_LAYOUT_GRAY_BUCKET;
            if (lay != LYNX_LAYOUT_LINEAR && lay != LYNX_LAYOUT_GRAY_BUCKET) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_UNSUPPORTED;
            }
            if (cfg.layout_parameter != 0u) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            }
            const uint32_t alpha = (g == 3u) ? 225u : 3375u;
            out.family          = LYNX_CODE_WIDE;
            out.profile         = prof;
            out.layout          = lay;
            out.alpha           = alpha;
            out.symbol_bytes    = 1u;
            out.distance        = cfg.r + 1u;
            /* Repair uses rows 0..14; redundant row-15 witness exists only for R >= 16. */
            out.caps            = LYNX_CAP_MDS | LYNX_CAP_RANGE | LYNX_CAP_TILE | LYNX_CAP_DELTA |
                                  ((cfg.r >= 16u) ? LYNX_CAP_WITNESS : 0u) |
                                  LYNX_CAP_BDD | LYNX_CAP_SCRUB | LYNX_CAP_LEAVES;
            out.shard_multiple  = 64u * static_cast<uint64_t>(alpha);
            out.min_shard_bytes = out.shard_multiple;
            out.plan_bytes      = 8192u;
            out.field_tag       = 0x0000011Du;
            out.ring_param      = 15u; /* Odd cyclic modulus m = 15 */
            out.generator_tag   = 0x00980002u; /* (eta_8 << 16) | gamma_8 */
            out.group_tag       = balanced_partition_crc32c(cfg.k + cfg.r, g);
            break;
        }
        case LYNX_PROFILE_CYCLIC_F2_255:
        case LYNX_PROFILE_CYCLIC_F2_257:
        case LYNX_PROFILE_CYCLIC_F2_4369: {
            if (fam != LYNX_CODE_WIDE) return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            if (cfg.l != 0u || cfg.r < 1u) return LYNX_INVALID_GEOMETRY;
            const uint32_t max_n = (prof == LYNX_PROFILE_CYCLIC_F2_255) ? 255u : LYNX_MAX_NODES;
            if (cfg.k + cfg.r > max_n) return LYNX_INVALID_GEOMETRY;
            if (lay == LYNX_LAYOUT_AUTO) lay = LYNX_LAYOUT_LINEAR;
            if (lay != LYNX_LAYOUT_LINEAR) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_UNSUPPORTED;
            }
            if (cfg.layout_parameter != 0u) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            }
            const uint32_t alpha = (prof == LYNX_PROFILE_CYCLIC_F2_255) ? 128u :
                                   (prof == LYNX_PROFILE_CYCLIC_F2_257) ? 256u : 4096u;
            const uint32_t p_ring = (prof == LYNX_PROFILE_CYCLIC_F2_255) ? 255u :
                                    (prof == LYNX_PROFILE_CYCLIC_F2_257) ? 257u : 4369u;
            const uint32_t gen_tag = (prof == LYNX_PROFILE_CYCLIC_F2_255) ? 0x00000002u :
                                     (prof == LYNX_PROFILE_CYCLIC_F2_257) ? 0x0000A40Fu : 0x000063F3u;
            out.family          = LYNX_CODE_WIDE;
            out.profile         = prof;
            out.layout          = lay;
            out.alpha           = alpha;
            out.symbol_bytes    = 1u;
            out.distance        = cfg.r + 1u;
            out.caps            = LYNX_CAP_MDS | LYNX_CAP_TILE | LYNX_CAP_DELTA |
                                  LYNX_CAP_BDD | LYNX_CAP_SCRUB | LYNX_CAP_LEAVES |
                                  ((prof == LYNX_PROFILE_CYCLIC_F2_257) ? LYNX_CAP_RANGE : 0u);
            out.shard_multiple  = 64u * static_cast<uint64_t>(alpha);
            out.min_shard_bytes = out.shard_multiple;
            out.plan_bytes      = 8192u;
            out.field_tag       = 0x0000011Du;
            out.ring_param      = p_ring;
            out.generator_tag   = gen_tag;
            out.group_tag       = balanced_partition_crc32c(cfg.k + cfg.r, 1u);
            break;
        }
        case LYNX_PROFILE_TRANSPOSE_FLAT_T16: {
            if (fam != LYNX_CODE_WIDE) return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            if (cfg.l != 0u || cfg.k != 64u || cfg.r != 16u) return LYNX_INVALID_GEOMETRY;
            if (lay == LYNX_LAYOUT_AUTO) lay = LYNX_LAYOUT_LINEAR;
            if (lay != LYNX_LAYOUT_LINEAR) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_UNSUPPORTED;
            }
            if (cfg.layout_parameter != 0u) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            }
            out.family          = LYNX_CODE_WIDE;
            out.profile         = LYNX_PROFILE_TRANSPOSE_FLAT_T16;
            out.layout          = lay;
            out.alpha           = 16u;
            out.symbol_bytes    = 16u;
            out.distance        = 17u;
            /* General e = 8 BDD is unqualified on Flat T16. */
            out.caps            = LYNX_CAP_MDS | LYNX_CAP_RANGE | LYNX_CAP_TILE |
                                  LYNX_CAP_SCRUB | LYNX_CAP_LEAVES;
            out.min_shard_bytes = 256u;
            out.shard_multiple  = 1024u;
            out.plan_bytes      = 8192u;
            out.field_tag       = 0x0000011Du;
            out.ring_param      = 16u; /* Extension degree a = 16 over GF(2^8) */
            out.generator_tag   = 0x00060002u; /* (f16_const=0x06 << 16) | gamma_8=0x02 */
            out.group_tag       = balanced_partition_crc32c(80u, 16u);
            break;
        }
        case LYNX_LRC_MR_SUMRANK: {
            if (fam != LYNX_CODE_LRC) return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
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
            if (lay != LYNX_LAYOUT_LINEAR) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_UNSUPPORTED;
            }
            if (cfg.layout_parameter != 0u) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            }
            const bool gf8 = (cfg.r <= 2u && fits_q16);
            out.family          = LYNX_CODE_LRC;
            out.profile         = LYNX_LRC_MR_SUMRANK;
            out.layout          = lay;
            out.alpha           = 1u;
            out.symbol_bytes    = gf8 ? 1u : 2u;
            out.distance        = cfg.r + 2u;
            out.caps            = LYNX_CAP_MR | LYNX_CAP_RANGE | LYNX_CAP_TILE | LYNX_CAP_DELTA |
                                  LYNX_CAP_SAME_OFFSET | LYNX_CAP_BDD | LYNX_CAP_SCRUB |
                                  LYNX_CAP_AUTH_PMDS | LYNX_CAP_LEAVES;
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
        case LYNX_LRC_CAUCHY_OPT_DIST: {
            if (fam != LYNX_CODE_LRC) return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            if (cfg.l == 0u || cfg.r == 0u || cfg.r > 4u || cfg.k < cfg.l ||
                cfg.k + cfg.r + 1u > LYNX_MAX_NODES) {
                return LYNX_INVALID_GEOMETRY;
            }
            if (lay == LYNX_LAYOUT_AUTO) lay = LYNX_LAYOUT_LINEAR;
            if (lay != LYNX_LAYOUT_LINEAR) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_UNSUPPORTED;
            }
            if (cfg.layout_parameter != 0u) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            }
            out.family          = LYNX_CODE_LRC;
            out.profile         = LYNX_LRC_CAUCHY_OPT_DIST;
            out.layout          = lay;
            out.alpha           = 1u;
            out.symbol_bytes    = 1u;
            out.distance        = cfg.r + 2u;
            out.caps            = LYNX_CAP_RANGE | LYNX_CAP_TILE | LYNX_CAP_DELTA |
                                  LYNX_CAP_SAME_OFFSET | LYNX_CAP_BDD | LYNX_CAP_SCRUB |
                                  LYNX_CAP_LEAVES;
            out.min_shard_bytes = 64u;
            out.shard_multiple  = 64u;
            out.plan_bytes      = 4096u;
            out.field_tag       = 0x0000011Du;
            out.ring_param      = 0u;
            out.generator_tag   = 0x00000001u;
            out.group_tag       = balanced_partition_crc32c(cfg.k, cfg.l);
            break;
        }
        case LYNX_PROFILE_LRC_1BYTE_H3_CERTIFIED: {
            if (fam != LYNX_CODE_LRC) return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            const bool valid_geom =
                cfg.r == 3u &&
                ((cfg.k == 16u && cfg.l == 2u) ||
                 (cfg.k == 13u && cfg.l == 3u) ||
                 (cfg.k == 12u && cfg.l == 3u) ||
                 (cfg.k == 16u && cfg.l == 4u));
            if (!valid_geom) return LYNX_INVALID_GEOMETRY;
            if (lay == LYNX_LAYOUT_AUTO) lay = LYNX_LAYOUT_LINEAR;
            if (lay != LYNX_LAYOUT_LINEAR) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_UNSUPPORTED;
            }
            if (cfg.layout_parameter != 0u) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            }
            out.family          = LYNX_CODE_LRC;
            out.profile         = LYNX_PROFILE_LRC_1BYTE_H3_CERTIFIED;
            out.layout          = lay;
            out.alpha           = 1u;
            out.symbol_bytes    = 1u;
            out.distance        = 5u;
            out.caps            = LYNX_CAP_MR | LYNX_CAP_RANGE | LYNX_CAP_TILE | LYNX_CAP_DELTA |
                                  LYNX_CAP_SAME_OFFSET | LYNX_CAP_BDD | LYNX_CAP_SCRUB |
                                  LYNX_CAP_AUTH_PMDS | LYNX_CAP_LEAVES;
            out.min_shard_bytes = 64u;
            out.shard_multiple  = 64u;
            out.plan_bytes      = 4096u;
            out.field_tag       = 0x0000011Du;
            out.ring_param      = 0u;
            out.generator_tag   = 305u;
            out.group_tag       = balanced_partition_crc32c(cfg.k, cfg.l);
            break;
        }
        case LYNX_PROFILE_LRC_1BYTE_H4_ORBIT: {
            if (fam != LYNX_CODE_LRC) return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            if (cfg.k != 16u || cfg.l != 2u || cfg.r != 4u) return LYNX_INVALID_GEOMETRY;
            if (lay == LYNX_LAYOUT_AUTO) lay = LYNX_LAYOUT_LINEAR;
            if (lay != LYNX_LAYOUT_LINEAR) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_UNSUPPORTED;
            }
            if (cfg.layout_parameter != 0u) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            }
            out.family          = LYNX_CODE_LRC;
            out.profile         = LYNX_PROFILE_LRC_1BYTE_H4_ORBIT;
            out.layout          = lay;
            out.alpha           = 1u;
            out.symbol_bytes    = 1u;
            out.distance        = 6u;
            /*
             * Authenticated e = 3 PMDS healing on profile 308 is a proposed
             * extension pending explicit ratification; LYNX_CAP_AUTH_PMDS is
             * intentionally withheld until ratified.
             */
            out.caps            = LYNX_CAP_MR | LYNX_CAP_RANGE | LYNX_CAP_TILE | LYNX_CAP_DELTA |
                                  LYNX_CAP_SAME_OFFSET | LYNX_CAP_BDD | LYNX_CAP_SCRUB |
                                  LYNX_CAP_LEAVES;
            out.min_shard_bytes = 64u;
            out.shard_multiple  = 64u;
            out.plan_bytes      = 4096u;
            out.field_tag       = 0x0000011Du;
            out.ring_param      = 0u;
            out.generator_tag   = 308u;
            out.group_tag       = balanced_partition_crc32c(cfg.k, cfg.l);
            break;
        }
        case LYNX_PROFILE_LRC_1BYTE_H4_SHIFT4: {
            if (fam != LYNX_CODE_LRC) return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            if (cfg.k != 16u || cfg.l != 2u || cfg.r != 4u) return LYNX_INVALID_GEOMETRY;
            if (lay == LYNX_LAYOUT_AUTO) lay = LYNX_LAYOUT_LINEAR;
            if (lay != LYNX_LAYOUT_LINEAR) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_UNSUPPORTED;
            }
            if (cfg.layout_parameter != 0u) {
                return from_wire ? LYNX_WIRE_MISMATCH : LYNX_INVALID_ARGUMENT;
            }
            out.family          = LYNX_CODE_LRC;
            out.profile         = LYNX_PROFILE_LRC_1BYTE_H4_SHIFT4;
            out.layout          = lay;
            out.alpha           = 4u;
            out.symbol_bytes    = 1u;
            out.distance        = 6u;
            /* alpha = 4 shifted chart: LYNX_CAP_SAME_OFFSET is false. */
            out.caps            = LYNX_CAP_MR | LYNX_CAP_RANGE | LYNX_CAP_TILE | LYNX_CAP_DELTA |
                                  LYNX_CAP_BDD | LYNX_CAP_SCRUB | LYNX_CAP_LEAVES;
            out.min_shard_bytes = 256u;
            out.shard_multiple  = 256u;
            out.plan_bytes      = 4096u;
            out.field_tag       = 0x0000011Du;
            out.ring_param      = 4u;
            out.generator_tag   = 309u;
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

void pack_wire_raw(const lynx_wire_header_t& h, lynx_wire_descriptor_t& out) noexcept {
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

void unpack_wire_raw(const lynx_wire_descriptor_t& w, lynx_wire_header_t& out) noexcept {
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
    cfg.struct_size      = static_cast<uint32_t>(sizeof(cfg));
    cfg.family           = h.family;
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
    if (h.alpha != out_spec.alpha ||
        h.field_tag != out_spec.field_tag ||
        h.ring_param != out_spec.ring_param ||
        h.generator_tag != out_spec.generator_tag ||
        h.group_tag != out_spec.group_tag) {
        return LYNX_WIRE_MISMATCH;
    }
    return LYNX_SUCCESS;
}

void push_candidate(LynxProfile* arr, std::size_t& count, LynxProfile p) noexcept {
    if (count < 16u) {
        arr[count++] = p;
    }
}

void push_clay_candidates(LynxProfile* arr, std::size_t& count, uint64_t shard_bytes) noexcept {
    if (shard_bytes > 0u && shard_bytes < 1048576u) {
        push_candidate(arr, count, LYNX_CLAY_SHARED16);
        push_candidate(arr, count, LYNX_PROFILE_CLAY_STANDARD);
    } else {
        push_candidate(arr, count, LYNX_PROFILE_CLAY_STANDARD);
        push_candidate(arr, count, LYNX_CLAY_SHARED16);
    }
}

void push_wide_candidates(LynxProfile* arr, std::size_t& count, uint32_t workload_kind) noexcept {
    if (workload_kind == LYNX_MUTABLE) {
        /* Prefer DELTA-capable wide profiles before Flat T16 when mutable workload is hinted. */
        push_candidate(arr, count, LYNX_PROFILE_CYCLIC_DFT_G3);
        push_candidate(arr, count, LYNX_PROFILE_CYCLIC_DFT_G4);
        push_candidate(arr, count, LYNX_PROFILE_CYCLIC_F2_255);
        push_candidate(arr, count, LYNX_PROFILE_CYCLIC_F2_257);
        push_candidate(arr, count, LYNX_PROFILE_CYCLIC_F2_4369);
        push_candidate(arr, count, LYNX_PROFILE_TRANSPOSE_FLAT_T16);
    } else {
        push_candidate(arr, count, LYNX_PROFILE_TRANSPOSE_FLAT_T16);
        push_candidate(arr, count, LYNX_PROFILE_CYCLIC_DFT_G3);
        push_candidate(arr, count, LYNX_PROFILE_CYCLIC_DFT_G4);
        push_candidate(arr, count, LYNX_PROFILE_CYCLIC_F2_255);
        push_candidate(arr, count, LYNX_PROFILE_CYCLIC_F2_257);
        push_candidate(arr, count, LYNX_PROFILE_CYCLIC_F2_4369);
    }
}

void push_lrc_candidates(LynxProfile* arr, std::size_t& count, uint32_t workload_kind) noexcept {
    if (workload_kind == LYNX_ARCHIVE) {
        push_candidate(arr, count, LYNX_PROFILE_LRC_1BYTE_H4_SHIFT4);
        push_candidate(arr, count, LYNX_PROFILE_LRC_1BYTE_H4_ORBIT);
    } else {
        push_candidate(arr, count, LYNX_PROFILE_LRC_1BYTE_H4_ORBIT);
        push_candidate(arr, count, LYNX_PROFILE_LRC_1BYTE_H4_SHIFT4);
    }
    push_candidate(arr, count, LYNX_PROFILE_LRC_1BYTE_H3_CERTIFIED);
    push_candidate(arr, count, LYNX_LRC_MR_SUMRANK);
    push_candidate(arr, count, LYNX_LRC_CAUCHY_OPT_DIST);
}

} // namespace

void sha256_bytes(const void* data, std::size_t len, uint8_t out[LYNX_HASH_BYTES]) noexcept {
    Sha256State s;
    sha256_init(s);
    if (len > 0u && data != nullptr) {
        sha256_update(s, data, len);
    }
    sha256_final(s, out);
}

LynxResult wire_pack_checked(
    const lynx_wire_header_t* hdr,
    lynx_wire_descriptor_t*   out_wire) noexcept {
    if (hdr == nullptr || out_wire == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    ResolvedProfileSpec spec{};
    const LynxResult rc = validate_wire_header(*hdr, spec);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    lynx_wire_descriptor_t tmp{};
    pack_wire_raw(*hdr, tmp);
    *out_wire = tmp;
    return LYNX_SUCCESS;
}

LynxResult wire_unpack_checked(
    const lynx_wire_descriptor_t* wire,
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

LynxResult inspect_wire_to_config(
    const lynx_wire_descriptor_t* wire,
    lynx_config_t*                out_cfg) noexcept {
    if (wire == nullptr || out_cfg == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (out_cfg->struct_size != sizeof(lynx_config_t)) {
        return LYNX_ABI_MISMATCH;
    }
    lynx_wire_header_t hdr{};
    const LynxResult rc = wire_unpack_checked(wire, &hdr);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    lynx_config_t tmp{};
    tmp.struct_size      = static_cast<uint32_t>(sizeof(tmp));
    tmp.family           = hdr.family;
    tmp.profile          = hdr.profile;
    tmp.layout           = hdr.layout;
    tmp.layout_parameter = hdr.layout_parameter;
    tmp.k                = hdr.k;
    tmp.r                = hdr.r;
    tmp.l                = hdr.l;
    tmp.shard_bytes      = hdr.shard_bytes;
    *out_cfg = tmp;
    return LYNX_SUCCESS;
}

LynxResult describe_config_or_wire(
    const lynx_config_t*          cfg,
    const lynx_wire_descriptor_t* wire,
    LynxCpuIsa                    isa,
    lynx_info_t*                  out_info) noexcept {
    if (((cfg == nullptr) == (wire == nullptr)) || out_info == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (out_info->struct_size != sizeof(lynx_info_t)) {
        return LYNX_ABI_MISMATCH;
    }

    LynxCpuIsa resolved_isa = LYNX_ISA_SCALAR;
    if (isa == LYNX_ISA_AUTO) {
        resolved_isa = detect_host_isa();
    } else if (isa <= LYNX_ISA_NEON) {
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
        const LynxResult rc = wire_unpack_checked(wire, &hdr);
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
        const LynxResult vrc = validate_wire_header(hdr, spec);
        if (vrc != LYNX_SUCCESS) {
            return vrc;
        }
        shard_bytes = hdr.shard_bytes;
    } else {
        if (cfg->struct_size != sizeof(lynx_config_t)) {
            return LYNX_ABI_MISMATCH;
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
    tmp.struct_size     = static_cast<uint32_t>(sizeof(tmp));
    tmp.n               = spec.k + spec.r + spec.l;
    tmp.alpha           = spec.alpha;
    tmp.symbol_bytes    = spec.symbol_bytes;
    tmp.distance        = spec.distance;
    tmp.isa             = resolved_isa;
    tmp.caps            = spec.caps;
    tmp.subpacket_bytes = (shard_bytes > 0u) ? (shard_bytes / spec.alpha) : 0u;
    tmp.min_shard_bytes = spec.min_shard_bytes;
    tmp.shard_multiple  = spec.shard_multiple;
    tmp.plan_bytes      = spec.plan_bytes;
    pack_wire_raw(wire_hdr, tmp.wire);
    sha256_bytes(tmp.wire.bytes, LYNX_WIRE_DESCRIPTOR_BYTES, tmp.wire_hash.bytes);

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
    if (requested->struct_size != sizeof(lynx_config_t) ||
        out_cfg->struct_size != sizeof(lynx_config_t)) {
        return LYNX_ABI_MISMATCH;
    }
    if (workload != nullptr) {
        if (workload->struct_size != sizeof(lynx_workload_t)) {
            return LYNX_ABI_MISMATCH;
        }
        if (workload->workload > LYNX_RACK) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (workload->workload == LYNX_RACK ||
            (workload->require_caps & LYNX_CAP_RACK_LOSS) != 0u) {
            return LYNX_UNSUPPORTED;
        }
    }

    if (requested->family == LYNX_CODE_RACK) {
        return LYNX_UNSUPPORTED;
    }
    if (requested->family != 0u &&
        requested->family != LYNX_CODE_CLAY &&
        requested->family != LYNX_CODE_WIDE &&
        requested->family != LYNX_CODE_LRC) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (is_reserved_tier_b_profile(requested->profile) ||
        is_reserved_tier_b_layout(requested->layout)) {
        return LYNX_UNSUPPORTED;
    }
    if (requested->k == 0u ||
        static_cast<uint64_t>(requested->k) + requested->r + requested->l > LYNX_MAX_NODES) {
        return LYNX_INVALID_GEOMETRY;
    }
    /* Reject globally invalid AUTO-layout parameter up front for order-independent errors. */
    if (requested->layout == LYNX_LAYOUT_AUTO && requested->layout_parameter != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }

    /*
     * Phase-0 recommender ranking uses (workload kind, require_caps, min_distance,
     * shard_bytes); sector_bytes, typical_get, and typical_write are currently
     * inactive workload hints reserved for later I/O cost-model tuning.
     */
    const uint64_t req_caps      = (workload != nullptr) ? workload->require_caps : 0u;
    const uint32_t min_dist      = (workload != nullptr) ? workload->min_distance : 0u;
    const uint32_t workload_kind = (workload != nullptr) ? workload->workload : 0u;

    LynxProfile candidates[16];
    std::size_t cand_count = 0u;

    if (requested->profile == LYNX_CYCLIC_GROUPED_DFT) {
        if (requested->family != 0u && requested->family != LYNX_CODE_WIDE) {
            return LYNX_INVALID_ARGUMENT;
        }
        push_candidate(candidates, cand_count, LYNX_PROFILE_CYCLIC_DFT_G3);
        push_candidate(candidates, cand_count, LYNX_PROFILE_CYCLIC_DFT_G4);
    } else if (requested->profile == LYNX_CYCLIC_F2_EXP5) {
        if (requested->family != 0u && requested->family != LYNX_CODE_WIDE) {
            return LYNX_INVALID_ARGUMENT;
        }
        push_candidate(candidates, cand_count, LYNX_PROFILE_CYCLIC_F2_255);
        push_candidate(candidates, cand_count, LYNX_PROFILE_CYCLIC_F2_257);
        push_candidate(candidates, cand_count, LYNX_PROFILE_CYCLIC_F2_4369);
    } else if (requested->profile != LYNX_PROFILE_AUTO) {
        push_candidate(candidates, cand_count, requested->profile);
    } else if (requested->family == LYNX_CODE_CLAY) {
        push_clay_candidates(candidates, cand_count, requested->shard_bytes);
    } else if (requested->family == LYNX_CODE_WIDE) {
        push_wide_candidates(candidates, cand_count, workload_kind);
    } else if (requested->family == LYNX_CODE_LRC) {
        push_lrc_candidates(candidates, cand_count, workload_kind);
    } else {
        /*
         * Auto family: route strictly by geometry (l > 0 -> LRC; l == 0 -> Clay/Wide)
         * so capability misses (e.g. l == 0 requiring MR) report LYNX_UNSUPPORTED
         * deterministically regardless of candidate ordering.
         */
        if (requested->l > 0u) {
            push_lrc_candidates(candidates, cand_count, workload_kind);
        } else if (requested->r >= 2u && requested->r <= 4u && requested->k <= 20u) {
            push_clay_candidates(candidates, cand_count, requested->shard_bytes);
            push_wide_candidates(candidates, cand_count, workload_kind);
        } else {
            push_wide_candidates(candidates, cand_count, workload_kind);
            push_clay_candidates(candidates, cand_count, requested->shard_bytes);
        }
    }

    bool       saw_size_mismatch       = false;
    bool       saw_cap_unsupported     = false;
    bool       saw_layout_compat_arg   = false;
    bool       saw_layout_compat_geom  = false;
    bool       saw_unsupported         = false;
    LynxResult first_err               = LYNX_UNSUPPORTED;
    bool       has_first_err           = false;

    for (std::size_t i = 0u; i < cand_count; ++i) {
        lynx_config_t cand = *requested;
        cand.profile       = candidates[i];
        /* Preserve explicit family constraint when caller supplied one. */
        if (requested->family == 0u) {
            cand.family = family_for_active_profile(cand.profile);
        }

        ResolvedProfileSpec spec{};
        const LynxResult rc = resolve_profile(cand, false, spec);
        if (rc == LYNX_SUCCESS) {
            if ((spec.caps & req_caps) == req_caps && spec.distance >= min_dist) {
                lynx_config_t tmp{};
                tmp.struct_size      = static_cast<uint32_t>(sizeof(tmp));
                tmp.family           = spec.family;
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

    if (cand_count == 1u && has_first_err) {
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
    lynx_wire_descriptor_t*   out_wire) {
    return lynx_internal::wire_pack_checked(hdr, out_wire);
}

LYNX_API LynxResult LYNX_CALL lynx_wire_unpack(
    const lynx_wire_descriptor_t* wire,
    lynx_wire_header_t*           out_hdr) {
    return lynx_internal::wire_unpack_checked(wire, out_hdr);
}

LYNX_API LynxResult LYNX_CALL lynx_inspect_wire(
    const lynx_wire_descriptor_t* wire,
    lynx_config_t*                out_cfg) {
    return lynx_internal::inspect_wire_to_config(wire, out_cfg);
}

LYNX_API LynxResult LYNX_CALL lynx_recommend_profile(
    const lynx_config_t*   requested,
    const lynx_workload_t* workload,
    lynx_config_t*         out_cfg) {
    return lynx_internal::recommend_profile_impl(requested, workload, out_cfg);
}

LYNX_API LynxResult LYNX_CALL lynx_describe(
    const lynx_config_t*          cfg,
    const lynx_wire_descriptor_t* wire,
    LynxCpuIsa                    isa,
    lynx_info_t*                  out_info) {
    return lynx_internal::describe_config_or_wire(cfg, wire, isa, out_info);
}

} // extern "C"
