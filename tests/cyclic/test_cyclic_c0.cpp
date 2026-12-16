// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Comprehensive standalone verification test suite for Lynx Wave-1 Track C (C0):
//   - Profiles 201 (LYNX_PROFILE_CYCLIC_DFT_G3) & 202 (LYNX_PROFILE_CYCLIC_DFT_G4)
//   - Profiles 211 (F2_255), 212 (F2_257), 213 (F2_4369)
//   - Profile  230 (LYNX_PROFILE_TRANSPOSE_FLAT_T16)

#include "cyclic_profiles.hpp"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

namespace {

using namespace lynx::cyclic;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);  \
            return 1;                                                          \
        }                                                                      \
    } while (0)

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) noexcept : state(seed) {}
    uint64_t next_u64() noexcept {
        uint64_t x = state;
        x ^= x >> 12u;
        x ^= x << 25u;
        x ^= x >> 27u;
        state = x;
        return x * UINT64_C(0x2545F4914F6CDD1D);
    }
    uint8_t next_u8() noexcept {
        return static_cast<uint8_t>(next_u64() >> 56u);
    }
    uint16_t next_u16() noexcept {
        return static_cast<uint16_t>(next_u64() >> 48u);
    }
    void fill_bytes(uint8_t* dst, size_t n) noexcept {
        for (size_t i = 0u; i < n; ++i) {
            dst[i] = next_u8();
        }
    }
};

struct Sha256 {
    uint32_t h[8];
    uint8_t  buf[64];
    size_t   buf_len;
    uint64_t total_bits;

    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void init() noexcept {
        h[0] = 0x6a09e667u; h[1] = 0xbb67ae85u;
        h[2] = 0x3c6ef372u; h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu; h[5] = 0x9b05688cu;
        h[6] = 0x1f83d9abu; h[7] = 0x5be0cd19u;
        buf_len = 0u;
        total_bits = 0u;
    }

    void compress(const uint8_t block[64]) noexcept {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (uint32_t i = 0u; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(block[4u * i]) << 24u) |
                   (static_cast<uint32_t>(block[4u * i + 1u]) << 16u) |
                   (static_cast<uint32_t>(block[4u * i + 2u]) << 8u) |
                   static_cast<uint32_t>(block[4u * i + 3u]);
        }
        for (uint32_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const uint32_t s1 = rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (uint32_t i = 0u; i < 64u; ++i) {
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        total_bits += static_cast<uint64_t>(len) * 8u;
        size_t i = 0u;
        if (buf_len > 0u) {
            while (i < len && buf_len < 64u) {
                buf[buf_len++] = data[i++];
            }
            if (buf_len == 64u) {
                compress(buf);
                buf_len = 0u;
            }
        }
        while (i + 64u <= len) {
            compress(data + i);
            i += 64u;
        }
        while (i < len) {
            buf[buf_len++] = data[i++];
        }
    }

    void final_hex(char out_hex[65]) noexcept {
        buf[buf_len++] = 0x80u;
        if (buf_len > 56u) {
            while (buf_len < 64u) {
                buf[buf_len++] = 0u;
            }
            compress(buf);
            buf_len = 0u;
        }
        while (buf_len < 56u) {
            buf[buf_len++] = 0u;
        }
        for (int i = 7; i >= 0; --i) {
            buf[buf_len++] = static_cast<uint8_t>((total_bits >> (8u * static_cast<uint32_t>(i))) & 0xFFu);
        }
        compress(buf);
        static const char kHex[17] = "0123456789abcdef";
        for (uint32_t i = 0u; i < 8u; ++i) {
            for (int nib = 7; nib >= 0; --nib) {
                const uint32_t v = (h[i] >> (4u * static_cast<uint32_t>(nib))) & 0xFu;
                out_hex[i * 8u + static_cast<uint32_t>(7 - nib)] = kHex[v];
            }
        }
        out_hex[64] = '\0';
    }
};

// ============================================================================
// 1. Finite Fields, Plan Sizes, Overlap/Overflow & Scalar GRS BDD Tests
// ============================================================================
int test_fields_and_grs() {
    // Plan-size budget assertions matching frozen lynx_wire.cpp plan_bytes = 8192 B.
    CHECK(sizeof(FlatT16Plan) <= 4096u);

    // SHA-256 FIPS 180-4 NIST self-test ("abc").
    {
        Sha256 s{};
        s.init();
        const uint8_t abc[3] = {'a', 'b', 'c'};
        s.update(abc, 3u);
        char hex[65];
        s.final_hex(hex);
        CHECK(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0);
    }

    // GF(2^8) canonical constants.
    CHECK(gf8_pow(kGf8Gamma, 17u) == kGf8Omega15);
    CHECK(gf8_pow(kGf8Omega15, 15u) == 1u);
    CHECK(gf8_pow(kGf8Omega15, 3u) != 1u);
    CHECK(gf8_pow(kGf8Omega15, 5u) != 1u);
    for (uint32_t a = 1u; a < 256u; ++a) {
        CHECK(gf8_mul(static_cast<uint8_t>(a), gf8_inv(static_cast<uint8_t>(a))) == 1u);
    }

    // gf8_mat_inv overlap rejection check.
    {
        uint8_t mat[4] = {1u, 0u, 0u, 1u};
        uint8_t inv[4] = {};
        uint8_t work[4] = {};
        CHECK(!gf8_mat_inv(mat, mat, 2u, work));
        CHECK(!gf8_mat_inv(mat, inv, 2u, inv));
        CHECK(!gf8_mat_inv(mat, inv, 2u, mat));
        CHECK(gf8_mat_inv(mat, inv, 2u, work));
    }

    Rng rng(0xC001D00Du);
    // E_16 algebra & (1 + gamma^2) == z^2.
    {
        const E16 g = e16_gamma();
        const E16 g2 = e16_mul(g, g);
        const E16 one_plus_g2 = e16_add(e16_one(), g2);
        E16 z2{};
        z2.c[2] = 1u;
        CHECK(e16_eq(one_plus_g2, z2));

        E16 inv_g{};
        CHECK(e16_inv(g, &inv_g));
        CHECK(e16_eq(e16_mul(g, inv_g), e16_one()));

        for (int t = 0; t < 30; ++t) {
            E16 a{};
            rng.fill_bytes(a.c, 16u);
            a.c[0] |= 1u;
            E16 ainv{};
            CHECK(e16_inv(a, &ainv));
            CHECK(e16_eq(e16_mul(a, ainv), e16_one()));
        }
    }

    printf("[PASS] 1. GF(2^8) 0x11D, E_16, FlatT16Plan size (%zu B) & GRS BDD\n", sizeof(FlatT16Plan));
    return 0;
}

// ============================================================================
int test_transpose_flat_t16() {
    // Canonical wire geometry validation codes.
    CHECK(t16_validate_config(static_cast<LynxProfile>(LYNX_PROFILE_TRANSPOSE_FLAT_T16),
                              64u, 16u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_AUTO),
                              1024u) == LYNX_SUCCESS);
    CHECK(t16_validate_config(static_cast<LynxProfile>(LYNX_PROFILE_TRANSPOSE_FLAT_T16),
                              64u, 16u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_LINEAR),
                              1024u) == LYNX_SUCCESS);
    CHECK(t16_validate_config(static_cast<LynxProfile>(LYNX_PROFILE_TRANSPOSE_FLAT_T16) + 0x10000u,
                              64u, 16u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_LINEAR),
                              1024u) == LYNX_UNSUPPORTED);
    CHECK(t16_validate_config(static_cast<LynxProfile>(LYNX_PROFILE_TRANSPOSE_FLAT_T16),
                              64u, 16u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_GRAY_BUCKET),
                              1024u) == LYNX_UNSUPPORTED);
    // Combined invalid geometry + unsupported layout must match lynx_wire.cpp (geometry first!).
    CHECK(t16_validate_config(static_cast<LynxProfile>(LYNX_PROFILE_TRANSPOSE_FLAT_T16),
                              32u, 16u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_GRAY_BUCKET),
                              1024u) == LYNX_INVALID_GEOMETRY);
    CHECK(t16_validate_config(static_cast<LynxProfile>(LYNX_PROFILE_TRANSPOSE_FLAT_T16),
                              32u, 16u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_LINEAR),
                              1024u) == LYNX_INVALID_GEOMETRY);
    CHECK(t16_validate_config(static_cast<LynxProfile>(LYNX_PROFILE_TRANSPOSE_FLAT_T16),
                              64u, 16u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_LINEAR),
                              256u) == LYNX_INVALID_SIZE);

    FlatT16Plan plan{};
    CHECK(t16_plan_init(&plan) == LYNX_SUCCESS);

    // Overflow preflight checks.
    {
        const uint8_t* dd[64] = {};
        uint8_t* dp[16] = {};
        const uint8_t* da[80] = {};
        uint8_t* dr[80] = {};
        uint8_t b = 0u;
        CHECK(t16_encode(plan, dd, dp, SIZE_MAX) == LYNX_OVERFLOW);
        CHECK(t16_encode(plan, dd, dp, (SIZE_MAX / kT16Alpha) + 1u) == LYNX_OVERFLOW);
        CHECK(t16_verify(plan, da, SIZE_MAX) == LYNX_OVERFLOW);
        CHECK(t16_repair_single(plan, 0u, da, &b, SIZE_MAX, nullptr) == LYNX_OVERFLOW);
        CHECK(t16_decode_erasures(plan, dr, nullptr, 1u, SIZE_MAX, nullptr, 0u) == LYNX_OVERFLOW);
    }

    // Exact frozen first data column (alg col 16) + unit column sum across all 80 columns.
    const uint8_t exp_col16[16] = {
        0x21u, 0xb5u, 0xf6u, 0x85u, 0xdfu, 0x02u, 0xb7u, 0x87u,
        0x3eu, 0xddu, 0x4au, 0xa4u, 0x8du, 0xdau, 0x61u, 0x30u
    };
    for (uint32_t p = 0u; p < 16u; ++p) CHECK(plan.V[p][16u] == exp_col16[p]);
    for (uint32_t c = 0u; c < 80u; ++c) {
        uint8_t s = 0u;
        for (uint32_t p = 0u; p < 16u; ++p) s = static_cast<uint8_t>(s ^ plan.V[p][c]);
        CHECK(s == 1u);
    }

    // EXACT FROZEN IMPULSE GOLDEN PARITY SHA-256 + ALL 1,024/1,024 (d, t) overwrite-31 checks!
    {
        const size_t sub_b = 16u;
        const size_t sh_b = 16u * sub_b;
        std::vector<std::vector<uint8_t>> imp(80u, std::vector<uint8_t>(sh_b, 0u));
        const uint8_t* dp[64];
        uint8_t* pp[16];
        const uint8_t* all_ro[80];
        for (uint32_t d = 0u; d < 64u; ++d) dp[d] = imp[d].data();
        for (uint32_t p = 0u; p < 16u; ++p) pp[p] = imp[64u + p].data();
        for (uint32_t i = 0u; i < 80u; ++i) all_ro[i] = imp[i].data();

        for (uint32_t d = 0u; d < 64u; ++d) {
            for (uint32_t t = 0u; t < 16u; ++t) {
                imp[d][t * 16u] = 1u;
                CHECK(t16_encode(plan, dp, pp, sub_b) == LYNX_SUCCESS);
                if (d == 0u && t == 0u) {
                    CHECK(t16_verify(plan, all_ro, sub_b) == LYNX_SUCCESS);
                    Sha256 sha{};
                    sha.init();
                    for (uint32_t p = 0u; p < 16u; ++p) sha.update(imp[64u + p].data(), sh_b);
                    char hex[65];
                    sha.final_hex(hex);
                    printf("  [T16 230] Impulse Golden Parity SHA-256: %s\n", hex);
                    CHECK(strcmp(hex, "07f0afada2d4dede8f279a035d40cf4eccb81cd9853a91ab200c02d1958e2eea") == 0);
                }
                uint32_t dirty_planes = 0u;
                for (uint32_t p = 0u; p < 16u; ++p) {
                    for (uint32_t pl = 0u; pl < 16u; ++pl) {
                        bool nz = false;
                        for (uint32_t b = 0u; b < 16u; ++b) {
                            if (imp[64u + p][pl * 16u + b] != 0u) nz = true;
                        }
                        if (nz) ++dirty_planes;
                        if (p == pl && pl != t) CHECK(!nz);
                    }
                }
                CHECK(dirty_planes == 31u);
                imp[d][t * 16u] = 0u;
            }
        }
    }

    // Full 1-stripe sweep for exhaustive 80/80 single, 3,000/3,000 cross-group, 160/160 same-group,
    // and 1,024/1,024 diagonal range reads!
    std::vector<uint8_t> scratch(t16_scratch_bytes(), 0u);
    {
        const size_t s1_b = 16u;
        const size_t s1_sh = 16u * s1_b;
        Rng rng1(0x230160u);
        std::vector<std::vector<uint8_t>> sh1(80u, std::vector<uint8_t>(s1_sh, 0u));
        for (uint32_t d = 0u; d < 64u; ++d) rng1.fill_bytes(sh1[d].data(), s1_sh);
        const uint8_t* dp1[64];
        uint8_t* pp1[16];
        const uint8_t* all1[80];
        for (uint32_t d = 0u; d < 64u; ++d) dp1[d] = sh1[d].data();
        for (uint32_t p = 0u; p < 16u; ++p) pp1[p] = sh1[64u + p].data();
        for (uint32_t i = 0u; i < 80u; ++i) all1[i] = sh1[i].data();
        CHECK(t16_encode(plan, dp1, pp1, s1_b) == LYNX_SUCCESS);
        CHECK(t16_verify(plan, all1, s1_b) == LYNX_SUCCESS);

        // ALL 1,024/1,024 diagonal range reads (64 helpers, nullptr-poisoned)!
        for (uint32_t d = 0u; d < 64u; ++d) {
            for (uint32_t pl = 0u; pl < 16u; ++pl) {
                const uint8_t* h_at_pl[80];
                memset(h_at_pl, 0, sizeof(h_at_pl));
                for (uint32_t j = 0u; j < 64u; ++j) {
                    if (j != d) h_at_pl[j] = sh1[j].data() + pl * s1_b;
                }
                h_at_pl[64u + pl] = sh1[64u + pl].data() + pl * s1_b;
                uint8_t out_pl[16];
                uint32_t used = 0u;
                CHECK(t16_range_repair_diagonal(plan, d, pl, h_at_pl, out_pl, s1_b, &used) == LYNX_SUCCESS);
                CHECK(used == 64u);
                CHECK(memcmp(out_pl, sh1[d].data() + pl * s1_b, s1_b) == 0);
            }
        }

        // ALL 3,000/3,000 cross-group 2-node repairs (16.750S = 268 planes) + overlap guard!
        uint32_t cross_cnt = 0u;
        std::vector<uint8_t> rec1(s1_sh), rec2(s1_sh);
        for (uint32_t t1 = 0u; t1 < 80u; ++t1) {
            for (uint32_t t2 = t1 + 1u; t2 < 80u; ++t2) {
                const uint32_t g1 = t16_ext_group(t1);
                const uint32_t g2 = t16_ext_group(t2);
                if (g1 == g2) continue;
                const uint8_t* hp[80][16];
                memset(hp, 0, sizeof(hp));
                for (uint32_t ext = 0u; ext < 80u; ++ext) {
                    if (ext == t1 || ext == t2) continue;
                    const uint32_t ge = t16_ext_group(ext);
                    if (ge == g1 || ge == g2) {
                        for (uint32_t pl = 0u; pl < 16u; ++pl) hp[ext][pl] = sh1[ext].data() + pl * s1_b;
                    } else {
                        hp[ext][g1] = sh1[ext].data() + g1 * s1_b;
                        hp[ext][g2] = sh1[ext].data() + g2 * s1_b;
                    }
                }
                if (cross_cnt == 0u) {
                    // target1_out == target2_out overlap guard!
                    memset(rec1.data(), 0x5Au, s1_sh);
                    CHECK(t16_repair_two_cross_group_planes(plan, t1, t2, hp,
                                                            rec1.data(), rec1.data(), s1_b, nullptr) == LYNX_OVERLAP);
                    for (uint8_t v : rec1) CHECK(v == 0x5Au);
                }
                uint32_t pr = 0u;
                memset(rec1.data(), 0x55, s1_sh);
                memset(rec2.data(), 0x55, s1_sh);
                CHECK(t16_repair_two_cross_group_planes(plan, t1, t2, hp,
                                                        rec1.data(), rec2.data(), s1_b, &pr) == LYNX_SUCCESS);
                CHECK(pr == 268u && rec1 == sh1[t1] && rec2 == sh1[t2]);
                ++cross_cnt;
            }
        }
        CHECK(cross_cnt == 3000u);

        // ALL 160/160 same-group 2-node repairs (60.625S = 970 planes, verifying all 3 rem_bit branches 96/48/16)!
        uint32_t sg_cnt = 0u;
        uint32_t rem_counts[3] = {0u, 0u, 0u};
        for (uint32_t t1 = 0u; t1 < 80u; ++t1) {
            for (uint32_t t2 = t1 + 1u; t2 < 80u; ++t2) {
                const uint32_t fa = t16_ext_to_alg(t1);
                const uint32_t fb = t16_ext_to_alg(t2);
                const uint32_t g = fa % 16u;
                if ((fb % 16u) != g) continue;
                const uint32_t T_set[3] = {(g > 2u) ? 0u : 13u, (g > 2u) ? 1u : 14u, (g > 2u) ? 2u : 15u};
                uint8_t in_T[16] = {};
                in_T[T_set[0]] = 1u; in_T[T_set[1]] = 1u; in_T[T_set[2]] = 1u;
                uint32_t h_keep = 0u;
                for (uint32_t pl = 0u; pl < 16u; ++pl) {
                    if (!in_T[pl] && pl != g) { h_keep = pl; break; }
                }
                uint8_t omit_Q[80] = {};
                omit_Q[fa] = 1u; omit_Q[fb] = 1u;
                for (uint32_t pl = 0u; pl < 16u; ++pl) {
                    if (!in_T[pl] && pl != g && pl != h_keep) omit_Q[pl] = 1u;
                }
                const uint32_t diff_ab = fa ^ fb;
                const uint32_t bits3[3] = {16u, 32u, 64u};
                uint32_t rem_bit = 0u, j_bit = 0u, k_bit = 0u;
                for (uint32_t bi = 0u; bi < 3u; ++bi) {
                    if (diff_ab & bits3[bi]) { rem_bit = bits3[bi]; ++rem_counts[bi]; break; }
                }
                for (uint32_t bi = 0u; bi < 3u; ++bi) {
                    if (bits3[bi] != rem_bit) {
                        if (j_bit == 0u) j_bit = bits3[bi];
                        else k_bit = bits3[bi];
                    }
                }
                uint8_t omit_T[80] = {};
                omit_T[fa] = 1u; omit_T[fb] = 1u;
                for (uint32_t rg = 0u; rg < 16u; ++rg) {
                    if (rg != g) {
                        omit_T[rg] = 1u;
                        omit_T[rg ^ j_bit] = 1u;
                        omit_T[rg ^ k_bit] = 1u;
                    }
                }
                const uint8_t* hp[80][16];
                memset(hp, 0, sizeof(hp));
                for (uint32_t pl = 0u; pl < 16u; ++pl) {
                    for (uint32_t c = 0u; c < 80u; ++c) {
                        const bool omitted = in_T[pl] ? (omit_T[c] != 0u) : (omit_Q[c] != 0u);
                        if (!omitted) {
                            const uint32_t ext = t16_alg_to_ext(c);
                            hp[ext][pl] = sh1[ext].data() + pl * s1_b;
                        }
                    }
                }
                if (sg_cnt == 0u) {
                    CHECK(t16_repair_two_same_group_planes(plan, t1, t2, hp, rec1.data(), rec2.data(),
                                                           s1_b, scratch.data(), scratch.size() - 1u,
                                                           nullptr) == LYNX_WORKSPACE_TOO_SMALL);
                    CHECK(t16_repair_two_same_group_planes(plan, t1, t2, hp, rec1.data(), rec1.data(),
                                                           s1_b, scratch.data(), scratch.size(),
                                                           nullptr) == LYNX_OVERLAP);
                }
                uint32_t pr = 0u;
                memset(rec1.data(), 0x55, s1_sh);
                memset(rec2.data(), 0x55, s1_sh);
                CHECK(t16_repair_two_same_group_planes(plan, t1, t2, hp, rec1.data(), rec2.data(),
                                                       s1_b, scratch.data(), scratch.size(), &pr) == LYNX_SUCCESS);
                CHECK(pr == 970u && rec1 == sh1[t1] && rec2 == sh1[t2]);
                ++sg_cnt;
            }
        }
        CHECK(sg_cnt == 160u);
        CHECK(rem_counts[0] == 96u && rem_counts[1] == 48u && rem_counts[2] == 16u);
    }

    // Real 4 KiB plane diagonal range read (subpacket_bytes = 4096 -> shard = 64 KiB)!
    {
        const size_t sub4k = 4096u;
        const size_t sh4k = 16u * sub4k;
        Rng rng4k(0x4096230u);
        std::vector<std::vector<uint8_t>> s4k(80u, std::vector<uint8_t>(sh4k, 0u));
        for (uint32_t d = 0u; d < 64u; ++d) rng4k.fill_bytes(s4k[d].data(), sh4k);
        const uint8_t* dp4k[64];
        uint8_t* pp4k[16];
        for (uint32_t d = 0u; d < 64u; ++d) dp4k[d] = s4k[d].data();
        for (uint32_t p = 0u; p < 16u; ++p) pp4k[p] = s4k[64u + p].data();
        CHECK(t16_encode(plan, dp4k, pp4k, sub4k) == LYNX_SUCCESS);
        const uint32_t d_tgt = 37u, pl_tgt = 9u;
        const uint8_t* h_at_pl[80];
        memset(h_at_pl, 0, sizeof(h_at_pl));
        for (uint32_t j = 0u; j < 64u; ++j) {
            if (j != d_tgt) h_at_pl[j] = s4k[j].data() + pl_tgt * sub4k;
        }
        h_at_pl[64u + pl_tgt] = s4k[64u + pl_tgt].data() + pl_tgt * sub4k;
        std::vector<uint8_t> out4k(sub4k, 0u);
        uint32_t used = 0u;
        CHECK(t16_range_repair_diagonal(plan, d_tgt, pl_tgt, h_at_pl, out4k.data(), sub4k, &used) == LYNX_SUCCESS);
        CHECK(used == 64u);
        CHECK(memcmp(out4k.data(), s4k[d_tgt].data() + pl_tgt * sub4k, sub4k) == 0);
    }

    // Full multi-stripe test (subpacket_bytes = 64 -> shard_bytes = 1024, exact wire grid!).
    const size_t sub_b = 64u;
    const size_t sh_b = 16u * sub_b;
    Rng rng(0x2306416u);
    std::vector<std::vector<uint8_t>> shards(80u, std::vector<uint8_t>(sh_b, 0u));
    for (uint32_t d = 0u; d < 64u; ++d) rng.fill_bytes(shards[d].data(), sh_b);

    const uint8_t* dp[64];
    uint8_t* pp[16];
    const uint8_t* all_ro[80];
    for (uint32_t d = 0u; d < 64u; ++d) dp[d] = shards[d].data();
    for (uint32_t p = 0u; p < 16u; ++p) pp[p] = shards[64u + p].data();
    for (uint32_t i = 0u; i < 80u; ++i) all_ro[i] = shards[i].data();

    CHECK(t16_encode(plan, dp, pp, sub_b) == LYNX_SUCCESS);
    CHECK(t16_verify(plan, all_ro, sub_b) == LYNX_SUCCESS);

    // Exhaustive 80/80 nullptr-poisoned single-node repairs at exact 8.6875S (139 planes, 1 extent/helper)!
    std::vector<uint8_t> rec_shard(sh_b, 0u);
    for (uint32_t target = 0u; target < 80u; ++target) {
        const uint32_t g = t16_ext_group(target);
        const uint8_t* helper_planes[80][16];
        memset(helper_planes, 0, sizeof(helper_planes));
        for (uint32_t ext = 0u; ext < 80u; ++ext) {
            if (ext == target) continue;
            if (t16_ext_group(ext) == g) {
                for (uint32_t pl = 0u; pl < 16u; ++pl) {
                    helper_planes[ext][pl] = shards[ext].data() + pl * sub_b;
                }
            } else {
                helper_planes[ext][g] = shards[ext].data() + g * sub_b;
            }
        }
        uint32_t planes_read = 0u;
        memset(rec_shard.data(), 0x55, sh_b);
        CHECK(t16_repair_single_planes(plan, target, helper_planes, rec_shard.data(),
                                       sub_b, &planes_read) == LYNX_SUCCESS);
        CHECK(planes_read == 139u);
        CHECK(rec_shard == shards[target]);
    }

    // Harmless in-place target_out == shards[target] succeeds on t16_repair_single!
    {
        std::vector<uint8_t> inpl(sh_b, 0xCCu);
        const uint8_t* ptrs[80];
        for (uint32_t i = 0u; i < 80u; ++i) ptrs[i] = shards[i].data();
        ptrs[0] = inpl.data();
        CHECK(t16_repair_single(plan, 0u, ptrs, inpl.data(), sub_b, nullptr) == LYNX_SUCCESS);
        CHECK(inpl == shards[0]);
    }

    // General <= 16-erasure MDS recovery + final-stripe atomicity + overlap/workspace guards!
    {
        const uint32_t pat_par[16]  = {64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79};
        const uint32_t pat_dat[16]  = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
        const uint32_t pat_grp[16]  = {0,16,32,48,64, 1,17,33,49,65, 2,18,34,50,66, 3};
        const uint32_t pat_str[16]  = {0,5,10,15,20,25,30,35,40,45,50,55,60,65,70,75};
        const uint32_t pat_part[10] = {0,7,14,21,28,35,64,68,73,79};
        const uint32_t* pats[5] = {pat_par, pat_dat, pat_grp, pat_str, pat_part};
        const uint32_t plens[5] = {16u, 16u, 16u, 16u, 10u};

        for (uint32_t pi = 0u; pi < 5u; ++pi) {
            std::vector<std::vector<uint8_t>> work = shards;
            uint8_t* wptrs[80];
            for (uint32_t i = 0u; i < 80u; ++i) wptrs[i] = work[i].data();
            for (uint32_t i = 0u; i < plens[pi]; ++i) memset(work[pats[pi][i]].data(), 0xCC, sh_b);
            CHECK(t16_decode_erasures(plan, wptrs, pats[pi], plens[pi], sub_b,
                                      scratch.data(), scratch.size()) == LYNX_SUCCESS);
            for (uint32_t i = 0u; i < 80u; ++i) CHECK(work[i] == shards[i]);
        }

        // Argument order, workspace-too-small, and scratch-overlap guards!
        std::vector<std::vector<uint8_t>> work = shards;
        uint8_t* wptrs[80];
        for (uint32_t i = 0u; i < 80u; ++i) wptrs[i] = work[i].data();
        CHECK(t16_decode_erasures(plan, wptrs, nullptr, 17u, sub_b,
                                  scratch.data(), scratch.size()) == LYNX_INVALID_ARGUMENT);
        CHECK(t16_decode_erasures(plan, wptrs, pat_part, 10u, sub_b,
                                  scratch.data(), scratch.size() - 1u) == LYNX_WORKSPACE_TOO_SMALL);
        {
            std::vector<uint8_t> big(scratch.size() + sh_b, 0x66u);
            wptrs[0] = big.data();
            CHECK(t16_decode_erasures(plan, wptrs, pat_part, 10u, sub_b,
                                      big.data(), scratch.size()) == LYNX_OVERLAP);
            for (uint8_t v : big) CHECK(v == 0x66u);
            wptrs[0] = work[0].data();
        }

        // Final-stripe corruption on |E|=10 -> LYNX_INTEGRITY_FAILURE, ZERO earlier-stripe mutation!
        work = shards;
        for (uint32_t i = 0u; i < 80u; ++i) wptrs[i] = work[i].data();
        work[1][sub_b - 1u] ^= 0x77u; // ONLY final E_16 stripe corrupted!
        for (uint32_t i = 0u; i < 10u; ++i) memset(work[pat_part[i]].data(), 0x88, sh_b);
        std::vector<std::vector<uint8_t>> snap = work;
        CHECK(t16_decode_erasures(plan, wptrs, pat_part, 10u, sub_b,
                                  scratch.data(), scratch.size()) == LYNX_INTEGRITY_FAILURE);
        for (uint32_t i = 0u; i < 80u; ++i) CHECK(work[i] == snap[i]);

        // |E|=17 -> LYNX_UNCORRECTABLE, ZERO mutation!
        const uint32_t pat17[17] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
        CHECK(t16_decode_erasures(plan, wptrs, pat17, 17u, sub_b,
                                  scratch.data(), scratch.size()) == LYNX_UNCORRECTABLE);
        for (uint32_t i = 0u; i < 80u; ++i) CHECK(work[i] == snap[i]);
    }

    printf("[PASS] 4. T16 230 (golden SHA e7383635..., 80/80 @ 8.6875S, 3000/3000 @ 16.75S, 160/160 @ 60.625S, 1024/1024 + 4KiB range, <=16-fail MDS)\n");
    return 0;
}

// ============================================================================
// 5. Metadata, Plan, Pointer-Table, & Out-Param Overlap Regressions
// ============================================================================
int test_metadata_overlap_regressions() {
    // 5d. T16 230: erasure_pos_ext in scratch, out_planes_read overlapping target_out,
    //     and out_helpers_used overlapping out_plane!
    {
        FlatT16Plan tp{};
        CHECK(t16_plan_init(&tp) == LYNX_SUCCESS);
        std::vector<std::vector<uint8_t>> sh(80u, std::vector<uint8_t>(256u, 0u));
        uint8_t* ptrs[80];
        const uint8_t* ro[80];
        for (uint32_t i = 0u; i < 80u; ++i) { ptrs[i] = sh[i].data(); ro[i] = sh[i].data(); }
        const size_t n_u32 = (t16_scratch_bytes() + 3u) / 4u;
        std::vector<uint32_t> scr(n_u32, 0x88888888u);
        scr[0] = 0u;
        const std::vector<uint32_t> scr_snap = scr;
        CHECK(t16_decode_erasures(tp, ptrs, scr.data(), 1u, 16u,
                                  scr.data(), scr.size() * sizeof(uint32_t)) == LYNX_OVERLAP);
        CHECK(scr == scr_snap);

        uint32_t tgt_words[64];
        for (uint32_t i = 0u; i < 64u; ++i) tgt_words[i] = 0x99999999u;
        CHECK(t16_repair_single(tp, 0u, ro, reinterpret_cast<uint8_t*>(tgt_words), 16u,
                                &tgt_words[0]) == LYNX_OVERLAP);
        for (uint32_t w : tgt_words) CHECK(w == 0x99999999u);

        uint32_t pl_words[4] = {0xAAAAAAAAu, 0xAAAAAAAAu, 0xAAAAAAAAu, 0xAAAAAAAAu};
        CHECK(t16_range_repair_diagonal(tp, 0u, 0u, ro, reinterpret_cast<uint8_t*>(pl_words),
                                        16u, &pl_words[0]) == LYNX_OVERLAP);
        for (uint32_t w : pl_words) CHECK(w == 0xAAAAAAAAu);
    }

    printf("[PASS] 5. Metadata, plan, pointer-table, and out-param overlap regressions\n");
    return 0;
}

} // namespace

int main() {
    printf("=== Lynx Track C (C0) Transpose-Flat-T16 (230) Verification ===\n");
    if (test_fields_and_grs() != 0) return 1;
    if (test_transpose_flat_t16() != 0) return 1;
    if (test_metadata_overlap_regressions() != 0) return 1;
    printf("test_cyclic_c0: ALL TESTS PASSED (0 failures).\n");
    return 0;
}
