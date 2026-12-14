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
    CHECK(sizeof(DftPlan) <= 4096u);
    CHECK(sizeof(F2Plan) <= 4096u);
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

    // GF(2^16) quadratic tower canonical constants.
    CHECK(gf16_pow(kGf16Gamma, 255u) == kGf16W257);
    CHECK(gf16_pow(kGf16Gamma, 15u) == kGf16W4369);
    CHECK(gf16_pow(kGf16Gamma, 4369u) == kGf16Eta15);
    CHECK(gf16_pow(kGf16W257, 257u) == 1u);
    CHECK(gf16_pow(kGf16W257, 1u) != 1u);
    CHECK(gf16_pow(kGf16W4369, 4369u) == 1u);
    CHECK(gf16_pow(kGf16W4369, 17u) != 1u);
    CHECK(gf16_pow(kGf16W4369, 257u) != 1u);

    Rng rng(0xC001D00Du);
    for (int t = 0; t < 200; ++t) {
        const uint16_t a = static_cast<uint16_t>(rng.next_u16() | 1u);
        const uint16_t b = rng.next_u16();
        const uint16_t c = rng.next_u16();
        CHECK(gf16_mul(a, gf16_inv(a)) == 1u);
        CHECK(gf16_mul(a, static_cast<uint16_t>(b ^ c)) ==
              static_cast<uint16_t>(gf16_mul(a, b) ^ gf16_mul(a, c)));
    }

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

    // Scalar GRS BDD tests over GF(2^8) and GF(2^16) (n=80, r=16).
    {
        uint8_t x8[80];
        uint16_t x16[80];
        for (uint32_t j = 0u; j < 80u; ++j) {
            x8[j] = gf8_pow(kGf8Gamma, j);
            x16[j] = gf16_pow(kGf16W257, j);
        }
        const uint32_t cases[5][2] = {{0u, 16u}, {8u, 0u}, {4u, 8u}, {6u, 4u}, {1u, 14u}};
        for (uint32_t ci = 0u; ci < 5u; ++ci) {
            const uint32_t e = cases[ci][0];
            const uint32_t s = cases[ci][1];
            CHECK(e <= 8u);
            CHECK(s <= 16u);
            uint32_t eras[16];
            uint8_t e_eras8[16], e_err8[16], synd8[16];
            uint16_t e_eras16[16], e_err16[16], synd16[16];
            uint32_t err_true[16];
            memset(synd8, 0, sizeof(synd8));
            memset(synd16, 0, sizeof(synd16));
            for (uint32_t i = 0u; i < s; ++i) {
                eras[i] = 3u * i + 1u;
                e_eras8[i] = static_cast<uint8_t>((i + 5u) * 13u | 1u);
                e_eras16[i] = static_cast<uint16_t>(0x1021u * (i + 1u));
            }
            for (uint32_t i = 0u; i < e; ++i) {
                uint32_t cand = 5u * i + 2u;
                bool clash = true;
                while (clash) {
                    clash = false;
                    for (uint32_t j = 0u; j < s; ++j) {
                        if (eras[j] == cand) {
                            ++cand;
                            clash = true;
                        }
                    }
                }
                err_true[i] = cand;
                const uint8_t m8 = static_cast<uint8_t>(0xA5u ^ static_cast<uint8_t>(i * 19u + 7u));
                e_err8[i] = (m8 == 0u) ? 1u : m8;
                const uint16_t m16 = static_cast<uint16_t>(0x4321u ^ static_cast<uint16_t>(i * 0x1111u + 3u));
                e_err16[i] = (m16 == 0u) ? 1u : m16;
            }
            for (uint32_t row = 0u; row < 16u; ++row) {
                for (uint32_t i = 0u; i < s; ++i) {
                    synd8[row] = static_cast<uint8_t>(
                        synd8[row] ^ gf8_mul(e_eras8[i], gf8_pow(x8[eras[i]], row)));
                    synd16[row] = static_cast<uint16_t>(
                        synd16[row] ^ gf16_mul(e_eras16[i], gf16_pow(x16[eras[i]], row)));
                }
                for (uint32_t i = 0u; i < e; ++i) {
                    synd8[row] = static_cast<uint8_t>(
                        synd8[row] ^ gf8_mul(e_err8[i], gf8_pow(x8[err_true[i]], row)));
                    synd16[row] = static_cast<uint16_t>(
                        synd16[row] ^ gf16_mul(e_err16[i], gf16_pow(x16[err_true[i]], row)));
                }
            }
            uint32_t out_pos8[16], out_cnt8 = 0u;
            uint8_t out_val8[16], out_er8[16];
            CHECK(grs_bdd_gf8(80u, 16u, x8, synd8, eras, s, out_pos8, out_val8, &out_cnt8, out_er8));
            CHECK(out_cnt8 == e);
            for (uint32_t i = 0u; i < s; ++i) CHECK(out_er8[i] == e_eras8[i]);
            for (uint32_t i = 0u; i < e; ++i) {
                CHECK(out_pos8[i] == err_true[i]);
                CHECK(out_val8[i] == e_err8[i]);
            }

            uint32_t out_pos16[16], out_cnt16 = 0u;
            uint16_t out_val16[16], out_er16[16];
            CHECK(grs_bdd_gf16(80u, 16u, x16, synd16, eras, s, out_pos16, out_val16, &out_cnt16, out_er16));
            CHECK(out_cnt16 == e);
            for (uint32_t i = 0u; i < s; ++i) CHECK(out_er16[i] == e_eras16[i]);
            for (uint32_t i = 0u; i < e; ++i) {
                CHECK(out_pos16[i] == err_true[i]);
                CHECK(out_val16[i] == e_err16[i]);
            }
        }

        // Uncorrectable 9 errors (2*9 = 18 > 16) MUST fail WITHOUT mutating sentinels!
        uint8_t synd_bad[16];
        memset(synd_bad, 0, sizeof(synd_bad));
        for (uint32_t i = 0u; i < 9u; ++i) {
            const uint8_t mag = static_cast<uint8_t>(i * 23u + 5u);
            for (uint32_t row = 0u; row < 16u; ++row) {
                synd_bad[row] = static_cast<uint8_t>(
                    synd_bad[row] ^ gf8_mul(mag, gf8_pow(x8[i * 7u], row)));
            }
        }
        uint32_t dummy_pos[16];
        for (uint32_t i = 0u; i < 16u; ++i) dummy_pos[i] = 0xDEADBEEFu;
        uint32_t dummy_cnt = 99u;
        uint8_t dummy_val[16];
        memset(dummy_val, 0x5Au, sizeof(dummy_val));
        CHECK(!grs_bdd_gf8(80u, 16u, x8, synd_bad, nullptr, 0u, dummy_pos, dummy_val, &dummy_cnt, nullptr));
        CHECK(dummy_cnt == 99u);
        for (uint32_t i = 0u; i < 16u; ++i) CHECK(dummy_pos[i] == 0xDEADBEEFu && dummy_val[i] == 0x5Au);

        // GF(2^8) enforces n <= 255 even on an all-zero syndrome, and r == 0 succeeds cleanly.
        uint8_t x256[256];
        memset(x256, 1, sizeof(x256));
        const uint8_t synd_zero[1] = {0u};
        CHECK(!grs_bdd_gf8(256u, 1u, x256, synd_zero, nullptr, 0u, dummy_pos, dummy_val, &dummy_cnt, nullptr));
        CHECK(dummy_cnt == 99u);
        for (uint32_t i = 0u; i < 16u; ++i) CHECK(dummy_pos[i] == 0xDEADBEEFu && dummy_val[i] == 0x5Au);
        CHECK(grs_bdd_gf8(80u, 0u, x8, nullptr, nullptr, 0u, dummy_pos, dummy_val, &dummy_cnt, nullptr));
        CHECK(dummy_cnt == 0u);
    }

    printf("[PASS] 1. GF(2^8), GF(2^16), E_16, plan sizes (Dft=%zu F2=%zu T16=%zu B) & GRS BDD\n",
           sizeof(DftPlan), sizeof(F2Plan), sizeof(FlatT16Plan));
    return 0;
}

// ============================================================================
// 2. Profiles 201 (LYNX_PROFILE_CYCLIC_DFT_G3) & 202 (LYNX_PROFILE_CYCLIC_DFT_G4)
// ============================================================================
int test_grouped_dft_profile(LynxProfile profile, const char* label,
                             size_t subpacket_bytes, const char* expected_golden_sha) {
    const uint32_t g = (profile == static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_DFT_G3)) ? 3u : 4u;
    const uint32_t alpha = (g == 3u) ? kDftAlphaG3 : kDftAlphaG4;

    // Canonical wire geometry validation codes (aligned 1-to-1 with lynx_wire.cpp).
    CHECK(dft_validate_config(profile, 64u, 16u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_AUTO),
                              64u * alpha) == LYNX_SUCCESS);
    CHECK(dft_validate_config(profile, 64u, 16u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_GRAY_BUCKET),
                              64u * alpha) == LYNX_SUCCESS);
    CHECK(dft_validate_config(profile, 64u, 16u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_LINEAR),
                              64u * alpha) == LYNX_SUCCESS);
    CHECK(dft_validate_config(profile, 65u, 15u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_GRAY_BUCKET),
                              64u * alpha) == LYNX_SUCCESS);
    CHECK(dft_validate_config(profile + 0x10000u, 64u, 16u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_LINEAR),
                              0u) == LYNX_UNSUPPORTED); // 32-bit width check
    CHECK(dft_validate_config(profile, 64u, 16u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_BALANCED),
                              0u) == LYNX_UNSUPPORTED);
    // Combined invalid geometry + unsupported layout must match lynx_wire.cpp (geometry first!).
    CHECK(dft_validate_config(profile, 66u, 14u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_BALANCED),
                              0u) == LYNX_INVALID_GEOMETRY);
    CHECK(dft_validate_config(profile, 66u, 14u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_GRAY_BUCKET),
                              0u) == LYNX_INVALID_GEOMETRY); // r < 15
    CHECK(dft_validate_config(profile, 64u, 16u, 1u, static_cast<LynxLayout>(LYNX_LAYOUT_GRAY_BUCKET),
                              0u) == LYNX_INVALID_GEOMETRY); // l != 0
    CHECK(dft_validate_config(profile, 100u, 25u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_GRAY_BUCKET),
                              0u) == LYNX_INVALID_GEOMETRY); // max_group > 30
    CHECK(dft_validate_config(profile, 64u, 16u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_GRAY_BUCKET),
                              64u * alpha - 1u) == LYNX_INVALID_SIZE);

    // LYNX_LAYOUT_AUTO resolves to LYNX_LAYOUT_GRAY_BUCKET.
    {
        DftPlan p_auto{};
        CHECK(dft_plan_init(&p_auto, profile, 64u, 16u, static_cast<LynxLayout>(LYNX_LAYOUT_AUTO)) == LYNX_SUCCESS);
        CHECK(p_auto.layout == static_cast<uint32_t>(LYNX_LAYOUT_GRAY_BUCKET));
    }

    // R=15 plan has_witness == false; R=16 plan has_witness == true.
    {
        DftPlan p15{};
        CHECK(dft_plan_init(&p15, profile, 65u, 15u, static_cast<LynxLayout>(LYNX_LAYOUT_GRAY_BUCKET)) == LYNX_SUCCESS);
        CHECK(!p15.has_witness);
        std::vector<uint8_t> dummy_buf(alpha, 0u);
        const uint8_t* ptrs[80];
        for (uint32_t i = 0u; i < 80u; ++i) ptrs[i] = dummy_buf.data();
        std::vector<uint8_t> out_buf(alpha, 0xCCu);
        CHECK(dft_repair_single(p15, 0u, ptrs, out_buf.data(), 1u, true, nullptr) == LYNX_UNSUPPORTED);
        for (uint8_t v : out_buf) CHECK(v == 0xCCu);
    }

    DftPlan plan_gb{};
    DftPlan plan_lin{};
    CHECK(dft_plan_init(&plan_gb, profile, 64u, 16u, static_cast<LynxLayout>(LYNX_LAYOUT_GRAY_BUCKET)) == LYNX_SUCCESS);
    CHECK(dft_plan_init(&plan_lin, profile, 64u, 16u, static_cast<LynxLayout>(LYNX_LAYOUT_LINEAR)) == LYNX_SUCCESS);
    CHECK(plan_gb.has_witness);

    // Overflow preflight checks (SIZE_MAX and SIZE_MAX / alpha + 1).
    {
        const uint8_t* dummy_d[64] = {};
        uint8_t* dummy_p[16] = {};
        const uint8_t* dummy_all[80] = {};
        uint8_t* dummy_rw[80] = {};
        uint8_t dummy_byte = 0u;
        uint32_t ecnt = 77u;
        CHECK(dft_encode(plan_gb, dummy_d, dummy_p, SIZE_MAX) == LYNX_OVERFLOW);
        CHECK(dft_encode(plan_gb, dummy_d, dummy_p, (SIZE_MAX / alpha) + 1u) == LYNX_OVERFLOW);
        CHECK(dft_verify(plan_gb, dummy_all, SIZE_MAX) == LYNX_OVERFLOW);
        CHECK(dft_repair_single(plan_gb, 0u, dummy_all, &dummy_byte, SIZE_MAX, false, nullptr) == LYNX_OVERFLOW);
        CHECK(dft_decode_erasures(plan_gb, dummy_rw, nullptr, 1u, SIZE_MAX, nullptr, 0u) == LYNX_OVERFLOW);
        CHECK(dft_decode_bdd(plan_gb, dummy_rw, nullptr, 0u, SIZE_MAX, nullptr, 0u, nullptr, &ecnt) == LYNX_OVERFLOW);
        CHECK(ecnt == 77u);
    }

    // Verify Gray-bucket bijection & exact extent counts across ALL 80/80 targets!
    for (uint32_t a = 0u; a < g; ++a) {
        for (uint32_t w = 0u; w < alpha; ++w) {
            const uint16_t phys = dft_phys_of_logical(plan_gb, a, w);
            CHECK(phys < alpha);
            CHECK(dft_logical_of_phys(plan_gb, a, phys) == w);
        }
    }
    std::vector<DftExtent> gb_exts(dft_single_repair_max_extents(plan_gb));
    uint32_t global_max_ext = 0u;
    for (uint32_t t = 0u; t < 80u; ++t) {
        DftHelperReadPlan hplans[80];
        uint32_t hcnt = 0u;
        size_t ext_used = 0u;
        uint64_t tot_sub = 0u;
        uint32_t max_ext = 0u;
        CHECK(dft_plan_single_repair(plan_gb, t, hplans, gb_exts.data(), gb_exts.size(),
                                     &hcnt, &ext_used, &tot_sub, &max_ext) == LYNX_SUCCESS);
        CHECK(hcnt == 79u);
        const uint32_t m_a = plan_gb.group_size[plan_gb.node_group[t]];
        const uint64_t expected_sub = static_cast<uint64_t>(m_a - 1u) * alpha +
                                      static_cast<uint64_t>(80u - m_a) * (alpha / 15u);
        CHECK(tot_sub == expected_sub);
        if (g == 3u) {
            CHECK(max_ext == 1u);
            CHECK(tot_sub == 6645u || tot_sub == 6435u);
        } else {
            CHECK(max_ext <= 2u);
            CHECK(tot_sub == 77625u);
        }
        if (max_ext > global_max_ext) global_max_ext = max_ext;
    }

    // Generate deterministic data shards in LINEAR layout and permute to GRAY_BUCKET.
    const size_t shard_bytes = static_cast<size_t>(alpha) * subpacket_bytes;
    Rng rng(profile == static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_DFT_G3) ? 0x2016416u : 0x2026416u);
    std::vector<std::vector<uint8_t>> lin_shards(80u, std::vector<uint8_t>(shard_bytes, 0u));
    std::vector<std::vector<uint8_t>> gb_shards(80u, std::vector<uint8_t>(shard_bytes, 0u));
    for (uint32_t d = 0u; d < 64u; ++d) {
        rng.fill_bytes(lin_shards[d].data(), shard_bytes);
        const uint32_t gd = plan_gb.node_group[d];
        for (uint32_t w = 0u; w < alpha; ++w) {
            const uint32_t phys = dft_phys_of_logical(plan_gb, gd, w);
            memcpy(gb_shards[d].data() + static_cast<size_t>(phys) * subpacket_bytes,
                   lin_shards[d].data() + static_cast<size_t>(w) * subpacket_bytes,
                   subpacket_bytes);
        }
    }

    const uint8_t* lin_d[64];
    uint8_t* lin_p[16];
    const uint8_t* gb_d[64];
    uint8_t* gb_p[16];
    for (uint32_t d = 0u; d < 64u; ++d) {
        lin_d[d] = lin_shards[d].data();
        gb_d[d] = gb_shards[d].data();
    }
    for (uint32_t p = 0u; p < 16u; ++p) {
        lin_p[p] = lin_shards[64u + p].data();
        gb_p[p] = gb_shards[64u + p].data();
    }

    // Overlap guard on encode (parity aliasing data -> LYNX_OVERLAP).
    {
        uint8_t* bad_p[16];
        for (uint32_t p = 0u; p < 16u; ++p) bad_p[p] = lin_p[p];
        bad_p[0] = lin_shards[0].data();
        std::vector<uint8_t> snap0 = lin_shards[0];
        CHECK(dft_encode(plan_lin, lin_d, bad_p, subpacket_bytes) == LYNX_OVERLAP);
        CHECK(lin_shards[0] == snap0);
    }

    CHECK(dft_encode(plan_lin, lin_d, lin_p, subpacket_bytes) == LYNX_SUCCESS);
    CHECK(dft_encode(plan_gb, gb_d, gb_p, subpacket_bytes) == LYNX_SUCCESS);

    for (uint32_t p = 0u; p < 16u; ++p) {
        const uint32_t gp = plan_gb.node_group[64u + p];
        for (uint32_t w = 0u; w < alpha; ++w) {
            const uint32_t phys = dft_phys_of_logical(plan_gb, gp, w);
            CHECK(memcmp(gb_shards[64u + p].data() + static_cast<size_t>(phys) * subpacket_bytes,
                         lin_shards[64u + p].data() + static_cast<size_t>(w) * subpacket_bytes,
                         subpacket_bytes) == 0);
        }
    }

    const uint8_t* lin_all[80];
    const uint8_t* gb_all[80];
    for (uint32_t i = 0u; i < 80u; ++i) {
        lin_all[i] = lin_shards[i].data();
        gb_all[i] = gb_shards[i].data();
    }
    CHECK(dft_verify(plan_lin, lin_all, subpacket_bytes) == LYNX_SUCCESS);
    CHECK(dft_verify(plan_gb, gb_all, subpacket_bytes) == LYNX_SUCCESS);

    char golden_hex[65];
    {
        Sha256 sha{};
        sha.init();
        for (uint32_t p = 0u; p < 16u; ++p) {
            sha.update(lin_shards[64u + p].data(), shard_bytes);
        }
        sha.final_hex(golden_hex);
        printf("  [%s] Golden parity SHA-256 (64+16, B=%zu): %s\n", label, subpacket_bytes, golden_hex);
        if (expected_golden_sha != nullptr) {
            CHECK(strcmp(golden_hex, expected_golden_sha) == 0);
        }
    }

    // Exhaustive 80/80 nullptr-poisoned single-node repairs on GRAY_BUCKET with Row-15 witness!
    std::vector<std::vector<const uint8_t*>> sub_ptrs(80u, std::vector<const uint8_t*>(alpha, nullptr));
    const uint8_t* const* helper_tbl[80];
    for (uint32_t i = 0u; i < 80u; ++i) helper_tbl[i] = sub_ptrs[i].data();
    std::vector<uint8_t> rec_shard(shard_bytes, 0u);

    for (uint32_t target = 0u; target < 80u; ++target) {
        DftHelperReadPlan hplans[80];
        uint32_t hcnt = 0u;
        size_t ext_used = 0u;
        uint64_t expected_read = 0u;
        CHECK(dft_plan_single_repair(plan_gb, target, hplans, gb_exts.data(), gb_exts.size(),
                                     &hcnt, &ext_used, &expected_read, nullptr) == LYNX_SUCCESS);

        for (uint32_t j = 0u; j < 80u; ++j) {
            memset(sub_ptrs[j].data(), 0, alpha * sizeof(const uint8_t*));
        }
        for (uint32_t hi = 0u; hi < hcnt; ++hi) {
            const uint32_t node = hplans[hi].node;
            for (uint32_t ei = 0u; ei < hplans[hi].extent_count; ++ei) {
                const DftExtent& ext = gb_exts[hplans[hi].extent_offset + ei];
                for (uint32_t p = ext.start_phys; p < static_cast<uint32_t>(ext.start_phys) + ext.count; ++p) {
                    sub_ptrs[node][p] = gb_shards[node].data() + static_cast<size_t>(p) * subpacket_bytes;
                }
            }
        }
        uint64_t actual_read = 0u;
        memset(rec_shard.data(), 0x55, shard_bytes);
        CHECK(dft_repair_single_subpackets(plan_gb, target, helper_tbl, rec_shard.data(),
                                           subpacket_bytes, true, &actual_read) == LYNX_SUCCESS);
        CHECK(actual_read == expected_read);
        CHECK(memcmp(rec_shard.data(), gb_shards[target].data(), shard_bytes) == 0);
    }

    // P0-2: Full LYNX_LAYOUT_LINEAR dft_plan_single_repair + nullptr-poisoned repair +
    // LYNX_STORAGE_TOO_SMALL zero-mutation check!
    {
        std::vector<DftExtent> lin_exts(dft_single_repair_max_extents(plan_lin));
        const uint32_t lin_targets[3] = {0u, plan_lin.group_start[1], 79u};
        for (uint32_t ti = 0u; ti < 3u; ++ti) {
            const uint32_t target = lin_targets[ti];
            DftHelperReadPlan hplans[80];
            memset(hplans, 0xAA, sizeof(hplans));
            DftExtent tiny_buf[4];
            memset(tiny_buf, 0x55, sizeof(tiny_buf));
            // Null extents_buf -> LYNX_INVALID_ARGUMENT; insufficient cap -> LYNX_STORAGE_TOO_SMALL;
            // overlapping output metadata -> LYNX_OVERLAP (all with ZERO mutation!).
            CHECK(dft_plan_single_repair(plan_lin, target, hplans, nullptr, 0u,
                                         nullptr, nullptr, nullptr, nullptr) == LYNX_INVALID_ARGUMENT);
            CHECK(hplans[0].node == 0xAAAAAAAAu);
            CHECK(dft_plan_single_repair(plan_lin, target, hplans, tiny_buf, 4u,
                                         nullptr, nullptr, nullptr, nullptr) == LYNX_STORAGE_TOO_SMALL);
            CHECK(hplans[0].node == 0xAAAAAAAAu && tiny_buf[0].start_phys == 0x5555u);
            CHECK(dft_plan_single_repair(plan_lin, target, hplans, lin_exts.data(), lin_exts.size(),
                                         &hplans[0].node, nullptr, nullptr, nullptr) == LYNX_OVERLAP);
            CHECK(hplans[0].node == 0xAAAAAAAAu);

            uint32_t hcnt = 0u;
            size_t ext_used = 0u;
            uint64_t expected_read = 0u;
            uint32_t max_ext = 0u;
            CHECK(dft_plan_single_repair(plan_lin, target, hplans, lin_exts.data(), lin_exts.size(),
                                         &hcnt, &ext_used, &expected_read, &max_ext) == LYNX_SUCCESS);
            const uint32_t a_star = plan_lin.node_group[target];
            if (a_star == 0u || a_star == g - 1u) {
                CHECK(max_ext == (alpha / 15u)); // 15 on G3, 225 on G4!
            } else {
                CHECK(max_ext == ((g == 3u) ? 1u : 15u)); // z_1==0 is 1 run on G3, 15 runs on G4!
            }
            CHECK(ext_used <= lin_exts.size());
            for (uint32_t j = 0u; j < 80u; ++j) {
                memset(sub_ptrs[j].data(), 0, alpha * sizeof(const uint8_t*));
            }
            for (uint32_t hi = 0u; hi < hcnt; ++hi) {
                const uint32_t node = hplans[hi].node;
                for (uint32_t ei = 0u; ei < hplans[hi].extent_count; ++ei) {
                    const DftExtent& ext = lin_exts[hplans[hi].extent_offset + ei];
                    for (uint32_t p = ext.start_phys; p < static_cast<uint32_t>(ext.start_phys) + ext.count; ++p) {
                        sub_ptrs[node][p] = lin_shards[node].data() + static_cast<size_t>(p) * subpacket_bytes;
                    }
                }
            }
            uint64_t actual_read = 0u;
            memset(rec_shard.data(), 0x55, shard_bytes);
            CHECK(dft_repair_single_subpackets(plan_lin, target, helper_tbl, rec_shard.data(),
                                               subpacket_bytes, true, &actual_read) == LYNX_SUCCESS);
            CHECK(actual_read == expected_read);
            CHECK(rec_shard == lin_shards[target]);
        }

        // Harmless in-place target_out == shards[target] succeeds, while overlapping survivor fails!
        std::vector<uint8_t> target0_inplace(shard_bytes, 0xCCu);
        const uint8_t* c_ptrs[80];
        for (uint32_t i = 0u; i < 80u; ++i) c_ptrs[i] = gb_shards[i].data();
        c_ptrs[0] = target0_inplace.data();
        CHECK(dft_repair_single(plan_gb, 0u, c_ptrs, target0_inplace.data(),
                                subpacket_bytes, true, nullptr) == LYNX_SUCCESS);
        CHECK(target0_inplace == gb_shards[0]);

        std::vector<uint8_t> surv1_copy = gb_shards[1];
        c_ptrs[1] = surv1_copy.data();
        CHECK(dft_repair_single(plan_gb, 0u, c_ptrs, surv1_copy.data(),
                                subpacket_bytes, true, nullptr) == LYNX_OVERLAP);
        CHECK(surv1_copy == gb_shards[1]);
    }

    // Row-15 Witness Corruption Detection + Zero-Mutation-on-Error + Same-Coset / Off-Hyperplane semantics!
    {
        const uint32_t target = 0u;
        const uint32_t bad_helper = 70u; // different beta^15 coset
        std::vector<uint8_t> corrupt_helper = gb_shards[bad_helper];
        const uint32_t phys0 = dft_phys_of_logical(plan_gb, plan_gb.node_group[bad_helper], 0u);
        corrupt_helper[static_cast<size_t>(phys0) * subpacket_bytes] ^= 0x5Au;

        const uint8_t* c_ptrs[80];
        for (uint32_t i = 0u; i < 80u; ++i) c_ptrs[i] = gb_shards[i].data();
        c_ptrs[bad_helper] = corrupt_helper.data();

        std::vector<uint8_t> sentinel(shard_bytes, 0xA7u);
        CHECK(dft_repair_single(plan_gb, target, c_ptrs, sentinel.data(),
                                subpacket_bytes, true, nullptr) == LYNX_INTEGRITY_FAILURE);
        for (uint8_t v : sentinel) CHECK(v == 0xA7u);

        // Verify same-coset helper (node 1, same beta^15 as target 0) has beta^15 == beta[0]^15
        // (documented Row-15 algebraic blind spot) and off-hyperplane w=1 (z_0=1) is not read on H_0.
        CHECK(plan_gb.beta_pow15[1] == plan_gb.beta_pow15[0]);
    }

    // Row-0 + Row-15 64-helper range repair across ALL 80/80 targets!
    for (uint32_t target = 0u; target < 80u; ++target) {
        const uint32_t excl_grp = (plan_gb.node_group[target] + 1u) % g;
        const uint32_t excl_node = plan_gb.group_start[excl_grp];
        const uint32_t w_test = (target * 17u) % alpha;
        const uint8_t* h_at_w[80];
        for (uint32_t j = 0u; j < 80u; ++j) {
            if (j == target || plan_gb.beta_pow15[j] == plan_gb.beta_pow15[excl_node]) {
                h_at_w[j] = nullptr;
            } else {
                const uint32_t phys = dft_phys_of_logical(plan_gb, plan_gb.node_group[j], w_test);
                h_at_w[j] = gb_shards[j].data() + static_cast<size_t>(phys) * subpacket_bytes;
            }
        }
        std::vector<uint8_t> out_w(subpacket_bytes, 0u);
        uint32_t used = 0u;
        CHECK(dft_range_repair_row0_15(plan_gb, target, excl_node, w_test, h_at_w,
                                       out_w.data(), subpacket_bytes, &used) == LYNX_SUCCESS);
        CHECK(used == 64u);
        const uint32_t t_phys = dft_phys_of_logical(plan_gb, plan_gb.node_group[target], w_test);
        CHECK(memcmp(out_w.data(), gb_shards[target].data() + static_cast<size_t>(t_phys) * subpacket_bytes,
                     subpacket_bytes) == 0);
    }

    // Spectral multi-disk MDS erasure decode + scratch/overlap/argument-order checks!
    std::vector<uint8_t> scratch(dft_scratch_bytes(plan_gb), 0u);
    {
        const uint32_t pat1[16] = {0, 1, 2, 15, 26, 27, 30, 40, 53, 54, 60, 63, 64, 70, 75, 79};
        const uint32_t pat2[16] = {64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79};
        const uint32_t pat3[8]  = {3, 19, 28, 45, 59, 64, 71, 78};
        const uint32_t* pats[3] = {pat1, pat2, pat3};
        const uint32_t plens[3] = {16u, 16u, 8u};

        for (uint32_t pi = 0u; pi < 3u; ++pi) {
            std::vector<std::vector<uint8_t>> work = gb_shards;
            uint8_t* wptrs[80];
            for (uint32_t i = 0u; i < 80u; ++i) wptrs[i] = work[i].data();
            for (uint32_t i = 0u; i < plens[pi]; ++i) {
                memset(work[pats[pi][i]].data(), 0xEE, shard_bytes);
            }
            CHECK(dft_decode_erasures(plan_gb, wptrs, pats[pi], plens[pi], subpacket_bytes,
                                      scratch.data(), scratch.size()) == LYNX_SUCCESS);
            for (uint32_t i = 0u; i < 80u; ++i) {
                CHECK(work[i] == gb_shards[i]);
            }
        }

        // Canonical error codes: null erasure_pos before >r; too-small scratch; scratch overlaps shard!
        std::vector<std::vector<uint8_t>> work = gb_shards;
        uint8_t* wptrs[80];
        for (uint32_t i = 0u; i < 80u; ++i) wptrs[i] = work[i].data();
        CHECK(dft_decode_erasures(plan_gb, wptrs, nullptr, 17u, subpacket_bytes,
                                  scratch.data(), scratch.size()) == LYNX_INVALID_ARGUMENT);
        CHECK(dft_decode_erasures(plan_gb, wptrs, pat3, 8u, subpacket_bytes,
                                  scratch.data(), scratch.size() - 1u) == LYNX_WORKSPACE_TOO_SMALL);
        // Scratch overlaps shard[0] -> LYNX_OVERLAP, ZERO mutation of shard[0]!
        {
            std::vector<uint8_t> big(scratch.size() + shard_bytes, 0x33u);
            wptrs[0] = big.data();
            CHECK(dft_decode_erasures(plan_gb, wptrs, pat3, 8u, subpacket_bytes,
                                      big.data(), scratch.size()) == LYNX_OVERLAP);
            for (uint8_t v : big) CHECK(v == 0x33u);
            wptrs[0] = work[0].data();
        }

        // Final-lane corruption on |E|=8 (multi-lane atomicity when B >= 2) -> ZERO mutation!
        work = gb_shards;
        for (uint32_t i = 0u; i < 80u; ++i) wptrs[i] = work[i].data();
        work[0][subpacket_bytes - 1u] ^= 0x11u; // corrupt ONLY final lane!
        for (uint32_t i = 0u; i < 8u; ++i) memset(work[pat3[i]].data(), 0xDD, shard_bytes);
        std::vector<std::vector<uint8_t>> snap = work;
        CHECK(dft_decode_erasures(plan_gb, wptrs, pat3, 8u, subpacket_bytes,
                                  scratch.data(), scratch.size()) == LYNX_INTEGRITY_FAILURE);
        for (uint32_t i = 0u; i < 80u; ++i) CHECK(work[i] == snap[i]);
    }

    // Spectral GRS BDD (2e + s <= 16) + (e=8, s=0) + (e=8, s=1 -> R+1) + sentinel non-mutation!
    {
        std::vector<std::vector<uint8_t>> work = gb_shards;
        const uint32_t eras[8] = {1u, 17u, 29u, 42u, 55u, 64u, 72u, 79u};
        const uint32_t errs[4] = {0u, 25u, 50u, 70u};
        for (uint32_t i = 0u; i < 8u; ++i) memset(work[eras[i]].data(), 0xCC, shard_bytes);
        work[errs[0]][0] ^= 0x01u;
        work[errs[1]][shard_bytes - 1u] ^= 0x80u;
        work[errs[2]][(alpha / 2u) * subpacket_bytes] ^= 0x5Au;
        for (size_t b = 0u; b < shard_bytes; b += 17u) work[errs[3]][b] ^= 0x3Cu;

        uint8_t* wptrs[80];
        for (uint32_t i = 0u; i < 80u; ++i) wptrs[i] = work[i].data();
        uint32_t found_pos[16], found_cnt = 0u;
        CHECK(dft_decode_bdd(plan_gb, wptrs, eras, 8u, subpacket_bytes,
                             scratch.data(), scratch.size(), found_pos, &found_cnt) == LYNX_SUCCESS);
        CHECK(found_cnt == 4u);
        for (uint32_t i = 0u; i < 4u; ++i) CHECK(found_pos[i] == errs[i]);
        for (uint32_t i = 0u; i < 80u; ++i) CHECK(work[i] == gb_shards[i]);

        // Max pure-error (e=8, s=0).
        const uint32_t errs8[8] = {0u, 12u, 24u, 36u, 48u, 60u, 68u, 79u};
        for (uint32_t i = 0u; i < 8u; ++i) work[errs8[i]][i % shard_bytes] ^= static_cast<uint8_t>(0x11u * (i + 1u));
        CHECK(dft_decode_bdd(plan_gb, wptrs, nullptr, 0u, subpacket_bytes,
                             scratch.data(), scratch.size(), found_pos, &found_cnt) == LYNX_SUCCESS);
        CHECK(found_cnt == 8u);
        for (uint32_t i = 0u; i < 8u; ++i) CHECK(found_pos[i] == errs8[i]);
        for (uint32_t i = 0u; i < 80u; ++i) CHECK(work[i] == gb_shards[i]);

        // Exact R+1 boundary: (e=8, s=1 -> 2*8 + 1 = 17 > 16) -> LYNX_UNCORRECTABLE, ZERO mutation!
        const uint32_t era1[1] = {5u};
        memset(work[5u].data(), 0x77, shard_bytes);
        for (uint32_t i = 0u; i < 8u; ++i) work[errs8[i]][subpacket_bytes - 1u] ^= 0x22u;
        std::vector<std::vector<uint8_t>> snap17 = work;
        for (uint32_t i = 0u; i < 16u; ++i) found_pos[i] = 0xCAFEBABEu;
        found_cnt = 123u;
        CHECK(dft_decode_bdd(plan_gb, wptrs, era1, 1u, subpacket_bytes,
                             scratch.data(), scratch.size(), found_pos, &found_cnt) == LYNX_UNCORRECTABLE);
        CHECK(found_cnt == 123u);
        for (uint32_t i = 0u; i < 16u; ++i) CHECK(found_pos[i] == 0xCAFEBABEu);
        for (uint32_t i = 0u; i < 80u; ++i) CHECK(work[i] == snap17[i]);
    }

    printf("[PASS] 2. %s (g=%u, alpha=%u, max_ext=%u, 80/80 GB + LINEAR repairs, witness, 64-helper range, MDS, BDD)\n",
           label, g, alpha, global_max_ext);
    return 0;
}

int test_dft_boundary_geometries() {
    // P2-1: Boundary geometries G3 30+15 / 60+30 and G4 45+15 / 90+30!
    struct Case { LynxProfile prof; uint32_t k; uint32_t r; };
    const Case cases[4] = {
        {static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_DFT_G3), 30u, 15u},
        {static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_DFT_G3), 60u, 30u},
        {static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_DFT_G4), 45u, 15u},
        {static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_DFT_G4), 90u, 30u},
    };
    Rng rng(0x201202Bu);
    for (uint32_t ci = 0u; ci < 4u; ++ci) {
        DftPlan plan{};
        CHECK(dft_plan_init(&plan, cases[ci].prof, cases[ci].k, cases[ci].r,
                            static_cast<LynxLayout>(LYNX_LAYOUT_GRAY_BUCKET)) == LYNX_SUCCESS);
        CHECK(plan.has_witness == (cases[ci].r >= 16u));
        std::vector<std::vector<uint8_t>> sh(plan.n, std::vector<uint8_t>(plan.alpha, 0u));
        for (uint32_t d = 0u; d < plan.k; ++d) rng.fill_bytes(sh[d].data(), plan.alpha);
        std::vector<const uint8_t*> dp(plan.k);
        std::vector<uint8_t*> pp(plan.r);
        std::vector<const uint8_t*> all_ro(plan.n);
        std::vector<uint8_t*> all_rw(plan.n);
        for (uint32_t d = 0u; d < plan.k; ++d) dp[d] = sh[d].data();
        for (uint32_t p = 0u; p < plan.r; ++p) pp[p] = sh[plan.k + p].data();
        for (uint32_t i = 0u; i < plan.n; ++i) { all_ro[i] = sh[i].data(); all_rw[i] = sh[i].data(); }
        CHECK(dft_encode(plan, dp.data(), pp.data(), 1u) == LYNX_SUCCESS);
        CHECK(dft_verify(plan, all_ro.data(), 1u) == LYNX_SUCCESS);

        std::vector<uint8_t> rec(plan.alpha, 0u);
        CHECK(dft_repair_single(plan, 0u, all_ro.data(), rec.data(), 1u, plan.has_witness, nullptr) == LYNX_SUCCESS);
        CHECK(rec == sh[0]);
        CHECK(dft_repair_single(plan, plan.n - 1u, all_ro.data(), rec.data(), 1u, plan.has_witness, nullptr) == LYNX_SUCCESS);
        CHECK(rec == sh[plan.n - 1u]);

        // Test full R/2 pure-error BDD on G3 60+30 (e=15!) and MDS erasure decode on all 4!
        std::vector<uint8_t> scratch(dft_scratch_bytes(plan), 0u);
        std::vector<std::vector<uint8_t>> work = sh;
        for (uint32_t i = 0u; i < plan.n; ++i) all_rw[i] = work[i].data();
        if (cases[ci].prof == static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_DFT_G3) && cases[ci].r == 30u) {
            uint32_t errs15[15];
            for (uint32_t i = 0u; i < 15u; ++i) {
                errs15[i] = i * 5u + 1u;
                work[errs15[i]][i * 7u] ^= static_cast<uint8_t>(0xA0u + i);
            }
            uint32_t fp[30], fc = 0u;
            CHECK(dft_decode_bdd(plan, all_rw.data(), nullptr, 0u, 1u,
                                 scratch.data(), scratch.size(), fp, &fc) == LYNX_SUCCESS);
            CHECK(fc == 15u);
            for (uint32_t i = 0u; i < 15u; ++i) CHECK(fp[i] == errs15[i]);
            for (uint32_t i = 0u; i < plan.n; ++i) CHECK(work[i] == sh[i]);
        } else {
            uint32_t eras[30];
            for (uint32_t i = 0u; i < plan.r; ++i) {
                eras[i] = (i * 3u) % plan.n;
                memset(work[eras[i]].data(), 0x99, plan.alpha);
            }
            CHECK(dft_decode_erasures(plan, all_rw.data(), eras, plan.r, 1u,
                                      scratch.data(), scratch.size()) == LYNX_SUCCESS);
            for (uint32_t i = 0u; i < plan.n; ++i) CHECK(work[i] == sh[i]);
        }
    }
    printf("[PASS] 2b. DFT boundary geometries (G3 30+15 & 60+30 e=15 BDD; G4 45+15 & 90+30)\n");
    return 0;
}

int test_pfa15_exact() {
    Rng rng(0x151515u);
    for (int t = 0; t < 50; ++t) {
        uint8_t v[15], got[15], naive[15], back[15];
        rng.fill_bytes(v, 15u);
        dft_pfa15_fwd(v, got);
        for (uint32_t k = 0u; k < 15u; ++k) {
            uint8_t acc = 0u;
            for (uint32_t n = 0u; n < 15u; ++n) {
                acc = static_cast<uint8_t>(acc ^ gf8_mul(v[n], gf8_pow(kGf8Omega15, (n * k) % 15u)));
            }
            naive[k] = acc;
        }
        CHECK(memcmp(got, naive, 15u) == 0);
        dft_pfa15_inv(got, back);
        CHECK(memcmp(back, v, 15u) == 0);
    }
    std::vector<uint8_t> v3(kDftAlphaG4), f3(kDftAlphaG4), b3(kDftAlphaG4);
    rng.fill_bytes(v3.data(), v3.size());
    dft_nd_fwd(3u, v3.data(), f3.data());
    dft_nd_inv(3u, f3.data(), b3.data());
    CHECK(v3 == b3);
    // Out-of-range dims guard must safely no-op without mutating outputs.
    std::vector<uint8_t> f3_snap = f3;
    std::vector<uint8_t> b3_snap = b3;
    dft_nd_fwd(4u, v3.data(), f3.data());
    dft_nd_inv(1u, v3.data(), b3.data());
    CHECK(f3 == f3_snap && b3 == b3_snap);
    return 0;
}

// ============================================================================
// 3. Profiles 211 (F2_255), 212 (F2_257), 213 (F2_4369)
// ============================================================================
int test_cyclic_f2_minimal_and_crt() {
    // Frozen ARCHITECTURE.md §2.2.2 minimal wire vector (K=1, R=2, p=257).
    {
        F2Plan plan{};
        CHECK(f2_plan_init(&plan, static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_F2_257), 1u, 2u) == LYNX_SUCCESS);
        std::vector<uint8_t> d0(256u, 0u);
        d0[0] = 0x01u;
        std::vector<uint8_t> p0(256u, 0u), p1(256u, 0u);
        const uint8_t* dp[1] = {d0.data()};
        uint8_t* pp[2] = {p0.data(), p1.data()};
        std::vector<uint8_t> scratch(f2_scratch_bytes(plan), 0u);
        CHECK(f2_encode(plan, dp, pp, 1u, scratch.data(), scratch.size()) == LYNX_SUCCESS);
        CHECK(p0[0] == 0x00u);
        for (uint32_t u = 1u; u < 256u; ++u) CHECK(p0[u] == 0x01u);
        for (uint32_t u = 0u; u < 256u; ++u) CHECK(p1[u] == 0x01u);
        const uint8_t* all[3] = {d0.data(), p0.data(), p1.data()};
        CHECK(f2_verify(plan, all, 1u) == LYNX_SUCCESS);
    }

    // P2-1: Complementary CRT-orbit BDD test across ALL THREE profiles (211, 212, 213):
    // Inject m(Z) on node 0 and q(Z) = Phi_p(Z)/m(Z) on node 1 -> every primitive bin sees
    // <= 1 error, yet true physical error count is 2: R=4 MUST correct both, R=2 MUST reject!
    struct CrtCase { LynxProfile prof; uint32_t m_mask; uint32_t m_deg; };
    const CrtCase crt_cases[3] = {
        {static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_F2_255),  0x11Du,   8u},
        {static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_F2_257),  0x16FEDu, 16u},
        {static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_F2_4369), 0x1AB8Fu, 16u},
    };
    for (uint32_t ci = 0u; ci < 3u; ++ci) {
        F2Plan p4{}, p2{};
        CHECK(f2_plan_init(&p4, crt_cases[ci].prof, 4u, 4u) == LYNX_SUCCESS);
        CHECK(f2_plan_init(&p2, crt_cases[ci].prof, 4u, 2u) == LYNX_SUCCESS);
        const uint32_t alpha = p4.alpha;

        // Build Phi_p(Z) from p4.phi_bits and exact-divide by m(Z) in F_2[Z].
        std::vector<uint8_t> rem(alpha + 1u, 0u);
        rem[alpha] = 1u;
        for (uint32_t i = 0u; i < alpha; ++i) {
            if (((p4.phi_bits[i >> 6u] >> (i & 63u)) & uint64_t{1u}) != 0u) rem[i] = 1u;
        }
        std::vector<uint8_t> m_poly(alpha, 0u);
        for (uint32_t i = 0u; i <= crt_cases[ci].m_deg; ++i) {
            m_poly[i] = static_cast<uint8_t>((crt_cases[ci].m_mask >> i) & 1u);
        }
        std::vector<uint8_t> q_poly(alpha, 0u);
        const uint32_t md = crt_cases[ci].m_deg;
        for (int32_t d = static_cast<int32_t>(alpha); d >= static_cast<int32_t>(md); --d) {
            if (rem[static_cast<uint32_t>(d)] == 0u) continue;
            const uint32_t sh = static_cast<uint32_t>(d) - md;
            q_poly[sh] = 1u;
            for (uint32_t j = 0u; j <= md; ++j) {
                if (m_poly[j] != 0u) rem[sh + j] ^= 1u;
            }
        }
        for (uint32_t i = 0u; i < md; ++i) CHECK(rem[i] == 0u); // Exact divisor verified!

        // R=4: zero codeword + m(Z) on node 0 + q(Z) on node 1 -> recovers BOTH nodes!
        std::vector<std::vector<uint8_t>> sh4(8u, std::vector<uint8_t>(alpha, 0u));
        sh4[0] = m_poly;
        sh4[1] = q_poly;
        uint8_t* w4[8];
        for (uint32_t i = 0u; i < 8u; ++i) w4[i] = sh4[i].data();
        std::vector<uint8_t> scr4(f2_scratch_bytes(p4), 0u);
        uint32_t fp[8], fc = 0u;
        CHECK(f2_decode_bdd(p4, w4, nullptr, 0u, 1u, scr4.data(), scr4.size(), fp, &fc) == LYNX_SUCCESS);
        CHECK(fc == 2u && fp[0] == 0u && fp[1] == 1u);
        for (uint32_t i = 0u; i < 8u; ++i) {
            for (uint8_t v : sh4[i]) CHECK(v == 0u);
        }

        // R=2: same complementary 2-node error -> every bin sees <=1 error, union has |F*|=2 (2*2=4>2)
        // -> MUST return LYNX_UNCORRECTABLE with ZERO mutation!
        std::vector<std::vector<uint8_t>> sh2(6u, std::vector<uint8_t>(alpha, 0u));
        sh2[0] = m_poly;
        sh2[1] = q_poly;
        std::vector<std::vector<uint8_t>> snap2 = sh2;
        uint8_t* w2[6];
        for (uint32_t i = 0u; i < 6u; ++i) w2[i] = sh2[i].data();
        std::vector<uint8_t> scr2(f2_scratch_bytes(p2), 0u);
        for (uint32_t i = 0u; i < 8u; ++i) fp[i] = 0xBEEFCAFEu;
        fc = 88u;
        CHECK(f2_decode_bdd(p2, w2, nullptr, 0u, 1u, scr2.data(), scr2.size(), fp, &fc) == LYNX_UNCORRECTABLE);
        CHECK(fc == 88u);
        for (uint32_t i = 0u; i < 8u; ++i) CHECK(fp[i] == 0xBEEFCAFEu);
        for (uint32_t i = 0u; i < 6u; ++i) CHECK(sh2[i] == snap2[i]);
    }

    // Max-N and R=1 boundary geometries (N=255 for 211, N=256 for 212/213).
    {
        struct BndCase { LynxProfile prof; uint32_t k; uint32_t r; };
        const BndCase bnds[3] = {
            {static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_F2_255),  254u, 1u},
            {static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_F2_257),  255u, 1u},
            {static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_F2_4369), 255u, 1u},
        };
        Rng rng(0x211213u);
        for (uint32_t bi = 0u; bi < 3u; ++bi) {
            F2Plan plan{};
            CHECK(f2_plan_init(&plan, bnds[bi].prof, bnds[bi].k, bnds[bi].r) == LYNX_SUCCESS);
            const size_t sub_b = (bnds[bi].prof == static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_F2_4369)) ? 3u : 1u;
            const size_t sh_b = static_cast<size_t>(plan.alpha) * sub_b;
            std::vector<std::vector<uint8_t>> sh(plan.n, std::vector<uint8_t>(sh_b, 0u));
            for (uint32_t d = 0u; d < plan.k; ++d) rng.fill_bytes(sh[d].data(), sh_b);
            std::vector<const uint8_t*> dp(plan.k);
            uint8_t* pp[1] = {sh[plan.k].data()};
            std::vector<const uint8_t*> all_ro(plan.n);
            for (uint32_t d = 0u; d < plan.k; ++d) dp[d] = sh[d].data();
            for (uint32_t i = 0u; i < plan.n; ++i) all_ro[i] = sh[i].data();
            std::vector<uint8_t> scr(f2_scratch_bytes(plan), 0u);
            CHECK(f2_encode(plan, dp.data(), pp, sub_b, scr.data(), scr.size()) == LYNX_SUCCESS);
            CHECK(f2_verify(plan, all_ro.data(), sub_b) == LYNX_SUCCESS);
            // Single-erasure decode on N=255/256 with R=1 (and odd B=3 on 213!).
            std::vector<uint8_t> orig_last = sh[plan.k - 1u];
            memset(sh[plan.k - 1u].data(), 0x55, sh_b);
            std::vector<uint8_t*> rw(plan.n);
            for (uint32_t i = 0u; i < plan.n; ++i) rw[i] = sh[i].data();
            const uint32_t e1[1] = {plan.k - 1u};
            CHECK(f2_decode_erasures(plan, rw.data(), e1, 1u, sub_b, scr.data(), scr.size()) == LYNX_SUCCESS);
            CHECK(sh[plan.k - 1u] == orig_last);
        }
    }

    printf("[PASS] 3a. F2 minimal golden vector, complementary CRT-orbit BDD (211/212/213), max-N (255/256) & odd-B 4369\n");
    return 0;
}

int test_cyclic_f2_profile(LynxProfile profile, const char* label,
                           size_t subpacket_bytes,
                           const uint32_t* adv_erased_data, uint32_t adv_data_cnt,
                           const uint32_t* adv_surv_par, uint32_t adv_par_cnt,
                           const char* expected_golden_sha) {
    F2Plan plan{};
    CHECK(f2_plan_init(&plan, profile, 64u, 16u) == LYNX_SUCCESS);

    // Canonical wire validation codes.
    CHECK(f2_validate_config(profile, 64u, 16u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_AUTO),
                             64u * plan.alpha) == LYNX_SUCCESS);
    CHECK(f2_validate_config(profile, 64u, 16u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_LINEAR),
                             64u * plan.alpha) == LYNX_SUCCESS);
    CHECK(f2_validate_config(profile + 0x10000u, 64u, 16u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_LINEAR),
                             0u) == LYNX_UNSUPPORTED);
    CHECK(f2_validate_config(profile, 64u, 16u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_GRAY_BUCKET),
                             0u) == LYNX_UNSUPPORTED);
    // Combined invalid geometry + unsupported layout must match lynx_wire.cpp (geometry first!).
    CHECK(f2_validate_config(profile, 64u, 16u, 1u, static_cast<LynxLayout>(LYNX_LAYOUT_GRAY_BUCKET),
                             0u) == LYNX_INVALID_GEOMETRY);
    CHECK(f2_validate_config(profile, 64u, 16u, 1u, static_cast<LynxLayout>(LYNX_LAYOUT_LINEAR),
                             0u) == LYNX_INVALID_GEOMETRY);
    CHECK(f2_validate_config(profile, 64u, 16u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_LINEAR),
                             64u * plan.alpha - 1u) == LYNX_INVALID_SIZE);
    if (profile == static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_F2_255)) {
        CHECK(f2_validate_config(profile, 240u, 16u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_LINEAR),
                                 0u) == LYNX_INVALID_GEOMETRY);
    } else {
        CHECK(f2_validate_config(profile, 240u, 16u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_LINEAR),
                                 0u) == LYNX_SUCCESS);
        CHECK(f2_validate_config(profile, 241u, 16u, 0u, static_cast<LynxLayout>(LYNX_LAYOUT_LINEAR),
                                 0u) == LYNX_INVALID_GEOMETRY);
    }

    // Overflow preflight checks (including SIZE_MAX which previously wrapped (sub+1)/2 to 0!).
    {
        const uint8_t* dummy_d[64] = {};
        uint8_t* dummy_p[16] = {};
        const uint8_t* dummy_all[80] = {};
        uint8_t* dummy_rw[80] = {};
        uint8_t dummy_byte = 0u;
        uint32_t ecnt = 55u;
        CHECK(f2_verify(plan, dummy_all, SIZE_MAX) == LYNX_OVERFLOW);
        CHECK(f2_verify(plan, dummy_all, (SIZE_MAX / plan.alpha) + 1u) == LYNX_OVERFLOW);
        CHECK(f2_encode(plan, dummy_d, dummy_p, SIZE_MAX, nullptr, 0u) == LYNX_OVERFLOW);
        CHECK(f2_repair_single(plan, 0u, dummy_all, &dummy_byte, SIZE_MAX, nullptr) == LYNX_OVERFLOW);
        CHECK(f2_decode_erasures(plan, dummy_rw, nullptr, 1u, SIZE_MAX, nullptr, 0u) == LYNX_OVERFLOW);
        CHECK(f2_decode_bdd(plan, dummy_rw, nullptr, 0u, SIZE_MAX, nullptr, 0u, nullptr, &ecnt) == LYNX_OVERFLOW);
        CHECK(ecnt == 55u);
    }

    const size_t shard_bytes = static_cast<size_t>(plan.alpha) * subpacket_bytes;
    Rng rng(static_cast<uint64_t>(profile) * 0x10001ULL + 0x6416ULL);
    std::vector<std::vector<uint8_t>> shards(80u, std::vector<uint8_t>(shard_bytes, 0u));
    for (uint32_t d = 0u; d < 64u; ++d) rng.fill_bytes(shards[d].data(), shard_bytes);

    const uint8_t* dp[64];
    uint8_t* pp[16];
    const uint8_t* all_ro[80];
    for (uint32_t d = 0u; d < 64u; ++d) dp[d] = shards[d].data();
    for (uint32_t p = 0u; p < 16u; ++p) pp[p] = shards[64u + p].data();
    for (uint32_t i = 0u; i < 80u; ++i) all_ro[i] = shards[i].data();

    std::vector<uint8_t> scratch(f2_scratch_bytes(plan), 0u);
    CHECK(f2_encode(plan, dp, pp, subpacket_bytes, scratch.data(), scratch.size() - 1u) == LYNX_WORKSPACE_TOO_SMALL);
    CHECK(f2_encode(plan, dp, pp, subpacket_bytes, scratch.data(), scratch.size()) == LYNX_SUCCESS);
    CHECK(f2_verify(plan, all_ro, subpacket_bytes) == LYNX_SUCCESS);

    char golden_hex[65];
    {
        Sha256 sha{};
        sha.init();
        for (uint32_t p = 0u; p < 16u; ++p) sha.update(shards[64u + p].data(), shard_bytes);
        sha.final_hex(golden_hex);
        printf("  [%s] Golden parity SHA-256 (64+16, B=%zu): %s\n", label, subpacket_bytes, golden_hex);
        if (expected_golden_sha != nullptr) {
            CHECK(strcmp(golden_hex, expected_golden_sha) == 0);
        }
    }

    // P0-FIX-1 Adversarial Mixed-Loss 16-Erasure Counterexample + scratch overlap check!
    {
        uint32_t eras[16];
        uint32_t ec = 0u;
        for (uint32_t i = 0u; i < adv_data_cnt; ++i) eras[ec++] = adv_erased_data[i];
        for (uint32_t p = 0u; p < 16u; ++p) {
            bool surv = false;
            for (uint32_t j = 0u; j < adv_par_cnt; ++j) {
                if (adv_surv_par[j] == p) surv = true;
            }
            if (!surv) eras[ec++] = 64u + p;
        }
        CHECK(ec == 16u);
        std::vector<std::vector<uint8_t>> work = shards;
        uint8_t* wptrs[80];
        for (uint32_t i = 0u; i < 80u; ++i) wptrs[i] = work[i].data();
        for (uint32_t i = 0u; i < 16u; ++i) memset(work[eras[i]].data(), 0xFA, shard_bytes);

        CHECK(f2_decode_erasures(plan, wptrs, nullptr, 17u, subpacket_bytes,
                                 scratch.data(), scratch.size()) == LYNX_INVALID_ARGUMENT);
        CHECK(f2_decode_erasures(plan, wptrs, eras, 16u, subpacket_bytes,
                                 scratch.data(), scratch.size() - 1u) == LYNX_WORKSPACE_TOO_SMALL);
        // Scratch overlaps shard -> LYNX_OVERLAP, ZERO mutation!
        {
            std::vector<uint8_t> big(scratch.size() + shard_bytes, 0x44u);
            wptrs[eras[0]] = big.data();
            CHECK(f2_decode_erasures(plan, wptrs, eras, 16u, subpacket_bytes,
                                      big.data(), scratch.size()) == LYNX_OVERLAP);
            for (uint8_t v : big) CHECK(v == 0x44u);
            wptrs[eras[0]] = work[eras[0]].data();
        }

        CHECK(f2_decode_erasures(plan, wptrs, eras, 16u, subpacket_bytes,
                                 scratch.data(), scratch.size()) == LYNX_SUCCESS);
        for (uint32_t i = 0u; i < 80u; ++i) CHECK(work[i] == shards[i]);
    }

    // Sub-K direct coefficient-access single-node repair with strict nullptr poisoning!
    {
        std::vector<std::vector<const uint8_t*>> sub_ptrs(80u, std::vector<const uint8_t*>(plan.alpha, nullptr));
        const uint8_t* const* helper_tbl[80];
        for (uint32_t i = 0u; i < 80u; ++i) helper_tbl[i] = sub_ptrs[i].data();
        std::vector<uint8_t> mask(plan.alpha, 0u);
        std::vector<uint8_t> rec_shard(shard_bytes, 0u);

        const uint32_t targets_4369[6] = {0u, 1u, 33u, 63u, 64u, 79u};
        const uint32_t t_count = (plan.p == 4369u) ? 6u : 80u;
        for (uint32_t ti = 0u; ti < t_count; ++ti) {
            const uint32_t target = (plan.p == 4369u) ? targets_4369[ti] : ti;
            uint64_t expected_read = 0u;
            for (uint32_t j = 0u; j < 80u; ++j) {
                memset(sub_ptrs[j].data(), 0, plan.alpha * sizeof(const uint8_t*));
                if (j == target) continue;
                uint32_t h_cnt = 0u;
                CHECK(f2_single_repair_helper_mask(plan, target, j, mask.data(), &h_cnt) == LYNX_SUCCESS);
                if (plan.p == 257u) CHECK(h_cnt == 192u);
                expected_read += h_cnt;
                for (uint32_t u = 0u; u < plan.alpha; ++u) {
                    if (mask[u] != 0u) {
                        sub_ptrs[j][u] = shards[j].data() + static_cast<size_t>(u) * subpacket_bytes;
                    }
                }
            }
            uint64_t actual_read = 0u;
            memset(rec_shard.data(), 0x55, shard_bytes);
            CHECK(f2_repair_single_subpackets(plan, target, helper_tbl, rec_shard.data(),
                                              subpacket_bytes, &actual_read) == LYNX_SUCCESS);
            CHECK(actual_read == expected_read);
            if (plan.p == 257u) {
                CHECK(actual_read == 79u * 192u);
            } else if (plan.p == 255u) {
                CHECK(actual_read >= 7584u && actual_read <= 7824u);
            } else {
                CHECK(actual_read == 39u * 4096u + 40u * 2087u);
            }
            CHECK(rec_shard == shards[target]);
        }

        // Contiguous wrapper + harmless in-place target_out == shards[target] check.
        uint64_t wrap_read = 0u;
        std::vector<uint8_t> target0_inplace(shard_bytes, 0xDDu);
        const uint8_t* inpl_ro[80];
        for (uint32_t i = 0u; i < 80u; ++i) inpl_ro[i] = shards[i].data();
        inpl_ro[0] = target0_inplace.data();
        CHECK(f2_repair_single(plan, 0u, inpl_ro, target0_inplace.data(), subpacket_bytes, &wrap_read) == LYNX_SUCCESS);
        CHECK(target0_inplace == shards[0]);
        memset(rec_shard.data(), 0x55, shard_bytes);
        CHECK(f2_repair_single(plan, 79u, all_ro, rec_shard.data(), subpacket_bytes, &wrap_read) == LYNX_SUCCESS);
        CHECK(rec_shard == shards[79]);
    }

    // Odd subpacket_bytes=3 test on p=257.
    if (plan.p == 257u) {
        const size_t odd_b = 3u;
        const size_t odd_sh = 256u * odd_b;
        std::vector<std::vector<uint8_t>> osh(80u, std::vector<uint8_t>(odd_sh, 0u));
        for (uint32_t d = 0u; d < 64u; ++d) rng.fill_bytes(osh[d].data(), odd_sh);
        const uint8_t* odp[64];
        uint8_t* opp[16];
        const uint8_t* oall[80];
        uint8_t* ow[80];
        for (uint32_t d = 0u; d < 64u; ++d) odp[d] = osh[d].data();
        for (uint32_t p = 0u; p < 16u; ++p) opp[p] = osh[64u + p].data();
        for (uint32_t i = 0u; i < 80u; ++i) { oall[i] = osh[i].data(); ow[i] = osh[i].data(); }
        CHECK(f2_encode(plan, odp, opp, odd_b, scratch.data(), scratch.size()) == LYNX_SUCCESS);
        CHECK(f2_verify(plan, oall, odd_b) == LYNX_SUCCESS);
        std::vector<uint8_t> orig12 = osh[12];
        osh[12][2u] ^= 0x80u;
        uint32_t fp[16], fc = 0u;
        CHECK(f2_decode_bdd(plan, ow, nullptr, 0u, odd_b, scratch.data(), scratch.size(), fp, &fc) == LYNX_SUCCESS);
        CHECK(fc == 1u && fp[0] == 12u && osh[12] == orig12);
    }

    // Spectral GRS BDD (2e + s <= 16) + uncorrectable zero-mutation & sentinel non-mutation!
    {
        std::vector<std::vector<uint8_t>> work = shards;
        const uint32_t eras[6] = {2u, 18u, 44u, 64u, 71u, 78u};
        const uint32_t errs[5] = {0u, 11u, 33u, 52u, 75u};
        for (uint32_t i = 0u; i < 6u; ++i) memset(work[eras[i]].data(), 0xCC, shard_bytes);
        work[errs[0]][0] ^= 0x01u;
        work[errs[1]][shard_bytes - 1u] ^= 0x40u;
        work[errs[2]][(plan.alpha / 3u) * subpacket_bytes] ^= 0xAAu;
        work[errs[3]][(plan.alpha / 2u) * subpacket_bytes] ^= 0x55u;
        work[errs[4]][1u] ^= 0xFFu;

        uint8_t* wptrs[80];
        for (uint32_t i = 0u; i < 80u; ++i) wptrs[i] = work[i].data();
        uint32_t found_pos[16], found_cnt = 0u;
        CHECK(f2_decode_bdd(plan, wptrs, eras, 6u, subpacket_bytes,
                            scratch.data(), scratch.size(), found_pos, &found_cnt) == LYNX_SUCCESS);
        CHECK(found_cnt == 5u);
        for (uint32_t i = 0u; i < 5u; ++i) CHECK(found_pos[i] == errs[i]);
        for (uint32_t i = 0u; i < 80u; ++i) CHECK(work[i] == shards[i]);

        // Uncorrectable: 6 errors + 6 erasures = 18 > 16 on FINAL lane -> LYNX_UNCORRECTABLE, ZERO mutation!
        for (uint32_t i = 0u; i < 5u; ++i) work[errs[i]][subpacket_bytes - 1u] ^= 0x03u;
        work[7u][subpacket_bytes - 1u] ^= 0x04u;
        for (uint32_t i = 0u; i < 6u; ++i) memset(work[eras[i]].data(), 0x99, shard_bytes);
        std::vector<std::vector<uint8_t>> snap = work;
        for (uint32_t i = 0u; i < 16u; ++i) found_pos[i] = 0x12345678u;
        found_cnt = 77u;
        CHECK(f2_decode_bdd(plan, wptrs, eras, 6u, subpacket_bytes,
                            scratch.data(), scratch.size(), found_pos, &found_cnt) == LYNX_UNCORRECTABLE);
        CHECK(found_cnt == 77u);
        for (uint32_t i = 0u; i < 16u; ++i) CHECK(found_pos[i] == 0x12345678u);
        for (uint32_t i = 0u; i < 80u; ++i) CHECK(work[i] == snap[i]);
    }

    // Multi-lane (B=4 -> 2 GF(2^16) lanes) final-lane atomicity test for 212/213!
    if (plan.field_bits == 16u) {
        const size_t b4 = 4u;
        const size_t sh4_b = static_cast<size_t>(plan.alpha) * b4;
        std::vector<std::vector<uint8_t>> sh4(80u, std::vector<uint8_t>(sh4_b, 0u));
        for (uint32_t d = 0u; d < 64u; ++d) rng.fill_bytes(sh4[d].data(), sh4_b);
        const uint8_t* dp4[64];
        uint8_t* pp4[16];
        uint8_t* w4[80];
        for (uint32_t d = 0u; d < 64u; ++d) dp4[d] = sh4[d].data();
        for (uint32_t p = 0u; p < 16u; ++p) pp4[p] = sh4[64u + p].data();
        for (uint32_t i = 0u; i < 80u; ++i) w4[i] = sh4[i].data();
        CHECK(f2_encode(plan, dp4, pp4, b4, scratch.data(), scratch.size()) == LYNX_SUCCESS);

        // Final 16-bit lane corruption on |E|=8 erasure decode -> LYNX_INTEGRITY_FAILURE, ZERO lane-0 mutation!
        const uint32_t eras8[8] = {1u, 9u, 22u, 37u, 51u, 64u, 70u, 79u};
        std::vector<std::vector<uint8_t>> w_er = sh4;
        for (uint32_t i = 0u; i < 80u; ++i) w4[i] = w_er[i].data();
        w_er[0][3u] ^= 0x42u; // ONLY final 16-bit lane (bytes 2..3) corrupted!
        for (uint32_t i = 0u; i < 8u; ++i) memset(w_er[eras8[i]].data(), 0xAA, sh4_b);
        std::vector<std::vector<uint8_t>> snap_er = w_er;
        CHECK(f2_decode_erasures(plan, w4, eras8, 8u, b4, scratch.data(), scratch.size()) == LYNX_INTEGRITY_FAILURE);
        for (uint32_t i = 0u; i < 80u; ++i) CHECK(w_er[i] == snap_er[i]);

        // Final 16-bit lane uncorrectable BDD (6 errors + 6 erasures) -> ZERO lane-0 or sentinel mutation!
        const uint32_t eras6[6] = {2u, 18u, 44u, 64u, 71u, 78u};
        const uint32_t errs6[6] = {0u, 7u, 11u, 33u, 52u, 75u};
        std::vector<std::vector<uint8_t>> w_bdd = sh4;
        for (uint32_t i = 0u; i < 80u; ++i) w4[i] = w_bdd[i].data();
        for (uint32_t i = 0u; i < 6u; ++i) w_bdd[errs6[i]][3u] ^= 0x05u; // ONLY final lane!
        for (uint32_t i = 0u; i < 6u; ++i) memset(w_bdd[eras6[i]].data(), 0xBB, sh4_b);
        std::vector<std::vector<uint8_t>> snap_bdd = w_bdd;
        uint32_t fp4[16];
        for (uint32_t i = 0u; i < 16u; ++i) fp4[i] = 0x76543210u;
        uint32_t fc4 = 66u;
        CHECK(f2_decode_bdd(plan, w4, eras6, 6u, b4, scratch.data(), scratch.size(), fp4, &fc4) == LYNX_UNCORRECTABLE);
        CHECK(fc4 == 66u);
        for (uint32_t i = 0u; i < 16u; ++i) CHECK(fp4[i] == 0x76543210u);
        for (uint32_t i = 0u; i < 80u; ++i) CHECK(w_bdd[i] == snap_bdd[i]);
    }

    printf("[PASS] 3b. %s (p=%u, alpha=%u, P0-FIX-1 MDS, sub-K repair, BDD)\n",
           label, plan.p, plan.alpha);
    return 0;
}

// ============================================================================
// 4. Profile 230 (LYNX_PROFILE_TRANSPOSE_FLAT_T16)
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
        0xd9u, 0x32u, 0x8eu, 0xfbu, 0xb3u, 0x03u, 0xf8u, 0xdau,
        0x67u, 0x22u, 0xb7u, 0xf4u, 0xc9u, 0x59u, 0x2bu, 0xb0u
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
                    CHECK(strcmp(hex, "e73836351f0e6f23adcc07694e633e956afcbf946f8b801c1bf8ad2b15dcbb40") == 0);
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
    // 5a. F2_255 K=1, R=1, B=1 with erasure_pos at start of scratch & scratch aliasing &plan!
    {
        F2Plan p1{};
        CHECK(f2_plan_init(&p1, static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_F2_255), 1u, 1u) == LYNX_SUCCESS);
        std::vector<uint8_t> s0(128u, 0x11u), s1(128u, 0x22u);
        uint8_t* ptrs[2] = {s0.data(), s1.data()};
        const size_t n_u32 = (f2_scratch_bytes(p1) + 3u) / 4u;
        std::vector<uint32_t> scr(n_u32, 0x33333333u);
        scr[0] = 0u;
        const std::vector<uint32_t> scr_snap = scr;
        CHECK(f2_decode_erasures(p1, ptrs, scr.data(), 1u, 1u,
                                 scr.data(), scr.size() * sizeof(uint32_t)) == LYNX_OVERLAP);
        CHECK(scr == scr_snap && s0[0] == 0x11u && s1[0] == 0x22u);

        uint32_t ecnt = 42u;
        CHECK(f2_decode_bdd(p1, ptrs, scr.data(), 1u, 1u,
                            scr.data(), scr.size() * sizeof(uint32_t), nullptr, &ecnt) == LYNX_OVERLAP);
        CHECK(scr == scr_snap && ecnt == 42u);

        // Scratch aliasing &plan -> LYNX_OVERLAP, ZERO plan mutation!
        F2Plan p1_copy = p1;
        CHECK(sizeof(p1_copy) >= f2_scratch_bytes(p1_copy));
        const uint8_t* dp1[1] = {s0.data()};
        uint8_t* pp1[1] = {s1.data()};
        CHECK(f2_encode(p1_copy, dp1, pp1, 1u, &p1_copy, sizeof(p1_copy)) == LYNX_OVERLAP);
        CHECK(memcmp(&p1_copy, &p1, sizeof(p1)) == 0 && s1[0] == 0x22u);
    }

    // 5b. F2_255 K=4, R=2 with out_err_count & out_err_pos overlapping scratch / each other!
    {
        F2Plan p2{};
        CHECK(f2_plan_init(&p2, static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_F2_255), 4u, 2u) == LYNX_SUCCESS);
        std::vector<std::vector<uint8_t>> sh(6u, std::vector<uint8_t>(128u, 0u));
        uint8_t* ptrs[6];
        for (uint32_t i = 0u; i < 6u; ++i) ptrs[i] = sh[i].data();
        const size_t n_u32 = (f2_scratch_bytes(p2) + 3u) / 4u;
        std::vector<uint32_t> scr(n_u32, 0x77777777u);
        scr[19u] = 0xCAFE1234u; // byte offset 76
        const std::vector<uint32_t> scr_snap = scr;
        uint32_t err_pos_buf[2] = {0x99999999u, 0x88888888u};
        CHECK(f2_decode_bdd(p2, ptrs, nullptr, 0u, 1u, scr.data(), scr.size() * sizeof(uint32_t),
                            err_pos_buf, &scr[19u]) == LYNX_OVERLAP);
        CHECK(scr == scr_snap && err_pos_buf[0] == 0x99999999u);

        // out_err_pos overlaps scratch & overlaps out_err_count!
        uint32_t cnt_ok = 55u;
        CHECK(f2_decode_bdd(p2, ptrs, nullptr, 0u, 1u, scr.data(), scr.size() * sizeof(uint32_t),
                            &scr[19u], &cnt_ok) == LYNX_OVERLAP);
        CHECK(scr == scr_snap && cnt_ok == 55u);
        CHECK(f2_decode_bdd(p2, ptrs, nullptr, 0u, 1u, scr.data(), scr.size() * sizeof(uint32_t),
                            &cnt_ok, &cnt_ok) == LYNX_OVERLAP);
        CHECK(cnt_ok == 55u);

        // f2_single_repair_helper_mask: out_count overlapping mask -> LYNX_OVERLAP!
        F2Plan p16{};
        CHECK(f2_plan_init(&p16, static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_F2_255), 16u, 16u) == LYNX_SUCCESS);
        uint32_t mask_words[32];
        for (uint32_t i = 0u; i < 32u; ++i) mask_words[i] = 0x66666666u;
        CHECK(f2_single_repair_helper_mask(p16, 0u, 1u, reinterpret_cast<uint8_t*>(mask_words),
                                           &mask_words[0]) == LYNX_OVERLAP);
        for (uint32_t w : mask_words) CHECK(w == 0x66666666u);

        // f2_repair_single: out_subpackets_read overlapping target_out -> LYNX_OVERLAP!
        std::vector<std::vector<uint8_t>> sh32(32u, std::vector<uint8_t>(128u, 0x12u));
        const uint8_t* ro32[32];
        for (uint32_t i = 0u; i < 32u; ++i) ro32[i] = sh32[i].data();
        uint64_t tgt_words[16];
        for (uint32_t i = 0u; i < 16u; ++i) tgt_words[i] = 0x4444444444444444ULL;
        CHECK(f2_repair_single(p16, 0u, ro32, reinterpret_cast<uint8_t*>(tgt_words), 1u,
                               &tgt_words[0]) == LYNX_OVERLAP);
        for (uint64_t w : tgt_words) CHECK(w == 0x4444444444444444ULL);
    }

    // 5c. DFT G3 64+16: out_err_count in scratch (offset 57600), erasure_pos in scratch,
    //     shards pointer table in scratch, and out_subpackets_read / out_helpers_used aliasing outputs!
    {
        DftPlan dg3{};
        CHECK(dft_plan_init(&dg3, static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_DFT_G3), 64u, 16u,
                            static_cast<LynxLayout>(LYNX_LAYOUT_GRAY_BUCKET)) == LYNX_SUCCESS);
        std::vector<std::vector<uint8_t>> sh(80u, std::vector<uint8_t>(kDftAlphaG3, 0u));
        uint8_t* ptrs[80];
        const uint8_t* ro[80];
        for (uint32_t i = 0u; i < 80u; ++i) { ptrs[i] = sh[i].data(); ro[i] = sh[i].data(); }
        const size_t n_u32 = (dft_scratch_bytes(dg3) + 3u) / 4u;
        std::vector<uint32_t> scr(n_u32, 0x55555555u);
        scr[14400u] = 0xDEADC0DEu; // byte offset 57600
        const std::vector<uint32_t> scr_snap = scr;
        CHECK(dft_decode_bdd(dg3, ptrs, nullptr, 0u, 1u, scr.data(), scr.size() * sizeof(uint32_t),
                             nullptr, &scr[14400u]) == LYNX_OVERLAP);
        CHECK(scr == scr_snap);

        // erasure_pos placed inside scratch!
        scr[0] = 0u;
        const std::vector<uint32_t> scr_snap2 = scr;
        CHECK(dft_decode_erasures(dg3, ptrs, scr.data(), 1u, 1u,
                                  scr.data(), scr.size() * sizeof(uint32_t)) == LYNX_OVERLAP);
        CHECK(scr == scr_snap2);

        // Live shards pointer table placed inside scratch!
        const size_t n_ptrs = (dft_scratch_bytes(dg3) + sizeof(uint8_t*) - 1u) / sizeof(uint8_t*);
        std::vector<uint8_t*> ptr_scr(n_ptrs, nullptr);
        for (uint32_t i = 0u; i < 80u; ++i) ptr_scr[i] = sh[i].data();
        const std::vector<uint8_t*> ptr_scr_snap = ptr_scr;
        const uint32_t good_eras[1] = {0u};
        CHECK(dft_decode_erasures(dg3, ptr_scr.data(), good_eras, 1u, 1u,
                                  ptr_scr.data(), ptr_scr.size() * sizeof(uint8_t*)) == LYNX_OVERLAP);
        CHECK(ptr_scr == ptr_scr_snap);

        // out_subpackets_read overlapping target_out, and out_helpers_used overlapping out_subpkt!
        uint64_t tgt_words[32];
        for (uint32_t i = 0u; i < 32u; ++i) tgt_words[i] = 0x3333333333333333ULL;
        CHECK(dft_repair_single(dg3, 0u, ro, reinterpret_cast<uint8_t*>(tgt_words), 1u, false,
                                &tgt_words[0]) == LYNX_OVERLAP);
        for (uint64_t w : tgt_words) CHECK(w == 0x3333333333333333ULL);

        uint32_t range_words[4] = {0x22222222u, 0x22222222u, 0x22222222u, 0x22222222u};
        CHECK(dft_range_repair_row0_15(dg3, 0u, 30u, 0u, ro, reinterpret_cast<uint8_t*>(range_words),
                                       16u, &range_words[0]) == LYNX_OVERLAP);
        for (uint32_t w : range_words) CHECK(w == 0x22222222u);
    }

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
    printf("=== Lynx Wave-1 Track C (C0) Cyclic & Transposed-Parity Verification ===\n");
    if (test_fields_and_grs() != 0) return 1;
    if (test_pfa15_exact() != 0) return 1;

    if (test_grouped_dft_profile(static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_DFT_G3),
                                 "DFT_G3 201", 2u,
                                 "7d8d90bf22807e7593791005350e7027235093486cf91ad868a6321861797e6e") != 0) return 1;
    if (test_grouped_dft_profile(static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_DFT_G4),
                                 "DFT_G4 202", 1u,
                                 "527b046731b1883ae6bc6038dc4cd53790a5ae863df212913be0cf4f6adf27dd") != 0) return 1;
    if (test_dft_boundary_geometries() != 0) return 1;

    if (test_cyclic_f2_minimal_and_crt() != 0) return 1;
    {
        const uint32_t d255[2] = {0u, 51u};
        const uint32_t p255[2] = {0u, 5u};
        if (test_cyclic_f2_profile(static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_F2_255),
                                   "F2_255 211", 2u, d255, 2u, p255, 2u,
                                   "87f2696f0ccf08c0eaf7994e434cae3072936d0677be52e27bf7c3d50a94ca77") != 0) return 1;

        const uint32_t d257[5] = {0u, 1u, 9u, 51u, 53u};
        const uint32_t p257[5] = {0u, 1u, 2u, 3u, 5u};
        if (test_cyclic_f2_profile(static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_F2_257),
                                   "F2_257 212", 2u, d257, 5u, p257, 5u,
                                   "233c8041e565d5fe2703f593ed5425af82a555390e882efc3126c61b3a2b5679") != 0) return 1;

        const uint32_t d4369[5] = {0u, 3u, 33u, 39u, 63u};
        const uint32_t p4369[5] = {0u, 1u, 2u, 3u, 5u};
        if (test_cyclic_f2_profile(static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_F2_4369),
                                   "F2_4369 213", 2u, d4369, 5u, p4369, 5u,
                                   "e217eb3dffe9f38c3203d36e1e49a5a3b94dee37db88e90bcab5886bb29f7a89") != 0) return 1;
    }

    if (test_transpose_flat_t16() != 0) return 1;
    if (test_metadata_overlap_regressions() != 0) return 1;

    printf("=== ALL TRACK C (C0) TESTS PASSED 100%% ===\n");
    return 0;
}
