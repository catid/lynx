// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Track C1..C2 Differential 7-ISA SIMD, Exact 5,683-Mul DFT-257, A2 4 KiB
// Coalesced Repair, and A3 Verify-Then-Commit (VTC) Verification Suite.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "lynx/lynx.h"
#include "core/lynx_internal.hpp"
#include "integrity/lynx_sha256.hpp"
#include "io/lynx_io_coalescer.hpp"
#include "cyclic_engine.hpp"
#include "cyclic_simd_internal.hpp"

using namespace lynx::cyclic;

namespace {

int g_failures = 0;

void fail_msg(const char* expr, int line) {
    fprintf(stderr, "FAIL [test_cyclic_c1.cpp:%d]: %s\n", line, expr);
    ++g_failures;
}

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fail_msg(#cond, __LINE__);                                       \
            return;                                                          \
        }                                                                    \
    } while (0)

#define CHECK_EQ(a, b)                                                       \
    do {                                                                     \
        const auto _va = (a);                                                \
        const auto _vb = (b);                                                \
        if (_va != _vb) {                                                    \
            fprintf(stderr, "FAIL [test_cyclic_c1.cpp:%d]: %s != %s (%lld vs %lld)\n", \
                    __LINE__, #a, #b,                                        \
                    static_cast<long long>(_va), static_cast<long long>(_vb)); \
            ++g_failures;                                                    \
            return;                                                          \
        }                                                                    \
    } while (0)

struct AlignedBuf {
    void*  ptr   = nullptr;
    size_t bytes = 0u;

    AlignedBuf() = default;
    explicit AlignedBuf(size_t n) { alloc(n); }
    ~AlignedBuf() { reset(); }

    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;

    void reset() {
        if (ptr != nullptr) {
            lynx_free_aligned(ptr);
            ptr = nullptr;
            bytes = 0u;
        }
    }

    void alloc(size_t n) {
        reset();
        const size_t sz = (n == 0u) ? 64u : ((n + 63u) & ~size_t{63u});
        ptr = lynx_alloc_aligned(sz);
        if (ptr == nullptr) {
            fprintf(stderr, "FATAL: lynx_alloc_aligned(%zu) failed\n", sz);
            abort();
        }
        bytes = sz;
    }

    uint8_t* u8() noexcept { return static_cast<uint8_t*>(ptr); }
    const uint8_t* u8() const noexcept { return static_cast<const uint8_t*>(ptr); }
};

struct C0Rng {
    uint64_t state;
    explicit C0Rng(uint64_t seed) noexcept : state(seed) {}
    uint64_t next_u64() noexcept {
        uint64_t x = state;
        x ^= x >> 12u;
        x ^= x << 25u;
        x ^= x >> 27u;
        state = x;
        return x * UINT64_C(0x2545F4914F6CDD1D);
    }
    void fill_bytes(uint8_t* dst, size_t n) noexcept {
        for (size_t i = 0u; i < n; ++i) {
            dst[i] = static_cast<uint8_t>(next_u64() >> 56u);
        }
    }
};

// Simulate a physical storage device read for [src.off, src.off + src.len).
// Any outward sector-rounded tail past shard_bytes is filled with poison 0xDE
// to prove cyclic_engine_repair_from_sources never reads outside exact[].
std::vector<uint8_t> read_physical_source(const std::vector<uint8_t>& shard,
                                          uint64_t off,
                                          uint64_t len) {
    std::vector<uint8_t> buf(static_cast<size_t>(len), 0xDEu);
    if (off < static_cast<uint64_t>(shard.size())) {
        const uint64_t avail = static_cast<uint64_t>(shard.size()) - off;
        const size_t copy_len = static_cast<size_t>((len < avail) ? len : avail);
        memcpy(buf.data(), shard.data() + static_cast<size_t>(off), copy_len);
    }
    return buf;
}

uint32_t xorshift32(uint32_t& s) noexcept {
    s ^= s << 13u;
    s ^= s >> 17u;
    s ^= s << 5u;
    return s;
}

void fill_pattern(uint8_t* dst, size_t n, uint32_t seed) noexcept {
    uint32_t s = (seed == 0u) ? 0x13579BDFu : seed;
    for (size_t i = 0u; i < n; ++i) {
        dst[i] = static_cast<uint8_t>(xorshift32(s) & 0xFFu);
    }
}

void sha256_to_hex(const uint8_t digest[32], char out[65]) noexcept {
    static const char kHex[] = "0123456789abcdef";
    for (size_t i = 0u; i < 32u; ++i) {
        out[2u * i]      = kHex[(digest[i] >> 4u) & 0x0Fu];
        out[2u * i + 1u] = kHex[digest[i] & 0x0Fu];
    }
    out[64] = '\0';
}

void hash_shards_concat(const uint8_t* const* shards,
                        uint32_t count,
                        size_t shard_bytes,
                        char out_hex[65]) noexcept {
    lynx_internal::integrity::Sha256Ctx ctx{};
    lynx_internal::integrity::sha256_init(&ctx);
    for (uint32_t i = 0u; i < count; ++i) {
        lynx_internal::integrity::sha256_update(&ctx, shards[i], shard_bytes);
    }
    uint8_t digest[32];
    lynx_internal::integrity::sha256_final(&ctx, digest);
    sha256_to_hex(digest, out_hex);
}

const char* isa_name(LynxCpuIsa isa) noexcept {
    switch (isa) {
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

std::vector<LynxCpuIsa> live_host_isas() {
    static const LynxCpuIsa kAll[] = {
        LYNX_ISA_SCALAR,
        LYNX_ISA_SSSE3,
        LYNX_ISA_AVX2,
        LYNX_ISA_AVX2_GFNI,
        LYNX_ISA_AVX512,
        LYNX_ISA_AVX512_GFNI,
        LYNX_ISA_NEON,
    };
    std::vector<LynxCpuIsa> out;
    for (size_t i = 0u; i < sizeof(kAll) / sizeof(kAll[0]); ++i) {
        if (lynx_internal::isa_is_supported(kAll[i])) {
            out.push_back(kAll[i]);
        }
    }
    return out;
}

lynx_config_t make_cfg(LynxProfile profile,
                       LynxLayout  layout,
                       uint32_t    k,
                       uint32_t    r,
                       uint64_t    shard_bytes = 0u) noexcept {
    lynx_config_t cfg{};
    cfg.struct_size      = static_cast<uint32_t>(sizeof(lynx_config_t));
    cfg.family           = LYNX_CODE_WIDE;
    cfg.profile          = profile;
    cfg.layout           = layout;
    cfg.layout_parameter = 0u;
    cfg.k                = k;
    cfg.r                = r;
    cfg.l                = 0u;
    cfg.shard_bytes      = shard_bytes;
    return cfg;
}

// Reference O(257^2) DFT-257 over Artin-Schreier GF(2^16) (packed 2B [lo, hi] strips).
void naive_dft257_gf16_strip(const uint8_t* const* in_rows,
                             uint8_t* const*       out_rows,
                             size_t                strip_bytes) noexcept {
    uint16_t w_pow[257];
    w_pow[0] = 1u;
    for (uint32_t i = 1u; i < 257u; ++i) {
        w_pow[i] = gf16_mul(w_pow[i - 1u], kGf16W257);
    }
    const size_t lanes = strip_bytes / 2u;
    for (uint32_t k = 0u; k < 257u; ++k) {
        for (size_t l = 0u; l < lanes; ++l) {
            uint16_t acc = 0u;
            for (uint32_t j = 0u; j < 257u; ++j) {
                const uint16_t xj = static_cast<uint16_t>(
                    static_cast<uint16_t>(in_rows[j][2u * l]) |
                    (static_cast<uint16_t>(in_rows[j][2u * l + 1u]) << 8u));
                const uint32_t exp = (k * j) % 257u;
                acc = static_cast<uint16_t>(acc ^ gf16_mul(xj, w_pow[exp]));
            }
            out_rows[k][2u * l]      = static_cast<uint8_t>(acc & 0xFFu);
            out_rows[k][2u * l + 1u] = static_cast<uint8_t>(acc >> 8u);
        }
    }
}

// ============================================================================
// Test 1: Exact 5,683-Mul DFT-257 Across ALL Live Host ISAs + Edge Guards
// ============================================================================
void test_dft257_exact_5683(const std::vector<LynxCpuIsa>& isas) {
    printf("[Test 1] Exact 5,683-mul DFT-257 across %zu live ISAs...\n", isas.size());
    static const size_t kLengths[] = {2u, 4u, 16u, 62u, 64u, 130u};

    for (size_t li = 0u; li < sizeof(kLengths) / sizeof(kLengths[0]); ++li) {
        const size_t strip_bytes = kLengths[li];
        std::vector<std::vector<uint8_t>> in_bufs(257u, std::vector<uint8_t>(strip_bytes));
        std::vector<std::vector<uint8_t>> ref_bufs(257u, std::vector<uint8_t>(strip_bytes));
        std::vector<std::vector<uint8_t>> out_bufs(257u, std::vector<uint8_t>(strip_bytes));
        std::vector<const uint8_t*> in_ptrs(257u);
        std::vector<uint8_t*> ref_ptrs(257u);
        std::vector<uint8_t*> out_ptrs(257u);
        for (uint32_t r = 0u; r < 257u; ++r) {
            fill_pattern(in_bufs[r].data(), strip_bytes, 0x257000u + static_cast<uint32_t>(li) * 1000u + r);
            in_ptrs[r]  = in_bufs[r].data();
            ref_ptrs[r] = ref_bufs[r].data();
            out_ptrs[r] = out_bufs[r].data();
        }
        naive_dft257_gf16_strip(in_ptrs.data(), ref_ptrs.data(), strip_bytes);

        const size_t ws_req = dft257_gf16_strip_workspace_bytes(strip_bytes);
        CHECK(ws_req > 0u && ws_req != SIZE_MAX);
        AlignedBuf ws(ws_req);

        for (size_t ii = 0u; ii < isas.size(); ++ii) {
            const lynx_internal::KernelTable* kt = lynx_internal::kernel_table_for_isa(isas[ii]);
            CHECK(kt != nullptr);
            CHECK_EQ(kt->isa, isas[ii]);

            // Re-poison out_bufs before EVERY ISA so stale output from an earlier ISA cannot pass!
            for (uint32_t r = 0u; r < 257u; ++r) {
                memset(out_bufs[r].data(), static_cast<int>(0xA0u + ii), strip_bytes);
            }

            uint32_t mul_cnt = 0u;
            CHECK_EQ(dft257_gf16_strip_simd(*kt, in_ptrs.data(), out_ptrs.data(),
                                            strip_bytes, ws.ptr, ws.bytes, &mul_cnt),
                     LYNX_SUCCESS);
            CHECK_EQ(mul_cnt, kDft257ExactMulCount);
            for (uint32_t r = 0u; r < 257u; ++r) {
                CHECK(memcmp(out_bufs[r].data(), ref_bufs[r].data(), strip_bytes) == 0);
            }

            // In-place (out_rows[r] == in_rows[r]) must also be bit-exact!
            if (strip_bytes == 64u) {
                std::vector<std::vector<uint8_t>> ip_bufs = in_bufs;
                std::vector<const uint8_t*> ip_in(257u);
                std::vector<uint8_t*> ip_out(257u);
                for (uint32_t r = 0u; r < 257u; ++r) {
                    ip_in[r]  = ip_bufs[r].data();
                    ip_out[r] = ip_bufs[r].data();
                }
                uint32_t ip_muls = 0u;
                CHECK_EQ(dft257_gf16_strip_simd(*kt, ip_in.data(), ip_out.data(),
                                                strip_bytes, ws.ptr, ws.bytes, &ip_muls),
                         LYNX_SUCCESS);
                CHECK_EQ(ip_muls, kDft257ExactMulCount);
                for (uint32_t r = 0u; r < 257u; ++r) {
                    CHECK(memcmp(ip_bufs[r].data(), ref_bufs[r].data(), strip_bytes) == 0);
                }
            }
        }
    }

    // Edge validation checks on dft257_gf16_strip_simd
    const lynx_internal::KernelTable& kt0 = lynx_internal::active_kernel_table();
    CHECK_EQ(dft257_gf16_strip_workspace_bytes(0u), 0u);
    CHECK_EQ(dft257_gf16_strip_workspace_bytes(3u), 0u);
    std::vector<uint8_t> flat_in(257u * 64u, 0x11u);
    std::vector<uint8_t> flat_out(257u * 64u, 0x22u);
    std::vector<const uint8_t*> in_p(257u);
    std::vector<uint8_t*> out_p(257u);
    for (uint32_t r = 0u; r < 257u; ++r) {
        in_p[r]  = flat_in.data() + static_cast<size_t>(r) * 64u;
        out_p[r] = flat_out.data() + static_cast<size_t>(r) * 64u;
    }
    const size_t req64 = dft257_gf16_strip_workspace_bytes(64u);
    AlignedBuf ws64(req64 + 64u);
    CHECK_EQ(dft257_gf16_strip_simd(kt0, in_p.data(), out_p.data(), 3u, ws64.ptr, req64, nullptr),
             LYNX_INVALID_ARGUMENT);
    CHECK_EQ(dft257_gf16_strip_simd(kt0, in_p.data(), out_p.data(), 64u, ws64.u8() + 1u, req64, nullptr),
             LYNX_BAD_ALIGNMENT);
    CHECK_EQ(dft257_gf16_strip_simd(kt0, in_p.data(), out_p.data(), 64u, ws64.ptr, req64 - 1u, nullptr),
             LYNX_WORKSPACE_TOO_SMALL);
    // Duplicate output overlap
    out_p[1] = out_p[0];
    CHECK_EQ(dft257_gf16_strip_simd(kt0, in_p.data(), out_p.data(), 64u, ws64.ptr, req64, nullptr),
             LYNX_OVERLAP);
    printf("  PASS: exact 5,683 GF(2^16) muls & 100%% bit-exact across all live ISAs.\n");
}

// ============================================================================
// Test 2: ALL 6/6 Frozen Golden Parity SHA-256s + 7-ISA Differential Suite
// ============================================================================
void test_golden_shas_all_isas(const std::vector<LynxCpuIsa>& isas) {
    printf("[Test 2] All 6/6 frozen golden parity SHA-256s across %zu live ISAs...\n", isas.size());

    // Helper: verify one golden profile across every live ISA using exact C0 seeds.
    auto check_golden = [&](LynxProfile profile,
                            LynxLayout layout,
                            uint32_t k,
                            uint32_t r,
                            size_t sub_bytes,
                            bool impulse_t16,
                            uint64_t c0_seed,
                            const char* expected_sha) {
        const lynx_config_t cfg = make_cfg(profile, layout, k, r, 0u);

        // Verify wire descriptor & wire_hash match lynx_describe() bit-for-bit!
        lynx_info_t desc{};
        desc.struct_size = static_cast<uint32_t>(sizeof(lynx_info_t));
        CHECK_EQ(lynx_describe(&cfg, nullptr, LYNX_ISA_SCALAR, &desc), LYNX_SUCCESS);

        for (size_t ii = 0u; ii < isas.size(); ++ii) {
            CyclicEnginePlan plan{};
            CHECK_EQ(cyclic_engine_init(&plan, &cfg, isas[ii]), LYNX_SUCCESS);
            CHECK_EQ(plan.isa, isas[ii]);
            CHECK(memcmp(plan.wire.bytes, desc.wire.bytes, LYNX_WIRE_DESCRIPTOR_BYTES) == 0);
            CHECK(memcmp(plan.wire_hash.bytes, desc.wire_hash.bytes, LYNX_HASH_BYTES) == 0);

            const size_t shard_bytes = static_cast<size_t>(plan.alpha) * sub_bytes;
            std::vector<std::vector<uint8_t>> data(k, std::vector<uint8_t>(shard_bytes, 0u));
            std::vector<std::vector<uint8_t>> parity(r, std::vector<uint8_t>(shard_bytes, 0u));
            if (impulse_t16) {
                data[0][0] = 1u;
            } else {
                C0Rng rng(c0_seed);
                for (uint32_t d = 0u; d < k; ++d) {
                    rng.fill_bytes(data[d].data(), shard_bytes);
                }
            }
            std::vector<const uint8_t*> d_ptrs(k);
            std::vector<uint8_t*> p_ptrs(r);
            std::vector<const uint8_t*> all_ptrs(k + r);
            for (uint32_t d = 0u; d < k; ++d) {
                d_ptrs[d]   = data[d].data();
                all_ptrs[d] = data[d].data();
            }
            for (uint32_t p = 0u; p < r; ++p) {
                p_ptrs[p]       = parity[p].data();
                all_ptrs[k + p] = parity[p].data();
            }

            size_t enc_ws_sz = 0u;
            size_t ver_ws_sz = 0u;
            CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_ENCODE, shard_bytes, &enc_ws_sz), LYNX_SUCCESS);
            CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_VERIFY, shard_bytes, &ver_ws_sz), LYNX_SUCCESS);
            AlignedBuf enc_ws(enc_ws_sz);
            AlignedBuf ver_ws(ver_ws_sz);

            CHECK_EQ(cyclic_engine_encode(plan, d_ptrs.data(), p_ptrs.data(),
                                          shard_bytes, enc_ws.ptr, enc_ws.bytes),
                     LYNX_SUCCESS);
            CHECK_EQ(cyclic_engine_verify_stripe(plan, all_ptrs.data(), shard_bytes,
                                                 nullptr, ver_ws.ptr, ver_ws.bytes),
                     LYNX_SUCCESS);

            char got_hex[65];
            std::vector<const uint8_t*> p_ro(r);
            for (uint32_t p = 0u; p < r; ++p) p_ro[p] = parity[p].data();
            hash_shards_concat(p_ro.data(), r, shard_bytes, got_hex);
            if (strcmp(got_hex, expected_sha) != 0) {
                fprintf(stderr, "FAIL: profile %u ISA %s golden SHA mismatch: got %s expected %s\n",
                        profile, isa_name(isas[ii]), got_hex, expected_sha);
                ++g_failures;
                return;
            }
        }
    };

    check_golden(LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR, 64u, 16u, 16u, true, 0u,
                 "07f0afada2d4dede8f279a035d40cf4eccb81cd9853a91ab200c02d1958e2eea");
    check_golden(LYNX_PROFILE_CYCLIC_DFT_G3, LYNX_LAYOUT_LINEAR, 64u, 16u, 2u, false, 0x2016416ULL,
                 "476c6517b2ad47514bc87ed7966b61a84140ddc2f4d4d168053eee02c88a53ba");
    check_golden(LYNX_PROFILE_CYCLIC_DFT_G4, LYNX_LAYOUT_LINEAR, 64u, 16u, 1u, false, 0x2026416ULL,
                 "5524fb52e15907c17cb88b4a213616113386e1f1df3f86ff9199919556dfed4e");
    check_golden(LYNX_PROFILE_CYCLIC_F2_255, LYNX_LAYOUT_LINEAR, 64u, 16u, 2u, false,
                 static_cast<uint64_t>(LYNX_PROFILE_CYCLIC_F2_255) * 0x10001ULL + 0x6416ULL,
                 "87f2696f0ccf08c0eaf7994e434cae3072936d0677be52e27bf7c3d50a94ca77");
    check_golden(LYNX_PROFILE_CYCLIC_F2_257, LYNX_LAYOUT_LINEAR, 64u, 16u, 2u, false,
                 static_cast<uint64_t>(LYNX_PROFILE_CYCLIC_F2_257) * 0x10001ULL + 0x6416ULL,
                 "233c8041e565d5fe2703f593ed5425af82a555390e882efc3126c61b3a2b5679");
    check_golden(LYNX_PROFILE_CYCLIC_F2_4369, LYNX_LAYOUT_LINEAR, 64u, 16u, 2u, false,
                 static_cast<uint64_t>(LYNX_PROFILE_CYCLIC_F2_4369) * 0x10001ULL + 0x6416ULL,
                 "e217eb3dffe9f38c3203d36e1e49a5a3b94dee37db88e90bcab5886bb29f7a89");
    printf("  PASS: 6/6 frozen golden parity SHA-256s bit-exact on every live ISA.\n");
}

void test_differential_all_isas_and_sizes(const std::vector<LynxCpuIsa>& isas) {
    printf("[Test 2b] Differential 7-ISA encode/repair/erasure/BDD vs C0...\n");

    struct Case {
        LynxProfile profile;
        LynxLayout  layout;
        uint32_t    k;
        uint32_t    r;
        size_t      sub_bytes;
        bool        test_bdd;
    };
    static const Case kCases[] = {
        {LYNX_PROFILE_CYCLIC_DFT_G3, LYNX_LAYOUT_GRAY_BUCKET, 64u, 16u, 65u, true},
        {LYNX_PROFILE_CYCLIC_DFT_G3, LYNX_LAYOUT_LINEAR,      48u, 16u, 64u, true},
        {LYNX_PROFILE_CYCLIC_DFT_G4, LYNX_LAYOUT_GRAY_BUCKET, 64u, 16u, 16u, true},
        {LYNX_PROFILE_CYCLIC_F2_255, LYNX_LAYOUT_LINEAR,      64u, 16u, 65u, true},
        {LYNX_PROFILE_CYCLIC_F2_257, LYNX_LAYOUT_LINEAR,      64u, 16u,  3u, true}, // odd subpacket_bytes!
        {LYNX_PROFILE_CYCLIC_F2_257, LYNX_LAYOUT_LINEAR,      64u, 16u, 66u, true},
        {LYNX_PROFILE_CYCLIC_F2_4369, LYNX_LAYOUT_LINEAR,     64u, 16u,  3u, true}, // odd subpacket_bytes on 4369!
        {LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR, 64u, 16u, 64u, false},
        {LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR, 64u, 16u, 528u, false}, // 33 E16 stripes (>32 tile!)
    };

    for (size_t ci = 0u; ci < sizeof(kCases) / sizeof(kCases[0]); ++ci) {
        const Case& tc = kCases[ci];
        const lynx_config_t cfg = make_cfg(tc.profile, tc.layout, tc.k, tc.r, 0u);
        const uint32_t n = tc.k + tc.r;

        // Build C0 reference parity once for this case.
        CyclicEnginePlan ref_plan{};
        CHECK_EQ(cyclic_engine_init(&ref_plan, &cfg, LYNX_ISA_SCALAR), LYNX_SUCCESS);
        const size_t shard_bytes = static_cast<size_t>(ref_plan.alpha) * tc.sub_bytes;

        std::vector<std::vector<uint8_t>> ref_shards(n, std::vector<uint8_t>(shard_bytes, 0u));
        for (uint32_t d = 0u; d < tc.k; ++d) {
            fill_pattern(ref_shards[d].data(), shard_bytes,
                         0xC10000u + static_cast<uint32_t>(ci) * 1000u + d);
        }
        std::vector<const uint8_t*> d_ptrs(tc.k);
        std::vector<uint8_t*> p_ptrs(tc.r);
        for (uint32_t d = 0u; d < tc.k; ++d) d_ptrs[d] = ref_shards[d].data();
        for (uint32_t p = 0u; p < tc.r; ++p) p_ptrs[p] = ref_shards[tc.k + p].data();

        if (tc.profile == LYNX_PROFILE_CYCLIC_DFT_G3 || tc.profile == LYNX_PROFILE_CYCLIC_DFT_G4) {
            CHECK_EQ(dft_encode(ref_plan.impl.dft, d_ptrs.data(), p_ptrs.data(), tc.sub_bytes), LYNX_SUCCESS);
        } else if (tc.profile == LYNX_PROFILE_TRANSPOSE_FLAT_T16) {
            CHECK_EQ(t16_encode(ref_plan.impl.t16, d_ptrs.data(), p_ptrs.data(), tc.sub_bytes), LYNX_SUCCESS);
        } else {
            AlignedBuf c0_ws(f2_scratch_bytes(ref_plan.impl.f2));
            CHECK_EQ(f2_encode(ref_plan.impl.f2, d_ptrs.data(), p_ptrs.data(),
                               tc.sub_bytes, c0_ws.ptr, c0_ws.bytes),
                     LYNX_SUCCESS);
        }

        // Now verify EVERY live ISA matches C0 bit-for-bit across encode, verify, repair, decode!
        for (size_t ii = 0u; ii < isas.size(); ++ii) {
            CyclicEnginePlan plan{};
            CHECK_EQ(cyclic_engine_init(&plan, &cfg, isas[ii]), LYNX_SUCCESS);
            CHECK(plan.kt != nullptr);
            CHECK_EQ(plan.kt->isa, isas[ii]);

            // 1) Encode bit-exact vs C0
            std::vector<std::vector<uint8_t>> simd_par(tc.r, std::vector<uint8_t>(shard_bytes, 0u));
            std::vector<uint8_t*> sp_ptrs(tc.r);
            for (uint32_t p = 0u; p < tc.r; ++p) sp_ptrs[p] = simd_par[p].data();
            size_t enc_sz = 0u;
            CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_ENCODE, shard_bytes, &enc_sz), LYNX_SUCCESS);
            AlignedBuf enc_ws(enc_sz);
            CHECK_EQ(cyclic_engine_encode(plan, d_ptrs.data(), sp_ptrs.data(),
                                          shard_bytes, enc_ws.ptr, enc_ws.bytes),
                     LYNX_SUCCESS);
            for (uint32_t p = 0u; p < tc.r; ++p) {
                CHECK(memcmp(simd_par[p].data(), ref_shards[tc.k + p].data(), shard_bytes) == 0);
            }

            // 2) Single repair (data node + parity node) + T16 pairs
            size_t rep_sz = 0u;
            CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_REPAIR, shard_bytes, &rep_sz), LYNX_SUCCESS);
            AlignedBuf rep_ws(rep_sz);
            std::vector<const uint8_t*> ro_all(n);
            for (uint32_t j = 0u; j < n; ++j) ro_all[j] = ref_shards[j].data();

            const uint32_t single_targets[2] = {3u, tc.k + 2u};
            for (uint32_t ti = 0u; ti < 2u; ++ti) {
                const uint32_t tgt = single_targets[ti];
                std::vector<uint8_t> out_buf(shard_bytes, 0xCCu);
                uint8_t* out_p[1] = {out_buf.data()};
                const bool use_wit = (tc.profile == LYNX_PROFILE_CYCLIC_DFT_G3 ||
                                      tc.profile == LYNX_PROFILE_CYCLIC_DFT_G4);
                uint64_t logical_read = 0u;
                CHECK_EQ(cyclic_engine_repair(plan, &tgt, 1u, ro_all.data(), out_p, shard_bytes,
                                              use_wit, nullptr, rep_ws.ptr, rep_ws.bytes, &logical_read),
                         LYNX_SUCCESS);
                if (tc.profile == LYNX_PROFILE_TRANSPOSE_FLAT_T16) {
                    CHECK_EQ(logical_read, 139u * static_cast<uint64_t>(tc.sub_bytes));
                } else {
                    CHECK(logical_read > 0u);
                }
                CHECK(memcmp(out_buf.data(), ref_shards[tgt].data(), shard_bytes) == 0);
            }

            if (tc.profile == LYNX_PROFILE_TRANSPOSE_FLAT_T16) {
                // Cross-group pair (16.75S) and same-group pairs covering g<=2, g>2, AND all 3 rem_bit values (16, 32, 64)!
                const uint32_t pairs[5][2] = {{2u, 35u}, {1u, 17u}, {5u, 69u}, {16u, 64u}, {48u, 64u}};
                const uint64_t exp_planes[5] = {268u, 970u, 970u, 970u, 970u};
                for (uint32_t pi = 0u; pi < 5u; ++pi) {
                    std::vector<uint8_t> o0(shard_bytes, 0xAAu);
                    std::vector<uint8_t> o1(shard_bytes, 0xBBu);
                    uint8_t* op[2] = {o0.data(), o1.data()};
                    uint64_t lr = 0u;
                    CHECK_EQ(cyclic_engine_repair(plan, pairs[pi], 2u, ro_all.data(), op, shard_bytes,
                                                  false, nullptr, rep_ws.ptr, rep_ws.bytes, &lr),
                             LYNX_SUCCESS);
                    CHECK_EQ(lr, exp_planes[pi] * static_cast<uint64_t>(tc.sub_bytes));
                    CHECK(memcmp(o0.data(), ref_shards[pairs[pi][0]].data(), shard_bytes) == 0);
                    CHECK(memcmp(o1.data(), ref_shards[pairs[pi][1]].data(), shard_bytes) == 0);
                }
            }

            // 3) Full 16-erasure MDS boundary decode (|E| == R == 16) + unauthenticated parity-corruption check!
            size_t dec_sz = 0u;
            CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_DECODE_ERASURES, shard_bytes, &dec_sz),
                     LYNX_SUCCESS);
            AlignedBuf dec_ws(dec_sz);
            std::vector<std::vector<uint8_t>> work = ref_shards;
            uint32_t erasures16[16];
            for (uint32_t ei = 0u; ei < tc.r; ++ei) {
                erasures16[ei] = (ei < 10u) ? (ei * 5u) : (tc.k + (ei - 10u) * 2u);
                memset(work[erasures16[ei]].data(), 0xEE, shard_bytes);
            }
            std::vector<uint8_t*> rw_all(n);
            for (uint32_t j = 0u; j < n; ++j) rw_all[j] = work[j].data();
            CHECK_EQ(cyclic_engine_decode(plan, rw_all.data(), erasures16, tc.r, shard_bytes,
                                          LYNX_EC_BOUNDED_DISTANCE, false, nullptr,
                                          dec_ws.ptr, dec_ws.bytes, nullptr, nullptr),
                     LYNX_SUCCESS);
            for (uint32_t j = 0u; j < n; ++j) {
                CHECK(memcmp(work[j].data(), ref_shards[j].data(), shard_bytes) == 0);
            }

            // Unauthenticated parity-corruption test (erasure_count == 0, 1-bit flip -> LYNX_INTEGRITY_FAILURE, zero mutation)
            {
                work = ref_shards;
                work[1][0] ^= 0x01u;
                const std::vector<std::vector<uint8_t>> snap = work;
                for (uint32_t j = 0u; j < n; ++j) rw_all[j] = work[j].data();
                CHECK_EQ(cyclic_engine_decode(plan, rw_all.data(), nullptr, 0u, shard_bytes,
                                              LYNX_EC_BOUNDED_DISTANCE, false, nullptr,
                                              dec_ws.ptr, dec_ws.bytes, nullptr, nullptr),
                         LYNX_INTEGRITY_FAILURE);
                for (uint32_t j = 0u; j < n; ++j) {
                    CHECK(memcmp(work[j].data(), snap[j].data(), shard_bytes) == 0);
                }
            }

            // 4) Full-radius BDD boundary ((e,s) = (8,0) & (7,2)) AND beyond-radius ((7,3) -> LYNX_UNCORRECTABLE)
            if (tc.test_bdd) {
                size_t bdd_sz = 0u;
                CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_DECODE_BDD, shard_bytes, &bdd_sz),
                         LYNX_SUCCESS);
                AlignedBuf bdd_ws(bdd_sz);

                // 4a) Exact full-radius pure-error boundary: (e = 8, s = 0), 2*8 + 0 == 16 == R!
                {
                    work = ref_shards;
                    const uint32_t errs8[8] = {1u, 6u, 14u, 23u, 37u, 45u, tc.k + 2u, tc.k + 11u};
                    for (uint32_t ei = 0u; ei < 8u; ++ei) {
                        work[errs8[ei]][(ei * 7u) % shard_bytes] ^= static_cast<uint8_t>(0x21u + ei);
                    }
                    for (uint32_t j = 0u; j < n; ++j) rw_all[j] = work[j].data();
                    uint32_t found_pos[16] = {};
                    uint32_t found_cnt = 99u;
                    CHECK_EQ(cyclic_engine_decode(plan, rw_all.data(), nullptr, 0u, shard_bytes,
                                                  LYNX_EC_BOUNDED_DISTANCE, true, nullptr,
                                                  bdd_ws.ptr, bdd_ws.bytes, found_pos, &found_cnt),
                             LYNX_SUCCESS);
                    CHECK_EQ(found_cnt, 8u);
                    for (uint32_t ei = 0u; ei < 8u; ++ei) CHECK_EQ(found_pos[ei], errs8[ei]);
                    for (uint32_t j = 0u; j < n; ++j) {
                        CHECK(memcmp(work[j].data(), ref_shards[j].data(), shard_bytes) == 0);
                    }
                }

                // 4b) Exact full-radius mixed boundary: (e = 7, s = 2), 2*7 + 2 == 16 == R!
                {
                    work = ref_shards;
                    const uint32_t eras2[2] = {2u, tc.k + 1u};
                    const uint32_t errs7[7] = {0u, 5u, 13u, 21u, 33u, 41u, tc.k + 9u};
                    memset(work[eras2[0]].data(), 0x55, shard_bytes);
                    memset(work[eras2[1]].data(), 0x55, shard_bytes);
                    for (uint32_t ei = 0u; ei < 7u; ++ei) {
                        work[errs7[ei]][(ei * 11u) % shard_bytes] ^= static_cast<uint8_t>(0x41u + ei);
                    }
                    for (uint32_t j = 0u; j < n; ++j) rw_all[j] = work[j].data();
                    uint32_t found_pos[16] = {};
                    uint32_t found_cnt = 99u;
                    CHECK_EQ(cyclic_engine_decode(plan, rw_all.data(), eras2, 2u, shard_bytes,
                                                  LYNX_EC_BOUNDED_DISTANCE, true, nullptr,
                                                  bdd_ws.ptr, bdd_ws.bytes, found_pos, &found_cnt),
                             LYNX_SUCCESS);
                    CHECK_EQ(found_cnt, 7u);
                    for (uint32_t ei = 0u; ei < 7u; ++ei) CHECK_EQ(found_pos[ei], errs7[ei]);
                    for (uint32_t j = 0u; j < n; ++j) {
                        CHECK(memcmp(work[j].data(), ref_shards[j].data(), shard_bytes) == 0);
                    }
                }

                // 4c) Beyond-radius failure: (e = 7, s = 3), 2*7 + 3 = 17 > 16 -> LYNX_UNCORRECTABLE, ZERO mutation!
                {
                    work = ref_shards;
                    const uint32_t eras3[3] = {2u, 19u, tc.k + 1u};
                    const uint32_t errs7[7] = {0u, 5u, 13u, 21u, 33u, 41u, tc.k + 9u};
                    for (uint32_t ei = 0u; ei < 3u; ++ei) memset(work[eras3[ei]].data(), 0x55, shard_bytes);
                    for (uint32_t ei = 0u; ei < 7u; ++ei) {
                        work[errs7[ei]][0] ^= static_cast<uint8_t>(0x31u + ei * 7u);
                        work[errs7[ei]][shard_bytes - 1u] ^= static_cast<uint8_t>(0x91u + ei * 5u);
                    }
                    const std::vector<std::vector<uint8_t>> snap = work;
                    for (uint32_t j = 0u; j < n; ++j) rw_all[j] = work[j].data();
                    uint32_t found_pos[8];
                    for (uint32_t k = 0u; k < 8u; ++k) found_pos[k] = 0xCAFE0000u + k;
                    uint32_t found_cnt = 777u;
                    CHECK_EQ(cyclic_engine_decode(plan, rw_all.data(), eras3, 3u, shard_bytes,
                                                  LYNX_EC_BOUNDED_DISTANCE, true, nullptr,
                                                  bdd_ws.ptr, bdd_ws.bytes, found_pos, &found_cnt),
                             LYNX_UNCORRECTABLE);
                    CHECK_EQ(found_cnt, 777u);
                    for (uint32_t k = 0u; k < 8u; ++k) CHECK_EQ(found_pos[k], 0xCAFE0000u + k);
                    for (uint32_t j = 0u; j < n; ++j) {
                        CHECK(memcmp(work[j].data(), snap[j].data(), shard_bytes) == 0);
                    }
                }
            }
        }
    }
    printf("  PASS: 7-ISA differential encode/repair/erasure/BDD 100%% bit-exact vs C0.\n");
}

// ============================================================================
// Test 3: End-to-End A2 4 KiB Coalesced Repair Roundtrips (All 6 Profiles)
// ============================================================================
void run_coalesced_roundtrip(const CyclicEnginePlan& plan,
                             const std::vector<std::vector<uint8_t>>& shards,
                             size_t shard_bytes,
                             const uint32_t* targets,
                             uint32_t target_count,
                             LynxRepairMode method,
                             uint32_t request_flags,
                             const lynx_io_limits_t* limits,
                             bool verify_witness,
                             const lynx_integrity_t* leaf_auth,
                             uint64_t expected_logical_bytes,
                             bool expect_zero_overread) {
    CyclicRepairPlanRequest req{};
    req.targets         = targets;
    req.target_count    = target_count;
    req.method          = method;
    req.request_flags   = request_flags;
    req.limits          = limits;
    req.node_racks      = nullptr;
    req.node_rack_count = 0u;

    size_t max_exact = 0u, max_sources = 0u, max_map = 0u;
    CHECK_EQ(cyclic_engine_plan_repair_bounds(plan, target_count, &max_exact, &max_sources, &max_map),
             LYNX_SUCCESS);
    // Account for small max_transfer splits if caller supplied one.
    if (limits != nullptr && limits->max_transfer > 0u) {
        const size_t extra = static_cast<size_t>((shard_bytes / limits->max_transfer + 2u) * plan.n);
        max_sources += extra;
        max_map     += extra * 2u;
    }

    size_t plan_ws_sz = 0u;
    CHECK_EQ(cyclic_engine_plan_repair_workspace_bytes(plan, shard_bytes, &req, &plan_ws_sz),
             LYNX_SUCCESS);
    AlignedBuf plan_ws(plan_ws_sz);

    std::vector<lynx_range_t>  exact_buf(max_exact);
    std::vector<lynx_source_t> src_buf(max_sources);
    std::vector<lynx_piece_t>  map_buf(max_map);
    lynx_internal::io::CoalesceOutputs io_out{};
    io_out.exact       = exact_buf.data();
    io_out.exact_cap   = exact_buf.size();
    io_out.sources     = src_buf.data();
    io_out.sources_cap = src_buf.size();
    io_out.map         = map_buf.data();
    io_out.map_cap     = map_buf.size();

    CHECK_EQ(cyclic_engine_plan_repair(plan, shard_bytes, &req, plan_ws.ptr, plan_ws.bytes, &io_out),
             LYNX_SUCCESS);
    CHECK(io_out.exact_count > 0u);
    CHECK(io_out.source_count > 0u);
    CHECK(io_out.map_count >= io_out.exact_count);
    if (expected_logical_bytes > 0u) {
        CHECK_EQ(io_out.stats.logical_bytes, expected_logical_bytes);
    }
    if (expect_zero_overread) {
        CHECK_EQ(io_out.stats.overread_bytes, 0u);
        CHECK_EQ(io_out.stats.physical_bytes, io_out.stats.logical_bytes);
    } else {
        CHECK(io_out.stats.physical_bytes + io_out.stats.cached_bytes >= io_out.stats.logical_bytes);
    }

    // Strictly simulate physical storage reads ONLY for io_out.sources[0..source_count-1]!
    // Outward 4 KiB sector tails beyond shard_bytes are poison-filled (0xDE); unread sectors
    // are NEVER copied or passed into cyclic_engine_repair_from_sources().
    std::vector<std::vector<uint8_t>> phys_payloads(io_out.source_count);
    std::vector<lynx_ro_t> source_views(io_out.source_count);
    for (size_t s = 0u; s < io_out.source_count; ++s) {
        const lynx_source_t& src = io_out.sources[s];
        CHECK(src.node < plan.n);
        phys_payloads[s] = read_physical_source(shards[src.node], src.off, src.len);
        source_views[s].data  = phys_payloads[s].data();
        source_views[s].bytes = phys_payloads[s].size();
    }

    size_t rfs_ws_sz = 0u;
    CHECK_EQ(cyclic_engine_repair_from_sources_workspace_bytes(
                 plan, target_count, &io_out, shard_bytes, &rfs_ws_sz),
             LYNX_SUCCESS);
    AlignedBuf rfs_ws(rfs_ws_sz);

    std::vector<std::vector<uint8_t>> out_bufs(target_count, std::vector<uint8_t>(shard_bytes, 0x5Au));
    std::vector<uint8_t*> out_ptrs(target_count);
    for (uint32_t i = 0u; i < target_count; ++i) out_ptrs[i] = out_bufs[i].data();

    CHECK_EQ(cyclic_engine_repair_from_sources(
                 plan, targets, target_count, &io_out,
                 source_views.data(), source_views.size(),
                 out_ptrs.data(), shard_bytes, verify_witness, leaf_auth,
                 rfs_ws.ptr, rfs_ws.bytes),
             LYNX_SUCCESS);

    for (uint32_t i = 0u; i < target_count; ++i) {
        CHECK(memcmp(out_bufs[i].data(), shards[targets[i]].data(), shard_bytes) == 0);
    }
}

void test_a2_coalesced_repairs() {
    printf("[Test 3] End-to-end A2 4 KiB coalesced repair roundtrips (all 6 profiles)...\n");

    auto encode_stripe = [](const CyclicEnginePlan& plan, size_t shard_bytes, uint32_t seed) {
        std::vector<std::vector<uint8_t>> shards(plan.n, std::vector<uint8_t>(shard_bytes, 0u));
        for (uint32_t d = 0u; d < plan.k; ++d) {
            fill_pattern(shards[d].data(), shard_bytes, seed + d);
        }
        std::vector<const uint8_t*> d_ptrs(plan.k);
        std::vector<uint8_t*> p_ptrs(plan.r);
        for (uint32_t d = 0u; d < plan.k; ++d) d_ptrs[d] = shards[d].data();
        for (uint32_t p = 0u; p < plan.r; ++p) p_ptrs[p] = shards[plan.k + p].data();
        size_t ws_sz = 0u;
        (void)cyclic_engine_workspace_bytes(plan, CYCLIC_OP_ENCODE, shard_bytes, &ws_sz);
        AlignedBuf ws(ws_sz);
        const LynxResult rc = cyclic_engine_encode(
            plan, d_ptrs.data(), p_ptrs.data(), shard_bytes, ws.ptr, ws.bytes);
        if (rc != LYNX_SUCCESS) {
            fprintf(stderr, "FATAL encode_stripe rc=%d\n", rc);
            ++g_failures;
        }
        return shards;
    };

    // 1) Profile 201 (GRAY_BUCKET & LINEAR), 4 KiB default + max_transfer split + WHOLE_HELPERS + EQUAL_PACKED
    {
        const lynx_config_t cfg_gb = make_cfg(LYNX_PROFILE_CYCLIC_DFT_G3, LYNX_LAYOUT_GRAY_BUCKET, 64u, 16u, 0u);
        CyclicEnginePlan plan_gb{};
        CHECK_EQ(cyclic_engine_init(&plan_gb, &cfg_gb, LYNX_ISA_AUTO), LYNX_SUCCESS);
        const size_t sb = 225u * 64u; // 14,400 B (bound-compatible 64*225!)
        auto shards = encode_stripe(plan_gb, sb, 0x2010u);
        const uint32_t t0 = 5u;
        run_coalesced_roundtrip(plan_gb, shards, sb, &t0, 1u, LYNX_REPAIR_AUTO, 0u, nullptr, true, nullptr, 0u, false);

        // With 4 KiB max_transfer split!
        lynx_io_limits_t lim{};
        lim.struct_size  = static_cast<uint32_t>(sizeof(lynx_io_limits_t));
        lim.policy       = LYNX_IO_MIN_BYTES;
        lim.sector_bytes = 4096u;
        lim.max_transfer = 4096u;
        run_coalesced_roundtrip(plan_gb, shards, sb, &t0, 1u, LYNX_REPAIR_AUTO, 0u, &lim, true, nullptr, 0u, false);

        // With LYNX_WHOLE_HELPERS and LYNX_EQUAL_PACKED
        run_coalesced_roundtrip(plan_gb, shards, sb, &t0, 1u, LYNX_REPAIR_AUTO, LYNX_WHOLE_HELPERS, nullptr, true, nullptr, 0u, false);
        run_coalesced_roundtrip(plan_gb, shards, sb, &t0, 1u, LYNX_REPAIR_AUTO, LYNX_EQUAL_PACKED, nullptr, true, nullptr, 0u, false);

        // LINEAR layout on 201
        const lynx_config_t cfg_lin = make_cfg(LYNX_PROFILE_CYCLIC_DFT_G3, LYNX_LAYOUT_LINEAR, 64u, 16u, 0u);
        CyclicEnginePlan plan_lin{};
        CHECK_EQ(cyclic_engine_init(&plan_lin, &cfg_lin, LYNX_ISA_AUTO), LYNX_SUCCESS);
        auto shards_lin = encode_stripe(plan_lin, sb, 0x2019u);
        run_coalesced_roundtrip(plan_lin, shards_lin, sb, &t0, 1u, LYNX_REPAIR_AUTO, 0u, nullptr, true, nullptr, 0u, false);
    }

    // 2) Profile 202 (GRAY_BUCKET, alpha = 3375, B = 16 B -> 54,000 B shard)
    {
        const lynx_config_t cfg = make_cfg(LYNX_PROFILE_CYCLIC_DFT_G4, LYNX_LAYOUT_GRAY_BUCKET, 64u, 16u, 0u);
        CyclicEnginePlan plan{};
        CHECK_EQ(cyclic_engine_init(&plan, &cfg, LYNX_ISA_AUTO), LYNX_SUCCESS);
        const size_t sb = 3375u * 16u;
        auto shards = encode_stripe(plan, sb, 0x2020u);
        const uint32_t t0 = 67u; // parity node repair
        run_coalesced_roundtrip(plan, shards, sb, &t0, 1u, LYNX_REPAIR_AUTO, 0u, nullptr, true, nullptr, 0u, false);
    }

    // 3) Profile 211 (F2_255, alpha = 128, B = 64 B -> 8,192 B shard)
    {
        const lynx_config_t cfg = make_cfg(LYNX_PROFILE_CYCLIC_F2_255, LYNX_LAYOUT_LINEAR, 64u, 16u, 0u);
        CyclicEnginePlan plan{};
        CHECK_EQ(cyclic_engine_init(&plan, &cfg, LYNX_ISA_AUTO), LYNX_SUCCESS);
        const size_t sb = 128u * 64u;
        auto shards = encode_stripe(plan, sb, 0x2110u);
        const uint32_t t0 = 11u;
        run_coalesced_roundtrip(plan, shards, sb, &t0, 1u, LYNX_REPAIR_AUTO, 0u, nullptr, false, nullptr, 0u, false);
    }

    // 4) Profile 212 (F2_257, alpha = 256, B = 64 B -> 16,384 B shard)
    {
        const lynx_config_t cfg = make_cfg(LYNX_PROFILE_CYCLIC_F2_257, LYNX_LAYOUT_LINEAR, 64u, 16u, 0u);
        CyclicEnginePlan plan{};
        CHECK_EQ(cyclic_engine_init(&plan, &cfg, LYNX_ISA_AUTO), LYNX_SUCCESS);
        const size_t sb = 256u * 64u;
        auto shards = encode_stripe(plan, sb, 0x2120u);
        const uint32_t t0 = 23u;
        // Exact 59.25S = 79 * 192 * 64 B = 970,752 B
        run_coalesced_roundtrip(plan, shards, sb, &t0, 1u, LYNX_REPAIR_AUTO, 0u, nullptr, false, nullptr,
                                79u * 192u * 64u, false);
    }

    // 5) Profile 213 (F2_4369, alpha = 4096, B = 2 B -> 8,192 B shard)
    {
        const lynx_config_t cfg = make_cfg(LYNX_PROFILE_CYCLIC_F2_4369, LYNX_LAYOUT_LINEAR, 64u, 16u, 0u);
        CyclicEnginePlan plan{};
        CHECK_EQ(cyclic_engine_init(&plan, &cfg, LYNX_ISA_AUTO), LYNX_SUCCESS);
        const size_t sb = 4096u * 2u;
        auto shards = encode_stripe(plan, sb, 0x2130u);
        const uint32_t t0 = 4u;
        run_coalesced_roundtrip(plan, shards, sb, &t0, 1u, LYNX_REPAIR_AUTO, 0u, nullptr, false, nullptr, 0u, false);
    }

    // 6) Profile 230 (Flat T16, 64 KiB shards = exact 4 KiB planes -> ZERO 4 KiB overread!)
    {
        const lynx_config_t cfg = make_cfg(LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR, 64u, 16u, 65536u);
        CyclicEnginePlan plan{};
        CHECK_EQ(cyclic_engine_init(&plan, &cfg, LYNX_ISA_AUTO), LYNX_SUCCESS);
        const size_t sb = 65536u; // 16 * 4096 B
        auto shards = encode_stripe(plan, sb, 0x2300u);

        // Single repair: exact 139 * 4096 B, 0 overread!
        const uint32_t t_single = 64u;
        run_coalesced_roundtrip(plan, shards, sb, &t_single, 1u, LYNX_SINGLE, 0u, nullptr, false, nullptr,
                                139u * 4096u, true);

        // Cross-group pair: exact 268 * 4096 B, 0 overread!
        const uint32_t t_cross[2] = {5u, 42u};
        run_coalesced_roundtrip(plan, shards, sb, t_cross, 2u, LYNX_PAIR, 0u, nullptr, false, nullptr,
                                268u * 4096u, true);

        // Same-group pair (g=0 <= 2 and g=5 > 2): exact 970 * 4096 B, 0 overread!
        const uint32_t t_same_lo[2] = {0u, 16u};
        run_coalesced_roundtrip(plan, shards, sb, t_same_lo, 2u, LYNX_PAIR, 0u, nullptr, false, nullptr,
                                970u * 4096u, true);
        const uint32_t t_same_hi[2] = {5u, 69u};
        run_coalesced_roundtrip(plan, shards, sb, t_same_hi, 2u, LYNX_PAIR, 0u, nullptr, false, nullptr,
                                970u * 4096u, true);

        // Mid-plane split max_transfer = 6144 B (sector = 2048 B) exercises multi-piece assembly!
        lynx_io_limits_t lim_split{};
        lim_split.struct_size  = static_cast<uint32_t>(sizeof(lynx_io_limits_t));
        lim_split.policy       = LYNX_IO_MIN_BYTES;
        lim_split.sector_bytes = 2048u;
        lim_split.max_transfer = 6144u;
        run_coalesced_roundtrip(plan, shards, sb, t_cross, 2u, LYNX_PAIR, 0u, &lim_split, false, nullptr,
                                268u * 4096u, true);

        // Full-MDS 3-target repair via coalesced sources!
        const uint32_t t_three[3] = {1u, 33u, 70u};
        run_coalesced_roundtrip(plan, shards, sb, t_three, 3u, LYNX_FULL, 0u, nullptr, false, nullptr,
                                77u * 65536u, true);
    }
    printf("  PASS: End-to-end A2 4 KiB coalesced repair roundtrips verified on all 6 profiles.\n");
}

// ============================================================================
// Test 4: A3 VTC ("LYNX-STRIPE-V1\0" & "LYNX-LEAF-V1\0") 1-Bit Flip Zero-Mutation
// ============================================================================
void test_a3_vtc_zero_mutation() {
    printf("[Test 4] A3 VTC full-stripe & leaf 1-bit flip zero-mutation tests...\n");

    // Helper: check a buffer is still filled with sentinel byte.
    auto all_sentinel = [](const std::vector<uint8_t>& buf, uint8_t val) {
        for (size_t i = 0u; i < buf.size(); ++i) {
            if (buf[i] != val) return false;
        }
        return true;
    };

    // Test Full-Stripe VTC on 201 (DFT_G3), 212 (F2_257), and 230 (Flat T16)
    const LynxProfile vtc_profiles[3] = {
        LYNX_PROFILE_CYCLIC_DFT_G3,
        LYNX_PROFILE_CYCLIC_F2_257,
        LYNX_PROFILE_TRANSPOSE_FLAT_T16,
    };
    const size_t vtc_subs[3] = {64u, 64u, 256u};

    for (uint32_t pi = 0u; pi < 3u; ++pi) {
        const LynxProfile prof = vtc_profiles[pi];
        const lynx_config_t cfg = make_cfg(prof, LYNX_LAYOUT_AUTO, 64u, 16u, 0u);
        CyclicEnginePlan plan{};
        CHECK_EQ(cyclic_engine_init(&plan, &cfg, LYNX_ISA_AUTO), LYNX_SUCCESS);
        const size_t sb = static_cast<size_t>(plan.alpha) * vtc_subs[pi];

        std::vector<std::vector<uint8_t>> shards(plan.n, std::vector<uint8_t>(sb, 0u));
        for (uint32_t d = 0u; d < plan.k; ++d) {
            fill_pattern(shards[d].data(), sb, 0xA3000u + pi * 1000u + d);
        }
        std::vector<const uint8_t*> d_ptrs(plan.k);
        std::vector<uint8_t*> p_ptrs(plan.r);
        for (uint32_t d = 0u; d < plan.k; ++d) d_ptrs[d] = shards[d].data();
        for (uint32_t p = 0u; p < plan.r; ++p) p_ptrs[p] = shards[plan.k + p].data();

        size_t enc_sz = 0u, ver_sz = 0u, dec_sz = 0u, rep_sz = 0u;
        CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_ENCODE, sb, &enc_sz), LYNX_SUCCESS);
        CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_VERIFY, sb, &ver_sz), LYNX_SUCCESS);
        CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_DECODE_ERASURES, sb, &dec_sz), LYNX_SUCCESS);
        CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_REPAIR, sb, &rep_sz), LYNX_SUCCESS);
        AlignedBuf enc_ws(enc_sz), ver_ws(ver_sz), dec_ws(dec_sz), rep_ws(rep_sz);

        CHECK_EQ(cyclic_engine_encode(plan, d_ptrs.data(), p_ptrs.data(), sb, enc_ws.ptr, enc_ws.bytes),
                 LYNX_SUCCESS);

        // Compute authoritative "LYNX-STRIPE-V1\0" SHA-256 commitment
        std::vector<lynx_ro_t> data_ro(plan.k);
        for (uint32_t d = 0u; d < plan.k; ++d) {
            data_ro[d] = {shards[d].data(), sb};
        }
        lynx_integrity_t stripe_auth{};
        stripe_auth.struct_size = static_cast<uint32_t>(sizeof(lynx_integrity_t));
        stripe_auth.scheme      = LYNX_STRIPE_SHA256;
        stripe_auth.stripe_id   = 0x123456789ABCDEF0ULL + pi;
        stripe_auth.generation  = 42u;
        CHECK_EQ(lynx_internal::integrity::compute_stripe_digest(
                     plan.wire_hash, stripe_auth.stripe_id, stripe_auth.generation,
                     data_ro.data(), plan.k, sb, &stripe_auth.expected_digest),
                 LYNX_SUCCESS);

        // 1) verify_stripe passes with valid auth, fails on 1-bit digest flip, fails on wrong scheme
        std::vector<const uint8_t*> all_ro(plan.n);
        for (uint32_t j = 0u; j < plan.n; ++j) all_ro[j] = shards[j].data();
        CHECK_EQ(cyclic_engine_verify_stripe(plan, all_ro.data(), sb, &stripe_auth, ver_ws.ptr, ver_ws.bytes),
                 LYNX_SUCCESS);

        lynx_integrity_t bad_stripe_auth = stripe_auth;
        bad_stripe_auth.expected_digest.bytes[17] ^= 0x01u;
        CHECK_EQ(cyclic_engine_verify_stripe(plan, all_ro.data(), sb, &bad_stripe_auth, ver_ws.ptr, ver_ws.bytes),
                 LYNX_INTEGRITY_FAILURE);

        lynx_integrity_t wrong_scheme = stripe_auth;
        wrong_scheme.scheme = LYNX_LEAF_SHA256;
        CHECK_EQ(cyclic_engine_verify_stripe(plan, all_ro.data(), sb, &wrong_scheme, ver_ws.ptr, ver_ws.bytes),
                 LYNX_AUTH_REQUIRED);

        // 2) Pre-read auth gate on decode: AUTH_MK / AUTH_PMDS without auth -> LYNX_AUTH_REQUIRED
        std::vector<std::vector<uint8_t>> work = shards;
        std::vector<uint8_t*> rw_all(plan.n);
        for (uint32_t j = 0u; j < plan.n; ++j) rw_all[j] = work[j].data();
        CHECK_EQ(cyclic_engine_decode(plan, rw_all.data(), nullptr, 0u, sb,
                                      LYNX_EC_AUTH_MK, false, nullptr,
                                      dec_ws.ptr, dec_ws.bytes, nullptr, nullptr),
                 LYNX_AUTH_REQUIRED);
        CHECK_EQ(cyclic_engine_decode(plan, rw_all.data(), nullptr, 0u, sb,
                                      LYNX_EC_AUTH_PMDS, false, &wrong_scheme,
                                      dec_ws.ptr, dec_ws.bytes, nullptr, nullptr),
                 LYNX_AUTH_REQUIRED);
        CHECK_EQ(cyclic_engine_decode(plan, rw_all.data(), nullptr, 0u, sb,
                                      LYNX_EC_BOUNDED_DISTANCE, false, &wrong_scheme,
                                      dec_ws.ptr, dec_ws.bytes, nullptr, nullptr),
                 LYNX_INVALID_ARGUMENT);

        // 3) Stealth zero-syndrome digest failure (valid codeword, bad digest -> ZERO mutation!)
        CHECK_EQ(cyclic_engine_decode(plan, rw_all.data(), nullptr, 0u, sb,
                                      LYNX_EC_BOUNDED_DISTANCE, false, &bad_stripe_auth,
                                      dec_ws.ptr, dec_ws.bytes, nullptr, nullptr),
                 LYNX_INTEGRITY_FAILURE);

        // 4) Erasure decode with 1-bit digest flip -> LYNX_INTEGRITY_FAILURE & ZERO caller bytes mutated!
        const uint32_t eras2[2] = {4u, plan.k + 3u};
        memset(work[eras2[0]].data(), 0xA5, sb);
        memset(work[eras2[1]].data(), 0xA5, sb);
        CHECK_EQ(cyclic_engine_decode(plan, rw_all.data(), eras2, 2u, sb,
                                      LYNX_EC_BOUNDED_DISTANCE, false, &bad_stripe_auth,
                                      dec_ws.ptr, dec_ws.bytes, nullptr, nullptr),
                 LYNX_INTEGRITY_FAILURE);
        CHECK(all_sentinel(work[eras2[0]], 0xA5u));
        CHECK(all_sentinel(work[eras2[1]], 0xA5u));

        // Now with valid auth -> succeeds and commits bit-exact shards!
        CHECK_EQ(cyclic_engine_decode(plan, rw_all.data(), eras2, 2u, sb,
                                      LYNX_EC_BOUNDED_DISTANCE, false, &stripe_auth,
                                      dec_ws.ptr, dec_ws.bytes, nullptr, nullptr),
                 LYNX_SUCCESS);
        CHECK(memcmp(work[eras2[0]].data(), shards[eras2[0]].data(), sb) == 0);
        CHECK(memcmp(work[eras2[1]].data(), shards[eras2[1]].data(), sb) == 0);

        // 5) BDD with 1-bit digest flip -> ZERO mutation in shards, out_err_pos, AND out_err_count!
        if (prof != LYNX_PROFILE_TRANSPOSE_FLAT_T16) {
            work = shards;
            for (uint32_t j = 0u; j < plan.n; ++j) rw_all[j] = work[j].data();
            const uint32_t bdd_e = 9u;
            memset(work[bdd_e].data(), 0xA5, sb);
            work[15][13] ^= 0x40u; // 1 silent error
            const std::vector<uint8_t> snap15 = work[15];
            uint32_t err_pos[8] = {777u, 777u, 777u, 777u, 777u, 777u, 777u, 777u};
            uint32_t err_cnt = 555u;

            CHECK_EQ(cyclic_engine_decode(plan, rw_all.data(), &bdd_e, 1u, sb,
                                          LYNX_EC_BOUNDED_DISTANCE, true, &bad_stripe_auth,
                                          dec_ws.ptr, dec_ws.bytes, err_pos, &err_cnt),
                     LYNX_INTEGRITY_FAILURE);
            CHECK(all_sentinel(work[bdd_e], 0xA5u));
            CHECK(memcmp(work[15].data(), snap15.data(), sb) == 0);
            CHECK_EQ(err_cnt, 555u);
            for (uint32_t k = 0u; k < 8u; ++k) CHECK_EQ(err_pos[k], 777u);

            // With valid stripe_auth -> succeeds and publishes!
            CHECK_EQ(cyclic_engine_decode(plan, rw_all.data(), &bdd_e, 1u, sb,
                                          LYNX_EC_BOUNDED_DISTANCE, true, &stripe_auth,
                                          dec_ws.ptr, dec_ws.bytes, err_pos, &err_cnt),
                     LYNX_SUCCESS);
            CHECK_EQ(err_cnt, 1u);
            CHECK_EQ(err_pos[0], 15u);
            CHECK(memcmp(work[bdd_e].data(), shards[bdd_e].data(), sb) == 0);
            CHECK(memcmp(work[15].data(), shards[15].data(), sb) == 0);
        }

        // 6) Partial-repair A3 Leaf VTC ("LYNX-LEAF-V1\0") on repair & repair_from_sources!
        const uint32_t tgt = 6u;
        lynx_range_t lr{};
        lr.node = tgt;
        lr.role = LYNX_STORED;
        lr.off  = 0u;
        lr.len  = sb;
        lynx_leaf_t leaf{};
        leaf.generation = 42u;
        CHECK_EQ(lynx_internal::integrity::compute_leaf_digest(
                     plan.wire_hash, stripe_auth.stripe_id, leaf.generation,
                     lr, shards[tgt].data(), sb, &leaf.digest),
                 LYNX_SUCCESS);

        lynx_integrity_t leaf_auth{};
        leaf_auth.struct_size = static_cast<uint32_t>(sizeof(lynx_integrity_t));
        leaf_auth.scheme      = LYNX_LEAF_SHA256;
        leaf_auth.stripe_id   = stripe_auth.stripe_id;
        leaf_auth.generation  = 42u;
        leaf_auth.leaves      = &leaf;
        leaf_auth.leaf_count  = 1u;

        // Valid leaf VTC via cyclic_engine_repair AND cyclic_engine_repair_from_sources!
        std::vector<uint8_t> out_ok(sb, 0x5Au);
        uint8_t* op_ok[1] = {out_ok.data()};
        CHECK_EQ(cyclic_engine_repair(plan, &tgt, 1u, all_ro.data(), op_ok, sb,
                                      false, &leaf_auth, rep_ws.ptr, rep_ws.bytes, nullptr),
                 LYNX_SUCCESS);
        CHECK(memcmp(out_ok.data(), shards[tgt].data(), sb) == 0);

        run_coalesced_roundtrip(plan, shards, sb, &tgt, 1u, LYNX_REPAIR_AUTO, 0u, nullptr,
                                false, &leaf_auth, 0u, false);

        // 1-bit flip in leaf digest -> LYNX_INTEGRITY_FAILURE & ZERO mutation in target_outs!
        lynx_leaf_t bad_leaf = leaf;
        bad_leaf.digest.bytes[31] ^= 0x80u;
        lynx_integrity_t bad_leaf_auth = leaf_auth;
        bad_leaf_auth.leaves = &bad_leaf;

        std::vector<uint8_t> out_fail(sb, 0x5Au);
        uint8_t* op_fail[1] = {out_fail.data()};
        uint64_t lbytes = 999999u;
        CHECK_EQ(cyclic_engine_repair(plan, &tgt, 1u, all_ro.data(), op_fail, sb,
                                      false, &bad_leaf_auth, rep_ws.ptr, rep_ws.bytes, &lbytes),
                 LYNX_INTEGRITY_FAILURE);
        CHECK(all_sentinel(out_fail, 0x5Au));
        CHECK_EQ(lbytes, 999999u);

        // 1-bit flip in an ACTUALLY READ helper subpacket -> caught by leaf VTC with ZERO mutation!
        std::vector<std::vector<uint8_t>> corrupt_shards = shards;
        const uint32_t bad_helper = (tgt == 0u) ? 1u : 0u;
        if (prof == LYNX_PROFILE_TRANSPOSE_FLAT_T16) {
            const uint32_t g = t16_ext_group(tgt);
            corrupt_shards[bad_helper][static_cast<size_t>(g) * vtc_subs[pi]] ^= 0x01u;
        } else if (prof == LYNX_PROFILE_CYCLIC_F2_257) {
            uint8_t mask[256] = {};
            CHECK_EQ(f2_single_repair_helper_mask(plan.impl.f2, tgt, bad_helper, mask, nullptr),
                     LYNX_SUCCESS);
            uint32_t read_u = 0u;
            while (read_u < 256u && mask[read_u] == 0u) ++read_u;
            CHECK(read_u < 256u);
            corrupt_shards[bad_helper][static_cast<size_t>(read_u) * vtc_subs[pi]] ^= 0x01u;
        } else {
            corrupt_shards[bad_helper][0] ^= 0x01u;
        }
        std::vector<const uint8_t*> corrupt_ro(plan.n);
        for (uint32_t j = 0u; j < plan.n; ++j) corrupt_ro[j] = corrupt_shards[j].data();

        CHECK_EQ(cyclic_engine_repair(plan, &tgt, 1u, corrupt_ro.data(), op_fail, sb,
                                      false, &leaf_auth, rep_ws.ptr, rep_ws.bytes, &lbytes),
                 LYNX_INTEGRITY_FAILURE);
        CHECK(all_sentinel(out_fail, 0x5Au));

        // Coalesced A3 Leaf-VTC rejection tests through cyclic_engine_repair_from_sources():
        // (a) 1-bit flipped leaf digest AND (b) corrupted mapped helper source bytes -> ZERO mutation!
        {
            CyclicRepairPlanRequest creq{};
            creq.targets      = &tgt;
            creq.target_count = 1u;
            creq.method       = LYNX_REPAIR_AUTO;
            size_t me = 0u, ms = 0u, mm = 0u, pws = 0u;
            CHECK_EQ(cyclic_engine_plan_repair_bounds(plan, 1u, &me, &ms, &mm), LYNX_SUCCESS);
            CHECK_EQ(cyclic_engine_plan_repair_workspace_bytes(plan, sb, &creq, &pws), LYNX_SUCCESS);
            AlignedBuf p_ws(pws);
            std::vector<lynx_range_t>  ex(me);
            std::vector<lynx_source_t> sr(ms);
            std::vector<lynx_piece_t>  mp(mm);
            lynx_internal::io::CoalesceOutputs io_out{};
            io_out.exact = ex.data(); io_out.exact_cap = ex.size();
            io_out.sources = sr.data(); io_out.sources_cap = sr.size();
            io_out.map = mp.data(); io_out.map_cap = mp.size();
            CHECK_EQ(cyclic_engine_plan_repair(plan, sb, &creq, p_ws.ptr, p_ws.bytes, &io_out), LYNX_SUCCESS);

            std::vector<std::vector<uint8_t>> phys(io_out.source_count);
            std::vector<lynx_ro_t> sviews(io_out.source_count);
            for (size_t s = 0u; s < io_out.source_count; ++s) {
                phys[s] = read_physical_source(shards[io_out.sources[s].node],
                                               io_out.sources[s].off, io_out.sources[s].len);
                sviews[s] = {phys[s].data(), phys[s].size()};
            }
            size_t rws_sz = 0u;
            CHECK_EQ(cyclic_engine_repair_from_sources_workspace_bytes(plan, 1u, &io_out, sb, &rws_sz),
                     LYNX_SUCCESS);
            AlignedBuf r_ws(rws_sz);

            // (a) Bad leaf digest on clean coalesced sources
            std::vector<uint8_t> co_fail(sb, 0x5Au);
            uint8_t* cop[1] = {co_fail.data()};
            CHECK_EQ(cyclic_engine_repair_from_sources(
                         plan, &tgt, 1u, &io_out, sviews.data(), sviews.size(),
                         cop, sb, false, &bad_leaf_auth, r_ws.ptr, r_ws.bytes),
                     LYNX_INTEGRITY_FAILURE);
            CHECK(all_sentinel(co_fail, 0x5Au));

            // (b) Corrupt 1 mapped helper byte inside phys[io_out.map[0].buffer] on valid leaf_auth
            const lynx_piece_t& p0 = io_out.map[0];
            phys[p0.buffer][static_cast<size_t>(p0.buffer_off)] ^= 0x01u;
            CHECK_EQ(cyclic_engine_repair_from_sources(
                         plan, &tgt, 1u, &io_out, sviews.data(), sviews.size(),
                         cop, sb, false, &leaf_auth, r_ws.ptr, r_ws.bytes),
                     LYNX_INTEGRITY_FAILURE);
            CHECK(all_sentinel(co_fail, 0x5Au));
        }

        if (prof == LYNX_PROFILE_CYCLIC_DFT_G3) {
            // Row-15 witness check alone (auth == nullptr) catches corrupted helper in any
            // distinct beta^15 coset (here node 20 is in group 0's 2nd 15-element coset)
            // with ZERO mutation in target_outs!
            std::vector<std::vector<uint8_t>> wit_shards = shards;
            const uint32_t peer_other_coset = 20u;
            const uint32_t phys0 = dft_phys_of_logical(plan.impl.dft, 0u, 0u); // logical w=(0,0) on hyperplane z0==0!
            wit_shards[peer_other_coset][static_cast<size_t>(phys0) * vtc_subs[pi]] ^= 0x04u;
            std::vector<const uint8_t*> wit_ro(plan.n);
            for (uint32_t j = 0u; j < plan.n; ++j) wit_ro[j] = wit_shards[j].data();
            CHECK_EQ(cyclic_engine_repair(plan, &tgt, 1u, wit_ro.data(), op_fail, sb,
                                          true, nullptr, rep_ws.ptr, rep_ws.bytes, &lbytes),
                     LYNX_INTEGRITY_FAILURE);
            CHECK(all_sentinel(out_fail, 0x5Au));
        }

        // T16 out-of-order 2-target pair Leaf VTC ({42, 5} with canonical sorted leaves {5, 42})!
        if (prof == LYNX_PROFILE_TRANSPOSE_FLAT_T16) {
            const uint32_t pair_unsorted[2] = {42u, 5u};
            lynx_range_t r0{5u, LYNX_STORED, 0u, sb};
            lynx_range_t r1{42u, LYNX_STORED, 0u, sb};
            lynx_leaf_t pair_leaves[2];
            pair_leaves[0].generation = 42u;
            pair_leaves[1].generation = 42u;
            CHECK_EQ(lynx_internal::integrity::compute_leaf_digest(
                         plan.wire_hash, stripe_auth.stripe_id, 42u, r0,
                         shards[5].data(), sb, &pair_leaves[0].digest),
                     LYNX_SUCCESS);
            CHECK_EQ(lynx_internal::integrity::compute_leaf_digest(
                         plan.wire_hash, stripe_auth.stripe_id, 42u, r1,
                         shards[42].data(), sb, &pair_leaves[1].digest),
                     LYNX_SUCCESS);

            lynx_integrity_t pair_auth{};
            pair_auth.struct_size = static_cast<uint32_t>(sizeof(lynx_integrity_t));
            pair_auth.scheme      = LYNX_LEAF_SHA256;
            pair_auth.stripe_id   = stripe_auth.stripe_id;
            pair_auth.generation  = 42u;
            pair_auth.leaves      = pair_leaves;
            pair_auth.leaf_count  = 2u;

            run_coalesced_roundtrip(plan, shards, sb, pair_unsorted, 2u, LYNX_PAIR, 0u, nullptr,
                                    false, &pair_auth, 268u * vtc_subs[pi], false);

            // Flip 1 bit in second leaf -> ZERO bytes mutated in EITHER target_out (contiguous AND coalesced)!
            pair_leaves[1].digest.bytes[0] ^= 0x01u;
            std::vector<uint8_t> po0(sb, 0x5Au), po1(sb, 0x5Au);
            uint8_t* pop[2] = {po0.data(), po1.data()};
            CHECK_EQ(cyclic_engine_repair(plan, pair_unsorted, 2u, all_ro.data(), pop, sb,
                                          false, &pair_auth, rep_ws.ptr, rep_ws.bytes, nullptr),
                     LYNX_INTEGRITY_FAILURE);
            CHECK(all_sentinel(po0, 0x5Au));
            CHECK(all_sentinel(po1, 0x5Au));

            // Also reject flipped pair leaf digest AND corrupted mapped helper via cyclic_engine_repair_from_sources!
            CyclicRepairPlanRequest preq{};
            preq.targets      = pair_unsorted;
            preq.target_count = 2u;
            preq.method       = LYNX_PAIR;
            size_t me = 0u, ms = 0u, mm = 0u, pws = 0u;
            CHECK_EQ(cyclic_engine_plan_repair_bounds(plan, 2u, &me, &ms, &mm), LYNX_SUCCESS);
            CHECK_EQ(cyclic_engine_plan_repair_workspace_bytes(plan, sb, &preq, &pws), LYNX_SUCCESS);
            AlignedBuf p_ws(pws);
            std::vector<lynx_range_t>  ex(me);
            std::vector<lynx_source_t> sr(ms);
            std::vector<lynx_piece_t>  mp(mm);
            lynx_internal::io::CoalesceOutputs io_p{};
            io_p.exact = ex.data(); io_p.exact_cap = ex.size();
            io_p.sources = sr.data(); io_p.sources_cap = sr.size();
            io_p.map = mp.data(); io_p.map_cap = mp.size();
            CHECK_EQ(cyclic_engine_plan_repair(plan, sb, &preq, p_ws.ptr, p_ws.bytes, &io_p), LYNX_SUCCESS);
            std::vector<std::vector<uint8_t>> phys(io_p.source_count);
            std::vector<lynx_ro_t> sviews(io_p.source_count);
            for (size_t s = 0u; s < io_p.source_count; ++s) {
                phys[s] = read_physical_source(shards[io_p.sources[s].node],
                                               io_p.sources[s].off, io_p.sources[s].len);
                sviews[s] = {phys[s].data(), phys[s].size()};
            }
            size_t rws_sz = 0u;
            CHECK_EQ(cyclic_engine_repair_from_sources_workspace_bytes(plan, 2u, &io_p, sb, &rws_sz),
                     LYNX_SUCCESS);
            AlignedBuf r_ws(rws_sz);
            CHECK_EQ(cyclic_engine_repair_from_sources(
                         plan, pair_unsorted, 2u, &io_p, sviews.data(), sviews.size(),
                         pop, sb, false, &pair_auth, r_ws.ptr, r_ws.bytes),
                     LYNX_INTEGRITY_FAILURE);
            CHECK(all_sentinel(po0, 0x5Au));
            CHECK(all_sentinel(po1, 0x5Au));

            // Restore valid leaf digest, corrupt 1 mapped helper byte -> ZERO bytes mutated in EITHER target_out!
            pair_leaves[1].digest.bytes[0] ^= 0x01u;
            phys[io_p.map[0].buffer][static_cast<size_t>(io_p.map[0].buffer_off)] ^= 0x02u;
            CHECK_EQ(cyclic_engine_repair_from_sources(
                         plan, pair_unsorted, 2u, &io_p, sviews.data(), sviews.size(),
                         pop, sb, false, &pair_auth, r_ws.ptr, r_ws.bytes),
                     LYNX_INTEGRITY_FAILURE);
            CHECK(all_sentinel(po0, 0x5Au));
            CHECK(all_sentinel(po1, 0x5Au));
        }
    }
    printf("  PASS: A3 VTC full-stripe, leaf, & Row-15 witness 1-bit flip zero-mutation verified.\n");
}

// ============================================================================
// Test 5: Plan Sizes, ISA Guards, Alignment, Workspace, Overlap & Missing Slice
// ============================================================================
void test_edge_and_hygiene_guards() {
    printf("[Test 5] Plan sizes, ISA guards, alignment, workspace & overlap checks...\n");

    CHECK(sizeof(CyclicEnginePlan) <= 4096u);
    CHECK(sizeof(DftPlan) <= 4096u);
    CHECK(sizeof(F2Plan) <= 4096u);
    CHECK(sizeof(FlatT16Plan) <= 4096u);

    const lynx_config_t cfg = make_cfg(LYNX_PROFILE_CYCLIC_DFT_G3, LYNX_LAYOUT_GRAY_BUCKET, 64u, 16u, 0u);
    CyclicEnginePlan plan{};

    // Unknown ISA -> LYNX_INVALID_ARGUMENT; unsupported ISA (NEON on x86_64) -> LYNX_PLATFORM_UNSUPPORTED
    CHECK_EQ(cyclic_engine_init(&plan, &cfg, 99u), LYNX_INVALID_ARGUMENT);
    if (!lynx_internal::isa_is_supported(LYNX_ISA_NEON)) {
        CHECK_EQ(cyclic_engine_init(&plan, &cfg, LYNX_ISA_NEON), LYNX_PLATFORM_UNSUPPORTED);
    }
    CHECK_EQ(cyclic_engine_init(&plan, &cfg, LYNX_ISA_AUTO), LYNX_SUCCESS);

    const size_t sb = 225u * 64u;
    size_t enc_sz = 0u, rep_sz = 0u, dec_sz = 0u;
    CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_ENCODE, sb, &enc_sz), LYNX_SUCCESS);
    CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_REPAIR, sb, &rep_sz), LYNX_SUCCESS);
    CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_DECODE_ERASURES, sb, &dec_sz), LYNX_SUCCESS);
    AlignedBuf ws((dec_sz > enc_sz ? dec_sz : enc_sz) + 128u);

    std::vector<std::vector<uint8_t>> shards(plan.n, std::vector<uint8_t>(sb, 0x33u));
    std::vector<const uint8_t*> d_ptrs(plan.k);
    std::vector<uint8_t*> p_ptrs(plan.r);
    std::vector<uint8_t*> rw_all(plan.n);
    std::vector<const uint8_t*> ro_all(plan.n);
    for (uint32_t d = 0u; d < plan.k; ++d) d_ptrs[d] = shards[d].data();
    for (uint32_t p = 0u; p < plan.r; ++p) p_ptrs[p] = shards[plan.k + p].data();
    for (uint32_t j = 0u; j < plan.n; ++j) {
        rw_all[j] = shards[j].data();
        ro_all[j] = shards[j].data();
    }

    // Bad alignment & workspace too small
    CHECK_EQ(cyclic_engine_encode(plan, d_ptrs.data(), p_ptrs.data(), sb, ws.u8() + 1u, enc_sz),
             LYNX_BAD_ALIGNMENT);
    CHECK_EQ(cyclic_engine_encode(plan, d_ptrs.data(), p_ptrs.data(), sb, ws.ptr, enc_sz - 1u),
             LYNX_WORKSPACE_TOO_SMALL);
    // Parity overlapping data -> LYNX_OVERLAP
    p_ptrs[0] = shards[0].data();
    CHECK_EQ(cyclic_engine_encode(plan, d_ptrs.data(), p_ptrs.data(), sb, ws.ptr, ws.bytes),
             LYNX_OVERLAP);
    p_ptrs[0] = shards[plan.k].data();

    // Duplicate erasure -> LYNX_DUPLICATE
    const uint32_t dup_eras[2] = {3u, 3u};
    CHECK_EQ(cyclic_engine_decode(plan, rw_all.data(), dup_eras, 2u, sb,
                                  LYNX_EC_BOUNDED_DISTANCE, false, nullptr,
                                  ws.ptr, ws.bytes, nullptr, nullptr),
             LYNX_DUPLICATE);

    // Target output overlapping surviving helper shard -> LYNX_OVERLAP
    const uint32_t tgt = 2u;
    uint8_t* bad_out[1] = {shards[3].data()};
    CHECK_EQ(cyclic_engine_repair(plan, &tgt, 1u, ro_all.data(), bad_out, sb,
                                  false, nullptr, ws.ptr, ws.bytes, nullptr),
             LYNX_OVERLAP);

    // Bound shard size mismatch -> LYNX_INVALID_SIZE
    const lynx_config_t bound_cfg = make_cfg(LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR, 64u, 16u, 65536u);
    CyclicEnginePlan t16_plan{};
    CHECK_EQ(cyclic_engine_init(&t16_plan, &bound_cfg, LYNX_ISA_AUTO), LYNX_SUCCESS);
    size_t dummy_ws = 0u;
    CHECK_EQ(cyclic_engine_workspace_bytes(t16_plan, CYCLIC_OP_ENCODE, 32768u, &dummy_ws),
             LYNX_INVALID_SIZE);
    CHECK_EQ(cyclic_engine_workspace_bytes(t16_plan, CYCLIC_OP_DECODE_BDD, 65536u, &dummy_ws),
             LYNX_UNSUPPORTED);

    // Workspace overlapping req->limits->resident -> LYNX_OVERLAP before touching workspace!
    {
        CyclicRepairPlanRequest oreq{};
        oreq.targets      = &tgt;
        oreq.target_count = 1u;
        oreq.method       = LYNX_REPAIR_AUTO;
        size_t me = 0u, ms = 0u, mm = 0u, pws = 0u;
        CHECK_EQ(cyclic_engine_plan_repair_bounds(plan, 1u, &me, &ms, &mm), LYNX_SUCCESS);
        lynx_io_limits_t olim{};
        olim.struct_size    = static_cast<uint32_t>(sizeof(lynx_io_limits_t));
        olim.policy         = LYNX_IO_MIN_BYTES;
        olim.sector_bytes   = 4096u;
        olim.resident_count = 1u;
        oreq.limits         = &olim;
        CHECK_EQ(cyclic_engine_plan_repair_workspace_bytes(plan, sb, &oreq, &pws), LYNX_SUCCESS);
        AlignedBuf ows(pws);
        memset(ows.ptr, 0x3Cu, ows.bytes);
        lynx_range_t* res_in_ws = reinterpret_cast<lynx_range_t*>(ows.u8() + 64u);
        res_in_ws->node = 0u;
        res_in_ws->role = LYNX_STORED;
        res_in_ws->off  = 0u;
        res_in_ws->len  = 4096u;
        olim.resident = res_in_ws;
        std::vector<lynx_range_t>  ex(me);
        std::vector<lynx_source_t> sr(ms);
        std::vector<lynx_piece_t>  mp(mm);
        lynx_internal::io::CoalesceOutputs oout{};
        oout.exact = ex.data(); oout.exact_cap = ex.size();
        oout.sources = sr.data(); oout.sources_cap = sr.size();
        oout.map = mp.data(); oout.map_cap = mp.size();
        CHECK_EQ(cyclic_engine_plan_repair(plan, sb, &oreq, ows.ptr, ows.bytes, &oout), LYNX_OVERLAP);
        // Verify ENTIRE workspace (including res_in_ws) was untouched!
        CHECK_EQ(res_in_ws->len, 4096u);
        for (size_t i = 0u; i < 64u; ++i) CHECK_EQ(ows.u8()[i], 0x3Cu);
        for (size_t i = 64u + sizeof(lynx_range_t); i < ows.bytes; ++i) CHECK_EQ(ows.u8()[i], 0x3Cu);

        // [C1-R1-P1-1] Truncated req->limits->struct_size -> LYNX_ABI_MISMATCH!
        lynx_io_limits_t trunc_lim{};
        trunc_lim.struct_size = 4u;
        oreq.limits = &trunc_lim;
        size_t dummy_pws = 0u;
        CHECK_EQ(cyclic_engine_plan_repair_workspace_bytes(plan, sb, &oreq, &dummy_pws), LYNX_ABI_MISMATCH);
        CHECK_EQ(cyclic_engine_plan_repair(plan, sb, &oreq, ows.ptr, ows.bytes, &oout), LYNX_ABI_MISMATCH);

        // [C1-R1-P1-1] Huge max_transfer = UINT64_MAX must NOT wrap/overflow!
        lynx_io_limits_t huge_lim{};
        huge_lim.struct_size  = static_cast<uint32_t>(sizeof(lynx_io_limits_t));
        huge_lim.policy       = LYNX_IO_MIN_BYTES;
        huge_lim.sector_bytes = 4096u;
        huge_lim.max_transfer = UINT64_MAX;
        oreq.limits = &huge_lim;
        CHECK_EQ(cyclic_engine_plan_repair_workspace_bytes(plan, sb, &oreq, &dummy_pws), LYNX_SUCCESS);

        // [C1-R1-P1-2] Writable out->exact overlapping req->targets -> LYNX_OVERLAP before mutation!
        oreq.limits = nullptr;
        ex[0].node = 2u;
        oreq.targets = &ex[0].node;
        CHECK_EQ(cyclic_engine_plan_repair(plan, sb, &oreq, ows.ptr, ows.bytes, &oout), LYNX_OVERLAP);
        CHECK_EQ(ex[0].node, 2u);
    }

    // [C1-R1-P1-5] Corrupted plan arithmetic invariant (k = UINT32_MAX, r = 81, n = 80) -> LYNX_INVALID_ARGUMENT!
    {
        CyclicEnginePlan bad_plan = plan;
        bad_plan.k = UINT32_MAX;
        bad_plan.r = 81u;
        bad_plan.n = 80u;
        size_t d_ws = 0u;
        CHECK_EQ(cyclic_engine_workspace_bytes(bad_plan, CYCLIC_OP_ENCODE, sb, &d_ws), LYNX_INVALID_ARGUMENT);
        CHECK_EQ(cyclic_engine_verify_stripe(bad_plan, ro_all.data(), sb, nullptr, ws.ptr, ws.bytes),
                 LYNX_INVALID_ARGUMENT);
    }

    // [P2-2] cfg.family == 0 auto-resolves wide profile cleanly via describe_config_or_wire()!
    {
        lynx_config_t auto_fam = make_cfg(LYNX_PROFILE_CYCLIC_DFT_G3, LYNX_LAYOUT_AUTO, 64u, 16u, 0u);
        auto_fam.family = 0u;
        CyclicEnginePlan auto_plan{};
        CHECK_EQ(cyclic_engine_init(&auto_plan, &auto_fam, LYNX_ISA_AUTO), LYNX_SUCCESS);
        CHECK_EQ(auto_plan.profile, static_cast<LynxProfile>(LYNX_PROFILE_CYCLIC_DFT_G3));
    }

    // [C1-R1-P0-1, P0-2, P1-3] CoalesceOutputs capacity, identity binding, overlap/target-node exact[], & all-LYNX_ZERO!
    {
        CHECK_EQ(cyclic_engine_encode(plan, d_ptrs.data(), p_ptrs.data(), sb, ws.ptr, ws.bytes), LYNX_SUCCESS);
        CyclicRepairPlanRequest req{};
        req.targets      = &tgt;
        req.target_count = 1u;
        req.method       = LYNX_REPAIR_AUTO;
        size_t me = 0u, ms = 0u, mm = 0u, pws = 0u;
        CHECK_EQ(cyclic_engine_plan_repair_bounds(plan, 1u, &me, &ms, &mm), LYNX_SUCCESS);
        CHECK_EQ(cyclic_engine_plan_repair_workspace_bytes(plan, sb, &req, &pws), LYNX_SUCCESS);
        AlignedBuf plan_ws(pws);
        std::vector<lynx_range_t>  ex(me);
        std::vector<lynx_source_t> sr(ms);
        std::vector<lynx_piece_t>  mp(mm);
        lynx_internal::io::CoalesceOutputs io_out{};
        io_out.exact = ex.data(); io_out.exact_cap = ex.size();
        io_out.sources = sr.data(); io_out.sources_cap = sr.size();
        io_out.map = mp.data(); io_out.map_cap = mp.size();
        CHECK_EQ(cyclic_engine_plan_repair(plan, sb, &req, plan_ws.ptr, plan_ws.bytes, &io_out), LYNX_SUCCESS);

        std::vector<std::vector<uint8_t>> phys(io_out.source_count);
        std::vector<lynx_ro_t> sviews(io_out.source_count);
        for (size_t s = 0u; s < io_out.source_count; ++s) {
            const lynx_source_t& sc = io_out.sources[s];
            phys[s] = read_physical_source(shards[sc.node], sc.off, sc.len);
            sviews[s] = {phys[s].data(), phys[s].size()};
        }
        size_t rws_sz = 0u;
        CHECK_EQ(cyclic_engine_repair_from_sources_workspace_bytes(plan, 1u, &io_out, sb, &rws_sz), LYNX_SUCCESS);
        AlignedBuf rws(rws_sz);
        std::vector<uint8_t> out_t(sb, 0x7Eu);
        uint8_t* op[1] = {out_t.data()};

        // (a) [P0-1] exact_count > exact_cap and map_count > map_cap -> LYNX_INVALID_ARGUMENT!
        {
            auto bad_cap = io_out;
            bad_cap.exact_cap = 1u;
            size_t tmp_ws = 0u;
            CHECK_EQ(cyclic_engine_repair_from_sources_workspace_bytes(plan, 1u, &bad_cap, sb, &tmp_ws),
                     LYNX_INVALID_ARGUMENT);
            CHECK_EQ(cyclic_engine_repair_from_sources(plan, &tgt, 1u, &bad_cap, sviews.data(), sviews.size(),
                                                       op, sb, false, nullptr, rws.ptr, rws.bytes),
                     LYNX_INVALID_ARGUMENT);
            auto bad_mcap = io_out;
            bad_mcap.map_cap = 1u;
            CHECK_EQ(cyclic_engine_repair_from_sources_workspace_bytes(plan, 1u, &bad_mcap, sb, &tmp_ws),
                     LYNX_INVALID_ARGUMENT);
        }

        // (b) [P0-2] Swapped physical-source mp.buffer (wrong node!) -> LYNX_BAD_SLICE, zero mutation!
        {
            std::vector<lynx_piece_t> sw_mp(mp.begin(), mp.begin() + static_cast<ptrdiff_t>(io_out.map_count));
            size_t swap_i = 0u, swap_j = 1u;
            while (swap_j < sw_mp.size() &&
                   io_out.sources[sw_mp[swap_j].buffer].node == io_out.sources[sw_mp[swap_i].buffer].node) {
                ++swap_j;
            }
            CHECK(swap_j < sw_mp.size());
            const uint32_t tmp_b = sw_mp[swap_i].buffer;
            sw_mp[swap_i].buffer = sw_mp[swap_j].buffer;
            sw_mp[swap_j].buffer = tmp_b;
            auto bad_sw = io_out;
            bad_sw.map = sw_mp.data();
            CHECK_EQ(cyclic_engine_repair_from_sources(plan, &tgt, 1u, &bad_sw, sviews.data(), sviews.size(),
                                                       op, sb, false, nullptr, rws.ptr, rws.bytes),
                     LYNX_BAD_SLICE);
            for (size_t i = 0u; i < sb; ++i) CHECK_EQ(out_t[i], 0x7Eu);
        }

        // (c) [P0-2] Shifted src.off (region == LYNX_NONE offset mismatch!) -> LYNX_BAD_SLICE!
        {
            std::vector<lynx_source_t> sh_sr(sr.begin(), sr.begin() + static_cast<ptrdiff_t>(io_out.source_count));
            sh_sr[0].off += 64u;
            auto bad_off = io_out;
            bad_off.sources = sh_sr.data();
            CHECK_EQ(cyclic_engine_repair_from_sources(plan, &tgt, 1u, &bad_off, sviews.data(), sviews.size(),
                                                       op, sb, false, nullptr, rws.ptr, rws.bytes),
                     LYNX_BAD_SLICE);
        }

        // (d) [P1-3] Duplicate/overlapping exact[] (unsorted) AND target-node exact[] -> LYNX_BAD_SLICE!
        {
            std::vector<lynx_range_t> dup_ex(ex.begin(), ex.begin() + static_cast<ptrdiff_t>(io_out.exact_count));
            std::vector<lynx_piece_t> dup_mp(mp.begin(), mp.begin() + static_cast<ptrdiff_t>(io_out.map_count));
            dup_ex.push_back(dup_ex[0]); // duplicate of exact[0] placed at end (unsorted!)
            lynx_piece_t extra_p = dup_mp[0];
            extra_p.slot = static_cast<uint32_t>(dup_ex.size() - 1u);
            dup_mp.push_back(extra_p);
            auto bad_dup = io_out;
            bad_dup.exact = dup_ex.data(); bad_dup.exact_cap = dup_ex.size(); bad_dup.exact_count = dup_ex.size();
            bad_dup.map = dup_mp.data(); bad_dup.map_cap = dup_mp.size(); bad_dup.map_count = dup_mp.size();
            size_t tmp_ws = 0u;
            CHECK_EQ(cyclic_engine_repair_from_sources_workspace_bytes(plan, 1u, &bad_dup, sb, &tmp_ws),
                     LYNX_SUCCESS);
            AlignedBuf dup_ws(tmp_ws);
            CHECK_EQ(cyclic_engine_repair_from_sources(plan, &tgt, 1u, &bad_dup, sviews.data(), sviews.size(),
                                                       op, sb, false, nullptr, dup_ws.ptr, dup_ws.bytes),
                     LYNX_BAD_SLICE);

            // Target-node exact[]
            std::vector<lynx_range_t> tgt_ex(ex.begin(), ex.begin() + static_cast<ptrdiff_t>(io_out.exact_count));
            std::vector<lynx_source_t> tgt_sr(sr.begin(), sr.begin() + static_cast<ptrdiff_t>(io_out.source_count));
            tgt_ex[0].node = tgt;
            tgt_sr[io_out.map[0].buffer].node = tgt;
            auto bad_tgt = io_out;
            bad_tgt.exact = tgt_ex.data();
            bad_tgt.sources = tgt_sr.data();
            CHECK_EQ(cyclic_engine_repair_from_sources(plan, &tgt, 1u, &bad_tgt, sviews.data(), sviews.size(),
                                                       op, sb, false, nullptr, rws.ptr, rws.bytes),
                     LYNX_BAD_SLICE);
        }

        // (e) [P0-1] Valid all-LYNX_ZERO plan with source_count == 0 && sources == nullptr -> LYNX_SUCCESS (all-zero target)!
        {
            std::vector<lynx_piece_t> z_mp(io_out.exact_count);
            for (size_t e = 0u; e < io_out.exact_count; ++e) {
                z_mp[e].slot       = static_cast<uint32_t>(e);
                z_mp[e].buffer     = LYNX_ZERO;
                z_mp[e].slot_off   = 0u;
                z_mp[e].buffer_off = 0u;
                z_mp[e].len        = io_out.exact[e].len;
            }
            lynx_internal::io::CoalesceOutputs z_io{};
            z_io.exact       = io_out.exact;
            z_io.exact_cap   = io_out.exact_cap;
            z_io.exact_count = io_out.exact_count;
            z_io.sources     = nullptr;
            z_io.sources_cap = 0u;
            z_io.source_count = 0u;
            z_io.map         = z_mp.data();
            z_io.map_cap     = z_mp.size();
            z_io.map_count   = z_mp.size();
            size_t z_ws_sz = 0u;
            CHECK_EQ(cyclic_engine_repair_from_sources_workspace_bytes(plan, 1u, &z_io, sb, &z_ws_sz),
                     LYNX_SUCCESS);
            AlignedBuf z_ws(z_ws_sz);
            std::vector<uint8_t> z_out(sb, 0xCCu);
            uint8_t* zop[1] = {z_out.data()};
            CHECK_EQ(cyclic_engine_repair_from_sources(plan, &tgt, 1u, &z_io, nullptr, 0u,
                                                       zop, sb, true, nullptr, z_ws.ptr, z_ws.bytes),
                     LYNX_SUCCESS);
            for (size_t i = 0u; i < sb; ++i) CHECK_EQ(z_out[i], 0u);
        }

        // (f) Missing slice in io_plan -> LYNX_BAD_SLICE with zero mutation in target_outs!
        const size_t dropped_slot = io_out.exact_count - 1u;
        io_out.exact_count -= 1u;
        size_t new_mc = 0u;
        for (size_t i = 0u; i < io_out.map_count; ++i) {
            if (io_out.map[i].slot != dropped_slot) {
                io_out.map[new_mc++] = io_out.map[i];
            }
        }
        io_out.map_count = new_mc;
        CHECK_EQ(cyclic_engine_repair_from_sources_workspace_bytes(plan, 1u, &io_out, sb, &rws_sz), LYNX_SUCCESS);
        AlignedBuf rws2(rws_sz);
        CHECK_EQ(cyclic_engine_repair_from_sources(plan, &tgt, 1u, &io_out,
                                                   sviews.data(), sviews.size(), op, sb,
                                                   false, nullptr, rws2.ptr, rws2.bytes),
                 LYNX_BAD_SLICE);
        for (size_t i = 0u; i < sb; ++i) {
            CHECK_EQ(out_t[i], 0x7Eu);
        }
    }

    printf("  PASS: Plan sizes (CyclicEnginePlan=%zu B <= 4096 B) & all edge/overlap guards passed.\n",
           sizeof(CyclicEnginePlan));
}

// ============================================================================
// Test 6: Cycle-1 Deep Boundary, +0 B WS Contract, Partial-Tile & Flip Matrix
// ============================================================================
void test_cycle1_regressions_and_ws_contracts(const std::vector<LynxCpuIsa>& isas) {
    printf("[Test 6] Cycle-1 +0 B WS contracts, partial tiles, r>16, & verify 1-bit flips across %zu ISAs...\n",
           isas.size());

    // 1. Frozen +0 B Workspace Size Contracts for all 6 canonical 64+16 profiles (backend + engine exact ==).
    {
        struct WsContract {
            LynxProfile prof;
            LynxLayout  layout;
            size_t      shard_bytes;
            size_t      b_enc;
            size_t      b_ver;
            size_t      b_rep;
            size_t      b_dec;
            size_t      eng_rep;
            size_t      eng_dec;
        };
        static const WsContract kWsContracts[] = {
            {LYNX_PROFILE_CYCLIC_DFT_G3,      LYNX_LAYOUT_GRAY_BUCKET, 273600u,    4096u,    256u,     256u,  550208u, 4927808u, 4927808u},
            {LYNX_PROFILE_CYCLIC_DFT_G4,      LYNX_LAYOUT_GRAY_BUCKET, 270000u,    4096u,    256u,     256u, 4537600u, 8857856u, 8857856u},
            {LYNX_PROFILE_CYCLIC_F2_255,      LYNX_LAYOUT_LINEAR,      262144u,  581248u,  16320u,   65280u,  581248u, 4775552u, 4775552u},
            {LYNX_PROFILE_CYCLIC_F2_257,      LYNX_LAYOUT_LINEAR,      262144u,  626368u,  16448u,      64u,  626368u, 4820672u, 4820672u},
            {LYNX_PROFILE_CYCLIC_F2_4369,     LYNX_LAYOUT_LINEAR,      262144u, 5062912u, 139840u,  279616u, 5062912u, 9257216u, 9257216u},
            {LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR,      262144u,  396288u,     64u, 1352192u, 1352192u, 5546496u, 5546496u},
        };
        for (size_t i = 0u; i < sizeof(kWsContracts) / sizeof(kWsContracts[0]); ++i) {
            const WsContract& wc = kWsContracts[i];
            const lynx_config_t cfg = make_cfg(wc.prof, wc.layout, 64u, 16u, 0u);
            CyclicEnginePlan plan{};
            CHECK_EQ(cyclic_engine_init(&plan, &cfg, LYNX_ISA_AUTO), LYNX_SUCCESS);

            // Assert exact backend workspace sizes (+0 B vs frozen C0).
            if (wc.prof == LYNX_PROFILE_CYCLIC_DFT_G3 || wc.prof == LYNX_PROFILE_CYCLIC_DFT_G4) {
                CHECK_EQ(detail::dft_simd_encode_ws_bytes(plan.impl.dft), wc.b_enc);
                CHECK_EQ(detail::dft_simd_verify_ws_bytes(plan.impl.dft), wc.b_ver);
                CHECK_EQ(detail::dft_simd_repair_ws_bytes(plan.impl.dft), wc.b_rep);
                CHECK_EQ(detail::dft_simd_decode_ws_bytes(plan.impl.dft), wc.b_dec);
            } else if (wc.prof == LYNX_PROFILE_TRANSPOSE_FLAT_T16) {
                CHECK_EQ(detail::t16_simd_encode_ws_bytes(), wc.b_enc);
                CHECK_EQ(detail::t16_simd_verify_ws_bytes(), wc.b_ver);
                CHECK_EQ(detail::t16_simd_repair_ws_bytes(), wc.b_rep);
                CHECK_EQ(detail::t16_simd_decode_ws_bytes(), wc.b_dec);
            } else {
                CHECK_EQ(detail::f2_simd_encode_ws_bytes(plan.impl.f2), wc.b_enc);
                CHECK_EQ(detail::f2_simd_verify_ws_bytes(plan.impl.f2), wc.b_ver);
                CHECK_EQ(detail::f2_simd_repair_ws_bytes(plan.impl.f2), wc.b_rep);
                CHECK_EQ(detail::f2_simd_decode_ws_bytes(plan.impl.f2), wc.b_dec);
            }

            // Assert exact engine workspace totals (+0 B vs frozen C0).
            size_t enc = 0u, ver = 0u, rep = 0u, dec = 0u;
            CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_ENCODE, wc.shard_bytes, &enc), LYNX_SUCCESS);
            CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_VERIFY, wc.shard_bytes, &ver), LYNX_SUCCESS);
            CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_REPAIR, wc.shard_bytes, &rep), LYNX_SUCCESS);
            CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_DECODE_ERASURES, wc.shard_bytes, &dec), LYNX_SUCCESS);
            CHECK_EQ(enc, wc.b_enc);
            CHECK_EQ(ver, wc.b_ver);
            CHECK_EQ(rep, wc.eng_rep);
            CHECK_EQ(dec, wc.eng_dec);
            if (wc.prof != LYNX_PROFILE_TRANSPOSE_FLAT_T16) {
                size_t bdd = 0u;
                CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_DECODE_BDD, wc.shard_bytes, &bdd), LYNX_SUCCESS);
                CHECK_EQ(bdd, wc.eng_dec);
            }
        }
    }

    // 2. T16 230 partial-tile stripes (n_st < 64/128/256), m=1 same-group e=4, e in {1,2,3,4,8,12,16},
    //    AND 1-bit corruption rejection in BOTH compact-stack (vws=64B) AND fast L2-resident (dws) verify!
    {
        static const size_t kT16Subs[] = {16u, 48u, 112u, 1040u, 2064u};
        const lynx_config_t cfg = make_cfg(LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR, 64u, 16u, 0u);
        CyclicEnginePlan ref_plan{};
        CHECK_EQ(cyclic_engine_init(&ref_plan, &cfg, LYNX_ISA_SCALAR), LYNX_SUCCESS);

        for (size_t si = 0u; si < sizeof(kT16Subs) / sizeof(kT16Subs[0]); ++si) {
            const size_t sub = kT16Subs[si];
            const size_t sb  = 16u * sub;
            std::vector<std::vector<uint8_t>> ref_sh(80u, std::vector<uint8_t>(sb, 0u));
            for (uint32_t d = 0u; d < 64u; ++d) {
                fill_pattern(ref_sh[d].data(), sb, 0x230100u + static_cast<uint32_t>(si) * 100u + d);
            }
            std::vector<const uint8_t*> dp(64u);
            std::vector<uint8_t*> pp(16u);
            for (uint32_t d = 0u; d < 64u; ++d) dp[d] = ref_sh[d].data();
            for (uint32_t p = 0u; p < 16u; ++p) pp[p] = ref_sh[64u + p].data();
            CHECK_EQ(t16_encode(ref_plan.impl.t16, dp.data(), pp.data(), sub), LYNX_SUCCESS);

            for (size_t ii = 0u; ii < isas.size(); ++ii) {
                CyclicEnginePlan plan{};
                CHECK_EQ(cyclic_engine_init(&plan, &cfg, isas[ii]), LYNX_SUCCESS);
                size_t ews = 0u, vws = 0u, dws = 0u;
                CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_ENCODE, sb, &ews), LYNX_SUCCESS);
                CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_VERIFY, sb, &vws), LYNX_SUCCESS);
                CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_DECODE_ERASURES, sb, &dws), LYNX_SUCCESS);
                AlignedBuf ws(dws > ews ? dws : ews);

                std::vector<std::vector<uint8_t>> par(16u, std::vector<uint8_t>(sb, 0xCCu));
                std::vector<uint8_t*> sp(16u);
                for (uint32_t p = 0u; p < 16u; ++p) sp[p] = par[p].data();
                CHECK_EQ(cyclic_engine_encode(plan, dp.data(), sp.data(), sb, ws.ptr, ews), LYNX_SUCCESS);
                for (uint32_t p = 0u; p < 16u; ++p) {
                    CHECK(memcmp(par[p].data(), ref_sh[64u + p].data(), sb) == 0);
                }

                // Verify PASS + 1-bit flip rejection in BOTH small (vws) AND large (dws) verify!
                std::vector<std::vector<uint8_t>> bad = ref_sh;
                std::vector<const uint8_t*> ro(80u);
                for (uint32_t j = 0u; j < 80u; ++j) ro[j] = bad[j].data();
                CHECK_EQ(cyclic_engine_verify_stripe(plan, ro.data(), sb, nullptr, ws.ptr, vws), LYNX_SUCCESS);
                CHECK_EQ(cyclic_engine_verify_stripe(plan, ro.data(), sb, nullptr, ws.ptr, dws), LYNX_SUCCESS);

                // Flip last byte of a data shard -> caught by BOTH stack and L2-fast verify!
                bad[37][sb - 1u] ^= 0x80u;
                CHECK_EQ(cyclic_engine_verify_stripe(plan, ro.data(), sb, nullptr, ws.ptr, vws), LYNX_INTEGRITY_FAILURE);
                CHECK_EQ(cyclic_engine_verify_stripe(plan, ro.data(), sb, nullptr, ws.ptr, dws), LYNX_INTEGRITY_FAILURE);
                bad[37][sb - 1u] ^= 0x80u;

                // Flip a parity shard byte -> caught by BOTH stack and L2-fast verify!
                bad[79][sub / 2u] ^= 0x04u;
                CHECK_EQ(cyclic_engine_verify_stripe(plan, ro.data(), sb, nullptr, ws.ptr, vws), LYNX_INTEGRITY_FAILURE);
                CHECK_EQ(cyclic_engine_verify_stripe(plan, ro.data(), sb, nullptr, ws.ptr, dws), LYNX_INTEGRITY_FAILURE);
                bad[79][sub / 2u] ^= 0x04u;

                // Exercise m=1 same-group e=4 ({3, 19, 35, 67}), e=3, e=8, e=12 on representative sizes!
                if (sub == 48u || sub == 1040u) {
                    const uint32_t e4_same[4] = {3u, 19u, 35u, 67u}; // all in group 3 -> m == 1!
                    const uint32_t e8_mix[8]  = {0u, 16u, 5u, 22u, 41u, 64u, 71u, 79u};
                    const uint32_t e12_mix[12] = {0u, 1u, 2u, 16u, 17u, 33u, 49u, 64u, 65u, 70u, 75u, 78u};
                    const uint32_t* sets[3] = {e4_same, e8_mix, e12_mix};
                    const uint32_t  cnts[3] = {4u, 8u, 12u};
                    for (uint32_t ei = 0u; ei < 3u; ++ei) {
                        std::vector<std::vector<uint8_t>> wk = ref_sh;
                        for (uint32_t u = 0u; u < cnts[ei]; ++u) {
                            memset(wk[sets[ei][u]].data(), 0xEE, sb);
                        }
                        std::vector<uint8_t*> rw(80u);
                        for (uint32_t j = 0u; j < 80u; ++j) rw[j] = wk[j].data();
                        memset(ws.ptr, 0xA5, dws);
                        CHECK_EQ(cyclic_engine_decode(plan, rw.data(), sets[ei], cnts[ei], sb,
                                                      LYNX_EC_BOUNDED_DISTANCE, false, nullptr,
                                                      ws.ptr, dws, nullptr, nullptr),
                                 LYNX_SUCCESS);
                        for (uint32_t j = 0u; j < 80u; ++j) {
                            CHECK(memcmp(wk[j].data(), ref_sh[j].data(), sb) == 0);
                        }
                    }
                }
            }
        }
    }

    // 3. DFT 201/202 compact-fiber (B<=80, 80<B<=192), compact-wide (B>192), fast-WS verify,
    //    AND r > 16 (60+30 on 201) Phase-3 WS fallback + 1-bit flip across ALL groups!
    {
        struct DftCase {
            LynxProfile prof;
            LynxLayout  layout;
            uint32_t    k;
            uint32_t    r;
            size_t      sub;
        };
        static const DftCase kDftCases[] = {
            {LYNX_PROFILE_CYCLIC_DFT_G3, LYNX_LAYOUT_GRAY_BUCKET, 64u, 16u,  65u}, // compact fiber <= 80
            {LYNX_PROFILE_CYCLIC_DFT_G3, LYNX_LAYOUT_GRAY_BUCKET, 64u, 16u, 131u}, // compact fiber 80..192
            {LYNX_PROFILE_CYCLIC_DFT_G3, LYNX_LAYOUT_GRAY_BUCKET, 64u, 16u, 513u}, // compact wide > 192 (r<=16)
            {LYNX_PROFILE_CYCLIC_DFT_G3, LYNX_LAYOUT_LINEAR,      60u, 30u, 259u}, // r > 16 Phase-3 ws + wide 256B!
            {LYNX_PROFILE_CYCLIC_DFT_G4, LYNX_LAYOUT_GRAY_BUCKET, 64u, 16u,  17u}, // 202 compact fiber <= 80
            {LYNX_PROFILE_CYCLIC_DFT_G4, LYNX_LAYOUT_GRAY_BUCKET, 64u, 16u, 200u}, // 202 compact wide > 192
        };
        for (size_t ci = 0u; ci < sizeof(kDftCases) / sizeof(kDftCases[0]); ++ci) {
            const DftCase& dc = kDftCases[ci];
            const lynx_config_t cfg = make_cfg(dc.prof, dc.layout, dc.k, dc.r, 0u);
            const uint32_t n = dc.k + dc.r;
            CyclicEnginePlan ref_plan{};
            CHECK_EQ(cyclic_engine_init(&ref_plan, &cfg, LYNX_ISA_SCALAR), LYNX_SUCCESS);
            const size_t sb = static_cast<size_t>(ref_plan.alpha) * dc.sub;

            std::vector<std::vector<uint8_t>> sh(n, std::vector<uint8_t>(sb, 0u));
            for (uint32_t d = 0u; d < dc.k; ++d) {
                fill_pattern(sh[d].data(), sb, 0xDF0000u + static_cast<uint32_t>(ci) * 1000u + d);
            }
            std::vector<const uint8_t*> dp(dc.k);
            std::vector<uint8_t*> pp(dc.r);
            for (uint32_t d = 0u; d < dc.k; ++d) dp[d] = sh[d].data();
            for (uint32_t p = 0u; p < dc.r; ++p) pp[p] = sh[dc.k + p].data();
            CHECK_EQ(dft_encode(ref_plan.impl.dft, dp.data(), pp.data(), dc.sub), LYNX_SUCCESS);

            for (size_t ii = 0u; ii < isas.size(); ++ii) {
                CyclicEnginePlan plan{};
                CHECK_EQ(cyclic_engine_init(&plan, &cfg, isas[ii]), LYNX_SUCCESS);
                size_t ews = 0u, vws = 0u, dws = 0u;
                CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_ENCODE, sb, &ews), LYNX_SUCCESS);
                CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_VERIFY, sb, &vws), LYNX_SUCCESS);
                CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_DECODE_ERASURES, sb, &dws), LYNX_SUCCESS);
                AlignedBuf ws(dws > ews ? dws : ews);

                std::vector<std::vector<uint8_t>> par(dc.r, std::vector<uint8_t>(sb, 0x55u));
                std::vector<uint8_t*> sp(dc.r);
                for (uint32_t p = 0u; p < dc.r; ++p) sp[p] = par[p].data();
                CHECK_EQ(cyclic_engine_encode(plan, dp.data(), sp.data(), sb, ws.ptr, ews), LYNX_SUCCESS);
                for (uint32_t p = 0u; p < dc.r; ++p) {
                    CHECK(memcmp(par[p].data(), sh[dc.k + p].data(), sb) == 0);
                }

                // Verify PASS + 1-bit flip rejection in EVERY group (0..dims) on BOTH compact & fast-WS paths!
                std::vector<std::vector<uint8_t>> bad = sh;
                std::vector<const uint8_t*> ro(n);
                for (uint32_t j = 0u; j < n; ++j) ro[j] = bad[j].data();
                CHECK_EQ(cyclic_engine_verify_stripe(plan, ro.data(), sb, nullptr, ws.ptr, vws), LYNX_SUCCESS);
                CHECK_EQ(cyclic_engine_verify_stripe(plan, ro.data(), sb, nullptr, ws.ptr, dws), LYNX_SUCCESS);

                for (uint32_t g = 0u; g <= plan.impl.dft.dims; ++g) {
                    uint32_t node = n;
                    for (uint32_t j = 0u; j < n; ++j) {
                        if (plan.impl.dft.node_group[j] == g) { node = j; break; }
                    }
                    if (node < n) {
                        bad[node][sb - 1u] ^= 0x01u;
                        CHECK_EQ(cyclic_engine_verify_stripe(plan, ro.data(), sb, nullptr, ws.ptr, vws),
                                 LYNX_INTEGRITY_FAILURE);
                        CHECK_EQ(cyclic_engine_verify_stripe(plan, ro.data(), sb, nullptr, ws.ptr, dws),
                                 LYNX_INTEGRITY_FAILURE);
                        bad[node][sb - 1u] ^= 0x01u;
                    }
                }
            }
        }
    }

    // 4. F2 211/212/213 odd subpacket_bytes (1, 65, 131), multi-erasure e=4, AND 1-bit CRT flip rejection
    //    (including row-0 zero / row>=1 nonzero two-shard cancel flip!) on BOTH small-stack and full-WS verify!
    {
        struct F2Case {
            LynxProfile prof;
            size_t      sub;
        };
        static const F2Case kF2Cases[] = {
            {LYNX_PROFILE_CYCLIC_F2_255,  1u},
            {LYNX_PROFILE_CYCLIC_F2_255,  65u},
            {LYNX_PROFILE_CYCLIC_F2_255,  131u},
            {LYNX_PROFILE_CYCLIC_F2_257,  1u},
            {LYNX_PROFILE_CYCLIC_F2_257,  65u},
            {LYNX_PROFILE_CYCLIC_F2_257,  131u},
            {LYNX_PROFILE_CYCLIC_F2_4369, 1u},
            {LYNX_PROFILE_CYCLIC_F2_4369, 35u},
            {LYNX_PROFILE_CYCLIC_F2_4369, 65u},
        };
        for (size_t ci = 0u; ci < sizeof(kF2Cases) / sizeof(kF2Cases[0]); ++ci) {
            const F2Case& fc = kF2Cases[ci];
            const lynx_config_t cfg = make_cfg(fc.prof, LYNX_LAYOUT_LINEAR, 64u, 16u, 0u);
            CyclicEnginePlan ref_plan{};
            CHECK_EQ(cyclic_engine_init(&ref_plan, &cfg, LYNX_ISA_SCALAR), LYNX_SUCCESS);
            const size_t sb = static_cast<size_t>(ref_plan.alpha) * fc.sub;

            std::vector<std::vector<uint8_t>> sh(80u, std::vector<uint8_t>(sb, 0u));
            for (uint32_t d = 0u; d < 64u; ++d) {
                fill_pattern(sh[d].data(), sb, 0xF20000u + static_cast<uint32_t>(ci) * 1000u + d);
            }
            std::vector<const uint8_t*> dp(64u);
            std::vector<uint8_t*> pp(16u);
            for (uint32_t d = 0u; d < 64u; ++d) dp[d] = sh[d].data();
            for (uint32_t p = 0u; p < 16u; ++p) pp[p] = sh[64u + p].data();
            AlignedBuf c0_ws(f2_scratch_bytes(ref_plan.impl.f2));
            CHECK_EQ(f2_encode(ref_plan.impl.f2, dp.data(), pp.data(), fc.sub, c0_ws.ptr, c0_ws.bytes),
                     LYNX_SUCCESS);

            for (size_t ii = 0u; ii < isas.size(); ++ii) {
                CyclicEnginePlan plan{};
                CHECK_EQ(cyclic_engine_init(&plan, &cfg, isas[ii]), LYNX_SUCCESS);
                size_t ews = 0u, vws = 0u, dws = 0u;
                CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_ENCODE, sb, &ews), LYNX_SUCCESS);
                CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_VERIFY, sb, &vws), LYNX_SUCCESS);
                CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_DECODE_ERASURES, sb, &dws), LYNX_SUCCESS);
                AlignedBuf ws(dws > ews ? dws : ews);

                std::vector<std::vector<uint8_t>> par(16u, std::vector<uint8_t>(sb, 0x99u));
                std::vector<uint8_t*> sp(16u);
                for (uint32_t p = 0u; p < 16u; ++p) sp[p] = par[p].data();
                CHECK_EQ(cyclic_engine_encode(plan, dp.data(), sp.data(), sb, ws.ptr, ews), LYNX_SUCCESS);
                for (uint32_t p = 0u; p < 16u; ++p) {
                    CHECK(memcmp(par[p].data(), sh[64u + p].data(), sb) == 0);
                }

                // e=4 multi-erasure decode bit-exact vs C0!
                std::vector<std::vector<uint8_t>> wk = sh;
                const uint32_t e4[4] = {0u, 17u, 63u, 72u};
                for (uint32_t u = 0u; u < 4u; ++u) memset(wk[e4[u]].data(), 0xAA, sb);
                std::vector<uint8_t*> rw(80u);
                for (uint32_t j = 0u; j < 80u; ++j) rw[j] = wk[j].data();
                CHECK_EQ(cyclic_engine_decode(plan, rw.data(), e4, 4u, sb,
                                              LYNX_EC_BOUNDED_DISTANCE, false, nullptr,
                                              ws.ptr, dws, nullptr, nullptr),
                         LYNX_SUCCESS);
                for (uint32_t j = 0u; j < 80u; ++j) {
                    CHECK(memcmp(wk[j].data(), sh[j].data(), sb) == 0);
                }

                // Positive clean-stripe check for stack-only verify fallback (`ws == nullptr`)!
                std::vector<const uint8_t*> ro_clean(80u);
                for (uint32_t j = 0u; j < 80u; ++j) ro_clean[j] = sh[j].data();
                CHECK_EQ(detail::f2_verify_simd(plan.impl.f2, *plan.kt, ro_clean.data(), fc.sub, nullptr, 0u),
                         LYNX_SUCCESS);

                // Two-shard identical flip at same offset: cancels Row 0 XOR, MUST be caught by Row >= 1 CRT check!
                std::vector<std::vector<uint8_t>> bad = sh;
                std::vector<const uint8_t*> ro(80u);
                for (uint32_t j = 0u; j < 80u; ++j) ro[j] = bad[j].data();
                bad[0][sb - 1u] ^= 0x01u;
                bad[1][sb - 1u] ^= 0x01u;
                CHECK_EQ(cyclic_engine_verify_stripe(plan, ro.data(), sb, nullptr, ws.ptr, vws),
                         LYNX_INTEGRITY_FAILURE);
                // Also test backend stack-only fallback directly (`ws == nullptr`)!
                CHECK_EQ(detail::f2_verify_simd(plan.impl.f2, *plan.kt, ro.data(), fc.sub, nullptr, 0u),
                         LYNX_INTEGRITY_FAILURE);
            }
        }
    }

    // 5. [TC-C1-R1-P0-1] DFT-G4 oversized 64B-aligned workspace ping-pong boundary regression +
    //    [TC-C1-R1-P1-1] DFT 201/202 tail-strip (`len < stride`) decode & BDD on 0xA5-poisoned workspace!
    {
        // 5a) Exact R1 P0-1 reproducer: 202_dft_g4 64+16, S = 216,000 B (alpha=3375, sub=64), e = 14,
        //     oversized ws = staged(16 * align64(S)) + 5,197,504 B!
        const lynx_config_t cfg202 = make_cfg(LYNX_PROFILE_CYCLIC_DFT_G4, LYNX_LAYOUT_LINEAR, 64u, 16u, 0u);
        CyclicEnginePlan plan202{};
        CHECK_EQ(cyclic_engine_init(&plan202, &cfg202, LYNX_ISA_AUTO), LYNX_SUCCESS);
        const size_t sb202 = 216000u; // 3375 * 64 = 216,000 B
        std::vector<std::vector<uint8_t>> sh(80u, std::vector<uint8_t>(sb202, 0u));
        for (uint32_t d = 0u; d < 64u; ++d) fill_pattern(sh[d].data(), sb202, 0x20200u + d);
        std::vector<const uint8_t*> dp(64u);
        std::vector<uint8_t*> pp(16u);
        for (uint32_t d = 0u; d < 64u; ++d) dp[d] = sh[d].data();
        for (uint32_t p = 0u; p < 16u; ++p) pp[p] = sh[64u + p].data();
        size_t ews = 0u, dws = 0u;
        CHECK_EQ(cyclic_engine_workspace_bytes(plan202, CYCLIC_OP_ENCODE, sb202, &ews), LYNX_SUCCESS);
        CHECK_EQ(cyclic_engine_workspace_bytes(plan202, CYCLIC_OP_DECODE_ERASURES, sb202, &dws), LYNX_SUCCESS);
        AlignedBuf enc_ws(ews);
        CHECK_EQ(cyclic_engine_encode(plan202, dp.data(), pp.data(), sb202, enc_ws.ptr, ews), LYNX_SUCCESS);

        const size_t staged16 = 16u * ((sb202 + 63u) & ~size_t{63u});
        const size_t exact_over_ws = staged16 + 5197504u;
        AlignedBuf over_ws(exact_over_ws);
        memset(over_ws.ptr, 0xA5, exact_over_ws);

        std::vector<std::vector<uint8_t>> wk = sh;
        const uint32_t e14[14] = {0u, 3u, 7u, 12u, 18u, 25u, 31u, 40u, 49u, 55u, 61u, 64u, 70u, 78u};
        for (uint32_t u = 0u; u < 14u; ++u) memset(wk[e14[u]].data(), 0xEE, sb202);
        std::vector<uint8_t*> rw(80u);
        for (uint32_t j = 0u; j < 80u; ++j) rw[j] = wk[j].data();
        CHECK_EQ(cyclic_engine_decode(plan202, rw.data(), e14, 14u, sb202,
                                      LYNX_EC_BOUNDED_DISTANCE, false, nullptr,
                                      over_ws.ptr, exact_over_ws, nullptr, nullptr),
                 LYNX_SUCCESS);
        for (uint32_t j = 0u; j < 80u; ++j) {
            CHECK(memcmp(wk[j].data(), sh[j].data(), sb202) == 0);
        }

        // 5b) [TC-C1-R1-P1-1] Tail strip (`len < stride`) decode & BDD on 201 and 202 with 0xA5-poisoned ws!
        static const LynxProfile kDftTailProfs[2] = {LYNX_PROFILE_CYCLIC_DFT_G3, LYNX_PROFILE_CYCLIC_DFT_G4};
        for (uint32_t pi = 0u; pi < 2u; ++pi) {
            const lynx_config_t cfg = make_cfg(kDftTailProfs[pi], LYNX_LAYOUT_GRAY_BUCKET, 64u, 16u, 0u);
            CyclicEnginePlan pl{};
            CHECK_EQ(cyclic_engine_init(&pl, &cfg, LYNX_ISA_AUTO), LYNX_SUCCESS);
            const size_t sub = 65u;
            const size_t sb  = static_cast<size_t>(pl.alpha) * sub;
            std::vector<std::vector<uint8_t>> dsh(80u, std::vector<uint8_t>(sb, 0u));
            for (uint32_t d = 0u; d < 64u; ++d) fill_pattern(dsh[d].data(), sb, 0xD7A00u + pi * 100u + d);
            for (uint32_t d = 0u; d < 64u; ++d) dp[d] = dsh[d].data();
            for (uint32_t p = 0u; p < 16u; ++p) pp[p] = dsh[64u + p].data();
            size_t ews2 = 0u, dws2 = 0u;
            CHECK_EQ(cyclic_engine_workspace_bytes(pl, CYCLIC_OP_ENCODE, sb, &ews2), LYNX_SUCCESS);
            CHECK_EQ(cyclic_engine_workspace_bytes(pl, CYCLIC_OP_DECODE_BDD, sb, &dws2), LYNX_SUCCESS);
            AlignedBuf ws2(dws2 > ews2 ? dws2 : ews2);
            CHECK_EQ(cyclic_engine_encode(pl, dp.data(), pp.data(), sb, ws2.ptr, ews2), LYNX_SUCCESS);

            // Erasure decode with poisoned workspace
            auto dwk = dsh;
            const uint32_t e4[4] = {1u, 22u, 63u, 77u};
            for (uint32_t u = 0u; u < 4u; ++u) memset(dwk[e4[u]].data(), 0xEE, sb);
            for (uint32_t j = 0u; j < 80u; ++j) rw[j] = dwk[j].data();
            memset(ws2.ptr, 0xA5, dws2);
            CHECK_EQ(cyclic_engine_decode(pl, rw.data(), e4, 4u, sb,
                                          LYNX_EC_BOUNDED_DISTANCE, false, nullptr,
                                          ws2.ptr, dws2, nullptr, nullptr),
                     LYNX_SUCCESS);
            for (uint32_t j = 0u; j < 80u; ++j) CHECK(memcmp(dwk[j].data(), dsh[j].data(), sb) == 0);

            // BDD decode with poisoned workspace
            dwk = dsh;
            const uint32_t era1[1] = {5u};
            memset(dwk[5].data(), 0xEE, sb);
            dwk[17][sb - 1u] ^= 0x55u;
            dwk[71][0u]      ^= 0x33u;
            for (uint32_t j = 0u; j < 80u; ++j) rw[j] = dwk[j].data();
            uint32_t fpos[16] = {};
            uint32_t fcnt = 0u;
            memset(ws2.ptr, 0xA5, dws2);
            CHECK_EQ(cyclic_engine_decode(pl, rw.data(), era1, 1u, sb,
                                          LYNX_EC_BOUNDED_DISTANCE, true, nullptr,
                                          ws2.ptr, dws2, fpos, &fcnt),
                     LYNX_SUCCESS);
            CHECK_EQ(fcnt, 2u);
            CHECK_EQ(fpos[0], 17u);
            CHECK_EQ(fpos[1], 71u);
            for (uint32_t j = 0u; j < 80u; ++j) CHECK(memcmp(dwk[j].data(), dsh[j].data(), sb) == 0);
        }
    }

    // 6. [TC-C1-R1-P0-2] High-r F2 solve layout boundary regression (212 4+252 sub=34, 212 20+236 sub=66, 211 4+250 sub=34)!
    {
        struct HighRCase {
            LynxProfile prof;
            uint32_t    k;
            uint32_t    r;
            size_t      sub;
        };
        static const HighRCase kHighR[] = {
            {LYNX_PROFILE_CYCLIC_F2_257,  4u, 252u, 34u}, // exact R1 P0-2 crash tuple (ws_enc = 4,508,352 B)!
            {LYNX_PROFILE_CYCLIC_F2_257, 20u, 236u, 66u},
            {LYNX_PROFILE_CYCLIC_F2_255,  4u, 250u, 34u},
        };
        for (size_t hi = 0u; hi < sizeof(kHighR) / sizeof(kHighR[0]); ++hi) {
            const HighRCase& hc = kHighR[hi];
            const lynx_config_t cfg = make_cfg(hc.prof, LYNX_LAYOUT_LINEAR, hc.k, hc.r, 0u);
            CyclicEnginePlan ref_plan{}, plan{};
            CHECK_EQ(cyclic_engine_init(&ref_plan, &cfg, LYNX_ISA_SCALAR), LYNX_SUCCESS);
            CHECK_EQ(cyclic_engine_init(&plan, &cfg, LYNX_ISA_AUTO), LYNX_SUCCESS);
            const size_t sb = static_cast<size_t>(plan.alpha) * hc.sub;
            const uint32_t n = hc.k + hc.r;

            std::vector<std::vector<uint8_t>> ref_sh(n, std::vector<uint8_t>(sb, 0u));
            for (uint32_t d = 0u; d < hc.k; ++d) fill_pattern(ref_sh[d].data(), sb, 0x9000u + static_cast<uint32_t>(hi) * 300u + d);
            std::vector<const uint8_t*> dp(hc.k);
            std::vector<uint8_t*> pp(hc.r);
            for (uint32_t d = 0u; d < hc.k; ++d) dp[d] = ref_sh[d].data();
            for (uint32_t p = 0u; p < hc.r; ++p) pp[p] = ref_sh[hc.k + p].data();
            AlignedBuf c0_ws(f2_scratch_bytes(ref_plan.impl.f2));
            CHECK_EQ(f2_encode(ref_plan.impl.f2, dp.data(), pp.data(), hc.sub, c0_ws.ptr, c0_ws.bytes), LYNX_SUCCESS);

            size_t ews = 0u, vws = 0u;
            CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_ENCODE, sb, &ews), LYNX_SUCCESS);
            CHECK_EQ(cyclic_engine_workspace_bytes(plan, CYCLIC_OP_VERIFY, sb, &vws), LYNX_SUCCESS);
            AlignedBuf ws(ews > vws ? ews : vws);
            memset(ws.ptr, 0xA5, ews);

            std::vector<std::vector<uint8_t>> par(hc.r, std::vector<uint8_t>(sb, 0xCCu));
            std::vector<uint8_t*> sp(hc.r);
            for (uint32_t p = 0u; p < hc.r; ++p) sp[p] = par[p].data();
            CHECK_EQ(cyclic_engine_encode(plan, dp.data(), sp.data(), sb, ws.ptr, ews), LYNX_SUCCESS);
            for (uint32_t p = 0u; p < hc.r; ++p) {
                CHECK(memcmp(par[p].data(), ref_sh[hc.k + p].data(), sb) == 0);
            }
            std::vector<const uint8_t*> all_ro(n);
            for (uint32_t j = 0u; j < n; ++j) all_ro[j] = ref_sh[j].data();
            CHECK_EQ(cyclic_engine_verify_stripe(plan, all_ro.data(), sb, nullptr, ws.ptr, vws), LYNX_SUCCESS);
        }
    }

    // 7. [TC-C1-R1-P1-5] Plan-repair workspace exact sizing under non-multiple max_transfer,
    //    per-region max_transfer (global == 0), AND LYNX_IO_EXACT!
    {
        const lynx_config_t cfg = make_cfg(LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_LINEAR, 64u, 16u, 0u);
        CyclicEnginePlan plan{};
        CHECK_EQ(cyclic_engine_init(&plan, &cfg, LYNX_ISA_AUTO), LYNX_SUCCESS);
        const size_t sb = 65536u;
        const uint32_t tgt = 0u;

        // 7a) Global non-multiple max_transfer = 6144 with sector_bytes = 4096 (effective chunk = 4096)
        {
            lynx_io_limits_t lim{};
            lim.struct_size  = static_cast<uint32_t>(sizeof(lynx_io_limits_t));
            lim.policy       = LYNX_IO_MIN_BYTES;
            lim.sector_bytes = 4096u;
            lim.max_transfer = 6144u;
            CyclicRepairPlanRequest req{};
            req.targets      = &tgt;
            req.target_count = 1u;
            req.method       = LYNX_FULL;
            req.limits       = &lim;

            size_t pws = 0u;
            CHECK_EQ(cyclic_engine_plan_repair_workspace_bytes(plan, sb, &req, &pws), LYNX_SUCCESS);
            AlignedBuf ws(pws);
            std::vector<lynx_range_t>  ex(256u);
            std::vector<lynx_source_t> sr(2048u);
            std::vector<lynx_piece_t>  mp(2048u);
            lynx_internal::io::CoalesceOutputs io_out{};
            io_out.exact = ex.data(); io_out.exact_cap = ex.size();
            io_out.sources = sr.data(); io_out.sources_cap = sr.size();
            io_out.map = mp.data(); io_out.map_cap = mp.size();
            CHECK_EQ(cyclic_engine_plan_repair(plan, sb, &req, ws.ptr, pws, &io_out), LYNX_SUCCESS);
            CHECK_EQ(io_out.source_count, 79u * 16u);
        }

        // 7b) Per-region max_transfer = 6144 (global max_transfer = 0!)
        {
            std::vector<lynx_region_t> regs(79u);
            for (uint32_t j = 1u; j < 80u; ++j) {
                regs[j - 1u].node         = j;
                regs[j - 1u].device       = 0u;
                regs[j - 1u].offset_align = 4096u;
                regs[j - 1u].mem_align    = 4096u;
                regs[j - 1u].node_off     = 0u;
                regs[j - 1u].len          = sb;
                regs[j - 1u].base         = 0u;
                regs[j - 1u].lo           = 0u;
                regs[j - 1u].hi           = sb;
                regs[j - 1u].max_transfer = 6144u;
            }
            lynx_io_limits_t lim{};
            lim.struct_size  = static_cast<uint32_t>(sizeof(lynx_io_limits_t));
            lim.policy       = LYNX_IO_MIN_BYTES;
            lim.sector_bytes = 4096u;
            lim.max_transfer = 0u;
            lim.regions      = regs.data();
            lim.region_count = regs.size();
            CyclicRepairPlanRequest req{};
            req.targets      = &tgt;
            req.target_count = 1u;
            req.method       = LYNX_FULL;
            req.limits       = &lim;

            size_t pws = 0u;
            CHECK_EQ(cyclic_engine_plan_repair_workspace_bytes(plan, sb, &req, &pws), LYNX_SUCCESS);
            AlignedBuf ws(pws);
            std::vector<lynx_range_t>  ex(256u);
            std::vector<lynx_source_t> sr(2048u);
            std::vector<lynx_piece_t>  mp(2048u);
            lynx_internal::io::CoalesceOutputs io_out{};
            io_out.exact = ex.data(); io_out.exact_cap = ex.size();
            io_out.sources = sr.data(); io_out.sources_cap = sr.size();
            io_out.map = mp.data(); io_out.map_cap = mp.size();
            CHECK_EQ(cyclic_engine_plan_repair(plan, sb, &req, ws.ptr, pws, &io_out), LYNX_SUCCESS);
            CHECK_EQ(io_out.source_count, 79u * 16u);
        }

        // 7c) LYNX_IO_EXACT with max_transfer = 2048 (base_align == 1, NOT sector_bytes!)
        {
            lynx_io_limits_t lim{};
            lim.struct_size  = static_cast<uint32_t>(sizeof(lynx_io_limits_t));
            lim.policy       = LYNX_IO_EXACT;
            lim.sector_bytes = 4096u;
            lim.max_transfer = 2048u;
            CyclicRepairPlanRequest req{};
            req.targets      = &tgt;
            req.target_count = 1u;
            req.method       = LYNX_FULL;
            req.limits       = &lim;

            size_t pws = 0u;
            CHECK_EQ(cyclic_engine_plan_repair_workspace_bytes(plan, sb, &req, &pws), LYNX_SUCCESS);
            AlignedBuf ws(pws);
            std::vector<lynx_range_t>  ex(256u);
            std::vector<lynx_source_t> sr(4096u);
            std::vector<lynx_piece_t>  mp(4096u);
            lynx_internal::io::CoalesceOutputs io_out{};
            io_out.exact = ex.data(); io_out.exact_cap = ex.size();
            io_out.sources = sr.data(); io_out.sources_cap = sr.size();
            io_out.map = mp.data(); io_out.map_cap = mp.size();
            CHECK_EQ(cyclic_engine_plan_repair(plan, sb, &req, ws.ptr, pws, &io_out), LYNX_SUCCESS);
            CHECK_EQ(io_out.source_count, 79u * 32u);
        }
    }

    // 8. Scattered per-subpacket & mixed whole_shards calls to f2_repair_single_subpackets_simd (213)
    //    AND e = 1 decode shortcut (clean + corrupted survivor rejection) across 201 / 212 / 213 / 230!
    {
        // 8a) Direct scattered & mixed f2_repair_single_subpackets_simd on 213_f2_4369
        const lynx_config_t cfg213 = make_cfg(LYNX_PROFILE_CYCLIC_F2_4369, LYNX_LAYOUT_LINEAR, 64u, 16u, 0u);
        CyclicEnginePlan p213{};
        CHECK_EQ(cyclic_engine_init(&p213, &cfg213, LYNX_ISA_AUTO), LYNX_SUCCESS);
        const size_t sub = 4u;
        const size_t sb  = static_cast<size_t>(p213.alpha) * sub;
        std::vector<std::vector<uint8_t>> sh(80u, std::vector<uint8_t>(sb, 0u));
        for (uint32_t d = 0u; d < 64u; ++d) fill_pattern(sh[d].data(), sb, 0x436900u + d);
        std::vector<const uint8_t*> dp(64u);
        std::vector<uint8_t*> pp(16u);
        for (uint32_t d = 0u; d < 64u; ++d) dp[d] = sh[d].data();
        for (uint32_t p = 0u; p < 16u; ++p) pp[p] = sh[64u + p].data();
        size_t ews = 0u;
        CHECK_EQ(cyclic_engine_workspace_bytes(p213, CYCLIC_OP_ENCODE, sb, &ews), LYNX_SUCCESS);
        AlignedBuf ws(ews);
        CHECK_EQ(cyclic_engine_encode(p213, dp.data(), pp.data(), sb, ws.ptr, ews), LYNX_SUCCESS);

        const uint32_t target = 7u;
        // Allocate each subpacket independently (distinct heap allocations -> proves zero cross-object UB!)
        std::vector<std::vector<std::vector<uint8_t>>> scat_storage(80u);
        std::vector<std::vector<const uint8_t*>> scat_ptrs(80u);
        const uint8_t* const* helper_rows[80] = {};
        const uint8_t* mixed_whole[80] = {};
        uint8_t mask[4096];
        for (uint32_t j = 0u; j < 80u; ++j) {
            if (j == target) continue;
            CHECK_EQ(f2_single_repair_helper_mask(p213.impl.f2, target, j, mask, nullptr), LYNX_SUCCESS);
            scat_storage[j].resize(4096u);
            scat_ptrs[j].assign(4096u, nullptr);
            for (uint32_t u = 0u; u < 4096u; ++u) {
                if (mask[u] != 0u) {
                    scat_storage[j][u].assign(sh[j].data() + static_cast<size_t>(u) * sub,
                                              sh[j].data() + static_cast<size_t>(u + 1u) * sub);
                    scat_ptrs[j][u] = scat_storage[j][u].data();
                }
            }
            helper_rows[j] = scat_ptrs[j].data();
            // Mixed mode: pass contiguous whole shard for half of same-parity helpers, nullptr for the rest!
            if ((((j ^ target) & 1u) == 0u) && ((j & 2u) == 0u)) {
                mixed_whole[j] = sh[j].data();
            }
        }
        const size_t rws_sz = detail::f2_simd_repair_ws_bytes(p213.impl.f2);
        AlignedBuf rws(rws_sz);
        std::vector<uint8_t> out_scat(sb, 0xCCu);
        std::vector<uint8_t> out_mix(sb, 0xDDu);
        uint64_t sr1 = 0u, sr2 = 0u;
        CHECK_EQ(detail::f2_repair_single_subpackets_simd(
                     p213.impl.f2, *p213.kt, target, helper_rows,
                     out_scat.data(), sub, rws.ptr, rws_sz, &sr1, nullptr),
                 LYNX_SUCCESS);
        CHECK_EQ(detail::f2_repair_single_subpackets_simd(
                     p213.impl.f2, *p213.kt, target, helper_rows,
                     out_mix.data(), sub, rws.ptr, rws_sz, &sr2, mixed_whole),
                 LYNX_SUCCESS);
        CHECK_EQ(sr1, sr2);
        CHECK(memcmp(out_scat.data(), sh[target].data(), sb) == 0);
        CHECK(memcmp(out_mix.data(), sh[target].data(), sb) == 0);

        // 8b) e = 1 decode shortcut (clean recovery + corrupted survivor -> LYNX_INTEGRITY_FAILURE, zero mutation!)
        static const LynxProfile kE1Profs[4] = {
            LYNX_PROFILE_CYCLIC_DFT_G3,
            LYNX_PROFILE_CYCLIC_F2_257,
            LYNX_PROFILE_CYCLIC_F2_4369,
            LYNX_PROFILE_TRANSPOSE_FLAT_T16,
        };
        static const size_t kE1Subs[4] = {16u, 16u, 4u, 32u};
        for (uint32_t pi = 0u; pi < 4u; ++pi) {
            const lynx_config_t cfg = make_cfg(kE1Profs[pi], LYNX_LAYOUT_LINEAR, 64u, 16u, 0u);
            CyclicEnginePlan pl{};
            CHECK_EQ(cyclic_engine_init(&pl, &cfg, LYNX_ISA_AUTO), LYNX_SUCCESS);
            const size_t sb1 = static_cast<size_t>(pl.alpha) * kE1Subs[pi];
            std::vector<std::vector<uint8_t>> esh(80u, std::vector<uint8_t>(sb1, 0u));
            for (uint32_t d = 0u; d < 64u; ++d) fill_pattern(esh[d].data(), sb1, 0xE1000u + pi * 100u + d);
            for (uint32_t d = 0u; d < 64u; ++d) dp[d] = esh[d].data();
            for (uint32_t p = 0u; p < 16u; ++p) pp[p] = esh[64u + p].data();
            size_t e1_ews = 0u, e1_dws = 0u;
            CHECK_EQ(cyclic_engine_workspace_bytes(pl, CYCLIC_OP_ENCODE, sb1, &e1_ews), LYNX_SUCCESS);
            CHECK_EQ(cyclic_engine_workspace_bytes(pl, CYCLIC_OP_DECODE_ERASURES, sb1, &e1_dws), LYNX_SUCCESS);
            AlignedBuf e1_ws(e1_dws > e1_ews ? e1_dws : e1_ews);
            CHECK_EQ(cyclic_engine_encode(pl, dp.data(), pp.data(), sb1, e1_ws.ptr, e1_ews), LYNX_SUCCESS);

            const uint32_t era = 11u;
            auto wk = esh;
            memset(wk[era].data(), 0xAA, sb1);
            std::vector<uint8_t*> rw(80u);
            for (uint32_t j = 0u; j < 80u; ++j) rw[j] = wk[j].data();
            CHECK_EQ(cyclic_engine_decode(pl, rw.data(), &era, 1u, sb1,
                                          LYNX_EC_BOUNDED_DISTANCE, false, nullptr,
                                          e1_ws.ptr, e1_dws, nullptr, nullptr),
                     LYNX_SUCCESS);
            CHECK(memcmp(wk[era].data(), esh[era].data(), sb1) == 0);

            // Corrupt a surviving shard -> e=1 decode MUST fail verify with LYNX_INTEGRITY_FAILURE & zero mutation!
            wk = esh;
            memset(wk[era].data(), 0xBB, sb1);
            wk[3][sb1 - 1u] ^= 0x01u;
            const auto snap = wk;
            for (uint32_t j = 0u; j < 80u; ++j) rw[j] = wk[j].data();
            CHECK_EQ(cyclic_engine_decode(pl, rw.data(), &era, 1u, sb1,
                                          LYNX_EC_BOUNDED_DISTANCE, false, nullptr,
                                          e1_ws.ptr, e1_dws, nullptr, nullptr),
                     LYNX_INTEGRITY_FAILURE);
            for (uint32_t j = 0u; j < 80u; ++j) CHECK(memcmp(wk[j].data(), snap[j].data(), sb1) == 0);
        }
    }

    printf("  PASS: Cycle-1 +0 B WS contracts, partial tiles, r>16, & R2 regressions passed.\n");
}

// ============================================================================
// Test 7: Cycle-2 Fast 4KiB Planner Parity, Direct Repair, T4/B_Q, Axis-Pruned
//         DFT + PFA-15, Rader-NTT255, Paired-ZMM, spec_in_staged, & bp_8way Verify
// ============================================================================
void test_cycle2_optimizations_and_edge_cases(const std::vector<LynxCpuIsa>& isas) {
    printf("[Test 7] Cycle-2 fast 4KiB planner parity, T4/B_Q, axis-pruned DFT, Rader-NTT255 & bp_8way...\n");

    // 7a) Bit-exact differential parity: default 4 KiB planner fast path (limits == nullptr)
    //     vs generic coalesce_io_ranges (explicit identical 4 KiB LYNX_IO_MIN_BYTES limits)
    //     across ALL 6 Cyclic profiles, multiple targets, and multiple shard sizes!
    {
        struct PlanCase {
            LynxProfile prof;
            LynxLayout  layout;
            uint32_t    k;
            uint32_t    r;
            size_t      sb;
            uint32_t    targets[3];
        };
        static const PlanCase kPlanCases[7] = {
            {LYNX_PROFILE_CYCLIC_DFT_G3,      LYNX_LAYOUT_GRAY_BUCKET, 44u, 16u,   72000u, {0u, 22u, 44u}},
            {LYNX_PROFILE_CYCLIC_DFT_G4,      LYNX_LAYOUT_GRAY_BUCKET, 64u, 16u,  216000u, {0u, 21u, 64u}},
            {LYNX_PROFILE_CYCLIC_F2_255,      LYNX_LAYOUT_AUTO,        64u, 16u,   65536u, {0u, 17u, 64u}},
            {LYNX_PROFILE_CYCLIC_F2_257,      LYNX_LAYOUT_AUTO,        64u, 16u,   65536u, {0u, 13u, 64u}},
            {LYNX_PROFILE_CYCLIC_F2_257,      LYNX_LAYOUT_AUTO,        64u, 16u, 1048576u, {0u, 33u, 64u}},
            {LYNX_PROFILE_CYCLIC_F2_4369,     LYNX_LAYOUT_AUTO,        64u, 16u,  262144u, {0u, 15u, 64u}},
            {LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_AUTO,        64u, 16u,   65536u, {0u, 16u, 64u}},
        };

        lynx_io_limits_t ref_lim{};
        ref_lim.struct_size  = static_cast<uint32_t>(sizeof(lynx_io_limits_t));
        ref_lim.policy       = LYNX_IO_MIN_BYTES;
        ref_lim.sector_bytes = 4096u;
        ref_lim.max_transfer = UINT64_MAX;

        for (size_t ci = 0u; ci < 7u; ++ci) {
            const PlanCase& pc = kPlanCases[ci];
            const lynx_config_t cfg = make_cfg(pc.prof, pc.layout, pc.k, pc.r, 0u);
            CyclicEnginePlan pl{};
            CHECK_EQ(cyclic_engine_init(&pl, &cfg, LYNX_ISA_AUTO), LYNX_SUCCESS);

            size_t me = 0u, ms = 0u, mm = 0u;
            CHECK_EQ(cyclic_engine_plan_repair_bounds(pl, 1u, &me, &ms, &mm), LYNX_SUCCESS);

            for (uint32_t ti = 0u; ti < 3u; ++ti) {
                const uint32_t tgt = pc.targets[ti];
                CyclicRepairPlanRequest r_fast{};
                r_fast.targets      = &tgt;
                r_fast.target_count = 1u;
                r_fast.method       = LYNX_REPAIR_AUTO;
                r_fast.limits       = nullptr;

                CyclicRepairPlanRequest r_ref = r_fast;
                r_ref.limits = &ref_lim;

                size_t pws_f = 0u, pws_r = 0u;
                CHECK_EQ(cyclic_engine_plan_repair_workspace_bytes(pl, pc.sb, &r_fast, &pws_f), LYNX_SUCCESS);
                CHECK_EQ(cyclic_engine_plan_repair_workspace_bytes(pl, pc.sb, &r_ref,  &pws_r), LYNX_SUCCESS);
                AlignedBuf ws_f(pws_f);
                AlignedBuf ws_r(pws_r);

                std::vector<lynx_range_t>  ex_f(me), ex_r(me);
                std::vector<lynx_source_t> sr_f(ms), sr_r(ms);
                std::vector<lynx_piece_t>  mp_f(mm), mp_r(mm);
                lynx_internal::io::CoalesceOutputs io_f{}, io_r{};
                io_f.exact = ex_f.data(); io_f.exact_cap = me;
                io_f.sources = sr_f.data(); io_f.sources_cap = ms;
                io_f.map = mp_f.data(); io_f.map_cap = mm;
                io_r.exact = ex_r.data(); io_r.exact_cap = me;
                io_r.sources = sr_r.data(); io_r.sources_cap = ms;
                io_r.map = mp_r.data(); io_r.map_cap = mm;

                CHECK_EQ(cyclic_engine_plan_repair(pl, pc.sb, &r_fast, ws_f.ptr, ws_f.bytes, &io_f), LYNX_SUCCESS);
                CHECK_EQ(cyclic_engine_plan_repair(pl, pc.sb, &r_ref,  ws_r.ptr, ws_r.bytes, &io_r), LYNX_SUCCESS);

                CHECK_EQ(io_f.exact_count,  io_r.exact_count);
                CHECK_EQ(io_f.source_count, io_r.source_count);
                CHECK_EQ(io_f.map_count,    io_r.map_count);
                CHECK_EQ(io_f.stats.logical_bytes,       io_r.stats.logical_bytes);
                CHECK_EQ(io_f.stats.cached_bytes,        io_r.stats.cached_bytes);
                CHECK_EQ(io_f.stats.physical_bytes,      io_r.stats.physical_bytes);
                CHECK_EQ(io_f.stats.overread_bytes,      io_r.stats.overread_bytes);
                CHECK_EQ(io_f.stats.helper_count,        io_r.stats.helper_count);
                CHECK_EQ(io_f.stats.read_count,          io_r.stats.read_count);
                CHECK_EQ(io_f.stats.max_helper_bytes,    io_r.stats.max_helper_bytes);
                CHECK_EQ(io_f.stats.max_helper_extents,  io_r.stats.max_helper_extents);
                CHECK(memcmp(&io_f.stats.helpers, &io_r.stats.helpers, sizeof(lynx_mask_t)) == 0);
                // Independent logical-range sanity check: sorted, disjoint, non-empty, in-bounds!
                CHECK(io_f.exact_count > 0u);
                uint64_t sum_logical = 0u;
                for (size_t ei = 0u; ei < io_f.exact_count; ++ei) {
                    CHECK(ex_f[ei].len > 0u);
                    CHECK(ex_f[ei].off + ex_f[ei].len <= pc.sb);
                    sum_logical += ex_f[ei].len;
                    if (ei > 0u) {
                        CHECK(ex_f[ei - 1u].node < ex_f[ei].node ||
                              (ex_f[ei - 1u].node == ex_f[ei].node &&
                               ex_f[ei - 1u].off + ex_f[ei - 1u].len <= ex_f[ei].off));
                    }
                }
                CHECK_EQ(sum_logical, io_f.stats.logical_bytes);
                if (io_f.exact_count == io_r.exact_count) {
                    CHECK(memcmp(ex_f.data(), ex_r.data(), io_f.exact_count * sizeof(lynx_range_t)) == 0);
                }
                if (io_f.source_count == io_r.source_count) {
                    CHECK(memcmp(sr_f.data(), sr_r.data(), io_f.source_count * sizeof(lynx_source_t)) == 0);
                }
                if (io_f.map_count == io_r.map_count) {
                    CHECK(memcmp(mp_f.data(), mp_r.data(), io_f.map_count * sizeof(lynx_piece_t)) == 0);
                }

                // Atomicity & error guards on fast path (ti == 0): STORAGE_TOO_SMALL + INVALID_ARGUMENT!
                if (ti == 0u && io_f.exact_count > 1u && io_f.source_count > 1u) {
                    std::vector<lynx_range_t>  ex_s(me), ex_ref_s(me);
                    std::vector<lynx_source_t> sr_s(ms), sr_ref_s(ms);
                    std::vector<lynx_piece_t>  mp_s(mm), mp_ref_s(mm);
                    memset(ex_s.data(), 0xA5, ex_s.size() * sizeof(lynx_range_t));
                    memset(sr_s.data(), 0xA5, sr_s.size() * sizeof(lynx_source_t));
                    memset(mp_s.data(), 0xA5, mp_s.size() * sizeof(lynx_piece_t));
                    ex_ref_s = ex_s;
                    sr_ref_s = sr_s;
                    mp_ref_s = mp_s;
                    lynx_internal::io::CoalesceOutputs small_io = io_f;
                    small_io.exact = ex_s.data();
                    small_io.sources = sr_s.data();
                    small_io.map = mp_s.data();
                    small_io.sources_cap = io_f.source_count - 1u;
                    small_io.exact_count = 777u;
                    small_io.source_count = 888u;
                    small_io.map_count = 999u;
                    memset(&small_io.stats, 0x5A, sizeof(small_io.stats));
                    const lynx_internal::io::CoalesceStats stats_sent = small_io.stats;
                    CHECK_EQ(cyclic_engine_plan_repair(pl, pc.sb, &r_fast, ws_f.ptr, ws_f.bytes, &small_io),
                             LYNX_STORAGE_TOO_SMALL);
                    CHECK_EQ(small_io.exact_count,  io_f.exact_count);
                    CHECK_EQ(small_io.source_count, io_f.source_count);
                    CHECK_EQ(small_io.map_count,    io_f.map_count);
                    CHECK(memcmp(ex_s.data(), ex_ref_s.data(), ex_s.size() * sizeof(lynx_range_t)) == 0);
                    CHECK(memcmp(sr_s.data(), sr_ref_s.data(), sr_s.size() * sizeof(lynx_source_t)) == 0);
                    CHECK(memcmp(mp_s.data(), mp_ref_s.data(), mp_s.size() * sizeof(lynx_piece_t)) == 0);
                    CHECK(memcmp(&small_io.stats, &stats_sent, sizeof(stats_sent)) == 0);

                    lynx_internal::io::CoalesceOutputs bad_ptr = io_f;
                    bad_ptr.map = nullptr;
                    CHECK_EQ(cyclic_engine_plan_repair(pl, pc.sb, &r_fast, ws_f.ptr, ws_f.bytes, &bad_ptr),
                             LYNX_INVALID_ARGUMENT);
                }
            }
        }
    }

    // 7b) 230_flat_t16: T4_N encode/128-stripe verify + closed-form B_Q across 8 same-group
    //     pairs (g <= 2 and g > 2, reversed order, parity group, partial tile S = 66560)!
    {
        const size_t sb_list[2] = {65536u, 66560u}; // 4096 and 4160 bytes/plane (partial tile!)
        for (size_t si = 0u; si < 2u; ++si) {
            const size_t sb = sb_list[si];
            const lynx_config_t cfg = make_cfg(LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_AUTO, 64u, 16u, 0u);
            CyclicEnginePlan pl_ref{};
            CHECK_EQ(cyclic_engine_init(&pl_ref, &cfg, LYNX_ISA_SCALAR), LYNX_SUCCESS);

            std::vector<std::vector<uint8_t>> sh_ref(80u, std::vector<uint8_t>(sb, 0u));
            for (uint32_t d = 0u; d < 64u; ++d) fill_pattern(sh_ref[d].data(), sb, 0x230C20u + static_cast<uint32_t>(si) * 97u + d);
            std::vector<const uint8_t*> dp(64u);
            std::vector<uint8_t*> pp(16u);
            for (uint32_t d = 0u; d < 64u; ++d) dp[d] = sh_ref[d].data();
            for (uint32_t p = 0u; p < 16u; ++p) pp[p] = sh_ref[64u + p].data();

            size_t ews = 0u, dws = 0u, rws = 0u;
            CHECK_EQ(cyclic_engine_workspace_bytes(pl_ref, CYCLIC_OP_ENCODE, sb, &ews), LYNX_SUCCESS);
            CHECK_EQ(cyclic_engine_workspace_bytes(pl_ref, CYCLIC_OP_DECODE_ERASURES, sb, &dws), LYNX_SUCCESS);
            CHECK_EQ(cyclic_engine_workspace_bytes(pl_ref, CYCLIC_OP_REPAIR, sb, &rws), LYNX_SUCCESS);
            AlignedBuf ws(dws > ews ? dws : ews);
            CHECK_EQ(cyclic_engine_encode(pl_ref, dp.data(), pp.data(), sb, ws.ptr, ews), LYNX_SUCCESS);

            for (size_t ii = 0u; ii < isas.size(); ++ii) {
                CyclicEnginePlan pl{};
                CHECK_EQ(cyclic_engine_init(&pl, &cfg, isas[ii]), LYNX_SUCCESS);

                // Bit-exact encode across ALL 6 ISAs
                std::vector<std::vector<uint8_t>> par(16u, std::vector<uint8_t>(sb, 0u));
                for (uint32_t p = 0u; p < 16u; ++p) pp[p] = par[p].data();
                CHECK_EQ(cyclic_engine_encode(pl, dp.data(), pp.data(), sb, ws.ptr, ews), LYNX_SUCCESS);
                for (uint32_t p = 0u; p < 16u; ++p) {
                    CHECK(memcmp(par[p].data(), sh_ref[64u + p].data(), sb) == 0);
                }

                // 128-stripe & 64-stripe verify + 1-bit tamper catch (last byte of partial tile!)
                std::vector<const uint8_t*> ro(80u);
                for (uint32_t j = 0u; j < 80u; ++j) ro[j] = sh_ref[j].data();
                CHECK_EQ(detail::t16_verify_simd(pl.impl.t16, *pl.kt, ro.data(), sb / 16u, ws.ptr, dws),
                         LYNX_SUCCESS);
                std::vector<uint8_t> bad_sh = sh_ref[79];
                bad_sh[sb - 1u] ^= 0x01u;
                ro[79] = bad_sh.data();
                CHECK_EQ(detail::t16_verify_simd(pl.impl.t16, *pl.kt, ro.data(), sb / 16u, ws.ptr, dws),
                         LYNX_INTEGRITY_FAILURE);
                ro[79] = sh_ref[79].data();

                // Closed-form B_Q same-group pair repair across g=0,1,2,3,7,15 (normal & reversed!)
                static const uint32_t kSamePairs[8][2] = {
                    {0u, 16u}, {16u, 0u}, {1u, 65u}, {2u, 34u},
                    {3u, 19u}, {7u, 71u}, {15u, 47u}, {64u, 32u}
                };
                std::vector<uint8_t> o0(sb), o1(sb);
                uint8_t* ops[2] = {o0.data(), o1.data()};
                for (size_t pi = 0u; pi < 8u; ++pi) {
                    CHECK_EQ(cyclic_engine_repair(pl, kSamePairs[pi], 2u, ro.data(), ops, sb,
                                                  false, nullptr, ws.ptr, rws, nullptr),
                             LYNX_SUCCESS);
                    CHECK(memcmp(o0.data(), sh_ref[kSamePairs[pi][0]].data(), sb) == 0);
                    CHECK(memcmp(o1.data(), sh_ref[kSamePairs[pi][1]].data(), sb) == 0);
                }
            }
        }
    }

    // 7c) 201_g3 (S=72000) & 202_g4 (S=216000): 0-D spatial, 1-D/2-D/3-D axis-pruned DFT,
    //     PFA-15 (non-GFNI) + row-major verify + physical-run repair in EVERY group!
    {
        const LynxCpuIsa pick_isas[2] = {LYNX_ISA_SCALAR, isas.back()};
        // 201 (44+16, groups: 0=[0..19], 1=[20..39], 2=[40..59], alpha=225, sub=320)
        {
            const size_t sb = 72000u;
            const lynx_config_t cfg = make_cfg(LYNX_PROFILE_CYCLIC_DFT_G3, LYNX_LAYOUT_GRAY_BUCKET, 44u, 16u, 0u);
            CyclicEnginePlan pl0{};
            CHECK_EQ(cyclic_engine_init(&pl0, &cfg, isas.back()), LYNX_SUCCESS);
            std::vector<std::vector<uint8_t>> sh(60u, std::vector<uint8_t>(sb, 0u));
            for (uint32_t d = 0u; d < 44u; ++d) fill_pattern(sh[d].data(), sb, 0x201C2u + d);
            std::vector<const uint8_t*> dp(44u);
            std::vector<uint8_t*> pp(16u);
            for (uint32_t d = 0u; d < 44u; ++d) dp[d] = sh[d].data();
            for (uint32_t p = 0u; p < 16u; ++p) pp[p] = sh[44u + p].data();
            size_t ews = 0u, dws = 0u, rws = 0u;
            CHECK_EQ(cyclic_engine_workspace_bytes(pl0, CYCLIC_OP_ENCODE, sb, &ews), LYNX_SUCCESS);
            CHECK_EQ(cyclic_engine_workspace_bytes(pl0, CYCLIC_OP_DECODE_ERASURES, sb, &dws), LYNX_SUCCESS);
            CHECK_EQ(cyclic_engine_workspace_bytes(pl0, CYCLIC_OP_REPAIR, sb, &rws), LYNX_SUCCESS);
            AlignedBuf ws(dws > ews ? dws : ews);
            CHECK_EQ(cyclic_engine_encode(pl0, dp.data(), pp.data(), sb, ws.ptr, ews), LYNX_SUCCESS);

            // Single-node repair in EVERY group (a_star = 0, 1, 2)
            std::vector<const uint8_t*> ro(60u);
            for (uint32_t j = 0u; j < 60u; ++j) ro[j] = sh[j].data();
            const uint32_t g_tgts[3] = {0u, 20u, 44u};
            for (uint32_t ti = 0u; ti < 3u; ++ti) {
                std::vector<uint8_t> out(sb, 0xCCu);
                uint8_t* op[1] = {out.data()};
                CHECK_EQ(cyclic_engine_repair(pl0, &g_tgts[ti], 1u, ro.data(), op, sb,
                                              true, nullptr, ws.ptr, rws, nullptr),
                         LYNX_SUCCESS);
                CHECK(memcmp(out.data(), sh[g_tgts[ti]].data(), sb) == 0);
            }

            // 0-D (group 0 only, group 2 only), 1-D ({0,2}, {1,2}), 2-D ({0,1,2})
            const uint32_t patterns[5][4] = {
                {0u, 1u, 2u, 3u},       // 0-D (g=0)
                {44u, 45u, 46u, 47u},   // 0-D (g=dims)
                {0u, 5u, 44u, 59u},     // 1-D (ax0)
                {20u, 25u, 45u, 58u},   // 1-D (ax1)
                {0u, 20u, 44u, 59u},    // 2-D (ax0+ax1)
            };
            for (int ii = 0; ii < 2; ++ii) {
                CyclicEnginePlan pl{};
                CHECK_EQ(cyclic_engine_init(&pl, &cfg, pick_isas[ii]), LYNX_SUCCESS);
                for (int pi = 0; pi < 5; ++pi) {
                    auto wk = sh;
                    std::vector<uint8_t*> rw(60u);
                    for (uint32_t j = 0u; j < 60u; ++j) rw[j] = wk[j].data();
                    for (int e = 0; e < 4; ++e) memset(wk[patterns[pi][e]].data(), 0xEE, sb);
                    CHECK_EQ(cyclic_engine_decode(pl, rw.data(), patterns[pi], 4u, sb,
                                                  LYNX_EC_BOUNDED_DISTANCE, false, nullptr,
                                                  ws.ptr, dws, nullptr, nullptr),
                             LYNX_SUCCESS);
                    for (int e = 0; e < 4; ++e) {
                        CHECK(memcmp(wk[patterns[pi][e]].data(), sh[patterns[pi][e]].data(), sb) == 0);
                    }
                }
            }
        }
        // 202 (64+16, groups 0=[0..19], 1=[20..39], 2=[40..59], 3=[60..79], alpha=3375, sub=64)
        {
            const size_t sb = 216000u;
            const lynx_config_t cfg = make_cfg(LYNX_PROFILE_CYCLIC_DFT_G4, LYNX_LAYOUT_GRAY_BUCKET, 64u, 16u, 0u);
            CyclicEnginePlan pl0{};
            CHECK_EQ(cyclic_engine_init(&pl0, &cfg, isas.back()), LYNX_SUCCESS);
            std::vector<std::vector<uint8_t>> sh(80u, std::vector<uint8_t>(sb, 0u));
            for (uint32_t d = 0u; d < 64u; ++d) fill_pattern(sh[d].data(), sb, 0x202C2u + d);
            std::vector<const uint8_t*> dp(64u);
            std::vector<uint8_t*> pp(16u);
            for (uint32_t d = 0u; d < 64u; ++d) dp[d] = sh[d].data();
            for (uint32_t p = 0u; p < 16u; ++p) pp[p] = sh[64u + p].data();
            size_t ews = 0u, dws = 0u, rws = 0u;
            CHECK_EQ(cyclic_engine_workspace_bytes(pl0, CYCLIC_OP_ENCODE, sb, &ews), LYNX_SUCCESS);
            CHECK_EQ(cyclic_engine_workspace_bytes(pl0, CYCLIC_OP_DECODE_ERASURES, sb, &dws), LYNX_SUCCESS);
            CHECK_EQ(cyclic_engine_workspace_bytes(pl0, CYCLIC_OP_REPAIR, sb, &rws), LYNX_SUCCESS);
            AlignedBuf ws(dws > ews ? dws : ews);
            CHECK_EQ(cyclic_engine_encode(pl0, dp.data(), pp.data(), sb, ws.ptr, ews), LYNX_SUCCESS);

            // Single-node repair in EVERY group (a_star = 0, 1, 2, 3)
            std::vector<const uint8_t*> ro(80u);
            for (uint32_t j = 0u; j < 80u; ++j) ro[j] = sh[j].data();
            const uint32_t g_tgts[4] = {0u, 20u, 40u, 64u};
            for (uint32_t ti = 0u; ti < 4u; ++ti) {
                std::vector<uint8_t> out(sb, 0xCCu);
                uint8_t* op[1] = {out.data()};
                CHECK_EQ(cyclic_engine_repair(pl0, &g_tgts[ti], 1u, ro.data(), op, sb,
                                              true, nullptr, ws.ptr, rws, nullptr),
                         LYNX_SUCCESS);
                CHECK(memcmp(out.data(), sh[g_tgts[ti]].data(), sb) == 0);
            }

            // 0-D, 1-D (ax2), 2-D (ax0+ax2), 3-D (ax0+ax1+ax2) + row-major verify 1-bit tamper!
            const uint32_t pats202[4][4] = {
                {0u, 1u, 2u, 3u},       // 0-D (g=0)
                {40u, 41u, 64u, 79u},   // 1-D (ax2)
                {0u, 40u, 64u, 79u},    // 2-D (ax0+ax2)
                {0u, 20u, 40u, 64u},    // 3-D (ax0+ax1+ax2)
            };
            for (int pi = 0; pi < 4; ++pi) {
                auto wk = sh;
                std::vector<uint8_t*> rw(80u);
                for (uint32_t j = 0u; j < 80u; ++j) rw[j] = wk[j].data();
                for (int e = 0; e < 4; ++e) memset(wk[pats202[pi][e]].data(), 0xDD, sb);
                CHECK_EQ(cyclic_engine_decode(pl0, rw.data(), pats202[pi], 4u, sb,
                                              LYNX_EC_BOUNDED_DISTANCE, false, nullptr,
                                              ws.ptr, dws, nullptr, nullptr),
                         LYNX_SUCCESS);
                for (int e = 0; e < 4; ++e) {
                    CHECK(memcmp(wk[pats202[pi][e]].data(), sh[pats202[pi][e]].data(), sb) == 0);
                }
            }
            // Row-major verify 1-bit tamper catch
            std::vector<uint8_t> bad = sh[79];
            bad[sb - 1u] ^= 0x80u;
            ro[79] = bad.data();
            CHECK_EQ(detail::dft_verify_simd(pl0.impl.dft, *pl0.kt, ro.data(), 64u, ws.ptr, dws),
                     LYNX_INTEGRITY_FAILURE);
        }
    }

    // 7d) F2 211/212/213: spec_in_staged (64K), Rader-NTT255 vs SCALAR 5,683-mul Karatsuba,
    //     Paired-ZMM (213 256K), multi-row bp_8way verify (including row-0-cancelled tamper!),
    //     and repair_single_4369 with subpacket_bytes > 64 (S = 524288, sub = 128)!
    {
        struct F2Case { LynxProfile prof; size_t sb; };
        static const F2Case kF2Cases[3] = {
            {LYNX_PROFILE_CYCLIC_F2_255,   65536u},
            {LYNX_PROFILE_CYCLIC_F2_257,   65536u},
            {LYNX_PROFILE_CYCLIC_F2_4369, 262144u},
        };
        for (size_t ci = 0u; ci < 3u; ++ci) {
            const size_t sb = kF2Cases[ci].sb;
            const lynx_config_t cfg = make_cfg(kF2Cases[ci].prof, LYNX_LAYOUT_AUTO, 64u, 16u, 0u);
            CyclicEnginePlan pl_sc{};
            CHECK_EQ(cyclic_engine_init(&pl_sc, &cfg, LYNX_ISA_SCALAR), LYNX_SUCCESS);

            std::vector<std::vector<uint8_t>> sh_ref(80u, std::vector<uint8_t>(sb, 0u));
            for (uint32_t d = 0u; d < 64u; ++d) fill_pattern(sh_ref[d].data(), sb, 0xF2C20u + static_cast<uint32_t>(ci) * 100u + d);
            std::vector<const uint8_t*> dp(64u);
            std::vector<uint8_t*> pp(16u);
            for (uint32_t d = 0u; d < 64u; ++d) dp[d] = sh_ref[d].data();
            for (uint32_t p = 0u; p < 16u; ++p) pp[p] = sh_ref[64u + p].data();

            size_t ews = 0u, dws = 0u;
            CHECK_EQ(cyclic_engine_workspace_bytes(pl_sc, CYCLIC_OP_ENCODE, sb, &ews), LYNX_SUCCESS);
            CHECK_EQ(cyclic_engine_workspace_bytes(pl_sc, CYCLIC_OP_DECODE_ERASURES, sb, &dws), LYNX_SUCCESS);
            AlignedBuf ws(dws > ews ? dws : ews);
            CHECK_EQ(cyclic_engine_encode(pl_sc, dp.data(), pp.data(), sb, ws.ptr, ews), LYNX_SUCCESS);

            // Check EVERY live ISA matches SCALAR bit-for-bit on encode + 4-erasure decode!
            const uint32_t e4[4] = {0u, 17u, 42u, 73u};
            for (size_t ii = 0u; ii < isas.size(); ++ii) {
                CyclicEnginePlan pl{};
                CHECK_EQ(cyclic_engine_init(&pl, &cfg, isas[ii]), LYNX_SUCCESS);

                std::vector<std::vector<uint8_t>> par(16u, std::vector<uint8_t>(sb, 0u));
                for (uint32_t p = 0u; p < 16u; ++p) pp[p] = par[p].data();
                CHECK_EQ(cyclic_engine_encode(pl, dp.data(), pp.data(), sb, ws.ptr, ews), LYNX_SUCCESS);
                for (uint32_t p = 0u; p < 16u; ++p) {
                    CHECK(memcmp(par[p].data(), sh_ref[64u + p].data(), sb) == 0);
                }

                auto wk = sh_ref;
                std::vector<uint8_t*> rw(80u);
                for (uint32_t j = 0u; j < 80u; ++j) rw[j] = wk[j].data();
                for (int e = 0; e < 4; ++e) memset(wk[e4[e]].data(), 0xAA, sb);
                CHECK_EQ(cyclic_engine_decode(pl, rw.data(), e4, 4u, sb,
                                              LYNX_EC_BOUNDED_DISTANCE, false, nullptr,
                                              ws.ptr, dws, nullptr, nullptr),
                         LYNX_SUCCESS);
                for (int e = 0; e < 4; ++e) {
                    CHECK(memcmp(wk[e4[e]].data(), sh_ref[e4[e]].data(), sb) == 0);
                }

                // Multi-row bp_8way verify: 2-shard cancellation tamper passes row-0 XOR check
                // and MUST be caught by row >= 1 CRT zero-check!
                std::vector<uint8_t> t0 = sh_ref[0];
                std::vector<uint8_t> t1 = sh_ref[1];
                t0[sb - 1u] ^= 0x01u;
                t1[sb - 1u] ^= 0x01u;
                std::vector<const uint8_t*> ro(80u);
                for (uint32_t j = 0u; j < 80u; ++j) ro[j] = sh_ref[j].data();
                ro[0] = t0.data();
                ro[1] = t1.data();
                CHECK_EQ(detail::f2_verify_simd(pl.impl.f2, *pl.kt, ro.data(),
                                                sb / pl.alpha, ws.ptr, dws),
                         LYNX_INTEGRITY_FAILURE);
            }
        }

        // 213 repair_single_4369 forced chunk=64 (< sub=128) + odd sub=65 (1B tail) +
        // multi-row B>=2 bp_8way row-0-cancelled tamper check (stripe_bytes = 40 MiB > 24 MiB)!
        {
            const size_t sb = 524288u; // 4096 * 128 => stripe = 80 * 512 KiB = 40 MiB > 24 MiB!
            const lynx_config_t cfg = make_cfg(LYNX_PROFILE_CYCLIC_F2_4369, LYNX_LAYOUT_AUTO, 64u, 16u, 0u);
            CyclicEnginePlan pl{};
            CHECK_EQ(cyclic_engine_init(&pl, &cfg, isas.back()), LYNX_SUCCESS);
            std::vector<std::vector<uint8_t>> sh(80u, std::vector<uint8_t>(sb, 0u));
            for (uint32_t d = 0u; d < 64u; ++d) fill_pattern(sh[d].data(), sb, 0x436980u + d);
            std::vector<const uint8_t*> dp(64u), ro(80u);
            std::vector<uint8_t*> pp(16u);
            for (uint32_t d = 0u; d < 64u; ++d) dp[d] = sh[d].data();
            for (uint32_t p = 0u; p < 16u; ++p) pp[p] = sh[64u + p].data();
            for (uint32_t j = 0u; j < 80u; ++j) ro[j] = sh[j].data();
            size_t ews = 0u, dws = 0u;
            CHECK_EQ(cyclic_engine_workspace_bytes(pl, CYCLIC_OP_ENCODE, sb, &ews), LYNX_SUCCESS);
            CHECK_EQ(cyclic_engine_workspace_bytes(pl, CYCLIC_OP_DECODE_ERASURES, sb, &dws), LYNX_SUCCESS);
            const size_t min_rws = detail::f2_simd_repair_ws_bytes(pl.impl.f2); // exact 4369 * 64 = 279,616 B
            const size_t big_ws  = (dws > ews ? dws : ews) + 4369u * 128u;
            AlignedBuf ws(big_ws);
            CHECK_EQ(cyclic_engine_encode(pl, dp.data(), pp.data(), sb, ws.ptr, ews), LYNX_SUCCESS);

            // (i) Direct multi-row B>=2 bp_8way verify on 213 (stripe=40 MiB > 24 MiB, ws >= 4*4369*128):
            CHECK_EQ(detail::f2_verify_simd(pl.impl.f2, *pl.kt, ro.data(), 128u, ws.ptr, big_ws),
                     LYNX_SUCCESS);
            std::vector<uint8_t> t0 = sh[0];
            std::vector<uint8_t> t1 = sh[1];
            t0[sb - 1u] ^= 0x01u;
            t1[sb - 1u] ^= 0x01u;
            ro[0] = t0.data();
            ro[1] = t1.data();
            CHECK_EQ(detail::f2_verify_simd(pl.impl.f2, *pl.kt, ro.data(), 128u, ws.ptr, big_ws),
                     LYNX_INTEGRITY_FAILURE);
            ro[0] = sh[0].data();
            ro[1] = sh[1].data();

            // (ii) Forced chunk=64 split-strip path (exact min_rws = 279,616 B) vs full-width chunk=128:
            const uint32_t tgts[3] = {0u, 1u, 65u};
            std::vector<uint8_t> out(sb, 0x55u);
            for (int ti = 0; ti < 3; ++ti) {
                memset(out.data(), 0x55, sb);
                CHECK_EQ(detail::f2_repair_single_simd(pl.impl.f2, *pl.kt, tgts[ti], ro.data(),
                                                       out.data(), 128u, ws.ptr, min_rws, nullptr),
                         LYNX_SUCCESS);
                CHECK(memcmp(out.data(), sh[tgts[ti]].data(), sb) == 0);
                memset(out.data(), 0x66, sb);
                CHECK_EQ(detail::f2_repair_single_simd(pl.impl.f2, *pl.kt, tgts[ti], ro.data(),
                                                       out.data(), 128u, ws.ptr, big_ws, nullptr),
                         LYNX_SUCCESS);
                CHECK(memcmp(out.data(), sh[tgts[ti]].data(), sb) == 0);
            }

            // (iii) Odd sub=65 (64 + 1B remainder under forced chunk=64):
            const size_t sb_odd = 4096u * 65u;
            std::vector<std::vector<uint8_t>> sh_odd(80u, std::vector<uint8_t>(sb_odd, 0u));
            for (uint32_t d = 0u; d < 64u; ++d) fill_pattern(sh_odd[d].data(), sb_odd, 0x436965u + d);
            for (uint32_t d = 0u; d < 64u; ++d) dp[d] = sh_odd[d].data();
            for (uint32_t p = 0u; p < 16u; ++p) pp[p] = sh_odd[64u + p].data();
            for (uint32_t j = 0u; j < 80u; ++j) ro[j] = sh_odd[j].data();
            CHECK_EQ(detail::f2_encode_simd(pl.impl.f2, *pl.kt, dp.data(), pp.data(), 65u, ws.ptr, big_ws),
                     LYNX_SUCCESS);
            std::vector<uint8_t> out_odd(sb_odd, 0x77u);
            for (int ti = 0; ti < 2; ++ti) {
                memset(out_odd.data(), 0x77, sb_odd);
                CHECK_EQ(detail::f2_repair_single_simd(pl.impl.f2, *pl.kt, tgts[ti], ro.data(),
                                                       out_odd.data(), 65u, ws.ptr, min_rws, nullptr),
                         LYNX_SUCCESS);
                CHECK(memcmp(out_odd.data(), sh_odd[tgts[ti]].data(), sb_odd) == 0);
            }
        }
    }

    // 7e) Zero/invalid subpacket_bytes guards across ALL 3 internal SIMD backends (0 div-by-zero!).
    {
        AlignedBuf ws(2u * 1024u * 1024u);
        uint8_t dummy = 0u;
        const uint8_t* ro[80];
        uint8_t* rw[16];
        for (uint32_t i = 0u; i < 80u; ++i) ro[i] = &dummy;
        for (uint32_t i = 0u; i < 16u; ++i) rw[i] = &dummy;
        const uint32_t e1[1] = {0u};
        uint32_t u_pos[16] = {}, u_cnt = 0u, err_pos[16] = {}, err_cnt = 0u;

        // DFT (201)
        {
            const lynx_config_t cfg = make_cfg(LYNX_PROFILE_CYCLIC_DFT_G3, LYNX_LAYOUT_GRAY_BUCKET, 44u, 16u, 0u);
            CyclicEnginePlan pl{};
            CHECK_EQ(cyclic_engine_init(&pl, &cfg, isas.back()), LYNX_SUCCESS);
            CHECK_EQ(detail::dft_encode_simd(pl.impl.dft, *pl.kt, ro, rw, 0u, ws.ptr, ws.bytes), LYNX_INVALID_ARGUMENT);
            CHECK_EQ(detail::dft_verify_simd(pl.impl.dft, *pl.kt, ro, 0u, ws.ptr, ws.bytes), LYNX_INVALID_ARGUMENT);
            CHECK_EQ(detail::dft_repair_single_simd(pl.impl.dft, *pl.kt, 0u, ro, &dummy, 0u, false, nullptr), LYNX_INVALID_ARGUMENT);
            CHECK_EQ(detail::dft_decode_erasures_staged_simd(pl.impl.dft, *pl.kt, ro, e1, 1u, 0u, rw, ws.ptr, ws.bytes, false), LYNX_INVALID_ARGUMENT);
            CHECK_EQ(detail::dft_decode_bdd_staged_simd(pl.impl.dft, *pl.kt, ro, e1, 1u, 0u, rw, u_pos, &u_cnt, err_pos, &err_cnt, ws.ptr, ws.bytes), LYNX_INVALID_ARGUMENT);
        }
        // F2 (211, 212, 213)
        const LynxProfile f2_profs[3] = {LYNX_PROFILE_CYCLIC_F2_255, LYNX_PROFILE_CYCLIC_F2_257, LYNX_PROFILE_CYCLIC_F2_4369};
        for (int pi = 0; pi < 3; ++pi) {
            const lynx_config_t cfg = make_cfg(f2_profs[pi], LYNX_LAYOUT_AUTO, 64u, 16u, 0u);
            CyclicEnginePlan pl{};
            CHECK_EQ(cyclic_engine_init(&pl, &cfg, isas.back()), LYNX_SUCCESS);
            CHECK_EQ(detail::f2_encode_simd(pl.impl.f2, *pl.kt, ro, rw, 0u, ws.ptr, ws.bytes), LYNX_INVALID_ARGUMENT);
            CHECK_EQ(detail::f2_verify_simd(pl.impl.f2, *pl.kt, ro, 0u, ws.ptr, ws.bytes), LYNX_INVALID_ARGUMENT);
            CHECK_EQ(detail::f2_repair_single_simd(pl.impl.f2, *pl.kt, 0u, ro, &dummy, 0u, ws.ptr, ws.bytes, nullptr), LYNX_INVALID_ARGUMENT);
            CHECK_EQ(detail::f2_decode_erasures_staged_simd(pl.impl.f2, *pl.kt, ro, e1, 1u, 0u, rw, ws.ptr, ws.bytes, false), LYNX_INVALID_ARGUMENT);
            CHECK_EQ(detail::f2_decode_bdd_staged_simd(pl.impl.f2, *pl.kt, ro, e1, 1u, 0u, rw, u_pos, &u_cnt, err_pos, &err_cnt, ws.ptr, ws.bytes), LYNX_INVALID_ARGUMENT);
        }
        // T16 (230): 0 and non-multiple of 16
        {
            const lynx_config_t cfg = make_cfg(LYNX_PROFILE_TRANSPOSE_FLAT_T16, LYNX_LAYOUT_AUTO, 64u, 16u, 0u);
            CyclicEnginePlan pl{};
            CHECK_EQ(cyclic_engine_init(&pl, &cfg, isas.back()), LYNX_SUCCESS);
            const uint8_t* hp[kT16N][kT16Alpha] = {};
            const size_t bad_subs[2] = {0u, 8u};
            for (int bi = 0; bi < 2; ++bi) {
                CHECK_EQ(detail::t16_encode_simd(pl.impl.t16, *pl.kt, ro, rw, bad_subs[bi], ws.ptr, ws.bytes), LYNX_INVALID_ARGUMENT);
                CHECK_EQ(detail::t16_verify_simd(pl.impl.t16, *pl.kt, ro, bad_subs[bi], ws.ptr, ws.bytes), LYNX_INVALID_ARGUMENT);
                CHECK_EQ(detail::t16_repair_single_planes_simd(pl.impl.t16, *pl.kt, 0u, hp, &dummy, bad_subs[bi], ws.ptr, ws.bytes, nullptr), LYNX_INVALID_ARGUMENT);
                CHECK_EQ(detail::t16_repair_two_cross_group_planes_simd(pl.impl.t16, *pl.kt, 0u, 1u, hp, &dummy, &dummy, bad_subs[bi], ws.ptr, ws.bytes, nullptr), LYNX_INVALID_ARGUMENT);
                CHECK_EQ(detail::t16_repair_two_same_group_planes_simd(pl.impl.t16, *pl.kt, 0u, 16u, hp, &dummy, &dummy, bad_subs[bi], ws.ptr, ws.bytes, nullptr), LYNX_INVALID_ARGUMENT);
                CHECK_EQ(detail::t16_decode_erasures_staged_simd(pl.impl.t16, *pl.kt, ro, e1, 1u, bad_subs[bi], rw, ws.ptr, ws.bytes, false), LYNX_INVALID_ARGUMENT);
            }
        }
    }

    printf("  PASS: Cycle-2 planner parity, T4/B_Q, axis-pruned DFT, Rader-NTT255 & bp_8way passed.\n");
}

} // namespace

int main() {
    const std::vector<LynxCpuIsa> isas = live_host_isas();
    printf("test_cyclic_c1: host detected ISA=%s, live supported ISAs (%zu):",
           isa_name(lynx_detected_isa()), isas.size());
    for (size_t i = 0u; i < isas.size(); ++i) {
        printf(" %s", isa_name(isas[i]));
    }
    printf("\n");

    if (isas.empty()) {
        fprintf(stderr, "FATAL: no supported host ISA detected!\n");
        return 1;
    }

    test_dft257_exact_5683(isas);
    test_golden_shas_all_isas(isas);
    test_differential_all_isas_and_sizes(isas);
    test_a2_coalesced_repairs();
    test_a3_vtc_zero_mutation();
    test_edge_and_hygiene_guards();
    test_cycle1_regressions_and_ws_contracts(isas);
    test_cycle2_optimizations_and_edge_cases(isas);

    if (g_failures != 0) {
        fprintf(stderr, "test_cyclic_c1: FAILED with %d error(s)\n", g_failures);
        return 1;
    }
    printf("test_cyclic_c1: ALL TESTS PASSED (0 failures).\n");
    return 0;
}
