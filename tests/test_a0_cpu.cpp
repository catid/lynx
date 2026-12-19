/*
 * test_a0_cpu.cpp — Synthetic CPUID Qualification & Per-Tier ISA Mask Tests.
 * Verifies 1-to-1 compiler/runtime feature gating for BOTH GCC/Clang/clang-cl
 * mode (require_msvc_arch_bits = false) and native MSVC /arch mode (true).
 */

#include "core/lynx_internal.hpp"

#include <cstdint>
#include <cstdio>
#if defined(__linux__) && defined(__aarch64__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#include <cstdlib>
#endif

namespace {

constexpr uint32_t kBitScalar     = 1u << LYNX_ISA_SCALAR;
constexpr uint32_t kBitSsse3      = 1u << LYNX_ISA_SSSE3;
constexpr uint32_t kBitAvx2       = 1u << LYNX_ISA_AVX2;
constexpr uint32_t kBitAvx2Gfni   = 1u << LYNX_ISA_AVX2_GFNI;
constexpr uint32_t kBitAvx512     = 1u << LYNX_ISA_AVX512;
constexpr uint32_t kBitAvx512Gfni = 1u << LYNX_ISA_AVX512_GFNI;

/* Leaf 1 ECX bits */
constexpr uint32_t kSse3    = 1u << 0u;
constexpr uint32_t kPclmul  = 1u << 1u;
constexpr uint32_t kSsse3   = 1u << 9u;
constexpr uint32_t kFma     = 1u << 12u;
constexpr uint32_t kSse41   = 1u << 19u;
constexpr uint32_t kSse42   = 1u << 20u;
constexpr uint32_t kMovbe   = 1u << 22u;
constexpr uint32_t kPopcnt  = 1u << 23u;
constexpr uint32_t kOsxsave = 1u << 27u;
constexpr uint32_t kAvx     = 1u << 28u;
constexpr uint32_t kF16c    = 1u << 29u;

/* Leaf 7 subleaf 0 EBX bits */
constexpr uint32_t kBmi1     = 1u << 3u;
constexpr uint32_t kAvx2     = 1u << 5u;
constexpr uint32_t kBmi2     = 1u << 8u;
constexpr uint32_t kAvx512f  = 1u << 16u;
constexpr uint32_t kAvx512dq = 1u << 17u;
constexpr uint32_t kAvx512cd = 1u << 28u;
constexpr uint32_t kAvx512bw = 1u << 30u;
constexpr uint32_t kAvx512vl = 1u << 31u;

/* Leaf 7 subleaf 0 ECX bits */
constexpr uint32_t kGfni       = 1u << 8u;
constexpr uint32_t kVpclmulqdq = 1u << 10u;

/* Extended leaf 0x80000001 ECX bits */
constexpr uint32_t kLzcnt = 1u << 5u;

constexpr uint64_t kXcr0Ymm = 0x06u;
constexpr uint64_t kXcr0Zmm = 0xE6u;

bool expect_mask(uint32_t got, uint32_t want, const char* label) {
    if (got != want) {
        std::fprintf(stderr, "FAIL [%s]: got 0x%x, expected 0x%x\n", label, got, want);
        return false;
    }
    return true;
}

} // namespace

int main() {
#if defined(__linux__) && defined(__aarch64__)
    const auto caps = getauxval(AT_HWCAP);
    const bool neon = (caps & HWCAP_ASIMD) != 0;
    if (lynx_internal::isa_is_supported(LYNX_ISA_NEON) != neon) return 1;
#ifdef HWCAP_SHA2
    if (lynx_internal::arm_has_sha2() != (neon && (caps & HWCAP_SHA2))) return 1;
#endif
#ifdef HWCAP_SHA3
    if (lynx_internal::arm_has_sha3() != (neon && (caps & HWCAP_SHA3))) return 1;
#endif
    if (std::getenv("LYNX_TEST_BASE_NEON") &&
        (lynx_internal::arm_has_sha2() || lynx_internal::arm_has_sha3())) return 1;
#endif
    const uint32_t all_l1_gnu =
        kSse3 | kPclmul | kSsse3 | kFma | kSse41 | kSse42 | kOsxsave | kAvx | kF16c;
    const uint32_t all_l1_msvc = all_l1_gnu | kMovbe | kPopcnt;
    const uint32_t all_l7b_gnu = kAvx2 | kAvx512f | kAvx512dq | kAvx512bw | kAvx512vl;
    const uint32_t all_l7b_msvc = all_l7b_gnu | kBmi1 | kBmi2 | kAvx512cd;
    const uint32_t all_l7c = kGfni | kVpclmulqdq;
    const uint32_t all_x86 =
        kBitScalar | kBitSsse3 | kBitAvx2 | kBitAvx2Gfni | kBitAvx512 | kBitAvx512Gfni;

    /* 1. leaf0 < 1 -> SCALAR only. */
    if (!expect_mask(
            lynx_internal::compute_x86_mask_from_cpuid(0u, all_l1_msvc, kXcr0Zmm, all_l7b_msvc, all_l7c, 0x80000001u, kLzcnt, false),
            kBitScalar, "leaf0=0")) return 1;

    /* 2. Full GNU/Clang/clang-cl CPU without BMI/POPCNT/MOVBE/LZCNT/AVX512CD/CX16/AES/RDRAND -> all 6 x86 tiers. */
    if (!expect_mask(
            lynx_internal::compute_x86_mask_from_cpuid(7u, all_l1_gnu, kXcr0Zmm, all_l7b_gnu, all_l7c, 0x80000000u, 0u, false),
            all_x86, "gnu_full_no_extra_bits")) return 2;

    /* 3. Missing OSXSAVE or XCR0 YMM blocks AVX2+, keeps SSSE3. */
    if (!expect_mask(
            lynx_internal::compute_x86_mask_from_cpuid(7u, all_l1_gnu & ~kOsxsave, kXcr0Zmm, all_l7b_gnu, all_l7c, 0u, 0u, false),
            kBitScalar | kBitSsse3, "no_osxsave")) return 3;
    if (!expect_mask(
            lynx_internal::compute_x86_mask_from_cpuid(7u, all_l1_gnu, 0x02u, all_l7b_gnu, all_l7c, 0u, 0u, false),
            kBitScalar | kBitSsse3, "no_os_ymm")) return 4;

    /* 4. Missing XCR0 ZMM blocks AVX512+, keeps AVX2 + AVX2_GFNI. */
    if (!expect_mask(
            lynx_internal::compute_x86_mask_from_cpuid(7u, all_l1_gnu, kXcr0Ymm, all_l7b_gnu, all_l7c, 0u, 0u, false),
            kBitScalar | kBitSsse3 | kBitAvx2 | kBitAvx2Gfni, "no_os_zmm")) return 5;

    /* 5. Plain AVX2 does not require FMA/F16C in GNU/Clang/clang-cl mode, but AVX-512 does. */
    if (!expect_mask(
            lynx_internal::compute_x86_mask_from_cpuid(7u, all_l1_gnu & ~kFma, kXcr0Zmm, all_l7b_gnu, all_l7c, 0u, 0u, false),
            kBitScalar | kBitSsse3 | kBitAvx2 | kBitAvx2Gfni, "gnu_no_fma_blocks_avx512")) return 6;
    if (!expect_mask(
            lynx_internal::compute_x86_mask_from_cpuid(7u, all_l1_gnu & ~kF16c, kXcr0Zmm, all_l7b_gnu, all_l7c, 0u, 0u, false),
            kBitScalar | kBitSsse3 | kBitAvx2 | kBitAvx2Gfni, "gnu_no_f16c_blocks_avx512")) return 7;

    /* 6. Missing PCLMUL blocks GFNI tiers; plain AVX512 still enabled. */
    if (!expect_mask(
            lynx_internal::compute_x86_mask_from_cpuid(7u, all_l1_gnu & ~kPclmul, kXcr0Zmm, all_l7b_gnu, all_l7c, 0u, 0u, false),
            kBitScalar | kBitSsse3 | kBitAvx2 | kBitAvx512, "no_pclmul")) return 8;

    /* 7. Missing VPCLMULQDQ blocks AVX512_GFNI while preserving AVX2_GFNI + AVX512. */
    if (!expect_mask(
            lynx_internal::compute_x86_mask_from_cpuid(7u, all_l1_gnu, kXcr0Zmm, all_l7b_gnu, kGfni, 0u, 0u, false),
            kBitScalar | kBitSsse3 | kBitAvx2 | kBitAvx2Gfni | kBitAvx512, "no_vpclmul")) return 9;

    /* 8. Native MSVC /arch mode: full bits pass; clearing ANY single MSVC /arch:AVX2 bit blocks AVX2+. */
    if (!expect_mask(
            lynx_internal::compute_x86_mask_from_cpuid(7u, all_l1_msvc, kXcr0Zmm, all_l7b_msvc, all_l7c, 0x80000001u, kLzcnt, true),
            all_x86, "msvc_full")) return 10;

    const uint32_t msvc_l1_required[] = {kFma, kF16c, kMovbe, kPopcnt};
    for (const uint32_t bit : msvc_l1_required) {
        if (!expect_mask(
                lynx_internal::compute_x86_mask_from_cpuid(7u, all_l1_msvc & ~bit, kXcr0Zmm, all_l7b_msvc, all_l7c, 0x80000001u, kLzcnt, true),
                kBitScalar | kBitSsse3, "msvc_missing_l1_avx2_bit")) return 11;
    }
    const uint32_t msvc_l7b_avx2_required[] = {kBmi1, kBmi2};
    for (const uint32_t bit : msvc_l7b_avx2_required) {
        if (!expect_mask(
                lynx_internal::compute_x86_mask_from_cpuid(7u, all_l1_msvc, kXcr0Zmm, all_l7b_msvc & ~bit, all_l7c, 0x80000001u, kLzcnt, true),
                kBitScalar | kBitSsse3, "msvc_missing_bmi_bit")) return 12;
    }
    /* Missing ext0 >= 0x80000001 or LZCNT bit blocks MSVC /arch:AVX2. */
    if (!expect_mask(
            lynx_internal::compute_x86_mask_from_cpuid(7u, all_l1_msvc, kXcr0Zmm, all_l7b_msvc, all_l7c, 0x80000000u, kLzcnt, true),
            kBitScalar | kBitSsse3, "msvc_ext0_too_low")) return 13;
    if (!expect_mask(
            lynx_internal::compute_x86_mask_from_cpuid(7u, all_l1_msvc, kXcr0Zmm, all_l7b_msvc, all_l7c, 0x80000001u, 0u, true),
            kBitScalar | kBitSsse3, "msvc_missing_lzcnt")) return 14;

    /* 9. Native MSVC /arch:AVX512 requires AVX-512CD; clearing it keeps AVX2+AVX2_GFNI. */
    if (!expect_mask(
            lynx_internal::compute_x86_mask_from_cpuid(7u, all_l1_msvc, kXcr0Zmm, all_l7b_msvc & ~kAvx512cd, all_l7c, 0x80000001u, kLzcnt, true),
            kBitScalar | kBitSsse3 | kBitAvx2 | kBitAvx2Gfni, "msvc_missing_avx512cd")) return 15;

    /* 10. SHA-NI helper requires leaf0 >= 7, SSE3, SSSE3, and leaf7 EBX[29] (independent of OSXSAVE/AVX). */
    constexpr uint32_t kShaNiBit = 1u << 29u;
    if (!lynx_internal::compute_x86_shani_from_cpuid(7u, kSse3 | kSsse3, kShaNiBit)) return 16;
    if (lynx_internal::compute_x86_shani_from_cpuid(6u, kSse3 | kSsse3, kShaNiBit)) return 17;
    if (lynx_internal::compute_x86_shani_from_cpuid(7u, kSsse3, kShaNiBit)) return 18;
    if (lynx_internal::compute_x86_shani_from_cpuid(7u, kSse3, kShaNiBit)) return 19;
    if (lynx_internal::compute_x86_shani_from_cpuid(7u, kSse3 | kSsse3, 0u)) return 20;

    std::printf("test_a0_cpu (C++20): PASS (synthetic CPUID GNU/Clang/clang-cl + native MSVC /arch qualification verified)\n");
    return 0;
}
