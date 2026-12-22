/*
 * test_a0_cpu.cpp — Synthetic CPUID Qualification & Per-Tier ISA Mask Tests.
 * Verifies 1-to-1 compiler/runtime feature gating for BOTH GCC/Clang/clang-cl
 * mode (require_msvc_arch_bits = false) and native MSVC /arch mode (true).
 */

#include "core/lynx_internal.hpp"

#include <cstdint>
#include <cstdio>
#if (defined(__linux__) || defined(__ANDROID__)) && defined(__aarch64__)
#include "core/arm_hwcap.hpp"
#include <cstdlib>
namespace lynx_internal {
#if defined(LYNX_HAS_ARM_PMULL)
namespace arm_pmull { void xor_neon(uint8_t* dst, const uint8_t* src, std::size_t bytes) noexcept; }
#endif
#if defined(LYNX_HAS_ARM_SHA3)
namespace arm_sha3 { void xor_neon(uint8_t* dst, const uint8_t* src, std::size_t bytes) noexcept; }
#endif
} // namespace lynx_internal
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
#if (defined(__linux__) || defined(__ANDROID__)) && defined(__aarch64__)
    using namespace lynx_internal;
    constexpr uint32_t base = kBitScalar | (1u << LYNX_ISA_NEON);
    static_assert(AT_HWCAP == 16 && AT_HWCAP2 == 26);
    static_assert(arm_mask_from_hwcap(~UINT64_C(2), ~UINT64_C(0)) == kBitScalar);
    static_assert(arm_mask_from_hwcap(UINT64_C(2), 0u) == base);
    static_assert(arm_mask_from_hwcap(UINT64_C(0x10005a), 0u) ==
                  (base | kArmAes | kArmPmull | kArmSha2 | kArmDotProd));
    static_assert(arm_mask_from_hwcap(UINT64_C(0x20002), UINT64_C(0x2002)) ==
                  (base | kArmSha3 | kArmI8mm | kArmSve2));
    const auto caps = getauxval(AT_HWCAP);
    const bool neon = (caps & HWCAP_ASIMD) != 0;
    if (isa_is_supported(LYNX_ISA_NEON) != neon) return 1;
    if (arm_has_pmull() != (neon && ((caps & HWCAP_PMULL) != 0))) return 1;
    if (arm_has_sha2() != (neon && ((caps & HWCAP_SHA2) != 0))) return 1;
    if (arm_has_sha3() != (neon && ((caps & HWCAP_SHA3) != 0))) return 1;
    if (std::getenv("LYNX_TEST_BASE_NEON") &&
        (arm_has_pmull() || arm_has_sha2() || arm_has_sha3())) return 1;
    if ((std::getenv("LYNX_TEST_ARM_PMULL") || std::getenv("LYNX_TEST_PI5")) && arm_has_sha3()) return 1;
    if (neon) {
#if defined(LYNX_HAS_ARM_SHA3)
        if (arm_has_sha3() && active_kernel_table().xor_acc != &arm_sha3::xor_neon) return 1;
#endif
#if defined(LYNX_HAS_ARM_PMULL)
        if (!arm_has_sha3() && arm_has_pmull() && active_kernel_table().xor_acc != &arm_pmull::xor_neon) return 1;
#endif
        if (!arm_has_sha3() && !arm_has_pmull() && active_kernel_table().xor_acc != &xor_neon) return 1;
    }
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

    /* 11. Synthetic ARM64 HWCAP/HWCAP2 tier qualification (Pi 3/4 baseline NEON -> Pi 5 Cortex-A76 PMULL -> Apple/Neoverse SHA3+I8MM). */
    constexpr uint32_t kBitNeon      = 1u << LYNX_ISA_NEON;
    constexpr uint32_t kArmSha2Bit   = 1u << 30u;
    constexpr uint32_t kArmSha3Bit   = 1u << 29u;
    constexpr uint32_t kArmPmullBit  = 1u << 27u;
    constexpr uint32_t kArmAesBit    = 1u << 26u;
    constexpr uint32_t kArmDpBit     = 1u << 25u;
    constexpr uint32_t kArmI8mmBit   = 1u << 24u;
    constexpr uint64_t kHwAsimd      = UINT64_C(1) << 1;
    constexpr uint64_t kHwAes        = UINT64_C(1) << 3;
    constexpr uint64_t kHwPmull      = UINT64_C(1) << 4;
    constexpr uint64_t kHwSha2       = UINT64_C(1) << 6;
    constexpr uint64_t kHwSha3       = UINT64_C(1) << 17;
    constexpr uint64_t kHwDp         = UINT64_C(1) << 20;
    constexpr uint64_t kHw2I8mm      = UINT64_C(1) << 13;

    if (!expect_mask(
            lynx_internal::compute_arm64_mask_from_hwcaps(kHwPmull | kHwSha3, kHw2I8mm),
            kBitScalar, "arm64_no_asimd_blocks_all_simd")) return 21;
    if (!expect_mask(
            lynx_internal::compute_arm64_mask_from_hwcaps(kHwAsimd, 0u),
            kBitScalar | kBitNeon, "arm64_pi3_pi4_base_neon")) return 22;
    if (!expect_mask(
            lynx_internal::compute_arm64_mask_from_hwcaps(kHwAsimd | kHwPmull | kHwAes | kHwSha2 | kHwDp, 0u),
            kBitScalar | kBitNeon | kArmPmullBit | kArmAesBit | kArmSha2Bit | kArmDpBit,
            "arm64_pi5_cortex_a76_pmull_no_sha3")) return 23;
    if (!expect_mask(
            lynx_internal::compute_arm64_mask_from_hwcaps(kHwAsimd | kHwPmull | kHwAes | kHwSha2 | kHwSha3 | kHwDp, kHw2I8mm),
            kBitScalar | kBitNeon | kArmPmullBit | kArmAesBit | kArmSha2Bit | kArmSha3Bit | kArmDpBit | kArmI8mmBit,
            "arm64_apple_neoverse_full")) return 24;

    std::printf("test_a0_cpu (C++20): PASS (synthetic x86 CPUID + ARM64 HWCAP/Pi5/Apple qualification verified)\n");
    return 0;
}
