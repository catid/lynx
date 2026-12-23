#pragma once

#include "lynx/lynx.h"
#include <cstdint>

// Private bits in the cached CPU mask, above the public lynx_isa_t values.
namespace lynx_internal {
enum ArmFeature : uint32_t {
    kArmSha2    = 1u << 30,
    kArmSha3    = 1u << 29,
    // Bit 28 is used for x86 SHA-NI.
    kArmPmull   = 1u << 27,
    kArmAes     = 1u << 26,
    kArmDotProd = 1u << 25,
    kArmI8mm    = 1u << 24,
    kArmSve2    = 1u << 23,
};

constexpr uint32_t arm_mask_from_hwcap(uint64_t caps, uint64_t caps2) noexcept {
    constexpr uint64_t kHwcapAsimd   = UINT64_C(1) << 1;
    constexpr uint64_t kHwcapAes     = UINT64_C(1) << 3;
    constexpr uint64_t kHwcapPmull   = UINT64_C(1) << 4;
    constexpr uint64_t kHwcapSha2    = UINT64_C(1) << 6;
    constexpr uint64_t kHwcapSha3    = UINT64_C(1) << 17;
    constexpr uint64_t kHwcapAsimdDp = UINT64_C(1) << 20;
    constexpr uint64_t kHwcap2Sve2   = UINT64_C(1) << 1;
    constexpr uint64_t kHwcap2I8mm   = UINT64_C(1) << 13;

    uint32_t mask = 1u << LYNX_ISA_SCALAR;
    if ((caps & kHwcapAsimd) == 0u) return mask;
    mask |= 1u << LYNX_ISA_NEON;
    if ((caps & kHwcapPmull) != 0u)   mask |= kArmPmull;
    if ((caps & kHwcapAes) != 0u)     mask |= kArmAes;
    if ((caps & kHwcapSha2) != 0u)    mask |= kArmSha2;
    if ((caps & kHwcapSha3) != 0u)    mask |= kArmSha3;
    if ((caps & kHwcapAsimdDp) != 0u) mask |= kArmDotProd;
    if ((caps2 & kHwcap2I8mm) != 0u)  mask |= kArmI8mm;
    if ((caps2 & kHwcap2Sve2) != 0u)  mask |= kArmSve2;
    return mask;
}
} // namespace lynx_internal

#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__) || defined(__FreeBSD__) || defined(__OpenBSD__)) && !defined(__APPLE__)
#include <sys/auxv.h>
#if __has_include(<asm/hwcap.h>)
#include <asm/hwcap.h>
#endif

// Linux AArch64 UAPI. Older Android/Linux sysroots may omit individual names.
#ifndef AT_HWCAP
#define AT_HWCAP 16
#endif
#ifndef AT_HWCAP2
#define AT_HWCAP2 26
#endif
#ifndef HWCAP_ASIMD
#define HWCAP_ASIMD (1UL << 1)
#endif
#ifndef HWCAP_AES
#define HWCAP_AES (1UL << 3)
#endif
#ifndef HWCAP_PMULL
#define HWCAP_PMULL (1UL << 4)
#endif
#ifndef HWCAP_SHA1
#define HWCAP_SHA1 (1UL << 5)
#endif
#ifndef HWCAP_SHA2
#define HWCAP_SHA2 (1UL << 6)
#endif
#ifndef HWCAP_CRC32
#define HWCAP_CRC32 (1UL << 7)
#endif
#ifndef HWCAP_SHA3
#define HWCAP_SHA3 (1UL << 17)
#endif
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#ifndef HWCAP2_SVE2
#define HWCAP2_SVE2 (1UL << 1)
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1UL << 13)
#endif
#endif
