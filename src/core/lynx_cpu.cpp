/*
 * lynx_cpu.cpp — Strict Baseline Runtime CPUID / XGETBV / Auxv ISA Detection.
 * Zero SIMD instructions, zero static constructors (.init_array), zero COMDATs.
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "core/lynx_internal.hpp"
#include "core/arm_hwcap.hpp"

#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(__APPLE__) && defined(__aarch64__)
#include <cerrno>
#include <sys/sysctl.h>
#endif

namespace lynx_internal {
namespace {

#if defined(__x86_64__) || defined(_M_X64)

struct CpuidRegs {
    uint32_t eax;
    uint32_t ebx;
    uint32_t ecx;
    uint32_t edx;
};

CpuidRegs cpuid_query(uint32_t leaf, uint32_t subleaf) noexcept {
    CpuidRegs r{0u, 0u, 0u, 0u};
#if defined(_MSC_VER)
    int info[4] = {0, 0, 0, 0};
    __cpuidex(info, static_cast<int>(leaf), static_cast<int>(subleaf));
    r.eax = static_cast<uint32_t>(info[0]);
    r.ebx = static_cast<uint32_t>(info[1]);
    r.ecx = static_cast<uint32_t>(info[2]);
    r.edx = static_cast<uint32_t>(info[3]);
#else
    __asm__ __volatile__(
        "cpuid"
        : "=a"(r.eax), "=b"(r.ebx), "=c"(r.ecx), "=d"(r.edx)
        : "a"(leaf), "c"(subleaf));
#endif
    return r;
}

uint64_t xgetbv0() noexcept {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    uint32_t lo = 0u;
    uint32_t hi = 0u;
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(lo), "=d"(hi) : "c"(0u));
    return (static_cast<uint64_t>(hi) << 32u) | static_cast<uint64_t>(lo);
#endif
}

uint32_t probe_x86_mask() noexcept {
    const CpuidRegs leaf0 = cpuid_query(0u, 0u);
    if (leaf0.eax < 1u) {
        return 1u << LYNX_ISA_SCALAR;
    }
    const CpuidRegs leaf1 = cpuid_query(1u, 0u);
    const bool has_osxsave = (leaf1.ecx & (1u << 27u)) != 0u;
    const bool has_avx     = (leaf1.ecx & (1u << 28u)) != 0u;
    uint64_t xcr0 = 0u;
    CpuidRegs leaf7{0u, 0u, 0u, 0u};
    if (leaf0.eax >= 7u) {
        leaf7 = cpuid_query(7u, 0u);
        if (has_osxsave && has_avx) {
            xcr0 = xgetbv0();
        }
    }
    const CpuidRegs ext0 = cpuid_query(0x80000000u, 0u);
    CpuidRegs ext1{0u, 0u, 0u, 0u};
    if (ext0.eax >= 0x80000001u) {
        ext1 = cpuid_query(0x80000001u, 0u);
    }
#if defined(_MSC_VER) && !defined(__clang__)
    constexpr bool kRequireMsvcArchBits = true;
#else
    constexpr bool kRequireMsvcArchBits = false;
#endif
    uint32_t mask = compute_x86_mask_from_cpuid(
        leaf0.eax,
        leaf1.ecx,
        xcr0,
        leaf7.ebx,
        leaf7.ecx,
        ext0.eax,
        ext1.ecx,
        kRequireMsvcArchBits);
#if defined(LYNX_HAS_X86_SHANI)
    if (compute_x86_shani_from_cpuid(leaf0.eax, leaf1.ecx, leaf7.ebx)) {
        mask |= (1u << 28u);
    }
#endif
    return mask;
}

#endif /* x86_64 */

// The whole immutable probe result is published in one atomic word. No other
// data is guarded by this cache, so relaxed access and duplicate probes are safe.
constexpr uint32_t kX86ShaNi   = 1u << 28;

uint32_t probe_host_isa_mask() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    return probe_x86_mask();
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(__linux__) || defined(__ANDROID__)
    const uint64_t caps  = static_cast<uint64_t>(getauxval(AT_HWCAP));
    const uint64_t caps2 = static_cast<uint64_t>(getauxval(AT_HWCAP2));
    return compute_arm64_mask_from_hwcaps(caps, caps2);
#elif (defined(__FreeBSD__) || defined(__OpenBSD__)) && defined(__aarch64__)
    unsigned long caps  = 0ul;
    unsigned long caps2 = 0ul;
    (void)elf_aux_info(AT_HWCAP, &caps, static_cast<int>(sizeof(caps)));
    (void)elf_aux_info(AT_HWCAP2, &caps2, static_cast<int>(sizeof(caps2)));
    return compute_arm64_mask_from_hwcaps(static_cast<uint64_t>(caps), static_cast<uint64_t>(caps2));
#elif defined(__APPLE__) && defined(__aarch64__)
    // Darwin arm64 guarantees AdvSIMD. Every Apple 64-bit ARM CPU also implements
    // ARMv8 Crypto (AES, PMULL, SHA-256), while their hw.optional.arm.FEAT_* sysctl
    // keys first appeared in iOS 15 / macOS 12 (returning ENOENT on iOS 13/14 and
    // macOS 11); only an explicit 0 disables those v8.0 crypto tiers.
    uint32_t mask = (1u << LYNX_ISA_SCALAR) | (1u << LYNX_ISA_NEON);
    const auto feature_v80_crypto = [](const char* key) noexcept {
        int value = 1;
        std::size_t size = sizeof(value);
        errno = 0;
        if (sysctlbyname(key, &value, &size, nullptr, 0) == 0) {
            return size == sizeof(value) && value == 1;
        }
        return errno == ENOENT;
    };
    const auto feature = [](const char* key, const char* legacy = nullptr) noexcept {
        int value = 0;
        std::size_t size = sizeof(value);
        if (sysctlbyname(key, &value, &size, nullptr, 0) != 0) {
            if (legacy == nullptr) return false;
            size = sizeof(value);
            if (sysctlbyname(legacy, &value, &size, nullptr, 0) != 0) return false;
        }
        return size == sizeof(value) && value == 1;
    };
    if (feature_v80_crypto("hw.optional.arm.FEAT_PMULL"))                  mask |= kArmPmull;
    if (feature_v80_crypto("hw.optional.arm.FEAT_AES"))                    mask |= kArmAes;
    if (feature_v80_crypto("hw.optional.arm.FEAT_SHA256"))                 mask |= kArmSha2;
    if (feature("hw.optional.arm.FEAT_SHA3", "hw.optional.armv8_2_sha3"))  mask |= kArmSha3;
    if (feature("hw.optional.arm.FEAT_DotProd", "hw.optional.armv8_2_dp")) mask |= kArmDotProd;
    if (feature("hw.optional.arm.FEAT_I8MM"))                              mask |= kArmI8mm;
    return mask;
#elif defined(_WIN32)
    /* Windows ARM64 guarantees AdvSIMD/NEON baseline; probe optional Crypto/DotProd/SHA3 extensions. */
    uint32_t mask = (1u << LYNX_ISA_SCALAR) | (1u << LYNX_ISA_NEON);
#if !defined(PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE)
#define PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE 30
#endif
#if !defined(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE)
#define PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE 43
#endif
#if !defined(PF_ARM_SHA3_INSTRUCTIONS_AVAILABLE)
#define PF_ARM_SHA3_INSTRUCTIONS_AVAILABLE 64
#endif
    if (IsProcessorFeaturePresent(PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE) != 0) {
        mask |= (kArmPmull | kArmAes | kArmSha2);
    }
    if (IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE) != 0) {
        mask |= kArmDotProd;
    }
    if (IsProcessorFeaturePresent(PF_ARM_SHA3_INSTRUCTIONS_AVAILABLE) != 0) {
        mask |= kArmSha3;
    }
    return mask;
#else
    return (1u << LYNX_ISA_SCALAR) | (1u << LYNX_ISA_NEON);
#endif
#elif defined(__wasm__)
    uint32_t mask = (1u << LYNX_ISA_SCALAR);
#if defined(LYNX_HAS_WASM_SIMD128_KERNELS)
    mask |= (1u << LYNX_ISA_WASM_SIMD128);
#endif
    return mask;
#else
    return (1u << LYNX_ISA_SCALAR);
#endif
}

#if defined(_MSC_VER)
volatile long g_cached_isa_mask = 0;

uint32_t host_isa_mask() noexcept {
    long m = InterlockedCompareExchange(&g_cached_isa_mask, 0, 0);
    if (m == 0) {
        m = static_cast<long>(probe_host_isa_mask());
        InterlockedExchange(&g_cached_isa_mask, m);
    }
    return static_cast<uint32_t>(m);
}
#else
uint32_t g_cached_isa_mask = 0u;

uint32_t host_isa_mask() noexcept {
    uint32_t m = __atomic_load_n(&g_cached_isa_mask, __ATOMIC_RELAXED);
    if (m == 0u) {
        m = probe_host_isa_mask();
        __atomic_store_n(&g_cached_isa_mask, m, __ATOMIC_RELAXED);
    }
    return m;
}
#endif

bool compiled_in(lynx_isa_t isa) noexcept {
    switch (isa) {
        case LYNX_ISA_SCALAR:
            return true;
        case LYNX_ISA_SSSE3:
#if defined(LYNX_HAS_SSSE3_KERNELS)
            return true;
#else
            return false;
#endif
        case LYNX_ISA_AVX2:
#if defined(LYNX_HAS_AVX2_KERNELS)
            return true;
#else
            return false;
#endif
        case LYNX_ISA_AVX2_GFNI:
#if defined(LYNX_HAS_AVX2_GFNI_KERNELS)
            return true;
#else
            return false;
#endif
        case LYNX_ISA_AVX512:
#if defined(LYNX_HAS_AVX512_KERNELS)
            return true;
#else
            return false;
#endif
        case LYNX_ISA_AVX512_GFNI:
#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
            return true;
#else
            return false;
#endif
        case LYNX_ISA_NEON:
#if defined(LYNX_HAS_NEON_KERNELS)
            return true;
#else
            return false;
#endif
#if defined(LYNX_HAS_WASM_SIMD128_KERNELS)
        case LYNX_ISA_WASM_SIMD128:
            return true;
#endif
        default:
            return false;
    }
}

} // namespace

uint32_t compute_x86_mask_from_cpuid(
    uint32_t leaf0_eax,
    uint32_t leaf1_ecx,
    uint64_t xcr0,
    uint32_t leaf7_ebx,
    uint32_t leaf7_ecx,
    uint32_t ext0_eax,
    uint32_t ext1_ecx,
    bool     require_msvc_arch_bits) noexcept {
    uint32_t mask = 1u << LYNX_ISA_SCALAR;
    if (leaf0_eax < 1u) {
        return mask;
    }

    const bool has_sse3    = (leaf1_ecx & (1u << 0u)) != 0u;
    const bool has_pclmul  = (leaf1_ecx & (1u << 1u)) != 0u;
    const bool has_ssse3   = (leaf1_ecx & (1u << 9u)) != 0u;
    const bool has_fma     = (leaf1_ecx & (1u << 12u)) != 0u;
    const bool has_sse41   = (leaf1_ecx & (1u << 19u)) != 0u;
    const bool has_sse42   = (leaf1_ecx & (1u << 20u)) != 0u;
    const bool has_movbe   = (leaf1_ecx & (1u << 22u)) != 0u;
    const bool has_popcnt  = (leaf1_ecx & (1u << 23u)) != 0u;
    const bool has_osxsave = (leaf1_ecx & (1u << 27u)) != 0u;
    const bool has_avx     = (leaf1_ecx & (1u << 28u)) != 0u;
    const bool has_f16c    = (leaf1_ecx & (1u << 29u)) != 0u;

    if (has_sse3 && has_ssse3) {
        mask |= (1u << LYNX_ISA_SSSE3);
    }
    if (!has_osxsave || !has_avx || leaf0_eax < 7u) {
        return mask;
    }

    const bool os_ymm = (xcr0 & 0x06u) == 0x06u;
    const bool os_zmm = (xcr0 & 0xE6u) == 0xE6u;
    if (!os_ymm) {
        return mask;
    }

    const bool has_bmi1       = (leaf7_ebx & (1u << 3u)) != 0u;
    const bool has_avx2       = (leaf7_ebx & (1u << 5u)) != 0u;
    const bool has_bmi2       = (leaf7_ebx & (1u << 8u)) != 0u;
    const bool has_avx512f    = (leaf7_ebx & (1u << 16u)) != 0u;
    const bool has_avx512dq   = (leaf7_ebx & (1u << 17u)) != 0u;
    const bool has_avx512cd   = (leaf7_ebx & (1u << 28u)) != 0u;
    const bool has_avx512bw   = (leaf7_ebx & (1u << 30u)) != 0u;
    const bool has_avx512vl   = (leaf7_ebx & (1u << 31u)) != 0u;
    const bool has_gfni       = (leaf7_ecx & (1u << 8u)) != 0u;
    const bool has_vpclmulqdq = (leaf7_ecx & (1u << 10u)) != 0u;
    const bool has_lzcnt      = (ext0_eax >= 0x80000001u) && ((ext1_ecx & (1u << 5u)) != 0u);

    /*
     * Compiler/runtime feature parity:
     *   - GCC / Clang / clang-cl (require_msvc_arch_bits == false):
     *     POPCNT, BMI1/2, LZCNT, MOVBE, AVX-512CD, CX16, RDRAND, AES, ADX,
     *     RDSEED, etc. are explicitly disabled via -march=x86-64 + -mno-*
     *     (passed via /clang:* on clang-cl) and verified by audit_isa.py.
     *     Plain AVX-512 disables PCLMUL (-mno-pclmul) and requires FMA+F16C
     *     (implied by LLVM FeatureAVX512F).
     *   - Native MSVC cl.exe (require_msvc_arch_bits == true):
     *     /arch:AVX2 enables FMA, F16C, BMI1, BMI2, LZCNT, POPCNT, MOVBE;
     *     /arch:AVX512 additionally enables AVX-512CD. All implied CPUID
     *     bits are gated 1-to-1 against Microsoft's /arch documentation.
     */
    bool avx2_ok = has_sse3 && has_ssse3 && has_sse41 && has_sse42 && has_avx2;
    if (require_msvc_arch_bits) {
        avx2_ok = avx2_ok && has_fma && has_f16c && has_movbe && has_popcnt &&
                  has_bmi1 && has_bmi2 && has_lzcnt;
    }

    if (avx2_ok) {
        mask |= (1u << LYNX_ISA_AVX2);
        if (has_gfni && has_pclmul) {
            mask |= (1u << LYNX_ISA_AVX2_GFNI);
        }
        bool avx512_ok = os_zmm && has_fma && has_f16c &&
                         has_avx512f && has_avx512bw && has_avx512vl && has_avx512dq;
        if (require_msvc_arch_bits) {
            avx512_ok = avx512_ok && has_avx512cd;
        }
        if (avx512_ok) {
            mask |= (1u << LYNX_ISA_AVX512);
            if (has_gfni && has_pclmul && has_vpclmulqdq) {
                mask |= (1u << LYNX_ISA_AVX512_GFNI);
            }
        }
    }
    return mask;
}

bool compute_x86_shani_from_cpuid(
    uint32_t leaf0_eax,
    uint32_t leaf1_ecx,
    uint32_t leaf7_ebx) noexcept {
    if (leaf0_eax < 7u) {
        return false;
    }
    const bool has_sse3  = (leaf1_ecx & (1u << 0u)) != 0u;
    const bool has_ssse3 = (leaf1_ecx & (1u << 9u)) != 0u;
    const bool has_sha   = (leaf7_ebx & (1u << 29u)) != 0u;
    return has_sse3 && has_ssse3 && has_sha;
}

uint32_t compute_arm64_mask_from_hwcaps(uint64_t hwcap, uint64_t hwcap2) noexcept {
    return arm_mask_from_hwcap(hwcap, hwcap2);
}

bool arm_has_pmull() noexcept   { return (host_isa_mask() & kArmPmull) != 0; }
bool arm_has_aes() noexcept     { return (host_isa_mask() & kArmAes) != 0; }
bool arm_has_dotprod() noexcept { return (host_isa_mask() & kArmDotProd) != 0; }
bool arm_has_i8mm() noexcept    { return (host_isa_mask() & kArmI8mm) != 0; }
bool arm_has_sha2() noexcept    { return (host_isa_mask() & kArmSha2) != 0; }
bool arm_has_sha3() noexcept    { return (host_isa_mask() & kArmSha3) != 0; }
bool x86_has_shani() noexcept   { return (host_isa_mask() & kX86ShaNi) != 0; }

bool isa_is_supported(lynx_isa_t isa) noexcept {
    if (isa < LYNX_ISA_SCALAR || isa > kLynxIsaLast) {
        return false;
    }
    if (!compiled_in(isa)) {
        return false;
    }
    return (host_isa_mask() & (1u << isa)) != 0u;
}

lynx_isa_t detect_host_isa() noexcept {
    static constexpr lynx_isa_t kPriority[] = {
        LYNX_ISA_AVX512_GFNI,
        LYNX_ISA_AVX512,
        LYNX_ISA_AVX2_GFNI,
        LYNX_ISA_AVX2,
        LYNX_ISA_SSSE3,
        LYNX_ISA_NEON,
#if defined(LYNX_HAS_WASM_SIMD128_KERNELS)
        LYNX_ISA_WASM_SIMD128,
#endif
        LYNX_ISA_SCALAR,
    };
    for (const lynx_isa_t isa : kPriority) {
        if (isa_is_supported(isa)) {
            return isa;
        }
    }
    return LYNX_ISA_SCALAR;
}

} // namespace lynx_internal

extern "C" {

LYNX_API lynx_isa_t LYNX_CALL lynx_detected_isa(void) {
    return lynx_internal::detect_host_isa();
}

} // extern "C"
