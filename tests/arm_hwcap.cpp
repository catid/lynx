// Linux/Android AArch64 static tests only. Intersect with actual hardware so
// a restricted test can never enable instructions the host cannot execute.
#include "core/arm_hwcap.hpp"
#include <cstdlib>

extern "C" unsigned long __real_getauxval(unsigned long type) noexcept;

extern "C" unsigned long __wrap_getauxval(unsigned long type) noexcept {
    const auto caps = __real_getauxval(type);
    if (type != AT_HWCAP && type != AT_HWCAP2) return caps;
    if (std::getenv("LYNX_TEST_BASE_NEON")) {
        return type == AT_HWCAP ? (caps & HWCAP_ASIMD) : 0UL;
    }
    if (std::getenv("LYNX_TEST_PI5")) {
        constexpr unsigned long pi5 = HWCAP_ASIMD | HWCAP_AES | HWCAP_PMULL | HWCAP_SHA2 | HWCAP_ASIMDDP;
        return type == AT_HWCAP ? (caps & pi5) : 0UL;
    }
    if (std::getenv("LYNX_TEST_ARM_PMULL")) {
        return type == AT_HWCAP ? (caps & ~static_cast<unsigned long>(HWCAP_SHA3)) : caps;
    }
    return caps;
}
