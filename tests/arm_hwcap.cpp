// Linked into Linux AArch64 tests only. Never advertise a missing capability.
#include <asm/hwcap.h>
#include <sys/auxv.h>
#include <cstdlib>

extern "C" unsigned long __real_getauxval(unsigned long type) noexcept;

extern "C" unsigned long __wrap_getauxval(unsigned long type) noexcept {
    auto caps = __real_getauxval(type);
    if (type == AT_HWCAP && std::getenv("LYNX_TEST_BASE_NEON")) {
#ifdef HWCAP_SHA2
        caps &= ~static_cast<unsigned long>(HWCAP_SHA2);
#endif
#ifdef HWCAP_SHA3
        caps &= ~static_cast<unsigned long>(HWCAP_SHA3);
#endif
    }
    return caps;
}
