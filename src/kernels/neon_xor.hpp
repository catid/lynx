#pragma once

#include <arm_neon.h>

#if defined(__GNUC__) && !defined(__clang__)
#define LYNX_NEON_ALWAYS_INLINE __attribute__((always_inline))
#else
#define LYNX_NEON_ALWAYS_INLINE
#endif

namespace {
inline uint8x16_t neon_xor3(uint8x16_t x, uint8x16_t y, uint8x16_t z) noexcept {
#if defined(LYNX_ARM_SHA3_LEAF)
    return veor3q_u8(x, y, z);
#else
    return veorq_u8(x, veorq_u8(y, z));
#endif
}
} // namespace
