/*
 * kernels_neon.cpp — Isolated ARM64 NEON SIMD Kernel Leaf.
 */

#include "core/lynx_internal.hpp"

#include <arm_neon.h>

namespace lynx_internal {

LYNX_NOINLINE void xor_diff_neon(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
    for (; i + 16u <= bytes; i += 16u) {
        const uint8x16_t va = vld1q_u8(a + i);
        const uint8x16_t vb = vld1q_u8(b + i);
        vst1q_u8(dst + i, veorq_u8(va, vb));
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
    }
}

} // namespace lynx_internal
