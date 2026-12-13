/*
 * kernels_scalar.cpp — Strictly Non-Vectorized Portable Scalar Kernel Leaf.
 * Compiled with -fno-tree-vectorize / -fno-vectorize (-mno-mmx -mno-sse -mno-sse2
 * on x86-64; -mgeneral-regs-only on ARM64) so it emits 0 SIMD instructions.
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "core/lynx_internal.hpp"

#include <cstring>

namespace lynx_internal {

LYNX_NOINLINE void xor_diff_scalar(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (; i + 8u <= bytes; i += 8u) {
        uint64_t va = 0u;
        uint64_t vb = 0u;
        std::memcpy(&va, a + i, 8u);
        std::memcpy(&vb, b + i, 8u);
        const uint64_t vc = va ^ vb;
        std::memcpy(dst + i, &vc, 8u);
    }
#if defined(_MSC_VER) && !defined(__clang__)
#pragma loop(no_vector)
#endif
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
    }
}

} // namespace lynx_internal
