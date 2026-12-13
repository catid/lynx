/*
 * kernels_ssse3.cpp — Isolated x86-64 SSSE3 SIMD Kernel Leaf.
 */

#include "core/lynx_internal.hpp"

#include <tmmintrin.h>

namespace lynx_internal {

LYNX_NOINLINE void xor_diff_ssse3(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
    for (; i + 16u <= bytes; i += 16u) {
        const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_xor_si128(va, vb));
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
    }
}

} // namespace lynx_internal
