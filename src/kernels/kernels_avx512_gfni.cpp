/*
 * kernels_avx512_gfni.cpp — Isolated x86-64 AVX-512+GFNI SIMD Kernel Leaf.
 */

#include "core/lynx_internal.hpp"

#include <immintrin.h>

namespace lynx_internal {

LYNX_NOINLINE void xor_diff_avx512_gfni(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    std::size_t i = 0u;
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i va = _mm512_loadu_si512(a + i);
        const __m512i vb = _mm512_loadu_si512(b + i);
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(va, vb));
    }
    for (; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>(a[i] ^ b[i]);
    }
}

} // namespace lynx_internal
