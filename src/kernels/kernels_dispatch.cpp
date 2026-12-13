/*
 * kernels_dispatch.cpp — Strictly Baseline Runtime ISA Kernel Dispatcher.
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "core/lynx_internal.hpp"

namespace lynx_internal {

void xor_diff_dispatch(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    switch (detect_host_isa()) {
#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
        case LYNX_ISA_AVX512_GFNI:
            xor_diff_avx512_gfni(a, b, dst, bytes);
            return;
#endif
#if defined(LYNX_HAS_AVX512_KERNELS)
        case LYNX_ISA_AVX512:
            xor_diff_avx512(a, b, dst, bytes);
            return;
#endif
#if defined(LYNX_HAS_AVX2_GFNI_KERNELS)
        case LYNX_ISA_AVX2_GFNI:
            xor_diff_avx2_gfni(a, b, dst, bytes);
            return;
#endif
#if defined(LYNX_HAS_AVX2_KERNELS)
        case LYNX_ISA_AVX2:
            xor_diff_avx2(a, b, dst, bytes);
            return;
#endif
#if defined(LYNX_HAS_SSSE3_KERNELS)
        case LYNX_ISA_SSSE3:
            xor_diff_ssse3(a, b, dst, bytes);
            return;
#endif
#if defined(LYNX_HAS_NEON_KERNELS)
        case LYNX_ISA_NEON:
            xor_diff_neon(a, b, dst, bytes);
            return;
#endif
        default:
            xor_diff_scalar(a, b, dst, bytes);
            return;
    }
}

} // namespace lynx_internal
