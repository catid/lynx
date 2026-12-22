/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_r6_kernels_dispatch.cpp — Strictly Baseline Runtime ISA Dispatcher for
 * Lynx r = 6 Exact-MDS Regenerating Kernels (0 SIMD, 0 .init_array, 0 COMDATs).
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "core/lynx_internal.hpp"
#include "profiles/clay_r6/clay_r6_kernels.hpp"

namespace lynx_clay_r6 {

#if defined(LYNX_HAS_ARM_SHA3)
namespace arm_sha3 {
extern const ClayR6KernelTable kTable;
decltype(clay_r6_asr_rs_encode_neon) clay_r6_asr_rs_encode_neon;
} // namespace arm_sha3
#endif

namespace {

#define LYNX_CLAY_R6_DEFINE_TABLE(ENUM_VAL, SUFFIX) \
    {                                               \
        ENUM_VAL,                                   \
        &clay_r6_xorsym_20mul_10to6_##SUFFIX,       \
        &clay_r6_xorsym_pair_10in_##SUFFIX,         \
        &clay_r6_matvec_3rows_##SUFFIX,             \
        &clay_r6_flat_e2_twist_add_##SUFFIX,        \
        &clay_r6_flat_e4_twist_add_##SUFFIX,        \
        &clay_r6_e2_lincomb_128_##SUFFIX,           \
        &clay_r6_e2_inv_z_peel_##SUFFIX,            \
        &clay_r6_e4_inv_u_peel_##SUFFIX,            \
        &clay_r6_shared16_couple_tz_##SUFFIX,       \
        &clay_r6_shared16_peel_mixed_tz_##SUFFIX,   \
        &clay_r6_shared16_peel_offdiag_tz_##SUFFIX, \
        &clay_r6_copy_stream_##SUFFIX     \
    }

constexpr ClayR6KernelTable kClayR6KernelTableScalar =
    LYNX_CLAY_R6_DEFINE_TABLE(LYNX_ISA_SCALAR, scalar);

#if defined(LYNX_HAS_SSSE3_KERNELS)
constexpr ClayR6KernelTable kClayR6KernelTableSsse3 =
    LYNX_CLAY_R6_DEFINE_TABLE(LYNX_ISA_SSSE3, ssse3);
#endif

#if defined(LYNX_HAS_AVX2_KERNELS)
constexpr ClayR6KernelTable kClayR6KernelTableAvx2 =
    LYNX_CLAY_R6_DEFINE_TABLE(LYNX_ISA_AVX2, avx2);
#endif

#if defined(LYNX_HAS_AVX2_GFNI_KERNELS)
constexpr ClayR6KernelTable kClayR6KernelTableAvx2Gfni =
    LYNX_CLAY_R6_DEFINE_TABLE(LYNX_ISA_AVX2_GFNI, avx2_gfni);
#endif

#if defined(LYNX_HAS_AVX512_KERNELS)
constexpr ClayR6KernelTable kClayR6KernelTableAvx512 =
    LYNX_CLAY_R6_DEFINE_TABLE(LYNX_ISA_AVX512, avx512);
#endif

#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
constexpr ClayR6KernelTable kClayR6KernelTableAvx512Gfni =
    LYNX_CLAY_R6_DEFINE_TABLE(LYNX_ISA_AVX512_GFNI, avx512_gfni);
#endif

#if defined(LYNX_HAS_NEON_KERNELS)
constexpr ClayR6KernelTable kClayR6KernelTableNeon =
    LYNX_CLAY_R6_DEFINE_TABLE(LYNX_ISA_NEON, neon);
#endif

#if defined(LYNX_HAS_WASM_SIMD128_KERNELS)
constexpr ClayR6KernelTable kClayR6KernelTableWasmSimd128 =
    LYNX_CLAY_R6_DEFINE_TABLE(LYNX_ISA_WASM_SIMD128, wasm_simd128);
#endif

#undef LYNX_CLAY_R6_DEFINE_TABLE

} // namespace

const ClayR6KernelTable* clay_r6_kernel_table_for_isa(lynx_isa_t isa) noexcept {
    if (isa == LYNX_ISA_AUTO) {
        isa = lynx_internal::detect_host_isa();
    }
    if (!lynx_internal::isa_is_supported(isa)) {
        return nullptr;
    }
    switch (isa) {
        case LYNX_ISA_SCALAR:
            return &kClayR6KernelTableScalar;
#if defined(LYNX_HAS_SSSE3_KERNELS)
        case LYNX_ISA_SSSE3:
            return &kClayR6KernelTableSsse3;
#endif
#if defined(LYNX_HAS_AVX2_KERNELS)
        case LYNX_ISA_AVX2:
            return &kClayR6KernelTableAvx2;
#endif
#if defined(LYNX_HAS_AVX2_GFNI_KERNELS)
        case LYNX_ISA_AVX2_GFNI:
            return &kClayR6KernelTableAvx2Gfni;
#endif
#if defined(LYNX_HAS_AVX512_KERNELS)
        case LYNX_ISA_AVX512:
            return &kClayR6KernelTableAvx512;
#endif
#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
        case LYNX_ISA_AVX512_GFNI:
            return &kClayR6KernelTableAvx512Gfni;
#endif
#if defined(LYNX_HAS_NEON_KERNELS)
        case LYNX_ISA_NEON:
#if defined(LYNX_HAS_ARM_SHA3)
            if (lynx_internal::arm_has_sha3()) return &arm_sha3::kTable;
#endif
            return &kClayR6KernelTableNeon;
#endif
#if defined(LYNX_HAS_WASM_SIMD128_KERNELS)
        case LYNX_ISA_WASM_SIMD128:
            return &kClayR6KernelTableWasmSimd128;
#endif
        default:
            return nullptr;
    }
}

const ClayR6KernelTable& active_clay_r6_kernel_table() noexcept {
    const ClayR6KernelTable* tbl = clay_r6_kernel_table_for_isa(lynx_internal::detect_host_isa());
    return (tbl != nullptr) ? *tbl : kClayR6KernelTableScalar;
}

ClayR6AsrRsEncodeFn clay_r6_asr_rs_for_isa(lynx_isa_t isa) noexcept {
    switch (isa) {
        case LYNX_ISA_SCALAR:
            return &clay_r6_asr_rs_encode_scalar;
#if defined(LYNX_HAS_AVX2_GFNI_KERNELS)
        case LYNX_ISA_AVX2_GFNI:
            return &clay_r6_asr_rs_encode_avx2_gfni;
#endif
#if defined(LYNX_HAS_AVX512_KERNELS)
        case LYNX_ISA_AVX512:
            return &clay_r6_asr_rs_encode_avx512;
#endif
#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
        case LYNX_ISA_AVX512_GFNI:
            return &clay_r6_asr_rs_encode_avx512_gfni;
#endif
#if defined(LYNX_HAS_NEON_KERNELS)
        case LYNX_ISA_NEON:
#if defined(LYNX_HAS_ARM_SHA3)
            if (lynx_internal::arm_has_sha3()) return &arm_sha3::clay_r6_asr_rs_encode_neon;
#endif
            return &clay_r6_asr_rs_encode_neon;
#endif
#if defined(LYNX_HAS_WASM_SIMD128_KERNELS)
        case LYNX_ISA_WASM_SIMD128:
            return &clay_r6_asr_rs_encode_wasm_simd128;
#endif
        default:
            return nullptr;
    }
}

} // namespace lynx_clay_r6
