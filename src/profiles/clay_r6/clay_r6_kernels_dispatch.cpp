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

namespace {

constexpr ClayR6KernelTable kClayR6KernelTableScalar = {
    LYNX_ISA_SCALAR,
    &clay_r6_xorsym_20mul_10to6_scalar,
    &clay_r6_xorsym_pair_10in_scalar,
    &clay_r6_matvec_3rows_scalar,
    &clay_r6_flat_e2_twist_add_scalar,
    &clay_r6_flat_e4_twist_add_scalar,
    &clay_r6_e2_lincomb_128_scalar,
    &clay_r6_e4_inv_u_peel_scalar,
    &clay_r6_shared16_couple_tz_scalar,
    &clay_r6_shared16_peel_mixed_tz_scalar,
};

#if defined(LYNX_HAS_SSSE3_KERNELS)
constexpr ClayR6KernelTable kClayR6KernelTableSsse3 = {
    LYNX_ISA_SSSE3,
    &clay_r6_xorsym_20mul_10to6_ssse3,
    &clay_r6_xorsym_pair_10in_ssse3,
    &clay_r6_matvec_3rows_ssse3,
    &clay_r6_flat_e2_twist_add_ssse3,
    &clay_r6_flat_e4_twist_add_ssse3,
    &clay_r6_e2_lincomb_128_ssse3,
    &clay_r6_e4_inv_u_peel_ssse3,
    &clay_r6_shared16_couple_tz_ssse3,
    &clay_r6_shared16_peel_mixed_tz_ssse3,
};
#endif

#if defined(LYNX_HAS_AVX2_KERNELS)
constexpr ClayR6KernelTable kClayR6KernelTableAvx2 = {
    LYNX_ISA_AVX2,
    &clay_r6_xorsym_20mul_10to6_avx2,
    &clay_r6_xorsym_pair_10in_avx2,
    &clay_r6_matvec_3rows_avx2,
    &clay_r6_flat_e2_twist_add_avx2,
    &clay_r6_flat_e4_twist_add_avx2,
    &clay_r6_e2_lincomb_128_avx2,
    &clay_r6_e4_inv_u_peel_avx2,
    &clay_r6_shared16_couple_tz_avx2,
    &clay_r6_shared16_peel_mixed_tz_avx2,
};
#endif

#if defined(LYNX_HAS_AVX2_GFNI_KERNELS)
constexpr ClayR6KernelTable kClayR6KernelTableAvx2Gfni = {
    LYNX_ISA_AVX2_GFNI,
    &clay_r6_xorsym_20mul_10to6_avx2_gfni,
    &clay_r6_xorsym_pair_10in_avx2_gfni,
    &clay_r6_matvec_3rows_avx2_gfni,
    &clay_r6_flat_e2_twist_add_avx2_gfni,
    &clay_r6_flat_e4_twist_add_avx2_gfni,
    &clay_r6_e2_lincomb_128_avx2_gfni,
    &clay_r6_e4_inv_u_peel_avx2_gfni,
    &clay_r6_shared16_couple_tz_avx2_gfni,
    &clay_r6_shared16_peel_mixed_tz_avx2_gfni,
};
#endif

#if defined(LYNX_HAS_AVX512_KERNELS)
constexpr ClayR6KernelTable kClayR6KernelTableAvx512 = {
    LYNX_ISA_AVX512,
    &clay_r6_xorsym_20mul_10to6_avx512,
    &clay_r6_xorsym_pair_10in_avx512,
    &clay_r6_matvec_3rows_avx512,
    &clay_r6_flat_e2_twist_add_avx512,
    &clay_r6_flat_e4_twist_add_avx512,
    &clay_r6_e2_lincomb_128_avx512,
    &clay_r6_e4_inv_u_peel_avx512,
    &clay_r6_shared16_couple_tz_avx512,
    &clay_r6_shared16_peel_mixed_tz_avx512,
};
#endif

#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
constexpr ClayR6KernelTable kClayR6KernelTableAvx512Gfni = {
    LYNX_ISA_AVX512_GFNI,
    &clay_r6_xorsym_20mul_10to6_avx512_gfni,
    &clay_r6_xorsym_pair_10in_avx512_gfni,
    &clay_r6_matvec_3rows_avx512_gfni,
    &clay_r6_flat_e2_twist_add_avx512_gfni,
    &clay_r6_flat_e4_twist_add_avx512_gfni,
    &clay_r6_e2_lincomb_128_avx512_gfni,
    &clay_r6_e4_inv_u_peel_avx512_gfni,
    &clay_r6_shared16_couple_tz_avx512_gfni,
    &clay_r6_shared16_peel_mixed_tz_avx512_gfni,
};
#endif

#if defined(LYNX_HAS_NEON_KERNELS)
constexpr ClayR6KernelTable kClayR6KernelTableNeon = {
    LYNX_ISA_NEON,
    &clay_r6_xorsym_20mul_10to6_neon,
    &clay_r6_xorsym_pair_10in_neon,
    &clay_r6_matvec_3rows_neon,
    &clay_r6_flat_e2_twist_add_neon,
    &clay_r6_flat_e4_twist_add_neon,
    &clay_r6_e2_lincomb_128_neon,
    &clay_r6_e4_inv_u_peel_neon,
    &clay_r6_shared16_couple_tz_neon,
    &clay_r6_shared16_peel_mixed_tz_neon,
};
#endif

} // namespace

const ClayR6KernelTable* clay_r6_kernel_table_for_isa(LynxCpuIsa isa) noexcept {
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
            return &kClayR6KernelTableNeon;
#endif
        default:
            return nullptr;
    }
}

const ClayR6KernelTable& active_clay_r6_kernel_table() noexcept {
    const ClayR6KernelTable* tbl = clay_r6_kernel_table_for_isa(lynx_internal::detect_host_isa());
    return (tbl != nullptr) ? *tbl : kClayR6KernelTableScalar;
}

} // namespace lynx_clay_r6
