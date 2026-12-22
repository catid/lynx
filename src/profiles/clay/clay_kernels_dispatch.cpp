/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_kernels_dispatch.cpp — Strictly Baseline Runtime ISA Dispatcher for
 * Clay Coupled-Pair & 2-Way Linear-Combination Kernels (0 SIMD, 0 .init_array).
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "core/lynx_internal.hpp"
#include "profiles/clay/clay_kernels.hpp"

namespace lynx_clay {

#if defined(LYNX_HAS_ARM_SHA3)
namespace arm_sha3 {
extern const ClayKernelTable kTable;
} // namespace arm_sha3
#endif

namespace {

constexpr ClayKernelTable kClayKernelTableScalar = {
    LYNX_ISA_SCALAR,
    &clay_couple_pair_scalar,
    &clay_couple_one_scalar,
    &clay_lincomb2_scalar,
    &clay_encode_group_q4_scalar,
    &clay_uncouple_parity_q4_scalar,
    &clay_uncouple_pair_q4_scalar,
    &clay_encode_fused_pair_q4_scalar,
    &clay_couple_matvec_r4_batch_scalar,
    &clay_sparse_matvec_4row_batch_scalar,
};

#if defined(LYNX_HAS_SSSE3_KERNELS)
constexpr ClayKernelTable kClayKernelTableSsse3 = {
    LYNX_ISA_SSSE3,
    &clay_couple_pair_ssse3,
    &clay_couple_one_ssse3,
    &clay_lincomb2_ssse3,
    &clay_encode_group_q4_ssse3,
    &clay_uncouple_parity_q4_ssse3,
    &clay_uncouple_pair_q4_ssse3,
    &clay_encode_fused_pair_q4_ssse3,
    &clay_couple_matvec_r4_batch_ssse3,
    &clay_sparse_matvec_4row_batch_ssse3,
};
#endif

#if defined(LYNX_HAS_AVX2_KERNELS)
constexpr ClayKernelTable kClayKernelTableAvx2 = {
    LYNX_ISA_AVX2,
    &clay_couple_pair_avx2,
    &clay_couple_one_avx2,
    &clay_lincomb2_avx2,
    &clay_encode_group_q4_avx2,
    &clay_uncouple_parity_q4_avx2,
    &clay_uncouple_pair_q4_avx2,
    &clay_encode_fused_pair_q4_avx2,
    &clay_couple_matvec_r4_batch_avx2,
    &clay_sparse_matvec_4row_batch_avx2,
};
#endif

#if defined(LYNX_HAS_AVX2_GFNI_KERNELS)
constexpr ClayKernelTable kClayKernelTableAvx2Gfni = {
    LYNX_ISA_AVX2_GFNI,
    &clay_couple_pair_avx2_gfni,
    &clay_couple_one_avx2_gfni,
    &clay_lincomb2_avx2_gfni,
    &clay_encode_group_q4_avx2_gfni,
    &clay_uncouple_parity_q4_avx2_gfni,
    &clay_uncouple_pair_q4_avx2_gfni,
    &clay_encode_fused_pair_q4_avx2_gfni,
    &clay_couple_matvec_r4_batch_avx2_gfni,
    &clay_sparse_matvec_4row_batch_avx2_gfni,
};
#endif

#if defined(LYNX_HAS_AVX512_KERNELS)
constexpr ClayKernelTable kClayKernelTableAvx512 = {
    LYNX_ISA_AVX512,
    &clay_couple_pair_avx512,
    &clay_couple_one_avx512,
    &clay_lincomb2_avx512,
    &clay_encode_group_q4_avx512,
    &clay_uncouple_parity_q4_avx512,
    &clay_uncouple_pair_q4_avx512,
    &clay_encode_fused_pair_q4_avx512,
    &clay_couple_matvec_r4_batch_avx512,
    &clay_sparse_matvec_4row_batch_avx512,
};
#endif

#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
constexpr ClayKernelTable kClayKernelTableAvx512Gfni = {
    LYNX_ISA_AVX512_GFNI,
    &clay_couple_pair_avx512_gfni,
    &clay_couple_one_avx512_gfni,
    &clay_lincomb2_avx512_gfni,
    &clay_encode_group_q4_avx512_gfni,
    &clay_uncouple_parity_q4_avx512_gfni,
    &clay_uncouple_pair_q4_avx512_gfni,
    &clay_encode_fused_pair_q4_avx512_gfni,
    &clay_couple_matvec_r4_batch_avx512_gfni,
    &clay_sparse_matvec_4row_batch_avx512_gfni,
};
#endif

#if defined(LYNX_HAS_NEON_KERNELS)
constexpr ClayKernelTable kClayKernelTableNeon = {
    LYNX_ISA_NEON,
    &clay_couple_pair_neon,
    &clay_couple_one_neon,
    &clay_lincomb2_neon,
    &clay_encode_group_q4_neon,
    &clay_uncouple_parity_q4_neon,
    &clay_uncouple_pair_q4_neon,
    &clay_encode_fused_pair_q4_neon,
    &clay_couple_matvec_r4_batch_neon,
    &clay_sparse_matvec_4row_batch_neon,
};
#endif

#if defined(LYNX_HAS_WASM_SIMD128_KERNELS)
constexpr ClayKernelTable kClayKernelTableWasmSimd128 = {
    LYNX_ISA_WASM_SIMD128,
    &clay_couple_pair_wasm_simd128,
    &clay_couple_one_wasm_simd128,
    &clay_lincomb2_wasm_simd128,
    &clay_encode_group_q4_wasm_simd128,
    &clay_uncouple_parity_q4_wasm_simd128,
    &clay_uncouple_pair_q4_wasm_simd128,
    &clay_encode_fused_pair_q4_wasm_simd128,
    &clay_couple_matvec_r4_batch_wasm_simd128,
    &clay_sparse_matvec_4row_batch_wasm_simd128,
};
#endif

} // namespace

const ClayKernelTable* clay_kernel_table_for_isa(lynx_isa_t isa) noexcept {
    if (isa == LYNX_ISA_AUTO) {
        isa = lynx_internal::detect_host_isa();
    }
    if (!lynx_internal::isa_is_supported(isa)) {
        return nullptr;
    }
    switch (isa) {
        case LYNX_ISA_SCALAR:
            return &kClayKernelTableScalar;
#if defined(LYNX_HAS_SSSE3_KERNELS)
        case LYNX_ISA_SSSE3:
            return &kClayKernelTableSsse3;
#endif
#if defined(LYNX_HAS_AVX2_KERNELS)
        case LYNX_ISA_AVX2:
            return &kClayKernelTableAvx2;
#endif
#if defined(LYNX_HAS_AVX2_GFNI_KERNELS)
        case LYNX_ISA_AVX2_GFNI:
            return &kClayKernelTableAvx2Gfni;
#endif
#if defined(LYNX_HAS_AVX512_KERNELS)
        case LYNX_ISA_AVX512:
            return &kClayKernelTableAvx512;
#endif
#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
        case LYNX_ISA_AVX512_GFNI:
            return &kClayKernelTableAvx512Gfni;
#endif
#if defined(LYNX_HAS_NEON_KERNELS)
        case LYNX_ISA_NEON:
#if defined(LYNX_HAS_ARM_SHA3)
            if (lynx_internal::arm_has_sha3()) return &arm_sha3::kTable;
#endif
            return &kClayKernelTableNeon;
#endif
#if defined(LYNX_HAS_WASM_SIMD128_KERNELS)
        case LYNX_ISA_WASM_SIMD128:
            return &kClayKernelTableWasmSimd128;
#endif
        default:
            return nullptr;
    }
}

const ClayKernelTable& active_clay_kernel_table() noexcept {
    const ClayKernelTable* tbl = clay_kernel_table_for_isa(lynx_internal::detect_host_isa());
    return (tbl != nullptr) ? *tbl : kClayKernelTableScalar;
}

} // namespace lynx_clay
