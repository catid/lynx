/*
 * kernels_dispatch.cpp — Strictly Baseline Runtime ISA Kernel Dispatcher &
 * Compile-Time Constant GF(2^8) (0x11D) Split-Nibble & GFNI Tables (.rodata, 0 .init_array).
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "core/lynx_internal.hpp"

namespace lynx_internal {

#if defined(LYNX_HAS_ARM_SHA3)
namespace arm_sha3 {
extern const KernelTable kTable;
LrcFused16Fn gf16_lrc_fused_encode_neon;
LrcRow16Fn gf16_row1_ws_neon;
decltype(e16_coupled_pair_inv_shift_aos_neon) e16_coupled_pair_inv_shift_aos_neon;
} // namespace arm_sha3
#endif

#if defined(LYNX_HAS_ARM_PMULL)
namespace arm_pmull {
extern const KernelTable kTable;
LrcFused16Fn gf16_lrc_fused_encode_neon;
LrcRow16Fn gf16_row1_ws_neon;
decltype(e16_coupled_pair_inv_shift_aos_neon) e16_coupled_pair_inv_shift_aos_neon;
} // namespace arm_pmull
#endif

namespace {

consteval uint8_t dispatch_gf8_mul_const(uint8_t a, uint8_t b) noexcept {
    uint8_t res = 0u;
    uint8_t aa  = a;
    uint8_t bb  = b;
    for (unsigned bit = 0u; bit < 8u; ++bit) {
        if ((bb & 1u) != 0u) {
            res = static_cast<uint8_t>(res ^ aa);
        }
        const bool hi = (aa & 0x80u) != 0u;
        aa = static_cast<uint8_t>(aa << 1u);
        if (hi) {
            aa = static_cast<uint8_t>(aa ^ 0x1Du); /* Primitive RS poly 0x11D */
        }
        bb = static_cast<uint8_t>(bb >> 1u);
    }
    return res;
}

consteval uint64_t dispatch_make_mul_mat_11d(uint8_t c) noexcept {
    uint8_t cols[8] = {};
    for (unsigned b = 0u; b < 8u; ++b) {
        cols[b] = dispatch_gf8_mul_const(c, static_cast<uint8_t>(1u << b));
    }
    uint64_t mat = 0u;
    for (unsigned out_bit = 0u; out_bit < 8u; ++out_bit) {
        uint64_t row = 0u;
        for (unsigned in_bit = 0u; in_bit < 8u; ++in_bit) {
            if (((cols[in_bit] >> out_bit) & 1u) != 0u) {
                row |= (UINT64_C(1) << in_bit);
            }
        }
        mat |= row << (8u * (7u - out_bit));
    }
    return mat;
}

consteval Gf8NibbleTables dispatch_build_gf8_tables() noexcept {
    Gf8NibbleTables tbl{};
    for (unsigned c = 0u; c < 256u; ++c) {
        const uint8_t cb = static_cast<uint8_t>(c);
        tbl.x20[c]         = dispatch_gf8_mul_const(0x20u, cb);
        tbl.mul_mat_11d[c] = dispatch_make_mul_mat_11d(cb);
        for (unsigned n = 0u; n < 16u; ++n) {
            tbl.lo[c][n] = dispatch_gf8_mul_const(cb, static_cast<uint8_t>(n));
            tbl.hi[c][n] = dispatch_gf8_mul_const(cb, static_cast<uint8_t>(n << 4u));
        }
    }
    return tbl;
}

constexpr KernelTable kKernelTableScalar = {
    LYNX_ISA_SCALAR,
    &xor_scalar,
    &xor_diff_scalar,
    &gf8_mul_scalar,
    &gf8_muladd_scalar,
    &gf8_muladd_2way_scalar,
    &gf8_muladd_4way_scalar,
    &gf8_matvec_scalar,
    &gf16_mul_scalar,
    &gf16_muladd_scalar,
    &gf16_matvec_scalar,
    &xor_multi_region_scalar,
    &gf8_lincomb_scalar,
    &gf8_mul_add_batch_scalar,
    &gf16_mul_add_batch_scalar,
    &aos16_to_soa16_scalar,
    &soa16_to_aos16_scalar,
    nullptr,
    &e16_mul_gamma_aos_scalar,
    &e16_mul_gamma_inv_aos_scalar,
    &e16_mul_z_inv_aos_scalar,
    &gf8_lrc_fused_encode_scalar,
    &e16_xor_mul_gamma_pow_aos_scalar,
    &t16_wire_reciprocal_scalar,
};

#if defined(LYNX_HAS_SSSE3_KERNELS)
constexpr KernelTable kKernelTableSsse3 = {
    LYNX_ISA_SSSE3,
    &xor_ssse3,
    &xor_diff_ssse3,
    &gf8_mul_ssse3,
    &gf8_muladd_ssse3,
    &gf8_muladd_2way_ssse3,
    &gf8_muladd_4way_ssse3,
    &gf8_matvec_ssse3,
    &gf16_mul_ssse3,
    &gf16_muladd_ssse3,
    &gf16_matvec_ssse3,
    &xor_multi_region_ssse3,
    &gf8_lincomb_ssse3,
    &gf8_mul_add_batch_ssse3,
    &gf16_mul_add_batch_ssse3,
    &aos16_to_soa16_ssse3,
    &soa16_to_aos16_ssse3,
    &t16_cauchy145_ssse3,
    &e16_mul_gamma_aos_ssse3,
    &e16_mul_gamma_inv_aos_ssse3,
    &e16_mul_z_inv_aos_ssse3,
    &gf8_lrc_fused_encode_ssse3,
    &e16_xor_mul_gamma_pow_aos_ssse3,
    &t16_wire_reciprocal_ssse3,
};
#endif

#if defined(LYNX_HAS_AVX2_KERNELS)
constexpr KernelTable kKernelTableAvx2 = {
    LYNX_ISA_AVX2,
    &xor_avx2,
    &xor_diff_avx2,
    &gf8_mul_avx2,
    &gf8_muladd_avx2,
    &gf8_muladd_2way_avx2,
    &gf8_muladd_4way_avx2,
    &gf8_matvec_avx2,
    &gf16_mul_avx2,
    &gf16_muladd_avx2,
    &gf16_matvec_avx2,
    &xor_multi_region_avx2,
    &gf8_lincomb_avx2,
    &gf8_mul_add_batch_avx2,
    &gf16_mul_add_batch_avx2,
    &aos16_to_soa16_avx2,
    &soa16_to_aos16_avx2,
    &t16_cauchy145_avx2,
    &e16_mul_gamma_aos_avx2,
    &e16_mul_gamma_inv_aos_avx2,
    &e16_mul_z_inv_aos_avx2,
    &gf8_lrc_fused_encode_avx2,
    &e16_xor_mul_gamma_pow_aos_avx2,
    &t16_wire_reciprocal_avx2,
};
#endif

#if defined(LYNX_HAS_AVX2_GFNI_KERNELS)
constexpr KernelTable kKernelTableAvx2Gfni = {
    LYNX_ISA_AVX2_GFNI,
    &xor_avx2_gfni,
    &xor_diff_avx2_gfni,
    &gf8_mul_avx2_gfni,
    &gf8_muladd_avx2_gfni,
    &gf8_muladd_2way_avx2_gfni,
    &gf8_muladd_4way_avx2_gfni,
    &gf8_matvec_avx2_gfni,
    &gf16_mul_avx2_gfni,
    &gf16_muladd_avx2_gfni,
    &gf16_matvec_avx2_gfni,
    &xor_multi_region_avx2_gfni,
    &gf8_lincomb_avx2_gfni,
    &gf8_mul_add_batch_avx2_gfni,
    &gf16_mul_add_batch_avx2_gfni,
    &aos16_to_soa16_avx2_gfni,
    &soa16_to_aos16_avx2_gfni,
    &t16_cauchy145_avx2_gfni,
    &e16_mul_gamma_aos_avx2_gfni,
    &e16_mul_gamma_inv_aos_avx2_gfni,
    &e16_mul_z_inv_aos_avx2_gfni,
    &gf8_lrc_fused_encode_avx2_gfni,
    &e16_xor_mul_gamma_pow_aos_avx2_gfni,
    &t16_wire_reciprocal_avx2_gfni,
};
#endif

#if defined(LYNX_HAS_AVX512_KERNELS)
constexpr KernelTable kKernelTableAvx512 = {
    LYNX_ISA_AVX512,
    &xor_avx512,
    &xor_diff_avx512,
    &gf8_mul_avx512,
    &gf8_muladd_avx512,
    &gf8_muladd_2way_avx512,
    &gf8_muladd_4way_avx512,
    &gf8_matvec_avx512,
    &gf16_mul_avx512,
    &gf16_muladd_avx512,
    &gf16_matvec_avx512,
    &xor_multi_region_avx512,
    &gf8_lincomb_avx512,
    &gf8_mul_add_batch_avx512,
    &gf16_mul_add_batch_avx512,
    &aos16_to_soa16_avx512,
    &soa16_to_aos16_avx512,
    &t16_cauchy145_avx512,
    &e16_mul_gamma_aos_avx512,
    &e16_mul_gamma_inv_aos_avx512,
    &e16_mul_z_inv_aos_avx512,
    &gf8_lrc_fused_encode_avx512,
    &e16_xor_mul_gamma_pow_aos_avx512,
    &t16_wire_reciprocal_avx512,
};
#endif

#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
constexpr KernelTable kKernelTableAvx512Gfni = {
    LYNX_ISA_AVX512_GFNI,
    &xor_avx512_gfni,
    &xor_diff_avx512_gfni,
    &gf8_mul_avx512_gfni,
    &gf8_muladd_avx512_gfni,
    &gf8_muladd_2way_avx512_gfni,
    &gf8_muladd_4way_avx512_gfni,
    &gf8_matvec_avx512_gfni,
    &gf16_mul_avx512_gfni,
    &gf16_muladd_avx512_gfni,
    &gf16_matvec_avx512_gfni,
    &xor_multi_region_avx512_gfni,
    &gf8_lincomb_avx512_gfni,
    &gf8_mul_add_batch_avx512_gfni,
    &gf16_mul_add_batch_avx512_gfni,
    &aos16_to_soa16_avx512_gfni,
    &soa16_to_aos16_avx512_gfni,
    &t16_cauchy145_avx512_gfni,
    &e16_mul_gamma_aos_avx512_gfni,
    &e16_mul_gamma_inv_aos_avx512_gfni,
    &e16_mul_z_inv_aos_avx512_gfni,
    &gf8_lrc_fused_encode_avx512_gfni,
    &e16_xor_mul_gamma_pow_aos_avx512_gfni,
    &t16_wire_reciprocal_avx512_gfni,
};
#endif

#if defined(LYNX_HAS_NEON_KERNELS)
constexpr KernelTable kKernelTableNeon = {
    LYNX_ISA_NEON,
    &xor_neon,
    &xor_diff_neon,
    &gf8_mul_neon,
    &gf8_muladd_neon,
    &gf8_muladd_2way_neon,
    &gf8_muladd_4way_neon,
    &gf8_matvec_neon,
    &gf16_mul_neon,
    &gf16_muladd_neon,
    &gf16_matvec_neon,
    &xor_multi_region_neon,
    &gf8_lincomb_neon,
    &gf8_mul_add_batch_neon,
    &gf16_mul_add_batch_neon,
    &aos16_to_soa16_neon,
    &soa16_to_aos16_neon,
    &t16_cauchy145_neon,
    &e16_mul_gamma_aos_neon,
    &e16_mul_gamma_inv_aos_neon,
    &e16_mul_z_inv_aos_neon,
    &gf8_lrc_fused_encode_neon,
    &e16_xor_mul_gamma_pow_aos_neon,
    &t16_wire_reciprocal_neon,
};
#endif

#if defined(LYNX_HAS_WASM_SIMD128_KERNELS)
constexpr KernelTable kKernelTableWasmSimd128 = {
    LYNX_ISA_WASM_SIMD128,
    &xor_wasm_simd128,
    &xor_diff_wasm_simd128,
    &gf8_mul_wasm_simd128,
    &gf8_muladd_wasm_simd128,
    &gf8_muladd_2way_wasm_simd128,
    &gf8_muladd_4way_wasm_simd128,
    &gf8_matvec_wasm_simd128,
    &gf16_mul_wasm_simd128,
    &gf16_muladd_wasm_simd128,
    &gf16_matvec_wasm_simd128,
    &xor_multi_region_wasm_simd128,
    &gf8_lincomb_wasm_simd128,
    &gf8_mul_add_batch_wasm_simd128,
    &gf16_mul_add_batch_wasm_simd128,
    &aos16_to_soa16_wasm_simd128,
    &soa16_to_aos16_wasm_simd128,
    &t16_cauchy145_wasm_simd128,
    &e16_mul_gamma_aos_wasm_simd128,
    &e16_mul_gamma_inv_aos_wasm_simd128,
    &e16_mul_z_inv_aos_wasm_simd128,
    &gf8_lrc_fused_encode_wasm_simd128,
    &e16_xor_mul_gamma_pow_aos_wasm_simd128,
    &t16_wire_reciprocal_wasm_simd128,
};
#endif

} // namespace

constinit const Gf8NibbleTables kGf8Tables = dispatch_build_gf8_tables();
static_assert(dispatch_make_mul_mat_11d(0x01u) == 0x0102040810204080ULL, "GFNI 0x11D identity matrix");
static_assert(dispatch_make_mul_mat_11d(0x02u) == 0x8001828488102040ULL, "GFNI 0x11D x*2 matrix");

const KernelTable* kernel_table_for_isa(lynx_isa_t isa) noexcept {
    if (isa == LYNX_ISA_AUTO) {
        isa = detect_host_isa();
    }
    if (!isa_is_supported(isa)) {
        return nullptr;
    }
    switch (isa) {
        case LYNX_ISA_SCALAR:
            return &kKernelTableScalar;
#if defined(LYNX_HAS_SSSE3_KERNELS)
        case LYNX_ISA_SSSE3:
            return &kKernelTableSsse3;
#endif
#if defined(LYNX_HAS_AVX2_KERNELS)
        case LYNX_ISA_AVX2:
            return &kKernelTableAvx2;
#endif
#if defined(LYNX_HAS_AVX2_GFNI_KERNELS)
        case LYNX_ISA_AVX2_GFNI:
            return &kKernelTableAvx2Gfni;
#endif
#if defined(LYNX_HAS_AVX512_KERNELS)
        case LYNX_ISA_AVX512:
            return &kKernelTableAvx512;
#endif
#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
        case LYNX_ISA_AVX512_GFNI:
            return &kKernelTableAvx512Gfni;
#endif
#if defined(LYNX_HAS_NEON_KERNELS)
        case LYNX_ISA_NEON:
#if defined(LYNX_HAS_ARM_SHA3)
            if (lynx_internal::arm_has_sha3()) return &arm_sha3::kTable;
#endif
#if defined(LYNX_HAS_ARM_PMULL)
            if (lynx_internal::arm_has_pmull()) return &arm_pmull::kTable;
#endif
            return &kKernelTableNeon;
#endif
#if defined(LYNX_HAS_WASM_SIMD128_KERNELS)
        case LYNX_ISA_WASM_SIMD128:
            return &kKernelTableWasmSimd128;
#endif
        default:
            return nullptr;
    }
}

const KernelTable& active_kernel_table() noexcept {
    const KernelTable* tbl = kernel_table_for_isa(detect_host_isa());
    return (tbl != nullptr) ? *tbl : kKernelTableScalar;
}

void e16_coupled_pair_inv_shift_dispatch(
    lynx_isa_t     isa,
    const uint8_t* a_src,
    const uint8_t* b_src,
    const uint8_t* dx_src,
    const uint8_t* dy_src,
    uint8_t*       out_x,
    uint8_t*       out_y,
    std::size_t    bytes) noexcept {
    switch (isa) {
#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
        case LYNX_ISA_AVX512_GFNI:
            e16_coupled_pair_inv_shift_aos_avx512_gfni(a_src, b_src, dx_src, dy_src, out_x, out_y, bytes);
            return;
#endif
#if defined(LYNX_HAS_AVX512_KERNELS)
        case LYNX_ISA_AVX512:
            e16_coupled_pair_inv_shift_aos_avx512(a_src, b_src, dx_src, dy_src, out_x, out_y, bytes);
            return;
#endif
#if defined(LYNX_HAS_AVX2_GFNI_KERNELS)
        case LYNX_ISA_AVX2_GFNI:
            e16_coupled_pair_inv_shift_aos_avx2_gfni(a_src, b_src, dx_src, dy_src, out_x, out_y, bytes);
            return;
#endif
#if defined(LYNX_HAS_AVX2_KERNELS)
        case LYNX_ISA_AVX2:
            e16_coupled_pair_inv_shift_aos_avx2(a_src, b_src, dx_src, dy_src, out_x, out_y, bytes);
            return;
#endif
#if defined(LYNX_HAS_SSSE3_KERNELS)
        case LYNX_ISA_SSSE3:
            e16_coupled_pair_inv_shift_aos_ssse3(a_src, b_src, dx_src, dy_src, out_x, out_y, bytes);
            return;
#endif
#if defined(LYNX_HAS_NEON_KERNELS)
        case LYNX_ISA_NEON:
#if defined(LYNX_HAS_ARM_SHA3)
            if (lynx_internal::arm_has_sha3()) {
                arm_sha3::e16_coupled_pair_inv_shift_aos_neon(a_src, b_src, dx_src, dy_src, out_x, out_y, bytes);
                return;
            }
#endif
#if defined(LYNX_HAS_ARM_PMULL)
            if (lynx_internal::arm_has_pmull()) {
                arm_pmull::e16_coupled_pair_inv_shift_aos_neon(a_src, b_src, dx_src, dy_src, out_x, out_y, bytes);
                return;
            }
#endif
            e16_coupled_pair_inv_shift_aos_neon(a_src, b_src, dx_src, dy_src, out_x, out_y, bytes);
            return;
#endif
#if defined(LYNX_HAS_WASM_SIMD128_KERNELS)
        case LYNX_ISA_WASM_SIMD128:
            e16_coupled_pair_inv_shift_aos_wasm_simd128(a_src, b_src, dx_src, dy_src, out_x, out_y, bytes);
            return;
#endif
        default:
            e16_coupled_pair_inv_shift_aos_scalar(a_src, b_src, dx_src, dy_src, out_x, out_y, bytes);
            return;
    }
}

bool gf16_lrc_fused_encode_fast(
    lynx_isa_t            isa,
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           num_groups,
    const uint32_t*       group_sizes,
    const uint8_t* const* data_in,
    uint8_t* const*       local_out,
    uint8_t* const*       global_out,
    std::size_t           bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept {
    if (rows < 3u || rows > 4u || num_groups == 0u || num_groups > 64u) return false;
    LrcFused16Fn* fn = nullptr;
#if defined(LYNX_HAS_AVX512_KERNELS)
    if (isa == LYNX_ISA_AVX512 && bytes % 128u == 0u) fn = gf16_lrc_fused_encode_avx512;
#endif
#if defined(LYNX_HAS_AVX2_GFNI_KERNELS)
    if (isa == LYNX_ISA_AVX2_GFNI && bytes % 64u == 0u) {
        std::size_t cols = 0u;
        for (std::size_t g = 0u; g < num_groups; ++g) cols += group_sizes[g];
        if (cols <= 16u) fn = gf16_lrc_fused_encode_avx2_gfni;
    }
#endif
#if defined(LYNX_HAS_NEON_KERNELS)
    if (isa == LYNX_ISA_NEON && bytes % 32u == 0u) {
        fn = gf16_lrc_fused_encode_neon;
#if defined(LYNX_HAS_ARM_PMULL)
        if (arm_has_pmull()) fn = arm_pmull::gf16_lrc_fused_encode_neon;
#endif
#if defined(LYNX_HAS_ARM_SHA3)
        if (arm_has_sha3()) fn = arm_sha3::gf16_lrc_fused_encode_neon;
#endif
    }
#endif
#if defined(LYNX_HAS_WASM_SIMD128_KERNELS)
    if (isa == LYNX_ISA_WASM_SIMD128 && bytes % 32u == 0u) {
        fn = gf16_lrc_fused_encode_wasm_simd128;
    }
#endif
    if (fn) {
        if (isa != LYNX_ISA_AVX2_GFNI) {
            std::size_t cols = 0u;
            for (std::size_t g = 0u; g < num_groups; ++g) cols += group_sizes[g];
            if (!ws || cols > 64u || ws_bytes < 96u * rows * cols) return false;
        }
        fn(matrix, rows, num_groups, group_sizes, data_in, local_out, global_out, bytes, ws);
        return true;
    }
#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
    if (isa == LYNX_ISA_AVX512_GFNI) {
        gf16_lrc_fused_encode_avx512_gfni(
            matrix, rows, num_groups, group_sizes, data_in, local_out, global_out, bytes, ws, ws_bytes);
        return true;
    }
#else
    (void)ws_bytes;
#endif
    return false;
}

bool gf16_row1_ws_fast(
    lynx_isa_t            isa,
    const uint16_t*       row,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t*              out_row,
    std::size_t           bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept {
#if defined(LYNX_HAS_AVX512_GFNI_KERNELS) || defined(LYNX_HAS_AVX512_KERNELS) || \
    defined(LYNX_HAS_AVX2_KERNELS) || defined(LYNX_HAS_AVX2_GFNI_KERNELS) || \
    defined(LYNX_HAS_NEON_KERNELS) || defined(LYNX_HAS_WASM_SIMD128_KERNELS)
    constexpr std::size_t kNeedBytes = 1792u + 8256u; /* 10,048 B (1,792 B prefix + 8,256 B L1d-pinned accumulators) */
    if (ws == nullptr || bytes <= 8192u || ws_bytes < kNeedBytes) {
        return false;
    }
    const std::uintptr_t u = reinterpret_cast<std::uintptr_t>(ws);
    const std::uintptr_t a = (u + 63u) & ~std::uintptr_t(63u);
    const std::size_t pad  = static_cast<std::size_t>(a - u);
    if (pad >= ws_bytes || (ws_bytes - pad) < kNeedBytes) {
        return false;
    }
    const std::uintptr_t o = reinterpret_cast<std::uintptr_t>(out_row);
    uint8_t* const ws64 = reinterpret_cast<uint8_t*>(a + 1792u);
#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
    if (isa == LYNX_ISA_AVX512_GFNI) {
        constexpr std::size_t kWideBytes = 1792u + 16512u; /* 18,304 B (16 KiB strip) */
        const bool wide_ok = ((ws_bytes - pad) >= kWideBytes) && !(o < a + kWideBytes && a < o + bytes);
        if (!wide_ok && (o < a + kNeedBytes && a < o + bytes)) {
            return false;
        }
        gf16_row1_ws_avx512_gfni(row, cols, inputs, out_row, bytes, ws64, wide_ok);
        return true;
    }
#endif
    if (o < a + kNeedBytes && a < o + bytes) {
        return false;
    }
#if defined(LYNX_HAS_AVX512_KERNELS)
    if (isa == LYNX_ISA_AVX512 && bytes > 16384u) {
        gf16_row1_ws_avx512(row, cols, inputs, out_row, bytes, ws64);
        return true;
    }
#endif
#if defined(LYNX_HAS_AVX2_GFNI_KERNELS) || defined(LYNX_HAS_NEON_KERNELS) || defined(LYNX_HAS_WASM_SIMD128_KERNELS)
    auto all_dense_gf16 = [&]() noexcept -> bool {
        if (row == nullptr || cols == 0u) {
            return false;
        }
        for (std::size_t c = 0u; c < cols; ++c) {
            if ((row[c] >> 8u) == 0u) {
                return false;
            }
        }
        return true;
    };
#endif
#if defined(LYNX_HAS_AVX2_GFNI_KERNELS)
    if (isa == LYNX_ISA_AVX2_GFNI && cols >= 4u && cols % 2u == 0u && bytes % 64u == 0u &&
        all_dense_gf16()) {
        if (ws_bytes - pad < 18304u || (o < a + 18304u && a < o + bytes)) return false;
        gf16_row1_ws_avx2_gfni(row, cols, inputs, out_row, bytes, ws64);
        return true;
    }
#endif
#if defined(LYNX_HAS_NEON_KERNELS)
    if (isa == LYNX_ISA_NEON && cols <= 64u && bytes % 128u == 0u && all_dense_gf16()) {
        auto fn = gf16_row1_ws_neon;
#if defined(LYNX_HAS_ARM_PMULL)
        if (arm_has_pmull()) fn = arm_pmull::gf16_row1_ws_neon;
#endif
#if defined(LYNX_HAS_ARM_SHA3)
        if (arm_has_sha3()) fn = arm_sha3::gf16_row1_ws_neon;
#endif
        fn(row, cols, inputs, out_row, bytes, ws64);
        return true;
    }
#endif
#if defined(LYNX_HAS_WASM_SIMD128_KERNELS)
    if (isa == LYNX_ISA_WASM_SIMD128 && cols <= 64u && bytes % 128u == 0u && all_dense_gf16()) {
        gf16_row1_ws_wasm_simd128(row, cols, inputs, out_row, bytes, ws64);
        return true;
    }
#endif
#if defined(LYNX_HAS_AVX2_KERNELS)
    if (isa == LYNX_ISA_AVX2 && bytes > 65536u) {
        gf16_row1_ws_avx2(row, cols, inputs, out_row, bytes, ws64);
        return true;
    }
#endif
#endif
    (void)isa; (void)row; (void)cols; (void)inputs; (void)out_row; (void)bytes; (void)ws; (void)ws_bytes;
    return false;
}

void xor_dispatch(uint8_t* dst, const uint8_t* src, std::size_t bytes) noexcept {
    active_kernel_table().xor_acc(dst, src, bytes);
}

void xor_diff_dispatch(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept {
    active_kernel_table().xor_diff(a, b, dst, bytes);
}

void gf8_mul_dispatch(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    active_kernel_table().gf8_mul(dst, src, coeff, bytes);
}

void gf8_muladd_dispatch(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    active_kernel_table().gf8_muladd(dst, src, coeff, bytes);
}

void gf8_muladd_2way_dispatch(
    uint8_t*       dst,
    const uint8_t* src0,
    uint8_t        c0,
    const uint8_t* src1,
    uint8_t        c1,
    std::size_t    bytes) noexcept {
    active_kernel_table().gf8_muladd_2way(dst, src0, c0, src1, c1, bytes);
}

void gf8_muladd_4way_dispatch(
    uint8_t*       dst,
    const uint8_t* src0,
    uint8_t        c0,
    const uint8_t* src1,
    uint8_t        c1,
    const uint8_t* src2,
    uint8_t        c2,
    const uint8_t* src3,
    uint8_t        c3,
    std::size_t    bytes) noexcept {
    active_kernel_table().gf8_muladd_4way(dst, src0, c0, src1, c1, src2, c2, src3, c3, bytes);
}

void gf8_matvec_dispatch(
    const uint8_t*        matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    active_kernel_table().gf8_matvec(matrix, rows, cols, inputs, outputs, bytes, accumulate);
}

void gf16_mul_dispatch(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    active_kernel_table().gf16_mul(dst, src, coeff, bytes);
}

void gf16_muladd_dispatch(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    active_kernel_table().gf16_muladd(dst, src, coeff, bytes);
}

void gf16_matvec_dispatch(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    active_kernel_table().gf16_matvec(matrix, rows, cols, inputs, outputs, bytes, accumulate);
}

void xor_multi_region_dispatch(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    active_kernel_table().xor_multi_region(dst, srcs, src_count, bytes, accumulate);
}

void gf8_lincomb_dispatch(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint8_t*        coeffs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    active_kernel_table().gf8_lincomb(dst, srcs, coeffs, src_count, bytes, accumulate);
}


void gf8_mul_add_batch_dispatch(
    const uint8_t*        matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    active_kernel_table().gf8_mul_add_batch(matrix, rows, cols, inputs, outputs, bytes, accumulate);
}

void gf16_mul_add_batch_dispatch(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    active_kernel_table().gf16_mul_add_batch(matrix, rows, cols, inputs, outputs, bytes, accumulate);
}


void aos16_to_soa16_dispatch(
    const uint8_t*  src,
    uint8_t* const* dst_lanes,
    std::size_t     n_stripes) noexcept {
    active_kernel_table().aos16_to_soa16(src, dst_lanes, n_stripes);
}

void soa16_to_aos16_dispatch(
    const uint8_t* const* src_lanes,
    uint8_t*              dst,
    std::size_t           n_stripes) noexcept {
    active_kernel_table().soa16_to_aos16(src_lanes, dst, n_stripes);
}

namespace {

inline bool matvec_span_valid(const void* ptr, std::size_t len, std::uintptr_t* lo, std::uintptr_t* hi) noexcept {
    if (len == 0u) {
        *lo = 0u;
        *hi = 0u;
        return true;
    }
    if (ptr == nullptr) {
        return false;
    }
    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(ptr);
    if (base > UINTPTR_MAX - len) {
        return false;
    }
    *lo = base;
    *hi = base + len;
    return true;
}

inline bool matvec_spans_overlap(
    std::uintptr_t a_lo, std::uintptr_t a_hi,
    std::uintptr_t b_lo, std::uintptr_t b_hi) noexcept {
    if (a_lo == a_hi || b_lo == b_hi) {
        return false;
    }
    return a_lo < b_hi && b_lo < a_hi;
}

inline bool gf8_col_is_nonzero(const uint8_t* matrix, std::size_t rows, std::size_t cols, std::size_t c) noexcept {
    for (std::size_t r = 0u; r < rows; ++r) {
        if (matrix[r * cols + c] != 0u) {
            return true;
        }
    }
    return false;
}

inline bool gf16_col_is_nonzero(const uint16_t* matrix, std::size_t rows, std::size_t cols, std::size_t c) noexcept {
    for (std::size_t r = 0u; r < rows; ++r) {
        if (matrix[r * cols + c] != 0u) {
            return true;
        }
    }
    return false;
}

} // namespace

LynxResult gf8_matvec_checked(
    const KernelTable*    kt,
    const uint8_t*        matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    if (rows == 0u || bytes == 0u) {
        return LYNX_SUCCESS;
    }
    if (outputs == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (cols > 0u && (matrix == nullptr || inputs == nullptr)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (cols > 0u && rows > SIZE_MAX / cols) {
        return LYNX_OVERFLOW;
    }
    const std::size_t entries = rows * cols;
    if (entries > SIZE_MAX / sizeof(*matrix) ||
        cols > SIZE_MAX / sizeof(*inputs) ||
        rows > SIZE_MAX / sizeof(*outputs)) {
        return LYNX_OVERFLOW;
    }

    const KernelTable* const table_ptr = (kt != nullptr) ? kt : &active_kernel_table();
    std::uintptr_t kt_lo = 0u, kt_hi = 0u;
    std::uintptr_t mat_lo = 0u, mat_hi = 0u;
    std::uintptr_t in_arr_lo = 0u, in_arr_hi = 0u;
    std::uintptr_t out_arr_lo = 0u, out_arr_hi = 0u;
    if (!matvec_span_valid(table_ptr, sizeof(KernelTable), &kt_lo, &kt_hi) ||
        !matvec_span_valid(matrix, entries * sizeof(*matrix), &mat_lo, &mat_hi) ||
        !matvec_span_valid(inputs, cols * sizeof(*inputs), &in_arr_lo, &in_arr_hi) ||
        !matvec_span_valid(outputs, rows * sizeof(*outputs), &out_arr_lo, &out_arr_hi)) {
        return LYNX_OVERFLOW;
    }
    if (table_ptr->gf8_matvec == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }

    for (std::size_t r = 0u; r < rows; ++r) {
        if (outputs[r] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        std::uintptr_t r_lo = 0u, r_hi = 0u;
        if (!matvec_span_valid(outputs[r], bytes, &r_lo, &r_hi)) {
            return LYNX_OVERFLOW;
        }
        if (matvec_spans_overlap(r_lo, r_hi, kt_lo, kt_hi) ||
            matvec_spans_overlap(r_lo, r_hi, mat_lo, mat_hi) ||
            matvec_spans_overlap(r_lo, r_hi, in_arr_lo, in_arr_hi) ||
            matvec_spans_overlap(r_lo, r_hi, out_arr_lo, out_arr_hi)) {
            return LYNX_OVERLAP;
        }
        for (std::size_t r2 = r + 1u; r2 < rows; ++r2) {
            if (outputs[r2] == nullptr) {
                return LYNX_INVALID_ARGUMENT;
            }
            std::uintptr_t r2_lo = 0u, r2_hi = 0u;
            if (!matvec_span_valid(outputs[r2], bytes, &r2_lo, &r2_hi)) {
                return LYNX_OVERFLOW;
            }
            if (matvec_spans_overlap(r_lo, r_hi, r2_lo, r2_hi)) {
                return LYNX_OVERLAP;
            }
        }
    }

    for (std::size_t c = 0u; c < cols; ++c) {
        if (!gf8_col_is_nonzero(matrix, rows, cols, c)) {
            continue; /* Sparse zero columns are never dereferenced. */
        }
        if (inputs[c] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        std::uintptr_t c_lo = 0u, c_hi = 0u;
        if (!matvec_span_valid(inputs[c], bytes, &c_lo, &c_hi)) {
            return LYNX_OVERFLOW;
        }
        for (std::size_t r = 0u; r < rows; ++r) {
            std::uintptr_t r_lo = 0u, r_hi = 0u;
            (void)matvec_span_valid(outputs[r], bytes, &r_lo, &r_hi);
            if (matvec_spans_overlap(r_lo, r_hi, c_lo, c_hi)) {
                return LYNX_OVERLAP;
            }
        }
    }

    table_ptr->gf8_matvec(matrix, rows, cols, inputs, outputs, bytes, accumulate);
    return LYNX_SUCCESS;
}

LynxResult gf16_matvec_checked(
    const KernelTable*    kt,
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    if (rows == 0u || bytes == 0u) {
        return LYNX_SUCCESS;
    }
    if (outputs == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (cols > 0u && (matrix == nullptr || inputs == nullptr)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (cols > 0u && rows > SIZE_MAX / cols) {
        return LYNX_OVERFLOW;
    }
    const std::size_t entries = rows * cols;
    if (entries > SIZE_MAX / sizeof(*matrix) ||
        cols > SIZE_MAX / sizeof(*inputs) ||
        rows > SIZE_MAX / sizeof(*outputs)) {
        return LYNX_OVERFLOW;
    }

    const KernelTable* const table_ptr = (kt != nullptr) ? kt : &active_kernel_table();
    std::uintptr_t kt_lo = 0u, kt_hi = 0u;
    std::uintptr_t mat_lo = 0u, mat_hi = 0u;
    std::uintptr_t in_arr_lo = 0u, in_arr_hi = 0u;
    std::uintptr_t out_arr_lo = 0u, out_arr_hi = 0u;
    if (!matvec_span_valid(table_ptr, sizeof(KernelTable), &kt_lo, &kt_hi) ||
        !matvec_span_valid(matrix, entries * sizeof(*matrix), &mat_lo, &mat_hi) ||
        !matvec_span_valid(inputs, cols * sizeof(*inputs), &in_arr_lo, &in_arr_hi) ||
        !matvec_span_valid(outputs, rows * sizeof(*outputs), &out_arr_lo, &out_arr_hi)) {
        return LYNX_OVERFLOW;
    }
    if (table_ptr->gf16_matvec == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }

    /* Validate disjointness over full supplied `bytes` (incl. `bytes == 1`). */
    for (std::size_t r = 0u; r < rows; ++r) {
        if (outputs[r] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        std::uintptr_t r_lo = 0u, r_hi = 0u;
        if (!matvec_span_valid(outputs[r], bytes, &r_lo, &r_hi)) {
            return LYNX_OVERFLOW;
        }
        if (matvec_spans_overlap(r_lo, r_hi, kt_lo, kt_hi) ||
            matvec_spans_overlap(r_lo, r_hi, mat_lo, mat_hi) ||
            matvec_spans_overlap(r_lo, r_hi, in_arr_lo, in_arr_hi) ||
            matvec_spans_overlap(r_lo, r_hi, out_arr_lo, out_arr_hi)) {
            return LYNX_OVERLAP;
        }
        for (std::size_t r2 = r + 1u; r2 < rows; ++r2) {
            if (outputs[r2] == nullptr) {
                return LYNX_INVALID_ARGUMENT;
            }
            std::uintptr_t r2_lo = 0u, r2_hi = 0u;
            if (!matvec_span_valid(outputs[r2], bytes, &r2_lo, &r2_hi)) {
                return LYNX_OVERFLOW;
            }
            if (matvec_spans_overlap(r_lo, r_hi, r2_lo, r2_hi)) {
                return LYNX_OVERLAP;
            }
        }
    }

    for (std::size_t c = 0u; c < cols; ++c) {
        if (!gf16_col_is_nonzero(matrix, rows, cols, c)) {
            continue; /* Sparse zero columns are never dereferenced. */
        }
        if (inputs[c] == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        std::uintptr_t c_lo = 0u, c_hi = 0u;
        if (!matvec_span_valid(inputs[c], bytes, &c_lo, &c_hi)) {
            return LYNX_OVERFLOW;
        }
        for (std::size_t r = 0u; r < rows; ++r) {
            std::uintptr_t r_lo = 0u, r_hi = 0u;
            (void)matvec_span_valid(outputs[r], bytes, &r_lo, &r_hi);
            if (matvec_spans_overlap(r_lo, r_hi, c_lo, c_hi)) {
                return LYNX_OVERLAP;
            }
        }
    }

    const std::size_t n = bytes & ~std::size_t(1u);
    if (n == 0u) {
        return LYNX_SUCCESS;
    }

    table_ptr->gf16_matvec(matrix, rows, cols, inputs, outputs, bytes, accumulate);
    return LYNX_SUCCESS;
}

} // namespace lynx_internal
