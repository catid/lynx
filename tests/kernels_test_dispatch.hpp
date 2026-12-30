/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * kernels_test_dispatch.hpp — Test-only active_kernel_table() wrappers and
 * alias-enforcing matvec test helpers (moved out of production liblynx in
 * Round 3 LX-DEAD-03).
 */

#ifndef LYNX_TESTS_KERNELS_TEST_DISPATCH_HPP
#define LYNX_TESTS_KERNELS_TEST_DISPATCH_HPP

#include "core/lynx_internal.hpp"

#include <climits>
#include <cstddef>
#include <cstdint>

namespace lynx_internal {

inline void xor_dispatch(uint8_t* dst, const uint8_t* src, std::size_t bytes) noexcept {
    active_kernel_table().xor_acc(dst, src, bytes);
}

inline void gf8_mul_dispatch(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    active_kernel_table().gf8_mul(dst, src, coeff, bytes);
}

inline void gf8_muladd_dispatch(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept {
    active_kernel_table().gf8_muladd(dst, src, coeff, bytes);
}

inline void gf8_muladd_2way_dispatch(
    uint8_t*       dst,
    const uint8_t* src0,
    uint8_t        c0,
    const uint8_t* src1,
    uint8_t        c1,
    std::size_t    bytes) noexcept {
    active_kernel_table().gf8_muladd_2way(dst, src0, c0, src1, c1, bytes);
}

inline void gf8_muladd_4way_dispatch(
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

inline void gf8_matvec_dispatch(
    const uint8_t*        matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    active_kernel_table().gf8_matvec(matrix, rows, cols, inputs, outputs, bytes, accumulate);
}

inline void gf16_mul_dispatch(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    active_kernel_table().gf16_mul(dst, src, coeff, bytes);
}

inline void gf16_muladd_dispatch(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept {
    active_kernel_table().gf16_muladd(dst, src, coeff, bytes);
}

inline void gf16_matvec_dispatch(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    active_kernel_table().gf16_matvec(matrix, rows, cols, inputs, outputs, bytes, accumulate);
}

inline void xor_multi_region_dispatch(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    active_kernel_table().xor_multi_region(dst, srcs, src_count, bytes, accumulate);
}

inline void gf8_lincomb_dispatch(
    uint8_t*              dst,
    const uint8_t* const* srcs,
    const uint8_t*        coeffs,
    std::size_t           src_count,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    active_kernel_table().gf8_lincomb(dst, srcs, coeffs, src_count, bytes, accumulate);
}


inline void gf8_mul_add_batch_dispatch(
    const uint8_t*        matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    active_kernel_table().gf8_mul_add_batch(matrix, rows, cols, inputs, outputs, bytes, accumulate);
}

inline void gf16_mul_add_batch_dispatch(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept {
    active_kernel_table().gf16_mul_add_batch(matrix, rows, cols, inputs, outputs, bytes, accumulate);
}


inline void aos16_to_soa16_dispatch(
    const uint8_t*  src,
    uint8_t* const* dst_lanes,
    std::size_t     n_stripes) noexcept {
    active_kernel_table().aos16_to_soa16(src, dst_lanes, n_stripes);
}

inline void soa16_to_aos16_dispatch(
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

inline LynxResult gf8_matvec_checked(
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

inline LynxResult gf16_matvec_checked(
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

#endif /* LYNX_TESTS_KERNELS_TEST_DISPATCH_HPP */
