/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_kernels.hpp — 7-ISA Fused Coupled-Pair & 2-Way Linear-Combination
 * Kernels for Clay Standard (100) and Clay SHARED16 (101).
 *
 * Pure declarations & POD types (no inline function bodies or templates in
 * headers so -O0 builds emit 0 .text COMDAT groups and 0 WEAK FUNC symbols).
 */

#ifndef LYNX_PROFILES_CLAY_KERNELS_HPP
#define LYNX_PROFILES_CLAY_KERNELS_HPP

#include "lynx/lynx.h"

#include <cstddef>
#include <cstdint>

namespace lynx_clay {

/*
 * Involutory Clay coupled-pair transform T_c over GF(2^8) (AES poly 0x11B):
 *   d     = a ^ b
 *   u     = c * d
 *   out_a = a ^ u
 *   out_b = b ^ u
 *
 * Aliasing contract (identical across all 7 ISAs):
 *   - Supports exact in-place (`out_a == a && out_b == b`) and exact swap
 *     (`out_a == b && out_b == a`) aliasing. Partial non-identical overlap
 *     between outputs and inputs is prohibited (undefined behavior).
 *   - `out_a` and `out_b` MUST be pairwise disjoint (unless `bytes == 0`).
 *   - Arbitrary unaligned pointers and arbitrary byte lengths (incl. 0) supported.
 */
using clay_couple_pair_fn = void (*)(
    uint8_t*       out_a,
    uint8_t*       out_b,
    const uint8_t* a,
    const uint8_t* b,
    uint8_t        c,
    std::size_t    bytes) noexcept;

/*
 * Single-sided Clay coupling primitive over GF(2^8) (AES poly 0x11B):
 *   out = a ^ c * (a ^ b) = (1 ^ c) * a ^ c * b
 *
 * Aliasing contract:
 *   - Exact same-pointer aliasing (`out == a` or `out == b`) is permitted;
 *     partial non-identical overlap between `out` and `a`/`b` is prohibited.
 *   - Arbitrary unaligned pointers and arbitrary byte lengths (incl. 0) supported.
 */
using clay_couple_one_fn = void (*)(
    uint8_t*       out,
    const uint8_t* a,
    const uint8_t* b,
    uint8_t        c,
    std::size_t    bytes) noexcept;

/*
 * Single-pass 2-input GF(2^8) linear combination (1.0x output write):
 *   out = c0 * src0 ^ c1 * src1
 *
 * Aliasing & sparse-zero contract:
 *   - Exact same-pointer aliasing (`out == src0` or `out == src1`) is permitted;
 *     partial non-identical overlap between `out` and `src0`/`src1` is prohibited.
 *   - If `c0 == 0`, `src0` is never dereferenced (may be nullptr).
 *   - If `c1 == 0`, `src1` is never dereferenced (may be nullptr).
 *   - Arbitrary unaligned pointers and arbitrary byte lengths (incl. 0) supported.
 */
using clay_lincomb2_fn = void (*)(
    uint8_t*       out,
    const uint8_t* src0,
    uint8_t        c0,
    const uint8_t* src1,
    uint8_t        c1,
    std::size_t    bytes) noexcept;

struct ClayKernelTable {
    LynxCpuIsa          isa;
    clay_couple_pair_fn couple_pair;
    clay_couple_one_fn  couple_one;
    clay_lincomb2_fn    lincomb2;
};

/* Strictly baseline runtime dispatcher (src/profiles/clay/clay_kernels_dispatch.cpp). */
const ClayKernelTable& active_clay_kernel_table() noexcept;
const ClayKernelTable* clay_kernel_table_for_isa(LynxCpuIsa isa) noexcept;

#define LYNX_DECLARE_CLAY_KERNELS(suffix)                                      \
    void clay_couple_pair_##suffix(                                            \
        uint8_t* out_a, uint8_t* out_b,                                        \
        const uint8_t* a, const uint8_t* b,                                    \
        uint8_t c, std::size_t bytes) noexcept;                                \
    void clay_couple_one_##suffix(                                             \
        uint8_t* out, const uint8_t* a, const uint8_t* b,                      \
        uint8_t c, std::size_t bytes) noexcept;                                \
    void clay_lincomb2_##suffix(                                               \
        uint8_t* out,                                                          \
        const uint8_t* src0, uint8_t c0,                                       \
        const uint8_t* src1, uint8_t c1,                                       \
        std::size_t bytes) noexcept

LYNX_DECLARE_CLAY_KERNELS(scalar);

#if defined(LYNX_HAS_SSSE3_KERNELS)
LYNX_DECLARE_CLAY_KERNELS(ssse3);
#endif

#if defined(LYNX_HAS_AVX2_KERNELS)
LYNX_DECLARE_CLAY_KERNELS(avx2);
#endif

#if defined(LYNX_HAS_AVX2_GFNI_KERNELS)
LYNX_DECLARE_CLAY_KERNELS(avx2_gfni);
#endif

#if defined(LYNX_HAS_AVX512_KERNELS)
LYNX_DECLARE_CLAY_KERNELS(avx512);
#endif

#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
LYNX_DECLARE_CLAY_KERNELS(avx512_gfni);
#endif

#if defined(LYNX_HAS_NEON_KERNELS)
LYNX_DECLARE_CLAY_KERNELS(neon);
#endif

#undef LYNX_DECLARE_CLAY_KERNELS

} // namespace lynx_clay

#endif /* LYNX_PROFILES_CLAY_KERNELS_HPP */
