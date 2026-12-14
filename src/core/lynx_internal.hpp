/*
 * lynx_internal.hpp — Internal baseline, 7-ISA kernel & engine interfaces for Lynx.
 *
 * Strictly zero inline function definitions or templates in this header so every
 * library TU emits 0 .text COMDAT groups and 0 WEAK/UNIQUE FUNC symbols even at -O0.
 */

#ifndef LYNX_INTERNAL_HPP
#define LYNX_INTERNAL_HPP

#include "lynx/lynx.h"

#include <cstddef>
#include <cstdint>

#if defined(_MSC_VER)
#define LYNX_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define LYNX_NOINLINE __attribute__((noinline))
#else
#define LYNX_NOINLINE
#endif

/* Strict compile-time guard preventing SIMD flag leakage into baseline TUs. */
#if defined(LYNX_ENFORCE_BASELINE_TU)
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#if defined(__SSE3__) || defined(__SSSE3__) || defined(__SSE4_1__) ||          \
    defined(__SSE4_2__) || defined(__AVX__) || defined(__AVX2__) ||            \
    defined(__AVX512F__) || defined(__AVX512BW__) || defined(__AVX512VL__) ||  \
    defined(__AVX512DQ__) || defined(__AVX512VBMI__) || defined(__GFNI__) ||   \
    defined(__PCLMUL__) || defined(__VPCLMULQDQ__) || defined(__BMI__) ||      \
    defined(__BMI2__) || defined(__LZCNT__) || defined(__POPCNT__) ||          \
    defined(__FMA__) || defined(__F16C__) || defined(__AES__) ||               \
    defined(__VAES__) || defined(__SHA__)
#error "Lynx baseline translation unit compiled with forbidden non-baseline x86 ISA flag!"
#endif
#endif
#endif

namespace lynx_internal {

/* Runtime CPU ISA detection & host capability check (src/core/lynx_cpu.cpp). */
LynxCpuIsa detect_host_isa() noexcept;
bool       isa_is_supported(LynxCpuIsa isa) noexcept;
uint32_t   compute_x86_mask_from_cpuid(
    uint32_t leaf0_eax,
    uint32_t leaf1_ecx,
    uint64_t xcr0,
    uint32_t leaf7_ebx,
    uint32_t leaf7_ecx,
    uint32_t ext0_eax,
    uint32_t ext1_ecx,
    bool     require_msvc_arch_bits) noexcept;

/* Canonical FIPS 180-4 SHA-256 & wire packing/discovery (src/wire/lynx_wire.cpp). */
void sha256_bytes(const void* data, std::size_t len, uint8_t out[LYNX_HASH_BYTES]) noexcept;

LynxResult wire_pack_checked(
    const lynx_wire_header_t* hdr,
    lynx_wire_descriptor_t*   out_wire) noexcept;

LynxResult wire_unpack_checked(
    const lynx_wire_descriptor_t* wire,
    lynx_wire_header_t*           out_hdr) noexcept;

LynxResult inspect_wire_to_config(
    const lynx_wire_descriptor_t* wire,
    lynx_config_t*                out_cfg) noexcept;

LynxResult describe_config_or_wire(
    const lynx_config_t*          cfg,
    const lynx_wire_descriptor_t* wire,
    LynxCpuIsa                    isa,
    lynx_info_t*                  out_info) noexcept;

LynxResult recommend_profile_impl(
    const lynx_config_t*   requested,
    const lynx_workload_t* workload,
    lynx_config_t*         out_cfg) noexcept;

/* ========================================================================== */
/* Compile-Time Constant GF(2^8) (0x11B) Nibble & Tower Tables (.rodata)      */
/* ========================================================================== */

struct Gf8NibbleTables {
    alignas(64) uint8_t lo[256][16]; /* lo[c][n] = gf8_mul(c, n)       */
    alignas(64) uint8_t hi[256][16]; /* hi[c][n] = gf8_mul(c, n << 4)  */
    alignas(64) uint8_t x20[256];    /* x20[c]   = gf8_mul(0x20, c)    */
};

extern const Gf8NibbleTables kGf8Tables;

/* ========================================================================== */
/* 7-ISA Linear-Algebra Kernel Table & Function Pointer Signatures            */
/*                                                                            */
/* Field definitions:                                                         */
/*   - GF(2^8):  AES polynomial 0x11B (x^8 + x^4 + x^3 + x + 1).              */
/*   - GF(2^16): Artin-Schreier tower GF(2^8)[u] / (u^2 + u + 0x20), stored   */
/*               as packed little-endian 2-byte symbols [lo, hi] = lo + hi*u. */
/*               For GF(2^16) routines, `bytes` is the buffer byte length     */
/*               (processing `bytes & ~size_t(1)` bytes = `bytes / 2` elems;  */
/*               any trailing odd byte is neither read nor written).          */
/*                                                                            */
/* Aliasing & sparse-column preconditions (identical across all 7 ISAs):      */
/*   - xor_acc, xor_diff, gf8_mul, gf8_muladd, gf8_muladd_2way,               */
/*     gf8_muladd_4way, gf16_mul, gf16_muladd: exact same-pointer aliasing    */
/*     (dst == src_k) is permitted; partial non-identical overlap is UB.      */
/*   - gf8_matvec, gf16_matvec: all outputs[0..rows) MUST be pairwise         */
/*     disjoint, disjoint from all referenced inputs[0..cols), AND disjoint   */
/*     from live metadata storage (selected KernelTable, matrix, inputs,      */
/*     outputs). For gf16_matvec, disjointness applies across the full        */
/*     supplied `bytes` span (including `bytes == 1`) so an odd trailing byte */
/*     is never overwritten by another output. Any column `c` whose matrix    */
/*     (matrix[r*cols + c] == 0 for all 0 <= r < rows) is NEVER dereferenced  */
/*     (inputs[c] may be nullptr for sparse zero columns on every ISA).       */
/* ========================================================================== */

using xor_fn = void (*)(
    uint8_t*       dst,
    const uint8_t* src,
    std::size_t    bytes) noexcept;

using xor_diff_fn = void (*)(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept;

using gf8_mul_fn = void (*)(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept;

using gf8_muladd_fn = void (*)(
    uint8_t*       dst,
    const uint8_t* src,
    uint8_t        coeff,
    std::size_t    bytes) noexcept;

using gf8_muladd_2way_fn = void (*)(
    uint8_t*       dst,
    const uint8_t* src0,
    uint8_t        c0,
    const uint8_t* src1,
    uint8_t        c1,
    std::size_t    bytes) noexcept;

using gf8_muladd_4way_fn = void (*)(
    uint8_t*       dst,
    const uint8_t* src0,
    uint8_t        c0,
    const uint8_t* src1,
    uint8_t        c1,
    const uint8_t* src2,
    uint8_t        c2,
    const uint8_t* src3,
    uint8_t        c3,
    std::size_t    bytes) noexcept;

using gf8_matvec_fn = void (*)(
    const uint8_t*        matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept;

using gf16_mul_fn = void (*)(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept;

using gf16_muladd_fn = void (*)(
    uint8_t*       dst,
    const uint8_t* src,
    uint16_t       coeff,
    std::size_t    bytes) noexcept;

using gf16_matvec_fn = void (*)(
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept;

struct KernelTable {
    LynxCpuIsa         isa;
    xor_fn             xor_acc;
    xor_diff_fn        xor_diff;
    gf8_mul_fn         gf8_mul;
    gf8_muladd_fn      gf8_muladd;
    gf8_muladd_2way_fn gf8_muladd_2way;
    gf8_muladd_4way_fn gf8_muladd_4way;
    gf8_matvec_fn      gf8_matvec;
    gf16_mul_fn        gf16_mul;
    gf16_muladd_fn     gf16_muladd;
    gf16_matvec_fn     gf16_matvec;
};

/* Kernel table lookup & runtime host-ISA dispatchers (src/kernels/kernels_dispatch.cpp). */
const KernelTable& active_kernel_table() noexcept;
const KernelTable* kernel_table_for_isa(LynxCpuIsa isa) noexcept;

void xor_dispatch(uint8_t* dst, const uint8_t* src, std::size_t bytes) noexcept;
void xor_diff_dispatch(const uint8_t* a, const uint8_t* b, uint8_t* dst, std::size_t bytes) noexcept;
void gf8_mul_dispatch(uint8_t* dst, const uint8_t* src, uint8_t coeff, std::size_t bytes) noexcept;
void gf8_muladd_dispatch(uint8_t* dst, const uint8_t* src, uint8_t coeff, std::size_t bytes) noexcept;
void gf8_muladd_2way_dispatch(
    uint8_t* dst,
    const uint8_t* src0, uint8_t c0,
    const uint8_t* src1, uint8_t c1,
    std::size_t bytes) noexcept;
void gf8_muladd_4way_dispatch(
    uint8_t* dst,
    const uint8_t* src0, uint8_t c0,
    const uint8_t* src1, uint8_t c1,
    const uint8_t* src2, uint8_t c2,
    const uint8_t* src3, uint8_t c3,
    std::size_t bytes) noexcept;
void gf8_matvec_dispatch(
    const uint8_t* matrix,
    std::size_t rows,
    std::size_t cols,
    const uint8_t* const* inputs,
    uint8_t* const* outputs,
    std::size_t bytes,
    bool accumulate) noexcept;
void gf16_mul_dispatch(uint8_t* dst, const uint8_t* src, uint16_t coeff, std::size_t bytes) noexcept;
void gf16_muladd_dispatch(uint8_t* dst, const uint8_t* src, uint16_t coeff, std::size_t bytes) noexcept;
void gf16_matvec_dispatch(
    const uint16_t* matrix,
    std::size_t rows,
    std::size_t cols,
    const uint8_t* const* inputs,
    uint8_t* const* outputs,
    std::size_t bytes,
    bool accumulate) noexcept;

/*
 * Alias-enforcing matvec entry points: validate non-null pointers, checked
 * metadata/payload byte-size and address-span representability (LYNX_OVERFLOW),
 * pairwise disjointness of outputs[0..rows), disjointness of outputs[0..rows)
 * from live metadata storage (selected KernelTable, matrix, inputs, outputs),
 * and disjointness from every non-zero matrix column inputs[c] BEFORE
 * dispatching to `kt` (or active_kernel_table() if `kt == nullptr`). On GF16,
 * validation and disjointness are enforced across the full supplied `bytes`
 * length (including `bytes == 1`, returning LYNX_SUCCESS with zero writes when
 * valid while processing `bytes & ~size_t(1)`). Returns LYNX_OVERLAP with
 * ZERO bytes mutated on any conflicting overlap.
 */
LynxResult gf8_matvec_checked(
    const KernelTable*    kt,
    const uint8_t*        matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept;

LynxResult gf16_matvec_checked(
    const KernelTable*    kt,
    const uint16_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept;

/* ========================================================================== */
/* Per-ISA Isolated Leaf Kernel Declarations                                  */
/* ========================================================================== */

#define LYNX_DECLARE_ISA_KERNELS(suffix)                                      \
    void xor_##suffix(uint8_t* dst, const uint8_t* src, std::size_t bytes) noexcept; \
    void xor_diff_##suffix(const uint8_t* a, const uint8_t* b, uint8_t* dst, std::size_t bytes) noexcept; \
    void gf8_mul_##suffix(uint8_t* dst, const uint8_t* src, uint8_t coeff, std::size_t bytes) noexcept; \
    void gf8_muladd_##suffix(uint8_t* dst, const uint8_t* src, uint8_t coeff, std::size_t bytes) noexcept; \
    void gf8_muladd_2way_##suffix(                                            \
        uint8_t* dst,                                                         \
        const uint8_t* src0, uint8_t c0,                                      \
        const uint8_t* src1, uint8_t c1,                                      \
        std::size_t bytes) noexcept;                                          \
    void gf8_muladd_4way_##suffix(                                            \
        uint8_t* dst,                                                         \
        const uint8_t* src0, uint8_t c0,                                      \
        const uint8_t* src1, uint8_t c1,                                      \
        const uint8_t* src2, uint8_t c2,                                      \
        const uint8_t* src3, uint8_t c3,                                      \
        std::size_t bytes) noexcept;                                          \
    void gf8_matvec_##suffix(                                                 \
        const uint8_t* matrix, std::size_t rows, std::size_t cols,            \
        const uint8_t* const* inputs, uint8_t* const* outputs,                \
        std::size_t bytes, bool accumulate) noexcept;                         \
    void gf16_mul_##suffix(uint8_t* dst, const uint8_t* src, uint16_t coeff, std::size_t bytes) noexcept; \
    void gf16_muladd_##suffix(uint8_t* dst, const uint8_t* src, uint16_t coeff, std::size_t bytes) noexcept; \
    void gf16_matvec_##suffix(                                                \
        const uint16_t* matrix, std::size_t rows, std::size_t cols,           \
        const uint8_t* const* inputs, uint8_t* const* outputs,                \
        std::size_t bytes, bool accumulate) noexcept

LYNX_DECLARE_ISA_KERNELS(scalar);

#if defined(LYNX_HAS_SSSE3_KERNELS)
LYNX_DECLARE_ISA_KERNELS(ssse3);
#endif

#if defined(LYNX_HAS_AVX2_KERNELS)
LYNX_DECLARE_ISA_KERNELS(avx2);
#endif

#if defined(LYNX_HAS_AVX2_GFNI_KERNELS)
LYNX_DECLARE_ISA_KERNELS(avx2_gfni);
#endif

#if defined(LYNX_HAS_AVX512_KERNELS)
LYNX_DECLARE_ISA_KERNELS(avx512);
#endif

#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
LYNX_DECLARE_ISA_KERNELS(avx512_gfni);
#endif

#if defined(LYNX_HAS_NEON_KERNELS)
LYNX_DECLARE_ISA_KERNELS(neon);
#endif

#undef LYNX_DECLARE_ISA_KERNELS

} // namespace lynx_internal

#endif /* LYNX_INTERNAL_HPP */
