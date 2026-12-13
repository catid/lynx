/*
 * lynx_internal.hpp — Internal baseline/kernel interfaces for Lynx Phase-0 core.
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

/* Multi-ISA isolated XOR-diff primitive (src/kernels/kernels_*.cpp). */
void xor_diff_dispatch(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept;

void xor_diff_scalar(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept;

#if defined(LYNX_HAS_SSSE3_KERNELS)
void xor_diff_ssse3(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept;
#endif

#if defined(LYNX_HAS_AVX2_KERNELS)
void xor_diff_avx2(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept;
#endif

#if defined(LYNX_HAS_AVX2_GFNI_KERNELS)
void xor_diff_avx2_gfni(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept;
#endif

#if defined(LYNX_HAS_AVX512_KERNELS)
void xor_diff_avx512(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept;
#endif

#if defined(LYNX_HAS_AVX512_GFNI_KERNELS)
void xor_diff_avx512_gfni(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept;
#endif

#if defined(LYNX_HAS_NEON_KERNELS)
void xor_diff_neon(
    const uint8_t* a,
    const uint8_t* b,
    uint8_t*       dst,
    std::size_t    bytes) noexcept;
#endif

} // namespace lynx_internal

#endif /* LYNX_INTERNAL_HPP */
