/*
 * lynx_sha256_mb.hpp — Internal Per-ISA Multi-Buffer FIPS 180-4 SHA-256 Leaf
 * Declarations for Lynx.
 *
 * Strictly zero inline definitions and zero templates in this header so every
 * library TU emits 0 .text COMDAT groups and 0 WEAK/UNIQUE FUNC symbols at -O0.
 */

#ifndef LYNX_SHA256_MB_HPP
#define LYNX_SHA256_MB_HPP

#include "core/lynx_internal.hpp"

#include <cstddef>
#include <cstdint>

namespace lynx_internal {
namespace integrity {

using Sha256MbCompressFn = void (*)(
    uint32_t*            state,
    const uint8_t* const blocks[],
    std::size_t          num_blocks) noexcept;

bool select_sha256_mb_backend(
    lynx_isa_t          isa,
    std::size_t*        out_lanes,
    Sha256MbCompressFn* out_fn) noexcept;

#if defined(LYNX_HAS_X86_SHANI)
void sha256_x86_shani(uint32_t state[8], const uint8_t* data, std::size_t count) noexcept;
void sha256_x2_x86_shani(uint32_t* state, const uint8_t* const data[], std::size_t count) noexcept;
void sha256_x4_x86_shani(uint32_t* state, const uint8_t* const data[], std::size_t count) noexcept;
#endif

#if defined(LYNX_HAS_SSSE3_KERNELS)
void sha256_compress_x4_ssse3(
    uint32_t             state[8][4],
    const uint8_t* const blocks[4],
    std::size_t          num_blocks) noexcept;
#endif

#if defined(LYNX_HAS_AVX2_KERNELS)
void sha256_compress_x8_avx2(
    uint32_t             state[8][8],
    const uint8_t* const blocks[8],
    std::size_t          num_blocks) noexcept;
#endif

#if defined(LYNX_HAS_AVX512_KERNELS)
void sha256_compress_x16_avx512(
    uint32_t             state[8][16],
    const uint8_t* const blocks[16],
    std::size_t          num_blocks) noexcept;
#endif

#if defined(LYNX_HAS_ARM_SHA2)
void sha256_arm_sha2(uint32_t state[8], const uint8_t* data, std::size_t count) noexcept;
void sha256_x4_arm_sha2(uint32_t* state, const uint8_t* const data[], std::size_t count) noexcept;
#endif

#if defined(LYNX_HAS_NEON_KERNELS)
void sha256_compress_x4_neon(
    uint32_t             state[8][4],
    const uint8_t* const blocks[4],
    std::size_t          num_blocks) noexcept;
#endif

#if defined(LYNX_HAS_WASM_SIMD128_KERNELS)
void sha256_compress_x4_wasm_simd128(
    uint32_t             state[8][4],
    const uint8_t* const blocks[4],
    std::size_t          num_blocks) noexcept;
#endif

} // namespace integrity
} // namespace lynx_internal

#endif /* LYNX_SHA256_MB_HPP */
