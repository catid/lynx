# Multi-ISA per-TU isolated SIMD and scalar kernel manifest for Lynx.
# Parsed by tests/audit_isa.py to enforce zero cross-tier ISA leakage.

lynx_add_sources(ISA BASELINE
    src/kernels/kernels_dispatch.cpp
)

lynx_add_sources(ISA SCALAR
    src/kernels/kernels_scalar.cpp
)

if(LYNX_ARCH_X86_64)
    lynx_add_sources(ISA SSSE3
        src/kernels/kernels_ssse3.cpp
        src/integrity/lynx_sha256_ssse3.cpp
    )
    lynx_add_sources(ISA AVX2
        src/kernels/kernels_avx2.cpp
        src/integrity/lynx_sha256_avx2.cpp
    )
    lynx_add_sources(ISA AVX2_GFNI
        src/kernels/kernels_avx2_gfni.cpp
    )
    lynx_add_sources(ISA AVX512
        src/kernels/kernels_avx512.cpp
        src/integrity/lynx_sha256_avx512.cpp
    )
    lynx_add_sources(ISA AVX512_GFNI
        src/kernels/kernels_avx512_gfni.cpp
    )

    set(_lynx_x86_kernel_defs
        LYNX_HAS_SSSE3_KERNELS=1
        LYNX_HAS_AVX2_KERNELS=1
        LYNX_HAS_AVX2_GFNI_KERNELS=1
        LYNX_HAS_AVX512_KERNELS=1
        LYNX_HAS_AVX512_GFNI_KERNELS=1
    )
    include(CheckCXXSourceCompiles)
    set(_lynx_saved_req_flags_x86 "${CMAKE_REQUIRED_FLAGS}")
    string(JOIN " " _lynx_shani_req_flags ${LYNX_X86_SHANI_FLAGS})
    set(CMAKE_REQUIRED_FLAGS "${_lynx_saved_req_flags_x86} ${_lynx_shani_req_flags}")
    check_cxx_source_compiles("
        #include <immintrin.h>
        int main() {
            __m128i z = _mm_setzero_si128();
            __m128i r = _mm_sha256rnds2_epu32(z, z, z);
            return _mm_cvtsi128_si32(r);
        }
    " LYNX_COMPILER_SUPPORTS_X86_SHANI)
    set(CMAKE_REQUIRED_FLAGS "${_lynx_saved_req_flags_x86}")
    if(LYNX_COMPILER_SUPPORTS_X86_SHANI)
        lynx_add_sources(ISA X86_SHANI src/integrity/lynx_sha256_shani.cpp)
        list(APPEND _lynx_x86_kernel_defs LYNX_HAS_X86_SHANI=1)
    endif()
    target_compile_definitions(lynx PRIVATE ${_lynx_x86_kernel_defs})
    if(TARGET lynx_shared)
        target_compile_definitions(lynx_shared PRIVATE ${_lynx_x86_kernel_defs})
    endif()
endif()

if(LYNX_ARCH_ARM64)
    lynx_add_sources(ISA NEON
        src/kernels/kernels_neon.cpp
        src/integrity/lynx_sha256_neon.cpp
    )
    include(CheckCXXSourceCompiles)
    set(_lynx_saved_req_flags_arm "${CMAKE_REQUIRED_FLAGS}")
    string(JOIN " " _lynx_arm_pmull_req_flags ${LYNX_ARM_PMULL_FLAGS})
    set(CMAKE_REQUIRED_FLAGS "${_lynx_saved_req_flags_arm} ${_lynx_arm_pmull_req_flags}")
    lynx_check_cxx_compiles("
        #include <arm_neon.h>
        int main() {
            poly64_t a = 1u, b = 3u;
            uint64x2_t r = vreinterpretq_u64_p128(vmull_p64(a, b));
            return static_cast<int>(vgetq_lane_u64(r, 0));
        }
    " LYNX_COMPILER_SUPPORTS_ARM_PMULL)
    string(JOIN " " _lynx_arm_sha2_req_flags ${LYNX_ARM_SHA2_FLAGS})
    set(CMAKE_REQUIRED_FLAGS "${_lynx_saved_req_flags_arm} ${_lynx_arm_sha2_req_flags}")
    lynx_check_cxx_compiles("
        #include <arm_neon.h>
        int main() {
            uint32x4_t z = vdupq_n_u32(0u);
            uint32x4_t r = vsha256hq_u32(z, z, z);
            return static_cast<int>(vgetq_lane_u32(r, 0));
        }
    " LYNX_COMPILER_SUPPORTS_ARM_SHA2)
    string(JOIN " " _lynx_arm_sha3_req_flags ${LYNX_ARM_SHA3_FLAGS})
    set(CMAKE_REQUIRED_FLAGS "${_lynx_saved_req_flags_arm} ${_lynx_arm_sha3_req_flags}")
    lynx_check_cxx_compiles("
        #include <arm_neon.h>
        int main() {
            uint8x16_t z = vdupq_n_u8(0u);
            uint8x16_t r = veor3q_u8(z, z, z);
            return static_cast<int>(vgetq_lane_u8(r, 0));
        }
    " LYNX_COMPILER_SUPPORTS_ARM_SHA3)
    set(CMAKE_REQUIRED_FLAGS "${_lynx_saved_req_flags_arm}")
    if(NOT LYNX_COMPILER_SUPPORTS_ARM_PMULL OR NOT LYNX_COMPILER_SUPPORTS_ARM_SHA2 OR NOT LYNX_COMPILER_SUPPORTS_ARM_SHA3)
        message(WARNING "Lynx: compiler lacks ARM PMULL, SHA2, or SHA3 support; unsupported runtime tiers are omitted")
    endif()
    if(LYNX_COMPILER_SUPPORTS_ARM_PMULL)
        lynx_add_sources(ISA ARM_PMULL
            src/kernels/kernels_arm_pmull.cpp
        )
        foreach(_target IN ITEMS lynx lynx_shared)
            if(TARGET ${_target})
                target_compile_definitions(${_target} PRIVATE LYNX_HAS_ARM_PMULL=1)
            endif()
        endforeach()
    endif()
    if(LYNX_COMPILER_SUPPORTS_ARM_SHA2)
        lynx_add_sources(ISA ARM_SHA2 src/integrity/lynx_sha256_arm_sha2.cpp)
        foreach(_target IN ITEMS lynx lynx_shared)
            if(TARGET ${_target})
                target_compile_definitions(${_target} PRIVATE LYNX_HAS_ARM_SHA2=1)
            endif()
        endforeach()
    endif()
    if(LYNX_COMPILER_SUPPORTS_ARM_SHA3)
        lynx_add_sources(ISA ARM_SHA3
            src/kernels/kernels_arm_sha3.cpp
            src/profiles/clay/clay_kernels_arm_sha3.cpp
            src/profiles/clay_r6/clay_r6_kernels_arm_sha3.cpp
        )
        foreach(_target IN ITEMS lynx lynx_shared)
            if(TARGET ${_target})
                target_compile_definitions(${_target} PRIVATE LYNX_HAS_ARM_SHA3=1)
            endif()
        endforeach()
    endif()
    target_compile_definitions(lynx PRIVATE LYNX_HAS_NEON_KERNELS=1)
    if(TARGET lynx_shared)
        target_compile_definitions(lynx_shared PRIVATE LYNX_HAS_NEON_KERNELS=1)
    endif()
endif()

if(LYNX_ARCH_WASM32 AND LYNX_WASM_SIMD128)
    lynx_add_sources(ISA WASM_SIMD128
        src/kernels/kernels_wasm_simd128.cpp
        src/integrity/lynx_sha256_wasm_simd128.cpp
    )
    target_compile_definitions(lynx PRIVATE LYNX_HAS_WASM_SIMD128_KERNELS=1)
    if(TARGET lynx_shared)
        target_compile_definitions(lynx_shared PRIVATE LYNX_HAS_WASM_SIMD128_KERNELS=1)
    endif()
endif()
