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
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        check_cxx_compiler_flag("-msha" LYNX_COMPILER_SUPPORTS_X86_SHANI)
        if(LYNX_COMPILER_SUPPORTS_X86_SHANI)
            lynx_add_sources(ISA X86_SHANI src/integrity/lynx_sha256_shani.cpp)
            list(APPEND _lynx_x86_kernel_defs LYNX_HAS_X86_SHANI=1)
        endif()
    elseif(MSVC)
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
    if((CMAKE_SYSTEM_NAME STREQUAL "Linux" OR APPLE) AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        check_cxx_compiler_flag("-march=armv8-a+sha2" LYNX_COMPILER_SUPPORTS_ARM_SHA2)
        check_cxx_compiler_flag("-march=armv8-a+sha3" LYNX_COMPILER_SUPPORTS_ARM_SHA3)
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
    endif()
    target_compile_definitions(lynx PRIVATE LYNX_HAS_NEON_KERNELS=1)
    if(TARGET lynx_shared)
        target_compile_definitions(lynx_shared PRIVATE LYNX_HAS_NEON_KERNELS=1)
    endif()
endif()
