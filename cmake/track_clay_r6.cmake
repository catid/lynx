# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
#
# Track Clay-R6: Exact-MDS Regenerating r = 6 Profiles:
#   - Profile 105: LYNX_PROFILE_SHARED16_R6 (All-Node Shared16-r6-Tz, alpha=16, k in [6, 18])
#   - Profile 106: LYNX_PROFILE_FLAT64_R6   (XorSym-Flat6+Flat4, alpha=6+4, k in [6, 24])
#
# Parsed by tests/audit_isa.py to enforce zero cross-tier ISA leakage, zero
# .init_array, and zero .text COMDAT / WEAK FUNC symbols across all TUs.

lynx_add_sources(ISA BASELINE
    src/profiles/clay_r6/clay_r6_kernels_dispatch.cpp
    src/profiles/clay_r6/clay_r6_engine.cpp
)

lynx_add_sources(ISA SCALAR
    src/profiles/clay_r6/clay_r6_kernels_scalar.cpp
)

if(LYNX_ARCH_X86_64)
    lynx_add_sources(ISA SSSE3
        src/profiles/clay_r6/clay_r6_kernels_ssse3.cpp
    )
    lynx_add_sources(ISA AVX2
        src/profiles/clay_r6/clay_r6_kernels_avx2.cpp
    )
    lynx_add_sources(ISA AVX2_GFNI
        src/profiles/clay_r6/clay_r6_kernels_avx2_gfni.cpp
    )
    lynx_add_sources(ISA AVX512
        src/profiles/clay_r6/clay_r6_kernels_avx512.cpp
    )
    lynx_add_sources(ISA AVX512_GFNI
        src/profiles/clay_r6/clay_r6_kernels_avx512_gfni.cpp
    )
endif()

if(LYNX_ARCH_ARM64)
    lynx_add_sources(ISA NEON
        src/profiles/clay_r6/clay_r6_kernels_neon.cpp
    )
endif()

if(LYNX_ARCH_WASM32 AND LYNX_WASM_SIMD128)
    lynx_add_sources(ISA WASM_SIMD128
        src/profiles/clay_r6/clay_r6_kernels_wasm_simd128.cpp
    )
endif()

# Pin Clay-R6 hot inner loops to 64-byte boundaries (Zen 5 Op-Cache / L1I window
# invariance across both shared liblynx.so and static liblynx.a links) without
# perturbing Track D LRC or baseline API translation units.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC AND NOT LYNX_ARCH_WASM32)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-falign-loops=64" LYNX_CXX_HAS_FALIGN_LOOPS_64)
    if(LYNX_CXX_HAS_FALIGN_LOOPS_64)
        set(_lynx_clay_r6_align_sources
            src/profiles/clay_r6/clay_r6_kernels_dispatch.cpp
            src/profiles/clay_r6/clay_r6_engine.cpp
            src/profiles/clay_r6/clay_r6_kernels_scalar.cpp
        )
        if(LYNX_ARCH_X86_64)
            list(APPEND _lynx_clay_r6_align_sources
                src/profiles/clay_r6/clay_r6_kernels_ssse3.cpp
                src/profiles/clay_r6/clay_r6_kernels_avx2.cpp
                src/profiles/clay_r6/clay_r6_kernels_avx2_gfni.cpp
                src/profiles/clay_r6/clay_r6_kernels_avx512.cpp
                src/profiles/clay_r6/clay_r6_kernels_avx512_gfni.cpp
            )
        endif()
        if(LYNX_ARCH_ARM64)
            list(APPEND _lynx_clay_r6_align_sources
                src/profiles/clay_r6/clay_r6_kernels_neon.cpp
            )
        endif()
        set_property(SOURCE ${_lynx_clay_r6_align_sources}
            APPEND PROPERTY COMPILE_OPTIONS "-falign-loops=64"
        )
    endif()
endif()

if(LYNX_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/clay_r6/test_clay_r6.cpp")
    add_executable(test_clay_r6 tests/clay_r6/test_clay_r6.cpp)
    set_target_properties(test_clay_r6 PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
    )
    target_include_directories(test_clay_r6 PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )
    target_link_libraries(test_clay_r6 PRIVATE lynx::lynx Threads::Threads)
    if(DEFINED LYNX_COMMON_CXX_FLAGS)
        target_compile_options(test_clay_r6 PRIVATE ${LYNX_COMMON_CXX_FLAGS})
    endif()
    if(DEFINED LYNX_SANITIZER_FLAGS AND LYNX_SANITIZER_FLAGS)
        target_compile_options(test_clay_r6 PRIVATE ${LYNX_SANITIZER_FLAGS})
        target_link_options(test_clay_r6 PRIVATE ${LYNX_SANITIZER_FLAGS})
    endif()
    if((CMAKE_SYSTEM_NAME STREQUAL "Linux" OR ANDROID) AND NOT LYNX_ENABLE_SANITIZERS AND NOT LYNX_BUILD_FUZZERS AND NOT "${CMAKE_CXX_FLAGS} ${CMAKE_EXE_LINKER_FLAGS}" MATCHES "-fsanitize=")
        target_compile_definitions(test_clay_r6 PRIVATE LYNX_BENCH_WRAP_ALLOC=1 LYNX_SANITIZERS_ACTIVE=0)
        lynx_wrap_allocations(test_clay_r6)
    elseif(LYNX_ENABLE_SANITIZERS OR LYNX_BUILD_FUZZERS OR "${CMAKE_CXX_FLAGS} ${CMAKE_EXE_LINKER_FLAGS}" MATCHES "-fsanitize=")
        target_compile_definitions(test_clay_r6 PRIVATE LYNX_BENCH_WRAP_ALLOC=0 LYNX_SANITIZERS_ACTIVE=1)
    else()
        target_compile_definitions(test_clay_r6 PRIVATE LYNX_BENCH_WRAP_ALLOC=0 LYNX_SANITIZERS_ACTIVE=0)
    endif()
    add_test(NAME clay_r6 COMMAND test_clay_r6)
    add_test(NAME clay_r6_mds_mothers COMMAND test_clay_r6 --mds-mothers)
endif()
