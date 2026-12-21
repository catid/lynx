# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
#
# Track B (B0 + B1..B2): Clay Standard (Profile 100) & Clay SHARED16 (Profile 101)
# baseline reference engine, 7-ISA fused coupled-pair kernels, cache-blocked
# SIMD engine with A2 Coalescer & A3 VTC integration, and unit test targets.
#
# Included by root CMakeLists.txt via:
#   include(cmake/track_clay.cmake OPTIONAL)
# Parsed by tests/audit_isa.py to enforce zero cross-tier ISA leakage, zero
# .init_array, and zero .text COMDAT / WEAK FUNC symbols across all Clay TUs.

lynx_add_sources(ISA BASELINE
    src/profiles/clay/clay_layouts.cpp
    src/profiles/clay/clay_reference.cpp
    src/profiles/clay/clay_kernels_dispatch.cpp
    src/profiles/clay/clay_engine.cpp
)

lynx_add_sources(ISA SCALAR
    src/profiles/clay/clay_kernels_scalar.cpp
)

if(LYNX_ARCH_X86_64)
    lynx_add_sources(ISA SSSE3
        src/profiles/clay/clay_kernels_ssse3.cpp
    )
    lynx_add_sources(ISA AVX2
        src/profiles/clay/clay_kernels_avx2.cpp
    )
    lynx_add_sources(ISA AVX2_GFNI
        src/profiles/clay/clay_kernels_avx2_gfni.cpp
    )
    lynx_add_sources(ISA AVX512
        src/profiles/clay/clay_kernels_avx512.cpp
    )
    lynx_add_sources(ISA AVX512_GFNI
        src/profiles/clay/clay_kernels_avx512_gfni.cpp
    )
    set_property(SOURCE
        src/profiles/clay/clay_kernels_scalar.cpp
        src/profiles/clay/clay_kernels_ssse3.cpp
        src/profiles/clay/clay_kernels_avx2.cpp
        src/profiles/clay/clay_kernels_avx2_gfni.cpp
        src/profiles/clay/clay_kernels_avx512.cpp
        src/profiles/clay/clay_kernels_avx512_gfni.cpp
        src/profiles/clay/clay_engine.cpp
        APPEND PROPERTY COMPILE_OPTIONS "$<$<AND:$<CXX_COMPILER_ID:GNU>,$<CONFIG:Release>>:-O2>"
    )
    set_property(SOURCE
        src/profiles/clay/clay_kernels_avx2_gfni.cpp
        APPEND PROPERTY COMPILE_OPTIONS "$<$<OR:$<CXX_COMPILER_ID:GNU>,$<CXX_COMPILER_ID:Clang>>:-falign-functions=64>"
    )
endif()

if(LYNX_ARCH_ARM64)
    lynx_add_sources(ISA NEON
        src/profiles/clay/clay_kernels_neon.cpp
    )
endif()

if(LYNX_BUILD_TESTS)
    add_executable(test_clay_b0 tests/clay/test_clay_b0.cpp)
    set_target_properties(test_clay_b0 PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
    )
    target_include_directories(test_clay_b0 PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )
    target_link_libraries(test_clay_b0 PRIVATE lynx::lynx)
    if(DEFINED LYNX_COMMON_CXX_FLAGS)
        target_compile_options(test_clay_b0 PRIVATE ${LYNX_COMMON_CXX_FLAGS})
    endif()
    if(DEFINED LYNX_SANITIZER_FLAGS AND LYNX_SANITIZER_FLAGS)
        target_compile_options(test_clay_b0 PRIVATE ${LYNX_SANITIZER_FLAGS})
        target_link_options(test_clay_b0 PRIVATE ${LYNX_SANITIZER_FLAGS})
    endif()
    add_test(NAME clay_b0 COMMAND test_clay_b0)

    add_executable(test_clay_b1 tests/clay/test_clay_b1.cpp)
    set_target_properties(test_clay_b1 PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
    )
    target_include_directories(test_clay_b1 PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )
    target_link_libraries(test_clay_b1 PRIVATE lynx::lynx)
    if(DEFINED LYNX_COMMON_CXX_FLAGS)
        target_compile_options(test_clay_b1 PRIVATE ${LYNX_COMMON_CXX_FLAGS})
    endif()
    if(DEFINED LYNX_SANITIZER_FLAGS AND LYNX_SANITIZER_FLAGS)
        target_compile_options(test_clay_b1 PRIVATE ${LYNX_SANITIZER_FLAGS})
        target_link_options(test_clay_b1 PRIVATE ${LYNX_SANITIZER_FLAGS})
    endif()
    add_test(NAME clay_b1 COMMAND test_clay_b1)

    add_executable(test_clay_pair16 tests/clay/test_clay_pair16.cpp)
    set_target_properties(test_clay_pair16 PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
    )
    target_include_directories(test_clay_pair16 PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )
    target_link_libraries(test_clay_pair16 PRIVATE lynx::lynx Threads::Threads)
    if(DEFINED LYNX_COMMON_CXX_FLAGS)
        target_compile_options(test_clay_pair16 PRIVATE ${LYNX_COMMON_CXX_FLAGS})
    endif()
    if(DEFINED LYNX_SANITIZER_FLAGS AND LYNX_SANITIZER_FLAGS)
        target_compile_options(test_clay_pair16 PRIVATE ${LYNX_SANITIZER_FLAGS})
        target_link_options(test_clay_pair16 PRIVATE ${LYNX_SANITIZER_FLAGS})
    endif()
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT LYNX_ENABLE_SANITIZERS AND NOT "${CMAKE_CXX_FLAGS} ${CMAKE_EXE_LINKER_FLAGS}" MATCHES "-fsanitize=")
        target_compile_definitions(test_clay_pair16 PRIVATE LYNX_BENCH_WRAP_ALLOC=1 LYNX_SANITIZERS_ACTIVE=0)
        target_link_options(test_clay_pair16 PRIVATE
            -Wl,--wrap=malloc
            -Wl,--wrap=calloc
            -Wl,--wrap=realloc
            -Wl,--wrap=reallocarray
            -Wl,--wrap=free
            -Wl,--wrap=posix_memalign
            -Wl,--wrap=aligned_alloc
            -Wl,--wrap=memalign
            -Wl,--wrap=valloc
            -Wl,--wrap=pvalloc
            -Wl,--wrap=_Znwm
            -Wl,--wrap=_Znam
            -Wl,--wrap=_ZnwmSt11align_val_t
            -Wl,--wrap=_ZnamSt11align_val_t
            -Wl,--wrap=_ZnwmRKSt9nothrow_t
            -Wl,--wrap=_ZnamRKSt9nothrow_t
            -Wl,--wrap=_ZnwmSt11align_val_tRKSt9nothrow_t
            -Wl,--wrap=_ZnamSt11align_val_tRKSt9nothrow_t
            -Wl,--wrap=mmap
            -Wl,--wrap=munmap
            -Wl,--wrap=mremap
            -Wl,--wrap=brk
            -Wl,--wrap=sbrk
        )
    elseif(LYNX_ENABLE_SANITIZERS OR "${CMAKE_CXX_FLAGS} ${CMAKE_EXE_LINKER_FLAGS}" MATCHES "-fsanitize=")
        target_compile_definitions(test_clay_pair16 PRIVATE LYNX_BENCH_WRAP_ALLOC=0 LYNX_SANITIZERS_ACTIVE=1)
    else()
        target_compile_definitions(test_clay_pair16 PRIVATE LYNX_BENCH_WRAP_ALLOC=0 LYNX_SANITIZERS_ACTIVE=0)
    endif()
    add_test(NAME clay_pair16 COMMAND test_clay_pair16)
endif()
