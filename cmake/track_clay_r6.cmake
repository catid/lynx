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
    set_property(SOURCE
        src/profiles/clay_r6/clay_r6_kernels_avx512_gfni.cpp
        APPEND PROPERTY COMPILE_OPTIONS "$<$<AND:$<CXX_COMPILER_ID:GNU>,$<CONFIG:Release>>:-O2>"
    )
    set_property(SOURCE
        src/profiles/clay_r6/clay_r6_kernels_avx512_gfni.cpp
        APPEND PROPERTY COMPILE_OPTIONS "$<$<AND:$<CXX_COMPILER_ID:GNU>,$<CONFIG:Release>>:-O3>"
    )
endif()

if(LYNX_ARCH_ARM64)
    lynx_add_sources(ISA NEON
        src/profiles/clay_r6/clay_r6_kernels_neon.cpp
    )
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
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT LYNX_ENABLE_SANITIZERS AND NOT "${CMAKE_CXX_FLAGS} ${CMAKE_EXE_LINKER_FLAGS}" MATCHES "-fsanitize=")
        target_compile_definitions(test_clay_r6 PRIVATE LYNX_BENCH_WRAP_ALLOC=1 LYNX_SANITIZERS_ACTIVE=0)
        target_link_options(test_clay_r6 PRIVATE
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
        target_compile_definitions(test_clay_r6 PRIVATE LYNX_BENCH_WRAP_ALLOC=0 LYNX_SANITIZERS_ACTIVE=1)
    else()
        target_compile_definitions(test_clay_r6 PRIVATE LYNX_BENCH_WRAP_ALLOC=0 LYNX_SANITIZERS_ACTIVE=0)
    endif()
    add_test(NAME clay_r6 COMMAND test_clay_r6)
    add_test(NAME clay_r6_mds_mothers COMMAND test_clay_r6 --mds-mothers)
endif()
