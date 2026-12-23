# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.
#
# Track D (D0 + D1 + D2): Unified Anti-Greedy LRC Engine & Optimization Arena
# (Active persistent v1.0 profiles 300, 301, 305, 308, 309 + all side-by-side
# Part 1 & Part 2 ARENA-PROMOTE challengers + Mandatory E-15 Security Gate).
#
# Ready for root CMakeLists.txt inclusion via:
#   include(cmake/track_lrc.cmake OPTIONAL)
# Parsed by tests/audit_isa.py via lynx_add_sources(ISA BASELINE ...) to enforce
# literal 0 SIMD, 0 .init_array, and 0 .text COMDAT / WEAK FUNC symbols across
# all Track D library TUs.

lynx_add_sources(ISA BASELINE
    src/profiles/lrc/lrc_gf.cpp
    src/profiles/lrc/lrc_active.cpp
    src/profiles/lrc/lrc_ec.cpp
    src/profiles/lrc/lrc_arena.cpp
)

if(LYNX_BUILD_TESTS)
    add_executable(test_lrc_d0 ${CMAKE_CURRENT_SOURCE_DIR}/tests/lrc/test_lrc_d0.cpp)
    set_target_properties(test_lrc_d0 PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
    )
    target_include_directories(test_lrc_d0 PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )
    target_link_libraries(test_lrc_d0 PRIVATE lynx::lynx)
    if(DEFINED LYNX_COMMON_CXX_FLAGS)
        target_compile_options(test_lrc_d0 PRIVATE ${LYNX_COMMON_CXX_FLAGS})
    endif()
    if(NOT MSVC)
        target_compile_options(test_lrc_d0 PRIVATE -Wold-style-cast -Wundef)
    endif()
    if(DEFINED LYNX_SANITIZER_FLAGS AND LYNX_SANITIZER_FLAGS)
        target_compile_options(test_lrc_d0 PRIVATE ${LYNX_SANITIZER_FLAGS})
        target_link_options(test_lrc_d0 PRIVATE ${LYNX_SANITIZER_FLAGS})
    endif()
    add_test(NAME test_lrc_d0 COMMAND test_lrc_d0)

    add_executable(test_lrc_wave6_mr ${CMAKE_CURRENT_SOURCE_DIR}/tests/lrc/test_lrc_wave6_mr.cpp)
    set_target_properties(test_lrc_wave6_mr PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
    )
    target_include_directories(test_lrc_wave6_mr PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )
    target_link_libraries(test_lrc_wave6_mr PRIVATE lynx::lynx)
    if(DEFINED LYNX_COMMON_CXX_FLAGS)
        target_compile_options(test_lrc_wave6_mr PRIVATE ${LYNX_COMMON_CXX_FLAGS})
    endif()
    if(NOT MSVC)
        target_compile_options(test_lrc_wave6_mr PRIVATE -Wold-style-cast -Wundef)
    endif()
    if(DEFINED LYNX_SANITIZER_FLAGS AND LYNX_SANITIZER_FLAGS)
        target_compile_options(test_lrc_wave6_mr PRIVATE ${LYNX_SANITIZER_FLAGS})
        target_link_options(test_lrc_wave6_mr PRIVATE ${LYNX_SANITIZER_FLAGS})
    endif()
    add_test(NAME test_lrc_wave6_mr COMMAND test_lrc_wave6_mr)
endif()
