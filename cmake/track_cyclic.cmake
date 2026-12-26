# Track C (C0 + C1..C2) Cyclic / Grouped-DFT / Transposed-Parity profile sources & tests.
# Parsed by tests/audit_isa.py via lynx_add_sources(ISA BASELINE ...) to enforce
# strict baseline general-register-only ISA purity across all library TUs.

lynx_add_sources(ISA BASELINE
    src/profiles/cyclic/cyclic_gf.cpp
    src/profiles/cyclic/transpose_flat_t16.cpp
    src/profiles/cyclic/cyclic_simd_t16.cpp
    src/profiles/cyclic/diagonal_mds_t16.cpp
    src/profiles/cyclic/cyclic_engine.cpp
)

set_property(SOURCE
    src/profiles/cyclic/cyclic_gf.cpp
    src/profiles/cyclic/cyclic_simd_t16.cpp
    APPEND PROPERTY COMPILE_OPTIONS "$<$<AND:$<CXX_COMPILER_ID:GNU>,$<CONFIG:Release>>:-O2>"
)

if(LYNX_BUILD_TESTS)
    add_executable(test_cyclic_c0
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/cyclic/test_cyclic_c0.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/cyclic/t16_test_reference.cpp
    )
    set_target_properties(test_cyclic_c0 PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
    )
    target_include_directories(test_cyclic_c0 PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src/profiles/cyclic
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/cyclic
    )
    target_compile_options(test_cyclic_c0 PRIVATE
        ${LYNX_COMMON_CXX_FLAGS}
        ${LYNX_SANITIZER_FLAGS}
    )
    if(NOT MSVC)
        target_compile_options(test_cyclic_c0 PRIVATE -Wold-style-cast -Wundef)
    endif()
    if(LYNX_SANITIZER_FLAGS)
        target_link_options(test_cyclic_c0 PRIVATE ${LYNX_SANITIZER_FLAGS})
    endif()
    target_link_libraries(test_cyclic_c0 PRIVATE lynx)
    add_test(NAME test_cyclic_c0 COMMAND test_cyclic_c0)

    add_executable(test_cyclic_c1
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/cyclic/test_cyclic_c1.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/cyclic/t16_test_reference.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/support/lynx_test_wrappers.cpp
    )
    set_target_properties(test_cyclic_c1 PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
    )
    target_include_directories(test_cyclic_c1 PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/profiles/cyclic
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/cyclic
    )
    target_compile_options(test_cyclic_c1 PRIVATE
        ${LYNX_COMMON_CXX_FLAGS}
        ${LYNX_SANITIZER_FLAGS}
    )
    if(NOT MSVC)
        target_compile_options(test_cyclic_c1 PRIVATE -Wold-style-cast -Wundef)
    endif()
    if(LYNX_SANITIZER_FLAGS)
        target_link_options(test_cyclic_c1 PRIVATE ${LYNX_SANITIZER_FLAGS})
    endif()
    target_link_libraries(test_cyclic_c1 PRIVATE lynx)
    add_test(NAME test_cyclic_c1 COMMAND test_cyclic_c1)
endif()
