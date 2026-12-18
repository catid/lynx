# Clang libFuzzer targets for Lynx v1.0 (47/47 LYNX_1.0 C11 ABI exports).
set(_lynx_fuzz_targets
    fuzz_lynx_wire_and_describe
    fuzz_lynx_a2_io
    fuzz_lynx_c_api
)

foreach(_ftgt IN LISTS _lynx_fuzz_targets)
    add_executable(${_ftgt} "fuzz/${_ftgt}.cpp")
    set_target_properties(${_ftgt} PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
    )
    target_include_directories(${_ftgt} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    )
    target_compile_options(${_ftgt} PRIVATE
        ${LYNX_COMMON_CXX_FLAGS}
        -fsanitize=fuzzer,address,undefined
        -fno-omit-frame-pointer
        -fno-sanitize-recover=all
    )
    target_link_options(${_ftgt} PRIVATE
        -fsanitize=fuzzer,address,undefined
        -fno-omit-frame-pointer
        -fno-sanitize-recover=all
        -fno-lto
    )
    target_link_libraries(${_ftgt} PRIVATE lynx)
    add_test(
        NAME ${_ftgt}_smoke
        COMMAND ${_ftgt} -runs=400 -seed=1337
    )
endforeach()
