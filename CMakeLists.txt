cmake_minimum_required(VERSION 3.22)

project(lynx
    VERSION 1.0.0
    DESCRIPTION "Lynx: Storage-Native Erasure Coding Library with Explicit Physical I/O Scheduling"
    LANGUAGES C CXX
)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)

option(LYNX_BUILD_TESTS "Build Lynx ABI, unit, and C/C++ API verification tests" ON)
option(LYNX_BUILD_SHARED "Build liblynx shared library with strict 47-symbol export map" ON)
option(LYNX_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ON)
option(LYNX_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(LYNX_INSTALL "Enable CMake install targets" ON)

if(NOT BUILD_TESTING)
    set(LYNX_BUILD_TESTS OFF)
endif()

if("${CMAKE_BUILD_TYPE}" STREQUAL "" AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ----------------------------------------------------------------------------
# Target Architecture Detection
# ----------------------------------------------------------------------------
set(_lynx_proc_raw "${CMAKE_SYSTEM_PROCESSOR}")
if(MSVC)
    if(CMAKE_GENERATOR MATCHES "Visual Studio" AND CMAKE_VS_PLATFORM_NAME)
        set(_lynx_proc_raw "${CMAKE_VS_PLATFORM_NAME}")
    elseif(MSVC_CXX_ARCHITECTURE_ID)
        set(_lynx_proc_raw "${MSVC_CXX_ARCHITECTURE_ID}")
    endif()
endif()
set(_lynx_multi_arch OFF)
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    list(LENGTH CMAKE_OSX_ARCHITECTURES _lynx_osx_arch_count)
    if(_lynx_osx_arch_count EQUAL 1)
        list(GET CMAKE_OSX_ARCHITECTURES 0 _lynx_proc_raw)
    elseif(_lynx_osx_arch_count GREATER 1)
        set(_lynx_multi_arch ON)
    endif()
endif()
string(TOLOWER "${_lynx_proc_raw}" _lynx_proc)

set(LYNX_ARCH_X86_64 OFF)
set(LYNX_ARCH_ARM64 OFF)
if(NOT _lynx_multi_arch)
    if(_lynx_proc MATCHES "^(x86_64|x86_64h|amd64|x64)$" AND CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(LYNX_ARCH_X86_64 ON)
    elseif(_lynx_proc MATCHES "^(aarch64|arm64|arm64e)$" AND CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(LYNX_ARCH_ARM64 ON)
    endif()
endif()

# ----------------------------------------------------------------------------
# Common Compiler Flags (C++20 / C11, -fno-exceptions -fno-rtti -fno-lto)
# ----------------------------------------------------------------------------
set(LYNX_COMMON_CXX_FLAGS "")
set(LYNX_COMMON_C_FLAGS "")
set(LYNX_SANITIZER_FLAGS "")

if(MSVC)
    set(LYNX_COMMON_CXX_FLAGS /W4 /GR- /EHs-c-)
    set(LYNX_COMMON_C_FLAGS /W4)
    if(LYNX_WARNINGS_AS_ERRORS)
        list(APPEND LYNX_COMMON_CXX_FLAGS /WX)
        list(APPEND LYNX_COMMON_C_FLAGS /WX)
    endif()
    list(APPEND LYNX_COMMON_CXX_FLAGS $<$<NOT:$<CONFIG:Debug>>:/O2>)
    list(APPEND LYNX_COMMON_C_FLAGS $<$<NOT:$<CONFIG:Debug>>:/O2>)
else()
    set(LYNX_COMMON_CXX_FLAGS
        -Wall
        -Wextra
        -Wpedantic
        -Wconversion
        -Wshadow
        -fno-exceptions
        -fno-rtti
        -fno-lto
        -fvisibility=hidden
        -fvisibility-inlines-hidden
    )
    set(LYNX_COMMON_C_FLAGS
        -Wall
        -Wextra
        -Wpedantic
        -Wconversion
        -Wshadow
        -fno-lto
    )
    if(LYNX_WARNINGS_AS_ERRORS)
        list(APPEND LYNX_COMMON_CXX_FLAGS -Werror)
        list(APPEND LYNX_COMMON_C_FLAGS -Werror)
    endif()
    list(APPEND LYNX_COMMON_CXX_FLAGS $<$<NOT:$<CONFIG:Debug>>:-O2>)
    list(APPEND LYNX_COMMON_C_FLAGS $<$<NOT:$<CONFIG:Debug>>:-O2>)

    if(LYNX_ENABLE_SANITIZERS)
        set(LYNX_SANITIZER_FLAGS
            -fsanitize=address,undefined
            -fno-omit-frame-pointer
            -fno-sanitize-recover=all
        )
    endif()
endif()

# ----------------------------------------------------------------------------
# Strict Per-TU ISA Isolation Flags (NEVER add -mavx2 / -mavx512* globally!)
# POPCNT and AVX-512CD are disabled on every x86-64 tier; plain AVX-512 also
# disables PCLMUL/VPCLMULQDQ to match runtime CPUID qualification 1-to-1.
# ----------------------------------------------------------------------------
set(_lynx_x86_baseline_flags
    -march=x86-64
    -mtune=generic
    -mno-mmx
    -mno-sse
    -mno-sse2
    -mno-sse3
    -mno-ssse3
    -mno-sse4.1
    -mno-sse4.2
    -mno-pclmul
    -mno-vpclmulqdq
    -mno-aes
    -mno-vaes
    -mno-sha
    -mno-adx
    -mno-rdrnd
    -mno-rdseed
    -mno-avx
    -mno-avx2
    -mno-avx512f
    -mno-avx512vl
    -mno-avx512bw
    -mno-avx512dq
    -mno-avx512cd
    -mno-avx512vbmi
    -mno-avx512vbmi2
    -mno-gfni
    -mno-bmi
    -mno-bmi2
    -mno-lzcnt
    -mno-movbe
    -mno-popcnt
    -mno-fma
    -mno-f16c
    -mno-cx16
)

set(_lynx_x86_ssse3_flags
    -march=x86-64
    -mtune=generic
    -msse3
    -mssse3
    -mno-sse4.1
    -mno-sse4.2
    -mno-pclmul
    -mno-vpclmulqdq
    -mno-aes
    -mno-vaes
    -mno-sha
    -mno-adx
    -mno-rdrnd
    -mno-rdseed
    -mno-avx
    -mno-avx2
    -mno-avx512f
    -mno-avx512vl
    -mno-avx512bw
    -mno-avx512dq
    -mno-avx512cd
    -mno-avx512vbmi
    -mno-avx512vbmi2
    -mno-gfni
    -mno-bmi
    -mno-bmi2
    -mno-lzcnt
    -mno-movbe
    -mno-popcnt
    -mno-fma
    -mno-f16c
    -mno-cx16
)

set(_lynx_x86_avx2_flags
    -march=x86-64
    -mtune=generic
    -msse3
    -mssse3
    -msse4.1
    -msse4.2
    -mavx
    -mavx2
    -mno-pclmul
    -mno-vpclmulqdq
    -mno-aes
    -mno-vaes
    -mno-sha
    -mno-adx
    -mno-rdrnd
    -mno-rdseed
    -mno-avx512f
    -mno-avx512vl
    -mno-avx512bw
    -mno-avx512dq
    -mno-avx512cd
    -mno-avx512vbmi
    -mno-avx512vbmi2
    -mno-gfni
    -mno-bmi
    -mno-bmi2
    -mno-lzcnt
    -mno-movbe
    -mno-popcnt
    -mno-fma
    -mno-f16c
    -mno-cx16
)

set(_lynx_x86_avx2_gfni_flags
    -march=x86-64
    -mtune=generic
    -msse3
    -mssse3
    -msse4.1
    -msse4.2
    -mavx
    -mavx2
    -mgfni
    -mpclmul
    -mno-vpclmulqdq
    -mno-aes
    -mno-vaes
    -mno-sha
    -mno-adx
    -mno-rdrnd
    -mno-rdseed
    -mno-avx512f
    -mno-avx512vl
    -mno-avx512bw
    -mno-avx512dq
    -mno-avx512cd
    -mno-avx512vbmi
    -mno-avx512vbmi2
    -mno-bmi
    -mno-bmi2
    -mno-lzcnt
    -mno-movbe
    -mno-popcnt
    -mno-fma
    -mno-f16c
    -mno-cx16
)

set(_lynx_x86_avx512_flags
    -march=x86-64
    -mtune=generic
    -msse3
    -mssse3
    -msse4.1
    -msse4.2
    -mavx
    -mavx2
    -mavx512f
    -mavx512bw
    -mavx512vl
    -mavx512dq
    -mno-avx512cd
    -mno-avx512vbmi
    -mno-avx512vbmi2
    -mno-avx512vnni
    -mno-avx512ifma
    -mno-avx512bitalg
    -mno-avx512vpopcntdq
    -mno-gfni
    -mno-pclmul
    -mno-vpclmulqdq
    -mno-aes
    -mno-vaes
    -mno-sha
    -mno-adx
    -mno-rdrnd
    -mno-rdseed
    -mno-bmi
    -mno-bmi2
    -mno-lzcnt
    -mno-movbe
    -mno-popcnt
    -mno-cx16
)

set(_lynx_x86_avx512_gfni_flags
    -march=x86-64
    -mtune=generic
    -msse3
    -mssse3
    -msse4.1
    -msse4.2
    -mavx
    -mavx2
    -mavx512f
    -mavx512bw
    -mavx512vl
    -mavx512dq
    -mgfni
    -mpclmul
    -mvpclmulqdq
    -mno-avx512cd
    -mno-avx512vbmi
    -mno-avx512vbmi2
    -mno-avx512vnni
    -mno-avx512ifma
    -mno-avx512bitalg
    -mno-avx512vpopcntdq
    -mno-aes
    -mno-vaes
    -mno-sha
    -mno-adx
    -mno-rdrnd
    -mno-rdseed
    -mno-bmi
    -mno-bmi2
    -mno-lzcnt
    -mno-movbe
    -mno-popcnt
    -mno-cx16
)

set(_lynx_no_vec_flags "")
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    list(APPEND _lynx_x86_baseline_flags -mno-sse2avx)
    list(APPEND _lynx_x86_ssse3_flags -mno-sse2avx)
    set(_lynx_no_vec_flags -fno-tree-vectorize -fno-tree-slp-vectorize)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set(_lynx_no_vec_flags -fno-vectorize -fno-slp-vectorize)
endif()

set(LYNX_BASELINE_FLAGS "")
set(LYNX_SCALAR_FLAGS "")
set(LYNX_SSSE3_FLAGS "")
set(LYNX_AVX2_FLAGS "")
set(LYNX_AVX2_GFNI_FLAGS "")
set(LYNX_AVX512_FLAGS "")
set(LYNX_AVX512_GFNI_FLAGS "")
set(LYNX_NEON_FLAGS "")

if(MSVC)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        # clang-cl defines _MSC_VER and ignores MSVC #pragma loop(no_vector);
        # avoid /arch:AVX2 and /arch:AVX512 (which enable extra unqualified
        # extensions like CX16/RDRAND/AES/ADX/RDSEED) and pass the exact
        # per-tier Clang target flags via /clang:<flag> for 1-to-1 parity with
        # non-MSVC Clang on both x86-64 and ARM64.
        if(LYNX_ARCH_X86_64)
            foreach(_tier_pair IN ITEMS
                "LYNX_BASELINE_FLAGS;_lynx_x86_baseline_flags"
                "LYNX_SSSE3_FLAGS;_lynx_x86_ssse3_flags"
                "LYNX_AVX2_FLAGS;_lynx_x86_avx2_flags"
                "LYNX_AVX2_GFNI_FLAGS;_lynx_x86_avx2_gfni_flags"
                "LYNX_AVX512_FLAGS;_lynx_x86_avx512_flags"
                "LYNX_AVX512_GFNI_FLAGS;_lynx_x86_avx512_gfni_flags"
            )
                list(GET _tier_pair 0 _out_var)
                list(GET _tier_pair 1 _src_var)
                set(_cl_flags ${${_src_var}})
                list(TRANSFORM _cl_flags PREPEND "/clang:")
                set(${_out_var} ${_cl_flags})
            endforeach()
            set(LYNX_SCALAR_FLAGS
                ${LYNX_BASELINE_FLAGS}
                /clang:-fno-vectorize
                /clang:-fno-slp-vectorize
            )
        elseif(LYNX_ARCH_ARM64)
            set(LYNX_BASELINE_FLAGS /clang:-march=armv8-a /clang:-mgeneral-regs-only)
            set(LYNX_SCALAR_FLAGS
                /clang:-march=armv8-a
                /clang:-mgeneral-regs-only
                /clang:-fno-vectorize
                /clang:-fno-slp-vectorize
            )
            set(LYNX_NEON_FLAGS /clang:-march=armv8-a+simd)
        else()
            set(LYNX_SCALAR_FLAGS /clang:-fno-vectorize /clang:-fno-slp-vectorize)
        endif()
    else()
        # Native MSVC (cl.exe): x64 ABI mandates SSE2 baseline (no -mno-sse2
        # switch exists on cl.exe), kernels_scalar.cpp uses #pragma loop(no_vector),
        # and /arch:AVX2 + /arch:AVX512 are qualified 1-to-1 against Microsoft's
        # documented /arch feature sets in src/core/lynx_cpu.cpp.
        if(LYNX_ARCH_X86_64)
            set(LYNX_AVX2_FLAGS /arch:AVX2)
            set(LYNX_AVX2_GFNI_FLAGS /arch:AVX2)
            set(LYNX_AVX512_FLAGS /arch:AVX512)
            set(LYNX_AVX512_GFNI_FLAGS /arch:AVX512)
        endif()
    endif()
else()
    if(LYNX_ARCH_X86_64)
        set(LYNX_BASELINE_FLAGS ${_lynx_x86_baseline_flags})
        set(LYNX_SCALAR_FLAGS ${_lynx_x86_baseline_flags} ${_lynx_no_vec_flags})
        set(LYNX_SSSE3_FLAGS ${_lynx_x86_ssse3_flags})
        set(LYNX_AVX2_FLAGS ${_lynx_x86_avx2_flags})
        set(LYNX_AVX2_GFNI_FLAGS ${_lynx_x86_avx2_gfni_flags})
        set(LYNX_AVX512_FLAGS ${_lynx_x86_avx512_flags})
        set(LYNX_AVX512_GFNI_FLAGS ${_lynx_x86_avx512_gfni_flags})
    elseif(LYNX_ARCH_ARM64)
        set(LYNX_BASELINE_FLAGS -march=armv8-a -mgeneral-regs-only)
        set(LYNX_SCALAR_FLAGS -march=armv8-a -mgeneral-regs-only ${_lynx_no_vec_flags})
        set(LYNX_NEON_FLAGS -march=armv8-a+simd)
    else()
        set(LYNX_SCALAR_FLAGS ${_lynx_no_vec_flags})
    endif()
endif()

# ----------------------------------------------------------------------------
# Core Library Targets (Static + Optional Shared; Distinct Archive Name on WIN32)
# ----------------------------------------------------------------------------
if(WIN32)
    set(_lynx_static_output_name lynx_static)
else()
    set(_lynx_static_output_name lynx)
endif()

add_library(lynx STATIC)
add_library(lynx::lynx ALIAS lynx)

set_target_properties(lynx PROPERTIES
    OUTPUT_NAME ${_lynx_static_output_name}
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
    INTERPROCEDURAL_OPTIMIZATION OFF
    UNITY_BUILD OFF
)

target_include_directories(lynx
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_definitions(lynx PUBLIC LYNX_STATIC)
target_compile_options(lynx PRIVATE ${LYNX_COMMON_CXX_FLAGS} ${LYNX_SANITIZER_FLAGS})
if(LYNX_SANITIZER_FLAGS)
    target_link_options(lynx PUBLIC ${LYNX_SANITIZER_FLAGS})
endif()

if(LYNX_BUILD_SHARED)
    add_library(lynx_shared SHARED)
    add_library(lynx::lynx_shared ALIAS lynx_shared)
    set_target_properties(lynx_shared PROPERTIES
        OUTPUT_NAME lynx
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON
        INTERPROCEDURAL_OPTIMIZATION OFF
        WINDOWS_EXPORT_ALL_SYMBOLS OFF
        UNITY_BUILD OFF
    )
    target_include_directories(lynx_shared
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_definitions(lynx_shared PRIVATE LYNX_BUILD_DLL)
    target_compile_options(lynx_shared PRIVATE ${LYNX_COMMON_CXX_FLAGS} ${LYNX_SANITIZER_FLAGS})
    if(LYNX_SANITIZER_FLAGS)
        target_link_options(lynx_shared PUBLIC ${LYNX_SANITIZER_FLAGS})
    endif()
endif()

# Per-TU ISA registration helper (parsed directly by tests/audit_isa.py).
function(lynx_add_sources)
    cmake_parse_arguments(ARG "" "ISA" "" ${ARGN})
    if(NOT ARG_ISA)
        set(ARG_ISA "BASELINE")
    endif()
    set(_flags "")
    if(ARG_ISA STREQUAL "BASELINE")
        set(_flags ${LYNX_BASELINE_FLAGS})
    elseif(ARG_ISA STREQUAL "SCALAR")
        set(_flags ${LYNX_SCALAR_FLAGS})
    elseif(ARG_ISA STREQUAL "SSSE3")
        set(_flags ${LYNX_SSSE3_FLAGS})
    elseif(ARG_ISA STREQUAL "AVX2")
        set(_flags ${LYNX_AVX2_FLAGS})
    elseif(ARG_ISA STREQUAL "AVX2_GFNI")
        set(_flags ${LYNX_AVX2_GFNI_FLAGS})
    elseif(ARG_ISA STREQUAL "AVX512")
        set(_flags ${LYNX_AVX512_FLAGS})
    elseif(ARG_ISA STREQUAL "AVX512_GFNI")
        set(_flags ${LYNX_AVX512_GFNI_FLAGS})
    elseif(ARG_ISA STREQUAL "NEON")
        set(_flags ${LYNX_NEON_FLAGS})
    else()
        message(FATAL_ERROR "Unknown LYNX ISA tier: ${ARG_ISA}")
    endif()

    foreach(_src IN LISTS ARG_UNPARSED_ARGUMENTS)
        target_sources(lynx PRIVATE "${_src}")
        if(TARGET lynx_shared)
            target_sources(lynx_shared PRIVATE "${_src}")
        endif()
        set_source_files_properties("${_src}" PROPERTIES
            SKIP_UNITY_BUILD_INCLUSION ON
        )
        if(_flags)
            set_source_files_properties("${_src}" PROPERTIES
                COMPILE_OPTIONS "${_flags}"
            )
        endif()
    endforeach()
endfunction()

# Baseline library translation units
lynx_add_sources(ISA BASELINE
    src/core/lynx_cpu.cpp
    src/core/lynx_alloc.cpp
    src/wire/lynx_wire.cpp
    src/io/lynx_io_coalescer.cpp
    src/integrity/lynx_sha256.cpp
    src/api/lynx_api.cpp
)

include(cmake/kernels.cmake)
include(cmake/c_api.cmake)
include(cmake/track_clay.cmake OPTIONAL)
include(cmake/track_cyclic.cmake OPTIONAL)
include(cmake/track_lrc.cmake OPTIONAL)
include(cmake/track_bench.cmake OPTIONAL)

# ----------------------------------------------------------------------------
# Unit, ABI & API Tests (CTest)
# ----------------------------------------------------------------------------
if(LYNX_BUILD_TESTS)
    # 1. Pure C11 ABI layout, zero-padding, 47/47 _Generic pins & SHA-256 fixtures
    add_executable(test_abi_layout tests/test_abi_layout.c)
    set_target_properties(test_abi_layout PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
    )
    target_include_directories(test_abi_layout PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(test_abi_layout PRIVATE LYNX_ABI_BUILD_MAIN)
    target_compile_options(test_abi_layout PRIVATE ${LYNX_COMMON_C_FLAGS} ${LYNX_SANITIZER_FLAGS})
    if(NOT MSVC)
        target_compile_options(test_abi_layout PRIVATE -Wpadded -Wstrict-prototypes -Wmissing-prototypes -Wundef)
    endif()
    if(LYNX_SANITIZER_FLAGS)
        target_link_options(test_abi_layout PRIVATE ${LYNX_SANITIZER_FLAGS})
    endif()
    add_test(NAME test_abi_layout COMMAND test_abi_layout)

    # 2. Standalone C++20 ABI, RAII, dangling-ref & mocked overlap/transactional tests
    add_executable(test_abi_cpp tests/test_abi_cpp.cpp)
    set_target_properties(test_abi_cpp PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
    )
    target_include_directories(test_abi_cpp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(test_abi_cpp PRIVATE LYNX_ABI_BUILD_MAIN)
    target_compile_options(test_abi_cpp PRIVATE ${LYNX_COMMON_CXX_FLAGS} ${LYNX_SANITIZER_FLAGS})
    if(NOT MSVC)
        target_compile_options(test_abi_cpp PRIVATE -Wpadded -Wold-style-cast -Wundef)
    endif()
    if(LYNX_SANITIZER_FLAGS)
        target_link_options(test_abi_cpp PRIVATE ${LYNX_SANITIZER_FLAGS})
    endif()
    add_test(NAME test_abi_cpp COMMAND test_abi_cpp)

    # 3. Real linked pure-C11 consumer verifying ALL 47/47 exported symbols (static + shared)
    add_executable(test_a0_c_static tests/test_a0_c_consumer.c)
    set_target_properties(test_a0_c_static PROPERTIES
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
    )
    target_link_libraries(test_a0_c_static PRIVATE lynx::lynx)
    target_compile_options(test_a0_c_static PRIVATE ${LYNX_COMMON_C_FLAGS} ${LYNX_SANITIZER_FLAGS})
    if(NOT MSVC)
        target_compile_options(test_a0_c_static PRIVATE -Wstrict-prototypes -Wmissing-prototypes -Wundef)
    endif()
    if(LYNX_SANITIZER_FLAGS)
        target_link_options(test_a0_c_static PRIVATE ${LYNX_SANITIZER_FLAGS})
    endif()
    add_test(NAME test_a0_c_static COMMAND test_a0_c_static)

    if(TARGET lynx_shared)
        add_executable(test_a0_c_shared tests/test_a0_c_consumer.c)
        set_target_properties(test_a0_c_shared PROPERTIES
            C_STANDARD 11
            C_STANDARD_REQUIRED ON
            C_EXTENSIONS OFF
            INTERPROCEDURAL_OPTIMIZATION OFF
        )
        target_link_libraries(test_a0_c_shared PRIVATE lynx::lynx_shared)
        target_compile_options(test_a0_c_shared PRIVATE ${LYNX_COMMON_C_FLAGS} ${LYNX_SANITIZER_FLAGS})
        if(NOT MSVC)
            target_compile_options(test_a0_c_shared PRIVATE -Wstrict-prototypes -Wmissing-prototypes -Wundef)
        endif()
        if(LYNX_SANITIZER_FLAGS)
            target_link_options(test_a0_c_shared PRIVATE ${LYNX_SANITIZER_FLAGS})
        endif()
        add_test(NAME test_a0_c_shared COMMAND test_a0_c_shared)
    endif()

    # 4. Real linked C++20 API consumer exercising lynx.hpp against compiled library
    add_executable(test_a0_api tests/test_a0_api.cpp)
    set_target_properties(test_a0_api PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
    )
    if(TARGET lynx_shared)
        target_link_libraries(test_a0_api PRIVATE lynx::lynx_shared)
    else()
        target_link_libraries(test_a0_api PRIVATE lynx::lynx)
    endif()
    target_compile_options(test_a0_api PRIVATE ${LYNX_COMMON_CXX_FLAGS} ${LYNX_SANITIZER_FLAGS})
    if(NOT MSVC)
        target_compile_options(test_a0_api PRIVATE -Wold-style-cast -Wundef)
    endif()
    if(LYNX_SANITIZER_FLAGS)
        target_link_options(test_a0_api PRIVATE ${LYNX_SANITIZER_FLAGS})
    endif()
    add_test(NAME test_a0_api COMMAND test_a0_api)

    # 5. Synthetic CPUID qualification & per-tier ISA mask unit tests (static link)
    add_executable(test_a0_cpu tests/test_a0_cpu.cpp)
    set_target_properties(test_a0_cpu PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
    )
    target_include_directories(test_a0_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_a0_cpu PRIVATE lynx::lynx)
    target_compile_options(test_a0_cpu PRIVATE ${LYNX_COMMON_CXX_FLAGS} ${LYNX_SANITIZER_FLAGS})
    if(NOT MSVC)
        target_compile_options(test_a0_cpu PRIVATE -Wold-style-cast -Wundef)
    endif()
    if(LYNX_SANITIZER_FLAGS)
        target_link_options(test_a0_cpu PRIVATE ${LYNX_SANITIZER_FLAGS})
    endif()
    add_test(NAME test_a0_cpu COMMAND test_a0_cpu)

    # 6. A1: 7-ISA GF(2^8) & GF(2^16) differential kernel tests (static link)
    add_executable(test_a1_kernels tests/test_a1_kernels.cpp)
    set_target_properties(test_a1_kernels PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
    )
    target_include_directories(test_a1_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_a1_kernels PRIVATE lynx::lynx)
    target_compile_options(test_a1_kernels PRIVATE ${LYNX_COMMON_CXX_FLAGS} ${LYNX_SANITIZER_FLAGS})
    if(NOT MSVC)
        target_compile_options(test_a1_kernels PRIVATE -Wold-style-cast -Wundef)
    endif()
    if(LYNX_SANITIZER_FLAGS)
        target_link_options(test_a1_kernels PRIVATE ${LYNX_SANITIZER_FLAGS})
    endif()
    add_test(NAME test_a1_kernels COMMAND test_a1_kernels)

    # 7. A2: 4 KiB-aligned 3-level I/O coalescer unit tests (static link)
    add_executable(test_a2_io tests/test_a2_io.cpp)
    set_target_properties(test_a2_io PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
    )
    target_include_directories(test_a2_io PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_a2_io PRIVATE lynx::lynx)
    target_compile_options(test_a2_io PRIVATE ${LYNX_COMMON_CXX_FLAGS} ${LYNX_SANITIZER_FLAGS})
    if(NOT MSVC)
        target_compile_options(test_a2_io PRIVATE -Wold-style-cast -Wundef)
    endif()
    if(LYNX_SANITIZER_FLAGS)
        target_link_options(test_a2_io PRIVATE ${LYNX_SANITIZER_FLAGS})
    endif()
    add_test(NAME test_a2_io COMMAND test_a2_io)

    # 8. A3: Portable SHA-256 KATs & Verify-Then-Commit integrity tests (static link)
    add_executable(test_a3_integrity tests/test_a3_integrity.cpp)
    set_target_properties(test_a3_integrity PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
    )
    target_include_directories(test_a3_integrity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_a3_integrity PRIVATE lynx::lynx)
    target_compile_options(test_a3_integrity PRIVATE ${LYNX_COMMON_CXX_FLAGS} ${LYNX_SANITIZER_FLAGS})
    if(NOT MSVC)
        target_compile_options(test_a3_integrity PRIVATE -Wold-style-cast -Wundef)
    endif()
    if(LYNX_SANITIZER_FLAGS)
        target_link_options(test_a3_integrity PRIVATE ${LYNX_SANITIZER_FLAGS})
    endif()
    add_test(NAME test_a3_integrity COMMAND test_a3_integrity)
endif()

# ----------------------------------------------------------------------------
# Install Rules & CMake Package Config (<lynx/lynx.h>, <lynx/lynx.hpp>, lynx::)
# ----------------------------------------------------------------------------
if(LYNX_INSTALL)
    set(_lynx_install_targets lynx)
    if(TARGET lynx_shared)
        list(APPEND _lynx_install_targets lynx_shared)
    endif()
    install(TARGETS ${_lynx_install_targets}
        EXPORT lynxTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
    install(FILES
        include/lynx/lynx.h
        include/lynx/lynx.hpp
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/lynx
    )
    install(EXPORT lynxTargets
        FILE lynxTargets.cmake
        NAMESPACE lynx::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/lynx
    )
    configure_package_config_file(
        cmake/lynxConfig.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/lynxConfig.cmake"
        INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/lynx"
    )
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/lynxConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/lynxConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/lynxConfigVersion.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/lynx
    )
endif()
