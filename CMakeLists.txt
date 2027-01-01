cmake_minimum_required(VERSION 3.22)

project(lynx
    VERSION 2.1.0
    DESCRIPTION "Lynx: Storage-Native Erasure Coding Library with Explicit Physical I/O Scheduling"
    LANGUAGES C CXX
)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CheckCXXCompilerFlag)
include(CTest)

option(LYNX_BUILD_TESTS "Build Lynx ABI, unit, and C/C++ API verification tests" ${PROJECT_IS_TOP_LEVEL})
option(LYNX_BUILD_SHARED "Build liblynx shared library with strict 40-symbol export map" ON)
option(LYNX_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ${PROJECT_IS_TOP_LEVEL})
option(LYNX_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(LYNX_BUILD_FUZZERS "Build Clang libFuzzer targets (fuzz/fuzz_lynx_*.cpp) with ASan+UBSan" OFF)
option(LYNX_INSTALL "Enable CMake install targets" ON)
if(ANDROID)
    set(_lynx_default_android_16k ON)
else()
    set(_lynx_default_android_16k OFF)
endif()
option(LYNX_ANDROID_16K_PAGES
    "Enforce Android 15+ >=16 KiB ELF PT_LOAD segment alignment (16 KiB on Android/x86-64/armhf, 64 KiB on Linux ARM64)"
    ${_lynx_default_android_16k})
option(LYNX_WASM_SIMD128 "Enable WebAssembly SIMD128 (-msimd128) kernels on wasm32 targets" ON)
option(LYNX_WASM_RELAXED_SIMD "Enable WebAssembly Relaxed SIMD (i8x16.relaxed_swizzle) for masked nibble lookups on wasm32" OFF)
set(LYNX_PGO_MODE "OFF" CACHE STRING
    "Deterministic Multi-ISA -fno-lto PGO mode: OFF, GENERATE (or GEN), or USE")
set_property(CACHE LYNX_PGO_MODE PROPERTY STRINGS OFF GENERATE GEN USE)
set(LYNX_PGO_DIR "${CMAKE_BINARY_DIR}/pgo_data" CACHE PATH
    "Directory for GCC .gcda or Clang .profraw/merged.profdata PGO profiles")
set(LYNX_PGO_PROFILE "" CACHE FILEPATH
    "Optional explicit Clang .profdata file for LYNX_PGO_MODE=USE (defaults to ${LYNX_PGO_DIR}/merged.profdata)")
option(LYNX_PGO_EXCLUDE_ZMM_LEAVES
    "Exclude AVX-512 / AVX-512+GFNI ZMM leaf TUs from PGO instrumentation/use (prevents PGO ZMM stack spills)" ON)
option(LYNX_BUILD_PGO_TRAIN
    "Build the deterministic multi-ISA PGO trainer (tools/pgo_train_lynx.cpp)" OFF)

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
if("${_lynx_proc_raw}" STREQUAL "" AND CMAKE_SYSTEM_NAME MATCHES "^(iOS|tvOS|watchOS|visionOS)$")
    set(_lynx_proc_raw "arm64")
endif()
string(TOLOWER "${_lynx_proc_raw}" _lynx_proc)
include(CheckCXXSourceCompiles)
# Compile-only probe: iOS/Android cross builds may be unable to link an executable.
function(lynx_check_cxx_compiles _src _var)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    check_cxx_source_compiles("${_src}" ${_var})
endfunction()
if(_lynx_multi_arch)
    message(FATAL_ERROR
        "Lynx uses per-file ISA flags and needs one architecture per build tree. Configure each "
        "CMAKE_OSX_ARCHITECTURES value separately, then combine with lipo or an XCFramework.")
endif()
if(NOT MSVC AND CMAKE_SIZEOF_VOID_P EQUAL 8 AND
   NOT _lynx_proc MATCHES "^(x86_64|x86_64h|amd64|x64|aarch64|arm64|arm64e)$")
    lynx_check_cxx_compiles("
        #if !defined(__aarch64__)
        #error not aarch64
        #endif
        int lynx_arch_probe() { return 0; }
    " LYNX_TARGET_IS_AARCH64)
    if(LYNX_TARGET_IS_AARCH64)
        set(_lynx_proc "aarch64")
    else()
        lynx_check_cxx_compiles("
            #if !defined(__x86_64__)
            #error not x86_64
            #endif
            int lynx_arch_probe_x86() { return 0; }
        " LYNX_TARGET_IS_X86_64)
        if(LYNX_TARGET_IS_X86_64)
            set(_lynx_proc "x86_64")
        endif()
    endif()
endif()

set(LYNX_ARCH_X86_64 OFF)
set(LYNX_ARCH_ARM64 OFF)
set(LYNX_ARCH_WASM32 OFF)
if(NOT _lynx_multi_arch)
    if((EMSCRIPTEN OR _lynx_proc MATCHES "^(wasm32|wasm)$") AND CMAKE_SIZEOF_VOID_P EQUAL 4)
        set(LYNX_ARCH_WASM32 ON)
        set(LYNX_BUILD_SHARED OFF)
        set(CMAKE_C_OUTPUT_EXTENSION ".o")
        set(CMAKE_CXX_OUTPUT_EXTENSION ".o")
        set(CMAKE_STATIC_LIBRARY_PREFIX "lib")
        set(CMAKE_STATIC_LIBRARY_SUFFIX ".a")
    elseif(_lynx_proc MATCHES "^(x86_64|x86_64h|amd64|x64)$" AND CMAKE_SIZEOF_VOID_P EQUAL 8)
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

    # Inline Armv8-A atomics in the library and C++ test consumers (including
    # ParallelExecutor) so libgcc outline helpers cannot introduce LSE/PAC/BTI.
    if(LYNX_ARCH_ARM64 AND NOT APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        list(APPEND LYNX_COMMON_CXX_FLAGS -mno-outline-atomics)
    endif()

    if(LYNX_BUILD_FUZZERS)
        if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            message(FATAL_ERROR "LYNX_BUILD_FUZZERS=ON requires Clang (-fsanitize=fuzzer)")
        endif()
        set(LYNX_SANITIZER_FLAGS
            -fsanitize=fuzzer-no-link,address,undefined
            -fno-omit-frame-pointer
            -fno-sanitize-recover=all
        )
    elseif(LYNX_ENABLE_SANITIZERS)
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

set(_lynx_x86_shani_flags
    -march=x86-64
    -mtune=generic
    -msse3
    -mssse3
    -msha
    -mno-sse4.1
    -mno-sse4.2
    -mno-pclmul
    -mno-vpclmulqdq
    -mno-aes
    -mno-vaes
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
    list(APPEND _lynx_x86_shani_flags -mno-sse2avx)
    list(APPEND _lynx_x86_ssse3_flags -mno-sse2avx)
    set(_lynx_no_vec_flags -fno-tree-vectorize -fno-tree-slp-vectorize)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set(_lynx_no_vec_flags -fno-vectorize -fno-slp-vectorize)
endif()

set(LYNX_BASELINE_FLAGS "")
set(LYNX_SCALAR_FLAGS "")
set(LYNX_X86_SHANI_FLAGS "")
set(LYNX_SSSE3_FLAGS "")
set(LYNX_AVX2_FLAGS "")
set(LYNX_AVX2_GFNI_FLAGS "")
set(LYNX_AVX512_FLAGS "")
set(LYNX_AVX512_GFNI_FLAGS "")
set(LYNX_NEON_FLAGS "")
set(LYNX_ARM_PMULL_FLAGS "")
set(LYNX_ARM_SHA2_FLAGS "")
set(LYNX_ARM_SHA3_FLAGS "")
set(LYNX_WASM_SIMD128_FLAGS "")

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
                "LYNX_X86_SHANI_FLAGS;_lynx_x86_shani_flags"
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
            set(LYNX_BASELINE_FLAGS /clang:-mcpu=generic /clang:-march=armv8-a+nosve /clang:-mgeneral-regs-only)
            set(LYNX_SCALAR_FLAGS
                /clang:-mcpu=generic
                /clang:-march=armv8-a+nosve
                /clang:-mgeneral-regs-only
                /clang:-fno-vectorize
                /clang:-fno-slp-vectorize
            )
            set(LYNX_NEON_FLAGS /clang:-mcpu=generic /clang:-march=armv8-a+simd+nosve+nosha3+nocrypto)
            set(LYNX_ARM_PMULL_FLAGS /clang:-mcpu=generic /clang:-march=armv8-a+simd+crypto+nosha3+nosve)
            set(LYNX_ARM_SHA2_FLAGS /clang:-mcpu=generic /clang:-march=armv8-a+sha2)
            set(LYNX_ARM_SHA3_FLAGS /clang:-mcpu=generic /clang:-march=armv8-a+sha3)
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
        set(LYNX_X86_SHANI_FLAGS ${_lynx_x86_shani_flags})
        set(LYNX_SSSE3_FLAGS ${_lynx_x86_ssse3_flags})
        set(LYNX_AVX2_FLAGS ${_lynx_x86_avx2_flags})
        set(LYNX_AVX2_GFNI_FLAGS ${_lynx_x86_avx2_gfni_flags})
        set(LYNX_AVX512_FLAGS ${_lynx_x86_avx512_flags})
        set(LYNX_AVX512_GFNI_FLAGS ${_lynx_x86_avx512_gfni_flags})
    elseif(LYNX_ARCH_ARM64)
        set(LYNX_BASELINE_FLAGS -mcpu=generic -march=armv8-a+nosve -mgeneral-regs-only)
        set(LYNX_SCALAR_FLAGS -mcpu=generic -march=armv8-a+nosve -mgeneral-regs-only ${_lynx_no_vec_flags})
        set(LYNX_NEON_FLAGS -mcpu=generic -march=armv8-a+simd+nosve+nosha3+nocrypto)
        set(LYNX_ARM_PMULL_FLAGS -mcpu=generic -march=armv8-a+simd+crypto+nosha3+nosve)
        set(LYNX_ARM_SHA2_FLAGS -mcpu=generic -march=armv8-a+sha2)
        set(LYNX_ARM_SHA3_FLAGS -mcpu=generic -march=armv8-a+sha3)
    elseif(LYNX_ARCH_WASM32)
        set(LYNX_BASELINE_FLAGS -mno-simd128 -mno-relaxed-simd)
        set(LYNX_SCALAR_FLAGS -mno-simd128 -mno-relaxed-simd ${_lynx_no_vec_flags})
        if(LYNX_WASM_RELAXED_SIMD)
            set(LYNX_WASM_SIMD128_FLAGS -msimd128 -mrelaxed-simd)
        else()
            set(LYNX_WASM_SIMD128_FLAGS -msimd128 -mno-relaxed-simd)
        endif()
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
    if(UNIX AND NOT APPLE)
        target_link_options(lynx_shared PRIVATE "LINKER:-z,relro,-z,now")
    endif()
    if(ANDROID)
        include(CheckLinkerFlag)
        check_linker_flag(CXX "LINKER:-z,max-page-size=16384" LYNX_LINKER_SUPPORTS_16K_PAGES)
        if(LYNX_LINKER_SUPPORTS_16K_PAGES)
            target_link_options(lynx_shared PRIVATE "LINKER:-z,max-page-size=16384")
        else()
            message(FATAL_ERROR "Android shared builds require a linker supporting 16 KiB pages")
        endif()
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        # 64 KiB (0x10000) on Linux AArch64 is a multiple of 4 KiB (Pi 3/4), 16 KiB
        # (Pi 5 kernel_2712), AND 64 KiB (Grace/RHEL 64K kernels); shrinking to 16 KiB
        # breaks 64 KiB AArch64 Linux kernels.
        set(_lynx_linux_page_size 16384)
        if(LYNX_ARCH_ARM64)
            set(_lynx_linux_page_size 65536)
        endif()
        include(CheckLinkerFlag)
        check_linker_flag(CXX "LINKER:-z,max-page-size=${_lynx_linux_page_size}" LYNX_LINKER_SUPPORTS_PAGE_ALIGN)
        if(LYNX_LINKER_SUPPORTS_PAGE_ALIGN)
            target_link_options(lynx_shared PRIVATE "LINKER:-z,max-page-size=${_lynx_linux_page_size}")
        endif()
    elseif(LYNX_ANDROID_16K_PAGES AND UNIX AND NOT APPLE)
        target_link_options(lynx_shared PRIVATE "LINKER:-z,max-page-size=16384")
    endif()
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
    elseif(ARG_ISA STREQUAL "X86_SHANI")
        set(_flags ${LYNX_X86_SHANI_FLAGS})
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
    elseif(ARG_ISA STREQUAL "ARM_PMULL")
        set(_flags ${LYNX_ARM_PMULL_FLAGS})
    elseif(ARG_ISA STREQUAL "ARM_SHA2")
        set(_flags ${LYNX_ARM_SHA2_FLAGS})
    elseif(ARG_ISA STREQUAL "ARM_SHA3")
        set(_flags ${LYNX_ARM_SHA3_FLAGS})
    elseif(ARG_ISA STREQUAL "NEON")
        set(_flags ${LYNX_NEON_FLAGS})
    elseif(ARG_ISA STREQUAL "WASM_SIMD128")
        set(_flags ${LYNX_WASM_SIMD128_FLAGS})
    else()
        message(FATAL_ERROR "Unknown LYNX ISA tier: ${ARG_ISA}")
    endif()

    foreach(_src IN LISTS ARG_UNPARSED_ARGUMENTS)
        target_sources(lynx PRIVATE "${_src}")
        if(TARGET lynx_shared)
            target_sources(lynx_shared PRIVATE "${_src}")
        endif()
        set_property(GLOBAL APPEND PROPERTY _LYNX_PGO_ALL_SOURCES "${_src}")
        if(ARG_ISA STREQUAL "AVX512" OR ARG_ISA STREQUAL "AVX512_GFNI")
            set_property(GLOBAL APPEND PROPERTY _LYNX_PGO_AVX512_SOURCES "${_src}")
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

include(cmake/alloc_wrap.cmake)
include(cmake/kernels.cmake)
include(cmake/c_api.cmake)
include(cmake/track_clay.cmake OPTIONAL)
include(cmake/track_clay_r6.cmake OPTIONAL)
include(cmake/track_cyclic.cmake OPTIONAL)
include(cmake/track_lrc.cmake OPTIONAL)
include(cmake/track_bench.cmake OPTIONAL)
if(LYNX_BUILD_FUZZERS)
    include(cmake/fuzz.cmake)
endif()

# ----------------------------------------------------------------------------
# Unit, ABI & API Tests (CTest)
# ----------------------------------------------------------------------------
if(LYNX_BUILD_TESTS)
    # 1. Pure C11 ABI layout, wire offsets and 40/40 _Generic pins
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

    # 3. Real linked pure-C11 consumer verifying the v2 shard API (static + shared)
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
    find_package(Threads REQUIRED)
    target_link_libraries(test_a0_api PRIVATE Threads::Threads)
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
    target_include_directories(test_a1_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/tests)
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
    add_executable(test_a3_integrity tests/test_a3_integrity.cpp tests/integrity/sha256_test_helpers.cpp)
    set_target_properties(test_a3_integrity PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
    )
    target_include_directories(test_a3_integrity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(test_a3_integrity PRIVATE lynx::lynx)
    target_compile_options(test_a3_integrity PRIVATE ${LYNX_COMMON_CXX_FLAGS} ${LYNX_SANITIZER_FLAGS})
    if(NOT MSVC)
        target_compile_options(test_a3_integrity PRIVATE -Wold-style-cast -Wundef)
    endif()
    if(LYNX_SANITIZER_FLAGS)
        target_link_options(test_a3_integrity PRIVATE ${LYNX_SANITIZER_FLAGS})
    endif()
    if((CMAKE_SYSTEM_NAME STREQUAL "Linux" OR ANDROID)
       AND CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$"
       AND NOT LYNX_ENABLE_SANITIZERS
       AND NOT LYNX_BUILD_FUZZERS
       AND NOT "${CMAKE_CXX_FLAGS} ${CMAKE_EXE_LINKER_FLAGS}" MATCHES "-fsanitize=")
        target_compile_definitions(test_a3_integrity PRIVATE LYNX_TEST_WRAP_SCALAR_AUDIT=1)
        target_link_options(test_a3_integrity PRIVATE
            -Wl,--wrap=_ZN13lynx_internal15detect_host_isaEv
            -Wl,--wrap=_ZN13lynx_internal19active_kernel_tableEv
            -Wl,--wrap=_ZN13lynx_internal13x86_has_shaniEv
            -Wl,--wrap=_ZN13lynx_internal12arm_has_sha2Ev
        )
    endif()
    add_test(NAME test_a3_integrity COMMAND test_a3_integrity)

    # 9. Wave-3 Universal Infrastructure: LX-308, LX-3 SIMD SHA-256, LX-MT (29/29) & 23-symbol zero-alloc wrap
    find_package(Threads REQUIRED)
    add_executable(test_wave3_infra
        tests/test_wave3_infra.cpp
        tests/clay/clay_test_reference.cpp
        tests/integrity/sha256_test_helpers.cpp
        tests/support/lynx_test_wrappers.cpp
    )
    set_target_properties(test_wave3_infra PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
    )
    target_include_directories(test_wave3_infra PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(test_wave3_infra PRIVATE lynx::lynx Threads::Threads)
    target_compile_options(test_wave3_infra PRIVATE ${LYNX_COMMON_CXX_FLAGS} ${LYNX_SANITIZER_FLAGS})
    if(NOT MSVC)
        target_compile_options(test_wave3_infra PRIVATE -Wold-style-cast -Wundef)
    endif()
    if(LYNX_SANITIZER_FLAGS)
        target_link_options(test_wave3_infra PRIVATE ${LYNX_SANITIZER_FLAGS})
    endif()
    if((CMAKE_SYSTEM_NAME STREQUAL "Linux" OR ANDROID) AND NOT LYNX_ENABLE_SANITIZERS AND NOT LYNX_BUILD_FUZZERS AND NOT "${CMAKE_CXX_FLAGS} ${CMAKE_EXE_LINKER_FLAGS}" MATCHES "-fsanitize=")
        target_compile_definitions(test_wave3_infra PRIVATE LYNX_BENCH_WRAP_ALLOC=1 LYNX_SANITIZERS_ACTIVE=0)
        lynx_wrap_allocations(test_wave3_infra)
    elseif(LYNX_ENABLE_SANITIZERS OR LYNX_BUILD_FUZZERS OR "${CMAKE_CXX_FLAGS} ${CMAKE_EXE_LINKER_FLAGS}" MATCHES "-fsanitize=")
        target_compile_definitions(test_wave3_infra PRIVATE LYNX_BENCH_WRAP_ALLOC=0 LYNX_SANITIZERS_ACTIVE=1)
    else()
        target_compile_definitions(test_wave3_infra PRIVATE LYNX_BENCH_WRAP_ALLOC=0 LYNX_SANITIZERS_ACTIVE=0)
    endif()
    add_test(NAME test_wave3_infra COMMAND test_wave3_infra)

    if(LYNX_ARCH_X86_64)
        target_compile_definitions(test_a3_integrity PRIVATE LYNX_HAS_SSSE3_KERNELS=1)
        if(LYNX_COMPILER_SUPPORTS_X86_SHANI)
            target_compile_definitions(test_a3_integrity PRIVATE LYNX_HAS_X86_SHANI=1)
            target_compile_definitions(test_wave3_infra PRIVATE LYNX_HAS_X86_SHANI=1)
        endif()
    endif()
    if(LYNX_ARCH_ARM64)
        target_compile_definitions(test_a0_cpu PRIVATE LYNX_HAS_NEON_KERNELS=1)
        if(LYNX_COMPILER_SUPPORTS_ARM_PMULL)
            target_compile_definitions(test_a0_cpu PRIVATE LYNX_HAS_ARM_PMULL=1)
        endif()
        if(LYNX_COMPILER_SUPPORTS_ARM_SHA3)
            target_compile_definitions(test_a0_cpu PRIVATE LYNX_HAS_ARM_SHA3=1)
        endif()
        target_compile_definitions(test_a3_integrity PRIVATE LYNX_HAS_NEON_KERNELS=1)
        if(LYNX_COMPILER_SUPPORTS_ARM_SHA2)
            target_compile_definitions(test_a3_integrity PRIVATE LYNX_HAS_ARM_SHA2=1)
        endif()
    endif()
    if(LYNX_ARCH_ARM64 AND (CMAKE_SYSTEM_NAME STREQUAL "Linux" OR ANDROID)
       AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        foreach(_test IN ITEMS test_a0_cpu test_a1_kernels test_a3_integrity test_clay_b1
                               test_clay_pair16 test_clay_r6 test_cyclic_c1 test_lrc_d0 test_lrc_wave6_mr)
            if(TARGET ${_test})
                target_sources(${_test} PRIVATE tests/arm_hwcap.cpp)
                target_link_options(${_test} PRIVATE -Wl,--wrap=getauxval)
                add_test(NAME ${_test}_base_neon COMMAND ${_test})
                set_tests_properties(${_test}_base_neon PROPERTIES ENVIRONMENT "LYNX_TEST_BASE_NEON=1")
                add_test(NAME ${_test}_arm_pmull COMMAND ${_test})
                set_tests_properties(${_test}_arm_pmull PROPERTIES ENVIRONMENT "LYNX_TEST_ARM_PMULL=1")
            endif()
        endforeach()
        foreach(_test IN ITEMS test_a0_cpu test_a1_kernels test_a3_integrity)
            add_test(NAME ${_test}_pi5 COMMAND ${_test})
            set_tests_properties(${_test}_pi5 PROPERTIES ENVIRONMENT "LYNX_TEST_PI5=1")
        endforeach()
    endif()
endif()

# ----------------------------------------------------------------------------
# Deterministic Multi-ISA -fno-lto PGO Configuration & PGO Trainer Target
#   - Zero added compiler/linker flags when LYNX_PGO_MODE=OFF (default).
#   - Strict -fno-lto per-TU ISA isolation; GCC (.gcda + -dumpbase) vs
#     Clang (.profraw / merged.profdata, zero GCC-only flags on Clang).
#   - LYNX_PGO_EXCLUDE_ZMM_LEAVES=ON (default) excludes AVX-512 ZMM leaves.
# ----------------------------------------------------------------------------
function(_lynx_disable_ipo_all_configs _tgt)
    set_target_properties("${_tgt}" PROPERTIES
        INTERPROCEDURAL_OPTIMIZATION OFF
        INTERPROCEDURAL_OPTIMIZATION_DEBUG OFF
        INTERPROCEDURAL_OPTIMIZATION_RELEASE OFF
        INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO OFF
        INTERPROCEDURAL_OPTIMIZATION_MINSIZEREL OFF
    )
    if(CMAKE_BUILD_TYPE)
        string(TOUPPER "${CMAKE_BUILD_TYPE}" _cfg_uc)
        set_target_properties("${_tgt}" PROPERTIES
            "INTERPROCEDURAL_OPTIMIZATION_${_cfg_uc}" OFF
        )
    endif()
endfunction()

string(TOUPPER "${LYNX_PGO_MODE}" _lynx_pgo_mode)
if(_lynx_pgo_mode STREQUAL "GEN")
    set(_lynx_pgo_mode "GENERATE")
endif()
if(NOT _lynx_pgo_mode MATCHES "^(OFF|GENERATE|USE)$")
    message(FATAL_ERROR
        "Invalid LYNX_PGO_MODE='${LYNX_PGO_MODE}'; expected OFF, GENERATE (or GEN), or USE")
endif()

if(LYNX_BUILD_PGO_TRAIN OR _lynx_pgo_mode STREQUAL "GENERATE")
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/pgo_train_lynx.cpp")
        message(FATAL_ERROR
            "pgo_train_lynx requested (LYNX_BUILD_PGO_TRAIN=${LYNX_BUILD_PGO_TRAIN}, LYNX_PGO_MODE=${_lynx_pgo_mode}) "
            "but '${CMAKE_CURRENT_SOURCE_DIR}/tools/pgo_train_lynx.cpp' is missing")
    endif()
    add_executable(pgo_train_lynx tools/pgo_train_lynx.cpp)
    set_target_properties(pgo_train_lynx PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
        UNITY_BUILD OFF
    )
    target_include_directories(pgo_train_lynx PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )
    target_link_libraries(pgo_train_lynx PRIVATE lynx::lynx)
    target_compile_options(pgo_train_lynx PRIVATE
        ${LYNX_COMMON_CXX_FLAGS}
        ${LYNX_BASELINE_FLAGS}
        ${LYNX_SANITIZER_FLAGS}
    )
    if(NOT MSVC)
        target_compile_options(pgo_train_lynx PRIVATE -Wold-style-cast -Wundef)
    endif()
    if(LYNX_SANITIZER_FLAGS)
        target_link_options(pgo_train_lynx PRIVATE ${LYNX_SANITIZER_FLAGS})
    endif()
endif()

if(NOT _lynx_pgo_mode STREQUAL "OFF")
    get_property(_lynx_is_multiconfig GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    if(_lynx_is_multiconfig)
        message(FATAL_ERROR
            "LYNX_PGO_MODE=${_lynx_pgo_mode} requires a single-config generator (e.g. Ninja or Unix Makefiles); "
            "multi-config generators share one LYNX_PGO_DIR across configs and collide profile data")
    endif()

    set(_lynx_pgo_is_gcc FALSE)
    set(_lynx_pgo_is_clang FALSE)
    if(MSVC)
        message(FATAL_ERROR
            "LYNX_PGO_MODE=${_lynx_pgo_mode} is supported only with GCC or Clang (not MSVC/clang-cl)")
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        set(_lynx_pgo_is_gcc TRUE)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|AppleClang)$")
        set(_lynx_pgo_is_clang TRUE)
    else()
        message(FATAL_ERROR
            "LYNX_PGO_MODE=${_lynx_pgo_mode} requires GCC or Clang (got CMAKE_CXX_COMPILER_ID='${CMAKE_CXX_COMPILER_ID}')")
    endif()

    set(_lynx_pgo_dir "")
    if(NOT "${LYNX_PGO_DIR}" STREQUAL "")
        set(_lynx_pgo_dir "${LYNX_PGO_DIR}")
        cmake_path(ABSOLUTE_PATH _lynx_pgo_dir BASE_DIRECTORY "${CMAKE_BINARY_DIR}" NORMALIZE)
    endif()
    set(_lynx_pgo_profile "")

    if(_lynx_pgo_mode STREQUAL "GENERATE")
        if("${_lynx_pgo_dir}" STREQUAL "")
            message(FATAL_ERROR
                "LYNX_PGO_MODE=GENERATE requires -DLYNX_PGO_DIR=<path>")
        endif()
        file(MAKE_DIRECTORY "${_lynx_pgo_dir}")
    elseif(_lynx_pgo_mode STREQUAL "USE")
        if(_lynx_pgo_is_gcc)
            if("${_lynx_pgo_dir}" STREQUAL "" OR NOT IS_DIRECTORY "${_lynx_pgo_dir}")
                message(FATAL_ERROR
                    "LYNX_PGO_MODE=USE (GCC) requires an existing -DLYNX_PGO_DIR=<dir> containing .gcda files (got '${_lynx_pgo_dir}')")
            endif()
            file(GLOB_RECURSE _lynx_pgo_gcda_files CONFIGURE_DEPENDS "${_lynx_pgo_dir}/*.gcda")
            if(NOT _lynx_pgo_gcda_files)
                message(FATAL_ERROR
                    "LYNX_PGO_MODE=USE (GCC): no .gcda profile files found in '${_lynx_pgo_dir}'. "
                    "Run pgo_train_lynx from a LYNX_PGO_MODE=GENERATE build first.")
            endif()
        elseif(_lynx_pgo_is_clang)
            if(NOT "${LYNX_PGO_PROFILE}" STREQUAL "")
                set(_lynx_pgo_profile "${LYNX_PGO_PROFILE}")
                cmake_path(ABSOLUTE_PATH _lynx_pgo_profile BASE_DIRECTORY "${CMAKE_BINARY_DIR}" NORMALIZE)
            elseif(NOT "${_lynx_pgo_dir}" STREQUAL "")
                set(_lynx_pgo_profile "${_lynx_pgo_dir}/merged.profdata")
            else()
                message(FATAL_ERROR
                    "LYNX_PGO_MODE=USE (Clang) requires -DLYNX_PGO_DIR=<dir> (with merged.profdata) or -DLYNX_PGO_PROFILE=<file.profdata>")
            endif()
            if(NOT EXISTS "${_lynx_pgo_profile}" OR IS_DIRECTORY "${_lynx_pgo_profile}")
                message(FATAL_ERROR
                    "LYNX_PGO_MODE=USE (Clang): profile file not found: '${_lynx_pgo_profile}'. "
                    "Merge raw profiles first with: llvm-profdata-20 merge -output=\"${_lynx_pgo_profile}\" \"${_lynx_pgo_dir}\"/*.profraw")
            endif()
        endif()
    endif()

    get_property(_lynx_pgo_sources GLOBAL PROPERTY _LYNX_PGO_ALL_SOURCES)
    if(_lynx_pgo_sources)
        list(REMOVE_DUPLICATES _lynx_pgo_sources)
    endif()
    if(LYNX_PGO_EXCLUDE_ZMM_LEAVES)
        get_property(_lynx_pgo_avx512_sources GLOBAL PROPERTY _LYNX_PGO_AVX512_SOURCES)
        if(_lynx_pgo_avx512_sources)
            list(REMOVE_ITEM _lynx_pgo_sources ${_lynx_pgo_avx512_sources})
        endif()
    endif()

    set(_lynx_pgo_src_flags "")
    set(_lynx_pgo_runtime_link_flags "")
    set(_lynx_pgo_link_private_flags "")
    if(_lynx_pgo_is_gcc)
        if(_lynx_pgo_mode STREQUAL "GENERATE")
            set(_lynx_pgo_src_flags
                "-fprofile-generate=${_lynx_pgo_dir}"
                "-fprofile-update=atomic"
                "-fprofile-prefix-path=${CMAKE_BINARY_DIR}"
            )
            set(_lynx_pgo_runtime_link_flags "-fprofile-generate=${_lynx_pgo_dir}")
            set(_lynx_pgo_link_private_flags "-fno-lto" "${_lynx_pgo_runtime_link_flags}")
        else()
            set(_lynx_pgo_src_flags
                "-fprofile-use=${_lynx_pgo_dir}"
                "-fprofile-correction"
                "-fprofile-prefix-path=${CMAKE_BINARY_DIR}"
                "-Werror=missing-profile"
                "-Werror=coverage-mismatch"
                "-Wno-stringop-overflow"
            )
            set(_lynx_pgo_link_private_flags "-fno-lto")
        endif()
    elseif(_lynx_pgo_is_clang)
        if(_lynx_pgo_mode STREQUAL "GENERATE")
            set(_lynx_pgo_src_flags
                "-fprofile-instr-generate=${_lynx_pgo_dir}/%p_%m.profraw"
                "-fprofile-update=atomic"
            )
            set(_lynx_pgo_runtime_link_flags "-fprofile-instr-generate")
            set(_lynx_pgo_link_private_flags "-fno-lto" "${_lynx_pgo_runtime_link_flags}")
        else()
            set(_lynx_pgo_src_flags
                "-fprofile-instr-use=${_lynx_pgo_profile}"
                "-Werror=profile-instr-out-of-date"
            )
            set(_lynx_pgo_link_private_flags "-fno-lto")
        endif()
    endif()

    # Scope source PGO flags strictly to lynx and lynx_shared.
    set(_lynx_pgo_tgt_cond
        "$<OR:$<STREQUAL:$<TARGET_PROPERTY:NAME>,lynx>,$<STREQUAL:$<TARGET_PROPERTY:NAME>,lynx_shared>>"
    )
    set(_lynx_pgo_genex_flags "")
    foreach(_pgo_f IN LISTS _lynx_pgo_src_flags)
        list(APPEND _lynx_pgo_genex_flags
            "$<${_lynx_pgo_tgt_cond}:${_pgo_f}>"
        )
    endforeach()

    if(_lynx_pgo_is_gcc)
        foreach(_pgo_src IN LISTS _lynx_pgo_sources)
            set_property(SOURCE "${_pgo_src}" APPEND PROPERTY COMPILE_OPTIONS
                ${_lynx_pgo_genex_flags}
                "$<${_lynx_pgo_tgt_cond}:-dumpbase>"
                "$<${_lynx_pgo_tgt_cond}:${_pgo_src}>"
            )
            if(_lynx_pgo_mode STREQUAL "USE")
                string(REPLACE "/" "#" _lynx_gcda_rel "${_pgo_src}")
                set(_lynx_gcda_file "${_lynx_pgo_dir}/${_lynx_gcda_rel}.gcda")
                if(NOT EXISTS "${_lynx_gcda_file}" OR IS_DIRECTORY "${_lynx_gcda_file}")
                    message(FATAL_ERROR
                        "LYNX_PGO_MODE=USE (GCC): missing required profile '${_lynx_gcda_file}' for '${_pgo_src}'. "
                        "Run pgo_train_lynx from a LYNX_PGO_MODE=GENERATE build first.")
                endif()
                set_property(SOURCE "${_pgo_src}" APPEND PROPERTY
                    OBJECT_DEPENDS "${_lynx_gcda_file}"
                )
            endif()
        endforeach()
    else()
        set_property(SOURCE ${_lynx_pgo_sources} APPEND PROPERTY
            COMPILE_OPTIONS ${_lynx_pgo_genex_flags}
        )
        if(_lynx_pgo_mode STREQUAL "USE")
            set_property(SOURCE ${_lynx_pgo_sources} APPEND PROPERTY
                OBJECT_DEPENDS "${_lynx_pgo_profile}"
            )
        endif()
    endif()

    _lynx_disable_ipo_all_configs(lynx)
    target_compile_options(lynx PRIVATE -fno-lto)
    if(_lynx_pgo_mode STREQUAL "GENERATE")
        target_link_options(lynx INTERFACE
            "$<BUILD_INTERFACE:${_lynx_pgo_runtime_link_flags}>"
        )
    endif()
    if(TARGET lynx_shared)
        _lynx_disable_ipo_all_configs(lynx_shared)
        target_compile_options(lynx_shared PRIVATE -fno-lto)
        target_link_options(lynx_shared PRIVATE ${_lynx_pgo_link_private_flags})
    endif()
    foreach(_pgo_tgt IN ITEMS pgo_train_lynx lynx_bench_harness bench_adapter_lynx)
        if(TARGET "${_pgo_tgt}")
            _lynx_disable_ipo_all_configs("${_pgo_tgt}")
            target_compile_options("${_pgo_tgt}" PRIVATE -fno-lto)
            target_link_options("${_pgo_tgt}" PRIVATE -fno-lto)
        endif()
    endforeach()

    if(_lynx_pgo_is_gcc)
        message(STATUS "Lynx PGO: mode=${_lynx_pgo_mode} compiler=GNU dir=${_lynx_pgo_dir} exclude_zmm=${LYNX_PGO_EXCLUDE_ZMM_LEAVES}")
    else()
        if(_lynx_pgo_mode STREQUAL "GENERATE")
            message(STATUS "Lynx PGO: mode=GENERATE compiler=Clang dir=${_lynx_pgo_dir} exclude_zmm=${LYNX_PGO_EXCLUDE_ZMM_LEAVES}")
        else()
            message(STATUS "Lynx PGO: mode=USE compiler=Clang profile=${_lynx_pgo_profile} exclude_zmm=${LYNX_PGO_EXCLUDE_ZMM_LEAVES}")
        endif()
    endif()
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

    cmake_path(NORMAL_PATH CMAKE_INSTALL_LIBDIR OUTPUT_VARIABLE _lynx_libdir_norm)
    if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
        set(LYNX_PC_PREFIX "${CMAKE_INSTALL_PREFIX}")
        set(LYNX_PC_LIBDIR "${CMAKE_INSTALL_LIBDIR}")
    elseif(_lynx_libdir_norm MATCHES "^\\.\\.(/|$)")
        set(LYNX_PC_PREFIX "${CMAKE_INSTALL_PREFIX}")
        set(LYNX_PC_LIBDIR "\${exec_prefix}/${CMAKE_INSTALL_LIBDIR}")
    else()
        file(RELATIVE_PATH _lynx_pc_rel_prefix "/${_lynx_libdir_norm}/pkgconfig" "/")
        string(REGEX REPLACE "/+$" "" _lynx_pc_rel_prefix "${_lynx_pc_rel_prefix}")
        if(_lynx_pc_rel_prefix STREQUAL "")
            set(LYNX_PC_PREFIX "\${pcfiledir}")
        else()
            set(LYNX_PC_PREFIX "\${pcfiledir}/${_lynx_pc_rel_prefix}")
        endif()
        set(LYNX_PC_LIBDIR "\${exec_prefix}/${CMAKE_INSTALL_LIBDIR}")
    endif()
    if(IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
        set(LYNX_PC_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}")
    else()
        set(LYNX_PC_INCLUDEDIR "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}")
    endif()
    if(WIN32 AND NOT LYNX_BUILD_SHARED)
        set(LYNX_PC_LIBNAME "lynx_static")
    else()
        set(LYNX_PC_LIBNAME "lynx")
    endif()
    set(_lynx_pc_private_list "")
    if(NOT MSVC AND NOT LYNX_WASM32)
        set(_lynx_pc_has_cxx_rt FALSE)
        foreach(_imp_lib IN LISTS CMAKE_CXX_IMPLICIT_LINK_LIBRARIES)
            if(_imp_lib MATCHES "^(stdc\\+\\+|c\\+\\+|c\\+\\+abi|supc\\+\\+|m|pthread|atomic)$")
                list(APPEND _lynx_pc_private_list "-l${_imp_lib}")
                if(_imp_lib MATCHES "^(stdc\\+\\+|c\\+\\+)$")
                    set(_lynx_pc_has_cxx_rt TRUE)
                endif()
            endif()
        endforeach()
        if(NOT _lynx_pc_has_cxx_rt)
            if(APPLE)
                list(APPEND _lynx_pc_private_list "-lc++")
            elseif(UNIX OR MINGW)
                list(APPEND _lynx_pc_private_list "-lstdc++")
            endif()
        endif()
        if((UNIX AND NOT APPLE AND NOT ANDROID) OR MINGW)
            list(APPEND _lynx_pc_private_list "-lpthread")
        endif()
        if((UNIX AND NOT APPLE) OR MINGW)
            list(APPEND _lynx_pc_private_list "-lm")
        endif()
        list(REMOVE_DUPLICATES _lynx_pc_private_list)
    endif()
    string(JOIN " " LYNX_PC_LIBS_PRIVATE ${_lynx_pc_private_list})
    if(NOT TARGET lynx_shared AND LYNX_PC_LIBS_PRIVATE)
        set(LYNX_PC_RUNTIME " ${LYNX_PC_LIBS_PRIVATE}")
        set(LYNX_PC_LIBS_PRIVATE "")
    endif()
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/lynx.pc.in"
        "${CMAKE_CURRENT_BINARY_DIR}/lynx.pc"
        @ONLY
    )
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/lynx.pc"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
    )
endif()

# The extension flags belong only to the leaf. Keep the capability probe in the caller.
option(LYNX_SVE2 "Build optional Linux AArch64 SVE2 kernels" OFF)
if(LYNX_SVE2 AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    add_library(lynx_sve2 OBJECT src/lynx_sve2.cpp)
    set_target_properties(lynx_sve2 PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_options(lynx_sve2 PRIVATE -march=armv8-a+sve2+sha3+sve2-aes+sve2-bitperm
        -msve-vector-bits=scalable -fstack-usage -fvisibility=hidden -fno-exceptions -fno-rtti -fno-lto)
    set_property(SOURCE
        src/kernels/kernels_neon.cpp
        src/kernels/kernels_arm_sha3.cpp
        src/kernels/kernels_arm_pmull.cpp
        src/profiles/clay/clay_kernels_neon.cpp
        src/profiles/clay/clay_kernels_arm_sha3.cpp
        APPEND PROPERTY COMPILE_DEFINITIONS LYNX_SVE2=1)
    target_sources(lynx PRIVATE $<TARGET_OBJECTS:lynx_sve2>)
    if(TARGET lynx_shared)
        target_sources(lynx_shared PRIVATE $<TARGET_OBJECTS:lynx_sve2>)
    endif()
endif()
