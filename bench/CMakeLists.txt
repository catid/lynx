cmake_minimum_required(VERSION 3.22)

project(lynx_benchmarks
    VERSION 1.0.0
    DESCRIPTION "Standalone Track F build entry point for Lynx benchmark harness and competitor adapters"
    LANGUAGES C CXX
)

include(CTest)
find_package(Threads REQUIRED)

set(LYNX_BUILD_BENCHMARKS ON CACHE BOOL "Build Lynx dual-metric benchmark harness and competitor adapters" FORCE)

if(NOT LYNX_ISAL_ROOT AND DEFINED ENV{LYNX_ISAL_ROOT} AND NOT "$ENV{LYNX_ISAL_ROOT}" STREQUAL "")
    set(LYNX_ISAL_ROOT "$ENV{LYNX_ISAL_ROOT}" CACHE PATH
        "Prefix path to Intel ISA-L installation for 512-bit SIMD baselines" FORCE)
endif()

set(_lynx_bench_isal_hints "")
if(LYNX_ISAL_ROOT)
    list(APPEND _lynx_bench_isal_hints "${LYNX_ISAL_ROOT}")
endif()
find_library(LYNX_ISAL_LIBRARY NAMES isal HINTS ${_lynx_bench_isal_hints} PATH_SUFFIXES lib lib64)
find_path(LYNX_ISAL_INCLUDE_DIR NAMES isa-l/erasure_code.h erasure_code.h HINTS ${_lynx_bench_isal_hints} PATH_SUFFIXES include)

set(LYNX_LESS_DIR "$ENV{LYNX_LESS_DIR}" CACHE PATH
    "Optional path to patched adslabcuhk/less checkout (0db57f7a) for bench_adapter_less_official")
set(LYNX_GF_COMPLETE_ROOT "$ENV{LYNX_GF_COMPLETE_ROOT}" CACHE PATH
    "Optional prefix path to gf-complete installation (a6862d10) for bench_adapter_less_official")

if(NOT TARGET lynx::lynx)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/.." "${CMAKE_CURRENT_BINARY_DIR}/lynx_core")
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/../cmake/track_bench.cmake")

# Prefer static libisal.a when present under LYNX_ISAL_ROOT so standalone adapters are self-contained.
set(_lynx_isal_link_lib "${LYNX_ISAL_LIBRARY}")
if(LYNX_ISAL_ROOT AND EXISTS "${LYNX_ISAL_ROOT}/lib/libisal.a")
    set(_lynx_isal_link_lib "${LYNX_ISAL_ROOT}/lib/libisal.a")
endif()

function(_lynx_bench_attach_isal _tgt)
    if(TARGET ${_tgt} AND _lynx_isal_link_lib AND LYNX_ISAL_INCLUDE_DIR)
        target_compile_definitions(${_tgt} PRIVATE LYNX_BENCH_HAS_ISAL=1)
        if(EXISTS "${LYNX_ISAL_INCLUDE_DIR}/isa-l/erasure_code.h")
            target_compile_definitions(${_tgt} PRIVATE LYNX_ISAL_HEADER_SUBDIR=1)
        else()
            target_compile_definitions(${_tgt} PRIVATE LYNX_ISAL_HEADER_SUBDIR=0)
        endif()
        target_include_directories(${_tgt} PRIVATE "${LYNX_ISAL_INCLUDE_DIR}")
        target_link_libraries(${_tgt} PRIVATE "${_lynx_isal_link_lib}")
    endif()
endfunction()

_lynx_bench_attach_isal(bench_adapter_clay_ref)
_lynx_bench_attach_isal(bench_adapter_less_incidence)

# Standalone Ceph LRC (plugin=isa, 0x11D, 512-bit Intel ISA-L) adapter executable.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/adapters/bench_adapter_ceph_lrc.cpp" AND NOT TARGET bench_adapter_ceph_lrc)
    add_executable(bench_adapter_ceph_lrc "${CMAKE_CURRENT_SOURCE_DIR}/adapters/bench_adapter_ceph_lrc.cpp")
    set_target_properties(bench_adapter_ceph_lrc PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INTERPROCEDURAL_OPTIMIZATION OFF
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bench/adapters"
    )
    target_include_directories(bench_adapter_ceph_lrc PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/common")
    target_link_libraries(bench_adapter_ceph_lrc PRIVATE Threads::Threads)
    if(NOT MSVC)
        target_compile_options(bench_adapter_ceph_lrc PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
            -fno-exceptions -fno-rtti -fno-lto
            $<$<NOT:$<CONFIG:Debug>>:-O3>
            $<$<NOT:$<CONFIG:Debug>>:-DNDEBUG>
            $<$<NOT:$<CONFIG:Debug>>:-march=native>
        )
    endif()
    _lynx_bench_attach_isal(bench_adapter_ceph_lrc)
    if(BUILD_TESTING)
        add_test(NAME bench_smoke_ceph_lrc COMMAND bench_adapter_ceph_lrc --smoke)
    endif()
endif()

# Optional official adslabcuhk/less (0db57f7a, Apache-2.0) + ISA-L (w=8) + gf-complete (w=16) adapter.
set(_lynx_less_ec_dir "${LYNX_LESS_DIR}")
if(LYNX_LESS_DIR AND EXISTS "${LYNX_LESS_DIR}/src/ec-library/include/LESS.hh")
    set(_lynx_less_ec_dir "${LYNX_LESS_DIR}/src/ec-library")
endif()

if(_lynx_less_ec_dir
   AND EXISTS "${_lynx_less_ec_dir}/include/LESS.hh"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/adapters/bench_adapter_less_official.cpp"
   AND _lynx_isal_link_lib
   AND LYNX_ISAL_INCLUDE_DIR)
    find_library(LYNX_GF_COMPLETE_LIB NAMES gf_complete HINTS "${LYNX_GF_COMPLETE_ROOT}" PATH_SUFFIXES lib lib64)
    find_path(LYNX_GF_COMPLETE_INC NAMES gf_complete.h HINTS "${LYNX_GF_COMPLETE_ROOT}" PATH_SUFFIXES include)
    if(LYNX_GF_COMPLETE_LIB AND LYNX_GF_COMPLETE_INC)
        add_library(lynx_ext_less_c OBJECT
            "${_lynx_less_ec_dir}/src/galois.c"
            "${_lynx_less_ec_dir}/src/jerasure.c"
        )
        target_include_directories(lynx_ext_less_c PRIVATE
            "${_lynx_less_ec_dir}/include"
            "${LYNX_GF_COMPLETE_INC}"
        )
        if(NOT MSVC)
            target_compile_options(lynx_ext_less_c PRIVATE -O3 -DNDEBUG -march=native -w)
        endif()

        add_library(lynx_ext_less_cxx OBJECT
            "${_lynx_less_ec_dir}/src/Util.cc"
            "${_lynx_less_ec_dir}/src/ErasureCode.cc"
            "${_lynx_less_ec_dir}/src/RSCode.cc"
            "${_lynx_less_ec_dir}/src/LESS.cc"
        )
        set_target_properties(lynx_ext_less_cxx PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(lynx_ext_less_cxx PRIVATE
            "${_lynx_less_ec_dir}/include"
            "${LYNX_ISAL_INCLUDE_DIR}"
            "${LYNX_GF_COMPLETE_INC}"
        )
        if(NOT MSVC)
            target_compile_options(lynx_ext_less_cxx PRIVATE -O3 -DNDEBUG -march=native -w)
        endif()

        add_executable(bench_adapter_less_official
            "${CMAKE_CURRENT_SOURCE_DIR}/adapters/bench_adapter_less_official.cpp"
            $<TARGET_OBJECTS:lynx_ext_less_c>
            $<TARGET_OBJECTS:lynx_ext_less_cxx>
        )
        set_target_properties(bench_adapter_less_official PROPERTIES
            CXX_STANDARD 20
            CXX_STANDARD_REQUIRED ON
            CXX_EXTENSIONS OFF
            INTERPROCEDURAL_OPTIMIZATION OFF
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bench/adapters"
        )
        target_include_directories(bench_adapter_less_official PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/common"
            "${_lynx_less_ec_dir}/include"
            "${LYNX_ISAL_INCLUDE_DIR}"
            "${LYNX_GF_COMPLETE_INC}"
        )
        if(NOT MSVC)
            target_compile_options(bench_adapter_less_official PRIVATE
                -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror
                -O3 -DNDEBUG -march=native
            )
        endif()
        target_link_libraries(bench_adapter_less_official PRIVATE
            "${_lynx_isal_link_lib}"
            "${LYNX_GF_COMPLETE_LIB}"
            Threads::Threads
        )
        file(READ "${_lynx_less_ec_dir}/include/LESS.hh" _lynx_less_hh_txt)
        string(FIND "${_lynx_less_hh_txt}" "LYNX_LESS_PATCH4_PUBLIC" _lynx_less_p4_pos)
        if(NOT _lynx_less_p4_pos EQUAL -1)
            target_compile_definitions(bench_adapter_less_official PRIVATE LYNX_LESS_PATCH4_PUBLIC=1)
        endif()
        _lynx_bench_attach_isal(bench_adapter_less_official)
        if(BUILD_TESTING)
            add_test(NAME bench_smoke_less_official COMMAND bench_adapter_less_official --smoke)
        endif()
    endif()
endif()
