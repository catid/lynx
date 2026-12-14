cmake_minimum_required(VERSION 3.22)

project(lynx_benchmarks
    VERSION 1.0.0
    DESCRIPTION "Standalone Track F build entry point for Lynx benchmark harness and competitor adapters"
    LANGUAGES C CXX
)

include(CTest)

set(LYNX_BUILD_BENCHMARKS ON CACHE BOOL "Build Lynx dual-metric benchmark harness and competitor adapters" FORCE)

if(NOT TARGET lynx::lynx)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/.." "${CMAKE_CURRENT_BINARY_DIR}/lynx_core")
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/../cmake/track_bench.cmake")
