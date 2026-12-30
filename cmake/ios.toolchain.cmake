# Copyright (c) 2026 Christopher A. Taylor. All rights reserved.
# BSD-3-Clause License — see License.md.
#
# Self-contained iOS / iOS Simulator CMake toolchain for Lynx.
# Supported PLATFORM values:
#   - OS64            : iOS device (arm64, iphoneos)
#   - SIMULATORARM64  : iOS Simulator on Apple Silicon (arm64, iphonesimulator)
#   - SIMULATOR64     : iOS Simulator on Intel x86-64 (x86_64, iphonesimulator)

include_guard(GLOBAL)

if(NOT DEFINED PLATFORM)
    set(PLATFORM "OS64" CACHE STRING "Target Apple iOS platform (OS64, SIMULATORARM64, SIMULATOR64)")
endif()

if(NOT DEFINED DEPLOYMENT_TARGET)
    set(DEPLOYMENT_TARGET "14.0" CACHE STRING "Minimum iOS deployment target")
endif()

set(CMAKE_SYSTEM_NAME iOS)
set(CMAKE_OSX_DEPLOYMENT_TARGET "${DEPLOYMENT_TARGET}" CACHE STRING "iOS deployment target" FORCE)

if(PLATFORM STREQUAL "OS64")
    set(_lynx_ios_sdk "iphoneos")
    set(CMAKE_SYSTEM_PROCESSOR "arm64")
    set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "Target architecture" FORCE)
elseif(PLATFORM STREQUAL "SIMULATORARM64")
    set(_lynx_ios_sdk "iphonesimulator")
    set(CMAKE_SYSTEM_PROCESSOR "arm64")
    set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "Target architecture" FORCE)
elseif(PLATFORM STREQUAL "SIMULATOR64")
    set(_lynx_ios_sdk "iphonesimulator")
    set(CMAKE_SYSTEM_PROCESSOR "x86_64")
    set(CMAKE_OSX_ARCHITECTURES "x86_64" CACHE STRING "Target architecture" FORCE)
else()
    message(FATAL_ERROR "Unsupported PLATFORM='${PLATFORM}'. Expected OS64, SIMULATORARM64, or SIMULATOR64.")
endif()

execute_process(
    COMMAND xcrun --sdk ${_lynx_ios_sdk} --show-sdk-path
    OUTPUT_VARIABLE _lynx_ios_sdk_path
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _lynx_xcrun_rc
)
if(NOT _lynx_xcrun_rc EQUAL 0 OR "${_lynx_ios_sdk_path}" STREQUAL "")
    message(FATAL_ERROR "Failed to locate Apple SDK '${_lynx_ios_sdk}' via xcrun.")
endif()

set(CMAKE_OSX_SYSROOT "${_lynx_ios_sdk_path}" CACHE PATH "Apple SDK sysroot" FORCE)

execute_process(
    COMMAND xcrun --sdk ${_lynx_ios_sdk} --find clang
    OUTPUT_VARIABLE _lynx_ios_cc
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
execute_process(
    COMMAND xcrun --sdk ${_lynx_ios_sdk} --find clang++
    OUTPUT_VARIABLE _lynx_ios_cxx
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(EXISTS "${_lynx_ios_cc}")
    set(CMAKE_C_COMPILER "${_lynx_ios_cc}" CACHE FILEPATH "C compiler" FORCE)
endif()
if(EXISTS "${_lynx_ios_cxx}")
    set(CMAKE_CXX_COMPILER "${_lynx_ios_cxx}" CACHE FILEPATH "CXX compiler" FORCE)
endif()

set(CMAKE_XCODE_ATTRIBUTE_CODE_SIGNING_REQUIRED "NO" CACHE STRING "" FORCE)
set(CMAKE_XCODE_ATTRIBUTE_CODE_SIGNING_ALLOWED "NO" CACHE STRING "" FORCE)
set(CMAKE_XCODE_ATTRIBUTE_ENABLE_BITCODE "NO" CACHE STRING "" FORCE)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
set(CMAKE_FIND_ROOT_PATH "${_lynx_ios_sdk_path}")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
