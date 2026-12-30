#!/usr/bin/env bash
# Copyright (c) 2026 Christopher A. Taylor. All rights reserved.
# BSD-3-Clause License — see License.md.
#
# Build Lynx.xcframework for iOS (arm64) and iOS Simulator (arm64 + x86_64).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_ROOT="${BUILD_ROOT:-${REPO_ROOT}/build-ios}"
DEPLOYMENT_TARGET="${DEPLOYMENT_TARGET:-14.0}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}"

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "ERROR: scripts/build_ios_xcframework.sh requires macOS with Xcode command-line tools." >&2
    exit 1
fi

TOOLCHAIN="${REPO_ROOT}/cmake/ios.toolchain.cmake"

build_slice() {
    local platform="$1"
    local bdir="${BUILD_ROOT}/${platform}"
    echo "==> Configuring Lynx for iOS (${platform}, deployment=${DEPLOYMENT_TARGET})"
    cmake -S "${REPO_ROOT}" -B "${bdir}" \
        -DCMAKE_TOOLCHAIN_FILE="${TOOLCHAIN}" \
        -DPLATFORM="${platform}" \
        -DDEPLOYMENT_TARGET="${DEPLOYMENT_TARGET}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DLYNX_BUILD_SHARED=OFF \
        -DLYNX_BUILD_TESTS=OFF
    cmake --build "${bdir}" --config Release -j "${JOBS}"
}

build_slice "OS64"
build_slice "SIMULATORARM64"
build_slice "SIMULATOR64"

SIM_FAT_DIR="${BUILD_ROOT}/simulator-universal"
mkdir -p "${SIM_FAT_DIR}"
lipo -create \
    "${BUILD_ROOT}/SIMULATORARM64/liblynx.a" \
    "${BUILD_ROOT}/SIMULATOR64/liblynx.a" \
    -output "${SIM_FAT_DIR}/liblynx.a"

XCFRAMEWORK_OUT="${BUILD_ROOT}/Lynx.xcframework"
rm -rf "${XCFRAMEWORK_OUT}"
xcodebuild -create-xcframework \
    -library "${BUILD_ROOT}/OS64/liblynx.a" -headers "${REPO_ROOT}/include" \
    -library "${SIM_FAT_DIR}/liblynx.a" -headers "${REPO_ROOT}/include" \
    -output "${XCFRAMEWORK_OUT}"

echo "PASS: Created ${XCFRAMEWORK_OUT}"
