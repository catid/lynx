#!/usr/bin/env bash
# Copyright (c) 2026 Christopher A. Taylor. All rights reserved.
# BSD-3-Clause License — see License.md.
#
# Cross-build Lynx for Android ABIs (arm64-v8a, armeabi-v7a, x86_64) with
# mandatory Android 15+ 16 KiB ELF PT_LOAD alignment verification.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_ROOT="${BUILD_ROOT:-${REPO_ROOT}/build-android}"
ANDROID_PLATFORM="${ANDROID_PLATFORM:-android-24}"
ABIS="${ABIS:-arm64-v8a armeabi-v7a x86_64}"
JOBS="${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}"

find_ndk() {
    if [[ -n "${ANDROID_NDK_HOME:-}" && -d "${ANDROID_NDK_HOME}" ]]; then
        echo "${ANDROID_NDK_HOME}"
        return 0
    fi
    if [[ -n "${ANDROID_NDK_ROOT:-}" && -d "${ANDROID_NDK_ROOT}" ]]; then
        echo "${ANDROID_NDK_ROOT}"
        return 0
    fi
    for sdk_cand in "${ANDROID_HOME:-}" "${ANDROID_SDK_ROOT:-}" "${HOME}/Android/Sdk" "/opt/android-sdk"; do
        if [[ -n "${sdk_cand}" && -d "${sdk_cand}/ndk" ]]; then
            local latest
            latest="$(ls -1d "${sdk_cand}/ndk/"* 2>/dev/null | sort -V | tail -n 1 || true)"
            if [[ -n "${latest}" && -d "${latest}" ]]; then
                echo "${latest}"
                return 0
            fi
        fi
    done
    return 1
}

NDK_DIR="$(find_ndk || true)"
if [[ -z "${NDK_DIR}" ]]; then
    echo "ERROR: Android NDK not found. Set ANDROID_NDK_HOME or ANDROID_NDK_ROOT." >&2
    exit 1
fi

TOOLCHAIN="${NDK_DIR}/build/cmake/android.toolchain.cmake"
if [[ ! -f "${TOOLCHAIN}" ]]; then
    echo "ERROR: Missing NDK CMake toolchain at ${TOOLCHAIN}" >&2
    exit 1
fi

READELF_BIN=""
for cand in "${NDK_DIR}"/toolchains/llvm/prebuilt/*/bin/llvm-readelf llvm-readelf readelf; do
    if command -v "${cand}" >/dev/null 2>&1; then
        READELF_BIN="$(command -v "${cand}")"
        break
    elif [[ -x "${cand}" ]]; then
        READELF_BIN="${cand}"
        break
    fi
done
if [[ -z "${READELF_BIN}" ]]; then
    echo "ERROR: Neither llvm-readelf nor readelf found to verify 16 KiB LOAD alignment." >&2
    exit 1
fi

for abi in ${ABIS}; do
    bdir="${BUILD_ROOT}/${abi}"
    echo "==> Building Lynx for Android ABI=${abi} (${ANDROID_PLATFORM}, 16 KiB pages)"
    cmake -S "${REPO_ROOT}" -B "${bdir}" \
        -DCMAKE_TOOLCHAIN_FILE="${TOOLCHAIN}" \
        -DANDROID_ABI="${abi}" \
        -DANDROID_PLATFORM="${ANDROID_PLATFORM}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DLYNX_BUILD_SHARED=ON \
        -DLYNX_BUILD_TESTS=OFF \
        -DLYNX_ANDROID_16K_PAGES=ON
    cmake --build "${bdir}" -j "${JOBS}"

    so_path="${bdir}/liblynx.so"
    if [[ ! -f "${so_path}" ]]; then
        echo "ERROR: Expected shared library ${so_path} was not produced." >&2
        exit 1
    fi

    python3 - "${READELF_BIN}" "${so_path}" "${abi}" <<'PY'
import subprocess
import sys

readelf_bin, so_path, abi = sys.argv[1], sys.argv[2], sys.argv[3]
out = subprocess.check_output([readelf_bin, "-lW", so_path], text=True)
aligns = []
for line in out.splitlines():
    s = line.strip()
    if s.startswith("LOAD"):
        toks = s.split()
        aligns.append(int(toks[-1], 16))
if not aligns:
    print(f"ERROR: No PT_LOAD segments found in {so_path}", file=sys.stderr)
    sys.exit(1)
bad = [hex(a) for a in aligns if a < 0x4000]
if bad:
    print(f"ERROR: {abi} {so_path} has PT_LOAD alignment < 0x4000 (16 KiB): {bad}", file=sys.stderr)
    sys.exit(1)
print(f"  [16K-OK] {abi}: {so_path} PT_LOAD alignments = {[hex(a) for a in aligns]}")
PY
done

echo "PASS: Android NDK cross-builds (${ABIS}) verified with >= 16 KiB (0x4000) PT_LOAD alignment."
