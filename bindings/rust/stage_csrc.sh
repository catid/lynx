#!/usr/bin/env bash
# Stage Lynx headers, C++20 sources, CMake TU manifests, and LICENSE before `cargo package` / `cargo publish`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEST="${SCRIPT_DIR}/lynx-sys/_csrc"

rm -rf "${DEST}"
mkdir -p "${DEST}/cmake"
cp -R "${REPO_ROOT}/include" "${DEST}/include"
cp -R "${REPO_ROOT}/src" "${DEST}/src"
cp -f "${REPO_ROOT}/CMakeLists.txt" "${DEST}/CMakeLists.txt"
for f in kernels.cmake track_clay.cmake track_clay_r6.cmake track_cyclic.cmake track_lrc.cmake; do
  cp -f "${REPO_ROOT}/cmake/${f}" "${DEST}/cmake/${f}"
done
cp -f "${REPO_ROOT}/License.md" "${SCRIPT_DIR}/lynx-sys/LICENSE"
cp -f "${REPO_ROOT}/License.md" "${SCRIPT_DIR}/LICENSE"
echo "Staged Lynx C/C++ sources and LICENSE into ${DEST}"
