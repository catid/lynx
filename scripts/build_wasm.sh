#!/usr/bin/env bash
# Build freestanding zero-import WebAssembly reactor modules for Lynx:
#   <out_dir>/lynx_simd128.wasm  (W3C WebAssembly SIMD128 accelerated)
#   <out_dir>/lynx_scalar.wasm   (Portable scalar wasm32 fallback)
#
# Usage: scripts/build_wasm.sh [out_dir]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${1:-${REPO_ROOT}/build-wasm}"
mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

if [[ -z "${WASI_SYSROOT:-}" ]]; then
    if [[ -n "${WASI_SDK_PATH:-}" && -d "${WASI_SDK_PATH}/share/wasi-sysroot" ]]; then
        WASI_SYSROOT="${WASI_SDK_PATH}/share/wasi-sysroot"
    elif [[ -d "/opt/wasi-sdk/share/wasi-sysroot" ]]; then
        WASI_SYSROOT="/opt/wasi-sdk/share/wasi-sysroot"
    elif [[ -d "/usr/share/wasi-sysroot" ]]; then
        WASI_SYSROOT="/usr/share/wasi-sysroot"
    elif [[ -n "${HOME:-}" && -d "${HOME}/wasi-sdk/share/wasi-sysroot" ]]; then
        WASI_SYSROOT="${HOME}/wasi-sdk/share/wasi-sysroot"
    elif [[ -n "${HOME:-}" && -d "${HOME}/wasm_simd128/carbon_tools/wasi-sysroot" ]]; then
        WASI_SYSROOT="${HOME}/wasm_simd128/carbon_tools/wasi-sysroot"
    else
        echo "ERROR: WASI_SYSROOT not found (set WASI_SYSROOT or WASI_SDK_PATH)." >&2
        exit 1
    fi
fi

CLANG_BIN="${CC:-}"
CLANGXX_BIN="${CXX:-}"
if [[ -z "${CLANG_BIN}" ]]; then
    for cand in clang-20 clang-19 clang-18 clang; do
        if command -v "${cand}" >/dev/null 2>&1; then CLANG_BIN="${cand}"; break; fi
    done
fi
if [[ -z "${CLANGXX_BIN}" ]]; then
    for cand in clang++-20 clang++-19 clang++-18 clang++; do
        if command -v "${cand}" >/dev/null 2>&1; then CLANGXX_BIN="${cand}"; break; fi
    done
fi

RES_FLAG=""
if [[ -n "${WASI_CLANG_RESOURCE_DIR:-}" && -d "${WASI_CLANG_RESOURCE_DIR}" ]]; then
    RES_FLAG="-resource-dir=${WASI_CLANG_RESOURCE_DIR}"
elif [[ -n "${WASI_SDK_PATH:-}" && -d "${WASI_SDK_PATH}/lib/clang" ]]; then
    for d in "${WASI_SDK_PATH}/lib/clang"/*; do
        if [[ -d "${d}" ]]; then RES_FLAG="-resource-dir=${d}"; break; fi
    done
else
    SYS_RES="$("${CLANG_BIN}" -print-resource-dir 2>/dev/null || true)"
    if [[ ! -f "${SYS_RES}/lib/wasm32-unknown-wasi/libclang_rt.builtins.a" && ! -f "${SYS_RES}/lib/wasi/libclang_rt.builtins-wasm32.a" ]]; then
        if [[ -n "${HOME:-}" && -d "${HOME}/wasm_simd128/carbon_tools/clang-resource" ]]; then
            RES_FLAG="-resource-dir=${HOME}/wasm_simd128/carbon_tools/clang-resource"
        fi
    fi
fi

JOBS="${JOBS:-5}"

# Freestanding WASI syscall stubs so dlmalloc/libc satisfy wasm-ld with 0 host imports.
STUBS_C="${OUT_DIR}/wasi_freestanding_stubs.c"
STUBS_O="${OUT_DIR}/wasi_freestanding_stubs.o"
trap 'rm -f "${STUBS_C}" "${STUBS_O}"' EXIT

cat > "${STUBS_C}" << 'STUBEOF'
#include <stdint.h>

__attribute__((weak)) int32_t __imported_wasi_snapshot_preview1_fd_close(int32_t fd) {
    (void)fd;
    return 0;
}
__attribute__((weak)) int32_t __imported_wasi_snapshot_preview1_fd_seek(
    int32_t fd, int64_t off, int32_t whence, int32_t newoff_ptr) {
    (void)fd; (void)off; (void)whence; (void)newoff_ptr;
    return 0;
}
__attribute__((weak)) int32_t __imported_wasi_snapshot_preview1_fd_write(
    int32_t fd, int32_t iovs, int32_t iovs_len, int32_t nwritten_ptr) {
    (void)fd; (void)iovs; (void)iovs_len;
    if (nwritten_ptr) *(uint32_t*)(uintptr_t)nwritten_ptr = 0;
    return 0;
}
__attribute__((weak)) int32_t __imported_wasi_snapshot_preview1_fd_read(
    int32_t fd, int32_t iovs, int32_t iovs_len, int32_t nread_ptr) {
    (void)fd; (void)iovs; (void)iovs_len;
    if (nread_ptr) *(uint32_t*)(uintptr_t)nread_ptr = 0;
    return 0;
}
__attribute__((weak)) int32_t __imported_wasi_snapshot_preview1_environ_sizes_get(
    int32_t c_ptr, int32_t b_ptr) {
    if (c_ptr) *(uint32_t*)(uintptr_t)c_ptr = 0;
    if (b_ptr) *(uint32_t*)(uintptr_t)b_ptr = 0;
    return 0;
}
__attribute__((weak)) int32_t __imported_wasi_snapshot_preview1_environ_get(int32_t e, int32_t b) {
    (void)e; (void)b;
    return 0;
}
__attribute__((weak)) int32_t __imported_wasi_snapshot_preview1_clock_time_get(
    int32_t id, int64_t prec, int32_t t_ptr) {
    (void)id; (void)prec;
    if (t_ptr) *(uint64_t*)(uintptr_t)t_ptr = 0;
    return 0;
}
__attribute__((weak)) _Noreturn void __imported_wasi_snapshot_preview1_proc_exit(int32_t code) {
    (void)code;
    __builtin_trap();
}
__attribute__((weak)) int32_t __imported_wasi_snapshot_preview1_sched_yield(void) {
    return 0;
}
__attribute__((weak)) int32_t __imported_wasi_snapshot_preview1_poll_oneoff(
    int32_t in_ptr, int32_t out_ptr, int32_t nsubscriptions, int32_t *nevents) {
    (void)in_ptr; (void)out_ptr; (void)nsubscriptions;
    if (nevents) *nevents = 0;
    return 0;
}
STUBEOF

"${CLANG_BIN}" --target=wasm32-wasi --sysroot="${WASI_SYSROOT}" ${RES_FLAG} \
    -O3 -mno-simd128 -mno-relaxed-simd -ffunction-sections -fdata-sections -fno-exceptions \
    -c "${STUBS_C}" -o "${STUBS_O}"

# Exact 40 LYNX_2.0 C ABI symbols + malloc + free
LYNX_ABI_EXPORTS=(
    lynx_abi_version
    lynx_result_string
    lynx_detected_isa
    lynx_alloc_aligned
    lynx_free_aligned
    lynx_wire_pack
    lynx_wire_unpack
    lynx_recommend_profile
    lynx_describe
    lynx_inspect_wire
    lynx_round_shard_bytes
    lynx_plan_create
    lynx_plan_from_wire
    lynx_plan_init
    lynx_plan_init_from_wire
    lynx_plan_destroy
    lynx_plan_info
    lynx_node_info
    lynx_plane_info
    lynx_repair_sizes
    lynx_prepare_repair
    lynx_schedule_create
    lynx_rebind_sizes
    lynx_rebind_io
    lynx_schedule_info
    lynx_schedule_destroy
    lynx_requirements
    lynx_encode_shards
    lynx_verify_shards
    lynx_recover_erasures
    lynx_correct_errors
    lynx_repair_flat
    lynx_encode
    lynx_verify
    lynx_repair_from_slices
    lynx_repair_batch
    lynx_locate
    lynx_correct_views
    lynx_digest
    lynx_xor_diff
    malloc
    free
)

EXPORT_FLAGS=()
for sym in "${LYNX_ABI_EXPORTS[@]}"; do
    EXPORT_FLAGS+=("-Wl,--export=${sym}")
done

build_one() {
    local variant="$1"
    local simd_opt="$2"
    local bdir="${OUT_DIR}/build_${variant}"
    local out_wasm="${OUT_DIR}/lynx_${variant}.wasm"

    local relaxed_opt="OFF"
    if [[ "${simd_opt}" == "ON" ]]; then
        relaxed_opt="${LYNX_WASM_RELAXED_SIMD:-OFF}"
    fi
    cmake -S "${REPO_ROOT}" -B "${bdir}" \
        -DCMAKE_TOOLCHAIN_FILE="${REPO_ROOT}/cmake/wasm32.toolchain.cmake" \
        -DWASI_SYSROOT="${WASI_SYSROOT}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DLYNX_WASM_SIMD128="${simd_opt}" \
        -DLYNX_WASM_RELAXED_SIMD="${relaxed_opt}" \
        -DLYNX_BUILD_SHARED=OFF \
        -DLYNX_BUILD_TESTS=OFF \
        -DLYNX_BUILD_BENCHMARKS=OFF \
        -DLYNX_INSTALL=OFF \
        -DLYNX_PGO_MODE=OFF \
        -DCMAKE_EXPORT_COMPILE_COMMANDS=ON

    cmake --build "${bdir}" -j"${JOBS}"

    "${CLANGXX_BIN}" --target=wasm32-wasi --sysroot="${WASI_SYSROOT}" ${RES_FLAG} \
        -O3 -fno-exceptions -fno-rtti -fno-lto -mexec-model=reactor \
        -Wl,--no-entry -Wl,--stack-first -Wl,-z,stack-size=262144 \
        -Wl,--gc-sections -Wl,--strip-all \
        "${EXPORT_FLAGS[@]}" \
        "${bdir}/liblynx.a" \
        "${STUBS_O}" \
        -o "${out_wasm}"

    local sz
    sz="$(wc -c < "${out_wasm}")"
    echo "[build_wasm] Built ${out_wasm} (${sz} bytes, SIMD128=${simd_opt})"
}

build_one simd128 ON
build_one scalar  OFF
