#!/usr/bin/env bash
set -euo pipefail

# Zero-CMake static liblynx.a builder for bindings/go/native/.
# Preserves strict per-TU ISA isolation matching CMakeLists.txt + cmake/*.cmake.
unset CCC_OVERRIDE_OPTIONS CCC_ADD_ARGS CL _CL_ CFLAGS CXXFLAGS CPPFLAGS

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/native"
OBJ_DIR="${OUT_DIR}/obj"

find_lynx_root() {
  if [ -n "${LYNX_SRC_DIR:-}" ]; then
    if [ -f "${LYNX_SRC_DIR}/include/lynx/lynx.h" ] && [ -f "${LYNX_SRC_DIR}/src/api/lynx_api.cpp" ]; then
      echo "${LYNX_SRC_DIR}"
      return 0
    fi
    echo "LYNX_SRC_DIR=${LYNX_SRC_DIR} does not contain include/lynx/lynx.h and src/api/lynx_api.cpp" >&2
    exit 1
  fi
  for cand in "${SCRIPT_DIR}/../.." "${SCRIPT_DIR}/.." "${SCRIPT_DIR}/../../.."; do
    if [ -f "${cand}/include/lynx/lynx.h" ] && [ -f "${cand}/src/api/lynx_api.cpp" ]; then
      (cd "${cand}" && pwd)
      return 0
    fi
  done
  echo "Could not locate Lynx source root. Set LYNX_SRC_DIR=/path/to/lynx." >&2
  exit 1
}

LYNX_ROOT="$(find_lynx_root)"
CXX="${CXX:-g++}"
AR="${AR:-ar}"
JOBS="${LYNX_BUILD_JOBS:-16}"
if [ "${JOBS}" -gt 16 ]; then JOBS=16; fi

rm -rf "${OUT_DIR}"
mkdir -p "${OBJ_DIR}" "${OUT_DIR}/include/lynx"
cp -f "${LYNX_ROOT}/include/lynx/lynx.h" "${OUT_DIR}/include/lynx/lynx.h"

python3 - "${LYNX_ROOT}" "${OBJ_DIR}" "${OUT_DIR}/liblynx.a" "${CXX}" "${AR}" "${JOBS}" <<'PY'
import concurrent.futures
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
obj_dir = Path(sys.argv[2])
out_lib = Path(sys.argv[3])
cxx = sys.argv[4]
ar = sys.argv[5]
jobs = max(1, min(16, int(sys.argv[6])))

cmake_files = [
    "CMakeLists.txt",
    "cmake/kernels.cmake",
    "cmake/track_clay.cmake",
    "cmake/track_clay_r6.cmake",
    "cmake/track_cyclic.cmake",
    "cmake/track_lrc.cmake",
]

by_tier = {}
seen = set()
for rel in cmake_files:
    p = root / rel
    if not p.is_file():
        continue
    lines = [ln.split("#", 1)[0] for ln in p.read_text().splitlines()]
    text = "\n".join(lines)
    for m in re.finditer(r"lynx_add_sources\s*\(([^)]*)\)", text, re.S):
        toks = m.group(1).split()
        if len(toks) < 3 or toks[0] != "ISA":
            continue
        tier = toks[1]
        for tok in toks[2:]:
            s = tok.strip('"')
            if not (s.endswith(".cpp") or s.endswith(".c")):
                continue
            if not (root / s).is_file() or s in seen:
                continue
            seen.add(s)
            by_tier.setdefault(tier, []).append(s)

arch = platform.machine().lower()
is_x86 = arch in ("x86_64", "amd64")
is_arm64 = arch in ("aarch64", "arm64")

clean_env = {
    k: v
    for k, v in os.environ.items()
    if k not in ("CCC_OVERRIDE_OPTIONS", "CCC_ADD_ARGS", "CL", "_CL_", "CFLAGS", "CXXFLAGS", "CPPFLAGS")
    and not k.startswith(("CFLAGS_", "CXXFLAGS_", "CPPFLAGS_"))
}

ver_out = subprocess.check_output([cxx, "--version"], text=True, env=clean_env).lower()
is_clang = "clang" in ver_out
is_gnu = not is_clang

common = [
    "-std=c++20", "-O2", "-fPIC",
    "-Wall", "-Wextra", "-Wpedantic", "-Wconversion", "-Wshadow",
    "-fno-exceptions", "-fno-rtti", "-fno-lto",
    "-fvisibility=hidden", "-fvisibility-inlines-hidden",
    "-DLYNX_STATIC=1",
    f"-I{root / 'include'}", f"-I{root / 'src'}",
]

x86_base = [
    "-march=x86-64", "-mtune=generic",
    "-mno-mmx", "-mno-sse", "-mno-sse2", "-mno-sse3", "-mno-ssse3",
    "-mno-sse4.1", "-mno-sse4.2", "-mno-pclmul", "-mno-vpclmulqdq",
    "-mno-aes", "-mno-vaes", "-mno-sha", "-mno-adx", "-mno-rdrnd", "-mno-rdseed",
    "-mno-avx", "-mno-avx2", "-mno-avx512f", "-mno-avx512vl", "-mno-avx512bw",
    "-mno-avx512dq", "-mno-avx512cd", "-mno-avx512vbmi", "-mno-avx512vbmi2",
    "-mno-gfni", "-mno-bmi", "-mno-bmi2", "-mno-lzcnt", "-mno-movbe",
    "-mno-popcnt", "-mno-fma", "-mno-f16c", "-mno-cx16",
] + (["-mno-sse2avx"] if is_gnu else [])

no_vec = ["-fno-vectorize", "-fno-slp-vectorize"] if is_clang else ["-fno-tree-vectorize", "-fno-tree-slp-vectorize"]

tier_flags = {}
defs = []
if is_x86:
    defs = [
        "-DLYNX_HAS_SSSE3_KERNELS=1",
        "-DLYNX_HAS_AVX2_KERNELS=1",
        "-DLYNX_HAS_AVX2_GFNI_KERNELS=1",
        "-DLYNX_HAS_AVX512_KERNELS=1",
        "-DLYNX_HAS_AVX512_GFNI_KERNELS=1",
    ]
    tier_flags = {
        "BASELINE": x86_base,
        "SCALAR": x86_base + no_vec,
        "SSSE3": [
            "-march=x86-64", "-mtune=generic", "-msse3", "-mssse3",
            "-mno-sse4.1", "-mno-sse4.2", "-mno-pclmul", "-mno-vpclmulqdq",
            "-mno-aes", "-mno-vaes", "-mno-sha", "-mno-adx", "-mno-rdrnd", "-mno-rdseed",
            "-mno-avx", "-mno-avx2", "-mno-avx512f", "-mno-avx512vl",
            "-mno-avx512bw", "-mno-avx512dq", "-mno-avx512cd",
            "-mno-avx512vbmi", "-mno-avx512vbmi2", "-mno-gfni",
            "-mno-bmi", "-mno-bmi2", "-mno-lzcnt", "-mno-movbe",
            "-mno-popcnt", "-mno-fma", "-mno-f16c", "-mno-cx16",
        ] + (["-mno-sse2avx"] if is_gnu else []),
        "AVX2": [
            "-march=x86-64", "-mtune=generic", "-msse3", "-mssse3", "-msse4.1", "-msse4.2",
            "-mavx", "-mavx2", "-mno-pclmul", "-mno-vpclmulqdq",
            "-mno-aes", "-mno-vaes", "-mno-sha", "-mno-adx", "-mno-rdrnd", "-mno-rdseed",
            "-mno-avx512f", "-mno-avx512vl", "-mno-avx512bw", "-mno-avx512dq",
            "-mno-avx512cd", "-mno-avx512vbmi", "-mno-avx512vbmi2", "-mno-gfni",
            "-mno-bmi", "-mno-bmi2", "-mno-lzcnt", "-mno-movbe",
            "-mno-popcnt", "-mno-fma", "-mno-f16c", "-mno-cx16",
        ],
        "AVX2_GFNI": [
            "-march=x86-64", "-mtune=generic", "-msse3", "-mssse3", "-msse4.1", "-msse4.2",
            "-mavx", "-mavx2", "-mgfni", "-mpclmul", "-mno-vpclmulqdq",
            "-mno-aes", "-mno-vaes", "-mno-sha", "-mno-adx", "-mno-rdrnd", "-mno-rdseed",
            "-mno-avx512f", "-mno-avx512vl", "-mno-avx512bw", "-mno-avx512dq",
            "-mno-avx512cd", "-mno-avx512vbmi", "-mno-avx512vbmi2",
            "-mno-bmi", "-mno-bmi2", "-mno-lzcnt", "-mno-movbe",
            "-mno-popcnt", "-mno-fma", "-mno-f16c", "-mno-cx16",
        ],
        "AVX512": [
            "-march=x86-64", "-mtune=generic", "-msse3", "-mssse3", "-msse4.1", "-msse4.2",
            "-mavx", "-mavx2", "-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq",
            "-mno-avx512cd", "-mno-avx512vbmi", "-mno-avx512vbmi2",
            "-mno-avx512vnni", "-mno-avx512ifma", "-mno-avx512bitalg", "-mno-avx512vpopcntdq",
            "-mno-gfni", "-mno-pclmul", "-mno-vpclmulqdq",
            "-mno-aes", "-mno-vaes", "-mno-sha", "-mno-adx", "-mno-rdrnd", "-mno-rdseed",
            "-mno-bmi", "-mno-bmi2", "-mno-lzcnt", "-mno-movbe",
            "-mno-popcnt", "-mno-cx16",
        ],
        "AVX512_GFNI": [
            "-march=x86-64", "-mtune=generic", "-msse3", "-mssse3", "-msse4.1", "-msse4.2",
            "-mavx", "-mavx2", "-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq",
            "-mgfni", "-mpclmul", "-mvpclmulqdq",
            "-mno-avx512cd", "-mno-avx512vbmi", "-mno-avx512vbmi2",
            "-mno-avx512vnni", "-mno-avx512ifma", "-mno-avx512bitalg", "-mno-avx512vpopcntdq",
            "-mno-aes", "-mno-vaes", "-mno-sha", "-mno-adx", "-mno-rdrnd", "-mno-rdseed",
            "-mno-bmi", "-mno-bmi2", "-mno-lzcnt", "-mno-movbe",
            "-mno-popcnt", "-mno-cx16",
        ],
    }
    shani_flags = [
        "-march=x86-64", "-mtune=generic", "-msse3", "-mssse3", "-msha",
        "-mno-sse4.1", "-mno-sse4.2", "-mno-pclmul", "-mno-vpclmulqdq",
        "-mno-aes", "-mno-vaes", "-mno-adx", "-mno-rdrnd", "-mno-rdseed",
        "-mno-avx", "-mno-avx2", "-mno-avx512f", "-mno-avx512vl",
        "-mno-avx512bw", "-mno-avx512dq", "-mno-avx512cd",
        "-mno-avx512vbmi", "-mno-avx512vbmi2", "-mno-gfni",
        "-mno-bmi", "-mno-bmi2", "-mno-lzcnt", "-mno-movbe",
        "-mno-popcnt", "-mno-fma", "-mno-f16c", "-mno-cx16",
    ] + (["-mno-sse2avx"] if is_gnu else [])
    r_sha = subprocess.run(
        [cxx, *shani_flags, "-x", "c++", "-c", "-", "-o", os.devnull],
        input="int lynx_probe;\n", text=True, capture_output=True, env=clean_env,
    )
    if r_sha.returncode == 0:
        defs.append("-DLYNX_HAS_X86_SHANI=1")
        tier_flags["X86_SHANI"] = shani_flags
elif is_arm64:
    defs = ["-DLYNX_HAS_NEON_KERNELS=1"]
    arm_base = ["-mcpu=generic", "-march=armv8-a+nosve", "-mgeneral-regs-only"]
    tier_flags = {
        "BASELINE": arm_base,
        "SCALAR": arm_base + no_vec,
        "NEON": ["-mcpu=generic", "-march=armv8-a+simd+nosve+nosha3+nocrypto"],
    }
    def _supports(flags: list[str]) -> bool:
        r = subprocess.run(
            [cxx, *flags, "-x", "c++", "-c", "-", "-o", os.devnull],
            input="int lynx_probe;\n", text=True, capture_output=True, env=clean_env,
        )
        return r.returncode == 0
    if _supports(["-mcpu=generic", "-march=armv8-a+simd+crypto+nosha3+nosve"]):
        defs.append("-DLYNX_HAS_ARM_PMULL=1")
        tier_flags["ARM_PMULL"] = ["-mcpu=generic", "-march=armv8-a+simd+crypto+nosha3+nosve"]
    if _supports(["-mcpu=generic", "-march=armv8-a+sha2"]):
        defs.append("-DLYNX_HAS_ARM_SHA2=1")
        tier_flags["ARM_SHA2"] = ["-mcpu=generic", "-march=armv8-a+sha2"]
    if _supports(["-mcpu=generic", "-march=armv8-a+sha3"]):
        defs.append("-DLYNX_HAS_ARM_SHA3=1")
        tier_flags["ARM_SHA3"] = ["-mcpu=generic", "-march=armv8-a+sha3"]
else:
    tier_flags = {"BASELINE": [], "SCALAR": no_vec}

tasks = []
for tier, files in by_tier.items():
    if tier not in tier_flags:
        continue
    for rel in files:
        obj = obj_dir / (rel.replace("/", "_") + ".o")
        cmd = [cxx] + common + defs + tier_flags[tier] + ["-c", str(root / rel), "-o", str(obj)]
        tasks.append((cmd, obj))

def compile_one(item):
    cmd, obj = item
    subprocess.run(cmd, check=True, env=clean_env)
    return str(obj)

with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
    objs = list(ex.map(compile_one, tasks))

subprocess.run([ar, "rcs", str(out_lib)] + objs, check=True, env=clean_env)
print(f"Built {out_lib} ({len(objs)} TUs)")
PY
