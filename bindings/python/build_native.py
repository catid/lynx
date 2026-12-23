#!/usr/bin/env python3
"""Zero-CMake shared library builder for lynx/_liblynx (40/40 LYNX_2.0 exports)."""
from __future__ import annotations

import concurrent.futures
import os
import platform
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def find_lynx_root() -> Path:
    env_dir = os.environ.get("LYNX_SRC_DIR")
    if env_dir:
        p = Path(env_dir).resolve()
        if (p / "include/lynx/lynx.h").is_file() and (p / "src/api/lynx_api.cpp").is_file():
            return p
        raise SystemExit(f"LYNX_SRC_DIR={p} missing include/lynx/lynx.h or src/api/lynx_api.cpp")
    for cand in (HERE / "_csrc", HERE.parent.parent, HERE.parent, HERE.parent.parent.parent):
        if (cand / "include/lynx/lynx.h").is_file() and (cand / "src/api/lynx_api.cpp").is_file():
            return cand
    raise SystemExit("Could not locate Lynx source root. Set LYNX_SRC_DIR=/path/to/lynx.")


def parse_sources(root: Path) -> dict[str, list[str]]:
    cmake_files = [
        "CMakeLists.txt",
        "cmake/kernels.cmake",
        "cmake/track_clay.cmake",
        "cmake/track_clay_r6.cmake",
        "cmake/track_cyclic.cmake",
        "cmake/track_lrc.cmake",
    ]
    by_tier: dict[str, list[str]] = {}
    seen: set[str] = set()
    for rel in cmake_files:
        p = root / rel
        if not p.is_file():
            continue
        text = "\n".join(ln.split("#", 1)[0] for ln in p.read_text(encoding="utf-8").splitlines())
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
    return by_tier


def parse_exports(root: Path) -> list[str]:
    p = root / "cmake/c_api.cmake"
    text = "\n".join(ln.split("#", 1)[0] for ln in p.read_text(encoding="utf-8").splitlines())
    m = re.search(r"set\s*\(\s*_lynx_c_exported_symbols\s+([^)]*)\)", text, re.S)
    if not m:
        raise SystemExit("Failed to parse _lynx_c_exported_symbols from cmake/c_api.cmake")
    syms = sorted(set(m.group(1).split()))
    if len(syms) != 40:
        raise SystemExit(f"Expected 40 LYNX_2.0 symbols, parsed {len(syms)}")
    return syms


def _default_jobs() -> int:
    if "LYNX_BUILD_JOBS" in os.environ:
        return max(1, min(16, int(os.environ["LYNX_BUILD_JOBS"])))
    try:
        avail = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        avail = os.cpu_count() or 4
    return max(1, min(16, avail))


def build_shared_library(out_so: Path | None = None, root: Path | None = None) -> tuple[Path, int, int]:
    src_root = (root or find_lynx_root()).resolve()
    by_tier = parse_sources(src_root)
    exports = parse_exports(src_root)

    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or "c++"
    jobs = _default_jobs()
    arch = platform.machine().lower()
    sys_name = platform.system().lower()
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
        "-DLYNX_BUILD_DLL=1",
        f"-I{src_root / 'include'}", f"-I{src_root / 'src'}",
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

    defs: list[str] = []
    tier_flags: dict[str, list[str]] = {}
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

    if out_so is None:
        ext = ".dylib" if sys_name == "darwin" else ".so"
        target_so = HERE / "lynx" / f"_liblynx{ext}"
    else:
        target_so = out_so.resolve()
    target_so.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="lynx_py_build_") as td:
        tmp = Path(td)
        tasks: list[tuple[list[str], Path]] = []
        for tier, files in by_tier.items():
            if tier not in tier_flags:
                continue
            for rel in files:
                obj = tmp / (rel.replace("/", "_") + ".o")
                cmd = [cxx] + common + defs + tier_flags[tier] + ["-c", str(src_root / rel), "-o", str(obj)]
                tasks.append((cmd, obj))

        def compile_one(item: tuple[list[str], Path]) -> str:
            cmd, obj = item
            subprocess.run(cmd, check=True, env=clean_env)
            return str(obj)

        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
            objs = list(ex.map(compile_one, tasks))

        link_cmd = [cxx, "-shared", "-fno-lto", "-o", str(target_so)] + objs
        if sys_name == "darwin":
            exp = tmp / "lynx.exp"
            exp.write_text("".join(f"_{s}\n" for s in exports), encoding="utf-8")
            link_cmd += [f"-Wl,-exported_symbols_list,{exp}"]
        else:
            ver = tmp / "lynx.ver"
            body = "LYNX_2.0 {\n  global:\n" + "".join(f"    {s};\n" for s in exports) + "  local:\n    *;\n};\n"
            ver.write_text(body, encoding="utf-8")
            link_cmd += [
                f"-Wl,--version-script={ver}",
                "-Wl,--exclude-libs,ALL",
                "-Wl,--no-undefined",
                "-Wl,-z,relro,-z,now",
            ]

        subprocess.run(link_cmd, check=True, env=clean_env)
    return target_so, len(objs), len(exports)


def build_workers_library(out_so: Path) -> Path:
    source = HERE / "lynx" / "_workers.h"
    out_so.parent.mkdir(parents=True, exist_ok=True)
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang") or "cc"
    subprocess.run(
        [
            cc,
            "-std=c11",
            "-O2",
            "-fPIC",
            "-fno-lto",
            "-shared",
            "-pthread",
            "-DLYNX_WORKER_DSO",
            "-x",
            "c",
            str(source),
            "-o",
            str(out_so),
        ],
        check=True,
    )
    return out_so


def main() -> None:
    out_so, n_objs, n_exports = build_shared_library()
    from lynx import _workers
    _workers.build()
    print(f"Built {out_so} ({n_objs} TUs, {n_exports} exports)")


if __name__ == "__main__":
    main()
