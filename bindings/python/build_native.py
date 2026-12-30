#!/usr/bin/env python3
"""Zero-CMake shared library builder for lynx/_liblynx (40/40 LYNX_2.0 exports)."""
from __future__ import annotations

import concurrent.futures
import dataclasses
import os
import platform
import re
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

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


def find_workers_header(root: Path | None = None) -> Path:
    candidates: list[Path] = [
        HERE / "lynx" / "_workers.h",
        HERE / "_csrc" / "workers.h",
    ]
    if root is not None:
        candidates.extend([root / "workers.h", root / "bindings" / "go" / "lynx" / "workers.h"])
    try:
        resolved_root = find_lynx_root()
        candidates.extend([resolved_root / "workers.h", resolved_root / "bindings" / "go" / "lynx" / "workers.h"])
    except SystemExit:
        pass
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise SystemExit("Could not locate canonical Lynx workers.h header.")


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


def parse_darwin_archflags(archflags: str | None) -> list[str]:
    if not archflags:
        return []
    toks = shlex.split(archflags)
    archs: list[str] = []
    i = 0
    while i < len(toks):
        if toks[i] == "-arch" and i + 1 < len(toks):
            a = toks[i + 1].strip()
            if a and a not in archs:
                archs.append(a)
            i += 2
        else:
            i += 1
    return archs


@dataclasses.dataclass(frozen=True)
class NativeBuildPlan:
    sys_name: str
    arch: str
    compiler_kind: str  # "gnu" | "clang" | "msvc" | "clang-cl"
    darwin_archs: tuple[str, ...]
    common_flags: list[str]
    defs: list[str]
    tier_flags: dict[str, list[str]]
    obj_ext: str
    default_lib_ext: str
    export_file_name: str | None
    export_file_body: str | None

    def compile_command(self, cxx: str, tier: str, src_path: Path, obj_path: Path) -> list[str]:
        tflags = self.tier_flags[tier]
        if self.compiler_kind in ("msvc", "clang-cl"):
            return [cxx, *self.common_flags, *self.defs, *tflags, "/c", str(src_path), f"/Fo{obj_path}"]
        return [cxx, *self.common_flags, *self.defs, *tflags, "-c", str(src_path), "-o", str(obj_path)]

    def link_command(self, cxx: str, objs: list[str], target_so: Path, export_file: Path | None) -> list[str]:
        if self.compiler_kind in ("msvc", "clang-cl"):
            cmd = [cxx, "/nologo", "/LD", *objs, f"/Fe{target_so}", "/link"]
            if export_file is not None:
                cmd.append(f"/DEF:{export_file}")
            return cmd

        arch_args: list[str] = []
        if self.sys_name == "darwin" and len(self.darwin_archs) == 1:
            arch_args = ["-arch", self.darwin_archs[0]]

        cmd = [cxx, "-shared", "-fno-lto", *arch_args, "-o", str(target_so), *objs]
        if self.sys_name == "darwin":
            assert export_file is not None
            cmd.append(f"-Wl,-exported_symbols_list,{export_file}")
        elif self.sys_name.startswith("linux"):
            assert export_file is not None
            cmd.extend([
                f"-Wl,--version-script={export_file}",
                "-Wl,--exclude-libs,ALL",
                "-Wl,--no-undefined",
                "-Wl,-z,relro,-z,now",
            ])
        elif self.sys_name.startswith(("win", "mingw", "msys", "cygwin")):
            if export_file is not None:
                cmd.append(str(export_file))
        return cmd


def _gnu_x86_tiers(is_gnu: bool) -> tuple[list[str], dict[str, list[str]], list[str]]:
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
    no_vec = ["-fno-tree-vectorize", "-fno-tree-slp-vectorize"] if is_gnu else ["-fno-vectorize", "-fno-slp-vectorize"]
    defs = [
        "-DLYNX_HAS_SSSE3_KERNELS=1",
        "-DLYNX_HAS_AVX2_KERNELS=1",
        "-DLYNX_HAS_AVX2_GFNI_KERNELS=1",
        "-DLYNX_HAS_AVX512_KERNELS=1",
        "-DLYNX_HAS_AVX512_GFNI_KERNELS=1",
    ]
    tiers = {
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
    return defs, tiers, shani_flags


def plan_native_build(
    *,
    src_root: Path,
    exports: list[str],
    sys_name: str,
    arch: str,
    compiler_kind: str,
    archflags: str | None = None,
    probe_fn: Callable[[list[str]], bool] | None = None,
) -> NativeBuildPlan:
    norm_sys = sys_name.lower()
    if norm_sys == "win32":
        norm_sys = "windows"
    is_win = norm_sys.startswith(("win", "mingw", "msys", "cygwin"))
    darwin_archs = tuple(parse_darwin_archflags(archflags)) if norm_sys == "darwin" else ()

    eff_arch = arch.lower()
    if norm_sys == "darwin" and len(darwin_archs) == 1:
        eff_arch = darwin_archs[0].lower()

    is_x86 = eff_arch in ("x86_64", "amd64", "x64")
    is_arm64 = eff_arch in ("aarch64", "arm64", "arm64e")
    supports = probe_fn if probe_fn is not None else (lambda _flags: True)

    if norm_sys == "darwin":
        default_lib_ext = ".dylib"
        export_file_name = "lynx.exp"
        export_file_body = "".join(f"_{s}\n" for s in exports)
    elif is_win:
        default_lib_ext = ".dll"
        export_file_name = "lynx.def"
        export_file_body = "LIBRARY\nEXPORTS\n" + "".join(f"    {s}\n" for s in exports)
    elif norm_sys.startswith("linux"):
        default_lib_ext = ".so"
        export_file_name = "lynx.ver"
        export_file_body = (
            "LYNX_2.0 {\n  global:\n"
            + "".join(f"    {s};\n" for s in exports)
            + "  local:\n    *;\n};\n"
        )
    else:
        default_lib_ext = ".so"
        export_file_name = None
        export_file_body = None

    if compiler_kind in ("msvc", "clang-cl"):
        is_clang_cl = compiler_kind == "clang-cl"
        common = [
            "/nologo", "/std:c++20", "/O2", "/W4", "/GR-", "/EHs-c-",
            "/clang:-fno-lto" if is_clang_cl else "/GL-",
            "/DLYNX_BUILD_DLL=1",
            f"/I{src_root / 'include'}", f"/I{src_root / 'src'}",
        ]
        defs: list[str] = []
        tier_flags: dict[str, list[str]] = {}
        if is_x86:
            if is_clang_cl:
                g_defs, g_tiers, shani_flags = _gnu_x86_tiers(is_gnu=False)
                defs = [d.replace("-D", "/D", 1) for d in g_defs]
                tier_flags = {k: [f"/clang:{f}" for f in v] for k, v in g_tiers.items()}
                cl_shani = [f"/clang:{f}" for f in shani_flags]
                if supports(cl_shani):
                    defs.append("/DLYNX_HAS_X86_SHANI=1")
                    tier_flags["X86_SHANI"] = cl_shani
            else:
                defs = [
                    "/DLYNX_HAS_SSSE3_KERNELS=1",
                    "/DLYNX_HAS_AVX2_KERNELS=1",
                    "/DLYNX_HAS_AVX2_GFNI_KERNELS=1",
                    "/DLYNX_HAS_AVX512_KERNELS=1",
                    "/DLYNX_HAS_AVX512_GFNI_KERNELS=1",
                ]
                tier_flags = {
                    "BASELINE": [],
                    "SCALAR": [],
                    "SSSE3": [],
                    "AVX2": ["/arch:AVX2"],
                    "AVX2_GFNI": ["/arch:AVX2"],
                    "AVX512": ["/arch:AVX512"],
                    "AVX512_GFNI": ["/arch:AVX512"],
                }
                if supports([]):
                    defs.append("/DLYNX_HAS_X86_SHANI=1")
                    tier_flags["X86_SHANI"] = []
        elif is_arm64:
            defs = ["/DLYNX_HAS_NEON_KERNELS=1"]
            if is_clang_cl:
                arm_base = ["/clang:-mcpu=generic", "/clang:-march=armv8-a+nosve", "/clang:-mgeneral-regs-only"]
                tier_flags = {
                    "BASELINE": arm_base,
                    "SCALAR": arm_base + ["/clang:-fno-vectorize", "/clang:-fno-slp-vectorize"],
                    "NEON": ["/clang:-mcpu=generic", "/clang:-march=armv8-a+simd+nosve+nosha3+nocrypto"],
                }
                for macro, tkey, fl in (
                    ("/DLYNX_HAS_ARM_PMULL=1", "ARM_PMULL", ["/clang:-mcpu=generic", "/clang:-march=armv8-a+simd+crypto+nosha3+nosve"]),
                    ("/DLYNX_HAS_ARM_SHA2=1", "ARM_SHA2", ["/clang:-mcpu=generic", "/clang:-march=armv8-a+sha2"]),
                    ("/DLYNX_HAS_ARM_SHA3=1", "ARM_SHA3", ["/clang:-mcpu=generic", "/clang:-march=armv8-a+sha3"]),
                ):
                    if supports(fl):
                        defs.append(macro)
                        tier_flags[tkey] = fl
            else:
                tier_flags = {"BASELINE": [], "SCALAR": [], "NEON": []}
        else:
            tier_flags = {"BASELINE": [], "SCALAR": []}

        return NativeBuildPlan(
            sys_name=norm_sys,
            arch=eff_arch,
            compiler_kind=compiler_kind,
            darwin_archs=darwin_archs,
            common_flags=common,
            defs=defs,
            tier_flags=tier_flags,
            obj_ext=".obj",
            default_lib_ext=default_lib_ext,
            export_file_name=export_file_name,
            export_file_body=export_file_body,
        )

    is_clang = compiler_kind == "clang"
    is_gnu = not is_clang
    no_vec = ["-fno-vectorize", "-fno-slp-vectorize"] if is_clang else ["-fno-tree-vectorize", "-fno-tree-slp-vectorize"]

    common = ["-std=c++20", "-O2"]
    if not is_win:
        common.append("-fPIC")
    if norm_sys == "darwin" and len(darwin_archs) == 1:
        common.extend(["-arch", darwin_archs[0]])
    common.extend([
        "-Wall", "-Wextra", "-Wpedantic", "-Wconversion", "-Wshadow",
        "-fno-exceptions", "-fno-rtti", "-fno-lto",
        "-fvisibility=hidden", "-fvisibility-inlines-hidden",
        "-DLYNX_BUILD_DLL=1",
        f"-I{src_root / 'include'}", f"-I{src_root / 'src'}",
    ])

    defs = []
    tier_flags = {}
    if is_x86:
        defs, tier_flags, shani_flags = _gnu_x86_tiers(is_gnu=is_gnu)
        if supports(shani_flags):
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
        if supports(["-mcpu=generic", "-march=armv8-a+simd+crypto+nosha3+nosve"]):
            defs.append("-DLYNX_HAS_ARM_PMULL=1")
            tier_flags["ARM_PMULL"] = ["-mcpu=generic", "-march=armv8-a+simd+crypto+nosha3+nosve"]
        if supports(["-mcpu=generic", "-march=armv8-a+sha2"]):
            defs.append("-DLYNX_HAS_ARM_SHA2=1")
            tier_flags["ARM_SHA2"] = ["-mcpu=generic", "-march=armv8-a+sha2"]
        if supports(["-mcpu=generic", "-march=armv8-a+sha3"]):
            defs.append("-DLYNX_HAS_ARM_SHA3=1")
            tier_flags["ARM_SHA3"] = ["-mcpu=generic", "-march=armv8-a+sha3"]
    else:
        tier_flags = {"BASELINE": [], "SCALAR": no_vec}

    return NativeBuildPlan(
        sys_name=norm_sys,
        arch=eff_arch,
        compiler_kind=compiler_kind,
        darwin_archs=darwin_archs,
        common_flags=common,
        defs=defs,
        tier_flags=tier_flags,
        obj_ext=".o",
        default_lib_ext=default_lib_ext,
        export_file_name=export_file_name,
        export_file_body=export_file_body,
    )


def detect_compiler_kind(cxx: str, clean_env: dict[str, str]) -> str:
    exe_name = Path(cxx).name.lower()
    if exe_name in ("clang-cl", "clang-cl.exe"):
        return "clang-cl"
    if exe_name in ("cl", "cl.exe"):
        return "msvc"
    r = subprocess.run([cxx, "--version"], text=True, capture_output=True, env=clean_env)
    ver_out = ((r.stdout or "") + "\n" + (r.stderr or "")).lower()
    if "clang-cl" in ver_out:
        return "clang-cl"
    if "microsoft (r) c/c++" in ver_out:
        return "msvc"
    if "clang" in ver_out:
        return "clang"
    return "gnu"


def _default_cxx(sys_name: str) -> str:
    env_cxx = os.environ.get("CXX")
    if env_cxx:
        return env_cxx
    if sys_name.startswith("win"):
        for cand in ("cl", "clang-cl", "clang++", "g++", "c++"):
            found = shutil.which(cand)
            if found:
                return found
    for cand in ("g++", "clang++", "c++"):
        found = shutil.which(cand)
        if found:
            return found
    return "c++"


def build_shared_library(
    out_so: Path | None = None,
    root: Path | None = None,
    *,
    _target_arch_override: str | None = None,
    _archflags_override: str | None = None,
) -> tuple[Path, int, int]:
    src_root = (root or find_lynx_root()).resolve()
    by_tier = parse_sources(src_root)
    exports = parse_exports(src_root)

    sys_name = platform.system().lower()
    arch = (_target_arch_override or platform.machine()).lower()
    archflags = _archflags_override if _archflags_override is not None else os.environ.get("ARCHFLAGS")
    darwin_archs = parse_darwin_archflags(archflags) if sys_name == "darwin" else []

    if sys_name == "darwin" and len(darwin_archs) > 1 and _target_arch_override is None:
        if out_so is None:
            target_so = HERE / "lynx" / "_liblynx.dylib"
        else:
            target_so = out_so.resolve()
        target_so.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="lynx_py_univ2_") as td:
            tmp = Path(td)
            slice_libs: list[str] = []
            total_objs = 0
            for slice_arch in darwin_archs:
                slice_out = tmp / f"_liblynx_{slice_arch}.dylib"
                _, n_objs, _ = build_shared_library(
                    out_so=slice_out,
                    root=src_root,
                    _target_arch_override=slice_arch,
                    _archflags_override=f"-arch {slice_arch}",
                )
                slice_libs.append(str(slice_out))
                total_objs = max(total_objs, n_objs)
            lipo = shutil.which("lipo") or "lipo"
            subprocess.run([lipo, "-create", *slice_libs, "-output", str(target_so)], check=True)
        return target_so, total_objs, len(exports)

    cxx = _default_cxx(sys_name)
    jobs = _default_jobs()

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("CCC_OVERRIDE_OPTIONS", "CCC_ADD_ARGS", "CL", "_CL_", "CFLAGS", "CXXFLAGS", "CPPFLAGS")
        and not k.startswith(("CFLAGS_", "CXXFLAGS_", "CPPFLAGS_"))
    }
    compiler_kind = detect_compiler_kind(cxx, clean_env)

    def _probe(flags: list[str]) -> bool:
        if compiler_kind in ("msvc", "clang-cl"):
            with tempfile.TemporaryDirectory(prefix="lynx_probe_") as ptd:
                psrc = Path(ptd) / "probe.cpp"
                pobj = Path(ptd) / "probe.obj"
                psrc.write_text("#include <immintrin.h>\nint lynx_probe;\n", encoding="utf-8")
                r = subprocess.run(
                    [cxx, "/nologo", *flags, "/c", str(psrc), f"/Fo{pobj}"],
                    text=True, capture_output=True, env=clean_env,
                )
                return r.returncode == 0
        arch_args = ["-arch", darwin_archs[0]] if (sys_name == "darwin" and len(darwin_archs) == 1) else []
        r = subprocess.run(
            [cxx, *arch_args, *flags, "-x", "c++", "-c", "-", "-o", os.devnull],
            input="int lynx_probe;\n", text=True, capture_output=True, env=clean_env,
        )
        return r.returncode == 0

    plan = plan_native_build(
        src_root=src_root,
        exports=exports,
        sys_name=sys_name,
        arch=arch,
        compiler_kind=compiler_kind,
        archflags=archflags,
        probe_fn=_probe,
    )

    if out_so is None:
        target_so = HERE / "lynx" / f"_liblynx{plan.default_lib_ext}"
    else:
        target_so = out_so.resolve()
    target_so.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="lynx_py_build_") as td:
        tmp = Path(td)
        tasks: list[tuple[list[str], Path]] = []
        for tier, files in by_tier.items():
            if tier not in plan.tier_flags:
                continue
            for rel in files:
                obj = tmp / (rel.replace("/", "_") + plan.obj_ext)
                cmd = plan.compile_command(cxx, tier, src_root / rel, obj)
                tasks.append((cmd, obj))

        def compile_one(item: tuple[list[str], Path]) -> str:
            cmd, obj = item
            subprocess.run(cmd, check=True, env=clean_env)
            return str(obj)

        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
            objs = list(ex.map(compile_one, tasks))

        exp_file: Path | None = None
        if plan.export_file_name is not None and plan.export_file_body is not None:
            exp_file = tmp / plan.export_file_name
            exp_file.write_text(plan.export_file_body, encoding="utf-8")

        link_cmd = plan.link_command(cxx, objs, target_so, exp_file)
        subprocess.run(link_cmd, check=True, env=clean_env)
    return target_so, len(objs), len(exports)


def build_workers_library(out_so: Path, root: Path | None = None) -> Path:
    source = find_workers_header(root)
    out_so.parent.mkdir(parents=True, exist_ok=True)
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang") or "cc"
    arch_args: list[str] = []
    if platform.system().lower() == "darwin":
        for a in parse_darwin_archflags(os.environ.get("ARCHFLAGS")):
            arch_args.extend(["-arch", a])
    subprocess.run(
        [
            cc,
            "-std=c11",
            "-O2",
            "-fPIC",
            "-fno-lto",
            *arch_args,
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
    if os.name != "nt":
        from lynx import _workers
        _workers.build()
    print(f"Built {out_so} ({n_objs} TUs, {n_exports} exports)")


if __name__ == "__main__":
    main()
