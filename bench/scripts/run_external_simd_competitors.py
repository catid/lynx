#!/usr/bin/env python3
"""Out-of-tree builder & runner for official SIMD storage EC baselines:
  1. USENIX FAST '26 adslabcuhk/less (0db57f7a, Apache-2.0) + 512-bit Intel ISA-L (w=8)
     + gf-complete (a6862d10, w=16 SSE4.2/AVX2 split-table SIMD), applying Lynx
     competitors.lock mandatory fairness patches 1-4.
  2. spool-labs/clay (clay-codes 0.3.0 @ 076f827b, Apache-2.0, Rust AVX-512+GFNI+VPTERNLOGD
     via tape-reed-solomon) across 10+4, 16+4, 20+4, and 10+6.

Keeps all third-party clones, builds, and Cargo.lock files strictly out-of-tree under
--work-dir so the Lynx repository stays 100% clean.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

LESS_REPO = "https://github.com/adslabcuhk/less.git"
LESS_COMMIT = "0db57f7a00f01473dc0618a85a0bffc24cc27329"

GF_COMPLETE_REPO = "https://github.com/ceph/gf-complete.git"
GF_COMPLETE_COMMIT = "a6862d10c9db467148f20eef2c6445ac9afd94d8"

SPOOL_CLAY_COMMIT = "076f827b614ee07e774baa67d30231a6cbc11afa"


def run_cmd(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def clone_pinned(repo_url: str, commit: str, dst: Path) -> None:
    if dst.is_dir():
        head = subprocess.check_output(["git", "-C", str(dst), "rev-parse", "HEAD"], text=True).strip()
        if head == commit:
            return
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    run_cmd(["git", "clone", "--no-checkout", repo_url, str(dst)])
    run_cmd(["git", "-C", str(dst), "checkout", "-q", commit])


def apply_less_fairness_patches(less_root: Path) -> None:
    """Apply Lynx competitors.lock Patches 1-4 idempotently to out-of-tree LESS checkout."""
    ec_dir = less_root / "src" / "ec-library"
    less_hh = ec_dir / "include" / "LESS.hh"
    ec_hh = ec_dir / "include" / "ErasureCode.hh"
    less_cc = ec_dir / "src" / "LESS.cc"

    hh_txt = less_hh.read_text(encoding="utf-8")
    if "LYNX_LESS_PATCH4_PUBLIC" not in hh_txt:
        hh_txt = hh_txt.replace("private:\n", "public:\n#define LYNX_LESS_PATCH4_PUBLIC 1\n", 1)
        less_hh.write_text(hh_txt, encoding="utf-8")

    ech_txt = ec_hh.read_text(encoding="utf-8")
    if "protected:" in ech_txt or "private:" in ech_txt:
        ech_txt = ech_txt.replace("protected:", "public:").replace("private:", "public:")
        ec_hh.write_text(ech_txt, encoding="utf-8")

    cc_txt = less_cc.read_text(encoding="utf-8")
    if "/* LYNX_PATCHED_1_4 */" in cc_txt:
        return

    # Patch 1: fix char** ptrs leak before return true in LESS::encodeData().
    enc_fn_pos = cc_txt.index("bool LESS::encodeData(")
    dec_fn_pos = cc_txt.index("bool LESS::decodeData(")
    enc_body = cc_txt[enc_fn_pos:dec_fn_pos]
    last_ret = enc_body.rindex("return true;")
    enc_body = enc_body[:last_ret] + "delete[] ptrs;\n    return true;" + enc_body[last_ret + len("return true;"):]
    cc_txt = cc_txt[:enc_fn_pos] + enc_body + cc_txt[dec_fn_pos:]

    # Patch 2: silence uncommented debug stdout / jerasure_print_matrix calls behind #ifdef LESS_DEBUG.
    cc_txt = re.sub(
        r"(cout\s*<<\s*\"LESS::LESS\(\) Parity-check matrix[^\n]*\n\s*jerasure_print_matrix\([^\n]*\n)",
        r"#ifdef LESS_DEBUG\n\1#endif\n",
        cc_txt,
    )
    cc_txt = re.sub(
        r"(cout\s*<<\s*\"LESS::decodeMultipleWithSubStripes\(\) Parity-check matrix[^\n]*\n\s*jerasure_print_matrix\([^\n]*\n)",
        r"#ifdef LESS_DEBUG\n\1#endif\n",
        cc_txt,
    )
    cc_txt = re.sub(
        r"(cout\s*<<\s*\"LESS::decodeMultipleWithSubStripes\(\) repair using extended sub-stripes\"[^\n]*\n)",
        r"#ifdef LESS_DEBUG\n\1#endif\n",
        cc_txt,
    )
    cc_txt = re.sub(
        r"(// print failed blocks\s*\n\s*cout\s*<<\s*\"LESS::decodeMultiple\(\) failed blocks:.*?cout\s*<<\s*endl;\s*\n\s*// print failed groups\s*\n\s*cout\s*<<\s*\"LESS::decodeMultiple\(\) failed groups:.*?cout\s*<<\s*endl;)",
        r"#ifdef LESS_DEBUG\n\1\n#endif",
        cc_txt,
        flags=re.DOTALL,
    )

    cc_txt = "/* LYNX_PATCHED_1_4 */\n" + cc_txt
    less_cc.write_text(cc_txt, encoding="utf-8")


def build_gf_complete(deps_dir: Path, prefix_dir: Path, jobs: int) -> None:
    lib_p = prefix_dir / "lib" / "libgf_complete.a"
    inc_p = prefix_dir / "include" / "gf_complete.h"
    if lib_p.is_file() and inc_p.is_file():
        return
    gf_src = deps_dir / "gf-complete"
    clone_pinned(GF_COMPLETE_REPO, GF_COMPLETE_COMMIT, gf_src)
    run_cmd(["./autogen.sh"], cwd=gf_src)
    env = os.environ.copy()
    env["CFLAGS"] = "-O3 -DNDEBUG -march=native -fPIC"
    run_cmd(
        ["./configure", f"--prefix={prefix_dir}", "--disable-shared", "--enable-static"],
        cwd=gf_src,
        env=env,
    )
    run_cmd(["make", f"-j{jobs}"], cwd=gf_src)
    run_cmd(["make", "install"], cwd=gf_src)


def build_less_official(
    bench_dir: Path,
    work_dir: Path,
    isal_root: Path,
    cc: str,
    cxx: str,
    jobs: int,
) -> Path:
    deps_dir = work_dir / "deps"
    prefix_dir = work_dir / "prefix"
    obj_dir = work_dir / "obj"
    bin_dir = work_dir / "bin"
    obj_dir.mkdir(parents=True, exist_ok=True)
    bin_dir.mkdir(parents=True, exist_ok=True)

    build_gf_complete(deps_dir, prefix_dir, jobs)
    less_src = deps_dir / "less"
    clone_pinned(LESS_REPO, LESS_COMMIT, less_src)
    apply_less_fairness_patches(less_src)

    ec_dir = less_src / "src" / "ec-library"
    isal_inc = isal_root / "include"
    isal_lib = next(
        (
            isal_root / sub / fn
            for sub in ("lib", "lib64")
            for fn in ("libisal.a", "libisal.so")
            if (isal_root / sub / fn).is_file()
        ),
        isal_root / "lib" / "libisal.a",
    )
    gf_inc = prefix_dir / "include"
    gf_lib = prefix_dir / "lib" / "libgf_complete.a"

    for c_name in ("galois", "jerasure"):
        run_cmd([
            cc, "-O3", "-DNDEBUG", "-march=native", "-w",
            f"-I{ec_dir / 'include'}", f"-I{gf_inc}",
            "-c", str(ec_dir / "src" / f"{c_name}.c"),
            "-o", str(obj_dir / f"less_{c_name}.o"),
        ])

    for cc_name in ("Util", "ErasureCode", "RSCode", "LESS"):
        run_cmd([
            cxx, "-std=c++17", "-O3", "-DNDEBUG", "-march=native", "-w",
            f"-I{ec_dir / 'include'}", f"-I{isal_inc}", f"-I{gf_inc}",
            "-c", str(ec_dir / "src" / f"{cc_name}.cc"),
            "-o", str(obj_dir / f"less_{cc_name}.o"),
        ])

    has_subdir = 1 if ((isal_inc / "isa-l" / "erasure_code.h").is_file() and (isal_inc / "isa-l" / "raid.h").is_file()) else 0
    out_exe = bin_dir / "bench_adapter_less_official"
    run_cmd([
        cxx, "-std=c++20",
        "-Wall", "-Wextra", "-Wpedantic", "-Wconversion", "-Wshadow", "-Werror",
        "-O3", "-DNDEBUG", "-march=native",
        "-DLYNX_BENCH_HAS_ISAL=1",
        f"-DLYNX_ISAL_HEADER_SUBDIR={has_subdir}",
        "-DLYNX_LESS_PATCH4_PUBLIC=1",
        f"-I{bench_dir / 'common'}",
        f"-I{ec_dir / 'include'}",
        f"-I{isal_inc}",
        f"-I{gf_inc}",
        str(bench_dir / "adapters" / "bench_adapter_less_official.cpp"),
        str(obj_dir / "less_galois.o"),
        str(obj_dir / "less_jerasure.o"),
        str(obj_dir / "less_Util.o"),
        str(obj_dir / "less_ErasureCode.o"),
        str(obj_dir / "less_RSCode.o"),
        str(obj_dir / "less_LESS.o"),
        str(isal_lib),
        str(gf_lib),
        "-lpthread",
        "-o", str(out_exe),
    ])
    return out_exe


def build_spool_clay(bench_dir: Path, work_dir: Path, jobs: int) -> Path:
    src_crate = bench_dir / "external" / "spool_clay_runner"
    work_crate = work_dir / "spool_clay_runner"
    if work_crate.exists():
        shutil.rmtree(work_crate)
    shutil.copytree(src_crate, work_crate)

    target_dir = work_dir / "spool_target"
    env = os.environ.copy()
    cargo_bin_dir = Path.home() / ".cargo" / "bin"
    if cargo_bin_dir.is_dir():
        env["PATH"] = f"{cargo_bin_dir}:{env.get('PATH', '')}"
    cargo_exe = shutil.which("cargo", path=env.get("PATH")) or "cargo"
    env["CARGO_TARGET_DIR"] = str(target_dir)
    env["RUSTFLAGS"] = "-C target-cpu=native"
    run_cmd(
        [cargo_exe, "build", "--release", "-j", str(jobs), "--manifest-path", str(work_crate / "Cargo.toml")],
        env=env,
    )
    return target_dir / "release" / "lynx_spool_clay_runner"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", default="/tmp/lynx_ext_simd", help="Out-of-tree scratch build directory")
    ap.add_argument("--out-dir", default="", help="Optional directory to write Axis 1/2/5 CSV outputs")
    ap.add_argument("--isal-root", default=os.environ.get("LYNX_ISAL_ROOT", ""), help="Intel ISA-L prefix (or $LYNX_ISAL_ROOT)")
    ap.add_argument("--pin-cpu", type=int, default=-1, help="Optional CPU core ID to pin execution")
    ap.add_argument("--jobs", type=int, default=8, help="Parallel build job cap (default: 8)")
    ap.add_argument("--cc", default=shutil.which("gcc-13") or "gcc", help="C compiler")
    ap.add_argument("--cxx", default=shutil.which("g++-13") or "g++", help="C++ compiler")
    ap.add_argument("--smoke", action="store_true", help="Fast untimed verification run")
    ap.add_argument("--only", choices=["all", "less", "spool_clay"], default="all")
    ap.add_argument("--clean-work-dir", action="store_true", help="Remove --work-dir after successful run")
    args = ap.parse_args()

    bench_dir = Path(__file__).resolve().parent.parent
    work_dir = Path(args.work_dir).resolve()
    if args.only in ("all", "less"):
        cand_root = Path(args.isal_root).resolve() if args.isal_root else None
        cand_inc = (cand_root / "include") if cand_root is not None else None
        has_hdr = cand_inc is not None and (
            ((cand_inc / "isa-l" / "erasure_code.h").is_file() and (cand_inc / "isa-l" / "raid.h").is_file())
            or ((cand_inc / "erasure_code.h").is_file() and (cand_inc / "raid.h").is_file())
        )
        has_lib = cand_root is not None and any(
            (cand_root / sub / fn).is_file()
            for sub in ("lib", "lib64")
            for fn in ("libisal.a", "libisal.so")
        )
        if not has_hdr or not has_lib:
            raise SystemExit(
                "ERROR: --isal-root <prefix> (or $LYNX_ISAL_ROOT) pointing to a valid Intel ISA-L install "
                "(requiring <prefix>/include/[isa-l/]{erasure_code.h,raid.h} and <prefix>/lib[64]/libisal.{a,so}) "
                "is required when building official LESS."
            )
    isal_root = Path(args.isal_root).resolve() if args.isal_root else work_dir
    work_dir.mkdir(parents=True, exist_ok=True)

    out_dir: Path | None = Path(args.out_dir).resolve() if args.out_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    prefix_cmd: list[str] = []
    if args.pin_cpu >= 0 and shutil.which("taskset"):
        prefix_cmd = ["taskset", "-c", str(args.pin_cpu)]

    if args.only in ("all", "less"):
        print(f"=== Building official adslabcuhk/less @ {LESS_COMMIT[:8]} (ISA-L + gf-complete) ===", flush=True)
        less_exe = build_less_official(bench_dir, work_dir, isal_root, args.cc, args.cxx, args.jobs)
        l_cmd = prefix_cmd + [str(less_exe)]
        if args.smoke:
            l_cmd.append("--smoke")
        if args.pin_cpu >= 0:
            l_cmd.extend(["--pin-cpu", str(args.pin_cpu)])
        if out_dir is not None:
            l_cmd.extend([
                "--out-axis1", str(out_dir / "less_official_axis1.csv"),
                "--out-axis2", str(out_dir / "less_official_axis2.csv"),
                "--out-axis5", str(out_dir / "less_official_axis5.csv"),
            ])
        run_cmd(l_cmd)

    if args.only in ("all", "spool_clay"):
        print(f"=== Building official spool-labs/clay @ {SPOOL_CLAY_COMMIT[:8]} (Rust AVX-512+GFNI) ===", flush=True)
        spool_exe = build_spool_clay(bench_dir, work_dir, args.jobs)
        s_cmd = prefix_cmd + [str(spool_exe)]
        if args.smoke:
            s_cmd.append("--smoke")
        if out_dir is not None:
            s_cmd.extend([
                "--out-axis1", str(out_dir / "spool_clay_axis1.csv"),
                "--out-axis2", str(out_dir / "spool_clay_axis2.csv"),
                "--out-axis5", str(out_dir / "spool_clay_axis5.csv"),
            ])
        run_cmd(s_cmd)

    if args.clean_work_dir and work_dir.exists():
        shutil.rmtree(work_dir)
    print("=== EXTERNAL SIMD COMPETITORS 100% PASS ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
