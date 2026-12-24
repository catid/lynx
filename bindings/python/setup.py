"""Self-contained per-TU ISA-isolated setuptools build for purrfec-lynx (LYNX_2.0)."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.sdist import sdist as _sdist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_native  # noqa: E402


def _is_staged_complete(root: Path) -> bool:
    return (
        (root / "CMakeLists.txt").is_file()
        and (root / "cmake" / "c_api.cmake").is_file()
        and (root / "include" / "lynx" / "lynx.h").is_file()
        and (root / "src" / "api" / "lynx_api.cpp").is_file()
        and (root / "workers.h").is_file()
    )


def _stage_lynx_csrc(src_root: Path, stage_dir: Path) -> None:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    ignore = shutil.ignore_patterns(
        "*.o", "*.obj", "*.a", "*.so", "*.dylib", "*.dll", "*.pyd", "*.pyc", "__pycache__"
    )
    shutil.copy2(src_root / "CMakeLists.txt", stage_dir / "CMakeLists.txt")
    (stage_dir / "cmake").mkdir(parents=True, exist_ok=True)
    for cmake_rel in (
        "c_api.cmake",
        "kernels.cmake",
        "track_clay.cmake",
        "track_clay_r6.cmake",
        "track_cyclic.cmake",
        "track_lrc.cmake",
    ):
        src_cm = src_root / "cmake" / cmake_rel
        if src_cm.is_file():
            shutil.copy2(src_cm, stage_dir / "cmake" / cmake_rel)
    shutil.copytree(src_root / "include", stage_dir / "include", ignore=ignore)
    shutil.copytree(src_root / "src", stage_dir / "src", ignore=ignore)
    workers_src = build_native.find_workers_header(src_root)
    shutil.copy2(workers_src, stage_dir / "workers.h")
    if not _is_staged_complete(stage_dir) or not build_native.parse_sources(stage_dir):
        raise RuntimeError(f"Staged Lynx _csrc directory {stage_dir} is incomplete")
    build_native.parse_exports(stage_dir)


class LynxBuildExt(build_ext):
    def build_extension(self, ext: Extension) -> None:
        out_path = Path(self.get_ext_fullpath(ext.name)).resolve()
        if ext.name == "lynx._liblynx":
            build_native.build_shared_library(out_so=out_path)
            return
        if ext.name == "lynx._liblynx_workers":
            build_native.build_workers_library(out_so=out_path)
            return
        super().build_extension(ext)


class LynxSdist(_sdist):
    def run(self) -> None:
        stage_dir = HERE / "_csrc"
        created = False
        if not _is_staged_complete(stage_dir):
            root = build_native.find_lynx_root()
            if root != stage_dir:
                _stage_lynx_csrc(root, stage_dir)
                created = True
        try:
            super().run()
        finally:
            if created and stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)


ext_modules = [Extension("lynx._liblynx", sources=[])]
if os.name != "nt":
    ext_modules.append(Extension("lynx._liblynx_workers", sources=[]))

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": LynxBuildExt, "sdist": LynxSdist},
)
