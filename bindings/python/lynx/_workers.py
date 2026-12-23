"""Load the private pthread adapter. The callback itself runs entirely in C."""
from __future__ import annotations

import ctypes
import os
import platform
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from . import _ffi

_HERE = Path(__file__).resolve().parent
_NAME = "_liblynx_workers" + (".dylib" if platform.system() == "Darwin" else ".so")


def build(directory: Path = _HERE, out_path: Path | None = None) -> Path:
    source = _HERE / "_workers.h"
    output = out_path if out_path is not None else (directory / _NAME)
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        os.environ.get("CC", "cc"), "-std=c11", "-O2", "-fPIC", "-fno-lto",
        "-shared", "-pthread", "-DLYNX_WORKER_DSO", "-x", "c", str(source),
        "-o", str(output),
    ], check=True)
    return output


def _find_prebuilt_workers() -> Path | None:
    exact = _HERE / _NAME
    if exact.is_file():
        return exact
    for cand in sorted(_HERE.glob("_liblynx_workers*")):
        if cand.is_file() and cand.suffix in (".so", ".dylib", ".dll", ".pyd"):
            return cand
    return None


@lru_cache(maxsize=1)
def load() -> ctypes.CDLL:
    prebuilt = _find_prebuilt_workers()
    if prebuilt is not None:
        lib = ctypes.CDLL(str(prebuilt))
    else:
        # A source checkout using LYNX_LIB_PATH may have no binding build yet.
        with tempfile.TemporaryDirectory(prefix="lynx_workers_") as tmp:
            lib = ctypes.CDLL(str(build(Path(tmp))))
    lib.binding_pool_create.argtypes = [ctypes.c_uint32]
    lib.binding_pool_create.restype = ctypes.c_void_p
    lib.binding_pool_destroy.argtypes = [ctypes.c_void_p]
    lib.binding_pool_destroy.restype = None
    lib.parallel_for = _ffi.LynxParallelForFn(("binding_parallel_for", lib))
    return lib
