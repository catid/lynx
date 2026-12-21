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


def build(directory: Path = _HERE) -> Path:
    source = _HERE / "_workers.h"
    output = directory / _NAME
    subprocess.run([
        os.environ.get("CC", "cc"), "-std=c11", "-O2", "-fPIC", "-fno-lto",
        "-shared", "-pthread", "-DLYNX_WORKER_DSO", "-x", "c", str(source),
        "-o", str(output),
    ], check=True)
    return output


@lru_cache(maxsize=1)
def load() -> ctypes.CDLL:
    path = _HERE / _NAME
    if path.is_file():
        lib = ctypes.CDLL(str(path))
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
