"""Load the private pthread adapter (with automatic cross-platform thread-pool fallback)."""
from __future__ import annotations

import concurrent.futures
import ctypes
import itertools
import os
import platform
import subprocess
import tempfile
import threading
from functools import lru_cache
from pathlib import Path

from . import _ffi

_HERE = Path(__file__).resolve().parent
_NAME = "_liblynx_workers" + (".dylib" if platform.system() == "Darwin" else ".so")
_LIB: object | None = None

_C_TASK_FN = ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_size_t,
    ctypes.c_size_t,
)


def _find_workers_source() -> Path | None:
    env_root = os.environ.get("LYNX_SRC_DIR")
    candidates = [
        _HERE / "_workers.h",
        _HERE.parent / "_csrc" / "workers.h",
        _HERE.parent.parent.parent / "bindings" / "go" / "lynx" / "workers.h",
    ]
    if env_root:
        p = Path(env_root).resolve()
        candidates.extend([p / "workers.h", p / "bindings" / "go" / "lynx" / "workers.h"])
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


class _FallbackPool:
    __slots__ = ("max_workers", "owner_pid", "executor")

    def __init__(self, workers: int) -> None:
        self.max_workers = workers
        self.owner_pid = os.getpid()
        self.executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=workers - 1,
            thread_name_prefix="lynx_py_worker",
        )


class _PythonFallbackAdapter:
    """Cross-platform ctypes callback worker pool used on Windows or when no C compiler is present."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ids = itertools.count(1)
        self._pools: dict[int, _FallbackPool] = {}
        self.parallel_for = _ffi.LynxParallelForFn(self._parallel_for_cb)

    def binding_pool_create(self, workers: int) -> int | None:
        w = int(workers)
        if w < 2 or w > 256:
            return None
        pool = _FallbackPool(w)
        with self._lock:
            pid = next(self._ids)
            self._pools[pid] = pool
            return pid

    def binding_pool_destroy(self, handle: int | None) -> None:
        if not handle:
            return
        with self._lock:
            pool = self._pools.pop(int(handle), None)
        if pool is not None and pool.owner_pid == os.getpid():
            pool.executor.shutdown(wait=True)

    def _parallel_for_cb(
        self,
        ctx: int | None,
        workers: int,
        count: int,
        task: object,
        arg: int | None,
    ) -> None:
        if not task or count == 0:
            return
        task_fn = task if callable(task) else _ffi.LynxTaskFn(task)
        if not ctx or workers <= 1 or count <= 1:
            task_fn(arg, 0, 0, count)
            return
        with self._lock:
            pool = self._pools.get(int(ctx))
        if pool is None or pool.owner_pid != os.getpid():
            task_fn(arg, 0, 0, count)
            return
        eff = min(int(workers), pool.max_workers, int(count))
        if eff <= 1:
            task_fn(arg, 0, 0, count)
            return
        chunk, extra = divmod(int(count), eff)

        def _slice(wid: int) -> tuple[int, int]:
            begin = wid * chunk + (wid if wid < extra else extra)
            end = begin + chunk + (1 if wid < extra else 0)
            return begin, end

        futures = []
        for wid in range(1, eff):
            b, e = _slice(wid)
            if e > b:
                futures.append(pool.executor.submit(task_fn, arg, wid, b, e))
        b0, e0 = _slice(0)
        if e0 > b0:
            task_fn(arg, 0, b0, e0)
        for fut in futures:
            fut.result()


def build(directory: Path = _HERE, out_path: Path | None = None) -> Path:
    source = _find_workers_source()
    if source is None:
        raise FileNotFoundError("Could not locate canonical workers.h header")
    output = out_path if out_path is not None else (directory / _NAME)
    output.parent.mkdir(parents=True, exist_ok=True)
    arch_args: list[str] = []
    if platform.system() == "Darwin":
        import shlex
        toks = shlex.split(os.environ.get("ARCHFLAGS", ""))
        for idx, tok in enumerate(toks):
            if tok == "-arch" and idx + 1 < len(toks):
                arch_args.extend(["-arch", toks[idx + 1]])
    subprocess.run([
        os.environ.get("CC", "cc"), "-std=c11", "-O2", "-fPIC", "-fno-lto",
        *arch_args,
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
def load() -> object:
    global _LIB
    if _LIB is not None:
        return _LIB
    prebuilt = _find_prebuilt_workers()
    lib: ctypes.CDLL | None = None
    if prebuilt is not None:
        lib = ctypes.CDLL(str(prebuilt))
    elif os.name != "nt":
        try:
            with tempfile.TemporaryDirectory(prefix="lynx_workers_") as tmp:
                lib = ctypes.CDLL(str(build(Path(tmp))))
        except (OSError, subprocess.SubprocessError):
            lib = None
    if lib is None:
        _LIB = _PythonFallbackAdapter()
        return _LIB
    lib.binding_pool_create.argtypes = [ctypes.c_uint32]
    lib.binding_pool_create.restype = ctypes.c_void_p
    lib.binding_pool_destroy.argtypes = [ctypes.c_void_p]
    lib.binding_pool_destroy.restype = None
    lib.parallel_for = _ffi.LynxParallelForFn(("binding_parallel_for", lib))
    _LIB = lib
    return lib
