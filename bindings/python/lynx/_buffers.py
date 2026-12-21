"""Scoped CPython buffer exports, including read-only bytes and sliced views."""
from __future__ import annotations

import ctypes as C
from contextlib import contextmanager
from typing import Iterator


class _PyBuffer(C.Structure):
    # Keep obj opaque. PyBuffer_Release alone owns the exporter's reference.
    _fields_ = [
        ("buf", C.c_void_p), ("obj", C.c_void_p),
        ("len", C.c_ssize_t), ("itemsize", C.c_ssize_t),
        ("readonly", C.c_int), ("ndim", C.c_int),
        ("format", C.c_void_p), ("shape", C.c_void_p), ("strides", C.c_void_p),
        ("suboffsets", C.c_void_p), ("internal", C.c_void_p),
    ]


_get = C.pythonapi.PyObject_GetBuffer
_get.argtypes = [C.py_object, C.POINTER(_PyBuffer), C.c_int]
_get.restype = C.c_int
_release = C.pythonapi.PyBuffer_Release
_release.argtypes = [C.POINTER(_PyBuffer)]
_release.restype = None


@contextmanager
def buffers(count: int) -> Iterator:
    """Acquire at most count contiguous buffers and unwind even a partial set."""
    views = (_PyBuffer * count)()
    used = 0

    def pin(obj: object, writable: bool = False) -> _PyBuffer:
        nonlocal used
        view = views[used]
        # PyBUF_SIMPLE = 0 and PyBUF_WRITABLE = 1. PyDLL propagates exceptions.
        _get(obj, C.byref(view), int(writable))
        used += 1
        return view

    try:
        yield pin
    finally:
        for index in reversed(range(used)):
            _release(C.byref(views[index]))
