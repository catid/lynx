"""Low-level ctypes FFI definitions for Lynx v1.0 (include/lynx/lynx.h)."""
from __future__ import annotations

import ctypes
import os
import platform
import threading
from ctypes import (
    POINTER,
    Structure,
    c_char_p,
    c_int32,
    c_size_t,
    c_uint16,
    c_uint32,
    c_uint64,
    c_uint8,
    c_void_p,
)
from pathlib import Path

LYNX_ABI_VERSION = 0x00010000
LYNX_WIRE_DESCRIPTOR_BYTES = 64
LYNX_HASH_BYTES = 32
LYNX_ALIGNMENT = 64
LYNX_MAX_NODES = 256

LYNX_SUCCESS = 0
LYNX_INVALID_ARGUMENT = -1
LYNX_INVALID_SIZE = -2
LYNX_BAD_ALIGNMENT = -3
LYNX_INVALID_GEOMETRY = -4
LYNX_UNSUPPORTED = -5
LYNX_PLATFORM_UNSUPPORTED = -6
LYNX_NOT_INITIALIZED = -7
LYNX_WORKSPACE_TOO_SMALL = -8
LYNX_STORAGE_TOO_SMALL = -9
LYNX_NEED_MORE_DATA = -10
LYNX_DATA_CORRUPTED = -11
LYNX_UNCORRECTABLE = -12
LYNX_OVERLAP = -13
LYNX_OVERFLOW = -14
LYNX_BAD_SLICE = -15
LYNX_IO_BUDGET_EXCEEDED = -16
LYNX_WIRE_MISMATCH = -17
LYNX_INTEGRITY_FAILURE = -18
LYNX_OUT_OF_MEMORY = -19
LYNX_INTERNAL_ERROR = -20
LYNX_ABI_MISMATCH = -21
LYNX_AUTH_REQUIRED = -22
LYNX_BYZANTINE_HELPER_DETECTED = -23
LYNX_STALE = -24
LYNX_DUPLICATE = -25
LYNX_BAD_STATE = -26
LYNX_BAD_RECIPE = -27
LYNX_AMBIGUOUS = -28
LYNX_SEARCH_LIMIT = -29

LYNX_IO_EXACT = 0
LYNX_IO_MIN_BYTES = 1
LYNX_IO_MIN_BYTES_UNDER_REQUEST_LIMIT = 1
LYNX_IO_MIN_REQUESTS = 2
LYNX_IO_MIN_ESTIMATED_TIME = 3

LYNX_CAP_MDS = 1 << 0
LYNX_CAP_MR = 1 << 1
LYNX_CAP_BDD = 1 << 11
LYNX_CAP_SCRUB = 1 << 12
LYNX_CAP_AUTH_PMDS = 1 << 13

LYNX_OP_ENCODE = 1
LYNX_OP_REPAIR = 2
LYNX_OP_VERIFY = 5
LYNX_OP_LOCATE = 6
LYNX_OP_CORRECT = 7
LYNX_OP_DIGEST = 13

LYNX_EXACT_SLOTS = 0
LYNX_SOURCE_SLOTS = 1

LYNX_MIN_BYTES = 4
LYNX_TRUST_INPUTS = 1
LYNX_DIRECT = 0

LYNX_BOUND = 0
LYNX_MEASURE = 1
LYNX_BUILD = 2

LYNX_STRIPE_SHA256 = 1


class LynxWireDescriptor(Structure):
    _fields_ = [("bytes", c_uint8 * LYNX_WIRE_DESCRIPTOR_BYTES)]


class LynxWireHeader(Structure):
    _fields_ = [
        ("magic", c_uint8 * 4),
        ("wire_version", c_uint16),
        ("family", c_uint16),
        ("profile", c_uint16),
        ("layout", c_uint16),
        ("layout_parameter", c_uint32),
        ("k", c_uint32),
        ("r", c_uint32),
        ("l", c_uint32),
        ("alpha", c_uint32),
        ("shard_bytes", c_uint64),
        ("field_tag", c_uint32),
        ("ring_param", c_uint32),
        ("generator_tag", c_uint32),
        ("group_tag", c_uint32),
        ("reserved0", c_uint32),
        ("reserved1", c_uint32),
    ]


class LynxHash(Structure):
    _fields_ = [("bytes", c_uint8 * LYNX_HASH_BYTES)]


class LynxMask(Structure):
    _fields_ = [("words", c_uint64 * 4)]


class LynxRo(Structure):
    _fields_ = [("data", c_void_p), ("bytes", c_size_t)]


class LynxRw(Structure):
    _fields_ = [("data", c_void_p), ("bytes", c_size_t)]


class LynxRange(Structure):
    _fields_ = [
        ("node", c_uint32),
        ("role", c_uint32),
        ("off", c_uint64),
        ("len", c_uint64),
    ]


class LynxPiece(Structure):
    _fields_ = [
        ("slot", c_uint32),
        ("buffer", c_uint32),
        ("slot_off", c_uint64),
        ("buffer_off", c_uint64),
        ("len", c_uint64),
    ]


class LynxIn(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("space", c_uint32),
        ("buffers", POINTER(LynxRo)),
        ("count", c_size_t),
        ("pieces", POINTER(LynxPiece)),
        ("piece_count", c_size_t),
        ("binding", POINTER(LynxHash)),
    ]


class LynxOut(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("flags", c_uint32),
        ("buffers", POINTER(LynxRw)),
        ("count", c_size_t),
        ("pieces", POINTER(LynxPiece)),
        ("piece_count", c_size_t),
    ]


class LynxConfig(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("family", c_uint32),
        ("profile", c_uint32),
        ("layout", c_uint32),
        ("layout_parameter", c_uint32),
        ("k", c_uint32),
        ("r", c_uint32),
        ("l", c_uint32),
        ("shard_bytes", c_uint64),
    ]


class LynxInfo(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("n", c_uint32),
        ("alpha", c_uint32),
        ("symbol_bytes", c_uint32),
        ("distance", c_uint32),
        ("isa", c_uint32),
        ("caps", c_uint64),
        ("subpacket_bytes", c_uint64),
        ("min_shard_bytes", c_uint64),
        ("shard_multiple", c_uint64),
        ("plan_bytes", c_uint64),
        ("wire", LynxWireDescriptor),
        ("wire_hash", LynxHash),
    ]


class LynxRegion(Structure):
    _fields_ = [
        ("node", c_uint32),
        ("device", c_uint32),
        ("offset_align", c_uint32),
        ("mem_align", c_uint32),
        ("node_off", c_uint64),
        ("len", c_uint64),
        ("base", c_uint64),
        ("lo", c_uint64),
        ("hi", c_uint64),
        ("max_transfer", c_uint64),
    ]


class LynxIoLimits(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("policy", c_uint32),
        ("sector_bytes", c_uint32),
        ("max_extents_per_helper", c_uint32),
        ("max_extents", c_uint32),
        ("reserved", c_uint32),
        ("max_transfer", c_uint64),
        ("max_gap", c_uint64),
        ("overread_budget", c_uint64),
        ("max_read", c_uint64),
        ("max_helper_read", c_uint64),
        ("regions", POINTER(LynxRegion)),
        ("region_count", c_size_t),
        ("resident", POINTER(LynxRange)),
        ("resident_count", c_size_t),
        ("costs", c_void_p),
        ("cost_count", c_size_t),
    ]


class LynxRepairRequest(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("method", c_uint32),
        ("objective", c_uint32),
        ("flags", c_uint32),
        ("unavailable", LynxMask),
        ("slow", LynxMask),
        ("wanted", LynxMask),
        ("max_helpers", c_uint32),
        ("trust", c_uint32),
        ("leaf_bytes", c_uint32),
        ("route", c_uint32),
        ("target_rack", c_uint32),
        ("packet_bytes", c_uint32),
        ("slow_penalty", c_uint64),
        ("targets", POINTER(LynxRange)),
        ("target_count", c_size_t),
    ]


class LynxBuild(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("mode", c_uint32),
        ("storage", LynxRw),
        ("scratch", LynxRw),
        ("storage_bytes", c_size_t),
        ("scratch_bytes", c_size_t),
        ("plan", c_void_p),
    ]


class LynxSource(Structure):
    _fields_ = [
        ("kind", c_uint32),
        ("node", c_uint32),
        ("region", c_uint32),
        ("mem_align", c_uint32),
        ("off", c_uint64),
        ("len", c_uint64),
    ]


class LynxIoInfo(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("op", c_uint32),
        ("method", c_uint32),
        ("flags", c_uint32),
        ("helper_count", c_uint32),
        ("read_count", c_uint32),
        ("helpers", LynxMask),
        ("logical_bytes", c_uint64),
        ("cached_bytes", c_uint64),
        ("physical_bytes", c_uint64),
        ("overread_bytes", c_uint64),
        ("output_bytes", c_uint64),
        ("network_bytes", c_uint64),
        ("cross_rack_bytes", c_uint64),
        ("root_ingress", c_uint64),
        ("max_helper_bytes", c_uint64),
        ("max_helper_extents", c_uint32),
        ("witness_kind", c_uint32),
        ("trust", c_uint32),
        ("leaf_bytes", c_uint32),
        ("route", c_uint32),
        ("frame", c_uint32),
        ("regions", POINTER(LynxRegion)),
        ("region_count", c_size_t),
        ("exact", POINTER(LynxRange)),
        ("exact_count", c_size_t),
        ("sources", POINTER(LynxSource)),
        ("source_count", c_size_t),
        ("map", POINTER(LynxPiece)),
        ("map_count", c_size_t),
        ("outputs", POINTER(LynxRange)),
        ("output_count", c_size_t),
        ("wire_hash", LynxHash),
        ("recipe_hash", LynxHash),
        ("binding_hash", LynxHash),
    ]


class LynxLeaf(Structure):
    _fields_ = [("generation", c_uint64), ("digest", LynxHash)]


class LynxIntegrity(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("scheme", c_uint32),
        ("stripe_id", c_uint64),
        ("generation", c_uint64),
        ("expected_digest", LynxHash),
        ("leaves", POINTER(LynxLeaf)),
        ("leaf_count", c_size_t),
    ]


class LynxEc(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("mode", c_uint32),
        ("max_errors", c_uint32),
        ("flags", c_uint32),
        ("erased", LynxMask),
    ]


class LynxErrorReport(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("mode", c_uint32),
        ("errors", c_uint32),
        ("erasures", c_uint32),
        ("rank", c_uint32),
        ("authenticated", c_uint32),
        ("error_nodes", LynxMask),
        ("erased_nodes", LynxMask),
    ]


class LynxExec(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("workers", c_uint32),
        ("workspace", LynxRw),
        ("parallel_for", c_void_p),
        ("ctx", c_void_p),
        ("auth", POINTER(LynxIntegrity)),
        ("diag", c_void_p),
    ]


class LynxNeed(Structure):
    _fields_ = [
        ("struct_size", c_uint32),
        ("alignment", c_uint32),
        ("workspace_bytes", c_size_t),
        ("staging_bytes", c_size_t),
        ("state_bytes", c_size_t),
    ]


# Import-time ABI layout invariants matching include/lynx/lynx.h 1-to-1.
assert ctypes.sizeof(LynxWireDescriptor) == 64
assert ctypes.sizeof(LynxWireHeader) == 64
assert ctypes.sizeof(LynxHash) == 32
assert ctypes.sizeof(LynxMask) == 32
assert ctypes.sizeof(LynxRange) == 24
assert ctypes.sizeof(LynxPiece) == 32
assert ctypes.sizeof(LynxInfo) == 160
assert ctypes.sizeof(LynxRegion) == 64
assert ctypes.sizeof(LynxLeaf) == 40
assert ctypes.sizeof(LynxConfig) == 40
assert ctypes.sizeof(LynxEc) == 48
assert ctypes.sizeof(LynxErrorReport) == 88


_LIB: ctypes.CDLL | None = None
_LOAD_LOCK = threading.Lock()


def _library_names() -> tuple[str, str]:
    sys_name = platform.system().lower()
    if sys_name == "darwin":
        return "_liblynx.dylib", "liblynx.dylib"
    if sys_name == "windows":
        return "_liblynx.dll", "lynx.dll"
    return "_liblynx.so", "liblynx.so"


def _candidate_paths() -> list[Path]:
    names = _library_names()
    cands: list[Path] = []
    if env_path := os.environ.get("LYNX_LIB_PATH"):
        cands.append(Path(env_path))
    if env_dir := os.environ.get("LYNX_LIB_DIR"):
        d = Path(env_dir)
        for n in names:
            cands.append(d / n)

    pkg_dir = Path(__file__).resolve().parent
    for n in names:
        cands.append(pkg_dir / n)
    repo_build = pkg_dir.parent.parent.parent / "build"
    for n in names:
        cands.append(repo_build / n)
    return cands


def load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LOAD_LOCK:
        if _LIB is not None:
            return _LIB
        return _load_lib_locked()


def _load_lib_locked() -> ctypes.CDLL:
    global _LIB
    lib: ctypes.CDLL | None = None
    last_err: Exception | None = None
    for path in _candidate_paths():
        if path.is_file():
            try:
                lib = ctypes.CDLL(str(path))
                break
            except OSError as exc:
                last_err = exc

    if lib is None:
        try:
            lib = ctypes.CDLL(_library_names()[1])
        except OSError as exc:
            raise OSError(
                f"Could not load liblynx shared library. Run `python3 build_native.py` "
                f"or set LYNX_LIB_PATH / LYNX_LIB_DIR. Last error: {last_err or exc}"
            ) from exc

    # Configure exact C11 signatures.
    lib.lynx_abi_version.argtypes = []
    lib.lynx_abi_version.restype = c_uint32
    loaded_abi = int(lib.lynx_abi_version())
    if (loaded_abi >> 16) != (LYNX_ABI_VERSION >> 16):
        raise RuntimeError(
            f"liblynx major ABI mismatch: loaded 0x{loaded_abi:08x}, expected 0x{LYNX_ABI_VERSION:08x}"
        )

    lib.lynx_result_string.argtypes = [c_int32]
    lib.lynx_result_string.restype = c_char_p

    lib.lynx_detected_isa.argtypes = []
    lib.lynx_detected_isa.restype = c_uint32

    lib.lynx_alloc_aligned.argtypes = [c_size_t]
    lib.lynx_alloc_aligned.restype = c_void_p

    lib.lynx_free_aligned.argtypes = [c_void_p]
    lib.lynx_free_aligned.restype = None

    lib.lynx_wire_pack.argtypes = [POINTER(LynxWireHeader), POINTER(LynxWireDescriptor)]
    lib.lynx_wire_pack.restype = c_int32

    lib.lynx_wire_unpack.argtypes = [POINTER(LynxWireDescriptor), POINTER(LynxWireHeader)]
    lib.lynx_wire_unpack.restype = c_int32

    lib.lynx_inspect_wire.argtypes = [POINTER(LynxWireDescriptor), POINTER(LynxConfig)]
    lib.lynx_inspect_wire.restype = c_int32

    lib.lynx_describe.argtypes = [POINTER(LynxConfig), POINTER(LynxWireDescriptor), c_uint32, POINTER(LynxInfo)]
    lib.lynx_describe.restype = c_int32

    lib.lynx_plan_create.argtypes = [
        POINTER(LynxConfig),
        POINTER(LynxWireDescriptor),
        c_uint32,
        c_void_p,
        c_size_t,
        POINTER(c_void_p),
    ]
    lib.lynx_plan_create.restype = c_int32

    lib.lynx_plan_info.argtypes = [c_void_p, POINTER(LynxInfo)]
    lib.lynx_plan_info.restype = c_int32

    lib.lynx_plan_destroy.argtypes = [c_void_p]
    lib.lynx_plan_destroy.restype = None

    lib.lynx_io_plan_info.argtypes = [c_void_p, POINTER(LynxIoInfo)]
    lib.lynx_io_plan_info.restype = c_int32

    lib.lynx_io_plan_destroy.argtypes = [c_void_p]
    lib.lynx_io_plan_destroy.restype = None

    lib.lynx_requirements.argtypes = [
        c_void_p, c_uint32, c_void_p, POINTER(LynxEc), c_uint32, c_size_t, POINTER(LynxNeed)
    ]
    lib.lynx_requirements.restype = c_int32

    lib.lynx_encode.argtypes = [c_void_p, POINTER(LynxIn), POINTER(LynxOut), POINTER(LynxExec)]
    lib.lynx_encode.restype = c_int32

    lib.lynx_digest.argtypes = [
        c_void_p, POINTER(LynxIn), c_uint64, c_uint64, POINTER(LynxRange), POINTER(LynxHash), POINTER(LynxExec)
    ]
    lib.lynx_digest.restype = c_int32

    lib.lynx_verify.argtypes = [c_void_p, POINTER(LynxIn), POINTER(LynxExec)]
    lib.lynx_verify.restype = c_int32

    lib.lynx_plan_repair.argtypes = [c_void_p, POINTER(LynxRepairRequest), c_void_p, POINTER(LynxBuild)]
    lib.lynx_plan_repair.restype = c_int32

    lib.lynx_repair_from_slices.argtypes = [c_void_p, c_void_p, POINTER(LynxIn), POINTER(LynxOut), POINTER(LynxExec)]
    lib.lynx_repair_from_slices.restype = c_int32

    lib.lynx_repair_flat.argtypes = [
        c_void_p, c_void_p, c_uint32, POINTER(LynxHash),
        c_void_p, c_size_t, POINTER(LynxPiece), c_size_t,
        c_void_p, c_size_t, POINTER(LynxPiece), c_size_t,
        c_void_p, c_size_t,
        c_uint64, c_uint64, POINTER(LynxLeaf), c_size_t, c_void_p,
    ]
    lib.lynx_repair_flat.restype = c_int32

    lib.lynx_xor_diff.argtypes = [c_void_p, c_void_p, c_void_p, c_size_t]
    lib.lynx_xor_diff.restype = c_int32

    lib.lynx_locate.argtypes = [c_void_p, POINTER(LynxEc), POINTER(LynxIn), POINTER(LynxErrorReport), POINTER(LynxExec)]
    lib.lynx_locate.restype = c_int32

    lib.lynx_correct.argtypes = [c_void_p, POINTER(LynxEc), POINTER(LynxOut), POINTER(LynxErrorReport), POINTER(LynxExec)]
    lib.lynx_correct.restype = c_int32

    _LIB = lib
    return lib
