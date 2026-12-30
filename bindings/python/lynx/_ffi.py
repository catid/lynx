"""Low-level ctypes FFI definitions for Lynx v2.0 (include/lynx/lynx.h)."""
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

LYNX_VERSION_MAJOR = 2
LYNX_VERSION_MINOR = 0
LYNX_VERSION_PATCH = 2
LYNX_ABI_VERSION = 0x00020000
LYNX_MAX_PLAN_BYTES = 8192
LYNX_WIRE_VERSION = 1
LYNX_WIRE_DESCRIPTOR_BYTES = 64
LYNX_HASH_BYTES = 32
LYNX_ALIGNMENT = 64
LYNX_GRANULARITY = 64
LYNX_MAX_NODES = 256
LYNX_MAX_WORKERS = 256
LYNX_WIRE_MAGIC = b"LYNX"
LYNX_WIRE_MAGIC_BYTES = 4
LYNX_ZERO = 0xffffffff
LYNX_EC_MAX_RADIUS = 0xffffffff
# Domain labels omit the terminating NUL. The C preimage lengths include it.
LYNX_STRIPE_DIGEST_DOMAIN = b"LYNX-STRIPE-V2"
LYNX_SHARD_DIGEST_DOMAIN = b"LYNX-SHARD-V2"
LYNX_SHARD_DIGEST_DOMAIN_BYTES = 14
LYNX_STRIPE_DIGEST_DOMAIN_BYTES = 15
LYNX_LEAF_DIGEST_DOMAIN = b"LYNX-LEAF-V1"
LYNX_LEAF_DIGEST_DOMAIN_BYTES = 13
LYNX_WIRE_OFF_MAGIC = 0x00
LYNX_WIRE_OFF_WIRE_VERSION = 0x04
LYNX_WIRE_OFF_FAMILY = 0x06
LYNX_WIRE_OFF_PROFILE = 0x08
LYNX_WIRE_OFF_LAYOUT = 0x0A
LYNX_WIRE_OFF_LAYOUT_PARAMETER = 0x0C
LYNX_WIRE_OFF_K = 0x10
LYNX_WIRE_OFF_R = 0x14
LYNX_WIRE_OFF_L = 0x18
LYNX_WIRE_OFF_ALPHA = 0x1C
LYNX_WIRE_OFF_SHARD_BYTES = 0x20
LYNX_WIRE_OFF_FIELD_TAG = 0x28
LYNX_WIRE_OFF_RING_PARAM = 0x2C
LYNX_WIRE_OFF_GENERATOR_TAG = 0x30
LYNX_WIRE_OFF_GROUP_TAG = 0x34
LYNX_WIRE_OFF_RESERVED0 = 0x38
LYNX_WIRE_OFF_RESERVED1 = 0x3C
LYNX_CAP_MDS = 1 << 0
LYNX_CAP_MR = 1 << 1
LYNX_CAP_BDD = 1 << 11
LYNX_CAP_AUTH_PMDS = 1 << 13
LYNX_CAP_LEAVES = 1 << 14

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
LYNX_AUTH_REQUIRED = -22
LYNX_STALE = -24
LYNX_DUPLICATE = -25
LYNX_BAD_STATE = -26

LYNX_CODE_CLAY = 1
LYNX_CODE_WIDE = 2
LYNX_CODE_LRC = 3

LYNX_PROFILE_AUTO = 0
LYNX_PROFILE_CLAY_SHARED16 = 101
LYNX_PROFILE_SHARED16_R6 = 105
LYNX_PROFILE_FLAT64_R6 = 106
LYNX_PROFILE_TRANSPOSE_FLAT_T16 = 230
LYNX_PROFILE_LRC_MR_SUMRANK = 300
LYNX_PROFILE_LRC_MR2_GF8 = 311
LYNX_PROFILE_LRC_MR3_GF8 = 312

LYNX_LAYOUT_AUTO = 0
LYNX_LAYOUT_LINEAR = 1
LYNX_LAYOUT_SHARED_ROTATE = 7
LYNX_LAYOUT_CIRCULAR_INTERLEAVED = 8
LYNX_LAYOUT_DIAGONAL_MDS = 9

LYNX_ISA_AUTO = 0
LYNX_ISA_SCALAR = 1
LYNX_ISA_SSSE3 = 2
LYNX_ISA_AVX2 = 3
LYNX_ISA_AVX2_GFNI = 4
LYNX_ISA_AVX512 = 5
LYNX_ISA_AVX512_GFNI = 6
LYNX_ISA_NEON = 7
LYNX_ISA_WASM_SIMD128 = 8

LYNX_OP_ENCODE = 1
LYNX_OP_REPAIR = 2
LYNX_OP_VERIFY = 5
LYNX_OP_LOCATE = 6
LYNX_OP_CORRECT = 7
LYNX_OP_DIGEST = 13

LYNX_OBJECT = 1
LYNX_MUTABLE = 2
LYNX_ARCHIVE = 3

LYNX_DATA = 1
LYNX_LOCAL = 2
LYNX_GLOBAL = 3

LYNX_EXACT_SLOTS = 0
LYNX_SOURCE_SLOTS = 1

LYNX_IO_EXACT = 0
LYNX_IO_DEVICE = 1

LYNX_STORED = 0

LYNX_READ = 1
LYNX_RESIDENT = 2

LYNX_REPAIR_AUTO = 0
LYNX_SINGLE = 1
LYNX_PAIR = 2
LYNX_FULL = 4
LYNX_LOCAL_GROUP = 6
LYNX_MULTI = 8

LYNX_MIN_COST = 1
LYNX_MIN_FANOUT = 2
LYNX_MIN_TIME = 3
LYNX_MIN_BYTES = 4

LYNX_TRUST_INPUTS = 1
LYNX_REQUIRE_LEAVES = 2

LYNX_STRIPE_SHA256 = 1
LYNX_LEAF_SHA256 = 2
LYNX_HELPER_AND_TARGET_SHA256 = 3

LYNX_EC_BOUNDED_DISTANCE = 0
LYNX_EC_AUTH_PMDS = 2

LynxTaskFn = ctypes.CFUNCTYPE(None, c_void_p, c_uint32, c_size_t, c_size_t)
LynxParallelForFn = ctypes.CFUNCTYPE(None, c_void_p, c_uint32, c_size_t, LynxTaskFn, c_void_p)


class LynxWire(Structure):
    _fields_ = [
        ("bytes", c_uint8 * LYNX_WIRE_DESCRIPTOR_BYTES),
    ]


class LynxWireHeader(Structure):
    _fields_ = [
        ("magic", c_uint8 * LYNX_WIRE_MAGIC_BYTES),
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
    _fields_ = [
        ("bytes", c_uint8 * LYNX_HASH_BYTES),
    ]


class LynxMask(Structure):
    _fields_ = [
        ("words", c_uint64 * 4),
    ]


class LynxRo(Structure):
    _fields_ = [
        ("data", c_void_p),
        ("bytes", c_size_t),
    ]


class LynxRw(Structure):
    _fields_ = [
        ("data", c_void_p),
        ("bytes", c_size_t),
    ]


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
        ("reserved", c_uint32),
        ("space", c_uint32),
        ("buffers", POINTER(LynxRo)),
        ("count", c_size_t),
        ("pieces", POINTER(LynxPiece)),
        ("piece_count", c_size_t),
        ("binding", POINTER(LynxHash)),
    ]


class LynxOut(Structure):
    _fields_ = [
        ("reserved", c_uint32),
        ("flags", c_uint32),
        ("buffers", POINTER(LynxRw)),
        ("count", c_size_t),
        ("pieces", POINTER(LynxPiece)),
        ("piece_count", c_size_t),
    ]


class LynxConfig(Structure):
    _fields_ = [
        ("profile", c_uint32),
        ("layout", c_uint32),
        ("layout_parameter", c_uint32),
        ("k", c_uint32),
        ("r", c_uint32),
        ("l", c_uint32),
        ("shard_bytes", c_uint64),
    ]


class LynxWorkload(Structure):
    _fields_ = [
        ("workload", c_uint32),
        ("min_distance", c_uint32),
        ("require_caps", c_uint64),
    ]


class LynxInfo(Structure):
    _fields_ = [
        ("profile", c_uint32),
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
        ("wire", LynxWire),
        ("wire_hash", LynxHash),
    ]


class LynxNodeInfo(Structure):
    _fields_ = [
        ("node", c_uint32),
        ("kind", c_uint32),
        ("local_group", c_uint32),
        ("rack_group", c_uint32),
        ("repair_group", c_uint32),
        ("position", c_uint32),
        ("caps", c_uint64),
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


class LynxCost(Structure):
    _fields_ = [
        ("rack", c_uint32),
        ("reserved", c_uint32),
        ("price", c_uint64),
        ("setup_ns", c_uint64),
        ("request_ns", c_uint64),
        ("bytes_per_sec", c_uint64),
    ]


class LynxPlaneExtent(Structure):
    _fields_ = [
        ("offset", c_uint64),
        ("length", c_uint64),
        ("component", c_uint32),
        ("repair_group", c_uint32),
    ]


class LynxIoPolicy(Structure):
    _fields_ = [
        ("policy", c_uint32),
        ("sector_bytes", c_uint32),
        ("max_extents_per_helper", c_uint32),
        ("reserved", c_uint32),
        ("max_overread_bytes", c_uint64),
        ("max_read_bytes", c_uint64),
        ("regions", POINTER(LynxRegion)),
        ("region_count", c_size_t),
        ("resident", POINTER(LynxRange)),
        ("resident_count", c_size_t),
        ("helper_price", POINTER(LynxCost)),
        ("helper_price_count", c_size_t),
    ]


class LynxRepairRequest(Structure):
    _fields_ = [
        ("unavailable", LynxMask),
        ("wanted", LynxMask),
        ("slow", LynxMask),
        ("method", c_uint32),
        ("objective", c_uint32),
        ("trust", c_uint32),
        ("max_helpers", c_uint32),
    ]


class LynxRepairSizes(Structure):
    _fields_ = [
        ("storage_bytes", c_size_t),
        ("scratch_bytes", c_size_t),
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


class LynxScheduleInfo(Structure):
    _fields_ = [
        ("objective", c_uint32),
        ("op", c_uint32),
        ("method", c_uint32),
        ("helper_count", c_uint32),
        ("read_count", c_uint32),
        ("max_helpers", c_uint32),
        ("helpers", LynxMask),
        ("logical_bytes", c_uint64),
        ("cached_bytes", c_uint64),
        ("physical_bytes", c_uint64),
        ("overread_bytes", c_uint64),
        ("output_bytes", c_uint64),
        ("max_helper_bytes", c_uint64),
        ("max_helper_extents", c_uint32),
        ("trust", c_uint32),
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
        ("source_nodes", POINTER(c_uint32)),
        ("output_nodes", POINTER(c_uint32)),
        ("wire_hash", LynxHash),
        ("recipe_hash", LynxHash),
        ("binding_hash", LynxHash),
    ]


class LynxFlatIo(Structure):
    _fields_ = [
        ("space", c_uint32),
        ("reserved", c_uint32),
        ("binding", POINTER(LynxHash)),
        ("src_data", c_void_p),
        ("src_bytes", c_size_t),
        ("input_pieces", POINTER(LynxPiece)),
        ("input_piece_count", c_size_t),
        ("dst_data", c_void_p),
        ("dst_bytes", c_size_t),
        ("output_pieces", POINTER(LynxPiece)),
        ("output_piece_count", c_size_t),
    ]


class LynxLeaf(Structure):
    _fields_ = [
        ("generation", c_uint64),
        ("digest", LynxHash),
    ]


class LynxIntegrity(Structure):
    _fields_ = [
        ("reserved", c_uint32),
        ("scheme", c_uint32),
        ("stripe_id", c_uint64),
        ("generation", c_uint64),
        ("expected_digest", LynxHash),
        ("leaves", POINTER(LynxLeaf)),
        ("leaf_count", c_size_t),
    ]


class LynxEcRequest(Structure):
    _fields_ = [
        ("mode", c_uint32),
        ("error_budget", c_uint32),
        ("erased", LynxMask),
    ]


class LynxEcResult(Structure):
    _fields_ = [
        ("reserved", c_uint32),
        ("mode", c_uint32),
        ("errors", c_uint32),
        ("erasures", c_uint32),
        ("rank", c_uint32),
        ("authenticated", c_uint32),
        ("error_nodes", LynxMask),
        ("erased_nodes", LynxMask),
    ]


class LynxDiag(Structure):
    _fields_ = [
        ("status", c_int32),
    ]


class LynxExec(Structure):
    _fields_ = [
        ("reserved", c_uint32),
        ("workers", c_uint32),
        ("workspace", LynxRw),
        ("parallel_for", LynxParallelForFn),
        ("ctx", c_void_p),
        ("auth", POINTER(LynxIntegrity)),
        ("diag", POINTER(LynxDiag)),
    ]


class LynxNeed(Structure):
    _fields_ = [
        ("alignment", c_size_t),
        ("workspace_bytes", c_size_t),
        ("staging_bytes", c_size_t),
    ]


class LynxJob(Structure):
    _fields_ = [
        ("reserved", c_uint32),
        ("flags", c_uint32),
        ("in", POINTER(LynxIn)),
        ("out", POINTER(LynxOut)),
        ("exec", POINTER(LynxExec)),
    ]


assert ctypes.sizeof(LynxWire) == 64
assert ctypes.sizeof(LynxWireHeader) == 64
assert ctypes.sizeof(LynxHash) == 32
assert ctypes.sizeof(LynxMask) == 32
assert ctypes.sizeof(LynxRange) == 24
assert ctypes.sizeof(LynxPiece) == 32
assert ctypes.sizeof(LynxConfig) == 32
assert ctypes.sizeof(LynxInfo) == 160
assert ctypes.sizeof(LynxRegion) == 64
assert ctypes.sizeof(LynxLeaf) == 40
assert ctypes.sizeof(LynxRepairRequest) == 112
assert ctypes.sizeof(LynxEcRequest) == 40
assert ctypes.sizeof(LynxEcResult) == 88
assert ctypes.sizeof(LynxPlaneExtent) == 24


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
    for p in sorted(pkg_dir.glob("_liblynx*")):
        if not p.name.startswith("_liblynx_workers") and p.suffix in (".so", ".dylib", ".dll", ".pyd"):
            if p not in cands:
                cands.append(p)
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

    lib.lynx_wire_pack.argtypes = [POINTER(LynxWireHeader), POINTER(LynxWire)]
    lib.lynx_wire_pack.restype = c_int32

    lib.lynx_wire_unpack.argtypes = [POINTER(LynxWire), POINTER(LynxWireHeader)]
    lib.lynx_wire_unpack.restype = c_int32

    lib.lynx_recommend_profile.argtypes = [POINTER(LynxConfig), POINTER(LynxWorkload), POINTER(LynxConfig)]
    lib.lynx_recommend_profile.restype = c_int32

    lib.lynx_describe.argtypes = [POINTER(LynxConfig), c_uint32, POINTER(LynxInfo)]
    lib.lynx_describe.restype = c_int32

    lib.lynx_inspect_wire.argtypes = [POINTER(LynxWire), c_uint32, POINTER(LynxInfo)]
    lib.lynx_inspect_wire.restype = c_int32

    lib.lynx_round_shard_bytes.argtypes = [POINTER(LynxConfig), c_uint64, POINTER(c_uint64)]
    lib.lynx_round_shard_bytes.restype = c_int32

    lib.lynx_plan_create.argtypes = [POINTER(LynxConfig), c_uint32, POINTER(c_void_p)]
    lib.lynx_plan_create.restype = c_int32

    lib.lynx_plan_from_wire.argtypes = [POINTER(LynxWire), c_uint32, POINTER(c_void_p)]
    lib.lynx_plan_from_wire.restype = c_int32

    lib.lynx_plan_init.argtypes = [POINTER(LynxConfig), c_uint32, c_void_p, c_size_t, POINTER(c_void_p)]
    lib.lynx_plan_init.restype = c_int32

    lib.lynx_plan_init_from_wire.argtypes = [POINTER(LynxWire), c_uint32, c_void_p, c_size_t, POINTER(c_void_p)]
    lib.lynx_plan_init_from_wire.restype = c_int32

    lib.lynx_plan_destroy.argtypes = [c_void_p]
    lib.lynx_plan_destroy.restype = None

    lib.lynx_plan_info.argtypes = [c_void_p, POINTER(LynxInfo)]
    lib.lynx_plan_info.restype = c_int32

    lib.lynx_node_info.argtypes = [c_void_p, c_uint32, POINTER(LynxNodeInfo)]
    lib.lynx_node_info.restype = c_int32

    lib.lynx_plane_info.argtypes = [c_void_p, c_uint32, c_uint32, POINTER(LynxPlaneExtent)]
    lib.lynx_plane_info.restype = c_int32

    lib.lynx_repair_sizes.argtypes = [c_void_p, POINTER(LynxRepairRequest), POINTER(LynxIoPolicy), POINTER(LynxRepairSizes)]
    lib.lynx_repair_sizes.restype = c_int32

    lib.lynx_prepare_repair.argtypes = [c_void_p, POINTER(LynxRepairRequest), POINTER(LynxIoPolicy), c_void_p, c_size_t, c_void_p, c_size_t, POINTER(c_void_p)]
    lib.lynx_prepare_repair.restype = c_int32

    lib.lynx_schedule_create.argtypes = [c_void_p, POINTER(LynxRepairRequest), POINTER(LynxIoPolicy), POINTER(c_void_p)]
    lib.lynx_schedule_create.restype = c_int32

    lib.lynx_rebind_sizes.argtypes = [c_void_p, c_void_p, POINTER(LynxIoPolicy), POINTER(LynxRepairSizes)]
    lib.lynx_rebind_sizes.restype = c_int32

    lib.lynx_rebind_io.argtypes = [c_void_p, c_void_p, POINTER(LynxIoPolicy), c_void_p, c_size_t, c_void_p, c_size_t, POINTER(c_void_p)]
    lib.lynx_rebind_io.restype = c_int32

    lib.lynx_schedule_info.argtypes = [c_void_p, POINTER(LynxScheduleInfo)]
    lib.lynx_schedule_info.restype = c_int32

    lib.lynx_schedule_destroy.argtypes = [c_void_p]
    lib.lynx_schedule_destroy.restype = None

    lib.lynx_requirements.argtypes = [c_void_p, c_uint32, c_void_p, POINTER(LynxEcRequest), c_uint32, c_size_t, POINTER(LynxNeed)]
    lib.lynx_requirements.restype = c_int32

    lib.lynx_encode_shards.argtypes = [c_void_p, POINTER(c_void_p), POINTER(c_void_p), c_void_p, c_size_t, POINTER(LynxExec)]
    lib.lynx_encode_shards.restype = c_int32

    lib.lynx_verify_shards.argtypes = [c_void_p, POINTER(c_void_p), c_void_p, c_size_t, POINTER(LynxExec)]
    lib.lynx_verify_shards.restype = c_int32

    lib.lynx_recover_erasures.argtypes = [c_void_p, LynxMask, POINTER(c_void_p), c_void_p, c_size_t, POINTER(LynxExec)]
    lib.lynx_recover_erasures.restype = c_int32

    lib.lynx_correct_errors.argtypes = [c_void_p, POINTER(LynxEcRequest), POINTER(c_void_p), c_void_p, c_size_t, POINTER(LynxEcResult), POINTER(LynxExec)]
    lib.lynx_correct_errors.restype = c_int32

    lib.lynx_repair_flat.argtypes = [c_void_p, c_void_p, POINTER(LynxFlatIo), c_void_p, c_size_t, POINTER(LynxExec)]
    lib.lynx_repair_flat.restype = c_int32

    lib.lynx_encode.argtypes = [c_void_p, POINTER(LynxIn), POINTER(LynxOut), POINTER(LynxExec)]
    lib.lynx_encode.restype = c_int32

    lib.lynx_verify.argtypes = [c_void_p, POINTER(LynxIn), POINTER(LynxExec)]
    lib.lynx_verify.restype = c_int32

    lib.lynx_repair_from_slices.argtypes = [c_void_p, c_void_p, POINTER(LynxIn), POINTER(LynxOut), POINTER(LynxExec)]
    lib.lynx_repair_from_slices.restype = c_int32

    lib.lynx_repair_batch.argtypes = [c_void_p, c_void_p, POINTER(POINTER(LynxJob)), c_size_t, POINTER(c_int32)]
    lib.lynx_repair_batch.restype = c_int32

    lib.lynx_locate.argtypes = [c_void_p, POINTER(LynxEcRequest), POINTER(LynxIn), POINTER(LynxEcResult), POINTER(LynxExec)]
    lib.lynx_locate.restype = c_int32

    lib.lynx_correct_views.argtypes = [c_void_p, POINTER(LynxEcRequest), POINTER(LynxOut), POINTER(LynxEcResult), POINTER(LynxExec)]
    lib.lynx_correct_views.restype = c_int32

    lib.lynx_digest.argtypes = [c_void_p, POINTER(LynxIn), c_uint64, c_uint64, POINTER(LynxRange), POINTER(LynxHash), POINTER(LynxExec)]
    lib.lynx_digest.restype = c_int32

    lib.lynx_xor_diff.argtypes = [c_void_p, c_void_p, c_void_p, c_size_t]
    lib.lynx_xor_diff.restype = c_int32

    _LIB = lib
    return lib
