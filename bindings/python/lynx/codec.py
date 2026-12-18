"""Idiomatic Python wrapper for Lynx v1.0 (LYNX_1.0)."""
from __future__ import annotations

import contextlib
import ctypes
import threading
from dataclasses import dataclass
from enum import IntEnum
from typing import Iterator, Sequence

from . import _ffi


class CodeFamily(IntEnum):
    AUTO = 0
    CLAY = 1
    WIDE = 2
    LRC = 3


class Profile(IntEnum):
    AUTO = 0
    CLAY_STANDARD = 100
    CLAY_SHARED16 = 101
    SHARED16_R6 = 105
    FLAT64_R6 = 106
    TRANSPOSE_FLAT_T16 = 230
    LRC_MR_SUMRANK = 300
    LRC_CAUCHY_OPT_DIST = 301


class Layout(IntEnum):
    AUTO = 0
    LINEAR = 1
    BALANCED = 2
    HOT_GROUP = 3
    SECTOR_AWARE = 4
    SHARED_ROTATE = 7


class Isa(IntEnum):
    AUTO = 0
    SCALAR = 1
    SSSE3 = 2
    AVX2 = 3
    AVX2_GFNI = 4
    AVX512 = 5
    AVX512_GFNI = 6
    NEON = 7


class RepairMode(IntEnum):
    AUTO = 0
    SINGLE = 1
    PAIR = 2
    FULL = 4
    LOCAL_GROUP = 6
    MULTI = 8


class EcMode(IntEnum):
    BOUNDED_DISTANCE = 0
    AUTH_MK = 1
    AUTH_PMDS = 2


class LynxError(RuntimeError):
    def __init__(self, op: str, code: int) -> None:
        icode = int(code)
        if -0x80000000 <= icode <= 0x7FFFFFFF:
            raw = _ffi.load_lib().lynx_result_string(icode)
            status_name = raw.decode("ascii", errors="replace") if raw else "LYNX_UNKNOWN"
        else:
            status_name = "LYNX_UNKNOWN"
        self.op = op
        self.code = icode
        self.status_name = status_name
        super().__init__(f"lynx.{op}: {self.status_name} ({self.code})")


def _check(op: str, rc: int) -> None:
    if rc != _ffi.LYNX_SUCCESS:
        raise LynxError(op, rc)


def _check_u32(op: str, val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"lynx.{op}: expected integer, got {type(val).__name__}")
    if val < 0 or val > 0xFFFFFFFF:
        raise LynxError(op, _ffi.LYNX_INVALID_ARGUMENT)
    return val


def _check_u64(op: str, val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"lynx.{op}: expected integer, got {type(val).__name__}")
    if val < 0 or val > 0xFFFFFFFFFFFFFFFF:
        raise LynxError(op, _ffi.LYNX_INVALID_ARGUMENT)
    return val


def _mask_from_nodes(op: str, nodes: Sequence[int], max_nodes: int = _ffi.LYNX_MAX_NODES) -> _ffi.LynxMask:
    limit = min(_ffi.LYNX_MAX_NODES, max_nodes)
    m = _ffi.LynxMask()
    for n in nodes:
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError(f"lynx.{op}: node index must be int, got {type(n).__name__}")
        if n < 0 or n >= limit:
            raise LynxError(op, _ffi.LYNX_INVALID_ARGUMENT)
        m.words[n >> 6] |= 1 << (n & 63)
    return m


def _nodes_from_mask(m: _ffi.LynxMask) -> tuple[int, ...]:
    out = []
    for w_idx in range(4):
        w = int(m.words[w_idx])
        while w:
            lsb = w & -w
            bit = lsb.bit_length() - 1
            out.append((w_idx << 6) + bit)
            w ^= lsb
    return tuple(out)


@dataclass(frozen=True)
class Config:
    family: int
    profile: int
    layout: int
    k: int
    r: int
    l: int
    shard_bytes: int
    layout_parameter: int = 0

    @classmethod
    def clay_shared16(cls, k: int, r: int, shard_bytes: int) -> Config:
        """Winner 1: Clay101 Shared16 (minimum-I/O MDS, alpha=16)."""
        return cls(CodeFamily.CLAY, Profile.CLAY_SHARED16, Layout.SHARED_ROTATE, k, r, 0, shard_bytes)

    @classmethod
    def shared16_r6(cls, k: int, shard_bytes: int) -> Config:
        """Additive r=6 Exact-MDS Shared16-r6 (all-node sub-K repair, alpha=16, k in [6,18])."""
        return cls(CodeFamily.CLAY, Profile.SHARED16_R6, Layout.SHARED_ROTATE, k, 6, 0, shard_bytes)

    @classmethod
    def flat64_r6(cls, k: int, shard_bytes: int) -> Config:
        """Additive r=6 Exact-MDS Flat64-r6 (compute-optimal alpha=6+4, k in [6,24])."""
        return cls(CodeFamily.CLAY, Profile.FLAT64_R6, Layout.LINEAR, k, 6, 0, shard_bytes)

    @classmethod
    def transpose_flat_t16(cls, k: int, r: int, shard_bytes: int) -> Config:
        """Winner 2: Cyc230 Flat-T16 (wide-stripe MDS, alpha=16)."""
        return cls(CodeFamily.WIDE, Profile.TRANSPOSE_FLAT_T16, Layout.LINEAR, k, r, 0, shard_bytes)

    @classmethod
    def lrc_mr_sumrank(cls, k: int, l: int, r: int, shard_bytes: int) -> Config:
        """Winner 3: LRC300 MR-SumRank (maximally recoverable LRC)."""
        return cls(CodeFamily.LRC, Profile.LRC_MR_SUMRANK, Layout.LINEAR, k, r, l, shard_bytes)

    @classmethod
    def lrc_cauchy(cls, k: int, l: int, r: int, shard_bytes: int) -> Config:
        """Winner 4: LRC301 Cauchy (optimal-distance Cauchy LRC)."""
        return cls(CodeFamily.LRC, Profile.LRC_CAUCHY_OPT_DIST, Layout.LINEAR, k, r, l, shard_bytes)

    def _to_c(self) -> _ffi.LynxConfig:
        c = _ffi.LynxConfig()
        c.struct_size = ctypes.sizeof(_ffi.LynxConfig)
        c.family = _check_u32("Config.family", self.family)
        c.profile = _check_u32("Config.profile", self.profile)
        c.layout = _check_u32("Config.layout", self.layout)
        c.layout_parameter = _check_u32("Config.layout_parameter", self.layout_parameter)
        c.k = _check_u32("Config.k", self.k)
        c.r = _check_u32("Config.r", self.r)
        c.l = _check_u32("Config.l", self.l)
        c.shard_bytes = _check_u64("Config.shard_bytes", self.shard_bytes)
        return c


@dataclass(frozen=True)
class PlanInfo:
    n: int
    alpha: int
    symbol_bytes: int
    distance: int
    isa: Isa
    caps: int
    subpacket_bytes: int
    min_shard_bytes: int
    shard_multiple: int
    plan_bytes: int
    wire: bytes
    wire_hash: bytes


@dataclass(frozen=True)
class SourceSlot:
    kind: int
    node: int
    region: int
    mem_align: int
    off: int
    length: int


@dataclass(frozen=True)
class Range:
    node: int
    role: int
    off: int
    length: int


@dataclass(frozen=True)
class IoInfo:
    op: int
    method: int
    helper_count: int
    read_count: int
    logical_bytes: int
    physical_bytes: int
    overread_bytes: int
    output_bytes: int
    sources: tuple[SourceSlot, ...]
    outputs: tuple[Range, ...]
    wire_hash: bytes
    recipe_hash: bytes
    binding_hash: bytes


@dataclass(frozen=True)
class StripeAuth:
    stripe_id: int
    generation: int
    expected_digest: bytes

    def _to_c(self) -> _ffi.LynxIntegrity:
        if len(self.expected_digest) != _ffi.LYNX_HASH_BYTES:
            raise ValueError("expected_digest must be 32 bytes")
        a = _ffi.LynxIntegrity()
        a.struct_size = ctypes.sizeof(_ffi.LynxIntegrity)
        a.scheme = _ffi.LYNX_STRIPE_SHA256
        a.stripe_id = _check_u64("StripeAuth.stripe_id", self.stripe_id)
        a.generation = _check_u64("StripeAuth.generation", self.generation)
        ctypes.memmove(a.expected_digest.bytes, self.expected_digest, _ffi.LYNX_HASH_BYTES)
        return a


@dataclass(frozen=True)
class ErrorReport:
    mode: EcMode
    errors: int
    erasures: int
    rank: int
    authenticated: bool
    error_nodes: tuple[int, ...]
    erased_nodes: tuple[int, ...]


def abi_version() -> int:
    return int(_ffi.load_lib().lynx_abi_version())


def detected_isa() -> Isa:
    return Isa(int(_ffi.load_lib().lynx_detected_isa()))


def _info_from_c(raw: _ffi.LynxInfo) -> PlanInfo:
    return PlanInfo(
        n=int(raw.n),
        alpha=int(raw.alpha),
        symbol_bytes=int(raw.symbol_bytes),
        distance=int(raw.distance),
        isa=Isa(int(raw.isa)),
        caps=int(raw.caps),
        subpacket_bytes=int(raw.subpacket_bytes),
        min_shard_bytes=int(raw.min_shard_bytes),
        shard_multiple=int(raw.shard_multiple),
        plan_bytes=int(raw.plan_bytes),
        wire=bytes(raw.wire.bytes),
        wire_hash=bytes(raw.wire_hash.bytes),
    )


def describe(cfg: Config, isa: Isa = Isa.AUTO) -> PlanInfo:
    isa_u32 = _check_u32("describe.isa", isa)
    lib = _ffi.load_lib()
    c_cfg = cfg._to_c()
    raw = _ffi.LynxInfo()
    raw.struct_size = ctypes.sizeof(_ffi.LynxInfo)
    _check("describe", lib.lynx_describe(ctypes.byref(c_cfg), None, isa_u32, ctypes.byref(raw)))
    return _info_from_c(raw)


def inspect_wire(wire: bytes) -> Config:
    if len(wire) != _ffi.LYNX_WIRE_DESCRIPTOR_BYTES:
        raise ValueError("wire descriptor must be 64 bytes")
    lib = _ffi.load_lib()
    c_wire = _ffi.LynxWireDescriptor()
    ctypes.memmove(c_wire.bytes, wire, _ffi.LYNX_WIRE_DESCRIPTOR_BYTES)
    c_cfg = _ffi.LynxConfig()
    c_cfg.struct_size = ctypes.sizeof(_ffi.LynxConfig)
    _check("inspect_wire", lib.lynx_inspect_wire(ctypes.byref(c_wire), ctypes.byref(c_cfg)))
    return Config(
        family=int(c_cfg.family),
        profile=int(c_cfg.profile),
        layout=int(c_cfg.layout),
        k=int(c_cfg.k),
        r=int(c_cfg.r),
        l=int(c_cfg.l),
        shard_bytes=int(c_cfg.shard_bytes),
        layout_parameter=int(c_cfg.layout_parameter),
    )


def xor_diff(old_data: bytes | bytearray, new_data: bytes | bytearray) -> bytes:
    if len(old_data) != len(new_data):
        raise LynxError("xor_diff", _ffi.LYNX_INVALID_SIZE)
    n = len(old_data)
    if n == 0:
        return b""
    lib = _ffi.load_lib()
    b1 = (ctypes.c_uint8 * n).from_buffer_copy(old_data)
    b2 = (ctypes.c_uint8 * n).from_buffer_copy(new_data)
    out = (ctypes.c_uint8 * n)()
    _check("xor_diff", lib.lynx_xor_diff(b1, b2, out, n))
    return bytes(out)


class Workspace:
    """Reusable 64-byte aligned execution workspace (thread-safe via per-workspace RLock)."""

    def __init__(self, initial_bytes: int = 0) -> None:
        self._lock = threading.RLock()
        self._lib = _ffi.load_lib()
        self._ptr: int | None = None
        self._cap: int = 0
        if isinstance(initial_bytes, bool) or not isinstance(initial_bytes, int):
            raise TypeError(f"lynx.Workspace: expected int, got {type(initial_bytes).__name__}")
        if initial_bytes < 0 or initial_bytes > 0x7FFFFFFFFFFFFFFF:
            raise LynxError("Workspace.__init__", _ffi.LYNX_INVALID_SIZE)
        if initial_bytes > 0:
            self.ensure(initial_bytes)

    def __copy__(self) -> Workspace:
        raise TypeError("cannot copy lynx.Workspace")

    def __deepcopy__(self, memo: object) -> Workspace:
        raise TypeError("cannot deepcopy lynx.Workspace")

    def __reduce__(self) -> object:
        raise TypeError("cannot pickle lynx.Workspace")

    def __reduce_ex__(self, _protocol: int) -> object:
        raise TypeError("cannot pickle lynx.Workspace")

    def ensure(self, needed: int) -> None:
        if isinstance(needed, bool) or not isinstance(needed, int):
            raise TypeError(f"lynx.Workspace.ensure: expected int, got {type(needed).__name__}")
        if needed < 0 or needed > 0x7FFFFFFFFFFFFFFF:
            raise LynxError("Workspace.ensure", _ffi.LYNX_INVALID_SIZE)
        with self._lock:
            if needed <= self._cap:
                return
            ptr = self._lib.lynx_alloc_aligned(needed)
            if not ptr:
                raise LynxError("Workspace.ensure", _ffi.LYNX_OUT_OF_MEMORY)
            if self._ptr:
                self._lib.lynx_free_aligned(self._ptr)
            self._ptr = ptr
            self._cap = needed

    def close(self) -> None:
        with self._lock:
            if self._ptr:
                self._lib.lynx_free_aligned(self._ptr)
                self._ptr = None
                self._cap = 0

    def __enter__(self) -> Workspace:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class RepairSchedule:
    """Immutable slice-planned repair schedule borrowing its parent Plan."""

    def __init__(self, parent: Plan, sched_ptr: int, arena_ptr: int | None) -> None:
        self._lock = threading.Lock()
        self._inflight = 0
        self._registered = False
        self._lib = _ffi.load_lib()
        self._parent: Plan | None = parent
        self._ptr: int | None = sched_ptr
        self._arena: int | None = arena_ptr

    def __copy__(self) -> RepairSchedule:
        raise TypeError("cannot copy lynx.RepairSchedule")

    def __deepcopy__(self, memo: object) -> RepairSchedule:
        raise TypeError("cannot deepcopy lynx.RepairSchedule")

    def __reduce__(self) -> object:
        raise TypeError("cannot pickle lynx.RepairSchedule")

    def __reduce_ex__(self, _protocol: int) -> object:
        raise TypeError("cannot pickle lynx.RepairSchedule")

    @contextlib.contextmanager
    def _pin(self, expected_parent: Plan | None = None) -> Iterator[int]:
        with self._lock:
            if not self._ptr:
                raise RuntimeError("lynx.RepairSchedule is closed")
            if expected_parent is not None and self._parent is not expected_parent:
                raise LynxError("RepairSchedule", _ffi.LYNX_INVALID_ARGUMENT)
            self._inflight += 1
            ptr = self._ptr
        try:
            yield ptr
        finally:
            with self._lock:
                self._inflight -= 1

    def io_info(self) -> IoInfo:
        with self._pin() as ptr:
            raw = _ffi.LynxIoInfo()
            raw.struct_size = ctypes.sizeof(_ffi.LynxIoInfo)
            _check("RepairSchedule.io_info", self._lib.lynx_io_plan_info(ptr, ctypes.byref(raw)))
            sources = tuple(
                SourceSlot(
                    kind=int(raw.sources[i].kind),
                    node=int(raw.sources[i].node),
                    region=int(raw.sources[i].region),
                    mem_align=int(raw.sources[i].mem_align),
                    off=int(raw.sources[i].off),
                    length=int(raw.sources[i].len),
                )
                for i in range(int(raw.source_count))
            )
            outputs = tuple(
                Range(
                    node=int(raw.outputs[i].node),
                    role=int(raw.outputs[i].role),
                    off=int(raw.outputs[i].off),
                    length=int(raw.outputs[i].len),
                )
                for i in range(int(raw.output_count))
            )
            return IoInfo(
                op=int(raw.op),
                method=int(raw.method),
                helper_count=int(raw.helper_count),
                read_count=int(raw.read_count),
                logical_bytes=int(raw.logical_bytes),
                physical_bytes=int(raw.physical_bytes),
                overread_bytes=int(raw.overread_bytes),
                output_bytes=int(raw.output_bytes),
                sources=sources,
                outputs=outputs,
                wire_hash=bytes(raw.wire_hash.bytes),
                recipe_hash=bytes(raw.recipe_hash.bytes),
                binding_hash=bytes(raw.binding_hash.bytes),
            )

    def close(self) -> None:
        with self._lock:
            if self._inflight > 0:
                raise LynxError("RepairSchedule.close", _ffi.LYNX_BAD_STATE)
            ptr = self._ptr
            arena = self._arena
            parent = self._parent
            was_reg = self._registered
            self._ptr = None
            self._arena = None
            self._parent = None
            self._registered = False
        if ptr:
            self._lib.lynx_io_plan_destroy(ptr)
        if arena:
            self._lib.lynx_free_aligned(arena)
        if parent is not None and was_reg:
            with parent._lock:
                parent._active_schedules -= 1

    def __enter__(self) -> RepairSchedule:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class Plan:
    """Immutable, placement-constructed Lynx codec plan (thread-safe via in-flight pinning)."""

    def __init__(self, cfg: Config, isa: Isa = Isa.AUTO) -> None:
        self._lock = threading.Lock()
        self._inflight = 0
        self._active_schedules = 0
        self._lib = _ffi.load_lib()
        self._ptr: int | None = None
        self._arena: int | None = None

        isa_u32 = _check_u32("Plan.__init__.isa", isa)
        info = describe(cfg, isa)
        arena = self._lib.lynx_alloc_aligned(info.plan_bytes)
        if not arena:
            raise LynxError("Plan.__init__", _ffi.LYNX_OUT_OF_MEMORY)
        c_cfg = cfg._to_c()
        out_plan = ctypes.c_void_p()
        rc = self._lib.lynx_plan_create(
            ctypes.byref(c_cfg), None, isa_u32, arena, info.plan_bytes, ctypes.byref(out_plan)
        )
        if rc != _ffi.LYNX_SUCCESS or not out_plan.value:
            self._lib.lynx_free_aligned(arena)
            raise LynxError("Plan.__init__", rc if rc != _ffi.LYNX_SUCCESS else _ffi.LYNX_INTERNAL_ERROR)

        self._ptr = int(out_plan.value)
        self._arena = arena
        self.k = cfg.k
        self.n = info.n
        self.parity_shards = info.n - cfg.k
        self.shard_bytes = cfg.shard_bytes

    @classmethod
    def from_wire(cls, wire: bytes, isa: Isa = Isa.AUTO) -> Plan:
        isa_u32 = _check_u32("Plan.from_wire.isa", isa)
        cfg = inspect_wire(wire)
        obj = cls.__new__(cls)
        obj._lock = threading.Lock()
        obj._inflight = 0
        obj._active_schedules = 0
        obj._lib = _ffi.load_lib()
        obj._ptr = None
        obj._arena = None

        c_wire = _ffi.LynxWireDescriptor()
        ctypes.memmove(c_wire.bytes, wire, _ffi.LYNX_WIRE_DESCRIPTOR_BYTES)
        raw_info = _ffi.LynxInfo()
        raw_info.struct_size = ctypes.sizeof(_ffi.LynxInfo)
        _check("Plan.from_wire", obj._lib.lynx_describe(None, ctypes.byref(c_wire), isa_u32, ctypes.byref(raw_info)))
        info = _info_from_c(raw_info)

        arena = obj._lib.lynx_alloc_aligned(info.plan_bytes)
        if not arena:
            raise LynxError("Plan.from_wire", _ffi.LYNX_OUT_OF_MEMORY)
        out_plan = ctypes.c_void_p()
        rc = obj._lib.lynx_plan_create(
            None, ctypes.byref(c_wire), isa_u32, arena, info.plan_bytes, ctypes.byref(out_plan)
        )
        if rc != _ffi.LYNX_SUCCESS or not out_plan.value:
            obj._lib.lynx_free_aligned(arena)
            raise LynxError("Plan.from_wire", rc if rc != _ffi.LYNX_SUCCESS else _ffi.LYNX_INTERNAL_ERROR)

        obj._ptr = int(out_plan.value)
        obj._arena = arena
        obj.k = cfg.k
        obj.n = info.n
        obj.parity_shards = info.n - cfg.k
        obj.shard_bytes = cfg.shard_bytes
        return obj

    def __copy__(self) -> Plan:
        raise TypeError("cannot copy lynx.Plan")

    def __deepcopy__(self, memo: object) -> Plan:
        raise TypeError("cannot deepcopy lynx.Plan")

    def __reduce__(self) -> object:
        raise TypeError("cannot pickle lynx.Plan")

    def __reduce_ex__(self, _protocol: int) -> object:
        raise TypeError("cannot pickle lynx.Plan")

    @contextlib.contextmanager
    def _pin(self) -> Iterator[int]:
        with self._lock:
            if not self._ptr:
                raise RuntimeError("lynx.Plan is closed")
            self._inflight += 1
            ptr = self._ptr
        try:
            yield ptr
        finally:
            with self._lock:
                self._inflight -= 1

    def close(self) -> None:
        with self._lock:
            if self._inflight > 0 or self._active_schedules > 0:
                raise LynxError("Plan.close", _ffi.LYNX_BAD_STATE)
            ptr = self._ptr
            arena = self._arena
            self._ptr = None
            self._arena = None
        if ptr:
            self._lib.lynx_plan_destroy(ptr)
        if arena:
            self._lib.lynx_free_aligned(arena)

    def __enter__(self) -> Plan:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def info(self) -> PlanInfo:
        with self._pin() as ptr:
            raw = _ffi.LynxInfo()
            raw.struct_size = ctypes.sizeof(_ffi.LynxInfo)
            _check("Plan.info", self._lib.lynx_plan_info(ptr, ctypes.byref(raw)))
            return _info_from_c(raw)

    @contextlib.contextmanager
    def _borrow_ws(
        self,
        ptr: int,
        op: int,
        sched_ptr: int | None,
        ec_ref: object,
        descriptors: int,
        ws: Workspace | None,
    ) -> Iterator[Workspace]:
        need = _ffi.LynxNeed()
        need.struct_size = ctypes.sizeof(_ffi.LynxNeed)
        _check(
            "requirements",
            self._lib.lynx_requirements(ptr, op, sched_ptr, ec_ref, 1, descriptors, ctypes.byref(need)),
        )
        req_bytes = int(need.workspace_bytes)
        if ws is not None:
            with ws._lock:
                ws.ensure(req_bytes)
                yield ws
        else:
            owned_ws = Workspace(req_bytes)
            try:
                with owned_ws._lock:
                    yield owned_ws
            finally:
                owned_ws.close()

    def encode(self, data_shards: Sequence[bytes | bytearray], ws: Workspace | None = None) -> list[bytearray]:
        with self._pin() as ptr:
            if len(data_shards) != self.k:
                raise LynxError("Plan.encode", _ffi.LYNX_INVALID_SIZE)

            in_keep = [(ctypes.c_uint8 * len(s)).from_buffer_copy(s) for s in data_shards]
            in_arr = (_ffi.LynxRo * self.k)()
            for i, buf in enumerate(in_keep):
                in_arr[i] = _ffi.LynxRo(ctypes.addressof(buf), len(buf))

            out_bufs = [bytearray(self.shard_bytes) for _ in range(self.parity_shards)]
            out_views = [(ctypes.c_uint8 * self.shard_bytes).from_buffer(b) for b in out_bufs]
            out_arr = (_ffi.LynxRw * self.parity_shards)()
            for i, buf in enumerate(out_views):
                out_arr[i] = _ffi.LynxRw(ctypes.addressof(buf), len(buf))

            with self._borrow_ws(ptr, _ffi.LYNX_OP_ENCODE, None, None, self.k + self.parity_shards, ws) as use_ws:
                in_v = _ffi.LynxIn(ctypes.sizeof(_ffi.LynxIn), _ffi.LYNX_EXACT_SLOTS, in_arr, self.k, None, 0, None)
                out_v = _ffi.LynxOut(ctypes.sizeof(_ffi.LynxOut), 0, out_arr, self.parity_shards, None, 0)
                ex = _ffi.LynxExec(
                    ctypes.sizeof(_ffi.LynxExec), 1, _ffi.LynxRw(use_ws._ptr, use_ws._cap), None, None, None, None
                )
                _check("Plan.encode", self._lib.lynx_encode(ptr, ctypes.byref(in_v), ctypes.byref(out_v), ctypes.byref(ex)))
                return out_bufs

    def stripe_digest(
        self, data_shards: Sequence[bytes | bytearray], stripe_id: int, generation: int, ws: Workspace | None = None
    ) -> bytes:
        stripe_id = _check_u64("Plan.stripe_digest.stripe_id", stripe_id)
        generation = _check_u64("Plan.stripe_digest.generation", generation)
        with self._pin() as ptr:
            if len(data_shards) != self.k:
                raise LynxError("Plan.stripe_digest", _ffi.LYNX_INVALID_SIZE)
            in_keep = [(ctypes.c_uint8 * len(s)).from_buffer_copy(s) for s in data_shards]
            in_arr = (_ffi.LynxRo * self.k)()
            for i, buf in enumerate(in_keep):
                in_arr[i] = _ffi.LynxRo(ctypes.addressof(buf), len(buf))

            with self._borrow_ws(ptr, _ffi.LYNX_OP_DIGEST, None, None, self.k, ws) as use_ws:
                in_v = _ffi.LynxIn(ctypes.sizeof(_ffi.LynxIn), _ffi.LYNX_EXACT_SLOTS, in_arr, self.k, None, 0, None)
                ex = _ffi.LynxExec(
                    ctypes.sizeof(_ffi.LynxExec), 1, _ffi.LynxRw(use_ws._ptr, use_ws._cap), None, None, None, None
                )
                out_h = _ffi.LynxHash()
                _check(
                    "Plan.stripe_digest",
                    self._lib.lynx_digest(
                        ptr, ctypes.byref(in_v), stripe_id, generation, None, ctypes.byref(out_h), ctypes.byref(ex)
                    ),
                )
                return bytes(out_h.bytes)

    def verify(
        self, shards: Sequence[bytes | bytearray], auth: StripeAuth | None = None, ws: Workspace | None = None
    ) -> None:
        with self._pin() as ptr:
            if len(shards) != self.n:
                raise LynxError("Plan.verify", _ffi.LYNX_INVALID_SIZE)
            in_keep = [(ctypes.c_uint8 * len(s)).from_buffer_copy(s) for s in shards]
            in_arr = (_ffi.LynxRo * self.n)()
            for i, buf in enumerate(in_keep):
                in_arr[i] = _ffi.LynxRo(ctypes.addressof(buf), len(buf))

            with self._borrow_ws(ptr, _ffi.LYNX_OP_VERIFY, None, None, self.n, ws) as use_ws:
                in_v = _ffi.LynxIn(ctypes.sizeof(_ffi.LynxIn), _ffi.LYNX_EXACT_SLOTS, in_arr, self.n, None, 0, None)
                c_auth = auth._to_c() if auth is not None else None
                ex = _ffi.LynxExec(
                    ctypes.sizeof(_ffi.LynxExec),
                    1,
                    _ffi.LynxRw(use_ws._ptr, use_ws._cap),
                    None,
                    None,
                    ctypes.pointer(c_auth) if c_auth is not None else None,
                    None,
                )
                _check("Plan.verify", self._lib.lynx_verify(ptr, ctypes.byref(in_v), ctypes.byref(ex)))

    def plan_repair(
        self,
        unavailable: Sequence[int],
        wanted: Sequence[int],
        mode: RepairMode = RepairMode.AUTO,
        *,
        sector_bytes: int = 0,
    ) -> RepairSchedule:
        sector_bytes = _check_u32("Plan.plan_repair.sector_bytes", sector_bytes)
        mode_u32 = _check_u32("Plan.plan_repair.mode", mode)
        with self._pin() as ptr:
            req = _ffi.LynxRepairRequest()
            req.struct_size = ctypes.sizeof(_ffi.LynxRepairRequest)
            req.method = mode_u32
            req.objective = _ffi.LYNX_MIN_BYTES
            req.unavailable = _mask_from_nodes("Plan.plan_repair", unavailable, self.n)
            req.wanted = _mask_from_nodes("Plan.plan_repair", wanted, self.n)
            req.trust = _ffi.LYNX_TRUST_INPUTS
            req.route = _ffi.LYNX_DIRECT

            lim = None
            lim_ptr = None
            if sector_bytes > 0:
                lim = _ffi.LynxIoLimits()
                lim.struct_size = ctypes.sizeof(_ffi.LynxIoLimits)
                lim.policy = _ffi.LYNX_IO_MIN_BYTES
                lim.sector_bytes = sector_bytes
                lim_ptr = ctypes.byref(lim)

            build = _ffi.LynxBuild()
            build.struct_size = ctypes.sizeof(_ffi.LynxBuild)
            build.mode = _ffi.LYNX_BOUND
            _check(
                "Plan.plan_repair(BOUND)",
                self._lib.lynx_plan_repair(ptr, ctypes.byref(req), lim_ptr, ctypes.byref(build)),
            )

            scratch = self._lib.lynx_alloc_aligned(build.scratch_bytes) if build.scratch_bytes else None
            if build.scratch_bytes and not scratch:
                raise LynxError("Plan.plan_repair", _ffi.LYNX_OUT_OF_MEMORY)
            storage = None
            built_plan_ptr = 0
            try:
                build.mode = _ffi.LYNX_MEASURE
                build.scratch = _ffi.LynxRw(scratch, build.scratch_bytes)
                _check(
                    "Plan.plan_repair(MEASURE)",
                    self._lib.lynx_plan_repair(ptr, ctypes.byref(req), lim_ptr, ctypes.byref(build)),
                )

                storage = self._lib.lynx_alloc_aligned(build.storage_bytes) if build.storage_bytes else None
                if build.storage_bytes and not storage:
                    raise LynxError("Plan.plan_repair", _ffi.LYNX_OUT_OF_MEMORY)
                build.mode = _ffi.LYNX_BUILD
                build.storage = _ffi.LynxRw(storage, build.storage_bytes)
                _check(
                    "Plan.plan_repair(BUILD)",
                    self._lib.lynx_plan_repair(ptr, ctypes.byref(req), lim_ptr, ctypes.byref(build)),
                )
                if not build.plan:
                    raise LynxError("Plan.plan_repair", _ffi.LYNX_INTERNAL_ERROR)
                built_plan_ptr = int(build.plan)
                sched = RepairSchedule(self, built_plan_ptr, storage)
                built_plan_ptr = 0
                storage = None
                with self._lock:
                    self._active_schedules += 1
                sched._registered = True
                return sched
            finally:
                if scratch:
                    self._lib.lynx_free_aligned(scratch)
                if built_plan_ptr:
                    self._lib.lynx_io_plan_destroy(built_plan_ptr)
                if storage:
                    self._lib.lynx_free_aligned(storage)

    def repair_shards(
        self, sched: RepairSchedule, all_shards: Sequence[bytes | bytearray], ws: Workspace | None = None
    ) -> list[bytearray]:
        with self._pin() as ptr, sched._pin(expected_parent=self) as sptr:
            if len(all_shards) != self.n:
                raise LynxError("Plan.repair_shards", _ffi.LYNX_INVALID_SIZE)

            io = sched.io_info()
            in_keep = []
            sb = self.shard_bytes
            for src in io.sources:
                if src.node < 0 or src.node >= len(all_shards):
                    raise LynxError("Plan.repair_shards", _ffi.LYNX_INVALID_ARGUMENT)
                sh = all_shards[src.node]
                if len(sh) != sb:
                    raise LynxError("Plan.repair_shards", _ffi.LYNX_INVALID_SIZE)
                if src.off < 0 or src.length < 0 or src.off > sb:
                    raise LynxError("Plan.repair_shards", _ffi.LYNX_BAD_SLICE)
                end = src.off + src.length
                if end <= sb:
                    chunk = sh[src.off:end]
                else:
                    # Zero-pad exclusively beyond plan.shard_bytes on sector-rounded tail reads!
                    chunk = bytearray(src.length)
                    avail = sb - src.off
                    chunk[:avail] = sh[src.off:sb]
                in_keep.append((ctypes.c_uint8 * src.length).from_buffer_copy(chunk))
            in_arr = (_ffi.LynxRo * len(in_keep))()
            for i, buf in enumerate(in_keep):
                in_arr[i] = _ffi.LynxRo(ctypes.addressof(buf), len(buf))

            out_bufs = [bytearray(o.length) for o in io.outputs]
            out_views = [(ctypes.c_uint8 * o.length).from_buffer(b) for o, b in zip(io.outputs, out_bufs)]
            out_arr = (_ffi.LynxRw * len(out_views))()
            for i, buf in enumerate(out_views):
                out_arr[i] = _ffi.LynxRw(ctypes.addressof(buf), len(buf))

            with self._borrow_ws(ptr, _ffi.LYNX_OP_REPAIR, sptr, None, len(in_keep) + len(out_views), ws) as use_ws:
                c_bind = _ffi.LynxHash()
                ctypes.memmove(c_bind.bytes, io.binding_hash, _ffi.LYNX_HASH_BYTES)
                in_v = _ffi.LynxIn(
                    ctypes.sizeof(_ffi.LynxIn),
                    _ffi.LYNX_SOURCE_SLOTS,
                    in_arr,
                    len(in_keep),
                    None,
                    0,
                    ctypes.pointer(c_bind),
                )
                out_v = _ffi.LynxOut(ctypes.sizeof(_ffi.LynxOut), 0, out_arr, len(out_views), None, 0)
                ex = _ffi.LynxExec(
                    ctypes.sizeof(_ffi.LynxExec), 1, _ffi.LynxRw(use_ws._ptr, use_ws._cap), None, None, None, None
                )
                _check(
                    "Plan.repair_shards",
                    self._lib.lynx_repair_from_slices(
                        ptr, sptr, ctypes.byref(in_v), ctypes.byref(out_v), ctypes.byref(ex)
                    ),
                )
                return out_bufs

    def repair_flat(
        self, sched: RepairSchedule, all_shards: Sequence[bytes | bytearray], ws: Workspace | None = None
    ) -> list[bytearray]:
        with self._pin() as ptr, sched._pin(expected_parent=self) as sptr:
            if len(all_shards) != self.n:
                raise LynxError("Plan.repair_flat", _ffi.LYNX_INVALID_SIZE)
            io = sched.io_info()

            src_blob = bytearray()
            in_pcs = (_ffi.LynxPiece * len(io.sources))()
            sb = self.shard_bytes
            for i, src in enumerate(io.sources):
                if src.node < 0 or src.node >= len(all_shards):
                    raise LynxError("Plan.repair_flat", _ffi.LYNX_INVALID_ARGUMENT)
                sh = all_shards[src.node]
                if len(sh) != sb:
                    raise LynxError("Plan.repair_flat", _ffi.LYNX_INVALID_SIZE)
                if src.off < 0 or src.length < 0 or src.off > sb:
                    raise LynxError("Plan.repair_flat", _ffi.LYNX_BAD_SLICE)
                off = len(src_blob)
                end = src.off + src.length
                if end <= sb:
                    src_blob.extend(sh[src.off:end])
                else:
                    # Zero-pad exclusively beyond plan.shard_bytes on sector-rounded tail reads!
                    avail = sb - src.off
                    src_blob.extend(sh[src.off:sb])
                    src_blob.extend(b"\x00" * (src.length - avail))
                in_pcs[i] = _ffi.LynxPiece(i, 0, 0, off, src.length)

            total_out = sum(o.length for o in io.outputs)
            dst_blob = bytearray(total_out)
            out_pcs = (_ffi.LynxPiece * len(io.outputs))()
            cur = 0
            for i, o in enumerate(io.outputs):
                out_pcs[i] = _ffi.LynxPiece(i, 0, 0, cur, o.length)
                cur += o.length

            src_view = (ctypes.c_uint8 * len(src_blob)).from_buffer(src_blob)
            dst_view = (ctypes.c_uint8 * len(dst_blob)).from_buffer(dst_blob)
            with self._borrow_ws(ptr, _ffi.LYNX_OP_REPAIR, sptr, None, 2 + len(io.sources) + len(io.outputs), ws) as use_ws:
                c_bind = _ffi.LynxHash()
                ctypes.memmove(c_bind.bytes, io.binding_hash, _ffi.LYNX_HASH_BYTES)
                _check(
                    "Plan.repair_flat",
                    self._lib.lynx_repair_flat(
                        ptr,
                        sptr,
                        _ffi.LYNX_SOURCE_SLOTS,
                        ctypes.byref(c_bind),
                        ctypes.addressof(src_view),
                        len(src_blob),
                        in_pcs,
                        len(io.sources),
                        ctypes.addressof(dst_view),
                        len(dst_blob),
                        out_pcs,
                        len(io.outputs),
                        use_ws._ptr,
                        use_ws._cap,
                        0,
                        0,
                        None,
                        0,
                        None,
                    ),
                )
                results: list[bytearray] = []
                cur = 0
                for o in io.outputs:
                    results.append(bytearray(dst_blob[cur : cur + o.length]))
                    cur += o.length
                return results

    def locate(
        self,
        mode: EcMode,
        shards: Sequence[bytes | bytearray],
        erased: Sequence[int] = (),
        auth: StripeAuth | None = None,
        ws: Workspace | None = None,
    ) -> ErrorReport:
        with self._pin() as ptr:
            if len(shards) != self.n:
                raise LynxError("Plan.locate", _ffi.LYNX_INVALID_SIZE)
            in_keep = [(ctypes.c_uint8 * len(s)).from_buffer_copy(s) for s in shards]
            in_arr = (_ffi.LynxRo * self.n)()
            for i, buf in enumerate(in_keep):
                in_arr[i] = _ffi.LynxRo(ctypes.addressof(buf), len(buf))

            mode_u32 = _check_u32("Plan.ec.mode", mode)
            ec = _ffi.LynxEc(ctypes.sizeof(_ffi.LynxEc), mode_u32, 0, 0, _mask_from_nodes("Plan.ec", erased, self.n))
            with self._borrow_ws(ptr, _ffi.LYNX_OP_LOCATE, None, ctypes.byref(ec), self.n, ws) as use_ws:
                in_v = _ffi.LynxIn(ctypes.sizeof(_ffi.LynxIn), _ffi.LYNX_EXACT_SLOTS, in_arr, self.n, None, 0, None)
                c_auth = auth._to_c() if auth is not None else None
                ex = _ffi.LynxExec(
                    ctypes.sizeof(_ffi.LynxExec),
                    1,
                    _ffi.LynxRw(use_ws._ptr, use_ws._cap),
                    None,
                    None,
                    ctypes.pointer(c_auth) if c_auth is not None else None,
                    None,
                )
                rep = _ffi.LynxErrorReport()
                rep.struct_size = ctypes.sizeof(_ffi.LynxErrorReport)
                _check(
                    "Plan.locate",
                    self._lib.lynx_locate(ptr, ctypes.byref(ec), ctypes.byref(in_v), ctypes.byref(rep), ctypes.byref(ex)),
                )
                return ErrorReport(
                    mode=EcMode(int(rep.mode)),
                    errors=int(rep.errors),
                    erasures=int(rep.erasures),
                    rank=int(rep.rank),
                    authenticated=bool(rep.authenticated),
                    error_nodes=_nodes_from_mask(rep.error_nodes),
                    erased_nodes=_nodes_from_mask(rep.erased_nodes),
                )

    def correct(
        self,
        mode: EcMode,
        shards: Sequence[bytearray],
        erased: Sequence[int] = (),
        auth: StripeAuth | None = None,
        ws: Workspace | None = None,
    ) -> ErrorReport:
        with self._pin() as ptr:
            if len(shards) != self.n:
                raise LynxError("Plan.correct", _ffi.LYNX_INVALID_SIZE)
            mode_u32 = _check_u32("Plan.ec.mode", mode)
            ec = _ffi.LynxEc(ctypes.sizeof(_ffi.LynxEc), mode_u32, 0, 0, _mask_from_nodes("Plan.ec", erased, self.n))
            c_auth = auth._to_c() if auth is not None else None
            out_views: list[ctypes.Array[ctypes.c_uint8]] | None = None
            out_arr = None
            out_v = None
            buf = None
            try:
                out_views = [(ctypes.c_uint8 * len(b)).from_buffer(b) for b in shards]
                out_arr = (_ffi.LynxRw * self.n)()
                for i, buf in enumerate(out_views):
                    out_arr[i] = _ffi.LynxRw(ctypes.addressof(buf), len(buf))
                buf = None
                with self._borrow_ws(ptr, _ffi.LYNX_OP_CORRECT, None, ctypes.byref(ec), self.n, ws) as use_ws:
                    out_v = _ffi.LynxOut(ctypes.sizeof(_ffi.LynxOut), 0, out_arr, self.n, None, 0)
                    ex = _ffi.LynxExec(
                        ctypes.sizeof(_ffi.LynxExec),
                        1,
                        _ffi.LynxRw(use_ws._ptr, use_ws._cap),
                        None,
                        None,
                        ctypes.pointer(c_auth) if c_auth is not None else None,
                        None,
                    )
                    rep = _ffi.LynxErrorReport()
                    rep.struct_size = ctypes.sizeof(_ffi.LynxErrorReport)
                    rc = self._lib.lynx_correct(
                        ptr, ctypes.byref(ec), ctypes.byref(out_v), ctypes.byref(rep), ctypes.byref(ex)
                    )
            finally:
                buf = None
                out_v = None
                out_arr = None
                if out_views is not None:
                    out_views.clear()
                out_views = None
            _check("Plan.correct", rc)
            return ErrorReport(
                mode=EcMode(int(rep.mode)),
                errors=int(rep.errors),
                erasures=int(rep.erasures),
                rank=int(rep.rank),
                authenticated=bool(rep.authenticated),
                error_nodes=_nodes_from_mask(rep.error_nodes),
                erased_nodes=_nodes_from_mask(rep.erased_nodes),
            )
