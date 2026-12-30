"""Storage erasure coding and physical repair schedules over Lynx 2.0."""
from __future__ import annotations

import contextlib
import ctypes
import os
import sys
import threading
from dataclasses import dataclass
from enum import IntEnum
from typing import Iterator, Sequence

from . import _ffi, _workers
from ._buffers import buffers

MAX_RADIUS = _ffi.LYNX_EC_MAX_RADIUS


class Profile(IntEnum):
    """Seven production profiles use byte grids (minimum m, multiple b).
    101 (1024, 1024), 105 (2048, 2048), 106 (4096, 512), 230 (1024, 1024),
    and 300, 311, 312 (64, 64). Pad to b * ceil(max(requested, m) / b).
    For Flat64 (106) the plane quantum is gcd(L6, L4).
    Clay101 (k = 6, 10, 12, 16, 20) and Shared16 R6 use reduced-subpacketization
    coupled-layer MDS. Uniform single-target reads average 5.95 S at 16+4
    and 3.50 S at 10+6 respectively, above the MSR cut-set bounds.
    """

    AUTO = 0
    CLAY_SHARED16 = 101
    SHARED16_R6 = 105
    FLAT64_R6 = 106
    TRANSPOSE_FLAT_T16 = 230
    LRC_MR_SUMRANK = 300
    LRC_MR2_GF8 = 311
    LRC_MR3_GF8 = 312


class IntegrityScheme(IntEnum):
    """C integrity scheme identifiers. Range schemes apply to repair only."""

    STRIPE_SHA256 = _ffi.LYNX_STRIPE_SHA256
    LEAF_SHA256 = _ffi.LYNX_LEAF_SHA256
    HELPER_AND_TARGET_SHA256 = _ffi.LYNX_HELPER_AND_TARGET_SHA256


class Layout(IntEnum):
    AUTO = 0
    LINEAR = 1
    SHARED_ROTATE = 7
    CIRCULAR_INTERLEAVED = 8
    DIAGONAL_MDS = 9


def _require_ints(op: str, *vals: int) -> None:
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, int):
            raise TypeError(f"lynx.{op}: expected integer, got {type(v).__name__}")


def lrc_logical_to_ring_slot(k: int, l: int, r: int, logical_node: int) -> int:
    _require_ints("lrc_logical_to_ring_slot", k, l, r, logical_node)
    n = k + l + r
    if l <= 0 or r <= 0 or k < l or (k % l) != 0 or n > 256 or logical_node < 0 or logical_node >= n:
        raise ValueError("invalid balanced LRC ring parameters")
    if logical_node < k:
        g_data = k // l
        return (logical_node % g_data) * l + (logical_node // g_data)
    return logical_node


def lrc_ring_slot_to_logical(k: int, l: int, r: int, ring_slot: int) -> int:
    _require_ints("lrc_ring_slot_to_logical", k, l, r, ring_slot)
    n = k + l + r
    if l <= 0 or r <= 0 or k < l or (k % l) != 0 or n > 256 or ring_slot < 0 or ring_slot >= n:
        raise ValueError("invalid balanced LRC ring parameters")
    if ring_slot < k:
        g_data = k // l
        return (ring_slot % l) * g_data + (ring_slot // l)
    return ring_slot


def flat_t16_logical_to_physical_slot(logical_node: int, stripe_id: int) -> int:
    _require_ints("flat_t16_logical_to_physical_slot", logical_node, stripe_id)
    if logical_node < 0 or logical_node >= 80 or stripe_id < 0 or stripe_id > 0xFFFFFFFFFFFFFFFF:
        raise ValueError("invalid Flat-T16 node or stripe_id")
    if logical_node >= 64:
        return logical_node
    a = 1 + (logical_node >> 4)
    s = stripe_id & 15
    p = 0
    for _ in range(4):
        if s & 1:
            p ^= a
        s >>= 1
        a <<= 1
        if a & 16:
            a ^= 0x13
    return (logical_node & 0x30) | ((logical_node & 15) ^ (p & 15))


def flat_t16_physical_to_logical_slot(physical_slot: int, stripe_id: int) -> int:
    return flat_t16_logical_to_physical_slot(physical_slot, stripe_id)


def flat_t16_diagonal_logical_to_physical_sector(
    node: int, total_sectors: int, logical_plane: int, plane_sector: int
) -> int:
    _require_ints("flat_t16_diagonal_logical_to_physical_sector", node, total_sectors, logical_plane, plane_sector)
    if (
        node < 0 or node >= 80
        or total_sectors < 16 or (total_sectors & 15) != 0
        or logical_plane < 0 or logical_plane >= 16
    ):
        raise ValueError("invalid Flat-T16 diagonal sector coordinates")
    l_sec = total_sectors >> 4
    if plane_sector < 0 or plane_sector >= l_sec:
        raise ValueError("invalid Flat-T16 diagonal plane_sector")
    a = 0 if node >= 64 else (1 + (node >> 4))
    g = node & 15
    delta = (a * l_sec) // 5
    pu = plane_sector + delta
    if pu >= l_sec:
        pu -= l_sec
    return (logical_plane ^ g) * l_sec + pu


def flat_t16_diagonal_physical_to_logical_sector(
    node: int, total_sectors: int, physical_sector: int
) -> tuple[int, int]:
    _require_ints("flat_t16_diagonal_physical_to_logical_sector", node, total_sectors, physical_sector)
    if (
        node < 0 or node >= 80
        or total_sectors < 16 or (total_sectors & 15) != 0
        or physical_sector < 0 or physical_sector >= total_sectors
    ):
        raise ValueError("invalid Flat-T16 diagonal physical sector")
    l_sec = total_sectors >> 4
    a = 0 if node >= 64 else (1 + (node >> 4))
    g = node & 15
    b = physical_sector // l_sec
    pu = physical_sector % l_sec
    delta = (a * l_sec) // 5
    sector = pu - delta if pu >= delta else pu + l_sec - delta
    return (b ^ g, sector)


class Isa(IntEnum):
    AUTO = 0
    SCALAR = 1
    SSSE3 = 2
    AVX2 = 3
    AVX2_GFNI = 4
    AVX512 = 5
    AVX512_GFNI = 6
    NEON = 7
    WASM_SIMD128 = 8


class RepairMode(IntEnum):
    AUTO = 0
    SINGLE = 1
    PAIR = 2
    FULL = 4
    LOCAL_GROUP = 6
    MULTI = 8


class RepairObjective(IntEnum):
    AUTO = 0
    MIN_COST = _ffi.LYNX_MIN_COST
    MIN_FANOUT = _ffi.LYNX_MIN_FANOUT
    MIN_TIME = _ffi.LYNX_MIN_TIME
    MIN_BYTES = _ffi.LYNX_MIN_BYTES


MIN_COST = _ffi.LYNX_MIN_COST
MIN_FANOUT = _ffi.LYNX_MIN_FANOUT
MIN_TIME = _ffi.LYNX_MIN_TIME
MIN_BYTES = _ffi.LYNX_MIN_BYTES


class WorkloadKind(IntEnum):
    AUTO = 0
    OBJECT = _ffi.LYNX_OBJECT
    MUTABLE = _ffi.LYNX_MUTABLE
    ARCHIVE = _ffi.LYNX_ARCHIVE


class NodeKind(IntEnum):
    DATA = _ffi.LYNX_DATA
    LOCAL = _ffi.LYNX_LOCAL
    GLOBAL = _ffi.LYNX_GLOBAL


class Trust(IntEnum):
    TRUST_INPUTS = _ffi.LYNX_TRUST_INPUTS
    REQUIRE_LEAVES = _ffi.LYNX_REQUIRE_LEAVES


class EcMode(IntEnum):
    BOUNDED_DISTANCE = 0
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


def _check_u16(op: str, val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"lynx.{op}: expected integer, got {type(val).__name__}")
    if val < 0 or val > 0xFFFF:
        raise LynxError(op, _ffi.LYNX_INVALID_ARGUMENT)
    return val


def _check_u32(op: str, val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"lynx.{op}: expected integer, got {type(val).__name__}")
    if val < 0 or val > 0xFFFFFFFF:
        raise LynxError(op, _ffi.LYNX_INVALID_ARGUMENT)
    return val


def _exact_bytes(op: str, data: object, expected_len: int) -> bytes:
    with buffers(1) as pin:
        view = pin(data)
        if view.len != expected_len:
            raise ValueError(f"{op} must be {expected_len} bytes")
        return ctypes.string_at(view.buf, expected_len)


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
    profile: Profile
    k: int
    r: int
    l: int
    shard_bytes: int
    layout: Layout = Layout.AUTO
    layout_parameter: int = 0

    @classmethod
    def clay4(cls, k: int, shard_bytes: int) -> Config:
        return cls(Profile.CLAY_SHARED16, k, 4, 0, shard_bytes)

    @classmethod
    def shared6(cls, k: int, shard_bytes: int) -> Config:
        return cls(Profile.SHARED16_R6, k, 6, 0, shard_bytes)

    @classmethod
    def flat6(cls, k: int, shard_bytes: int) -> Config:
        return cls(Profile.FLAT64_R6, k, 6, 0, shard_bytes)

    @classmethod
    def wide16(cls, shard_bytes: int, *, layout: Layout = Layout.AUTO) -> Config:
        return cls(Profile.TRANSPOSE_FLAT_T16, 64, 16, 0, shard_bytes, layout)

    @classmethod
    def wide16_diagonal(cls, shard_bytes: int) -> Config:
        return cls(Profile.TRANSPOSE_FLAT_T16, 64, 16, 0, shard_bytes, Layout.DIAGONAL_MDS)

    @classmethod
    def lrc_mr(cls, k: int, *, groups: int, globals: int, shard_bytes: int, layout: Layout = Layout.AUTO) -> Config:
        return cls(Profile.LRC_MR_SUMRANK, k, globals, groups, shard_bytes, layout)

    @classmethod
    def lrc_mr2(cls, k: int, *, globals: int = 3, shard_bytes: int, layout: Layout = Layout.AUTO) -> Config:
        return cls(Profile.LRC_MR2_GF8, k, globals, 2, shard_bytes, layout)

    @classmethod
    def lrc_mr3(cls, k: int, *, globals: int = 3, shard_bytes: int, layout: Layout = Layout.AUTO) -> Config:
        return cls(Profile.LRC_MR3_GF8, k, globals, 3, shard_bytes, layout)

    def _to_c(self) -> _ffi.LynxConfig:
        return _ffi.LynxConfig(
            _check_u32("profile", self.profile), _check_u32("layout", self.layout),
            _check_u32("layout_parameter", self.layout_parameter), _check_u32("k", self.k),
            _check_u32("r", self.r), _check_u32("l", self.l), _check_u64("shard_bytes", self.shard_bytes),
        )

    @classmethod
    def auto(cls, k: int, *, r: int, l: int = 0, shard_bytes: int, layout: Layout = Layout.AUTO) -> Config:
        return cls(Profile.AUTO, k, r, l, shard_bytes, layout)

    def round_shard_bytes(self, requested: int) -> int:
        return round_shard_bytes(self, requested)


@dataclass(frozen=True)
class Workload:
    workload: WorkloadKind | int = WorkloadKind.AUTO
    min_distance: int = 0
    require_caps: int = 0

    def _to_c(self) -> _ffi.LynxWorkload:
        return _ffi.LynxWorkload(
            _check_u32("workload", self.workload),
            _check_u32("min_distance", self.min_distance),
            _check_u64("require_caps", self.require_caps),
        )


@dataclass(frozen=True)
class NodeInfo:
    node: int
    kind: NodeKind | int
    local_group: int
    rack_group: int
    repair_group: int
    position: int
    caps: int


@dataclass(frozen=True)
class WireHeader:
    magic: bytes
    wire_version: int
    family: int
    profile: Profile | int
    layout: Layout | int
    layout_parameter: int
    k: int
    r: int
    l: int
    alpha: int
    shard_bytes: int
    field_tag: int
    ring_param: int
    generator_tag: int
    group_tag: int
    reserved0: int = 0
    reserved1: int = 0


@dataclass(frozen=True)
class BatchJob:
    sources: Sequence
    outputs: Sequence
    workspace: Workspace | None = None
    auth: LeafAuth | None = None
    whole_shards: bool = False


@dataclass(frozen=True)
class RepairRequest:
    unavailable: Sequence[int]
    wanted: Sequence[int]
    slow: Sequence[int] = ()
    method: RepairMode = RepairMode.AUTO
    objective: int = 0
    trust: int = 0
    max_helpers: int = 0

    def _to_c(self, n: int) -> _ffi.LynxRepairRequest:
        return _ffi.LynxRepairRequest(
            _mask_from_nodes("unavailable", self.unavailable, n),
            _mask_from_nodes("wanted", self.wanted, n),
            _mask_from_nodes("slow", self.slow, n),
            _check_u32("method", self.method), _check_u32("objective", self.objective),
            _check_u32("trust", self.trust), _check_u32("max_helpers", self.max_helpers),
        )


def _attach_resident(io: _ffi.LynxIoPolicy, resident: Sequence[Range]) -> _ffi.LynxIoPolicy:
    if resident:
        cnt = len(resident)
        arr = (_ffi.LynxRange * cnt)()
        for i, r in enumerate(resident):
            arr[i] = _ffi.LynxRange(
                _check_u32("resident.node", r.node),
                _check_u32("resident.role", r.role),
                _check_u64("resident.off", r.off),
                _check_u64("resident.length", r.length),
            )
        io.resident = arr
        io.resident_count = cnt
        io._resident_keepalive = arr  # type: ignore[attr-defined]
    return io


@dataclass(frozen=True)
class ExactReads:
    resident: Sequence[Range] = ()

    def _to_c(self) -> _ffi.LynxIoPolicy:
        return _attach_resident(_ffi.LynxIoPolicy(policy=_ffi.LYNX_IO_EXACT), self.resident)


@dataclass(frozen=True)
class DeviceReads:
    sector_bytes: int
    resident: Sequence[Range] = ()

    def _to_c(self) -> _ffi.LynxIoPolicy:
        size = _check_u32("sector_bytes", self.sector_bytes)
        if not size or size & (size - 1):
            raise LynxError("sector_bytes", _ffi.LYNX_INVALID_ARGUMENT)
        return _attach_resident(_ffi.LynxIoPolicy(policy=_ffi.LYNX_IO_DEVICE, sector_bytes=size), self.resident)


@dataclass(frozen=True)
class PlaneExtent:
    offset: int
    length: int
    component: int
    repair_group: int


@dataclass(frozen=True)
class PlanInfo:
    profile: Profile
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
    exact: tuple[Range, ...] = ()
    trust: int = _ffi.LYNX_TRUST_INPUTS


@dataclass(frozen=True)
class StripeAuth:
    """V2 commitment to ordered data shard digests for this stripe and generation."""

    stripe_id: int
    generation: int
    expected_digest: bytes

    def _to_c(self) -> _ffi.LynxIntegrity:
        dig = _exact_bytes("expected_digest", self.expected_digest, _ffi.LYNX_HASH_BYTES)
        a = _ffi.LynxIntegrity()
        a.scheme = IntegrityScheme.STRIPE_SHA256
        a.stripe_id = _check_u64("StripeAuth.stripe_id", self.stripe_id)
        a.generation = _check_u64("StripeAuth.generation", self.generation)
        a.expected_digest.bytes[:] = dig
        return a


@dataclass(frozen=True)
class Leaf:
    """Per-range LYNX-LEAF-V1 commitment for authenticated partial repair."""

    generation: int
    digest: bytes


@dataclass(frozen=True)
class LeafAuth:
    """Leaf commitment set for Schedule repair execution (LEAF_SHA256 or HELPER_AND_TARGET_SHA256)."""

    stripe_id: int
    generation: int
    leaves: Sequence[Leaf]
    scheme: IntegrityScheme = IntegrityScheme.LEAF_SHA256

    def _to_c_with_leaves(self) -> tuple[_ffi.LynxIntegrity, object]:
        scheme_u32 = _check_u32("LeafAuth.scheme", self.scheme)
        if scheme_u32 not in (_ffi.LYNX_LEAF_SHA256, _ffi.LYNX_HELPER_AND_TARGET_SHA256):
            raise LynxError("LeafAuth.scheme", _ffi.LYNX_INVALID_ARGUMENT)
        n = len(self.leaves)
        arr = (_ffi.LynxLeaf * n)()
        for i, leaf in enumerate(self.leaves):
            if not isinstance(leaf, Leaf):
                raise TypeError(f"lynx.LeafAuth.leaves[{i}]: expected Leaf, got {type(leaf).__name__}")
            ldig = _exact_bytes("Leaf.digest", leaf.digest, _ffi.LYNX_HASH_BYTES)
            arr[i].generation = _check_u64("Leaf.generation", leaf.generation)
            arr[i].digest.bytes[:] = ldig
        a = _ffi.LynxIntegrity()
        a.scheme = scheme_u32
        a.stripe_id = _check_u64("LeafAuth.stripe_id", self.stripe_id)
        a.generation = _check_u64("LeafAuth.generation", self.generation)
        if n > 0:
            a.leaves = arr
        a.leaf_count = n
        return a, arr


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
        profile=Profile(raw.profile),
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
    if not isinstance(cfg, Config):
        raise TypeError(f"lynx.describe: expected Config, got {type(cfg).__name__}")
    isa_u32 = _check_u32("describe.isa", isa)
    lib = _ffi.load_lib()
    c_cfg = cfg._to_c()
    raw = _ffi.LynxInfo()
    _check("describe", lib.lynx_describe(ctypes.byref(c_cfg), isa_u32, ctypes.byref(raw)))
    return _info_from_c(raw)


def round_shard_bytes(cfg: Config, requested: int) -> int:
    if not isinstance(cfg, Config):
        raise TypeError(f"lynx.round_shard_bytes: expected Config, got {type(cfg).__name__}")
    c_cfg = cfg._to_c()
    size = ctypes.c_uint64()
    _check("round_shard_bytes", _ffi.load_lib().lynx_round_shard_bytes(
        ctypes.byref(c_cfg), _check_u64("requested", requested), ctypes.byref(size)))
    return int(size.value)


def _wire(wire: bytes) -> _ffi.LynxWire:
    with buffers(1) as pin:
        view = pin(wire)
        if view.len != _ffi.LYNX_WIRE_DESCRIPTOR_BYTES:
            raise ValueError("wire descriptor must be 64 bytes")
        raw = _ffi.LynxWire()
        ctypes.memmove(raw.bytes, view.buf, view.len)
        return raw


def _config_from_wire(raw: _ffi.LynxWire) -> Config:
    h = _ffi.LynxWireHeader()
    _check("wire_unpack", _ffi.load_lib().lynx_wire_unpack(ctypes.byref(raw), ctypes.byref(h)))
    return Config(Profile(int(h.profile)), int(h.k), int(h.r), int(h.l), int(h.shard_bytes), Layout(int(h.layout)), int(h.layout_parameter))


def recommend_profile(requested: Config, workload: Workload | None = None) -> Config:
    if not isinstance(requested, Config):
        raise TypeError(f"lynx.recommend_profile: expected Config, got {type(requested).__name__}")
    c_req = requested._to_c()
    out = _ffi.LynxConfig()
    wl_ptr = None
    if workload is not None:
        if not isinstance(workload, Workload):
            raise TypeError(f"lynx.recommend_profile: expected Workload or None, got {type(workload).__name__}")
        c_wl = workload._to_c()
        wl_ptr = ctypes.byref(c_wl)
    _check("recommend_profile", _ffi.load_lib().lynx_recommend_profile(ctypes.byref(c_req), wl_ptr, ctypes.byref(out)))
    return Config(
        Profile(int(out.profile)),
        int(out.k),
        int(out.r),
        int(out.l),
        int(out.shard_bytes),
        Layout(int(out.layout)),
        int(out.layout_parameter),
    )


def wire_unpack(wire: bytes) -> WireHeader:
    raw = _wire(wire)
    h = _ffi.LynxWireHeader()
    _check("wire_unpack", _ffi.load_lib().lynx_wire_unpack(ctypes.byref(raw), ctypes.byref(h)))
    prof: Profile | int = int(h.profile)
    lay: Layout | int = int(h.layout)
    try:
        prof = Profile(prof)
    except ValueError:
        pass
    try:
        lay = Layout(lay)
    except ValueError:
        pass
    return WireHeader(
        magic=bytes(h.magic),
        wire_version=int(h.wire_version),
        family=int(h.family),
        profile=prof,
        layout=lay,
        layout_parameter=int(h.layout_parameter),
        k=int(h.k),
        r=int(h.r),
        l=int(h.l),
        alpha=int(h.alpha),
        shard_bytes=int(h.shard_bytes),
        field_tag=int(h.field_tag),
        ring_param=int(h.ring_param),
        generator_tag=int(h.generator_tag),
        group_tag=int(h.group_tag),
        reserved0=int(h.reserved0),
        reserved1=int(h.reserved1),
    )


def wire_pack(header: WireHeader) -> bytes:
    if not isinstance(header, WireHeader):
        raise TypeError(f"lynx.wire_pack: expected WireHeader, got {type(header).__name__}")
    magic_b = _exact_bytes("WireHeader.magic", header.magic, _ffi.LYNX_WIRE_MAGIC_BYTES)
    h = _ffi.LynxWireHeader()
    for i, b in enumerate(magic_b):
        h.magic[i] = b
    h.wire_version = _check_u16("wire_version", header.wire_version)
    h.family = _check_u16("family", header.family)
    h.profile = _check_u16("profile", header.profile)
    h.layout = _check_u16("layout", header.layout)
    h.layout_parameter = _check_u32("layout_parameter", header.layout_parameter)
    h.k = _check_u32("k", header.k)
    h.r = _check_u32("r", header.r)
    h.l = _check_u32("l", header.l)
    h.alpha = _check_u32("alpha", header.alpha)
    h.shard_bytes = _check_u64("shard_bytes", header.shard_bytes)
    h.field_tag = _check_u32("field_tag", header.field_tag)
    h.ring_param = _check_u32("ring_param", header.ring_param)
    h.generator_tag = _check_u32("generator_tag", header.generator_tag)
    h.group_tag = _check_u32("group_tag", header.group_tag)
    h.reserved0 = _check_u32("reserved0", header.reserved0)
    h.reserved1 = _check_u32("reserved1", header.reserved1)
    out = _ffi.LynxWire()
    _check("wire_pack", _ffi.load_lib().lynx_wire_pack(ctypes.byref(h), ctypes.byref(out)))
    return bytes(out.bytes)


def describe_wire(wire: bytes, isa: Isa = Isa.AUTO) -> PlanInfo:
    raw = _wire(wire)
    info = _ffi.LynxInfo()
    _check("describe_wire", _ffi.load_lib().lynx_inspect_wire(ctypes.byref(raw), _check_u32("isa", isa), ctypes.byref(info)))
    return _info_from_c(info)


def inspect_wire(wire: bytes, isa: Isa = Isa.AUTO) -> Config:
    raw = _wire(wire)
    info = _ffi.LynxInfo()
    _check("inspect_wire", _ffi.load_lib().lynx_inspect_wire(ctypes.byref(raw), _check_u32("isa", isa), ctypes.byref(info)))
    return _config_from_wire(raw)


def xor_diff(old_data: bytes | bytearray, new_data: bytes | bytearray) -> bytes:
    with buffers(3) as pin:
        a, b = pin(old_data), pin(new_data)
        if a.len != b.len:
            raise LynxError("xor_diff", _ffi.LYNX_INVALID_SIZE)
        result = bytearray(a.len)
        out = pin(result, True)
        _check("xor_diff", _ffi.load_lib().lynx_xor_diff(a.buf, b.buf, out.buf, a.len))
        return bytes(result)


class Workspace:
    """Reusable 64-byte aligned execution workspace (thread-safe via per-workspace RLock)."""

    def __init__(self, initial_bytes: int = 0) -> None:
        self._lock = threading.RLock()
        self._lib = _ffi.load_lib()
        self._ptr: int | None = None
        self._cap: int = 0
        if isinstance(initial_bytes, bool) or not isinstance(initial_bytes, int):
            raise TypeError(f"lynx.Workspace: expected int, got {type(initial_bytes).__name__}")
        if initial_bytes < 0 or initial_bytes > sys.maxsize:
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
        if needed < 0 or needed > sys.maxsize:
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


def _check_count(op: str, items: Sequence, expected: int) -> None:
    if len(items) != expected:
        raise LynxError(op, _ffi.LYNX_INVALID_SIZE)


def _table(pin, shards: Sequence, count: int, size: int, *, writable=False, views=False):
    _check_count("shards", shards, count)
    table = ((_ffi.LynxRo if views else ctypes.c_void_p) * count)()
    for i in range(count):
        buf = pin(shards[i], writable)
        if buf.len != size:
            raise LynxError("shard_bytes", _ffi.LYNX_INVALID_SIZE)
        table[i] = _ffi.LynxRo(buf.buf, size) if views else buf.buf
    return table


class Plan:
    """Immutable plan. With workers > 1 the calling thread participates as worker zero."""

    def __init__(self, cfg: Config, isa: Isa = Isa.AUTO, *, workers: int = 1) -> None:
        self._init(cfg, isa, workers, None)

    @classmethod
    def from_wire(cls, wire: bytes, isa: Isa = Isa.AUTO, *, workers: int = 1) -> Plan:
        obj = cls.__new__(cls)
        raw = _wire(wire)
        obj._init(_config_from_wire(raw), isa, workers, raw)
        return obj

    def _init(self, cfg: Config, isa: Isa, workers: int, wire: _ffi.LynxWire | None) -> None:
        self._lock = threading.Lock()
        self._inflight = self._active_schedules = 0
        self._lib = _ffi.load_lib()
        self._ptr = self._pool = None
        self._workers = _check_u32("workers", workers)
        if not 1 <= workers <= 256:
            raise LynxError("workers", _ffi.LYNX_INVALID_ARGUMENT)
        tier = _check_u32("isa", isa)
        out = ctypes.c_void_p()
        if not isinstance(cfg, Config):
            raise TypeError(f"lynx.Plan: expected Config, got {type(cfg).__name__}")
        if wire is None:
            c_cfg = cfg._to_c()
            _check("plan_create", self._lib.lynx_plan_create(ctypes.byref(c_cfg), tier, ctypes.byref(out)))
        else:
            _check("plan_from_wire", self._lib.lynx_plan_from_wire(ctypes.byref(wire), tier, ctypes.byref(out)))
        self._ptr = out.value
        try:
            self._k = cfg.k
            self._n = self.info().n
            self._size = cfg.shard_bytes
            if workers > 1:
                self._pid = os.getpid()
                self._adapter = _workers.load()
                self._pool = self._adapter.binding_pool_create(workers)
                if not self._pool:
                    raise LynxError("worker pool", _ffi.LYNX_OUT_OF_MEMORY)
        except BaseException:
            self.close()
            raise

    @property
    def workers(self) -> int:
        return self._workers

    @property
    def k(self) -> int:
        return self._k

    @property
    def n(self) -> int:
        return self._n

    @property
    def parity_shards(self) -> int:
        return self._n - self._k

    @property
    def shard_bytes(self) -> int:
        return self._size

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
            pool = self._pool
            self._ptr = self._pool = None
        if pool and self._pid == os.getpid():
            self._adapter.binding_pool_destroy(pool)
        if ptr:
            self._lib.lynx_plan_destroy(ptr)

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
            _check("Plan.info", self._lib.lynx_plan_info(ptr, ctypes.byref(raw)))
            return _info_from_c(raw)

    def node_info(self, node: int) -> NodeInfo:
        with self._pin() as ptr:
            raw = _ffi.LynxNodeInfo()
            _check("node_info", self._lib.lynx_node_info(ptr, _check_u32("node", node), ctypes.byref(raw)))
            kind: NodeKind | int = int(raw.kind)
            try:
                kind = NodeKind(kind)
            except ValueError:
                pass
            return NodeInfo(
                node=int(raw.node),
                kind=kind,
                local_group=int(raw.local_group),
                rack_group=int(raw.rack_group),
                repair_group=int(raw.repair_group),
                position=int(raw.position),
                caps=int(raw.caps),
            )

    def plane_info(self, node: int, logical_plane: int) -> PlaneExtent:
        with self._pin() as ptr:
            raw = _ffi.LynxPlaneExtent()
            _check("plane_info", self._lib.lynx_plane_info(
                ptr, _check_u32("node", node), _check_u32("logical_plane", logical_plane), ctypes.byref(raw)))
            return PlaneExtent(raw.offset, raw.length, raw.component, raw.repair_group)

    def _effective_workers(self) -> int:
        if self._pool and self._pid != os.getpid():
            return 1
        return self._workers

    def _need(self, ptr, op, count, schedule=None, ec=None) -> int:
        need = _ffi.LynxNeed()
        _check("requirements", self._lib.lynx_requirements(
            ptr, op, schedule, ec, self._effective_workers(), count, ctypes.byref(need)))
        return need.workspace_bytes

    @contextlib.contextmanager
    def _exec(self, size: int, ws: Workspace | None,
              auth: StripeAuth | LeafAuth | None = None) -> Iterator[_ffi.LynxExec]:
        owned = ws is None
        if ws is None:
            ws = Workspace()
        try:
            with ws._lock:
                ws.ensure(size)
                eff_w = self._effective_workers()
                x = _ffi.LynxExec(workers=eff_w, workspace=_ffi.LynxRw(ws._ptr, ws._cap))
                auth_c = None
                auth_keepalive = None
                if auth is not None:
                    if isinstance(auth, LeafAuth):
                        auth_c, auth_keepalive = auth._to_c_with_leaves()
                    elif isinstance(auth, StripeAuth):
                        auth_c = auth._to_c()
                    else:
                        raise TypeError(f"lynx.auth: expected StripeAuth or LeafAuth, got {type(auth).__name__}")
                    x.auth = ctypes.pointer(auth_c)
                if self._pool and eff_w > 1:
                    x.parallel_for = self._adapter.parallel_for
                    x.ctx = self._pool
                yield x
                _ = (auth_c, auth_keepalive)
        finally:
            if owned:
                ws.close()

    def encode(self, data_shards: Sequence, ws: Workspace | None = None) -> list[bytearray]:
        parity = [bytearray(self.shard_bytes) for _ in range(self.parity_shards)]
        self.encode_into(data_shards, parity, ws)
        return parity

    def encode_into(self, data_shards: Sequence, parity_shards: Sequence, ws: Workspace | None = None) -> None:
        with self._pin() as ptr, buffers(self.n) as pin:
            data = _table(pin, data_shards, self.k, self.shard_bytes)
            parity = _table(pin, parity_shards, self.parity_shards, self.shard_bytes, writable=True)
            with self._exec(self._need(ptr, _ffi.LYNX_OP_ENCODE, 0), ws) as x:
                _check("encode", self._lib.lynx_encode_shards(
                    ptr, data, parity, x.workspace.data, x.workspace.bytes, x))

    def verify(self, shards: Sequence, auth: StripeAuth | None = None, ws: Workspace | None = None) -> None:
        with self._pin() as ptr, buffers(self.n) as pin:
            table = _table(pin, shards, self.n, self.shard_bytes)
            with self._exec(self._need(ptr, _ffi.LYNX_OP_VERIFY, self.n), ws, auth) as x:
                _check("verify", self._lib.lynx_verify_shards(ptr, table, x.workspace.data, x.workspace.bytes, x))

    def stripe_digest(self, data_shards: Sequence, stripe_id: int, generation: int,
                      ws: Workspace | None = None) -> bytes:
        with self._pin() as ptr, buffers(self.k) as pin:
            table = _table(pin, data_shards, self.k, self.shard_bytes, views=True)
            src = _ffi.LynxIn(buffers=table, count=self.k)
            digest = _ffi.LynxHash()
            with self._exec(self._need(ptr, _ffi.LYNX_OP_DIGEST, self.k), ws) as x:
                _check("digest", self._lib.lynx_digest(
                    ptr, src, _check_u64("stripe_id", stripe_id), _check_u64("generation", generation),
                    None, ctypes.byref(digest), x))
            return bytes(digest.bytes)

    def leaf_digest(self, data: object, stripe_id: int, generation: int, leaf: Range,
                    ws: Workspace | None = None) -> bytes:
        if not isinstance(leaf, Range):
            raise TypeError(f"lynx.leaf_digest: expected Range, got {type(leaf).__name__}")
        c_leaf = _ffi.LynxRange(
            _check_u32("leaf.node", leaf.node),
            _check_u32("leaf.role", leaf.role),
            _check_u64("leaf.off", leaf.off),
            _check_u64("leaf.length", leaf.length),
        )
        with self._pin() as ptr, buffers(1) as pin:
            view = pin(data)
            table = (_ffi.LynxRo * 1)(_ffi.LynxRo(view.buf, view.len))
            src = _ffi.LynxIn(buffers=table, count=1)
            digest = _ffi.LynxHash()
            with self._exec(self._need(ptr, _ffi.LYNX_OP_DIGEST, 1), ws) as x:
                _check("leaf_digest", self._lib.lynx_digest(
                    ptr, src, _check_u64("stripe_id", stripe_id), _check_u64("generation", generation),
                    ctypes.byref(c_leaf), ctypes.byref(digest), x))
            return bytes(digest.bytes)

    def prepare_repair(self, request: RepairRequest, read_policy: ExactReads | DeviceReads = ExactReads()) -> Schedule:
        if not isinstance(request, RepairRequest):
            raise TypeError(f"lynx.Plan.prepare_repair: expected RepairRequest, got {type(request).__name__}")
        if not isinstance(read_policy, (ExactReads, DeviceReads)):
            raise TypeError(f"lynx.Plan.prepare_repair: expected ExactReads or DeviceReads, got {type(read_policy).__name__}")
        with self._pin() as ptr:
            raw = ctypes.c_void_p()
            io = read_policy._to_c()
            c_req = request._to_c(self.n)
            _check("prepare_repair", self._lib.lynx_schedule_create(
                ptr, ctypes.byref(c_req), ctypes.byref(io), ctypes.byref(raw)))
            return Schedule(self, raw.value)

    def recover_erasures(self, shards: Sequence, erased: Sequence[int], ws: Workspace | None = None) -> None:
        with self._pin() as ptr, buffers(self.n) as pin:
            mask = _mask_from_nodes("erased", erased, self.n)
            ec = _ffi.LynxEcRequest(erased=mask)
            table = _table(pin, shards, self.n, self.shard_bytes, writable=True)
            with self._exec(self._need(ptr, _ffi.LYNX_OP_CORRECT, self.n, ec=ec), ws) as x:
                _check("recover_erasures", self._lib.lynx_recover_erasures(
                    ptr, mask, table, x.workspace.data, x.workspace.bytes, x))

    def locate(self, mode: EcMode, shards: Sequence, *, error_budget: int, erased: Sequence[int] = (),
               auth: StripeAuth | None = None, ws: Workspace | None = None) -> ErrorReport:
        return self._ec(False, mode, shards, error_budget, erased, auth, ws)

    def correct_errors(self, mode: EcMode, shards: Sequence, *, error_budget: int, erased: Sequence[int] = (),
                       auth: StripeAuth | None = None, ws: Workspace | None = None) -> ErrorReport:
        """Use zero for known erasures only or MAX_RADIUS for the full BDD radius."""
        return self._ec(True, mode, shards, error_budget, erased, auth, ws)

    def _ec(self, correct, mode, shards, budget, erased, auth, ws) -> ErrorReport:
        with self._pin() as ptr, buffers(self.n) as pin:
            ec = _ffi.LynxEcRequest(_check_u32("mode", mode), _check_u32("error_budget", budget),
                                    _mask_from_nodes("erased", erased, self.n))
            op = _ffi.LYNX_OP_CORRECT if correct else _ffi.LYNX_OP_LOCATE
            result = _ffi.LynxEcResult()
            table = _table(pin, shards, self.n, self.shard_bytes, writable=correct, views=not correct)
            with self._exec(self._need(ptr, op, self.n, ec=ec), ws, auth) as x:
                if correct:
                    _check("correct_errors", self._lib.lynx_correct_errors(
                        ptr, ec, table, x.workspace.data, x.workspace.bytes, ctypes.byref(result), x))
                else:
                    src = _ffi.LynxIn(buffers=table, count=self.n)
                    _check("locate", self._lib.lynx_locate(ptr, ec, src, ctypes.byref(result), x))
            return ErrorReport(EcMode(result.mode), result.errors, result.erasures, result.rank,
                               bool(result.authenticated), _nodes_from_mask(result.error_nodes),
                               _nodes_from_mask(result.erased_nodes))


class Schedule:
    """An owned repair schedule retaining its plan and immutable metadata."""

    def __init__(self, parent: Plan, sched_ptr: int, arena_ptr: int | None = None) -> None:
        self._lock = threading.Lock()
        self._inflight = 0
        self._registered = False
        self._lib = parent._lib
        self._parent = parent
        self._ptr = sched_ptr
        self._arena = arena_ptr
        try:
            self._info = self._read_info()
            self._binding = _ffi.LynxHash()
            self._binding.bytes[:] = self._info.binding_hash
            self._size = parent._need(parent._ptr, _ffi.LYNX_OP_REPAIR, 0, sched_ptr)
            with parent._lock:
                parent._active_schedules += 1
                self._registered = True
        except BaseException:
            self.close()
            raise

    def __copy__(self) -> Schedule:
        raise TypeError("cannot copy lynx.Schedule")

    def __deepcopy__(self, memo: object) -> Schedule:
        raise TypeError("cannot deepcopy lynx.Schedule")

    def __reduce__(self) -> object:
        raise TypeError("cannot pickle lynx.Schedule")

    def __reduce_ex__(self, _protocol: int) -> object:
        raise TypeError("cannot pickle lynx.Schedule")

    @contextlib.contextmanager
    def _pin(self, expected_parent: Plan | None = None) -> Iterator[int]:
        with self._lock:
            if not self._ptr:
                raise RuntimeError("lynx.Schedule is closed")
            if expected_parent is not None and self._parent is not expected_parent:
                raise LynxError("Schedule", _ffi.LYNX_INVALID_ARGUMENT)
            self._inflight += 1
            ptr = self._ptr
        try:
            yield ptr
        finally:
            with self._lock:
                self._inflight -= 1

    def _read_info(self) -> IoInfo:
        with self._pin() as ptr:
            raw = _ffi.LynxScheduleInfo()
            _check("Schedule.io_info", self._lib.lynx_schedule_info(ptr, ctypes.byref(raw)))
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
            exact = tuple(
                Range(
                    node=int(raw.exact[i].node),
                    role=int(raw.exact[i].role),
                    off=int(raw.exact[i].off),
                    length=int(raw.exact[i].len),
                )
                for i in range(int(raw.exact_count))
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
                exact=exact,
                trust=int(raw.trust),
            )

    def close(self) -> None:
        with self._lock:
            if self._inflight > 0:
                raise LynxError("Schedule.close", _ffi.LYNX_BAD_STATE)
            ptr = self._ptr
            arena = self._arena
            parent = self._parent
            was_reg = self._registered
            self._ptr = None
            self._arena = None
            self._registered = False
        if ptr:
            self._lib.lynx_schedule_destroy(ptr)
        if arena:
            self._lib.lynx_free_aligned(arena)
        if parent is not None and was_reg:
            with parent._lock:
                parent._active_schedules -= 1

    def __enter__(self) -> Schedule:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def io_info(self) -> IoInfo:
        with self._pin():
            return self._info

    def sources(self) -> tuple[SourceSlot, ...]:
        return self._info.sources

    def outputs(self) -> tuple[Range, ...]:
        return self._info.outputs

    def exact(self) -> tuple[Range, ...]:
        return self._info.exact

    def trust(self) -> int:
        return self._info.trust

    def recipe(self) -> bytes:
        """Return the logical recipe hash, which stays stable across I/O rebinding."""
        return self._info.recipe_hash

    def logical_bytes(self) -> int:
        return self._info.logical_bytes

    def physical_bytes(self) -> int:
        return self._info.physical_bytes

    def workspace_bytes(self) -> int:
        return self._size

    def rebind_io(self, read_policy: ExactReads | DeviceReads) -> Schedule:
        with self._pin() as sched, self._parent._pin() as ptr:
            io = read_policy._to_c()
            sizes = _ffi.LynxRepairSizes()
            _check("rebind_sizes", self._lib.lynx_rebind_sizes(ptr, sched, io, ctypes.byref(sizes)))
            out = ctypes.c_void_p()
            with Workspace(sizes.scratch_bytes) as scratch:
                arena = self._lib.lynx_alloc_aligned(sizes.storage_bytes)
                if not arena:
                    raise LynxError("rebind_io", _ffi.LYNX_OUT_OF_MEMORY)
                try:
                    _check("rebind_io", self._lib.lynx_rebind_io(
                        ptr, sched, io, arena, sizes.storage_bytes, scratch._ptr, scratch._cap, ctypes.byref(out)))
                except BaseException:
                    self._lib.lynx_free_aligned(arena)
                    raise
            return Schedule(self._parent, out.value, arena)

    def repair_into(self, sources: Sequence, outputs: Sequence, workspace: Workspace | None = None,
                    *, auth: LeafAuth | None = None) -> None:
        """Consume source extents and fill writable outputs in schedule order."""
        self._repair(sources, outputs, workspace, whole=False, auth=auth)

    def repair_shards(self, shards: Sequence, ws: Workspace | None = None,
                      *, auth: LeafAuth | None = None) -> list[bytearray]:
        outputs = [bytearray(r.length) for r in self.outputs()]
        self._repair(shards, outputs, ws, whole=True, auth=auth)
        return outputs

    def _source(self, pin, sources, i, r, whole) -> int:
        view = pin(sources[r.node if whole else i])
        if view.len != (self._parent.shard_bytes if whole else r.length):
            raise LynxError("repair source", _ffi.LYNX_INVALID_SIZE)
        off = r.off if whole else 0
        if off + r.length > view.len:
            raise LynxError("repair source", _ffi.LYNX_BAD_SLICE)
        return view.buf + off

    def _repair(self, sources, outputs, ws, whole, auth: LeafAuth | None = None) -> None:
        if auth is not None and not isinstance(auth, LeafAuth):
            raise TypeError(f"lynx.Schedule.repair: expected LeafAuth, got {type(auth).__name__}")
        plan = self._parent
        n, m = len(self.sources()), len(self.outputs())
        with self._pin() as sched, plan._pin() as ptr, buffers(n + m) as pin:
            _check_count("sources", sources, plan.n if whole else n)
            _check_count("outputs", outputs, m)
            src, dst = (_ffi.LynxRo * n)(), (_ffi.LynxRw * m)()
            for i, r in enumerate(self.sources()):
                src[i] = _ffi.LynxRo(self._source(pin, sources, i, r, whole), r.length)
            for i, r in enumerate(self.outputs()):
                buf = pin(outputs[i], True)
                if buf.len != r.length:
                    raise LynxError("repair output", _ffi.LYNX_INVALID_SIZE)
                dst[i] = _ffi.LynxRw(buf.buf, buf.len)
            inputs = _ffi.LynxIn(space=_ffi.LYNX_SOURCE_SLOTS, buffers=src, count=n,
                                 binding=ctypes.pointer(self._binding))
            outputs_view = _ffi.LynxOut(buffers=dst, count=m)
            with plan._exec(self._size, ws, auth) as x:
                _check("repair_into", self._lib.lynx_repair_from_slices(ptr, sched, inputs, outputs_view, x))

    def repair_flat(self, shards: Sequence, ws: Workspace | None = None,
                    *, auth: LeafAuth | None = None) -> list[bytearray]:
        """Pack whole shards for the one-buffer API. repair_into accepts separate extents directly."""
        with self._pin(), buffers(len(self.sources()) + 1) as pin:
            _check_count("shards", shards, self._parent.n)
            packed = bytearray(sum(r.length for r in self.sources()))
            base = pin(packed, True).buf
            pos = 0
            for i, r in enumerate(self.sources()):
                ctypes.memmove(base + pos, self._source(pin, shards, i, r, True), r.length)
                pos += r.length
        result = bytearray(self._info.output_bytes)
        self.repair_flat_into(packed, result, ws, auth=auth)
        outputs = []
        pos = 0
        for r in self.outputs():
            outputs.append(result[pos:pos + r.length])
            pos += r.length
        return outputs

    def repair_flat_into(self, src, dst, workspace: Workspace | None = None,
                         *, auth: LeafAuth | None = None) -> None:
        """Read and write packed extents in slot order without copying."""
        if auth is not None and not isinstance(auth, LeafAuth):
            raise TypeError(f"lynx.Schedule.repair_flat_into: expected LeafAuth, got {type(auth).__name__}")

        def pieces(slots, length):
            table = (_ffi.LynxPiece * len(slots))()
            pos = 0
            for i, slot in enumerate(slots):
                table[i] = _ffi.LynxPiece(i, 0, 0, pos, slot.length)
                pos += slot.length
            if pos != length:
                raise LynxError("repair_flat_into", _ffi.LYNX_INVALID_SIZE)
            return table

        plan = self._parent
        with self._pin() as sched, plan._pin() as ptr, buffers(2) as pin:
            a, b = pin(src), pin(dst, True)
            inputs, outputs = pieces(self.sources(), a.len), pieces(self.outputs(), b.len)
            io = _ffi.LynxFlatIo(_ffi.LYNX_SOURCE_SLOTS, 0, ctypes.pointer(self._binding),
                                 a.buf, a.len, inputs, len(inputs), b.buf, b.len, outputs, len(outputs))
            need = plan._need(ptr, _ffi.LYNX_OP_REPAIR, len(inputs) + len(outputs) + 2, sched)
            with plan._exec(need, workspace, auth) as x:
                _check("repair_flat", self._lib.lynx_repair_flat(ptr, sched, io, x.workspace.data, x.workspace.bytes, x))

    def repair_batch(self, jobs: Sequence[BatchJob], *, check: bool = True) -> tuple[int, ...]:
        """Execute multiple independent stripe repairs sharing this schedule."""
        count = len(jobs)
        if count == 0:
            with self._pin(), self._parent._pin():
                return ()
        plan = self._parent
        n, m = len(self.sources()), len(self.outputs())
        with self._pin() as sched, plan._pin() as ptr, contextlib.ExitStack() as stack:
            pin = stack.enter_context(buffers(count * (n + m)))
            c_jobs = (_ffi.LynxJob * count)()
            c_job_ptrs = (ctypes.POINTER(_ffi.LynxJob) * count)()
            c_ins = (_ffi.LynxIn * count)()
            c_outs = (_ffi.LynxOut * count)()
            statuses = (ctypes.c_int32 * count)()
            keepalive: list[object] = []
            for j_idx, jb in enumerate(jobs):
                if not isinstance(jb, BatchJob):
                    raise TypeError(f"lynx.Schedule.repair_batch: expected BatchJob, got {type(jb).__name__}")
                if jb.auth is not None and not isinstance(jb.auth, LeafAuth):
                    raise TypeError(f"lynx.Schedule.repair_batch: expected LeafAuth, got {type(jb.auth).__name__}")
                _check_count("sources", jb.sources, plan.n if jb.whole_shards else n)
                _check_count("outputs", jb.outputs, m)
                src_arr = (_ffi.LynxRo * n)()
                dst_arr = (_ffi.LynxRw * m)()
                for i, r in enumerate(self.sources()):
                    src_arr[i] = _ffi.LynxRo(self._source(pin, jb.sources, i, r, jb.whole_shards), r.length)
                for i, r in enumerate(self.outputs()):
                    buf = pin(jb.outputs[i], True)
                    if buf.len != r.length:
                        raise LynxError("repair output", _ffi.LYNX_INVALID_SIZE)
                    dst_arr[i] = _ffi.LynxRw(buf.buf, buf.len)
                c_ins[j_idx] = _ffi.LynxIn(
                    space=_ffi.LYNX_SOURCE_SLOTS,
                    buffers=src_arr,
                    count=n,
                    binding=ctypes.pointer(self._binding),
                )
                c_outs[j_idx] = _ffi.LynxOut(buffers=dst_arr, count=m)
                x = stack.enter_context(plan._exec(self._size, jb.workspace, jb.auth))
                c_jobs[j_idx] = _ffi.LynxJob(
                    reserved=0,
                    flags=0,
                    **{"in": ctypes.pointer(c_ins[j_idx])},
                    out=ctypes.pointer(c_outs[j_idx]),
                    exec=ctypes.pointer(x),
                )
                c_job_ptrs[j_idx] = ctypes.pointer(c_jobs[j_idx])
                keepalive.extend((src_arr, dst_arr, x))
            rc = self._lib.lynx_repair_batch(ptr, sched, c_job_ptrs, count, statuses)
            res = tuple(int(statuses[i]) for i in range(count))
            if rc != _ffi.LYNX_SUCCESS and not any(res):
                err = LynxError("repair_batch", rc)
                err.statuses = res  # type: ignore[attr-defined]
                raise err
            if check and rc != _ffi.LYNX_SUCCESS:
                err = LynxError("repair_batch", rc)
                err.statuses = res  # type: ignore[attr-defined]
                raise err
            return res
