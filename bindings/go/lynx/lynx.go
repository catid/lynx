// Package lynx binds the Lynx 2.0 C API.
package lynx

/*
#cgo CFLAGS: -pthread
#cgo LDFLAGS: -pthread
#include <lynx/lynx.h>
#include "workers.h"

static LynxParallelForFn pool_callback(void) { return binding_parallel_for; }

// Construct nested pointer-bearing views on the C stack. Their backing
// buffers are pinned until the synchronous call returns.
static LynxResult repair_slices(const lynx_plan_t *p, const lynx_schedule_t *s,
        const lynx_ro_t *src, size_t n, const lynx_rw_t *dst, size_t m,
        lynx_hash_t binding, const lynx_exec_t *x) {
    lynx_in_t in = {.space=LYNX_SOURCE_SLOTS, .buffers=src, .count=n, .binding=&binding};
    lynx_out_t out = {.buffers=dst, .count=m};
    return lynx_repair_from_slices(p,s,&in,&out,x);
}
static LynxResult repair_flat(const lynx_plan_t *p, const lynx_schedule_t *s,
        const uint8_t *src, size_t n, const lynx_piece_t *in, size_t ni,
        uint8_t *dst, size_t m, const lynx_piece_t *out, size_t no,
        lynx_hash_t binding, const lynx_exec_t *x) {
    lynx_flat_io_t io = {LYNX_SOURCE_SLOTS,0,&binding,src,n,in,ni,dst,m,out,no};
    return lynx_repair_flat(p,s,&io,x->workspace.data,x->workspace.bytes,x);
}
static LynxResult locate(const lynx_plan_t *p, const lynx_ec_request_t *ec,
        const lynx_ro_t *src, size_t n, lynx_ec_result_t *report, const lynx_exec_t *x) {
    lynx_in_t in = {.buffers=src,.count=n};
    return lynx_locate(p,ec,&in,report,x);
}
static LynxResult digest(const lynx_plan_t *p, const lynx_ro_t *src, size_t n,
        uint64_t stripe, uint64_t generation, lynx_hash_t *hash, const lynx_exec_t *x) {
    lynx_in_t in = {.buffers=src,.count=n};
    return lynx_digest(p,&in,stripe,generation,NULL,hash,x);
}
static LynxResult leaf_digest(const lynx_plan_t *p, const void *data, size_t bytes,
        uint64_t stripe, uint64_t generation, lynx_range_t leaf, lynx_hash_t *hash, const lynx_exec_t *x) {
    lynx_ro_t ro = {.data=data,.bytes=bytes};
    lynx_in_t in = {.buffers=&ro,.count=1};
    return lynx_digest(p,&in,stripe,generation,&leaf,hash,x);
}
*/
import "C"

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"slices"
	"sync"
	"unsafe"
)

// Core ABI constants.
const (
	ABIVersionExpected  uint32 = C.LYNX_ABI_VERSION
	WireDescriptorBytes        = C.LYNX_WIRE_DESCRIPTOR_BYTES
	HashBytes                  = C.LYNX_HASH_BYTES
	Alignment                  = C.LYNX_ALIGNMENT
	MaxNodes                   = C.LYNX_MAX_NODES
	MaxWorkers                 = C.LYNX_MAX_WORKERS
)

// Capability bitmasks.
const (
	CapMDS      uint64 = C.LYNX_CAP_MDS
	CapMR       uint64 = C.LYNX_CAP_MR
	CapLeaves   uint64 = C.LYNX_CAP_LEAVES
	MaxRadius   uint32 = C.LYNX_EC_MAX_RADIUS
	CapBDD      uint64 = C.LYNX_CAP_BDD
	CapAuthPMDS uint64 = C.LYNX_CAP_AUTH_PMDS
)

// IntegrityScheme identifies the C API commitment used for verification.
type IntegrityScheme uint32

const (
	StripeSha256          IntegrityScheme = C.LYNX_STRIPE_SHA256
	LeafSha256            IntegrityScheme = C.LYNX_LEAF_SHA256
	HelperAndTargetSha256 IntegrityScheme = C.LYNX_HELPER_AND_TARGET_SHA256
)

// Repair input trust levels for RepairRequest.Trust.
const (
	TrustInputs   uint32 = C.LYNX_TRUST_INPUTS
	RequireLeaves uint32 = C.LYNX_REQUIRE_LEAVES
)

// Repair objective selectors for RepairRequest.Objective.
const (
	MinCost   uint32 = C.LYNX_MIN_COST
	MinFanout uint32 = C.LYNX_MIN_FANOUT
	MinTime   uint32 = C.LYNX_MIN_TIME
	MinBytes  uint32 = C.LYNX_MIN_BYTES
)

// WorkloadKind hints workload tradeoffs to RecommendProfile.
type WorkloadKind uint32

const (
	WorkloadAuto    WorkloadKind = 0
	WorkloadObject  WorkloadKind = C.LYNX_OBJECT
	WorkloadMutable WorkloadKind = C.LYNX_MUTABLE
	WorkloadArchive WorkloadKind = C.LYNX_ARCHIVE
)

// Workload supplies optional distance and capability requirements to RecommendProfile.
type Workload struct {
	Workload    WorkloadKind
	MinDistance uint32
	RequireCaps uint64
}

// NodeKind identifies a stripe node's algebraic role.
type NodeKind uint32

const (
	NodeData   NodeKind = C.LYNX_DATA
	NodeLocal  NodeKind = C.LYNX_LOCAL
	NodeGlobal NodeKind = C.LYNX_GLOBAL
)

// NodeInfo describes one node's role and locality/repair groups inside a Plan.
type NodeInfo struct {
	Node        uint32
	Kind        NodeKind
	LocalGroup  uint32
	RackGroup   uint32
	RepairGroup uint32
	Position    uint32
	Caps        uint64
}

// WireHeader is the unpacked host-endian representation of a 64-byte WireDescriptor.
type WireHeader struct {
	Magic           [4]byte
	WireVersion     uint16
	Family          uint16
	Profile         Profile
	Layout          Layout
	LayoutParameter uint32
	K               uint32
	R               uint32
	L               uint32
	Alpha           uint32
	ShardBytes      uint64
	FieldTag        uint32
	RingParam       uint32
	GeneratorTag    uint32
	GroupTag        uint32
	Reserved0       uint32
	Reserved1       uint32
}

// Profile selects a codec. Seven production profiles use byte grids (minimum m, multiple b).
// 101 (1024, 1024), 105 (2048, 2048), 106 (4096, 512), 230 (1024, 1024),
// and 300, 311, 312 (64, 64). Pad to b * ceil(max(requested, m) / b).
// For Flat64 (106) the plane quantum is gcd(L6, L4).
// Clay101 (k = 6, 10, 12, 16, 20) and Shared16 R6 use reduced-subpacketization
// coupled-layer MDS. Uniform single-target reads average 5.95 S at 16+4
// and 3.50 S at 10+6 respectively, above the MSR cut-set bounds.
type Profile uint32

const (
	ProfileAuto             Profile = C.LYNX_PROFILE_AUTO
	ProfileClayShared16     Profile = C.LYNX_PROFILE_CLAY_SHARED16
	ProfileShared16R6       Profile = C.LYNX_PROFILE_SHARED16_R6
	ProfileFlat64R6         Profile = C.LYNX_PROFILE_FLAT64_R6
	ProfileTransposeFlatT16 Profile = C.LYNX_PROFILE_TRANSPOSE_FLAT_T16
	ProfileLRCMRSumrank     Profile = C.LYNX_PROFILE_LRC_MR_SUMRANK
	ProfileLRCMR2GF8        Profile = C.LYNX_PROFILE_LRC_MR2_GF8
	ProfileLRCMR3GF8        Profile = C.LYNX_PROFILE_LRC_MR3_GF8
)

// Layout identifies a subpacket storage layout.
type Layout uint32

const (
	LayoutAuto                Layout = C.LYNX_LAYOUT_AUTO
	LayoutLinear              Layout = C.LYNX_LAYOUT_LINEAR
	LayoutSharedRotate        Layout = C.LYNX_LAYOUT_SHARED_ROTATE
	LayoutCircularInterleaved Layout = C.LYNX_LAYOUT_CIRCULAR_INTERLEAVED
	LayoutDiagonalMDS         Layout = C.LYNX_LAYOUT_DIAGONAL_MDS
)

func LrcLogicalToRingSlot(k, l, r, logicalNode uint32) (uint32, bool) {
	v := uint32(C.lynx_lrc_logical_to_ring_slot(C.uint32_t(k), C.uint32_t(l), C.uint32_t(r), C.uint32_t(logicalNode)))
	return v, v != ^uint32(0)
}

func LrcRingSlotToLogical(k, l, r, ringSlot uint32) (uint32, bool) {
	v := uint32(C.lynx_lrc_ring_slot_to_logical(C.uint32_t(k), C.uint32_t(l), C.uint32_t(r), C.uint32_t(ringSlot)))
	return v, v != ^uint32(0)
}

func FlatT16LogicalToPhysicalSlot(logicalNode uint32, stripeID uint64) (uint32, bool) {
	v := uint32(C.lynx_flat_t16_logical_to_physical_slot(C.uint32_t(logicalNode), C.uint64_t(stripeID)))
	return v, v != ^uint32(0)
}

func FlatT16PhysicalToLogicalSlot(physicalSlot uint32, stripeID uint64) (uint32, bool) {
	v := uint32(C.lynx_flat_t16_physical_to_logical_slot(C.uint32_t(physicalSlot), C.uint64_t(stripeID)))
	return v, v != ^uint32(0)
}

func FlatT16DiagonalLogicalToPhysicalSector(node uint32, totalSectors uint64, logicalPlane uint32, planeSector uint64) (uint64, bool) {
	v := uint64(C.lynx_flat_t16_diagonal_logical_to_physical_sector(
		C.uint32_t(node), C.uint64_t(totalSectors), C.uint32_t(logicalPlane), C.uint64_t(planeSector)))
	return v, v != ^uint64(0)
}

func FlatT16DiagonalPhysicalToLogicalSector(node uint32, totalSectors uint64, physicalSector uint64) (plane uint32, planeSector uint64, ok bool) {
	var cSec C.uint64_t
	v := uint32(C.lynx_flat_t16_diagonal_physical_to_logical_sector(
		C.uint32_t(node), C.uint64_t(totalSectors), C.uint64_t(physicalSector), &cSec))
	if v == ^uint32(0) {
		return ^uint32(0), ^uint64(0), false
	}
	return v, uint64(cSec), true
}

// ISA selects a CPU execution tier.
type ISA uint32

const (
	ISAAuto       ISA = C.LYNX_ISA_AUTO
	ISAScalar     ISA = C.LYNX_ISA_SCALAR
	ISASSSE3      ISA = C.LYNX_ISA_SSSE3
	ISAAVX2       ISA = C.LYNX_ISA_AVX2
	ISAAVX2GFNI   ISA = C.LYNX_ISA_AVX2_GFNI
	ISAAVX512     ISA = C.LYNX_ISA_AVX512
	ISAAVX512GFNI ISA = C.LYNX_ISA_AVX512_GFNI
	ISANEON       ISA = C.LYNX_ISA_NEON
	ISAWASMSIMD128 ISA = C.LYNX_ISA_WASM_SIMD128
)

func (i ISA) String() string {
	switch i {
	case ISAAuto:
		return "AUTO"
	case ISAScalar:
		return "SCALAR"
	case ISASSSE3:
		return "SSSE3"
	case ISAAVX2:
		return "AVX2"
	case ISAAVX2GFNI:
		return "AVX2_GFNI"
	case ISAAVX512:
		return "AVX512"
	case ISAAVX512GFNI:
		return "AVX512_GFNI"
	case ISANEON:
		return "NEON"
	case ISAWASMSIMD128:
		return "WASM_SIMD128"
	default:
		return fmt.Sprintf("ISA(%d)", uint32(i))
	}
}

// RepairMode selects the repair planning strategy.
type RepairMode uint32

const (
	RepairAuto       RepairMode = C.LYNX_REPAIR_AUTO
	RepairSingle     RepairMode = C.LYNX_SINGLE
	RepairPair       RepairMode = C.LYNX_PAIR
	RepairFull       RepairMode = C.LYNX_FULL
	RepairLocalGroup RepairMode = C.LYNX_LOCAL_GROUP
	RepairMulti      RepairMode = C.LYNX_MULTI
)

// EcMode selects the silent-corruption decoding mode.
type EcMode uint32

const (
	EcBoundedDistance EcMode = C.LYNX_EC_BOUNDED_DISTANCE
	EcAuthPMDS        EcMode = C.LYNX_EC_AUTH_PMDS
)

// ErrClosed is returned when a closed or nil handle is used.
var ErrClosed = errors.New("lynx: handle is closed")

// Error wraps a Lynx C11 LynxResult status code.
type Error struct {
	Op   string
	Code int32
}

func (e *Error) Error() string {
	name := C.GoString(C.lynx_result_string(C.LynxResult(e.Code)))
	return fmt.Sprintf("lynx.%s: %s (%d)", e.Op, name, e.Code)
}

func checkRC(op string, rc C.LynxResult) error {
	if rc == C.LYNX_SUCCESS {
		return nil
	}
	return &Error{Op: op, Code: int32(rc)}
}

// Hash is a 32-byte SHA-256 digest.
type Hash [HashBytes]byte

// WireDescriptor is the canonical 64-byte little-endian descriptor.
type WireDescriptor [WireDescriptorBytes]byte

// NodeMask is a 256-node bitmask.
type NodeMask [4]uint64

var ErrInvalidArgument = &Error{Op: "argument", Code: C.LYNX_INVALID_ARGUMENT}

func (e *Error) Is(target error) bool {
	t, ok := target.(*Error)
	return ok && e.Code == t.Code
}

func MaskFromNodesChecked(nodes ...uint32) (NodeMask, error) {
	return checkedMask(nodes, MaxNodes)
}

func checkedMask(nodes []uint32, limit uint32) (NodeMask, error) {
	var m NodeMask
	for _, n := range nodes {
		if n >= uint32(MaxNodes) || n >= limit {
			return NodeMask{}, ErrInvalidArgument
		}
		m[n>>6] |= 1 << (n & 63)
	}
	return m, nil
}

// Contains reports whether node is set in the mask.
func (m NodeMask) Contains(node uint32) bool {
	if node >= uint32(MaxNodes) {
		return false
	}
	return (m[node>>6] & (1 << (node & 63))) != 0
}

func (m NodeMask) toC() C.lynx_mask_t {
	var out C.lynx_mask_t
	for i := 0; i < 4; i++ {
		out.words[i] = C.uint64_t(m[i])
	}
	return out
}

func maskFromC(c C.lynx_mask_t) NodeMask {
	var m NodeMask
	for i := 0; i < 4; i++ {
		m[i] = uint64(c.words[i])
	}
	return m
}

func hashToC(h Hash) C.lynx_hash_t {
	var out C.lynx_hash_t
	for i := 0; i < HashBytes; i++ {
		out.bytes[i] = C.uint8_t(h[i])
	}
	return out
}

func hashFromC(c C.lynx_hash_t) Hash {
	var h Hash
	for i := 0; i < HashBytes; i++ {
		h[i] = byte(c.bytes[i])
	}
	return h
}

func wireToC(w WireDescriptor) C.lynx_wire_t {
	var out C.lynx_wire_t
	for i := 0; i < WireDescriptorBytes; i++ {
		out.bytes[i] = C.uint8_t(w[i])
	}
	return out
}

func wireFromC(c C.lynx_wire_t) WireDescriptor {
	var w WireDescriptor
	for i := 0; i < WireDescriptorBytes; i++ {
		w[i] = byte(c.bytes[i])
	}
	return w
}

// Config configures a Lynx codec plan.
type Config struct {
	Profile         Profile
	Layout          Layout
	LayoutParameter uint32
	K               uint32
	R               uint32
	L               uint32
	ShardBytes      uint64
}

func Clay4Config(k uint32, bytes uint64) Config {
	return Config{Profile: ProfileClayShared16, K: k, R: 4, ShardBytes: bytes}
}
func Shared6Config(k uint32, bytes uint64) Config {
	return Config{Profile: ProfileShared16R6, K: k, R: 6, ShardBytes: bytes}
}
func Flat6Config(k uint32, bytes uint64) Config {
	return Config{Profile: ProfileFlat64R6, K: k, R: 6, ShardBytes: bytes}
}
func Wide16Config(bytes uint64) Config {
	return Config{Profile: ProfileTransposeFlatT16, K: 64, R: 16, ShardBytes: bytes}
}
func Wide16DiagonalConfig(bytes uint64) Config {
	return Config{Profile: ProfileTransposeFlatT16, Layout: LayoutDiagonalMDS, K: 64, R: 16, ShardBytes: bytes}
}
func LrcMRConfig(k, groups, globals uint32, bytes uint64) Config {
	return Config{Profile: ProfileLRCMRSumrank, K: k, L: groups, R: globals, ShardBytes: bytes}
}
func LrcMR2Config(k, globals uint32, bytes uint64) Config {
	return Config{Profile: ProfileLRCMR2GF8, K: k, L: 2, R: globals, ShardBytes: bytes}
}
func LrcMR3Config(k, globals uint32, bytes uint64) Config {
	return Config{Profile: ProfileLRCMR3GF8, K: k, L: 3, R: globals, ShardBytes: bytes}
}
func (c Config) toC() C.lynx_config_t {
	var out C.lynx_config_t
	out.profile = C.lynx_profile_t(c.Profile)
	out.layout = C.LynxLayout(c.Layout)
	out.layout_parameter = C.uint32_t(c.LayoutParameter)
	out.k = C.uint32_t(c.K)
	out.r = C.uint32_t(c.R)
	out.l = C.uint32_t(c.L)
	out.shard_bytes = C.uint64_t(c.ShardBytes)
	return out
}

// PlanInfo holds resolved Lynx plan metadata and canonical wire descriptor.
type PlanInfo struct {
	Profile        Profile
	N              uint32
	Alpha          uint32
	SymbolBytes    uint32
	Distance       uint32
	ISA            ISA
	Caps           uint64
	SubpacketBytes uint64
	MinShardBytes  uint64
	ShardMultiple  uint64
	PlanBytes      uint64
	Wire           WireDescriptor
	WireHash       Hash
}

func infoFromC(c C.lynx_info_t) PlanInfo {
	return PlanInfo{
		Profile:        Profile(c.profile),
		N:              uint32(c.n),
		Alpha:          uint32(c.alpha),
		SymbolBytes:    uint32(c.symbol_bytes),
		Distance:       uint32(c.distance),
		ISA:            ISA(c.isa),
		Caps:           uint64(c.caps),
		SubpacketBytes: uint64(c.subpacket_bytes),
		MinShardBytes:  uint64(c.min_shard_bytes),
		ShardMultiple:  uint64(c.shard_multiple),
		PlanBytes:      uint64(c.plan_bytes),
		Wire:           wireFromC(c.wire),
		WireHash:       hashFromC(c.wire_hash),
	}
}

// SourceSlot describes one physical byte slice required by a schedule.
type SourceSlot struct {
	Kind     uint32
	Node     uint32
	Region   uint32
	MemAlign uint32
	Off      uint64
	Len      uint64
}

// Range describes one logical byte range.
type Range struct {
	Node uint32
	Role uint32
	Off  uint64
	Len  uint64
}

// Piece maps a slice of a contiguous flat buffer to a logical schedule slot.
type Piece struct {
	Slot      uint32
	Buffer    uint32
	SlotOff   uint64
	BufferOff uint64
	Len       uint64
}

var (
	_ [unsafe.Sizeof(C.lynx_piece_t{}) - unsafe.Sizeof(Piece{})]byte
	_ [unsafe.Sizeof(Piece{}) - unsafe.Sizeof(C.lynx_piece_t{})]byte
	_ [unsafe.Offsetof(C.lynx_piece_t{}.slot) - unsafe.Offsetof(Piece{}.Slot)]byte
	_ [unsafe.Offsetof(C.lynx_piece_t{}.buffer) - unsafe.Offsetof(Piece{}.Buffer)]byte
	_ [unsafe.Offsetof(C.lynx_piece_t{}.slot_off) - unsafe.Offsetof(Piece{}.SlotOff)]byte
	_ [unsafe.Offsetof(C.lynx_piece_t{}.buffer_off) - unsafe.Offsetof(Piece{}.BufferOff)]byte
	_ [unsafe.Offsetof(C.lynx_piece_t{}.len) - unsafe.Offsetof(Piece{}.Len)]byte
)

// IoInfo holds introspection data for an immutable Lynx I/O schedule.
type IoInfo struct {
	Op            uint32
	Method        uint32
	HelperCount   uint32
	ReadCount     uint32
	Helpers       NodeMask
	LogicalBytes  uint64
	PhysicalBytes uint64
	OverreadBytes uint64
	OutputBytes   uint64
	Trust         uint32
	Sources       []SourceSlot
	Outputs       []Range
	Exact         []Range
	WireHash      Hash
	RecipeHash    Hash
	BindingHash   Hash
}

// StripeAuth binds the ordered V2 data shard digests to a stripe and generation.
type StripeAuth struct {
	StripeID       uint64
	Generation     uint64
	ExpectedDigest Hash
}

// Leaf binds one repair helper or target range LYNX-LEAF-V1 digest to a generation.
type Leaf struct {
	Generation uint64
	Digest     Hash
}

// LeafAuth authenticates reconstructed target ranges (LeafSha256) or both exact
// helper ranges and target ranges (HelperAndTargetSha256) during Schedule repair.
// A zero Scheme defaults to LeafSha256.
type LeafAuth struct {
	Scheme     IntegrityScheme
	StripeID   uint64
	Generation uint64
	Leaves     []Leaf
}

// ErrorReport holds the result of Locate or CorrectErrors.
type ErrorReport struct {
	Mode          EcMode
	Errors        uint32
	Erasures      uint32
	Rank          uint32
	Authenticated bool
	ErrorNodes    NodeMask
	ErasedNodes   NodeMask
}

// ABIVersion returns the compiled library ABI version (0x00020000).
func ABIVersion() uint32 {
	return uint32(C.lynx_abi_version())
}

// DetectedISA returns the highest CPU ISA detected on the current host.
func DetectedISA() ISA {
	return ISA(C.lynx_detected_isa())
}

// Describe queries resolved geometry and capabilities without constructing a plan.
func Describe(cfg Config, isa ISA) (PlanInfo, error) {
	cCfg := cfg.toC()
	var cInfo C.lynx_info_t
	if err := checkRC("Describe", C.lynx_describe(&cCfg, C.lynx_isa_t(isa), &cInfo)); err != nil {
		return PlanInfo{}, err
	}
	return infoFromC(cInfo), nil
}

func RoundShardBytes(cfg Config, requested uint64) (uint64, error) {
	c := cfg.toC()
	var value C.uint64_t
	err := checkRC("RoundShardBytes", C.lynx_round_shard_bytes(&c, C.uint64_t(requested), &value))
	return uint64(value), err
}
func (cfg Config) RoundShardBytes(requested uint64) (uint64, error) {
	return RoundShardBytes(cfg, requested)
}

// RecommendProfile resolves a concrete profile and layout for requested geometry and optional workload constraints.
func RecommendProfile(requested Config, workload *Workload) (Config, error) {
	cReq := requested.toC()
	var cOut C.lynx_config_t
	var wlPtr *C.lynx_workload_t
	var cWl C.lynx_workload_t
	if workload != nil {
		cWl = C.lynx_workload_t{
			workload:     C.uint32_t(workload.Workload),
			min_distance: C.uint32_t(workload.MinDistance),
			require_caps: C.uint64_t(workload.RequireCaps),
		}
		wlPtr = &cWl
	}
	if err := checkRC("RecommendProfile", C.lynx_recommend_profile(&cReq, wlPtr, &cOut)); err != nil {
		return Config{}, err
	}
	return Config{
		Profile:         Profile(cOut.profile),
		Layout:          Layout(cOut.layout),
		LayoutParameter: uint32(cOut.layout_parameter),
		K:               uint32(cOut.k),
		R:               uint32(cOut.r),
		L:               uint32(cOut.l),
		ShardBytes:      uint64(cOut.shard_bytes),
	}, nil
}

// WirePack packs a host-endian WireHeader into a canonical 64-byte WireDescriptor.
func WirePack(hdr WireHeader) (WireDescriptor, error) {
	var h C.lynx_wire_header_t
	for i := 0; i < 4; i++ {
		h.magic[i] = C.uint8_t(hdr.Magic[i])
	}
	h.wire_version = C.uint16_t(hdr.WireVersion)
	h.family = C.uint16_t(hdr.Family)
	h.profile = C.uint16_t(hdr.Profile)
	h.layout = C.uint16_t(hdr.Layout)
	h.layout_parameter = C.uint32_t(hdr.LayoutParameter)
	h.k = C.uint32_t(hdr.K)
	h.r = C.uint32_t(hdr.R)
	h.l = C.uint32_t(hdr.L)
	h.alpha = C.uint32_t(hdr.Alpha)
	h.shard_bytes = C.uint64_t(hdr.ShardBytes)
	h.field_tag = C.uint32_t(hdr.FieldTag)
	h.ring_param = C.uint32_t(hdr.RingParam)
	h.generator_tag = C.uint32_t(hdr.GeneratorTag)
	h.group_tag = C.uint32_t(hdr.GroupTag)
	h.reserved0 = C.uint32_t(hdr.Reserved0)
	h.reserved1 = C.uint32_t(hdr.Reserved1)
	var out C.lynx_wire_t
	if err := checkRC("WirePack", C.lynx_wire_pack(&h, &out)); err != nil {
		return WireDescriptor{}, err
	}
	return wireFromC(out), nil
}

// WireUnpack unpacks a canonical 64-byte WireDescriptor into a host-endian WireHeader.
func WireUnpack(wire WireDescriptor) (WireHeader, error) {
	w := wireToC(wire)
	var h C.lynx_wire_header_t
	if err := checkRC("WireUnpack", C.lynx_wire_unpack(&w, &h)); err != nil {
		return WireHeader{}, err
	}
	var magic [4]byte
	for i := 0; i < 4; i++ {
		magic[i] = byte(h.magic[i])
	}
	return WireHeader{
		Magic:           magic,
		WireVersion:     uint16(h.wire_version),
		Family:          uint16(h.family),
		Profile:         Profile(h.profile),
		Layout:          Layout(h.layout),
		LayoutParameter: uint32(h.layout_parameter),
		K:               uint32(h.k),
		R:               uint32(h.r),
		L:               uint32(h.l),
		Alpha:           uint32(h.alpha),
		ShardBytes:      uint64(h.shard_bytes),
		FieldTag:        uint32(h.field_tag),
		RingParam:       uint32(h.ring_param),
		GeneratorTag:    uint32(h.generator_tag),
		GroupTag:        uint32(h.group_tag),
		Reserved0:       uint32(h.reserved0),
		Reserved1:       uint32(h.reserved1),
	}, nil
}

// DescribeWire inspects a persisted 64-byte WireDescriptor and returns full PlanInfo metadata.
func DescribeWire(wire WireDescriptor, isa ISA) (PlanInfo, error) {
	w := wireToC(wire)
	var info C.lynx_info_t
	if err := checkRC("DescribeWire", C.lynx_inspect_wire(&w, C.lynx_isa_t(isa), &info)); err != nil {
		return PlanInfo{}, err
	}
	return infoFromC(info), nil
}

func InspectWire(wire WireDescriptor) (Config, error) {
	w := wireToC(wire)
	var info C.lynx_info_t
	if err := checkRC("InspectWire", C.lynx_inspect_wire(&w, C.LYNX_ISA_AUTO, &info)); err != nil {
		return Config{}, err
	}
	var h C.lynx_wire_header_t
	if err := checkRC("WireUnpack", C.lynx_wire_unpack(&w, &h)); err != nil {
		return Config{}, err
	}
	return Config{Profile: Profile(h.profile), Layout: Layout(h.layout), LayoutParameter: uint32(h.layout_parameter), K: uint32(h.k), L: uint32(h.l), R: uint32(h.r), ShardBytes: uint64(h.shard_bytes)}, nil
}

// XORDiff computes diff[i] = oldData[i] ^ newData[i] using Lynx's multi-ISA XOR kernel.
func XORDiff(oldData, newData, diff []byte) error {
	if len(oldData) != len(newData) || len(oldData) != len(diff) {
		return &Error{Op: "XORDiff", Code: C.LYNX_INVALID_SIZE}
	}
	if len(oldData) == 0 {
		return nil
	}
	rc := C.lynx_xor_diff(unsafe.Pointer(&oldData[0]), unsafe.Pointer(&newData[0]), unsafe.Pointer(&diff[0]), C.size_t(len(diff)))
	runtime.KeepAlive(oldData)
	runtime.KeepAlive(newData)
	runtime.KeepAlive(diff)
	return checkRC("XORDiff", rc)
}

type workspaceState struct {
	mu        sync.Mutex
	ptr       unsafe.Pointer
	cap       int
	closed    bool
	temporary bool
	cAuth     *C.lynx_integrity_t
	cLeaves   *C.lynx_leaf_t
	cLeafCap  int
	// Each Pinner can keep five pointers inline on 64-bit Go. Reuse them across
	// calls while this workspace is exclusively locked.
	pins [2*MaxNodes/5 + 1]runtime.Pinner
	used int
	// A node may contribute many disjoint source extents. Keep larger
	// descriptor and pin tables across repairs on the same workspace.
	extraInputs  []C.lynx_ro_t
	extraOutputs []C.lynx_rw_t
	extraPins    []runtime.Pinner
}

func (st *workspaceState) freeCMetaLocked() {
	if st.cAuth != nil {
		C.lynx_free_aligned(unsafe.Pointer(st.cAuth))
		st.cAuth = nil
	}
	if st.cLeaves != nil {
		C.lynx_free_aligned(unsafe.Pointer(st.cLeaves))
		st.cLeaves = nil
		st.cLeafCap = 0
	}
}

func (st *workspaceState) finalize() {
	st.mu.Lock()
	if st.ptr != nil {
		C.lynx_free_aligned(st.ptr)
		st.ptr = nil
		st.cap = 0
	}
	st.freeCMetaLocked()
	st.mu.Unlock()
}

// Workspace owns a reusable 64-byte aligned execution workspace arena.
type Workspace struct {
	state *workspaceState
}

// NewWorkspace returns an empty reusable Workspace.
func NewWorkspace() *Workspace {
	st := &workspaceState{}
	runtime.SetFinalizer(st, (*workspaceState).finalize)
	return &Workspace{state: st}
}

// Close releases the underlying 64-byte aligned arena. Idempotent.
func (w *Workspace) Close() error {
	if w == nil || w.state == nil {
		return nil
	}
	st := w.state
	st.mu.Lock()
	if st.ptr != nil {
		C.lynx_free_aligned(st.ptr)
		st.ptr = nil
		st.cap = 0
	}
	st.freeCMetaLocked()
	st.closed = true
	st.extraInputs = nil
	st.extraOutputs = nil
	st.extraPins = nil
	runtime.SetFinalizer(st, nil)
	st.mu.Unlock()
	runtime.KeepAlive(st)
	return nil
}

func (w *Workspace) ensureLocked(needed int) (unsafe.Pointer, int, error) {
	if w.state.closed {
		return nil, 0, ErrClosed
	}
	if needed <= w.state.cap {
		return w.state.ptr, w.state.cap, nil
	}
	p := C.lynx_alloc_aligned(C.size_t(needed))
	if p == nil {
		return nil, 0, &Error{Op: "Workspace.ensure", Code: C.LYNX_OUT_OF_MEMORY}
	}
	if w.state.ptr != nil {
		C.lynx_free_aligned(w.state.ptr)
	}
	w.state.ptr = p
	w.state.cap = needed
	return p, needed, nil
}

func (st *workspaceState) pinners() []runtime.Pinner {
	if len(st.extraPins) != 0 {
		return st.extraPins
	}
	return st.pins[:]
}

func (st *workspaceState) pin(ptr unsafe.Pointer) unsafe.Pointer {
	st.pinners()[st.used/5].Pin(ptr)
	st.used++
	return ptr
}

func (w *Workspace) acquire(size C.size_t) (*workspaceState, error) {
	if uint64(size) > math.MaxInt {
		return nil, &Error{"workspace", C.LYNX_OVERFLOW}
	}
	if w == nil {
		w = &Workspace{state: &workspaceState{temporary: true}}
	}
	if w.state == nil {
		return nil, ErrClosed
	}
	st := w.state
	st.mu.Lock()
	if _, _, err := w.ensureLocked(int(size)); err != nil {
		st.mu.Unlock()
		return nil, err
	}
	return st, nil
}

func (st *workspaceState) release() {
	pins := st.pinners()
	for i := 0; i < st.used; i += 5 {
		pins[i/5].Unpin()
	}
	st.extraPins = st.extraPins[:0]
	st.used = 0
	if st.temporary {
		C.lynx_free_aligned(st.ptr)
		st.freeCMetaLocked()
	}
	st.mu.Unlock()
	runtime.KeepAlive(st)
}

// ExecOptions configures a persistent worker pool. Omit it for serial execution.
type ExecOptions struct{ Workers int }
type planState struct {
	mu               sync.RWMutex
	ptr              *C.lynx_plan_t
	activeSchedules  int
	k, n, shardBytes int
	pool             *C.binding_pool
	exec             C.lynx_exec_t
}
type Plan struct{ state *planState }

func NewPlan(cfg Config, isa ISA, opts ...ExecOptions) (*Plan, error) {
	return newPlan(cfg, nil, isa, opts)
}
func NewPlanFromWire(wire WireDescriptor, isa ISA, opts ...ExecOptions) (*Plan, error) {
	cfg, err := InspectWire(wire)
	if err != nil {
		return nil, err
	}
	w := wireToC(wire)
	return newPlan(cfg, &w, isa, opts)
}
func newPlan(cfg Config, wire *C.lynx_wire_t, isa ISA, opts []ExecOptions) (*Plan, error) {
	workers := 1
	if len(opts) > 1 {
		return nil, ErrInvalidArgument
	}
	if len(opts) == 1 {
		workers = opts[0].Workers
	}
	if workers < 1 || workers > C.LYNX_MAX_WORKERS {
		return nil, ErrInvalidArgument
	}
	if cfg.ShardBytes > math.MaxInt {
		return nil, &Error{"NewPlan", C.LYNX_OVERFLOW}
	}
	var raw *C.lynx_plan_t
	var rc C.LynxResult
	if wire == nil {
		c := cfg.toC()
		rc = C.lynx_plan_create(&c, C.lynx_isa_t(isa), &raw)
	} else {
		rc = C.lynx_plan_from_wire(wire, C.lynx_isa_t(isa), &raw)
	}
	if err := checkRC("NewPlan", rc); err != nil {
		return nil, err
	}
	var info C.lynx_info_t
	if err := checkRC("Plan.Info", C.lynx_plan_info(raw, &info)); err != nil {
		C.lynx_plan_destroy(raw)
		return nil, err
	}
	st := &planState{ptr: raw, k: int(cfg.K), n: int(info.n), shardBytes: int(cfg.ShardBytes)}
	st.exec.workers = C.uint32_t(workers)
	if workers > 1 {
		st.pool = C.binding_pool_create(C.uint32_t(workers))
		if st.pool == nil {
			C.lynx_plan_destroy(raw)
			return nil, &Error{"worker pool", C.LYNX_OUT_OF_MEMORY}
		}
		st.exec.parallel_for = C.pool_callback()
		st.exec.ctx = unsafe.Pointer(st.pool)
	}
	runtime.SetFinalizer(st, (*planState).finalize)
	return &Plan{state: st}, nil
}
func (st *planState) finalize() {
	C.binding_pool_destroy(st.pool)
	C.lynx_plan_destroy(st.ptr)
	st.ptr = nil
	st.pool = nil
}
func (p *Plan) Close() error {
	if p == nil || p.state == nil {
		return nil
	}
	st := p.state
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.ptr == nil {
		return nil
	}
	if st.activeSchedules > 0 {
		return &Error{"Plan.Close", C.LYNX_BAD_STATE}
	}
	runtime.SetFinalizer(st, nil)
	st.finalize()
	return nil
}
func (p *Plan) lock() (*planState, error) {
	if p == nil || p.state == nil {
		return nil, ErrClosed
	}
	st := p.state
	st.mu.RLock()
	if st.ptr == nil {
		st.mu.RUnlock()
		return nil, ErrClosed
	}
	return st, nil
}
func (st *planState) unlock() { st.mu.RUnlock(); runtime.KeepAlive(st) }
func (p *Plan) DataShards() int {
	if p == nil || p.state == nil {
		return 0
	}
	return p.state.k
}

func (p *Plan) TotalShards() int {
	if p == nil || p.state == nil {
		return 0
	}
	return p.state.n
}

func (p *Plan) ParityShards() int {
	if p == nil || p.state == nil {
		return 0
	}
	return p.state.n - p.state.k
}

func (p *Plan) ShardBytes() int {
	if p == nil || p.state == nil {
		return 0
	}
	return p.state.shardBytes
}

// Info queries resolved plan metadata.
func (p *Plan) Info() (PlanInfo, error) {
	if p == nil || p.state == nil {
		return PlanInfo{}, ErrClosed
	}
	st := p.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return PlanInfo{}, ErrClosed
	}
	var cInfo C.lynx_info_t
	if err := checkRC("Plan.Info", C.lynx_plan_info(st.ptr, &cInfo)); err != nil {
		return PlanInfo{}, err
	}
	return infoFromC(cInfo), nil
}

// NodeInfo queries per-node role and locality/repair group metadata.
func (p *Plan) NodeInfo(node uint32) (NodeInfo, error) {
	st, err := p.lock()
	if err != nil {
		return NodeInfo{}, err
	}
	defer st.unlock()
	var r C.lynx_node_info_t
	err = checkRC("NodeInfo", C.lynx_node_info(st.ptr, C.uint32_t(node), &r))
	return NodeInfo{
		Node:        uint32(r.node),
		Kind:        NodeKind(r.kind),
		LocalGroup:  uint32(r.local_group),
		RackGroup:   uint32(r.rack_group),
		RepairGroup: uint32(r.repair_group),
		Position:    uint32(r.position),
		Caps:        uint64(r.caps),
	}, err
}

type PlaneExtent struct {
	Offset, Length         uint64
	Component, RepairGroup uint32
}

func (p *Plan) PlaneInfo(node, plane uint32) (PlaneExtent, error) {
	st, err := p.lock()
	if err != nil {
		return PlaneExtent{}, err
	}
	defer st.unlock()
	var r C.lynx_plane_extent_t
	err = checkRC("PlaneInfo", C.lynx_plane_info(st.ptr, C.uint32_t(node), C.uint32_t(plane), &r))
	return PlaneExtent{uint64(r.offset), uint64(r.length), uint32(r.component), uint32(r.repair_group)}, err
}
func (st *planState) need(op C.LynxOperation, s *C.lynx_schedule_t, ec *C.lynx_ec_request_t, n int) (C.size_t, error) {
	var need C.lynx_need_t
	err := checkRC("requirements", C.lynx_requirements(st.ptr, op, s, ec, st.exec.workers, C.size_t(n), &need))
	return need.workspace_bytes, err
}
func (st *planState) workspace(ws *Workspace, op C.LynxOperation, ec *C.lynx_ec_request_t, n int) (*workspaceState, error) {
	size, err := st.need(op, nil, ec, n)
	if err != nil {
		return nil, err
	}
	return ws.acquire(size)
}
func (w *workspaceState) ensureCAuth() (*C.lynx_integrity_t, error) {
	if w.cAuth == nil {
		p := C.lynx_alloc_aligned(C.size_t(unsafe.Sizeof(C.lynx_integrity_t{})))
		if p == nil {
			return nil, &Error{Op: "Workspace.auth", Code: C.LYNX_OUT_OF_MEMORY}
		}
		w.cAuth = (*C.lynx_integrity_t)(p)
	}
	return w.cAuth, nil
}

func (w *workspaceState) execution(st *planState, a *StripeAuth) (C.lynx_exec_t, error) {
	x := st.exec
	x.workspace = C.lynx_rw_t{data: w.ptr, bytes: C.size_t(w.cap)}
	if a != nil {
		ca, err := w.ensureCAuth()
		if err != nil {
			return C.lynx_exec_t{}, err
		}
		*ca = C.lynx_integrity_t{scheme: C.LYNX_STRIPE_SHA256, stripe_id: C.uint64_t(a.StripeID), generation: C.uint64_t(a.Generation), expected_digest: hashToC(a.ExpectedDigest)}
		x.auth = ca
	}
	return x, nil
}

func (w *workspaceState) repairExecution(st *planState, a *LeafAuth) (C.lynx_exec_t, error) {
	x := st.exec
	x.workspace = C.lynx_rw_t{data: w.ptr, bytes: C.size_t(w.cap)}
	if a != nil {
		scheme := a.Scheme
		if scheme == 0 {
			scheme = LeafSha256
		}
		if scheme != LeafSha256 && scheme != HelperAndTargetSha256 {
			return C.lynx_exec_t{}, ErrInvalidArgument
		}
		ca, err := w.ensureCAuth()
		if err != nil {
			return C.lynx_exec_t{}, err
		}
		n := len(a.Leaves)
		var leavesPtr *C.lynx_leaf_t
		if n > 0 {
			elemSize := int(unsafe.Sizeof(C.lynx_leaf_t{}))
			if n > math.MaxInt/elemSize {
				return C.lynx_exec_t{}, &Error{Op: "LeafAuth", Code: C.LYNX_OVERFLOW}
			}
			if n > w.cLeafCap {
				p := C.lynx_alloc_aligned(C.size_t(n * elemSize))
				if p == nil {
					return C.lynx_exec_t{}, &Error{Op: "LeafAuth", Code: C.LYNX_OUT_OF_MEMORY}
				}
				if w.cLeaves != nil {
					C.lynx_free_aligned(unsafe.Pointer(w.cLeaves))
				}
				w.cLeaves = (*C.lynx_leaf_t)(p)
				w.cLeafCap = n
			}
			cSlice := unsafe.Slice(w.cLeaves, n)
			for i, lf := range a.Leaves {
				cSlice[i] = C.lynx_leaf_t{generation: C.uint64_t(lf.Generation), digest: hashToC(lf.Digest)}
			}
			leavesPtr = w.cLeaves
		}
		*ca = C.lynx_integrity_t{
			scheme:     C.LynxIntegrityScheme(scheme),
			stripe_id:  C.uint64_t(a.StripeID),
			generation: C.uint64_t(a.Generation),
			leaves:     leavesPtr,
			leaf_count: C.size_t(n),
		}
		x.auth = ca
	}
	return x, nil
}

func (w *workspaceState) pointers(out []unsafe.Pointer, shards [][]byte, size int) error {
	for i, b := range shards {
		if len(b) != size {
			return &Error{"shard", C.LYNX_INVALID_SIZE}
		}
		out[i] = w.pin(unsafe.Pointer(&b[0]))
	}
	return nil
}
func (w *workspaceState) views(out []C.lynx_ro_t, shards [][]byte, size int) error {
	for i, b := range shards {
		if len(b) != size {
			return &Error{"shard", C.LYNX_INVALID_SIZE}
		}
		out[i] = C.lynx_ro_t{data: w.pin(unsafe.Pointer(&b[0])), bytes: C.size_t(size)}
	}
	return nil
}
func (p *Plan) Encode(data, parity [][]byte, ws *Workspace) error {
	st, err := p.lock()
	if err != nil {
		return err
	}
	defer st.unlock()
	if len(data) != st.k || len(parity) != st.n-st.k {
		return &Error{"Encode", C.LYNX_INVALID_SIZE}
	}
	w, err := st.workspace(ws, C.LYNX_OP_ENCODE, nil, 0)
	if err != nil {
		return err
	}
	defer w.release()
	var table [MaxNodes]unsafe.Pointer
	if err = w.pointers(table[:], data, st.shardBytes); err != nil {
		return err
	}
	if err = w.pointers(table[st.k:], parity, st.shardBytes); err != nil {
		return err
	}
	x, err := w.execution(st, nil)
	if err != nil {
		return err
	}
	return checkRC("Encode", C.lynx_encode_shards(st.ptr, tablePtr(table[:st.k]), tablePtr(table[st.k:]), w.ptr, C.size_t(w.cap), &x))
}

func (p *Plan) Verify(shards [][]byte, auth *StripeAuth, ws *Workspace) error {
	st, err := p.lock()
	if err != nil {
		return err
	}
	defer st.unlock()
	if len(shards) != st.n {
		return &Error{"Verify", C.LYNX_INVALID_SIZE}
	}
	w, err := st.workspace(ws, C.LYNX_OP_VERIFY, nil, st.n)
	if err != nil {
		return err
	}
	defer w.release()
	var table [MaxNodes]unsafe.Pointer
	if err = w.pointers(table[:], shards, st.shardBytes); err != nil {
		return err
	}
	x, err := w.execution(st, auth)
	if err != nil {
		return err
	}
	return checkRC("Verify", C.lynx_verify_shards(st.ptr, tablePtr(table[:]), w.ptr, C.size_t(w.cap), &x))
}

func (p *Plan) StripeDigest(data [][]byte, stripeID, generation uint64, ws *Workspace) (Hash, error) {
	st, err := p.lock()
	if err != nil {
		return Hash{}, err
	}
	defer st.unlock()
	if len(data) != st.k {
		return Hash{}, &Error{"StripeDigest", C.LYNX_INVALID_SIZE}
	}
	w, err := st.workspace(ws, C.LYNX_OP_DIGEST, nil, st.k)
	if err != nil {
		return Hash{}, err
	}
	defer w.release()
	var table [MaxNodes]C.lynx_ro_t
	if err = w.views(table[:], data, st.shardBytes); err != nil {
		return Hash{}, err
	}
	var hash C.lynx_hash_t
	x, err := w.execution(st, nil)
	if err != nil {
		return Hash{}, err
	}
	err = checkRC("StripeDigest", C.digest(st.ptr, tablePtr(table[:]), C.size_t(st.k), C.uint64_t(stripeID), C.uint64_t(generation), &hash, &x))
	return hashFromC(hash), err
}

func (p *Plan) LeafDigest(data []byte, stripeID, generation uint64, leaf Range, ws *Workspace) (Hash, error) {
	st, err := p.lock()
	if err != nil {
		return Hash{}, err
	}
	defer st.unlock()
	if len(data) == 0 || uint64(len(data)) != leaf.Len {
		return Hash{}, &Error{"LeafDigest", C.LYNX_INVALID_SIZE}
	}
	w, err := st.workspace(ws, C.LYNX_OP_DIGEST, nil, 1)
	if err != nil {
		return Hash{}, err
	}
	defer w.release()
	ptr := w.pin(unsafe.Pointer(&data[0]))
	cLeaf := C.lynx_range_t{
		node: C.uint32_t(leaf.Node),
		role: C.uint32_t(leaf.Role),
		off:  C.uint64_t(leaf.Off),
		len:  C.uint64_t(leaf.Len),
	}
	var hash C.lynx_hash_t
	x, err := w.execution(st, nil)
	if err != nil {
		return Hash{}, err
	}
	err = checkRC("LeafDigest", C.leaf_digest(st.ptr, ptr, C.size_t(len(data)), C.uint64_t(stripeID), C.uint64_t(generation), cLeaf, &hash, &x))
	return hashFromC(hash), err
}

func (p *Plan) Locate(mode EcMode, erased []uint32, errorBudget uint32, shards [][]byte, auth *StripeAuth, ws *Workspace) (ErrorReport, error) {
	return p.ec("Locate", mode, erased, errorBudget, shards, auth, ws)
}
func (p *Plan) CorrectErrors(mode EcMode, erased []uint32, errorBudget uint32, shards [][]byte, auth *StripeAuth, ws *Workspace) (ErrorReport, error) {
	return p.ec("CorrectErrors", mode, erased, errorBudget, shards, auth, ws)
}
func (p *Plan) RecoverErasures(erased []uint32, shards [][]byte, ws *Workspace) error {
	_, err := p.ec("RecoverErasures", EcBoundedDistance, erased, 0, shards, nil, ws)
	return err
}
func (p *Plan) ec(op string, mode EcMode, erased []uint32, budget uint32, shards [][]byte, auth *StripeAuth, ws *Workspace) (ErrorReport, error) {
	st, err := p.lock()
	if err != nil {
		return ErrorReport{}, err
	}
	defer st.unlock()
	mask, err := checkedMask(erased, uint32(st.n))
	if err != nil {
		return ErrorReport{}, err
	}
	if len(shards) != st.n {
		return ErrorReport{}, &Error{op, C.LYNX_INVALID_SIZE}
	}
	ec := C.lynx_ec_request_t{mode: C.LynxEcMode(mode), error_budget: C.uint32_t(budget), erased: mask.toC()}
	operation := C.LynxOperation(C.LYNX_OP_CORRECT)
	if op == "Locate" {
		operation = C.LYNX_OP_LOCATE
	}
	w, err := st.workspace(ws, operation, &ec, st.n)
	if err != nil {
		return ErrorReport{}, err
	}
	defer w.release()
	x, err := w.execution(st, auth)
	if err != nil {
		return ErrorReport{}, err
	}
	var result C.lynx_ec_result_t
	var rc C.LynxResult
	if op == "Locate" {
		var table [MaxNodes]C.lynx_ro_t
		if err = w.views(table[:], shards, st.shardBytes); err != nil {
			return ErrorReport{}, err
		}
		rc = C.locate(st.ptr, &ec, tablePtr(table[:]), C.size_t(st.n), &result, &x)
	} else {
		var table [MaxNodes]unsafe.Pointer
		if err = w.pointers(table[:], shards, st.shardBytes); err != nil {
			return ErrorReport{}, err
		}
		if op == "RecoverErasures" {
			rc = C.lynx_recover_erasures(st.ptr, ec.erased, tablePtr(table[:]), w.ptr, C.size_t(w.cap), &x)
		} else {
			rc = C.lynx_correct_errors(st.ptr, &ec, tablePtr(table[:]), w.ptr, C.size_t(w.cap), &result, &x)
		}
	}
	if err = checkRC(op, rc); err != nil {
		return ErrorReport{}, err
	}
	return ErrorReport{EcMode(result.mode), uint32(result.errors), uint32(result.erasures), uint32(result.rank), result.authenticated != 0, maskFromC(result.error_nodes), maskFromC(result.erased_nodes)}, nil
}

// RepairRequest selects unavailable nodes and the subset to reconstruct.
type RepairRequest struct {
	Unavailable, Wanted, Slow    []uint32
	Method                       RepairMode
	Objective, Trust, MaxHelpers uint32
}

func (r RepairRequest) raw(n uint32) (C.lynx_repair_request_t, error) {
	var req C.lynx_repair_request_t
	for _, pair := range []struct {
		nodes []uint32
		dst   *C.lynx_mask_t
	}{
		{r.Unavailable, &req.unavailable}, {r.Wanted, &req.wanted}, {r.Slow, &req.slow},
	} {
		mask, err := checkedMask(pair.nodes, n)
		if err != nil {
			return req, err
		}
		*pair.dst = mask.toC()
	}
	req.method = C.LynxRepairMode(r.Method)
	req.objective = C.uint32_t(r.Objective)
	req.trust = C.uint32_t(r.Trust)
	req.max_helpers = C.uint32_t(r.MaxHelpers)
	return req, nil
}

// ReadPolicy selects exact extents or power-of-two device sectors.
type ReadPolicy struct {
	device      bool
	sectorBytes int
}

func ExactReads() ReadPolicy                 { return ReadPolicy{} }
func DeviceReads(sectorBytes int) ReadPolicy { return ReadPolicy{true, sectorBytes} }
func (r ReadPolicy) raw() (C.lynx_io_policy_t, error) {
	if !r.device {
		return C.lynx_io_policy_t{policy: C.LYNX_IO_EXACT}, nil
	}
	sectorBytes := r.sectorBytes
	if sectorBytes <= 0 || uint64(sectorBytes) > math.MaxUint32 || (sectorBytes&(sectorBytes-1)) != 0 {
		return C.lynx_io_policy_t{}, ErrInvalidArgument
	}
	return C.lynx_io_policy_t{policy: C.LYNX_IO_DEVICE, sector_bytes: C.uint32_t(sectorBytes)}, nil
}

type Schedule struct{ state *scheduleState }
type scheduleState struct {
	mu      sync.RWMutex
	parent  *planState
	ptr     *C.lynx_schedule_t
	arena   unsafe.Pointer
	info    IoInfo
	size    C.size_t
	binding C.lynx_hash_t
}

func (p *Plan) PrepareRepair(req RepairRequest, policy ReadPolicy) (*Schedule, error) {
	if p == nil || p.state == nil {
		return nil, ErrClosed
	}
	st := p.state
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.ptr == nil {
		return nil, ErrClosed
	}
	raw, err := req.raw(uint32(st.n))
	if err != nil {
		return nil, err
	}
	io, err := policy.raw()
	if err != nil {
		return nil, err
	}
	var sched *C.lynx_schedule_t
	if err = checkRC("PrepareRepair", C.lynx_schedule_create(st.ptr, &raw, &io, &sched)); err != nil {
		return nil, err
	}
	return st.schedule(sched, nil)
}

// schedule takes ownership of ptr and any placement arena under the plan lock.
func (st *planState) schedule(ptr *C.lynx_schedule_t, arena unsafe.Pointer) (*Schedule, error) {
	var raw C.lynx_schedule_info_t
	err := checkRC("Schedule.Info", C.lynx_schedule_info(ptr, &raw))
	var size C.size_t
	if err == nil {
		size, err = st.need(C.LYNX_OP_REPAIR, ptr, nil, 0)
	}
	if err != nil {
		C.lynx_schedule_destroy(ptr)
		C.lynx_free_aligned(arena)
		return nil, err
	}
	state := &scheduleState{ptr: ptr, parent: st, arena: arena, size: size, info: ioInfo(raw), binding: raw.binding_hash}
	st.activeSchedules++
	runtime.SetFinalizer(state, (*scheduleState).finalize)
	return &Schedule{state}, nil
}

func ioInfo(raw C.lynx_schedule_info_t) IoInfo {
	var sources []SourceSlot
	if raw.source_count > 0 && raw.sources != nil {
		cSrcs := unsafe.Slice(raw.sources, int(raw.source_count))
		sources = make([]SourceSlot, len(cSrcs))
		for i, x := range cSrcs {
			sources[i] = SourceSlot{
				Kind:     uint32(x.kind),
				Node:     uint32(x.node),
				Region:   uint32(x.region),
				MemAlign: uint32(x.mem_align),
				Off:      uint64(x.off),
				Len:      uint64(x.len),
			}
		}
	}
	var outputs []Range
	if raw.output_count > 0 && raw.outputs != nil {
		cOuts := unsafe.Slice(raw.outputs, int(raw.output_count))
		outputs = make([]Range, len(cOuts))
		for i, x := range cOuts {
			outputs[i] = Range{
				Node: uint32(x.node),
				Role: uint32(x.role),
				Off:  uint64(x.off),
				Len:  uint64(x.len),
			}
		}
	}
	var exact []Range
	if raw.exact_count > 0 && raw.exact != nil {
		cEx := unsafe.Slice(raw.exact, int(raw.exact_count))
		exact = make([]Range, len(cEx))
		for i, x := range cEx {
			exact[i] = Range{
				Node: uint32(x.node),
				Role: uint32(x.role),
				Off:  uint64(x.off),
				Len:  uint64(x.len),
			}
		}
	}
	return IoInfo{
		Op:            uint32(raw.op),
		Method:        uint32(raw.method),
		HelperCount:   uint32(raw.helper_count),
		ReadCount:     uint32(raw.read_count),
		Helpers:       maskFromC(raw.helpers),
		LogicalBytes:  uint64(raw.logical_bytes),
		PhysicalBytes: uint64(raw.physical_bytes),
		OverreadBytes: uint64(raw.overread_bytes),
		OutputBytes:   uint64(raw.output_bytes),
		Trust:         uint32(raw.trust),
		Sources:       sources,
		Outputs:       outputs,
		Exact:         exact,
		WireHash:      hashFromC(raw.wire_hash),
		RecipeHash:    hashFromC(raw.recipe_hash),
		BindingHash:   hashFromC(raw.binding_hash),
	}
}
func (st *scheduleState) finalize() {
	C.lynx_schedule_destroy(st.ptr)
	C.lynx_free_aligned(st.arena)
	st.ptr = nil
	st.arena = nil
	st.parent.mu.Lock()
	st.parent.activeSchedules--
	st.parent.mu.Unlock()
}
func (s *Schedule) Close() error {
	if s == nil || s.state == nil {
		return nil
	}
	st := s.state
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.ptr != nil {
		runtime.SetFinalizer(st, nil)
		st.finalize()
	}
	return nil
}

func (s *Schedule) lock() (*scheduleState, error) {
	if s == nil || s.state == nil {
		return nil, ErrClosed
	}
	st := s.state
	st.mu.RLock()
	if st.ptr == nil {
		st.mu.RUnlock()
		return nil, ErrClosed
	}
	return st, nil
}
func (st *scheduleState) unlock() { st.mu.RUnlock(); runtime.KeepAlive(st) }

func (s *Schedule) RebindIO(policy ReadPolicy) (*Schedule, error) {
	st, err := s.lock()
	if err != nil {
		return nil, err
	}
	defer st.unlock()
	io, err := policy.raw()
	if err != nil {
		return nil, err
	}
	p := st.parent
	p.mu.Lock()
	defer p.mu.Unlock()
	var sizes C.lynx_repair_sizes_t
	if err = checkRC("RebindSizes", C.lynx_rebind_sizes(p.ptr, st.ptr, &io, &sizes)); err != nil {
		return nil, err
	}
	scratch := C.lynx_alloc_aligned(sizes.scratch_bytes)
	if scratch == nil && sizes.scratch_bytes > 0 {
		return nil, &Error{"RebindIO", C.LYNX_OUT_OF_MEMORY}
	}
	defer C.lynx_free_aligned(scratch)
	arena := C.lynx_alloc_aligned(sizes.storage_bytes)
	if arena == nil {
		return nil, &Error{"RebindIO", C.LYNX_OUT_OF_MEMORY}
	}
	var out *C.lynx_schedule_t
	if err = checkRC("RebindIO", C.lynx_rebind_io(p.ptr, st.ptr, &io, arena, sizes.storage_bytes, scratch, sizes.scratch_bytes, &out)); err != nil {
		C.lynx_free_aligned(arena)
		return nil, err
	}
	return p.schedule(out, arena)
}

// Cached metadata remains available after Close, as it does for Plan.
// Return copies so callers cannot mutate the cached slot validation data.
func (s *Schedule) Sources() []SourceSlot {
	if s == nil || s.state == nil {
		return nil
	}
	return slices.Clone(s.state.info.Sources)
}
func (s *Schedule) Outputs() []Range {
	if s == nil || s.state == nil {
		return nil
	}
	return slices.Clone(s.state.info.Outputs)
}
func (s *Schedule) Exact() []Range {
	if s == nil || s.state == nil {
		return nil
	}
	return slices.Clone(s.state.info.Exact)
}
func (s *Schedule) Trust() uint32 {
	if s == nil || s.state == nil {
		return 0
	}
	return s.state.info.Trust
}

// Recipe returns the logical recipe hash, independent of the physical binding.
func (s *Schedule) Recipe() Hash {
	if s == nil || s.state == nil {
		return Hash{}
	}
	return s.state.info.RecipeHash
}
func (s *Schedule) LogicalBytes() uint64 {
	if s == nil || s.state == nil {
		return 0
	}
	return s.state.info.LogicalBytes
}
func (s *Schedule) PhysicalBytes() uint64 {
	if s == nil || s.state == nil {
		return 0
	}
	return s.state.info.PhysicalBytes
}
func (s *Schedule) WorkspaceBytes() uint64 {
	if s == nil || s.state == nil {
		return 0
	}
	return uint64(s.state.size)
}
func (s *Schedule) IoInfo() (IoInfo, error) {
	st, err := s.lock()
	if err != nil {
		return IoInfo{}, err
	}
	defer st.unlock()
	info := st.info
	info.Sources = s.Sources()
	info.Outputs = s.Outputs()
	info.Exact = s.Exact()
	return info, nil
}

func (s *Schedule) RepairInto(sources, outputs [][]byte, ws *Workspace) error {
	return s.repair(sources, outputs, false, nil, ws)
}
func (s *Schedule) RepairIntoAuth(sources, outputs [][]byte, auth *LeafAuth, ws *Workspace) error {
	return s.repair(sources, outputs, false, auth, ws)
}
func (s *Schedule) RepairShards(shards, outputs [][]byte, ws *Workspace) error {
	return s.repair(shards, outputs, true, nil, ws)
}
func (s *Schedule) RepairShardsAuth(shards, outputs [][]byte, auth *LeafAuth, ws *Workspace) error {
	return s.repair(shards, outputs, true, auth, ws)
}

func resizeTable[T any](table []T, n int) []T {
	if cap(table) < n {
		return make([]T, n)
	}
	return table[:n]
}

func (s *Schedule) repair(src, dst [][]byte, whole bool, auth *LeafAuth, ws *Workspace) error {
	st, err := s.lock()
	if err != nil {
		return err
	}
	defer st.unlock()
	p := st.parent
	n, m := len(st.info.Sources), len(st.info.Outputs)
	bad := func() error { return &Error{"RepairInto", C.LYNX_INVALID_SIZE} }
	if (whole && len(src) != p.n) || (!whole && len(src) != n) || len(dst) != m {
		return bad()
	}
	w, err := ws.acquire(st.size)
	if err != nil {
		return err
	}
	defer w.release()
	var inlineInputs [MaxNodes]C.lynx_ro_t
	var inlineOutputs [MaxNodes]C.lynx_rw_t
	inputs, outputs := inlineInputs[:], inlineOutputs[:]
	if n > MaxNodes || m > MaxNodes {
		w.extraPins = resizeTable(w.extraPins, (n+m+4)/5)
	}
	// Clear cached pointers before unpinning, including on validation errors.
	if n > MaxNodes {
		w.extraInputs = resizeTable(w.extraInputs, n)
		inputs = w.extraInputs
		defer clear(inputs)
	}
	if m > MaxNodes {
		w.extraOutputs = resizeTable(w.extraOutputs, m)
		outputs = w.extraOutputs
		defer clear(outputs)
	}
	for i, r := range st.info.Sources {
		var b []byte
		if whole {
			b = src[r.Node]
			if len(b) != p.shardBytes || r.Off+r.Len > uint64(len(b)) {
				return bad()
			}
			b = b[r.Off : r.Off+r.Len]
		} else {
			b = src[i]
		}
		if uint64(len(b)) != r.Len {
			return bad()
		}
		inputs[i] = C.lynx_ro_t{data: w.pin(unsafe.Pointer(&b[0])), bytes: C.size_t(len(b))}
	}
	for i, b := range dst {
		if uint64(len(b)) != st.info.Outputs[i].Len {
			return bad()
		}
		outputs[i] = C.lynx_rw_t{data: w.pin(unsafe.Pointer(&b[0])), bytes: C.size_t(len(b))}
	}
	x, err := w.repairExecution(p, auth)
	if err != nil {
		return err
	}
	return checkRC("RepairInto", C.repair_slices(p.ptr, st.ptr, tablePtr(inputs[:n]), C.size_t(n), tablePtr(outputs[:m]), C.size_t(m), st.binding, &x))
}

func (s *Schedule) RepairFlat(src []byte, in []Piece, dst []byte, out []Piece, ws *Workspace) error {
	return s.RepairFlatAuth(src, in, dst, out, nil, ws)
}

func (s *Schedule) RepairFlatAuth(src []byte, in []Piece, dst []byte, out []Piece, auth *LeafAuth, ws *Workspace) error {
	st, err := s.lock()
	if err != nil {
		return err
	}
	defer st.unlock()
	p := st.parent
	size, err := p.need(C.LYNX_OP_REPAIR, st.ptr, nil, len(in)+len(out)+2)
	if err != nil {
		return err
	}
	w, err := ws.acquire(size)
	if err != nil {
		return err
	}
	defer w.release()
	x, err := w.repairExecution(p, auth)
	if err != nil {
		return err
	}
	srcPtr := (*C.uint8_t)(pinTable(w, src))
	inPtr := (*C.lynx_piece_t)(pinTable(w, in))
	dstPtr := (*C.uint8_t)(pinTable(w, dst))
	outPtr := (*C.lynx_piece_t)(pinTable(w, out))
	return checkRC("RepairFlat", C.repair_flat(p.ptr, st.ptr, srcPtr, C.size_t(len(src)), inPtr, C.size_t(len(in)),
		dstPtr, C.size_t(len(dst)), outPtr, C.size_t(len(out)), st.binding, &x))
}

// BatchJob describes one stripe repair inside Schedule.RepairBatch.
// When WholeShards is true, Sources holds all N stripe shards indexed by node;
// otherwise Sources holds exact Schedule.Sources() slices in schedule order.
type BatchJob struct {
	Sources     [][]byte
	Outputs     [][]byte
	Auth        *LeafAuth
	WholeShards bool
}

// RepairBatch executes multiple independent stripe repairs sharing a single Schedule
// via lynx_repair_batch (disjoint C workspaces, parallel across Plan workers).
func (s *Schedule) RepairBatch(jobs []BatchJob) ([]error, error) {
	st, err := s.lock()
	if err != nil {
		return nil, err
	}
	defer st.unlock()
	count := len(jobs)
	if count == 0 {
		return nil, nil
	}
	p := st.parent
	n, m := len(st.info.Sources), len(st.info.Outputs)
	bad := func() error { return &Error{"RepairBatch", C.LYNX_INVALID_SIZE} }

	for _, jb := range jobs {
		if (jb.WholeShards && len(jb.Sources) != p.n) || (!jb.WholeShards && len(jb.Sources) != n) || len(jb.Outputs) != m {
			return nil, bad()
		}
		for i, r := range st.info.Sources {
			var b []byte
			if jb.WholeShards {
				b = jb.Sources[r.Node]
				if len(b) != p.shardBytes || r.Off > uint64(len(b)) || r.Len > uint64(len(b))-r.Off {
					return nil, bad()
				}
				b = b[r.Off : r.Off+r.Len]
			} else {
				b = jb.Sources[i]
			}
			if uint64(len(b)) != r.Len {
				return nil, bad()
			}
		}
		for i, b := range jb.Outputs {
			if uint64(len(b)) != st.info.Outputs[i].Len {
				return nil, bad()
			}
		}
	}

	maxElem := unsafe.Sizeof(C.lynx_in_t{})
	if unsafe.Sizeof(C.lynx_exec_t{}) > maxElem {
		maxElem = unsafe.Sizeof(C.lynx_exec_t{})
	}
	if uint64(count) > uint64(^C.size_t(0))/uint64(maxElem) {
		return nil, &Error{"RepairBatch", C.LYNX_OVERFLOW}
	}

	var pinner runtime.Pinner
	defer pinner.Unpin()

	cJobPtrsPtr := C.lynx_alloc_aligned(C.size_t(count) * C.size_t(unsafe.Sizeof((*C.lynx_job_t)(nil))))
	cJobsPtr := C.lynx_alloc_aligned(C.size_t(count) * C.size_t(unsafe.Sizeof(C.lynx_job_t{})))
	cInsPtr := C.lynx_alloc_aligned(C.size_t(count) * C.size_t(unsafe.Sizeof(C.lynx_in_t{})))
	cOutsPtr := C.lynx_alloc_aligned(C.size_t(count) * C.size_t(unsafe.Sizeof(C.lynx_out_t{})))
	cExecsPtr := C.lynx_alloc_aligned(C.size_t(count) * C.size_t(unsafe.Sizeof(C.lynx_exec_t{})))
	cStatusesPtr := C.lynx_alloc_aligned(C.size_t(count) * C.size_t(unsafe.Sizeof(C.LynxResult(0))))
	cBindingPtr := C.lynx_alloc_aligned(C.size_t(unsafe.Sizeof(C.lynx_hash_t{})))
	if cJobPtrsPtr == nil || cJobsPtr == nil || cInsPtr == nil || cOutsPtr == nil ||
		cExecsPtr == nil || cStatusesPtr == nil || cBindingPtr == nil {
		C.lynx_free_aligned(cJobPtrsPtr)
		C.lynx_free_aligned(cJobsPtr)
		C.lynx_free_aligned(cInsPtr)
		C.lynx_free_aligned(cOutsPtr)
		C.lynx_free_aligned(cExecsPtr)
		C.lynx_free_aligned(cStatusesPtr)
		C.lynx_free_aligned(cBindingPtr)
		return nil, &Error{"RepairBatch", C.LYNX_OUT_OF_MEMORY}
	}
	defer C.lynx_free_aligned(cJobPtrsPtr)
	defer C.lynx_free_aligned(cJobsPtr)
	defer C.lynx_free_aligned(cInsPtr)
	defer C.lynx_free_aligned(cOutsPtr)
	defer C.lynx_free_aligned(cExecsPtr)
	defer C.lynx_free_aligned(cStatusesPtr)
	defer C.lynx_free_aligned(cBindingPtr)

	*(*C.lynx_hash_t)(cBindingPtr) = st.binding
	cJobPtrs := unsafe.Slice((**C.lynx_job_t)(cJobPtrsPtr), count)
	cJobs := unsafe.Slice((*C.lynx_job_t)(cJobsPtr), count)
	cIns := unsafe.Slice((*C.lynx_in_t)(cInsPtr), count)
	cOuts := unsafe.Slice((*C.lynx_out_t)(cOutsPtr), count)
	cExecs := unsafe.Slice((*C.lynx_exec_t)(cExecsPtr), count)
	cStatuses := unsafe.Slice((*C.LynxResult)(cStatusesPtr), count)

	var allocs []unsafe.Pointer
	defer func() {
		for _, ptr := range allocs {
			C.lynx_free_aligned(ptr)
		}
	}()
	alloc := func(bytes C.size_t) (unsafe.Pointer, error) {
		if bytes == 0 {
			return nil, nil
		}
		ptr := C.lynx_alloc_aligned(bytes)
		if ptr == nil {
			return nil, &Error{"RepairBatch", C.LYNX_OUT_OF_MEMORY}
		}
		allocs = append(allocs, ptr)
		return ptr, nil
	}

	for j, jb := range jobs {
		roPtr, err := alloc(C.size_t(n) * C.size_t(unsafe.Sizeof(C.lynx_ro_t{})))
		if err != nil {
			return nil, err
		}
		rwPtr, err := alloc(C.size_t(m) * C.size_t(unsafe.Sizeof(C.lynx_rw_t{})))
		if err != nil {
			return nil, err
		}
		wsPtr, err := alloc(st.size)
		if err != nil {
			return nil, err
		}
		if n > 0 {
			ros := unsafe.Slice((*C.lynx_ro_t)(roPtr), n)
			for i, r := range st.info.Sources {
				var b []byte
				if jb.WholeShards {
					b = jb.Sources[r.Node][r.Off : r.Off+r.Len]
				} else {
					b = jb.Sources[i]
				}
				p := unsafe.Pointer(&b[0])
				pinner.Pin(p)
				ros[i] = C.lynx_ro_t{data: p, bytes: C.size_t(len(b))}
			}
		}
		if m > 0 {
			rws := unsafe.Slice((*C.lynx_rw_t)(rwPtr), m)
			for i, b := range jb.Outputs {
				p := unsafe.Pointer(&b[0])
				pinner.Pin(p)
				rws[i] = C.lynx_rw_t{data: p, bytes: C.size_t(len(b))}
			}
		}
		cIns[j] = C.lynx_in_t{
			space:   C.LYNX_SOURCE_SLOTS,
			buffers: (*C.lynx_ro_t)(roPtr),
			count:   C.size_t(n),
			binding: (*C.lynx_hash_t)(cBindingPtr),
		}
		cOuts[j] = C.lynx_out_t{
			buffers: (*C.lynx_rw_t)(rwPtr),
			count:   C.size_t(m),
		}
		x := p.exec
		x.workspace = C.lynx_rw_t{data: wsPtr, bytes: st.size}
		if jb.Auth != nil {
			scheme := jb.Auth.Scheme
			if scheme == 0 {
				scheme = LeafSha256
			}
			if scheme != LeafSha256 && scheme != HelperAndTargetSha256 {
				return nil, ErrInvalidArgument
			}
			authPtr, err := alloc(C.size_t(unsafe.Sizeof(C.lynx_integrity_t{})))
			if err != nil {
				return nil, err
			}
			var leavesPtr *C.lynx_leaf_t
			nl := len(jb.Auth.Leaves)
			if nl > 0 {
				lp, err := alloc(C.size_t(nl) * C.size_t(unsafe.Sizeof(C.lynx_leaf_t{})))
				if err != nil {
					return nil, err
				}
				cLeaves := unsafe.Slice((*C.lynx_leaf_t)(lp), nl)
				for li, lf := range jb.Auth.Leaves {
					cLeaves[li] = C.lynx_leaf_t{generation: C.uint64_t(lf.Generation), digest: hashToC(lf.Digest)}
				}
				leavesPtr = (*C.lynx_leaf_t)(lp)
			}
			*(*C.lynx_integrity_t)(authPtr) = C.lynx_integrity_t{
				scheme:     C.LynxIntegrityScheme(scheme),
				stripe_id:  C.uint64_t(jb.Auth.StripeID),
				generation: C.uint64_t(jb.Auth.Generation),
				leaves:     leavesPtr,
				leaf_count: C.size_t(nl),
			}
			x.auth = (*C.lynx_integrity_t)(authPtr)
		}
		cExecs[j] = x
		cJobs[j] = C.lynx_job_t{
			in:   &cIns[j],
			out:  &cOuts[j],
			exec: &cExecs[j],
		}
		cJobPtrs[j] = &cJobs[j]
	}

	rc := C.lynx_repair_batch(p.ptr, st.ptr, (**C.lynx_job_t)(cJobPtrsPtr), C.size_t(count), (*C.LynxResult)(cStatusesPtr))
	outErrs := make([]error, count)
	for i := 0; i < count; i++ {
		outErrs[i] = checkRC("RepairBatch", cStatuses[i])
	}
	return outErrs, checkRC("RepairBatch", rc)
}

// Pass a pointer to the descriptor table. Only the pinned byte ranges are
// visible to C, including when a byte array is a field of a larger Go object.
func tablePtr[T any](table []T) *T {
	if len(table) == 0 {
		return nil
	}
	return &table[0]
}

func pinTable[T any](w *workspaceState, table []T) unsafe.Pointer {
	if len(table) == 0 {
		return nil
	}
	return w.pin(unsafe.Pointer(&table[0]))
}
