// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.

//go:generate ../build_native.sh

// Package lynx provides idiomatic, race-safe, cgocheck2-clean Go (cgo)
// bindings for Lynx v1.0 (LYNX_1.0) storage-native erasure coding.
//
// Focuses cleanly on Lynx's 4 orthogonal production winners:
//   - ClayShared16Config (Clay101 Shared16, e.g. 10+4, minimum-I/O MDS)
//   - TransposeFlatT16Config (Cyc230 Flat-T16, e.g. 64+16, wide-stripe MDS)
//   - LRCMRSumrankConfig (LRC300, e.g. (12,2,2), maximally recoverable LRC)
//   - LRCCauchyConfig (LRC301, e.g. (12,2,2), optimal-distance Cauchy LRC)
package lynx

/*
#include <lynx/lynx.h>
#include <stdlib.h>
#include <string.h>

static inline LynxResult lynx_go_xor_diff(
	const uint8_t *old_data,
	const uint8_t *new_data,
	uint8_t       *diff,
	size_t         bytes
) {
	return lynx_xor_diff((const void *)old_data, (const void *)new_data, (void *)diff, bytes);
}

static inline LynxResult lynx_go_encode(
	const LynxPlan  *plan,
	const lynx_ro_t *in_bufs,
	size_t           in_count,
	const lynx_rw_t *out_bufs,
	size_t           out_count,
	void            *ws_ptr,
	size_t           ws_bytes
) {
	lynx_in_t in_v;
	memset(&in_v, 0, sizeof(in_v));
	in_v.struct_size = (uint32_t)sizeof(in_v);
	in_v.space       = LYNX_EXACT_SLOTS;
	in_v.buffers     = in_bufs;
	in_v.count       = in_count;

	lynx_out_t out_v;
	memset(&out_v, 0, sizeof(out_v));
	out_v.struct_size = (uint32_t)sizeof(out_v);
	out_v.buffers     = out_bufs;
	out_v.count       = out_count;

	lynx_exec_t ex;
	memset(&ex, 0, sizeof(ex));
	ex.struct_size     = (uint32_t)sizeof(ex);
	ex.workers         = 1u;
	ex.workspace.data  = ws_ptr;
	ex.workspace.bytes = ws_bytes;

	return lynx_encode(plan, &in_v, &out_v, &ex);
}

static inline LynxResult lynx_go_stripe_digest(
	const LynxPlan  *plan,
	const lynx_ro_t *in_bufs,
	size_t           in_count,
	uint64_t         stripe_id,
	uint64_t         generation,
	lynx_hash_t     *out_hash,
	void            *ws_ptr,
	size_t           ws_bytes
) {
	lynx_in_t in_v;
	memset(&in_v, 0, sizeof(in_v));
	in_v.struct_size = (uint32_t)sizeof(in_v);
	in_v.space       = LYNX_EXACT_SLOTS;
	in_v.buffers     = in_bufs;
	in_v.count       = in_count;

	lynx_exec_t ex;
	memset(&ex, 0, sizeof(ex));
	ex.struct_size     = (uint32_t)sizeof(ex);
	ex.workers         = 1u;
	ex.workspace.data  = ws_ptr;
	ex.workspace.bytes = ws_bytes;

	return lynx_digest(plan, &in_v, stripe_id, generation, NULL, out_hash, &ex);
}

static inline LynxResult lynx_go_verify(
	const LynxPlan    *plan,
	const lynx_ro_t   *in_bufs,
	size_t             in_count,
	int                has_auth,
	uint64_t           stripe_id,
	uint64_t           generation,
	const lynx_hash_t *expected_digest,
	void              *ws_ptr,
	size_t             ws_bytes
) {
	lynx_in_t in_v;
	memset(&in_v, 0, sizeof(in_v));
	in_v.struct_size = (uint32_t)sizeof(in_v);
	in_v.space       = LYNX_EXACT_SLOTS;
	in_v.buffers     = in_bufs;
	in_v.count       = in_count;

	lynx_integrity_t auth;
	memset(&auth, 0, sizeof(auth));
	if (has_auth) {
		auth.struct_size     = (uint32_t)sizeof(auth);
		auth.scheme          = LYNX_STRIPE_SHA256;
		auth.stripe_id       = stripe_id;
		auth.generation      = generation;
		auth.expected_digest = *expected_digest;
	}

	lynx_exec_t ex;
	memset(&ex, 0, sizeof(ex));
	ex.struct_size     = (uint32_t)sizeof(ex);
	ex.workers         = 1u;
	ex.workspace.data  = ws_ptr;
	ex.workspace.bytes = ws_bytes;
	ex.auth            = has_auth ? &auth : NULL;

	return lynx_verify(plan, &in_v, &ex);
}

static inline LynxResult lynx_go_repair_from_slices(
	const LynxPlan       *plan,
	const lynx_io_plan_t *sched,
	const lynx_hash_t    *binding,
	const lynx_ro_t      *in_bufs,
	size_t                in_count,
	const lynx_rw_t      *out_bufs,
	size_t                out_count,
	void                 *ws_ptr,
	size_t                ws_bytes
) {
	lynx_in_t in_v;
	memset(&in_v, 0, sizeof(in_v));
	in_v.struct_size = (uint32_t)sizeof(in_v);
	in_v.space       = LYNX_SOURCE_SLOTS;
	in_v.buffers     = in_bufs;
	in_v.count       = in_count;
	in_v.binding     = binding;

	lynx_out_t out_v;
	memset(&out_v, 0, sizeof(out_v));
	out_v.struct_size = (uint32_t)sizeof(out_v);
	out_v.buffers     = out_bufs;
	out_v.count       = out_count;

	lynx_exec_t ex;
	memset(&ex, 0, sizeof(ex));
	ex.struct_size     = (uint32_t)sizeof(ex);
	ex.workers         = 1u;
	ex.workspace.data  = ws_ptr;
	ex.workspace.bytes = ws_bytes;

	return lynx_repair_from_slices(plan, sched, &in_v, &out_v, &ex);
}

static inline LynxResult lynx_go_repair_flat(
	const LynxPlan       *plan,
	const lynx_io_plan_t *sched,
	const lynx_hash_t    *binding,
	const uint8_t        *src_data,
	size_t                src_bytes,
	const lynx_piece_t   *in_pcs,
	size_t                in_pc_count,
	uint8_t              *dst_data,
	size_t                dst_bytes,
	const lynx_piece_t   *out_pcs,
	size_t                out_pc_count,
	void                 *ws_ptr,
	size_t                ws_bytes
) {
	return lynx_repair_flat(
		plan, sched, LYNX_SOURCE_SLOTS, binding,
		(const void *)src_data, src_bytes, in_pcs, in_pc_count,
		(void *)dst_data, dst_bytes, out_pcs, out_pc_count,
		ws_ptr, ws_bytes, 0u, 0u, NULL, 0u, NULL);
}

static inline LynxResult lynx_go_locate(
	const LynxPlan      *plan,
	LynxEcMode           mode,
	lynx_mask_t          erased,
	const lynx_ro_t     *in_bufs,
	size_t               in_count,
	int                  has_auth,
	uint64_t             stripe_id,
	uint64_t             generation,
	const lynx_hash_t   *expected_digest,
	lynx_error_report_t *out_report,
	void                *ws_ptr,
	size_t               ws_bytes
) {
	lynx_ec_t ec;
	memset(&ec, 0, sizeof(ec));
	ec.struct_size = (uint32_t)sizeof(ec);
	ec.mode        = mode;
	ec.erased      = erased;

	lynx_in_t in_v;
	memset(&in_v, 0, sizeof(in_v));
	in_v.struct_size = (uint32_t)sizeof(in_v);
	in_v.space       = LYNX_EXACT_SLOTS;
	in_v.buffers     = in_bufs;
	in_v.count       = in_count;

	lynx_integrity_t auth;
	memset(&auth, 0, sizeof(auth));
	if (has_auth) {
		auth.struct_size     = (uint32_t)sizeof(auth);
		auth.scheme          = LYNX_STRIPE_SHA256;
		auth.stripe_id       = stripe_id;
		auth.generation      = generation;
		auth.expected_digest = *expected_digest;
	}

	lynx_exec_t ex;
	memset(&ex, 0, sizeof(ex));
	ex.struct_size     = (uint32_t)sizeof(ex);
	ex.workers         = 1u;
	ex.workspace.data  = ws_ptr;
	ex.workspace.bytes = ws_bytes;
	ex.auth            = has_auth ? &auth : NULL;

	memset(out_report, 0, sizeof(*out_report));
	out_report->struct_size = (uint32_t)sizeof(*out_report);
	return lynx_locate(plan, &ec, &in_v, out_report, &ex);
}

static inline LynxResult lynx_go_correct(
	const LynxPlan      *plan,
	LynxEcMode           mode,
	lynx_mask_t          erased,
	const lynx_rw_t     *out_bufs,
	size_t               out_count,
	int                  has_auth,
	uint64_t             stripe_id,
	uint64_t             generation,
	const lynx_hash_t   *expected_digest,
	lynx_error_report_t *out_report,
	void                *ws_ptr,
	size_t               ws_bytes
) {
	lynx_ec_t ec;
	memset(&ec, 0, sizeof(ec));
	ec.struct_size = (uint32_t)sizeof(ec);
	ec.mode        = mode;
	ec.erased      = erased;

	lynx_out_t out_v;
	memset(&out_v, 0, sizeof(out_v));
	out_v.struct_size = (uint32_t)sizeof(out_v);
	out_v.buffers     = out_bufs;
	out_v.count       = out_count;

	lynx_integrity_t auth;
	memset(&auth, 0, sizeof(auth));
	if (has_auth) {
		auth.struct_size     = (uint32_t)sizeof(auth);
		auth.scheme          = LYNX_STRIPE_SHA256;
		auth.stripe_id       = stripe_id;
		auth.generation      = generation;
		auth.expected_digest = *expected_digest;
	}

	lynx_exec_t ex;
	memset(&ex, 0, sizeof(ex));
	ex.struct_size     = (uint32_t)sizeof(ex);
	ex.workers         = 1u;
	ex.workspace.data  = ws_ptr;
	ex.workspace.bytes = ws_bytes;
	ex.auth            = has_auth ? &auth : NULL;

	memset(out_report, 0, sizeof(*out_report));
	out_report->struct_size = (uint32_t)sizeof(*out_report);
	return lynx_correct(plan, &ec, &out_v, out_report, &ex);
}

static inline LynxResult lynx_go_build_repair_schedule(
	const LynxPlan              *plan,
	const lynx_repair_request_t *req,
	uint32_t                     sector_bytes,
	void                       **out_storage,
	lynx_io_plan_t             **out_sched
) {
	*out_storage = NULL;
	*out_sched   = NULL;

	lynx_io_limits_t lim;
	const lynx_io_limits_t *lim_ptr = NULL;
	if (sector_bytes > 0u) {
		memset(&lim, 0, sizeof(lim));
		lim.struct_size  = (uint32_t)sizeof(lim);
		lim.policy       = LYNX_IO_MIN_BYTES;
		lim.sector_bytes = sector_bytes;
		lim_ptr          = &lim;
	}

	lynx_build_t build;
	memset(&build, 0, sizeof(build));
	build.struct_size = (uint32_t)sizeof(build);
	build.mode        = LYNX_BOUND;
	LynxResult rc = lynx_plan_repair(plan, req, lim_ptr, &build);
	if (rc != LYNX_SUCCESS) return rc;

	void *scratch = NULL;
	if (build.scratch_bytes > 0u) {
		scratch = lynx_alloc_aligned(build.scratch_bytes);
		if (scratch == NULL) return LYNX_OUT_OF_MEMORY;
	}

	build.mode          = LYNX_MEASURE;
	build.scratch.data  = scratch;
	build.scratch.bytes = build.scratch_bytes;
	rc = lynx_plan_repair(plan, req, lim_ptr, &build);
	if (rc != LYNX_SUCCESS) {
		lynx_free_aligned(scratch);
		return rc;
	}

	void *storage = NULL;
	if (build.storage_bytes > 0u) {
		storage = lynx_alloc_aligned(build.storage_bytes);
		if (storage == NULL) {
			lynx_free_aligned(scratch);
			return LYNX_OUT_OF_MEMORY;
		}
	}

	build.mode          = LYNX_BUILD;
	build.storage.data  = storage;
	build.storage.bytes = build.storage_bytes;
	rc = lynx_plan_repair(plan, req, lim_ptr, &build);
	lynx_free_aligned(scratch);
	if (rc != LYNX_SUCCESS) {
		lynx_free_aligned(storage);
		return rc;
	}
	if (build.plan == NULL) {
		lynx_free_aligned(storage);
		return LYNX_INTERNAL_ERROR;
	}
	*out_storage = storage;
	*out_sched   = build.plan;
	return LYNX_SUCCESS;
}

static inline LynxResult lynx_go_plan_create_cfg(
	const lynx_config_t *cfg,
	LynxCpuIsa           isa,
	void               **out_arena,
	LynxPlan           **out_plan,
	lynx_info_t         *out_info
) {
	*out_arena = NULL;
	*out_plan  = NULL;
	memset(out_info, 0, sizeof(*out_info));
	out_info->struct_size = (uint32_t)sizeof(*out_info);
	LynxResult rc = lynx_describe(cfg, NULL, isa, out_info);
	if (rc != LYNX_SUCCESS) return rc;

	size_t bytes = (size_t)out_info->plan_bytes;
	void *arena = lynx_alloc_aligned(bytes);
	if (arena == NULL) return LYNX_OUT_OF_MEMORY;

	rc = lynx_plan_create(cfg, NULL, isa, arena, bytes, out_plan);
	if (rc != LYNX_SUCCESS || *out_plan == NULL) {
		lynx_free_aligned(arena);
		*out_plan = NULL;
		return rc != LYNX_SUCCESS ? rc : LYNX_INTERNAL_ERROR;
	}
	*out_arena = arena;
	return LYNX_SUCCESS;
}

static inline LynxResult lynx_go_plan_create_wire(
	const lynx_wire_descriptor_t *wire,
	LynxCpuIsa                    isa,
	void                        **out_arena,
	LynxPlan                    **out_plan,
	lynx_info_t                  *out_info,
	lynx_config_t                *out_cfg
) {
	*out_arena = NULL;
	*out_plan  = NULL;
	memset(out_cfg, 0, sizeof(*out_cfg));
	out_cfg->struct_size = (uint32_t)sizeof(*out_cfg);
	LynxResult rc = lynx_inspect_wire(wire, out_cfg);
	if (rc != LYNX_SUCCESS) return rc;

	memset(out_info, 0, sizeof(*out_info));
	out_info->struct_size = (uint32_t)sizeof(*out_info);
	rc = lynx_describe(NULL, wire, isa, out_info);
	if (rc != LYNX_SUCCESS) return rc;

	size_t bytes = (size_t)out_info->plan_bytes;
	void *arena = lynx_alloc_aligned(bytes);
	if (arena == NULL) return LYNX_OUT_OF_MEMORY;

	rc = lynx_plan_create(NULL, wire, isa, arena, bytes, out_plan);
	if (rc != LYNX_SUCCESS || *out_plan == NULL) {
		lynx_free_aligned(arena);
		*out_plan = NULL;
		return rc != LYNX_SUCCESS ? rc : LYNX_INTERNAL_ERROR;
	}
	*out_arena = arena;
	return LYNX_SUCCESS;
}
*/
import "C"

import (
	"errors"
	"fmt"
	"runtime"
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
)

// Capability bitmasks.
const (
	CapMDS        uint64 = C.LYNX_CAP_MDS
	CapMR         uint64 = C.LYNX_CAP_MR
	CapRange      uint64 = C.LYNX_CAP_RANGE
	CapDelta      uint64 = C.LYNX_CAP_DELTA
	CapSameOffset uint64 = C.LYNX_CAP_SAME_OFFSET
	CapBDD        uint64 = C.LYNX_CAP_BDD
	CapScrub      uint64 = C.LYNX_CAP_SCRUB
	CapAuthPMDS   uint64 = C.LYNX_CAP_AUTH_PMDS
)

// CodeFamily identifies the Lynx code family.
type CodeFamily uint32

const (
	FamilyAuto CodeFamily = 0
	FamilyClay CodeFamily = C.LYNX_CODE_CLAY
	FamilyWide CodeFamily = C.LYNX_CODE_WIDE
	FamilyLRC  CodeFamily = C.LYNX_CODE_LRC
)

// Profile identifies a Lynx codec profile.
type Profile uint32

const (
	ProfileAuto             Profile = C.LYNX_PROFILE_AUTO
	ProfileClayStandard     Profile = C.LYNX_PROFILE_CLAY_STANDARD
	ProfileClayShared16     Profile = C.LYNX_PROFILE_CLAY_SHARED16
	ProfileShared16R6       Profile = C.LYNX_PROFILE_SHARED16_R6
	ProfileFlat64R6         Profile = C.LYNX_PROFILE_FLAT64_R6
	ProfileTransposeFlatT16 Profile = C.LYNX_PROFILE_TRANSPOSE_FLAT_T16
	ProfileLRCMRSumrank     Profile = C.LYNX_LRC_MR_SUMRANK
	ProfileLRCCauchyOptDist Profile = C.LYNX_LRC_CAUCHY_OPT_DIST
)

// Layout identifies a subpacket storage layout.
type Layout uint32

const (
	LayoutAuto         Layout = C.LYNX_LAYOUT_AUTO
	LayoutLinear       Layout = C.LYNX_LAYOUT_LINEAR
	LayoutBalanced     Layout = C.LYNX_LAYOUT_BALANCED
	LayoutHotGroup     Layout = C.LYNX_LAYOUT_HOT_GROUP
	LayoutSectorAware  Layout = C.LYNX_LAYOUT_SECTOR_AWARE
	LayoutSharedRotate Layout = C.LYNX_LAYOUT_SHARED_ROTATE
)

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
	EcAuthMK          EcMode = C.LYNX_EC_AUTH_MK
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

// MaskFromNodes constructs a NodeMask with the listed node indices set.
func MaskFromNodes(nodes ...uint32) NodeMask {
	var m NodeMask
	for _, n := range nodes {
		if int(n) < MaxNodes {
			m[n>>6] |= 1 << (n & 63)
		}
	}
	return m
}

// Contains reports whether node is set in the mask.
func (m NodeMask) Contains(node uint32) bool {
	if int(node) >= MaxNodes {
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

func wireToC(w WireDescriptor) C.lynx_wire_descriptor_t {
	var out C.lynx_wire_descriptor_t
	for i := 0; i < WireDescriptorBytes; i++ {
		out.bytes[i] = C.uint8_t(w[i])
	}
	return out
}

func wireFromC(c C.lynx_wire_descriptor_t) WireDescriptor {
	var w WireDescriptor
	for i := 0; i < WireDescriptorBytes; i++ {
		w[i] = byte(c.bytes[i])
	}
	return w
}

// Config configures a Lynx codec plan.
type Config struct {
	Family          CodeFamily
	Profile         Profile
	Layout          Layout
	LayoutParameter uint32
	K               uint32
	R               uint32
	L               uint32
	ShardBytes      uint64
}

// ClayShared16Config returns Winner 1: Clay101 Shared16 (minimum-I/O MDS, alpha=16).
func ClayShared16Config(k, r uint32, shardBytes uint64) Config {
	return Config{
		Family:     FamilyClay,
		Profile:    ProfileClayShared16,
		Layout:     LayoutSharedRotate,
		K:          k,
		R:          r,
		ShardBytes: shardBytes,
	}
}

// Shared16R6Config returns additive r=6 Exact-MDS Shared16-r6 (all-node sub-K repair, alpha=16, k in [6,18]).
func Shared16R6Config(k uint32, shardBytes uint64) Config {
	return Config{
		Family:     FamilyClay,
		Profile:    ProfileShared16R6,
		Layout:     LayoutSharedRotate,
		K:          k,
		R:          6,
		ShardBytes: shardBytes,
	}
}

// Flat64R6Config returns additive r=6 Exact-MDS Flat64-r6 (compute-optimal alpha=6+4, k in [6,24]).
func Flat64R6Config(k uint32, shardBytes uint64) Config {
	return Config{
		Family:     FamilyClay,
		Profile:    ProfileFlat64R6,
		Layout:     LayoutLinear,
		K:          k,
		R:          6,
		ShardBytes: shardBytes,
	}
}

// TransposeFlatT16Config returns Winner 2: Cyc230 Flat-T16 (wide-stripe MDS, alpha=16).
func TransposeFlatT16Config(k, r uint32, shardBytes uint64) Config {
	return Config{
		Family:     FamilyWide,
		Profile:    ProfileTransposeFlatT16,
		Layout:     LayoutLinear,
		K:          k,
		R:          r,
		ShardBytes: shardBytes,
	}
}

// LRCMRSumrankConfig returns Winner 3: LRC300 MR-SumRank (maximally recoverable LRC).
func LRCMRSumrankConfig(k, l, r uint32, shardBytes uint64) Config {
	return Config{
		Family:     FamilyLRC,
		Profile:    ProfileLRCMRSumrank,
		Layout:     LayoutLinear,
		K:          k,
		R:          r,
		L:          l,
		ShardBytes: shardBytes,
	}
}

// LRCCauchyConfig returns Winner 4: LRC301 Cauchy (optimal-distance Cauchy LRC).
func LRCCauchyConfig(k, l, r uint32, shardBytes uint64) Config {
	return Config{
		Family:     FamilyLRC,
		Profile:    ProfileLRCCauchyOptDist,
		Layout:     LayoutLinear,
		K:          k,
		R:          r,
		L:          l,
		ShardBytes: shardBytes,
	}
}

func (c Config) toC() C.lynx_config_t {
	var out C.lynx_config_t
	out.struct_size = C.uint32_t(unsafe.Sizeof(out))
	out.family = C.LynxCode(c.Family)
	out.profile = C.LynxProfile(c.Profile)
	out.layout = C.LynxLayout(c.Layout)
	out.layout_parameter = C.uint32_t(c.LayoutParameter)
	out.k = C.uint32_t(c.K)
	out.r = C.uint32_t(c.R)
	out.l = C.uint32_t(c.L)
	out.shard_bytes = C.uint64_t(c.ShardBytes)
	return out
}

func configFromC(c C.lynx_config_t) Config {
	return Config{
		Family:          CodeFamily(c.family),
		Profile:         Profile(c.profile),
		Layout:          Layout(c.layout),
		LayoutParameter: uint32(c.layout_parameter),
		K:               uint32(c.k),
		R:               uint32(c.r),
		L:               uint32(c.l),
		ShardBytes:      uint64(c.shard_bytes),
	}
}

// PlanInfo holds resolved Lynx plan metadata and canonical wire descriptor.
type PlanInfo struct {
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
	Sources       []SourceSlot
	Outputs       []Range
	WireHash      Hash
	RecipeHash    Hash
	BindingHash   Hash
}

// StripeAuth carries full-stripe SHA-256 integrity binding (LYNX_STRIPE_SHA256).
type StripeAuth struct {
	StripeID       uint64
	Generation     uint64
	ExpectedDigest Hash
}

// ErrorReport holds the result of Locate or Correct.
type ErrorReport struct {
	Mode          EcMode
	Errors        uint32
	Erasures      uint32
	Rank          uint32
	Authenticated bool
	ErrorNodes    NodeMask
	ErasedNodes   NodeMask
}

// ABIVersion returns the compiled library ABI version (0x00010000).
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
	cInfo.struct_size = C.uint32_t(unsafe.Sizeof(cInfo))
	if err := checkRC("Describe", C.lynx_describe(&cCfg, nil, C.LynxCpuIsa(isa), &cInfo)); err != nil {
		return PlanInfo{}, err
	}
	return infoFromC(cInfo), nil
}

// InspectWire decodes a 64-byte wire descriptor into a Config.
func InspectWire(wire WireDescriptor) (Config, error) {
	cWire := wireToC(wire)
	var cCfg C.lynx_config_t
	cCfg.struct_size = C.uint32_t(unsafe.Sizeof(cCfg))
	if err := checkRC("InspectWire", C.lynx_inspect_wire(&cWire, &cCfg)); err != nil {
		return Config{}, err
	}
	return configFromC(cCfg), nil
}

// XORDiff computes diff[i] = oldData[i] ^ newData[i] using Lynx's multi-ISA XOR kernel.
func XORDiff(oldData, newData, diff []byte) error {
	if len(oldData) != len(newData) || len(oldData) != len(diff) {
		return &Error{Op: "XORDiff", Code: C.LYNX_INVALID_SIZE}
	}
	if len(oldData) == 0 {
		return nil
	}
	rc := C.lynx_go_xor_diff(
		(*C.uint8_t)(unsafe.Pointer(&oldData[0])),
		(*C.uint8_t)(unsafe.Pointer(&newData[0])),
		(*C.uint8_t)(unsafe.Pointer(&diff[0])),
		C.size_t(len(oldData)),
	)
	runtime.KeepAlive(oldData)
	runtime.KeepAlive(newData)
	runtime.KeepAlive(diff)
	return checkRC("XORDiff", rc)
}

type workspaceState struct {
	mu  sync.Mutex
	ptr unsafe.Pointer
	cap int
}

func (st *workspaceState) finalize() {
	st.mu.Lock()
	if st.ptr != nil {
		C.lynx_free_aligned(st.ptr)
		st.ptr = nil
		st.cap = 0
	}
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
	runtime.SetFinalizer(st, nil)
	st.mu.Unlock()
	runtime.KeepAlive(st)
	return nil
}

func (w *Workspace) ensureLocked(needed int) (unsafe.Pointer, int, error) {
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

type planState struct {
	mu              sync.RWMutex
	ptr             *C.LynxPlan
	arena           unsafe.Pointer
	activeSchedules int64
	k               int
	n               int
	shardBytes      int
}

func (st *planState) finalize() {
	st.mu.Lock()
	if st.ptr != nil {
		C.lynx_plan_destroy(st.ptr)
		st.ptr = nil
	}
	if st.arena != nil {
		C.lynx_free_aligned(st.arena)
		st.arena = nil
	}
	st.mu.Unlock()
}

// Plan is an immutable, placement-constructed Lynx codec plan.
// Safe for concurrent read-only operations across goroutines.
type Plan struct {
	state *planState
}

// NewPlan creates a Plan from cfg and isa.
func NewPlan(cfg Config, isa ISA) (*Plan, error) {
	cCfg := cfg.toC()
	var arena unsafe.Pointer
	var raw *C.LynxPlan
	var cInfo C.lynx_info_t
	rc := C.lynx_go_plan_create_cfg(&cCfg, C.LynxCpuIsa(isa), &arena, &raw, &cInfo)
	if err := checkRC("NewPlan", rc); err != nil {
		return nil, err
	}
	st := &planState{
		ptr:        raw,
		arena:      arena,
		k:          int(cfg.K),
		n:          int(cInfo.n),
		shardBytes: int(cfg.ShardBytes),
	}
	runtime.SetFinalizer(st, (*planState).finalize)
	return &Plan{state: st}, nil
}

// NewPlanFromWire reconstructs a Plan from a stored 64-byte WireDescriptor.
func NewPlanFromWire(wire WireDescriptor, isa ISA) (*Plan, error) {
	cWire := wireToC(wire)
	var arena unsafe.Pointer
	var raw *C.LynxPlan
	var cInfo C.lynx_info_t
	var cCfg C.lynx_config_t
	rc := C.lynx_go_plan_create_wire(&cWire, C.LynxCpuIsa(isa), &arena, &raw, &cInfo, &cCfg)
	if err := checkRC("NewPlanFromWire", rc); err != nil {
		return nil, err
	}
	st := &planState{
		ptr:        raw,
		arena:      arena,
		k:          int(cCfg.k),
		n:          int(cInfo.n),
		shardBytes: int(cCfg.shard_bytes),
	}
	runtime.SetFinalizer(st, (*planState).finalize)
	return &Plan{state: st}, nil
}

// Close destroys the Plan and frees its 64-byte aligned arena.
// Fails with LYNX_BAD_STATE if any child RepairSchedule is still open.
func (p *Plan) Close() error {
	if p == nil || p.state == nil {
		return nil
	}
	st := p.state
	st.mu.Lock()
	defer func() {
		st.mu.Unlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return nil
	}
	if st.activeSchedules > 0 {
		return &Error{Op: "Plan.Close", Code: C.LYNX_BAD_STATE}
	}
	C.lynx_plan_destroy(st.ptr)
	st.ptr = nil
	if st.arena != nil {
		C.lynx_free_aligned(st.arena)
		st.arena = nil
	}
	runtime.SetFinalizer(st, nil)
	return nil
}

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
	cInfo.struct_size = C.uint32_t(unsafe.Sizeof(cInfo))
	if err := checkRC("Plan.Info", C.lynx_plan_info(st.ptr, &cInfo)); err != nil {
		return PlanInfo{}, err
	}
	return infoFromC(cInfo), nil
}

func (st *planState) requireWorkspace(op C.LynxOperation, sched *C.lynx_io_plan_t, ec *C.lynx_ec_t, descriptors int, ws *Workspace) (unsafe.Pointer, int, func(), error) {
	var need C.lynx_need_t
	need.struct_size = C.uint32_t(unsafe.Sizeof(need))
	if err := checkRC("requirements", C.lynx_requirements(st.ptr, op, sched, ec, 1, C.size_t(descriptors), &need)); err != nil {
		return nil, 0, nil, err
	}
	reqBytes := int(need.workspace_bytes)
	if ws != nil && ws.state != nil {
		ws.state.mu.Lock()
		ptr, capBytes, err := ws.ensureLocked(reqBytes)
		if err != nil {
			ws.state.mu.Unlock()
			return nil, 0, nil, err
		}
		return ptr, capBytes, func() {
			ws.state.mu.Unlock()
			runtime.KeepAlive(ws.state)
		}, nil
	}
	if reqBytes == 0 {
		return nil, 0, func() {}, nil
	}
	tmp := C.lynx_alloc_aligned(C.size_t(reqBytes))
	if tmp == nil {
		return nil, 0, nil, &Error{Op: "workspace", Code: C.LYNX_OUT_OF_MEMORY}
	}
	return tmp, reqBytes, func() { C.lynx_free_aligned(tmp) }, nil
}

func allocRoTable(pinner *runtime.Pinner, slices [][]byte) (*C.lynx_ro_t, func(), error) {
	if len(slices) == 0 {
		return nil, func() {}, nil
	}
	raw := C.calloc(C.size_t(len(slices)), C.size_t(unsafe.Sizeof(C.lynx_ro_t{})))
	if raw == nil {
		return nil, nil, &Error{Op: "allocRoTable", Code: C.LYNX_OUT_OF_MEMORY}
	}
	tbl := unsafe.Slice((*C.lynx_ro_t)(raw), len(slices))
	for i, s := range slices {
		if len(s) > 0 {
			pinner.Pin(&s[0])
			tbl[i].data = unsafe.Pointer(&s[0])
			tbl[i].bytes = C.size_t(len(s))
		}
	}
	return (*C.lynx_ro_t)(raw), func() { C.free(raw) }, nil
}

func allocRwTable(pinner *runtime.Pinner, slices [][]byte) (*C.lynx_rw_t, func(), error) {
	if len(slices) == 0 {
		return nil, func() {}, nil
	}
	raw := C.calloc(C.size_t(len(slices)), C.size_t(unsafe.Sizeof(C.lynx_rw_t{})))
	if raw == nil {
		return nil, nil, &Error{Op: "allocRwTable", Code: C.LYNX_OUT_OF_MEMORY}
	}
	tbl := unsafe.Slice((*C.lynx_rw_t)(raw), len(slices))
	for i, s := range slices {
		if len(s) > 0 {
			pinner.Pin(&s[0])
			tbl[i].data = unsafe.Pointer(&s[0])
			tbl[i].bytes = C.size_t(len(s))
		}
	}
	return (*C.lynx_rw_t)(raw), func() { C.free(raw) }, nil
}

// Encode writes all N-K parity shards from K data shards. ws may be nil.
func (p *Plan) Encode(data, parity [][]byte, ws *Workspace) error {
	if p == nil || p.state == nil {
		return ErrClosed
	}
	st := p.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return ErrClosed
	}
	if len(data) != st.k || len(parity) != st.n-st.k {
		return &Error{Op: "Plan.Encode", Code: C.LYNX_INVALID_SIZE}
	}
	wsPtr, wsBytes, releaseWS, err := st.requireWorkspace(C.LYNX_OP_ENCODE, nil, nil, len(data)+len(parity), ws)
	if err != nil {
		return err
	}
	defer releaseWS()

	var pinner runtime.Pinner
	defer pinner.Unpin()
	inTbl, freeIn, err := allocRoTable(&pinner, data)
	if err != nil {
		return err
	}
	defer freeIn()
	outTbl, freeOut, err := allocRwTable(&pinner, parity)
	if err != nil {
		return err
	}
	defer freeOut()

	rc := C.lynx_go_encode(st.ptr, inTbl, C.size_t(len(data)), outTbl, C.size_t(len(parity)), wsPtr, C.size_t(wsBytes))
	runtime.KeepAlive(data)
	runtime.KeepAlive(parity)
	return checkRC("Plan.Encode", rc)
}

// StripeDigest computes the domain-separated "LYNX-STRIPE-V1\0" SHA-256 over the K data shards.
func (p *Plan) StripeDigest(data [][]byte, stripeID, generation uint64, ws *Workspace) (Hash, error) {
	if p == nil || p.state == nil {
		return Hash{}, ErrClosed
	}
	st := p.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return Hash{}, ErrClosed
	}
	if len(data) != st.k {
		return Hash{}, &Error{Op: "Plan.StripeDigest", Code: C.LYNX_INVALID_SIZE}
	}
	wsPtr, wsBytes, releaseWS, err := st.requireWorkspace(C.LYNX_OP_DIGEST, nil, nil, len(data), ws)
	if err != nil {
		return Hash{}, err
	}
	defer releaseWS()

	var pinner runtime.Pinner
	defer pinner.Unpin()
	inTbl, freeIn, err := allocRoTable(&pinner, data)
	if err != nil {
		return Hash{}, err
	}
	defer freeIn()

	var outHash C.lynx_hash_t
	rc := C.lynx_go_stripe_digest(st.ptr, inTbl, C.size_t(len(data)), C.uint64_t(stripeID), C.uint64_t(generation), &outHash, wsPtr, C.size_t(wsBytes))
	runtime.KeepAlive(data)
	if err := checkRC("Plan.StripeDigest", rc); err != nil {
		return Hash{}, err
	}
	return hashFromC(outHash), nil
}

// Verify checks all N stripe shards against parity equations and optional StripeAuth.
func (p *Plan) Verify(shards [][]byte, auth *StripeAuth, ws *Workspace) error {
	if p == nil || p.state == nil {
		return ErrClosed
	}
	st := p.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return ErrClosed
	}
	if len(shards) != st.n {
		return &Error{Op: "Plan.Verify", Code: C.LYNX_INVALID_SIZE}
	}
	wsPtr, wsBytes, releaseWS, err := st.requireWorkspace(C.LYNX_OP_VERIFY, nil, nil, len(shards), ws)
	if err != nil {
		return err
	}
	defer releaseWS()

	var pinner runtime.Pinner
	defer pinner.Unpin()
	inTbl, freeIn, err := allocRoTable(&pinner, shards)
	if err != nil {
		return err
	}
	defer freeIn()

	var hasAuth C.int
	var sID, gen C.uint64_t
	var cHash C.lynx_hash_t
	if auth != nil {
		hasAuth = 1
		sID = C.uint64_t(auth.StripeID)
		gen = C.uint64_t(auth.Generation)
		cHash = hashToC(auth.ExpectedDigest)
	}
	rc := C.lynx_go_verify(st.ptr, inTbl, C.size_t(len(shards)), hasAuth, sID, gen, &cHash, wsPtr, C.size_t(wsBytes))
	runtime.KeepAlive(shards)
	return checkRC("Plan.Verify", rc)
}

type repairScheduleState struct {
	mu     sync.RWMutex
	ptr    *C.lynx_io_plan_t
	arena  unsafe.Pointer
	parent *planState
}

func (st *repairScheduleState) finalize() {
	st.mu.Lock()
	if st.ptr != nil {
		C.lynx_io_plan_destroy(st.ptr)
		st.ptr = nil
	}
	if st.arena != nil {
		C.lynx_free_aligned(st.arena)
		st.arena = nil
	}
	parent := st.parent
	st.parent = nil
	if parent != nil {
		parent.mu.Lock()
		parent.activeSchedules--
		parent.mu.Unlock()
		runtime.KeepAlive(parent)
	}
	st.mu.Unlock()
}

// RepairSchedule is an immutable slice-planned repair schedule borrowing a Plan.
type RepairSchedule struct {
	state *repairScheduleState
}

// Close destroys the schedule and releases its borrow on the parent Plan.
// Linearizable across concurrent callers (strict lock DAG: schedule.mu -> plan.mu).
func (s *RepairSchedule) Close() error {
	if s == nil || s.state == nil {
		return nil
	}
	st := s.state
	st.mu.Lock()
	if st.ptr != nil {
		C.lynx_io_plan_destroy(st.ptr)
		st.ptr = nil
	}
	if st.arena != nil {
		C.lynx_free_aligned(st.arena)
		st.arena = nil
	}
	parent := st.parent
	st.parent = nil
	runtime.SetFinalizer(st, nil)
	if parent != nil {
		parent.mu.Lock()
		parent.activeSchedules--
		parent.mu.Unlock()
		runtime.KeepAlive(parent)
	}
	st.mu.Unlock()
	runtime.KeepAlive(st)
	return nil
}

// PlanRepair constructs an immutable repair schedule for wanted nodes given unavailable nodes.
func (p *Plan) PlanRepair(unavailable, wanted []uint32, mode RepairMode) (*RepairSchedule, error) {
	return p.PlanRepairSector(unavailable, wanted, mode, 0)
}

// PlanRepairSector constructs an immutable repair schedule with optional physical sectorBytes rounding (0 = exact).
func (p *Plan) PlanRepairSector(unavailable, wanted []uint32, mode RepairMode, sectorBytes uint32) (*RepairSchedule, error) {
	if p == nil || p.state == nil {
		return nil, ErrClosed
	}
	st := p.state
	st.mu.Lock()
	if st.ptr == nil {
		st.mu.Unlock()
		return nil, ErrClosed
	}
	planPtr := st.ptr
	st.activeSchedules++
	st.mu.Unlock()

	borrowHeld := true
	defer func() {
		if borrowHeld {
			st.mu.Lock()
			st.activeSchedules--
			st.mu.Unlock()
			runtime.KeepAlive(st)
		}
	}()

	var req C.lynx_repair_request_t
	req.struct_size = C.uint32_t(unsafe.Sizeof(req))
	req.method = C.LynxRepairMode(mode)
	req.objective = C.LYNX_MIN_BYTES
	req.unavailable = MaskFromNodes(unavailable...).toC()
	req.wanted = MaskFromNodes(wanted...).toC()
	req.trust = C.LYNX_TRUST_INPUTS
	req.route = C.LYNX_DIRECT

	var storage unsafe.Pointer
	var schedPtr *C.lynx_io_plan_t
	rc := C.lynx_go_build_repair_schedule(planPtr, &req, C.uint32_t(sectorBytes), &storage, &schedPtr)
	runtime.KeepAlive(st)
	if err := checkRC("Plan.PlanRepair", rc); err != nil {
		return nil, err
	}
	schedSt := &repairScheduleState{
		ptr:    schedPtr,
		arena:  storage,
		parent: st,
	}
	runtime.SetFinalizer(schedSt, (*repairScheduleState).finalize)
	borrowHeld = false
	return &RepairSchedule{state: schedSt}, nil
}

// IoInfo returns physical source slices, outputs, byte savings, and hashes.
func (s *RepairSchedule) IoInfo() (IoInfo, error) {
	if s == nil || s.state == nil {
		return IoInfo{}, ErrClosed
	}
	st := s.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return IoInfo{}, ErrClosed
	}
	var raw C.lynx_io_info_t
	raw.struct_size = C.uint32_t(unsafe.Sizeof(raw))
	if err := checkRC("RepairSchedule.IoInfo", C.lynx_io_plan_info(st.ptr, &raw)); err != nil {
		return IoInfo{}, err
	}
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
		Sources:       sources,
		Outputs:       outputs,
		WireHash:      hashFromC(raw.wire_hash),
		RecipeHash:    hashFromC(raw.recipe_hash),
		BindingHash:   hashFromC(raw.binding_hash),
	}, nil
}

// RepairFromSlices executes a slice-planned repair using exact helper byte slices.
func (p *Plan) RepairFromSlices(sched *RepairSchedule, sources, outputs [][]byte, ws *Workspace) error {
	if p == nil || p.state == nil || sched == nil || sched.state == nil {
		return ErrClosed
	}
	// Strict lock DAG: schedule.mu -> plan.mu -> ws.mu.
	sSt := sched.state
	sSt.mu.RLock()
	defer func() {
		sSt.mu.RUnlock()
		runtime.KeepAlive(sSt)
	}()
	if sSt.ptr == nil {
		return ErrClosed
	}
	pSt := p.state
	pSt.mu.RLock()
	defer func() {
		pSt.mu.RUnlock()
		runtime.KeepAlive(pSt)
	}()
	if pSt.ptr == nil {
		return ErrClosed
	}

	var rawInfo C.lynx_io_info_t
	rawInfo.struct_size = C.uint32_t(unsafe.Sizeof(rawInfo))
	if err := checkRC("Plan.RepairFromSlices", C.lynx_io_plan_info(sSt.ptr, &rawInfo)); err != nil {
		return err
	}
	if len(sources) != int(rawInfo.source_count) || len(outputs) != int(rawInfo.output_count) {
		return &Error{Op: "Plan.RepairFromSlices", Code: C.LYNX_INVALID_SIZE}
	}

	wsPtr, wsBytes, releaseWS, err := pSt.requireWorkspace(C.LYNX_OP_REPAIR, sSt.ptr, nil, len(sources)+len(outputs), ws)
	if err != nil {
		return err
	}
	defer releaseWS()

	var pinner runtime.Pinner
	defer pinner.Unpin()
	inTbl, freeIn, err := allocRoTable(&pinner, sources)
	if err != nil {
		return err
	}
	defer freeIn()
	outTbl, freeOut, err := allocRwTable(&pinner, outputs)
	if err != nil {
		return err
	}
	defer freeOut()

	binding := rawInfo.binding_hash
	rc := C.lynx_go_repair_from_slices(pSt.ptr, sSt.ptr, &binding, inTbl, C.size_t(len(sources)), outTbl, C.size_t(len(outputs)), wsPtr, C.size_t(wsBytes))
	runtime.KeepAlive(sources)
	runtime.KeepAlive(outputs)
	return checkRC("Plan.RepairFromSlices", rc)
}

// RepairShards slices only the helper ranges required by sched from allShards and repairs into outputs.
func (p *Plan) RepairShards(sched *RepairSchedule, allShards, outputs [][]byte, ws *Workspace) error {
	if p == nil || p.state == nil {
		return ErrClosed
	}
	info, err := sched.IoInfo()
	if err != nil {
		return err
	}
	tot := p.TotalShards()
	sbInt := p.ShardBytes()
	if tot == 0 || sbInt == 0 {
		return ErrClosed
	}
	if len(allShards) != tot {
		return &Error{Op: "Plan.RepairShards", Code: C.LYNX_INVALID_SIZE}
	}
	sb := uint64(sbInt)
	slices := make([][]byte, len(info.Sources))
	for i, src := range info.Sources {
		if int(src.Node) >= len(allShards) {
			return &Error{Op: "Plan.RepairShards", Code: C.LYNX_INVALID_ARGUMENT}
		}
		shard := allShards[src.Node]
		if uint64(len(shard)) != sb {
			return &Error{Op: "Plan.RepairShards", Code: C.LYNX_INVALID_SIZE}
		}
		end := src.Off + src.Len
		if end < src.Off || src.Off > sb {
			return &Error{Op: "Plan.RepairShards", Code: C.LYNX_BAD_SLICE}
		}
		if end <= sb {
			slices[i] = shard[src.Off:end]
		} else {
			// Zero-pad exclusively beyond plan.ShardBytes() on sector-rounded tail reads!
			pad := make([]byte, src.Len)
			copy(pad, shard[src.Off:sb])
			slices[i] = pad
		}
	}
	return p.RepairFromSlices(sched, slices, outputs, ws)
}

// RepairFlat executes flat single-buffer cgo-native repair via lynx_repair_flat.
func (p *Plan) RepairFlat(sched *RepairSchedule, srcData []byte, inPieces []Piece, dstData []byte, outPieces []Piece, ws *Workspace) error {
	if p == nil || p.state == nil || sched == nil || sched.state == nil {
		return ErrClosed
	}
	sSt := sched.state
	sSt.mu.RLock()
	defer func() {
		sSt.mu.RUnlock()
		runtime.KeepAlive(sSt)
	}()
	if sSt.ptr == nil {
		return ErrClosed
	}
	pSt := p.state
	pSt.mu.RLock()
	defer func() {
		pSt.mu.RUnlock()
		runtime.KeepAlive(pSt)
	}()
	if pSt.ptr == nil {
		return ErrClosed
	}

	var rawInfo C.lynx_io_info_t
	rawInfo.struct_size = C.uint32_t(unsafe.Sizeof(rawInfo))
	if err := checkRC("Plan.RepairFlat", C.lynx_io_plan_info(sSt.ptr, &rawInfo)); err != nil {
		return err
	}
	wsPtr, wsBytes, releaseWS, err := pSt.requireWorkspace(C.LYNX_OP_REPAIR, sSt.ptr, nil, 2+len(inPieces)+len(outPieces), ws)
	if err != nil {
		return err
	}
	defer releaseWS()

	cIn := make([]C.lynx_piece_t, len(inPieces))
	for i, pc := range inPieces {
		cIn[i] = C.lynx_piece_t{
			slot:       C.uint32_t(pc.Slot),
			buffer:     C.uint32_t(pc.Buffer),
			slot_off:   C.uint64_t(pc.SlotOff),
			buffer_off: C.uint64_t(pc.BufferOff),
			len:        C.uint64_t(pc.Len),
		}
	}
	cOut := make([]C.lynx_piece_t, len(outPieces))
	for i, pc := range outPieces {
		cOut[i] = C.lynx_piece_t{
			slot:       C.uint32_t(pc.Slot),
			buffer:     C.uint32_t(pc.Buffer),
			slot_off:   C.uint64_t(pc.SlotOff),
			buffer_off: C.uint64_t(pc.BufferOff),
			len:        C.uint64_t(pc.Len),
		}
	}

	var srcPtr, dstPtr *C.uint8_t
	if len(srcData) > 0 {
		srcPtr = (*C.uint8_t)(unsafe.Pointer(&srcData[0]))
	}
	if len(dstData) > 0 {
		dstPtr = (*C.uint8_t)(unsafe.Pointer(&dstData[0]))
	}
	var inPcPtr, outPcPtr *C.lynx_piece_t
	if len(cIn) > 0 {
		inPcPtr = &cIn[0]
	}
	if len(cOut) > 0 {
		outPcPtr = &cOut[0]
	}
	binding := rawInfo.binding_hash
	rc := C.lynx_go_repair_flat(
		pSt.ptr, sSt.ptr, &binding,
		srcPtr, C.size_t(len(srcData)), inPcPtr, C.size_t(len(cIn)),
		dstPtr, C.size_t(len(dstData)), outPcPtr, C.size_t(len(cOut)),
		wsPtr, C.size_t(wsBytes),
	)
	runtime.KeepAlive(srcData)
	runtime.KeepAlive(dstData)
	runtime.KeepAlive(cIn)
	runtime.KeepAlive(cOut)
	return checkRC("Plan.RepairFlat", rc)
}

// Locate performs read-only silent-corruption location across all N shards.
func (p *Plan) Locate(mode EcMode, erased NodeMask, shards [][]byte, auth *StripeAuth, ws *Workspace) (ErrorReport, error) {
	if p == nil || p.state == nil {
		return ErrorReport{}, ErrClosed
	}
	st := p.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return ErrorReport{}, ErrClosed
	}
	if len(shards) != st.n {
		return ErrorReport{}, &Error{Op: "Plan.Locate", Code: C.LYNX_INVALID_SIZE}
	}
	var cEc C.lynx_ec_t
	cEc.struct_size = C.uint32_t(unsafe.Sizeof(cEc))
	cEc.mode = C.LynxEcMode(mode)
	cEc.erased = erased.toC()

	wsPtr, wsBytes, releaseWS, err := st.requireWorkspace(C.LYNX_OP_LOCATE, nil, &cEc, len(shards), ws)
	if err != nil {
		return ErrorReport{}, err
	}
	defer releaseWS()

	var pinner runtime.Pinner
	defer pinner.Unpin()
	inTbl, freeIn, err := allocRoTable(&pinner, shards)
	if err != nil {
		return ErrorReport{}, err
	}
	defer freeIn()

	var hasAuth C.int
	var sID, gen C.uint64_t
	var cHash C.lynx_hash_t
	if auth != nil {
		hasAuth = 1
		sID = C.uint64_t(auth.StripeID)
		gen = C.uint64_t(auth.Generation)
		cHash = hashToC(auth.ExpectedDigest)
	}
	var rep C.lynx_error_report_t
	rc := C.lynx_go_locate(st.ptr, C.LynxEcMode(mode), erased.toC(), inTbl, C.size_t(len(shards)), hasAuth, sID, gen, &cHash, &rep, wsPtr, C.size_t(wsBytes))
	runtime.KeepAlive(shards)
	if err := checkRC("Plan.Locate", rc); err != nil {
		return ErrorReport{}, err
	}
	return ErrorReport{
		Mode:          EcMode(rep.mode),
		Errors:        uint32(rep.errors),
		Erasures:      uint32(rep.erasures),
		Rank:          uint32(rep.rank),
		Authenticated: rep.authenticated != 0,
		ErrorNodes:    maskFromC(rep.error_nodes),
		ErasedNodes:   maskFromC(rep.erased_nodes),
	}, nil
}

// Correct performs transactional in-place silent-corruption and erasure healing.
func (p *Plan) Correct(mode EcMode, erased NodeMask, shards [][]byte, auth *StripeAuth, ws *Workspace) (ErrorReport, error) {
	if p == nil || p.state == nil {
		return ErrorReport{}, ErrClosed
	}
	st := p.state
	st.mu.RLock()
	defer func() {
		st.mu.RUnlock()
		runtime.KeepAlive(st)
	}()
	if st.ptr == nil {
		return ErrorReport{}, ErrClosed
	}
	if len(shards) != st.n {
		return ErrorReport{}, &Error{Op: "Plan.Correct", Code: C.LYNX_INVALID_SIZE}
	}
	var cEc C.lynx_ec_t
	cEc.struct_size = C.uint32_t(unsafe.Sizeof(cEc))
	cEc.mode = C.LynxEcMode(mode)
	cEc.erased = erased.toC()

	wsPtr, wsBytes, releaseWS, err := st.requireWorkspace(C.LYNX_OP_CORRECT, nil, &cEc, len(shards), ws)
	if err != nil {
		return ErrorReport{}, err
	}
	defer releaseWS()

	var pinner runtime.Pinner
	defer pinner.Unpin()
	outTbl, freeOut, err := allocRwTable(&pinner, shards)
	if err != nil {
		return ErrorReport{}, err
	}
	defer freeOut()

	var hasAuth C.int
	var sID, gen C.uint64_t
	var cHash C.lynx_hash_t
	if auth != nil {
		hasAuth = 1
		sID = C.uint64_t(auth.StripeID)
		gen = C.uint64_t(auth.Generation)
		cHash = hashToC(auth.ExpectedDigest)
	}
	var rep C.lynx_error_report_t
	rc := C.lynx_go_correct(st.ptr, C.LynxEcMode(mode), erased.toC(), outTbl, C.size_t(len(shards)), hasAuth, sID, gen, &cHash, &rep, wsPtr, C.size_t(wsBytes))
	runtime.KeepAlive(shards)
	if err := checkRC("Plan.Correct", rc); err != nil {
		return ErrorReport{}, err
	}
	return ErrorReport{
		Mode:          EcMode(rep.mode),
		Errors:        uint32(rep.errors),
		Erasures:      uint32(rep.erasures),
		Rank:          uint32(rep.rank),
		Authenticated: rep.authenticated != 0,
		ErrorNodes:    maskFromC(rep.error_nodes),
		ErasedNodes:   maskFromC(rep.erased_nodes),
	}, nil
}
