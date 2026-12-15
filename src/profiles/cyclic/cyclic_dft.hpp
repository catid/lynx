// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Lynx Profiles 201 (LYNX_PROFILE_CYCLIC_DFT_G3, g=3, alpha=225) and
//               202 (LYNX_PROFILE_CYCLIC_DFT_G4, g=4, alpha=3375):
// Coset-separated odd-Abelian grouped cyclic-shift MDS codes over GF(2^8)
// (0x11D, gamma_8 = 0x02, omega_15 = 0x98).
//
// Baseline-TU pure scalar C++20 reference engine (zero SIMD, zero heap,
// zero .init_array, zero exceptions/RTTI).

#ifndef LYNX_PROFILES_CYCLIC_CYCLIC_DFT_HPP
#define LYNX_PROFILES_CYCLIC_CYCLIC_DFT_HPP

#include <stddef.h>
#include <stdint.h>

#include "lynx/lynx.h"
#include "cyclic_gf.hpp"

namespace lynx {
namespace cyclic {

static constexpr uint32_t kDftM            = 15u;
static constexpr uint32_t kDftMaxGroups    = 4u;
static constexpr uint32_t kDftMaxGroupSize = 30u;
static constexpr uint32_t kDftAlphaG3      = 225u;
static constexpr uint32_t kDftAlphaG4      = 3375u;
static constexpr uint32_t kDftMaxAlpha     = kDftAlphaG4;

struct DftExtent {
    uint16_t start_phys; // inclusive physical subpacket index
    uint16_t count;      // number of contiguous physical subpackets
};

// Per-helper read slice indexing into caller's flat `DftExtent` array:
// extents are stored in `extents_buf[extent_offset .. extent_offset + extent_count)`.
struct DftHelperReadPlan {
    uint32_t node;
    uint32_t subpacket_count;
    uint32_t extent_offset;
    uint32_t extent_count;
};

// Compact caller-owned plan (<= 4096 B, fits comfortably inside frozen 8192 B LynxPlan).
// Layout permutation tables for LYNX_LAYOUT_GRAY_BUCKET live in shared .rodata.
struct DftPlan {
    uint32_t profile;    // LYNX_PROFILE_CYCLIC_DFT_G3 (201) or LYNX_PROFILE_CYCLIC_DFT_G4 (202)
    uint32_t layout;     // Resolved LYNX_LAYOUT_LINEAR (1) or LYNX_LAYOUT_GRAY_BUCKET (5)
    uint32_t g;          // 3 or 4
    uint32_t dims;       // g - 1 (2 or 3)
    uint32_t alpha;      // 225 or 3375
    uint32_t k;
    uint32_t r;
    uint32_t n;
    bool     has_witness; // true iff r >= 16 (LYNX_CAP_WITNESS)

    uint32_t group_start[kDftMaxGroups];
    uint32_t group_size[kDftMaxGroups];
    uint8_t  node_group[kMaxNodes];
    uint8_t  node_local[kMaxNodes];
    uint8_t  beta[kMaxNodes];
    uint8_t  beta_pow15[kMaxNodes];

    // Scalar Vandermonde inverse V_P^{-1} (r x r row-major, r <= 30).
    uint8_t  vp_inv[kDftMaxGroupSize * kDftMaxGroupSize];
};

static_assert(sizeof(DftPlan) <= 4096u,
              "DftPlan must fit well inside frozen 8192 B LynxPlan");

// Validate Lynx wire geometry for profiles 201 / 202.
// Accepts LYNX_LAYOUT_AUTO (resolves to GRAY_BUCKET), LINEAR, and GRAY_BUCKET.
// Returns LYNX_UNSUPPORTED (bad profile/layout), LYNX_INVALID_GEOMETRY (bad k/r/l/groups),
// or LYNX_INVALID_SIZE (bad nonzero shard_bytes).
LynxResult dft_validate_config(LynxProfile profile,
                               uint32_t k,
                               uint32_t r,
                               uint32_t l,
                               LynxLayout layout,
                               uint64_t shard_bytes) noexcept;

// Initialize caller-owned DftPlan (zero heap; LYNX_LAYOUT_AUTO resolves to GRAY_BUCKET).
LynxResult dft_plan_init(DftPlan* plan,
                         LynxProfile profile,
                         uint32_t k,
                         uint32_t r,
                         LynxLayout layout) noexcept;

// Logical <-> physical subpacket index mapping for `plan.layout` and `group`.
uint16_t dft_phys_of_logical(const DftPlan& plan, uint32_t group, uint32_t logical_w) noexcept;
uint16_t dft_logical_of_phys(const DftPlan& plan, uint32_t group, uint32_t phys_p) noexcept;

// O(1) Gray-bucket physical run extents for foreign helper group `helper_grp` repairing `target_grp`
// (returns 1 or 2 runs; `start_out`/`count_out` receive inclusive physical subpacket starts/counts).
uint32_t dft_gray_foreign_runs(uint32_t dims,
                               uint32_t helper_grp,
                               uint32_t target_grp,
                               uint32_t start_out[2],
                               uint32_t count_out[2]) noexcept;

// Required scratch bytes for dft_decode_erasures() / dft_decode_bdd().
size_t dft_scratch_bytes(const DftPlan& plan) noexcept;

// Upper bound on total DftExtent entries needed by dft_plan_single_repair() for any target.
size_t dft_single_repair_max_extents(const DftPlan& plan) noexcept;

// Exact 20-mul / 79-XOR Good-Thomas 3x5 PFA-15 1D forward and inverse transforms.
void dft_pfa15_fwd(const uint8_t in[15], uint8_t out[15]) noexcept;
void dft_pfa15_inv(const uint8_t in[15], uint8_t out[15]) noexcept;

// (g-1)-D forward / inverse DFT over (Z/15Z)^(g-1) (dims must be 2 or 3).
void dft_nd_fwd(uint32_t dims, const uint8_t* in, uint8_t* out) noexcept;
void dft_nd_inv(uint32_t dims, const uint8_t* in, uint8_t* out) noexcept;

// Zero-DFT systematic encode.
// `data_shards[0..k-1]` and `parity_shards[0..r-1]` each point to
// `plan.alpha * subpacket_bytes` bytes laid out in `plan.layout`.
LynxResult dft_encode(const DftPlan& plan,
                      const uint8_t* const* data_shards,
                      uint8_t* const* parity_shards,
                      size_t subpacket_bytes) noexcept;

// Direct-shift verification across all R check rows and all alpha planes.
LynxResult dft_verify(const DftPlan& plan,
                      const uint8_t* const* shards,
                      size_t subpacket_bytes) noexcept;

// Compute exact physical read plan & contiguous extent list for single-node repair.
// `helper_plans` must have capacity >= plan.n - 1 (filled in ascending node order).
// `extents_buf` must be non-null (`extents_buf == nullptr && extents_cap == 0`
// returns LYNX_INVALID_ARGUMENT) and hold at least `extents_cap` entries; returns
// LYNX_STORAGE_TOO_SMALL without mutating any output if `extents_cap` is insufficient.
// Works identically for LYNX_LAYOUT_GRAY_BUCKET (<= 1 extent/helper on G3, <= 2 on G4)
// and LYNX_LAYOUT_LINEAR (<= 15 extents/foreign helper on G3, <= 225 on G4).
LynxResult dft_plan_single_repair(const DftPlan& plan,
                                  uint32_t target,
                                  DftHelperReadPlan* helper_plans,
                                  DftExtent* extents_buf,
                                  size_t extents_cap,
                                  uint32_t* out_helper_count,
                                  size_t* out_extent_count,
                                  uint64_t* out_total_subpackets,
                                  uint32_t* out_max_extents_per_helper) noexcept;

// Fast sub-K group-local single-node repair taking per-helper physical subpacket
// pointer tables: `helper_subpkts[node][phys_slot]` may be nullptr for every
// unread physical subpacket (strict unread-region poisoning enforcement!).
// `helper_subpkts[target]` is ignored (may be nullptr).
// If `verify_row15_witness` is true (requires plan.has_witness, i.e. r >= 16),
// checks Row 15 on the target's already-read hyperplane using ZERO extra bytes
// and returns LYNX_INTEGRITY_FAILURE (with ZERO mutation of target_out!) if
// any helper corrupted the witness check.
LynxResult dft_repair_single_subpackets(const DftPlan& plan,
                                        uint32_t target,
                                        const uint8_t* const* const* helper_subpkts,
                                        uint8_t* target_out,
                                        size_t subpacket_bytes,
                                        bool verify_row15_witness,
                                        uint64_t* out_subpackets_read) noexcept;

// Convenience wrapper over contiguous shard buffers `shards[0..n-1]`.
// `target_out` may alias `shards[target]` (which is unread), but must not overlap
// any surviving helper shard `shards[j]` (j != target).
LynxResult dft_repair_single(const DftPlan& plan,
                             uint32_t target,
                             const uint8_t* const* shards,
                             uint8_t* target_out,
                             size_t subpacket_bytes,
                             bool verify_row15_witness,
                             uint64_t* out_subpackets_read) noexcept;

// Mutually exclusive Row-0 + Row-15 zero-shift range repair / coset exclusion
// (requires plan.has_witness, i.e. r >= 16). Eliminates ALL nodes sharing the
// same beta^15 coset as `excluded_node` (must have beta^15 != beta[target]^15).
// On G4 (64+16) with any size-15 excluded coset, reads exactly 64 helpers on
// logical subpacket `logical_w` (0 shifts, 1 subpacket per active helper!).
// `helper_subpkts_at_w[j]` may be nullptr for target and every eliminated node.
LynxResult dft_range_repair_row0_15(const DftPlan& plan,
                                    uint32_t target,
                                    uint32_t excluded_node,
                                    uint32_t logical_w,
                                    const uint8_t* const* helper_subpkts_at_w,
                                    uint8_t* out_subpkt,
                                    size_t subpacket_bytes,
                                    uint32_t* out_helpers_used) noexcept;

// Spectral multi-disk MDS erasure decode (|E| <= R) using 20-mul PFA-15.
// `shards[0..n-1]` holds surviving shards (read-only) and writable output
// buffers for erased indices in `erasure_pos[0..erasure_count-1]`.
// Verifies remaining check rows across all lanes BEFORE mutating any output
// buffer (zero caller-buffer mutation on error).
LynxResult dft_decode_erasures(const DftPlan& plan,
                               uint8_t* const* shards,
                               const uint32_t* erasure_pos,
                               uint32_t erasure_count,
                               size_t subpacket_bytes,
                               void* scratch,
                               size_t scratch_bytes) noexcept;

// Spectral GRS Bounded-Distance Decoding (2*e + s <= R) with node-support union,
// full direct-shift Verify-Then-Commit, and ZERO caller-buffer mutation on error.
// `out_err_pos` (when non-null) must hold at least `floor((plan.r - erasure_count) / 2)`
// entries. `out_err_count` and `out_err_pos` are not modified on error.
// Note: when wiring into public authenticated `lynx_correct()` (A4), attach a
// pre-commit cryptographic digest verification hook prior to committing shards.
LynxResult dft_decode_bdd(const DftPlan& plan,
                          uint8_t* const* shards,
                          const uint32_t* erasure_pos,
                          uint32_t erasure_count,
                          size_t subpacket_bytes,
                          void* scratch,
                          size_t scratch_bytes,
                          uint32_t* out_err_pos,
                          uint32_t* out_err_count) noexcept;

} // namespace cyclic
} // namespace lynx

#endif // LYNX_PROFILES_CYCLIC_CYCLIC_DFT_HPP
