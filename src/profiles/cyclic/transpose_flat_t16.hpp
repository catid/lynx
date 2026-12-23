// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Lynx Profile 230 (LYNX_PROFILE_TRANSPOSE_FLAT_T16):
// Flat transposed-parity MDS array code (K=64, R=16, N=80, alpha=16,
// symbol_bytes=16) over E_16 = GF(2^8)[z]/(z^16 + z^3 + z + 0x06), gamma = 1+z,
// V X + gamma (U X)^T = 0, matching the Lean-verified theorems in
// proofs/transposed_parity_mds/.
//
// Node indexing convention (external Lynx API):
//   - External Data   0..63  <-> Internal algebraic columns 16..79 (grp = d % 16)
//   - External Parity 64..79 <-> Internal algebraic columns  0..15 (grp = p)
//
// Baseline-TU pure scalar C++20 reference engine (zero SIMD, zero heap,
// zero .init_array, zero exceptions/RTTI).

#ifndef LYNX_PROFILES_CYCLIC_TRANSPOSE_FLAT_T16_HPP
#define LYNX_PROFILES_CYCLIC_TRANSPOSE_FLAT_T16_HPP

#include <stddef.h>
#include <stdint.h>

#include "lynx/lynx.h"
#include "cyclic_gf.hpp"

namespace lynx {
namespace cyclic {

static constexpr uint32_t kT16K           = 64u;
static constexpr uint32_t kT16R           = 16u;
static constexpr uint32_t kT16N           = 80u;
static constexpr uint32_t kT16Alpha       = 16u;
static constexpr uint32_t kT16SymbolBytes = 16u;

// Compact caller-owned plan (<= 4096 B, fits comfortably inside frozen 8192 B lynx_plan_t).
struct FlatT16Plan {
    // V[p][alg_col] (16 x 80 over GF(2^8)): V[:, 0..15] = I_16, V[:, 16..79] = unit-col-sum Cauchy.
    uint8_t V[kT16R][kT16N];

    // Precomputed E_16 constants:
    E16 gamma;           // 1 + z
    E16 gamma_inv;       // (1 + z)^{-1}
    E16 inv_one_plus_g2; // (1 + gamma^2)^{-1} = z^{-2}

    // Precomputed (V[g][alg] + gamma)^{-1} for all 80 algebraic columns (single-node repair).
    E16 single_diag_inv[kT16N];

    // Precomputed gamma-power basis [1, gamma, ..., gamma^16], inverse change-of-basis
    // matrix `gp_inv[16][16]` (z-basis -> gamma-basis), and minimal polynomial coeffs `c_min[16]`.
    E16     gamma_pows[17];
    uint8_t gp_inv[16][16];
    uint8_t c_min[16];
};

static_assert(sizeof(FlatT16Plan) <= 4096u,
              "FlatT16Plan must fit well inside frozen 8192 B lynx_plan_t");

// External Lynx node index <-> internal algebraic column index.
static inline uint32_t t16_ext_to_alg(uint32_t ext_node) noexcept {
    return (ext_node < kT16K) ? (kT16R + ext_node) : (ext_node - kT16K);
}

static inline uint32_t t16_alg_to_ext(uint32_t alg_col) noexcept {
    return (alg_col < kT16R) ? (kT16K + alg_col) : (alg_col - kT16R);
}

constexpr uint32_t kT16MaxDistinctRepair = 12u;

/* Multi-Stripe Phase Rotation (lynx_flat_t16_logical_to_physical_slot in lynx.h):
 *   Bank a = 0 (parities 64..79), Bank a = 1..4 (data 0..15, 16..31, 32..47, 48..63):
 *     +--------+-----------------------------------------------+
 *     | Bank a | Physical Disk (a, b) -> Logical Group g(s)    |
 *     +--------+-----------------------------------------------+
 *     | a = 0  | Parity p = 64 + b    -> g = b                 |
 *     | a = 1  | Data   d =  0 + b    -> g = b ^ (1 * s)       |
 *     | a = 2  | Data   d = 16 + b    -> g = b ^ (2 * s)       |
 *     | a = 3  | Data   d = 32 + b    -> g = b ^ (3 * s)       |
 *     | a = 4  | Data   d = 48 + b    -> g = b ^ (4 * s)       |
 *     +--------+-----------------------------------------------+
 *   Over GF(16) (x^4 + x + 1 = 0x13) for stripe phase s in 0..15:
 *   - Same-bank pairs (600 pairs) satisfy (a ^ a)*s = b1 ^ b2 != 0 -> 0 collisions (16.750 S).
 *   - Cross-bank pairs (2,560 pairs) satisfy (a1 ^ a2)*s = b1 ^ b2 -> unique s in 0..15,
 *     bounding any W-stripe horizon to <= ceil(W/16) collisions (16-stripe cycle mean = 19.4921875 S)
 *     with zero wire-descriptor or single-stripe parity modification. */
static inline uint32_t t16_ext_group(uint32_t ext_node) noexcept {
    return t16_ext_to_alg(ext_node) % kT16Alpha;
}

// Validate Lynx wire geometry for profile 230 (LYNX_PROFILE_TRANSPOSE_FLAT_T16).
// Accepts LYNX_LAYOUT_AUTO (resolves to LINEAR) and LYNX_LAYOUT_LINEAR.
// Returns LYNX_UNSUPPORTED (bad profile/layout), LYNX_INVALID_GEOMETRY (bad k/r/l),
// or LYNX_INVALID_SIZE (bad nonzero shard_bytes).
LynxResult t16_validate_config(lynx_profile_t profile,
                               uint32_t k,
                               uint32_t r,
                               uint32_t l,
                               LynxLayout layout,
                               uint64_t shard_bytes) noexcept;

// Initialize caller-owned FlatT16Plan (zero heap).
LynxResult t16_plan_init(FlatT16Plan* plan) noexcept;

// Required scratch bytes for t16_decode_erasures() and t16_repair_two_same_group_planes().
size_t t16_scratch_bytes() noexcept;

// Closed-form systematic encode.
// `data_shards[0..63]` and `parity_shards[0..15]` each hold `16 * subpacket_bytes` bytes
// where `subpacket_bytes >= 16 && subpacket_bytes % 16 == 0` (each plane packs
// `subpacket_bytes / 16` independent E_16 symbols).
LynxResult t16_encode(const FlatT16Plan& plan,
                      const uint8_t* const* data_shards,
                      uint8_t* const* parity_shards,
                      size_t subpacket_bytes) noexcept;

// Full parity-check verification: V X + gamma (U X)^T == 0 across all 16x16 checks.
// `shards[0..79]` in external Lynx order (0..63 data, 64..79 parity).
LynxResult t16_verify(const FlatT16Plan& plan,
                      const uint8_t* const* shards,
                      size_t subpacket_bytes) noexcept;

// Exact flat single-node repair (8.6875S = 139/16 planes, 1 extent/helper across 80/80 nodes).
// `helper_planes[ext_node][plane]` may be nullptr for EVERY unread plane
// (strict unread-region poisoning enforcement: 1,125 unread planes per repair!).
LynxResult t16_repair_single_planes(const FlatT16Plan& plan,
                                    uint32_t target_ext,
                                    const uint8_t* const helper_planes[kT16N][kT16Alpha],
                                    uint8_t* target_out,
                                    size_t subpacket_bytes,
                                    uint32_t* out_planes_read) noexcept;

// Convenience wrapper over contiguous shards `shards[0..79]` (external order).
// `target_out` may alias `shards[target_ext]` (which is unread), but must not overlap
// any surviving helper shard `shards[j]` (j != target_ext).
LynxResult t16_repair_single(const FlatT16Plan& plan,
                             uint32_t target_ext,
                             const uint8_t* const* shards,
                             uint8_t* target_out,
                             size_t subpacket_bytes,
                             uint32_t* out_planes_read) noexcept;

// Exact cross-group 2-node repair (16.750S = 268/16 planes across all 3,000 cross-group pairs).
// Requires t16_ext_group(target1_ext) != t16_ext_group(target2_ext).
// `helper_planes[ext_node][plane]` may be nullptr for every unread plane (980 unread planes!).
LynxResult t16_repair_two_cross_group_planes(const FlatT16Plan& plan,
                                             uint32_t target1_ext,
                                             uint32_t target2_ext,
                                             const uint8_t* const helper_planes[kT16N][kT16Alpha],
                                             uint8_t* target1_out,
                                             uint8_t* target2_out,
                                             size_t subpacket_bytes,
                                             uint32_t* out_planes_read) noexcept;

// Exact same-group 2-node repair (60.625S = 970/16 planes across all 160 same-group pairs).
// Requires t16_ext_group(target1_ext) == t16_ext_group(target2_ext).
// `helper_planes[ext_node][plane]` may be nullptr for every unread plane (278 unread planes!).
LynxResult t16_repair_two_same_group_planes(const FlatT16Plan& plan,
                                            uint32_t target1_ext,
                                            uint32_t target2_ext,
                                            const uint8_t* const helper_planes[kT16N][kT16Alpha],
                                            uint8_t* target1_out,
                                            uint8_t* target2_out,
                                            size_t subpacket_bytes,
                                            void* scratch,
                                            size_t scratch_bytes,
                                            uint32_t* out_planes_read) noexcept;

// Diagonal degraded single-plane range read (exactly 64 helper planes = 63 data + 1 diagonal parity).
// Recovers plane `plane_t` of data node `target_data_ext` (0..63) using ONLY plane `plane_t`
// from the other 63 data nodes and parity node `64 + plane_t`.
// `helper_at_plane[ext_node]` may be nullptr for target and all 15 non-diagonal parity nodes.
LynxResult t16_range_repair_diagonal(const FlatT16Plan& plan,
                                     uint32_t target_data_ext,
                                     uint32_t plane_t,
                                     const uint8_t* const helper_at_plane[kT16N],
                                     uint8_t* out_plane,
                                     size_t subpacket_bytes,
                                     uint32_t* out_helpers_used) noexcept;

// General <= 16-erasure MDS recovery via the exact 256 x 256 GF(256) gamma-power-basis
// recurrence. Atomic Verify-Then-Commit: verifies all 16x16 parity equations across all
// E_16 stripes BEFORE mutating any caller output buffer (zero mutation on error).
LynxResult t16_decode_erasures(const FlatT16Plan& plan,
                               uint8_t* const* shards,
                               const uint32_t* erasure_pos_ext,
                               uint32_t erasure_count,
                               size_t subpacket_bytes,
                               void* scratch,
                               size_t scratch_bytes) noexcept;

} // namespace cyclic
} // namespace lynx

#endif // LYNX_PROFILES_CYCLIC_TRANSPOSE_FLAT_T16_HPP
