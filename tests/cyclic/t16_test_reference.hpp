// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Scalar reference verification helpers for Lynx Profile 230 (Flat-T16).

#ifndef LYNX_TESTS_CYCLIC_T16_TEST_REFERENCE_HPP
#define LYNX_TESTS_CYCLIC_T16_TEST_REFERENCE_HPP

#include "transpose_flat_t16.hpp"

namespace lynx {
namespace cyclic {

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

#endif // LYNX_TESTS_CYCLIC_T16_TEST_REFERENCE_HPP
