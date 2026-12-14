// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Lynx Profiles 211 (LYNX_PROFILE_CYCLIC_F2_255,  p=255,  alpha=128),
//               212 (LYNX_PROFILE_CYCLIC_F2_257,  p=257,  alpha=256),
//               213 (LYNX_PROFILE_CYCLIC_F2_4369, p=4369, alpha=4096):
// Pure-F_2 cyclotomic quotient ring F_2[Z]/(Phi_p(Z)) full Vandermonde MDS
// codes (H_{r,j}(Z) = Z^{rj mod p} mod Phi_p(Z), P = V_P^{-1} V_D D) with
// EXP-5 bit-lane-packed spectral Frobenius-orbit transforms, sub-K direct
// coefficient-access single-node repair, general |E| <= R MDS erasure decode,
// and complete spectral GRS 2e + s <= R BDD.
//
// Implementation notes (C0 scalar reference -> Cycle-1 handoff):
//   - `dft257_gf16` uses the portable C0 Fermat-Rader-Zeta triangular product
//     (~30k muls); Cycle-1 optimization will plug in the audited 5,683-mul
//     decomposed Fermat-257 transform behind the identical wire contract.
//   - Direct coefficient-access single-node repair on p=257 reads 192/256 per
//     helper, beating K-shard full-MDS reads whenever K > 3*(R - 1) (e.g.,
//     59.25S vs 64S at 64+16).
//   - When wiring into public authenticated `lynx_correct()` (A4), attach a
//     pre-commit cryptographic digest verification hook prior to committing shards.
//
// Baseline-TU pure scalar C++20 reference engine (zero SIMD, zero heap,
// zero .init_array, zero exceptions/RTTI).

#ifndef LYNX_PROFILES_CYCLIC_CYCLIC_F2_HPP
#define LYNX_PROFILES_CYCLIC_CYCLIC_F2_HPP

#include <stddef.h>
#include <stdint.h>

#include "lynx/lynx.h"
#include "cyclic_gf.hpp"

namespace lynx {
namespace cyclic {

static constexpr uint32_t kF2MaxP         = 4369u;
static constexpr uint32_t kF2MaxAlpha     = 4096u;
static constexpr uint32_t kF2MaxOrbits    = 256u;
static constexpr uint32_t kF2PhiBitWords  = 64u; // 64 * 64 = 4096 bits
static constexpr uint32_t kF2PrimBitWords = 69u; // 69 * 64 = 4416 >= 4369 bits
static constexpr uint32_t kF2Qr257Words   = 5u;  // 5 * 64 = 320 >= 257 bits

// Compact caller-owned plan (<= 4096 B, fits comfortably inside frozen 8192 B LynxPlan).
struct F2Plan {
    uint32_t profile;      // 211, 212, or 213
    uint32_t field_bits;   // 8 (p=255) or 16 (p=257, 4369)
    uint32_t p;            // 255, 257, or 4369
    uint32_t alpha;        // 128, 256, or 4096
    uint32_t k;
    uint32_t r;
    uint32_t n;
    uint32_t phi_words;    // alpha / 64 (2, 4, or 64)
    uint32_t num_orbits;   // alpha / field_bits (16, 16, or 256)
    uint16_t omega;        // 0x0003 (255), 0xF414 (257), 0x203A (4369)
    uint16_t w17;          // order-17 sub-root (255 in F_8, 4369 in F_16)
    uint16_t w257;         // order-257 sub-root (257 & 4369 in F_16)
    uint16_t reserved_pad;

    // Bit-packed lower terms of Phi_p(Z) = Z^alpha + sum_{bit i == 1} Z^i (512 B).
    uint64_t phi_bits[kF2PhiBitWords];

    // Bit-packed primitive bin indicator gcd(k, p) == 1 (552 B).
    uint64_t is_prim_bits[kF2PrimBitWords];

    // Bit-packed quadratic residue mask for p=257 (40 B).
    uint64_t is_qr257_bits[kF2Qr257Words];

    // Frobenius orbit representatives (512 B).
    uint16_t orbit_reps[kF2MaxOrbits];

    // Precomputed Rader-Zeta kernels for length-17 and length-257 Fermat DFTs.
    uint16_t w17_zeta16[16];
    uint16_t w257_zeta16[256];
    uint8_t  w17_zeta8[16];

    // Precomputed top 64 rows of T_B^{-1} over F_2 (128-bit masks) for p=255 r=15 repair.
    uint64_t p255_tb_inv_lo[64];
    uint64_t p255_tb_inv_hi[64];
};

static_assert(sizeof(F2Plan) <= 4096u,
              "F2Plan must fit well inside frozen 8192 B LynxPlan");

// Validate Lynx wire geometry for profiles 211..213.
// Accepts LYNX_LAYOUT_AUTO (resolves to LINEAR) and LYNX_LAYOUT_LINEAR.
// Returns LYNX_UNSUPPORTED (bad profile/layout), LYNX_INVALID_GEOMETRY (bad k/r/l/n),
// or LYNX_INVALID_SIZE (bad nonzero shard_bytes).
LynxResult f2_validate_config(LynxProfile profile,
                              uint32_t k,
                              uint32_t r,
                              uint32_t l,
                              LynxLayout layout,
                              uint64_t shard_bytes) noexcept;

// Initialize caller-owned F2Plan (zero heap).
LynxResult f2_plan_init(F2Plan* plan,
                        LynxProfile profile,
                        uint32_t k,
                        uint32_t r) noexcept;

// Required scratch bytes for f2_encode / f2_decode_erasures / f2_decode_bdd.
size_t f2_scratch_bytes(const F2Plan& plan) noexcept;

// Exact full-Vandermonde systematic encode: P = V_P^{-1} V_D D mod Phi_p(Z).
// `data_shards[0..k-1]` and `parity_shards[0..r-1]` each hold
// `plan.alpha * subpacket_bytes` bytes (LINEAR layout).
LynxResult f2_encode(const F2Plan& plan,
                     const uint8_t* const* data_shards,
                     uint8_t* const* parity_shards,
                     size_t subpacket_bytes,
                     void* scratch,
                     size_t scratch_bytes) noexcept;

// Direct ring-domain parity-check verification across all R rows in F_2[Z]/(Phi_p(Z)).
LynxResult f2_verify(const F2Plan& plan,
                     const uint8_t* const* shards,
                     size_t subpacket_bytes) noexcept;

// Query which subpackets of `helper` are required to repair `target` under the
// direct coefficient-access single-node repair plan:
//   - p=257  (r >= 2):  exact 192/256 per helper (59.25S at 64+16; sub-K iff K > 3*(R-1))
//   - p=4369 (r >= 2):  exact 59.380859375S at 64+16
//   - p=255  (r >= 16): exact 59.25..61.125S at 64+16
// Writes `mask[0..plan.alpha-1]` (1 = required, 0 = omitted) and `*out_count`.
LynxResult f2_single_repair_helper_mask(const F2Plan& plan,
                                        uint32_t target,
                                        uint32_t helper,
                                        uint8_t* mask,
                                        uint32_t* out_count) noexcept;

// Direct coefficient-access sub-K single-node repair taking per-helper subpacket
// pointer tables `helper_subpkts[node][u]` (`nullptr` allowed for EVERY omitted
// subpacket — strict unread-region poisoning enforcement!).
LynxResult f2_repair_single_subpackets(const F2Plan& plan,
                                       uint32_t target,
                                       const uint8_t* const* const* helper_subpkts,
                                       uint8_t* target_out,
                                       size_t subpacket_bytes,
                                       uint64_t* out_subpackets_read) noexcept;

// Convenience wrapper over contiguous shards `shards[0..n-1]`.
// `target_out` may alias `shards[target]` (which is unread), but must not overlap
// any surviving helper shard `shards[j]` (j != target).
LynxResult f2_repair_single(const F2Plan& plan,
                            uint32_t target,
                            const uint8_t* const* shards,
                            uint8_t* target_out,
                            size_t subpacket_bytes,
                            uint64_t* out_subpackets_read) noexcept;

// Spectral MDS multi-erasure decode (|E| <= R) with Frobenius-orbit reuse and
// atomic Verify-Then-Commit (zero caller-buffer mutation on error).
LynxResult f2_decode_erasures(const F2Plan& plan,
                              uint8_t* const* shards,
                              const uint32_t* erasure_pos,
                              uint32_t erasure_count,
                              size_t subpacket_bytes,
                              void* scratch,
                              size_t scratch_bytes) noexcept;

// Complete spectral GRS Bounded-Distance Decoding (2*e + s <= R) with
// global node-support union across all primitive bins & bit-lanes, direct-ring
// Verify-Then-Commit, and ZERO caller-buffer mutation on error.
// `out_err_pos` (when non-null) must hold at least `floor((plan.r - erasure_count) / 2)`
// entries. `out_err_count` and `out_err_pos` are not modified on error.
LynxResult f2_decode_bdd(const F2Plan& plan,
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

#endif // LYNX_PROFILES_CYCLIC_CYCLIC_F2_HPP
