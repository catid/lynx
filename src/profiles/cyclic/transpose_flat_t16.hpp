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

// Initialize caller-owned FlatT16Plan (zero heap).
LynxResult t16_plan_init(FlatT16Plan* plan) noexcept;

} // namespace cyclic
} // namespace lynx

#endif // LYNX_PROFILES_CYCLIC_TRANSPOSE_FLAT_T16_HPP
