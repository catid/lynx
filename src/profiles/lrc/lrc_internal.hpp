/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * lrc_internal.hpp — Private Track D internal field, linear algebra, and
 * workspace/overlap helper declarations (ZERO inline definitions, ZERO templates).
 */

#ifndef LYNX_PROFILES_LRC_INTERNAL_HPP
#define LYNX_PROFILES_LRC_INTERNAL_HPP

#include "profiles/lrc/lrc_arena.hpp"

#include <cstddef>
#include <cstdint>

namespace lynx_internal {
namespace lrc {

/* 4-limb GF(2^64) element over GF(2^16) (Artin-Schreier chain for D32/A32). */
struct Gf64Elem {
    uint16_t limb[4];
};

/* 8-limb GF(2^256) element over GF(2^32) (Artin-Schreier chain for D64/A64). */
struct Gf256Elem {
    uint32_t limb[8];
};

/* ========================================================================== */
/* Scalar Finite-Field Arithmetic (Baseline GPR Only, 0 SIMD, 0 COMDATs)      */
/* ========================================================================== */

uint8_t   gf8_mul_s(uint8_t a, uint8_t b) noexcept;
uint8_t   gf8_inv_s(uint8_t a) noexcept;
uint8_t   gf8_pow_s(uint8_t a, uint32_t e) noexcept;

uint16_t  gf16_mul_s(uint16_t a, uint16_t b) noexcept;
uint16_t  gf16_inv_s(uint16_t a) noexcept;
uint16_t  gf16_pow_s(uint16_t a, uint32_t e) noexcept;
uint16_t  gf16_frob_s(uint16_t a, uint32_t j) noexcept;

uint32_t  gf32_mul_s(uint32_t a, uint32_t b) noexcept;
uint32_t  gf32_inv_s(uint32_t a) noexcept;
uint32_t  gf32_pow_s(uint32_t a, uint32_t e) noexcept;

Gf64Elem  gf64_zero() noexcept;
Gf64Elem  gf64_one() noexcept;
Gf64Elem  gf64_z() noexcept;
Gf64Elem  gf64_add(const Gf64Elem& a, const Gf64Elem& b) noexcept;
Gf64Elem  gf64_scale_b(uint16_t c, const Gf64Elem& a) noexcept;
Gf64Elem  gf64_mul(const Gf64Elem& a, const Gf64Elem& b) noexcept;
Gf64Elem  gf64_inv(const Gf64Elem& a) noexcept;
bool      gf64_is_zero(const Gf64Elem& a) noexcept;

Gf256Elem gf256_zero() noexcept;
Gf256Elem gf256_one() noexcept;
Gf256Elem gf256_z() noexcept;
Gf256Elem gf256_add(const Gf256Elem& a, const Gf256Elem& b) noexcept;
Gf256Elem gf256_scale_b(uint32_t c, const Gf256Elem& a) noexcept;
Gf256Elem gf256_mul(const Gf256Elem& a, const Gf256Elem& b) noexcept;
Gf256Elem gf256_inv(const Gf256Elem& a) noexcept;
bool      gf256_is_zero(const Gf256Elem& a) noexcept;

/* ========================================================================== */
/* Small Exact Matrix Solvers (Zero Heap, Deterministic)                      */
/* Precondition: `mat` (destroyed in place) and `inv_out` MUST be disjoint.   */
/* ========================================================================== */

bool mat_inv_gf8(uint8_t* mat, uint8_t* inv_out, std::size_t n) noexcept;
bool mat_inv_gf16(uint16_t* mat, uint16_t* inv_out, std::size_t n) noexcept;
bool mat_inv_gf32(uint32_t* mat, uint32_t* inv_out, std::size_t n) noexcept;
bool mat_inv_gf2_4x4(const uint8_t mat[4][4], uint8_t inv_out[4][4]) noexcept;

/*
 * Solve linear system X_out * B_rows = T_rows over GF(2^16), where:
 *   - B_rows has shape [num_helpers][cols]
 *   - T_rows has shape [num_targets][cols]
 *   - X_out  has shape [num_targets][num_helpers] (row-major: target_i = sum_h X_out[i][h] * helper_h)
 * Requires num_helpers <= 64, cols <= 64, num_targets <= 24; buffers must be disjoint.
 * Returns true iff every target row lies in the row space of B_rows.
 */
bool solve_rowspace_gf16(
    const uint16_t* b_rows,
    std::size_t     num_helpers,
    std::size_t     cols,
    const uint16_t* t_rows,
    std::size_t     num_targets,
    uint16_t*       x_out) noexcept;

/* ========================================================================== */
/* KernelTable-Routed Bulk GF(2^32) / GF(2^64) / GF(2^256) Stripe Helpers     */
/* ========================================================================== */

const KernelTable& resolve_kt(const KernelTable* kt) noexcept;

/*
 * Bulk GF(2^32) (4 KiB sector-tiled into two contiguous GF(2^16) limb planes
 * [lo_plane | hi_plane] per <= 4096 B tile; bytes % 4 == 0) via A1 KernelTable.
 * Precondition: `dst`, `src`, and `tmp_*` buffers MUST be pairwise disjoint.
 */
void bulk_gf32_mul(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    uint32_t           coeff,
    std::size_t        bytes,
    uint8_t*           tmp_plane) noexcept;

void bulk_gf32_muladd(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    uint32_t           coeff,
    std::size_t        bytes,
    uint8_t*           tmp_a,
    uint8_t*           tmp_b) noexcept;

/*
 * Batched 4 KiB sector-tiled GF(2^32) matvec via KernelTable::gf32_split_matvec.
 * `bytes` MUST be a multiple of 4 (and when tiling externally, `off` MUST be a
 * multiple of 4096 B so sector boundaries align identically).
 */
void bulk_gf32_matvec_le80(
    const KernelTable&    kt,
    const uint32_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept;

void bulk_gf32_matvec(
    const KernelTable&    kt,
    const uint32_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept;

/*
 * Bulk GF(2^64) (4 KiB sector-tiled into 4 contiguous GF(2^16) limb planes per
 * <= 4096 B tile; bytes % 8 == 0) routed through A1 KernelTable::gf16_* & xor_acc.
 * Precondition: `dst`, `src`, and `tmp_limb` buffers MUST be pairwise disjoint.
 * Scratch capacity: `bulk_gf64_mul_z_add` requires `tmp_limb` >= min(bytes, 4096) / 2
 * bytes (2048 B for bytes >= 4096; 1024 B when scale_gf16 == 1u).
 */
void bulk_gf64_scale_b_add(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    uint16_t           c_gf16,
    std::size_t        bytes) noexcept;

void bulk_gf64_mul_z_add(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    uint16_t           scale_gf16,
    std::size_t        bytes,
    uint8_t*           tmp_limb) noexcept;

void gf64_elem_to_mat16(const Gf64Elem& coeff, uint16_t out_mat16[16]) noexcept;

void bulk_gf64_mul_mat16(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    const uint16_t     mat16[16],
    std::size_t        bytes,
    bool               accumulate) noexcept;

void bulk_gf64_mul_elem(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    const Gf64Elem&    coeff,
    std::size_t        bytes,
    bool               accumulate) noexcept;

/*
 * Batched rows x cols matrix-vector product over GF(2^64).
 * Tiles in <= 8x8 element blocks, expanding each block once into a <= 32x32
 * GF(2^16) matrix and running KernelTable::gf16_matvec per 4 KiB sector tile.
 */
void bulk_gf64_matvec_elems(
    const KernelTable&    kt,
    const Gf64Elem*       elems,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept;

/*
 * Bulk GF(2^256) (4 KiB sector-tiled into 8 contiguous GF(2^32) limbs = 16
 * GF(2^16) planes per <= 4096 B tile; bytes % 32 == 0) via A1 KernelTable.
 * Precondition: `dst`, `src`, and `tmp_*` buffers MUST be pairwise disjoint.
 * Scratch capacity: `bulk_gf256_mul_z_add` requires `tmp_a` >= min(bytes, 4096) / 2
 * bytes (2048 B for bytes >= 4096; 512 B when scale_gf32 == 1u), and `tmp_b`,
 * `tmp_c` >= min(bytes, 4096) / 8 bytes (512 B for bytes >= 4096).
 */
void bulk_gf256_scale_b_add(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    uint32_t           c_gf32,
    std::size_t        bytes,
    uint8_t*           tmp_a,
    uint8_t*           tmp_b) noexcept;

/* Batched 4 KiB sector-tiled base-field GF(2^32) matvec across all 8 limbs of GF(2^256). */
void bulk_gf256_scale_matvec(
    const KernelTable&    kt,
    const uint32_t*       matrix,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate) noexcept;

void bulk_gf256_mul_z_add(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    uint32_t           scale_gf32,
    std::size_t        bytes,
    uint8_t*           tmp_a,
    uint8_t*           tmp_b,
    uint8_t*           tmp_c) noexcept;

void gf256_elem_to_mat32(const Gf256Elem& coeff, uint32_t out_mat32[64]) noexcept;

void bulk_gf256_mul_mat32(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    const uint32_t     mat32[64],
    std::size_t        bytes,
    bool               accumulate) noexcept;

void bulk_gf256_mul_elem(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    const Gf256Elem&   coeff,
    std::size_t        bytes,
    bool               accumulate,
    uint8_t*           tmp_a,
    uint8_t*           tmp_b) noexcept;

/*
 * Batched rows x cols matrix-vector product over GF(2^256).
 * Tiles in <= 8x8 element blocks, expanding each block once into a <= 64x64
 * GF(2^32) matrix inside caller-provided `mat32_scratch` (4096 uint32_t entries)
 * and executing KernelTable::gf32_split_matvec per 4 KiB sector tile.
 */
void bulk_gf256_matvec_elems(
    const KernelTable&    kt,
    const Gf256Elem*      elems,
    std::size_t           rows,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t* const*       outputs,
    std::size_t           bytes,
    bool                  accumulate,
    uint32_t*             mat32_scratch) noexcept;

/* ========================================================================== */
/* Algebraic Moore-Butterfly & Subfield-Split Bulk Helpers (Baseline GPR+KT)  */
/* ========================================================================== */

/* Term descriptor for 1009 S64, 1007 D64, 1008 A64 Moore-Butterfly evaluation.
 * Callers must pass unique (g, s) pairs within each call (g in 0..7; s in 0..7, or 8 on A64). */
struct Moore64Term {
    const uint8_t* ptr;
    uint8_t        g; /* group index 0..7 */
    uint8_t        s; /* basis slot 0..7 (kB8[s]), or 8 (A64 all-ones slot) */
};

/* In-place 4-point W^{-1} Moore butterfly over GF(2^16) (requires bytes % 2 == 0). */
void moore_bfly4_gf16_inplace(
    const KernelTable& kt,
    uint8_t*           r4[4],
    uint8_t*           tmp2[2],
    std::size_t        bytes) noexcept;

/* Accumulate (v + g16) * src into dst over split-GF(2^32).
 * Contract: bytes % 4 == 0 (S64 layout) or bytes % 32 == 0 (is_gf256_layout == true). */
void moore_mul_vg16_add_split(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    uint16_t           g16,
    std::size_t        bytes,
    bool               is_gf256_layout) noexcept;

/* Scale src by kB8[kb8_idx] ({1,0x12,u,0x12u,v,0x12v,uv,0x12uv}) over split-GF(2^32).
 * Contract: bytes % 4 == 0 (S64) or bytes % 32 == 0 (GF(2^256)); tmp requires >= bytes when kb8_idx >= 4. */
void moore_scale_kb8_split(
    const KernelTable& kt,
    uint8_t*           dst,
    const uint8_t*     src,
    uint32_t           kb8_idx,
    std::size_t        bytes,
    bool               is_gf256_layout,
    bool               accumulate,
    uint8_t*           tmp) noexcept;

/* In-place 8-point W^{-1} Moore butterfly over split-GF(2^32) (0 GF(2^32) muls!).
 * Contract: bytes % 4 == 0 (S64) or bytes % 32 == 0 (GF(2^256)). */
void moore_bfly8_gf32_split_inplace(
    const KernelTable& kt,
    uint8_t*           r8[8],
    uint8_t*           tmp2[2],
    std::size_t        bytes,
    bool               is_gf256_layout) noexcept;

/* Full 8-row P[0..7] = W^{-1} * M_raw * terms for 1009 S64, 1007 D64, 1008 A64.
 * Contract: unique (g,s) terms; bytes % 4 == 0 (S64) or bytes % 32 == 0 (GF(2^256)). */
void moore64_eval_all8_strip(
    const KernelTable& kt,
    bool               is_a64,
    bool               is_gf256_layout,
    const Moore64Term* terms,
    std::size_t        num_terms,
    uint8_t*           out_p8[8],
    uint8_t*           q_tmp8[8],
    uint8_t*           tmp2[2],
    std::size_t        bytes) noexcept;

/* Half-cost 4-row P[4..7] = W^{-1}[4..7] * M_raw * terms.
 * Contract: unique (g,s) terms; bytes % 4 == 0 (S64) or bytes % 32 == 0 (GF(2^256));
 * when extra8 != nullptr (8 scratch strips for single-read slots 4..7), tmp2 is unused. */
void moore64_eval_hi4_strip(
    const KernelTable& kt,
    bool               is_a64,
    bool               is_gf256_layout,
    const Moore64Term* terms,
    std::size_t        num_terms,
    uint8_t*           out_p47[4],
    uint8_t*           q_tmp4[4],
    uint8_t*           tmp2[2],
    uint8_t* const*    extra8,
    std::size_t        bytes) noexcept;

/* Fast sum_{s=0..7} kB8[s]*slot_ptrs[s] (^ 0x13131313*slot_ptrs[8] on A64), ISA-adaptive.
 * Contract: bytes % 4 == 0 (S64) or bytes % 32 == 0 (GF(2^256)); slot_ptrs[8] ignored when !is_a64. */
void fast_gf32_tr_rawb_strip(
    const KernelTable&    kt,
    bool                  is_a64,
    bool                  is_gf256_layout,
    const uint8_t* const  slot_ptrs[9],
    uint8_t*              out,
    uint8_t*              tmp3[3],
    std::size_t           bytes) noexcept;

/* Field-split 1 x cols GF(2^32) dot product (unit XOR + GF(2^8) + GF(2^16) + GF(2^32)).
 * Contract: bytes % 4 == 0; supports arbitrary cols via 80-column chunking. */
void fast_gf32_row1_field_split(
    const KernelTable&    kt,
    const uint32_t*       coeffs,
    std::size_t           cols,
    const uint8_t* const* inputs,
    uint8_t*              dst,
    std::size_t           bytes,
    bool                  accumulate) noexcept;

/* Factored 4-group GF(2^8) + 4-pt Moore-Butterfly for 1005 D32 & 1006 A32.
 * Contract: bytes % 2 == 0; when eo16 != nullptr (16 scratch strips), eo16[0..1] is reused as
 * 4-point butterfly scratch and eo4 is unused. */
void moore32_group_eval_strip(
    const KernelTable&    kt,
    bool                  is_a32,
    const uint8_t* const  grp_ptrs[4][9],
    uint8_t*              out_p4[4],
    uint8_t*              out_l4[4],
    uint8_t*              q_hi4[4],
    uint8_t*              eo4[4],
    uint8_t* const*       eo16,
    std::size_t           bytes) noexcept;

/* ========================================================================== */
/* Overflow-Safe Span, Alignment, Overlap & Node-Mapping Utilities            */
/* ========================================================================== */

bool span_valid(const void* ptr, std::size_t len) noexcept;
bool spans_overlap(const void* a, std::size_t la, const void* b, std::size_t lb) noexcept;
uint8_t* align_up_64(void* ptr, std::size_t bytes, std::size_t* out_avail) noexcept;
std::size_t round_up_64(std::size_t n) noexcept;

bool lrc_plan_valid(const LrcPlan* plan) noexcept;
bool frob16_orbit_table_valid(const Frob16OrbitTable* table) noexcept;
uint32_t node_group_of(const LrcPlan* plan, uint32_t ext_node) noexcept;
uint32_t node_local_slot_of(const LrcPlan* plan, uint32_t ext_node) noexcept;
uint32_t group_slot_to_ext(const LrcPlan* plan, uint32_t g, uint32_t slot) noexcept;
uint32_t count_phys_runs(const LrcPlan* plan, const uint8_t* node_phys_mask) noexcept;

/* ========================================================================== */
/* Sub-Module Dispatch Declarations (Active, Challengers, EC)                 */
/* ========================================================================== */

/* Active profiles (300, 301, 305, 308, 309) + SCALAR_64_8_8 (lrc_active.cpp) */
LynxResult init_active_plan(
    LrcArenaVariant    variant,
    uint32_t           k,
    uint32_t           l,
    uint32_t           r,
    LrcPlan*           plan) noexcept;

LynxResult encode_active(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept;

LynxResult verify_active(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept;

LynxResult verify_active_ec(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept;

LynxResult verify_p308_k64(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    uint8_t*              ws) noexcept;

LynxResult plan_repair_active(
    const LrcPlan*  plan,
    const uint32_t* erased_nodes,
    uint32_t        erased_count,
    LrcRepairPlan*  out_rp) noexcept;

LynxResult plan_repair_active_mask(
    const LrcPlan*  plan,
    const uint32_t* erased_nodes,
    uint32_t        erased_count,
    uint8_t*        out_helper_mask,
    uint32_t        mask_cap,
    uint8_t*        out_glob_helper_mask) noexcept;

LynxResult repair_active_subpackets_compact(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint32_t*       erased_nodes,
    uint32_t              erased_count,
    uint8_t               glob_helper_mask,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept;

LynxResult repair_active_subpackets(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const LrcRepairPlan&  rp,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept;

/* Challengers (AS_PACK4_LW, AS_PACK4_RF, FROB16, D32/A32/D64/A64) (lrc_challengers.cpp) */
LynxResult init_challenger_plan(
    LrcArenaVariant variant,
    Frob16SeedKind  frob16_seed,
    LrcPlan*        plan) noexcept;

LynxResult encode_challenger(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_shards,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept;

LynxResult verify_challenger(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept;

LynxResult plan_repair_challenger(
    const LrcPlan*  plan,
    const uint32_t* erased_nodes,
    uint32_t        erased_count,
    LrcRepairPlan*  out_rp) noexcept;

LynxResult repair_challenger_subpackets(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const LrcRepairPlan&  rp,
    const uint8_t* const* helper_packets,
    uint8_t* const*       out_recovered,
    std::size_t           shard_bytes,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept;

/* Shared part-1 13-map GF(2^8) circuit helper used by 308 and AS_PACK4_LW (ws >= 20 * strip_stride) */
void eval_13g_80x_plane(
    const KernelTable&    kt,
    const uint8_t* const* in16,
    uint8_t* const*       out_g4,
    uint8_t* const*       out_l2,
    std::size_t           bytes,
    uint8_t*              wires20_base) noexcept;

/* Exact FROB16 chart builder shared by plan_init & orbit table builder */

void encode_transpose_stripe_pkts_strided(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* data_pkt_ptrs,
    uint8_t* const*       local_parities,
    uint8_t* const*       global_parities,
    std::size_t           shard_bytes,
    std::size_t           out_pkt_stride,
    uint8_t*              ws,
    std::size_t           ws_bytes) noexcept;

LynxResult verify_transpose_stripe_strided(
    const LrcPlan*        plan,
    const KernelTable&    kt,
    const uint8_t* const* all_shards,
    std::size_t           shard_bytes,
    std::size_t           in_pkt_stride,
    uint8_t*              ws) noexcept;

void build_frob16_chart(Frob16SeedKind seed_kind, uint16_t out_chart[4][9][4]) noexcept;

} // namespace lrc
} // namespace lynx_internal

#endif /* LYNX_PROFILES_LRC_INTERNAL_HPP */
