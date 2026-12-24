/*
 * lynx_sha256.hpp — FIPS 180-4 SHA-256 with scalar, SIMD multi-buffer,
 * x86 SHA-NI and ARMv8 SHA2 backends for Verify-Then-Commit (VTC).
 *
 * Strictly zero inline definitions or templates in this header so every
 * library TU emits 0 .text COMDAT groups and 0 WEAK/UNIQUE FUNC symbols at -O0.
 */

#ifndef LYNX_SHA256_HPP
#define LYNX_SHA256_HPP

#include "lynx/lynx.h"

#include <cstddef>
#include <cstdint>

namespace lynx_internal {
namespace integrity {

/* Maximum byte length representable by FIPS 180-4 SHA-256 (< 2^64 bits => < 2^61 bytes). */
constexpr uint64_t kSha256MaxBytes = UINT64_MAX >> 3u;

/* Streaming FIPS 180-4 SHA-256 state (zero dynamic allocation). */
struct Sha256Ctx {
    uint32_t    state[8];
    uint64_t    total_bytes;
    uint8_t     block[64];
    std::size_t block_len;
    bool        overflow;
    bool        disable_hw;
};

/*
 * Mandatory full-stripe parity / syndrome replay verification callback for
 * verify_and_commit_stripe(). Invoked on the candidate full stripe
 * `staged_shards[0..n)` BEFORE cryptographic authentication & commit whenever
 * `n > k` (or whenever non-null).
 *
 * Immutability contract:
 *   - `ctx[0..ctx_bytes)` is a strictly read-only caller descriptor verified
 *     disjoint from every caller shard buffer before invocation.
 *   - `parity_verify` MUST NEVER mutate caller-owned shards, staged shards, or
 *     any verification metadata through any alias, and MUST return LYNX_SUCCESS
 *     iff every full-lane parity equation holds.
 */
using ParityVerifyFn = LynxResult (*)(
    const void*      ctx,
    std::size_t      ctx_bytes,
    const lynx_ro_t* staged_shards,
    std::size_t      k,
    std::size_t      n,
    std::size_t      shard_bytes) noexcept;

/* Streaming SHA-256 with runtime dispatch and a portable scalar fallback. */
void sha256_init(Sha256Ctx* ctx) noexcept;
bool sha256_update_checked(Sha256Ctx* ctx, const void* data, std::size_t len) noexcept;
bool sha256_final_checked(Sha256Ctx* ctx, uint8_t out[LYNX_HASH_BYTES]) noexcept;
void sha256_update(Sha256Ctx* ctx, const void* data, std::size_t len) noexcept;
void sha256_final(Sha256Ctx* ctx, uint8_t out[LYNX_HASH_BYTES]) noexcept;
bool sha256_oneshot(const void* data, std::size_t len, uint8_t out[LYNX_HASH_BYTES]) noexcept;

/* Constant-time 32-byte digest comparison (no early exit on mismatch). */
bool digest_equal_ct(
    const uint8_t a[LYNX_HASH_BYTES],
    const uint8_t b[LYNX_HASH_BYTES]) noexcept;

/*
 * Domain-separated full-stripe SHA-256 ("LYNX-STRIPE-V2\0", 15 bytes):
 *   SHA256("LYNX-STRIPE-V2\0" || wire_hash[32] || LE64(stripe_id) ||
 *          LE64(generation) || h_0 || ... || h_{K-1})
 *   h_i = SHA256("LYNX-SHARD-V2\0" || wire_hash || LE64(stripe_id) ||
 *                LE64(generation) || LE32(i) || D_i)
 * Fails with LYNX_OVERFLOW if total preimage exceeds kSha256MaxBytes (2^61 - 1 B).
 */
void shard_digest_begin(Sha256Ctx* ctx, const lynx_hash_t& wire_hash,
                        uint64_t stripe_id, uint64_t generation, uint32_t index,
                        bool disable_hw = false) noexcept;

void stripe_digest_begin(
    Sha256Ctx*         ctx,
    const lynx_hash_t& wire_hash,
    uint64_t           stripe_id,
    uint64_t           generation,
    bool               disable_hw = false) noexcept;

LynxResult compute_stripe_digest(
    const lynx_hash_t& wire_hash,
    uint64_t           stripe_id,
    uint64_t           generation,
    const lynx_ro_t*   data_shards,
    std::size_t        k,
    std::size_t        shard_bytes,
    lynx_hash_t*       out_digest,
    lynx_isa_t         isa = LYNX_ISA_AUTO,
    const lynx_exec_t* exec = nullptr) noexcept;

LynxResult verify_stripe_digest(
    const lynx_hash_t&      wire_hash,
    const lynx_integrity_t* auth,
    const lynx_ro_t*        data_shards,
    std::size_t             k,
    std::size_t             shard_bytes,
    const lynx_exec_t*      exec = nullptr,
    lynx_isa_t              isa  = LYNX_ISA_AUTO) noexcept;

/*
 * Domain-separated partial-repair leaf SHA-256 ("LYNX-LEAF-V1\0", 13 bytes):
 *   SHA256("LYNX-LEAF-V1\0" || wire_hash[32] || LE64(stripe_id) ||
 *          LE64(leaf_generation) || LE32(node) || LE64(offset) || LE64(length) ||
 *          stored_bytes[0..length))
 * Requires range.role == LYNX_STORED, range.len > 0, no off+len overflow,
 * payload_bytes == range.len, and total preimage <= kSha256MaxBytes.
 */
void leaf_digest_begin(
    Sha256Ctx*          ctx,
    const lynx_hash_t&  wire_hash,
    uint64_t            stripe_id,
    uint64_t            leaf_generation,
    const lynx_range_t& range,
    bool                disable_hw = false) noexcept;

LynxResult compute_leaf_digest(
    const lynx_hash_t&  wire_hash,
    uint64_t            stripe_id,
    uint64_t            leaf_generation,
    const lynx_range_t& range,
    const void*         payload,
    std::size_t         payload_bytes,
    lynx_hash_t*        out_digest,
    bool                disable_hw = false) noexcept;

/*
 * Verify `count` partial-repair leaf payloads against a LYNX_LEAF_SHA256 manifest
 * in strict canonical (node, offset) non-overlapping order, requiring
 * range.role == LYNX_STORED, range.len > 0, and leaves[i].generation <= auth->generation.
 */
LynxResult verify_leaf_digests(
    const lynx_hash_t&      wire_hash,
    const lynx_integrity_t* auth,
    const lynx_range_t*     ranges,
    const lynx_ro_t*        payloads,
    std::size_t             count) noexcept;

LynxResult verify_leaf_digests_for_isa(
    const lynx_hash_t&      wire_hash,
    const lynx_integrity_t* auth,
    const lynx_range_t*     ranges,
    const lynx_ro_t*        payloads,
    std::size_t             count,
    lynx_isa_t              isa) noexcept;

/*
 * Multi-buffer independent-leaf SHA-256 batch computer (16-lane AVX-512,
 * 8-lane AVX2, 4-lane SSSE3/NEON, 1-lane SCALAR; zero heap allocation).
 * Computes `count` independent `"LYNX-LEAF-V1\0"` digests bit-identically
 * to `compute_leaf_digest()`.
 */
LynxResult compute_leaf_digests_batch(
    const lynx_hash_t&  wire_hash,
    uint64_t            stripe_id,
    const uint64_t*     leaf_generations,
    const lynx_range_t* ranges,
    const lynx_ro_t*    payloads,
    std::size_t         count,
    lynx_hash_t*        out_digests,
    lynx_isa_t          isa) noexcept;

/* Stream independent stripes in lockstep. Each lane folds completed shard
 * hashes into its own V2 root. Updates may cross any shard boundary. */
struct Sha256StripeMbStream {
    Sha256Ctx            roots[16u];
    lynx_hash_t          wire_hash;
    uint64_t             stripe_id, generation;
    std::size_t          index, k, shard_bytes;
    alignas(64) uint32_t st[4u][8u * 16u];
    alignas(64) uint8_t  lane_buf[16u][64u];
    Sha256Ctx            scalar_ctx[16u];
    void                 (*compress_fn)(uint32_t*, const uint8_t* const*, std::size_t) noexcept;
    std::size_t          lanes;
    std::size_t          lane_shift;
    std::size_t          count;
    std::size_t          buf_len;
    uint64_t             total_bytes;
    uint64_t             expected_total_bytes;
    LynxResult           sticky_err;
    bool                 use_scalar;
};

LynxResult sha256_stripe_mb_init(
    Sha256StripeMbStream* mb,
    const lynx_hash_t&    wire_hash,
    uint64_t              stripe_id,
    uint64_t              generation,
    std::size_t           count,
    std::size_t           k,
    std::size_t           shard_bytes,
    lynx_isa_t            isa) noexcept;

LynxResult sha256_stripe_mb_update(
    Sha256StripeMbStream* mb,
    const uint8_t* const  lane_ptrs[16u],
    std::size_t           len) noexcept;

LynxResult sha256_stripe_mb_final(
    Sha256StripeMbStream* mb,
    lynx_hash_t*          out_digests) noexcept;

LynxResult compute_stripe_digests_batch(
    const lynx_hash_t& wire_hash,
    const uint64_t*    stripe_ids,
    const uint64_t*    generations,
    const lynx_ro_t*   batch_data_shards,
    std::size_t        batch_count,
    std::size_t        k,
    std::size_t        shard_bytes,
    lynx_hash_t*       out_digests,
    lynx_isa_t         isa) noexcept;

LynxResult verify_stripe_digests_batch(
    const lynx_hash_t&      wire_hash,
    const lynx_integrity_t* auths,
    const lynx_ro_t*        batch_data_shards,
    std::size_t             batch_count,
    std::size_t             k,
    std::size_t             shard_bytes,
    bool*                   out_matches,
    lynx_isa_t              isa) noexcept;

/*
 * Full-stripe authentication is checked before reading payloads.
 *   - LYNX_EC_AUTH_PMDS requires LYNX_STRIPE_SHA256 with no leaves.
 *   - Under LYNX_EC_BOUNDED_DISTANCE: accepts NULL auth or validated
 *     LYNX_STRIPE_SHA256 auth (no leaves); rejects LYNX_LEAF_SHA256 or unknown
 *     scheme immediately with LYNX_INVALID_ARGUMENT.
 */
LynxResult validate_ec_auth_preread(
    LynxEcMode              mode,
    const lynx_integrity_t* auth) noexcept;

/*
 * Atomic Verify-Then-Commit (VTC) full-stripe publisher:
 *   1. Enforces validate_ec_auth_preread(mode, auth) BEFORE reading any shard.
 *   2. Validates dimensions, parity_verify (mandatory when n > k), parity_ctx
 *      pointer/length pairing, stray commit_mask bits [n, 256), SHA-256 2^61
 *      length preflight (whenever auth != nullptr), and descriptor sizes/nulls.
 *   3. Validates overflow-safe byte-interval disjointness across every committed
 *      destination caller_shards[i], all other staged sources, all other caller
 *      buffers (both other committed destinations and unchanged survivors), live
 *      metadata arrays, AND parity_ctx (rejecting parity_ctx overlapping ANY
 *      caller shard buffer as well as any committed destination; preserving exact
 *      same-index alias dst[i] == staged[i]; rejecting conflicts with LYNX_OVERLAP).
 *   4. Verifies every non-commit surviving node in `staged_shards` matches
 *      `caller_shards` byte-for-byte (returns LYNX_INTEGRITY_FAILURE under
 *      LYNX_EC_AUTH_PMDS, or LYNX_UNCORRECTABLE under
 *      LYNX_EC_BOUNDED_DISTANCE, with zero caller bytes mutated).
 *   5. Invokes mandatory `parity_verify` callback on `staged_shards[0..n)` to
 *      confirm full-lane syndrome == 0 / parity re-encode BEFORE commit.
 *   6. Whenever `auth != nullptr`, verifies full-stripe "LYNX-STRIPE-V2\0"
 *      SHA-256 EVEN WHEN `syndrome_is_zero == true` (LYNX_INTEGRITY_FAILURE on
 *      mismatch with ZERO caller bytes mutated).
 *   7. Only after every verification passes, commits `commit_mask` shards from
 *      `staged_shards` into `caller_shards` via non-failing memcpy.
 */
LynxResult verify_and_commit_stripe(
    LynxEcMode              mode,
    const lynx_hash_t&      wire_hash,
    const lynx_integrity_t* auth,
    bool                    syndrome_is_zero,
    std::size_t             k,
    std::size_t             n,
    std::size_t             shard_bytes,
    const lynx_ro_t*        staged_shards,
    const lynx_mask_t&      commit_mask,
    const lynx_rw_t*        caller_shards,
    ParityVerifyFn          parity_verify,
    lynx_ro_t               parity_ctx,
    const lynx_exec_t*      exec = nullptr,
    lynx_isa_t              isa  = LYNX_ISA_AUTO) noexcept;

/*
 * Atomic Verify-Then-Commit (VTC) partial-repair leaf publisher:
 * Validates leaf metadata, strict canonical order, overflow-safe cross-buffer &
 * live-metadata disjointness (preserving exact same-index alias dst[i] == staged[i],
 * rejecting any conflicting overlap with LYNX_OVERLAP), and verifies ALL `count`
 * staged leaf payloads against `"LYNX-LEAF-V1\0"` BEFORE copying a single byte
 * to `caller_outputs`. On ANY failure, returns with ZERO caller bytes mutated.
 */
LynxResult verify_and_commit_leaves(
    const lynx_hash_t&      wire_hash,
    const lynx_integrity_t* auth,
    const lynx_range_t*     ranges,
    const lynx_ro_t*        staged_payloads,
    const lynx_rw_t*        caller_outputs,
    std::size_t             count,
    lynx_isa_t              isa = LYNX_ISA_AUTO) noexcept;

} // namespace integrity
} // namespace lynx_internal

#endif /* LYNX_SHA256_HPP */
