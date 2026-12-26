/*
 * sha256_test_helpers.hpp — Multi-buffer batch & streaming SHA-256 test helpers.
 */
#ifndef LYNX_TESTS_INTEGRITY_SHA256_TEST_HELPERS_HPP
#define LYNX_TESTS_INTEGRITY_SHA256_TEST_HELPERS_HPP

#include "integrity/lynx_sha256.hpp"

namespace lynx_internal {
namespace integrity {

LynxResult verify_leaf_digests(
    const lynx_hash_t&      wire_hash,
    const lynx_integrity_t* auth,
    const lynx_range_t*     ranges,
    const lynx_ro_t*        payloads,
    std::size_t             count) noexcept;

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

} // namespace integrity
} // namespace lynx_internal

#endif /* LYNX_TESTS_INTEGRITY_SHA256_TEST_HELPERS_HPP */
