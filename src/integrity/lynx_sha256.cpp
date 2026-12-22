/*
 * lynx_sha256.cpp — FIPS 180-4 SHA-256 and Verify-Then-Commit (VTC).
 * This baseline TU provides scalar compression and runtime dispatch to
 * isolated SIMD multi-buffer, x86 SHA-NI and ARMv8 SHA2 implementations.
 * No hidden allocations, COMDATs or .init_array entries.
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "core/lynx_internal.hpp"
#include "integrity/lynx_sha256.hpp"
#include "integrity/lynx_sha256_constants.hpp"
#include "integrity/lynx_sha256_mb.hpp"

#include <cstring>

namespace lynx_internal {
namespace integrity {

namespace {

constexpr uint64_t kStripeDigestHeaderBytes =
    static_cast<uint64_t>(LYNX_STRIPE_DIGEST_DOMAIN_BYTES) +
    static_cast<uint64_t>(LYNX_HASH_BYTES) + UINT64_C(16); /* 15 + 32 + 16 = 63 */

constexpr uint64_t kLeafDigestHeaderBytes =
    static_cast<uint64_t>(LYNX_LEAF_DIGEST_DOMAIN_BYTES) +
    static_cast<uint64_t>(LYNX_HASH_BYTES) + UINT64_C(36); /* 13 + 32 + 36 = 81 */

inline uint32_t sha_rotr32(uint32_t x, unsigned n) noexcept {
    return static_cast<uint32_t>((x >> n) | (x << (32u - n)));
}

inline uint32_t sha_load_be32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24u) |
           (static_cast<uint32_t>(p[1]) << 16u) |
           (static_cast<uint32_t>(p[2]) << 8u)  |
           static_cast<uint32_t>(p[3]);
}

inline void sha_store_be32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 8u)  & 0xFFu);
    p[3] = static_cast<uint8_t>(v & 0xFFu);
}

inline void sha_store_le32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u)  & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline void sha_store_le64(uint8_t* p, uint64_t v) noexcept {
    for (unsigned i = 0u; i < 8u; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8u * i)) & 0xFFu);
    }
}

inline bool stripe_digest_len_fits(std::size_t k, std::size_t shard_bytes) noexcept {
    if (k == 0u) {
        return false;
    }
    // Preserve the aggregate input bound as well as the per-leaf bound.
    if (static_cast<uint64_t>(shard_bytes) > kSha256MaxBytes - UINT64_C(66)) return false;
    const uint64_t max_shard_bytes =
        (kSha256MaxBytes - kStripeDigestHeaderBytes) / static_cast<uint64_t>(k);
    return static_cast<uint64_t>(shard_bytes) <= max_shard_bytes;
}

void sha256_compress_scalar(uint32_t state[8], const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (unsigned i = 0u; i < 16u; ++i) {
        w[i] = sha_load_be32(block + i * 4u);
    }
    for (unsigned i = 16u; i < 64u; ++i) {
        const uint32_t s0 = sha_rotr32(w[i - 15u], 7u) ^ sha_rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        const uint32_t s1 = sha_rotr32(w[i - 2u], 17u) ^ sha_rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }

    uint32_t a = state[0];
    uint32_t b = state[1];
    uint32_t c = state[2];
    uint32_t d = state[3];
    uint32_t e = state[4];
    uint32_t f = state[5];
    uint32_t g = state[6];
    uint32_t h = state[7];

    for (unsigned i = 0u; i < 64u; ++i) {
        const uint32_t S1   = sha_rotr32(e, 6u) ^ sha_rotr32(e, 11u) ^ sha_rotr32(e, 25u);
        const uint32_t ch   = (e & f) ^ ((~e) & g);
        const uint32_t tmp1 = h + S1 + ch + kSha256K[i] + w[i];
        const uint32_t S0   = sha_rotr32(a, 2u) ^ sha_rotr32(a, 13u) ^ sha_rotr32(a, 22u);
        const uint32_t maj  = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t tmp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + tmp1;
        d = c;
        c = b;
        b = a;
        a = tmp1 + tmp2;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

void sha256_compress(
    uint32_t       state[8],
    const uint8_t* data,
    std::size_t    count = 1u,
    bool           disable_hw = false) noexcept {
#if defined(LYNX_HAS_X86_SHANI)
    if (!disable_hw && x86_has_shani()) {
        sha256_x86_shani(state, data, count);
        return;
    }
#elif defined(LYNX_HAS_ARM_SHA2)
    if (!disable_hw && arm_has_sha2()) {
        sha256_arm_sha2(state, data, count);
        return;
    }
#else
    (void)disable_hw;
#endif
    for (std::size_t i = 0u; i < count; ++i) {
        sha256_compress_scalar(state, data + i * 64u);
    }
}

inline bool mask_has_node(const lynx_mask_t& mask, std::size_t idx) noexcept {
    return (mask.words[idx >> 6u] & (UINT64_C(1) << (idx & 63u))) != 0u;
}

/* Reject any mask bit at positions [n, LYNX_MAX_NODES) without shifting by 64. */
bool mask_has_stray_bits(const lynx_mask_t& mask, std::size_t n) noexcept {
    constexpr std::size_t kMaskWords = sizeof(mask.words) / sizeof(mask.words[0]);
    for (std::size_t w = 0u; w < kMaskWords; ++w) {
        const std::size_t base = w * 64u;
        uint64_t allowed = 0u;
        if (base < n) {
            const std::size_t rem = n - base;
            allowed = (rem >= 64u) ? UINT64_MAX : ((UINT64_C(1) << rem) - UINT64_C(1));
        }
        if ((mask.words[w] & ~allowed) != 0u) {
            return true;
        }
    }
    return false;
}

inline bool range_strictly_after(const lynx_range_t& prev, const lynx_range_t& cur) noexcept {
    if (cur.node > prev.node) {
        return true;
    }
    if (cur.node < prev.node) {
        return false;
    }
    /* Same node: cur must begin at or after prev's end (canonical non-overlapping order). */
    const uint64_t prev_end = prev.off + prev.len;
    return cur.off >= prev_end;
}

/* Shared validator for leaf range + payload used by BOTH compute_leaf_digest & verify_leaf_digests. */
LynxResult validate_leaf_range_and_payload(
    const lynx_range_t& range,
    const void*         payload,
    std::size_t         payload_bytes) noexcept {
    if (range.node >= LYNX_MAX_NODES || range.role != LYNX_STORED) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (range.len == 0u) {
        return LYNX_BAD_SLICE;
    }
    if (range.off > UINT64_MAX - range.len) {
        return LYNX_OVERFLOW;
    }
    if (range.len > kSha256MaxBytes - kLeafDigestHeaderBytes) {
        return LYNX_OVERFLOW;
    }
    /* Validate positive-length null payload as LYNX_INVALID_ARGUMENT BEFORE LYNX_INVALID_SIZE. */
    if (payload_bytes != 0u && payload == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (static_cast<uint64_t>(payload_bytes) != range.len) {
        return LYNX_INVALID_SIZE;
    }
    if (payload == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (reinterpret_cast<std::uintptr_t>(payload) > UINTPTR_MAX - payload_bytes) {
        return LYNX_OVERFLOW;
    }
    return LYNX_SUCCESS;
}

/* Overflow-safe address interval overlap checking for atomic VTC publishers. */
struct AddrSpan {
    std::uintptr_t lo;
    std::uintptr_t hi; /* Half-open [lo, hi); empty iff lo == hi */
};

bool make_addr_span(
    const void* ptr,
    std::size_t count,
    std::size_t elem_size,
    AddrSpan*   out) noexcept {
    if (count == 0u || elem_size == 0u) {
        out->lo = 0u;
        out->hi = 0u;
        return true;
    }
    if (ptr == nullptr) {
        return false;
    }
    if (count > SIZE_MAX / elem_size) {
        return false;
    }
    const std::size_t bytes = count * elem_size;
    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(ptr);
    if (base > UINTPTR_MAX - bytes) {
        return false;
    }
    out->lo = base;
    out->hi = base + bytes;
    return true;
}

inline bool addr_spans_overlap(const AddrSpan& a, const AddrSpan& b) noexcept {
    if (a.lo == a.hi || b.lo == b.hi) {
        return false;
    }
    return a.lo < b.hi && b.lo < a.hi;
}

constexpr uint32_t kSha256InitState[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};

using Sha256MbCompressFn = void (*)(
    uint32_t*            state_flat,
    const uint8_t* const blocks[],
    std::size_t          num_blocks) noexcept;

#if defined(LYNX_HAS_SSSE3_KERNELS)
void wrap_sha256_x4_ssse3(
    uint32_t*            state_flat,
    const uint8_t* const blocks[],
    std::size_t          num_blocks) noexcept {
    sha256_compress_x4_ssse3(reinterpret_cast<uint32_t (*)[4]>(state_flat), blocks, num_blocks);
}
#endif

#if defined(LYNX_HAS_AVX2_KERNELS)
void wrap_sha256_x8_avx2(
    uint32_t*            state_flat,
    const uint8_t* const blocks[],
    std::size_t          num_blocks) noexcept {
    sha256_compress_x8_avx2(reinterpret_cast<uint32_t (*)[8]>(state_flat), blocks, num_blocks);
}
#endif

#if defined(LYNX_HAS_AVX512_KERNELS)
void wrap_sha256_x16_avx512(
    uint32_t*            state_flat,
    const uint8_t* const blocks[],
    std::size_t          num_blocks) noexcept {
    sha256_compress_x16_avx512(reinterpret_cast<uint32_t (*)[16]>(state_flat), blocks, num_blocks);
}
#endif

#if defined(LYNX_HAS_NEON_KERNELS)
void wrap_sha256_x4_neon(
    uint32_t*            state_flat,
    const uint8_t* const blocks[],
    std::size_t          num_blocks) noexcept {
    sha256_compress_x4_neon(reinterpret_cast<uint32_t (*)[4]>(state_flat), blocks, num_blocks);
}
#endif

#if defined(LYNX_HAS_WASM_SIMD128_KERNELS)
void wrap_sha256_x4_wasm_simd128(
    uint32_t*            state_flat,
    const uint8_t* const blocks[],
    std::size_t          num_blocks) noexcept {
    sha256_compress_x4_wasm_simd128(reinterpret_cast<uint32_t (*)[4]>(state_flat), blocks, num_blocks);
}
#endif

bool select_sha256_mb_backend(
    lynx_isa_t          requested_isa,
    std::size_t*        out_lanes,
    Sha256MbCompressFn* out_fn) noexcept {
    lynx_isa_t isa = requested_isa;
    if (isa == LYNX_ISA_AUTO) {
        isa = active_kernel_table().isa;
    } else if (!isa_is_supported(isa)) {
        return false;
    }

    switch (isa) {
#if defined(LYNX_HAS_AVX512_KERNELS)
        case LYNX_ISA_AVX512:
        case LYNX_ISA_AVX512_GFNI:
            *out_lanes = 16u;
            *out_fn    = &wrap_sha256_x16_avx512;
            return true;
#endif
#if defined(LYNX_HAS_AVX2_KERNELS)
        case LYNX_ISA_AVX2:
        case LYNX_ISA_AVX2_GFNI:
            *out_lanes = 8u;
            *out_fn    = &wrap_sha256_x8_avx2;
            return true;
#endif
#if defined(LYNX_HAS_SSSE3_KERNELS)
        case LYNX_ISA_SSSE3:
            *out_lanes = 4u;
            *out_fn    = &wrap_sha256_x4_ssse3;
            return true;
#endif
#if defined(LYNX_HAS_NEON_KERNELS)
        case LYNX_ISA_NEON:
            *out_lanes = 4u;
            *out_fn    = &wrap_sha256_x4_neon;
#if defined(LYNX_HAS_ARM_SHA2)
            if (arm_has_sha2()) *out_fn = &sha256_x4_arm_sha2;
#endif
            return true;
#endif
#if defined(LYNX_HAS_WASM_SIMD128_KERNELS)
        case LYNX_ISA_WASM_SIMD128:
            *out_lanes = 4u;
            *out_fn    = &wrap_sha256_x4_wasm_simd128;
            return true;
#endif
        case LYNX_ISA_SCALAR:
            *out_lanes = 1u;
            *out_fn    = nullptr;
            return true;
        default:
            return false;
    }
}

void build_leaf_header_bytes(
    const lynx_hash_t&  wire_hash,
    uint64_t            stripe_id,
    uint64_t            leaf_generation,
    const lynx_range_t& range,
    uint8_t             out_hdr[81]) noexcept {
    std::memcpy(out_hdr, LYNX_LEAF_DIGEST_DOMAIN, LYNX_LEAF_DIGEST_DOMAIN_BYTES);
    std::memcpy(out_hdr + 13u, wire_hash.bytes, LYNX_HASH_BYTES);
    sha_store_le64(out_hdr + 45u, stripe_id);
    sha_store_le64(out_hdr + 53u, leaf_generation);
    sha_store_le32(out_hdr + 61u, range.node);
    sha_store_le64(out_hdr + 65u, range.off);
    sha_store_le64(out_hdr + 73u, range.len);
}

void build_shard_header(const lynx_hash_t& wire, uint64_t stripe_id, uint64_t generation,
                        uint32_t index, uint8_t hdr[66]) noexcept {
    std::memcpy(hdr, LYNX_SHARD_DIGEST_DOMAIN, LYNX_SHARD_DIGEST_DOMAIN_BYTES);
    std::memcpy(hdr + 14u, wire.bytes, LYNX_HASH_BYTES);
    sha_store_le64(hdr + 46u, stripe_id);
    sha_store_le64(hdr + 54u, generation);
    sha_store_le32(hdr + 62u, index);
}

// Hash independent messages with either range (81 B) or data shard (66 B) headers.
template <std::size_t MaxLanes = 16u>
LYNX_NOINLINE void hash_segmented_chunk_mb(
    std::size_t         lanes,
    std::size_t         active,
    Sha256MbCompressFn  compress_fn,
    std::size_t         hdr_len,
    const uint8_t     (*hdrs)[81],
    const lynx_ro_t*    segs,
    std::size_t         seg_count,
    std::size_t         seg_stride,
    lynx_hash_t*        out_digests) noexcept {
    static_assert(MaxLanes >= 2u && MaxLanes <= 16u, "MaxLanes out of range");
    if (lanes > MaxLanes || active > lanes) {
        return;
    }
    alignas(64) uint32_t st[8u * MaxLanes];
    alignas(64) uint8_t  lane_buf[MaxLanes][64u];
    alignas(64) uint8_t  dummy_blk[64u]{};

    uint8_t     buf_len[MaxLanes]{};
    std::size_t seg_idx[MaxLanes]{};
    std::size_t seg_off[MaxLanes]{};
    uint64_t    total_bytes[MaxLanes]{};
    bool        padded_0x80[MaxLanes]{};
    bool        done[MaxLanes]{};

    for (std::size_t r = 0u; r < 8u; ++r) {
        for (std::size_t l = 0u; l < lanes; ++l) {
            st[r * lanes + l] = kSha256InitState[r];
        }
    }
    for (std::size_t l = 0u; l < lanes; ++l) {
        done[l] = (l >= active);
    }

    for (std::size_t l = 0u; l < active; ++l) {
        uint64_t tot = static_cast<uint64_t>(hdr_len);
        for (std::size_t s = 0u; s < seg_count; ++s) {
            tot += static_cast<uint64_t>(segs[l * seg_stride + s].bytes);
        }
        total_bytes[l] = tot;
    }

    const uint8_t* blk_ptrs[MaxLanes]{};
    // All V2 shard headers differ only at the index. Materialize their
    // first blocks directly in lane_buf and reuse it for the payload.
    const bool shard = hdr_len == 66u;
    for (std::size_t l = 0; l < lanes; ++l) {
        if (shard) {
            std::memcpy(lane_buf[l], hdrs[0], 64u);
            // LYNX_MAX_NODES <= 256, so the other three index bytes are 0.
            static_assert(LYNX_MAX_NODES <= 256);
            lane_buf[l][62] = static_cast<uint8_t>(hdrs[0][62] + l);
            blk_ptrs[l] = lane_buf[l];
        } else {
            blk_ptrs[l] = hdrs[l < active ? l : 0u];
        }
    }
    compress_fn(st, blk_ptrs, 1u);
    const std::size_t rem_hdr = hdr_len - 64u;
    for (std::size_t l = 0; l < active; ++l) {
        std::memcpy(lane_buf[l], hdrs[shard ? 0u : l] + 64u, rem_hdr);
        buf_len[l] = static_cast<uint8_t>(rem_hdr);
    }

    for (;;) {
        std::size_t ref_lane = lanes;
        for (std::size_t l = 0u; l < active; ++l) {
            if (done[l]) {
                continue;
            }
            while (seg_idx[l] < seg_count &&
                   seg_off[l] >= segs[l * seg_stride + seg_idx[l]].bytes) {
                ++seg_idx[l];
                seg_off[l] = 0u;
            }
            if (ref_lane == lanes) {
                ref_lane = l;
            }
        }
        if (ref_lane == lanes) {
            break; /* All active lanes finalized! */
        }

        /* Check zero-copy multi-block direct-pointer fastpath across all unfinished lanes. */
        bool can_bulk = true;
        std::size_t min_blocks = SIZE_MAX;
        for (std::size_t l = 0u; l < active; ++l) {
            if (done[l]) {
                continue;
            }
            if (buf_len[l] != 0u || seg_idx[l] >= seg_count) {
                can_bulk = false;
                break;
            }
            const std::size_t rem = segs[l * seg_stride + seg_idx[l]].bytes - seg_off[l];
            if (rem < 64u) {
                can_bulk = false;
                break;
            }
            const std::size_t nblk = rem / 64u;
            if (nblk < min_blocks) {
                min_blocks = nblk;
            }
        }

        if (can_bulk && min_blocks > 0u && min_blocks != SIZE_MAX) {
            const uint8_t* ref_ptr =
                static_cast<const uint8_t*>(segs[ref_lane * seg_stride + seg_idx[ref_lane]].data) +
                seg_off[ref_lane];

            for (std::size_t l = 0u; l < lanes; ++l) {
                if (l < active && !done[l]) {
                    blk_ptrs[l] =
                        static_cast<const uint8_t*>(segs[l * seg_stride + seg_idx[l]].data) +
                        seg_off[l];
                } else {
                    blk_ptrs[l] = ref_ptr; /* Guaranteed >= min_blocks * 64 readable bytes! */
                }
            }

            compress_fn(st, blk_ptrs, min_blocks);

            const std::size_t adv = min_blocks * 64u;
            for (std::size_t l = 0u; l < active; ++l) {
                if (!done[l]) {
                    seg_off[l] += adv;
                }
            }
            continue;
        }

        /* Single-block boundary / FIPS 180-4 padding step. */
        bool will_finish[MaxLanes]{};

        for (std::size_t l = 0u; l < lanes; ++l) {
            if (l >= active || done[l]) {
                blk_ptrs[l] = dummy_blk;
                continue;
            }

            while (buf_len[l] < 64u && seg_idx[l] < seg_count) {
                const lynx_ro_t& cur_seg = segs[l * seg_stride + seg_idx[l]];
                if (seg_off[l] >= cur_seg.bytes) {
                    ++seg_idx[l];
                    seg_off[l] = 0u;
                    continue;
                }
                const std::size_t avail = cur_seg.bytes - seg_off[l];
                const std::size_t space = 64u - buf_len[l];
                const std::size_t take  = (avail < space) ? avail : space;
                std::memcpy(
                    lane_buf[l] + buf_len[l],
                    static_cast<const uint8_t*>(cur_seg.data) + seg_off[l],
                    take);
                buf_len[l] = static_cast<uint8_t>(buf_len[l] + take);
                seg_off[l] += take;
                if (seg_off[l] == cur_seg.bytes) {
                    ++seg_idx[l];
                    seg_off[l] = 0u;
                }
            }

            if (buf_len[l] == 64u) {
                buf_len[l] = 0u;
            } else {
                if (!padded_0x80[l]) {
                    lane_buf[l][buf_len[l]++] = 0x80u;
                    padded_0x80[l] = true;
                }
                if (buf_len[l] > 56u) {
                    std::memset(lane_buf[l] + buf_len[l], 0, 64u - buf_len[l]);
                    buf_len[l] = 0u;
                } else {
                    std::memset(lane_buf[l] + buf_len[l], 0, 56u - buf_len[l]);
                    const uint64_t bit_len = total_bytes[l] << 3u;
                    sha_store_be32(lane_buf[l] + 56u, static_cast<uint32_t>(bit_len >> 32u));
                    sha_store_be32(lane_buf[l] + 60u, static_cast<uint32_t>(bit_len & 0xFFFFFFFFu));
                    buf_len[l]     = 0u;
                    will_finish[l] = true;
                }
            }
            blk_ptrs[l] = lane_buf[l];
        }

        compress_fn(st, blk_ptrs, 1u);

        for (std::size_t l = 0u; l < active; ++l) {
            if (will_finish[l]) {
                for (unsigned r = 0u; r < 8u; ++r) {
                    sha_store_be32(out_digests[l].bytes + r * 4u, st[r * lanes + l]);
                }
                done[l] = true;
            }
        }
    }
}

} // namespace

void sha256_init(Sha256Ctx* ctx) noexcept {
    if (ctx == nullptr) {
        return;
    }
    ctx->state[0] = 0x6A09E667u;
    ctx->state[1] = 0xBB67AE85u;
    ctx->state[2] = 0x3C6EF372u;
    ctx->state[3] = 0xA54FF53Au;
    ctx->state[4] = 0x510E527Fu;
    ctx->state[5] = 0x9B05688Cu;
    ctx->state[6] = 0x1F83D9ABu;
    ctx->state[7] = 0x5BE0CD19u;
    ctx->total_bytes = 0u;
    ctx->block_len   = 0u;
    ctx->overflow    = false;
    ctx->disable_hw  = false;
    std::memset(ctx->block, 0, sizeof(ctx->block));
}

bool sha256_update_checked(Sha256Ctx* ctx, const void* data, std::size_t len) noexcept {
    if (ctx == nullptr || ctx->overflow) {
        return false;
    }
    if (ctx->total_bytes > kSha256MaxBytes) {
        ctx->overflow = true;
        return false;
    }
    if (len == 0u) {
        return true;
    }
    if (data == nullptr) {
        return false;
    }
    const uint64_t len64 = static_cast<uint64_t>(len);
    if (len64 > kSha256MaxBytes - ctx->total_bytes) {
        ctx->overflow = true;
        return false;
    }
    const auto* p = static_cast<const uint8_t*>(data);
    ctx->total_bytes += len64;

    if (ctx->block_len > 0u) {
        const std::size_t space = 64u - ctx->block_len;
        const std::size_t take  = (len < space) ? len : space;
        std::memcpy(ctx->block + ctx->block_len, p, take);
        ctx->block_len += take;
        p += take;
        len -= take;
        if (ctx->block_len == 64u) {
            sha256_compress(ctx->state, ctx->block, 1u, ctx->disable_hw);
            ctx->block_len = 0u;
        }
    }

    if (len >= 64u) {
        sha256_compress(ctx->state, p, len / 64u, ctx->disable_hw);
        p += len - len % 64u;
        len %= 64u;
    }

    if (len > 0u) {
        std::memcpy(ctx->block, p, len);
        ctx->block_len = len;
    }
    return true;
}

bool sha256_final_checked(Sha256Ctx* ctx, uint8_t out[LYNX_HASH_BYTES]) noexcept {
    if (ctx == nullptr || out == nullptr || ctx->overflow || ctx->total_bytes > kSha256MaxBytes) {
        return false;
    }
    const uint64_t bit_len = ctx->total_bytes << 3u;
    ctx->block[ctx->block_len++] = 0x80u;
    if (ctx->block_len > 56u) {
        std::memset(ctx->block + ctx->block_len, 0, 64u - ctx->block_len);
        sha256_compress(ctx->state, ctx->block, 1u, ctx->disable_hw);
        ctx->block_len = 0u;
    }
    std::memset(ctx->block + ctx->block_len, 0, 56u - ctx->block_len);
    sha_store_be32(ctx->block + 56u, static_cast<uint32_t>(bit_len >> 32u));
    sha_store_be32(ctx->block + 60u, static_cast<uint32_t>(bit_len & 0xFFFFFFFFu));
    sha256_compress(ctx->state, ctx->block, 1u, ctx->disable_hw);

    for (unsigned i = 0u; i < 8u; ++i) {
        sha_store_be32(out + i * 4u, ctx->state[i]);
    }
    ctx->block_len = 0u;
    return true;
}

void sha256_update(Sha256Ctx* ctx, const void* data, std::size_t len) noexcept {
    (void)sha256_update_checked(ctx, data, len);
}

void sha256_final(Sha256Ctx* ctx, uint8_t out[LYNX_HASH_BYTES]) noexcept {
    (void)sha256_final_checked(ctx, out);
}

bool sha256_oneshot(const void* data, std::size_t len, uint8_t out[LYNX_HASH_BYTES]) noexcept {
    if (out == nullptr) {
        return false;
    }
    Sha256Ctx ctx{};
    sha256_init(&ctx);
    return sha256_update_checked(&ctx, data, len) &&
           sha256_final_checked(&ctx, out);
}

bool digest_equal_ct(
    const uint8_t a[LYNX_HASH_BYTES],
    const uint8_t b[LYNX_HASH_BYTES]) noexcept {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    volatile uint32_t diff = 0u;
    for (std::size_t i = 0u; i < LYNX_HASH_BYTES; ++i) {
        diff = static_cast<uint32_t>(diff | static_cast<uint32_t>(a[i] ^ b[i]));
    }
    return diff == 0u;
}

void stripe_digest_begin(
    Sha256Ctx*         ctx,
    const lynx_hash_t& wire_hash,
    uint64_t           stripe_id,
    uint64_t           generation) noexcept {
    if (ctx == nullptr) {
        return;
    }
    uint8_t meta[16];
    sha_store_le64(meta + 0u, stripe_id);
    sha_store_le64(meta + 8u, generation);
    sha256_init(ctx);
    (void)sha256_update_checked(ctx, LYNX_STRIPE_DIGEST_DOMAIN, LYNX_STRIPE_DIGEST_DOMAIN_BYTES);
    (void)sha256_update_checked(ctx, wire_hash.bytes, LYNX_HASH_BYTES);
    (void)sha256_update_checked(ctx, meta, sizeof(meta));
}

void shard_digest_begin(Sha256Ctx* ctx, const lynx_hash_t& wire, uint64_t id,
                        uint64_t gen, uint32_t index, bool disable_hw) noexcept {
    uint8_t hdr[66];
    build_shard_header(wire, id, gen, index, hdr);
    sha256_init(ctx);
    ctx->disable_hw = disable_hw;
    sha256_update(ctx, hdr, sizeof(hdr));
}

namespace {
struct ShardHashJob {
    const lynx_hash_t& wire;
    uint64_t id, gen;
    const lynx_ro_t* data;
    lynx_hash_t* hashes;
    std::size_t offset, lanes;
    Sha256MbCompressFn compress;
    bool scalar;
    bool prefer_sha;
};

template <std::size_t Width>
LYNX_NOINLINE void hash_shard_group(const ShardHashJob& job, std::size_t first,
                                    std::size_t count, Sha256MbCompressFn fn) noexcept {
    uint8_t headers[1][81];
    build_shard_header(job.wire, job.id, job.gen, static_cast<uint32_t>(job.offset + first), headers[0]);
    hash_segmented_chunk_mb<Width>(Width, count, fn, 66u, headers,
                                   job.data + first, 1u, 1u, job.hashes + first);
}

void LYNX_CALL hash_shards(void* arg, uint32_t, std::size_t first, std::size_t end) noexcept {
    const auto& job = *static_cast<const ShardHashJob*>(arg);
    while (first < end) {
        const std::size_t left = end - first;
#if defined(LYNX_HAS_X86_SHANI)
        // Prefer two interleaved SHA-NI streams to a mostly empty vector.
        if (job.prefer_sha && left >= 2u && (job.lanes < 16u || left < 13u) && x86_has_shani()) {
            hash_shard_group<2u>(job, first, 2u, &sha256_x2_x86_shani);
            first += 2u;
            continue;
        }
#endif
        const std::size_t count = left < job.lanes ? left : job.lanes;
        if (count == 1u) {
            Sha256Ctx leaf;
            shard_digest_begin(&leaf, job.wire, job.id, job.gen,
                               static_cast<uint32_t>(job.offset + first), job.scalar);
            sha256_update(&leaf, job.data[first].data, job.data[first].bytes);
            sha256_final(&leaf, job.hashes[first].bytes);
        } else if (job.lanes == 16u) {
            hash_shard_group<16u>(job, first, count, job.compress);
        } else if (job.lanes == 8u) {
            hash_shard_group<8u>(job, first, count, job.compress);
        } else {
            hash_shard_group<4u>(job, first, count, job.compress);
        }
        first += count;
    }
}
} // namespace

LynxResult compute_stripe_digest(
    const lynx_hash_t& wire_hash,
    uint64_t           stripe_id,
    uint64_t           generation,
    const lynx_ro_t*   data_shards,
    std::size_t        k,
    std::size_t        shard_bytes,
    lynx_hash_t*       out_digest,
    lynx_isa_t         isa,
    const lynx_exec_t* exec) noexcept {
    if (out_digest == nullptr || data_shards == nullptr || k == 0u || k > LYNX_MAX_NODES) {
        return LYNX_INVALID_ARGUMENT;
    }
    /* Preflight SHA-256 2^61-byte message limit BEFORE reading any payload byte. */
    if (!stripe_digest_len_fits(k, shard_bytes)) {
        return LYNX_OVERFLOW;
    }
    for (std::size_t i = 0u; i < k; ++i) {
        if (data_shards[i].bytes != 0u && data_shards[i].data == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (data_shards[i].bytes != shard_bytes) {
            return LYNX_INVALID_SIZE;
        }
    }

    Sha256MbCompressFn fn = nullptr;
    std::size_t lanes = 0;
    if (!select_sha256_mb_backend(isa, &lanes, &fn)) return LYNX_PLATFORM_UNSUPPORTED;
    Sha256Ctx root;
    stripe_digest_begin(&root, wire_hash, stripe_id, generation);
    root.disable_hw = isa == LYNX_ISA_SCALAR;
    // Bound stack use even for large LRC geometries. Workers write disjoint
    // slots and the synchronous join precedes the ordered fold into the root.
    constexpr std::size_t chunk = 32u;
    lynx_hash_t hashes[chunk];
    for (std::size_t base = 0; base < k; base += chunk) {
        const std::size_t count = k - base < chunk ? k - base : chunk;
        ShardHashJob job{wire_hash, stripe_id, generation, data_shards + base,
                         hashes, base, lanes, fn, root.disable_hw,
                         isa == LYNX_ISA_AUTO || lanes == 16u};
        if (exec && exec->workers > 1u && exec->parallel_for) {
            exec->parallel_for(exec->ctx, exec->workers, count, hash_shards, &job);
        } else {
            hash_shards(&job, 0u, 0u, count);
        }
        sha256_update(&root, hashes, count * sizeof(lynx_hash_t));
    }
    sha256_final(&root, out_digest->bytes);
    return LYNX_SUCCESS;
}

LynxResult verify_stripe_digest(
    const lynx_hash_t&      wire_hash,
    const lynx_integrity_t* auth,
    const lynx_ro_t*        data_shards,
    std::size_t             k,
    std::size_t             shard_bytes,
    const lynx_exec_t*      exec) noexcept {
    if (auth == nullptr) {
        return LYNX_AUTH_REQUIRED;
    }
    if (auth->scheme != LYNX_STRIPE_SHA256) {
        return LYNX_AUTH_REQUIRED;
    }
    if (auth->leaves != nullptr || auth->leaf_count != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }

    lynx_hash_t computed{};
    const LynxResult rc = compute_stripe_digest(
        wire_hash, auth->stripe_id, auth->generation,
        data_shards, k, shard_bytes, &computed, LYNX_ISA_AUTO, exec);
    if (rc != LYNX_SUCCESS) {
        return rc;
    }
    return digest_equal_ct(computed.bytes, auth->expected_digest.bytes)
        ? LYNX_SUCCESS
        : LYNX_INTEGRITY_FAILURE;
}

void leaf_digest_begin(
    Sha256Ctx*          ctx,
    const lynx_hash_t&  wire_hash,
    uint64_t            stripe_id,
    uint64_t            leaf_generation,
    const lynx_range_t& range) noexcept {
    if (ctx == nullptr) {
        return;
    }
    uint8_t meta[36];
    sha_store_le64(meta + 0u,  stripe_id);
    sha_store_le64(meta + 8u,  leaf_generation);
    sha_store_le32(meta + 16u, range.node);
    sha_store_le64(meta + 20u, range.off);
    sha_store_le64(meta + 28u, range.len);
    sha256_init(ctx);
    (void)sha256_update_checked(ctx, LYNX_LEAF_DIGEST_DOMAIN, LYNX_LEAF_DIGEST_DOMAIN_BYTES);
    (void)sha256_update_checked(ctx, wire_hash.bytes, LYNX_HASH_BYTES);
    (void)sha256_update_checked(ctx, meta, sizeof(meta));
}

LynxResult compute_leaf_digest(
    const lynx_hash_t&  wire_hash,
    uint64_t            stripe_id,
    uint64_t            leaf_generation,
    const lynx_range_t& range,
    const void*         payload,
    std::size_t         payload_bytes,
    lynx_hash_t*        out_digest) noexcept {
    if (out_digest == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const LynxResult valid_rc = validate_leaf_range_and_payload(range, payload, payload_bytes);
    if (valid_rc != LYNX_SUCCESS) {
        return valid_rc;
    }

    Sha256Ctx ctx{};
    leaf_digest_begin(&ctx, wire_hash, stripe_id, leaf_generation, range);
    if (!sha256_update_checked(&ctx, payload, payload_bytes) ||
        !sha256_final_checked(&ctx, out_digest->bytes)) {
        return LYNX_OVERFLOW;
    }
    return LYNX_SUCCESS;
}

namespace {

LynxResult compute_leaf_digest_with_hw_policy(
    const lynx_hash_t&  wire_hash,
    uint64_t            stripe_id,
    uint64_t            leaf_generation,
    const lynx_range_t& range,
    const void*         payload,
    std::size_t         payload_bytes,
    lynx_hash_t*        out_digest,
    bool                disable_hw) noexcept {
    if (!disable_hw) {
        return compute_leaf_digest(
            wire_hash, stripe_id, leaf_generation, range, payload, payload_bytes, out_digest);
    }
    if (out_digest == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const LynxResult valid_rc = validate_leaf_range_and_payload(range, payload, payload_bytes);
    if (valid_rc != LYNX_SUCCESS) {
        return valid_rc;
    }
    Sha256Ctx ctx{};
    sha256_init(&ctx);
    ctx.disable_hw = true;
    uint8_t meta[36];
    sha_store_le64(meta + 0u,  stripe_id);
    sha_store_le64(meta + 8u,  leaf_generation);
    sha_store_le32(meta + 16u, range.node);
    sha_store_le64(meta + 20u, range.off);
    sha_store_le64(meta + 28u, range.len);
    (void)sha256_update_checked(&ctx, LYNX_LEAF_DIGEST_DOMAIN, LYNX_LEAF_DIGEST_DOMAIN_BYTES);
    (void)sha256_update_checked(&ctx, wire_hash.bytes, LYNX_HASH_BYTES);
    (void)sha256_update_checked(&ctx, meta, sizeof(meta));
    if (!sha256_update_checked(&ctx, payload, payload_bytes) ||
        !sha256_final_checked(&ctx, out_digest->bytes)) {
        return LYNX_OVERFLOW;
    }
    return LYNX_SUCCESS;
}

template <std::size_t MaxLanes>
LYNX_NOINLINE LynxResult compute_leaf_digests_mb(
    const lynx_hash_t&  wire_hash,
    uint64_t            stripe_id,
    const uint64_t*     leaf_generations,
    const lynx_range_t* ranges,
    const lynx_ro_t*    payloads,
    std::size_t         count,
    std::size_t         lanes,
    Sha256MbCompressFn  compress_fn,
    lynx_hash_t*        out_digests) noexcept {
    for (std::size_t base = 0u; base < count; base += lanes) {
        const std::size_t active = ((count - base) < lanes) ? (count - base) : lanes;
        alignas(64) uint8_t hdrs[MaxLanes][81u]{};
        for (std::size_t l = 0u; l < active; ++l) {
            build_leaf_header_bytes(
                wire_hash, stripe_id, leaf_generations[base + l], ranges[base + l], hdrs[l]);
        }
        hash_segmented_chunk_mb<MaxLanes>(
            lanes, active, compress_fn, 81u, hdrs,
            payloads + base, 1u, 1u, out_digests + base);
    }
    return LYNX_SUCCESS;
}

#if defined(LYNX_HAS_X86_SHANI)
LYNX_NOINLINE LynxResult compute_leaf_digests_x86_shani(
    const lynx_hash_t&  wire_hash,
    uint64_t            stripe_id,
    const uint64_t*     leaf_generations,
    const lynx_range_t* ranges,
    const lynx_ro_t*    payloads,
    std::size_t         count,
    std::size_t         lanes,
    Sha256MbCompressFn  compress_fn,
    lynx_hash_t*        out_digests) noexcept {
    std::size_t base = 0u;
    if (lanes == 16u && count >= 13u) {
        const std::size_t full16 = (count / 16u) * 16u;
        const std::size_t tail   = count - full16;
        const std::size_t mb_cnt = (tail >= 13u) ? count : full16;
        if (mb_cnt > 0u) {
            const LynxResult rc = compute_leaf_digests_mb<16u>(
                wire_hash, stripe_id, leaf_generations, ranges, payloads,
                mb_cnt, 16u, compress_fn, out_digests);
            if (rc != LYNX_SUCCESS) {
                return rc;
            }
            base = mb_cnt;
        }
    }
    while ((count - base) >= 2u) {
        alignas(64) uint8_t hdrs2[2u][81u]{};
        build_leaf_header_bytes(
            wire_hash, stripe_id, leaf_generations[base + 0u], ranges[base + 0u], hdrs2[0u]);
        build_leaf_header_bytes(
            wire_hash, stripe_id, leaf_generations[base + 1u], ranges[base + 1u], hdrs2[1u]);
        hash_segmented_chunk_mb<2u>(
            2u, 2u, &sha256_x2_x86_shani, 81u, hdrs2,
            payloads + base, 1u, 1u, out_digests + base);
        base += 2u;
    }
    if (base < count) {
        const LynxResult rc = compute_leaf_digest_with_hw_policy(
            wire_hash, stripe_id, leaf_generations[base], ranges[base],
            payloads[base].data, payloads[base].bytes, &out_digests[base], false);
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
    }
    return LYNX_SUCCESS;
}
#endif

} // namespace

LynxResult compute_leaf_digests_batch(
    const lynx_hash_t&  wire_hash,
    uint64_t            stripe_id,
    const uint64_t*     leaf_generations,
    const lynx_range_t* ranges,
    const lynx_ro_t*    payloads,
    std::size_t         count,
    lynx_hash_t*        out_digests,
    lynx_isa_t          isa) noexcept {
    if (count == 0u || leaf_generations == nullptr || ranges == nullptr ||
        payloads == nullptr || out_digests == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    AddrSpan wire_span{};
    AddrSpan gens_span{};
    AddrSpan ranges_span{};
    AddrSpan payloads_span{};
    AddrSpan out_span{};
    if (!make_addr_span(&wire_hash, 1u, sizeof(lynx_hash_t), &wire_span) ||
        !make_addr_span(leaf_generations, count, sizeof(uint64_t), &gens_span) ||
        !make_addr_span(ranges, count, sizeof(lynx_range_t), &ranges_span) ||
        !make_addr_span(payloads, count, sizeof(lynx_ro_t), &payloads_span) ||
        !make_addr_span(out_digests, count, sizeof(lynx_hash_t), &out_span)) {
        return LYNX_OVERFLOW;
    }
    for (std::size_t i = 0u; i < count; ++i) {
        const LynxResult valid_rc =
            validate_leaf_range_and_payload(ranges[i], payloads[i].data, payloads[i].bytes);
        if (valid_rc != LYNX_SUCCESS) {
            return valid_rc;
        }
    }
    if (addr_spans_overlap(out_span, wire_span) ||
        addr_spans_overlap(out_span, gens_span) ||
        addr_spans_overlap(out_span, ranges_span) ||
        addr_spans_overlap(out_span, payloads_span)) {
        return LYNX_OVERLAP;
    }
    for (std::size_t i = 0u; i < count; ++i) {
        AddrSpan pl_span{};
        if (!make_addr_span(payloads[i].data, payloads[i].bytes, 1u, &pl_span)) {
            return LYNX_OVERFLOW;
        }
        if (addr_spans_overlap(out_span, pl_span)) {
            return LYNX_OVERLAP;
        }
    }

    std::size_t lanes = 1u;
    Sha256MbCompressFn compress_fn = nullptr;
    if (!select_sha256_mb_backend(isa, &lanes, &compress_fn)) {
        return LYNX_PLATFORM_UNSUPPORTED;
    }

    if (lanes <= 1u || compress_fn == nullptr || count == 1u) {
        const bool disable_hw = (isa == LYNX_ISA_SCALAR);
        for (std::size_t i = 0u; i < count; ++i) {
            const LynxResult rc = compute_leaf_digest_with_hw_policy(
                wire_hash, stripe_id, leaf_generations[i], ranges[i],
                payloads[i].data, payloads[i].bytes, &out_digests[i], disable_hw);
            if (rc != LYNX_SUCCESS) {
                return rc;
            }
        }
        return LYNX_SUCCESS;
    }

#if defined(LYNX_HAS_X86_SHANI)
    if (isa == LYNX_ISA_AUTO && x86_has_shani()) {
        return compute_leaf_digests_x86_shani(
            wire_hash, stripe_id, leaf_generations, ranges, payloads,
            count, lanes, compress_fn, out_digests);
    }
#endif

    if (lanes <= 4u) {
        return compute_leaf_digests_mb<4u>(
            wire_hash, stripe_id, leaf_generations, ranges, payloads,
            count, lanes, compress_fn, out_digests);
    }
    if (lanes <= 8u) {
        return compute_leaf_digests_mb<8u>(
            wire_hash, stripe_id, leaf_generations, ranges, payloads,
            count, lanes, compress_fn, out_digests);
    }
    return compute_leaf_digests_mb<16u>(
        wire_hash, stripe_id, leaf_generations, ranges, payloads,
        count, lanes, compress_fn, out_digests);
}


// All stripes in this stream share the same domain and shard index.
// Compress the common first block only once, then broadcast its state.
static void begin_stream_shard(Sha256StripeMbStream* mb) noexcept {
    Sha256Ctx leaf;
    shard_digest_begin(&leaf, mb->wire_hash, mb->stripe_id, mb->generation,
                       static_cast<uint32_t>(mb->index), mb->roots[0].disable_hw);
    mb->sticky_err = LYNX_SUCCESS;
    mb->total_bytes = leaf.total_bytes;
    mb->expected_total_bytes = leaf.total_bytes + mb->shard_bytes;
    mb->buf_len = leaf.block_len;
    if (mb->use_scalar) {
        for (std::size_t b = 0; b < mb->count; ++b) mb->scalar_ctx[b] = leaf;
    } else {
        for (std::size_t b = 0; b < mb->count; ++b) {
            std::memcpy(mb->lane_buf[b], leaf.block, leaf.block_len);
        }
        const std::size_t groups = (mb->count + mb->lanes - 1u) >> mb->lane_shift;
        for (std::size_t g = 0; g < groups; ++g)
            for (std::size_t r = 0; r < 8u; ++r)
                for (std::size_t l = 0; l < mb->lanes; ++l)
                    mb->st[g][r * mb->lanes + l] = leaf.state[r];
    }
}

LynxResult sha256_stripe_mb_init(
    Sha256StripeMbStream* mb,
    const lynx_hash_t&    wire_hash,
    uint64_t              stripe_id,
    uint64_t              generation,
    std::size_t           count,
    std::size_t           k,
    std::size_t           shard_bytes,
    lynx_isa_t            isa) noexcept {
    if (mb == nullptr || count == 0u || count > 16u || k == 0u || k > LYNX_MAX_NODES) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!stripe_digest_len_fits(k, shard_bytes)) {
        return LYNX_OVERFLOW;
    }
    std::size_t lanes = 1u;
    Sha256MbCompressFn compress_fn = nullptr;
    if (!select_sha256_mb_backend(isa, &lanes, &compress_fn)) {
        return LYNX_PLATFORM_UNSUPPORTED;
    }

    std::size_t lane_shift = 0u;
    if (lanes == 4u) lane_shift = 2u;
    else if (lanes == 8u) lane_shift = 3u;
    else if (lanes == 16u) lane_shift = 4u;

    mb->wire_hash = wire_hash;
    mb->stripe_id = stripe_id;
    mb->generation = generation;
    mb->index = 0;
    mb->k = k;
    mb->shard_bytes = shard_bytes;
    mb->compress_fn = compress_fn;
    mb->lanes = lanes;
    mb->lane_shift = lane_shift;
    mb->count = count;
    mb->use_scalar = lane_shift == 0u || count == 1u;
    for (std::size_t b = 0; b < count; ++b) {
        stripe_digest_begin(&mb->roots[b], wire_hash, stripe_id, generation);
        mb->roots[b].disable_hw = isa == LYNX_ISA_SCALAR;
    }
    begin_stream_shard(mb);
    return LYNX_SUCCESS;
}

static LynxResult finish_stream_shard(Sha256StripeMbStream*) noexcept;
static LynxResult update_stream_shard(Sha256StripeMbStream*, const uint8_t* const*, std::size_t) noexcept;

LynxResult sha256_stripe_mb_update(
    Sha256StripeMbStream* mb,
    const uint8_t* const  lane_ptrs[16u],
    std::size_t           len) noexcept {
    if (mb == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (mb->sticky_err != LYNX_SUCCESS) {
        return mb->sticky_err;
    }
    if (len == 0u) {
        return LYNX_SUCCESS;
    }
    if (lane_ptrs == nullptr || mb->count == 0u || mb->count > 16u) {
        mb->sticky_err = LYNX_INVALID_ARGUMENT;
        return LYNX_INVALID_ARGUMENT;
    }
    AddrSpan ptr_arr_span{};
    if (!make_addr_span(lane_ptrs, mb->count, sizeof(lane_ptrs[0]), &ptr_arr_span)) {
        mb->sticky_err = LYNX_OVERFLOW;
        return LYNX_OVERFLOW;
    }
    for (std::size_t b = 0u; b < mb->count; ++b) {
        if (lane_ptrs[b] == nullptr) {
            mb->sticky_err = LYNX_INVALID_ARGUMENT;
            return LYNX_INVALID_ARGUMENT;
        }
        if (reinterpret_cast<std::uintptr_t>(lane_ptrs[b]) > UINTPTR_MAX - len) {
            mb->sticky_err = LYNX_OVERFLOW;
            return LYNX_OVERFLOW;
        }
    }
    const uint64_t remaining = mb->expected_total_bytes - mb->total_bytes +
                               static_cast<uint64_t>(mb->k - mb->index - 1u) * mb->shard_bytes;
    if (len > remaining) return mb->sticky_err = LYNX_INVALID_SIZE;
    std::size_t offset = 0;
    while (offset < len) {
        if (mb->total_bytes == mb->expected_total_bytes) {
            const auto rc = finish_stream_shard(mb);
            if (rc != LYNX_SUCCESS) return rc;
            begin_stream_shard(mb);
        }
        const std::size_t avail = static_cast<std::size_t>(mb->expected_total_bytes - mb->total_bytes);
        const std::size_t take = len - offset < avail ? len - offset : avail;
        const uint8_t* ptrs[16];
        for (std::size_t b = 0; b < mb->count; ++b) ptrs[b] = lane_ptrs[b] + offset;
        const auto rc = update_stream_shard(mb, ptrs, take);
        if (rc != LYNX_SUCCESS) return rc;
        offset += take;
    }
    return LYNX_SUCCESS;
}

static LynxResult update_stream_shard(Sha256StripeMbStream* mb, const uint8_t* const* lane_ptrs,
                                      std::size_t len) noexcept {
    if (mb->use_scalar) {
        for (std::size_t b = 0u; b < mb->count; ++b) {
            if (!sha256_update_checked(&mb->scalar_ctx[b], lane_ptrs[b], len)) {
                mb->sticky_err = LYNX_OVERFLOW;
                return LYNX_OVERFLOW;
            }
        }
        mb->total_bytes += static_cast<uint64_t>(len);
        return LYNX_SUCCESS;
    }

    mb->total_bytes += static_cast<uint64_t>(len);
    std::size_t off = 0u;
    const std::size_t lanes      = mb->lanes;
    const std::size_t count      = mb->count;
    const std::size_t num_groups = (count + lanes - 1u) >> mb->lane_shift;

    if (mb->buf_len > 0u) {
        const std::size_t need = 64u - mb->buf_len;
        if (len < need) {
            for (std::size_t b = 0u; b < count; ++b) {
                std::memcpy(mb->lane_buf[b] + mb->buf_len, lane_ptrs[b], len);
            }
            mb->buf_len += len;
            return LYNX_SUCCESS;
        }
        for (std::size_t b = 0u; b < count; ++b) {
            std::memcpy(mb->lane_buf[b] + mb->buf_len, lane_ptrs[b], need);
        }
        for (std::size_t g = 0u; g < num_groups; ++g) {
            const uint8_t* blk_ptrs[16u];
            for (std::size_t l = 0u; l < lanes; ++l) {
                const std::size_t idx = g * lanes + l;
                blk_ptrs[l] = mb->lane_buf[(idx < count) ? idx : 0u];
            }
            mb->compress_fn(mb->st[g], blk_ptrs, 1u);
        }
        off         = need;
        mb->buf_len = 0u;
    }

    const std::size_t nblk = (len - off) / 64u;
    if (nblk > 0u) {
        for (std::size_t g = 0u; g < num_groups; ++g) {
            const uint8_t* blk_ptrs[16u];
            for (std::size_t l = 0u; l < lanes; ++l) {
                const std::size_t idx = g * lanes + l;
                blk_ptrs[l] = lane_ptrs[(idx < count) ? idx : 0u] + off;
            }
            mb->compress_fn(mb->st[g], blk_ptrs, nblk);
        }
        off += nblk * 64u;
    }

    const std::size_t rem = len - off;
    if (rem > 0u) {
        for (std::size_t b = 0u; b < count; ++b) {
            std::memcpy(mb->lane_buf[b], lane_ptrs[b] + off, rem);
        }
        mb->buf_len = rem;
    }
    return LYNX_SUCCESS;
}

LynxResult sha256_stripe_mb_final(
    Sha256StripeMbStream* mb,
    lynx_hash_t*          out_digests) noexcept {
    if (mb == nullptr || out_digests == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (mb->sticky_err != LYNX_SUCCESS) {
        return mb->sticky_err;
    }
    if (mb->count == 0u || mb->count > 16u) {
        mb->sticky_err = LYNX_INVALID_ARGUMENT;
        return LYNX_INVALID_ARGUMENT;
    }
    AddrSpan out_span{};
    AddrSpan mb_span{};
    if (!make_addr_span(out_digests, mb->count, sizeof(lynx_hash_t), &out_span) ||
        !make_addr_span(mb, 1u, sizeof(Sha256StripeMbStream), &mb_span)) {
        mb->sticky_err = LYNX_OVERFLOW;
        return LYNX_OVERFLOW;
    }
    if (addr_spans_overlap(out_span, mb_span)) {
        mb->sticky_err = LYNX_OVERLAP;
        return LYNX_OVERLAP;
    }
    if (mb->shard_bytes && mb->index + 1u != mb->k) return mb->sticky_err = LYNX_INVALID_SIZE;
    while (mb->index < mb->k) {
        const auto rc = finish_stream_shard(mb);
        if (rc != LYNX_SUCCESS) return rc;
        if (mb->index < mb->k) begin_stream_shard(mb);
    }
    for (std::size_t b = 0; b < mb->count; ++b) sha256_final(&mb->roots[b], out_digests[b].bytes);
    mb->sticky_err = LYNX_INVALID_ARGUMENT;
    return LYNX_SUCCESS;
}

static LynxResult finish_stream_shard(Sha256StripeMbStream* mb) noexcept {
    lynx_hash_t out_digests[16];
    if (mb->total_bytes != mb->expected_total_bytes || mb->total_bytes > kSha256MaxBytes) {
        mb->sticky_err = LYNX_INVALID_SIZE;
        return LYNX_INVALID_SIZE;
    }
    if (mb->use_scalar) {
        for (std::size_t b = 0; b < mb->count; ++b) {
            sha256_final(&mb->scalar_ctx[b], out_digests[b].bytes);
            sha256_update(&mb->roots[b], out_digests[b].bytes, LYNX_HASH_BYTES);
        }
        ++mb->index;
        return LYNX_SUCCESS;
    }
    const std::size_t lanes      = mb->lanes;
    const std::size_t count      = mb->count;
    const std::size_t num_groups = (count + lanes - 1u) >> mb->lane_shift;

    for (std::size_t b = 0u; b < count; ++b) {
        mb->lane_buf[b][mb->buf_len] = 0x80u;
    }
    mb->buf_len += 1u;

    if (mb->buf_len > 56u) {
        for (std::size_t b = 0u; b < count; ++b) {
            std::memset(mb->lane_buf[b] + mb->buf_len, 0, 64u - mb->buf_len);
        }
        for (std::size_t g = 0u; g < num_groups; ++g) {
            const uint8_t* blk_ptrs[16u];
            for (std::size_t l = 0u; l < lanes; ++l) {
                const std::size_t idx = g * lanes + l;
                blk_ptrs[l] = mb->lane_buf[(idx < count) ? idx : 0u];
            }
            mb->compress_fn(mb->st[g], blk_ptrs, 1u);
        }
        mb->buf_len = 0u;
    }

    const uint64_t bit_len = mb->total_bytes << 3u;
    for (std::size_t b = 0u; b < count; ++b) {
        std::memset(mb->lane_buf[b] + mb->buf_len, 0, 56u - mb->buf_len);
        sha_store_be32(mb->lane_buf[b] + 56u, static_cast<uint32_t>(bit_len >> 32u));
        sha_store_be32(mb->lane_buf[b] + 60u, static_cast<uint32_t>(bit_len & 0xFFFFFFFFu));
    }
    for (std::size_t g = 0u; g < num_groups; ++g) {
        const uint8_t* blk_ptrs[16u];
        for (std::size_t l = 0u; l < lanes; ++l) {
            const std::size_t idx = g * lanes + l;
            blk_ptrs[l] = mb->lane_buf[(idx < count) ? idx : 0u];
        }
        mb->compress_fn(mb->st[g], blk_ptrs, 1u);
    }

    for (std::size_t b = 0u; b < count; ++b) {
        const std::size_t g = b >> mb->lane_shift;
        const std::size_t l = b & (lanes - 1u);
        for (unsigned r = 0u; r < 8u; ++r) {
            sha_store_be32(out_digests[b].bytes + r * 4u, mb->st[g][r * lanes + l]);
        }
    }
    for (std::size_t b = 0; b < count; ++b)
        sha256_update(&mb->roots[b], out_digests[b].bytes, LYNX_HASH_BYTES);
    ++mb->index;
    return LYNX_SUCCESS;
}

LynxResult compute_stripe_digests_batch(
    const lynx_hash_t& wire_hash,
    const uint64_t*    stripe_ids,
    const uint64_t*    generations,
    const lynx_ro_t*   batch_data_shards,
    std::size_t        batch_count,
    std::size_t        k,
    std::size_t        shard_bytes,
    lynx_hash_t*       out_digests,
    lynx_isa_t         isa) noexcept {
    if (batch_count == 0u || stripe_ids == nullptr || generations == nullptr ||
        batch_data_shards == nullptr || out_digests == nullptr ||
        k == 0u || k > LYNX_MAX_NODES) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!stripe_digest_len_fits(k, shard_bytes) ||
        batch_count > SIZE_MAX / k ||
        batch_count > SIZE_MAX / sizeof(uint64_t) ||
        (batch_count * k) > SIZE_MAX / sizeof(lynx_ro_t) ||
        batch_count > SIZE_MAX / sizeof(lynx_hash_t)) {
        return LYNX_OVERFLOW;
    }
    const std::size_t total_ro = batch_count * k;
    AddrSpan wire_span{};
    AddrSpan sids_span{};
    AddrSpan gens_span{};
    AddrSpan shards_arr_span{};
    AddrSpan out_span{};
    if (!make_addr_span(&wire_hash, 1u, sizeof(lynx_hash_t), &wire_span) ||
        !make_addr_span(stripe_ids, batch_count, sizeof(uint64_t), &sids_span) ||
        !make_addr_span(generations, batch_count, sizeof(uint64_t), &gens_span) ||
        !make_addr_span(batch_data_shards, total_ro, sizeof(lynx_ro_t), &shards_arr_span) ||
        !make_addr_span(out_digests, batch_count, sizeof(lynx_hash_t), &out_span)) {
        return LYNX_OVERFLOW;
    }
    for (std::size_t idx = 0u; idx < total_ro; ++idx) {
        const lynx_ro_t& sl = batch_data_shards[idx];
        if (sl.bytes != 0u && sl.data == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (sl.bytes != shard_bytes) {
            return LYNX_INVALID_SIZE;
        }
        if (sl.data != nullptr &&
            reinterpret_cast<uintptr_t>(sl.data) > UINTPTR_MAX - sl.bytes) {
            return LYNX_OVERFLOW;
        }
    }
    if (addr_spans_overlap(out_span, wire_span) ||
        addr_spans_overlap(out_span, sids_span) ||
        addr_spans_overlap(out_span, gens_span) ||
        addr_spans_overlap(out_span, shards_arr_span)) {
        return LYNX_OVERLAP;
    }
    if (shard_bytes > 0u) {
        for (std::size_t idx = 0u; idx < total_ro; ++idx) {
            AddrSpan sl_span{};
            if (!make_addr_span(batch_data_shards[idx].data, shard_bytes, 1u, &sl_span)) {
                return LYNX_OVERFLOW;
            }
            if (addr_spans_overlap(out_span, sl_span)) {
                return LYNX_OVERLAP;
            }
        }
    }

    for (std::size_t b = 0; b < batch_count; ++b) {
        const LynxResult rc = compute_stripe_digest(
            wire_hash, stripe_ids[b], generations[b], batch_data_shards + b * k,
            k, shard_bytes, &out_digests[b], isa);
        if (rc != LYNX_SUCCESS) return rc;
    }
    return LYNX_SUCCESS;
}

LynxResult verify_stripe_digests_batch(
    const lynx_hash_t&      wire_hash,
    const lynx_integrity_t* auths,
    const lynx_ro_t*        batch_data_shards,
    std::size_t             batch_count,
    std::size_t             k,
    std::size_t             shard_bytes,
    bool*                   out_matches,
    lynx_isa_t              isa) noexcept {
    if (auths == nullptr) {
        return LYNX_AUTH_REQUIRED;
    }
    if (batch_count == 0u || batch_data_shards == nullptr || out_matches == nullptr ||
        k == 0u || k > LYNX_MAX_NODES) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (!stripe_digest_len_fits(k, shard_bytes) ||
        batch_count > SIZE_MAX / k ||
        batch_count > SIZE_MAX / sizeof(lynx_integrity_t) ||
        batch_count > SIZE_MAX / sizeof(bool) ||
        (batch_count * k) > SIZE_MAX / sizeof(lynx_ro_t)) {
        return LYNX_OVERFLOW;
    }
    const std::size_t total_ro = batch_count * k;
    AddrSpan wire_span{};
    AddrSpan auths_span{};
    AddrSpan shards_arr_span{};
    AddrSpan matches_span{};
    if (!make_addr_span(&wire_hash, 1u, sizeof(lynx_hash_t), &wire_span) ||
        !make_addr_span(auths, batch_count, sizeof(lynx_integrity_t), &auths_span) ||
        !make_addr_span(batch_data_shards, total_ro, sizeof(lynx_ro_t), &shards_arr_span) ||
        !make_addr_span(out_matches, batch_count, sizeof(bool), &matches_span)) {
        return LYNX_OVERFLOW;
    }
    for (std::size_t b = 0u; b < batch_count; ++b) {
        if (auths[b].scheme != LYNX_STRIPE_SHA256) {
            return LYNX_AUTH_REQUIRED;
        }
        if (auths[b].leaves != nullptr || auths[b].leaf_count != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
    }
    /* BG-LX-10: Preflight ALL [0 .. batch_count * k) shard slices BEFORE writing out_matches[0..15]! */
    for (std::size_t idx = 0u; idx < total_ro; ++idx) {
        const lynx_ro_t& sl = batch_data_shards[idx];
        if (sl.bytes != 0u && sl.data == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (sl.bytes != shard_bytes) {
            return LYNX_INVALID_SIZE;
        }
        if (sl.data != nullptr &&
            reinterpret_cast<uintptr_t>(sl.data) > UINTPTR_MAX - sl.bytes) {
            return LYNX_OVERFLOW;
        }
    }
    if (addr_spans_overlap(matches_span, wire_span) ||
        addr_spans_overlap(matches_span, auths_span) ||
        addr_spans_overlap(matches_span, shards_arr_span)) {
        return LYNX_OVERLAP;
    }
    if (shard_bytes > 0u) {
        for (std::size_t idx = 0u; idx < total_ro; ++idx) {
            AddrSpan sl_span{};
            if (!make_addr_span(batch_data_shards[idx].data, shard_bytes, 1u, &sl_span)) {
                return LYNX_OVERFLOW;
            }
            if (addr_spans_overlap(matches_span, sl_span)) {
                return LYNX_OVERLAP;
            }
        }
    }

    std::size_t lanes = 1u;
    Sha256MbCompressFn compress_fn = nullptr;
    if (!select_sha256_mb_backend(isa, &lanes, &compress_fn)) {
        return LYNX_PLATFORM_UNSUPPORTED;
    }

    bool all_ok = true;
    for (std::size_t base = 0u; base < batch_count; base += 16u) {
        const std::size_t chunk = ((batch_count - base) < 16u) ? (batch_count - base) : 16u;
        uint64_t    sids[16u]{};
        uint64_t    gens[16u]{};
        lynx_hash_t digests[16u]{};
        for (std::size_t l = 0u; l < chunk; ++l) {
            sids[l] = auths[base + l].stripe_id;
            gens[l] = auths[base + l].generation;
        }
        const LynxResult rc = compute_stripe_digests_batch(
            wire_hash, sids, gens, batch_data_shards + base * k,
            chunk, k, shard_bytes, digests, isa);
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
        for (std::size_t l = 0u; l < chunk; ++l) {
            const bool match = digest_equal_ct(digests[l].bytes, auths[base + l].expected_digest.bytes);
            out_matches[base + l] = match;
            if (!match) {
                all_ok = false;
            }
        }
    }
    return all_ok ? LYNX_SUCCESS : LYNX_INTEGRITY_FAILURE;
}

namespace {

template <std::size_t MaxLanes>
LYNX_NOINLINE LynxResult verify_leaf_digests_mb(
    const lynx_hash_t&      wire_hash,
    const lynx_integrity_t* auth,
    const lynx_range_t*     ranges,
    const lynx_ro_t*        payloads,
    std::size_t             count,
    std::size_t             lanes,
    Sha256MbCompressFn      compress_fn) noexcept {
    bool all_match = true;
    for (std::size_t base = 0u; base < count; base += lanes) {
        const std::size_t active = ((count - base) < lanes) ? (count - base) : lanes;
        alignas(64) uint8_t hdrs[MaxLanes][81u]{};
        lynx_hash_t computed[MaxLanes];
        for (std::size_t l = 0u; l < active; ++l) {
            build_leaf_header_bytes(
                wire_hash,
                auth->stripe_id,
                auth->leaves[base + l].generation,
                ranges[base + l],
                hdrs[l]);
        }
        hash_segmented_chunk_mb<MaxLanes>(
            lanes, active, compress_fn, 81u, hdrs,
            payloads + base, 1u, 1u, computed);
        for (std::size_t l = 0u; l < active; ++l) {
            if (!digest_equal_ct(computed[l].bytes, auth->leaves[base + l].digest.bytes)) {
                all_match = false;
            }
        }
    }
    return all_match ? LYNX_SUCCESS : LYNX_INTEGRITY_FAILURE;
}

#if defined(LYNX_HAS_X86_SHANI)
LYNX_NOINLINE LynxResult verify_leaf_digests_x86_shani(
    const lynx_hash_t&      wire_hash,
    const lynx_integrity_t* auth,
    const lynx_range_t*     ranges,
    const lynx_ro_t*        payloads,
    std::size_t             count,
    std::size_t             lanes,
    Sha256MbCompressFn      compress_fn) noexcept {
    bool all_match = true;
    std::size_t base = 0u;
    if (lanes == 16u && count >= 13u) {
        const std::size_t full16 = (count / 16u) * 16u;
        const std::size_t tail   = count - full16;
        const std::size_t mb_cnt = (tail >= 13u) ? count : full16;
        if (mb_cnt > 0u) {
            const LynxResult mb_rc = verify_leaf_digests_mb<16u>(
                wire_hash, auth, ranges, payloads, mb_cnt, 16u, compress_fn);
            if (mb_rc == LYNX_INTEGRITY_FAILURE) {
                all_match = false;
            } else if (mb_rc != LYNX_SUCCESS) {
                return mb_rc;
            }
            base = mb_cnt;
        }
    }
    while ((count - base) >= 2u) {
        alignas(64) uint8_t hdrs2[2u][81u]{};
        lynx_hash_t computed2[2u];
        build_leaf_header_bytes(
            wire_hash, auth->stripe_id, auth->leaves[base + 0u].generation,
            ranges[base + 0u], hdrs2[0u]);
        build_leaf_header_bytes(
            wire_hash, auth->stripe_id, auth->leaves[base + 1u].generation,
            ranges[base + 1u], hdrs2[1u]);
        hash_segmented_chunk_mb<2u>(
            2u, 2u, &sha256_x2_x86_shani, 81u, hdrs2,
            payloads + base, 1u, 1u, computed2);
        const bool ok0 = digest_equal_ct(computed2[0u].bytes, auth->leaves[base + 0u].digest.bytes);
        const bool ok1 = digest_equal_ct(computed2[1u].bytes, auth->leaves[base + 1u].digest.bytes);
        if ((static_cast<unsigned>(ok0) & static_cast<unsigned>(ok1)) == 0u) {
            all_match = false;
        }
        base += 2u;
    }
    if (base < count) {
        lynx_hash_t computed1{};
        const LynxResult rc = compute_leaf_digest_with_hw_policy(
            wire_hash, auth->stripe_id, auth->leaves[base].generation,
            ranges[base], payloads[base].data, payloads[base].bytes, &computed1, false);
        if (rc != LYNX_SUCCESS) {
            return rc;
        }
        if (!digest_equal_ct(computed1.bytes, auth->leaves[base].digest.bytes)) {
            all_match = false;
        }
    }
    return all_match ? LYNX_SUCCESS : LYNX_INTEGRITY_FAILURE;
}
#endif

} // namespace

LynxResult verify_leaf_digests_for_isa(
    const lynx_hash_t&      wire_hash,
    const lynx_integrity_t* auth,
    const lynx_range_t*     ranges,
    const lynx_ro_t*        payloads,
    std::size_t             count,
    lynx_isa_t              isa) noexcept {
    if (auth == nullptr) {
        return LYNX_AUTH_REQUIRED;
    }
    if (auth->scheme != LYNX_LEAF_SHA256) {
        return LYNX_AUTH_REQUIRED;
    }
    if ((auth->leaves == nullptr) != (auth->leaf_count == 0u)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (count == 0u || ranges == nullptr || payloads == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (auth->leaves == nullptr || auth->leaf_count != count) {
        return LYNX_INVALID_ARGUMENT;
    }
    AddrSpan leaves_span{};
    AddrSpan ranges_span{};
    AddrSpan payloads_span{};
    if (!make_addr_span(auth->leaves, count, sizeof(lynx_leaf_t), &leaves_span) ||
        !make_addr_span(ranges, count, sizeof(lynx_range_t), &ranges_span) ||
        !make_addr_span(payloads, count, sizeof(lynx_ro_t), &payloads_span)) {
        return LYNX_OVERFLOW;
    }

    for (std::size_t i = 0u; i < count; ++i) {
        const LynxResult valid_rc =
            validate_leaf_range_and_payload(ranges[i], payloads[i].data, payloads[i].bytes);
        if (valid_rc != LYNX_SUCCESS) {
            return valid_rc;
        }
        if (i > 0u && !range_strictly_after(ranges[i - 1u], ranges[i])) {
            return LYNX_BAD_SLICE; /* Must be strictly canonical (node, offset) non-overlapping order. */
        }
        if (auth->leaves[i].generation > auth->generation) {
            return LYNX_INTEGRITY_FAILURE;
        }
    }

    std::size_t lanes = 1u;
    Sha256MbCompressFn compress_fn = nullptr;
    if (!select_sha256_mb_backend(isa, &lanes, &compress_fn)) {
        return LYNX_PLATFORM_UNSUPPORTED;
    }

    bool all_match = true;
    if (lanes <= 1u || compress_fn == nullptr || count == 1u) {
        const bool disable_hw = (isa == LYNX_ISA_SCALAR);
        for (std::size_t i = 0u; i < count; ++i) {
            lynx_hash_t computed{};
            const LynxResult rc = compute_leaf_digest_with_hw_policy(
                wire_hash,
                auth->stripe_id,
                auth->leaves[i].generation,
                ranges[i],
                payloads[i].data,
                payloads[i].bytes,
                &computed,
                disable_hw);
            if (rc != LYNX_SUCCESS) {
                return rc;
            }
            if (!digest_equal_ct(computed.bytes, auth->leaves[i].digest.bytes)) {
                all_match = false;
            }
        }
        return all_match ? LYNX_SUCCESS : LYNX_INTEGRITY_FAILURE;
    }

#if defined(LYNX_HAS_X86_SHANI)
    if (isa == LYNX_ISA_AUTO && x86_has_shani()) {
        return verify_leaf_digests_x86_shani(
            wire_hash, auth, ranges, payloads, count, lanes, compress_fn);
    }
#endif

    if (lanes <= 4u) {
        return verify_leaf_digests_mb<4u>(
            wire_hash, auth, ranges, payloads, count, lanes, compress_fn);
    }
    if (lanes <= 8u) {
        return verify_leaf_digests_mb<8u>(
            wire_hash, auth, ranges, payloads, count, lanes, compress_fn);
    }
    return verify_leaf_digests_mb<16u>(
        wire_hash, auth, ranges, payloads, count, lanes, compress_fn);
}

LynxResult verify_leaf_digests(
    const lynx_hash_t&      wire_hash,
    const lynx_integrity_t* auth,
    const lynx_range_t*     ranges,
    const lynx_ro_t*        payloads,
    std::size_t             count) noexcept {
    return verify_leaf_digests_for_isa(wire_hash, auth, ranges, payloads, count, LYNX_ISA_AUTO);
}

LynxResult validate_ec_auth_preread(
    LynxEcMode              mode,
    const lynx_integrity_t* auth) noexcept {
    if (mode != LYNX_EC_BOUNDED_DISTANCE &&
        mode != LYNX_EC_AUTH_PMDS) {
        return LYNX_INVALID_ARGUMENT;
    }

    if (mode == LYNX_EC_AUTH_PMDS) {
        if (auth == nullptr) {
            return LYNX_AUTH_REQUIRED;
        }
        if (auth->scheme != LYNX_STRIPE_SHA256) {
            return LYNX_AUTH_REQUIRED;
        }
        if (auth->leaves != nullptr || auth->leaf_count != 0u) {
            return LYNX_INVALID_ARGUMENT;
        }
        return LYNX_SUCCESS;
    }

    /* LYNX_EC_BOUNDED_DISTANCE: auth is optional, but full-stripe EC only accepts STRIPE_SHA256. */
    if (auth == nullptr) {
        return LYNX_SUCCESS;
    }
    if (auth->scheme != LYNX_STRIPE_SHA256) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (auth->leaves != nullptr || auth->leaf_count != 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    return LYNX_SUCCESS;
}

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
    const lynx_exec_t*      exec) noexcept {
    /* Step 1: Mandatory pre-read authentication check BEFORE reading any payload byte! */
    const LynxResult auth_pre_rc = validate_ec_auth_preread(mode, auth);
    if (auth_pre_rc != LYNX_SUCCESS) {
        return auth_pre_rc;
    }

    /* Step 2: Validate shard array, dimensions, parity gate, parity_ctx & stray mask bits [n, 256). */
    if (k == 0u || n < k || n > LYNX_MAX_NODES ||
        staged_shards == nullptr || caller_shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (n > k && parity_verify == nullptr) {
        return LYNX_INVALID_ARGUMENT; /* Fail closed: parity verification callback is mandatory when n > k. */
    }
    if (parity_ctx.bytes != 0u && parity_ctx.data == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (mask_has_stray_bits(commit_mask, n)) {
        return LYNX_INVALID_ARGUMENT;
    }
    /* Preflight SHA-256 2^61-byte message limit BEFORE reading payloads or invoking parity_verify. */
    if (auth != nullptr && !stripe_digest_len_fits(k, shard_bytes)) {
        return LYNX_OVERFLOW;
    }
    for (std::size_t i = 0u; i < n; ++i) {
        if ((staged_shards[i].bytes != 0u && staged_shards[i].data == nullptr) ||
            (caller_shards[i].bytes != 0u && caller_shards[i].data == nullptr)) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (staged_shards[i].bytes != shard_bytes || caller_shards[i].bytes != shard_bytes) {
            return LYNX_INVALID_SIZE;
        }
    }

    /*
     * Step 3: Overflow-safe cross-buffer & live-metadata (incl. parity_ctx) overlap
     * validation BEFORE touching any payload or caller buffer.
     */
    AddrSpan meta_spans[6];
    if (!make_addr_span(&wire_hash, 1u, sizeof(lynx_hash_t), &meta_spans[0]) ||
        !make_addr_span(auth, (auth != nullptr) ? 1u : 0u, sizeof(lynx_integrity_t), &meta_spans[1]) ||
        !make_addr_span(staged_shards, n, sizeof(lynx_ro_t), &meta_spans[2]) ||
        !make_addr_span(&commit_mask, 1u, sizeof(lynx_mask_t), &meta_spans[3]) ||
        !make_addr_span(caller_shards, n, sizeof(lynx_rw_t), &meta_spans[4]) ||
        !make_addr_span(parity_ctx.data, parity_ctx.bytes, 1u, &meta_spans[5])) {
        return LYNX_OVERFLOW;
    }

    if (shard_bytes > 0u) {
        for (std::size_t i = 0u; i < n; ++i) {
            AddrSpan st_check{};
            AddrSpan cl_check{};
            if (!make_addr_span(staged_shards[i].data, shard_bytes, 1u, &st_check) ||
                !make_addr_span(caller_shards[i].data, shard_bytes, 1u, &cl_check)) {
                return LYNX_OVERFLOW;
            }
            /* parity_ctx MUST NOT alias ANY caller shard buffer (committed or survivor). */
            if (addr_spans_overlap(meta_spans[5], cl_check)) {
                return LYNX_OVERLAP;
            }
        }

        for (std::size_t i = 0u; i < n; ++i) {
            if (!mask_has_node(commit_mask, i)) {
                continue;
            }
            AddrSpan dst_i{};
            (void)make_addr_span(caller_shards[i].data, shard_bytes, 1u, &dst_i);
            for (std::size_t m = 0u; m < 6u; ++m) {
                if (addr_spans_overlap(dst_i, meta_spans[m])) {
                    return LYNX_OVERLAP;
                }
            }
            for (std::size_t j = 0u; j < n; ++j) {
                AddrSpan st_j{};
                (void)make_addr_span(staged_shards[j].data, shard_bytes, 1u, &st_j);
                if (j == i) {
                    if (caller_shards[i].data != staged_shards[i].data &&
                        addr_spans_overlap(dst_i, st_j)) {
                        return LYNX_OVERLAP;
                    }
                    continue;
                }
                AddrSpan cl_j{};
                (void)make_addr_span(caller_shards[j].data, shard_bytes, 1u, &cl_j);
                if (addr_spans_overlap(dst_i, st_j) || addr_spans_overlap(dst_i, cl_j)) {
                    return LYNX_OVERLAP;
                }
            }
        }
    }

    /* Step 4: Verify unchanged surviving nodes are byte-identical (0 caller mutations on fail). */
    const LynxResult surv_err =
        (mode == LYNX_EC_AUTH_PMDS)
        ? LYNX_INTEGRITY_FAILURE
        : LYNX_UNCORRECTABLE;
    for (std::size_t i = 0u; i < n; ++i) {
        if (mask_has_node(commit_mask, i)) {
            continue;
        }
        if (shard_bytes > 0u &&
            staged_shards[i].data != caller_shards[i].data &&
            std::memcmp(staged_shards[i].data, caller_shards[i].data, shard_bytes) != 0) {
            return surv_err;
        }
    }

    /* Step 5: Mandatory full-lane parity / syndrome replay verification BEFORE commit. */
    if (parity_verify != nullptr) {
        const LynxResult par_rc = parity_verify(
            parity_ctx.data, parity_ctx.bytes, staged_shards, k, n, shard_bytes);
        if (par_rc != LYNX_SUCCESS) {
            return par_rc;
        }
    }

    /*
     * Step 6: Mandatory cryptographic full-stripe VTC verification whenever
     * `auth != nullptr` — EVEN WHEN `syndrome_is_zero == true`!
     * (Never bypass VTC on zero syndrome; prevents stealth-codeword miscorrection.)
     */
    (void)syndrome_is_zero;
    if (auth != nullptr) {
        const LynxResult vtc_rc = verify_stripe_digest(
            wire_hash, auth, staged_shards, k, shard_bytes, exec);
        if (vtc_rc != LYNX_SUCCESS) {
            return vtc_rc;
        }
    }

    /* Step 7: Non-failing atomic commit of `commit_mask` into caller destination buffers. */
    for (std::size_t i = 0u; i < n; ++i) {
        if (!mask_has_node(commit_mask, i)) {
            continue;
        }
        if (shard_bytes > 0u && caller_shards[i].data != staged_shards[i].data) {
            std::memcpy(caller_shards[i].data, staged_shards[i].data, shard_bytes);
        }
    }
    return LYNX_SUCCESS;
}

LynxResult verify_and_commit_leaves(
    const lynx_hash_t&      wire_hash,
    const lynx_integrity_t* auth,
    const lynx_range_t*     ranges,
    const lynx_ro_t*        staged_payloads,
    const lynx_rw_t*        caller_outputs,
    std::size_t             count,
    lynx_isa_t              isa) noexcept {
    if (auth == nullptr) {
        return LYNX_AUTH_REQUIRED;
    }
    if (auth->scheme != LYNX_LEAF_SHA256) {
        return LYNX_AUTH_REQUIRED;
    }
    if ((auth->leaves == nullptr) != (auth->leaf_count == 0u)) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (count == 0u || ranges == nullptr || staged_payloads == nullptr || caller_outputs == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    if (auth->leaves == nullptr || auth->leaf_count != count) {
        return LYNX_INVALID_ARGUMENT;
    }

    /* Validate all live metadata spans BEFORE indexing elements. */
    AddrSpan meta_spans[6];
    if (!make_addr_span(&wire_hash, 1u, sizeof(lynx_hash_t), &meta_spans[0]) ||
        !make_addr_span(auth, 1u, sizeof(lynx_integrity_t), &meta_spans[1]) ||
        !make_addr_span(auth->leaves, auth->leaf_count, sizeof(lynx_leaf_t), &meta_spans[2]) ||
        !make_addr_span(ranges, count, sizeof(lynx_range_t), &meta_spans[3]) ||
        !make_addr_span(staged_payloads, count, sizeof(lynx_ro_t), &meta_spans[4]) ||
        !make_addr_span(caller_outputs, count, sizeof(lynx_rw_t), &meta_spans[5])) {
        return LYNX_OVERFLOW;
    }

    for (std::size_t i = 0u; i < count; ++i) {
        const LynxResult valid_rc =
            validate_leaf_range_and_payload(ranges[i], staged_payloads[i].data, staged_payloads[i].bytes);
        if (valid_rc != LYNX_SUCCESS) {
            return valid_rc;
        }
        if (i > 0u && !range_strictly_after(ranges[i - 1u], ranges[i])) {
            return LYNX_BAD_SLICE;
        }
        if (caller_outputs[i].bytes != 0u && caller_outputs[i].data == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (static_cast<uint64_t>(caller_outputs[i].bytes) != ranges[i].len) {
            return LYNX_INVALID_SIZE;
        }
        if (caller_outputs[i].data == nullptr) {
            return LYNX_INVALID_ARGUMENT;
        }
        if (auth->leaves[i].generation > auth->generation) {
            return LYNX_INTEGRITY_FAILURE;
        }
    }

    /* Cross-leaf & metadata overlap validation (zero stack-array limit for arbitrary count!). */
    for (std::size_t i = 0u; i < count; ++i) {
        AddrSpan dst_i{};
        if (!make_addr_span(caller_outputs[i].data, caller_outputs[i].bytes, 1u, &dst_i)) {
            return LYNX_OVERFLOW;
        }
        for (std::size_t m = 0u; m < 6u; ++m) {
            if (addr_spans_overlap(dst_i, meta_spans[m])) {
                return LYNX_OVERLAP;
            }
        }
        for (std::size_t j = 0u; j < count; ++j) {
            AddrSpan st_j{};
            if (!make_addr_span(staged_payloads[j].data, staged_payloads[j].bytes, 1u, &st_j)) {
                return LYNX_OVERFLOW;
            }
            if (j == i) {
                if (caller_outputs[i].data != staged_payloads[i].data &&
                    addr_spans_overlap(dst_i, st_j)) {
                    return LYNX_OVERLAP;
                }
                continue;
            }
            AddrSpan dst_j{};
            if (!make_addr_span(caller_outputs[j].data, caller_outputs[j].bytes, 1u, &dst_j)) {
                return LYNX_OVERFLOW;
            }
            if (addr_spans_overlap(dst_i, st_j) || addr_spans_overlap(dst_i, dst_j)) {
                return LYNX_OVERLAP;
            }
        }
    }

    /* Verify ALL leaf digests under the plan's resolved ISA BEFORE copying to caller_outputs. */
    const LynxResult vtc_rc = verify_leaf_digests_for_isa(
        wire_hash, auth, ranges, staged_payloads, count, isa);
    if (vtc_rc != LYNX_SUCCESS) {
        return vtc_rc;
    }

    for (std::size_t i = 0u; i < count; ++i) {
        if (caller_outputs[i].data != staged_payloads[i].data) {
            std::memcpy(caller_outputs[i].data, staged_payloads[i].data, caller_outputs[i].bytes);
        }
    }
    return LYNX_SUCCESS;
}

} // namespace integrity
} // namespace lynx_internal
