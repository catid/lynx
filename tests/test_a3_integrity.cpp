/*
 * test_a3_integrity.cpp — NIST FIPS 180-4 SHA-256 KATs, Domain-Separated
 * "LYNX-STRIPE-V2\0" / "LYNX-LEAF-V1\0" Commitments, Pre-Read LYNX_AUTH_REQUIRED,
 * Explicitly Sized Read-Only Parity Context & Atomic Verify-Then-Commit (VTC) Tests.
 */

#include "core/lynx_internal.hpp"
#include "integrity/lynx_sha256.hpp"
#include "integrity/lynx_sha256_mb.hpp"
#include "integrity/sha256_test_helpers.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

namespace integ = lynx_internal::integrity;

constexpr lynx_ro_t kEmptyCtx = {nullptr, 0u};

/* Test-local callback invocation counter for verifying exact stage ordering. */
std::size_t g_parity_cb_calls = 0u;

struct ParityCfg {
    LynxResult mismatch_rc;
};

/* Real XOR parity re-encode / syndrome verifier for k=2, n=3 test stripes (P == D0 ^ D1). */
LynxResult xor_parity_verify_cb(
    const void*      ctx,
    std::size_t      ctx_bytes,
    const lynx_ro_t* staged_shards,
    std::size_t      k,
    std::size_t      n,
    std::size_t      shard_bytes) noexcept {
    ++g_parity_cb_calls;
    LynxResult mismatch_rc = LYNX_INTEGRITY_FAILURE;
    if (ctx != nullptr && ctx_bytes == sizeof(ParityCfg)) {
        mismatch_rc = static_cast<const ParityCfg*>(ctx)->mismatch_rc;
    }
    if (k == 0u || n <= k || staged_shards == nullptr) {
        return LYNX_INVALID_ARGUMENT;
    }
    const auto* parity = static_cast<const uint8_t*>(staged_shards[k].data);
    for (std::size_t i = 0u; i < shard_bytes; ++i) {
        uint8_t acc = 0u;
        for (std::size_t d = 0u; d < k; ++d) {
            acc = static_cast<uint8_t>(acc ^ static_cast<const uint8_t*>(staged_shards[d].data)[i]);
        }
        if (parity[i] != acc) {
            return mismatch_rc;
        }
    }
    return LYNX_SUCCESS;
}

uint8_t hex_nibble(char ch) noexcept {
    if (ch >= '0' && ch <= '9') return static_cast<uint8_t>(ch - '0');
    if (ch >= 'a' && ch <= 'f') return static_cast<uint8_t>(10 + (ch - 'a'));
    if (ch >= 'A' && ch <= 'F') return static_cast<uint8_t>(10 + (ch - 'A'));
    return 0xFFu;
}

bool parse_hex32(const char* hex, uint8_t out[LYNX_HASH_BYTES]) noexcept {
    if (std::strlen(hex) != 64u) return false;
    for (std::size_t i = 0u; i < 32u; ++i) {
        const uint8_t hi = hex_nibble(hex[2u * i]);
        const uint8_t lo = hex_nibble(hex[2u * i + 1u]);
        if (hi == 0xFFu || lo == 0xFFu) return false;
        out[i] = static_cast<uint8_t>((hi << 4u) | lo);
    }
    return true;
}

bool check_sha_kat(const void* data, std::size_t len, const char* expected_hex, const char* label) {
    uint8_t want[32]{};
    if (!parse_hex32(expected_hex, want)) return false;

    uint8_t got_oneshot[32]{};
    if (!integ::sha256_oneshot(data, len, got_oneshot) ||
        !integ::digest_equal_ct(got_oneshot, want)) {
        std::fprintf(stderr, "FAIL [%s]: oneshot digest mismatch\n", label);
        return false;
    }

    uint8_t wire_got[32]{};
    lynx_internal::sha256_bytes(data, len, wire_got);
    if (!integ::digest_equal_ct(wire_got, want)) {
        std::fprintf(stderr, "FAIL [%s]: parity with wire sha256_bytes mismatch\n", label);
        return false;
    }

    const std::size_t chunks[] = {1u, 7u, 63u, 64u, 65u};
    const auto* p = static_cast<const uint8_t*>(data);
    for (const std::size_t step : chunks) {
        if (len > 4096u && step == 1u) continue;
        integ::Sha256Ctx ctx{};
        integ::sha256_init(&ctx);
        std::size_t off = 0u;
        while (off < len) {
            const std::size_t take = (len - off < step) ? (len - off) : step;
            if (!integ::sha256_update_checked(&ctx, p + off, take)) {
                return false;
            }
            off += take;
        }
        uint8_t got_stream[32]{};
        if (!integ::sha256_final_checked(&ctx, got_stream) ||
            !integ::digest_equal_ct(got_stream, want)) {
            std::fprintf(stderr, "FAIL [%s]: streaming step=%zu mismatch\n", label, step);
            return false;
        }
    }
    return true;
}

bool test_nist_sha256_kats() {
    if (!check_sha_kat("", 0u,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "nist_empty")) return false;
    if (!check_sha_kat("abc", 3u,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            "nist_abc")) return false;
    const char* msg56 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    if (!check_sha_kat(msg56, 56u,
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            "nist_448bit")) return false;
    const char* msg112 =
        "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno"
        "ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
    if (!check_sha_kat(msg112, 112u,
            "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
            "nist_896bit")) return false;
    std::vector<uint8_t> b55(55u, static_cast<uint8_t>('a'));
    std::vector<uint8_t> b64(64u, static_cast<uint8_t>('a'));
    if (!check_sha_kat(b55.data(), b55.size(),
            "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318",
            "nist_55a")) return false;
    if (!check_sha_kat(b64.data(), b64.size(),
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb",
            "nist_64a")) return false;
    std::vector<uint8_t> million_a(1000000u, static_cast<uint8_t>('a'));
    if (!check_sha_kat(million_a.data(), million_a.size(),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
            "nist_1M_a")) return false;

    std::vector<uint8_t> mib_a(1048576u, static_cast<uint8_t>('a'));
    uint8_t h_one[32]{}, h_wire[32]{};
    if (!integ::sha256_oneshot(mib_a.data(), mib_a.size(), h_one)) return false;
    lynx_internal::sha256_bytes(mib_a.data(), mib_a.size(), h_wire);
    if (!integ::digest_equal_ct(h_one, h_wire)) {
        std::fprintf(stderr, "FAIL [1MiB_a]: mismatch vs wire sha256_bytes\n");
        return false;
    }

    for (std::size_t byte_i = 0u; byte_i < 32u; ++byte_i) {
        for (unsigned bit = 0u; bit < 8u; ++bit) {
            uint8_t flipped[32];
            std::memcpy(flipped, h_one, 32u);
            flipped[byte_i] = static_cast<uint8_t>(flipped[byte_i] ^ static_cast<uint8_t>(1u << bit));
            if (integ::digest_equal_ct(h_one, flipped)) {
                std::fprintf(stderr, "FAIL [digest_equal_ct]: missed bit flip (%zu,%u)\n", byte_i, bit);
                return false;
            }
        }
    }
    return true;
}

bool test_golden_leaf_and_stripe_domains() {
    lynx_hash_t wire_hash{};
    if (!parse_hex32("fd9750b3f4e3fa66396c98b172d2e2298b5ace8fa3ae0f5e3b542a2e4cc0bbfc", wire_hash.bytes)) {
        return false;
    }
    uint8_t exp_leaf[32]{};
    if (!parse_hex32("0da369bc6ffaf5240d117fe827910fa987803202f83180afaac18d1e810f8653", exp_leaf)) {
        return false;
    }
    uint8_t exp_stripe[32]{};
    if (!parse_hex32("f904eea3622222b62687f3179d4ec31833d87a4a7d03a435be2601fc6017e7c7", exp_stripe)) {
        return false;
    }

    const std::vector<uint8_t> zero_4k(4096u, 0u);
    const lynx_range_t leaf_rng = {0u, LYNX_STORED, 0u, 4096u};
    lynx_hash_t got_leaf{};
    if (integ::compute_leaf_digest(wire_hash, 1u, 2u, leaf_rng, zero_4k.data(), zero_4k.size(), &got_leaf) != LYNX_SUCCESS ||
        !integ::digest_equal_ct(got_leaf.bytes, exp_leaf)) {
        std::fprintf(stderr, "FAIL [golden_leaf_4k]: mismatch vs 0da369bc...\n");
        return false;
    }

    std::vector<uint8_t> d0(128u), d1(128u);
    for (std::size_t i = 0u; i < 128u; ++i) {
        d0[i] = static_cast<uint8_t>((i * 7u + 1u) & 0xFFu);
        d1[i] = static_cast<uint8_t>((i * 13u + 5u) & 0xFFu);
    }
    const lynx_ro_t shards[2] = {{d0.data(), d0.size()}, {d1.data(), d1.size()}};
    lynx_hash_t got_stripe{};
    if (integ::compute_stripe_digest(wire_hash, 42u, 9u, shards, 2u, 128u, &got_stripe) != LYNX_SUCCESS ||
        !integ::digest_equal_ct(got_stripe.bytes, exp_stripe)) {
        std::fprintf(stderr, "FAIL [golden_stripe]: mismatch vs f904eea3...\n");
        return false;
    }

    // Independently generated with Python hashlib, including the terminating NULs.
    uint8_t manual[63u + 64u]{};
    std::memcpy(manual, "LYNX-STRIPE-V2", 15u);
    std::memcpy(manual + 15u, wire_hash.bytes, 32u);
    manual[47] = 42u;
    manual[55] = 9u;
    if (!parse_hex32("a559e31cdd4e6d0507ddb69601f7f6fdce68410d0ef14e02a3588dc7341fb204", manual + 63u) ||
        !parse_hex32("9b0f19f68217fdb9557cf771bff4f7125a449ad8b7321249cc2526758f0081a9", manual + 95u)) return false;
    for (uint32_t i = 0; i < 2u; ++i) {
        integ::Sha256Ctx ctx;
        integ::shard_digest_begin(&ctx, wire_hash, 42u, 9u, i);
        integ::sha256_update(&ctx, shards[i].data, 128u);
        uint8_t leaf[32];
        integ::sha256_final(&ctx, leaf);
        if (!integ::digest_equal_ct(leaf, manual + 63u + 32u * i)) return false;
    }
    // The short KAT also exercises the SHA-NI tail. Fill an entire
    // 16-lane group here so even the widest backend processes all indices.
    uint8_t data16[16][128], exp16[32];
    lynx_ro_t shards16[16];
    for (unsigned i = 0; i < 16; ++i) {
        for (unsigned j = 0; j < 128; ++j)
            data16[i][j] = static_cast<uint8_t>(i * 13u + j * 7u + 1u);
        shards16[i] = {data16[i], 128u};
    }
    if (!parse_hex32("139a05ad34831b122262527eeab73de58b222283fa6656c1082e63d6af5478e3", exp16)) return false;
    for (lynx_isa_t isa = LYNX_ISA_SCALAR; isa <= lynx_internal::kLynxIsaLast; ++isa) {
        lynx_hash_t got{};
        const auto rc = integ::compute_stripe_digest(wire_hash, 42u, 9u, shards, 2u, 128u, &got, isa);
        if (rc == LYNX_PLATFORM_UNSUPPORTED) continue;
        if (rc != LYNX_SUCCESS || !integ::digest_equal_ct(got.bytes, exp_stripe)) return false;
        if (integ::compute_stripe_digest(wire_hash, 42u, 9u, shards16, 16u, 128u, &got, isa) != LYNX_SUCCESS ||
            !integ::digest_equal_ct(got.bytes, exp16)) return false;
    }
    uint8_t manual_hash[32]{};
    if (!integ::sha256_oneshot(manual, sizeof(manual), manual_hash) ||
        !integ::digest_equal_ct(got_stripe.bytes, manual_hash)) {
        std::fprintf(stderr, "FAIL [stripe_preimage]: mismatch vs manual byte preimage\n");
        return false;
    }

    lynx_integrity_t auth{};
    auth.scheme          = LYNX_STRIPE_SHA256;
    auth.stripe_id       = 42u;
    auth.generation      = 9u;
    auth.expected_digest = got_stripe;
    if (integ::verify_stripe_digest(wire_hash, &auth, shards, 2u, 128u) != LYNX_SUCCESS) return false;
    auth.generation = 8u;
    if (integ::verify_stripe_digest(wire_hash, &auth, shards, 2u, 128u) != LYNX_INTEGRITY_FAILURE) return false;
    auth.generation = 9u;
    auth.stripe_id  = 43u;
    if (integ::verify_stripe_digest(wire_hash, &auth, shards, 2u, 128u) != LYNX_INTEGRITY_FAILURE) return false;
    auth.stripe_id = 42u;
    lynx_hash_t wrong_wire = wire_hash;
    wrong_wire.bytes[0] ^= 0x01u;
    if (integ::verify_stripe_digest(wrong_wire, &auth, shards, 2u, 128u) != LYNX_INTEGRITY_FAILURE) return false;

    const lynx_ro_t one_shard[1] = {{zero_4k.data(), zero_4k.size()}};
    lynx_hash_t one_stripe{};
    if (integ::compute_stripe_digest(wire_hash, 1u, 2u, one_shard, 1u, 4096u, &one_stripe) != LYNX_SUCCESS ||
        integ::digest_equal_ct(one_stripe.bytes, got_leaf.bytes)) {
        std::fprintf(stderr, "FAIL [domain_sep]: stripe and leaf hashes collided!\n");
        return false;
    }
    return true;
}

bool test_preread_auth_and_vtc_atomicity() {
    lynx_hash_t wire_hash{};
    if (!parse_hex32("fd9750b3f4e3fa66396c98b172d2e2298b5ace8fa3ae0f5e3b542a2e4cc0bbfc", wire_hash.bytes)) {
        return false;
    }

    const lynx_mask_t empty_mask = {{0u, 0u, 0u, 0u}};
    const lynx_leaf_t dummy_leaf = {1u, wire_hash};

    /* 1. Pre-read auth acceptance matrix across all modes (incl. unknown mode & BOUNDED_DISTANCE). */
    if (integ::validate_ec_auth_preread(static_cast<LynxEcMode>(99u), nullptr) != LYNX_INVALID_ARGUMENT ||
        integ::validate_ec_auth_preread(LYNX_EC_BOUNDED_DISTANCE, nullptr) != LYNX_SUCCESS) {
        std::fprintf(stderr, "FAIL [preread_matrix_basic]\n");
        return false;
    }
    {
        lynx_integrity_t bad_sch{};
        bad_sch.scheme      = 99u;
        if (integ::validate_ec_auth_preread(LYNX_EC_BOUNDED_DISTANCE, &bad_sch) != LYNX_INVALID_ARGUMENT) {
            std::fprintf(stderr, "FAIL [preread_bounded_bad_scheme]\n");
            return false;
        }
    }

    const LynxEcMode auth_modes[1] = {LYNX_EC_AUTH_PMDS};
    for (const LynxEcMode mode : auth_modes) {
        if (integ::validate_ec_auth_preread(mode, nullptr) != LYNX_AUTH_REQUIRED ||
            integ::verify_and_commit_stripe(mode, wire_hash, nullptr, true, 2u, 3u, 64u, nullptr, empty_mask, nullptr, &xor_parity_verify_cb, kEmptyCtx) != LYNX_AUTH_REQUIRED) {
            std::fprintf(stderr, "FAIL [preread_null_auth]: mode=%u\n", mode);
            return false;
        }
        lynx_integrity_t leaf_auth{};
        leaf_auth.scheme      = LYNX_LEAF_SHA256;
        leaf_auth.leaves      = &dummy_leaf;
        leaf_auth.leaf_count  = 1u;
        if (integ::validate_ec_auth_preread(mode, &leaf_auth) != LYNX_AUTH_REQUIRED ||
            integ::verify_and_commit_stripe(mode, wire_hash, &leaf_auth, true, 2u, 3u, 64u, nullptr, empty_mask, nullptr, &xor_parity_verify_cb, kEmptyCtx) != LYNX_AUTH_REQUIRED) {
            std::fprintf(stderr, "FAIL [preread_leaf_only]: mode=%u\n", mode);
            return false;
        }
        lynx_integrity_t bad_scheme{};
        bad_scheme.scheme      = 99u;
        if (integ::validate_ec_auth_preread(mode, &bad_scheme) != LYNX_AUTH_REQUIRED) return false;
        lynx_integrity_t bad_leaves{};
        bad_leaves.scheme      = LYNX_STRIPE_SHA256;
        bad_leaves.leaves      = &dummy_leaf;
        bad_leaves.leaf_count  = 1u;
        if (integ::validate_ec_auth_preread(mode, &bad_leaves) != LYNX_INVALID_ARGUMENT) return false;
    }

    /* 2. Mandatory VTC even on syndrome == 0 (both empty and non-empty commit masks!) + 0 mutation! */
    const std::size_t S = 128u;
    std::vector<uint8_t> c0(S, 0x11u), c1(S, 0x22u), c2(S, 0x33u); /* 0x11 ^ 0x22 == 0x33 */
    std::vector<uint8_t> s0 = c0, s1 = c1, s2 = c2;
    const lynx_ro_t staged[3] = {{s0.data(), S}, {s1.data(), S}, {s2.data(), S}};
    const lynx_rw_t caller[3] = {{c0.data(), S}, {c1.data(), S}, {c2.data(), S}};

    lynx_hash_t valid_digest{};
    if (integ::compute_stripe_digest(wire_hash, 7u, 100u, staged, 2u, S, &valid_digest) != LYNX_SUCCESS) {
        return false;
    }
    lynx_integrity_t good_auth{};
    good_auth.scheme          = LYNX_STRIPE_SHA256;
    good_auth.stripe_id       = 7u;
    good_auth.generation      = 100u;
    good_auth.expected_digest = valid_digest;

    for (const LynxEcMode mode : {LYNX_EC_BOUNDED_DISTANCE, LYNX_EC_AUTH_PMDS}) {
        if (integ::verify_and_commit_stripe(mode, wire_hash, &good_auth, true, 2u, 3u, S, staged, empty_mask, caller, &xor_parity_verify_cb, kEmptyCtx) != LYNX_SUCCESS) {
            std::fprintf(stderr, "FAIL [vtc_syn0_ok]: mode=%u\n", mode);
            return false;
        }
    }

    /* Stealth valid-syndrome wrong codeword with BOTH empty & non-empty commit_mask -> LYNX_INTEGRITY_FAILURE + 0 mutations! */
    lynx_integrity_t bad_auth = good_auth;
    bad_auth.expected_digest.bytes[31] ^= 0x80u;
    lynx_mask_t commit_node1{};
    commit_node1.words[0] = UINT64_C(1) << 1u;
    for (const LynxEcMode mode : {LYNX_EC_BOUNDED_DISTANCE, LYNX_EC_AUTH_PMDS}) {
        const std::vector<uint8_t> sc0 = c0, sc1 = c1, sc2 = c2;
        if (integ::verify_and_commit_stripe(mode, wire_hash, &bad_auth, true, 2u, 3u, S, staged, empty_mask, caller, &xor_parity_verify_cb, kEmptyCtx) != LYNX_INTEGRITY_FAILURE ||
            integ::verify_and_commit_stripe(mode, wire_hash, &bad_auth, true, 2u, 3u, S, staged, commit_node1, caller, &xor_parity_verify_cb, kEmptyCtx) != LYNX_INTEGRITY_FAILURE ||
            c0 != sc0 || c1 != sc1 || c2 != sc2) {
            std::fprintf(stderr, "FAIL [vtc_syn0_must_reject]: mode=%u\n", mode);
            return false;
        }
    }

    /* 3. Repair commit path (using std::copy so vector pointers in caller[]/staged[] stay 100% valid!). */
    std::vector<uint8_t> repaired_s1(S, 0x77u);
    std::vector<uint8_t> repaired_p2(S, static_cast<uint8_t>(0x11u ^ 0x77u));
    std::copy(repaired_p2.begin(), repaired_p2.end(), c2.begin());
    std::copy(repaired_p2.begin(), repaired_p2.end(), s2.begin());
    const lynx_ro_t rep_staged[3] = {{s0.data(), S}, {repaired_s1.data(), S}, {s2.data(), S}};
    lynx_hash_t rep_digest{};
    if (integ::compute_stripe_digest(wire_hash, 7u, 101u, rep_staged, 2u, S, &rep_digest) != LYNX_SUCCESS) {
        return false;
    }
    lynx_integrity_t rep_auth{};
    rep_auth.scheme          = LYNX_STRIPE_SHA256;
    rep_auth.stripe_id       = 7u;
    rep_auth.generation      = 101u;
    rep_auth.expected_digest = rep_digest;

    /* 3a. Valid parity + bad digest with non-empty commit_mask isolates digest check cleanly! */
    const ParityCfg dist_cfg = {LYNX_UNSUPPORTED};
    const lynx_ro_t dist_ctx = {&dist_cfg, sizeof(dist_cfg)};
    const std::vector<uint8_t> snap_c0 = c0, snap_c1 = c1, snap_c2 = c2;
    {
        lynx_integrity_t bad_rep_auth = rep_auth;
        bad_rep_auth.expected_digest.bytes[0] ^= 0x01u;
        g_parity_cb_calls = 0u;
        if (integ::verify_and_commit_stripe(LYNX_EC_AUTH_PMDS, wire_hash, &bad_rep_auth, false, 2u, 3u, S, rep_staged, commit_node1, caller, &xor_parity_verify_cb, dist_ctx) != LYNX_INTEGRITY_FAILURE ||
            g_parity_cb_calls != 1u ||
            c0 != snap_c0 || c1 != snap_c1 || c2 != snap_c2) {
            std::fprintf(stderr, "FAIL [vtc_valid_parity_bad_digest]\n");
            return false;
        }
    }

    /* 3b. Flip 1 bit in staged node 1 -> distinct parity-callback error fires BEFORE digest! */
    repaired_s1[63] ^= 0x01u;
    g_parity_cb_calls = 0u;
    if (integ::verify_and_commit_stripe(LYNX_EC_AUTH_PMDS, wire_hash, &rep_auth, false, 2u, 3u, S, rep_staged, commit_node1, caller, &xor_parity_verify_cb, dist_ctx) != LYNX_UNSUPPORTED ||
        g_parity_cb_calls != 1u ||
        c0 != snap_c0 || c1 != snap_c1 || c2 != snap_c2) {
        std::fprintf(stderr, "FAIL [vtc_parity_stage_order]\n");
        return false;
    }

    /* 3c. Unchanged survivor mismatch: LYNX_INTEGRITY_FAILURE in AUTH_PMDS/MK, LYNX_UNCORRECTABLE in BOUNDED_DISTANCE! */
    repaired_s1[63] ^= 0x01u;
    s0[0] ^= 0xFFu;
    g_parity_cb_calls = 0u;
    if (integ::verify_and_commit_stripe(LYNX_EC_AUTH_PMDS, wire_hash, &rep_auth, false, 2u, 3u, S, rep_staged, commit_node1, caller, &xor_parity_verify_cb, dist_ctx) != LYNX_INTEGRITY_FAILURE ||
        integ::verify_and_commit_stripe(LYNX_EC_BOUNDED_DISTANCE, wire_hash, &rep_auth, false, 2u, 3u, S, rep_staged, commit_node1, caller, &xor_parity_verify_cb, dist_ctx) != LYNX_UNCORRECTABLE ||
        g_parity_cb_calls != 0u ||
        c0 != snap_c0 || c1 != snap_c1 || c2 != snap_c2) {
        std::fprintf(stderr, "FAIL [vtc_unchanged_survivor_reject]\n");
        return false;
    }

    /* 3d. Restore s0 -> VTC passes and commits ONLY node 1! */
    s0[0] ^= 0xFFu;
    if (integ::verify_and_commit_stripe(LYNX_EC_AUTH_PMDS, wire_hash, &rep_auth, false, 2u, 3u, S, rep_staged, commit_node1, caller, &xor_parity_verify_cb, dist_ctx) != LYNX_SUCCESS ||
        c0 != snap_c0 || c1 != repaired_s1 || c2 != snap_c2) {
        std::fprintf(stderr, "FAIL [vtc_commit_ok]\n");
        return false;
    }

    /* 3e. Erased shard reconstructed to all-zero (syndrome_is_zero == true, commit_mask non-empty). */
    std::vector<uint8_t> zero_s1(S, 0x00u);
    std::vector<uint8_t> zero_p2 = s0;
    std::copy(zero_p2.begin(), zero_p2.end(), c2.begin());
    const lynx_ro_t z_staged[3] = {{s0.data(), S}, {zero_s1.data(), S}, {zero_p2.data(), S}};
    lynx_hash_t z_digest{};
    if (integ::compute_stripe_digest(wire_hash, 7u, 102u, z_staged, 2u, S, &z_digest) != LYNX_SUCCESS) {
        return false;
    }
    lynx_integrity_t z_auth = rep_auth;
    z_auth.generation      = 102u;
    z_auth.expected_digest = z_digest;
    std::fill(c1.begin(), c1.end(), 0xEEu);
    if (integ::verify_and_commit_stripe(LYNX_EC_AUTH_PMDS, wire_hash, &z_auth, true, 2u, 3u, S, z_staged, commit_node1, caller, &xor_parity_verify_cb, kEmptyCtx) != LYNX_SUCCESS ||
        c1 != zero_s1) {
        std::fprintf(stderr, "FAIL [vtc_syn0_erased_commit]\n");
        return false;
    }

    /* 4. Multi-leaf partial-repair VTC atomicity & canonical (node, offset) ordering! */
    const lynx_range_t ranges[2] = {
        {0u, LYNX_STORED, 0u,    64u},
        {0u, LYNX_STORED, 4096u, 64u},
    };
    std::vector<uint8_t> lp0(64u, 0xA1u), lp1(64u, 0xB2u);
    std::vector<uint8_t> out0(64u, 0xCCu), out1(64u, 0xDDu);
    const lynx_ro_t st_leaves[2]  = {{lp0.data(), 64u}, {lp1.data(), 64u}};
    const lynx_rw_t dst_leaves[2] = {{out0.data(), 64u}, {out1.data(), 64u}};

    lynx_leaf_t leaves[2]{};
    leaves[0].generation = 5u;
    leaves[1].generation = 6u;
    if (integ::compute_leaf_digest(wire_hash, 99u, 5u, ranges[0], lp0.data(), 64u, &leaves[0].digest) != LYNX_SUCCESS ||
        integ::compute_leaf_digest(wire_hash, 99u, 6u, ranges[1], lp1.data(), 64u, &leaves[1].digest) != LYNX_SUCCESS) {
        return false;
    }

    lynx_integrity_t leaf_auth{};
    leaf_auth.scheme      = LYNX_LEAF_SHA256;
    leaf_auth.stripe_id   = 99u;
    leaf_auth.generation  = 6u;
    leaf_auth.leaves      = leaves;
    leaf_auth.leaf_count  = 2u;

    lp1[0] ^= 0x01u;
    if (integ::verify_and_commit_leaves(wire_hash, &leaf_auth, ranges, st_leaves, dst_leaves, 2u) != LYNX_INTEGRITY_FAILURE ||
        out0 != std::vector<uint8_t>(64u, 0xCCu) ||
        out1 != std::vector<uint8_t>(64u, 0xDDu)) {
        std::fprintf(stderr, "FAIL [leaf_vtc_atomic_abort]\n");
        return false;
    }
    lp1[0] ^= 0x01u;

    const lynx_range_t bad_order[2] = {ranges[1], ranges[0]};
    if (integ::verify_and_commit_leaves(wire_hash, &leaf_auth, bad_order, st_leaves, dst_leaves, 2u) != LYNX_BAD_SLICE ||
        out0 != std::vector<uint8_t>(64u, 0xCCu)) {
        std::fprintf(stderr, "FAIL [leaf_canonical_order]\n");
        return false;
    }

    leaf_auth.generation = 5u;
    if (integ::verify_and_commit_leaves(wire_hash, &leaf_auth, ranges, st_leaves, dst_leaves, 2u) != LYNX_INTEGRITY_FAILURE) {
        std::fprintf(stderr, "FAIL [leaf_future_gen]\n");
        return false;
    }
    leaf_auth.generation = 6u;

    if (integ::verify_and_commit_leaves(wire_hash, &leaf_auth, ranges, st_leaves, dst_leaves, 2u) != LYNX_SUCCESS ||
        out0 != lp0 || out1 != lp1) {
        std::fprintf(stderr, "FAIL [leaf_vtc_commit_ok]\n");
        return false;
    }

    return true;
}

bool test_r2_and_r3_a3_regressions() {
    lynx_hash_t wire_hash{};
    if (!parse_hex32("fd9750b3f4e3fa66396c98b172d2e2298b5ace8fa3ae0f5e3b542a2e4cc0bbfc", wire_hash.bytes)) {
        return false;
    }
    const std::size_t S = 64u;
    std::vector<uint8_t> A(S, 0x12u), B(S, 0x34u), P(S, static_cast<uint8_t>(0x12u ^ 0x34u));
    std::vector<uint8_t> P_caller_copy = P; /* Distinct copy to isolate survivor-overlap check! */
    std::vector<uint8_t> out0(S, 0xAAu), out1(S, 0xBBu), out2(S, 0xCCu);
    const lynx_ro_t staged[3] = {{A.data(), S}, {B.data(), S}, {P.data(), S}};

    lynx_hash_t digest{};
    if (integ::compute_stripe_digest(wire_hash, 10u, 1u, staged, 2u, S, &digest) != LYNX_SUCCESS) {
        return false;
    }
    lynx_integrity_t auth{};
    auth.scheme          = LYNX_STRIPE_SHA256;
    auth.stripe_id       = 10u;
    auth.generation      = 1u;
    auth.expected_digest = digest;

    /* 1. [P0-1 + A3-P1-1 + A3-P2-7] Cross-buffer, isolated survivor, metadata & parity_ctx overlaps! */
    {
        lynx_mask_t mask_01{};
        mask_01.words[0] = 0x3u;
        lynx_mask_t mask_0{};
        mask_0.words[0] = 0x1u;

        /* 1a. caller[0] == staged[1] */
        const std::vector<uint8_t> snap_B = B, snap_out1 = out1, snap_P = P;
        const lynx_rw_t ov_staged_b[3] = {{B.data(), S}, {out1.data(), S}, {P_caller_copy.data(), S}};
        if (integ::verify_and_commit_stripe(
                LYNX_EC_AUTH_PMDS, wire_hash, &auth, false, 2u, 3u, S,
                staged, mask_01, ov_staged_b, &xor_parity_verify_cb, kEmptyCtx) != LYNX_OVERLAP ||
            B != snap_B || out1 != snap_out1) {
            std::fprintf(stderr, "FAIL [p0_1_stripe_dst_overlaps_next_src]\n");
            return false;
        }

        /* 1b. caller[0] == caller[1] */
        const std::vector<uint8_t> snap_out0 = out0;
        const lynx_rw_t ov_dst_dst[3] = {{out0.data(), S}, {out0.data(), S}, {P_caller_copy.data(), S}};
        if (integ::verify_and_commit_stripe(
                LYNX_EC_AUTH_PMDS, wire_hash, &auth, false, 2u, 3u, S,
                staged, mask_01, ov_dst_dst, &xor_parity_verify_cb, kEmptyCtx) != LYNX_OVERLAP ||
            out0 != snap_out0) {
            std::fprintf(stderr, "FAIL [p0_1_stripe_dst_overlaps_dst]\n");
            return false;
        }

        /* 1c. Isolated survivor overlap: caller[0] == caller[2] (P_caller_copy != staged[2] P)! */
        const std::vector<uint8_t> snap_Pc = P_caller_copy;
        const lynx_rw_t ov_surv[3] = {{P_caller_copy.data(), S}, {B.data(), S}, {P_caller_copy.data(), S}};
        if (integ::verify_and_commit_stripe(
                LYNX_EC_AUTH_PMDS, wire_hash, &auth, false, 2u, 3u, S,
                staged, mask_0, ov_surv, &xor_parity_verify_cb, kEmptyCtx) != LYNX_OVERLAP ||
            P_caller_copy != snap_Pc) {
            std::fprintf(stderr, "FAIL [p0_1_stripe_dst_overlaps_isolated_survivor]\n");
            return false;
        }

        /* 1d. Partial self-overlap */
        std::vector<uint8_t> big(S + 16u, 0x12u);
        const std::vector<uint8_t> snap_big = big;
        const lynx_ro_t st_part[3] = {{big.data(), S}, {B.data(), S}, {P.data(), S}};
        const lynx_rw_t cl_part[3] = {{big.data() + 8u, S}, {B.data(), S}, {P_caller_copy.data(), S}};
        if (integ::verify_and_commit_stripe(
                LYNX_EC_AUTH_PMDS, wire_hash, &auth, false, 2u, 3u, S,
                st_part, mask_0, cl_part, &xor_parity_verify_cb, kEmptyCtx) != LYNX_OVERLAP ||
            big != snap_big) {
            std::fprintf(stderr, "FAIL [p0_1_stripe_partial_self_overlap]\n");
            return false;
        }

        /* 1e. Live metadata overlaps: caller_shards, staged_shards, &auth, &wire_hash, &commit_mask */
        {
            struct MetaWrap {
                lynx_rw_t        cl[3];
                lynx_ro_t        st[3];
                lynx_integrity_t a;
                lynx_hash_t      wh;
                lynx_mask_t      cm;
                uint8_t          pad[S];
            } mw{};
            mw.st[0] = staged[0]; mw.st[1] = staged[1]; mw.st[2] = staged[2];
            mw.a     = auth;
            mw.wh    = wire_hash;
            mw.cm    = mask_0;
            void* meta_targets[5] = {&mw.cl[0], &mw.st[0], &mw.a, &mw.wh, &mw.cm};
            for (void* tgt : meta_targets) {
                mw.cl[0] = {tgt, S};
                mw.cl[1] = {B.data(), S};
                mw.cl[2] = {P_caller_copy.data(), S};
                if (integ::verify_and_commit_stripe(
                        LYNX_EC_AUTH_PMDS, mw.wh, &mw.a, false, 2u, 3u, S,
                        mw.st, mw.cm, mw.cl, &xor_parity_verify_cb, kEmptyCtx) != LYNX_OVERLAP) {
                    std::fprintf(stderr, "FAIL [p0_1_stripe_all_metadata_overlaps]\n");
                    return false;
                }
            }
        }

        /* 1f. [A3-P1-1] parity_ctx overlapping committed destination OR survivor OR partial OR null+len! */
        {
            const lynx_rw_t cl_ok[3] = {{out0.data(), S}, {B.data(), S}, {P_caller_copy.data(), S}};
            const lynx_ro_t ctx_on_dst  = {out0.data(), 1u};
            const lynx_ro_t ctx_on_part = {out0.data() + 16u, 8u};
            const lynx_ro_t ctx_on_surv = {P_caller_copy.data(), 1u};
            const lynx_ro_t ctx_bad_nul = {nullptr, 16u};
            g_parity_cb_calls = 0u;
            if (integ::verify_and_commit_stripe(
                    LYNX_EC_AUTH_PMDS, wire_hash, &auth, false, 2u, 3u, S,
                    staged, mask_0, cl_ok, &xor_parity_verify_cb, ctx_on_dst) != LYNX_OVERLAP ||
                integ::verify_and_commit_stripe(
                    LYNX_EC_AUTH_PMDS, wire_hash, &auth, false, 2u, 3u, S,
                    staged, mask_0, cl_ok, &xor_parity_verify_cb, ctx_on_part) != LYNX_OVERLAP ||
                integ::verify_and_commit_stripe(
                    LYNX_EC_AUTH_PMDS, wire_hash, &auth, false, 2u, 3u, S,
                    staged, mask_0, cl_ok, &xor_parity_verify_cb, ctx_on_surv) != LYNX_OVERLAP ||
                integ::verify_and_commit_stripe(
                    LYNX_EC_AUTH_PMDS, wire_hash, &auth, false, 2u, 3u, S,
                    staged, mask_0, cl_ok, &xor_parity_verify_cb, ctx_bad_nul) != LYNX_INVALID_ARGUMENT ||
                g_parity_cb_calls != 0u ||
                out0 != snap_out0 || P_caller_copy != snap_Pc) {
                std::fprintf(stderr, "FAIL [a3_p1_1_parity_ctx_overlap]\n");
                return false;
            }
        }

        /* 1g. Permitted exact same-index alias + valid disjoint parity_ctx -> LYNX_SUCCESS! */
        const ParityCfg valid_cfg = {LYNX_INTEGRITY_FAILURE};
        const lynx_ro_t valid_ctx = {&valid_cfg, sizeof(valid_cfg)};
        const lynx_rw_t cl_alias_ok[3] = {{A.data(), S}, {out1.data(), S}, {P_caller_copy.data(), S}};
        if (integ::verify_and_commit_stripe(
                LYNX_EC_AUTH_PMDS, wire_hash, &auth, false, 2u, 3u, S,
                staged, mask_01, cl_alias_ok, &xor_parity_verify_cb, valid_ctx) != LYNX_SUCCESS ||
            out1 != B || P != snap_P) {
            std::fprintf(stderr, "FAIL [p0_1_stripe_exact_self_alias_ok]\n");
            return false;
        }
    }

    /* 2. [P0-1 + A3-P2-7] Cross-leaf, partial self-overlap & ALL 6 leaf metadata overlaps! */
    {
        const lynx_range_t rng[2] = {
            {0u, LYNX_STORED, 0u,    S},
            {0u, LYNX_STORED, 4096u, S},
        };
        std::vector<uint8_t> lp0(S + 16u, 0x51u), lp1(S, 0x62u);
        std::vector<uint8_t> d0(S, 0xEEu), d1(S, 0xFFu);
        const lynx_ro_t st_l[2] = {{lp0.data(), S}, {lp1.data(), S}};

        lynx_leaf_t leaves[2]{};
        leaves[0].generation = 1u;
        leaves[1].generation = 1u;
        if (integ::compute_leaf_digest(wire_hash, 55u, 1u, rng[0], lp0.data(), S, &leaves[0].digest) != LYNX_SUCCESS ||
            integ::compute_leaf_digest(wire_hash, 55u, 1u, rng[1], lp1.data(), S, &leaves[1].digest) != LYNX_SUCCESS) {
            return false;
        }
        lynx_integrity_t lauth{};
        lauth.scheme      = LYNX_LEAF_SHA256;
        lauth.stripe_id   = 55u;
        lauth.generation  = 1u;
        lauth.leaves      = leaves;
        lauth.leaf_count  = 2u;

        const std::vector<uint8_t> snap_lp0 = lp0, snap_lp1 = lp1, snap_d0 = d0, snap_d1 = d1;
        const lynx_rw_t ov_cross[2] = {{lp1.data(), S}, {d1.data(), S}};
        const lynx_rw_t ov_dd[2]    = {{d0.data(), S}, {d0.data(), S}};
        const lynx_rw_t ov_self[2]  = {{lp0.data() + 1u, S}, {d1.data(), S}};
        if (integ::verify_and_commit_leaves(wire_hash, &lauth, rng, st_l, ov_cross, 2u) != LYNX_OVERLAP ||
            integ::verify_and_commit_leaves(wire_hash, &lauth, rng, st_l, ov_dd, 2u) != LYNX_OVERLAP ||
            integ::verify_and_commit_leaves(wire_hash, &lauth, rng, st_l, ov_self, 2u) != LYNX_OVERLAP ||
            lp0 != snap_lp0 || lp1 != snap_lp1 || d0 != snap_d0 || d1 != snap_d1) {
            std::fprintf(stderr, "FAIL [p0_1_leaf_overlaps]\n");
            return false;
        }

        /* All 6 leaf metadata spans overlapped individually */
        struct LeafMetaWrap {
            lynx_hash_t      wh;
            lynx_integrity_t a;
            lynx_leaf_t      lv[2];
            lynx_range_t     rg[2];
            lynx_ro_t        st[2];
            lynx_rw_t        ds[2];
            uint8_t          pad[S];
        } lmw{};
        lmw.wh = wire_hash; lmw.lv[0] = leaves[0]; lmw.lv[1] = leaves[1];
        lmw.a = lauth; lmw.a.leaves = lmw.lv;
        lmw.rg[0] = rng[0]; lmw.rg[1] = rng[1];
        lmw.st[0] = st_l[0]; lmw.st[1] = st_l[1];
        void* lmeta[6] = {&lmw.wh, &lmw.a, &lmw.lv[0], &lmw.rg[0], &lmw.st[0], &lmw.ds[0]};
        for (void* tgt : lmeta) {
            lmw.ds[0] = {tgt, S};
            lmw.ds[1] = {d1.data(), S};
            if (integ::verify_and_commit_leaves(lmw.wh, &lmw.a, lmw.rg, lmw.st, lmw.ds, 2u) != LYNX_OVERLAP) {
                std::fprintf(stderr, "FAIL [p0_1_leaf_all_6_metadata_overlaps]\n");
                return false;
            }
        }

        const lynx_rw_t alias_ok[2] = {{lp0.data(), S}, {d1.data(), S}};
        if (integ::verify_and_commit_leaves(wire_hash, &lauth, rng, st_l, alias_ok, 2u) != LYNX_SUCCESS ||
            d1 != lp1) {
            std::fprintf(stderr, "FAIL [p0_1_leaf_exact_self_alias_ok]\n");
            return false;
        }
    }

    /* 3. [P1-8] Parity-only corruption with VALID data digest MUST be rejected before commit! */
    {
        std::vector<uint8_t> bad_P = P;
        bad_P[7] ^= 0x01u;
        const lynx_ro_t bad_par_staged[3] = {{A.data(), S}, {B.data(), S}, {bad_P.data(), S}};
        const lynx_rw_t cl[3] = {{A.data(), S}, {B.data(), S}, {out2.data(), S}};
        lynx_mask_t commit_p{};
        commit_p.words[0] = UINT64_C(1) << 2u;
        const std::vector<uint8_t> snap_out2 = out2;

        if (integ::verify_and_commit_stripe(
                LYNX_EC_AUTH_PMDS, wire_hash, &auth, false, 2u, 3u, S,
                staged, commit_p, cl, nullptr, kEmptyCtx) != LYNX_INVALID_ARGUMENT ||
            out2 != snap_out2) {
            std::fprintf(stderr, "FAIL [p1_8_missing_parity_cb]\n");
            return false;
        }
        if (integ::verify_and_commit_stripe(
                LYNX_EC_AUTH_PMDS, wire_hash, &auth, false, 2u, 3u, S,
                bad_par_staged, commit_p, cl, &xor_parity_verify_cb, kEmptyCtx) != LYNX_INTEGRITY_FAILURE ||
            out2 != snap_out2) {
            std::fprintf(stderr, "FAIL [p1_8_corrupt_parity_reject]\n");
            return false;
        }
        if (integ::verify_and_commit_stripe(
                LYNX_EC_AUTH_PMDS, wire_hash, &auth, false, 2u, 3u, S,
                staged, commit_p, cl, &xor_parity_verify_cb, kEmptyCtx) != LYNX_SUCCESS ||
            out2 != P) {
            std::fprintf(stderr, "FAIL [p1_8_valid_parity_commit]\n");
            return false;
        }
    }

    /* 4. [A3-P2-1, P2-2, P2-3, P2-4] SHA-256 overflow, invalid oneshot, preflight order & null-before-size! */
    {
        /* 4a. Already-invalid ctx.total_bytes = UINT64_MAX must fail and latch overflow! */
        integ::Sha256Ctx ctx{};
        integ::sha256_init(&ctx);
        ctx.total_bytes = UINT64_MAX;
        ctx.block_len   = 63u;
        ctx.overflow    = false;
        const uint8_t one = 1u;
        uint8_t dummy_out[LYNX_HASH_BYTES];
        std::memset(dummy_out, 0x5Au, sizeof(dummy_out));
        if (integ::sha256_update_checked(&ctx, &one, 1u) ||
            !ctx.overflow ||
            integ::sha256_final_checked(&ctx, dummy_out)) {
            std::fprintf(stderr, "FAIL [a3_p2_1_already_invalid_total_bytes]\n");
            return false;
        }

        /* 4b. sha256_oneshot(nullptr, 1, out) MUST return false and leave out untouched! */
        uint8_t sentinel_out[LYNX_HASH_BYTES];
        std::memset(sentinel_out, 0x5Au, sizeof(sentinel_out));
        if (integ::sha256_oneshot(nullptr, 1u, dummy_out) ||
            std::memcmp(dummy_out, sentinel_out, sizeof(dummy_out)) != 0) {
            std::fprintf(stderr, "FAIL [a3_p2_2_oneshot_invalid_null]\n");
            return false;
        }

        /* 4c. Exact header-aware stripe overflow preflight runs BEFORE parity_verify callback! */
        if (sizeof(std::size_t) >= 8u) {
            const std::size_t over_by_1 = static_cast<std::size_t>(((integ::kSha256MaxBytes - 63u) / 2u) + 1u);
            const lynx_ro_t fake_st[3] = {{A.data(), over_by_1}, {B.data(), over_by_1}, {P.data(), over_by_1}};
            const lynx_rw_t fake_cl[3] = {{A.data(), over_by_1}, {B.data(), over_by_1}, {P.data(), over_by_1}};
            lynx_hash_t h_out{};
            const lynx_mask_t empty_m = {{0u, 0u, 0u, 0u}};
            g_parity_cb_calls = 0u;
            if (integ::compute_stripe_digest(wire_hash, 1u, 1u, fake_st, 2u, over_by_1, &h_out) != LYNX_OVERFLOW ||
                integ::verify_and_commit_stripe(
                    LYNX_EC_AUTH_PMDS, wire_hash, &auth, true, 2u, 3u, over_by_1,
                    fake_st, empty_m, fake_cl, &xor_parity_verify_cb, kEmptyCtx) != LYNX_OVERFLOW ||
                g_parity_cb_calls != 0u) {
                std::fprintf(stderr, "FAIL [a3_p2_3_stripe_overflow_before_parity]\n");
                return false;
            }
            const lynx_range_t huge_rng = {0u, LYNX_STORED, 0u, integ::kSha256MaxBytes};
            if (integ::compute_leaf_digest(wire_hash, 1u, 1u, huge_rng, A.data(), static_cast<std::size_t>(integ::kSha256MaxBytes), &h_out) != LYNX_OVERFLOW) {
                std::fprintf(stderr, "FAIL [p2_9_leaf_len_overflow]\n");
                return false;
            }
        }

        /* 4d. [A3-P2-4] Positive-length null buffer returns LYNX_INVALID_ARGUMENT BEFORE LYNX_INVALID_SIZE! */
        const lynx_range_t rng64 = {0u, LYNX_STORED, 0u, S};
        lynx_hash_t h_out{};
        if (integ::compute_leaf_digest(wire_hash, 1u, 1u, rng64, nullptr, S + 1u, &h_out) != LYNX_INVALID_ARGUMENT) {
            std::fprintf(stderr, "FAIL [a3_p2_4_leaf_null_before_size]\n");
            return false;
        }
        const lynx_ro_t bad_null_st[3] = {{nullptr, S + 1u}, {B.data(), S}, {P.data(), S}};
        const lynx_rw_t cl_ok3[3]      = {{A.data(), S}, {B.data(), S}, {P.data(), S}};
        const lynx_mask_t empty_m      = {{0u, 0u, 0u, 0u}};
        if (integ::compute_stripe_digest(wire_hash, 1u, 1u, bad_null_st, 2u, S, &h_out) != LYNX_INVALID_ARGUMENT ||
            integ::verify_and_commit_stripe(
                LYNX_EC_AUTH_PMDS, wire_hash, &auth, true, 2u, 3u, S,
                bad_null_st, empty_m, cl_ok3, &xor_parity_verify_cb, kEmptyCtx) != LYNX_INVALID_ARGUMENT) {
            std::fprintf(stderr, "FAIL [a3_p2_4_stripe_null_before_size]\n");
            return false;
        }
    }

    /* 5. [P2-10, P2-11, P2-12, A3-P2-8] Preread, mask boundaries, unified leaf validator & result codes! */
    {
        /* 5a. BOUNDED_DISTANCE rejects LYNX_LEAF_SHA256 at preread */
        const lynx_leaf_t dummy_leaf = {1u, wire_hash};
        lynx_integrity_t leaf_auth{};
        leaf_auth.scheme      = LYNX_LEAF_SHA256;
        leaf_auth.leaves      = &dummy_leaf;
        leaf_auth.leaf_count  = 1u;
        const lynx_mask_t empty_mask = {{0u, 0u, 0u, 0u}};
        if (integ::validate_ec_auth_preread(LYNX_EC_BOUNDED_DISTANCE, &leaf_auth) != LYNX_INVALID_ARGUMENT ||
            integ::verify_and_commit_stripe(
                LYNX_EC_BOUNDED_DISTANCE, wire_hash, &leaf_auth, true, 2u, 3u, S,
                nullptr, empty_mask, nullptr, &xor_parity_verify_cb, kEmptyCtx) != LYNX_INVALID_ARGUMENT) {
            std::fprintf(stderr, "FAIL [p2_10_bounded_reject_leaf_preread]\n");
            return false;
        }

        /* 5b. Mask boundaries n=64, 128, 192, 256 (bit n-1 accepted; n<256 bit n rejected) + k=n=1 zero-byte null spans! */
        {
            const lynx_ro_t z_st[1] = {{nullptr, 0u}};
            const lynx_rw_t z_cl[1] = {{nullptr, 0u}};
            if (integ::verify_and_commit_stripe(
                    LYNX_EC_BOUNDED_DISTANCE, wire_hash, nullptr, true, 1u, 1u, 0u,
                    z_st, empty_mask, z_cl, nullptr, kEmptyCtx) != LYNX_SUCCESS) {
                std::fprintf(stderr, "FAIL [a3_p2_8_k1_n1_zero_bytes]\n");
                return false;
            }
            std::vector<lynx_ro_t> st256(256u, {nullptr, 0u});
            std::vector<lynx_rw_t> cl256(256u, {nullptr, 0u});
            for (const std::size_t nb : {std::size_t(64u), std::size_t(128u), std::size_t(192u), std::size_t(256u)}) {
                lynx_mask_t m_ok{};
                m_ok.words[(nb - 1u) >> 6u] = UINT64_C(1) << ((nb - 1u) & 63u);
                if (integ::verify_and_commit_stripe(
                        LYNX_EC_BOUNDED_DISTANCE, wire_hash, nullptr, true, nb, nb, 0u,
                        st256.data(), m_ok, cl256.data(), nullptr, kEmptyCtx) != LYNX_SUCCESS) {
                    std::fprintf(stderr, "FAIL [a3_p2_8_mask_boundary_ok]: n=%zu\n", nb);
                    return false;
                }
                if (nb < 256u) {
                    lynx_mask_t m_bad{};
                    m_bad.words[nb >> 6u] = UINT64_C(1) << (nb & 63u);
                    if (integ::verify_and_commit_stripe(
                            LYNX_EC_BOUNDED_DISTANCE, wire_hash, nullptr, true, nb, nb, 0u,
                            st256.data(), m_bad, cl256.data(), nullptr, kEmptyCtx) != LYNX_INVALID_ARGUMENT) {
                        std::fprintf(stderr, "FAIL [a3_p2_8_mask_boundary_reject]: n=%zu\n", nb);
                        return false;
                    }
                }
            }
        }

        /* 5c. LYNX_INVALID_SIZE on stripe & leaf outputs, plus range off+len boundaries & adjacent/overlapping ranges! */
        {
            const lynx_ro_t short_st[3] = {{A.data(), S - 1u}, {B.data(), S}, {P.data(), S}};
            const lynx_rw_t cl3[3]      = {{A.data(), S}, {B.data(), S}, {P.data(), S}};
            if (integ::verify_and_commit_stripe(
                    LYNX_EC_AUTH_PMDS, wire_hash, &auth, true, 2u, 3u, S,
                    short_st, empty_mask, cl3, &xor_parity_verify_cb, kEmptyCtx) != LYNX_INVALID_SIZE) {
                std::fprintf(stderr, "FAIL [a3_p2_8_stripe_invalid_size]\n");
                return false;
            }
            lynx_hash_t h{};
            const lynx_range_t ovf_rng  = {0u, LYNX_STORED, UINT64_MAX - 63u, 64u};
            const lynx_range_t max_rng  = {0u, LYNX_STORED, UINT64_MAX - 64u, 64u};
            const lynx_range_t bad_node = {256u, LYNX_STORED, 0u, 64u};
            const lynx_range_t non_st   = {0u, 1u, 0u, S};
            const lynx_range_t zero_l   = {0u, LYNX_STORED, 0u, 0u};
            if (integ::compute_leaf_digest(wire_hash, 1u, 0u, ovf_rng, A.data(), S, &h) != LYNX_OVERFLOW ||
                integ::compute_leaf_digest(wire_hash, 1u, 0u, max_rng, A.data(), S, &h) != LYNX_SUCCESS ||
                integ::compute_leaf_digest(wire_hash, 1u, 0u, bad_node, A.data(), S, &h) != LYNX_INVALID_ARGUMENT ||
                integ::compute_leaf_digest(wire_hash, 1u, 0u, non_st, A.data(), S, &h) != LYNX_INVALID_ARGUMENT ||
                integ::compute_leaf_digest(wire_hash, 1u, 0u, zero_l, A.data(), 0u, &h) != LYNX_BAD_SLICE) {
                std::fprintf(stderr, "FAIL [a3_p2_8_leaf_range_bounds]\n");
                return false;
            }

            /* Adjacent [0,64),[64,128) accepted; overlapping [0,64),[63,127) -> LYNX_BAD_SLICE; short output -> LYNX_INVALID_SIZE */
            const lynx_range_t adj[2] = {{0u, LYNX_STORED, 0u, S}, {0u, LYNX_STORED, S, S}};
            const lynx_range_t ovl[2] = {{0u, LYNX_STORED, 0u, S}, {0u, LYNX_STORED, S - 1u, S}};
            lynx_leaf_t adj_lv[2]{};
            adj_lv[0].generation = 0u; adj_lv[1].generation = 0u;
            if (integ::compute_leaf_digest(wire_hash, 1u, 0u, adj[0], A.data(), S, &adj_lv[0].digest) != LYNX_SUCCESS ||
                integ::compute_leaf_digest(wire_hash, 1u, 0u, adj[1], B.data(), S, &adj_lv[1].digest) != LYNX_SUCCESS) {
                return false;
            }
            lynx_integrity_t g0_auth{};
            g0_auth.scheme      = LYNX_LEAF_SHA256;
            g0_auth.stripe_id   = 1u;
            g0_auth.generation  = 0u;
            g0_auth.leaves      = adj_lv;
            g0_auth.leaf_count  = 2u;
            const lynx_ro_t pl2[2]    = {{A.data(), S}, {B.data(), S}};
            const lynx_rw_t short_o[2] = {{out0.data(), S - 1u}, {out1.data(), S}};
            const lynx_rw_t good_o[2]  = {{out0.data(), S}, {out1.data(), S}};
            if (integ::verify_leaf_digests(wire_hash, &g0_auth, ovl, pl2, 2u) != LYNX_BAD_SLICE ||
                integ::verify_and_commit_leaves(wire_hash, &g0_auth, adj, pl2, short_o, 2u) != LYNX_INVALID_SIZE ||
                integ::verify_and_commit_leaves(wire_hash, &g0_auth, adj, pl2, good_o, 2u) != LYNX_SUCCESS) {
                std::fprintf(stderr, "FAIL [a3_p2_8_leaf_adj_ovl_size]\n");
                return false;
            }
            /* auth->generation == 0 with leaf.generation == 1 MUST fail LYNX_INTEGRITY_FAILURE! */
            adj_lv[0].generation = 1u;
            if (integ::verify_leaf_digests(wire_hash, &g0_auth, adj, pl2, 2u) != LYNX_INTEGRITY_FAILURE) {
                std::fprintf(stderr, "FAIL [p2_12_gen0_future_leaf_reject]\n");
                return false;
            }
            /* Leaf metadata count overflow -> LYNX_OVERFLOW */
            if (sizeof(std::size_t) >= 8u) {
                const std::size_t huge_cnt = (SIZE_MAX / sizeof(lynx_leaf_t)) + 1u;
                g0_auth.leaf_count = huge_cnt;
                if (integ::verify_leaf_digests(wire_hash, &g0_auth, adj, pl2, huge_cnt) != LYNX_OVERFLOW) {
                    std::fprintf(stderr, "FAIL [a3_p2_8_leaf_count_overflow]\n");
                    return false;
                }
            }
        }
    }

    return true;
}

bool test_four_leaves() {
    constexpr std::size_t bytes = 257;
    uint8_t src[4][bytes + 4], dst[4][bytes + 4];
    const uint8_t* ptrs[4];
    lynx_range_t ranges[4]{};
    lynx_ro_t staged[4]{};
    lynx_rw_t outputs[4]{};
    lynx_leaf_t leaves[4]{};
    lynx_hash_t wire{};
    lynx_integrity_t auth{};
    auth.scheme = LYNX_LEAF_SHA256;
    auth.leaves = leaves;
    auth.leaf_count = 4;
    for (uint32_t i = 0; i < 4; ++i) {
        ptrs[i] = src[i] + i + 1;
        for (std::size_t j = 0; j < bytes; ++j)
            src[i][j + i + 1] = static_cast<uint8_t>(j * 17 + i);
        ranges[i] = {i, LYNX_STORED, 0, bytes};
        staged[i] = {ptrs[i], bytes};
        outputs[i] = {dst[i] + 1, bytes};
        if (integ::compute_leaf_digest(wire, 0, 0, ranges[i], ptrs[i], bytes,
                                       &leaves[i].digest) != LYNX_SUCCESS) return false;
    }
    std::memset(dst, 0xcd, sizeof(dst));
    for (auto& leaf : leaves) {
        leaf.digest.bytes[31] ^= 1u;
        if (integ::verify_and_commit_leaves(wire, &auth, ranges, staged, outputs, 4)
            != LYNX_INTEGRITY_FAILURE) return false;
        for (const auto& row : dst)
            for (auto value : row) if (value != 0xcd) return false;
        leaf.digest.bytes[31] ^= 1u;
    }
    if (integ::verify_and_commit_leaves(wire, &auth, ranges, staged, outputs, 4)
        != LYNX_SUCCESS) return false;
    for (unsigned i = 0; i < 4; ++i)
        if (std::memcmp(ptrs[i], dst[i] + 1, bytes) != 0) return false;

#if defined(LYNX_HAS_X86_SHANI) && defined(LYNX_HAS_SSSE3_KERNELS)
    if (lynx_internal::x86_has_shani()) {
        for (unsigned blocks : {0u, 1u, 3u, 4u}) {
            uint32_t sw[8][4], hw0[16], hw1[16];
            for (unsigned r = 0; r < 8; ++r) {
                for (unsigned l = 0; l < 4; ++l) {
                    const uint32_t v = 0x1020304u * (4u * r + l + 1u);
                    sw[r][l] = v;
                    if (l < 2u) hw0[2u * r + l] = v;
                    else        hw1[2u * r + (l - 2u)] = v;
                }
            }
            integ::sha256_compress_x4_ssse3(sw, ptrs, blocks);
            integ::sha256_x2_x86_shani(hw0, ptrs, blocks);
            integ::sha256_x2_x86_shani(hw1, ptrs + 2, blocks);
            for (unsigned r = 0; r < 8; ++r) {
                if (hw0[2u * r + 0u] != sw[r][0] || hw0[2u * r + 1u] != sw[r][1] ||
                    hw1[2u * r + 0u] != sw[r][2] || hw1[2u * r + 1u] != sw[r][3]) {
                    return false;
                }
            }
            for (unsigned i = 0; i < 4; ++i) {
                uint32_t single[8];
                for (unsigned r = 0; r < 8; ++r) single[r] = 0x1020304u * (4u * r + i + 1u);
                integ::sha256_x86_shani(single, ptrs[i], blocks);
                for (unsigned r = 0; r < 8; ++r) if (single[r] != sw[r][i]) return false;
            }
        }

        /* FIPS 180-4 padding boundary & 16+2 (1..19 leaf) AVX-512 + SHA-NI split differential checks vs SCALAR! */
        const std::size_t kPadLens[] = {
            1u, 38u, 39u, 46u, 47u, 55u, 56u, 63u, 64u, 119u, 120u, 127u, 128u, 4096u, 65537u
        };
        std::vector<uint8_t> big_buf(65600u);
        for (std::size_t i = 0u; i < big_buf.size(); ++i) {
            big_buf[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
        }
        for (std::size_t cnt : {std::size_t(1u), std::size_t(2u), std::size_t(3u),
                                std::size_t(12u), std::size_t(13u), std::size_t(16u),
                                std::size_t(17u), std::size_t(18u), std::size_t(19u)}) {
            uint64_t     gens[19]{};
            lynx_range_t rgs[19]{};
            lynx_ro_t    pls[19]{};
            lynx_hash_t  ref_d[19]{}, auto_d[19]{};
            lynx_leaf_t  lvs[19]{};
            for (std::size_t i = 0u; i < cnt; ++i) {
                const std::size_t L = kPadLens[(i + cnt) % (sizeof(kPadLens) / sizeof(kPadLens[0]))];
                gens[i] = 10ULL + i;
                rgs[i]  = {static_cast<uint32_t>(i), LYNX_STORED, 0u, static_cast<uint64_t>(L)};
                pls[i]  = {big_buf.data() + (i % 7u), L};
            }
            if (integ::compute_leaf_digests_batch(wire, 77ULL, gens, rgs, pls, cnt, ref_d, LYNX_ISA_SCALAR) != LYNX_SUCCESS ||
                integ::compute_leaf_digests_batch(wire, 77ULL, gens, rgs, pls, cnt, auto_d, LYNX_ISA_AUTO) != LYNX_SUCCESS) {
                return false;
            }
            for (std::size_t i = 0u; i < cnt; ++i) {
                if (std::memcmp(ref_d[i].bytes, auto_d[i].bytes, LYNX_HASH_BYTES) != 0) {
                    return false;
                }
                lvs[i].generation = gens[i];
                lvs[i].digest     = ref_d[i];
            }
            lynx_integrity_t bauth{};
            bauth.scheme      = LYNX_LEAF_SHA256;
            bauth.stripe_id   = 77ULL;
            bauth.generation  = 100ULL;
            bauth.leaves      = lvs;
            bauth.leaf_count  = cnt;
            if (integ::verify_leaf_digests_for_isa(wire, &bauth, rgs, pls, cnt, LYNX_ISA_AUTO) != LYNX_SUCCESS ||
                integ::verify_leaf_digests_for_isa(wire, &bauth, rgs, pls, cnt, LYNX_ISA_SCALAR) != LYNX_SUCCESS) {
                return false;
            }
            lvs[cnt - 1u].digest.bytes[0] ^= 0x01u;
            if (integ::verify_leaf_digests_for_isa(wire, &bauth, rgs, pls, cnt, LYNX_ISA_AUTO) != LYNX_INTEGRITY_FAILURE) {
                return false;
            }
        }
    }
#endif
#if defined(LYNX_HAS_ARM_SHA2)
    if (lynx_internal::arm_has_sha2()) {
        for (unsigned blocks : {0u, 1u, 3u, 4u}) {
            uint32_t sw[8][4], hw[32];
            for (unsigned j = 0; j < 32; ++j)
                sw[j / 4][j % 4] = hw[j] = 0x1020304u * (j + 1);
            integ::sha256_compress_x4_neon(sw, ptrs, blocks);
            integ::sha256_x4_arm_sha2(hw, ptrs, blocks);
            if (std::memcmp(sw, hw, sizeof(sw)) != 0) return false;
            for (unsigned i = 0; i < 4; ++i) {
                uint32_t single[8];
                for (unsigned j = 0; j < 8; ++j) single[j] = 0x1020304u * (4 * j + i + 1);
                integ::sha256_arm_sha2(single, ptrs[i], blocks);
                for (unsigned j = 0; j < 8; ++j) if (single[j] != sw[j][i]) return false;
            }
        }
    }
#endif
    return true;
}


#if defined(LYNX_TEST_WRAP_SCALAR_AUDIT)
std::atomic<bool>     g_scalar_audit_active{false};
std::atomic<uint32_t> g_non_scalar_probe_calls{0u};
#endif

bool test_r3_bug02_scalar_isa_strict_isolation() {
    // Verify LYNX_ISA_SCALAR on SHARED16_R6 (105) + FLAT64_R6 (106) + LRC (300) with
    // LYNX_STRIPE_SHA256 & LYNX_LEAF_SHA256 executes 0 non-scalar kernel/SHA probes across
    // encode, verify, 4..6-loss decode, 1-error BDD/AUTH_PMDS correct, and 1-buf + piece leaf lynx_digest!
    for (lynx_profile_t prof : {LYNX_PROFILE_SHARED16_R6, LYNX_PROFILE_FLAT64_R6, LYNX_PROFILE_LRC_MR_SUMRANK}) {
        lynx_config_t cfg{};
        cfg.profile     = prof;
        cfg.k           = (prof == LYNX_PROFILE_LRC_MR_SUMRANK) ? 12u : 10u;
        cfg.l           = (prof == LYNX_PROFILE_LRC_MR_SUMRANK) ? 2u : 0u;
        cfg.r           = (prof == LYNX_PROFILE_LRC_MR_SUMRANK) ? 4u : 6u;
        cfg.shard_bytes = 61440u; // multiple of 16, 6, 4, and 64 for all 3 profiles

        lynx_plan_t* plan = nullptr;
        if (const auto rc = lynx_plan_create(&cfg, LYNX_ISA_SCALAR, &plan); rc != LYNX_SUCCESS || plan == nullptr) {
            std::fprintf(stderr, "DBG plan_create prof=%u rc=%d\n", unsigned(prof), int(rc)); return false;
        }
        lynx_info_t info{};
        if (lynx_plan_info(plan, &info) != LYNX_SUCCESS || info.isa != LYNX_ISA_SCALAR) {
            lynx_plan_destroy(plan);
            return false;
        }
        const uint32_t k = cfg.k;
        const uint32_t n = info.n;
        const uint32_t m = n - k;
        const std::size_t S = static_cast<std::size_t>(cfg.shard_bytes);

        std::vector<uint8_t> slab(static_cast<std::size_t>(n) * S, 0u);
        std::vector<lynx_ro_t> data_ro(k);
        std::vector<lynx_rw_t> par_rw(m);
        std::vector<lynx_ro_t> all_ro(n);
        std::vector<lynx_rw_t> all_rw(n);
        for (uint32_t i = 0u; i < n; ++i) {
            uint8_t* ptr = slab.data() + static_cast<std::size_t>(i) * S;
            if (i < k) {
                for (std::size_t b = 0u; b < S; ++b) {
                    ptr[b] = static_cast<uint8_t>((i * 53u + b * 17u + 9u) & 0xFFu);
                }
                data_ro[i] = {ptr, S};
            } else {
                par_rw[i - k] = {ptr, S};
            }
            all_ro[i] = {ptr, S};
            all_rw[i] = {ptr, S};
        }

        std::size_t max_ws = 65536u;
        lynx_ec_request_t ec_req_ws{};
        ec_req_ws.mode         = LYNX_EC_BOUNDED_DISTANCE;
        ec_req_ws.error_budget = 2u;
        for (LynxOperation op : {LYNX_OP_ENCODE, LYNX_OP_VERIFY, LYNX_OP_DIGEST, LYNX_OP_CORRECT}) {
            lynx_need_t need{};
            const lynx_ec_request_t* ecp = (op == LYNX_OP_CORRECT) ? &ec_req_ws : nullptr;
            if (const auto rc = lynx_requirements(plan, op, nullptr, ecp, 1u, n + 4u, &need); rc != LYNX_SUCCESS) {
                std::fprintf(stderr, "DBG req prof=%u op=%u rc=%d\n", unsigned(prof), unsigned(op), int(rc)); lynx_plan_destroy(plan); return false;
            }
            if (need.workspace_bytes + need.staging_bytes > max_ws) {
                max_ws = need.workspace_bytes + need.staging_bytes;
            }
        }
        std::vector<uint8_t> ws(max_ws + 128u, 0u);
        uint8_t* const ws_aligned = reinterpret_cast<uint8_t*>(
            (reinterpret_cast<std::uintptr_t>(ws.data()) + 63u) & ~std::uintptr_t{63u});

#if defined(LYNX_TEST_WRAP_SCALAR_AUDIT)
        g_non_scalar_probe_calls.store(0u, std::memory_order_relaxed);
        g_scalar_audit_active.store(true, std::memory_order_seq_cst);
#endif
        bool ok = true;
        do {
            lynx_in_t d_in{};
            d_in.buffers = data_ro.data();
            d_in.count   = k;

            lynx_exec_t exec{};
            exec.workers   = 1u;
            exec.workspace = {ws_aligned, max_ws};

            lynx_hash_t stripe_dig{};
            if (const auto rc = lynx_digest(plan, &d_in, 101ULL, 7ULL, nullptr, &stripe_dig, &exec); rc != LYNX_SUCCESS) {
                std::fprintf(stderr, "DBG stripe_dig prof=%u rc=%d\n", unsigned(prof), int(rc)); ok = false; break;
            }

            lynx_integrity_t auth{};
            auth.scheme          = LYNX_STRIPE_SHA256;
            auth.stripe_id       = 101ULL;
            auth.generation      = 7ULL;
            auth.expected_digest = stripe_dig;
            exec.auth            = &auth;

            lynx_out_t p_out{};
            p_out.buffers = par_rw.data();
            p_out.count   = m;
            if (const auto rc = lynx_encode(plan, &d_in, &p_out, &exec); rc != LYNX_SUCCESS) {
                std::fprintf(stderr, "DBG encode prof=%u rc=%d\n", unsigned(prof), int(rc)); ok = false; break;
            }

            lynx_in_t a_in{};
            a_in.buffers = all_ro.data();
            a_in.count   = n;
            if (const auto rc = lynx_verify(plan, &a_in, &exec); rc != LYNX_SUCCESS) {
                std::fprintf(stderr, "DBG verify prof=%u rc=%d\n", unsigned(prof), int(rc)); ok = false; break;
            }

            // Multi-loss authenticated decode (exercises flat64_decode6_comp_range & flat64_repair1_comp_range!)
            for (uint32_t loss_cnt : {1u, (prof == LYNX_PROFILE_LRC_MR_SUMRANK) ? 4u : 6u}) {
                std::vector<uint8_t> saved(loss_cnt * S);
                lynx_ec_request_t ec{};
                ec.mode         = LYNX_EC_BOUNDED_DISTANCE;
                ec.error_budget = 0u;
                for (uint32_t e = 0u; e < loss_cnt; ++e) {
                    const uint32_t nd = (e < 3u) ? e : (k + (e - 3u));
                    std::memcpy(saved.data() + e * S, all_rw[nd].data, S);
                    std::memset(all_rw[nd].data, 0xCC, S);
                    ec.erased.words[nd >> 6u] |= (1ULL << (nd & 63u));
                }
                lynx_out_t a_out{};
                a_out.buffers = all_rw.data();
                a_out.count   = n;
                lynx_ec_result_t rep{};
                if (const auto rc = lynx_correct_views(plan, &ec, &a_out, &rep, &exec); rc != LYNX_SUCCESS) {
                    std::fprintf(stderr, "DBG correct_loss prof=%u loss=%u rc=%d\n", unsigned(prof), loss_cnt, int(rc)); ok = false; break;
                }
                for (uint32_t e = 0u; e < loss_cnt; ++e) {
                    const uint32_t nd = (e < 3u) ? e : (k + (e - 3u));
                    if (std::memcmp(saved.data() + e * S, all_rw[nd].data, S) != 0) {
                        ok = false; break;
                    }
                }
                if (!ok) break;
            }
            if (!ok) break;

            // Silent 1-shard corruption + authenticated VTC commit
            std::vector<uint8_t> saved1(S);
            std::memcpy(saved1.data(), all_rw[1].data, S);
            static_cast<uint8_t*>(all_rw[1].data)[17] ^= 0x5Au;
            lynx_ec_request_t ec1{};
            ec1.mode         = LYNX_EC_BOUNDED_DISTANCE;
            ec1.error_budget = 1u;
            lynx_out_t a_out1{};
            a_out1.buffers = all_rw.data();
            a_out1.count   = n;
            lynx_ec_result_t rep1{};
            if (const auto rc = lynx_correct_views(plan, &ec1, &a_out1, &rep1, &exec); rc != LYNX_SUCCESS ||
                std::memcmp(saved1.data(), all_rw[1].data, S) != 0) {
                std::fprintf(stderr, "DBG correct_err1 prof=%u rc=%d\n", unsigned(prof), int(rc)); ok = false; break;
            }

            // Partial-repair leaf lynx_digest: 1-buffer AND multi-piece paths
            lynx_range_t leaf{};
            leaf.node = 0u;
            leaf.role = LYNX_STORED;
            leaf.off  = 0u;
            leaf.len  = S;
            exec.auth = nullptr;

            lynx_ro_t one_buf = {all_ro[0].data, S};
            lynx_in_t leaf_in1{};
            leaf_in1.buffers = &one_buf;
            leaf_in1.count   = 1u;
            lynx_hash_t leaf_d1{};
            if (const auto rc = lynx_digest(plan, &leaf_in1, 101ULL, 7ULL, &leaf, &leaf_d1, &exec); rc != LYNX_SUCCESS) {
                std::fprintf(stderr, "DBG leaf_d1 prof=%u rc=%d\n", unsigned(prof), int(rc)); ok = false; break;
            }

            lynx_ro_t two_bufs[2] = {
                {static_cast<const uint8_t*>(all_ro[0].data), S / 2u},
                {static_cast<const uint8_t*>(all_ro[0].data) + S / 2u, S - S / 2u},
            };
            lynx_piece_t two_pieces[2] = {
                {0u, 0u, 0u, 0u, S / 2u},
                {0u, 1u, S / 2u, 0u, S - S / 2u},
            };
            lynx_in_t leaf_in2{};
            leaf_in2.buffers     = two_bufs;
            leaf_in2.count       = 2u;
            leaf_in2.pieces      = two_pieces;
            leaf_in2.piece_count = 2u;
            lynx_hash_t leaf_d2{};
            if (const auto rc = lynx_digest(plan, &leaf_in2, 101ULL, 7ULL, &leaf, &leaf_d2, &exec); rc != LYNX_SUCCESS ||
                std::memcmp(leaf_d1.bytes, leaf_d2.bytes, LYNX_HASH_BYTES) != 0) {
                std::fprintf(stderr, "DBG leaf_d2 prof=%u rc=%d\n", unsigned(prof), int(rc)); ok = false; break;
            }
        } while (false);

#if defined(LYNX_TEST_WRAP_SCALAR_AUDIT)
        g_scalar_audit_active.store(false, std::memory_order_seq_cst);
        const uint32_t leaked = g_non_scalar_probe_calls.load(std::memory_order_relaxed);
        if (leaked != 0u) {
            std::fprintf(stderr, "FAIL [LX-BUG-02]: LYNX_ISA_SCALAR leaked %u auto/hw dispatch probes on profile %u!\n",
                         leaked, static_cast<unsigned>(prof));
            ok = false;
        }
#endif
        lynx_plan_destroy(plan);
        if (!ok) return false;
    }
    return true;
}

bool test_r3_x4_shani_cross_isa_stripe_digest_parity() {
    namespace integ = lynx_internal::integrity;
    lynx_hash_t wire{};
    for (uint32_t i = 0u; i < 32u; ++i) wire.bytes[i] = static_cast<uint8_t>(0x5Au ^ (i * 13u));

    constexpr std::size_t kMaxK = 20u;
    constexpr std::size_t kMaxB = 4096u;
    alignas(64) uint8_t arena[kMaxK * kMaxB];
    for (std::size_t i = 0u; i < sizeof(arena); ++i) {
        arena[i] = static_cast<uint8_t>((i * 131u + 17u) ^ (i >> 7u));
    }

    const std::size_t ks[] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 10u, 12u, 15u, 16u, 17u, 20u};
    const std::size_t sizes[] = {64u, 192u, 4096u};
    const lynx_isa_t isas[] = {
        LYNX_ISA_AUTO, LYNX_ISA_SSSE3, LYNX_ISA_AVX2, LYNX_ISA_AVX2_GFNI,
        LYNX_ISA_AVX512, LYNX_ISA_AVX512_GFNI, LYNX_ISA_NEON, LYNX_ISA_WASM_SIMD128
    };

    for (std::size_t sb : sizes) {
        lynx_ro_t ro[kMaxK];
        for (std::size_t i = 0u; i < kMaxK; ++i) {
            ro[i] = {arena + i * kMaxB, sb};
        }
        for (std::size_t k : ks) {
            lynx_hash_t ref{};
            if (integ::compute_stripe_digest(wire, 99ULL, 7ULL, ro, k, sb, &ref, LYNX_ISA_SCALAR) != LYNX_SUCCESS) {
                return false;
            }
            lynx_integrity_t auth{};
            auth.scheme = LYNX_STRIPE_SHA256;
            auth.stripe_id = 99ULL;
            auth.generation = 7ULL;
            auth.expected_digest = ref;

            for (lynx_isa_t isa : isas) {
                if (isa != LYNX_ISA_AUTO && !lynx_internal::isa_is_supported(isa)) {
                    continue;
                }
                lynx_hash_t got{};
                if (integ::compute_stripe_digest(wire, 99ULL, 7ULL, ro, k, sb, &got, isa) != LYNX_SUCCESS) {
                    return false;
                }
                if (std::memcmp(got.bytes, ref.bytes, 32u) != 0) {
                    std::fprintf(stderr, "FAIL: stripe digest mismatch k=%zu sb=%zu isa=%u\n",
                                 k, sb, static_cast<unsigned>(isa));
                    return false;
                }
#if defined(LYNX_TEST_WRAP_SCALAR_AUDIT) && (defined(__x86_64__) || defined(_M_X64))
                const bool check_shani_probe =
                    (k >= 2u && (isa == LYNX_ISA_SSSE3 || isa == LYNX_ISA_AVX2 || isa == LYNX_ISA_AVX2_GFNI) &&
                     lynx_internal::x86_has_shani());
                if (check_shani_probe) {
                    g_non_scalar_probe_calls.store(0u, std::memory_order_relaxed);
                    g_scalar_audit_active.store(true, std::memory_order_seq_cst);
                }
#endif
                const LynxResult vrc = integ::verify_stripe_digest(wire, &auth, ro, k, sb, nullptr, isa);
#if defined(LYNX_TEST_WRAP_SCALAR_AUDIT) && (defined(__x86_64__) || defined(_M_X64))
                if (check_shani_probe) {
                    g_scalar_audit_active.store(false, std::memory_order_seq_cst);
                    if (g_non_scalar_probe_calls.load(std::memory_order_relaxed) == 0u) {
                        std::fprintf(stderr, "FAIL: verify_stripe_digest skipped SHA-NI on isa=%u k=%zu!\n",
                                     static_cast<unsigned>(isa), k);
                        return false;
                    }
                }
#endif
                if (vrc != LYNX_SUCCESS) {
                    return false;
                }
            }
        }
    }
    return true;
}

} // namespace

#if defined(LYNX_TEST_WRAP_SCALAR_AUDIT)
extern "C" {
lynx_isa_t __real__ZN13lynx_internal15detect_host_isaEv() noexcept;
const lynx_internal::KernelTable* __real__ZN13lynx_internal19active_kernel_tableEv() noexcept;
bool __real__ZN13lynx_internal13x86_has_shaniEv() noexcept;
bool __real__ZN13lynx_internal12arm_has_sha2Ev() noexcept;

lynx_isa_t __wrap__ZN13lynx_internal15detect_host_isaEv() noexcept {
    if (g_scalar_audit_active.load(std::memory_order_relaxed)) {
        g_non_scalar_probe_calls.fetch_add(1u, std::memory_order_relaxed);
    }
    return __real__ZN13lynx_internal15detect_host_isaEv();
}
const lynx_internal::KernelTable* __wrap__ZN13lynx_internal19active_kernel_tableEv() noexcept {
    if (g_scalar_audit_active.load(std::memory_order_relaxed)) {
        g_non_scalar_probe_calls.fetch_add(1u, std::memory_order_relaxed);
    }
    return __real__ZN13lynx_internal19active_kernel_tableEv();
}
bool __wrap__ZN13lynx_internal13x86_has_shaniEv() noexcept {
    if (g_scalar_audit_active.load(std::memory_order_relaxed)) {
        g_non_scalar_probe_calls.fetch_add(1u, std::memory_order_relaxed);
    }
    return __real__ZN13lynx_internal13x86_has_shaniEv();
}
bool __wrap__ZN13lynx_internal12arm_has_sha2Ev() noexcept {
    if (g_scalar_audit_active.load(std::memory_order_relaxed)) {
        g_non_scalar_probe_calls.fetch_add(1u, std::memory_order_relaxed);
    }
    return __real__ZN13lynx_internal12arm_has_sha2Ev();
}
} // extern "C"
#endif

int main() {
    if (!test_r3_bug02_scalar_isa_strict_isolation()) return 6;
    if (!test_r3_x4_shani_cross_isa_stripe_digest_parity()) return 7;
    if (!test_four_leaves()) return 5;
    if (!test_nist_sha256_kats()) return 1;
    if (!test_golden_leaf_and_stripe_domains()) return 2;
    if (!test_preread_auth_and_vtc_atomicity()) return 3;
    if (!test_r2_and_r3_a3_regressions()) return 4;

    std::printf(
        "test_a3_integrity (C++20): PASS (NIST FIPS 180-4 SHA-256 KATs incl. 1M/1MiB & 2^61 limit, "
        "golden Zero-4K 0da369bc... & stripe f904eea3..., pre-read auth, explicitly sized read-only "
        "parity_ctx, cross-buffer/metadata overlap & zero-mutation VTC atomicity verified)\n");
    return 0;
}
