// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Pure portable scalar finite-field algebra (GF(2^8), GF(2^16) quadratic tower,
// E_16 = GF(2^8)[z]/(z^16 + z^3 + z + 0x06)) and GRS bounded-distance decoders
// for Lynx cyclic / grouped-DFT / transposed-parity profiles (201, 202,
// 211..213, 230).
//
// Baseline-TU pure: zero SIMD, zero .init_array static constructors, zero
// exceptions/RTTI, zero STL weak COMDAT instantiations, zero heap allocations.

#ifndef LYNX_PROFILES_CYCLIC_CYCLIC_GF_HPP
#define LYNX_PROFILES_CYCLIC_CYCLIC_GF_HPP

#include <stddef.h>
#include <stdint.h>

#include "lynx/lynx.h"

#if defined(LYNX_ENFORCE_BASELINE_TU)
#  if defined(__MMX__) || defined(__SSE__) || defined(__SSE2__) ||           \
      defined(__SSE3__) || defined(__SSSE3__) || defined(__SSE4_1__) ||      \
      defined(__SSE4_2__) || defined(__AVX__) || defined(__AVX2__) ||        \
      defined(__AVX512F__) || defined(__GFNI__) || defined(__PCLMUL__) ||    \
      defined(__POPCNT__) || defined(__BMI__) || defined(__BMI2__) ||        \
      defined(__LZCNT__)
#    error "Baseline cyclic TU compiled with forbidden SIMD/BMI/POPCNT flags"
#  endif
#endif

namespace lynx {
namespace cyclic {

// Frozen canonical field constants (ARCHITECTURE.md §1 / lynx_wire.cpp).
static constexpr uint16_t kGf8Poly    = 0x011Du;
static constexpr uint8_t  kGf8Gamma   = 0x02u; // primitive root in GF(2^8)
static constexpr uint8_t  kGf8Omega15 = 0x98u; // kGf8Gamma^17, exact order 15
static constexpr uint8_t  kGf16Beta   = 0x20u; // u^2 + u + 0x20 over GF(2^8)
static constexpr uint16_t kGf16Gamma  = 0x0104u;
static constexpr uint16_t kGf16Eta15  = 0x0098u;
static constexpr uint16_t kGf16W257   = 0xA40Fu; // exact order 257 in GF(2^16)
static constexpr uint16_t kGf16W4369  = 0x63F3u; // exact order 4369 in GF(2^16)

static constexpr uint8_t  kE16Const   = 0x06u; // z^16 + z^3 + z + 0x06

static constexpr uint32_t kMaxNodes   = 256u;
static constexpr uint32_t kMaxParity  = 256u;

// Overflow-safe byte-span overlap check using integer addresses (no UB pointer
// comparison across unrelated allocations, safe against address wraparound).
static inline bool spans_overlap(const void* a, size_t a_len,
                                 const void* b, size_t b_len) noexcept {
    if (a == nullptr || b == nullptr || a_len == 0u || b_len == 0u) {
        return false;
    }
    const uintptr_t ua = reinterpret_cast<uintptr_t>(a);
    const uintptr_t ub = reinterpret_cast<uintptr_t>(b);
    if (ua < ub) {
        return (ub - ua) < a_len;
    }
    return (ua - ub) < b_len;
}

struct ByteSpan {
    const void* ptr;
    size_t      len;
};

static inline bool span_overlaps_any(const void* a, size_t a_len,
                                     const ByteSpan* spans, size_t count) noexcept {
    if (a == nullptr || a_len == 0u || spans == nullptr) {
        return false;
    }
    for (size_t i = 0u; i < count; ++i) {
        if (spans_overlap(a, a_len, spans[i].ptr, spans[i].len)) {
            return true;
        }
    }
    return false;
}

static inline bool spans_pairwise_overlap(const ByteSpan* spans, size_t count) noexcept {
    for (size_t i = 0u; i < count; ++i) {
        for (size_t j = i + 1u; j < count; ++j) {
            if (spans_overlap(spans[i].ptr, spans[i].len, spans[j].ptr, spans[j].len)) {
                return true;
            }
        }
    }
    return false;
}

static inline bool spans_lists_overlap(const ByteSpan* a, size_t a_count,
                                       const ByteSpan* b, size_t b_count) noexcept {
    for (size_t i = 0u; i < a_count; ++i) {
        if (span_overlaps_any(a[i].ptr, a[i].len, b, b_count)) {
            return true;
        }
    }
    return false;
}

// Preflight subpacket_bytes * alpha against zero and size_t wraparound.
static inline LynxResult check_subpacket_bytes(size_t subpacket_bytes,
                                               uint32_t alpha,
                                               size_t* out_shard_bytes) noexcept {
    if (subpacket_bytes == 0u || alpha == 0u) {
        return LYNX_INVALID_ARGUMENT;
    }
    const size_t max_sub = SIZE_MAX / static_cast<size_t>(alpha);
    if (subpacket_bytes > max_sub) {
        return LYNX_OVERFLOW;
    }
    if (out_shard_bytes != nullptr) {
        *out_shard_bytes = subpacket_bytes * static_cast<size_t>(alpha);
    }
    return LYNX_SUCCESS;
}

// Compile-time .rodata lookup tables for GF(2^8) (defined once in cyclic_gf.cpp).
extern const uint8_t kGf8Exp[512];
extern const uint8_t kGf8Log[256];
extern const uint8_t kGf8Inv[256];

// GF(2^8) arithmetic (0x11D).
static inline uint8_t gf8_mul(uint8_t a, uint8_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    return kGf8Exp[static_cast<uint32_t>(kGf8Log[a]) +
                   static_cast<uint32_t>(kGf8Log[b])];
}

static inline uint8_t gf8_inv(uint8_t a) noexcept {
    return kGf8Inv[a];
}

static inline uint8_t gf8_div(uint8_t a, uint8_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    return kGf8Exp[static_cast<uint32_t>(kGf8Log[a]) + 255u -
                   static_cast<uint32_t>(kGf8Log[b])];
}

uint8_t gf8_pow(uint8_t a, uint32_t e) noexcept;

// GF(2^16) quadratic tower arithmetic: lo + hi*u, u^2 + u + 0x20 = 0.
static inline uint16_t gf16_mul(uint16_t a, uint16_t b) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(b >> 8u);
    const uint8_t p0 = gf8_mul(a0, b0);
    const uint8_t p1 = gf8_mul(a1, b1);
    const uint8_t p2 = gf8_mul(static_cast<uint8_t>(a0 ^ a1),
                               static_cast<uint8_t>(b0 ^ b1));
    const uint8_t c0 = static_cast<uint8_t>(p0 ^ gf8_mul(kGf16Beta, p1));
    const uint8_t c1 = static_cast<uint8_t>(p2 ^ p0);
    return static_cast<uint16_t>(static_cast<uint16_t>(c0) |
                                 (static_cast<uint16_t>(c1) << 8u));
}

static inline uint16_t gf16_inv(uint16_t a) noexcept {
    if (a == 0u) {
        return 0u;
    }
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t a01 = static_cast<uint8_t>(a0 ^ a1);
    const uint8_t norm = static_cast<uint8_t>(
        gf8_mul(a0, a01) ^ gf8_mul(kGf16Beta, gf8_mul(a1, a1)));
    const uint8_t inv_norm = gf8_inv(norm);
    const uint8_t r0 = gf8_mul(a01, inv_norm);
    const uint8_t r1 = gf8_mul(a1, inv_norm);
    return static_cast<uint16_t>(static_cast<uint16_t>(r0) |
                                 (static_cast<uint16_t>(r1) << 8u));
}

static inline uint16_t gf16_div(uint16_t a, uint16_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    return gf16_mul(a, gf16_inv(b));
}

uint16_t gf16_pow(uint16_t a, uint32_t e) noexcept;

// Dense square matrix inversion over GF(2^8) and GF(2^16) (row-major n x n, n <= 256).
// `mat`, `inv`, and `work` MUST be pairwise non-overlapping buffers of at least
// `n * n` elements each. Returns false if singular, overlapping, or n > 256.
bool gf8_mat_inv(const uint8_t* mat, uint8_t* inv, uint32_t n, uint8_t* work) noexcept;
bool gf16_mat_inv(const uint16_t* mat, uint16_t* inv, uint32_t n, uint16_t* work) noexcept;

// E_16 = GF(2^8)[z] / (z^16 + z^3 + z + 0x06) element (16 bytes LE).
struct E16 {
    uint8_t c[16];
};

// Out-of-line in baseline cyclic_gf.cpp so callers compiled with default x86-64
// SSE2 never emit duplicate 16-byte XMM zero-init copies at -O0.
E16  e16_zero() noexcept;
E16  e16_one() noexcept;
E16  e16_from_scalar(uint8_t s) noexcept;
E16  e16_gamma() noexcept;
bool e16_is_zero(const E16& a) noexcept;
bool e16_eq(const E16& a, const E16& b) noexcept;
E16  e16_add(const E16& a, const E16& b) noexcept;
E16  e16_scale(uint8_t s, const E16& a) noexcept;
E16  e16_mul_z(const E16& a) noexcept;
E16  e16_mul_gamma(const E16& a) noexcept;
E16  e16_mul(const E16& a, const E16& b) noexcept;
bool e16_inv(const E16& a, E16* out) noexcept;

// Scalar Generalized Reed-Solomon (GRS) unauthenticated Bounded-Distance Decoder.
// Parity-check matrix: H[r][j] = x[j]^r for 0 <= r < R, 0 <= j < n.
// `x[0..n-1]` must be pairwise distinct and nonzero (n <= 255 for GF(2^8),
// n <= 256 for GF(2^16)).
// `synd[0..R-1]` are syndromes computed with erased coordinates set to 0.
// `erasure_pos[0..erasure_count-1]` are distinct node indices in [0, n).
// `out_err_pos` and `out_err_val` (when non-null) must hold at least
// `floor((r - erasure_count) / 2)` entries; `out_erasure_val` (when non-null)
// must hold at least `erasure_count` entries.
//
// Contract (unauthenticated BDD, lynx.h LYNX_EC_BOUNDED_DISTANCE):
//   - Guarantees unique exact recovery whenever true errors e and erasures s
//     satisfy 2*e + s <= r.
//   - Returns false without mutating ANY output argument (`*out_err_count`,
//     `out_err_pos`, `out_err_val`, `out_erasure_val`) when no admissible
//     within-radius solution exists or inputs are invalid.
//   - Without outer cryptographic authentication, beyond-radius corruptions
//     (2*e + s > r) or s == r with corrupted survivors can land within radius
//     of another valid codeword.
bool grs_bdd_gf8(uint32_t n,
                 uint32_t r,
                 const uint8_t* x,
                 const uint8_t* synd,
                 const uint32_t* erasure_pos,
                 uint32_t erasure_count,
                 uint32_t* out_err_pos,
                 uint8_t* out_err_val,
                 uint32_t* out_err_count,
                 uint8_t* out_erasure_val) noexcept;

bool grs_bdd_gf16(uint32_t n,
                  uint32_t r,
                  const uint16_t* x,
                  const uint16_t* synd,
                  const uint32_t* erasure_pos,
                  uint32_t erasure_count,
                  uint32_t* out_err_pos,
                  uint16_t* out_err_val,
                  uint32_t* out_err_count,
                  uint16_t* out_erasure_val) noexcept;

} // namespace cyclic
} // namespace lynx

#endif // LYNX_PROFILES_CYCLIC_CYCLIC_GF_HPP
