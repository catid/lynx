#if defined(__x86_64__) || defined(_M_X64)
// Isolated x86-64 SHA-NI + SSSE3 leaf TU. Compiled under tier X86_SHANI and
// entered only after runtime CPUID.(EAX=7,ECX=0):EBX[29] + SSSE3 probe succeeds.
#include "integrity/lynx_sha256_mb.hpp"
#include "integrity/lynx_sha256_constants.hpp"

#include <immintrin.h>

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse3,ssse3,sha"))), apply_to=function)
#endif

namespace lynx_internal::integrity {
namespace {

alignas(16) constexpr uint8_t kSha256Bswap32[16] = {
    3u, 2u, 1u, 0u, 7u, 6u, 5u, 4u, 11u, 10u, 9u, 8u, 15u, 14u, 13u, 12u
};

struct State {
    __m128i abef;
    __m128i cdgh;
};

struct Schedule {
    __m128i a;
    __m128i b;
    __m128i c;
    __m128i d;
};

inline State pack_state(const uint32_t state[8]) noexcept {
    const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state));
    const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state + 4));
    const __m128i s0 = _mm_shuffle_epi32(v0, 0xB1);
    const __m128i s1 = _mm_shuffle_epi32(v1, 0xB1);
    return {_mm_unpacklo_epi64(s1, s0), _mm_unpackhi_epi64(s1, s0)};
}

inline void unpack_state(State s, uint32_t state[8]) noexcept {
    const __m128i r0 = _mm_shuffle_epi32(s.abef, 0x1B);
    const __m128i r1 = _mm_shuffle_epi32(s.cdgh, 0x1B);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state),     _mm_unpacklo_epi64(r0, r1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state + 4), _mm_unpackhi_epi64(r0, r1));
}

inline Schedule load_schedule(const uint8_t* p, __m128i bswap) noexcept {
    const __m128i m0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)),      bswap);
    const __m128i m1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16)), bswap);
    const __m128i m2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32)), bswap);
    const __m128i m3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 48)), bswap);
    return {m0, m1, m2, m3};
}

template <bool Expand>
inline void rounds4(State& s, Schedule& w, __m128i k) noexcept {
    const __m128i wk_lo = _mm_add_epi32(w.a, k);
    s.cdgh = _mm_sha256rnds2_epu32(s.cdgh, s.abef, wk_lo);
    const __m128i wk_hi = _mm_shuffle_epi32(wk_lo, 0x0E);
    s.abef = _mm_sha256rnds2_epu32(s.abef, s.cdgh, wk_hi);
    if constexpr (Expand) {
        __m128i nxt = _mm_sha256msg1_epu32(w.a, w.b);
        nxt = _mm_add_epi32(nxt, _mm_alignr_epi8(w.d, w.c, 4));
        nxt = _mm_sha256msg2_epu32(nxt, w.d);
        w = {w.b, w.c, w.d, nxt};
    } else {
        w = {w.b, w.c, w.d, w.a};
    }
}

template <bool Pair>
LYNX_NOINLINE void compress(State& x, State& y, const uint8_t* p, const uint8_t* q,
                            std::size_t count) noexcept {
    State a = x;
    State b = y;
    for (std::size_t i = 0u; i < count; ++i) {
        alignas(16) uint32_t saved[Pair ? 16u : 8u];
        _mm_store_si128(reinterpret_cast<__m128i*>(saved + 0), a.abef);
        _mm_store_si128(reinterpret_cast<__m128i*>(saved + 4), a.cdgh);
        if constexpr (Pair) {
            _mm_store_si128(reinterpret_cast<__m128i*>(saved + 8),  b.abef);
            _mm_store_si128(reinterpret_cast<__m128i*>(saved + 12), b.cdgh);
        }

        const __m128i bswap = _mm_load_si128(reinterpret_cast<const __m128i*>(kSha256Bswap32));
        Schedule u = load_schedule(p + 64u * i, bswap);
        Schedule v{};
        if constexpr (Pair) {
            v = load_schedule(q + 64u * i, bswap);
        }

#if defined(__GNUC__) && !defined(__clang__)
        #pragma GCC unroll 16
#elif defined(__clang__)
        #pragma clang loop unroll_count(16)
#endif
        for (unsigned j = 0u; j < 16u; ++j) {
            const uint32_t* kp = kSha256K + 4u * j;
            if constexpr (Pair) {
#if defined(__GNUC__) || defined(__clang__)
                __asm__ volatile("" : "+r"(kp));
#else
                LYNX_COMPILER_BARRIER();
#endif
            }
            const __m128i k = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kp));
            if (j < 12u) {
                rounds4<true>(a, u, k);
                if constexpr (Pair) {
                    rounds4<true>(b, v, k);
                }
            } else {
                rounds4<false>(a, u, k);
                if constexpr (Pair) {
                    rounds4<false>(b, v, k);
                }
            }
        }

        a.abef = _mm_add_epi32(a.abef, _mm_load_si128(reinterpret_cast<const __m128i*>(saved + 0)));
        a.cdgh = _mm_add_epi32(a.cdgh, _mm_load_si128(reinterpret_cast<const __m128i*>(saved + 4)));
        if constexpr (Pair) {
            b.abef = _mm_add_epi32(b.abef, _mm_load_si128(reinterpret_cast<const __m128i*>(saved + 8)));
            b.cdgh = _mm_add_epi32(b.cdgh, _mm_load_si128(reinterpret_cast<const __m128i*>(saved + 12)));
        }
    }
    x = a;
    if constexpr (Pair) {
        y = b;
    }
}

LYNX_NOINLINE void compress_x4(
    State& s0, State& s1, State& s2, State& s3,
    const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3,
    std::size_t count) noexcept {
    State a = s0;
    State b = s1;
    State c = s2;
    State d = s3;
    const __m128i bswap = _mm_load_si128(reinterpret_cast<const __m128i*>(kSha256Bswap32));
    for (std::size_t i = 0u; i < count; ++i) {
        alignas(16) uint32_t saved[32];
        _mm_store_si128(reinterpret_cast<__m128i*>(saved + 0),  a.abef);
        _mm_store_si128(reinterpret_cast<__m128i*>(saved + 4),  a.cdgh);
        _mm_store_si128(reinterpret_cast<__m128i*>(saved + 8),  b.abef);
        _mm_store_si128(reinterpret_cast<__m128i*>(saved + 12), b.cdgh);
        _mm_store_si128(reinterpret_cast<__m128i*>(saved + 16), c.abef);
        _mm_store_si128(reinterpret_cast<__m128i*>(saved + 20), c.cdgh);
        _mm_store_si128(reinterpret_cast<__m128i*>(saved + 24), d.abef);
        _mm_store_si128(reinterpret_cast<__m128i*>(saved + 28), d.cdgh);

        Schedule w0 = load_schedule(p0 + 64u * i, bswap);
        Schedule w1 = load_schedule(p1 + 64u * i, bswap);
        Schedule w2 = load_schedule(p2 + 64u * i, bswap);
        Schedule w3 = load_schedule(p3 + 64u * i, bswap);

#if defined(__GNUC__) && !defined(__clang__)
        #pragma GCC unroll 16
#elif defined(__clang__)
        #pragma clang loop unroll_count(16)
#endif
        for (unsigned j = 0u; j < 16u; ++j) {
            const uint32_t* kp = kSha256K + 4u * j;
#if defined(__GNUC__) || defined(__clang__)
            __asm__ volatile("" : "+r"(kp));
#else
            LYNX_COMPILER_BARRIER();
#endif
            const __m128i kv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kp));
            if (j < 12u) {
                rounds4<true>(a, w0, kv);
                rounds4<true>(b, w1, kv);
                rounds4<true>(c, w2, kv);
                rounds4<true>(d, w3, kv);
            } else {
                rounds4<false>(a, w0, kv);
                rounds4<false>(b, w1, kv);
                rounds4<false>(c, w2, kv);
                rounds4<false>(d, w3, kv);
            }
        }

        a.abef = _mm_add_epi32(a.abef, _mm_load_si128(reinterpret_cast<const __m128i*>(saved + 0)));
        a.cdgh = _mm_add_epi32(a.cdgh, _mm_load_si128(reinterpret_cast<const __m128i*>(saved + 4)));
        b.abef = _mm_add_epi32(b.abef, _mm_load_si128(reinterpret_cast<const __m128i*>(saved + 8)));
        b.cdgh = _mm_add_epi32(b.cdgh, _mm_load_si128(reinterpret_cast<const __m128i*>(saved + 12)));
        c.abef = _mm_add_epi32(c.abef, _mm_load_si128(reinterpret_cast<const __m128i*>(saved + 16)));
        c.cdgh = _mm_add_epi32(c.cdgh, _mm_load_si128(reinterpret_cast<const __m128i*>(saved + 20)));
        d.abef = _mm_add_epi32(d.abef, _mm_load_si128(reinterpret_cast<const __m128i*>(saved + 24)));
        d.cdgh = _mm_add_epi32(d.cdgh, _mm_load_si128(reinterpret_cast<const __m128i*>(saved + 28)));
    }
    s0 = a;
    s1 = b;
    s2 = c;
    s3 = d;
}

} // namespace

void sha256_x86_shani(uint32_t state[8], const uint8_t* data, std::size_t count) noexcept {
    if (count == 0u) {
        return;
    }
    State x = pack_state(state);
    State unused{};
    compress<false>(x, unused, data, nullptr, count);
    unpack_state(x, state);
}

void sha256_x2_x86_shani(uint32_t* state, const uint8_t* const data[], std::size_t count) noexcept {
    if (count == 0u) {
        return;
    }
    uint32_t s0[8], s1[8];
    for (unsigned r = 0u; r < 8u; ++r) {
        s0[r] = state[r * 2u + 0u];
        s1[r] = state[r * 2u + 1u];
    }
    State a = pack_state(s0);
    State b = pack_state(s1);
    compress<true>(a, b, data[0], data[1], count);
    unpack_state(a, s0);
    unpack_state(b, s1);
    for (unsigned r = 0u; r < 8u; ++r) {
        state[r * 2u + 0u] = s0[r];
        state[r * 2u + 1u] = s1[r];
    }
}

void sha256_x4_x86_shani(uint32_t* state, const uint8_t* const data[], std::size_t count) noexcept {
    if (count == 0u) {
        return;
    }
    uint32_t s0[8], s1[8], s2[8], s3[8];
    for (unsigned r = 0u; r < 8u; ++r) {
        s0[r] = state[r * 4u + 0u];
        s1[r] = state[r * 4u + 1u];
        s2[r] = state[r * 4u + 2u];
        s3[r] = state[r * 4u + 3u];
    }
    State a = pack_state(s0);
    State b = pack_state(s1);
    State c = pack_state(s2);
    State d = pack_state(s3);
    compress_x4(a, b, c, d, data[0], data[1], data[2], data[3], count);
    unpack_state(a, s0);
    unpack_state(b, s1);
    unpack_state(c, s2);
    unpack_state(d, s3);
    for (unsigned r = 0u; r < 8u; ++r) {
        state[r * 4u + 0u] = s0[r];
        state[r * 4u + 1u] = s1[r];
        state[r * 4u + 2u] = s2[r];
        state[r * 4u + 3u] = s3[r];
    }
}

} // namespace lynx_internal::integrity

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute pop
#endif
#endif /* __x86_64__ || _M_X64 */
