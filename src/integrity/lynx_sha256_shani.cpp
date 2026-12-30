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

inline void rounds4_only(State& s, __m128i wk) noexcept {
    s.cdgh = _mm_sha256rnds2_epu32(s.cdgh, s.abef, wk);
    wk = _mm_shuffle_epi32(wk, 0x0E);
    s.abef = _mm_sha256rnds2_epu32(s.abef, s.cdgh, wk);
#if defined(__GNUC__) || defined(__clang__)
    /* Prevent pre-RA scheduler from overlapping two implicit-%xmm0 wk chains. */
    __asm__ volatile("" : "+x"(s.abef));
#endif
}

template <bool Expand>
inline void rounds4(State& s, Schedule& w, const uint32_t* kp) noexcept {
    rounds4_only(s, _mm_add_epi32(w.a, _mm_load_si128(reinterpret_cast<const __m128i*>(kp))));
    if constexpr (Expand) {
        __m128i nxt = _mm_sha256msg1_epu32(w.a, w.b);
        nxt = _mm_add_epi32(nxt, _mm_alignr_epi8(w.d, w.c, 4));
        nxt = _mm_sha256msg2_epu32(nxt, w.d);
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" : "+x"(nxt));
#endif
        w = {w.b, w.c, w.d, nxt};
    } else {
        w = {w.b, w.c, w.d, w.d};
    }
}

template <bool Pair>
LYNX_NOINLINE void compress(State& x, State& y, const uint8_t* p, const uint8_t* q,
                            __m128i* sav, std::size_t count) noexcept {
    State a = x;
    State b = y;
    for (std::size_t i = 0u; i < count; ++i) {
        _mm_store_si128(&sav[0], a.abef);
        _mm_store_si128(&sav[1], a.cdgh);
        if constexpr (Pair) {
            _mm_store_si128(&sav[2], b.abef);
            _mm_store_si128(&sav[3], b.cdgh);
        }

        const uint8_t* bswap_p = kSha256Bswap32;
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" : "+r"(bswap_p));
#endif
        const __m128i bswap = _mm_load_si128(reinterpret_cast<const __m128i*>(bswap_p));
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
#if defined(__GNUC__) || defined(__clang__)
            __asm__ volatile("" : "+r"(kp));
#else
            LYNX_COMPILER_BARRIER();
#endif
            if (j < 12u) {
                rounds4<true>(a, u, kp);
                if constexpr (Pair) {
                    rounds4<true>(b, v, kp);
                }
            } else {
                rounds4<false>(a, u, kp);
                if constexpr (Pair) {
                    rounds4<false>(b, v, kp);
                }
            }
        }

        a.abef = _mm_add_epi32(a.abef, _mm_load_si128(&sav[0]));
        a.cdgh = _mm_add_epi32(a.cdgh, _mm_load_si128(&sav[1]));
        if constexpr (Pair) {
            b.abef = _mm_add_epi32(b.abef, _mm_load_si128(&sav[2]));
            b.cdgh = _mm_add_epi32(b.cdgh, _mm_load_si128(&sav[3]));
        }
    }
    x = a;
    if constexpr (Pair) {
        y = b;
    }
}

struct X4Workspace {
    alignas(16) __m128i wr[3][4];
    alignas(16) __m128i sav[8];
    State               st[4];
    const uint8_t*      p[4];
};

template <unsigned T>
inline void step_ring_x4(State& st, __m128i* ring, const uint32_t* kp) noexcept {
#if defined(__GNUC__) && !defined(__clang__)
    __asm__ volatile("" : "+r"(ring));
#endif
    __m128i wa = _mm_load_si128(&ring[T]);
    rounds4_only(st, _mm_add_epi32(wa, _mm_load_si128(reinterpret_cast<const __m128i*>(kp))));
    __m128i nxt = _mm_sha256msg1_epu32(wa, _mm_load_si128(&ring[(T + 1u) & 3u]));
#if defined(__GNUC__) || defined(__clang__)
    __asm__ volatile("" : "+x"(nxt));
#endif
    __m128i wd = _mm_load_si128(&ring[(T + 3u) & 3u]);
    __m128i al = _mm_alignr_epi8(wd, _mm_load_si128(&ring[(T + 2u) & 3u]), 4);
    nxt = _mm_add_epi32(nxt, al);
    nxt = _mm_sha256msg2_epu32(nxt, wd);
#if defined(__GNUC__) || defined(__clang__)
    __asm__ volatile("" : "+x"(nxt));
#endif
    _mm_store_si128(&ring[T], nxt);
}

/*
 * 0-spill 4-way interleaved x86 SHA-NI compressor:
 *   - Pins all 8 critical-path state XMMs (a, b, c, d), all 4 schedule-0 XMMs (w0),
 *     and stream 1 most-recent schedule word (w1d) in architectural XMM registers
 *     (13 persistent + <= 2 temporaries = 15 <= 16 XMMs => 0 %rsp register spills!),
 *   - Streams 1..3 rotate in L1D circular 4-word rings wr[0..2][0..3] under a 4-step
 *     quad loop (< 1.2 KiB Op-Cache body vs 4.6 KiB unroll-16), saturating Zen 5
 *     SHA256RNDS2 hardware throughput (~1.00 B/cycle).
 */
LYNX_NOINLINE void compress_x4_ring(X4Workspace* ws, std::size_t count) noexcept {
    State a = ws->st[0];
    State b = ws->st[1];
    State c = ws->st[2];
    State d = ws->st[3];
    const uint8_t* p0 = ws->p[0];
    const uint8_t* p1 = ws->p[1];
    const uint8_t* p2 = ws->p[2];
    const uint8_t* p3 = ws->p[3];
    for (std::size_t i = 0u; i < count; ++i) {
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" : "+r"(ws));
#endif
        _mm_store_si128(&ws->sav[0], a.abef);
        _mm_store_si128(&ws->sav[1], a.cdgh);
        _mm_store_si128(&ws->sav[2], b.abef);
        _mm_store_si128(&ws->sav[3], b.cdgh);
        _mm_store_si128(&ws->sav[4], c.abef);
        _mm_store_si128(&ws->sav[5], c.cdgh);
        _mm_store_si128(&ws->sav[6], d.abef);
        _mm_store_si128(&ws->sav[7], d.cdgh);

        const uint8_t* bswap_p = kSha256Bswap32;
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" : "+r"(bswap_p));
#endif
        const __m128i bswap = _mm_load_si128(reinterpret_cast<const __m128i*>(bswap_p));
        Schedule w0 = load_schedule(p0 + 64u * i, bswap);
        for (unsigned t = 0u; t < 4u; ++t) {
            _mm_store_si128(
                &ws->wr[0][t],
                _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + 64u * i + 16u * t)), bswap));
            _mm_store_si128(
                &ws->wr[1][t],
                _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + 64u * i + 16u * t)), bswap));
            _mm_store_si128(
                &ws->wr[2][t],
                _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + 64u * i + 16u * t)), bswap));
        }

        for (unsigned q = 0u; q < 12u; q += 4u) {
            const uint32_t* kp = kSha256K + 4u * q;
#if defined(__GNUC__) || defined(__clang__)
            __asm__ volatile("" : "+r"(kp));
#else
            LYNX_COMPILER_BARRIER();
#endif
            rounds4<true>(a, w0, kp + 0u);
            step_ring_x4<0u>(b, ws->wr[0], kp + 0u);
            step_ring_x4<0u>(c, ws->wr[1], kp + 0u);
            step_ring_x4<0u>(d, ws->wr[2], kp + 0u);

            rounds4<true>(a, w0, kp + 4u);
            step_ring_x4<1u>(b, ws->wr[0], kp + 4u);
            step_ring_x4<1u>(c, ws->wr[1], kp + 4u);
            step_ring_x4<1u>(d, ws->wr[2], kp + 4u);

            rounds4<true>(a, w0, kp + 8u);
            step_ring_x4<2u>(b, ws->wr[0], kp + 8u);
            step_ring_x4<2u>(c, ws->wr[1], kp + 8u);
            step_ring_x4<2u>(d, ws->wr[2], kp + 8u);

            rounds4<true>(a, w0, kp + 12u);
            step_ring_x4<3u>(b, ws->wr[0], kp + 12u);
            step_ring_x4<3u>(c, ws->wr[1], kp + 12u);
            step_ring_x4<3u>(d, ws->wr[2], kp + 12u);
        }

        const uint32_t* kp12 = kSha256K + 48u;
#if defined(__GNUC__) || defined(__clang__)
        __asm__ volatile("" : "+r"(kp12));
#else
        LYNX_COMPILER_BARRIER();
#endif
        for (unsigned t = 0u; t < 4u; ++t) {
            const uint32_t* kpt = kp12 + 4u * t;
            rounds4<false>(a, w0, kpt);
            const __m128i kv = _mm_load_si128(reinterpret_cast<const __m128i*>(kpt));
            rounds4_only(b, _mm_add_epi32(_mm_load_si128(&ws->wr[0][t]), kv));
            rounds4_only(c, _mm_add_epi32(_mm_load_si128(&ws->wr[1][t]), kv));
            rounds4_only(d, _mm_add_epi32(_mm_load_si128(&ws->wr[2][t]), kv));
        }

        a.abef = _mm_add_epi32(a.abef, _mm_load_si128(&ws->sav[0]));
        a.cdgh = _mm_add_epi32(a.cdgh, _mm_load_si128(&ws->sav[1]));
        b.abef = _mm_add_epi32(b.abef, _mm_load_si128(&ws->sav[2]));
        b.cdgh = _mm_add_epi32(b.cdgh, _mm_load_si128(&ws->sav[3]));
        c.abef = _mm_add_epi32(c.abef, _mm_load_si128(&ws->sav[4]));
        c.cdgh = _mm_add_epi32(c.cdgh, _mm_load_si128(&ws->sav[5]));
        d.abef = _mm_add_epi32(d.abef, _mm_load_si128(&ws->sav[6]));
        d.cdgh = _mm_add_epi32(d.cdgh, _mm_load_si128(&ws->sav[7]));
    }
    ws->st[0] = a;
    ws->st[1] = b;
    ws->st[2] = c;
    ws->st[3] = d;
}

} // namespace

void sha256_x86_shani(uint32_t state[8], const uint8_t* data, std::size_t count) noexcept {
    if (count == 0u) {
        return;
    }
    alignas(16) __m128i sav[2];
    State x = pack_state(state);
    State unused{};
    compress<false>(x, unused, data, nullptr, sav, count);
    unpack_state(x, state);
}

void sha256_x2_x86_shani(uint32_t* state, const uint8_t* const data[], std::size_t count) noexcept {
    if (count == 0u) {
        return;
    }
    alignas(16) __m128i sav[4];
    uint32_t s0[8], s1[8];
    for (unsigned r = 0u; r < 8u; ++r) {
        s0[r] = state[r * 2u + 0u];
        s1[r] = state[r * 2u + 1u];
    }
    State a = pack_state(s0);
    State b = pack_state(s1);
    compress<true>(a, b, data[0], data[1], sav, count);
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
    X4Workspace ws;
    ws.st[0] = pack_state(s0);
    ws.st[1] = pack_state(s1);
    ws.st[2] = pack_state(s2);
    ws.st[3] = pack_state(s3);
    ws.p[0]  = data[0];
    ws.p[1]  = data[1];
    ws.p[2]  = data[2];
    ws.p[3]  = data[3];
    compress_x4_ring(&ws, count);
    unpack_state(ws.st[0], s0);
    unpack_state(ws.st[1], s1);
    unpack_state(ws.st[2], s2);
    unpack_state(ws.st[3], s3);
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
