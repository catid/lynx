#if defined(__aarch64__) || defined(_M_ARM64)
// AArch64 FEAT_SHA256, entered only after the runtime SHA2 probe succeeds.
#include "integrity/lynx_sha256_mb.hpp"
#include "integrity/lynx_sha256_constants.hpp"

#include <arm_neon.h>

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("sha2"))), apply_to=function)
#endif

namespace lynx_internal::integrity {
namespace {

struct State {
    uint32x4_t abcd, efgh;
};

inline uint32x4_t load_words(const uint8_t* p) noexcept {
    return vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p)));
}

struct Schedule {
    uint32x4_t a, b, c, d;
};

inline Schedule load_schedule(const uint8_t* p) noexcept {
    return {load_words(p), load_words(p + 16), load_words(p + 32), load_words(p + 48)};
}

template <bool Expand>
inline void rounds(State& s, Schedule& w, uint32x4_t k) noexcept {
    const auto wk = vaddq_u32(w.a, k);
    const auto prev = s.abcd;
    s.abcd = vsha256hq_u32(prev, s.efgh, wk);
    s.efgh = vsha256h2q_u32(s.efgh, prev, wk);
    if constexpr (Expand) {
        w.a = vsha256su1q_u32(vsha256su0q_u32(w.a, w.b), w.c, w.d);
    }
    w = {w.b, w.c, w.d, w.a};
}

inline State finish(State s, State prev) noexcept {
    return {vaddq_u32(s.abcd, prev.abcd), vaddq_u32(s.efgh, prev.efgh)};
}

// Two independent streams hide SHA instruction latency while leaving enough
// registers for both message schedules and the feed-forward state.
template <bool Pair>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
inline void compress(State& x, State& y, const uint8_t* p, const uint8_t* q,
                     std::size_t count) noexcept {
    State a = x, b = y;
    for (std::size_t i = 0; i < count; ++i) {
        const State ax = a, by = b;
        Schedule u = load_schedule(p + 64 * i), v{};
        if constexpr (Pair) v = load_schedule(q + 64 * i);
#if defined(__GNUC__) && !defined(__clang__)
        #pragma GCC unroll 16
#elif defined(__clang__)
        #pragma clang loop unroll_count(16)
#endif
        for (unsigned j = 0; j < 16; ++j) {
            // Avoid keeping all 16 round constants live across the block loop.
            const auto* kp = kSha256K + 4 * j;
#if defined(__GNUC__) || defined(__clang__)
            if constexpr (Pair) __asm__ volatile("" : "+r"(kp) : "w"(u.a));
#else
            if constexpr (Pair) LYNX_COMPILER_BARRIER();
#endif
            const auto k = vld1q_u32(kp);
            if (j < 12) {
                rounds<true>(a, u, k);
                if constexpr (Pair) rounds<true>(b, v, k);
            } else {
                rounds<false>(a, u, k);
                if constexpr (Pair) rounds<false>(b, v, k);
            }
        }
        a = finish(a, ax);
        if constexpr (Pair) b = finish(b, by);
    }
    x = a;
    if constexpr (Pair) y = b;
}

} // namespace

void sha256_arm_sha2(uint32_t state[8], const uint8_t* data, std::size_t count) noexcept {
    State x{vld1q_u32(state), vld1q_u32(state + 4)}, unused{};
    compress<false>(x, unused, data, nullptr, count);
    vst1q_u32(state, x.abcd);
    vst1q_u32(state + 4, x.efgh);
}

void sha256_x4_arm_sha2(uint32_t* state, const uint8_t* const data[], std::size_t count) noexcept {
    if (count == 0) return;
    auto lo = vld4q_u32(state);
    auto hi = vld4q_u32(state + 16);
    State a{lo.val[0], hi.val[0]}, b{lo.val[1], hi.val[1]};
    State c{lo.val[2], hi.val[2]}, d{lo.val[3], hi.val[3]};
    compress<true>(a, b, data[0], data[1], count);
    compress<true>(c, d, data[2], data[3], count);
    vst4q_u32(state, (uint32x4x4_t{{a.abcd, b.abcd, c.abcd, d.abcd}}));
    vst4q_u32(state + 16, (uint32x4x4_t{{a.efgh, b.efgh, c.efgh, d.efgh}}));
}

} // namespace lynx_internal::integrity

#if defined(LYNX_SWIFTPM_BUILD) && defined(__clang__)
#pragma clang attribute pop
#endif
#endif
