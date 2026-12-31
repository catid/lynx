// SPDX-License-Identifier: BSD-3-Clause
#include "lynx_sve2.hpp"
#include <arm_sve.h>

namespace lynx_sve2 {
void multiply(uint8_t* dst, const uint8_t* src, size_t n,
              const uint8_t* lo, const uint8_t* hi, bool add) noexcept {
    const auto all = svptrue_b8();
    const auto l = svld1rq_u8(all, lo);
    const auto h = svld1rq_u8(all, hi);
    #pragma GCC unroll 4
    for (size_t i = 0; i < n; i += svcntb()) {
        const auto pg = svwhilelt_b8(i, n);
        const auto x = svld1_u8(pg, src+i);
        const auto a = svtbl_u8(l, svand_n_u8_x(all, x, 15));
        const auto b = svtbl_u8(h, svlsr_n_u8_x(all, x, 4));
        svst1_u8(pg, dst+i, add ? sveor3_u8(svld1_u8(pg, dst+i), a, b) : sveor_u8_x(all, a, b));
    }
}

template<unsigned N, bool Acc>
static inline void reduce(uint8_t* dst, const uint8_t* const* inputs, size_t n) noexcept {
    // Keep row bases in registers across stores through the byte pointer.
    const uint8_t* src[N];
    #pragma GCC unroll 8
    for (unsigned j = 0; j < N; ++j) src[j] = inputs[j];
    #pragma GCC unroll 2
    for (size_t i = 0; i < n; i += svcntb()) {
        const auto pg = svwhilelt_b8(i, n);
        auto a = Acc ? svld1_u8(pg, dst+i) : svld1_u8(pg, src[0]+i);
        unsigned j = Acc ? 0 : 1;
        #pragma GCC unroll 4
        for (; j+1 < N; j += 2)
            a = sveor3_u8(a, svld1_u8(pg, src[j]+i), svld1_u8(pg, src[j+1]+i));
        if (j < N) a = sveor_u8_x(pg, a, svld1_u8(pg, src[j]+i));
        svst1_u8(pg, dst+i, a);
    }
}

// Caller restricts each reduction to 2..8 sources.
void parity(uint8_t* dst, const uint8_t* const* src, size_t rows, size_t n, bool acc) noexcept {
    switch (rows) {
    case 2: return acc ? reduce<2,true>(dst,src,n) : reduce<2,false>(dst,src,n);
    case 3: return acc ? reduce<3,true>(dst,src,n) : reduce<3,false>(dst,src,n);
    case 4: return acc ? reduce<4,true>(dst,src,n) : reduce<4,false>(dst,src,n);
    case 5: return acc ? reduce<5,true>(dst,src,n) : reduce<5,false>(dst,src,n);
    case 6: return acc ? reduce<6,true>(dst,src,n) : reduce<6,false>(dst,src,n);
    case 7: return acc ? reduce<7,true>(dst,src,n) : reduce<7,false>(dst,src,n);
    case 8: return acc ? reduce<8,true>(dst,src,n) : reduce<8,false>(dst,src,n);
    }
}
}
