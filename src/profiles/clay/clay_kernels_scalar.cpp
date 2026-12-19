/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_kernels_scalar.cpp — Isolated Pure-Scalar Clay Coupled-Pair Kernels.
 * Uses strictly general-purpose registers (64-bit SWAR xtime for c == 0x02 +
 * consteval 64 KiB .rodata GF(2^8) 0x11D full mul table with 64-bit batched
 * loads/stores); 0 XMM/MMX/SIMD instructions, 0 .init_array.
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "core/lynx_internal.hpp"
#include "profiles/clay/clay_kernels.hpp"

#include <cstring>

namespace lynx_clay {

namespace {

struct ClayScalarMulTable {
    alignas(64) uint8_t mul[256][256];
};

consteval ClayScalarMulTable make_clay_scalar_mul_table() noexcept {
    ClayScalarMulTable t{};
    for (uint32_t c = 0u; c < 256u; ++c) {
        uint8_t lo[16]{};
        uint8_t hi[16]{};
        for (uint32_t n = 0u; n < 16u; ++n) {
            uint8_t a = static_cast<uint8_t>(c);
            uint8_t b = static_cast<uint8_t>(n);
            uint8_t p = 0u;
            for (uint32_t bit = 0u; bit < 4u; ++bit) {
                if ((b & 1u) != 0u) {
                    p = static_cast<uint8_t>(p ^ a);
                }
                const uint8_t hi_bit = static_cast<uint8_t>(a & 0x80u);
                a = static_cast<uint8_t>(a << 1u);
                if (hi_bit != 0u) {
                    a = static_cast<uint8_t>(a ^ 0x1Du);
                }
                b = static_cast<uint8_t>(b >> 1u);
            }
            lo[n] = p;
        }
        for (uint32_t n = 0u; n < 16u; ++n) {
            uint8_t v = lo[n];
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint8_t hi_bit = static_cast<uint8_t>(v & 0x80u);
                v = static_cast<uint8_t>(v << 1u);
                if (hi_bit != 0u) {
                    v = static_cast<uint8_t>(v ^ 0x1Du);
                }
            }
            hi[n] = v;
        }
        for (uint32_t h = 0u; h < 16u; ++h) {
            const uint8_t hv = hi[h];
            uint8_t* row = t.mul[c] + (h << 4u);
            for (uint32_t l = 0u; l < 16u; ++l) {
                row[l] = static_cast<uint8_t>(hv ^ lo[l]);
            }
        }
    }
    return t;
}

constexpr ClayScalarMulTable kClayScalarMul = make_clay_scalar_mul_table();

inline uint8_t scalar_xtime_byte(uint8_t x) noexcept {
    const uint8_t hi = static_cast<uint8_t>((x & 0x80u) ? 0x1Du : 0x00u);
    return static_cast<uint8_t>((x << 1u) ^ hi);
}

inline uint64_t scalar_xtime_u64(uint64_t d) noexcept {
    const uint64_t hi = (d & UINT64_C(0x8080808080808080)) >> 7u;
    const uint64_t sh = (d & UINT64_C(0x7F7F7F7F7F7F7F7F)) << 1u;
    return sh ^ (hi * UINT64_C(0x1D));
}

inline uint64_t scalar_load_u64(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void scalar_store_u64(uint8_t* p, uint64_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

inline uint64_t scalar_apply_u64(uint64_t v, const uint8_t* tbl) noexcept {
    const uint64_t b0 = tbl[(v >>  0u) & 0xFFu];
    const uint64_t b1 = tbl[(v >>  8u) & 0xFFu];
    const uint64_t b2 = tbl[(v >> 16u) & 0xFFu];
    const uint64_t b3 = tbl[(v >> 24u) & 0xFFu];
    const uint64_t b4 = tbl[(v >> 32u) & 0xFFu];
    const uint64_t b5 = tbl[(v >> 40u) & 0xFFu];
    const uint64_t b6 = tbl[(v >> 48u) & 0xFFu];
    const uint64_t b7 = tbl[(v >> 56u) & 0xFFu];
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u) |
           (b4 << 32u) | (b5 << 40u) | (b6 << 48u) | (b7 << 56u);
}

inline void scalar_scale_one(
    uint8_t*       out,
    const uint8_t* src,
    uint8_t        c,
    std::size_t    bytes) noexcept {
    if (c == 0u) {
        std::memset(out, 0, bytes);
        return;
    }
    if (c == 1u) {
        if (out != src) {
            std::memmove(out, src, bytes);
        }
        return;
    }
    std::size_t i = 0u;
    if (c == 0x02u) {
        for (; bytes - i >= 8u; i += 8u) {
            scalar_store_u64(out + i, scalar_xtime_u64(scalar_load_u64(src + i)));
        }
        for (; i < bytes; ++i) {
            out[i] = scalar_xtime_byte(src[i]);
        }
        return;
    }
    const uint8_t* tbl = kClayScalarMul.mul[c];
    for (; bytes - i >= 8u; i += 8u) {
        scalar_store_u64(out + i, scalar_apply_u64(scalar_load_u64(src + i), tbl));
    }
    for (; i < bytes; ++i) {
        out[i] = tbl[src[i]];
    }
}

inline void scalar_xor_acc_bytes(uint8_t* dst, const uint8_t* src, std::size_t n) noexcept {
    std::size_t i = 0u;
    for (; n - i >= 32u; i += 32u) {
        scalar_store_u64(dst + i +  0u, scalar_load_u64(dst + i +  0u) ^ scalar_load_u64(src + i +  0u));
        scalar_store_u64(dst + i +  8u, scalar_load_u64(dst + i +  8u) ^ scalar_load_u64(src + i +  8u));
        scalar_store_u64(dst + i + 16u, scalar_load_u64(dst + i + 16u) ^ scalar_load_u64(src + i + 16u));
        scalar_store_u64(dst + i + 24u, scalar_load_u64(dst + i + 24u) ^ scalar_load_u64(src + i + 24u));
    }
    for (; n - i >= 8u; i += 8u) {
        scalar_store_u64(dst + i, scalar_load_u64(dst + i) ^ scalar_load_u64(src + i));
    }
    for (; i < n; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ src[i]);
    }
}

inline void scalar_xtime_xor_acc_bytes(uint8_t* dst, const uint8_t* src, std::size_t n) noexcept {
    std::size_t i = 0u;
    for (; n - i >= 8u; i += 8u) {
        scalar_store_u64(dst + i, scalar_load_u64(dst + i) ^ scalar_xtime_u64(scalar_load_u64(src + i)));
    }
    for (; i < n; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ scalar_xtime_byte(src[i]));
    }
}

inline void scalar_muladd_w(uint8_t* dst, const uint8_t* src, uint8_t w, std::size_t n) noexcept {
    if (w == 0u || n == 0u) {
        return;
    }
    if (w == 1u) {
        scalar_xor_acc_bytes(dst, src, n);
        return;
    }
    if (w == 2u) {
        scalar_xtime_xor_acc_bytes(dst, src, n);
        return;
    }
    const uint8_t* tbl = kClayScalarMul.mul[w];
    std::size_t i = 0u;
    for (; n - i >= 8u; i += 8u) {
        const uint64_t out = scalar_load_u64(dst + i) ^ scalar_apply_u64(scalar_load_u64(src + i), tbl);
        scalar_store_u64(dst + i, out);
    }
    for (; i < n; ++i) {
        dst[i] = static_cast<uint8_t>(dst[i] ^ tbl[src[i]]);
    }
}

inline void scalar_muladd_rows(
    uint8_t* const dst[4],
    const uint8_t* src,
    const uint8_t  w[4],
    uint32_t       n_rows,
    std::size_t    n) noexcept {
    for (uint32_t r = 0u; r < n_rows; ++r) {
        scalar_muladd_w(dst[r], src, w[r], n);
    }
}

inline void scalar_couple_pair_fast(
    uint8_t*       out_a,
    uint8_t*       out_b,
    const uint8_t* a,
    const uint8_t* b,
    uint8_t        c,
    std::size_t    n) noexcept {
    if (c == 0x02u) {
        std::size_t i = 0u;
        for (; n - i >= 8u; i += 8u) {
            const uint64_t va = scalar_load_u64(a + i);
            const uint64_t vb = scalar_load_u64(b + i);
            const uint64_t u  = scalar_xtime_u64(va ^ vb);
            scalar_store_u64(out_a + i, va ^ u);
            scalar_store_u64(out_b + i, vb ^ u);
        }
        for (; i < n; ++i) {
            const uint8_t va = a[i];
            const uint8_t vb = b[i];
            const uint8_t u  = scalar_xtime_byte(static_cast<uint8_t>(va ^ vb));
            out_a[i] = static_cast<uint8_t>(va ^ u);
            out_b[i] = static_cast<uint8_t>(vb ^ u);
        }
        return;
    }
    if (c == 0x00u) {
        for (std::size_t k = 0u; k < n; ++k) {
            const uint8_t va = a[k];
            const uint8_t vb = b[k];
            out_a[k] = va;
            out_b[k] = vb;
        }
        return;
    }
    if (c == 0x01u) {
        for (std::size_t k = 0u; k < n; ++k) {
            const uint8_t va = a[k];
            const uint8_t vb = b[k];
            out_a[k] = vb;
            out_b[k] = va;
        }
        return;
    }
    const uint8_t* tbl_c = kClayScalarMul.mul[c];
    std::size_t i = 0u;
    for (; n - i >= 8u; i += 8u) {
        const uint64_t va = scalar_load_u64(a + i);
        const uint64_t vb = scalar_load_u64(b + i);
        const uint64_t u  = scalar_apply_u64(va ^ vb, tbl_c);
        scalar_store_u64(out_a + i, va ^ u);
        scalar_store_u64(out_b + i, vb ^ u);
    }
    for (; i < n; ++i) {
        const uint8_t va = a[i];
        const uint8_t vb = b[i];
        const uint8_t u  = tbl_c[static_cast<uint8_t>(va ^ vb)];
        out_a[i] = static_cast<uint8_t>(va ^ u);
        out_b[i] = static_cast<uint8_t>(vb ^ u);
    }
}

inline void scalar_couple_one_fast(
    uint8_t*       out,
    const uint8_t* a,
    const uint8_t* b,
    uint8_t        c,
    std::size_t    n) noexcept {
    if (c == 0x02u) {
        std::size_t i = 0u;
        for (; n - i >= 8u; i += 8u) {
            const uint64_t va = scalar_load_u64(a + i);
            const uint64_t vb = scalar_load_u64(b + i);
            scalar_store_u64(out + i, va ^ scalar_xtime_u64(va ^ vb));
        }
        for (; i < n; ++i) {
            const uint8_t va = a[i];
            out[i] = static_cast<uint8_t>(va ^ scalar_xtime_byte(static_cast<uint8_t>(va ^ b[i])));
        }
        return;
    }
    if (c == 0x00u) {
        std::memcpy(out, a, n);
        return;
    }
    if (c == 0x01u) {
        std::memcpy(out, b, n);
        return;
    }
    const uint8_t* tbl_c = kClayScalarMul.mul[c];
    std::size_t i = 0u;
    for (; n - i >= 8u; i += 8u) {
        const uint64_t va = scalar_load_u64(a + i);
        const uint64_t vb = scalar_load_u64(b + i);
        scalar_store_u64(out + i, va ^ scalar_apply_u64(va ^ vb, tbl_c));
    }
    for (; i < n; ++i) {
        const uint8_t va = a[i];
        out[i] = static_cast<uint8_t>(va ^ tbl_c[static_cast<uint8_t>(va ^ b[i])]);
    }
}

inline void scalar_emit_mode1_row(
    uint8_t*       dst,
    const uint8_t* acc,
    const uint8_t* peer,
    bool           is_uf,
    uint8_t        inv_c,
    uint8_t        inv_c_c1,
    std::size_t    n) noexcept {
    if (is_uf) {
        if (dst != acc) {
            std::memcpy(dst, acc, n);
        }
        return;
    }
    const uint8_t* tbl_ic  = kClayScalarMul.mul[inv_c];
    const uint8_t* tbl_ic1 = kClayScalarMul.mul[inv_c_c1];
    std::size_t i = 0u;
    if (peer != nullptr) {
        if (static_cast<uint8_t>(inv_c ^ inv_c_c1) == 1u) {
            for (; n - i >= 8u; i += 8u) {
                const uint64_t pv = scalar_load_u64(peer + i);
                const uint64_t av = scalar_load_u64(acc + i);
                scalar_store_u64(dst + i, pv ^ scalar_apply_u64(av ^ pv, tbl_ic));
            }
            for (; i < n; ++i) {
                const uint8_t pv = peer[i];
                dst[i] = static_cast<uint8_t>(pv ^ tbl_ic[static_cast<uint8_t>(acc[i] ^ pv)]);
            }
        } else {
            for (; n - i >= 8u; i += 8u) {
                const uint64_t va = scalar_apply_u64(scalar_load_u64(acc + i), tbl_ic);
                const uint64_t vp = scalar_apply_u64(scalar_load_u64(peer + i), tbl_ic1);
                scalar_store_u64(dst + i, va ^ vp);
            }
            for (; i < n; ++i) {
                dst[i] = static_cast<uint8_t>(tbl_ic[acc[i]] ^ tbl_ic1[peer[i]]);
            }
        }
    } else {
        for (; n - i >= 8u; i += 8u) {
            scalar_store_u64(dst + i, scalar_apply_u64(scalar_load_u64(acc + i), tbl_ic));
        }
        for (; i < n; ++i) {
            dst[i] = tbl_ic[acc[i]];
        }
    }
}

} // namespace

LYNX_NOINLINE void clay_couple_pair_scalar(
    uint8_t*       out_a,
    uint8_t*       out_b,
    const uint8_t* a,
    const uint8_t* b,
    uint8_t        c,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    if (c == 0x00u) {
        if (out_a == a && out_b == b) {
            return;
        }
        std::size_t i = 0u;
        for (; bytes - i >= 8u; i += 8u) {
            const uint64_t va = scalar_load_u64(a + i);
            const uint64_t vb = scalar_load_u64(b + i);
            scalar_store_u64(out_a + i, va);
            scalar_store_u64(out_b + i, vb);
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i];
            const uint8_t vb = b[i];
            out_a[i] = va;
            out_b[i] = vb;
        }
        return;
    }
    if (c == 0x01u) {
        if (out_a == b && out_b == a) {
            return;
        }
        std::size_t i = 0u;
        for (; bytes - i >= 8u; i += 8u) {
            const uint64_t va = scalar_load_u64(a + i);
            const uint64_t vb = scalar_load_u64(b + i);
            scalar_store_u64(out_a + i, vb);
            scalar_store_u64(out_b + i, va);
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i];
            const uint8_t vb = b[i];
            out_a[i] = vb;
            out_b[i] = va;
        }
        return;
    }
    if (c == 0x02u) {
        std::size_t i = 0u;
        for (; bytes - i >= 8u; i += 8u) {
            const uint64_t va = scalar_load_u64(a + i);
            const uint64_t vb = scalar_load_u64(b + i);
            const uint64_t u  = scalar_xtime_u64(va ^ vb);
            scalar_store_u64(out_a + i, va ^ u);
            scalar_store_u64(out_b + i, vb ^ u);
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i];
            const uint8_t vb = b[i];
            const uint8_t u  = scalar_xtime_byte(static_cast<uint8_t>(va ^ vb));
            out_a[i] = static_cast<uint8_t>(va ^ u);
            out_b[i] = static_cast<uint8_t>(vb ^ u);
        }
        return;
    }
    const uint8_t* tbl_c = kClayScalarMul.mul[c];
    std::size_t i = 0u;
    for (; bytes - i >= 8u; i += 8u) {
        const uint64_t va = scalar_load_u64(a + i);
        const uint64_t vb = scalar_load_u64(b + i);
        const uint64_t u  = scalar_apply_u64(va ^ vb, tbl_c);
        scalar_store_u64(out_a + i, va ^ u);
        scalar_store_u64(out_b + i, vb ^ u);
    }
    for (; i < bytes; ++i) {
        const uint8_t va = a[i];
        const uint8_t vb = b[i];
        const uint8_t u  = tbl_c[static_cast<uint8_t>(va ^ vb)];
        out_a[i] = static_cast<uint8_t>(va ^ u);
        out_b[i] = static_cast<uint8_t>(vb ^ u);
    }
}

LYNX_NOINLINE void clay_couple_one_scalar(
    uint8_t*       out,
    const uint8_t* a,
    const uint8_t* b,
    uint8_t        c,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    if (c == 0x00u) {
        if (out != a) {
            std::memmove(out, a, bytes);
        }
        return;
    }
    if (c == 0x01u) {
        if (out != b) {
            std::memmove(out, b, bytes);
        }
        return;
    }
    if (c == 0x02u) {
        std::size_t i = 0u;
        for (; bytes - i >= 8u; i += 8u) {
            const uint64_t va = scalar_load_u64(a + i);
            const uint64_t vb = scalar_load_u64(b + i);
            scalar_store_u64(out + i, va ^ scalar_xtime_u64(va ^ vb));
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i];
            const uint8_t vb = b[i];
            out[i] = static_cast<uint8_t>(va ^ scalar_xtime_byte(static_cast<uint8_t>(va ^ vb)));
        }
        return;
    }
    const uint8_t* tbl_c = kClayScalarMul.mul[c];
    std::size_t i = 0u;
    for (; bytes - i >= 8u; i += 8u) {
        const uint64_t va = scalar_load_u64(a + i);
        const uint64_t vb = scalar_load_u64(b + i);
        scalar_store_u64(out + i, va ^ scalar_apply_u64(va ^ vb, tbl_c));
    }
    for (; i < bytes; ++i) {
        const uint8_t va = a[i];
        out[i] = static_cast<uint8_t>(va ^ tbl_c[static_cast<uint8_t>(va ^ b[i])]);
    }
}

LYNX_NOINLINE void clay_lincomb2_scalar(
    uint8_t*       out,
    const uint8_t* src0,
    uint8_t        c0,
    const uint8_t* src1,
    uint8_t        c1,
    std::size_t    bytes) noexcept {
    if (bytes == 0u) {
        return;
    }
    if (c0 == 0u) {
        scalar_scale_one(out, src1, c1, bytes);
        return;
    }
    if (c1 == 0u) {
        scalar_scale_one(out, src0, c0, bytes);
        return;
    }
    std::size_t i = 0u;
    if (c0 == 1u && c1 == 1u) {
        for (; bytes - i >= 8u; i += 8u) {
            scalar_store_u64(out + i, scalar_load_u64(src0 + i) ^ scalar_load_u64(src1 + i));
        }
        for (; i < bytes; ++i) {
            out[i] = static_cast<uint8_t>(src0[i] ^ src1[i]);
        }
        return;
    }
    const uint8_t* t0 = kClayScalarMul.mul[c0];
    const uint8_t* t1 = kClayScalarMul.mul[c1];
    for (; bytes - i >= 8u; i += 8u) {
        const uint64_t v0 = scalar_apply_u64(scalar_load_u64(src0 + i), t0);
        const uint64_t v1 = scalar_apply_u64(scalar_load_u64(src1 + i), t1);
        scalar_store_u64(out + i, v0 ^ v1);
    }
    for (; i < bytes; ++i) {
        out[i] = static_cast<uint8_t>(t0[src0[i]] ^ t1[src1[i]]);
    }
}

LYNX_NOINLINE void clay_encode_group_q4_scalar(
    const ClayEncodeGroupQ4Args* args) noexcept {
    if (!args || args->len == 0u || args->real_cnt == 0u || args->real_cnt > 4u ||
        args->alpha < 4u || args->dim_stride == 0u) {
        return;
    }
    const std::size_t len      = args->len;
    const std::size_t sub_b    = args->subpacket_bytes;
    const uint32_t    alpha    = args->alpha;
    const uint32_t    s        = args->dim_stride;
    const uint32_t    step     = 4u * s;
    const uint8_t     c        = args->coupling_c;
    const uint32_t    real_cnt = args->real_cnt;
    const bool        accum    = (args->accumulate != 0u);
    const bool        has_perm = ((args->slot_perm[0] | args->slot_perm[1] |
                                   args->slot_perm[2] | args->slot_perm[3]) != 0u);
    const uint32_t    sp[4]    = {
        (has_perm ? static_cast<uint32_t>(args->slot_perm[0]) : 0u) * s,
        (has_perm ? static_cast<uint32_t>(args->slot_perm[1]) : 1u) * s,
        (has_perm ? static_cast<uint32_t>(args->slot_perm[2]) : 2u) * s,
        (has_perm ? static_cast<uint32_t>(args->slot_perm[3]) : 3u) * s
    };

    uint8_t row_nz[4] = {0u, 0u, 0u, 0u};
    for (uint32_t r = 0u; r < 4u; ++r) {
        uint8_t nz = 0u;
        for (uint32_t j = 0u; j < real_cnt; ++j) {
            nz |= args->h_grp[r][j];
            if (real_cnt < 4u) {
                nz |= args->h_grp_c1[r][j];
            }
        }
        for (uint32_t j = real_cnt; j < 4u; ++j) {
            nz |= args->h_grp_c[r][j];
        }
        row_nz[r] = nz;
    }

    constexpr std::size_t kStkTile  = 64u;
    constexpr std::size_t kFullTile = 256u;
    uint8_t fb_stk[12][kStkTile];
    const std::size_t kTile = (args->tile_scratch != nullptr) ? kFullTile : kStkTile;
    uint8_t* fb[12];
    for (uint32_t fi = 0u; fi < 12u; ++fi) {
        fb[fi] = (args->tile_scratch != nullptr)
                     ? (args->tile_scratch + static_cast<std::size_t>(fi) * kFullTile)
                     : fb_stk[fi];
    }

    const uint32_t n_fib_tot  = alpha >> 2u;
    const uint32_t fib_beg    = args->fiber_begin;
    const uint32_t fib_end    = (args->fiber_end == 0u || args->fiber_end > n_fib_tot) ? n_fib_tot : args->fiber_end;
    const bool     compact_bp = ((args->reserved0 & 1u) != 0u);
    for (uint32_t fidx = fib_beg; fidx < fib_end; ++fidx) {
        {
            const uint32_t base = (((s & (s - 1u)) == 0u) ? (((fidx & ~(s - 1u)) << 2u) | (fidx & (s - 1u))) : ((fidx / s) * step + (fidx % s)));
            const uint32_t z_f[4] = { base + sp[0], base + sp[1], base + sp[2], base + sp[3] };
            const uint8_t* in_p[4][4]{};
            for (uint32_t j = 0u; j < real_cnt; ++j) {
                for (uint32_t u = 0u; u < 4u; ++u) {
                    const uint32_t z_orig = (args->plane_map != nullptr)
                                                ? static_cast<uint32_t>(args->plane_map[z_f[u]])
                                                : z_f[u];
                    const uint32_t pslot = static_cast<uint32_t>(args->l2p_ptrs[j][z_orig]);
                    in_p[u][j] = (args->data_ptrs[j] != nullptr)
                                     ? (args->data_ptrs[j] + static_cast<std::size_t>(pslot) * sub_b)
                                     : (args->subpkt_ptrs[j][pslot] + args->subpkt_off);
                }
            }
            uint8_t* bp_u[4];
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t slot_u = has_perm ? static_cast<uint32_t>(args->slot_perm[u]) : u;
                const uint32_t bp_idx = compact_bp ? ((fidx - fib_beg) * 4u + slot_u) : z_f[u];
                bp_u[u] = args->b_par + static_cast<std::size_t>(bp_idx) * 4u * len;
            }

            for (std::size_t off = 0u; off < len; off += kTile) {
                const std::size_t tlen = (len - off < kTile) ? (len - off) : kTile;
                uint32_t fb_idx[4][4]{};
                uint32_t fslot = 0u;
                for (uint32_t u = 1u; u < real_cnt; ++u) {
                    for (uint32_t j = 0u; j < u; ++j) {
                        fb_idx[u][j] = fslot++;
                        fb_idx[j][u] = fslot++;
                        scalar_couple_pair_fast(
                            fb[fb_idx[u][j]], fb[fb_idx[j][u]],
                            in_p[u][j] + off, in_p[j][u] + off, c, tlen);
                    }
                }
                for (uint32_t u = 0u; u < 4u; ++u) {
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        uint8_t* dst = bp_u[u] + static_cast<std::size_t>(r) * len + off;
                        if (row_nz[r] == 0u) {
                            if (!accum) {
                                std::memset(dst, 0, tlen);
                            }
                            continue;
                        }
                        if (!accum) {
                            std::memset(dst, 0, tlen);
                        }
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            if (j < real_cnt && u < real_cnt) {
                                const uint8_t* src = (j == u) ? (in_p[u][j] + off) : fb[fb_idx[u][j]];
                                scalar_muladd_w(dst, src, args->h_grp[r][j], tlen);
                            } else if (j < real_cnt && u >= real_cnt) {
                                scalar_muladd_w(dst, in_p[u][j] + off, args->h_grp_c1[r][j], tlen);
                            } else if (j >= real_cnt && u < real_cnt) {
                                scalar_muladd_w(dst, in_p[j][u] + off, args->h_grp_c[r][j], tlen);
                            }
                        }
                    }
                }
            }
        }
    }
}

LYNX_NOINLINE void clay_uncouple_parity_q4_scalar(
    const ClayUncoupleParityQ4Args* args) noexcept {
    if (!args || args->len == 0u || args->alpha < 4u || args->dim_stride == 0u) {
        return;
    }
    const std::size_t len   = args->len;
    const std::size_t sub_b = args->subpacket_bytes;
    const uint32_t    alpha = args->alpha;
    const uint32_t    s     = args->dim_stride;
    const uint32_t    step  = 4u * s;
    const uint8_t     c     = args->coupling_c;

    const uint32_t n_fib_tot  = alpha >> 2u;
    const uint32_t fib_beg    = args->fiber_begin;
    const uint32_t fib_end    = (args->fiber_end == 0u || args->fiber_end > n_fib_tot) ? n_fib_tot : args->fiber_end;
    const bool     compact_bp = ((args->reserved[0] & 1u) != 0u);
    const bool     has_rs     = ((args->row_scale[0] | args->row_scale[1] | args->row_scale[2] | args->row_scale[3]) != 0u) &&
                                !(args->row_scale[0] == 1u && args->row_scale[1] == 1u &&
                                  args->row_scale[2] == 1u && args->row_scale[3] == 1u);

    for (uint32_t fidx = fib_beg; fidx < fib_end; ++fidx) {
        const uint32_t base = (((s & (s - 1u)) == 0u) ? (((fidx & ~(s - 1u)) << 2u) | (fidx & (s - 1u))) : ((fidx / s) * step + (fidx % s)));
        const uint32_t z_f[4] = { base, base + s, base + 2u * s, base + 3u * s };
        const uint32_t bp_z[4] = {
            compact_bp ? ((fidx - fib_beg) * 4u + 0u) : z_f[0],
            compact_bp ? ((fidx - fib_beg) * 4u + 1u) : z_f[1],
            compact_bp ? ((fidx - fib_beg) * 4u + 2u) : z_f[2],
            compact_bp ? ((fidx - fib_beg) * 4u + 3u) : z_f[3]
        };
        for (uint32_t u = 0u; u < 4u; ++u) {
            uint8_t* dst = args->parity_ptrs[u] +
                static_cast<std::size_t>(args->l2p_ptrs[u][z_f[u]]) * sub_b;
            const uint8_t* src = args->b_par +
                (static_cast<std::size_t>(bp_z[u]) * 4u + u) * len;
            if (has_rs && args->row_scale[u] != 1u) {
                scalar_scale_one(dst, src, args->row_scale[u], len);
            } else {
                std::memcpy(dst, src, len);
            }
        }
        for (uint32_t u = 1u; u < 4u; ++u) {
            for (uint32_t j = 0u; j < u; ++j) {
                uint8_t* out1 = args->parity_ptrs[j] +
                    static_cast<std::size_t>(args->l2p_ptrs[j][z_f[u]]) * sub_b;
                uint8_t* out2 = args->parity_ptrs[u] +
                    static_cast<std::size_t>(args->l2p_ptrs[u][z_f[j]]) * sub_b;
                const uint8_t* bp1 = args->b_par +
                    (static_cast<std::size_t>(bp_z[u]) * 4u + j) * len;
                const uint8_t* bp2 = args->b_par +
                    (static_cast<std::size_t>(bp_z[j]) * 4u + u) * len;
                if (has_rs) {
                    scalar_scale_one(out1, bp1, args->row_scale[j], len);
                    scalar_scale_one(out2, bp2, args->row_scale[u], len);
                    scalar_couple_pair_fast(out1, out2, out1, out2, c, len);
                } else {
                    scalar_couple_pair_fast(out1, out2, bp1, bp2, c, len);
                }
            }
        }
    }
}

LYNX_NOINLINE void clay_encode_fused_pair_q4_scalar(
    const ClayEncodeFusedPairQ4Args* fargs) noexcept {
    if (!fargs || fargs->n_grps == 0u || fargs->n_grps > 3u || !fargs->grps[0]) {
        return;
    }
    const ClayEncodeGroupQ4Args* g0 = fargs->grps[0];
    const std::size_t full_len = g0->len;
    const uint32_t    alpha    = g0->alpha;
    const uint32_t    s        = g0->dim_stride;
    if (full_len == 0u || alpha < 4u || s == 0u) {
        return;
    }
    const uint32_t n_fib_tot = alpha >> 2u;
    const uint32_t fib_beg   = g0->fiber_begin;
    const uint32_t fib_end   = (g0->fiber_end == 0u || g0->fiber_end > n_fib_tot) ? n_fib_tot : g0->fiber_end;
    if (fib_beg >= fib_end) {
        return;
    }
    const uint32_t step = 4u * s;
    constexpr std::size_t kSub = 128u;
    alignas(64) uint8_t fbuf[16u * kSub];

    for (uint32_t fidx = fib_beg; fidx < fib_end; ++fidx) {
        if (fargs->verify_nonzero != nullptr && *fargs->verify_nonzero != 0u) {
            return;
        }
        const uint32_t base = (((s & (s - 1u)) == 0u) ? (((fidx & ~(s - 1u)) << 2u) | (fidx & (s - 1u))) : ((fidx / s) * step + (fidx % s)));
        for (std::size_t off = 0u; off < full_len; off += kSub) {
            const std::size_t slen = (full_len - off < kSub) ? (full_len - off) : kSub;
            if (g0->accumulate != 0u) {
                for (uint32_t u = 0u; u < 4u; ++u) {
                    const uint8_t* src_bp = g0->b_par + static_cast<std::size_t>(base + u * s) * 4u * full_len + off;
                    uint8_t*       dst_fb = fbuf + static_cast<std::size_t>(u) * 4u * slen;
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        std::memcpy(dst_fb + static_cast<std::size_t>(r) * slen,
                                    src_bp + static_cast<std::size_t>(r) * full_len, slen);
                    }
                }
            }
            for (uint32_t gi = 0u; gi < fargs->n_grps; ++gi) {
                ClayEncodeGroupQ4Args lg = *fargs->grps[gi];
                for (uint32_t j = 0u; j < lg.real_cnt; ++j) {
                    if (lg.data_ptrs[j] != nullptr) {
                        lg.data_ptrs[j] += off;
                    }
                }
                lg.subpkt_off  += off;
                lg.b_par        = fbuf;
                lg.len          = slen;
                lg.accumulate   = (gi == 0u) ? g0->accumulate : 1u;
                lg.reserved0    = static_cast<uint8_t>(lg.reserved0 | 1u);
                lg.fiber_begin  = fidx;
                lg.fiber_end    = fidx + 1u;
                clay_encode_group_q4_scalar(&lg);
            }
            if (fargs->uncouple != nullptr) {
                ClayUncoupleParityQ4Args lu = *fargs->uncouple;
                for (uint32_t u = 0u; u < 4u; ++u) {
                    lu.parity_ptrs[u] += off;
                }
                lu.b_par         = fbuf;
                lu.len           = slen;
                lu.use_nt_stores = (lu.use_nt_stores != 0u && (off & 63u) == 0u && (slen & 63u) == 0u) ? 1u : 0u;
                lu.reserved[0]   = static_cast<uint8_t>(lu.reserved[0] | 1u);
                lu.fiber_begin   = fidx;
                lu.fiber_end     = fidx + 1u;
                clay_uncouple_parity_q4_scalar(&lu);
            } else if (fargs->verify_nonzero != nullptr) {
                uint64_t nz = 0u;
                const std::size_t tot = (slen <= kSub) ? (16u * slen) : (16u * kSub);
                for (std::size_t k = 0u; k + 8u <= tot; k += 8u) {
                    uint64_t v = 0u;
                    std::memcpy(&v, fbuf + k, 8u);
                    nz |= v;
                }
                if (nz != 0u) {
                    *fargs->verify_nonzero = 1u;
                    return;
                }
            } else {
                for (uint32_t u = 0u; u < 4u; ++u) {
                    uint8_t*       dst_bp = g0->b_par + static_cast<std::size_t>(base + u * s) * 4u * full_len + off;
                    const uint8_t* src_fb = fbuf + static_cast<std::size_t>(u) * 4u * slen;
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        std::memcpy(dst_bp + static_cast<std::size_t>(r) * full_len,
                                    src_fb + static_cast<std::size_t>(r) * slen, slen);
                    }
                }
            }
        }
    }
}


LYNX_NOINLINE void clay_couple_matvec_r4_batch_scalar(
    const ClayCoupleMatvecR4Args* jobs,
    std::size_t                   job_count) noexcept {
    if (!jobs || job_count == 0u) {
        return;
    }
    constexpr std::size_t kTile = 512u;
    uint8_t acc_buf[4][kTile];
    uint8_t pair_tmp[kTile];

    for (std::size_t ji = 0u; ji < job_count; ++ji) {
        const ClayCoupleMatvecR4Args& job = jobs[ji];
        if (job.len == 0u || job.n_rows == 0u || job.n_rows > 4u) {
            continue;
        }
        const std::size_t len    = job.len;
        const uint32_t    n_rows = job.n_rows;
        const uint8_t     c      = job.coupling_c;
        const uint8_t     mode   = job.uncouple_mode;

        if (mode == 3u && n_rows == 4u) {
            for (uint32_t j = 0u; j < 4u; ++j) {
                const bool is_uf = (j == job.uf_slot);
                scalar_emit_mode1_row(
                    job.out_ptrs[j], job.single_ptrs[j], is_uf ? nullptr : job.peer_ptrs[j],
                    is_uf, job.inv_c, job.inv_c_c1, len);
            }
            continue;
        }

        if (mode == 0u && job.n_pair == 0u) {
            uint8_t* dst_r[4] = {};
            for (uint32_t r = 0u; r < n_rows; ++r) {
                dst_r[r] = job.out_ptrs[r];
                std::memset(dst_r[r], 0, len);
            }
            for (std::size_t k = 0u; k < job.n_single; ++k) {
                scalar_muladd_rows(dst_r, job.single_ptrs[k], job.single_w + k * 4u, n_rows, len);
            }
            continue;
        }

        uint64_t nz64 = 0u;
        for (std::size_t off = 0u; off < len; off += kTile) {
            const std::size_t tlen = (len - off < kTile) ? (len - off) : kTile;
            uint8_t* dst_r[4] = { nullptr, nullptr, nullptr, nullptr };
            for (uint32_t r = 0u; r < n_rows; ++r) {
                dst_r[r] = (mode == 0u) ? (job.out_ptrs[r] + off) : acc_buf[r];
                std::memset(dst_r[r], 0, tlen);
            }
            if (mode == 1u) {
                for (uint32_t j = n_rows; j < 4u; ++j) {
                    std::memset(acc_buf[j], 0, tlen);
                }
            }
            for (std::size_t k = 0u; k < job.n_single; ++k) {
                scalar_muladd_rows(dst_r, job.single_ptrs[k] + off, job.single_w + k * 4u, n_rows, tlen);
            }
            for (std::size_t k = 0u; k < job.n_pair; ++k) {
                scalar_couple_one_fast(
                    pair_tmp, job.pair_a[k] + off, job.pair_b[k] + off, c, tlen);
                scalar_muladd_rows(dst_r, pair_tmp, job.pair_w + k * 4u, n_rows, tlen);
            }
            if (mode == 1u) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const bool is_uf = (j == job.uf_slot);
                    const uint8_t* peer = (!is_uf && job.peer_ptrs[j] != nullptr)
                                              ? (job.peer_ptrs[j] + off)
                                              : nullptr;
                    scalar_emit_mode1_row(
                        job.out_ptrs[j] + off, acc_buf[j], peer,
                        is_uf, job.inv_c, job.inv_c_c1, tlen);
                }
            } else if (mode == 2u) {
                for (uint32_t r = 0u; r < n_rows; ++r) {
                    std::size_t i = 0u;
                    for (; tlen - i >= 8u; i += 8u) {
                        nz64 |= scalar_load_u64(acc_buf[r] + i);
                    }
                    for (; i < tlen; ++i) {
                        nz64 |= static_cast<uint64_t>(acc_buf[r][i]);
                    }
                }
                if (nz64 != 0u && job.out_nonzero != nullptr) {
                    *job.out_nonzero = 1u;
                    return;
                }
            }
        }
    }
}

LYNX_NOINLINE void clay_sparse_matvec_4row_batch_scalar(
    const ClaySparse4RowTile* tiles,
    std::size_t               tile_count,
    std::size_t               len) noexcept {
    if (!tiles || tile_count == 0u || len == 0u) {
        return;
    }
    for (std::size_t ti = 0u; ti < tile_count; ++ti) {
        const ClaySparse4RowTile& t = tiles[ti];
        if (t.n_rows == 0u || t.n_rows > 4u) {
            continue;
        }
        uint8_t* dst_r[4] = {};
        for (uint32_t r = 0u; r < t.n_rows; ++r) {
            dst_r[r] = t.out_ptrs[r];
            std::memset(dst_r[r], 0, len);
        }
        for (std::size_t c = 0u; c < t.n_cols; ++c) {
            scalar_muladd_rows(dst_r, t.col_ptrs[c], t.col_w + c * 4u, t.n_rows, len);
        }
    }
}


LYNX_NOINLINE void clay_uncouple_pair_q4_scalar(
    const ClayUncouplePairQ4Args* args) noexcept {
    if (!args || args->len == 0u || args->alpha < 4u || args->dim_stride == 0u) return;
    const std::size_t len   = args->len;
    const std::size_t sub_b = args->subpacket_bytes;
    const uint32_t    s     = args->dim_stride;
    const uint32_t    step  = 4u * s;
    const uint32_t    n_tot = args->alpha >> 2u;
    const uint32_t    fb    = args->fiber_begin;
    const uint32_t    fe    = (args->fiber_end == 0u || args->fiber_end > n_tot) ? n_tot : args->fiber_end;
    if (fb >= fe) return;
    const uint32_t e0 = args->e0, e1 = args->e1, s0 = args->s0, s1 = args->s1;
    const uint8_t* const r_ic1 = kClayScalarMul.mul[args->inv_c1];
    const uint8_t* const r_c   = kClayScalarMul.mul[args->coupling_c];
    const uint8_t* const r_k00 = kClayScalarMul.mul[args->k00];
    const uint8_t* const r_k01 = kClayScalarMul.mul[args->k01];
    const uint8_t* const r_k10 = kClayScalarMul.mul[args->k10];
    const uint8_t* const r_k11 = kClayScalarMul.mul[args->k11];
    const bool kf = (args->has_kfold != 0u);
    const bool s_pow2 = ((s & (s - 1u)) == 0u);

    for (uint32_t fidx = fb; fidx < fe; ++fidx) {
        const uint32_t base = s_pow2 ? (((fidx & ~(s - 1u)) << 2u) | (fidx & (s - 1u)))
                                     : ((fidx / s) * step + (fidx % s));
        const uint32_t zf[4] = { base, base + s, base + 2u * s, base + 3u * s };
        const uint8_t* const x0 = args->b_par + (static_cast<std::size_t>(zf[s0]) * 4u + e0) * len;
        const uint8_t* const x1 = args->b_par + (static_cast<std::size_t>(zf[s1]) * 4u + e0) * len;
        const uint8_t* const u0 = args->b_par + (static_cast<std::size_t>(zf[e0]) * 4u + e0) * len;
        const uint8_t* const v0 = args->b_par + (static_cast<std::size_t>(zf[e1]) * 4u + e0) * len;
        const uint8_t* const y0 = args->b_par + (static_cast<std::size_t>(zf[s0]) * 4u + e1) * len;
        const uint8_t* const y1 = args->b_par + (static_cast<std::size_t>(zf[s1]) * 4u + e1) * len;
        const uint8_t* const v1 = args->b_par + (static_cast<std::size_t>(zf[e0]) * 4u + e1) * len;
        const uint8_t* const u1 = args->b_par + (static_cast<std::size_t>(zf[e1]) * 4u + e1) * len;

        uint8_t* const d0_s0 = args->out0 + static_cast<std::size_t>(args->l2p0[zf[s0]]) * sub_b;
        uint8_t* const d0_s1 = args->out0 + static_cast<std::size_t>(args->l2p0[zf[s1]]) * sub_b;
        uint8_t* const d0_e0 = args->out0 + static_cast<std::size_t>(args->l2p0[zf[e0]]) * sub_b;
        uint8_t* const d0_e1 = args->out0 + static_cast<std::size_t>(args->l2p0[zf[e1]]) * sub_b;
        uint8_t* const d1_s0 = args->out1 + static_cast<std::size_t>(args->l2p1[zf[s0]]) * sub_b;
        uint8_t* const d1_s1 = args->out1 + static_cast<std::size_t>(args->l2p1[zf[s1]]) * sub_b;
        uint8_t* const d1_e0 = args->out1 + static_cast<std::size_t>(args->l2p1[zf[e0]]) * sub_b;
        uint8_t* const d1_e1 = args->out1 + static_cast<std::size_t>(args->l2p1[zf[e1]]) * sub_b;

        if (!kf) {
            for (std::size_t i = 0u; i < len; ++i) {
                d0_s0[i] = r_ic1[x0[i]];
                d0_s1[i] = r_ic1[x1[i]];
                d1_s0[i] = r_ic1[y0[i]];
                d1_s1[i] = r_ic1[y1[i]];
                d0_e0[i] = u0[i];
                d1_e1[i] = u1[i];
                const uint8_t b01 = v0[i], b10 = v1[i];
                const uint8_t t = r_c[static_cast<uint8_t>(b01 ^ b10)];
                d0_e1[i] = static_cast<uint8_t>(b01 ^ t);
                d1_e0[i] = static_cast<uint8_t>(b10 ^ t);
            }
        } else {
            for (std::size_t i = 0u; i < len; ++i) {
                const uint8_t bx0 = x0[i], bx1 = x1[i];
                const uint8_t by0 = y0[i], by1 = y1[i];
                d0_s0[i] = r_ic1[bx0];
                d0_s1[i] = r_ic1[bx1];
                d1_s0[i] = r_ic1[by0];
                d1_s1[i] = r_ic1[by1];
                d0_e0[i] = static_cast<uint8_t>(u0[i] ^ r_k00[bx0] ^ r_k01[bx1]);
                d1_e1[i] = static_cast<uint8_t>(u1[i] ^ r_k10[by0] ^ r_k11[by1]);
                const uint8_t b01 = static_cast<uint8_t>(v0[i] ^ r_k00[by0] ^ r_k01[by1]);
                const uint8_t b10 = static_cast<uint8_t>(v1[i] ^ r_k10[bx0] ^ r_k11[bx1]);
                const uint8_t t = r_c[static_cast<uint8_t>(b01 ^ b10)];
                d0_e1[i] = static_cast<uint8_t>(b01 ^ t);
                d1_e0[i] = static_cast<uint8_t>(b10 ^ t);
            }
        }
    }
}

} // namespace lynx_clay
