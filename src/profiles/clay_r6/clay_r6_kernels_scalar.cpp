/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_r6_kernels_scalar.cpp — Isolated Pure-Scalar Lynx r = 6 Kernels.
 * Uses strictly general-purpose registers (0 XMM/MMX/SIMD, 0 .init_array, 0 COMDATs).
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "core/lynx_internal.hpp"
#include "profiles/clay_r6/clay_r6_kernels.hpp"

#include <cstring>

namespace lynx_clay_r6 {

namespace {

inline uint8_t sc_mul(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        lynx_internal::kGf8Tables.lo[c][x & 0x0Fu] ^
        lynx_internal::kGf8Tables.hi[c][x >> 4u]);
}

} // namespace

LYNX_NOINLINE void clay_r6_xorsym_20mul_10to6_scalar(
    const uint8_t* const srcs[10],
    uint8_t* const       dsts[6],
    std::size_t          bytes,
    bool                 /*stream_out*/) noexcept {
    const uint8_t* b0 = srcs[0]; const uint8_t* b1 = srcs[1];
    const uint8_t* b2 = srcs[2]; const uint8_t* b3 = srcs[3];
    const uint8_t* b4 = srcs[4]; const uint8_t* b5 = srcs[5];
    const uint8_t* b6 = srcs[6]; const uint8_t* b7 = srcs[7];
    const uint8_t* b8 = srcs[8]; const uint8_t* b9 = srcs[9];
    uint8_t* o0 = dsts[0]; uint8_t* o1 = dsts[1];
    uint8_t* o2 = dsts[2]; uint8_t* o3 = dsts[3];
    uint8_t* o4 = dsts[4]; uint8_t* o5 = dsts[5];

    for (std::size_t i = 0u; i < bytes; ++i) {
        const uint8_t y0 = b1[i], s0 = static_cast<uint8_t>(b0[i] ^ y0);
        const uint8_t y1 = b3[i], s1 = static_cast<uint8_t>(b2[i] ^ y1);
        const uint8_t y2 = b5[i], s2 = static_cast<uint8_t>(b4[i] ^ y2);
        const uint8_t y3 = b7[i], s3 = static_cast<uint8_t>(b6[i] ^ y3);
        const uint8_t y4 = b9[i], s4 = static_cast<uint8_t>(b8[i] ^ y4);

        const uint8_t Y   = static_cast<uint8_t>(y0 ^ y1 ^ y2 ^ y3);
        const uint8_t W   = static_cast<uint8_t>(s0 ^ s1 ^ s2 ^ s3);
        const uint8_t y04 = static_cast<uint8_t>(y0 ^ y4);
        const uint8_t s04 = static_cast<uint8_t>(s0 ^ s4);

        const uint8_t u0 = static_cast<uint8_t>(
            sc_mul(129u, s0) ^ sc_mul(175u, s1) ^ sc_mul(210u, s2) ^
            sc_mul(254u, s3) ^ sc_mul(3u,   s4) ^ sc_mul(22u,  Y)  ^ y04 ^ y1);
        const uint8_t v0 = static_cast<uint8_t>(u0 ^ sc_mul(22u, W) ^ s04 ^ s1);

        const uint8_t p191 = sc_mul(191u, s0);
        const uint8_t u1 = static_cast<uint8_t>(
            p191             ^ sc_mul(98u,  s1) ^ sc_mul(6u,   s2) ^
            sc_mul(223u, s3) ^ sc_mul(5u,   s4) ^ sc_mul(104u, Y)  ^ y04 ^ y2);
        const uint8_t v1 = static_cast<uint8_t>(u1 ^ sc_mul(104u, W) ^ s04 ^ s2);

        const uint8_t u2 = static_cast<uint8_t>(
            p191             ^ sc_mul(76u,  s1) ^ sc_mul(85u,  s2) ^
            sc_mul(160u, s3) ^ sc_mul(7u,   s4) ^ sc_mul(126u, Y)  ^ y04 ^ y3);
        const uint8_t v2 = static_cast<uint8_t>(u2 ^ sc_mul(126u, W) ^ s04 ^ s3);

        o0[i] = u0; o1[i] = v0;
        o2[i] = u1; o3[i] = v1;
        o4[i] = u2; o5[i] = v2;
    }
}

LYNX_NOINLINE void clay_r6_xorsym_pair_10in_scalar(
    const uint8_t* const       p_ord[10],
    uint8_t*                   out_u,
    uint8_t*                   out_v,
    std::size_t                bytes,
    const ClayR6XorSymPairOrd* desc,
    bool                       accumulate,
    bool                       /*stream_out*/) noexcept {
    const uint8_t a0 = desc->a_ord[0], a1 = desc->a_ord[1], a2 = desc->a_ord[2];
    const uint8_t a3 = desc->a_ord[3], a4 = desc->a_ord[4], lam = desc->lam;
    const uint8_t* p0 = p_ord[0]; const uint8_t* p1 = p_ord[1];
    const uint8_t* p2 = p_ord[2]; const uint8_t* p3 = p_ord[3];
    const uint8_t* p4 = p_ord[4]; const uint8_t* p5 = p_ord[5];
    const uint8_t* p6 = p_ord[6]; const uint8_t* p7 = p_ord[7];
    const uint8_t* p8 = p_ord[8]; const uint8_t* p9 = p_ord[9];

    for (std::size_t i = 0u; i < bytes; ++i) {
        const uint8_t y0 = p1[i], s0 = static_cast<uint8_t>(p0[i] ^ y0);
        const uint8_t y1 = p3[i], s1 = static_cast<uint8_t>(p2[i] ^ y1);
        const uint8_t y2 = p5[i], s2 = static_cast<uint8_t>(p4[i] ^ y2);
        const uint8_t y3 = p7[i], s3 = static_cast<uint8_t>(p6[i] ^ y3);
        const uint8_t y4 = p9[i], s4 = static_cast<uint8_t>(p8[i] ^ y4);

        const uint8_t Y  = static_cast<uint8_t>(y1 ^ y2 ^ y3 ^ y4);
        const uint8_t W  = static_cast<uint8_t>(s1 ^ s2 ^ s3 ^ s4);
        const uint8_t as = static_cast<uint8_t>(
            sc_mul(a0, s0) ^ sc_mul(a1, s1) ^ sc_mul(a2, s2) ^
            sc_mul(a3, s3) ^ sc_mul(a4, s4));
        const uint8_t u  = static_cast<uint8_t>(as ^ sc_mul(lam, Y) ^ y3 ^ y4 ^ y0);
        const uint8_t v  = static_cast<uint8_t>(u  ^ sc_mul(lam, W) ^ s3 ^ s4 ^ s0);
        if (accumulate) {
            out_u[i] = static_cast<uint8_t>(out_u[i] ^ u);
            out_v[i] = static_cast<uint8_t>(out_v[i] ^ v);
        } else {
            out_u[i] = u;
            out_v[i] = v;
        }
    }
}

LYNX_NOINLINE void clay_r6_matvec_3rows_scalar(
    const uint8_t* const* srcs,
    std::size_t           cols,
    uint8_t*              dst0,
    uint8_t*              dst1,
    uint8_t*              dst2,
    std::size_t           rows_active,
    const uint8_t*        c0,
    const uint8_t*        c1,
    const uint8_t*        c2,
    std::size_t           bytes,
    bool                  accumulate,
    bool                  /*stream_out*/) noexcept {
    if (rows_active == 0u || bytes == 0u) {
        return;
    }
    for (std::size_t i = 0u; i < bytes; ++i) {
        uint8_t r0 = accumulate ? dst0[i] : 0u;
        uint8_t r1 = (accumulate && rows_active >= 2u) ? dst1[i] : 0u;
        uint8_t r2 = (accumulate && rows_active >= 3u) ? dst2[i] : 0u;
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t k0 = c0[c];
            const uint8_t k1 = (rows_active >= 2u) ? c1[c] : 0u;
            const uint8_t k2 = (rows_active >= 3u) ? c2[c] : 0u;
            if ((k0 | k1 | k2) == 0u) continue;
            const uint8_t x = srcs[c][i];
            if (k0 != 0u) r0 = static_cast<uint8_t>(r0 ^ sc_mul(k0, x));
            if (rows_active >= 2u && k1 != 0u) r1 = static_cast<uint8_t>(r1 ^ sc_mul(k1, x));
            if (rows_active >= 3u && k2 != 0u) r2 = static_cast<uint8_t>(r2 ^ sc_mul(k2, x));
        }
        dst0[i] = r0;
        if (rows_active >= 2u) dst1[i] = r1;
        if (rows_active >= 3u) dst2[i] = r2;
    }
}

/*
 * Pure-scalar Augmented Self-Reciprocal RS (ASR-RS, r = 6) 3-constant encoder (0 SIMD).
 * Self-reciprocal polynomial constant-sharing & 128 B paired-ZMM schedule:
 * Correspondence with Jeff Reid <jeffareid@jeffareid.net>
 */
LYNX_NOINLINE void clay_r6_asr_rs_encode_scalar(
    const uint8_t* const* srcs,
    std::size_t           cols,
    uint8_t* const*       dsts,
    std::size_t           rows_out,
    const uint8_t*        /*G_mat*/,
    std::size_t           bytes,
    bool                  accumulate,
    bool                  /*stream_out*/) noexcept {
    if (rows_out == 0u || bytes == 0u) return;
    if (rows_out > 6u) rows_out = 6u;
    const bool full6 = (rows_out >= 6u);
    for (std::size_t i = 0u; i < bytes; ++i) {
        uint8_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, acc = 0u;
        for (std::size_t c = 0u; c < cols; ++c) {
            const uint8_t d  = (srcs[c] != nullptr) ? srcs[c][i] : 0u;
            const uint8_t f  = static_cast<uint8_t>(d ^ p4);
            const uint8_t t1 = sc_mul(206u, f);
            const uint8_t t2 = sc_mul(230u, f);
            p4 = static_cast<uint8_t>(p3 ^ t1);
            p3 = static_cast<uint8_t>(p2 ^ t2);
            p2 = static_cast<uint8_t>(p1 ^ t2);
            p1 = static_cast<uint8_t>(p0 ^ t1);
            p0 = f;
            if (full6) {
                acc = static_cast<uint8_t>(sc_mul(8u, acc) ^ d);
            }
        }
        uint8_t out[6] = {p0, p1, p2, p3, p4, 0u};
        if (full6) {
            out[5] = static_cast<uint8_t>(
                sc_mul(38u, acc) ^ sc_mul(205u, p4) ^ sc_mul(58u, p3) ^
                sc_mul(64u, p2)  ^ sc_mul(8u, p1)   ^ p0);
        }
        if (accumulate) {
            for (std::size_t r = 0u; r < rows_out; ++r) {
                dsts[r][i] = static_cast<uint8_t>(dsts[r][i] ^ out[r]);
            }
        } else {
            for (std::size_t r = 0u; r < rows_out; ++r) {
                dsts[r][i] = out[r];
            }
        }
    }
}

LYNX_NOINLINE void clay_r6_flat_e2_twist_add_scalar(
    const uint8_t* d0,
    const uint8_t* d1,
    const uint8_t* d2,
    const uint8_t* base_src,
    uint8_t*       dst,
    uint8_t        a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    const uint8_t* bp = (base_src != nullptr) ? base_src : dst;
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; ++k) {
            uint8_t wl = d0[blk + k];
            uint8_t wh = d0[blk + 64u + k];
            if (d1 != nullptr) {
                wl = static_cast<uint8_t>(wl ^ d1[blk + k]);
                wh = static_cast<uint8_t>(wh ^ d1[blk + 64u + k]);
            }
            if (d2 != nullptr) {
                wl = static_cast<uint8_t>(wl ^ d2[blk + k]);
                wh = static_cast<uint8_t>(wh ^ d2[blk + 64u + k]);
            }
            const uint8_t rl = static_cast<uint8_t>(bp[blk + k] ^ sc_mul(a0, wh));
            const uint8_t rh = static_cast<uint8_t>(bp[blk + 64u + k] ^ wl ^ wh);
            dst[blk + k]       = rl;
            dst[blk + 64u + k] = rh;
        }
    }
}

LYNX_NOINLINE void clay_r6_flat_e4_twist_add_scalar(
    const uint8_t* const* srcs,
    std::size_t           src_count,
    const uint8_t*        base_src,
    uint8_t*              dst,
    uint8_t               c0,
    std::size_t           bytes,
    bool                  /*stream_out*/) noexcept {
    const uint8_t* bp = (base_src != nullptr) ? base_src : dst;
    for (std::size_t blk = 0u; blk + 256u <= bytes; blk += 256u) {
        for (std::size_t k = 0u; k < 64u; ++k) {
            uint8_t x0 = 0u, x1 = 0u, x2 = 0u, x3 = 0u;
            for (std::size_t s = 0u; s < src_count; ++s) {
                const uint8_t* sp = srcs[s] + blk + k;
                x0 = static_cast<uint8_t>(x0 ^ sp[0u]);
                x1 = static_cast<uint8_t>(x1 ^ sp[64u]);
                x2 = static_cast<uint8_t>(x2 ^ sp[128u]);
                x3 = static_cast<uint8_t>(x3 ^ sp[192u]);
            }
            const uint8_t r0 = static_cast<uint8_t>(bp[blk + k]        ^ sc_mul(c0, x3));
            const uint8_t r1 = static_cast<uint8_t>(bp[blk + 64u  + k] ^ x0);
            const uint8_t r2 = static_cast<uint8_t>(bp[blk + 128u + k] ^ x1 ^ x3);
            const uint8_t r3 = static_cast<uint8_t>(bp[blk + 192u + k] ^ x2 ^ x3);
            dst[blk + k]        = r0;
            dst[blk + 64u  + k] = r1;
            dst[blk + 128u + k] = r2;
            dst[blk + 192u + k] = r3;
        }
    }
}

LYNX_NOINLINE void clay_r6_e2_lincomb_128_scalar(
    const uint8_t* const* srcs,
    std::size_t           cols,
    uint8_t*              dst0,
    uint8_t*              dst1,
    uint8_t*              dst2,
    uint8_t*              dst3,
    std::size_t           rows_active,
    const ClayR6E2Coeff*  row0,
    const ClayR6E2Coeff*  row1,
    const ClayR6E2Coeff*  row2,
    const ClayR6E2Coeff*  row3,
    std::size_t           bytes,
    bool                  accumulate,
    bool                  /*stream_out*/) noexcept {
    if (rows_active == 0u || bytes == 0u) return;
    uint8_t* const dsts[4] = {dst0, dst1, dst2, dst3};
    const ClayR6E2Coeff* const rows[4] = {row0, row1, row2, row3};
    const std::size_t nr = (rows_active > 4u) ? 4u : rows_active;
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; ++k) {
            uint8_t al[4]{}, ah[4]{};
            if (accumulate) {
                for (std::size_t r = 0u; r < nr; ++r) {
                    al[r] = dsts[r][blk + k];
                    ah[r] = dsts[r][blk + 64u + k];
                }
            }
            for (std::size_t c = 0u; c < cols; ++c) {
                uint8_t k_or = 0u;
                for (std::size_t r = 0u; r < nr; ++r) {
                    k_or |= rows[r][c].kind;
                }
                if (k_or == 0u) continue;
                const uint8_t xl = srcs[c][blk + k];
                const uint8_t xh = srcs[c][blk + 64u + k];
                const uint8_t xy = static_cast<uint8_t>(xl ^ xh);
                for (std::size_t r = 0u; r < nr; ++r) {
                    const ClayR6E2Coeff cf = rows[r][c];
                    if (cf.kind == 0u) continue;
                    const uint8_t p = sc_mul(cf.c0, xl);
                    al[r] = static_cast<uint8_t>(al[r] ^ p ^ sc_mul(cf.c1, xh));
                    ah[r] = static_cast<uint8_t>(ah[r] ^ p ^ sc_mul(cf.c2, xy));
                }
            }
            for (std::size_t r = 0u; r < nr; ++r) {
                dsts[r][blk + k]       = al[r];
                dsts[r][blk + 64u + k] = ah[r];
            }
        }
    }
}

LYNX_NOINLINE void clay_r6_e2_inv_z_peel_scalar(
    const uint8_t* rhs,
    const uint8_t* diag0,
    const uint8_t* diag1,
    uint8_t*       dst,
    uint8_t        g0,
    uint8_t        g1,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; ++k) {
            uint8_t rl = static_cast<uint8_t>(rhs[blk + k]       ^ sc_mul(g0, diag0[blk + k]));
            uint8_t rh = static_cast<uint8_t>(rhs[blk + 64u + k] ^ sc_mul(g0, diag0[blk + 64u + k]));
            if (diag1 != nullptr) {
                rl = static_cast<uint8_t>(rl ^ sc_mul(g1, diag1[blk + k]));
                rh = static_cast<uint8_t>(rh ^ sc_mul(g1, diag1[blk + 64u + k]));
            }
            const uint8_t t = sc_mul(inv_a0, rl);
            dst[blk + k]       = static_cast<uint8_t>(t ^ rh);
            dst[blk + 64u + k] = t;
        }
    }
}

LYNX_NOINLINE void clay_r6_e4_inv_u_peel_scalar(
    const uint8_t* rhs,
    const uint8_t* diag_f,
    uint8_t*       dst,
    uint8_t        g_pf,
    uint8_t        inv_c0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    for (std::size_t blk = 0u; blk + 256u <= bytes; blk += 256u) {
        for (std::size_t k = 0u; k < 64u; ++k) {
            const uint8_t y0 = static_cast<uint8_t>(rhs[blk + k]        ^ sc_mul(g_pf, diag_f[blk + k]));
            const uint8_t y1 = static_cast<uint8_t>(rhs[blk + 64u  + k] ^ sc_mul(g_pf, diag_f[blk + 64u  + k]));
            const uint8_t y2 = static_cast<uint8_t>(rhs[blk + 128u + k] ^ sc_mul(g_pf, diag_f[blk + 128u + k]));
            const uint8_t y3 = static_cast<uint8_t>(rhs[blk + 192u + k] ^ sc_mul(g_pf, diag_f[blk + 192u + k]));
            const uint8_t t0 = sc_mul(inv_c0, y0);
            dst[blk + k]        = y1;
            dst[blk + 64u  + k] = static_cast<uint8_t>(y2 ^ t0);
            dst[blk + 128u + k] = static_cast<uint8_t>(y3 ^ t0);
            dst[blk + 192u + k] = t0;
        }
    }
}

LYNX_NOINLINE void clay_r6_shared16_couple_tz_scalar(
    const uint8_t* sa,
    const uint8_t* sb,
    uint8_t*       da,
    uint8_t*       db,
    uint8_t        a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; ++k) {
            const uint8_t al = sa[blk + k],       ah = sa[blk + 64u + k];
            const uint8_t bl = sb[blk + k],       bh = sb[blk + 64u + k];
            const uint8_t dl = static_cast<uint8_t>(al ^ bl);
            const uint8_t dh = static_cast<uint8_t>(ah ^ bh);
            const uint8_t tl = sc_mul(a0, dh);
            const uint8_t th = static_cast<uint8_t>(dl ^ dh);
            da[blk + k]       = static_cast<uint8_t>(al ^ tl);
            da[blk + 64u + k] = static_cast<uint8_t>(ah ^ th);
            if (db != nullptr) {
                db[blk + k]       = static_cast<uint8_t>(bl ^ tl);
                db[blk + 64u + k] = static_cast<uint8_t>(bh ^ th);
            }
        }
    }
}

LYNX_NOINLINE void clay_r6_shared16_peel_mixed_tz_scalar(
    const uint8_t* d_known,
    const uint8_t* b_par_known,
    uint8_t*       a_par_out,
    uint8_t*       b_dat_out,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           /*stream_par*/) noexcept {
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; ++k) {
            const uint8_t dl  = (d_known != nullptr) ? d_known[blk + k]       : 0u;
            const uint8_t dh  = (d_known != nullptr) ? d_known[blk + 64u + k] : 0u;
            const uint8_t bl  = b_par_known[blk + k];
            const uint8_t bh  = b_par_known[blk + 64u + k];
            const uint8_t ul  = static_cast<uint8_t>(bl ^ dl);
            const uint8_t uh  = static_cast<uint8_t>(bh ^ dh);
            const uint8_t apl = static_cast<uint8_t>(dl ^ uh);
            const uint8_t aph = static_cast<uint8_t>(dh ^ sc_mul(inv_a0, static_cast<uint8_t>(ul ^ uh)));
            a_par_out[blk + k]       = apl;
            a_par_out[blk + 64u + k] = aph;
            if (b_dat_out != nullptr) {
                b_dat_out[blk + k]       = static_cast<uint8_t>(ul ^ apl);
                b_dat_out[blk + 64u + k] = static_cast<uint8_t>(uh ^ aph);
            }
        }
    }
}

LYNX_NOINLINE void clay_r6_shared16_peel_offdiag_tz_scalar(
    const uint8_t* c_known,
    const uint8_t* u_peer,
    uint8_t*       dst,
    uint8_t        inv_a0,
    std::size_t    bytes,
    bool           /*stream_out*/) noexcept {
    for (std::size_t blk = 0u; blk + 128u <= bytes; blk += 128u) {
        for (std::size_t k = 0u; k < 64u; ++k) {
            const uint8_t pl = (u_peer != nullptr) ? u_peer[blk + k]       : 0u;
            const uint8_t ph = (u_peer != nullptr) ? u_peer[blk + 64u + k] : 0u;
            const uint8_t dl = static_cast<uint8_t>(c_known[blk + k]       ^ pl);
            const uint8_t dh = static_cast<uint8_t>(c_known[blk + 64u + k] ^ ph);
            const uint8_t t  = sc_mul(inv_a0, dl);
            dst[blk + k]       = static_cast<uint8_t>(pl ^ t ^ dh);
            dst[blk + 64u + k] = static_cast<uint8_t>(ph ^ t);
        }
    }
}

LYNX_NOINLINE void clay_r6_copy_stream_scalar(
    uint8_t*       dst,
    const uint8_t* src,
    std::size_t    block_bytes,
    std::size_t    block_count,
    std::size_t    dst_stride,
    bool           /*stream_out*/) noexcept {
    if (block_bytes == 0u || block_count == 0u) return;
    if (block_count == 1u) {
        if (dst != src) std::memcpy(dst, src, block_bytes);
        return;
    }
    for (std::size_t b = 0u; b < block_count; ++b) {
        uint8_t* dp = dst + b * dst_stride;
        const uint8_t* sp = src + b * block_bytes;
        if (dp != sp) std::memcpy(dp, sp, block_bytes);
    }
}

} // namespace lynx_clay_r6
