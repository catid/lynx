/*
 * Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
 * BSD-3-Clause License — see License.md.
 *
 * clay_kernels_scalar.cpp — Isolated Pure-Scalar Clay Coupled-Pair Kernels.
 * Uses strictly general-purpose registers (64-bit SWAR xtime for c == 0x02 +
 * kGf8Tables split-nibble lookup for general c); 0 XMM/MMX/SIMD instructions.
 */

#define LYNX_ENFORCE_BASELINE_TU 1
#include "core/lynx_internal.hpp"
#include "profiles/clay/clay_kernels.hpp"

#include <cstring>

namespace lynx_clay {

namespace {

inline uint8_t scalar_gf8_byte(uint8_t c, uint8_t x) noexcept {
    return static_cast<uint8_t>(
        lynx_internal::kGf8Tables.lo[c][x & 0x0Fu] ^
        lynx_internal::kGf8Tables.hi[c][x >> 4u]);
}

inline uint8_t scalar_xtime_byte(uint8_t x) noexcept {
    const uint8_t hi = static_cast<uint8_t>((x & 0x80u) ? 0x1Bu : 0x00u);
    return static_cast<uint8_t>((x << 1u) ^ hi);
}

inline uint64_t scalar_xtime_u64(uint64_t d) noexcept {
    const uint64_t hi = (d & UINT64_C(0x8080808080808080)) >> 7u;
    const uint64_t sh = (d & UINT64_C(0x7F7F7F7F7F7F7F7F)) << 1u;
    return sh ^ (hi * UINT64_C(0x1B));
}

inline uint64_t scalar_load_u64(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void scalar_store_u64(uint8_t* p, uint64_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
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
    if (c == 0x02u) {
        std::size_t i = 0u;
        for (; bytes - i >= 8u; i += 8u) {
            scalar_store_u64(out + i, scalar_xtime_u64(scalar_load_u64(src + i)));
        }
        for (; i < bytes; ++i) {
            out[i] = scalar_xtime_byte(src[i]);
        }
        return;
    }
    const uint8_t* lo = lynx_internal::kGf8Tables.lo[c];
    const uint8_t* hi = lynx_internal::kGf8Tables.hi[c];
    for (std::size_t i = 0u; i < bytes; ++i) {
        const uint8_t x = src[i];
        out[i] = static_cast<uint8_t>(lo[x & 0x0Fu] ^ hi[x >> 4u]);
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
    const uint8_t* lo = lynx_internal::kGf8Tables.lo[c];
    const uint8_t* hi = lynx_internal::kGf8Tables.hi[c];
    for (std::size_t i = 0u; i < bytes; ++i) {
        const uint8_t va = a[i];
        const uint8_t vb = b[i];
        const uint8_t d  = static_cast<uint8_t>(va ^ vb);
        const uint8_t u  = static_cast<uint8_t>(lo[d & 0x0Fu] ^ hi[d >> 4u]);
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
            const uint64_t u  = scalar_xtime_u64(va ^ vb);
            scalar_store_u64(out + i, va ^ u);
        }
        for (; i < bytes; ++i) {
            const uint8_t va = a[i];
            const uint8_t vb = b[i];
            const uint8_t u  = scalar_xtime_byte(static_cast<uint8_t>(va ^ vb));
            out[i] = static_cast<uint8_t>(va ^ u);
        }
        return;
    }
    const uint8_t* lo = lynx_internal::kGf8Tables.lo[c];
    const uint8_t* hi = lynx_internal::kGf8Tables.hi[c];
    for (std::size_t i = 0u; i < bytes; ++i) {
        const uint8_t va = a[i];
        const uint8_t vb = b[i];
        const uint8_t d  = static_cast<uint8_t>(va ^ vb);
        const uint8_t u  = static_cast<uint8_t>(lo[d & 0x0Fu] ^ hi[d >> 4u]);
        out[i] = static_cast<uint8_t>(va ^ u);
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
    if (c0 == 1u && c1 == 1u) {
        std::size_t i = 0u;
        for (; bytes - i >= 8u; i += 8u) {
            scalar_store_u64(out + i, scalar_load_u64(src0 + i) ^ scalar_load_u64(src1 + i));
        }
        for (; i < bytes; ++i) {
            out[i] = static_cast<uint8_t>(src0[i] ^ src1[i]);
        }
        return;
    }
    for (std::size_t i = 0u; i < bytes; ++i) {
        const uint8_t x0 = src0[i];
        const uint8_t x1 = src1[i];
        out[i] = static_cast<uint8_t>(scalar_gf8_byte(c0, x0) ^ scalar_gf8_byte(c1, x1));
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

    for (uint32_t hi = 0u; hi < alpha; hi += step) {
        for (uint32_t lo = 0u; lo < s; ++lo) {
            const uint32_t base = hi + lo;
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
                bp_u[u] = args->b_par + static_cast<std::size_t>(z_f[u]) * 4u * len;
            }

            for (std::size_t i = 0u; i < len; ++i) {
                uint8_t acc[4][4];
                if (accum) {
                    for (uint32_t u = 0u; u < 4u; ++u) {
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            acc[u][r] = bp_u[u][r * len + i];
                        }
                    }
                } else {
                    std::memset(acc, 0, sizeof(acc));
                }

                /* Diagonals */
                for (uint32_t u = 0u; u < real_cnt; ++u) {
                    const uint8_t x = in_p[u][u][i];
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        acc[u][r] = static_cast<uint8_t>(acc[u][r] ^ scalar_gf8_byte(args->h_grp[r][u], x));
                    }
                }
                /* Off-diagonal pairs */
                for (uint32_t u = 1u; u < 4u; ++u) {
                    for (uint32_t j = 0u; j < u; ++j) {
                        if (j >= real_cnt) {
                            continue;
                        }
                        const uint8_t x = in_p[u][j][i];
                        if (u < real_cnt) {
                            const uint8_t y  = in_p[j][u][i];
                            const uint8_t t  = scalar_gf8_byte(c, static_cast<uint8_t>(x ^ y));
                            const uint8_t b1 = static_cast<uint8_t>(x ^ t);
                            const uint8_t b2 = static_cast<uint8_t>(y ^ t);
                            for (uint32_t r = 0u; r < 4u; ++r) {
                                acc[u][r] = static_cast<uint8_t>(acc[u][r] ^ scalar_gf8_byte(args->h_grp[r][j], b1));
                                acc[j][r] = static_cast<uint8_t>(acc[j][r] ^ scalar_gf8_byte(args->h_grp[r][u], b2));
                            }
                        } else {
                            for (uint32_t r = 0u; r < 4u; ++r) {
                                acc[u][r] = static_cast<uint8_t>(acc[u][r] ^ scalar_gf8_byte(args->h_grp_c1[r][j], x));
                                acc[j][r] = static_cast<uint8_t>(acc[j][r] ^ scalar_gf8_byte(args->h_grp_c[r][u], x));
                            }
                        }
                    }
                }

                for (uint32_t u = 0u; u < 4u; ++u) {
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        bp_u[u][r * len + i] = acc[u][r];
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

    for (uint32_t hi = 0u; hi < alpha; hi += step) {
        for (uint32_t lo = 0u; lo < s; ++lo) {
            const uint32_t z_f[4] = {
                hi + lo,
                hi + lo + s,
                hi + lo + 2u * s,
                hi + lo + 3u * s
            };
            for (uint32_t u = 0u; u < 4u; ++u) {
                uint8_t* dst = args->parity_ptrs[u] +
                    static_cast<std::size_t>(args->l2p_ptrs[u][z_f[u]]) * sub_b;
                const uint8_t* src = args->b_par +
                    (static_cast<std::size_t>(z_f[u]) * 4u + u) * len;
                std::memcpy(dst, src, len);
            }
            for (uint32_t u = 1u; u < 4u; ++u) {
                for (uint32_t j = 0u; j < u; ++j) {
                    uint8_t* out1 = args->parity_ptrs[j] +
                        static_cast<std::size_t>(args->l2p_ptrs[j][z_f[u]]) * sub_b;
                    uint8_t* out2 = args->parity_ptrs[u] +
                        static_cast<std::size_t>(args->l2p_ptrs[u][z_f[j]]) * sub_b;
                    const uint8_t* bp1 = args->b_par +
                        (static_cast<std::size_t>(z_f[u]) * 4u + j) * len;
                    const uint8_t* bp2 = args->b_par +
                        (static_cast<std::size_t>(z_f[j]) * 4u + u) * len;
                    clay_couple_pair_scalar(out1, out2, bp1, bp2, c, len);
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
            for (std::size_t i = 0u; i < len; ++i) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint8_t bval = job.single_ptrs[j][i];
                    if (j == job.uf_slot) {
                        job.out_ptrs[j][i] = bval;
                    } else if (job.peer_ptrs[j] != nullptr) {
                        job.out_ptrs[j][i] = static_cast<uint8_t>(
                            scalar_gf8_byte(job.inv_c, bval) ^
                            scalar_gf8_byte(job.inv_c_c1, job.peer_ptrs[j][i]));
                    } else {
                        job.out_ptrs[j][i] = scalar_gf8_byte(job.inv_c, bval);
                    }
                }
            }
            continue;
        }
        uint8_t           nz     = 0u;

        for (std::size_t i = 0u; i < len; ++i) {
            uint8_t acc[4] = {0u, 0u, 0u, 0u};
            for (std::size_t k = 0u; k < job.n_single; ++k) {
                const uint8_t x = job.single_ptrs[k][i];
                const uint8_t* w = job.single_w + k * 4u;
                for (uint32_t r = 0u; r < n_rows; ++r) {
                    if (w[r] != 0u) {
                        acc[r] = static_cast<uint8_t>(acc[r] ^ scalar_gf8_byte(w[r], x));
                    }
                }
            }
            for (std::size_t k = 0u; k < job.n_pair; ++k) {
                const uint8_t a = job.pair_a[k][i];
                const uint8_t b = job.pair_b[k][i];
                const uint8_t v = static_cast<uint8_t>(a ^ scalar_gf8_byte(c, static_cast<uint8_t>(a ^ b)));
                const uint8_t* w = job.pair_w + k * 4u;
                for (uint32_t r = 0u; r < n_rows; ++r) {
                    if (w[r] != 0u) {
                        acc[r] = static_cast<uint8_t>(acc[r] ^ scalar_gf8_byte(w[r], v));
                    }
                }
            }
            if (mode == 0u) {
                for (uint32_t r = 0u; r < n_rows; ++r) {
                    job.out_ptrs[r][i] = acc[r];
                }
            } else if (mode == 1u) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (j == job.uf_slot) {
                        job.out_ptrs[j][i] = acc[j];
                    } else if (job.peer_ptrs[j] != nullptr) {
                        job.out_ptrs[j][i] = static_cast<uint8_t>(
                            scalar_gf8_byte(job.inv_c, acc[j]) ^
                            scalar_gf8_byte(job.inv_c_c1, job.peer_ptrs[j][i]));
                    } else {
                        job.out_ptrs[j][i] = scalar_gf8_byte(job.inv_c, acc[j]);
                    }
                }
            } else {
                for (uint32_t r = 0u; r < n_rows; ++r) {
                    nz = static_cast<uint8_t>(nz | acc[r]);
                }
            }
        }
        if (mode == 2u && nz != 0u && job.out_nonzero != nullptr) {
            *job.out_nonzero = 1u;
            return;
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
        if (t.n_cols == 0u) {
            for (uint32_t r = 0u; r < t.n_rows; ++r) {
                std::memset(t.out_ptrs[r], 0, len);
            }
            continue;
        }
        for (std::size_t i = 0u; i < len; ++i) {
            uint8_t acc[4] = {0u, 0u, 0u, 0u};
            for (std::size_t c = 0u; c < t.n_cols; ++c) {
                const uint8_t x = t.col_ptrs[c][i];
                const uint8_t* w = t.col_w + c * 4u;
                for (uint32_t r = 0u; r < t.n_rows; ++r) {
                    if (w[r] != 0u) {
                        acc[r] = static_cast<uint8_t>(acc[r] ^ scalar_gf8_byte(w[r], x));
                    }
                }
            }
            for (uint32_t r = 0u; r < t.n_rows; ++r) {
                t.out_ptrs[r][i] = acc[r];
            }
        }
    }
}

} // namespace lynx_clay
